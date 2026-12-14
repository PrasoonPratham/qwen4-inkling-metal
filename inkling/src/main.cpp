#include "inkling/config.h"
#include "inkling/engine.h"
#include "inkling/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::atomic<bool> g_interrupted{false};

void handle_sigint(int) {
    g_interrupted.store(true, std::memory_order_relaxed);
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n\n"
              << "Model & Runtime:\n"
              << "  -m, --model-dir <path>         Inkling-2-Mini directory\n"
              << "  --dspark-gguf <path>           DSpark Q8_0 GGUF drafter path\n"
              << "  --shaders-dir <path>           Metal shaders directory\n"
              << "  --max-context <N>              Max KV/context length up to 1048576 (default: 1048576)\n"
              << "  --kv-dtype <bf16|fp8>          KV cache dtype (default: bf16)\n\n"
              << "DSpark Speculative Decoding:\n"
              << "  --dspark <on|off>              Enable/disable DSpark drafter (default: on)\n"
              << "  --no-dspark                    Alias for --dspark off\n"
              << "  --dspark-dynhorizon            Adaptive DSpark horizon M* in [1..8] (default: on)\n"
              << "  --no-dspark-dynhorizon         Fixed max horizon\n"
              << "  --dspark-max-draft <N>         Max draft tokens per step 1..7 (default: 7)\n\n"
              << "Generation & Chat:\n"
              << "  -p, --prompt <text>            Single-turn prompt\n"
              << "  -f, --prompt-file <path>       Read prompt from file\n"
              << "  -s, --system <text>            Optional system prompt\n"
              << "  --raw                          Do not apply Inkling-2 chat template\n"
              << "  --thinking / --no-thinking     Enable or disable reasoning (default: off)\n"
              << "  --reasoning-effort <val>       Effort: none/0, minimal, low, medium, high, max\n"
              << "  -n, --max-tokens <N>           Max new tokens to generate (default: 1024)\n"
              << "  --temp <T>                     Temperature, 0 = deterministic greedy (default: 0.0)\n"
              << "  --top-p <P>                    Nucleus sampling p (default: 0.95)\n"
              << "  --top-k <K>                    Top-k sampling (default: 20)\n"
              << "  --seed <S>                     RNG seed (default: 42)\n\n"
              << "Benchmarks & Verification:\n"
              << "  --bench                        Compare DSpark OFF vs DSpark ON throughput & stages\n"
              << "  --bench-prompt <N>             Benchmark prompt length (default: 512)\n"
              << "  --bench-gen <N>                Benchmark generated tokens (default: 128)\n"
              << "  --long-context-test <N>        Run needle-in-a-haystack & speed test at N tokens\n"
              << "  --gpu-timings                  Collect per-stage GPU timings\n"
              << "  -v, --verbose                  Verbose diagnostics\n"
              << "  -h, --help                     Show this help\n";
}

bool is_stop_token(int32_t tok, const inkling::InklingEngine& engine) {
    const auto& stops = engine.tokenizer().stop_ids();
    if (std::find(stops.begin(), stops.end(), tok) != stops.end()) return true;
    const auto& cfg_eos = engine.config().eos_token_ids;
    return std::find(cfg_eos.begin(), cfg_eos.end(), tok) != cfg_eos.end();
}

void print_stats(const inkling::GenerationStats& st, const inkling::InklingEngine& engine, bool detailed) {
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n[Stats] dspark=" << (st.dspark_active ? "on" : "off")
              << " prompt=" << st.prompt_tokens << " tok"
              << " (" << st.prefill_ms << " ms, " << st.prefill_tok_per_s << " tok/s)"
              << " | gen=" << st.generated_tokens << " tok"
              << " (" << st.decode_ms << " ms, " << st.decode_tok_per_s << " tok/s)"
              << " | eff_bw=" << st.effective_bandwidth_gb_s << " GB/s";
    if (st.dspark_active && st.dspark_drafted > 0) {
        std::cout << " | accept=" << (st.dspark_accept_rate * 100.0) << "%"
                  << " (" << st.dspark_accepted << "/" << st.dspark_drafted << ")"
                  << " tau=" << st.mean_tokens_per_step
                  << " avg_M=" << st.avg_horizon;
    }
    std::cout << " | kv_mem=" << (static_cast<double>(engine.kv_memory_bytes()) / (1024.0 * 1024.0))
              << " MiB\n";

    if (detailed) {
        const auto& g = st.stages;
        std::cout << "  [GPU Stages ms] embed=" << g.embed_ms
                  << " attn=" << g.attn_ms
                  << " sconv=" << g.sconv_ms
                  << " attn_res=" << g.attn_res_ms
                  << " loop_ctrl=" << g.loop_ctrl_ms
                  << " moe=" << g.moe_ms
                  << " lm_head=" << g.lm_head_ms
                  << " dspark_draft=" << g.dspark_draft_ms
                  << " dspark_verify=" << g.dspark_verify_ms
                  << " total_gpu=" << g.total_gpu_ms << "\n";
    }
}

std::vector<int32_t> build_prompt_ids(const inkling::InklingTokenizer& tok,
                                      const std::string& system_prompt,
                                      const std::string& user_prompt,
                                      bool raw_mode,
                                      const std::string& reasoning_effort) {
    if (raw_mode) {
        return tok.encode(user_prompt, true);
    }
    std::vector<inkling::ChatMessage> msgs;
    if (!system_prompt.empty()) {
        msgs.push_back({"system", system_prompt});
    }
    msgs.push_back({"user", user_prompt});
    return tok.encode_chat(msgs, reasoning_effort);
}

int run_benchmark(inkling::InklingEngine& engine, inkling::RuntimeOptions opts) {
    opts.gpu_timings = true;
    opts.temperature = 0.0f;

    std::vector<int32_t> prompt;
    prompt.reserve(static_cast<size_t>(opts.bench_prompt_len));
    auto seed_ids = engine.tokenizer().encode(
        "Analyzing looped MoE sparse attention bandwidth and DSpark Markov speculation on Apple M4 Max. ",
        false);
    if (seed_ids.empty()) seed_ids = {100, 200, 300};
    while (static_cast<int32_t>(prompt.size()) < opts.bench_prompt_len) {
        for (int32_t id : seed_ids) {
            prompt.push_back(id);
            if (static_cast<int32_t>(prompt.size()) >= opts.bench_prompt_len) break;
        }
    }

    auto run_pass = [&](bool dspark_on, const char* label, std::vector<int32_t>& out_tokens) -> bool {
        inkling::RuntimeOptions pass_opts = opts;
        pass_opts.dspark_enabled = dspark_on;
        engine.set_options(pass_opts);
        engine.reset();

        std::string err;
        inkling::GenerationStats st;
        out_tokens.clear();
        bool ok = engine.generate(
            prompt,
            opts.bench_gen_len,
            [&](int32_t tok) {
                out_tokens.push_back(tok);
                return !is_stop_token(tok, engine) && !g_interrupted.load(std::memory_order_relaxed);
            },
            st,
            &err);
        if (!ok) {
            std::cerr << "[Bench " << label << "] Failed: " << err << "\n";
            return false;
        }
        std::cout << "\n=== Benchmark (" << label << ") ===";
        print_stats(st, engine, true);
        return true;
    };

    std::vector<int32_t> raw_toks;
    std::vector<int32_t> dspark_toks;
    if (!run_pass(false, "DSpark OFF (raw decode)", raw_toks)) return 1;
    if (engine.has_dspark()) {
        if (!run_pass(true, "DSpark ON (speculative)", dspark_toks)) return 1;
        size_t n_cmp = std::min(raw_toks.size(), dspark_toks.size());
        size_t mismatches = 0;
        for (size_t i = 0; i < n_cmp; ++i) {
            if (raw_toks[i] != dspark_toks[i]) ++mismatches;
        }
        std::cout << "[Greedy Equivalence] compared=" << n_cmp
                  << " mismatches=" << mismatches
                  << (mismatches == 0 && raw_toks.size() == dspark_toks.size() ? " (100% LOSSLESS)" : " (DIFF)")
                  << "\n";
    }
    return 0;
}

int run_long_context_test(inkling::InklingEngine& engine, inkling::RuntimeOptions opts) {
    const int32_t target_len = std::min(opts.long_context_test_len, opts.max_context);
    if (target_len < 128) {
        std::cerr << "Invalid --long-context-test length: " << target_len << "\n";
        return 1;
    }

    const std::string needle = "The secret verification passcode for Inkling M4 Max is 947318.";
    std::string haystack_chunk =
        "The quick brown fox jumps over the lazy dog while evaluating long context paged attention on Apple Silicon. ";

    auto needle_ids = engine.tokenizer().encode("\n" + needle + "\n", false);
    auto chunk_ids = engine.tokenizer().encode(haystack_chunk, false);
    auto question_ids = engine.tokenizer().encode(
        "\nQuestion: What is the exact secret verification passcode stated earlier? Answer with the number only: ",
        false);
    if (chunk_ids.empty()) chunk_ids = {100, 200, 300};

    std::vector<int32_t> prompt;
    prompt.reserve(static_cast<size_t>(target_len));
    const int32_t needle_pos = target_len / 2;
    bool inserted = false;
    while (static_cast<int32_t>(prompt.size() + question_ids.size()) < target_len) {
        if (!inserted && static_cast<int32_t>(prompt.size()) >= needle_pos) {
            prompt.insert(prompt.end(), needle_ids.begin(), needle_ids.end());
            inserted = true;
        }
        for (int32_t id : chunk_ids) {
            if (static_cast<int32_t>(prompt.size() + question_ids.size()) >= target_len) break;
            prompt.push_back(id);
        }
    }
    prompt.insert(prompt.end(), question_ids.begin(), question_ids.end());

    opts.temperature = 0.0f;
    opts.gpu_timings = true;
    engine.set_options(opts);
    engine.reset();

    std::cout << "[Long-Context Test] Prefilling " << prompt.size() << " tokens (kv_dtype="
              << opts.kv_dtype << ", dspark=" << (opts.dspark_enabled ? "on" : "off") << ")...\n";

    std::string err;
    inkling::GenerationStats st;
    std::vector<int32_t> gen_ids;
    inkling::StreamingDetokenizer detok;
    std::string text;
    if (!engine.generate(
            prompt,
            32,
            [&](int32_t tok) {
                if (is_stop_token(tok, engine)) return false;
                gen_ids.push_back(tok);
                std::string piece = detok.push_bytes(engine.tokenizer().decode_token_bytes(tok, true));
                text += piece;
                std::cout << piece << std::flush;
                return !g_interrupted.load(std::memory_order_relaxed);
            },
            st,
            &err)) {
        std::cerr << "\n[Long-Context Test] Failed: " << err << "\n";
        return 1;
    }
    text += detok.flush();
    bool pass = (text.find("947318") != std::string::npos);
    std::cout << "\n[Needle Check] found_947318=" << (pass ? "PASS" : "FAIL") << "\n";
    print_stats(st, engine, true);
    return pass ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_sigint);

    inkling::RuntimeOptions opts;
    std::string prompt_text;
    std::string prompt_file;
    std::string system_prompt;
    bool raw_mode = false;
    bool effort_explicit = false;
    int32_t profile_m_iters = 0;
    bool profile_moe = false;
    std::string profile_moe_variant;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "-m" || arg == "--model-dir") {
            opts.model_dir = need_val(arg.c_str());
        } else if (arg == "--dspark-gguf") {
            opts.dspark_gguf_path = need_val(arg.c_str());
        } else if (arg == "--shaders-dir") {
            opts.shaders_dir = need_val(arg.c_str());
        } else if (arg == "--max-context") {
            opts.max_context = std::clamp(std::atoi(need_val("--max-context")), 128, 1048576);
        } else if (arg == "--kv-dtype") {
            opts.kv_dtype = need_val("--kv-dtype");
            if (opts.kv_dtype != "bf16" && opts.kv_dtype != "fp8") {
                std::cerr << "Invalid --kv-dtype '" << opts.kv_dtype << "' (expected bf16 or fp8)\n";
                return 2;
            }
        } else if (arg == "--dspark") {
            std::string val = need_val("--dspark");
            if (val == "on" || val == "1" || val == "true") opts.dspark_enabled = true;
            else if (val == "off" || val == "0" || val == "false") opts.dspark_enabled = false;
            else {
                std::cerr << "Invalid --dspark '" << val << "' (expected on or off)\n";
                return 2;
            }
        } else if (arg == "--no-dspark") {
            opts.dspark_enabled = false;
        } else if (arg == "--dspark-dynhorizon") {
            opts.dspark_dynhorizon = true;
        } else if (arg == "--no-dspark-dynhorizon") {
            opts.dspark_dynhorizon = false;
        } else if (arg == "--dspark-max-draft") {
            opts.dspark_max_draft = std::clamp(std::atoi(need_val("--dspark-max-draft")), 1, 7);
        } else if (arg == "-p" || arg == "--prompt") {
            prompt_text = need_val(arg.c_str());
        } else if (arg == "-f" || arg == "--prompt-file") {
            prompt_file = need_val(arg.c_str());
        } else if (arg == "-s" || arg == "--system") {
            system_prompt = need_val(arg.c_str());
        } else if (arg == "--raw") {
            raw_mode = true;
        } else if (arg == "--thinking") {
            opts.enable_thinking = true;
            if (!effort_explicit) opts.reasoning_effort = "0.9";
        } else if (arg == "--no-thinking") {
            opts.enable_thinking = false;
            if (!effort_explicit) opts.reasoning_effort = "0.0";
        } else if (arg == "--reasoning-effort") {
            opts.reasoning_effort = need_val("--reasoning-effort");
            effort_explicit = true;
            opts.enable_thinking = (opts.reasoning_effort != "none" && opts.reasoning_effort != "0" &&
                                    opts.reasoning_effort != "0.0");
        } else if (arg == "-n" || arg == "--max-tokens") {
            opts.max_new_tokens = std::max(1, std::atoi(need_val(arg.c_str())));
        } else if (arg == "--temp") {
            opts.temperature = std::strtof(need_val("--temp"), nullptr);
        } else if (arg == "--top-p") {
            opts.top_p = std::strtof(need_val("--top-p"), nullptr);
        } else if (arg == "--top-k") {
            opts.top_k = std::atoi(need_val("--top-k"));
        } else if (arg == "--seed") {
            opts.seed = std::strtoull(need_val("--seed"), nullptr, 10);
        } else if (arg == "--bench") {
            opts.bench = true;
        } else if (arg == "--bench-prompt") {
            opts.bench_prompt_len = std::max(8, std::atoi(need_val("--bench-prompt")));
        } else if (arg == "--bench-gen") {
            opts.bench_gen_len = std::max(1, std::atoi(need_val("--bench-gen")));
        } else if (arg == "--long-context-test") {
            opts.long_context_test_len = std::atoi(need_val("--long-context-test"));
        } else if (arg == "--profile-moe") {
            profile_moe_variant = need_val("--profile-moe");
            if (profile_moe_variant == "base") profile_moe_variant.clear();
            profile_moe = true;
        } else if (arg == "--profile-m") {
            profile_m_iters = std::max(1, std::atoi(need_val("--profile-m")));
        } else if (arg == "--gpu-timings") {
            opts.gpu_timings = true;
        } else if (arg == "-v" || arg == "--verbose") {
            opts.verbose = true;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file);
        if (!ifs) {
            std::cerr << "Failed to open prompt file: " << prompt_file << "\n";
            return 1;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        prompt_text = oss.str();
    }

    inkling::InklingEngine engine;
    std::string err;
    if (!engine.init(opts.model_dir, opts.dspark_gguf_path, opts, &err)) {
        std::cerr << "Engine initialization failed: " << err << "\n";
        return 1;
    }

    if (profile_moe) {
        std::string perr;
        if (!engine.profile_moe(5, profile_moe_variant, &perr)) {
            std::cerr << "Profile failed: " << perr << "\n";
            return 1;
        }
        return 0;
    }
    if (profile_m_iters > 0) {
        std::vector<int32_t> prompt;
        auto seed_ids = engine.tokenizer().encode(
            "Analyzing looped MoE sparse attention bandwidth and DSpark Markov speculation on Apple M4 Max. ", false);
        while (static_cast<int32_t>(prompt.size()) < opts.bench_prompt_len) {
            for (int32_t id : seed_ids) {
                prompt.push_back(id);
                if (static_cast<int32_t>(prompt.size()) >= opts.bench_prompt_len) break;
            }
        }
        std::string perr;
        if (!engine.profile_forward(prompt, profile_m_iters, &perr)) {
            std::cerr << "Profile failed: " << perr << "\n";
            return 1;
        }
        return 0;
    }
    if (opts.bench) {
        return run_benchmark(engine, opts);
    }
    if (opts.long_context_test_len > 0) {
        return run_long_context_test(engine, opts);
    }

    auto run_single_prompt = [&](const std::vector<int32_t>& ids) -> bool {
        inkling::GenerationStats st;
        inkling::StreamingDetokenizer detok;
        bool in_thinking = false;
        const int32_t tok_thinking = engine.tokenizer().token_to_id("<|content_thinking|>");
        const int32_t tok_text = engine.tokenizer().token_to_id("<|content_text|>");
        const int32_t tok_end_msg = engine.tokenizer().token_to_id("<|end_message|>");
        const bool dump_tokens = std::getenv("INK_DUMP_TOKENS") != nullptr;

        bool ok = engine.generate(
            ids,
            opts.max_new_tokens,
            [&](int32_t tok) {
                if (dump_tokens) std::cerr << tok << "\n";
                if (is_stop_token(tok, engine)) return false;
                if (!raw_mode && engine.tokenizer().is_special_token(tok)) {
                    if (tok == tok_thinking) {
                        in_thinking = true;
                        if (opts.enable_thinking || opts.verbose) {
                            std::cout << "\n[Thinking]\n" << std::flush;
                        }
                    } else if (tok == tok_text) {
                        in_thinking = false;
                    } else if (tok == tok_end_msg) {
                        if (in_thinking && (opts.enable_thinking || opts.verbose)) {
                            std::cout << "\n[/Thinking]\n" << std::flush;
                        }
                        in_thinking = false;
                    }
                    return !g_interrupted.load(std::memory_order_relaxed);
                }
                std::string piece = detok.push_bytes(engine.tokenizer().decode_token_bytes(tok, !raw_mode));
                if (!piece.empty() && (!in_thinking || opts.enable_thinking || opts.verbose || raw_mode)) {
                    std::cout << piece << std::flush;
                }
                return !g_interrupted.load(std::memory_order_relaxed);
            },
            st,
            &err);
        std::string tail = detok.flush();
        if (!tail.empty()) std::cout << tail << std::flush;
        if (!ok) {
            std::cerr << "\nGeneration failed: " << err << "\n";
            return false;
        }
        print_stats(st, engine, opts.gpu_timings || opts.verbose);
        return true;
    };

    if (!prompt_text.empty()) {
        auto ids = build_prompt_ids(engine.tokenizer(), system_prompt, prompt_text, raw_mode, opts.reasoning_effort);
        if (opts.verbose) {
            std::cerr << "[Prompt] tokens=" << ids.size() << "\n";
        }
        return run_single_prompt(ids) ? 0 : 1;
    }

    // Interactive chat loop
    std::cout << "Inkling-2-Mini M4 Max Interactive Mode (dspark="
              << (engine.has_dspark() && opts.dspark_enabled ? "on" : "off")
              << ", kv=" << opts.kv_dtype << ", max_ctx=" << opts.max_context
              << "). Type /quit to exit.\n";
    std::vector<inkling::ChatMessage> history;
    if (!system_prompt.empty()) {
        history.push_back({"system", system_prompt});
    }

    std::string line;
    while (!g_interrupted.load(std::memory_order_relaxed)) {
        std::cout << "\n> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/reset") {
            history.clear();
            if (!system_prompt.empty()) history.push_back({"system", system_prompt});
            engine.reset();
            std::cout << "[Conversation reset]\n";
            continue;
        }
        if (line.empty()) continue;

        history.push_back({"user", line});
        auto ids = raw_mode ? engine.tokenizer().encode(line, true)
                            : engine.tokenizer().encode_chat(history, opts.reasoning_effort);
        engine.reset();

        std::string reply_text;
        inkling::StreamingDetokenizer detok;
        inkling::GenerationStats st;
        bool in_thinking = false;
        const int32_t tok_thinking = engine.tokenizer().token_to_id("<|content_thinking|>");
        const int32_t tok_text = engine.tokenizer().token_to_id("<|content_text|>");
        const int32_t tok_end_msg = engine.tokenizer().token_to_id("<|end_message|>");

        if (!engine.generate(
                ids,
                opts.max_new_tokens,
                [&](int32_t tok) {
                    if (is_stop_token(tok, engine)) return false;
                    if (!raw_mode && engine.tokenizer().is_special_token(tok)) {
                        if (tok == tok_thinking) in_thinking = true;
                        else if (tok == tok_text || tok == tok_end_msg) in_thinking = false;
                        return !g_interrupted.load(std::memory_order_relaxed);
                    }
                    std::string piece = detok.push_bytes(engine.tokenizer().decode_token_bytes(tok, !raw_mode));
                    if (!in_thinking || opts.enable_thinking) {
                        reply_text += piece;
                        std::cout << piece << std::flush;
                    }
                    return !g_interrupted.load(std::memory_order_relaxed);
                },
                st,
                &err)) {
            std::cerr << "\nError: " << err << "\n";
            break;
        }
        reply_text += detok.flush();
        if (!raw_mode) {
            history.push_back({"assistant", reply_text});
        }
        print_stats(st, engine, opts.gpu_timings || opts.verbose);
    }

    return 0;
}
