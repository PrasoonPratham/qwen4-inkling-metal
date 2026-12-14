#include "qwen4/config.h"
#include "qwen4/engine.h"
#include "qwen4/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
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

const char* spec_mode_name(qwen4::SpecMode m) {
    switch (m) {
        case qwen4::SpecMode::Off: return "off";
        case qwen4::SpecMode::Mtp: return "mtp";
        case qwen4::SpecMode::DFlash2: return "dflash2";
        case qwen4::SpecMode::Auto: return "auto";
    }
    return "unknown";
}

const char* kv_dtype_name(qwen4::KvDType dt) {
    switch (dt) {
        case qwen4::KvDType::BF16: return "bf16";
        case qwen4::KvDType::FP8: return "fp8";
    }
    return "bf16";
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n\n"
              << "Model & Runtime:\n"
              << "  -m, --model-dir <path>         Model directory (default: model)\n"
              << "  --dflash-dir <path>            DFlash2 drafter directory (default: model/dflash2)\n"
              << "  --shaders-dir <path>           Metal shaders directory\n"
              << "  --max-context <N>              Max KV/context length up to 1048576 (default: 1048576)\n"
              << "  --kv-dtype <bf16|fp8>          QSA KV cache precision (default: bf16)\n"
              << "  --no-engram                    Disable Layer-2 PLE/Engram CPU lookup (A/B testing)\n\n"
              << "Speculative Decoding:\n"
              << "  --spec <dflash2|mtp|off|auto>  Speculative mode (default: auto)\n"
              << "  --mtp / --no-mtp               Alias for --spec mtp / --spec off\n"
              << "  --mtp-k <K>                    MTP draft horizon 1..7 (default: 3)\n"
              << "  --dspark-dynhorizon            Enable DSpark DynHorizon adaptive M* (default: on)\n"
              << "  --no-dspark-dynhorizon         Disable DynHorizon (fixed max horizon)\n\n"
              << "Generation & Chat:\n"
              << "  -p, --prompt <text>            Single-turn prompt\n"
              << "  -f, --prompt-file <path>       Read prompt from file\n"
              << "  -s, --system <text>            Optional system prompt\n"
              << "  --raw                          Do not apply Qwen4 chat template\n"
              << "  --thinking / --no-thinking     Enable or disable <think> reasoning (default: off)\n"
              << "  -n, --max-tokens <N>           Max new tokens to generate (default: 1024)\n"
              << "  --temp <T>                     Sampling temperature, 0 = greedy (default: 0.0)\n"
              << "  --top-p <P>                    Nucleus sampling p (default: 0.95)\n"
              << "  --top-k <K>                    Top-k sampling (default: 20)\n"
              << "  --seed <S>                     RNG seed (default: 42)\n\n"
              << "Benchmarks & Verification:\n"
              << "  --bench                        Run throughput & GPU breakdown benchmark\n"
              << "  --bench-prompt <N>             Benchmark prompt length (default: 512)\n"
              << "  --bench-gen <N>                Benchmark generated tokens (default: 128)\n"
              << "  --long-context-test <N>        Run 1M-capable needle test & speed check at N tokens\n"
              << "  --gpu-timings                  Collect per-stage GPU timings\n"
              << "  -v, --verbose                  Verbose diagnostics\n"
              << "  -h, --help                     Show this help\n";
}

bool is_stop_token(int32_t tok, const qwen4::Qwen4Engine& engine) {
    const auto& stop_ids = engine.tokenizer().stop_ids();
    if (std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end()) return true;
    const auto& eos_ids = engine.config().eos_token_ids;
    return std::find(eos_ids.begin(), eos_ids.end(), tok) != eos_ids.end();
}

void print_stats(const qwen4::GenerationStats& st, const qwen4::Qwen4Engine& engine, bool detailed) {
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n[Stats] spec=" << spec_mode_name(st.active_spec_mode)
              << " prompt=" << st.prompt_tokens << " tok"
              << " (" << st.prefill_ms << " ms, " << st.prefill_tok_per_s << " tok/s)"
              << " | gen=" << st.generated_tokens << " tok"
              << " (" << st.decode_ms << " ms, " << st.decode_tok_per_s << " tok/s)"
              << " | eff_bw=" << st.effective_bandwidth_gb_s << " GB/s";
    if (st.active_spec_mode != qwen4::SpecMode::Off && st.mtp_drafted > 0) {
        std::cout << " | accept=" << (st.mtp_accept_rate * 100.0) << "%"
                  << " (" << st.mtp_accepted << "/" << st.mtp_drafted << ")"
                  << " tau=" << st.mean_tokens_per_step;
    }
    std::cout << " | kv_mem=" << (static_cast<double>(engine.kv_memory_bytes()) / (1024.0 * 1024.0)) << " MiB"
              << "\n";

    if (detailed) {
        const auto& g = st.stages;
        std::cout << "  [GPU Stages ms] embed=" << g.embed_ms
                  << " deltanet=" << g.deltanet_ms
                  << " qsa_idx=" << g.qsa_indexer_ms
                  << " qsa_attn=" << g.qsa_attn_ms
                  << " moe=" << g.moe_ms
                  << " engram_cpu=" << g.engram_cpu_ms
                  << " engram_gpu=" << g.engram_gpu_ms
                  << " lm_head=" << g.lm_head_ms
                  << " mtp_draft=" << g.mtp_draft_ms
                  << " dflash_draft=" << g.dflash_draft_ms
                  << " verify=" << g.mtp_verify_ms
                  << " total_gpu=" << g.total_gpu_ms << "\n";
    }
}

int run_benchmark(qwen4::Qwen4Engine& engine, qwen4::RuntimeOptions opts) {
    opts.gpu_timings = true;
    opts.temperature = 0.0f;

    // Build deterministic synthetic prompt tokens
    std::vector<int32_t> prompt;
    prompt.reserve(static_cast<size_t>(opts.bench_prompt_len));
    auto seed_ids = engine.tokenizer().encode(
        "The quick brown fox jumps over the lazy dog while analyzing sparse attention bandwidth on Apple M4 Max. ",
        false);
    if (seed_ids.empty()) seed_ids = {100, 200, 300, 400};
    while (static_cast<int32_t>(prompt.size()) < opts.bench_prompt_len) {
        for (int32_t id : seed_ids) {
            if (static_cast<int32_t>(prompt.size()) >= opts.bench_prompt_len) break;
            prompt.push_back(id);
        }
    }

    std::vector<qwen4::SpecMode> modes_to_run;
    if (opts.spec_mode == qwen4::SpecMode::Auto) {
        modes_to_run.push_back(qwen4::SpecMode::Off);
        if (engine.has_mtp()) modes_to_run.push_back(qwen4::SpecMode::Mtp);
        if (engine.has_dflash2()) modes_to_run.push_back(qwen4::SpecMode::DFlash2);
    } else {
        modes_to_run.push_back(opts.spec_mode);
    }

    std::cout << "=== Qwen4-35B-A3B BF16 Benchmark (prompt=" << opts.bench_prompt_len
              << ", gen=" << opts.bench_gen_len
              << ", engram=" << (opts.no_engram ? "OFF" : "ON")
              << ", dynhorizon=" << (opts.dspark_dynhorizon ? "ON" : "OFF") << ") ===\n";

    std::vector<qwen4::GenerationStats> results;
    for (qwen4::SpecMode mode : modes_to_run) {
        qwen4::RuntimeOptions run_opts = opts;
        run_opts.spec_mode = mode;
        run_opts.mtp_enabled = (mode != qwen4::SpecMode::Off);
        engine.set_options(run_opts);
        engine.reset(false);

        qwen4::GenerationStats st;
        std::string err;
        int32_t count = 0;
        if (!engine.generate(
                prompt,
                opts.bench_gen_len,
                [&](int32_t) {
                    ++count;
                    return !g_interrupted.load(std::memory_order_relaxed);
                },
                &st,
                &err)) {
            std::cerr << "Benchmark error (" << spec_mode_name(mode) << "): " << err << "\n";
            return 1;
        }
        results.push_back(st);
        print_stats(st, engine, true);
    }

    if (results.size() > 1) {
        std::cout << "\n--- Summary Comparison ---\n";
        std::cout << std::left << std::setw(12) << "Mode"
                  << std::right << std::setw(14) << "Prefill tok/s"
                  << std::setw(14) << "Decode tok/s"
                  << std::setw(12) << "Eff GB/s"
                  << std::setw(12) << "Accept %"
                  << std::setw(10) << "Tau" << "\n";
        std::cout << std::fixed << std::setprecision(2);
        for (const auto& st : results) {
            std::cout << std::left << std::setw(12) << spec_mode_name(st.active_spec_mode)
                      << std::right << std::setw(14) << st.prefill_tok_per_s
                      << std::setw(14) << st.decode_tok_per_s
                      << std::setw(12) << st.effective_bandwidth_gb_s
                      << std::setw(12) << (st.mtp_accept_rate * 100.0)
                      << std::setw(10) << st.mean_tokens_per_step << "\n";
        }
    }
    return 0;
}

int run_long_context_test(qwen4::Qwen4Engine& engine, qwen4::RuntimeOptions opts) {
    const int32_t target_len = std::min(opts.long_context_test_len, opts.max_context);
    if (target_len < 64) {
        std::cerr << "--long-context-test requires length >= 64\n";
        return 1;
    }

    opts.temperature = 0.0f;
    opts.gpu_timings = true;
    engine.set_options(opts);
    engine.reset(false);

    const std::string needle_key = "AZURE-FALCON-7391";
    const std::string needle_text =
        "\nIMPORTANT SECRET RECORD: The hidden verification passkey is " + needle_key + ".\n";
    const std::string filler_text =
        "The architectural specification documents hybrid DeltaNet linear recurrence and sparse block attention across 40 layers. ";
    const std::string question_text =
        "What is the exact hidden verification passkey mentioned in the text above? Reply with only the passkey.";

    auto filler_ids = engine.tokenizer().encode(filler_text, false);
    auto needle_ids = engine.tokenizer().encode(needle_text, false);
    auto prefix_ids = engine.tokenizer().encode_chat(
        {{"user", "Read the following document carefully and answer the question at the end.\n\n"}},
        false,
        false);
    // Build user body ending with question + <|im_end|>\n<|im_start|>assistant\n<think></think>
    auto suffix_ids = engine.tokenizer().encode(
        "\n\nQuestion: " + question_text + "<|im_end|>\n<|im_start|>assistant\n<think></think>",
        true);

    const int32_t body_budget = std::max<int32_t>(
        0, target_len - static_cast<int32_t>(prefix_ids.size() + suffix_ids.size()));

    std::vector<int32_t> prompt;
    prompt.reserve(static_cast<size_t>(target_len));
    prompt.insert(prompt.end(), prefix_ids.begin(), prefix_ids.end());

    const int32_t needle_pos = body_budget / 2;
    int32_t body_count = 0;
    bool needle_inserted = false;
    while (body_count < body_budget) {
        if (!needle_inserted && body_count >= needle_pos) {
            for (int32_t id : needle_ids) {
                if (body_count >= body_budget) break;
                prompt.push_back(id);
                ++body_count;
            }
            needle_inserted = true;
        }
        for (int32_t id : filler_ids) {
            if (body_count >= body_budget) break;
            prompt.push_back(id);
            ++body_count;
        }
    }
    prompt.insert(prompt.end(), suffix_ids.begin(), suffix_ids.end());

    std::cout << "=== Long-Context Needle Test (" << prompt.size() << " tokens, needle@"
              << (prefix_ids.size() + needle_pos) << ") ===\n";

    qwen4::GenerationStats st;
    std::string err;
    std::vector<int32_t> out_ids;
    qwen4::StreamingDetokenizer detok;
    std::string response;

    if (!engine.generate(
            prompt,
            64,
            [&](int32_t tok) {
                if (is_stop_token(tok, engine)) return false;
                out_ids.push_back(tok);
                std::string piece = engine.tokenizer().decode_token_stream(tok, detok, true);
                response += piece;
                std::cout << piece << std::flush;
                return !g_interrupted.load(std::memory_order_relaxed);
            },
            &st,
            &err)) {
        std::cerr << "\nLong-context test error: " << err << "\n";
        return 1;
    }
    response += detok.flush();
    std::cout << "\n";

    bool found = (response.find(needle_key) != std::string::npos);
    std::cout << "[LongContext] target_tokens=" << prompt.size()
              << " needle_found=" << (found ? "PASS" : "FAIL")
              << " gpu_alloc=" << (static_cast<double>(engine.gpu_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0)) << " GiB"
              << " kv_mem=" << (static_cast<double>(engine.kv_memory_bytes()) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    print_stats(st, engine, true);
    return found ? 0 : 2;
}

int run_interactive_chat(qwen4::Qwen4Engine& engine, const qwen4::RuntimeOptions& opts, const std::string& system_prompt) {
    std::cout << "Interactive Qwen4-35B-A3B Chat (spec=" << spec_mode_name(engine.active_spec_mode())
              << ", engram=" << (opts.no_engram ? "OFF" : "ON")
              << ", max_ctx=" << opts.max_context << "). Commands: /reset, /stats, /quit\n";

    std::vector<qwen4::ChatMessage> history;
    if (!system_prompt.empty()) {
        history.push_back({"system", system_prompt});
    }
    qwen4::GenerationStats last_stats{};
    bool first_turn = true;
    bool prev_ended_with_stop = true;
    std::string line;

    while (!g_interrupted.load(std::memory_order_relaxed)) {
        std::cout << "\n> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/reset") {
            engine.reset(true);
            history.clear();
            if (!system_prompt.empty()) history.push_back({"system", system_prompt});
            first_turn = true;
            prev_ended_with_stop = true;
            std::cout << "[Conversation reset]\n";
            continue;
        }
        if (line == "/stats") {
            print_stats(last_stats, engine, true);
            continue;
        }
        if (line.empty()) continue;

        std::vector<int32_t> turn_tokens;
        if (first_turn) {
            history.push_back({"user", line});
            turn_tokens = engine.tokenizer().encode_chat(history, true, opts.enable_thinking);
            first_turn = false;
        } else {
            // Incremental ChatML turn appended to live KV cache (pending_token already holds <|im_end|> if stopped on EOS)
            std::string turn_text = (prev_ended_with_stop ? "" : "<|im_end|>");
            turn_text += "\n<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n<think>";
            if (!opts.enable_thinking) turn_text += "</think>";
            turn_tokens = engine.tokenizer().encode(turn_text, true);
        }

        qwen4::StreamingDetokenizer detok;
        std::string assistant_reply;
        std::string err;
        g_interrupted.store(false, std::memory_order_relaxed);
        prev_ended_with_stop = false;

        if (!engine.generate(
                turn_tokens,
                opts.max_new_tokens,
                [&](int32_t tok) {
                    if (is_stop_token(tok, engine)) {
                        prev_ended_with_stop = true;
                        return false;
                    }
                    std::string piece = engine.tokenizer().decode_token_stream(tok, detok, true);
                    assistant_reply += piece;
                    std::cout << piece << std::flush;
                    return !g_interrupted.load(std::memory_order_relaxed);
                },
                &last_stats,
                &err)) {
            std::cerr << "\nGeneration error: " << err << "\n";
            return 1;
        }
        std::string tail = detok.flush();
        assistant_reply += tail;
        std::cout << tail << "\n";

        if (opts.verbose) {
            print_stats(last_stats, engine, opts.gpu_timings);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_sigint);

    qwen4::RuntimeOptions opts;
    std::string prompt;
    std::string prompt_file;
    std::string system_prompt;
    bool raw_prompt = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "-m" || arg == "--model-dir") {
            opts.model_dir = need_val(arg.c_str());
        } else if (arg == "--dflash-dir") {
            opts.dflash_dir = need_val(arg.c_str());
        } else if (arg == "--shaders-dir") {
            opts.shaders_dir = need_val(arg.c_str());
        } else if (arg == "-p" || arg == "--prompt") {
            prompt = need_val(arg.c_str());
        } else if (arg == "-f" || arg == "--prompt-file") {
            prompt_file = need_val(arg.c_str());
        } else if (arg == "-s" || arg == "--system") {
            system_prompt = need_val(arg.c_str());
        } else if (arg == "--raw") {
            raw_prompt = true;
        } else if (arg == "--thinking") {
            opts.enable_thinking = true;
        } else if (arg == "--no-thinking") {
            opts.enable_thinking = false;
        } else if (arg == "-n" || arg == "--max-tokens") {
            opts.max_new_tokens = std::atoi(need_val(arg.c_str()));
        } else if (arg == "--max-context") {
            opts.max_context = std::min(1048576, std::max(1, std::atoi(need_val(arg.c_str()))));
        } else if (arg == "--kv-dtype") {
            std::string dt = need_val("--kv-dtype");
            if (dt == "bf16") {
                opts.kv_dtype = qwen4::KvDType::BF16;
            } else if (dt == "fp8") {
                opts.kv_dtype = qwen4::KvDType::FP8;
            } else {
                std::cerr << "Invalid --kv-dtype '" << dt << "' (expected bf16|fp8)\n";
                return 1;
            }
        } else if (arg == "--spec") {
            std::string mode = need_val("--spec");
            if (mode == "off") {
                opts.spec_mode = qwen4::SpecMode::Off;
                opts.mtp_enabled = false;
            } else if (mode == "mtp") {
                opts.spec_mode = qwen4::SpecMode::Mtp;
                opts.mtp_enabled = true;
            } else if (mode == "dflash2") {
                opts.spec_mode = qwen4::SpecMode::DFlash2;
                opts.mtp_enabled = true;
            } else if (mode == "auto") {
                opts.spec_mode = qwen4::SpecMode::Auto;
                opts.mtp_enabled = true;
            } else {
                std::cerr << "Invalid --spec mode '" << mode << "' (expected dflash2|mtp|off|auto)\n";
                return 1;
            }
        } else if (arg == "--mtp") {
            opts.spec_mode = qwen4::SpecMode::Mtp;
            opts.mtp_enabled = true;
        } else if (arg == "--no-mtp") {
            opts.spec_mode = qwen4::SpecMode::Off;
            opts.mtp_enabled = false;
        } else if (arg == "--mtp-k") {
            opts.mtp_k = std::min(7, std::max(1, std::atoi(need_val("--mtp-k"))));
        } else if (arg == "--dspark-dynhorizon") {
            opts.dspark_dynhorizon = true;
        } else if (arg == "--no-dspark-dynhorizon") {
            opts.dspark_dynhorizon = false;
        } else if (arg == "--no-engram") {
            opts.no_engram = true;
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
            opts.gpu_timings = true;
        } else if (arg == "--bench-prompt") {
            opts.bench_prompt_len = std::max(1, std::atoi(need_val("--bench-prompt")));
        } else if (arg == "--bench-gen") {
            opts.bench_gen_len = std::max(1, std::atoi(need_val("--bench-gen")));
        } else if (arg == "--long-context-test") {
            opts.long_context_test_len = std::max(1, std::atoi(need_val("--long-context-test")));
        } else if (arg == "--gpu-timings") {
            opts.gpu_timings = true;
        } else if (arg == "-v" || arg == "--verbose") {
            opts.verbose = true;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!prompt_file.empty()) {
        std::ifstream pfs(prompt_file, std::ios::binary);
        if (!pfs) {
            std::cerr << "Failed to open prompt file: " << prompt_file << "\n";
            return 1;
        }
        std::ostringstream ss;
        ss << pfs.rdbuf();
        prompt = ss.str();
    }

    qwen4::Qwen4Engine engine;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!engine.init(opts.model_dir, opts, &err)) {
        std::cerr << "Engine initialization failed: " << err << "\n";
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    if (opts.verbose || opts.bench || opts.long_context_test_len > 0) {
        double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "[Init] Loaded in " << std::fixed << std::setprecision(1) << load_ms
                  << " ms | spec=" << spec_mode_name(engine.active_spec_mode())
                  << " | kv=" << kv_dtype_name(opts.kv_dtype)
                  << " | dflash2=" << (engine.has_dflash2() ? "yes" : "no")
                  << " | mtp=" << (engine.has_mtp() ? "yes" : "no")
                  << " | gpu_alloc=" << (static_cast<double>(engine.gpu_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0))
                  << " GiB\n";
    }

    if (opts.bench) {
        return run_benchmark(engine, opts);
    }

    if (opts.long_context_test_len > 0) {
        return run_long_context_test(engine, opts);
    }

    if (!prompt.empty()) {
        std::vector<int32_t> prompt_tokens;
        if (raw_prompt) {
            prompt_tokens = engine.tokenizer().encode(prompt, true);
        } else {
            std::vector<qwen4::ChatMessage> msgs;
            if (!system_prompt.empty()) msgs.push_back({"system", system_prompt});
            msgs.push_back({"user", prompt});
            prompt_tokens = engine.tokenizer().encode_chat(msgs, true, opts.enable_thinking);
        }

        qwen4::StreamingDetokenizer detok;
        qwen4::GenerationStats st;
        if (!engine.generate(
                prompt_tokens,
                opts.max_new_tokens,
                [&](int32_t tok) {
                    if (is_stop_token(tok, engine)) return false;
                    std::cout << engine.tokenizer().decode_token_stream(tok, detok, true) << std::flush;
                    return !g_interrupted.load(std::memory_order_relaxed);
                },
                &st,
                &err)) {
            std::cerr << "\nGeneration error: " << err << "\n";
            return 1;
        }
        std::cout << detok.flush() << "\n";
        print_stats(st, engine, opts.gpu_timings || opts.verbose);
        return 0;
    }

    return run_interactive_chat(engine, opts, system_prompt);
}
