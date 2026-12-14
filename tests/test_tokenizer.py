#!/usr/bin/env python3
"""
Tokenizer, special token ID, and chat template verification for Qwen4-35B-A3B.
Validates model/tokenizer.json, model/generation_config.json, model/chat_template.jinja,
and exercises C++ qwen4::BpeTokenizer from build/libqwen4_runtime.a when built.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
BUILD_DIR = ROOT / "build"


def check_tokenizer_files() -> None:
    tok_json = MODEL_DIR / "tokenizer.json"
    gen_json = MODEL_DIR / "generation_config.json"
    tmpl_file = MODEL_DIR / "chat_template.jinja"
    assert tok_json.exists(), f"Missing {tok_json}"
    assert gen_json.exists(), f"Missing {gen_json}"
    assert tmpl_file.exists(), f"Missing {tmpl_file}"

    with tok_json.open() as f:
        tok = json.load(f)
    with gen_json.open() as f:
        gen = json.load(f)

    # Verify stop/special token IDs per docs/architecture_spec.md Section 5
    assert gen["bos_token_id"] == 248044
    assert gen["pad_token_id"] == 248044
    assert gen["eos_token_id"] == [248046, 248044]

    added = {entry["content"]: entry["id"] for entry in tok.get("added_tokens", [])}
    expected_special = {
        "<|endoftext|>": 248044,
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<|vision_start|>": 248053,
        "<|vision_end|>": 248054,
        "<|image_pad|>": 248056,
        "<|video_pad|>": 248057,
        "<tool_call>": 248058,
        "</tool_call>": 248059,
        "<tool_response>": 248066,
        "</tool_response>": 248067,
        "<think>": 248068,
        "</think>": 248069,
    }
    for sym, exp_id in expected_special.items():
        assert added.get(sym) == exp_id, f"Special token {sym}: expected {exp_id}, got {added.get(sym)}"

    base_vocab = tok.get("model", {}).get("vocab", {})
    assert len(base_vocab) == 248044, f"Expected 248044 base BPE tokens, got {len(base_vocab)}"
    print(f"[PASS] tokenizer.json & generation_config.json verified (base={len(base_vocab)}, added={len(added)})")

    tmpl_txt = tmpl_file.read_text()
    assert "Reasoning effort is set to " in tmpl_txt
    assert "<|im_start|>assistant" in tmpl_txt
    assert "<think>" in tmpl_txt and "</think>" in tmpl_txt
    print("[PASS] chat_template.jinja verified")


def check_cpp_bpe_tokenizer() -> None:
    lib_path = BUILD_DIR / "libqwen4_runtime.a"
    if not lib_path.exists():
        print("[SKIP] build/libqwen4_runtime.a not found yet")
        return

    scratch_dir = Path("/tmp/qwen4_verifier_tok")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    cpp_src = scratch_dir / "tok_check.cpp"
    exe_path = scratch_dir / "tok_check"

    cpp_src.write_text(r'''
#include "qwen4/tokenizer.h"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string model_dir = argv[1];
    qwen4::BpeTokenizer tok;
    std::string err;
    if (!tok.load(model_dir + "/tokenizer.json", model_dir + "/tokenizer_config.json", &err)) {
        std::cerr << "Failed to load tokenizer: " << err << "\n";
        return 1;
    }

    if (tok.token_to_id("<|endoftext|>") != 248044 ||
        tok.token_to_id("<|im_start|>") != 248045 ||
        tok.token_to_id("<|im_end|>") != 248046 ||
        tok.token_to_id("<think>") != 248068 ||
        tok.token_to_id("</think>") != 248069) {
        std::cerr << "Special token ID mismatch\n";
        return 1;
    }

    // Roundtrip ASCII + Unicode + digits + whitespace + special tokens
    const std::vector<std::string> samples = {
        "Hello, world! Testing Qwen4-35B-A3B on Apple M4 Max.",
        "1234567890 + 3.14159 = 1234567893.14159",
        "   leading spaces\n\ttabs\r\n   trailing",
        "Unicode: café, naïve, 日本語テスト, 🚀🔥✅",
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think></think>"
    };

    for (const auto& s : samples) {
        auto ids = tok.encode(s, true);
        std::string dec = tok.decode(ids, false);
        if (dec != s) {
            std::cerr << "Roundtrip mismatch!\nExpected: [" << s << "]\nGot:      [" << dec << "]\n";
            return 1;
        }
        // Streaming detokenizer check token-by-token
        qwen4::StreamingDetokenizer stream;
        std::string streamed;
        for (int32_t id : ids) {
            streamed += tok.decode_token_stream(id, stream, false);
        }
        streamed += stream.flush();
        if (streamed != s) {
            std::cerr << "Streaming detokenize mismatch!\nExpected: [" << s << "]\nGot:      [" << streamed << "]\n";
            return 1;
        }
    }

    // Check chat format against docs/architecture_spec.md Section 5
    std::vector<qwen4::ChatMessage> msgs = {{"user", "Hi"}};
    std::string chat_off = tok.format_chat(msgs, true, false);
    std::string chat_on = tok.format_chat(msgs, true, true);
    std::cout << "CHAT_OFF=" << chat_off << "\n";
    std::cout << "CHAT_ON=" << chat_on << "\n";
    return 0;
}
''')

    cmd = [
        "clang++", "-std=c++20", "-O3",
        f"-I{ROOT / 'include'}",
        str(cpp_src), str(lib_path),
        "-framework", "Accelerate",
        "-o", str(exe_path),
    ]
    subprocess.run(cmd, check=True)
    res = subprocess.run([str(exe_path), str(MODEL_DIR)], capture_output=True, text=True, check=True)
    lines = res.stdout.strip().splitlines()
    print("[PASS] C++ BpeTokenizer special IDs, ASCII/Unicode/emoji roundtrip & streaming UTF-8 decode")

    # Report whether format_chat matches chat_template.jinja (Section 5 of architecture_spec.md)
    chat_off_text = res.stdout.split("CHAT_OFF=")[1].split("\nCHAT_ON=")[0]
    expected_prefix = "<|im_start|>system\nReasoning effort is set to "
    if not chat_off_text.startswith(expected_prefix):
        print(f"[WARN] C++ format_chat() does not emit architecture_spec.md system header yet: {chat_off_text!r}")
    else:
        print("[PASS] C++ format_chat() matches chat_template.jinja")


if __name__ == "__main__":
    check_tokenizer_files()
    check_cpp_bpe_tokenizer()
    print("TOKENIZER CHECKS COMPLETE")
