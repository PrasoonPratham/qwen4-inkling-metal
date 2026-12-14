# Custom Apple Silicon C++20 & Metal Inference Engines (Qwen4-35B-A3B & Inkling-2-Mini)

Zero-dependency **C++20 / Objective-C++20 + native Apple9 Metal (MSL 3.2)** inference engines built from scratch for **Apple M4 Max** (unified memory, 40-core GPU, native `bfloat` & `simdgroup_matrix`), supporting **full 1,048,576-token (1M) context** and lossless speculative decoding.

## Engines Included

### 1. `qwen4` — Qwen4-35B-A3B Full-Precision BF16 (`src/`, `shaders/`, `include/qwen4/`)
- **Zero-copy `mmap` `.safetensors` loader** directly mapping GPU segments via `newBufferWithBytesNoCopy:` (skipping vision tensors).
- **Hybrid 40-layer backbone**:
  - 30 **Gated DeltaNet** linear-attention layers (FP32 recurrent states, chunked `simdgroup_matrix` prefill).
  - 10 **Qwen Sparse Attention (QSA)** layers (MQA block-4 indexer + Top-512 radix selection + dynamically grown paged KV up to 1,048,576 tokens with `--kv-dtype bf16|fp8`).
  - **256-expert Top-8 + 1 shared MoE** (`simdgroup_matrix` prefill & active-worklist `M=2..8` verify) and **Hyper-Connections (`hc_count=4`)**.
- **Layer-2 PLE/Engram CPU offload**: 38.15 GiB n-gram embedding table stays `mmap`'d (`MADV_RANDOM`) on CPU with 8-thread async lookup overlapped during Layers 0–1 via `MTLSharedEvent`.
- **Built-in MTP + DFlash2 + DSpark DynHorizon**: lossless confidence-scheduled speculative decoding (`--spec dflash2|mtp|off`, `--dspark-dynhorizon`).
- Architecture notes: [docs/architecture_spec.md](docs/architecture_spec.md), [docs/dflash2_spec.md](docs/dflash2_spec.md).

### 2. `inkling` — Inkling-2-Mini Looped MoE + Native DSpark (`inkling/`)
- **Zero-copy `mmap` cross-format loader**: reads MLX `NVFP4` (group-16) + `MXFP8` (`UE8M0`, group-32) + `MLX-8bit` affine `.safetensors` alongside `dspark-Inkling-2-Mini-Q8_0.gguf`.
- **24 physical -> 48 logical looped transformer** (`0..5 -> 3x(6..17) -> 18..23`, rank-64 loop controllers, block `attn_res`, static/dynamic `sconv`, `d_rel=16`, 20 SWA-1024 + 4 global layers up to 1,048,576 tokens with `--kv-dtype bf16|fp8`, 128-expert Top-8 SoftcappedSwiGLU).
- **Native Metal DSpark drafter**: 3-layer parallel backbone + Markov `rnn_hidden` head + DynHorizon adaptive horizon & exact state rollback.
- Architecture notes: [inkling/docs/inkling2_spec.md](inkling/docs/inkling2_spec.md).

---

## Build (macOS Apple Silicon)

### Qwen4-35B-A3B
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

### Inkling-2-Mini
```bash
cmake -S inkling -B inkling/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build inkling/build -j 8
```

---

## Run & Test

```bash
# Qwen4 kernel tests
./build/test_kernels --quick

# Qwen4 interactive chat (BF16 weights, 1M context, FP8 KV + DFlash2 + DynHorizon)
./build/qwen4 --model-dir model --dflash-dir model/dflash2 --spec dflash2 --dspark-dynhorizon --max-context 1048576 --kv-dtype fp8

# Qwen4 built-in MTP mode
./build/qwen4 --model-dir model --spec mtp --max-context 1048576 --kv-dtype fp8

# Inkling kernel tests
./inkling/build/tests/test_kernels --quick

# Inkling interactive chat (with DSpark Q8_0 GGUF)
./inkling/build/inkling \
  --model-dir /path/to/Inkling-2-Mini-MLX-8bit \
  --dspark-gguf /path/to/dspark-Inkling-2-Mini-Q8_0.gguf \
  --dspark on --dspark-dynhorizon --max-context 1048576 --kv-dtype fp8
```
