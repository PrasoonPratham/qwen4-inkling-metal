# Qwen4-35B-A3B Exact Architecture & Tensor Specification

**Source checkpoint:** `OpenUncensored/Qwen4-35B-A3B-Uncensored` (identical `config.json`, `model.safetensors.index.json`, and 1,466-tensor layout/shapes/dtypes to `Qwen/Qwen4-35B-A3B`).  
**Precision:** Full `BF16` (`1,463` `BF16` tensors + `3` `I64` PLE hash metadata tensors = `1,466` tensors across `33` safetensors shards, `113,646,722,552` bytes / `105.84 GiB`).  
**Reference sources verified:** `huggingface/transformers` (`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, `configuration_qwen4_moe.py`, `src/transformers/masking_utils.py`), `sgl-project/sglang` (`qwen4_exp.py`, `qwen4_exp_mtp.py`), `ggml-org/llama.cpp` (`src/models/qwen4exp.cpp`), and all 33 safetensors headers of `OpenUncensored/Qwen4-35B-A3B-Uncensored`.

---

## 1. High-Level Model Configuration (`model/config.json`)

| Parameter | Value | Notes |
|---|---:|---|
| `model_type` | `qwen4_moe` / `qwen4_moe_text` | Multimodal wrapper; text-only inference skips `model.visual.*` |
| `vocab_size` | `248320` | `248,044` base BPE tokens + `276` special/reserved |
| `hidden_size` ($D$) | `2048` | Per-stream hidden dimension |
| `hc_count` ($H_c$) | `4` | Parallel Hyper-Connection residual streams (`hc_dim = 4 * 2048 = 8192`) |
| `hc_lowrank` ($R_{hc}$) | `256` | Hyper-Connection low-rank mixer bottleneck |
| `num_hidden_layers` ($L$) | `40` | 0-indexed `0..39` |
| `full_attention_interval` | `4` | Layers `3, 7, 11, 15, 19, 23, 27, 31, 35, 39` (`(i+1) % 4 == 0`) are QSA (`indexed_attention`); all other 30 layers are Gated DeltaNet (`linear_attention`) |
| `max_position_embeddings` | `1048576` | Native 1M context |
| `rms_norm_eps` | `1e-6` | Used across all RMSNorm and L2-norm ops |
| `tie_word_embeddings` | `false` | Separate `embed_tokens.weight` and `lm_head.weight` |
| `hidden_act` | `silu` | SwiGLU & conv1d activation |
| `output_gate_type` | `sigmoid` | Linear attention `RMSNormGated` output gate activation |

---

## 2. Memory Classification & Shard Layout (for Zero-Copy `mmap`)

Total weight bytes across 33 shards: `113,646,523,896` tensor bytes (`113,646,722,552` file bytes including headers).

| Category | Count | Bytes (GiB) | Shards | Placement Rule |
|---|---:|---:|---|---|
| `GPU_TRUNK` | 974 | `65.263 GiB` | `model-00011`..`model-00033` | `mmap` + `newBufferWithBytesNoCopy:` (16 KB page-aligned) |
| `GPU_MTP` | 31 | `1.599 GiB` | `model-00031`..`model-00033` | `mmap` + `newBufferWithBytesNoCopy:` |
| `CPU_ENGRAM` | 128 | `38.148 GiB` | `model-00001`..`model-00011` | **CPU `mmap` (`MADV_RANDOM`) ONLY — NEVER pinned in GPU VRAM** |
| `SKIP_VISION` | 333 | `0.832 GiB` | `model-00011`, `00031`..`00033` | Ignored / skipped at load time (`model.visual.*`) |

> **CRITICAL SHARD-11 SPLIT:**
> - Shards `00001`..`00010` contain **exclusively** `CPU_ENGRAM` (`shard_0`..`shard_119`).
> - `model-00011-of-00033.safetensors` is mixed:
>   - Data offsets `[0, 1,077,952,512)`: 3 `GPU_TRUNK` tensors (`layers.0.attn_hyper_connection.hc_norm.weight`, `layers.0.mlp.experts.gate_up_proj`, `layers.0.mlp_hyper_connection.input_mix_weight_down.weight`).
>   - Data offsets `[1,077,952,512, 3,638,009,856)`: 8 `CPU_ENGRAM` tensors (`shard_120`..`shard_127`).
>   - Data offsets `[3,638,009,856, 3,657,860,512)`: 7 `SKIP_VISION` tensors.
>   Only map the trunk prefix of shard 11 (or keep shard 11's Engram bytes unmapped in GPU) so the 2.38 GiB Engram portion is not wired on GPU.
> - Shards `00012`..`00030` contain **exclusively** `GPU_TRUNK` tensors.
> - Shards `00031`..`00033` contain `GPU_TRUNK` + `GPU_MTP` + `SKIP_VISION` (+ the 3 small `I64` PLE metadata tensors & small PLE projections/norms in `00032`–`00033`).
> - Note: `safetensors` data offsets are relative to `8 + header_len`, which is NOT necessarily 16 KB aligned. Map each shard from `file_offset = 0` (`mmap` page-aligned) and pass `8 + header_len + data_offsets[0]` as `byte_offset` into Metal kernels (or align buffer base).

---

## 3. Exact Mathematical Formulations

### 3.1 RMSNorm Variants (CRITICAL: `(1 + w)` vs `w`)

There are **two distinct RMSNorm classes** in Qwen4:

1. **`Qwen4MoeTextRMSNorm` (1 + w centered)** — used by **ALL** norms **except** `linear_attn.norm`:
   - Used for: `attn_hyper_connection.hc_norm`, `mlp_hyper_connection.hc_norm`, `hyper_connection_mixer.hc_norm`, `ple.norm_key`, `ple.norm_query`, `ple.norm_conv`, `self_attn.q_norm`, `self_attn.k_norm`, `self_attn.indexer.q_layernorm`, `self_attn.indexer.k_layernorm`, `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden`, `mtp.layers.0.*`, `mtp.hyper_connection_mixer.hc_norm`.
   - When `group_size` is specified (all `hc_norm` and `ple.norm_*` have `hidden_size=8192, group_size=2048`), RMS is computed independently over each contiguous `2048`-element stream, then scaled elementwise by `1.0f + float(w[i])`:
     $$\text{RMSNorm}_{1+w}(x)_i = \left(\frac{x_i}{\sqrt{\frac{1}{G}\sum_{j \in \text{group}(i)} x_j^2 + \epsilon}}\right) \cdot (1.0 + w_i), \quad \epsilon = 10^{-6}$$
   - Computed in **FP32**, then cast back to `BF16` (`output.type_as(x)`).
   - **MTP `pre_fc_norm_hidden` Exception (`group_size = None`):** `mtp.pre_fc_norm_hidden` (`[8192]`) normalizes over the **entire 8192-dim vector globally** ($G = 8192$), NOT per-2048 stream! (Verified in `sglang/qwen4_exp_mtp.py` and `llama.cpp/qwen4exp.cpp`.)

2. **`Qwen4MoeTextRMSNormGated` (`w` centered, NOT `1 + w`)** — used **ONLY** by `linear_attn.norm` (`[128]`):
   - Initialized to `ones`, so scaling factor is $w_i$ directly (NOT $1 + w_i$):
     $$y_i = \text{BF16}\!\left(\frac{x_i}{\sqrt{\frac{1}{128}\sum_{j=0}^{127} x_j^2 + \epsilon}}\right) \cdot w_i \cdot \sigma(z_i)$$
     In FP32 kernel arithmetic: compute RMS in FP32, multiply by `w[i]` and `sigmoid(float(z[i]))`, cast to BF16. (`config.output_gate_type == "sigmoid"`).

---

### 3.2 Hyper-Connections / GatedResidual (`hc_count = 4, hc_lowrank = 256`)

The hidden state maintained across layers is a 4-stream residual tensor $X \in \mathbb{R}^{B \times S \times 4 \times 2048}$ (flattened to `[B, S, 8192]`):
- **Initial state:** $X^{(0)} = \text{repeat}_4(\text{embed\_tokens}(\text{input\_ids})) \in \mathbb{R}^{B \times S \times 8192}$.
- **Pre-block mixing (`use_combine = true`):**
  1. $\hat{X} = \text{GroupedRMSNorm}_{1+w,\ G=2048}(X;\ w_{\text{hc\_norm}}) \in \mathbb{R}^{B \times S \times 8192}$
  2. $u = \text{SiLU}\!\left(\frac{1}{4}\, \hat{X}\, W_{\text{down}}^T\right) \in \mathbb{R}^{B \times S \times 256}$, where $W_{\text{down}} \in \mathbb{R}^{256 \times 8192}$
  3. $\alpha_{\text{mix}} = \sigma\!\left(u\, W_{\text{up}}^T\right) \in \mathbb{R}^{B \times S \times 4 \times 2048}$, where $W_{\text{up}} \in \mathbb{R}^{8192 \times 256}$
  4. $h_{\text{in}} = \frac{1}{4}\sum_{c=0}^{3} \alpha_{\text{mix}, c} \odot \hat{X}_c \in \mathbb{R}^{B \times S \times 2048}$
  5. $\beta_{\text{inj}} = 2\,\sigma\!\left(\frac{1}{4}\, \hat{X}\, W_{\text{inject}}^T\right) \in \mathbb{R}^{B \times S \times 4}$, where $W_{\text{inject}} \in \mathbb{R}^{4 \times 8192}$
- **Post-block residual injection:** given block output $y \in \mathbb{R}^{B \times S \times 2048}$:
  $$X^{\text{next}}_c = X_c + \beta_{\text{inj}, c} \cdot y \quad \forall c \in \{0, 1, 2, 3\}$$
- **Final `hyper_connection_mixer` (`use_combine = false`):**
  - Runs steps 1–4 above on $X^{(40)}$ (no `block_inject_weight`), producing final `hidden_states` $\in \mathbb{R}^{B \times S \times 2048}$ directly into `lm_head.weight` (`[248320, 2048]`). There is NO separate final RMSNorm.

---

### 3.3 RoPE (Interleaved M-RoPE / Partial Rotary)

- `head_dim = 256`, `partial_rotary_factor = 0.25` $\implies$ `rotary_dim = 64` (first 64 dims of each 256-dim Q/K head, and first 64 dims of each 128-dim QSA indexer Q/K head!). Dimensions `[64..head_dim)` pass through unrotated (`q_nope`, `k_nope`).
- `rope_theta = 10000000.0`, `attention_scaling = 1.0`.
- `mrope_section = [11, 11, 10]`, `mrope_interleaved = true`.
- **For text-only inputs:** all 3 spatial/temporal position IDs $(T, H, W)$ equal `pos` (`0, 1, 2, ...`), so interleaved recomposition reduces identically to standard 64-dim NeoX half-rotation:
  $$\text{inv\_freq}_k = \frac{1}{10000000^{2k / 64}}, \quad k = 0, \dots, 31$$
  $$\theta_k = \text{pos} \cdot \text{inv\_freq}_k, \quad \text{cos} = [\cos\theta, \cos\theta], \quad \text{sin} = [\sin\theta, \sin\theta] \in \mathbb{R}^{64}$$
  $$x'_{0..31} = x_{0..31}\cos\theta - x_{32..63}\sin\theta, \quad x'_{32..63} = x_{32..63}\cos\theta + x_{0..31}\sin\theta$$

---

### 3.4 Gated DeltaNet (`linear_attention` — 30 Layers)

Applies to layers $l \in \{0..39\} \setminus \{3, 7, 11, 15, 19, 23, 27, 31, 35, 39\}$.

- **Dimensions:** `num_k_heads = 16`, `head_k_dim = 128` (`key_dim = 2048`), `num_v_heads = 32`, `head_v_dim = 128` (`value_dim = 4096`), `conv_dim = 2*2048 + 4096 = 8192`, `conv_kernel_size = 4`.
- **Projections (no bias):**
  - `mixed_qkv = in_proj_qkv(h)` (`[8192, 2048]`) $\to$ `[B, S, 8192]`
  - `z = in_proj_z(h)` (`[4096, 2048]`) $\to$ `[B, S, 32, 128]`
  - `b = in_proj_b(h)` (`[32, 2048]`) $\to$ `[B, S, 32]`
  - `a = in_proj_a(h)` (`[32, 2048]`) $\to$ `[B, S, 32]`
- **Causal Depthwise Conv1D:**
  - Weight `conv1d.weight`: `BF16 [8192, 1, 4]`, **no bias**, causal window of length 4 (state stores last 3 tokens `[8192, 3]` per layer), followed by **SiLU**:
    $$\text{conv\_out}[c, t] = \text{SiLU}\!\left(\sum_{k=0}^{3} w[c, k] \cdot \text{mixed\_qkv}[c, t - 3 + k]\right)$$
  - Split `conv_out` into: `Q` (`2048`, `[16, 128]`), `K` (`2048`, `[16, 128]`), `V` (`4096`, `[32, 128]`).
- **GVA Head Expansion, L2 Norm, Decay & Beta:**
  - Repeat `Q` and `K` `2x` (`repeat_interleave(2)` so key head $h//2$ pairs with value head $h \in \{0..31\}$).
  - In **FP32**:
    $$q_t = \frac{\text{L2Norm}(Q_t)}{\sqrt{128}}, \quad k_t = \text{L2Norm}(K_t), \quad \text{where } \text{L2Norm}(x) = \frac{x}{\sqrt{\sum_i x_i^2 + 10^{-6}}}$$
    $$\beta_t = \sigma(b_t) \in (0, 1)^{32}, \quad g_t = -\exp(\text{float}(A_{\text{log}})) \cdot \text{softplus}(\text{float}(a_t) + \text{float}(\text{dt\_bias})) \le 0$$
- **Decode Recurrent State Update (`S` in `FP32`, shape `[32, 128, 128]` per layer):**
  $$S_t = \exp(g_t) \cdot S_{t-1}$$
  $$m_t = S_t^T k_t \in \mathbb{R}^{128} \quad \left(\text{i.e. } \sum_{d_k} S_t[d_k, d_v] \cdot k_t[d_k]\right)$$
  $$\delta_t = \beta_t \cdot (v_t - m_t) \in \mathbb{R}^{128}$$
  $$S_t \leftarrow S_t + k_t \otimes \delta_t \quad \left(S_t[d_k, d_v] \mathrel{+}= k_t[d_k]\,\delta_t[d_v]\right)$$
  $$o_t = S_t^T q_t \in \mathbb{R}^{128}$$
- **Chunkwise Parallel Prefill (`chunk_size = 64`):**
  - Within each 64-token chunk ($i, j \in [0, 64)$):
    - $\gamma_t = \sum_{\tau=0}^{t} g_\tau$, $\Gamma_{i,j} = \exp(\gamma_i - \gamma_j)$ for $i \ge j$ ($0$ for $i < j$).
    - Solve unit lower-triangular system $(I + \text{strict\_tril}((k_\beta k^T) \odot \Gamma))\, U = v_\beta$ and $W = (I + \text{strict\_tril}(\dots))^{-1} (k_\beta \odot e^{\gamma})$, where $v_\beta = \beta v$, $k_\beta = \beta k$.
    - $v_{\text{new}} = U - W S_{\text{prev}}$, $\quad o = (q \odot e^\gamma) S_{\text{prev}} + ((q k^T) \odot \Gamma)\, v_{\text{new}}$, $\quad S_{\text{next}} = e^{\gamma_{63}} S_{\text{prev}} + (k \odot e^{\gamma_{63} - \gamma})^T v_{\text{new}}$.
- **Output Norm & Projection:**
  - Per-head `Qwen4MoeTextRMSNormGated(128, eps=1e-6)`: $y = w_{\text{norm}} \odot \text{RMSNorm}(o) \odot \sigma(z)$ (note `w_norm`, NOT `1 + w_norm`!).
  - `out = out_proj(y.reshape(..., 4096))` (`[2048, 4096]`).

---

### 3.5 Qwen Sparse Attention — QSA (`indexed_attention` — 10 Layers + MTP)

Applies to trunk layers $l \in \{3, 7, 11, 15, 19, 23, 27, 31, 35, 39\}$ and `mtp.layers.0`.

- **GQA Projections (no bias):**
  - `num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 256`, `kv_groups = 8`.
  - `q_proj`: `[8192, 2048]` $\to$ reshape `[B, S, 16, 512]` $\to$ split `chunk(2, dim=-1)` into `Q` (`[B, S, 16, 256]`) and output `gate` (`[B, S, 16, 256]`).
  - `k_proj`: `[512, 2048]` $\to$ `[B, S, 2, 256]`; `v_proj`: `[512, 2048]` $\to$ `[B, S, 2, 256]`.
  - Apply `q_norm` (`[256]`, `1+w`) and `k_norm` (`[256]`, `1+w`) per head, then apply partial RoPE (`64` dims of `256`).
  - Append `(K, V)` to KV cache.
- **MQA Block Indexer (`indexer`):**
  - `indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`, `compress_ratio = 4`, `token_budget = 2048` (`block_budget = 512` blocks).
  - `index_qk_proj`: `[640, 2048]` $\to$ split into `q_idx` (`4*128 = 512`) and `k_idx_raw` (`128`).
  - Query: `q_idx = q_layernorm(q_idx.view(..., 4, 128))` (`1+w`), then partial RoPE (`64` of `128`) at token position `pos`.
  - Key Pooling (for every complete block of `4` consecutive tokens $[4b, 4b+1, 4b+2, 4b+3]$):
    1. Mean over the 4 **un-normed, un-rotated** raw keys in FP32: $\bar{k}_b = \frac{1}{4}\sum_{j=0}^{3} k_{\text{raw}}[4b+j]$.
    2. Apply `k_layernorm` (`[128]`, `1+w`).
    3. Apply partial RoPE (`64` of `128`) using the **first block member's position** (`pos[4b]`)!
  - **Block Scoring (Causal):** for query at position $t$ (whose valid causal prefix has $t+1$ tokens, i.e., `complete_blocks = (t + 1) // 4`):
    - For each block $b \in [0, \text{complete\_blocks})$:
      $$\text{score}(t, b) = \frac{1}{\sqrt{128}} \sum_{h=0}^{3} \max\!\left(0,\ q_{\text{idx}, h}(t) \cdot k_{\text{pool}}(b)\right)$$
    - Select top-`512` blocks (`min(512, complete_blocks)`) $\implies$ up to `2048` selected KV positions.
    - **Unfinished Tail Rule (NO separate fixed sink window):** always also include the unfinished tail positions `[complete_blocks * 4, t]` (`0` to `3` tokens, which includes token $t$ itself when `(t+1)%4 != 0`!) outside the 2048 budget. (Total attended tokens $\le 2051$.)
- **Sparse Attention & Output Gate:**
  - Standard causal GQA attention over ONLY the selected KV indices (scale $1/\sqrt{256} = 0.0625$, FP32 softmax):
    $$O = \text{Attn}(Q, K_{\text{sel}}, V_{\text{sel}}) \in \mathbb{R}^{B \times S \times 4096}$$
  - Output gating & projection:
    $$y = W_o\, (O \odot \sigma(\text{gate})) \in \mathbb{R}^{B \times S \times 2048}$$

---

### 3.6 Mixture of Experts (`mlp` — All 40 Trunk Layers + MTP Layer 0)

- **Parameters:** `num_experts = 256`, `num_experts_per_tok = 8`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`, `norm_topk_prob = true`.
- **Routed Experts:**
  1. `logits = x @ gate.weight.T` (`[256, 2048]`)
  2. `probs = softmax(float(logits), dim=-1)`
  3. Select top-8 `(indices, values)`, renormalize: `weights = values / sum(values)` (`norm_topk_prob = true`).
  4. Fused 3D expert tensors (`BF16`):
     - `experts.gate_up_proj`: `[256, 1024, 2048]` — **first 512 rows = `gate`, second 512 rows = `up`** (`chunk(2, dim=-1)` after matmul).
     - `experts.down_proj`: `[256, 2048, 512]`.
     - For each selected expert $e$: $h_e = \text{SiLU}(x W_{\text{gate}, e}^T) \odot (x W_{\text{up}, e}^T)$, $\quad y_{\text{moe}} = \sum_{k=0}^{7} w_k\, (h_{e_k} W_{\text{down}, e_k}^T)$.
- **Shared Expert:**
  - `shared_out = down_proj(SiLU(gate_proj(x)) * up_proj(x))` (`gate_proj/up_proj: [512, 2048]`, `down_proj: [2048, 512]`).
  - `shared_gate = sigmoid(x @ shared_expert_gate.weight.T)` (`shared_expert_gate.weight: [1, 2048]`).
  - `mlp_out = y_moe + shared_gate * shared_out`.

---

### 3.7 Layer-2 Engram / Per-Layer Embedding (`ple`)

> **INDEXING NOTE:** `config.ple_layer_ids = [2]` is **1-indexed**! In the checkpoint and runtime, PLE lives on **0-indexed `layers.1.ple.*`** (`layer_idx = 1`), executed at the **start** of layer 1 before `attn_hyper_connection`.

- **Table Layout & Dimensions:**
  - `ngram_size = 3` (bigrams $n=2$ and trigrams $n=3$), `heads_per_ngram = 8` $\implies$ `ngram_heads = (3 - 1) * 8 = 16` heads, `ple_embed_dim = 2048` $\implies$ `head_dim = 2048 / 16 = 128`.
  - Combined table size: `160,003,584` rows $\times$ `128` BF16 = `40,960,917,504` bytes (`38.148 GiB`), split across `128` shards (`shard_0`..`shard_127`), each `BF16 [1250028, 128]`.
  - Global row index $r \in [0, 160003086)$ maps to `shard_idx = r / 1250028`, `local_row = r % 1250028`.
- **Exact Prime Vocabulary Sizes & Offsets (`ngram_vocab_size_base = 10,000,000`):**
  - Primes (`ngram_heads_vocab_sizes`, stored as `I64 [16]`):  
    `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]`
  - Offsets (`ngram_heads_offsets`, stored as `I64 [16]`):  
    `[0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]`
  - Multipliers (`layer_multipliers`, stored as `I64 [3]`, generated via SplitMix64 with `seed = 1234`, `ple_layer_index = 0`):  
    `[23703573157769, 20109073645365, 8052911324071]`
- **Hash Formula (per position $t$):**
  - `eos_id = 248044` (`<|endoftext|>`). Predecessors before sequence start or at/before any prior `eos_id` in `[t-2, t-1]` are replaced by `eos_id` (`t`'s own token is kept even if it is `eos_id`, though subsequent tokens reset). Let $c_0 = \text{tok}[t]$, $c_1 = \text{prev}_1$, $c_2 = \text{prev}_2$ (with EOS clamping).
  - Use unsigned 64-bit arithmetic (`uint64_t`):
    - Bigram ($n=2$, heads $h \in [0, 7]$): $\text{mix}_2 = (c_0 \cdot m_0) \oplus (c_1 \cdot m_1)$
    - Trigram ($n=3$, heads $h \in [8, 15]$): $\text{mix}_3 = (c_0 \cdot m_0) \oplus (c_1 \cdot m_1) \oplus (c_2 \cdot m_2)$
    - Global row for head $h$: $\text{row}_h = (\text{mix}_n \bmod \text{vocab\_size}[h]) + \text{offset}[h]$.
  - Gather `16` rows of `128` BF16 values and concatenate $\to e_t \in \mathbb{R}^{2048}$.
- **PLE Projection, Signed-Sqrt Gate, & Dilated Conv1D:**
  1. $K = \text{GroupedRMSNorm}_{1+w,\ G=2048}(e_t\, W_{\text{key}}^T;\ w_{\text{norm\_key}}) \in \mathbb{R}^{4 \times 2048}$ (`key_proj: [8192, 2048]`)
  2. $V = e_t\, W_{\text{value}}^T \in \mathbb{R}^{2048}$ (`value_proj: [2048, 2048]`)
  3. $Q = \text{GroupedRMSNorm}_{1+w,\ G=2048}(X^{(1)};\ w_{\text{norm\_query}}) \in \mathbb{R}^{4 \times 2048}$
  4. Per-stream dot product ($c \in \{0..3\}$):
     $$s_c = \frac{1}{\sqrt{2048}} \sum_{d=0}^{2047} K_{c,d} Q_{c,d}, \quad \tilde{g}_c = \text{sign}(s_c)\sqrt{\max(|s_c|, 10^{-6})}, \quad g_c = \sigma(\tilde{g}_c)$$
  5. $G_c = g_c \cdot V \in \mathbb{R}^{2048}$ (`gated_value`, flattened to `8192`)
  6. $G_{\text{norm}} = \text{GroupedRMSNorm}_{1+w,\ G=2048}(G;\ w_{\text{norm\_conv}}) \in \mathbb{R}^{8192}$
  7. Causal depthwise `conv1d` (`weight: [8192, 1, 4]`, `kernel=4`, **`dilation=3`**, state history length `(4 - 1) * 3 = 9` tokens `[8192, 9]`, zero-padded initially):
     $$C[d, t] = \text{SiLU}\!\left(\sum_{k=0}^{3} w_{\text{conv}}[d, k] \cdot G_{\text{norm}}[d, t - (3 - k) \cdot 3]\right)$$
  8. Output added to `layers.1` residual streams:
     $$X^{(1)} \leftarrow X^{(1)} + G + C$$

---

### 3.8 Multi-Token Prediction — MTP (`mtp.*` — 31 Tensors)

1-layer `indexed_attention` (QSA) + SparseMoE draft head (no PLE).

- **Input Fusion (given next candidate token $y$ and 4-stream trunk/previous-MTP hidden state $H \in \mathbb{R}^{8192}$):**
  1. $e = \text{RMSNorm}_{1+w}( \text{embed\_tokens}(y);\ w_{\text{pre\_fc\_norm\_embedding}} ) \in \mathbb{R}^{2048}$
  2. $h = \text{RMSNorm}_{1+w,\ \text{GLOBAL } 8192}( H;\ w_{\text{pre\_fc\_norm\_hidden}} ) \in \mathbb{R}^{8192}$ $\to$ reshape `[4, 2048]`
  3. $X_{\text{mtp}, c} = e\, W_{\text{fc\_embedding}}^T + h_c\, W_{\text{fc\_hidden}}^T \in \mathbb{R}^{2048}$ for $c \in \{0..3\}$ $\to$ flatten `[8192]`
- **MTP Layer 0 (`mtp.layers.0.*`):**
  - Identical structure to a QSA + SparseMoE decoder layer (has its own KV cache and pooled indexer cache across steps).
  - Output before `mtp.hyper_connection_mixer` is $H_{\text{next}} \in \mathbb{R}^{8192}$ (passed to the next MTP draft step when $K > 1$).
- **MTP Head:**
  - `h_out = mtp.hyper_connection_mixer(H_next)` (`[2048]`)
  - `logits = lm_head(h_out)` (shared `lm_head.weight: [248320, 2048]`).

---

## 4. Exact Tensor Inventory (All 1,466 Tensors)

### 4.1 Global / Embeddings / Final Mixer
| Tensor Name | Dtype | Shape | Category |
|---|---|---|---|
| `model.language_model.embed_tokens.weight` | `BF16` | `[248320, 2048]` | `GPU_TRUNK` |
| `lm_head.weight` | `BF16` | `[248320, 2048]` | `GPU_TRUNK` |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` | `BF16` | `[8192]` | `GPU_TRUNK` |
| `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` | `BF16` | `[256, 8192]` | `GPU_TRUNK` |
| `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` | `BF16` | `[8192, 256]` | `GPU_TRUNK` |

### 4.2 Per-Layer Hyper-Connections & MoE (`i = 0..39`)
| Tensor Name Pattern | Dtype | Shape | Category |
|---|---|---|---|
| `model.language_model.layers.{i}.attn_hyper_connection.hc_norm.weight` | `BF16` | `[8192]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.attn_hyper_connection.input_mix_weight_down.weight` | `BF16` | `[256, 8192]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.attn_hyper_connection.input_mix_weight_up.weight` | `BF16` | `[8192, 256]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.attn_hyper_connection.block_inject_weight.weight` | `BF16` | `[4, 8192]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp_hyper_connection.hc_norm.weight` | `BF16` | `[8192]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp_hyper_connection.input_mix_weight_down.weight` | `BF16` | `[256, 8192]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp_hyper_connection.input_mix_weight_up.weight` | `BF16` | `[8192, 256]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp_hyper_connection.block_inject_weight.weight` | `BF16` | `[4, 8192]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp.gate.weight` | `BF16` | `[256, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp.experts.gate_up_proj` | `BF16` | `[256, 1024, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp.experts.down_proj` | `BF16` | `[256, 2048, 512]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight` | `BF16` | `[512, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight` | `BF16` | `[512, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight` | `BF16` | `[2048, 512]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.mlp.shared_expert_gate.weight` | `BF16` | `[1, 2048]` | `GPU_TRUNK` |

### 4.3 Gated DeltaNet Layers (`i % 4 != 3`, 30 layers)
| Tensor Name Pattern | Dtype | Shape | Category |
|---|---|---|---|
| `model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight` | `BF16` | `[8192, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.linear_attn.in_proj_z.weight` | `BF16` | `[4096, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.linear_attn.in_proj_a.weight` | `BF16` | `[32, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.linear_attn.in_proj_b.weight` | `BF16` | `[32, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.linear_attn.conv1d.weight` | `BF16` | `[8192, 1, 4]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.linear_attn.A_log` | `BF16` | `[32]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.linear_attn.dt_bias` | `BF16` | `[32]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.linear_attn.norm.weight` | `BF16` | `[128]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.linear_attn.out_proj.weight` | `BF16` | `[2048, 4096]` | `GPU_TRUNK` |

### 4.4 QSA Layers (`i % 4 == 3`, 10 layers: `3, 7, 11, 15, 19, 23, 27, 31, 35, 39`)
| Tensor Name Pattern | Dtype | Shape | Category |
|---|---|---|---|
| `model.language_model.layers.{i}.self_attn.q_proj.weight` | `BF16` | `[8192, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.self_attn.k_proj.weight` | `BF16` | `[512, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.self_attn.v_proj.weight` | `BF16` | `[512, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.self_attn.o_proj.weight` | `BF16` | `[2048, 4096]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.self_attn.q_norm.weight` | `BF16` | `[256]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.self_attn.k_norm.weight` | `BF16` | `[256]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.self_attn.indexer.index_qk_proj.weight` | `BF16` | `[640, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.self_attn.indexer.q_layernorm.weight` | `BF16` | `[128]` | `GPU_TRUNK` |
| `model.language_model.layers.{i}.self_attn.indexer.k_layernorm.weight` | `BF16` | `[128]` | `GPU_TRUNK` |

### 4.5 Layer-2 PLE / Engram (`layers.1.ple.*` ONLY)
| Tensor Name | Dtype | Shape | Category |
|---|---|---|---|
| `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | `BF16` | `[1250028, 128]` | `CPU_ENGRAM` |
| `model.language_model.layers.1.ple.ple_embedding.layer_multipliers` | `I64` | `[3]` | `GPU_TRUNK` / CPU |
| `model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets` | `I64` | `[16]` | `GPU_TRUNK` / CPU |
| `model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes` | `I64` | `[16]` | `GPU_TRUNK` / CPU |
| `model.language_model.layers.1.ple.key_proj.weight` | `BF16` | `[8192, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.1.ple.value_proj.weight` | `BF16` | `[2048, 2048]` | `GPU_TRUNK` |
| `model.language_model.layers.1.ple.norm_key.weight` | `BF16` | `[8192]` | `GPU_TRUNK` |
| `model.language_model.layers.1.ple.norm_query.weight` | `BF16` | `[8192]` | `GPU_TRUNK` |
| `model.language_model.layers.1.ple.norm_conv.weight` | `BF16` | `[8192]` | `GPU_TRUNK` |
| `model.language_model.layers.1.ple.conv1d.weight` | `BF16` | `[8192, 1, 4]` | `GPU_TRUNK` |

### 4.6 MTP (`mtp.*` — 31 Tensors)
| Tensor Name | Dtype | Shape | Category |
|---|---|---|---|
| `mtp.pre_fc_norm_embedding.weight` | `BF16` | `[2048]` | `GPU_MTP` |
| `mtp.pre_fc_norm_hidden.weight` | `BF16` | `[8192]` | `GPU_MTP` |
| `mtp.fc_embedding.weight` | `BF16` | `[2048, 2048]` | `GPU_MTP` |
| `mtp.fc_hidden.weight` | `BF16` | `[2048, 2048]` | `GPU_MTP` |
| `mtp.hyper_connection_mixer.hc_norm.weight` | `BF16` | `[8192]` | `GPU_MTP` |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `BF16` | `[256, 8192]` | `GPU_MTP` |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `BF16` | `[8192, 256]` | `GPU_MTP` |
| `mtp.layers.0.*` (same 24 tensors as a QSA + SparseMoE layer) | `BF16` | (identical to QSA + MoE above) | `GPU_MTP` |

### 4.7 Vision Prefix to Skip (`SKIP_VISION` — 333 Tensors)
- Skip all tensors matching prefix **`model.visual.`** (`model.visual.blocks.0..26.*`, `model.visual.merger.*`, `model.visual.patch_embed.*`, `model.visual.pos_embed.*`).

---

## 5. Tokenizer, Special Tokens & Chat Template

- **Tokenizer:** Byte-level BPE in `model/tokenizer.json` (`vocab_size = 248320`, `248,044` base tokens + `276` special/reserved).
- **Special / Stop Token IDs:**
  - `<|endoftext|>`: `248044` (`bos_token_id` in `config.json`, `pad_token_id`, PLE n-gram reset token; `add_bos_token = false`)
  - `<|im_start|>`: `248045`
  - `<|im_end|>`: `248046` (**chat turn EOS / primary stop token**)
  - Generation stop tokens (`generation_config.json`): **`[248046, 248044]`** (`<|im_end|>`, `<|endoftext|>`)
  - `<think>`: `248068`, `</think>`: `248069`
  - `<tool_call>`: `248058`, `</tool_call>`: `248059`, `<tool_response>`: `248066`, `</tool_response>`: `248067`
  - Vision/audio placeholders: `<|vision_start|>` `248053`, `<|vision_end|>` `248054`, `<|image_pad|>` `248056`, `<|video_pad|>` `248057`
- **Chat Template (`model/chat_template.jinja`):**
  - System header (always emitted first):
    ```
    <|im_start|>system
    Reasoning effort is set to {effort}.<|im_end|>
    ```
    (`effort` defaults to `high`; `off` when thinking disabled. If user supplies a system message, it is emitted separately as `<|im_start|>system\n{content}<|im_end|>\n`.)
  - User turn: `<|im_start|>user\n{content}<|im_end|>\n`
  - Assistant generation prompt:
    - Thinking ON (`effort != 'off'`): `<|im_start|>assistant\n<think>`
    - Thinking OFF (`effort == 'off'`): `<|im_start|>assistant\n<think></think>`
