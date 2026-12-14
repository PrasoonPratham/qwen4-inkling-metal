# Inkling-2-Mini + DSpark Engineering Specification

**Target Architecture:** `Inkling2LoopForConditionalGeneration` (`model_type = "inkling2_loop"`)  
**Local Target Checkpoint:** `/Users/prasoonpratham/.cache/lm-studio/models/lmstudio-community/Inkling-2-Mini-MLX-8bit` (4 `.safetensors` shards, 1,627 tensors total: 1,205 `language_model.*` tensors totaling 17.415 GB + 422 `vision_tower.*` tensors totaling 0.637 GB)  
**Local DSpark Drafter:** `/Users/prasoonpratham/.cache/lm-studio/models/unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf` (GGUF v3, `general.architecture = "dflash"`, 58 tensors, 481 MB)

---

## 1. Hyperparameters (`config.json` & `dspark-Inkling-2-Mini-Q8_0.gguf`)

### 1.1 Target Text Model (`text_config`)
| Parameter | Value | Notes |
|---|---|---|
| `hidden_size` | `2304` | Model dimension $D$ |
| `num_hidden_layers` | `24` | Physical layers (`0..23`) |
| `loop_config` | `core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=false` | Execution: `0..5` (6) + `3 × (6..17)` (36) + `18..23` (6) = **48 logical layer visits** |
| `vocab_size` | `201024` | Padded vocab rows in `embed_tokens` & `lm_head` |
| `unpadded_vocab_size` | `200058` | Active vocab rows (`logits[..., :200058]`) |
| `eos_token_id` | `200006` (`<\|content_model_end_sampling\|>`) | `pad_token_id = 199999` (`<\|endoftext\|>`) |
| `model_max_length` | `1048576` | 1M token context |
| `num_attention_heads` | `24` | Both SWA and global layers (`swa_num_attention_heads = 24`) |
| `num_key_value_heads` | `8` | GQA 3:1 (`swa_num_key_value_heads = 8`) |
| `head_dim` | `128` | `swa_head_dim = 128` (`Q/gate: 3072`, `K/V: 1024`) |
| `d_rel` | `16` | Relative-position query projection dim (`R: 24 * 16 = 384`) |
| `rel_extent` | `1024` | Relative bias band extent (`[0, 1024)`) |
| `sliding_window_size` | `1024` | SWA window (`dist >= 1024` masked) |
| `local_layer_ids` | `[0,1,2,3,4, 6,7,8,9,10, 12,13,14,15,16, 18,19,20,21,22]` | 20 physical SWA layers |
| Global physical layers | `[5, 11, 17, 23]` | 4 physical global layers (visited at logical indices `5`, `11`, `17`, `23`, `29`, `35`, `41`, `47`) |
| `sconv_kernel_size` | `4` | Causal depthwise short convolution ($k = 4$, state = 3 past rows) |
| `rms_norm_eps` | `1e-6` | Standard RMSNorm `w * x / sqrt(mean(x^2) + eps)` (NO `1+w` offset!) |
| `use_value_norm_no_gamma` | `true` | Unit-weight RMSNorm on `V` after `v_sconv` |
| `qk_l2_clip_threshold` | `22.627416997969522` ($16\sqrt{2}$) | Applied to `Q` (with `q_scale`) and `K` |
| `rel_l2_clip_threshold` | `8.0` | Applied to `R` (with `rel_scale`) |
| `log_scaling_n_floor` | `8192` | Global layers only (`alpha = 0.1`) |
| `log_scaling_alpha` | `0.1` | Multiplies `Q` and `R` |
| `n_layers_per_attn_res_block` | `6` | Block boundary when `physical_idx % 6 == 0` |
| `attn_res_normalize_values` | `true` | Both keys and values in AttnRes use unit RMSNorm |
| `n_routed_experts` | `128` | `n_shared_experts = 0` |
| `num_experts_per_tok` | `8` | Top-8 sigmoid routing with bias |
| `intermediate_size` | `1152` | Per-expert intermediate width |
| `mlp_gate_softcap` | `4.0` | Softcapped SwiGLU gate cap |
| `mlp_up_softcap` | `25.0` | Softcapped SwiGLU up cap |
| `route_scale` | `8.0` | Routing weight multiplier |
| `final_logit_softcapping` | `30.0` | `30.0 * tanh(logits / 30.0)` |

### 1.2 DSpark Drafter (`mtp_config` & GGUF metadata)
| Parameter | Value | GGUF Key |
|---|---|---|
| `hidden_size` | `2304` | `dflash.embedding_length` |
| `num_hidden_layers` | `3` | `dflash.block_count` |
| `intermediate_size` | `9216` | `dflash.feed_forward_length` |
| `num_attention_heads` | `24` | `dflash.attention.head_count` |
| `num_key_value_heads` | `8` | `dflash.attention.head_count_kv` |
| `head_dim` | `128` | `dflash.attention.key_length` / `value_length` |
| `rope_theta` | `1000000.0` | `dflash.rope.freq_base` |
| `rms_norm_eps` | `1e-6` | `dflash.attention.layer_norm_rms_epsilon` |
| `local_layer_ids` | `[0, 2]` | `dflash.attention.sliding_window_pattern = [True, False, True]` |
| `sliding_window_size` | `1024` (GGUF `1025`) | `dflash.attention.sliding_window = 1025` |
| `block_size` | `8` (1 anchor + 7 mask slots) | `dflash.block_size` |
| `target_layer_ids` | `[5, 23, 41, 48]` | `dflash.target_layers` |
| `markov_rank` | `256` | `markov_w1.weight` dim 0 |
| `markov_head_type` | `"rnn_hidden"` | `joint_proj.weight` present |
| `has_markov_context` | `true` | `dflash.has_markov_context` |
| `has_confidence_head` | `false` | `dflash.has_confidence_head` |
| `sample_from_anchor` | `false` | `dflash.sample_from_anchor` |
| `final_logit_softcapping` | `30.0` | `dflash.final_logit_softcapping` |

---

## 2. Quantization Formats & Byte Layouts

The target safetensors directory contains **four** tensor representations for `language_model.*` (`vision_tower.*` is skipped during text-only loading):

### 2.1 MLX 8-bit Affine (`mode="affine", bits=8, group_size=64`)
Used for `embed_tokens`, `lm_head`, all `self_attn.{q,k,v,r,o,gate,sink}_proj`, and global `self_attn.{k,v}_sconv.weight_proj`:
- `<prefix>.weight`: `U32 [N, K/4]` — 4 unsigned `uint8_t` quantized values packed LSB-first per `uint32_t`: `q_i = (packed >> (8 * i)) & 0xFF` for `i = 0..3`.
- `<prefix>.scales`: `BF16 [N, K/64]`
- `<prefix>.biases`: `BF16 [N, K/64]`
- **Dequantization:** For element `(row, k)` with group `g = k / 64`:
  $$W[\text{row}, k] = \text{float}(q_{\text{row}, k}) \cdot \text{float}(\text{scales}[\text{row}, g]) + \text{float}(\text{biases}[\text{row}, g])$$

### 2.2 NVFP4 (`mode="nvfp4", bits=4, group_size=16`)
Used for **`layers.0..19.mlp.switch_mlp.{gate_proj, up_proj, down_proj}`** (60 tensors * 3 parts):
- `<prefix>.weight`: `U32 [128, N, K/8]` — 8 4-bit FP4 E2M1 nibbles packed LSB-first per `uint32_t`: `nib_i = (packed >> (4 * i)) & 0xF` for `i = 0..7`.
  - **FP4 E2M1 lookup (`kE2M1[16]`):** `[+0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]`.
- `<prefix>.scales`: `U8 [128, N, K/16]` — OCP **FP8 E4M3FN** (`1 sign, 4 exp bias=7, 3 mant; 0x7F/0xFF -> NaN/0; max = 448.0`), one byte per 16 elements.
- `<prefix>.weight_scale_2`: `F32 [128]` — **per-expert multiplicative outer scale** (already pre-divided by `448 * 6 = 2688.0` in the checkpoint, e.g. `~4.5e-5`).
- **Dequantization:** For expert `e`, output row `row`, input col `k`, group `g = k / 16`:
  $$W[e, \text{row}, k] = \text{E2M1}(\text{nib}_{e,\text{row},k}) \cdot \text{E4M3FN}(\text{scales}[e, \text{row}, g]) \cdot \text{weight\_scale\_2}[e]$$
  *(Note: if passing to an MLX-compatible `global_scale` parameter expecting `tensor_absmax = 2688 * weight_scale_2`, remember `inv_scale_enc = global_scale / 2688 = weight_scale_2`!)*

### 2.3 MXFP8 (`mode="mxfp8", bits=8, group_size=32`)
Used for **`layers.20..23.mlp.switch_mlp.{gate_proj, up_proj, down_proj}`** (12 tensors * 3 parts — note **NO `weight_scale_2`**!):
- `<prefix>.weight`: `U32 [128, N, K/4]` — 4 **FP8 E4M3FN** bytes packed LSB-first per `uint32_t`.
- `<prefix>.scales`: `U8 [128, N, K/32]` — **UE8M0** power-of-two exponent (`bits == 0 ? 2^-126 (0x00400000) : (bits == 0xFF ? NaN : as_type<float>(uint32_t(bits) << 23))`), bias 127.
- **Dequantization:** For expert `e`, output row `row`, input col `k`, group `g = k / 32`:
  $$W[e, \text{row}, k] = \text{E4M3FN}(\text{byte}_{e,\text{row},k}) \cdot \text{UE8M0}(\text{scales}[e, \text{row}, g])$$

### 2.4 Dense BF16 / F32 & GGUF Q8_0
- **Dense Safetensors (`BF16` / `F32`):** All norms (`BF16`), `q_scale` (`BF16`), `rel_scale` (`BF16`), `rel_proj` (`BF16`), `sconv` weights (`BF16`), `mlp.gate_weight` (`BF16`), `controllers.*` (`BF16`), `e_score_correction_bias` (`F32`), `attention_input.query` (`F32`), `mlp_input.query` (`F32`), `final_input.query` (`F32`), `message_queries` (`F32`).
- **GGUF Q8_0 (`dspark-Inkling-2-Mini-Q8_0.gguf`):** Block size 32, 34 bytes/block: `{ uint16_t f16_d; int8_t qs[32]; }` where $w_i = \text{float}(d) \cdot \text{qs}[i]$. Note GGUF `dims = [ne0, ne1]` stores `ne0 = in_cols` (fastest varying), `ne1 = out_rows` — matching row-major `[out_rows, in_cols]` directly!

---

## 3. Exact Target Tensor Inventory

### 3.1 Non-Layer Language Model Tensors
| Tensor Name | Dtype | Shape | Notes |
|---|---|---|---|
| `language_model.model.embed_tokens.{weight,scales,biases}` | `U32,BF16,BF16` | `[201024,576]`, `[201024,36]` | MLX-8bit affine (`K=2304`, `gs=64`) |
| `language_model.model.embed_norm.weight` | `BF16` | `[2304]` | Applied immediately after embedding lookup |
| `language_model.model.message_queries` | `F32` | `[12, 4, 2304]` | 12 core layers × 4 controllers (`attn, k, v, mlp`) |
| `language_model.model.final_input.query` | `F32` | `[2304]` | Final AttnRes query after visit 47 |
| `language_model.model.norm.weight` | `BF16` | `[2304]` | Final decoder RMSNorm |
| `language_model.lm_head.{weight,scales,biases}` | `U32,BF16,BF16` | `[201024,576]`, `[201024,36]` | MLX-8bit affine; compute logits in FP32 |

### 3.2 Per-Layer Tensors (`L = 0..23`)
Let `is_global(L)` be `L in {5, 11, 17, 23}` (`is_sliding(L) = !is_global(L)`), `is_core(L)` be `6 <= L < 18`.

| Tensor Suffix (under `language_model.model.layers.{L}.`) | Condition | Dtype | Shape |
|---|---|---|---|
| `attention_input.query` | `L >= 1` (`is_sliding`) | `F32` | `[2304]` |
| `attention_input.query` | `L >= 1` (`is_global`) | `F32` | `[3, 2304]` (Q, K, V queries) |
| `input_layernorm.weight` | `is_sliding(L)` | `BF16` | `[2304]` |
| `q_input_layernorm.weight`, `k_input_layernorm.weight`, `v_input_layernorm.weight` | `is_global(L)` | `BF16` | `[2304]` each |
| `self_attn.q_proj.{weight,scales,biases}` | all | `U32,BF16,BF16` | `[3072, 576]`, `[3072, 36]` |
| `self_attn.k_proj.{weight,scales,biases}` | all | `U32,BF16,BF16` | `[1024, 576]`, `[1024, 36]` |
| `self_attn.v_proj.{weight,scales,biases}` | all | `U32,BF16,BF16` | `[1024, 576]`, `[1024, 36]` |
| `self_attn.r_proj.{weight,scales,biases}` | all | `U32,BF16,BF16` | `[384, 576]`, `[384, 36]` |
| `self_attn.gate_proj.{weight,scales,biases}` | all | `U32,BF16,BF16` | `[3072, 576]`, `[3072, 36]` |
| `self_attn.o_proj.{weight,scales,biases}` | all | `U32,BF16,BF16` | `[2304, 768]`, `[2304, 48]` (`K=3072`) |
| `self_attn.sink_proj.{weight,scales,biases}` | all | `U32,BF16,BF16` | `[24, 576]`, `[24, 36]` |
| `self_attn.q_scale` | all | `BF16` | `[24, 128]` |
| `self_attn.rel_scale` | all | `BF16` | `[24, 16]` |
| `self_attn.rel_proj` | all | `BF16` | `[16, 1024]` |
| `self_attn.{k,v}_sconv.conv.weight` | `is_sliding(L)` | `BF16` | `[1024, 4, 1]` |
| `self_attn.{k,v}_sconv.static_weight` | `is_global(L)` | `BF16` | `[4, 1024]` |
| `self_attn.{k,v}_sconv.weight_proj.{weight,scales,biases}` | `is_global(L)` | `U32,BF16,BF16` | `[32, 576]`, `[32, 36]` |
| `attn_sconv.conv.weight` | all | `BF16` | `[2304, 4, 1]` |
| `post_attention_layernorm.weight` | all | `BF16` | `[2304]` |
| `mlp_input.query` | all | `F32` | `[2304]` |
| `mlp.gate_weight` | all | `BF16` | `[128, 2304]` |
| `mlp.e_score_correction_bias` | all | `F32` | `[128]` |
| `mlp.switch_mlp.{gate,up}_proj.{weight,scales,weight_scale_2}` | `L = 0..19` (NVFP4) | `U32,U8,F32` | `[128,1152,288]`, `[128,1152,144]`, `[128]` |
| `mlp.switch_mlp.down_proj.{weight,scales,weight_scale_2}` | `L = 0..19` (NVFP4) | `U32,U8,F32` | `[128,2304,144]`, `[128,2304,72]`, `[128]` |
| `mlp.switch_mlp.{gate,up}_proj.{weight,scales}` | `L = 20..23` (MXFP8) | `U32,U8` | `[128,1152,576]`, `[128,1152,72]` |
| `mlp.switch_mlp.down_proj.{weight,scales}` | `L = 20..23` (MXFP8) | `U32,U8` | `[128,2304,288]`, `[128,2304,36]` |
| `mlp_sconv.conv.weight` | all | `BF16` | `[2304, 4, 1]` |
| `controllers.{attn,k,v,mlp}.down_weight` | `is_core(L)` (`6..17`) | `BF16` | `[64, 4608]` |
| `controllers.{attn,k,v,mlp}.{forget,gain}_weight` | `is_core(L)` (`6..17`) | `BF16` | `[2304, 64]` |

---

## 4. Exact Target Forward Pass & Looped Execution Equations

### 4.1 Embedding
$$x_0 = \text{RMSNorm}(\text{embed\_tokens}[\text{token\_id}], \text{embed\_norm.weight}, \epsilon = 10^{-6})$$

### 4.2 Looped Layer Visit Schedule (`48` logical visits, each with its OWN KV + sconv cache slot)
Let `visit = 0..47` map to physical layer `L = layer_indices[visit]`:
- `visit 0..5` $\to L = 0..5$ (prelude)
- `pass = 0`: `visit 6..17` $\to L = 6..17$ (no `messages`)
- `pass = 1`: `visit 18..29` $\to L = 6..17$ (with `messages` from pass 0)
- `pass = 2`: `visit 30..41` $\to L = 6..17$ (with `messages` from pass 1)
- `visit 42..47` $\to L = 18..23$ (epilogue)

**Important:** Every `visit` (`0..47`) owns an independent KV cache slot and 4 independent sconv ring states (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`).
- Global logical visits (`L in {5,11,17,23}`): `[5, 11, 17, 23, 29, 35, 41, 47]` (8 logical global layers, 40 logical SWA-1024 layers).

**Loop Re-entry & Message Bank (`TextModel`):**
- On `visit == 6` (`L == 6`, start of pass 0): save `prelude = x` and `prelude_blocks = blocks.copy()`.
- On `visit == 18` (start of pass 1) and `visit == 30` (start of pass 2):
  - Form `bank_states = [blocks[len(prelude_blocks) + 1], ..., blocks[-1], x]` (i.e. completed core blocks from the previous pass — skipping the prelude partial appended at `L=6` — plus the previous pass's final hidden `x`; for `core_start=6, core_end=18, block=6`, `blocks[len(prelude_blocks)+1:]` has 1 block `[at L=12]` + `x` = 2 states!).
  - Compute `pass_messages[c, 0..3]` for each core layer `c = 0..11` using `AttnRes(bank_states[:-1], bank_states[-1], message_queries[c, 0..3], normalize_values=true)`.
  - Reset `x = prelude`, `blocks = prelude_blocks.copy()`.
- **DSpark Target Feature Taps (`target_layer_ids = [5, 23, 41, 48]`):**
  - For `visit in {5, 23, 41}`: capture `x` **entering** `visit` (before `layers[L]` runs).
  - For `visit == 48`: capture `h_norm = RMSNorm(final_input(blocks, x), norm.weight)`.

### 4.3 Attention Residual (`AttnRes`)
Given completed block list `blocks` ($B_0, \dots, B_{n-2}$), current `partial` ($B_{n-1}$), query matrix $Q \in \mathbb{R}^{N_q \times D}$ ($N_q \in \{1, 3, 4\}$), in **FP32**:
1. Form $S = [B_0, \dots, B_{n-2}, \text{partial}] \in \mathbb{R}^{n \times D}$.
2. Unit-weight RMSNorm along $D$: $K_i = \text{RMSNorm}_{\text{no\_}\gamma}(S_i, 10^{-6})$.
3. Logits: $a_{q, i} = \frac{1}{\sqrt{D}} \langle K_i, Q_q \rangle$.
4. Weights: $w_{q, i} = \text{softmax}_i(a_{q, \cdot})$.
5. Output ($N_q \times D$): $y_q = \sum_{i=0}^{n-1} w_{q, i} \cdot K_i$ (since `attn_res_normalize_values = true`).

### 4.4 Loop Message Controller (`MessageController`, passes 1 & 2 on `L=6..17`)
For sublayer input $x \in \mathbb{R}^D$ and `message` $m \in \mathbb{R}^D$ (`0:attn/q, 1:k, 2:v, 3:mlp`):
1. `pair = concat(RMSNorm_no_gamma(x, 1e-6), RMSNorm_no_gamma(m, 1e-6))` $\in \mathbb{R}^{2D}$ ($4608$).
2. `hidden = pair @ down_weight.T` $\in \mathbb{R}^{64}$ (compute in FP32).
3. `forget = tanh(hidden @ forget_weight.T)` $\in \mathbb{R}^{D}$.
4. `gain = tanh(hidden @ gain_weight.T)` $\in \mathbb{R}^{D}$.
5. Output: `(1 - forget) * x + gain * m`.

### 4.5 DecoderLayer Execution (`L = 0..23`)
1. **Attention Input Mix + Norm:**
   - If `L > 0`: `mixed = attention_input(blocks, x)` (`[1, D]` if sliding, `[3, D]` if global); else `mixed = [x]`.
   - Extract `parts[0..2]` (`q, k, v` inputs; replicated from `mixed[0]` for sliding).
   - If `messages != nullptr`: `parts[j] = controllers[{attn,k,v}](parts[j], messages[j])` for `j = 0, 1, 2`.
   - Normalize: `input_layernorm` (for sliding) or `{q,k,v}_input_layernorm` (for global) -> cast to BF16.
2. **Causal Short Convolutions (`sconv`, `k = 4`)** (all conv math & ring states in **FP32**):
   - **Static (`k_sconv`/`v_sconv` on sliding layers, `attn_sconv`, `mlp_sconv` on all layers):**
     $$\text{conv}[t, c] = \sum_{j=0}^{3} w[c, j] \cdot u[t + j - 3, c], \qquad y[t, c] = \frac{\text{conv}[t, c] + u[t, c]}{\sqrt{5}}$$
     where $u[p, c]$ reads from the 3-entry ring state when $p < 0$.
   - **Dynamic (`k_sconv`/`v_sconv` on global layers `5, 11, 17, 23`):**
     Given **post-norm** `k_in = k_input_layernorm(parts[1])` (for K) or `v_in = v_input_layernorm(parts[2])` (for V), compute `dyn = weight_proj(k_in)` (or `v_in`) reshaped `[n_kv=8, k=4]` (where `lag=0` is newest `t` and `lag=3` is oldest `t-3`). In `static_weight [4, 1024]`, row `lag=0` is also newest `t` and `lag=3` is oldest `t-3` (opposite of `conv.weight [D, 4, 1]` where `j=0` is oldest `t-3` and `j=3` is newest `t`). For head $h \in [0..7]$, channel $c$ in head $h$:
     $$\text{conv}[t, c] = \sum_{\text{lag}=0}^{3} (\text{static\_weight}[\text{lag}, c] + \text{dyn}[t, h, \text{lag}]) \cdot u[t - \text{lag}, c]$$
     $$y[t, c] = \frac{\text{conv}[t, c] + u[t, c]}{\sqrt{2 \cdot 4 + 1}} = \frac{\text{conv}[t, c] + u[t, c]}{3.0}$$
   - Advance conv ring state by keeping the last 3 inputs.
3. **Attention Projections, Clipping, Value Norm, Log-Scaling (ALL per-head):**
   - $K = \text{k\_sconv}(k_{\text{proj}}(\text{parts}[1]))$, $V = \text{v\_sconv}(v_{\text{proj}}(\text{parts}[2]))$.
   - $Q = q_{\text{proj}}(\text{parts}[0])$, $R = r_{\text{proj}}(\text{parts}[0])$.
   - Reshaped per head (`Q: [24, 128]`, `K: [8, 128]`, `V: [8, 128]`, `R: [24, 16]`):
     - $Q[h] = \text{l2\_clip}(Q[h] \odot q_{\text{scale}}[h], \; 22.627417)$, $K[h] = \text{l2\_clip}(K[h], \; 22.627417)$ where $\text{l2\_clip}(v, \theta) = v \cdot \min\!\left(1, \frac{\theta}{\|v\|_2 + 10^{-6}}\right)$ over the head's `128` dims.
     - $V[h] = \text{RMSNorm}_{\text{no\_}\gamma}(V[h], 10^{-6})$ over each KV head's `128` dims (`use_value_norm_no_gamma = true`).
     - $R[h] = \text{l2\_clip}(R[h] \odot \text{rel\_scale}[h], \; 8.0)$ over each head's `16` dims (`d_rel=16`).
   - **Dynamic Log-Scaling (Global layers ONLY):** For token at 0-based position `pos`:
     $$\tau(\text{pos}) = 1.0 + 0.1 \cdot \ln\!\left(\max\!\left(1.0, \frac{\text{pos} + 1}{8192.0}\right)\right)$$
     Multiply both $Q$ and $R$ by $\tau(\text{pos})$.
   - Append $K, V$ to KV cache (SWA-1024 ring or Global paged 1M cache).
4. **Attention with Banded Relative Bias & Query-Dependent Sink:**
   - For query at `pos_q`, key at `pos_k`, distance $d = \text{pos}_q - \text{pos}_k$:
     - Causal mask: if $d < 0$, bias $= -\infty$.
     - SWA mask: if `is_sliding && d >= 1024`, bias $= -\infty$.
     - Relative bias: if $0 \le d < 1024$, bias $= \sum_{m=0}^{15} R[h, m] \cdot \text{rel\_proj}[m, d]$; else `0.0`.
   - Sink logit: $s_h = (\text{sink\_proj}(\text{parts}[0]))_h \in \mathbb{R}$ (`[24]`).
   - Softmax over all valid keys PLUS one virtual zero key/value entry whose logit is $s_h$:
     $$P_k = \frac{\exp(\text{score}_k)}{\exp(s_h) + \sum_{j} \exp(\text{score}_j)}, \qquad O_h = \sum_{k} P_k V_k$$
   - Output gate & projection: $O_{\text{gated}} = O \odot \sigma(\text{gate\_proj}(\text{parts}[0]))$, then `attn = o_proj(O_gated)`.
5. **Attention Residual Block Transition & Post-Attn Conv:**
   - `attn_out = attn_sconv(attn)`.
   - **If `L % 6 == 0` (`is_block_boundary`):**
     - `residual = float32(attn_out)` (starts a new partial residual!).
     - `blocks.append(x)` (push the *input* `x` as a completed block!).
   - **Else (`L % 6 != 0`):**
     - `residual = float32(attn_out) + float32(x)`.
6. **MoE Sublayer:**
   - `hidden = mlp_input(blocks, residual)`.
   - If `messages != nullptr`: `hidden = controllers.mlp(hidden, messages[3])`.
   - `h_norm = RMSNorm(hidden, post_attention_layernorm.weight, 1e-6)`.
   - **Router (FP32):**
     - `scores = sigmoid(h_norm @ gate_weight.T)` (`[128]`).
     - Select top-8 indices maximizing `scores[e] + e_score_correction_bias[e]`.
     - Weights: `w[i] = scores[idx[i]] / (sum_j scores[idx[j]] + 1e-20) * 8.0`.
   - **Experts (`SoftcappedSwiGLU` in FP32):**
     - `gate = gate_proj[e](h_norm)`, `up = up_proj[e](h_norm)`.
     - `act = (tanh(gate / 4.0) * 4.0) * sigmoid(gate) * (tanh(up / 25.0) * 25.0)` *(note: `sigmoid` takes uncapped `gate`!)*.
     - `expert_out = down_proj[e](act)`.
   - `mlp_raw = sum_{i=0}^7 w[i] * expert_out[i]`.
   - `out = bf16(residual + float32(mlp_sconv(mlp_raw)))`.

### 4.6 Final Head & Logits
1. After visit 47: `h = final_input(blocks, x)`.
2. `h_norm = RMSNorm(h, norm.weight, 1e-6)` -> promote to FP32.
3. `logits = h_norm @ lm_head.T` (in FP32, MLX-8bit affine dequant).
4. `logits = 30.0 * tanh(logits / 30.0)`, truncated to `[:200058]`.

---

## 5. Exact DSpark Drafter Math (`dspark-Inkling-2-Mini-Q8_0.gguf`)

### 5.1 GGUF Tensor Mapping
| GGUF Tensor | GGML Type | GGUF Dims `[in, out]` | Semantic Role |
|---|---|---|---|
| `token_embd_norm.weight` | `F32` | `[2304]` | Matches target `embed_norm` |
| `mask_embd.weight` | `F32` | `[2304, 7]` | Learned mask embeddings for block slots `1..7` |
| `blk.{0..2}.ctx_mix.weight` | `F32` | `[4]` | **Already post-softmax** ($\sum = 1.0$) weights for taps `[5,23,41,48]` |
| `blk.{0..2}.ctx_norm.weight` | `F32` | `[2304]` | `dflare_norm` RMSNorm weight |
| `blk.{0..2}.attn_{k,v}_ctx.weight` | `Q8_0` | `[2304, 1024]` | Context K/V projections (`k_proj_ctx`, `v_proj_ctx`) |
| `blk.{0..2}.attn_k_ctx_norm.weight` | `F32` | `[128]` | Per-head RMSNorm on `K_ctx` |
| `blk.{0..2}.attn_norm.weight` | `F32` | `[2304]` | Pre-attention RMSNorm |
| `blk.{0..2}.attn_{q,k,v}.weight` | `Q8_0` | `[2304, 3072/1024/1024]` | Block Q/K/V projections |
| `blk.{0..2}.attn_{q,k}_norm.weight` | `F32` | `[128]` | Per-head RMSNorm on `Q`, `K_block` |
| `blk.{0..2}.attn_output.weight` | `Q8_0` | `[3072, 2304]` | `o_proj` |
| `blk.{0..2}.ffn_norm.weight` | `F32` | `[2304]` | Pre-FFN RMSNorm |
| `blk.{0..2}.ffn_{gate,up}.weight` | `Q8_0` | `[2304, 9216]` | Standard SiLU SwiGLU (`silu(gate) * up`, NO softcap!) |
| `blk.{0..2}.ffn_down.weight` | `Q8_0` | `[9216, 2304]` | FFN down projection |
| `output_norm.weight` | `F32` | `[2304]` | Final draft RMSNorm |
| `markov_ctx_mix.weight` | `F32` | `[4]` | **Already post-softmax** ($\sum = 1.0$) weights for `f_rnn` |
| `markov_ctx_norm.weight` | `F32` | `[2304]` | Markov `dflare_norm` |
| `markov_w1.weight` | `BF16` | `[256, 200058]` | Token embedding table for previously drafted token (`rank=256`) |
| `joint_proj.weight`, `joint_proj.bias` | `BF16, F32` | `[5120, 768]`, `[768]` | Concat `[state(256), w1[prev](256), hidden(2304), f_rnn(2304)] -> [gate(256), cand(256), out(256)]` |
| `markov_w2.weight`, `markov_w2.bias` | `BF16, F32` | `[256, 200058]`, `[200058]` | **Pre-folded** `(lm_head[:200058] @ hidden_out)`! |

### 5.2 Context Ingestion (`update_context`)
Whenever target tokens are committed at positions `[ctx_offset .. ctx_offset + T)`:
1. Target captures 4 tap tensors `[T, 2304]` at logical visits `[5, 23, 41, 48]`.
2. For each draft layer `i in {0, 1, 2}`:
   - $m_i = \sum_{j=0}^{3} \text{blk}[i].\text{ctx\_mix}[j] \cdot \text{tap}_j$ (NO extra softmax!).
   - $c_i = \text{RMSNorm}(m_i, \text{blk}[i].\text{ctx\_norm}, 10^{-6})$.
   - $K_{\text{ctx}} = \text{RoPE}(\text{RMSNorm}_{\text{head}}(c_i W_{k,\text{ctx}}^T, \text{attn\_k\_ctx\_norm}), \theta=10^6, \text{pos}=\text{ctx\_offset}..)$, $V_{\text{ctx}} = c_i W_{v,\text{ctx}}^T$ (non-NeoX/standard interleaved or HF NeoX? Note `rope` matches Qwen3/llama.cpp `LLAMA_ROPE_TYPE_NEOX`: half-split `[d, d + head_dim/2]`!). Append to layer `i`'s context KV cache (layers 0 & 2 keep sliding window 1024; layer 1 is global).
3. For the Markov head:
   - $f_{\text{rnn}} = \text{RMSNorm}(\sum_{j=0}^{3} \text{markov\_ctx\_mix}[j] \cdot \text{tap}_j, \text{markov\_ctx\_norm}, 10^{-6})$. Keep the newest committed token's $f_{\text{rnn}} \in \mathbb{R}^{2304}$.

### 5.3 Block Forward & Sequential `markov_head`
1. **Input block (`[8, 2304]`):** Slot `0` = target `embed_norm(embed_tokens[anchor_id])`; slots `1..7` = `mask_embd[0..6]`.
2. **3-layer bidirectional attention + SwiGLU:** At layer `i`:
   - `Q, K_blk, V_blk` from `RMSNorm(x, attn_norm)` with per-head `q_norm`, `k_norm` and standard NeoX RoPE at `block_offset = ctx_len`.
   - Attend over `[ctx_KV (windowed 1024 on layers 0,2; full on layer 1), K_blk/V_blk]` with `mask = None` (bidirectional!), `scale = 1 / sqrt(128)`.
   - Residual add in FP32, `ffn_norm`, `silu(gate) * up @ down`, residual add in FP32.
3. Final `output_norm` -> slice `h_draft[1..7]` (`[7, 2304]`).
4. **Base Logits:** `base[i] = h_draft[i] @ target_lm_head[:200058]^T` (**RAW, BEFORE softcap**).
5. **Sequential Markov Recurrence (`i = 1..7`, `state = 0`, `prev = anchor_token`):**
   - `joint = [state(256), markov_w1[prev](256), h_draft[i](2304), f_rnn(2304)]` (`[5120]`).
   - `raw = joint @ joint_proj.T + joint_proj.bias` (`[768]` in FP32), split into `gate, cand, out` (`[256]` each).
   - `state = sigmoid(gate) * state + (1 - sigmoid(gate)) * tanh(cand)`.
   - `latent = tanh(out)`.
   - `logits[i] = 30.0 * tanh((base[i] + latent @ markov_w2.T + markov_w2.bias) / 30.0)` (`[200058]`).
   - Pick `tok_i = argmax(logits[i])` (greedy) or sample (`temp > 0`), set `prev = tok_i`.

### 5.4 Confidence-Scheduled Dynamic Horizon ($M^* \in [1..8]$) & Lossless Verification
- Because `has_confidence_head = false`, derive per-position conditional acceptance proxy $c_i \in [0, 1]$ for $i = 1..7$ from the draft token's calibrated softmax confidence $p_i = \max_v \text{softmax}(\text{logits}[i])_v$ (passed through `DSparkScheduler` online logit calibration).
- Select $M^* \in [1..8]$ (meaning $M^* - 1$ draft tokens plus the anchor token) minimizing expected ms/committed-token:
  $$L(M) = \frac{T_{\text{draft}} + T_{\text{verify}}(M)}{1 + \sum_{k=1}^{M-1} \prod_{i=1}^{k} c_i}$$
  where $T_{\text{draft}}$ and $T_{\text{verify}}(M)$ are measured online via EMA.
- Verify `[anchor, draft_1, ..., draft_{M^*-1}]` in a single target forward (`M = M^*`), commit `accepted + 1` tokens (`0..M^*-1` drafts + next/bonus token), rollback target KV/sconv (`set_seq_len(accepted_len)`), and append committed tokens' taps to DSpark context KV (`update_context`).

---

## 6. Batch-Invariant Decode Path (`shaders/decode.metal`) — exact DSpark losslessness

**Problem (pre-2026-12-11):** plain decode (M = 1) and DSpark verification (M = 2..8) used different kernels
(GEMV vs skinny/MMA GEMM, M=1 MoE vs union-of-experts MoE, an M-dependent split-KV rule). Rows of a verify batch
differed from M = 1 by fp32 reduction-order noise, amplified by 48 looped visits and FP8 KV rounding into
logit differences of ~0.5. On real prompts greedy output with DSpark ON diverged from OFF at near-ties
(the synthetic `--bench` prompt never hit one).

**Rule:** every forward with M <= 8 runs kernels whose per-row arithmetic does not depend on M:
| Op | Kernel(s) | Invariance mechanism |
|---|---|---|
| attn/mlp/final AttnRes (+ input / post-attn / final norm, global q/k/v norms) | `dec_attn_res{,_norm,_qkvnorm}_1k_q*_s*` burst / `_1k_f32` generic (6.4) | one TG per row (576 / 1024 threads) |
| Q/R/gate/sink/K/V (+ global dyn wproj) | `dec_mlx8_proj_r{R}_m{M}_f32` | 16 lanes/row, fixed k16 order + xor tree; R rows/half-SG only changes mapping |
| attention | `dec_attn_split_f32` + `dec_attn_reduce_f32` | splits per row = f(row's own valid_len): gran 32 (<=1024) / 256, cap 64 |
| o_proj + attn_sconv + residual + block copy | `dec_mlx8_o_sconv_r1_m{M}_f32` | same GEMV core; sconv walks rows sequentially per channel |
| router | `dec_bf16_router_m{M}_f32` | one SG per expert row |
| top-8 + expert de-dup | `dec_moe_plan_f32` | per-row selection; groups[u] = distinct expert + its slots |
| experts | `dec_moe_{nvfp4,mxfp8}_{gate_up,down}_t{M}_f32` | per (slot,row) arithmetic identical; each expert read once per launch |
| reduce + mlp_sconv + residual | `dec_moe_reduce_sconv_f32` / down_fr tail / xin AttnRes (6.5) | slot-order sum k = 0..7, shared `dec_mlp_sconv_val` |
| controllers (+ following RMSNorm) | `dec_ctrl_down_w{2,4,8}_f32` + `dec_ctrl_apply_f32` (+ `dec_rmsnorm_f32`) (6.4) | per-row; ROWS only changes the TG mapping |
| lm_head | `dec_mlx8_proj_r2_m{M}_f32` | as above |
`decode.metal` is compiled with `#pragma METAL fp math_mode(safe)` / `fp contract(on)` so instantiations for
different M cannot be reassociated differently. `tests/test_kernels` checks M-row launches against M = 1 runs
**bitwise**. Prefill (M > 8) keeps the tiled/MMA kernels (its last row equals no decode row by construction).
An MMA family (`dec_mma_proj_f32`, `dec_mma_o_sconv_f32`, `INK_PROJ_R/INK_O_R/INK_LM_R = 0...`) is also invariant
and faster for M >= 4 but ~1 ms slower at M = 1; all entries of one table must use the same family.

### 6.1 Decode-path fusions and decode tricks (round 2)
- **Attention** (`dec_attn_fused_f32`): Q/R prep + K/V sconv/clip/norm/store + split-KV attention + split merge in
  ONE launch per visit (was 3 dispatches + 2 barriers). Each split TG recomputes the batch positions' K/V on the fly
  (cache-roundtripped), TG (split 0, head, row) writes the cache and sconv rings, the last split TG merges.
- **Router + plan** (`dec_route_plan_m{M}_f32`): router GEMV and top-8/de-dup in one launch (last TG runs the plan).
- **Expert down + reduce** (`dec_moe_*_down_fr_t{M}_f32`): slot sum + mlp_sconv + residual done by the last TG of each
  output tile. "Last TG" = device atomic counter + `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)` +
  volatile reads (verified on M4 Max: 0/4000 wrong), counters self-reset.
- **LUT-free expert dequant**: E2M1 / E4M3 decoded via half-precision bit patterns, the 2^14 / 2^8 factors folded
  into the scales (exact). Expert kernels: M=1 357 -> 404 GB/s isolated, M=4 19.9 -> 14.8 ms per forward.
- MLX-8 byte unpack via `float4(as_type<uchar4>(...))`.
- Drafter RoPE uses a per-pair Q16.48 frequency table built once (`rope_freq_table_q48`), identical values.
- Tried and rejected (measured slower or neutral): 16-byte/LUT-free "v2/v3" expert geometries, all-8-experts-per-TG
  M=1 gate/up (too few TGs), cache prefetch of o_proj during attention, fused controller apply+norm, wider/narrower
  TGs (+-1%), finer draft attention splits.

### 6.2 Measured hardware ceilings (M4 Max, this engine)
- Peak GPU streaming read: ~512 GB/s; system-level cache ~24-32 MB (re-read <= 24 MB at ~930 GB/s).
- Dependent dispatch + barrier: ~2.6-4 us; streaming in 8 MB dispatches still ~480 GB/s.
- Bytes per decoded token (M=1): attention 1.37 GB + experts 1.84 GB + lm_head 0.49 GB + small ~0.1 GB = 3.8 GB
  -> floor ~7.4 ms/token (~135 tok/s). Engine (quiet machine): ~13.4 ms (M=1); the gap is the ~600-step serial
  dispatch chain per token (latency-bound AttnRes / attention / controllers / routing between streaming kernels)
  plus per-dispatch streaming efficiency (~350-450 GB/s). Closing it needs a persistent megakernel that streams the
  next phase's weights while the current phase's latency-bound work finishes.

### 6.3 Decode latency, stage 1 (host sync, quick wins, route / attention-merge tails)
All items are bit-identical to the previous engine (token dumps of 3 prompts x DSpark OFF/ON x 512 tokens, a
1363-token ring-wrapping prose run and `--bench` mismatches=0 all equal the pre-stage build). Each has an env
fallback; ABBA = 8 interleaved rounds of `--profile-m 7` (ctx 512), GPU ms per forward, medians; runs wait for
0% GPU utilization first (mediaanalysisd / Siri use the GPU in bursts and doubled forward times in an unguarded run).
- **CB1 -> CB2 idle gap (`INK_CB_GAP=1` prints per-CB GPU time, gap, CPU encode time, launch / wake latency):**
  the GPU gap between the two command buffers is 1 us; encoding visits 4..47 + head takes 0.29 ms, hidden behind
  CB1 (0.94 ms at M=1, 1.8 ms at M=4). Nothing to fix there (no extra commits, no pipeline-name cache needed).
- **Host completion wait = CPU poll (`MetalContext::wait_completed`, `INK_CB_SPIN=0` restores the blocking
  wait):** the CPU thread polls `cb.status` (with a yield hint) instead of sleeping in `waitUntilCompleted`. Used for
  the target forward and the DSpark draft / context update. Measured: the *GPU* time of the last command buffer
  drops by a constant ~0.85-0.9 ms per forward (M=1 13.83 -> 12.91 ms, M=4 23.77 -> 22.90, M=8 40.28 -> 39.43,
  paired deltas 8/8 rounds within +-0.1 ms), and the wake-up latency drops 0.14 -> 0.085 ms. The effect is
  per-forward constant, i.e. a SoC performance-state effect of an idle CPU, not kernel work. Costs one busy CPU
  core while the GPU runs. End to end (5 ABBA rounds): DSpark OFF 70.4 -> 75.7 tok/s (+7.5%), coding prompt
  OFF 71.5 -> 76.9 (+7.5%), ON 90.8 -> 94.6 (+4.2%), `--bench` ON 129.1 -> 129.7 (+0.5%).
- **Redundant barrier:** the decode path issued a second back-to-back barrier after the expert down dispatch.
- **Prelude alias (`INK_PRELUDE_COPY=1` = old copy):** at the loop-pass starts (visits 18 / 30) the decode path no
  longer copies prelude -> x_buf (+2 barriers); the visit reads prelude_buf directly (input AttnRes state, default
  parts, o_sconv residual input) and down_fr rewrites x_buf. The batch message AttnRes shares a level with the input
  AttnRes. `INK_POISON_X=1` fills x_buf with NaN right after the batch AttnRes there (tokens unchanged = no stale read).
- **Per-row argmax (`INK_ARGMAX_SERIAL=1` = old):** `argmax_softcap_stage1_rows` (grid 256 x rows) + one barrier +
  `argmax_stage2_rows` (grid rows) instead of 2 x rows dispatches and 2 x rows - 1 barriers. Same inline bodies as
  the single-row kernels (dequant_gemm.metal), tested with planted ties for M = 1..8.
- **Attention split merge (`dec_attn_fused_f32`; `INK_ATTN_MERGE=0` = `dec_attn_fused_serial_f32`):** the last-TG
  merge loads the split maxima / sums as two lane-parallel rounds (lane l: splits l, l + 32) and takes one
  `simd_max`; w_s = exp(m_s - mg) is the same expression and lg / og accumulate in the same s order with the same
  ls > 0 skip (shuffled from the owning lane), so outputs are bitwise equal. With one split the TG skips the
  fence + counter round trip (counter stays 0).
- **Router plan V4 layout + bias prefetch (`dec_route_plan_nu_m{M}`; `INK_ROUTE_V4=0` = `dec_route_plan_nus_m{M}`):**
  lane l holds experts 4l..4l+3, so each row's logits are one float4 tail load per lane (was 4 serialized scalar
  volatile loads) and the expert bias is loaded before the router GEMV. Top-k picks the max biased score with
  ties to the lowest id and fetches the score from the owner lane, so it is layout-independent: top_ids,
  top_weights and groups are bitwise equal (tail stress compares all three plan kernels against router + plan).
- Per-switch ablation (paired medians, fallback minus new, ms): prelude copy +0.04 (M=1) / +0.05 (M=4) / +0.03 (M=8);
  serial argmax +0.03 / +0.06 / +0.09; serial attention merge +0.05 / +0.08 / +0.04; scalar route +0.01 / +0.02 / +0.04.
  All four together (+ barrier): new vs pre-stage M=1 -0.04, M=4 -0.12, M=8 -0.14 ms (plan estimate was 0.08 / 0.25).
- Totals vs the pre-stage engine (8 ABBA rounds, medians): M=1 13.86 -> 12.91 ms (-0.95), M=4 23.90 -> 22.90
  (-1.00), M=8 40.43 -> 39.43 (-1.00).
- Already in place before this stage (plan items 2 / 11): O(1) ballot/popcount expert grouping, #distinct published
  for early exit of empty down_fr groups, parallel down_fr tail (EV_PT). Indirect expert grids (`INK_MOE_BK=1`) stay
  off. `INK_DEC_TAILQ=coherent` measured equal to volatile (M=1 13.79-13.81 vs 13.82-13.83 ms), so serialized tail
  loads are not the bottleneck they were assumed to be.
- Fixed: the MoE knob comment (defaults moe_bk 0, moe_vf 25 incl. EV_SW) and `moe_gu_tgx` using the moev W = 1
  geometry when the moev path falls back to the legacy kernels.

### 6.4 Decode latency, stage 2: re-baseline A + B (AttnRes / RMSNorm / controllers in decode.metal)
The one declared re-baseline of the latency plan (items 4 + 6 together). Decode-path (M <= 8) outputs change bits
once; every new kernel is per row with M-independent code, so DSpark stays lossless (OFF == ON).
- **What moved (re-baseline A, `INK_DEC_LAT=0` = old ops.metal kernels):** AttnRes (`dec_attn_res_1k_f32`,
  `dec_attn_res_norm_1k_f32`), the decode RMSNorm (`dec_rmsnorm_f32`, verbatim copy) and the controller apply
  (`dec_ctrl_apply_f32`, rank 64) now compile under decode.metal's safe math instead of ops.metal's relaxed math,
  so later fusions (plan items 7-9) can inline the same bodies and stay bitwise equal to the unfused kernels.
  None of the copies is bitwise equal to its ops.metal original (max |diff| 7e-7 on AttnRes; exp / tanh / rsqrt /
  division are precise now). Prefill (M > 8) still uses the ops.metal kernels (unchanged, first decoded token equal).
- **Burst AttnRes (`INK_AR_BURST=0` = generic body, bit-identical):** one kernel per shape
  (`dec_attn_res_1k_q{1,3}_s{NS}`, `dec_attn_res_norm_1k_s{NS}`, `dec_attn_res_qkvnorm_1k_s{NS}`, NS = 1..5, D = 2304),
  576 threads (thread t owns float4 t): all query / state / norm-weight loads are issued before any arithmetic, y is
  combined and normed from registers (no device write + read-back), all queries' norms share one barrier pair.
  The generic 1024-thread body (any shape) does the same operations in the same order; its 14 idle SGs only add
  +0.0 to the serial SG sums, so the 18-partial burst sums are bitwise equal (tested for every shape). Isolated
  (us per launch, norm kernel, NS = 1/3/5): ops 4.5/6.0/7.5 -> burst 3.1/3.5/3.9. Rejected on the way: one burst
  kernel holding 5 states + 4 queries for every shape (register footprint cost 0.3-0.5 us per launch at 1-2 states,
  net slower in the engine); 1024-thread burst (0.4-0.5 us slower than 576).
- **Global q/k/v input norms:** global visits without messages run `dec_attn_res_qkvnorm_1k` (3-query AttnRes +
  per-query RMSNorm with its own weight / output, `InkAttnResNormW`) instead of attn_res -> barrier -> 3 x rmsnorm.
- **Wide controller down (re-baseline B, `INK_CTRL_ROWS=0` = old `dec_ctrl_rms_down_f32`):** `dec_ctrl_down_w{2,4,8}_f32`,
  288 threads; thread t owns elements [8t, 8t + 8) and issues its x / msg / ROWS weight-row loads in one round; each
  value is simd_sum'd and the 9 SG partials summed serially, so a row's hidden value depends on neither ROWS nor M.
  ROWS = 2 when M * count <= 5, else 4 (`INK_CTRL_ROWS=2|4|8` forces one; bit-free). Every TG re-reads x / msg, so
  small ROWS loses at large M * count (6-round ABBA: ROWS 2 = default up to M=4, -0.07 ms at M=5, +0.1 at M=7-8;
  ROWS 4 +0.08-0.12 ms at M=1-4; ROWS 8 +0.18-0.43 ms everywhere).
- **Rejected:** the unrolled controller apply with all 16 weight loads issued first: +0.28 ms/token in the engine
  (+0.1-0.5 us isolated); `dec_ctrl_apply_f32` keeps the interleaved load/dot loop (constant rank 64), which times
  equal to the ops.metal kernel. Note: a bool template on the AttnRes body crashed the pipeline compiler
  (XPC_ERROR_CONNECTION_INTERRUPTED, macOS 27.3); the shape flags are plain literal arguments instead.
- **Timing (8 ABBA rounds `--profile-m 7`, GPU ms per forward, medians; round 1 was under foreign GPU load and is
  excluded by the median):** vs the stage-1 engine M=1 12.91 -> 12.46 (-0.45, paired -0.45, 7/7 clean rounds),
  M=2 -0.41, M=3 -0.37, M=4 22.92 -> 22.59 (-0.33), M=5 -0.29, M=6 -0.25, M=7 -0.28, M=8 39.43 -> 39.23 (-0.19).
  Split: re-baseline A alone -0.24 / -0.22 / -0.24 ms (M=1/4/8), wide ctrl_down alone -0.16 / -0.06 / +0.08;
  all fallbacks on = stage-1 engine (+0.02-0.06, bitwise identical tokens). Vs the pre-workflow engine:
  M=1 13.88 -> 12.46 (-1.40), M=4 23.93 -> 22.59 (-1.34), M=8 40.39 -> 39.23 (-1.15).
- **End to end (5 ABBA rounds vs the stage-1 engine, medians):** `--bench` OFF 75.7 -> 78.3 tok/s (+3.5%), coding
  prompt OFF 76.9 -> 79.7 (+3.7%), ON 94.8 -> 96.5 (+1.7%). `--bench` ON 129.7 -> 126.2 (-2.7%) is a content
  effect: the re-baselined greedy stream of the synthetic prompt needs 126 instead of 118 verify steps for the same
  98 accepted drafts (accept 83% -> 78%); per-forward cost is lower at every M. mismatches=0 in every run.
- **Re-baseline validation:** `tests/test_reference.py` passes; `test_kernels` checks each new kernel against FP64
  (<= 1e-5 / 2e-5), M-row vs M = 1 bitwise, burst vs generic bitwise, ROWS 2 == 4 == 8 bitwise. DSpark ON == OFF on
  5 prompts x 520 tokens and `--bench` mismatches=0. Teacher-forced comparison against the stage-1 build
  (`INK_FORCE_TOKENS` + `INK_DEBUG_TOPK`, 5 prompts, 2600 positions): first decoded step differs by <= 8e-6 in the
  logits, but differences grow within a few steps through the KV cache (FP8 rounding) and MoE top-8 flips to a mean
  |logit diff| of 0.31 (max 15 on tail ids); top-1 agreement 98.5%. Re-baseline B alone (only a summation-order
  change) gives the same picture (mean 0.16, 99.3%), matching the ~0.5 amplification noted in section 6, and a bf16
  KV cache does not remove it. Free-running greedy streams first diverge at steps 239 / 86 / 62 / 57 on 4 of the 5
  prompts (identical on the math prompt), where the stage-1 build's top1-top2 gap is 0.91 / 0.41 / 0.07 / 0.21
  (6.3 / 2.7 / 0.5 / 1.2th percentile of all gaps; median gap 13.5).

### 6.5 Decode latency, stage 3: deferred MoE tail ("xin", plan item 5)
Bit-identical to stage 2 (x_buf, the mlp_sconv rings, every AttnRes output, logits and DSpark taps).
- **What:** on the decode path the expert down of visit v runs the plain kernel (`dec_moev_{nvfp4,mxfp8}_down_t{T}_r1_w0_f{0,1,17}`,
  new: the down_fr per-(slot, row) arithmetic without the last-TG tail; legacy `dec_moe_*_down_t{T}` when `INK_MOE_V=0`)
  and the next AttnRes whose last state is x_buf runs the `_xin_` variant of its burst kernel
  (`dec_attn_res_xin_1k_q{1,3}_s{NS}`, `dec_attn_res_norm_xin_1k_s{NS}`, `dec_attn_res_qkvnorm_xin_1k_s{NS}`, + buffer 5
  `InkXinParams`, 72 B). Thread t (channels 4t..4t+3, row m = TG) sums expert_out of rows m-3..m in k order (rows < 0
  from the ring), applies `dec_mlp_sconv_val` (+ residual), stores x (+ an optional aux copy) and pushes u3 of row m
  to ring slot ring_pos + m, then uses that value as the AttnRes's last state instead of loading it. The down_fr tails
  (`dec_moe_tile_reduce_tail{,_pt}`) and `dec_moe_reduce_sconv_f32` call the same `dec_mlp_sconv_val` (one fp-contract
  shape; the o_sconv kernels keep their own copy). Ring slots written (pos..pos+M-1) and read (pos-3..pos-1) are disjoint
  for ring_cap 16 >= M + 3. No new counters (the plain down has none).
- **Where (host, `PendingXin pend`):** the consumer is visit v+1's input AttnRes (all three branches) or the final AttnRes
  after visit 47 (only when it is encoded: compute_logits || capture_taps). Visits 17 / 29 keep down_fr (the batch
  AttnRes of 18 / 30 reads x_buf); so would any visit whose next AttnRes has no burst kernel (> 5 states) or a
  top_k != 8 model. The visit-6 prelude copy and the visit 5 / 23 / 41 DSpark tap copies become the xin kernel's aux
  output. 46 of 48 visits defer. Hazards: residual_buf is next written by v+1's o_sconv, expert_out by v+1's down;
  x_buf is read only by the input AttnRes and o_sconv in between; the CB1 / CB2 split at visit 4 is an in-order
  same-queue dependency. `INK_SKIP=attn_res` now also skips the x / ring update (ablation only, as before garbage).
- **Per-M choice (legal: both paths store the same bits):** row m re-sums 4 rows x 8 slots of expert_out, so the
  xin AttnRes gets slower with M while the down_fr tail does not. Default: defer for M <= 3 (`INK_XIN=<max M>`,
  0 = down_fr everywhere, 8 = every decode forward).
- **Timing (GPU ms per forward, `--profile-m 7`, ABBA; runs 5-8 of the 8-round set and run 1 of the 6-round set were
  under foreign GPU load (+3..+30 ms) and are reported but excluded where noted):** vs stage 2, 6-round set: M=1 best
  12.447 -> 12.363, median 12.526 -> 12.435, paired median -0.096 (5 clean pairs -0.09..-0.14); M=2 -0.02..-0.06,
  M=3 -0.05..-0.09, M=4..8 within +-0.04 (same kernels as stage 2). 8-round set, clean rounds 1-4, paired: M=1
  -0.07/-0.07/-0.08/-0.08, M=2 -0.05..-0.12, M=3 -0.02..-0.06. All M deferred (`INK_XIN=8`) vs `INK_XIN=0` (clean
  rounds, paired): M=1 -0.10..-0.14, M=2 -0.09..-0.12, M=3 -0.05..-0.10, M=4 +0.03..+0.05, M=5 +0.07..+0.10,
  M=6 +0.16..+0.23, M=7 +0.32..+0.38, M=8 +0.41..+0.46. The plan estimated -0.17 ms (M=1) / -0.6 ms (M=4).
- **End to end (5 ABBA rounds vs stage 2, medians):** `--bench` OFF 78.28 -> 78.69 tok/s (+0.5%), ON 125.70 -> 126.12
  (+0.3%); coding prompt OFF 79.56 -> 80.02 (+0.6%, 5/5 rounds), ON 96.44 -> 96.78 (+0.4%). mismatches=0 in every run.
- **Rejected:** (a) the first xin body with a runtime top_k loop: about the same at M=1 but +0.2 / +0.5 ms at M=4 / 8
  (best-of); (b) all 4 x 8 expert_out loads unconditional (clamped rows) to issue them in one burst: +0.28 ms at M=1,
  +0.82 ms at M=8 (register pressure); the landed body unrolls a constant 8-slot loop per row behind a TG-uniform
  branch. (c) xin at M >= 4 (numbers above).
- **Validation:** `test_kernels` (test_decode_invariance): xin == `dec_moe_reduce_sconv_f32` + the burst AttnRes for
  x, aux, ring and output, M = 1..8, ring_pos 0..15 (norm; a subset for plain q1 / q3 and qkvnorm), NS = 1..5, misaligned
  sconv / query / norm weights (1120 configs); xin M-row == M sequential M = 1 launches with the ring advancing (154
  configs). test_moev_experts: plain moev down + reduce == legacy down_fr for every M, F = 0 / 1 / 17 and the bucketed
  layout. End to end vs the stage-2 build (`INK_DEBUG_TOPK` full-row logit hashes, `INK_DEBUG_TAPS` tap hashes):
  4 prompts x 512 tokens and a 2050-token prompt (2048 prefill + a 2-row decode-path chunk) x 256 tokens: DSpark OFF
  logits bitwise equal at every position, OFF == ON tokens, ON taps equal for every (pos, M) both builds verified
  (the timing-driven horizon scheduler makes the two runs' verify schedules diverge after 2-123 steps); the same with
  `INK_XIN=8` and `INK_XIN=0`; `--bench` mismatches=0. M <= 8 forwards always compute logits (prefill chunks without
  logits are 2048 rows), so the visit-47 down_fr fallback for compute_logits = capture_taps = false is unreachable
  in the CLI; it is the stage-2 path.

### 6.6 Decode latency, stage 4: fused decode levels (plan items 7-10, 12)
Bit-identical to stage 3 (every fused kernel equals the unfused chain it replaces, memcmp-tested at every M; end to
end tokens equal to the stage-3 build). Because fused == unfused bitwise at every M, each fusion may be chosen per M.
Each kernel runs the consumer's existing body on a prologue that recomputes the producer's output in threadgroup
memory with the same inline code in the same file (decode.metal, safe math); one TG per row also stores the producer
output to the device buffer later levels read.
- **Item 7, `dec_route_plan_rms_m{M}` (message visits, mlp side; `INK_RMS_ROUTE=<max M>`, 0 = off):** the
  post-attention RMSNorm folded into the route plan. Every one of the 16 TGs (256 threads) recomputes inv_rms of all
  M rows with dec_rmsnorm_f32's exact reduction (d += 256 partials, simd_sum, serial 8-sum, `rsqrt(total / D + eps)`),
  stores its 144-element slice of h_norm (same expression `v = x * inv; v *= w`) and runs the router on
  `(x * inv) * w` built per float4 (`dec_bf16_router_impl<MAXM, NORM>`; NORM = false compiles to the old code). The
  counter / hand-off / plan are the item-2 body. Replaces dec_rmsnorm + barrier. Needs the default plan (moev, nu, V4,
  `INK_ROUTE_SG=8`).
- **Item 8, `dec_ar_route_plan_s{NS}` (no-message visits 0-17 / 42-47; `INK_AR_ROUTE=<max M>`, `INK_ARROUTE_G=<G>`):**
  grid (G, M) x 576. TG (g, m) runs the burst AttnRes-norm of row m into `xs[2304]` (TG g == 0 also stores h_norm row
  m), then SG s computes router experts g * 128 / G + s (+ 18 ...) for row m from xs (`dec_bf16_router_row_tg` =
  `dec_bf16_router_impl<1>` with threadgroup x), then the route_ctr arrival counter with target G * M (self-resetting,
  zeroed with the others on the command-buffer failure path) and the last TG runs the plan body with 18 SGs. The
  plan's output does not depend on the SG count. Replaces dec_attn_res_norm_1k_s{NS} + barrier. G never changes bits.
- **Item 9, `dec_ar_ctrl_down[_xin]_w{ROWS}_s{NS}` (message visits 18-41, input and mlp side; `INK_AR_CTRL=<max M>`,
  `INK_AR_CTRL_ROWS=2|4|8`):** grid (64 / ROWS, count, M) x 576. TG (g, j, m) runs the burst AttnRes for query j only
  (q_offset + j * q_stride; a query's result does not depend on how many queries share the launch: separate partials,
  separate 8-lane softmax groups) into xs, TG g == 0 stores it to `c3.x_addrs[j]` (attn_in / mlp_in, which the
  controller apply reads), then threads 0..287 run the wide ctrl_down body with x from xs (`dec_ctrl_down_w_impl`
  with `xs`; SGs 9..17 only pass its barrier). `_xin`: the deferred MoE tail is phase 0 of every TG; only TG (0, 0, m)
  stores x / aux / the ring push (`dec_xin_tail(.., st)`). Replaces the input / mlp AttnRes + barrier. At visits 18 / 30
  the batch AttnRes (writes pass_msg, read by the fused kernel) gets its own barrier, so those visits only lose the
  copy level of stage 1. The host passes the fused launch to `encode_controller` / `encode_attn_controllers` as a
  `CtrlDownFn` that replaces `encode_dec_ctrl_down`; `INK_CTRL_ROWS=0` (old ctrl_down) disables it.
- **Levels per visit (decode path) after this stage:** SWA without messages 7 (input AttnRes-norm, proj, attention,
  o_sconv, AttnRes + route, gate_up, down); message visits 11 at M <= 3 / 10 with down_fr
  ([AttnRes + ctrl_down], apply, rmsnorm, proj, attention, o_sconv, [AttnRes + ctrl_down], apply, [rms + route],
  gate_up, down).
- **Validation:** test_decode_invariance (D = 2304, misaligned weights / queries / norm weights): route_plan_rms ==
  dec_rmsnorm + route_plan_nu (h_norm, logits, top_ids, top_weights, groups, ctl[24]) for M = 1..8 and M-row == M x
  1-row; ar_route_plan == AttnRes-norm + route_plan_nu for NS 1..5, M 1..8, G 1/4/8/16/32 (200 configs) and M-row ==
  1-row (14); ar_ctrl_down (+xin) == AttnRes[_xin] q{count} + dec_ctrl_down_w2 for hidden3, the AttnRes output, x, aux,
  ring, count 1 / 3, NS 1..5, M 1..8, ROWS 2/4/8 (456 configs) and M-row == 1-row with the ring advancing (56).
  test_dec_tail_coherence 1b: route_plan_rms and ar_route_plan (G 4/8/16, NS 2/5) vs rmsnorm / AttnRes-norm + router +
  plan_nu without a hand-off, random and identical rows, under the noise queue, counter zero after every launch, plus
  a skipped-plan fault injection for each kernel (detected).

## 7. DSpark Drafter Changes
- Draft attention: ~32 context keys per split TG (was 256) — the split loop is latency-bound (16/8 measured slower).
- Q8_0 drafter GEMMs: `gemm_q8_0_x8_mma_f32` builds simdgroup fragments in registers (no TG staging/barriers).
- Draft lm_head (7 rows): `gemm_mlx8_x8_mma_f32` (K permuted inside each 64-group so lanes load 16 contiguous bytes).
- Markov head: parallel-in-time **exact** rounds (`dspark_mk_*`): guess every slot's previous token
  (argmax(base + b)), run the state chain, score all remaining slots in ONE pass over `markov_w2`, commit the
  longest prefix whose guesses were right, repeat. The fixed point equals the sequential recurrence; typically
  2-3 passes instead of 7. `INK_MARKOV_SEQ=1` selects the original sequential loop.
- Scheduler cooldown after unprofitable drafting: 4 steps, doubling to at most 8 (was 8 -> 32).

## 8. Profiling / Debug Hooks
`--profile-m N` (per-M forward cost + draft cost; add `--gpu-timings` for a stage breakdown),
`--profile-moe base` (expert kernels only), `INK_SKIP=stage[,..]` (critical-path ablation; garbage output), `INK_PROF_DRAFT=1|2|3` (draft phases), `INK_DUMP_TOKENS=1`
(token ids to stderr), `INK_DEBUG_TOP2=1` (top-2 logit gap per sampled row), `INK_DEBUG_SCHED=1` (per-step
draft/verify decisions), `INK_COOLDOWN_INIT/INK_COOLDOWN_MAX`, `INK_CB_GAP=1` (per-command-buffer GPU time, idle gap,
CPU encode time and launch / wake-up latency per forward), `INK_POISON_X=1` (NaN-fill x_buf after the visit 18 / 30
batch AttnRes). Decode fallbacks (see 6.3): `INK_CB_SPIN=0`, `INK_PRELUDE_COPY=1`, `INK_ARGMAX_SERIAL=1`,
`INK_ATTN_MERGE=0`, `INK_ROUTE_V4=0`; (see 6.4) `INK_DEC_LAT=0`, `INK_CTRL_ROWS=0|2|4|8`, `INK_AR_BURST=0`;
(see 6.5) `INK_XIN=<max M>` (0 = down_fr everywhere; default 3; bit-identical either way).
(see 6.6, all bit-identical either way) `INK_RMS_ROUTE=<max M>` (rmsnorm folded into the route plan on message
visits; 0 = off), `INK_AR_ROUTE=<max M>` + `INK_ARROUTE_G=<G>` (mlp AttnRes-norm inside the route plan on visits
without messages), `INK_AR_CTRL=<max M>` + `INK_AR_CTRL_ROWS=2|4|8` (AttnRes (+ xin) inside the wide ctrl_down on
message visits).
Re-baseline validation (raw decode, `--dspark off`): `INK_DEBUG_TOPK=<file>` (top-32 ids:logits per sampled row),
`INK_FORCE_TOKENS=<file>` (teacher forcing: the n-th generated token is replaced by the n-th id of the file).
`INK_DEBUG_TOPK` lines end with ` h:<FNV-1a of the full logit row>`; `INK_DEBUG_TAPS=<file>` writes, per DSpark verify
forward, `pos M=<M>` and the FNV-1a hashes of the 4 tap buffers (M rows) - compare two builds bit for bit.
