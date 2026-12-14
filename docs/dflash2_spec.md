# Qwen4-35B-A3B DFlash2 Draft Model Specification

**Source checkpoint:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`model/dflash2/config.json`, `model/dflash2/model.safetensors`, `790,326,352` bytes / `753.7 MiB`, 81 `BF16` tensors, `395,158,784` parameters).  
**Reference sources verified:** `vllm-project/vllm` (`qwen3_dflash2.py`, `qwen3_dflash.py`, `v1/worker/gpu/spec_decode/dflash2/speculator.py`, `dflash/speculator.py`) and `sgl-project/sglang` (`qwen4_exp.py`).

---

## 1. Configuration (`model/dflash2/config.json`)

| Parameter | Value | Notes |
|---|---:|---|
| `architectures` | `DFlash2DraftModel` | 5-layer causal GQA block-diffusion drafter |
| `hidden_size` ($D$) | `2048` | Matches target `hidden_size` |
| `intermediate_size` | `6144` | Dense SwiGLU MLP (no MoE) |
| `num_hidden_layers` | `5` | Layers `0..4` |
| `num_attention_heads` | `16` | `head_dim = 128`, `q_size = 2048` |
| `num_key_value_heads` | `2` | GQA 8:1, `kv_size = 256` |
| `head_dim` | `128` | `scaling = 1/sqrt(128)` |
| `is_causal` | `true` | All 5 layers causal sliding-window attention |
| `sliding_window` | `2048` | `layer_types = ["sliding_attention"] * 5`; draft KV = `5120` B/token (BF16) |
| `max_position_embeddings` | `1048576` | Matches target 1M context |
| `rope_theta` | `10000000` | `partial_rotary_factor = 1.0` (full `128` dims, `is_neox_style = true`) |
| `use_gemma_norm` | `false` | **CRITICAL:** ALL RMSNorms in DFlash2 use **`w * norm(x)`** (NOT `1 + w`!), `eps = 1e-6` |
| `has_embed_tokens` | `false` | Shares target `model.language_model.embed_tokens.weight` & `lm_head.weight` (`input_embedding_scale = 1.0`, `output_multiplier = 1.0`, no softcap) |
| `dflash_config.block_size` | `8` | `1` anchor token + `7` `<|MASK|>` draft tokens (`mask_token_id = 248077`) |
| `dflash_config.target_layer_ids` | `[19, 23, 27, 31, 35]` | 5 target trunk layers (all QSA layers) |
| `dflash_config.conv_kernel_size` | `2` | `taps = 2` (current + 1 prior position within the 8-token block) |
| `dflash_config.conv_group_size` | `16` | `num_groups = 2048 / 16 = 128` |
| `dflash_config.selector_rank` | `256` | Low-rank predecessor/successor edge scorer rank |
| `dflash_config.selector_top_k` | `16` | Top-16 unary candidates per draft position |

---

## 2. Target Hidden-State Tap Extraction & Context KV Precomputation

1. **Where to tap `target_layer_ids = [19, 23, 27, 31, 35]` (`sglang/qwen4_exp.py` `_prepare_attn_stage`):**
   - At each target trunk layer $L \in \{19, 23, 27, 31, 35\}$, right after `attn_hyper_connection.mix(residual)` (i.e. the **2048-dim mixed attention input** entering `layers[L].self_attn`), save $h_L(t) \in \mathbb{R}^{2048}$ for every accepted/prefilled token $t$.
2. **Feature Fusion (`fc` + `hidden_norm`):**
   - Concatenate in layer order: $H_{\text{aux}}(t) = [h_{19}(t);\ h_{23}(t);\ h_{27}(t);\ h_{31}(t);\ h_{35}(t)] \in \mathbb{R}^{10240}$.
   - Project: $c_t = H_{\text{aux}}(t)\, W_{\text{fc}}^T \in \mathbb{R}^{2048}$ (`fc.weight: [2048, 10240]`, no bias).
   - Normalize (`w * norm(x)`, NOT `1 + w`):
     $$\tilde{c}_t = \text{RMSNorm}_w(c_t;\ w_{\text{hidden\_norm}}) \in \mathbb{R}^{2048}$$
3. **Context KV Cache Injection (`precompute_and_store_context_kv`):**
   - For each draft layer $l \in \{0..4\}$ and each newly accepted/prefilled target token $t$ at position `pos[t]`:
     - Project **directly** from $\tilde{c}_t$ (NO `attention_conv` on context KVs!):
       $$K_{\text{ctx}} = \tilde{c}_t\, W_{k,l}^T \in \mathbb{R}^{2 \times 128}, \quad V_{\text{ctx}} = \tilde{c}_t\, W_{v,l}^T \in \mathbb{R}^{2 \times 128}$$
     - Apply per-head `k_norm` (`[128]`, `w * norm`) to $K_{\text{ctx}}$, then full `128`-dim NeoX RoPE at `pos[t]`.
     - Store `(K_ctx, V_ctx)` into layer $l$'s sliding-window-`2048` KV cache at logical index `pos[t]` (`slot = pos[t] % 2048` ring buffer, or paged cache).
   - **Rollback:** Context KV cache only retains **accepted** target tokens (up to `context_len`). When target verifies $M$ tokens and accepts $a \le M$, draft context KV commits only the $a$ newly accepted target states at positions `[P_start .. P_start + a - 1]`.

---

## 3. Draft Forward Pass (`block_size = 8`)

Given `anchor_token_id` at position $P$ (the latest accepted/sampled target token) and `context_len = P` context tokens already in the draft KV cache:

1. **Query Input:** `tokens = [anchor_token_id, 248077, 248077, 248077, 248077, 248077, 248077, 248077]` at `positions = [P, P+1, ..., P+7]`.
   - Embed via target's `model.language_model.embed_tokens.weight` (`[8, 2048]`, scale `1.0`).
2. **5 Draft Layers ($l = 0..4$):**
   - **Pre-attention RMSNorm (`w * norm`):** `h_norm, residual = rmsnorm(h, residual, input_layernorm.weight)`.
   - **Grouped Dynamic Conv (`attention_conv`, `k = 2, g = 16`, `num_groups = 128`):**
     - `coeffs = h_norm @ attention_conv.kernel_projection.weight^T` (`[8, 512]`) $\to$ reshape `[8, 2, 2, 128]` as `[pos, side, tap, group]` (`side 0 = prepare`, `side 1 = finish`; `tap 0 = current`, `tap 1 = pos - 1`).
     - `prepare` (`side = 0`), for `pos = 0..7`, channel `ch = 0..2047`, `grp = ch / 16`:
       $$y[\text{pos}, ch] = (\text{base}[0, 0, ch] + \text{coeffs}[\text{pos}, 0, 0, \text{grp}]) \cdot x[\text{pos}, ch] + \mathbb{I}[\text{pos} \ge 1]\, (\text{base}[0, 1, ch] + \text{coeffs}[\text{pos}, 0, 1, \text{grp}]) \cdot x[\text{pos}-1, ch]$$
       *(Computed in FP32, cast to BF16. Note: convolution is block-local `pos >= tap` so `pos = 0` never reads prior blocks.)*
   - **Causal Sliding-Window Attention (`sliding_window = 2048`):**
     - `Q = q_proj(y)` `[8, 16, 128]`, `q_norm` (`[128]`, `w * norm`), full `128`-dim NeoX RoPE at `[P..P+7]`.
     - `K = k_proj(y)` `[8, 2, 128]`, `k_norm` (`[128]`, `w * norm`), full `128`-dim NeoX RoPE at `[P..P+7]`.
     - `V = v_proj(y)` `[8, 2, 128]`.
     - Each query at `pos = P + q` ($q \in \{0..7\}$) attends causally to context KV entries in `[max(0, P + q - 2047), P - 1]` **plus** query entries `0..q` (`[P .. P + q]`), scale $1/\sqrt{128}$, FP32 softmax.
     - *(Do NOT permanently commit the 7 `<|MASK|>` K/Vs into the context KV cache.)*
     - `attn_out = o_proj(attn)` (`[8, 2048]`).
   - **Attention Conv Finish (`side = 1`):** apply the same grouped dynamic conv formula with `base_kernel[1]` and `coeffs[:, 1]` to `attn_out`.
   - **Post-attention Norm + MLP Conv + SwiGLU MLP:**
     - `h_norm, residual = rmsnorm(attn_conv_out, residual, post_attention_layernorm.weight)`
     - `mlp_conv.prepare` (`side = 0`) $\to$ `down_proj(SiLU(gate_proj(x)) * up_proj(x))` (`intermediate_size = 6144`) $\to$ `mlp_conv.finish` (`side = 1`).
3. **Final Norm:** `out, _ = rmsnorm(h, residual, norm.weight)` (`w * norm`).
   - Slice the **7 draft positions** `out[1..7]` (`[7, 2048]`, predicting positions `P+1 .. P+7`).

---

## 4. Low-Rank Candidate Selector (`rank = 256, top_k = 16`) & Greedy Walk

1. **Unary Candidates:**
   - Compute logits via shared target `lm_head.weight`: `logits = out[1..7] @ lm_head.weight^T` (`[7, 248320]`).
   - Take top-`16` per draft step $s \in \{0..6\}$: `candidate_ids[s, 0..15]` (`I32 [7, 16]`), `unary_logits[s, 0..15]` (`F32 [7, 16]`).
2. **Low-Rank Edge Scoring:**
   - Project draft hidden states: `z = out[1..7] @ candidate_selector.hidden_projection.weight^T` (`[256, 2048]`) $\to$ `F32 [7, 256]`.
   - For step $s \in \{0..6\}$:
     - `S = successor_codebook[candidate_ids[s]]` (`[16, 256]`).
     - If $s == 0$: predecessor ID is single `anchor_token_id` (row `P` of edge matrix `1 x 16`).
     - If $s > 0$: predecessor IDs are `candidate_ids[s - 1]` (`[16, 256]`, `16 x 16` edge matrix).
     - Edge score:
       $$\text{score}_s[p, c] = \text{unary\_logits}[s, c] + \sum_{r=0}^{255} \text{predecessor\_codebook}[\text{pred}_p, r] \cdot z[s, r] \cdot S[c, r]$$
3. **Sequential Candidate Walk & Confidence $c_1..c_7$:**
   - Start at $p_0 = 0$; for $s = 0..6$:
     - $c_s^* = \arg\max_{c \in [0..15]} \text{score}_s[p_s, c]$
     - `draft_token[s] = candidate_ids[s, c_s^*]`
     - Softmax confidence for DynHorizon: $c_{s+1} = \text{softmax}_c(\text{score}_s[p_s, c])[c_s^*]$
     - $p_{s+1} = c_s^*$.

---

## 5. Exact Tensor Inventory (`model/dflash2/model.safetensors`, 81 BF16 Tensors)

| Tensor Name | Dtype | Shape |
|---|---|---|
| `fc.weight` | `BF16` | `[2048, 10240]` |
| `hidden_norm.weight` | `BF16` | `[2048]` |
| `norm.weight` | `BF16` | `[2048]` |
| `candidate_selector.hidden_projection.weight` | `BF16` | `[256, 2048]` |
| `candidate_selector.predecessor_codebook` | `BF16` | `[248320, 256]` |
| `candidate_selector.successor_codebook` | `BF16` | `[248320, 256]` |
| `layers.{0..4}.input_layernorm.weight` | `BF16` | `[2048]` |
| `layers.{0..4}.post_attention_layernorm.weight` | `BF16` | `[2048]` |
| `layers.{0..4}.attention_conv.base_kernel` | `BF16` | `[2, 2, 2048]` |
| `layers.{0..4}.attention_conv.kernel_projection.weight` | `BF16` | `[512, 2048]` |
| `layers.{0..4}.mlp_conv.base_kernel` | `BF16` | `[2, 2, 2048]` |
| `layers.{0..4}.mlp_conv.kernel_projection.weight` | `BF16` | `[512, 2048]` |
| `layers.{0..4}.self_attn.q_proj.weight` | `BF16` | `[2048, 2048]` |
| `layers.{0..4}.self_attn.k_proj.weight` | `BF16` | `[256, 2048]` |
| `layers.{0..4}.self_attn.v_proj.weight` | `BF16` | `[256, 2048]` |
| `layers.{0..4}.self_attn.o_proj.weight` | `BF16` | `[2048, 2048]` |
| `layers.{0..4}.self_attn.q_norm.weight` | `BF16` | `[128]` |
| `layers.{0..4}.self_attn.k_norm.weight` | `BF16` | `[128]` |
| `layers.{0..4}.mlp.gate_proj.weight` | `BF16` | `[6144, 2048]` |
| `layers.{0..4}.mlp.up_proj.weight` | `BF16` | `[6144, 2048]` |
| `layers.{0..4}.mlp.down_proj.weight` | `BF16` | `[2048, 6144]` |
