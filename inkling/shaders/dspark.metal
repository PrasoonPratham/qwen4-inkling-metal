#include "common.metal"

struct InkDsparkMixParams {
    uint64_t mix_w_off;      // F32 [4]
    uint64_t norm_w_off;     // F32 [D]
    uint32_t T;              // number of tokens
    uint32_t D;              // 2304
    float    eps;            // 1e-6
    uint32_t _pad0;
};

struct InkDsparkKvStoreParams {
    uint32_t T;
    uint32_t ctx_offset;
    uint32_t num_kv_heads;   // 8
    uint32_t head_dim;       // 128
    uint32_t is_global;      // 1 or 0
    uint32_t kv_ring_cap;    // 2048
    uint32_t kv_is_fp8;      // 0 or 1
    uint32_t _pad0;
};

struct InkDsparkAttnParams {
    uint32_t B;              // block_size (8)
    uint32_t ctx_len;        // existing context KV length before this block
    uint32_t num_q_heads;    // 24
    uint32_t num_kv_heads;   // 8
    uint32_t head_dim;       // 128
    uint32_t window_size;    // 1025 for local layers, 0 for global
    uint32_t kv_page_tokens; // 2048
    uint32_t kv_is_fp8;      // 0 or 1
    float    scale;          // 1 / sqrt(128)
    uint32_t num_splits;     // split count for context KV
};

struct InkDsparkMarkovParams {
    uint64_t w1_off;         // BF16 [200058, 256]
    uint64_t w2_off;         // BF16 [200058, 256]
    uint64_t w2_bias_off;    // F32 [200058]
    uint64_t jbias_off;      // F32 [768]
    uint32_t unpadded_vocab; // 200058
    uint32_t rank;           // 256
    uint32_t hidden_dim;     // 2304
    uint32_t slot_idx;       // 0..6 (for draft token 1..7)
    uint32_t num_chunks;     // 256
    uint32_t write_logits;   // 1 if temp > 0, else 0
    float    softcap;        // 30.0
    uint32_t _pad0;
};

// =============================================================================
// 1. DSpark Context Tap Mix + RMSNorm (for blk.{0..2} & markov_ctx)
// =============================================================================

kernel void dspark_ctx_mix_norm_f32(
    device const float* tap0         [[buffer(0)]], // [T, D]
    device const float* tap1         [[buffer(1)]],
    device const float* tap2         [[buffer(2)]],
    device const float* tap3         [[buffer(3)]],
    device const uchar* gguf_base    [[buffer(4)]],
    device float*       out          [[buffer(5)]], // [T, D]
    constant InkDsparkMixParams& p   [[buffer(6)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  t                          [[threadgroup_position_in_grid]]
) {
    if (t >= p.T) return;
    threadgroup float sg_sums[8];
    threadgroup float w_mix[4];

    if (tid < 4u) {
        w_mix[tid] = read_f32_unaligned(gguf_base + p.mix_w_off + uint64_t(tid) * 4ULL);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m0 = w_mix[0], m1 = w_mix[1], m2 = w_mix[2], m3 = w_mix[3];
    uint64_t row_off = uint64_t(t) * p.D;

    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float v = m0 * tap0[row_off + d]
                + m1 * tap1[row_off + d]
                + m2 * tap2[row_off + d]
                + m3 * tap3[row_off + d];
        out[row_off + d] = v;
        sq += v * v;
    }

    float s = simd_sum(sq);
    if (lane == 0) sg_sums[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += sg_sums[i];
        sg_sums[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    device const uchar* nw = gguf_base + p.norm_w_off;
    for (uint d = tid; d < p.D; d += 256u) {
        out[row_off + d] *= inv_rms * read_f32_unaligned(nw + uint64_t(d) * 4ULL);
    }
}

// =============================================================================
// 2. DSpark Context KV Append (K_ctx & V_ctx into SWA-1025 ring or Global 1M page)
// =============================================================================

struct InkDsparkPageEntry {
    uint64_t k_addr;
    uint64_t v_addr;
};

kernel void dspark_store_ctx_kv_f32(
    device const float*               K          [[buffer(0)]], // [T, 8, 128]
    device const float*               V          [[buffer(1)]], // [T, 8, 128]
    device void*                      swa_k      [[buffer(2)]],
    device void*                      swa_v      [[buffer(3)]],
    device const InkDsparkPageEntry*  page_table [[buffer(4)]],
    constant InkDsparkKvStoreParams&  p          [[buffer(5)]],
    uint3 gid                                    [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= p.head_dim || h >= p.num_kv_heads || t >= p.T) return;

    uint pos = p.ctx_offset + t;
    uint64_t src_idx = (uint64_t(t) * p.num_kv_heads + h) * p.head_dim + d;
    float kv = K[src_idx];
    float vv = V[src_idx];

    device void* dk_base;
    device void* dv_base;
    uint64_t dst_off;
    if (p.is_global != 0u) {
        uint page_idx = pos / p.kv_ring_cap;
        uint slot = pos - page_idx * p.kv_ring_cap;
        dk_base = (device void*)(page_table[page_idx].k_addr);
        dv_base = (device void*)(page_table[page_idx].v_addr);
        dst_off = (uint64_t(slot) * p.num_kv_heads + h) * p.head_dim + d;
    } else {
        uint slot = pos & (p.kv_ring_cap - 1u);
        dk_base = swa_k;
        dv_base = swa_v;
        dst_off = (uint64_t(slot) * p.num_kv_heads + h) * p.head_dim + d;
    }

    if (p.kv_is_fp8 != 0u) {
        ((device uchar*)dk_base)[dst_off] = f32_to_e4m3fn(kv);
        ((device uchar*)dv_base)[dst_off] = f32_to_e4m3fn(vv);
    } else {
        ((device bfloat*)dk_base)[dst_off] = bfloat(kv);
        ((device bfloat*)dv_base)[dst_off] = bfloat(vv);
    }
}

// =============================================================================
// 3. Build DSpark 8-token Block Input: slot 0 = anchor_norm, slots 1..7 = mask_embd[0..6]
// =============================================================================

kernel void dspark_build_block_input_f32(
    device const float* anchor_norm  [[buffer(0)]], // [D]
    device const uchar* gguf_base    [[buffer(1)]],
    device float*       block_x      [[buffer(2)]], // [8, D]
    constant uint64_t&  mask_off     [[buffer(3)]],
    constant uint&      D            [[buffer(4)]],
    constant uint&      B            [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= D || s >= B) return;

    if (s == 0u) {
        block_x[d] = anchor_norm[d];
    } else {
        uint mask_row = s - 1u; // 0..6
        float v = read_f32_unaligned(gguf_base + mask_off + (uint64_t(mask_row) * D + d) * 4ULL);
        block_x[uint64_t(s) * D + d] = v;
    }
}

// =============================================================================
// 4. DSpark Bidirectional Block Attention over [Context KV (SWA/Global), Block KV (8)]
//    Split-KV over Context KV + Block KV so 1M context stays saturated across 40 cores!
// =============================================================================

static inline float4 ds_load_kv4(device const void* base, uint64_t off, uint is_fp8) {
    if (is_fp8 != 0u) {
        uchar4 c = *(device const uchar4*)((device const uchar*)base + off);
        return float4(e4m3fn_to_f32(c.x), e4m3fn_to_f32(c.y), e4m3fn_to_f32(c.z), e4m3fn_to_f32(c.w));
    } else {
        return float4(*(device const bfloat4*)((device const bfloat*)base + off));
    }
}

kernel void dspark_attn_split_f32(
    device const float*              Q_blk      [[buffer(0)]], // [B, 24, 128]
    device const float*              K_blk      [[buffer(1)]], // [B, 8, 128]
    device const float*              V_blk      [[buffer(2)]], // [B, 8, 128]
    device const void*               swa_k      [[buffer(3)]],
    device const void*               swa_v      [[buffer(4)]],
    device const InkDsparkPageEntry* page_table [[buffer(5)]],
    device float*                    split_m    [[buffer(6)]], // [B, 24, num_splits]
    device float*                    split_l    [[buffer(7)]], // [B, 24, num_splits]
    device float*                    split_o    [[buffer(8)]], // [B, 24, num_splits, 128]
    constant InkDsparkAttnParams&    p          [[buffer(9)]],
    uint  tid                                   [[thread_index_in_threadgroup]],
    uint  sgid                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    // tgid.x = split_idx (0..num_splits-1), tgid.y = kv_head (0..7)
    // Processes all B <= 8 query tokens and 3 GQA Q heads per kv_head!
    // SG 0..2 handle Q heads 0..2; SG 3 helps load KV into TG mem.
    uint split_idx = tgid.x;
    uint kv_h = tgid.y;
    if (split_idx >= p.num_splits || kv_h >= p.num_kv_heads) return;

    uint gqa = p.num_q_heads / p.num_kv_heads; // 3
    uint qh_base = kv_h * gqa;
    uint d4 = lane * 4u;

    // Total keys = [ctx_start .. ctx_len) + B block keys [0..B-1]
    // Note: for SWA window_size=1025, slot b at pos=(ctx_len + b) sees context t >= pos - (window_size - 1)
    uint min_ctx_start = 0u;
    if (p.window_size > 0u && p.ctx_len + 1u > p.window_size) {
        min_ctx_start = (p.ctx_len + 1u) - p.window_size;
    }
    uint ctx_valid = p.ctx_len - min_ctx_start;
    uint ctx_chunk = (ctx_valid + p.num_splits - 1u) / p.num_splits;
    uint s_beg = min_ctx_start + split_idx * ctx_chunk;
    uint s_end = min(p.ctx_len, s_beg + ctx_chunk);

    threadgroup float4 tg_k[4][32];
    threadgroup float4 tg_v[4][32];

    float4 q_reg[8];
    float4 o_reg[8];
    float  m_reg[8];
    float  l_reg[8];

    if (sgid < gqa) {
        uint qh = qh_base + sgid;
        for (uint b = 0; b < p.B; ++b) {
            q_reg[b] = *(device const float4*)(Q_blk + (uint64_t(b) * p.num_q_heads + qh) * p.head_dim + d4);
            o_reg[b] = float4(0.0f);
            m_reg[b] = -INFINITY;
            l_reg[b] = 0.0f;
        }
    }

    // 1) Scan assigned slice of context KV
    for (uint t0 = s_beg; t0 < s_end; t0 += 4u) {
        uint t = t0 + sgid;
        if (t < s_end) {
            device const void* k_base;
            device const void* v_base;
            uint64_t elem_off;
            if (p.window_size == 0u) {
                uint page_idx = t / p.kv_page_tokens;
                uint slot = t - page_idx * p.kv_page_tokens;
                k_base = (device const void*)(page_table[page_idx].k_addr);
                v_base = (device const void*)(page_table[page_idx].v_addr);
                elem_off = (uint64_t(slot) * p.num_kv_heads + kv_h) * p.head_dim + d4;
            } else {
                uint slot = t & (p.kv_page_tokens - 1u);
                k_base = swa_k;
                v_base = swa_v;
                elem_off = (uint64_t(slot) * p.num_kv_heads + kv_h) * p.head_dim + d4;
            }
            tg_k[sgid][lane] = ds_load_kv4(k_base, elem_off, p.kv_is_fp8);
            tg_v[sgid][lane] = ds_load_kv4(v_base, elem_off, p.kv_is_fp8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid < gqa) {
            uint cnt = min(4u, s_end - t0);
            for (uint s = 0; s < cnt; ++s) {
                uint tk = t0 + s;
                float4 kv = tg_k[s][lane];
                float4 vv = tg_v[s][lane];
                for (uint b = 0; b < p.B; ++b) {
                    if (p.window_size > 0u && (p.ctx_len + b - tk) >= p.window_size) {
                        continue;
                    }
                    float sc = simd_sum(dot(q_reg[b], kv)) * p.scale;
                    float m_new = max(m_reg[b], sc);
                    float alpha = exp(m_reg[b] - m_new);
                    float pw = exp(sc - m_new);
                    m_reg[b] = m_new;
                    l_reg[b] = l_reg[b] * alpha + pw;
                    o_reg[b] = o_reg[b] * alpha + pw * vv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2) Split 0 ALSO attends to the B bidirectional block keys K_blk/V_blk
    if (split_idx == 0u) {
        for (uint bk0 = 0; bk0 < p.B; bk0 += 4u) {
            uint bk = bk0 + sgid;
            if (bk < p.B) {
                uint64_t blk_off = (uint64_t(bk) * p.num_kv_heads + kv_h) * p.head_dim + d4;
                tg_k[sgid][lane] = *(device const float4*)(K_blk + blk_off);
                tg_v[sgid][lane] = *(device const float4*)(V_blk + blk_off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgid < gqa) {
                uint cnt = min(4u, p.B - bk0);
                for (uint s = 0; s < cnt; ++s) {
                    float4 kv = tg_k[s][lane];
                    float4 vv = tg_v[s][lane];
                    for (uint b = 0; b < p.B; ++b) {
                        float sc = simd_sum(dot(q_reg[b], kv)) * p.scale;
                        float m_new = max(m_reg[b], sc);
                        float alpha = exp(m_reg[b] - m_new);
                        float pw = exp(sc - m_new);
                        m_reg[b] = m_new;
                        l_reg[b] = l_reg[b] * alpha + pw;
                        o_reg[b] = o_reg[b] * alpha + pw * vv;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sgid < gqa) {
        uint qh = qh_base + sgid;
        for (uint b = 0; b < p.B; ++b) {
            uint64_t idx = (uint64_t(b) * p.num_q_heads + qh) * p.num_splits + split_idx;
            if (lane == 0) {
                split_m[idx] = m_reg[b];
                split_l[idx] = l_reg[b];
            }
            *(device float4*)(split_o + idx * p.head_dim + d4) = o_reg[b];
        }
    }
}

kernel void dspark_attn_reduce_f32(
    device const float*           split_m [[buffer(0)]],
    device const float*           split_l [[buffer(1)]],
    device const float*           split_o [[buffer(2)]],
    device float*                 out     [[buffer(3)]], // [B, 24, 128]
    constant InkDsparkAttnParams& p       [[buffer(4)]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]]
) {
    uint qh = tgid.x;
    uint b = tgid.y;
    if (qh >= p.num_q_heads || b >= p.B) return;

    uint d4 = lane * 4u;
    uint64_t base = (uint64_t(b) * p.num_q_heads + qh) * p.num_splits;

    float mg = -INFINITY;
    for (uint s = 0; s < p.num_splits; ++s) {
        mg = max(mg, split_m[base + s]);
    }
    float lg = 0.0f;
    float4 og = float4(0.0f);
    for (uint s = 0; s < p.num_splits; ++s) {
        float ls = split_l[base + s];
        if (ls > 0.0f) {
            float w = exp(split_m[base + s] - mg);
            lg += ls * w;
            og += *(device const float4*)(split_o + (base + s) * p.head_dim + d4) * w;
        }
    }
    float inv_l = 1.0f / (lg + 1e-20f);
    *(device float4*)(out + (uint64_t(b) * p.num_q_heads + qh) * p.head_dim + d4) = og * inv_l;
}

// =============================================================================
// 5. DSpark Sequential Markov Head (zero-CPU-sync loop across slots 1..7)
//    spec §5.3:
//      joint = [state(256), markov_w1[prev](256), h_draft[i](2304), f_rnn(2304)]
//      raw = joint @ joint_proj.T + bias -> [gate(256), cand(256), out(256)]
//      state = sig(gate)*state + (1 - sig(gate))*tanh(cand)
//      latent = tanh(out)
//      logits[i] = 30 * tanh((base[i] + latent @ w2.T + w2_bias) / 30)
// =============================================================================

kernel void dspark_concat_joint_f32(
    device const float*              state        [[buffer(0)]], // [256]
    device const uchar*              gguf_base    [[buffer(1)]],
    device const int*                draft_tokens [[buffer(2)]], // [8] (slot 0 = anchor)
    device const float*              h_draft      [[buffer(3)]], // [8, 2304]
    device const float*              f_rnn        [[buffer(4)]], // [2304]
    device float*                    joint_out    [[buffer(5)]], // [5120]
    constant InkDsparkMarkovParams&  p            [[buffer(6)]],
    uint  gid                                     [[thread_position_in_grid]]
) {
    uint total = p.rank * 2u + p.hidden_dim * 2u; // 5120
    if (gid >= total) return;

    if (gid < p.rank) {
        joint_out[gid] = state[gid];
    } else if (gid < p.rank * 2u) {
        uint r = gid - p.rank;
        int prev_tok = draft_tokens[p.slot_idx]; // slot_idx=0 reads anchor, 1 reads draft_1...
        if (prev_tok < 0 || uint(prev_tok) >= p.unpadded_vocab) {
            joint_out[gid] = 0.0f;
        } else {
            uint64_t off = p.w1_off + (uint64_t(prev_tok) * p.rank + r) * 2ULL;
            joint_out[gid] = float(read_bf16_unaligned(gguf_base + off));
        }
    } else if (gid < p.rank * 2u + p.hidden_dim) {
        uint d = gid - p.rank * 2u;
        // h_draft slot is p.slot_idx + 1 (slots 1..7)
        joint_out[gid] = h_draft[uint64_t(p.slot_idx + 1u) * p.hidden_dim + d];
    } else {
        uint d = gid - (p.rank * 2u + p.hidden_dim);
        joint_out[gid] = f_rnn[d];
    }
}

kernel void dspark_markov_state_update_f32(
    device const float*             raw       [[buffer(0)]], // [768]
    device const uchar*             gguf_base [[buffer(1)]],
    device float*                   state     [[buffer(2)]], // [256]
    device float*                   latent    [[buffer(3)]], // [256]
    constant InkDsparkMarkovParams& p         [[buffer(4)]],
    uint  r                                   [[thread_position_in_grid]]
) {
    if (r >= p.rank) return;

    device const uchar* jb = gguf_base + p.jbias_off;
    float g = raw[r] + read_f32_unaligned(jb + uint64_t(r) * 4ULL);
    float c = raw[p.rank + r] + read_f32_unaligned(jb + uint64_t(p.rank + r) * 4ULL);
    float o = raw[2u * p.rank + r] + read_f32_unaligned(jb + uint64_t(2u * p.rank + r) * 4ULL);

    float sig_g = sigmoid_f32(g);
    float st = state[r];
    state[r] = sig_g * st + (1.0f - sig_g) * tanh(c);
    latent[r] = tanh(o);
}

// Precompute parallel f_rnn + h_draft[1..n_draft] contributions + jbias across all n_draft slots.
// Grid: (raw_dim, 1), TG: (128, 1). Reads joint_proj[:, 2*rank:] ONCE instead of 7 times!
kernel void dspark_markov_precompute_hf_f32(
    device const float*             h_draft   [[buffer(0)]], // [8, D]
    device const float*             f_rnn     [[buffer(1)]], // [D]
    device const uchar*             gguf_base [[buffer(2)]],
    device float*                   pre_raw   [[buffer(3)]], // [n_draft, raw_dim]
    constant InkDsparkMarkovParams& p         [[buffer(4)]],
    constant uint64_t&              jw_off    [[buffer(5)]],
    constant uint&                  n_draft   [[buffer(6)]],
    uint  tid                                 [[thread_index_in_threadgroup]],
    uint  sgid                                [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]],
    uint  r                                   [[threadgroup_position_in_grid]]
) {
    uint raw_dim = p.rank * 3u;
    if (r >= raw_dim) return;
    uint joint_dim = p.rank * 2u + p.hidden_dim * 2u;
    device const uchar* wrow = gguf_base + jw_off + uint64_t(r) * uint64_t(joint_dim) * 2ULL;

    threadgroup float sg_f[4];
    threadgroup float sg_h[4][7];

    // 1. f_rnn part + jbias (constant across all 7 slots)
    uint f_off = p.rank * 2u + p.hidden_dim;
    float f_acc = 0.0f;
    for (uint k = tid * 4u; k < p.hidden_dim; k += 512u) {
        uint2 wb = read_u32x2_unaligned(wrow + uint64_t(f_off + k) * 2ULL);
        float4 xv = *(device const float4*)(f_rnn + k);
        f_acc += dot(float4(as_type<bfloat4>(wb)), xv);
    }
    float f_sg = simd_sum(f_acc);
    if (lane == 0u) sg_f[sgid] = f_sg;

    // 2. h_draft[1..n_draft] part reading W_h ONCE
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f, h4 = 0.0f, h5 = 0.0f, h6 = 0.0f;
    uint h_off = p.rank * 2u;
    for (uint k = tid * 4u; k < p.hidden_dim; k += 512u) {
        uint2 wb = read_u32x2_unaligned(wrow + uint64_t(h_off + k) * 2ULL);
        float4 w4 = float4(as_type<bfloat4>(wb));
        h0 += dot(w4, *(device const float4*)(h_draft + 1ULL * p.hidden_dim + k));
        if (n_draft > 1u) h1 += dot(w4, *(device const float4*)(h_draft + 2ULL * p.hidden_dim + k));
        if (n_draft > 2u) h2 += dot(w4, *(device const float4*)(h_draft + 3ULL * p.hidden_dim + k));
        if (n_draft > 3u) h3 += dot(w4, *(device const float4*)(h_draft + 4ULL * p.hidden_dim + k));
        if (n_draft > 4u) h4 += dot(w4, *(device const float4*)(h_draft + 5ULL * p.hidden_dim + k));
        if (n_draft > 5u) h5 += dot(w4, *(device const float4*)(h_draft + 6ULL * p.hidden_dim + k));
        if (n_draft > 6u) h6 += dot(w4, *(device const float4*)(h_draft + 7ULL * p.hidden_dim + k));
    }
    float ha[7] = {h0, h1, h2, h3, h4, h5, h6};
    for (uint s = 0u; s < n_draft; ++s) {
        float hs = simd_sum(ha[s]);
        if (lane == 0u) sg_h[sgid][s] = hs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_draft) {
        float jbias = read_f32_unaligned(gguf_base + p.jbias_off + uint64_t(r) * 4ULL);
        float f_tot = sg_f[0] + sg_f[1] + sg_f[2] + sg_f[3] + jbias;
        float h_tot = sg_h[0][tid] + sg_h[1][tid] + sg_h[2][tid] + sg_h[3][tid];
        pre_raw[uint64_t(tid) * raw_dim + r] = f_tot + h_tot;
    }
}

// Sequential Markov recurrence step: [state_in, w1[prev]] @ joint_proj[:, :2*rank].T + pre_raw -> state_out, latent.
// Grid: (rank, 1), TG: (32, 1) -> 0 TG barriers, ping-pongs state_in/state_out cleanly!
kernel void dspark_markov_step_state_f32(
    device const float*             state_in     [[buffer(0)]],
    device const int*               draft_tokens [[buffer(1)]],
    device const float*             pre_raw      [[buffer(2)]],
    device const uchar*             gguf_base    [[buffer(3)]],
    device float*                   state_out    [[buffer(4)]],
    device float*                   latent       [[buffer(5)]],
    constant InkDsparkMarkovParams& p            [[buffer(6)]],
    constant uint64_t&              jw_off       [[buffer(7)]],
    uint  lane                                   [[thread_index_in_simdgroup]],
    uint  r                                      [[threadgroup_position_in_grid]]
) {
    if (r >= p.rank) return;
    uint joint_dim = p.rank * 2u + p.hidden_dim * 2u;
    uint raw_dim = p.rank * 3u;
    uint64_t w_stride = uint64_t(joint_dim) * 2ULL;

    device const uchar* wg = gguf_base + jw_off + uint64_t(r) * w_stride;
    device const uchar* wc = wg + uint64_t(p.rank) * w_stride;
    device const uchar* wo = wc + uint64_t(p.rank) * w_stride;

    int prev_tok = draft_tokens[p.slot_idx];
    bool valid_tok = (prev_tok >= 0 && uint(prev_tok) < p.unpadded_vocab);
    device const uchar* w1_row = valid_tok ? (gguf_base + p.w1_off + uint64_t(prev_tok) * uint64_t(p.rank) * 2ULL) : nullptr;

    float g_acc = 0.0f, c_acc = 0.0f, o_acc = 0.0f;
    for (uint k = lane * 8u; k < p.rank; k += 256u) {
        float4 st0 = (p.slot_idx == 0u) ? float4(0.0f) : *(device const float4*)(state_in + k);
        float4 st1 = (p.slot_idx == 0u) ? float4(0.0f) : *(device const float4*)(state_in + k + 4u);

        float4 w1_0 = float4(0.0f), w1_1 = float4(0.0f);
        if (valid_tok) {
            uint4 w1b = read_u32x4_unaligned(w1_row + uint64_t(k) * 2ULL);
            w1_0 = float4(as_type<bfloat4>(w1b.xy));
            w1_1 = float4(as_type<bfloat4>(w1b.zw));
        }

        uint64_t k_off = uint64_t(k) * 2ULL;
        uint64_t w1_off = uint64_t(p.rank + k) * 2ULL;

        uint4 gb0 = read_u32x4_unaligned(wg + k_off);
        uint4 gb1 = read_u32x4_unaligned(wg + w1_off);
        g_acc += dot(float4(as_type<bfloat4>(gb0.xy)), st0) + dot(float4(as_type<bfloat4>(gb0.zw)), st1)
               + dot(float4(as_type<bfloat4>(gb1.xy)), w1_0) + dot(float4(as_type<bfloat4>(gb1.zw)), w1_1);

        uint4 cb0 = read_u32x4_unaligned(wc + k_off);
        uint4 cb1 = read_u32x4_unaligned(wc + w1_off);
        c_acc += dot(float4(as_type<bfloat4>(cb0.xy)), st0) + dot(float4(as_type<bfloat4>(cb0.zw)), st1)
               + dot(float4(as_type<bfloat4>(cb1.xy)), w1_0) + dot(float4(as_type<bfloat4>(cb1.zw)), w1_1);

        uint4 ob0 = read_u32x4_unaligned(wo + k_off);
        uint4 ob1 = read_u32x4_unaligned(wo + w1_off);
        o_acc += dot(float4(as_type<bfloat4>(ob0.xy)), st0) + dot(float4(as_type<bfloat4>(ob0.zw)), st1)
               + dot(float4(as_type<bfloat4>(ob1.xy)), w1_0) + dot(float4(as_type<bfloat4>(ob1.zw)), w1_1);
    }

    float g_tot = simd_sum(g_acc);
    float c_tot = simd_sum(c_acc);
    float o_tot = simd_sum(o_acc);
    if (lane == 0u) {
        uint64_t p_off = uint64_t(p.slot_idx) * raw_dim;
        float g = g_tot + pre_raw[p_off + r];
        float c = c_tot + pre_raw[p_off + p.rank + r];
        float o = o_tot + pre_raw[p_off + 2u * p.rank + r];
        float sig_g = sigmoid_f32(g);
        float st = (p.slot_idx == 0u) ? 0.0f : state_in[r];
        state_out[r] = sig_g * st + (1.0f - sig_g) * tanh(c);
        latent[r] = tanh(o);
    }
}

// Stage 1: Fused markov_w2 GEMV + base add + bias + softcap(30) + online (max, sum_exp, argmax)
kernel void dspark_markov_vocab_stage1_f32(
    device const float*             base_logits  [[buffer(0)]], // [7, unpadded_vocab]
    device const float*             latent       [[buffer(1)]], // [256]
    device const uchar*             gguf_base    [[buffer(2)]],
    device float*                   chunk_max    [[buffer(3)]], // [num_chunks]
    device float*                   chunk_l      [[buffer(4)]], // [num_chunks]
    device int*                     chunk_tok    [[buffer(5)]], // [num_chunks]
    device float*                   logits_out   [[buffer(6)]], // optional [unpadded_vocab] if write_logits
    constant InkDsparkMarkovParams& p            [[buffer(7)]],
    uint  tid                                    [[thread_index_in_threadgroup]],
    uint  sgid                                   [[simdgroup_index_in_threadgroup]],
    uint  lane                                   [[thread_index_in_simdgroup]],
    uint  tgid                                   [[threadgroup_position_in_grid]]
) {
    // 128 threads/TG (4 SGs), 256 TGs grid. Each SG loops over rows assigned to this TG.
    // Within each SG, 1 row at a time? Wait: rank=256 = 8 * 32 lanes (4 float4s? 8 floats per lane = 2 float4s!).
    // Even better: 1 row per SG -> 4 rows per step, or 2 rows per SG -> 8 rows per step!
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup int   sg_t[4];

    device const float* brow = base_logits + uint64_t(p.slot_idx) * p.unpadded_vocab;
    device const uchar* w2 = gguf_base + p.w2_off;
    device const uchar* w2b = gguf_base + p.w2_bias_off;

    // Preload latent[256] into registers (8 floats = 2 float4s per lane across 32 lanes!)
    uint elem = lane * 8u; // 0, 8, ..., 248 (covers 256!)
    float4 l0 = *(device const float4*)(latent + elem);
    float4 l1 = *(device const float4*)(latent + elem + 4u);

    float local_m = -INFINITY;
    float local_l = 0.0f;
    int   local_t = 0;

    uint stride = p.num_chunks * 4u; // 4 SGs per TG
    for (uint row = tgid * 4u + sgid; row < p.unpadded_vocab; row += stride) {
        uint4 wb = read_u32x4_unaligned(w2 + (uint64_t(row) * p.rank + elem) * 2ULL);
        float d = dot(float4(as_type<bfloat4>(wb.xy)), l0)
                + dot(float4(as_type<bfloat4>(wb.zw)), l1);
        float sum = simd_sum(d);
        if (lane == 0) {
            float raw_v = brow[row] + sum + read_f32_unaligned(w2b + uint64_t(row) * 4ULL);
            float lv = softcap_f32(raw_v, p.softcap);
            if (p.write_logits != 0u) {
                logits_out[row] = lv;
            }
            float m_new = max(local_m, lv);
            float alpha = (local_l > 0.0f) ? exp(local_m - m_new) : 0.0f;
            local_l = local_l * alpha + exp(lv - m_new);
            if (lv > local_m || (lv == local_m && int(row) < local_t)) {
                local_t = int(row);
            }
            local_m = m_new;
        }
    }

    if (lane == 0) {
        sg_m[sgid] = local_m;
        sg_l[sgid] = local_l;
        sg_t[sgid] = local_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float mg = -INFINITY;
        int   tg_best = 0;
        for (uint s = 0; s < 4u; ++s) {
            if (sg_m[s] > mg || (sg_m[s] == mg && sg_t[s] < tg_best)) {
                mg = sg_m[s];
                tg_best = sg_t[s];
            }
        }
        float lg = 0.0f;
        for (uint s = 0; s < 4u; ++s) {
            if (sg_l[s] > 0.0f) {
                lg += sg_l[s] * exp(sg_m[s] - mg);
            }
        }
        chunk_max[tgid] = mg;
        chunk_l[tgid] = lg;
        chunk_tok[tgid] = tg_best;
    }
}

kernel void dspark_markov_vocab_stage2_f32(
    device const float*             chunk_max    [[buffer(0)]],
    device const float*             chunk_l      [[buffer(1)]],
    device const int*               chunk_tok    [[buffer(2)]],
    device int*                     draft_tokens [[buffer(3)]], // [8]
    device float*                   draft_probs  [[buffer(4)]], // [7]
    constant InkDsparkMarkovParams& p            [[buffer(5)]],
    uint  tid                                    [[thread_index_in_threadgroup]]
) {
    if (tid > 0u) return;
    float mg = -INFINITY;
    int   best_tok = 0;
    for (uint i = 0; i < p.num_chunks; ++i) {
        float mv = chunk_max[i];
        int   tv = chunk_tok[i];
        if (mv > mg || (mv == mg && tv < best_tok)) {
            mg = mv;
            best_tok = tv;
        }
    }
    float lg = 0.0f;
    for (uint i = 0; i < p.num_chunks; ++i) {
        float ls = chunk_l[i];
        if (ls > 0.0f) {
            lg += ls * exp(chunk_max[i] - mg);
        }
    }
    draft_tokens[p.slot_idx + 1u] = best_tok;
    draft_probs[p.slot_idx] = 1.0f / (lg + 1e-20f);
}

// =============================================================================
// 6. Q8_0 x [8 tokens] GEMM via register-built simdgroup_matrix fragments
//    (no threadgroup staging in the K loop). C'[n, t] = sum_k W[n, k] * X[t, k].
//    TG = 4 simdgroups sharing one 8-row n-tile, split-K 4 ways, reduced at the end.
//    Fragment layout (Apple simdgroup 8x8): lane holds (row fm, cols fn, fn+1) with
//      qid = lane / 4, fm = (qid & 4) + (lane / 2) % 4, fn = (qid & 2) * 2 + (lane % 2) * 2.
//    Requires p.M <= 8 and K % 32 == 0. Grid = (N + 7) / 8 TGs of 128 threads.
// =============================================================================
kernel void gemm_q8_0_x8_mma_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]], // [M, K]
    device float*       y            [[buffer(2)]], // [M, N]
    constant InkGemmParams& p        [[buffer(3)]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    uint n0 = tgid * 8u;
    if (n0 >= p.N) return;

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    uint n_blocks = p.K >> 5;
    uint64_t row_bytes = uint64_t(n_blocks) * 34ULL;
    uint row = min(n0 + fm, p.N - 1u);
    device const uchar* w_row = w_base + p.w_offset + uint64_t(row) * row_bytes;

    // B fragment source rows: tokens fn, fn+1 (zero beyond M)
    bool t0_ok = (fn < p.M);
    bool t1_ok = (fn + 1u < p.M);
    device const float* x0p = x + uint64_t(t0_ok ? fn : 0u) * p.K;
    device const float* x1p = x + uint64_t(t1_ok ? fn + 1u : 0u) * p.K;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // split-K: simdgroup sgid handles blocks sgid, sgid + 4, ...
    for (uint b = sgid; b < n_blocks; b += 4u) {
        device const uchar* blk = w_row + uint64_t(b) * 34ULL;
        float d = float(as_type<half>(read_u16_unaligned(blk)));
        uint k0 = b << 5;
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            ushort qq = read_u16_unaligned(blk + 2u + fn + 8u * s);
            simdgroup_float8x8 a;
            a.thread_elements()[0] = float(as_type<char>(uchar(qq & 0xFFu))) * d;
            a.thread_elements()[1] = float(as_type<char>(uchar(qq >> 8))) * d;
            uint kk = k0 + 8u * s + fm;
            simdgroup_float8x8 bm;
            bm.thread_elements()[0] = t0_ok ? x0p[kk] : 0.0f;
            bm.thread_elements()[1] = t1_ok ? x1p[kk] : 0.0f;
            simdgroup_multiply_accumulate(acc, a, bm, acc);
        }
    }

    threadgroup float red[4][8][8];
    red[sgid][fm][fn] = acc.thread_elements()[0];
    red[sgid][fm][fn + 1u] = acc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            uint t = fn + j;
            uint n = n0 + fm;
            float v = (red[0][fm][t] + red[1][fm][t]) + (red[2][fm][t] + red[3][fm][t]);
            if (t < p.M && n < p.N) {
                uint64_t idx = uint64_t(t) * p.N + n;
                y[idx] = p.add_residual ? (y[idx] + v) : v;
            }
        }
    }
}

// =============================================================================
// 7. Parallel-in-time exact Markov head (Jacobi rounds with prefix commit)
//
// Sequential rule (spec 5.3): slot s uses prev = token of slot s-1 (anchor for s = 0),
// state_s = f(state_{s-1}, w1[prev], h_draft[s+1], f_rnn), tok_s = argmax(base_s + latent_s.w2 + b).
// Round: given guesses g[s] for every slot's prev token, compute all states/latents, score all
// remaining slots in ONE pass over w2, then commit the longest prefix whose prev guesses were
// right (slot n_exact is always right). Fixed point == sequential result; typically 1-2 rounds.
// ctrl[0] = n_exact, ctrl[1] = n_draft. guess[0] = anchor.
// =============================================================================

// Per-slot w1[prev] contribution: w1part[s][r] = joint_proj[r, rank:2*rank] . w1[guess[s]]
// Grid = (3*rank) TGs x 32 threads.
kernel void dspark_mk_w1part_f32(
    device const int*               guess     [[buffer(0)]],
    device const uint*              ctrl      [[buffer(1)]],
    device const uchar*             gguf_base [[buffer(2)]],
    device float*                   w1part    [[buffer(3)]], // [7, 3*rank]
    constant InkDsparkMarkovParams& p         [[buffer(4)]],
    constant uint64_t&              jw_off    [[buffer(5)]],
    uint  lane                                [[thread_index_in_simdgroup]],
    uint  r                                   [[threadgroup_position_in_grid]]
) {
    uint ne = ctrl[0], nd = ctrl[1];
    uint raw_dim = p.rank * 3u;
    if (ne >= nd || r >= raw_dim) return;
    uint joint_dim = p.rank * 2u + p.hidden_dim * 2u;
    device const uchar* wrow = gguf_base + jw_off + uint64_t(r) * uint64_t(joint_dim) * 2ULL + uint64_t(p.rank) * 2ULL;
    float acc[7] = {0, 0, 0, 0, 0, 0, 0};
    for (uint k = lane * 8u; k < p.rank; k += 256u) {
        uint4 wb = read_u32x4_unaligned(wrow + uint64_t(k) * 2ULL);
        float4 w0 = float4(as_type<bfloat4>(wb.xy));
        float4 w1v = float4(as_type<bfloat4>(wb.zw));
        #pragma unroll
        for (uint s = 0; s < 7u; ++s) {
            int tok = guess[s];
            if (s >= ne && s < nd && tok >= 0 && uint(tok) < p.unpadded_vocab) {
                uint4 eb = read_u32x4_unaligned(gguf_base + p.w1_off + (uint64_t(tok) * p.rank + k) * 2ULL);
                acc[s] += dot(w0, float4(as_type<bfloat4>(eb.xy))) + dot(w1v, float4(as_type<bfloat4>(eb.zw)));
            }
        }
    }
    #pragma unroll
    for (uint s = 0; s < 7u; ++s) {
        if (s >= ne && s < nd) {
            float v = simd_sum(acc[s]);
            if (lane == 0u) w1part[uint64_t(s) * raw_dim + r] = v;
        }
    }
}

// Sequential state chain for slots [n_exact, n_draft) in ONE threadgroup (thread r = raw row).
// TG = 3*rank threads (768).
kernel void dspark_mk_chain_f32(
    device const uint*              ctrl      [[buffer(0)]],
    device const float*             pre_raw   [[buffer(1)]], // [7, 3*rank] (h, f_rnn, jbias)
    device const float*             w1part    [[buffer(2)]], // [7, 3*rank]
    device const uchar*             gguf_base [[buffer(3)]],
    device float*                   states    [[buffer(4)]], // [7, rank]
    device float*                   latents   [[buffer(5)]], // [7, rank]
    constant InkDsparkMarkovParams& p         [[buffer(6)]],
    constant uint64_t&              jw_off    [[buffer(7)]],
    uint  tid                                 [[thread_index_in_threadgroup]]
) {
    uint ne = ctrl[0], nd = ctrl[1];
    if (ne >= nd) return;
    threadgroup float st[256];
    threadgroup float raw[768];
    uint raw_dim = p.rank * 3u;
    uint joint_dim = p.rank * 2u + p.hidden_dim * 2u;

    if (tid < p.rank) st[tid] = (ne == 0u) ? 0.0f : states[uint64_t(ne - 1u) * p.rank + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* wrow = gguf_base + jw_off + uint64_t(tid) * uint64_t(joint_dim) * 2ULL;
    for (uint s = ne; s < nd; ++s) {
        if (tid < raw_dim) {
            float acc = 0.0f;
            for (uint k = 0; k < p.rank; k += 8u) {
                uint4 wb = read_u32x4_unaligned(wrow + uint64_t(k) * 2ULL);
                float4 s0 = float4(st[k], st[k + 1u], st[k + 2u], st[k + 3u]);
                float4 s1 = float4(st[k + 4u], st[k + 5u], st[k + 6u], st[k + 7u]);
                acc += dot(float4(as_type<bfloat4>(wb.xy)), s0) + dot(float4(as_type<bfloat4>(wb.zw)), s1);
            }
            raw[tid] = acc + w1part[uint64_t(s) * raw_dim + tid] + pre_raw[uint64_t(s) * raw_dim + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.rank) {
            float g = raw[tid];
            float c = raw[p.rank + tid];
            float o = raw[2u * p.rank + tid];
            float sig_g = sigmoid_f32(g);
            float ns = sig_g * st[tid] + (1.0f - sig_g) * tanh(c);
            st[tid] = ns;
            states[uint64_t(s) * p.rank + tid] = ns;
            latents[uint64_t(s) * p.rank + tid] = tanh(o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// One pass over w2 scoring every remaining slot: per-chunk (max, sum_exp, argmax) of
// softcap(base_s + latent_s . w2 + b). init_mode: latent = 0 (skip w2) for the initial guesses.
// Grid = num_chunks TGs x 128 threads (4 SGs, 1 vocab row per SG step, 8 elems/lane).
kernel void dspark_mk_vocab_f32(
    device const float*             base_logits [[buffer(0)]], // [7, V]
    device const float*             latents     [[buffer(1)]], // [7, rank]
    device const uint*              ctrl        [[buffer(2)]],
    device const uchar*             gguf_base   [[buffer(3)]],
    device float*                   chunk_max   [[buffer(4)]], // [7, num_chunks]
    device float*                   chunk_l     [[buffer(5)]],
    device int*                     chunk_tok   [[buffer(6)]],
    constant InkDsparkMarkovParams& p           [[buffer(7)]],
    constant uint&                  init_mode   [[buffer(8)]],
    uint  tid                                   [[thread_index_in_threadgroup]],
    uint  sgid                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint  tgid                                  [[threadgroup_position_in_grid]]
) {
    uint ne = (init_mode != 0u) ? 0u : ctrl[0];
    uint nd = ctrl[1];
    if (ne >= nd) return;
    threadgroup float sg_m[4][7];
    threadgroup float sg_l[4][7];
    threadgroup int   sg_t[4][7];

    device const uchar* w2 = gguf_base + p.w2_off;
    device const uchar* w2b = gguf_base + p.w2_bias_off;
    uint elem = lane * 8u;

    float4 la[7], lb[7];
    #pragma unroll
    for (uint s = 0; s < 7u; ++s) {
        if (init_mode == 0u && s >= ne && s < nd) {
            la[s] = *(device const float4*)(latents + uint64_t(s) * p.rank + elem);
            lb[s] = *(device const float4*)(latents + uint64_t(s) * p.rank + elem + 4u);
        } else {
            la[s] = float4(0.0f);
            lb[s] = float4(0.0f);
        }
    }
    // After the transposed butterfly, lane L holds slot ((L>>4)&1)*4 + ((L>>3)&1)*2 + ((L>>2)&1),
    // replicated over L & 3. Lane L keeps the value of row (r0 + (L & 3)) of each 4-row step, so 28
    // lanes run online softmax / argmax updates at once; the 4 partial states merge at the end.
    const uint my_s = ((lane >> 4) & 1u) * 4u + ((lane >> 3) & 1u) * 2u + ((lane >> 2) & 1u);
    const uint my_q = lane & 3u;
    const bool my_active = (my_s >= ne && my_s < nd);
    device const float* my_base = base_logits + uint64_t(min(my_s, 6u)) * p.unpadded_vocab;
    float lm = -INFINITY, ll = 0.0f;
    int lt = 0;

    // Each SG handles a contiguous run of rows (4 rows per step, loads issued before math).
    uint n_sg = p.num_chunks * 4u;
    uint rows_per_sg = (p.unpadded_vocab + n_sg - 1u) / n_sg;
    uint row_beg = (tgid * 4u + sgid) * rows_per_sg;
    uint row_end = min(p.unpadded_vocab, row_beg + rows_per_sg);
    const bool b4 = (lane & 16u) != 0u;
    const bool b3 = (lane & 8u) != 0u;
    const bool b2 = (lane & 4u) != 0u;
    for (uint r0 = row_beg; r0 < row_end; r0 += 4u) {
        uint4 wbq[4];
        if (init_mode == 0u) {
            #pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                uint row = min(r0 + q, row_end - 1u);
                wbq[q] = read_u32x4_unaligned(w2 + (uint64_t(row) * p.rank + elem) * 2ULL);
            }
        }
        float my_val = 0.0f;
        #pragma unroll
        for (uint q = 0; q < 4u; ++q) {
            float mine = 0.0f;
            if (init_mode == 0u) {
                float4 w0 = float4(as_type<bfloat4>(wbq[q].xy));
                float4 w1v = float4(as_type<bfloat4>(wbq[q].zw));
                float v[8];
                #pragma unroll
                for (uint s = 0; s < 7u; ++s) v[s] = dot(w0, la[s]) + dot(w1v, lb[s]);
                v[7] = 0.0f;
                float a4[4];
                #pragma unroll
                for (uint t = 0; t < 4u; ++t) {
                    float send = b4 ? v[t] : v[t + 4u];
                    float keep = b4 ? v[t + 4u] : v[t];
                    a4[t] = keep + simd_shuffle_xor(send, 16);
                }
                float a2[2];
                #pragma unroll
                for (uint t = 0; t < 2u; ++t) {
                    float send = b3 ? a4[t] : a4[t + 2u];
                    float keep = b3 ? a4[t + 2u] : a4[t];
                    a2[t] = keep + simd_shuffle_xor(send, 8);
                }
                float send1 = b2 ? a2[0] : a2[1];
                float keep1 = b2 ? a2[1] : a2[0];
                mine = keep1 + simd_shuffle_xor(send1, 4);
                mine += simd_shuffle_xor(mine, 2);
                mine += simd_shuffle_xor(mine, 1);
            }
            my_val = (my_q == q) ? mine : my_val;
        }
        uint row = r0 + my_q;
        if (my_active && row < row_end) {
            float bias = read_f32_unaligned(w2b + uint64_t(row) * 4ULL);
            float lv = softcap_f32(my_base[row] + my_val + bias, p.softcap);
            float m_new = max(lm, lv);
            float alpha = (ll > 0.0f) ? exp(lm - m_new) : 0.0f;
            ll = ll * alpha + exp(lv - m_new);
            if (lv > lm || (lv == lm && int(row) < lt)) lt = int(row);
            lm = m_new;
        }
    }
    // merge the 4 row-phase partial states of each slot (lanes L, L^1, L^2, L^3)
    #pragma unroll
    for (ushort off = 1; off <= 2; off <<= 1) {
        float om = simd_shuffle_xor(lm, off);
        float ol = simd_shuffle_xor(ll, off);
        int   ot = simd_shuffle_xor(lt, off);
        float mg = max(lm, om);
        float nl = ((ll > 0.0f) ? ll * exp(lm - mg) : 0.0f) + ((ol > 0.0f) ? ol * exp(om - mg) : 0.0f);
        int nt = (om > lm || (om == lm && ot < lt)) ? ot : lt;
        lm = mg;
        ll = nl;
        lt = nt;
    }
    if (my_active && my_q == 0u) {
        sg_m[sgid][my_s] = lm;
        sg_l[sgid][my_s] = ll;
        sg_t[sgid][my_s] = lt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= ne && tid < nd) {
        uint s = tid;
        float mg = -INFINITY;
        int best = 0;
        for (uint g = 0; g < 4u; ++g) {
            if (sg_m[g][s] > mg || (sg_m[g][s] == mg && sg_t[g][s] < best)) { mg = sg_m[g][s]; best = sg_t[g][s]; }
        }
        float lg = 0.0f;
        for (uint g = 0; g < 4u; ++g) {
            if (sg_l[g][s] > 0.0f) lg += sg_l[g][s] * exp(sg_m[g][s] - mg);
        }
        uint64_t o = uint64_t(s) * p.num_chunks + tgid;
        chunk_max[o] = mg;
        chunk_l[o] = lg;
        chunk_tok[o] = best;
    }
}

// Reduce chunks per slot, then commit the exact prefix and refresh guesses.
// TG = 7 simdgroups (224 threads); SG s reduces slot s.
kernel void dspark_mk_commit_f32(
    device const float*             chunk_max    [[buffer(0)]],
    device const float*             chunk_l      [[buffer(1)]],
    device const int*               chunk_tok    [[buffer(2)]],
    device uint*                    ctrl         [[buffer(3)]],
    device int*                     guess        [[buffer(4)]],
    device int*                     draft_tokens [[buffer(5)]], // [8] (slot 0 = anchor)
    device float*                   draft_probs  [[buffer(6)]], // [7]
    device uint*                    rounds       [[buffer(7)]], // diagnostics: rounds used
    constant InkDsparkMarkovParams& p            [[buffer(8)]],
    constant uint&                  init_mode    [[buffer(9)]],
    uint  sgid                                   [[simdgroup_index_in_threadgroup]],
    uint  lane                                   [[thread_index_in_simdgroup]]
) {
    uint ne = (init_mode != 0u) ? 0u : ctrl[0];
    uint nd = ctrl[1];
    if (ne >= nd) return;
    threadgroup int   tok_tg[7];
    threadgroup float prob_tg[7];
    uint s = sgid;
    if (s >= ne && s < nd) {
        float mg = -INFINITY;
        int best = 0;
        for (uint c = lane; c < p.num_chunks; c += 32u) {
            uint64_t o = uint64_t(s) * p.num_chunks + c;
            float mv = chunk_max[o];
            int tv = chunk_tok[o];
            if (mv > mg || (mv == mg && tv < best)) { mg = mv; best = tv; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float om = simd_shuffle_down(mg, off);
            int ot = simd_shuffle_down(best, off);
            if (om > mg || (om == mg && ot < best)) { mg = om; best = ot; }
        }
        mg = simd_broadcast_first(mg);
        best = simd_broadcast_first(best);
        float lg = 0.0f;
        for (uint c = lane; c < p.num_chunks; c += 32u) {
            uint64_t o = uint64_t(s) * p.num_chunks + c;
            float ls = chunk_l[o];
            if (ls > 0.0f) lg += ls * exp(chunk_max[o] - mg);
        }
        lg = simd_sum(lg);
        if (lane == 0u) {
            tok_tg[s] = best;
            prob_tg[s] = 1.0f / (lg + 1e-20f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid != 0u || lane != 0u) return;

    if (init_mode != 0u) {
        for (uint t = 0; t + 1u < nd; ++t) guess[t + 1u] = tok_tg[t];
        rounds[0] = 0u;
        return;
    }
    rounds[0] += 1u;
    uint t = ne;
    while (true) {
        draft_tokens[t + 1u] = tok_tg[t];
        draft_probs[t] = prob_tg[t];
        if (t + 1u >= nd) { ctrl[0] = nd; break; }
        if (guess[t + 1u] == tok_tg[t]) { ++t; continue; }
        ctrl[0] = t + 1u;
        for (uint u = t; u + 1u < nd; ++u) guess[u + 1u] = tok_tg[u];
        break;
    }
}

// =============================================================================
// 8. MLX-8 affine x [<= 8 tokens] GEMM via register-built simdgroup_matrix fragments.
//    Within each 64-element group, logical column c of k-step s maps to physical
//    k = 16*(c/2) + 2*s + (c%2), so each lane's 16 weight bytes per group are contiguous.
//    TG = 4 SGs (split-K over groups), 8 output rows per TG. Requires K % 64 == 0.
// =============================================================================
kernel void gemm_mlx8_x8_mma_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]], // [M, K]
    device float*       y            [[buffer(4)]], // [M, N]
    constant InkGemmParams& p        [[buffer(5)]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    uint n0 = tgid * 8u;
    if (n0 >= p.N) return;

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    uint n_groups = p.K >> 6;
    uint64_t sb_row = uint64_t(n_groups) * 2ULL;
    uint row = min(n0 + fm, p.N - 1u);
    device const uchar* w_row = w_base + p.w_offset + uint64_t(row) * uint64_t(p.K);
    device const uchar* s_row = s_base + p.s_offset + uint64_t(row) * sb_row;
    device const uchar* b_row = b_base + p.b_offset + uint64_t(row) * sb_row;

    bool t0_ok = (fn < p.M);
    bool t1_ok = (fn + 1u < p.M);
    device const float* x0p = x + uint64_t(t0_ok ? fn : 0u) * p.K;
    device const float* x1p = x + uint64_t(t1_ok ? fn + 1u : 0u) * p.K;
    // B rows: logical k = fm -> physical offset within group: 16*(fm/2) + (fm%2) (+ 2*s per step)
    const uint xk = 16u * (fm >> 1) + (fm & 1u);
    const uint wk = 16u * (fn >> 1);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sgid; g < n_groups; g += 4u) {
        uint k0 = g << 6;
        uint4 wq = read_u32x4_unaligned(w_row + k0 + wk);
        float sc = float(read_bf16_unaligned(s_row + g * 2ULL));
        float bi = float(read_bf16_unaligned(b_row + g * 2ULL));
        float4 q0 = unpack_mlx8_u32(wq.x) * sc + bi;
        float4 q1 = unpack_mlx8_u32(wq.y) * sc + bi;
        float4 q2 = unpack_mlx8_u32(wq.z) * sc + bi;
        float4 q3 = unpack_mlx8_u32(wq.w) * sc + bi;
        float wv[16] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w,
                        q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
        #pragma unroll
        for (uint s = 0; s < 8u; ++s) {
            simdgroup_float8x8 a;
            a.thread_elements()[0] = wv[2u * s];
            a.thread_elements()[1] = wv[2u * s + 1u];
            uint kk = k0 + xk + 2u * s;
            simdgroup_float8x8 bm;
            bm.thread_elements()[0] = t0_ok ? x0p[kk] : 0.0f;
            bm.thread_elements()[1] = t1_ok ? x1p[kk] : 0.0f;
            simdgroup_multiply_accumulate(acc, a, bm, acc);
        }
    }

    threadgroup float red[4][8][8];
    red[sgid][fm][fn] = acc.thread_elements()[0];
    red[sgid][fm][fn + 1u] = acc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            uint t = fn + j;
            uint n = n0 + fm;
            float v = (red[0][fm][t] + red[1][fm][t]) + (red[2][fm][t] + red[3][fm][t]);
            if (t < p.M && n < p.N) {
                uint64_t idx = uint64_t(t) * p.N + n;
                y[idx] = p.add_residual ? (y[idx] + v) : v;
            }
        }
    }
}


// =============================================================================
// 9. NeoX RoPE with a precomputed per-pair frequency table (identical results to rope_neox_f32;
//    the Q16.48 frequency series runs once at init instead of in every thread).
// =============================================================================
kernel void rope_freq_table_q48(
    device uint64_t*    table [[buffer(0)]], // [head_dim / 2]
    constant uint&      head_dim [[buffer(1)]],
    constant float&     theta [[buffer(2)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= head_dim / 2u) return;
    table[d] = rope_inv_freq_cycles_q48(d, head_dim, theta);
}

kernel void rope_neox_tab_f32(
    device float*           vec   [[buffer(0)]],
    constant InkRopeParams& p     [[buffer(1)]],
    device const uint64_t*  table [[buffer(2)]],
    uint3 gid                     [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint d = gid.x, h = gid.y, m = gid.z;
    if (d >= half_d || h >= p.n_heads || m >= p.M) return;
    float c, s;
    rope_sincos_from_cycles(p.pos_offset + m, table[d], c, s);
    uint64_t base = (uint64_t(m) * p.n_heads + h) * p.head_dim;
    float x0 = vec[base + d];
    float x1 = vec[base + half_d + d];
    vec[base + d]          = x0 * c - x1 * s;
    vec[base + half_d + d] = x1 * c + x0 * s;
}
