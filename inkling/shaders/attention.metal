#include "common.metal"

struct InkKvPageEntry {
    uint64_t k_addr;
    uint64_t v_addr;
};

// =============================================================================
// 1. Attention Prep:
//    - Q: multiply by q_scale, per-head L2 clip, global log_scaling
//    - R: multiply by rel_scale, per-head L2 clip, global log_scaling
//    - K: per-head L2 clip, store to KV cache (BF16 or FP8, SWA ring or Global paged)
//    - V: per-head RMSNorm_no_gamma, store to KV cache
// =============================================================================

kernel void attn_prep_q_r_f32(
    device float*       Q            [[buffer(0)]], // [M, num_q_heads, head_dim]
    device float*       R            [[buffer(1)]], // [M, num_q_heads, d_rel]
    device const uchar* q_scale_base [[buffer(2)]], // BF16 [num_q_heads, head_dim]
    device const uchar* r_scale_base [[buffer(3)]], // BF16 [num_q_heads, d_rel]
    constant InkKvPrepParams& p      [[buffer(4)]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    // 4 SGs per TG, 1 SG per (m, q_head)
    uint idx = tgid * 4u + sgid;
    uint total = p.M * p.num_q_heads;
    if (idx >= total) return;

    uint m = idx / p.num_q_heads;
    uint h = idx % p.num_q_heads;
    uint pos = p.pos_offset + m;

    float tau = 1.0f;
    if (p.is_global != 0u) {
        float ratio = max(1.0f, float(pos + 1u) / p.log_n_floor);
        tau = 1.0f + p.log_alpha * log(ratio);
    }

    // Q: scale + per-head L2 clip + tau
    device float* qh = Q + (uint64_t(m) * p.num_q_heads + h) * p.head_dim;
    device const uchar* qsp = q_scale_base + p.q_scale_off + uint64_t(h) * p.head_dim * 2ULL;

    float q_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = qh[d] * float(read_bf16_unaligned(qsp + uint64_t(d) * 2ULL));
        qh[d] = v;
        q_sq += v * v;
    }
    float q_norm = sqrt(simd_sum(q_sq));
    float q_mult = min(1.0f, p.q_l2_clip / (q_norm + p.eps)) * tau;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        qh[d] *= q_mult;
    }

    // R: scale + per-head L2 clip + tau (d_rel = 16 -> lanes 0..15)
    device float* rh = R + (uint64_t(m) * p.num_q_heads + h) * p.d_rel;
    device const uchar* rsp = r_scale_base + p.rel_scale_off + uint64_t(h) * p.d_rel * 2ULL;

    float r_val = 0.0f;
    if (lane < p.d_rel) {
        r_val = rh[lane] * float(read_bf16_unaligned(rsp + uint64_t(lane) * 2ULL));
    }
    float r_norm = sqrt(simd_sum(r_val * r_val));
    float r_mult = min(1.0f, p.rel_l2_clip / (r_norm + p.eps)) * tau;
    if (lane < p.d_rel) {
        rh[lane] = r_val * r_mult;
    }
}

kernel void attn_prep_store_kv_f32(
    device const float*          K          [[buffer(0)]], // [M, num_kv_heads, head_dim]
    device const float*          V          [[buffer(1)]], // [M, num_kv_heads, head_dim]
    device void*                 swa_k      [[buffer(2)]],
    device void*                 swa_v      [[buffer(3)]],
    device const InkKvPageEntry* page_table [[buffer(4)]],
    constant InkKvPrepParams&    p          [[buffer(5)]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]],
    uint  tgid                              [[threadgroup_position_in_grid]]
) {
    // 4 SGs per TG, 1 SG per (m, kv_head)
    uint idx = tgid * 4u + sgid;
    uint total = p.M * p.num_kv_heads;
    if (idx >= total) return;

    uint m = idx / p.num_kv_heads;
    uint h = idx % p.num_kv_heads;
    uint pos = p.pos_offset + m;

    uint64_t src_off = (uint64_t(m) * p.num_kv_heads + h) * p.head_dim;
    device const float* kh = K + src_off;
    device const float* vh = V + src_off;

    // K: per-head L2 clip; V: per-head RMSNorm_no_gamma
    float k_sq = 0.0f;
    float v_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float kv = kh[d];
        float vv = vh[d];
        k_sq += kv * kv;
        v_sq += vv * vv;
    }
    float k_mult = min(1.0f, p.q_l2_clip / (sqrt(simd_sum(k_sq)) + p.eps));
    float v_inv_rms = rsqrt(simd_sum(v_sq) / float(p.head_dim) + p.eps);

    uint64_t dst_tok_off;
    device void* dst_k_base;
    device void* dst_v_base;
    if (p.is_global != 0u) {
        uint page_idx = pos / p.kv_ring_cap;
        uint slot = pos - page_idx * p.kv_ring_cap;
        dst_k_base = (device void*)(page_table[page_idx].k_addr);
        dst_v_base = (device void*)(page_table[page_idx].v_addr);
        dst_tok_off = (uint64_t(slot) * p.num_kv_heads + h) * p.head_dim;
    } else {
        uint slot = pos & (p.kv_ring_cap - 1u);
        dst_k_base = swa_k;
        dst_v_base = swa_v;
        dst_tok_off = (uint64_t(slot) * p.num_kv_heads + h) * p.head_dim;
    }

    if (p.kv_is_fp8 != 0u) {
        device uchar* dk = (device uchar*)dst_k_base + dst_tok_off;
        device uchar* dv = (device uchar*)dst_v_base + dst_tok_off;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dk[d] = f32_to_e4m3fn(kh[d] * k_mult);
            dv[d] = f32_to_e4m3fn(vh[d] * v_inv_rms);
        }
    } else {
        device bfloat* dk = (device bfloat*)dst_k_base + dst_tok_off;
        device bfloat* dv = (device bfloat*)dst_v_base + dst_tok_off;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dk[d] = bfloat(kh[d] * k_mult);
            dv[d] = bfloat(vh[d] * v_inv_rms);
        }
    }
}

// Fused sliding K/V static sconv + ring push + K L2-clip / V RMSNorm + SWA KV store (M <= 12, hd <= 128)
kernel void attn_sconv_prep_store_kv_f32(
    device const float*       k_raw      [[buffer(0)]],
    device const float*       v_raw      [[buffer(1)]],
    device const uchar*       k_sw_base  [[buffer(2)]],
    device const uchar*       v_sw_base  [[buffer(3)]],
    device float*             k_ring     [[buffer(4)]],
    device float*             v_ring     [[buffer(5)]],
    device void*              swa_k      [[buffer(6)]],
    device void*              swa_v      [[buffer(7)]],
    constant InkKvPrepParams& p          [[buffer(8)]],
    constant InkSconvParams&  ksp        [[buffer(9)]],
    constant uint64_t&        v_sw_off   [[buffer(10)]],
    uint  lane                           [[thread_index_in_simdgroup]],
    uint  sgid                           [[simdgroup_index_in_threadgroup]],
    uint  tgid                           [[threadgroup_position_in_grid]]
) {
    uint idx = tgid * 4u + sgid;
    uint total = p.M * p.num_kv_heads;
    if (idx >= total) return;

    uint m = idx / p.num_kv_heads;
    uint h = idx % p.num_kv_heads;
    uint pos = p.pos_offset + m;
    uint kv_dim = p.num_kv_heads * p.head_dim;
    uint ring_mask = ksp.ring_cap - 1u;
    uint dst_ring_slot = (ksp.ring_pos + m) & ring_mask;

    float k_reg[4];
    float v_reg[4];
    float k_sq = 0.0f;
    float v_sq = 0.0f;

    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        uint d = lane + i * 32u;
        float kv = 0.0f;
        float vv = 0.0f;
        if (d < p.head_dim) {
            uint c = h * p.head_dim + d;
            uint64_t c_idx = uint64_t(m) * kv_dim + c;

            float ku3 = k_raw[c_idx];
            float ku2 = (m >= 1u) ? k_raw[uint64_t(m - 1u) * kv_dim + c]
                                  : k_ring[uint64_t((ksp.ring_pos + m - 1u) & ring_mask) * kv_dim + c];
            float ku1 = (m >= 2u) ? k_raw[uint64_t(m - 2u) * kv_dim + c]
                                  : k_ring[uint64_t((ksp.ring_pos + m - 2u) & ring_mask) * kv_dim + c];
            float ku0 = (m >= 3u) ? k_raw[uint64_t(m - 3u) * kv_dim + c]
                                  : k_ring[uint64_t((ksp.ring_pos + m - 3u) & ring_mask) * kv_dim + c];
            k_ring[uint64_t(dst_ring_slot) * kv_dim + c] = ku3;
            float4 kw = float4(as_type<bfloat4>(read_u32x2_unaligned(k_sw_base + ksp.w_offset + uint64_t(c) * 8ULL)));
            kv = (kw.x * ku0 + kw.y * ku1 + kw.z * ku2 + kw.w * ku3 + ku3) * 0.44721359549995793f;

            float vu3 = v_raw[c_idx];
            float vu2 = (m >= 1u) ? v_raw[uint64_t(m - 1u) * kv_dim + c]
                                  : v_ring[uint64_t((ksp.ring_pos + m - 1u) & ring_mask) * kv_dim + c];
            float vu1 = (m >= 2u) ? v_raw[uint64_t(m - 2u) * kv_dim + c]
                                  : v_ring[uint64_t((ksp.ring_pos + m - 2u) & ring_mask) * kv_dim + c];
            float vu0 = (m >= 3u) ? v_raw[uint64_t(m - 3u) * kv_dim + c]
                                  : v_ring[uint64_t((ksp.ring_pos + m - 3u) & ring_mask) * kv_dim + c];
            v_ring[uint64_t(dst_ring_slot) * kv_dim + c] = vu3;
            float4 vw = float4(as_type<bfloat4>(read_u32x2_unaligned(v_sw_base + v_sw_off + uint64_t(c) * 8ULL)));
            vv = (vw.x * vu0 + vw.y * vu1 + vw.z * vu2 + vw.w * vu3 + vu3) * 0.44721359549995793f;

            k_sq += kv * kv;
            v_sq += vv * vv;
        }
        k_reg[i] = kv;
        v_reg[i] = vv;
    }

    float k_mult = min(1.0f, p.q_l2_clip / (sqrt(simd_sum(k_sq)) + p.eps));
    float v_inv_rms = rsqrt(simd_sum(v_sq) / float(p.head_dim) + p.eps);

    uint slot = pos & (p.kv_ring_cap - 1u);
    uint64_t dst_tok_off = (uint64_t(slot) * p.num_kv_heads + h) * p.head_dim;

    if (p.kv_is_fp8 != 0u) {
        device uchar* dk = (device uchar*)swa_k + dst_tok_off;
        device uchar* dv = (device uchar*)swa_v + dst_tok_off;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                dk[d] = f32_to_e4m3fn(k_reg[i] * k_mult);
                dv[d] = f32_to_e4m3fn(v_reg[i] * v_inv_rms);
            }
        }
    } else {
        device bfloat* dk = (device bfloat*)swa_k + dst_tok_off;
        device bfloat* dv = (device bfloat*)swa_v + dst_tok_off;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                dk[d] = bfloat(k_reg[i] * k_mult);
                dv[d] = bfloat(v_reg[i] * v_inv_rms);
            }
        }
    }
}

// =============================================================================
// 2. GQA-Grouped Split-KV FlashDecoding (M = 1, 3 Q heads share 1 KV load!)
//    Supports both SWA-1024 ring and Global 1M paged cache (BF16 or FP8).
// =============================================================================

static inline float4 load_kv_vec4(
    device const void* base,
    uint64_t elem_off,
    uint kv_is_fp8
) {
    if (kv_is_fp8 != 0u) {
        uchar4 c = *(device const uchar4*)((device const uchar*)base + elem_off);
        return float4(e4m3fn_to_f32(c.x), e4m3fn_to_f32(c.y), e4m3fn_to_f32(c.z), e4m3fn_to_f32(c.w));
    } else {
        bfloat4 b = *(device const bfloat4*)((device const bfloat*)base + elem_off);
        return float4(b);
    }
}

kernel void attn_decode_gqa_split_f32(
    device const float*          Q           [[buffer(0)]], // [24, 128]
    device const float*          R           [[buffer(1)]], // [24, 16]
    device const uchar*          rel_proj_b  [[buffer(2)]], // BF16 [16, 1024]
    device const void*           swa_k       [[buffer(3)]],
    device const void*           swa_v       [[buffer(4)]],
    device const InkKvPageEntry* page_table  [[buffer(5)]],
    device float*                split_m     [[buffer(6)]], // [24, num_splits]
    device float*                split_l     [[buffer(7)]], // [24, num_splits]
    device float*                split_o     [[buffer(8)]], // [24, num_splits, 128]
    constant InkAttnParams&      p           [[buffer(9)]],
    constant uint64_t&           rel_off     [[buffer(10)]],
    constant uint&               num_splits  [[buffer(11)]],
    uint  tid                                [[thread_index_in_threadgroup]],
    uint  sgid                               [[simdgroup_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]],
    uint3 tgid                               [[threadgroup_position_in_grid]]
) {
    // tgid.x = split_idx (0..num_splits-1), tgid.y = kv_head (0..7), tgid.z = token m (0..M-1)
    uint split_idx = tgid.x;
    uint kv_h = tgid.y;
    uint m = tgid.z;
    if (split_idx >= num_splits || kv_h >= p.num_kv_heads || m >= p.M) return;

    uint pos_q = p.seq_len_before + m;
    uint k_start = 0u;
    if (p.window_size > 0u && pos_q + 1u > p.window_size) {
        k_start = (pos_q + 1u) - p.window_size;
    }
    uint k_end = pos_q + 1u;
    uint valid_len = k_end - k_start;

    uint chunk = (valid_len + num_splits - 1u) / num_splits;
    uint s_beg = k_start + split_idx * chunk;
    uint s_end = min(k_end, s_beg + chunk);

    uint gqa = p.num_q_heads / p.num_kv_heads; // 3
    uint qh_base = kv_h * gqa;
    uint64_t m_qh_base = uint64_t(m) * p.num_q_heads;

    if (s_beg >= s_end) {
        if (tid < gqa) {
            uint qh = m_qh_base + qh_base + tid;
            split_m[uint64_t(qh) * num_splits + split_idx] = -INFINITY;
            split_l[uint64_t(qh) * num_splits + split_idx] = 0.0f;
        }
        return;
    }

    // 4 simdgroups/TG, 32 lanes/SG, 4 dims/lane = 128 head_dim!
    uint d4 = lane * 4u;
    float4 q_reg[3];
    float4 o_reg[3];
    float  m_reg[3];
    float  l_reg[3];
    for (uint g = 0; g < gqa; ++g) {
        q_reg[g] = *(device const float4*)(Q + uint64_t(m_qh_base + qh_base + g) * p.head_dim + d4);
        o_reg[g] = float4(0.0f);
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
    }

    // Load R[m, qh_base + g][0..15] for relative bias (lane < 16 holds R, broadcasted via simd_sum)
    float r_reg[3];
    for (uint g = 0; g < gqa; ++g) {
        r_reg[g] = (lane < p.d_rel) ? R[uint64_t(m_qh_base + qh_base + g) * p.d_rel + lane] : 0.0f;
    }
    device const uchar* rel_p = rel_proj_b + rel_off;

    for (uint t = s_beg + sgid; t < s_end; t += 4u) {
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
            uint slot = t & (p.kv_page_tokens - 1u); // SWA uses kv_page_tokens field as ring_cap
            k_base = swa_k;
            v_base = swa_v;
            elem_off = (uint64_t(slot) * p.num_kv_heads + kv_h) * p.head_dim + d4;
        }

        float4 k_vec = load_kv_vec4(k_base, elem_off, p.kv_is_fp8);
        float4 v_vec = load_kv_vec4(v_base, elem_off, p.kv_is_fp8);

        uint dist = pos_q - t;
        float rel_w = 0.0f;
        if (dist < p.rel_extent && lane < p.d_rel) {
            // rel_proj is BF16 [16, 1024]: row=lane, col=dist
            rel_w = float(read_bf16_unaligned(rel_p + (uint64_t(lane) * p.rel_extent + dist) * 2ULL));
        }

        for (uint g = 0; g < gqa; ++g) {
            float qk = simd_sum(dot(q_reg[g], k_vec)) * p.scale;
            float rb = (dist < p.rel_extent) ? simd_sum(r_reg[g] * rel_w) : 0.0f;
            float sc = qk + rb;
            float m_new = max(m_reg[g], sc);
            float alpha = exp(m_reg[g] - m_new);
            float pw = exp(sc - m_new);
            m_reg[g] = m_new;
            l_reg[g] = l_reg[g] * alpha + pw;
            o_reg[g] = o_reg[g] * alpha + pw * v_vec;
        }
    }

    // Reduce the 4 simdgroups in threadgroup memory
    threadgroup float  tg_m[3][4];
    threadgroup float  tg_l[3][4];
    threadgroup float4 tg_o[3][4][32];

    for (uint g = 0; g < gqa; ++g) {
        if (lane == 0) {
            tg_m[g][sgid] = m_reg[g];
            tg_l[g][sgid] = l_reg[g];
        }
        tg_o[g][sgid][lane] = o_reg[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // First 3 simdgroups reduce g=0..2 in parallel
    if (sgid < gqa) {
        uint g = sgid;
        uint64_t mqh = m_qh_base + qh_base + g;
        float mg = -INFINITY;
        for (uint s = 0; s < 4u; ++s) {
            mg = max(mg, tg_m[g][s]);
        }
        float lg = 0.0f;
        float4 og = float4(0.0f);
        for (uint s = 0; s < 4u; ++s) {
            float ls = tg_l[g][s];
            if (ls > 0.0f) {
                float w = exp(tg_m[g][s] - mg);
                lg += ls * w;
                og += tg_o[g][s][lane] * w;
            }
        }
        if (lane == 0) {
            split_m[mqh * num_splits + split_idx] = mg;
            split_l[mqh * num_splits + split_idx] = lg;
        }
        *(device float4*)(split_o + (mqh * num_splits + split_idx) * p.head_dim + d4) = og;
    }
}

kernel void attn_decode_gqa_reduce_f32(
    device const float*     split_m    [[buffer(0)]], // [M, 24, num_splits]
    device const float*     split_l    [[buffer(1)]], // [M, 24, num_splits]
    device const float*     split_o    [[buffer(2)]], // [M, 24, num_splits, 128]
    device const float*     sink       [[buffer(3)]], // [M, 24]
    device const float*     gate       [[buffer(4)]], // [M, 24, 128]
    device float*           out        [[buffer(5)]], // [M, 24, 128]
    constant InkAttnParams& p          [[buffer(6)]],
    constant uint&          num_splits [[buffer(7)]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    // 1 simdgroup (32 threads) per (m, qh), 4 dims/lane = 128 dims
    uint qh = tgid.x;
    uint m = tgid.y;
    if (qh >= p.num_q_heads || m >= p.M) return;

    uint64_t mqh = uint64_t(m) * p.num_q_heads + qh;
    uint d4 = lane * 4u;
    float s_logit = sink[mqh];

    float mg = s_logit;
    for (uint s = 0; s < num_splits; ++s) {
        mg = max(mg, split_m[mqh * num_splits + s]);
    }

    float lg = exp(s_logit - mg); // virtual sink contributes exp(s_logit - mg) to denom, 0 to O!
    float4 og = float4(0.0f);
    for (uint s = 0; s < num_splits; ++s) {
        float ls = split_l[mqh * num_splits + s];
        if (ls > 0.0f) {
            float w = exp(split_m[mqh * num_splits + s] - mg);
            lg += ls * w;
            og += *(device const float4*)(split_o + (mqh * num_splits + s) * p.head_dim + d4) * w;
        }
    }

    float inv_l = 1.0f / (lg + 1e-20f);
    float4 g_vec = *(device const float4*)(gate + mqh * p.head_dim + d4);
    float4 sig_g = float4(sigmoid_f32(g_vec.x), sigmoid_f32(g_vec.y), sigmoid_f32(g_vec.z), sigmoid_f32(g_vec.w));
    *(device float4*)(out + mqh * p.head_dim + d4) = (og * inv_l) * sig_g;
}

// =============================================================================
// 3. Multi-Token Attention for Verify (M=2..8) & Prefill (M>8)
//    GQA-grouped with optional split-KV? Here each TG processes (m, q_h) for small
//    M or GQA (m, kv_h) for 3x KV reuse!
//    4 SGs/TG: SG 0..2 process the 3 Q heads of kv_h, sharing K/V loads via TG mem!
// =============================================================================

kernel void attn_prefill_gqa_f32(
    device const float*          Q          [[buffer(0)]], // [M, 24, 128]
    device const float*          R          [[buffer(1)]], // [M, 24, 16]
    device const uchar*          rel_proj_b [[buffer(2)]], // BF16 [16, 1024]
    device const float*          sink       [[buffer(3)]], // [M, 24]
    device const float*          gate       [[buffer(4)]], // [M, 24, 128]
    device const void*           swa_k      [[buffer(5)]],
    device const void*           swa_v      [[buffer(6)]],
    device const InkKvPageEntry* page_table [[buffer(7)]],
    device float*                out        [[buffer(8)]], // [M, 24, 128]
    constant InkAttnParams&      p          [[buffer(9)]],
    constant uint64_t&           rel_off    [[buffer(10)]],
    uint  tid                               [[thread_index_in_threadgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint2 tgid                              [[threadgroup_position_in_grid]]
) {
    // tgid.x = m (0..M-1), tgid.y = kv_head (0..7), 128 threads (4 SGs)
    uint m = tgid.x;
    uint kv_h = tgid.y;
    if (m >= p.M || kv_h >= p.num_kv_heads) return;

    uint pos_q = p.seq_len_before + m;
    uint k_start = 0u;
    if (p.window_size > 0u && pos_q + 1u > p.window_size) {
        k_start = (pos_q + 1u) - p.window_size;
    }
    uint k_end = pos_q + 1u;

    uint gqa = p.num_q_heads / p.num_kv_heads; // 3
    uint qh_base = kv_h * gqa;
    uint d4 = lane * 4u;

    // SG 0..2 hold their Q head; SG 3 helps load KV into TG shared memory
    threadgroup float4 tg_k[4][32]; // 4 tokens x 128 floats
    threadgroup float4 tg_v[4][32];

    float4 q_reg = float4(0.0f);
    float4 o_reg = float4(0.0f);
    float  r_reg = 0.0f;
    float  m_reg = -INFINITY;
    float  l_reg = 0.0f;

    if (sgid < gqa) {
        uint qh = qh_base + sgid;
        q_reg = *(device const float4*)(Q + (uint64_t(m) * p.num_q_heads + qh) * p.head_dim + d4);
        if (lane < p.d_rel) {
            r_reg = R[(uint64_t(m) * p.num_q_heads + qh) * p.d_rel + lane];
        }
        m_reg = sink[uint64_t(m) * p.num_q_heads + qh];
        l_reg = 1.0f; // exp(m_reg - m_reg) for virtual sink
    }

    device const uchar* rel_p = rel_proj_b + rel_off;

    for (uint t0 = k_start; t0 < k_end; t0 += 4u) {
        uint t = t0 + sgid;
        if (t < k_end) {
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
            tg_k[sgid][lane] = load_kv_vec4(k_base, elem_off, p.kv_is_fp8);
            tg_v[sgid][lane] = load_kv_vec4(v_base, elem_off, p.kv_is_fp8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid < gqa) {
            uint cnt = min(4u, k_end - t0);
            for (uint s = 0; s < cnt; ++s) {
                uint tk = t0 + s;
                float4 kv = tg_k[s][lane];
                float4 vv = tg_v[s][lane];

                float qk = simd_sum(dot(q_reg, kv)) * p.scale;
                uint dist = pos_q - tk;
                float rb = 0.0f;
                if (dist < p.rel_extent) {
                    float rw = (lane < p.d_rel)
                        ? float(read_bf16_unaligned(rel_p + (uint64_t(lane) * p.rel_extent + dist) * 2ULL))
                        : 0.0f;
                    rb = simd_sum(r_reg * rw);
                }
                float sc = qk + rb;
                float m_new = max(m_reg, sc);
                float alpha = exp(m_reg - m_new);
                float pw = exp(sc - m_new);
                m_reg = m_new;
                l_reg = l_reg * alpha + pw;
                o_reg = o_reg * alpha + pw * vv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgid < gqa) {
        uint qh = qh_base + sgid;
        float inv_l = 1.0f / (l_reg + 1e-20f);
        uint64_t out_off = (uint64_t(m) * p.num_q_heads + qh) * p.head_dim + d4;
        float4 g_vec = *(device const float4*)(gate + out_off);
        float4 sig_g = float4(sigmoid_f32(g_vec.x), sigmoid_f32(g_vec.y), sigmoid_f32(g_vec.z), sigmoid_f32(g_vec.w));
        *(device float4*)(out + out_off) = (o_reg * inv_l) * sig_g;
    }
}

// =============================================================================
// 4. Q-Tiled FlashAttention Prefill (BQ=16, BK=16, 8 SGs = 256 threads)
//    Reduces DRAM KV reads 16x (48x Q-head reuse per KV load) across 1M context!
// =============================================================================

kernel void attn_prefill_gqa_qtiled_f32(
    device const float*          Q          [[buffer(0)]], // [M, num_q_heads, head_dim]
    device const float*          R          [[buffer(1)]], // [M, num_q_heads, d_rel]
    device const uchar*          rel_proj_b [[buffer(2)]], // BF16 [d_rel, rel_extent]
    device const float*          sink       [[buffer(3)]], // [M, num_q_heads]
    device const float*          gate       [[buffer(4)]], // [M, num_q_heads, head_dim]
    device const void*           swa_k      [[buffer(5)]],
    device const void*           swa_v      [[buffer(6)]],
    device const InkKvPageEntry* page_table [[buffer(7)]],
    device float*                out        [[buffer(8)]], // [M, num_q_heads, head_dim]
    constant InkAttnParams&      p          [[buffer(9)]],
    constant uint64_t&           rel_off    [[buffer(10)]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint2 tgid                              [[threadgroup_position_in_grid]]
) {
    // tgid.x = q_tile (BQ=16), tgid.y = kv_head (0..num_kv_heads-1), 256 threads (8 SGs)
    uint q_base = tgid.x * 16u;
    uint kv_h = tgid.y;
    if (q_base >= p.M || kv_h >= p.num_kv_heads) return;

    uint gqa = p.num_q_heads / p.num_kv_heads; // 3
    uint qh_base = kv_h * gqa;
    uint d4 = lane * 4u;

    threadgroup float4 tg_k[16][32]; // 8 KB
    threadgroup float4 tg_v[16][32]; // 8 KB

    float4 q_reg[2][3];
    float4 o_reg[2][3];
    float  r_reg[2][3];
    float  m_reg[2][3];
    float  l_reg[2][3];
    bool   valid_q[2];
    uint   m_q[2];
    uint   pos_q[2];
    uint   k_start_q[2];
    uint   k_end_q[2];

    for (uint q = 0u; q < 2u; ++q) {
        m_q[q] = q_base + sgid * 2u + q;
        valid_q[q] = (m_q[q] < p.M);
        pos_q[q] = p.seq_len_before + m_q[q];
        k_start_q[q] = (p.window_size > 0u && pos_q[q] + 1u > p.window_size)
            ? (pos_q[q] + 1u - p.window_size)
            : 0u;
        k_end_q[q] = pos_q[q] + 1u;

        for (uint g = 0u; g < 3u; ++g) {
            if (valid_q[q] && g < gqa) {
                uint qh = qh_base + g;
                uint64_t mqh = uint64_t(m_q[q]) * p.num_q_heads + qh;
                q_reg[q][g] = *(device const float4*)(Q + mqh * p.head_dim + d4);
                r_reg[q][g] = (lane < p.d_rel) ? R[mqh * p.d_rel + lane] : 0.0f;
                m_reg[q][g] = sink[mqh];
                l_reg[q][g] = 1.0f;
            } else {
                q_reg[q][g] = float4(0.0f);
                r_reg[q][g] = 0.0f;
                m_reg[q][g] = -INFINITY;
                l_reg[q][g] = 0.0f;
            }
            o_reg[q][g] = float4(0.0f);
        }
    }

    uint min_pos_q = p.seq_len_before + q_base;
    uint max_pos_q = p.seq_len_before + min(p.M, q_base + 16u) - 1u;
    uint k_start_tile = (p.window_size > 0u && min_pos_q + 1u > p.window_size)
        ? (min_pos_q + 1u - p.window_size)
        : 0u;
    uint k_end_tile = max_pos_q + 1u;

    device const uchar* rel_p = rel_proj_b + rel_off;

    for (uint t0 = k_start_tile; t0 < k_end_tile; t0 += 16u) {
        uint cnt = min(16u, k_end_tile - t0);
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint s = sgid * 2u + sub;
            if (s < cnt) {
                uint t = t0 + s;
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
                tg_k[s][lane] = load_kv_vec4(k_base, elem_off, p.kv_is_fp8);
                tg_v[s][lane] = load_kv_vec4(v_base, elem_off, p.kv_is_fp8);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 2u; ++q) {
            if (!valid_q[q]) continue;
            bool full_unmasked = (t0 >= k_start_q[q] && (t0 + cnt) <= k_end_q[q]);
            bool skip_rel = (pos_q[q] >= (t0 + cnt - 1u) + p.rel_extent);

            if (full_unmasked) {
                for (uint s = 0u; s < cnt; ++s) {
                    float4 kv = tg_k[s][lane];
                    float4 vv = tg_v[s][lane];
                    float rw = 0.0f;
                    bool do_rel = false;
                    if (!skip_rel) {
                        uint dist = pos_q[q] - (t0 + s);
                        if (dist < p.rel_extent) {
                            do_rel = true;
                            if (lane < p.d_rel) {
                                rw = float(read_bf16_unaligned(rel_p + (uint64_t(lane) * p.rel_extent + dist) * 2ULL));
                            }
                        }
                    }
                    for (uint g = 0u; g < gqa; ++g) {
                        float qk = simd_sum(dot(q_reg[q][g], kv)) * p.scale;
                        float rb = do_rel ? simd_sum(r_reg[q][g] * rw) : 0.0f;
                        float sc = qk + rb;
                        float m_new = max(m_reg[q][g], sc);
                        float alpha = exp(m_reg[q][g] - m_new);
                        float pw = exp(sc - m_new);
                        m_reg[q][g] = m_new;
                        l_reg[q][g] = l_reg[q][g] * alpha + pw;
                        o_reg[q][g] = o_reg[q][g] * alpha + pw * vv;
                    }
                }
            } else {
                for (uint s = 0u; s < cnt; ++s) {
                    uint tk = t0 + s;
                    if (tk < k_start_q[q] || tk >= k_end_q[q]) continue;
                    float4 kv = tg_k[s][lane];
                    float4 vv = tg_v[s][lane];
                    uint dist = pos_q[q] - tk;
                    float rw = 0.0f;
                    bool do_rel = (dist < p.rel_extent);
                    if (do_rel && lane < p.d_rel) {
                        rw = float(read_bf16_unaligned(rel_p + (uint64_t(lane) * p.rel_extent + dist) * 2ULL));
                    }
                    for (uint g = 0u; g < gqa; ++g) {
                        float qk = simd_sum(dot(q_reg[q][g], kv)) * p.scale;
                        float rb = do_rel ? simd_sum(r_reg[q][g] * rw) : 0.0f;
                        float sc = qk + rb;
                        float m_new = max(m_reg[q][g], sc);
                        float alpha = exp(m_reg[q][g] - m_new);
                        float pw = exp(sc - m_new);
                        m_reg[q][g] = m_new;
                        l_reg[q][g] = l_reg[q][g] * alpha + pw;
                        o_reg[q][g] = o_reg[q][g] * alpha + pw * vv;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint q = 0u; q < 2u; ++q) {
        if (!valid_q[q]) continue;
        for (uint g = 0u; g < gqa; ++g) {
            uint qh = qh_base + g;
            float inv_l = 1.0f / (l_reg[q][g] + 1e-20f);
            uint64_t out_off = (uint64_t(m_q[q]) * p.num_q_heads + qh) * p.head_dim + d4;
            float4 g_vec = *(device const float4*)(gate + out_off);
            float4 sig_g = float4(sigmoid_f32(g_vec.x), sigmoid_f32(g_vec.y),
                                  sigmoid_f32(g_vec.z), sigmoid_f32(g_vec.w));
            *(device float4*)(out + out_off) = (o_reg[q][g] * inv_l) * sig_g;
        }
    }
}

// =============================================================================
// 5. Q-Tiled FlashAttention Prefill BQ=32 (16 SGs = 512 threads, BK=16)
//    Cuts global 1M KV DRAM reads 32x (96x Q-head reuse per KV load!).
// =============================================================================

kernel void attn_prefill_gqa_qtiled32_f32(
    device const float*          Q          [[buffer(0)]],
    device const float*          R          [[buffer(1)]],
    device const uchar*          rel_proj_b [[buffer(2)]],
    device const float*          sink       [[buffer(3)]],
    device const float*          gate       [[buffer(4)]],
    device const void*           swa_k      [[buffer(5)]],
    device const void*           swa_v      [[buffer(6)]],
    device const InkKvPageEntry* page_table [[buffer(7)]],
    device float*                out        [[buffer(8)]],
    constant InkAttnParams&      p          [[buffer(9)]],
    constant uint64_t&           rel_off    [[buffer(10)]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint2 tgid                              [[threadgroup_position_in_grid]]
) {
    uint q_base = tgid.x * 32u;
    uint kv_h = tgid.y;
    if (q_base >= p.M || kv_h >= p.num_kv_heads) return;

    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint qh_base = kv_h * gqa;
    uint d4 = lane * 4u;

    threadgroup float4 tg_k[16][32];
    threadgroup float4 tg_v[16][32];

    float4 q_reg[2][3];
    float4 o_reg[2][3];
    float  r_reg[2][3];
    float  m_reg[2][3];
    float  l_reg[2][3];
    bool   valid_q[2];
    uint   m_q[2];
    uint   pos_q[2];
    uint   k_start_q[2];
    uint   k_end_q[2];

    for (uint q = 0u; q < 2u; ++q) {
        m_q[q] = q_base + sgid * 2u + q;
        valid_q[q] = (m_q[q] < p.M);
        pos_q[q] = p.seq_len_before + m_q[q];
        k_start_q[q] = (p.window_size > 0u && pos_q[q] + 1u > p.window_size)
            ? (pos_q[q] + 1u - p.window_size)
            : 0u;
        k_end_q[q] = pos_q[q] + 1u;

        for (uint g = 0u; g < 3u; ++g) {
            if (valid_q[q] && g < gqa) {
                uint qh = qh_base + g;
                uint64_t mqh = uint64_t(m_q[q]) * p.num_q_heads + qh;
                q_reg[q][g] = *(device const float4*)(Q + mqh * p.head_dim + d4);
                r_reg[q][g] = (lane < p.d_rel) ? R[mqh * p.d_rel + lane] : 0.0f;
                m_reg[q][g] = sink[mqh];
                l_reg[q][g] = 1.0f;
            } else {
                q_reg[q][g] = float4(0.0f);
                r_reg[q][g] = 0.0f;
                m_reg[q][g] = -INFINITY;
                l_reg[q][g] = 0.0f;
            }
            o_reg[q][g] = float4(0.0f);
        }
    }

    uint min_pos_q = p.seq_len_before + q_base;
    uint max_pos_q = p.seq_len_before + min(p.M, q_base + 32u) - 1u;
    uint k_start_tile = (p.window_size > 0u && min_pos_q + 1u > p.window_size)
        ? (min_pos_q + 1u - p.window_size)
        : 0u;
    uint k_end_tile = max_pos_q + 1u;
    device const uchar* rel_p = rel_proj_b + rel_off;

    for (uint t0 = k_start_tile; t0 < k_end_tile; t0 += 16u) {
        uint cnt = min(16u, k_end_tile - t0);
        if (sgid < cnt) {
            uint t = t0 + sgid;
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
            tg_k[sgid][lane] = load_kv_vec4(k_base, elem_off, p.kv_is_fp8);
            tg_v[sgid][lane] = load_kv_vec4(v_base, elem_off, p.kv_is_fp8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 2u; ++q) {
            if (!valid_q[q]) continue;
            bool full_unmasked = (t0 >= k_start_q[q] && (t0 + cnt) <= k_end_q[q]);
            bool skip_rel = (pos_q[q] >= (t0 + cnt - 1u) + p.rel_extent);

            if (full_unmasked) {
                for (uint s = 0u; s < cnt; ++s) {
                    float4 kv = tg_k[s][lane];
                    float4 vv = tg_v[s][lane];
                    float rw = 0.0f;
                    bool do_rel = false;
                    if (!skip_rel) {
                        uint dist = pos_q[q] - (t0 + s);
                        if (dist < p.rel_extent) {
                            do_rel = true;
                            if (lane < p.d_rel) {
                                rw = float(read_bf16_unaligned(rel_p + (uint64_t(lane) * p.rel_extent + dist) * 2ULL));
                            }
                        }
                    }
                    for (uint g = 0u; g < gqa; ++g) {
                        float qk = simd_sum(dot(q_reg[q][g], kv)) * p.scale;
                        float rb = do_rel ? simd_sum(r_reg[q][g] * rw) : 0.0f;
                        float sc = qk + rb;
                        float m_new = max(m_reg[q][g], sc);
                        float alpha = exp(m_reg[q][g] - m_new);
                        float pw = exp(sc - m_new);
                        m_reg[q][g] = m_new;
                        l_reg[q][g] = l_reg[q][g] * alpha + pw;
                        o_reg[q][g] = o_reg[q][g] * alpha + pw * vv;
                    }
                }
            } else {
                for (uint s = 0u; s < cnt; ++s) {
                    uint tk = t0 + s;
                    if (tk < k_start_q[q] || tk >= k_end_q[q]) continue;
                    float4 kv = tg_k[s][lane];
                    float4 vv = tg_v[s][lane];
                    uint dist = pos_q[q] - tk;
                    float rw = 0.0f;
                    bool do_rel = (dist < p.rel_extent);
                    if (do_rel && lane < p.d_rel) {
                        rw = float(read_bf16_unaligned(rel_p + (uint64_t(lane) * p.rel_extent + dist) * 2ULL));
                    }
                    for (uint g = 0u; g < gqa; ++g) {
                        float qk = simd_sum(dot(q_reg[q][g], kv)) * p.scale;
                        float rb = do_rel ? simd_sum(r_reg[q][g] * rw) : 0.0f;
                        float sc = qk + rb;
                        float m_new = max(m_reg[q][g], sc);
                        float alpha = exp(m_reg[q][g] - m_new);
                        float pw = exp(sc - m_new);
                        m_reg[q][g] = m_new;
                        l_reg[q][g] = l_reg[q][g] * alpha + pw;
                        o_reg[q][g] = o_reg[q][g] * alpha + pw * vv;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint q = 0u; q < 2u; ++q) {
        if (!valid_q[q]) continue;
        for (uint g = 0u; g < gqa; ++g) {
            uint qh = qh_base + g;
            float inv_l = 1.0f / (l_reg[q][g] + 1e-20f);
            uint64_t out_off = (uint64_t(m_q[q]) * p.num_q_heads + qh) * p.head_dim + d4;
            float4 g_vec = *(device const float4*)(gate + out_off);
            float4 sig_g = float4(sigmoid_f32(g_vec.x), sigmoid_f32(g_vec.y),
                                  sigmoid_f32(g_vec.z), sigmoid_f32(g_vec.w));
            *(device float4*)(out + out_off) = (o_reg[q][g] * inv_l) * sig_g;
        }
    }
}

// =============================================================================
// 6. MMA FlashAttention-2 Prefill (BQ=32, BK=16, GQA=3, 12 SGs = 384 threads)
//    <16 KiB TG SRAM (2x core occupancy), coalesced K/V half4 loads with
//    hardware transpose_matrix, pre-scaled Q, and register-direct O rescale!
// =============================================================================

kernel void attn_prefill_gqa_mma_f32(
    device const float*          Q          [[buffer(0)]], // [M, 24, 128]
    device const float*          R          [[buffer(1)]], // [M, 24, 16]
    device const uchar*          rel_proj_b [[buffer(2)]], // BF16 [16, 1024]
    device const float*          sink       [[buffer(3)]], // [M, 24]
    device const float*          gate       [[buffer(4)]], // [M, 24, 128]
    device const void*           swa_k      [[buffer(5)]],
    device const void*           swa_v      [[buffer(6)]],
    device const InkKvPageEntry* page_table [[buffer(7)]],
    device float*                out        [[buffer(8)]], // [M, 24, 128]
    constant InkAttnParams&      p          [[buffer(9)]],
    constant uint64_t&           rel_off    [[buffer(10)]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint2 tgid                              [[threadgroup_position_in_grid]]
) {
    uint q_base = tgid.x * 32u;
    uint kv_h = tgid.y;
    if (q_base >= p.M || kv_h >= p.num_kv_heads) return;

    uint gqa = p.num_q_heads / p.num_kv_heads; // 3
    if (gqa > 3u || p.head_dim != 128u) return;

    uint g = sgid >> 2;       // 0..2
    uint q_grp = sgid & 3u;   // 0..3 (8 tokens/SG)
    uint q_row_base = q_base + q_grp * 8u;
    uint qh = kv_h * gqa + g;
    uint d4 = lane * 4u;
    uint tid = sgid * 32u + lane;

    // 14,848 B main scratch + 384 B tg_scale = 15,232 B (< 16 KiB -> 2 TGs/EU!)
    threadgroup float4 tg_raw[928]; // 928 * 16 B = 14,848 B
    threadgroup float  tg_scale[12][8];

    // Query exact simdgroup_matrix<float, 8, 8> row ownership portably
    threadgroup float* row_id_buf = (threadgroup float*)tg_raw;
    if (tid < 64u) {
        row_id_buf[tid] = float(tid >> 3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> row_id_mat;
    simdgroup_load(row_id_mat, row_id_buf, 8u);
    uint r0 = min(7u, uint(row_id_mat.thread_elements()[0] + 0.5f));
    uint r1 = min(7u, uint(row_id_mat.thread_elements()[1] + 0.5f));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage Q in 2 half-waves of 6 SGs (6 * 8 * 136 * 2 = 13,056 B <= 14,848 B), pre-scaled by p.scale!
    simdgroup_matrix<half, 8, 8> Q_frag[16];
    simdgroup_matrix<float, 8, 8> O_frag[16];
    threadgroup half* q_stage = (threadgroup half*)tg_raw;
    for (uint hw = 0u; hw < 2u; ++hw) {
        if ((sgid / 6u) == hw) {
            threadgroup half* q_sg = q_stage + (sgid % 6u) * (8u * 136u);
            for (uint r = 0u; r < 8u; ++r) {
                uint m = q_row_base + r;
                float4 qv = (m < p.M && g < gqa)
                    ? (*(device const float4*)(Q + (uint64_t(m) * p.num_q_heads + qh) * 128u + d4) * p.scale)
                    : float4(0.0f);
                *(threadgroup half4*)(q_sg + r * 136u + d4) = half4(qv);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 16u; ++kk) {
                simdgroup_load(Q_frag[kk], q_sg + kk * 8u, 136u);
                O_frag[kk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Aliased TG regions for BK=16 main loop:
    // - k_tile [0 .. 4352 B):     [16][136] half (4,352 B) -> aliased with p_tile [0 .. 3072 B): [12][8][16] half!
    // - v_tile [4352 .. 8704 B):  [16][136] half (4,352 B)
    // - s_tile [8704 .. 14848 B): [12][8][16] float (6,144 B)
    threadgroup half*  k_tile = (threadgroup half*)tg_raw;
    threadgroup half*  p_tile = (threadgroup half*)tg_raw;
    threadgroup half*  v_tile = (threadgroup half*)((threadgroup uchar*)tg_raw + 4352u);
    threadgroup float* s_tile = (threadgroup float*)((threadgroup uchar*)tg_raw + 8704u);

    // Softmax ownership: 2 lanes per Q row (row = lane >> 1, c_grp = lane & 1u -> 8 cols each) -- wait:
    // 4 lanes per row (row = lane >> 2, c_grp = lane & 3u -> 4 cols each = 16 cols!)
    uint row = lane >> 2;
    uint c_grp = lane & 3u;
    uint c_base = c_grp * 4u;
    uint m_tok = q_row_base + row;
    bool valid_row = (m_tok < p.M && g < gqa);
    uint pos_qr = p.seq_len_before + m_tok;
    uint k_start_r = (p.window_size > 0u && pos_qr + 1u > p.window_size)
        ? (pos_qr + 1u - p.window_size)
        : 0u;
    uint k_end_r = pos_qr + 1u;

    float m_val = valid_row ? sink[uint64_t(m_tok) * p.num_q_heads + qh] : -INFINITY;
    float l_val = valid_row ? 1.0f : 0.0f;

    uint min_pos_q = p.seq_len_before + q_base;
    uint max_pos_q = p.seq_len_before + min(p.M, q_base + 32u) - 1u;
    uint k_start_tile = (p.window_size > 0u && min_pos_q + 1u > p.window_size)
        ? (min_pos_q + 1u - p.window_size)
        : 0u;
    uint k_end_tile = max_pos_q + 1u;
    device const uchar* rel_p = rel_proj_b + rel_off;

    bool first_iter = true;
    for (uint t0 = k_start_tile; t0 < k_end_tile; t0 += 16u) {
        uint cnt = min(16u, k_end_tile - t0);
        device const void* page_k_base = nullptr;
        device const void* page_v_base = nullptr;
        uint slot0 = 0u;
        bool same_page = false;
        if (p.window_size == 0u && (p.kv_page_tokens & 15u) == 0u && (t0 & 15u) == 0u) {
            same_page = true;
            uint page_idx = t0 / p.kv_page_tokens;
            slot0 = t0 - page_idx * p.kv_page_tokens;
            page_k_base = (device const void*)(page_table[page_idx].k_addr);
            page_v_base = (device const void*)(page_table[page_idx].v_addr);
        }

        // 1. Concurrent coalesced half4 loads of K and V (SGs 0..11 load 16 tokens in 2 steps)
        for (uint s = sgid; s < 16u; s += 12u) {
            half4 hk = half4(0.0h);
            half4 hv = half4(0.0h);
            if (s < cnt) {
                device const void* k_base;
                device const void* v_base;
                uint64_t elem_off;
                if (same_page) {
                    k_base = page_k_base;
                    v_base = page_v_base;
                    elem_off = (uint64_t(slot0 + s) * p.num_kv_heads + kv_h) * 128u + d4;
                } else if (p.window_size == 0u) {
                    uint t = t0 + s;
                    uint page_idx = t / p.kv_page_tokens;
                    uint slot = t - page_idx * p.kv_page_tokens;
                    k_base = (device const void*)(page_table[page_idx].k_addr);
                    v_base = (device const void*)(page_table[page_idx].v_addr);
                    elem_off = (uint64_t(slot) * p.num_kv_heads + kv_h) * 128u + d4;
                } else {
                    uint slot = (t0 + s) & (p.kv_page_tokens - 1u);
                    k_base = swa_k;
                    v_base = swa_v;
                    elem_off = (uint64_t(slot) * p.num_kv_heads + kv_h) * 128u + d4;
                }
                hk = half4(load_kv_vec4(k_base, elem_off, p.kv_is_fp8));
                hv = half4(load_kv_vec4(v_base, elem_off, p.kv_is_fp8));
            }
            *(threadgroup half4*)(k_tile + s * 136u + d4) = hk;
            *(threadgroup half4*)(v_tile + s * 136u + d4) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S = (Q * scale) * K^T [8, 16] via FP16->FP32 MMA + hardware transpose_matrix
        simdgroup_matrix<float, 8, 8> S_frag[2];
        S_frag[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S_frag[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < 16u; ++kk) {
            simdgroup_matrix<half, 8, 8> mk0, mk1;
            simdgroup_load(mk0, k_tile + 0u * 136u + (kk * 8u), 136u, ulong2(0, 0), true);
            simdgroup_load(mk1, k_tile + 8u * 136u + (kk * 8u), 136u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S_frag[0], Q_frag[kk], mk0, S_frag[0]);
            simdgroup_multiply_accumulate(S_frag[1], Q_frag[kk], mk1, S_frag[1]);
        }
        threadgroup float* s_sg = s_tile + sgid * (8u * 16u);
        simdgroup_store(S_frag[0], s_sg + 0u, 16u);
        simdgroup_store(S_frag[1], s_sg + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup); // Ensures all SGs finished reading k_tile before p_tile overwrites it!

        // 3. Online Softmax -> P_tile (overwrites dead k_tile) + register-direct O rescale (0 barriers!)
        float sc[4];
        float local_max = -INFINITY;
        bool skip_rel = (!valid_row || pos_qr >= (t0 + cnt - 1u) + p.rel_extent);
        device const float* r_ptr = valid_row ? (R + (uint64_t(m_tok) * p.num_q_heads + qh) * p.d_rel) : nullptr;

        for (uint c = 0u; c < 4u; ++c) {
            uint col = c_base + c;
            uint tk = t0 + col;
            if (!valid_row || col >= cnt || tk < k_start_r || tk >= k_end_r) {
                sc[c] = -INFINITY;
            } else {
                float val = s_sg[row * 16u + col];
                if (!skip_rel) {
                    uint dist = pos_qr - tk;
                    if (dist < p.rel_extent) {
                        float rb = 0.0f;
                        for (uint dr = 0u; dr < p.d_rel; ++dr) {
                            rb += r_ptr[dr] * float(read_bf16_unaligned(rel_p + (uint64_t(dr) * p.rel_extent + dist) * 2ULL));
                        }
                        val += rb;
                    }
                }
                sc[c] = val;
            }
            local_max = max(local_max, sc[c]);
        }
        local_max = max(local_max, simd_shuffle_xor(local_max, 1));
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));

        float m_new = max(m_val, local_max);
        float alpha = (valid_row && m_new > -1e30f) ? exp(m_val - m_new) : 1.0f;
        float local_sum = 0.0f;
        threadgroup half* p_sg = p_tile + sgid * (8u * 16u);
        for (uint c = 0u; c < 4u; ++c) {
            float pv = (valid_row && sc[c] > -1e30f) ? exp(sc[c] - m_new) : 0.0f;
            local_sum += pv;
            p_sg[row * 16u + c_base + c] = half(pv);
        }
        local_sum += simd_shuffle_xor(local_sum, 1);
        local_sum += simd_shuffle_xor(local_sum, 2);
        l_val = l_val * alpha + local_sum;
        m_val = m_new;

        if (!first_iter && simd_any(valid_row && alpha < 1.0f)) {
            if (c_grp == 0u) {
                tg_scale[sgid][row] = alpha;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float a0 = tg_scale[sgid][r0];
            float a1 = tg_scale[sgid][r1];
            for (uint kd = 0u; kd < 16u; ++kd) {
                O_frag[kd].thread_elements()[0] *= a0;
                O_frag[kd].thread_elements()[1] *= a1;
            }
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup); // Ensures p_sg writes visible to all lanes in this SG
        }

        // 4. O += P * V [8, 16] * [16, 128] via FP16->FP32 MMA
        for (uint ks = 0u; ks < 2u; ++ks) {
            simdgroup_matrix<half, 8, 8> mp;
            simdgroup_load(mp, p_sg + ks * 8u, 16u);
            for (uint kd = 0u; kd < 16u; ++kd) {
                simdgroup_matrix<half, 8, 8> mv;
                simdgroup_load(mv, v_tile + (ks * 8u) * 136u + (kd * 8u), 136u);
                simdgroup_multiply_accumulate(O_frag[kd], mp, mv, O_frag[kd]);
            }
        }
        first_iter = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Epilogue: normalize O_frag in registers, write out via 4-wave 12 KiB staging
    if (c_grp == 0u) {
        tg_scale[sgid][row] = 1.0f / (l_val + 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float inv0 = tg_scale[sgid][r0];
        float inv1 = tg_scale[sgid][r1];
        for (uint kd = 0u; kd < 16u; ++kd) {
            O_frag[kd].thread_elements()[0] *= inv0;
            O_frag[kd].thread_elements()[1] *= inv1;
        }
    }

    threadgroup float* o_tmp_base = (threadgroup float*)tg_raw; // 14,848 B >= 3 * 8 * 128 * 4 = 12,288 B
    for (uint w = 0u; w < 4u; ++w) {
        if ((sgid / 3u) == w && g < gqa) {
            threadgroup float* o_sg = o_tmp_base + (sgid % 3u) * (8u * 128u);
            for (uint kk = 0u; kk < 16u; ++kk) {
                simdgroup_store(O_frag[kk], o_sg + kk * 8u, 128u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 8u; ++r) {
                uint m = q_row_base + r;
                if (m < p.M) {
                    uint64_t out_off = (uint64_t(m) * p.num_q_heads + qh) * 128u + d4;
                    float4 o_vec = *(threadgroup float4*)(o_sg + r * 128u + d4);
                    float4 g_vec = *(device const float4*)(gate + out_off);
                    float4 sig_g = float4(sigmoid_f32(g_vec.x), sigmoid_f32(g_vec.y),
                                          sigmoid_f32(g_vec.z), sigmoid_f32(g_vec.w));
                    *(device float4*)(out + out_off) = o_vec * sig_g;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
