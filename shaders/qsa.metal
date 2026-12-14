#include "common.metal"

// =============================================================================
// 1. Prepare Q/K/V + Indexer Q/K (Norms 1+w, Partial RoPE 64, Paged KV Append)
//    Grid: (num_q_heads + num_kv_heads + idx_q_heads + 1, M, 1) = (23, M, 1)
//    Threads/TG: 256
// =============================================================================

kernel void qsa_prepare_kv_and_q_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* q_proj_out [[buffer(1)]],   // [M, 16, 512] (Q | gate)
    device const bfloat* k_proj_out [[buffer(2)]],   // [M, 2, 256]
    device const bfloat* v_proj_out [[buffer(3)]],   // [M, 2, 256]
    device const bfloat* idx_qk_out [[buffer(4)]],   // [M, 640] (q_idx[512] | k_idx_raw[128])
    device const QsaPageEntry* page_table [[buffer(5)]],
    device bfloat* q_ready [[buffer(6)]],            // [M, 16, 256]
    device bfloat* idx_q_ready [[buffer(7)]],        // [M, 4, 128]
    device bfloat* k_idx_raw_ring [[buffer(8)]],     // [16, 128]
    constant QsaPrepareParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint task = tgid.x;
    const uint m = tgid.y;
    const uint tid = tid2.x;
    if (m >= p.M) return;

    const uint32_t pos = p.pos_offset + m;
    threadgroup float sg_sum[8];
    threadgroup float vec_sh[256];

    // Case A: Q heads [0 .. num_q_heads) -> head_dim=256, q_norm (1+w), RoPE 64
    if (task < p.num_q_heads) {
        const uint qh = task;
        const uint64_t in_base = ((uint64_t)m * p.num_q_heads + qh) * (p.head_dim * 2ULL);
        float v = (tid < p.head_dim) ? float(q_proj_out[in_base + tid]) : 0.0f;

        float ss = simd_sum(v * v);
        if (simd_lane == 0) sg_sum[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            float tot = simd_sum((simd_lane < 8) ? sg_sum[simd_lane] : 0.0f);
            if (simd_lane == 0) sg_sum[0] = rsqrt(tot / float(p.head_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.head_dim) {
            float w = 1.0f + read_bf16_elem(w_base + p.q_norm_offset, tid);
            vec_sh[tid] = (v * sg_sum[0]) * w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint half_rot = p.rotary_dim >> 1;
        float out_v = vec_sh[tid];
        if (tid < half_rot) {
            float c, s;
            rope_sincos_q48(pos, tid, p.rotary_dim, p.rope_theta, c, s);
            float x0 = vec_sh[tid];
            float x1 = vec_sh[tid + half_rot];
            out_v = x0 * c - x1 * s;
        } else if (tid < p.rotary_dim) {
            uint pid = tid - half_rot;
            float c, s;
            rope_sincos_q48(pos, pid, p.rotary_dim, p.rope_theta, c, s);
            float x0 = vec_sh[pid];
            float x1 = vec_sh[tid];
            out_v = x0 * s + x1 * c;
        }
        if (tid < p.head_dim) {
            q_ready[((uint64_t)m * p.num_q_heads + qh) * p.head_dim + tid] = bfloat(out_v);
        }
        return;
    }

    // Case B: KV heads [num_q_heads .. num_q_heads + num_kv_heads) -> k_norm (1+w), RoPE 64, store K & V
    if (task < p.num_q_heads + p.num_kv_heads) {
        const uint kh = task - p.num_q_heads;
        const uint64_t in_base = ((uint64_t)m * p.num_kv_heads + kh) * p.head_dim;
        float v = (tid < p.head_dim) ? float(k_proj_out[in_base + tid]) : 0.0f;

        float ss = simd_sum(v * v);
        if (simd_lane == 0) sg_sum[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            float tot = simd_sum((simd_lane < 8) ? sg_sum[simd_lane] : 0.0f);
            if (simd_lane == 0) sg_sum[0] = rsqrt(tot / float(p.head_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.head_dim) {
            float w = 1.0f + read_bf16_elem(w_base + p.k_norm_offset, tid);
            vec_sh[tid] = (v * sg_sum[0]) * w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint half_rot = p.rotary_dim >> 1;
        float out_k = vec_sh[tid];
        if (tid < half_rot) {
            float c, s;
            rope_sincos_q48(pos, tid, p.rotary_dim, p.rope_theta, c, s);
            float x0 = vec_sh[tid];
            float x1 = vec_sh[tid + half_rot];
            out_k = x0 * c - x1 * s;
        } else if (tid < p.rotary_dim) {
            uint pid = tid - half_rot;
            float c, s;
            rope_sincos_q48(pos, pid, p.rotary_dim, p.rope_theta, c, s);
            float x0 = vec_sh[pid];
            float x1 = vec_sh[tid];
            out_k = x0 * s + x1 * c;
        }

        uint page_idx = pos / p.page_tokens;
        uint in_page  = pos % p.page_tokens;
        uint64_t kv_off = ((uint64_t)in_page * p.num_kv_heads + kh) * p.head_dim + tid;
        float v_val = (tid < p.head_dim) ? float(v_proj_out[in_base + tid]) : 0.0f;

        if (p.kv_is_fp8 == 0U) {
            if (tid < p.head_dim) {
                device bfloat* k_dst = (device bfloat*)page_table[page_idx].k_addr;
                device bfloat* v_dst = (device bfloat*)page_table[page_idx].v_addr;
                k_dst[kv_off] = bfloat(out_k);
                v_dst[kv_off] = bfloat(v_val);
            }
        } else {
            float ka = (tid < p.head_dim) ? fabs(out_k) : 0.0f;
            float va = (tid < p.head_dim) ? fabs(v_val) : 0.0f;
            float km = simd_max(ka);
            float vm = simd_max(va);
            threadgroup float sg_v[8];
            if (simd_lane == 0) {
                sg_sum[simd_id] = km;
                sg_v[simd_id]   = vm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0) {
                float k_amax = simd_max((simd_lane < 8) ? sg_sum[simd_lane] : 0.0f);
                float v_amax = simd_max((simd_lane < 8) ? sg_v[simd_lane]   : 0.0f);
                if (simd_lane == 0) {
                    sg_sum[0] = max(k_amax / 448.0f, 1e-12f);
                    sg_v[0]   = max(v_amax / 448.0f, 1e-12f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < p.head_dim) {
                float k_sc = sg_sum[0];
                float v_sc = sg_v[0];
                device uchar* k_dst = (device uchar*)page_table[page_idx].k_addr;
                device uchar* v_dst = (device uchar*)page_table[page_idx].v_addr;
                k_dst[kv_off] = f32_to_e4m3fn(out_k / k_sc);
                v_dst[kv_off] = f32_to_e4m3fn(v_val / v_sc);
                if (tid == 0) {
                    uint64_t sc_off = (uint64_t)in_page * p.num_kv_heads + kh;
                    ((device float*)page_table[page_idx].k_scale_addr)[sc_off] = k_sc;
                    ((device float*)page_table[page_idx].v_scale_addr)[sc_off] = v_sc;
                }
            }
        }
        return;
    }

    // Case C: Indexer Q heads [num_q_heads + num_kv_heads .. + idx_q_heads) -> idx_q_norm (1+w), RoPE 64
    const uint idx_q_start = p.num_q_heads + p.num_kv_heads;
    if (task < idx_q_start + p.idx_q_heads) {
        const uint iqh = task - idx_q_start;
        const uint idx_stride = p.idx_q_heads * p.idx_head_dim + p.idx_head_dim; // 640
        float v = (tid < p.idx_head_dim)
            ? float(idx_qk_out[(uint64_t)m * idx_stride + iqh * p.idx_head_dim + tid])
            : 0.0f;

        float ss = simd_sum(v * v);
        if (simd_lane == 0) sg_sum[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            // Only first 4 simdgroups (tids 0..127) contribute to 128-dim norm
            float tot = (simd_lane < 4) ? sg_sum[simd_lane] : 0.0f;
            float s4 = simd_sum(tot);
            if (simd_lane == 0) sg_sum[0] = rsqrt(s4 / float(p.idx_head_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.idx_head_dim) {
            float w = 1.0f + read_bf16_elem(w_base + p.idx_q_norm_offset, tid);
            vec_sh[tid] = (v * sg_sum[0]) * w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.idx_head_dim) {
            const uint half_rot = p.rotary_dim >> 1;
            float out_q = vec_sh[tid];
            if (tid < half_rot) {
                float c, s;
                rope_sincos_q48(pos, tid, p.rotary_dim, p.rope_theta, c, s);
                float x0 = vec_sh[tid];
                float x1 = vec_sh[tid + half_rot];
                out_q = x0 * c - x1 * s;
            } else if (tid < p.rotary_dim) {
                uint pid = tid - half_rot;
                float c, s;
                rope_sincos_q48(pos, pid, p.rotary_dim, p.rope_theta, c, s);
                float x0 = vec_sh[pid];
                float x1 = vec_sh[tid];
                out_q = x0 * s + x1 * c;
            }
            idx_q_ready[((uint64_t)m * p.idx_q_heads + iqh) * p.idx_head_dim + tid] = bfloat(out_q);
        }
        return;
    }

    // Case D: Save tail k_idx_raw into ring buffer (last <=16 tokens of batch)
    if (tid < p.idx_head_dim && (m + 16 >= p.M)) {
        const uint idx_stride = p.idx_q_heads * p.idx_head_dim + p.idx_head_dim; // 640
        const uint k_off = p.idx_q_heads * p.idx_head_dim; // 512
        k_idx_raw_ring[(uint64_t)(pos & 15U) * p.idx_head_dim + tid] =
            idx_qk_out[(uint64_t)m * idx_stride + k_off + tid];
    }
}

// =============================================================================
// 2. Pool Completed 4-Token Blocks into k_pool Cache
//    mean(4 raw keys) -> k_layernorm (1+w) -> partial RoPE 64 at pos=4*b
//    Grid: (max(1, (pos_offset + M)/4 - pos_offset/4), 1, 1), 128 threads/TG
// =============================================================================

kernel void qsa_pool_blocks_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* idx_qk_out [[buffer(1)]],    // [M, 640]
    device const bfloat* k_idx_raw_ring [[buffer(2)]],// [16, 128]
    device const QsaPageEntry* page_table [[buffer(3)]],
    constant QsaPrepareParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint first_block = p.pos_offset / p.block_size;
    const uint last_block  = (p.pos_offset + p.M) / p.block_size;
    const uint b = first_block + tgid;
    if (b >= last_block || tid >= p.idx_head_dim) return;

    const uint idx_stride = p.idx_q_heads * p.idx_head_dim + p.idx_head_dim;
    const uint k_off = p.idx_q_heads * p.idx_head_dim;
    const uint32_t pos0 = b * p.block_size;

    float sum = 0.0f;
    for (uint j = 0; j < p.block_size; ++j) {
        uint32_t pos = pos0 + j;
        if (pos < p.pos_offset) {
            sum += float(k_idx_raw_ring[(uint64_t)(pos & 15U) * p.idx_head_dim + tid]);
        } else {
            uint m = pos - p.pos_offset;
            sum += float(idx_qk_out[(uint64_t)m * idx_stride + k_off + tid]);
        }
    }
    float mean_k = sum / float(p.block_size);

    threadgroup float sg_sum[4];
    threadgroup float k_sh[128];
    float ss = simd_sum(mean_k * mean_k);
    if (simd_lane == 0) sg_sum[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && simd_lane == 0) {
        float tot = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3];
        sg_sum[0] = rsqrt(tot / float(p.idx_head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w = 1.0f + read_bf16_elem(w_base + p.idx_k_norm_offset, tid);
    k_sh[tid] = (mean_k * sg_sum[0]) * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partial RoPE using the FIRST block member's position (pos0 = 4*b)!
    const uint half_rot = p.rotary_dim >> 1;
    float out_k = k_sh[tid];
    if (tid < half_rot) {
        float c, s;
        rope_sincos_q48(pos0, tid, p.rotary_dim, p.rope_theta, c, s);
        out_k = k_sh[tid] * c - k_sh[tid + half_rot] * s;
    } else if (tid < p.rotary_dim) {
        uint pid = tid - half_rot;
        float c, s;
        rope_sincos_q48(pos0, pid, p.rotary_dim, p.rope_theta, c, s);
        out_k = k_sh[pid] * s + k_sh[tid] * c;
    }

    const uint blocks_per_page = p.page_tokens / p.block_size; // 512
    const uint page_idx = b / blocks_per_page;
    const uint in_page_b = b % blocks_per_page;
    device bfloat* pool_dst = (device bfloat*)page_table[page_idx].k_pool_addr;
    pool_dst[(uint64_t)in_page_b * p.idx_head_dim + tid] = bfloat(out_k);
}

// =============================================================================
// 3. GPU MQA Block Indexer Scoring (up to 262,144 blocks at 1M context)
//    score(b) = (1/sqrt(128)) * sum_{h=0..3} max(0, dot(q_idx[h], k_pool[b]))
//    Grid: (ceil(complete_blocks / 4), 1, 1), 128 threads/TG (1 SG per block)
// =============================================================================

kernel void qsa_indexer_score_blocks_f32(
    device const bfloat* idx_q_ready [[buffer(0)]], // [M, 4, 128]
    device const QsaPageEntry* page_table [[buffer(1)]],
    device float* block_scores [[buffer(2)]],       // [complete_blocks]
    constant QsaIndexerParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint b = tgid * 4 + simd_id;
    if (b >= p.complete_blocks) return;

    const uint blocks_per_page = p.page_tokens / p.block_size; // 512
    const uint page_idx = b / blocks_per_page;
    const uint in_page_b = b % blocks_per_page;
    device const bfloat* kp = (device const bfloat*)page_table[page_idx].k_pool_addr
                            + (uint64_t)in_page_b * p.idx_head_dim;

    // 32 lanes x bfloat4 = 128 dims coalesced!
    float4 fk = float4(*(device const bfloat4*)(kp + simd_lane * 4));
    device const bfloat* q_base = idx_q_ready + (uint64_t)p.query_idx * p.idx_q_heads * p.idx_head_dim;

    float total_score = 0.0f;
    for (uint h = 0; h < p.idx_q_heads; ++h) {
        float4 fq = float4(*(device const bfloat4*)(q_base + h * p.idx_head_dim + simd_lane * 4));
        float d = simd_sum(dot(fq, fk));
        total_score += max(0.0f, d);
    }

    if (simd_lane == 0) {
        block_scores[b] = total_score * p.scale;
    }
}

// =============================================================================
// 4. GPU Top-512 Block Selection (Zero CPU Sync)
//    - Trivial when complete_blocks <= 512
//    - 4-pass 8-bit IEEE-754 Radix Select + Emit when complete_blocks > 512
// =============================================================================

kernel void qsa_top512_trivial_u32(
    device uint32_t* selected_blocks [[buffer(0)]],
    device QsaTopKState* state [[buffer(1)]],
    constant QsaRadixParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    for (uint b = tid; b < p.num_blocks; b += 256) {
        selected_blocks[b] = b;
    }
    if (tid == 0) {
        state->selected_count = p.num_blocks;
    }
}

// 1 TG of 256 threads initializes QsaTopKState before radix passes
kernel void qsa_top512_radix_hist_u32(
    device const float* block_scores [[buffer(0)]],
    device QsaTopKState* state [[buffer(1)]],
    constant QsaRadixParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_count [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    // Pass 0 (shift == 23): if single-TG init wasn't called, engine.mm runs radix_step/init;
    // Note: keep threadgroup histogram in TG memory and merge via atomic_fetch_add.
    threadgroup atomic_uint local_hist[256];
    atomic_store_explicit(&local_hist[tid], 0U, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t prefix = state->prefix_bits;
    const uint stride = tg_count * 256;
    for (uint b = tgid * 256 + tid; b < p.num_blocks; b += stride) {
        float sc = max(0.0f, block_scores[b]);
        uint32_t bits = as_type<uint32_t>(sc);
        if ((bits & p.upper_mask) == prefix) {
            uint32_t bucket = (bits >> p.shift) & p.bucket_mask;
            atomic_fetch_add_explicit(&local_hist[bucket], 1U, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = atomic_load_explicit(&local_hist[tid], memory_order_relaxed);
    if (cnt > 0) {
        device atomic_uint* g_hist = (device atomic_uint*)state->hist;
        atomic_fetch_add_explicit(&g_hist[tid], cnt, memory_order_relaxed);
    }
}

// 1 TG of 256 threads: scans hist[255..0], updates prefix_bits & remaining_k, clears hist!
// Also: invoke with shift == 0xFFFFFFFFu as fast GPU init (resets state + clears hist)!
kernel void qsa_top512_radix_step_u32(
    device QsaTopKState* state [[buffer(0)]],
    constant QsaRadixParams& p [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (p.shift == 0xFFFFFFFFU) {
        if (tid == 0) {
            state->prefix_bits = 0;
            state->remaining_k = p.target_k;
            state->emit_gt_count = 0;
            state->tie_taken = 0;
            state->selected_count = 0;
        }
        state->hist[tid] = 0;
        return;
    }

    // Reverse index: rev = 255 - tid (scans buckets from highest 255 down to 0)
    const uint bucket = 255U - tid;
    uint c = state->hist[bucket];
    state->hist[bucket] = 0; // clear for next pass

    uint sg_prefix = simd_prefix_exclusive_sum(c);
    threadgroup uint sg_totals[8];
    if (simd_lane == 31) sg_totals[simd_id] = sg_prefix + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        uint v = (simd_lane < 8) ? sg_totals[simd_lane] : 0U;
        uint p_sg = simd_prefix_exclusive_sum(v);
        if (simd_lane < 8) sg_totals[simd_lane] = p_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint above = sg_prefix + sg_totals[simd_id];
    const uint rem = state->remaining_k;
    if (above < rem && (above + c) >= rem) {
        state->prefix_bits |= (bucket << p.shift);
        state->remaining_k = rem - above;
    }
}

kernel void qsa_top512_radix_emit_u32(
    device const float* block_scores [[buffer(0)]],
    device QsaTopKState* state [[buffer(1)]],
    device uint32_t* selected_blocks [[buffer(2)]],
    constant QsaRadixParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_count [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint32_t threshold = state->prefix_bits;
    const uint32_t tie_budget = state->remaining_k;
    device atomic_uint* a_emit = (device atomic_uint*)&state->selected_count;
    device atomic_uint* a_tie  = (device atomic_uint*)&state->tie_taken;

    const uint stride = tg_count * 256;
    for (uint b = tgid * 256 + tid; b < p.num_blocks; b += stride) {
        float sc = max(0.0f, block_scores[b]);
        uint32_t bits = as_type<uint32_t>(sc);
        if (bits > threshold) {
            uint slot = atomic_fetch_add_explicit(a_emit, 1U, memory_order_relaxed);
            if (slot < p.target_k) selected_blocks[slot] = b;
        } else if (bits == threshold) {
            uint t_slot = atomic_fetch_add_explicit(a_tie, 1U, memory_order_relaxed);
            if (t_slot < tie_budget) {
                uint slot = atomic_fetch_add_explicit(a_emit, 1U, memory_order_relaxed);
                if (slot < p.target_k) selected_blocks[slot] = b;
            }
        }
    }
}

// =============================================================================
// 5. Fused Sparse FlashAttention (Split-KV + LogSumExp Reduce & Output Gate)
//    Stage 1: grid = (num_q_heads=16, num_splits=8, 1), 32 threads/TG (1 SG)
//    Stage 2: grid = (num_q_heads=16, 1, 1), 256 threads/TG (1 thread per dim)
// =============================================================================

static inline void qsa_flash_kv_step(
    device const QsaPageEntry* page_table,
    uint page_idx,
    uint in_page,
    uint num_kv_heads,
    uint kh,
    uint head_dim,
    uint d0,
    uint d1,
    float attn_scale,
    uint kv_is_fp8,
    float4 q0,
    float4 q1,
    thread float4& o0,
    thread float4& o1,
    thread float& m_i,
    thread float& l_i
) {
    uint64_t kv_base = ((uint64_t)in_page * num_kv_heads + kh) * head_dim;
    if (kv_is_fp8 == 0U) {
        device const bfloat* k_page = (device const bfloat*)page_table[page_idx].k_addr;
        device const bfloat* v_page = (device const bfloat*)page_table[page_idx].v_addr;
        float4 k0 = float4(*(device const bfloat4*)(k_page + kv_base + d0));
        float4 k1 = float4(*(device const bfloat4*)(k_page + kv_base + d1));
        float qk = simd_sum(dot(q0, k0) + dot(q1, k1)) * attn_scale;

        float m_new = max(m_i, qk);
        float exp_old = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float exp_new = exp(qk - m_new);
        l_i = l_i * exp_old + exp_new;
        m_i = m_new;

        float4 v0 = float4(*(device const bfloat4*)(v_page + kv_base + d0));
        float4 v1 = float4(*(device const bfloat4*)(v_page + kv_base + d1));
        o0 = o0 * exp_old + v0 * exp_new;
        o1 = o1 * exp_old + v1 * exp_new;
    } else {
        device const uchar* k_page = (device const uchar*)page_table[page_idx].k_addr;
        device const uchar* v_page = (device const uchar*)page_table[page_idx].v_addr;
        uint64_t sc_off = (uint64_t)in_page * num_kv_heads + kh;
        float k_sc = ((device const float*)page_table[page_idx].k_scale_addr)[sc_off];
        float v_sc = ((device const float*)page_table[page_idx].v_scale_addr)[sc_off];

        uint32_t pk0 = *(device const uint32_t*)(k_page + kv_base + d0);
        uint32_t pk1 = *(device const uint32_t*)(k_page + kv_base + d1);
        float4 k0 = unpack_e4m3fn_x4(pk0);
        float4 k1 = unpack_e4m3fn_x4(pk1);
        float qk = simd_sum(dot(q0, k0) + dot(q1, k1)) * (attn_scale * k_sc);

        float m_new = max(m_i, qk);
        float exp_old = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float exp_new = exp(qk - m_new);
        l_i = l_i * exp_old + exp_new;
        m_i = m_new;

        uint32_t pv0 = *(device const uint32_t*)(v_page + kv_base + d0);
        uint32_t pv1 = *(device const uint32_t*)(v_page + kv_base + d1);
        float exp_v = exp_new * v_sc;
        o0 = o0 * exp_old + unpack_e4m3fn_x4(pv0) * exp_v;
        o1 = o1 * exp_old + unpack_e4m3fn_x4(pv1) * exp_v;
    }
}

kernel void qsa_sparse_flash_split_f32(
    device const bfloat* q_ready [[buffer(0)]],        // [M, 16, 256]
    device const QsaPageEntry* page_table [[buffer(1)]],
    device const uint32_t* selected_blocks [[buffer(2)]],
    device const QsaTopKState* topk_state [[buffer(3)]],
    device float* split_m [[buffer(4)]],               // [16, 8]
    device float* split_l [[buffer(5)]],               // [16, 8]
    device float* split_o [[buffer(6)]],               // [16, 8, 256]
    constant QsaFlashParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],       // (qh, split)
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint qh = tgid.x;
    const uint split = tgid.y;
    if (qh >= p.num_q_heads || split >= p.num_splits) return;

    const uint kv_groups = p.num_q_heads / p.num_kv_heads; // 8
    const uint kh = qh / kv_groups;

    // 32 lanes x 8 dims (2 x float4) = 256 dims in registers!
    device const bfloat* qp = q_ready + ((uint64_t)p.query_idx * p.num_q_heads + qh) * p.head_dim;
    const uint d0 = simd_lane * 4;
    const uint d1 = 128 + simd_lane * 4;
    const float4 q0 = float4(*(device const bfloat4*)(qp + d0));
    const float4 q1 = float4(*(device const bfloat4*)(qp + d1));

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;

    const uint sel_count = topk_state->selected_count;
    for (uint idx = split; idx < sel_count; idx += p.num_splits) {
        uint b = selected_blocks[idx];
        uint32_t base_pos = b * p.block_size;
        uint page_idx = base_pos / p.page_tokens;
        uint in_page0 = base_pos % p.page_tokens;

        for (uint j = 0; j < p.block_size; ++j) {
            uint32_t kv_pos = base_pos + j;
            if (kv_pos > p.query_pos) break;
            qsa_flash_kv_step(page_table, page_idx, in_page0 + j, p.num_kv_heads, kh, p.head_dim,
                              d0, d1, p.attn_scale, p.kv_is_fp8, q0, q1, o0, o1, m_i, l_i);
        }
    }

    // Split 0 also includes the unfinished tail [complete_blocks * 4 .. query_pos]
    if (split == 0) {
        uint32_t tail_start = p.complete_blocks * p.block_size;
        for (uint32_t kv_pos = tail_start; kv_pos <= p.query_pos; ++kv_pos) {
            uint page_idx = kv_pos / p.page_tokens;
            uint in_page  = kv_pos % p.page_tokens;
            qsa_flash_kv_step(page_table, page_idx, in_page, p.num_kv_heads, kh, p.head_dim,
                              d0, d1, p.attn_scale, p.kv_is_fp8, q0, q1, o0, o1, m_i, l_i);
        }
    }

    const uint split_idx = qh * p.num_splits + split;
    if (simd_lane == 0) {
        split_m[split_idx] = m_i;
        split_l[split_idx] = l_i;
    }
    device float* o_dst = split_o + (uint64_t)split_idx * p.head_dim;
    *(device float4*)(o_dst + d0) = o0;
    *(device float4*)(o_dst + d1) = o1;
}

kernel void qsa_sparse_flash_reduce_gate_bf16(
    device const float* split_m [[buffer(0)]],      // [16, 8]
    device const float* split_l [[buffer(1)]],      // [16, 8]
    device const float* split_o [[buffer(2)]],      // [16, 8, 256]
    device const bfloat* q_proj_out [[buffer(3)]],  // [M, 16, 512] (second 256 = output gate)
    device bfloat* attn_out [[buffer(4)]],          // [M, 4096]
    constant QsaFlashParams& p [[buffer(5)]],
    uint qh [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]]
) {
    if (qh >= p.num_q_heads || d >= p.head_dim) return;

    float m_max = -INFINITY;
    for (uint s = 0; s < p.num_splits; ++s) {
        float ms = split_m[qh * p.num_splits + s];
        if (split_l[qh * p.num_splits + s] > 0.0f) {
            m_max = max(m_max, ms);
        }
    }

    float l_tot = 0.0f;
    float o_acc = 0.0f;
    if (m_max > -INFINITY) {
        for (uint s = 0; s < p.num_splits; ++s) {
            uint idx = qh * p.num_splits + s;
            float ls = split_l[idx];
            if (ls > 0.0f) {
                float w = exp(split_m[idx] - m_max);
                l_tot += ls * w;
                o_acc += split_o[(uint64_t)idx * p.head_dim + d] * w;
            }
        }
    }

    float o_val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    uint64_t gate_idx = ((uint64_t)p.query_idx * p.num_q_heads + qh) * (p.head_dim * 2ULL) + p.head_dim + d;
    float gate = sigmoid_f32(float(q_proj_out[gate_idx]));
    attn_out[((uint64_t)p.query_idx * p.num_q_heads + qh) * p.head_dim + d] = bfloat(o_val * gate);
}

// =============================================================================
// 6. Batched Prefill QSA Kernels (1M-Context Scaling, Zero Per-Query Host Loop)
//    - qsa_indexer_score_batched_f32: 64x32 simdgroup_matrix over (Mq x nb_max)
//    - qsa_top512_batched_u32: 1 TG per query, in-TG 4-pass radix select + emit
//    - qsa_sparse_flash_{split,reduce_gate}_batched_*: grid.z/y = Mq
// =============================================================================

kernel void qsa_indexer_score_batched_f32(
    device const bfloat* idx_q_ready [[buffer(0)]], // [M_chunk, 4, 128]
    device const QsaPageEntry* page_table [[buffer(1)]],
    device float* block_scores [[buffer(2)]],       // [Mq, scores_row_stride]
    constant QsaBatchedIndexerParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],    // (b_tile, m_tile)
    uint2 tid2 [[thread_position_in_threadgroup]],  // (0..127, 0)
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 8;

    const uint m0 = tgid.y * BM;
    const uint b0 = tgid.x * BN;
    if (m0 >= p.Mq || b0 >= p.nb_max) return;

    const uint m_end = min(m0 + BM, p.Mq);
    const uint cb_tile_max = (p.pos_offset + m_end) / p.block_size;
    if (b0 >= cb_tile_max) {
        // Entire block tile is strictly future for all queries in this m-tile
        return;
    }

    const uint tid = tid2.x; // 0..127
    // 13,824 B total (<16 KB -> 2 TGs/core):
    // - Ks[32 * 136] bf16 (8,704 B) loaded ONCE for all 4 Q heads (4x fewer k_pool reads!)
    // - Qs[64 * 40]  bf16 (5,120 B) reused as Cs[32 * 36] float (4,608 B) at end of each head
    threadgroup float smem[3456];
    threadgroup bfloat* Ks = (threadgroup bfloat*)smem; // 2,176 floats (8,704 B)
    threadgroup bfloat* Qs = Ks + BN * 136U;            // 1,280 floats (5,120 B)
    threadgroup float*  Cs = smem + 2176U;              // 1,152 floats (4,608 B <= 5,120 B)

    const uint sg_m = (simd_id >> 1) * 32U; // 0 or 32
    const uint sg_n = (simd_id & 1U) * 16U; // 0 or 16
    const uint blocks_per_page = p.page_tokens / p.block_size;
    const uint load_row = tid >> 2;         // 0..31
    const uint load_col = (tid & 3U) << 3;  // 0, 8, 16, 24

    // Load K_pool [32, 128] ONCE into Ks[32 * 136] for all 4 heads
    {
        uint gb = b0 + load_row;
        if (gb < p.nb_max) {
            uint page_idx = gb / blocks_per_page;
            uint in_page_b = gb % blocks_per_page;
            device const bfloat* kp_base = (device const bfloat*)page_table[page_idx].k_pool_addr
                + (uint64_t)in_page_b * p.idx_head_dim;
            for (uint k0 = 0; k0 < p.idx_head_dim; k0 += BK) {
                threadgroup bfloat* k_dst = Ks + load_row * 136U + k0 + load_col;
                if (k0 + load_col + 7U < p.idx_head_dim) {
                    *(threadgroup uint4*)k_dst = *(device const uint4*)(kp_base + k0 + load_col);
                } else {
                    for (uint c = 0; c < 8U; ++c) {
                        uint kc = k0 + load_col + c;
                        k_dst[c] = (kc < p.idx_head_dim) ? kp_base[kc] : bfloat(0.0f);
                    }
                }
            }
        } else {
            for (uint k0 = 0; k0 < p.idx_head_dim; k0 += BK) {
                *(threadgroup uint4*)(Ks + load_row * 136U + k0 + load_col) = uint4(0U);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Keep ReLU-accumulated scores across all heads in 16 registers/thread (zero Acc TG SRAM)
    float acc[16];
    for (uint r = 0; r < 16U; ++r) acc[r] = 0.0f;

    for (uint h = 0; h < p.idx_q_heads; ++h) {
        simdgroup_matrix<float, 8, 8> mc[4][2];
        for (uint i = 0; i < 4U; ++i) {
            for (uint j = 0; j < 2U; ++j) {
                mc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        for (uint k0 = 0; k0 < p.idx_head_dim; k0 += BK) {
            // Load Q tile [64, 32] (2 rows per thread: load_row and load_row + 32)
            for (uint half_r = 0; half_r < 2U; ++half_r) {
                uint lm = half_r * 32U + load_row;
                uint gm = m0 + lm;
                threadgroup bfloat* q_dst = Qs + lm * (BK + PAD) + load_col;
                if (gm < p.Mq && k0 + load_col + 7U < p.idx_head_dim) {
                    uint q_idx_g = p.q_idx_offset + gm;
                    device const bfloat* qp = idx_q_ready
                        + ((uint64_t)q_idx_g * p.idx_q_heads + h) * p.idx_head_dim
                        + k0 + load_col;
                    *(threadgroup uint4*)q_dst = *(device const uint4*)qp;
                } else {
                    for (uint c = 0; c < 8U; ++c) {
                        uint kc = k0 + load_col + c;
                        q_dst[c] = (gm < p.Mq && kc < p.idx_head_dim)
                            ? idx_q_ready[((uint64_t)(p.q_idx_offset + gm) * p.idx_q_heads + h) * p.idx_head_dim + kc]
                            : bfloat(0.0f);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < BK; ks += 8U) {
                simdgroup_matrix<bfloat, 8, 8> ma[4];
                simdgroup_matrix<bfloat, 8, 8> mb[2];
                for (uint i = 0; i < 4U; ++i) {
                    simdgroup_load(ma[i], Qs + (sg_m + i * 8U) * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), false);
                }
                for (uint j = 0; j < 2U; ++j) {
                    simdgroup_load(mb[j], Ks + (sg_n + j * 8U) * 136U + k0 + ks, 136U, ulong2(0, 0), true);
                }
                for (uint i = 0; i < 4U; ++i) {
                    for (uint j = 0; j < 2U; ++j) {
                        simdgroup_multiply_accumulate(mc[i][j], ma[i], mb[j], mc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Accumulate ReLU(mc) into registers in two 32-row halves using Cs (aliased over Qs)
        if (simd_id < 2U) {
            for (uint i = 0; i < 4U; ++i) {
                for (uint j = 0; j < 2U; ++j) {
                    simdgroup_store(mc[i][j], Cs + (i * 8U) * 36U + (sg_n + j * 8U), 36U, ulong2(0, 0), false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < 8U; ++c) {
            acc[c] += max(0.0f, Cs[load_row * 36U + load_col + c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id >= 2U) {
            for (uint i = 0; i < 4U; ++i) {
                for (uint j = 0; j < 2U; ++j) {
                    simdgroup_store(mc[i][j], Cs + (i * 8U) * 36U + (sg_n + j * 8U), 36U, ulong2(0, 0), false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < 8U; ++c) {
            acc[8U + c] += max(0.0f, Cs[load_row * 36U + load_col + c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint half_r = 0; half_r < 2U; ++half_r) {
        uint gm = m0 + half_r * 32U + load_row;
        if (gm < p.Mq) {
            uint32_t cb_m = (p.pos_offset + gm + 1U) / p.block_size;
            device float* dst = block_scores + (uint64_t)gm * p.scores_row_stride;
            for (uint c = 0; c < 8U; ++c) {
                uint gb = b0 + load_col + c;
                if (gb < p.nb_max) {
                    dst[gb] = (gb < cb_m) ? (acc[half_r * 8U + c] * p.scale) : 0.0f;
                }
            }
        }
    }
}

// Grid: (Mq, 1, 1), 256 threads/TG (1 TG per query row, in-TG 4-pass radix select)
kernel void qsa_top512_batched_u32(
    device const float* block_scores [[buffer(0)]], // [Mq, scores_row_stride]
    device uint32_t* selected_blocks [[buffer(1)]], // [Mq, target_k]
    device uint32_t* selected_counts [[buffer(2)]], // [Mq]
    constant QsaBatchedTopKParams& p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (m >= p.Mq) return;

    const uint32_t cb_m = (p.pos_offset + m + 1U) / p.block_size;
    device uint32_t* sel_row = selected_blocks + (uint64_t)m * p.target_k;

    if (cb_m <= p.target_k) {
        for (uint b = tid; b < cb_m; b += 256) {
            sel_row[b] = b;
        }
        if (tid == 0) selected_counts[m] = cb_m;
        return;
    }

    threadgroup atomic_uint local_hist[256];
    threadgroup uint sg_totals[8];
    threadgroup uint32_t sh_prefix;
    threadgroup uint32_t sh_rem;
    threadgroup atomic_uint sh_emit;
    threadgroup atomic_uint sh_tie;

    if (tid == 0) {
        sh_prefix = 0;
        sh_rem = p.target_k;
        atomic_store_explicit(&sh_emit, 0U, memory_order_relaxed);
        atomic_store_explicit(&sh_tie, 0U, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* row = block_scores + (uint64_t)m * p.scores_row_stride;
    const uint shifts[4]      = {23U, 15U, 7U, 0U};
    const uint bmasks[4]      = {0xFFU, 0xFFU, 0xFFU, 0x7FU};
    const uint umasks[4]      = {0x00000000U, 0xFF800000U, 0xFFFF8000U, 0xFFFFFF80U};

    for (uint pass = 0; pass < 4; ++pass) {
        atomic_store_explicit(&local_hist[tid], 0U, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t prefix = sh_prefix;
        const uint32_t shift  = shifts[pass];
        const uint32_t bmask  = bmasks[pass];
        const uint32_t umask  = umasks[pass];

        for (uint b = tid; b < cb_m; b += 256) {
            uint32_t bits = as_type<uint32_t>(max(0.0f, row[b]));
            if ((bits & umask) == prefix) {
                uint32_t bucket = (bits >> shift) & bmask;
                atomic_fetch_add_explicit(&local_hist[bucket], 1U, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bucket = 255U - tid;
        uint c = atomic_load_explicit(&local_hist[bucket], memory_order_relaxed);
        uint sg_prefix = simd_prefix_exclusive_sum(c);
        if (simd_lane == 31) sg_totals[simd_id] = sg_prefix + c;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0) {
            uint v = (simd_lane < 8) ? sg_totals[simd_lane] : 0U;
            uint p_sg = simd_prefix_exclusive_sum(v);
            if (simd_lane < 8) sg_totals[simd_lane] = p_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint above = sg_prefix + sg_totals[simd_id];
        const uint rem = sh_rem;
        if (above < rem && (above + c) >= rem) {
            sh_prefix = prefix | (bucket << shift);
            sh_rem = rem - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t threshold  = sh_prefix;
    const uint32_t tie_budget = sh_rem;
    for (uint b = tid; b < cb_m; b += 256) {
        uint32_t bits = as_type<uint32_t>(max(0.0f, row[b]));
        if (bits > threshold) {
            uint slot = atomic_fetch_add_explicit(&sh_emit, 1U, memory_order_relaxed);
            if (slot < p.target_k) sel_row[slot] = b;
        } else if (bits == threshold) {
            uint t_slot = atomic_fetch_add_explicit(&sh_tie, 1U, memory_order_relaxed);
            if (t_slot < tie_budget) {
                uint slot = atomic_fetch_add_explicit(&sh_emit, 1U, memory_order_relaxed);
                if (slot < p.target_k) sel_row[slot] = b;
            }
        }
    }
    if (tid == 0) selected_counts[m] = p.target_k;
}

// Grid: (num_q_heads=16, num_splits=8, Mq), 32 threads/TG (1 SG)
kernel void qsa_sparse_flash_split_batched_f32(
    device const bfloat* q_ready [[buffer(0)]],          // [M_chunk, 16, 256]
    device const QsaPageEntry* page_table [[buffer(1)]],
    device const uint32_t* selected_blocks [[buffer(2)]],// [Mq, target_k]
    device const uint32_t* selected_counts [[buffer(3)]],// [Mq]
    device float* split_m [[buffer(4)]],                 // [Mq, 16, 8]
    device float* split_l [[buffer(5)]],                 // [Mq, 16, 8]
    device float* split_o [[buffer(6)]],                 // [Mq, 16, 8, 256]
    constant QsaBatchedFlashParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],         // (qh, split, m)
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint qh = tgid.x;
    const uint split = tgid.y;
    const uint m = tgid.z;
    if (qh >= p.num_q_heads || split >= p.num_splits || m >= p.Mq) return;

    const uint32_t query_pos = p.pos_offset + m;
    const uint32_t complete_blocks = (query_pos + 1U) / p.block_size;
    const uint32_t query_idx = p.query_base_idx + m;
    const uint kv_groups = p.num_q_heads / p.num_kv_heads; // 8
    const uint kh = qh / kv_groups;

    device const bfloat* qp = q_ready + ((uint64_t)query_idx * p.num_q_heads + qh) * p.head_dim;
    const uint d0 = simd_lane * 4;
    const uint d1 = 128 + simd_lane * 4;
    const float4 q0 = float4(*(device const bfloat4*)(qp + d0));
    const float4 q1 = float4(*(device const bfloat4*)(qp + d1));

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;

    device const uint32_t* sel_row = selected_blocks + (uint64_t)m * p.target_k;
    const uint sel_count = selected_counts[m];
    for (uint idx = split; idx < sel_count; idx += p.num_splits) {
        uint b = sel_row[idx];
        uint32_t base_pos = b * p.block_size;
        uint page_idx = base_pos / p.page_tokens;
        uint in_page0 = base_pos % p.page_tokens;

        for (uint j = 0; j < p.block_size; ++j) {
            uint32_t kv_pos = base_pos + j;
            if (kv_pos > query_pos) break;
            qsa_flash_kv_step(page_table, page_idx, in_page0 + j, p.num_kv_heads, kh, p.head_dim,
                              d0, d1, p.attn_scale, p.kv_is_fp8, q0, q1, o0, o1, m_i, l_i);
        }
    }

    if (split == 0) {
        uint32_t tail_start = complete_blocks * p.block_size;
        for (uint32_t kv_pos = tail_start; kv_pos <= query_pos; ++kv_pos) {
            uint page_idx = kv_pos / p.page_tokens;
            uint in_page  = kv_pos % p.page_tokens;
            qsa_flash_kv_step(page_table, page_idx, in_page, p.num_kv_heads, kh, p.head_dim,
                              d0, d1, p.attn_scale, p.kv_is_fp8, q0, q1, o0, o1, m_i, l_i);
        }
    }

    const uint64_t split_idx = ((uint64_t)m * p.num_q_heads + qh) * p.num_splits + split;
    if (simd_lane == 0) {
        split_m[split_idx] = m_i;
        split_l[split_idx] = l_i;
    }
    device float* o_dst = split_o + split_idx * p.head_dim;
    *(device float4*)(o_dst + d0) = o0;
    *(device float4*)(o_dst + d1) = o1;
}

// Grid: (num_q_heads=16, Mq, 1), 256 threads/TG
kernel void qsa_sparse_flash_reduce_gate_batched_bf16(
    device const float* split_m [[buffer(0)]],      // [Mq, 16, 8]
    device const float* split_l [[buffer(1)]],      // [Mq, 16, 8]
    device const float* split_o [[buffer(2)]],      // [Mq, 16, 8, 256]
    device const bfloat* q_proj_out [[buffer(3)]],  // [M_chunk, 16, 512]
    device bfloat* attn_out [[buffer(4)]],          // [M_chunk, 4096]
    constant QsaBatchedFlashParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],    // (qh, m)
    uint2 tid2 [[thread_position_in_threadgroup]]   // (d, 0)
) {
    const uint qh = tgid.x;
    const uint m  = tgid.y;
    const uint d  = tid2.x;
    if (qh >= p.num_q_heads || m >= p.Mq || d >= p.head_dim) return;

    const uint64_t base_split = ((uint64_t)m * p.num_q_heads + qh) * p.num_splits;
    float m_max = -INFINITY;
    for (uint s = 0; s < p.num_splits; ++s) {
        if (split_l[base_split + s] > 0.0f) {
            m_max = max(m_max, split_m[base_split + s]);
        }
    }

    float l_tot = 0.0f;
    float o_acc = 0.0f;
    if (m_max > -INFINITY) {
        for (uint s = 0; s < p.num_splits; ++s) {
            uint64_t idx = base_split + s;
            float ls = split_l[idx];
            if (ls > 0.0f) {
                float w = exp(split_m[idx] - m_max);
                l_tot += ls * w;
                o_acc += split_o[idx * p.head_dim + d] * w;
            }
        }
    }

    float o_val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    const uint32_t query_idx = p.query_base_idx + m;
    uint64_t gate_idx = ((uint64_t)query_idx * p.num_q_heads + qh) * (p.head_dim * 2ULL) + p.head_dim + d;
    float gate = sigmoid_f32(float(q_proj_out[gate_idx]));
    attn_out[((uint64_t)query_idx * p.num_q_heads + qh) * p.head_dim + d] = bfloat(o_val * gate);
}
