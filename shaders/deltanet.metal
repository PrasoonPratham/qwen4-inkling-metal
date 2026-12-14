#include "common.metal"

// =============================================================================
// 1. Causal Depthwise Conv1D + SiLU (kernel=4, no bias, state=[3, 8192])
// =============================================================================

kernel void deltanet_conv1d_decode_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* mixed_qkv [[buffer(1)]], // [8192]
    device bfloat* conv_state [[buffer(2)]],      // [3, 8192]
    device bfloat* conv_out [[buffer(3)]],        // [8192]
    constant DeltaConvParams& p [[buffer(4)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.conv_dim) return;

    const uint r0 = p.ring_pos % 3U;
    const uint r1 = (p.ring_pos + 1U) % 3U;
    const uint r2 = (p.ring_pos + 2U) % 3U;

    float x0 = float(conv_state[(uint64_t)r0 * p.conv_dim + d]);
    float x1 = float(conv_state[(uint64_t)r1 * p.conv_dim + d]);
    float x2 = float(conv_state[(uint64_t)r2 * p.conv_dim + d]);
    float x3 = float(mixed_qkv[d]);

    device const uchar* wp = w_base + p.w_offset + (uint64_t)d * 8ULL;
    float w0 = read_bf16_elem(wp, 0);
    float w1 = read_bf16_elem(wp, 1);
    float w2 = read_bf16_elem(wp, 2);
    float w3 = read_bf16_elem(wp, 3);

    conv_state[(uint64_t)r0 * p.conv_dim + d] = bfloat(x3);
    conv_out[d] = bfloat(silu_f32(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3));
}

kernel void deltanet_conv1d_verify_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* mixed_qkv [[buffer(1)]], // [M, 8192]
    device bfloat* conv_state [[buffer(2)]],      // [3, 8192]
    device bfloat* conv_out [[buffer(3)]],        // [M, 8192]
    device bfloat* conv_ckpts [[buffer(4)]],      // [M, 3, 8192] (optional when save_ckpt != 0)
    constant DeltaConvParams& p [[buffer(5)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.conv_dim) return;

    device const uchar* wp = w_base + p.w_offset + (uint64_t)d * 8ULL;
    float w0 = read_bf16_elem(wp, 0);
    float w1 = read_bf16_elem(wp, 1);
    float w2 = read_bf16_elem(wp, 2);
    float w3 = read_bf16_elem(wp, 3);

    float s0 = float(conv_state[0 * p.conv_dim + d]);
    float s1 = float(conv_state[1 * p.conv_dim + d]);
    float s2 = float(conv_state[2 * p.conv_dim + d]);
    uint rpos = p.ring_pos % 3U;

    for (uint m = 0; m < p.M; ++m) {
        float x0 = (rpos == 0) ? s0 : ((rpos == 1) ? s1 : s2);
        float x1 = (rpos == 0) ? s1 : ((rpos == 1) ? s2 : s0);
        float x2 = (rpos == 0) ? s2 : ((rpos == 1) ? s0 : s1);
        uint64_t idx = (uint64_t)m * p.conv_dim + d;
        float x3 = float(mixed_qkv[idx]);

        conv_out[idx] = bfloat(silu_f32(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3));

        if (rpos == 0) s0 = x3;
        else if (rpos == 1) s1 = x3;
        else s2 = x3;
        rpos = (rpos + 1U) % 3U;

        if (p.save_ckpt != 0 && m + 1 < p.M) {
            uint64_t ck_base = (uint64_t)m * 3ULL * p.conv_dim;
            conv_ckpts[ck_base + 0ULL * p.conv_dim + d] = bfloat(s0);
            conv_ckpts[ck_base + 1ULL * p.conv_dim + d] = bfloat(s1);
            conv_ckpts[ck_base + 2ULL * p.conv_dim + d] = bfloat(s2);
        }
    }

    conv_state[0 * p.conv_dim + d] = bfloat(s0);
    conv_state[1 * p.conv_dim + d] = bfloat(s1);
    conv_state[2 * p.conv_dim + d] = bfloat(s2);
}

kernel void deltanet_conv1d_prefill_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* mixed_qkv [[buffer(1)]], // [M, 8192]
    device bfloat* conv_state [[buffer(2)]],      // [3, 8192]
    device bfloat* conv_out [[buffer(3)]],        // [M, 8192]
    constant DeltaConvParams& p [[buffer(4)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.conv_dim) return;

    device const uchar* wp = w_base + p.w_offset + (uint64_t)d * 8ULL;
    float w0 = read_bf16_elem(wp, 0);
    float w1 = read_bf16_elem(wp, 1);
    float w2 = read_bf16_elem(wp, 2);
    float w3 = read_bf16_elem(wp, 3);

    float ring[3] = {
        float(conv_state[0 * p.conv_dim + d]),
        float(conv_state[1 * p.conv_dim + d]),
        float(conv_state[2 * p.conv_dim + d])
    };
    uint rpos = p.ring_pos % 3U;

    for (uint m = 0; m < p.M; ++m) {
        uint r0 = rpos;
        uint r1 = (rpos + 1U) % 3U;
        uint r2 = (rpos + 2U) % 3U;
        uint64_t idx = (uint64_t)m * p.conv_dim + d;
        float cur = float(mixed_qkv[idx]);
        conv_out[idx] = bfloat(silu_f32(w0 * ring[r0] + w1 * ring[r1] + w2 * ring[r2] + w3 * cur));
        ring[r0] = cur;
        rpos = r1;
    }

    conv_state[0 * p.conv_dim + d] = bfloat(ring[0]);
    conv_state[1 * p.conv_dim + d] = bfloat(ring[1]);
    conv_state[2 * p.conv_dim + d] = bfloat(ring[2]);
}

// =============================================================================
// 2. Decode (M=1) & Verify (M=2..8) Recurrent State Update in Registers
//    State S: [num_v_heads=32, head_dim=128 (dv), head_dim=128 (dk)] FP32
//    Grid: (4, 32, 1) = 128 TGs of 128 threads (4 SGs, 8 dv rows/SG, float4 dk)
// =============================================================================

static inline void deltanet_prepare_qk_step(
    device const uchar* w_base,
    device const uchar* w_dt_base,
    device const bfloat* conv_qkv_row, // [8192]
    device const bfloat* a_row,        // [32]
    device const bfloat* b_row,        // [32]
    constant DeltaStateParams& p,
    uint vh,
    uint tid,                          // 0..127
    uint simd_lane,
    uint simd_id,
    threadgroup float* q_sh,           // [128]
    threadgroup float* k_sh,           // [128]
    threadgroup float* sg_q,           // [4]
    threadgroup float* sg_k,           // [4]
    threadgroup float* scalars         // [2]: decay, beta
) {
    const uint kh = vh >> 1; // GVA 2x repeat_interleave
    const uint key_dim = p.num_k_heads * p.head_dim; // 2048
    float q_raw = float(conv_qkv_row[kh * p.head_dim + tid]);
    float k_raw = float(conv_qkv_row[key_dim + kh * p.head_dim + tid]);

    float qs = simd_sum(q_raw * q_raw);
    float ks = simd_sum(k_raw * k_raw);
    if (simd_lane == 0) {
        sg_q[simd_id] = qs;
        sg_k[simd_id] = ks;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && simd_lane == 0) {
        float q_tot = sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3];
        float k_tot = sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3];
        sg_q[0] = rsqrt(q_tot + p.eps) * rsqrt(float(p.head_dim));
        sg_k[0] = rsqrt(k_tot + p.eps);

        float a_log_v = read_bf16_elem(w_base + p.a_log_offset, vh);
        float dt_b_v  = read_bf16_elem(w_dt_base + p.dt_bias_offset, vh);
        float g = -exp(a_log_v) * softplus_f32(float(a_row[vh]) + dt_b_v);
        scalars[0] = exp(g);
        scalars[1] = sigmoid_f32(float(b_row[vh]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    q_sh[tid] = q_raw * sg_q[0];
    k_sh[tid] = k_raw * sg_k[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void deltanet_state_decode_f32(
    device const uchar* w_base [[buffer(0)]],    // shard for A_log
    device const bfloat* conv_qkv [[buffer(1)]], // [8192]
    device const bfloat* a [[buffer(2)]],        // [32]
    device const bfloat* b [[buffer(3)]],        // [32]
    device float* S [[buffer(4)]],               // [32, 128, 128]
    device float* o_tmp [[buffer(5)]],           // [32, 128]
    constant DeltaStateParams& p [[buffer(6)]],
    device const uchar* w_dt_base [[buffer(7)]], // shard for dt_bias
    uint2 tgid [[threadgroup_position_in_grid]], // (dv_tile 0..3, vh 0..31)
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint dv_tile = tgid.x;
    const uint vh = tgid.y;
    if (vh >= p.num_v_heads) return;

    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];
    threadgroup float scalars[2];

    deltanet_prepare_qk_step(w_base, w_dt_base, conv_qkv, a, b, p, vh, tid2.x, simd_lane, simd_id, q_sh, k_sh, sg_q, sg_k, scalars);

    const float decay = scalars[0];
    const float beta  = scalars[1];
    const uint dk4_idx = simd_lane; // 0..31 -> dk = simd_lane * 4
    const float4 k4 = *(threadgroup const float4*)(k_sh + dk4_idx * 4);
    const float4 q4 = *(threadgroup const float4*)(q_sh + dk4_idx * 4);

    const uint v_offset = p.num_k_heads * p.head_dim * 2U; // 4096
    const uint dv_base = dv_tile * 32U + simd_id * 8U;
    const uint64_t S_head_base = (uint64_t)vh * p.head_dim * p.head_dim;

    float4 s_reg[8];
    float v_reg[8];
    for (uint r = 0; r < 8; ++r) {
        uint dv = dv_base + r;
        s_reg[r] = ((device const float4*)(S + S_head_base + (uint64_t)dv * p.head_dim))[dk4_idx] * decay;
        v_reg[r] = float(conv_qkv[v_offset + vh * p.head_dim + dv]);
    }
    for (uint r = 0; r < 8; ++r) {
        uint dv = dv_base + r;
        float m_dv = simd_sum(dot(s_reg[r], k4));
        float delta_dv = beta * (v_reg[r] - m_dv);
        float4 s_new = s_reg[r] + k4 * delta_dv;
        ((device float4*)(S + S_head_base + (uint64_t)dv * p.head_dim))[dk4_idx] = s_new;
        float o_dv = simd_sum(dot(s_new, q4));
        if (simd_lane == 0) {
            o_tmp[(uint64_t)vh * p.head_dim + dv] = o_dv;
        }
    }
}

// Batched verify (M = 2..8): keeps S[dv, dk] in registers across all M tokens,
// optionally writing S_ckpts[m] after step m < M-1 for zero-recompute rollback!
kernel void deltanet_state_verify_f32(
    device const uchar* w_base [[buffer(0)]],    // shard for A_log
    device const bfloat* conv_qkv [[buffer(1)]], // [M, 8192]
    device const bfloat* a [[buffer(2)]],        // [M, 32]
    device const bfloat* b [[buffer(3)]],        // [M, 32]
    device float* S [[buffer(4)]],               // [32, 128, 128]
    device float* o_tmp [[buffer(5)]],           // [M, 32, 128]
    device float* S_ckpts [[buffer(6)]],         // [M, 32, 128, 128] (optional when save_ckpt != 0)
    constant DeltaStateParams& p [[buffer(7)]],
    device const uchar* w_dt_base [[buffer(8)]], // shard for dt_bias
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint dv_tile = tgid.x;
    const uint vh = tgid.y;
    if (vh >= p.num_v_heads) return;

    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];
    threadgroup float scalars[2];

    const uint dk4_idx = simd_lane;
    const uint dv_base = dv_tile * 32U + simd_id * 8U;
    const uint64_t S_head_stride = (uint64_t)p.head_dim * p.head_dim;
    const uint64_t S_head_base = (uint64_t)vh * S_head_stride;
    const uint64_t S_layer_stride = (uint64_t)p.num_v_heads * S_head_stride;
    const uint conv_stride = p.num_k_heads * p.head_dim * 2U + p.num_v_heads * p.head_dim; // 8192
    const uint v_offset = p.num_k_heads * p.head_dim * 2U; // 4096

    float4 s_reg[8];
    for (uint r = 0; r < 8; ++r) {
        uint dv = dv_base + r;
        device const float4* s_row = (device const float4*)(S + S_head_base + (uint64_t)dv * p.head_dim);
        s_reg[r] = s_row[dk4_idx];
    }

    for (uint m = 0; m < p.M; ++m) {
        device const bfloat* cq_row = conv_qkv + (uint64_t)m * conv_stride;
        device const bfloat* a_row  = a + (uint64_t)m * p.num_v_heads;
        device const bfloat* b_row  = b + (uint64_t)m * p.num_v_heads;

        deltanet_prepare_qk_step(w_base, w_dt_base, cq_row, a_row, b_row, p, vh, tid2.x, simd_lane, simd_id, q_sh, k_sh, sg_q, sg_k, scalars);

        const float decay = scalars[0];
        const float beta  = scalars[1];
        const float4 k4 = *(threadgroup const float4*)(k_sh + dk4_idx * 4);
        const float4 q4 = *(threadgroup const float4*)(q_sh + dk4_idx * 4);

        for (uint r = 0; r < 8; ++r) {
            uint dv = dv_base + r;
            float4 s4 = s_reg[r] * decay;
            float m_dv = simd_sum(dot(s4, k4));
            float v_dv = float(cq_row[v_offset + vh * p.head_dim + dv]);
            float delta_dv = beta * (v_dv - m_dv);
            s4 += k4 * delta_dv;
            s_reg[r] = s4;
            float o_dv = simd_sum(dot(s4, q4));
            if (simd_lane == 0) {
                o_tmp[((uint64_t)m * p.num_v_heads + vh) * p.head_dim + dv] = o_dv;
            }
        }

        if (p.save_ckpt != 0 && m + 1 < p.M) {
            uint64_t ck_head_base = (uint64_t)m * S_layer_stride + S_head_base;
            for (uint r = 0; r < 8; ++r) {
                uint dv = dv_base + r;
                device float4* ck_row = (device float4*)(S_ckpts + ck_head_base + (uint64_t)dv * p.head_dim);
                ck_row[dk4_idx] = s_reg[r];
            }
        }
    }

    for (uint r = 0; r < 8; ++r) {
        uint dv = dv_base + r;
        device float4* s_row = (device float4*)(S + S_head_base + (uint64_t)dv * p.head_dim);
        s_row[dk4_idx] = s_reg[r];
    }
}

// =============================================================================
// 3. RMSNormGated Output (uses w_norm directly, NOT 1 + w_norm!)
//    Grid: (num_v_heads=32, M, 1), 128 threads/TG (1 thread per dv=0..127)
// =============================================================================

kernel void deltanet_norm_gated_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const float* o_tmp [[buffer(1)]], // [M, 32, 128]
    device const bfloat* z [[buffer(2)]],    // [M, 32, 128]
    device bfloat* out [[buffer(3)]],        // [M, 4096]
    constant DeltaStateParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint vh = tgid.x;
    const uint m = tgid.y;
    const uint dv = tid2.x;
    if (m >= p.M || vh >= p.num_v_heads || dv >= p.head_dim) return;

    const uint64_t idx = ((uint64_t)m * p.num_v_heads + vh) * p.head_dim + dv;
    float x = o_tmp[idx];

    threadgroup float sg_sum[4];
    float ss = simd_sum(x * x);
    if (simd_lane == 0) sg_sum[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && simd_lane == 0) {
        float tot = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3];
        sg_sum[0] = rsqrt(tot / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_norm = read_bf16_elem(w_base + p.norm_w_offset, dv);
    float gate = sigmoid_f32(float(z[idx]));
    out[idx] = bfloat((x * sg_sum[0]) * w_norm * gate);
}

// =============================================================================
// 4. Chunkwise Parallel Prefill (chunk_size = 64, WY representation)
//    Stage A: deltanet_chunk_prepare_f32 -> U, W, q_norm, k_norm, gamma
//    Stage B: deltanet_chunk_recurrence_f32 -> updates S & writes o_tmp
// =============================================================================

kernel void deltanet_chunk_prepare_f32(
    device const uchar* w_base [[buffer(0)]],    // shard for A_log
    device const bfloat* conv_qkv [[buffer(1)]], // [M, 8192]
    device const bfloat* a [[buffer(2)]],        // [M, 32]
    device const bfloat* b [[buffer(3)]],        // [M, 32]
    device float* q_norm_buf [[buffer(4)]],      // [M, 32, 128]
    device float* k_norm_buf [[buffer(5)]],      // [M, 32, 128]
    device float* u_buf [[buffer(6)]],           // [M, 32, 128]
    device float* w_buf [[buffer(7)]],           // [M, 32, 128]
    device float* gamma_buf [[buffer(8)]],       // [M, 32]
    constant DeltaStateParams& p [[buffer(9)]],
    device const uchar* w_dt_base [[buffer(10)]],// shard for dt_bias
    uint2 tgid [[threadgroup_position_in_grid]], // (chunk_idx, vh)
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint c_idx = tgid.x;
    const uint vh = tgid.y;
    const uint tid = tid2.x; // 0..127
    const uint t0 = c_idx * p.chunk_size;
    if (t0 >= p.M || vh >= p.num_v_heads) return;

    const uint C = min(p.chunk_size, p.M - t0); // <= 64
    const uint kh = vh >> 1;
    const uint key_dim = p.num_k_heads * p.head_dim; // 2048
    const uint v_offset = key_dim * 2U;              // 4096
    const uint conv_stride = v_offset + p.num_v_heads * p.head_dim; // 8192

    threadgroup float A_sh[64 * 64]; // 16 KB (K^T tile -> L -> L_inv)
    threadgroup float B_sh[64 * 36]; // 9.2 KB (staging for L_inv @ (beta*V/K))
    threadgroup float gamma_sh[64];
    threadgroup float beta_sh[64];
    threadgroup float sg0_end;

    const float a_log_v = read_bf16_elem(w_base + p.a_log_offset, vh);
    const float dt_b_v  = read_bf16_elem(w_dt_base + p.dt_bias_offset, vh);
    const float exp_alog = exp(a_log_v);
    const float q_head_scale = rsqrt(float(p.head_dim));

    // Compute beta & causal gamma prefix-sum in registers across lanes 0..63 (1 barrier)
    float g_step = 0.0f;
    if (tid < C) {
        uint t = t0 + tid;
        float av = float(a[(uint64_t)t * p.num_v_heads + vh]);
        float bv = float(b[(uint64_t)t * p.num_v_heads + vh]);
        beta_sh[tid] = sigmoid_f32(bv);
        g_step = -exp_alog * softplus_f32(av + dt_b_v);
    }
    float g_psum = simd_prefix_inclusive_sum(g_step);
    if (simd_id == 0 && simd_lane == 31) {
        sg0_end = g_psum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 1) {
        g_psum += sg0_end;
    }
    if (tid < C) {
        gamma_sh[tid] = g_psum;
        gamma_buf[(uint64_t)(t0 + tid) * p.num_v_heads + vh] = g_psum;
    }

    // L2-normalize Q (with 1/sqrt(head_dim)) and K in parallel: 4 SGs process 4 tokens at once, 0 barriers!
    const uint d0 = simd_lane * 4U;
    for (uint i = simd_id; i < C; i += 4) {
        uint t = t0 + i;
        device const bfloat* cq_row = conv_qkv + (uint64_t)t * conv_stride;
        device const bfloat* qp = cq_row + kh * p.head_dim + d0;
        device const bfloat* kp = cq_row + key_dim + kh * p.head_dim + d0;
        float4 qr4 = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
        float4 kr4 = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
        float q_inv = rsqrt(simd_sum(dot(qr4, qr4)) + p.eps) * q_head_scale;
        float k_inv = rsqrt(simd_sum(dot(kr4, kr4)) + p.eps);
        uint64_t out_base = ((uint64_t)t * p.num_v_heads + vh) * p.head_dim + d0;
        *(device float4*)(q_norm_buf + out_base) = qr4 * q_inv;
        *(device float4*)(k_norm_buf + out_base) = kr4 * k_inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // Compute K_norm @ K_norm^T [64, 64] via FP32 MMA in 2 passes (k0 = 0, 64)
    const uint sg_m = (simd_id >> 1) * 32U;
    const uint sg_n = (simd_id & 1U) * 32U;
    simdgroup_matrix<float, 8, 8> kk[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            kk[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    const uint k_load_row = tid >> 4;          // 0..7
    const uint k_load_col4 = (tid & 15U) << 2; // 0,4..60
    for (uint k0 = 0; k0 < p.head_dim; k0 += 64) {
        for (uint r = k_load_row; r < 64; r += 8) {
            float4 kv = (r < C && k0 + k_load_col4 < p.head_dim)
                ? *(device const float4*)(k_norm_buf + ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + k0 + k_load_col4)
                : float4(0.0f);
            *(threadgroup float4*)(A_sh + r * 64 + k_load_col4) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64; ks += 8) {
            simdgroup_matrix<float, 8, 8> ma[4], mb[4];
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], A_sh + (sg_m + i * 8U) * 64 + ks, 64, ulong2(0, 0), false);
            }
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(mb[j], A_sh + (sg_n + j * 8U) * 64 + ks, 64, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(kk[i][j], ma[i], mb[j], kk[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(kk[i][j], A_sh + (sg_m + i * 8U) * 64 + (sg_n + j * 8U), 64, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fill strict lower triangular A_sh[i, j] = (beta[i] * dot(k[i], k[j])) * exp(gamma[i] - gamma[j]) for i > j
    // Keep diagonal = 1.0f for all 0..63 so block inversion stays non-singular when C < 64.
    for (uint idx = tid; idx < 64U * 64U; idx += 128) {
        uint i = idx >> 6;
        uint j = idx & 63U;
        if (i < C && j < C && i > j) {
            A_sh[idx] = (beta_sh[i] * A_sh[idx]) * exp(gamma_sh[i] - gamma_sh[j]);
        } else {
            A_sh[idx] = (i == j) ? 1.0f : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Invert 64x64 unit lower-triangular L in-place in A_sh via 4-SG block inversion (5 barriers vs 126):
    // Step 3a: 4 SGs invert the 4 diagonal 16x16 blocks in parallel using lockstep SG barriers.
    {
        const uint b_off = simd_id * 16U;
        for (uint r = 1U; r < 16U; ++r) {
            float val = 0.0f;
            if (simd_lane < r) {
                float sum = 0.0f;
                for (uint m = simd_lane; m < r; ++m) {
                    sum += A_sh[(b_off + r) * 64U + (b_off + m)] * A_sh[(b_off + m) * 64U + (b_off + simd_lane)];
                }
                val = -sum;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_lane < r) {
                A_sh[(b_off + r) * 64U + (b_off + simd_lane)] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3b: Merge (D0, D1) and (D2, D3) into two 32x32 inverses: T = -D_{2h+1} @ L_{2h+1,2h} @ D_{2h}
    {
        const uint half_id = simd_id >> 1;      // 0 or 1
        const uint sub_r = (simd_id & 1U) * 8U; // 0 or 8
        const uint bo = half_id * 32U;          // 0 or 32

        simdgroup_matrix<float, 8, 8> x_mc[2];
        x_mc[0] = simdgroup_matrix<float, 8, 8>(0.0f);
        x_mc[1] = simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ks = 0; ks < 16U; ks += 8U) {
            simdgroup_matrix<float, 8, 8> ma, mb0, mb1;
            simdgroup_load(ma,  A_sh + (bo + 16U + sub_r) * 64U + bo + ks, 64, ulong2(0, 0), false);
            simdgroup_load(mb0, A_sh + (bo + ks) * 64U + bo + 0U, 64, ulong2(0, 0), false);
            simdgroup_load(mb1, A_sh + (bo + ks) * 64U + bo + 8U, 64, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(x_mc[0], ma, mb0, x_mc[0]);
            simdgroup_multiply_accumulate(x_mc[1], ma, mb1, x_mc[1]);
        }
        simdgroup_store(x_mc[0], B_sh + (half_id * 16U + sub_r) * 36U + 0U, 36, ulong2(0, 0), false);
        simdgroup_store(x_mc[1], B_sh + (half_id * 16U + sub_r) * 36U + 8U, 36, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> t_mc[2];
        t_mc[0] = simdgroup_matrix<float, 8, 8>(0.0f);
        t_mc[1] = simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ks = 0; ks < 16U; ks += 8U) {
            simdgroup_matrix<float, 8, 8> ma, mb0, mb1;
            simdgroup_load(ma,  A_sh + (bo + 16U + sub_r) * 64U + (bo + 16U + ks), 64, ulong2(0, 0), false);
            simdgroup_load(mb0, B_sh + (half_id * 16U + ks) * 36U + 0U, 36, ulong2(0, 0), false);
            simdgroup_load(mb1, B_sh + (half_id * 16U + ks) * 36U + 8U, 36, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(t_mc[0], ma, mb0, t_mc[0]);
            simdgroup_multiply_accumulate(t_mc[1], ma, mb1, t_mc[1]);
        }
        t_mc[0].thread_elements()[0] = -t_mc[0].thread_elements()[0];
        t_mc[0].thread_elements()[1] = -t_mc[0].thread_elements()[1];
        t_mc[1].thread_elements()[0] = -t_mc[1].thread_elements()[0];
        t_mc[1].thread_elements()[1] = -t_mc[1].thread_elements()[1];
        simdgroup_store(t_mc[0], A_sh + (bo + 16U + sub_r) * 64U + bo + 0U, 64, ulong2(0, 0), false);
        simdgroup_store(t_mc[1], A_sh + (bo + 16U + sub_r) * 64U + bo + 8U, 64, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3c: Merge top/bottom 32x32 inverses: T_bot = -I1 @ L_21 @ I0
    {
        const uint sg_m16 = (simd_id >> 1) * 16U;
        const uint sg_n16 = (simd_id & 1U) * 16U;
        simdgroup_matrix<float, 8, 8> x_mc[2][2];
        for (uint i = 0; i < 2U; ++i) {
            for (uint j = 0; j < 2U; ++j) x_mc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint ks = 0; ks < 32U; ks += 8U) {
            simdgroup_matrix<float, 8, 8> ma[2], mb[2];
            for (uint i = 0; i < 2U; ++i) simdgroup_load(ma[i], A_sh + (32U + sg_m16 + i * 8U) * 64U + ks, 64, ulong2(0, 0), false);
            for (uint j = 0; j < 2U; ++j) simdgroup_load(mb[j], A_sh + ks * 64U + (sg_n16 + j * 8U), 64, ulong2(0, 0), false);
            for (uint i = 0; i < 2U; ++i) {
                for (uint j = 0; j < 2U; ++j) simdgroup_multiply_accumulate(x_mc[i][j], ma[i], mb[j], x_mc[i][j]);
            }
        }
        for (uint i = 0; i < 2U; ++i) {
            for (uint j = 0; j < 2U; ++j) simdgroup_store(x_mc[i][j], B_sh + (sg_m16 + i * 8U) * 36U + (sg_n16 + j * 8U), 36, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> t_mc[2][2];
        for (uint i = 0; i < 2U; ++i) {
            for (uint j = 0; j < 2U; ++j) t_mc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint ks = 0; ks < 32U; ks += 8U) {
            simdgroup_matrix<float, 8, 8> ma[2], mb[2];
            for (uint i = 0; i < 2U; ++i) simdgroup_load(ma[i], A_sh + (32U + sg_m16 + i * 8U) * 64U + (32U + ks), 64, ulong2(0, 0), false);
            for (uint j = 0; j < 2U; ++j) simdgroup_load(mb[j], B_sh + ks * 36U + (sg_n16 + j * 8U), 36, ulong2(0, 0), false);
            for (uint i = 0; i < 2U; ++i) {
                for (uint j = 0; j < 2U; ++j) simdgroup_multiply_accumulate(t_mc[i][j], ma[i], mb[j], t_mc[i][j]);
            }
        }
        for (uint i = 0; i < 2U; ++i) {
            for (uint j = 0; j < 2U; ++j) {
                t_mc[i][j].thread_elements()[0] = -t_mc[i][j].thread_elements()[0];
                t_mc[i][j].thread_elements()[1] = -t_mc[i][j].thread_elements()[1];
                simdgroup_store(t_mc[i][j], A_sh + (32U + sg_m16 + i * 8U) * 64U + (sg_n16 + j * 8U), 64, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Solve U = L_inv @ (beta * v) and W = L_inv @ (beta * k * exp(gamma)) via FP32 MMA
    const uint b_row = tid >> 3;          // 0..15
    const uint b_col4 = (tid & 7U) << 2;  // 0,4..28
    const uint sg_m32 = (simd_id >> 1) * 32U;
    const uint sg_n16 = (simd_id & 1U) * 16U;
    for (uint dim0 = 0; dim0 < p.head_dim; dim0 += 32) {
        // U pass
        for (uint r = b_row; r < 64; r += 16) {
            float4 vv = float4(0.0f);
            if (r < C && dim0 + b_col4 < p.head_dim) {
                device const bfloat* vp = conv_qkv + (uint64_t)(t0 + r) * conv_stride + v_offset + vh * p.head_dim + dim0 + b_col4;
                vv = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3])) * beta_sh[r];
            }
            *(threadgroup float4*)(B_sh + r * 36 + b_col4) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> mc[4][2];
        for (uint i = 0; i < 4; ++i) {
            for (uint j = 0; j < 2; ++j) mc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint ks = 0; ks < 64; ks += 8) {
            simdgroup_matrix<float, 8, 8> ma[4], mb[2];
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], A_sh + (sg_m32 + i * 8U) * 64 + ks, 64, ulong2(0, 0), false);
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], B_sh + ks * 36 + (sg_n16 + j * 8U), 36, ulong2(0, 0), false);
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(mc[i][j], ma[i], mb[j], mc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4; ++i) {
            for (uint j = 0; j < 2; ++j) simdgroup_store(mc[i][j], B_sh + (sg_m32 + i * 8U) * 36 + (sg_n16 + j * 8U), 36, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = b_row; r < C; r += 16) {
            if (dim0 + b_col4 < p.head_dim) {
                *(device float4*)(u_buf + ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + dim0 + b_col4)
                    = *(threadgroup float4*)(B_sh + r * 36 + b_col4);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // W pass
        for (uint r = b_row; r < 64; r += 16) {
            float4 kv = float4(0.0f);
            if (r < C && dim0 + b_col4 < p.head_dim) {
                kv = *(device const float4*)(k_norm_buf + ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + dim0 + b_col4)
                    * (beta_sh[r] * exp(gamma_sh[r]));
            }
            *(threadgroup float4*)(B_sh + r * 36 + b_col4) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < 4; ++i) {
            for (uint j = 0; j < 2; ++j) mc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint ks = 0; ks < 64; ks += 8) {
            simdgroup_matrix<float, 8, 8> ma[4], mb[2];
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], A_sh + (sg_m32 + i * 8U) * 64 + ks, 64, ulong2(0, 0), false);
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], B_sh + ks * 36 + (sg_n16 + j * 8U), 36, ulong2(0, 0), false);
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(mc[i][j], ma[i], mb[j], mc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4; ++i) {
            for (uint j = 0; j < 2; ++j) simdgroup_store(mc[i][j], B_sh + (sg_m32 + i * 8U) * 36 + (sg_n16 + j * 8U), 36, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = b_row; r < C; r += 16) {
            if (dim0 + b_col4 < p.head_dim) {
                *(device float4*)(w_buf + ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + dim0 + b_col4)
                    = *(threadgroup float4*)(B_sh + r * 36 + b_col4);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grid: (4, num_v_heads=32, 1), 128 threads/TG (4 SGs x 8 dv rows/SG)
kernel void deltanet_chunk_recurrence_f32(
    device const float* q_norm_buf [[buffer(0)]], // [M, 32, 128]
    device const float* k_norm_buf [[buffer(1)]], // [M, 32, 128]
    device const float* u_buf [[buffer(2)]],      // [M, 32, 128]
    device const float* w_buf [[buffer(3)]],      // [M, 32, 128]
    device const float* gamma_buf [[buffer(4)]],  // [M, 32]
    device float* S [[buffer(5)]],                // [32, 128, 128]
    device float* o_tmp [[buffer(6)]],            // [M, 32, 128]
    constant DeltaStateParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint dv_tile = tgid.x;
    const uint vh = tgid.y;
    if (vh >= p.num_v_heads) return;

    const uint tid = tid2.x; // 0..127
    threadgroup float qk_sh[64 * 64];     // 16,384 B
    threadgroup float buf_a[64 * 36];     //  9,216 B
    threadgroup float buf_b[32 * 36];     //  4,608 B
    threadgroup float gamma_sh[64];       //    256 B

    const uint dv_base = dv_tile * 32U + simd_id * 8U;
    const uint64_t S_head_base = (uint64_t)vh * p.head_dim * p.head_dim;

    // Keep SG's [8, 128] slice of S in 16 FP32 MMA matrices (32 floats/thread)
    simdgroup_matrix<float, 8, 8> S_mat[16];
    for (uint k = 0; k < 16; ++k) {
        simdgroup_load(S_mat[k], S + S_head_base + (uint64_t)dv_base * p.head_dim + k * 8U, p.head_dim, ulong2(0, 0), false);
    }

    const uint row16 = tid >> 3;           // 0..15
    const uint col4_32 = (tid & 7U) << 2;  // 0,4..28
    const uint row8 = tid >> 4;            // 0..7
    const uint col4_64 = (tid & 15U) << 2; // 0,4..60
    const uint sg_m32 = (simd_id >> 1) * 32U;
    const uint sg_n32 = (simd_id & 1U) * 32U;
    const uint sg_m16 = simd_id * 16U;

    const uint num_chunks = (p.M + p.chunk_size - 1U) / p.chunk_size;
    for (uint c_idx = 0; c_idx < num_chunks; ++c_idx) {
        const uint t0 = c_idx * p.chunk_size;
        const uint C = min(p.chunk_size, p.M - t0);
        if (tid < C) {
            gamma_sh[tid] = gamma_buf[(uint64_t)(t0 + tid) * p.num_v_heads + vh];
        }
        const float gamma_end = gamma_buf[(uint64_t)(t0 + C - 1U) * p.num_v_heads + vh];

        // 1. Precompute causal QK^T * exp(gamma_i - gamma_j) into qk_sh via FP32 MMA
        //    Temporarily pack Q[64,32] in qk_sh[0..2047] and K[64,32] in qk_sh[2048..4095].
        simdgroup_matrix<float, 8, 8> qk_mc[4][4];
        for (uint i = 0; i < 4; ++i) {
            for (uint j = 0; j < 4; ++j) qk_mc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k0 = 0; k0 < p.head_dim; k0 += 32) {
            for (uint r = row16; r < 64; r += 16) {
                float4 qv = float4(0.0f);
        float4 kv = float4(0.0f);
                if (r < C && k0 + col4_32 < p.head_dim) {
                    uint64_t off = ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + k0 + col4_32;
                    qv = *(device const float4*)(q_norm_buf + off);
                    kv = *(device const float4*)(k_norm_buf + off);
                }
                *(threadgroup float4*)(qk_sh + r * 32 + col4_32) = qv;
                *(threadgroup float4*)(qk_sh + 2048 + r * 32 + col4_32) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 32; ks += 8) {
                simdgroup_matrix<float, 8, 8> ma[4], mb[4];
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], qk_sh + (sg_m32 + i * 8U) * 32 + ks, 32, ulong2(0, 0), false);
                for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], qk_sh + 2048 + (sg_n32 + j * 8U) * 32 + ks, 32, ulong2(0, 0), true);
                for (uint i = 0; i < 4; ++i) {
                    for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(qk_mc[i][j], ma[i], mb[j], qk_mc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0; i < 4; ++i) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(qk_mc[i][j], qk_sh + (sg_m32 + i * 8U) * 64 + (sg_n32 + j * 8U), 64, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 64U * 64U; idx += 128) {
            uint i = idx >> 6;
            uint j = idx & 63U;
            if (i < C && j <= i) {
                qk_sh[idx] *= exp(gamma_sh[i] - gamma_sh[j]);
            } else {
                qk_sh[idx] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute w_acc = W @ S^T and o_acc = (Q * exp(gamma)) @ S^T via FP32 MMA
        simdgroup_matrix<float, 8, 8> w_acc[2][4];
        simdgroup_matrix<float, 8, 8> o_acc[2][4];
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                w_acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
                o_acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        for (uint k0 = 0; k0 < p.head_dim; k0 += 32) {
            uint k_tile = k0 >> 3;
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(S_mat[k_tile + j], buf_b + (simd_id * 8U) * 36 + j * 8U, 36, ulong2(0, 0), false);
            }
            for (uint r = row16; r < 64; r += 16) {
                float4 wv = (r < C && k0 + col4_32 < p.head_dim)
                    ? *(device const float4*)(w_buf + ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + k0 + col4_32)
                    : float4(0.0f);
                *(threadgroup float4*)(buf_a + r * 36 + col4_32) = wv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 32; ks += 8) {
                simdgroup_matrix<float, 8, 8> ma[2], mb[4];
                for (uint i = 0; i < 2; ++i) simdgroup_load(ma[i], buf_a + (sg_m16 + i * 8U) * 36 + ks, 36, ulong2(0, 0), false);
                for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], buf_b + (j * 8U) * 36 + ks, 36, ulong2(0, 0), true);
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(w_acc[i][j], ma[i], mb[j], w_acc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = row16; r < 64; r += 16) {
                float4 qv = float4(0.0f);
                if (r < C && k0 + col4_32 < p.head_dim) {
                    qv = *(device const float4*)(q_norm_buf + ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + k0 + col4_32)
                        * exp(gamma_sh[r]);
                }
                *(threadgroup float4*)(buf_a + r * 36 + col4_32) = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 32; ks += 8) {
                simdgroup_matrix<float, 8, 8> ma[2], mb[4];
                for (uint i = 0; i < 2; ++i) simdgroup_load(ma[i], buf_a + (sg_m16 + i * 8U) * 36 + ks, 36, ulong2(0, 0), false);
                for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], buf_b + (j * 8U) * 36 + ks, 36, ulong2(0, 0), true);
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(o_acc[i][j], ma[i], mb[j], o_acc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Compute v_new = U - w_acc into buf_a[64 * 36]
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(w_acc[i][j], buf_a + (sg_m16 + i * 8U) * 36 + j * 8U, 36, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = row16; r < 64; r += 16) {
            float4 vn = float4(0.0f);
            if (r < C) {
                float4 u4 = *(device const float4*)(u_buf + ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + dv_tile * 32U + col4_32);
                float4 ws4 = *(threadgroup float4*)(buf_a + r * 36 + col4_32);
                vn = u4 - ws4;
            }
            *(threadgroup float4*)(buf_a + r * 36 + col4_32) = vn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Accumulate o_intra = qk_sh[64, 64] @ v_new_sh[64, 32] directly onto o_acc!
        for (uint ks = 0; ks < 64; ks += 8) {
            simdgroup_matrix<float, 8, 8> ma[2], mb[4];
            for (uint i = 0; i < 2; ++i) simdgroup_load(ma[i], qk_sh + (sg_m16 + i * 8U) * 64 + ks, 64, ulong2(0, 0), false);
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], buf_a + ks * 36 + j * 8U, 36, ulong2(0, 0), false);
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(o_acc[i][j], ma[i], mb[j], o_acc[i][j]);
            }
        }

        // Write total chunk output o_tmp = o_inter + o_intra
        if (C == 64U) {
            const uint64_t row_stride = (uint64_t)p.num_v_heads * p.head_dim;
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_store(
                        o_acc[i][j],
                        o_tmp + ((uint64_t)(t0 + sg_m16 + i * 8U) * p.num_v_heads + vh) * p.head_dim + dv_tile * 32U + j * 8U,
                        row_stride,
                        ulong2(0, 0),
                        false
                    );
                }
            }
        } else {
            if (simd_id < 2U) {
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_store(o_acc[i][j], buf_b + (sg_m16 + i * 8U) * 36 + j * 8U, 36, ulong2(0, 0), false);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint top_c = min(C, 32U);
            for (uint r = row16; r < top_c; r += 16) {
                *(device float4*)(o_tmp + ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + dv_tile * 32U + col4_32)
                    = *(threadgroup float4*)(buf_b + r * 36 + col4_32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (C > 32U) {
                if (simd_id >= 2U) {
                    for (uint i = 0; i < 2; ++i) {
                        for (uint j = 0; j < 4; ++j) {
                            simdgroup_store(o_acc[i][j], buf_b + ((simd_id - 2U) * 16U + i * 8U) * 36 + j * 8U, 36, ulong2(0, 0), false);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint bot_c = C - 32U;
                for (uint r = row16; r < bot_c; r += 16) {
                    *(device float4*)(o_tmp + ((uint64_t)(t0 + 32U + r) * p.num_v_heads + vh) * p.head_dim + dv_tile * 32U + col4_32)
                        = *(threadgroup float4*)(buf_b + r * 36 + col4_32);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Update state S = exp(gamma_end) * S + v_new^T @ K_scaled via FP32 MMA
        const float end_decay = exp(gamma_end);
        for (uint k = 0; k < 16; ++k) {
            S_mat[k].thread_elements()[0] *= end_decay;
            S_mat[k].thread_elements()[1] *= end_decay;
        }
        for (uint dk_half = 0; dk_half < 2; ++dk_half) {
            uint dk0 = dk_half * 64U;
            for (uint r = row8; r < 64; r += 8) {
                float4 ks = float4(0.0f);
                if (r < C && dk0 + col4_64 < p.head_dim) {
                    ks = *(device const float4*)(k_norm_buf + ((uint64_t)(t0 + r) * p.num_v_heads + vh) * p.head_dim + dk0 + col4_64)
                        * exp(gamma_end - gamma_sh[r]);
                }
                *(threadgroup float4*)(qk_sh + r * 64 + col4_64) = ks;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint cs = 0; cs < 64; cs += 8) {
                simdgroup_matrix<float, 8, 8> ma, mb;
                simdgroup_load(ma, buf_a + cs * 36 + simd_id * 8U, 36, ulong2(0, 0), true);
                for (uint j = 0; j < 8; ++j) {
                    simdgroup_load(mb, qk_sh + cs * 64 + j * 8U, 64, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(S_mat[dk_half * 8U + j], ma, mb, S_mat[dk_half * 8U + j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint k = 0; k < 16; ++k) {
        simdgroup_store(S_mat[k], S + S_head_base + (uint64_t)dv_base * p.head_dim + k * 8U, p.head_dim, ulong2(0, 0), false);
    }
}
