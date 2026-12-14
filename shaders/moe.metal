#include "common.metal"

// =============================================================================
// 1. Router GEMV/GEMM (gate.weight [256, 2048] -> logits [M, 256] FP32)
//    Grid: (num_experts / 2, ceil(M / 8), 1), 128 threads/TG (4 SGs: 2 SGs/row)
// =============================================================================

kernel void moe_router_logits_f32(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],      // [M, hidden_dim]
    device float* logits [[buffer(2)]],        // [M, num_experts]
    constant MoeRouterParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint MAX_M = 8;
    const uint r_local = simd_id >> 1; // 0 or 1
    const uint k_half  = simd_id & 1U; // 0 or 1
    const uint row = tgid.x * 2 + r_local;
    const uint m0 = tgid.y * MAX_M;
    if (row >= p.num_experts || m0 >= p.M) return;

    const uint M_blk = min(p.M - m0, MAX_M);
    const uint K = p.hidden_dim;
    const uint K8 = K >> 3;
    device const uchar* rp = w_base + p.w_offset + (uint64_t)row * K * 2ULL;
    const bool aligned16 = (((ulong)rp & 15ULL) == 0ULL) && ((K & 7U) == 0U);
    const bool even2 = (((ulong)rp & 1ULL) == 0ULL) && ((K & 7U) == 0U);

    float acc[MAX_M];
    for (uint m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (aligned16) {
        device const uint4* w4 = (device const uint4*)rp;
        for (uint k8 = k_half * 32 + simd_lane; k8 < K8; k8 += 64) {
            uint4 wr = w4[k8];
            float4 fw0 = float4(as_type<bfloat4>(wr.xy));
            float4 fw1 = float4(as_type<bfloat4>(wr.zw));
            for (uint m = 0; m < M_blk; ++m) {
                device const uint4* x4 = (device const uint4*)(x + (uint64_t)(m0 + m) * K);
                uint4 xr = x4[k8];
                acc[m] += dot(fw0, float4(as_type<bfloat4>(xr.xy)))
                        + dot(fw1, float4(as_type<bfloat4>(xr.zw)));
            }
        }
    } else if (even2) {
        for (uint k8 = k_half * 32 + simd_lane; k8 < K8; k8 += 64) {
            float4 fw0, fw1;
            load_8bf_aligned2(rp, k8, fw0, fw1);
            for (uint m = 0; m < M_blk; ++m) {
                device const uint4* x4 = (device const uint4*)(x + (uint64_t)(m0 + m) * K);
                uint4 xr = x4[k8];
                acc[m] += dot(fw0, float4(as_type<bfloat4>(xr.xy)))
                        + dot(fw1, float4(as_type<bfloat4>(xr.zw)));
            }
        }
    } else {
        for (uint k = k_half * 32 + simd_lane; k < K; k += 64) {
            float fw = read_bf16_elem(rp, k);
            for (uint m = 0; m < M_blk; ++m) {
                acc[m] += fw * float(x[(uint64_t)(m0 + m) * K + k]);
            }
        }
    }

    threadgroup float partial[2][2][MAX_M];
    for (uint m = 0; m < M_blk; ++m) {
        float s = simd_sum(acc[m]);
        if (simd_lane == 0) partial[r_local][k_half][m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_half == 0 && simd_lane < M_blk) {
        uint m = simd_lane;
        logits[(uint64_t)(m0 + m) * p.num_experts + row] = partial[r_local][0][m] + partial[r_local][1][m];
    }
    (void)tid2;
}

// =============================================================================
// 2. Softmax + Top-8 + Renormalization (1 TG of 256 threads per token)
// =============================================================================

kernel void moe_softmax_topk8_f32(
    device const float* logits [[buffer(0)]],   // [M, 256]
    device int32_t* topk_ids [[buffer(1)]],     // [M, 8]
    device float* topk_weights [[buffer(2)]],   // [M, 8]
    constant MoeRouterParams& p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (m >= p.M) return;

    device const float* row = logits + (uint64_t)m * p.num_experts;
    float val = (tid < p.num_experts) ? row[tid] : -INFINITY;

    threadgroup float sg_tmp[8];
    threadgroup int32_t sg_idx[8];

    // Max logit
    float mx = simd_max(val);
    if (simd_lane == 0) sg_tmp[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        float v = (simd_lane < 8) ? sg_tmp[simd_lane] : -INFINITY;
        float r = simd_max(v);
        if (simd_lane == 0) sg_tmp[0] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_logit = sg_tmp[0];

    // Exp & sum
    float ex = (tid < p.num_experts) ? exp(val - max_logit) : 0.0f;
    float sm = simd_sum(ex);
    if (simd_lane == 0) sg_tmp[simd_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        float v = (simd_lane < 8) ? sg_tmp[simd_lane] : 0.0f;
        float r = simd_sum(v);
        if (simd_lane == 0) sg_tmp[0] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float prob = ex / sg_tmp[0];
    bool taken = false;

    threadgroup int32_t sel_ids[8];
    threadgroup float sel_probs[8];

    for (uint k = 0; k < p.top_k; ++k) {
        float cand = (!taken && tid < p.num_experts) ? prob : -1.0f;
        int32_t idx = int32_t(tid);

        for (uint offset = 16; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(cand, offset);
            int32_t oi = simd_shuffle_down(idx, offset);
            if (ov > cand || (ov == cand && oi < idx)) {
                cand = ov;
                idx = oi;
            }
        }
        if (simd_lane == 0) {
            sg_tmp[simd_id] = cand;
            sg_idx[simd_id] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0) {
            float bv = (simd_lane < 8) ? sg_tmp[simd_lane] : -1.0f;
            int32_t bi = (simd_lane < 8) ? sg_idx[simd_lane] : 0;
            for (uint offset = 4; offset > 0; offset >>= 1) {
                float ov = simd_shuffle_down(bv, offset);
                int32_t oi = simd_shuffle_down(bi, offset);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (simd_lane == 0) {
                sel_ids[k] = bi;
                sel_probs[k] = bv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int32_t(tid) == sel_ids[k]) taken = true;
    }

    if (tid == 0) {
        float w_sum = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) w_sum += sel_probs[k];
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        uint64_t base = (uint64_t)m * p.top_k;
        for (uint k = 0; k < p.top_k; ++k) {
            topk_ids[base + k] = sel_ids[k];
            topk_weights[base + k] = sel_probs[k] * inv_w;
        }
    }
}

// =============================================================================
// 3. Decode (M=1) Indirect 8-Routed + 1-Shared Expert SwiGLU
//    gate_up_proj: [256, 1024, 2048] (first 512 = gate, second 512 = up)
//    Grid: (inter_dim / 4, top_k, 1) = (128, 8, 1), 128 threads/TG (4 SGs, 1 j/SG)
// =============================================================================

kernel void moe_decode_gate_up_swiglu_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],          // [2048]
    device const int32_t* topk_ids [[buffer(2)]],  // [8]
    device bfloat* moe_inter [[buffer(3)]],        // [8, 512]
    constant MoeExpertParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint j = tgid.x * 4 + simd_id;
    const uint k_slot = tgid.y;
    if (j >= p.inter_dim || k_slot >= p.top_k) return;

    const int32_t e = topk_ids[k_slot];
    const uint K = p.hidden_dim; // 2048
    const uint K8 = K >> 3;
    const uint64_t expert_bytes = (uint64_t)(p.inter_dim * 2) * K * 2ULL;
    device const uchar* e_ptr = w_base + p.w_offset + (uint64_t)e * expert_bytes;
    device const uchar* rp_gate = e_ptr + (uint64_t)j * K * 2ULL;
    device const uchar* rp_up   = e_ptr + (uint64_t)(j + p.inter_dim) * K * 2ULL;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    const bool fast16 = ((((ulong)rp_gate & 15ULL) == 0ULL) && ((K & 7U) == 0U));
    if (fast16) {
        device const uint4* x4 = (device const uint4*)x;
        device const uint4* wg4 = (device const uint4*)rp_gate;
        device const uint4* wu4 = (device const uint4*)rp_up;
        uint k8 = simd_lane * 2;
        for (; k8 + 1 < K8; k8 += 64) {
            uint4 xr0 = x4[k8]; uint4 xr1 = x4[k8 + 1];
            float4 fx0 = float4(as_type<bfloat4>(xr0.xy));
            float4 fx1 = float4(as_type<bfloat4>(xr0.zw));
            float4 fx2 = float4(as_type<bfloat4>(xr1.xy));
            float4 fx3 = float4(as_type<bfloat4>(xr1.zw));

            uint4 g0 = wg4[k8]; uint4 g1 = wg4[k8 + 1];
            acc_g += dot(float4(as_type<bfloat4>(g0.xy)), fx0) + dot(float4(as_type<bfloat4>(g0.zw)), fx1)
                   + dot(float4(as_type<bfloat4>(g1.xy)), fx2) + dot(float4(as_type<bfloat4>(g1.zw)), fx3);

            uint4 u0 = wu4[k8]; uint4 u1 = wu4[k8 + 1];
            acc_u += dot(float4(as_type<bfloat4>(u0.xy)), fx0) + dot(float4(as_type<bfloat4>(u0.zw)), fx1)
                   + dot(float4(as_type<bfloat4>(u1.xy)), fx2) + dot(float4(as_type<bfloat4>(u1.zw)), fx3);
        }
        for (; k8 < K8; k8 += 32) {
            uint4 xr0 = x4[k8];
            float4 fx0 = float4(as_type<bfloat4>(xr0.xy));
            float4 fx1 = float4(as_type<bfloat4>(xr0.zw));
            uint4 g0 = wg4[k8];
            acc_g += dot(float4(as_type<bfloat4>(g0.xy)), fx0) + dot(float4(as_type<bfloat4>(g0.zw)), fx1);
            uint4 u0 = wu4[k8];
            acc_u += dot(float4(as_type<bfloat4>(u0.xy)), fx0) + dot(float4(as_type<bfloat4>(u0.zw)), fx1);
        }
    } else if ((((ulong)rp_gate & 1ULL) == 0ULL) && ((K & 7U) == 0U)) {
        device const uint4* x4 = (device const uint4*)x;
        for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
            uint4 xr0 = x4[k8];
            float4 fx0 = float4(as_type<bfloat4>(xr0.xy));
            float4 fx1 = float4(as_type<bfloat4>(xr0.zw));
            float4 g0, g1, u0, u1;
            load_8bf_aligned2(rp_gate, k8, g0, g1);
            load_8bf_aligned2(rp_up,   k8, u0, u1);
            acc_g += dot(g0, fx0) + dot(g1, fx1);
            acc_u += dot(u0, fx0) + dot(u1, fx1);
        }
    } else {
        for (uint k = simd_lane; k < K; k += 32) {
            float fx = float(x[k]);
            acc_g += read_bf16_elem(rp_gate, k) * fx;
            acc_u += read_bf16_elem(rp_up, k) * fx;
        }
    }

    float sg = simd_sum(acc_g);
    float su = simd_sum(acc_u);
    if (simd_lane == 0) {
        moe_inter[(uint64_t)k_slot * p.inter_dim + j] = bfloat(silu_f32(sg) * su);
    }
    (void)tid2;
}

// Shared expert gate+up+SiLU + shared_expert_gate sigmoid
// Grid: (inter_dim / 4 + 1, ceil(M / 8), 1), 128 threads/TG
kernel void moe_shared_expert_swiglu_bf16(
    device const uchar* w_base [[buffer(0)]],       // shard for shared_expert.gate_proj
    device const bfloat* x [[buffer(1)]],           // [M, hidden_dim]
    device bfloat* shared_inter [[buffer(2)]],      // [M, inter_dim]
    device float* shared_gate_val [[buffer(3)]],    // [M]
    constant MoeExpertParams& p [[buffer(4)]],
    device const uchar* w_up_base [[buffer(5)]],    // shard for shared_expert.up_proj
    device const uchar* w_sgate_base [[buffer(6)]], // shard for shared_expert_gate
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint MAX_M = 8;
    const uint m0 = tgid.y * MAX_M;
    if (m0 >= p.M) return;
    const uint M_blk = min(p.M - m0, MAX_M);
    const uint K = p.hidden_dim;
    const uint K8 = K >> 3;

    // Last TG block computes shared_expert_gate: sigmoid(x @ shared_expert_gate.weight^T)
    if (tgid.x == p.inter_dim / 4) {
        if (simd_id != 0) return;
        device const uchar* rp = w_sgate_base + p.shared_gate_offset;
        float acc[MAX_M];
        for (uint m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
        for (uint k = simd_lane; k < K; k += 32) {
            float fw = read_bf16_elem(rp, k);
            for (uint m = 0; m < M_blk; ++m) {
                acc[m] += fw * float(x[(uint64_t)(m0 + m) * K + k]);
            }
        }
        for (uint m = 0; m < M_blk; ++m) {
            float s = simd_sum(acc[m]);
            if (simd_lane == 0) shared_gate_val[m0 + m] = sigmoid_f32(s);
        }
        return;
    }

    const uint j = tgid.x * 4 + simd_id;
    if (j >= p.inter_dim) return;

    device const uchar* rp_gate = w_base + p.shared_w_offset + (uint64_t)j * K * 2ULL;
    device const uchar* rp_up   = w_up_base + p.shared_up_offset + (uint64_t)j * K * 2ULL;

    float acc_g[MAX_M], acc_u[MAX_M];
    for (uint m = 0; m < MAX_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    if ((((ulong)rp_gate & 1ULL) == 0ULL) && (((ulong)rp_up & 1ULL) == 0ULL) && ((K & 7U) == 0U)) {
        for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
            float4 g0, g1, u0, u1;
            load_8bf_aligned2(rp_gate, k8, g0, g1);
            load_8bf_aligned2(rp_up,   k8, u0, u1);
            for (uint m = 0; m < M_blk; ++m) {
                device const uint4* x4 = (device const uint4*)(x + (uint64_t)(m0 + m) * K);
                uint4 xr = x4[k8];
                float4 fx0 = float4(as_type<bfloat4>(xr.xy));
                float4 fx1 = float4(as_type<bfloat4>(xr.zw));
                acc_g[m] += dot(g0, fx0) + dot(g1, fx1);
                acc_u[m] += dot(u0, fx0) + dot(u1, fx1);
            }
        }
    } else {
        for (uint k = simd_lane; k < K; k += 32) {
            float fg = read_bf16_elem(rp_gate, k);
            float fu = read_bf16_elem(rp_up, k);
            for (uint m = 0; m < M_blk; ++m) {
                float fx = float(x[(uint64_t)(m0 + m) * K + k]);
                acc_g[m] += fg * fx;
                acc_u[m] += fu * fx;
            }
        }
    }

    for (uint m = 0; m < M_blk; ++m) {
        float sg = simd_sum(acc_g[m]);
        float su = simd_sum(acc_u[m]);
        if (simd_lane == 0) {
            shared_inter[(uint64_t)(m0 + m) * p.inter_dim + j] = bfloat(silu_f32(sg) * su);
        }
    }
    (void)tid2;
}

// Decode (M=1) down_proj + weighted accumulate across 8 routed + 1 shared expert
// Grid: (hidden_dim / 8, 1, 1) = (256, 1, 1), 128 threads/TG (4 SGs x 2 rows/SG)
kernel void moe_decode_down_accum_bf16(
    device const uchar* w_base [[buffer(0)]],        // shard for experts.down_proj
    device const bfloat* moe_inter [[buffer(1)]],    // [8, 512]
    device const int32_t* topk_ids [[buffer(2)]],    // [8]
    device const float* topk_weights [[buffer(3)]],  // [8]
    device const bfloat* shared_inter [[buffer(4)]], // [512]
    device const float* shared_gate_val [[buffer(5)]], // [1]
    device bfloat* out [[buffer(6)]],                // [2048]
    constant MoeExpertParams& p [[buffer(7)]],
    device const uchar* w_shared_base [[buffer(8)]], // shard for shared_expert.down_proj
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row0 = (tgid * 4 + simd_id) * 2;
    if (row0 >= p.hidden_dim) return;

    const uint K = p.inter_dim; // 512
    const uint K8 = K >> 3;     // 64
    const uint64_t expert_bytes = (uint64_t)p.hidden_dim * K * 2ULL;

    float total0 = 0.0f;
    float total1 = 0.0f;

    // Routed experts k = 0..7 (deterministic accumulation, zero atomics)
    for (uint k_slot = 0; k_slot < p.top_k; ++k_slot) {
        int32_t e = topk_ids[k_slot];
        float w_e = topk_weights[k_slot];
        device const uint4* x4 = (device const uint4*)(moe_inter + (uint64_t)k_slot * K);
        device const uchar* e_ptr = w_base + p.w_offset + (uint64_t)e * expert_bytes;
        device const uchar* rp0 = e_ptr + (uint64_t)(row0 + 0) * K * 2ULL;
        device const uchar* rp1 = (row0 + 1 < p.hidden_dim) ? (e_ptr + (uint64_t)(row0 + 1) * K * 2ULL) : rp0;

        float a0 = 0.0f, a1 = 0.0f;
        if ((((ulong)rp0 & 15ULL) == 0ULL) && ((K & 7U) == 0U)) {
            device const uint4* w0 = (device const uint4*)rp0;
            device const uint4* w1 = (device const uint4*)rp1;
            for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
                uint4 xr = x4[k8];
                float4 fx0 = float4(as_type<bfloat4>(xr.xy));
                float4 fx1 = float4(as_type<bfloat4>(xr.zw));
                uint4 wr0 = w0[k8];
                uint4 wr1 = w1[k8];
                a0 += dot(float4(as_type<bfloat4>(wr0.xy)), fx0) + dot(float4(as_type<bfloat4>(wr0.zw)), fx1);
                a1 += dot(float4(as_type<bfloat4>(wr1.xy)), fx0) + dot(float4(as_type<bfloat4>(wr1.zw)), fx1);
            }
        } else {
            for (uint k = simd_lane; k < K; k += 32) {
                float fx = float(moe_inter[(uint64_t)k_slot * K + k]);
                a0 += read_bf16_elem(rp0, k) * fx;
                a1 += read_bf16_elem(rp1, k) * fx;
            }
        }
        total0 += w_e * simd_sum(a0);
        total1 += w_e * simd_sum(a1);
    }

    // Shared expert down_proj * shared_gate_val
    {
        float sg = shared_gate_val[0];
        device const uint4* x4 = (device const uint4*)shared_inter;
        device const uchar* s_ptr = w_shared_base + p.shared_w_offset;
        device const uchar* rp0 = s_ptr + (uint64_t)(row0 + 0) * K * 2ULL;
        device const uchar* rp1 = (row0 + 1 < p.hidden_dim) ? (s_ptr + (uint64_t)(row0 + 1) * K * 2ULL) : rp0;

        float a0 = 0.0f, a1 = 0.0f;
        if ((((ulong)rp0 & 1ULL) == 0ULL) && ((K & 7U) == 0U)) {
            for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
                uint4 xr = x4[k8];
                float4 fx0 = float4(as_type<bfloat4>(xr.xy));
                float4 fx1 = float4(as_type<bfloat4>(xr.zw));
                float4 w0a, w0b, w1a, w1b;
                load_8bf_aligned2(rp0, k8, w0a, w0b);
                load_8bf_aligned2(rp1, k8, w1a, w1b);
                a0 += dot(w0a, fx0) + dot(w0b, fx1);
                a1 += dot(w1a, fx0) + dot(w1b, fx1);
            }
        } else {
            for (uint k = simd_lane; k < K; k += 32) {
                float fx = float(shared_inter[k]);
                a0 += read_bf16_elem(rp0, k) * fx;
                a1 += read_bf16_elem(rp1, k) * fx;
            }
        }
        total0 += sg * simd_sum(a0);
        total1 += sg * simd_sum(a1);
    }

    if (simd_lane == 0) {
        if (row0 + 0 < p.hidden_dim) out[row0 + 0] = bfloat(total0);
        if (row0 + 1 < p.hidden_dim) out[row0 + 1] = bfloat(total1);
    }
}

// =============================================================================
// 4. Batched / Union-of-Experts MoE (M = 2..8 Verify & Prefill)
//    Loads each active expert weight matrix ONCE across all tokens in the batch
// =============================================================================

kernel void moe_build_worklist_u32(
    device const int32_t* topk_ids [[buffer(0)]],   // [M * top_k]
    device uint32_t* expert_counts [[buffer(1)]],   // [256]
    device uint32_t* expert_offsets [[buffer(2)]],  // [257]
    device uint32_t* sorted_slots [[buffer(3)]],    // [M * top_k]
    constant MoeRouterParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // 1 TG of 256 threads (1 thread per expert e = 0..255)
    threadgroup atomic_uint counts[256];
    threadgroup uint offsets[257];
    threadgroup uint cursors[256];

    if (tid < p.num_experts) {
        atomic_store_explicit(&counts[tid], 0U, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_items = p.M * p.top_k;
    for (uint i = tid; i < total_items; i += 256) {
        int32_t e = topk_ids[i];
        if (e >= 0 && uint(e) < p.num_experts) {
            atomic_fetch_add_explicit(&counts[e], 1U, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = (tid < p.num_experts) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0U;
    if (tid < p.num_experts) expert_counts[tid] = c;

    // Prefix sum across 256 experts using simd_prefix_exclusive_sum (8 SGs of 32)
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

    uint off = sg_prefix + sg_totals[simd_id];
    if (tid < p.num_experts) {
        offsets[tid] = off;
        cursors[tid] = off;
        expert_offsets[tid] = off;
    }
    if (tid == 0) {
        offsets[p.num_experts] = total_items;
        expert_offsets[p.num_experts] = total_items;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic scatter (thread 0 for small M<=32, or atomic cursors for larger M)
    if (total_items <= 256) {
        if (tid == 0) {
            for (uint i = 0; i < total_items; ++i) {
                int32_t e = topk_ids[i];
                uint pos = cursors[e]++;
                sorted_slots[pos] = i;
            }
        }
    } else {
        // Atomic scatter into expert buckets
        threadgroup atomic_uint* a_cursors = (threadgroup atomic_uint*)cursors;
        for (uint i = tid; i < total_items; i += 256) {
            int32_t e = topk_ids[i];
            uint pos = atomic_fetch_add_explicit(&a_cursors[e], 1U, memory_order_relaxed);
            sorted_slots[pos] = i;
        }
    }
}

// Extended worklist builder: also compacts active_experts[256] and writes two
// MTLDispatchThreadgroupsIndirectArguments structs (16B-aligned: [0]=gate_up, [4]=down)
kernel void moe_build_active_worklist_u32(
    device const int32_t* topk_ids [[buffer(0)]],   // [M * top_k]
    device uint32_t* expert_counts [[buffer(1)]],   // [256]
    device uint32_t* expert_offsets [[buffer(2)]],  // [257]
    device uint32_t* sorted_slots [[buffer(3)]],    // [M * top_k]
    device uint32_t* active_experts [[buffer(4)]],  // [256]
    device uint32_t* indirect_args [[buffer(5)]],   // [8]: {gu_x, num_act, 1, 0, dn_x, num_act, 1, 0}
    constant MoeRouterParams& p [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup uint cursors[256];
    threadgroup uint sg_totals[8];
    threadgroup uint act_sg_totals[8];

    if (tid < p.num_experts) {
        atomic_store_explicit(&counts[tid], 0U, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_items = p.M * p.top_k;
    for (uint i = tid; i < total_items; i += 256) {
        int32_t e = topk_ids[i];
        if (e >= 0 && uint(e) < p.num_experts) {
            atomic_fetch_add_explicit(&counts[e], 1U, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = (tid < p.num_experts) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0U;
    if (tid < p.num_experts) expert_counts[tid] = c;

    uint sg_prefix = simd_prefix_exclusive_sum(c);
    uint is_act = (c > 0U && tid < p.num_experts) ? 1U : 0U;
    uint act_prefix = simd_prefix_exclusive_sum(is_act);
    if (simd_lane == 31) {
        sg_totals[simd_id] = sg_prefix + c;
        act_sg_totals[simd_id] = act_prefix + is_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        uint v = (simd_lane < 8) ? sg_totals[simd_lane] : 0U;
        uint va = (simd_lane < 8) ? act_sg_totals[simd_lane] : 0U;
        uint p_sg = simd_prefix_exclusive_sum(v);
        uint pa_sg = simd_prefix_exclusive_sum(va);
        if (simd_lane < 8) {
            sg_totals[simd_lane] = p_sg;
            act_sg_totals[simd_lane] = pa_sg;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off = sg_prefix + sg_totals[simd_id];
    uint act_slot = act_prefix + act_sg_totals[simd_id];
    if (tid < p.num_experts) {
        cursors[tid] = off;
        expert_offsets[tid] = off;
        if (is_act != 0U) {
            active_experts[act_slot] = tid;
        }
    }
    if (tid == 255) {
        uint num_active = act_slot + is_act;
        expert_offsets[p.num_experts] = total_items;
        if (p.M >= 128U) {
            // Prefill MMA mode (BM=64, BN=64, BK=32): gate_up=32 cols/TG, down=64 rows/TG
            indirect_args[0] = 16U; // 512 / 32
            indirect_args[1] = num_active;
            indirect_args[2] = 1U;
            indirect_args[3] = num_active;
            indirect_args[4] = (p.hidden_dim + 63U) / 64U;
            indirect_args[5] = num_active;
            indirect_args[6] = 1U;
            indirect_args[7] = 0U;
        } else {
            // inter_dim = 512 -> 512/4 = 128; hidden_dim = 2048 -> 2048/8 = 256
            indirect_args[0] = 128U;
            indirect_args[1] = num_active;
            indirect_args[2] = 1U;
            indirect_args[3] = num_active;
            indirect_args[4] = p.hidden_dim / 8U;
            indirect_args[5] = num_active;
            indirect_args[6] = 1U;
            indirect_args[7] = 0U;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (total_items <= 256) {
        if (tid == 0) {
            for (uint i = 0; i < total_items; ++i) {
                int32_t e = topk_ids[i];
                uint pos = cursors[e]++;
                sorted_slots[pos] = i;
            }
        }
    } else {
        threadgroup atomic_uint* a_cursors = (threadgroup atomic_uint*)cursors;
        for (uint i = tid; i < total_items; i += 256) {
            int32_t e = topk_ids[i];
            uint pos = atomic_fetch_add_explicit(&a_cursors[e], 1U, memory_order_relaxed);
            sorted_slots[pos] = i;
        }
    }
}

static inline void moe_union_gate_up_swiglu_impl(
    uint e,
    device const uchar* w_base,
    device const bfloat* x,
    device const uint32_t* expert_counts,
    device const uint32_t* expert_offsets,
    device const uint32_t* sorted_slots,
    device bfloat* slot_inter,
    constant MoeExpertParams& p,
    uint tgid_x,
    uint tid,
    uint simd_lane,
    uint simd_id,
    threadgroup bfloat* Xs, // [64 * 40] = 5,120 B
    threadgroup bfloat* Ws, // [8 * 40]  = 640 B
    threadgroup float* Cs   // [64 * 12] = 3,072 B
) {
    const uint cnt = expert_counts[e];
    if (cnt == 0) return;

    const uint j0 = tgid_x * 4U;
    if (j0 >= p.inter_dim) return;

    const uint start = expert_offsets[e];
    const uint K = p.hidden_dim;
    const uint64_t expert_bytes = (uint64_t)(p.inter_dim * 2) * K * 2ULL;
    device const uchar* e_ptr = w_base + p.w_offset + (uint64_t)e * expert_bytes;

    // MMA tiled path for cnt >= 8: BM=64 tokens x BN=8 rows (4 gate + 4 up), BK=32
    if (cnt >= 8U) {
        const bool e_fast16 = ((((ulong)e_ptr & 15ULL) == 0ULL) && ((K & 7U) == 0U));
        const bool x_fast16 = ((((ulong)x & 15ULL) == 0ULL) && ((K & 7U) == 0U));
        const uint x_row_base = tid >> 2;        // 0..31
        const uint x_col8 = (tid & 3U) << 3;     // 0, 8, 16, 24
        const uint sg_m = simd_id * 16U;
        const uint c_col = tid & 3U;             // 0..3

        for (uint base = 0; base < cnt; base += 64U) {
            const uint chunk = min(64U, cnt - base);
            const uint lm0 = x_row_base;
            const uint lm1 = 32U + x_row_base;
            const uint slot0 = (lm0 < chunk) ? sorted_slots[start + base + lm0] : 0U;
            const uint slot1 = (lm1 < chunk) ? sorted_slots[start + base + lm1] : 0U;
            const uint tok0 = slot0 / p.top_k;
            const uint tok1 = slot1 / p.top_k;

            simdgroup_matrix<float, 8, 8> mc0(0.0f);
            simdgroup_matrix<float, 8, 8> mc1(0.0f);

            for (uint k0 = 0; k0 < K; k0 += 32U) {
                // Load Xs[64, 32]
                if (x_fast16 && k0 + x_col8 + 7U < K) {
                    if (lm0 < chunk) {
                        *(threadgroup uint4*)(Xs + lm0 * 40U + x_col8) =
                            *(device const uint4*)(x + (uint64_t)tok0 * K + k0 + x_col8);
                    } else {
                        *(threadgroup uint4*)(Xs + lm0 * 40U + x_col8) = uint4(0U);
                    }
                    if (lm1 < chunk) {
                        *(threadgroup uint4*)(Xs + lm1 * 40U + x_col8) =
                            *(device const uint4*)(x + (uint64_t)tok1 * K + k0 + x_col8);
                    } else {
                        *(threadgroup uint4*)(Xs + lm1 * 40U + x_col8) = uint4(0U);
                    }
                } else {
                    for (uint c = 0; c < 8U; ++c) {
                        uint kc = k0 + x_col8 + c;
                        Xs[lm0 * 40U + x_col8 + c] = (lm0 < chunk && kc < K)
                            ? x[(uint64_t)tok0 * K + kc] : bfloat(0.0f);
                        Xs[lm1 * 40U + x_col8 + c] = (lm1 < chunk && kc < K)
                            ? x[(uint64_t)tok1 * K + kc] : bfloat(0.0f);
                    }
                }

                // Load Ws[8, 32]: rows 0..3 = gate[j0..j0+3], rows 4..7 = up[j0..j0+3]
                if (tid < 32U) {
                    uint wr = tid >> 2;         // 0..7
                    uint wc8 = (tid & 3U) << 3; // 0, 8, 16, 24
                    uint row_j = j0 + (wr & 3U);
                    threadgroup bfloat* w_dst = Ws + wr * 40U + wc8;
                    if (row_j < p.inter_dim) {
                        device const uchar* rptr = (wr < 4U)
                            ? (e_ptr + (uint64_t)row_j * K * 2ULL)
                            : (e_ptr + (uint64_t)(p.inter_dim + row_j) * K * 2ULL);
                        if (e_fast16 && k0 + wc8 + 7U < K) {
                            *(threadgroup uint4*)w_dst = *(device const uint4*)(rptr + (uint64_t)(k0 + wc8) * 2ULL);
                        } else {
                            for (uint c = 0; c < 8U; ++c) {
                                uint kc = k0 + wc8 + c;
                                w_dst[c] = (kc < K) ? bfloat(read_bf16_elem(rptr, kc)) : bfloat(0.0f);
                            }
                        }
                    } else {
                        *(threadgroup uint4*)w_dst = uint4(0U);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint ks = 0; ks < 32U; ks += 8U) {
                    simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb;
                    simdgroup_load(ma0, Xs + (sg_m + 0U) * 40U + ks, 40, ulong2(0, 0), false);
                    simdgroup_load(ma1, Xs + (sg_m + 8U) * 40U + ks, 40, ulong2(0, 0), false);
                    simdgroup_load(mb, Ws + ks, 40, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(mc0, ma0, mb, mc0);
                    simdgroup_multiply_accumulate(mc1, ma1, mb, mc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(mc0, Cs + (sg_m + 0U) * 12U, 12, ulong2(0, 0), false);
            simdgroup_store(mc1, Cs + (sg_m + 8U) * 12U, 12, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (j0 + c_col < p.inter_dim) {
                if (lm0 < chunk) {
                    float g = Cs[lm0 * 12U + c_col];
                    float u = Cs[lm0 * 12U + 4U + c_col];
                    slot_inter[(uint64_t)slot0 * p.inter_dim + j0 + c_col] = bfloat(silu_f32(g) * u);
                }
                if (lm1 < chunk) {
                    float g = Cs[lm1 * 12U + c_col];
                    float u = Cs[lm1 * 12U + 4U + c_col];
                    slot_inter[(uint64_t)slot1 * p.inter_dim + j0 + c_col] = bfloat(silu_f32(g) * u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint j = j0 + simd_id;
    if (j >= p.inter_dim) return;

    const uint K8 = K >> 3;
    device const uchar* rp_gate = e_ptr + (uint64_t)j * K * 2ULL;
    device const uchar* rp_up   = e_ptr + (uint64_t)(j + p.inter_dim) * K * 2ULL;
    const bool fast16 = ((((ulong)rp_gate & 15ULL) == 0ULL) && ((K & 7U) == 0U));

    if (cnt == 1) {
        uint s = sorted_slots[start];
        uint tok = s / p.top_k;
        float acc_g = 0.0f, acc_u = 0.0f;
        if (fast16) {
            device const uint4* x4 = (device const uint4*)(x + (uint64_t)tok * K);
            device const uint4* wg4 = (device const uint4*)rp_gate;
            device const uint4* wu4 = (device const uint4*)rp_up;
            uint k8 = simd_lane * 2;
            for (; k8 + 1 < K8; k8 += 64) {
                uint4 xr0 = x4[k8], xr1 = x4[k8 + 1];
                float4 fx0 = float4(as_type<bfloat4>(xr0.xy)), fx1 = float4(as_type<bfloat4>(xr0.zw));
                float4 fx2 = float4(as_type<bfloat4>(xr1.xy)), fx3 = float4(as_type<bfloat4>(xr1.zw));
                uint4 g0 = wg4[k8], g1 = wg4[k8 + 1];
                acc_g += dot(float4(as_type<bfloat4>(g0.xy)), fx0) + dot(float4(as_type<bfloat4>(g0.zw)), fx1)
                       + dot(float4(as_type<bfloat4>(g1.xy)), fx2) + dot(float4(as_type<bfloat4>(g1.zw)), fx3);
                uint4 u0 = wu4[k8], u1 = wu4[k8 + 1];
                acc_u += dot(float4(as_type<bfloat4>(u0.xy)), fx0) + dot(float4(as_type<bfloat4>(u0.zw)), fx1)
                       + dot(float4(as_type<bfloat4>(u1.xy)), fx2) + dot(float4(as_type<bfloat4>(u1.zw)), fx3);
            }
            for (; k8 < K8; k8 += 32) {
                uint4 xr0 = x4[k8];
                float4 fx0 = float4(as_type<bfloat4>(xr0.xy)), fx1 = float4(as_type<bfloat4>(xr0.zw));
                uint4 g0 = wg4[k8], u0 = wu4[k8];
                acc_g += dot(float4(as_type<bfloat4>(g0.xy)), fx0) + dot(float4(as_type<bfloat4>(g0.zw)), fx1);
                acc_u += dot(float4(as_type<bfloat4>(u0.xy)), fx0) + dot(float4(as_type<bfloat4>(u0.zw)), fx1);
            }
        } else {
            for (uint k = simd_lane; k < K; k += 32) {
                float fx = float(x[(uint64_t)tok * K + k]);
                acc_g += read_bf16_elem(rp_gate, k) * fx;
                acc_u += read_bf16_elem(rp_up, k) * fx;
            }
        }
        float sg = simd_sum(acc_g), su = simd_sum(acc_u);
        if (simd_lane == 0) slot_inter[(uint64_t)s * p.inter_dim + j] = bfloat(silu_f32(sg) * su);
        return;
    }

    constexpr uint B = 4;
    for (uint base = 0; base < cnt; base += B) {
        uint chunk = min(B, cnt - base);
        uint slots[B], toks[B];
        float acc_g[B], acc_u[B];
        for (uint b = 0; b < B; ++b) {
            acc_g[b] = 0.0f; acc_u[b] = 0.0f;
            slots[b] = (b < chunk) ? sorted_slots[start + base + b] : 0U;
            toks[b] = slots[b] / p.top_k;
        }

        if (fast16) {
            device const uint4* wg4 = (device const uint4*)rp_gate;
            device const uint4* wu4 = (device const uint4*)rp_up;
            for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
                uint4 g0 = wg4[k8];
                float4 fg0 = float4(as_type<bfloat4>(g0.xy)), fg1 = float4(as_type<bfloat4>(g0.zw));
                for (uint b = 0; b < chunk; ++b) {
                    uint4 xr = ((device const uint4*)(x + (uint64_t)toks[b] * K))[k8];
                    acc_g[b] += dot(fg0, float4(as_type<bfloat4>(xr.xy))) + dot(fg1, float4(as_type<bfloat4>(xr.zw)));
                }
                uint4 u0 = wu4[k8];
                float4 fu0 = float4(as_type<bfloat4>(u0.xy)), fu1 = float4(as_type<bfloat4>(u0.zw));
                for (uint b = 0; b < chunk; ++b) {
                    uint4 xr = ((device const uint4*)(x + (uint64_t)toks[b] * K))[k8];
                    acc_u[b] += dot(fu0, float4(as_type<bfloat4>(xr.xy))) + dot(fu1, float4(as_type<bfloat4>(xr.zw)));
                }
            }
        } else if ((((ulong)rp_gate & 1ULL) == 0ULL) && ((K & 7U) == 0U)) {
            for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
                float4 g0, g1, u0, u1;
                load_8bf_aligned2(rp_gate, k8, g0, g1);
                load_8bf_aligned2(rp_up,   k8, u0, u1);
                for (uint b = 0; b < chunk; ++b) {
                    uint4 xr = ((device const uint4*)(x + (uint64_t)toks[b] * K))[k8];
                    float4 fx0 = float4(as_type<bfloat4>(xr.xy)), fx1 = float4(as_type<bfloat4>(xr.zw));
                    acc_g[b] += dot(g0, fx0) + dot(g1, fx1);
                    acc_u[b] += dot(u0, fx0) + dot(u1, fx1);
                }
            }
        } else {
            for (uint k = simd_lane; k < K; k += 32) {
                float fg = read_bf16_elem(rp_gate, k);
                float fu = read_bf16_elem(rp_up, k);
                for (uint b = 0; b < chunk; ++b) {
                    float fx = float(x[(uint64_t)toks[b] * K + k]);
                    acc_g[b] += fg * fx;
                    acc_u[b] += fu * fx;
                }
            }
        }

        for (uint b = 0; b < chunk; ++b) {
            float sg = simd_sum(acc_g[b]);
            float su = simd_sum(acc_u[b]);
            if (simd_lane == 0) {
                slot_inter[(uint64_t)slots[b] * p.inter_dim + j] = bfloat(silu_f32(sg) * su);
            }
        }
    }
}

// Grid: (inter_dim / 4, num_experts, 1) = (128, 256, 1), 128 threads/TG
kernel void moe_union_gate_up_swiglu_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],              // [M, hidden_dim]
    device const uint32_t* expert_counts [[buffer(2)]],
    device const uint32_t* expert_offsets [[buffer(3)]],
    device const uint32_t* sorted_slots [[buffer(4)]], // values = m * top_k + k_slot
    device bfloat* slot_inter [[buffer(5)]],           // [M * top_k, inter_dim]
    constant MoeExpertParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat Xs[64 * 40];
    threadgroup bfloat Ws[8 * 40];
    threadgroup float Cs[64 * 12];
    moe_union_gate_up_swiglu_impl(tgid.y, w_base, x, expert_counts, expert_offsets, sorted_slots, slot_inter, p, tgid.x, tid2.x, simd_lane, simd_id, Xs, Ws, Cs);
}

// Prefill BM=64, BN=64 (32 gate + 32 up), BK=32 MMA helper for active gate+up+SwiGLU
static inline void moe_prefill_gate_up_64x64_impl(
    uint e,
    device const uchar* w_base,
    device const bfloat* x,
    device const uint32_t* expert_counts,
    device const uint32_t* expert_offsets,
    device const uint32_t* sorted_slots,
    device bfloat* slot_inter,
    constant MoeExpertParams& p,
    uint tgid_x,
    uint tid,
    uint simd_id,
    threadgroup float* smem // 2,560 floats = 10,240 B
) {
    const uint cnt = expert_counts[e];
    if (cnt == 0U) return;

    const uint j0 = tgid_x * 32U;
    if (j0 >= p.inter_dim) return;

    threadgroup bfloat* Xs = (threadgroup bfloat*)smem; // [64 * 40] = 5,120 B
    threadgroup bfloat* Ws = Xs + 64U * 40U;            // [64 * 40] = 5,120 B (0..31 gate, 32..63 up)
    threadgroup float* Cs  = smem;                      // [32 * 68] = 8,704 B

    const uint start = expert_offsets[e];
    const uint K = p.hidden_dim;
    const uint64_t expert_bytes = (uint64_t)(p.inter_dim * 2U) * K * 2ULL;
    device const uchar* e_ptr = w_base + p.w_offset + (uint64_t)e * expert_bytes;
    const bool e_fast16 = ((((ulong)e_ptr & 15ULL) == 0ULL) && ((K & 7U) == 0U));
    const bool x_fast16 = ((((ulong)x & 15ULL) == 0ULL) && ((K & 7U) == 0U));
    const bool out_fast16 = ((((ulong)slot_inter & 15ULL) == 0ULL) && ((p.inter_dim & 7U) == 0U));

    const uint row32 = tid >> 2;         // 0..31
    const uint col8 = (tid & 3U) << 3;   // 0, 8, 16, 24
    const uint sg_m = (simd_id >> 1) * 32U;
    const uint sg_n = (simd_id & 1U) * 32U;

    for (uint base = 0; base < cnt; base += 64U) {
        const uint chunk = min(64U, cnt - base);
        const uint lm0 = row32;
        const uint lm1 = 32U + row32;
        const uint slot0 = (lm0 < chunk) ? sorted_slots[start + base + lm0] : 0U;
        const uint slot1 = (lm1 < chunk) ? sorted_slots[start + base + lm1] : 0U;
        const uint tok0 = slot0 / p.top_k;
        const uint tok1 = slot1 / p.top_k;

        simdgroup_matrix<float, 8, 8> mc[4][4];
        for (uint i = 0; i < 4U; ++i) {
            for (uint j = 0; j < 4U; ++j) mc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint k0 = 0; k0 < K; k0 += 32U) {
            if (x_fast16 && k0 + col8 + 7U < K) {
                *(threadgroup uint4*)(Xs + lm0 * 40U + col8) = (lm0 < chunk)
                    ? *(device const uint4*)(x + (uint64_t)tok0 * K + k0 + col8) : uint4(0U);
                *(threadgroup uint4*)(Xs + lm1 * 40U + col8) = (lm1 < chunk)
                    ? *(device const uint4*)(x + (uint64_t)tok1 * K + k0 + col8) : uint4(0U);
            } else {
                for (uint c = 0; c < 8U; ++c) {
                    uint kc = k0 + col8 + c;
                    Xs[lm0 * 40U + col8 + c] = (lm0 < chunk && kc < K) ? x[(uint64_t)tok0 * K + kc] : bfloat(0.0f);
                    Xs[lm1 * 40U + col8 + c] = (lm1 < chunk && kc < K) ? x[(uint64_t)tok1 * K + kc] : bfloat(0.0f);
                }
            }

            uint row_j = j0 + row32;
            if (row_j < p.inter_dim) {
                device const uchar* pg = e_ptr + (uint64_t)row_j * K * 2ULL;
                device const uchar* pu = e_ptr + (uint64_t)(p.inter_dim + row_j) * K * 2ULL;
                if (e_fast16 && k0 + col8 + 7U < K) {
                    *(threadgroup uint4*)(Ws + lm0 * 40U + col8) = *(device const uint4*)(pg + (uint64_t)(k0 + col8) * 2ULL);
                    *(threadgroup uint4*)(Ws + lm1 * 40U + col8) = *(device const uint4*)(pu + (uint64_t)(k0 + col8) * 2ULL);
                } else {
                    for (uint c = 0; c < 8U; ++c) {
                        uint kc = k0 + col8 + c;
                        Ws[lm0 * 40U + col8 + c] = (kc < K) ? bfloat(read_bf16_elem(pg, kc)) : bfloat(0.0f);
                        Ws[lm1 * 40U + col8 + c] = (kc < K) ? bfloat(read_bf16_elem(pu, kc)) : bfloat(0.0f);
                    }
                }
            } else {
                *(threadgroup uint4*)(Ws + lm0 * 40U + col8) = uint4(0U);
                *(threadgroup uint4*)(Ws + lm1 * 40U + col8) = uint4(0U);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 32U; ks += 8U) {
                simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                for (uint i = 0; i < 4U; ++i) simdgroup_load(ma[i], Xs + (sg_m + i * 8U) * 40U + ks, 40, ulong2(0, 0), false);
                for (uint j = 0; j < 4U; ++j) simdgroup_load(mb[j], Ws + (sg_n + j * 8U) * 40U + ks, 40, ulong2(0, 0), true);
                for (uint i = 0; i < 4U; ++i) {
                    for (uint j = 0; j < 4U; ++j) simdgroup_multiply_accumulate(mc[i][j], ma[i], mb[j], mc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Half 0: rows 0..31 (simd_id 0=gate, simd_id 1=up) -> Cs[32, 68]
        if (simd_id < 2U) {
            for (uint i = 0; i < 4U; ++i) {
                for (uint j = 0; j < 4U; ++j) {
                    simdgroup_store(mc[i][j], Cs + (i * 8U) * 68U + (sg_n + j * 8U), 68, ulong2(0, 0), false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lm0 < chunk && j0 + col8 < p.inter_dim) {
            bfloat4 v0 = bfloat4(
                bfloat(silu_f32(Cs[lm0 * 68U + col8 + 0U]) * Cs[lm0 * 68U + 32U + col8 + 0U]),
                bfloat(silu_f32(Cs[lm0 * 68U + col8 + 1U]) * Cs[lm0 * 68U + 32U + col8 + 1U]),
                bfloat(silu_f32(Cs[lm0 * 68U + col8 + 2U]) * Cs[lm0 * 68U + 32U + col8 + 2U]),
                bfloat(silu_f32(Cs[lm0 * 68U + col8 + 3U]) * Cs[lm0 * 68U + 32U + col8 + 3U])
            );
            bfloat4 v1 = bfloat4(
                bfloat(silu_f32(Cs[lm0 * 68U + col8 + 4U]) * Cs[lm0 * 68U + 32U + col8 + 4U]),
                bfloat(silu_f32(Cs[lm0 * 68U + col8 + 5U]) * Cs[lm0 * 68U + 32U + col8 + 5U]),
                bfloat(silu_f32(Cs[lm0 * 68U + col8 + 6U]) * Cs[lm0 * 68U + 32U + col8 + 6U]),
                bfloat(silu_f32(Cs[lm0 * 68U + col8 + 7U]) * Cs[lm0 * 68U + 32U + col8 + 7U])
            );
            device bfloat* dst = slot_inter + (uint64_t)slot0 * p.inter_dim + j0 + col8;
            if (out_fast16 && j0 + col8 + 7U < p.inter_dim) {
                *(device uint4*)dst = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
            } else {
                for (uint c = 0; c < 4U; ++c) {
                    if (j0 + col8 + c < p.inter_dim) dst[c] = v0[c];
                    if (j0 + col8 + 4U + c < p.inter_dim) dst[4U + c] = v1[c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Half 1: rows 32..63 (simd_id 2=gate, simd_id 3=up)
        if (chunk > 32U) {
            if (simd_id >= 2U) {
                for (uint i = 0; i < 4U; ++i) {
                    for (uint j = 0; j < 4U; ++j) {
                        simdgroup_store(mc[i][j], Cs + (i * 8U) * 68U + (sg_n + j * 8U), 68, ulong2(0, 0), false);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lm1 < chunk && j0 + col8 < p.inter_dim) {
                bfloat4 v0 = bfloat4(
                    bfloat(silu_f32(Cs[lm0 * 68U + col8 + 0U]) * Cs[lm0 * 68U + 32U + col8 + 0U]),
                    bfloat(silu_f32(Cs[lm0 * 68U + col8 + 1U]) * Cs[lm0 * 68U + 32U + col8 + 1U]),
                    bfloat(silu_f32(Cs[lm0 * 68U + col8 + 2U]) * Cs[lm0 * 68U + 32U + col8 + 2U]),
                    bfloat(silu_f32(Cs[lm0 * 68U + col8 + 3U]) * Cs[lm0 * 68U + 32U + col8 + 3U])
                );
                bfloat4 v1 = bfloat4(
                    bfloat(silu_f32(Cs[lm0 * 68U + col8 + 4U]) * Cs[lm0 * 68U + 32U + col8 + 4U]),
                    bfloat(silu_f32(Cs[lm0 * 68U + col8 + 5U]) * Cs[lm0 * 68U + 32U + col8 + 5U]),
                    bfloat(silu_f32(Cs[lm0 * 68U + col8 + 6U]) * Cs[lm0 * 68U + 32U + col8 + 6U]),
                    bfloat(silu_f32(Cs[lm0 * 68U + col8 + 7U]) * Cs[lm0 * 68U + 32U + col8 + 7U])
                );
                device bfloat* dst = slot_inter + (uint64_t)slot1 * p.inter_dim + j0 + col8;
                if (out_fast16 && j0 + col8 + 7U < p.inter_dim) {
                    *(device uint4*)dst = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
                } else {
                    for (uint c = 0; c < 4U; ++c) {
                        if (j0 + col8 + c < p.inter_dim) dst[c] = v0[c];
                        if (j0 + col8 + 4U + c < p.inter_dim) dst[4U + c] = v1[c];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Prefill BM=64, BN=64, BK=32 MMA helper for active down projection
static inline void moe_prefill_down_64x64_impl(
    uint e,
    device const uchar* w_base,
    device const bfloat* slot_inter,
    device const uint32_t* expert_counts,
    device const uint32_t* expert_offsets,
    device const uint32_t* sorted_slots,
    device bfloat* slot_out,
    constant MoeExpertParams& p,
    uint tgid_x,
    uint tid,
    uint simd_id,
    threadgroup float* smem // 2,560 floats = 10,240 B
) {
    const uint cnt = expert_counts[e];
    if (cnt == 0U) return;

    const uint d0 = tgid_x * 64U;
    if (d0 >= p.hidden_dim) return;

    threadgroup bfloat* Xs = (threadgroup bfloat*)smem; // [64 * 40] = 5,120 B
    threadgroup bfloat* Ws = Xs + 64U * 40U;            // [64 * 40] = 5,120 B
    threadgroup float* Cs  = smem;                      // [32 * 68] = 8,704 B

    const uint start = expert_offsets[e];
    const uint K = p.inter_dim;
    const uint64_t expert_bytes = (uint64_t)p.hidden_dim * K * 2ULL;
    device const uchar* e_ptr = w_base + p.w_offset + (uint64_t)e * expert_bytes;
    const bool e_fast16 = ((((ulong)e_ptr & 15ULL) == 0ULL) && ((K & 7U) == 0U));
    const bool x_fast16 = ((((ulong)slot_inter & 15ULL) == 0ULL) && ((K & 7U) == 0U));
    const bool out_fast16 = ((((ulong)slot_out & 15ULL) == 0ULL) && ((p.hidden_dim & 7U) == 0U));

    const uint row32 = tid >> 2;         // 0..31
    const uint col8 = (tid & 3U) << 3;   // 0, 8, 16, 24
    const uint out_r0 = tid >> 3;        // 0..15
    const uint out_c8 = (tid & 7U) << 3; // 0, 8..56
    const uint sg_m = (simd_id >> 1) * 32U;
    const uint sg_n = (simd_id & 1U) * 32U;

    for (uint base = 0; base < cnt; base += 64U) {
        const uint chunk = min(64U, cnt - base);
        const uint lm0 = row32;
        const uint lm1 = 32U + row32;
        const uint slot0 = (lm0 < chunk) ? sorted_slots[start + base + lm0] : 0U;
        const uint slot1 = (lm1 < chunk) ? sorted_slots[start + base + lm1] : 0U;

        simdgroup_matrix<float, 8, 8> mc[4][4];
        for (uint i = 0; i < 4U; ++i) {
            for (uint j = 0; j < 4U; ++j) mc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint k0 = 0; k0 < K; k0 += 32U) {
            if (x_fast16 && k0 + col8 + 7U < K) {
                *(threadgroup uint4*)(Xs + lm0 * 40U + col8) = (lm0 < chunk)
                    ? *(device const uint4*)(slot_inter + (uint64_t)slot0 * K + k0 + col8) : uint4(0U);
                *(threadgroup uint4*)(Xs + lm1 * 40U + col8) = (lm1 < chunk)
                    ? *(device const uint4*)(slot_inter + (uint64_t)slot1 * K + k0 + col8) : uint4(0U);
            } else {
                for (uint c = 0; c < 8U; ++c) {
                    uint kc = k0 + col8 + c;
                    Xs[lm0 * 40U + col8 + c] = (lm0 < chunk && kc < K) ? slot_inter[(uint64_t)slot0 * K + kc] : bfloat(0.0f);
                    Xs[lm1 * 40U + col8 + c] = (lm1 < chunk && kc < K) ? slot_inter[(uint64_t)slot1 * K + kc] : bfloat(0.0f);
                }
            }

            uint dr0 = d0 + lm0;
            uint dr1 = d0 + lm1;
            if (dr0 < p.hidden_dim) {
                device const uchar* p0 = e_ptr + (uint64_t)dr0 * K * 2ULL;
                if (e_fast16 && k0 + col8 + 7U < K) {
                    *(threadgroup uint4*)(Ws + lm0 * 40U + col8) = *(device const uint4*)(p0 + (uint64_t)(k0 + col8) * 2ULL);
                } else {
                    for (uint c = 0; c < 8U; ++c) {
                        uint kc = k0 + col8 + c;
                        Ws[lm0 * 40U + col8 + c] = (kc < K) ? bfloat(read_bf16_elem(p0, kc)) : bfloat(0.0f);
                    }
                }
            } else {
                *(threadgroup uint4*)(Ws + lm0 * 40U + col8) = uint4(0U);
            }
            if (dr1 < p.hidden_dim) {
                device const uchar* p1 = e_ptr + (uint64_t)dr1 * K * 2ULL;
                if (e_fast16 && k0 + col8 + 7U < K) {
                    *(threadgroup uint4*)(Ws + lm1 * 40U + col8) = *(device const uint4*)(p1 + (uint64_t)(k0 + col8) * 2ULL);
                } else {
                    for (uint c = 0; c < 8U; ++c) {
                        uint kc = k0 + col8 + c;
                        Ws[lm1 * 40U + col8 + c] = (kc < K) ? bfloat(read_bf16_elem(p1, kc)) : bfloat(0.0f);
                    }
                }
            } else {
                *(threadgroup uint4*)(Ws + lm1 * 40U + col8) = uint4(0U);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 32U; ks += 8U) {
                simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                for (uint i = 0; i < 4U; ++i) simdgroup_load(ma[i], Xs + (sg_m + i * 8U) * 40U + ks, 40, ulong2(0, 0), false);
                for (uint j = 0; j < 4U; ++j) simdgroup_load(mb[j], Ws + (sg_n + j * 8U) * 40U + ks, 40, ulong2(0, 0), true);
                for (uint i = 0; i < 4U; ++i) {
                    for (uint j = 0; j < 4U; ++j) simdgroup_multiply_accumulate(mc[i][j], ma[i], mb[j], mc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Half 0: rows 0..31
        if (simd_id < 2U) {
            for (uint i = 0; i < 4U; ++i) {
                for (uint j = 0; j < 4U; ++j) {
                    simdgroup_store(mc[i][j], Cs + (i * 8U) * 68U + (sg_n + j * 8U), 68, ulong2(0, 0), false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint hr = 0; hr < 2U; ++hr) {
            uint r = hr * 16U + out_r0;
            if (r < chunk && d0 + out_c8 < p.hidden_dim) {
                uint s = sorted_slots[start + base + r];
                bfloat4 v0 = bfloat4(
                    bfloat(Cs[r * 68U + out_c8 + 0U]), bfloat(Cs[r * 68U + out_c8 + 1U]),
                    bfloat(Cs[r * 68U + out_c8 + 2U]), bfloat(Cs[r * 68U + out_c8 + 3U])
                );
                bfloat4 v1 = bfloat4(
                    bfloat(Cs[r * 68U + out_c8 + 4U]), bfloat(Cs[r * 68U + out_c8 + 5U]),
                    bfloat(Cs[r * 68U + out_c8 + 6U]), bfloat(Cs[r * 68U + out_c8 + 7U])
                );
                device bfloat* dst = slot_out + (uint64_t)s * p.hidden_dim + d0 + out_c8;
                if (out_fast16 && d0 + out_c8 + 7U < p.hidden_dim) {
                    *(device uint4*)dst = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
                } else {
                    for (uint c = 0; c < 4U; ++c) {
                        if (d0 + out_c8 + c < p.hidden_dim) dst[c] = v0[c];
                        if (d0 + out_c8 + 4U + c < p.hidden_dim) dst[4U + c] = v1[c];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Half 1: rows 32..63
        if (chunk > 32U) {
            if (simd_id >= 2U) {
                for (uint i = 0; i < 4U; ++i) {
                    for (uint j = 0; j < 4U; ++j) {
                        simdgroup_store(mc[i][j], Cs + (i * 8U) * 68U + (sg_n + j * 8U), 68, ulong2(0, 0), false);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint hr = 0; hr < 2U; ++hr) {
                uint r = hr * 16U + out_r0;
                if (32U + r < chunk && d0 + out_c8 < p.hidden_dim) {
                    uint s = sorted_slots[start + base + 32U + r];
                    bfloat4 v0 = bfloat4(
                        bfloat(Cs[r * 68U + out_c8 + 0U]), bfloat(Cs[r * 68U + out_c8 + 1U]),
                        bfloat(Cs[r * 68U + out_c8 + 2U]), bfloat(Cs[r * 68U + out_c8 + 3U])
                    );
                    bfloat4 v1 = bfloat4(
                        bfloat(Cs[r * 68U + out_c8 + 4U]), bfloat(Cs[r * 68U + out_c8 + 5U]),
                        bfloat(Cs[r * 68U + out_c8 + 6U]), bfloat(Cs[r * 68U + out_c8 + 7U])
                    );
                    device bfloat* dst = slot_out + (uint64_t)s * p.hidden_dim + d0 + out_c8;
                    if (out_fast16 && d0 + out_c8 + 7U < p.hidden_dim) {
                        *(device uint4*)dst = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
                    } else {
                        for (uint c = 0; c < 4U; ++c) {
                            if (d0 + out_c8 + c < p.hidden_dim) dst[c] = v0[c];
                            if (d0 + out_c8 + 4U + c < p.hidden_dim) dst[4U + c] = v1[c];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Indirect active-only version: grid.y = num_active (eliminates 90% empty TGs!)
kernel void moe_union_gate_up_swiglu_active_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device const uint32_t* expert_counts [[buffer(2)]],
    device const uint32_t* expert_offsets [[buffer(3)]],
    device const uint32_t* sorted_slots [[buffer(4)]],
    device bfloat* slot_inter [[buffer(5)]],
    constant MoeExpertParams& p [[buffer(6)]],
    device const uint32_t* active_experts [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[2560]; // 10,240 B shared across prefill/verify paths
    if (p.M >= 128U) {
        moe_prefill_gate_up_64x64_impl(active_experts[tgid.y], w_base, x, expert_counts, expert_offsets, sorted_slots, slot_inter, p, tgid.x, tid2.x, simd_id, smem);
        return;
    }
    threadgroup bfloat* Xs = (threadgroup bfloat*)smem;
    threadgroup bfloat* Ws = Xs + 64U * 40U;
    threadgroup float* Cs = (threadgroup float*)(Ws + 8U * 40U);
    moe_union_gate_up_swiglu_impl(active_experts[tgid.y], w_base, x, expert_counts, expert_offsets, sorted_slots, slot_inter, p, tgid.x, tid2.x, simd_lane, simd_id, Xs, Ws, Cs);
}

static inline void moe_union_down_impl(
    uint e,
    device const uchar* w_base,
    device const bfloat* slot_inter,
    device const uint32_t* expert_counts,
    device const uint32_t* expert_offsets,
    device const uint32_t* sorted_slots,
    device bfloat* slot_out,
    constant MoeExpertParams& p,
    uint tgid_x,
    uint tid,
    uint simd_lane,
    uint simd_id,
    threadgroup bfloat* Xs, // [64 * 40] = 5,120 B
    threadgroup bfloat* Ws, // [8 * 40]  = 640 B
    threadgroup float* Cs   // [64 * 12] = 3,072 B
) {
    const uint cnt = expert_counts[e];
    if (cnt == 0) return;

    const uint d0 = tgid_x * 8U;
    if (d0 >= p.hidden_dim) return;

    const uint start = expert_offsets[e];
    const uint K = p.inter_dim; // 512
    const uint64_t expert_bytes = (uint64_t)p.hidden_dim * K * 2ULL;
    device const uchar* e_ptr = w_base + p.w_offset + (uint64_t)e * expert_bytes;

    // MMA tiled path for cnt >= 8: BM=64 tokens x BN=8 hidden rows, BK=32
    if (cnt >= 8U) {
        const bool e_fast16 = ((((ulong)e_ptr & 15ULL) == 0ULL) && ((K & 7U) == 0U));
        const bool x_fast16 = ((((ulong)slot_inter & 15ULL) == 0ULL) && ((K & 7U) == 0U));
        const uint x_row_base = tid >> 2;        // 0..31
        const uint x_col8 = (tid & 3U) << 3;     // 0, 8, 16, 24
        const uint sg_m = simd_id * 16U;
        const uint c_col = tid & 3U;             // 0..3

        for (uint base = 0; base < cnt; base += 64U) {
            const uint chunk = min(64U, cnt - base);
            const uint lm0 = x_row_base;
            const uint lm1 = 32U + x_row_base;
            const uint slot0 = (lm0 < chunk) ? sorted_slots[start + base + lm0] : 0U;
            const uint slot1 = (lm1 < chunk) ? sorted_slots[start + base + lm1] : 0U;

            simdgroup_matrix<float, 8, 8> mc0(0.0f);
            simdgroup_matrix<float, 8, 8> mc1(0.0f);

            for (uint k0 = 0; k0 < K; k0 += 32U) {
                if (x_fast16 && k0 + x_col8 + 7U < K) {
                    if (lm0 < chunk) {
                        *(threadgroup uint4*)(Xs + lm0 * 40U + x_col8) =
                            *(device const uint4*)(slot_inter + (uint64_t)slot0 * K + k0 + x_col8);
                    } else {
                        *(threadgroup uint4*)(Xs + lm0 * 40U + x_col8) = uint4(0U);
                    }
                    if (lm1 < chunk) {
                        *(threadgroup uint4*)(Xs + lm1 * 40U + x_col8) =
                            *(device const uint4*)(slot_inter + (uint64_t)slot1 * K + k0 + x_col8);
                    } else {
                        *(threadgroup uint4*)(Xs + lm1 * 40U + x_col8) = uint4(0U);
                    }
                } else {
                    for (uint c = 0; c < 8U; ++c) {
                        uint kc = k0 + x_col8 + c;
                        Xs[lm0 * 40U + x_col8 + c] = (lm0 < chunk && kc < K)
                            ? slot_inter[(uint64_t)slot0 * K + kc] : bfloat(0.0f);
                        Xs[lm1 * 40U + x_col8 + c] = (lm1 < chunk && kc < K)
                            ? slot_inter[(uint64_t)slot1 * K + kc] : bfloat(0.0f);
                    }
                }

                if (tid < 32U) {
                    uint wr = tid >> 2;         // 0..7
                    uint wc8 = (tid & 3U) << 3; // 0, 8, 16, 24
                    uint row_d = d0 + wr;
                    threadgroup bfloat* w_dst = Ws + wr * 40U + wc8;
                    if (row_d < p.hidden_dim) {
                        device const uchar* rptr = e_ptr + (uint64_t)row_d * K * 2ULL;
                        if (e_fast16 && k0 + wc8 + 7U < K) {
                            *(threadgroup uint4*)w_dst = *(device const uint4*)(rptr + (uint64_t)(k0 + wc8) * 2ULL);
                        } else {
                            for (uint c = 0; c < 8U; ++c) {
                                uint kc = k0 + wc8 + c;
                                w_dst[c] = (kc < K) ? bfloat(read_bf16_elem(rptr, kc)) : bfloat(0.0f);
                            }
                        }
                    } else {
                        *(threadgroup uint4*)w_dst = uint4(0U);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint ks = 0; ks < 32U; ks += 8U) {
                    simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb;
                    simdgroup_load(ma0, Xs + (sg_m + 0U) * 40U + ks, 40, ulong2(0, 0), false);
                    simdgroup_load(ma1, Xs + (sg_m + 8U) * 40U + ks, 40, ulong2(0, 0), false);
                    simdgroup_load(mb, Ws + ks, 40, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(mc0, ma0, mb, mc0);
                    simdgroup_multiply_accumulate(mc1, ma1, mb, mc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(mc0, Cs + (sg_m + 0U) * 12U, 12, ulong2(0, 0), false);
            simdgroup_store(mc1, Cs + (sg_m + 8U) * 12U, 12, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lm0 < chunk) {
                uint64_t out0 = (uint64_t)slot0 * p.hidden_dim;
                if (d0 + c_col < p.hidden_dim)      slot_out[out0 + d0 + c_col]      = bfloat(Cs[lm0 * 12U + c_col]);
                if (d0 + c_col + 4U < p.hidden_dim) slot_out[out0 + d0 + c_col + 4U] = bfloat(Cs[lm0 * 12U + c_col + 4U]);
            }
            if (lm1 < chunk) {
                uint64_t out1 = (uint64_t)slot1 * p.hidden_dim;
                if (d0 + c_col < p.hidden_dim)      slot_out[out1 + d0 + c_col]      = bfloat(Cs[lm1 * 12U + c_col]);
                if (d0 + c_col + 4U < p.hidden_dim) slot_out[out1 + d0 + c_col + 4U] = bfloat(Cs[lm1 * 12U + c_col + 4U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint row0 = (tgid_x * 4 + simd_id) * 2;
    if (row0 >= p.hidden_dim) return;

    const uint K8 = K >> 3;
    device const uchar* rp0 = e_ptr + (uint64_t)(row0 + 0) * K * 2ULL;
    device const uchar* rp1 = (row0 + 1 < p.hidden_dim) ? (e_ptr + (uint64_t)(row0 + 1) * K * 2ULL) : rp0;
    const bool fast16 = ((((ulong)rp0 & 15ULL) == 0ULL) && ((K & 7U) == 0U));

    if (cnt == 1) {
        uint s = sorted_slots[start];
        float a0 = 0.0f, a1 = 0.0f;
        if (fast16) {
            device const uint4* x4 = (device const uint4*)(slot_inter + (uint64_t)s * K);
            device const uint4* w0 = (device const uint4*)rp0;
            device const uint4* w1 = (device const uint4*)rp1;
            for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
                uint4 xr = x4[k8];
                float4 fx0 = float4(as_type<bfloat4>(xr.xy)), fx1 = float4(as_type<bfloat4>(xr.zw));
                uint4 wr0 = w0[k8];
                a0 += dot(float4(as_type<bfloat4>(wr0.xy)), fx0) + dot(float4(as_type<bfloat4>(wr0.zw)), fx1);
                uint4 wr1 = w1[k8];
                a1 += dot(float4(as_type<bfloat4>(wr1.xy)), fx0) + dot(float4(as_type<bfloat4>(wr1.zw)), fx1);
            }
        } else {
            for (uint k = simd_lane; k < K; k += 32) {
                float fx = float(slot_inter[(uint64_t)s * K + k]);
                a0 += read_bf16_elem(rp0, k) * fx;
                a1 += read_bf16_elem(rp1, k) * fx;
            }
        }
        float s0 = simd_sum(a0), s1 = simd_sum(a1);
        if (simd_lane == 0) {
            uint64_t out_base = (uint64_t)s * p.hidden_dim;
            if (row0 + 0 < p.hidden_dim) slot_out[out_base + row0 + 0] = bfloat(s0);
            if (row0 + 1 < p.hidden_dim) slot_out[out_base + row0 + 1] = bfloat(s1);
        }
        return;
    }

    constexpr uint B = 4;
    for (uint base = 0; base < cnt; base += B) {
        uint chunk = min(B, cnt - base);
        uint slots[B];
        float a0[B], a1[B];
        for (uint b = 0; b < B; ++b) {
            a0[b] = 0.0f; a1[b] = 0.0f;
            slots[b] = (b < chunk) ? sorted_slots[start + base + b] : 0U;
        }

        if (fast16) {
            device const uint4* w0 = (device const uint4*)rp0;
            device const uint4* w1 = (device const uint4*)rp1;
            for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
                uint4 wr0 = w0[k8];
                float4 w0a = float4(as_type<bfloat4>(wr0.xy)), w0b = float4(as_type<bfloat4>(wr0.zw));
                for (uint b = 0; b < chunk; ++b) {
                    uint4 xr = ((device const uint4*)(slot_inter + (uint64_t)slots[b] * K))[k8];
                    a0[b] += dot(w0a, float4(as_type<bfloat4>(xr.xy))) + dot(w0b, float4(as_type<bfloat4>(xr.zw)));
                }
                uint4 wr1 = w1[k8];
                float4 w1a = float4(as_type<bfloat4>(wr1.xy)), w1b = float4(as_type<bfloat4>(wr1.zw));
                for (uint b = 0; b < chunk; ++b) {
                    uint4 xr = ((device const uint4*)(slot_inter + (uint64_t)slots[b] * K))[k8];
                    a1[b] += dot(w1a, float4(as_type<bfloat4>(xr.xy))) + dot(w1b, float4(as_type<bfloat4>(xr.zw)));
                }
            }
        } else if ((((ulong)rp0 & 1ULL) == 0ULL) && ((K & 7U) == 0U)) {
            for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
                float4 w0a, w0b, w1a, w1b;
                load_8bf_aligned2(rp0, k8, w0a, w0b);
                load_8bf_aligned2(rp1, k8, w1a, w1b);
                for (uint b = 0; b < chunk; ++b) {
                    uint4 xr = ((device const uint4*)(slot_inter + (uint64_t)slots[b] * K))[k8];
                    float4 fx0 = float4(as_type<bfloat4>(xr.xy)), fx1 = float4(as_type<bfloat4>(xr.zw));
                    a0[b] += dot(w0a, fx0) + dot(w0b, fx1);
                    a1[b] += dot(w1a, fx0) + dot(w1b, fx1);
                }
            }
        } else {
            for (uint k = simd_lane; k < K; k += 32) {
                float fw0 = read_bf16_elem(rp0, k);
                float fw1 = read_bf16_elem(rp1, k);
                for (uint b = 0; b < chunk; ++b) {
                    float fx = float(slot_inter[(uint64_t)slots[b] * K + k]);
                    a0[b] += fw0 * fx;
                    a1[b] += fw1 * fx;
                }
            }
        }

        for (uint b = 0; b < chunk; ++b) {
            float s0 = simd_sum(a0[b]);
            float s1 = simd_sum(a1[b]);
            if (simd_lane == 0) {
                uint64_t out_base = (uint64_t)slots[b] * p.hidden_dim;
                if (row0 + 0 < p.hidden_dim) slot_out[out_base + row0 + 0] = bfloat(s0);
                if (row0 + 1 < p.hidden_dim) slot_out[out_base + row0 + 1] = bfloat(s1);
            }
        }
    }
}

// Grid: (hidden_dim / 8, num_experts, 1) = (256, 256, 1), 128 threads/TG (4 SGs x 2 rows/SG)
kernel void moe_union_down_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* slot_inter [[buffer(1)]],     // [M * top_k, inter_dim]
    device const uint32_t* expert_counts [[buffer(2)]],
    device const uint32_t* expert_offsets [[buffer(3)]],
    device const uint32_t* sorted_slots [[buffer(4)]],
    device bfloat* slot_out [[buffer(5)]],             // [M * top_k, hidden_dim]
    constant MoeExpertParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat Xs[64 * 40];
    threadgroup bfloat Ws[8 * 40];
    threadgroup float Cs[64 * 12];
    moe_union_down_impl(tgid.y, w_base, slot_inter, expert_counts, expert_offsets, sorted_slots, slot_out, p, tgid.x, tid2.x, simd_lane, simd_id, Xs, Ws, Cs);
}

kernel void moe_union_down_active_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* slot_inter [[buffer(1)]],
    device const uint32_t* expert_counts [[buffer(2)]],
    device const uint32_t* expert_offsets [[buffer(3)]],
    device const uint32_t* sorted_slots [[buffer(4)]],
    device bfloat* slot_out [[buffer(5)]],
    constant MoeExpertParams& p [[buffer(6)]],
    device const uint32_t* active_experts [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[2560]; // 10,240 B shared across prefill/verify paths
    if (p.M >= 128U) {
        moe_prefill_down_64x64_impl(active_experts[tgid.y], w_base, slot_inter, expert_counts, expert_offsets, sorted_slots, slot_out, p, tgid.x, tid2.x, simd_id, smem);
        return;
    }
    threadgroup bfloat* Xs = (threadgroup bfloat*)smem;
    threadgroup bfloat* Ws = Xs + 64U * 40U;
    threadgroup float* Cs = (threadgroup float*)(Ws + 8U * 40U);
    moe_union_down_impl(active_experts[tgid.y], w_base, slot_inter, expert_counts, expert_offsets, sorted_slots, slot_out, p, tgid.x, tid2.x, simd_lane, simd_id, Xs, Ws, Cs);
}

// Grid: (ceil(hidden_dim / 256), M, 1), 256 threads/TG
kernel void moe_weighted_reduce_bf16(
    device const bfloat* slot_out [[buffer(0)]],        // [M * top_k, hidden_dim]
    device const float* topk_weights [[buffer(1)]],     // [M, top_k]
    device const bfloat* shared_out [[buffer(2)]],      // [M, hidden_dim]
    device const float* shared_gate_val [[buffer(3)]],  // [M]
    device bfloat* out [[buffer(4)]],                   // [M, hidden_dim]
    constant MoeExpertParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint m = gid.y;
    if (m >= p.M || d >= p.hidden_dim) return;

    float sum = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        float w = topk_weights[(uint64_t)m * p.top_k + k];
        sum += w * float(slot_out[((uint64_t)m * p.top_k + k) * p.hidden_dim + d]);
    }
    sum += shared_gate_val[m] * float(shared_out[(uint64_t)m * p.hidden_dim + d]);
    out[(uint64_t)m * p.hidden_dim + d] = bfloat(sum);
}
