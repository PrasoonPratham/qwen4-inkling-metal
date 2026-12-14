#include "common.metal"

// =============================================================================
// DFlash2 Parameter Structs (must match src/dflash2.mm byte-for-byte)
// =============================================================================

struct DFlash2EmbedParams {
    uint64_t w_offset;
    int32_t anchor_token_id;
    int32_t mask_token_id;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t _pad0;
};

struct DFlash2ScatterKvParams {
    uint64_t k_norm_offset;
    uint64_t cache_layer_elems;
    uint32_t n_tokens;
    uint32_t start_pos;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t window_size;
    float rope_theta;
    float eps;
    uint32_t _pad0;
};

struct DFlash2ConvParams {
    uint64_t base_offset;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t group_size;
    uint32_t side; // 0 = prepare, 1 = finish
};

struct DFlash2QkvParams {
    uint64_t q_offset;
    uint64_t k_offset;
    uint64_t v_offset;
    uint32_t M;
    uint32_t K;
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t _pad0;
};

struct DFlash2QkNormRopeParams {
    uint64_t q_norm_offset;
    uint64_t k_norm_offset;
    uint32_t block_size;
    uint32_t start_pos;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    float rope_theta;
    float eps;
    uint32_t _pad0;
};

struct DFlash2AttnParams {
    uint64_t cache_layer_elems;
    uint32_t block_size;
    uint32_t context_len;
    uint32_t sliding_window;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    float attn_scale;
    uint32_t _pad0;
};

struct DFlash2SwigluGemmParams {
    uint64_t gate_offset;
    uint64_t up_offset;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t _pad0;
};

struct DFlash2LmHeadTopKParams {
    uint64_t w_offset;
    uint32_t M;        // 7
    uint32_t N;        // vocab_size (248320)
    uint32_t K;        // hidden_size (2048)
    uint32_t num_tgs;  // 320
};

struct DFlash2WalkParams {
    uint64_t pred_cb_offset;
    uint64_t succ_cb_offset;
    int32_t anchor_token_id;
    uint32_t num_drafts; // 7
    uint32_t top_k;      // 16
    uint32_t rank;       // 256
    uint32_t vocab_size;
    uint32_t _pad0;
};

struct DFlash2DeviceOutput {
    int32_t tokens[8];
    float confidences[7];
    uint32_t _pad0;
};

// =============================================================================
// Helpers: Unaligned-safe BF16 load & Cody-Waite 2*pi RoPE reduction
// =============================================================================

static inline bfloat dflash2_read_bf16(device const uchar* base, uint64_t elem_idx) {
    device const uchar* ptr = base + elem_idx * 2ULL;
    if ((((ulong)ptr) & 1ULL) == 0ULL) {
        return *(device const bfloat*)ptr;
    }
    return read_bf16_unaligned(ptr);
}

// Q16.48 RoPE sin/cos is provided by rope_sincos_q48() in common.metal.

// =============================================================================
// 1. Block-8 Embedding Initialization (anchor at 0, <|MASK|> at 1..7)
// =============================================================================

kernel void dflash2_embed_block8(
    device const uchar* w_base [[buffer(0)]],
    device bfloat* residual [[buffer(1)]],
    constant DFlash2EmbedParams& p [[buffer(2)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.hidden_size) return;

    device const uchar* emb_base = w_base + p.w_offset;
    bfloat e_anchor = bfloat(0.0f);
    bfloat e_mask = bfloat(0.0f);

    if (p.anchor_token_id >= 0 && (uint32_t)p.anchor_token_id < p.vocab_size) {
        e_anchor = dflash2_read_bf16(emb_base, (uint64_t)p.anchor_token_id * p.hidden_size + d);
    }
    if (p.mask_token_id >= 0 && (uint32_t)p.mask_token_id < p.vocab_size) {
        e_mask = dflash2_read_bf16(emb_base, (uint64_t)p.mask_token_id * p.hidden_size + d);
    }

    residual[d] = e_anchor;
    for (uint m = 1; m < p.block_size; ++m) {
        residual[(uint64_t)m * p.hidden_size + d] = e_mask;
    }
}

// =============================================================================
// 2. Context KV Injection: k_norm (w * norm) + 128-dim RoPE + Ring Scatter
//    Grid: (n_tokens * num_kv_heads) TGs, 64 threads/TG (2 simdgroups)
// =============================================================================

kernel void dflash2_norm_rope_scatter_kv(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device const uchar* w_base [[buffer(2)]],
    device bfloat* ctx_k_cache [[buffer(3)]],
    device bfloat* ctx_v_cache [[buffer(4)]],
    constant DFlash2ScatterKvParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint total_heads = p.n_tokens * p.num_kv_heads;
    if (tgid >= total_heads || tid >= 64) return;

    const uint tok = tgid / p.num_kv_heads;
    const uint head = tgid % p.num_kv_heads;
    const uint half_dim = p.head_dim >> 1; // 64
    const uint64_t in_off = ((uint64_t)tok * p.num_kv_heads + head) * p.head_dim;

    float x0 = float(k_in[in_off + tid]);
    float x1 = float(k_in[in_off + tid + half_dim]);

    threadgroup float sg_sum[2];
    float s = simd_sum(x0 * x0 + x1 * x1);
    if (simd_lane == 0) sg_sum[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt((sg_sum[0] + sg_sum[1]) / float(p.head_dim) + p.eps);
    device const uchar* k_norm_w = w_base + p.k_norm_offset;
    const float w0 = float(dflash2_read_bf16(k_norm_w, tid));
    const float w1 = float(dflash2_read_bf16(k_norm_w, tid + half_dim));

    x0 = (x0 * inv_rms) * w0;
    x1 = (x1 * inv_rms) * w1;

    float c, sn;
    rope_sincos_q48(p.start_pos + tok, tid, p.head_dim, p.rope_theta, c, sn);
    const float rx0 = x0 * c - x1 * sn;
    const float rx1 = x1 * c + x0 * sn;

    const uint32_t slot = (p.start_pos + tok) & (p.window_size - 1U);
    const uint64_t dst_off = p.cache_layer_elems + ((uint64_t)slot * p.num_kv_heads + head) * p.head_dim;

    ctx_k_cache[dst_off + tid] = bfloat(rx0);
    ctx_k_cache[dst_off + tid + half_dim] = bfloat(rx1);
    ctx_v_cache[dst_off + tid] = v_in[in_off + tid];
    ctx_v_cache[dst_off + tid + half_dim] = v_in[in_off + tid + half_dim];
}

// =============================================================================
// 3. Grouped Causal Depthwise Dynamic Conv (k = 2, g = 16, num_groups = 128)
// =============================================================================

kernel void dflash2_dyn_conv(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* coeffs [[buffer(1)]],
    device const uchar* w_base [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant DFlash2ConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint ch = gid.x;
    const uint pos = gid.y;
    if (ch >= p.hidden_size || pos >= p.block_size) return;

    const uint num_groups = p.hidden_size / p.group_size;
    const uint grp = ch / p.group_size;
    const uint side = p.side;

    device const uchar* base_ptr = w_base + p.base_offset;
    const uint64_t b0_idx = (uint64_t)side * 2ULL * p.hidden_size + ch;
    const uint64_t b1_idx = b0_idx + p.hidden_size;

    const uint64_t c0_idx = ((uint64_t)pos * 2ULL + side) * 2ULL * num_groups + grp;
    const float k0 = float(dflash2_read_bf16(base_ptr, b0_idx)) + float(coeffs[c0_idx]);

    float acc = k0 * float(x[(uint64_t)pos * p.hidden_size + ch]);
    if (pos >= 1U) {
        const uint64_t c1_idx = c0_idx + num_groups;
        const float k1 = float(dflash2_read_bf16(base_ptr, b1_idx)) + float(coeffs[c1_idx]);
        acc += k1 * float(x[(uint64_t)(pos - 1U) * p.hidden_size + ch]);
    }
    y[(uint64_t)pos * p.hidden_size + ch] = bfloat(acc);
}

kernel void dflash2_silu_mul_split_m8(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant SiluMulParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint total4 = (p.M * p.inter_dim) >> 2;
    if (tid >= total4) return;
    const float4 g = float4(((device const bfloat4*)gate)[tid]);
    const float4 u = float4(((device const bfloat4*)up)[tid]);
    const float4 s = (g / (1.0f + exp(-g))) * u;
    ((device bfloat4*)out)[tid] = bfloat4(s);
}

// Fused dyn_conv(side=1) + residual += act + RMSNorm(w * norm) -> eliminates act_buf roundtrip & 10 barriers!
// Grid: block_size (8) TGs, 256 threads/TG
struct DFlash2ConvFinishNormParams {
    uint64_t base_offset;
    uint64_t norm_w_offset;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t group_size;
    float eps;
};

kernel void dflash2_dyn_conv_finish_add_rmsnorm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* coeffs [[buffer(1)]],
    device const uchar* w_base [[buffer(2)]],
    device bfloat* residual [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant DFlash2ConvFinishNormParams& p [[buffer(5)]],
    uint pos [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (pos >= p.block_size) return;

    const uint D = p.hidden_size;
    const uint num_groups = D / p.group_size;
    device const uchar* base_ptr = w_base + p.base_offset;
    device const uchar* norm_ptr = w_base + p.norm_w_offset;

    const uint64_t b0_base = 2ULL * D; // side = 1
    const uint64_t b1_base = 3ULL * D;
    const uint64_t c0_base = ((uint64_t)pos * 2ULL + 1ULL) * 2ULL * num_groups;
    const uint64_t c1_base = c0_base + num_groups;
    const uint64_t row_off = (uint64_t)pos * D;
    const uint64_t prev_off = (pos >= 1U) ? ((uint64_t)(pos - 1U) * D) : 0ULL;

    float sum_sq = 0.0f;
    for (uint ch = tid; ch < D; ch += 256U) {
        const uint grp = ch / p.group_size;
        const float k0 = float(dflash2_read_bf16(base_ptr, b0_base + ch)) + float(coeffs[c0_base + grp]);
        float conv_val = k0 * float(x[row_off + ch]);
        if (pos >= 1U) {
            const float k1 = float(dflash2_read_bf16(base_ptr, b1_base + ch)) + float(coeffs[c1_base + grp]);
            conv_val += k1 * float(x[prev_off + ch]);
        }
        const float res_val = float(residual[row_off + ch]) + conv_val;
        residual[row_off + ch] = bfloat(res_val);
        sum_sq += res_val * res_val;
    }

    threadgroup float sg_sums[8];
    const float sg_val = simd_sum(sum_sq);
    if (simd_lane == 0U) sg_sums[simd_id] = sg_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0U) {
        const float lane_val = (simd_lane < 8U) ? sg_sums[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0U) sg_sums[0] = rsqrt(total_sq / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_sums[0];
    for (uint ch = tid; ch < D; ch += 256U) {
        const float r = float(residual[row_off + ch]);
        const float w = float(dflash2_read_bf16(norm_ptr, ch));
        out[row_off + ch] = bfloat((r * inv_rms) * w);
    }
}

// =============================================================================
// 4. Optimized M<=8 Skinny Projections (4 SGs x 2 rows = 8 rows/TG for 40-core fill)
// =============================================================================

static inline void dflash2_skinny_2rows(
    device const uchar* rp0,
    device const uchar* rp1,
    device const bfloat* A,
    uint M,
    uint K,
    uint simd_lane,
    thread float (&acc0)[8],
    thread float (&acc1)[8]
) {
    const uint K8 = K >> 3;
    const bool aligned16 = ((((ulong)rp0 | (ulong)rp1) & 15ULL) == 0ULL) && ((K & 7U) == 0U) && ((((ulong)A) & 15ULL) == 0ULL);
    const bool even2_k8 = ((((ulong)rp0 | (ulong)rp1) & 1ULL) == 0ULL) && ((K & 7U) == 0U) && ((((ulong)A) & 15ULL) == 0ULL);

    for (uint m = 0; m < 8; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if (aligned16) {
        device const uint4* w4_0 = (device const uint4*)rp0;
        device const uint4* w4_1 = (device const uint4*)rp1;
        for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
            uint4 wr0 = w4_0[k8];
            uint4 wr1 = w4_1[k8];
            float4 fw0a = float4(as_type<bfloat4>(wr0.xy));
            float4 fw0b = float4(as_type<bfloat4>(wr0.zw));
            float4 fw1a = float4(as_type<bfloat4>(wr1.xy));
            float4 fw1b = float4(as_type<bfloat4>(wr1.zw));

            for (uint m = 0; m < M; ++m) {
                device const uint4* a4 = (device const uint4*)(A + (uint64_t)m * K);
                uint4 ar = a4[k8];
                float4 fa = float4(as_type<bfloat4>(ar.xy));
                float4 fb = float4(as_type<bfloat4>(ar.zw));
                acc0[m] += dot(fw0a, fa) + dot(fw0b, fb);
                acc1[m] += dot(fw1a, fa) + dot(fw1b, fb);
            }
        }
    } else if (even2_k8) {
        for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
            float4 fw0a, fw0b, fw1a, fw1b;
            load_8bf_aligned2(rp0, k8, fw0a, fw0b);
            load_8bf_aligned2(rp1, k8, fw1a, fw1b);

            for (uint m = 0; m < M; ++m) {
                device const uint4* a4 = (device const uint4*)(A + (uint64_t)m * K);
                uint4 ar = a4[k8];
                float4 fa = float4(as_type<bfloat4>(ar.xy));
                float4 fb = float4(as_type<bfloat4>(ar.zw));
                acc0[m] += dot(fw0a, fa) + dot(fw0b, fb);
                acc1[m] += dot(fw1a, fa) + dot(fw1b, fb);
            }
        }
    } else {
        for (uint k = simd_lane; k < K; k += 32) {
            float fw0 = float(read_bf16_unaligned(rp0 + (uint64_t)k * 2ULL));
            float fw1 = float(read_bf16_unaligned(rp1 + (uint64_t)k * 2ULL));
            for (uint m = 0; m < M; ++m) {
                float fa = float(A[(uint64_t)m * K + k]);
                acc0[m] += fw0 * fa;
                acc1[m] += fw1 * fa;
            }
        }
    }
}

// High-occupancy 1-row/SG (4 rows/TG, UNROLL2) GEMM for M <= 8, N <= 2048
kernel void dflash2_gemm_m8_4rows_unroll2(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid * 4U + simd_id;
    if (row >= p.N) return;

    const uint M = min(p.M, 8U);
    const uint K = p.K;
    const uint K8 = K >> 3;
    const uint64_t row_bytes = (uint64_t)K * 2ULL;
    device const uchar* rp = w_base + p.w_offset + (uint64_t)row * row_bytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const bool aligned16 = ((((ulong)rp) & 15ULL) == 0ULL) && ((K & 7U) == 0U) && ((((ulong)A) & 15ULL) == 0ULL);
    const bool even2_k8 = ((((ulong)rp) & 1ULL) == 0ULL) && ((K & 7U) == 0U) && ((((ulong)A) & 15ULL) == 0ULL);

    if (aligned16) {
        device const uint4* w4 = (device const uint4*)rp;
        uint k8 = simd_lane * 2U;
        for (; k8 + 1U < K8; k8 += 64U) {
            uint4 wr0 = w4[k8];
            uint4 wr1 = w4[k8 + 1U];
            float4 fw0 = float4(as_type<bfloat4>(wr0.xy));
            float4 fw1 = float4(as_type<bfloat4>(wr0.zw));
            float4 fw2 = float4(as_type<bfloat4>(wr1.xy));
            float4 fw3 = float4(as_type<bfloat4>(wr1.zw));
            for (uint m = 0; m < M; ++m) {
                device const uint4* a4 = (device const uint4*)(A + (uint64_t)m * K);
                uint4 ar0 = a4[k8];
                uint4 ar1 = a4[k8 + 1U];
                acc[m] += dot(fw0, float4(as_type<bfloat4>(ar0.xy)))
                        + dot(fw1, float4(as_type<bfloat4>(ar0.zw)))
                        + dot(fw2, float4(as_type<bfloat4>(ar1.xy)))
                        + dot(fw3, float4(as_type<bfloat4>(ar1.zw)));
            }
        }
        for (; k8 < K8; k8 += 32U) {
            uint4 wr0 = w4[k8];
            float4 fw0 = float4(as_type<bfloat4>(wr0.xy));
            float4 fw1 = float4(as_type<bfloat4>(wr0.zw));
            for (uint m = 0; m < M; ++m) {
                device const uint4* a4 = (device const uint4*)(A + (uint64_t)m * K);
                uint4 ar = a4[k8];
                acc[m] += dot(fw0, float4(as_type<bfloat4>(ar.xy)))
                        + dot(fw1, float4(as_type<bfloat4>(ar.zw)));
            }
        }
    } else if (even2_k8) {
        for (uint k8 = simd_lane; k8 < K8; k8 += 32U) {
            float4 fwa, fwb;
            load_8bf_aligned2(rp, k8, fwa, fwb);
            for (uint m = 0; m < M; ++m) {
                device const uint4* a4 = (device const uint4*)(A + (uint64_t)m * K);
                uint4 ar = a4[k8];
                acc[m] += dot(fwa, float4(as_type<bfloat4>(ar.xy)))
                        + dot(fwb, float4(as_type<bfloat4>(ar.zw)));
            }
        }
    } else {
        for (uint k = simd_lane; k < K; k += 32U) {
            float fw = float(read_bf16_unaligned(rp + (uint64_t)k * 2ULL));
            for (uint m = 0; m < M; ++m) {
                acc[m] += fw * float(A[(uint64_t)m * K + k]);
            }
        }
    }

    for (uint m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (simd_lane == 0U) {
            const uint64_t idx = (uint64_t)m * p.N + row;
            C[idx] = (p.add_residual != 0U) ? bfloat(float(C[idx]) + s) : bfloat(s);
        }
    }
}

// High-bandwidth 8 rows/TG (4 SGs x 2 rows) UNROLL2 GEMM -> FP32 for M <= 7 LM-head
kernel void dflash2_lm_head_m7_unroll2(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row0 = (tgid * 4U + simd_id) * 2U;
    if (row0 >= p.N) return;

    const uint M = min(p.M, 7U);
    const uint K = p.K;
    const uint K8 = K >> 3;
    const uint64_t row_bytes = (uint64_t)K * 2ULL;
    device const uchar* w_ptr0 = w_base + p.w_offset;
    device const uchar* rp0 = w_ptr0 + (uint64_t)row0 * row_bytes;
    device const uchar* rp1 = (row0 + 1U < p.N) ? (rp0 + row_bytes) : rp0;

    float acc0[7] = {0, 0, 0, 0, 0, 0, 0};
    float acc1[7] = {0, 0, 0, 0, 0, 0, 0};

    const bool aligned16 = ((((ulong)w_ptr0) & 15ULL) == 0ULL) && ((K & 7U) == 0U) && ((((ulong)A) & 15ULL) == 0ULL);
    const bool even2_k8 = ((((ulong)w_ptr0 | row_bytes) & 1ULL) == 0ULL) && ((K & 7U) == 0U) && ((((ulong)A) & 15ULL) == 0ULL);

    if (aligned16) {
        device const uint4* w4_0 = (device const uint4*)rp0;
        device const uint4* w4_1 = (device const uint4*)rp1;
        uint k8 = simd_lane * 2U;
        for (; k8 + 1U < K8; k8 += 64U) {
            uint4 wr0a = w4_0[k8];
            uint4 wr0b = w4_0[k8 + 1U];
            uint4 wr1a = w4_1[k8];
            uint4 wr1b = w4_1[k8 + 1U];
            float4 fw0a = float4(as_type<bfloat4>(wr0a.xy));
            float4 fw0b = float4(as_type<bfloat4>(wr0a.zw));
            float4 fw0c = float4(as_type<bfloat4>(wr0b.xy));
            float4 fw0d = float4(as_type<bfloat4>(wr0b.zw));
            float4 fw1a = float4(as_type<bfloat4>(wr1a.xy));
            float4 fw1b = float4(as_type<bfloat4>(wr1a.zw));
            float4 fw1c = float4(as_type<bfloat4>(wr1b.xy));
            float4 fw1d = float4(as_type<bfloat4>(wr1b.zw));
            for (uint m = 0; m < M; ++m) {
                device const uint4* a4 = (device const uint4*)(A + (uint64_t)m * K);
                uint4 ar0 = a4[k8];
                uint4 ar1 = a4[k8 + 1U];
                float4 fa0 = float4(as_type<bfloat4>(ar0.xy));
                float4 fb0 = float4(as_type<bfloat4>(ar0.zw));
                float4 fa1 = float4(as_type<bfloat4>(ar1.xy));
                float4 fb1 = float4(as_type<bfloat4>(ar1.zw));
                acc0[m] += dot(fw0a, fa0) + dot(fw0b, fb0) + dot(fw0c, fa1) + dot(fw0d, fb1);
                acc1[m] += dot(fw1a, fa0) + dot(fw1b, fb0) + dot(fw1c, fa1) + dot(fw1d, fb1);
            }
        }
        for (; k8 < K8; k8 += 32U) {
            uint4 wr0 = w4_0[k8];
            uint4 wr1 = w4_1[k8];
            float4 fw0a = float4(as_type<bfloat4>(wr0.xy));
            float4 fw0b = float4(as_type<bfloat4>(wr0.zw));
            float4 fw1a = float4(as_type<bfloat4>(wr1.xy));
            float4 fw1b = float4(as_type<bfloat4>(wr1.zw));
            for (uint m = 0; m < M; ++m) {
                device const uint4* a4 = (device const uint4*)(A + (uint64_t)m * K);
                uint4 ar = a4[k8];
                float4 fa = float4(as_type<bfloat4>(ar.xy));
                float4 fb = float4(as_type<bfloat4>(ar.zw));
                acc0[m] += dot(fw0a, fa) + dot(fw0b, fb);
                acc1[m] += dot(fw1a, fa) + dot(fw1b, fb);
            }
        }
    } else if (even2_k8) {
        for (uint k8 = simd_lane; k8 < K8; k8 += 32U) {
            float4 fw0a, fw0b, fw1a, fw1b;
            load_8bf_aligned2(rp0, k8, fw0a, fw0b);
            load_8bf_aligned2(rp1, k8, fw1a, fw1b);
            for (uint m = 0; m < M; ++m) {
                device const uint4* a4 = (device const uint4*)(A + (uint64_t)m * K);
                uint4 ar = a4[k8];
                float4 fa = float4(as_type<bfloat4>(ar.xy));
                float4 fb = float4(as_type<bfloat4>(ar.zw));
                acc0[m] += dot(fw0a, fa) + dot(fw0b, fb);
                acc1[m] += dot(fw1a, fa) + dot(fw1b, fb);
            }
        }
    } else {
        for (uint k = simd_lane; k < K; k += 32U) {
            float fw0 = float(read_bf16_unaligned(rp0 + (uint64_t)k * 2ULL));
            float fw1 = float(read_bf16_unaligned(rp1 + (uint64_t)k * 2ULL));
            for (uint m = 0; m < M; ++m) {
                float fa = float(A[(uint64_t)m * K + k]);
                acc0[m] += fw0 * fa;
                acc1[m] += fw1 * fa;
            }
        }
    }

    for (uint m = 0; m < M; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (simd_lane == 0U) {
            const uint64_t base_idx = (uint64_t)m * p.N;
            if (row0 + 0U < p.N) C[base_idx + row0 + 0U] = s0;
            if (row0 + 1U < p.N) C[base_idx + row0 + 1U] = s1;
        }
    }
}

// Standard dense GEMM for M <= 8 with 8 rows/TG (4 SGs x 2 rows)
kernel void dflash2_gemm_m8(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row0 = (tgid * 4U + simd_id) * 2U;
    if (row0 >= p.N) return;

    const uint M = min(p.M, 8U);
    const uint64_t row_bytes = (uint64_t)p.K * 2ULL;
    device const uchar* w_ptr0 = w_base + p.w_offset;
    device const uchar* rp0 = w_ptr0 + (uint64_t)row0 * row_bytes;
    device const uchar* rp1 = (row0 + 1U < p.N) ? (w_ptr0 + (uint64_t)(row0 + 1U) * row_bytes) : rp0;

    float acc0[8], acc1[8];
    dflash2_skinny_2rows(rp0, rp1, A, M, p.K, simd_lane, acc0, acc1);

    for (uint m = 0; m < M; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (simd_lane == 0) {
            const uint64_t base_idx = (uint64_t)m * p.N;
            if (p.add_residual != 0) {
                if (row0 + 0U < p.N) C[base_idx + row0 + 0U] = bfloat(float(C[base_idx + row0 + 0U]) + s0);
                if (row0 + 1U < p.N) C[base_idx + row0 + 1U] = bfloat(float(C[base_idx + row0 + 1U]) + s1);
            } else {
                if (row0 + 0U < p.N) C[base_idx + row0 + 0U] = bfloat(s0);
                if (row0 + 1U < p.N) C[base_idx + row0 + 1U] = bfloat(s1);
            }
        }
    }
}

// 8x32 MMA GEMM for M <= 8 using Apple9 simdgroup_matrix<bfloat, 8, 8>
// 4 simdgroups (128 threads/TG), each handling an 8x8 tile along N
template <typename OutT>
static inline void dflash2_gemm_mma_m8_impl(
    device const uchar* w_base,
    device const bfloat* A,
    device OutT* C,
    constant GemmParams& p,
    threadgroup bfloat* As,
    threadgroup bfloat* Bs,
    threadgroup float*  Cs,
    uint tgid,
    uint tid,
    uint simd_id
) {
    constexpr uint BM = 8;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 8;

    const uint n0 = tgid * BN;
    if (n0 >= p.N) return;

    const uint M = min(p.M, BM);

    simdgroup_matrix<float, 8, 8> mc(0.0f);

    const uint64_t row_bytes_w = (uint64_t)p.K * 2ULL;
    device const uchar* w_ptr0 = w_base + p.w_offset;
    const bool w_even2 = ((((ulong)w_ptr0 | row_bytes_w) & 1ULL) == 0ULL);

    const uint load_row = tid >> 2;        // 0..31
    const uint load_col = (tid & 3U) << 3; // 0, 8, 16, 24

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        if (tid < 32U) {
            threadgroup bfloat* as_dst = As + load_row * (BK + PAD) + load_col;
            if (load_row < M && k0 + load_col + 7U < p.K &&
                (((ulong)(A + (uint64_t)load_row * p.K + k0 + load_col) & 15ULL) == 0ULL)) {
                *(threadgroup uint4*)as_dst = *(device const uint4*)(A + (uint64_t)load_row * p.K + k0 + load_col);
            } else {
                for (uint c = 0; c < 8U; ++c) {
                    const uint gk = k0 + load_col + c;
                    as_dst[c] = (load_row < M && gk < p.K) ? A[(uint64_t)load_row * p.K + gk] : bfloat(0.0f);
                }
            }
        }

        const uint gn = n0 + load_row;
        threadgroup bfloat* bs_dst = Bs + load_row * (BK + PAD) + load_col;
        if (gn < p.N) {
            device const uchar* wr = w_ptr0 + (uint64_t)gn * row_bytes_w;
            if (k0 + load_col + 7U < p.K && (((ulong)(wr + (uint64_t)(k0 + load_col) * 2ULL) & 15ULL) == 0ULL)) {
                *(threadgroup uint4*)bs_dst = *(device const uint4*)(wr + (uint64_t)(k0 + load_col) * 2ULL);
            } else if (w_even2) {
                device const bfloat* wb = (device const bfloat*)wr;
                for (uint c = 0; c < 8U; ++c) {
                    const uint gk = k0 + load_col + c;
                    bs_dst[c] = (gk < p.K) ? wb[gk] : bfloat(0.0f);
                }
            } else {
                for (uint c = 0; c < 8U; ++c) {
                    const uint gk = k0 + load_col + c;
                    bs_dst[c] = (gk < p.K) ? read_bf16_unaligned(wr + (uint64_t)gk * 2ULL) : bfloat(0.0f);
                }
            }
        } else {
            for (uint c = 0; c < 8U; ++c) bs_dst[c] = bfloat(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK; ks += 8U) {
            simdgroup_matrix<bfloat, 8, 8> ma;
            simdgroup_matrix<bfloat, 8, 8> mb;
            simdgroup_load(ma, As + ks, BK + PAD, ulong2(0, 0), false);
            simdgroup_load(mb, Bs + (simd_id * 8U) * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, Cs + simd_id * 8U, BN + 4U, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128U) {
        const uint lm = idx >> 5;
        const uint ln = idx & 31U;
        const uint gn = n0 + ln;
        if (lm < M && gn < p.N) {
            const float val = Cs[lm * (BN + 4U) + ln];
            const uint64_t out_idx = (uint64_t)lm * p.N + gn;
            C[out_idx] = (p.add_residual != 0U) ? OutT(float(C[out_idx]) + val) : OutT(val);
        }
    }
}

kernel void dflash2_gemm_mma_m8(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[8 * 40];
    threadgroup bfloat Bs[32 * 40];
    threadgroup float  Cs[8 * 36];
    dflash2_gemm_mma_m8_impl<bfloat>(w_base, A, C, p, As, Bs, Cs, tgid, tid, simd_id);
}

kernel void dflash2_gemm_mma_m8_to_f32(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[8 * 40];
    threadgroup bfloat Bs[32 * 40];
    threadgroup float  Cs[8 * 36];
    dflash2_gemm_mma_m8_impl<float>(w_base, A, C, p, As, Bs, Cs, tgid, tid, simd_id);
}

// 8x16 MMA GEMM for M <= 8, N <= 2048 (2 simdgroups = 64 threads/TG -> 2x more TGs across 40 cores)
kernel void dflash2_gemm_mma_m8_bn16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 8;
    constexpr uint BN = 16;
    constexpr uint BK = 32;
    constexpr uint PAD = 8;

    const uint n0 = tgid * BN;
    if (n0 >= p.N) return;

    const uint M = min(p.M, BM);
    threadgroup bfloat As[BM * (BK + PAD)];
    threadgroup bfloat Bs[BN * (BK + PAD)];
    threadgroup float  Cs[BM * (BN + 4)];

    simdgroup_matrix<float, 8, 8> mc(0.0f);

    const uint64_t row_bytes_w = (uint64_t)p.K * 2ULL;
    device const uchar* w_ptr0 = w_base + p.w_offset;
    const bool w_even2 = ((((ulong)w_ptr0 | row_bytes_w) & 1ULL) == 0ULL);

    // 64 threads load 8x32 of A (32 threads x 8 = 256) and 16x32 of B (64 threads x 8 = 512)
    const uint a_row = tid >> 2;
    const uint a_col = (tid & 3U) << 3;
    const uint b_row = tid >> 2;        // 0..15
    const uint b_col = (tid & 3U) << 3; // 0, 8, 16, 24

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        if (tid < 32U) {
            threadgroup bfloat* as_dst = As + a_row * (BK + PAD) + a_col;
            if (a_row < M && k0 + a_col + 7U < p.K &&
                (((ulong)(A + (uint64_t)a_row * p.K + k0 + a_col) & 15ULL) == 0ULL)) {
                *(threadgroup uint4*)as_dst = *(device const uint4*)(A + (uint64_t)a_row * p.K + k0 + a_col);
            } else {
                for (uint c = 0; c < 8U; ++c) {
                    const uint gk = k0 + a_col + c;
                    as_dst[c] = (a_row < M && gk < p.K) ? A[(uint64_t)a_row * p.K + gk] : bfloat(0.0f);
                }
            }
        }

        const uint gn = n0 + b_row;
        threadgroup bfloat* bs_dst = Bs + b_row * (BK + PAD) + b_col;
        if (gn < p.N) {
            device const uchar* wr = w_ptr0 + (uint64_t)gn * row_bytes_w;
            if (k0 + b_col + 7U < p.K && (((ulong)(wr + (uint64_t)(k0 + b_col) * 2ULL) & 15ULL) == 0ULL)) {
                *(threadgroup uint4*)bs_dst = *(device const uint4*)(wr + (uint64_t)(k0 + b_col) * 2ULL);
            } else if (w_even2) {
                device const bfloat* wb = (device const bfloat*)wr;
                for (uint c = 0; c < 8U; ++c) {
                    const uint gk = k0 + b_col + c;
                    bs_dst[c] = (gk < p.K) ? wb[gk] : bfloat(0.0f);
                }
            } else {
                for (uint c = 0; c < 8U; ++c) {
                    const uint gk = k0 + b_col + c;
                    bs_dst[c] = (gk < p.K) ? read_bf16_unaligned(wr + (uint64_t)gk * 2ULL) : bfloat(0.0f);
                }
            }
        } else {
            for (uint c = 0; c < 8U; ++c) bs_dst[c] = bfloat(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK; ks += 8U) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, As + ks, BK + PAD, ulong2(0, 0), false);
            simdgroup_load(mb, Bs + (simd_id * 8U) * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, Cs + simd_id * 8U, BN + 4U, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 64U) {
        const uint lm = idx >> 4;
        const uint ln = idx & 15U;
        const uint gn = n0 + ln;
        if (lm < M && gn < p.N) {
            const float val = Cs[lm * (BN + 4U) + ln];
            const uint64_t out_idx = (uint64_t)lm * p.N + gn;
            C[out_idx] = (p.add_residual != 0U) ? bfloat(float(C[out_idx]) + val) : bfloat(val);
        }
    }
}

// 8x32 Fused Gate + Up + SiLU*mul MMA GEMM for M <= 8
kernel void dflash2_mlp_gate_up_silu_mma_m8(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant DFlash2SwigluGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 8;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 8;

    const uint n0 = tgid * BN;
    if (n0 >= p.N) return;

    const uint M = min(p.M, BM);
    threadgroup bfloat As[BM * (BK + PAD)];
    threadgroup bfloat Gs[BN * (BK + PAD)];
    threadgroup bfloat Us[BN * (BK + PAD)];
    threadgroup float  Cg[BM * (BN + 4)];
    threadgroup float  Cu[BM * (BN + 4)];

    simdgroup_matrix<float, 8, 8> mcg(0.0f);
    simdgroup_matrix<float, 8, 8> mcu(0.0f);

    const uint64_t row_bytes_w = (uint64_t)p.K * 2ULL;
    device const uchar* g_ptr0 = w_base + p.gate_offset;
    device const uchar* u_ptr0 = w_base + p.up_offset;
    const bool g_even2 = ((((ulong)g_ptr0 | row_bytes_w) & 1ULL) == 0ULL);
    const bool u_even2 = ((((ulong)u_ptr0 | row_bytes_w) & 1ULL) == 0ULL);

    const uint load_row = tid >> 2;
    const uint load_col = (tid & 3U) << 3;

    auto load_tile = [&](device const uchar* base_ptr, bool even2, uint gn, uint k0, threadgroup bfloat* dst) {
        if (gn < p.N) {
            device const uchar* wr = base_ptr + (uint64_t)gn * row_bytes_w;
            if (k0 + load_col + 7U < p.K && (((ulong)(wr + (uint64_t)(k0 + load_col) * 2ULL) & 15ULL) == 0ULL)) {
                *(threadgroup uint4*)dst = *(device const uint4*)(wr + (uint64_t)(k0 + load_col) * 2ULL);
            } else if (even2) {
                device const bfloat* wb = (device const bfloat*)wr;
                for (uint c = 0; c < 8U; ++c) {
                    const uint gk = k0 + load_col + c;
                    dst[c] = (gk < p.K) ? wb[gk] : bfloat(0.0f);
                }
            } else {
                for (uint c = 0; c < 8U; ++c) {
                    const uint gk = k0 + load_col + c;
                    dst[c] = (gk < p.K) ? read_bf16_unaligned(wr + (uint64_t)gk * 2ULL) : bfloat(0.0f);
                }
            }
        } else {
            for (uint c = 0; c < 8U; ++c) dst[c] = bfloat(0.0f);
        }
    };

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        if (tid < 32U) {
            threadgroup bfloat* as_dst = As + load_row * (BK + PAD) + load_col;
            if (load_row < M && k0 + load_col + 7U < p.K &&
                (((ulong)(A + (uint64_t)load_row * p.K + k0 + load_col) & 15ULL) == 0ULL)) {
                *(threadgroup uint4*)as_dst = *(device const uint4*)(A + (uint64_t)load_row * p.K + k0 + load_col);
            } else {
                for (uint c = 0; c < 8U; ++c) {
                    const uint gk = k0 + load_col + c;
                    as_dst[c] = (load_row < M && gk < p.K) ? A[(uint64_t)load_row * p.K + gk] : bfloat(0.0f);
                }
            }
        }

        const uint gn = n0 + load_row;
        const uint tile_off = load_row * (BK + PAD) + load_col;
        load_tile(g_ptr0, g_even2, gn, k0, Gs + tile_off);
        load_tile(u_ptr0, u_even2, gn, k0, Us + tile_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK; ks += 8U) {
            simdgroup_matrix<bfloat, 8, 8> ma, mg, mu;
            simdgroup_load(ma, As + ks, BK + PAD, ulong2(0, 0), false);
            simdgroup_load(mg, Gs + (simd_id * 8U) * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), true);
            simdgroup_load(mu, Us + (simd_id * 8U) * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mcg, ma, mg, mcg);
            simdgroup_multiply_accumulate(mcu, ma, mu, mcu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mcg, Cg + simd_id * 8U, BN + 4U, ulong2(0, 0), false);
    simdgroup_store(mcu, Cu + simd_id * 8U, BN + 4U, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128U) {
        const uint lm = idx >> 5;
        const uint ln = idx & 31U;
        const uint gn = n0 + ln;
        if (lm < M && gn < p.N) {
            const float gv = Cg[lm * (BN + 4U) + ln];
            const float uv = Cu[lm * (BN + 4U) + ln];
            out[(uint64_t)lm * p.N + gn] = bfloat(silu_f32(gv) * uv);
        }
    }
}

// Fused QKV projection for M <= 8 (Nq=2048, Nk=256, Nv=256 -> total 2560 rows, 320 TGs)
kernel void dflash2_qkv_proj_m8(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device bfloat* Q_out [[buffer(2)]],
    device bfloat* K_out [[buffer(3)]],
    device bfloat* V_out [[buffer(4)]],
    constant DFlash2QkvParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint total_N = p.Nq + p.Nk + p.Nv;
    const uint row0 = (tgid * 4U + simd_id) * 2U;
    if (row0 >= total_N) return;

    const uint M = min(p.M, 8U);
    const uint64_t row_bytes = (uint64_t)p.K * 2ULL;

    auto resolve_row = [&](uint r, thread device bfloat*& dst, thread uint& local_r, thread uint& stride_n) -> device const uchar* {
        if (r < p.Nq) {
            dst = Q_out;
            local_r = r;
            stride_n = p.Nq;
            return w_base + p.q_offset + (uint64_t)local_r * row_bytes;
        } else if (r < p.Nq + p.Nk) {
            dst = K_out;
            local_r = r - p.Nq;
            stride_n = p.Nk;
            return w_base + p.k_offset + (uint64_t)local_r * row_bytes;
        } else {
            dst = V_out;
            local_r = r - (p.Nq + p.Nk);
            stride_n = p.Nv;
            return w_base + p.v_offset + (uint64_t)local_r * row_bytes;
        }
    };

    device bfloat* dst0 = nullptr;
    device bfloat* dst1 = nullptr;
    uint lr0 = 0, lr1 = 0, sn0 = 0, sn1 = 0;
    device const uchar* rp0 = resolve_row(row0, dst0, lr0, sn0);
    device const uchar* rp1 = (row0 + 1U < total_N) ? resolve_row(row0 + 1U, dst1, lr1, sn1) : rp0;

    float acc0[8], acc1[8];
    dflash2_skinny_2rows(rp0, rp1, A, M, p.K, simd_lane, acc0, acc1);

    for (uint m = 0; m < M; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (simd_lane == 0) {
            dst0[(uint64_t)m * sn0 + lr0] = bfloat(s0);
            if (row0 + 1U < total_N) {
                dst1[(uint64_t)m * sn1 + lr1] = bfloat(s1);
            }
        }
    }
}

// Fused Gate + Up + SiLU*mul for M <= 8 (reads A once, reads gate_proj & up_proj, writes mlp_inter)
kernel void dflash2_mlp_gate_up_silu_m8(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant DFlash2SwigluGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid * 4U + simd_id;
    if (row >= p.N) return;

    const uint M = min(p.M, 8U);
    const uint K = p.K;
    const uint K8 = K >> 3;
    const uint64_t row_bytes = (uint64_t)K * 2ULL;
    device const uchar* gp = w_base + p.gate_offset + (uint64_t)row * row_bytes;
    device const uchar* up = w_base + p.up_offset + (uint64_t)row * row_bytes;

    float acc_g[8], acc_u[8];
    dflash2_skinny_2rows(gp, up, A, M, K, simd_lane, acc_g, acc_u);
    (void)K8;

    for (uint m = 0; m < M; ++m) {
        float sg = simd_sum(acc_g[m]);
        float su = simd_sum(acc_u[m]);
        if (simd_lane == 0) {
            out[(uint64_t)m * p.N + row] = bfloat(silu_f32(sg) * su);
        }
    }
}

// =============================================================================
// 5. Fused QK-Norm (w * norm) + 128-dim NeoX RoPE for Block-8
//    Grid: block_size * (num_q_heads + num_kv_heads) TGs, 64 threads/TG
// =============================================================================

kernel void dflash2_qk_norm_rope_m8(
    device bfloat* Q [[buffer(0)]],
    device bfloat* K [[buffer(1)]],
    device const uchar* w_base [[buffer(2)]],
    constant DFlash2QkNormRopeParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint heads_per_tok = p.num_q_heads + p.num_kv_heads;
    const uint total_tgs = p.block_size * heads_per_tok;
    if (tgid >= total_tgs || tid >= 64) return;

    const uint tok = tgid / heads_per_tok;
    const uint h_all = tgid % heads_per_tok;
    const bool is_q = (h_all < p.num_q_heads);
    const uint head = is_q ? h_all : (h_all - p.num_q_heads);
    const uint stride_heads = is_q ? p.num_q_heads : p.num_kv_heads;
    device bfloat* buf = is_q ? Q : K;
    device const uchar* norm_w = w_base + (is_q ? p.q_norm_offset : p.k_norm_offset);

    const uint half_dim = p.head_dim >> 1; // 64
    const uint64_t off = ((uint64_t)tok * stride_heads + head) * p.head_dim;

    float x0 = float(buf[off + tid]);
    float x1 = float(buf[off + tid + half_dim]);

    threadgroup float sg_sum[2];
    float s = simd_sum(x0 * x0 + x1 * x1);
    if (simd_lane == 0) sg_sum[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt((sg_sum[0] + sg_sum[1]) / float(p.head_dim) + p.eps);
    const float w0 = float(dflash2_read_bf16(norm_w, tid));
    const float w1 = float(dflash2_read_bf16(norm_w, tid + half_dim));

    x0 = (x0 * inv_rms) * w0;
    x1 = (x1 * inv_rms) * w1;

    float c, sn;
    rope_sincos_q48(p.start_pos + tok, tid, p.head_dim, p.rope_theta, c, sn);
    buf[off + tid] = bfloat(x0 * c - x1 * sn);
    buf[off + tid + half_dim] = bfloat(x1 * c + x0 * sn);
}

// =============================================================================
// 6. Causal Sliding-Window-2048 Attention for Block-8 (4 SGs x 32 lanes per (q, h))
//    Grid: (num_q_heads, block_size) TGs, 128 threads/TG
// =============================================================================

kernel void dflash2_swa_attn_m8(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* ctx_k_cache [[buffer(1)]],
    device const bfloat* ctx_v_cache [[buffer(2)]],
    device const bfloat* k_ephem [[buffer(3)]],
    device const bfloat* v_ephem [[buffer(4)]],
    device bfloat* attn_out [[buffer(5)]],
    constant DFlash2AttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint q_head = tgid.x;
    const uint q_idx = tgid.y;
    if (q_head >= p.num_q_heads || q_idx >= p.block_size) return;

    const uint kv_group = p.num_q_heads / p.num_kv_heads; // 8
    const uint kv_head = q_head / kv_group;
    const uint kv_stride = p.num_kv_heads * p.head_dim;   // 256

    // Load 4 dims per lane (32 * 4 = 128 == head_dim) into registers
    const uint d4 = simd_lane * 4U;
    const uint64_t q_off = ((uint64_t)q_idx * p.num_q_heads + q_head) * p.head_dim + d4;
    const float4 qv = float4(*(device const bfloat4*)(Q + q_off));

    const uint32_t pos_q = p.context_len + q_idx;
    const uint32_t min_pos = (pos_q >= (p.sliding_window - 1U)) ? (pos_q - (p.sliding_window - 1U)) : 0U;

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    // Context window [min_pos, context_len - 1]
    device const bfloat* ctx_k_base = ctx_k_cache + p.cache_layer_elems + kv_head * p.head_dim + d4;
    device const bfloat* ctx_v_base = ctx_v_cache + p.cache_layer_elems + kv_head * p.head_dim + d4;

    for (uint32_t pos_k = min_pos + simd_id; pos_k < p.context_len; pos_k += 4U) {
        const uint32_t slot = pos_k & (p.sliding_window - 1U);
        const uint64_t off = (uint64_t)slot * kv_stride;
        const float4 kv = float4(*(device const bfloat4*)(ctx_k_base + off));
        const float4 vv = float4(*(device const bfloat4*)(ctx_v_base + off));

        const float score = simd_sum(dot(qv, kv)) * p.attn_scale;
        const float m_new = max(m_sg, score);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        const float beta = exp(score - m_new);
        l_sg = l_sg * alpha + beta;
        o_sg = o_sg * alpha + beta * vv;
        m_sg = m_new;
    }

    // Ephemeral causal query tokens [0 .. q_idx]
    device const bfloat* eph_k_base = k_ephem + kv_head * p.head_dim + d4;
    device const bfloat* eph_v_base = v_ephem + kv_head * p.head_dim + d4;
    for (uint32_t j = simd_id; j <= q_idx; j += 4U) {
        const uint64_t off = (uint64_t)j * kv_stride;
        const float4 kv = float4(*(device const bfloat4*)(eph_k_base + off));
        const float4 vv = float4(*(device const bfloat4*)(eph_v_base + off));

        const float score = simd_sum(dot(qv, kv)) * p.attn_scale;
        const float m_new = max(m_sg, score);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        const float beta = exp(score - m_new);
        l_sg = l_sg * alpha + beta;
        o_sg = o_sg * alpha + beta * vv;
        m_sg = m_new;
    }

    // Combine the 4 simdgroups in threadgroup memory
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float4 tg_o[4][32];

    if (simd_lane == 0) {
        tg_m[simd_id] = m_sg;
        tg_l[simd_id] = l_sg;
    }
    tg_o[simd_id][simd_lane] = o_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float m_glob = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float4 o_glob = float4(0.0f);
        float l_glob = 0.0f;
        if (m_glob > -INFINITY) {
            for (uint sg = 0; sg < 4; ++sg) {
                if (tg_l[sg] > 0.0f) {
                    const float w = exp(tg_m[sg] - m_glob);
                    l_glob += w * tg_l[sg];
                    o_glob += w * tg_o[sg][simd_lane];
                }
            }
        }
        const float4 res = (l_glob > 0.0f) ? (o_glob / l_glob) : float4(0.0f);
        *(device bfloat4*)(attn_out + q_off) = bfloat4(res);
    }
}

// =============================================================================
// 7. Fast Exact Register Top-16 From FP32 Logits [M, N]
//    Stage 1: 128 chunks/row -> 8 elements/thread in registers, 16x argmax
//    Stage 2: 1 TG/row (256 threads x 8 elements = 2048 candidates), 16x argmax
// =============================================================================

static inline void dflash2_block_argmax_256(
    float my_v,
    int32_t my_id,
    threadgroup float* sg_vals,
    threadgroup int32_t* sg_ids,
    uint simd_lane,
    uint simd_id,
    thread float& out_v,
    thread int32_t& out_id
) {
    float bv = my_v;
    int32_t bi = my_id;
    for (uint offset = 16U; offset > 0U; offset >>= 1U) {
        const float ov = simd_shuffle_down(bv, offset);
        const int32_t oi = simd_shuffle_down(bi, offset);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    if (simd_lane == 0U) {
        sg_vals[simd_id] = bv;
        sg_ids[simd_id] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0U) {
        float fv = (simd_lane < 8U) ? sg_vals[simd_lane] : -INFINITY;
        int32_t fi = (simd_lane < 8U) ? sg_ids[simd_lane] : -1;
        for (uint offset = 4U; offset > 0U; offset >>= 1U) {
            const float ov = simd_shuffle_down(fv, offset);
            const int32_t oi = simd_shuffle_down(fi, offset);
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        if (simd_lane == 0U) {
            sg_vals[0] = fv;
            sg_ids[0] = fi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_v = sg_vals[0];
    out_id = sg_ids[0];
}

kernel void dflash2_topk16_stage1(
    device const float* logits [[buffer(0)]],       // [M, N]
    device float* stage1_vals [[buffer(1)]],        // [M, num_tgs, 16]
    device int32_t* stage1_ids [[buffer(2)]],       // [M, num_tgs, 16]
    constant DFlash2LmHeadTopKParams& p [[buffer(3)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],   // x = chunk (0..127), y = m
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint tgid = tgid2.x;
    const uint m = tgid2.y;
    const uint tid = tid2.x;
    if (tgid >= p.num_tgs || m >= p.M) return;

    device const float* row = logits + (uint64_t)m * p.N;
    const uint base = tgid * 2048U + tid;

    float vals[8];
    int32_t ids[8];
    for (uint s = 0U; s < 8U; ++s) {
        const uint idx = base + s * 256U;
        if (idx < p.N) {
            vals[s] = row[idx];
            ids[s] = int32_t(idx);
        } else {
            vals[s] = -INFINITY;
            ids[s] = -1;
        }
    }

    threadgroup float sg_vals[8];
    threadgroup int32_t sg_ids[8];

    const uint64_t out_base = ((uint64_t)m * p.num_tgs + tgid) * 16ULL;
    for (uint k = 0U; k < 16U; ++k) {
        float lv = -INFINITY;
        int32_t li = -1;
        uint lslot = 0U;
        for (uint s = 0U; s < 8U; ++s) {
            if (ids[s] >= 0 && (li < 0 || vals[s] > lv || (vals[s] == lv && ids[s] < li))) {
                lv = vals[s];
                li = ids[s];
                lslot = s;
            }
        }
        float best_v;
        int32_t best_id;
        dflash2_block_argmax_256(lv, li, sg_vals, sg_ids, simd_lane, simd_id, best_v, best_id);
        if (best_id >= 0 && li == best_id) {
            vals[lslot] = -INFINITY;
            ids[lslot] = -1;
        }
        if (tid == 0U) {
            stage1_vals[out_base + k] = best_v;
            stage1_ids[out_base + k] = best_id;
        }
    }
}

kernel void dflash2_lm_head_top16_stage2(
    device const float* stage1_vals [[buffer(0)]],
    device const int32_t* stage1_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],           // [M, 16]
    device int32_t* out_ids [[buffer(3)]],          // [M, 16]
    constant DFlash2LmHeadTopKParams& p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (m >= p.M) return;

    const uint total_cands = p.num_tgs * 16U;
    const uint64_t in_base = (uint64_t)m * total_cands;

    float vals[8];
    int32_t ids[8];
    for (uint s = 0U; s < 8U; ++s) {
        const uint idx = tid + s * 256U;
        if (idx < total_cands) {
            vals[s] = stage1_vals[in_base + idx];
            ids[s] = stage1_ids[in_base + idx];
        } else {
            vals[s] = -INFINITY;
            ids[s] = -1;
        }
    }

    threadgroup float sg_vals[8];
    threadgroup int32_t sg_ids[8];

    const uint64_t out_base = (uint64_t)m * 16ULL;
    for (uint k = 0U; k < 16U; ++k) {
        float lv = -INFINITY;
        int32_t li = -1;
        uint lslot = 0U;
        for (uint s = 0U; s < 8U; ++s) {
            if (ids[s] >= 0 && (li < 0 || vals[s] > lv || (vals[s] == lv && ids[s] < li))) {
                lv = vals[s];
                li = ids[s];
                lslot = s;
            }
        }
        float best_v;
        int32_t best_id;
        dflash2_block_argmax_256(lv, li, sg_vals, sg_ids, simd_lane, simd_id, best_v, best_id);
        if (best_id >= 0 && li == best_id) {
            vals[lslot] = -INFINITY;
            ids[lslot] = -1;
        }
        if (tid == 0U) {
            out_vals[out_base + k] = best_v;
            out_ids[out_base + k] = best_id;
        }
    }
}

// =============================================================================
// 8. Low-Rank Candidate Selector Sequential Greedy Walk + Confidence Scores
//    1 TG of 256 threads (matches selector_rank = 256!)
// =============================================================================

kernel void dflash2_candidate_walk(
    device const uchar* w_base [[buffer(0)]],
    device const float* unary_logits [[buffer(1)]], // [7, 16]
    device const int32_t* cand_ids [[buffer(2)]],   // [7, 16]
    device const float* z [[buffer(3)]],            // [7, 256]
    device DFlash2DeviceOutput* out_buf [[buffer(4)]],
    constant DFlash2WalkParams& p [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (tid >= p.rank) return;

    device const uchar* pred_cb = w_base + p.pred_cb_offset;
    device const uchar* succ_cb = w_base + p.succ_cb_offset;

    threadgroup int32_t shared_pred_id;
    threadgroup float tg_sums[4][8];
    threadgroup float tg_scores[16];

    if (tid == 0U) {
        shared_pred_id = p.anchor_token_id;
        out_buf->tokens[0] = p.anchor_token_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0U; s < p.num_drafts; ++s) {
        const int32_t pred_id = shared_pred_id;
        float pz = 0.0f;
        if (pred_id >= 0 && (uint32_t)pred_id < p.vocab_size) {
            const float pred_val = float(dflash2_read_bf16(pred_cb, (uint64_t)pred_id * p.rank + tid));
            pz = pred_val * z[(uint64_t)s * p.rank + tid];
        }

        // Batch 4 candidates per barrier to keep synchronization minimal
        for (uint c0 = 0U; c0 < p.top_k; c0 += 4U) {
            for (uint j = 0U; j < 4U; ++j) {
                const uint c = c0 + j;
                float term = 0.0f;
                if (c < p.top_k) {
                    const int32_t cid = cand_ids[(uint64_t)s * p.top_k + c];
                    if (cid >= 0 && (uint32_t)cid < p.vocab_size) {
                        term = pz * float(dflash2_read_bf16(succ_cb, (uint64_t)cid * p.rank + tid));
                    }
                }
                const float sg_sum = simd_sum(term);
                if (simd_lane == 0U) {
                    tg_sums[j][simd_id] = sg_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0U && simd_lane < 4U) {
                const uint c = c0 + simd_lane;
                if (c < p.top_k) {
                    float total = 0.0f;
                    for (uint sg = 0U; sg < 8U; ++sg) {
                        total += tg_sums[simd_lane][sg];
                    }
                    const int32_t cid = cand_ids[(uint64_t)s * p.top_k + c];
                    tg_scores[c] = (cid >= 0) ? (unary_logits[(uint64_t)s * p.top_k + c] + total) : -INFINITY;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Simdgroup 0 finds greedy argmax and softmax confidence c_{s+1}
        if (simd_id == 0U) {
            const float sc = (simd_lane < p.top_k) ? tg_scores[simd_lane] : -INFINITY;
            const int32_t cid = (simd_lane < p.top_k) ? cand_ids[(uint64_t)s * p.top_k + simd_lane] : -1;
            const float max_sc = simd_max(sc);

            float best_val = (cid >= 0) ? sc : -INFINITY;
            uint32_t best_c = (cid >= 0) ? simd_lane : 0x7FFFFFFFU;
            for (uint offset = 16U; offset > 0U; offset >>= 1U) {
                const float ov = simd_shuffle_down(best_val, offset);
                const uint32_t oc = simd_shuffle_down(best_c, offset);
                if (ov > best_val || (ov == best_val && oc < best_c)) {
                    best_val = ov;
                    best_c = oc;
                }
            }
            const uint32_t c_star = simd_shuffle(best_c, 0U);

            const float e = (simd_lane < p.top_k && cid >= 0 && max_sc > -INFINITY) ? exp(sc - max_sc) : 0.0f;
            const float sum_e = simd_sum(e);

            if (simd_lane == 0U) {
                const uint32_t safe_c = (c_star < p.top_k) ? c_star : 0U;
                const int32_t chosen_cid = cand_ids[(uint64_t)s * p.top_k + safe_c];
                const int32_t chosen_tok = (chosen_cid >= 0) ? chosen_cid : p.anchor_token_id;
                const float e_star = (chosen_cid >= 0 && max_sc > -INFINITY) ? exp(tg_scores[safe_c] - max_sc) : 0.0f;
                const float conf = (sum_e > 0.0f) ? (e_star / sum_e) : 0.0f;
                out_buf->tokens[s + 1U] = chosen_tok;
                out_buf->confidences[s] = conf;
                shared_pred_id = chosen_tok;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
