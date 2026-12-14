#include "common.metal"

struct InkMoEWorkItem {
    uint32_t token_idx;
    float    weight;
};

// =============================================================================
// 1. Zero-CPU-Sync MoE Router (128 experts, sigmoid + bias top-8, route_scale=8.0)
//    spec §4.5.6: scores = sigmoid(h @ gate_weight^T),
//                 top-8 by (scores + e_score_correction_bias),
//                 w[i] = scores[idx[i]] / (sum_j scores[idx[j]] + 1e-20) * route_scale
// =============================================================================

kernel void moe_route_f32(
    device const float* h_norm       [[buffer(0)]], // [M, 2304]
    device const uchar* gate_w_base  [[buffer(1)]], // BF16 [128, 2304]
    device const uchar* bias_base    [[buffer(2)]], // F32 [128]
    device uint*        top_ids      [[buffer(3)]], // [M, 8]
    device float*       top_weights  [[buffer(4)]], // [M, 8]
    constant InkMoeParams& p         [[buffer(5)]],
    constant uint64_t&  gate_w_off   [[buffer(6)]],
    constant uint64_t&  bias_off     [[buffer(7)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  m                          [[threadgroup_position_in_grid]]
) {
    if (m >= p.M) {
        return;
    }
    // 128 threads = 4 simdgroups. Each SG computes 32 experts (1 expert per iteration across 32 lanes).
    threadgroup float scores_tg[128];
    threadgroup float biased_tg[128];

    device const float* xm = h_norm + uint64_t(m) * p.hidden_dim;
    device const uchar* gw = gate_w_base + gate_w_off;
    device const uchar* bp = bias_base + bias_off;
    uint64_t row_bytes = uint64_t(p.hidden_dim) * 2ULL;

    for (uint r_step = 0; r_step < 32u; ++r_step) {
        uint e = sgid * 32u + r_step;
        if (e < p.num_experts) {
            device const uchar* wrow = gw + uint64_t(e) * row_bytes;
            float acc = 0.0f;
            for (uint k8 = lane; k8 < (p.hidden_dim >> 3); k8 += 32u) {
                uint elem = k8 << 3;
                device const float4* xp = (device const float4*)(xm + elem);
                uint4 wb = read_u32x4_unaligned(wrow + uint64_t(elem) * 2ULL);
                acc += dot(float4(as_type<bfloat4>(wb.xy)), xp[0])
                     + dot(float4(as_type<bfloat4>(wb.zw)), xp[1]);
            }
            float logit = simd_sum(acc);
            if (lane == 0) {
                float sc = sigmoid_f32(logit);
                float bi = read_f32_unaligned(bp + uint64_t(e) * 4ULL);
                scores_tg[e] = sc;
                biased_tg[e] = sc + bi;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 4-SG top-K reduction across all 128 threads (zero local arrays!)
    threadgroup int   chosen_tg;
    threadgroup float sg_b[4];
    threadgroup int   sg_i[4];
    threadgroup uint  best_idx[8];
    threadgroup float best_sc[8];

    float my_biased = (tid < p.num_experts) ? biased_tg[tid] : -INFINITY;

    for (uint k = 0; k < p.top_k; ++k) {
        float b = my_biased;
        int   idx = int(tid);
        for (ushort off = 16; off > 0; off >>= 1) {
            float ob = simd_shuffle_down(b, off);
            int   oi = simd_shuffle_down(idx, off);
            if (ob > b || (ob == b && oi < idx)) {
                b = ob;
                idx = oi;
            }
        }
        if (lane == 0) {
            sg_b[sgid] = b;
            sg_i[sgid] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float fb = -INFINITY;
            int   fi = 0;
            for (uint s = 0; s < 4u; ++s) {
                if (sg_b[s] > fb || (sg_b[s] == fb && sg_i[s] < fi)) {
                    fb = sg_b[s];
                    fi = sg_i[s];
                }
            }
            chosen_tg = fi;
            best_idx[k] = uint(fi);
            best_sc[k] = scores_tg[fi];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == chosen_tg) {
            my_biased = -INFINITY;
        }
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            wsum += best_sc[k];
        }
        float inv_sum = 1.0f / (wsum + 1e-20f);
        uint64_t out_base = uint64_t(m) * p.top_k;
        for (uint k = 0; k < p.top_k; ++k) {
            top_ids[out_base + k] = best_idx[k];
            top_weights[out_base + k] = best_sc[k] * inv_sum * p.route_scale;
        }
    }
}

// Fast 1-TG (256-thread, 2-barrier) fused MoE router + Top-8 selector (stages x in TG SRAM)
kernel void moe_route_topk8_f32(
    device const float* h_norm       [[buffer(0)]], // [M, 2304]
    device const uchar* gate_w_base  [[buffer(1)]], // BF16 [128, 2304]
    device const uchar* bias_base    [[buffer(2)]], // F32 [128]
    device uint*        top_ids      [[buffer(3)]], // [M, 8]
    device float*       top_weights  [[buffer(4)]], // [M, 8]
    constant InkMoeParams& p         [[buffer(5)]],
    constant uint64_t&  gate_w_off   [[buffer(6)]],
    constant uint64_t&  bias_off     [[buffer(7)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  m                          [[threadgroup_position_in_grid]]
) {
    if (m >= p.M) return;

    threadgroup float x_tg[2304];
    threadgroup float scores_tg[128];
    threadgroup float biased_tg[128];

    device const float* xm = h_norm + uint64_t(m) * p.hidden_dim;
    for (uint d = tid; d < min(p.hidden_dim, 2304u); d += 256u) {
        x_tg[d] = xm[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* gw = gate_w_base + gate_w_off;
    device const uchar* bp = bias_base + bias_off;
    uint64_t row_bytes = uint64_t(p.hidden_dim) * 2ULL;

    for (uint r_step = 0u; r_step < 16u; ++r_step) {
        uint e = sgid * 16u + r_step;
        if (e < p.num_experts) {
            device const uchar* wrow = gw + uint64_t(e) * row_bytes;
            float acc = 0.0f;
            for (uint k8 = lane; k8 < (p.hidden_dim >> 3); k8 += 32u) {
                uint elem = k8 << 3;
                float4 x0 = (p.hidden_dim <= 2304u) ? *(threadgroup const float4*)(x_tg + elem)
                                                    : *(device const float4*)(xm + elem);
                float4 x1 = (p.hidden_dim <= 2304u) ? *(threadgroup const float4*)(x_tg + elem + 4u)
                                                    : *(device const float4*)(xm + elem + 4u);
                uint4 wb = read_u32x4_unaligned(wrow + uint64_t(elem) * 2ULL);
                acc += dot(float4(as_type<bfloat4>(wb.xy)), x0)
                     + dot(float4(as_type<bfloat4>(wb.zw)), x1);
            }
            float logit = simd_sum(acc);
            if (lane == 0u) {
                float sc = sigmoid_f32(logit);
                float bi = read_f32_unaligned(bp + uint64_t(e) * 4ULL);
                scores_tg[e] = sc;
                biased_tg[e] = sc + bi;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        uint e0 = lane, e1 = lane + 32u, e2 = lane + 64u, e3 = lane + 96u;
        float b0 = (e0 < p.num_experts) ? biased_tg[e0] : -INFINITY;
        float b1 = (e1 < p.num_experts) ? biased_tg[e1] : -INFINITY;
        float b2 = (e2 < p.num_experts) ? biased_tg[e2] : -INFINITY;
        float b3 = (e3 < p.num_experts) ? biased_tg[e3] : -INFINITY;

        uint  best_idx[8];
        float best_sc[8];
        for (uint k = 0u; k < p.top_k; ++k) {
            float lb = b0;
            int   li = int(e0);
            if (b1 > lb) { lb = b1; li = int(e1); }
            if (b2 > lb) { lb = b2; li = int(e2); }
            if (b3 > lb) { lb = b3; li = int(e3); }

            for (ushort off = 16; off > 0; off >>= 1) {
                float ob = simd_shuffle_down(lb, off);
                int   oi = simd_shuffle_down(li, off);
                if (ob > lb || (ob == lb && oi < li)) {
                    lb = ob;
                    li = oi;
                }
            }
            int win = simd_broadcast(li, 0);
            if (int(e0) == win) b0 = -INFINITY;
            if (int(e1) == win) b1 = -INFINITY;
            if (int(e2) == win) b2 = -INFINITY;
            if (int(e3) == win) b3 = -INFINITY;
            if (lane == 0u) {
                best_idx[k] = uint(win);
                best_sc[k] = scores_tg[win];
            }
        }
        if (lane == 0u) {
            float wsum = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) wsum += best_sc[k];
            float inv_sum = 1.0f / (wsum + 1e-20f);
            uint64_t out_base = uint64_t(m) * p.top_k;
            for (uint k = 0u; k < p.top_k; ++k) {
                top_ids[out_base + k] = best_idx[k];
                top_weights[out_base + k] = best_sc[k] * inv_sum * p.route_scale;
            }
        }
    }
}

// Fast top-8 selection from pre-computed [M, 128] router logits
kernel void moe_topk8_from_logits_f32(
    device const float* logits       [[buffer(0)]], // [M, 128]
    device const uchar* bias_base    [[buffer(1)]], // F32 [128]
    device uint*        top_ids      [[buffer(2)]], // [M, 8]
    device float*       top_weights  [[buffer(3)]], // [M, 8]
    constant InkMoeParams& p         [[buffer(4)]],
    constant uint64_t&  bias_off     [[buffer(5)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  m                          [[threadgroup_position_in_grid]]
) {
    if (m >= p.M) return;
    threadgroup float sg_b[4];
    threadgroup int   sg_i[4];
    threadgroup int   chosen_tg;
    threadgroup uint  best_idx[8];
    threadgroup float best_sc[8];

    float my_sc = (tid < p.num_experts) ? sigmoid_f32(logits[uint64_t(m) * p.num_experts + tid]) : 0.0f;
    float my_biased = (tid < p.num_experts)
        ? (my_sc + read_f32_unaligned(bias_base + bias_off + uint64_t(tid) * 4ULL))
        : -INFINITY;

    for (uint k = 0; k < p.top_k; ++k) {
        float b = my_biased;
        int   idx = int(tid);
        for (ushort off = 16; off > 0; off >>= 1) {
            float ob = simd_shuffle_down(b, off);
            int   oi = simd_shuffle_down(idx, off);
            if (ob > b || (ob == b && oi < idx)) {
                b = ob;
                idx = oi;
            }
        }
        if (lane == 0) {
            sg_b[sgid] = b;
            sg_i[sgid] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float fb = -INFINITY;
            int   fi = 0;
            for (uint s = 0; s < 4u; ++s) {
                if (sg_b[s] > fb || (sg_b[s] == fb && sg_i[s] < fi)) {
                    fb = sg_b[s];
                    fi = sg_i[s];
                }
            }
            chosen_tg = fi;
            best_idx[k] = uint(fi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == chosen_tg) {
            best_sc[k] = my_sc;
            my_biased = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float wsum = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) wsum += best_sc[k];
        float inv_sum = 1.0f / (wsum + 1e-20f);
        uint64_t out_base = uint64_t(m) * p.top_k;
        for (uint k = 0; k < p.top_k; ++k) {
            top_ids[out_base + k] = best_idx[k];
            top_weights[out_base + k] = best_sc[k] * inv_sum * p.route_scale;
        }
    }
}

// =============================================================================
// 2. Decode MoE (M = 1) — NVFP4 (layers 0..19) & MXFP8 (layers 20..23)
//    SoftcappedSwiGLU: (tanh(g/4)*4) * sigmoid(g) * (tanh(u/25)*25)
// =============================================================================

kernel void moe_nvfp4_decode_gate_up_f32(
    device const float* h_norm       [[buffer(0)]], // [2304]
    device const uint*  top_ids      [[buffer(1)]], // [8]
    device const uchar* gw_base      [[buffer(2)]],
    device const uchar* gs_base      [[buffer(3)]],
    device const uchar* gws2_base    [[buffer(4)]],
    device const uchar* uw_base      [[buffer(5)]],
    device const uchar* us_base      [[buffer(6)]],
    device const uchar* uws2_base    [[buffer(7)]],
    device float*       act_buf      [[buffer(8)]], // [8, inter_dim]
    constant InkMoeParams& p         [[buffer(9)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    // tgid.x -> row block (2 rows/SG * 4 SGs = 8 rows/TG), tgid.y -> k_slot (0..7)
    constexpr uint ROWS_PER_SG = 2;
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) return;
    uint row0 = (tgid.x * 4u + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.inter_dim) return;

    uint e = top_ids[k_slot];
    uint n_valid = min(ROWS_PER_SG, p.inter_dim - row0);
    uint k16_count = p.hidden_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.hidden_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    float g_ws2 = read_f32_unaligned(gws2_base + p.gate_ws2_off + uint64_t(e) * 4ULL);
    float u_ws2 = read_f32_unaligned(uws2_base + p.up_ws2_off + uint64_t(e) * 4ULL);

    device const uchar* gw[ROWS_PER_SG];
    device const uchar* gs[ROWS_PER_SG];
    device const uchar* uw[ROWS_PER_SG];
    device const uchar* us[ROWS_PER_SG];
    float g_acc[ROWS_PER_SG];
    float u_acc[ROWS_PER_SG];

    for (uint i = 0; i < ROWS_PER_SG; ++i) {
        uint r = min(row0 + i, p.inter_dim - 1);
        gw[i] = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(r) * w_row_bytes;
        gs[i] = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(r) * s_row_bytes;
        uw[i] = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(r) * w_row_bytes;
        us[i] = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(r) * s_row_bytes;
        g_acc[i] = 0.0f;
        u_acc[i] = 0.0f;
    }

    uint k32_count = p.hidden_dim >> 5;
    for (uint k32 = lane; k32 < k32_count; k32 += 32u) {
        uint elem = k32 << 5;
        device const float4* xp = (device const float4*)(h_norm + elem);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

        for (uint i = 0; i < n_valid; ++i) {
            uint4 g4 = read_u32x4_unaligned(gw[i] + uint64_t(k32) * 16ULL);
            ushort gsc2 = read_u16_unaligned(gs[i] + uint64_t(k32) * 2ULL);
            float4 w0, w1, w2, w3, w4, w5, w6, w7;
            unpack_nvfp4_u32(g4.x, w0, w1);
            unpack_nvfp4_u32(g4.y, w2, w3);
            unpack_nvfp4_u32(g4.z, w4, w5);
            unpack_nvfp4_u32(g4.w, w6, w7);
            g_acc[i] += (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3)) * kE4M3FN[gsc2 & 0xFFu]
                      + (dot(w4, x4) + dot(w5, x5) + dot(w6, x6) + dot(w7, x7)) * kE4M3FN[gsc2 >> 8];

            uint4 u4 = read_u32x4_unaligned(uw[i] + uint64_t(k32) * 16ULL);
            ushort usc2 = read_u16_unaligned(us[i] + uint64_t(k32) * 2ULL);
            unpack_nvfp4_u32(u4.x, w0, w1);
            unpack_nvfp4_u32(u4.y, w2, w3);
            unpack_nvfp4_u32(u4.z, w4, w5);
            unpack_nvfp4_u32(u4.w, w6, w7);
            u_acc[i] += (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3)) * kE4M3FN[usc2 & 0xFFu]
                      + (dot(w4, x4) + dot(w5, x5) + dot(w6, x6) + dot(w7, x7)) * kE4M3FN[usc2 >> 8];
        }
    }

    for (uint i = 0; i < n_valid; ++i) {
        float g = simd_sum(g_acc[i]) * g_ws2;
        float u = simd_sum(u_acc[i]) * u_ws2;
        if (lane == 0) {
            float act = softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
            act_buf[uint64_t(k_slot) * p.inter_dim + (row0 + i)] = act;
        }
    }
}

kernel void moe_nvfp4_decode_down_f32(
    device const float* act_buf      [[buffer(0)]], // [8, inter_dim]
    device const uint*  top_ids      [[buffer(1)]], // [8]
    device const float* top_weights  [[buffer(2)]], // [8]
    device const uchar* w_base       [[buffer(3)]],
    device const uchar* s_base       [[buffer(4)]],
    device const uchar* ws2_base     [[buffer(5)]],
    device float*       expert_out   [[buffer(6)]], // [8, hidden_dim]
    constant InkMoeParams& p         [[buffer(7)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint ROWS_PER_SG = 2;
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) return;
    uint row0 = (tgid.x * 4u + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.hidden_dim) return;

    uint e = top_ids[k_slot];
    float rw = top_weights[k_slot];
    uint n_valid = min(ROWS_PER_SG, p.hidden_dim - row0);
    uint k16_count = p.inter_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.inter_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    float d_ws2 = read_f32_unaligned(ws2_base + p.down_ws2_off + uint64_t(e) * 4ULL);
    device const float* x_act = act_buf + uint64_t(k_slot) * p.inter_dim;

    device const uchar* dw[ROWS_PER_SG];
    device const uchar* ds[ROWS_PER_SG];
    float acc[ROWS_PER_SG];

    for (uint i = 0; i < ROWS_PER_SG; ++i) {
        uint r = min(row0 + i, p.hidden_dim - 1);
        dw[i] = w_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(r) * w_row_bytes;
        ds[i] = s_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(r) * s_row_bytes;
        acc[i] = 0.0f;
    }

    uint k32_count = p.inter_dim >> 5;
    for (uint k32 = lane; k32 < k32_count; k32 += 32u) {
        uint elem = k32 << 5;
        device const float4* xp = (device const float4*)(x_act + elem);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

        for (uint i = 0; i < n_valid; ++i) {
            uint4 d4 = read_u32x4_unaligned(dw[i] + uint64_t(k32) * 16ULL);
            ushort dsc2 = read_u16_unaligned(ds[i] + uint64_t(k32) * 2ULL);
            float4 w0, w1, w2, w3, w4, w5, w6, w7;
            unpack_nvfp4_u32(d4.x, w0, w1);
            unpack_nvfp4_u32(d4.y, w2, w3);
            unpack_nvfp4_u32(d4.z, w4, w5);
            unpack_nvfp4_u32(d4.w, w6, w7);
            acc[i] += (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3)) * kE4M3FN[dsc2 & 0xFFu]
                    + (dot(w4, x4) + dot(w5, x5) + dot(w6, x6) + dot(w7, x7)) * kE4M3FN[dsc2 >> 8];
        }
    }

    for (uint i = 0; i < n_valid; ++i) {
        float val = simd_sum(acc[i]) * d_ws2 * rw;
        if (lane == 0) {
            expert_out[uint64_t(k_slot) * p.hidden_dim + (row0 + i)] = val;
        }
    }
}

kernel void moe_mxfp8_decode_gate_up_f32(
    device const float* h_norm       [[buffer(0)]],
    device const uint*  top_ids      [[buffer(1)]],
    device const uchar* gw_base      [[buffer(2)]],
    device const uchar* gs_base      [[buffer(3)]],
    device const uchar* uw_base      [[buffer(4)]],
    device const uchar* us_base      [[buffer(5)]],
    device float*       act_buf      [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint ROWS_PER_SG = 2;
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) return;
    uint row0 = (tgid.x * 4u + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.inter_dim) return;

    uint e = top_ids[k_slot];
    uint n_valid = min(ROWS_PER_SG, p.inter_dim - row0);
    uint k16_count = p.hidden_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.hidden_dim);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    device const uchar* gw[ROWS_PER_SG];
    device const uchar* gs[ROWS_PER_SG];
    device const uchar* uw[ROWS_PER_SG];
    device const uchar* us[ROWS_PER_SG];
    float g_acc[ROWS_PER_SG];
    float u_acc[ROWS_PER_SG];

    for (uint i = 0; i < ROWS_PER_SG; ++i) {
        uint r = min(row0 + i, p.inter_dim - 1);
        gw[i] = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(r) * w_row_bytes;
        gs[i] = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(r) * s_row_bytes;
        uw[i] = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(r) * w_row_bytes;
        us[i] = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(r) * s_row_bytes;
        g_acc[i] = 0.0f;
        u_acc[i] = 0.0f;
    }

    for (uint k16 = lane; k16 < k16_count; k16 += 32u) {
        uint elem = k16 << 4;
        uint g = k16 >> 1;
        device const float4* xp = (device const float4*)(h_norm + elem);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

        for (uint i = 0; i < n_valid; ++i) {
            uint4 g4 = read_u32x4_unaligned(gw[i] + elem);
            float gd = dot(unpack_mxfp8_u32(g4.x), x0) + dot(unpack_mxfp8_u32(g4.y), x1)
                     + dot(unpack_mxfp8_u32(g4.z), x2) + dot(unpack_mxfp8_u32(g4.w), x3);
            g_acc[i] += gd * ue8m0_to_f32(gs[i][g]);

            uint4 u4 = read_u32x4_unaligned(uw[i] + elem);
            float ud = dot(unpack_mxfp8_u32(u4.x), x0) + dot(unpack_mxfp8_u32(u4.y), x1)
                     + dot(unpack_mxfp8_u32(u4.z), x2) + dot(unpack_mxfp8_u32(u4.w), x3);
            u_acc[i] += ud * ue8m0_to_f32(us[i][g]);
        }
    }

    for (uint i = 0; i < n_valid; ++i) {
        float g = simd_sum(g_acc[i]);
        float u = simd_sum(u_acc[i]);
        if (lane == 0) {
            float act = softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
            act_buf[uint64_t(k_slot) * p.inter_dim + (row0 + i)] = act;
        }
    }
}

kernel void moe_mxfp8_decode_down_f32(
    device const float* act_buf      [[buffer(0)]],
    device const uint*  top_ids      [[buffer(1)]],
    device const float* top_weights  [[buffer(2)]],
    device const uchar* w_base       [[buffer(3)]],
    device const uchar* s_base       [[buffer(4)]],
    device float*       expert_out   [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint ROWS_PER_SG = 2;
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) return;
    uint row0 = (tgid.x * 4u + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.hidden_dim) return;

    uint e = top_ids[k_slot];
    float rw = top_weights[k_slot];
    uint n_valid = min(ROWS_PER_SG, p.hidden_dim - row0);
    uint k16_count = p.inter_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.inter_dim);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    device const float* x_act = act_buf + uint64_t(k_slot) * p.inter_dim;

    device const uchar* dw[ROWS_PER_SG];
    device const uchar* ds[ROWS_PER_SG];
    float acc[ROWS_PER_SG];

    for (uint i = 0; i < ROWS_PER_SG; ++i) {
        uint r = min(row0 + i, p.hidden_dim - 1);
        dw[i] = w_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(r) * w_row_bytes;
        ds[i] = s_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(r) * s_row_bytes;
        acc[i] = 0.0f;
    }

    for (uint k16 = lane; k16 < k16_count; k16 += 32u) {
        uint elem = k16 << 4;
        uint g = k16 >> 1;
        device const float4* xp = (device const float4*)(x_act + elem);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

        for (uint i = 0; i < n_valid; ++i) {
            uint4 d4 = read_u32x4_unaligned(dw[i] + elem);
            float dd = dot(unpack_mxfp8_u32(d4.x), x0) + dot(unpack_mxfp8_u32(d4.y), x1)
                     + dot(unpack_mxfp8_u32(d4.z), x2) + dot(unpack_mxfp8_u32(d4.w), x3);
            acc[i] += dd * ue8m0_to_f32(ds[i][g]);
        }
    }

    for (uint i = 0; i < n_valid; ++i) {
        float val = simd_sum(acc[i]) * rw;
        if (lane == 0) {
            expert_out[uint64_t(k_slot) * p.hidden_dim + (row0 + i)] = val;
        }
    }
}

kernel void moe_reduce_top8_f32(
    device const float* expert_out   [[buffer(0)]], // [M, top_k, hidden_dim]
    device float*       out          [[buffer(1)]], // [M, hidden_dim]
    constant InkMoeParams& p         [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.hidden_dim || m >= p.M) return;

    float sum = 0.0f;
    uint64_t base = uint64_t(m) * p.top_k * p.hidden_dim + d;
    for (uint k = 0; k < p.top_k; ++k) {
        sum += expert_out[base + uint64_t(k) * p.hidden_dim];
    }
    out[uint64_t(m) * p.hidden_dim + d] = sum;
}

kernel void moe_reduce_top8_sconv_f32(
    device const float*      expert_out [[buffer(0)]], // [top_k, D]
    device const uchar*      sw_base    [[buffer(1)]], // BF16 [D, 4, 1]
    device float*            ring_io    [[buffer(2)]], // [ring_cap, D]
    device float*            out        [[buffer(3)]], // [D]
    device const float*      res_in     [[buffer(4)]], // [D]
    constant InkMoeParams&   mp         [[buffer(5)]],
    constant InkSconvParams& sp         [[buffer(6)]],
    uint  c                             [[thread_position_in_grid]]
) {
    if (c >= mp.hidden_dim) return;
    float u3 = 0.0f;
    for (uint k = 0; k < mp.top_k; ++k) {
        u3 += expert_out[uint64_t(k) * mp.hidden_dim + c];
    }
    uint mask = sp.ring_cap - 1u;
    uint2 wb = read_u32x2_unaligned(sw_base + sp.w_offset + uint64_t(c) * 8ULL);
    float4 w = float4(as_type<bfloat4>(wb));
    float u2 = ring_io[uint64_t((sp.ring_pos - 1u) & mask) * sp.D + c];
    float u1 = ring_io[uint64_t((sp.ring_pos - 2u) & mask) * sp.D + c];
    float u0 = ring_io[uint64_t((sp.ring_pos - 3u) & mask) * sp.D + c];
    if ((sp.update_state & 1u) != 0u) {
        ring_io[uint64_t(sp.ring_pos & mask) * sp.D + c] = u3;
    }
    float val = (w.x * u0 + w.y * u1 + w.z * u2 + w.w * u3 + u3) * 0.44721359549995793f;
    if ((sp.update_state & 2u) != 0u) {
        val += res_in[c];
    }
    out[c] = val;
}

// =============================================================================
// 3. Union-of-Experts Batched Verify & Prefill (M >= 2)
//    Builds CSR expert worklist on GPU -> loads each active expert's weights ONCE
//    for all tokens routed to it!
// =============================================================================

kernel void moe_build_union_u32(
    device const uint*       top_ids        [[buffer(0)]], // [M * top_k]
    device const float*      top_weights    [[buffer(1)]], // [M * top_k]
    device uint*             expert_offsets [[buffer(2)]], // [129]
    device InkMoEWorkItem*   work_items     [[buffer(3)]], // [M * top_k]
    device uint*             slot_to_work   [[buffer(4)]], // [M * top_k]
    constant InkMoeParams&   p              [[buffer(5)]],
    uint  tid                               [[thread_index_in_threadgroup]]
) {
    // Single threadgroup of 256 threads builds exact deterministic CSR worklist for M <= 512
    threadgroup uint counts[128];
    threadgroup uint offsets[129];
    threadgroup uint cursors[128];

    if (tid < p.num_experts) {
        counts[tid] = 0u;
        cursors[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_slots = p.M * p.top_k;
    if (tid == 0) {
        for (uint s = 0; s < total_slots; ++s) {
            uint e = top_ids[s];
            counts[e] += 1u;
        }
        uint run = 0u;
        for (uint e = 0; e < p.num_experts; ++e) {
            offsets[e] = run;
            cursors[e] = run;
            run += counts[e];
        }
        offsets[p.num_experts] = run;
        for (uint e = 0; e <= p.num_experts; ++e) {
            expert_offsets[e] = offsets[e];
        }
        for (uint s = 0; s < total_slots; ++s) {
            uint e = top_ids[s];
            uint wpos = cursors[e]++;
            work_items[wpos].token_idx = s / p.top_k;
            work_items[wpos].weight = top_weights[s];
            slot_to_work[s] = wpos;
        }
    }
}

kernel void moe_build_active_union_u32(
    device const uint*       top_ids        [[buffer(0)]], // [M * top_k]
    device const float*      top_weights    [[buffer(1)]], // [M * top_k]
    device uint*             expert_offsets [[buffer(2)]], // [129]
    device InkMoEWorkItem*   work_items     [[buffer(3)]], // [M * top_k]
    device uint*             slot_to_work   [[buffer(4)]], // [M * top_k]
    device uint*             active_experts [[buffer(5)]], // [128]
    device uint*             indirect_args  [[buffer(6)]], // [6]: gate_up(x,y,z), down(x,y,z)
    constant InkMoeParams&   p              [[buffer(7)]],
    uint  tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup uint counts[128];
    threadgroup uint offsets[129];
    threadgroup uint cursors[128];

    if (tid < p.num_experts) {
        counts[tid] = 0u;
        cursors[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_slots = p.M * p.top_k;
    if (tid == 0) {
        for (uint s = 0; s < total_slots; ++s) {
            counts[top_ids[s]] += 1u;
        }
        uint run = 0u;
        uint n_active = 0u;
        for (uint e = 0; e < p.num_experts; ++e) {
            offsets[e] = run;
            cursors[e] = run;
            if (counts[e] > 0u) {
                active_experts[n_active++] = e;
            }
            run += counts[e];
        }
        offsets[p.num_experts] = run;
        for (uint e = 0; e <= p.num_experts; ++e) {
            expert_offsets[e] = offsets[e];
        }
        for (uint s = 0; s < total_slots; ++s) {
            uint e = top_ids[s];
            uint wpos = cursors[e]++;
            work_items[wpos].token_idx = s / p.top_k;
            work_items[wpos].weight = top_weights[s];
            slot_to_work[s] = wpos;
        }
        indirect_args[0] = (p.inter_dim + 7u) / 8u;
        indirect_args[1] = n_active;
        indirect_args[2] = 1u;
        indirect_args[3] = (p.hidden_dim + 15u) / 16u;
        indirect_args[4] = n_active;
        indirect_args[5] = 1u;
        indirect_args[6] = (p.inter_dim + 31u) / 32u;
        indirect_args[7] = n_active;
        indirect_args[8] = 1u;
        indirect_args[9] = (p.hidden_dim + 63u) / 64u;
        indirect_args[10] = n_active;
        indirect_args[11] = 1u;
    }
}

// Splits each active expert into 32-token parallel work tiles (eliminates hot-expert tail stalls).
kernel void moe_build_mma_tiles_u32(
    device const uint*     expert_offsets [[buffer(0)]], // [129]
    device uint4*          mma_tiles      [[buffer(1)]], // [M * top_k / 32 + 128]
    device uint*           indirect_args  [[buffer(2)]], // [12]
    constant InkMoeParams& p              [[buffer(3)]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]],
    uint  lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup uint sg_sums[4];
    uint beg = (tid < p.num_experts) ? expert_offsets[tid] : 0u;
    uint end = (tid < p.num_experts) ? expert_offsets[tid + 1u] : 0u;
    uint cnt = end - beg;
    uint nt = (cnt + 31u) >> 5;

    uint sg_excl = simd_prefix_exclusive_sum(nt);
    uint sg_tot = simd_sum(nt);
    if (lane == 0u) sg_sums[sgid] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    for (uint s = 0u; s < sgid; ++s) sg_base += sg_sums[s];
    uint tile_off = sg_base + sg_excl;

    for (uint k = 0u; k < nt; ++k) {
        uint cb = beg + (k << 5);
        uint ce = min(end, cb + 32u);
        mma_tiles[tile_off + k] = uint4(tid, cb, ce, 0u);
    }
    if (tid == 0u) {
        uint total_tiles = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
        indirect_args[6] = (p.inter_dim + 63u) / 64u;
        indirect_args[7] = total_tiles;
        indirect_args[8] = 1u;
        indirect_args[9] = (p.hidden_dim + 63u) / 64u;
        indirect_args[10] = total_tiles;
        indirect_args[11] = 1u;
    }
}

kernel void moe_build_mma64_tiles_u32(
    device const uint*     expert_offsets [[buffer(0)]], // [129]
    device uint4*          mma_tiles      [[buffer(1)]], // [M * top_k / 64 + 128]
    device uint*           indirect_args  [[buffer(2)]], // [12]
    constant InkMoeParams& p              [[buffer(3)]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]],
    uint  lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup uint sg_sums[4];
    uint beg = (tid < p.num_experts) ? expert_offsets[tid] : 0u;
    uint end = (tid < p.num_experts) ? expert_offsets[tid + 1u] : 0u;
    uint cnt = end - beg;
    uint nt = (cnt + 63u) >> 6;

    uint sg_excl = simd_prefix_exclusive_sum(nt);
    uint sg_tot = simd_sum(nt);
    if (lane == 0u) sg_sums[sgid] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    for (uint s = 0u; s < sgid; ++s) sg_base += sg_sums[s];
    uint tile_off = sg_base + sg_excl;

    for (uint k = 0u; k < nt; ++k) {
        uint cb = beg + (k << 6);
        uint ce = min(end, cb + 64u);
        mma_tiles[tile_off + k] = uint4(tid, cb, ce, 0u);
    }
    if (tid == 0u) {
        uint total_tiles = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
        indirect_args[6] = (p.inter_dim + 63u) / 64u;
        indirect_args[7] = total_tiles;
        indirect_args[8] = 1u;
        indirect_args[9] = (p.hidden_dim + 63u) / 64u;
        indirect_args[10] = total_tiles;
        indirect_args[11] = 1u;
    }
}

kernel void moe_union_nvfp4_gate_up_f32(
    device const float*          h_norm         [[buffer(0)]], // [M, hidden_dim]
    device const uint*           expert_offsets [[buffer(1)]], // [129]
    device const InkMoEWorkItem* work_items     [[buffer(2)]], // [M * top_k]
    device const uchar*          gw_base        [[buffer(3)]],
    device const uchar*          gs_base        [[buffer(4)]],
    device const uchar*          gws2_base      [[buffer(5)]],
    device const uchar*          uw_base        [[buffer(6)]],
    device const uchar*          us_base        [[buffer(7)]],
    device const uchar*          uws2_base      [[buffer(8)]],
    device float*                act_work       [[buffer(9)]], // [M * top_k, inter_dim]
    constant InkMoeParams&       p              [[buffer(10)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    // tgid.y = expert e (0..127), tgid.x = row block (4 rows/TG)
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint w_beg = expert_offsets[e];
    uint w_end = expert_offsets[e + 1];
    if (w_beg == w_end) return;

    uint row = tgid.x * 4u + sgid_in_tg;
    if (row >= p.inter_dim) return;

    uint k16_count = p.hidden_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.hidden_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    float g_ws2 = read_f32_unaligned(gws2_base + p.gate_ws2_off + uint64_t(e) * 4ULL);
    float u_ws2 = read_f32_unaligned(uws2_base + p.up_ws2_off + uint64_t(e) * 4ULL);

    device const uchar* gw = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* gs = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    device const uchar* uw = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* us = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    for (uint chunk = w_beg; chunk < w_end; chunk += 8u) {
        uint cnt = min(8u, w_end - chunk);
        uint tok[8];
        float g_acc[8];
        float u_acc[8];
        for (uint c = 0; c < cnt; ++c) {
            tok[c] = work_items[chunk + c].token_idx;
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
        }

        for (uint k16 = lane; k16 < k16_count; k16 += 32u) {
            uint elem = k16 << 4;
            uint2 g2 = read_u32x2_unaligned(gw + uint64_t(k16) * 8ULL);
            float gsc = e4m3fn_to_f32(gs[k16]);
            float4 gw0, gw1, gw2, gw3;
            unpack_nvfp4_u32(g2.x, gw0, gw1);
            unpack_nvfp4_u32(g2.y, gw2, gw3);

            uint2 u2 = read_u32x2_unaligned(uw + uint64_t(k16) * 8ULL);
            float usc = e4m3fn_to_f32(us[k16]);
            float4 uw0, uw1, uw2, uw3;
            unpack_nvfp4_u32(u2.x, uw0, uw1);
            unpack_nvfp4_u32(u2.y, uw2, uw3);

            for (uint c = 0; c < cnt; ++c) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok[c]) * p.hidden_dim + elem);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                g_acc[c] += (dot(gw0, x0) + dot(gw1, x1) + dot(gw2, x2) + dot(gw3, x3)) * gsc;
                u_acc[c] += (dot(uw0, x0) + dot(uw1, x1) + dot(uw2, x2) + dot(uw3, x3)) * usc;
            }
        }

        for (uint c = 0; c < cnt; ++c) {
            float g = simd_sum(g_acc[c]) * g_ws2;
            float u = simd_sum(u_acc[c]) * u_ws2;
            if (lane == 0) {
                float act = softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
                act_work[uint64_t(chunk + c) * p.inter_dim + row] = act;
            }
        }
    }
}

kernel void moe_union_nvfp4_down_f32(
    device const float*          act_work       [[buffer(0)]], // [M * top_k, inter_dim]
    device const uint*           expert_offsets [[buffer(1)]], // [129]
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uchar*          w_base         [[buffer(3)]],
    device const uchar*          s_base         [[buffer(4)]],
    device const uchar*          ws2_base       [[buffer(5)]],
    device float*                down_work      [[buffer(6)]], // [M * top_k, hidden_dim]
    constant InkMoeParams&       p              [[buffer(7)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint w_beg = expert_offsets[e];
    uint w_end = expert_offsets[e + 1];
    if (w_beg == w_end) return;

    uint row = tgid.x * 4u + sgid_in_tg;
    if (row >= p.hidden_dim) return;

    uint k16_count = p.inter_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.inter_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    float d_ws2 = read_f32_unaligned(ws2_base + p.down_ws2_off + uint64_t(e) * 4ULL);
    device const uchar* dw = w_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* ds = s_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    for (uint chunk = w_beg; chunk < w_end; chunk += 8u) {
        uint cnt = min(8u, w_end - chunk);
        float acc[8];
        for (uint c = 0; c < cnt; ++c) acc[c] = 0.0f;

        for (uint k16 = lane; k16 < k16_count; k16 += 32u) {
            uint elem = k16 << 4;
            uint2 d2 = read_u32x2_unaligned(dw + uint64_t(k16) * 8ULL);
            float dsc = e4m3fn_to_f32(ds[k16]);
            float4 w0, w1, w2, w3;
            unpack_nvfp4_u32(d2.x, w0, w1);
            unpack_nvfp4_u32(d2.y, w2, w3);

            for (uint c = 0; c < cnt; ++c) {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk + c) * p.inter_dim + elem);
                acc[c] += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
        }

        for (uint c = 0; c < cnt; ++c) {
            float val = simd_sum(acc[c]) * d_ws2 * work_items[chunk + c].weight;
            if (lane == 0) {
                down_work[uint64_t(chunk + c) * p.hidden_dim + row] = val;
            }
        }
    }
}

kernel void moe_union_mxfp8_gate_up_f32(
    device const float*          h_norm         [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uchar*          gw_base        [[buffer(3)]],
    device const uchar*          gs_base        [[buffer(4)]],
    device const uchar*          uw_base        [[buffer(5)]],
    device const uchar*          us_base        [[buffer(6)]],
    device float*                act_work       [[buffer(7)]],
    constant InkMoeParams&       p              [[buffer(8)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint w_beg = expert_offsets[e];
    uint w_end = expert_offsets[e + 1];
    if (w_beg == w_end) return;

    uint row = tgid.x * 4u + sgid_in_tg;
    if (row >= p.inter_dim) return;

    uint k16_count = p.hidden_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.hidden_dim);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    device const uchar* gw = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* gs = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    device const uchar* uw = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* us = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    for (uint chunk = w_beg; chunk < w_end; chunk += 8u) {
        uint cnt = min(8u, w_end - chunk);
        uint tok[8];
        float g_acc[8];
        float u_acc[8];
        for (uint c = 0; c < cnt; ++c) {
            tok[c] = work_items[chunk + c].token_idx;
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
        }

        for (uint k16 = lane; k16 < k16_count; k16 += 32u) {
            uint elem = k16 << 4;
            uint g = k16 >> 1;
            uint4 g4 = read_u32x4_unaligned(gw + elem);
            float gsc = ue8m0_to_f32(gs[g]);
            float4 gw0 = unpack_mxfp8_u32(g4.x), gw1 = unpack_mxfp8_u32(g4.y),
                   gw2 = unpack_mxfp8_u32(g4.z), gw3 = unpack_mxfp8_u32(g4.w);

            uint4 u4 = read_u32x4_unaligned(uw + elem);
            float usc = ue8m0_to_f32(us[g]);
            float4 uw0 = unpack_mxfp8_u32(u4.x), uw1 = unpack_mxfp8_u32(u4.y),
                   uw2 = unpack_mxfp8_u32(u4.z), uw3 = unpack_mxfp8_u32(u4.w);

            for (uint c = 0; c < cnt; ++c) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok[c]) * p.hidden_dim + elem);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                g_acc[c] += (dot(gw0, x0) + dot(gw1, x1) + dot(gw2, x2) + dot(gw3, x3)) * gsc;
                u_acc[c] += (dot(uw0, x0) + dot(uw1, x1) + dot(uw2, x2) + dot(uw3, x3)) * usc;
            }
        }

        for (uint c = 0; c < cnt; ++c) {
            float g = simd_sum(g_acc[c]);
            float u = simd_sum(u_acc[c]);
            if (lane == 0) {
                float act = softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
                act_work[uint64_t(chunk + c) * p.inter_dim + row] = act;
            }
        }
    }
}

kernel void moe_union_mxfp8_down_f32(
    device const float*          act_work       [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uchar*          w_base         [[buffer(3)]],
    device const uchar*          s_base         [[buffer(4)]],
    device float*                down_work      [[buffer(5)]],
    constant InkMoeParams&       p              [[buffer(6)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint w_beg = expert_offsets[e];
    uint w_end = expert_offsets[e + 1];
    if (w_beg == w_end) return;

    uint row = tgid.x * 4u + sgid_in_tg;
    if (row >= p.hidden_dim) return;

    uint k16_count = p.inter_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.inter_dim);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    device const uchar* dw = w_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* ds = s_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    for (uint chunk = w_beg; chunk < w_end; chunk += 8u) {
        uint cnt = min(8u, w_end - chunk);
        float acc[8];
        for (uint c = 0; c < cnt; ++c) acc[c] = 0.0f;

        for (uint k16 = lane; k16 < k16_count; k16 += 32u) {
            uint elem = k16 << 4;
            uint g = k16 >> 1;
            uint4 d4 = read_u32x4_unaligned(dw + elem);
            float dsc = ue8m0_to_f32(ds[g]);
            float4 w0 = unpack_mxfp8_u32(d4.x), w1 = unpack_mxfp8_u32(d4.y),
                   w2 = unpack_mxfp8_u32(d4.z), w3 = unpack_mxfp8_u32(d4.w);

            for (uint c = 0; c < cnt; ++c) {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk + c) * p.inter_dim + elem);
                acc[c] += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
        }

        for (uint c = 0; c < cnt; ++c) {
            float val = simd_sum(acc[c]) * work_items[chunk + c].weight;
            if (lane == 0) {
                down_work[uint64_t(chunk + c) * p.hidden_dim + row] = val;
            }
        }
    }
}

kernel void moe_union_reduce_f32(
    device const float* down_work    [[buffer(0)]], // [M * top_k, hidden_dim]
    device const uint*  slot_to_work [[buffer(1)]], // [M * top_k]
    device float*       out          [[buffer(2)]], // [M, hidden_dim]
    constant InkMoeParams& p         [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.hidden_dim || m >= p.M) return;

    float sum = 0.0f;
    uint64_t slot_base = uint64_t(m) * p.top_k;
    for (uint k = 0; k < p.top_k; ++k) {
        uint widx = slot_to_work[slot_base + k];
        sum += down_work[uint64_t(widx) * p.hidden_dim + d];
    }
    out[uint64_t(m) * p.hidden_dim + d] = sum;
}

// =============================================================================
// 4. Low-Register High-Occupancy Sub-Warp MoE Decode & Union Kernels
//    Uses uint2 (16 elements = 1 group) + sequential gate-then-up in registers
//    so Apple9 keeps ~36 registers/thread (zero spill, full occupancy):
//    - 16 lanes/row for K=2304 (144 uint2s / 16 = 9 exact iterations, 0% idle!)
//    - 8 lanes/row for K=1152 (72 uint2s / 8 = 9 exact iterations, 0% idle!)
// =============================================================================

kernel void moe_nvfp4_decode_gate_up_8l_f32(
    device const float* h_norm       [[buffer(0)]],
    device const uint*  top_ids      [[buffer(1)]],
    device const uchar* gw_base      [[buffer(2)]],
    device const uchar* gs_base      [[buffer(3)]],
    device const uchar* gws2_base    [[buffer(4)]],
    device const uchar* uw_base      [[buffer(5)]],
    device const uchar* us_base      [[buffer(6)]],
    device const uchar* uws2_base    [[buffer(7)]],
    device float*       act_buf      [[buffer(8)]],
    constant InkMoeParams& p         [[buffer(9)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) return;
    uint sub_id = lane >> 4;     // 0..1 (2 rows per SG = 8 rows/TG)
    uint sub_lane = lane & 15u;  // 0..15 (16 lanes/row -> 9 full iters for K=2304!)
    uint row = (tgid.x * 4u + sgid_in_tg) * 2u + sub_id;
    if (row >= p.inter_dim) return;

    uint e = top_ids[k_slot];
    uint k16_count = p.hidden_dim >> 4; // 144
    uint64_t w_row_bytes = uint64_t(p.hidden_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    float g_ws2 = read_f32_unaligned(gws2_base + p.gate_ws2_off + uint64_t(e) * 4ULL);
    float u_ws2 = read_f32_unaligned(uws2_base + p.up_ws2_off + uint64_t(e) * 4ULL);

    device const uchar* gw = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* gs = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    device const uchar* uw = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* us = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
        uint elem = k16 << 4;
        device const float4* xp = (device const float4*)(h_norm + elem);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

        {
            uint2 g2 = read_u32x2_unaligned(gw + uint64_t(k16) * 8ULL);
            float4 w0, w1, w2, w3;
            unpack_nvfp4_u32(g2.x, w0, w1);
            unpack_nvfp4_u32(g2.y, w2, w3);
            g_acc += (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3)) * kE4M3FN[gs[k16]];
        }
        {
            uint2 u2 = read_u32x2_unaligned(uw + uint64_t(k16) * 8ULL);
            float4 w0, w1, w2, w3;
            unpack_nvfp4_u32(u2.x, w0, w1);
            unpack_nvfp4_u32(u2.y, w2, w3);
            u_acc += (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3)) * kE4M3FN[us[k16]];
        }
    }

    g_acc += simd_shuffle_xor(g_acc, 8);
    g_acc += simd_shuffle_xor(g_acc, 4);
    g_acc += simd_shuffle_xor(g_acc, 2);
    g_acc += simd_shuffle_xor(g_acc, 1);
    u_acc += simd_shuffle_xor(u_acc, 8);
    u_acc += simd_shuffle_xor(u_acc, 4);
    u_acc += simd_shuffle_xor(u_acc, 2);
    u_acc += simd_shuffle_xor(u_acc, 1);

    if (sub_lane == 0u) {
        float g = g_acc * g_ws2;
        float u = u_acc * u_ws2;
        act_buf[uint64_t(k_slot) * p.inter_dim + row] =
            softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
    }
}

kernel void moe_nvfp4_decode_down_4l_f32(
    device const float* act_buf      [[buffer(0)]],
    device const uint*  top_ids      [[buffer(1)]],
    device const float* top_weights  [[buffer(2)]],
    device const uchar* dw_base      [[buffer(3)]],
    device const uchar* ds_base      [[buffer(4)]],
    device const uchar* dws2_base    [[buffer(5)]],
    device float*       expert_out   [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) return;
    uint sub_id = lane >> 3;    // 0..3 (4 rows per SG = 16 rows/TG)
    uint sub_lane = lane & 7u;  // 0..7 (8 lanes/row -> 72 / 8 = 9 full iters for K=1152!)
    uint row = (tgid.x * 4u + sgid_in_tg) * 4u + sub_id;
    if (row >= p.hidden_dim) return;

    uint e = top_ids[k_slot];
    float rw = top_weights[k_slot];
    uint k16_count = p.inter_dim >> 4; // 72
    uint64_t w_row_bytes = uint64_t(p.inter_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    float d_ws2 = read_f32_unaligned(dws2_base + p.down_ws2_off + uint64_t(e) * 4ULL);
    device const float* x_act = act_buf + uint64_t(k_slot) * p.inter_dim;
    device const uchar* dw = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* ds = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    float acc = 0.0f;
    for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
        uint elem = k16 << 4;
        device const float4* xp = (device const float4*)(x_act + elem);
        uint2 d2 = read_u32x2_unaligned(dw + uint64_t(k16) * 8ULL);
        float4 w0, w1, w2, w3;
        unpack_nvfp4_u32(d2.x, w0, w1);
        unpack_nvfp4_u32(d2.y, w2, w3);
        acc += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * kE4M3FN[ds[k16]];
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (sub_lane == 0u) {
        expert_out[uint64_t(k_slot) * p.hidden_dim + row] = acc * d_ws2 * rw;
    }
}

kernel void moe_mxfp8_decode_gate_up_8l_f32(
    device const float* h_norm       [[buffer(0)]],
    device const uint*  top_ids      [[buffer(1)]],
    device const uchar* gw_base      [[buffer(2)]],
    device const uchar* gs_base      [[buffer(3)]],
    device const uchar* uw_base      [[buffer(4)]],
    device const uchar* us_base      [[buffer(5)]],
    device float*       act_buf      [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) return;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = (tgid.x * 4u + sgid_in_tg) * 4u + sub_id; // 16 rows/TG
    if (row >= p.inter_dim) return;

    uint e = top_ids[k_slot];
    uint k16_count = p.hidden_dim >> 4; // 144 / 8 = 18 full iterations!
    uint64_t w_row_bytes = uint64_t(p.hidden_dim);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    device const uchar* gw = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* gs = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    device const uchar* uw = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* us = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
        uint elem = k16 << 4;
        uint g = k16 >> 1;
        device const float4* xp = (device const float4*)(h_norm + elem);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

        uint4 g4 = read_u32x4_unaligned(gw + elem);
        g_acc += (dot(unpack_mxfp8_u32(g4.x), x0) + dot(unpack_mxfp8_u32(g4.y), x1)
                + dot(unpack_mxfp8_u32(g4.z), x2) + dot(unpack_mxfp8_u32(g4.w), x3)) * ue8m0_to_f32(gs[g]);

        uint4 u4 = read_u32x4_unaligned(uw + elem);
        u_acc += (dot(unpack_mxfp8_u32(u4.x), x0) + dot(unpack_mxfp8_u32(u4.y), x1)
                + dot(unpack_mxfp8_u32(u4.z), x2) + dot(unpack_mxfp8_u32(u4.w), x3)) * ue8m0_to_f32(us[g]);
    }

    g_acc += simd_shuffle_xor(g_acc, 4);
    g_acc += simd_shuffle_xor(g_acc, 2);
    g_acc += simd_shuffle_xor(g_acc, 1);
    u_acc += simd_shuffle_xor(u_acc, 4);
    u_acc += simd_shuffle_xor(u_acc, 2);
    u_acc += simd_shuffle_xor(u_acc, 1);

    if (sub_lane == 0u) {
        act_buf[uint64_t(k_slot) * p.inter_dim + row] =
            softcap_f32(g_acc, p.gate_softcap) * sigmoid_f32(g_acc) * softcap_f32(u_acc, p.up_softcap);
    }
}

kernel void moe_mxfp8_decode_down_8l_f32(
    device const float* act_buf      [[buffer(0)]],
    device const uint*  top_ids      [[buffer(1)]],
    device const float* top_weights  [[buffer(2)]],
    device const uchar* dw_base      [[buffer(3)]],
    device const uchar* ds_base      [[buffer(4)]],
    device float*       expert_out   [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) return;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = (tgid.x * 4u + sgid_in_tg) * 4u + sub_id; // 16 rows/TG
    if (row >= p.hidden_dim) return;

    uint e = top_ids[k_slot];
    float rw = top_weights[k_slot];
    uint k16_count = p.inter_dim >> 4; // 72 / 8 = 9 full iterations!
    uint64_t w_row_bytes = uint64_t(p.inter_dim);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    device const float* x_act = act_buf + uint64_t(k_slot) * p.inter_dim;
    device const uchar* dw = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* ds = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    float acc = 0.0f;
    for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
        uint elem = k16 << 4;
        uint g = k16 >> 1;
        device const float4* xp = (device const float4*)(x_act + elem);
        uint4 d4 = read_u32x4_unaligned(dw + elem);
        acc += (dot(unpack_mxfp8_u32(d4.x), xp[0]) + dot(unpack_mxfp8_u32(d4.y), xp[1])
              + dot(unpack_mxfp8_u32(d4.z), xp[2]) + dot(unpack_mxfp8_u32(d4.w), xp[3])) * ue8m0_to_f32(ds[g]);
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (sub_lane == 0u) {
        expert_out[uint64_t(k_slot) * p.hidden_dim + row] = acc * rw;
    }
}

// Low-register union-of-experts NVFP4 (uint2, 4-token chunks, sequential gate-then-up)
static inline void moe_union_nvfp4_gate_up_8l_impl(
    uint                         e,
    device const float*          h_norm,
    device const uint*           expert_offsets,
    device const InkMoEWorkItem* work_items,
    device const uchar*          gw_base,
    device const uchar*          gs_base,
    device const uchar*          gws2_base,
    device const uchar*          uw_base,
    device const uchar*          us_base,
    device const uchar*          uws2_base,
    device float*                act_work,
    constant InkMoeParams&       p,
    uint  sgid_in_tg,
    uint  lane,
    uint  tgid_x,
    threadgroup uint*            tg_toks,
    threadgroup float4*          x_tg
) {
    if (e >= p.num_experts) return;
    uint w_beg = expert_offsets[e];
    uint w_end = expert_offsets[e + 1];
    if (w_beg == w_end) return;

    uint sub_id = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = (tgid_x * 4u + sgid_in_tg) * 2u + sub_id; // 8 rows/TG
    uint tid = sgid_in_tg * 32u + lane;

    uint k16_count = p.hidden_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.hidden_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    float g_ws2 = read_f32_unaligned(gws2_base + p.gate_ws2_off + uint64_t(e) * 4ULL);
    float u_ws2 = read_f32_unaligned(uws2_base + p.up_ws2_off + uint64_t(e) * 4ULL);

    uint row_safe = min(row, p.inter_dim - 1u);
    device const uchar* gw = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row_safe) * w_row_bytes;
    device const uchar* gs = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row_safe) * s_row_bytes;
    device const uchar* uw = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(row_safe) * w_row_bytes;
    device const uchar* us = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(row_safe) * s_row_bytes;

    if (w_end - w_beg <= 4u) {
        if (row >= p.inter_dim) return;
        if (w_end - w_beg == 1u) {
        uint tok0 = work_items[w_beg].token_idx;
        device const float* x_tok = h_norm + uint64_t(tok0) * p.hidden_dim;
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
            uint elem = k16 << 4;
            device const float4* xp = (device const float4*)(x_tok + elem);
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 gw0, gw1, gw2, gw3;
            uint2 g2 = read_u32x2_unaligned(gw + uint64_t(k16) * 8ULL);
            unpack_nvfp4_u32(g2.x, gw0, gw1); unpack_nvfp4_u32(g2.y, gw2, gw3);
            g_acc += (dot(gw0, x0) + dot(gw1, x1) + dot(gw2, x2) + dot(gw3, x3)) * kE4M3FN[gs[k16]];

            uint2 u2 = read_u32x2_unaligned(uw + uint64_t(k16) * 8ULL);
            unpack_nvfp4_u32(u2.x, gw0, gw1); unpack_nvfp4_u32(u2.y, gw2, gw3);
            u_acc += (dot(gw0, x0) + dot(gw1, x1) + dot(gw2, x2) + dot(gw3, x3)) * kE4M3FN[us[k16]];
        }
        g_acc += simd_shuffle_xor(g_acc, 8); g_acc += simd_shuffle_xor(g_acc, 4);
        g_acc += simd_shuffle_xor(g_acc, 2); g_acc += simd_shuffle_xor(g_acc, 1);
        u_acc += simd_shuffle_xor(u_acc, 8); u_acc += simd_shuffle_xor(u_acc, 4);
        u_acc += simd_shuffle_xor(u_acc, 2); u_acc += simd_shuffle_xor(u_acc, 1);
        if (sub_lane == 0u) {
            float g = g_acc * g_ws2;
            float u = u_acc * u_ws2;
            act_work[uint64_t(w_beg) * p.inter_dim + row] =
                softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
        }
        return;
    }

    for (uint chunk = w_beg; chunk < w_end; chunk += 4u) {
        uint cnt = min(4u, w_end - chunk);
        uint tok0 = work_items[chunk].token_idx;
        uint tok1 = (cnt > 1u) ? work_items[chunk + 1u].token_idx : tok0;
        uint tok2 = (cnt > 2u) ? work_items[chunk + 2u].token_idx : tok0;
        uint tok3 = (cnt > 3u) ? work_items[chunk + 3u].token_idx : tok0;
        float g0 = 0.0f, g1 = 0.0f, g2s = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2s = 0.0f, u3 = 0.0f;

        for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
            uint elem = k16 << 4;
            float4 gw0, gw1, gw2, gw3;
            uint2 g2 = read_u32x2_unaligned(gw + uint64_t(k16) * 8ULL);
            float gsc = kE4M3FN[gs[k16]];
            unpack_nvfp4_u32(g2.x, gw0, gw1); unpack_nvfp4_u32(g2.y, gw2, gw3);

            {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok0) * p.hidden_dim + elem);
                g0 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * gsc;
            }
            if (cnt > 1u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok1) * p.hidden_dim + elem);
                g1 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * gsc;
            }
            if (cnt > 2u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok2) * p.hidden_dim + elem);
                g2s += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * gsc;
            }
            if (cnt > 3u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok3) * p.hidden_dim + elem);
                g3 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * gsc;
            }

            uint2 u2 = read_u32x2_unaligned(uw + uint64_t(k16) * 8ULL);
            float usc = kE4M3FN[us[k16]];
            unpack_nvfp4_u32(u2.x, gw0, gw1); unpack_nvfp4_u32(u2.y, gw2, gw3);

            {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok0) * p.hidden_dim + elem);
                u0 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * usc;
            }
            if (cnt > 1u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok1) * p.hidden_dim + elem);
                u1 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * usc;
            }
            if (cnt > 2u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok2) * p.hidden_dim + elem);
                u2s += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * usc;
            }
            if (cnt > 3u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok3) * p.hidden_dim + elem);
                u3 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * usc;
            }
        }

        float ga[4] = {g0, g1, g2s, g3};
        float ua[4] = {u0, u1, u2s, u3};
        for (uint c = 0; c < cnt; ++c) {
            float gv = ga[c], uv = ua[c];
            gv += simd_shuffle_xor(gv, 8); gv += simd_shuffle_xor(gv, 4);
            gv += simd_shuffle_xor(gv, 2); gv += simd_shuffle_xor(gv, 1);
            uv += simd_shuffle_xor(uv, 8); uv += simd_shuffle_xor(uv, 4);
            uv += simd_shuffle_xor(uv, 2); uv += simd_shuffle_xor(uv, 1);
            if (sub_lane == 0u) {
                float g = gv * g_ws2;
                float u = uv * u_ws2;
                act_work[uint64_t(chunk + c) * p.inter_dim + row] =
                    softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
            }
        }
    }
    } else {
        // Prefill path (cnt > 4): stage 16 tokens x 256 elements in 16 KB TG SRAM -> 4x fewer weight sweeps!
        for (uint chunk = w_beg; chunk < w_end; chunk += 16u) {
            uint cnt = min(16u, w_end - chunk);
            if (tid < cnt) {
                tg_toks[tid] = work_items[chunk + tid].token_idx;
            }
            float g_arr[16];
            float u_arr[16];
            for (uint c = 0u; c < 16u; ++c) { g_arr[c] = 0.0f; u_arr[c] = 0.0f; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k_base = 0u; k_base < k16_count; k_base += 16u) {
                uint total_f4 = cnt << 6;
                for (uint idx = tid; idx < total_f4; idx += 128u) {
                    uint ti = idx >> 6;
                    uint vi = idx & 63u;
                    uint k_elem = (k_base << 4) + (vi << 2);
                    x_tg[(ti << 6) + vi] = (k_elem < p.hidden_dim)
                        ? *(device const float4*)(h_norm + uint64_t(tg_toks[ti]) * p.hidden_dim + k_elem)
                        : float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint k16 = k_base + sub_lane;
                if (row < p.inter_dim && k16 < k16_count) {
                    float4 gw0, gw1, gw2, gw3;
                    uint2 g2 = read_u32x2_unaligned(gw + uint64_t(k16) * 8ULL);
                    float gsc = kE4M3FN[gs[k16]];
                    unpack_nvfp4_u32(g2.x, gw0, gw1); unpack_nvfp4_u32(g2.y, gw2, gw3);
                    for (uint c = 0u; c < cnt; ++c) {
                        threadgroup const float4* xp = x_tg + (c << 6) + (sub_lane << 2);
                        g_arr[c] += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * gsc;
                    }

                    float4 uw0, uw1, uw2, uw3;
                    uint2 u2 = read_u32x2_unaligned(uw + uint64_t(k16) * 8ULL);
                    float usc = kE4M3FN[us[k16]];
                    unpack_nvfp4_u32(u2.x, uw0, uw1); unpack_nvfp4_u32(u2.y, uw2, uw3);
                    for (uint c = 0u; c < cnt; ++c) {
                        threadgroup const float4* xp = x_tg + (c << 6) + (sub_lane << 2);
                        u_arr[c] += (dot(uw0, xp[0]) + dot(uw1, xp[1]) + dot(uw2, xp[2]) + dot(uw3, xp[3])) * usc;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (row < p.inter_dim) {
                for (uint c = 0u; c < cnt; ++c) {
                    float gv = g_arr[c], uv = u_arr[c];
                    gv += simd_shuffle_xor(gv, 8); gv += simd_shuffle_xor(gv, 4);
                    gv += simd_shuffle_xor(gv, 2); gv += simd_shuffle_xor(gv, 1);
                    uv += simd_shuffle_xor(uv, 8); uv += simd_shuffle_xor(uv, 4);
                    uv += simd_shuffle_xor(uv, 2); uv += simd_shuffle_xor(uv, 1);
                    if (sub_lane == 0u) {
                        float gf = gv * g_ws2;
                        float uf = uv * u_ws2;
                        act_work[uint64_t(chunk + c) * p.inter_dim + row] =
                            softcap_f32(gf, p.gate_softcap) * sigmoid_f32(gf) * softcap_f32(uf, p.up_softcap);
                    }
                }
            }
        }
    }
}

kernel void moe_union_nvfp4_gate_up_8l_f32(
    device const float*          h_norm         [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uchar*          gw_base        [[buffer(3)]],
    device const uchar*          gs_base        [[buffer(4)]],
    device const uchar*          gws2_base      [[buffer(5)]],
    device const uchar*          uw_base        [[buffer(6)]],
    device const uchar*          us_base        [[buffer(7)]],
    device const uchar*          uws2_base      [[buffer(8)]],
    device float*                act_work       [[buffer(9)]],
    constant InkMoeParams&       p              [[buffer(10)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    threadgroup uint   tg_toks[16];
    threadgroup float4 x_tg[16 * 64];
    moe_union_nvfp4_gate_up_8l_impl(
        tgid.y, h_norm, expert_offsets, work_items,
        gw_base, gs_base, gws2_base, uw_base, us_base, uws2_base, act_work, p,
        sgid_in_tg, lane, tgid.x, tg_toks, x_tg);
}

kernel void moe_union_nvfp4_gate_up_active_f32(
    device const float*          h_norm         [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uint*           active_experts [[buffer(3)]],
    device const uchar*          gw_base        [[buffer(4)]],
    device const uchar*          gs_base        [[buffer(5)]],
    device const uchar*          gws2_base      [[buffer(6)]],
    device const uchar*          uw_base        [[buffer(7)]],
    device const uchar*          us_base        [[buffer(8)]],
    device const uchar*          uws2_base      [[buffer(9)]],
    device float*                act_work       [[buffer(10)]],
    constant InkMoeParams&       p              [[buffer(11)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    threadgroup uint   tg_toks[16];
    threadgroup float4 x_tg[16 * 64];
    moe_union_nvfp4_gate_up_8l_impl(
        active_experts[tgid.y], h_norm, expert_offsets, work_items,
        gw_base, gs_base, gws2_base, uw_base, us_base, uws2_base, act_work, p,
        sgid_in_tg, lane, tgid.x, tg_toks, x_tg);
}

static inline void moe_union_nvfp4_down_4l_impl(
    uint                         e,
    device const float*          act_work,
    device const uint*           expert_offsets,
    device const InkMoEWorkItem* work_items,
    device const uchar*          dw_base,
    device const uchar*          ds_base,
    device const uchar*          dws2_base,
    device float*                down_work,
    constant InkMoeParams&       p,
    uint  sgid_in_tg,
    uint  lane,
    uint  tgid_x,
    threadgroup float4*          x_tg
) {
    if (e >= p.num_experts) return;
    uint w_beg = expert_offsets[e];
    uint w_end = expert_offsets[e + 1];
    if (w_beg == w_end) return;

    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = (tgid_x * 4u + sgid_in_tg) * 4u + sub_id; // 16 rows/TG
    uint tid = sgid_in_tg * 32u + lane;

    uint k16_count = p.inter_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.inter_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    float d_ws2 = read_f32_unaligned(dws2_base + p.down_ws2_off + uint64_t(e) * 4ULL);
    uint row_safe = min(row, p.hidden_dim - 1u);
    device const uchar* dw = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row_safe) * w_row_bytes;
    device const uchar* ds = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row_safe) * s_row_bytes;

    if (w_end - w_beg <= 4u) {
        if (row >= p.hidden_dim) return;
        if (w_end - w_beg == 1u) {
        device const float* x_act = act_work + uint64_t(w_beg) * p.inter_dim;
        float acc = 0.0f;
        for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
            device const float4* xp = (device const float4*)(x_act + (k16 << 4));
            uint2 d2 = read_u32x2_unaligned(dw + uint64_t(k16) * 8ULL);
            float4 w0, w1, w2, w3;
            unpack_nvfp4_u32(d2.x, w0, w1); unpack_nvfp4_u32(d2.y, w2, w3);
            acc += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * kE4M3FN[ds[k16]];
        }
        acc += simd_shuffle_xor(acc, 4); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 1);
        if (sub_lane == 0u) {
            down_work[uint64_t(w_beg) * p.hidden_dim + row] = acc * d_ws2 * work_items[w_beg].weight;
        }
        return;
    }

    for (uint chunk = w_beg; chunk < w_end; chunk += 4u) {
        uint cnt = min(4u, w_end - chunk);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
            uint elem = k16 << 4;
            uint2 d2 = read_u32x2_unaligned(dw + uint64_t(k16) * 8ULL);
            float dsc = kE4M3FN[ds[k16]];
            float4 w0, w1, w2, w3;
            unpack_nvfp4_u32(d2.x, w0, w1); unpack_nvfp4_u32(d2.y, w2, w3);

            {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk) * p.inter_dim + elem);
                a0 += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
            if (cnt > 1u) {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk + 1u) * p.inter_dim + elem);
                a1 += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
            if (cnt > 2u) {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk + 2u) * p.inter_dim + elem);
                a2 += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
            if (cnt > 3u) {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk + 3u) * p.inter_dim + elem);
                a3 += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
        }

        float aa[4] = {a0, a1, a2, a3};
        for (uint c = 0; c < cnt; ++c) {
            float av = aa[c];
            av += simd_shuffle_xor(av, 4); av += simd_shuffle_xor(av, 2); av += simd_shuffle_xor(av, 1);
            if (sub_lane == 0u) {
                down_work[uint64_t(chunk + c) * p.hidden_dim + row] = av * d_ws2 * work_items[chunk + c].weight;
            }
        }
    }
    } else {
        // Prefill path (cnt > 4): stage 16 tokens x 128 elements in 8 KB TG SRAM -> 4x fewer weight sweeps!
        for (uint chunk = w_beg; chunk < w_end; chunk += 16u) {
            uint cnt = min(16u, w_end - chunk);
            float aa[16];
            for (uint c = 0u; c < 16u; ++c) { aa[c] = 0.0f; }

            for (uint k_base = 0u; k_base < k16_count; k_base += 8u) {
                uint total_f4 = cnt << 5;
                for (uint idx = tid; idx < total_f4; idx += 128u) {
                    uint ti = idx >> 5;
                    uint vi = idx & 31u;
                    uint k_elem = (k_base << 4) + (vi << 2);
                    x_tg[(ti << 5) + vi] = (k_elem < p.inter_dim)
                        ? *(device const float4*)(act_work + uint64_t(chunk + ti) * p.inter_dim + k_elem)
                        : float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint k16 = k_base + sub_lane;
                if (row < p.hidden_dim && k16 < k16_count) {
                    uint2 d2 = read_u32x2_unaligned(dw + uint64_t(k16) * 8ULL);
                    float dsc = kE4M3FN[ds[k16]];
                    float4 w0, w1, w2, w3;
                    unpack_nvfp4_u32(d2.x, w0, w1); unpack_nvfp4_u32(d2.y, w2, w3);
                    for (uint c = 0u; c < cnt; ++c) {
                        threadgroup const float4* xp = x_tg + (c << 5) + (sub_lane << 2);
                        aa[c] += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (row < p.hidden_dim) {
                for (uint c = 0u; c < cnt; ++c) {
                    float av = aa[c];
                    av += simd_shuffle_xor(av, 4); av += simd_shuffle_xor(av, 2); av += simd_shuffle_xor(av, 1);
                    if (sub_lane == 0u) {
                        down_work[uint64_t(chunk + c) * p.hidden_dim + row] = av * d_ws2 * work_items[chunk + c].weight;
                    }
                }
            }
        }
    }
}

kernel void moe_union_nvfp4_down_4l_f32(
    device const float*          act_work       [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uchar*          dw_base        [[buffer(3)]],
    device const uchar*          ds_base        [[buffer(4)]],
    device const uchar*          dws2_base      [[buffer(5)]],
    device float*                down_work      [[buffer(6)]],
    constant InkMoeParams&       p              [[buffer(7)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    threadgroup float4 x_tg[16 * 32];
    moe_union_nvfp4_down_4l_impl(
        tgid.y, act_work, expert_offsets, work_items,
        dw_base, ds_base, dws2_base, down_work, p, sgid_in_tg, lane, tgid.x, x_tg);
}

kernel void moe_union_nvfp4_down_active_f32(
    device const float*          act_work       [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uint*           active_experts [[buffer(3)]],
    device const uchar*          dw_base        [[buffer(4)]],
    device const uchar*          ds_base        [[buffer(5)]],
    device const uchar*          dws2_base      [[buffer(6)]],
    device float*                down_work      [[buffer(7)]],
    constant InkMoeParams&       p              [[buffer(8)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    threadgroup float4 x_tg[16 * 32];
    moe_union_nvfp4_down_4l_impl(
        active_experts[tgid.y], act_work, expert_offsets, work_items,
        dw_base, ds_base, dws2_base, down_work, p, sgid_in_tg, lane, tgid.x, x_tg);
}

// =============================================================================
// Prefill MMA Tiled NVFP4 Union-of-Experts (BM=32, BN=32/64, BK=32)
// Uses hardware simdgroup_matrix<float, 8, 8> -> cuts activation reads 4x-8x!
// =============================================================================

kernel void moe_union_nvfp4_gate_up_mma64_f32(
    device const float*          h_norm         [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uint4*          mma_tiles      [[buffer(3)]],
    device const uchar*          gw_base        [[buffer(4)]],
    device const uchar*          gs_base        [[buffer(5)]],
    device const uchar*          gws2_base      [[buffer(6)]],
    device const uchar*          uw_base        [[buffer(7)]],
    device const uchar*          us_base        [[buffer(8)]],
    device const uchar*          uws2_base      [[buffer(9)]],
    device float*                act_work       [[buffer(10)]],
    constant InkMoeParams&       p              [[buffer(11)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    (void)expert_offsets;
    uint4 tile = mma_tiles[tgid.y];
    uint e = tile.x;
    uint chunk = tile.y;
    uint cnt = tile.z - chunk;
    if (e >= p.num_experts || cnt == 0u) return;

    uint n_base = tgid.x * 64u;
    if (n_base >= p.inter_dim) return;

    uint tid = sgid_in_tg * 32u + lane;
    uint sg_m = (sgid_in_tg >> 1) * 16u;
    uint sg_n = (sgid_in_tg & 1u) * 32u;

    uint64_t w_row_bytes = uint64_t(p.hidden_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    float g_ws2 = read_f32_unaligned(gws2_base + p.gate_ws2_off + uint64_t(e) * 4ULL);
    float u_ws2 = read_f32_unaligned(uws2_base + p.up_ws2_off + uint64_t(e) * 4ULL);
    device const uchar* gw_exp = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes;
    device const uchar* gs_exp = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes;
    device const uchar* uw_exp = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes;
    device const uchar* us_exp = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes;

    threadgroup uint tg_toks[64];
    threadgroup half As[64][40];
    threadgroup half Bs_g[32][72];
    threadgroup half Bs_u[32][72];

    {
        if (tid < cnt) {
            tg_toks[tid] = work_items[chunk + tid].token_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc_g[2][4];
        simdgroup_matrix<float, 8, 8> acc_u[2][4];
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 32u) {
            for (uint idx = tid; idx < 512u; idx += 256u) {
                uint lm = idx >> 3;
                uint lk = (idx & 7u) << 2;
                float4 xv = (lm < cnt && k0 + lk + 3u < p.hidden_dim)
                    ? *(device const float4*)(h_norm + uint64_t(tg_toks[lm]) * p.hidden_dim + k0 + lk)
                    : float4(0.0f);
                *(threadgroup half4*)(&As[lm][lk]) = half4(xv);
            }

            {
                uint local_t = tid & 127u;
                uint ln = local_t >> 1;
                uint bk = local_t & 1u;
                uint gn = n_base + ln;
                uint k16 = (k0 >> 4) + bk;
                uint kb = bk << 4;
                bool is_g = (tid < 128u);
                threadgroup half (*B_dst)[72] = is_g ? Bs_g : Bs_u;
                device const uchar* w_exp = is_g ? gw_exp : uw_exp;
                device const uchar* s_exp = is_g ? gs_exp : us_exp;
                if (gn < p.inter_dim && (k0 + kb) < p.hidden_dim) {
                    uint2 w2 = read_u32x2_unaligned(w_exp + uint64_t(gn) * w_row_bytes + uint64_t(k16) * 8ULL);
                    float sc = kE4M3FN[s_exp[uint64_t(gn) * s_row_bytes + k16]];
                    float4 f0, f1, f2, f3;
                    unpack_nvfp4_u32(w2.x, f0, f1); unpack_nvfp4_u32(w2.y, f2, f3);
                    half4 h0 = half4(f0 * sc), h1 = half4(f1 * sc), h2 = half4(f2 * sc), h3 = half4(f3 * sc);
                    B_dst[kb + 0][ln] = h0.x; B_dst[kb + 1][ln] = h0.y; B_dst[kb + 2][ln] = h0.z; B_dst[kb + 3][ln] = h0.w;
                    B_dst[kb + 4][ln] = h1.x; B_dst[kb + 5][ln] = h1.y; B_dst[kb + 6][ln] = h1.z; B_dst[kb + 7][ln] = h1.w;
                    B_dst[kb + 8][ln] = h2.x; B_dst[kb + 9][ln] = h2.y; B_dst[kb + 10][ln] = h2.z; B_dst[kb + 11][ln] = h2.w;
                    B_dst[kb + 12][ln] = h3.x; B_dst[kb + 13][ln] = h3.y; B_dst[kb + 14][ln] = h3.z; B_dst[kb + 15][ln] = h3.w;
                } else {
                    for (uint d = 0u; d < 16u; ++d) B_dst[kb + d][ln] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma[2], mbg[4], mbu[4];
                simdgroup_load(ma[0], &As[sg_m + 0][kk], 40);
                simdgroup_load(ma[1], &As[sg_m + 8][kk], 40);
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(mbg[j], &Bs_g[kk][sg_n + j * 8], 72);
                    simdgroup_load(mbu[j], &Bs_u[kk][sg_n + j * 8], 72);
                    for (uint i = 0; i < 2; ++i) {
                        simdgroup_multiply_accumulate(acc_g[i][j], ma[i], mbg[j], acc_g[i][j]);
                        simdgroup_multiply_accumulate(acc_u[i][j], ma[i], mbu[j], acc_u[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* g_out = (threadgroup float*)(&Bs_g[0][0]);
        threadgroup float* u_out = (threadgroup float*)(&Bs_u[0][0]);
        for (uint q_wave = 0u; q_wave < 4u; ++q_wave) {
            uint sg_row = q_wave * 16u;
            if (sg_row < cnt) {
                if ((sgid_in_tg >> 1) == q_wave) {
                    for (uint i = 0; i < 2; ++i) {
                        for (uint j = 0; j < 4; ++j) {
                            simdgroup_store(acc_g[i][j], g_out + (i * 8u) * 64u + (sg_n + j * 8u), 64);
                            simdgroup_store(acc_u[i][j], u_out + (i * 8u) * 64u + (sg_n + j * 8u), 64);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint w_cnt = min(16u, cnt - sg_row);
                for (uint idx = tid; idx < w_cnt * 64u; idx += 256u) {
                    uint lm = idx >> 6;
                    uint ln = idx & 63u;
                    uint gn = n_base + ln;
                    if (gn < p.inter_dim) {
                        float g = g_out[lm * 64u + ln] * g_ws2;
                        float u = u_out[lm * 64u + ln] * u_ws2;
                        act_work[uint64_t(chunk + sg_row + lm) * p.inter_dim + gn] =
                            softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void moe_union_nvfp4_down_mma64_f32(
    device const float*          act_work       [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uint4*          mma_tiles      [[buffer(3)]],
    device const uchar*          dw_base        [[buffer(4)]],
    device const uchar*          ds_base        [[buffer(5)]],
    device const uchar*          dws2_base      [[buffer(6)]],
    device float*                down_work      [[buffer(7)]],
    constant InkMoeParams&       p              [[buffer(8)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    (void)expert_offsets;
    uint4 tile = mma_tiles[tgid.y];
    uint e = tile.x;
    uint chunk = tile.y;
    uint cnt = tile.z - chunk;
    if (e >= p.num_experts || cnt == 0u) return;

    uint n_base = tgid.x * 64u;
    if (n_base >= p.hidden_dim) return;

    uint tid = sgid_in_tg * 32u + lane;
    uint sg_m = (sgid_in_tg >> 1) * 16u;
    uint sg_n = (sgid_in_tg & 1u) * 32u;

    uint64_t w_row_bytes = uint64_t(p.inter_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    float d_ws2 = read_f32_unaligned(dws2_base + p.down_ws2_off + uint64_t(e) * 4ULL);
    device const uchar* dw_exp = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes;
    device const uchar* ds_exp = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes;

    threadgroup half As[64][72];
    threadgroup half Bs[64][72];

    {
        simdgroup_matrix<float, 8, 8> acc[2][4];
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        for (uint k0 = 0u; k0 < p.inter_dim; k0 += 64u) {
            for (uint idx = tid; idx < 1024u; idx += 256u) {
                uint lm = idx >> 4;
                uint lk = (idx & 15u) << 2;
                float4 xv = (lm < cnt && k0 + lk + 3u < p.inter_dim)
                    ? *(device const float4*)(act_work + uint64_t(chunk + lm) * p.inter_dim + k0 + lk)
                    : float4(0.0f);
                *(threadgroup half4*)(&As[lm][lk]) = half4(xv);
            }

            {
                uint ln = tid >> 2;
                uint qk = tid & 3u;
                uint gn = n_base + ln;
                uint k16 = (k0 >> 4) + qk;
                uint kb = qk << 4;
                if (gn < p.hidden_dim && (k0 + kb) < p.inter_dim) {
                    uint2 w2 = read_u32x2_unaligned(dw_exp + uint64_t(gn) * w_row_bytes + uint64_t(k16) * 8ULL);
                    float sc = kE4M3FN[ds_exp[uint64_t(gn) * s_row_bytes + k16]];
                    float4 f0, f1, f2, f3;
                    unpack_nvfp4_u32(w2.x, f0, f1); unpack_nvfp4_u32(w2.y, f2, f3);
                    half4 h0 = half4(f0 * sc), h1 = half4(f1 * sc), h2 = half4(f2 * sc), h3 = half4(f3 * sc);
                    Bs[kb + 0][ln] = h0.x; Bs[kb + 1][ln] = h0.y; Bs[kb + 2][ln] = h0.z; Bs[kb + 3][ln] = h0.w;
                    Bs[kb + 4][ln] = h1.x; Bs[kb + 5][ln] = h1.y; Bs[kb + 6][ln] = h1.z; Bs[kb + 7][ln] = h1.w;
                    Bs[kb + 8][ln] = h2.x; Bs[kb + 9][ln] = h2.y; Bs[kb + 10][ln] = h2.z; Bs[kb + 11][ln] = h2.w;
                    Bs[kb + 12][ln] = h3.x; Bs[kb + 13][ln] = h3.y; Bs[kb + 14][ln] = h3.z; Bs[kb + 15][ln] = h3.w;
                } else {
                    for (uint d = 0u; d < 16u; ++d) Bs[kb + d][ln] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma[2], mb[4];
                simdgroup_load(ma[0], &As[sg_m + 0][kk], 72);
                simdgroup_load(ma[1], &As[sg_m + 8][kk], 72);
                simdgroup_load(mb[0], &Bs[kk][sg_n + 0], 72);
                simdgroup_load(mb[1], &Bs[kk][sg_n + 8], 72);
                simdgroup_load(mb[2], &Bs[kk][sg_n + 16], 72);
                simdgroup_load(mb[3], &Bs[kk][sg_n + 24], 72);
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* out_s = (threadgroup float*)(&Bs[0][0]);
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
            uint sg_row = half_m * 32u;
            if (sg_row < cnt) {
                if ((sgid_in_tg >> 2) == half_m) {
                    uint lm_off = sg_m - sg_row;
                    for (uint i = 0; i < 2; ++i) {
                        for (uint j = 0; j < 4; ++j) {
                            simdgroup_store(acc[i][j], out_s + (lm_off + i * 8u) * 64u + (sg_n + j * 8u), 64);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint w_cnt = min(32u, cnt - sg_row);
                for (uint idx = tid; idx < w_cnt * 64u; idx += 256u) {
                    uint lm = idx >> 6;
                    uint ln = idx & 63u;
                    uint gn = n_base + ln;
                    if (gn < p.hidden_dim) {
                        down_work[uint64_t(chunk + sg_row + lm) * p.hidden_dim + gn] =
                            out_s[lm * 64u + ln] * d_ws2 * work_items[chunk + sg_row + lm].weight;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void moe_union_nvfp4_gate_up_mma_f32(
    device const float*          h_norm         [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uint4*          mma_tiles      [[buffer(3)]],
    device const uchar*          gw_base        [[buffer(4)]],
    device const uchar*          gs_base        [[buffer(5)]],
    device const uchar*          gws2_base      [[buffer(6)]],
    device const uchar*          uw_base        [[buffer(7)]],
    device const uchar*          us_base        [[buffer(8)]],
    device const uchar*          uws2_base      [[buffer(9)]],
    device float*                act_work       [[buffer(10)]],
    constant InkMoeParams&       p              [[buffer(11)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    (void)expert_offsets;
    uint4 tile = mma_tiles[tgid.y];
    uint e = tile.x;
    uint chunk = tile.y;
    uint cnt = tile.z - chunk;
    if (e >= p.num_experts || cnt == 0u) return;

    uint n_base = tgid.x * 64u;
    if (n_base >= p.inter_dim) return;

    uint tid = sgid_in_tg * 32u + lane;
    uint sg_m = (sgid_in_tg >> 1) * 8u;
    uint sg_n = (sgid_in_tg & 1u) * 32u;

    uint64_t w_row_bytes = uint64_t(p.hidden_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    float g_ws2 = read_f32_unaligned(gws2_base + p.gate_ws2_off + uint64_t(e) * 4ULL);
    float u_ws2 = read_f32_unaligned(uws2_base + p.up_ws2_off + uint64_t(e) * 4ULL);
    device const uchar* gw_exp = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes;
    device const uchar* gs_exp = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes;
    device const uchar* uw_exp = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes;
    device const uchar* us_exp = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes;

    threadgroup uint tg_toks[32];
    threadgroup half As[32][72];
    threadgroup half Bs_g[64][72];
    threadgroup half Bs_u[64][72];

    {
        if (tid < cnt) {
            tg_toks[tid] = work_items[chunk + tid].token_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc_g[4];
        simdgroup_matrix<float, 8, 8> acc_u[4];
        for (uint j = 0; j < 4; ++j) {
            acc_g[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            for (uint idx = tid; idx < 512u; idx += 256u) {
                uint lm = idx >> 4;
                uint lk = (idx & 15u) << 2;
                float4 xv = (lm < cnt && k0 + lk + 3u < p.hidden_dim)
                    ? *(device const float4*)(h_norm + uint64_t(tg_toks[lm]) * p.hidden_dim + k0 + lk)
                    : float4(0.0f);
                *(threadgroup half4*)(&As[lm][lk]) = half4(xv);
            }

            {
                uint local_t = tid & 127u;
                uint ln = local_t >> 1;
                uint hk = local_t & 1u;
                uint gn = n_base + ln;
                uint k16_0 = (k0 >> 4) + (hk << 1);
                uint kb = hk << 5;
                bool is_g = (tid < 128u);
                threadgroup half (*B_dst)[72] = is_g ? Bs_g : Bs_u;
                device const uchar* w_exp = is_g ? gw_exp : uw_exp;
                device const uchar* s_exp = is_g ? gs_exp : us_exp;
                if (gn < p.inter_dim && (k0 + kb + 32u) <= p.hidden_dim) {
                    uint4 w4 = read_u32x4_unaligned(w_exp + uint64_t(gn) * w_row_bytes + uint64_t(k16_0) * 8ULL);
                    float sc0 = kE4M3FN[s_exp[uint64_t(gn) * s_row_bytes + k16_0]];
                    float sc1 = kE4M3FN[s_exp[uint64_t(gn) * s_row_bytes + k16_0 + 1u]];
                    float4 f0, f1, f2, f3;
                    unpack_nvfp4_u32(w4.x, f0, f1); unpack_nvfp4_u32(w4.y, f2, f3);
                    half4 h0 = half4(f0 * sc0), h1 = half4(f1 * sc0), h2 = half4(f2 * sc0), h3 = half4(f3 * sc0);
                    B_dst[kb + 0][ln] = h0.x; B_dst[kb + 1][ln] = h0.y; B_dst[kb + 2][ln] = h0.z; B_dst[kb + 3][ln] = h0.w;
                    B_dst[kb + 4][ln] = h1.x; B_dst[kb + 5][ln] = h1.y; B_dst[kb + 6][ln] = h1.z; B_dst[kb + 7][ln] = h1.w;
                    B_dst[kb + 8][ln] = h2.x; B_dst[kb + 9][ln] = h2.y; B_dst[kb + 10][ln] = h2.z; B_dst[kb + 11][ln] = h2.w;
                    B_dst[kb + 12][ln] = h3.x; B_dst[kb + 13][ln] = h3.y; B_dst[kb + 14][ln] = h3.z; B_dst[kb + 15][ln] = h3.w;

                    unpack_nvfp4_u32(w4.z, f0, f1); unpack_nvfp4_u32(w4.w, f2, f3);
                    h0 = half4(f0 * sc1); h1 = half4(f1 * sc1); h2 = half4(f2 * sc1); h3 = half4(f3 * sc1);
                    B_dst[kb + 16][ln] = h0.x; B_dst[kb + 17][ln] = h0.y; B_dst[kb + 18][ln] = h0.z; B_dst[kb + 19][ln] = h0.w;
                    B_dst[kb + 20][ln] = h1.x; B_dst[kb + 21][ln] = h1.y; B_dst[kb + 22][ln] = h1.z; B_dst[kb + 23][ln] = h1.w;
                    B_dst[kb + 24][ln] = h2.x; B_dst[kb + 25][ln] = h2.y; B_dst[kb + 26][ln] = h2.z; B_dst[kb + 27][ln] = h2.w;
                    B_dst[kb + 28][ln] = h3.x; B_dst[kb + 29][ln] = h3.y; B_dst[kb + 30][ln] = h3.z; B_dst[kb + 31][ln] = h3.w;
                } else {
                    for (uint b = 0u; b < 2u; ++b) {
                        uint kk = kb + b * 16u;
                        if (gn < p.inter_dim && (k0 + kk) < p.hidden_dim) {
                            uint2 w2 = read_u32x2_unaligned(w_exp + uint64_t(gn) * w_row_bytes + uint64_t(k16_0 + b) * 8ULL);
                            float sc = kE4M3FN[s_exp[uint64_t(gn) * s_row_bytes + k16_0 + b]];
                            float4 f0, f1, f2, f3;
                            unpack_nvfp4_u32(w2.x, f0, f1); unpack_nvfp4_u32(w2.y, f2, f3);
                            half4 h0 = half4(f0 * sc), h1 = half4(f1 * sc), h2 = half4(f2 * sc), h3 = half4(f3 * sc);
                            B_dst[kk + 0][ln] = h0.x; B_dst[kk + 1][ln] = h0.y; B_dst[kk + 2][ln] = h0.z; B_dst[kk + 3][ln] = h0.w;
                            B_dst[kk + 4][ln] = h1.x; B_dst[kk + 5][ln] = h1.y; B_dst[kk + 6][ln] = h1.z; B_dst[kk + 7][ln] = h1.w;
                            B_dst[kk + 8][ln] = h2.x; B_dst[kk + 9][ln] = h2.y; B_dst[kk + 10][ln] = h2.z; B_dst[kk + 11][ln] = h2.w;
                            B_dst[kk + 12][ln] = h3.x; B_dst[kk + 13][ln] = h3.y; B_dst[kk + 14][ln] = h3.z; B_dst[kk + 15][ln] = h3.w;
                        } else {
                            for (uint d = 0u; d < 16u; ++d) B_dst[kk + d][ln] = half(0.0h);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma, mbg[4], mbu[4];
                simdgroup_load(ma, &As[sg_m][kk], 72);
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(mbg[j], &Bs_g[kk][sg_n + j * 8], 72);
                    simdgroup_load(mbu[j], &Bs_u[kk][sg_n + j * 8], 72);
                    simdgroup_multiply_accumulate(acc_g[j], ma, mbg[j], acc_g[j]);
                    simdgroup_multiply_accumulate(acc_u[j], ma, mbu[j], acc_u[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* g_out = (threadgroup float*)(&Bs_g[0][0]);
        threadgroup float* u_out = (threadgroup float*)(&Bs_u[0][0]);
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc_g[j], g_out + sg_m * 64 + (sg_n + j * 8), 64);
            simdgroup_store(acc_u[j], u_out + sg_m * 64 + (sg_n + j * 8), 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < cnt * 64u; idx += 256u) {
            uint lm = idx >> 6;
            uint ln = idx & 63u;
            uint gn = n_base + ln;
            if (gn < p.inter_dim) {
                float g = g_out[lm * 64 + ln] * g_ws2;
                float u = u_out[lm * 64 + ln] * u_ws2;
                act_work[uint64_t(chunk + lm) * p.inter_dim + gn] =
                    softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
            }
        }
    }
}

kernel void moe_union_nvfp4_down_mma_f32(
    device const float*          act_work       [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uint4*          mma_tiles      [[buffer(3)]],
    device const uchar*          dw_base        [[buffer(4)]],
    device const uchar*          ds_base        [[buffer(5)]],
    device const uchar*          dws2_base      [[buffer(6)]],
    device float*                down_work      [[buffer(7)]],
    constant InkMoeParams&       p              [[buffer(8)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    (void)expert_offsets;
    uint4 tile = mma_tiles[tgid.y];
    uint e = tile.x;
    uint chunk = tile.y;
    uint cnt = tile.z - chunk;
    if (e >= p.num_experts || cnt == 0u) return;

    uint n_base = tgid.x * 64u;
    if (n_base >= p.hidden_dim) return;

    uint tid = sgid_in_tg * 32u + lane;
    uint sg_m = (sgid_in_tg >> 1) * 16u;
    uint sg_n = (sgid_in_tg & 1u) * 32u;

    uint64_t w_row_bytes = uint64_t(p.inter_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    float d_ws2 = read_f32_unaligned(dws2_base + p.down_ws2_off + uint64_t(e) * 4ULL);
    device const uchar* dw_exp = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes;
    device const uchar* ds_exp = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes;

    threadgroup half As[32][72];
    threadgroup half Bs[64][72];

    {
        simdgroup_matrix<float, 8, 8> acc[2][4];
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        for (uint k0 = 0u; k0 < p.inter_dim; k0 += 64u) {
            for (uint idx = tid; idx < 512u; idx += 128u) {
                uint lm = idx >> 4;
                uint lk = (idx & 15u) << 2;
                float4 xv = (lm < cnt && k0 + lk + 3u < p.inter_dim)
                    ? *(device const float4*)(act_work + uint64_t(chunk + lm) * p.inter_dim + k0 + lk)
                    : float4(0.0f);
                *(threadgroup half4*)(&As[lm][lk]) = half4(xv);
            }

            {
                uint ln = tid >> 1;
                uint hk = tid & 1u;
                uint gn = n_base + ln;
                uint k16_0 = (k0 >> 4) + (hk << 1);
                uint kb = hk << 5;
                if (gn < p.hidden_dim && (k0 + kb + 32u) <= p.inter_dim) {
                    uint4 w4 = read_u32x4_unaligned(dw_exp + uint64_t(gn) * w_row_bytes + uint64_t(k16_0) * 8ULL);
                    float sc0 = kE4M3FN[ds_exp[uint64_t(gn) * s_row_bytes + k16_0]];
                    float sc1 = kE4M3FN[ds_exp[uint64_t(gn) * s_row_bytes + k16_0 + 1u]];
                    float4 f0, f1, f2, f3;
                    unpack_nvfp4_u32(w4.x, f0, f1); unpack_nvfp4_u32(w4.y, f2, f3);
                    half4 h0 = half4(f0 * sc0), h1 = half4(f1 * sc0), h2 = half4(f2 * sc0), h3 = half4(f3 * sc0);
                    Bs[kb + 0][ln] = h0.x; Bs[kb + 1][ln] = h0.y; Bs[kb + 2][ln] = h0.z; Bs[kb + 3][ln] = h0.w;
                    Bs[kb + 4][ln] = h1.x; Bs[kb + 5][ln] = h1.y; Bs[kb + 6][ln] = h1.z; Bs[kb + 7][ln] = h1.w;
                    Bs[kb + 8][ln] = h2.x; Bs[kb + 9][ln] = h2.y; Bs[kb + 10][ln] = h2.z; Bs[kb + 11][ln] = h2.w;
                    Bs[kb + 12][ln] = h3.x; Bs[kb + 13][ln] = h3.y; Bs[kb + 14][ln] = h3.z; Bs[kb + 15][ln] = h3.w;

                    unpack_nvfp4_u32(w4.z, f0, f1); unpack_nvfp4_u32(w4.w, f2, f3);
                    h0 = half4(f0 * sc1); h1 = half4(f1 * sc1); h2 = half4(f2 * sc1); h3 = half4(f3 * sc1);
                    Bs[kb + 16][ln] = h0.x; Bs[kb + 17][ln] = h0.y; Bs[kb + 18][ln] = h0.z; Bs[kb + 19][ln] = h0.w;
                    Bs[kb + 20][ln] = h1.x; Bs[kb + 21][ln] = h1.y; Bs[kb + 22][ln] = h1.z; Bs[kb + 23][ln] = h1.w;
                    Bs[kb + 24][ln] = h2.x; Bs[kb + 25][ln] = h2.y; Bs[kb + 26][ln] = h2.z; Bs[kb + 27][ln] = h2.w;
                    Bs[kb + 28][ln] = h3.x; Bs[kb + 29][ln] = h3.y; Bs[kb + 30][ln] = h3.z; Bs[kb + 31][ln] = h3.w;
                } else {
                    for (uint b = 0u; b < 2u; ++b) {
                        uint kk = kb + b * 16u;
                        if (gn < p.hidden_dim && (k0 + kk) < p.inter_dim) {
                            uint2 w2 = read_u32x2_unaligned(dw_exp + uint64_t(gn) * w_row_bytes + uint64_t(k16_0 + b) * 8ULL);
                            float sc = kE4M3FN[ds_exp[uint64_t(gn) * s_row_bytes + k16_0 + b]];
                            float4 f0, f1, f2, f3;
                            unpack_nvfp4_u32(w2.x, f0, f1); unpack_nvfp4_u32(w2.y, f2, f3);
                            half4 h0 = half4(f0 * sc), h1 = half4(f1 * sc), h2 = half4(f2 * sc), h3 = half4(f3 * sc);
                            Bs[kk + 0][ln] = h0.x; Bs[kk + 1][ln] = h0.y; Bs[kk + 2][ln] = h0.z; Bs[kk + 3][ln] = h0.w;
                            Bs[kk + 4][ln] = h1.x; Bs[kk + 5][ln] = h1.y; Bs[kk + 6][ln] = h1.z; Bs[kk + 7][ln] = h1.w;
                            Bs[kk + 8][ln] = h2.x; Bs[kk + 9][ln] = h2.y; Bs[kk + 10][ln] = h2.z; Bs[kk + 11][ln] = h2.w;
                            Bs[kk + 12][ln] = h3.x; Bs[kk + 13][ln] = h3.y; Bs[kk + 14][ln] = h3.z; Bs[kk + 15][ln] = h3.w;
                        } else {
                            for (uint d = 0u; d < 16u; ++d) Bs[kk + d][ln] = half(0.0h);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma[2], mb[4];
                simdgroup_load(ma[0], &As[sg_m + 0][kk], 72);
                simdgroup_load(ma[1], &As[sg_m + 8][kk], 72);
                simdgroup_load(mb[0], &Bs[kk][sg_n + 0], 72);
                simdgroup_load(mb[1], &Bs[kk][sg_n + 8], 72);
                simdgroup_load(mb[2], &Bs[kk][sg_n + 16], 72);
                simdgroup_load(mb[3], &Bs[kk][sg_n + 24], 72);
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* out_s = (threadgroup float*)(&Bs[0][0]);
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], out_s + (sg_m + i * 8) * 64 + (sg_n + j * 8), 64);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < cnt * 64u; idx += 128u) {
            uint lm = idx >> 6;
            uint ln = idx & 63u;
            uint gn = n_base + ln;
            if (gn < p.hidden_dim) {
                down_work[uint64_t(chunk + lm) * p.hidden_dim + gn] =
                    out_s[lm * 64 + ln] * d_ws2 * work_items[chunk + lm].weight;
            }
        }
    }
}

kernel void moe_union_mxfp8_gate_up_active_f32(
    device const float*          h_norm         [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uint*           active_experts [[buffer(3)]],
    device const uchar*          gw_base        [[buffer(4)]],
    device const uchar*          gs_base        [[buffer(5)]],
    device const uchar*          uw_base        [[buffer(6)]],
    device const uchar*          us_base        [[buffer(7)]],
    device float*                act_work       [[buffer(8)]],
    constant InkMoeParams&       p              [[buffer(9)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    uint e = active_experts[tgid.y];
    if (e >= p.num_experts) return;
    uint w_beg = expert_offsets[e];
    uint w_end = expert_offsets[e + 1];
    if (w_beg == w_end) return;

    uint sub_id = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = (tgid.x * 4u + sgid_in_tg) * 2u + sub_id; // 8 rows/TG (matches NVFP4 indirect grid)
    if (row >= p.inter_dim) return;

    uint k16_count = p.hidden_dim >> 4; // 144 / 16 = 9 exact iters
    uint64_t w_row_bytes = uint64_t(p.hidden_dim);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    device const uchar* gw = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* gs = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    device const uchar* uw = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* us = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    if (w_end - w_beg == 1u) {
        uint tok0 = work_items[w_beg].token_idx;
        device const float* x_tok = h_norm + uint64_t(tok0) * p.hidden_dim;
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
            uint elem = k16 << 4;
            uint g = k16 >> 1;
            device const float4* xp = (device const float4*)(x_tok + elem);
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

            uint4 g4 = read_u32x4_unaligned(gw + elem);
            g_acc += (dot(unpack_mxfp8_u32(g4.x), x0) + dot(unpack_mxfp8_u32(g4.y), x1)
                    + dot(unpack_mxfp8_u32(g4.z), x2) + dot(unpack_mxfp8_u32(g4.w), x3)) * ue8m0_to_f32(gs[g]);

            uint4 u4 = read_u32x4_unaligned(uw + elem);
            u_acc += (dot(unpack_mxfp8_u32(u4.x), x0) + dot(unpack_mxfp8_u32(u4.y), x1)
                    + dot(unpack_mxfp8_u32(u4.z), x2) + dot(unpack_mxfp8_u32(u4.w), x3)) * ue8m0_to_f32(us[g]);
        }
        g_acc += simd_shuffle_xor(g_acc, 8); g_acc += simd_shuffle_xor(g_acc, 4);
        g_acc += simd_shuffle_xor(g_acc, 2); g_acc += simd_shuffle_xor(g_acc, 1);
        u_acc += simd_shuffle_xor(u_acc, 8); u_acc += simd_shuffle_xor(u_acc, 4);
        u_acc += simd_shuffle_xor(u_acc, 2); u_acc += simd_shuffle_xor(u_acc, 1);
        if (sub_lane == 0u) {
            act_work[uint64_t(w_beg) * p.inter_dim + row] =
                softcap_f32(g_acc, p.gate_softcap) * sigmoid_f32(g_acc) * softcap_f32(u_acc, p.up_softcap);
        }
        return;
    }

    for (uint chunk = w_beg; chunk < w_end; chunk += 4u) {
        uint cnt = min(4u, w_end - chunk);
        uint tok0 = work_items[chunk].token_idx;
        uint tok1 = (cnt > 1u) ? work_items[chunk + 1u].token_idx : tok0;
        uint tok2 = (cnt > 2u) ? work_items[chunk + 2u].token_idx : tok0;
        uint tok3 = (cnt > 3u) ? work_items[chunk + 3u].token_idx : tok0;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
            uint elem = k16 << 4;
            uint g = k16 >> 1;
            uint4 g4 = read_u32x4_unaligned(gw + elem);
            float gsc = ue8m0_to_f32(gs[g]);
            float4 gw0 = unpack_mxfp8_u32(g4.x), gw1 = unpack_mxfp8_u32(g4.y);
            float4 gw2 = unpack_mxfp8_u32(g4.z), gw3 = unpack_mxfp8_u32(g4.w);
            {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok0) * p.hidden_dim + elem);
                g0 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * gsc;
            }
            if (cnt > 1u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok1) * p.hidden_dim + elem);
                g1 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * gsc;
            }
            if (cnt > 2u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok2) * p.hidden_dim + elem);
                g2 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * gsc;
            }
            if (cnt > 3u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok3) * p.hidden_dim + elem);
                g3 += (dot(gw0, xp[0]) + dot(gw1, xp[1]) + dot(gw2, xp[2]) + dot(gw3, xp[3])) * gsc;
            }

            uint4 u4 = read_u32x4_unaligned(uw + elem);
            float usc = ue8m0_to_f32(us[g]);
            float4 uw0 = unpack_mxfp8_u32(u4.x), uw1 = unpack_mxfp8_u32(u4.y);
            float4 uw2 = unpack_mxfp8_u32(u4.z), uw3 = unpack_mxfp8_u32(u4.w);
            {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok0) * p.hidden_dim + elem);
                u0 += (dot(uw0, xp[0]) + dot(uw1, xp[1]) + dot(uw2, xp[2]) + dot(uw3, xp[3])) * usc;
            }
            if (cnt > 1u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok1) * p.hidden_dim + elem);
                u1 += (dot(uw0, xp[0]) + dot(uw1, xp[1]) + dot(uw2, xp[2]) + dot(uw3, xp[3])) * usc;
            }
            if (cnt > 2u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok2) * p.hidden_dim + elem);
                u2 += (dot(uw0, xp[0]) + dot(uw1, xp[1]) + dot(uw2, xp[2]) + dot(uw3, xp[3])) * usc;
            }
            if (cnt > 3u) {
                device const float4* xp = (device const float4*)(h_norm + uint64_t(tok3) * p.hidden_dim + elem);
                u3 += (dot(uw0, xp[0]) + dot(uw1, xp[1]) + dot(uw2, xp[2]) + dot(uw3, xp[3])) * usc;
            }
        }

        float ga[4] = {g0, g1, g2, g3};
        float ua[4] = {u0, u1, u2, u3};
        for (uint c = 0; c < cnt; ++c) {
            float gv = ga[c], uv = ua[c];
            gv += simd_shuffle_xor(gv, 8); gv += simd_shuffle_xor(gv, 4);
            gv += simd_shuffle_xor(gv, 2); gv += simd_shuffle_xor(gv, 1);
            uv += simd_shuffle_xor(uv, 8); uv += simd_shuffle_xor(uv, 4);
            uv += simd_shuffle_xor(uv, 2); uv += simd_shuffle_xor(uv, 1);
            if (sub_lane == 0u) {
                act_work[uint64_t(chunk + c) * p.inter_dim + row] =
                    softcap_f32(gv, p.gate_softcap) * sigmoid_f32(gv) * softcap_f32(uv, p.up_softcap);
            }
        }
    }
}

kernel void moe_union_mxfp8_down_active_f32(
    device const float*          act_work       [[buffer(0)]],
    device const uint*           expert_offsets [[buffer(1)]],
    device const InkMoEWorkItem* work_items     [[buffer(2)]],
    device const uint*           active_experts [[buffer(3)]],
    device const uchar*          dw_base        [[buffer(4)]],
    device const uchar*          ds_base        [[buffer(5)]],
    device float*                down_work      [[buffer(6)]],
    constant InkMoeParams&       p              [[buffer(7)]],
    uint  sgid_in_tg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint2 tgid                                  [[threadgroup_position_in_grid]]
) {
    uint e = active_experts[tgid.y];
    if (e >= p.num_experts) return;
    uint w_beg = expert_offsets[e];
    uint w_end = expert_offsets[e + 1];
    if (w_beg == w_end) return;

    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = (tgid.x * 4u + sgid_in_tg) * 4u + sub_id; // 16 rows/TG
    if (row >= p.hidden_dim) return;

    uint k16_count = p.inter_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.inter_dim);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    device const uchar* dw = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* ds = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    if (w_end - w_beg == 1u) {
        device const float* x_act = act_work + uint64_t(w_beg) * p.inter_dim;
        float acc = 0.0f;
        for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
            uint elem = k16 << 4;
            uint g = k16 >> 1;
            device const float4* xp = (device const float4*)(x_act + elem);
            uint4 d4 = read_u32x4_unaligned(dw + elem);
            acc += (dot(unpack_mxfp8_u32(d4.x), xp[0]) + dot(unpack_mxfp8_u32(d4.y), xp[1])
                  + dot(unpack_mxfp8_u32(d4.z), xp[2]) + dot(unpack_mxfp8_u32(d4.w), xp[3])) * ue8m0_to_f32(ds[g]);
        }
        acc += simd_shuffle_xor(acc, 4); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 1);
        if (sub_lane == 0u) {
            down_work[uint64_t(w_beg) * p.hidden_dim + row] = acc * work_items[w_beg].weight;
        }
        return;
    }

    for (uint chunk = w_beg; chunk < w_end; chunk += 4u) {
        uint cnt = min(4u, w_end - chunk);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
            uint elem = k16 << 4;
            uint g = k16 >> 1;
            uint4 d4 = read_u32x4_unaligned(dw + elem);
            float dsc = ue8m0_to_f32(ds[g]);
            float4 w0 = unpack_mxfp8_u32(d4.x), w1 = unpack_mxfp8_u32(d4.y);
            float4 w2 = unpack_mxfp8_u32(d4.z), w3 = unpack_mxfp8_u32(d4.w);

            {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk) * p.inter_dim + elem);
                a0 += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
            if (cnt > 1u) {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk + 1u) * p.inter_dim + elem);
                a1 += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
            if (cnt > 2u) {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk + 2u) * p.inter_dim + elem);
                a2 += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
            if (cnt > 3u) {
                device const float4* xp = (device const float4*)(act_work + uint64_t(chunk + 3u) * p.inter_dim + elem);
                a3 += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
        }

        float aa[4] = {a0, a1, a2, a3};
        for (uint c = 0; c < cnt; ++c) {
            float v = aa[c];
            v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 1);
            if (sub_lane == 0u) {
                down_work[uint64_t(chunk + c) * p.hidden_dim + row] = v * work_items[chunk + c].weight;
            }
        }
    }
}
