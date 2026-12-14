#include "common.metal"

// =============================================================================
// 1. RMSNorm (standard w * x / rms, or unit weight x / rms when has_weight==0)
//    has_weight: 0 = unit weight, 1 = BF16 weight, 2 = F32 weight
// =============================================================================

kernel void rmsnorm_f32(
    device const float* x            [[buffer(0)]], // [M, D]
    device const uchar* w_base       [[buffer(1)]], // BF16 or F32 weight
    device float*       out          [[buffer(2)]], // [M, D]
    constant InkRmsNormParams& p     [[buffer(3)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  m                          [[threadgroup_position_in_grid]]
) {
    if (m >= p.M) {
        return;
    }
    threadgroup float sg_sums[8];

    device const float* xm = x + uint64_t(m) * p.D;
    device float* ym = out + uint64_t(m) * p.D;

    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float v = xm[d];
        sq += v * v;
    }

    float s = simd_sum(sq);
    if (lane == 0) {
        sg_sums[sgid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            total += sg_sums[i];
        }
        sg_sums[0] = rsqrt(total / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    device const uchar* wp = w_base + p.w_offset;

    for (uint d = tid; d < p.D; d += 256u) {
        float v = xm[d] * inv_rms;
        if (p.has_weight == 1u) {
            v *= float(read_bf16_unaligned(wp + uint64_t(d) * 2ULL));
        } else if (p.has_weight == 2u) {
            v *= read_f32_unaligned(wp + uint64_t(d) * 4ULL);
        }
        ym[d] = v;
    }
}

// Per-head RMSNorm: x is [M, n_heads, head_dim], weight is [head_dim] (F32 or unit)
kernel void rmsnorm_per_head_f32(
    device float*       x            [[buffer(0)]], // in-place or copy to out
    device const uchar* w_base       [[buffer(1)]],
    device float*       out          [[buffer(2)]],
    constant InkRmsNormParams& p     [[buffer(3)]], // D = head_dim, M = total_heads (M_tok * n_heads)
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    // 4 simdgroups per TG, 1 simdgroup per head!
    uint head_idx = tgid * 4u + sgid;
    if (head_idx >= p.M) {
        return;
    }
    device const float* xh = x + uint64_t(head_idx) * p.D;
    device float* yh = out + uint64_t(head_idx) * p.D;

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        float v = xh[d];
        sq += v * v;
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
    device const uchar* wp = w_base + p.w_offset;

    for (uint d = lane; d < p.D; d += 32u) {
        float v = xh[d] * inv_rms;
        if (p.has_weight == 1u) {
            v *= float(read_bf16_unaligned(wp + uint64_t(d) * 2ULL));
        } else if (p.has_weight == 2u) {
            v *= read_f32_unaligned(wp + uint64_t(d) * 4ULL);
        }
        yh[d] = v;
    }
}

// =============================================================================
// 2. Fused Attention Residual (AttnRes, spec §4.3)
//    S = [B_0, ..., B_{n-2}, partial], K_i = RMSNorm_no_gamma(S_i),
//    a_{q,i} = dot(K_i, Q_q) / sqrt(D), w_q = softmax(a_q), y_q = sum_i w_{q,i} * K_i
// =============================================================================

struct InkAttnResScratch {
    float sg_sq[8][8];
    float sg_dot[8][4][8];
    float weights[4][8];
    float norm_inv[4];
};

static inline void attn_res_core(
    device const uchar* q_base,
    uint64_t            q_off,
    device float*       out,
    constant InkAttnResParams& p,
    bool                do_norm,
    device const uchar* norm_w_base,
    uint64_t            norm_w_off,
    threadgroup InkAttnResScratch& sh,
    uint                tid,
    uint                sgid,
    uint                lane,
    uint                m
) {
    constexpr uint MAX_STATES = 8;
    constexpr uint MAX_QUERIES = 4;

    uint n_states = min(p.n_states, MAX_STATES);
    uint n_queries = min(p.n_queries, MAX_QUERIES);
    float inv_sqrt_d = rsqrt(float(p.D));
    uint d4_cnt = p.D >> 2;
    uint d_tail = d4_cnt << 2;
    uint tail_cnt = p.D - d_tail;

    uint64_t q_stride_b = uint64_t(p.q_stride_elems) * 4ULL;
    device const uchar* qp0 = q_base + q_off;
    device const uchar* qp1 = (n_queries > 1u) ? (qp0 + q_stride_b) : qp0;
    device const uchar* qp2 = (n_queries > 2u) ? (qp0 + 2ULL * q_stride_b) : qp0;
    device const uchar* qp3 = (n_queries > 3u) ? (qp0 + 3ULL * q_stride_b) : qp0;

    // 1. Single pass per state: compute ||state||^2 and all query dot products with 0 internal barriers.
    for (uint s_idx = 0; s_idx < n_states; ++s_idx) {
        device const float* sp = (device const float*)(p.state_addrs[s_idx]) + uint64_t(m) * p.D;
        float sq = 0.0f;
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
        for (uint d4 = tid; d4 < d4_cnt; d4 += 256u) {
            uint d = d4 << 2;
            float4 kv = float4(sp[d], sp[d + 1u], sp[d + 2u], sp[d + 3u]);
            sq += dot(kv, kv);
            uint64_t boff = uint64_t(d) * 4ULL;
            qd0 += dot(kv, as_type<float4>(read_u32x4_unaligned(qp0 + boff)));
            if (n_queries > 1u) qd1 += dot(kv, as_type<float4>(read_u32x4_unaligned(qp1 + boff)));
            if (n_queries > 2u) qd2 += dot(kv, as_type<float4>(read_u32x4_unaligned(qp2 + boff)));
            if (n_queries > 3u) qd3 += dot(kv, as_type<float4>(read_u32x4_unaligned(qp3 + boff)));
        }
        if (tid < tail_cnt) {
            uint d = d_tail + tid;
            float kv = sp[d];
            sq += kv * kv;
            uint64_t boff = uint64_t(d) * 4ULL;
            qd0 += kv * read_f32_unaligned(qp0 + boff);
            if (n_queries > 1u) qd1 += kv * read_f32_unaligned(qp1 + boff);
            if (n_queries > 2u) qd2 += kv * read_f32_unaligned(qp2 + boff);
            if (n_queries > 3u) qd3 += kv * read_f32_unaligned(qp3 + boff);
        }

        float sum_sq = simd_sum(sq);
        float s0 = simd_sum(qd0);
        float s1 = (n_queries > 1u) ? simd_sum(qd1) : 0.0f;
        float s2 = (n_queries > 2u) ? simd_sum(qd2) : 0.0f;
        float s3 = (n_queries > 3u) ? simd_sum(qd3) : 0.0f;
        if (lane == 0u) {
            sh.sg_sq[s_idx][sgid] = sum_sq;
            sh.sg_dot[s_idx][0][sgid] = s0;
            if (n_queries > 1u) sh.sg_dot[s_idx][1][sgid] = s1;
            if (n_queries > 2u) sh.sg_dot[s_idx][2][sgid] = s2;
            if (n_queries > 3u) sh.sg_dot[s_idx][3][sgid] = s3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. SG 0 computes inv_rms, logits, softmax, and effective weights (softmax * inv_rms) in parallel!
    if (sgid == 0u) {
        uint q = lane >> 3;  // 0..3
        uint s = lane & 7u;  // 0..7
        float irms = 0.0f;
        float logit = -INFINITY;
        if (s < n_states) {
            float tot = sh.sg_sq[s][0] + sh.sg_sq[s][1] + sh.sg_sq[s][2] + sh.sg_sq[s][3]
                      + sh.sg_sq[s][4] + sh.sg_sq[s][5] + sh.sg_sq[s][6] + sh.sg_sq[s][7];
            irms = rsqrt(tot / float(p.D) + p.eps);
            if (q < n_queries) {
                float dtot = sh.sg_dot[s][q][0] + sh.sg_dot[s][q][1] + sh.sg_dot[s][q][2] + sh.sg_dot[s][q][3]
                           + sh.sg_dot[s][q][4] + sh.sg_dot[s][q][5] + sh.sg_dot[s][q][6] + sh.sg_dot[s][q][7];
                logit = dtot * irms * inv_sqrt_d;
            }
        }
        float mx = logit;
        mx = max(mx, simd_shuffle_xor(mx, 4));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        mx = max(mx, simd_shuffle_xor(mx, 1));
        float ew = (q < n_queries && s < n_states) ? exp(logit - mx) : 0.0f;
        float esum = ew;
        esum += simd_shuffle_xor(esum, 4);
        esum += simd_shuffle_xor(esum, 2);
        esum += simd_shuffle_xor(esum, 1);
        if (q < n_queries && s < n_states) {
            sh.weights[q][s] = (ew / esum) * irms;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Weighted combination over states (L1 hot) without k_reg stack spill.
    if (!do_norm) {
        device float* yq0 = out + uint64_t(m) * p.D;
        device float* yq1 = yq0 + uint64_t(p.M) * p.D;
        device float* yq2 = yq0 + 2ULL * uint64_t(p.M) * p.D;
        device float* yq3 = yq0 + 3ULL * uint64_t(p.M) * p.D;

        for (uint d4 = tid; d4 < d4_cnt; d4 += 256u) {
            uint d = d4 << 2;
            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
            for (uint s = 0; s < n_states; ++s) {
                device const float* sp = (device const float*)(p.state_addrs[s]) + uint64_t(m) * p.D + d;
                float4 kv = float4(sp[0], sp[1], sp[2], sp[3]);
                a0 += sh.weights[0][s] * kv;
                if (n_queries > 1u) a1 += sh.weights[1][s] * kv;
                if (n_queries > 2u) a2 += sh.weights[2][s] * kv;
                if (n_queries > 3u) a3 += sh.weights[3][s] * kv;
            }
            yq0[d] = a0.x; yq0[d + 1u] = a0.y; yq0[d + 2u] = a0.z; yq0[d + 3u] = a0.w;
            if (n_queries > 1u) { yq1[d] = a1.x; yq1[d + 1u] = a1.y; yq1[d + 2u] = a1.z; yq1[d + 3u] = a1.w; }
            if (n_queries > 2u) { yq2[d] = a2.x; yq2[d + 1u] = a2.y; yq2[d + 2u] = a2.z; yq2[d + 3u] = a2.w; }
            if (n_queries > 3u) { yq3[d] = a3.x; yq3[d + 1u] = a3.y; yq3[d + 2u] = a3.z; yq3[d + 3u] = a3.w; }
        }
        if (tid < tail_cnt) {
            uint d = d_tail + tid;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint s = 0; s < n_states; ++s) {
                float kv = ((device const float*)(p.state_addrs[s]))[uint64_t(m) * p.D + d];
                a0 += sh.weights[0][s] * kv;
                if (n_queries > 1u) a1 += sh.weights[1][s] * kv;
                if (n_queries > 2u) a2 += sh.weights[2][s] * kv;
                if (n_queries > 3u) a3 += sh.weights[3][s] * kv;
            }
            yq0[d] = a0;
            if (n_queries > 1u) yq1[d] = a1;
            if (n_queries > 2u) yq2[d] = a2;
            if (n_queries > 3u) yq3[d] = a3;
        }
    } else {
        device const uchar* nw = norm_w_base + norm_w_off;
        for (uint q = 0; q < n_queries; ++q) {
            device float* yq = out + (uint64_t(q) * p.M + m) * p.D;
            float y_sq = 0.0f;
            for (uint d4 = tid; d4 < d4_cnt; d4 += 256u) {
                uint d = d4 << 2;
                float4 acc = float4(0.0f);
                for (uint s = 0; s < n_states; ++s) {
                    device const float* sp = (device const float*)(p.state_addrs[s]) + uint64_t(m) * p.D + d;
                    acc += sh.weights[q][s] * float4(sp[0], sp[1], sp[2], sp[3]);
                }
                yq[d] = acc.x; yq[d + 1u] = acc.y; yq[d + 2u] = acc.z; yq[d + 3u] = acc.w;
                y_sq += dot(acc, acc);
            }
            if (tid < tail_cnt) {
                uint d = d_tail + tid;
                float acc = 0.0f;
                for (uint s = 0; s < n_states; ++s) {
                    acc += sh.weights[q][s] * ((device const float*)(p.state_addrs[s]))[uint64_t(m) * p.D + d];
                }
                yq[d] = acc;
                y_sq += acc * acc;
            }
            float ssq = simd_sum(y_sq);
            if (lane == 0u) sh.sg_sq[0][sgid] = ssq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = sh.sg_sq[0][0] + sh.sg_sq[0][1] + sh.sg_sq[0][2] + sh.sg_sq[0][3]
                          + sh.sg_sq[0][4] + sh.sg_sq[0][5] + sh.sg_sq[0][6] + sh.sg_sq[0][7];
                sh.norm_inv[0] = rsqrt(tot / float(p.D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float n_inv = sh.norm_inv[0];
            for (uint d4 = tid; d4 < d4_cnt; d4 += 256u) {
                uint d = d4 << 2;
                uint2 w2 = read_u32x2_unaligned(nw + uint64_t(d) * 2ULL);
                bfloat4 bw = as_type<bfloat4>(w2);
                yq[d]      *= n_inv * float(bw.x);
                yq[d + 1u] *= n_inv * float(bw.y);
                yq[d + 2u] *= n_inv * float(bw.z);
                yq[d + 3u] *= n_inv * float(bw.w);
            }
            if (tid < tail_cnt) {
                uint d = d_tail + tid;
                yq[d] *= n_inv * float(read_bf16_unaligned(nw + uint64_t(d) * 2ULL));
            }
        }
    }
}

kernel void attn_res_f32(
    device const uchar* q_base       [[buffer(0)]], // F32 queries [N_q, D] at p.q_offset
    device float*       out          [[buffer(1)]], // [N_q, M, D]
    constant InkAttnResParams& p     [[buffer(2)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  m                          [[threadgroup_position_in_grid]]
) {
    threadgroup InkAttnResScratch sh;
    if (m >= p.M) return;
    attn_res_core(q_base, p.q_offset, out, p, false, q_base, 0,
                  sh, tid, sgid, lane, m);
}

kernel void attn_res_batch_f32(
    device const uchar* q_base            [[buffer(0)]],
    constant InkAttnResBatchParams& bp    [[buffer(1)]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]]
) {
    threadgroup InkAttnResScratch sh;
    uint m = tgid.x;
    uint c = tgid.y;
    if (m >= bp.base.M || c >= bp.core_len) return;
    attn_res_core(q_base,
                  bp.base.q_offset + uint64_t(c) * bp.q_c_stride_bytes,
                  (device float*)(bp.out_addrs[c]),
                  bp.base, false, q_base, 0,
                  sh, tid, sgid, lane, m);
}

kernel void attn_res_norm_f32(
    device const uchar* q_base       [[buffer(0)]],
    device const uchar* norm_w_base  [[buffer(1)]],
    device float*       out          [[buffer(2)]],
    constant InkAttnResParams& p     [[buffer(3)]],
    constant uint64_t&  norm_w_off   [[buffer(4)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  m                          [[threadgroup_position_in_grid]]
) {
    threadgroup InkAttnResScratch sh;
    if (m >= p.M) return;
    attn_res_core(q_base, p.q_offset, out, p, true, norm_w_base, norm_w_off,
                  sh, tid, sgid, lane, m);
}

// ---- 1024-thread AttnRes (decode path): one TG per row, 32 simdgroups ----
struct InkAttnResScratch1k {
    float sg_sq[8][32];
    float sg_dot[8][4][32];
    float weights[4][8];
    float norm_inv[4];
};

static inline void attn_res_core_1k(
    device const uchar* q_base,
    uint64_t            q_off,
    device float*       out,
    constant InkAttnResParams& p,
    bool                do_norm,
    device const uchar* norm_w_base,
    uint64_t            norm_w_off,
    threadgroup InkAttnResScratch1k& sh,
    uint                tid,
    uint                sgid,
    uint                lane,
    uint                m
) {
    constexpr uint MAX_STATES = 8;
    constexpr uint MAX_QUERIES = 4;

    uint n_states = min(p.n_states, MAX_STATES);
    uint n_queries = min(p.n_queries, MAX_QUERIES);
    float inv_sqrt_d = rsqrt(float(p.D));
    uint d4_cnt = p.D >> 2;
    uint d_tail = d4_cnt << 2;
    uint tail_cnt = p.D - d_tail;

    uint64_t q_stride_b = uint64_t(p.q_stride_elems) * 4ULL;
    device const uchar* qp0 = q_base + q_off;
    device const uchar* qp1 = (n_queries > 1u) ? (qp0 + q_stride_b) : qp0;
    device const uchar* qp2 = (n_queries > 2u) ? (qp0 + 2ULL * q_stride_b) : qp0;
    device const uchar* qp3 = (n_queries > 3u) ? (qp0 + 3ULL * q_stride_b) : qp0;

    // 1. Single pass per state: compute ||state||^2 and all query dot products with 0 internal barriers.
    for (uint s_idx = 0; s_idx < n_states; ++s_idx) {
        device const float* sp = (device const float*)(p.state_addrs[s_idx]) + uint64_t(m) * p.D;
        float sq = 0.0f;
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
        for (uint d4 = tid; d4 < d4_cnt; d4 += 1024u) {
            uint d = d4 << 2;
            float4 kv = float4(sp[d], sp[d + 1u], sp[d + 2u], sp[d + 3u]);
            sq += dot(kv, kv);
            uint64_t boff = uint64_t(d) * 4ULL;
            qd0 += dot(kv, as_type<float4>(read_u32x4_unaligned(qp0 + boff)));
            if (n_queries > 1u) qd1 += dot(kv, as_type<float4>(read_u32x4_unaligned(qp1 + boff)));
            if (n_queries > 2u) qd2 += dot(kv, as_type<float4>(read_u32x4_unaligned(qp2 + boff)));
            if (n_queries > 3u) qd3 += dot(kv, as_type<float4>(read_u32x4_unaligned(qp3 + boff)));
        }
        if (tid < tail_cnt) {
            uint d = d_tail + tid;
            float kv = sp[d];
            sq += kv * kv;
            uint64_t boff = uint64_t(d) * 4ULL;
            qd0 += kv * read_f32_unaligned(qp0 + boff);
            if (n_queries > 1u) qd1 += kv * read_f32_unaligned(qp1 + boff);
            if (n_queries > 2u) qd2 += kv * read_f32_unaligned(qp2 + boff);
            if (n_queries > 3u) qd3 += kv * read_f32_unaligned(qp3 + boff);
        }

        float sum_sq = simd_sum(sq);
        float s0 = simd_sum(qd0);
        float s1 = (n_queries > 1u) ? simd_sum(qd1) : 0.0f;
        float s2 = (n_queries > 2u) ? simd_sum(qd2) : 0.0f;
        float s3 = (n_queries > 3u) ? simd_sum(qd3) : 0.0f;
        if (lane == 0u) {
            sh.sg_sq[s_idx][sgid] = sum_sq;
            sh.sg_dot[s_idx][0][sgid] = s0;
            if (n_queries > 1u) sh.sg_dot[s_idx][1][sgid] = s1;
            if (n_queries > 2u) sh.sg_dot[s_idx][2][sgid] = s2;
            if (n_queries > 3u) sh.sg_dot[s_idx][3][sgid] = s3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. SG 0 computes inv_rms, logits, softmax, and effective weights (softmax * inv_rms) in parallel!
    if (sgid == 0u) {
        uint q = lane >> 3;  // 0..3
        uint s = lane & 7u;  // 0..7
        float irms = 0.0f;
        float logit = -INFINITY;
        if (s < n_states) {
            float tot = 0.0f;
            for (uint g = 0; g < 32u; ++g) tot += sh.sg_sq[s][g];
            irms = rsqrt(tot / float(p.D) + p.eps);
            if (q < n_queries) {
                float dtot = 0.0f;
                for (uint g = 0; g < 32u; ++g) dtot += sh.sg_dot[s][q][g];
                logit = dtot * irms * inv_sqrt_d;
            }
        }
        float mx = logit;
        mx = max(mx, simd_shuffle_xor(mx, 4));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        mx = max(mx, simd_shuffle_xor(mx, 1));
        float ew = (q < n_queries && s < n_states) ? exp(logit - mx) : 0.0f;
        float esum = ew;
        esum += simd_shuffle_xor(esum, 4);
        esum += simd_shuffle_xor(esum, 2);
        esum += simd_shuffle_xor(esum, 1);
        if (q < n_queries && s < n_states) {
            sh.weights[q][s] = (ew / esum) * irms;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Weighted combination over states (L1 hot) without k_reg stack spill.
    if (!do_norm) {
        device float* yq0 = out + uint64_t(m) * p.D;
        device float* yq1 = yq0 + uint64_t(p.M) * p.D;
        device float* yq2 = yq0 + 2ULL * uint64_t(p.M) * p.D;
        device float* yq3 = yq0 + 3ULL * uint64_t(p.M) * p.D;

        for (uint d4 = tid; d4 < d4_cnt; d4 += 1024u) {
            uint d = d4 << 2;
            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
            for (uint s = 0; s < n_states; ++s) {
                device const float* sp = (device const float*)(p.state_addrs[s]) + uint64_t(m) * p.D + d;
                float4 kv = float4(sp[0], sp[1], sp[2], sp[3]);
                a0 += sh.weights[0][s] * kv;
                if (n_queries > 1u) a1 += sh.weights[1][s] * kv;
                if (n_queries > 2u) a2 += sh.weights[2][s] * kv;
                if (n_queries > 3u) a3 += sh.weights[3][s] * kv;
            }
            yq0[d] = a0.x; yq0[d + 1u] = a0.y; yq0[d + 2u] = a0.z; yq0[d + 3u] = a0.w;
            if (n_queries > 1u) { yq1[d] = a1.x; yq1[d + 1u] = a1.y; yq1[d + 2u] = a1.z; yq1[d + 3u] = a1.w; }
            if (n_queries > 2u) { yq2[d] = a2.x; yq2[d + 1u] = a2.y; yq2[d + 2u] = a2.z; yq2[d + 3u] = a2.w; }
            if (n_queries > 3u) { yq3[d] = a3.x; yq3[d + 1u] = a3.y; yq3[d + 2u] = a3.z; yq3[d + 3u] = a3.w; }
        }
        if (tid < tail_cnt) {
            uint d = d_tail + tid;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint s = 0; s < n_states; ++s) {
                float kv = ((device const float*)(p.state_addrs[s]))[uint64_t(m) * p.D + d];
                a0 += sh.weights[0][s] * kv;
                if (n_queries > 1u) a1 += sh.weights[1][s] * kv;
                if (n_queries > 2u) a2 += sh.weights[2][s] * kv;
                if (n_queries > 3u) a3 += sh.weights[3][s] * kv;
            }
            yq0[d] = a0;
            if (n_queries > 1u) yq1[d] = a1;
            if (n_queries > 2u) yq2[d] = a2;
            if (n_queries > 3u) yq3[d] = a3;
        }
    } else {
        device const uchar* nw = norm_w_base + norm_w_off;
        for (uint q = 0; q < n_queries; ++q) {
            device float* yq = out + (uint64_t(q) * p.M + m) * p.D;
            float y_sq = 0.0f;
            for (uint d4 = tid; d4 < d4_cnt; d4 += 1024u) {
                uint d = d4 << 2;
                float4 acc = float4(0.0f);
                for (uint s = 0; s < n_states; ++s) {
                    device const float* sp = (device const float*)(p.state_addrs[s]) + uint64_t(m) * p.D + d;
                    acc += sh.weights[q][s] * float4(sp[0], sp[1], sp[2], sp[3]);
                }
                yq[d] = acc.x; yq[d + 1u] = acc.y; yq[d + 2u] = acc.z; yq[d + 3u] = acc.w;
                y_sq += dot(acc, acc);
            }
            if (tid < tail_cnt) {
                uint d = d_tail + tid;
                float acc = 0.0f;
                for (uint s = 0; s < n_states; ++s) {
                    acc += sh.weights[q][s] * ((device const float*)(p.state_addrs[s]))[uint64_t(m) * p.D + d];
                }
                yq[d] = acc;
                y_sq += acc * acc;
            }
            float ssq = simd_sum(y_sq);
            if (lane == 0u) sh.sg_sq[0][sgid] = ssq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint g = 0; g < 32u; ++g) tot += sh.sg_sq[0][g];
                sh.norm_inv[0] = rsqrt(tot / float(p.D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float n_inv = sh.norm_inv[0];
            for (uint d4 = tid; d4 < d4_cnt; d4 += 1024u) {
                uint d = d4 << 2;
                uint2 w2 = read_u32x2_unaligned(nw + uint64_t(d) * 2ULL);
                bfloat4 bw = as_type<bfloat4>(w2);
                yq[d]      *= n_inv * float(bw.x);
                yq[d + 1u] *= n_inv * float(bw.y);
                yq[d + 2u] *= n_inv * float(bw.z);
                yq[d + 3u] *= n_inv * float(bw.w);
            }
            if (tid < tail_cnt) {
                uint d = d_tail + tid;
                yq[d] *= n_inv * float(read_bf16_unaligned(nw + uint64_t(d) * 2ULL));
            }
        }
    }
}

kernel void attn_res_1k_f32(
    device const uchar* q_base       [[buffer(0)]],
    device float*       out          [[buffer(1)]],
    constant InkAttnResParams& p     [[buffer(2)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  m                          [[threadgroup_position_in_grid]]
) {
    threadgroup InkAttnResScratch1k sh;
    if (m >= p.M) return;
    attn_res_core_1k(q_base, p.q_offset, out, p, false, q_base, 0, sh, tid, sgid, lane, m);
}

kernel void attn_res_norm_1k_f32(
    device const uchar* q_base       [[buffer(0)]],
    device const uchar* norm_w_base  [[buffer(1)]],
    device float*       out          [[buffer(2)]],
    constant InkAttnResParams& p     [[buffer(3)]],
    constant uint64_t&  norm_w_off   [[buffer(4)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  m                          [[threadgroup_position_in_grid]]
) {
    threadgroup InkAttnResScratch1k sh;
    if (m >= p.M) return;
    attn_res_core_1k(q_base, p.q_offset, out, p, true, norm_w_base, norm_w_off, sh, tid, sgid, lane, m);
}

// =============================================================================
// 3. Loop Message Controller (spec §4.4)
//    Stage 1: RMSNorm_no_gamma(x) || RMSNorm_no_gamma(m) -> pair [M, 2*D]
//    Stage 2: gemv/gemm_bf16_f32(down_weight) -> hidden [M, 64]
//    Stage 3: controller_apply_f32: (1 - tanh(h @ forget^T))*x + tanh(h @ gain^T)*m
// =============================================================================

kernel void controller_rms_concat_f32(
    device const float* x            [[buffer(0)]], // [M, D]
    device const float* msg          [[buffer(1)]], // [M, D]
    device float*       pair_out     [[buffer(2)]], // [M, 2*D]
    constant InkControllerParams& p  [[buffer(3)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  m                          [[threadgroup_position_in_grid]]
) {
    if (m >= p.M) {
        return;
    }
    threadgroup float sg_x[8];
    threadgroup float sg_m[8];

    device const float* xm = x + uint64_t(m) * p.D;
    device const float* mm = msg + uint64_t(m) * p.D;
    device float* pm = pair_out + uint64_t(m) * (p.D * 2u);

    float sx = 0.0f;
    float sm = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float vx = xm[d];
        float vm = mm[d];
        sx += vx * vx;
        sm += vm * vm;
    }
    float rx = simd_sum(sx);
    float rm = simd_sum(sm);
    if (lane == 0) {
        sg_x[sgid] = rx;
        sg_m[sgid] = rm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tx = 0.0f, tm = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            tx += sg_x[i];
            tm += sg_m[i];
        }
        sg_x[0] = rsqrt(tx / float(p.D) + p.eps);
        sg_m[0] = rsqrt(tm / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = sg_x[0];
    float inv_m = sg_m[0];
    for (uint d = tid; d < p.D; d += 256u) {
        pm[d] = xm[d] * inv_x;
        pm[p.D + d] = mm[d] * inv_m;
    }
}

kernel void controller_apply_f32(
    device const float* hidden       [[buffer(0)]], // [M, 64]
    device const uchar* forget_base  [[buffer(1)]],
    device const uchar* gain_base    [[buffer(2)]],
    device const float* x            [[buffer(3)]], // [M, D]
    device const float* msg          [[buffer(4)]], // [M, D]
    device float*       out          [[buffer(5)]], // [M, D]
    constant InkControllerParams& p  [[buffer(6)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    // tgid.x -> channel d_blk (128 threads/TG), tgid.y -> token m
    uint d = tgid.x * 128u + tid;
    uint m = tgid.y;
    if (m >= p.M) {
        return;
    }
    threadgroup float h_shared[64];
    if (tid < p.rank) {
        h_shared[tid] = hidden[uint64_t(m) * p.rank + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= p.D) {
        return;
    }

    uint64_t row_off = uint64_t(d) * uint64_t(p.rank) * 2ULL;
    device const uchar* fp = forget_base + p.forget_w_off + row_off;
    device const uchar* gp = gain_base + p.gain_w_off + row_off;

    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (uint k = 0; k < p.rank; k += 8) {
        float4 h0 = *(threadgroup const float4*)(h_shared + k);
        float4 h1 = *(threadgroup const float4*)(h_shared + k + 4);

        uint4 fb = read_u32x4_unaligned(fp + uint64_t(k) * 2ULL);
        f_acc += dot(float4(as_type<bfloat4>(fb.xy)), h0)
               + dot(float4(as_type<bfloat4>(fb.zw)), h1);

        uint4 gb = read_u32x4_unaligned(gp + uint64_t(k) * 2ULL);
        g_acc += dot(float4(as_type<bfloat4>(gb.xy)), h0)
               + dot(float4(as_type<bfloat4>(gb.zw)), h1);
    }

    uint64_t idx = uint64_t(m) * p.D + d;
    float forget = tanh(f_acc);
    float gain = tanh(g_acc);
    out[idx] = (1.0f - forget) * x[idx] + gain * msg[idx];
}

// Single-pass RMS + down_weight for M=1 using dot-product linearity:
// dot(W_down, [x*inv_x, msg*inv_m]) = inv_x*dot(W_down[:,:D], x) + inv_m*dot(W_down[:,D:], msg)
// Zero ctrl_pair_buf DRAM writes and zero TG barriers! Grid=(rank, 1), TG=(32, 1).
kernel void controller_rms_down_m1_f32(
    device const float* x            [[buffer(0)]], // [D]
    device const float* msg          [[buffer(1)]], // [D]
    device const uchar* down_base    [[buffer(2)]], // BF16 [rank, 2*D]
    device float*       hidden_out   [[buffer(3)]], // [rank]
    constant InkControllerParams& p  [[buffer(4)]],
    constant uint64_t&  down_w_off   [[buffer(5)]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  r                          [[threadgroup_position_in_grid]]
) {
    if (r >= p.rank) return;
    uint k8_count = p.D >> 3;
    uint64_t row_bytes = uint64_t(p.D * 2u) * 2ULL;
    device const uchar* wrow = down_base + down_w_off + uint64_t(r) * row_bytes;

    float sx = 0.0f, sm = 0.0f, dx = 0.0f, dm = 0.0f;
    for (uint k8 = lane; k8 < k8_count; k8 += 32u) {
        uint elem = k8 << 3;
        device const float4* xp = (device const float4*)(x + elem);
        device const float4* mp = (device const float4*)(msg + elem);
        float4 x0 = xp[0], x1 = xp[1];
        float4 m0 = mp[0], m1 = mp[1];
        sx += dot(x0, x0) + dot(x1, x1);
        sm += dot(m0, m0) + dot(m1, m1);

        uint4 wb0 = read_u32x4_unaligned(wrow + uint64_t(elem) * 2ULL);
        dx += dot(float4(as_type<bfloat4>(wb0.xy)), x0)
            + dot(float4(as_type<bfloat4>(wb0.zw)), x1);

        uint4 wb1 = read_u32x4_unaligned(wrow + uint64_t(p.D + elem) * 2ULL);
        dm += dot(float4(as_type<bfloat4>(wb1.xy)), m0)
            + dot(float4(as_type<bfloat4>(wb1.zw)), m1);
    }

    float tot_sx = simd_sum(sx);
    float tot_sm = simd_sum(sm);
    float tot_dx = simd_sum(dx);
    float tot_dm = simd_sum(dm);
    if (lane == 0u) {
        float inv_x = rsqrt(tot_sx / float(p.D) + p.eps);
        float inv_m = rsqrt(tot_sm / float(p.D) + p.eps);
        hidden_out[r] = inv_x * tot_dx + inv_m * tot_dm;
    }
}

// Batched 3-way attention controller Stage 1 (M=1): grid=(rank, 3), TG=(32, 1)
kernel void controller_rms_down_3_f32(
    device float*            hidden3 [[buffer(0)]], // [3, rank]
    constant InkCtrl3Params& p       [[buffer(1)]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    uint r = tgid.x;
    uint j = tgid.y;
    if (r >= p.rank || j >= 3u) return;

    uint k8_count = p.D >> 3;
    uint64_t row_bytes = uint64_t(p.D * 2u) * 2ULL;
    device const float* x = (device const float*)(p.x_addrs[j]);
    device const float* msg = (device const float*)(p.msg_addrs[j]);
    device const uchar* wrow = (device const uchar*)(p.down_addrs[j]) + uint64_t(r) * row_bytes;

    float sx = 0.0f, sm = 0.0f, dx = 0.0f, dm = 0.0f;
    for (uint k8 = lane; k8 < k8_count; k8 += 32u) {
        uint elem = k8 << 3;
        device const float4* xp = (device const float4*)(x + elem);
        device const float4* mp = (device const float4*)(msg + elem);
        float4 x0 = xp[0], x1 = xp[1];
        float4 m0 = mp[0], m1 = mp[1];
        sx += dot(x0, x0) + dot(x1, x1);
        sm += dot(m0, m0) + dot(m1, m1);

        uint4 wb0 = read_u32x4_unaligned(wrow + uint64_t(elem) * 2ULL);
        dx += dot(float4(as_type<bfloat4>(wb0.xy)), x0)
            + dot(float4(as_type<bfloat4>(wb0.zw)), x1);

        uint4 wb1 = read_u32x4_unaligned(wrow + uint64_t(p.D + elem) * 2ULL);
        dm += dot(float4(as_type<bfloat4>(wb1.xy)), m0)
            + dot(float4(as_type<bfloat4>(wb1.zw)), m1);
    }

    float tot_sx = simd_sum(sx);
    float tot_sm = simd_sum(sm);
    float tot_dx = simd_sum(dx);
    float tot_dm = simd_sum(dm);
    if (lane == 0u) {
        float inv_x = rsqrt(tot_sx / float(p.D) + p.eps);
        float inv_m = rsqrt(tot_sm / float(p.D) + p.eps);
        hidden3[uint64_t(j) * p.rank + r] = inv_x * tot_dx + inv_m * tot_dm;
    }
}

// Batched 3-way attention controller Stage 2: grid=((D+127)/128, M, 3), TG=(128, 1)
kernel void controller_apply_3_f32(
    device const float*      hidden3 [[buffer(0)]], // [3, M, rank] (stride = hid_stride_floats? pass M*rank)
    constant InkCtrl3Params& p       [[buffer(1)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint3 tgid                       [[threadgroup_position_in_grid]]
) {
    uint d = tgid.x * 128u + tid;
    uint m = tgid.y;
    uint j = tgid.z;
    if (m >= p.M || j >= 3u) return;

    threadgroup float h_shared[64];
    if (tid < p.rank) {
        h_shared[tid] = hidden3[(uint64_t(j) * p.M + m) * p.rank + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= p.D) return;
    uint64_t row_off = uint64_t(d) * uint64_t(p.rank) * 2ULL;
    device const uchar* fp = (device const uchar*)(p.forget_addrs[j]) + row_off;
    device const uchar* gp = (device const uchar*)(p.gain_addrs[j]) + row_off;

    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (uint k = 0; k < p.rank; k += 8u) {
        float4 h0 = *(threadgroup const float4*)(h_shared + k);
        float4 h1 = *(threadgroup const float4*)(h_shared + k + 4u);
        uint4 fb = read_u32x4_unaligned(fp + uint64_t(k) * 2ULL);
        f_acc += dot(float4(as_type<bfloat4>(fb.xy)), h0)
               + dot(float4(as_type<bfloat4>(fb.zw)), h1);
        uint4 gb = read_u32x4_unaligned(gp + uint64_t(k) * 2ULL);
        g_acc += dot(float4(as_type<bfloat4>(gb.xy)), h0)
               + dot(float4(as_type<bfloat4>(gb.zw)), h1);
    }

    uint64_t idx = uint64_t(m) * p.D + d;
    device const float* x = (device const float*)(p.x_addrs[j]);
    device const float* msg = (device const float*)(p.msg_addrs[j]);
    device float* out = (device float*)(p.out_addrs[j]);
    out[idx] = (1.0f - tanh(f_acc)) * x[idx] + tanh(g_acc) * msg[idx];
}

// Single-dispatch fused MessageController for M = 1 (replaces 3 serial dispatches!)
// 1 TG of 256 threads (8 simdgroups):
//   1. Compute inv_rms_x, inv_rms_m
//   2. 64 threads compute hidden[64] in parallel? Even better: 4 SGs each compute 16 rows of down_weight [64, 4608]!
//   3. All 256 threads compute out[d] = (1 - tanh(h @ forget^T))*x + tanh(h @ gain^T)*msg!
kernel void controller_fused_m1_f32(
    device const float* x            [[buffer(0)]], // [2304]
    device const float* msg          [[buffer(1)]], // [2304]
    device const uchar* down_base    [[buffer(2)]], // BF16 [64, 4608]
    device const uchar* forget_base  [[buffer(3)]], // BF16 [2304, 64]
    device const uchar* gain_base    [[buffer(4)]], // BF16 [2304, 64]
    device float*       out          [[buffer(5)]], // [2304]
    constant InkControllerParams& p  [[buffer(6)]],
    constant uint64_t&  down_w_off   [[buffer(7)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_x[8], sg_m[8];
    threadgroup float h_shared[64];
    threadgroup float inv_x, inv_m;

    float sx = 0.0f, sm = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float vx = x[d], vm = msg[d];
        sx += vx * vx;
        sm += vm * vm;
    }
    float rx = simd_sum(sx), rm = simd_sum(sm);
    if (lane == 0) {
        sg_x[sgid] = rx;
        sg_m[sgid] = rm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tx = 0.0f, tm = 0.0f;
        for (uint i = 0; i < 8u; ++i) {
            tx += sg_x[i];
            tm += sg_m[i];
        }
        inv_x = rsqrt(tx / float(p.D) + p.eps);
        inv_m = rsqrt(tm / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 SGs * 8 rows = 64 rows of down_weight [64, 2*D]
    float ix = inv_x, im = inv_m;
    uint64_t down_row_bytes = uint64_t(p.D * 2u) * 2ULL;
    device const uchar* dw = down_base + down_w_off;
    for (uint r_it = 0; r_it < 8u; ++r_it) {
        uint r = sgid * 8u + r_it;
        if (r < p.rank) {
            device const uchar* wrow = dw + uint64_t(r) * down_row_bytes;
            float acc = 0.0f;
            for (uint k8 = lane; k8 < (p.D >> 3); k8 += 32u) {
                uint elem = k8 << 3;
                float4 x0 = (*(device const float4*)(x + elem)) * ix;
                float4 x1 = (*(device const float4*)(x + elem + 4u)) * ix;
                uint4 wb0 = read_u32x4_unaligned(wrow + uint64_t(elem) * 2ULL);
                acc += dot(float4(as_type<bfloat4>(wb0.xy)), x0)
                     + dot(float4(as_type<bfloat4>(wb0.zw)), x1);

                float4 m0 = (*(device const float4*)(msg + elem)) * im;
                float4 m1 = (*(device const float4*)(msg + elem + 4u)) * im;
                uint4 wb1 = read_u32x4_unaligned(wrow + uint64_t(p.D + elem) * 2ULL);
                acc += dot(float4(as_type<bfloat4>(wb1.xy)), m0)
                     + dot(float4(as_type<bfloat4>(wb1.zw)), m1);
            }
            float sum = simd_sum(acc);
            if (lane == 0) {
                h_shared[r] = sum;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* fbase = forget_base + p.forget_w_off;
    device const uchar* gbase = gain_base + p.gain_w_off;
    uint64_t fg_row_bytes = uint64_t(p.rank) * 2ULL;

    for (uint d = tid; d < p.D; d += 256u) {
        device const uchar* fp = fbase + uint64_t(d) * fg_row_bytes;
        device const uchar* gp = gbase + uint64_t(d) * fg_row_bytes;
        float f_acc = 0.0f, g_acc = 0.0f;
        for (uint k = 0; k < p.rank; k += 8u) {
            float4 h0 = *(threadgroup const float4*)(h_shared + k);
            float4 h1 = *(threadgroup const float4*)(h_shared + k + 4u);
            uint4 fb = read_u32x4_unaligned(fp + uint64_t(k) * 2ULL);
            f_acc += dot(float4(as_type<bfloat4>(fb.xy)), h0)
                   + dot(float4(as_type<bfloat4>(fb.zw)), h1);
            uint4 gb = read_u32x4_unaligned(gp + uint64_t(k) * 2ULL);
            g_acc += dot(float4(as_type<bfloat4>(gb.xy)), h0)
                   + dot(float4(as_type<bfloat4>(gb.zw)), h1);
        }
        out[d] = (1.0f - tanh(f_acc)) * x[d] + tanh(g_acc) * msg[d];
    }
}

// =============================================================================
// 4. Causal Short Convolution (sconv, k = 4, spec §4.5.2)
//    Static: w [D, 4, 1] BF16 (w[c,0]*u[t-3] + ... + w[c,3]*u[t] + u[t]) / sqrt(5)
//    Dynamic: (static_weight[lag, c] + dyn[t, h, lag]) * u[t - lag, c] + u[t], / 3.0
// =============================================================================

kernel void sconv_static_f32(
    device const float* in           [[buffer(0)]], // [M, D]
    device const uchar* w_base       [[buffer(1)]], // BF16 [D, 4, 1]
    device const float* ring_in      [[buffer(2)]], // [ring_cap, D] (read-only during conv)
    device float*       out          [[buffer(3)]], // [M, D]
    constant InkSconvParams& p       [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint m = gid.y;
    if (c >= p.D || m >= p.M) {
        return;
    }

    uint mask = p.ring_cap - 1u;
    uint64_t w_off = p.w_offset + uint64_t(c) * 8ULL; // 4 BF16s = 8 bytes
    uint2 wb = read_u32x2_unaligned(w_off + w_base);
    float4 w = float4(as_type<bfloat4>(wb)); // w.x=j0(t-3), w.y=j1(t-2), w.z=j2(t-1), w.w=j3(t)

    float u3 = in[uint64_t(m) * p.D + c];
    float u2 = (m >= 1u) ? in[uint64_t(m - 1u) * p.D + c] : ring_in[uint64_t((p.ring_pos + m - 1u) & mask) * p.D + c];
    float u1 = (m >= 2u) ? in[uint64_t(m - 2u) * p.D + c] : ring_in[uint64_t((p.ring_pos + m - 2u) & mask) * p.D + c];
    float u0 = (m >= 3u) ? in[uint64_t(m - 3u) * p.D + c] : ring_in[uint64_t((p.ring_pos + m - 3u) & mask) * p.D + c];

    float conv = w.x * u0 + w.y * u1 + w.z * u2 + w.w * u3;
    out[uint64_t(m) * p.D + c] = (conv + u3) * 0.44721359549995793f; // 1 / sqrt(5)
}

kernel void sconv_dynamic_f32(
    device const float* in           [[buffer(0)]], // [M, D] (D=1024)
    device const uchar* w_base       [[buffer(1)]], // BF16 [4, D]
    device const float* dyn          [[buffer(2)]], // [M, n_kv_heads, 4]
    device const float* ring_in      [[buffer(3)]], // [ring_cap, D]
    device float*       out          [[buffer(4)]], // [M, D]
    constant InkDynSconvParams& p    [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint m = gid.y;
    if (c >= p.D || m >= p.M) {
        return;
    }

    uint mask = p.ring_cap - 1u;
    uint h = c / p.head_dim;
    device const float* dm = dyn + (uint64_t(m) * p.n_kv_heads + h) * 4ULL;

    device const uchar* sw = w_base + p.static_w_off;
    float w0 = float(read_bf16_unaligned(sw + (0ULL * p.D + c) * 2ULL)) + dm[0]; // lag=0 (t)
    float w1 = float(read_bf16_unaligned(sw + (1ULL * p.D + c) * 2ULL)) + dm[1]; // lag=1 (t-1)
    float w2 = float(read_bf16_unaligned(sw + (2ULL * p.D + c) * 2ULL)) + dm[2]; // lag=2 (t-2)
    float w3 = float(read_bf16_unaligned(sw + (3ULL * p.D + c) * 2ULL)) + dm[3]; // lag=3 (t-3)

    float u0 = in[uint64_t(m) * p.D + c];
    float u1 = (m >= 1u) ? in[uint64_t(m - 1u) * p.D + c] : ring_in[uint64_t((p.ring_pos + m - 1u) & mask) * p.D + c];
    float u2 = (m >= 2u) ? in[uint64_t(m - 2u) * p.D + c] : ring_in[uint64_t((p.ring_pos + m - 2u) & mask) * p.D + c];
    float u3 = (m >= 3u) ? in[uint64_t(m - 3u) * p.D + c] : ring_in[uint64_t((p.ring_pos + m - 3u) & mask) * p.D + c];

    float conv = w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3;
    out[uint64_t(m) * p.D + c] = (conv + u0) * (1.0f / 3.0f); // 1 / sqrt(9) = 1/3
}

kernel void sconv_push_ring_f32(
    device const float* in           [[buffer(0)]], // [M, D]
    device float*       ring         [[buffer(1)]], // [ring_cap, D]
    constant InkSconvParams& p       [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint k = gid.y; // 0 .. min(M, ring_cap) - 1
    uint tail = min(p.M, p.ring_cap);
    if (c >= p.D || k >= tail) {
        return;
    }
    uint src_m = p.M - tail + k;
    uint dst_slot = (p.ring_pos + src_m) & (p.ring_cap - 1u);
    ring[uint64_t(dst_slot) * p.D + c] = in[uint64_t(src_m) * p.D + c];
}

// Fused static sconv + ring push + optional residual add (safe for M <= ring_cap - 4 = 12).
// p.update_state bits: bit0 = update ring, bit1 = add res_in[m, c] to out.
kernel void sconv_static_fused_f32(
    device const float* in           [[buffer(0)]], // [M, D]
    device const uchar* w_base       [[buffer(1)]], // BF16 [D, 4, 1]
    device float*       ring_io      [[buffer(2)]], // [ring_cap, D]
    device float*       out          [[buffer(3)]], // [M, D]
    device const float* res_in       [[buffer(4)]], // optional [M, D] residual when (update_state & 2)
    constant InkSconvParams& p       [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint m = gid.y;
    if (c >= p.D || m >= p.M) return;

    uint mask = p.ring_cap - 1u;
    uint2 wb = read_u32x2_unaligned(w_base + p.w_offset + uint64_t(c) * 8ULL);
    float4 w = float4(as_type<bfloat4>(wb));

    float u3 = in[uint64_t(m) * p.D + c];
    float u2 = (m >= 1u) ? in[uint64_t(m - 1u) * p.D + c] : ring_io[uint64_t((p.ring_pos + m - 1u) & mask) * p.D + c];
    float u1 = (m >= 2u) ? in[uint64_t(m - 2u) * p.D + c] : ring_io[uint64_t((p.ring_pos + m - 2u) & mask) * p.D + c];
    float u0 = (m >= 3u) ? in[uint64_t(m - 3u) * p.D + c] : ring_io[uint64_t((p.ring_pos + m - 3u) & mask) * p.D + c];

    if ((p.update_state & 1u) != 0u) {
        uint dst_slot = (p.ring_pos + m) & mask;
        ring_io[uint64_t(dst_slot) * p.D + c] = u3;
    }

    float val = (w.x * u0 + w.y * u1 + w.z * u2 + w.w * u3 + u3) * 0.44721359549995793f;
    if ((p.update_state & 2u) != 0u) {
        val += res_in[uint64_t(m) * p.D + c];
    }
    out[uint64_t(m) * p.D + c] = val;
}

// Fused dynamic sconv + ring push (safe for M <= ring_cap - 4 = 12).
kernel void sconv_dynamic_fused_f32(
    device const float* in           [[buffer(0)]], // [M, D]
    device const uchar* w_base       [[buffer(1)]], // BF16 [4, D]
    device const float* dyn          [[buffer(2)]], // [M, n_kv_heads, 4]
    device float*       ring_io      [[buffer(3)]], // [ring_cap, D]
    device float*       out          [[buffer(4)]], // [M, D]
    constant InkDynSconvParams& p    [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint m = gid.y;
    if (c >= p.D || m >= p.M) return;

    uint mask = p.ring_cap - 1u;
    uint h = c / p.head_dim;
    device const float* dm = dyn + (uint64_t(m) * p.n_kv_heads + h) * 4ULL;
    device const uchar* sw = w_base + p.static_w_off;

    float w0 = float(read_bf16_unaligned(sw + (0ULL * p.D + c) * 2ULL)) + dm[0];
    float w1 = float(read_bf16_unaligned(sw + (1ULL * p.D + c) * 2ULL)) + dm[1];
    float w2 = float(read_bf16_unaligned(sw + (2ULL * p.D + c) * 2ULL)) + dm[2];
    float w3 = float(read_bf16_unaligned(sw + (3ULL * p.D + c) * 2ULL)) + dm[3];

    float u0 = in[uint64_t(m) * p.D + c];
    float u1 = (m >= 1u) ? in[uint64_t(m - 1u) * p.D + c] : ring_io[uint64_t((p.ring_pos + m - 1u) & mask) * p.D + c];
    float u2 = (m >= 2u) ? in[uint64_t(m - 2u) * p.D + c] : ring_io[uint64_t((p.ring_pos + m - 2u) & mask) * p.D + c];
    float u3 = (m >= 3u) ? in[uint64_t(m - 3u) * p.D + c] : ring_io[uint64_t((p.ring_pos + m - 3u) & mask) * p.D + c];

    if (p.update_state != 0u) {
        uint dst_slot = (p.ring_pos + m) & mask;
        ring_io[uint64_t(dst_slot) * p.D + c] = u0;
    }

    float conv = w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3;
    out[uint64_t(m) * p.D + c] = (conv + u0) * (1.0f / 3.0f);
}

// =============================================================================
// 5. Elementwise, Residual, Copy, and Cody-Waite NeoX RoPE (for DSpark 1M)
// =============================================================================

kernel void residual_add_f32(
    device float*       a            [[buffer(0)]],
    device const float* b            [[buffer(1)]],
    constant uint&      count        [[buffer(2)]],
    uint  gid                        [[thread_position_in_grid]]
) {
    if (gid < count) {
        a[gid] += b[gid];
    }
}

kernel void add2_f32(
    device const float* a            [[buffer(0)]],
    device const float* b            [[buffer(1)]],
    device float*       out          [[buffer(2)]],
    constant uint&      count        [[buffer(3)]],
    uint  gid                        [[thread_position_in_grid]]
) {
    if (gid < count) {
        out[gid] = a[gid] + b[gid];
    }
}

kernel void sigmoid_mul_f32(
    device const float* a            [[buffer(0)]], // O
    device const float* gate         [[buffer(1)]], // gate_proj(x)
    device float*       out          [[buffer(2)]],
    constant uint&      count        [[buffer(3)]],
    uint  gid                        [[thread_position_in_grid]]
) {
    if (gid < count) {
        out[gid] = a[gid] * sigmoid_f32(gate[gid]);
    }
}

kernel void silu_mul_f32(
    device const float* gate         [[buffer(0)]],
    device const float* up           [[buffer(1)]],
    device float*       out          [[buffer(2)]],
    constant uint&      count        [[buffer(3)]],
    uint  gid                        [[thread_position_in_grid]]
) {
    if (gid < count) {
        out[gid] = silu_f32(gate[gid]) * up[gid];
    }
}

kernel void copy_f32(
    device const float* src          [[buffer(0)]],
    device float*       dst          [[buffer(1)]],
    constant uint&      count        [[buffer(2)]],
    uint  gid                        [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = src[gid];
    }
}

kernel void rope_neox_f32(
    device float*       vec          [[buffer(0)]], // [M, n_heads, head_dim]
    constant InkRopeParams& p        [[buffer(1)]],
    uint3 gid                        [[thread_position_in_grid]]
) {
    // gid.x = pair idx (0 .. head_dim/2 - 1), gid.y = head, gid.z = m
    uint half_d = p.head_dim >> 1;
    uint d = gid.x;
    uint h = gid.y;
    uint m = gid.z;
    if (d >= half_d || h >= p.n_heads || m >= p.M) {
        return;
    }

    uint pos = p.pos_offset + m;
    float c, s;
    rope_sincos_q48(pos, d, p.head_dim, p.theta, c, s);

    uint64_t base = (uint64_t(m) * p.n_heads + h) * p.head_dim;
    float x0 = vec[base + d];
    float x1 = vec[base + half_d + d];
    vec[base + d]          = x0 * c - x1 * s;
    vec[base + half_d + d] = x1 * c + x0 * s;
}
