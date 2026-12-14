#include "common.metal"

// =============================================================================
// 1. MLX 8-bit Affine Embedding Lookup (group_size = 64)
//    weight: [vocab, D/4] U32, scales: [vocab, D/64] BF16, biases: [vocab, D/64] BF16
// =============================================================================

kernel void embedding_mlx8_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const int*   token_ids    [[buffer(3)]],
    device float*       out          [[buffer(4)]],
    constant InkGemvParams& p        [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    // gid.x = d_elem (0 .. K-1), gid.y = token idx m (0 .. N-1 where N=M)
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.K || m >= p.N) {
        return;
    }
    int tok = token_ids[m];
    if (tok < 0) {
        out[m * p.K + d] = 0.0f;
        return;
    }

    uint64_t row = uint64_t(tok);
    uint64_t w_row_off = p.w_offset + row * uint64_t(p.K);
    uint64_t sb_stride = uint64_t(p.K >> 6) * 2ULL;
    uint64_t s_row_off = p.s_offset + row * sb_stride;
    uint64_t b_row_off = p.b_offset + row * sb_stride;

    uint g = d >> 6;
    uchar q_byte = w_base[w_row_off + d];
    float sc = float(read_bf16_unaligned(s_base + s_row_off + g * 2ULL));
    float bi = float(read_bf16_unaligned(b_base + b_row_off + g * 2ULL));
    out[m * p.K + d] = float(q_byte) * sc + bi;
}

// =============================================================================
// 2. MLX 8-bit Affine GEMV (M = 1, group_size = 64)
//    4 rows per simdgroup, 4 simdgroups per threadgroup (128 threads = 16 rows/TG)
//    Algebraic factoring: sum((q*s + b)*x) = s*sum(q*x) + b*sum(x)
// =============================================================================

kernel void gemv_mlx8_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    device float*       y            [[buffer(4)]],
    constant InkGemvParams& p        [[buffer(5)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint ROWS_PER_SG = 4;
    constexpr uint SGS_PER_TG = 4;
    uint row0 = (tgid * SGS_PER_TG + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.N) {
        return;
    }

    uint n_valid = min(ROWS_PER_SG, p.N - row0);
    uint k16_count = p.K >> 4; // K must be multiple of 64 (hence multiple of 16)
    uint64_t sb_row_bytes = uint64_t(p.K >> 6) * 2ULL;

    device const uchar* wp[ROWS_PER_SG];
    device const uchar* sp[ROWS_PER_SG];
    device const uchar* bp[ROWS_PER_SG];
    float acc[ROWS_PER_SG];

    for (uint i = 0; i < ROWS_PER_SG; ++i) {
        uint r = min(row0 + i, p.N - 1);
        wp[i] = w_base + p.w_offset + uint64_t(r) * uint64_t(p.K);
        sp[i] = s_base + p.s_offset + uint64_t(r) * sb_row_bytes;
        bp[i] = b_base + p.b_offset + uint64_t(r) * sb_row_bytes;
        acc[i] = 0.0f;
    }

    for (uint k16 = lane; k16 < k16_count; k16 += 32) {
        uint elem = k16 << 4;
        uint g = k16 >> 2; // elem / 64

        device const float4* xp = (device const float4*)(x + elem);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        float4 x2 = xp[2];
        float4 x3 = xp[3];
        float4 xsum4 = x0 + x1 + x2 + x3;
        float sum_x = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

        for (uint i = 0; i < n_valid; ++i) {
            uint4 wq = read_u32x4_unaligned(wp[i] + elem);
            float dot_q = dot(unpack_mlx8_u32(wq.x), x0)
                        + dot(unpack_mlx8_u32(wq.y), x1)
                        + dot(unpack_mlx8_u32(wq.z), x2)
                        + dot(unpack_mlx8_u32(wq.w), x3);
            float sc = float(read_bf16_unaligned(sp[i] + g * 2ULL));
            float bi = float(read_bf16_unaligned(bp[i] + g * 2ULL));
            acc[i] += sc * dot_q + bi * sum_x;
        }
    }

    for (uint i = 0; i < n_valid; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0) {
            uint r = row0 + i;
            y[r] = p.add_residual ? (y[r] + s) : s;
        }
    }
}

static inline void gemv_mlx8_8rows_core(
    device const uchar* w_ptr,
    device const uchar* s_ptr,
    device const uchar* b_ptr,
    device const float* x,
    device float*       y,
    uint                N,
    uint                K,
    uint                add_residual,
    uint                sgid_in_tg,
    uint                lane,
    uint                tgid
) {
    uint sub_id = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = (tgid * 4u + sgid_in_tg) * 2u + sub_id;
    if (row >= N) {
        return;
    }

    uint k16_count = K >> 4;
    uint64_t sb_row_bytes = uint64_t(K >> 6) * 2ULL;

    device const uchar* wp = w_ptr + uint64_t(row) * uint64_t(K);
    device const uchar* sp = s_ptr + uint64_t(row) * sb_row_bytes;
    device const uchar* bp = b_ptr + uint64_t(row) * sb_row_bytes;

    float acc = 0.0f;
    for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
        uint elem = k16 << 4;
        uint g = k16 >> 2;
        device const float4* xp = (device const float4*)(x + elem);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 xsum4 = x0 + x1 + x2 + x3;
        float sum_x = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

        uint4 wq = read_u32x4_unaligned(wp + elem);
        float dot_q = dot(unpack_mlx8_u32(wq.x), x0)
                    + dot(unpack_mlx8_u32(wq.y), x1)
                    + dot(unpack_mlx8_u32(wq.z), x2)
                    + dot(unpack_mlx8_u32(wq.w), x3);
        float sc = float(read_bf16_unaligned(sp + g * 2ULL));
        float bi = float(read_bf16_unaligned(bp + g * 2ULL));
        acc += sc * dot_q + bi * sum_x;
    }

    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sub_lane == 0u) {
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

// Small-N 8-rows/TG MLX-8 GEMV (16 lanes/row, 1 row/sub-warp -> 9 exact iters for K=2304, 0 spill)
kernel void gemv_mlx8_8rows_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    device float*       y            [[buffer(4)]],
    constant InkGemvParams& p        [[buffer(5)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    gemv_mlx8_8rows_core(
        w_base + p.w_offset, s_base + p.s_offset, b_base + p.b_offset,
        x, y, p.N, p.K, p.add_residual, sgid_in_tg, lane, tgid);
}

// Batched 6-projection Attention MLX-8 GEMV (Q, R, Gate, Sink, K, V in 1 launch)
kernel void gemv_mlx8_attn6_f32(
    constant InkAttnProjBatchParams& bp [[buffer(0)]],
    uint  sgid_in_tg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  tgid                          [[threadgroup_position_in_grid]]
) {
    uint item_idx = 0u;
    for (uint i = 0u; i < bp.count; ++i) {
        if (tgid < bp.items[i].tg_end) {
            item_idx = i;
            break;
        }
    }
    if (item_idx >= bp.count || tgid >= bp.items[item_idx].tg_end) {
        return;
    }
    constant InkMlx8ProjItem& it = bp.items[item_idx];
    gemv_mlx8_8rows_core(
        (device const uchar*)(it.w_addr),
        (device const uchar*)(it.s_addr),
        (device const uchar*)(it.b_addr),
        (device const float*)(it.x_addr),
        (device float*)(it.y_addr),
        it.N, bp.K, 0u, sgid_in_tg, lane, tgid - it.tg_start);
}

// Fused M=1 o_proj GEMV + static attn_sconv + ring push + optional residual add
kernel void gemv_mlx8_o_sconv_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    device const uchar* sw_base      [[buffer(4)]],
    device float*       ring_io      [[buffer(5)]],
    device float*       out          [[buffer(6)]],
    device const float* res_in       [[buffer(7)]],
    constant InkGemvParams& gp       [[buffer(8)]],
    constant InkSconvParams& sp      [[buffer(9)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    uint sub_id = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = (tgid * 4u + sgid_in_tg) * 2u + sub_id;
    if (row >= gp.N) {
        return;
    }

    uint k16_count = gp.K >> 4;
    uint64_t sb_row_bytes = uint64_t(gp.K >> 6) * 2ULL;

    device const uchar* wp = w_base + gp.w_offset + uint64_t(row) * uint64_t(gp.K);
    device const uchar* sp_ptr = s_base + gp.s_offset + uint64_t(row) * sb_row_bytes;
    device const uchar* bp = b_base + gp.b_offset + uint64_t(row) * sb_row_bytes;

    float acc = 0.0f;
    for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
        uint elem = k16 << 4;
        uint g = k16 >> 2;
        device const float4* xp = (device const float4*)(x + elem);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 xsum4 = x0 + x1 + x2 + x3;
        float sum_x = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

        uint4 wq = read_u32x4_unaligned(wp + elem);
        float dot_q = dot(unpack_mlx8_u32(wq.x), x0)
                    + dot(unpack_mlx8_u32(wq.y), x1)
                    + dot(unpack_mlx8_u32(wq.z), x2)
                    + dot(unpack_mlx8_u32(wq.w), x3);
        float sc = float(read_bf16_unaligned(sp_ptr + g * 2ULL));
        float bi = float(read_bf16_unaligned(bp + g * 2ULL));
        acc += sc * dot_q + bi * sum_x;
    }

    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sub_lane == 0u) {
        uint mask = sp.ring_cap - 1u;
        uint2 wb = read_u32x2_unaligned(sw_base + sp.w_offset + uint64_t(row) * 8ULL);
        float4 w = float4(as_type<bfloat4>(wb));
        float u2 = ring_io[uint64_t((sp.ring_pos - 1u) & mask) * sp.D + row];
        float u1 = ring_io[uint64_t((sp.ring_pos - 2u) & mask) * sp.D + row];
        float u0 = ring_io[uint64_t((sp.ring_pos - 3u) & mask) * sp.D + row];
        if ((sp.update_state & 1u) != 0u) {
            ring_io[uint64_t(sp.ring_pos & mask) * sp.D + row] = acc;
        }
        float val = (w.x * u0 + w.y * u1 + w.z * u2 + w.w * acc + acc) * 0.44721359549995793f;
        if ((sp.update_state & 2u) != 0u) {
            val += res_in[row];
        }
        out[row] = val;
    }
}

// Small-N MLX-8 GEMV (1 threadgroup of 4 simdgroups = 128 threads per row; saturates cores for N <= 64 e.g. sink_proj)
kernel void gemv_mlx8_smalln_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    device float*       y            [[buffer(4)]],
    constant InkGemvParams& p        [[buffer(5)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  row                        [[threadgroup_position_in_grid]]
) {
    if (row >= p.N) {
        return;
    }
    threadgroup float sg_sums[4];

    uint k16_count = p.K >> 4;
    uint64_t sb_row_bytes = uint64_t(p.K >> 6) * 2ULL;
    device const uchar* wp = w_base + p.w_offset + uint64_t(row) * uint64_t(p.K);
    device const uchar* sp = s_base + p.s_offset + uint64_t(row) * sb_row_bytes;
    device const uchar* bp = b_base + p.b_offset + uint64_t(row) * sb_row_bytes;

    float acc = 0.0f;
    for (uint k16 = tid; k16 < k16_count; k16 += 128) {
        uint elem = k16 << 4;
        uint g = k16 >> 2;
        device const float4* xp = (device const float4*)(x + elem);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        float4 x2 = xp[2];
        float4 x3 = xp[3];
        float4 xsum4 = x0 + x1 + x2 + x3;
        float sum_x = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

        uint4 wq = read_u32x4_unaligned(wp + elem);
        float dot_q = dot(unpack_mlx8_u32(wq.x), x0)
                    + dot(unpack_mlx8_u32(wq.y), x1)
                    + dot(unpack_mlx8_u32(wq.z), x2)
                    + dot(unpack_mlx8_u32(wq.w), x3);
        float sc = float(read_bf16_unaligned(sp + g * 2ULL));
        float bi = float(read_bf16_unaligned(bp + g * 2ULL));
        acc += sc * dot_q + bi * sum_x;
    }

    float s = simd_sum(acc);
    if (lane == 0) {
        sg_sums[sgid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
        y[row] = p.add_residual ? (y[row] + total) : total;
    }
}

// =============================================================================
// 3. MLX 8-bit Small-Batch Register-Blocked GEMM (M = 2..8 for DSpark Verify)
//    Loads weight once per 2 rows and reuses across all M tokens in registers!
// =============================================================================

template <uint FIXED_M>
static inline void gemm_skinny_mlx8_impl(
    device const uchar* w_base,
    device const uchar* s_base,
    device const uchar* b_base,
    device const float* x,
    device float*       y,
    constant InkGemmParams& p,
    uint  sgid_in_tg,
    uint  lane,
    uint  tgid
) {
    constexpr uint ROWS_PER_SG = 2;
    constexpr uint SGS_PER_TG = 4;
    uint row0 = (tgid * SGS_PER_TG + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.N) {
        return;
    }

    uint k16_count = p.K >> 4;
    uint k16_main = k16_count & ~63u;
    uint64_t sb_row_bytes = uint64_t(p.K >> 6) * 2ULL;

    bool valid1 = (row0 + 1u < p.N);
    uint row1 = valid1 ? (row0 + 1u) : row0;

    device const uchar* w_ptr0 = w_base + p.w_offset;
    device const uchar* s_ptr0 = s_base + p.s_offset;
    device const uchar* b_ptr0 = b_base + p.b_offset;

    device const uchar* wp0 = w_ptr0 + uint64_t(row0) * uint64_t(p.K);
    device const uchar* sp0 = s_ptr0 + uint64_t(row0) * sb_row_bytes;
    device const uchar* bp0 = b_ptr0 + uint64_t(row0) * sb_row_bytes;

    device const uchar* wp1 = w_ptr0 + uint64_t(row1) * uint64_t(p.K);
    device const uchar* sp1 = s_ptr0 + uint64_t(row1) * sb_row_bytes;
    device const uchar* bp1 = b_ptr0 + uint64_t(row1) * sb_row_bytes;

    const bool aligned16 =
        ((((ulong)w_ptr0 | uint64_t(p.K)) & 15ULL) == 0ULL) &&
        ((((ulong)s_ptr0 | (ulong)b_ptr0 | sb_row_bytes) & 1ULL) == 0ULL) &&
        ((((ulong)x) & 15ULL) == 0ULL);

    float acc0[FIXED_M];
    float acc1[FIXED_M];
    #pragma unroll
    for (uint m = 0; m < FIXED_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if (aligned16) {
        device const uint4* w4_0 = (device const uint4*)wp0;
        device const uint4* w4_1 = (device const uint4*)wp1;
        device const bfloat* bf_s0 = (device const bfloat*)sp0;
        device const bfloat* bf_b0 = (device const bfloat*)bp0;
        device const bfloat* bf_s1 = (device const bfloat*)sp1;
        device const bfloat* bf_b1 = (device const bfloat*)bp1;

        for (uint k16 = lane * 2u; k16 < k16_main; k16 += 64u) {
            uint g = k16 >> 2;
            uint4 wq0a = w4_0[k16];
            uint4 wq0b = w4_0[k16 + 1u];
            float sc0 = float(bf_s0[g]);
            float bi0 = float(bf_b0[g]);

            uint4 wq1a = w4_1[k16];
            uint4 wq1b = w4_1[k16 + 1u];
            float sc1 = float(bf_s1[g]);
            float bi1 = float(bf_b1[g]);

            uint f4_off = k16 << 2;
            #pragma unroll
            for (uint m = 0; m < FIXED_M; ++m) {
                device const float4* xm = (device const float4*)(x + uint64_t(m) * p.K) + f4_off;
                float4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
                float4 x4 = xm[4], x5 = xm[5], x6 = xm[6], x7 = xm[7];
                float4 xs4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                float sum_x = (xs4.x + xs4.y) + (xs4.z + xs4.w);

                float dq0 = dot(unpack_mlx8_u32(wq0a.x), x0) + dot(unpack_mlx8_u32(wq0a.y), x1)
                          + dot(unpack_mlx8_u32(wq0a.z), x2) + dot(unpack_mlx8_u32(wq0a.w), x3)
                          + dot(unpack_mlx8_u32(wq0b.x), x4) + dot(unpack_mlx8_u32(wq0b.y), x5)
                          + dot(unpack_mlx8_u32(wq0b.z), x6) + dot(unpack_mlx8_u32(wq0b.w), x7);
                float dq1 = dot(unpack_mlx8_u32(wq1a.x), x0) + dot(unpack_mlx8_u32(wq1a.y), x1)
                          + dot(unpack_mlx8_u32(wq1a.z), x2) + dot(unpack_mlx8_u32(wq1a.w), x3)
                          + dot(unpack_mlx8_u32(wq1b.x), x4) + dot(unpack_mlx8_u32(wq1b.y), x5)
                          + dot(unpack_mlx8_u32(wq1b.z), x6) + dot(unpack_mlx8_u32(wq1b.w), x7);

                acc0[m] += sc0 * dq0 + bi0 * sum_x;
                acc1[m] += sc1 * dq1 + bi1 * sum_x;
            }
        }

        for (uint k16 = k16_main + lane; k16 < k16_count; k16 += 32u) {
            uint g = k16 >> 2;
            uint4 wq0 = w4_0[k16];
            float sc0 = float(bf_s0[g]);
            float bi0 = float(bf_b0[g]);

            uint4 wq1 = w4_1[k16];
            float sc1 = float(bf_s1[g]);
            float bi1 = float(bf_b1[g]);

            float4 w00 = unpack_mlx8_u32(wq0.x), w01 = unpack_mlx8_u32(wq0.y);
            float4 w02 = unpack_mlx8_u32(wq0.z), w03 = unpack_mlx8_u32(wq0.w);
            float4 w10 = unpack_mlx8_u32(wq1.x), w11 = unpack_mlx8_u32(wq1.y);
            float4 w12 = unpack_mlx8_u32(wq1.z), w13 = unpack_mlx8_u32(wq1.w);

            uint f4_off = k16 << 2;
            #pragma unroll
            for (uint m = 0; m < FIXED_M; ++m) {
                device const float4* xm = (device const float4*)(x + uint64_t(m) * p.K) + f4_off;
                float4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
                float4 xs4 = (x0 + x1) + (x2 + x3);
                float sum_x = (xs4.x + xs4.y) + (xs4.z + xs4.w);
                float dq0 = dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3);
                float dq1 = dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3);
                acc0[m] += sc0 * dq0 + bi0 * sum_x;
                acc1[m] += sc1 * dq1 + bi1 * sum_x;
            }
        }
    } else {
        for (uint k16 = lane; k16 < k16_count; k16 += 32u) {
            uint elem = k16 << 4;
            uint g = k16 >> 2;
            uint4 wq0 = read_u32x4_unaligned(wp0 + elem);
            float sc0 = float(read_bf16_unaligned(sp0 + g * 2ULL));
            float bi0 = float(read_bf16_unaligned(bp0 + g * 2ULL));

            uint4 wq1 = read_u32x4_unaligned(wp1 + elem);
            float sc1 = float(read_bf16_unaligned(sp1 + g * 2ULL));
            float bi1 = float(read_bf16_unaligned(bp1 + g * 2ULL));

            float4 w00 = unpack_mlx8_u32(wq0.x), w01 = unpack_mlx8_u32(wq0.y);
            float4 w02 = unpack_mlx8_u32(wq0.z), w03 = unpack_mlx8_u32(wq0.w);
            float4 w10 = unpack_mlx8_u32(wq1.x), w11 = unpack_mlx8_u32(wq1.y);
            float4 w12 = unpack_mlx8_u32(wq1.z), w13 = unpack_mlx8_u32(wq1.w);

            #pragma unroll
            for (uint m = 0; m < FIXED_M; ++m) {
                device const float4* xm = (device const float4*)(x + uint64_t(m) * p.K + elem);
                float4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
                float4 xs4 = (x0 + x1) + (x2 + x3);
                float sum_x = (xs4.x + xs4.y) + (xs4.z + xs4.w);
                float dq0 = dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3);
                float dq1 = dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3);
                acc0[m] += sc0 * dq0 + bi0 * sum_x;
                acc1[m] += sc1 * dq1 + bi1 * sum_x;
            }
        }
    }

    #pragma unroll
    for (uint m = 0; m < FIXED_M; ++m) {
        float s = simd_sum(acc0[m]);
        if (lane == 0) {
            uint64_t idx = uint64_t(m) * p.N + row0;
            y[idx] = p.add_residual ? (y[idx] + s) : s;
        }
    }
    if (valid1) {
        #pragma unroll
        for (uint m = 0; m < FIXED_M; ++m) {
            float s = simd_sum(acc1[m]);
            if (lane == 0) {
                uint64_t idx = uint64_t(m) * p.N + row0 + 1u;
                y[idx] = p.add_residual ? (y[idx] + s) : s;
            }
        }
    }
}

kernel void gemm_skinny_mlx8_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]], // [M, K]
    device float*       y            [[buffer(4)]], // [M, N]
    constant InkGemmParams& p        [[buffer(5)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    (void)tid;
    switch (p.M) {
        case 1: gemm_skinny_mlx8_impl<1>(w_base, s_base, b_base, x, y, p, sgid_in_tg, lane, tgid); break;
        case 2: gemm_skinny_mlx8_impl<2>(w_base, s_base, b_base, x, y, p, sgid_in_tg, lane, tgid); break;
        case 3: gemm_skinny_mlx8_impl<3>(w_base, s_base, b_base, x, y, p, sgid_in_tg, lane, tgid); break;
        case 4: gemm_skinny_mlx8_impl<4>(w_base, s_base, b_base, x, y, p, sgid_in_tg, lane, tgid); break;
        case 5: gemm_skinny_mlx8_impl<5>(w_base, s_base, b_base, x, y, p, sgid_in_tg, lane, tgid); break;
        case 6: gemm_skinny_mlx8_impl<6>(w_base, s_base, b_base, x, y, p, sgid_in_tg, lane, tgid); break;
        case 7: gemm_skinny_mlx8_impl<7>(w_base, s_base, b_base, x, y, p, sgid_in_tg, lane, tgid); break;
        default: gemm_skinny_mlx8_impl<8>(w_base, s_base, b_base, x, y, p, sgid_in_tg, lane, tgid); break;
    }
}

kernel void gemm_skinny_mlx8_32r_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]], // [M, K]
    device float*       y            [[buffer(4)]], // [M, N]
    constant InkGemmParams& p        [[buffer(5)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    // 32 rows/TG (BM=8, BN=32, BK=64, 256 threads = 8 SGs) using simdgroup_matrix<float,8,8>.
    // Dequantizes each MLX-8 weight ONCE per K-tile; 8 SGs split BK=64 across two 32-col halves.
    (void)lane;
    constexpr uint BM = 8;
    constexpr uint BN = 32;
    constexpr uint BK = 64;

    uint n_base = tgid * BN;
    if (n_base >= p.N) {
        return;
    }

    threadgroup float As[BM][BK + 4]; // [8][68]  =  2,176 B
    threadgroup float Bs[BK][BN + 4]; // [64][36] =  9,216 B (total 11.4 KB TG SRAM)

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_half = sgid >> 2;         // 0 or 1 (K-split: 0..31 vs 32..63)
    uint sg_k = sg_half * 32u;
    uint sg_n = (sgid & 3u) * 8u;     // 0, 8, 16, 24

    // X load mapping: 256 threads -> 8 rows x 32 float2s (64 floats/row)
    uint xm_local = tid >> 5;         // 0..7
    uint xk_local = (tid & 31u) * 2u; // 0, 2, ..., 62
    bool xm_valid = (xm_local < p.M);

    // W load mapping: 256 threads -> 32 rows x 8 uint2s (64 bytes = 1 MLX-8 group/row)
    uint wn_local = tid >> 3;         // 0..31
    uint wk_local = (tid & 7u) * 8u;  // 0, 8, ..., 56
    uint gn = n_base + wn_local;
    bool wn_valid = (gn < p.N);

    uint64_t sb_row_bytes = uint64_t(p.K >> 6) * 2ULL;
    device const uchar* w_row = w_base + p.w_offset + uint64_t(min(gn, p.N - 1u)) * uint64_t(p.K);
    device const uchar* s_row = s_base + p.s_offset + uint64_t(min(gn, p.N - 1u)) * sb_row_bytes;
    device const uchar* b_row = b_base + p.b_offset + uint64_t(min(gn, p.N - 1u)) * sb_row_bytes;

    const bool fast_w =
        ((((ulong)(w_base + p.w_offset) | uint64_t(p.K)) & 7ULL) == 0ULL) &&
        ((p.K & 63u) == 0u) &&
        (n_base + BN <= p.N);
    const bool fast_x = ((((ulong)x) & 7ULL) == 0ULL) && ((p.K & 63u) == 0u);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // 1. Coalesced load of X tile [M, 64]
        if (fast_x && xm_valid) {
            float2 xv = *(device const float2*)(x + uint64_t(xm_local) * p.K + k0 + xk_local);
            As[xm_local][xk_local] = xv.x;
            As[xm_local][xk_local + 1u] = xv.y;
        } else {
            float v0 = (xm_valid && (k0 + xk_local) < p.K)
                ? x[uint64_t(xm_local) * p.K + k0 + xk_local] : 0.0f;
            float v1 = (xm_valid && (k0 + xk_local + 1u) < p.K)
                ? x[uint64_t(xm_local) * p.K + k0 + xk_local + 1u] : 0.0f;
            As[xm_local][xk_local] = v0;
            As[xm_local][xk_local + 1u] = v1;
        }

        // 2. Coalesced load + 1x dequantize of W tile [32, 64] into Bs[k][n]
        if (fast_w) {
            uint g = k0 >> 6;
            uint2 w2 = *(device const uint2*)(w_row + k0 + wk_local);
            float sc = float(read_bf16_unaligned(s_row + g * 2ULL));
            float bi = float(read_bf16_unaligned(b_row + g * 2ULL));
            float4 wf0 = unpack_mlx8_u32(w2.x) * sc + bi;
            float4 wf1 = unpack_mlx8_u32(w2.y) * sc + bi;
            Bs[wk_local + 0u][wn_local] = wf0.x;
            Bs[wk_local + 1u][wn_local] = wf0.y;
            Bs[wk_local + 2u][wn_local] = wf0.z;
            Bs[wk_local + 3u][wn_local] = wf0.w;
            Bs[wk_local + 4u][wn_local] = wf1.x;
            Bs[wk_local + 5u][wn_local] = wf1.y;
            Bs[wk_local + 6u][wn_local] = wf1.z;
            Bs[wk_local + 7u][wn_local] = wf1.w;
        } else {
            uint gk = k0 + wk_local;
            if (wn_valid && (gk + 7u < p.K)) {
                uint g = gk >> 6;
                uint2 w2 = read_u32x2_unaligned(w_row + gk);
                float sc = float(read_bf16_unaligned(s_row + g * 2ULL));
                float bi = float(read_bf16_unaligned(b_row + g * 2ULL));
                float4 wf0 = unpack_mlx8_u32(w2.x) * sc + bi;
                float4 wf1 = unpack_mlx8_u32(w2.y) * sc + bi;
                Bs[wk_local + 0u][wn_local] = wf0.x;
                Bs[wk_local + 1u][wn_local] = wf0.y;
                Bs[wk_local + 2u][wn_local] = wf0.z;
                Bs[wk_local + 3u][wn_local] = wf0.w;
                Bs[wk_local + 4u][wn_local] = wf1.x;
                Bs[wk_local + 5u][wn_local] = wf1.y;
                Bs[wk_local + 6u][wn_local] = wf1.z;
                Bs[wk_local + 7u][wn_local] = wf1.w;
            } else {
                for (uint i = 0; i < 8u; ++i) {
                    float wval = 0.0f;
                    if (wn_valid && (gk + i) < p.K) {
                        uint g = (gk + i) >> 6;
                        float sc = float(read_bf16_unaligned(s_row + g * 2ULL));
                        float bi = float(read_bf16_unaligned(b_row + g * 2ULL));
                        wval = float(w_row[gk + i]) * sc + bi;
                    }
                    Bs[wk_local + i][wn_local] = wval;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware 8x8x8 matrix multiply-accumulate (4 steps per SG across 32 K-cols)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_matrix<float, 8, 8> ma;
            simdgroup_matrix<float, 8, 8> mb;
            simdgroup_load(ma, &As[0][sg_k + kk], BK + 4);
            simdgroup_load(mb, &Bs[sg_k + kk][sg_n], BN + 4);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Reduce both K-halves (sg_half 0 and 1) in Bs[0..15][0..31] and write Y
    simdgroup_store(acc, &Bs[sg_half * 8u][sg_n], BN + 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lm = tid >> 5;
    uint ln = tid & 31u;
    uint gm = lm;
    uint gn_out = n_base + ln;
    if (gm < p.M && gn_out < p.N) {
        uint64_t out_idx = uint64_t(gm) * p.N + gn_out;
        float v = Bs[lm][ln] + Bs[8u + lm][ln];
        y[out_idx] = p.add_residual ? (y[out_idx] + v) : v;
    }
}

// =============================================================================
// 4. MLX 8-bit Tiled Prefill GEMM using simdgroup_matrix<float, 8, 8> (M > 8)
//    Tile: BM=32, BN=32, BK=32; 4 simdgroups (128 threads), 2x2 SG layout -> 16x16 per SG
// =============================================================================

kernel void gemm_tiled_mlx8_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]], // [M, K]
    device float*       y            [[buffer(4)]], // [M, N]
    constant InkGemmParams& p        [[buffer(5)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    // tgid.x -> N tile (32 cols of Y / rows of W)
    // tgid.y -> M tile (32 rows of X/Y)
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    threadgroup float As[BM][BK + 4]; // X tile [M, K]
    threadgroup float Bs[BK][BN + 4]; // W^T tile [K, N]

    uint m_base = tgid.y * BM;
    uint n_base = tgid.x * BN;
    if (m_base >= p.M || n_base >= p.N) {
        return;
    }

    uint sg_m = (sgid >> 1) * 16; // 0 or 16
    uint sg_n = (sgid & 1) * 16;  // 0 or 16

    simdgroup_matrix<float, 8, 8> acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint64_t sb_row_bytes = uint64_t(p.K >> 6) * 2ULL;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // 128 threads load 32x32 = 1024 floats of X (8 floats/thread)
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint lm = idx >> 5;
            uint lk = idx & 31;
            uint gm = m_base + lm;
            uint gk = k0 + lk;
            As[lm][lk] = (gm < p.M && gk < p.K) ? x[uint64_t(gm) * p.K + gk] : 0.0f;
        }

        // 128 threads load & dequantize 32x32 = 1024 weights of W into Bs[lk][ln]
        for (uint idx = tid; idx < BN * BK; idx += 128) {
            uint ln = idx >> 5;
            uint lk = idx & 31;
            uint gn = n_base + ln;
            uint gk = k0 + lk;
            float wval = 0.0f;
            if (gn < p.N && gk < p.K) {
                uint64_t row_w = p.w_offset + uint64_t(gn) * uint64_t(p.K);
                uint g = gk >> 6;
                uchar q = w_base[row_w + gk];
                float sc = float(read_bf16_unaligned(s_base + p.s_offset + uint64_t(gn) * sb_row_bytes + g * 2ULL));
                float bi = float(read_bf16_unaligned(b_base + p.b_offset + uint64_t(gn) * sb_row_bytes + g * 2ULL));
                wval = float(q) * sc + bi;
            }
            Bs[lk][ln] = wval;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<float, 8, 8> ma[2];
            simdgroup_matrix<float, 8, 8> mb[2];
            simdgroup_load(ma[0], &As[sg_m + 0][kk], BK + 4);
            simdgroup_load(ma[1], &As[sg_m + 8][kk], BK + 4);
            simdgroup_load(mb[0], &Bs[kk][sg_n + 0], BN + 4);
            simdgroup_load(mb[1], &Bs[kk][sg_n + 8], BN + 4);
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store via As scratchpad to cleanly handle boundary & add_residual
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], &As[sg_m + i * 8][sg_n + j * 8], BK + 4);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx >> 5;
        uint ln = idx & 31;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < p.M && gn < p.N) {
            uint64_t out_idx = uint64_t(gm) * p.N + gn;
            float v = As[lm][ln];
            y[out_idx] = p.add_residual ? (y[out_idx] + v) : v;
        }
    }
}

// High-throughput MLX 8-bit Prefill GEMM: BM=32, BN=64, BK=64 (aligns with group_size=64!)
// Uses mixed-precision half MMA -> FP32 accumulators (halves TG SRAM to 13 KiB, 2x+ MMA throughput).
kernel void gemm_tiled_mlx8_32x64_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]], // [M, K]
    device float*       y            [[buffer(4)]], // [M, N]
    constant InkGemmParams& p        [[buffer(5)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 64;

    threadgroup half As[BM][BK + 8]; // 32 * 72 * 2 = 4.5 KiB
    threadgroup half Bs[BK][BN + 8]; // 64 * 72 * 2 = 9.0 KiB (13.5 KiB total!)

    uint m_base = tgid.y * BM;
    uint n_base = tgid.x * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    uint sg_m = (sgid >> 1) * 16; // 0 or 16
    uint sg_n = (sgid & 1) * 32;  // 0 or 32

    simdgroup_matrix<float, 8, 8> acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint64_t sb_row_bytes = uint64_t(p.K >> 6) * 2ULL;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // 128 threads load 32x64 = 512 float4s -> half4 (4 float4s/thread)
        for (uint idx = tid; idx < BM * (BK >> 2); idx += 128) {
            uint lm = idx >> 4;
            uint v4 = idx & 15u;
            uint lk = v4 << 2;
            uint gm = m_base + lm;
            uint gk = k0 + lk;
            float4 xv = float4(0.0f);
            if (gm < p.M) {
                if (gk + 3u < p.K) {
                    xv = *(device const float4*)(x + uint64_t(gm) * p.K + gk);
                } else {
                    xv.x = (gk + 0u < p.K) ? x[uint64_t(gm) * p.K + gk + 0u] : 0.0f;
                    xv.y = (gk + 1u < p.K) ? x[uint64_t(gm) * p.K + gk + 1u] : 0.0f;
                    xv.z = (gk + 2u < p.K) ? x[uint64_t(gm) * p.K + gk + 2u] : 0.0f;
                    xv.w = (gk + 3u < p.K) ? x[uint64_t(gm) * p.K + gk + 3u] : 0.0f;
                }
            }
            *(threadgroup half4*)(&As[lm][lk]) = half4(xv);
        }

        // 128 threads load 64x64 W (2 threads/row, 32 weights/thread, 1 scale+bias load per 32 weights!)
        {
            uint ln = tid >> 1;          // 0..63
            uint half_k = tid & 1u;      // 0 or 1
            uint lk0 = half_k << 5;      // 0 or 32
            uint gn = n_base + ln;
            uint gk0 = k0 + lk0;
            if (gn < p.N && gk0 < p.K) {
                uint64_t row_w = p.w_offset + uint64_t(gn) * uint64_t(p.K);
                uint g = gk0 >> 6;
                float sc = float(read_bf16_unaligned(s_base + p.s_offset + uint64_t(gn) * sb_row_bytes + g * 2ULL));
                float bi = float(read_bf16_unaligned(b_base + p.b_offset + uint64_t(gn) * sb_row_bytes + g * 2ULL));
                if (gk0 + 32u <= p.K) {
                    for (uint p4 = 0u; p4 < 2u; ++p4) {
                        uint4 w4 = read_u32x4_unaligned(w_base + row_w + gk0 + p4 * 16u);
                        uint lk_b = lk0 + p4 * 16u;
                        uint words[4] = {w4.x, w4.y, w4.z, w4.w};
                        for (uint wi = 0u; wi < 4u; ++wi) {
                            uint wv = words[wi];
                            uint lkb = lk_b + wi * 4u;
                            Bs[lkb + 0u][ln] = half(float(wv & 0xFFu) * sc + bi);
                            Bs[lkb + 1u][ln] = half(float((wv >> 8) & 0xFFu) * sc + bi);
                            Bs[lkb + 2u][ln] = half(float((wv >> 16) & 0xFFu) * sc + bi);
                            Bs[lkb + 3u][ln] = half(float((wv >> 24) & 0xFFu) * sc + bi);
                        }
                    }
                } else {
                    for (uint dk = 0u; dk < 32u; ++dk) {
                        uint gk = gk0 + dk;
                        Bs[lk0 + dk][ln] = (gk < p.K) ? half(float(w_base[row_w + gk]) * sc + bi) : half(0.0h);
                    }
                }
            } else {
                for (uint dk = 0u; dk < 32u; ++dk) {
                    Bs[lk0 + dk][ln] = half(0.0h);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> ma[2];
            simdgroup_matrix<half, 8, 8> mb[4];
            simdgroup_load(ma[0], &As[sg_m + 0][kk], BK + 8);
            simdgroup_load(ma[1], &As[sg_m + 8][kk], BK + 8);
            simdgroup_load(mb[0], &Bs[kk][sg_n + 0], BN + 8);
            simdgroup_load(mb[1], &Bs[kk][sg_n + 8], BN + 8);
            simdgroup_load(mb[2], &Bs[kk][sg_n + 16], BN + 8);
            simdgroup_load(mb[3], &Bs[kk][sg_n + 24], BN + 8);
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store [32, 64] FP32 output reusing Bs (9.0 KiB >= 8.0 KiB)
    threadgroup float* out_s = (threadgroup float*)(&Bs[0][0]);
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], out_s + (sg_m + i * 8) * BN + (sg_n + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx >> 6; // 0..31
        uint ln = idx & 63u; // 0..63
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < p.M && gn < p.N) {
            uint64_t out_idx = uint64_t(gm) * p.N + gn;
            float v = out_s[lm * BN + ln];
            y[out_idx] = p.add_residual ? (y[out_idx] + v) : v;
        }
    }
}

// High-throughput Q8_0 Prefill GEMM: BM=32, BN=64, BK=64 (2 Q8_0 blocks per row per K-tile)
kernel void gemm_tiled_q8_0_32x64_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]], // [M, K]
    device float*       y            [[buffer(2)]], // [M, N]
    constant InkGemmParams& p        [[buffer(3)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 64;

    threadgroup half As[BM][BK + 8]; // 32 * 72 * 2 = 4.5 KiB
    threadgroup half Bs[BK][BN + 8]; // 64 * 72 * 2 = 9.0 KiB (13.5 KiB total!)

    uint m_base = tgid.y * BM;
    uint n_base = tgid.x * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1) * 32;

    simdgroup_matrix<float, 8, 8> acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint n_blocks = p.K >> 5;
    uint64_t row_bytes = uint64_t(n_blocks) * 34ULL;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid; idx < BM * (BK >> 2); idx += 128) {
            uint lm = idx >> 4;
            uint lk = (idx & 15u) << 2;
            uint gm = m_base + lm;
            uint gk = k0 + lk;
            float4 xv = (gm < p.M && gk + 3u < p.K)
                ? *(device const float4*)(x + uint64_t(gm) * p.K + gk)
                : float4(0.0f);
            *(threadgroup half4*)(&As[lm][lk]) = half4(xv);
        }

        {
            uint ln = tid >> 1;
            uint hk = tid & 1u;
            uint lk0 = hk << 5;
            uint gn = n_base + ln;
            uint b_idx = (k0 >> 5) + hk;
            if (gn < p.N && b_idx < n_blocks) {
                device const uchar* blk = w_base + p.w_offset + uint64_t(gn) * row_bytes + uint64_t(b_idx) * 34ULL;
                float d = float(read_q8_0_scale(blk));
                uint4 q04 = read_u32x4_unaligned(blk + 2);
                uint4 q14 = read_u32x4_unaligned(blk + 18);
                uint words[8] = {q04.x, q04.y, q04.z, q04.w, q14.x, q14.y, q14.z, q14.w};
                for (uint wi = 0u; wi < 8u; ++wi) {
                    half4 hv = half4(float4(as_type<char4>(words[wi])) * d);
                    uint lkb = lk0 + wi * 4u;
                    Bs[lkb + 0u][ln] = hv.x;
                    Bs[lkb + 1u][ln] = hv.y;
                    Bs[lkb + 2u][ln] = hv.z;
                    Bs[lkb + 3u][ln] = hv.w;
                }
            } else {
                for (uint dk = 0u; dk < 32u; ++dk) {
                    Bs[lk0 + dk][ln] = half(0.0h);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> ma[2];
            simdgroup_matrix<half, 8, 8> mb[4];
            simdgroup_load(ma[0], &As[sg_m + 0][kk], BK + 8);
            simdgroup_load(ma[1], &As[sg_m + 8][kk], BK + 8);
            simdgroup_load(mb[0], &Bs[kk][sg_n + 0], BN + 8);
            simdgroup_load(mb[1], &Bs[kk][sg_n + 8], BN + 8);
            simdgroup_load(mb[2], &Bs[kk][sg_n + 16], BN + 8);
            simdgroup_load(mb[3], &Bs[kk][sg_n + 24], BN + 8);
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
            simdgroup_store(acc[i][j], out_s + (sg_m + i * 8) * BN + (sg_n + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx >> 6;
        uint ln = idx & 63u;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < p.M && gn < p.N) {
            uint64_t out_idx = uint64_t(gm) * p.N + gn;
            float v = out_s[lm * BN + ln];
            y[out_idx] = p.add_residual ? (y[out_idx] + v) : v;
        }
    }
}

// BM=64, BN=64, BK=64 MLX-8 Prefill GEMM (256 threads = 8 SGs -> 4x2 SG layout, 16x32 per SG)
kernel void gemm_tiled_mlx8_64x64_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]], // [M, K]
    device float*       y            [[buffer(4)]], // [M, N]
    constant InkGemmParams& p        [[buffer(5)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 64;

    threadgroup half As[BM][BK + 8]; // 64 * 72 * 2 = 9.0 KiB
    threadgroup half Bs[BK][BN + 8]; // 64 * 72 * 2 = 9.0 KiB (18.0 KiB total!)

    uint m_base = tgid.y * BM;
    uint n_base = tgid.x * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    uint sg_m = (sgid >> 1) * 16; // 0, 16, 32, 48
    uint sg_n = (sgid & 1) * 32;  // 0 or 32

    simdgroup_matrix<float, 8, 8> acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint64_t sb_row_bytes = uint64_t(p.K >> 6) * 2ULL;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid; idx < BM * (BK >> 2); idx += 256) {
            uint lm = idx >> 4;
            uint lk = (idx & 15u) << 2;
            uint gm = m_base + lm;
            uint gk = k0 + lk;
            float4 xv = (gm < p.M && gk + 3u < p.K)
                ? *(device const float4*)(x + uint64_t(gm) * p.K + gk)
                : float4(0.0f);
            *(threadgroup half4*)(&As[lm][lk]) = half4(xv);
        }

        // 256 threads load 64x64 W (4 threads/row = 16 weights/thread -> 2x better cache-line coalescing!)
        {
            uint ln = tid >> 2;          // 0..63
            uint qk = tid & 3u;          // 0..3
            uint lk0 = qk << 4;          // 0, 16, 32, 48
            uint gn = n_base + ln;
            uint gk0 = k0 + lk0;
            if (gn < p.N && gk0 + 16u <= p.K) {
                uint64_t row_w = p.w_offset + uint64_t(gn) * uint64_t(p.K);
                uint g = gk0 >> 6;
                float sc = float(read_bf16_unaligned(s_base + p.s_offset + uint64_t(gn) * sb_row_bytes + g * 2ULL));
                float bi = float(read_bf16_unaligned(b_base + p.b_offset + uint64_t(gn) * sb_row_bytes + g * 2ULL));
                uint4 w4 = read_u32x4_unaligned(w_base + row_w + gk0);
                uint words[4] = {w4.x, w4.y, w4.z, w4.w};
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint wv = words[wi];
                    uint lkb = lk0 + wi * 4u;
                    Bs[lkb + 0u][ln] = half(float(wv & 0xFFu) * sc + bi);
                    Bs[lkb + 1u][ln] = half(float((wv >> 8) & 0xFFu) * sc + bi);
                    Bs[lkb + 2u][ln] = half(float((wv >> 16) & 0xFFu) * sc + bi);
                    Bs[lkb + 3u][ln] = half(float((wv >> 24) & 0xFFu) * sc + bi);
                }
            } else {
                for (uint dk = 0u; dk < 16u; ++dk) {
                    Bs[lk0 + dk][ln] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> ma[2], mb[4];
            simdgroup_load(ma[0], &As[sg_m + 0][kk], BK + 8);
            simdgroup_load(ma[1], &As[sg_m + 8][kk], BK + 8);
            simdgroup_load(mb[0], &Bs[kk][sg_n + 0], BN + 8);
            simdgroup_load(mb[1], &Bs[kk][sg_n + 8], BN + 8);
            simdgroup_load(mb[2], &Bs[kk][sg_n + 16], BN + 8);
            simdgroup_load(mb[3], &Bs[kk][sg_n + 24], BN + 8);
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store [64, 64] FP32 reusing As + Bs (18.0 KiB >= 16.0 KiB contiguous? Separate 2-wave over Bs!)
    threadgroup float* out_s = (threadgroup float*)(&Bs[0][0]); // 9.0 KiB >= 32 * 64 * 4 = 8.0 KiB
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((sgid >> 2) == half_m) {
            uint lm_off = sg_m - half_m * 32u;
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_store(acc[i][j], out_s + (lm_off + i * 8) * BN + (sg_n + j * 8), BN);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * BN; idx += 256) {
            uint lm = idx >> 6;
            uint ln = idx & 63u;
            uint gm = m_base + half_m * 32u + lm;
            uint gn = n_base + ln;
            if (gm < p.M && gn < p.N) {
                uint64_t out_idx = uint64_t(gm) * p.N + gn;
                float v = out_s[lm * BN + ln];
                y[out_idx] = p.add_residual ? (y[out_idx] + v) : v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Tiled BF16 GEMM (BM=32, BN=64, BK=64) for loop_ctrl M >= 16 (avoids M-times weight re-reads!)
kernel void gemm_tiled_bf16_32x64_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y            [[buffer(2)]],
    constant InkGemmParams& p        [[buffer(3)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 64;

    threadgroup half As[BM][BK + 8];
    threadgroup half Bs[BK][BN + 8];

    uint m_base = tgid.y * BM;
    uint n_base = tgid.x * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1) * 32;

    simdgroup_matrix<float, 8, 8> acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint64_t row_bytes = uint64_t(p.K) * 2ULL;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid; idx < BM * (BK >> 2); idx += 128) {
            uint lm = idx >> 4;
            uint lk = (idx & 15u) << 2;
            uint gm = m_base + lm;
            uint gk = k0 + lk;
            float4 xv = (gm < p.M && gk + 3u < p.K)
                ? *(device const float4*)(x + uint64_t(gm) * p.K + gk)
                : float4(0.0f);
            *(threadgroup half4*)(&As[lm][lk]) = half4(xv);
        }

        // 128 threads load 64x64 BF16 (2 threads/row = 32 BF16 weights/thread = 4 uint4s)
        {
            uint ln = tid >> 1;
            uint hk = tid & 1u;
            uint lk0 = hk << 5;
            uint gn = n_base + ln;
            uint gk0 = k0 + lk0;
            if (gn < p.N && gk0 + 32u <= p.K) {
                device const uchar* wp = w_base + p.w_offset + uint64_t(gn) * row_bytes + uint64_t(gk0) * 2ULL;
                for (uint p8 = 0u; p8 < 4u; ++p8) {
                    uint4 wb = read_u32x4_unaligned(wp + p8 * 16ULL);
                    half4 h0 = half4(float4(as_type<bfloat4>(wb.xy)));
                    half4 h1 = half4(float4(as_type<bfloat4>(wb.zw)));
                    uint lkb = lk0 + p8 * 8u;
                    Bs[lkb + 0u][ln] = h0.x; Bs[lkb + 1u][ln] = h0.y;
                    Bs[lkb + 2u][ln] = h0.z; Bs[lkb + 3u][ln] = h0.w;
                    Bs[lkb + 4u][ln] = h1.x; Bs[lkb + 5u][ln] = h1.y;
                    Bs[lkb + 6u][ln] = h1.z; Bs[lkb + 7u][ln] = h1.w;
                }
            } else {
                for (uint dk = 0u; dk < 32u; ++dk) {
                    uint gk = gk0 + dk;
                    Bs[lk0 + dk][ln] = (gn < p.N && gk < p.K)
                        ? half(float(read_bf16_unaligned(w_base + p.w_offset + uint64_t(gn) * row_bytes + uint64_t(gk) * 2ULL)))
                        : half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> ma[2], mb[4];
            simdgroup_load(ma[0], &As[sg_m + 0][kk], BK + 8);
            simdgroup_load(ma[1], &As[sg_m + 8][kk], BK + 8);
            simdgroup_load(mb[0], &Bs[kk][sg_n + 0], BN + 8);
            simdgroup_load(mb[1], &Bs[kk][sg_n + 8], BN + 8);
            simdgroup_load(mb[2], &Bs[kk][sg_n + 16], BN + 8);
            simdgroup_load(mb[3], &Bs[kk][sg_n + 24], BN + 8);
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
            simdgroup_store(acc[i][j], out_s + (sg_m + i * 8) * BN + (sg_n + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx >> 6;
        uint ln = idx & 63u;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < p.M && gn < p.N) {
            uint64_t out_idx = uint64_t(gm) * p.N + gn;
            float v = out_s[lm * BN + ln];
            y[out_idx] = p.add_residual ? (y[out_idx] + v) : v;
        }
    }
}

// =============================================================================
// 5. NVFP4 Dense Register-Direct GEMV (M = 1, group_size = 16, E2M1 + E4M3FN + ws2)
// =============================================================================

kernel void gemv_nvfp4_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* ws2_base     [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    device float*       y            [[buffer(4)]],
    constant InkGemvParams& p        [[buffer(5)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    // 16 rows/TG: 4 SGs/TG x 2 subgroups of 16 lanes per SG, each 16-lane subgroup
    // computing 2 rows sharing X once (~24 regs, 9 exact iters for K=2304!).
    uint sub_id = lane >> 4;     // 0..1
    uint sub_lane = lane & 15u;  // 0..15
    uint row0 = (tgid * 4u + sgid_in_tg) * 4u + sub_id * 2u;
    if (row0 >= p.N) {
        return;
    }

    float ws2 = (p.b_offset != ~0ULL) ? read_f32_unaligned(ws2_base + p.b_offset) : p.ws2_scalar;
    uint k16_count = p.K >> 4;
    uint64_t w_row_bytes = uint64_t(p.K >> 1);
    uint64_t s_row_bytes = uint64_t(p.K >> 4);

    bool valid1 = (row0 + 1u < p.N);
    uint row1 = valid1 ? (row0 + 1u) : row0;

    device const uchar* w_ptr0 = w_base + p.w_offset;
    device const uchar* s_ptr0 = s_base + p.s_offset;
    device const uchar* wp0 = w_ptr0 + uint64_t(row0) * w_row_bytes;
    device const uchar* sp0 = s_ptr0 + uint64_t(row0) * s_row_bytes;
    device const uchar* wp1 = w_ptr0 + uint64_t(row1) * w_row_bytes;
    device const uchar* sp1 = s_ptr0 + uint64_t(row1) * s_row_bytes;

    const bool aligned8 = ((((ulong)w_ptr0 | w_row_bytes) & 7ULL) == 0ULL);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (aligned8) {
        device const uint2* w2_0 = (device const uint2*)wp0;
        device const uint2* w2_1 = (device const uint2*)wp1;
        for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
            device const float4* xp = (device const float4*)(x + (k16 << 4));
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

            uint2 w2a = w2_0[k16];
            float4 w0, w1, w2, w3;
            unpack_nvfp4_u32(w2a.x, w0, w1);
            unpack_nvfp4_u32(w2a.y, w2, w3);
            acc0 += (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3)) * kE4M3FN[sp0[k16]];

            uint2 w2b = w2_1[k16];
            unpack_nvfp4_u32(w2b.x, w0, w1);
            unpack_nvfp4_u32(w2b.y, w2, w3);
            acc1 += (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3)) * kE4M3FN[sp1[k16]];
        }
    } else {
        for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
            device const float4* xp = (device const float4*)(x + (k16 << 4));
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

            uint2 w2a = read_u32x2_unaligned(wp0 + uint64_t(k16) * 8ULL);
            float4 w0, w1, w2, w3;
            unpack_nvfp4_u32(w2a.x, w0, w1);
            unpack_nvfp4_u32(w2a.y, w2, w3);
            acc0 += (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3)) * kE4M3FN[sp0[k16]];

            uint2 w2b = read_u32x2_unaligned(wp1 + uint64_t(k16) * 8ULL);
            unpack_nvfp4_u32(w2b.x, w0, w1);
            unpack_nvfp4_u32(w2b.y, w2, w3);
            acc1 += (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3)) * kE4M3FN[sp1[k16]];
        }
    }

    acc0 += simd_shuffle_xor(acc0, 8);
    acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);

    acc1 += simd_shuffle_xor(acc1, 8);
    acc1 += simd_shuffle_xor(acc1, 4);
    acc1 += simd_shuffle_xor(acc1, 2);
    acc1 += simd_shuffle_xor(acc1, 1);

    if (sub_lane == 0u) {
        float s0 = acc0 * ws2;
        y[row0] = p.add_residual ? (y[row0] + s0) : s0;
        if (valid1) {
            float s1 = acc1 * ws2;
            y[row0 + 1u] = p.add_residual ? (y[row0 + 1u] + s1) : s1;
        }
    }
}

// =============================================================================
// 5b. MXFP8 Dense Register-Direct GEMV (M = 1, group_size = 32, E4M3FN + UE8M0)
// =============================================================================

kernel void gemv_mxfp8_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const float* x            [[buffer(2)]],
    device float*       y            [[buffer(3)]],
    constant InkGemvParams& p        [[buffer(4)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint ROWS_PER_SG = 4;
    constexpr uint SGS_PER_TG = 4;
    uint row0 = (tgid * SGS_PER_TG + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.N) {
        return;
    }

    uint n_valid = min(ROWS_PER_SG, p.N - row0);
    uint k16_count = p.K >> 4;
    uint64_t w_row_bytes = uint64_t(p.K);
    uint64_t s_row_bytes = uint64_t(p.K >> 5);

    device const uchar* wp[ROWS_PER_SG];
    device const uchar* sp[ROWS_PER_SG];
    float acc[ROWS_PER_SG];

    for (uint i = 0; i < ROWS_PER_SG; ++i) {
        uint r = min(row0 + i, p.N - 1);
        wp[i] = w_base + p.w_offset + uint64_t(r) * w_row_bytes;
        sp[i] = s_base + p.s_offset + uint64_t(r) * s_row_bytes;
        acc[i] = 0.0f;
    }

    for (uint k16 = lane; k16 < k16_count; k16 += 32) {
        uint elem = k16 << 4;
        uint g = k16 >> 1; // elem / 32
        device const float4* xp = (device const float4*)(x + elem);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        float4 x2 = xp[2];
        float4 x3 = xp[3];

        for (uint i = 0; i < n_valid; ++i) {
            uint4 wq = read_u32x4_unaligned(wp[i] + elem);
            float gsum = dot(unpack_mxfp8_u32(wq.x), x0)
                       + dot(unpack_mxfp8_u32(wq.y), x1)
                       + dot(unpack_mxfp8_u32(wq.z), x2)
                       + dot(unpack_mxfp8_u32(wq.w), x3);
            float sc = ue8m0_to_f32(sp[i][g]);
            acc[i] += gsum * sc;
        }
    }

    for (uint i = 0; i < n_valid; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0) {
            uint r = row0 + i;
            y[r] = p.add_residual ? (y[r] + s) : s;
        }
    }
}

// =============================================================================
// 6. GGUF Q8_0 GEMV (M = 1) & Small-Batch / Tiled GEMM (M >= 2) for DSpark
//    Q8_0 block: 34 bytes = half d (2B) + int8_t qs[32] (32B)
// =============================================================================

kernel void gemv_q8_0_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y            [[buffer(2)]],
    constant InkGemvParams& p        [[buffer(3)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint ROWS_PER_SG = 4;
    constexpr uint SGS_PER_TG = 4;
    uint row0 = (tgid * SGS_PER_TG + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.N) {
        return;
    }

    uint n_valid = min(ROWS_PER_SG, p.N - row0);
    uint n_blocks = p.K >> 5;
    uint64_t row_bytes = uint64_t(n_blocks) * 34ULL;

    device const uchar* wp[ROWS_PER_SG];
    float acc[ROWS_PER_SG];

    for (uint i = 0; i < ROWS_PER_SG; ++i) {
        uint r = min(row0 + i, p.N - 1);
        wp[i] = w_base + p.w_offset + uint64_t(r) * row_bytes;
        acc[i] = 0.0f;
    }

    for (uint b = lane; b < n_blocks; b += 32) {
        uint elem = b << 5;
        device const float4* xp = (device const float4*)(x + elem);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        float4 x2 = xp[2];
        float4 x3 = xp[3];
        float4 x4 = xp[4];
        float4 x5 = xp[5];
        float4 x6 = xp[6];
        float4 x7 = xp[7];

        for (uint i = 0; i < n_valid; ++i) {
            device const uchar* blk = wp[i] + uint64_t(b) * 34ULL;
            float d = float(read_q8_0_scale(blk));
            device const char* qs = (device const char*)(blk + 2);
            // Load 32 int8s using 2 unaligned 16-byte loads
            uint4 q04 = read_u32x4_unaligned((device const uchar*)qs);
            uint4 q14 = read_u32x4_unaligned((device const uchar*)(qs + 16));
            char4 c0 = as_type<char4>(q04.x);
            char4 c1 = as_type<char4>(q04.y);
            char4 c2 = as_type<char4>(q04.z);
            char4 c3 = as_type<char4>(q04.w);
            char4 c4 = as_type<char4>(q14.x);
            char4 c5 = as_type<char4>(q14.y);
            char4 c6 = as_type<char4>(q14.z);
            char4 c7 = as_type<char4>(q14.w);
            float bsum = dot(float4(c0), x0) + dot(float4(c1), x1)
                       + dot(float4(c2), x2) + dot(float4(c3), x3)
                       + dot(float4(c4), x4) + dot(float4(c5), x5)
                       + dot(float4(c6), x6) + dot(float4(c7), x7);
            acc[i] += d * bsum;
        }
    }

    for (uint i = 0; i < n_valid; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0) {
            uint r = row0 + i;
            y[r] = p.add_residual ? (y[r] + s) : s;
        }
    }
}

kernel void gemm_q8_0_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]], // [M, K]
    device float*       y            [[buffer(2)]], // [M, N]
    constant InkGemmParams& p        [[buffer(3)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    // tgid.x -> row pair (2 rows per SG * 4 SGs = 8 rows/TG), tgid.y -> token m
    uint row0 = (tgid.x * 4 + sgid_in_tg) * 2;
    uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) {
        return;
    }
    uint n_valid = min(2u, p.N - row0);
    uint n_blocks = p.K >> 5;
    uint64_t row_bytes = uint64_t(n_blocks) * 34ULL;

    device const uchar* wp0 = w_base + p.w_offset + uint64_t(row0) * row_bytes;
    device const uchar* wp1 = (n_valid > 1) ? (wp0 + row_bytes) : wp0;
    device const float* xm = x + uint64_t(m) * p.K;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = lane; b < n_blocks; b += 32) {
        uint elem = b << 5;
        device const float4* xp = (device const float4*)(xm + elem);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

        {
            device const uchar* blk = wp0 + uint64_t(b) * 34ULL;
            float d = float(read_q8_0_scale(blk));
            uint4 q04 = read_u32x4_unaligned(blk + 2);
            uint4 q14 = read_u32x4_unaligned(blk + 18);
            float bsum = dot(float4(as_type<char4>(q04.x)), x0) + dot(float4(as_type<char4>(q04.y)), x1)
                       + dot(float4(as_type<char4>(q04.z)), x2) + dot(float4(as_type<char4>(q04.w)), x3)
                       + dot(float4(as_type<char4>(q14.x)), x4) + dot(float4(as_type<char4>(q14.y)), x5)
                       + dot(float4(as_type<char4>(q14.z)), x6) + dot(float4(as_type<char4>(q14.w)), x7);
            acc0 += d * bsum;
        }
        if (n_valid > 1) {
            device const uchar* blk = wp1 + uint64_t(b) * 34ULL;
            float d = float(read_q8_0_scale(blk));
            uint4 q04 = read_u32x4_unaligned(blk + 2);
            uint4 q14 = read_u32x4_unaligned(blk + 18);
            float bsum = dot(float4(as_type<char4>(q04.x)), x0) + dot(float4(as_type<char4>(q04.y)), x1)
                       + dot(float4(as_type<char4>(q04.z)), x2) + dot(float4(as_type<char4>(q04.w)), x3)
                       + dot(float4(as_type<char4>(q14.x)), x4) + dot(float4(as_type<char4>(q14.y)), x5)
                       + dot(float4(as_type<char4>(q14.z)), x6) + dot(float4(as_type<char4>(q14.w)), x7);
            acc1 += d * bsum;
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0) {
        uint64_t idx0 = uint64_t(m) * p.N + row0;
        y[idx0] = p.add_residual ? (y[idx0] + s0) : s0;
        if (n_valid > 1) {
            uint64_t idx1 = idx0 + 1;
            y[idx1] = p.add_residual ? (y[idx1] + s1) : s1;
        }
    }
}

// Skinny Q8_0 GEMM (M <= 8) using simdgroup_matrix<float,8,8>: BM=8, BN=32, BK=32 (128 threads = 4 SGs).
// Reads Q8_0 weights ONCE across all M tokens instead of M separate passes.
kernel void gemm_q8_0_skinny_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]], // [M, K]
    device float*       y            [[buffer(2)]], // [M, N]
    constant InkGemmParams& p        [[buffer(3)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 8;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint n_base = tgid * BN;
    if (n_base >= p.N) {
        return;
    }

    threadgroup float As[BM][BK + 4]; // [8][36]  = 1,152 B
    threadgroup float Bs[BK][BN + 4]; // [32][36] = 4,608 B (total 5.76 KB TG SRAM)

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg_n = sgid * 8u; // 0, 8, 16, 24

    // 128 threads load X[0..M-1, k0..k0+31] (2 floats per thread)
    uint xm_local = tid >> 4;         // 0..7
    uint xk_local = (tid & 15u) * 2u; // 0, 2, ..., 30
    bool xm_valid = (xm_local < p.M);

    // 128 threads load W[n_base..n_base+31, k0..k0+31] (1 Q8_0 block/row, 4 threads/row x 8 weights)
    uint wn_local = tid >> 2;         // 0..31
    uint wc_local = (tid & 3u) * 8u;  // 0, 8, 16, 24
    uint gn = n_base + wn_local;
    bool wn_valid = (gn < p.N);

    uint n_blocks = p.K >> 5;
    uint64_t row_bytes = uint64_t(n_blocks) * 34ULL;
    device const uchar* w_row = w_base + p.w_offset + uint64_t(min(gn, p.N - 1u)) * row_bytes;
    const bool fast_x = ((((ulong)x) & 7ULL) == 0ULL) && ((p.K & 31u) == 0u);

    for (uint b = 0; b < n_blocks; ++b) {
        uint k0 = b << 5;
        if (fast_x && xm_valid) {
            float2 xv = *(device const float2*)(x + uint64_t(xm_local) * p.K + k0 + xk_local);
            As[xm_local][xk_local] = xv.x;
            As[xm_local][xk_local + 1u] = xv.y;
        } else {
            As[xm_local][xk_local] = (xm_valid && (k0 + xk_local) < p.K)
                ? x[uint64_t(xm_local) * p.K + k0 + xk_local] : 0.0f;
            As[xm_local][xk_local + 1u] = (xm_valid && (k0 + xk_local + 1u) < p.K)
                ? x[uint64_t(xm_local) * p.K + k0 + xk_local + 1u] : 0.0f;
        }

        if (wn_valid) {
            device const uchar* blk = w_row + uint64_t(b) * 34ULL;
            float d = float(read_q8_0_scale(blk));
            uint2 q2 = read_u32x2_unaligned(blk + 2u + wc_local);
            float4 wf0 = float4(as_type<char4>(q2.x)) * d;
            float4 wf1 = float4(as_type<char4>(q2.y)) * d;
            Bs[wc_local + 0u][wn_local] = wf0.x;
            Bs[wc_local + 1u][wn_local] = wf0.y;
            Bs[wc_local + 2u][wn_local] = wf0.z;
            Bs[wc_local + 3u][wn_local] = wf0.w;
            Bs[wc_local + 4u][wn_local] = wf1.x;
            Bs[wc_local + 5u][wn_local] = wf1.y;
            Bs[wc_local + 6u][wn_local] = wf1.z;
            Bs[wc_local + 7u][wn_local] = wf1.w;
        } else {
            for (uint i = 0; i < 8u; ++i) {
                Bs[wc_local + i][wn_local] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_matrix<float, 8, 8> ma;
            simdgroup_matrix<float, 8, 8> mb;
            simdgroup_load(ma, &As[0][kk], BK + 4);
            simdgroup_load(mb, &Bs[kk][sg_n], BN + 4);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &Bs[0][sg_n], BN + 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint lm = idx >> 5;
        uint ln = idx & 31u;
        uint gm = lm;
        uint gn_out = n_base + ln;
        if (gm < p.M && gn_out < p.N) {
            uint64_t out_idx = uint64_t(gm) * p.N + gn_out;
            float v = Bs[lm][ln];
            y[out_idx] = p.add_residual ? (y[out_idx] + v) : v;
        }
    }
}

// =============================================================================
// 7. BF16 GEMV & GEMM (for small BF16 projections like router gate, loop_gate, etc.)
// =============================================================================

kernel void gemv_bf16_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y            [[buffer(2)]],
    constant InkGemvParams& p        [[buffer(3)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint ROWS_PER_SG = 4;
    constexpr uint SGS_PER_TG = 4;
    uint row0 = (tgid * SGS_PER_TG + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.N) {
        return;
    }

    uint n_valid = min(ROWS_PER_SG, p.N - row0);
    uint k8_count = p.K >> 3;
    uint64_t row_bytes = uint64_t(p.K) * 2ULL;

    device const uchar* wp[ROWS_PER_SG];
    float acc[ROWS_PER_SG];

    for (uint i = 0; i < ROWS_PER_SG; ++i) {
        uint r = min(row0 + i, p.N - 1);
        wp[i] = w_base + p.w_offset + uint64_t(r) * row_bytes;
        acc[i] = 0.0f;
    }

    for (uint k8 = lane; k8 < k8_count; k8 += 32) {
        uint elem = k8 << 3;
        device const float4* xp = (device const float4*)(x + elem);
        float4 x0 = xp[0];
        float4 x1 = xp[1];

        for (uint i = 0; i < n_valid; ++i) {
            uint4 wbits = read_u32x4_unaligned(wp[i] + uint64_t(elem) * 2ULL);
            float4 w0 = float4(as_type<bfloat4>(wbits.xy));
            float4 w1 = float4(as_type<bfloat4>(wbits.zw));
            acc[i] += dot(w0, x0) + dot(w1, x1);
        }
    }

    // Tail for K not divisible by 8 (e.g. rank=64 is divisible by 8, K=2304 is divisible by 8)
    for (uint k = (k8_count << 3) + lane; k < p.K; k += 32) {
        float xk = x[k];
        for (uint i = 0; i < n_valid; ++i) {
            float wk = float(read_bf16_unaligned(wp[i] + uint64_t(k) * 2ULL));
            acc[i] += wk * xk;
        }
    }

    for (uint i = 0; i < n_valid; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0) {
            uint r = row0 + i;
            y[r] = p.add_residual ? (y[r] + s) : s;
        }
    }
}

// High-parallelism 1 row/TG (32 threads/TG) BF16 GEMV for small-N projections (e.g. N=64, 128)
kernel void gemv_bf16_1row_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y            [[buffer(2)]],
    constant InkGemvParams& p        [[buffer(3)]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    uint row = tgid;
    if (row >= p.N) {
        return;
    }

    uint k8_count = p.K >> 3;
    uint64_t row_bytes = uint64_t(p.K) * 2ULL;
    device const uchar* wp = w_base + p.w_offset + uint64_t(row) * row_bytes;
    float acc = 0.0f;

    if ((((ulong)(w_base + p.w_offset) | row_bytes) & 15ULL) == 0ULL) {
        device const uint4* w4 = (device const uint4*)wp;
        for (uint k8 = lane; k8 < k8_count; k8 += 32u) {
            device const float4* xp = (device const float4*)(x + (k8 << 3));
            uint4 wbits = w4[k8];
            acc += dot(float4(as_type<bfloat4>(wbits.xy)), xp[0])
                 + dot(float4(as_type<bfloat4>(wbits.zw)), xp[1]);
        }
    } else {
        for (uint k8 = lane; k8 < k8_count; k8 += 32u) {
            uint elem = k8 << 3;
            device const float4* xp = (device const float4*)(x + elem);
            uint4 wbits = read_u32x4_unaligned(wp + uint64_t(elem) * 2ULL);
            acc += dot(float4(as_type<bfloat4>(wbits.xy)), xp[0])
                 + dot(float4(as_type<bfloat4>(wbits.zw)), xp[1]);
        }
    }

    for (uint k = (k8_count << 3) + lane; k < p.K; k += 32u) {
        acc += float(read_bf16_unaligned(wp + uint64_t(k) * 2ULL)) * x[k];
    }

    float s = simd_sum(acc);
    if (lane == 0u) {
        y[row] = p.add_residual ? (y[row] + s) : s;
    }
}

kernel void gemm_bf16_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]], // [M, K]
    device float*       y            [[buffer(2)]], // [M, N]
    constant InkGemmParams& p        [[buffer(3)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    uint row0 = (tgid.x * 4 + sgid_in_tg) * 2;
    uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) {
        return;
    }
    uint n_valid = min(2u, p.N - row0);
    uint k8_count = p.K >> 3;
    uint64_t row_bytes = uint64_t(p.K) * 2ULL;

    device const uchar* wp0 = w_base + p.w_offset + uint64_t(row0) * row_bytes;
    device const uchar* wp1 = (n_valid > 1) ? (wp0 + row_bytes) : wp0;
    device const float* xm = x + uint64_t(m) * p.K;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint k8 = lane; k8 < k8_count; k8 += 32) {
        uint elem = k8 << 3;
        device const float4* xp = (device const float4*)(xm + elem);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        uint4 wb0 = read_u32x4_unaligned(wp0 + uint64_t(elem) * 2ULL);
        acc0 += dot(float4(as_type<bfloat4>(wb0.xy)), x0)
              + dot(float4(as_type<bfloat4>(wb0.zw)), x1);
        if (n_valid > 1) {
            uint4 wb1 = read_u32x4_unaligned(wp1 + uint64_t(elem) * 2ULL);
            acc1 += dot(float4(as_type<bfloat4>(wb1.xy)), x0)
                  + dot(float4(as_type<bfloat4>(wb1.zw)), x1);
        }
    }
    for (uint k = (k8_count << 3) + lane; k < p.K; k += 32) {
        float xk = xm[k];
        acc0 += float(read_bf16_unaligned(wp0 + uint64_t(k) * 2ULL)) * xk;
        if (n_valid > 1) {
            acc1 += float(read_bf16_unaligned(wp1 + uint64_t(k) * 2ULL)) * xk;
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0) {
        uint64_t idx0 = uint64_t(m) * p.N + row0;
        y[idx0] = p.add_residual ? (y[idx0] + s0) : s0;
        if (n_valid > 1) {
            y[idx0 + 1] = p.add_residual ? (y[idx0 + 1] + s1) : s1;
        }
    }
}

// =============================================================================
// 8. F32 GEMV & GEMM (for small F32/BF16 linear layers or DSpark norm/head)
// =============================================================================

kernel void gemv_f32_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y            [[buffer(2)]],
    constant InkGemvParams& p        [[buffer(3)]],
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint ROWS_PER_SG = 4;
    uint row0 = (tgid * 4 + sgid_in_tg) * ROWS_PER_SG;
    if (row0 >= p.N) {
        return;
    }
    uint n_valid = min(ROWS_PER_SG, p.N - row0);
    uint k4_count = p.K >> 2;
    uint64_t row_bytes = uint64_t(p.K) * 4ULL;

    device const uchar* wp[ROWS_PER_SG];
    float acc[ROWS_PER_SG];
    for (uint i = 0; i < ROWS_PER_SG; ++i) {
        uint r = min(row0 + i, p.N - 1);
        wp[i] = w_base + p.w_offset + uint64_t(r) * row_bytes;
        acc[i] = 0.0f;
    }
    for (uint k4 = lane; k4 < k4_count; k4 += 32) {
        uint elem = k4 << 2;
        float4 xv = *(device const float4*)(x + elem);
        for (uint i = 0; i < n_valid; ++i) {
            float4 wv = as_type<float4>(read_u32x4_unaligned(wp[i] + uint64_t(elem) * 4ULL));
            acc[i] += dot(wv, xv);
        }
    }
    for (uint k = (k4_count << 2) + lane; k < p.K; k += 32) {
        float xk = x[k];
        for (uint i = 0; i < n_valid; ++i) {
            acc[i] += read_f32_unaligned(wp[i] + uint64_t(k) * 4ULL) * xk;
        }
    }
    for (uint i = 0; i < n_valid; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0) {
            uint r = row0 + i;
            y[r] = p.add_residual ? (y[r] + s) : s;
        }
    }
}

// =============================================================================
// 9. LM-Head Softcapped Argmax (vocab = 201024, unpadded = 200058, cap = 30.0)
// =============================================================================

// Bodies shared by the single-row kernels and the all-rows kernels (same file => same math mode), so
// argmax_*_rows give bit-identical tokens to the per-row kernels (max value, then lowest index).
static inline void argmax_softcap_stage1_body(
    device const float* row, device float* chunk_vals, device int* chunk_idxs, uint vocab_size, uint num_chunks,
    float softcap, uint tid, uint sgid, uint lane, uint chunk, threadgroup float* sg_val, threadgroup int* sg_idx
) {
    // 256 threads/TG, each TG reduces a strided chunk
    uint stride = num_chunks * 256u;

    float best_v = -INFINITY;
    int   best_i = 0;
    for (uint idx = chunk * 256u + tid; idx < vocab_size; idx += stride) {
        float v = row[idx];
        if (v > best_v) {
            best_v = v;
            best_i = int(idx);
        }
    }

    // Simdgroup max reduction (softcap is monotonically increasing, so argmax before/after softcap is identical!)
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    if (lane == 0) {
        sg_val[sgid] = best_v;
        sg_idx[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float fv = -INFINITY;
        int   fi = 0;
        for (uint s = 0; s < 8; ++s) {
            if (sg_val[s] > fv || (sg_val[s] == fv && sg_idx[s] < fi)) {
                fv = sg_val[s];
                fi = sg_idx[s];
            }
        }
        chunk_vals[chunk] = (softcap > 0.0f) ? softcap_f32(fv, softcap) : fv;
        chunk_idxs[chunk] = fi;
    }
}

static inline void argmax_stage2_body(
    device const float* chunk_vals, device const int* chunk_idxs, device int* out_token, uint num_chunks,
    uint tid, uint sgid, uint lane, threadgroup float* sg_val, threadgroup int* sg_idx
) {
    float best_v = -INFINITY;
    int   best_i = 0;
    for (uint i = tid; i < num_chunks; i += 256u) {
        float v = chunk_vals[i];
        int   ix = chunk_idxs[i];
        if (v > best_v || (v == best_v && ix < best_i)) {
            best_v = v;
            best_i = ix;
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    if (lane == 0) {
        sg_val[sgid] = best_v;
        sg_idx[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float fv = -INFINITY;
        int   fi = 0;
        for (uint s = 0; s < 8; ++s) {
            if (sg_val[s] > fv || (sg_val[s] == fv && sg_idx[s] < fi)) {
                fv = sg_val[s];
                fi = sg_idx[s];
            }
        }
        *out_token = fi;
    }
}

kernel void argmax_softcap_stage1(
    device const float* logits       [[buffer(0)]],
    device float*       chunk_vals   [[buffer(1)]],
    device int*         chunk_idxs   [[buffer(2)]],
    constant InkArgmaxParams& p      [[buffer(3)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    threadgroup float sg_val[8];
    threadgroup int   sg_idx[8];
    argmax_softcap_stage1_body(logits + uint64_t(p.row_idx) * p.vocab_size, chunk_vals, chunk_idxs, p.vocab_size,
                               p.num_chunks, p.softcap, tid, sgid, lane, tgid, sg_val, sg_idx);
}

kernel void argmax_stage2(
    device const float* chunk_vals   [[buffer(0)]],
    device const int*   chunk_idxs   [[buffer(1)]],
    device int*         out_token    [[buffer(2)]],
    constant InkArgmaxParams& p      [[buffer(3)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_val[8];
    threadgroup int   sg_idx[8];
    argmax_stage2_body(chunk_vals, chunk_idxs, out_token + p.row_idx, p.num_chunks, tid, sgid, lane, sg_val, sg_idx);
}

// All rows in one launch each (decode / verify argmax): grid (num_chunks, rows) x 256, then (rows) x 256.
// Row r uses chunk_vals / chunk_idxs [r * num_chunks, (r + 1) * num_chunks); p.row_idx is ignored.
kernel void argmax_softcap_stage1_rows(
    device const float* logits       [[buffer(0)]],
    device float*       chunk_vals   [[buffer(1)]],
    device int*         chunk_idxs   [[buffer(2)]],
    constant InkArgmaxParams& p      [[buffer(3)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    threadgroup float sg_val[8];
    threadgroup int   sg_idx[8];
    const uint64_t r = tgid.y;
    argmax_softcap_stage1_body(logits + r * p.vocab_size, chunk_vals + r * p.num_chunks, chunk_idxs + r * p.num_chunks,
                               p.vocab_size, p.num_chunks, p.softcap, tid, sgid, lane, tgid.x, sg_val, sg_idx);
}

kernel void argmax_stage2_rows(
    device const float* chunk_vals   [[buffer(0)]],
    device const int*   chunk_idxs   [[buffer(1)]],
    device int*         out_token    [[buffer(2)]],
    constant InkArgmaxParams& p      [[buffer(3)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    threadgroup float sg_val[8];
    threadgroup int   sg_idx[8];
    const uint64_t r = tgid;
    argmax_stage2_body(chunk_vals + r * p.num_chunks, chunk_idxs + r * p.num_chunks, out_token + r, p.num_chunks,
                       tid, sgid, lane, sg_val, sg_idx);
}
