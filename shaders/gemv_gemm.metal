#include "common.metal"

// =============================================================================
// 1. Embedding Lookup (BF16)
// =============================================================================

kernel void embedding_lookup_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const int32_t* tokens [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant EmbeddingParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d_idx = gid.x;
    const uint m = gid.y;
    if (m >= p.M || d_idx >= p.D) return;

    const int32_t tok = tokens[m];
    if (tok < 0 || (uint32_t)tok >= p.vocab_size) {
        out[(uint64_t)m * p.D + d_idx] = bfloat(0.0f);
        return;
    }

    device const uchar* row_ptr = w_base + p.w_offset + (uint64_t)tok * p.D * 2ULL;
    bfloat val;
    if ((((ulong)row_ptr) & 1ULL) == 0ULL) {
        val = ((device const bfloat*)row_ptr)[d_idx];
    } else {
        val = read_bf16_unaligned(row_ptr + (uint64_t)d_idx * 2ULL);
    }
    out[(uint64_t)m * p.D + d_idx] = val;
}

// =============================================================================
// 2. Residual Add & RMSNorm (BF16)
// =============================================================================

kernel void residual_add_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant ResidualAddParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint idx4 = tid * 4;
    if (idx4 + 3 < p.count) {
        float4 vx = float4(*(device const bfloat4*)(x + idx4));
        float4 vy = float4(*(device bfloat4*)(y + idx4));
        *(device bfloat4*)(y + idx4) = bfloat4(vx + vy);
    } else {
        for (uint i = idx4; i < p.count && i < idx4 + 4; ++i) {
            y[i] = bfloat(float(y[i]) + float(x[i]));
        }
    }
}

template <bool FUSED_ADD>
static inline void rmsnorm_bf16_impl(
    device const uchar* w_base,
    device const bfloat* x,
    device bfloat* residual,
    device bfloat* out,
    constant RmsNormParams& p,
    threadgroup float* sg_sums,
    uint m,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    if (m >= p.M) return;

    const uint D = p.D;
    const uint64_t row_off = (uint64_t)m * D;
    device const bfloat* x_row = x + row_off;
    device bfloat* res_row = FUSED_ADD ? (residual + row_off) : nullptr;
    device bfloat* out_row = out + row_off;

    float sum_sq = 0.0f;
    const uint D4 = D >> 2;

    if ((D & 3U) == 0U && (((ulong)x_row & 7ULL) == 0ULL) &&
        (!FUSED_ADD || (((ulong)res_row & 7ULL) == 0ULL))) {
        device const bfloat4* x4 = (device const bfloat4*)x_row;
        device bfloat4* r4 = FUSED_ADD ? (device bfloat4*)res_row : nullptr;
        for (uint i = tid; i < D4; i += 256) {
            float4 v = float4(x4[i]);
            if (FUSED_ADD) {
                v += float4(r4[i]);
                r4[i] = bfloat4(v);
            }
            sum_sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < D; i += 256) {
            float v = float(x_row[i]);
            if (FUSED_ADD) {
                v += float(res_row[i]);
                res_row[i] = bfloat(v);
            }
            sum_sq += v * v;
        }
    }

    float sg_val = simd_sum(sum_sq);
    if (simd_lane == 0) {
        sg_sums[simd_id] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    if (simd_id == 0) {
        float lane_val = (simd_lane < 8) ? sg_sums[simd_lane] : 0.0f;
        total_sq = simd_sum(lane_val);
        if (simd_lane == 0) {
            sg_sums[0] = rsqrt(total_sq / float(D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_sums[0];
    device const uchar* w_ptr = w_base + p.w_offset;
    const bool w_even2 = (((ulong)w_ptr & 1ULL) == 0ULL);
    const float w_bias = (p.unit_offset != 0) ? 1.0f : 0.0f;

    if ((D & 3U) == 0U && w_even2 && (((ulong)w_ptr & 7ULL) == 0ULL) &&
        (((ulong)out_row & 7ULL) == 0ULL) &&
        (((ulong)(FUSED_ADD ? res_row : x_row) & 7ULL) == 0ULL)) {
        device const bfloat4* src4 = (device const bfloat4*)(FUSED_ADD ? res_row : x_row);
        device const bfloat4* w4 = (device const bfloat4*)w_ptr;
        device bfloat4* dst4 = (device bfloat4*)out_row;
        for (uint i = tid; i < D4; i += 256) {
            float4 v = float4(src4[i]);
            float4 wv = float4(w4[i]) + w_bias;
            dst4[i] = bfloat4((v * inv_rms) * wv);
        }
    } else {
        device const bfloat* src = FUSED_ADD ? res_row : x_row;
        for (uint i = tid; i < D; i += 256) {
            float v = float(src[i]);
            float wv = w_even2
                ? float(((device const bfloat*)w_ptr)[i])
                : float(read_bf16_unaligned(w_ptr + (uint64_t)i * 2ULL));
            out_row[i] = bfloat((v * inv_rms) * (wv + w_bias));
        }
    }
}

kernel void rmsnorm_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sums[8];
    rmsnorm_bf16_impl<false>(w_base, x, nullptr, out, p, sg_sums, m, tid, simd_lane, simd_id);
}

kernel void fused_add_rmsnorm_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device bfloat* residual [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sums[8];
    rmsnorm_bf16_impl<true>(w_base, x, residual, out, p, sg_sums, m, tid, simd_lane, simd_id);
}

// =============================================================================
// 3. High-Bandwidth BF16 GEMV (M = 1 Decode, >500 GB/s LM-head on M4 Max)
//    4 simdgroups/TG (128 threads), 2 rows/simdgroup = 8 rows/TG, UNROLL2 along K
// =============================================================================

template <typename OutT, bool ALIGNED16>
static inline void gemv_bf16_kernel_impl(
    device const uchar* w_base,
    device const bfloat* x,
    device OutT* y,
    constant GemvParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id
) {
    constexpr uint ROWS_PER_SG = 2;
    constexpr uint SGS_PER_TG = 4;

    const uint row0 = (tgid * SGS_PER_TG + simd_id) * ROWS_PER_SG;
    if (row0 >= p.N) return;

    const uint K = p.K;
    const uint K8 = K >> 3;
    const uint64_t row_bytes = (uint64_t)K * 2ULL;
    device const uchar* w_ptr0 = w_base + p.w_offset;

    float acc0 = 0.0f, acc1 = 0.0f;

    if (ALIGNED16) {
        device const uint4* x4 = (device const uint4*)x;
        float acc[ROWS_PER_SG] = {0.0f, 0.0f};
        uint k8 = simd_lane * 2;
        for (; k8 + 1 < K8; k8 += 64) {
            uint4 xr0 = x4[k8];
            uint4 xr1 = x4[k8 + 1];
            float4 fx0 = float4(as_type<bfloat4>(xr0.xy));
            float4 fx1 = float4(as_type<bfloat4>(xr0.zw));
            float4 fx2 = float4(as_type<bfloat4>(xr1.xy));
            float4 fx3 = float4(as_type<bfloat4>(xr1.zw));

            for (uint r = 0; r < ROWS_PER_SG; ++r) {
                uint row = row0 + r;
                if (row < p.N) {
                    device const uint4* w4 = (device const uint4*)(w_ptr0 + (uint64_t)row * row_bytes);
                    uint4 wr0 = w4[k8];
                    uint4 wr1 = w4[k8 + 1];
                    acc[r] += dot(float4(as_type<bfloat4>(wr0.xy)), fx0)
                            + dot(float4(as_type<bfloat4>(wr0.zw)), fx1)
                            + dot(float4(as_type<bfloat4>(wr1.xy)), fx2)
                            + dot(float4(as_type<bfloat4>(wr1.zw)), fx3);
                }
            }
        }
        for (; k8 < K8; k8 += 32) {
            uint4 xr0 = x4[k8];
            float4 fx0 = float4(as_type<bfloat4>(xr0.xy));
            float4 fx1 = float4(as_type<bfloat4>(xr0.zw));
            for (uint r = 0; r < ROWS_PER_SG; ++r) {
                uint row = row0 + r;
                if (row < p.N) {
                    device const uint4* w4 = (device const uint4*)(w_ptr0 + (uint64_t)row * row_bytes);
                    uint4 wr0 = w4[k8];
                    acc[r] += dot(float4(as_type<bfloat4>(wr0.xy)), fx0)
                            + dot(float4(as_type<bfloat4>(wr0.zw)), fx1);
                }
            }
        }
        acc0 = acc[0]; acc1 = acc[1];
    } else {
        device const uchar* rp0 = w_ptr0 + (uint64_t)(row0 + 0) * row_bytes;
        device const uchar* rp1 = (row0 + 1 < p.N) ? (w_ptr0 + (uint64_t)(row0 + 1) * row_bytes) : rp0;

        const bool all_even2 = ((((ulong)w_ptr0 | row_bytes) & 1ULL) == 0ULL);
        if (all_even2 && (((ulong)x & 15ULL) == 0ULL)) {
            device const uint4* x4 = (device const uint4*)x;
            for (uint k8 = simd_lane; k8 < K8; k8 += 32) {
                uint4 xr0 = x4[k8];
                float4 fx0 = float4(as_type<bfloat4>(xr0.xy));
                float4 fx1 = float4(as_type<bfloat4>(xr0.zw));

                float4 wv0a, wv0b, wv1a, wv1b;
                load_8bf_aligned2(rp0, k8, wv0a, wv0b);
                load_8bf_aligned2(rp1, k8, wv1a, wv1b);

                acc0 += dot(wv0a, fx0) + dot(wv0b, fx1);
                acc1 += dot(wv1a, fx0) + dot(wv1b, fx1);
            }
            for (uint k = (K8 << 3) + simd_lane; k < K; k += 32) {
                float fx = float(x[k]);
                acc0 += float(((device const bfloat*)rp0)[k]) * fx;
                acc1 += float(((device const bfloat*)rp1)[k]) * fx;
            }
        } else {
            for (uint k = simd_lane; k < K; k += 32) {
                float fx = float(x[k]);
                acc0 += float(read_bf16_unaligned(rp0 + (uint64_t)k * 2ULL)) * fx;
                acc1 += float(read_bf16_unaligned(rp1 + (uint64_t)k * 2ULL)) * fx;
            }
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);

    if (simd_lane == 0) {
        if (p.add_residual != 0) {
            if (row0 + 0 < p.N) y[row0 + 0] = OutT(float(y[row0 + 0]) + s0);
            if (row0 + 1 < p.N) y[row0 + 1] = OutT(float(y[row0 + 1]) + s1);
        } else {
            if (row0 + 0 < p.N) y[row0 + 0] = OutT(s0);
            if (row0 + 1 < p.N) y[row0 + 1] = OutT(s1);
        }
    }
}

kernel void gemv_bf16_aligned(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    gemv_bf16_kernel_impl<bfloat, true>(w_base, x, y, p, tgid, simd_lane, simd_id);
}

kernel void gemv_bf16_unaligned(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    gemv_bf16_kernel_impl<bfloat, false>(w_base, x, y, p, tgid, simd_lane, simd_id);
}

kernel void gemv_bf16_to_f32_aligned(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    gemv_bf16_kernel_impl<float, true>(w_base, x, y, p, tgid, simd_lane, simd_id);
}

kernel void gemv_bf16_to_f32_unaligned(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    gemv_bf16_kernel_impl<float, false>(w_base, x, y, p, tgid, simd_lane, simd_id);
}

// =============================================================================
// 4. Skinny BF16 GEMM (1 < M <= 8, MTP/DFlash2 Verify & Tiny Batch)
//    Hardware simdgroup_matrix<bfloat,8,8> BM=8, BN=16, BK=64 (64 threads/TG)
// =============================================================================

template <typename OutT>
static inline void gemm_skinny_bf16_impl(
    device const uchar* w_base,
    device const bfloat* A, // [M, K]
    device OutT* C,         // [M, N]
    constant GemmParams& p,
    threadgroup bfloat* As, // [8 * 72]
    threadgroup bfloat* Bs, // [16 * 72]
    threadgroup float* Cs,  // [8 * 20]
    uint tgid,
    uint tid,               // 0..63
    uint simd_id            // 0..1
) {
    constexpr uint BM = 8;
    constexpr uint BN = 16;
    constexpr uint BK = 64;
    constexpr uint PAD = 8;

    const uint n0 = tgid * BN;
    if (n0 >= p.N) return;

    simdgroup_matrix<float, 8, 8> mc(0.0f);
    const uint sg_n = simd_id * 8;
    device const uchar* w_ptr0 = w_base + p.w_offset;
    const uint64_t row_bytes = (uint64_t)p.K * 2ULL;

    const uint lr0 = tid >> 3;        // 0..7
    const uint lc  = (tid & 7U) << 3; // 0, 8, ..., 56

    const bool a_aligned16 = ((((ulong)A) & 15ULL) == 0ULL) && ((p.K & 7U) == 0U);
    const bool w_even2 = ((((ulong)w_ptr0 | row_bytes) & 1ULL) == 0ULL);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // Load As[8, 64] (1 row x 8 cols per thread)
        threadgroup bfloat* adst = As + lr0 * (BK + PAD) + lc;
        if (lr0 < p.M && k0 + lc + 7 < p.K && a_aligned16) {
            *(threadgroup uint4*)adst = *(device const uint4*)(A + (uint64_t)lr0 * p.K + k0 + lc);
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk = k0 + lc + c;
                adst[c] = (lr0 < p.M && gk < p.K) ? A[(uint64_t)lr0 * p.K + gk] : bfloat(0.0f);
            }
        }

        // Load Bs[16, 64] (2 rows x 8 cols per thread)
        for (uint h = 0; h < 2; ++h) {
            uint lr = lr0 + h * 8;
            uint gn = n0 + lr;
            threadgroup bfloat* bdst = Bs + lr * (BK + PAD) + lc;
            if (gn < p.N) {
                device const uchar* wp = w_ptr0 + (uint64_t)gn * row_bytes + (uint64_t)(k0 + lc) * 2ULL;
                if (k0 + lc + 7 < p.K && (((ulong)wp & 15ULL) == 0ULL)) {
                    *(threadgroup uint4*)bdst = *(device const uint4*)wp;
                } else if (k0 + lc + 7 < p.K && (((ulong)wp & 7ULL) == 0ULL)) {
                    *(threadgroup bfloat4*)(bdst + 0) = *(device const bfloat4*)(wp + 0);
                    *(threadgroup bfloat4*)(bdst + 4) = *(device const bfloat4*)(wp + 8);
                } else if (w_even2) {
                    device const bfloat* wb = (device const bfloat*)(w_ptr0 + (uint64_t)gn * row_bytes);
                    for (uint c = 0; c < 8; ++c) {
                        uint gk = k0 + lc + c;
                        bdst[c] = (gk < p.K) ? wb[gk] : bfloat(0.0f);
                    }
                } else {
                    device const uchar* wr = w_ptr0 + (uint64_t)gn * row_bytes;
                    for (uint c = 0; c < 8; ++c) {
                        uint gk = k0 + lc + c;
                        bdst[c] = (gk < p.K) ? read_bf16_unaligned(wr + (uint64_t)gk * 2ULL) : bfloat(0.0f);
                    }
                }
            } else {
                for (uint c = 0; c < 8; ++c) bdst[c] = bfloat(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, As + ks, BK + PAD, ulong2(0, 0), false);
            simdgroup_load(mb, Bs + sg_n * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, Cs + sg_n, BN + 4, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < BM * BN; i += 64) {
        uint lm = i >> 4;
        uint ln = i & 15U;
        uint gn = n0 + ln;
        if (lm < p.M && gn < p.N) {
            float val = Cs[lm * (BN + 4) + ln];
            uint64_t out_idx = (uint64_t)lm * p.N + gn;
            if (p.add_residual != 0) {
                C[out_idx] = OutT(float(C[out_idx]) + val);
            } else {
                C[out_idx] = OutT(val);
            }
        }
    }
}

kernel void gemm_skinny_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[8 * 72];
    threadgroup bfloat Bs[16 * 72];
    threadgroup float  Cs[8 * 20];
    gemm_skinny_bf16_impl<bfloat>(w_base, A, C, p, As, Bs, Cs, tgid, tid, simd_id);
}

kernel void gemm_skinny_bf16_to_f32(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[8 * 72];
    threadgroup bfloat Bs[16 * 72];
    threadgroup float  Cs[8 * 20];
    gemm_skinny_bf16_impl<float>(w_base, A, C, p, As, Bs, Cs, tgid, tid, simd_id);
}

// =============================================================================
// 5. Tiled simdgroup_matrix<bfloat, 8, 8> GEMM (Prefill, FP32 Accumulate)
//    Tile: BM=32, BN=32, BK=32; 4 simdgroups (128 threads/TG), each 16x16
// =============================================================================

template <typename OutT>
static inline void gemm_tiled_bf16_impl(
    device const uchar* w_base,
    device const bfloat* A, // [M, K]
    device OutT* C,         // [M, N]
    constant GemmParams& p,
    threadgroup bfloat* As, // [32][40]
    threadgroup bfloat* Bs, // [32][40]
    threadgroup float*  Cs, // [32][36]
    uint2 tgid,             // x = n_tile, y = m_tile
    uint tid,               // 0..127
    uint simd_id            // 0..3
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 8;

    const uint m0 = tgid.y * BM;
    const uint n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    simdgroup_matrix<float, 8, 8> mc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            mc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint sg_m = (simd_id >> 1) * 16; // 0 or 16
    const uint sg_n = (simd_id & 1U) * 16; // 0 or 16
    const uint64_t row_bytes_w = (uint64_t)p.K * 2ULL;
    device const uchar* w_ptr0 = w_base + p.w_offset;
    const bool w_even2 = ((((ulong)w_ptr0 | row_bytes_w) & 1ULL) == 0ULL);

    // Each of 128 threads loads 8 elements of A (32*32 / 128 = 8) and 8 elements of B
    const uint load_row = tid >> 2;         // 0..31
    const uint load_col = (tid & 3U) << 3;  // 0, 8, 16, 24

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // Load A tile [32, 32]
        const uint gm = m0 + load_row;
        threadgroup bfloat* as_dst = As + load_row * (BK + PAD) + load_col;
        if (gm < p.M && k0 + load_col + 7 < p.K && (((ulong)(A + (uint64_t)gm * p.K + k0 + load_col) & 15ULL) == 0ULL)) {
            *(threadgroup uint4*)as_dst = *(device const uint4*)(A + (uint64_t)gm * p.K + k0 + load_col);
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk = k0 + load_col + c;
                as_dst[c] = (gm < p.M && gk < p.K) ? A[(uint64_t)gm * p.K + gk] : bfloat(0.0f);
            }
        }

        // Load B (W) tile [32, 32]
        const uint gn = n0 + load_row;
        threadgroup bfloat* bs_dst = Bs + load_row * (BK + PAD) + load_col;
        if (gn < p.N) {
            device const uchar* wr = w_ptr0 + (uint64_t)gn * row_bytes_w;
            if (k0 + load_col + 7 < p.K && (((ulong)(wr + (uint64_t)(k0 + load_col) * 2ULL) & 15ULL) == 0ULL)) {
                *(threadgroup uint4*)bs_dst = *(device const uint4*)(wr + (uint64_t)(k0 + load_col) * 2ULL);
            } else if (w_even2) {
                device const bfloat* wb = (device const bfloat*)wr;
                for (uint c = 0; c < 8; ++c) {
                    uint gk = k0 + load_col + c;
                    bs_dst[c] = (gk < p.K) ? wb[gk] : bfloat(0.0f);
                }
            } else {
                for (uint c = 0; c < 8; ++c) {
                    uint gk = k0 + load_col + c;
                    bs_dst[c] = (gk < p.K) ? read_bf16_unaligned(wr + (uint64_t)gk * 2ULL) : bfloat(0.0f);
                }
            }
        } else {
            for (uint c = 0; c < 8; ++c) bs_dst[c] = bfloat(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_matrix<bfloat, 8, 8> ma[2];
            simdgroup_matrix<bfloat, 8, 8> mb[2];
            simdgroup_load(ma[0], As + (sg_m + 0) * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), false);
            simdgroup_load(ma[1], As + (sg_m + 8) * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), false);
            simdgroup_load(mb[0], Bs + (sg_n + 0) * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), true);
            simdgroup_load(mb[1], Bs + (sg_n + 8) * (BK + PAD) + ks, BK + PAD, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(mc[0][0], ma[0], mb[0], mc[0][0]);
            simdgroup_multiply_accumulate(mc[0][1], ma[0], mb[1], mc[0][1]);
            simdgroup_multiply_accumulate(mc[1][0], ma[1], mb[0], mc[1][0]);
            simdgroup_multiply_accumulate(mc[1][1], ma[1], mb[1], mc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators to threadgroup staging and flush bounded rows/cols to C
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(
                mc[i][j],
                Cs + (sg_m + i * 8) * (BN + 4) + (sg_n + j * 8),
                BN + 4,
                ulong2(0, 0),
                false
            );
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx >> 5;
        uint ln = idx & 31U;
        uint gm = m0 + lm;
        uint gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            float val = Cs[lm * (BN + 4) + ln];
            uint64_t out_idx = (uint64_t)gm * p.N + gn;
            if (p.add_residual != 0) {
                C[out_idx] = OutT(float(C[out_idx]) + val);
            } else {
                C[out_idx] = OutT(val);
            }
        }
    }
}

kernel void gemm_tiled_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[32 * 40];
    threadgroup bfloat Bs[32 * 40];
    threadgroup float  Cs[32 * 36];
    gemm_tiled_bf16_impl<bfloat>(w_base, A, C, p, As, Bs, Cs, tgid, tid2.x, simd_id);
}

kernel void gemm_tiled_bf16_to_f32(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[32 * 40];
    threadgroup bfloat Bs[32 * 40];
    threadgroup float  Cs[32 * 36];
    gemm_tiled_bf16_impl<float>(w_base, A, C, p, As, Bs, Cs, tgid, tid2.x, simd_id);
}

// =============================================================================
// 6. RoPE (Partial/Full Rotary, NeoX Half-Split or Interleaved, Batched)
// =============================================================================

kernel void rope_bf16(
    device bfloat* x [[buffer(0)]], // [M, n_heads, head_dim]
    device const int32_t* pos_ids [[buffer(1)]], // optional [M] when use_pos_buf != 0
    constant RopeParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]] // (pair_idx, head_idx, m)
) {
    const uint pair_idx = gid.x;
    const uint h = gid.y;
    const uint m = gid.z;
    const uint half_rot = p.rotary_dim >> 1;
    if (pair_idx >= half_rot || h >= p.n_heads || m >= p.M) return;

    const uint32_t pos = (p.use_pos_buf != 0)
        ? uint32_t(pos_ids[m])
        : (p.pos_offset + m);

    float c, s;
    rope_sincos_q48(pos, pair_idx, p.rotary_dim, p.theta, c, s);

    const uint64_t base = ((uint64_t)m * p.n_heads + h) * p.head_dim;
    const uint idx0 = (p.interleaved != 0) ? (pair_idx * 2) : pair_idx;
    const uint idx1 = (p.interleaved != 0) ? (pair_idx * 2 + 1) : (pair_idx + half_rot);

    const float x0 = float(x[base + idx0]);
    const float x1 = float(x[base + idx1]);
    x[base + idx0] = bfloat(x0 * c - x1 * s);
    x[base + idx1] = bfloat(x0 * s + x1 * c);
}

// =============================================================================
// 7. SiLU * Up (SwiGLU elementwise) & Type Casts
// =============================================================================

kernel void silu_mul_bf16(
    device const bfloat* gate_up [[buffer(0)]], // [M, 2 * inter_dim]
    device bfloat* out [[buffer(1)]],           // [M, inter_dim]
    constant SiluMulParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.inter_dim) return;

    const uint64_t in_base = (uint64_t)m * (p.inter_dim * 2ULL);
    const float g = float(gate_up[in_base + i]);
    const float u = float(gate_up[in_base + p.inter_dim + i]);
    out[(uint64_t)m * p.inter_dim + i] = bfloat(silu_f32(g) * u);
}

kernel void silu_mul_split_bf16(
    device const bfloat* gate [[buffer(0)]], // [M, inter_dim]
    device const bfloat* up [[buffer(1)]],   // [M, inter_dim]
    device bfloat* out [[buffer(2)]],        // [M, inter_dim]
    constant SiluMulParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.inter_dim) return;

    const uint64_t idx = (uint64_t)m * p.inter_dim + i;
    out[idx] = bfloat(silu_f32(float(gate[idx])) * float(up[idx]));
}

kernel void cast_f32_to_bf16(
    device const float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant CastParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.count) dst[tid] = bfloat(src[tid]);
}

kernel void cast_bf16_to_f32(
    device const bfloat* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CastParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.count) dst[tid] = float(src[tid]);
}

// =============================================================================
// 8. Two-Stage Parallel GPU Argmax (FP32 Logits -> int32 Token ID)
// =============================================================================

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device int32_t* partial_idxs [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    device const float* row = logits + (uint64_t)p.row_idx * p.vocab_size;

    float best_val = -INFINITY;
    int32_t best_idx = 0;

    const uint stride = p.num_chunks * 256;
    for (uint i = tgid * 256 + tid; i < p.vocab_size; i += stride) {
        float v = row[i];
        if (v > best_val || (v == best_val && int32_t(i) < best_idx)) {
            best_val = v;
            best_idx = int32_t(i);
        }
    }

    // Intra-simdgroup max reduction with deterministic lowest-index tie-break
    for (uint offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_val, offset);
        int32_t oi = simd_shuffle_down(best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    threadgroup float sg_vals[8];
    threadgroup int32_t sg_idxs[8];
    if (simd_lane == 0) {
        sg_vals[simd_id] = best_val;
        sg_idxs[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float bv = (simd_lane < 8) ? sg_vals[simd_lane] : -INFINITY;
        int32_t bi = (simd_lane < 8) ? sg_idxs[simd_lane] : 0;
        for (uint offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(bv, offset);
            int32_t oi = simd_shuffle_down(bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (simd_lane == 0) {
            partial_vals[tgid] = bv;
            partial_idxs[tgid] = bi;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* partial_vals [[buffer(0)]],
    device const int32_t* partial_idxs [[buffer(1)]],
    device int32_t* out_token [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    float best_val = (tid < p.num_chunks) ? partial_vals[tid] : -INFINITY;
    int32_t best_idx = (tid < p.num_chunks) ? partial_idxs[tid] : 0;

    for (uint offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_val, offset);
        int32_t oi = simd_shuffle_down(best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    threadgroup float sg_vals[8];
    threadgroup int32_t sg_idxs[8];
    if (simd_lane == 0) {
        sg_vals[simd_id] = best_val;
        sg_idxs[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float bv = (simd_lane < 8) ? sg_vals[simd_lane] : -INFINITY;
        int32_t bi = (simd_lane < 8) ? sg_idxs[simd_lane] : 0;
        for (uint offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(bv, offset);
            int32_t oi = simd_shuffle_down(bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (simd_lane == 0) {
            out_token[p.row_idx] = bi;
        }
    }
}

// =============================================================================
// 9. Grouped RMSNorm (1+w or w, arbitrary group_size e.g. 2048 or 8192)
// =============================================================================

kernel void grouped_rmsnorm_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], // (group_idx, m)
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint g = tgid.x;
    const uint m = tgid.y;
    const uint G = (p.group_size > 0) ? p.group_size : p.D;
    const uint num_groups = p.D / G;
    if (m >= p.M || g >= num_groups) return;

    const uint tid = tid2.x;
    const uint64_t row_off = (uint64_t)m * p.D + (uint64_t)g * G;
    device const bfloat* x_grp = x + row_off;
    device bfloat* out_grp = out + row_off;

    float sum_sq = 0.0f;
    for (uint i = tid; i < G; i += 256) {
        float v = float(x_grp[i]);
        sum_sq += v * v;
    }

    threadgroup float sg_sums[8];
    float sg_val = simd_sum(sum_sq);
    if (simd_lane == 0) sg_sums[simd_id] = sg_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float lane_val = (simd_lane < 8) ? sg_sums[simd_lane] : 0.0f;
        float total_sq = simd_sum(lane_val);
        if (simd_lane == 0) {
            sg_sums[0] = rsqrt(total_sq / float(G) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_sums[0];
    const float w_bias = (p.unit_offset != 0) ? 1.0f : 0.0f;
    device const uchar* w_ptr = w_base + p.w_offset + (uint64_t)g * G * 2ULL;

    for (uint i = tid; i < G; i += 256) {
        float v = float(x_grp[i]);
        float wv = read_bf16_elem(w_ptr, i);
        out_grp[i] = bfloat((v * inv_rms) * (wv + w_bias));
    }
}

// =============================================================================
// 10. Hyper-Connections (hc_count=4, D=2048, lowrank=256)
// =============================================================================

kernel void hc_init_streams_bf16(
    device const bfloat* embed [[buffer(0)]], // [M, hidden_dim]
    device bfloat* streams [[buffer(1)]],     // [M, hc_count, hidden_dim]
    constant HcParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]     // (d4, c, m)
) {
    const uint d = gid.x * 4;
    const uint c = gid.y;
    const uint m = gid.z;
    if (m >= p.M || c >= p.hc_count || d >= p.hidden_dim) return;

    const uint64_t src_base = (uint64_t)m * p.hidden_dim;
    const uint64_t dst_base = ((uint64_t)m * p.hc_count + c) * p.hidden_dim;
    if (d + 3 < p.hidden_dim &&
        (((ulong)(embed + src_base + d) & 7ULL) == 0ULL) &&
        (((ulong)(streams + dst_base + d) & 7ULL) == 0ULL)) {
        *(device bfloat4*)(streams + dst_base + d) = *(device const bfloat4*)(embed + src_base + d);
    } else {
        for (uint i = d; i < p.hidden_dim && i < d + 4; ++i) {
            streams[dst_base + i] = embed[src_base + i];
        }
    }
}

// u[m, r] = silu(scale * dot(X_hat[m], W_down[r])), K = hc_count * hidden_dim (8192), N = lowrank (256)
// Grid: (lowrank / 2, ceil(M / 8), 1), 128 threads/TG (4 SGs: 2 SGs split K for each of 2 rows)
kernel void hc_down_silu_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x_hat [[buffer(1)]], // [M, 8192]
    device bfloat* u_out [[buffer(2)]],       // [M, 256]
    constant HcParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint MAX_M = 8;
    const uint r_local = simd_id >> 1;   // 0 or 1
    const uint k_half  = simd_id & 1U;   // 0 or 1
    const uint row = tgid.x * 2 + r_local;
    const uint m0 = tgid.y * MAX_M;
    if (row >= p.lowrank || m0 >= p.M) return;

    const uint M_blk = min(p.M - m0, MAX_M);
    const uint K = p.hc_count * p.hidden_dim;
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
                device const uint4* x4 = (device const uint4*)(x_hat + (uint64_t)(m0 + m) * K);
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
                device const uint4* x4 = (device const uint4*)(x_hat + (uint64_t)(m0 + m) * K);
                uint4 xr = x4[k8];
                acc[m] += dot(fw0, float4(as_type<bfloat4>(xr.xy)))
                        + dot(fw1, float4(as_type<bfloat4>(xr.zw)));
            }
        }
    } else {
        for (uint k = k_half * 32 + simd_lane; k < K; k += 64) {
            float fw = read_bf16_elem(rp, k);
            for (uint m = 0; m < M_blk; ++m) {
                acc[m] += fw * float(x_hat[(uint64_t)(m0 + m) * K + k]);
            }
        }
    }

    threadgroup float partial[2][2][MAX_M]; // [r_local][k_half][m]
    for (uint m = 0; m < M_blk; ++m) {
        float s = simd_sum(acc[m]);
        if (simd_lane == 0) partial[r_local][k_half][m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_half == 0 && simd_lane < M_blk) {
        uint m = simd_lane;
        float tot = (partial[r_local][0][m] + partial[r_local][1][m]) * p.scale;
        u_out[(uint64_t)(m0 + m) * p.lowrank + row] = bfloat(silu_f32(tot));
    }
    (void)tid2;
}

// beta_inj[m, c] = 2 * sigmoid(scale * dot(X_hat[m], W_inject[c]))
// Grid: (hc_count, ceil(M / 8), 1), 256 threads/TG (8 SGs split K=8192)
kernel void hc_inject_weight_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* x_hat [[buffer(1)]], // [M, 8192]
    device float* beta_inj [[buffer(2)]],     // [M, 4] FP32
    constant HcParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint MAX_M = 8;
    const uint c = tgid.x;
    const uint m0 = tgid.y * MAX_M;
    if (c >= p.hc_count || m0 >= p.M) return;

    const uint M_blk = min(p.M - m0, MAX_M);
    const uint K = p.hc_count * p.hidden_dim;
    const uint K8 = K >> 3;
    device const uchar* rp = w_base + p.w_offset + (uint64_t)c * K * 2ULL;
    const bool even2 = (((ulong)rp & 1ULL) == 0ULL) && ((K & 7U) == 0U);

    float acc[MAX_M];
    for (uint m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (even2) {
        for (uint k8 = tid2.x; k8 < K8; k8 += 256) {
            float4 fw0, fw1;
            load_8bf_aligned2(rp, k8, fw0, fw1);
            for (uint m = 0; m < M_blk; ++m) {
                device const uint4* x4 = (device const uint4*)(x_hat + (uint64_t)(m0 + m) * K);
                uint4 xr = x4[k8];
                acc[m] += dot(fw0, float4(as_type<bfloat4>(xr.xy)))
                        + dot(fw1, float4(as_type<bfloat4>(xr.zw)));
            }
        }
    } else {
        for (uint k = tid2.x; k < K; k += 256) {
            float fw = read_bf16_elem(rp, k);
            for (uint m = 0; m < M_blk; ++m) {
                acc[m] += fw * float(x_hat[(uint64_t)(m0 + m) * K + k]);
            }
        }
    }

    threadgroup float sg_sum[8][MAX_M];
    for (uint m = 0; m < M_blk; ++m) {
        float s = simd_sum(acc[m]);
        if (simd_lane == 0) sg_sum[simd_id][m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && simd_lane < M_blk) {
        uint m = simd_lane;
        float tot = 0.0f;
        for (uint sg = 0; sg < 8; ++sg) tot += sg_sum[sg][m];
        beta_inj[(uint64_t)(m0 + m) * p.hc_count + c] = 2.0f * sigmoid_f32(tot * p.scale);
    }
}

// Fused W_up (8192 x 256) + sigmoid + stream-weighted combine:
// h_in[m, d] = scale * sum_{c=0..3} sigmoid(dot(u[m], W_up[c*D + d])) * X_hat[m, c, d]
// Grid: (ceil(hidden_dim / 8), ceil(M / 8), 1), 256 threads/TG (8 SGs, 1 dim d per SG)
kernel void hc_up_combine_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],     // [M, 256]
    device const bfloat* x_hat [[buffer(2)]], // [M, 4, 2048]
    device bfloat* h_in [[buffer(3)]],        // [M, 2048]
    constant HcParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint MAX_M = 8;
    const uint d = tgid.x * 8 + simd_id;
    const uint m0 = tgid.y * MAX_M;
    if (d >= p.hidden_dim || m0 >= p.M) return;

    const uint M_blk = min(p.M - m0, MAX_M);
    const uint K = p.lowrank; // 256
    const uint K8 = K >> 3;   // 32 (exactly 1 uint4 per lane!)
    device const uchar* w_ptr0 = w_base + p.w_offset;
    const bool even2 = (((ulong)w_ptr0 & 1ULL) == 0ULL) && ((K & 7U) == 0U);

    float out_acc[MAX_M];
    for (uint m = 0; m < MAX_M; ++m) out_acc[m] = 0.0f;

    // Cache u[m0..m0+M_blk-1, k8] in registers if K8 == 32 (256 dims -> 1 uint4 per lane!)
    float4 fu0[MAX_M], fu1[MAX_M];
    if (K8 == 32) {
        for (uint m = 0; m < M_blk; ++m) {
            uint4 ur = ((device const uint4*)(u + (uint64_t)(m0 + m) * K))[simd_lane];
            fu0[m] = float4(as_type<bfloat4>(ur.xy));
            fu1[m] = float4(as_type<bfloat4>(ur.zw));
        }
    }

    for (uint c = 0; c < p.hc_count; ++c) {
        const uint row = c * p.hidden_dim + d;
        device const uchar* rp = w_ptr0 + (uint64_t)row * K * 2ULL;

        float dot_acc[MAX_M];
        for (uint m = 0; m < MAX_M; ++m) dot_acc[m] = 0.0f;

        if (K8 == 32 && even2) {
            float4 fw0, fw1;
            load_8bf_aligned2(rp, simd_lane, fw0, fw1);
            for (uint m = 0; m < M_blk; ++m) {
                dot_acc[m] = dot(fw0, fu0[m]) + dot(fw1, fu1[m]);
            }
        } else {
            for (uint k = simd_lane; k < K; k += 32) {
                float fw = read_bf16_elem(rp, k);
                for (uint m = 0; m < M_blk; ++m) {
                    dot_acc[m] += fw * float(u[(uint64_t)(m0 + m) * K + k]);
                }
            }
        }

        for (uint m = 0; m < M_blk; ++m) {
            float alpha = sigmoid_f32(simd_sum(dot_acc[m]));
            if (simd_lane == 0) {
                float xh = float(x_hat[((uint64_t)(m0 + m) * p.hc_count + c) * p.hidden_dim + d]);
                out_acc[m] += alpha * xh;
            }
        }
    }

    if (simd_lane == 0) {
        for (uint m = 0; m < M_blk; ++m) {
            h_in[(uint64_t)(m0 + m) * p.hidden_dim + d] = bfloat(out_acc[m] * p.scale);
        }
    }
    (void)tid2;
}

kernel void hc_post_inject_bf16(
    device bfloat* streams [[buffer(0)]],       // [M, 4, 2048]
    device const bfloat* y [[buffer(1)]],       // [M, 2048]
    device const float* beta_inj [[buffer(2)]], // [M, 4]
    constant HcParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]       // (d4, c, m)
) {
    const uint d = gid.x * 4;
    const uint c = gid.y;
    const uint m = gid.z;
    if (m >= p.M || c >= p.hc_count || d >= p.hidden_dim) return;

    const float beta = beta_inj[(uint64_t)m * p.hc_count + c];
    const uint64_t s_base = ((uint64_t)m * p.hc_count + c) * p.hidden_dim;
    const uint64_t y_base = (uint64_t)m * p.hidden_dim;

    if (d + 3 < p.hidden_dim &&
        (((ulong)(streams + s_base + d) & 7ULL) == 0ULL) &&
        (((ulong)(y + y_base + d) & 7ULL) == 0ULL)) {
        float4 sv = float4(*(device bfloat4*)(streams + s_base + d));
        float4 yv = float4(*(device const bfloat4*)(y + y_base + d));
        *(device bfloat4*)(streams + s_base + d) = bfloat4(sv + beta * yv);
    } else {
        for (uint i = d; i < p.hidden_dim && i < d + 4; ++i) {
            streams[s_base + i] = bfloat(float(streams[s_base + i]) + beta * float(y[y_base + i]));
        }
    }
}

// =============================================================================
// 11. Layer-2 PLE / Engram Gate & Dilated Conv1D (dilation = 3, kernel = 4)
// =============================================================================

kernel void ple_gate_bf16(
    device const bfloat* K [[buffer(0)]], // [M, 4, 2048]
    device const bfloat* Q [[buffer(1)]], // [M, 4, 2048]
    device const bfloat* V [[buffer(2)]], // [M, 2048]
    device bfloat* G [[buffer(3)]],       // [M, 4, 2048]
    constant PleGateParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // (c, m)
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint c = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || c >= p.hc_count) return;

    const uint tid = tid2.x;
    const uint64_t kq_base = ((uint64_t)m * p.hc_count + c) * p.hidden_dim;
    const uint64_t v_base = (uint64_t)m * p.hidden_dim;

    float dot_acc = 0.0f;
    for (uint d = tid; d < p.hidden_dim; d += 256) {
        dot_acc += float(K[kq_base + d]) * float(Q[kq_base + d]);
    }

    threadgroup float sg_sums[8];
    float sg_val = simd_sum(dot_acc);
    if (simd_lane == 0) sg_sums[simd_id] = sg_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float tot = simd_sum((simd_lane < 8) ? sg_sums[simd_lane] : 0.0f);
        if (simd_lane == 0) {
            float s = tot * p.inv_sqrt_d;
            float mag = sqrt(max(abs(s), 1e-6f));
            float g_tilde = (s >= 0.0f) ? mag : -mag;
            sg_sums[0] = sigmoid_f32(g_tilde);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gate = sg_sums[0];
    for (uint d = tid; d < p.hidden_dim; d += 256) {
        G[kq_base + d] = bfloat(gate * float(V[v_base + d]));
    }
}

kernel void ple_conv1d_decode_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* G [[buffer(1)]],      // [8192]
    device const bfloat* G_norm [[buffer(2)]], // [8192]
    device bfloat* conv_state [[buffer(3)]],   // [9, 8192]
    device bfloat* x1 [[buffer(4)]],           // [8192] updated in-place: X1 += G + C
    device bfloat* conv_ckpt [[buffer(5)]],    // optional [M, 9, 8192] when save_ckpt != 0
    constant PleConvParams& p [[buffer(6)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.D) return;
    device const uchar* w_ptr = w_base + p.w_offset + (uint64_t)d * 8ULL;

    // Causal dilation=3, kernel=4 over ring buffer of size 9:
    // slots: (ring_pos + 0) % 9 -> t-9, (ring_pos + 3) % 9 -> t-6, (ring_pos + 6) % 9 -> t-3, current -> t
    uint r0 = p.ring_pos % 9U;
    uint r1 = (p.ring_pos + 3U) % 9U;
    uint r2 = (p.ring_pos + 6U) % 9U;

    float x0 = float(conv_state[(uint64_t)r0 * p.D + d]);
    float x1_s = float(conv_state[(uint64_t)r1 * p.D + d]);
    float x2 = float(conv_state[(uint64_t)r2 * p.D + d]);
    float x3 = float(G_norm[d]);

    float w0 = read_bf16_elem(w_ptr, 0);
    float w1 = read_bf16_elem(w_ptr, 1);
    float w2 = read_bf16_elem(w_ptr, 2);
    float w3 = read_bf16_elem(w_ptr, 3);

    float conv_val = silu_f32(w0 * x0 + w1 * x1_s + w2 * x2 + w3 * x3);
    conv_state[(uint64_t)r0 * p.D + d] = bfloat(x3);
    x1[d] = bfloat(float(x1[d]) + float(G[d]) + conv_val);
    (void)conv_ckpt;
}

kernel void ple_conv1d_prefill_bf16(
    device const uchar* w_base [[buffer(0)]],
    device const bfloat* G [[buffer(1)]],      // [M, 8192]
    device const bfloat* G_norm [[buffer(2)]], // [M, 8192]
    device bfloat* conv_state [[buffer(3)]],   // [9, 8192]
    device bfloat* x1 [[buffer(4)]],           // [M, 8192]
    device bfloat* conv_ckpt [[buffer(5)]],    // optional [M, 9, 8192] when save_ckpt != 0
    constant PleConvParams& p [[buffer(6)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.D) return;
    device const uchar* w_ptr = w_base + p.w_offset + (uint64_t)d * 8ULL;
    float w0 = read_bf16_elem(w_ptr, 0);
    float w1 = read_bf16_elem(w_ptr, 1);
    float w2 = read_bf16_elem(w_ptr, 2);
    float w3 = read_bf16_elem(w_ptr, 3);

    float ring[9];
    for (uint s = 0; s < 9; ++s) {
        ring[s] = float(conv_state[(uint64_t)s * p.D + d]);
    }
    uint rpos = p.ring_pos % 9U;

    for (uint m = 0; m < p.M; ++m) {
        uint r0 = rpos;
        uint r1 = (rpos + 3U) % 9U;
        uint r2 = (rpos + 6U) % 9U;
        uint64_t idx = (uint64_t)m * p.D + d;
        float cur = float(G_norm[idx]);
        float cval = silu_f32(w0 * ring[r0] + w1 * ring[r1] + w2 * ring[r2] + w3 * cur);
        ring[r0] = cur;
        rpos = (rpos + 1U) % 9U;
        x1[idx] = bfloat(float(x1[idx]) + float(G[idx]) + cval);

        if (p.save_ckpt != 0 && m + 1 < p.M) {
            uint64_t ck_base = (uint64_t)m * 9ULL * p.D;
            for (uint s = 0; s < 9; ++s) {
                conv_ckpt[ck_base + (uint64_t)s * p.D + d] = bfloat(ring[s]);
            }
        }
    }

    for (uint s = 0; s < 9; ++s) {
        conv_state[(uint64_t)s * p.D + d] = bfloat(ring[s]);
    }
}

