// =============================================================================
// Batch-invariant multi-row decode kernels (M = 1..8 tokens per launch)
//
// Every kernel here computes each token row with exactly the same arithmetic
// (same lane -> K mapping, same accumulation order, same cross-lane reduction)
// no matter how many rows share the launch. Plain decode (M = 1) and DSpark
// verification (M = 2..8) both run through these kernels, so a verified row is
// bit-identical to the row plain decode would have produced at that position:
// greedy DSpark output equals greedy raw decode on any prompt.
//
// Weights are read once per launch and reused for all M rows held in registers.
// =============================================================================

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(on)

#include "common.metal"

struct InkKvPageEntry {
    uint64_t k_addr;
    uint64_t v_addr;
};

// Qualifier for "last threadgroup" tail reads of data written by OTHER threadgroups of the same
// dispatch (after a device-scope fence). volatile serializes every load (~0.45 us each);
// coherent(device) (MSL 3.2) keeps loads pipelined. Selected at shader-compile time
// (INK_DEC_TAILQ=coherent|volatile -> DEC_TAIL_COHERENT); arithmetic is identical either way.
#ifndef DEC_TAIL_COHERENT
#define DEC_TAIL_COHERENT 0
#endif
#if DEC_TAIL_COHERENT
#define DEC_TAILQ coherent(device) device
#else
#define DEC_TAILQ volatile device
#endif

constant constexpr uint kDecMaxM = 8;

// Static mlp_sconv output of one channel (taps w over u3 history h0..h2 and the current u3, plus the
// skip term, / sqrt(5)). The ONE definition of this expression for the decode path: the down_fr tails,
// dec_moe_reduce_sconv_f32 and the deferred tail of the xin AttnRes kernels (spec section 6.5) all call
// it, so the fp-contract fusion of the expression is the same everywhere and x / ring stay bit-identical.
// (The o_sconv kernels keep their own inline copy of this expression for the attention sconv.)
static inline float dec_mlp_sconv_val(float4 w, float h0, float h1, float h2, float u3) {
    return (w.x * h0 + w.y * h1 + w.z * h2 + w.w * u3 + u3) * 0.44721359549995793f;
}

// 8 E2M1 nibbles of w (element i = (w >> 4i) & 0xF) as raw half-scaled floats.
static inline void dec_e2m1x8(uint w, thread float4& lo, thread float4& hi) {
    uint a = ((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12);
    uint b = ((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8);
    uint c = ((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4);
    uint d = ((w & 0x70007000u) >> 3) | (w & 0x80008000u);
    float2 fa = float2(as_type<half2>(a));
    float2 fb = float2(as_type<half2>(b));
    float2 fc = float2(as_type<half2>(c));
    float2 fd = float2(as_type<half2>(d));
    lo = float4(fa.x, fb.x, fc.x, fd.x);
    hi = float4(fa.y, fb.y, fc.y, fd.y);
}

// 4 E4M3FN bytes of w (element i = (w >> 8i) & 0xFF) as raw half-scaled floats (x 2^-8).
static inline float4 dec_e4m3x4(uint w) {
    uint a = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);
    uint b = ((w & 0x7F007F00u) >> 1) | (w & 0x80008000u);
    float2 fa = float2(as_type<half2>(a));
    float2 fb = float2(as_type<half2>(b));
    return float4(fa.x, fb.x, fa.y, fb.y);
}

// E4M3FN scale byte -> float * 2^-8 (raw)
static inline float dec_e4m3_raw(uint b) {
    return float(as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))));
}


// -----------------------------------------------------------------------------
// MLX-8 affine GEMV core: 16 lanes per weight row, R rows per 16-lane half-SG.
// Lane `sub_lane` owns k16 blocks sub_lane, sub_lane + 16, ... (9 for K = 2304).
// -----------------------------------------------------------------------------
template <uint R, uint MAXM>
static inline void dec_mlx8_rows(
    device const uchar* w_ptr,
    device const uchar* s_ptr,
    device const uchar* b_ptr,
    device const float* x,
    uint                x_stride,
    uint                N,
    uint                K,
    uint                M,
    uint                row0,
    uint                sub_lane,
    thread float      (&acc)[R][MAXM]
) {
    uint k16_count = K >> 4;
    uint64_t sb_row_bytes = uint64_t(K >> 6) * 2ULL;

    device const uchar* wp[R];
    device const uchar* sp[R];
    device const uchar* bp[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint row = min(row0 + r, N - 1u);
        wp[r] = w_ptr + uint64_t(row) * uint64_t(K);
        sp[r] = s_ptr + uint64_t(row) * sb_row_bytes;
        bp[r] = b_ptr + uint64_t(row) * sb_row_bytes;
        #pragma unroll
        for (uint t = 0; t < MAXM; ++t) acc[r][t] = 0.0f;
    }

    for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
        uint elem = k16 << 4;
        uint g = k16 >> 2;
        float4 wf[R][4];
        float sc[R];
        float bi[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            uint4 wq = read_u32x4_unaligned(wp[r] + elem);
            wf[r][0] = unpack_mlx8_u32(wq.x);
            wf[r][1] = unpack_mlx8_u32(wq.y);
            wf[r][2] = unpack_mlx8_u32(wq.z);
            wf[r][3] = unpack_mlx8_u32(wq.w);
            sc[r] = float(read_bf16_unaligned(sp[r] + g * 2ULL));
            bi[r] = float(read_bf16_unaligned(bp[r] + g * 2ULL));
        }
        #pragma unroll
        for (uint t = 0; t < MAXM; ++t) {
            if (t < M) {
                device const float4* xp = (device const float4*)(x + uint64_t(t) * x_stride + elem);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                float4 xsum4 = x0 + x1 + x2 + x3;
                float sum_x = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    float dot_q = dot(wf[r][0], x0) + dot(wf[r][1], x1)
                                + dot(wf[r][2], x2) + dot(wf[r][3], x3);
                    acc[r][t] += sc[r] * dot_q + bi[r] * sum_x;
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint t = 0; t < MAXM; ++t) {
            if (t < M) {
                float v = acc[r][t];
                v += simd_shuffle_xor(v, 8);
                v += simd_shuffle_xor(v, 4);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 1);
                acc[r][t] = v;
            }
        }
    }
}

// Multi-item projection batch (Q, R, gate, sink, K, V [, dyn_k, dyn_v]) or a single
// big projection (lm_head). 128 threads/TG, 8 half-SGs x R rows.
// y row stride = item N; x row stride = K.
template <uint R, uint MAXM>
static inline void dec_mlx8_proj_impl(
    constant InkDecProjParams& bp,
    uint sgid_in_tg,
    uint lane,
    uint tgid,
    uint nsg
) {
    uint item_idx = bp.count;
    for (uint i = 0u; i < bp.count; ++i) {
        if (tgid < bp.items[i].tg_end) {
            item_idx = i;
            break;
        }
    }
    if (item_idx >= bp.count) return;
    constant InkMlx8ProjItem& it = bp.items[item_idx];

    uint sub_id = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row0 = (((tgid - it.tg_start) * nsg + sgid_in_tg) * 2u + sub_id) * R;
    if (row0 >= it.N) return;

    float acc[R][MAXM];
    dec_mlx8_rows<R, MAXM>((device const uchar*)(it.w_addr), (device const uchar*)(it.s_addr),
                           (device const uchar*)(it.b_addr), (device const float*)(it.x_addr),
                           bp.K, it.N, bp.K, bp.M, row0, sub_lane, acc);

    if (sub_lane == 0u) {
        device float* y = (device float*)(it.y_addr);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            uint row = row0 + r;
            if (row < it.N) {
                #pragma unroll
                for (uint t = 0; t < MAXM; ++t) {
                    if (t < bp.M) y[uint64_t(t) * it.N + row] = acc[r][t];
                }
            }
        }
    }
}

#define DEC_PROJ_KERNEL(R_, M_)                                                      \
kernel void dec_mlx8_proj_r##R_##_m##M_##_f32(                                       \
    constant InkDecProjParams& bp [[buffer(0)]],                                     \
    uint sgid_in_tg               [[simdgroup_index_in_threadgroup]],                \
    uint lane                     [[thread_index_in_simdgroup]],                     \
    uint tgid                     [[threadgroup_position_in_grid]],                  \
    uint nsg                      [[simdgroups_per_threadgroup]]) {                  \
    dec_mlx8_proj_impl<R_, M_>(bp, sgid_in_tg, lane, tgid, nsg);                     \
}
DEC_PROJ_KERNEL(1, 1)
DEC_PROJ_KERNEL(2, 1)
DEC_PROJ_KERNEL(4, 1)
DEC_PROJ_KERNEL(1, 2)
DEC_PROJ_KERNEL(2, 2)
DEC_PROJ_KERNEL(4, 2)
DEC_PROJ_KERNEL(1, 3)
DEC_PROJ_KERNEL(2, 3)
DEC_PROJ_KERNEL(4, 3)
DEC_PROJ_KERNEL(1, 4)
DEC_PROJ_KERNEL(2, 4)
DEC_PROJ_KERNEL(4, 4)
DEC_PROJ_KERNEL(1, 5)
DEC_PROJ_KERNEL(2, 5)
DEC_PROJ_KERNEL(4, 5)
DEC_PROJ_KERNEL(1, 6)
DEC_PROJ_KERNEL(2, 6)
DEC_PROJ_KERNEL(4, 6)
DEC_PROJ_KERNEL(1, 7)
DEC_PROJ_KERNEL(2, 7)
DEC_PROJ_KERNEL(4, 7)
DEC_PROJ_KERNEL(1, 8)
DEC_PROJ_KERNEL(2, 8)
DEC_PROJ_KERNEL(4, 8)

// -----------------------------------------------------------------------------
// o_proj (MLX-8) + static attn_sconv over the M rows + ring push + optional
// residual add + optional block-boundary copy of res_in into blk_out.
// sp.update_state: bit0 = push ring, bit1 = add res_in.  copy_blk != 0: blk_out = res_in.
// -----------------------------------------------------------------------------
template <uint R, uint MAXM>
static inline void dec_mlx8_o_sconv_impl(
    device const uchar* w_base, device const uchar* s_base, device const uchar* b_base,
    device const float* x, device const uchar* sw_base, device float* ring_io,
    device float* out, device const float* res_in, device float* blk_out,
    constant InkGemvParams& gp, constant InkSconvParams& sp, uint copy_blk,
    uint sgid_in_tg, uint lane, uint tgid
) {
    uint sub_id = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row0 = ((tgid * 4u + sgid_in_tg) * 2u + sub_id) * R;
    if (row0 >= gp.N) return;

    float acc[R][MAXM];
    dec_mlx8_rows<R, MAXM>(w_base + gp.w_offset, s_base + gp.s_offset, b_base + gp.b_offset,
                     x, gp.K, gp.N, gp.K, sp.M, row0, sub_lane, acc);

    if (sub_lane != 0u) return;
    uint mask = sp.ring_cap - 1u;
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint row = row0 + r;
        if (row >= gp.N) continue;
        uint2 wb = read_u32x2_unaligned(sw_base + sp.w_offset + uint64_t(row) * 8ULL);
        float4 w = float4(as_type<bfloat4>(wb));
        float h0 = ring_io[uint64_t((sp.ring_pos - 3u) & mask) * sp.D + row];
        float h1 = ring_io[uint64_t((sp.ring_pos - 2u) & mask) * sp.D + row];
        float h2 = ring_io[uint64_t((sp.ring_pos - 1u) & mask) * sp.D + row];
        #pragma unroll
        for (uint t = 0; t < MAXM; ++t) {
            if (t < sp.M) {
                float u3 = acc[r][t];
                float val = (w.x * h0 + w.y * h1 + w.z * h2 + w.w * u3 + u3) * 0.44721359549995793f;
                if ((sp.update_state & 1u) != 0u) {
                    ring_io[uint64_t((sp.ring_pos + t) & mask) * sp.D + row] = u3;
                }
                uint64_t idx = uint64_t(t) * sp.D + row;
                if ((sp.update_state & 2u) != 0u) {
                    val += res_in[idx];
                }
                if (copy_blk != 0u) {
                    blk_out[idx] = res_in[idx];
                }
                out[idx] = val;
                h0 = h1;
                h1 = h2;
                h2 = u3;
            }
        }
    }
}

#define DEC_O_SCONV_KERNEL(R_, M_)                                                   \
kernel void dec_mlx8_o_sconv_r##R_##_m##M_##_f32(                                    \
    device const uchar* w_base       [[buffer(0)]],                                  \
    device const uchar* s_base       [[buffer(1)]],                                  \
    device const uchar* b_base       [[buffer(2)]],                                  \
    device const float* x            [[buffer(3)]],                                  \
    device const uchar* sw_base      [[buffer(4)]],                                  \
    device float*       ring_io      [[buffer(5)]],                                  \
    device float*       out          [[buffer(6)]],                                  \
    device const float* res_in       [[buffer(7)]],                                  \
    device float*       blk_out      [[buffer(8)]],                                  \
    constant InkGemvParams& gp       [[buffer(9)]],                                  \
    constant InkSconvParams& sp      [[buffer(10)]],                                 \
    constant uint&      copy_blk     [[buffer(11)]],                                 \
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],             \
    uint  lane                       [[thread_index_in_simdgroup]],                  \
    uint  tgid                       [[threadgroup_position_in_grid]]) {             \
    dec_mlx8_o_sconv_impl<R_, M_>(w_base, s_base, b_base, x, sw_base, ring_io, out,  \
                                  res_in, blk_out, gp, sp, copy_blk,                 \
                                  sgid_in_tg, lane, tgid);                           \
}
DEC_O_SCONV_KERNEL(1, 1)
DEC_O_SCONV_KERNEL(2, 1)
DEC_O_SCONV_KERNEL(1, 2)
DEC_O_SCONV_KERNEL(2, 2)
DEC_O_SCONV_KERNEL(1, 3)
DEC_O_SCONV_KERNEL(2, 3)
DEC_O_SCONV_KERNEL(1, 4)
DEC_O_SCONV_KERNEL(2, 4)
DEC_O_SCONV_KERNEL(1, 5)
DEC_O_SCONV_KERNEL(2, 5)
DEC_O_SCONV_KERNEL(1, 6)
DEC_O_SCONV_KERNEL(2, 6)
DEC_O_SCONV_KERNEL(1, 7)
DEC_O_SCONV_KERNEL(2, 7)
DEC_O_SCONV_KERNEL(1, 8)
DEC_O_SCONV_KERNEL(2, 8)

// -----------------------------------------------------------------------------
// MLX-8 GEMV "v" family: same per-row arithmetic as dec_mlx8_rows (same lane -> K mapping, same
// FMA expression, same reduction tree), different load paths. F bits:
//   DV_A4: weights via ONE 4-byte-aligned uint4 load (HW returns correct bytes at addr % 4 == 0) +
//          funnel shift, the 5th word taken from lane+1 by simd_shuffle_down (lane 15 loads it).
//   DV_SB: the TG's 8R rows of bf16 scales/biases staged once in threadgroup memory (word loads).
//   DV_X : x (M x K) staged once per TG in threadgroup memory (lane-swizzled, chunked over
//          DV_XCI_FOR(M) K-iterations per chunk), read from there by all 8 half-SGs.
//   DV_SX: with DV_X, the per-(t, k16) sum_x is computed once in the staging pass (same expression).
// Only staging schedules depend on M, never a row's arithmetic: batch invariance is preserved.
// Fixed geometry: 128-thread TGs (4 SGs = 8 half-SGs x R rows = 8R rows per TG), K % 256 == 0,
// K <= 64 * DV_GMAX.
// -----------------------------------------------------------------------------
#define DV_A4 1u
#define DV_SB 2u
#define DV_X  4u
#define DV_SX 8u
// K iterations (256 elements each) of x staged per chunk: M * XCI KB of TG memory (~8 KB measured best;
// larger stages cut occupancy, smaller ones add barriers). Only the staging schedule depends on it.
// Harness (attn proj, us/visit, XCI 1 vs 2): M=4 78 vs 70, M=5 85.6 vs 80.4, M=6 97.3 vs 90.0,
// M=7 109.3 vs 110.9, M=8 114 vs 118.
#ifndef DV_XCI_HI
#define DV_XCI_HI 1u
#endif
#define DV_XCI_FOR(M_) (((M_) <= 2u) ? 3u : (((M_) <= 6u) ? 2u : DV_XCI_HI))
#define DV_GMAX 48u

static inline uint4 dec_ld16_a4(device const uchar* p, uint sub_lane) {
    ulong a = (ulong)p;
    uint s4 = uint(a & 3ul);
    device const uint* A = (device const uint*)(a & ~3ul);
    uint4 w = *(device const uint4*)A;
    if (s4 == 0u) return w;
    uint nx = simd_shuffle_down(w.x, ushort(1));
    if (sub_lane == 15u) nx = A[4];
    uint sh = s4 * 8u, rs = 32u - sh;
    return uint4((w.x >> sh) | (w.y << rs), (w.y >> sh) | (w.z << rs),
                 (w.z >> sh) | (w.w << rs), (w.w >> sh) | (nx << rs));
}

template <uint R, uint MAXM, uint F, uint XCI = DV_XCI_FOR(MAXM)>
static inline void dec_mlx8v_rows(
    device const uchar* w_ptr, device const uchar* s_ptr, device const uchar* b_ptr,
    device const float* x, uint x_stride, uint N, uint K, uint M,
    uint rowTG0, uint row0, uint tid, uint sub_lane,
    threadgroup float4* xs, threadgroup float* sxs, threadgroup uint* sbw,
    thread float (&acc)[R][MAXM]
) {
    const uint G = K >> 6;
    const uint n_it = K >> 8;
    const uint64_t sb_row_bytes = uint64_t(G) * 2ULL;
    device const uchar* wp[R];
    device const uchar* sp[R];
    device const uchar* bp[R];
    uint lr[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint row = min(row0 + r, N - 1u);
        wp[r] = w_ptr + uint64_t(row) * uint64_t(K);
        sp[r] = s_ptr + uint64_t(row) * sb_row_bytes;
        bp[r] = b_ptr + uint64_t(row) * sb_row_bytes;
        lr[r] = (row - rowTG0) * G;
        #pragma unroll
        for (uint t = 0; t < MAXM; ++t) acc[r][t] = 0.0f;
    }
    threadgroup const ushort* ssc = (threadgroup const ushort*)sbw;
    threadgroup const ushort* sbi = ssc + 8u * R * DV_GMAX;
    if ((F & DV_SB) != 0u) {
        uint nrows = min(8u * R, N - rowTG0);
        uint npair = (nrows * G) >> 1;
        device const uchar* s0 = s_ptr + uint64_t(rowTG0) * sb_row_bytes;
        device const uchar* b0 = b_ptr + uint64_t(rowTG0) * sb_row_bytes;
        for (uint u = tid; u < npair; u += 128u) {
            sbw[u] = read_u32_unaligned(s0 + 4u * u);
            sbw[4u * R * DV_GMAX + u] = read_u32_unaligned(b0 + 4u * u);
        }
    }

    const uint C = ((F & DV_X) != 0u) ? min(n_it, XCI) : n_it;
    for (uint i0 = 0; i0 < n_it; i0 += C) {
        const uint cc = min(C, n_it - i0);
        if ((F & DV_X) != 0u) {
            if (i0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint units = M * cc * 16u;
            for (uint u = tid; u < units; u += 128u) {
                uint sl = u & 15u;
                uint tc = u >> 4;
                uint t = tc / cc;
                uint c = tc - t * cc;
                device const float4* xp = (device const float4*)(x + uint64_t(t) * x_stride + (i0 + c) * 256u + sl * 16u);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                uint base = (t * C + c) * 64u + sl;
                xs[base] = x0;
                xs[base + 16u] = x1;
                xs[base + 32u] = x2;
                xs[base + 48u] = x3;
                if ((F & DV_SX) != 0u) {
                    float4 xsum4 = x0 + x1 + x2 + x3;
                    sxs[(t * C + c) * 16u + sl] = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);
                }
            }
        }
        if ((F & (DV_X | DV_SB)) != 0u) {
            if ((F & DV_X) != 0u || i0 == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint c = 0; c < cc; ++c) {
            uint k16 = (i0 + c) * 16u + sub_lane;
            uint elem = k16 << 4;
            uint g = k16 >> 2;
            float4 wf[R][4];
            float sc[R];
            float bi[R];
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                uint4 wq = ((F & DV_A4) != 0u) ? dec_ld16_a4(wp[r] + elem, sub_lane)
                                               : read_u32x4_unaligned(wp[r] + elem);
                wf[r][0] = unpack_mlx8_u32(wq.x);
                wf[r][1] = unpack_mlx8_u32(wq.y);
                wf[r][2] = unpack_mlx8_u32(wq.z);
                wf[r][3] = unpack_mlx8_u32(wq.w);
                if ((F & DV_SB) != 0u) {
                    sc[r] = float(as_type<bfloat>(ssc[lr[r] + g]));
                    bi[r] = float(as_type<bfloat>(sbi[lr[r] + g]));
                } else {
                    sc[r] = float(read_bf16_unaligned(sp[r] + g * 2ULL));
                    bi[r] = float(read_bf16_unaligned(bp[r] + g * 2ULL));
                }
            }
            #pragma unroll
            for (uint t = 0; t < MAXM; ++t) {
                if (t < M) {
                    float4 x0, x1, x2, x3;
                    if ((F & DV_X) != 0u) {
                        uint base = (t * C + c) * 64u + sub_lane;
                        x0 = xs[base]; x1 = xs[base + 16u]; x2 = xs[base + 32u]; x3 = xs[base + 48u];
                    } else {
                        device const float4* xp = (device const float4*)(x + uint64_t(t) * x_stride + elem);
                        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
                    }
                    float sum_x;
                    if ((F & DV_X) != 0u && (F & DV_SX) != 0u) {
                        sum_x = sxs[(t * C + c) * 16u + sub_lane];
                    } else {
                        float4 xsum4 = x0 + x1 + x2 + x3;
                        sum_x = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);
                    }
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) {
                        float dot_q = dot(wf[r][0], x0) + dot(wf[r][1], x1)
                                    + dot(wf[r][2], x2) + dot(wf[r][3], x3);
                        acc[r][t] += sc[r] * dot_q + bi[r] * sum_x;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint t = 0; t < MAXM; ++t) {
            if (t < M) {
                float v = acc[r][t];
                v += simd_shuffle_xor(v, 8);
                v += simd_shuffle_xor(v, 4);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 1);
                acc[r][t] = v;
            }
        }
    }
}

#define DV_XS_LEN(M_, F_)  ((((F_) & DV_X) != 0u) ? ((M_) * 64u * DV_XCI_FOR(M_)) : 1u)
#define DV_SXS_LEN(M_, F_) ((((F_) & DV_SX) != 0u) ? ((M_) * 16u * DV_XCI_FOR(M_)) : 1u)
#define DV_SB_LEN(R_, F_) ((((F_) & DV_SB) != 0u) ? (8u * (R_) * DV_GMAX) : 1u)

template <uint R, uint MAXM, uint F>
static inline void dec_mlx8v_proj_impl(
    constant InkDecProjParams& bp, uint sgid, uint lane, uint tgid,
    threadgroup float4* xs, threadgroup float* sxs, threadgroup uint* sbw
) {
    uint item_idx = bp.count;
    for (uint i = 0u; i < bp.count; ++i) {
        if (tgid < bp.items[i].tg_end) {
            item_idx = i;
            break;
        }
    }
    if (item_idx >= bp.count) return;   // whole TG uniform
    constant InkMlx8ProjItem& it = bp.items[item_idx];
    uint sub_lane = lane & 15u;
    uint rowTG0 = (tgid - it.tg_start) * 8u * R;
    uint row0 = rowTG0 + (sgid * 2u + (lane >> 4)) * R;
    float acc[R][MAXM];
    dec_mlx8v_rows<R, MAXM, F>((device const uchar*)(it.w_addr), (device const uchar*)(it.s_addr),
                               (device const uchar*)(it.b_addr), (device const float*)(it.x_addr),
                               bp.K, it.N, bp.K, bp.M, rowTG0, row0, sgid * 32u + lane, sub_lane,
                               xs, sxs, sbw, acc);
    if (sub_lane == 0u) {
        device float* y = (device float*)(it.y_addr);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            uint row = row0 + r;
            if (row < it.N) {
                #pragma unroll
                for (uint t = 0; t < MAXM; ++t) {
                    if (t < bp.M) y[uint64_t(t) * it.N + row] = acc[r][t];
                }
            }
        }
    }
}

#define DEC_PROJV_KERNEL(R_, M_, F_)                                                 \
kernel void dec_mlx8v_proj_r##R_##_m##M_##_f##F_##_f32(                              \
    constant InkDecProjParams& bp [[buffer(0)]],                                     \
    uint sgid_in_tg               [[simdgroup_index_in_threadgroup]],                \
    uint lane                     [[thread_index_in_simdgroup]],                     \
    uint tgid                     [[threadgroup_position_in_grid]]) {                \
    threadgroup float4 xs[DV_XS_LEN(M_, F_)];                                            \
    threadgroup float sxs[DV_SXS_LEN(M_, F_)];                                           \
    threadgroup uint sbw[DV_SB_LEN(R_, F_)];                                         \
    dec_mlx8v_proj_impl<R_, M_, F_>(bp, sgid_in_tg, lane, tgid, xs, sxs, sbw);       \
}

// o_proj + attn_sconv epilogue (identical to dec_mlx8_o_sconv_impl) on the v-family core.
template <uint R, uint MAXM, uint F>
static inline void dec_mlx8v_o_sconv_impl(
    device const uchar* w_base, device const uchar* s_base, device const uchar* b_base,
    device const float* x, device const uchar* sw_base, device float* ring_io,
    device float* out, device const float* res_in, device float* blk_out,
    constant InkGemvParams& gp, constant InkSconvParams& sp, uint copy_blk,
    uint sgid, uint lane, uint tgid,
    threadgroup float4* xs, threadgroup float* sxs, threadgroup uint* sbw
) {
    uint sub_lane = lane & 15u;
    uint rowTG0 = tgid * 8u * R;
    uint row0 = rowTG0 + (sgid * 2u + (lane >> 4)) * R;
    float acc[R][MAXM];
    dec_mlx8v_rows<R, MAXM, F>(w_base + gp.w_offset, s_base + gp.s_offset, b_base + gp.b_offset,
                               x, gp.K, gp.N, gp.K, sp.M, rowTG0, row0, sgid * 32u + lane, sub_lane,
                               xs, sxs, sbw, acc);
    if (sub_lane != 0u) return;
    uint mask = sp.ring_cap - 1u;
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint row = row0 + r;
        if (row >= gp.N) continue;
        uint2 wb = read_u32x2_unaligned(sw_base + sp.w_offset + uint64_t(row) * 8ULL);
        float4 w = float4(as_type<bfloat4>(wb));
        float h0 = ring_io[uint64_t((sp.ring_pos - 3u) & mask) * sp.D + row];
        float h1 = ring_io[uint64_t((sp.ring_pos - 2u) & mask) * sp.D + row];
        float h2 = ring_io[uint64_t((sp.ring_pos - 1u) & mask) * sp.D + row];
        #pragma unroll
        for (uint t = 0; t < MAXM; ++t) {
            if (t < sp.M) {
                float u3 = acc[r][t];
                float val = (w.x * h0 + w.y * h1 + w.z * h2 + w.w * u3 + u3) * 0.44721359549995793f;
                if ((sp.update_state & 1u) != 0u) {
                    ring_io[uint64_t((sp.ring_pos + t) & mask) * sp.D + row] = u3;
                }
                uint64_t idx = uint64_t(t) * sp.D + row;
                if ((sp.update_state & 2u) != 0u) {
                    val += res_in[idx];
                }
                if (copy_blk != 0u) {
                    blk_out[idx] = res_in[idx];
                }
                out[idx] = val;
                h0 = h1;
                h1 = h2;
                h2 = u3;
            }
        }
    }
}

#define DEC_O_SCONVV_KERNEL(R_, M_, F_)                                              \
kernel void dec_mlx8v_o_sconv_r##R_##_m##M_##_f##F_##_f32(                           \
    device const uchar* w_base       [[buffer(0)]],                                  \
    device const uchar* s_base       [[buffer(1)]],                                  \
    device const uchar* b_base       [[buffer(2)]],                                  \
    device const float* x            [[buffer(3)]],                                  \
    device const uchar* sw_base      [[buffer(4)]],                                  \
    device float*       ring_io      [[buffer(5)]],                                  \
    device float*       out          [[buffer(6)]],                                  \
    device const float* res_in       [[buffer(7)]],                                  \
    device float*       blk_out      [[buffer(8)]],                                  \
    constant InkGemvParams& gp       [[buffer(9)]],                                  \
    constant InkSconvParams& sp      [[buffer(10)]],                                 \
    constant uint&      copy_blk     [[buffer(11)]],                                 \
    uint  sgid_in_tg                 [[simdgroup_index_in_threadgroup]],             \
    uint  lane                       [[thread_index_in_simdgroup]],                  \
    uint  tgid                       [[threadgroup_position_in_grid]]) {             \
    threadgroup float4 xs[DV_XS_LEN(M_, F_)];                                            \
    threadgroup float sxs[DV_SXS_LEN(M_, F_)];                                           \
    threadgroup uint sbw[DV_SB_LEN(R_, F_)];                                         \
    dec_mlx8v_o_sconv_impl<R_, M_, F_>(w_base, s_base, b_base, x, sw_base, ring_io,  \
                                       out, res_in, blk_out, gp, sp, copy_blk,       \
                                       sgid_in_tg, lane, tgid, xs, sxs, sbw);        \
}

// Instantiations: DV_INST(R, F) for M = 1..8 (variant set chosen by measurement)
#define DV_PROJ_ALLM(R_, F_) DEC_PROJV_KERNEL(R_, 1, F_) DEC_PROJV_KERNEL(R_, 2, F_) DEC_PROJV_KERNEL(R_, 3, F_) \
    DEC_PROJV_KERNEL(R_, 4, F_) DEC_PROJV_KERNEL(R_, 5, F_) DEC_PROJV_KERNEL(R_, 6, F_) DEC_PROJV_KERNEL(R_, 7, F_) \
    DEC_PROJV_KERNEL(R_, 8, F_)
#define DV_O_ALLM(R_, F_) DEC_O_SCONVV_KERNEL(R_, 1, F_) DEC_O_SCONVV_KERNEL(R_, 2, F_) DEC_O_SCONVV_KERNEL(R_, 3, F_) \
    DEC_O_SCONVV_KERNEL(R_, 4, F_) DEC_O_SCONVV_KERNEL(R_, 5, F_) DEC_O_SCONVV_KERNEL(R_, 6, F_) \
    DEC_O_SCONVV_KERNEL(R_, 7, F_) DEC_O_SCONVV_KERNEL(R_, 8, F_)
#ifdef DV_EXPLORE
DV_EXPLORE
#else
DV_PROJ_ALLM(1, 1) DV_PROJ_ALLM(2, 1) DV_PROJ_ALLM(1, 3) DV_PROJ_ALLM(2, 3) DV_PROJ_ALLM(1, 15) DV_PROJ_ALLM(2, 15)
DV_O_ALLM(1, 1) DV_O_ALLM(2, 1) DV_O_ALLM(1, 3) DV_O_ALLM(2, 3) DV_O_ALLM(1, 15) DV_O_ALLM(2, 15)
#endif

// -----------------------------------------------------------------------------
// BF16 router GEMV (one 32-lane SG per expert row; all M rows per SG)
// -----------------------------------------------------------------------------
// NORM (dec_route_plan_rms, spec section 6.6): x is the pre-norm input and each element is normed on the fly
// exactly like dec_rmsnorm_f32 (v = x * inv_rms[t]; v *= w; nw = BF16 norm weight incl. its offset,
// inv = per-row inv_rms in threadgroup memory), so the dots see the same values as the unfused h_norm.
template <uint MAXM, bool NORM = false>
static inline void dec_bf16_router_impl(
    device const uchar* w_base, device const float* x, device float* y,
    constant InkGemvParams& p, uint M, uint lane, uint row,
    device const uchar* nw = nullptr, threadgroup const float* inv = nullptr
) {
    if (row >= p.N) return;
    uint k8_count = p.K >> 3;
    uint64_t row_bytes = uint64_t(p.K) * 2ULL;
    device const uchar* wp = w_base + p.w_offset + uint64_t(row) * row_bytes;
    float acc[MAXM];
    #pragma unroll
    for (uint t = 0; t < MAXM; ++t) acc[t] = 0.0f;

    for (uint k8 = lane; k8 < k8_count; k8 += 32u) {
        uint elem = k8 << 3;
        uint4 wbits = read_u32x4_unaligned(wp + uint64_t(elem) * 2ULL);
        float4 w0 = float4(as_type<bfloat4>(wbits.xy));
        float4 w1 = float4(as_type<bfloat4>(wbits.zw));
        float4 n0 = float4(0.0f), n1 = float4(0.0f);
        if (NORM) {
            uint4 nbits = read_u32x4_unaligned(nw + uint64_t(elem) * 2ULL);
            n0 = float4(as_type<bfloat4>(nbits.xy));
            n1 = float4(as_type<bfloat4>(nbits.zw));
        }
        #pragma unroll
        for (uint t = 0; t < MAXM; ++t) {
            if (t < M) {
                device const float4* xp = (device const float4*)(x + uint64_t(t) * p.K + elem);
                float4 xa = xp[0];
                float4 xb = xp[1];
                if (NORM) {
                    xa = xa * inv[t];
                    xa *= n0;
                    xb = xb * inv[t];
                    xb *= n1;
                }
                acc[t] += dot(w0, xa) + dot(w1, xb);
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < MAXM; ++t) {
        if (t < M) {
            float s = simd_sum(acc[t]);
            if (lane == 0u) y[uint64_t(t) * p.N + row] = s;
        }
    }
}

#define DEC_ROUTER_KERNEL(M_)                                                        \
kernel void dec_bf16_router_m##M_##_f32(                                             \
    device const uchar* w_base       [[buffer(0)]],                                  \
    device const float* x            [[buffer(1)]],                                  \
    device float*       y            [[buffer(2)]],                                  \
    constant InkGemvParams& p        [[buffer(3)]],                                  \
    constant uint&      M            [[buffer(4)]],                                  \
    uint  lane                       [[thread_index_in_simdgroup]],                  \
    uint  row                        [[threadgroup_position_in_grid]]) {             \
    dec_bf16_router_impl<M_>(w_base, x, y, p, M, lane, row);                         \
}
DEC_ROUTER_KERNEL(1)
DEC_ROUTER_KERNEL(2)
DEC_ROUTER_KERNEL(3)
DEC_ROUTER_KERNEL(4)
DEC_ROUTER_KERNEL(5)
DEC_ROUTER_KERNEL(6)
DEC_ROUTER_KERNEL(7)
DEC_ROUTER_KERNEL(8)

// -----------------------------------------------------------------------------
// MoE plan: top-8 routing for all M rows + distinct-expert grouping, one TG.
// groups[u] = u-th distinct expert (first-occurrence order over slots t*top_k + k)
// with every slot routed to it; groups[u].n = 0 for u >= #distinct.
// Grid = 1 TG of 256 threads (8 SGs, SG m handles row m).
// -----------------------------------------------------------------------------
struct DecMoeGroup {
    uint e;
    uint n;
    uint slot[kDecMaxM];
};
// moev control words (uint32): [3b..3b+2] gate_up / [12+3b..14+3b] down indirect args of bucket b
// (bucketed plan only), [EV_CTL_NU] = #distinct experts (bucketed plan and dec_route_plan_nu).
#define EV_CTL_NU 24u

// Expert bias of the experts lane holds in the V4 layout (4 * lane + j), loaded before the router GEMV so
// the plan tail does not wait on it (same bytes as the scalar read_f32_unaligned loads).
static inline float4 dec_moe_bias_v4(device const uchar* bias_base, uint64_t bias_off, uint lane, uint n_exp) {
    return (n_exp == 128u) ? as_type<float4>(read_u32x4_unaligned(bias_base + bias_off + uint64_t(lane) * 16ULL))
                           : float4(0.0f);
}

// Top-8 routing of the M rows (SG m handles row m): top_ids / top_weights / ids_tg[slot].
// Expert layout: V4 = false -> lane holds experts lane + 32 j; V4 = true (n_exp == 128 only) -> experts 4 lane + j,
// so each row's logits are ONE float4 tail load per lane (bpre = prefetched bias, dec_moe_bias_v4). The selection
// is layout-independent (max bz, ties -> lowest expert id; scores fetched from the owner lane), so both layouts
// give bit-identical top_ids / top_weights / ids_tg.
template <bool V4 = false>
static inline void dec_moe_route_topk(
    DEC_TAILQ const float* logits, device const uchar* bias_base, device uint* top_ids,
    device float* top_weights, constant InkMoeParams& p, uint64_t bias_off,
    uint sgid, uint lane, threadgroup uint* ids_tg, uint nsg = 8u, float4 bpre = float4(0.0f)
) {

    const uint top_k = p.top_k;          // 8
    const uint n_exp = p.num_experts;    // 128 (<= 128: 4 experts per lane)
    const bool v4 = V4 && n_exp == 128u;

    for (uint m = sgid; m < p.M; m += nsg) {   // one SG per token row (nsg >= M: a single pass)
        float sc[4];
        float bz[4];
        if (v4) {
            const float4 lg4 = ((DEC_TAILQ const float4*)(logits + uint64_t(m) * n_exp))[lane];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                sc[j] = sigmoid_f32(lg4[j]);
                bz[j] = sc[j] + bpre[j];
                if (isnan(bz[j])) bz[j] = -FLT_MAX;
            }
        } else {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint e = lane + 32u * j;
            if (e < n_exp) {
                sc[j] = sigmoid_f32(logits[uint64_t(m) * n_exp + e]);
                bz[j] = sc[j] + read_f32_unaligned(bias_base + bias_off + uint64_t(e) * 4ULL);
                // NaN scores rank below every finite score but above the picked (-inf) ones, so the 8 chosen
                // ids stay distinct even on a blown-up hidden state (the O(1) grouping relies on it).
                if (isnan(bz[j])) bz[j] = -FLT_MAX;
            } else {
                sc[j] = 0.0f;
                bz[j] = -INFINITY;
            }
        }
        }
        float best_sc[8];
        uint  best_id[8];
        for (uint k = 0; k < top_k; ++k) {
            // lane-local best (ties -> lower expert index == lower j in both layouts)
            float lb = bz[0];
            uint  lj = 0u;
            #pragma unroll
            for (uint j = 1; j < 4u; ++j) {
                if (bz[j] > lb) { lb = bz[j]; lj = j; }
            }
            uint li = v4 ? (lane * 4u + lj) : (lane + 32u * lj);
            float gb = simd_max(lb);
            uint cand = (lb == gb) ? li : 0xFFFFFFFFu;
            uint gi = simd_min(cand);
            if (gi >= n_exp) gi = 0u;  // NaN logits: keep the expert id in range (never hit on finite input)
            uint owner = v4 ? (gi >> 2) : (gi & 31u);
            uint oj = v4 ? (gi & 3u) : (gi >> 5);
            float osc = simd_shuffle(sc[0], owner);
            float osc1 = simd_shuffle(sc[1], owner);
            float osc2 = simd_shuffle(sc[2], owner);
            float osc3 = simd_shuffle(sc[3], owner);
            float chosen_sc = (oj == 0u) ? osc : ((oj == 1u) ? osc1 : ((oj == 2u) ? osc2 : osc3));
            if (lane == owner) {
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    if (j == oj) bz[j] = -INFINITY;
                }
            }
            best_sc[k] = chosen_sc;
            best_id[k] = gi;
        }
        float wsum = 0.0f;
        for (uint k = 0; k < top_k; ++k) wsum += best_sc[k];
        float inv_sum = 1.0f / (wsum + 1e-20f);
        if (lane < top_k) {
            uint k = lane;
            float bsk = best_sc[0];
            uint  bik = best_id[0];
            for (uint q = 1; q < 8u; ++q) {
                if (q == k) { bsk = best_sc[q]; bik = best_id[q]; }
            }
            uint slot = m * top_k + k;
            top_ids[slot] = bik;
            top_weights[slot] = bsk * inv_sum * p.route_scale;
            ids_tg[slot] = bik;
        }
    }
}

// Same group layout as the legacy grouping below (distinct experts in first-occurrence order over
// slots t*top_k + k, slot lists in increasing slot order, n = 0 for u >= #distinct), computed in O(1)
// per slot: each expert gets a token bitmask (threadgroup atomic_or; the top-k of a token are distinct,
// so slot (t, k)'s position in its group is popcount(mask & ((1 << t) - 1))), group ranks come from a
// prefix sum of the first-occurrence flags. Needs >= n_slots (<= 64) threads and M <= 32.
// mask_tg[128] must be zero before the call (zeroed by the caller before its preceding barrier).
static inline void dec_moe_group_fast(
    device DecMoeGroup* groups, device uint* ctl, uint n_slots, uint top_k, uint tid, uint sgid, uint lane,
    threadgroup uint* ids_tg, threadgroup atomic_uint* mask_tg, threadgroup uint* grank_tg, threadgroup uint* sgsum_tg
) {
    const bool act = tid < n_slots;
    const uint my_id = act ? ids_tg[tid] : 0u;
    const uint t = act ? tid / top_k : 0u;
    if (act) atomic_fetch_or_explicit(&mask_tg[my_id], 1u << t, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = act ? atomic_load_explicit(&mask_tg[my_id], memory_order_relaxed) : 0u;
    const uint pos = popcount(m & ((1u << t) - 1u));
    const uint first = (act && pos == 0u) ? 1u : 0u;
    uint rank = simd_prefix_exclusive_sum(first);
    uint tot = simd_sum(first);
    if (lane == 0u && sgid < 2u) sgsum_tg[sgid] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 1u) rank += sgsum_tg[0];
    const uint n_unique = sgsum_tg[0] + ((n_slots > 32u) ? sgsum_tg[1] : 0u);
    if (first != 0u) grank_tg[my_id] = rank;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act) {
        const uint u = grank_tg[my_id];
        groups[u].slot[pos] = tid;
        if (first != 0u) {
            groups[u].e = my_id;
            groups[u].n = popcount(m);
        }
        if (tid >= n_unique) groups[tid].n = 0u;
    }
    if (tid == 0u) ctl[EV_CTL_NU] = n_unique;
}

template <bool NU = false, bool V4 = false>
static inline void dec_moe_plan_body(
    DEC_TAILQ const float* logits, device const uchar* bias_base, device uint* top_ids,
    device float* top_weights, device DecMoeGroup* groups, constant InkMoeParams& p, uint64_t bias_off,
    uint tid, uint sgid, uint lane,
    threadgroup uint* ids_tg, threadgroup uint* first_tg, threadgroup uint& n_unique_tg,
    device uint* ctl = nullptr, uint nsg = 8u, float4 bpre = float4(0.0f)
) {
    const uint n_slots = p.M * p.top_k;
    dec_moe_route_topk<V4>(logits, bias_base, top_ids, top_weights, p, bias_off, sgid, lane, ids_tg, nsg, bpre);
    if (NU) {   // fast grouping (first_tg reused as the per-expert token masks; needs 128 + 128 + 2 words)
        threadgroup atomic_uint* mask_tg = (threadgroup atomic_uint*)first_tg;
        for (uint i = tid; i < 128u; i += 32u * nsg) atomic_store_explicit(&mask_tg[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dec_moe_group_fast(groups, ctl, n_slots, p.top_k, tid, sgid, lane, ids_tg, mask_tg, first_tg + 128u,
                           first_tg + 256u);
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_id = (tid < n_slots) ? ids_tg[tid] : 0xFFFFFFFFu;
    if (tid < n_slots) {
        uint first = 1u;
        for (uint j = 0; j < tid; ++j) {
            if (ids_tg[j] == my_id) { first = 0u; break; }
        }
        first_tg[tid] = first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cnt = 0u;
        for (uint j = 0; j < n_slots; ++j) cnt += first_tg[j];
        n_unique_tg = cnt;
        if (NU) ctl[EV_CTL_NU] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_unique = n_unique_tg;
    if (tid < n_slots) {
        if (first_tg[tid] != 0u) {
            uint rank = 0u;
            for (uint j = 0; j < tid; ++j) rank += first_tg[j];
            uint cnt = 0u;
            for (uint j = tid; j < n_slots; ++j) {
                if (ids_tg[j] == my_id && cnt < kDecMaxM) {
                    groups[rank].slot[cnt++] = j;
                }
            }
            groups[rank].e = my_id;
            groups[rank].n = cnt;
        }
        if (tid >= n_unique) {
            groups[tid].n = 0u;
        }
    }
}


kernel void dec_moe_plan_f32(
    device const float*  logits       [[buffer(0)]], // [M, num_experts]
    device const uchar*  bias_base    [[buffer(1)]], // F32 [num_experts]
    device uint*         top_ids      [[buffer(2)]], // [M * top_k]
    device float*        top_weights  [[buffer(3)]], // [M * top_k]
    device DecMoeGroup*  groups       [[buffer(4)]], // [M * top_k]
    constant InkMoeParams& p          [[buffer(5)]],
    constant uint64_t&   bias_off     [[buffer(6)]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup uint ids_tg[64];
    threadgroup uint first_tg[64];
    threadgroup uint n_unique_tg;
    dec_moe_plan_body(logits, bias_base, top_ids, top_weights, groups, p, bias_off, tid, sgid, lane,
                      ids_tg, first_tg, n_unique_tg);
}

// dec_moe_plan_f32 + ctl[EV_CTL_NU] = #distinct, with the O(1)-per-slot grouping (same group layout).
kernel void dec_moe_plan_nu_f32(
    device const float*  logits       [[buffer(0)]],
    device const uchar*  bias_base    [[buffer(1)]],
    device uint*         top_ids      [[buffer(2)]],
    device float*        top_weights  [[buffer(3)]],
    device DecMoeGroup*  groups       [[buffer(4)]],
    constant InkMoeParams& p          [[buffer(5)]],
    constant uint64_t&   bias_off     [[buffer(6)]],
    device uint*         ctl          [[buffer(7)]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  ntid                        [[threads_per_threadgroup]]
) {
    threadgroup uint ids_tg[64];
    threadgroup uint first_tg[264];
    threadgroup atomic_uint* mask_tg = (threadgroup atomic_uint*)first_tg;
    dec_moe_route_topk((DEC_TAILQ const float*)logits, bias_base, top_ids, top_weights, p, bias_off, sgid, lane,
                       ids_tg, ntid / 32u);
    for (uint i = tid; i < 128u; i += ntid) atomic_store_explicit(&mask_tg[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dec_moe_group_fast(groups, ctl, p.M * p.top_k, p.top_k, tid, sgid, lane, ids_tg, mask_tg, first_tg + 128u,
                       first_tg + 256u);
}

// Router GEMV + plan in one launch: TG g, SG s computes expert row g*8+s for all M rows (same
// arithmetic as dec_bf16_router_m{M}); the last TG to finish runs dec_moe_plan_body.
// Grid = ceil(num_experts / 8) TGs x 256 threads.
//
// NORM_IN (dec_route_plan_rms_m{M}, spec section 6.6): x is the pre-norm input (the mlp controller output)
// and the launch also does the post-attention RMSNorm. Every TG first computes inv_rms of all M rows with
// dec_rmsnorm_f32's exact reduction (256 threads, d += 256 partials, simd_sum, serial 8-sum, same
// expression; host-checked TG = 256), stores its 1/n_tg slice of h_norm (= dec_rmsnorm's output, same
// expression) and runs the router on (x * inv) * w (dec_bf16_router_impl<NORM>). Bitwise equal to
// dec_rmsnorm_f32 -> dec_route_plan_nu_m{M}. rs: threadgroup float[72] (SG partials [8][8] + inv[8]).
template <uint MAXM, bool NU = false, bool V4 = false, bool NORM_IN = false>
static inline void dec_route_plan_impl(
    device const uchar* w_base, device const float* x, device float* logits,
    constant InkGemvParams& rp, uint M,
    device const uchar* bias_base, device uint* top_ids, device float* top_weights,
    device DecMoeGroup* groups, constant InkMoeParams& p, uint64_t bias_off,
    device atomic_uint* ctr, uint n_tg,
    uint tid, uint sgid, uint lane, uint tgid,
    threadgroup uint* ids_tg, threadgroup uint* first_tg, threadgroup uint& n_unique_tg, threadgroup uint& is_last,
    device uint* ctl = nullptr, uint nsg = 8u,
    device const uchar* nw_base = nullptr, constant InkRmsNormParams* np = nullptr, device float* h_norm = nullptr,
    threadgroup float* rs = nullptr
) {
    device const uchar* nw = nullptr;
    if (NORM_IN) {
        nw = nw_base + np->w_offset;
        const uint D = rp.K;
        #pragma unroll
        for (uint t = 0; t < MAXM; ++t) {
            if (t < M) {
                device const float* xm = x + uint64_t(t) * D;
                float sq = 0.0f;
                for (uint d = tid; d < D; d += 256u) {
                    float v = xm[d];
                    sq += v * v;
                }
                float s = simd_sum(sq);
                if (lane == 0) {
                    rs[t * 8u + sgid] = s;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < M) {
            float total = 0.0f;
            for (uint i = 0; i < 8; ++i) {
                total += rs[tid * 8u + i];
            }
            rs[64u + tid] = rsqrt(total / float(D) + np->eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // this TG's slice of h_norm (gate_up reads it after the route barrier)
        const uint chunk = (D + n_tg - 1u) / n_tg;
        const uint d_end = min(D, (tgid + 1u) * chunk);
        for (uint t = 0; t < M; ++t) {
            device const float* xm = x + uint64_t(t) * D;
            device float* ym = h_norm + uint64_t(t) * D;
            float inv_rms = rs[64u + t];
            for (uint d = tgid * chunk + tid; d < d_end; d += 256u) {
                float v = xm[d] * inv_rms;
                v *= float(read_bf16_unaligned(nw + uint64_t(d) * 2ULL));
                ym[d] = v;
            }
        }
    }
    // V4: the expert bias is loaded before the GEMV (every TG; only the last one uses it)
    const float4 bpre = V4 ? dec_moe_bias_v4(bias_base, bias_off, lane, p.num_experts) : float4(0.0f);
    dec_bf16_router_impl<MAXM, NORM_IN>(w_base, x, logits, rp, M, lane, tgid * nsg + sgid, nw,
                                        NORM_IN ? (threadgroup const float*)(rs + 64u) : nullptr);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint prev = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        is_last = (prev == n_tg - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) atomic_store_explicit(ctr, 0u, memory_order_relaxed);
    dec_moe_plan_body<NU, V4>((DEC_TAILQ const float*)logits, bias_base, top_ids, top_weights, groups, p,
                              bias_off, tid, sgid, lane, ids_tg, first_tg, n_unique_tg, ctl, nsg, bpre);
}

#define DEC_ROUTE_PLAN_KERNEL(M_)                                                                  \
kernel void dec_route_plan_m##M_##_f32(                                                            \
    device const uchar* w_base [[buffer(0)]], device const float* x [[buffer(1)]],                 \
    device float* logits [[buffer(2)]], constant InkGemvParams& rp [[buffer(3)]],                  \
    constant uint& M [[buffer(4)]], device const uchar* bias_base [[buffer(5)]],                   \
    device uint* top_ids [[buffer(6)]], device float* top_weights [[buffer(7)]],                   \
    device DecMoeGroup* groups [[buffer(8)]], constant InkMoeParams& p [[buffer(9)]],              \
    constant uint64_t& bias_off [[buffer(10)]], device atomic_uint* ctr [[buffer(11)]],            \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],        \
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]],          \
    uint ntg [[threadgroups_per_grid]]) {                                                          \
    threadgroup uint ids_tg[64];                                                                   \
    threadgroup uint first_tg[64];                                                                 \
    threadgroup uint n_unique_tg;                                                                  \
    threadgroup uint is_last;                                                                      \
    dec_route_plan_impl<M_>(w_base, x, logits, rp, M, bias_base, top_ids, top_weights, groups, p,  \
                            bias_off, ctr, ntg, tid, sgid, lane, tgid,                             \
                            ids_tg, first_tg, n_unique_tg, is_last);                               \
}
DEC_ROUTE_PLAN_KERNEL(1)
DEC_ROUTE_PLAN_KERNEL(2)
DEC_ROUTE_PLAN_KERNEL(3)
DEC_ROUTE_PLAN_KERNEL(4)
DEC_ROUTE_PLAN_KERNEL(5)
DEC_ROUTE_PLAN_KERNEL(6)
DEC_ROUTE_PLAN_KERNEL(7)
DEC_ROUTE_PLAN_KERNEL(8)

// Same as dec_route_plan_m{M} (legacy group layout) + ctl[EV_CTL_NU] = #distinct experts, so the moev
// down_fr tail can expect only the non-empty groups (empty-group TGs exit before the tile counter).
#define DEC_ROUTE_PLAN_NU_KERNEL(M_, NAME_, V4_)                                                   \
kernel void NAME_##M_##_f32(                                                                       \
    device const uchar* w_base [[buffer(0)]], device const float* x [[buffer(1)]],                 \
    device float* logits [[buffer(2)]], constant InkGemvParams& rp [[buffer(3)]],                  \
    constant uint& M [[buffer(4)]], device const uchar* bias_base [[buffer(5)]],                   \
    device uint* top_ids [[buffer(6)]], device float* top_weights [[buffer(7)]],                   \
    device DecMoeGroup* groups [[buffer(8)]], constant InkMoeParams& p [[buffer(9)]],              \
    constant uint64_t& bias_off [[buffer(10)]], device atomic_uint* ctr [[buffer(11)]],            \
    device uint* ctl [[buffer(12)]],                                                               \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],        \
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]],          \
    uint ntg [[threadgroups_per_grid]], uint nsg [[simdgroups_per_threadgroup]]) {                 \
    threadgroup uint ids_tg[64];                                                                   \
    threadgroup uint first_tg[264];   /* masks[128] + group ranks[128] + SG sums[2] */             \
    threadgroup uint n_unique_tg;                                                                  \
    threadgroup uint is_last;                                                                      \
    dec_route_plan_impl<M_, true, V4_>(w_base, x, logits, rp, M, bias_base, top_ids, top_weights,  \
                                       groups, p, bias_off, ctr, ntg, tid, sgid, lane, tgid,       \
                                       ids_tg, first_tg, n_unique_tg, is_last, ctl, nsg);          \
}
// dec_route_plan_rms_m{M} (spec section 6.6): dec_route_plan_nu_m{M} with the post-attention RMSNorm folded
// in (NORM_IN above). Buffer 1 = the pre-norm x; 13 norm weight base, 14 InkRmsNormParams (w_offset, D, eps),
// 15 h_norm out. TG = 256 threads (8 SGs) exactly.
#define DEC_ROUTE_PLAN_RMS_KERNEL(M_)                                                              \
kernel void dec_route_plan_rms_m##M_##_f32(                                                        \
    device const uchar* w_base [[buffer(0)]], device const float* x [[buffer(1)]],                 \
    device float* logits [[buffer(2)]], constant InkGemvParams& rp [[buffer(3)]],                  \
    constant uint& M [[buffer(4)]], device const uchar* bias_base [[buffer(5)]],                   \
    device uint* top_ids [[buffer(6)]], device float* top_weights [[buffer(7)]],                   \
    device DecMoeGroup* groups [[buffer(8)]], constant InkMoeParams& p [[buffer(9)]],              \
    constant uint64_t& bias_off [[buffer(10)]], device atomic_uint* ctr [[buffer(11)]],            \
    device uint* ctl [[buffer(12)]], device const uchar* nw_base [[buffer(13)]],                   \
    constant InkRmsNormParams& np [[buffer(14)]], device float* h_norm [[buffer(15)]],             \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],        \
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]],          \
    uint ntg [[threadgroups_per_grid]]) {                                                          \
    threadgroup uint ids_tg[64];                                                                   \
    threadgroup uint first_tg[264];                                                                \
    threadgroup uint n_unique_tg;                                                                  \
    threadgroup uint is_last;                                                                      \
    threadgroup float rs[72];                                                                      \
    dec_route_plan_impl<M_, true, true, true>(w_base, x, logits, rp, M, bias_base, top_ids,        \
                                              top_weights, groups, p, bias_off, ctr, ntg, tid,     \
                                              sgid, lane, tgid, ids_tg, first_tg, n_unique_tg,     \
                                              is_last, ctl, 8u, nw_base, &np, h_norm, rs);         \
}
// dec_route_plan_nu_m{M}: V4 expert layout (one float4 logit tail load per lane and row, bias prefetched
// before the GEMV); dec_route_plan_nus_m{M}: scalar layout (INK_ROUTE_V4=0). Bit-identical outputs.
#define DEC_ROUTE_PLAN_NU_BOTH(M_) DEC_ROUTE_PLAN_NU_KERNEL(M_, dec_route_plan_nu_m, true) \
                                   DEC_ROUTE_PLAN_NU_KERNEL(M_, dec_route_plan_nus_m, false) \
                                   DEC_ROUTE_PLAN_RMS_KERNEL(M_)
DEC_ROUTE_PLAN_NU_BOTH(1)
DEC_ROUTE_PLAN_NU_BOTH(2)
DEC_ROUTE_PLAN_NU_BOTH(3)
DEC_ROUTE_PLAN_NU_BOTH(4)
DEC_ROUTE_PLAN_NU_BOTH(5)
DEC_ROUTE_PLAN_NU_BOTH(6)
DEC_ROUTE_PLAN_NU_BOTH(7)
DEC_ROUTE_PLAN_NU_BOTH(8)

// NVFP4 gate+up + SoftcappedSwiGLU. Grid = (inter/8, M*top_k), TG = 128.
// TG y serves groups[y] (one distinct expert, all tokens routed to it).
template <uint MAXT>
static inline void dec_moe_nvfp4_gate_up_impl(
    device const float* h_norm, device const DecMoeGroup* groups,
    device const uchar* gw_base, device const uchar* gs_base, device const uchar* gws2_base,
    device const uchar* uw_base, device const uchar* us_base, device const uchar* uws2_base,
    device float* act_buf, constant InkMoeParams& p,
    uint sgid_in_tg, uint lane, uint2 tgid, uint nsg
) {
    device const DecMoeGroup& grp = groups[tgid.y];
    uint n = grp.n;
    if (n == 0u) return;
    uint e = grp.e;

    uint sub_id = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = (tgid.x * nsg + sgid_in_tg) * 2u + sub_id;
    if (row >= p.inter_dim) return;

    uint k16_count = p.hidden_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.hidden_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;

    float g_ws2 = read_f32_unaligned(gws2_base + p.gate_ws2_off + uint64_t(e) * 4ULL) * 4194304.0f;
    float u_ws2 = read_f32_unaligned(uws2_base + p.up_ws2_off + uint64_t(e) * 4ULL) * 4194304.0f;
    device const uchar* gw = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* gs = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    device const uchar* uw = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* us = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    uint slot[MAXT];
    device const float* xr[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        slot[i] = (i < n) ? grp.slot[i] : 0u;
        xr[i] = h_norm + uint64_t(slot[i] / p.top_k) * p.hidden_dim;
    }

    float g_acc[MAXT];
    float u_acc[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) { g_acc[i] = 0.0f; u_acc[i] = 0.0f; }

    for (uint k16 = sub_lane; k16 < k16_count; k16 += 16u) {
        uint elem = k16 << 4;
        uint2 g2 = read_u32x2_unaligned(gw + uint64_t(k16) * 8ULL);
        uint2 u2 = read_u32x2_unaligned(uw + uint64_t(k16) * 8ULL);
        // exact: e2m1 raw = e2m1 * 2^-14, e4m3 raw = e4m3 * 2^-8; 2^22 folded into ws2
        float gsc = dec_e4m3_raw(gs[k16]);
        float usc = dec_e4m3_raw(us[k16]);
        float4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
        dec_e2m1x8(g2.x, gw0, gw1);
        dec_e2m1x8(g2.y, gw2, gw3);
        dec_e2m1x8(u2.x, uw0, uw1);
        dec_e2m1x8(u2.y, uw2, uw3);
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) {
            if (i < n) {
                device const float4* xp = (device const float4*)(xr[i] + elem);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                g_acc[i] += (dot(gw0, x0) + dot(gw1, x1) + dot(gw2, x2) + dot(gw3, x3)) * gsc;
                u_acc[i] += (dot(uw0, x0) + dot(uw1, x1) + dot(uw2, x2) + dot(uw3, x3)) * usc;
            }
        }
    }

    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        if (i < n) {
            float ga = g_acc[i];
            float ua = u_acc[i];
            ga += simd_shuffle_xor(ga, 8);
            ga += simd_shuffle_xor(ga, 4);
            ga += simd_shuffle_xor(ga, 2);
            ga += simd_shuffle_xor(ga, 1);
            ua += simd_shuffle_xor(ua, 8);
            ua += simd_shuffle_xor(ua, 4);
            ua += simd_shuffle_xor(ua, 2);
            ua += simd_shuffle_xor(ua, 1);
            if (sub_lane == 0u) {
                float g = ga * g_ws2;
                float u = ua * u_ws2;
                act_buf[uint64_t(slot[i]) * p.inter_dim + row] =
                    softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
            }
        }
    }
}

// NVFP4 down. Grid = (D/16, M*top_k), TG = 128 (8 lanes/row, 16 rows/TG).
template <uint MAXT>
static inline void dec_moe_nvfp4_down_impl(
    device const float* act_buf, device const DecMoeGroup* groups, device const float* top_weights,
    device const uchar* dw_base, device const uchar* ds_base, device const uchar* dws2_base,
    device float* expert_out, constant InkMoeParams& p,
    uint sgid_in_tg, uint lane, uint2 tgid, uint nsg
) {
    device const DecMoeGroup& grp = groups[tgid.y];
    uint n = grp.n;
    if (n == 0u) return;
    uint e = grp.e;

    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = (tgid.x * nsg + sgid_in_tg) * 4u + sub_id;
    if (row >= p.hidden_dim) return;

    uint k16_count = p.inter_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.inter_dim >> 1);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 4);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    float d_ws2 = read_f32_unaligned(dws2_base + p.down_ws2_off + uint64_t(e) * 4ULL) * 4194304.0f;
    device const uchar* dw = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* ds = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    uint slot[MAXT];
    device const float* xr[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        slot[i] = (i < n) ? grp.slot[i] : 0u;
        xr[i] = act_buf + uint64_t(slot[i]) * p.inter_dim;
    }

    float acc[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) acc[i] = 0.0f;

    for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
        uint elem = k16 << 4;
        uint2 d2 = read_u32x2_unaligned(dw + uint64_t(k16) * 8ULL);
        float dsc = dec_e4m3_raw(ds[k16]);
        float4 w0, w1, w2, w3;
        dec_e2m1x8(d2.x, w0, w1);
        dec_e2m1x8(d2.y, w2, w3);
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) {
            if (i < n) {
                device const float4* xp = (device const float4*)(xr[i] + elem);
                acc[i] += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
        }
    }

    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        if (i < n) {
            float a = acc[i];
            a += simd_shuffle_xor(a, 4);
            a += simd_shuffle_xor(a, 2);
            a += simd_shuffle_xor(a, 1);
            if (sub_lane == 0u) {
                expert_out[uint64_t(slot[i]) * p.hidden_dim + row] = a * d_ws2 * top_weights[slot[i]];
            }
        }
    }
}

// MXFP8 gate+up. Grid = (inter/16, M*top_k), TG = 128 (8 lanes/row, 16 rows/TG).
template <uint MAXT>
static inline void dec_moe_mxfp8_gate_up_impl(
    device const float* h_norm, device const DecMoeGroup* groups,
    device const uchar* gw_base, device const uchar* gs_base,
    device const uchar* uw_base, device const uchar* us_base,
    device float* act_buf, constant InkMoeParams& p,
    uint sgid_in_tg, uint lane, uint2 tgid, uint nsg
) {
    device const DecMoeGroup& grp = groups[tgid.y];
    uint n = grp.n;
    if (n == 0u) return;
    uint e = grp.e;

    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = (tgid.x * nsg + sgid_in_tg) * 4u + sub_id;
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

    uint slot[MAXT];
    device const float* xr[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        slot[i] = (i < n) ? grp.slot[i] : 0u;
        xr[i] = h_norm + uint64_t(slot[i] / p.top_k) * p.hidden_dim;
    }

    float g_acc[MAXT];
    float u_acc[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) { g_acc[i] = 0.0f; u_acc[i] = 0.0f; }

    for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
        uint elem = k16 << 4;
        uint g = k16 >> 1;
        uint4 g4 = read_u32x4_unaligned(gw + elem);
        uint4 u4 = read_u32x4_unaligned(uw + elem);
        float gsc = ue8m0_to_f32(gs[g]) * 256.0f;
        float usc = ue8m0_to_f32(us[g]) * 256.0f;
        float4 gf0 = dec_e4m3x4(g4.x), gf1 = dec_e4m3x4(g4.y);
        float4 gf2 = dec_e4m3x4(g4.z), gf3 = dec_e4m3x4(g4.w);
        float4 uf0 = dec_e4m3x4(u4.x), uf1 = dec_e4m3x4(u4.y);
        float4 uf2 = dec_e4m3x4(u4.z), uf3 = dec_e4m3x4(u4.w);
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) {
            if (i < n) {
                device const float4* xp = (device const float4*)(xr[i] + elem);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                g_acc[i] += (dot(gf0, x0) + dot(gf1, x1) + dot(gf2, x2) + dot(gf3, x3)) * gsc;
                u_acc[i] += (dot(uf0, x0) + dot(uf1, x1) + dot(uf2, x2) + dot(uf3, x3)) * usc;
            }
        }
    }

    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        if (i < n) {
            float ga = g_acc[i];
            float ua = u_acc[i];
            ga += simd_shuffle_xor(ga, 4);
            ga += simd_shuffle_xor(ga, 2);
            ga += simd_shuffle_xor(ga, 1);
            ua += simd_shuffle_xor(ua, 4);
            ua += simd_shuffle_xor(ua, 2);
            ua += simd_shuffle_xor(ua, 1);
            if (sub_lane == 0u) {
                act_buf[uint64_t(slot[i]) * p.inter_dim + row] =
                    softcap_f32(ga, p.gate_softcap) * sigmoid_f32(ga) * softcap_f32(ua, p.up_softcap);
            }
        }
    }
}

// MXFP8 down. Grid = (D/16, M*top_k), TG = 128 (8 lanes/row, 16 rows/TG).
template <uint MAXT>
static inline void dec_moe_mxfp8_down_impl(
    device const float* act_buf, device const DecMoeGroup* groups, device const float* top_weights,
    device const uchar* dw_base, device const uchar* ds_base,
    device float* expert_out, constant InkMoeParams& p,
    uint sgid_in_tg, uint lane, uint2 tgid, uint nsg
) {
    device const DecMoeGroup& grp = groups[tgid.y];
    uint n = grp.n;
    if (n == 0u) return;
    uint e = grp.e;

    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = (tgid.x * nsg + sgid_in_tg) * 4u + sub_id;
    if (row >= p.hidden_dim) return;

    uint k16_count = p.inter_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.inter_dim);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;

    device const uchar* dw = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
    device const uchar* ds = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;

    uint slot[MAXT];
    device const float* xr[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        slot[i] = (i < n) ? grp.slot[i] : 0u;
        xr[i] = act_buf + uint64_t(slot[i]) * p.inter_dim;
    }

    float acc[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) acc[i] = 0.0f;

    for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
        uint elem = k16 << 4;
        uint g = k16 >> 1;
        uint4 d4 = read_u32x4_unaligned(dw + elem);
        float dsc = ue8m0_to_f32(ds[g]) * 256.0f;
        float4 w0 = dec_e4m3x4(d4.x), w1 = dec_e4m3x4(d4.y);
        float4 w2 = dec_e4m3x4(d4.z), w3 = dec_e4m3x4(d4.w);
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) {
            if (i < n) {
                device const float4* xp = (device const float4*)(xr[i] + elem);
                acc[i] += (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])) * dsc;
            }
        }
    }

    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        if (i < n) {
            float a = acc[i];
            a += simd_shuffle_xor(a, 4);
            a += simd_shuffle_xor(a, 2);
            a += simd_shuffle_xor(a, 1);
            if (sub_lane == 0u) {
                expert_out[uint64_t(slot[i]) * p.hidden_dim + row] = a * top_weights[slot[i]];
            }
        }
    }
}

#define DEC_MOE_KERNELS(T_)                                                                       \
kernel void dec_moe_nvfp4_gate_up_t##T_##_f32(                                                    \
    device const float* h_norm [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],     \
    device const uchar* gw_base [[buffer(2)]], device const uchar* gs_base [[buffer(3)]],         \
    device const uchar* gws2_base [[buffer(4)]], device const uchar* uw_base [[buffer(5)]],       \
    device const uchar* us_base [[buffer(6)]], device const uchar* uws2_base [[buffer(7)]],       \
    device float* act_buf [[buffer(8)]], constant InkMoeParams& p [[buffer(9)]],                  \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],  \
    uint2 tgid [[threadgroup_position_in_grid]], uint nsg [[simdgroups_per_threadgroup]]) {       \
    dec_moe_nvfp4_gate_up_impl<T_>(h_norm, groups, gw_base, gs_base, gws2_base, uw_base, us_base, \
                                   uws2_base, act_buf, p, sgid_in_tg, lane, tgid, nsg);           \
}                                                                                                 \
kernel void dec_moe_nvfp4_down_t##T_##_f32(                                                       \
    device const float* act_buf [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],    \
    device const float* top_weights [[buffer(2)]], device const uchar* dw_base [[buffer(3)]],     \
    device const uchar* ds_base [[buffer(4)]], device const uchar* dws2_base [[buffer(5)]],       \
    device float* expert_out [[buffer(6)]], constant InkMoeParams& p [[buffer(7)]],               \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],  \
    uint2 tgid [[threadgroup_position_in_grid]], uint nsg [[simdgroups_per_threadgroup]]) {       \
    dec_moe_nvfp4_down_impl<T_>(act_buf, groups, top_weights, dw_base, ds_base, dws2_base,        \
                                expert_out, p, sgid_in_tg, lane, tgid, nsg);                      \
}                                                                                                 \
kernel void dec_moe_mxfp8_gate_up_t##T_##_f32(                                                    \
    device const float* h_norm [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],     \
    device const uchar* gw_base [[buffer(2)]], device const uchar* gs_base [[buffer(3)]],         \
    device const uchar* uw_base [[buffer(4)]], device const uchar* us_base [[buffer(5)]],         \
    device float* act_buf [[buffer(6)]], constant InkMoeParams& p [[buffer(7)]],                  \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],  \
    uint2 tgid [[threadgroup_position_in_grid]], uint nsg [[simdgroups_per_threadgroup]]) {       \
    dec_moe_mxfp8_gate_up_impl<T_>(h_norm, groups, gw_base, gs_base, uw_base, us_base, act_buf,   \
                                   p, sgid_in_tg, lane, tgid, nsg);                               \
}                                                                                                 \
kernel void dec_moe_mxfp8_down_t##T_##_f32(                                                       \
    device const float* act_buf [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],    \
    device const float* top_weights [[buffer(2)]], device const uchar* dw_base [[buffer(3)]],     \
    device const uchar* ds_base [[buffer(4)]], device float* expert_out [[buffer(5)]],            \
    constant InkMoeParams& p [[buffer(6)]],                                                       \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],  \
    uint2 tgid [[threadgroup_position_in_grid]], uint nsg [[simdgroups_per_threadgroup]]) {       \
    dec_moe_mxfp8_down_impl<T_>(act_buf, groups, top_weights, dw_base, ds_base, expert_out, p,    \
                                sgid_in_tg, lane, tgid, nsg);                                     \
}
DEC_MOE_KERNELS(1)
DEC_MOE_KERNELS(2)
DEC_MOE_KERNELS(3)
DEC_MOE_KERNELS(4)
DEC_MOE_KERNELS(5)
DEC_MOE_KERNELS(6)
DEC_MOE_KERNELS(7)
DEC_MOE_KERNELS(8)

// Sum the top_k expert outputs per token (slot order), static mlp_sconv over the
// M rows, ring push, residual add. One thread per channel.
kernel void dec_moe_reduce_sconv_f32(
    device const float*      expert_out [[buffer(0)]], // [M * top_k, D]
    device const uchar*      sw_base    [[buffer(1)]], // BF16 [D, 4, 1]
    device float*            ring_io    [[buffer(2)]], // [ring_cap, D]
    device float*            out        [[buffer(3)]], // [M, D]
    device const float*      res_in     [[buffer(4)]], // [M, D]
    constant InkMoeParams&   mp         [[buffer(5)]],
    constant InkSconvParams& sp         [[buffer(6)]],
    uint  c                             [[thread_position_in_grid]]
) {
    if (c >= mp.hidden_dim) return;
    uint mask = sp.ring_cap - 1u;
    uint2 wb = read_u32x2_unaligned(sw_base + sp.w_offset + uint64_t(c) * 8ULL);
    float4 w = float4(as_type<bfloat4>(wb));
    float h0 = ring_io[uint64_t((sp.ring_pos - 3u) & mask) * sp.D + c];
    float h1 = ring_io[uint64_t((sp.ring_pos - 2u) & mask) * sp.D + c];
    float h2 = ring_io[uint64_t((sp.ring_pos - 1u) & mask) * sp.D + c];
    for (uint t = 0; t < sp.M; ++t) {
        float u3 = 0.0f;
        uint64_t base = uint64_t(t) * mp.top_k * mp.hidden_dim + c;
        for (uint k = 0; k < mp.top_k; ++k) {
            u3 += expert_out[base + uint64_t(k) * mp.hidden_dim];
        }
        if ((sp.update_state & 1u) != 0u) {
            ring_io[uint64_t((sp.ring_pos + t) & mask) * sp.D + c] = u3;
        }
        float val = dec_mlp_sconv_val(w, h0, h1, h2, u3);
        uint64_t idx = uint64_t(t) * sp.D + c;
        if ((sp.update_state & 2u) != 0u) {
            val += res_in[idx];
        }
        out[idx] = val;
        h0 = h1;
        h1 = h2;
        h2 = u3;
    }
}

// -----------------------------------------------------------------------------
// MessageController stage 1 for up to 3 controllers x M rows:
// hidden[(j*M + m)*rank + r] = inv_rms(x)*dot(Wd[r,:D], x) + inv_rms(msg)*dot(Wd[r,D:], msg)
// Grid = (rank, count, M), TG = 32. Stage 2 is controller_apply_3_f32 (already per-row).
// -----------------------------------------------------------------------------
kernel void dec_ctrl_rms_down_f32(
    device float*            hidden3 [[buffer(0)]],
    constant InkCtrl3Params& p       [[buffer(1)]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint3 tgid                       [[threadgroup_position_in_grid]]
) {
    uint r = tgid.x;
    uint j = tgid.y;
    uint m = tgid.z;
    if (r >= p.rank || j >= 3u || m >= p.M) return;

    uint k8_count = p.D >> 3;
    uint64_t row_bytes = uint64_t(p.D * 2u) * 2ULL;
    device const float* x = (device const float*)(p.x_addrs[j]) + uint64_t(m) * p.D;
    device const float* msg = (device const float*)(p.msg_addrs[j]) + uint64_t(m) * p.D;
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
        hidden3[(uint64_t(j) * p.M + m) * p.rank + r] = inv_x * tot_dx + inv_m * tot_dm;
    }
}

// -----------------------------------------------------------------------------
// GQA split-KV decode attention with a position-only split rule: the number of
// splits for a query row depends only on that row's own valid length, so a row
// is reduced identically whether it is decoded alone or inside a verify batch.
// Grid = (max_splits_over_rows, n_kv, M), TG = 128. Reduce: attn_decode_gqa_reduce_f32.
// -----------------------------------------------------------------------------
static inline float4 dec_load_kv_vec4(device const void* base, uint64_t elem_off, uint kv_is_fp8) {
    if (kv_is_fp8 != 0u) {
        uchar4 c = *(device const uchar4*)((device const uchar*)base + elem_off);
        return float4(e4m3fn_to_f32(c.x), e4m3fn_to_f32(c.y), e4m3fn_to_f32(c.z), e4m3fn_to_f32(c.w));
    }
    bfloat4 b = *(device const bfloat4*)((device const bfloat*)base + elem_off);
    return float4(b);
}

kernel void dec_attn_split_f32(
    device const float*          Q           [[buffer(0)]],
    device const float*          R           [[buffer(1)]],
    device const uchar*          rel_proj_b  [[buffer(2)]],
    device const void*           swa_k       [[buffer(3)]],
    device const void*           swa_v       [[buffer(4)]],
    device const InkKvPageEntry* page_table  [[buffer(5)]],
    device float*                split_m     [[buffer(6)]],
    device float*                split_l     [[buffer(7)]],
    device float*                split_o     [[buffer(8)]],
    constant InkAttnParams&      p           [[buffer(9)]],
    constant uint64_t&           rel_off     [[buffer(10)]],
    constant uint&               num_splits  [[buffer(11)]],
    constant InkDecAttnSplit&    sr          [[buffer(12)]],
    uint  tid                                [[thread_index_in_threadgroup]],
    uint  sgid                               [[simdgroup_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]],
    uint3 tgid                               [[threadgroup_position_in_grid]]
) {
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

    uint gran = (valid_len <= sr.short_len) ? sr.gran_short : sr.gran_long;
    uint ns_row = clamp((valid_len + gran - 1u) / gran, 1u, sr.max_splits);
    uint chunk = (valid_len + ns_row - 1u) / ns_row;
    uint s_beg = k_start + split_idx * chunk;
    uint s_end = min(k_end, s_beg + chunk);

    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint qh_base = kv_h * gqa;
    uint64_t m_qh_base = uint64_t(m) * p.num_q_heads;

    if (split_idx >= ns_row || s_beg >= s_end) {
        if (tid < gqa) {
            uint qh = m_qh_base + qh_base + tid;
            split_m[uint64_t(qh) * num_splits + split_idx] = -INFINITY;
            split_l[uint64_t(qh) * num_splits + split_idx] = 0.0f;
        }
        return;
    }

    uint d4 = lane * 4u;
    float4 q_reg[3];
    float4 o_reg[3];
    float  m_reg[3];
    float  l_reg[3];
    float  r_reg[3];
    for (uint g = 0; g < gqa; ++g) {
        q_reg[g] = *(device const float4*)(Q + uint64_t(m_qh_base + qh_base + g) * p.head_dim + d4);
        o_reg[g] = float4(0.0f);
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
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
            uint slot = t & (p.kv_page_tokens - 1u);
            k_base = swa_k;
            v_base = swa_v;
            elem_off = (uint64_t(slot) * p.num_kv_heads + kv_h) * p.head_dim + d4;
        }

        float4 k_vec = dec_load_kv_vec4(k_base, elem_off, p.kv_is_fp8);
        float4 v_vec = dec_load_kv_vec4(v_base, elem_off, p.kv_is_fp8);

        uint dist = pos_q - t;
        float rel_w = 0.0f;
        if (dist < p.rel_extent && lane < p.d_rel) {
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

    if (sgid < gqa) {
        uint g = sgid;
        uint64_t mqh = m_qh_base + qh_base + g;
        float mg = -INFINITY;
        for (uint s = 0; s < 4u; ++s) mg = max(mg, tg_m[g][s]);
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

// Split merge + sink + sigmoid output gate (same as attn_decode_gqa_reduce_f32, compiled
// under this file's math mode so the full decode attention path shares one FP regime).
kernel void dec_attn_reduce_f32(
    device const float*     split_m    [[buffer(0)]],
    device const float*     split_l    [[buffer(1)]],
    device const float*     split_o    [[buffer(2)]],
    device const float*     sink       [[buffer(3)]],
    device const float*     gate       [[buffer(4)]],
    device float*           out        [[buffer(5)]],
    constant InkAttnParams& p          [[buffer(6)]],
    constant uint&          num_splits [[buffer(7)]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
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
    float lg = exp(s_logit - mg);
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
// v2 MoE expert kernels: 16-byte weight loads + LUT-free dequantization.
//  - E2M1 nibble n -> half bits ((n&7)<<9 | (n&8)<<12) == e2m1(n) * 2^-14 (exact)
//  - E4M3 byte  b -> half bits ((b&0x7F)<<7 | (b&0x80)<<8) == e4m3(b) * 2^-8 (exact)
// The 2^14 / 2^8 factors are folded into the per-group scale (powers of two, exact).
// =============================================================================


// =============================================================================
// MMA-fragment MLX-8 projections for M = 1..8 (same work for every M: tokens are the
// 8 columns of the simdgroup matrix, padded with zeros). C'[n, t] depends only on row n
// of W and column t of X, so every row is bit-identical for any M.
// K-permutation inside each 64-group: logical col c of k-step s -> k = 16*(c/2) + 2*s + (c%2).
// TG = 4 SGs (split-K over groups), 8 output rows per TG.
// =============================================================================
static inline void dec_mma_mlx8_tile(
    device const uchar* w_ptr, device const uchar* s_ptr, device const uchar* b_ptr,
    device const float* x, uint N, uint K, uint M, uint n0, uint sgid, uint lane,
    threadgroup float (&red)[4][8][8]
) {
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    uint n_groups = K >> 6;
    uint64_t sb_row = uint64_t(n_groups) * 2ULL;
    uint row = min(n0 + fm, N - 1u);
    device const uchar* w_row = w_ptr + uint64_t(row) * uint64_t(K);
    device const uchar* s_row = s_ptr + uint64_t(row) * sb_row;
    device const uchar* b_row = b_ptr + uint64_t(row) * sb_row;
    bool t0_ok = (fn < M);
    bool t1_ok = (fn + 1u < M);
    device const float* x0p = x + uint64_t(t0_ok ? fn : 0u) * K;
    device const float* x1p = x + uint64_t(t1_ok ? fn + 1u : 0u) * K;
    const uint xbase = 16u * (fm >> 1);
    const bool odd = (fm & 1u) != 0u;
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
        // x values for this lane: k0 + xbase + {0, 2, ..., 14} + parity -> 4 float4 loads per token
        float xa[8], xb[8];
        {
            device const float4* p0 = (device const float4*)(x0p + k0 + xbase);
            device const float4* p1 = (device const float4*)(x1p + k0 + xbase);
            #pragma unroll
            for (uint v = 0; v < 4u; ++v) {
                float4 a4 = t0_ok ? p0[v] : float4(0.0f);
                float4 b4 = t1_ok ? p1[v] : float4(0.0f);
                xa[2u * v]      = odd ? a4.y : a4.x;
                xa[2u * v + 1u] = odd ? a4.w : a4.z;
                xb[2u * v]      = odd ? b4.y : b4.x;
                xb[2u * v + 1u] = odd ? b4.w : b4.z;
            }
        }
        #pragma unroll
        for (uint s = 0; s < 8u; ++s) {
            simdgroup_float8x8 a;
            a.thread_elements()[0] = wv[2u * s];
            a.thread_elements()[1] = wv[2u * s + 1u];
            simdgroup_float8x8 bm;
            bm.thread_elements()[0] = xa[s];
            bm.thread_elements()[1] = xb[s];
            simdgroup_multiply_accumulate(acc, a, bm, acc);
        }
    }
    red[sgid][fm][fn] = acc.thread_elements()[0];
    red[sgid][fm][fn + 1u] = acc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Multi-item projection batch (grid = sum over items of ceil(N/8) TGs of 128 threads).
kernel void dec_mma_proj_f32(
    constant InkDecProjParams& bp [[buffer(0)]],
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint tgid                     [[threadgroup_position_in_grid]]
) {
    uint item_idx = bp.count;
    for (uint i = 0u; i < bp.count; ++i) {
        if (tgid < bp.items[i].tg_end) { item_idx = i; break; }
    }
    if (item_idx >= bp.count) return;
    constant InkMlx8ProjItem& it = bp.items[item_idx];
    uint n0 = (tgid - it.tg_start) * 8u;
    if (n0 >= it.N) return;
    threadgroup float red[4][8][8];
    dec_mma_mlx8_tile((device const uchar*)(it.w_addr), (device const uchar*)(it.s_addr),
                      (device const uchar*)(it.b_addr), (device const float*)(it.x_addr),
                      it.N, bp.K, bp.M, n0, sgid, lane, red);
    // 64 outputs -> threads 0..63 of the TG
    uint tid = sgid * 32u + lane;
    if (tid < 64u) {
        uint r = tid >> 3, t = tid & 7u;
        uint n = n0 + r;
        if (t < bp.M && n < it.N) {
            float v = (red[0][r][t] + red[1][r][t]) + (red[2][r][t] + red[3][r][t]);
            ((device float*)(it.y_addr))[uint64_t(t) * it.N + n] = v;
        }
    }
}

// o_proj via MMA + static attn_sconv over the M rows + ring push + residual + optional block copy.
kernel void dec_mma_o_sconv_f32(
    device const uchar* w_base       [[buffer(0)]],
    device const uchar* s_base       [[buffer(1)]],
    device const uchar* b_base       [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    device const uchar* sw_base      [[buffer(4)]],
    device float*       ring_io      [[buffer(5)]],
    device float*       out          [[buffer(6)]],
    device const float* res_in       [[buffer(7)]],
    device float*       blk_out      [[buffer(8)]],
    constant InkGemvParams& gp       [[buffer(9)]],
    constant InkSconvParams& sp      [[buffer(10)]],
    constant uint&      copy_blk     [[buffer(11)]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  tgid                       [[threadgroup_position_in_grid]]
) {
    uint n0 = tgid * 8u;
    if (n0 >= gp.N) return;
    threadgroup float red[4][8][8];
    dec_mma_mlx8_tile(w_base + gp.w_offset, s_base + gp.s_offset, b_base + gp.b_offset,
                      x, gp.N, gp.K, sp.M, n0, sgid, lane, red);
    if (sgid != 0u || lane >= 8u) return;
    uint row = n0 + lane;
    if (row >= gp.N) return;
    uint mask = sp.ring_cap - 1u;
    uint2 wb = read_u32x2_unaligned(sw_base + sp.w_offset + uint64_t(row) * 8ULL);
    float4 w = float4(as_type<bfloat4>(wb));
    float h0 = ring_io[uint64_t((sp.ring_pos - 3u) & mask) * sp.D + row];
    float h1 = ring_io[uint64_t((sp.ring_pos - 2u) & mask) * sp.D + row];
    float h2 = ring_io[uint64_t((sp.ring_pos - 1u) & mask) * sp.D + row];
    for (uint t = 0; t < sp.M; ++t) {
        float u3 = (red[0][lane][t] + red[1][lane][t]) + (red[2][lane][t] + red[3][lane][t]);
        float val = (w.x * h0 + w.y * h1 + w.z * h2 + w.w * u3 + u3) * 0.44721359549995793f;
        if ((sp.update_state & 1u) != 0u) {
            ring_io[uint64_t((sp.ring_pos + t) & mask) * sp.D + row] = u3;
        }
        uint64_t idx = uint64_t(t) * sp.D + row;
        if ((sp.update_state & 2u) != 0u) val += res_in[idx];
        if (copy_blk != 0u) blk_out[idx] = res_in[idx];
        out[idx] = val;
        h0 = h1; h1 = h2; h2 = u3;
    }
}




// =============================================================================
// Fused expert down + slot-reduce + mlp_sconv + ring + residual ("_fr").
// Same per-(slot,row) down arithmetic as dec_moe_*_down_t{M}; the LAST threadgroup to finish a
// 16-channel tile (device atomic counter, device-scope fences) runs exactly the
// dec_moe_reduce_sconv_f32 arithmetic for those channels. Removes one dispatch + barrier per visit.
// =============================================================================
static inline void dec_moe_tile_reduce_tail(
    device const float* expert_out, device atomic_uint* tile_ctr, uint n_tg_in_tile,
    device const uchar* sw_base, device float* ring_io, device float* out, device const float* res_in,
    constant InkMoeParams& mp, constant InkSconvParams& sp,
    uint row_base, uint rows, uint tid, threadgroup uint& is_last
) {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint prev = atomic_fetch_add_explicit(tile_ctr, 1u, memory_order_relaxed);
        is_last = (prev == n_tg_in_tile - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) atomic_store_explicit(tile_ctr, 0u, memory_order_relaxed);
    if (tid >= rows) return;
    uint c = row_base + tid;
    if (c >= mp.hidden_dim) return;
    DEC_TAILQ const float* eo = (DEC_TAILQ const float*)expert_out;
    uint mask = sp.ring_cap - 1u;
    uint2 wb = read_u32x2_unaligned(sw_base + sp.w_offset + uint64_t(c) * 8ULL);
    float4 w = float4(as_type<bfloat4>(wb));
    float h0 = ring_io[uint64_t((sp.ring_pos - 3u) & mask) * sp.D + c];
    float h1 = ring_io[uint64_t((sp.ring_pos - 2u) & mask) * sp.D + c];
    float h2 = ring_io[uint64_t((sp.ring_pos - 1u) & mask) * sp.D + c];
    for (uint t = 0; t < sp.M; ++t) {
        float u3 = 0.0f;
        uint64_t base = uint64_t(t) * mp.top_k * mp.hidden_dim + c;
        for (uint k = 0; k < mp.top_k; ++k) {
            u3 += eo[base + uint64_t(k) * mp.hidden_dim];
        }
        if ((sp.update_state & 1u) != 0u) {
            ring_io[uint64_t((sp.ring_pos + t) & mask) * sp.D + c] = u3;
        }
        float val = dec_mlp_sconv_val(w, h0, h1, h2, u3);
        uint64_t idx = uint64_t(t) * sp.D + c;
        if ((sp.update_state & 2u) != 0u) {
            val += res_in[idx];
        }
        out[idx] = val;
        h0 = h1;
        h1 = h2;
        h2 = u3;
    }
}

#define DEC_MOE_FR_KERNELS(T_)                                                                     \
kernel void dec_moe_nvfp4_down_fr_t##T_##_f32(                                                     \
    device const float* act_buf [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],     \
    device const float* top_weights [[buffer(2)]], device const uchar* dw_base [[buffer(3)]],      \
    device const uchar* ds_base [[buffer(4)]], device const uchar* dws2_base [[buffer(5)]],        \
    device float* expert_out [[buffer(6)]], constant InkMoeParams& p [[buffer(7)]],                \
    device atomic_uint* tile_ctr [[buffer(8)]], device const uchar* sw_base [[buffer(9)]],         \
    device float* ring_io [[buffer(10)]], device float* out [[buffer(11)]],                        \
    device const float* res_in [[buffer(12)]], constant InkSconvParams& sp [[buffer(13)]],        \
    uint tid [[thread_index_in_threadgroup]],                                                      \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],   \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],             \
    uint nsg [[simdgroups_per_threadgroup]]) {                                                     \
    threadgroup uint is_last;                                                                      \
    if (groups[tgid.y].n != 0u) {                                                                  \
        dec_moe_nvfp4_down_impl<T_>(act_buf, groups, top_weights, dw_base, ds_base, dws2_base,     \
                                    expert_out, p, sgid_in_tg, lane, tgid, nsg);                   \
    }                                                                                              \
    dec_moe_tile_reduce_tail(expert_out, tile_ctr + tgid.x, ntg.y, sw_base, ring_io, out, res_in, \
                             p, sp, tgid.x * 4u * nsg, 4u * nsg, tid, is_last);                    \
}                                                                                                  \
kernel void dec_moe_mxfp8_down_fr_t##T_##_f32(                                                     \
    device const float* act_buf [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],     \
    device const float* top_weights [[buffer(2)]], device const uchar* dw_base [[buffer(3)]],      \
    device const uchar* ds_base [[buffer(4)]], device const uchar* dws2_base [[buffer(5)]],        \
    device float* expert_out [[buffer(6)]], constant InkMoeParams& p [[buffer(7)]],                \
    device atomic_uint* tile_ctr [[buffer(8)]], device const uchar* sw_base [[buffer(9)]],         \
    device float* ring_io [[buffer(10)]], device float* out [[buffer(11)]],                        \
    device const float* res_in [[buffer(12)]], constant InkSconvParams& sp [[buffer(13)]],        \
    uint tid [[thread_index_in_threadgroup]],                                                      \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],   \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],             \
    uint nsg [[simdgroups_per_threadgroup]]) {                                                     \
    threadgroup uint is_last;                                                                      \
    if (groups[tgid.y].n != 0u) {                                                                  \
        dec_moe_mxfp8_down_impl<T_>(act_buf, groups, top_weights, dw_base, ds_base,                \
                                    expert_out, p, sgid_in_tg, lane, tgid, nsg);                   \
    }                                                                                              \
    dec_moe_tile_reduce_tail(expert_out, tile_ctr + tgid.x, ntg.y, sw_base, ring_io, out, res_in, \
                             p, sp, tgid.x * 4u * nsg, 4u * nsg, tid, is_last);                    \
}
DEC_MOE_FR_KERNELS(1)
DEC_MOE_FR_KERNELS(2)
DEC_MOE_FR_KERNELS(3)
DEC_MOE_FR_KERNELS(4)
DEC_MOE_FR_KERNELS(5)
DEC_MOE_FR_KERNELS(6)
DEC_MOE_FR_KERNELS(7)
DEC_MOE_FR_KERNELS(8)

// =============================================================================
// Expert kernel family "moev" (decode, M <= 8):
//   dec_moev_{nvfp4,mxfp8}_gate_up_t{T}_r1_w{W}_f{F}_f32, dec_moev_{nvfp4,mxfp8}_down_fr_t{T}_r1_w0_f{F}_f32
// Same per-(slot,row) arithmetic as dec_moe_* (W = 0): bitwise identical outputs (test_moev_experts).
// Default engine path (src/engine.mm moe_v/moe_vf/moe_nu): dec_route_plan_nu (legacy group layout,
// O(1)-per-slot grouping, publishes #distinct) -> gate_up T=M F=17 -> down_fr T=M F=25 (expect_mode 1).
//  F bits (never change a row's arithmetic):
//   EV_A4 (1): 4-byte-aligned vector loads + funnel shift; the extra word comes from lane+1 via
//          simd_shuffle_down (the last lane of a window, or a lane whose neighbour is past the end,
//          loads it itself). Harness (us/dispatch, M=1, mis 10): NVFP4 down 40.1 -> 37.5, MXFP8 down
//          56.0 -> 55.0; M=4 MXFP8 down 149 -> 125. gate_up: neutral (its misalignment cost is not
//          in the load instructions; 256 B-window remaps measured neutral to worse, see below).
//   EV_PT (8): down_fr last-TG tail spread over all (row, token) pairs of the TG (u3 via TG memory)
//          instead of 4*nsg threads looping over tokens: -4..-5 us per down at M = 4.
//   EV_SW (16): per-TG switch to the smallest specialization T' in {1, 2, 4, T} with n <= T' (one
//          pipeline): most groups have n = 1..2, and the T = M unrolled/predicated slot loop cost them
//          up to 1.5x at M = 8 (harness M=8 plan: NVFP4 gu 269 -> 241, down 195 -> 186 us).
//  gate_up `gctl` [[buffer(10)]] = (gbase = first group index, 0); down_fr `gctl` [[buffer(14)]] =
//  (gbase, expect_mode) and `ctl` [[buffer(15)]]: with expect_mode = 1 the last-TG counter of a tile
//  expects ctl[EV_CTL_NU] (= #distinct experts) arrivals and TGs of empty groups exit before it
//  (plans: dec_route_plan_nu / _bk); expect_mode = 0: grid.y arrivals (any legacy-layout plan).
//  Optional BUCKETED layout (INK_MOE_BK=1; measured +0.4..+1.0 ms slower at M >= 3 in the engine, kept
//  switchable): dec_route_plan_bk places distinct experts by routed-token count n into bucket b (n = 1 |
//  2 | 3-4 | 5-8 -> region b * 64) and each bucket runs a T = 1/2/4/8 kernel by indirect dispatch.
//  W (MXFP8 gate_up only; changes that kernel's reduction tree, so one W per run for every M):
//   W = 0: 8 lanes x 16 B per row (legacy); W = 1: 16 lanes x 16 B (256 B windows): engine-neutral.
//  R (rows per lane group, x loads shared across R rows): R = 2 measured 1.1-1.9x slower (registers);
//   only R = 1 is instantiated.
// =============================================================================
#define EV_A4 1u
#define EV_PT 8u
#define EV_SW 16u         // per-TG switch to the smallest T >= n (one pipeline; register budget of T = MAXT)
#define EV_NB 4u          // buckets
#define EV_GREG 64u       // group slots per bucket region

static inline uint dec_ev_bucket(uint n) { return (n <= 1u) ? 0u : ((n <= 2u) ? 1u : ((n <= 4u) ? 2u : 3u)); }

// 8 bytes at p, 4-aligned path. `self_ld`: this lane loads its 3rd word itself (no valid neighbour).
static inline uint2 dec_ld8_a4n(device const uchar* p, bool self_ld) {
    ulong a = (ulong)p;
    uint s4 = uint(a & 3ul);
    device const uint* A = (device const uint*)(a & ~3ul);
    uint2 w = *(device const uint2*)A;
    if (s4 == 0u) return w;
    uint nx = simd_shuffle_down(w.x, ushort(1));
    if (self_ld) nx = A[2];
    uint sh = s4 * 8u, rs = 32u - sh;
    return uint2((w.x >> sh) | (w.y << rs), (w.y >> sh) | (nx << rs));
}
// 16 bytes at p, 4-aligned path (see dec_ld16_a4).
static inline uint4 dec_ld16_a4n(device const uchar* p, bool self_ld) {
    ulong a = (ulong)p;
    uint s4 = uint(a & 3ul);
    device const uint* A = (device const uint*)(a & ~3ul);
    uint4 w = *(device const uint4*)A;
    if (s4 == 0u) return w;
    uint nx = simd_shuffle_down(w.x, ushort(1));
    if (self_ld) nx = A[4];
    uint sh = s4 * 8u, rs = 32u - sh;
    return uint4((w.x >> sh) | (w.y << rs), (w.y >> sh) | (w.z << rs),
                 (w.z >> sh) | (w.w << rs), (w.w >> sh) | (nx << rs));
}
template <uint F>
static inline uint2 dec_ev_ld8(device const uchar* p, bool self_ld) {
    return ((F & EV_A4) != 0u) ? dec_ld8_a4n(p, self_ld) : read_u32x2_unaligned(p);
}
template <uint F>
static inline uint4 dec_ev_ld16(device const uchar* p, bool self_ld) {
    return ((F & EV_A4) != 0u) ? dec_ld16_a4n(p, self_ld) : read_u32x4_unaligned(p);
}

// Startup self-check of the A4 load path (4-byte-aligned uint2/uint4 loads + funnel shift): MSL does not
// guarantee vector loads through pointers that are only 4-byte aligned, so the engine verifies them on the
// running GPU/driver and falls back to the legacy kernels if any byte comes back wrong.
// One SG of 32 lanes; buf holds bytes b[i] = (i * 131 + 7) & 0xFF; out[0] accumulates mismatches.
kernel void dec_a4_selfcheck_u32(device const uchar* buf [[buffer(0)]], device atomic_uint* out [[buffer(1)]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint bad = 0u;
    for (uint s = 0; s < 16u; ++s) {
        const uint sub = lane & 15u;
        device const uchar* p16 = buf + 64u + s + 16u * lane;
        device const uchar* p8 = buf + 64u + s + 8u * lane;
        uint4 a = dec_ld16_a4(p16, sub);
        uint4 b = dec_ld16_a4n(p16, sub == 15u);
        uint2 c = dec_ld8_a4n(p8, sub == 15u);
        for (uint i = 0; i < 16u; ++i) {
            uint ref = (uint(64u + s + 16u * lane + i) * 131u + 7u) & 0xFFu;
            uint wa = a[i >> 2], wb = b[i >> 2];
            if (((wa >> ((i & 3u) * 8u)) & 0xFFu) != ref) ++bad;
            if (((wb >> ((i & 3u) * 8u)) & 0xFFu) != ref) ++bad;
        }
        for (uint i = 0; i < 8u; ++i) {
            uint ref = (uint(64u + s + 8u * lane + i) * 131u + 7u) & 0xFFu;
            uint wc = c[i >> 2];
            if (((wc >> ((i & 3u) * 8u)) & 0xFFu) != ref) ++bad;
        }
    }
    if (bad) atomic_fetch_add_explicit(out, bad, memory_order_relaxed);
}

// R = weight rows per lane group (16- or 8-lane group). Each row keeps exactly the R = 1 arithmetic
// (same lanes -> K, same accumulation order, same xor tree); R > 1 only shares each x load across R rows.
// Rows of a lane group are contiguous: row = ((tg.x * nsg + sg) * groups_per_SG + group) * R + r.

// ---- NVFP4 gate+up (16 lanes x 8 B per row, 2R rows per SG) ----
template <uint MAXT, uint R, uint F>
static inline void dec_moev_nvfp4_gate_up_impl(
    device const float* h_norm, device const DecMoeGroup* groups,
    device const uchar* gw_base, device const uchar* gs_base, device const uchar* gws2_base,
    device const uchar* uw_base, device const uchar* us_base, device const uchar* uws2_base,
    device float* act_buf, constant InkMoeParams& p,
    uint sgid_in_tg, uint lane, uint2 tgid, uint nsg
) {
    device const DecMoeGroup& grp = groups[tgid.y];
    uint n = grp.n;
    if (n == 0u) return;
    uint e = grp.e;
    uint sub_id = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row0 = ((tgid.x * nsg + sgid_in_tg) * 2u + sub_id) * R;
    if (row0 >= p.inter_dim) return;
    const uint kc = p.hidden_dim >> 4;
    const uint64_t w_row_bytes = uint64_t(p.hidden_dim >> 1);
    const uint64_t s_row_bytes = uint64_t(kc);
    const uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    const uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;
    float g_ws2 = read_f32_unaligned(gws2_base + p.gate_ws2_off + uint64_t(e) * 4ULL) * 4194304.0f;
    float u_ws2 = read_f32_unaligned(uws2_base + p.up_ws2_off + uint64_t(e) * 4ULL) * 4194304.0f;
    device const uchar* gw[R];
    device const uchar* gs[R];
    device const uchar* uw[R];
    device const uchar* us[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint row = min(row0 + r, p.inter_dim - 1u);
        gw[r] = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
        gs[r] = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
        uw[r] = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
        us[r] = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    }
    uint slot[MAXT];
    device const float* xr[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        slot[i] = (i < n) ? grp.slot[i] : 0u;
        xr[i] = h_norm + uint64_t(slot[i] / p.top_k) * p.hidden_dim;
    }
    float g_acc[R][MAXT];
    float u_acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) { g_acc[r][i] = 0.0f; u_acc[r][i] = 0.0f; }
    }
    for (uint k16 = sub_lane; k16 < kc; k16 += 16u) {
        uint elem = k16 << 4;
        bool self_ld = (sub_lane == 15u) || (k16 + 1u >= kc);
        float4 gwv[R][4], uwv[R][4];
        float gsc[R], usc[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            uint2 g2 = dec_ev_ld8<F>(gw[r] + uint64_t(k16) * 8ULL, self_ld);
            uint2 u2 = dec_ev_ld8<F>(uw[r] + uint64_t(k16) * 8ULL, self_ld);
            gsc[r] = dec_e4m3_raw(gs[r][k16]);
            usc[r] = dec_e4m3_raw(us[r][k16]);
            dec_e2m1x8(g2.x, gwv[r][0], gwv[r][1]);
            dec_e2m1x8(g2.y, gwv[r][2], gwv[r][3]);
            dec_e2m1x8(u2.x, uwv[r][0], uwv[r][1]);
            dec_e2m1x8(u2.y, uwv[r][2], uwv[r][3]);
        }
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) {
            if (i < n) {
                device const float4* xp = (device const float4*)(xr[i] + elem);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    g_acc[r][i] += (dot(gwv[r][0], x0) + dot(gwv[r][1], x1) + dot(gwv[r][2], x2) + dot(gwv[r][3], x3)) * gsc[r];
                    u_acc[r][i] += (dot(uwv[r][0], x0) + dot(uwv[r][1], x1) + dot(uwv[r][2], x2) + dot(uwv[r][3], x3)) * usc[r];
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        if (i < n) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float ga = g_acc[r][i];
                float ua = u_acc[r][i];
                ga += simd_shuffle_xor(ga, 8);
                ga += simd_shuffle_xor(ga, 4);
                ga += simd_shuffle_xor(ga, 2);
                ga += simd_shuffle_xor(ga, 1);
                ua += simd_shuffle_xor(ua, 8);
                ua += simd_shuffle_xor(ua, 4);
                ua += simd_shuffle_xor(ua, 2);
                ua += simd_shuffle_xor(ua, 1);
                if (sub_lane == 0u && row0 + r < p.inter_dim) {
                    float g = ga * g_ws2;
                    float u = ua * u_ws2;
                    act_buf[uint64_t(slot[i]) * p.inter_dim + row0 + r] =
                        softcap_f32(g, p.gate_softcap) * sigmoid_f32(g) * softcap_f32(u, p.up_softcap);
                }
            }
        }
    }
}

// ---- NVFP4 down (8 lanes x 8 B per row, 4R rows per SG) ----
template <uint MAXT, uint R, uint F>
static inline void dec_moev_nvfp4_down_impl(
    device const float* act_buf, device const DecMoeGroup* groups, device const float* top_weights,
    device const uchar* dw_base, device const uchar* ds_base, device const uchar* dws2_base,
    device float* expert_out, constant InkMoeParams& p,
    uint sgid_in_tg, uint lane, uint2 tgid, uint nsg
) {
    device const DecMoeGroup& grp = groups[tgid.y];
    uint n = grp.n;
    if (n == 0u) return;
    uint e = grp.e;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row0 = ((tgid.x * nsg + sgid_in_tg) * 4u + sub_id) * R;
    if (row0 >= p.hidden_dim) return;
    const uint kc = p.inter_dim >> 4;
    const uint64_t w_row_bytes = uint64_t(p.inter_dim >> 1);
    const uint64_t s_row_bytes = uint64_t(kc);
    const uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    const uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;
    float d_ws2 = read_f32_unaligned(dws2_base + p.down_ws2_off + uint64_t(e) * 4ULL) * 4194304.0f;
    device const uchar* dw[R];
    device const uchar* ds[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint row = min(row0 + r, p.hidden_dim - 1u);
        dw[r] = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
        ds[r] = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    }
    uint slot[MAXT];
    device const float* xr[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        slot[i] = (i < n) ? grp.slot[i] : 0u;
        xr[i] = act_buf + uint64_t(slot[i]) * p.inter_dim;
    }
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) acc[r][i] = 0.0f;
    }
    for (uint k16 = sub_lane; k16 < kc; k16 += 8u) {
        uint elem = k16 << 4;
        bool self_ld = (sub_lane == 7u) || (k16 + 1u >= kc);
        float4 wv[R][4];
        float dsc[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            uint2 d2 = dec_ev_ld8<F>(dw[r] + uint64_t(k16) * 8ULL, self_ld);
            dsc[r] = dec_e4m3_raw(ds[r][k16]);
            dec_e2m1x8(d2.x, wv[r][0], wv[r][1]);
            dec_e2m1x8(d2.y, wv[r][2], wv[r][3]);
        }
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) {
            if (i < n) {
                device const float4* xp = (device const float4*)(xr[i] + elem);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    acc[r][i] += (dot(wv[r][0], x0) + dot(wv[r][1], x1) + dot(wv[r][2], x2) + dot(wv[r][3], x3)) * dsc[r];
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        if (i < n) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float a = acc[r][i];
                a += simd_shuffle_xor(a, 4);
                a += simd_shuffle_xor(a, 2);
                a += simd_shuffle_xor(a, 1);
                if (sub_lane == 0u && row0 + r < p.hidden_dim) {
                    expert_out[uint64_t(slot[i]) * p.hidden_dim + row0 + r] = a * d_ws2 * top_weights[slot[i]];
                }
            }
        }
    }
}

// ---- MXFP8 gate+up. W=0: 8 lanes x 16 B per row (4R rows/SG). W=1: 16 lanes x 16 B (2R rows/SG). ----
template <uint MAXT, uint R, uint W, uint F>
static inline void dec_moev_mxfp8_gate_up_impl(
    device const float* h_norm, device const DecMoeGroup* groups,
    device const uchar* gw_base, device const uchar* gs_base,
    device const uchar* uw_base, device const uchar* us_base,
    device float* act_buf, constant InkMoeParams& p,
    uint sgid_in_tg, uint lane, uint2 tgid, uint nsg
) {
    device const DecMoeGroup& grp = groups[tgid.y];
    uint n = grp.n;
    if (n == 0u) return;
    uint e = grp.e;
    constexpr uint LPR = (W == 0u) ? 8u : 16u;       // lanes per row
    constexpr uint GPS = 32u / LPR;                  // lane groups per SG
    uint sub_id = lane / LPR;
    uint sub_lane = lane % LPR;
    uint row0 = ((tgid.x * nsg + sgid_in_tg) * GPS + sub_id) * R;
    if (row0 >= p.inter_dim) return;
    uint k16_count = p.hidden_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.hidden_dim);
    uint64_t s_row_bytes = uint64_t(p.hidden_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.inter_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.inter_dim) * s_row_bytes;
    device const uchar* gw[R];
    device const uchar* gs[R];
    device const uchar* uw[R];
    device const uchar* us[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint row = min(row0 + r, p.inter_dim - 1u);
        gw[r] = gw_base + p.gate_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
        gs[r] = gs_base + p.gate_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
        uw[r] = uw_base + p.up_w_off   + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
        us[r] = us_base + p.up_s_off   + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    }
    uint slot[MAXT];
    device const float* xr[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        slot[i] = (i < n) ? grp.slot[i] : 0u;
        xr[i] = h_norm + uint64_t(slot[i] / p.top_k) * p.hidden_dim;
    }
    float g_acc[R][MAXT];
    float u_acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) { g_acc[r][i] = 0.0f; u_acc[r][i] = 0.0f; }
    }
    for (uint k16 = sub_lane; k16 < k16_count; k16 += LPR) {
        uint elem = k16 << 4;
        uint g = k16 >> 1;
        bool self_ld = (sub_lane == LPR - 1u) || (k16 + 1u >= k16_count);
        float4 gf[R][4], uf[R][4];
        float gsc[R], usc[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            uint4 g4 = dec_ev_ld16<F>(gw[r] + elem, self_ld);
            uint4 u4 = dec_ev_ld16<F>(uw[r] + elem, self_ld);
            gsc[r] = ue8m0_to_f32(gs[r][g]) * 256.0f;
            usc[r] = ue8m0_to_f32(us[r][g]) * 256.0f;
            gf[r][0] = dec_e4m3x4(g4.x); gf[r][1] = dec_e4m3x4(g4.y);
            gf[r][2] = dec_e4m3x4(g4.z); gf[r][3] = dec_e4m3x4(g4.w);
            uf[r][0] = dec_e4m3x4(u4.x); uf[r][1] = dec_e4m3x4(u4.y);
            uf[r][2] = dec_e4m3x4(u4.z); uf[r][3] = dec_e4m3x4(u4.w);
        }
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) {
            if (i < n) {
                device const float4* xp = (device const float4*)(xr[i] + elem);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    g_acc[r][i] += (dot(gf[r][0], x0) + dot(gf[r][1], x1) + dot(gf[r][2], x2) + dot(gf[r][3], x3)) * gsc[r];
                    u_acc[r][i] += (dot(uf[r][0], x0) + dot(uf[r][1], x1) + dot(uf[r][2], x2) + dot(uf[r][3], x3)) * usc[r];
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        if (i < n) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float ga = g_acc[r][i];
                float ua = u_acc[r][i];
                if (LPR == 16u) { ga += simd_shuffle_xor(ga, 8); ua += simd_shuffle_xor(ua, 8); }
                ga += simd_shuffle_xor(ga, 4);
                ga += simd_shuffle_xor(ga, 2);
                ga += simd_shuffle_xor(ga, 1);
                ua += simd_shuffle_xor(ua, 4);
                ua += simd_shuffle_xor(ua, 2);
                ua += simd_shuffle_xor(ua, 1);
                if (sub_lane == 0u && row0 + r < p.inter_dim) {
                    act_buf[uint64_t(slot[i]) * p.inter_dim + row0 + r] =
                        softcap_f32(ga, p.gate_softcap) * sigmoid_f32(ga) * softcap_f32(ua, p.up_softcap);
                }
            }
        }
    }
}

// ---- MXFP8 down (8 lanes x 16 B per row, 4R rows per SG) ----
template <uint MAXT, uint R, uint F>
static inline void dec_moev_mxfp8_down_impl(
    device const float* act_buf, device const DecMoeGroup* groups, device const float* top_weights,
    device const uchar* dw_base, device const uchar* ds_base,
    device float* expert_out, constant InkMoeParams& p,
    uint sgid_in_tg, uint lane, uint2 tgid, uint nsg
) {
    device const DecMoeGroup& grp = groups[tgid.y];
    uint n = grp.n;
    if (n == 0u) return;
    uint e = grp.e;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row0 = ((tgid.x * nsg + sgid_in_tg) * 4u + sub_id) * R;
    if (row0 >= p.hidden_dim) return;
    uint k16_count = p.inter_dim >> 4;
    uint64_t w_row_bytes = uint64_t(p.inter_dim);
    uint64_t s_row_bytes = uint64_t(p.inter_dim >> 5);
    uint64_t w_exp_bytes = uint64_t(p.hidden_dim) * w_row_bytes;
    uint64_t s_exp_bytes = uint64_t(p.hidden_dim) * s_row_bytes;
    device const uchar* dw[R];
    device const uchar* ds[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint row = min(row0 + r, p.hidden_dim - 1u);
        dw[r] = dw_base + p.down_w_off + uint64_t(e) * w_exp_bytes + uint64_t(row) * w_row_bytes;
        ds[r] = ds_base + p.down_s_off + uint64_t(e) * s_exp_bytes + uint64_t(row) * s_row_bytes;
    }
    uint slot[MAXT];
    device const float* xr[MAXT];
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        slot[i] = (i < n) ? grp.slot[i] : 0u;
        xr[i] = act_buf + uint64_t(slot[i]) * p.inter_dim;
    }
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) acc[r][i] = 0.0f;
    }
    for (uint k16 = sub_lane; k16 < k16_count; k16 += 8u) {
        uint elem = k16 << 4;
        uint g = k16 >> 1;
        bool self_ld = (sub_lane == 7u) || (k16 + 1u >= k16_count);
        float4 wv[R][4];
        float dsc[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            uint4 d4 = dec_ev_ld16<F>(dw[r] + elem, self_ld);
            dsc[r] = ue8m0_to_f32(ds[r][g]) * 256.0f;
            wv[r][0] = dec_e4m3x4(d4.x); wv[r][1] = dec_e4m3x4(d4.y);
            wv[r][2] = dec_e4m3x4(d4.z); wv[r][3] = dec_e4m3x4(d4.w);
        }
        #pragma unroll
        for (uint i = 0; i < MAXT; ++i) {
            if (i < n) {
                device const float4* xp = (device const float4*)(xr[i] + elem);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    acc[r][i] += (dot(wv[r][0], x0) + dot(wv[r][1], x1) + dot(wv[r][2], x2) + dot(wv[r][3], x3)) * dsc[r];
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < MAXT; ++i) {
        if (i < n) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float a = acc[r][i];
                a += simd_shuffle_xor(a, 4);
                a += simd_shuffle_xor(a, 2);
                a += simd_shuffle_xor(a, 1);
                if (sub_lane == 0u && row0 + r < p.hidden_dim) {
                    expert_out[uint64_t(slot[i]) * p.hidden_dim + row0 + r] = a * top_weights[slot[i]];
                }
            }
        }
    }
}

// Last-TG tile reduce with the (row, token) pairs spread over the whole TG. Exactly the
// dec_moe_tile_reduce_tail arithmetic: u3 = sum_k in k order, the same sconv expression; the
// h0..h2 history comes from TG memory (this tile's u3 of earlier tokens) or the ring (t < 3).
static inline void dec_moe_tile_reduce_tail_pt(
    device const float* expert_out, device atomic_uint* tile_ctr, uint n_tg_in_tile,
    device const uchar* sw_base, device float* ring_io, device float* out, device const float* res_in,
    constant InkMoeParams& mp, constant InkSconvParams& sp,
    uint row_base, uint rows, uint tid, uint ntid, threadgroup uint& is_last,
    threadgroup float* u3s, uint u3s_cap
) {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint prev = atomic_fetch_add_explicit(tile_ctr, 1u, memory_order_relaxed);
        is_last = (prev == n_tg_in_tile - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) atomic_store_explicit(tile_ctr, 0u, memory_order_relaxed);
    DEC_TAILQ const float* eo = (DEC_TAILQ const float*)expert_out;
    const uint mask = sp.ring_cap - 1u;
    const uint items = rows * sp.M;
    if (items > u3s_cap) {   // fallback (not hit by the engine geometries): serial per channel
        if (tid >= rows) return;
        uint c = row_base + tid;
        if (c >= mp.hidden_dim) return;
        uint2 wb = read_u32x2_unaligned(sw_base + sp.w_offset + uint64_t(c) * 8ULL);
        float4 w = float4(as_type<bfloat4>(wb));
        float h0 = ring_io[uint64_t((sp.ring_pos - 3u) & mask) * sp.D + c];
        float h1 = ring_io[uint64_t((sp.ring_pos - 2u) & mask) * sp.D + c];
        float h2 = ring_io[uint64_t((sp.ring_pos - 1u) & mask) * sp.D + c];
        for (uint t = 0; t < sp.M; ++t) {
            float u3 = 0.0f;
            uint64_t base = uint64_t(t) * mp.top_k * mp.hidden_dim + c;
            for (uint k = 0; k < mp.top_k; ++k) u3 += eo[base + uint64_t(k) * mp.hidden_dim];
            if ((sp.update_state & 1u) != 0u) ring_io[uint64_t((sp.ring_pos + t) & mask) * sp.D + c] = u3;
            float val = dec_mlp_sconv_val(w, h0, h1, h2, u3);
            uint64_t idx = uint64_t(t) * sp.D + c;
            if ((sp.update_state & 2u) != 0u) val += res_in[idx];
            out[idx] = val;
            h0 = h1; h1 = h2; h2 = u3;
        }
        return;
    }
    for (uint it = tid; it < items; it += ntid) {
        uint t = it / rows;
        uint c = row_base + (it - t * rows);
        float u3 = 0.0f;
        if (c < mp.hidden_dim) {
            uint64_t base = uint64_t(t) * mp.top_k * mp.hidden_dim + c;
            for (uint k = 0; k < mp.top_k; ++k) u3 += eo[base + uint64_t(k) * mp.hidden_dim];
            // ring_pos + t never aliases the ring_pos - 3 .. - 1 history read below (ring_cap >= M + 3)
            if ((sp.update_state & 1u) != 0u) ring_io[uint64_t((sp.ring_pos + t) & mask) * sp.D + c] = u3;
        }
        u3s[it] = u3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = tid; it < items; it += ntid) {
        uint t = it / rows;
        uint r = it - t * rows;
        uint c = row_base + r;
        if (c >= mp.hidden_dim) continue;
        uint2 wb = read_u32x2_unaligned(sw_base + sp.w_offset + uint64_t(c) * 8ULL);
        float4 w = float4(as_type<bfloat4>(wb));
        float h0 = (t >= 3u) ? u3s[it - 3u * rows] : ring_io[uint64_t((sp.ring_pos + t - 3u) & mask) * sp.D + c];
        float h1 = (t >= 2u) ? u3s[it - 2u * rows] : ring_io[uint64_t((sp.ring_pos + t - 2u) & mask) * sp.D + c];
        float h2 = (t >= 1u) ? u3s[it - rows]      : ring_io[uint64_t((sp.ring_pos + t - 1u) & mask) * sp.D + c];
        float u3 = u3s[it];
        float val = dec_mlp_sconv_val(w, h0, h1, h2, u3);
        uint64_t idx = uint64_t(t) * sp.D + c;
        if ((sp.update_state & 2u) != 0u) {
            val += res_in[idx];
        }
        out[idx] = val;
    }
}

// ---- bucketed plan: groups of distinct experts by routed-token count -------------------------------
// Same top-8 routing as dec_moe_plan_body; distinct experts in first-occurrence order within a bucket,
// slots in increasing order. Writes the indirect-dispatch args of every bucket and #distinct to ctl.
static inline void dec_moe_group_bk(
    device DecMoeGroup* groups, device uint* ctl, uint n_slots, uint tgx_gu, uint tgx_dn, uint tid,
    threadgroup uint* ids_tg, threadgroup uint* cnt_tg
) {
    uint my_id = (tid < n_slots) ? ids_tg[tid] : 0xFFFFFFFFu;
    uint first = 0u, cnt = 0u;
    if (tid < n_slots) {
        first = 1u;
        for (uint j = 0; j < n_slots; ++j) {
            bool same = ids_tg[j] == my_id;
            if (same && j < tid) first = 0u;
            if (same && j >= tid) cnt += 1u;
        }
        cnt = min(cnt, kDecMaxM);
        cnt_tg[tid] = (first != 0u) ? cnt : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n_slots && first != 0u) {
        uint b = dec_ev_bucket(cnt);
        uint rank = 0u;
        for (uint j = 0; j < tid; ++j) {
            uint cj = cnt_tg[j];
            rank += (cj != 0u && dec_ev_bucket(cj) == b) ? 1u : 0u;
        }
        device DecMoeGroup& g = groups[b * EV_GREG + rank];
        uint c = 0u;
        for (uint j = tid; j < n_slots && c < kDecMaxM; ++j) {
            if (ids_tg[j] == my_id) g.slot[c++] = j;
        }
        g.e = my_id;
        g.n = cnt;
    }
    if (tid == 0u) {
        uint nb0 = 0u, nb1 = 0u, nb2 = 0u, nb3 = 0u;
        for (uint j = 0; j < n_slots; ++j) {
            uint cj = cnt_tg[j];
            if (cj != 0u) {
                uint b = dec_ev_bucket(cj);
                nb0 += (b == 0u) ? 1u : 0u; nb1 += (b == 1u) ? 1u : 0u;
                nb2 += (b == 2u) ? 1u : 0u; nb3 += (b == 3u) ? 1u : 0u;
            }
        }
        uint nbv[4] = {nb0, nb1, nb2, nb3};
        for (uint b = 0; b < EV_NB; ++b) {
            ctl[3u * b + 0u] = tgx_gu; ctl[3u * b + 1u] = nbv[b]; ctl[3u * b + 2u] = 1u;
            ctl[12u + 3u * b + 0u] = tgx_dn; ctl[12u + 3u * b + 1u] = nbv[b]; ctl[12u + 3u * b + 2u] = 1u;
        }
        ctl[EV_CTL_NU] = nb0 + nb1 + nb2 + nb3;
    }
}

kernel void dec_moe_plan_bk_f32(
    device const float*  logits       [[buffer(0)]],
    device const uchar*  bias_base    [[buffer(1)]],
    device uint*         top_ids      [[buffer(2)]],
    device float*        top_weights  [[buffer(3)]],
    device DecMoeGroup*  groups       [[buffer(4)]], // [EV_NB * EV_GREG]
    constant InkMoeParams& p          [[buffer(5)]],
    constant uint64_t&   bias_off     [[buffer(6)]],
    device uint*         ctl          [[buffer(7)]],
    constant uint2&      tgx          [[buffer(8)]], // (gate_up grid.x, down grid.x)
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup uint ids_tg[64];
    threadgroup uint cnt_tg[64];
    dec_moe_route_topk((DEC_TAILQ const float*)logits, bias_base, top_ids, top_weights, p, bias_off, sgid, lane, ids_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dec_moe_group_bk(groups, ctl, p.M * p.top_k, tgx.x, tgx.y, tid, ids_tg, cnt_tg);
}

template <uint MAXM>
static inline void dec_route_plan_bk_impl(
    device const uchar* w_base, device const float* x, device float* logits,
    constant InkGemvParams& rp, uint M,
    device const uchar* bias_base, device uint* top_ids, device float* top_weights,
    device DecMoeGroup* groups, constant InkMoeParams& p, uint64_t bias_off,
    device atomic_uint* ctr, uint n_tg, device uint* ctl, uint2 tgx,
    uint tid, uint sgid, uint lane, uint tgid,
    threadgroup uint* ids_tg, threadgroup uint* cnt_tg, threadgroup uint& is_last
) {
    dec_bf16_router_impl<MAXM>(w_base, x, logits, rp, M, lane, tgid * 8u + sgid);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint prev = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        is_last = (prev == n_tg - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) atomic_store_explicit(ctr, 0u, memory_order_relaxed);
    dec_moe_route_topk((DEC_TAILQ const float*)logits, bias_base, top_ids, top_weights, p, bias_off, sgid, lane, ids_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dec_moe_group_bk(groups, ctl, p.M * p.top_k, tgx.x, tgx.y, tid, ids_tg, cnt_tg);
}

#define DEC_ROUTE_PLAN_BK_KERNEL(M_)                                                               \
kernel void dec_route_plan_bk_m##M_##_f32(                                                         \
    device const uchar* w_base [[buffer(0)]], device const float* x [[buffer(1)]],                 \
    device float* logits [[buffer(2)]], constant InkGemvParams& rp [[buffer(3)]],                  \
    constant uint& M [[buffer(4)]], device const uchar* bias_base [[buffer(5)]],                   \
    device uint* top_ids [[buffer(6)]], device float* top_weights [[buffer(7)]],                   \
    device DecMoeGroup* groups [[buffer(8)]], constant InkMoeParams& p [[buffer(9)]],              \
    constant uint64_t& bias_off [[buffer(10)]], device atomic_uint* ctr [[buffer(11)]],            \
    device uint* ctl [[buffer(12)]], constant uint2& tgx [[buffer(13)]],                           \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],        \
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]],          \
    uint ntg [[threadgroups_per_grid]]) {                                                          \
    threadgroup uint ids_tg[64];                                                                   \
    threadgroup uint cnt_tg[64];                                                                   \
    threadgroup uint is_last;                                                                      \
    dec_route_plan_bk_impl<M_>(w_base, x, logits, rp, M, bias_base, top_ids, top_weights, groups, \
                               p, bias_off, ctr, ntg, ctl, tgx, tid, sgid, lane, tgid,             \
                               ids_tg, cnt_tg, is_last);                                           \
}
DEC_ROUTE_PLAN_BK_KERNEL(1)
DEC_ROUTE_PLAN_BK_KERNEL(2)
DEC_ROUTE_PLAN_BK_KERNEL(3)
DEC_ROUTE_PLAN_BK_KERNEL(4)
DEC_ROUTE_PLAN_BK_KERNEL(5)
DEC_ROUTE_PLAN_BK_KERNEL(6)
DEC_ROUTE_PLAN_BK_KERNEL(7)
DEC_ROUTE_PLAN_BK_KERNEL(8)

#define EV_U3CAP 128u   // tail TG buffer: rows (4 R nsg) x M <= 128 -> parallel path (else serial fallback)
#define DEC_MOEV_TAIL(F_, R_)                                                                       \
    uint expect = ((gctl.y & 1u) != 0u) ? ctl[EV_CTL_NU] : ntg.y;                                          \
    if ((F_ & EV_PT) != 0u) {                                                                       \
        dec_moe_tile_reduce_tail_pt(expert_out, tile_ctr + tgid.x, expect, sw_base, ring_io, out,   \
                                    res_in, p, sp, tgid.x * 4u * R_ * nsg, 4u * R_ * nsg, tid,      \
                                    32u * nsg, is_last, u3s, EV_U3CAP);                             \
    } else {                                                                                        \
        dec_moe_tile_reduce_tail(expert_out, tile_ctr + tgid.x, expect, sw_base, ring_io, out,      \
                                 res_in, p, sp, tgid.x * 4u * R_ * nsg, 4u * R_ * nsg, tid, is_last); \
    }

// EV_SW: per-TG switch to the smallest specialization T' in {1, 2, 4, T} with n <= T' (same per-slot
// arithmetic for every T'; the pipeline keeps the register budget of T).
template <uint T, uint R, uint F>
static inline void dec_moev_nvfp4_gate_up_sw(
    device const float* h_norm, device const DecMoeGroup* groups,
    device const uchar* gw_base, device const uchar* gs_base, device const uchar* gws2_base,
    device const uchar* uw_base, device const uchar* us_base, device const uchar* uws2_base,
    device float* act_buf, constant InkMoeParams& p, uint sgid_in_tg, uint lane, uint2 tgid, uint nsg) {
    uint n = groups[tgid.y].n;
#define EV_A_ R, F>(h_norm, groups, gw_base, gs_base, gws2_base, uw_base, us_base, uws2_base, act_buf, p, sgid_in_tg, lane, tgid, nsg)
    if ((F & EV_SW) != 0u && T > 1u && n <= 1u) { dec_moev_nvfp4_gate_up_impl<1u, EV_A_; return; }
    if ((F & EV_SW) != 0u && T > 2u && n <= 2u) { dec_moev_nvfp4_gate_up_impl<(T > 2u ? 2u : T), EV_A_; return; }
    if ((F & EV_SW) != 0u && T > 4u && n <= 4u) { dec_moev_nvfp4_gate_up_impl<(T > 4u ? 4u : T), EV_A_; return; }
    dec_moev_nvfp4_gate_up_impl<T, EV_A_;
#undef EV_A_
}
template <uint T, uint R, uint W, uint F>
static inline void dec_moev_mxfp8_gate_up_sw(
    device const float* h_norm, device const DecMoeGroup* groups,
    device const uchar* gw_base, device const uchar* gs_base, device const uchar* uw_base, device const uchar* us_base,
    device float* act_buf, constant InkMoeParams& p, uint sgid_in_tg, uint lane, uint2 tgid, uint nsg) {
    uint n = groups[tgid.y].n;
#define EV_A_ R, W, F>(h_norm, groups, gw_base, gs_base, uw_base, us_base, act_buf, p, sgid_in_tg, lane, tgid, nsg)
    if ((F & EV_SW) != 0u && T > 1u && n <= 1u) { dec_moev_mxfp8_gate_up_impl<1u, EV_A_; return; }
    if ((F & EV_SW) != 0u && T > 2u && n <= 2u) { dec_moev_mxfp8_gate_up_impl<(T > 2u ? 2u : T), EV_A_; return; }
    if ((F & EV_SW) != 0u && T > 4u && n <= 4u) { dec_moev_mxfp8_gate_up_impl<(T > 4u ? 4u : T), EV_A_; return; }
    dec_moev_mxfp8_gate_up_impl<T, EV_A_;
#undef EV_A_
}
template <uint T, uint R, uint F>
static inline void dec_moev_nvfp4_down_sw(
    device const float* act_buf, device const DecMoeGroup* groups, device const float* top_weights,
    device const uchar* dw_base, device const uchar* ds_base, device const uchar* dws2_base,
    device float* expert_out, constant InkMoeParams& p, uint sgid_in_tg, uint lane, uint2 tgid, uint nsg) {
    uint n = groups[tgid.y].n;
#define EV_A_ R, F>(act_buf, groups, top_weights, dw_base, ds_base, dws2_base, expert_out, p, sgid_in_tg, lane, tgid, nsg)
    if ((F & EV_SW) != 0u && T > 1u && n <= 1u) { dec_moev_nvfp4_down_impl<1u, EV_A_; return; }
    if ((F & EV_SW) != 0u && T > 2u && n <= 2u) { dec_moev_nvfp4_down_impl<(T > 2u ? 2u : T), EV_A_; return; }
    if ((F & EV_SW) != 0u && T > 4u && n <= 4u) { dec_moev_nvfp4_down_impl<(T > 4u ? 4u : T), EV_A_; return; }
    dec_moev_nvfp4_down_impl<T, EV_A_;
#undef EV_A_
}
template <uint T, uint R, uint F>
static inline void dec_moev_mxfp8_down_sw(
    device const float* act_buf, device const DecMoeGroup* groups, device const float* top_weights,
    device const uchar* dw_base, device const uchar* ds_base,
    device float* expert_out, constant InkMoeParams& p, uint sgid_in_tg, uint lane, uint2 tgid, uint nsg) {
    uint n = groups[tgid.y].n;
#define EV_A_ R, F>(act_buf, groups, top_weights, dw_base, ds_base, expert_out, p, sgid_in_tg, lane, tgid, nsg)
    if ((F & EV_SW) != 0u && T > 1u && n <= 1u) { dec_moev_mxfp8_down_impl<1u, EV_A_; return; }
    if ((F & EV_SW) != 0u && T > 2u && n <= 2u) { dec_moev_mxfp8_down_impl<(T > 2u ? 2u : T), EV_A_; return; }
    if ((F & EV_SW) != 0u && T > 4u && n <= 4u) { dec_moev_mxfp8_down_impl<(T > 4u ? 4u : T), EV_A_; return; }
    dec_moev_mxfp8_down_impl<T, EV_A_;
#undef EV_A_
}

#define DEC_MOEV_GU_KERNELS(T_, R_, W_, F_)                                                         \
kernel void dec_moev_mxfp8_gate_up_t##T_##_r##R_##_w##W_##_f##F_##_f32(                             \
    device const float* h_norm [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],       \
    device const uchar* gw_base [[buffer(2)]], device const uchar* gs_base [[buffer(3)]],           \
    device const uchar* uw_base [[buffer(4)]], device const uchar* us_base [[buffer(5)]],           \
    device float* act_buf [[buffer(6)]], constant InkMoeParams& p [[buffer(7)]],                    \
    constant uint2& gctl [[buffer(10)]],                                                            \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],    \
    uint2 tgid [[threadgroup_position_in_grid]], uint nsg [[simdgroups_per_threadgroup]]) {         \
    const uint gbase = gctl.x;                                                                      \
    dec_moev_mxfp8_gate_up_sw<T_, R_, W_, F_>(h_norm, groups + gbase, gw_base, gs_base, uw_base,    \
                                              us_base, act_buf, p, sgid_in_tg, lane, tgid, nsg);    \
}

#define DEC_MOEV_NV_GU_KERNEL(T_, R_, F_)                                                           \
kernel void dec_moev_nvfp4_gate_up_t##T_##_r##R_##_w0_f##F_##_f32(                                  \
    device const float* h_norm [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],       \
    device const uchar* gw_base [[buffer(2)]], device const uchar* gs_base [[buffer(3)]],           \
    device const uchar* gws2_base [[buffer(4)]], device const uchar* uw_base [[buffer(5)]],         \
    device const uchar* us_base [[buffer(6)]], device const uchar* uws2_base [[buffer(7)]],         \
    device float* act_buf [[buffer(8)]], constant InkMoeParams& p [[buffer(9)]],                    \
    constant uint2& gctl [[buffer(10)]],                                                            \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],    \
    uint2 tgid [[threadgroup_position_in_grid]], uint nsg [[simdgroups_per_threadgroup]]) {         \
    const uint gbase = gctl.x;                                                                      \
    dec_moev_nvfp4_gate_up_sw<T_, R_, F_>(h_norm, groups + gbase, gw_base, gs_base, gws2_base,    \
                                            uw_base, us_base, uws2_base, act_buf, p, sgid_in_tg,    \
                                            lane, tgid, nsg);                                       \
}

#define DEC_MOEV_DN_KERNELS(T_, R_, F_)                                                             \
kernel void dec_moev_nvfp4_down_fr_t##T_##_r##R_##_w0_f##F_##_f32(                                  \
    device const float* act_buf [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],      \
    device const float* top_weights [[buffer(2)]], device const uchar* dw_base [[buffer(3)]],       \
    device const uchar* ds_base [[buffer(4)]], device const uchar* dws2_base [[buffer(5)]],         \
    device float* expert_out [[buffer(6)]], constant InkMoeParams& p [[buffer(7)]],                 \
    device atomic_uint* tile_ctr [[buffer(8)]], device const uchar* sw_base [[buffer(9)]],          \
    device float* ring_io [[buffer(10)]], device float* out [[buffer(11)]],                         \
    device const float* res_in [[buffer(12)]], constant InkSconvParams& sp [[buffer(13)]],          \
    constant uint2& gctl [[buffer(14)]], device const uint* ctl [[buffer(15)]],                     \
    uint tid [[thread_index_in_threadgroup]],                                                       \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],    \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],              \
    uint nsg [[simdgroups_per_threadgroup]]) {                                                      \
    threadgroup uint is_last;                                                                       \
    threadgroup float u3s[((F_ & EV_PT) != 0u) ? EV_U3CAP : 1u];                                    \
    device const DecMoeGroup* gp = groups + gctl.x;                                                 \
    if ((gctl.y & 1u) != 0u && gp[tgid.y].n == 0u) return;   /* not counted in ctl[EV_CTL_NU] */    \
    if (gp[tgid.y].n != 0u) {                                                                       \
        dec_moev_nvfp4_down_sw<T_, R_, F_>(act_buf, gp, top_weights, dw_base, ds_base, dws2_base, \
                                             expert_out, p, sgid_in_tg, lane, tgid, nsg);           \
    }                                                                                               \
    DEC_MOEV_TAIL(F_, R_)                                                                           \
}                                                                                                   \
kernel void dec_moev_mxfp8_down_fr_t##T_##_r##R_##_w0_f##F_##_f32(                                  \
    device const float* act_buf [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],      \
    device const float* top_weights [[buffer(2)]], device const uchar* dw_base [[buffer(3)]],       \
    device const uchar* ds_base [[buffer(4)]], device const uchar* dws2_base [[buffer(5)]],         \
    device float* expert_out [[buffer(6)]], constant InkMoeParams& p [[buffer(7)]],                 \
    device atomic_uint* tile_ctr [[buffer(8)]], device const uchar* sw_base [[buffer(9)]],          \
    device float* ring_io [[buffer(10)]], device float* out [[buffer(11)]],                         \
    device const float* res_in [[buffer(12)]], constant InkSconvParams& sp [[buffer(13)]],          \
    constant uint2& gctl [[buffer(14)]], device const uint* ctl [[buffer(15)]],                     \
    uint tid [[thread_index_in_threadgroup]],                                                       \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],    \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],              \
    uint nsg [[simdgroups_per_threadgroup]]) {                                                      \
    threadgroup uint is_last;                                                                       \
    threadgroup float u3s[((F_ & EV_PT) != 0u) ? EV_U3CAP : 1u];                                    \
    device const DecMoeGroup* gp = groups + gctl.x;                                                 \
    if ((gctl.y & 1u) != 0u && gp[tgid.y].n == 0u) return;   /* not counted in ctl[EV_CTL_NU] */    \
    if (gp[tgid.y].n != 0u) {                                                                       \
        dec_moev_mxfp8_down_sw<T_, R_, F_>(act_buf, gp, top_weights, dw_base, ds_base,            \
                                             expert_out, p, sgid_in_tg, lane, tgid, nsg);           \
    }                                                                                               \
    DEC_MOEV_TAIL(F_, R_)                                                                           \
}

// Plain down (no tail): the same per-(slot, row) arithmetic as down_fr, expert_out only. The decode path
// uses it when the next visit's AttnRes materializes x / the mlp_sconv ring from expert_out (xin, spec
// section 6.5). Buffers 0-7 as down_fr, 14 gctl (x = bucket group base); empty groups exit at once.
#define DEC_MOEV_DN_PLAIN_KERNELS(T_, R_, F_)                                                       \
kernel void dec_moev_nvfp4_down_t##T_##_r##R_##_w0_f##F_##_f32(                                     \
    device const float* act_buf [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],      \
    device const float* top_weights [[buffer(2)]], device const uchar* dw_base [[buffer(3)]],       \
    device const uchar* ds_base [[buffer(4)]], device const uchar* dws2_base [[buffer(5)]],         \
    device float* expert_out [[buffer(6)]], constant InkMoeParams& p [[buffer(7)]],                 \
    constant uint2& gctl [[buffer(14)]],                                                            \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],    \
    uint2 tgid [[threadgroup_position_in_grid]], uint nsg [[simdgroups_per_threadgroup]]) {         \
    device const DecMoeGroup* gp = groups + gctl.x;                                                 \
    if (gp[tgid.y].n == 0u) return;                                                                 \
    dec_moev_nvfp4_down_sw<T_, R_, F_>(act_buf, gp, top_weights, dw_base, ds_base, dws2_base,     \
                                         expert_out, p, sgid_in_tg, lane, tgid, nsg);               \
}                                                                                                   \
kernel void dec_moev_mxfp8_down_t##T_##_r##R_##_w0_f##F_##_f32(                                     \
    device const float* act_buf [[buffer(0)]], device const DecMoeGroup* groups [[buffer(1)]],      \
    device const float* top_weights [[buffer(2)]], device const uchar* dw_base [[buffer(3)]],       \
    device const uchar* ds_base [[buffer(4)]], device const uchar* dws2_base [[buffer(5)]],         \
    device float* expert_out [[buffer(6)]], constant InkMoeParams& p [[buffer(7)]],                 \
    constant uint2& gctl [[buffer(14)]],                                                            \
    uint sgid_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],    \
    uint2 tgid [[threadgroup_position_in_grid]], uint nsg [[simdgroups_per_threadgroup]]) {         \
    device const DecMoeGroup* gp = groups + gctl.x;                                                 \
    if (gp[tgid.y].n == 0u) return;                                                                 \
    dec_moev_mxfp8_down_sw<T_, R_, F_>(act_buf, gp, top_weights, dw_base, ds_base,                \
                                         expert_out, p, sgid_in_tg, lane, tgid, nsg);               \
}

// T = bucket caps 1/2/4/8 (+ 3,5,6,7 for the unbucketed path); R = 1/2 (rows per lane group);
// gate_up F = 0/1 (only A4 matters), down F = 0/1/8/9; MXFP8 gate_up W = 0/1.
// Plain down F = 0/1/17 (= the host's moe_vf & 17: the tail-only PT bit does not apply).
#define DEC_MOEV_INST_R(T_, R_) \
    DEC_MOEV_NV_GU_KERNEL(T_, R_, 0) DEC_MOEV_NV_GU_KERNEL(T_, R_, 1) DEC_MOEV_NV_GU_KERNEL(T_, R_, 17) \
    DEC_MOEV_GU_KERNELS(T_, R_, 0, 0) DEC_MOEV_GU_KERNELS(T_, R_, 0, 1) DEC_MOEV_GU_KERNELS(T_, R_, 1, 1) \
    DEC_MOEV_GU_KERNELS(T_, R_, 0, 17) DEC_MOEV_GU_KERNELS(T_, R_, 1, 17) \
    DEC_MOEV_DN_KERNELS(T_, R_, 0) DEC_MOEV_DN_KERNELS(T_, R_, 1) DEC_MOEV_DN_KERNELS(T_, R_, 8) DEC_MOEV_DN_KERNELS(T_, R_, 9) \
    DEC_MOEV_DN_KERNELS(T_, R_, 25) \
    DEC_MOEV_DN_PLAIN_KERNELS(T_, R_, 0) DEC_MOEV_DN_PLAIN_KERNELS(T_, R_, 1) DEC_MOEV_DN_PLAIN_KERNELS(T_, R_, 17)
#define DEC_MOEV_INSTANTIATE(T_) DEC_MOEV_INST_R(T_, 1)
DEC_MOEV_INSTANTIATE(1)
DEC_MOEV_INSTANTIATE(2)
DEC_MOEV_INSTANTIATE(3)
DEC_MOEV_INSTANTIATE(4)
DEC_MOEV_INSTANTIATE(5)
DEC_MOEV_INSTANTIATE(6)
DEC_MOEV_INSTANTIATE(7)
DEC_MOEV_INSTANTIATE(8)


// =============================================================================
// Fused decode attention: Q/R prep + K/V sconv/clip/norm/store + split-KV attention + reduce
// in ONE launch per visit (was 3 dispatches + 2 barriers). Grid = (num_splits, n_kv, M), TG = 128.
//  - every TG computes the K/V of the batch positions inside its key range on the fly
//    (quantized -> dequantized exactly like a later step would read them from the cache),
//  - TG (split 0, head h, row m) writes row m's K/V to the cache and pushes raw K/V to the rings,
//  - the last split TG of (row, kv head) merges the splits (+ sink + output gate).
// The same kernel serves every M, so rows stay bit-identical between decode and verify.
// =============================================================================
static inline float dec_kv_roundtrip(float x, uint fp8) {
    return (fp8 != 0u) ? e4m3fn_to_f32(f32_to_e4m3fn(x)) : float(bfloat(x));
}

// K and V (post-sconv, K l2-clipped, V unit-RMS) for batch row j, kv head h, dims d4..d4+3.
static inline void dec_kv_row(
    uint j, uint h, uint d4, uint lane, constant InkDecAttnFusedParams& fp,
    device const float* k_raw, device const float* v_raw, device const float* dyn_k, device const float* dyn_v,
    device const uchar* k_sw, device const uchar* v_sw, device const float* k_ring, device const float* v_ring,
    thread float4& k_out, thread float4& v_out
) {
    const uint kv_dim = fp.ap.num_kv_heads * fp.ap.head_dim;
    const uint mask = fp.ring_cap - 1u;
    float kv[4], vv[4];
    for (uint i = 0; i < 4u; ++i) {
        uint c = h * fp.ap.head_dim + d4 + i;
        float k0 = k_raw[uint64_t(j) * kv_dim + c];
        float k1 = (j >= 1u) ? k_raw[uint64_t(j - 1u) * kv_dim + c] : k_ring[uint64_t((fp.ring_pos + j - 1u) & mask) * kv_dim + c];
        float k2 = (j >= 2u) ? k_raw[uint64_t(j - 2u) * kv_dim + c] : k_ring[uint64_t((fp.ring_pos + j - 2u) & mask) * kv_dim + c];
        float k3 = (j >= 3u) ? k_raw[uint64_t(j - 3u) * kv_dim + c] : k_ring[uint64_t((fp.ring_pos + j - 3u) & mask) * kv_dim + c];
        float v0 = v_raw[uint64_t(j) * kv_dim + c];
        float v1 = (j >= 1u) ? v_raw[uint64_t(j - 1u) * kv_dim + c] : v_ring[uint64_t((fp.ring_pos + j - 1u) & mask) * kv_dim + c];
        float v2 = (j >= 2u) ? v_raw[uint64_t(j - 2u) * kv_dim + c] : v_ring[uint64_t((fp.ring_pos + j - 2u) & mask) * kv_dim + c];
        float v3 = (j >= 3u) ? v_raw[uint64_t(j - 3u) * kv_dim + c] : v_ring[uint64_t((fp.ring_pos + j - 3u) & mask) * kv_dim + c];
        if (fp.is_global == 0u) {
            // static conv.weight [c, 4]: w.x pairs with t-3 ... w.w with t (k0 = t, k3 = t-3)
            float4 kw = float4(as_type<bfloat4>(read_u32x2_unaligned(k_sw + fp.k_sw_off + uint64_t(c) * 8ULL)));
            float4 vw = float4(as_type<bfloat4>(read_u32x2_unaligned(v_sw + fp.v_sw_off + uint64_t(c) * 8ULL)));
            kv[i] = (kw.x * k3 + kw.y * k2 + kw.z * k1 + kw.w * k0 + k0) * 0.44721359549995793f;
            vv[i] = (vw.x * v3 + vw.y * v2 + vw.z * v1 + vw.w * v0 + v0) * 0.44721359549995793f;
        } else {
            // static_weight [lag, c] + dyn[j, h, lag]; lag 0 = t
            device const float* dk = dyn_k + (uint64_t(j) * fp.ap.num_kv_heads + h) * 4ULL;
            device const float* dv = dyn_v + (uint64_t(j) * fp.ap.num_kv_heads + h) * 4ULL;
            device const uchar* ks = k_sw + fp.k_sw_off;
            device const uchar* vs = v_sw + fp.v_sw_off;
            float kw0 = float(read_bf16_unaligned(ks + (0ULL * kv_dim + c) * 2ULL)) + dk[0];
            float kw1 = float(read_bf16_unaligned(ks + (1ULL * kv_dim + c) * 2ULL)) + dk[1];
            float kw2 = float(read_bf16_unaligned(ks + (2ULL * kv_dim + c) * 2ULL)) + dk[2];
            float kw3 = float(read_bf16_unaligned(ks + (3ULL * kv_dim + c) * 2ULL)) + dk[3];
            float vw0 = float(read_bf16_unaligned(vs + (0ULL * kv_dim + c) * 2ULL)) + dv[0];
            float vw1 = float(read_bf16_unaligned(vs + (1ULL * kv_dim + c) * 2ULL)) + dv[1];
            float vw2 = float(read_bf16_unaligned(vs + (2ULL * kv_dim + c) * 2ULL)) + dv[2];
            float vw3 = float(read_bf16_unaligned(vs + (3ULL * kv_dim + c) * 2ULL)) + dv[3];
            float kc = kw0 * k0 + kw1 * k1 + kw2 * k2 + kw3 * k3;
            float vc = vw0 * v0 + vw1 * v1 + vw2 * v2 + vw3 * v3;
            kv[i] = (kc + k0) * (1.0f / 3.0f);
            vv[i] = (vc + v0) * (1.0f / 3.0f);
        }
    }
    float k_sq = (kv[0] * kv[0] + kv[1] * kv[1]) + (kv[2] * kv[2] + kv[3] * kv[3]);
    float v_sq = (vv[0] * vv[0] + vv[1] * vv[1]) + (vv[2] * vv[2] + vv[3] * vv[3]);
    float k_mult = min(1.0f, fp.ap.q_l2_clip / (sqrt(simd_sum(k_sq)) + fp.eps));
    float v_inv = rsqrt(simd_sum(v_sq) / float(fp.ap.head_dim) + fp.eps);
    k_out = float4(kv[0] * k_mult, kv[1] * k_mult, kv[2] * k_mult, kv[3] * k_mult);
    v_out = float4(vv[0] * v_inv, vv[1] * v_inv, vv[2] * v_inv, vv[3] * v_inv);
}

template <bool MERGE_V>
static inline void dec_attn_fused_impl(
    device const float*          Q,  // raw q_proj [M, nq, hd]
    device const float*          R,  // raw r_proj [M, nq, d_rel]
    device const uchar*          rel_proj_b,
    device const uchar*          q_scale_b,
    device const uchar*          rel_scale_b,
    device const float*          k_raw,
    device const float*          v_raw,
    device const float*          dyn_k,
    device const float*          dyn_v,
    device const uchar*          k_sw,
    device const uchar*          v_sw,
    device float*                k_ring,
    device float*                v_ring,
    device void*                 swa_k,
    device void*                 swa_v,
    device const InkKvPageEntry* page_table,
    device float*                split_m,
    device float*                split_l,
    device float*                split_o,
    device const float*          sink,
    device const float*          gate,
    device float*                out,
    device atomic_uint*          ctr,  // [M * n_kv] self-resetting
    constant InkDecAttnFusedParams& fp,
    uint  tid,
    uint  sgid,
    uint  lane,
    uint3 tgid,
    threadgroup float4 (*bk)[32], threadgroup float4 (*bv)[32],   // [kDecMaxM][32]
    threadgroup float (*tg_m)[4], threadgroup float (*tg_l)[4],    // [3][4]
    threadgroup float4 (*tg_o)[4][32],                             // [3][4][32]
    threadgroup uint& is_last
) {

    constant InkAttnParams& p = fp.ap;
    const uint split_idx = tgid.x, kv_h = tgid.y, m = tgid.z;
    const uint num_splits = fp.num_splits;
    const uint pos0 = p.seq_len_before;
    const uint pos_q = pos0 + m;
    const uint kv_dim = p.num_kv_heads * p.head_dim;
    const uint d4 = lane * 4u;
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint qh_base = kv_h * gqa;
    const uint64_t m_qh_base = uint64_t(m) * p.num_q_heads;

    uint k_start = (p.window_size > 0u && pos_q + 1u > p.window_size) ? (pos_q + 1u - p.window_size) : 0u;
    uint k_end = pos_q + 1u;
    uint valid_len = k_end - k_start;
    uint gran = (valid_len <= fp.sr.short_len) ? fp.sr.gran_short : fp.sr.gran_long;
    uint ns_row = clamp((valid_len + gran - 1u) / gran, 1u, fp.sr.max_splits);
    uint chunk = (valid_len + ns_row - 1u) / ns_row;
    uint s_beg = k_start + split_idx * chunk;
    uint s_end = min(k_end, s_beg + chunk);
    const bool active = (split_idx < ns_row) && (s_beg < s_end);

    // ---- 1. writer: row m's K/V -> cache (+ raw -> sconv rings) ----
    if (split_idx == 0u && sgid == 0u) {
        float4 kq, vq;
        dec_kv_row(m, kv_h, d4, lane, fp, k_raw, v_raw, dyn_k, dyn_v, k_sw, v_sw, k_ring, v_ring, kq, vq);
        uint64_t dst;
        device uchar* dk8; device uchar* dv8; device bfloat* dk16; device bfloat* dv16;
        if (fp.is_global != 0u) {
            uint page = pos_q / p.kv_page_tokens;
            uint slot = pos_q - page * p.kv_page_tokens;
            dst = (uint64_t(slot) * p.num_kv_heads + kv_h) * p.head_dim + d4;
            dk8 = (device uchar*)(page_table[page].k_addr); dv8 = (device uchar*)(page_table[page].v_addr);
        } else {
            uint slot = pos_q & (p.kv_page_tokens - 1u);
            dst = (uint64_t(slot) * p.num_kv_heads + kv_h) * p.head_dim + d4;
            dk8 = (device uchar*)swa_k; dv8 = (device uchar*)swa_v;
        }
        dk16 = (device bfloat*)dk8; dv16 = (device bfloat*)dv8;
        if (p.kv_is_fp8 != 0u) {
            dk8[dst] = f32_to_e4m3fn(kq.x); dk8[dst + 1] = f32_to_e4m3fn(kq.y);
            dk8[dst + 2] = f32_to_e4m3fn(kq.z); dk8[dst + 3] = f32_to_e4m3fn(kq.w);
            dv8[dst] = f32_to_e4m3fn(vq.x); dv8[dst + 1] = f32_to_e4m3fn(vq.y);
            dv8[dst + 2] = f32_to_e4m3fn(vq.z); dv8[dst + 3] = f32_to_e4m3fn(vq.w);
        } else {
            dk16[dst] = bfloat(kq.x); dk16[dst + 1] = bfloat(kq.y); dk16[dst + 2] = bfloat(kq.z); dk16[dst + 3] = bfloat(kq.w);
            dv16[dst] = bfloat(vq.x); dv16[dst + 1] = bfloat(vq.y); dv16[dst + 2] = bfloat(vq.z); dv16[dst + 3] = bfloat(vq.w);
        }
        uint64_t rs = uint64_t((fp.ring_pos + m) & (fp.ring_cap - 1u)) * kv_dim + kv_h * p.head_dim + d4;
        uint64_t rr = uint64_t(m) * kv_dim + kv_h * p.head_dim + d4;
        for (uint i = 0; i < 4u; ++i) {
            k_ring[rs + i] = k_raw[rr + i];
            v_ring[rs + i] = v_raw[rr + i];
        }
    }

    float4 o_reg[3];
    float  m_reg[3], l_reg[3];
    for (uint g = 0; g < 3u; ++g) { o_reg[g] = float4(0.0f); m_reg[g] = -INFINITY; l_reg[g] = 0.0f; }

    if (active) {
        // ---- 2. batch positions in [s_beg, s_end): K/V on the fly (cache-roundtripped) ----
        uint jb = (s_end > pos0) ? (max(s_beg, pos0) - pos0) : 0u;
        uint je = (s_end > pos0) ? (s_end - pos0) : 0u;
        for (uint j = jb + sgid; j < je; j += 4u) {
            float4 kq, vq;
            dec_kv_row(j, kv_h, d4, lane, fp, k_raw, v_raw, dyn_k, dyn_v, k_sw, v_sw, k_ring, v_ring, kq, vq);
            bk[j][lane] = float4(dec_kv_roundtrip(kq.x, p.kv_is_fp8), dec_kv_roundtrip(kq.y, p.kv_is_fp8),
                                 dec_kv_roundtrip(kq.z, p.kv_is_fp8), dec_kv_roundtrip(kq.w, p.kv_is_fp8));
            bv[j][lane] = float4(dec_kv_roundtrip(vq.x, p.kv_is_fp8), dec_kv_roundtrip(vq.y, p.kv_is_fp8),
                                 dec_kv_roundtrip(vq.z, p.kv_is_fp8), dec_kv_roundtrip(vq.w, p.kv_is_fp8));
        }

        // ---- 3. Q / R prep for the 3 q heads (every SG, identical arithmetic) ----
        float tau = 1.0f;
        if (fp.is_global != 0u) {
            float ratio = max(1.0f, float(pos_q + 1u) / p.log_n_floor);
            tau = 1.0f + p.log_alpha * log(ratio);
        }
        float4 q_reg[3];
        float r_reg[3];
        for (uint g = 0; g < gqa; ++g) {
            uint qh = qh_base + g;
            float4 qv = *(device const float4*)(Q + (m_qh_base + qh) * p.head_dim + d4);
            float4 qs = float4(as_type<bfloat4>(read_u32x2_unaligned(q_scale_b + fp.q_scale_off + (uint64_t(qh) * p.head_dim + d4) * 2ULL)));
            float4 v = qv * qs;
            float q_norm = sqrt(simd_sum(dot(v, v)));
            float q_mult = min(1.0f, p.q_l2_clip / (q_norm + fp.eps)) * tau;
            q_reg[g] = v * q_mult;
            float rv = 0.0f;
            if (lane < p.d_rel) {
                rv = R[(m_qh_base + qh) * p.d_rel + lane]
                   * float(read_bf16_unaligned(rel_scale_b + fp.rel_scale_off + (uint64_t(qh) * p.d_rel + lane) * 2ULL));
            }
            float r_norm = sqrt(simd_sum(rv * rv));
            float r_mult = min(1.0f, p.rel_l2_clip / (r_norm + fp.eps)) * tau;
            r_reg[g] = rv * r_mult;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- 4. split-KV online softmax (same loop as dec_attn_split_f32) ----
        device const uchar* rel_p = rel_proj_b + fp.rel_off;
        for (uint t = s_beg + sgid; t < s_end; t += 4u) {
            float4 k_vec, v_vec;
            if (t >= pos0) {
                k_vec = bk[t - pos0][lane];
                v_vec = bv[t - pos0][lane];
            } else {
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
                k_vec = dec_load_kv_vec4(k_base, elem_off, p.kv_is_fp8);
                v_vec = dec_load_kv_vec4(v_base, elem_off, p.kv_is_fp8);
            }
            uint dist = pos_q - t;
            float rel_w = 0.0f;
            if (dist < p.rel_extent && lane < p.d_rel) {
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
        for (uint g = 0; g < gqa; ++g) {
            if (lane == 0) { tg_m[g][sgid] = m_reg[g]; tg_l[g][sgid] = l_reg[g]; }
            tg_o[g][sgid][lane] = o_reg[g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid < gqa) {
            uint g = sgid;
            uint64_t mqh = m_qh_base + qh_base + g;
            float mg = -INFINITY;
            for (uint s = 0; s < 4u; ++s) mg = max(mg, tg_m[g][s]);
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
    } else if (tid < gqa) {
        uint64_t mqh = m_qh_base + qh_base + tid;
        split_m[mqh * num_splits + split_idx] = -INFINITY;
        split_l[mqh * num_splits + split_idx] = 0.0f;
    }

    // ---- 5. last split TG of (m, kv_h): merge splits + sink + output gate ----
    // With a single split this TG is the only one of (m, kv_h): no counter round trip (ctr stays 0).
    threadgroup_barrier(mem_flags::mem_device);
    if (!MERGE_V || num_splits > 1u) {
        if (tid == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            uint prev = atomic_fetch_add_explicit(ctr + (m * p.num_kv_heads + kv_h), 1u, memory_order_relaxed);
            is_last = (prev == num_splits - 1u) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_last == 0u) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (tid == 0u) atomic_store_explicit(ctr + (m * p.num_kv_heads + kv_h), 0u, memory_order_relaxed);
    }
    if (sgid >= gqa) return;
    {
        uint64_t mqh = m_qh_base + qh_base + sgid;
        DEC_TAILQ const float* vm = (DEC_TAILQ const float*)split_m;
        DEC_TAILQ const float* vl = (DEC_TAILQ const float*)split_l;
        DEC_TAILQ const float4* vo4 = (DEC_TAILQ const float4*)split_o;
        float s_logit = sink[mqh];
        float lg;
        float4 og = float4(0.0f);
        if (MERGE_V && num_splits <= 64u) {
        // Constant-depth merge (num_splits <= 64): lane l holds splits l and l + 32, so the m / l loads
        // are 2 independent rounds and the max is one simd_max (exact and order-free for finite m).
        // Every w_s = exp(m_s - mg) is the same expression as the serial merge, and lg / og accumulate
        // in the same s order with the same ls > 0 skip => bit-identical to the serial merge below.
        const uint s0 = lane, s1 = lane + 32u;
        const float ms0 = (s0 < num_splits) ? vm[mqh * num_splits + s0] : -INFINITY;
        const float ms1 = (s1 < num_splits) ? vm[mqh * num_splits + s1] : -INFINITY;
        const float ls0 = (s0 < num_splits) ? vl[mqh * num_splits + s0] : 0.0f;
        const float ls1 = (s1 < num_splits) ? vl[mqh * num_splits + s1] : 0.0f;
        const float mg = max(s_logit, simd_max(max(ms0, ms1)));
        const float w0 = exp(ms0 - mg);
        const float w1 = exp(ms1 - mg);
        lg = exp(s_logit - mg);
        for (uint s = 0; s < num_splits; ++s) {
            const bool lo = s < 32u;   // uniform across the SG
            const float ls = simd_shuffle(lo ? ls0 : ls1, ushort(s & 31u));
            const float w = simd_shuffle(lo ? w0 : w1, ushort(s & 31u));
            float4 os = vo4[((mqh * num_splits + s) * p.head_dim + d4) >> 2];
            if (ls > 0.0f) {
                lg += ls * w;
                og += os * w;
            }
        }
        } else {
        float mg = s_logit;
        for (uint s = 0; s < num_splits; ++s) mg = max(mg, vm[mqh * num_splits + s]);
        lg = exp(s_logit - mg);
        for (uint s = 0; s < num_splits; ++s) {
            // loads hoisted above the branch so they pipeline; arithmetic and order unchanged
            float ls = vl[mqh * num_splits + s];
            float ms = vm[mqh * num_splits + s];
            float4 os = vo4[((mqh * num_splits + s) * p.head_dim + d4) >> 2];
            if (ls > 0.0f) {
                float w = exp(ms - mg);
                lg += ls * w;
                og += os * w;
            }
        }
        }
        float inv_l = 1.0f / (lg + 1e-20f);
        float4 g_vec = *(device const float4*)(gate + mqh * p.head_dim + d4);
        float4 sig_g = float4(sigmoid_f32(g_vec.x), sigmoid_f32(g_vec.y), sigmoid_f32(g_vec.z), sigmoid_f32(g_vec.w));
        *(device float4*)(out + mqh * p.head_dim + d4) = (og * inv_l) * sig_g;
    }
}

// MERGE_V = true: constant-depth split merge + no counter round trip for 1 split (default);
// dec_attn_fused_serial_f32 keeps the serial merge (INK_ATTN_MERGE=0). Bit-identical outputs.
#define DEC_ATTN_FUSED_KERNEL(NAME_, MV_)                                                          \
kernel void NAME_(                                                                                 \
    device const float* Q [[buffer(0)]], device const float* R [[buffer(1)]],                     \
    device const uchar* rel_proj_b [[buffer(2)]], device const uchar* q_scale_b [[buffer(3)]],    \
    device const uchar* rel_scale_b [[buffer(4)]], device const float* k_raw [[buffer(5)]],       \
    device const float* v_raw [[buffer(6)]], device const float* dyn_k [[buffer(7)]],             \
    device const float* dyn_v [[buffer(8)]], device const uchar* k_sw [[buffer(9)]],              \
    device const uchar* v_sw [[buffer(10)]], device float* k_ring [[buffer(11)]],                 \
    device float* v_ring [[buffer(12)]], device void* swa_k [[buffer(13)]],                       \
    device void* swa_v [[buffer(14)]], device const InkKvPageEntry* page_table [[buffer(15)]],    \
    device float* split_m [[buffer(16)]], device float* split_l [[buffer(17)]],                   \
    device float* split_o [[buffer(18)]], device const float* sink [[buffer(19)]],                \
    device const float* gate [[buffer(20)]], device float* out [[buffer(21)]],                    \
    device atomic_uint* ctr [[buffer(22)]], constant InkDecAttnFusedParams& fp [[buffer(23)]],    \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],       \
    uint lane [[thread_index_in_simdgroup]], uint3 tgid [[threadgroup_position_in_grid]]) {       \
    threadgroup float4 bk[kDecMaxM][32];                                                           \
    threadgroup float4 bv[kDecMaxM][32];                                                           \
    threadgroup float  tg_m[3][4];                                                                 \
    threadgroup float  tg_l[3][4];                                                                 \
    threadgroup float4 tg_o[3][4][32];                                                             \
    threadgroup uint   is_last;                                                                    \
    dec_attn_fused_impl<MV_>(Q, R, rel_proj_b, q_scale_b, rel_scale_b, k_raw, v_raw, dyn_k, dyn_v, \
                             k_sw, v_sw, k_ring, v_ring, swa_k, swa_v, page_table, split_m,        \
                             split_l, split_o, sink, gate, out, ctr, fp, tid, sgid, lane, tgid,    \
                             bk, bv, tg_m, tg_l, tg_o, is_last);                                   \
}
DEC_ATTN_FUSED_KERNEL(dec_attn_fused_f32, true)
DEC_ATTN_FUSED_KERNEL(dec_attn_fused_serial_f32, false)

// =============================================================================
// MessageController stage 2 + the following RMSNorm (weight BF16) in one launch:
// out_j = (1 - tanh(h W_f^T)) * x_j + tanh(h W_g^T) * msg_j (same as controller_apply_3_f32),
// then the LAST TG of (j, m) writes norm_dst_j[m] = RMSNorm(out_j[m]) * w_j.
// Grid = ((D + 127) / 128, M, count), TG = 128.
// =============================================================================
struct InkCtrlNormParams {
    uint64_t norm_w_addrs[3];
    uint64_t norm_dst_addrs[3];
};

kernel void dec_ctrl_apply_norm_f32(
    device const float*        hidden3 [[buffer(0)]],
    constant InkCtrl3Params&   p       [[buffer(1)]],
    constant InkCtrlNormParams& np     [[buffer(2)]],
    device atomic_uint*        ctr     [[buffer(3)]],   // [3 * 8] self-resetting
    uint  tid                          [[thread_index_in_threadgroup]],
    uint  sgid                         [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint3 ntg                          [[threadgroups_per_grid]]
) {
    uint d = tgid.x * 128u + tid;
    uint m = tgid.y;
    uint j = tgid.z;
    threadgroup float h_shared[64];
    threadgroup float sg_s[4];
    threadgroup uint is_last;
    if (tid < p.rank) h_shared[tid] = hidden3[(uint64_t(j) * p.M + m) * p.rank + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out = (device float*)(p.out_addrs[j]);
    if (d < p.D) {
        uint64_t row_off = uint64_t(d) * uint64_t(p.rank) * 2ULL;
        device const uchar* fpp = (device const uchar*)(p.forget_addrs[j]) + row_off;
        device const uchar* gpp = (device const uchar*)(p.gain_addrs[j]) + row_off;
        float f_acc = 0.0f;
        float g_acc = 0.0f;
        for (uint k = 0; k < p.rank; k += 8u) {
            float4 h0 = *(threadgroup const float4*)(h_shared + k);
            float4 h1 = *(threadgroup const float4*)(h_shared + k + 4u);
            uint4 fb = read_u32x4_unaligned(fpp + uint64_t(k) * 2ULL);
            f_acc += dot(float4(as_type<bfloat4>(fb.xy)), h0) + dot(float4(as_type<bfloat4>(fb.zw)), h1);
            uint4 gb = read_u32x4_unaligned(gpp + uint64_t(k) * 2ULL);
            g_acc += dot(float4(as_type<bfloat4>(gb.xy)), h0) + dot(float4(as_type<bfloat4>(gb.zw)), h1);
        }
        uint64_t idx = uint64_t(m) * p.D + d;
        device const float* x = (device const float*)(p.x_addrs[j]);
        device const float* msg = (device const float*)(p.msg_addrs[j]);
        out[idx] = (1.0f - tanh(f_acc)) * x[idx] + tanh(g_acc) * msg[idx];
    }

    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint prev = atomic_fetch_add_explicit(ctr + (j * 8u + m), 1u, memory_order_relaxed);
        is_last = (prev == ntg.x - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) atomic_store_explicit(ctr + (j * 8u + m), 0u, memory_order_relaxed);

    DEC_TAILQ const float* vo = (DEC_TAILQ const float*)(out + uint64_t(m) * p.D);
    float sq = 0.0f;
    for (uint e = tid; e < p.D; e += 128u) { float v = vo[e]; sq += v * v; }
    float s = simd_sum(sq);
    if (lane == 0u) sg_s[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3])) / float(p.D) + p.eps);
    device const uchar* w = (device const uchar*)(np.norm_w_addrs[j]);
    device float* dst = (device float*)(np.norm_dst_addrs[j]) + uint64_t(m) * p.D;
    for (uint e = tid; e < p.D; e += 128u) {
        dst[e] = vo[e] * inv * float(read_bf16_unaligned(w + uint64_t(e) * 2ULL));
    }
}

// =============================================================================
// Decode latency kernels (spec §6.4, re-baseline A + B). The decode path (M <= 8) used to run
// AttnRes, RMSNorm and the controller apply from ops.metal, which compiles with relaxed math;
// these copies compile under this file's safe math like every other decode kernel, so later
// fusions can inline the same bodies here and stay bit-identical to the unfused kernels.
// Every kernel computes one row per TG (or per (tile, part, row)) with M-independent code.
// =============================================================================

struct DecAttnResScratch {
    float sg_sq[8][32];
    float sg_dot[8][4][32];
    float weights[4][8];
    float norm_inv[4];
};

// Phase 2 of AttnRes (shared by both bodies): SG 0 turns the nsg per-SG partial sums into inv_rms,
// logits, softmax and the effective weights sh.weights[q][s] = softmax_q(s) * inv_rms(s).
static inline void dec_attn_res_weights(threadgroup DecAttnResScratch& sh, constant InkAttnResParams& p,
                                        uint n_states, uint n_queries, uint nsg, uint sgid, uint lane) {
    if (sgid == 0u) {
        float inv_sqrt_d = rsqrt(float(p.D));
        uint q = lane >> 3;  // 0..3
        uint s = lane & 7u;  // 0..7
        float irms = 0.0f;
        float logit = -INFINITY;
        if (s < n_states) {
            float tot = 0.0f;
            for (uint g = 0; g < nsg; ++g) tot += sh.sg_sq[s][g];
            irms = rsqrt(tot / float(p.D) + p.eps);
            if (q < n_queries) {
                float dtot = 0.0f;
                for (uint g = 0; g < nsg; ++g) dtot += sh.sg_dot[s][q][g];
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
}

// Deferred MoE tail (xin, spec section 6.5) of row m, channels d..d+3: what the previous visit's down_fr
// tail (= dec_moe_reduce_sconv_f32) would have stored to x / the ring, from the plain down's expert_out:
//  u3_r = 0 + expert_out[r, k = 0] + ... + expert_out[r, k = top_k - 1] (k in order, per channel);
//  rows r < 0 (before this launch) read u3 from ring slot ring_pos + r;
//  x = dec_mlp_sconv_val(w, u3_{m-3}, u3_{m-2}, u3_{m-1}, u3_m) (+ res_in when update_state & 2).
// Same operands, same expression, same order per channel => bitwise the stored x / ring. Row m
// recomputes u3 of rows m-3..m-1 itself, so it never depends on M. Stores x_out (+ aux_out) and, when
// update_state & 1, u3_m to ring slot ring_pos + m (written slots ring_pos..+M-1 and read slots
// ring_pos-3..-1 are disjoint for ring_cap >= M + 3). eo / ring / res_in / x_out / aux_out are
// engine buffers at offset 0 (16-byte aligned rows: D % 4 == 0); sw is a zero-copy weight address.
// st = false: compute only (redundant copies in the fused kernels of section 6.6; one TG per row stores).
static inline float4 dec_xin_tail(constant InkXinParams& xp, uint d, uint m, bool st = true) {
    constexpr uint TK = 8;   // top_k (host-checked); a constant trip count lets each row's 8 loads issue together
    const uint64_t D = xp.D;
    const uint mask = xp.ring_cap - 1u;
    device const uchar* swp = (device const uchar*)(xp.sw) + uint64_t(d) * 8ULL;
    uint2 wb[4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) wb[i] = read_u32x2_unaligned(swp + 8ULL * i);
    device const float* eo = (device const float*)(xp.eo);
    device const float* ring = (device const float*)(xp.ring);
    float4 u[4];   // u3 of rows m-3, m-2, m-1, m (the branch is uniform per TG)
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        if (m + j >= 3u) {
            device const float* ep = eo + (uint64_t(m + j - 3u) * TK) * D + d;
            float4 a = float4(0.0f);
            #pragma unroll
            for (uint k = 0; k < TK; ++k) a += *(device const float4*)(ep + uint64_t(k) * D);
            u[j] = a;
        } else {
            u[j] = *(device const float4*)(ring + uint64_t((xp.ring_pos + m + j - 3u) & mask) * D + d);
        }
    }
    const uint64_t idx = uint64_t(m) * D + d;
    const float4 rv = *(device const float4*)((device const float*)(xp.res_in) + idx);
    float4 val;
    val.x = dec_mlp_sconv_val(float4(as_type<bfloat4>(wb[0])), u[0].x, u[1].x, u[2].x, u[3].x);
    val.y = dec_mlp_sconv_val(float4(as_type<bfloat4>(wb[1])), u[0].y, u[1].y, u[2].y, u[3].y);
    val.z = dec_mlp_sconv_val(float4(as_type<bfloat4>(wb[2])), u[0].z, u[1].z, u[2].z, u[3].z);
    val.w = dec_mlp_sconv_val(float4(as_type<bfloat4>(wb[3])), u[0].w, u[1].w, u[2].w, u[3].w);
    if ((xp.update_state & 2u) != 0u) {
        val += rv;
    }
    if (!st) return val;
    *(device float4*)((device float*)(xp.x_out) + idx) = val;
    if (xp.aux_out != 0) *(device float4*)((device float*)(xp.aux_out) + idx) = val;
    if ((xp.update_state & 1u) != 0u) {
        *(device float4*)((device float*)(xp.ring) + uint64_t((xp.ring_pos + m) & mask) * D + d) = u[3];
    }
    return val;
}

// AttnRes over n_states [M, D] states with n_queries queries (one TG per row m), in two bodies that
// perform the same operations in the same order (partials start at 0 and add one dot per state, the SG
// partials are summed serially), so they are bitwise equal (test_decode_invariance checks every shape
// against the generic body). The generic body runs 1024 threads, of which 576 hold data for D = 2304:
// its 14 idle SGs only add +0.0 to the serial sums, which leaves every sum unchanged (sums of squares
// are never -0; a -0 dot total only reaches exp() as +-0), so the 576-thread burst body sums 18 partials.
//  NORM: output q is RMSNorm(y_q) * w (w = norm_w_base + norm_w_off, or nw->w[q] when PERQ);
//  PERQ: output q goes to nw->dst[q] + m * D instead of out + (q * M + m) * D.
// NORM / PERQ / NS / NQ are literal constants at every call site (a bool template here crashed the
// pipeline compiler with XPC_ERROR_CONNECTION_INTERRUPTED on macOS 27.3, so they are plain arguments).
//
// Burst body: TG = 576, D = 2304 and exactly NS states / NQ queries (host-checked). Thread tid owns
// float4 tid and issues every query / state / norm-weight load before any arithmetic; y is combined and
// normed from registers (no device read-back), all queries' norms share one pair of barriers. One kernel
// per (NQ, NS) keeps the register footprint to what the shape needs (holding 5 states + 4 queries for
// every shape cost ~0.3-0.5 us per launch at 1-2 states).
//  XIN: the last state (x) is not loaded but materialized by dec_xin_tail from the previous visit's
//  expert_out (and stored when XST); the AttnRes then uses exactly the value the unfused kernel would load.
//  xs (fused kernels of section 6.6, NQ == 1 only): the output row is also written to threadgroup xs[D]
//  (the same floats); DEV = false skips the device store (all but one TG of a row compute redundantly).
static inline void dec_attn_res_burst(
    uint                NS,
    uint                NQ,
    bool                NORM,
    bool                PERQ,
    bool                XIN,
    constant InkXinParams* xp,      // XIN only (else unused)
    device const uchar* q_base,
    uint64_t            q_off,
    device float*       out,
    constant InkAttnResParams& p,
    device const uchar* norm_w_base,
    uint64_t            norm_w_off,
    constant InkAttnResNormW* nw,   // PERQ only (else unused)
    threadgroup DecAttnResScratch& sh,
    uint                tid,
    uint                sgid,
    uint                lane,
    uint                m,
    threadgroup float*  xs = nullptr,
    bool                DEV = true,
    bool                XST = true
) {
    constexpr uint NSG = 18;        // 576 threads = D / 4 for D = 2304
    const uint d = tid << 2;
    const uint64_t boff = uint64_t(d) * 4ULL;
    const uint64_t q_stride_b = uint64_t(p.q_stride_elems) * 4ULL;
    float4 qv[4], kv[5], acc[4];
    uint2 wn[4];
    for (uint q = 0; q < NQ; ++q) {
        qv[q] = as_type<float4>(read_u32x4_unaligned(q_base + q_off + uint64_t(q) * q_stride_b + boff));
    }
    for (uint s = 0; s < (XIN ? NS - 1u : NS); ++s) {
        device const float* sp = (device const float*)(p.state_addrs[s]) + uint64_t(m) * p.D + d;
        kv[s] = float4(sp[0], sp[1], sp[2], sp[3]);
    }
    if (XIN) kv[NS - 1u] = dec_xin_tail(*xp, d, m, XST);
    if (NORM) {
        for (uint q = 0; q < (PERQ ? NQ : 1u); ++q) {
            device const uchar* wp = PERQ ? (device const uchar*)(nw->w[q]) : (norm_w_base + norm_w_off);
            wn[q] = read_u32x2_unaligned(wp + uint64_t(d) * 2ULL);
        }
    }

    // 1. per state: ||state||^2 and the query dots
    for (uint s = 0; s < NS; ++s) {
        float sq = 0.0f;
        sq += dot(kv[s], kv[s]);
        float sum_sq = simd_sum(sq);
        float sd[4];
        for (uint q = 0; q < NQ; ++q) {
            float qd = 0.0f;
            qd += dot(kv[s], qv[q]);
            sd[q] = simd_sum(qd);
        }
        if (lane == 0u) {
            sh.sg_sq[s][sgid] = sum_sq;
            for (uint q = 0; q < NQ; ++q) sh.sg_dot[s][q][sgid] = sd[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dec_attn_res_weights(sh, p, NS, NQ, NSG, sgid, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. weighted combination from registers
    for (uint q = 0; q < NQ; ++q) {
        acc[q] = float4(0.0f);
        for (uint s = 0; s < NS; ++s) acc[q] += sh.weights[q][s] * kv[s];
    }
    if (!NORM) {
        for (uint q = 0; q < NQ; ++q) {
            if (DEV) {
                device float* yq = out + (uint64_t(q) * p.M + m) * p.D + d;
                yq[0] = acc[q].x; yq[1] = acc[q].y; yq[2] = acc[q].z; yq[3] = acc[q].w;
            }
            if (xs != nullptr) *(threadgroup float4*)(xs + d) = acc[q];
        }
        return;
    }
    // 4. RMSNorm of every output (per query: same partials, same serial SG sum as the generic body)
    for (uint q = 0; q < NQ; ++q) {
        float y_sq = 0.0f;
        y_sq += dot(acc[q], acc[q]);
        float ssq = simd_sum(y_sq);
        if (lane == 0u) sh.sg_sq[q][sgid] = ssq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NQ) {
        float tot = 0.0f;
        for (uint g = 0; g < NSG; ++g) tot += sh.sg_sq[tid][g];
        sh.norm_inv[tid] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < NQ; ++q) {
        float n_inv = sh.norm_inv[q];
        float4 bw = float4(as_type<bfloat4>(wn[PERQ ? q : 0u]));
        device float* yq = (PERQ ? (device float*)(nw->dst[q]) + uint64_t(m) * p.D
                                 : out + (uint64_t(q) * p.M + m) * p.D) + d;
        float4 y;
        y.x = acc[q].x * (n_inv * bw.x);
        y.y = acc[q].y * (n_inv * bw.y);
        y.z = acc[q].z * (n_inv * bw.z);
        y.w = acc[q].w * (n_inv * bw.w);
        if (DEV) {
            yq[0] = y.x; yq[1] = y.y; yq[2] = y.z; yq[3] = y.w;
        }
        if (xs != nullptr) *(threadgroup float4*)(xs + d) = y;
    }
}

// Generic body: any D, n_states <= 8, n_queries <= 4 (loop form of ops.metal attn_res_core_1k).
static inline void dec_attn_res_generic(
    bool                NORM,
    bool                PERQ,
    device const uchar* q_base,
    uint64_t            q_off,
    device float*       out,
    constant InkAttnResParams& p,
    device const uchar* norm_w_base,
    uint64_t            norm_w_off,
    constant InkAttnResNormW* nw,   // PERQ only (else unused)
    threadgroup DecAttnResScratch& sh,
    uint                tid,
    uint                sgid,
    uint                lane,
    uint                m
) {
    constexpr uint MAX_STATES = 8;
    constexpr uint MAX_QUERIES = 4;
    uint n_states = min(p.n_states, MAX_STATES);
    uint n_queries = min(p.n_queries, MAX_QUERIES);
    uint64_t q_stride_b = uint64_t(p.q_stride_elems) * 4ULL;
    device const uchar* qp0 = q_base + q_off;
    device const uchar* qp1 = (n_queries > 1u) ? (qp0 + q_stride_b) : qp0;
    device const uchar* qp2 = (n_queries > 2u) ? (qp0 + 2ULL * q_stride_b) : qp0;
    device const uchar* qp3 = (n_queries > 3u) ? (qp0 + 3ULL * q_stride_b) : qp0;
    uint d4_cnt = p.D >> 2;
    uint d_tail = d4_cnt << 2;
    uint tail_cnt = p.D - d_tail;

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
    dec_attn_res_weights(sh, p, n_states, n_queries, 32u, sgid, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!NORM) {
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
        return;
    }
    for (uint q = 0; q < n_queries; ++q) {
        device const uchar* nwp = PERQ ? (device const uchar*)(nw->w[q]) : (norm_w_base + norm_w_off);
        device float* yq = PERQ ? (device float*)(nw->dst[q]) + uint64_t(m) * p.D : out + (uint64_t(q) * p.M + m) * p.D;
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
            bfloat4 bw = as_type<bfloat4>(read_u32x2_unaligned(nwp + uint64_t(d) * 2ULL));
            yq[d]      *= n_inv * float(bw.x);
            yq[d + 1u] *= n_inv * float(bw.y);
            yq[d + 2u] *= n_inv * float(bw.z);
            yq[d + 3u] *= n_inv * float(bw.w);
        }
        if (tid < tail_cnt) {
            uint d = d_tail + tid;
            yq[d] *= n_inv * float(read_bf16_unaligned(nwp + uint64_t(d) * 2ULL));
        }
    }
}

// Kernels, grid = (M) x 1024 (generic) / (M) x 576 (burst). Buffers: dec_attn_res_1k*: 0 q_base, 1 out, 2 params;
// dec_attn_res_norm_1k*: 0 q_base, 1 norm_w_base, 2 out, 3 params, 4 norm_w_off;
// dec_attn_res_qkvnorm_1k*: 0 q_base, 1 params, 2 InkAttnResNormW (3 queries, per-query norm).
// Generic names take any shape; _q{NQ}_s{NS} / _s{NS} names are the burst body for D = 2304 and
// exactly NS states (the host picks by n_states / n_queries, never by M).
#define DEC_AR_ARGS_PLAIN                                                                                   \
    device const uchar* q_base [[buffer(0)]], device float* out [[buffer(1)]],                              \
    constant InkAttnResParams& p [[buffer(2)]],                                                             \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],                 \
    uint lane [[thread_index_in_simdgroup]], uint m [[threadgroup_position_in_grid]]
#define DEC_AR_ARGS_NORM                                                                                    \
    device const uchar* q_base [[buffer(0)]], device const uchar* norm_w_base [[buffer(1)]],                \
    device float* out [[buffer(2)]], constant InkAttnResParams& p [[buffer(3)]],                            \
    constant uint64_t& norm_w_off [[buffer(4)]],                                                            \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],                 \
    uint lane [[thread_index_in_simdgroup]], uint m [[threadgroup_position_in_grid]]
#define DEC_AR_ARGS_QKV                                                                                     \
    device const uchar* q_base [[buffer(0)]], constant InkAttnResParams& p [[buffer(1)]],                   \
    constant InkAttnResNormW& nw [[buffer(2)]],                                                             \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],                 \
    uint lane [[thread_index_in_simdgroup]], uint m [[threadgroup_position_in_grid]]

kernel void dec_attn_res_1k_f32(DEC_AR_ARGS_PLAIN) {
    threadgroup DecAttnResScratch sh;
    if (m >= p.M) return;
    dec_attn_res_generic(false, false, q_base, p.q_offset, out, p, q_base, 0, (constant InkAttnResNormW*)&p,
                         sh, tid, sgid, lane, m);
}
kernel void dec_attn_res_norm_1k_f32(DEC_AR_ARGS_NORM) {
    threadgroup DecAttnResScratch sh;
    if (m >= p.M) return;
    dec_attn_res_generic(true, false, q_base, p.q_offset, out, p, norm_w_base, norm_w_off,
                         (constant InkAttnResNormW*)&p, sh, tid, sgid, lane, m);
}
kernel void dec_attn_res_qkvnorm_1k_f32(DEC_AR_ARGS_QKV) {
    threadgroup DecAttnResScratch sh;
    if (m >= p.M) return;
    dec_attn_res_generic(true, true, q_base, p.q_offset, nullptr, p, q_base, 0, &nw, sh, tid, sgid, lane, m);
}

#define DEC_AR_BURST_PLAIN(NQ_, NS_)                                                                        \
kernel void dec_attn_res_1k_q##NQ_##_s##NS_##_f32(DEC_AR_ARGS_PLAIN) {                                     \
    threadgroup DecAttnResScratch sh;                                                                       \
    if (m >= p.M) return;                                                                                   \
    dec_attn_res_burst(NS_, NQ_, false, false, false, (constant InkXinParams*)&p, q_base, p.q_offset, out, \
                       p, q_base, 0,                                                                        \
                       (constant InkAttnResNormW*)&p, sh, tid, sgid, lane, m);                              \
}
#define DEC_AR_BURST_NORMS(NS_)                                                                             \
kernel void dec_attn_res_norm_1k_s##NS_##_f32(DEC_AR_ARGS_NORM) {                                          \
    threadgroup DecAttnResScratch sh;                                                                       \
    if (m >= p.M) return;                                                                                   \
    dec_attn_res_burst(NS_, 1u, true, false, false, (constant InkXinParams*)&p, q_base, p.q_offset, out,   \
                       p, norm_w_base, norm_w_off,                                                          \
                       (constant InkAttnResNormW*)&p, sh, tid, sgid, lane, m);                              \
}                                                                                                           \
kernel void dec_attn_res_qkvnorm_1k_s##NS_##_f32(DEC_AR_ARGS_QKV) {                                        \
    threadgroup DecAttnResScratch sh;                                                                       \
    if (m >= p.M) return;                                                                                   \
    dec_attn_res_burst(NS_, 3u, true, true, false, (constant InkXinParams*)&p, q_base, p.q_offset, nullptr, \
                       p, q_base, 0, &nw,                                                                   \
                       sh, tid, sgid, lane, m);                                                             \
}
// xin variants (spec section 6.5): the burst kernels + buffer(5) InkXinParams; the last state (x) is
// materialized from the previous visit's expert_out (dec_xin_tail) instead of loaded.
#define DEC_AR_XIN_ARG , constant InkXinParams& xp [[buffer(5)]]
#define DEC_AR_XIN_PLAIN(NQ_, NS_)                                                                          \
kernel void dec_attn_res_xin_1k_q##NQ_##_s##NS_##_f32(DEC_AR_ARGS_PLAIN DEC_AR_XIN_ARG) {                  \
    threadgroup DecAttnResScratch sh;                                                                       \
    if (m >= p.M) return;                                                                                   \
    dec_attn_res_burst(NS_, NQ_, false, false, true, &xp, q_base, p.q_offset, out, p, q_base, 0,           \
                       (constant InkAttnResNormW*)&p, sh, tid, sgid, lane, m);                              \
}
#define DEC_AR_XIN_NORMS(NS_)                                                                               \
kernel void dec_attn_res_norm_xin_1k_s##NS_##_f32(DEC_AR_ARGS_NORM DEC_AR_XIN_ARG) {                       \
    threadgroup DecAttnResScratch sh;                                                                       \
    if (m >= p.M) return;                                                                                   \
    dec_attn_res_burst(NS_, 1u, true, false, true, &xp, q_base, p.q_offset, out, p, norm_w_base,           \
                       norm_w_off, (constant InkAttnResNormW*)&p, sh, tid, sgid, lane, m);                  \
}                                                                                                           \
kernel void dec_attn_res_qkvnorm_xin_1k_s##NS_##_f32(DEC_AR_ARGS_QKV DEC_AR_XIN_ARG) {                     \
    threadgroup DecAttnResScratch sh;                                                                       \
    if (m >= p.M) return;                                                                                   \
    dec_attn_res_burst(NS_, 3u, true, true, true, &xp, q_base, p.q_offset, nullptr, p, q_base, 0, &nw,     \
                       sh, tid, sgid, lane, m);                                                             \
}
#define DEC_AR_BURST_ALL(NS_) DEC_AR_BURST_PLAIN(1, NS_) DEC_AR_BURST_PLAIN(3, NS_) DEC_AR_BURST_NORMS(NS_) \
    DEC_AR_XIN_PLAIN(1, NS_) DEC_AR_XIN_PLAIN(3, NS_) DEC_AR_XIN_NORMS(NS_)
DEC_AR_BURST_ALL(1)
DEC_AR_BURST_ALL(2)
DEC_AR_BURST_ALL(3)
DEC_AR_BURST_ALL(4)
DEC_AR_BURST_ALL(5)

// RMSNorm with weight (verbatim ops.metal rmsnorm_f32, safe math). Grid = (M) x 256.
kernel void dec_rmsnorm_f32(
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

// Controller stage 2 (ops.metal controller_apply_3_f32 at rank 64, safe math):
// out_j[m, d] = (1 - tanh(h W_f[d]^T)) * x_j + tanh(h W_g[d]^T) * msg_j.
// (Issuing all 16 weight loads before the dots measured +0.28 ms/token in the engine (+0.1-0.5 us per
//  launch in isolation), so the k loop keeps its interleaved load/dot form; RANK is a constant.)
// Grid = ((D + 127) / 128, M, count), TG = 128. Host uses it only for rank == 64.
kernel void dec_ctrl_apply_f32(
    device const float*      hidden3 [[buffer(0)]], // [count, M, 64]
    constant InkCtrl3Params& p       [[buffer(1)]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint3 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr uint RANK = 64;
    uint d = tgid.x * 128u + tid;
    uint m = tgid.y;
    uint j = tgid.z;
    if (m >= p.M || j >= 3u) return;

    threadgroup float h_shared[RANK];
    if (tid < RANK) {
        h_shared[tid] = hidden3[(uint64_t(j) * p.M + m) * RANK + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= p.D) return;
    uint64_t row_off = uint64_t(d) * uint64_t(RANK) * 2ULL;
    device const uchar* fp = (device const uchar*)(p.forget_addrs[j]) + row_off;
    device const uchar* gp = (device const uchar*)(p.gain_addrs[j]) + row_off;

    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (uint k = 0; k < RANK; k += 8u) {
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

// Controller stage 1, wide (re-baseline B): hidden[(j*M + m)*64 + r] =
//   inv_rms(x)*dot(Wd[r, :D], x) + inv_rms(msg)*dot(Wd[r, D:], msg)  for ROWS rows r per TG.
// TG = 288 threads (9 SGs); thread t owns elements [8t, 8t + 8) of D = 2304 and issues all of its
// x / msg / weight loads in one round. Each value is a per-thread partial -> simd_sum -> serial
// 9-sum over the SGs in order, so a row's result depends on neither ROWS nor M.
// Grid = (64 / ROWS, count, M). Host asserts D == 2304 and rank == 64.
constant constexpr uint kCtrlDownNSG = 9;   // 288 threads = D / 8

// xs (dec_ar_ctrl_down, spec section 6.6): x row from threadgroup memory instead of p.x_addrs[j] (same
// floats); its TG has 576 threads, of which threads >= 288 (SGs 9..17) only pass the barrier.
template <uint ROWS>
static inline void dec_ctrl_down_w_impl(
    device float* hidden3, constant InkCtrl3Params& p,
    threadgroup float (&part)[2u + 2u * ROWS][kCtrlDownNSG],
    uint tid, uint sgid, uint lane, uint3 tgid, threadgroup const float* xs = nullptr
) {
    constexpr uint NSG = kCtrlDownNSG;
    constexpr uint NV = 2u + 2u * ROWS;
    const uint g = tgid.x;
    const uint j = tgid.y;
    const uint m = tgid.z;
    if (j >= 3u || m >= p.M) return;
    const uint e = tid << 3;
    const uint64_t row_bytes = uint64_t(p.D * 2u) * 2ULL;

    if (tid < NSG * 32u) {
    device const float4* xp = (device const float4*)((device const float*)(p.x_addrs[j]) + uint64_t(m) * p.D + e);
    device const float4* mp = (device const float4*)((device const float*)(p.msg_addrs[j]) + uint64_t(m) * p.D + e);
    device const uchar* wbase = (device const uchar*)(p.down_addrs[j]) + uint64_t(g * ROWS) * row_bytes;
    float4 x0, x1;
    if (xs != nullptr) {
        x0 = *(threadgroup const float4*)(xs + e);
        x1 = *(threadgroup const float4*)(xs + e + 4u);
    } else {
        x0 = xp[0];
        x1 = xp[1];
    }
    float4 m0 = mp[0], m1 = mp[1];
    uint4 wx[ROWS], wm[ROWS];
    for (uint r = 0; r < ROWS; ++r) {
        device const uchar* wrow = wbase + uint64_t(r) * row_bytes;
        wx[r] = read_u32x4_unaligned(wrow + uint64_t(e) * 2ULL);
        wm[r] = read_u32x4_unaligned(wrow + uint64_t(p.D + e) * 2ULL);
    }

    float v[NV];
    v[0] = dot(x0, x0) + dot(x1, x1);
    v[1] = dot(m0, m0) + dot(m1, m1);
    for (uint r = 0; r < ROWS; ++r) {
        v[2u + 2u * r] = dot(float4(as_type<bfloat4>(wx[r].xy)), x0) + dot(float4(as_type<bfloat4>(wx[r].zw)), x1);
        v[3u + 2u * r] = dot(float4(as_type<bfloat4>(wm[r].xy)), m0) + dot(float4(as_type<bfloat4>(wm[r].zw)), m1);
    }
    for (uint i = 0; i < NV; ++i) {
        float s = simd_sum(v[i]);
        if (lane == 0u) part[i][sgid] = s;
    }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ROWS) {
        float tot_sx = 0.0f, tot_sm = 0.0f, tot_dx = 0.0f, tot_dm = 0.0f;
        for (uint s = 0; s < NSG; ++s) {
            tot_sx += part[0][s];
            tot_sm += part[1][s];
            tot_dx += part[2u + 2u * tid][s];
            tot_dm += part[3u + 2u * tid][s];
        }
        float inv_x = rsqrt(tot_sx / float(p.D) + p.eps);
        float inv_m = rsqrt(tot_sm / float(p.D) + p.eps);
        hidden3[(uint64_t(j) * p.M + m) * p.rank + g * ROWS + tid] = inv_x * tot_dx + inv_m * tot_dm;
    }
}

#define DEC_CTRL_DOWN_W(ROWS_)                                                                              \
kernel void dec_ctrl_down_w##ROWS_##_f32(                                                                  \
    device float* hidden3 [[buffer(0)]], constant InkCtrl3Params& p [[buffer(1)]],                          \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],                 \
    uint lane [[thread_index_in_simdgroup]], uint3 tgid [[threadgroup_position_in_grid]]) {                 \
    threadgroup float part[2u + 2u * ROWS_][kCtrlDownNSG];                                                 \
    dec_ctrl_down_w_impl<ROWS_>(hidden3, p, part, tid, sgid, lane, tgid);                                   \
}
DEC_CTRL_DOWN_W(2)
DEC_CTRL_DOWN_W(4)
DEC_CTRL_DOWN_W(8)


// =============================================================================
// Fused decode levels (spec section 6.6). Each kernel below runs an AttnRes (burst body, 576 threads,
// D = 2304, NS states) as a redundant prologue of the level that consumes it: every TG that needs the
// AttnRes row recomputes it into threadgroup memory with the identical inline code (one TG per row also
// stores it to the device buffer the later levels read), then runs the consumer's unchanged body on it.
// Same operands, same operations, same order => bitwise the unfused AttnRes -> barrier -> consumer chain,
// for every M (tested), so the host may pick fused or unfused per M.
// =============================================================================

// Router row of one token with x in threadgroup memory: dec_bf16_router_impl<1>'s arithmetic.
static inline void dec_bf16_router_row_tg(device const uchar* w_base, threadgroup const float* xs, device float* y,
                                          constant InkGemvParams& p, uint lane, uint row) {
    if (row >= p.N) return;
    uint k8_count = p.K >> 3;
    uint64_t row_bytes = uint64_t(p.K) * 2ULL;
    device const uchar* wp = w_base + p.w_offset + uint64_t(row) * row_bytes;
    float acc = 0.0f;
    for (uint k8 = lane; k8 < k8_count; k8 += 32u) {
        uint elem = k8 << 3;
        uint4 wbits = read_u32x4_unaligned(wp + uint64_t(elem) * 2ULL);
        float4 w0 = float4(as_type<bfloat4>(wbits.xy));
        float4 w1 = float4(as_type<bfloat4>(wbits.zw));
        threadgroup const float4* xp = (threadgroup const float4*)(xs + elem);
        float4 xa = xp[0];
        float4 xb = xp[1];
        acc += dot(w0, xa) + dot(w1, xb);
    }
    float s = simd_sum(acc);
    if (lane == 0u) y[row] = s;
}

// mlp AttnRes-norm + router + top-8 plan (no-message visits; replaces dec_attn_res_norm_1k_s{NS} -> barrier
// -> dec_route_plan_nu_m{M}). Grid = (G, M) x 576, TG (g, m): AttnRes-norm of row m into xs (TG g == 0
// stores h_norm row m), router experts [g * N / G, (g + 1) * N / G) of row m (SG s: experts s, s + 18, ..),
// then the route_ctr arrival counter (target G * M, self-resetting); the last TG runs the plan body
// (V4 layout, O(1) grouping, ctl[24]) with 18 SGs. Host: N % G == 0, NS <= 5, D == 2304.
// Buffers: 0 router w, 1 mlp_input_query base, 2 InkAttnResParams, 3 post_attn_layernorm base, 4 norm_off,
// 5 h_norm out, 6 logits, 7 bias base, 8 top_ids, 9 top_weights, 10 groups, 11 InkMoeParams, 12 bias_off,
// 13 route_ctr, 14 InkGemvParams (router), 15 ctl.
#define DEC_AR_ROUTE_KERNEL(NS_)                                                                            \
kernel void dec_ar_route_plan_s##NS_##_f32(                                                                \
    device const uchar* w_base [[buffer(0)]], device const uchar* q_base [[buffer(1)]],                     \
    constant InkAttnResParams& ap [[buffer(2)]], device const uchar* norm_w_base [[buffer(3)]],             \
    constant uint64_t& norm_w_off [[buffer(4)]], device float* h_norm [[buffer(5)]],                        \
    device float* logits [[buffer(6)]], device const uchar* bias_base [[buffer(7)]],                       \
    device uint* top_ids [[buffer(8)]], device float* top_weights [[buffer(9)]],                           \
    device DecMoeGroup* groups [[buffer(10)]], constant InkMoeParams& p [[buffer(11)]],                    \
    constant uint64_t& bias_off [[buffer(12)]], device atomic_uint* ctr [[buffer(13)]],                    \
    constant InkGemvParams& rp [[buffer(14)]], device uint* ctl [[buffer(15)]],                            \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],                 \
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]],                    \
    uint2 ntg [[threadgroups_per_grid]]) {                                                                  \
    threadgroup DecAttnResScratch sh;                                                                       \
    threadgroup float xs[2304];                                                                             \
    threadgroup uint ids_tg[64];                                                                            \
    threadgroup uint first_tg[264];                                                                         \
    threadgroup uint n_unique_tg;                                                                           \
    threadgroup uint is_last;                                                                               \
    const uint g = tg.x, m = tg.y, G = ntg.x;                                                               \
    const float4 bpre = dec_moe_bias_v4(bias_base, bias_off, lane, p.num_experts);                          \
    dec_attn_res_burst(NS_, 1u, true, false, false, (constant InkXinParams*)&ap, q_base, ap.q_offset,       \
                       h_norm, ap, norm_w_base, norm_w_off, (constant InkAttnResNormW*)&ap, sh, tid, sgid, \
                       lane, m, xs, g == 0u);                                                               \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                        \
    const uint ept = rp.N / G;                                                                              \
    for (uint e = sgid; e < ept; e += 18u) {                                                                \
        dec_bf16_router_row_tg(w_base, xs, logits + uint64_t(m) * rp.N, rp, lane, g * ept + e);            \
    }                                                                                                       \
    threadgroup_barrier(mem_flags::mem_device);                                                             \
    if (tid == 0u) {                                                                                        \
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);              \
        uint prev = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);                               \
        is_last = (prev == G * ntg.y - 1u) ? 1u : 0u;                                                       \
    }                                                                                                       \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                        \
    if (is_last == 0u) return;                                                                              \
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);                  \
    if (tid == 0u) atomic_store_explicit(ctr, 0u, memory_order_relaxed);                                    \
    dec_moe_plan_body<true, true>((DEC_TAILQ const float*)logits, bias_base, top_ids, top_weights, groups,  \
                                  p, bias_off, tid, sgid, lane, ids_tg, first_tg, n_unique_tg, ctl, 18u,    \
                                  bpre);                                                                    \
}
DEC_AR_ROUTE_KERNEL(1)
DEC_AR_ROUTE_KERNEL(2)
DEC_AR_ROUTE_KERNEL(3)
DEC_AR_ROUTE_KERNEL(4)
DEC_AR_ROUTE_KERNEL(5)

// AttnRes (+ deferred MoE tail) + wide controller down (message visits; replaces dec_attn_res[_xin]_1k_q{1,3}
// -> barrier -> dec_ctrl_down_w{ROWS}). Grid = (64 / ROWS, count, M) x 576, TG (g, j, m): AttnRes query j
// (q_offset + j * q_stride) of row m into xs (TG g == 0 stores it to c3.x_addrs[j] row m, which the
// controller apply reads), then dec_ctrl_down_w_impl<ROWS> on xs. The per-query AttnRes result does not
// depend on the number of queries of a launch (separate partials, separate 8-lane softmax groups), so query
// j of a 1-query body equals query j of the 3-query kernel. _xin: x is materialized from the previous visit's
// expert_out; only TG (0, 0, m) stores x / aux / the ring push. Buffers: 0 hidden3, 1 InkCtrl3Params,
// 2 query base, 3 InkAttnResParams, 4 InkXinParams (_xin only).
#define DEC_AR_CTRL_BODY(ROWS_, NS_, XIN_, XP_)                                                             \
    threadgroup DecAttnResScratch sh;                                                                       \
    threadgroup float xs[2304];                                                                             \
    threadgroup float part[2u + 2u * ROWS_][kCtrlDownNSG];                                                 \
    const uint g = tgid.x, j = tgid.y, m = tgid.z;                                                          \
    dec_attn_res_burst(NS_, 1u, false, false, XIN_, XP_, q_base,                                            \
                       ap.q_offset + uint64_t(j) * uint64_t(ap.q_stride_elems) * 4ULL,                      \
                       (device float*)(c3.x_addrs[j]), ap, q_base, 0, (constant InkAttnResNormW*)&ap, sh,   \
                       tid, sgid, lane, m, xs, g == 0u, g == 0u && j == 0u);                                \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                        \
    dec_ctrl_down_w_impl<ROWS_>(hidden3, c3, part, tid, sgid, lane, tgid, xs);
#define DEC_AR_CTRL_ARGS                                                                                    \
    device float* hidden3 [[buffer(0)]], constant InkCtrl3Params& c3 [[buffer(1)]],                         \
    device const uchar* q_base [[buffer(2)]], constant InkAttnResParams& ap [[buffer(3)]],                  \
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],                 \
    uint lane [[thread_index_in_simdgroup]], uint3 tgid [[threadgroup_position_in_grid]]
#define DEC_AR_CTRL_KERNEL(ROWS_, NS_)                                                                      \
kernel void dec_ar_ctrl_down_w##ROWS_##_s##NS_##_f32(DEC_AR_CTRL_ARGS) {                                    \
    DEC_AR_CTRL_BODY(ROWS_, NS_, false, (constant InkXinParams*)&ap)                                        \
}                                                                                                           \
kernel void dec_ar_ctrl_down_xin_w##ROWS_##_s##NS_##_f32(DEC_AR_CTRL_ARGS,                                  \
                                                         constant InkXinParams& xp [[buffer(4)]]) {         \
    DEC_AR_CTRL_BODY(ROWS_, NS_, true, &xp)                                                                 \
}
#define DEC_AR_CTRL_ALLS(ROWS_) DEC_AR_CTRL_KERNEL(ROWS_, 1) DEC_AR_CTRL_KERNEL(ROWS_, 2) \
    DEC_AR_CTRL_KERNEL(ROWS_, 3) DEC_AR_CTRL_KERNEL(ROWS_, 4) DEC_AR_CTRL_KERNEL(ROWS_, 5)
DEC_AR_CTRL_ALLS(2)
DEC_AR_CTRL_ALLS(4)
DEC_AR_CTRL_ALLS(8)
