#ifndef QWEN4_COMMON_METAL
#define QWEN4_COMMON_METAL

#include <metal_stdlib>
using namespace metal;

// -----------------------------------------------------------------------------
// Parameter Structs (must match include/qwen4/kernels.h byte-for-byte)
// -----------------------------------------------------------------------------

struct GemvParams {
    uint64_t w_offset;
    uint32_t K;
    uint32_t N;
    uint32_t add_residual;
    uint32_t _pad0;
};

struct GemmParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t add_residual;
};

struct RmsNormParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t D;
    float eps;
    uint32_t unit_offset;
    uint32_t add_residual;
    uint32_t group_size;
};

struct RopeParams {
    uint32_t M;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t pos_offset;
    float theta;
    uint32_t interleaved;
    uint32_t use_pos_buf;
};

struct EmbeddingParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t D;
    uint32_t vocab_size;
    uint32_t _pad0;
};

struct ResidualAddParams {
    uint32_t count;
    uint32_t _pad0;
};

struct SiluMulParams {
    uint32_t M;
    uint32_t inter_dim;
};

struct ArgmaxParams {
    uint32_t vocab_size;
    uint32_t row_idx;
    uint32_t num_chunks;
    uint32_t _pad0;
};

struct CastParams {
    uint32_t count;
    uint32_t _pad0;
};

struct HcParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t hc_count;
    uint32_t hidden_dim;
    uint32_t lowrank;
    float scale;
    uint32_t _pad0;
};

struct PleGateParams {
    uint32_t M;
    uint32_t hc_count;
    uint32_t hidden_dim;
    float inv_sqrt_d;
};

struct PleConvParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t D;
    uint32_t ring_pos;
    uint32_t save_ckpt;
};

struct MoeRouterParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t num_experts;
    uint32_t hidden_dim;
    uint32_t top_k;
};

struct MoeExpertParams {
    uint64_t w_offset;
    uint64_t shared_w_offset;
    uint64_t shared_up_offset;
    uint64_t shared_gate_offset;
    uint32_t M;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t hidden_dim;
    uint32_t inter_dim;
    uint32_t _pad0;
};

struct DeltaConvParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t conv_dim;
    uint32_t ring_pos;
    uint32_t save_ckpt;
};

struct DeltaStateParams {
    uint64_t a_log_offset;
    uint64_t dt_bias_offset;
    uint64_t norm_w_offset;
    uint32_t M;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    float eps;
    uint32_t save_ckpt;
    uint32_t chunk_size;
    uint32_t _pad0;
};

struct QsaPageEntry {
    uint64_t k_addr;
    uint64_t v_addr;
    uint64_t k_pool_addr;
    uint64_t k_scale_addr;
    uint64_t v_scale_addr;
    uint64_t _pad0;
};

struct QsaPrepareParams {
    uint64_t q_norm_offset;
    uint64_t k_norm_offset;
    uint64_t idx_q_norm_offset;
    uint64_t idx_k_norm_offset;
    uint32_t M;
    uint32_t pos_offset;
    uint32_t page_tokens;
    uint32_t block_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t idx_q_heads;
    uint32_t idx_head_dim;
    uint32_t rotary_dim;
    float rope_theta;
    float eps;
    uint32_t kv_is_fp8;
    uint32_t _pad0;
};

struct QsaIndexerParams {
    uint32_t query_idx;
    uint32_t query_pos;
    uint32_t complete_blocks;
    uint32_t page_tokens;
    uint32_t block_size;
    uint32_t idx_q_heads;
    uint32_t idx_head_dim;
    float scale;
};

struct QsaRadixParams {
    uint32_t num_blocks;
    uint32_t shift;
    uint32_t bucket_mask;
    uint32_t upper_mask;
    uint32_t target_k;
    uint32_t _pad0;
};

struct QsaTopKState {
    uint32_t prefix_bits;
    uint32_t remaining_k;
    uint32_t emit_gt_count;
    uint32_t tie_taken;
    uint32_t selected_count;
    uint32_t _pad[3];
    uint32_t hist[256];
};

struct QsaFlashParams {
    uint32_t query_idx;
    uint32_t query_pos;
    uint32_t complete_blocks;
    uint32_t page_tokens;
    uint32_t block_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t num_splits;
    float attn_scale;
    uint32_t kv_is_fp8;
    uint32_t _pad0;
};

struct QsaBatchedIndexerParams {
    uint32_t pos_offset;
    uint32_t Mq;
    uint32_t nb_max;
    uint32_t page_tokens;
    uint32_t block_size;
    uint32_t idx_q_heads;
    uint32_t idx_head_dim;
    float scale;
    uint32_t scores_row_stride;
    uint32_t q_idx_offset;
};

struct QsaBatchedTopKParams {
    uint32_t pos_offset;
    uint32_t Mq;
    uint32_t block_size;
    uint32_t target_k;
    uint32_t scores_row_stride;
    uint32_t _pad0;
};

struct QsaBatchedFlashParams {
    uint32_t pos_offset;
    uint32_t Mq;
    uint32_t query_base_idx;
    uint32_t page_tokens;
    uint32_t block_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t num_splits;
    uint32_t target_k;
    float attn_scale;
    uint32_t kv_is_fp8;
};

struct MtpCombineParams {
    uint32_t M;
    uint32_t hc_count;
    uint32_t hidden_dim;
    uint32_t _pad0;
};

// -----------------------------------------------------------------------------
// BF16 & Math Primitives (Apple9 / Metal 3.2)
// -----------------------------------------------------------------------------

static inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

static inline bfloat read_bf16_unaligned(device const uchar* ptr) {
    ushort bits = ushort(ptr[0]) | (ushort(ptr[1]) << 8);
    return as_type<bfloat>(bits);
}

static inline float read_bf16_elem(device const uchar* base_ptr, uint idx) {
    if ((((ulong)base_ptr) & 1ULL) == 0ULL) {
        return float(((device const bfloat*)base_ptr)[idx]);
    }
    return float(read_bf16_unaligned(base_ptr + (uint64_t)idx * 2ULL));
}

// Loads 8 consecutive bfloat elements starting at k8 * 8 from a 2-byte aligned row_ptr
// using coalesced 16-byte aligned uint4 loads.
static inline void load_8bf_aligned2(
    device const uchar* row_ptr,
    uint k8,
    thread float4& f0,
    thread float4& f1
) {
    ulong addr = (ulong)row_ptr;
    uint shift = (uint)((addr & 15ULL) >> 1);
    device const uint4* p4 = (device const uint4*)(addr & ~15ULL);
    uint4 v0 = p4[k8];
    if (shift == 0) {
        f0 = float4(as_type<bfloat4>(v0.xy));
        f1 = float4(as_type<bfloat4>(v0.zw));
        return;
    }
    uint4 v1 = p4[k8 + 1];
    ushort buf[16];
    thread uint4* bp = (thread uint4*)buf;
    bp[0] = v0;
    bp[1] = v1;
    ushort o0[4] = {buf[shift + 0], buf[shift + 1], buf[shift + 2], buf[shift + 3]};
    ushort o1[4] = {buf[shift + 4], buf[shift + 5], buf[shift + 6], buf[shift + 7]};
    f0 = float4(as_type<bfloat4>(*(thread ulong*)o0));
    f1 = float4(as_type<bfloat4>(*(thread ulong*)o1));
}

// -----------------------------------------------------------------------------
// High-Precision Q16.48 Fixed-Point RoPE Sin/Cos (Immune to MTLMathModeRelaxed)
// Achieves < 7e-6 error vs FP64 even at pos = 1,048,576.
// -----------------------------------------------------------------------------

static inline int64_t q48_mul(int64_t a, int64_t b) {
    bool neg = ((a ^ b) < 0);
    uint64_t ua = uint64_t(a < 0 ? -a : a);
    uint64_t ub = uint64_t(b < 0 ? -b : b);
    uint64_t a0 = ua & 0xFFFFFFFFULL, a1 = ua >> 32;
    uint64_t b0 = ub & 0xFFFFFFFFULL, b1 = ub >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    uint64_t lo = (mid << 32) | (p00 & 0xFFFFFFFFULL);
    uint64_t res = (hi << 16) | (lo >> 48);
    return neg ? -int64_t(res) : int64_t(res);
}

static inline int64_t q48_div_small(int64_t a, uint64_t d) {
    bool neg = (a < 0);
    uint64_t ua = uint64_t(neg ? -a : a);
    uint64_t q = ua / d;
    return neg ? -int64_t(q) : int64_t(q);
}

static inline int64_t f32_to_q48(float x) {
    uint32_t bits = as_type<uint32_t>(x);
    int exp_v = int((bits >> 23) & 0xFFU) - 127;
    uint64_t mant = uint64_t(bits & 0x7FFFFFU) | (1ULL << 23);
    int shift = exp_v + 48 - 23;
    if (shift >= 0) return int64_t(mant << shift);
    return int64_t(mant >> (-shift));
}

static inline void rope_sincos_q48(
    uint32_t pos, uint pair_idx, uint rotary_dim, float theta,
    thread float& c, thread float& s
) {
    if (pos == 0) { c = 1.0f; s = 0.0f; return; }
    const uint64_t INV_2PI_Q48 = 44798133900177ULL;
    if (pair_idx == 0) {
        uint64_t prod = uint64_t(pos) * INV_2PI_Q48;
        uint64_t frac = prod & ((1ULL << 48) - 1ULL);
        float ang = float(frac) * (6.283185307179586f / float(1ULL << 48));
        c = cos(ang);
        s = sin(ang);
        return;
    }

    int e = 0;
    float mf = frexp(theta, e);
    if (mf < 0.70710678f) { mf *= 2.0f; e -= 1; }
    int64_t m_q48 = f32_to_q48(mf);
    const int64_t ONE = (1LL << 48);
    int64_t num = m_q48 - ONE;
    int64_t den = m_q48 + ONE;
    int64_t inv_den = f32_to_q48(1.0f / (float(den) * (1.0f / float(ONE))));
    for (int it = 0; it < 2; ++it) {
        inv_den = q48_mul(inv_den, (2LL << 48) - q48_mul(den, inv_den));
    }
    int64_t u = q48_mul(num, inv_den);
    int64_t u2 = q48_mul(u, u);
    int64_t term = u;
    int64_t acc = u;
    for (uint64_t k = 3; k <= 13; k += 2) {
        term = q48_mul(term, u2);
        acc += q48_div_small(term, k);
    }
    const int64_t LN2_Q48 = 195103586505167LL;
    int64_t ln_theta = (acc << 1) + int64_t(e) * LN2_Q48;
    int64_t x = -q48_div_small(ln_theta * int64_t(pair_idx * 2), uint64_t(rotary_dim));

    const int64_t INV_LN2_Q48 = 406082553034800LL;
    int64_t k_scaled = q48_mul(x, INV_LN2_Q48);
    int64_t k_int = (k_scaled + (k_scaled >= 0 ? (1LL << 47) : -(1LL << 47))) >> 48;
    int64_t r = x - k_int * LN2_Q48;

    int64_t eterm = ONE;
    int64_t esum = ONE;
    for (uint64_t i = 1; i <= 12; ++i) {
        eterm = q48_div_small(q48_mul(eterm, r), i);
        esum += eterm;
    }
    int64_t inv_freq_q48 = (k_int >= 0) ? (esum << k_int) : (esum >> (-k_int));
    int64_t inv_freq_cycles = q48_mul(inv_freq_q48, int64_t(INV_2PI_Q48));
    uint64_t cycles = uint64_t(pos) * uint64_t(inv_freq_cycles);
    uint64_t frac = cycles & ((1ULL << 48) - 1ULL);
    float ang = float(frac) * (6.283185307179586f / float(1ULL << 48));
    c = cos(ang);
    s = sin(ang);
}

// -----------------------------------------------------------------------------
// FP8 E4M3FN KV Quantization / Dequantization Helpers
// -----------------------------------------------------------------------------

constant float kE4M3FN[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

static inline uchar f32_to_e4m3fn(float x) {
    if (isnan(x)) return 0x7FU;
    uchar sign = (x < 0.0f) ? 0x80U : 0x00U;
    float ax = fabs(x);
    if (ax >= 448.0f) return sign | 0x7EU;
    if (ax < (1.0f / 1024.0f)) return sign;
    if (ax < (1.0f / 64.0f)) {
        uint mant = uint(rint(ax * 512.0f));
        if (mant > 7U) return sign | 0x08U;
        return sign | uchar(mant);
    }
    uint fbits = as_type<uint>(ax);
    int exp_unbiased = int((fbits >> 23) & 0xFFU) - 127;
    uint mant_f32 = fbits & 0x7FFFFFU;
    uint mant3 = (mant_f32 + (1U << 19)) >> 20;
    if (mant3 >= 8U) {
        mant3 = 0U;
        exp_unbiased += 1;
    }
    int exp4 = exp_unbiased + 7;
    if (exp4 <= 0) return sign;
    if (exp4 > 15 || (exp4 == 15 && mant3 >= 7U)) return sign | 0x7EU;
    return sign | uchar((uint(exp4) << 3) | mant3);
}

static inline float4 unpack_e4m3fn_x4(uint32_t packed) {
    return float4(
        kE4M3FN[(packed >>  0) & 0xFFU],
        kE4M3FN[(packed >>  8) & 0xFFU],
        kE4M3FN[(packed >> 16) & 0xFFU],
        kE4M3FN[(packed >> 24) & 0xFFU]
    );
}

#endif // QWEN4_COMMON_METAL
