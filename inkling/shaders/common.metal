#ifndef INKLING_COMMON_METAL
#define INKLING_COMMON_METAL

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Parameter Structs (must match inkling/include/inkling/metal_ctx.h byte-for-byte)
// =============================================================================

struct InkGemvParams {
    uint64_t w_offset;
    uint64_t s_offset;
    uint64_t b_offset;   // MLX-8 biases or NVFP4 weight_scale_2 offset
    uint32_t K;
    uint32_t N;
    uint32_t add_residual;
    float    ws2_scalar; // optional pre-loaded weight_scale_2 (or read via b_offset + expert*4)
};

struct InkGemmParams {
    uint64_t w_offset;
    uint64_t s_offset;
    uint64_t b_offset;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t add_residual;
    float    ws2_scalar;
    uint32_t _pad0;
};

struct InkMoeParams {
    uint64_t gate_w_off;
    uint64_t gate_s_off;
    uint64_t gate_ws2_off;
    uint64_t up_w_off;
    uint64_t up_s_off;
    uint64_t up_ws2_off;
    uint64_t down_w_off;
    uint64_t down_s_off;
    uint64_t down_ws2_off;
    uint32_t hidden_dim;     // 2304
    uint32_t inter_dim;      // 1152
    uint32_t num_experts;    // 128
    uint32_t top_k;          // 8
    uint32_t M;              // batch tokens (1..8 or prefill)
    float    gate_softcap;   // 4.0
    float    up_softcap;     // 25.0
    float    route_scale;    // 8.0
};

struct InkRmsNormParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t D;
    float    eps;
    uint32_t has_weight;     // 1 = multiply by weight, 0 = unit weight (no gamma)
    uint32_t add_residual;   // 1 = add residual before norm (if needed)
    uint32_t _pad0;
};

struct InkSconvParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t D;
    uint32_t kernel_size;    // 4
    uint32_t ring_pos;       // current ring write slot
    uint32_t ring_cap;       // power-of-2 ring capacity (e.g. 16)
    uint32_t update_state;   // 1 = update ring state
};

struct InkRopeParams {
    uint32_t M;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t pos_offset;
    float    theta;
    uint32_t use_pos_buf;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct InkAttnParams {
    uint32_t M;              // query tokens (1 for decode, 2..8 for DSpark verify, etc.)
    uint32_t seq_len_before; // KV length before appending M tokens
    uint32_t num_q_heads;    // 24
    uint32_t num_kv_heads;   // 8
    uint32_t head_dim;       // 128
    uint32_t d_rel;          // 16
    uint32_t rel_extent;     // 1024
    uint32_t window_size;    // 1024 for SWA, 0 for global
    uint32_t kv_page_tokens; // e.g. 2048
    uint32_t kv_is_fp8;      // 0 = BF16, 1 = FP8 E4M3FN
    float    scale;          // 1 / sqrt(head_dim)
    float    log_n_floor;    // 8192.0
    float    log_alpha;      // 0.1
    float    q_l2_clip;      // 22.627417
    float    rel_l2_clip;    // 8.0
    uint32_t _pad0;
};

struct InkLoopGateParams {
    uint64_t wq_du_off;
    uint64_t wk_dv_off;
    uint64_t wv_dv_off;
    uint64_t wo_ud_off;
    uint64_t wr_du_off;
    uint32_t M;
    uint32_t D;
    uint32_t rank;           // 64
    uint32_t _pad0;
};

struct InkAttnResParams {
    uint64_t q_offset;       // offset into weight/query buffer for F32 Q[N_q, D]
    uint32_t M;              // tokens
    uint32_t D;              // 2304
    uint32_t n_states;       // total states (n_blocks + 1 partial, <= 8)
    uint32_t n_queries;      // 1, 3, or 4
    float    eps;            // 1e-6
    uint32_t q_stride_elems; // stride between queries in floats (usually D)
    uint64_t state_addrs[8]; // GPU addresses of [M, D] float buffers
};

struct InkControllerParams {
    uint64_t forget_w_off;   // BF16 [2304, 64]
    uint64_t gain_w_off;     // BF16 [2304, 64]
    uint32_t M;
    uint32_t D;              // 2304
    uint32_t rank;           // 64
    float    eps;            // 1e-6
};

struct InkDynSconvParams {
    uint64_t static_w_off;   // BF16 [4, 1024]
    uint32_t M;
    uint32_t D;              // 1024
    uint32_t n_kv_heads;     // 8
    uint32_t head_dim;       // 128
    uint32_t ring_pos;       // starting token position
    uint32_t ring_cap;       // 16
    uint32_t update_state;   // 1
    uint32_t _pad0;
};

struct InkKvPrepParams {
    uint64_t q_scale_off;    // BF16 [24, 128]
    uint64_t rel_scale_off;  // BF16 [24, 16]
    uint32_t M;
    uint32_t pos_offset;
    uint32_t num_q_heads;    // 24
    uint32_t num_kv_heads;   // 8
    uint32_t head_dim;       // 128
    uint32_t d_rel;          // 16
    uint32_t is_global;      // 1 or 0
    uint32_t kv_ring_cap;    // 2048 (SWA) or page_tokens (global)
    uint32_t kv_is_fp8;      // 0 or 1
    float    q_l2_clip;      // 22.627417
    float    rel_l2_clip;    // 8.0
    float    log_n_floor;    // 8192.0
    float    log_alpha;      // 0.1
    float    eps;            // 1e-6
};

struct InkArgmaxParams {
    uint32_t vocab_size;
    uint32_t row_idx;
    uint32_t num_chunks;
    float    softcap;        // 30.0 (0 = disabled)
};

struct InkAttnResNormW {     // dec_attn_res_qkvnorm_1k_f32 (setBytes)
    uint64_t w[4];           // BF16 [D] norm weight address of query q
    uint64_t dst[4];         // [M, D] float output of query q
};

struct InkXinParams {         // dec_attn_res*_xin_* (setBytes, buffer 5): deferred MoE tail of the previous visit
    uint64_t eo;             // expert_out [M * top_k, D] (row m, slot k at (m * top_k + k) * D)
    uint64_t ring;           // mlp_sconv ring [ring_cap, D] (u3 history; this launch pushes rows 0..M-1)
    uint64_t sw;             // BF16 [D, 4] sconv weights (address incl. the shard offset)
    uint64_t res_in;         // [M, D] residual added when update_state & 2
    uint64_t x_out;          // [M, D] x (the AttnRes's last state)
    uint64_t aux_out;        // 0 = none, else a second [M, D] copy of x (prelude / DSpark tap)
    uint32_t ring_pos;
    uint32_t ring_cap;       // power of two, >= M + 3
    uint32_t update_state;   // bit 0 push u3 to the ring, bit 1 add res_in
    uint32_t top_k;
    uint32_t D;
    uint32_t pad;
};

struct InkAttnResBatchParams {
    InkAttnResParams base;
    uint64_t out_addrs[12];
    uint64_t q_c_stride_bytes;
    uint32_t core_len;
    uint32_t _pad0;
};

struct InkCtrl3Params {
    uint64_t down_addrs[3];
    uint64_t forget_addrs[3];
    uint64_t gain_addrs[3];
    uint64_t x_addrs[3];
    uint64_t msg_addrs[3];
    uint64_t out_addrs[3];
    uint32_t M;
    uint32_t D;
    uint32_t rank;
    float    eps;
};

struct InkMlx8ProjItem {
    uint64_t w_addr;
    uint64_t s_addr;
    uint64_t b_addr;
    uint64_t x_addr;
    uint64_t y_addr;
    uint32_t N;
    uint32_t tg_start;
    uint32_t tg_end;
    uint32_t _pad0;
};

struct InkAttnProjBatchParams {
    InkMlx8ProjItem items[6];
    uint32_t M;
    uint32_t K;
    uint32_t count;
    uint32_t _pad0;
};

// Batch-invariant multi-row decode (M = 1..8) MLX-8 projection batch (decode.metal)
struct InkDecProjParams {
    InkMlx8ProjItem items[8];
    uint32_t M;        // tokens (1..8)
    uint32_t K;        // shared input dim
    uint32_t count;    // number of items
    uint32_t _pad0;
};

// Position-only split rule for batch-invariant split-KV decode attention (decode.metal)
struct InkDecAttnSplit {
    uint32_t gran_short; // split granularity when the row's valid_len <= short_len
    uint32_t gran_long;  // split granularity when the row's valid_len >  short_len
    uint32_t short_len;
    uint32_t max_splits; // cap on splits per row (grid x = max over rows)
};

struct InkDecAttnFusedParams {
    InkAttnParams   ap;            // seq_len_before = position of batch row 0
    InkDecAttnSplit sr;
    uint64_t q_scale_off;
    uint64_t rel_scale_off;
    uint64_t rel_off;
    uint64_t k_sw_off;             // sliding: conv.weight [kv_dim,4,1]; global: static_weight [4,kv_dim]
    uint64_t v_sw_off;
    uint32_t ring_pos;
    uint32_t ring_cap;
    uint32_t is_global;
    uint32_t num_splits;           // grid x
    float    eps;
    uint32_t _pad0;
};

// =============================================================================
// Unaligned Memory Loaders (Safetensors can be 1-byte aligned in shards 3/4!)
// =============================================================================

static inline ushort read_u16_unaligned(device const uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

static inline uint read_u32_unaligned(device const uchar* p) {
    ulong addr = (ulong)p;
    uint s = (uint)(addr & 3ULL);
    if (s == 0) {
        return *(device const uint*)p;
    }
    device const uint* aligned = (device const uint*)(addr & ~3ULL);
    uint a = aligned[0];
    uint b = aligned[1];
    uint sh = s * 8;
    return (a >> sh) | (b << (32 - sh));
}

static inline uint2 read_u32x2_unaligned(device const uchar* p) {
    ulong addr = (ulong)p;
    if ((addr & 7ULL) == 0ULL) {
        return *(device const uint2*)p;
    }
    uint s = (uint)(addr & 3ULL);
    if (s == 0) {
        return uint2(((device const uint*)p)[0], ((device const uint*)p)[1]);
    }
    device const uint* aligned = (device const uint*)(addr & ~3ULL);
    uint a = aligned[0];
    uint b = aligned[1];
    uint c = aligned[2];
    uint sh = s * 8;
    uint rsh = 32 - sh;
    return uint2((a >> sh) | (b << rsh), (b >> sh) | (c << rsh));
}

static inline uint4 read_u32x4_unaligned(device const uchar* p) {
    ulong addr = (ulong)p;
    uint s = (uint)(addr & 15ULL);
    device const uint4* aligned = (device const uint4*)(addr & ~15ULL);
    uint4 v0 = aligned[0];
    if (s == 0) {
        return v0;
    }
    uint4 v1 = aligned[1];
    ulong2 a = as_type<ulong2>(v0);
    ulong2 b = as_type<ulong2>(v1);
    ulong lo, hi;
    if (s < 8) {
        uint sh = s * 8;
        uint rsh = 64 - sh;
        lo = (a.x >> sh) | (a.y << rsh);
        hi = (a.y >> sh) | (b.x << rsh);
    } else if (s == 8) {
        lo = a.y;
        hi = b.x;
    } else {
        uint sh = (s - 8) * 8;
        uint rsh = 64 - sh;
        lo = (a.y >> sh) | (b.x << rsh);
        hi = (b.x >> sh) | (b.y << rsh);
    }
    return as_type<uint4>(ulong2(lo, hi));
}

static inline bfloat read_bf16_unaligned(device const uchar* p) {
    return as_type<bfloat>(read_u16_unaligned(p));
}

static inline float read_f32_unaligned(device const uchar* p) {
    return as_type<float>(read_u32_unaligned(p));
}

// =============================================================================
// Scalar & Activation Math Primitives
// =============================================================================

static inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float softcap_f32(float x, float cap) {
    return (cap > 0.0f) ? (cap * tanh(x / cap)) : x;
}

// =============================================================================
// Register-Direct Dequantization Primitives
// =============================================================================

// FP4 E2M1 lookup (4-bit nibble: sign=bit3, exp=bits2..1, mant=bit0, bias=1)
constant float kE2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float e2m1_to_f32(uint nib) {
    return kE2M1[nib & 0xFu];
}

// FP8 E4M3FN -> float (branchless 256-entry constant LUT, 1 KB)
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
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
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

static inline float e4m3fn_to_f32(uchar s) {
    return kE4M3FN[s];
}

// MXFP8 UE8M0 -> float (power-of-two scale, bias=127; 0 -> 2^-127 = 0x00400000, 0xFF -> 0.0f safety)
static inline float ue8m0_to_f32(uchar b) {
    if (b == 0xFFu) return 0.0f;
    if (b == 0u) return as_type<float>(0x00400000u);
    return as_type<float>(uint(b) << 23);
}

// Unpack 4 FP8 E4M3FN bytes from a uint32 into float4
static inline float4 unpack_mxfp8_u32(uint packed) {
    return float4(
        e4m3fn_to_f32(uchar(packed & 0xFFu)),
        e4m3fn_to_f32(uchar((packed >> 8) & 0xFFu)),
        e4m3fn_to_f32(uchar((packed >> 16) & 0xFFu)),
        e4m3fn_to_f32(uchar((packed >> 24) & 0xFFu))
    );
}

// FP8 E4M3FN quantization for optional FP8 KV cache (max representable = 448.0)
static inline uchar f32_to_e4m3fn(float x) {
    if (isnan(x)) return 0x7Fu;
    uchar sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabs(x);
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < (1.0f / 1024.0f)) return sign;
    if (ax < (1.0f / 64.0f)) {
        uint mant = uint(rint(ax * 512.0f));
        if (mant > 7u) return sign | 0x08u; // 2^-6
        return sign | uchar(mant);
    }
    uint fbits = as_type<uint>(ax);
    int exp_unbiased = int((fbits >> 23) & 0xFFu) - 127;
    uint mant_f32 = fbits & 0x7FFFFFu;
    // Round to nearest 3-bit mantissa
    uint mant3 = (mant_f32 + (1u << 19)) >> 20;
    if (mant3 >= 8u) {
        mant3 = 0u;
        exp_unbiased += 1;
    }
    int exp4 = exp_unbiased + 7;
    if (exp4 >= 15 && mant3 >= 7u) {
        return sign | 0x7Eu;
    }
    if (exp4 <= 0) {
        return sign;
    }
    return sign | uchar((uint(exp4) << 3) | mant3);
}

constant float2 kE2M1Pair[256] = {
    float2(0.0f,0.0f), float2(0.5f,0.0f), float2(1.0f,0.0f), float2(1.5f,0.0f),
    float2(2.0f,0.0f), float2(3.0f,0.0f), float2(4.0f,0.0f), float2(6.0f,0.0f),
    float2(-0.0f,0.0f), float2(-0.5f,0.0f), float2(-1.0f,0.0f), float2(-1.5f,0.0f),
    float2(-2.0f,0.0f), float2(-3.0f,0.0f), float2(-4.0f,0.0f), float2(-6.0f,0.0f),
    float2(0.0f,0.5f), float2(0.5f,0.5f), float2(1.0f,0.5f), float2(1.5f,0.5f),
    float2(2.0f,0.5f), float2(3.0f,0.5f), float2(4.0f,0.5f), float2(6.0f,0.5f),
    float2(-0.0f,0.5f), float2(-0.5f,0.5f), float2(-1.0f,0.5f), float2(-1.5f,0.5f),
    float2(-2.0f,0.5f), float2(-3.0f,0.5f), float2(-4.0f,0.5f), float2(-6.0f,0.5f),
    float2(0.0f,1.0f), float2(0.5f,1.0f), float2(1.0f,1.0f), float2(1.5f,1.0f),
    float2(2.0f,1.0f), float2(3.0f,1.0f), float2(4.0f,1.0f), float2(6.0f,1.0f),
    float2(-0.0f,1.0f), float2(-0.5f,1.0f), float2(-1.0f,1.0f), float2(-1.5f,1.0f),
    float2(-2.0f,1.0f), float2(-3.0f,1.0f), float2(-4.0f,1.0f), float2(-6.0f,1.0f),
    float2(0.0f,1.5f), float2(0.5f,1.5f), float2(1.0f,1.5f), float2(1.5f,1.5f),
    float2(2.0f,1.5f), float2(3.0f,1.5f), float2(4.0f,1.5f), float2(6.0f,1.5f),
    float2(-0.0f,1.5f), float2(-0.5f,1.5f), float2(-1.0f,1.5f), float2(-1.5f,1.5f),
    float2(-2.0f,1.5f), float2(-3.0f,1.5f), float2(-4.0f,1.5f), float2(-6.0f,1.5f),
    float2(0.0f,2.0f), float2(0.5f,2.0f), float2(1.0f,2.0f), float2(1.5f,2.0f),
    float2(2.0f,2.0f), float2(3.0f,2.0f), float2(4.0f,2.0f), float2(6.0f,2.0f),
    float2(-0.0f,2.0f), float2(-0.5f,2.0f), float2(-1.0f,2.0f), float2(-1.5f,2.0f),
    float2(-2.0f,2.0f), float2(-3.0f,2.0f), float2(-4.0f,2.0f), float2(-6.0f,2.0f),
    float2(0.0f,3.0f), float2(0.5f,3.0f), float2(1.0f,3.0f), float2(1.5f,3.0f),
    float2(2.0f,3.0f), float2(3.0f,3.0f), float2(4.0f,3.0f), float2(6.0f,3.0f),
    float2(-0.0f,3.0f), float2(-0.5f,3.0f), float2(-1.0f,3.0f), float2(-1.5f,3.0f),
    float2(-2.0f,3.0f), float2(-3.0f,3.0f), float2(-4.0f,3.0f), float2(-6.0f,3.0f),
    float2(0.0f,4.0f), float2(0.5f,4.0f), float2(1.0f,4.0f), float2(1.5f,4.0f),
    float2(2.0f,4.0f), float2(3.0f,4.0f), float2(4.0f,4.0f), float2(6.0f,4.0f),
    float2(-0.0f,4.0f), float2(-0.5f,4.0f), float2(-1.0f,4.0f), float2(-1.5f,4.0f),
    float2(-2.0f,4.0f), float2(-3.0f,4.0f), float2(-4.0f,4.0f), float2(-6.0f,4.0f),
    float2(0.0f,6.0f), float2(0.5f,6.0f), float2(1.0f,6.0f), float2(1.5f,6.0f),
    float2(2.0f,6.0f), float2(3.0f,6.0f), float2(4.0f,6.0f), float2(6.0f,6.0f),
    float2(-0.0f,6.0f), float2(-0.5f,6.0f), float2(-1.0f,6.0f), float2(-1.5f,6.0f),
    float2(-2.0f,6.0f), float2(-3.0f,6.0f), float2(-4.0f,6.0f), float2(-6.0f,6.0f),
    float2(0.0f,-0.0f), float2(0.5f,-0.0f), float2(1.0f,-0.0f), float2(1.5f,-0.0f),
    float2(2.0f,-0.0f), float2(3.0f,-0.0f), float2(4.0f,-0.0f), float2(6.0f,-0.0f),
    float2(-0.0f,-0.0f), float2(-0.5f,-0.0f), float2(-1.0f,-0.0f), float2(-1.5f,-0.0f),
    float2(-2.0f,-0.0f), float2(-3.0f,-0.0f), float2(-4.0f,-0.0f), float2(-6.0f,-0.0f),
    float2(0.0f,-0.5f), float2(0.5f,-0.5f), float2(1.0f,-0.5f), float2(1.5f,-0.5f),
    float2(2.0f,-0.5f), float2(3.0f,-0.5f), float2(4.0f,-0.5f), float2(6.0f,-0.5f),
    float2(-0.0f,-0.5f), float2(-0.5f,-0.5f), float2(-1.0f,-0.5f), float2(-1.5f,-0.5f),
    float2(-2.0f,-0.5f), float2(-3.0f,-0.5f), float2(-4.0f,-0.5f), float2(-6.0f,-0.5f),
    float2(0.0f,-1.0f), float2(0.5f,-1.0f), float2(1.0f,-1.0f), float2(1.5f,-1.0f),
    float2(2.0f,-1.0f), float2(3.0f,-1.0f), float2(4.0f,-1.0f), float2(6.0f,-1.0f),
    float2(-0.0f,-1.0f), float2(-0.5f,-1.0f), float2(-1.0f,-1.0f), float2(-1.5f,-1.0f),
    float2(-2.0f,-1.0f), float2(-3.0f,-1.0f), float2(-4.0f,-1.0f), float2(-6.0f,-1.0f),
    float2(0.0f,-1.5f), float2(0.5f,-1.5f), float2(1.0f,-1.5f), float2(1.5f,-1.5f),
    float2(2.0f,-1.5f), float2(3.0f,-1.5f), float2(4.0f,-1.5f), float2(6.0f,-1.5f),
    float2(-0.0f,-1.5f), float2(-0.5f,-1.5f), float2(-1.0f,-1.5f), float2(-1.5f,-1.5f),
    float2(-2.0f,-1.5f), float2(-3.0f,-1.5f), float2(-4.0f,-1.5f), float2(-6.0f,-1.5f),
    float2(0.0f,-2.0f), float2(0.5f,-2.0f), float2(1.0f,-2.0f), float2(1.5f,-2.0f),
    float2(2.0f,-2.0f), float2(3.0f,-2.0f), float2(4.0f,-2.0f), float2(6.0f,-2.0f),
    float2(-0.0f,-2.0f), float2(-0.5f,-2.0f), float2(-1.0f,-2.0f), float2(-1.5f,-2.0f),
    float2(-2.0f,-2.0f), float2(-3.0f,-2.0f), float2(-4.0f,-2.0f), float2(-6.0f,-2.0f),
    float2(0.0f,-3.0f), float2(0.5f,-3.0f), float2(1.0f,-3.0f), float2(1.5f,-3.0f),
    float2(2.0f,-3.0f), float2(3.0f,-3.0f), float2(4.0f,-3.0f), float2(6.0f,-3.0f),
    float2(-0.0f,-3.0f), float2(-0.5f,-3.0f), float2(-1.0f,-3.0f), float2(-1.5f,-3.0f),
    float2(-2.0f,-3.0f), float2(-3.0f,-3.0f), float2(-4.0f,-3.0f), float2(-6.0f,-3.0f),
    float2(0.0f,-4.0f), float2(0.5f,-4.0f), float2(1.0f,-4.0f), float2(1.5f,-4.0f),
    float2(2.0f,-4.0f), float2(3.0f,-4.0f), float2(4.0f,-4.0f), float2(6.0f,-4.0f),
    float2(-0.0f,-4.0f), float2(-0.5f,-4.0f), float2(-1.0f,-4.0f), float2(-1.5f,-4.0f),
    float2(-2.0f,-4.0f), float2(-3.0f,-4.0f), float2(-4.0f,-4.0f), float2(-6.0f,-4.0f),
    float2(0.0f,-6.0f), float2(0.5f,-6.0f), float2(1.0f,-6.0f), float2(1.5f,-6.0f),
    float2(2.0f,-6.0f), float2(3.0f,-6.0f), float2(4.0f,-6.0f), float2(6.0f,-6.0f),
    float2(-0.0f,-6.0f), float2(-0.5f,-6.0f), float2(-1.0f,-6.0f), float2(-1.5f,-6.0f),
    float2(-2.0f,-6.0f), float2(-3.0f,-6.0f), float2(-4.0f,-6.0f), float2(-6.0f,-6.0f)
};

static inline void unpack_nvfp4_u32(uint packed, thread float4& lo, thread float4& hi) {
    float2 p0 = kE2M1Pair[packed & 0xFFu];
    float2 p1 = kE2M1Pair[(packed >> 8) & 0xFFu];
    float2 p2 = kE2M1Pair[(packed >> 16) & 0xFFu];
    float2 p3 = kE2M1Pair[(packed >> 24) & 0xFFu];
    lo = float4(p0.x, p0.y, p1.x, p1.y);
    hi = float4(p2.x, p2.y, p3.x, p3.y);
}

// Unpack 4 uint8 weights from a uint32 into float4
static inline float4 unpack_mlx8_u32(uint packed) {
    return float4(as_type<uchar4>(packed));  // exact byte -> float conversions
}

// GGUF Q8_0 block (34 bytes: half d + int8_t qs[32])
static inline half read_q8_0_scale(device const uchar* blk) {
    return as_type<half>(read_u16_unaligned(blk));
}

// Q16.48 fixed-point RoPE sin/cos immune to MTLMathModeRelaxed up to 1M context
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

// Per-pair inverse frequency in Q16.48 cycles (pair 0 -> 1 / (2 pi)). Pure function of (pair, dim, theta).
static inline uint64_t rope_inv_freq_cycles_q48(uint pair_idx, uint rotary_dim, float theta) {
    const uint64_t INV_2PI_Q48 = 44798133900177ULL;
    if (pair_idx == 0) return INV_2PI_Q48;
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
    int64_t k_int = (k_scaled + (1LL << 47)) >> 48;
    int64_t r = x - k_int * LN2_Q48;
    int64_t eterm = ONE;
    int64_t esum = ONE;
    for (uint64_t i = 1; i <= 16; ++i) {
        eterm = q48_div_small(q48_mul(eterm, r), i);
        esum += eterm;
    }
    int64_t esum_cyc = q48_mul(esum, int64_t(INV_2PI_Q48));
    int64_t inv_freq_cycles = (k_int >= 0) ? (esum_cyc << k_int) : (esum_cyc >> (-k_int));
    return uint64_t(inv_freq_cycles);
}

static inline void rope_sincos_from_cycles(uint32_t pos, uint64_t inv_freq_cycles, thread float& c, thread float& s) {
    if (pos == 0) { c = 1.0f; s = 0.0f; return; }
    uint64_t frac = (uint64_t(pos) * inv_freq_cycles) & ((1ULL << 48) - 1ULL);
    uint64_t quad = frac >> 46;
    uint64_t sub = frac & ((1ULL << 46) - 1ULL);
    bool flip = (sub > (1ULL << 45));
    uint64_t t_q48 = flip ? ((1ULL << 46) - sub) : sub;
    float t = float(t_q48) * (6.283185307179586f / float(1ULL << 48));
    float t2 = t * t;
    // Degree-8/7 Taylor on [0, pi/4]: max error < 2e-8
    float pc = 1.0f + t2 * (-0.5f + t2 * (0.041666667f + t2 * (-0.0013888889f + t2 * 2.4801587e-5f)));
    float ps = t * (1.0f + t2 * (-0.16666667f + t2 * (0.0083333338f + t2 * (-0.00019841270f + t2 * 2.7557319e-6f))));
    float c0 = flip ? ps : pc;
    float s0 = flip ? pc : ps;
    if (quad == 0ULL)      { c =  c0; s =  s0; }
    else if (quad == 1ULL) { c = -s0; s =  c0; }
    else if (quad == 2ULL) { c = -c0; s = -s0; }
    else                   { c =  s0; s = -c0; }
}

static inline void rope_sincos_q48(
    uint32_t pos, uint pair_idx, uint rotary_dim, float theta,
    thread float& c, thread float& s
) {
    rope_sincos_from_cycles(pos, rope_inv_freq_cycles_q48(pair_idx, rotary_dim, theta), c, s);
}

#endif
