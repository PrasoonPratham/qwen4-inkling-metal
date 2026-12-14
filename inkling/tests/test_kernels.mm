// Unit numerical accuracy tests & M4 Max bandwidth benchmarks for Inkling-2-Mini
// Metal 3.2 kernels against FP64 CPU reference.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "inkling/config.h"
#include "inkling/loader.h"
#include "inkling/metal_ctx.h"
#include "inkling/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace inkling;

namespace {

// =============================================================================
// FP64 Bit-Exact Helpers
// =============================================================================

uint16_t f64_to_bf16(double x) {
    float f = static_cast<float>(x);
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

double bf16_to_f64(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return static_cast<double>(f);
}

uint16_t f64_to_fp16(double x) {
    __fp16 h = static_cast<__fp16>(x);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

double fp16_to_f64(uint16_t b) {
    __fp16 h;
    std::memcpy(&h, &b, 2);
    return static_cast<double>(h);
}

static constexpr double kE2M1[16] = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
};

double e4m3fn_to_f64(uint8_t s) {
    uint32_t sign = (s & 0x80u) ? 1u : 0u;
    uint32_t exp4 = (s >> 3) & 0xFu;
    uint32_t mant = s & 0x7u;
    if (exp4 == 15u && mant == 7u) return 0.0;
    double v = 0.0;
    if (exp4 == 0u) {
        v = static_cast<double>(mant) / 512.0;
    } else {
        v = (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, static_cast<int>(exp4) - 7);
    }
    return sign ? -v : v;
}

uint8_t f64_to_e4m3fn(double x) {
    uint8_t sign = (x < 0.0) ? 0x80u : 0x00u;
    double ax = std::abs(x);
    if (ax == 0.0) return sign;
    uint8_t best = 0;
    double best_err = 1e30;
    for (uint32_t c = 0; c < 127u; ++c) {
        double v = e4m3fn_to_f64(static_cast<uint8_t>(c));
        double err = std::abs(ax - v);
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(c);
        }
    }
    return sign | best;
}

double ue8m0_to_f64(uint8_t b) {
    if (b == 0xFFu) return 0.0;
    if (b == 0u) return std::ldexp(1.0, -126);
    return std::ldexp(1.0, static_cast<int>(b) - 127);
}

double sigmoid_f64(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    double z = std::exp(x);
    return z / (1.0 + z);
}

double max_abs_diff(const float* got, const double* ref, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::abs(static_cast<double>(got[i]) - ref[i]);
        if (std::isnan(got[i]) || std::isinf(got[i])) return 1e9;
        if (d > m) m = d;
    }
    return m;
}

bool check_tol(const char* name, const float* got, const double* ref, size_t n, double tol) {
    double err = max_abs_diff(got, ref, n);
    bool ok = (err <= tol);
    std::printf("  %-36s max_err=%.3e (tol=%.1e) -> %s\n",
                name, err, tol, ok ? "PASS" : "FAIL");
    return ok;
}

template <typename Fn>
void run_one(MetalContext& ctx, Fn&& encode_fn) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_fn(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

struct KvPageEntryHost {
    uint64_t k_addr;
    uint64_t v_addr;
};

// =============================================================================
// Test 1: MLX-8bit Embedding + GEMV (normal, smalln, unaligned) + Skinny/Tiled GEMM
// =============================================================================

bool test_mlx8(MetalContext& ctx) {
    bool all_ok = true;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> u_x(-1.5, 1.5);
    std::uniform_real_distribution<double> u_s(0.01, 0.05);
    std::uniform_real_distribution<double> u_b(-0.5, 0.5);
    std::uniform_int_distribution<int> u_q(0, 255);

    const uint32_t N = 256, K = 2304;
    const uint32_t n_groups = K / 64;
    const uint64_t unaligned_off = 5; // exercise unaligned safetensors offsets!

    auto w_buf = ctx.alloc_shared(unaligned_off + size_t(N) * K);
    auto s_buf = ctx.alloc_shared(unaligned_off + size_t(N) * n_groups * 2);
    auto b_buf = ctx.alloc_shared(unaligned_off + size_t(N) * n_groups * 2);
    uint8_t* w_ptr = static_cast<uint8_t*>(w_buf.contents()) + unaligned_off;
    uint8_t* s_ptr = static_cast<uint8_t*>(s_buf.contents()) + unaligned_off;
    uint8_t* b_ptr = static_cast<uint8_t*>(b_buf.contents()) + unaligned_off;

    std::vector<double> W_f64(size_t(N) * K);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t g = 0; g < n_groups; ++g) {
            uint16_t sb = f64_to_bf16(u_s(rng));
            uint16_t bb = f64_to_bf16(u_b(rng));
            std::memcpy(s_ptr + (size_t(r) * n_groups + g) * 2, &sb, 2);
            std::memcpy(b_ptr + (size_t(r) * n_groups + g) * 2, &bb, 2);
            double sd = bf16_to_f64(sb);
            double bd = bf16_to_f64(bb);
            for (uint32_t i = 0; i < 64; ++i) {
                uint32_t k = g * 64 + i;
                uint8_t q = static_cast<uint8_t>(u_q(rng));
                w_ptr[size_t(r) * K + k] = q;
                W_f64[size_t(r) * K + k] = static_cast<double>(q) * sd + bd;
            }
        }
    }

    // Embedding lookup
    {
        auto tok_buf = ctx.alloc_shared(4 * sizeof(int32_t));
        auto out_buf = ctx.alloc_shared(4 * K * sizeof(float));
        int32_t toks[4] = {0, 17, 123, 255};
        std::memcpy(tok_buf.contents(), toks, sizeof(toks));

        InkGemvParams p{};
        p.w_offset = unaligned_off;
        p.s_offset = unaligned_off;
        p.b_offset = unaligned_off;
        p.K = K;
        p.N = 4;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("embedding_mlx8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:tok_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(K, 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        });

        std::vector<double> ref(4 * K);
        for (int m = 0; m < 4; ++m) {
            std::copy_n(&W_f64[size_t(toks[m]) * K], K, &ref[size_t(m) * K]);
        }
        all_ok &= check_tol("embedding_mlx8_f32", static_cast<float*>(out_buf.contents()), ref.data(), ref.size(), 1e-5);
    }

    // GEMV (normal & smalln)
    {
        auto x_buf = ctx.alloc_shared(K * sizeof(float));
        auto y_buf = ctx.alloc_shared(N * sizeof(float));
        float* x_ptr = static_cast<float*>(x_buf.contents());
        std::vector<double> x_f64(K);
        for (uint32_t k = 0; k < K; ++k) {
            x_f64[k] = u_x(rng);
            x_ptr[k] = static_cast<float>(x_f64[k]);
        }
        std::vector<double> y_ref(N, 0.0);
        for (uint32_t r = 0; r < N; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += W_f64[size_t(r) * K + k] * x_f64[k];
            y_ref[r] = acc;
        }

        InkGemvParams p{};
        p.w_offset = unaligned_off;
        p.s_offset = unaligned_off;
        p.b_offset = unaligned_off;
        p.K = K;
        p.N = N;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_mlx8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemv_mlx8_f32(unaligned)", static_cast<float*>(y_buf.contents()), y_ref.data(), N, 2e-3);

        // 8-rows/TG MLX-8 (N=256)
        std::memset(y_buf.contents(), 0, N * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_mlx8_8rows_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemv_mlx8_8rows_f32(N=256)", static_cast<float*>(y_buf.contents()), y_ref.data(), N, 2e-3);

        // gemv_mlx8_o_sconv_f32 (o_proj + static sconv + residual add)
        {
            auto sw_buf = ctx.alloc_shared(N * 4 * 2);
            auto ring_buf = ctx.alloc_shared(16 * N * sizeof(float));
            auto res_buf = ctx.alloc_shared(N * sizeof(float));
            std::memset(ring_buf.contents(), 0, 16 * N * sizeof(float));
            std::vector<double> SW(N * 4), RES(N), Y_os_ref(N);
            for (size_t i = 0; i < SW.size(); ++i) {
                uint16_t b = f64_to_bf16(u_b(rng));
                static_cast<uint16_t*>(sw_buf.contents())[i] = b;
                SW[i] = bf16_to_f64(b);
            }
            for (uint32_t r = 0; r < N; ++r) {
                RES[r] = u_x(rng);
                static_cast<float*>(res_buf.contents())[r] = static_cast<float>(RES[r]);
                Y_os_ref[r] = RES[r] + (SW[r * 4 + 3] * y_ref[r] + y_ref[r]) / std::sqrt(5.0);
            }
            InkSconvParams sp{};
            sp.M = 1; sp.D = N; sp.kernel_size = 4; sp.ring_pos = 0; sp.ring_cap = 16; sp.update_state = 3;
            std::memset(y_buf.contents(), 0, N * sizeof(float));
            run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:ctx.pipeline("gemv_mlx8_o_sconv_f32")];
                [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:sw_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:ring_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBuffer:res_buf.mtl_buffer() offset:0 atIndex:7];
                [enc setBytes:&p length:sizeof(p) atIndex:8];
                [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            all_ok &= check_tol("gemv_mlx8_o_sconv_f32", static_cast<float*>(y_buf.contents()), Y_os_ref.data(), N, 2e-3);
        }

        // smalln (N=24)
        InkGemvParams p2 = p;
        p2.N = 24;
        std::memset(y_buf.contents(), 0, N * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_mlx8_smalln_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&p2 length:sizeof(p2) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemv_mlx8_smalln_f32(N=24)", static_cast<float*>(y_buf.contents()), y_ref.data(), 24, 2e-3);
    }

    // Skinny GEMM (M=6) & Tiled GEMM (M=35, N=71)
    {
        const uint32_t M_sk = 6, M_ti = 35, N_ti = 71;
        auto x_buf = ctx.alloc_shared(M_ti * K * sizeof(float));
        auto y_buf = ctx.alloc_shared(M_ti * N * sizeof(float));
        float* x_ptr = static_cast<float*>(x_buf.contents());
        std::vector<double> X_f64(size_t(M_ti) * K);
        for (size_t i = 0; i < X_f64.size(); ++i) {
            X_f64[i] = u_x(rng);
            x_ptr[i] = static_cast<float>(X_f64[i]);
        }

        // Skinny M=6, N=256 (standard + 32r)
        std::vector<double> Y_sk_ref(size_t(M_sk) * N, 0.0);
        for (uint32_t m = 0; m < M_sk; ++m) {
            for (uint32_t r = 0; r < N; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += W_f64[size_t(r) * K + k] * X_f64[size_t(m) * K + k];
                Y_sk_ref[size_t(m) * N + r] = acc;
            }
        }
        InkGemmParams gp{};
        gp.w_offset = unaligned_off;
        gp.s_offset = unaligned_off;
        gp.b_offset = unaligned_off;
        gp.M = M_sk;
        gp.N = N;
        gp.K = K;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_skinny_mlx8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemm_skinny_mlx8_f32(M=6)", static_cast<float*>(y_buf.contents()), Y_sk_ref.data(), Y_sk_ref.size(), 2e-3);

        // Skinny 32r (M=7)
        const uint32_t M_sk7 = 7;
        std::vector<double> Y_sk7_ref(size_t(M_sk7) * N, 0.0);
        for (uint32_t m = 0; m < M_sk7; ++m) {
            for (uint32_t r = 0; r < N; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += W_f64[size_t(r) * K + k] * X_f64[size_t(m) * K + k];
                Y_sk7_ref[size_t(m) * N + r] = acc;
            }
        }
        gp.M = M_sk7;
        std::memset(y_buf.contents(), 0, size_t(M_sk7) * N * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_skinny_mlx8_32r_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        all_ok &= check_tol("gemm_skinny_mlx8_32r_f32(M=7)", static_cast<float*>(y_buf.contents()), Y_sk7_ref.data(), Y_sk7_ref.size(), 2e-3);

        // Tiled M=35, N=71
        std::vector<double> Y_ti_ref(size_t(M_ti) * N_ti, 0.0);
        for (uint32_t m = 0; m < M_ti; ++m) {
            for (uint32_t r = 0; r < N_ti; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += W_f64[size_t(r) * K + k] * X_f64[size_t(m) * K + k];
                Y_ti_ref[size_t(m) * N_ti + r] = acc;
            }
        }
        gp.M = M_ti;
        gp.N = N_ti;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_tiled_mlx8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N_ti + 31) / 32, (M_ti + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemm_tiled_mlx8_f32(35x71)", static_cast<float*>(y_buf.contents()), Y_ti_ref.data(), Y_ti_ref.size(), 2e-3);

        std::vector<double> Y_ti_half_ref(size_t(M_ti) * N_ti, 0.0);
        for (uint32_t m = 0; m < M_ti; ++m) {
            for (uint32_t r = 0; r < N_ti; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += fp16_to_f64(f64_to_fp16(W_f64[size_t(r) * K + k])) *
                           fp16_to_f64(f64_to_fp16(X_f64[size_t(m) * K + k]));
                }
                Y_ti_half_ref[size_t(m) * N_ti + r] = acc;
            }
        }
        std::memset(y_buf.contents(), 0, Y_ti_ref.size() * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_tiled_mlx8_32x64_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N_ti + 63) / 64, (M_ti + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemm_tiled_mlx8_32x64_f32(fp16_ref)", static_cast<float*>(y_buf.contents()), Y_ti_half_ref.data(), Y_ti_half_ref.size(), 2e-2);

        std::memset(y_buf.contents(), 0, Y_ti_ref.size() * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_tiled_mlx8_64x64_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N_ti + 63) / 64, (M_ti + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        all_ok &= check_tol("gemm_tiled_mlx8_64x64_f32(fp16_ref)", static_cast<float*>(y_buf.contents()), Y_ti_half_ref.data(), Y_ti_half_ref.size(), 2e-2);
    }

    return all_ok;
}

// =============================================================================
// Test 2: NVFP4, MXFP8, Q8_0, BF16 GEMV/GEMM & Argmax Softcap
// =============================================================================

bool test_nvfp4_mxfp8_q8_bf16_argmax(MetalContext& ctx) {
    bool all_ok = true;
    std::mt19937 rng(777);
    std::uniform_real_distribution<double> u_x(-1.0, 1.0);
    std::uniform_int_distribution<int> u_nib(0, 15);
    std::uniform_real_distribution<double> u_sc(0.2, 8.0);

    const uint32_t N = 256, K = 2304;
    auto x_buf = ctx.alloc_shared(K * sizeof(float));
    auto y_buf = ctx.alloc_shared(N * sizeof(float));
    float* x_ptr = static_cast<float*>(x_buf.contents());
    std::vector<double> x_f64(K);
    for (uint32_t k = 0; k < K; ++k) {
        x_f64[k] = u_x(rng);
        x_ptr[k] = static_cast<float>(x_f64[k]);
    }

    // NVFP4
    {
        auto w_buf = ctx.alloc_shared(size_t(N) * (K / 2));
        auto s_buf = ctx.alloc_shared(size_t(N) * (K / 16));
        auto ws2_buf = ctx.alloc_shared(sizeof(float));
        uint8_t* wp = static_cast<uint8_t*>(w_buf.contents());
        uint8_t* sp = static_cast<uint8_t*>(s_buf.contents());
        float ws2 = 0.0025f;
        *static_cast<float*>(ws2_buf.contents()) = ws2;

        std::vector<double> y_ref(N, 0.0);
        for (uint32_t r = 0; r < N; ++r) {
            double acc = 0.0;
            for (uint32_t g = 0; g < K / 16; ++g) {
                uint8_t sb = f64_to_e4m3fn(u_sc(rng));
                sp[size_t(r) * (K / 16) + g] = sb;
                double sc = e4m3fn_to_f64(sb);
                for (uint32_t i = 0; i < 16; i += 2) {
                    uint8_t n0 = static_cast<uint8_t>(u_nib(rng));
                    uint8_t n1 = static_cast<uint8_t>(u_nib(rng));
                    wp[size_t(r) * (K / 2) + g * 8 + i / 2] = n0 | (n1 << 4);
                    acc += kE2M1[n0] * sc * ws2 * x_f64[g * 16 + i];
                    acc += kE2M1[n1] * sc * ws2 * x_f64[g * 16 + i + 1];
                }
            }
            y_ref[r] = acc;
        }
        InkGemvParams p{};
        p.K = K;
        p.N = N;
        p.b_offset = 0;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_nvfp4_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemv_nvfp4_f32", static_cast<float*>(y_buf.contents()), y_ref.data(), N, 1e-4);
    }

    // MXFP8
    {
        auto w_buf = ctx.alloc_shared(size_t(N) * K);
        auto s_buf = ctx.alloc_shared(size_t(N) * (K / 32));
        uint8_t* wp = static_cast<uint8_t*>(w_buf.contents());
        uint8_t* sp = static_cast<uint8_t*>(s_buf.contents());
        std::uniform_int_distribution<int> u_exp(122, 131);

        std::vector<double> y_ref(N, 0.0);
        for (uint32_t r = 0; r < N; ++r) {
            double acc = 0.0;
            for (uint32_t g = 0; g < K / 32; ++g) {
                uint8_t sb = static_cast<uint8_t>(u_exp(rng));
                sp[size_t(r) * (K / 32) + g] = sb;
                double sc = ue8m0_to_f64(sb);
                for (uint32_t i = 0; i < 32; ++i) {
                    uint8_t qb = f64_to_e4m3fn(u_x(rng) * 3.0);
                    wp[size_t(r) * K + g * 32 + i] = qb;
                    acc += e4m3fn_to_f64(qb) * sc * x_f64[g * 32 + i];
                }
            }
            y_ref[r] = acc;
        }
        InkGemvParams p{};
        p.K = K;
        p.N = N;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_mxfp8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemv_mxfp8_f32", static_cast<float*>(y_buf.contents()), y_ref.data(), N, 5e-4);
    }

    // Q8_0 GEMV & GEMM
    {
        const uint32_t M_q8 = 4;
        const size_t row_bytes = (K / 32) * 34;
        auto w_buf = ctx.alloc_shared(size_t(N) * row_bytes);
        auto xm_buf = ctx.alloc_shared(M_q8 * K * sizeof(float));
        auto ym_buf = ctx.alloc_shared(M_q8 * N * sizeof(float));
        uint8_t* wp = static_cast<uint8_t*>(w_buf.contents());
        float* xm = static_cast<float*>(xm_buf.contents());
        std::uniform_int_distribution<int> u_i8(-127, 127);

        std::vector<double> W_f64(size_t(N) * K);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t b = 0; b < K / 32; ++b) {
                uint16_t d_bits = f64_to_fp16(u_sc(rng) * 0.01);
                double d_val = fp16_to_f64(d_bits);
                uint8_t* blk = wp + size_t(r) * row_bytes + size_t(b) * 34;
                std::memcpy(blk, &d_bits, 2);
                for (uint32_t i = 0; i < 32; ++i) {
                    int8_t q = static_cast<int8_t>(u_i8(rng));
                    blk[2 + i] = static_cast<uint8_t>(q);
                    W_f64[size_t(r) * K + b * 32 + i] = d_val * static_cast<double>(q);
                }
            }
        }
        std::vector<double> Xm_f64(M_q8 * K);
        for (size_t i = 0; i < Xm_f64.size(); ++i) {
            Xm_f64[i] = u_x(rng);
            xm[i] = static_cast<float>(Xm_f64[i]);
        }
        std::vector<double> Ym_ref(M_q8 * N, 0.0);
        for (uint32_t m = 0; m < M_q8; ++m) {
            for (uint32_t r = 0; r < N; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += W_f64[size_t(r) * K + k] * Xm_f64[size_t(m) * K + k];
                Ym_ref[size_t(m) * N + r] = acc;
            }
        }

        InkGemvParams pv{};
        pv.K = K;
        pv.N = N;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_q8_0_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:xm_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&pv length:sizeof(pv) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemv_q8_0_f32", static_cast<float*>(y_buf.contents()), Ym_ref.data(), N, 1e-4);

        InkGemmParams pm{};
        pm.M = M_q8;
        pm.N = N;
        pm.K = K;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_q8_0_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:xm_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ym_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&pm length:sizeof(pm) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, M_q8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemm_q8_0_f32(M=4)", static_cast<float*>(ym_buf.contents()), Ym_ref.data(), Ym_ref.size(), 1e-4);

        std::memset(ym_buf.contents(), 0, Ym_ref.size() * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_q8_0_skinny_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:xm_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ym_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&pm length:sizeof(pm) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemm_q8_0_skinny_f32(M=4)", static_cast<float*>(ym_buf.contents()), Ym_ref.data(), Ym_ref.size(), 1e-3);

        std::vector<double> Ym_half_ref(size_t(M_q8) * N, 0.0);
        for (uint32_t m = 0; m < M_q8; ++m) {
            for (uint32_t r = 0; r < N; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += fp16_to_f64(f64_to_fp16(W_f64[size_t(r) * K + k])) *
                           fp16_to_f64(f64_to_fp16(Xm_f64[size_t(m) * K + k]));
                }
                Ym_half_ref[size_t(m) * N + r] = acc;
            }
        }
        std::memset(ym_buf.contents(), 0, Ym_ref.size() * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_tiled_q8_0_32x64_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:xm_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ym_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&pm length:sizeof(pm) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M_q8 + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemm_tiled_q8_0_32x64_f32(fp16_ref)", static_cast<float*>(ym_buf.contents()), Ym_half_ref.data(), Ym_half_ref.size(), 5e-3);
    }

    // Argmax softcap (vocab = 200058, tie-break check)
    {
        const uint32_t V = 200058;
        auto l_buf = ctx.alloc_shared(V * sizeof(float));
        auto cv_buf = ctx.alloc_shared(128 * sizeof(float));
        auto ci_buf = ctx.alloc_shared(128 * sizeof(int32_t));
        auto out_buf = ctx.alloc_shared(sizeof(int32_t));
        float* lp = static_cast<float*>(l_buf.contents());
        for (uint32_t i = 0; i < V; ++i) lp[i] = -5.0f + 0.00001f * (i % 100);
        lp[123456] = 42.5f;
        lp[199000] = 42.5f; // tie -> smaller index 123456 must win!

        InkArgmaxParams ap{};
        ap.vocab_size = V;
        ap.row_idx = 0;
        ap.num_chunks = 128;
        ap.softcap = 30.0f;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("argmax_softcap_stage1")];
            [enc setBuffer:l_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:cv_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ci_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("argmax_stage2")];
            [enc setBuffer:cv_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:ci_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        int32_t got = *static_cast<int32_t*>(out_buf.contents());
        bool ok = (got == 123456);
        std::printf("  %-36s got=%d (expected 123456) -> %s\n",
                    "argmax_softcap_stage1+2", got, ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }

    return all_ok;
}

// =============================================================================
// Test 3: Looped Transformer Ops (RMSNorm, AttnRes, Controller, sconv, Cody-Waite RoPE)
// =============================================================================

bool test_looped_ops(MetalContext& ctx) {
    bool all_ok = true;
    std::mt19937 rng(2025);
    std::uniform_real_distribution<double> u(-1.0, 1.0);

    // 1. RMSNorm (BF16 weight)
    {
        const uint32_t M = 3, D = 2304;
        auto x_buf = ctx.alloc_shared(M * D * sizeof(float));
        auto w_buf = ctx.alloc_shared(D * 2);
        auto y_buf = ctx.alloc_shared(M * D * sizeof(float));
        float* xp = static_cast<float*>(x_buf.contents());
        uint16_t* wp = static_cast<uint16_t*>(w_buf.contents());
        std::vector<double> X(M * D), W(D), Y_ref(M * D);
        for (uint32_t d = 0; d < D; ++d) {
            wp[d] = f64_to_bf16(0.5 + u(rng) * 0.4);
            W[d] = bf16_to_f64(wp[d]);
        }
        for (uint32_t m = 0; m < M; ++m) {
            double sq = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                X[m * D + d] = u(rng);
                xp[m * D + d] = static_cast<float>(X[m * D + d]);
                sq += X[m * D + d] * X[m * D + d];
            }
            double inv_rms = 1.0 / std::sqrt(sq / D + 1e-6);
            for (uint32_t d = 0; d < D; ++d) {
                Y_ref[m * D + d] = X[m * D + d] * inv_rms * W[d];
            }
        }
        InkRmsNormParams p{};
        p.M = M;
        p.D = D;
        p.eps = 1e-6f;
        p.has_weight = 1;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("rmsnorm_f32")];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        all_ok &= check_tol("rmsnorm_f32(BF16)", static_cast<float*>(y_buf.contents()), Y_ref.data(), Y_ref.size(), 1e-5);
    }

    // 2. AttnRes (n_states=4, n_queries=3, M=2, D=2304)
    {
        const uint32_t M = 2, D = 2304, NS = 4, NQ = 3;
        std::vector<MetalBuffer> s_bufs;
        std::vector<std::vector<double>> S_f64(NS, std::vector<double>(M * D));
        InkAttnResParams p{};
        p.M = M;
        p.D = D;
        p.n_states = NS;
        p.n_queries = NQ;
        p.eps = 1e-6f;
        p.q_stride_elems = D;
        for (uint32_t s = 0; s < NS; ++s) {
            s_bufs.push_back(ctx.alloc_shared(M * D * sizeof(float)));
            float* sp = static_cast<float*>(s_bufs.back().contents());
            for (size_t i = 0; i < M * D; ++i) {
                S_f64[s][i] = u(rng) * 2.0;
                sp[i] = static_cast<float>(S_f64[s][i]);
            }
            p.state_addrs[s] = s_bufs.back().gpu_address();
        }
        auto q_buf = ctx.alloc_shared(NQ * D * sizeof(float));
        auto out_buf = ctx.alloc_shared(NQ * M * D * sizeof(float));
        float* qp = static_cast<float*>(q_buf.contents());
        std::vector<double> Q_f64(NQ * D);
        for (size_t i = 0; i < Q_f64.size(); ++i) {
            Q_f64[i] = u(rng);
            qp[i] = static_cast<float>(Q_f64[i]);
        }

        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("attn_res_f32")];
            for (uint32_t s = 0; s < NS; ++s) {
                [enc useResource:s_bufs[s].mtl_buffer() usage:MTLResourceUsageRead];
            }
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        std::vector<double> Y_ref(NQ * M * D, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<std::vector<double>> K(NS, std::vector<double>(D));
            for (uint32_t s = 0; s < NS; ++s) {
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) sq += S_f64[s][m * D + d] * S_f64[s][m * D + d];
                double ir = 1.0 / std::sqrt(sq / D + 1e-6);
                for (uint32_t d = 0; d < D; ++d) K[s][d] = S_f64[s][m * D + d] * ir;
            }
            for (uint32_t q = 0; q < NQ; ++q) {
                double logits[4], mx = -1e30;
                for (uint32_t s = 0; s < NS; ++s) {
                    double dt = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dt += K[s][d] * Q_f64[q * D + d];
                    logits[s] = dt / std::sqrt(static_cast<double>(D));
                    mx = std::max(mx, logits[s]);
                }
                double esum = 0.0, w[4];
                for (uint32_t s = 0; s < NS; ++s) {
                    w[s] = std::exp(logits[s] - mx);
                    esum += w[s];
                }
                for (uint32_t s = 0; s < NS; ++s) w[s] /= esum;
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t s = 0; s < NS; ++s) acc += w[s] * K[s][d];
                    Y_ref[(q * M + m) * D + d] = acc;
                }
            }
        }
        all_ok &= check_tol("attn_res_f32", static_cast<float*>(out_buf.contents()), Y_ref.data(), Y_ref.size(), 1e-5);
    }

    // 3. MessageController (controller_rms_concat + gemv_bf16 + controller_apply)
    {
        const uint32_t M = 1, D = 2304, R = 64;
        auto x_buf = ctx.alloc_shared(D * sizeof(float));
        auto m_buf = ctx.alloc_shared(D * sizeof(float));
        auto pair_buf = ctx.alloc_shared(2 * D * sizeof(float));
        auto hid_buf = ctx.alloc_shared(R * sizeof(float));
        auto out_buf = ctx.alloc_shared(D * sizeof(float));
        auto dw_buf = ctx.alloc_shared(R * 2 * D * 2);
        auto fw_buf = ctx.alloc_shared(D * R * 2);
        auto gw_buf = ctx.alloc_shared(D * R * 2);

        float* xp = static_cast<float*>(x_buf.contents());
        float* mp = static_cast<float*>(m_buf.contents());
        uint16_t* dwp = static_cast<uint16_t*>(dw_buf.contents());
        uint16_t* fwp = static_cast<uint16_t*>(fw_buf.contents());
        uint16_t* gwp = static_cast<uint16_t*>(gw_buf.contents());

        std::vector<double> X(D), MSG(D), DW(R * 2 * D), FW(D * R), GW(D * R);
        for (uint32_t d = 0; d < D; ++d) {
            X[d] = u(rng); xp[d] = static_cast<float>(X[d]);
            MSG[d] = u(rng); mp[d] = static_cast<float>(MSG[d]);
        }
        for (size_t i = 0; i < DW.size(); ++i) { dwp[i] = f64_to_bf16(u(rng) * 0.05); DW[i] = bf16_to_f64(dwp[i]); }
        for (size_t i = 0; i < FW.size(); ++i) { fwp[i] = f64_to_bf16(u(rng) * 0.1); FW[i] = bf16_to_f64(fwp[i]); }
        for (size_t i = 0; i < GW.size(); ++i) { gwp[i] = f64_to_bf16(u(rng) * 0.1); GW[i] = bf16_to_f64(gwp[i]); }

        InkControllerParams cp{};
        cp.M = M; cp.D = D; cp.rank = R; cp.eps = 1e-6f;
        InkGemvParams gp{};
        gp.K = 2 * D; gp.N = R;

        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("controller_rms_concat_f32")];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:m_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:pair_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("gemv_bf16_f32")];
            [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:pair_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:hid_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((R + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("controller_apply_f32")];
            [enc setBuffer:hid_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:fw_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:m_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((D + 127) / 128, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });

        double sx = 0.0, sm = 0.0;
        for (uint32_t d = 0; d < D; ++d) { sx += X[d] * X[d]; sm += MSG[d] * MSG[d]; }
        double ix = 1.0 / std::sqrt(sx / D + 1e-6), im = 1.0 / std::sqrt(sm / D + 1e-6);
        std::vector<double> pair(2 * D), hid(R, 0.0), Y_ref(D);
        for (uint32_t d = 0; d < D; ++d) { pair[d] = X[d] * ix; pair[D + d] = MSG[d] * im; }
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < 2 * D; ++c) hid[r] += DW[r * 2 * D + c] * pair[c];
        }
        for (uint32_t d = 0; d < D; ++d) {
            double fa = 0.0, ga = 0.0;
            for (uint32_t r = 0; r < R; ++r) {
                fa += FW[d * R + r] * hid[r];
                ga += GW[d * R + r] * hid[r];
            }
            Y_ref[d] = (1.0 - std::tanh(fa)) * X[d] + std::tanh(ga) * MSG[d];
        }
        all_ok &= check_tol("controller_full_f32", static_cast<float*>(out_buf.contents()), Y_ref.data(), D, 2e-5);
    }

    // 4. Static & Dynamic sconv (streaming decode vs chunked prefill)
    {
        const uint32_t M = 5, D = 1024, RCAP = 16;
        auto in_buf = ctx.alloc_shared(M * D * sizeof(float));
        auto w_stat_buf = ctx.alloc_shared(D * 4 * 2);
        auto ring_buf = ctx.alloc_shared(RCAP * D * sizeof(float));
        auto out_pre_buf = ctx.alloc_shared(M * D * sizeof(float));
        auto out_dec_buf = ctx.alloc_shared(M * D * sizeof(float));
        std::memset(ring_buf.contents(), 0, RCAP * D * sizeof(float));

        float* inp = static_cast<float*>(in_buf.contents());
        uint16_t* wsp = static_cast<uint16_t*>(w_stat_buf.contents());
        std::vector<double> IN(M * D), W(D * 4);
        for (size_t i = 0; i < IN.size(); ++i) { IN[i] = u(rng); inp[i] = static_cast<float>(IN[i]); }
        for (size_t i = 0; i < W.size(); ++i) { wsp[i] = f64_to_bf16(u(rng) * 0.5); W[i] = bf16_to_f64(wsp[i]); }

        InkSconvParams sp{};
        sp.M = M; sp.D = D; sp.kernel_size = 4; sp.ring_pos = 0; sp.ring_cap = RCAP;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("sconv_static_f32")];
            [enc setBuffer:in_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:w_stat_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ring_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:out_pre_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        });

        // Token-by-token streaming with sconv_push_ring_f32
        std::memset(ring_buf.contents(), 0, RCAP * D * sizeof(float));
        for (uint32_t m = 0; m < M; ++m) {
            InkSconvParams sp1{};
            sp1.M = 1; sp1.D = D; sp1.kernel_size = 4; sp1.ring_pos = m; sp1.ring_cap = RCAP;
            run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:ctx.pipeline("sconv_static_f32")];
                [enc setBuffer:in_buf.mtl_buffer() offset:m * D * sizeof(float) atIndex:0];
                [enc setBuffer:w_stat_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:ring_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:out_dec_buf.mtl_buffer() offset:m * D * sizeof(float) atIndex:3];
                [enc setBytes:&sp1 length:sizeof(sp1) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:ctx.pipeline("sconv_push_ring_f32")];
                [enc setBuffer:in_buf.mtl_buffer() offset:m * D * sizeof(float) atIndex:0];
                [enc setBuffer:ring_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBytes:&sp1 length:sizeof(sp1) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            });
        }

        std::vector<double> Y_ref(M * D);
        double inv_sq5 = 1.0 / std::sqrt(5.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 0; c < D; ++c) {
                double u3 = IN[m * D + c];
                double u2 = (m >= 1) ? IN[(m - 1) * D + c] : 0.0;
                double u1 = (m >= 2) ? IN[(m - 2) * D + c] : 0.0;
                double u0 = (m >= 3) ? IN[(m - 3) * D + c] : 0.0;
                Y_ref[m * D + c] = (W[c * 4 + 0] * u0 + W[c * 4 + 1] * u1 + W[c * 4 + 2] * u2 + W[c * 4 + 3] * u3 + u3) * inv_sq5;
            }
        }
        all_ok &= check_tol("sconv_static_f32(prefill)", static_cast<float*>(out_pre_buf.contents()), Y_ref.data(), Y_ref.size(), 1e-6);
        all_ok &= check_tol("sconv_static_f32(stream)", static_cast<float*>(out_dec_buf.contents()), Y_ref.data(), Y_ref.size(), 1e-6);

        // Dynamic sconv
        auto dyn_w_buf = ctx.alloc_shared(M * 8 * 4 * sizeof(float));
        float* dwp = static_cast<float*>(dyn_w_buf.contents());
        std::vector<double> DYN(M * 8 * 4);
        for (size_t i = 0; i < DYN.size(); ++i) { DYN[i] = u(rng) * 0.3; dwp[i] = static_cast<float>(DYN[i]); }
        std::memset(ring_buf.contents(), 0, RCAP * D * sizeof(float));
        InkDynSconvParams dp{};
        dp.M = M; dp.D = D; dp.n_kv_heads = 8; dp.head_dim = 128; dp.ring_pos = 0; dp.ring_cap = RCAP;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("sconv_dynamic_f32")];
            [enc setBuffer:in_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:w_stat_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:dyn_w_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:ring_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:out_pre_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        });
        std::vector<double> Yd_ref(M * D);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 0; c < D; ++c) {
                uint32_t h = c / 128;
                double u0 = IN[m * D + c];
                double u1 = (m >= 1) ? IN[(m - 1) * D + c] : 0.0;
                double u2 = (m >= 2) ? IN[(m - 2) * D + c] : 0.0;
                double u3 = (m >= 3) ? IN[(m - 3) * D + c] : 0.0;
                double w0 = W[0 * D + c] + DYN[(m * 8 + h) * 4 + 0];
                double w1 = W[1 * D + c] + DYN[(m * 8 + h) * 4 + 1];
                double w2 = W[2 * D + c] + DYN[(m * 8 + h) * 4 + 2];
                double w3 = W[3 * D + c] + DYN[(m * 8 + h) * 4 + 3];
                Yd_ref[m * D + c] = (w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3 + u0) / 3.0;
            }
        }
        all_ok &= check_tol("sconv_dynamic_f32(M=5)", static_cast<float*>(out_pre_buf.contents()), Yd_ref.data(), Yd_ref.size(), 1e-6);
    }

    // 5. Cody-Waite NeoX RoPE at pos = 1,048,575 (1M context!)
    {
        const uint32_t n_heads = 24, hd = 128;
        const uint32_t pos = 1048575;
        auto v_buf = ctx.alloc_shared(n_heads * hd * sizeof(float));
        float* vp = static_cast<float*>(v_buf.contents());
        std::vector<double> V(n_heads * hd), V_ref(n_heads * hd);
        for (size_t i = 0; i < V.size(); ++i) { V[i] = u(rng) * 2.0; vp[i] = static_cast<float>(V[i]); }

        InkRopeParams rp{};
        rp.M = 1; rp.n_heads = n_heads; rp.head_dim = hd; rp.pos_offset = pos; rp.theta = 1000000.0f;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("rope_neox_f32")];
            [enc setBuffer:v_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBytes:&rp length:sizeof(rp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(hd / 2, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        });
        for (uint32_t h = 0; h < n_heads; ++h) {
            for (uint32_t d = 0; d < hd / 2; ++d) {
                double freq = 1.0 / std::pow(1000000.0, 2.0 * d / static_cast<double>(hd));
                double angle = static_cast<double>(pos) * freq;
                double c = std::cos(angle), s = std::sin(angle);
                double x0 = V[h * hd + d], x1 = V[h * hd + hd / 2 + d];
                V_ref[h * hd + d] = x0 * c - x1 * s;
                V_ref[h * hd + hd / 2 + d] = x1 * c + x0 * s;
            }
        }
        all_ok &= check_tol("rope_neox_f32(pos=1048575)", static_cast<float*>(v_buf.contents()), V_ref.data(), V_ref.size(), 5e-5);
    }

    return all_ok;
}

// =============================================================================
// Test 4: 128-Expert MoE (Router + NVFP4 + MXFP8) & GQA Attention (SWA + Global)
// =============================================================================

bool test_moe_and_attention(MetalContext& ctx) {
    bool all_ok = true;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::uniform_int_distribution<int> u_nib(0, 15);
    std::uniform_real_distribution<double> u_sc(0.3, 4.0);

    // 1. 128-Expert Top-8 NVFP4 MoE Decode
    {
        const uint32_t D = 2304, I = 1152, E = 128;
        auto h_buf = ctx.alloc_shared(D * sizeof(float));
        auto r_w_buf = ctx.alloc_shared(E * D * 2);
        auto r_b_buf = ctx.alloc_shared(E * sizeof(float));
        auto top_id_buf = ctx.alloc_shared(8 * sizeof(uint32_t));
        auto top_wt_buf = ctx.alloc_shared(8 * sizeof(float));
        auto act_buf = ctx.alloc_shared(8 * I * sizeof(float));
        auto eout_buf = ctx.alloc_shared(8 * D * sizeof(float));
        auto out_buf = ctx.alloc_shared(D * sizeof(float));

        auto gw_buf = ctx.alloc_shared(size_t(E) * I * (D / 2));
        auto gs_buf = ctx.alloc_shared(size_t(E) * I * (D / 16));
        auto gws2_buf = ctx.alloc_shared(E * sizeof(float));
        auto uw_buf = ctx.alloc_shared(size_t(E) * I * (D / 2));
        auto us_buf = ctx.alloc_shared(size_t(E) * I * (D / 16));
        auto uws2_buf = ctx.alloc_shared(E * sizeof(float));
        auto dw_buf = ctx.alloc_shared(size_t(E) * D * (I / 2));
        auto ds_buf = ctx.alloc_shared(size_t(E) * D * (I / 16));
        auto dws2_buf = ctx.alloc_shared(E * sizeof(float));

        float* hp = static_cast<float*>(h_buf.contents());
        uint16_t* rwp = static_cast<uint16_t*>(r_w_buf.contents());
        float* rbp = static_cast<float*>(r_b_buf.contents());
        std::vector<double> H(D), RW(E * D), RB(E);
        for (uint32_t d = 0; d < D; ++d) { H[d] = u(rng); hp[d] = static_cast<float>(H[d]); }
        for (uint32_t e = 0; e < E; ++e) {
            RB[e] = u(rng) * 0.2;
            rbp[e] = static_cast<float>(RB[e]);
            for (uint32_t d = 0; d < D; ++d) {
                rwp[e * D + d] = f64_to_bf16(u(rng) * 0.05);
                RW[e * D + d] = bf16_to_f64(rwp[e * D + d]);
            }
        }

        // Compute router reference
        std::vector<double> scores(E);
        std::vector<std::pair<double, int>> ranked(E);
        for (uint32_t e = 0; e < E; ++e) {
            double dot = 0.0;
            for (uint32_t d = 0; d < D; ++d) dot += RW[e * D + d] * H[d];
            scores[e] = sigmoid_f64(dot);
            ranked[e] = {scores[e] + RB[e], -static_cast<int>(e)};
        }
        std::sort(ranked.rbegin(), ranked.rend());
        uint32_t ref_ids[8];
        double ref_wts[8], ssum = 0.0;
        for (int k = 0; k < 8; ++k) {
            ref_ids[k] = static_cast<uint32_t>(-ranked[k].second);
            ssum += scores[ref_ids[k]];
        }
        for (int k = 0; k < 8; ++k) ref_wts[k] = (scores[ref_ids[k]] / (ssum + 1e-20)) * 8.0;

        // Populate ONLY the 8 active experts' weights (fast test setup)
        uint8_t* gwp = static_cast<uint8_t*>(gw_buf.contents());
        uint8_t* gsp = static_cast<uint8_t*>(gs_buf.contents());
        float* gws2 = static_cast<float*>(gws2_buf.contents());
        uint8_t* uwp = static_cast<uint8_t*>(uw_buf.contents());
        uint8_t* usp = static_cast<uint8_t*>(us_buf.contents());
        float* uws2 = static_cast<float*>(uws2_buf.contents());
        uint8_t* dwp = static_cast<uint8_t*>(dw_buf.contents());
        uint8_t* dsp = static_cast<uint8_t*>(ds_buf.contents());
        float* dws2 = static_cast<float*>(dws2_buf.contents());

        std::vector<double> Y_ref(D, 0.0);
        for (int k = 0; k < 8; ++k) {
            uint32_t e = ref_ids[k];
            gws2[e] = 0.01f; uws2[e] = 0.01f; dws2[e] = 0.01f;
            std::vector<double> act_ref(I, 0.0);
            for (uint32_t r = 0; r < I; ++r) {
                double ga = 0.0, ua = 0.0;
                for (uint32_t g = 0; g < D / 16; ++g) {
                    uint8_t sb_g = f64_to_e4m3fn(u_sc(rng));
                    uint8_t sb_u = f64_to_e4m3fn(u_sc(rng));
                    gsp[(size_t(e) * I + r) * (D / 16) + g] = sb_g;
                    usp[(size_t(e) * I + r) * (D / 16) + g] = sb_u;
                    double scg = e4m3fn_to_f64(sb_g), scu = e4m3fn_to_f64(sb_u);
                    for (uint32_t i = 0; i < 16; i += 2) {
                        uint8_t gn0 = u_nib(rng), gn1 = u_nib(rng);
                        uint8_t un0 = u_nib(rng), un1 = u_nib(rng);
                        gwp[(size_t(e) * I + r) * (D / 2) + g * 8 + i / 2] = gn0 | (gn1 << 4);
                        uwp[(size_t(e) * I + r) * (D / 2) + g * 8 + i / 2] = un0 | (un1 << 4);
                        ga += (kE2M1[gn0] * H[g * 16 + i] + kE2M1[gn1] * H[g * 16 + i + 1]) * scg;
                        ua += (kE2M1[un0] * H[g * 16 + i] + kE2M1[un1] * H[g * 16 + i + 1]) * scu;
                    }
                }
                ga *= 0.01;
                ua *= 0.01;
                act_ref[r] = (std::tanh(ga / 4.0) * 4.0) * sigmoid_f64(ga) * (std::tanh(ua / 25.0) * 25.0);
            }
            for (uint32_t r = 0; r < D; ++r) {
                double da = 0.0;
                for (uint32_t g = 0; g < I / 16; ++g) {
                    uint8_t sb_d = f64_to_e4m3fn(u_sc(rng));
                    dsp[(size_t(e) * D + r) * (I / 16) + g] = sb_d;
                    double scd = e4m3fn_to_f64(sb_d);
                    for (uint32_t i = 0; i < 16; i += 2) {
                        uint8_t dn0 = u_nib(rng), dn1 = u_nib(rng);
                        dwp[(size_t(e) * D + r) * (I / 2) + g * 8 + i / 2] = dn0 | (dn1 << 4);
                        da += (kE2M1[dn0] * act_ref[g * 16 + i] + kE2M1[dn1] * act_ref[g * 16 + i + 1]) * scd;
                    }
                }
                Y_ref[r] += da * 0.01 * ref_wts[k];
            }
        }

        InkMoeParams mp{};
        mp.hidden_dim = D; mp.inter_dim = I; mp.num_experts = E; mp.top_k = 8; mp.M = 1;
        uint64_t zero = 0;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("moe_route_f32")];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_w_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:r_b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:top_id_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:top_wt_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc setBytes:&zero length:sizeof(zero) atIndex:6];
            [enc setBytes:&zero length:sizeof(zero) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_nvfp4_decode_gate_up_f32")];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:top_id_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gws2_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:uw_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:uws2_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((I + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_nvfp4_decode_down_f32")];
            [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:top_id_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:top_wt_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:ds_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:dws2_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:eout_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_reduce_top8_f32")];
            [enc setBuffer:eout_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });

        const uint32_t* got_ids = static_cast<const uint32_t*>(top_id_buf.contents());
        bool ids_match = std::equal(got_ids, got_ids + 8, ref_ids);
        std::printf("  %-36s ids_match=%s\n", "moe_route_f32", ids_match ? "PASS" : "FAIL");
        all_ok &= ids_match;
        all_ok &= check_tol("moe_nvfp4_decode_full", static_cast<float*>(out_buf.contents()), Y_ref.data(), D, 2e-3);

        // Also test 8l/4l low-register NVFP4 MoE decode kernels
        std::memset(out_buf.contents(), 0, D * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("moe_nvfp4_decode_gate_up_8l_f32")];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:top_id_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gws2_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:uw_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:uws2_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((I + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_nvfp4_decode_down_4l_f32")];
            [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:top_id_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:top_wt_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:ds_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:dws2_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:eout_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_reduce_top8_f32")];
            [enc setBuffer:eout_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("moe_nvfp4_decode_8l_4l", static_cast<float*>(out_buf.contents()), Y_ref.data(), D, 2e-3);

        // Also test moe_reduce_top8_sconv_f32
        {
            auto sw_buf = ctx.alloc_shared(D * 4 * 2);
            auto ring_buf = ctx.alloc_shared(16 * D * sizeof(float));
            auto res_buf = ctx.alloc_shared(D * sizeof(float));
            auto fused_out_buf = ctx.alloc_shared(D * sizeof(float));
            std::memset(ring_buf.contents(), 0, 16 * D * sizeof(float));
            std::vector<double> Y_ms_ref(D);
            for (uint32_t d = 0; d < D; ++d) {
                double w3 = 0.25;
                for (int j = 0; j < 4; ++j) static_cast<uint16_t*>(sw_buf.contents())[d * 4 + j] = f64_to_bf16(w3);
                double w3_q = bf16_to_f64(f64_to_bf16(w3));
                double rv = 0.5;
                static_cast<float*>(res_buf.contents())[d] = static_cast<float>(rv);
                Y_ms_ref[d] = rv + (w3_q * Y_ref[d] + Y_ref[d]) / std::sqrt(5.0);
            }
            InkSconvParams sp{};
            sp.M = 1; sp.D = D; sp.kernel_size = 4; sp.ring_pos = 0; sp.ring_cap = 16; sp.update_state = 3;
            run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:ctx.pipeline("moe_reduce_top8_sconv_f32")];
                [enc setBuffer:eout_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:sw_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:ring_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:fused_out_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:res_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            all_ok &= check_tol("moe_reduce_top8_sconv_f32", static_cast<float*>(fused_out_buf.contents()), Y_ms_ref.data(), D, 2e-3);
        }
    }

    // 2. GQA Attention (d_rel + virtual sink + log_scaling + decode split vs prefill + qtiled/FP8)
    {
        const uint32_t M = 37, n_q = 24, n_kv = 8, hd = 128, d_rel = 16, rel_ext = 1024;
        const uint32_t swa_cap = 1024;
        auto q_buf = ctx.alloc_shared(M * n_q * hd * sizeof(float));
        auto k_buf = ctx.alloc_shared(M * n_kv * hd * sizeof(float));
        auto v_buf = ctx.alloc_shared(M * n_kv * hd * sizeof(float));
        auto r_buf = ctx.alloc_shared(M * n_q * d_rel * sizeof(float));
        auto gate_buf = ctx.alloc_shared(M * n_q * hd * sizeof(float));
        auto sink_buf = ctx.alloc_shared(M * n_q * sizeof(float));
        auto q_sc_buf = ctx.alloc_shared(n_q * hd * 2);
        auto r_sc_buf = ctx.alloc_shared(n_q * d_rel * 2);
        auto rel_proj_buf = ctx.alloc_shared(d_rel * rel_ext * 2);
        auto swa_k_buf = ctx.alloc_shared(swa_cap * n_kv * hd * 2);
        auto swa_v_buf = ctx.alloc_shared(swa_cap * n_kv * hd * 2);
        auto pt_buf = ctx.alloc_shared(sizeof(KvPageEntryHost));
        auto out_pre_buf = ctx.alloc_shared(M * n_q * hd * sizeof(float));
        auto out_dec_buf = ctx.alloc_shared(n_q * hd * sizeof(float));
        auto sp_m_buf = ctx.alloc_shared(n_q * 4 * sizeof(float));
        auto sp_l_buf = ctx.alloc_shared(n_q * 4 * sizeof(float));
        auto sp_o_buf = ctx.alloc_shared(n_q * 4 * hd * sizeof(float));

        auto fill = [&](const MetalBuffer& b, size_t n, std::vector<double>& dst, double sc) {
            float* p = static_cast<float*>(b.contents());
            dst.resize(n);
            for (size_t i = 0; i < n; ++i) { dst[i] = u(rng) * sc; p[i] = static_cast<float>(dst[i]); }
        };
        std::vector<double> Q, K, V, R, G, S, QS(n_q * hd), RS(n_q * d_rel), RP(d_rel * rel_ext);
        fill(q_buf, M * n_q * hd, Q, 1.0);
        fill(k_buf, M * n_kv * hd, K, 1.0);
        fill(v_buf, M * n_kv * hd, V, 1.0);
        fill(r_buf, M * n_q * d_rel, R, 1.0);
        fill(gate_buf, M * n_q * hd, G, 1.0);
        fill(sink_buf, M * n_q, S, 2.0);
        for (size_t i = 0; i < QS.size(); ++i) { auto b = f64_to_bf16(1.0 + u(rng) * 0.2); static_cast<uint16_t*>(q_sc_buf.contents())[i] = b; QS[i] = bf16_to_f64(b); }
        for (size_t i = 0; i < RS.size(); ++i) { auto b = f64_to_bf16(1.0 + u(rng) * 0.2); static_cast<uint16_t*>(r_sc_buf.contents())[i] = b; RS[i] = bf16_to_f64(b); }
        for (size_t i = 0; i < RP.size(); ++i) { auto b = f64_to_bf16(u(rng) * 0.2); static_cast<uint16_t*>(rel_proj_buf.contents())[i] = b; RP[i] = bf16_to_f64(b); }

        InkKvPrepParams kp{};
        kp.M = M; kp.pos_offset = 0; kp.is_global = 0; kp.kv_ring_cap = swa_cap; kp.kv_is_fp8 = 0;
        InkAttnParams ap{};
        ap.M = M; ap.seq_len_before = 0; ap.window_size = swa_cap; ap.kv_page_tokens = swa_cap; ap.kv_is_fp8 = 0;
        uint64_t zero = 0;
        uint32_t n_splits = 4;

        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("attn_prep_q_r_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:q_sc_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:r_sc_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&kp length:sizeof(kp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((M * n_q + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("attn_prep_store_kv_f32")];
            [enc setBuffer:k_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:v_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((M * n_kv + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("attn_prefill_gqa_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rel_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:out_pre_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(M, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Also test decode split+reduce on last token m = M - 1
            InkAttnParams ap_dec = ap;
            ap_dec.M = 1;
            ap_dec.seq_len_before = M - 1;
            [enc setComputePipelineState:ctx.pipeline("attn_decode_gqa_split_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:(M - 1) * n_q * hd * sizeof(float) atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:(M - 1) * n_q * d_rel * sizeof(float) atIndex:1];
            [enc setBuffer:rel_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:sp_m_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:sp_l_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:sp_o_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap_dec length:sizeof(ap_dec) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(n_splits, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("attn_decode_gqa_reduce_f32")];
            [enc setBuffer:sp_m_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:sp_l_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:sp_o_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:(M - 1) * n_q * sizeof(float) atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:(M - 1) * n_q * hd * sizeof(float) atIndex:4];
            [enc setBuffer:out_dec_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&ap_dec length:sizeof(ap_dec) atIndex:6];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        });

        // Compute FP64 reference (note KV stored in BF16 in cache)
        std::vector<double> Qp(M * n_q * hd), Rp(M * n_q * d_rel), Kp(M * n_kv * hd), Vp(M * n_kv * hd);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < n_q; ++h) {
                double qsq = 0.0, rsq = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    double v = Q[(m * n_q + h) * hd + d] * QS[h * hd + d];
                    Qp[(m * n_q + h) * hd + d] = v;
                    qsq += v * v;
                }
                double qm = std::min(1.0, 22.627417 / (std::sqrt(qsq) + 1e-6));
                for (uint32_t d = 0; d < hd; ++d) Qp[(m * n_q + h) * hd + d] *= qm;

                for (uint32_t d = 0; d < d_rel; ++d) {
                    double v = R[(m * n_q + h) * d_rel + d] * RS[h * d_rel + d];
                    Rp[(m * n_q + h) * d_rel + d] = v;
                    rsq += v * v;
                }
                double rm = std::min(1.0, 8.0 / (std::sqrt(rsq) + 1e-6));
                for (uint32_t d = 0; d < d_rel; ++d) Rp[(m * n_q + h) * d_rel + d] *= rm;
            }
            for (uint32_t h = 0; h < n_kv; ++h) {
                double ksq = 0.0, vsq = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    ksq += K[(m * n_kv + h) * hd + d] * K[(m * n_kv + h) * hd + d];
                    vsq += V[(m * n_kv + h) * hd + d] * V[(m * n_kv + h) * hd + d];
                }
                double km = std::min(1.0, 22.627417 / (std::sqrt(ksq) + 1e-6));
                double vm = 1.0 / std::sqrt(vsq / hd + 1e-6);
                for (uint32_t d = 0; d < hd; ++d) {
                    Kp[(m * n_kv + h) * hd + d] = bf16_to_f64(f64_to_bf16(K[(m * n_kv + h) * hd + d] * km));
                    Vp[(m * n_kv + h) * hd + d] = bf16_to_f64(f64_to_bf16(V[(m * n_kv + h) * hd + d] * vm));
                }
            }
        }

        std::vector<double> O_ref(M * n_q * hd, 0.0);
        double scale = 1.0 / std::sqrt(static_cast<double>(hd));
        for (uint32_t tq = 0; tq < M; ++tq) {
            for (uint32_t h = 0; h < n_q; ++h) {
                uint32_t kvh = h / 3;
                double s_h = S[tq * n_q + h];
                std::vector<double> sc(tq + 1);
                double mx = s_h;
                for (uint32_t tk = 0; tk <= tq; ++tk) {
                    double qk = 0.0;
                    for (uint32_t d = 0; d < hd; ++d) qk += Qp[(tq * n_q + h) * hd + d] * Kp[(tk * n_kv + kvh) * hd + d];
                    double rb = 0.0;
                    uint32_t dist = tq - tk;
                    for (uint32_t m = 0; m < d_rel; ++m) rb += Rp[(tq * n_q + h) * d_rel + m] * RP[m * rel_ext + dist];
                    sc[tk] = qk * scale + rb;
                    mx = std::max(mx, sc[tk]);
                }
                double denom = std::exp(s_h - mx);
                std::vector<double> ex(tq + 1);
                for (uint32_t tk = 0; tk <= tq; ++tk) { ex[tk] = std::exp(sc[tk] - mx); denom += ex[tk]; }
                for (uint32_t d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (uint32_t tk = 0; tk <= tq; ++tk) acc += (ex[tk] / denom) * Vp[(tk * n_kv + kvh) * hd + d];
                    O_ref[(tq * n_q + h) * hd + d] = acc * sigmoid_f64(G[(tq * n_q + h) * hd + d]);
                }
            }
        }
        all_ok &= check_tol("attn_prefill_gqa_f32(d_rel+sink)", static_cast<float*>(out_pre_buf.contents()), O_ref.data(), O_ref.size(), 5e-4);
        all_ok &= check_tol("attn_decode_gqa_split+reduce", static_cast<float*>(out_dec_buf.contents()), &O_ref[(M - 1) * n_q * hd], n_q * hd, 5e-4);

        // Multi-token M=6 attn_decode_gqa_split_f32 + attn_decode_gqa_reduce_f32 (tgid.z = m, tgid.y = m)
        auto msp_m = ctx.alloc_shared(M * n_q * 4 * sizeof(float));
        auto msp_l = ctx.alloc_shared(M * n_q * 4 * sizeof(float));
        auto msp_o = ctx.alloc_shared(M * n_q * 4 * hd * sizeof(float));
        auto mout_buf = ctx.alloc_shared(M * n_q * hd * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            InkAttnParams ap_m = ap;
            ap_m.M = M;
            ap_m.seq_len_before = 0;
            [enc setComputePipelineState:ctx.pipeline("attn_decode_gqa_split_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rel_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:msp_m.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:msp_l.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:msp_o.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap_m length:sizeof(ap_m) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(n_splits, n_kv, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("attn_decode_gqa_reduce_f32")];
            [enc setBuffer:msp_m.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:msp_l.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:msp_o.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:mout_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&ap_m length:sizeof(ap_m) atIndex:6];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        });
        all_ok &= check_tol("attn_decode_gqa_split(M=37)", static_cast<float*>(mout_buf.contents()), O_ref.data(), O_ref.size(), 5e-4);

        // Q-tiled FlashAttention prefill (BQ=16 and BQ=32) on BF16 SWA
        auto qt16_buf = ctx.alloc_shared(M * n_q * hd * sizeof(float));
        auto qt32_buf = ctx.alloc_shared(M * n_q * hd * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("attn_prefill_gqa_qtiled_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rel_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:qt16_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("attn_prefill_gqa_qtiled32_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rel_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:qt32_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        });
        std::vector<double> O_pre_gpu(M * n_q * hd);
        for (size_t i = 0; i < O_pre_gpu.size(); ++i) O_pre_gpu[i] = static_cast<double>(static_cast<float*>(out_pre_buf.contents())[i]);
        all_ok &= check_tol("attn_prefill_gqa_qtiled(vs_pre)", static_cast<float*>(qt16_buf.contents()), O_pre_gpu.data(), O_pre_gpu.size(), 1e-5);
        all_ok &= check_tol("attn_prefill_gqa_qtiled32(vs_pre)", static_cast<float*>(qt32_buf.contents()), O_pre_gpu.data(), O_pre_gpu.size(), 1e-5);

        // Global paged FP8 KV path (attn_prep_store_kv_f32 + attn_prefill_gqa_qtiled32_f32)
        const uint32_t page_tok = 64;
        auto gl_k_buf = ctx.alloc_shared(page_tok * n_kv * hd);
        auto gl_v_buf = ctx.alloc_shared(page_tok * n_kv * hd);
        auto* pt = static_cast<KvPageEntryHost*>(pt_buf.contents());
        pt[0].k_addr = [gl_k_buf.mtl_buffer() gpuAddress];
        pt[0].v_addr = [gl_v_buf.mtl_buffer() gpuAddress];
        InkKvPrepParams kp_fp8{};
        kp_fp8.M = M; kp_fp8.pos_offset = 0; kp_fp8.is_global = 1; kp_fp8.kv_ring_cap = page_tok; kp_fp8.kv_is_fp8 = 1;
        InkAttnParams ap_fp8 = ap;
        ap_fp8.window_size = 0; ap_fp8.kv_page_tokens = page_tok; ap_fp8.kv_is_fp8 = 1;
        std::memset(qt32_buf.contents(), 0, M * n_q * hd * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc useResource:gl_k_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:gl_v_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc setComputePipelineState:ctx.pipeline("attn_prep_store_kv_f32")];
            [enc setBuffer:k_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:v_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&kp_fp8 length:sizeof(kp_fp8) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((M * n_kv + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("attn_prefill_gqa_qtiled32_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rel_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:qt32_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap_fp8 length:sizeof(ap_fp8) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        });
        const auto* gk_u8 = static_cast<const uint8_t*>(gl_k_buf.contents());
        const auto* gv_u8 = static_cast<const uint8_t*>(gl_v_buf.contents());
        std::vector<double> O_fp8_ref(M * n_q * hd, 0.0);
        for (uint32_t tq = 0; tq < M; ++tq) {
            for (uint32_t h = 0; h < n_q; ++h) {
                uint32_t kvh = h / 3;
                double s_h = S[tq * n_q + h];
                std::vector<double> sc(tq + 1);
                double mx = s_h;
                for (uint32_t tk = 0; tk <= tq; ++tk) {
                    double qk = 0.0;
                    for (uint32_t d = 0; d < hd; ++d) {
                        double kv = e4m3fn_to_f64(gk_u8[(tk * n_kv + kvh) * hd + d]);
                        qk += Qp[(tq * n_q + h) * hd + d] * kv;
                    }
                    double rb = 0.0;
                    uint32_t dist = tq - tk;
                    for (uint32_t m = 0; m < d_rel; ++m) rb += Rp[(tq * n_q + h) * d_rel + m] * RP[m * rel_ext + dist];
                    sc[tk] = qk * scale + rb;
                    mx = std::max(mx, sc[tk]);
                }
                double denom = std::exp(s_h - mx);
                std::vector<double> ex(tq + 1);
                for (uint32_t tk = 0; tk <= tq; ++tk) { ex[tk] = std::exp(sc[tk] - mx); denom += ex[tk]; }
                for (uint32_t d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (uint32_t tk = 0; tk <= tq; ++tk) {
                        double vv = e4m3fn_to_f64(gv_u8[(tk * n_kv + kvh) * hd + d]);
                        acc += (ex[tk] / denom) * vv;
                    }
                    O_fp8_ref[(tq * n_q + h) * hd + d] = acc * sigmoid_f64(G[(tq * n_q + h) * hd + d]);
                }
            }
        }
        all_ok &= check_tol("attn_qtiled32_fp8_global(M=37)", static_cast<float*>(qt32_buf.contents()), O_fp8_ref.data(), O_fp8_ref.size(), 5e-4);

        // MMA FlashAttention prefill (attn_prefill_gqa_mma_f32): test both !skip_rel (M=37, pos=0..36) and skip_rel transition (pos=1280..1316)
        std::memset(qt32_buf.contents(), 0, M * n_q * hd * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc useResource:gl_k_buf.mtl_buffer() usage:MTLResourceUsageRead];
            [enc useResource:gl_v_buf.mtl_buffer() usage:MTLResourceUsageRead];
            [enc setComputePipelineState:ctx.pipeline("attn_prefill_gqa_mma_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rel_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:qt32_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap_fp8 length:sizeof(ap_fp8) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        });
        all_ok &= check_tol("attn_prefill_gqa_mma(M=37)", static_cast<float*>(qt32_buf.contents()), O_fp8_ref.data(), O_fp8_ref.size(), 5e-3);

        // seq_len_before = 1280 exercises skip_rel (t < 256) + !skip_rel (t >= 256) in the same dispatch
        const uint32_t page2_tok = 2048;
        auto gl2_k_buf = ctx.alloc_shared(page2_tok * n_kv * hd);
        auto gl2_v_buf = ctx.alloc_shared(page2_tok * n_kv * hd);
        {
            std::uniform_int_distribution<int> u_fp8(0x28, 0x44);
            auto* pk = static_cast<uint8_t*>(gl2_k_buf.contents());
            auto* pv = static_cast<uint8_t*>(gl2_v_buf.contents());
            for (size_t i = 0; i < size_t(page2_tok) * n_kv * hd; ++i) {
                pk[i] = static_cast<uint8_t>(u_fp8(rng));
                pv[i] = static_cast<uint8_t>(u_fp8(rng));
            }
        }
        pt[0].k_addr = [gl2_k_buf.mtl_buffer() gpuAddress];
        pt[0].v_addr = [gl2_v_buf.mtl_buffer() gpuAddress];
        InkAttnParams ap_skip = ap_fp8;
        ap_skip.seq_len_before = 1280;
        ap_skip.kv_page_tokens = page2_tok;
        std::memset(qt16_buf.contents(), 0, M * n_q * hd * sizeof(float));
        std::memset(qt32_buf.contents(), 0, M * n_q * hd * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc useResource:gl2_k_buf.mtl_buffer() usage:MTLResourceUsageRead];
            [enc useResource:gl2_v_buf.mtl_buffer() usage:MTLResourceUsageRead];
            [enc setComputePipelineState:ctx.pipeline("attn_prefill_gqa_qtiled32_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rel_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:qt16_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap_skip length:sizeof(ap_skip) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("attn_prefill_gqa_mma_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rel_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:swa_k_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:swa_v_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:qt32_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap_skip length:sizeof(ap_skip) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        });
        std::vector<double> O_skip_ref(M * n_q * hd);
        for (size_t i = 0; i < O_skip_ref.size(); ++i) O_skip_ref[i] = static_cast<double>(static_cast<float*>(qt16_buf.contents())[i]);
        all_ok &= check_tol("attn_prefill_gqa_mma(skip_rel)", static_cast<float*>(qt32_buf.contents()), O_skip_ref.data(), O_skip_ref.size(), 5e-3);
    }

    // 2b. gemv_bf16_1row_f32 + moe_topk8_from_logits_f32 + active-union indirect MoE (NVFP4 & MXFP8, <140 MB RAM)
    {
        const uint32_t M = 4, D = 1024, I = 512, E = 128;
        auto h_buf = ctx.alloc_shared(M * D * sizeof(float));
        auto rw_buf = ctx.alloc_shared(E * D * 2);
        auto rb_buf = ctx.alloc_shared(E * sizeof(float));
        auto rlog_buf = ctx.alloc_shared(M * E * sizeof(float));
        auto tid_buf = ctx.alloc_shared(M * 8 * sizeof(uint32_t));
        auto twt_buf = ctx.alloc_shared(M * 8 * sizeof(float));
        auto eoff_buf = ctx.alloc_shared((E + 1) * sizeof(uint32_t));
        auto work_buf = ctx.alloc_shared(M * 8 * 8);
        auto s2w_buf = ctx.alloc_shared(M * 8 * sizeof(uint32_t));
        auto act_exp_buf = ctx.alloc_shared(E * sizeof(uint32_t));
        auto ind_buf = ctx.alloc_shared(12 * sizeof(uint32_t));
        auto mma_tiles_buf = ctx.alloc_shared((M * 8 / 32 + E) * 16);
        auto act_work_buf = ctx.alloc_shared(M * 8 * I * sizeof(float));
        auto down_work_buf = ctx.alloc_shared(M * 8 * D * sizeof(float));
        auto out_buf = ctx.alloc_shared(M * D * sizeof(float));

        auto gw_buf = ctx.alloc_shared(size_t(E) * I * (D / 2));
        auto gs_buf = ctx.alloc_shared(size_t(E) * I * (D / 16));
        auto gws2_buf = ctx.alloc_shared(E * sizeof(float));
        auto uw_buf = ctx.alloc_shared(size_t(E) * I * (D / 2));
        auto us_buf = ctx.alloc_shared(size_t(E) * I * (D / 16));
        auto uws2_buf = ctx.alloc_shared(E * sizeof(float));
        auto dw_buf = ctx.alloc_shared(size_t(E) * D * (I / 2));
        auto ds_buf = ctx.alloc_shared(size_t(E) * D * (I / 16));
        auto dws2_buf = ctx.alloc_shared(E * sizeof(float));

        std::vector<double> H(M * D), RW(E * D), RB(E);
        for (size_t i = 0; i < H.size(); ++i) { H[i] = u(rng); static_cast<float*>(h_buf.contents())[i] = static_cast<float>(H[i]); }
        for (uint32_t e = 0; e < E; ++e) {
            RB[e] = u(rng) * 0.2;
            static_cast<float*>(rb_buf.contents())[e] = static_cast<float>(RB[e]);
            static_cast<float*>(gws2_buf.contents())[e] = 0.01f;
            static_cast<float*>(uws2_buf.contents())[e] = 0.01f;
            static_cast<float*>(dws2_buf.contents())[e] = 0.01f;
            for (uint32_t d = 0; d < D; ++d) {
                uint16_t b = f64_to_bf16(u(rng) * 0.05);
                static_cast<uint16_t*>(rw_buf.contents())[e * D + d] = b;
                RW[e * D + d] = bf16_to_f64(b);
            }
        }
        // Populate all active experts on the fly? Populate first 128 small weights quickly
        uint8_t* gwp = static_cast<uint8_t*>(gw_buf.contents());
        uint8_t* gsp = static_cast<uint8_t*>(gs_buf.contents());
        uint8_t* uwp = static_cast<uint8_t*>(uw_buf.contents());
        uint8_t* usp = static_cast<uint8_t*>(us_buf.contents());
        uint8_t* dwp = static_cast<uint8_t*>(dw_buf.contents());
        uint8_t* dsp = static_cast<uint8_t*>(ds_buf.contents());

        std::vector<std::vector<uint32_t>> ref_ids(M, std::vector<uint32_t>(8));
        std::vector<std::vector<double>> ref_wts(M, std::vector<double>(8));
        std::vector<double> router_ref(M * E, 0.0);
        std::vector<bool> exp_populated(E, false);

        for (uint32_t m = 0; m < M; ++m) {
            std::vector<double> scores(E);
            std::vector<std::pair<double, int>> ranked(E);
            for (uint32_t e = 0; e < E; ++e) {
                double dt = 0.0;
                for (uint32_t d = 0; d < D; ++d) dt += RW[e * D + d] * H[m * D + d];
                router_ref[m * E + e] = dt;
                scores[e] = sigmoid_f64(dt);
                ranked[e] = {scores[e] + RB[e], -static_cast<int>(e)};
            }
            std::sort(ranked.rbegin(), ranked.rend());
            double ssum = 0.0;
            for (int k = 0; k < 8; ++k) {
                ref_ids[m][k] = static_cast<uint32_t>(-ranked[k].second);
                ssum += scores[ref_ids[m][k]];
            }
            for (int k = 0; k < 8; ++k) ref_wts[m][k] = (scores[ref_ids[m][k]] / (ssum + 1e-20)) * 8.0;
        }

        // Fill active experts
        std::vector<double> Y_ref(M * D, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (int k = 0; k < 8; ++k) {
                uint32_t e = ref_ids[m][k];
                if (!exp_populated[e]) {
                    exp_populated[e] = true;
                    for (size_t i = 0; i < size_t(I) * (D / 2); ++i) {
                        gwp[size_t(e) * I * (D / 2) + i] = uint8_t(u_nib(rng) | (u_nib(rng) << 4));
                        uwp[size_t(e) * I * (D / 2) + i] = uint8_t(u_nib(rng) | (u_nib(rng) << 4));
                    }
                    for (size_t i = 0; i < size_t(I) * (D / 16); ++i) {
                        gsp[size_t(e) * I * (D / 16) + i] = f64_to_e4m3fn(u_sc(rng));
                        usp[size_t(e) * I * (D / 16) + i] = f64_to_e4m3fn(u_sc(rng));
                    }
                    for (size_t i = 0; i < size_t(D) * (I / 2); ++i) {
                        dwp[size_t(e) * D * (I / 2) + i] = uint8_t(u_nib(rng) | (u_nib(rng) << 4));
                    }
                    for (size_t i = 0; i < size_t(D) * (I / 16); ++i) {
                        dsp[size_t(e) * D * (I / 16) + i] = f64_to_e4m3fn(u_sc(rng));
                    }
                }
                std::vector<double> act_ref(I, 0.0);
                for (uint32_t r = 0; r < I; ++r) {
                    double ga = 0.0, ua = 0.0;
                    for (uint32_t g = 0; g < D / 16; ++g) {
                        double scg = e4m3fn_to_f64(gsp[(size_t(e) * I + r) * (D / 16) + g]);
                        double scu = e4m3fn_to_f64(usp[(size_t(e) * I + r) * (D / 16) + g]);
                        for (uint32_t i = 0; i < 16; i += 2) {
                            uint8_t gb = gwp[(size_t(e) * I + r) * (D / 2) + g * 8 + i / 2];
                            uint8_t ub = uwp[(size_t(e) * I + r) * (D / 2) + g * 8 + i / 2];
                            ga += (kE2M1[gb & 0xF] * H[m * D + g * 16 + i] + kE2M1[gb >> 4] * H[m * D + g * 16 + i + 1]) * scg;
                            ua += (kE2M1[ub & 0xF] * H[m * D + g * 16 + i] + kE2M1[ub >> 4] * H[m * D + g * 16 + i + 1]) * scu;
                        }
                    }
                    ga *= 0.01; ua *= 0.01;
                    act_ref[r] = (std::tanh(ga / 4.0) * 4.0) * sigmoid_f64(ga) * (std::tanh(ua / 25.0) * 25.0);
                }
                for (uint32_t r = 0; r < D; ++r) {
                    double da = 0.0;
                    for (uint32_t g = 0; g < I / 16; ++g) {
                        double scd = e4m3fn_to_f64(dsp[(size_t(e) * D + r) * (I / 16) + g]);
                        for (uint32_t i = 0; i < 16; i += 2) {
                            uint8_t db = dwp[(size_t(e) * D + r) * (I / 2) + g * 8 + i / 2];
                            da += (kE2M1[db & 0xF] * act_ref[g * 16 + i] + kE2M1[db >> 4] * act_ref[g * 16 + i + 1]) * scd;
                        }
                    }
                    Y_ref[m * D + r] += da * 0.01 * ref_wts[m][k];
                }
            }
        }

        InkMoeParams mp{};
        mp.hidden_dim = D; mp.inter_dim = I; mp.num_experts = E; mp.top_k = 8; mp.M = M;
        uint64_t zero = 0;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            // Test gemv_bf16_1row_f32 on m=0
            InkGemvParams gp1{}; gp1.K = D; gp1.N = E;
            [enc setComputePipelineState:ctx.pipeline("gemv_bf16_1row_f32")];
            [enc setBuffer:rw_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rlog_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&gp1 length:sizeof(gp1) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // Compute all M router logits via gemm_bf16_f32 -> moe_topk8_from_logits_f32
            InkGemmParams gpm{}; gpm.M = M; gpm.N = E; gpm.K = D;
            [enc setComputePipelineState:ctx.pipeline("gemm_bf16_f32")];
            [enc setBuffer:rw_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rlog_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&gpm length:sizeof(gpm) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((E + 7) / 8, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_topk8_from_logits_f32")];
            [enc setBuffer:rlog_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:rb_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:tid_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:twt_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc setBytes:&zero length:sizeof(zero) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_build_active_union_u32")];
            [enc setBuffer:tid_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:twt_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:work_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:s2w_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:act_exp_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:ind_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_nvfp4_gate_up_active_f32")];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:work_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:act_exp_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:gws2_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:uw_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBuffer:uws2_buf.mtl_buffer() offset:0 atIndex:9];
            [enc setBuffer:act_work_buf.mtl_buffer() offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf.mtl_buffer()
                                  indirectBufferOffset:0
                                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_nvfp4_down_active_f32")];
            [enc setBuffer:act_work_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:work_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:act_exp_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:ds_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:dws2_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:down_work_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf.mtl_buffer()
                                  indirectBufferOffset:12
                                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_reduce_f32")];
            [enc setBuffer:down_work_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s2w_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        // Check gemv_bf16_1row_f32 directly in a separate 1-shot
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            InkGemvParams gp1{}; gp1.K = D; gp1.N = E;
            [enc setComputePipelineState:ctx.pipeline("gemv_bf16_1row_f32")];
            [enc setBuffer:rw_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rlog_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&gp1 length:sizeof(gp1) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        });
        all_ok &= check_tol("gemv_bf16_1row_f32", static_cast<float*>(rlog_buf.contents()), router_ref.data(), E, 1e-4);

        // Check gemm_tiled_bf16_32x64_f32 on [M=4, N=128, K=1024] vs FP64 reference
        std::vector<double> rlog_m4_ref(M * E, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t e = 0; e < E; ++e) {
                double acc = 0.0;
                for (uint32_t d = 0; d < D; ++d) acc += RW[e * D + d] * H[m * D + d];
                rlog_m4_ref[m * E + e] = acc;
            }
        }
        std::memset(rlog_buf.contents(), 0, M * E * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            InkGemmParams gpm{}; gpm.M = M; gpm.N = E; gpm.K = D;
            [enc setComputePipelineState:ctx.pipeline("gemm_tiled_bf16_32x64_f32")];
            [enc setBuffer:rw_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rlog_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&gpm length:sizeof(gpm) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((E + 63) / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemm_tiled_bf16_32x64_f32(M=4)", static_cast<float*>(rlog_buf.contents()), rlog_m4_ref.data(), rlog_m4_ref.size(), 5e-3);

        all_ok &= check_tol("moe_union_nvfp4_active(M=4)", static_cast<float*>(out_buf.contents()), Y_ref.data(), Y_ref.size(), 2e-3);

        std::memset(out_buf.contents(), 0, Y_ref.size() * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("moe_build_mma_tiles_u32")];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:mma_tiles_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ind_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_nvfp4_gate_up_mma_f32")];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:work_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:mma_tiles_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:gws2_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:uw_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBuffer:uws2_buf.mtl_buffer() offset:0 atIndex:9];
            [enc setBuffer:act_work_buf.mtl_buffer() offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf.mtl_buffer()
                                  indirectBufferOffset:6 * sizeof(uint32_t)
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_nvfp4_down_mma_f32")];
            [enc setBuffer:act_work_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:work_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:mma_tiles_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:ds_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:dws2_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:down_work_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf.mtl_buffer()
                                  indirectBufferOffset:9 * sizeof(uint32_t)
                                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_reduce_f32")];
            [enc setBuffer:down_work_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s2w_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        all_ok &= check_tol("moe_union_nvfp4_mma(M=4)", static_cast<float*>(out_buf.contents()), Y_ref.data(), Y_ref.size(), 1e-2);

        std::memset(out_buf.contents(), 0, Y_ref.size() * sizeof(float));
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("moe_build_mma64_tiles_u32")];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:mma_tiles_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ind_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_nvfp4_gate_up_mma64_f32")];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:work_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:mma_tiles_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:gws2_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:uw_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBuffer:uws2_buf.mtl_buffer() offset:0 atIndex:9];
            [enc setBuffer:act_work_buf.mtl_buffer() offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf.mtl_buffer()
                                  indirectBufferOffset:6 * sizeof(uint32_t)
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_nvfp4_down_mma64_f32")];
            [enc setBuffer:act_work_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:work_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:mma_tiles_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:ds_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:dws2_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:down_work_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf.mtl_buffer()
                                  indirectBufferOffset:9 * sizeof(uint32_t)
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_reduce_f32")];
            [enc setBuffer:down_work_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s2w_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        all_ok &= check_tol("moe_union_nvfp4_mma64(M=4)", static_cast<float*>(out_buf.contents()), Y_ref.data(), Y_ref.size(), 1e-2);
    }

    // 3. MoE MXFP8 Decode (uses E_alloc=16 experts for <130 MB RAM footprint)
    {
        const uint32_t D = 2304, I = 1152, E = 16;
        auto h_buf = ctx.alloc_shared(D * sizeof(float));
        auto top_id_buf = ctx.alloc_shared(8 * sizeof(uint32_t));
        auto top_wt_buf = ctx.alloc_shared(8 * sizeof(float));
        auto act_buf = ctx.alloc_shared(8 * I * sizeof(float));
        auto eout_buf = ctx.alloc_shared(8 * D * sizeof(float));
        auto out_buf = ctx.alloc_shared(D * sizeof(float));

        auto gw_buf = ctx.alloc_shared(size_t(E) * I * D);
        auto gs_buf = ctx.alloc_shared(size_t(E) * I * (D / 32));
        auto uw_buf = ctx.alloc_shared(size_t(E) * I * D);
        auto us_buf = ctx.alloc_shared(size_t(E) * I * (D / 32));
        auto dw_buf = ctx.alloc_shared(size_t(E) * D * I);
        auto ds_buf = ctx.alloc_shared(size_t(E) * D * (I / 32));

        float* hp = static_cast<float*>(h_buf.contents());
        std::vector<double> H(D);
        for (uint32_t d = 0; d < D; ++d) { H[d] = u(rng); hp[d] = static_cast<float>(H[d]); }
        uint32_t ids[8] = {1, 3, 5, 7, 9, 11, 13, 15};
        double wts[8];
        for (int k = 0; k < 8; ++k) {
            static_cast<uint32_t*>(top_id_buf.contents())[k] = ids[k];
            wts[k] = 1.0;
            static_cast<float*>(top_wt_buf.contents())[k] = 1.0f;
        }

        uint8_t* gwp = static_cast<uint8_t*>(gw_buf.contents());
        uint8_t* gsp = static_cast<uint8_t*>(gs_buf.contents());
        uint8_t* uwp = static_cast<uint8_t*>(uw_buf.contents());
        uint8_t* usp = static_cast<uint8_t*>(us_buf.contents());
        uint8_t* dwp = static_cast<uint8_t*>(dw_buf.contents());
        uint8_t* dsp = static_cast<uint8_t*>(ds_buf.contents());

        std::vector<double> Y_ref(D, 0.0);
        for (int k = 0; k < 8; ++k) {
            uint32_t e = ids[k];
            std::vector<double> act_ref(I, 0.0);
            for (uint32_t r = 0; r < I; ++r) {
                double ga = 0.0, ua = 0.0;
                for (uint32_t g = 0; g < D / 32; ++g) {
                    uint8_t sbg = 123 + (g % 5), sbu = 124 + (g % 4);
                    gsp[(size_t(e) * I + r) * (D / 32) + g] = sbg;
                    usp[(size_t(e) * I + r) * (D / 32) + g] = sbu;
                    double scg = ue8m0_to_f64(sbg), scu = ue8m0_to_f64(sbu);
                    for (uint32_t i = 0; i < 32; ++i) {
                        uint8_t qg = f64_to_e4m3fn(u(rng) * 2.0);
                        uint8_t qu = f64_to_e4m3fn(u(rng) * 2.0);
                        gwp[(size_t(e) * I + r) * D + g * 32 + i] = qg;
                        uwp[(size_t(e) * I + r) * D + g * 32 + i] = qu;
                        ga += e4m3fn_to_f64(qg) * scg * H[g * 32 + i];
                        ua += e4m3fn_to_f64(qu) * scu * H[g * 32 + i];
                    }
                }
                act_ref[r] = (std::tanh(ga / 4.0) * 4.0) * sigmoid_f64(ga) * (std::tanh(ua / 25.0) * 25.0);
            }
            for (uint32_t r = 0; r < D; ++r) {
                double da = 0.0;
                for (uint32_t g = 0; g < I / 32; ++g) {
                    uint8_t sbd = 123 + (g % 4);
                    dsp[(size_t(e) * D + r) * (I / 32) + g] = sbd;
                    double scd = ue8m0_to_f64(sbd);
                    for (uint32_t i = 0; i < 32; ++i) {
                        uint8_t qd = f64_to_e4m3fn(u(rng) * 2.0);
                        dwp[(size_t(e) * D + r) * I + g * 32 + i] = qd;
                        da += e4m3fn_to_f64(qd) * scd * act_ref[g * 32 + i];
                    }
                }
                Y_ref[r] += da * wts[k];
            }
        }

        InkMoeParams mp{};
        mp.hidden_dim = D; mp.inter_dim = I; mp.num_experts = E; mp.top_k = 8; mp.M = 1;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("moe_mxfp8_decode_gate_up_f32")];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:top_id_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:uw_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((I + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_mxfp8_decode_down_f32")];
            [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:top_id_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:top_wt_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:ds_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:eout_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_reduce_top8_f32")];
            [enc setBuffer:eout_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("moe_mxfp8_decode_full", static_cast<float*>(out_buf.contents()), Y_ref.data(), D, 1e-2);
    }

    return all_ok;
}

// =============================================================================
// Test 5: DSpark Context Mix/Norm + Sequential Markov Head
// =============================================================================

struct InkDsparkMixParamsHost {
    uint64_t mix_w_off;
    uint64_t norm_w_off;
    uint32_t T;
    uint32_t D;
    float    eps;
    uint32_t _pad0;
};

struct InkDsparkMarkovParamsHost {
    uint64_t w1_off;
    uint64_t w2_off;
    uint64_t w2_bias_off;
    uint64_t jbias_off;
    uint32_t unpadded_vocab;
    uint32_t rank;
    uint32_t hidden_dim;
    uint32_t slot_idx;
    uint32_t num_chunks;
    uint32_t write_logits;
    float    softcap;
    uint32_t _pad0;
};

bool test_dspark_kernels(MetalContext& ctx) {
    bool all_ok = true;
    std::mt19937 rng(9876);
    std::uniform_real_distribution<double> u(-1.0, 1.0);

    // 1. dspark_ctx_mix_norm_f32
    {
        const uint32_t T = 2, D = 2304;
        std::vector<MetalBuffer> taps;
        std::vector<std::vector<double>> T_f64(4, std::vector<double>(T * D));
        for (int i = 0; i < 4; ++i) {
            taps.push_back(ctx.alloc_shared(T * D * sizeof(float)));
            float* p = static_cast<float*>(taps.back().contents());
            for (size_t j = 0; j < T * D; ++j) { T_f64[i][j] = u(rng); p[j] = static_cast<float>(T_f64[i][j]); }
        }
        auto gguf_buf = ctx.alloc_shared((4 + D) * sizeof(float));
        float* gp = static_cast<float*>(gguf_buf.contents());
        double mix[4] = {0.1, 0.2, 0.3, 0.4};
        for (int i = 0; i < 4; ++i) gp[i] = static_cast<float>(mix[i]);
        std::vector<double> NW(D);
        for (uint32_t d = 0; d < D; ++d) { NW[d] = 0.8 + u(rng) * 0.2; gp[4 + d] = static_cast<float>(NW[d]); }

        auto out_buf = ctx.alloc_shared(T * D * sizeof(float));
        InkDsparkMixParamsHost mp{};
        mp.mix_w_off = 0;
        mp.norm_w_off = 4 * sizeof(float);
        mp.T = T; mp.D = D; mp.eps = 1e-6f;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("dspark_ctx_mix_norm_f32")];
            for (int i = 0; i < 4; ++i) [enc setBuffer:taps[i].mtl_buffer() offset:0 atIndex:i];
            [enc setBuffer:gguf_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        std::vector<double> Y_ref(T * D);
        for (uint32_t t = 0; t < T; ++t) {
            double sq = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                double v = 0.0;
                for (int i = 0; i < 4; ++i) v += mix[i] * T_f64[i][t * D + d];
                Y_ref[t * D + d] = v;
                sq += v * v;
            }
            double ir = 1.0 / std::sqrt(sq / D + 1e-6);
            for (uint32_t d = 0; d < D; ++d) Y_ref[t * D + d] *= ir * NW[d];
        }
        all_ok &= check_tol("dspark_ctx_mix_norm_f32", static_cast<float*>(out_buf.contents()), Y_ref.data(), Y_ref.size(), 1e-5);
    }

    // 2. dspark_concat_joint + gemv_bf16 + dspark_markov_state_update + markov_vocab_stage1/2
    {
        const uint32_t V = 4096, R = 256, D = 2304;
        const uint32_t joint_dim = 2 * R + 2 * D; // 5120
        const uint32_t n_chunks = 64;

        auto state_buf = ctx.alloc_shared(R * sizeof(float));
        auto latent_buf = ctx.alloc_shared(R * sizeof(float));
        auto draft_tok_buf = ctx.alloc_shared(8 * sizeof(int32_t));
        auto draft_prob_buf = ctx.alloc_shared(7 * sizeof(float));
        auto h_draft_buf = ctx.alloc_shared(8 * D * sizeof(float));
        auto f_rnn_buf = ctx.alloc_shared(D * sizeof(float));
        auto joint_buf = ctx.alloc_shared(joint_dim * sizeof(float));
        auto raw_buf = ctx.alloc_shared(3 * R * sizeof(float));
        auto base_buf = ctx.alloc_shared(7 * V * sizeof(float));
        auto logits_buf = ctx.alloc_shared(V * sizeof(float));
        auto cm_buf = ctx.alloc_shared(n_chunks * sizeof(float));
        auto cl_buf = ctx.alloc_shared(n_chunks * sizeof(float));
        auto ct_buf = ctx.alloc_shared(n_chunks * sizeof(int32_t));

        size_t w1_bytes = size_t(V) * R * 2;
        size_t w2_bytes = size_t(V) * R * 2;
        size_t w2b_bytes = size_t(V) * 4;
        size_t jw_bytes = size_t(3 * R) * joint_dim * 2;
        size_t jb_bytes = size_t(3 * R) * 4;
        auto gguf_buf = ctx.alloc_shared(w1_bytes + w2_bytes + w2b_bytes + jw_bytes + jb_bytes);

        uint64_t w1_off = 0;
        uint64_t w2_off = w1_bytes;
        uint64_t w2b_off = w2_off + w2_bytes;
        uint64_t jw_off = w2b_off + w2b_bytes;
        uint64_t jb_off = jw_off + jw_bytes;

        uint8_t* gp = static_cast<uint8_t*>(gguf_buf.contents());
        std::memset(state_buf.contents(), 0, R * sizeof(float));
        int32_t* dtoks = static_cast<int32_t*>(draft_tok_buf.contents());
        dtoks[0] = 17; // anchor token

        std::vector<double> H_d(D), F_r(D), W1_row(R), JB(3 * R), JW(3 * R * joint_dim), W2(V * R), W2B(V), BASE(V);
        for (uint32_t d = 0; d < D; ++d) {
            H_d[d] = u(rng);
            F_r[d] = u(rng);
            static_cast<float*>(h_draft_buf.contents())[1 * D + d] = static_cast<float>(H_d[d]);
            static_cast<float*>(f_rnn_buf.contents())[d] = static_cast<float>(F_r[d]);
        }
        for (uint32_t r = 0; r < R; ++r) {
            uint16_t b = f64_to_bf16(u(rng) * 0.2);
            std::memcpy(gp + w1_off + (size_t(17) * R + r) * 2, &b, 2);
            W1_row[r] = bf16_to_f64(b);
        }
        for (size_t i = 0; i < 3 * R; ++i) {
            JB[i] = u(rng) * 0.1;
            float jb_f = static_cast<float>(JB[i]);
            std::memcpy(gp + jb_off + i * 4, &jb_f, 4);
        }
        for (size_t i = 0; i < JW.size(); ++i) {
            uint16_t b = f64_to_bf16(u(rng) * 0.05);
            std::memcpy(gp + jw_off + i * 2, &b, 2);
            JW[i] = bf16_to_f64(b);
        }
        for (size_t i = 0; i < W2.size(); ++i) {
            uint16_t b = f64_to_bf16(u(rng) * 0.05);
            std::memcpy(gp + w2_off + i * 2, &b, 2);
            W2[i] = bf16_to_f64(b);
        }
        for (uint32_t v = 0; v < V; ++v) {
            W2B[v] = u(rng) * 0.1;
            float b_f = static_cast<float>(W2B[v]);
            std::memcpy(gp + w2b_off + v * 4, &b_f, 4);
            BASE[v] = u(rng) * 3.0;
            static_cast<float*>(base_buf.contents())[v] = static_cast<float>(BASE[v]);
        }

        InkDsparkMarkovParamsHost mp{};
        mp.w1_off = w1_off; mp.w2_off = w2_off; mp.w2_bias_off = w2b_off; mp.jbias_off = jb_off;
        mp.unpadded_vocab = V; mp.rank = R; mp.hidden_dim = D; mp.slot_idx = 0;
        mp.num_chunks = n_chunks; mp.write_logits = 1; mp.softcap = 30.0f;

        InkGemvParams jp{};
        jp.w_offset = jw_off; jp.K = joint_dim; jp.N = 3 * R;

        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("dspark_concat_joint_f32")];
            [enc setBuffer:state_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:gguf_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:draft_tok_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:h_draft_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:f_rnn_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:joint_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(joint_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("gemv_bf16_f32")];
            [enc setBuffer:gguf_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:joint_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:raw_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&jp length:sizeof(jp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((3 * R + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("dspark_markov_state_update_f32")];
            [enc setBuffer:raw_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:gguf_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:state_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:latent_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("dspark_markov_vocab_stage1_f32")];
            [enc setBuffer:base_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:latent_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:gguf_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:cm_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:cl_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:ct_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:logits_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_chunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("dspark_markov_vocab_stage2_f32")];
            [enc setBuffer:cm_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:cl_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ct_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:draft_tok_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:draft_prob_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        });

        std::vector<double> joint_ref(joint_dim, 0.0);
        for (uint32_t r = 0; r < R; ++r) joint_ref[R + r] = W1_row[r];
        for (uint32_t d = 0; d < D; ++d) { joint_ref[2 * R + d] = H_d[d]; joint_ref[2 * R + D + d] = F_r[d]; }
        std::vector<double> state_ref(R), lat_ref(R);
        for (uint32_t r = 0; r < R; ++r) {
            double g = JB[r], c = JB[R + r], o = JB[2 * R + r];
            for (uint32_t k = 0; k < joint_dim; ++k) {
                g += JW[r * joint_dim + k] * joint_ref[k];
                c += JW[(R + r) * joint_dim + k] * joint_ref[k];
                o += JW[(2 * R + r) * joint_dim + k] * joint_ref[k];
            }
            state_ref[r] = (1.0 - sigmoid_f64(g)) * std::tanh(c);
            lat_ref[r] = std::tanh(o);
        }
        std::vector<double> logits_ref(V);
        double max_l = -1e30;
        int best_v = 0;
        for (uint32_t v = 0; v < V; ++v) {
            double dt = 0.0;
            for (uint32_t r = 0; r < R; ++r) dt += W2[v * R + r] * lat_ref[r];
            double lv = 30.0 * std::tanh((BASE[v] + dt + W2B[v]) / 30.0);
            logits_ref[v] = lv;
            if (lv > max_l) { max_l = lv; best_v = static_cast<int>(v); }
        }
        double denom = 0.0;
        for (uint32_t v = 0; v < V; ++v) denom += std::exp(logits_ref[v] - max_l);
        double prob_ref = 1.0 / denom;

        all_ok &= check_tol("dspark_markov_logits", static_cast<float*>(logits_buf.contents()), logits_ref.data(), V, 2e-4);
        int32_t got_tok = dtoks[1];
        float got_prob = static_cast<float*>(draft_prob_buf.contents())[0];
        bool ok_mp = (got_tok == best_v) && (std::abs(double(got_prob) - prob_ref) <= 1e-5);
        std::printf("  %-36s tok=%d (ref=%d) p=%.6f (ref=%.6f) -> %s\n",
                    "dspark_markov_argmax_prob", got_tok, best_v, got_prob, prob_ref, ok_mp ? "PASS" : "FAIL");
        all_ok &= ok_mp;
    }

    return all_ok;
}

// =============================================================================
// Bandwidth Benchmarks on Apple M4 Max (Target >85% of 546 GB/s = >464 GB/s)
// =============================================================================

template <typename Fn>
double measure_gbps(MetalContext& ctx, double bytes_transferred, int warmup, int iters, Fn&& encode_fn) {
    for (int i = 0; i < warmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < iters; ++i) {
            encode_fn(enc);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (gpu_ms > 0.0) {
            return (bytes_transferred * iters) / (gpu_ms * 1e6);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return (bytes_transferred * iters) / (ms * 1e6);
}

void bench_gemv_bandwidth(MetalContext& ctx, bool quick) {
    std::printf("\n=== M4 Max Raw GEMV Bandwidth Benchmarks (Peak = 546 GB/s, 85%% Target = 464.1 GB/s) ===\n");

    const uint32_t K = 2304;
    auto x_buf = ctx.alloc_shared(K * sizeof(float));

    // Guarded <256 MB M=7 Skinny GEMM comparison (gemm_skinny_mlx8_f32 vs gemm_skinny_mlx8_32r_f32)
    {
        const uint32_t M = 7, N = 65536; // ~161 MB total (<256 MB)
        size_t w_bytes = size_t(N) * K;
        size_t sb_bytes = size_t(N) * (K / 64) * 2;
        auto w_buf = ctx.alloc_private(w_bytes);
        auto s_buf = ctx.alloc_private(sb_bytes);
        auto b_buf = ctx.alloc_private(sb_bytes);
        auto xm_buf = ctx.alloc_shared(M * K * sizeof(float));
        auto ym_buf = ctx.alloc_shared(M * N * sizeof(float));
        InkGemmParams gp{};
        gp.M = M; gp.N = N; gp.K = K;
        double total_bytes = double(w_bytes + 2 * sb_bytes + M * K * 4 + M * N * 4);
        double gbps_old = measure_gbps(ctx, total_bytes, 2, 10, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_skinny_mlx8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:xm_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:ym_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        double gbps_32r = measure_gbps(ctx, total_bytes, 2, 10, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_skinny_mlx8_32r_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:xm_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:ym_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        std::printf("  MLX-8 Skinny M=7 [65536x2304] (%.1f MB): old=%6.2f GB/s | 32r=%6.2f GB/s\n",
                    total_bytes / 1e6, gbps_old, gbps_32r);
    }

    // Guarded <100 MB Q8_0 M=8 GEMM benchmark (for DSpark draft backbone)
    {
        const uint32_t M = 8, N = 32768; // ~80 MB total
        size_t w_bytes = size_t(N) * (K / 32) * 34;
        auto w_buf = ctx.alloc_private(w_bytes);
        auto xm_buf = ctx.alloc_shared(M * K * sizeof(float));
        auto ym_buf = ctx.alloc_shared(M * N * sizeof(float));
        InkGemmParams gp{};
        gp.M = M; gp.N = N; gp.K = K;
        double total_bytes = double(w_bytes + M * K * 4 + M * N * 4);
        double gbps_q8 = measure_gbps(ctx, total_bytes, 2, 10, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_q8_0_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:xm_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ym_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        double gbps_q8_skinny = measure_gbps(ctx, total_bytes, 2, 10, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_q8_0_skinny_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:xm_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ym_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        std::printf("  Q8_0   GEMM  M=8 [32768x2304] (%.1f MB): old=%6.2f GB/s | skinny=%6.2f GB/s (%.1f%% of 546)\n",
                    total_bytes / 1e6, gbps_q8, gbps_q8_skinny, 100.0 * gbps_q8_skinny / 546.0);
    }

    // Guarded <200 MB MoE NVFP4 Active-Union M=6 benchmark (35 active experts of 128)
    {
        const uint32_t M = 6, D = 2304, I = 1152, E = 40, A = 35;
        auto h_buf = ctx.alloc_shared(M * D * sizeof(float));
        auto eoff_buf = ctx.alloc_shared((E + 1) * sizeof(uint32_t));
        auto work_buf = ctx.alloc_shared(M * 8 * 8);
        auto act_exp_buf = ctx.alloc_shared(E * sizeof(uint32_t));
        auto act_work_buf = ctx.alloc_shared(M * 8 * I * sizeof(float));
        auto down_work_buf = ctx.alloc_shared(M * 8 * D * sizeof(float));
        auto gw_buf = ctx.alloc_private(size_t(E) * I * (D / 2));
        auto gs_buf = ctx.alloc_private(size_t(E) * I * (D / 16));
        auto uw_buf = ctx.alloc_private(size_t(E) * I * (D / 2));
        auto us_buf = ctx.alloc_private(size_t(E) * I * (D / 16));
        auto dw_buf = ctx.alloc_private(size_t(E) * D * (I / 2));
        auto ds_buf = ctx.alloc_private(size_t(E) * D * (I / 16));
        auto ws2_buf = ctx.alloc_shared(E * sizeof(float));
        for (uint32_t e = 0; e < E; ++e) static_cast<float*>(ws2_buf.contents())[e] = 0.01f;
        // 35 active experts covering 48 work items (some with 2 tokens, some with 1)
        uint32_t* eoff = static_cast<uint32_t*>(eoff_buf.contents());
        uint32_t* aexp = static_cast<uint32_t*>(act_exp_buf.contents());
        uint32_t* work = static_cast<uint32_t*>(work_buf.contents());
        uint32_t cur = 0;
        for (uint32_t e = 0; e < E; ++e) {
            eoff[e] = cur;
            if (e < A) {
                aexp[e] = e;
                uint32_t cnt = (e < 13) ? 2u : 1u; // 13*2 + 22*1 = 48
                for (uint32_t c = 0; c < cnt; ++c) {
                    work[(cur + c) * 2 + 0] = (cur + c) % M;
                    work[(cur + c) * 2 + 1] = 0x3f800000u; // 1.0f
                }
                cur += cnt;
            }
        }
        eoff[E] = cur;
        InkMoeParams mp{};
        mp.hidden_dim = D; mp.inter_dim = I; mp.num_experts = E; mp.top_k = 8; mp.M = M;
        double active_bytes = double(A) * 3.0 * (double(I) * (D / 2) + double(I) * (D / 16));
        double gbps_moe = measure_gbps(ctx, active_bytes, 2, 10, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("moe_union_nvfp4_gate_up_active_f32")];
            [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:work_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:act_exp_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:uw_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:9];
            [enc setBuffer:act_work_buf.mtl_buffer() offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((I + 7) / 8, A, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("moe_union_nvfp4_down_active_f32")];
            [enc setBuffer:act_work_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:eoff_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:work_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:act_exp_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:ds_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:down_work_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, A, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        std::printf("  MoE Union NVFP4 M=6 A=35 (%.1f MB): %6.2f GB/s (%.1f%% of 546 GB/s)\n",
                    active_bytes / 1e6, gbps_moe, 100.0 * gbps_moe / 546.0);
    }

    // 0d. Standalone attn_prefill_gqa_mma_f32 TFLOPS microbenchmark (M=512 & M=2048, FP8 global, <35 MB)
    for (uint32_t M_bench : {512u, 2048u}) {
        const uint32_t seq_before = 8192, n_q = 24, n_kv = 8, hd = 128, page_tok = 1024;
        const uint32_t total_kv = seq_before + M_bench;
        const uint32_t n_pages = (total_kv + page_tok - 1) / page_tok;
        auto q_buf = ctx.alloc_shared(M_bench * n_q * hd * sizeof(float));
        auto r_buf = ctx.alloc_shared(M_bench * n_q * 16 * sizeof(float));
        auto rel_buf = ctx.alloc_private(16 * 1024 * 2);
        auto sink_buf = ctx.alloc_shared(M_bench * n_q * sizeof(float));
        auto gate_buf = ctx.alloc_shared(M_bench * n_q * hd * sizeof(float));
        auto out_buf = ctx.alloc_shared(M_bench * n_q * hd * sizeof(float));
        auto pt_buf = ctx.alloc_shared(n_pages * sizeof(KvPageEntryHost));
        std::vector<MetalBuffer> k_pages, v_pages;
        auto* pt = static_cast<KvPageEntryHost*>(pt_buf.contents());
        for (uint32_t p = 0; p < n_pages; ++p) {
            k_pages.push_back(ctx.alloc_private(page_tok * n_kv * hd));
            v_pages.push_back(ctx.alloc_private(page_tok * n_kv * hd));
            pt[p].k_addr = [k_pages.back().mtl_buffer() gpuAddress];
            pt[p].v_addr = [v_pages.back().mtl_buffer() gpuAddress];
        }
        InkAttnParams ap{};
        ap.M = M_bench; ap.seq_len_before = seq_before; ap.window_size = 0;
        ap.kv_page_tokens = page_tok; ap.kv_is_fp8 = 1;
        uint64_t zero = 0;
        double avg_keys = double(seq_before) + 0.5 * double(M_bench);
        double flops = double(M_bench) * avg_keys * double(n_q) * double(hd) * 4.0;
        double gflops = measure_gbps(ctx, flops, 2, 5, [&](id<MTLComputeCommandEncoder> enc) {
            for (const auto& kb : k_pages) [enc useResource:kb.mtl_buffer() usage:MTLResourceUsageRead];
            for (const auto& vb : v_pages) [enc useResource:vb.mtl_buffer() usage:MTLResourceUsageRead];
            [enc setComputePipelineState:ctx.pipeline("attn_prefill_gqa_mma_f32")];
            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:rel_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:gate_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:nil offset:0 atIndex:5];
            [enc setBuffer:nil offset:0 atIndex:6];
            [enc setBuffer:pt_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
            [enc setBytes:&zero length:sizeof(zero) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((M_bench + 31) / 32, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        });
        double tflops = gflops / 1000.0;
        double ms = flops / (gflops * 1e6);
        std::printf("  Attn Prefill MMA (M=%4u, KV=%5u, FP8): %5.2f TFLOPS | %.2f ms/visit (8x=%.2f ms)\n",
                    M_bench, total_kv, tflops, ms, 8.0 * ms);
    }

    if (quick) {
        std::printf("  [--quick mode: skipping >256 MB GEMV benchmarks under DISK-GUARD]\n");
        return;
    }

    // 1. NVFP4 Large GEMV (N = 262144, K = 2304 -> ~316 MB weights + scales)
    {
        const uint32_t N = 262144;
        size_t w_bytes = size_t(N) * (K / 2);
        size_t s_bytes = size_t(N) * (K / 16);
        auto w_buf = ctx.alloc_private(w_bytes);
        auto s_buf = ctx.alloc_private(s_bytes);
        auto ws2_buf = ctx.alloc_shared(sizeof(float));
        auto y_buf = ctx.alloc_shared(N * sizeof(float));
        *static_cast<float*>(ws2_buf.contents()) = 1e-4f;

        InkGemvParams p{};
        p.K = K; p.N = N; p.b_offset = 0;
        double total_bytes = double(w_bytes + s_bytes + K * 4 + N * 4);
        double gbps = measure_gbps(ctx, total_bytes, 3, 20, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_nvfp4_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        std::printf("  NVFP4  [262144 x 2304] (%.1f MB): %6.2f GB/s (%.1f%% of 546 GB/s)\n",
                    total_bytes / 1e6, gbps, 100.0 * gbps / 546.0);
    }

    // 2. MXFP8 Large GEMV (N = 131072, K = 2304 -> ~311 MB)
    {
        const uint32_t N = 131072;
        size_t w_bytes = size_t(N) * K;
        size_t s_bytes = size_t(N) * (K / 32);
        auto w_buf = ctx.alloc_private(w_bytes);
        auto s_buf = ctx.alloc_private(s_bytes);
        auto y_buf = ctx.alloc_shared(N * sizeof(float));

        InkGemvParams p{};
        p.K = K; p.N = N;
        double total_bytes = double(w_bytes + s_bytes + K * 4 + N * 4);
        double gbps = measure_gbps(ctx, total_bytes, 3, 20, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_mxfp8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        std::printf("  MXFP8  [131072 x 2304] (%.1f MB): %6.2f GB/s (%.1f%% of 546 GB/s)\n",
                    total_bytes / 1e6, gbps, 100.0 * gbps / 546.0);
    }

    // 3. MLX-8bit LM-Head GEMV (N = 200058, K = 2304 -> ~476 MB)
    {
        const uint32_t N = 200058;
        size_t w_bytes = size_t(N) * K;
        size_t sb_bytes = size_t(N) * (K / 64) * 2;
        auto w_buf = ctx.alloc_private(w_bytes);
        auto s_buf = ctx.alloc_private(sb_bytes);
        auto b_buf = ctx.alloc_private(sb_bytes);
        auto y_buf = ctx.alloc_shared(N * sizeof(float));

        InkGemvParams p{};
        p.K = K; p.N = N;
        double total_bytes = double(w_bytes + 2 * sb_bytes + K * 4 + N * 4);
        double gbps = measure_gbps(ctx, total_bytes, 3, 15, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_mlx8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        std::printf("  MLX-8  [200058 x 2304] (%.1f MB): %6.2f GB/s (%.1f%% of 546 GB/s)\n",
                    total_bytes / 1e6, gbps, 100.0 * gbps / 546.0);
    }

    // 4. MLX-8bit Attention Slab GEMV (N = 3072, K = 2304 x 32 dispatches -> 233 MB)
    {
        const uint32_t N = 3072, slabs = 32;
        size_t w_bytes = size_t(N) * K;
        size_t sb_bytes = size_t(N) * (K / 64) * 2;
        auto w_buf = ctx.alloc_private(slabs * w_bytes);
        auto s_buf = ctx.alloc_private(slabs * sb_bytes);
        auto b_buf = ctx.alloc_private(slabs * sb_bytes);
        auto y_buf = ctx.alloc_shared(N * sizeof(float));

        double total_bytes = double(slabs) * double(w_bytes + 2 * sb_bytes + K * 4 + N * 4);
        double gbps = measure_gbps(ctx, total_bytes, 3, 15, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_mlx8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            for (uint32_t s = 0; s < slabs; ++s) {
                InkGemvParams p{};
                p.w_offset = uint64_t(s) * w_bytes;
                p.s_offset = uint64_t(s) * sb_bytes;
                p.b_offset = uint64_t(s) * sb_bytes;
                p.K = K; p.N = N;
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        std::printf("  MLX-8  [  3072 x 2304] x32 (%.1f MB): %6.2f GB/s (%.1f%% of 546 GB/s)\n",
                    total_bytes / 1e6, gbps, 100.0 * gbps / 546.0);

        double gbps8 = measure_gbps(ctx, total_bytes, 3, 15, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_mlx8_8rows_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:4];
            for (uint32_t s = 0; s < slabs; ++s) {
                InkGemvParams p{};
                p.w_offset = uint64_t(s) * w_bytes;
                p.s_offset = uint64_t(s) * sb_bytes;
                p.b_offset = uint64_t(s) * sb_bytes;
                p.K = K; p.N = N;
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        std::printf("  MLX-8  [  3072 x 2304] x32 8r/TG:      %6.2f GB/s (%.1f%% of 546 GB/s)\n",
                    gbps8, 100.0 * gbps8 / 546.0);
    }

    // 5. Q8_0 GEMV (N = 65536, K = 2304 -> ~160 MB)
    {
        const uint32_t N = 65536;
        size_t w_bytes = size_t(N) * (K / 32) * 34;
        auto w_buf = ctx.alloc_private(w_bytes);
        auto y_buf = ctx.alloc_shared(N * sizeof(float));

        InkGemvParams p{};
        p.K = K; p.N = N;
        double total_bytes = double(w_bytes + K * 4 + N * 4);
        double gbps = measure_gbps(ctx, total_bytes, 3, 20, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemv_q8_0_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        std::printf("  Q8_0   [ 65536 x 2304] (%.1f MB): %6.2f GB/s (%.1f%% of 546 GB/s)\n",
                    total_bytes / 1e6, gbps, 100.0 * gbps / 546.0);
    }

    // 6. MoE NVFP4 Decode (40 layers x 8 experts) realistic latency & effective BW
    {
        const uint32_t D = 2304, I = 1152, E = 128;
        auto h_buf = ctx.alloc_shared(D * sizeof(float));
        auto top_id_buf = ctx.alloc_shared(8 * sizeof(uint32_t));
        auto top_wt_buf = ctx.alloc_shared(8 * sizeof(float));
        auto act_buf = ctx.alloc_shared(8 * I * sizeof(float));
        auto eout_buf = ctx.alloc_shared(8 * D * sizeof(float));
        auto gw_buf = ctx.alloc_private(size_t(E) * I * (D / 2));
        auto gs_buf = ctx.alloc_private(size_t(E) * I * (D / 16));
        auto uw_buf = ctx.alloc_private(size_t(E) * I * (D / 2));
        auto us_buf = ctx.alloc_private(size_t(E) * I * (D / 16));
        auto dw_buf = ctx.alloc_private(size_t(E) * D * (I / 2));
        auto ds_buf = ctx.alloc_private(size_t(E) * D * (I / 16));
        auto ws2_buf = ctx.alloc_shared(E * sizeof(float));
        for (uint32_t k = 0; k < 8; ++k) static_cast<uint32_t*>(top_id_buf.contents())[k] = k * 15;
        InkMoeParams mp{};
        mp.hidden_dim = D; mp.inter_dim = I; mp.num_experts = E; mp.top_k = 8; mp.M = 1;
        // 8 active experts * (gate + up + down) = 8 * 3 * (1152*2304/2 + 1152*2304/16) = 35.83 MB per layer
        double layer_bytes = 8.0 * 3.0 * (double(I) * (D / 2) + double(I) * (D / 16));
        double total_bytes = 40.0 * layer_bytes;

        double gbps = measure_gbps(ctx, total_bytes, 2, 5, [&](id<MTLComputeCommandEncoder> enc) {
            for (int l = 0; l < 40; ++l) {
                [enc setComputePipelineState:ctx.pipeline("moe_nvfp4_decode_gate_up_8l_f32")];
                [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:top_id_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:uw_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:7];
                [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((I + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:ctx.pipeline("moe_nvfp4_decode_down_4l_f32")];
                [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:top_id_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:top_wt_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:ds_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:eout_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        double ms_40 = (total_bytes / (gbps * 1e6));
        std::printf("  MoE NVFP4 8l/4l x40 (%.1f MB): %6.2f GB/s | %.2f ms/step\n",
                    total_bytes / 1e6, gbps, ms_40);

        // Also test non-SLC-cached MoE NVFP4 across all 128 experts (16 batches of 8 distinct experts = 573 MB!)
        auto top_ids_16 = ctx.alloc_shared(16 * 8 * sizeof(uint32_t));
        for (uint32_t b = 0; b < 16; ++b) {
            for (uint32_t k = 0; k < 8; ++k) {
                static_cast<uint32_t*>(top_ids_16.contents())[b * 8 + k] = b * 8 + k;
            }
        }
        double cold_bytes = 16.0 * layer_bytes;
        double gbps_cold = measure_gbps(ctx, cold_bytes, 2, 5, [&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t b = 0; b < 16; ++b) {
                [enc setComputePipelineState:ctx.pipeline("moe_nvfp4_decode_gate_up_8l_f32")];
                [enc setBuffer:h_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:top_ids_16.mtl_buffer() offset:b * 8 * sizeof(uint32_t) atIndex:1];
                [enc setBuffer:gw_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:uw_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:7];
                [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((I + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:ctx.pipeline("moe_nvfp4_decode_down_4l_f32")];
                [enc setBuffer:act_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:top_ids_16.mtl_buffer() offset:b * 8 * sizeof(uint32_t) atIndex:1];
                [enc setBuffer:top_wt_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:dw_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:ds_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:ws2_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:eout_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        std::printf("  MoE NVFP4 8l/4l DRAM (%.1f MB): %6.2f GB/s | est 40-layer=%.2f ms\n",
                    cold_bytes / 1e6, gbps_cold, total_bytes / (gbps_cold * 1e6));
    }

    // 7. MLX-8 Skinny GEMM (M=7, N=200058, K=2304 -> DSpark LM-head)
    {
        const uint32_t M = 7, N = 200058;
        size_t w_bytes = size_t(N) * K;
        size_t sb_bytes = size_t(N) * (K / 64) * 2;
        auto w_buf = ctx.alloc_private(w_bytes);
        auto s_buf = ctx.alloc_private(sb_bytes);
        auto b_buf = ctx.alloc_private(sb_bytes);
        auto xm_buf = ctx.alloc_shared(M * K * sizeof(float));
        auto ym_buf = ctx.alloc_shared(M * N * sizeof(float));
        InkGemmParams gp{};
        gp.M = M; gp.N = N; gp.K = K;
        double total_bytes = double(w_bytes + 2 * sb_bytes + M * K * 4 + M * N * 4);
        double gbps = measure_gbps(ctx, total_bytes, 2, 10, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_skinny_mlx8_f32")];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:xm_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:ym_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        double ms = total_bytes / (gbps * 1e6);
        std::printf("  MLX-8 Skinny M=7 LM-head (%.1f MB): %6.2f GB/s | %.2f ms\n",
                    total_bytes / 1e6, gbps, ms);
    }

    // 8. DSpark markov_w2 BF16 Vocab Stage1 (N=200058, R=256) x7
    {
        const uint32_t V = 200058, R = 256, n_chunks = 256;
        auto gguf_buf = ctx.alloc_private(size_t(V) * R * 2 + size_t(V) * 4);
        auto base_buf = ctx.alloc_shared(7 * V * sizeof(float));
        auto lat_buf = ctx.alloc_shared(R * sizeof(float));
        auto cm_buf = ctx.alloc_shared(n_chunks * sizeof(float));
        auto cl_buf = ctx.alloc_shared(n_chunks * sizeof(float));
        auto ct_buf = ctx.alloc_shared(n_chunks * sizeof(int32_t));
        auto log_buf = ctx.alloc_shared(V * sizeof(float));
        InkDsparkMarkovParamsHost mp{};
        mp.w2_off = 0; mp.w2_bias_off = size_t(V) * R * 2;
        mp.unpadded_vocab = V; mp.rank = R; mp.num_chunks = n_chunks; mp.softcap = 30.0f;
        double one_bytes = double(size_t(V) * R * 2 + size_t(V) * 8);
        double total_bytes = 7.0 * one_bytes;
        double gbps = measure_gbps(ctx, total_bytes, 2, 10, [&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t s = 0; s < 7; ++s) {
                mp.slot_idx = s;
                [enc setComputePipelineState:ctx.pipeline("dspark_markov_vocab_stage1_f32")];
                [enc setBuffer:base_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:lat_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:gguf_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:cm_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:cl_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:ct_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:log_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n_chunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        double ms = total_bytes / (gbps * 1e6);
        std::printf("  DSpark markov_w2 x7 (%.1f MB): %6.2f GB/s | %.2f ms\n",
                    total_bytes / 1e6, gbps, ms);
    }
}

} // namespace

// =============================================================================
// Batch-invariant decode kernels (shaders/decode.metal): every row of an M-row launch must be
// BIT-IDENTICAL to the same row computed alone (M = 1). This is what makes DSpark verification
// reproduce plain greedy decode exactly on any prompt.
// =============================================================================

bool bits_equal(const char* name, const float* a, const float* b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++bad;
    }
    std::printf("  %-36s %zu/%zu bit-exact -> %s\n", name, n - bad, n, bad == 0 ? "PASS" : "FAIL");
    return bad == 0;
}

bool test_decode_invariance(MetalContext& ctx) {
    bool all_ok = true;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u_x(-1.5, 1.5);
    std::uniform_real_distribution<double> u_s(0.01, 0.05);
    std::uniform_real_distribution<double> u_b(-0.5, 0.5);
    std::uniform_int_distribution<int> u_q(0, 255);
    std::printf("\n=== Batch-Invariant Decode Kernels (M-row batch vs M=1, bitwise) ===\n");

    // ---------- MLX-8 projections (scalar R = 1/2/4 and MMA) ----------
    const uint32_t N = 200, K = 2304, G = K / 64;
    const uint64_t uoff = 5; // unaligned like the real shards
    auto w_buf = ctx.alloc_shared(uoff + size_t(N) * K);
    auto s_buf = ctx.alloc_shared(uoff + size_t(N) * G * 2);
    auto b_buf = ctx.alloc_shared(uoff + size_t(N) * G * 2);
    std::vector<double> W(size_t(N) * K);
    {
        uint8_t* wp = static_cast<uint8_t*>(w_buf.contents()) + uoff;
        uint8_t* sp = static_cast<uint8_t*>(s_buf.contents()) + uoff;
        uint8_t* bp = static_cast<uint8_t*>(b_buf.contents()) + uoff;
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t g = 0; g < G; ++g) {
                uint16_t sb = f64_to_bf16(u_s(rng)), bb = f64_to_bf16(u_b(rng));
                std::memcpy(sp + (size_t(r) * G + g) * 2, &sb, 2);
                std::memcpy(bp + (size_t(r) * G + g) * 2, &bb, 2);
                for (uint32_t i = 0; i < 64; ++i) {
                    uint8_t q = static_cast<uint8_t>(u_q(rng));
                    wp[size_t(r) * K + g * 64 + i] = q;
                    W[size_t(r) * K + g * 64 + i] = q * bf16_to_f64(sb) + bf16_to_f64(bb);
                }
            }
        }
    }
    auto x_buf = ctx.alloc_shared(8ULL * K * sizeof(float));
    std::vector<double> X(8ULL * K);
    for (size_t i = 0; i < X.size(); ++i) {
        X[i] = u_x(rng);
        static_cast<float*>(x_buf.contents())[i] = static_cast<float>(X[i]);
    }
    std::vector<double> Yref(8ULL * N);
    for (uint32_t t = 0; t < 8; ++t)
        for (uint32_t r = 0; r < N; ++r) {
            double a = 0.0;
            for (uint32_t k = 0; k < K; ++k) a += W[size_t(r) * K + k] * X[size_t(t) * K + k];
            Yref[size_t(t) * N + r] = a;
        }

    auto run_proj = [&](const std::string& kernel, uint32_t rows_per_tg, uint32_t M, uint32_t x_row,
                        MetalBuffer& y) {
        InkDecProjParams pp{};
        pp.M = M;
        pp.K = K;
        pp.count = 1;
        pp.items[0].w_addr = w_buf.gpu_address() + uoff;
        pp.items[0].s_addr = s_buf.gpu_address() + uoff;
        pp.items[0].b_addr = b_buf.gpu_address() + uoff;
        pp.items[0].x_addr = x_buf.gpu_address() + uint64_t(x_row) * K * sizeof(float);
        pp.items[0].y_addr = y.gpu_address();
        pp.items[0].N = N;
        pp.items[0].tg_start = 0;
        pp.items[0].tg_end = (N + rows_per_tg - 1) / rows_per_tg;
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline(kernel)];
            [enc useResource:w_buf.mtl_buffer() usage:MTLResourceUsageRead];
            [enc useResource:s_buf.mtl_buffer() usage:MTLResourceUsageRead];
            [enc useResource:b_buf.mtl_buffer() usage:MTLResourceUsageRead];
            [enc useResource:x_buf.mtl_buffer() usage:MTLResourceUsageRead];
            [enc useResource:y.mtl_buffer() usage:MTLResourceUsageWrite];
            [enc setBytes:&pp length:sizeof(pp) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(pp.items[0].tg_end, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
    };
    struct Fam { std::string name; uint32_t rows; bool mma; };
    std::vector<Fam> fams = {{"dec_mlx8_proj_r1", 8, false}, {"dec_mlx8_proj_r2", 16, false},
                             {"dec_mlx8_proj_r4", 32, false}, {"dec_mma_proj", 8, true}};
    std::vector<std::vector<float>> fam_out;
    for (const Fam& f : fams) {
        auto y8 = ctx.alloc_shared(8ULL * N * sizeof(float));
        run_proj(f.mma ? "dec_mma_proj_f32" : f.name + "_m8_f32", f.rows, 8, 0, y8);
        const float* y8p = static_cast<const float*>(y8.contents());
        all_ok &= check_tol((f.name + "(M=8) vs fp64").c_str(), y8p, Yref.data(), 8ULL * N, 2e-3);
        std::vector<float> single(8ULL * N);
        for (uint32_t t = 0; t < 8; ++t) {
            auto y1 = ctx.alloc_shared(N * sizeof(float));
            run_proj(f.mma ? "dec_mma_proj_f32" : f.name + "_m1_f32", f.rows, 1, t, y1);
            std::memcpy(&single[size_t(t) * N], y1.contents(), N * sizeof(float));
        }
        all_ok &= bits_equal((f.name + " M=8 rows == M=1").c_str(), y8p, single.data(), 8ULL * N);
        if (!f.mma) {
            auto y3 = ctx.alloc_shared(3ULL * N * sizeof(float));
            run_proj(f.name + "_m3_f32", f.rows, 3, 2, y3);
            all_ok &= bits_equal((f.name + " M=3 rows == M=1").c_str(), static_cast<const float*>(y3.contents()),
                                 &single[2ULL * N], 3ULL * N);
        }
        fam_out.emplace_back(y8p, y8p + 8ULL * N);
    }
    // rows-per-lane (R) never changes a row's arithmetic
    all_ok &= bits_equal("dec_mlx8_proj R=1 == R=2 == R=4", fam_out[0].data(), fam_out[1].data(), 8ULL * N) &&
              bits_equal("dec_mlx8_proj R=2 == R=4", fam_out[1].data(), fam_out[2].data(), 8ULL * N);

    // ---------- v family (dec_mlx8v_proj_r{R}_m{M}_f{F}): A4 loads / TG-staged scales+x, misaligned bases ----------
    // Every variant must be bitwise equal to the legacy kernel, and each M-row launch to M separate M=1 launches.
    {
        const uint32_t K2 = K;
        for (uint32_t mis : {5u, 4u, 10u, 13u, 0u}) {
            auto wv = ctx.alloc_shared(mis + size_t(N) * K2 + 64), sv = ctx.alloc_shared(mis + size_t(N) * G * 2 + 64),
                 bv = ctx.alloc_shared(mis + size_t(N) * G * 2 + 64);
            std::memcpy(static_cast<uint8_t*>(wv.contents()) + mis, static_cast<uint8_t*>(w_buf.contents()) + uoff, size_t(N) * K2);
            std::memcpy(static_cast<uint8_t*>(sv.contents()) + mis, static_cast<uint8_t*>(s_buf.contents()) + uoff, size_t(N) * G * 2);
            std::memcpy(static_cast<uint8_t*>(bv.contents()) + mis, static_cast<uint8_t*>(b_buf.contents()) + uoff, size_t(N) * G * 2);
            auto run_v = [&](const std::string& kernel, uint32_t rows_per_tg, uint32_t M, uint32_t x_row, MetalBuffer& y) {
                InkDecProjParams pp{};
                pp.M = M; pp.K = K2; pp.count = 2;
                // two items (split rows 0..95 / 96..199) exercise the multi-item TG ranges
                const uint32_t n0 = 96;
                uint32_t tg = 0;
                for (uint32_t i = 0; i < 2; ++i) {
                    const uint32_t r0 = i == 0 ? 0u : n0, n = i == 0 ? n0 : N - n0;
                    InkMlx8ProjItem& it = pp.items[i];
                    it.w_addr = wv.gpu_address() + mis + uint64_t(r0) * K2;
                    it.s_addr = sv.gpu_address() + mis + uint64_t(r0) * G * 2;
                    it.b_addr = bv.gpu_address() + mis + uint64_t(r0) * G * 2;
                    it.x_addr = x_buf.gpu_address() + uint64_t(x_row) * K2 * sizeof(float);
                    it.y_addr = y.gpu_address() + uint64_t(r0) * M * sizeof(float);
                    it.N = n; it.tg_start = tg; tg += (n + rows_per_tg - 1) / rows_per_tg; it.tg_end = tg;
                }
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:ctx.pipeline(kernel)];
                    [enc useResource:wv.mtl_buffer() usage:MTLResourceUsageRead];
                    [enc useResource:sv.mtl_buffer() usage:MTLResourceUsageRead];
                    [enc useResource:bv.mtl_buffer() usage:MTLResourceUsageRead];
                    [enc useResource:x_buf.mtl_buffer() usage:MTLResourceUsageRead];
                    [enc useResource:y.mtl_buffer() usage:MTLResourceUsageWrite];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
            };
            // y layout of run_v: item i occupies [r0*M, (r0+n)*M) with row stride n -> unpack to [t][row]
            auto unpack = [&](const float* y, uint32_t M) {
                std::vector<float> o(size_t(M) * N);
                const uint32_t n0 = 96;
                for (uint32_t t = 0; t < M; ++t)
                    for (uint32_t r = 0; r < N; ++r) {
                        const uint32_t i0 = r < n0 ? 0u : n0, n = r < n0 ? n0 : N - n0;
                        o[size_t(t) * N + r] = y[size_t(i0) * M + size_t(t) * n + (r - i0)];
                    }
                return o;
            };
            bool mis_ok = true;
            for (uint32_t R : {1u, 2u}) {
                for (uint32_t F : {1u, 3u, 15u}) {
                    const std::string base = "dec_mlx8v_proj_r" + std::to_string(R) + "_m";
                    const std::string suf = "_f" + std::to_string(F) + "_f32";
                    auto y8 = ctx.alloc_shared(8ULL * N * sizeof(float));
                    run_v(base + "8" + suf, 8 * R, 8, 0, y8);
                    auto o8 = unpack(static_cast<const float*>(y8.contents()), 8);
                    char nm[96];
                    std::snprintf(nm, sizeof nm, "v r%u f%u mis%u M=8 == legacy", R, F, mis);
                    mis_ok &= bits_equal(nm, o8.data(), fam_out[1].data(), 8ULL * N);
                    if (mis == 5u || mis == 10u) {
                        for (uint32_t Mb : {1u, 2u, 3u, 4u, 5u, 6u, 7u}) {
                            // rows x_row = 1 .. Mb (M-row launch) vs legacy single rows (fam_out rows are M=8 == M=1)
                            auto ym = ctx.alloc_shared(size_t(Mb) * N * sizeof(float));
                            run_v(base + std::to_string(Mb) + suf, 8 * R, Mb, 1, ym);
                            auto om = unpack(static_cast<const float*>(ym.contents()), Mb);
                            std::snprintf(nm, sizeof nm, "v r%u f%u mis%u M=%u rows == M=1", R, F, mis, Mb);
                            mis_ok &= bits_equal(nm, om.data(), fam_out[1].data() + size_t(N), size_t(Mb) * N);
                        }
                        auto y1 = ctx.alloc_shared(N * sizeof(float));
                        run_v(base + "1" + suf, 8 * R, 1, 7, y1);
                        auto o1 = unpack(static_cast<const float*>(y1.contents()), 1);
                        std::snprintf(nm, sizeof nm, "v r%u f%u mis%u M=1 (row 7)", R, F, mis);
                        mis_ok &= bits_equal(nm, o1.data(), fam_out[1].data() + 7ULL * N, N);
                    }
                }
            }
            all_ok &= mis_ok;
        }
    }

    // ---------- o_proj + attn_sconv + ring + residual + block copy: batch vs sequential ----------
    {
        const uint32_t D = N, cap = 16, M = 5, pos0 = 7;
        auto sw = ctx.alloc_shared(size_t(D) * 8);
        for (uint32_t c = 0; c < D * 4; ++c) {
            uint16_t b = f64_to_bf16(0.5 * u_x(rng));
            std::memcpy(static_cast<uint8_t*>(sw.contents()) + c * 2, &b, 2);
        }
        std::vector<float> ring0(size_t(cap) * D), res(size_t(M) * D);
        for (auto& v : ring0) v = static_cast<float>(u_x(rng));
        for (auto& v : res) v = static_cast<float>(u_x(rng));
        auto res_buf = ctx.alloc_shared(res.size() * 4);
        std::memcpy(res_buf.contents(), res.data(), res.size() * 4);
        std::vector<float> o_ref;
        for (const char* kern : {"dec_mlx8_o_sconv_r1", "dec_mma_o_sconv", "dec_mlx8_o_sconv_r2",
                                 "dec_mlx8v_o_sconv_r1|1", "dec_mlx8v_o_sconv_r1|3", "dec_mlx8v_o_sconv_r1|15",
                                 "dec_mlx8v_o_sconv_r2|1", "dec_mlx8v_o_sconv_r2|3", "dec_mlx8v_o_sconv_r2|15"}) {
            std::string kfull(kern), vsuf;
            if (kfull.find('|') != std::string::npos) {
                vsuf = "_f" + kfull.substr(kfull.find('|') + 1);
                kfull = kfull.substr(0, kfull.find('|'));
            }
            const uint32_t o_rows = 8u * (kfull.back() == '2' ? 2u : 1u);
            const bool mma = kfull == "dec_mma_o_sconv";
            auto run_o = [&](uint32_t m_rows, uint32_t x_row, uint32_t ring_pos, MetalBuffer& ring, MetalBuffer& out,
                             MetalBuffer& blk) {
                InkGemvParams gp{uoff, uoff, uoff, K, D, 0, 1.0f};
                InkSconvParams sp{0, m_rows, D, 4, ring_pos, cap, 3u};
                uint32_t copy_blk = 1;
                std::string name = mma ? kfull + "_f32" : kfull + "_m" + std::to_string(m_rows) + vsuf + "_f32";
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:ctx.pipeline(name)];
                    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:s_buf.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:b_buf.mtl_buffer() offset:0 atIndex:2];
                    [enc setBuffer:x_buf.mtl_buffer() offset:size_t(x_row) * K * 4 atIndex:3];
                    [enc setBuffer:sw.mtl_buffer() offset:0 atIndex:4];
                    [enc setBuffer:ring.mtl_buffer() offset:0 atIndex:5];
                    [enc setBuffer:out.mtl_buffer() offset:0 atIndex:6];
                    [enc setBuffer:res_buf.mtl_buffer() offset:size_t(x_row) * D * 4 atIndex:7];
                    [enc setBuffer:blk.mtl_buffer() offset:0 atIndex:8];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:10];
                    [enc setBytes:&copy_blk length:sizeof(copy_blk) atIndex:11];
                    uint32_t rows = mma ? 8u : o_rows;
                    [enc dispatchThreadgroups:MTLSizeMake((D + rows - 1) / rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
            };
            auto ringA = ctx.alloc_shared(ring0.size() * 4), ringB = ctx.alloc_shared(ring0.size() * 4);
            std::memcpy(ringA.contents(), ring0.data(), ring0.size() * 4);
            std::memcpy(ringB.contents(), ring0.data(), ring0.size() * 4);
            auto outA = ctx.alloc_shared(size_t(M) * D * 4), blkA = ctx.alloc_shared(size_t(M) * D * 4);
            run_o(M, 0, pos0, ringA, outA, blkA);
            std::vector<float> outB(size_t(M) * D);
            for (uint32_t t = 0; t < M; ++t) {
                auto o1 = ctx.alloc_shared(D * 4), b1 = ctx.alloc_shared(D * 4);
                run_o(1, t, pos0 + t, ringB, o1, b1);
                std::memcpy(&outB[size_t(t) * D], o1.contents(), D * 4);
            }
            all_ok &= bits_equal((std::string(kern) + " out (M=5 vs 5x M=1)").c_str(),
                                 static_cast<const float*>(outA.contents()), outB.data(), outB.size());
            if (!mma) {
                if (o_ref.empty()) o_ref = outB;
                else all_ok &= bits_equal((std::string(kern) + " out == legacy r1").c_str(), outB.data(), o_ref.data(), outB.size());
            }
            all_ok &= bits_equal((std::string(kern) + " ring state").c_str(),
                                 static_cast<const float*>(ringA.contents()), static_cast<const float*>(ringB.contents()), ring0.size());
            all_ok &= bits_equal((std::string(kern) + " block copy").c_str(),
                                 static_cast<const float*>(blkA.contents()), res.data(), size_t(M) * D);
        }
    }

    // ---------- MoE: plan -> gate_up -> down -> reduce+sconv (NVFP4), batch vs sequential ----------
    {
        const uint32_t Dm = 256, I = 128, E = 16, TK = 8, M = 6, cap = 16, pos0 = 3;
        std::uniform_int_distribution<int> u_byte(0, 255);
        std::uniform_int_distribution<int> u_sc(0x28, 0x40); // moderate E4M3 scales
        auto mk = [&](size_t n, bool scale) {
            auto b = ctx.alloc_shared(uoff + n);
            uint8_t* p = static_cast<uint8_t*>(b.contents()) + uoff;
            for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(scale ? u_sc(rng) : u_byte(rng));
            return b;
        };
        auto gw = mk(size_t(E) * I * Dm / 2, false), gs = mk(size_t(E) * I * Dm / 16, true);
        auto uw = mk(size_t(E) * I * Dm / 2, false), us = mk(size_t(E) * I * Dm / 16, true);
        auto dw = mk(size_t(E) * Dm * I / 2, false), ds = mk(size_t(E) * Dm * I / 16, true);
        auto ws2 = ctx.alloc_shared(uoff + E * 4);
        for (uint32_t e = 0; e < E; ++e) {
            float v = static_cast<float>(1e-3 * (1.0 + 0.1 * e));
            std::memcpy(static_cast<uint8_t*>(ws2.contents()) + uoff + e * 4, &v, 4);
        }
        auto bias = ctx.alloc_shared(uoff + E * 4);
        for (uint32_t e = 0; e < E; ++e) {
            float v = static_cast<float>(0.05 * u_x(rng));
            std::memcpy(static_cast<uint8_t*>(bias.contents()) + uoff + e * 4, &v, 4);
        }
        auto msw = ctx.alloc_shared(size_t(Dm) * 8);
        for (uint32_t c = 0; c < Dm * 4; ++c) {
            uint16_t b = f64_to_bf16(0.5 * u_x(rng));
            std::memcpy(static_cast<uint8_t*>(msw.contents()) + c * 2, &b, 2);
        }
        std::vector<float> logits(size_t(M) * E), h(size_t(M) * Dm), res(size_t(M) * Dm), ring0(size_t(cap) * Dm);
        // shared experts across tokens exercise the de-duplication
        for (auto& v : logits) v = static_cast<float>(u_x(rng));
        for (auto& v : h) v = static_cast<float>(u_x(rng));
        for (auto& v : res) v = static_cast<float>(u_x(rng));
        for (auto& v : ring0) v = static_cast<float>(u_x(rng));
        auto lg_buf = ctx.alloc_shared(logits.size() * 4), h_buf = ctx.alloc_shared(h.size() * 4),
             res_buf = ctx.alloc_shared(res.size() * 4);
        std::memcpy(lg_buf.contents(), logits.data(), logits.size() * 4);
        std::memcpy(h_buf.contents(), h.data(), h.size() * 4);
        std::memcpy(res_buf.contents(), res.data(), res.size() * 4);

        auto tile_ctr = ctx.alloc_shared(256 * 4);
        std::memset(tile_ctr.contents(), 0, 256 * 4);
        bool use_fr = false;
        auto run_moe = [&](uint32_t m_rows, uint32_t row0, uint32_t ring_pos, MetalBuffer& ring, MetalBuffer& out) {
            InkMoeParams mp{};
            mp.gate_w_off = uoff; mp.gate_s_off = uoff; mp.gate_ws2_off = uoff;
            mp.up_w_off = uoff; mp.up_s_off = uoff; mp.up_ws2_off = uoff;
            mp.down_w_off = uoff; mp.down_s_off = uoff; mp.down_ws2_off = uoff;
            mp.hidden_dim = Dm; mp.inter_dim = I; mp.num_experts = E; mp.top_k = TK; mp.M = m_rows;
            mp.gate_softcap = 4.0f; mp.up_softcap = 25.0f; mp.route_scale = 8.0f;
            InkSconvParams sp{0, m_rows, Dm, 4, ring_pos, cap, 3u};
            uint64_t boff = uoff;
            auto ids = ctx.alloc_shared(64 * 4), wts = ctx.alloc_shared(64 * 4), grp = ctx.alloc_shared(64 * 40);
            auto act = ctx.alloc_shared(64ULL * I * 4), eout = ctx.alloc_shared(64ULL * Dm * 4);
            std::string ts = "_t" + std::to_string(m_rows) + "_f32";
            id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.pipeline("dec_moe_plan_f32")];
            [enc setBuffer:lg_buf.mtl_buffer() offset:size_t(row0) * E * 4 atIndex:0];
            [enc setBuffer:bias.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ids.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:wts.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:grp.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc setBytes:&boff length:sizeof(boff) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ctx.pipeline("dec_moe_nvfp4_gate_up" + ts)];
            [enc setBuffer:h_buf.mtl_buffer() offset:size_t(row0) * Dm * 4 atIndex:0];
            [enc setBuffer:grp.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:gw.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:gs.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:ws2.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:uw.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:us.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:ws2.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:act.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(I / 8, m_rows * TK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (use_fr) {
                [enc setComputePipelineState:ctx.pipeline("dec_moe_nvfp4_down_fr" + ts)];
                [enc setBuffer:act.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:grp.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:wts.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:dw.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:ds.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:ws2.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:eout.mtl_buffer() offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc setBuffer:tile_ctr.mtl_buffer() offset:0 atIndex:8];
                [enc setBuffer:msw.mtl_buffer() offset:0 atIndex:9];
                [enc setBuffer:ring.mtl_buffer() offset:0 atIndex:10];
                [enc setBuffer:out.mtl_buffer() offset:0 atIndex:11];
                [enc setBuffer:res_buf.mtl_buffer() offset:size_t(row0) * Dm * 4 atIndex:12];
                [enc setBytes:&sp length:sizeof(sp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(Dm / 16, m_rows * TK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                return;
            }
            [enc setComputePipelineState:ctx.pipeline("dec_moe_nvfp4_down" + ts)];
            [enc setBuffer:act.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:grp.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:wts.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:dw.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:ds.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:ws2.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:eout.mtl_buffer() offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Dm / 16, m_rows * TK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:ctx.pipeline("dec_moe_reduce_sconv_f32")];
            [enc setBuffer:eout.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:msw.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ring.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:out.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:res_buf.mtl_buffer() offset:size_t(row0) * Dm * 4 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((Dm + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };
        auto ringA = ctx.alloc_shared(ring0.size() * 4), ringB = ctx.alloc_shared(ring0.size() * 4);
        std::memcpy(ringA.contents(), ring0.data(), ring0.size() * 4);
        std::memcpy(ringB.contents(), ring0.data(), ring0.size() * 4);
        auto outA = ctx.alloc_shared(size_t(M) * Dm * 4);
        run_moe(M, 0, pos0, ringA, outA);
        std::vector<float> outB(size_t(M) * Dm);
        for (uint32_t t = 0; t < M; ++t) {
            auto o1 = ctx.alloc_shared(Dm * 4);
            run_moe(1, t, pos0 + t, ringB, o1);
            std::memcpy(&outB[size_t(t) * Dm], o1.contents(), Dm * 4);
        }
        bool finite = true;
        for (float v : outB) finite &= std::isfinite(v);
        all_ok &= finite;

        // FP64 reference of the full decode MoE (route -> experts -> slot sum -> mlp_sconv -> residual)
        {
            const uint8_t* gwp = static_cast<const uint8_t*>(gw.contents()) + uoff;
            const uint8_t* gsp = static_cast<const uint8_t*>(gs.contents()) + uoff;
            const uint8_t* uwp = static_cast<const uint8_t*>(uw.contents()) + uoff;
            const uint8_t* usp = static_cast<const uint8_t*>(us.contents()) + uoff;
            const uint8_t* dwp = static_cast<const uint8_t*>(dw.contents()) + uoff;
            const uint8_t* dsp = static_cast<const uint8_t*>(ds.contents()) + uoff;
            auto fp4 = [](const uint8_t* w, size_t idx) { uint8_t b = w[idx >> 1]; return kE2M1[(idx & 1) ? (b >> 4) : (b & 15)]; };
            auto ws2v = [&](uint32_t e) { float v; std::memcpy(&v, static_cast<uint8_t*>(ws2.contents()) + uoff + e * 4, 4); return double(v); };
            auto biasv = [&](uint32_t e) { float v; std::memcpy(&v, static_cast<uint8_t*>(bias.contents()) + uoff + e * 4, 4); return double(v); };
            std::vector<double> ring(ring0.begin(), ring0.end()), ref(size_t(M) * Dm);
            for (uint32_t t = 0; t < M; ++t) {
                std::vector<double> sc(E), bz(E);
                for (uint32_t e = 0; e < E; ++e) { sc[e] = sigmoid_f64(logits[size_t(t) * E + e]); bz[e] = sc[e] + biasv(e); }
                std::vector<uint32_t> ids; std::vector<bool> used(E, false);
                for (uint32_t k = 0; k < TK; ++k) {
                    int best = -1;
                    for (uint32_t e = 0; e < E; ++e) if (!used[e] && (best < 0 || bz[e] > bz[best])) best = int(e);
                    used[best] = true; ids.push_back(uint32_t(best));
                }
                double ssum = 0; for (uint32_t e : ids) ssum += sc[e];
                std::vector<double> mo(Dm, 0.0);
                for (uint32_t e : ids) {
                    double rw = sc[e] / (ssum + 1e-20) * 8.0;
                    std::vector<double> act(I);
                    for (uint32_t r = 0; r < I; ++r) {
                        double g = 0, u = 0;
                        for (uint32_t k = 0; k < Dm; ++k) {
                            size_t wi = (size_t(e) * I + r) * Dm + k;
                            double x = h[size_t(t) * Dm + k];
                            g += fp4(gwp, wi) * e4m3fn_to_f64(gsp[wi / 16]) * x;
                            u += fp4(uwp, wi) * e4m3fn_to_f64(usp[wi / 16]) * x;
                        }
                        g *= ws2v(e); u *= ws2v(e);
                        act[r] = std::tanh(g / 4.0) * 4.0 * sigmoid_f64(g) * std::tanh(u / 25.0) * 25.0;
                    }
                    for (uint32_t c = 0; c < Dm; ++c) {
                        double a = 0;
                        for (uint32_t r = 0; r < I; ++r) {
                            size_t wi = (size_t(e) * Dm + c) * I + r;
                            a += fp4(dwp, wi) * e4m3fn_to_f64(dsp[wi / 16]) * act[r];
                        }
                        mo[c] += a * ws2v(e) * rw;
                    }
                }
                for (uint32_t c = 0; c < Dm; ++c) {
                    uint16_t wb[4]; std::memcpy(wb, static_cast<uint8_t*>(msw.contents()) + size_t(c) * 8, 8);
                    double u0 = ring[size_t((pos0 + t - 3) & (cap - 1)) * Dm + c];
                    double u1 = ring[size_t((pos0 + t - 2) & (cap - 1)) * Dm + c];
                    double u2 = ring[size_t((pos0 + t - 1) & (cap - 1)) * Dm + c];
                    double v = (bf16_to_f64(wb[0]) * u0 + bf16_to_f64(wb[1]) * u1 + bf16_to_f64(wb[2]) * u2
                              + bf16_to_f64(wb[3]) * mo[c] + mo[c]) / std::sqrt(5.0);
                    ref[size_t(t) * Dm + c] = v + res[size_t(t) * Dm + c];
                    ring[size_t((pos0 + t) & (cap - 1)) * Dm + c] = mo[c];
                }
            }
            all_ok &= check_tol("dec MoE nvfp4 vs fp64 (full path)", outB.data(), ref.data(), ref.size(), 5e-3);
        }
        all_ok &= bits_equal("dec MoE nvfp4 (M=6 vs 6x M=1)", static_cast<const float*>(outA.contents()), outB.data(), outB.size());
        all_ok &= bits_equal("dec MoE mlp_sconv ring state", static_cast<const float*>(ringA.contents()),
                             static_cast<const float*>(ringB.contents()), ring0.size());
        // fused down + reduce (last-TG tail) must equal the separate down -> reduce path
        {
            use_fr = true;
            for (int rep = 0; rep < 20; ++rep) {
                auto ringC = ctx.alloc_shared(ring0.size() * 4);
                std::memcpy(ringC.contents(), ring0.data(), ring0.size() * 4);
                auto outC = ctx.alloc_shared(size_t(M) * Dm * 4);
                run_moe(M, 0, pos0, ringC, outC);
                bool eq = std::memcmp(outC.contents(), outA.contents(), size_t(M) * Dm * 4) == 0 &&
                          std::memcmp(ringC.contents(), ringA.contents(), ring0.size() * 4) == 0;
                if (!eq || rep == 19) {
                    all_ok &= bits_equal("dec MoE fused down+reduce == split", static_cast<const float*>(outC.contents()),
                                         static_cast<const float*>(outA.contents()), size_t(M) * Dm);
                    if (!eq) break;
                }
            }
            use_fr = false;
        }
    }

    // ---------- split-KV attention with the position-only split rule ----------
    {
        const uint32_t nq = 24, nkv = 8, hd = 128, cap = 2048, M = 6;
        std::vector<uint8_t> kvk(size_t(cap) * nkv * hd), kvv(size_t(cap) * nkv * hd);
        for (auto& b : kvk) b = f64_to_e4m3fn(u_x(rng));
        for (auto& b : kvv) b = f64_to_e4m3fn(u_x(rng));
        auto kb = ctx.alloc_shared(kvk.size()), vb = ctx.alloc_shared(kvv.size());
        std::memcpy(kb.contents(), kvk.data(), kvk.size());
        std::memcpy(vb.contents(), kvv.data(), kvv.size());
        auto relb = ctx.alloc_shared(16 * 1024 * 2);
        for (uint32_t i = 0; i < 16 * 1024; ++i) {
            uint16_t b = f64_to_bf16(0.2 * u_x(rng));
            std::memcpy(static_cast<uint8_t*>(relb.contents()) + i * 2, &b, 2);
        }
        auto fill = [&](size_t n, double sc) {
            auto b = ctx.alloc_shared(n * 4);
            for (size_t i = 0; i < n; ++i) static_cast<float*>(b.contents())[i] = static_cast<float>(sc * u_x(rng));
            return b;
        };
        auto Q = fill(size_t(M) * nq * hd, 0.3), R = fill(size_t(M) * nq * 16, 0.5), sink = fill(size_t(M) * nq, 1.0),
             gate = fill(size_t(M) * nq * hd, 1.0);
        for (uint32_t pos0 : {600u, 1020u}) {
            auto run_attn = [&](uint32_t m_rows, uint32_t row0, MetalBuffer& out) {
                InkAttnParams ap{};
                ap.M = m_rows; ap.seq_len_before = pos0 + row0; ap.num_q_heads = nq; ap.num_kv_heads = nkv; ap.head_dim = hd;
                ap.d_rel = 16; ap.rel_extent = 1024; ap.window_size = 1024; ap.kv_page_tokens = cap; ap.kv_is_fp8 = 1;
                ap.scale = 1.0f / std::sqrt(128.0f);
                InkDecAttnSplit sr{};
                uint32_t ns = 1;
                for (uint32_t m = 0; m < m_rows; ++m) {
                    uint32_t pq = pos0 + row0 + m;
                    uint32_t ks = (pq + 1 > 1024) ? pq + 1 - 1024 : 0;
                    uint32_t vl = pq + 1 - ks;
                    uint32_t gr = vl <= sr.short_len ? sr.gran_short : sr.gran_long;
                    ns = std::max(ns, std::clamp<uint32_t>((vl + gr - 1) / gr, 1, sr.max_splits));
                }
                auto sm = ctx.alloc_shared(8ULL * nq * 64 * 4), sl = ctx.alloc_shared(8ULL * nq * 64 * 4),
                     so = ctx.alloc_shared(8ULL * nq * 64 * hd * 4);
                uint64_t rel_off = 0;
                id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.pipeline("dec_attn_split_f32")];
                [enc setBuffer:Q.mtl_buffer() offset:size_t(row0) * nq * hd * 4 atIndex:0];
                [enc setBuffer:R.mtl_buffer() offset:size_t(row0) * nq * 16 * 4 atIndex:1];
                [enc setBuffer:relb.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:kb.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:vb.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:nil offset:0 atIndex:5];
                [enc setBuffer:sm.mtl_buffer() offset:0 atIndex:6];
                [enc setBuffer:sl.mtl_buffer() offset:0 atIndex:7];
                [enc setBuffer:so.mtl_buffer() offset:0 atIndex:8];
                [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                [enc setBytes:&rel_off length:sizeof(rel_off) atIndex:10];
                [enc setBytes:&ns length:sizeof(ns) atIndex:11];
                [enc setBytes:&sr length:sizeof(sr) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(ns, nkv, m_rows) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:ctx.pipeline("dec_attn_reduce_f32")];
                [enc setBuffer:sm.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:sl.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:so.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:sink.mtl_buffer() offset:size_t(row0) * nq * 4 atIndex:3];
                [enc setBuffer:gate.mtl_buffer() offset:size_t(row0) * nq * hd * 4 atIndex:4];
                [enc setBuffer:out.mtl_buffer() offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc setBytes:&ns length:sizeof(ns) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(nq, m_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };
            auto outA = ctx.alloc_shared(size_t(M) * nq * hd * 4);
            run_attn(M, 0, outA);
            std::vector<float> outB(size_t(M) * nq * hd);
            for (uint32_t t = 0; t < M; ++t) {
                auto o1 = ctx.alloc_shared(size_t(nq) * hd * 4);
                run_attn(1, t, o1);
                std::memcpy(&outB[size_t(t) * nq * hd], o1.contents(), size_t(nq) * hd * 4);
            }
            std::string nm = "dec_attn split+reduce (pos " + std::to_string(pos0) + ")";
            all_ok &= bits_equal(nm.c_str(), static_cast<const float*>(outA.contents()), outB.data(), outB.size());
        }
    }

    // ---------- dec AttnRes / rmsnorm / apply (decode latency kernels, spec §6.4) ----------
    // dec_attn_res_{,norm_,qkvnorm_}1k_f32 (generic body) and the per-shape burst kernels
    // dec_attn_res_1k_q{1,3}_s{NS} / _norm_1k_s{NS} / _qkvnorm_1k_s{NS} (NS = 1..5): M-row launch vs
    // M separate M=1 launches (bitwise), burst == generic (bitwise), FP64 AttnRes (+ RMSNorm) at 1e-5; and
    // whether they happen to be bitwise equal to the ops.metal (relaxed math) kernels they replace (info).
    {
        const uint32_t D = 2304, MM = 8;
        std::uniform_real_distribution<double> u_st(-2.0, 2.0), u_w(0.3, 1.1);
        const uint64_t q_mis = 6, w_mis = 6;   // unaligned query / norm-weight bases (like the shards)
        auto st_buf = ctx.alloc_shared(6ULL * MM * D * 4);
        auto q_buf = ctx.alloc_shared(q_mis + 3ULL * D * 4 + 64);
        auto nw_buf = ctx.alloc_shared(w_mis + 3ULL * D * 2 + 64);
        std::vector<double> S(6ULL * MM * D), Q(3ULL * D), NW(3ULL * D);
        for (size_t i = 0; i < S.size(); ++i) {
            // state s gets its own scale so the softmax is not flat
            const double sc = 0.5 + 0.4 * double(i / (size_t(MM) * D));
            S[i] = u_st(rng) * sc;
            static_cast<float*>(st_buf.contents())[i] = static_cast<float>(S[i]);
            S[i] = static_cast<float>(S[i]);
        }
        for (size_t i = 0; i < Q.size(); ++i) {
            float f = static_cast<float>(u_st(rng) * 0.6);
            std::memcpy(static_cast<uint8_t*>(q_buf.contents()) + q_mis + i * 4, &f, 4);
            Q[i] = f;
        }
        for (size_t i = 0; i < NW.size(); ++i) {
            uint16_t b = f64_to_bf16(u_w(rng));
            std::memcpy(static_cast<uint8_t*>(nw_buf.contents()) + w_mis + i * 2, &b, 2);
            NW[i] = bf16_to_f64(b);
        }
        auto ref_ar = [&](uint32_t ns, uint32_t nq, uint32_t m, uint32_t q, bool norm, uint32_t wq) {
            std::vector<std::vector<double>> K(ns, std::vector<double>(D));
            for (uint32_t s = 0; s < ns; ++s) {
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) { double v = S[(size_t(s) * MM + m) * D + d]; sq += v * v; }
                double ir = 1.0 / std::sqrt(sq / D + 1e-6);
                for (uint32_t d = 0; d < D; ++d) K[s][d] = S[(size_t(s) * MM + m) * D + d] * ir;
            }
            (void)nq;
            std::vector<double> lg(ns), y(D, 0.0);
            double mx = -1e300, es = 0.0;
            for (uint32_t s = 0; s < ns; ++s) {
                double dt = 0.0;
                for (uint32_t d = 0; d < D; ++d) dt += K[s][d] * Q[size_t(q) * D + d];
                lg[s] = dt / std::sqrt(double(D));
                mx = std::max(mx, lg[s]);
            }
            for (uint32_t s = 0; s < ns; ++s) { lg[s] = std::exp(lg[s] - mx); es += lg[s]; }
            for (uint32_t s = 0; s < ns; ++s)
                for (uint32_t d = 0; d < D; ++d) y[d] += lg[s] / es * K[s][d];
            if (norm) {
                double sq = 0.0;
                for (double v : y) sq += v * v;
                double ir = 1.0 / std::sqrt(sq / D + 1e-6);
                for (uint32_t d = 0; d < D; ++d) y[d] *= ir * NW[size_t(wq) * D + d];
            }
            return y;
        };
        // kind 0: attn_res (out [nq, M, D]); 1: attn_res_norm (weight 0, out [nq, M, D]); 2: qkvnorm (weights 0..2,
        // out q -> dst[q] [M, D]). Rows [m0, m0 + M) of the states; out rows 0..M-1.
        auto run_ar = [&](const std::string& kname, int kind, uint32_t ns, uint32_t nq, uint32_t M, uint32_t m0,
                          MetalBuffer& out) {
            InkAttnResParams p{};
            p.q_offset = q_mis;
            p.M = M; p.D = D; p.n_states = ns; p.n_queries = nq; p.eps = 1e-6f; p.q_stride_elems = D;
            for (uint32_t s = 0; s < ns; ++s) p.state_addrs[s] = st_buf.gpu_address() + (uint64_t(s) * MM + m0) * D * 4;
            InkAttnResNormW nwp{};
            for (uint32_t q = 0; q < 3; ++q) {
                nwp.w[q] = nw_buf.gpu_address() + w_mis + uint64_t(q) * D * 2;
                nwp.dst[q] = out.gpu_address() + uint64_t(q) * M * D * 4;
            }
            const uint64_t w_off = w_mis;
            run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:ctx.pipeline(kname)];
                [enc useResource:st_buf.mtl_buffer() usage:MTLResourceUsageRead];
                [enc useResource:nw_buf.mtl_buffer() usage:MTLResourceUsageRead];
                [enc useResource:out.mtl_buffer() usage:MTLResourceUsageWrite];
                [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
                if (kind == 0) {
                    [enc setBuffer:out.mtl_buffer() offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                } else if (kind == 1) {
                    [enc setBuffer:nw_buf.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:out.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc setBytes:&w_off length:sizeof(w_off) atIndex:4];
                } else {
                    [enc setBytes:&p length:sizeof(p) atIndex:1];
                    [enc setBytes:&nwp length:sizeof(nwp) atIndex:2];
                }
                // burst kernels (*_s{NS}_f32) run 576 threads, the other 1k kernels 1024
                const bool burst = kname.size() > 7 && kname.compare(kname.size() - 7, 2, "_s") == 0;
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(burst ? 576 : kname.find("_1k_") != std::string::npos ? 1024 : 256, 1, 1)];
            });
        };
        struct Case { int kind; uint32_t nq; };
        const Case cases[] = {{0, 1}, {0, 3}, {1, 1}, {1, 3}, {2, 3}};
        const char* knames[3] = {"dec_attn_res_1k", "dec_attn_res_norm_1k", "dec_attn_res_qkvnorm_1k"};
        bool ok_mrow = true, ok_gen = true;
        double max_err = 0.0;
        int n_ops_eq = 0, n_ops = 0, n_burst = 0;
        double ops_maxdiff = 0.0;
        // M-row launch == M one-row launches (+ an M=3 launch of rows 4..6) for kernel kn
        auto check_mrow = [&](const std::string& kn, const Case& c, uint32_t ns, const float* p8) {
            const size_t n_out = size_t(c.nq) * MM * D;
            std::vector<float> single(n_out);
            for (uint32_t m = 0; m < MM; ++m) {
                auto o1 = ctx.alloc_shared(size_t(c.nq) * D * 4);
                run_ar(kn, c.kind, ns, c.nq, 1, m, o1);
                for (uint32_t q = 0; q < c.nq; ++q)
                    std::memcpy(&single[(size_t(q) * MM + m) * D], static_cast<const float*>(o1.contents()) + size_t(q) * D, D * 4);
            }
            bool ok = std::memcmp(p8, single.data(), n_out * 4) == 0;
            auto o3 = ctx.alloc_shared(size_t(c.nq) * 3 * D * 4);
            run_ar(kn, c.kind, ns, c.nq, 3, 4, o3);
            for (uint32_t q = 0; q < c.nq; ++q)
                ok &= std::memcmp(static_cast<const float*>(o3.contents()) + size_t(q) * 3 * D,
                                  &single[(size_t(q) * MM + 4) * D], 3ULL * D * 4) == 0;
            if (!ok) std::printf("    M-row mismatch: %s ns=%u\n", kn.c_str(), ns);
            return ok;
        };
        for (uint32_t ns = 1; ns <= 6; ++ns) {
            for (const Case& c : cases) {
                const std::string kn = std::string(knames[c.kind]) + "_f32";
                const size_t n_out = size_t(c.nq) * MM * D;
                auto o8 = ctx.alloc_shared(n_out * 4);
                run_ar(kn, c.kind, ns, c.nq, MM, 0, o8);
                const float* p8 = static_cast<const float*>(o8.contents());
                ok_mrow &= check_mrow(kn, c, ns, p8);
                // burst kernel of this shape (if any) == generic, and batch invariant itself
                std::string kb;
                if (ns <= 5) {
                    const std::string sfx = "_s" + std::to_string(ns) + "_f32";
                    if (c.kind == 0) kb = std::string("dec_attn_res_1k_q") + std::to_string(c.nq) + sfx;
                    else if (c.kind == 1 && c.nq == 1) kb = "dec_attn_res_norm_1k" + sfx;
                    else if (c.kind == 2) kb = "dec_attn_res_qkvnorm_1k" + sfx;
                }
                if (!kb.empty()) {
                    auto ob = ctx.alloc_shared(n_out * 4);
                    run_ar(kb, c.kind, ns, c.nq, MM, 0, ob);
                    const bool eq = std::memcmp(p8, ob.contents(), n_out * 4) == 0;
                    if (!eq) std::printf("    burst != generic: %s\n", kb.c_str());
                    ok_gen &= eq;
                    ok_mrow &= check_mrow(kb, c, ns, static_cast<const float*>(ob.contents()));
                    ++n_burst;
                }
                // FP64
                for (uint32_t q = 0; q < c.nq; ++q)
                    for (uint32_t m = 0; m < MM; m += 3) {
                        auto y = ref_ar(ns, c.nq, m, q, c.kind != 0, c.kind == 2 ? q : 0u);
                        for (uint32_t d = 0; d < D; ++d) {
                            const float g = p8[(size_t(q) * MM + m) * D + d];
                            max_err = std::max(max_err, std::isfinite(g) ? std::abs(double(g) - y[d]) : 1e9);
                        }
                    }
                // vs the ops.metal kernels (relaxed math): attn_res_1k / attn_res_norm_1k (+ rmsnorm_f32 for qkvnorm)
                auto oo = ctx.alloc_shared(n_out * 4);
                if (c.kind == 2) {
                    auto tmp = ctx.alloc_shared(n_out * 4);
                    run_ar("attn_res_1k_f32", 0, ns, c.nq, MM, 0, tmp);
                    for (uint32_t q = 0; q < 3; ++q) {
                        InkRmsNormParams rp{w_mis + uint64_t(q) * D * 2, MM, D, 1e-6f, 1, 0, 0};
                        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:ctx.pipeline("rmsnorm_f32")];
                            [enc setBuffer:tmp.mtl_buffer() offset:size_t(q) * MM * D * 4 atIndex:0];
                            [enc setBuffer:nw_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:oo.mtl_buffer() offset:size_t(q) * MM * D * 4 atIndex:2];
                            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(MM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        });
                    }
                } else {
                    run_ar(c.kind == 0 ? "attn_res_1k_f32" : "attn_res_norm_1k_f32", c.kind, ns, c.nq, MM, 0, oo);
                }
                ++n_ops;
                if (std::memcmp(p8, oo.contents(), n_out * 4) == 0) ++n_ops_eq;
                for (size_t i = 0; i < n_out; ++i)
                    ops_maxdiff = std::max(ops_maxdiff, std::abs(double(p8[i]) - double(static_cast<const float*>(oo.contents())[i])));
            }
        }
        std::printf("  %-36s %s\n", "dec AttnRes M-row == M=1 (ns 1..6)", ok_mrow ? "PASS" : "FAIL");
        std::printf("  %-36s %d shapes -> %s\n", "dec AttnRes burst == generic body", n_burst, ok_gen ? "PASS" : "FAIL");
        all_ok &= ok_mrow && ok_gen;
        all_ok &= max_err <= 1e-5;
        std::printf("  %-36s max_err=%.3e (tol=1.0e-05) -> %s\n", "dec AttnRes(+norm,qkvnorm) vs fp64", max_err,
                    max_err <= 1e-5 ? "PASS" : "FAIL");
        std::printf("  %-36s %d/%d cases bitwise, max |diff| %.3e (info: re-baseline A)\n", "dec AttnRes vs ops.metal",
                    n_ops_eq, n_ops, ops_maxdiff);

        // dec_rmsnorm_f32: M rows == M=1, vs fp64, vs ops.metal rmsnorm_f32
        {
            auto y8 = ctx.alloc_shared(size_t(MM) * D * 4), yo = ctx.alloc_shared(size_t(MM) * D * 4);
            auto rn = [&](const char* k, uint32_t M, uint32_t m0, MetalBuffer& y) {
                InkRmsNormParams rp{w_mis, M, D, 1e-6f, 1, 0, 0};
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:ctx.pipeline(k)];
                    [enc setBuffer:st_buf.mtl_buffer() offset:size_t(m0) * D * 4 atIndex:0];
                    [enc setBuffer:nw_buf.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:y.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            };
            rn("dec_rmsnorm_f32", MM, 0, y8);
            rn("rmsnorm_f32", MM, 0, yo);
            std::vector<float> single(size_t(MM) * D);
            for (uint32_t m = 0; m < MM; ++m) {
                auto y1 = ctx.alloc_shared(D * 4);
                rn("dec_rmsnorm_f32", 1, m, y1);
                std::memcpy(&single[size_t(m) * D], y1.contents(), D * 4);
            }
            all_ok &= bits_equal("dec_rmsnorm M=8 rows == M=1", static_cast<const float*>(y8.contents()), single.data(), size_t(MM) * D);
            std::vector<double> ref(size_t(MM) * D);
            for (uint32_t m = 0; m < MM; ++m) {
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) sq += S[size_t(m) * D + d] * S[size_t(m) * D + d];
                double ir = 1.0 / std::sqrt(sq / D + 1e-6);
                for (uint32_t d = 0; d < D; ++d) ref[size_t(m) * D + d] = S[size_t(m) * D + d] * ir * NW[d];
            }
            all_ok &= check_tol("dec_rmsnorm_f32 vs fp64", static_cast<const float*>(y8.contents()), ref.data(), ref.size(), 1e-5);
            const bool eq = std::memcmp(y8.contents(), yo.contents(), size_t(MM) * D * 4) == 0;
            std::printf("  %-36s %s (info)\n", "dec_rmsnorm vs ops.metal rmsnorm", eq ? "bitwise equal" : "differs");
        }
    }

    // ---------- xin: deferred MoE tail inside the next AttnRes (spec §6.5) ----------
    // Path A (today's bits): expert_out -> dec_moe_reduce_sconv_f32 (== down_fr's tail, checked in the MoE /
    // moev blocks) -> x, ring -> burst AttnRes with x as its last state. Path B: the _xin_ burst kernel reads
    // expert_out / ring / residual itself. For M = 1..8, ring_pos 0..15, n_states 1..5 and every kind (plain
    // q1/q3, norm, qkvnorm): x, aux (== x), the ring and the AttnRes output must be bitwise equal; and an
    // M-row xin launch must equal M sequential M=1 launches (ring advancing), like decode vs DSpark verify.
    {
        const uint32_t D = 2304, TK = 8, cap = 16, MM = 8;
        const uint64_t q_mis = 6, w_mis = 6, sw_mis = 6;
        std::uniform_real_distribution<double> u1(-1.0, 1.0);
        auto eo = ctx.alloc_shared(size_t(MM) * TK * D * 4), ring0 = ctx.alloc_shared(size_t(cap) * D * 4),
             res = ctx.alloc_shared(size_t(MM) * D * 4), st = ctx.alloc_shared(4ULL * MM * D * 4);
        auto swb = ctx.alloc_shared(sw_mis + size_t(D) * 8 + 64), qb = ctx.alloc_shared(q_mis + 3ULL * D * 4 + 64),
             nwb = ctx.alloc_shared(w_mis + 3ULL * D * 2 + 64);
        auto fill = [&](MetalBuffer& b, size_t n, double sc) {
            for (size_t i = 0; i < n; ++i) static_cast<float*>(b.contents())[i] = static_cast<float>(sc * u1(rng));
        };
        fill(eo, size_t(MM) * TK * D, 0.3);
        fill(ring0, size_t(cap) * D, 1.0);
        fill(res, size_t(MM) * D, 1.5);
        fill(st, 4ULL * MM * D, 1.2);
        for (uint32_t c = 0; c < D * 4; ++c) {
            uint16_t b = f64_to_bf16(0.5 * u1(rng));
            std::memcpy(static_cast<uint8_t*>(swb.contents()) + sw_mis + c * 2, &b, 2);
        }
        for (uint32_t i = 0; i < 3 * D; ++i) {
            float f = static_cast<float>(0.6 * u1(rng));
            std::memcpy(static_cast<uint8_t*>(qb.contents()) + q_mis + size_t(i) * 4, &f, 4);
            uint16_t b = f64_to_bf16(0.7 + 0.4 * u1(rng));
            std::memcpy(static_cast<uint8_t*>(nwb.contents()) + w_mis + size_t(i) * 2, &b, 2);
        }
        // AttnRes launch: kind 0 plain (out [nq, M, D]), 1 norm (1 query), 2 qkvnorm (3 queries, dst[q] = out + q M D).
        // States: blocks s < ns - 1 at rows m0.., last state = x (rows 0..M-1 of xbuf). xp != nullptr -> xin variant.
        auto run_ar = [&](int kind, uint32_t nq, uint32_t ns, uint32_t M, uint32_t m0, MetalBuffer& xbuf, MetalBuffer& out,
                          const InkXinParams* xp, std::vector<MetalBuffer*> extra) {
            InkAttnResParams p{};
            p.q_offset = q_mis; p.M = M; p.D = D; p.n_states = ns; p.n_queries = nq; p.eps = 1e-6f; p.q_stride_elems = D;
            for (uint32_t s = 0; s + 1 < ns; ++s) p.state_addrs[s] = st.gpu_address() + (uint64_t(s) * MM + m0) * D * 4;
            p.state_addrs[ns - 1] = xbuf.gpu_address();
            InkAttnResNormW nwp{};
            for (uint32_t q = 0; q < 3; ++q) {
                nwp.w[q] = nwb.gpu_address() + w_mis + uint64_t(q) * D * 2;
                nwp.dst[q] = out.gpu_address() + uint64_t(q) * M * D * 4;
            }
            const uint64_t w_off = w_mis;
            const std::string x = xp ? "xin_" : "", sfx = "_s" + std::to_string(ns) + "_f32";
            const std::string kn = kind == 0 ? "dec_attn_res_" + x + "1k_q" + std::to_string(nq) + sfx
                                 : kind == 1 ? "dec_attn_res_norm_" + x + "1k" + sfx : "dec_attn_res_qkvnorm_" + x + "1k" + sfx;
            run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:ctx.pipeline(kn)];
                for (MetalBuffer* b : {&st, &nwb, &xbuf, &out, &eo, &res, &swb}) [enc useResource:b->mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                for (MetalBuffer* b : extra) [enc useResource:b->mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [enc setBuffer:qb.mtl_buffer() offset:0 atIndex:0];
                if (kind == 0) {
                    [enc setBuffer:out.mtl_buffer() offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                } else if (kind == 1) {
                    [enc setBuffer:nwb.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:out.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc setBytes:&w_off length:sizeof(w_off) atIndex:4];
                } else {
                    [enc setBytes:&p length:sizeof(p) atIndex:1];
                    [enc setBytes:&nwp length:sizeof(nwp) atIndex:2];
                }
                if (xp) [enc setBytes:xp length:sizeof(*xp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
            });
        };
        auto reduce = [&](uint32_t M, uint32_t m0, uint32_t pos, MetalBuffer& ring, MetalBuffer& xbuf) {
            InkMoeParams mp{};
            mp.hidden_dim = D; mp.top_k = TK; mp.M = M;
            InkSconvParams sp{sw_mis, M, D, 4, pos, cap, 3u};
            run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:ctx.pipeline("dec_moe_reduce_sconv_f32")];
                [enc setBuffer:eo.mtl_buffer() offset:size_t(m0) * TK * D * 4 atIndex:0];
                [enc setBuffer:swb.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:ring.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:xbuf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:res.mtl_buffer() offset:size_t(m0) * D * 4 atIndex:4];
                [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            });
        };
        auto xin_params = [&](uint32_t m0, uint32_t pos, MetalBuffer& ring, MetalBuffer& xbuf, MetalBuffer* aux) {
            InkXinParams xp{};
            xp.eo = eo.gpu_address() + uint64_t(m0) * TK * D * 4;
            xp.ring = ring.gpu_address();
            xp.sw = swb.gpu_address() + sw_mis;
            xp.res_in = res.gpu_address() + uint64_t(m0) * D * 4;
            xp.x_out = xbuf.gpu_address();
            xp.aux_out = aux ? aux->gpu_address() : 0;
            xp.ring_pos = pos; xp.ring_cap = cap; xp.update_state = 3u; xp.top_k = TK; xp.D = D;
            return xp;
        };
        struct XCase { int kind; uint32_t nq; };
        const XCase xcases[] = {{1, 1}, {0, 1}, {0, 3}, {2, 3}};
        const size_t ring_bytes = size_t(cap) * D * 4;
        int n_cfg = 0, n_bad = 0, n_inv = 0, n_inv_bad = 0;
        for (const XCase& c : xcases) {
            for (uint32_t M = 1; M <= MM; ++M) {
                for (uint32_t pos = 0; pos < cap; ++pos) {
                    // norm (the common decode shape): every ring_pos; the other kinds a subset
                    if (c.kind != 1 && !(pos == 0 || pos == 2 || pos == 13 || pos == 15)) continue;
                    for (uint32_t ns = 1; ns <= 5; ++ns) {
                        const size_t xo_bytes = size_t(M) * D * 4, out_bytes = size_t(c.nq) * M * D * 4;
                        auto ringA = ctx.alloc_shared(ring_bytes), ringB = ctx.alloc_shared(ring_bytes);
                        std::memcpy(ringA.contents(), ring0.contents(), ring_bytes);
                        std::memcpy(ringB.contents(), ring0.contents(), ring_bytes);
                        auto xA = ctx.alloc_shared(xo_bytes), xB = ctx.alloc_shared(xo_bytes), aB = ctx.alloc_shared(xo_bytes);
                        auto oA = ctx.alloc_shared(out_bytes), oB = ctx.alloc_shared(out_bytes);
                        reduce(M, 0, pos, ringA, xA);
                        run_ar(c.kind, c.nq, ns, M, 0, xA, oA, nullptr, {&ringA});
                        const InkXinParams xp = xin_params(0, pos, ringB, xB, &aB);
                        run_ar(c.kind, c.nq, ns, M, 0, xB, oB, &xp, {&ringB, &aB});
                        bool ok = std::memcmp(xA.contents(), xB.contents(), xo_bytes) == 0 &&
                                  std::memcmp(aB.contents(), xB.contents(), xo_bytes) == 0 &&
                                  std::memcmp(ringA.contents(), ringB.contents(), ring_bytes) == 0 &&
                                  std::memcmp(oA.contents(), oB.contents(), out_bytes) == 0;
                        ++n_cfg;
                        if (!ok) {
                            if (n_bad < 4) std::printf("    xin != reduce+AttnRes: kind %d nq %u M %u pos %u ns %u\n", c.kind, c.nq, M, pos, ns);
                            ++n_bad;
                        }
                        // batch invariance: M rows == M sequential one-row launches (ring advancing)
                        if (M >= 2 && (ns == 1 || ns == 5 || c.kind == 1) && (pos == 2 || pos == 15)) {
                            auto ringS = ctx.alloc_shared(ring_bytes);
                            std::memcpy(ringS.contents(), ring0.contents(), ring_bytes);
                            std::vector<uint8_t> xs(xo_bytes), os(out_bytes);
                            for (uint32_t t = 0; t < M; ++t) {
                                auto x1 = ctx.alloc_shared(size_t(D) * 4), o1 = ctx.alloc_shared(size_t(c.nq) * D * 4);
                                const InkXinParams xp1 = xin_params(t, pos + t, ringS, x1, nullptr);
                                run_ar(c.kind, c.nq, ns, 1, t, x1, o1, &xp1, {&ringS});
                                std::memcpy(&xs[size_t(t) * D * 4], x1.contents(), size_t(D) * 4);
                                for (uint32_t q = 0; q < c.nq; ++q)
                                    std::memcpy(&os[(size_t(q) * M + t) * D * 4], static_cast<const uint8_t*>(o1.contents()) + size_t(q) * D * 4, size_t(D) * 4);
                            }
                            const bool inv = std::memcmp(xs.data(), xB.contents(), xo_bytes) == 0 &&
                                             std::memcmp(os.data(), oB.contents(), out_bytes) == 0 &&
                                             std::memcmp(ringS.contents(), ringB.contents(), ring_bytes) == 0;
                            ++n_inv;
                            if (!inv) {
                                if (n_inv_bad < 4) std::printf("    xin M-row != M x 1-row: kind %d nq %u M %u pos %u ns %u\n", c.kind, c.nq, M, pos, ns);
                                ++n_inv_bad;
                            }
                        }
                    }
                }
            }
        }
        std::printf("  %-36s %d/%d configs -> %s\n", "xin == reduce_sconv + AttnRes (x,ring,out)", n_cfg - n_bad, n_cfg,
                    n_bad == 0 ? "PASS" : "FAIL");
        std::printf("  %-36s %d/%d configs -> %s\n", "xin M-row == M x M=1 (ring advancing)", n_inv - n_inv_bad, n_inv,
                    n_inv_bad == 0 ? "PASS" : "FAIL");
        all_ok &= n_bad == 0 && n_inv_bad == 0;
    }

    // ---------- dec controller: wide ctrl_down (ROWS 2/4/8) + dec_ctrl_apply (spec §6.4, re-baseline B) ----------
    {
        const uint32_t D = 2304, R = 64, MM = 8, CNT = 3;
        const uint64_t wmis = 6;   // unaligned BF16 weight bases
        std::uniform_real_distribution<double> u1(-1.0, 1.0);
        auto xb = ctx.alloc_shared(size_t(CNT) * MM * D * 4), mb = ctx.alloc_shared(size_t(CNT) * MM * D * 4);
        auto dwb = ctx.alloc_shared(wmis + size_t(CNT) * R * 2 * D * 2 + 64);
        auto fwb = ctx.alloc_shared(wmis + size_t(CNT) * D * R * 2 + 64), gwb = ctx.alloc_shared(wmis + size_t(CNT) * D * R * 2 + 64);
        std::vector<double> X(size_t(CNT) * MM * D), MS(X.size()), DW(size_t(CNT) * R * 2 * D), FW(size_t(CNT) * D * R), GW(FW.size());
        for (size_t i = 0; i < X.size(); ++i) {
            float a = static_cast<float>(u1(rng) * 1.3), b = static_cast<float>(u1(rng));
            static_cast<float*>(xb.contents())[i] = a; X[i] = a;
            static_cast<float*>(mb.contents())[i] = b; MS[i] = b;
        }
        auto fill_bf = [&](MetalBuffer& b, std::vector<double>& v, double sc) {
            for (size_t i = 0; i < v.size(); ++i) {
                uint16_t h = f64_to_bf16(u1(rng) * sc);
                std::memcpy(static_cast<uint8_t*>(b.contents()) + wmis + i * 2, &h, 2);
                v[i] = bf16_to_f64(h);
            }
        };
        fill_bf(dwb, DW, 0.05); fill_bf(fwb, FW, 0.1); fill_bf(gwb, GW, 0.1);
        auto hid = ctx.alloc_shared(size_t(CNT) * MM * R * 4);
        auto outb = ctx.alloc_shared(size_t(CNT) * MM * D * 4);
        auto mk = [&](uint32_t M, uint32_t m0, MetalBuffer& out) {
            InkCtrl3Params c{};
            c.M = M; c.D = D; c.rank = R; c.eps = 1e-6f;
            for (uint32_t j = 0; j < CNT; ++j) {
                c.down_addrs[j] = dwb.gpu_address() + wmis + uint64_t(j) * R * 2 * D * 2;
                c.forget_addrs[j] = fwb.gpu_address() + wmis + uint64_t(j) * D * R * 2;
                c.gain_addrs[j] = gwb.gpu_address() + wmis + uint64_t(j) * D * R * 2;
                c.x_addrs[j] = xb.gpu_address() + (uint64_t(j) * MM + m0) * D * 4;
                c.msg_addrs[j] = mb.gpu_address() + (uint64_t(j) * MM + m0) * D * 4;
                c.out_addrs[j] = out.gpu_address() + uint64_t(j) * M * D * 4;
            }
            return c;
        };
        auto res = [&](id<MTLComputeCommandEncoder> enc, MetalBuffer& out) {
            for (MetalBuffer* b : {&xb, &mb, &dwb, &fwb, &gwb}) [enc useResource:b->mtl_buffer() usage:MTLResourceUsageRead];
            [enc useResource:out.mtl_buffer() usage:MTLResourceUsageWrite];
        };
        // stage 1 only: hidden [CNT, M, R]
        auto run_down = [&](uint32_t rows, uint32_t M, uint32_t m0, MetalBuffer& h) {
            InkCtrl3Params c = mk(M, m0, outb);
            run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                res(enc, outb);
                [enc setBuffer:h.mtl_buffer() offset:0 atIndex:0];
                [enc setBytes:&c length:sizeof(c) atIndex:1];
                if (rows == 0u) {
                    [enc setComputePipelineState:ctx.pipeline("dec_ctrl_rms_down_f32")];
                    [enc dispatchThreadgroups:MTLSizeMake(R, CNT, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pipeline("dec_ctrl_down_w" + std::to_string(rows) + "_f32")];
                    [enc dispatchThreadgroups:MTLSizeMake(R / rows, CNT, M) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                }
            });
        };
        std::vector<double> Href(size_t(CNT) * MM * R);
        for (uint32_t j = 0; j < CNT; ++j)
            for (uint32_t m = 0; m < MM; ++m) {
                const size_t xo = (size_t(j) * MM + m) * D;
                double sx = 0.0, sm = 0.0;
                for (uint32_t d = 0; d < D; ++d) { sx += X[xo + d] * X[xo + d]; sm += MS[xo + d] * MS[xo + d]; }
                const double ix = 1.0 / std::sqrt(sx / D + 1e-6), im = 1.0 / std::sqrt(sm / D + 1e-6);
                for (uint32_t r = 0; r < R; ++r) {
                    double a = 0.0, b = 0.0;
                    const size_t wo = (size_t(j) * R + r) * 2 * D;
                    for (uint32_t d = 0; d < D; ++d) { a += DW[wo + d] * X[xo + d]; b += DW[wo + D + d] * MS[xo + d]; }
                    Href[(size_t(j) * MM + m) * R + r] = ix * a + im * b;
                }
            }
        std::vector<std::vector<float>> hw;
        for (uint32_t rows : {2u, 4u, 8u}) {
            auto h8 = ctx.alloc_shared(size_t(CNT) * MM * R * 4);
            run_down(rows, MM, 0, h8);
            const float* hp = static_cast<const float*>(h8.contents());
            hw.emplace_back(hp, hp + size_t(CNT) * MM * R);
            std::vector<float> single(size_t(CNT) * MM * R);
            for (uint32_t m = 0; m < MM; ++m) {
                auto h1 = ctx.alloc_shared(size_t(CNT) * R * 4);
                run_down(rows, 1, m, h1);
                for (uint32_t j = 0; j < CNT; ++j)
                    std::memcpy(&single[(size_t(j) * MM + m) * R], static_cast<const float*>(h1.contents()) + size_t(j) * R, R * 4);
            }
            char nm[64];
            std::snprintf(nm, sizeof nm, "ctrl_down_w%u M=8 rows == M=1", rows);
            all_ok &= bits_equal(nm, hp, single.data(), single.size());
            std::snprintf(nm, sizeof nm, "ctrl_down_w%u vs fp64", rows);
            all_ok &= check_tol(nm, hp, Href.data(), Href.size(), 2e-5);
        }
        all_ok &= bits_equal("ctrl_down ROWS 2 == 4", hw[0].data(), hw[1].data(), hw[0].size()) &&
                  bits_equal("ctrl_down ROWS 2 == 8", hw[0].data(), hw[2].data(), hw[0].size());
        {
            auto ho = ctx.alloc_shared(size_t(CNT) * MM * R * 4);
            run_down(0, MM, 0, ho);
            double md = 0.0;
            for (size_t i = 0; i < hw[0].size(); ++i)
                md = std::max(md, std::abs(double(hw[0][i]) - double(static_cast<const float*>(ho.contents())[i])));
            std::printf("  %-36s max |diff| %.3e (info: re-baseline B)\n", "ctrl_down wide vs dec_ctrl_rms_down", md);
        }

        // stage 2: dec_ctrl_apply_f32 (hidden = wide ROWS 4 result) vs controller_apply_3_f32 and fp64; M rows == M=1
        auto run_apply = [&](const char* k, uint32_t M, uint32_t m0, MetalBuffer& out) {
            InkCtrl3Params c = mk(M, m0, out);
            auto h = ctx.alloc_shared(size_t(CNT) * M * R * 4);
            for (uint32_t j = 0; j < CNT; ++j)
                std::memcpy(static_cast<float*>(h.contents()) + size_t(j) * M * R, &hw[1][(size_t(j) * MM + m0) * R], size_t(M) * R * 4);
            run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                res(enc, out);
                [enc setComputePipelineState:ctx.pipeline(k)];
                [enc setBuffer:h.mtl_buffer() offset:0 atIndex:0];
                [enc setBytes:&c length:sizeof(c) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((D + 127) / 128, M, CNT) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        };
        auto a8 = ctx.alloc_shared(size_t(CNT) * MM * D * 4), ao = ctx.alloc_shared(size_t(CNT) * MM * D * 4);
        run_apply("dec_ctrl_apply_f32", MM, 0, a8);
        run_apply("controller_apply_3_f32", MM, 0, ao);
        std::vector<float> single(size_t(CNT) * MM * D);
        for (uint32_t m = 0; m < MM; ++m) {
            auto a1 = ctx.alloc_shared(size_t(CNT) * D * 4);
            run_apply("dec_ctrl_apply_f32", 1, m, a1);
            for (uint32_t j = 0; j < CNT; ++j)
                std::memcpy(&single[(size_t(j) * MM + m) * D], static_cast<const float*>(a1.contents()) + size_t(j) * D, D * 4);
        }
        const float* ap = static_cast<const float*>(a8.contents());
        all_ok &= bits_equal("dec_ctrl_apply M=8 rows == M=1", ap, single.data(), single.size());
        std::vector<double> aref(single.size()), aold(single.size());
        for (uint32_t j = 0; j < CNT; ++j)
            for (uint32_t m = 0; m < MM; ++m)
                for (uint32_t d = 0; d < D; ++d) {
                    double fa = 0.0, ga = 0.0;
                    for (uint32_t r = 0; r < R; ++r) {
                        const double h = hw[1][(size_t(j) * MM + m) * R + r];
                        fa += FW[(size_t(j) * D + d) * R + r] * h;
                        ga += GW[(size_t(j) * D + d) * R + r] * h;
                    }
                    const size_t i = (size_t(j) * MM + m) * D + d;
                    aref[i] = (1.0 - std::tanh(fa)) * X[i] + std::tanh(ga) * MS[i];
                    aold[i] = static_cast<const float*>(ao.contents())[i];
                }
        all_ok &= check_tol("dec_ctrl_apply vs fp64", ap, aref.data(), aref.size(), 2e-5);
        all_ok &= check_tol("dec_ctrl_apply vs controller_apply_3", ap, aold.data(), aold.size(), 1e-6);
        const bool eq = std::memcmp(ap, ao.contents(), single.size() * 4) == 0;
        std::printf("  %-36s %s (info)\n", "dec_ctrl_apply vs ops.metal apply_3", eq ? "bitwise equal" : "differs");

        // full controller (wide down ROWS 2 + apply) vs fp64 from x / msg (2e-5, like test_looped_ops)
        {
            std::vector<double> fref(single.size());
            for (uint32_t j = 0; j < CNT; ++j)
                for (uint32_t m = 0; m < MM; ++m)
                    for (uint32_t d = 0; d < D; ++d) {
                        double fa = 0.0, ga = 0.0;
                        for (uint32_t r = 0; r < R; ++r) {
                            const double h = Href[(size_t(j) * MM + m) * R + r];
                            fa += FW[(size_t(j) * D + d) * R + r] * h;
                            ga += GW[(size_t(j) * D + d) * R + r] * h;
                        }
                        const size_t i = (size_t(j) * MM + m) * D + d;
                        fref[i] = (1.0 - std::tanh(fa)) * X[i] + std::tanh(ga) * MS[i];
                    }
            all_ok &= check_tol("dec controller (down_w + apply) fp64", ap, fref.data(), fref.size(), 2e-5);
        }
    }

    // ---------- fused decode levels (spec §6.6): rms-route, AttnRes-route, AttnRes(+xin)-ctrl_down ----------
    // Each fused kernel vs the unfused chain it replaces (separate dispatches), bitwise, for M = 1..8:
    //  dec_route_plan_rms_m{M}          == dec_rmsnorm_f32 -> dec_route_plan_nu_m{M}
    //  dec_ar_route_plan_s{NS} (G)      == dec_attn_res_norm_1k_s{NS} -> dec_route_plan_nu_m{M}
    //  dec_ar_ctrl_down[_xin]_w{R}_s{NS} == dec_attn_res[_xin]_1k_q{count}_s{NS} -> dec_ctrl_down_w2
    // (h_norm / AttnRes outputs, logits, top_ids, top_weights, groups, ctl[24], hidden3, x, aux, ring), plus
    // the M-row fused launch vs M one-row fused launches (decode vs DSpark verify).
    {
        const uint32_t D = 2304, E = 128, TK = 8, R = 64, MM = 8, cap = 16;
        const uint64_t mis = 6;   // unaligned weight / query bases like the real shards
        std::uniform_real_distribution<double> u1(-1.0, 1.0);
        auto fill_f = [&](MetalBuffer& b, size_t off, size_t n, double sc, double base) {
            for (size_t i = 0; i < n; ++i) {
                float f = static_cast<float>(base + sc * u1(rng));
                std::memcpy(static_cast<uint8_t*>(b.contents()) + off + i * 4, &f, 4);
            }
        };
        auto fill_bf = [&](MetalBuffer& b, size_t off, size_t n, double sc, double base) {
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = f64_to_bf16(base + sc * u1(rng));
                std::memcpy(static_cast<uint8_t*>(b.contents()) + off + i * 2, &h, 2);
            }
        };
        auto rw = ctx.alloc_shared(mis + size_t(E) * D * 2 + 64);     fill_bf(rw, mis, size_t(E) * D, 0.03, 0.0);
        auto bias = ctx.alloc_shared(mis + E * 4 + 64);                fill_f(bias, mis, E, 0.05, 0.0);
        auto nwb = ctx.alloc_shared(mis + 3ULL * D * 2 + 64);          fill_bf(nwb, mis, 3ULL * D, 0.4, 0.8);
        auto qb = ctx.alloc_shared(mis + 3ULL * D * 4 + 64);           fill_f(qb, mis, 3ULL * D, 0.6, 0.0);
        auto st = ctx.alloc_shared(4ULL * MM * D * 4);                 fill_f(st, 0, 4ULL * MM * D, 1.2, 0.0);
        auto xr = ctx.alloc_shared(size_t(MM) * D * 4);                fill_f(xr, 0, size_t(MM) * D, 1.1, 0.1);
        auto dwb = ctx.alloc_shared(mis + 3ULL * R * 2 * D * 2 + 64);  fill_bf(dwb, mis, 3ULL * R * 2 * D, 0.05, 0.0);
        auto msg = ctx.alloc_shared(3ULL * MM * D * 4);                fill_f(msg, 0, 3ULL * MM * D, 1.0, 0.0);
        auto eo = ctx.alloc_shared(size_t(MM) * TK * D * 4);           fill_f(eo, 0, size_t(MM) * TK * D, 0.3, 0.0);
        auto ring0 = ctx.alloc_shared(size_t(cap) * D * 4);            fill_f(ring0, 0, size_t(cap) * D, 1.0, 0.0);
        auto resb = ctx.alloc_shared(size_t(MM) * D * 4);              fill_f(resb, 0, size_t(MM) * D, 1.5, 0.0);
        auto swb = ctx.alloc_shared(mis + size_t(D) * 8 + 64);         fill_bf(swb, mis, size_t(D) * 4, 0.5, 0.0);
        auto ctr = ctx.alloc_shared(16);
        std::memset(ctr.contents(), 0, 16);
        const InkGemvParams rp{mis, 0, 0, D, E, 0, 1.0f};
        const uint64_t boff = mis, nw_off = mis;
        auto mkmp = [&](uint32_t M) {
            InkMoeParams mp{};
            mp.num_experts = E; mp.top_k = TK; mp.M = M; mp.route_scale = 8.0f; mp.hidden_dim = D;
            return mp;
        };
        struct RouteOut {
            MetalBuffer hn, lg, id, wt, gr, ctl;
        };
        auto mk_out = [&]() {
            RouteOut o{ctx.alloc_shared(size_t(MM) * D * 4), ctx.alloc_shared(size_t(MM) * E * 4), ctx.alloc_shared(64 * 4),
                       ctx.alloc_shared(64 * 4), ctx.alloc_shared(64 * 40), ctx.alloc_shared(32 * 4)};
            std::memset(o.hn.contents(), 0xFF, size_t(MM) * D * 4); std::memset(o.lg.contents(), 0xFF, size_t(MM) * E * 4);
            std::memset(o.id.contents(), 0xFF, 256); std::memset(o.wt.contents(), 0xFF, 256);
            std::memset(o.gr.contents(), 0xA5, 64 * 40); std::memset(o.ctl.contents(), 0xA5, 128);
            return o;
        };
        auto route_eq = [&](RouteOut& a, RouteOut& b, uint32_t M) {
            return std::memcmp(a.hn.contents(), b.hn.contents(), size_t(M) * D * 4) == 0 &&
                   std::memcmp(a.lg.contents(), b.lg.contents(), size_t(M) * E * 4) == 0 &&
                   std::memcmp(a.id.contents(), b.id.contents(), size_t(M) * TK * 4) == 0 &&
                   std::memcmp(a.wt.contents(), b.wt.contents(), size_t(M) * TK * 4) == 0 &&
                   std::memcmp(a.gr.contents(), b.gr.contents(), size_t(M) * TK * 40) == 0 &&
                   static_cast<uint32_t*>(a.ctl.contents())[24] == static_cast<uint32_t*>(b.ctl.contents())[24];
        };
        // dec_route_plan_nu_m{M} on x (buffer 1) -> o (V4, the engine's default plan)
        auto enc_route = [&](id<MTLComputeCommandEncoder> enc, const std::string& kn, MetalBuffer& x, size_t xoff,
                             uint32_t M, RouteOut& o) {
            const InkMoeParams mp = mkmp(M);
            [enc setComputePipelineState:ctx.pipeline(kn)];
            [enc setBuffer:rw.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:x.mtl_buffer() offset:xoff atIndex:1];
            [enc setBuffer:o.lg.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc setBytes:&M length:sizeof(M) atIndex:4];
            [enc setBuffer:bias.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:o.id.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:o.wt.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:o.gr.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc setBytes:&boff length:sizeof(boff) atIndex:10];
            [enc setBuffer:ctr.mtl_buffer() offset:0 atIndex:11];
            [enc setBuffer:o.ctl.mtl_buffer() offset:0 atIndex:12];
        };
        const std::string sfx = "_f32";
        // ---- item 7: rms-route ----
        {
            int n = 0, bad = 0;
            auto run_unfused = [&](uint32_t M, uint32_t m0, RouteOut& o) {
                InkRmsNormParams np{nw_off, M, D, 1e-6f, 1, 0, 0};
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:ctx.pipeline("dec_rmsnorm_f32")];
                    [enc setBuffer:xr.mtl_buffer() offset:size_t(m0) * D * 4 atIndex:0];
                    [enc setBuffer:nwb.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:o.hn.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_route(enc, "dec_route_plan_nu_m" + std::to_string(M) + sfx, o.hn, 0, M, o);
                    [enc dispatchThreadgroups:MTLSizeMake(E / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            };
            auto run_fused = [&](uint32_t M, uint32_t m0, RouteOut& o) {
                InkRmsNormParams np{nw_off, M, D, 1e-6f, 1, 0, 0};
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    enc_route(enc, "dec_route_plan_rms_m" + std::to_string(M) + sfx, xr, size_t(m0) * D * 4, M, o);
                    [enc setBuffer:nwb.mtl_buffer() offset:0 atIndex:13];
                    [enc setBytes:&np length:sizeof(np) atIndex:14];
                    [enc setBuffer:o.hn.mtl_buffer() offset:0 atIndex:15];
                    [enc dispatchThreadgroups:MTLSizeMake(E / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            };
            for (uint32_t M = 1; M <= MM; ++M) {
                RouteOut a = mk_out(), b = mk_out();
                run_unfused(M, 0, a);
                run_fused(M, 0, b);
                ++n;
                bool ok = route_eq(a, b, M);
                // M-row fused launch vs M one-row fused launches (h_norm, logits, top_ids, top_weights per row)
                for (uint32_t t = 0; t < M && ok; ++t) {
                    RouteOut c = mk_out();
                    run_fused(1, t, c);
                    ok &= std::memcmp(static_cast<float*>(b.hn.contents()) + size_t(t) * D, c.hn.contents(), D * 4) == 0 &&
                          std::memcmp(static_cast<float*>(b.lg.contents()) + size_t(t) * E, c.lg.contents(), E * 4) == 0 &&
                          std::memcmp(static_cast<uint32_t*>(b.id.contents()) + t * TK, c.id.contents(), TK * 4) == 0 &&
                          std::memcmp(static_cast<float*>(b.wt.contents()) + t * TK, c.wt.contents(), TK * 4) == 0;
                }
                ok &= static_cast<uint32_t*>(ctr.contents())[0] == 0u;
                if (!ok) { if (bad < 4) std::printf("    rms-route mismatch M=%u\n", M); ++bad; }
            }
            std::printf("  %-36s %d/%d configs -> %s\n", "route_plan_rms == rmsnorm + route", n - bad, n, bad == 0 ? "PASS" : "FAIL");
            all_ok &= bad == 0;
        }
        // AttnRes params: states s < ns - 1 = st rows (block s), last state = lastb rows m0..
        auto mk_arp = [&](uint32_t ns, uint32_t nq, uint32_t M, uint32_t m0, uint64_t last_addr) {
            InkAttnResParams p{};
            p.q_offset = mis; p.M = M; p.D = D; p.n_states = ns; p.n_queries = nq; p.eps = 1e-6f; p.q_stride_elems = D;
            for (uint32_t s = 0; s + 1 < ns; ++s) p.state_addrs[s] = st.gpu_address() + (uint64_t(s) * MM + m0) * D * 4;
            p.state_addrs[ns - 1] = last_addr;
            return p;
        };
        // ---- item 8: AttnRes-norm + route ----
        {
            int n = 0, bad = 0, ng = 0, gbad = 0;
            auto run_unfused = [&](uint32_t ns, uint32_t M, uint32_t m0, RouteOut& o) {
                const InkAttnResParams p = mk_arp(ns, 1, M, m0, xr.gpu_address() + uint64_t(m0) * D * 4);
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    for (MetalBuffer* b : {&st, &xr}) [enc useResource:b->mtl_buffer() usage:MTLResourceUsageRead];
                    [enc setComputePipelineState:ctx.pipeline("dec_attn_res_norm_1k_s" + std::to_string(ns) + sfx)];
                    [enc setBuffer:qb.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:nwb.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:o.hn.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc setBytes:&nw_off length:sizeof(nw_off) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_route(enc, "dec_route_plan_nu_m" + std::to_string(M) + sfx, o.hn, 0, M, o);
                    [enc dispatchThreadgroups:MTLSizeMake(E / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            };
            auto run_fused = [&](uint32_t ns, uint32_t G, uint32_t M, uint32_t m0, RouteOut& o) {
                const InkAttnResParams p = mk_arp(ns, 1, M, m0, xr.gpu_address() + uint64_t(m0) * D * 4);
                const InkMoeParams mp = mkmp(M);
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    for (MetalBuffer* b : {&st, &xr}) [enc useResource:b->mtl_buffer() usage:MTLResourceUsageRead];
                    [enc setComputePipelineState:ctx.pipeline("dec_ar_route_plan_s" + std::to_string(ns) + sfx)];
                    [enc setBuffer:rw.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:qb.mtl_buffer() offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc setBuffer:nwb.mtl_buffer() offset:0 atIndex:3];
                    [enc setBytes:&nw_off length:sizeof(nw_off) atIndex:4];
                    [enc setBuffer:o.hn.mtl_buffer() offset:0 atIndex:5];
                    [enc setBuffer:o.lg.mtl_buffer() offset:0 atIndex:6];
                    [enc setBuffer:bias.mtl_buffer() offset:0 atIndex:7];
                    [enc setBuffer:o.id.mtl_buffer() offset:0 atIndex:8];
                    [enc setBuffer:o.wt.mtl_buffer() offset:0 atIndex:9];
                    [enc setBuffer:o.gr.mtl_buffer() offset:0 atIndex:10];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                    [enc setBytes:&boff length:sizeof(boff) atIndex:12];
                    [enc setBuffer:ctr.mtl_buffer() offset:0 atIndex:13];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:14];
                    [enc setBuffer:o.ctl.mtl_buffer() offset:0 atIndex:15];
                    [enc dispatchThreadgroups:MTLSizeMake(G, M, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                });
            };
            for (uint32_t ns = 1; ns <= 5; ++ns) {
                for (uint32_t M = 1; M <= MM; ++M) {
                    RouteOut a = mk_out();
                    run_unfused(ns, M, 0, a);
                    for (uint32_t G : {1u, 4u, 8u, 16u, 32u}) {
                        RouteOut b = mk_out();
                        run_fused(ns, G, M, 0, b);
                        ++n;
                        bool ok = route_eq(a, b, M) && static_cast<uint32_t*>(ctr.contents())[0] == 0u;
                        if (!ok) { if (bad < 4) std::printf("    ar-route mismatch ns %u M %u G %u\n", ns, M, G); ++bad; }
                    }
                    if (M >= 2 && (ns == 1 || ns == 4)) {   // M-row vs one-row launches (G = 8)
                        RouteOut b = mk_out();
                        run_fused(ns, 8, M, 0, b);
                        bool ok = true;
                        for (uint32_t t = 0; t < M; ++t) {
                            RouteOut c = mk_out();
                            run_fused(ns, 8, 1, t, c);
                            ok &= std::memcmp(static_cast<float*>(b.hn.contents()) + size_t(t) * D, c.hn.contents(), D * 4) == 0 &&
                                  std::memcmp(static_cast<float*>(b.lg.contents()) + size_t(t) * E, c.lg.contents(), E * 4) == 0 &&
                                  std::memcmp(static_cast<uint32_t*>(b.id.contents()) + t * TK, c.id.contents(), TK * 4) == 0 &&
                                  std::memcmp(static_cast<float*>(b.wt.contents()) + t * TK, c.wt.contents(), TK * 4) == 0;
                        }
                        ++ng;
                        if (!ok) { if (gbad < 4) std::printf("    ar-route M-row != 1-row ns %u M %u\n", ns, M); ++gbad; }
                    }
                }
            }
            std::printf("  %-36s %d/%d configs -> %s\n", "ar_route_plan(G) == AttnRes-norm+route", n - bad, n, bad == 0 ? "PASS" : "FAIL");
            std::printf("  %-36s %d/%d configs -> %s\n", "ar_route_plan M-row == M x M=1", ng - gbad, ng, gbad == 0 ? "PASS" : "FAIL");
            all_ok &= bad == 0 && gbad == 0;
        }
        // ---- item 9: AttnRes (+xin) + wide ctrl_down ----
        {
            int n = 0, bad = 0, ni = 0, ibad = 0;
            const size_t ring_bytes = size_t(cap) * D * 4;
            // x = last AttnRes state: xin ? materialized into xo from eo / ring / res : xr rows m0..
            auto mk_c3 = [&](uint32_t M, uint32_t m0, uint32_t msg_base_q, MetalBuffer& attn_out) {
                InkCtrl3Params c{};
                c.M = M; c.D = D; c.rank = R; c.eps = 1e-6f;
                for (uint32_t j = 0; j < 3; ++j) {
                    c.down_addrs[j] = dwb.gpu_address() + mis + uint64_t(j) * R * 2 * D * 2;
                    c.x_addrs[j] = attn_out.gpu_address() + uint64_t(j) * M * D * 4;
                    c.msg_addrs[j] = msg.gpu_address() + (uint64_t((j + msg_base_q) % 3) * MM + m0) * D * 4;
                }
                return c;
            };
            auto mk_xp = [&](uint32_t m0, uint32_t pos, MetalBuffer& ring, MetalBuffer& xo, MetalBuffer* aux) {
                InkXinParams xp{};
                xp.eo = eo.gpu_address() + uint64_t(m0) * TK * D * 4;
                xp.ring = ring.gpu_address();
                xp.sw = swb.gpu_address() + mis;
                xp.res_in = resb.gpu_address() + uint64_t(m0) * D * 4;
                xp.x_out = xo.gpu_address();
                xp.aux_out = aux ? aux->gpu_address() : 0;
                xp.ring_pos = pos; xp.ring_cap = cap; xp.update_state = 3u; xp.top_k = TK; xp.D = D;
                return xp;
            };
            // unfused (fused = false): AttnRes (count queries) -> barrier -> dec_ctrl_down_w2; fused: dec_ar_ctrl_down
            auto run = [&](bool fused, uint32_t rows, bool xin, uint32_t ns, uint32_t cnt, uint32_t M, uint32_t m0, uint32_t pos,
                           MetalBuffer& ring, MetalBuffer& xo, MetalBuffer* aux, MetalBuffer& attn_out, MetalBuffer& hid) {
                const uint64_t last = xin ? xo.gpu_address() : xr.gpu_address() + uint64_t(m0) * D * 4;
                const InkAttnResParams p = mk_arp(ns, cnt, M, m0, last);
                const InkXinParams xp = mk_xp(m0, pos, ring, xo, aux);
                const InkCtrl3Params c3 = mk_c3(M, m0, cnt == 1 ? 1u : 0u, attn_out);
                const std::string sn = "_s" + std::to_string(ns) + sfx;
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    for (MetalBuffer* b : {&st, &xr, &eo, &resb, &swb, &dwb, &msg, &ring, &xo, &attn_out})
                        [enc useResource:b->mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                    if (aux) [enc useResource:aux->mtl_buffer() usage:MTLResourceUsageWrite];
                    if (!fused) {
                        [enc setComputePipelineState:ctx.pipeline(std::string("dec_attn_res_") + (xin ? "xin_" : "") + "1k_q" +
                                                                  std::to_string(cnt) + sn)];
                        [enc setBuffer:qb.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:attn_out.mtl_buffer() offset:0 atIndex:1];
                        [enc setBytes:&p length:sizeof(p) atIndex:2];
                        if (xin) [enc setBytes:&xp length:sizeof(xp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:ctx.pipeline("dec_ctrl_down_w2_f32")];
                        [enc setBuffer:hid.mtl_buffer() offset:0 atIndex:0];
                        [enc setBytes:&c3 length:sizeof(c3) atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(R / 2, cnt, M) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                    } else {
                        [enc setComputePipelineState:ctx.pipeline(std::string("dec_ar_ctrl_down_") + (xin ? "xin_" : "") + "w" +
                                                                  std::to_string(rows) + sn)];
                        [enc setBuffer:hid.mtl_buffer() offset:0 atIndex:0];
                        [enc setBytes:&c3 length:sizeof(c3) atIndex:1];
                        [enc setBuffer:qb.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        if (xin) [enc setBytes:&xp length:sizeof(xp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(R / rows, cnt, M) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                    }
                });
            };
            for (int xin = 0; xin < 2; ++xin) {
                for (uint32_t cnt : {1u, 3u}) {
                    for (uint32_t ns = 1; ns <= 5; ++ns) {
                        if (!xin && ns == 1 && cnt == 3) continue;
                        for (uint32_t M = 1; M <= MM; ++M) {
                            const uint32_t pos = (M * 5u + ns) % cap;
                            const size_t xb = size_t(M) * D * 4, ob = size_t(cnt) * M * D * 4, hb = size_t(cnt) * M * R * 4;
                            auto ringA = ctx.alloc_shared(ring_bytes);
                            std::memcpy(ringA.contents(), ring0.contents(), ring_bytes);
                            auto xA = ctx.alloc_shared(xb), oA = ctx.alloc_shared(ob), hA = ctx.alloc_shared(hb);
                            run(false, 2, xin, ns, cnt, M, 0, pos, ringA, xA, nullptr, oA, hA);
                            for (uint32_t rows : {2u, 4u, 8u}) {
                                auto ringB = ctx.alloc_shared(ring_bytes);
                                std::memcpy(ringB.contents(), ring0.contents(), ring_bytes);
                                auto xB = ctx.alloc_shared(xb), aB = ctx.alloc_shared(xb), oB = ctx.alloc_shared(ob), hB = ctx.alloc_shared(hb);
                                std::memset(xB.contents(), 0xFF, xb); std::memset(aB.contents(), 0xFF, xb);
                                std::memset(oB.contents(), 0xFF, ob); std::memset(hB.contents(), 0xFF, hb);
                                run(true, rows, xin, ns, cnt, M, 0, pos, ringB, xB, xin ? &aB : nullptr, oB, hB);
                                bool ok = std::memcmp(hA.contents(), hB.contents(), hb) == 0 &&
                                          std::memcmp(oA.contents(), oB.contents(), ob) == 0;
                                if (xin) ok &= std::memcmp(xA.contents(), xB.contents(), xb) == 0 &&
                                               std::memcmp(aB.contents(), xB.contents(), xb) == 0 &&
                                               std::memcmp(ringA.contents(), ringB.contents(), ring_bytes) == 0;
                                ++n;
                                if (!ok) {
                                    if (bad < 4) std::printf("    ar-ctrl mismatch xin %d cnt %u ns %u M %u rows %u\n", xin, cnt, ns, M, rows);
                                    ++bad;
                                }
                            }
                            // M-row fused vs M one-row fused launches (ring advancing for xin)
                            if (M >= 2 && (ns == 2 || ns == 5)) {
                                auto ringB = ctx.alloc_shared(ring_bytes), ringS = ctx.alloc_shared(ring_bytes);
                                std::memcpy(ringB.contents(), ring0.contents(), ring_bytes);
                                std::memcpy(ringS.contents(), ring0.contents(), ring_bytes);
                                auto xB = ctx.alloc_shared(xb), oB = ctx.alloc_shared(ob), hB = ctx.alloc_shared(hb);
                                run(true, 4, xin, ns, cnt, M, 0, pos, ringB, xB, nullptr, oB, hB);
                                bool ok = true;
                                for (uint32_t t = 0; t < M; ++t) {
                                    auto x1 = ctx.alloc_shared(size_t(D) * 4), o1 = ctx.alloc_shared(size_t(cnt) * D * 4),
                                         h1 = ctx.alloc_shared(size_t(cnt) * R * 4);
                                    run(true, 4, xin, ns, cnt, 1, t, pos + t, ringS, x1, nullptr, o1, h1);
                                    for (uint32_t j = 0; j < cnt; ++j) {
                                        ok &= std::memcmp(static_cast<float*>(hB.contents()) + (size_t(j) * M + t) * R,
                                                          static_cast<float*>(h1.contents()) + size_t(j) * R, R * 4) == 0;
                                        ok &= std::memcmp(static_cast<float*>(oB.contents()) + (size_t(j) * M + t) * D,
                                                          static_cast<float*>(o1.contents()) + size_t(j) * D, D * 4) == 0;
                                    }
                                    if (xin) ok &= std::memcmp(static_cast<float*>(xB.contents()) + size_t(t) * D, x1.contents(), D * 4) == 0;
                                }
                                if (xin) ok &= std::memcmp(ringB.contents(), ringS.contents(), ring_bytes) == 0;
                                ++ni;
                                if (!ok) {
                                    if (ibad < 4) std::printf("    ar-ctrl M-row != 1-row xin %d cnt %u ns %u M %u\n", xin, cnt, ns, M);
                                    ++ibad;
                                }
                            }
                        }
                    }
                }
            }
            std::printf("  %-36s %d/%d configs -> %s\n", "ar_ctrl_down(+xin) == AttnRes+ctrl_down", n - bad, n, bad == 0 ? "PASS" : "FAIL");
            std::printf("  %-36s %d/%d configs -> %s\n", "ar_ctrl_down M-row == M x M=1", ni - ibad, ni, ibad == 0 ? "PASS" : "FAIL");
            all_ok &= bad == 0 && ibad == 0;
        }
    }

    // ---------- argmax rows (argmax_softcap_stage1_rows + argmax_stage2_rows) vs per-row legacy pair ----------
    // Logits [8, 200058] with planted exact ties (same chunk, different chunks, different TGs) and values that
    // only tie after the softcap; out_token of the all-rows kernels must equal the per-row kernels for M = 1..8.
    {
        const uint32_t V = 200058, NCH = 256;
        auto lg = ctx.alloc_shared(8ULL * V * 4);
        auto cv = ctx.alloc_shared(8ULL * NCH * 4), ci = ctx.alloc_shared(8ULL * NCH * 4);
        auto tokA = ctx.alloc_shared(8 * 4), tokB = ctx.alloc_shared(8 * 4);
        std::uniform_real_distribution<double> u_l(-20.0, 20.0);
        std::uniform_int_distribution<uint32_t> u_i(0, V - 1);
        bool ok = true;
        uint32_t n_checked = 0;
        for (int trial = 0; trial < 6; ++trial) {
            float* L = static_cast<float*>(lg.contents());
            for (size_t i = 0; i < 8ULL * V; ++i) L[i] = static_cast<float>(u_l(rng));
            for (uint32_t r = 0; r < 8; ++r) {
                float* row = L + size_t(r) * V;
                const int kind = (trial + int(r)) % 4;
                if (kind == 0) {          // exact tie at 3 random places (lowest index must win)
                    float mx = 40.0f + float(r);
                    for (int j = 0; j < 3; ++j) row[u_i(rng)] = mx;
                } else if (kind == 1) {   // tie inside one 256-stride chunk walk: idx and idx + 256 * 256
                    uint32_t a = u_i(rng) % (V - NCH * 256u);
                    row[a + NCH * 256u] = 50.0f;
                    row[a] = 50.0f;
                } else if (kind == 2) {   // distinct raw values that collide after softcap(30) (tanh saturates)
                    row[u_i(rng)] = 400.0f;
                    row[u_i(rng)] = 401.0f;
                    row[u_i(rng)] = 399.5f;
                } else {                  // plain unique max
                    row[u_i(rng)] = 45.0f;
                }
            }
            for (uint32_t M = 1; M <= 8; ++M) {
                InkArgmaxParams ap{V, 0u, NCH, 30.0f};
                std::memset(tokA.contents(), 0xFF, 32);
                std::memset(tokB.contents(), 0xFF, 32);
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:ctx.pipeline("argmax_softcap_stage1_rows")];
                    [enc setBuffer:lg.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:cv.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:ci.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(NCH, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:ctx.pipeline("argmax_stage2_rows")];
                    [enc setBuffer:cv.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:ci.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:tokA.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                for (uint32_t r = 0; r < M; ++r) {
                    InkArgmaxParams ar{V, r, NCH, 30.0f};
                    run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:ctx.pipeline("argmax_softcap_stage1")];
                        [enc setBuffer:lg.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:cv.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:ci.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&ar length:sizeof(ar) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(NCH, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:ctx.pipeline("argmax_stage2")];
                        [enc setBuffer:cv.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:ci.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:tokB.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&ar length:sizeof(ar) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                }
                const int32_t* ta = static_cast<const int32_t*>(tokA.contents());
                const int32_t* tb = static_cast<const int32_t*>(tokB.contents());
                for (uint32_t r = 0; r < M; ++r) {
                    // host oracle: max raw logit, lowest index (softcap ties resolve to the lowest index of the
                    // chunk maxima, which the per-row kernels define; only exact raw ties are checked here)
                    ++n_checked;
                    if (ta[r] != tb[r]) {
                        if (ok) std::printf("    argmax rows MISMATCH trial %d M=%u row %u: rows %d legacy %d\n", trial, M, r, ta[r], tb[r]);
                        ok = false;
                    }
                    const int kind = (trial + int(r)) % 4;
                    if (kind == 0 || kind == 1 || kind == 3) {
                        const float* row = static_cast<const float*>(lg.contents()) + size_t(r) * V;
                        int32_t best = 0;
                        for (uint32_t i = 1; i < V; ++i) if (row[i] > row[best]) best = int32_t(i);
                        if (ta[r] != best) {
                            if (ok) std::printf("    argmax rows vs host trial %d M=%u row %u: got %d exp %d\n", trial, M, r, ta[r], best);
                            ok = false;
                        }
                    }
                }
            }
        }
        std::printf("  %-36s %u rows (M = 1..8, planted ties) -> %s\n", "argmax rows == per-row argmax", n_checked,
                    ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }
    return all_ok;
}

// =============================================================================
// Last-threadgroup tail coherence stress (decode.metal DEC_TAILQ sites).
// The fused kernels let the LAST threadgroup of a dispatch (device atomic counter + device-scope
// fences) read data written by OTHER threadgroups of the same dispatch. Every check here is
// bitwise against a path without that hand-off, repeated many times while a second command
// queue streams a noise kernel to perturb threadgroup placement. Before every launch the
// scratch the tail reads (logits / expert_out / split_m,l,o) and every output is poisoned with
// NaN, so a stale tail read or a skipped tail can never be masked by the previous launch's
// identical result. After every launch the self-resetting counters must be back to 0.
// =============================================================================

// =============================================================================
// moev expert family (shaders/decode.metal): for NVFP4 and MXFP8, M = 1..8, weight misalignments
// 0/4/5/10/13 and odd K tails (Dm = 288 -> 18 k16 blocks, I = 160 -> 10):
//  - dec_moe_plan_nu (O(1) grouping) groups == dec_moe_plan groups, ctl[24] == #distinct
//  - new path (plan_nu -> moev gate_up -> moev down_fr) == legacy path (plan -> dec_moe_*) bitwise,
//    for every F (A4 / PT / SW) and the bucketed (plan_bk + indirect) layout
//  - moev plain down (xin path, spec §6.5) + dec_moe_reduce_sconv_f32 == legacy down_fr bitwise
//  - M-row launch == M one-row launches bitwise (batch invariance), incl. MXFP8 W = 1
//  - new path vs FP64 reference (routing -> experts -> slot sum -> mlp_sconv -> residual)
// =============================================================================
bool test_moev_experts(MetalContext& ctx) {
    std::printf("\n=== moev expert kernels: new == legacy (bitwise), M rows == M x 1 row, vs FP64 ===\n");
    bool all_ok = true;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> u_x(-1.5, 1.5);
    const uint32_t Dm = 288, I = 160, E = 16, TK = 8, cap = 16, pos0 = 3, NSG = 2;
    int n_checks = 0, n_fail = 0;
    auto note = [&](bool ok) { ++n_checks; if (!ok) ++n_fail; all_ok &= ok; };
    auto bits_eq = [](const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; };

    std::vector<float> logits(8 * E), h(8 * Dm), res(8 * Dm), ring0(cap * Dm), bias(E);
    for (auto& v : logits) v = static_cast<float>(u_x(rng));
    for (auto& v : h) v = static_cast<float>(u_x(rng));
    for (auto& v : res) v = static_cast<float>(u_x(rng));
    for (auto& v : ring0) v = static_cast<float>(u_x(rng));
    for (auto& v : bias) v = static_cast<float>(0.05 * u_x(rng));
    auto lg_buf = ctx.alloc_shared(logits.size() * 4), h_buf = ctx.alloc_shared(h.size() * 4), res_buf = ctx.alloc_shared(res.size() * 4);
    std::memcpy(lg_buf.contents(), logits.data(), logits.size() * 4);
    std::memcpy(h_buf.contents(), h.data(), h.size() * 4);
    std::memcpy(res_buf.contents(), res.data(), res.size() * 4);
    auto msw = ctx.alloc_shared(size_t(Dm) * 8);
    for (uint32_t c = 0; c < Dm * 4; ++c) {
        uint16_t b = f64_to_bf16(0.5 * u_x(rng));
        std::memcpy(static_cast<uint8_t*>(msw.contents()) + c * 2, &b, 2);
    }
    auto tile_ctr = ctx.alloc_shared(4096 * 4);
    std::memset(tile_ctr.contents(), 0, 4096 * 4);

    for (int fmt = 0; fmt < 2; ++fmt) {
        const bool mx = fmt == 1;
        const char* fname = mx ? "mxfp8" : "nvfp4";
        for (uint64_t uoff : {5ull, 10ull, 13ull, 4ull, 0ull}) {
            const size_t gw_bytes = mx ? size_t(E) * I * Dm : size_t(E) * I * Dm / 2;
            const size_t gs_bytes = mx ? size_t(E) * I * Dm / 32 : size_t(E) * I * Dm / 16;
            std::uniform_int_distribution<int> u_byte(0, 255);
            auto mkw = [&](size_t n) {
                auto b = ctx.alloc_shared(uoff + n + 16);
                uint8_t* p = static_cast<uint8_t*>(b.contents()) + uoff;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t bt = static_cast<uint8_t>(u_byte(rng));
                    if (mx && (bt & 0x7Fu) == 0x7Fu) bt ^= 1u;   // no E4M3 NaN
                    p[i] = bt;
                }
                return b;
            };
            auto mks = [&](size_t n) {
                auto b = ctx.alloc_shared(uoff + n + 16);
                uint8_t* p = static_cast<uint8_t*>(b.contents()) + uoff;
                for (size_t i = 0; i < n; ++i) p[i] = mx ? static_cast<uint8_t>(118 + u_byte(rng) % 4)
                                                         : static_cast<uint8_t>(0x28 + u_byte(rng) % 25);
                return b;
            };
            auto gw = mkw(gw_bytes), uw = mkw(gw_bytes), dw = mkw(gw_bytes);
            auto gs = mks(gs_bytes), us = mks(gs_bytes), ds = mks(gs_bytes);
            auto ws2 = ctx.alloc_shared(uoff + E * 4);
            for (uint32_t e = 0; e < E; ++e) {
                float v = static_cast<float>(1e-3 * (1.0 + 0.1 * e));
                std::memcpy(static_cast<uint8_t*>(ws2.contents()) + uoff + e * 4, &v, 4);
            }
            auto bias_buf = ctx.alloc_shared(uoff + E * 4);
            std::memcpy(static_cast<uint8_t*>(bias_buf.contents()) + uoff, bias.data(), E * 4);

            // kind: 0 legacy, 1 new (plan_nu), 2 new bucketed (plan_bk + indirect)
            // plain_dn: moev plain down (dec_moev_*_down_t*_f{Fd & 17}, xin path) + dec_moe_reduce_sconv_f32
            bool plain_dn = false;
            struct Run { std::vector<float> out, ring; std::vector<uint8_t> groups; uint32_t nu = 0; };
            auto run = [&](int kind, uint32_t M, uint32_t row0, uint32_t ring_pos, std::vector<float>& ring,
                           uint32_t Fg, uint32_t Fd, uint32_t W) {
                Run r;
                InkMoeParams mp{};
                mp.gate_w_off = uoff; mp.gate_s_off = uoff; mp.gate_ws2_off = uoff;
                mp.up_w_off = uoff; mp.up_s_off = uoff; mp.up_ws2_off = uoff;
                mp.down_w_off = uoff; mp.down_s_off = uoff; mp.down_ws2_off = uoff;
                mp.hidden_dim = Dm; mp.inter_dim = I; mp.num_experts = E; mp.top_k = TK; mp.M = M;
                mp.gate_softcap = 4.0f; mp.up_softcap = 25.0f; mp.route_scale = 8.0f;
                InkSconvParams sp{0, M, Dm, 4, ring_pos, cap, 3u};
                uint64_t boff = uoff;
                const uint32_t n_slots = M * TK;
                auto ids = ctx.alloc_shared(64 * 4), wts = ctx.alloc_shared(64 * 4), grp = ctx.alloc_shared(4 * 64 * 40);
                auto ctl = ctx.alloc_shared(32 * 4);
                auto act = ctx.alloc_shared(64ULL * I * 4), eout = ctx.alloc_shared(64ULL * Dm * 4);
                auto ringb = ctx.alloc_shared(size_t(cap) * Dm * 4), outb = ctx.alloc_shared(size_t(M) * Dm * 4);
                std::memcpy(ringb.contents(), ring.data(), ring.size() * 4);
                std::memset(grp.contents(), 0, 4 * 64 * 40);
                const uint32_t gu_rows = (mx ? (W ? 2u : 4u) : 2u) * NSG, dn_rows = 4u * NSG;
                const uint32_t tgx_gu = (I + gu_rows - 1) / gu_rows, tgx_dn = (Dm + dn_rows - 1) / dn_rows;
                const uint32_t T = M;
                run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                    const char* pk = kind == 0 ? "dec_moe_plan_f32" : (kind == 1 ? "dec_moe_plan_nu_f32" : "dec_moe_plan_bk_f32");
                    [enc setComputePipelineState:ctx.pipeline(pk)];
                    [enc setBuffer:lg_buf.mtl_buffer() offset:size_t(row0) * E * 4 atIndex:0];
                    [enc setBuffer:bias_buf.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:ids.mtl_buffer() offset:0 atIndex:2];
                    [enc setBuffer:wts.mtl_buffer() offset:0 atIndex:3];
                    [enc setBuffer:grp.mtl_buffer() offset:0 atIndex:4];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc setBytes:&boff length:sizeof(boff) atIndex:6];
                    [enc setBuffer:ctl.mtl_buffer() offset:0 atIndex:7];
                    const uint32_t tgx2[2] = {tgx_gu, tgx_dn};
                    [enc setBytes:tgx2 length:8 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    const uint32_t n_bk = kind == 2 ? 4u : 1u;
                    static const uint32_t kT[4] = {1, 2, 4, 8};
                    for (uint32_t b = 0; b < n_bk; ++b) {
                        std::string kn = kind == 0 ? std::string("dec_moe_") + fname + "_gate_up_t" + std::to_string(T) + "_f32"
                            : std::string("dec_moev_") + fname + "_gate_up_t" + std::to_string(kind == 2 ? kT[b] : T) +
                              "_r1_w" + std::to_string(W) + "_f" + std::to_string(Fg) + "_f32";
                        [enc setComputePipelineState:ctx.pipeline(kn)];
                        [enc setBuffer:h_buf.mtl_buffer() offset:size_t(row0) * Dm * 4 atIndex:0];
                        [enc setBuffer:grp.mtl_buffer() offset:0 atIndex:1];
                        if (!mx) {
                            [enc setBuffer:gw.mtl_buffer() offset:0 atIndex:2]; [enc setBuffer:gs.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:ws2.mtl_buffer() offset:0 atIndex:4]; [enc setBuffer:uw.mtl_buffer() offset:0 atIndex:5];
                            [enc setBuffer:us.mtl_buffer() offset:0 atIndex:6]; [enc setBuffer:ws2.mtl_buffer() offset:0 atIndex:7];
                            [enc setBuffer:act.mtl_buffer() offset:0 atIndex:8]; [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        } else {
                            [enc setBuffer:gw.mtl_buffer() offset:0 atIndex:2]; [enc setBuffer:gs.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:uw.mtl_buffer() offset:0 atIndex:4]; [enc setBuffer:us.mtl_buffer() offset:0 atIndex:5];
                            [enc setBuffer:act.mtl_buffer() offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        }
                        const uint32_t gctl[2] = {kind == 2 ? b * 64u : 0u, 0u};
                        [enc setBytes:gctl length:8 atIndex:10];
                        [enc setBuffer:ctl.mtl_buffer() offset:0 atIndex:11];
                        if (kind == 2) [enc dispatchThreadgroupsWithIndirectBuffer:ctl.mtl_buffer() indirectBufferOffset:3 * b * 4
                                                             threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
                        else [enc dispatchThreadgroups:MTLSizeMake(tgx_gu, n_slots, 1) threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
                    }
                    const bool pd = plain_dn && kind != 0;
                    for (uint32_t b = 0; b < n_bk; ++b) {
                        std::string kn = kind == 0 ? std::string("dec_moe_") + fname + "_down_fr_t" + std::to_string(T) + "_f32"
                            : std::string("dec_moev_") + fname + (pd ? "_down_t" : "_down_fr_t") + std::to_string(kind == 2 ? kT[b] : T) +
                              "_r1_w0_f" + std::to_string(pd ? (Fd & 17u) : Fd) + "_f32";
                        [enc setComputePipelineState:ctx.pipeline(kn)];
                        [enc setBuffer:act.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:grp.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:wts.mtl_buffer() offset:0 atIndex:2];
                        [enc setBuffer:dw.mtl_buffer() offset:0 atIndex:3];
                        [enc setBuffer:ds.mtl_buffer() offset:0 atIndex:4];
                        [enc setBuffer:(mx ? ds : ws2).mtl_buffer() offset:0 atIndex:5];
                        [enc setBuffer:eout.mtl_buffer() offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc setBuffer:tile_ctr.mtl_buffer() offset:0 atIndex:8];
                        [enc setBuffer:msw.mtl_buffer() offset:0 atIndex:9];
                        [enc setBuffer:ringb.mtl_buffer() offset:0 atIndex:10];
                        [enc setBuffer:outb.mtl_buffer() offset:0 atIndex:11];
                        [enc setBuffer:res_buf.mtl_buffer() offset:size_t(row0) * Dm * 4 atIndex:12];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:13];
                        const uint32_t gctl[2] = {kind == 2 ? b * 64u : 0u, (kind != 0 && M > 1) ? 1u : 0u};
                        [enc setBytes:gctl length:8 atIndex:14];
                        [enc setBuffer:ctl.mtl_buffer() offset:0 atIndex:15];
                        if (kind == 2) [enc dispatchThreadgroupsWithIndirectBuffer:ctl.mtl_buffer() indirectBufferOffset:(12 + 3 * b) * 4
                                                             threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
                        else [enc dispatchThreadgroups:MTLSizeMake(tgx_dn, n_slots, 1) threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
                    }
                    if (pd) {   // the tail the next AttnRes would run (same arithmetic as down_fr's tail)
                        [enc setComputePipelineState:ctx.pipeline("dec_moe_reduce_sconv_f32")];
                        [enc setBuffer:eout.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:msw.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:ringb.mtl_buffer() offset:0 atIndex:2];
                        [enc setBuffer:outb.mtl_buffer() offset:0 atIndex:3];
                        [enc setBuffer:res_buf.mtl_buffer() offset:size_t(row0) * Dm * 4 atIndex:4];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((Dm + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                });
                r.out.assign(static_cast<float*>(outb.contents()), static_cast<float*>(outb.contents()) + size_t(M) * Dm);
                r.ring.assign(static_cast<float*>(ringb.contents()), static_cast<float*>(ringb.contents()) + size_t(cap) * Dm);
                r.groups.assign(static_cast<uint8_t*>(grp.contents()), static_cast<uint8_t*>(grp.contents()) + 4 * 64 * 40);
                r.nu = static_cast<uint32_t*>(ctl.contents())[24];
                ring = r.ring;
                // tile counters must be back to zero (self-resetting last-TG pattern)
                const uint32_t* tc = static_cast<const uint32_t*>(tile_ctr.contents());
                for (uint32_t i = 0; i < 4096; ++i) if (tc[i] != 0u) { std::printf("  tile counter %u not reset\n", i); r.nu = 0xFFFFFFFFu; std::memset(tile_ctr.contents(), 0, 4096 * 4); break; }
                return r;
            };
            auto groups_match = [&](const Run& a, const Run& b, uint32_t n_slots) {
                for (uint32_t u = 0; u < n_slots; ++u) {
                    const uint32_t* ga = reinterpret_cast<const uint32_t*>(a.groups.data() + u * 40);
                    const uint32_t* gb = reinterpret_cast<const uint32_t*>(b.groups.data() + u * 40);
                    if (ga[1] != gb[1]) return false;
                    if (ga[1] == 0u) continue;
                    if (ga[0] != gb[0]) return false;
                    for (uint32_t i = 0; i < ga[1]; ++i) if (ga[2 + i] != gb[2 + i]) return false;
                }
                return true;
            };

            for (uint32_t M = 1; M <= 8; ++M) {
                const uint32_t n_slots = M * TK;
                std::vector<float> ringL(ring0), ringN(ring0);
                Run L = run(0, M, 0, pos0, ringL, 0, 0, 0);
                Run N = run(1, M, 0, pos0, ringN, 17, 25, 0);
                uint32_t nu_ref = 0;
                for (uint32_t u = 0; u < n_slots; ++u) nu_ref += reinterpret_cast<const uint32_t*>(L.groups.data() + u * 40)[1] != 0u ? 1u : 0u;
                bool ok = groups_match(L, N, n_slots) && N.nu == nu_ref;
                ok &= bits_eq(L.out.data(), N.out.data(), L.out.size() * 4) && bits_eq(L.ring.data(), N.ring.data(), L.ring.size() * 4);
                // every F variant (and the bucketed layout) == legacy
                for (uint32_t Fg : {0u, 1u, 17u}) for (uint32_t Fd : {0u, 1u, 8u, 9u, 25u}) {
                    if (Fg == 17u && Fd == 25u) continue;
                    if ((Fg != 17u && Fd != 25u) && !(Fg == 0u && Fd == 0u)) continue;   // one-factor sweeps + all-off
                    std::vector<float> rv(ring0);
                    Run V = run(1, M, 0, pos0, rv, Fg, Fd, 0);
                    ok &= bits_eq(L.out.data(), V.out.data(), L.out.size() * 4) && bits_eq(L.ring.data(), V.ring.data(), L.ring.size() * 4);
                }
                {
                    std::vector<float> rv(ring0);
                    Run B = run(2, M, 0, pos0, rv, 17, 25, 0);
                    ok &= B.nu == nu_ref && bits_eq(L.out.data(), B.out.data(), L.out.size() * 4) &&
                          bits_eq(L.ring.data(), B.ring.data(), L.ring.size() * 4);
                }
                // plain moev down (xin path) + reduce == legacy down_fr, for F = 0 / 1 / 17 and the bucketed layout
                plain_dn = true;
                for (uint32_t Fd : {0u, 1u, 25u}) for (int kd : {1, 2}) {
                    if (kd == 2 && Fd != 25u) continue;
                    std::vector<float> rv(ring0);
                    Run P = run(kd, M, 0, pos0, rv, 17, Fd, 0);
                    const bool pe = bits_eq(L.out.data(), P.out.data(), L.out.size() * 4) &&
                                    bits_eq(L.ring.data(), P.ring.data(), L.ring.size() * 4);
                    if (!pe) std::printf("  moev %s plain down F=%u kind=%d M=%u: != down_fr\n", fname, Fd, kd, M);
                    ok &= pe;
                }
                plain_dn = false;
                // batch invariance: M rows == M one-row launches (new path; MXFP8 also W = 1)
                for (uint32_t W : {0u, 1u}) {
                    if (W == 1u && !mx) continue;
                    std::vector<float> rb(ring0), rs(ring0);
                    Run Bm = run(1, M, 0, pos0, rb, 17, 25, W);
                    std::vector<float> outS(size_t(M) * Dm);
                    for (uint32_t t = 0; t < M; ++t) {
                        Run S = run(1, 1, t, pos0 + t, rs, 17, 25, W);
                        std::memcpy(&outS[size_t(t) * Dm], S.out.data(), Dm * 4);
                    }
                    bool inv = bits_eq(Bm.out.data(), outS.data(), outS.size() * 4) && bits_eq(Bm.ring.data(), rs.data(), rs.size() * 4);
                    if (!inv) std::printf("  moev %s W=%u M=%u mis=%llu: M-row != M x 1-row\n", fname, W, M, (unsigned long long)uoff);
                    ok &= inv;
                    if (W == 1u || (M == 8u && uoff == 5u)) {
                        // FP64 reference for the M rows
                        const uint8_t* gwp = static_cast<const uint8_t*>(gw.contents()) + uoff;
                        const uint8_t* gsp = static_cast<const uint8_t*>(gs.contents()) + uoff;
                        const uint8_t* uwp = static_cast<const uint8_t*>(uw.contents()) + uoff;
                        const uint8_t* usp = static_cast<const uint8_t*>(us.contents()) + uoff;
                        const uint8_t* dwp = static_cast<const uint8_t*>(dw.contents()) + uoff;
                        const uint8_t* dsp = static_cast<const uint8_t*>(ds.contents()) + uoff;
                        auto wv = [&](const uint8_t* w, const uint8_t* s, size_t idx) {
                            if (mx) return e4m3fn_to_f64(w[idx]) * ue8m0_to_f64(s[idx / 32]);
                            uint8_t b = w[idx >> 1];
                            return kE2M1[(idx & 1) ? (b >> 4) : (b & 15)] * e4m3fn_to_f64(s[idx / 16]);
                        };
                        auto ws2v = [&](uint32_t e) {
                            if (mx) return 1.0;
                            float v; std::memcpy(&v, static_cast<uint8_t*>(ws2.contents()) + uoff + e * 4, 4); return double(v);
                        };
                        std::vector<double> ring(ring0.begin(), ring0.end()), ref(size_t(M) * Dm);
                        for (uint32_t t = 0; t < M; ++t) {
                            std::vector<double> sc(E), bz(E);
                            for (uint32_t e = 0; e < E; ++e) { sc[e] = sigmoid_f64(logits[size_t(t) * E + e]); bz[e] = sc[e] + bias[e]; }
                            std::vector<uint32_t> idv; std::vector<bool> used(E, false);
                            for (uint32_t k = 0; k < TK; ++k) {
                                int best = -1;
                                for (uint32_t e = 0; e < E; ++e) if (!used[e] && (best < 0 || bz[e] > bz[best])) best = int(e);
                                used[best] = true; idv.push_back(uint32_t(best));
                            }
                            double ssum = 0; for (uint32_t e : idv) ssum += sc[e];
                            std::vector<double> mo(Dm, 0.0);
                            for (uint32_t e : idv) {
                                double rw = sc[e] / (ssum + 1e-20) * 8.0;
                                std::vector<double> a(I);
                                for (uint32_t rr = 0; rr < I; ++rr) {
                                    double g = 0, u = 0;
                                    for (uint32_t k = 0; k < Dm; ++k) {
                                        size_t wi = (size_t(e) * I + rr) * Dm + k;
                                        double x = h[size_t(t) * Dm + k];
                                        g += wv(gwp, gsp, wi) * x;
                                        u += wv(uwp, usp, wi) * x;
                                    }
                                    g *= ws2v(e); u *= ws2v(e);
                                    a[rr] = std::tanh(g / 4.0) * 4.0 * sigmoid_f64(g) * std::tanh(u / 25.0) * 25.0;
                                }
                                for (uint32_t c = 0; c < Dm; ++c) {
                                    double acc = 0;
                                    for (uint32_t rr = 0; rr < I; ++rr) acc += wv(dwp, dsp, (size_t(e) * Dm + c) * I + rr) * a[rr];
                                    mo[c] += acc * ws2v(e) * rw;
                                }
                            }
                            for (uint32_t c = 0; c < Dm; ++c) {
                                uint16_t wb[4]; std::memcpy(wb, static_cast<uint8_t*>(msw.contents()) + size_t(c) * 8, 8);
                                double u0 = ring[size_t((pos0 + t - 3) & (cap - 1)) * Dm + c];
                                double u1 = ring[size_t((pos0 + t - 2) & (cap - 1)) * Dm + c];
                                double u2 = ring[size_t((pos0 + t - 1) & (cap - 1)) * Dm + c];
                                double v = (bf16_to_f64(wb[0]) * u0 + bf16_to_f64(wb[1]) * u1 + bf16_to_f64(wb[2]) * u2
                                          + bf16_to_f64(wb[3]) * mo[c] + mo[c]) / std::sqrt(5.0);
                                ref[size_t(t) * Dm + c] = v + res[size_t(t) * Dm + c];
                                ring[size_t((pos0 + t) & (cap - 1)) * Dm + c] = mo[c];
                            }
                        }
                        double scale = 0; for (double v : ref) scale = std::max(scale, std::abs(v));
                        double err = max_abs_diff(Bm.out.data(), ref.data(), ref.size());
                        bool acc_ok = err <= 2e-3 * std::max(1.0, scale);
                        std::printf("  moev %s W=%u M=%u mis=%-2llu vs fp64: max_err=%.3e (|ref|max %.2f) -> %s\n", fname, W, M,
                                    (unsigned long long)uoff, err, scale, acc_ok ? "PASS" : "FAIL");
                        ok &= acc_ok;
                    }
                }
                if (!ok) std::printf("  moev %s M=%u mis=%llu: FAIL\n", fname, M, (unsigned long long)uoff);
                note(ok);
            }
        }
    }
    std::printf("  moev: %d/%d (format, misalignment, M) cases bit-exact vs legacy + batch-invariant -> %s\n",
                n_checks - n_fail, n_checks, n_fail == 0 ? "PASS" : "FAIL");
    return all_ok;
}

static bool g_tail_quick = false;

namespace tailcoh {

struct Noise {
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso = nil;
    id<MTLBuffer> a = nil;
    id<MTLBuffer> b = nil;
    uint32_t n4 = 0;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> launches{0};
    std::thread th;

    bool start(MetalContext& ctx) {
        id<MTLDevice> dev = ctx.device();
        NSString* src =
            @"#include <metal_stdlib>\n"
             "using namespace metal;\n"
             "kernel void tail_noise_stream(device const float4* a [[buffer(0)]], device float4* b [[buffer(1)]],\n"
             "    constant uint& n [[buffer(2)]], constant uint& salt [[buffer(3)]],\n"
             "    uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {\n"
             "  uint start = (gid + salt * 977u) % gsz;\n"
             "  for (uint i = start; i < n; i += gsz) {\n"
             "    float4 v = a[i];\n"
             "    b[i] = fma(v, float4(1.0001f), float4(float(salt & 7u)));\n"
             "  }\n"
             "}\n";
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) return false;
        id<MTLFunction> fn = [lib newFunctionWithName:@"tail_noise_stream"];
        pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) return false;
        queue = [dev newCommandQueue];
        n4 = 4u << 20; // 4M float4 = 64 MB per buffer
        a = [dev newBufferWithLength:size_t(n4) * 16 options:MTLResourceStorageModePrivate];
        b = [dev newBufferWithLength:size_t(n4) * 16 options:MTLResourceStorageModePrivate];
        if (!queue || !a || !b) return false;
        th = std::thread([this] { loop(); });
        return true;
    }
    void loop() {
        dispatch_semaphore_t sem = dispatch_semaphore_create(3);
        std::mt19937 r(99);
        uint32_t salt = 1;
        while (!stop.load()) {
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:a offset:0 atIndex:0];
                [enc setBuffer:b offset:0 atIndex:1];
                uint32_t n = n4, s = salt++;
                [enc setBytes:&n length:4 atIndex:2];
                [enc setBytes:&s length:4 atIndex:3];
                uint32_t tpg = 64u << (r() % 4u);     // 64..512 threads
                uint32_t ntg = 32u + r() % 4096u;     // varying occupancy
                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                [enc endEncoding];
                [cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(sem); }];
                [cb commit];
                launches.fetch_add(1);
            }
        }
        for (int i = 0; i < 3; ++i) dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);  // drain in-flight CBs
        for (int i = 0; i < 3; ++i) dispatch_semaphore_signal(sem);  // libdispatch traps if disposed below its initial value
    }
    void finish() {
        stop = true;
        if (th.joinable()) th.join();
    }
};

struct Stats {
    uint64_t launches = 0;
    uint64_t checked = 0;     // launches whose results were verified
    uint64_t mismatches = 0;  // launches with any bitwise mismatch
    uint64_t ctr_bad = 0;     // launches after which a counter was non-zero
    uint64_t cb_err = 0;
    int printed = 0;
};

template <typename Fn>
bool launch(MetalContext& ctx, Stats& st, Fn&& fn) {
    bool ok = true;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        fn(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            ok = false;
            ++st.cb_err;
        }
    }
    ++st.launches;
    return ok;
}

// number of differing elements of size esz; first = index of first difference
size_t ndiff(const void* a, const void* b, size_t n_elem, size_t esz, size_t* first) {
    if (std::memcmp(a, b, n_elem * esz) == 0) return 0;
    const uint8_t* pa = static_cast<const uint8_t*>(a);
    const uint8_t* pb = static_cast<const uint8_t*>(b);
    size_t bad = 0;
    *first = SIZE_MAX;
    for (size_t i = 0; i < n_elem; ++i) {
        if (std::memcmp(pa + i * esz, pb + i * esz, esz) != 0) {
            if (bad == 0) *first = i;
            ++bad;
        }
    }
    return bad;
}

// compares got vs exp; prints a precise report for the first few mismatches. Returns true if equal.
bool cmp(Stats& st, const std::string& where, const char* what, const void* got, const void* exp, size_t n_elem,
         size_t esz) {
    size_t first = 0;
    size_t bad = ndiff(got, exp, n_elem, esz, &first);
    if (bad == 0) return true;
    if (st.printed < 40) {
        ++st.printed;
        uint32_t g = 0, e = 0;
        std::memcpy(&g, static_cast<const uint8_t*>(got) + first * esz, esz);
        std::memcpy(&e, static_cast<const uint8_t*>(exp) + first * esz, esz);
        if (esz == 4) {
            float gf, ef;
            std::memcpy(&gf, &g, 4);
            std::memcpy(&ef, &e, 4);
            std::printf("    MISMATCH %s: %s %zu/%zu differ, first idx %zu got %.9g (0x%08x) exp %.9g (0x%08x)\n",
                        where.c_str(), what, bad, n_elem, first, gf, g, ef, e);
        } else {
            std::printf("    MISMATCH %s: %s %zu/%zu differ, first idx %zu got 0x%x exp 0x%x\n",
                        where.c_str(), what, bad, n_elem, first, g, e);
        }
    }
    return false;
}

bool ctr_zero(Stats& st, const std::string& where, const MetalBuffer& b, size_t n) {
    uint32_t* p = static_cast<uint32_t*>(b.contents());
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0u) {
            if (st.printed < 40) {
                ++st.printed;
                std::printf("    COUNTER %s: ctr[%zu] = %u after launch (expected 0)\n", where.c_str(), i, p[i]);
            }
            ++st.ctr_bad;
            std::memset(p, 0, n * 4);  // keep later launches meaningful
            return false;
        }
    }
    return true;
}

struct XorShift {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
};

struct HostGroup {
    uint32_t e;
    uint32_t n;
    uint32_t slot[8];
};
static_assert(sizeof(HostGroup) == 40, "DecMoeGroup layout");

void print_stats(const char* name, const Stats& st) {
    std::printf("  %-44s launches=%llu verified=%llu mismatches=%llu ctr_nonzero=%llu cb_err=%llu -> %s\n", name,
                (unsigned long long)st.launches, (unsigned long long)st.checked, (unsigned long long)st.mismatches,
                (unsigned long long)st.ctr_bad, (unsigned long long)st.cb_err,
                (st.mismatches == 0 && st.ctr_bad == 0 && st.cb_err == 0) ? "PASS" : "FAIL");
}

} // namespace tailcoh

bool test_dec_tail_coherence(MetalContext& ctx) {
    using namespace tailcoh;
    const char* tq = std::getenv("INK_DEC_TAILQ");
    double scale = g_tail_quick ? 0.1 : 1.0;
    if (const char* s = std::getenv("INK_TAIL_STRESS")) scale = std::max(0.01, std::atof(s));
    auto iters = [&](int base) { return std::max(2, int(base * scale + 0.5)); };
    std::printf("\n=== Decode last-TG tail coherence stress (INK_DEC_TAILQ=%s, scale %.2f) ===\n",
                tq ? tq : "(unset)", scale);
    auto t_start = std::chrono::steady_clock::now();

    Noise noise;
    bool noise_on = noise.start(ctx);
    std::printf("  noise queue: %s\n", noise_on ? "streaming kernel running concurrently" : "FAILED TO START");

    std::mt19937 rng(1234);
    std::uniform_real_distribution<double> u_x(-1.5, 1.5);
    XorShift xr{0x9E3779B97F4A7C15ULL};
    const uint64_t uoff = 5; // unaligned weight offsets like the real shards
    auto f32at = [](MetalBuffer& b, size_t i) -> float* { return static_cast<float*>(b.contents()) + i; };
    auto fill_f32 = [&](MetalBuffer& b, uint64_t off, size_t n, double sc, double base) {
        uint8_t* p = static_cast<uint8_t*>(b.contents()) + off;
        for (size_t i = 0; i < n; ++i) {
            float v = static_cast<float>(base + sc * u_x(rng));
            std::memcpy(p + i * 4, &v, 4);
        }
    };
    auto fill_bf16 = [&](MetalBuffer& b, uint64_t off, size_t n, double sc, double base) {
        uint8_t* p = static_cast<uint8_t*>(b.contents()) + off;
        for (size_t i = 0; i < n; ++i) {
            uint16_t v = f64_to_bf16(base + sc * u_x(rng));
            std::memcpy(p + i * 2, &v, 2);
        }
    };
    auto poison = [](void* p, size_t bytes) { std::memset(p, 0xFF, bytes); };  // NaN (f32/bf16/e4m3)

    bool all_ok = noise_on;
    uint64_t total_launches = 0;
    int injections_missed = 0;  // fault injections the checks failed to notice (must stay 0)

    // =========================================================================
    // 1. dec_route_plan_m{M} vs dec_bf16_router_m{M} + dec_moe_plan_f32
    // =========================================================================
    {
        Stats st;
        const uint32_t E = 128, K = 2304, TK = 8;
        const int ITER = iters(600);
        auto w = ctx.alloc_shared(uoff + size_t(E) * K * 2);
        fill_bf16(w, uoff, size_t(E) * K, 0.02, 0.0);
        auto bias = ctx.alloc_shared(uoff + E * 4);
        fill_f32(bias, uoff, E, 0.05, 0.0);
        auto x = ctx.alloc_shared(8ULL * K * 4);
        auto lgA = ctx.alloc_shared(8ULL * E * 4), lgB = ctx.alloc_shared(8ULL * E * 4);
        auto idA = ctx.alloc_shared(64 * 4), idB = ctx.alloc_shared(64 * 4);
        auto wtA = ctx.alloc_shared(64 * 4), wtB = ctx.alloc_shared(64 * 4);
        auto grA = ctx.alloc_shared(64 * 40), grB = ctx.alloc_shared(64 * 40);
        auto ctr = ctx.alloc_shared(16);
        std::memset(ctr.contents(), 0, 16);
        auto ctl = ctx.alloc_shared(32 * 4);
        InkGemvParams rp{uoff, 0, 0, K, E, 0, 1.0f};
        const uint64_t boff = uoff;
        const char* vname[3] = {"random rows", "all rows identical", "row pairs identical"};
        for (int variant = 0; variant < 3; ++variant) {
            fill_f32(x, 0, 8ULL * K, 1.0, 0.0);
            float* xp = f32at(x, 0);
            for (uint32_t t = 1; t < 8; ++t) {
                if (variant == 1) std::memcpy(xp + size_t(t) * K, xp, K * 4);
                if (variant == 2 && (t & 1u)) std::memcpy(xp + size_t(t) * K, xp + size_t(t - 1) * K, K * 4);
            }
            for (uint32_t M = 1; M <= 8; ++M) {
                InkMoeParams mp{};
                mp.num_experts = E; mp.top_k = TK; mp.M = M; mp.route_scale = 8.0f;
                const std::string ms = std::to_string(M);
                // oracle: router GEMV -> plan (separate dispatches, no tail hand-off)
                poison(lgB.contents(), 8ULL * E * 4); poison(idB.contents(), 256); poison(wtB.contents(), 256);
                std::memset(grB.contents(), 0xA5, 64 * 40);
                launch(ctx, st, [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:ctx.pipeline("dec_bf16_router_m" + ms + "_f32")];
                    [enc setBuffer:w.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:x.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:lgB.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc setBytes:&M length:sizeof(M) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setComputePipelineState:ctx.pipeline("dec_moe_plan_f32")];
                    [enc setBuffer:lgB.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:bias.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:idB.mtl_buffer() offset:0 atIndex:2];
                    [enc setBuffer:wtB.mtl_buffer() offset:0 atIndex:3];
                    [enc setBuffer:grB.mtl_buffer() offset:0 atIndex:4];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc setBytes:&boff length:sizeof(boff) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                uint32_t n_unique = 0;
                for (uint32_t u = 0; u < M * TK; ++u)
                    n_unique += (reinterpret_cast<const HostGroup*>(grB.contents())[u].n != 0u) ? 1u : 0u;
                if (M == 8)
                    std::printf("  route_plan inputs '%s': M=8 -> %u distinct experts for 64 slots\n", vname[variant], n_unique);
                // one fused launch from poisoned outputs, bitwise vs the oracle; true if clean.
                // kind 0: dec_route_plan_m (legacy grouping), 1: dec_route_plan_nu_m (V4 expert layout + bias
                // prefetch, O(1) grouping, ctl[24]), 2: dec_route_plan_nus_m (scalar layout, O(1) grouping)
                static const char* kpre[3] = {"dec_route_plan_m", "dec_route_plan_nu_m", "dec_route_plan_nus_m"};
                int kind = 0;
                auto one = [&](Stats& s, const std::string& where) {
                    poison(lgA.contents(), 8ULL * E * 4); poison(idA.contents(), 256); poison(wtA.contents(), 256);
                    std::memset(grA.contents(), 0xA5, 64 * 40);
                    std::memset(ctl.contents(), 0xA5, 32 * 4);
                    launch(ctx, s, [&](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:ctx.pipeline(kpre[kind] + ms + "_f32")];
                        [enc setBuffer:ctl.mtl_buffer() offset:0 atIndex:12];
                        [enc setBuffer:w.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:x.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:lgA.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                        [enc setBytes:&M length:sizeof(M) atIndex:4];
                        [enc setBuffer:bias.mtl_buffer() offset:0 atIndex:5];
                        [enc setBuffer:idA.mtl_buffer() offset:0 atIndex:6];
                        [enc setBuffer:wtA.mtl_buffer() offset:0 atIndex:7];
                        [enc setBuffer:grA.mtl_buffer() offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc setBytes:&boff length:sizeof(boff) atIndex:10];
                        [enc setBuffer:ctr.mtl_buffer() offset:0 atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake((E + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    bool ok = cmp(s, where, "logits", lgA.contents(), lgB.contents(), size_t(M) * E, 4);
                    ok &= cmp(s, where, "top_ids", idA.contents(), idB.contents(), size_t(M) * TK, 4);
                    ok &= cmp(s, where, "top_weights", wtA.contents(), wtB.contents(), size_t(M) * TK, 4);
                    ok &= cmp(s, where, "groups", grA.contents(), grB.contents(), size_t(M) * TK * 10, 4);
                    if (kind != 0) ok &= cmp(s, where, "ctl[24] #distinct", static_cast<uint32_t*>(ctl.contents()) + 24,
                                             &n_unique, 1, 4);
                    ++s.checked;
                    return ok;
                };
                for (kind = 0; kind < 3; ++kind) {
                    for (int it = 0; it < ITER; ++it) {
                        std::string where = std::string(kpre[kind]) + ms + " [" + vname[variant] + "] it=" + std::to_string(it);
                        bool ok = one(st, where);
                        ok &= ctr_zero(st, where, ctr, 4);
                        if (!ok) ++st.mismatches;
                    }
                }
                kind = 1;   // fault injection below on the default (V4) plan
                if (variant == 0 && M == 8) {
                    // sensitivity checks. pre-set n_tg: no TG sees itself last -> tail skipped (must be detected);
                    // pre-set 1: the tail runs one arrival early (racy, informational only)
                    for (uint32_t pre : {(E + 7) / 8, 1u}) {
                        Stats inj; inj.printed = 1000;
                        static_cast<uint32_t*>(ctr.contents())[0] = pre;
                        bool data_ok = one(inj, "inject");
                        bool ctr_ok = ctr_zero(inj, "inject", ctr, 4);
                        std::printf("  fault injection dec_route_plan_nu_m8 (ctr pre-set %u, %s): data mismatch %s, counter non-zero %s\n",
                                    pre, pre == 1u ? "early tail, informational" : "skipped tail, must detect",
                                    data_ok ? "NOT detected" : "detected", ctr_ok ? "no" : "yes");
                        if (pre != 1u) injections_missed += data_ok ? 1 : 0;
                    }
                }
            }
        }
        print_stats("dec_route_plan{,_nu,_nus}_m{1..8} vs router+plan", st);
        all_ok &= (st.mismatches == 0 && st.ctr_bad == 0 && st.cb_err == 0);
        total_launches += st.launches;
    }

    // =========================================================================
    // 1b. fused route plans (spec §6.6) vs separate dispatches without a hand-off:
    //   dec_route_plan_rms_m{M}  vs dec_rmsnorm_f32 -> dec_bf16_router_m{M} -> dec_moe_plan_nu_f32
    //   dec_ar_route_plan_s{NS}  vs dec_attn_res_norm_1k_s{NS} -> dec_bf16_router_m{M} -> dec_moe_plan_nu_f32
    //   (grid (G, M), G = 4 / 8 / 16: the counter target is G * M)
    // =========================================================================
    {
        Stats st_r, st_a;
        const uint32_t E = 128, K = 2304, TK = 8;
        const int ITER = iters(250);
        auto w = ctx.alloc_shared(uoff + size_t(E) * K * 2);
        fill_bf16(w, uoff, size_t(E) * K, 0.02, 0.0);
        auto bias = ctx.alloc_shared(uoff + E * 4);
        fill_f32(bias, uoff, E, 0.05, 0.0);
        auto nw = ctx.alloc_shared(uoff + size_t(K) * 2);
        fill_bf16(nw, uoff, K, 0.3, 0.9);
        auto qw = ctx.alloc_shared(uoff + size_t(K) * 4);
        fill_f32(qw, uoff, K, 0.5, 0.0);
        auto x = ctx.alloc_shared(8ULL * K * 4);
        auto stb = ctx.alloc_shared(4ULL * 8 * K * 4);
        fill_f32(stb, 0, 4ULL * 8 * K, 1.0, 0.0);
        auto hnA = ctx.alloc_shared(8ULL * K * 4), hnB = ctx.alloc_shared(8ULL * K * 4);
        auto lgA = ctx.alloc_shared(8ULL * E * 4), lgB = ctx.alloc_shared(8ULL * E * 4);
        auto idA = ctx.alloc_shared(64 * 4), idB = ctx.alloc_shared(64 * 4);
        auto wtA = ctx.alloc_shared(64 * 4), wtB = ctx.alloc_shared(64 * 4);
        auto grA = ctx.alloc_shared(64 * 40), grB = ctx.alloc_shared(64 * 40);
        auto ctlA = ctx.alloc_shared(32 * 4), ctlB = ctx.alloc_shared(32 * 4);
        auto ctr = ctx.alloc_shared(16);
        std::memset(ctr.contents(), 0, 16);
        const InkGemvParams rp{uoff, 0, 0, K, E, 0, 1.0f};
        const uint64_t boff = uoff, nwoff = uoff;
        auto poison_out = [&](MetalBuffer& hn, MetalBuffer& lg, MetalBuffer& id, MetalBuffer& wt, MetalBuffer& gr, MetalBuffer& ctl) {
            poison(hn.contents(), 8ULL * K * 4); poison(lg.contents(), 8ULL * E * 4); poison(id.contents(), 256);
            poison(wt.contents(), 256); std::memset(gr.contents(), 0xA5, 64 * 40); std::memset(ctl.contents(), 0xA5, 128);
        };
        auto arp_for = [&](uint32_t ns, uint32_t M) {
            InkAttnResParams p{};
            p.q_offset = uoff; p.M = M; p.D = K; p.n_states = ns; p.n_queries = 1; p.eps = 1e-6f; p.q_stride_elems = K;
            for (uint32_t s = 0; s + 1 < ns; ++s) p.state_addrs[s] = stb.gpu_address() + uint64_t(s) * 8 * K * 4;
            p.state_addrs[ns - 1] = x.gpu_address();
            return p;
        };
        // oracle: (rmsnorm | AttnRes-norm) -> router -> plan_nu, separate dispatches (B buffers)
        auto oracle = [&](Stats& s, bool ar, uint32_t ns, uint32_t M) {
            InkMoeParams mp{};
            mp.num_experts = E; mp.top_k = TK; mp.M = M; mp.route_scale = 8.0f;
            const InkRmsNormParams np{nwoff, M, K, 1e-6f, 1, 0, 0};
            const InkAttnResParams ap = arp_for(ar ? ns : 1u, M);
            poison_out(hnB, lgB, idB, wtB, grB, ctlB);
            launch(ctx, s, [&](id<MTLComputeCommandEncoder> enc) {
                if (ar) {
                    [enc useResource:stb.mtl_buffer() usage:MTLResourceUsageRead];
                    [enc useResource:x.mtl_buffer() usage:MTLResourceUsageRead];
                    [enc setComputePipelineState:ctx.pipeline("dec_attn_res_norm_1k_s" + std::to_string(ns) + "_f32")];
                    [enc setBuffer:qw.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:nw.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:hnB.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc setBytes:&nwoff length:sizeof(nwoff) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pipeline("dec_rmsnorm_f32")];
                    [enc setBuffer:x.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:nw.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:hnB.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:ctx.pipeline("dec_bf16_router_m" + std::to_string(M) + "_f32")];
                [enc setBuffer:w.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:hnB.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:lgB.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc setBytes:&M length:sizeof(M) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:ctx.pipeline("dec_moe_plan_nu_f32")];
                [enc setBuffer:lgB.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:bias.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:idB.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:wtB.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:grB.mtl_buffer() offset:0 atIndex:4];
                [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc setBytes:&boff length:sizeof(boff) atIndex:6];
                [enc setBuffer:ctlB.mtl_buffer() offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
        };
        // one fused launch (A buffers) from poisoned outputs, bitwise vs the oracle; true if clean
        auto one = [&](Stats& s, const std::string& where, bool ar, uint32_t ns, uint32_t G, uint32_t M) {
            InkMoeParams mp{};
            mp.num_experts = E; mp.top_k = TK; mp.M = M; mp.route_scale = 8.0f;
            const InkRmsNormParams np{nwoff, M, K, 1e-6f, 1, 0, 0};
            const InkAttnResParams ap = arp_for(ar ? ns : 1u, M);
            poison_out(hnA, lgA, idA, wtA, grA, ctlA);
            launch(ctx, s, [&](id<MTLComputeCommandEncoder> enc) {
                if (ar) {
                    [enc useResource:stb.mtl_buffer() usage:MTLResourceUsageRead];
                    [enc useResource:x.mtl_buffer() usage:MTLResourceUsageRead];
                    [enc setComputePipelineState:ctx.pipeline("dec_ar_route_plan_s" + std::to_string(ns) + "_f32")];
                    [enc setBuffer:w.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:qw.mtl_buffer() offset:0 atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc setBuffer:nw.mtl_buffer() offset:0 atIndex:3];
                    [enc setBytes:&nwoff length:sizeof(nwoff) atIndex:4];
                    [enc setBuffer:hnA.mtl_buffer() offset:0 atIndex:5];
                    [enc setBuffer:lgA.mtl_buffer() offset:0 atIndex:6];
                    [enc setBuffer:bias.mtl_buffer() offset:0 atIndex:7];
                    [enc setBuffer:idA.mtl_buffer() offset:0 atIndex:8];
                    [enc setBuffer:wtA.mtl_buffer() offset:0 atIndex:9];
                    [enc setBuffer:grA.mtl_buffer() offset:0 atIndex:10];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                    [enc setBytes:&boff length:sizeof(boff) atIndex:12];
                    [enc setBuffer:ctr.mtl_buffer() offset:0 atIndex:13];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:14];
                    [enc setBuffer:ctlA.mtl_buffer() offset:0 atIndex:15];
                    [enc dispatchThreadgroups:MTLSizeMake(G, M, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pipeline("dec_route_plan_rms_m" + std::to_string(M) + "_f32")];
                    [enc setBuffer:w.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:x.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:lgA.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc setBytes:&M length:sizeof(M) atIndex:4];
                    [enc setBuffer:bias.mtl_buffer() offset:0 atIndex:5];
                    [enc setBuffer:idA.mtl_buffer() offset:0 atIndex:6];
                    [enc setBuffer:wtA.mtl_buffer() offset:0 atIndex:7];
                    [enc setBuffer:grA.mtl_buffer() offset:0 atIndex:8];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                    [enc setBytes:&boff length:sizeof(boff) atIndex:10];
                    [enc setBuffer:ctr.mtl_buffer() offset:0 atIndex:11];
                    [enc setBuffer:ctlA.mtl_buffer() offset:0 atIndex:12];
                    [enc setBuffer:nw.mtl_buffer() offset:0 atIndex:13];
                    [enc setBytes:&np length:sizeof(np) atIndex:14];
                    [enc setBuffer:hnA.mtl_buffer() offset:0 atIndex:15];
                    [enc dispatchThreadgroups:MTLSizeMake(E / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            });
            bool ok = cmp(s, where, "h_norm", hnA.contents(), hnB.contents(), size_t(M) * K, 4);
            ok &= cmp(s, where, "logits", lgA.contents(), lgB.contents(), size_t(M) * E, 4);
            ok &= cmp(s, where, "top_ids", idA.contents(), idB.contents(), size_t(M) * TK, 4);
            ok &= cmp(s, where, "top_weights", wtA.contents(), wtB.contents(), size_t(M) * TK, 4);
            ok &= cmp(s, where, "groups", grA.contents(), grB.contents(), size_t(M) * TK * 10, 4);
            ok &= cmp(s, where, "ctl[24] #distinct", static_cast<uint32_t*>(ctlA.contents()) + 24,
                      static_cast<uint32_t*>(ctlB.contents()) + 24, 1, 4);
            ++s.checked;
            return ok;
        };
        for (int variant = 0; variant < 2; ++variant) {   // random rows / all rows identical (8 distinct experts)
            fill_f32(x, 0, 8ULL * K, 1.0, 0.0);
            if (variant == 1)
                for (uint32_t t = 1; t < 8; ++t) std::memcpy(f32at(x, size_t(t) * K), f32at(x, 0), K * 4);
            for (uint32_t M = 1; M <= 8; ++M) {
                const std::string vm = std::string(variant ? " [identical rows]" : " [random rows]") + " M=" + std::to_string(M);
                oracle(st_r, false, 0, M);
                for (int it = 0; it < ITER; ++it) {
                    const std::string where = "dec_route_plan_rms" + vm + " it=" + std::to_string(it);
                    bool ok = one(st_r, where, false, 0, 0, M);
                    ok &= ctr_zero(st_r, where, ctr, 4);
                    if (!ok) ++st_r.mismatches;
                }
                for (uint32_t ns : {2u, 5u}) {
                    oracle(st_a, true, ns, M);
                    for (uint32_t G : {4u, 8u, 16u}) {
                        for (int it = 0; it < ITER / 3; ++it) {
                            const std::string where = "dec_ar_route_plan_s" + std::to_string(ns) + " G=" + std::to_string(G) + vm +
                                                      " it=" + std::to_string(it);
                            bool ok = one(st_a, where, true, ns, G, M);
                            ok &= ctr_zero(st_a, where, ctr, 4);
                            if (!ok) ++st_a.mismatches;
                        }
                    }
                    if (variant == 0 && M == 8 && ns == 5) {
                        // pre-set the counter to its target: no TG sees itself last -> plan skipped (must be detected)
                        for (int k = 0; k < 2; ++k) {
                            Stats inj; inj.printed = 1000;
                            const bool ar = k == 1;
                            if (!ar) oracle(inj, false, 0, M); else oracle(inj, true, ns, M);
                            static_cast<uint32_t*>(ctr.contents())[0] = ar ? 8u * M : E / 8;
                            const bool data_ok = one(inj, "inject", ar, ns, 8, M);
                            const bool ctr_ok = ctr_zero(inj, "inject", ctr, 4);
                            std::printf("  fault injection %s (ctr pre-set to target, skipped plan, must detect): data mismatch %s, counter non-zero %s\n",
                                        ar ? "dec_ar_route_plan_s5 G=8 M=8" : "dec_route_plan_rms_m8",
                                        data_ok ? "NOT detected" : "detected", ctr_ok ? "no" : "yes");
                            injections_missed += data_ok ? 1 : 0;
                        }
                    }
                }
            }
        }
        print_stats("dec_route_plan_rms_m{1..8} vs rmsnorm+router+plan", st_r);
        print_stats("dec_ar_route_plan_s{2,5} (G 4/8/16) vs chain", st_a);
        all_ok &= (st_r.mismatches == 0 && st_r.ctr_bad == 0 && st_r.cb_err == 0);
        all_ok &= (st_a.mismatches == 0 && st_a.ctr_bad == 0 && st_a.cb_err == 0);
        total_launches += st_r.launches + st_a.launches;
    }

    // =========================================================================
    // 2. dec_moe_{nvfp4,mxfp8}_down_fr_t{M} vs down_t{M} + dec_moe_reduce_sconv_f32
    // =========================================================================
    {
        Stats st;
        const uint32_t D = 2304, I = 512, E = 64, TK = 8, cap = 16, ring_pos = 14; // ring writes wrap
        const int ITER = iters(450);
        auto act = ctx.alloc_shared(64ULL * I * 4);
        fill_f32(act, 0, 64ULL * I, 1.0, 0.0);
        auto topw = ctx.alloc_shared(64 * 4);
        fill_f32(topw, 0, 64, 0.45, 0.55);
        auto msw = ctx.alloc_shared(uoff + size_t(D) * 8);
        fill_bf16(msw, uoff, size_t(D) * 4, 0.5, 0.0);
        auto res = ctx.alloc_shared(8ULL * D * 4);
        fill_f32(res, 0, 8ULL * D, 1.0, 0.0);
        std::vector<float> ring0(size_t(cap) * D);
        for (auto& v : ring0) v = static_cast<float>(u_x(rng));
        auto eoA = ctx.alloc_shared(64ULL * D * 4), eoB = ctx.alloc_shared(64ULL * D * 4);
        auto outA = ctx.alloc_shared(8ULL * D * 4), outB = ctx.alloc_shared(8ULL * D * 4);
        auto ringA = ctx.alloc_shared(ring0.size() * 4), ringB = ctx.alloc_shared(ring0.size() * 4);
        auto grp = ctx.alloc_shared(64 * 40);
        auto tctr = ctx.alloc_shared(4096 * 4);
        std::memset(tctr.contents(), 0, 4096 * 4);
        auto ws2 = ctx.alloc_shared(uoff + E * 4);
        for (uint32_t e = 0; e < E; ++e) {
            float v = static_cast<float>(1e-3 * (1.0 + 0.1 * (e % 10)));
            std::memcpy(static_cast<uint8_t*>(ws2.contents()) + uoff + e * 4, &v, 4);
        }
        for (int fmt = 0; fmt < 2; ++fmt) {
            const bool mx = (fmt == 1);
            const size_t w_bytes = mx ? size_t(E) * D * I : size_t(E) * D * I / 2;
            const size_t s_bytes = mx ? size_t(E) * D * I / 32 : size_t(E) * D * I / 16;
            auto dw = ctx.alloc_shared(uoff + w_bytes), ds = ctx.alloc_shared(uoff + s_bytes);
            {
                uint8_t* p = static_cast<uint8_t*>(dw.contents()) + uoff;
                for (size_t i = 0; i < w_bytes; i += 8) {
                    uint64_t r = xr.next();
                    for (size_t j = 0; j < 8 && i + j < w_bytes; ++j) {
                        uint8_t bt = static_cast<uint8_t>(r >> (8 * j));
                        if (mx && (bt & 0x7Fu) == 0x7Fu) bt ^= 1u; // no E4M3 NaN
                        p[i + j] = bt;
                    }
                }
                uint8_t* q = static_cast<uint8_t*>(ds.contents()) + uoff;
                for (size_t i = 0; i < s_bytes; ++i) {
                    uint64_t r = xr.next();
                    q[i] = mx ? static_cast<uint8_t>(110 + r % 5) : static_cast<uint8_t>(0x28 + r % 25);
                }
            }
            const char* fname = mx ? "mxfp8" : "nvfp4";
            for (uint32_t M : {1u, 4u, 8u}) {
                const uint32_t n_slots = M * TK;
                for (int routing = 0; routing < 3; ++routing) {
                    // ---- host-built plan (same layout/order as dec_moe_plan) ----
                    std::vector<uint32_t> slot_e(n_slots);
                    if (routing == 0) {          // all distinct
                        std::vector<uint32_t> perm(E);
                        std::iota(perm.begin(), perm.end(), 0u);
                        std::shuffle(perm.begin(), perm.end(), rng);
                        for (uint32_t s = 0; s < n_slots; ++s) slot_e[s] = perm[s];
                    } else if (routing == 1) {   // heavy sharing: every token -> the same 8 experts
                        std::vector<uint32_t> perm(E);
                        std::iota(perm.begin(), perm.end(), 0u);
                        std::shuffle(perm.begin(), perm.end(), rng);
                        for (uint32_t s = 0; s < n_slots; ++s) slot_e[s] = perm[s % TK];
                    } else {                     // partial sharing: 8 of a pool of 12 per token
                        std::vector<uint32_t> pool(12);
                        for (uint32_t i = 0; i < 12; ++i) pool[i] = (i * 5u + 3u) % E;
                        for (uint32_t t = 0; t < M; ++t) {
                            std::shuffle(pool.begin(), pool.end(), rng);
                            for (uint32_t k = 0; k < TK; ++k) slot_e[t * TK + k] = pool[k];
                        }
                    }
                    std::vector<HostGroup> g(64);
                    std::memset(g.data(), 0, g.size() * sizeof(HostGroup));
                    uint32_t nu = 0;
                    for (uint32_t s = 0; s < n_slots; ++s) {
                        bool first = true;
                        for (uint32_t j = 0; j < s; ++j) if (slot_e[j] == slot_e[s]) { first = false; break; }
                        if (!first) continue;
                        HostGroup& hg = g[nu++];
                        hg.e = slot_e[s];
                        for (uint32_t j = s; j < n_slots; ++j) if (slot_e[j] == slot_e[s] && hg.n < 8) hg.slot[hg.n++] = j;
                    }
                    std::memcpy(grp.contents(), g.data(), 64 * 40);
                    const char* rname = routing == 0 ? "distinct" : (routing == 1 ? "shared" : "partial");

                    InkMoeParams mp{};
                    mp.down_w_off = uoff; mp.down_s_off = uoff; mp.down_ws2_off = uoff;
                    mp.hidden_dim = D; mp.inter_dim = I; mp.num_experts = E; mp.top_k = TK; mp.M = M;
                    InkSconvParams sp{uoff, M, D, 4, ring_pos, cap, 3u};
                    const std::string ts = "_t" + std::to_string(M) + "_f32";

                    // ---- oracle: split down -> reduce+sconv ----
                    std::memcpy(ringB.contents(), ring0.data(), ring0.size() * 4);
                    poison(eoB.contents(), 64ULL * D * 4);
                    poison(outB.contents(), 8ULL * D * 4);
                    launch(ctx, st, [&](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:ctx.pipeline(std::string("dec_moe_") + fname + "_down" + ts)];
                        [enc setBuffer:act.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:grp.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:topw.mtl_buffer() offset:0 atIndex:2];
                        [enc setBuffer:dw.mtl_buffer() offset:0 atIndex:3];
                        [enc setBuffer:ds.mtl_buffer() offset:0 atIndex:4];
                        if (!mx) {
                            [enc setBuffer:ws2.mtl_buffer() offset:0 atIndex:5];
                            [enc setBuffer:eoB.mtl_buffer() offset:0 atIndex:6];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        } else {
                            [enc setBuffer:eoB.mtl_buffer() offset:0 atIndex:5];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(D / 8, n_slots, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setComputePipelineState:ctx.pipeline("dec_moe_reduce_sconv_f32")];
                        [enc setBuffer:eoB.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:msw.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:ringB.mtl_buffer() offset:0 atIndex:2];
                        [enc setBuffer:outB.mtl_buffer() offset:0 atIndex:3];
                        [enc setBuffer:res.mtl_buffer() offset:0 atIndex:4];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    });
                    {
                        bool fin = true;
                        for (size_t i = 0; i < size_t(M) * D; ++i) fin &= std::isfinite(*f32at(outB, i));
                        if (!fin) {
                            std::printf("    oracle output not finite (%s M=%u %s)\n", fname, M, rname);
                            all_ok = false;
                        }
                    }

                    std::memcpy(ringA.contents(), ring0.data(), ring0.size() * 4);
                    auto one = [&](Stats& s, uint32_t nsg, const std::string& where) {
                        for (uint32_t t = 0; t < M; ++t)
                            poison(f32at(ringA, size_t((ring_pos + t) & (cap - 1)) * D), size_t(D) * 4);
                        poison(eoA.contents(), 64ULL * D * 4);
                        poison(outA.contents(), 8ULL * D * 4);
                        launch(ctx, s, [&](id<MTLComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:ctx.pipeline(std::string("dec_moe_") + fname + "_down_fr" + ts)];
                            [enc setBuffer:act.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:grp.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:topw.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:dw.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:ds.mtl_buffer() offset:0 atIndex:4];
                            [enc setBuffer:(mx ? ds.mtl_buffer() : ws2.mtl_buffer()) offset:0 atIndex:5];
                            [enc setBuffer:eoA.mtl_buffer() offset:0 atIndex:6];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                            [enc setBuffer:tctr.mtl_buffer() offset:0 atIndex:8];
                            [enc setBuffer:msw.mtl_buffer() offset:0 atIndex:9];
                            [enc setBuffer:ringA.mtl_buffer() offset:0 atIndex:10];
                            [enc setBuffer:outA.mtl_buffer() offset:0 atIndex:11];
                            [enc setBuffer:res.mtl_buffer() offset:0 atIndex:12];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:13];
                            [enc dispatchThreadgroups:MTLSizeMake(D / (4 * nsg), n_slots, 1)
                                threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
                        });
                        bool ok = cmp(s, where, "out", outA.contents(), outB.contents(), size_t(M) * D, 4);
                        ok &= cmp(s, where, "ring", ringA.contents(), ringB.contents(), ring0.size(), 4);
                        ok &= cmp(s, where, "expert_out", eoA.contents(), eoB.contents(), size_t(n_slots) * D, 4);
                        ++s.checked;
                        return ok;
                    };
                    for (int it = 0; it < ITER; ++it) {
                        const uint32_t nsg = (it & 1) ? 4u : 2u; // rows/TG never change a row's arithmetic
                        std::string where = std::string("dec_moe_") + fname + "_down_fr_t" + std::to_string(M) + " [" +
                                            rname + ", " + std::to_string(nu) + " groups, sg=" + std::to_string(nsg) +
                                            "] it=" + std::to_string(it);
                        bool ok = one(st, nsg, where);
                        ok &= ctr_zero(st, where, tctr, 4096);
                        if (!ok) ++st.mismatches;
                    }
                    if (M == 8 && routing == 0) {
                        // sensitivity checks (see route_plan): pre-set n_tg_in_tile (skipped tails) and 1 (early tails)
                        for (uint32_t pre : {n_slots, 1u}) {
                            Stats inj; inj.printed = 1000;
                            for (uint32_t i = 0; i < D / 8; ++i) static_cast<uint32_t*>(tctr.contents())[i] = pre;
                            bool data_ok = one(inj, 2, "inject");
                            bool ctr_ok = ctr_zero(inj, "inject", tctr, 4096);
                            std::printf("  fault injection dec_moe_%s_down_fr_t8 (ctrs pre-set %u, %s): data mismatch %s, counter non-zero %s\n",
                                        fname, pre, pre == 1u ? "early tail, informational" : "skipped tail, must detect",
                                        data_ok ? "NOT detected" : "detected", ctr_ok ? "no" : "yes");
                            if (pre != 1u) injections_missed += data_ok ? 1 : 0;
                        }
                    }
                }
            }
        }
        print_stats("dec_moe_{nvfp4,mxfp8}_down_fr vs down+reduce", st);
        all_ok &= (st.mismatches == 0 && st.ctr_bad == 0 && st.cb_err == 0);
        total_launches += st.launches;
    }

    // =========================================================================
    // 3. dec_attn_fused_f32: M-row launch vs M sequential M=1 launches + repeat-determinism
    // =========================================================================
    {
        Stats st_m, st_1, st_s;  // M-row launches / M=1 chain launches / serial-merge kernel vs default
        uint64_t s_hist[3] = {0, 0, 0};  // launches with S == 1, 2..31, >= 32
        const uint32_t nq = 24, nkv = 8, hd = 128, drel = 16, rext = 1024, kvd = nkv * hd, RC = 16, PT = 2048, NPAGE = 5;
        const int ITER = iters(150);
        auto fill = [&](size_t n, double sc) {
            auto b = ctx.alloc_shared(n * 4);
            fill_f32(b, 0, n, sc, 0.0);
            return b;
        };
        auto Q = fill(8ULL * nq * hd, 0.3), Rr = fill(8ULL * nq * drel, 0.5), sink = fill(8ULL * nq, 1.0),
             gate = fill(8ULL * nq * hd, 1.0), kraw = fill(8ULL * kvd, 1.0), vraw = fill(8ULL * kvd, 1.0),
             dynk = fill(8ULL * nkv * 4, 0.1), dynv = fill(8ULL * nkv * 4, 0.1);
        auto relb = ctx.alloc_shared(uoff + size_t(drel) * rext * 2);
        fill_bf16(relb, uoff, size_t(drel) * rext, 0.2, 0.0);
        auto qsb = ctx.alloc_shared(uoff + size_t(nq) * hd * 2);
        fill_bf16(qsb, uoff, size_t(nq) * hd, 0.1, 1.0);
        auto rsb = ctx.alloc_shared(uoff + size_t(nq) * drel * 2);
        fill_bf16(rsb, uoff, size_t(nq) * drel, 0.1, 1.0);
        auto ksw = ctx.alloc_shared(uoff + size_t(kvd) * 8), vsw = ctx.alloc_shared(uoff + size_t(kvd) * 8);
        fill_bf16(ksw, uoff, size_t(kvd) * 4, 0.4, 0.0);
        fill_bf16(vsw, uoff, size_t(kvd) * 4, 0.4, 0.0);
        auto kring = ctx.alloc_shared(size_t(RC) * kvd * 4), vring = ctx.alloc_shared(size_t(RC) * kvd * 4);
        auto splm = ctx.alloc_shared(8ULL * nq * 64 * 4), spll = ctx.alloc_shared(8ULL * nq * 64 * 4),
             splo = ctx.alloc_shared(8ULL * nq * 64 * hd * 4);
        auto outA = ctx.alloc_shared(8ULL * nq * hd * 4), outB = ctx.alloc_shared(8ULL * nq * hd * 4);
        auto actr = ctx.alloc_shared(256 * 4);
        std::memset(actr.contents(), 0, 256 * 4);

        for (int fp8 = 1; fp8 >= 0; --fp8) {
            const size_t esz = fp8 ? 1 : 2;
            const size_t row_bytes = size_t(kvd) * esz;  // one position, all kv heads
            const size_t cache_bytes = size_t(PT) * row_bytes;
            auto rand_cache = [&](MetalBuffer& b) {
                uint8_t* p = static_cast<uint8_t*>(b.contents());
                if (fp8) {
                    for (size_t i = 0; i < cache_bytes; i += 8) {
                        uint64_t r = xr.next();
                        for (int j = 0; j < 8; ++j) {
                            uint8_t bt = static_cast<uint8_t>(r >> (8 * j));
                            // sign | exp 4..7 | mant : |v| in [2^-3, 1.875], never NaN
                            p[i + j] = static_cast<uint8_t>((bt & 0x80u) | ((4u + ((bt >> 3) & 3u)) << 3) | (bt & 7u));
                        }
                    }
                } else {
                    for (size_t i = 0; i < cache_bytes; i += 2) {
                        uint64_t r = xr.next();
                        uint16_t v = static_cast<uint16_t>(((r & 1u) << 15) | ((124u + ((r >> 1) & 3u)) << 7) | ((r >> 3) & 0x7Fu));
                        std::memcpy(p + i, &v, 2);
                    }
                }
            };
            auto swa_k = ctx.alloc_shared(cache_bytes), swa_v = ctx.alloc_shared(cache_bytes);
            rand_cache(swa_k);
            rand_cache(swa_v);
            std::vector<MetalBuffer> kpg, vpg;
            for (uint32_t i = 0; i < NPAGE; ++i) {
                kpg.push_back(ctx.alloc_shared(cache_bytes));
                vpg.push_back(ctx.alloc_shared(cache_bytes));
                rand_cache(kpg.back());
                rand_cache(vpg.back());
            }
            auto ptab = ctx.alloc_shared(NPAGE * sizeof(KvPageEntryHost));
            for (uint32_t i = 0; i < NPAGE; ++i) {
                KvPageEntryHost pe{kpg[i].gpu_address(), vpg[i].gpu_address()};
                std::memcpy(static_cast<uint8_t*>(ptab.contents()) + i * sizeof(pe), &pe, sizeof(pe));
            }

            for (int global = 0; global <= 1; ++global) {
                fill_f32(kring, 0, size_t(RC) * kvd, 1.0, 0.0);
                fill_f32(vring, 0, size_t(RC) * kvd, 1.0, 0.0);
                // host pointer to the K or V cache row of position p
                auto row_ptr = [&](bool v, uint32_t p) -> uint8_t* {
                    if (global) {
                        MetalBuffer& b = v ? vpg[p / PT] : kpg[p / PT];
                        return static_cast<uint8_t*>(b.contents()) + size_t(p % PT) * row_bytes;
                    }
                    MetalBuffer& b = v ? swa_v : swa_k;
                    return static_cast<uint8_t*>(b.contents()) + size_t(p & (PT - 1)) * row_bytes;
                };
                // S = 1 (10, 24), S = 2 at the 32-key boundary (28), window edge (1020), S = 64 cap (2044, 8200)
                const std::vector<uint32_t> positions = global ? std::vector<uint32_t>{10u, 28u, 120u, 2044u, 4090u, 8200u}
                                                               : std::vector<uint32_t>{10u, 24u, 120u, 1020u, 1500u, 2044u};
                for (uint32_t pos0 : positions) {
                    for (uint32_t M : {2u, 4u, 8u}) {
                        auto make_fp = [&](uint32_t m_rows, uint32_t p0) {
                            InkDecAttnFusedParams fp{};
                            fp.ap.M = m_rows;
                            fp.ap.seq_len_before = p0;
                            fp.ap.num_q_heads = nq;
                            fp.ap.num_kv_heads = nkv;
                            fp.ap.head_dim = hd;
                            fp.ap.d_rel = drel;
                            fp.ap.rel_extent = rext;
                            fp.ap.window_size = global ? 0u : 1024u;
                            fp.ap.kv_page_tokens = PT;
                            fp.ap.kv_is_fp8 = fp8 ? 1u : 0u;
                            fp.ap.scale = 1.0f / std::sqrt(static_cast<float>(hd));
                            fp.ap.log_n_floor = 8192.0f;
                            fp.ap.log_alpha = 0.1f;
                            fp.q_scale_off = uoff; fp.rel_scale_off = uoff; fp.rel_off = uoff;
                            fp.k_sw_off = uoff; fp.v_sw_off = uoff;
                            fp.ring_pos = p0;
                            fp.ring_cap = RC;
                            fp.is_global = global ? 1u : 0u;
                            fp.eps = 1e-6f;
                            uint32_t ns = 1u;
                            for (uint32_t m = 0; m < m_rows; ++m) {
                                uint32_t pq = p0 + m;
                                uint32_t ks = (fp.ap.window_size > 0u && pq + 1u > fp.ap.window_size) ? (pq + 1u - fp.ap.window_size) : 0u;
                                uint32_t vl = pq + 1u - ks;
                                uint32_t gr = (vl <= fp.sr.short_len) ? fp.sr.gran_short : fp.sr.gran_long;
                                ns = std::max(ns, std::clamp<uint32_t>((vl + gr - 1u) / gr, 1u, fp.sr.max_splits));
                            }
                            fp.num_splits = ns;
                            return fp;
                        };
                        // one launch: rows [row0, row0 + m_rows) at position pos0 + row0, out rows at row0
                        auto run = [&](Stats& st, uint32_t m_rows, uint32_t row0, MetalBuffer& out,
                                       const char* kname = "dec_attn_fused_f32") {
                            InkDecAttnFusedParams fp = make_fp(m_rows, pos0 + row0);
                            const uint32_t S = fp.num_splits;
                            s_hist[S == 1 ? 0 : (S < 32 ? 1 : 2)]++;
                            poison(splm.contents(), size_t(m_rows) * nq * S * 4);
                            poison(spll.contents(), size_t(m_rows) * nq * S * 4);
                            poison(splo.contents(), size_t(m_rows) * nq * S * hd * 4);
                            launch(ctx, st, [&](id<MTLComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:ctx.pipeline(kname)];
                                [enc setBuffer:Q.mtl_buffer() offset:size_t(row0) * nq * hd * 4 atIndex:0];
                                [enc setBuffer:Rr.mtl_buffer() offset:size_t(row0) * nq * drel * 4 atIndex:1];
                                [enc setBuffer:relb.mtl_buffer() offset:0 atIndex:2];
                                [enc setBuffer:qsb.mtl_buffer() offset:0 atIndex:3];
                                [enc setBuffer:rsb.mtl_buffer() offset:0 atIndex:4];
                                [enc setBuffer:kraw.mtl_buffer() offset:size_t(row0) * kvd * 4 atIndex:5];
                                [enc setBuffer:vraw.mtl_buffer() offset:size_t(row0) * kvd * 4 atIndex:6];
                                [enc setBuffer:dynk.mtl_buffer() offset:size_t(row0) * nkv * 16 atIndex:7];
                                [enc setBuffer:dynv.mtl_buffer() offset:size_t(row0) * nkv * 16 atIndex:8];
                                [enc setBuffer:ksw.mtl_buffer() offset:0 atIndex:9];
                                [enc setBuffer:vsw.mtl_buffer() offset:0 atIndex:10];
                                [enc setBuffer:kring.mtl_buffer() offset:0 atIndex:11];
                                [enc setBuffer:vring.mtl_buffer() offset:0 atIndex:12];
                                [enc setBuffer:(global ? nil : swa_k.mtl_buffer()) offset:0 atIndex:13];
                                [enc setBuffer:(global ? nil : swa_v.mtl_buffer()) offset:0 atIndex:14];
                                [enc setBuffer:(global ? ptab.mtl_buffer() : nil) offset:0 atIndex:15];
                                if (global) {
                                    for (uint32_t i = 0; i < NPAGE; ++i) {
                                        [enc useResource:kpg[i].mtl_buffer() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                                        [enc useResource:vpg[i].mtl_buffer() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                                    }
                                }
                                [enc setBuffer:splm.mtl_buffer() offset:0 atIndex:16];
                                [enc setBuffer:spll.mtl_buffer() offset:0 atIndex:17];
                                [enc setBuffer:splo.mtl_buffer() offset:0 atIndex:18];
                                [enc setBuffer:sink.mtl_buffer() offset:size_t(row0) * nq * 4 atIndex:19];
                                [enc setBuffer:gate.mtl_buffer() offset:size_t(row0) * nq * hd * 4 atIndex:20];
                                [enc setBuffer:out.mtl_buffer() offset:size_t(row0) * nq * hd * 4 atIndex:21];
                                [enc setBuffer:actr.mtl_buffer() offset:0 atIndex:22];
                                [enc setBytes:&fp length:sizeof(fp) atIndex:23];
                                [enc dispatchThreadgroups:MTLSizeMake(S, nkv, m_rows) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            });
                            return S;
                        };
                        // poison everything the launch(es) will write: cache slots + ring rows (never read
                        // before being written in either path)
                        auto poison_writes = [&]() {
                            for (uint32_t t = 0; t < M; ++t) {
                                poison(row_ptr(false, pos0 + t), row_bytes);
                                poison(row_ptr(true, pos0 + t), row_bytes);
                                poison(f32at(kring, size_t((pos0 + t) & (RC - 1)) * kvd), size_t(kvd) * 4);
                                poison(f32at(vring, size_t((pos0 + t) & (RC - 1)) * kvd), size_t(kvd) * 4);
                            }
                        };
                        auto snap_slots = [&](std::vector<uint8_t>& v) {
                            v.resize(size_t(M) * 2 * row_bytes);
                            for (uint32_t t = 0; t < M; ++t) {
                                std::memcpy(&v[(size_t(t) * 2) * row_bytes], row_ptr(false, pos0 + t), row_bytes);
                                std::memcpy(&v[(size_t(t) * 2 + 1) * row_bytes], row_ptr(true, pos0 + t), row_bytes);
                            }
                        };
                        auto snap_rings = [&](std::vector<float>& v) {
                            v.resize(2ULL * RC * kvd);
                            std::memcpy(v.data(), kring.contents(), size_t(RC) * kvd * 4);
                            std::memcpy(v.data() + size_t(RC) * kvd, vring.contents(), size_t(RC) * kvd * 4);
                        };
                        // full-cache snapshot (to prove nothing outside the written slots changes)
                        auto snap_cache = [&](std::vector<uint8_t>& v) {
                            const uint32_t nb = global ? NPAGE : 1u;
                            v.resize(size_t(nb) * 2 * cache_bytes);
                            for (uint32_t i = 0; i < nb; ++i) {
                                std::memcpy(&v[(size_t(i) * 2) * cache_bytes], global ? kpg[i].contents() : swa_k.contents(), cache_bytes);
                                std::memcpy(&v[(size_t(i) * 2 + 1) * cache_bytes], global ? vpg[i].contents() : swa_v.contents(), cache_bytes);
                            }
                        };
                        std::vector<uint8_t> cache0, cache1;
                        snap_cache(cache0);

                        const uint32_t S_M = make_fp(M, pos0).num_splits;
                        char tagbuf[160];
                        std::snprintf(tagbuf, sizeof(tagbuf), "dec_attn_fused %s %s pos=%u M=%u S=%u", global ? "global" : "swa",
                                      fp8 ? "fp8" : "bf16", pos0, M, S_M);
                        const std::string tag = tagbuf;

                        // ---- A: one M-row launch (reference for everything below) ----
                        poison_writes();
                        poison(outA.contents(), size_t(M) * nq * hd * 4);
                        run(st_m, M, 0, outA);
                        bool ok0 = ctr_zero(st_m, tag + " A", actr, 256);
                        std::vector<float> refOut(static_cast<const float*>(outA.contents()),
                                                  static_cast<const float*>(outA.contents()) + size_t(M) * nq * hd);
                        std::vector<float> refRing, curRing;
                        std::vector<uint8_t> refSlots, curSlots;
                        snap_rings(refRing);
                        snap_slots(refSlots);
                        {
                            bool fin = true;
                            for (float v : refOut) fin &= std::isfinite(v);
                            if (!fin) {
                                std::printf("    %s: M-row output not finite\n", tag.c_str());
                                all_ok = false;
                            }
                        }
                        // ---- A': serial-merge kernel (INK_ATTN_MERGE=0), bitwise vs A (constant-depth merge,
                        //      1-split counter skip) ----
                        poison_writes();
                        poison(outB.contents(), size_t(M) * nq * hd * 4);
                        run(st_s, M, 0, outB, "dec_attn_fused_serial_f32");
                        {
                            bool oks = ctr_zero(st_s, tag + " serial", actr, 256);
                            oks &= cmp(st_s, tag + " serial vs merge_v", "attn_out", outB.contents(), refOut.data(), refOut.size(), 4);
                            snap_rings(curRing);
                            snap_slots(curSlots);
                            oks &= cmp(st_s, tag + " serial vs merge_v", "rings", curRing.data(), refRing.data(), refRing.size(), 4);
                            oks &= cmp(st_s, tag + " serial vs merge_v", "kv slots", curSlots.data(), refSlots.data(), refSlots.size() / esz, esz);
                            ++st_s.checked;
                            if (!oks) ++st_s.mismatches;
                        }
                        // ---- B: M sequential M=1 launches (cache + rings advance), bitwise vs A ----
                        poison_writes();
                        poison(outB.contents(), size_t(M) * nq * hd * 4);
                        for (uint32_t t = 0; t < M; ++t) {
                            run(st_1, 1, t, outB);
                            ok0 &= ctr_zero(st_1, tag + " B row " + std::to_string(t), actr, 256);
                        }
                        ok0 &= cmp(st_1, tag + " M-row vs M x M=1", "attn_out", outB.contents(), refOut.data(), refOut.size(), 4);
                        snap_rings(curRing);
                        snap_slots(curSlots);
                        ok0 &= cmp(st_1, tag + " M-row vs M x M=1", "rings", curRing.data(), refRing.data(), refRing.size(), 4);
                        ok0 &= cmp(st_1, tag + " M-row vs M x M=1", "kv slots", curSlots.data(), refSlots.data(), refSlots.size() / esz, esz);
                        ++st_1.checked;
                        if (!ok0) ++st_1.mismatches;

                        // ---- stress: repeat both paths, every launch bitwise vs A ----
                        for (int it = 0; it < ITER; ++it) {
                            const std::string w = tag + " it=" + std::to_string(it);
                            poison_writes();
                            poison(outA.contents(), size_t(M) * nq * hd * 4);
                            run(st_m, M, 0, outA);
                            bool ok = cmp(st_m, w + " M-row repeat", "attn_out", outA.contents(), refOut.data(), refOut.size(), 4);
                            snap_rings(curRing);
                            snap_slots(curSlots);
                            ok &= cmp(st_m, w + " M-row repeat", "rings", curRing.data(), refRing.data(), refRing.size(), 4);
                            ok &= cmp(st_m, w + " M-row repeat", "kv slots", curSlots.data(), refSlots.data(), refSlots.size() / esz, esz);
                            ok &= ctr_zero(st_m, w + " M-row", actr, 256);
                            ++st_m.checked;
                            if (!ok) ++st_m.mismatches;

                            poison_writes();
                            poison(outB.contents(), size_t(M) * nq * hd * 4);
                            for (uint32_t t = 0; t < M; ++t) {
                                const uint32_t S1 = run(st_1, 1, t, outB);
                                const std::string w1 = w + " M=1 row " + std::to_string(t) + " (pos " +
                                                       std::to_string(pos0 + t) + ", S=" + std::to_string(S1) + ")";
                                bool ok1 = cmp(st_1, w1, "attn_out", static_cast<const float*>(outB.contents()) + size_t(t) * nq * hd,
                                               refOut.data() + size_t(t) * nq * hd, size_t(nq) * hd, 4);
                                ok1 &= ctr_zero(st_1, w1, actr, 256);
                                if (t + 1 == M) {
                                    snap_rings(curRing);
                                    snap_slots(curSlots);
                                    ok1 &= cmp(st_1, w + " M=1 chain", "rings", curRing.data(), refRing.data(), refRing.size(), 4);
                                    ok1 &= cmp(st_1, w + " M=1 chain", "kv slots", curSlots.data(), refSlots.data(), refSlots.size() / esz, esz);
                                }
                                ++st_1.checked;
                                if (!ok1) ++st_1.mismatches;
                            }
                        }
                        if (M == 8 && ((!global && pos0 == 1500u) || (global && pos0 == 8200u))) {
                            // sensitivity checks (see route_plan): pre-set S (skipped merges) and 1 (early merges)
                            for (uint32_t pre : {S_M, 1u}) {
                                Stats inj; inj.printed = 1000;
                                for (uint32_t i = 0; i < M * nkv; ++i) static_cast<uint32_t*>(actr.contents())[i] = pre;
                                poison_writes();
                                poison(outA.contents(), size_t(M) * nq * hd * 4);
                                run(inj, M, 0, outA);
                                bool data_ok = cmp(inj, "inject", "attn_out", outA.contents(), refOut.data(), refOut.size(), 4);
                                bool ctr_ok = ctr_zero(inj, "inject", actr, 256);
                                std::printf("  fault injection %s (ctrs pre-set %u, %s): data mismatch %s, counter non-zero %s\n",
                                            tag.c_str(), pre, pre == 1u ? "early tail, informational" : "skipped tail, must detect",
                                            data_ok ? "NOT detected" : "detected", ctr_ok ? "no" : "yes");
                                if (pre != 1u) injections_missed += data_ok ? 1 : 0;
                            }
                        }
                        // nothing outside the M written slots may have changed
                        snap_cache(cache1);
                        for (uint32_t t = 0; t < M; ++t) {
                            for (int v = 0; v < 2; ++v) {
                                uint32_t p = pos0 + t;
                                size_t blk = global ? size_t(p / PT) : 0;
                                size_t slot = global ? size_t(p % PT) : size_t(p & (PT - 1));
                                std::memcpy(&cache0[(blk * 2 + v) * cache_bytes + slot * row_bytes],
                                            &refSlots[(size_t(t) * 2 + v) * row_bytes], row_bytes);
                            }
                        }
                        if (!cmp(st_m, tag, "full cache outside written slots", cache1.data(), cache0.data(), cache0.size(), 1))
                            ++st_m.mismatches;
                    }
                }
            }
        }
        print_stats("dec_attn_fused M-row launches (repeat vs ref)", st_m);
        print_stats("dec_attn_fused M=1 chains (vs M-row)", st_1);
        print_stats("dec_attn_fused_serial vs dec_attn_fused", st_s);
        std::printf("  dec_attn_fused launches by split count: S=1: %llu, S=2..31: %llu, S>=32: %llu\n",
                    (unsigned long long)s_hist[0], (unsigned long long)s_hist[1], (unsigned long long)s_hist[2]);
        all_ok &= (st_m.mismatches == 0 && st_m.ctr_bad == 0 && st_m.cb_err == 0);
        all_ok &= (st_1.mismatches == 0 && st_1.ctr_bad == 0 && st_1.cb_err == 0);
        all_ok &= (st_s.mismatches == 0 && st_s.ctr_bad == 0 && st_s.cb_err == 0);
        total_launches += st_m.launches + st_1.launches + st_s.launches;
    }

    noise.finish();
    if (injections_missed != 0) {
        std::printf("  %d fault injection(s) went unnoticed: the checks are not sensitive -> FAIL\n", injections_missed);
        all_ok = false;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("  tail-coherence total: %llu kernel command buffers (+%llu noise CBs on queue 2) in %.1f s, mode %s -> %s\n",
                (unsigned long long)total_launches, (unsigned long long)noise.launches.load(), secs,
                tq ? tq : "(unset)", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// =============================================================================
// DSpark drafter register-fragment GEMMs (Q8_0 and MLX-8) vs FP64 reference
// =============================================================================
bool test_draft_mma_gemms(MetalContext& ctx) {
    bool all_ok = true;
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u_x(-1.5, 1.5);
    std::uniform_int_distribution<int> u_i8(-127, 127);
    std::printf("\n=== DSpark Drafter MMA GEMMs (vs FP64 Reference) ===\n");
    const uint32_t N = 72, K = 2304, B = 8;
    // Q8_0
    {
        const uint32_t nb = K / 32;
        auto w = ctx.alloc_shared(size_t(N) * nb * 34);
        std::vector<double> W(size_t(N) * K);
        uint8_t* wp = static_cast<uint8_t*>(w.contents());
        for (uint32_t r = 0; r < N; ++r)
            for (uint32_t b = 0; b < nb; ++b) {
                uint8_t* blk = wp + (size_t(r) * nb + b) * 34;
                uint16_t d = f64_to_fp16(0.002 + 0.01 * std::abs(u_x(rng)));
                std::memcpy(blk, &d, 2);
                for (uint32_t i = 0; i < 32; ++i) {
                    int8_t q = static_cast<int8_t>(u_i8(rng));
                    blk[2 + i] = static_cast<uint8_t>(q);
                    W[size_t(r) * K + b * 32 + i] = fp16_to_f64(d) * q;
                }
            }
        for (uint32_t M : {8u, 7u, 1u}) {
            auto x = ctx.alloc_shared(size_t(B) * K * 4), y = ctx.alloc_shared(size_t(B) * N * 4);
            std::vector<double> X(size_t(B) * K), Y(size_t(M) * N);
            for (size_t i = 0; i < X.size(); ++i) { X[i] = u_x(rng); static_cast<float*>(x.contents())[i] = float(X[i]); }
            for (uint32_t t = 0; t < M; ++t)
                for (uint32_t r = 0; r < N; ++r) {
                    double a = 0;
                    for (uint32_t k = 0; k < K; ++k) a += W[size_t(r) * K + k] * X[size_t(t) * K + k];
                    Y[size_t(t) * N + r] = a;
                }
            InkGemmParams p{0, 0, 0, M, N, K, 0, 1.0f, 0};
            run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:ctx.pipeline("gemm_q8_0_x8_mma_f32")];
                [enc setBuffer:w.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:x.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:y.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            std::string nm = "gemm_q8_0_x8_mma(M=" + std::to_string(M) + ")";
            all_ok &= check_tol(nm.c_str(), static_cast<float*>(y.contents()), Y.data(), Y.size(), 2e-3);
        }
    }
    // MLX-8
    {
        const uint32_t G = K / 64;
        const uint64_t uoff = 13;
        std::uniform_int_distribution<int> u_q(0, 255);
        auto w = ctx.alloc_shared(uoff + size_t(N) * K), s = ctx.alloc_shared(uoff + size_t(N) * G * 2),
             bz = ctx.alloc_shared(uoff + size_t(N) * G * 2);
        std::vector<double> W(size_t(N) * K);
        for (uint32_t r = 0; r < N; ++r)
            for (uint32_t g = 0; g < G; ++g) {
                uint16_t sb = f64_to_bf16(0.01 + 0.04 * std::abs(u_x(rng))), bb = f64_to_bf16(0.3 * u_x(rng));
                std::memcpy(static_cast<uint8_t*>(s.contents()) + uoff + (size_t(r) * G + g) * 2, &sb, 2);
                std::memcpy(static_cast<uint8_t*>(bz.contents()) + uoff + (size_t(r) * G + g) * 2, &bb, 2);
                for (uint32_t i = 0; i < 64; ++i) {
                    uint8_t q = static_cast<uint8_t>(u_q(rng));
                    static_cast<uint8_t*>(w.contents())[uoff + size_t(r) * K + g * 64 + i] = q;
                    W[size_t(r) * K + g * 64 + i] = q * bf16_to_f64(sb) + bf16_to_f64(bb);
                }
            }
        const uint32_t M = 7;
        auto x = ctx.alloc_shared(size_t(B) * K * 4), y = ctx.alloc_shared(size_t(B) * N * 4);
        std::vector<double> X(size_t(B) * K), Y(size_t(M) * N);
        for (size_t i = 0; i < X.size(); ++i) { X[i] = u_x(rng); static_cast<float*>(x.contents())[i] = float(X[i]); }
        for (uint32_t t = 0; t < M; ++t)
            for (uint32_t r = 0; r < N; ++r) {
                double a = 0;
                for (uint32_t k = 0; k < K; ++k) a += W[size_t(r) * K + k] * X[size_t(t) * K + k];
                Y[size_t(t) * N + r] = a;
            }
        InkGemmParams p{uoff, uoff, uoff, M, N, K, 0, 1.0f, 0};
        run_one(ctx, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx.pipeline("gemm_mlx8_x8_mma_f32")];
            [enc setBuffer:w.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:bz.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:x.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        all_ok &= check_tol("gemm_mlx8_x8_mma(M=7, unaligned)", static_cast<float*>(y.contents()), Y.data(), Y.size(), 5e-3);
    }
    return all_ok;
}


int main(int argc, char** argv) {
    bool quick = false, tail_only = false, inv_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--quick") quick = true;
        if (std::string(argv[i]) == "--tail-only") tail_only = true;  // only the tail-coherence stress
        if (std::string(argv[i]) == "--inv-only") inv_only = true;    // only test_decode_invariance
    }
    g_tail_quick = quick;
    MetalContext ctx;
    std::string err;
    if (!ctx.init(INKLING_DEFAULT_SHADERS_DIR, true, &err)) {
        std::fprintf(stderr, "MetalContext init failed: %s\n", err.c_str());
        return 1;
    }

    const char* required[] = {
        "embedding_mlx8_f32", "gemv_mlx8_f32", "gemv_mlx8_smalln_f32",
        "gemm_skinny_mlx8_f32", "gemm_tiled_mlx8_f32", "gemm_tiled_mlx8_32x64_f32", "gemm_tiled_mlx8_64x64_f32",
        "gemv_nvfp4_f32", "gemv_mxfp8_f32", "gemv_q8_0_f32", "gemm_q8_0_f32", "gemm_tiled_q8_0_32x64_f32",
        "gemv_bf16_f32", "gemm_bf16_f32", "gemm_tiled_bf16_32x64_f32", "gemv_f32_f32",
        "argmax_softcap_stage1", "argmax_stage2",
        "rmsnorm_f32", "rmsnorm_per_head_f32", "attn_res_f32",
        "controller_rms_concat_f32", "controller_apply_f32",
        "sconv_static_f32", "sconv_dynamic_f32", "sconv_push_ring_f32",
        "rope_neox_f32",
        "moe_route_f32", "moe_nvfp4_decode_gate_up_f32", "moe_nvfp4_decode_down_f32",
        "moe_mxfp8_decode_gate_up_f32", "moe_mxfp8_decode_down_f32", "moe_reduce_top8_f32",
        "moe_build_mma_tiles_u32", "moe_union_nvfp4_gate_up_mma_f32", "moe_union_nvfp4_down_mma_f32",
        "moe_build_mma64_tiles_u32", "moe_union_nvfp4_gate_up_mma64_f32", "moe_union_nvfp4_down_mma64_f32",
        "attn_prep_q_r_f32", "attn_prep_store_kv_f32",
        "attn_decode_gqa_split_f32", "attn_decode_gqa_reduce_f32", "attn_prefill_gqa_f32",
        "attn_prefill_gqa_qtiled_f32", "attn_prefill_gqa_qtiled32_f32", "attn_prefill_gqa_mma_f32",
        "dec_mlx8_proj_r2_m1_f32", "dec_mlx8_proj_r2_m8_f32", "dec_mma_proj_f32", "dec_mlx8_o_sconv_r1_m1_f32",
        "dec_bf16_router_m1_f32", "dec_moe_plan_f32", "dec_moe_nvfp4_gate_up_t1_f32", "dec_moe_nvfp4_down_t1_f32",
        "dec_moe_mxfp8_gate_up_t8_f32", "dec_moe_mxfp8_down_t8_f32", "dec_moe_reduce_sconv_f32",
        "dec_moe_nvfp4_down_fr_t1_f32", "dec_moe_mxfp8_down_fr_t8_f32",
        "dec_ctrl_rms_down_f32", "dec_attn_split_f32", "dec_attn_reduce_f32",
        "dec_route_plan_m1_f32", "dec_route_plan_m8_f32", "dec_attn_fused_f32",
        "dec_route_plan_nu_m1_f32", "dec_route_plan_nu_m8_f32", "dec_moe_plan_nu_f32", "dec_moe_plan_bk_f32",
        "dec_route_plan_nus_m1_f32", "dec_route_plan_nus_m8_f32", "dec_attn_fused_serial_f32",
        "argmax_softcap_stage1_rows", "argmax_stage2_rows",
        "dec_attn_res_1k_f32", "dec_attn_res_norm_1k_f32", "dec_attn_res_qkvnorm_1k_f32", "dec_attn_res_1k_q3_s5_f32",
        "dec_attn_res_norm_1k_s1_f32", "dec_attn_res_qkvnorm_1k_s4_f32",
        "dec_rmsnorm_f32", "dec_ctrl_apply_f32", "dec_ctrl_down_w2_f32", "dec_ctrl_down_w4_f32", "dec_ctrl_down_w8_f32",
        "dec_route_plan_rms_m1_f32", "dec_route_plan_rms_m8_f32", "dec_ar_route_plan_s1_f32", "dec_ar_route_plan_s5_f32",
        "dec_ar_ctrl_down_w2_s1_f32", "dec_ar_ctrl_down_xin_w8_s5_f32",
        "dec_moev_nvfp4_gate_up_t1_r1_w0_f17_f32", "dec_moev_nvfp4_down_fr_t8_r1_w0_f25_f32",
        "dec_moev_mxfp8_gate_up_t8_r1_w1_f17_f32", "dec_moev_mxfp8_down_fr_t1_r1_w0_f25_f32",
        "dec_moe_nvfp4_down_fr_t4_f32", "dec_moe_mxfp8_down_fr_t1_f32",
        "gemm_q8_0_x8_mma_f32", "gemm_mlx8_x8_mma_f32",
        "dspark_mk_vocab_f32", "dspark_mk_commit_f32", "dspark_mk_w1part_f32", "dspark_mk_chain_f32"
    };
    for (const char* k : required) {
        if (!ctx.has_pipeline(k)) {
            std::fprintf(stderr, "Missing pipeline: %s\n", k);
            return 1;
        }
    }
    std::printf("All %zu required Metal pipelines compiled cleanly.\n", sizeof(required) / sizeof(required[0]));

    if (inv_only) {
        bool iok = test_decode_invariance(ctx);
        std::printf("\nSummary: %s\n", iok ? "DECODE INVARIANCE PASSED" : "DECODE INVARIANCE FAILED");
        return iok ? 0 : 1;
    }
    if (tail_only) {
        bool tok = test_dec_tail_coherence(ctx);
        std::printf("\nSummary: %s\n", tok ? "TAIL COHERENCE STRESS PASSED" : "TAIL COHERENCE STRESS FAILED");
        return tok ? 0 : 1;
    }

    bool ok = true;
    std::printf("\n=== Numerical Accuracy Tests (vs FP64 Reference) ===\n");
    ok &= test_mlx8(ctx);
    ok &= test_nvfp4_mxfp8_q8_bf16_argmax(ctx);
    ok &= test_looped_ops(ctx);
    ok &= test_moe_and_attention(ctx);
    ok &= test_dspark_kernels(ctx);
    ok &= test_decode_invariance(ctx);
    ok &= test_moev_experts(ctx);
    ok &= test_dec_tail_coherence(ctx);
    ok &= test_draft_mma_gemms(ctx);

    bench_gemv_bandwidth(ctx, quick);

    std::printf("\nSummary: %s\n", ok ? "ALL KERNEL ACCURACY TESTS PASSED" : "SOME KERNEL TESTS FAILED");
    return ok ? 0 : 1;
}
