#include "qwen4/dflash2.h"
#include "qwen4/dspark_scheduler.h"
#include "qwen4/engram.h"
#include "qwen4/kernels.h"
#include "qwen4/metal_ctx.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

// =============================================================================
// FP64 CPU Reference & BF16 Helpers
// =============================================================================

uint16_t f64_to_bf16_bits(double x) {
    float f = static_cast<float>(x);
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    uint32_t bias = 0x7FFFU + ((u >> 16) & 1U);
    return static_cast<uint16_t>((u + bias) >> 16);
}

double bf16_bits_to_f64(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return static_cast<double>(f);
}

std::vector<uint16_t> make_random_bf16(size_t n, std::mt19937_64& rng, double scale = 1.0) {
    std::normal_distribution<double> dist(0.0, scale);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = f64_to_bf16_bits(dist(rng));
    }
    return out;
}

double max_rel_or_abs_err(const std::vector<double>& got, const std::vector<double>& ref,
                          double& out_max_abs, double& out_max_rel) {
    out_max_abs = 0.0;
    out_max_rel = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double a = std::abs(got[i] - ref[i]);
        double r = a / std::max(1e-3, std::abs(ref[i]));
        if (a > out_max_abs) out_max_abs = a;
        if (r > out_max_rel) out_max_rel = r;
    }
    return out_max_abs;
}

bool check_bf16_tol(const char* name,
                    const uint16_t* got_bits,
                    const std::vector<double>& ref,
                    double abs_tol,
                    double rel_tol) {
    std::vector<double> got(ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        got[i] = bf16_bits_to_f64(got_bits[i]);
        if (!std::isfinite(got[i])) {
            fprintf(stderr, "[FAIL] %s: non-finite value at idx %zu\n", name, i);
            return false;
        }
    }
    double max_abs = 0.0, max_rel = 0.0;
    max_rel_or_abs_err(got, ref, max_abs, max_rel);
    bool ok = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        double err = std::abs(got[i] - ref[i]);
        double tol = abs_tol + rel_tol * std::abs(ref[i]);
        if (err > tol) {
            fprintf(stderr, "[FAIL] %s: idx=%zu got=%.6g ref=%.6g err=%.6g > tol=%.6g\n",
                    name, i, got[i], ref[i], err, tol);
            ok = false;
            break;
        }
    }
    if (ok) {
        printf("[PASS] %-34s max_abs=%.3e max_rel=%.3e\n", name, max_abs, max_rel);
    }
    return ok;
}

bool check_f32_tol(const char* name,
                   const float* got_f32,
                   const std::vector<double>& ref,
                   double abs_tol,
                   double rel_tol) {
    std::vector<double> got(ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        got[i] = static_cast<double>(got_f32[i]);
        if (!std::isfinite(got[i])) {
            fprintf(stderr, "[FAIL] %s: non-finite value at idx %zu\n", name, i);
            return false;
        }
    }
    double max_abs = 0.0, max_rel = 0.0;
    max_rel_or_abs_err(got, ref, max_abs, max_rel);
    bool ok = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        double err = std::abs(got[i] - ref[i]);
        double tol = abs_tol + rel_tol * std::abs(ref[i]);
        if (err > tol) {
            fprintf(stderr, "[FAIL] %s: idx=%zu got=%.6g ref=%.6g err=%.6g > tol=%.6g\n",
                    name, i, got[i], ref[i], err, tol);
            ok = false;
            break;
        }
    }
    if (ok) {
        printf("[PASS] %-34s max_abs=%.3e max_rel=%.3e\n", name, max_abs, max_rel);
    }
    return ok;
}

// =============================================================================
// Kernel Unit Tests (gemv_gemm.metal)
// =============================================================================

bool test_embedding_and_cast_and_res_add(qwen4::MetalContext& ctx, std::mt19937_64& rng) {
    id<MTLCommandQueue> q = ctx.queue();
    bool ok = true;

    // 1. embedding_lookup_bf16 (with 2-byte unaligned w_offset = 6)
    {
        const uint32_t vocab = 64, D = 2051, M = 5;
        const uint64_t w_off = 6;
        auto table = make_random_bf16(vocab * D, rng, 0.5);
        std::vector<int32_t> tokens = {0, 17, 63, -1, 100};

        auto w_buf = ctx.alloc_shared(w_off + table.size() * 2, "emb_w");
        std::memset(w_buf.contents(), 0, w_buf.size());
        std::memcpy(static_cast<uint8_t*>(w_buf.contents()) + w_off, table.data(), table.size() * 2);

        auto tok_buf = ctx.alloc_shared(tokens.size() * sizeof(int32_t), "emb_tok");
        std::memcpy(tok_buf.contents(), tokens.data(), tokens.size() * sizeof(int32_t));
        auto out_buf = ctx.alloc_shared(M * D * 2, "emb_out");

        qwen4::kernels::EmbeddingParams p{w_off, M, D, vocab, 0};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelEmbeddingLookupBf16)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:tok_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<double> ref(M * D, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            if (tokens[m] >= 0 && static_cast<uint32_t>(tokens[m]) < vocab) {
                for (uint32_t d = 0; d < D; ++d) {
                    ref[m * D + d] = bf16_bits_to_f64(table[tokens[m] * D + d]);
                }
            }
        }
        ok &= check_bf16_tol("embedding_lookup_bf16", static_cast<uint16_t*>(out_buf.contents()), ref, 1e-5, 1e-5);
    }

    // 2. residual_add_bf16 (non-multiple of 4 count = 8195)
    {
        const uint32_t count = 8195;
        auto x = make_random_bf16(count, rng, 1.0);
        auto y = make_random_bf16(count, rng, 1.0);
        auto x_buf = ctx.alloc_shared(count * 2, "res_x");
        auto y_buf = ctx.alloc_shared(count * 2, "res_y");
        std::memcpy(x_buf.contents(), x.data(), count * 2);
        std::memcpy(y_buf.contents(), y.data(), count * 2);

        qwen4::kernels::ResidualAddParams p{count, 0};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelResidualAddBf16)];
        [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((count + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<double> ref(count);
        for (uint32_t i = 0; i < count; ++i) {
            ref[i] = bf16_bits_to_f64(x[i]) + bf16_bits_to_f64(y[i]);
        }
        ok &= check_bf16_tol("residual_add_bf16", static_cast<uint16_t*>(y_buf.contents()), ref, 1e-3, 1.5e-2);
    }

    // 3. cast_bf16_to_f32 & cast_f32_to_bf16
    {
        const uint32_t count = 4099;
        auto x = make_random_bf16(count, rng, 2.0);
        auto x_buf = ctx.alloc_shared(count * 2, "cast_x");
        auto f_buf = ctx.alloc_shared(count * 4, "cast_f");
        auto y_buf = ctx.alloc_shared(count * 2, "cast_y");
        std::memcpy(x_buf.contents(), x.data(), count * 2);

        qwen4::kernels::CastParams p{count, 0};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelCastBf16ToF32)];
        [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:f_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelCastF32ToBf16)];
        [enc setBuffer:f_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<double> ref(count);
        for (uint32_t i = 0; i < count; ++i) ref[i] = bf16_bits_to_f64(x[i]);
        ok &= check_f32_tol("cast_bf16_to_f32", static_cast<float*>(f_buf.contents()), ref, 1e-6, 1e-6);
        ok &= check_bf16_tol("cast_f32_to_bf16", static_cast<uint16_t*>(y_buf.contents()), ref, 1e-6, 1e-6);
    }

    return ok;
}

bool test_rmsnorm(qwen4::MetalContext& ctx, std::mt19937_64& rng) {
    id<MTLCommandQueue> q = ctx.queue();
    bool ok = true;

    struct Case { uint32_t M; uint32_t D; uint32_t unit_offset; uint64_t w_off; bool fused; const char* label; };
    const Case cases[] = {
        {4, 2048, 1, 0, false, "rmsnorm_bf16(D=2048,1+w)"},
        {3, 8192, 1, 6, false, "rmsnorm_bf16(D=8192,1+w,off6)"},
        {5, 128,  0, 0, false, "rmsnorm_bf16(D=128,w)"},
        {3, 130,  1, 2, false, "rmsnorm_bf16(D=130,odd)"},
        {4, 2048, 1, 0, true,  "fused_add_rmsnorm_bf16(D=2048)"},
    };

    for (const auto& c : cases) {
        auto x = make_random_bf16(c.M * c.D, rng, 1.0);
        auto res = make_random_bf16(c.M * c.D, rng, 0.5);
        auto w = make_random_bf16(c.D, rng, 0.25);
        const float eps = 1e-6f;

        auto w_buf = ctx.alloc_shared(c.w_off + c.D * 2, "rn_w");
        std::memset(w_buf.contents(), 0, w_buf.size());
        std::memcpy(static_cast<uint8_t*>(w_buf.contents()) + c.w_off, w.data(), c.D * 2);
        auto x_buf = ctx.alloc_shared(c.M * c.D * 2, "rn_x");
        auto r_buf = ctx.alloc_shared(c.M * c.D * 2, "rn_r");
        auto o_buf = ctx.alloc_shared(c.M * c.D * 2, "rn_o");
        std::memcpy(x_buf.contents(), x.data(), x.size() * 2);
        std::memcpy(r_buf.contents(), res.data(), res.size() * 2);

        qwen4::kernels::RmsNormParams p{c.w_off, c.M, c.D, eps, c.unit_offset, c.fused ? 1U : 0U, 0};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (c.fused) {
            [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelFusedAddRmsNormBf16)];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:o_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
        } else {
            [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelRmsNormBf16)];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:o_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake(c.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<double> ref_out(c.M * c.D);
        std::vector<double> ref_res(c.M * c.D);
        for (uint32_t m = 0; m < c.M; ++m) {
            double sum_sq = 0.0;
            for (uint32_t d = 0; d < c.D; ++d) {
                double xv = bf16_bits_to_f64(x[m * c.D + d]);
                double v = c.fused ? (xv + bf16_bits_to_f64(res[m * c.D + d])) : xv;
                ref_res[m * c.D + d] = v;
                sum_sq += v * v;
            }
            double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(c.D) + static_cast<double>(eps));
            for (uint32_t d = 0; d < c.D; ++d) {
                double wv = bf16_bits_to_f64(w[d]) + (c.unit_offset ? 1.0 : 0.0);
                ref_out[m * c.D + d] = (ref_res[m * c.D + d] * inv_rms) * wv;
            }
        }
        ok &= check_bf16_tol(c.label, static_cast<uint16_t*>(o_buf.contents()), ref_out, 5e-3, 2e-2);
        if (c.fused) {
            ok &= check_bf16_tol("fused_add_rmsnorm(res)", static_cast<uint16_t*>(r_buf.contents()), ref_res, 5e-3, 1.5e-2);
        }
    }
    return ok;
}

bool test_gemv_and_gemm(qwen4::MetalContext& ctx, std::mt19937_64& rng) {
    id<MTLCommandQueue> q = ctx.queue();
    bool ok = true;

    // 1. GEMV variants (aligned, 2B-unaligned, odd-K unaligned, to_f32, add_residual)
    struct GemvCase { uint32_t N; uint32_t K; uint64_t w_off; bool to_f32; uint32_t add_res; const char* label; };
    const GemvCase gemv_cases[] = {
        {256,  2048, 0,  false, 0, "gemv_bf16_aligned(256x2048)"},
        {259,  2048, 6,  false, 1, "gemv_bf16_unaligned(off=6,res=1)"},
        {131,  2051, 3,  false, 0, "gemv_bf16_unaligned(oddK,off=3)"},
        {256,  2048, 0,  true,  0, "gemv_bf16_to_f32_aligned"},
        {257,  2048, 2,  true,  1, "gemv_bf16_to_f32_unaligned"},
    };

    for (const auto& c : gemv_cases) {
        auto W = make_random_bf16(static_cast<size_t>(c.N) * c.K, rng, 0.25);
        auto x = make_random_bf16(c.K, rng, 0.5);
        auto y_init = make_random_bf16(c.N, rng, 0.5);

        auto w_buf = ctx.alloc_shared(c.w_off + W.size() * 2, "gemv_w");
        std::memset(w_buf.contents(), 0, w_buf.size());
        std::memcpy(static_cast<uint8_t*>(w_buf.contents()) + c.w_off, W.data(), W.size() * 2);
        auto x_buf = ctx.alloc_shared(c.K * 2, "gemv_x");
        std::memcpy(x_buf.contents(), x.data(), x.size() * 2);

        size_t y_elem_bytes = c.to_f32 ? 4 : 2;
        auto y_buf = ctx.alloc_shared(c.N * y_elem_bytes, "gemv_y");
        if (c.to_f32) {
            float* yp = static_cast<float*>(y_buf.contents());
            for (uint32_t i = 0; i < c.N; ++i) yp[i] = static_cast<float>(bf16_bits_to_f64(y_init[i]));
        } else {
            std::memcpy(y_buf.contents(), y_init.data(), y_init.size() * 2);
        }

        const char* kname = qwen4::kernels::select_gemv_bf16_kernel(c.w_off, c.K, c.to_f32);
        qwen4::kernels::GemvParams p{c.w_off, c.K, c.N, c.add_res, 0};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline(kname)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(qwen4::kernels::gemv_threadgroups(c.N), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(qwen4::kernels::kGemvThreadsPerTG, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<double> ref(c.N, 0.0);
        for (uint32_t n = 0; n < c.N; ++n) {
            double acc = c.add_res ? bf16_bits_to_f64(y_init[n]) : 0.0;
            for (uint32_t k = 0; k < c.K; ++k) {
                acc += bf16_bits_to_f64(W[static_cast<size_t>(n) * c.K + k]) * bf16_bits_to_f64(x[k]);
            }
            ref[n] = acc;
        }
        if (c.to_f32) {
            ok &= check_f32_tol(c.label, static_cast<float*>(y_buf.contents()), ref, 2e-2, 5e-3);
        } else {
            ok &= check_bf16_tol(c.label, static_cast<uint16_t*>(y_buf.contents()), ref, 5e-2, 2e-2);
        }
    }

    // 2. Skinny GEMM (M=5) & Tiled GEMM (M=37, N=67, K=136 and M=64, N=512, K=512)
    struct GemmCase { uint32_t M; uint32_t N; uint32_t K; uint64_t w_off; bool skinny; bool to_f32; uint32_t add_res; const char* label; };
    const GemmCase gemm_cases[] = {
        {5,  259, 2048, 0, true,  false, 0, "gemm_skinny_bf16(5x259x2048)"},
        {4,  129, 512,  6, true,  true,  1, "gemm_skinny_f32(4x129x512,off6)"},
        {37, 67,  136,  6, false, false, 0, "gemm_tiled_bf16(37x67x136,off6)"},
        {64, 512, 512,  0, false, true,  1, "gemm_tiled_f32(64x512x512,res)"},
    };

    for (const auto& c : gemm_cases) {
        auto W = make_random_bf16(static_cast<size_t>(c.N) * c.K, rng, 0.2);
        auto A = make_random_bf16(static_cast<size_t>(c.M) * c.K, rng, 0.4);
        auto C_init = make_random_bf16(static_cast<size_t>(c.M) * c.N, rng, 0.3);

        auto w_buf = ctx.alloc_shared(c.w_off + W.size() * 2, "gemm_w");
        std::memset(w_buf.contents(), 0, w_buf.size());
        std::memcpy(static_cast<uint8_t*>(w_buf.contents()) + c.w_off, W.data(), W.size() * 2);
        auto a_buf = ctx.alloc_shared(A.size() * 2, "gemm_a");
        std::memcpy(a_buf.contents(), A.data(), A.size() * 2);

        size_t c_elem_bytes = c.to_f32 ? 4 : 2;
        auto c_buf = ctx.alloc_shared(static_cast<size_t>(c.M) * c.N * c_elem_bytes, "gemm_c");
        if (c.to_f32) {
            float* cp = static_cast<float*>(c_buf.contents());
            for (size_t i = 0; i < C_init.size(); ++i) cp[i] = static_cast<float>(bf16_bits_to_f64(C_init[i]));
        } else {
            std::memcpy(c_buf.contents(), C_init.data(), C_init.size() * 2);
        }

        qwen4::kernels::GemmParams p{c.w_off, c.M, c.N, c.K, c.add_res};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (c.skinny) {
            const char* kname = c.to_f32 ? qwen4::kernels::kKernelGemmSkinnyBf16ToF32 : qwen4::kernels::kKernelGemmSkinnyBf16;
            [enc setComputePipelineState:ctx.pipeline(kname)];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:a_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:c_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            uint32_t tgs = (c.N + qwen4::kernels::kGemmSkinnyRowsPerTG - 1U) / qwen4::kernels::kGemmSkinnyRowsPerTG;
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(qwen4::kernels::kGemmSkinnyThreadsPerTG, 1, 1)];
        } else {
            const char* kname = c.to_f32 ? qwen4::kernels::kKernelGemmTiledBf16ToF32 : qwen4::kernels::kKernelGemmTiledBf16;
            [enc setComputePipelineState:ctx.pipeline(kname)];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:a_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:c_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            uint32_t gx = (c.N + qwen4::kernels::kGemmTileN - 1U) / qwen4::kernels::kGemmTileN;
            uint32_t gy = (c.M + qwen4::kernels::kGemmTileM - 1U) / qwen4::kernels::kGemmTileM;
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(qwen4::kernels::kGemmTiledThreadsPerTG, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<double> ref(static_cast<size_t>(c.M) * c.N, 0.0);
        for (uint32_t m = 0; m < c.M; ++m) {
            for (uint32_t n = 0; n < c.N; ++n) {
                double acc = c.add_res ? bf16_bits_to_f64(C_init[static_cast<size_t>(m) * c.N + n]) : 0.0;
                for (uint32_t k = 0; k < c.K; ++k) {
                    acc += bf16_bits_to_f64(A[static_cast<size_t>(m) * c.K + k]) *
                           bf16_bits_to_f64(W[static_cast<size_t>(n) * c.K + k]);
                }
                ref[static_cast<size_t>(m) * c.N + n] = acc;
            }
        }
        if (c.to_f32) {
            ok &= check_f32_tol(c.label, static_cast<float*>(c_buf.contents()), ref, 2e-2, 1e-2);
        } else {
            ok &= check_bf16_tol(c.label, static_cast<uint16_t*>(c_buf.contents()), ref, 5e-2, 2e-2);
        }
    }

    return ok;
}

bool test_rope_silu_argmax(qwen4::MetalContext& ctx, std::mt19937_64& rng) {
    id<MTLCommandQueue> q = ctx.queue();
    bool ok = true;

    // 1. rope_bf16 (partial rotary_dim=64 on head_dim=256, theta=1e7, NeoX + pos_ids)
    for (uint32_t interleaved : {0U, 1U}) {
        const uint32_t M = 5, n_heads = 16, head_dim = 256, rotary_dim = 64;
        const float theta = 10000000.0f;
        auto x = make_random_bf16(M * n_heads * head_dim, rng, 1.0);
        std::vector<int32_t> pos_ids = {0, 17, 1023, 500000, 1048575};

        auto x_buf = ctx.alloc_shared(x.size() * 2, "rope_x");
        auto pos_buf = ctx.alloc_shared(pos_ids.size() * 4, "rope_pos");
        std::memcpy(x_buf.contents(), x.data(), x.size() * 2);
        std::memcpy(pos_buf.contents(), pos_ids.data(), pos_ids.size() * 4);

        qwen4::kernels::RopeParams p{M, n_heads, head_dim, rotary_dim, 0, theta, interleaved, 1};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelRopeBf16)];
        [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:pos_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(rotary_dim / 2, n_heads, M)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<double> ref(x.size());
        for (size_t i = 0; i < x.size(); ++i) ref[i] = bf16_bits_to_f64(x[i]);
        const uint32_t half = rotary_dim / 2;
        for (uint32_t m = 0; m < M; ++m) {
            double pos = static_cast<double>(pos_ids[m]);
            for (uint32_t h = 0; h < n_heads; ++h) {
                size_t base = (static_cast<size_t>(m) * n_heads + h) * head_dim;
                for (uint32_t k = 0; k < half; ++k) {
                    double inv_freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(k * 2) / rotary_dim);
                    double ang = pos * inv_freq;
                    double c = std::cos(ang), s = std::sin(ang);
                    uint32_t i0 = interleaved ? (k * 2) : k;
                    uint32_t i1 = interleaved ? (k * 2 + 1) : (k + half);
                    double x0 = ref[base + i0], x1 = ref[base + i1];
                    ref[base + i0] = x0 * c - x1 * s;
                    ref[base + i1] = x0 * s + x1 * c;
                }
            }
        }
        const char* lbl = interleaved ? "rope_bf16(interleaved,1M)" : "rope_bf16(neox_partial64,1M)";
        ok &= check_bf16_tol(lbl, static_cast<uint16_t*>(x_buf.contents()), ref, 5e-3, 1.5e-2);
    }

    // 2. silu_mul_bf16 & silu_mul_split_bf16
    {
        const uint32_t M = 3, inter = 512;
        auto gu = make_random_bf16(M * 2 * inter, rng, 1.5);
        auto g_split = make_random_bf16(M * inter, rng, 1.5);
        auto u_split = make_random_bf16(M * inter, rng, 1.5);

        auto gu_buf = ctx.alloc_shared(gu.size() * 2, "sm_gu");
        auto out1_buf = ctx.alloc_shared(M * inter * 2, "sm_o1");
        auto gs_buf = ctx.alloc_shared(g_split.size() * 2, "sm_gs");
        auto us_buf = ctx.alloc_shared(u_split.size() * 2, "sm_us");
        auto out2_buf = ctx.alloc_shared(M * inter * 2, "sm_o2");
        std::memcpy(gu_buf.contents(), gu.data(), gu.size() * 2);
        std::memcpy(gs_buf.contents(), g_split.data(), g_split.size() * 2);
        std::memcpy(us_buf.contents(), u_split.data(), u_split.size() * 2);

        qwen4::kernels::SiluMulParams p{M, inter};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelSiluMulBf16)];
        [enc setBuffer:gu_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:out1_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(inter, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelSiluMulSplitBf16)];
        [enc setBuffer:gs_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:us_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:out2_buf.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(inter, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<double> ref1(M * inter), ref2(M * inter);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < inter; ++i) {
                double g1 = bf16_bits_to_f64(gu[m * 2 * inter + i]);
                double u1 = bf16_bits_to_f64(gu[m * 2 * inter + inter + i]);
                ref1[m * inter + i] = (g1 / (1.0 + std::exp(-g1))) * u1;

                double g2 = bf16_bits_to_f64(g_split[m * inter + i]);
                double u2 = bf16_bits_to_f64(u_split[m * inter + i]);
                ref2[m * inter + i] = (g2 / (1.0 + std::exp(-g2))) * u2;
            }
        }
        ok &= check_bf16_tol("silu_mul_bf16", static_cast<uint16_t*>(out1_buf.contents()), ref1, 5e-3, 1.5e-2);
        ok &= check_bf16_tol("silu_mul_split_bf16", static_cast<uint16_t*>(out2_buf.contents()), ref2, 5e-3, 1.5e-2);
    }

    // 3. argmax_f32_stage1 + argmax_f32_stage2 (vocab=248320, row_idx=2, tie-break check)
    {
        const uint32_t vocab = 248320, M = 3, row_idx = 2;
        const uint32_t num_chunks = 256;
        auto logits_buf = ctx.alloc_shared(static_cast<size_t>(M) * vocab * 4, "argmax_logits");
        auto pvals_buf = ctx.alloc_shared(num_chunks * 4, "argmax_pv");
        auto pidxs_buf = ctx.alloc_shared(num_chunks * 4, "argmax_pi");
        auto out_buf = ctx.alloc_shared(M * 4, "argmax_out");

        float* lp = static_cast<float*>(logits_buf.contents());
        std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
        for (size_t i = 0; i < static_cast<size_t>(M) * vocab; ++i) lp[i] = dist(rng);

        // Plant deterministic tie at two indices in row 2 -> lowest index (12345) must win
        const int32_t expected_idx = 12345;
        lp[static_cast<size_t>(row_idx) * vocab + expected_idx] = 42.5f;
        lp[static_cast<size_t>(row_idx) * vocab + 240001] = 42.5f;

        qwen4::kernels::ArgmaxParams p{vocab, row_idx, num_chunks, 0};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelArgmaxF32Stage1)];
        [enc setBuffer:logits_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:pvals_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:pidxs_buf.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_chunks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(qwen4::kernels::kArgmaxThreadsPerTG, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelArgmaxF32Stage2)];
        [enc setBuffer:pvals_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:pidxs_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:out_buf.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(qwen4::kernels::kArgmaxThreadsPerTG, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        int32_t got = static_cast<int32_t*>(out_buf.contents())[row_idx];
        if (got != expected_idx) {
            fprintf(stderr, "[FAIL] argmax_f32: expected %d, got %d\n", expected_idx, got);
            ok = false;
        } else {
            printf("[PASS] %-34s idx=%d (vocab=%u, tie-break OK)\n", "argmax_f32_stage1+2", got, vocab);
        }
    }

    return ok;
}

bool test_hc_and_ple(qwen4::MetalContext& ctx, std::mt19937_64& rng) {
    id<MTLCommandQueue> q = ctx.queue();
    bool ok = true;

    const uint32_t M = 3, hc = 4, D = 2048, lowrank = 256;
    const uint32_t hcD = hc * D; // 8192

    auto emb = make_random_bf16(M * D, rng, 0.5);
    auto w_hc_norm = make_random_bf16(hcD, rng, 0.2);
    auto w_down = make_random_bf16(lowrank * hcD, rng, 0.15);
    auto w_up = make_random_bf16(hcD * lowrank, rng, 0.15);
    auto w_inj = make_random_bf16(hc * hcD, rng, 0.15);
    auto block_y = make_random_bf16(M * D, rng, 0.5);

    auto emb_b = ctx.alloc_shared(emb.size() * 2, "hc_emb");
    auto streams_b = ctx.alloc_shared(M * hcD * 2, "hc_streams");
    auto xhat_b = ctx.alloc_shared(M * hcD * 2, "hc_xhat");
    auto u_b = ctx.alloc_shared(M * lowrank * 2, "hc_u");
    auto hin_b = ctx.alloc_shared(M * D * 2, "hc_hin");
    auto beta_b = ctx.alloc_shared(M * hc * 4, "hc_beta");
    auto y_b = ctx.alloc_shared(block_y.size() * 2, "hc_y");
    std::memcpy(emb_b.contents(), emb.data(), emb.size() * 2);
    std::memcpy(y_b.contents(), block_y.data(), block_y.size() * 2);

    // Pack weights with 2-byte offset to also test unaligned paths
    const uint64_t off_norm = 6;
    const uint64_t off_down = off_norm + w_hc_norm.size() * 2 + 4;
    const uint64_t off_up   = off_down + w_down.size() * 2 + 2;
    const uint64_t off_inj  = off_up + w_up.size() * 2 + 6;
    auto w_buf = ctx.alloc_shared(off_inj + w_inj.size() * 2, "hc_w");
    uint8_t* wp = static_cast<uint8_t*>(w_buf.contents());
    std::memcpy(wp + off_norm, w_hc_norm.data(), w_hc_norm.size() * 2);
    std::memcpy(wp + off_down, w_down.data(), w_down.size() * 2);
    std::memcpy(wp + off_up,   w_up.data(),   w_up.size() * 2);
    std::memcpy(wp + off_inj,  w_inj.data(),  w_inj.size() * 2);

    qwen4::kernels::HcParams hp{0, M, hc, D, lowrank, 0.25f, 0};
    qwen4::kernels::RmsNormParams rnp{off_norm, M, hcD, 1e-6f, 1, 0, D};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelHcInitStreamsBf16)];
    [enc setBuffer:emb_b.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:streams_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBytes:&hp length:sizeof(hp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(D / 4, hc, M) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelGroupedRmsNormBf16)];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:streams_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:xhat_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBytes:&rnp length:sizeof(rnp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(hc, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    hp.w_offset = off_down;
    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelHcDownSiluBf16)];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:xhat_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:u_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(lowrank / 2, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    hp.w_offset = off_inj;
    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelHcInjectWeightBf16)];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:xhat_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:beta_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(hc, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    hp.w_offset = off_up;
    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelHcUpCombineBf16)];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:u_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:xhat_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBuffer:hin_b.mtl_buffer() offset:0 atIndex:3];
    [enc setBytes:&hp length:sizeof(hp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelHcPostInjectBf16)];
    [enc setBuffer:streams_b.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:y_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:beta_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(D / 4, hc, M) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::vector<double> ref_hin(M * D, 0.0), ref_streams(M * hcD, 0.0), ref_beta(M * hc, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<double> xhat(hcD);
        for (uint32_t c = 0; c < hc; ++c) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                double v = bf16_bits_to_f64(emb[m * D + d]);
                ref_streams[m * hcD + c * D + d] = v;
                ss += v * v;
            }
            double irms = 1.0 / std::sqrt(ss / D + 1e-6);
            for (uint32_t d = 0; d < D; ++d) {
                double v = bf16_bits_to_f64(emb[m * D + d]);
                double wv = 1.0 + bf16_bits_to_f64(w_hc_norm[c * D + d]);
                xhat[c * D + d] = (v * irms) * wv;
            }
        }
        std::vector<double> u(lowrank);
        for (uint32_t r = 0; r < lowrank; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0; k < hcD; ++k) {
                acc += xhat[k] * bf16_bits_to_f64(w_down[r * hcD + k]);
            }
            acc *= 0.25;
            u[r] = acc / (1.0 + std::exp(-acc));
        }
        for (uint32_t c = 0; c < hc; ++c) {
            double acc = 0.0;
            for (uint32_t k = 0; k < hcD; ++k) {
                acc += xhat[k] * bf16_bits_to_f64(w_inj[c * hcD + k]);
            }
            double b = 2.0 / (1.0 + std::exp(-(acc * 0.25)));
            ref_beta[m * hc + c] = b;
            for (uint32_t d = 0; d < D; ++d) {
                ref_streams[m * hcD + c * D + d] += b * bf16_bits_to_f64(block_y[m * D + d]);
            }
        }
        for (uint32_t d = 0; d < D; ++d) {
            double h_acc = 0.0;
            for (uint32_t c = 0; c < hc; ++c) {
                uint32_t row = c * D + d;
                double acc = 0.0;
                for (uint32_t r = 0; r < lowrank; ++r) {
                    acc += u[r] * bf16_bits_to_f64(w_up[row * lowrank + r]);
                }
                double alpha = 1.0 / (1.0 + std::exp(-acc));
                h_acc += alpha * xhat[row];
            }
            ref_hin[m * D + d] = h_acc * 0.25;
        }
    }
    ok &= check_f32_tol("hc_inject_weight_bf16", static_cast<float*>(beta_b.contents()), ref_beta, 5e-3, 1e-2);
    ok &= check_bf16_tol("hc_up_combine_bf16", static_cast<uint16_t*>(hin_b.contents()), ref_hin, 3e-2, 3e-2);
    ok &= check_bf16_tol("hc_post_inject_bf16", static_cast<uint16_t*>(streams_b.contents()), ref_streams, 3e-2, 3e-2);

    // PLE gate + dilation=3 conv1d decode vs prefill
    {
        const uint32_t Mp = 6;
        auto K_p = make_random_bf16(Mp * hcD, rng, 0.5);
        auto Q_p = make_random_bf16(Mp * hcD, rng, 0.5);
        auto V_p = make_random_bf16(Mp * D, rng, 0.5);
        auto Gnorm_p = make_random_bf16(Mp * hcD, rng, 0.5);
        auto X1_init = make_random_bf16(Mp * hcD, rng, 0.5);
        auto w_conv = make_random_bf16(hcD * 4, rng, 0.25);

        auto Kb = ctx.alloc_shared(K_p.size() * 2, "ple_k");
        auto Qb = ctx.alloc_shared(Q_p.size() * 2, "ple_q");
        auto Vb = ctx.alloc_shared(V_p.size() * 2, "ple_v");
        auto Gb = ctx.alloc_shared(Mp * hcD * 2, "ple_g");
        auto Gnb = ctx.alloc_shared(Gnorm_p.size() * 2, "ple_gn");
        auto wc_b = ctx.alloc_shared(w_conv.size() * 2, "ple_wc");
        auto st_dec = ctx.alloc_shared(9 * hcD * 2, "ple_sd");
        auto st_pre = ctx.alloc_shared(9 * hcD * 2, "ple_sp");
        auto x1_dec = ctx.alloc_shared(X1_init.size() * 2, "ple_xd");
        auto x1_pre = ctx.alloc_shared(X1_init.size() * 2, "ple_xp");
        auto ckpt_b = ctx.alloc_shared(Mp * 9 * hcD * 2, "ple_ckpt");
        std::memcpy(Kb.contents(), K_p.data(), K_p.size() * 2);
        std::memcpy(Qb.contents(), Q_p.data(), Q_p.size() * 2);
        std::memcpy(Vb.contents(), V_p.data(), V_p.size() * 2);
        std::memcpy(Gnb.contents(), Gnorm_p.data(), Gnorm_p.size() * 2);
        std::memcpy(wc_b.contents(), w_conv.data(), w_conv.size() * 2);
        std::memset(st_dec.contents(), 0, st_dec.size());
        std::memset(st_pre.contents(), 0, st_pre.size());
        std::memcpy(x1_dec.contents(), X1_init.data(), X1_init.size() * 2);
        std::memcpy(x1_pre.contents(), X1_init.data(), X1_init.size() * 2);

        qwen4::kernels::PleGateParams pgp{Mp, hc, D, 1.0f / std::sqrt(static_cast<float>(D))};
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        [enc2 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelPleGateBf16)];
        [enc2 setBuffer:Kb.mtl_buffer() offset:0 atIndex:0];
        [enc2 setBuffer:Qb.mtl_buffer() offset:0 atIndex:1];
        [enc2 setBuffer:Vb.mtl_buffer() offset:0 atIndex:2];
        [enc2 setBuffer:Gb.mtl_buffer() offset:0 atIndex:3];
        [enc2 setBytes:&pgp length:sizeof(pgp) atIndex:4];
        [enc2 dispatchThreadgroups:MTLSizeMake(hc, Mp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Prefill conv1d
        qwen4::kernels::PleConvParams pcp_pre{0, Mp, hcD, 0, 1};
        [enc2 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelPleConv1dPrefillBf16)];
        [enc2 setBuffer:wc_b.mtl_buffer() offset:0 atIndex:0];
        [enc2 setBuffer:Gb.mtl_buffer() offset:0 atIndex:1];
        [enc2 setBuffer:Gnb.mtl_buffer() offset:0 atIndex:2];
        [enc2 setBuffer:st_pre.mtl_buffer() offset:0 atIndex:3];
        [enc2 setBuffer:x1_pre.mtl_buffer() offset:0 atIndex:4];
        [enc2 setBuffer:ckpt_b.mtl_buffer() offset:0 atIndex:5];
        [enc2 setBytes:&pcp_pre length:sizeof(pcp_pre) atIndex:6];
        [enc2 dispatchThreads:MTLSizeMake(hcD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Step-by-step decode conv1d
        [enc2 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelPleConv1dDecodeBf16)];
        for (uint32_t m = 0; m < Mp; ++m) {
            qwen4::kernels::PleConvParams pcp_dec{0, 1, hcD, m % 9U, 0};
            [enc2 setBuffer:wc_b.mtl_buffer() offset:0 atIndex:0];
            [enc2 setBuffer:Gb.mtl_buffer() offset:m * hcD * 2 atIndex:1];
            [enc2 setBuffer:Gnb.mtl_buffer() offset:m * hcD * 2 atIndex:2];
            [enc2 setBuffer:st_dec.mtl_buffer() offset:0 atIndex:3];
            [enc2 setBuffer:x1_dec.mtl_buffer() offset:m * hcD * 2 atIndex:4];
            [enc2 setBuffer:ckpt_b.mtl_buffer() offset:0 atIndex:5];
            [enc2 setBytes:&pcp_dec length:sizeof(pcp_dec) atIndex:6];
            [enc2 dispatchThreads:MTLSizeMake(hcD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];

        std::vector<double> ref_x1(Mp * hcD);
        for (uint32_t m = 0; m < Mp; ++m) {
            std::vector<double> g_row(hcD);
            for (uint32_t c = 0; c < hc; ++c) {
                double s = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    s += bf16_bits_to_f64(K_p[m * hcD + c * D + d]) * bf16_bits_to_f64(Q_p[m * hcD + c * D + d]);
                }
                s /= std::sqrt(static_cast<double>(D));
                double gt = (s >= 0.0 ? 1.0 : -1.0) * std::sqrt(std::max(std::abs(s), 1e-6));
                double gate = 1.0 / (1.0 + std::exp(-gt));
                for (uint32_t d = 0; d < D; ++d) g_row[c * D + d] = gate * bf16_bits_to_f64(V_p[m * D + d]);
            }
            for (uint32_t d = 0; d < hcD; ++d) {
                double conv_acc = 0.0;
                for (uint32_t k = 0; k < 4; ++k) {
                    int src_t = static_cast<int>(m) - static_cast<int>((3 - k) * 3);
                    if (src_t >= 0) {
                        conv_acc += bf16_bits_to_f64(w_conv[d * 4 + k]) * bf16_bits_to_f64(Gnorm_p[src_t * hcD + d]);
                    }
                }
                double cval = conv_acc / (1.0 + std::exp(-conv_acc));
                ref_x1[m * hcD + d] = bf16_bits_to_f64(X1_init[m * hcD + d]) + g_row[d] + cval;
            }
        }
        ok &= check_bf16_tol("ple_gate+conv1d_decode", static_cast<uint16_t*>(x1_dec.contents()), ref_x1, 3e-2, 3e-2);
        ok &= check_bf16_tol("ple_gate+conv1d_prefill", static_cast<uint16_t*>(x1_pre.contents()), ref_x1, 3e-2, 3e-2);
    }

    return ok;
}

bool test_moe_kernels(qwen4::MetalContext& ctx, std::mt19937_64& rng) {
    id<MTLCommandQueue> q = ctx.queue();
    bool ok = true;

    const uint32_t M = 5, E = 256, top_k = 8, Dt = 256, it = 64;
    auto xt = make_random_bf16(M * Dt, rng, 0.4);
    auto wrt = make_random_bf16(E * Dt, rng, 0.2);
    auto wgut = make_random_bf16(E * 2 * it * Dt, rng, 0.15);
    auto wdnt = make_random_bf16(E * Dt * it, rng, 0.15);
    auto wsg = make_random_bf16(it * Dt, rng, 0.15);
    auto wsu = make_random_bf16(it * Dt, rng, 0.15);
    auto wsd = make_random_bf16(Dt * it, rng, 0.15);
    auto wsgs = make_random_bf16(Dt, rng, 0.2);

    const uint64_t off_r = 6;
    const uint64_t off_gu = off_r + wrt.size() * 2 + 4;
    const uint64_t off_dn = off_gu + wgut.size() * 2 + 2;
    const uint64_t off_sg = off_dn + wdnt.size() * 2 + 6;
    const uint64_t off_su = off_sg + wsg.size() * 2 + 2;
    const uint64_t off_sd = off_su + wsu.size() * 2 + 4;
    const uint64_t off_sgs = off_sd + wsd.size() * 2 + 2;

    auto w_buf = ctx.alloc_shared(off_sgs + wsgs.size() * 2, "moe_w");
    uint8_t* wp = static_cast<uint8_t*>(w_buf.contents());
    std::memcpy(wp + off_r, wrt.data(), wrt.size() * 2);
    std::memcpy(wp + off_gu, wgut.data(), wgut.size() * 2);
    std::memcpy(wp + off_dn, wdnt.data(), wdnt.size() * 2);
    std::memcpy(wp + off_sg, wsg.data(), wsg.size() * 2);
    std::memcpy(wp + off_su, wsu.data(), wsu.size() * 2);
    std::memcpy(wp + off_sd, wsd.data(), wsd.size() * 2);
    std::memcpy(wp + off_sgs, wsgs.data(), wsgs.size() * 2);

    auto x_b = ctx.alloc_shared(xt.size() * 2, "moe_x");
    std::memcpy(x_b.contents(), xt.data(), xt.size() * 2);
    auto logits_b = ctx.alloc_shared(M * E * 4, "moe_logits");
    auto ids_b = ctx.alloc_shared(M * top_k * 4, "moe_ids");
    auto wts_b = ctx.alloc_shared(M * top_k * 4, "moe_wts");
    auto moe_inter_dec_b = ctx.alloc_shared(top_k * it * 2, "moe_id");
    auto sh_inter_b = ctx.alloc_shared(M * it * 2, "moe_si");
    auto sh_gate_b = ctx.alloc_shared(M * 4, "moe_sg");
    auto out_dec_b = ctx.alloc_shared(Dt * 2, "moe_od");

    auto cnts_b = ctx.alloc_shared(E * 4, "moe_cnt");
    auto offs_b = ctx.alloc_shared((E + 1) * 4, "moe_off");
    auto slots_b = ctx.alloc_shared(M * top_k * 4, "moe_slots");
    auto slot_inter_b = ctx.alloc_shared(M * top_k * it * 2, "moe_sli");
    auto slot_out_b = ctx.alloc_shared(M * top_k * Dt * 2, "moe_slo");
    auto sh_out_b = ctx.alloc_shared(M * Dt * 2, "moe_sho");
    auto out_bat_b = ctx.alloc_shared(M * Dt * 2, "moe_ob");

    qwen4::kernels::MoeRouterParams rp{off_r, M, E, Dt, top_k};
    qwen4::kernels::MoeExpertParams ep{off_gu, off_sg, off_su, off_sgs, M, E, top_k, Dt, it, 0};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeRouterLogitsF32)];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:x_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:logits_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(E / 2, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeSoftmaxTopk8F32)];
    [enc setBuffer:logits_b.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:ids_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:wts_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Shared expert SwiGLU (for all M)
    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeSharedSwigluBf16)];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:x_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:sh_inter_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBuffer:sh_gate_b.mtl_buffer() offset:0 atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:5];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(it / 4 + 1, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // Decode M=1 path on token 0
    {
        qwen4::kernels::MoeExpertParams ep_dec = ep;
        ep_dec.M = 1;
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeDecodeGateUpSwiglu)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:x_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:ids_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:moe_inter_dec_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBytes:&ep_dec length:sizeof(ep_dec) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(it / 4, top_k, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        ep_dec.w_offset = off_dn;
        ep_dec.shared_w_offset = off_sd;
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeDecodeDownAccum)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:moe_inter_dec_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:ids_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:wts_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:sh_inter_b.mtl_buffer() offset:0 atIndex:4];
        [enc setBuffer:sh_gate_b.mtl_buffer() offset:0 atIndex:5];
        [enc setBuffer:out_dec_b.mtl_buffer() offset:0 atIndex:6];
        [enc setBytes:&ep_dec length:sizeof(ep_dec) atIndex:7];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Dt / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Batched Union-of-Experts path (M=5)
    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeBuildWorklistU32)];
    [enc setBuffer:ids_b.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:cnts_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:offs_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBuffer:slots_b.mtl_buffer() offset:0 atIndex:3];
    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    ep.w_offset = off_gu;
    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeUnionGateUpSwiglu)];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:x_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:cnts_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBuffer:offs_b.mtl_buffer() offset:0 atIndex:3];
    [enc setBuffer:slots_b.mtl_buffer() offset:0 atIndex:4];
    [enc setBuffer:slot_inter_b.mtl_buffer() offset:0 atIndex:5];
    [enc setBytes:&ep length:sizeof(ep) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(it / 4, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    ep.w_offset = off_dn;
    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeUnionDownBf16)];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:slot_inter_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:cnts_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBuffer:offs_b.mtl_buffer() offset:0 atIndex:3];
    [enc setBuffer:slots_b.mtl_buffer() offset:0 atIndex:4];
    [enc setBuffer:slot_out_b.mtl_buffer() offset:0 atIndex:5];
    [enc setBytes:&ep length:sizeof(ep) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Dt / 8, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    qwen4::kernels::GemmParams gp_sh{off_sd, M, Dt, it, 0};
    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelGemmSkinnyBf16)];
    [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:sh_inter_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:sh_out_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBytes:&gp_sh length:sizeof(gp_sh) atIndex:3];
    const uint32_t sh_tgs = (Dt + qwen4::kernels::kGemmSkinnyRowsPerTG - 1U) / qwen4::kernels::kGemmSkinnyRowsPerTG;
    [enc dispatchThreadgroups:MTLSizeMake(sh_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(qwen4::kernels::kGemmSkinnyThreadsPerTG, 1, 1)];

    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeWeightedReduceBf16)];
    [enc setBuffer:slot_out_b.mtl_buffer() offset:0 atIndex:0];
    [enc setBuffer:wts_b.mtl_buffer() offset:0 atIndex:1];
    [enc setBuffer:sh_out_b.mtl_buffer() offset:0 atIndex:2];
    [enc setBuffer:sh_gate_b.mtl_buffer() offset:0 atIndex:3];
    [enc setBuffer:out_bat_b.mtl_buffer() offset:0 atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(Dt, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    // CPU FP64 Reference
    std::vector<double> ref_moe(M * Dt, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<double> rlog(E);
        double mx = -1e30;
        for (uint32_t e = 0; e < E; ++e) {
            double acc = 0.0;
            for (uint32_t d = 0; d < Dt; ++d) acc += bf16_bits_to_f64(wrt[e * Dt + d]) * bf16_bits_to_f64(xt[m * Dt + d]);
            rlog[e] = acc;
            mx = std::max(mx, acc);
        }
        std::vector<std::pair<double, int32_t>> probs(E);
        double esum = 0.0;
        for (uint32_t e = 0; e < E; ++e) { probs[e] = {std::exp(rlog[e] - mx), static_cast<int32_t>(e)}; esum += probs[e].first; }
        for (uint32_t e = 0; e < E; ++e) probs[e].first /= esum;
        std::sort(probs.begin(), probs.end(), [](auto& a, auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        double wsum = 0.0;
        for (uint32_t k = 0; k < top_k; ++k) wsum += probs[k].first;
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t e = probs[k].second;
            double wk = probs[k].first / wsum;
            std::vector<double> act(it);
            for (uint32_t j = 0; j < it; ++j) {
                double g = 0.0, u = 0.0;
                for (uint32_t d = 0; d < Dt; ++d) {
                    double xv = bf16_bits_to_f64(xt[m * Dt + d]);
                    g += bf16_bits_to_f64(wgut[(e * 2 * it + j) * Dt + d]) * xv;
                    u += bf16_bits_to_f64(wgut[(e * 2 * it + it + j) * Dt + d]) * xv;
                }
                act[j] = (g / (1.0 + std::exp(-g))) * u;
            }
            for (uint32_t d = 0; d < Dt; ++d) {
                double acc = 0.0;
                for (uint32_t j = 0; j < it; ++j) acc += bf16_bits_to_f64(wdnt[(e * Dt + d) * it + j]) * act[j];
                ref_moe[m * Dt + d] += wk * acc;
            }
        }
        std::vector<double> sh_act(it);
        for (uint32_t j = 0; j < it; ++j) {
            double g = 0.0, u = 0.0;
            for (uint32_t d = 0; d < Dt; ++d) {
                double xv = bf16_bits_to_f64(xt[m * Dt + d]);
                g += bf16_bits_to_f64(wsg[j * Dt + d]) * xv;
                u += bf16_bits_to_f64(wsu[j * Dt + d]) * xv;
            }
            sh_act[j] = (g / (1.0 + std::exp(-g))) * u;
        }
        double gs_dot = 0.0;
        for (uint32_t d = 0; d < Dt; ++d) gs_dot += bf16_bits_to_f64(wsgs[d]) * bf16_bits_to_f64(xt[m * Dt + d]);
        double sg = 1.0 / (1.0 + std::exp(-gs_dot));
        for (uint32_t d = 0; d < Dt; ++d) {
            double acc = 0.0;
            for (uint32_t j = 0; j < it; ++j) acc += bf16_bits_to_f64(wsd[d * it + j]) * sh_act[j];
            ref_moe[m * Dt + d] += sg * acc;
        }
        if (m == 0) {
            (void)wsum;
        }
    }
    std::vector<double> ref_tok0(ref_moe.begin(), ref_moe.begin() + Dt);
    ok &= check_bf16_tol("moe_decode_full(M=1)", static_cast<uint16_t*>(out_dec_b.contents()), ref_tok0, 5e-2, 3e-2);
    ok &= check_bf16_tol("moe_union_batched(M=5)", static_cast<uint16_t*>(out_bat_b.contents()), ref_moe, 5e-2, 3e-2);

    // Indirect active-only MoE union check (moe_build_active_worklist_u32 + *_active_bf16)
    {
        auto act_exp_b = ctx.alloc_shared(E * 4, "moe_act_e");
        auto ind_args_b = ctx.alloc_shared(32, "moe_ind");
        auto act_inter_b = ctx.alloc_shared(M * top_k * it * 2, "moe_acti");
        auto act_slot_out_b = ctx.alloc_shared(M * top_k * Dt * 2, "moe_actso");
        auto out_act_b = ctx.alloc_shared(M * Dt * 2, "moe_acto");

        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];

        [enc2 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeBuildActiveWorklistU32)];
        [enc2 setBuffer:ids_b.mtl_buffer() offset:0 atIndex:0];
        [enc2 setBuffer:cnts_b.mtl_buffer() offset:0 atIndex:1];
        [enc2 setBuffer:offs_b.mtl_buffer() offset:0 atIndex:2];
        [enc2 setBuffer:slots_b.mtl_buffer() offset:0 atIndex:3];
        [enc2 setBuffer:act_exp_b.mtl_buffer() offset:0 atIndex:4];
        [enc2 setBuffer:ind_args_b.mtl_buffer() offset:0 atIndex:5];
        [enc2 setBytes:&rp length:sizeof(rp) atIndex:6];
        [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ep.w_offset = off_gu;
        [enc2 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeUnionGateUpActive)];
        [enc2 setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc2 setBuffer:x_b.mtl_buffer() offset:0 atIndex:1];
        [enc2 setBuffer:cnts_b.mtl_buffer() offset:0 atIndex:2];
        [enc2 setBuffer:offs_b.mtl_buffer() offset:0 atIndex:3];
        [enc2 setBuffer:slots_b.mtl_buffer() offset:0 atIndex:4];
        [enc2 setBuffer:act_inter_b.mtl_buffer() offset:0 atIndex:5];
        [enc2 setBytes:&ep length:sizeof(ep) atIndex:6];
        [enc2 setBuffer:act_exp_b.mtl_buffer() offset:0 atIndex:7];
        [enc2 dispatchThreadgroupsWithIndirectBuffer:ind_args_b.mtl_buffer()
                                 indirectBufferOffset:0
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        ep.w_offset = off_dn;
        [enc2 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeUnionDownActiveBf16)];
        [enc2 setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc2 setBuffer:act_inter_b.mtl_buffer() offset:0 atIndex:1];
        [enc2 setBuffer:cnts_b.mtl_buffer() offset:0 atIndex:2];
        [enc2 setBuffer:offs_b.mtl_buffer() offset:0 atIndex:3];
        [enc2 setBuffer:slots_b.mtl_buffer() offset:0 atIndex:4];
        [enc2 setBuffer:act_slot_out_b.mtl_buffer() offset:0 atIndex:5];
        [enc2 setBytes:&ep length:sizeof(ep) atIndex:6];
        [enc2 setBuffer:act_exp_b.mtl_buffer() offset:0 atIndex:7];
        [enc2 dispatchThreadgroupsWithIndirectBuffer:ind_args_b.mtl_buffer()
                                 indirectBufferOffset:16
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc2 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMoeWeightedReduceBf16)];
        [enc2 setBuffer:act_slot_out_b.mtl_buffer() offset:0 atIndex:0];
        [enc2 setBuffer:wts_b.mtl_buffer() offset:0 atIndex:1];
        [enc2 setBuffer:sh_out_b.mtl_buffer() offset:0 atIndex:2];
        [enc2 setBuffer:sh_gate_b.mtl_buffer() offset:0 atIndex:3];
        [enc2 setBuffer:out_act_b.mtl_buffer() offset:0 atIndex:4];
        [enc2 setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc2 dispatchThreads:MTLSizeMake(Dt, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];

        const uint16_t* ob = static_cast<const uint16_t*>(out_bat_b.contents());
        std::vector<double> ref_act(M * Dt);
        for (size_t i = 0; i < ref_act.size(); ++i) ref_act[i] = bf16_bits_to_f64(ob[i]);
        ok &= check_bf16_tol("moe_union_active(M=5)", static_cast<uint16_t*>(out_act_b.contents()), ref_act, 1e-6, 1e-6);
    }
    return ok;
}

bool test_deltanet_kernels(qwen4::MetalContext& ctx, std::mt19937_64& rng) {
    id<MTLCommandQueue> q = ctx.queue();
    bool ok = true;

    // Test M=135 (>2 chunks of 64) comparing Decode (135 steps) vs Chunked Prefill vs FP64,
    // plus Verify (M=5) with checkpoints!
    const uint32_t M = 135, nkh = 16, nvh = 32, hd = 128, conv_dim = 8192;
    auto mixed_qkv = make_random_bf16(M * conv_dim, rng, 0.35);
    auto z_in = make_random_bf16(M * nvh * hd, rng, 0.5);
    auto a_in = make_random_bf16(M * nvh, rng, 0.4);
    auto b_in = make_random_bf16(M * nvh, rng, 0.4);
    auto w_conv = make_random_bf16(conv_dim * 4, rng, 0.25);
    auto A_log = make_random_bf16(nvh, rng, 0.4);
    auto dt_bias = make_random_bf16(nvh, rng, 0.2);
    auto norm_w = make_random_bf16(hd, rng, 0.3);

    const uint64_t off_conv = 2;
    const uint64_t off_alog = off_conv + w_conv.size() * 2 + 4;
    const uint64_t off_dt   = off_alog + A_log.size() * 2 + 2;
    const uint64_t off_nw   = off_dt + dt_bias.size() * 2 + 6;
    auto w_buf = ctx.alloc_shared(off_nw + norm_w.size() * 2, "dn_w");
    uint8_t* wp = static_cast<uint8_t*>(w_buf.contents());
    std::memcpy(wp + off_conv, w_conv.data(), w_conv.size() * 2);
    std::memcpy(wp + off_alog, A_log.data(), A_log.size() * 2);
    std::memcpy(wp + off_dt,   dt_bias.data(), dt_bias.size() * 2);
    std::memcpy(wp + off_nw,   norm_w.data(), norm_w.size() * 2);

    auto qkv_b = ctx.alloc_shared(mixed_qkv.size() * 2, "dn_qkv");
    auto z_b = ctx.alloc_shared(z_in.size() * 2, "dn_z");
    auto a_b = ctx.alloc_shared(a_in.size() * 2, "dn_a");
    auto b_b = ctx.alloc_shared(b_in.size() * 2, "dn_b");
    std::memcpy(qkv_b.contents(), mixed_qkv.data(), mixed_qkv.size() * 2);
    std::memcpy(z_b.contents(), z_in.data(), z_in.size() * 2);
    std::memcpy(a_b.contents(), a_in.data(), a_in.size() * 2);
    std::memcpy(b_b.contents(), b_in.data(), b_in.size() * 2);

    const size_t S_bytes = static_cast<size_t>(nvh) * hd * hd * 4;
    const size_t o_bytes = static_cast<size_t>(M) * nvh * hd * 4;
    const size_t out_bytes = static_cast<size_t>(M) * nvh * hd * 2;

    // Decode buffers
    auto cs_dec = ctx.alloc_shared(3 * conv_dim * 2, "dn_cs_dec");
    auto co_dec = ctx.alloc_shared(M * conv_dim * 2, "dn_co_dec");
    auto S_dec = ctx.alloc_shared(S_bytes, "dn_S_dec");
    auto o_dec = ctx.alloc_shared(o_bytes, "dn_o_dec");
    auto out_dec = ctx.alloc_shared(out_bytes, "dn_out_dec");
    std::memset(cs_dec.contents(), 0, cs_dec.size());
    std::memset(S_dec.contents(), 0, S_dec.size());

    // Prefill buffers
    auto cs_pre = ctx.alloc_shared(3 * conv_dim * 2, "dn_cs_pre");
    auto co_pre = ctx.alloc_shared(M * conv_dim * 2, "dn_co_pre");
    auto qn_buf = ctx.alloc_shared(o_bytes, "dn_qn");
    auto kn_buf = ctx.alloc_shared(o_bytes, "dn_kn");
    auto u_buf  = ctx.alloc_shared(o_bytes, "dn_u");
    auto w_tmp  = ctx.alloc_shared(o_bytes, "dn_wt");
    auto gam_b  = ctx.alloc_shared(M * nvh * 4, "dn_gam");
    auto S_pre  = ctx.alloc_shared(S_bytes, "dn_S_pre");
    auto o_pre  = ctx.alloc_shared(o_bytes, "dn_o_pre");
    auto out_pre = ctx.alloc_shared(out_bytes, "dn_out_pre");
    std::memset(cs_pre.contents(), 0, cs_pre.size());
    std::memset(S_pre.contents(), 0, S_pre.size());

    qwen4::kernels::DeltaStateParams dsp{off_alog, off_dt, off_nw, M, nkh, nvh, hd, 1e-6f, 0, 64, 0};

    // Run Chunked Prefill
    {
        qwen4::kernels::DeltaConvParams dcp{off_conv, M, conv_dim, 0, 0};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaConv1dPrefillBf16)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:qkv_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:cs_pre.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:co_pre.mtl_buffer() offset:0 atIndex:3];
        [enc setBytes:&dcp length:sizeof(dcp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaChunkPrepareF32)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:co_pre.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:a_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:b_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:qn_buf.mtl_buffer() offset:0 atIndex:4];
        [enc setBuffer:kn_buf.mtl_buffer() offset:0 atIndex:5];
        [enc setBuffer:u_buf.mtl_buffer() offset:0 atIndex:6];
        [enc setBuffer:w_tmp.mtl_buffer() offset:0 atIndex:7];
        [enc setBuffer:gam_b.mtl_buffer() offset:0 atIndex:8];
        [enc setBytes:&dsp length:sizeof(dsp) atIndex:9];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, nvh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaChunkRecurrenceF32)];
        [enc setBuffer:qn_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:kn_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:u_buf.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:w_tmp.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:gam_b.mtl_buffer() offset:0 atIndex:4];
        [enc setBuffer:S_pre.mtl_buffer() offset:0 atIndex:5];
        [enc setBuffer:o_pre.mtl_buffer() offset:0 atIndex:6];
        [enc setBytes:&dsp length:sizeof(dsp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(4, nvh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaNormGatedBf16)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:o_pre.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:z_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:out_pre.mtl_buffer() offset:0 atIndex:3];
        [enc setBytes:&dsp length:sizeof(dsp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nvh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    // Run 135 Decode steps
    {
        qwen4::kernels::DeltaStateParams dsp1 = dsp;
        dsp1.M = 1;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t m = 0; m < M; ++m) {
            qwen4::kernels::DeltaConvParams dcp{off_conv, 1, conv_dim, m % 3U, 0};
            [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaConv1dDecodeBf16)];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:qkv_b.mtl_buffer() offset:m * conv_dim * 2 atIndex:1];
            [enc setBuffer:cs_dec.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:co_dec.mtl_buffer() offset:m * conv_dim * 2 atIndex:3];
            [enc setBytes:&dcp length:sizeof(dcp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaStateDecodeBf16)];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:co_dec.mtl_buffer() offset:m * conv_dim * 2 atIndex:1];
            [enc setBuffer:a_b.mtl_buffer() offset:m * nvh * 2 atIndex:2];
            [enc setBuffer:b_b.mtl_buffer() offset:m * nvh * 2 atIndex:3];
            [enc setBuffer:S_dec.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:o_dec.mtl_buffer() offset:m * nvh * hd * 4 atIndex:5];
            [enc setBytes:&dsp1 length:sizeof(dsp1) atIndex:6];
            [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(4, nvh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaNormGatedBf16)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:o_dec.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:z_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:out_dec.mtl_buffer() offset:0 atIndex:3];
        [enc setBytes:&dsp length:sizeof(dsp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nvh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    // Run Verify (M=5) on first 5 tokens with save_ckpt=1 and compare to Decode's first 5 tokens
    {
        const uint32_t Mv = 5;
        auto cs_ver = ctx.alloc_shared(3 * conv_dim * 2, "dn_cs_ver");
        auto cs_ck  = ctx.alloc_shared(Mv * 3 * conv_dim * 2, "dn_cs_ck");
        auto co_ver = ctx.alloc_shared(Mv * conv_dim * 2, "dn_co_ver");
        auto S_ver  = ctx.alloc_shared(S_bytes, "dn_S_ver");
        auto S_ck   = ctx.alloc_shared(Mv * S_bytes, "dn_S_ck");
        auto o_ver  = ctx.alloc_shared(Mv * nvh * hd * 4, "dn_o_ver");
        auto out_ver = ctx.alloc_shared(Mv * nvh * hd * 2, "dn_out_ver");
        std::memset(cs_ver.contents(), 0, cs_ver.size());
        std::memset(S_ver.contents(), 0, S_ver.size());

        qwen4::kernels::DeltaConvParams dcpv{off_conv, Mv, conv_dim, 0, 1};
        qwen4::kernels::DeltaStateParams dspv = dsp;
        dspv.M = Mv;
        dspv.save_ckpt = 1;

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaConv1dVerifyBf16)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:qkv_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:cs_ver.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:co_ver.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:cs_ck.mtl_buffer() offset:0 atIndex:4];
        [enc setBytes:&dcpv length:sizeof(dcpv) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaStateVerifyF32)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:co_ver.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:a_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:b_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:S_ver.mtl_buffer() offset:0 atIndex:4];
        [enc setBuffer:o_ver.mtl_buffer() offset:0 atIndex:5];
        [enc setBuffer:S_ck.mtl_buffer() offset:0 atIndex:6];
        [enc setBytes:&dspv length:sizeof(dspv) atIndex:7];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(4, nvh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelDeltaNormGatedBf16)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:o_ver.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:z_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:out_ver.mtl_buffer() offset:0 atIndex:3];
        [enc setBytes:&dspv length:sizeof(dspv) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nvh, Mv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const uint16_t* od = static_cast<uint16_t*>(out_dec.contents());
        std::vector<double> dec5(Mv * nvh * hd);
        for (size_t i = 0; i < dec5.size(); ++i) dec5[i] = bf16_bits_to_f64(od[i]);
        ok &= check_bf16_tol("deltanet_verify(M=5)_vs_dec", static_cast<uint16_t*>(out_ver.contents()), dec5, 5e-3, 1e-2);
    }

    // FP64 reference for full 135 tokens + final state S
    std::vector<double> ref_out(M * nvh * hd, 0.0);
    std::vector<double> ref_S(nvh * hd * hd, 0.0);
    {
        const double inv_sqrt_dk = 1.0 / std::sqrt(static_cast<double>(hd));
        std::vector<double> ring(3 * conv_dim, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<double> cout(conv_dim, 0.0);
            uint32_t r0 = m % 3U, r1 = (m + 1U) % 3U, r2 = (m + 2U) % 3U;
            for (uint32_t d = 0; d < conv_dim; ++d) {
                double x3 = bf16_bits_to_f64(mixed_qkv[m * conv_dim + d]);
                double acc = bf16_bits_to_f64(w_conv[d * 4 + 0]) * ring[r0 * conv_dim + d]
                           + bf16_bits_to_f64(w_conv[d * 4 + 1]) * ring[r1 * conv_dim + d]
                           + bf16_bits_to_f64(w_conv[d * 4 + 2]) * ring[r2 * conv_dim + d]
                           + bf16_bits_to_f64(w_conv[d * 4 + 3]) * x3;
                ring[r0 * conv_dim + d] = x3;
                cout[d] = bf16_bits_to_f64(f64_to_bf16_bits(acc / (1.0 + std::exp(-acc))));
            }
            for (uint32_t vh = 0; vh < nvh; ++vh) {
                uint32_t kh = vh >> 1;
                double qs = 0.0, ks = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    double qv = cout[kh * hd + d], kv = cout[2048 + kh * hd + d];
                    qs += qv * qv; ks += kv * kv;
                }
                double q_scale = inv_sqrt_dk / std::sqrt(qs + 1e-6);
                double k_scale = 1.0 / std::sqrt(ks + 1e-6);
                double av = bf16_bits_to_f64(a_in[m * nvh + vh]) + bf16_bits_to_f64(dt_bias[vh]);
                double sp = (av > 20.0) ? av : std::log1p(std::exp(av));
                double decay = std::exp(-std::exp(bf16_bits_to_f64(A_log[vh])) * sp);
                double beta = 1.0 / (1.0 + std::exp(-bf16_bits_to_f64(b_in[m * nvh + vh])));

                double* Sh = &ref_S[vh * hd * hd];
                std::vector<double> o(hd, 0.0);
                double o_ss = 0.0;
                for (uint32_t dv = 0; dv < hd; ++dv) {
                    double m_dv = 0.0;
                    for (uint32_t dk = 0; dk < hd; ++dk) {
                        Sh[dv * hd + dk] *= decay;
                        m_dv += Sh[dv * hd + dk] * (cout[2048 + kh * hd + dk] * k_scale);
                    }
                    double delta = beta * (cout[4096 + vh * hd + dv] - m_dv);
                    double o_dv = 0.0;
                    for (uint32_t dk = 0; dk < hd; ++dk) {
                        Sh[dv * hd + dk] += (cout[2048 + kh * hd + dk] * k_scale) * delta;
                        o_dv += Sh[dv * hd + dk] * (cout[kh * hd + dk] * q_scale);
                    }
                    o[dv] = o_dv;
                    o_ss += o_dv * o_dv;
                }
                double irms = 1.0 / std::sqrt(o_ss / hd + 1e-6);
                for (uint32_t dv = 0; dv < hd; ++dv) {
                    double zv = bf16_bits_to_f64(z_in[(m * nvh + vh) * hd + dv]);
                    double gate = 1.0 / (1.0 + std::exp(-zv));
                    ref_out[(m * nvh + vh) * hd + dv] = (o[dv] * irms) * bf16_bits_to_f64(norm_w[dv]) * gate;
                }
            }
        }
    }

    ok &= check_bf16_tol("deltanet_decode(M=135)", static_cast<uint16_t*>(out_dec.contents()), ref_out, 2e-2, 2e-2);
    ok &= check_bf16_tol("deltanet_chunk_prefill(M=135)", static_cast<uint16_t*>(out_pre.contents()), ref_out, 2e-2, 2e-2);
    ok &= check_f32_tol("deltanet_S_decode_vs_f64", static_cast<float*>(S_dec.contents()), ref_S, 2e-3, 1e-2);
    ok &= check_f32_tol("deltanet_S_prefill_vs_f64", static_cast<float*>(S_pre.contents()), ref_S, 2e-3, 1e-2);
    return ok;
}

bool test_qsa_and_mtp_kernels(qwen4::MetalContext& ctx, std::mt19937_64& rng) {
    id<MTLCommandQueue> q = ctx.queue();
    bool ok = true;

    // 1. Test QSA end-to-end (M=11 tokens: 2 complete blocks [0..3], [4..7] + 3 tail tokens [8,9,10])
    {
        const uint32_t M = 11, nqh = 16, nkvh = 2, hd = 256, iqh = 4, ihd = 128, page_toks = 2048, bsz = 4;
        auto qp_in = make_random_bf16(M * nqh * hd * 2, rng, 0.4);
        auto kp_in = make_random_bf16(M * nkvh * hd, rng, 0.4);
        auto vp_in = make_random_bf16(M * nkvh * hd, rng, 0.4);
        auto idx_in = make_random_bf16(M * (iqh * ihd + ihd), rng, 0.4);
        auto q_nw = make_random_bf16(hd, rng, 0.2);
        auto k_nw = make_random_bf16(hd, rng, 0.2);
        auto iq_nw = make_random_bf16(ihd, rng, 0.2);
        auto ik_nw = make_random_bf16(ihd, rng, 0.2);

        const uint64_t o_qn = 2, o_kn = o_qn + q_nw.size()*2 + 4, o_iqn = o_kn + k_nw.size()*2 + 2, o_ikn = o_iqn + iq_nw.size()*2 + 6;
        auto w_buf = ctx.alloc_shared(o_ikn + ik_nw.size() * 2, "qsa_w");
        uint8_t* wp = static_cast<uint8_t*>(w_buf.contents());
        std::memcpy(wp + o_qn, q_nw.data(), q_nw.size() * 2);
        std::memcpy(wp + o_kn, k_nw.data(), k_nw.size() * 2);
        std::memcpy(wp + o_iqn, iq_nw.data(), iq_nw.size() * 2);
        std::memcpy(wp + o_ikn, ik_nw.data(), ik_nw.size() * 2);

        auto qp_b = ctx.alloc_shared(qp_in.size() * 2, "qsa_qp");
        auto kp_b = ctx.alloc_shared(kp_in.size() * 2, "qsa_kp");
        auto vp_b = ctx.alloc_shared(vp_in.size() * 2, "qsa_vp");
        auto idx_b = ctx.alloc_shared(idx_in.size() * 2, "qsa_idx");
        std::memcpy(qp_b.contents(), qp_in.data(), qp_in.size() * 2);
        std::memcpy(kp_b.contents(), kp_in.data(), kp_in.size() * 2);
        std::memcpy(vp_b.contents(), vp_in.data(), vp_in.size() * 2);
        std::memcpy(idx_b.contents(), idx_in.data(), idx_in.size() * 2);

        auto k_page0 = ctx.alloc_shared(page_toks * nkvh * hd * 2, "qsa_kp0");
        auto v_page0 = ctx.alloc_shared(page_toks * nkvh * hd * 2, "qsa_vp0");
        auto pool_page0 = ctx.alloc_shared((page_toks / bsz) * ihd * 2, "qsa_pp0");
        auto pt_b = ctx.alloc_shared(sizeof(qwen4::kernels::QsaPageEntry), "qsa_pt");
        auto* pt = static_cast<qwen4::kernels::QsaPageEntry*>(pt_b.contents());
        pt[0] = {k_page0.gpu_address(), v_page0.gpu_address(), pool_page0.gpu_address(), 0, 0, 0};

        auto q_rdy = ctx.alloc_shared(M * nqh * hd * 2, "qsa_qr");
        auto iq_rdy = ctx.alloc_shared(M * iqh * ihd * 2, "qsa_iqr");
        auto ring_b = ctx.alloc_shared(16 * ihd * 2, "qsa_ring");
        auto bscores_b = ctx.alloc_shared(16 * 4, "qsa_bs");
        auto sel_b = ctx.alloc_shared(512 * 4, "qsa_sel");
        auto state_b = ctx.alloc_shared(sizeof(qwen4::kernels::QsaTopKState), "qsa_st");
        auto sm_b = ctx.alloc_shared(nqh * 8 * 4, "qsa_sm");
        auto sl_b = ctx.alloc_shared(nqh * 8 * 4, "qsa_sl");
        auto so_b = ctx.alloc_shared(nqh * 8 * hd * 4, "qsa_so");
        auto out_b = ctx.alloc_shared(M * nqh * hd * 2, "qsa_out");

        qwen4::kernels::QsaPrepareParams qpp{
            o_qn, o_kn, o_iqn, o_ikn, M, 0, page_toks, bsz, nqh, nkvh, hd, iqh, ihd, 64, 1e7f, 1e-6f, 0U, 0U
        };
        const uint32_t qidx = M - 1; // pos = 10 -> complete_blocks = 2, tail = [8,9,10]
        const uint32_t comp_b = (qidx + 1) / bsz;
        qwen4::kernels::QsaIndexerParams qip{qidx, qidx, comp_b, page_toks, bsz, iqh, ihd, 1.0f / std::sqrt(128.0f)};
        qwen4::kernels::QsaRadixParams qrp{comp_b, 0, 0, 0, 512, 0};
        qwen4::kernels::QsaFlashParams qfp{qidx, qidx, comp_b, page_toks, bsz, nqh, nkvh, hd, 8, 1.0f / std::sqrt(256.0f), 0U, 0U};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc useResource:k_page0.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:v_page0.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:pool_page0.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaPrepareKvQBf16)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:qp_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:kp_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:vp_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:idx_b.mtl_buffer() offset:0 atIndex:4];
        [enc setBuffer:pt_b.mtl_buffer() offset:0 atIndex:5];
        [enc setBuffer:q_rdy.mtl_buffer() offset:0 atIndex:6];
        [enc setBuffer:iq_rdy.mtl_buffer() offset:0 atIndex:7];
        [enc setBuffer:ring_b.mtl_buffer() offset:0 atIndex:8];
        [enc setBytes:&qpp length:sizeof(qpp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(nqh + nkvh + iqh + 1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaPoolBlocksBf16)];
        [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:idx_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:ring_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:pt_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBytes:&qpp length:sizeof(qpp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(comp_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaIndexerScoreF32)];
        [enc setBuffer:iq_rdy.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:pt_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:bscores_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&qip length:sizeof(qip) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((comp_b + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512TrivialU32)];
        [enc setBuffer:sel_b.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:state_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaSparseFlashSplitF32)];
        [enc setBuffer:q_rdy.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:pt_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:sel_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:state_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:sm_b.mtl_buffer() offset:0 atIndex:4];
        [enc setBuffer:sl_b.mtl_buffer() offset:0 atIndex:5];
        [enc setBuffer:so_b.mtl_buffer() offset:0 atIndex:6];
        [enc setBytes:&qfp length:sizeof(qfp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nqh, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaSparseFlashReduceBf16)];
        [enc setBuffer:sm_b.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:sl_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:so_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:qp_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:out_b.mtl_buffer() offset:0 atIndex:4];
        [enc setBytes:&qfp length:sizeof(qfp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nqh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        // CPU FP64 Reference for token M-1 (attending all 0..10: 2 complete blocks + 3 tail tokens)
        auto apply_rope_cpu = [](std::vector<double>& v, uint32_t dim, uint32_t pos) {
            for (uint32_t k = 0; k < 32; ++k) {
                double ang = static_cast<double>(pos) / std::pow(1e7, static_cast<double>(k * 2) / 64.0);
                double c = std::cos(ang), s = std::sin(ang);
                double x0 = v[k], x1 = v[k + 32];
                v[k] = x0 * c - x1 * s;
                v[k + 32] = x0 * s + x1 * c;
            }
            (void)dim;
        };
        std::vector<std::vector<std::vector<double>>> Kc(M, std::vector<std::vector<double>>(nkvh, std::vector<double>(hd)));
        std::vector<std::vector<std::vector<double>>> Vc(M, std::vector<std::vector<double>>(nkvh, std::vector<double>(hd)));
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t kh = 0; kh < nkvh; ++kh) {
                double ss = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    double kv = bf16_bits_to_f64(kp_in[(t * nkvh + kh) * hd + d]);
                    ss += kv * kv;
                    Vc[t][kh][d] = bf16_bits_to_f64(vp_in[(t * nkvh + kh) * hd + d]);
                }
                double irms = 1.0 / std::sqrt(ss / hd + 1e-6);
                for (uint32_t d = 0; d < hd; ++d) {
                    Kc[t][kh][d] = bf16_bits_to_f64(kp_in[(t * nkvh + kh) * hd + d]) * irms * (1.0 + bf16_bits_to_f64(k_nw[d]));
                }
                apply_rope_cpu(Kc[t][kh], hd, t);
            }
        }
        std::vector<double> ref_attn(nqh * hd, 0.0);
        for (uint32_t qh = 0; qh < nqh; ++qh) {
            uint32_t kh = qh / 8;
            std::vector<double> Qv(hd);
            double ss = 0.0;
            uint64_t qbase = (qidx * nqh + qh) * (hd * 2ULL);
            for (uint32_t d = 0; d < hd; ++d) {
                double v = bf16_bits_to_f64(qp_in[qbase + d]);
                ss += v * v;
            }
            double irms = 1.0 / std::sqrt(ss / hd + 1e-6);
            for (uint32_t d = 0; d < hd; ++d) {
                Qv[d] = bf16_bits_to_f64(qp_in[qbase + d]) * irms * (1.0 + bf16_bits_to_f64(q_nw[d]));
            }
            apply_rope_cpu(Qv, hd, qidx);
            std::vector<double> scores(M), exps(M);
            double mx = -1e30;
            for (uint32_t t = 0; t < M; ++t) {
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) dot += Qv[d] * Kc[t][kh][d];
                scores[t] = dot / 16.0;
                mx = std::max(mx, scores[t]);
            }
            double esum = 0.0;
            for (uint32_t t = 0; t < M; ++t) { exps[t] = std::exp(scores[t] - mx); esum += exps[t]; }
            for (uint32_t d = 0; d < hd; ++d) {
                double ov = 0.0;
                for (uint32_t t = 0; t < M; ++t) ov += (exps[t] / esum) * Vc[t][kh][d];
                double g = 1.0 / (1.0 + std::exp(-bf16_bits_to_f64(qp_in[qbase + hd + d])));
                ref_attn[qh * hd + d] = ov * g;
            }
        }
        const uint16_t* got_row = static_cast<uint16_t*>(out_b.contents()) + qidx * nqh * hd;
        ok &= check_bf16_tol("qsa_full_pipeline(M=11)", got_row, ref_attn, 1e-2, 2e-2);

        // Also verify FP8 E4M3FN KV path (kv_is_fp8 = 1) against the same FP64 reference!
        {
            auto k_fp8 = ctx.alloc_shared(page_toks * nkvh * hd, "qsa_kfp8");
            auto v_fp8 = ctx.alloc_shared(page_toks * nkvh * hd, "qsa_vfp8");
            auto ks_fp8 = ctx.alloc_shared(page_toks * nkvh * 4, "qsa_ksfp8");
            auto vs_fp8 = ctx.alloc_shared(page_toks * nkvh * 4, "qsa_vsfp8");
            auto out_fp8 = ctx.alloc_shared(M * nqh * hd * 2, "qsa_out_fp8");
            pt[0] = {k_fp8.gpu_address(), v_fp8.gpu_address(), pool_page0.gpu_address(),
                     ks_fp8.gpu_address(), vs_fp8.gpu_address(), 0};
            qpp.kv_is_fp8 = 1U;
            qfp.kv_is_fp8 = 1U;

            id<MTLCommandBuffer> cb_fp8 = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc_fp8 = [cb_fp8 computeCommandEncoder];
            [enc_fp8 useResource:k_fp8.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc_fp8 useResource:v_fp8.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc_fp8 useResource:pool_page0.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc_fp8 useResource:ks_fp8.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc_fp8 useResource:vs_fp8.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];

            [enc_fp8 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaPrepareKvQBf16)];
            [enc_fp8 setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
            [enc_fp8 setBuffer:qp_b.mtl_buffer() offset:0 atIndex:1];
            [enc_fp8 setBuffer:kp_b.mtl_buffer() offset:0 atIndex:2];
            [enc_fp8 setBuffer:vp_b.mtl_buffer() offset:0 atIndex:3];
            [enc_fp8 setBuffer:idx_b.mtl_buffer() offset:0 atIndex:4];
            [enc_fp8 setBuffer:pt_b.mtl_buffer() offset:0 atIndex:5];
            [enc_fp8 setBuffer:q_rdy.mtl_buffer() offset:0 atIndex:6];
            [enc_fp8 setBuffer:iq_rdy.mtl_buffer() offset:0 atIndex:7];
            [enc_fp8 setBuffer:ring_b.mtl_buffer() offset:0 atIndex:8];
            [enc_fp8 setBytes:&qpp length:sizeof(qpp) atIndex:9];
            [enc_fp8 dispatchThreadgroups:MTLSizeMake(nqh + nkvh + iqh + 1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc_fp8 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaSparseFlashSplitF32)];
            [enc_fp8 setBuffer:q_rdy.mtl_buffer() offset:0 atIndex:0];
            [enc_fp8 setBuffer:pt_b.mtl_buffer() offset:0 atIndex:1];
            [enc_fp8 setBuffer:sel_b.mtl_buffer() offset:0 atIndex:2];
            [enc_fp8 setBuffer:state_b.mtl_buffer() offset:0 atIndex:3];
            [enc_fp8 setBuffer:sm_b.mtl_buffer() offset:0 atIndex:4];
            [enc_fp8 setBuffer:sl_b.mtl_buffer() offset:0 atIndex:5];
            [enc_fp8 setBuffer:so_b.mtl_buffer() offset:0 atIndex:6];
            [enc_fp8 setBytes:&qfp length:sizeof(qfp) atIndex:7];
            [enc_fp8 dispatchThreadgroups:MTLSizeMake(nqh, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc_fp8 setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaSparseFlashReduceBf16)];
            [enc_fp8 setBuffer:sm_b.mtl_buffer() offset:0 atIndex:0];
            [enc_fp8 setBuffer:sl_b.mtl_buffer() offset:0 atIndex:1];
            [enc_fp8 setBuffer:so_b.mtl_buffer() offset:0 atIndex:2];
            [enc_fp8 setBuffer:qp_b.mtl_buffer() offset:0 atIndex:3];
            [enc_fp8 setBuffer:out_fp8.mtl_buffer() offset:0 atIndex:4];
            [enc_fp8 setBytes:&qfp length:sizeof(qfp) atIndex:5];
            [enc_fp8 dispatchThreadgroups:MTLSizeMake(nqh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc_fp8 endEncoding];
            [cb_fp8 commit];
            [cb_fp8 waitUntilCompleted];

            const uint16_t* got_fp8 = static_cast<uint16_t*>(out_fp8.contents()) + qidx * nqh * hd;
            ok &= check_bf16_tol("qsa_fp8_kv(M=11)", got_fp8, ref_attn, 4e-2, 8e-2);
        }
    }

    // 2. Test QSA Radix Top-512 on 262,144 blocks (full 1M context!) with deliberate ties
    {
        const uint32_t NB = 262144;
        auto scores_b = ctx.alloc_shared(NB * 4, "radix_sc");
        auto state_b = ctx.alloc_shared(sizeof(qwen4::kernels::QsaTopKState), "radix_st");
        auto sel_b = ctx.alloc_shared(512 * 4, "radix_sel");
        float* sp = static_cast<float*>(scores_b.contents());
        std::uniform_real_distribution<float> dist(0.0f, 10.0f);
        for (uint32_t i = 0; i < NB; ++i) sp[i] = dist(rng);
        // Inject 300 top scores strictly > 20.0f and 500 tied scores == 20.0f
        for (uint32_t i = 0; i < 300; ++i) sp[i * 700 + 3] = 25.0f + float(i) * 0.01f;
        for (uint32_t i = 0; i < 500; ++i) sp[i * 400 + 17] = 20.0f;

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        qwen4::kernels::QsaRadixParams p_init{NB, 0xFFFFFFFFU, 0, 0, 512, 0};
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512RadixStepU32)];
        [enc setBuffer:state_b.mtl_buffer() offset:0 atIndex:0];
        [enc setBytes:&p_init length:sizeof(p_init) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const uint32_t shifts[4] = {23, 15, 7, 0};
        const uint32_t masks[4]  = {0xFFU, 0xFFU, 0xFFU, 0x7FU};
        const uint32_t umasks[4] = {0x80000000U, 0xFF800000U, 0xFFFF8000U, 0xFFFFFF80U};
        const uint32_t hist_tgs = 256;

        for (int pass = 0; pass < 4; ++pass) {
            qwen4::kernels::QsaRadixParams pr{NB, shifts[pass], masks[pass], umasks[pass], 512, 0};
            [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512RadixHistU32)];
            [enc setBuffer:scores_b.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:state_b.mtl_buffer() offset:0 atIndex:1];
            [enc setBytes:&pr length:sizeof(pr) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512RadixStepU32)];
            [enc setBuffer:state_b.mtl_buffer() offset:0 atIndex:0];
            [enc setBytes:&pr length:sizeof(pr) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        qwen4::kernels::QsaRadixParams pe{NB, 0, 0, 0, 512, 0};
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512RadixEmitU32)];
        [enc setBuffer:scores_b.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:state_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:sel_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&pe length:sizeof(pe) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const auto* st = static_cast<const qwen4::kernels::QsaTopKState*>(state_b.contents());
        const uint32_t* sb = static_cast<const uint32_t*>(sel_b.contents());
        uint32_t gt20 = 0, eq20 = 0;
        for (uint32_t i = 0; i < std::min(st->selected_count, 512U); ++i) {
            float v = sp[sb[i]];
            if (v > 20.0f) gt20++;
            else if (v == 20.0f) eq20++;
        }
        if (st->selected_count != 512 || gt20 != 300 || eq20 != 212) {
            fprintf(stderr, "[FAIL] qsa_top512_radix(262K): sel=%u gt20=%u eq20=%u\n",
                    st->selected_count, gt20, eq20);
            ok = false;
        } else {
            printf("[PASS] %-34s (262,144 blocks -> 512 exact: 300 gt + 212 tied)\n", "qsa_top512_radix(1M)");
        }
    }

    // 3. Test mtp_add_embed_to_streams_bf16
    {
        const uint32_t M = 3, hc = 4, D = 2048;
        auto ep = make_random_bf16(M * D, rng, 0.5);
        auto hp = make_random_bf16(M * hc * D, rng, 0.5);
        auto ep_b = ctx.alloc_shared(ep.size() * 2, "mtp_e");
        auto hp_b = ctx.alloc_shared(hp.size() * 2, "mtp_h");
        auto xm_b = ctx.alloc_shared(hp.size() * 2, "mtp_x");
        std::memcpy(ep_b.contents(), ep.data(), ep.size() * 2);
        std::memcpy(hp_b.contents(), hp.data(), hp.size() * 2);

        qwen4::kernels::MtpCombineParams mp{M, hc, D, 0};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelMtpAddEmbedStreamsBf16)];
        [enc setBuffer:ep_b.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:hp_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:xm_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D / 4, hc, M) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<double> ref(M * hc * D);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 0; c < hc; ++c) {
                for (uint32_t d = 0; d < D; ++d) {
                    ref[(m * hc + c) * D + d] = bf16_bits_to_f64(ep[m * D + d]) + bf16_bits_to_f64(hp[(m * hc + c) * D + d]);
                }
            }
        }
        ok &= check_bf16_tol("mtp_add_embed_to_streams_bf16", static_cast<uint16_t*>(xm_b.contents()), ref, 1e-2, 1.5e-2);
    }

    // 4. Test Batched QSA Prefill (pos_offset=2040, Mq=69 -> crosses page boundary & cb_m 510..527)
    {
        const uint32_t pos_off = 2040, Mq = 69, nqh = 16, nkvh = 2, hd = 256, iqh = 4, ihd = 128;
        const uint32_t page_toks = 2048, bsz = 4, target_k = 512, num_splits = 8;
        const uint32_t total_toks = pos_off + Mq; // 2109 -> 2 pages
        const uint32_t nb_max = total_toks / bsz; // 527

        auto k_p0 = ctx.alloc_shared(page_toks * nkvh * hd * 2, "qb_kp0");
        auto v_p0 = ctx.alloc_shared(page_toks * nkvh * hd * 2, "qb_vp0");
        auto pl_p0 = ctx.alloc_shared((page_toks / bsz) * ihd * 2, "qb_pp0");
        auto k_p1 = ctx.alloc_shared(page_toks * nkvh * hd * 2, "qb_kp1");
        auto v_p1 = ctx.alloc_shared(page_toks * nkvh * hd * 2, "qb_vp1");
        auto pl_p1 = ctx.alloc_shared((page_toks / bsz) * ihd * 2, "qb_pp1");

        auto fill_bf16 = [&](void* ptr, size_t n, double scale) {
            auto v = make_random_bf16(n, rng, scale);
            std::memcpy(ptr, v.data(), n * 2);
        };
        fill_bf16(k_p0.contents(), page_toks * nkvh * hd, 0.3);
        fill_bf16(v_p0.contents(), page_toks * nkvh * hd, 0.3);
        fill_bf16(pl_p0.contents(), (page_toks / bsz) * ihd, 0.3);
        fill_bf16(k_p1.contents(), page_toks * nkvh * hd, 0.3);
        fill_bf16(v_p1.contents(), page_toks * nkvh * hd, 0.3);
        fill_bf16(pl_p1.contents(), (page_toks / bsz) * ihd, 0.3);

        auto pt_b = ctx.alloc_shared(2 * sizeof(qwen4::kernels::QsaPageEntry), "qb_pt");
        auto* pt = static_cast<qwen4::kernels::QsaPageEntry*>(pt_b.contents());
        pt[0] = {k_p0.gpu_address(), v_p0.gpu_address(), pl_p0.gpu_address(), 0, 0, 0};
        pt[1] = {k_p1.gpu_address(), v_p1.gpu_address(), pl_p1.gpu_address(), 0, 0, 0};

        auto q_rdy = make_random_bf16(Mq * nqh * hd, rng, 0.3);
        auto iq_rdy = make_random_bf16(Mq * iqh * ihd, rng, 0.3);
        auto qp_out = make_random_bf16(Mq * nqh * hd * 2, rng, 0.3);
        auto q_rdy_b = ctx.alloc_shared(q_rdy.size() * 2, "qb_qr");
        auto iq_rdy_b = ctx.alloc_shared(iq_rdy.size() * 2, "qb_iqr");
        auto qp_out_b = ctx.alloc_shared(qp_out.size() * 2, "qb_qp");
        std::memcpy(q_rdy_b.contents(), q_rdy.data(), q_rdy.size() * 2);
        std::memcpy(iq_rdy_b.contents(), iq_rdy.data(), iq_rdy.size() * 2);
        std::memcpy(qp_out_b.contents(), qp_out.data(), qp_out.size() * 2);

        const uint32_t stride = ((nb_max + 31U) / 32U) * 32U;
        auto bscores_b = ctx.alloc_shared(Mq * stride * 4, "qb_bs");
        auto sel_b = ctx.alloc_shared(Mq * target_k * 4, "qb_sel");
        auto cnt_b = ctx.alloc_shared(Mq * 4, "qb_cnt");
        auto sm_b = ctx.alloc_shared(Mq * nqh * num_splits * 4, "qb_sm");
        auto sl_b = ctx.alloc_shared(Mq * nqh * num_splits * 4, "qb_sl");
        auto so_b = ctx.alloc_shared(Mq * nqh * num_splits * hd * 4, "qb_so");
        auto out_bat_b = ctx.alloc_shared(Mq * nqh * hd * 2, "qb_out_b");

        qwen4::kernels::QsaBatchedIndexerParams bip{pos_off, Mq, nb_max, page_toks, bsz, iqh, ihd, 1.0f / std::sqrt(128.0f), stride, 0};
        qwen4::kernels::QsaBatchedTopKParams btp{pos_off, Mq, bsz, target_k, stride, 0};
        qwen4::kernels::QsaBatchedFlashParams bfp{pos_off, Mq, 0, page_toks, bsz, nqh, nkvh, hd, num_splits, target_k, 1.0f / std::sqrt(256.0f), 0};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc useResource:k_p0.mtl_buffer() usage:MTLResourceUsageRead];
        [enc useResource:v_p0.mtl_buffer() usage:MTLResourceUsageRead];
        [enc useResource:pl_p0.mtl_buffer() usage:MTLResourceUsageRead];
        [enc useResource:k_p1.mtl_buffer() usage:MTLResourceUsageRead];
        [enc useResource:v_p1.mtl_buffer() usage:MTLResourceUsageRead];
        [enc useResource:pl_p1.mtl_buffer() usage:MTLResourceUsageRead];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaIndexerScoreBatchedF32)];
        [enc setBuffer:iq_rdy_b.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:pt_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:bscores_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&bip length:sizeof(bip) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((nb_max + 31) / 32, (Mq + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512BatchedU32)];
        [enc setBuffer:bscores_b.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:sel_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:cnt_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&btp length:sizeof(btp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Mq, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaSparseFlashSplitBatchedF32)];
        [enc setBuffer:q_rdy_b.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:pt_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:sel_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:cnt_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:sm_b.mtl_buffer() offset:0 atIndex:4];
        [enc setBuffer:sl_b.mtl_buffer() offset:0 atIndex:5];
        [enc setBuffer:so_b.mtl_buffer() offset:0 atIndex:6];
        [enc setBytes:&bfp length:sizeof(bfp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nqh, num_splits, Mq) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaSparseFlashReduceBatchedBf16)];
        [enc setBuffer:sm_b.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:sl_b.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:so_b.mtl_buffer() offset:0 atIndex:2];
        [enc setBuffer:qp_out_b.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:out_bat_b.mtl_buffer() offset:0 atIndex:4];
        [enc setBytes:&bfp length:sizeof(bfp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nqh, Mq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Compare against single-query pipeline on m = 0 (cb=510 <= 512) and m = 68 (cb=527 > 512)
        auto s_bs = ctx.alloc_shared(nb_max * 4, "qb_sbs");
        auto s_sel = ctx.alloc_shared(512 * 4, "qb_ssel");
        auto s_st = ctx.alloc_shared(sizeof(qwen4::kernels::QsaTopKState), "qb_sst");
        auto s_sm = ctx.alloc_shared(nqh * num_splits * 4, "qb_ssm");
        auto s_sl = ctx.alloc_shared(nqh * num_splits * 4, "qb_ssl");
        auto s_so = ctx.alloc_shared(nqh * num_splits * hd * 4, "qb_sso");
        auto s_out = ctx.alloc_shared(Mq * nqh * hd * 2, "qb_sout");

        for (uint32_t m_test : {0U, 68U}) {
            uint32_t qpos = pos_off + m_test;
            uint32_t cb_m = (qpos + 1) / bsz;
            qwen4::kernels::QsaIndexerParams qip{m_test, qpos, cb_m, page_toks, bsz, iqh, ihd, 1.0f / std::sqrt(128.0f)};
            qwen4::kernels::QsaFlashParams qfp{m_test, qpos, cb_m, page_toks, bsz, nqh, nkvh, hd, num_splits, 1.0f / std::sqrt(256.0f), 0U, 0U};

            [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaIndexerScoreF32)];
            [enc setBuffer:iq_rdy_b.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:pt_b.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:s_bs.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&qip length:sizeof(qip) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((cb_m + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (cb_m <= target_k) {
                qwen4::kernels::QsaRadixParams rp{cb_m, 0, 0, 0, target_k, 0};
                [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512TrivialU32)];
                [enc setBuffer:s_sel.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:s_st.mtl_buffer() offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                qwen4::kernels::QsaRadixParams p_init{cb_m, 0xFFFFFFFFU, 0, 0, target_k, 0};
                [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512RadixStepU32)];
                [enc setBuffer:s_st.mtl_buffer() offset:0 atIndex:0];
                [enc setBytes:&p_init length:sizeof(p_init) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                const uint32_t shifts[4] = {23, 15, 7, 0};
                const uint32_t masks[4]  = {0xFFU, 0xFFU, 0xFFU, 0x7FU};
                const uint32_t umasks[4] = {0x80000000U, 0xFF800000U, 0xFFFF8000U, 0xFFFFFF80U};
                for (int pass = 0; pass < 4; ++pass) {
                    qwen4::kernels::QsaRadixParams pr{cb_m, shifts[pass], masks[pass], umasks[pass], target_k, 0};
                    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512RadixHistU32)];
                    [enc setBuffer:s_bs.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:s_st.mtl_buffer() offset:0 atIndex:1];
                    [enc setBytes:&pr length:sizeof(pr) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512RadixStepU32)];
                    [enc setBuffer:s_st.mtl_buffer() offset:0 atIndex:0];
                    [enc setBytes:&pr length:sizeof(pr) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                qwen4::kernels::QsaRadixParams pe{cb_m, 0, 0, 0, target_k, 0};
                [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaTop512RadixEmitU32)];
                [enc setBuffer:s_bs.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:s_st.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:s_sel.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&pe length:sizeof(pe) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaSparseFlashSplitF32)];
            [enc setBuffer:q_rdy_b.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:pt_b.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:s_sel.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:s_st.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:s_sm.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:s_sl.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:s_so.mtl_buffer() offset:0 atIndex:6];
            [enc setBytes:&qfp length:sizeof(qfp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nqh, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline(qwen4::kernels::kKernelQsaSparseFlashReduceBf16)];
            [enc setBuffer:s_sm.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:s_sl.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:s_so.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:qp_out_b.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:s_out.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&qfp length:sizeof(qfp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nqh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const uint32_t* cnts = static_cast<const uint32_t*>(cnt_b.contents());
        if (cnts[0] != 510 || cnts[68] != 512) {
            fprintf(stderr, "[FAIL] qsa_top512_batched counts: c0=%u c68=%u\n", cnts[0], cnts[68]);
            ok = false;
        }
        for (uint32_t m_test : {0U, 68U}) {
            const uint16_t* got_m = static_cast<const uint16_t*>(out_bat_b.contents()) + m_test * nqh * hd;
            const uint16_t* ref_m = static_cast<const uint16_t*>(s_out.contents()) + m_test * nqh * hd;
            std::vector<double> ref_v(nqh * hd);
            for (size_t i = 0; i < ref_v.size(); ++i) ref_v[i] = bf16_bits_to_f64(ref_m[i]);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "qsa_batched_prefill(m=%u)", m_test);
            ok &= check_bf16_tol(lbl, got_m, ref_v, 5e-3, 1e-2);
        }
    }

    return ok;
}

// =============================================================================
// M4 Max Raw BF16 GEMV Bandwidth Benchmark (Target >450-500 GB/s of 546 GB/s)
// =============================================================================

void bench_gemv_bandwidth(qwen4::MetalContext& ctx) {
    printf("\n--- M4 Max Raw BF16 GEMV Memory Bandwidth Benchmark ---\n");
    id<MTLCommandQueue> q = ctx.queue();

    struct BenchCase {
        uint32_t N;
        uint32_t K;
        uint32_t num_slabs; // multiple distinct weight matrices so total working set >> 48 MB SLC
        uint64_t w_off;
        int iters;
        const char* label;
    };

    const BenchCase cases[] = {
        {8192,   2048, 16, 0, 20, "Qwen4 Q/QKV [8192x2048] x16 slabs (512 MB, aligned)"},
        {8192,   2048, 16, 6, 20, "Qwen4 Q/QKV [8192x2048] x16 slabs (512 MB, unaligned off=6)"},
        {248320, 2048, 1,  0, 20, "Qwen4 LM-Head [248320x2048] (970 MB, aligned)"},
        {65536,  2048, 2,  0, 20, "Large GEMV [65536x2048] x2 slabs (512 MB, aligned)"},
    };

    for (const auto& c : cases) {
        const size_t mat_bytes = static_cast<size_t>(c.N) * c.K * 2ULL;
        const size_t total_w_bytes = mat_bytes * c.num_slabs;
        const size_t x_bytes = static_cast<size_t>(c.K) * 2ULL;
        const size_t y_bytes = static_cast<size_t>(c.N) * 2ULL;

        // Use Private buffer for weights/activations via blit copy, or Shared (unified memory)
        // Safetensors mmap uses StorageModeShared via newBufferWithBytesNoCopy:, so test Shared!
        auto w_buf = ctx.alloc_shared(c.w_off + total_w_bytes, "bench_w");
        auto x_buf = ctx.alloc_shared(x_bytes, "bench_x");
        auto y_buf = ctx.alloc_shared(y_bytes, "bench_y");
        if (!w_buf || !x_buf || !y_buf) {
            printf("[SKIP] %s (alloc failed)\n", c.label);
            continue;
        }
        // Touch memory pages once so unified memory pages are faulted in (like warmed model)
        std::memset(w_buf.contents(), 0x3C, w_buf.size()); // ~0.0078 in BF16
        std::memset(x_buf.contents(), 0x3F, x_buf.size()); // ~0.5 in BF16

        const char* kname = qwen4::kernels::select_gemv_bf16_kernel(c.w_off, c.K, false);
        id<MTLComputePipelineState> pso = ctx.pipeline(kname);
        const MTLSize tg_grid = MTLSizeMake(qwen4::kernels::gemv_threadgroups(c.N), 1, 1);
        const MTLSize tg_size = MTLSizeMake(qwen4::kernels::kGemvThreadsPerTG, 1, 1);

        // Warmup
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (uint32_t s = 0; s < c.num_slabs; ++s) {
                qwen4::kernels::GemvParams p{c.w_off + static_cast<uint64_t>(s) * mat_bytes, c.K, c.N, 0, 0};
                [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        double total_gpu_s = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < c.iters; ++it) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (uint32_t s = 0; s < c.num_slabs; ++s) {
                qwen4::kernels::GemvParams p{c.w_off + static_cast<uint64_t>(s) * mat_bytes, c.K, c.N, 0, 0};
                [enc setBuffer:w_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:y_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            total_gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
        }
        auto t1 = std::chrono::steady_clock::now();
        double wall_s = std::chrono::duration<double>(t1 - t0).count();

        const double bytes_per_iter = static_cast<double>(total_w_bytes + c.num_slabs * (x_bytes + y_bytes));
        const double total_bytes = bytes_per_iter * c.iters;
        const double gpu_gb_s = (total_gpu_s > 0.0) ? (total_bytes / total_gpu_s / 1e9) : 0.0;
        const double wall_gb_s = total_bytes / wall_s / 1e9;
        const double pct_peak = (gpu_gb_s / 546.0) * 100.0;

        printf("  %-56s | GPU: %6.1f GB/s (%5.1f%% of 546) | Wall: %6.1f GB/s | %.3f ms/iter\n",
               c.label, gpu_gb_s, pct_peak, wall_gb_s, (total_gpu_s / c.iters) * 1000.0);
    }
}

void report_upcoming_pipelines(const qwen4::MetalContext& ctx) {
    const char* required[] = {
        qwen4::kernels::kKernelMoeRouterLogitsF32,
        qwen4::kernels::kKernelMoeSoftmaxTopk8F32,
        qwen4::kernels::kKernelMoeDecodeGateUpSwiglu,
        qwen4::kernels::kKernelMoeDecodeDownAccum,
        qwen4::kernels::kKernelMoeUnionGateUpSwiglu,
        qwen4::kernels::kKernelMoeBuildActiveWorklistU32,
        qwen4::kernels::kKernelMoeUnionGateUpActive,
        qwen4::kernels::kKernelMoeUnionDownActiveBf16,
        qwen4::kernels::kKernelDeltaConv1dDecodeBf16,
        qwen4::kernels::kKernelDeltaStateDecodeBf16,
        qwen4::kernels::kKernelDeltaChunkPrepareF32,
        qwen4::kernels::kKernelDeltaChunkRecurrenceF32,
        qwen4::kernels::kKernelQsaPrepareKvQBf16,
        qwen4::kernels::kKernelQsaIndexerScoreF32,
        qwen4::kernels::kKernelQsaTop512RadixEmitU32,
        qwen4::kernels::kKernelQsaSparseFlashSplitF32,
        qwen4::kernels::kKernelQsaIndexerScoreBatchedF32,
        qwen4::kernels::kKernelQsaTop512BatchedU32,
        qwen4::kernels::kKernelQsaSparseFlashSplitBatchedF32,
        qwen4::kernels::kKernelQsaSparseFlashReduceBatchedBf16,
        qwen4::kernels::kKernelMtpAddEmbedStreamsBf16,
        "dflash2_candidate_walk"
    };
    printf("\n--- Pipeline Inventory Check ---\n");
    for (const char* name : required) {
        printf("  %-34s : %s\n", name, ctx.has_pipeline(name) ? "OK" : "MISSING");
    }
}

bool test_dflash2_smoke(qwen4::MetalContext& ctx, std::mt19937_64& rng) {
    const std::string dflash_dir = "/Users/prasoonpratham/Documents/qwen435B/model/dflash2";
    FILE* f = fopen((dflash_dir + "/model.safetensors").c_str(), "rb");
    if (!f) {
        printf("[SKIP] DFlash2DraftModel smoke (model/dflash2/model.safetensors not found)\n");
        return true;
    }
    fclose(f);

    const uint32_t vocab = 248320, D = 2048;
    // Small dummy shared embed & lm_head (all valid BF16 values) to test real 81-tensor DFlash2 pipeline
    auto emb_w = make_random_bf16(static_cast<size_t>(vocab) * D, rng, 0.05);
    auto lm_w  = make_random_bf16(static_cast<size_t>(vocab) * D, rng, 0.05);
    auto emb_b = ctx.alloc_shared(emb_w.size() * 2, "df2_emb");
    auto lm_b  = ctx.alloc_shared(lm_w.size() * 2, "df2_lm");
    std::memcpy(emb_b.contents(), emb_w.data(), emb_w.size() * 2);
    std::memcpy(lm_b.contents(), lm_w.data(), lm_w.size() * 2);

    qwen4::DFlash2DraftModel df2;
    std::string err;
    if (!df2.init(dflash_dir, &ctx, emb_b.mtl_buffer(), 0, lm_b.mtl_buffer(), 0, &err)) {
        fprintf(stderr, "[FAIL] DFlash2DraftModel::init: %s\n", err.c_str());
        return false;
    }

    const uint32_t ctx_len = 64;
    auto taps = make_random_bf16(ctx_len * 10240, rng, 0.1);
    auto taps_b = ctx.alloc_shared(taps.size() * 2, "df2_taps");
    std::memcpy(taps_b.contents(), taps.data(), taps.size() * 2);

    if (!df2.precompute_context_kv(taps_b.mtl_buffer(), 0, ctx_len, 0, &err)) {
        fprintf(stderr, "[FAIL] DFlash2DraftModel::precompute_context_kv: %s\n", err.c_str());
        return false;
    }
    if (df2.kv_len() != static_cast<int32_t>(ctx_len)) {
        fprintf(stderr, "[FAIL] DFlash2 kv_len=%d expected %u\n", df2.kv_len(), ctx_len);
        return false;
    }

    qwen4::DFlash2DraftResult res;
    // Warmup + timed draft_step
    for (int it = 0; it < 5; ++it) {
        if (!df2.draft_step(100, res, &err)) {
            fprintf(stderr, "[FAIL] DFlash2DraftModel::draft_step: %s\n", err.c_str());
            return false;
        }
    }
    if (res.tokens[0] != 100) {
        fprintf(stderr, "[FAIL] DFlash2 anchor token mismatch: %d\n", res.tokens[0]);
        return false;
    }
    for (int k = 1; k < 8; ++k) {
        if (res.tokens[k] < 0 || res.tokens[k] >= static_cast<int32_t>(vocab) ||
            !std::isfinite(res.confidences[k - 1]) || res.confidences[k - 1] < 0.0f || res.confidences[k - 1] > 1.0f) {
            fprintf(stderr, "[FAIL] DFlash2 invalid draft[%d]=%d conf=%.4f\n",
                    k, res.tokens[k], res.confidences[k - 1]);
            return false;
        }
    }
    df2.rollback(32);
    if (df2.kv_len() != 32) {
        fprintf(stderr, "[FAIL] DFlash2 rollback kv_len=%d != 32\n", df2.kv_len());
        return false;
    }

    printf("[PASS] %-34s (81 tensors, 5-layer draft=%.2f ms, kv_len=64->32)\n",
           "DFlash2DraftModel(real_weights)", res.draft_ms);
    return true;
}

bool test_engram_and_dspark_cpu() {
    bool ok = true;

    // 1. EngramLookup::compute_head_rows exact spec check + EOS 248044 clamping
    {
        qwen4::EngramLookup eng;
        const int32_t toks_a[] = {100, 200, 248044, 300, 400};
        const int32_t toks_b[] = {999, 888, 248044, 300, 400};
        uint64_t rows_a[16]{}, rows_b[16]{};
        eng.compute_head_rows(toks_a, 5, 3, rows_a);
        eng.compute_head_rows(toks_b, 5, 3, rows_b);
        for (int h = 0; h < 16; ++h) {
            if (rows_a[h] != rows_b[h]) {
                fprintf(stderr, "[FAIL] Engram EOS clamping mismatch at head %d\n", h);
                ok = false;
                break;
            }
        }
        // Check exact formula at pos=4 (c0=400, c1=300, c2=248044)
        uint64_t rows_4[16]{};
        eng.compute_head_rows(toks_a, 5, 4, rows_4);
        const auto& m = eng.multipliers();
        const auto& vs = eng.head_vocab_sizes();
        const auto& offs = eng.head_offsets();
        const uint64_t mix2 = (400ULL * m[0]) ^ (300ULL * m[1]);
        const uint64_t mix3 = (400ULL * m[0]) ^ (300ULL * m[1]) ^ (248044ULL * m[2]);
        for (int h = 0; h < 16; ++h) {
            uint64_t exp_r = ((h < 8 ? mix2 : mix3) % vs[h]) + offs[h];
            if (rows_4[h] != exp_r) {
                fprintf(stderr, "[FAIL] Engram head %d: got %llu expected %llu\n", h, rows_4[h], exp_r);
                ok = false;
                break;
            }
        }
        if (ok) printf("[PASS] %-34s (16 heads + EOS 248044 clamp)\n", "EngramLookup::compute_head_rows");
    }

    // 2. DSparkScheduler Bayes-optimal horizon selection & online timing
    {
        qwen4::DSparkConfig cfg;
        cfg.enabled = true;
        cfg.max_horizon = 8;
        qwen4::DSparkScheduler sched(cfg);

        // High confidences -> should choose M*=8
        const float high_c[7] = {0.98f, 0.96f, 0.95f, 0.94f, 0.93f, 0.92f, 0.91f};
        auto dec_hi = sched.select_horizon(high_c, 7, 0);
        // Ultra-low confidences (1% < 0.45/16.2 = 2.78% marginal cost) -> must choose M*=1
        const float low_c[7] = {0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
        auto dec_lo = sched.select_horizon(low_c, 7, 0);

        if (dec_hi.horizon != 8 || dec_lo.horizon != 1) {
            fprintf(stderr, "[FAIL] DSparkScheduler horizon selection: hi=%d lo=%d\n",
                    dec_hi.horizon, dec_lo.horizon);
            ok = false;
        } else {
            sched.observe_step(1.1f, dec_hi.horizon, 16.2f, dec_hi.horizon - 1, high_c, 7);
            printf("[PASS] %-34s (hi_M*=%d, lo_M*=%d, L_hi=%.2f ms/tok)\n",
                   "DSparkScheduler", dec_hi.horizon, dec_lo.horizon, dec_hi.expected_latency_per_tok_ms);
        }
    }

    return ok;
}

} // namespace

int main(int argc, char** argv) {
    bool quick_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            quick_mode = true;
        }
    }
    @autoreleasepool {
        qwen4::MetalContext ctx;
        std::string err;
        if (!ctx.init(QWEN4_DEFAULT_SHADERS_DIR, true, &err)) {
            fprintf(stderr, "MetalContext init failed: %s\n", err.c_str());
            return 1;
        }

        std::mt19937_64 rng(20261210ULL);
        bool ok = true;
        ok &= test_engram_and_dspark_cpu();
        ok &= test_embedding_and_cast_and_res_add(ctx, rng);
        ok &= test_rmsnorm(ctx, rng);
        ok &= test_gemv_and_gemm(ctx, rng);
        ok &= test_rope_silu_argmax(ctx, rng);
        ok &= test_hc_and_ple(ctx, rng);
        ok &= test_moe_kernels(ctx, rng);
        ok &= test_deltanet_kernels(ctx, rng);
        ok &= test_qsa_and_mtp_kernels(ctx, rng);
        if (!quick_mode) {
            ok &= test_dflash2_smoke(ctx, rng);
            bench_gemv_bandwidth(ctx);
        } else {
            printf("[SKIP] DFlash2DraftModel(real_weights) & large GEMV bench skipped in --quick mode (<256 MB)\n");
        }
        report_upcoming_pipelines(ctx);

        if (!ok) {
            fprintf(stderr, "\nSOME KERNEL TESTS FAILED\n");
            return 1;
        }
        printf("\nALL AVAILABLE METAL KERNEL TESTS PASSED\n");
        return 0;
    }
}
