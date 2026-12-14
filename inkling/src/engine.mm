#include "inkling/engine.h"

#include <algorithm>
#include <mach/mach_time.h>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

namespace inkling {

namespace {

inline MTLSize make_grid(NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) {
    return MTLSizeMake(x, y, z);
}

struct Mlx8Ref {
    uint32_t w_reg = 0, s_reg = 0, b_reg = 0;
    uint64_t w_off = 0, s_off = 0, b_off = 0;
};

struct DenseRef {
    uint32_t reg = 0;
    uint64_t off = 0;
};

struct MoeExpertRef {
    bool is_mxfp8 = false;
    uint32_t gw_reg = 0, gs_reg = 0, gws2_reg = 0;
    uint64_t gw_off = 0, gs_off = 0, gws2_off = 0;
    uint32_t uw_reg = 0, us_reg = 0, uws2_reg = 0;
    uint64_t uw_off = 0, us_off = 0, uws2_off = 0;
    uint32_t dw_reg = 0, ds_reg = 0, dws2_reg = 0;
    uint64_t dw_off = 0, ds_off = 0, dws2_off = 0;
};

struct PhysLayerWeights {
    bool is_global = false;
    bool is_core = false;
    bool has_attn_input_query = false;

    DenseRef attn_input_query;
    DenseRef input_layernorm;     // sliding
    DenseRef q_input_layernorm;   // global
    DenseRef k_input_layernorm;   // global
    DenseRef v_input_layernorm;   // global

    Mlx8Ref q_proj, k_proj, v_proj, r_proj, gate_proj, o_proj, sink_proj;
    DenseRef q_scale, rel_scale, rel_proj;

    DenseRef k_sconv_static, v_sconv_static; // sliding: [1024,4,1]; global: [4,1024]
    Mlx8Ref k_sconv_wproj, v_sconv_wproj;    // global only

    DenseRef attn_sconv;
    DenseRef post_attn_layernorm;
    DenseRef mlp_input_query;
    DenseRef mlp_gate_weight;
    DenseRef mlp_e_bias;
    MoeExpertRef moe;
    DenseRef mlp_sconv;

    // Loop controllers (core layers 6..17 only): 0=attn, 1=k, 2=v, 3=mlp
    DenseRef ctrl_down[4];
    DenseRef ctrl_forget[4];
    DenseRef ctrl_gain[4];
};

bool resolve_dense(const InklingLoader& loader,
                   const std::vector<uint32_t>& shard_regs,
                   const std::string& name,
                   DenseRef& out,
                   std::string* err) {
    const TensorInfo* ti = loader.find(name);
    if (!ti) {
        if (err) *err = "Missing target tensor: " + name;
        return false;
    }
    out.reg = shard_regs[ti->shard_idx];
    out.off = ti->byte_offset;
    return true;
}

bool resolve_mlx8(const InklingLoader& loader,
                  const std::vector<uint32_t>& shard_regs,
                  const std::string& prefix,
                  Mlx8Ref& out,
                  std::string* err) {
    const TensorInfo* tw = loader.find(prefix + ".weight");
    const TensorInfo* ts = loader.find(prefix + ".scales");
    const TensorInfo* tb = loader.find(prefix + ".biases");
    if (!tw || !ts || !tb) {
        if (err) *err = "Missing MLX-8 tensor trio: " + prefix;
        return false;
    }
    out.w_reg = shard_regs[tw->shard_idx];
    out.w_off = tw->byte_offset;
    out.s_reg = shard_regs[ts->shard_idx];
    out.s_off = ts->byte_offset;
    out.b_reg = shard_regs[tb->shard_idx];
    out.b_off = tb->byte_offset;
    return true;
}

int32_t sample_logits_cpu(const float* logits, int32_t vocab, float temp, float top_p, int32_t top_k, uint64_t& rng_state) {
    if (temp <= 0.0f) {
        int32_t best_i = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_i = i;
            }
        }
        return best_i;
    }

    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(vocab));
    for (int32_t i = 0; i < vocab; ++i) {
        cand.emplace_back(logits[i] / temp, i);
    }
    int32_t k = (top_k > 0 && top_k < vocab) ? top_k : vocab;
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(static_cast<size_t>(k));

    float mx = cand[0].first;
    double sum = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - mx));
        sum += probs[i];
    }
    for (double& p : probs) p /= sum;

    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t cut = probs.size();
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(top_p)) {
                cut = i + 1;
                break;
            }
        }
        probs.resize(cut);
        cand.resize(cut);
        double resum = 0.0;
        for (double p : probs) resum += p;
        for (double& p : probs) p /= resum;
    }

    rng_state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    double u = static_cast<double>(z >> 11) * (1.0 / static_cast<double>(1ULL << 53));

    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (u <= acc) return cand[i].second;
    }
    return cand.back().second;
}

} // namespace

struct InklingEngine::Impl {
    static constexpr uint32_t kMaxChunk = 2048;
    // Profiling ablation (INK_SKIP=stage[,stage...]): dispatches of the named stages are not issued,
    // so the forward-time delta is that stage's cost on the critical path. Results are garbage.
    bool skip_dispatch = false;
    // Forwards with M <= kDecMaxM (plain decode and DSpark verify) run the batch-invariant
    // multi-row kernels in shaders/decode.metal: every row is bit-identical to M = 1.
    static constexpr uint32_t kDecMaxM = 8;
    // Kernel variants are instantiated per row bucket (1, 2, 4, 8) and per weight rows per
    // 16-lane half-simdgroup (R = 1, 2, 4). Per-row arithmetic is identical in every variant.
    // Kernel instantiation for M rows (exact M; every per-row expression is identical across them)
    static uint32_t dec_bucket(uint32_t M) {
        return std::clamp<uint32_t>(M, 1u, 8u);
    }
    // 0 = simdgroup-MMA kernels (dec_mma_*): constant cost for every M (wins only for M >= 4).
    // A row's arithmetic must not depend on M, so all entries of one table must use the same family.
    // Scalar family (R = weight rows per 16-lane half-SG) is fastest for M <= 3, which dominates
    // plain decode and real-prompt verification; R only changes the row->lane mapping.
    uint32_t dec_proj_r[9] = {0, 2, 2, 2, 2, 2, 2, 2, 2};   // indexed by M
    uint32_t dec_lm_r[9]   = {0, 1, 2, 2, 2, 2, 2, 2, 2};
    uint32_t dec_o_r[9]    = {0, 1, 2, 2, 2, 2, 2, 2, 2};
    // MLX-8 "v" kernel family (dec_mlx8v_*, shaders/decode.metal): per-M load-path flags F
    // (bit0 A4 aligned weight loads, bit1 TG-staged scales/biases, bit2 TG-staged x, bit3 staged sum_x).
    // 0 = legacy dec_mlx8_* kernels. Per-row arithmetic is identical in every variant (bitwise; see
    // test_decode_invariance), so these tables only change speed. Env: INK_PROJ_F / INK_O_F / INK_LM_F
    // (one hex digit per M = 1..8). Instantiated: R in {1,2} x F in {1,3,15}; v kernels always run
    // 128-thread TGs (8R rows) and ignore proj_sg. Measured (diag harness, us/visit): attn proj
    // M=1 50.5 -> 48.6 (F=3), M=4 79 -> 70, M=8 147 -> 114 (F=15); o_proj M=1 22.0 -> 21.3 (F=1),
    // M=4 36.8 -> 33.6, M=8 57 -> 53.4 (R=2, F=15). x staging (bit2) loses at M <= 2 (+1..+15 us).
    // Losers (removed): F=2/6/7/14, R=4 (+60..+120 us at M>=2), staging >= 16 KB of x per TG.
    // o_proj R=2 for M >= 2 (free mapping change): -4..-22 us/visit for M = 3..8.
    uint32_t dec_proj_f[9] = {0, 3, 3, 3, 15, 15, 15, 15, 15};
    uint32_t dec_lm_f[9]   = {0, 3, 3, 3, 15, 15, 15, 15, 15};
    uint32_t dec_o_f[9]    = {0, 1, 1, 1, 15, 15, 15, 15, 15};
    MetalBuffer moe_groups_buf;     // DecMoeGroup[4 * 64] (legacy plan uses [0, 64); bucketed plan 4 regions of 64)
    MetalBuffer moe_ctl_buf;        // uint32[32]: bucketed plan -> indirect dispatch args (gu, down per bucket) + #distinct
    MetalBuffer moe_tile_ctr_buf;   // uint32[4096] last-TG counters for fused down+reduce (self-resetting)
    MetalBuffer route_ctr_buf;      // uint32 last-TG counter for fused router + plan (self-resetting)
    MetalBuffer attn_ctr_buf;       // uint32[64] last-TG counters for fused decode attention (self-resetting)
    MetalBuffer ctrl_ctr_buf;       // uint32[32] last-TG counters for fused controller apply + norm

    // simdgroups per threadgroup (rows per TG scale with it; never changes a row's arithmetic)
    uint32_t moe_gu_sg = 2, moe_dn_sg = 2, proj_sg = 4;
    uint32_t moe_gu_rows_nv = 4, moe_gu_rows_mx = 8, moe_dn_rows_nv = 8, moe_dn_rows_mx = 8;
    std::string moe_variant = "";
    // Expert path selection (shaders/decode.metal "moev" family; every choice keeps per-(slot,row) bits):
    //  moe_v  (INK_MOE_V,  default 1): 0 = legacy dec_route_plan + dec_moe_* kernels, 1 = moev kernels.
    //  moe_bk (INK_MOE_BK, default 0): 1 = bucketed plan (groups by routed-token count n -> T = 1/2/4/8
    //         kernels via indirect dispatch, empty groups never launched); 0 = legacy plan layout, T = M.
    //  moe_vf (INK_MOE_F,  default 25): F bits, 1 = 4-byte-aligned loads (A4), 8 = parallel down_fr tail,
    //         16 = per-TG switch to the smallest T' >= the group's token count (EV_SW).
    //  moe_vw (INK_MOE_W,  default 0): 1 = MXFP8 gate_up 16 lanes x 16 B per row (changes that kernel's
    //         reduction tree; applies to every M, so batch invariance holds).
    //  moe_nu (INK_MOE_NU, default 1; unbucketed path): the plan also publishes #distinct experts, so
    //         down_fr TGs of empty groups exit before the last-TG tile counter (expect = #distinct).
    //  route_sg (INK_ROUTE_SG, default 8; dec_route_plan_nu only): router rows (= SGs) per TG, >= 2
    //         (the plan's grouping needs 64 threads); per-row arithmetic is unchanged.
    uint32_t moe_v = 1, moe_bk = 0, moe_vf = 25, moe_vw = 0, moe_nu = 1, route_sg = 8;
    // vpath: the moev kernels actually run (W = 1 geometry only applies to them, not to the legacy fallback)
    uint32_t moe_gu_tgx(bool mx, uint32_t inter, bool vpath) const {
        uint32_t r = mx ? moe_gu_rows_mx : moe_gu_rows_nv;
        if (mx && vpath && moe_vw == 1u) r = 2u * moe_gu_sg;
        return (inter + r - 1u) / r;
    }
    uint32_t moe_dn_tgx(bool mx, uint32_t D) const {
        uint32_t r = mx ? moe_dn_rows_mx : moe_dn_rows_nv;
        return (D + r - 1u) / r;
    }

    static std::string dec_name(const char* base, uint32_t R, uint32_t bucket) {
        return std::string(base) + "_r" + std::to_string(R) + "_m" + std::to_string(bucket) + "_f32";
    }
    static std::string dec_vname(const char* base, uint32_t R, uint32_t bucket, uint32_t F) {
        return std::string(base) + "_r" + std::to_string(R) + "_m" + std::to_string(bucket) + "_f" +
               std::to_string(F) + "_f32";
    }

    struct DecProjItem {
        const Mlx8Ref* w;
        id<MTLBuffer> x;
        NSUInteger x_off;
        id<MTLBuffer> y;
        uint32_t N;
    };

    // One launch computing up to 8 MLX-8 projections that share K, for M <= 8 rows.
    void encode_dec_proj(id<MTLComputeCommandEncoder> enc,
                         const MetalContext& metal,
                         const DecProjItem* items,
                         uint32_t count,
                         uint32_t M,
                         uint32_t K,
                         uint32_t R,
                         uint32_t F = 0u) const {
        // v family: fixed 128-thread TGs (8R rows), K % 256 == 0, K <= 3072
        std::string vname;
        if (R != 0u && F != 0u && (K % 256u) == 0u && K <= 3072u) {
            vname = dec_vname("dec_mlx8v_proj", R, dec_bucket(M), F);
            if (!metal.has_pipeline(vname)) vname.clear();
        }
        InkDecProjParams pp{};
        pp.M = M;
        pp.K = K;
        pp.count = count;
        const uint32_t rows_per_tg = (R == 0u) ? 8u : (!vname.empty() ? 8u * R : 2u * R * proj_sg);
        uint32_t tg_cur = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const Mlx8Ref& w = *items[i].w;
            InkMlx8ProjItem& it = pp.items[i];
            it.w_addr = static_cast<uint64_t>([metal.region_buffer(w.w_reg) gpuAddress]) + w.w_off;
            it.s_addr = static_cast<uint64_t>([metal.region_buffer(w.s_reg) gpuAddress]) + w.s_off;
            it.b_addr = static_cast<uint64_t>([metal.region_buffer(w.b_reg) gpuAddress]) + w.b_off;
            it.x_addr = static_cast<uint64_t>([items[i].x gpuAddress]) + items[i].x_off;
            it.y_addr = static_cast<uint64_t>([items[i].y gpuAddress]);
            it.N = items[i].N;
            it.tg_start = tg_cur;
            tg_cur += (items[i].N + rows_per_tg - 1u) / rows_per_tg;
            it.tg_end = tg_cur;
        }
        [enc setComputePipelineState:metal.pipeline(!vname.empty() ? vname
                                                   : R == 0u ? std::string("dec_mma_proj_f32")
                                                   : dec_name("dec_mlx8_proj", R, dec_bucket(M)))];
        [enc setBytes:&pp length:sizeof(pp) atIndex:0];
        const uint32_t tpt = (R == 0u || !vname.empty()) ? 128u : 32u * proj_sg;
        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(tg_cur) threadsPerThreadgroup:make_grid(tpt)];
    }

    std::vector<uint32_t> shard_regions;
    uint32_t gguf_region = UINT32_MAX;

    Mlx8Ref embed_tokens;
    DenseRef embed_norm;
    DenseRef message_queries;
    DenseRef final_input_query;
    DenseRef final_norm;
    Mlx8Ref lm_head;
    std::vector<PhysLayerWeights> phys;
    std::vector<int32_t> visit_to_phys;

    MetalBuffer token_ids_buf;      // int32[kMaxChunk]
    MetalBuffer x_buf;              // float[kMaxChunk, 2304]
    MetalBuffer residual_buf;       // float[kMaxChunk, 2304]
    MetalBuffer prelude_buf;        // float[kMaxChunk, 2304]
    MetalBuffer block_bufs[6];      // float[kMaxChunk, 2304]
    MetalBuffer pass_msg_bufs[12];  // float[4, kMaxChunk, 2304]

    MetalBuffer attn_in_buf;        // float[3, kMaxChunk, 2304]
    MetalBuffer parts_ctrl_buf[3];  // float[kMaxChunk, 2304]
    MetalBuffer ctrl_pair_buf;      // float[kMaxChunk, 4608]
    MetalBuffer ctrl_hidden_buf;    // float[kMaxChunk, 64]
    MetalBuffer norm_q_buf;         // float[kMaxChunk, 2304]
    MetalBuffer norm_k_buf;         // float[kMaxChunk, 2304]
    MetalBuffer norm_v_buf;         // float[kMaxChunk, 2304]

    MetalBuffer q_buf;              // float[kMaxChunk, 3072]
    MetalBuffer r_buf;              // float[kMaxChunk, 384]
    MetalBuffer attn_gate_buf;      // float[kMaxChunk, 3072]
    MetalBuffer sink_buf;           // float[kMaxChunk, 24]
    MetalBuffer k_raw_buf;          // float[kMaxChunk, 1024]
    MetalBuffer v_raw_buf;          // float[kMaxChunk, 1024]
    MetalBuffer dyn_k_buf;          // float[kMaxChunk, 32]
    MetalBuffer dyn_v_buf;          // float[kMaxChunk, 32]
    MetalBuffer k_buf;              // float[kMaxChunk, 1024]
    MetalBuffer v_buf;              // float[kMaxChunk, 1024]

    MetalBuffer split_m_buf;        // float[24, 64]
    MetalBuffer split_l_buf;        // float[24, 64]
    MetalBuffer split_o_buf;        // float[24, 64, 128]
    MetalBuffer attn_out_buf;       // float[kMaxChunk, 3072]
    MetalBuffer o_buf;              // float[kMaxChunk, 2304]
    MetalBuffer attn_sconv_buf;     // float[kMaxChunk, 2304]

    MetalBuffer mlp_in_buf;         // float[kMaxChunk, 2304]
    MetalBuffer h_norm_buf;         // float[kMaxChunk, 2304]
    MetalBuffer router_logits_buf;  // float[kMaxChunk, 128]
    MetalBuffer top_ids_buf;        // uint32[kMaxChunk * 8]
    MetalBuffer top_weights_buf;    // float[kMaxChunk * 8]
    MetalBuffer expert_offsets_buf; // uint32[129]
    MetalBuffer work_items_buf;     // uint32[kMaxChunk * 8 * 2]
    MetalBuffer slot_to_work_buf;   // uint32[kMaxChunk * 8]
    MetalBuffer active_experts_buf; // uint32[128]
    MetalBuffer mma_tiles_buf;      // uint4[512]
    MetalBuffer indirect_args_buf;  // uint32[12] (MTLDispatchThreadgroupsIndirectArguments x4)
    MetalBuffer moe_act_buf;        // float[kMaxChunk * 8, 1152]
    MetalBuffer moe_exp_out_buf;    // float[kMaxChunk * 8, 2304]
    MetalBuffer mlp_raw_buf;        // float[kMaxChunk, 2304]
    MetalBuffer mlp_sconv_buf;      // float[kMaxChunk, 2304]

    MetalBuffer h_final_buf;        // float[kMaxChunk, 2304]
    MetalBuffer logits_buf;         // float[8, 200058]
    MetalBuffer argmax_vals_buf;    // float[8 * 256] (per-row chunk maxima for argmax_*_rows)
    MetalBuffer argmax_idxs_buf;    // int32[8 * 256]
    MetalBuffer poison_x_buf;       // INK_POISON_X debug only: float[8, 2304] of NaN
    // Decode-path host switches (env; both keep every output bit identical):
    //  INK_PRELUDE_COPY=1: old prelude -> x_buf copy (+2 barriers) at the loop-pass starts (visits 18 / 30)
    //  INK_ARGMAX_SERIAL=1: old per-row argmax_softcap_stage1 / argmax_stage2 pairs (2 * rows - 1 barriers)
    //  INK_ATTN_MERGE=0: dec_attn_fused_serial_f32 (serial split merge, counter round trip at 1 split)
    bool prelude_copy = false;
    bool argmax_serial = false;
    bool attn_merge_serial = false;
    //  INK_ROUTE_V4=0: dec_route_plan_nus_m{M} (scalar expert layout, bias loaded after the handoff)
    bool route_v4 = true;
    // Decode latency kernels (spec §6.4, re-baseline A/B; both switches CHANGE output bits):
    //  INK_DEC_LAT=0: AttnRes / RMSNorm / controller apply from ops.metal (relaxed math) as before,
    //    and the global q/k/v input norms as attn_res + 3 rmsnorm instead of dec_attn_res_qkvnorm_1k.
    //  INK_CTRL_ROWS=0: old dec_ctrl_rms_down_f32 (one 32-lane TG per hidden row); 2/4/8 forces the
    //    wide dec_ctrl_down_w{ROWS} for every launch (ROWS never changes bits; default: see encode_dec_ctrl_down).
    //  INK_AR_BURST=0 (bit-identical): decode.metal AttnRes generic body instead of the per-shape burst kernels.
    bool dec_lat = true;
    bool ar_burst = true;
    int32_t ctrl_rows = -1;   // -1 = default table
    // Deferred MoE tail (spec §6.5, bit-identical): the decode-path expert down runs the plain kernel and
    // the next visit's input AttnRes (or the final AttnRes) materializes x / the mlp_sconv ring from
    // expert_out (dec_attn_res*_xin_*), for forwards with M <= xin_max_m. Both paths store the same x / ring
    // bits (tested), so choosing per M is legal; row m re-sums rows m-3..m, so the xin kernel loses from
    // M = 4 on. INK_XIN=<max M> (0 = down_fr everywhere, 8 = every decode forward), default 3.
    uint32_t xin_max_m = 3;
    // Fused decode levels (spec §6.6; all bit-identical to the unfused chains, tested, so each is chosen per
    // forward by M):
    //  INK_RMS_ROUTE=<max M> (0 = off): message visits' post-attention RMSNorm folded into the route plan
    //    (dec_route_plan_rms_m{M}; replaces dec_rmsnorm + barrier).
    //  INK_AR_ROUTE=<max M> (0 = off): no-message visits' mlp AttnRes-norm as a redundant prologue of the route
    //    plan (dec_ar_route_plan_s{NS}, grid (G, M); replaces AttnRes-norm + barrier). INK_ARROUTE_G=<G> forces
    //    G (a divisor of 128; never changes bits), default ar_route_g[M].
    //  INK_AR_CTRL=<max M> (0 = off): message visits' AttnRes (+ deferred MoE tail) as a redundant prologue of the
    //    wide ctrl_down (dec_ar_ctrl_down[_xin]_w{ROWS}_s{NS}; input and mlp side; replaces AttnRes + barrier).
    //    INK_AR_CTRL_ROWS=2|4|8 forces ROWS (never changes bits), default ar_ctrl_rows[M].
    uint32_t rms_route_max_m = 8;
    uint32_t ar_route_max_m = 8;
    uint32_t ar_route_g[9] = {0, 16, 16, 8, 8, 4, 4, 4, 4};
    uint32_t ar_ctrl_max_m = 8;
    uint32_t ar_ctrl_rows[9] = {0, 4, 8, 8, 8, 8, 8, 8, 8};
    MetalBuffer out_tokens_buf;     // int32[8]

    MetalBuffer tap_bufs[4];
    MetalBuffer pending_tap_bufs[4];

    void encode_mlx8_linear(id<MTLComputeCommandEncoder> enc,
                            const MetalContext& metal,
                            const Mlx8Ref& w,
                            id<MTLBuffer> x, NSUInteger x_off,
                            id<MTLBuffer> y, NSUInteger y_off,
                            uint32_t M, uint32_t N, uint32_t K, uint32_t add_res = 0) const {
        if (M == 1) {
            InkGemvParams p{w.w_off, w.s_off, w.b_off, K, N, add_res, 1.0f};
            id<MTLComputePipelineState> pso = (N <= 64)
                ? metal.pipeline("gemv_mlx8_smalln_f32")
                : ((N <= 4096) ? metal.pipeline("gemv_mlx8_8rows_f32") : metal.pipeline("gemv_mlx8_f32"));
            [enc setComputePipelineState:pso];
            [enc setBuffer:metal.region_buffer(w.w_reg) offset:0 atIndex:0];
            [enc setBuffer:metal.region_buffer(w.s_reg) offset:0 atIndex:1];
            [enc setBuffer:metal.region_buffer(w.b_reg) offset:0 atIndex:2];
            [enc setBuffer:x offset:x_off atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            if (N <= 64) {
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(N) threadsPerThreadgroup:make_grid(128)];
            } else if (N <= 4096) {
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((N + 7) / 8) threadsPerThreadgroup:make_grid(128)];
            } else {
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((N + 15) / 16) threadsPerThreadgroup:make_grid(128)];
            }
        } else if (M <= 8) {
            InkGemmParams p{w.w_off, w.s_off, w.b_off, M, N, K, add_res, 1.0f, 0};
            const bool use_32r = (N >= 384);
            [enc setComputePipelineState:metal.pipeline(use_32r ? "gemm_skinny_mlx8_32r_f32" : "gemm_skinny_mlx8_f32")];
            [enc setBuffer:metal.region_buffer(w.w_reg) offset:0 atIndex:0];
            [enc setBuffer:metal.region_buffer(w.s_reg) offset:0 atIndex:1];
            [enc setBuffer:metal.region_buffer(w.b_reg) offset:0 atIndex:2];
            [enc setBuffer:x offset:x_off atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            if (use_32r) {
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((N + 31) / 32) threadsPerThreadgroup:make_grid(256)];
            } else {
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((N + 7) / 8) threadsPerThreadgroup:make_grid(128)];
            }
        } else {
            InkGemmParams p{w.w_off, w.s_off, w.b_off, M, N, K, add_res, 1.0f, 0};
            if (M >= 64u && N > 32u && (K & 63u) == 0u) {
                [enc setComputePipelineState:metal.pipeline("gemm_tiled_mlx8_64x64_f32")];
                [enc setBuffer:metal.region_buffer(w.w_reg) offset:0 atIndex:0];
                [enc setBuffer:metal.region_buffer(w.s_reg) offset:0 atIndex:1];
                [enc setBuffer:metal.region_buffer(w.b_reg) offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:y offset:y_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((N + 63) / 64, (M + 63) / 64)
                    threadsPerThreadgroup:make_grid(256)];
            } else if (N > 32u && (K & 63u) == 0u) {
                [enc setComputePipelineState:metal.pipeline("gemm_tiled_mlx8_32x64_f32")];
                [enc setBuffer:metal.region_buffer(w.w_reg) offset:0 atIndex:0];
                [enc setBuffer:metal.region_buffer(w.s_reg) offset:0 atIndex:1];
                [enc setBuffer:metal.region_buffer(w.b_reg) offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:y offset:y_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((N + 63) / 64, (M + 31) / 32)
                    threadsPerThreadgroup:make_grid(128)];
            } else {
                [enc setComputePipelineState:metal.pipeline("gemm_tiled_mlx8_f32")];
                [enc setBuffer:metal.region_buffer(w.w_reg) offset:0 atIndex:0];
                [enc setBuffer:metal.region_buffer(w.s_reg) offset:0 atIndex:1];
                [enc setBuffer:metal.region_buffer(w.b_reg) offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:y offset:y_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((N + 31) / 32, (M + 31) / 32)
                    threadsPerThreadgroup:make_grid(128)];
            }
        }
    }

    void encode_copy(id<MTLComputeCommandEncoder> enc,
                     const MetalContext& metal,
                     id<MTLBuffer> src, NSUInteger src_off,
                     id<MTLBuffer> dst, NSUInteger dst_off,
                     uint32_t count) const {
        [enc setComputePipelineState:metal.pipeline("copy_f32")];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBytes:&count length:sizeof(count) atIndex:2];
        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((count + 255) / 256) threadsPerThreadgroup:make_grid(256)];
    }

    // Controller stage 2 + RMSNorm(weight) fused (last TG per (part, row)); decode path only.
    void encode_ctrl_apply_norm(id<MTLComputeCommandEncoder> enc, const MetalContext& metal,
                                const InkCtrl3Params& c3, const DenseRef* const* norm_w,
                                id<MTLBuffer> const* norm_dst, uint32_t count, uint32_t M, uint32_t D) const {
        struct { uint64_t w[3]; uint64_t dst[3]; } np{};
        for (uint32_t j = 0; j < count; ++j) {
            np.w[j] = metal.region_buffer(norm_w[j]->reg).gpuAddress + norm_w[j]->off;
            np.dst[j] = norm_dst[j].gpuAddress;
        }
        [enc setComputePipelineState:metal.pipeline("dec_ctrl_apply_norm_f32")];
        [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBytes:&c3 length:sizeof(c3) atIndex:1];
        [enc setBytes:&np length:sizeof(np) atIndex:2];
        [enc setBuffer:ctrl_ctr_buf.mtl_buffer() offset:0 atIndex:3];
        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 127) / 128, M, count) threadsPerThreadgroup:make_grid(128)];
    }

    // Decode-path controller stage 1 (M <= 8): wide dec_ctrl_down_w{ROWS} (288 threads, all loads in one
    // round; D = 2304, rank = 64) or the old 32-lane dec_ctrl_rms_down_f32 (INK_CTRL_ROWS=0 / other shapes).
    // Every TG re-reads its x / msg rows, so fewer TGs (more ROWS) win once M * count grows; cold-weight
    // microbench (us, count 1, M = 1/4/5/8): ROWS 2 = 4.8/6.8/7.1/16.7, ROWS 4 = 6.6/6.8/6.9/10.3, old = 9.4/9.3/9.4/9.7.
    // In the engine (6-round ABBA) ROWS 2 wins up to M * count = 5, ROWS 4 above; ROWS 8 is 0.18-0.43 ms slower.
    // ROWS never changes a row's bits, so this per-launch choice keeps batch invariance.
    void encode_dec_ctrl_down(id<MTLComputeCommandEncoder> enc, const MetalContext& metal,
                              const InkCtrl3Params& c3, uint32_t count) const {
        const uint32_t M = c3.M;
        uint32_t rows = (ctrl_rows >= 0) ? static_cast<uint32_t>(ctrl_rows) : (M * count <= 5u ? 2u : 4u);
        if (c3.D != 2304u || c3.rank != 64u) rows = 0u;
        [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBytes:&c3 length:sizeof(c3) atIndex:1];
        if (rows != 0u) {
            [enc setComputePipelineState:metal.pipeline(rows == 2u ? "dec_ctrl_down_w2_f32"
                                                        : rows == 4u ? "dec_ctrl_down_w4_f32" : "dec_ctrl_down_w8_f32")];
            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(c3.rank / rows, count, M) threadsPerThreadgroup:make_grid(288)];
        } else {
            [enc setComputePipelineState:metal.pipeline("dec_ctrl_rms_down_f32")];
            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(c3.rank, count, M) threadsPerThreadgroup:make_grid(32)];
        }
    }

    // Decode-path controller stage 2: dec_ctrl_apply_f32 (rank 64, safe math) or ops.metal controller_apply_3_f32.
    void encode_dec_ctrl_apply(id<MTLComputeCommandEncoder> enc, const MetalContext& metal,
                               const InkCtrl3Params& c3, uint32_t count) const {
        const bool dec_k = dec_lat && c3.rank == 64u;
        [enc setComputePipelineState:metal.pipeline(dec_k ? "dec_ctrl_apply_f32" : "controller_apply_3_f32")];
        [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBytes:&c3 length:sizeof(c3) atIndex:1];
        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((c3.D + 127) / 128, c3.M, count) threadsPerThreadgroup:make_grid(128)];
    }

    // Optional replacement of the decode-path ctrl_down launch (the fused dec_ar_ctrl_down of spec §6.6, which
    // also computes the controller's x = the AttnRes output). Called with the controller's c3 and count.
    using CtrlDownFn = std::function<void(const InkCtrl3Params&, uint32_t)>;

    void encode_controller(id<MTLComputeCommandEncoder> enc,
                           const MetalContext& metal,
                           const PhysLayerWeights& pw,
                           int ctrl_idx,
                           id<MTLBuffer> x_in,
                           id<MTLBuffer> msg_buf, NSUInteger msg_off,
                           id<MTLBuffer> out_buf,
                           uint32_t M, uint32_t D, uint32_t rank, float eps,
                           const DenseRef* norm_w = nullptr, id<MTLBuffer> norm_dst = nil,
                           const CtrlDownFn* down_fn = nullptr) const {
        InkControllerParams cp{};
        cp.forget_w_off = pw.ctrl_forget[ctrl_idx].off;
        cp.gain_w_off = pw.ctrl_gain[ctrl_idx].off;
        cp.M = M;
        cp.D = D;
        cp.rank = rank;
        cp.eps = eps;

        if (M <= kDecMaxM) {
            // Batch-invariant path (same per-row arithmetic for M = 1..8)
            InkCtrl3Params c3{};
            c3.M = M;
            c3.D = D;
            c3.rank = rank;
            c3.eps = eps;
            c3.down_addrs[0] = metal.region_buffer(pw.ctrl_down[ctrl_idx].reg).gpuAddress + pw.ctrl_down[ctrl_idx].off;
            c3.forget_addrs[0] = metal.region_buffer(pw.ctrl_forget[ctrl_idx].reg).gpuAddress + pw.ctrl_forget[ctrl_idx].off;
            c3.gain_addrs[0] = metal.region_buffer(pw.ctrl_gain[ctrl_idx].reg).gpuAddress + pw.ctrl_gain[ctrl_idx].off;
            c3.x_addrs[0] = x_in.gpuAddress;
            c3.msg_addrs[0] = msg_buf.gpuAddress + msg_off;
            c3.out_addrs[0] = out_buf.gpuAddress;
            if (down_fn) (*down_fn)(c3, 1u); else encode_dec_ctrl_down(enc, metal, c3, 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (norm_w != nullptr) {
                const DenseRef* nw[1] = {norm_w};
                id<MTLBuffer> nd[1] = {norm_dst};
                encode_ctrl_apply_norm(enc, metal, c3, nw, nd, 1u, M, D);
                return;
            }
            encode_dec_ctrl_apply(enc, metal, c3, 1u);
            return;
        }

        if (M == 1) {
            [enc setComputePipelineState:metal.pipeline("controller_rms_down_m1_f32")];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:msg_buf offset:msg_off atIndex:1];
            [enc setBuffer:metal.region_buffer(pw.ctrl_down[ctrl_idx].reg) offset:0 atIndex:2];
            [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            [enc setBytes:&pw.ctrl_down[ctrl_idx].off length:sizeof(pw.ctrl_down[ctrl_idx].off) atIndex:5];
            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(rank) threadsPerThreadgroup:make_grid(32)];
        } else {
            [enc setComputePipelineState:metal.pipeline("controller_rms_concat_f32")];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:msg_buf offset:msg_off atIndex:1];
            [enc setBuffer:ctrl_pair_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(256)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            InkGemmParams gp{pw.ctrl_down[ctrl_idx].off, 0, 0, M, rank, 2 * D, 0, 1.0f, 0};
            if (M >= 16u && (D & 31u) == 0u) {
                [enc setComputePipelineState:metal.pipeline("gemm_tiled_bf16_32x64_f32")];
                [enc setBuffer:metal.region_buffer(pw.ctrl_down[ctrl_idx].reg) offset:0 atIndex:0];
                [enc setBuffer:ctrl_pair_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((rank + 63) / 64, (M + 31) / 32) threadsPerThreadgroup:make_grid(128)];
            } else {
                [enc setComputePipelineState:metal.pipeline("gemm_bf16_f32")];
                [enc setBuffer:metal.region_buffer(pw.ctrl_down[ctrl_idx].reg) offset:0 atIndex:0];
                [enc setBuffer:ctrl_pair_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((rank + 7) / 8, M) threadsPerThreadgroup:make_grid(128)];
            }
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:metal.pipeline("controller_apply_f32")];
        [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:metal.region_buffer(pw.ctrl_forget[ctrl_idx].reg) offset:0 atIndex:1];
        [enc setBuffer:metal.region_buffer(pw.ctrl_gain[ctrl_idx].reg) offset:0 atIndex:2];
        [enc setBuffer:x_in offset:0 atIndex:3];
        [enc setBuffer:msg_buf offset:msg_off atIndex:4];
        [enc setBuffer:out_buf offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 127) / 128, M) threadsPerThreadgroup:make_grid(128)];
    }

    void encode_attn_controllers(id<MTLComputeCommandEncoder> enc,
                                 const MetalContext& metal,
                                 const PhysLayerWeights& pw,
                                 id<MTLBuffer> const part_bufs[3],
                                 NSUInteger const part_offs[3],
                                 id<MTLBuffer> pass_msg_buf,
                                 uint32_t count,
                                 uint32_t M, uint32_t D, uint32_t rank, float eps,
                                 const DenseRef* const* norm_w = nullptr, id<MTLBuffer> const* norm_dst = nullptr,
                                 const CtrlDownFn* down_fn = nullptr) const {
        InkCtrl3Params c3{};
        c3.M = M;
        c3.D = D;
        c3.rank = rank;
        c3.eps = eps;
        for (uint32_t j = 0; j < count; ++j) {
            c3.down_addrs[j] = metal.region_buffer(pw.ctrl_down[j].reg).gpuAddress + pw.ctrl_down[j].off;
            c3.forget_addrs[j] = metal.region_buffer(pw.ctrl_forget[j].reg).gpuAddress + pw.ctrl_forget[j].off;
            c3.gain_addrs[j] = metal.region_buffer(pw.ctrl_gain[j].reg).gpuAddress + pw.ctrl_gain[j].off;
            c3.x_addrs[j] = part_bufs[j].gpuAddress + part_offs[j];
            c3.msg_addrs[j] = pass_msg_buf.gpuAddress + static_cast<uint64_t>(j) * M * D * sizeof(float);
            c3.out_addrs[j] = parts_ctrl_buf[j].gpu_address();
        }

        if (M <= kDecMaxM) {
            // Batch-invariant path (same per-row arithmetic for M = 1..8)
            if (down_fn) (*down_fn)(c3, count); else encode_dec_ctrl_down(enc, metal, c3, count);
        } else if (M == 1) {
            [enc setComputePipelineState:metal.pipeline("controller_rms_down_3_f32")];
            [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBytes:&c3 length:sizeof(c3) atIndex:1];
            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(rank, count) threadsPerThreadgroup:make_grid(32)];
        } else {
            const NSUInteger pair_stride = static_cast<NSUInteger>(kMaxChunk) * (2ULL * D) * sizeof(float);
            const NSUInteger hid_pack_stride = static_cast<NSUInteger>(M) * rank * sizeof(float);

            [enc setComputePipelineState:metal.pipeline("controller_rms_concat_f32")];
            for (uint32_t j = 0; j < count; ++j) {
                InkControllerParams cp{pw.ctrl_forget[j].off, pw.ctrl_gain[j].off, M, D, rank, eps};
                NSUInteger msg_off = static_cast<NSUInteger>(j) * M * D * sizeof(float);
                [enc setBuffer:part_bufs[j] offset:part_offs[j] atIndex:0];
                [enc setBuffer:pass_msg_buf offset:msg_off atIndex:1];
                [enc setBuffer:ctrl_pair_buf.mtl_buffer() offset:static_cast<NSUInteger>(j) * pair_stride atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(256)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const bool use_tiled_bf16 = (M >= 16u && (D & 31u) == 0u);
            [enc setComputePipelineState:metal.pipeline(use_tiled_bf16 ? "gemm_tiled_bf16_32x64_f32" : "gemm_bf16_f32")];
            for (uint32_t j = 0; j < count; ++j) {
                InkGemmParams gp{pw.ctrl_down[j].off, 0, 0, M, rank, 2 * D, 0, 1.0f, 0};
                [enc setBuffer:metal.region_buffer(pw.ctrl_down[j].reg) offset:0 atIndex:0];
                [enc setBuffer:ctrl_pair_buf.mtl_buffer() offset:static_cast<NSUInteger>(j) * pair_stride atIndex:1];
                [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:static_cast<NSUInteger>(j) * hid_pack_stride atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                if (!skip_dispatch) [enc dispatchThreadgroups:(use_tiled_bf16
                    ? make_grid((rank + 63) / 64, (M + 31) / 32)
                    : make_grid((rank + 7) / 8, M)) threadsPerThreadgroup:make_grid(128)];
            }
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (norm_w != nullptr && M <= kDecMaxM) {
            encode_ctrl_apply_norm(enc, metal, c3, norm_w, norm_dst, count, M, D);
            return;
        }
        if (M <= kDecMaxM) {
            encode_dec_ctrl_apply(enc, metal, c3, count);
            return;
        }
        [enc setComputePipelineState:metal.pipeline("controller_apply_3_f32")];
        [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBytes:&c3 length:sizeof(c3) atIndex:1];
        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 127) / 128, M, count) threadsPerThreadgroup:make_grid(128)];
    }

    // Runs dec_a4_selfcheck_u32 once; true if every byte of the A4 load helpers matched (or no pipeline).
    bool a4_selfcheck(MetalContext& metal) const {
        if (!metal.has_pipeline("dec_a4_selfcheck_u32")) return true;
        MetalBuffer buf = metal.alloc_shared(1024, "ink_a4_check");
        MetalBuffer out = metal.alloc_shared(16, "ink_a4_check_out");
        if (!buf || !out) return true;
        auto* b = static_cast<uint8_t*>(buf.contents());
        for (uint32_t i = 0; i < 1024; ++i) b[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
        std::memset(out.contents(), 0, 16);
        id<MTLCommandBuffer> cb = [metal.queue() commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:metal.pipeline("dec_a4_selfcheck_u32")];
        [e setBuffer:buf.mtl_buffer() offset:0 atIndex:0];
        [e setBuffer:out.mtl_buffer() offset:0 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted && static_cast<const uint32_t*>(out.contents())[0] == 0u;
    }

    void load_dec_tuning() {
        auto parse = [](const char* env, uint32_t* tab) {
            const char* v = std::getenv(env);
            if (!v) return;
            for (int m = 1; m <= 8 && v[m - 1] != '\0'; ++m) {
                if (v[m - 1] >= '0' && v[m - 1] <= '4') tab[m] = static_cast<uint32_t>(v[m - 1] - '0');
            }
        };
        parse("INK_PROJ_R", dec_proj_r);
        parse("INK_LM_R", dec_lm_r);
        parse("INK_O_R", dec_o_r);
        auto parse_hex = [](const char* env, uint32_t* tab) {
            const char* v = std::getenv(env);
            if (!v) return;
            for (int m = 1; m <= 8 && v[m - 1] != '\0'; ++m) {
                const char c = v[m - 1];
                if (c >= '0' && c <= '9') tab[m] = static_cast<uint32_t>(c - '0');
                else if (c >= 'a' && c <= 'f') tab[m] = static_cast<uint32_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') tab[m] = static_cast<uint32_t>(c - 'A' + 10);
            }
        };
        parse_hex("INK_PROJ_F", dec_proj_f);
        parse_hex("INK_LM_F", dec_lm_f);
        parse_hex("INK_O_F", dec_o_f);
        if (const char* v = std::getenv("INK_MOE_GU_SG")) moe_gu_sg = std::clamp(std::atoi(v), 1, 8);
        if (const char* v = std::getenv("INK_MOE_DN_SG")) moe_dn_sg = std::clamp(std::atoi(v), 1, 8);
        if (const char* v = std::getenv("INK_PROJ_SG")) proj_sg = std::clamp(std::atoi(v), 1, 8);
        if (const char* v = std::getenv("INK_MOE_V")) moe_v = static_cast<uint32_t>(std::atoi(v));
        if (const char* v = std::getenv("INK_MOE_BK")) moe_bk = static_cast<uint32_t>(std::atoi(v));
        if (const char* v = std::getenv("INK_MOE_F")) moe_vf = static_cast<uint32_t>(std::atoi(v)) & 25u;
        if (const char* v = std::getenv("INK_MOE_W")) moe_vw = static_cast<uint32_t>(std::atoi(v)) & 1u;
        if (const char* v = std::getenv("INK_MOE_NU")) moe_nu = static_cast<uint32_t>(std::atoi(v));
        if (const char* v = std::getenv("INK_ROUTE_SG")) route_sg = static_cast<uint32_t>(std::clamp(std::atoi(v), 2, 8));
        prelude_copy = std::getenv("INK_PRELUDE_COPY") != nullptr && std::atoi(std::getenv("INK_PRELUDE_COPY")) != 0;
        argmax_serial = std::getenv("INK_ARGMAX_SERIAL") != nullptr && std::atoi(std::getenv("INK_ARGMAX_SERIAL")) != 0;
        attn_merge_serial = std::getenv("INK_ATTN_MERGE") != nullptr && std::atoi(std::getenv("INK_ATTN_MERGE")) == 0;
        route_v4 = !(std::getenv("INK_ROUTE_V4") != nullptr && std::atoi(std::getenv("INK_ROUTE_V4")) == 0);
        dec_lat = !(std::getenv("INK_DEC_LAT") != nullptr && std::atoi(std::getenv("INK_DEC_LAT")) == 0);
        ar_burst = !(std::getenv("INK_AR_BURST") != nullptr && std::atoi(std::getenv("INK_AR_BURST")) == 0);
        if (const char* v = std::getenv("INK_XIN")) xin_max_m = static_cast<uint32_t>(std::clamp(std::atoi(v), 0, 8));
        if (const char* v = std::getenv("INK_RMS_ROUTE")) rms_route_max_m = static_cast<uint32_t>(std::clamp(std::atoi(v), 0, 8));
        if (const char* v = std::getenv("INK_AR_ROUTE")) ar_route_max_m = static_cast<uint32_t>(std::clamp(std::atoi(v), 0, 8));
        if (const char* v = std::getenv("INK_AR_CTRL")) ar_ctrl_max_m = static_cast<uint32_t>(std::clamp(std::atoi(v), 0, 8));
        if (const char* v = std::getenv("INK_ARROUTE_G")) {
            const int g = std::atoi(v);
            if (g >= 1 && g <= 128 && (128 % g) == 0) {
                for (uint32_t m = 1; m <= 8; ++m) ar_route_g[m] = static_cast<uint32_t>(g);
            } else {
                std::fprintf(stderr, "[inkling] warning: INK_ARROUTE_G=%s ignored (use a divisor of 128)\n", v);
            }
        }
        if (const char* v = std::getenv("INK_AR_CTRL_ROWS")) {
            const int r = std::atoi(v);
            if (r == 2 || r == 4 || r == 8) {
                for (uint32_t m = 1; m <= 8; ++m) ar_ctrl_rows[m] = static_cast<uint32_t>(r);
            } else {
                std::fprintf(stderr, "[inkling] warning: INK_AR_CTRL_ROWS=%s ignored (use 2|4|8)\n", v);
            }
        }
        if (const char* v = std::getenv("INK_CTRL_ROWS")) {
            const int32_t r = std::atoi(v);
            if (r == 0 || r == 2 || r == 4 || r == 8) {
                ctrl_rows = r;
            } else {
                std::fprintf(stderr, "[inkling] warning: INK_CTRL_ROWS=%s ignored (use 0|2|4|8)\n", v);
            }
        }
        moe_gu_rows_nv = 2 * moe_gu_sg; moe_gu_rows_mx = 4 * moe_gu_sg;
        moe_dn_rows_nv = 4 * moe_dn_sg; moe_dn_rows_mx = 4 * moe_dn_sg;

    }

    bool run_forward(const InklingConfig& cfg,
                     MetalContext& metal,
                     InklingKvCache& kv,
                     const int32_t* tokens,
                     uint32_t M,
                     uint32_t pos_offset,
                     bool capture_taps,
                     bool compute_logits,
                     bool logits_last_only,
                     float temp,
                     StageTimings* stage_profile,
                     double* out_gpu_ms,
                     std::string* err) {
        if (M == 0 || M > kMaxChunk) {
            if (err) *err = "Invalid chunk size M in run_forward";
            return false;
        }
        if (!kv.ensure_capacity(pos_offset + M, err)) {
            return false;
        }

        std::memcpy(token_ids_buf.contents(), tokens, static_cast<size_t>(M) * sizeof(int32_t));

        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
        const uint32_t n_q = static_cast<uint32_t>(cfg.num_attention_heads);
        const uint32_t n_kv = static_cast<uint32_t>(cfg.num_key_value_heads);
        const uint32_t hd = static_cast<uint32_t>(cfg.head_dim);
        const uint32_t q_dim = n_q * hd;
        const uint32_t kv_dim = n_kv * hd;
        const uint32_t r_dim = n_q * static_cast<uint32_t>(cfg.d_rel);
        const uint32_t inter = static_cast<uint32_t>(cfg.intermediate_size);
        const uint32_t top_k = static_cast<uint32_t>(cfg.num_experts_per_tok);
        const uint32_t n_exp = static_cast<uint32_t>(cfg.n_routed_experts);
        const uint32_t rank = static_cast<uint32_t>(cfg.loop_config.gate_rank);
        const uint32_t unpadded_vocab = static_cast<uint32_t>(cfg.unpadded_vocab_size);
        const float eps = cfg.rms_norm_eps;

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [metal.queue() commandBuffer];
            const bool do_prof = (stage_profile != nullptr) && metal.device_info().supports_timestamp_counters;
            // Max ~400 stage encoders in 48 visits; 1024 sample slots is plenty
            id<MTLCounterSampleBuffer> sbuf = do_prof ? metal.create_timestamp_sample_buffer(2048) : nil;
            uint32_t sample_cursor = 0;
            struct SampleSpan { uint32_t s0, s1; double* dst; };
            std::vector<SampleSpan> spans;
            if (sbuf) spans.reserve(512);

            auto use_indirect_resources = [&](id<MTLComputeCommandEncoder> e) {
                kv.encode_use_global_pages(e);
                for (uint32_t r : shard_regions) {
                    if (r != UINT32_MAX) {
                        [e useResource:metal.region_buffer(r) usage:MTLResourceUsageRead];
                    }
                }
                for (int i = 0; i < 6; ++i) {
                    [e useResource:block_bufs[i].mtl_buffer() usage:MTLResourceUsageRead];
                }
                [e useResource:prelude_buf.mtl_buffer() usage:MTLResourceUsageRead];  // AttnRes state at visits 18 / 30
                [e useResource:x_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e useResource:residual_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                // written through c3.x_addrs by dec_ar_ctrl_down (spec §6.6)
                [e useResource:attn_in_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e useResource:mlp_in_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                for (int i = 0; i < 12; ++i) {
                    [e useResource:pass_msg_bufs[i].mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                }
                for (int i = 0; i < 3; ++i) {
                    [e useResource:parts_ctrl_buf[i].mtl_buffer() usage:MTLResourceUsageWrite];
                }
                [e useResource:norm_q_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e useResource:norm_k_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e useResource:norm_v_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e useResource:h_norm_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e useResource:q_buf.mtl_buffer() usage:MTLResourceUsageWrite];
                [e useResource:r_buf.mtl_buffer() usage:MTLResourceUsageWrite];
                [e useResource:attn_gate_buf.mtl_buffer() usage:MTLResourceUsageWrite];
                [e useResource:sink_buf.mtl_buffer() usage:MTLResourceUsageWrite];
                [e useResource:k_raw_buf.mtl_buffer() usage:MTLResourceUsageWrite];
                [e useResource:v_raw_buf.mtl_buffer() usage:MTLResourceUsageWrite];
                [e useResource:dyn_k_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e useResource:dyn_v_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e useResource:logits_buf.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            };

            id<MTLComputeCommandEncoder> enc = nil;
            double dummy_ms[12] = {};
            double* st_embed = stage_profile ? &stage_profile->embed_ms : &dummy_ms[0];
            double* st_attn_res = stage_profile ? &stage_profile->attn_res_ms : &dummy_ms[1];
            double* st_ctrl = stage_profile ? &stage_profile->loop_ctrl_ms : &dummy_ms[2];
            double* st_attn = stage_profile ? &stage_profile->attn_ms : &dummy_ms[3];
            double* st_sconv = stage_profile ? &stage_profile->sconv_ms : &dummy_ms[4];
            double* st_moe = stage_profile ? &stage_profile->moe_ms : &dummy_ms[5];
            double* st_lm = stage_profile ? &stage_profile->lm_head_ms : &dummy_ms[6];
            double* st_proj = stage_profile ? &stage_profile->attn_proj_ms : &dummy_ms[7];
            double* st_core = stage_profile ? &stage_profile->attn_core_ms : &dummy_ms[8];
            double* st_o = stage_profile ? &stage_profile->attn_o_ms : &dummy_ms[9];
            double* st_route = stage_profile ? &stage_profile->moe_route_ms : &dummy_ms[10];
            static const std::string skip_list = std::getenv("INK_SKIP") ? std::getenv("INK_SKIP") : "";
            auto begin_stage = [&](double* dst) {
                if (!skip_list.empty()) {
                    const char* nm = (dst == st_embed) ? "embed" : (dst == st_attn_res) ? "attn_res" : (dst == st_ctrl) ? "ctrl"
                                   : (dst == st_attn) ? "attn" : (dst == st_sconv) ? "sconv" : (dst == st_moe) ? "moe"
                                   : (dst == st_lm) ? "lm" : (dst == st_proj) ? "proj" : (dst == st_core) ? "core"
                                   : (dst == st_o) ? "o" : (dst == st_route) ? "route" : "?";
                    skip_dispatch = (("," + skip_list + ",").find("," + std::string(nm) + ",") != std::string::npos);
                }
                if (!sbuf) {
                    if (!enc) {
                        enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        use_indirect_resources(enc);
                    }
                    return;
                }
                if (enc) [enc endEncoding];
                MTLComputePassDescriptor* desc = [MTLComputePassDescriptor computePassDescriptor];
                desc.dispatchType = MTLDispatchTypeConcurrent;
                desc.sampleBufferAttachments[0].sampleBuffer = sbuf;
                desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = sample_cursor;
                desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = sample_cursor + 1;
                spans.push_back({sample_cursor, sample_cursor + 1, dst});
                sample_cursor += 2;
                enc = [cmd computeCommandEncoderWithDescriptor:desc];
                use_indirect_resources(enc);
            };
            auto barrier = [&]() {
                if (enc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            };

            // 1. Embedding + embed_norm
            begin_stage(st_embed);
            {
                InkGemvParams ep{embed_tokens.w_off, embed_tokens.s_off, embed_tokens.b_off, D, M, 0, 1.0f};
                [enc setComputePipelineState:metal.pipeline("embedding_mlx8_f32")];
                [enc setBuffer:metal.region_buffer(embed_tokens.w_reg) offset:0 atIndex:0];
                [enc setBuffer:metal.region_buffer(embed_tokens.s_reg) offset:0 atIndex:1];
                [enc setBuffer:metal.region_buffer(embed_tokens.b_reg) offset:0 atIndex:2];
                [enc setBuffer:token_ids_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                barrier();

                InkRmsNormParams enp{embed_norm.off, M, D, eps, 1, 0, 0};
                [enc setComputePipelineState:metal.pipeline("rmsnorm_f32")];
                [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:metal.region_buffer(embed_norm.reg) offset:0 atIndex:1];
                [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&enp length:sizeof(enp) atIndex:3];
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(256)];
                barrier();
            }

            uint32_t blocks_count = 0;
            uint32_t prelude_blocks_count = 0;
            const uint32_t n_visits = static_cast<uint32_t>(visit_to_phys.size()); // 48
            const uint32_t core_start = static_cast<uint32_t>(cfg.loop_config.core_start);
            const uint32_t core_end = static_cast<uint32_t>(cfg.loop_config.core_end);

            // Decode path (M <= 8): 1024-thread AttnRes (per-row TG, so still identical for every M), and with
            // dec_lat the decode.metal copies (safe math; spec §6.4) of AttnRes / RMSNorm.
            const bool dec_ar = (M <= kDecMaxM);
            const bool dec_lk = dec_ar && dec_lat;
            const NSUInteger ar_threads = dec_ar ? 1024 : 256;
            id<MTLComputePipelineState> p_norm = metal.pipeline(dec_lk ? "dec_rmsnorm_f32" : "rmsnorm_f32");
            id<MTLComputePipelineState> p_attn_res = metal.pipeline(dec_lk ? "dec_attn_res_1k_f32"
                                                                    : dec_ar ? "attn_res_1k_f32" : "attn_res_f32");
            id<MTLComputePipelineState> p_attn_res_batch = metal.pipeline("attn_res_batch_f32");
            id<MTLComputePipelineState> p_attn_res_norm = metal.pipeline(dec_lk ? "dec_attn_res_norm_1k_f32"
                                                                         : dec_ar ? "attn_res_norm_1k_f32" : "attn_res_norm_f32");
            // Burst AttnRes kernels (D = 2304, exactly n_states <= 5 states): kind 0 = plain (1 or 3 queries),
            // 1 = norm (1 query), 2 = per-query q/k/v norm (3 queries). Chosen by shape only, never by M.
            id<MTLComputePipelineState> p_ar_burst[3][2][6] = {};
            const bool use_burst = dec_lk && ar_burst && D == 2304u;
            if (use_burst) {
                for (uint32_t ns = 1; ns <= 5; ++ns) {
                    const std::string s = std::to_string(ns);
                    p_ar_burst[0][0][ns] = metal.pipeline("dec_attn_res_1k_q1_s" + s + "_f32");
                    p_ar_burst[0][1][ns] = metal.pipeline("dec_attn_res_1k_q3_s" + s + "_f32");
                    p_ar_burst[1][0][ns] = metal.pipeline("dec_attn_res_norm_1k_s" + s + "_f32");
                    p_ar_burst[2][1][ns] = metal.pipeline("dec_attn_res_qkvnorm_1k_s" + s + "_f32");
                }
            }
            id<MTLComputePipelineState> p_qkvnorm = dec_lk ? metal.pipeline("dec_attn_res_qkvnorm_1k_f32") : nil;

            // Deferred MoE tail (xin, spec §6.5): the expert down of visit v runs the plain kernel and leaves
            // `pend` (expert_out, ring, residual -> x). The next AttnRes that has x_buf as its last state (visit
            // v+1's input AttnRes, or the final AttnRes after visit 47) runs the _xin_ variant of the same burst
            // kernel, which materializes x / the ring push bit-identically to down_fr's tail. Visits 17 / 29 keep
            // down_fr (the batch AttnRes of 18 / 30 reads x_buf), as does any visit whose next consumer is not a
            // burst AttnRes (and visit 47 when the final AttnRes is not encoded).
            id<MTLComputePipelineState> p_ar_xin[3][2][6] = {};
            const bool use_xin = use_burst && M <= xin_max_m && top_k == 8u && (M + 3u <= InklingKvCache::kSconvRingCap);
            if (use_xin) {
                for (uint32_t ns = 1; ns <= 5; ++ns) {
                    const std::string s = std::to_string(ns);
                    p_ar_xin[0][0][ns] = metal.pipeline("dec_attn_res_xin_1k_q1_s" + s + "_f32");
                    p_ar_xin[0][1][ns] = metal.pipeline("dec_attn_res_xin_1k_q3_s" + s + "_f32");
                    p_ar_xin[1][0][ns] = metal.pipeline("dec_attn_res_norm_xin_1k_s" + s + "_f32");
                    p_ar_xin[2][1][ns] = metal.pipeline("dec_attn_res_qkvnorm_xin_1k_s" + s + "_f32");
                }
            }
            struct PendingXin {
                bool valid = false;
                InkXinParams p{};
                id<MTLBuffer> ring = nil;
            } pend;
            // Sets the AttnRes pipeline of a launch; returns its threads per TG (burst 576, else ar_threads).
            // With a pending MoE tail it sets the _xin_ variant (the producer only defers when one exists).
            auto set_ar = [&](int kind, const InkAttnResParams& a) -> NSUInteger {
                id<MTLComputePipelineState> gen = kind == 0 ? p_attn_res : kind == 1 ? p_attn_res_norm : p_qkvnorm;
                id<MTLComputePipelineState> b = nil;
                if (use_burst && a.n_states >= 1u && a.n_states <= 5u) {
                    const int qi = (kind == 1) ? (a.n_queries == 1u ? 0 : -1)
                                 : (a.n_queries == 1u && kind == 0) ? 0 : a.n_queries == 3u ? 1 : -1;
                    if (qi >= 0) b = pend.valid ? p_ar_xin[kind][qi][a.n_states] : p_ar_burst[kind][qi][a.n_states];
                }
                if (pend.valid && (!b || a.state_addrs[a.n_states - 1u] != x_buf.gpu_address())) {
                    std::fprintf(stderr, "[inkling] fatal: deferred MoE tail without an xin AttnRes consumer\n");
                    std::abort();
                }
                [enc setComputePipelineState:(b ? b : gen)];
                return b ? 576 : ar_threads;
            };
            // Binds the pending tail's params (buffer 5) to the xin AttnRes set by set_ar and consumes it.
            // aux: optional second copy of x (prelude_buf at core_start, tap_bufs at the DSpark tap visits).
            auto bind_xin = [&](id<MTLBuffer> aux, NSUInteger index = 5) {
                if (!pend.valid) return;
                pend.p.aux_out = aux ? aux.gpuAddress : 0;
                [enc useResource:moe_exp_out_buf.mtl_buffer() usage:MTLResourceUsageRead];
                [enc useResource:pend.ring usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                if (aux) [enc useResource:aux usage:MTLResourceUsageWrite];
                [enc setBytes:&pend.p length:sizeof(pend.p) atIndex:index];
                pend.valid = false;
            };
            // Fused decode levels (spec §6.6). Each needs the burst AttnRes shape (D = 2304, <= 5 states) and the
            // default decode kernels it replaces (V4 route plan with 8 router SGs, wide ctrl_down).
            const bool route_dflt = M <= kDecMaxM && moe_v != 0u && moe_bk == 0u && moe_nu != 0u && route_v4;
            const bool use_rms_route = route_dflt && dec_lk && route_sg == 8u && M <= rms_route_max_m;
            const bool use_ar_route = route_dflt && use_burst && M <= ar_route_max_m && (n_exp % ar_route_g[M]) == 0u;
            const bool use_ar_ctrl = use_burst && M <= ar_ctrl_max_m && ctrl_rows != 0 && rank == 64u;
            // dec_ar_ctrl_down: AttnRes a (query j of the launch's TG row j) + wide ctrl_down. Encodes the pending
            // MoE tail as its xin phase 0 when one is pending (the consumer check of set_ar applies).
            auto ar_ctrl_fn = [&](const InkAttnResParams& a, id<MTLBuffer> q_reg, id<MTLBuffer> xin_aux_buf) {
                return CtrlDownFn([&, a, q_reg, xin_aux_buf](const InkCtrl3Params& c3, uint32_t count) {
                    if (pend.valid && a.state_addrs[a.n_states - 1u] != x_buf.gpu_address()) {
                        std::fprintf(stderr, "[inkling] fatal: deferred MoE tail without an xin AttnRes consumer\n");
                        std::abort();
                    }
                    const uint32_t rows = ar_ctrl_rows[c3.M];
                    const std::string nm = std::string("dec_ar_ctrl_down_") + (pend.valid ? "xin_" : "") + "w" +
                                           std::to_string(rows) + "_s" + std::to_string(a.n_states) + "_f32";
                    [enc setComputePipelineState:metal.pipeline(nm)];
                    [enc setBuffer:ctrl_hidden_buf.mtl_buffer() offset:0 atIndex:0];
                    [enc setBytes:&c3 length:sizeof(c3) atIndex:1];
                    [enc setBuffer:q_reg offset:0 atIndex:2];
                    [enc setBytes:&a length:sizeof(a) atIndex:3];
                    bind_xin(xin_aux_buf, 4);
                    if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(c3.rank / rows, count, c3.M) threadsPerThreadgroup:make_grid(576)];
                });
            };
            id<MTLComputePipelineState> p_sconv_st = metal.pipeline("sconv_static_f32");
            id<MTLComputePipelineState> p_sconv_st_fused = metal.pipeline("sconv_static_fused_f32");
            id<MTLComputePipelineState> p_sconv_dyn = metal.pipeline("sconv_dynamic_f32");
            id<MTLComputePipelineState> p_sconv_dyn_fused = metal.pipeline("sconv_dynamic_fused_f32");
            id<MTLComputePipelineState> p_sconv_push = metal.pipeline("sconv_push_ring_f32");
            id<MTLComputePipelineState> p_add2 = metal.pipeline("add2_f32");
            const bool can_fuse_sconv = (M <= InklingKvCache::kSconvRingCap - 4u);

            // Commit the forward in several command buffers so the GPU starts on the first visits
            // while the CPU is still encoding the rest (same queue => in-order execution).
            std::vector<id<MTLCommandBuffer>> committed;
            committed.reserve(8);
            // INK_CB_GAP=1: report per-command-buffer GPU time, the GPU idle gap between consecutive
            // command buffers and the CPU encode time after each commit (host timing only).
            static const bool cb_gap = std::getenv("INK_CB_GAP") != nullptr;
            // Host times in seconds on the same clock as GPUStartTime / GPUEndTime (mach_absolute_time).
            auto host_s = []() {
                static mach_timebase_info_data_t tb = [] { mach_timebase_info_data_t t; mach_timebase_info(&t); return t; }();
                return static_cast<double>(mach_absolute_time()) * tb.numer / tb.denom * 1e-9;
            };
            const double t_fwd0 = cb_gap ? host_s() : 0.0;
            std::vector<double> commit_t;
            auto flush_cmd = [&]() {
                if (sbuf) return; // profiling keeps one command buffer (single sample buffer)
                if (enc) {
                    [enc endEncoding];
                    enc = nil;
                }
                [cmd commit];
                if (cb_gap) commit_t.push_back(host_s());
                committed.push_back(cmd);
                cmd = [metal.queue() commandBuffer];
            };

            for (uint32_t visit = 0; visit < n_visits; ++visit) {
                if (visit == 4u) {
                    flush_cmd();
                }
                const uint32_t L = static_cast<uint32_t>(visit_to_phys[visit]);
                const PhysLayerWeights& pw = phys[L];

                // x_src: the visit's input hidden state (x_buf, or prelude_buf on the loop-pass starts below).
                id<MTLBuffer> x_src = x_buf.mtl_buffer();
                uint64_t x_src_addr = x_buf.gpu_address();

                // xin_aux: second output of x for the deferred MoE tail (replaces the x copies below).
                id<MTLBuffer> xin_aux = nil;

                // Loop boundary handling (spec §4.2)
                if (visit == core_start) {
                    if (pend.valid) {
                        xin_aux = prelude_buf.mtl_buffer();   // x is materialized by this visit's input AttnRes
                    } else {
                        encode_copy(enc, metal, x_buf.mtl_buffer(), 0, prelude_buf.mtl_buffer(), 0, M * D);
                    }
                    prelude_blocks_count = blocks_count;
                } else if (visit == core_end || visit == core_end + (core_end - core_start)) {
                    // Start of pass 1 (visit 18) or pass 2 (visit 30): batched 12-query launch
                    begin_stage(st_attn_res);
                    uint32_t core_len = core_end - core_start;
                    InkAttnResBatchParams abp{};
                    abp.base.q_offset = message_queries.off;
                    abp.base.M = M;
                    abp.base.D = D;
                    uint32_t n_st = 0;
                    for (uint32_t bi = prelude_blocks_count + 1; bi < blocks_count && n_st < 7; ++bi) {
                        abp.base.state_addrs[n_st++] = block_bufs[bi].gpu_address();
                    }
                    abp.base.state_addrs[n_st++] = x_buf.gpu_address();
                    abp.base.n_states = n_st;
                    abp.base.n_queries = 4;
                    abp.base.eps = eps;
                    abp.base.q_stride_elems = D;
                    for (uint32_t c = 0; c < core_len; ++c) {
                        abp.out_addrs[c] = pass_msg_bufs[c].gpu_address();
                    }
                    abp.q_c_stride_bytes = 4ULL * D * sizeof(float);
                    abp.core_len = core_len;

                    [enc setComputePipelineState:p_attn_res_batch];
                    [enc setBuffer:metal.region_buffer(message_queries.reg) offset:0 atIndex:0];
                    [enc setBytes:&abp length:sizeof(abp) atIndex:1];
                    if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M, core_len) threadsPerThreadgroup:make_grid(256)];
                    if (M <= kDecMaxM && !prelude_copy) {
                        // Decode path: no prelude -> x copy. This visit reads its input straight from
                        // prelude_buf (input AttnRes state, default parts, o_sconv residual input) and down_fr
                        // rewrites x_buf at its end, so the batch AttnRes (reads x_buf + later blocks, writes
                        // pass_msg_bufs) shares a level with the input AttnRes; the barrier after the input
                        // AttnRes orders pass_msg_bufs before ctrl_down. Same bytes read => same bits.
                        x_src = prelude_buf.mtl_buffer();
                        x_src_addr = prelude_buf.gpu_address();
                        // with dec_ar_ctrl_down (spec §6.6) the input AttnRes runs inside the ctrl_down launch,
                        // which reads pass_msg_bufs: the batch AttnRes gets its own level.
                        if (use_ar_ctrl) barrier();
                        if (poison_x_buf) {   // INK_POISON_X: prove nothing reads the stale x_buf until down_fr
                            barrier();
                            encode_copy(enc, metal, poison_x_buf.mtl_buffer(), 0, x_buf.mtl_buffer(), 0, M * D);
                            barrier();
                        }
                    } else {
                        barrier();
                        encode_copy(enc, metal, prelude_buf.mtl_buffer(), 0, x_buf.mtl_buffer(), 0, M * D);
                        barrier();
                    }
                    blocks_count = prelude_blocks_count;
                }

                // Target feature taps at logical visits {5, 23, 41} (with a deferred MoE tail the input
                // AttnRes writes the tap as its second x output)
                if (capture_taps && (visit == 5 || visit == 23 || visit == 41)) {
                    id<MTLBuffer> tap = tap_bufs[visit == 5 ? 0 : visit == 23 ? 1 : 2].mtl_buffer();
                    if (pend.valid) {
                        xin_aux = tap;
                    } else {
                        encode_copy(enc, metal, x_buf.mtl_buffer(), 0, tap, 0, M * D);
                    }
                }

                const bool has_msg = (visit >= core_end && visit < core_end + 2 * (core_end - core_start));
                const uint32_t c_idx = pw.is_core ? (L - core_start) : 0;

                // 1. Attention Input Mix + Message Controllers + Input Layernorm(s)
                begin_stage(st_attn_res);
                id<MTLBuffer> part_bufs[3] = {x_src, x_src, x_src};
                NSUInteger part_offs[3] = {0, 0, 0};

                if (!has_msg && !pw.is_global && pw.has_attn_input_query) {
                    InkAttnResParams arp{};
                    arp.q_offset = pw.attn_input_query.off;
                    arp.M = M;
                    arp.D = D;
                    uint32_t n_st = 0;
                    for (uint32_t bi = 0; bi < blocks_count && n_st < 7; ++bi) {
                        arp.state_addrs[n_st++] = block_bufs[bi].gpu_address();
                    }
                    arp.state_addrs[n_st++] = x_src_addr;
                    arp.n_states = n_st;
                    arp.n_queries = 1u;
                    arp.eps = eps;
                    arp.q_stride_elems = D;

                    const NSUInteger ar_tpt = set_ar(1, arp);
                    [enc setBuffer:metal.region_buffer(pw.attn_input_query.reg) offset:0 atIndex:0];
                    [enc setBuffer:metal.region_buffer(pw.input_layernorm.reg) offset:0 atIndex:1];
                    [enc setBuffer:norm_q_buf.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&arp length:sizeof(arp) atIndex:3];
                    [enc setBytes:&pw.input_layernorm.off length:sizeof(pw.input_layernorm.off) atIndex:4];
                    bind_xin(xin_aux);
                    if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(ar_tpt)];
                } else if (!has_msg && pw.is_global && pw.has_attn_input_query && dec_lk) {
                    // Global visit without messages: 3-query AttnRes + per-query q/k/v input RMSNorm in one
                    // launch (was attn_res -> barrier -> 3 x rmsnorm).
                    InkAttnResParams arp{};
                    arp.q_offset = pw.attn_input_query.off;
                    arp.M = M;
                    arp.D = D;
                    uint32_t n_st = 0;
                    for (uint32_t bi = 0; bi < blocks_count && n_st < 7; ++bi) {
                        arp.state_addrs[n_st++] = block_bufs[bi].gpu_address();
                    }
                    arp.state_addrs[n_st++] = x_src_addr;
                    arp.n_states = n_st;
                    arp.n_queries = 3u;
                    arp.eps = eps;
                    arp.q_stride_elems = D;
                    const DenseRef* lns[3] = {&pw.q_input_layernorm, &pw.k_input_layernorm, &pw.v_input_layernorm};
                    const MetalBuffer* dsts[3] = {&norm_q_buf, &norm_k_buf, &norm_v_buf};
                    InkAttnResNormW nw{};
                    for (int j = 0; j < 3; ++j) {
                        nw.w[j] = metal.region_buffer(lns[j]->reg).gpuAddress + lns[j]->off;
                        nw.dst[j] = dsts[j]->gpu_address();
                    }
                    const NSUInteger ar_tpt = set_ar(2, arp);
                    [enc setBuffer:metal.region_buffer(pw.attn_input_query.reg) offset:0 atIndex:0];
                    [enc setBytes:&arp length:sizeof(arp) atIndex:1];
                    [enc setBytes:&nw length:sizeof(nw) atIndex:2];
                    bind_xin(xin_aux);
                    if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(ar_tpt)];
                } else {
                    // message visits: the input AttnRes may run fused into the wide ctrl_down (spec §6.6)
                    InkAttnResParams in_arp{};
                    bool in_ar_fused = false;
                    if (pw.has_attn_input_query) {
                        uint32_t n_q_mix = pw.is_global ? 3u : 1u;
                        InkAttnResParams& arp = in_arp;
                        arp.q_offset = pw.attn_input_query.off;
                        arp.M = M;
                        arp.D = D;
                        uint32_t n_st = 0;
                        for (uint32_t bi = 0; bi < blocks_count && n_st < 7; ++bi) {
                            arp.state_addrs[n_st++] = block_bufs[bi].gpu_address();
                        }
                        arp.state_addrs[n_st++] = x_src_addr;
                        arp.n_states = n_st;
                        arp.n_queries = n_q_mix;
                        arp.eps = eps;
                        arp.q_stride_elems = D;

                        in_ar_fused = has_msg && use_ar_ctrl && n_st <= 5u;
                        if (!in_ar_fused) {
                        const NSUInteger ar_tpt = set_ar(0, arp);
                        [enc setBuffer:metal.region_buffer(pw.attn_input_query.reg) offset:0 atIndex:0];
                        [enc setBuffer:attn_in_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBytes:&arp length:sizeof(arp) atIndex:2];
                        bind_xin(xin_aux);
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(ar_tpt)];
                        }

                        part_bufs[0] = attn_in_buf.mtl_buffer();
                        part_bufs[1] = attn_in_buf.mtl_buffer();
                        part_bufs[2] = attn_in_buf.mtl_buffer();
                        if (pw.is_global) {
                            part_offs[1] = static_cast<NSUInteger>(M) * D * sizeof(float);
                            part_offs[2] = static_cast<NSUInteger>(2u * M) * D * sizeof(float);
                        }
                        if (!in_ar_fused) barrier();
                    }

                    bool normed_by_ctrl = false;
                    if (has_msg) {
                        begin_stage(st_ctrl);
                        const DenseRef* lns_g[3] = {&pw.q_input_layernorm, &pw.k_input_layernorm, &pw.v_input_layernorm};
                        const DenseRef* lns_s[1] = {&pw.input_layernorm};
                        id<MTLBuffer> dsts[3] = {norm_q_buf.mtl_buffer(), norm_k_buf.mtl_buffer(), norm_v_buf.mtl_buffer()};
                        const bool fuse_norm = false;  // fused apply+norm measured neutral; kept off
                        const CtrlDownFn in_down = in_ar_fused
                            ? ar_ctrl_fn(in_arp, metal.region_buffer(pw.attn_input_query.reg), xin_aux) : CtrlDownFn();
                        encode_attn_controllers(enc, metal, pw, part_bufs, part_offs,
                                                pass_msg_bufs[c_idx].mtl_buffer(),
                                                pw.is_global ? 3u : 1u, M, D, rank, eps,
                                                fuse_norm ? (pw.is_global ? lns_g : lns_s) : nullptr,
                                                fuse_norm ? dsts : nullptr, in_ar_fused ? &in_down : nullptr);
                        normed_by_ctrl = fuse_norm;
                        for (int j = 0; j < 3; ++j) {
                            part_bufs[j] = parts_ctrl_buf[j].mtl_buffer();
                            part_offs[j] = 0;
                        }
                        if (!normed_by_ctrl) barrier();
                    }

                    if (normed_by_ctrl) {
                        // input layernorm(s) already applied by dec_ctrl_apply_norm
                    } else if (!pw.is_global) {
                        InkRmsNormParams np{pw.input_layernorm.off, M, D, eps, 1, 0, 0};
                        [enc setComputePipelineState:p_norm];
                        [enc setBuffer:part_bufs[0] offset:part_offs[0] atIndex:0];
                        [enc setBuffer:metal.region_buffer(pw.input_layernorm.reg) offset:0 atIndex:1];
                        [enc setBuffer:norm_q_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&np length:sizeof(np) atIndex:3];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(256)];
                    } else {
                        const DenseRef* lns[3] = {&pw.q_input_layernorm, &pw.k_input_layernorm, &pw.v_input_layernorm};
                        id<MTLBuffer> dsts[3] = {norm_q_buf.mtl_buffer(), norm_k_buf.mtl_buffer(), norm_v_buf.mtl_buffer()};
                        for (int j = 0; j < 3; ++j) {
                            InkRmsNormParams np{lns[j]->off, M, D, eps, 1, 0, 0};
                            [enc setComputePipelineState:p_norm];
                            [enc setBuffer:part_bufs[j] offset:part_offs[j] atIndex:0];
                            [enc setBuffer:metal.region_buffer(lns[j]->reg) offset:0 atIndex:1];
                            [enc setBuffer:dsts[j] offset:0 atIndex:2];
                            [enc setBytes:&np length:sizeof(np) atIndex:3];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(256)];
                        }
                    }
                }
                barrier();

                id<MTLBuffer> k_in_norm = pw.is_global ? norm_k_buf.mtl_buffer() : norm_q_buf.mtl_buffer();
                id<MTLBuffer> v_in_norm = pw.is_global ? norm_v_buf.mtl_buffer() : norm_q_buf.mtl_buffer();

                // 2. Attention Projections (all concurrent) + K/V SConv
                const bool dec = (M <= kDecMaxM);
                begin_stage(dec ? st_proj : st_attn);
                if (dec) {
                    DecProjItem items[8] = {
                        {&pw.q_proj, norm_q_buf.mtl_buffer(), 0, q_buf.mtl_buffer(), q_dim},
                        {&pw.r_proj, norm_q_buf.mtl_buffer(), 0, r_buf.mtl_buffer(), r_dim},
                        {&pw.gate_proj, norm_q_buf.mtl_buffer(), 0, attn_gate_buf.mtl_buffer(), q_dim},
                        {&pw.sink_proj, norm_q_buf.mtl_buffer(), 0, sink_buf.mtl_buffer(), n_q},
                        {&pw.k_proj, k_in_norm, 0, k_raw_buf.mtl_buffer(), kv_dim},
                        {&pw.v_proj, v_in_norm, 0, v_raw_buf.mtl_buffer(), kv_dim},
                        {&pw.k_sconv_wproj, k_in_norm, 0, dyn_k_buf.mtl_buffer(), n_kv * 4},
                        {&pw.v_sconv_wproj, v_in_norm, 0, dyn_v_buf.mtl_buffer(), n_kv * 4},
                    };
                    encode_dec_proj(enc, metal, items, pw.is_global ? 8u : 6u, M, D, dec_proj_r[M], dec_proj_f[M]);
                } else if (M == 1u) {
                    const Mlx8Ref* projs[6] = {&pw.q_proj, &pw.r_proj, &pw.gate_proj, &pw.sink_proj, &pw.k_proj, &pw.v_proj};
                    id<MTLBuffer> xs[6] = {norm_q_buf.mtl_buffer(), norm_q_buf.mtl_buffer(), norm_q_buf.mtl_buffer(),
                                           norm_q_buf.mtl_buffer(), k_in_norm, v_in_norm};
                    id<MTLBuffer> ys[6] = {q_buf.mtl_buffer(), r_buf.mtl_buffer(), attn_gate_buf.mtl_buffer(),
                                           sink_buf.mtl_buffer(), k_raw_buf.mtl_buffer(), v_raw_buf.mtl_buffer()};
                    uint32_t ns[6] = {q_dim, r_dim, q_dim, n_q, kv_dim, kv_dim};
                    InkAttnProjBatchParams apb{};
                    apb.M = M;
                    apb.K = D;
                    apb.count = 6u;
                    uint32_t tg_cur = 0u;
                    for (uint32_t i = 0u; i < 6u; ++i) {
                        uint32_t tgs = (ns[i] + 7u) / 8u;
                        apb.items[i].w_addr = static_cast<uint64_t>([metal.region_buffer(projs[i]->w_reg) gpuAddress]) + projs[i]->w_off;
                        apb.items[i].s_addr = static_cast<uint64_t>([metal.region_buffer(projs[i]->s_reg) gpuAddress]) + projs[i]->s_off;
                        apb.items[i].b_addr = static_cast<uint64_t>([metal.region_buffer(projs[i]->b_reg) gpuAddress]) + projs[i]->b_off;
                        apb.items[i].x_addr = static_cast<uint64_t>([xs[i] gpuAddress]);
                        apb.items[i].y_addr = static_cast<uint64_t>([ys[i] gpuAddress]);
                        apb.items[i].N = ns[i];
                        apb.items[i].tg_start = tg_cur;
                        tg_cur += tgs;
                        apb.items[i].tg_end = tg_cur;
                    }
                    [enc setComputePipelineState:metal.pipeline("gemv_mlx8_attn6_f32")];
                    [enc setBytes:&apb length:sizeof(apb) atIndex:0];
                    if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(tg_cur) threadsPerThreadgroup:make_grid(128u)];
                } else {
                    encode_mlx8_linear(enc, metal, pw.q_proj, norm_q_buf.mtl_buffer(), 0, q_buf.mtl_buffer(), 0, M, q_dim, D);
                    encode_mlx8_linear(enc, metal, pw.r_proj, norm_q_buf.mtl_buffer(), 0, r_buf.mtl_buffer(), 0, M, r_dim, D);
                    encode_mlx8_linear(enc, metal, pw.gate_proj, norm_q_buf.mtl_buffer(), 0, attn_gate_buf.mtl_buffer(), 0, M, q_dim, D);
                    encode_mlx8_linear(enc, metal, pw.sink_proj, norm_q_buf.mtl_buffer(), 0, sink_buf.mtl_buffer(), 0, M, n_q, D);
                    encode_mlx8_linear(enc, metal, pw.k_proj, k_in_norm, 0, k_raw_buf.mtl_buffer(), 0, M, kv_dim, D);
                    encode_mlx8_linear(enc, metal, pw.v_proj, v_in_norm, 0, v_raw_buf.mtl_buffer(), 0, M, kv_dim, D);
                }
                if (pw.is_global && !dec) {
                    encode_mlx8_linear(enc, metal, pw.k_sconv_wproj, k_in_norm, 0, dyn_k_buf.mtl_buffer(), 0, M, n_kv * 4, D);
                    encode_mlx8_linear(enc, metal, pw.v_sconv_wproj, v_in_norm, 0, dyn_v_buf.mtl_buffer(), 0, M, n_kv * 4, D);
                }
                barrier();

                if (dec) {
                    // Fused: Q/R prep + K/V sconv/clip/store + split-KV attention + split merge (1 launch)
                    begin_stage(st_core);
                    InkDecAttnFusedParams fp{};
                    fp.ap.M = M;
                    fp.ap.seq_len_before = pos_offset;
                    fp.ap.num_q_heads = n_q;
                    fp.ap.num_kv_heads = n_kv;
                    fp.ap.head_dim = hd;
                    fp.ap.d_rel = static_cast<uint32_t>(cfg.d_rel);
                    fp.ap.rel_extent = static_cast<uint32_t>(cfg.rel_extent);
                    fp.ap.window_size = pw.is_global ? 0u : static_cast<uint32_t>(cfg.sliding_window_size);
                    fp.ap.kv_page_tokens = pw.is_global ? kv.global_page_tokens() : kv.swa_ring_cap();
                    fp.ap.kv_is_fp8 = (kv.kv_dtype() == KvDType::FP8_E4M3) ? 1u : 0u;
                    fp.ap.scale = 1.0f / std::sqrt(static_cast<float>(hd));
                    fp.ap.log_n_floor = static_cast<float>(cfg.log_scaling_n_floor);
                    fp.ap.log_alpha = cfg.log_scaling_alpha;
                    fp.ap.q_l2_clip = cfg.qk_l2_clip_threshold;
                    fp.ap.rel_l2_clip = cfg.rel_l2_clip_threshold;
                    fp.q_scale_off = pw.q_scale.off;
                    fp.rel_scale_off = pw.rel_scale.off;
                    fp.rel_off = pw.rel_proj.off;
                    fp.k_sw_off = pw.k_sconv_static.off;
                    fp.v_sw_off = pw.v_sconv_static.off;
                    fp.ring_pos = pos_offset;
                    fp.ring_cap = InklingKvCache::kSconvRingCap;
                    fp.is_global = pw.is_global ? 1u : 0u;
                    fp.eps = eps;
                    uint32_t n_splits = 1u;
                    for (uint32_t m = 0; m < M; ++m) {
                        uint32_t pq = pos_offset + m;
                        uint32_t ks = (fp.ap.window_size > 0u && pq + 1u > fp.ap.window_size) ? (pq + 1u - fp.ap.window_size) : 0u;
                        uint32_t vl = pq + 1u - ks;
                        uint32_t gran = (vl <= fp.sr.short_len) ? fp.sr.gran_short : fp.sr.gran_long;
                        n_splits = std::max(n_splits, std::clamp<uint32_t>((vl + gran - 1u) / gran, 1u, fp.sr.max_splits));
                    }
                    fp.num_splits = n_splits;
                    [enc setComputePipelineState:metal.pipeline(attn_merge_serial ? "dec_attn_fused_serial_f32" : "dec_attn_fused_f32")];
                    [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:metal.region_buffer(pw.rel_proj.reg) offset:0 atIndex:2];
                    [enc setBuffer:metal.region_buffer(pw.q_scale.reg) offset:0 atIndex:3];
                    [enc setBuffer:metal.region_buffer(pw.rel_scale.reg) offset:0 atIndex:4];
                    [enc setBuffer:k_raw_buf.mtl_buffer() offset:0 atIndex:5];
                    [enc setBuffer:v_raw_buf.mtl_buffer() offset:0 atIndex:6];
                    [enc setBuffer:dyn_k_buf.mtl_buffer() offset:0 atIndex:7];
                    [enc setBuffer:dyn_v_buf.mtl_buffer() offset:0 atIndex:8];
                    [enc setBuffer:metal.region_buffer(pw.k_sconv_static.reg) offset:0 atIndex:9];
                    [enc setBuffer:metal.region_buffer(pw.v_sconv_static.reg) offset:0 atIndex:10];
                    [enc setBuffer:kv.sconv_ring_buffer(visit, 2) offset:0 atIndex:11];
                    [enc setBuffer:kv.sconv_ring_buffer(visit, 3) offset:0 atIndex:12];
                    [enc setBuffer:(pw.is_global ? nil : kv.swa_k_buffer(visit)) offset:0 atIndex:13];
                    [enc setBuffer:(pw.is_global ? nil : kv.swa_v_buffer(visit)) offset:0 atIndex:14];
                    [enc setBuffer:(pw.is_global ? kv.global_page_table(visit) : nil) offset:0 atIndex:15];
                    [enc setBuffer:split_m_buf.mtl_buffer() offset:0 atIndex:16];
                    [enc setBuffer:split_l_buf.mtl_buffer() offset:0 atIndex:17];
                    [enc setBuffer:split_o_buf.mtl_buffer() offset:0 atIndex:18];
                    [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:19];
                    [enc setBuffer:attn_gate_buf.mtl_buffer() offset:0 atIndex:20];
                    [enc setBuffer:attn_out_buf.mtl_buffer() offset:0 atIndex:21];
                    [enc setBuffer:attn_ctr_buf.mtl_buffer() offset:0 atIndex:22];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:23];
                    if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(n_splits, n_kv, M) threadsPerThreadgroup:make_grid(128)];
                    barrier();
                } else {
                    InkKvPrepParams kp{};
                    kp.q_scale_off = pw.q_scale.off;
                    kp.rel_scale_off = pw.rel_scale.off;
                    kp.M = M;
                    kp.pos_offset = pos_offset;
                    kp.num_q_heads = n_q;
                    kp.num_kv_heads = n_kv;
                    kp.head_dim = hd;
                    kp.d_rel = static_cast<uint32_t>(cfg.d_rel);
                    kp.is_global = pw.is_global ? 1u : 0u;
                    kp.kv_ring_cap = pw.is_global ? kv.global_page_tokens() : kv.swa_ring_cap();
                    kp.kv_is_fp8 = (kv.kv_dtype() == KvDType::FP8_E4M3) ? 1u : 0u;
                    kp.q_l2_clip = cfg.qk_l2_clip_threshold;
                    kp.rel_l2_clip = cfg.rel_l2_clip_threshold;
                    kp.log_n_floor = static_cast<float>(cfg.log_scaling_n_floor);
                    kp.log_alpha = cfg.log_scaling_alpha;
                    kp.eps = eps;

                    const bool fuse_sliding_kv = (!pw.is_global && can_fuse_sconv && hd <= 128u);
                    if (fuse_sliding_kv) {
                        InkSconvParams skp{pw.k_sconv_static.off, M, kv_dim, 4, pos_offset, InklingKvCache::kSconvRingCap, 1};
                        [enc setComputePipelineState:metal.pipeline("attn_sconv_prep_store_kv_f32")];
                        [enc setBuffer:k_raw_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:v_raw_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:metal.region_buffer(pw.k_sconv_static.reg) offset:0 atIndex:2];
                        [enc setBuffer:metal.region_buffer(pw.v_sconv_static.reg) offset:0 atIndex:3];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 2) offset:0 atIndex:4];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 3) offset:0 atIndex:5];
                        [enc setBuffer:kv.swa_k_buffer(visit) offset:0 atIndex:6];
                        [enc setBuffer:kv.swa_v_buffer(visit) offset:0 atIndex:7];
                        [enc setBytes:&kp length:sizeof(kp) atIndex:8];
                        [enc setBytes:&skp length:sizeof(skp) atIndex:9];
                        [enc setBytes:&pw.v_sconv_static.off length:sizeof(pw.v_sconv_static.off) atIndex:10];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((M * n_kv + 3) / 4) threadsPerThreadgroup:make_grid(128)];
                    } else {
                        begin_stage(st_sconv);
                        if (can_fuse_sconv) {
                            if (!pw.is_global) {
                                InkSconvParams skp{pw.k_sconv_static.off, M, kv_dim, 4, pos_offset, InklingKvCache::kSconvRingCap, 1};
                                [enc setComputePipelineState:p_sconv_st_fused];
                                [enc setBuffer:k_raw_buf.mtl_buffer() offset:0 atIndex:0];
                                [enc setBuffer:metal.region_buffer(pw.k_sconv_static.reg) offset:0 atIndex:1];
                                [enc setBuffer:kv.sconv_ring_buffer(visit, 2) offset:0 atIndex:2];
                                [enc setBuffer:k_buf.mtl_buffer() offset:0 atIndex:3];
                                [enc setBuffer:k_raw_buf.mtl_buffer() offset:0 atIndex:4];
                                [enc setBytes:&skp length:sizeof(skp) atIndex:5];
                                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];

                                InkSconvParams svp{pw.v_sconv_static.off, M, kv_dim, 4, pos_offset, InklingKvCache::kSconvRingCap, 1};
                                [enc setBuffer:v_raw_buf.mtl_buffer() offset:0 atIndex:0];
                                [enc setBuffer:metal.region_buffer(pw.v_sconv_static.reg) offset:0 atIndex:1];
                                [enc setBuffer:kv.sconv_ring_buffer(visit, 3) offset:0 atIndex:2];
                                [enc setBuffer:v_buf.mtl_buffer() offset:0 atIndex:3];
                                [enc setBuffer:v_raw_buf.mtl_buffer() offset:0 atIndex:4];
                                [enc setBytes:&svp length:sizeof(svp) atIndex:5];
                                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                            } else {
                                InkDynSconvParams dkp{pw.k_sconv_static.off, M, kv_dim, n_kv, hd, pos_offset, InklingKvCache::kSconvRingCap, 1, 0};
                                [enc setComputePipelineState:p_sconv_dyn_fused];
                                [enc setBuffer:k_raw_buf.mtl_buffer() offset:0 atIndex:0];
                                [enc setBuffer:metal.region_buffer(pw.k_sconv_static.reg) offset:0 atIndex:1];
                                [enc setBuffer:dyn_k_buf.mtl_buffer() offset:0 atIndex:2];
                                [enc setBuffer:kv.sconv_ring_buffer(visit, 2) offset:0 atIndex:3];
                                [enc setBuffer:k_buf.mtl_buffer() offset:0 atIndex:4];
                                [enc setBytes:&dkp length:sizeof(dkp) atIndex:5];
                                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];

                                InkDynSconvParams dvp{pw.v_sconv_static.off, M, kv_dim, n_kv, hd, pos_offset, InklingKvCache::kSconvRingCap, 1, 0};
                                [enc setBuffer:v_raw_buf.mtl_buffer() offset:0 atIndex:0];
                                [enc setBuffer:metal.region_buffer(pw.v_sconv_static.reg) offset:0 atIndex:1];
                                [enc setBuffer:dyn_v_buf.mtl_buffer() offset:0 atIndex:2];
                                [enc setBuffer:kv.sconv_ring_buffer(visit, 3) offset:0 atIndex:3];
                                [enc setBuffer:v_buf.mtl_buffer() offset:0 atIndex:4];
                                [enc setBytes:&dvp length:sizeof(dvp) atIndex:5];
                                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                            }
                        } else {
                            if (!pw.is_global) {
                                InkSconvParams skp{pw.k_sconv_static.off, M, kv_dim, 4, pos_offset, InklingKvCache::kSconvRingCap, 1};
                                [enc setComputePipelineState:p_sconv_st];
                                [enc setBuffer:k_raw_buf.mtl_buffer() offset:0 atIndex:0];
                                [enc setBuffer:metal.region_buffer(pw.k_sconv_static.reg) offset:0 atIndex:1];
                                [enc setBuffer:kv.sconv_ring_buffer(visit, 2) offset:0 atIndex:2];
                                [enc setBuffer:k_buf.mtl_buffer() offset:0 atIndex:3];
                                [enc setBytes:&skp length:sizeof(skp) atIndex:4];
                                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];

                                InkSconvParams svp{pw.v_sconv_static.off, M, kv_dim, 4, pos_offset, InklingKvCache::kSconvRingCap, 1};
                                [enc setBuffer:v_raw_buf.mtl_buffer() offset:0 atIndex:0];
                                [enc setBuffer:metal.region_buffer(pw.v_sconv_static.reg) offset:0 atIndex:1];
                                [enc setBuffer:kv.sconv_ring_buffer(visit, 3) offset:0 atIndex:2];
                                [enc setBuffer:v_buf.mtl_buffer() offset:0 atIndex:3];
                                [enc setBytes:&svp length:sizeof(svp) atIndex:4];
                                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                            } else {
                                InkDynSconvParams dkp{pw.k_sconv_static.off, M, kv_dim, n_kv, hd, pos_offset, InklingKvCache::kSconvRingCap, 1, 0};
                                [enc setComputePipelineState:p_sconv_dyn];
                                [enc setBuffer:k_raw_buf.mtl_buffer() offset:0 atIndex:0];
                                [enc setBuffer:metal.region_buffer(pw.k_sconv_static.reg) offset:0 atIndex:1];
                                [enc setBuffer:dyn_k_buf.mtl_buffer() offset:0 atIndex:2];
                                [enc setBuffer:kv.sconv_ring_buffer(visit, 2) offset:0 atIndex:3];
                                [enc setBuffer:k_buf.mtl_buffer() offset:0 atIndex:4];
                                [enc setBytes:&dkp length:sizeof(dkp) atIndex:5];
                                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];

                                InkDynSconvParams dvp{pw.v_sconv_static.off, M, kv_dim, n_kv, hd, pos_offset, InklingKvCache::kSconvRingCap, 1, 0};
                                [enc setBuffer:v_raw_buf.mtl_buffer() offset:0 atIndex:0];
                                [enc setBuffer:metal.region_buffer(pw.v_sconv_static.reg) offset:0 atIndex:1];
                                [enc setBuffer:dyn_v_buf.mtl_buffer() offset:0 atIndex:2];
                                [enc setBuffer:kv.sconv_ring_buffer(visit, 3) offset:0 atIndex:3];
                                [enc setBuffer:v_buf.mtl_buffer() offset:0 atIndex:4];
                                [enc setBytes:&dvp length:sizeof(dvp) atIndex:5];
                                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                            }
                        }
                    }

                    // Run Q/R prep in parallel with K/V SConv (or fused K/V SConv+Store)!
                    [enc setComputePipelineState:metal.pipeline("attn_prep_q_r_f32")];
                    [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:metal.region_buffer(pw.q_scale.reg) offset:0 atIndex:2];
                    [enc setBuffer:metal.region_buffer(pw.rel_scale.reg) offset:0 atIndex:3];
                    [enc setBytes:&kp length:sizeof(kp) atIndex:4];
                    if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((M * n_q + 3) / 4) threadsPerThreadgroup:make_grid(128)];
                    barrier();

                    // Push k_raw, v_raw into sconv rings 2 & 3 only when M > 12 (un-fused prefill path)
                    if (!can_fuse_sconv) {
                        uint32_t tail = std::min(M, InklingKvCache::kSconvRingCap);
                        InkSconvParams pk{0, M, kv_dim, 4, pos_offset, InklingKvCache::kSconvRingCap, 1};
                        [enc setComputePipelineState:p_sconv_push];
                        [enc setBuffer:k_raw_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 2) offset:0 atIndex:1];
                        [enc setBytes:&pk length:sizeof(pk) atIndex:2];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, tail) threadsPerThreadgroup:make_grid(256, 1)];

                        [enc setBuffer:v_raw_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 3) offset:0 atIndex:1];
                        [enc setBytes:&pk length:sizeof(pk) atIndex:2];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((kv_dim + 255) / 256, tail) threadsPerThreadgroup:make_grid(256, 1)];
                    }

                    // 3. KV Store (if not already fused) + Attention + O_proj + attn_sconv
                    begin_stage(dec ? st_core : st_attn);
                    if (!fuse_sliding_kv) {
                        [enc setComputePipelineState:metal.pipeline("attn_prep_store_kv_f32")];
                        [enc setBuffer:k_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:v_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:(pw.is_global ? nil : kv.swa_k_buffer(visit)) offset:0 atIndex:2];
                        [enc setBuffer:(pw.is_global ? nil : kv.swa_v_buffer(visit)) offset:0 atIndex:3];
                        [enc setBuffer:(pw.is_global ? kv.global_page_table(visit) : nil) offset:0 atIndex:4];
                        [enc setBytes:&kp length:sizeof(kp) atIndex:5];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((M * n_kv + 3) / 4) threadsPerThreadgroup:make_grid(128)];
                        barrier();
                    }

                    {
                        InkAttnParams ap{};
                        ap.M = M;
                        ap.seq_len_before = pos_offset;
                        ap.num_q_heads = n_q;
                        ap.num_kv_heads = n_kv;
                        ap.head_dim = hd;
                        ap.d_rel = static_cast<uint32_t>(cfg.d_rel);
                        ap.rel_extent = static_cast<uint32_t>(cfg.rel_extent);
                        ap.window_size = pw.is_global ? 0u : static_cast<uint32_t>(cfg.sliding_window_size);
                        ap.kv_page_tokens = pw.is_global ? kv.global_page_tokens() : kv.swa_ring_cap();
                        ap.kv_is_fp8 = (kv.kv_dtype() == KvDType::FP8_E4M3) ? 1u : 0u;
                        ap.scale = 1.0f / std::sqrt(static_cast<float>(hd));

                        uint32_t valid_len = pw.is_global
                            ? (pos_offset + M)
                            : std::min<uint32_t>(pos_offset + M, static_cast<uint32_t>(cfg.sliding_window_size));
                        constexpr uint32_t kMaxSplitBudget = 512;
                        if (dec) {
                            // Position-only split rule: a row's split count depends only on its own
                            // valid length, so the row reduces identically for any M.
                            InkDecAttnSplit sr{};
                            uint32_t n_splits = 1u;
                            for (uint32_t m = 0; m < M; ++m) {
                                uint32_t pq = pos_offset + m;
                                uint32_t ks = (ap.window_size > 0u && pq + 1u > ap.window_size) ? (pq + 1u - ap.window_size) : 0u;
                                uint32_t vl = pq + 1u - ks;
                                uint32_t gran = (vl <= sr.short_len) ? sr.gran_short : sr.gran_long;
                                uint32_t ns = std::clamp<uint32_t>((vl + gran - 1u) / gran, 1u, sr.max_splits);
                                n_splits = std::max(n_splits, ns);
                            }

                            [enc setComputePipelineState:metal.pipeline("dec_attn_split_f32")];
                            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:metal.region_buffer(pw.rel_proj.reg) offset:0 atIndex:2];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_k_buffer(visit)) offset:0 atIndex:3];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_v_buffer(visit)) offset:0 atIndex:4];
                            [enc setBuffer:(pw.is_global ? kv.global_page_table(visit) : nil) offset:0 atIndex:5];
                            [enc setBuffer:split_m_buf.mtl_buffer() offset:0 atIndex:6];
                            [enc setBuffer:split_l_buf.mtl_buffer() offset:0 atIndex:7];
                            [enc setBuffer:split_o_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                            [enc setBytes:&pw.rel_proj.off length:sizeof(pw.rel_proj.off) atIndex:10];
                            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:11];
                            [enc setBytes:&sr length:sizeof(sr) atIndex:12];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(n_splits, n_kv, M) threadsPerThreadgroup:make_grid(128)];
                            barrier();

                            [enc setComputePipelineState:metal.pipeline("dec_attn_reduce_f32")];
                            [enc setBuffer:split_m_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:split_l_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:split_o_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:attn_gate_buf.mtl_buffer() offset:0 atIndex:4];
                            [enc setBuffer:attn_out_buf.mtl_buffer() offset:0 atIndex:5];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:7];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(n_q, M) threadsPerThreadgroup:make_grid(32)];
                        } else if (M <= 8u || (valid_len > 1024u && M < 32u)) {
                            uint32_t max_splits_m = std::max<uint32_t>(1u, std::min<uint32_t>(64u, kMaxSplitBudget / M));
                            uint32_t split_gran = (valid_len <= 1024u) ? ((M == 1u) ? 32u : 64u) : 256u;
                            uint32_t n_splits = std::clamp<uint32_t>((valid_len + split_gran - 1u) / split_gran, 1u, max_splits_m);

                            [enc setComputePipelineState:metal.pipeline("attn_decode_gqa_split_f32")];
                            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:metal.region_buffer(pw.rel_proj.reg) offset:0 atIndex:2];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_k_buffer(visit)) offset:0 atIndex:3];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_v_buffer(visit)) offset:0 atIndex:4];
                            [enc setBuffer:(pw.is_global ? kv.global_page_table(visit) : nil) offset:0 atIndex:5];
                            [enc setBuffer:split_m_buf.mtl_buffer() offset:0 atIndex:6];
                            [enc setBuffer:split_l_buf.mtl_buffer() offset:0 atIndex:7];
                            [enc setBuffer:split_o_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                            [enc setBytes:&pw.rel_proj.off length:sizeof(pw.rel_proj.off) atIndex:10];
                            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:11];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(n_splits, n_kv, M) threadsPerThreadgroup:make_grid(128)];
                            barrier();

                            [enc setComputePipelineState:metal.pipeline("attn_decode_gqa_reduce_f32")];
                            [enc setBuffer:split_m_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:split_l_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:split_o_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:attn_gate_buf.mtl_buffer() offset:0 atIndex:4];
                            [enc setBuffer:attn_out_buf.mtl_buffer() offset:0 atIndex:5];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:7];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(n_q, M) threadsPerThreadgroup:make_grid(32)];
                        } else if (M >= 32u && hd == 128u && (n_q / n_kv) <= 3u && valid_len > 2048u) {
                            [enc setComputePipelineState:metal.pipeline("attn_prefill_gqa_mma_f32")];
                            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:metal.region_buffer(pw.rel_proj.reg) offset:0 atIndex:2];
                            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:attn_gate_buf.mtl_buffer() offset:0 atIndex:4];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_k_buffer(visit)) offset:0 atIndex:5];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_v_buffer(visit)) offset:0 atIndex:6];
                            [enc setBuffer:(pw.is_global ? kv.global_page_table(visit) : nil) offset:0 atIndex:7];
                            [enc setBuffer:attn_out_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                            [enc setBytes:&pw.rel_proj.off length:sizeof(pw.rel_proj.off) atIndex:10];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((M + 31u) / 32u, n_kv) threadsPerThreadgroup:make_grid(384)];
                        } else if (M >= 32u) {
                            [enc setComputePipelineState:metal.pipeline("attn_prefill_gqa_qtiled32_f32")];
                            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:metal.region_buffer(pw.rel_proj.reg) offset:0 atIndex:2];
                            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:attn_gate_buf.mtl_buffer() offset:0 atIndex:4];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_k_buffer(visit)) offset:0 atIndex:5];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_v_buffer(visit)) offset:0 atIndex:6];
                            [enc setBuffer:(pw.is_global ? kv.global_page_table(visit) : nil) offset:0 atIndex:7];
                            [enc setBuffer:attn_out_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                            [enc setBytes:&pw.rel_proj.off length:sizeof(pw.rel_proj.off) atIndex:10];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((M + 31u) / 32u, n_kv) threadsPerThreadgroup:make_grid(512)];
                        } else if (M >= 16u) {
                            [enc setComputePipelineState:metal.pipeline("attn_prefill_gqa_qtiled_f32")];
                            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:metal.region_buffer(pw.rel_proj.reg) offset:0 atIndex:2];
                            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:attn_gate_buf.mtl_buffer() offset:0 atIndex:4];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_k_buffer(visit)) offset:0 atIndex:5];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_v_buffer(visit)) offset:0 atIndex:6];
                            [enc setBuffer:(pw.is_global ? kv.global_page_table(visit) : nil) offset:0 atIndex:7];
                            [enc setBuffer:attn_out_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                            [enc setBytes:&pw.rel_proj.off length:sizeof(pw.rel_proj.off) atIndex:10];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((M + 15u) / 16u, n_kv) threadsPerThreadgroup:make_grid(256)];
                        } else {
                            [enc setComputePipelineState:metal.pipeline("attn_prefill_gqa_f32")];
                            [enc setBuffer:q_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:r_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:metal.region_buffer(pw.rel_proj.reg) offset:0 atIndex:2];
                            [enc setBuffer:sink_buf.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:attn_gate_buf.mtl_buffer() offset:0 atIndex:4];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_k_buffer(visit)) offset:0 atIndex:5];
                            [enc setBuffer:(pw.is_global ? nil : kv.swa_v_buffer(visit)) offset:0 atIndex:6];
                            [enc setBuffer:(pw.is_global ? kv.global_page_table(visit) : nil) offset:0 atIndex:7];
                            [enc setBuffer:attn_out_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                            [enc setBytes:&pw.rel_proj.off length:sizeof(pw.rel_proj.off) atIndex:10];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M, n_kv) threadsPerThreadgroup:make_grid(128)];
                        }
                    }
                    barrier();
                }
                const bool is_blk_boundary = (L % static_cast<uint32_t>(cfg.n_layers_per_attn_res_block) == 0u);
                if (dec) {
                    begin_stage(st_o);
                    InkGemvParams ogp{pw.o_proj.w_off, pw.o_proj.s_off, pw.o_proj.b_off, q_dim, D, 0, 1.0f};
                    InkSconvParams sap{pw.attn_sconv.off, M, D, 4, pos_offset, InklingKvCache::kSconvRingCap,
                                       is_blk_boundary ? 1u : 3u};
                    uint32_t copy_blk = is_blk_boundary ? 1u : 0u;
                    id<MTLBuffer> blk_dst = is_blk_boundary ? block_bufs[blocks_count].mtl_buffer() : o_buf.mtl_buffer();
                    const uint32_t o_r = dec_o_r[M];
                    std::string o_vname;
                    if (o_r != 0u && dec_o_f[M] != 0u && (q_dim % 256u) == 0u && q_dim <= 3072u) {
                        o_vname = dec_vname("dec_mlx8v_o_sconv", o_r, dec_bucket(M), dec_o_f[M]);
                        if (!metal.has_pipeline(o_vname)) o_vname.clear();
                    }
                    [enc setComputePipelineState:metal.pipeline(!o_vname.empty() ? o_vname
                                                                : o_r == 0u ? std::string("dec_mma_o_sconv_f32")
                                                                : dec_name("dec_mlx8_o_sconv", o_r, dec_bucket(M)))];
                    [enc setBuffer:metal.region_buffer(pw.o_proj.w_reg) offset:0 atIndex:0];
                    [enc setBuffer:metal.region_buffer(pw.o_proj.s_reg) offset:0 atIndex:1];
                    [enc setBuffer:metal.region_buffer(pw.o_proj.b_reg) offset:0 atIndex:2];
                    [enc setBuffer:attn_out_buf.mtl_buffer() offset:0 atIndex:3];
                    [enc setBuffer:metal.region_buffer(pw.attn_sconv.reg) offset:0 atIndex:4];
                    [enc setBuffer:kv.sconv_ring_buffer(visit, 0) offset:0 atIndex:5];
                    [enc setBuffer:residual_buf.mtl_buffer() offset:0 atIndex:6];
                    [enc setBuffer:x_src offset:0 atIndex:7];
                    [enc setBuffer:blk_dst offset:0 atIndex:8];
                    [enc setBytes:&ogp length:sizeof(ogp) atIndex:9];
                    [enc setBytes:&sap length:sizeof(sap) atIndex:10];
                    [enc setBytes:&copy_blk length:sizeof(copy_blk) atIndex:11];
                    const uint32_t o_rows = (o_r == 0u) ? 8u : 8u * o_r;
                    if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + o_rows - 1) / o_rows) threadsPerThreadgroup:make_grid(128)];
                    if (is_blk_boundary) {
                        blocks_count++;
                    }
                } else if (M == 1u && can_fuse_sconv) {
                    InkGemvParams ogp{pw.o_proj.w_off, pw.o_proj.s_off, pw.o_proj.b_off, q_dim, D, 0};
                    InkSconvParams sap{pw.attn_sconv.off, M, D, 4, pos_offset, InklingKvCache::kSconvRingCap,
                                       is_blk_boundary ? 1u : 3u};
                    [enc setComputePipelineState:metal.pipeline("gemv_mlx8_o_sconv_f32")];
                    [enc setBuffer:metal.region_buffer(pw.o_proj.w_reg) offset:0 atIndex:0];
                    [enc setBuffer:metal.region_buffer(pw.o_proj.s_reg) offset:0 atIndex:1];
                    [enc setBuffer:metal.region_buffer(pw.o_proj.b_reg) offset:0 atIndex:2];
                    [enc setBuffer:attn_out_buf.mtl_buffer() offset:0 atIndex:3];
                    [enc setBuffer:metal.region_buffer(pw.attn_sconv.reg) offset:0 atIndex:4];
                    [enc setBuffer:kv.sconv_ring_buffer(visit, 0) offset:0 atIndex:5];
                    [enc setBuffer:residual_buf.mtl_buffer() offset:0 atIndex:6];
                    [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:7];
                    [enc setBytes:&ogp length:sizeof(ogp) atIndex:8];
                    [enc setBytes:&sap length:sizeof(sap) atIndex:9];
                    if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 7) / 8) threadsPerThreadgroup:make_grid(128)];

                    if (is_blk_boundary) {
                        encode_copy(enc, metal, x_buf.mtl_buffer(), 0, block_bufs[blocks_count].mtl_buffer(), 0, M * D);
                        blocks_count++;
                    }
                } else {
                    encode_mlx8_linear(enc, metal, pw.o_proj, attn_out_buf.mtl_buffer(), 0, o_buf.mtl_buffer(), 0, M, D, q_dim);
                    barrier();

                    begin_stage(st_sconv);
                    if (can_fuse_sconv) {
                        InkSconvParams sap{pw.attn_sconv.off, M, D, 4, pos_offset, InklingKvCache::kSconvRingCap,
                                           is_blk_boundary ? 1u : 3u};
                        [enc setComputePipelineState:p_sconv_st_fused];
                        [enc setBuffer:o_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:metal.region_buffer(pw.attn_sconv.reg) offset:0 atIndex:1];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 0) offset:0 atIndex:2];
                        [enc setBuffer:residual_buf.mtl_buffer() offset:0 atIndex:3];
                        [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:4];
                        [enc setBytes:&sap length:sizeof(sap) atIndex:5];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];

                        if (is_blk_boundary) {
                            encode_copy(enc, metal, x_buf.mtl_buffer(), 0, block_bufs[blocks_count].mtl_buffer(), 0, M * D);
                            blocks_count++;
                        }
                    } else {
                        InkSconvParams sap{pw.attn_sconv.off, M, D, 4, pos_offset, InklingKvCache::kSconvRingCap, 1};
                        [enc setComputePipelineState:p_sconv_st];
                        [enc setBuffer:o_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:metal.region_buffer(pw.attn_sconv.reg) offset:0 atIndex:1];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 0) offset:0 atIndex:2];
                        [enc setBuffer:attn_sconv_buf.mtl_buffer() offset:0 atIndex:3];
                        [enc setBytes:&sap length:sizeof(sap) atIndex:4];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                        barrier();

                        uint32_t tail = std::min(M, InklingKvCache::kSconvRingCap);
                        [enc setComputePipelineState:p_sconv_push];
                        [enc setBuffer:o_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 0) offset:0 atIndex:1];
                        [enc setBytes:&sap length:sizeof(sap) atIndex:2];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 255) / 256, tail) threadsPerThreadgroup:make_grid(256, 1)];

                        // 4. Block Boundary Transition (L % 6 == 0) in parallel with sconv_push
                        if (is_blk_boundary) {
                            encode_copy(enc, metal, x_buf.mtl_buffer(), 0, block_bufs[blocks_count].mtl_buffer(), 0, M * D);
                            blocks_count++;
                            encode_copy(enc, metal, attn_sconv_buf.mtl_buffer(), 0, residual_buf.mtl_buffer(), 0, M * D);
                        } else {
                            uint32_t cnt = M * D;
                            [enc setComputePipelineState:p_add2];
                            [enc setBuffer:attn_sconv_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:residual_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBytes:&cnt length:sizeof(cnt) atIndex:3];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((cnt + 255) / 256) threadsPerThreadgroup:make_grid(256)];
                        }
                    }
                }
                barrier();

                // 5. MoE Sublayer
                begin_stage(st_attn_res);
                InkAttnResParams mlp_arp{};      // the mlp AttnRes, when it runs inside dec_ar_route_plan
                bool mlp_ar_route = false;
                {
                    InkAttnResParams marp{};
                    marp.q_offset = pw.mlp_input_query.off;
                    marp.M = M;
                    marp.D = D;
                    uint32_t n_st = 0;
                    for (uint32_t bi = 0; bi < blocks_count && n_st < 7; ++bi) {
                        marp.state_addrs[n_st++] = block_bufs[bi].gpu_address();
                    }
                    marp.state_addrs[n_st++] = residual_buf.gpu_address();
                    marp.n_states = n_st;
                    marp.n_queries = 1;
                    marp.eps = eps;
                    marp.q_stride_elems = D;

                    mlp_ar_route = !has_msg && use_ar_route && n_st <= 5u;
                    mlp_arp = marp;
                    if (mlp_ar_route) {
                        // AttnRes-norm runs as the prologue of dec_ar_route_plan below (spec §6.6)
                    } else if (!has_msg) {
                        const NSUInteger ar_tpt = set_ar(1, marp);
                        [enc setBuffer:metal.region_buffer(pw.mlp_input_query.reg) offset:0 atIndex:0];
                        [enc setBuffer:metal.region_buffer(pw.post_attn_layernorm.reg) offset:0 atIndex:1];
                        [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&marp length:sizeof(marp) atIndex:3];
                        [enc setBytes:&pw.post_attn_layernorm.off length:sizeof(pw.post_attn_layernorm.off) atIndex:4];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(ar_tpt)];
                        barrier();
                    } else {
                        // message visit: AttnRes -> mlp_in, optionally fused into the ctrl_down (spec §6.6)
                        const bool mlp_ar_fused = use_ar_ctrl && n_st <= 5u;
                        if (!mlp_ar_fused) {
                        const NSUInteger ar_tpt = set_ar(0, marp);
                        [enc setBuffer:metal.region_buffer(pw.mlp_input_query.reg) offset:0 atIndex:0];
                        [enc setBuffer:mlp_in_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBytes:&marp length:sizeof(marp) atIndex:2];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(ar_tpt)];
                        barrier();
                        }

                        begin_stage(st_ctrl);
                        NSUInteger msg_off = static_cast<NSUInteger>(3u) * M * D * sizeof(float);
                        const bool fuse_norm = false;  // fused apply+norm measured neutral; kept off
                        const CtrlDownFn mlp_down = mlp_ar_fused
                            ? ar_ctrl_fn(marp, metal.region_buffer(pw.mlp_input_query.reg), nil) : CtrlDownFn();
                        encode_controller(enc, metal, pw, 3, mlp_in_buf.mtl_buffer(),
                                          pass_msg_bufs[c_idx].mtl_buffer(), msg_off,
                                          parts_ctrl_buf[0].mtl_buffer(), M, D, rank, eps,
                                          fuse_norm ? &pw.post_attn_layernorm : nullptr,
                                          fuse_norm ? h_norm_buf.mtl_buffer() : nil, mlp_ar_fused ? &mlp_down : nullptr);
                        barrier();
                        if (use_rms_route) {
                            // post-attention RMSNorm runs inside dec_route_plan_rms below (spec §6.6)
                        } else if (!fuse_norm) {
                        begin_stage(st_moe);
                        InkRmsNormParams pnp{pw.post_attn_layernorm.off, M, D, eps, 1, 0, 0};
                        [enc setComputePipelineState:p_norm];
                        [enc setBuffer:parts_ctrl_buf[0].mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:metal.region_buffer(pw.post_attn_layernorm.reg) offset:0 atIndex:1];
                        [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&pnp length:sizeof(pnp) atIndex:3];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(256)];
                        barrier();
                        }
                    }
                }

                begin_stage(dec ? st_route : st_moe);

                {
                    InkMoeParams mp{};
                    mp.gate_w_off = pw.moe.gw_off;
                    mp.gate_s_off = pw.moe.gs_off;
                    mp.gate_ws2_off = pw.moe.gws2_off;
                    mp.up_w_off = pw.moe.uw_off;
                    mp.up_s_off = pw.moe.us_off;
                    mp.up_ws2_off = pw.moe.uws2_off;
                    mp.down_w_off = pw.moe.dw_off;
                    mp.down_s_off = pw.moe.ds_off;
                    mp.down_ws2_off = pw.moe.dws2_off;
                    mp.hidden_dim = D;
                    mp.inter_dim = inter;
                    mp.num_experts = n_exp;
                    mp.top_k = top_k;
                    mp.M = M;
                    mp.gate_softcap = cfg.mlp_gate_softcap;
                    mp.up_softcap = cfg.mlp_up_softcap;
                    mp.route_scale = cfg.route_scale;

                    // High-parallelism BF16 router logits + Top-8 selection
                    if (dec && mlp_ar_route) {
                        // mlp AttnRes-norm + router GEMV + top-8 + grouping in one launch (spec §6.6): grid (G, M),
                        // every TG recomputes its row's AttnRes into threadgroup memory; TG g == 0 stores h_norm.
                        InkGemvParams rgp{pw.mlp_gate_weight.off, 0, 0, D, n_exp, 0, 1.0f};
                        const uint32_t G = ar_route_g[M];
                        [enc setComputePipelineState:metal.pipeline("dec_ar_route_plan_s" + std::to_string(mlp_arp.n_states) + "_f32")];
                        [enc setBuffer:metal.region_buffer(pw.mlp_gate_weight.reg) offset:0 atIndex:0];
                        [enc setBuffer:metal.region_buffer(pw.mlp_input_query.reg) offset:0 atIndex:1];
                        [enc setBytes:&mlp_arp length:sizeof(mlp_arp) atIndex:2];
                        [enc setBuffer:metal.region_buffer(pw.post_attn_layernorm.reg) offset:0 atIndex:3];
                        [enc setBytes:&pw.post_attn_layernorm.off length:sizeof(pw.post_attn_layernorm.off) atIndex:4];
                        [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:5];
                        [enc setBuffer:router_logits_buf.mtl_buffer() offset:0 atIndex:6];
                        [enc setBuffer:metal.region_buffer(pw.mlp_e_bias.reg) offset:0 atIndex:7];
                        [enc setBuffer:top_ids_buf.mtl_buffer() offset:0 atIndex:8];
                        [enc setBuffer:top_weights_buf.mtl_buffer() offset:0 atIndex:9];
                        [enc setBuffer:moe_groups_buf.mtl_buffer() offset:0 atIndex:10];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                        [enc setBytes:&pw.mlp_e_bias.off length:sizeof(pw.mlp_e_bias.off) atIndex:12];
                        [enc setBuffer:route_ctr_buf.mtl_buffer() offset:0 atIndex:13];
                        [enc setBytes:&rgp length:sizeof(rgp) atIndex:14];
                        [enc setBuffer:moe_ctl_buf.mtl_buffer() offset:0 atIndex:15];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(G, M) threadsPerThreadgroup:make_grid(576)];
                    } else if (dec) {
                        // Router GEMV + top-8 + expert de-dup in one launch (last TG runs the plan)
                        InkGemvParams rgp{pw.mlp_gate_weight.off, 0, 0, D, n_exp, 0, 1.0f};
                        const bool bk_plan = moe_v != 0u && moe_bk != 0u;
                        const bool nu_plan = moe_v != 0u && moe_bk == 0u && moe_nu != 0u;
                        // message visits: the post-attention RMSNorm folded in (dec_route_plan_rms, spec §6.6)
                        const bool rms_in = has_msg && use_rms_route;
                        [enc setComputePipelineState:metal.pipeline(std::string(bk_plan ? "dec_route_plan_bk_m"
                                                                                : rms_in ? "dec_route_plan_rms_m"
                                                                                : nu_plan ? (route_v4 ? "dec_route_plan_nu_m" : "dec_route_plan_nus_m")
                                                                                : "dec_route_plan_m") + std::to_string(dec_bucket(M)) + "_f32")];
                        if (nu_plan) [enc setBuffer:moe_ctl_buf.mtl_buffer() offset:0 atIndex:12];
                        if (rms_in) {
                            const InkRmsNormParams pnp{pw.post_attn_layernorm.off, M, D, eps, 1, 0, 0};
                            [enc setBuffer:metal.region_buffer(pw.post_attn_layernorm.reg) offset:0 atIndex:13];
                            [enc setBytes:&pnp length:sizeof(pnp) atIndex:14];
                            [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:15];
                        }
                        if (bk_plan) {
                            const uint32_t tgx2[2] = {moe_gu_tgx(pw.moe.is_mxfp8, inter, true), moe_dn_tgx(pw.moe.is_mxfp8, D)};
                            [enc setBuffer:moe_ctl_buf.mtl_buffer() offset:0 atIndex:12];
                            [enc setBytes:tgx2 length:sizeof(tgx2) atIndex:13];
                        }
                        [enc setBuffer:metal.region_buffer(pw.mlp_gate_weight.reg) offset:0 atIndex:0];
                        [enc setBuffer:(rms_in ? parts_ctrl_buf[0] : h_norm_buf).mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:router_logits_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
                        [enc setBytes:&M length:sizeof(M) atIndex:4];
                        [enc setBuffer:metal.region_buffer(pw.mlp_e_bias.reg) offset:0 atIndex:5];
                        [enc setBuffer:top_ids_buf.mtl_buffer() offset:0 atIndex:6];
                        [enc setBuffer:top_weights_buf.mtl_buffer() offset:0 atIndex:7];
                        [enc setBuffer:moe_groups_buf.mtl_buffer() offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc setBytes:&pw.mlp_e_bias.off length:sizeof(pw.mlp_e_bias.off) atIndex:10];
                        [enc setBuffer:route_ctr_buf.mtl_buffer() offset:0 atIndex:11];
                        const uint32_t rsg = nu_plan ? route_sg : 8u;
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((n_exp + rsg - 1) / rsg) threadsPerThreadgroup:make_grid(32 * rsg)];
                    } else if (M == 1) {
                        InkGemvParams rgp{pw.mlp_gate_weight.off, 0, 0, D, n_exp, 0, 1.0f};
                        [enc setComputePipelineState:metal.pipeline("gemv_bf16_1row_f32")];
                        [enc setBuffer:metal.region_buffer(pw.mlp_gate_weight.reg) offset:0 atIndex:0];
                        [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:router_logits_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(n_exp) threadsPerThreadgroup:make_grid(32)];
                    } else {
                        InkGemmParams rgp{pw.mlp_gate_weight.off, 0, 0, M, n_exp, D, 0, 1.0f, 0};
                        [enc setComputePipelineState:metal.pipeline("gemm_bf16_f32")];
                        [enc setBuffer:metal.region_buffer(pw.mlp_gate_weight.reg) offset:0 atIndex:0];
                        [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:router_logits_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((n_exp + 7) / 8, M) threadsPerThreadgroup:make_grid(128)];
                    }
                    barrier();

                    if (dec) {
                        // plan already produced by dec_route_plan
                    } else {
                        [enc setComputePipelineState:metal.pipeline("moe_topk8_from_logits_f32")];
                        [enc setBuffer:router_logits_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:metal.region_buffer(pw.mlp_e_bias.reg) offset:0 atIndex:1];
                        [enc setBuffer:top_ids_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBuffer:top_weights_buf.mtl_buffer() offset:0 atIndex:3];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                        [enc setBytes:&pw.mlp_e_bias.off length:sizeof(pw.mlp_e_bias.off) atIndex:5];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(128)];
                        barrier();
                    }

                    if (dec) {
                        begin_stage(st_moe);
                        // Batch-invariant experts: grid.y = distinct-expert group (from dec_moe_plan).
                        // Down projection fuses slot reduce + mlp_sconv + residual (last TG per tile).
                        const uint32_t n_slots = M * top_k;
                        const std::string tsuf = "_t" + std::to_string(dec_bucket(M)) + moe_variant + "_f32";
                        const bool mx = pw.moe.is_mxfp8;
                        // moev path: one dispatch per possible bucket (n = 1 | 2 | 3-4 | 5-8 -> T = 1/2/4/8),
                        // indirect (grid.y = bucket's distinct-expert count) except at M = 1 (always 8 x n = 1).
                        bool vpath = moe_v != 0u;
                        const bool bkd = vpath && moe_bk != 0u;
                        static constexpr uint32_t kBkT[4] = {1u, 2u, 4u, 8u};
                        const uint32_t n_bk = !bkd ? 1u : (M >= 5u ? 4u : (M >= 3u ? 3u : (M >= 2u ? 2u : 1u)));
                        auto v_name = [&](const char* part, uint32_t T, uint32_t W, uint32_t F) {
                            return std::string("dec_moev_") + (mx ? "mxfp8_" : "nvfp4_") + part + "_t" + std::to_string(T) +
                                   "_r1_w" + std::to_string(W) + "_f" + std::to_string(F) + "_f32";
                        };
                        auto v_dispatch = [&](uint32_t b, uint32_t tgx, uint32_t ctl_word, uint32_t threads) {
                            if (skip_dispatch) return;
                            if (!bkd) {
                                [enc dispatchThreadgroups:make_grid(tgx, n_slots) threadsPerThreadgroup:make_grid(threads)];
                            } else if (M == 1u) {
                                [enc dispatchThreadgroups:make_grid(tgx, top_k) threadsPerThreadgroup:make_grid(threads)];
                            } else {
                                [enc dispatchThreadgroupsWithIndirectBuffer:moe_ctl_buf.mtl_buffer()
                                                       indirectBufferOffset:(ctl_word + 3u * b) * 4u
                                                      threadsPerThreadgroup:make_grid(threads)];
                            }
                        };
                        const uint32_t Wg = mx ? moe_vw : 0u;
                        const uint32_t Fg = moe_vf & 17u;
                        if (vpath && (!metal.has_pipeline(v_name("gate_up", bkd ? 8u : dec_bucket(M), Wg, Fg)) ||
                                      !metal.has_pipeline(v_name("down_fr", bkd ? 8u : dec_bucket(M), 0u, moe_vf)))) {
                            // knob combination not instantiated: the plan layout is legacy-compatible unless bucketed
                            if (bkd) { if (err) *err = "moev: bucketed expert kernels missing"; return false; }
                            vpath = false;
                        }
                        // Deferred tail (xin): plain down here, x / ring materialized by the next AttnRes with
                        // x_buf as its last state: visit+1's input AttnRes (not at 18 / 30, whose batch AttnRes
                        // reads x_buf; visit 0 is the only visit without an input AttnRes) or the final AttnRes
                        // after visit 47 when it is encoded. Its state count (blocks + x) must have a burst kernel.
                        bool defer_tail = false;
                        if (use_xin && std::min(blocks_count, 7u) + 1u <= 5u) {
                            const uint32_t nv = visit + 1u;
                            const uint32_t core_len = core_end - core_start;
                            if (nv < n_visits) {
                                defer_tail = nv != core_end && nv != core_end + core_len &&
                                             phys[visit_to_phys[nv]].has_attn_input_query;
                            } else {
                                defer_tail = compute_logits || capture_taps;
                            }
                            if (defer_tail) {
                                defer_tail = vpath ? metal.has_pipeline(v_name("down", bkd ? 8u : dec_bucket(M), 0u, Fg))
                                                   : metal.has_pipeline(std::string(mx ? "dec_moe_mxfp8_down" : "dec_moe_nvfp4_down") + tsuf);
                            }
                        }
                        if (defer_tail) {
                            pend.valid = true;
                            pend.ring = kv.sconv_ring_buffer(visit, 1);
                            pend.p = InkXinParams{};
                            pend.p.eo = moe_exp_out_buf.gpu_address();
                            pend.p.ring = pend.ring.gpuAddress;
                            pend.p.sw = metal.region_buffer(pw.mlp_sconv.reg).gpuAddress + pw.mlp_sconv.off;
                            pend.p.res_in = residual_buf.gpu_address();
                            pend.p.x_out = x_buf.gpu_address();
                            pend.p.aux_out = 0;
                            pend.p.ring_pos = pos_offset;
                            pend.p.ring_cap = InklingKvCache::kSconvRingCap;
                            pend.p.update_state = 3u;
                            pend.p.top_k = top_k;
                            pend.p.D = D;
                        }
                        if (vpath) {
                            [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:moe_groups_buf.mtl_buffer() offset:0 atIndex:1];
                            if (!mx) {
                                [enc setBuffer:metal.region_buffer(pw.moe.gw_reg) offset:0 atIndex:2];
                                [enc setBuffer:metal.region_buffer(pw.moe.gs_reg) offset:0 atIndex:3];
                                [enc setBuffer:metal.region_buffer(pw.moe.gws2_reg) offset:0 atIndex:4];
                                [enc setBuffer:metal.region_buffer(pw.moe.uw_reg) offset:0 atIndex:5];
                                [enc setBuffer:metal.region_buffer(pw.moe.us_reg) offset:0 atIndex:6];
                                [enc setBuffer:metal.region_buffer(pw.moe.uws2_reg) offset:0 atIndex:7];
                                [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:8];
                                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                            } else {
                                [enc setBuffer:metal.region_buffer(pw.moe.gw_reg) offset:0 atIndex:2];
                                [enc setBuffer:metal.region_buffer(pw.moe.gs_reg) offset:0 atIndex:3];
                                [enc setBuffer:metal.region_buffer(pw.moe.uw_reg) offset:0 atIndex:4];
                                [enc setBuffer:metal.region_buffer(pw.moe.us_reg) offset:0 atIndex:5];
                                [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:6];
                                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                            }
                            for (uint32_t b = 0; b < n_bk; ++b) {
                                const uint32_t T = bkd ? kBkT[b] : dec_bucket(M);
                                const uint32_t gctl[2] = {bkd ? b * 64u : 0u, 0u};
                                [enc setComputePipelineState:metal.pipeline(v_name("gate_up", T, Wg, Fg))];
                                [enc setBytes:gctl length:sizeof(gctl) atIndex:10];
                                [enc setBuffer:moe_ctl_buf.mtl_buffer() offset:0 atIndex:11];
                                v_dispatch(b, moe_gu_tgx(mx, inter, true), 0u, 32 * moe_gu_sg);
                            }
                            barrier();
                            InkSconvParams msp{pw.mlp_sconv.off, M, D, 4, pos_offset, InklingKvCache::kSconvRingCap, 3u};
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:moe_groups_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:top_weights_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:metal.region_buffer(pw.moe.dw_reg) offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.ds_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(mx ? pw.moe.ds_reg : pw.moe.dws2_reg) offset:0 atIndex:5];
                            [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:6];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                            [enc setBuffer:moe_tile_ctr_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBuffer:metal.region_buffer(pw.mlp_sconv.reg) offset:0 atIndex:9];
                            [enc setBuffer:kv.sconv_ring_buffer(visit, 1) offset:0 atIndex:10];
                            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:11];
                            [enc setBuffer:residual_buf.mtl_buffer() offset:0 atIndex:12];
                            [enc setBytes:&msp length:sizeof(msp) atIndex:13];
                            [enc setBuffer:moe_ctl_buf.mtl_buffer() offset:0 atIndex:15];
                            for (uint32_t b = 0; b < n_bk; ++b) {
                                const uint32_t T = bkd ? kBkT[b] : dec_bucket(M);
                                const uint32_t gctl[2] = {bkd ? b * 64u : 0u,
                                                          (M > 1u && (bkd || moe_nu != 0u)) ? 1u : 0u};
                                [enc setComputePipelineState:metal.pipeline(defer_tail ? v_name("down", T, 0u, Fg)
                                                                                       : v_name("down_fr", T, 0u, moe_vf))];
                                [enc setBytes:gctl length:sizeof(gctl) atIndex:14];
                                v_dispatch(b, moe_dn_tgx(mx, D), 12u, 32 * moe_dn_sg);
                            }
                        } else {
                        [enc setComputePipelineState:metal.pipeline(std::string(mx ? "dec_moe_mxfp8_gate_up" : "dec_moe_nvfp4_gate_up") + tsuf)];
                        [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:moe_groups_buf.mtl_buffer() offset:0 atIndex:1];
                        if (!mx) {
                            [enc setBuffer:metal.region_buffer(pw.moe.gw_reg) offset:0 atIndex:2];
                            [enc setBuffer:metal.region_buffer(pw.moe.gs_reg) offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.gws2_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(pw.moe.uw_reg) offset:0 atIndex:5];
                            [enc setBuffer:metal.region_buffer(pw.moe.us_reg) offset:0 atIndex:6];
                            [enc setBuffer:metal.region_buffer(pw.moe.uws2_reg) offset:0 atIndex:7];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        } else {
                            [enc setBuffer:metal.region_buffer(pw.moe.gw_reg) offset:0 atIndex:2];
                            [enc setBuffer:metal.region_buffer(pw.moe.gs_reg) offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.uw_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(pw.moe.us_reg) offset:0 atIndex:5];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:6];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        }
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(moe_gu_tgx(mx, inter, false), n_slots) threadsPerThreadgroup:make_grid(32 * moe_gu_sg)];
                        barrier();

                        InkSconvParams msp{pw.mlp_sconv.off, M, D, 4, pos_offset, InklingKvCache::kSconvRingCap, 3u};
                        if (defer_tail) {   // plain down: buffers 0-7 (MXFP8: 0-6) of the same layout
                            [enc setComputePipelineState:metal.pipeline(std::string(mx ? "dec_moe_mxfp8_down" : "dec_moe_nvfp4_down") + tsuf)];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:moe_groups_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:top_weights_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:metal.region_buffer(pw.moe.dw_reg) offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.ds_reg) offset:0 atIndex:4];
                            if (!mx) {
                                [enc setBuffer:metal.region_buffer(pw.moe.dws2_reg) offset:0 atIndex:5];
                                [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:6];
                                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                            } else {
                                [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:5];
                                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                            }
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(moe_dn_tgx(mx, D), n_slots) threadsPerThreadgroup:make_grid(32 * moe_dn_sg)];
                        } else {
                        [enc setComputePipelineState:metal.pipeline(std::string(mx ? "dec_moe_mxfp8_down_fr" : "dec_moe_nvfp4_down_fr") + tsuf)];
                        [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:moe_groups_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:top_weights_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBuffer:metal.region_buffer(pw.moe.dw_reg) offset:0 atIndex:3];
                        [enc setBuffer:metal.region_buffer(pw.moe.ds_reg) offset:0 atIndex:4];
                        [enc setBuffer:metal.region_buffer(mx ? pw.moe.ds_reg : pw.moe.dws2_reg) offset:0 atIndex:5];
                        [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc setBuffer:moe_tile_ctr_buf.mtl_buffer() offset:0 atIndex:8];
                        [enc setBuffer:metal.region_buffer(pw.mlp_sconv.reg) offset:0 atIndex:9];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 1) offset:0 atIndex:10];
                        [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:11];
                        [enc setBuffer:residual_buf.mtl_buffer() offset:0 atIndex:12];
                        [enc setBytes:&msp length:sizeof(msp) atIndex:13];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(moe_dn_tgx(mx, D), n_slots) threadsPerThreadgroup:make_grid(32 * moe_dn_sg)];
                        }
                        }
                    } else if (M == 1) {
                        if (!pw.moe.is_mxfp8) {
                            [enc setComputePipelineState:metal.pipeline("moe_nvfp4_decode_gate_up_8l_f32")];
                            [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:top_ids_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:metal.region_buffer(pw.moe.gw_reg) offset:0 atIndex:2];
                            [enc setBuffer:metal.region_buffer(pw.moe.gs_reg) offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.gws2_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(pw.moe.uw_reg) offset:0 atIndex:5];
                            [enc setBuffer:metal.region_buffer(pw.moe.us_reg) offset:0 atIndex:6];
                            [enc setBuffer:metal.region_buffer(pw.moe.uws2_reg) offset:0 atIndex:7];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((inter + 7) / 8, top_k) threadsPerThreadgroup:make_grid(128)];
                            barrier();

                            [enc setComputePipelineState:metal.pipeline("moe_nvfp4_decode_down_4l_f32")];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:top_ids_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:top_weights_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:metal.region_buffer(pw.moe.dw_reg) offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.ds_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(pw.moe.dws2_reg) offset:0 atIndex:5];
                            [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:6];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 15) / 16, top_k) threadsPerThreadgroup:make_grid(128)];
                        } else {
                            [enc setComputePipelineState:metal.pipeline("moe_mxfp8_decode_gate_up_8l_f32")];
                            [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:top_ids_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:metal.region_buffer(pw.moe.gw_reg) offset:0 atIndex:2];
                            [enc setBuffer:metal.region_buffer(pw.moe.gs_reg) offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.uw_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(pw.moe.us_reg) offset:0 atIndex:5];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:6];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((inter + 15) / 16, top_k) threadsPerThreadgroup:make_grid(128)];
                            barrier();

                            [enc setComputePipelineState:metal.pipeline("moe_mxfp8_decode_down_8l_f32")];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:top_ids_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:top_weights_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:metal.region_buffer(pw.moe.dw_reg) offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.ds_reg) offset:0 atIndex:4];
                            [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:5];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 15) / 16, top_k) threadsPerThreadgroup:make_grid(128)];
                        }
                        barrier();

                        if (can_fuse_sconv) {
                            InkSconvParams msp{pw.mlp_sconv.off, M, D, 4, pos_offset, InklingKvCache::kSconvRingCap, 3u};
                            [enc setComputePipelineState:metal.pipeline("moe_reduce_top8_sconv_f32")];
                            [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:metal.region_buffer(pw.mlp_sconv.reg) offset:0 atIndex:1];
                            [enc setBuffer:kv.sconv_ring_buffer(visit, 1) offset:0 atIndex:2];
                            [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:residual_buf.mtl_buffer() offset:0 atIndex:4];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                            [enc setBytes:&msp length:sizeof(msp) atIndex:6];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 63) / 64) threadsPerThreadgroup:make_grid(64)];
                        } else {
                            [enc setComputePipelineState:metal.pipeline("moe_reduce_top8_f32")];
                            [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:mlp_raw_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                        }
                    } else {
                        [enc setComputePipelineState:metal.pipeline("moe_build_active_union_u32")];
                        [enc setBuffer:top_ids_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:top_weights_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:expert_offsets_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBuffer:work_items_buf.mtl_buffer() offset:0 atIndex:3];
                        [enc setBuffer:slot_to_work_buf.mtl_buffer() offset:0 atIndex:4];
                        [enc setBuffer:active_experts_buf.mtl_buffer() offset:0 atIndex:5];
                        [enc setBuffer:indirect_args_buf.mtl_buffer() offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(1) threadsPerThreadgroup:make_grid(256)];
                        barrier();

                        if (!pw.moe.is_mxfp8) {
                            const bool use_mma = (M > 16u);
                            const bool use_mma64 = (M >= 64u);
                            if (use_mma) {
                                [enc setComputePipelineState:metal.pipeline(use_mma64
                                    ? "moe_build_mma64_tiles_u32"
                                    : "moe_build_mma_tiles_u32")];
                                [enc setBuffer:expert_offsets_buf.mtl_buffer() offset:0 atIndex:0];
                                [enc setBuffer:mma_tiles_buf.mtl_buffer() offset:0 atIndex:1];
                                [enc setBuffer:indirect_args_buf.mtl_buffer() offset:0 atIndex:2];
                                [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(1) threadsPerThreadgroup:make_grid(128)];
                                barrier();
                            }
                            [enc setComputePipelineState:metal.pipeline(use_mma64
                                ? "moe_union_nvfp4_gate_up_mma64_f32"
                                : (use_mma ? "moe_union_nvfp4_gate_up_mma_f32" : "moe_union_nvfp4_gate_up_active_f32"))];
                            [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:expert_offsets_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:work_items_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:(use_mma ? mma_tiles_buf.mtl_buffer() : active_experts_buf.mtl_buffer())
                                    offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.gw_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(pw.moe.gs_reg) offset:0 atIndex:5];
                            [enc setBuffer:metal.region_buffer(pw.moe.gws2_reg) offset:0 atIndex:6];
                            [enc setBuffer:metal.region_buffer(pw.moe.uw_reg) offset:0 atIndex:7];
                            [enc setBuffer:metal.region_buffer(pw.moe.us_reg) offset:0 atIndex:8];
                            [enc setBuffer:metal.region_buffer(pw.moe.uws2_reg) offset:0 atIndex:9];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:10];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                            if (!skip_dispatch) [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args_buf.mtl_buffer()
                                                   indirectBufferOffset:(use_mma ? 6 * sizeof(uint32_t) : 0)
                                                  threadsPerThreadgroup:make_grid(use_mma ? 256 : 128)];
                            barrier();

                            [enc setComputePipelineState:metal.pipeline(use_mma64
                                ? "moe_union_nvfp4_down_mma64_f32"
                                : (use_mma ? "moe_union_nvfp4_down_mma_f32" : "moe_union_nvfp4_down_active_f32"))];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:expert_offsets_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:work_items_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:(use_mma ? mma_tiles_buf.mtl_buffer() : active_experts_buf.mtl_buffer())
                                    offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.dw_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(pw.moe.ds_reg) offset:0 atIndex:5];
                            [enc setBuffer:metal.region_buffer(pw.moe.dws2_reg) offset:0 atIndex:6];
                            [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:7];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                            if (!skip_dispatch) [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args_buf.mtl_buffer()
                                                   indirectBufferOffset:(use_mma ? 9 * sizeof(uint32_t) : 3 * sizeof(uint32_t))
                                                  threadsPerThreadgroup:make_grid(use_mma64 ? 256 : 128)];
                        } else {
                            [enc setComputePipelineState:metal.pipeline("moe_union_mxfp8_gate_up_active_f32")];
                            [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:expert_offsets_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:work_items_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:active_experts_buf.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.gw_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(pw.moe.gs_reg) offset:0 atIndex:5];
                            [enc setBuffer:metal.region_buffer(pw.moe.uw_reg) offset:0 atIndex:6];
                            [enc setBuffer:metal.region_buffer(pw.moe.us_reg) offset:0 atIndex:7];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:8];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                            if (!skip_dispatch) [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args_buf.mtl_buffer()
                                                   indirectBufferOffset:0
                                                  threadsPerThreadgroup:make_grid(128)];
                            barrier();

                            [enc setComputePipelineState:metal.pipeline("moe_union_mxfp8_down_active_f32")];
                            [enc setBuffer:moe_act_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:expert_offsets_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:work_items_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBuffer:active_experts_buf.mtl_buffer() offset:0 atIndex:3];
                            [enc setBuffer:metal.region_buffer(pw.moe.dw_reg) offset:0 atIndex:4];
                            [enc setBuffer:metal.region_buffer(pw.moe.ds_reg) offset:0 atIndex:5];
                            [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:6];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                            if (!skip_dispatch) [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args_buf.mtl_buffer()
                                                   indirectBufferOffset:3 * sizeof(uint32_t)
                                                  threadsPerThreadgroup:make_grid(128)];
                        }
                        barrier();

                        [enc setComputePipelineState:metal.pipeline("moe_union_reduce_f32")];
                        [enc setBuffer:moe_exp_out_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:slot_to_work_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:mlp_raw_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                    }
                    barrier();
                }

                // mlp_sconv + residual add -> x_buf (already fused into moe_reduce_top8_sconv_f32 when M==1 && can_fuse_sconv)
                if (!dec && !(M == 1 && can_fuse_sconv)) {
                    begin_stage(st_sconv);
                    if (can_fuse_sconv) {
                        InkSconvParams msp{pw.mlp_sconv.off, M, D, 4, pos_offset, InklingKvCache::kSconvRingCap, 3u};
                        [enc setComputePipelineState:p_sconv_st_fused];
                        [enc setBuffer:mlp_raw_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:metal.region_buffer(pw.mlp_sconv.reg) offset:0 atIndex:1];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 1) offset:0 atIndex:2];
                        [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:3];
                        [enc setBuffer:residual_buf.mtl_buffer() offset:0 atIndex:4];
                        [enc setBytes:&msp length:sizeof(msp) atIndex:5];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                        barrier();
                    } else {
                        InkSconvParams msp{pw.mlp_sconv.off, M, D, 4, pos_offset, InklingKvCache::kSconvRingCap, 1};
                        [enc setComputePipelineState:p_sconv_st];
                        [enc setBuffer:mlp_raw_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:metal.region_buffer(pw.mlp_sconv.reg) offset:0 atIndex:1];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 1) offset:0 atIndex:2];
                        [enc setBuffer:mlp_sconv_buf.mtl_buffer() offset:0 atIndex:3];
                        [enc setBytes:&msp length:sizeof(msp) atIndex:4];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 255) / 256, M) threadsPerThreadgroup:make_grid(256, 1)];
                        barrier();

                        uint32_t tail = std::min(M, InklingKvCache::kSconvRingCap);
                        [enc setComputePipelineState:p_sconv_push];
                        [enc setBuffer:mlp_raw_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:kv.sconv_ring_buffer(visit, 1) offset:0 atIndex:1];
                        [enc setBytes:&msp length:sizeof(msp) atIndex:2];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((D + 255) / 256, tail) threadsPerThreadgroup:make_grid(256, 1)];

                        uint32_t cnt = M * D;
                        [enc setComputePipelineState:p_add2];
                        [enc setBuffer:residual_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:mlp_sconv_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:x_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&cnt length:sizeof(cnt) atIndex:3];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid((cnt + 255) / 256) threadsPerThreadgroup:make_grid(256)];
                        barrier();
                    }
                }
                // (decode path: the barrier after the expert dispatches above already orders down_fr's
                // x / ring writes - or the plain down's expert_out for a deferred tail - before the next
                // visit; a second back-to-back barrier only costs time)
            } // end 48 visits
            if (pend.valid && !(compute_logits || capture_taps)) {   // never: visit 47 defers only if consumed
                std::fprintf(stderr, "[inkling] fatal: deferred MoE tail of visit 47 has no consumer\n");
                std::abort();
            }

            // Final AttnRes + norm + tap[3] (visit 48) + lm_head
            if (compute_logits || capture_taps) {
                begin_stage(st_lm);
                InkAttnResParams farp{};
                farp.q_offset = final_input_query.off;
                farp.M = M;
                farp.D = D;
                uint32_t n_st = 0;
                for (uint32_t bi = 0; bi < blocks_count && n_st < 7; ++bi) {
                    farp.state_addrs[n_st++] = block_bufs[bi].gpu_address();
                }
                farp.state_addrs[n_st++] = x_buf.gpu_address();
                farp.n_states = n_st;
                farp.n_queries = 1;
                farp.eps = eps;
                farp.q_stride_elems = D;

                const NSUInteger ar_tpt = set_ar(1, farp);
                [enc setBuffer:metal.region_buffer(final_input_query.reg) offset:0 atIndex:0];
                [enc setBuffer:metal.region_buffer(final_norm.reg) offset:0 atIndex:1];
                [enc setBuffer:h_norm_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&farp length:sizeof(farp) atIndex:3];
                [enc setBytes:&final_norm.off length:sizeof(final_norm.off) atIndex:4];
                bind_xin(nil);   // visit 47's deferred MoE tail (x_buf / ring) when it was deferred
                if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(M) threadsPerThreadgroup:make_grid(ar_tpt)];
                barrier();

                if (capture_taps) {
                    encode_copy(enc, metal, h_norm_buf.mtl_buffer(), 0, tap_bufs[3].mtl_buffer(), 0, M * D);
                }

                if (compute_logits) {
                    uint32_t log_M = logits_last_only ? 1u : M;
                    NSUInteger src_off = logits_last_only
                        ? static_cast<NSUInteger>(M - 1) * D * sizeof(float)
                        : 0;
                    if (log_M <= kDecMaxM) {
                        DecProjItem lm{&lm_head, h_norm_buf.mtl_buffer(), src_off, logits_buf.mtl_buffer(), unpadded_vocab};
                        encode_dec_proj(enc, metal, &lm, 1u, log_M, D, dec_lm_r[log_M], dec_lm_f[log_M]);
                    } else {
                        encode_mlx8_linear(enc, metal, lm_head,
                                           h_norm_buf.mtl_buffer(), src_off,
                                           logits_buf.mtl_buffer(), 0,
                                           log_M, unpadded_vocab, D, 0);
                    }
                    barrier();

                    if (temp <= 0.0f && log_M <= 8u && !argmax_serial) {
                        // All rows at once (stage-1 grid (256, rows), one barrier, stage 2 grid (rows));
                        // same per-row bodies as the serial pair below => identical tokens.
                        const uint32_t n_chunks = 256;
                        InkArgmaxParams ap{unpadded_vocab, 0u, n_chunks, cfg.final_logit_softcapping};
                        [enc setComputePipelineState:metal.pipeline("argmax_softcap_stage1_rows")];
                        [enc setBuffer:logits_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:argmax_vals_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:argmax_idxs_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(n_chunks, log_M) threadsPerThreadgroup:make_grid(256)];
                        barrier();

                        [enc setComputePipelineState:metal.pipeline("argmax_stage2_rows")];
                        [enc setBuffer:argmax_vals_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:argmax_idxs_buf.mtl_buffer() offset:0 atIndex:1];
                        [enc setBuffer:out_tokens_buf.mtl_buffer() offset:0 atIndex:2];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                        if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(log_M) threadsPerThreadgroup:make_grid(256)];
                    } else if (temp <= 0.0f) {
                        const uint32_t n_chunks = 256;
                        for (uint32_t r = 0; r < log_M; ++r) {
                            InkArgmaxParams ap{unpadded_vocab, r, n_chunks, cfg.final_logit_softcapping};
                            [enc setComputePipelineState:metal.pipeline("argmax_softcap_stage1")];
                            [enc setBuffer:logits_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:argmax_vals_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:argmax_idxs_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(n_chunks) threadsPerThreadgroup:make_grid(256)];
                            barrier();

                            [enc setComputePipelineState:metal.pipeline("argmax_stage2")];
                            [enc setBuffer:argmax_vals_buf.mtl_buffer() offset:0 atIndex:0];
                            [enc setBuffer:argmax_idxs_buf.mtl_buffer() offset:0 atIndex:1];
                            [enc setBuffer:out_tokens_buf.mtl_buffer() offset:0 atIndex:2];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                            if (!skip_dispatch) [enc dispatchThreadgroups:make_grid(1) threadsPerThreadgroup:make_grid(256)];
                            if (r + 1 < log_M) barrier();
                        }
                    }
                }
            }

            if (enc) [enc endEncoding];
            [cmd commit];
            if (cb_gap) commit_t.push_back(host_s());
            committed.push_back(cmd);
            MetalContext::wait_completed(cmd);
            for (id<MTLCommandBuffer> cb : committed) {
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    [cb waitUntilCompleted];
                }
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    // A failed forward can leave self-resetting last-TG counters mid-count; zero them so
                    // later "last threadgroup" decisions stay correct.
                    for (MetalBuffer* cbuf : {&attn_ctr_buf, &moe_tile_ctr_buf, &route_ctr_buf, &ctrl_ctr_buf}) {
                        if (*cbuf) std::memset(cbuf->contents(), 0, cbuf->size());
                    }
                    if (err) *err = "Metal target forward command buffer failed";
                    return false;
                }
            }
            if (sbuf && stage_profile) {
                for (const auto& sp : spans) {
                    if (sp.dst) {
                        *sp.dst += metal.resolve_timestamp_ms(sbuf, sp.s0, sp.s1);
                    }
                }
            }
            if (cb_gap && commit_t.size() == committed.size()) {
                std::fprintf(stderr, "[cb-gap] M=%u enc0=%.3fms launch=%.3fms", M, (commit_t[0] - t_fwd0) * 1e3,
                             (committed[0].GPUStartTime - commit_t[0]) * 1e3);
                for (size_t i = 0; i < committed.size(); ++i) {
                    id<MTLCommandBuffer> cb = committed[i];
                    std::fprintf(stderr, " cb%zu=%.3fms", i, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                    if (i > 0) {
                        std::fprintf(stderr, " gap%zu=%.3fms enc%zu=%.3fms", i,
                                     (cb.GPUStartTime - committed[i - 1].GPUEndTime) * 1e3, i,
                                     (commit_t[i] - commit_t[i - 1]) * 1e3);
                    }
                }
                std::fprintf(stderr, " done=%.3fms\n", (host_s() - committed.back().GPUEndTime) * 1e3);
            }
            if (out_gpu_ms) {
                CFTimeInterval t0 = committed.front().GPUStartTime;
                CFTimeInterval t1 = committed.back().GPUEndTime;
                *out_gpu_ms = (t1 > t0) ? (t1 - t0) * 1000.0 : 0.0;
            }
        }

        kv.set_seq_len(pos_offset + M);
        return true;
    }
};

InklingEngine::InklingEngine() : impl_(std::make_unique<Impl>()) {}
InklingEngine::~InklingEngine() {
    shutdown();
}

void InklingEngine::set_options(const RuntimeOptions& opts) {
    opts_ = opts;
}

uint64_t InklingEngine::kv_memory_bytes() const {
    return kv_.allocated_bytes() + dspark_.kv_memory_bytes();
}

bool InklingEngine::init(
    const std::string& model_dir,
    const std::string& dspark_gguf_path,
    const RuntimeOptions& opts,
    std::string* err
) {
    shutdown();
    opts_ = opts;

    std::string cfg_path = model_dir + "/config.json";
    if (!load_inkling_config(cfg_path, cfg_, err)) {
        return false;
    }
    if (!tokenizer_.load(model_dir + "/tokenizer.json", model_dir + "/tokenizer_config.json", err)) {
        return false;
    }
    if (!loader_.open_safetensors_dir(model_dir, err)) {
        return false;
    }
    if (!metal_.init(opts_.shaders_dir, opts_.verbose, err)) {
        return false;
    }

    const auto& shards = loader_.shards();
    impl_->shard_regions.resize(shards.size(), UINT32_MAX);
    for (size_t i = 0; i < shards.size(); ++i) {
        if (!shards[i].is_mapped || !shards[i].has_gpu_tensors) continue;
        std::string lbl = "inkling_shard_" + std::to_string(i);
        uint32_t reg = metal_.register_nocopy_region(shards[i].base, shards[i].aligned_size, lbl.c_str(), err);
        if (reg == UINT32_MAX) {
            shutdown();
            return false;
        }
        impl_->shard_regions[i] = reg;
    }

    const auto& sr = impl_->shard_regions;
    if (!resolve_mlx8(loader_, sr, "language_model.model.embed_tokens", impl_->embed_tokens, err) ||
        !resolve_dense(loader_, sr, "language_model.model.embed_norm.weight", impl_->embed_norm, err) ||
        !resolve_dense(loader_, sr, "language_model.model.message_queries", impl_->message_queries, err) ||
        !resolve_dense(loader_, sr, "language_model.model.final_input.query", impl_->final_input_query, err) ||
        !resolve_dense(loader_, sr, "language_model.model.norm.weight", impl_->final_norm, err) ||
        !resolve_mlx8(loader_, sr, "language_model.lm_head", impl_->lm_head, err)) {
        shutdown();
        return false;
    }

    impl_->phys.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    for (int32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
        PhysLayerWeights& pw = impl_->phys[L];
        pw.is_global = cfg_.is_global_physical(L);
        pw.is_core = cfg_.is_core_physical(L);
        pw.has_attn_input_query = (L >= 1);

        std::string lp = "language_model.model.layers." + std::to_string(L) + ".";
        if (pw.has_attn_input_query) {
            if (!resolve_dense(loader_, sr, lp + "attention_input.query", pw.attn_input_query, err)) {
                shutdown();
                return false;
            }
        }
        if (pw.is_global) {
            if (!resolve_dense(loader_, sr, lp + "q_input_layernorm.weight", pw.q_input_layernorm, err) ||
                !resolve_dense(loader_, sr, lp + "k_input_layernorm.weight", pw.k_input_layernorm, err) ||
                !resolve_dense(loader_, sr, lp + "v_input_layernorm.weight", pw.v_input_layernorm, err) ||
                !resolve_dense(loader_, sr, lp + "self_attn.k_sconv.static_weight", pw.k_sconv_static, err) ||
                !resolve_dense(loader_, sr, lp + "self_attn.v_sconv.static_weight", pw.v_sconv_static, err) ||
                !resolve_mlx8(loader_, sr, lp + "self_attn.k_sconv.weight_proj", pw.k_sconv_wproj, err) ||
                !resolve_mlx8(loader_, sr, lp + "self_attn.v_sconv.weight_proj", pw.v_sconv_wproj, err)) {
                shutdown();
                return false;
            }
        } else {
            if (!resolve_dense(loader_, sr, lp + "input_layernorm.weight", pw.input_layernorm, err) ||
                !resolve_dense(loader_, sr, lp + "self_attn.k_sconv.conv.weight", pw.k_sconv_static, err) ||
                !resolve_dense(loader_, sr, lp + "self_attn.v_sconv.conv.weight", pw.v_sconv_static, err)) {
                shutdown();
                return false;
            }
        }

        if (!resolve_mlx8(loader_, sr, lp + "self_attn.q_proj", pw.q_proj, err) ||
            !resolve_mlx8(loader_, sr, lp + "self_attn.k_proj", pw.k_proj, err) ||
            !resolve_mlx8(loader_, sr, lp + "self_attn.v_proj", pw.v_proj, err) ||
            !resolve_mlx8(loader_, sr, lp + "self_attn.r_proj", pw.r_proj, err) ||
            !resolve_mlx8(loader_, sr, lp + "self_attn.gate_proj", pw.gate_proj, err) ||
            !resolve_mlx8(loader_, sr, lp + "self_attn.o_proj", pw.o_proj, err) ||
            !resolve_mlx8(loader_, sr, lp + "self_attn.sink_proj", pw.sink_proj, err) ||
            !resolve_dense(loader_, sr, lp + "self_attn.q_scale", pw.q_scale, err) ||
            !resolve_dense(loader_, sr, lp + "self_attn.rel_scale", pw.rel_scale, err) ||
            !resolve_dense(loader_, sr, lp + "self_attn.rel_proj", pw.rel_proj, err) ||
            !resolve_dense(loader_, sr, lp + "attn_sconv.conv.weight", pw.attn_sconv, err) ||
            !resolve_dense(loader_, sr, lp + "post_attention_layernorm.weight", pw.post_attn_layernorm, err) ||
            !resolve_dense(loader_, sr, lp + "mlp_input.query", pw.mlp_input_query, err) ||
            !resolve_dense(loader_, sr, lp + "mlp.gate_weight", pw.mlp_gate_weight, err) ||
            !resolve_dense(loader_, sr, lp + "mlp.e_score_correction_bias", pw.mlp_e_bias, err) ||
            !resolve_dense(loader_, sr, lp + "mlp_sconv.conv.weight", pw.mlp_sconv, err)) {
            shutdown();
            return false;
        }

        const TensorInfo* gw = loader_.find(lp + "mlp.switch_mlp.gate_proj.weight");
        const TensorInfo* gs = loader_.find(lp + "mlp.switch_mlp.gate_proj.scales");
        const TensorInfo* uw = loader_.find(lp + "mlp.switch_mlp.up_proj.weight");
        const TensorInfo* us = loader_.find(lp + "mlp.switch_mlp.up_proj.scales");
        const TensorInfo* dw = loader_.find(lp + "mlp.switch_mlp.down_proj.weight");
        const TensorInfo* ds = loader_.find(lp + "mlp.switch_mlp.down_proj.scales");
        if (!gw || !gs || !uw || !us || !dw || !ds) {
            if (err) *err = "Missing MoE switch_mlp weights at layer " + std::to_string(L);
            shutdown();
            return false;
        }
        pw.moe.is_mxfp8 = (gw->quant_mode == TensorQuantMode::MXFP8);
        pw.moe.gw_reg = sr[gw->shard_idx]; pw.moe.gw_off = gw->byte_offset;
        pw.moe.gs_reg = sr[gs->shard_idx]; pw.moe.gs_off = gs->byte_offset;
        pw.moe.uw_reg = sr[uw->shard_idx]; pw.moe.uw_off = uw->byte_offset;
        pw.moe.us_reg = sr[us->shard_idx]; pw.moe.us_off = us->byte_offset;
        pw.moe.dw_reg = sr[dw->shard_idx]; pw.moe.dw_off = dw->byte_offset;
        pw.moe.ds_reg = sr[ds->shard_idx]; pw.moe.ds_off = ds->byte_offset;

        if (!pw.moe.is_mxfp8) {
            const TensorInfo* g2 = loader_.find(lp + "mlp.switch_mlp.gate_proj.weight_scale_2");
            const TensorInfo* u2 = loader_.find(lp + "mlp.switch_mlp.up_proj.weight_scale_2");
            const TensorInfo* d2 = loader_.find(lp + "mlp.switch_mlp.down_proj.weight_scale_2");
            if (!g2 || !u2 || !d2) {
                if (err) *err = "Missing NVFP4 weight_scale_2 at layer " + std::to_string(L);
                shutdown();
                return false;
            }
            pw.moe.gws2_reg = sr[g2->shard_idx]; pw.moe.gws2_off = g2->byte_offset;
            pw.moe.uws2_reg = sr[u2->shard_idx]; pw.moe.uws2_off = u2->byte_offset;
            pw.moe.dws2_reg = sr[d2->shard_idx]; pw.moe.dws2_off = d2->byte_offset;
        }

        if (pw.is_core) {
            const char* cnames[4] = {"attn", "k", "v", "mlp"};
            for (int c = 0; c < 4; ++c) {
                std::string cp = lp + "controllers." + cnames[c] + ".";
                if (!resolve_dense(loader_, sr, cp + "down_weight", pw.ctrl_down[c], err) ||
                    !resolve_dense(loader_, sr, cp + "forget_weight", pw.ctrl_forget[c], err) ||
                    !resolve_dense(loader_, sr, cp + "gain_weight", pw.ctrl_gain[c], err)) {
                    shutdown();
                    return false;
                }
            }
        }
    }

    impl_->visit_to_phys = cfg_.layer_indices();
    impl_->load_dec_tuning();
    if (!impl_->a4_selfcheck(metal_)) {
        // 4-byte-aligned vector loads returned wrong bytes on this GPU/driver: use the legacy load path.
        std::fprintf(stderr, "[inkling] warning: A4 load self-check failed; using legacy decode kernels\n");
        for (uint32_t m = 0; m <= 8; ++m) { impl_->dec_proj_f[m] = 0; impl_->dec_lm_f[m] = 0; impl_->dec_o_f[m] = 0; }
        impl_->moe_v = 0;
    }
    // Decode latency kernels (spec §6.4) need 1024 / 576 (AttnRes generic / burst), 288 (wide ctrl_down) threads per TG.
    {
        std::vector<std::pair<std::string, NSUInteger>> need = {
            {"dec_attn_res_1k_f32", 1024}, {"dec_attn_res_norm_1k_f32", 1024}, {"dec_attn_res_qkvnorm_1k_f32", 1024},
            {"dec_rmsnorm_f32", 256}, {"dec_ctrl_apply_f32", 128},
            {"dec_ctrl_down_w2_f32", 288}, {"dec_ctrl_down_w4_f32", 288}, {"dec_ctrl_down_w8_f32", 288},
        };
        for (int ns = 1; ns <= 5; ++ns) {
            const std::string s = std::to_string(ns);
            for (const char* k : {"dec_attn_res_1k_q1_s", "dec_attn_res_1k_q3_s", "dec_attn_res_norm_1k_s",
                                  "dec_attn_res_qkvnorm_1k_s"}) {
                need.push_back({std::string(k) + s + "_f32", 576});
            }
        }
        for (const auto& n : need) {
            if (!metal_.has_pipeline(n.first) || metal_.pipeline(n.first).maxTotalThreadsPerThreadgroup < n.second) {
                if (err) *err = "Decode kernel " + n.first + " missing or limited below " +
                                std::to_string(n.second) + " threads per threadgroup";
                shutdown();
                return false;
            }
        }
    }
    // Fused decode levels (spec §6.6) run 576 threads (route_plan_rms: 256); a pipeline that is missing or limited
    // below that turns its fusion off (the unfused kernels compute the same bits).
    {
        auto ok576 = [&](const std::string& n, NSUInteger t) {
            return metal_.has_pipeline(n) && metal_.pipeline(n).maxTotalThreadsPerThreadgroup >= t;
        };
        for (int ns = 1; ns <= 5; ++ns) {
            const std::string s = "_s" + std::to_string(ns) + "_f32";
            if (!ok576("dec_ar_route_plan" + s, 576)) impl_->ar_route_max_m = 0;
            for (const char* r : {"w2", "w4", "w8"}) {
                if (!ok576(std::string("dec_ar_ctrl_down_") + r + s, 576) ||
                    !ok576(std::string("dec_ar_ctrl_down_xin_") + r + s, 576)) impl_->ar_ctrl_max_m = 0;
            }
        }
        for (int m = 1; m <= 8; ++m) {
            if (!ok576("dec_route_plan_rms_m" + std::to_string(m) + "_f32", 256)) impl_->rms_route_max_m = 0;
        }
        if (impl_->ar_route_max_m == 0 || impl_->ar_ctrl_max_m == 0 || impl_->rms_route_max_m == 0) {
            std::fprintf(stderr, "[inkling] note: fused decode levels limited (rms_route %u, ar_route %u, ar_ctrl %u)\n",
                         impl_->rms_route_max_m, impl_->ar_route_max_m, impl_->ar_ctrl_max_m);
        }
    }
    const KvDType kv_dt = (opts_.kv_dtype == "fp8") ? KvDType::FP8_E4M3 : KvDType::BF16;
    const uint32_t max_ctx = static_cast<uint32_t>(std::min<int32_t>(opts_.max_context, cfg_.max_position_embeddings));

    if (!kv_.init(&metal_,
                  static_cast<uint32_t>(cfg_.num_logical_layers()),
                  cfg_.logical_global_mask(),
                  static_cast<uint32_t>(cfg_.num_key_value_heads),
                  static_cast<uint32_t>(cfg_.head_dim),
                  max_ctx,
                  kv_dt,
                  true,
                  static_cast<uint32_t>(cfg_.hidden_size),
                  static_cast<uint32_t>(cfg_.num_key_value_heads * cfg_.head_dim),
                  InklingKvCache::kDefaultSwaRingCap,
                  InklingKvCache::kDefaultGlobalPageTokens,
                  err)) {
        shutdown();
        return false;
    }
    // Fused decode attention writes row m's SWA slot while rows m' < m read [pos+m'+1-W, pos): needs no aliasing,
    // and the fused K/V sconv ring writes ring_pos+0..M-1 while reading ring_pos-1..-3.
    static_assert(Impl::kDecMaxM + 3u <= InklingKvCache::kSconvRingCap, "sconv ring too small for kDecMaxM");
    if (cfg_.sliding_window_size + Impl::kDecMaxM - 1u > InklingKvCache::kDefaultSwaRingCap) {
        if (err) *err = "SWA ring capacity too small for sliding window + decode batch";
        shutdown();
        return false;
    }

    const uint32_t M_cap = Impl::kMaxChunk;
    const uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t q_dim = static_cast<uint32_t>(cfg_.num_attention_heads * cfg_.head_dim);
    const uint32_t kv_dim = static_cast<uint32_t>(cfg_.num_key_value_heads * cfg_.head_dim);
    const uint32_t r_dim = static_cast<uint32_t>(cfg_.num_attention_heads * cfg_.d_rel);
    const uint32_t inter = static_cast<uint32_t>(cfg_.intermediate_size);
    const uint32_t top_k = static_cast<uint32_t>(cfg_.num_experts_per_tok);
    const uint32_t unpadded_vocab = static_cast<uint32_t>(cfg_.unpadded_vocab_size);

    impl_->token_ids_buf = metal_.alloc_shared(M_cap * sizeof(int32_t), "ink_token_ids");
    impl_->x_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_x");
    impl_->residual_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_residual");
    impl_->prelude_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_prelude");
    for (int i = 0; i < 6; ++i) {
        impl_->block_bufs[i] = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_block");
    }
    for (int i = 0; i < 12; ++i) {
        impl_->pass_msg_bufs[i] = metal_.alloc_shared(4ULL * M_cap * D * sizeof(float), "ink_pass_msg");
    }
    impl_->attn_in_buf = metal_.alloc_shared(3ULL * M_cap * D * sizeof(float), "ink_attn_in");
    for (int i = 0; i < 3; ++i) {
        impl_->parts_ctrl_buf[i] = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_part_ctrl");
    }
    impl_->ctrl_pair_buf = metal_.alloc_shared(3ULL * M_cap * 2ULL * D * sizeof(float), "ink_ctrl_pair");
    impl_->ctrl_hidden_buf = metal_.alloc_shared(3ULL * M_cap * cfg_.loop_config.gate_rank * sizeof(float), "ink_ctrl_h");
    impl_->norm_q_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_norm_q");
    impl_->norm_k_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_norm_k");
    impl_->norm_v_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_norm_v");

    impl_->q_buf = metal_.alloc_shared(M_cap * q_dim * sizeof(float), "ink_q");
    impl_->r_buf = metal_.alloc_shared(M_cap * r_dim * sizeof(float), "ink_r");
    impl_->attn_gate_buf = metal_.alloc_shared(M_cap * q_dim * sizeof(float), "ink_attn_gate");
    impl_->sink_buf = metal_.alloc_shared(M_cap * cfg_.num_attention_heads * sizeof(float), "ink_sink");
    impl_->k_raw_buf = metal_.alloc_shared(M_cap * kv_dim * sizeof(float), "ink_k_raw");
    impl_->v_raw_buf = metal_.alloc_shared(M_cap * kv_dim * sizeof(float), "ink_v_raw");
    impl_->dyn_k_buf = metal_.alloc_shared(M_cap * cfg_.num_key_value_heads * 4ULL * sizeof(float), "ink_dyn_k");
    impl_->dyn_v_buf = metal_.alloc_shared(M_cap * cfg_.num_key_value_heads * 4ULL * sizeof(float), "ink_dyn_v");
    impl_->k_buf = metal_.alloc_shared(M_cap * kv_dim * sizeof(float), "ink_k");
    impl_->v_buf = metal_.alloc_shared(M_cap * kv_dim * sizeof(float), "ink_v");

    impl_->split_m_buf = metal_.alloc_shared(cfg_.num_attention_heads * 512ULL * sizeof(float), "ink_split_m");
    impl_->split_l_buf = metal_.alloc_shared(cfg_.num_attention_heads * 512ULL * sizeof(float), "ink_split_l");
    // dec_attn_fused_f32 writes/reads M*n_q*num_splits*head_dim floats (merge loads every split unconditionally).
    static_assert(Impl::kDecMaxM * InkDecAttnSplit{}.max_splits <= 512u, "split buffers sized for kDecMaxM*max_splits <= 512");
    impl_->split_o_buf = metal_.alloc_shared(cfg_.num_attention_heads * 512ULL * cfg_.head_dim * sizeof(float), "ink_split_o");
    impl_->attn_out_buf = metal_.alloc_shared(M_cap * q_dim * sizeof(float), "ink_attn_out");
    impl_->o_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_o");
    impl_->attn_sconv_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_attn_sconv");

    impl_->mlp_in_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_mlp_in");
    impl_->h_norm_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_h_norm");
    impl_->router_logits_buf = metal_.alloc_shared(M_cap * cfg_.n_routed_experts * sizeof(float), "ink_router_logits");
    impl_->top_ids_buf = metal_.alloc_shared(M_cap * top_k * sizeof(uint32_t), "ink_top_ids");
    impl_->top_weights_buf = metal_.alloc_shared(M_cap * top_k * sizeof(float), "ink_top_weights");
    impl_->expert_offsets_buf = metal_.alloc_shared(129 * sizeof(uint32_t), "ink_exp_offsets");
    impl_->work_items_buf = metal_.alloc_shared(M_cap * top_k * 8ULL, "ink_work_items");
    impl_->slot_to_work_buf = metal_.alloc_shared(M_cap * top_k * sizeof(uint32_t), "ink_slot_to_work");
    impl_->active_experts_buf = metal_.alloc_shared(cfg_.n_routed_experts * sizeof(uint32_t), "ink_active_exp");
    impl_->mma_tiles_buf = metal_.alloc_shared(1024ULL * 4ULL * sizeof(uint32_t), "ink_mma_tiles");
    impl_->indirect_args_buf = metal_.alloc_shared(12 * sizeof(uint32_t), "ink_indirect_args");
    impl_->moe_groups_buf = metal_.alloc_shared(4ULL * 64ULL * 40ULL, "ink_moe_groups");
    if (impl_->moe_groups_buf) std::memset(impl_->moe_groups_buf.contents(), 0, 4ULL * 64ULL * 40ULL);
    impl_->moe_ctl_buf = metal_.alloc_shared(32ULL * sizeof(uint32_t), "ink_moe_ctl");
    if (impl_->moe_ctl_buf) std::memset(impl_->moe_ctl_buf.contents(), 0, 32ULL * sizeof(uint32_t));
    impl_->moe_tile_ctr_buf = metal_.alloc_shared(4096ULL * sizeof(uint32_t), "ink_moe_tile_ctr");
    if (impl_->moe_tile_ctr_buf) std::memset(impl_->moe_tile_ctr_buf.contents(), 0, 4096ULL * sizeof(uint32_t));
    impl_->route_ctr_buf = metal_.alloc_shared(16, "ink_route_ctr");
    impl_->attn_ctr_buf = metal_.alloc_shared(256 * sizeof(uint32_t), "ink_attn_ctr");
    impl_->ctrl_ctr_buf = metal_.alloc_shared(64 * sizeof(uint32_t), "ink_ctrl_ctr");
    if (impl_->ctrl_ctr_buf) std::memset(impl_->ctrl_ctr_buf.contents(), 0, 64 * sizeof(uint32_t));
    if (impl_->attn_ctr_buf) std::memset(impl_->attn_ctr_buf.contents(), 0, 256 * sizeof(uint32_t));
    if (impl_->route_ctr_buf) std::memset(impl_->route_ctr_buf.contents(), 0, 16);
    impl_->moe_act_buf = metal_.alloc_shared(M_cap * top_k * inter * sizeof(float), "ink_moe_act");
    impl_->moe_exp_out_buf = metal_.alloc_shared(M_cap * top_k * D * sizeof(float), "ink_moe_exp_out");
    impl_->mlp_raw_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_mlp_raw");
    impl_->mlp_sconv_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_mlp_sconv");

    impl_->h_final_buf = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_h_final");
    impl_->logits_buf = metal_.alloc_shared(8ULL * unpadded_vocab * sizeof(float), "ink_logits");
    impl_->argmax_vals_buf = metal_.alloc_shared(8 * 256 * sizeof(float), "ink_argmax_v");
    impl_->argmax_idxs_buf = metal_.alloc_shared(8 * 256 * sizeof(int32_t), "ink_argmax_i");
    if (std::getenv("INK_POISON_X") != nullptr) {
        impl_->poison_x_buf = metal_.alloc_shared(8ULL * D * sizeof(float), "ink_poison_x");
        if (impl_->poison_x_buf) {
            float* px = static_cast<float*>(impl_->poison_x_buf.contents());
            for (uint64_t i = 0; i < 8ULL * D; ++i) px[i] = std::numeric_limits<float>::quiet_NaN();
        }
    }
    impl_->out_tokens_buf = metal_.alloc_shared(8 * sizeof(int32_t), "ink_out_tokens");

    for (int t = 0; t < 4; ++t) {
        impl_->tap_bufs[t] = metal_.alloc_shared(M_cap * D * sizeof(float), "ink_tap");
        impl_->pending_tap_bufs[t] = metal_.alloc_shared(8ULL * D * sizeof(float), "ink_pending_tap");
    }

    if (!impl_->x_buf || !impl_->logits_buf || !impl_->tap_bufs[3]) {
        if (err) *err = "Failed to allocate target scratch MetalBuffers";
        shutdown();
        return false;
    }

    if (!dspark_gguf_path.empty()) {
        std::string g_err;
        if (loader_.open_dspark_gguf(dspark_gguf_path, &g_err)) {
            const auto& gr = loader_.gguf_shard();
            impl_->gguf_region = metal_.register_nocopy_region(gr.base, gr.aligned_size, "dspark_gguf", err);
            if (impl_->gguf_region == UINT32_MAX) {
                shutdown();
                return false;
            }
            if (!dspark_.init(&metal_, cfg_, loader_, impl_->gguf_region, impl_->shard_regions,
                               max_ctx, kv_dt, err)) {
                shutdown();
                return false;
            }
        } else if (opts_.verbose) {
            fprintf(stderr, "[inkling] DSpark GGUF not loaded (%s); running raw target decode.\n", g_err.c_str());
        }
    }

    initialized_ = true;
    return true;
}

void InklingEngine::shutdown() {
    dspark_.shutdown();
    kv_.shutdown();
    metal_.shutdown();
    loader_.close();
    impl_ = std::make_unique<Impl>();
    initialized_ = false;
}

void InklingEngine::reset() {
    kv_.reset();
    dspark_.reset();
    scheduler_.reset();
}

bool InklingEngine::prefill(
    const std::vector<int32_t>& tokens,
    GenerationStats& stats,
    std::string* err
) {
    if (!initialized_) {
        if (err) *err = "InklingEngine not initialized";
        return false;
    }
    if (tokens.empty()) {
        return true;
    }

    auto t0 = std::chrono::steady_clock::now();
    const uint32_t total = static_cast<uint32_t>(tokens.size());
    const bool use_dspark = opts_.dspark_enabled && dspark_.is_initialized();

    for (uint32_t start = 0; start < total; start += Impl::kMaxChunk) {
        uint32_t M = std::min<uint32_t>(Impl::kMaxChunk, total - start);
        bool is_last = (start + M == total);
        double gpu_ms = 0.0;
        StageTimings* psp = (opts_.gpu_timings && start == 0 && std::getenv("INK_PROFILE_PREFILL") != nullptr)
            ? &stats.stages : nullptr;
        if (!impl_->run_forward(cfg_, metal_, kv_, tokens.data() + start, M, kv_.seq_len(),
                                use_dspark, is_last, true, opts_.temperature, psp, &gpu_ms, err)) {
            return false;
        }
        stats.stages.total_gpu_ms += gpu_ms;
        if (use_dspark) {
            if (!dspark_.update_context(impl_->tap_bufs[0].mtl_buffer(),
                                         impl_->tap_bufs[1].mtl_buffer(),
                                         impl_->tap_bufs[2].mtl_buffer(),
                                         impl_->tap_bufs[3].mtl_buffer(),
                                         M, start, err)) {
                return false;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.prompt_tokens = static_cast<int32_t>(total);
    stats.prefill_ms = ms;
    stats.prefill_tok_per_s = (ms > 0.0) ? (static_cast<double>(total) * 1000.0 / ms) : 0.0;
    return true;
}

bool InklingEngine::profile_forward(const std::vector<int32_t>& prompt, int32_t iters, std::string* err) {
    if (!initialized_) {
        if (err) *err = "InklingEngine not initialized";
        return false;
    }
    reset();
    GenerationStats st;
    const bool use_dspark = opts_.dspark_enabled && dspark_.is_initialized();
    if (!prefill(prompt, st, err)) return false;
    const uint32_t base = kv_.seq_len();
    int32_t toks[8];
    for (int i = 0; i < 8; ++i) toks[i] = prompt[static_cast<size_t>(i) % prompt.size()];
    iters = std::max(1, iters);
    printf("[profile] ctx=%u iters=%d\n", base, iters);
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t M = 1; M <= 8; ++M) {
            double best_gpu = 1e30, sum_gpu = 0.0, sum_wall = 0.0;
            for (int it = 0; it < iters; ++it) {
                double gpu_ms = 0.0;
                auto t0 = std::chrono::steady_clock::now();
                if (!impl_->run_forward(cfg_, metal_, kv_, toks, M, base, use_dspark, true, M == 1,
                                        0.0f, nullptr, &gpu_ms, err)) {
                    return false;
                }
                auto t1 = std::chrono::steady_clock::now();
                kv_.set_seq_len(base);
                best_gpu = std::min(best_gpu, gpu_ms);
                sum_gpu += gpu_ms;
                sum_wall += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            if (pass == 1 && std::getenv("INK_DEBUG_MOE_CTL") && impl_->moe_ctl_buf) {
                const uint32_t* c = static_cast<const uint32_t*>(impl_->moe_ctl_buf.contents());
                printf("[profile]   last-visit buckets n=1:%u n=2:%u n=3-4:%u n=5-8:%u distinct=%u\n", c[1], c[4], c[7], c[10], c[24]);
            }
            if (pass == 1) {
                printf("[profile] forward M=%u  gpu_avg=%.3f ms  gpu_min=%.3f ms  wall_avg=%.3f ms  (%.3f ms/row)\n",
                       M, sum_gpu / iters, best_gpu, sum_wall / iters, sum_gpu / iters / M);
                if (opts_.gpu_timings) {
                    StageTimings stt{};
                    double g = 0.0;
                    if (!impl_->run_forward(cfg_, metal_, kv_, toks, M, base, use_dspark, true, M == 1,
                                            0.0f, &stt, &g, err)) {
                        return false;
                    }
                    kv_.set_seq_len(base);
                    printf("[profile]   stages: proj=%.2f core=%.2f o=%.2f attn_other=%.2f attn_res=%.2f ctrl=%.2f route=%.2f experts=%.2f lm=%.2f (gpu=%.2f)\n",
                           stt.attn_proj_ms, stt.attn_core_ms, stt.attn_o_ms, stt.attn_ms + stt.sconv_ms,
                           stt.attn_res_ms, stt.loop_ctrl_ms, stt.moe_route_ms, stt.moe_ms, stt.lm_head_ms, g);
                }
            }
        }
    }
    if (use_dspark) {
        uint64_t rng = 1;
        int32_t last_rounds = 0;
        double sum_gpu = 0.0, sum_wall = 0.0;
        for (int it = 0; it < iters + 2; ++it) {
            DSparkDraftResult dr{};
            auto t0 = std::chrono::steady_clock::now();
            if (!dspark_.draft_step(toks[0], nil, nil, nil, nil, 0, 0, 7, 0.0f, rng, dr, err)) return false;
            auto t1 = std::chrono::steady_clock::now();
            last_rounds = dr.markov_rounds;
            if (it >= 2) {
                sum_gpu += dr.gpu_ms;
                sum_wall += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }
        printf("[profile] dspark draft(7)  gpu_avg=%.3f ms  wall_avg=%.3f ms  markov_rounds(last)=%d\n", sum_gpu / iters, sum_wall / iters, last_rounds);
    }
    return true;
}

bool InklingEngine::profile_moe(int32_t iters, const std::string& variant, std::string* err) {
    if (!initialized_) {
        if (err) *err = "InklingEngine not initialized";
        return false;
    }
    const uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t inter = static_cast<uint32_t>(cfg_.intermediate_size);
    const uint32_t top_k = static_cast<uint32_t>(cfg_.num_experts_per_tok);
    const uint32_t n_exp = static_cast<uint32_t>(cfg_.n_routed_experts);
    const uint32_t n_visits = static_cast<uint32_t>(impl_->visit_to_phys.size());
    struct Grp { uint32_t e, n, slot[8]; };
    MetalBuffer groups = metal_.alloc_shared(n_visits * 64ULL * sizeof(Grp), "prof_groups");
    MetalBuffer weights = metal_.alloc_shared(n_visits * 64ULL * sizeof(float), "prof_w");
    // Fill h_norm with something finite
    float* h = static_cast<float*>(impl_->h_norm_buf.contents());
    for (uint32_t i = 0; i < 8 * D; ++i) h[i] = 0.01f * static_cast<float>((i * 2654435761u) % 1000u) / 1000.0f;
    uint64_t rng = 12345;
    auto rnd = [&]() { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<uint32_t>(rng >> 33); };
    printf("[profile-moe] variant='%s'\n", variant.c_str());
    const uint32_t save_rows[4] = {impl_->moe_gu_rows_nv, impl_->moe_gu_rows_mx, impl_->moe_dn_rows_nv, impl_->moe_dn_rows_mx};
    std::string nv_var = variant, mx_var = variant;
    const uint32_t nv_threads = 32 * impl_->moe_gu_sg, mx_threads = 32 * impl_->moe_gu_sg;
    const uint32_t max_m = 8u;
    for (uint32_t M = 1; M <= max_m; ++M) {
        double total_bytes = 0.0;
        Grp* g = static_cast<Grp*>(groups.contents());
        float* w = static_cast<float*>(weights.contents());
        std::vector<uint32_t> n_unique(n_visits);
        for (uint32_t v = 0; v < n_visits; ++v) {
            std::vector<uint32_t> ids(M * top_k);
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t k = 0; k < top_k; ++k) {
                    uint32_t e;
                    bool dup;
                    do {
                        e = rnd() % n_exp;
                        dup = false;
                        for (uint32_t j = 0; j < k; ++j) dup |= (ids[t * top_k + j] == e);
                    } while (dup);
                    ids[t * top_k + k] = e;
                    w[v * 64 + t * top_k + k] = 1.0f;
                }
            }
            uint32_t nu = 0;
            for (uint32_t s = 0; s < M * top_k; ++s) {
                bool first = true;
                for (uint32_t j = 0; j < s; ++j) first &= (ids[j] != ids[s]);
                if (!first) continue;
                Grp& gr = g[v * 64 + nu];
                gr.e = ids[s];
                gr.n = 0;
                for (uint32_t j = s; j < M * top_k; ++j) if (ids[j] == ids[s]) gr.slot[gr.n++] = j;
                nu++;
            }
            for (uint32_t u = nu; u < 64; ++u) g[v * 64 + u].n = 0;
            n_unique[v] = nu;
            const bool mx = impl_->phys[impl_->visit_to_phys[v]].moe.is_mxfp8;
            total_bytes += nu * (mx ? (3.0 * D * inter + 3.0 * D * inter / 32.0) : (1.5 * D * inter + 3.0 * D * inter / 16.0));
        }
        double best = 1e30;
        for (int it = 0; it < iters; ++it) {
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [metal_.queue() commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                const std::string tnum = "_t" + std::to_string(Impl::dec_bucket(M));
                const std::string tsuf = tnum + nv_var + "_f32";
                const std::string msuf = tnum + mx_var + "_f32";
                for (uint32_t v = 0; v < n_visits; ++v) {
                    const PhysLayerWeights& pw = impl_->phys[impl_->visit_to_phys[v]];
                    InkMoeParams mp{};
                    mp.gate_w_off = pw.moe.gw_off; mp.gate_s_off = pw.moe.gs_off; mp.gate_ws2_off = pw.moe.gws2_off;
                    mp.up_w_off = pw.moe.uw_off; mp.up_s_off = pw.moe.us_off; mp.up_ws2_off = pw.moe.uws2_off;
                    mp.down_w_off = pw.moe.dw_off; mp.down_s_off = pw.moe.ds_off; mp.down_ws2_off = pw.moe.dws2_off;
                    mp.hidden_dim = D; mp.inter_dim = inter; mp.num_experts = n_exp; mp.top_k = top_k; mp.M = M;
                    mp.gate_softcap = cfg_.mlp_gate_softcap; mp.up_softcap = cfg_.mlp_up_softcap; mp.route_scale = cfg_.route_scale;
                    const NSUInteger goff = v * 64ULL * sizeof(Grp);
                    const NSUInteger woff = v * 64ULL * sizeof(float);
                    const uint32_t gy = M * top_k;
                    if (!pw.moe.is_mxfp8) {
                        [enc setComputePipelineState:metal_.pipeline("dec_moe_nvfp4_gate_up" + tsuf)];
                        [enc setBuffer:impl_->h_norm_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:groups.mtl_buffer() offset:goff atIndex:1];
                        [enc setBuffer:metal_.region_buffer(pw.moe.gw_reg) offset:0 atIndex:2];
                        [enc setBuffer:metal_.region_buffer(pw.moe.gs_reg) offset:0 atIndex:3];
                        [enc setBuffer:metal_.region_buffer(pw.moe.gws2_reg) offset:0 atIndex:4];
                        [enc setBuffer:metal_.region_buffer(pw.moe.uw_reg) offset:0 atIndex:5];
                        [enc setBuffer:metal_.region_buffer(pw.moe.us_reg) offset:0 atIndex:6];
                        [enc setBuffer:metal_.region_buffer(pw.moe.uws2_reg) offset:0 atIndex:7];
                        [enc setBuffer:impl_->moe_act_buf.mtl_buffer() offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(impl_->moe_gu_tgx(false, inter, false), gy, 1) threadsPerThreadgroup:MTLSizeMake(nv_threads, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:metal_.pipeline("dec_moe_nvfp4_down" + tsuf)];
                        [enc setBuffer:impl_->moe_act_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:groups.mtl_buffer() offset:goff atIndex:1];
                        [enc setBuffer:weights.mtl_buffer() offset:woff atIndex:2];
                        [enc setBuffer:metal_.region_buffer(pw.moe.dw_reg) offset:0 atIndex:3];
                        [enc setBuffer:metal_.region_buffer(pw.moe.ds_reg) offset:0 atIndex:4];
                        [enc setBuffer:metal_.region_buffer(pw.moe.dws2_reg) offset:0 atIndex:5];
                        [enc setBuffer:impl_->moe_exp_out_buf.mtl_buffer() offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(impl_->moe_dn_tgx(false, D), gy, 1) threadsPerThreadgroup:MTLSizeMake(nv_threads, 1, 1)];
                    } else {
                        [enc setComputePipelineState:metal_.pipeline("dec_moe_mxfp8_gate_up" + msuf)];
                        [enc setBuffer:impl_->h_norm_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:groups.mtl_buffer() offset:goff atIndex:1];
                        [enc setBuffer:metal_.region_buffer(pw.moe.gw_reg) offset:0 atIndex:2];
                        [enc setBuffer:metal_.region_buffer(pw.moe.gs_reg) offset:0 atIndex:3];
                        [enc setBuffer:metal_.region_buffer(pw.moe.uw_reg) offset:0 atIndex:4];
                        [enc setBuffer:metal_.region_buffer(pw.moe.us_reg) offset:0 atIndex:5];
                        [enc setBuffer:impl_->moe_act_buf.mtl_buffer() offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(impl_->moe_gu_tgx(true, inter, false), gy, 1) threadsPerThreadgroup:MTLSizeMake(mx_threads, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:metal_.pipeline("dec_moe_mxfp8_down" + msuf)];
                        [enc setBuffer:impl_->moe_act_buf.mtl_buffer() offset:0 atIndex:0];
                        [enc setBuffer:groups.mtl_buffer() offset:goff atIndex:1];
                        [enc setBuffer:weights.mtl_buffer() offset:woff atIndex:2];
                        [enc setBuffer:metal_.region_buffer(pw.moe.dw_reg) offset:0 atIndex:3];
                        [enc setBuffer:metal_.region_buffer(pw.moe.ds_reg) offset:0 atIndex:4];
                        [enc setBuffer:impl_->moe_exp_out_buf.mtl_buffer() offset:0 atIndex:5];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(impl_->moe_dn_tgx(true, D), gy, 1) threadsPerThreadgroup:MTLSizeMake(mx_threads, 1, 1)];
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                double ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
                best = std::min(best, ms);
            }
        }
        printf("[profile-moe] M=%u  experts=%.3f ms  bytes=%.2f GB  %.1f GB/s\n", M, best, total_bytes / 1e9,
               total_bytes / 1e9 / (best / 1000.0));
    }
    impl_->moe_gu_rows_nv = save_rows[0]; impl_->moe_gu_rows_mx = save_rows[1];
    impl_->moe_dn_rows_nv = save_rows[2]; impl_->moe_dn_rows_mx = save_rows[3];
    return true;
}

bool InklingEngine::generate(
    const std::vector<int32_t>& prompt_tokens,
    int32_t max_new_tokens,
    const std::function<bool(int32_t)>& on_token,
    GenerationStats& stats,
    std::string* err
) {
    if (!initialized_) {
        if (err) *err = "InklingEngine not initialized";
        return false;
    }
    if (prompt_tokens.empty() || max_new_tokens <= 0) {
        return true;
    }

    stats = GenerationStats{};
    const bool use_dspark = opts_.dspark_enabled && dspark_.is_initialized();
    stats.dspark_active = use_dspark;

    if (!prefill(prompt_tokens, stats, err)) {
        return false;
    }

    uint64_t rng = opts_.seed;
    const bool dbg_top2 = std::getenv("INK_DEBUG_TOP2") != nullptr;
    // Re-baseline validation (spec §6.4), raw decode only (--dspark off):
    //  INK_DEBUG_TOPK=<file>: per sampled row, append "pos id:logit ..." for the 32 largest logits;
    //  INK_FORCE_TOKENS=<file>: teacher forcing - the n-th generated token is replaced by the n-th id
    //    of the file (one per line), so two builds can be compared position by position on one context.
    FILE* dbg_topk = std::getenv("INK_DEBUG_TOPK") ? std::fopen(std::getenv("INK_DEBUG_TOPK"), "w") : nullptr;
    std::vector<int32_t> forced_toks;
    if (const char* fp = std::getenv("INK_FORCE_TOKENS")) {
        if (FILE* f = std::fopen(fp, "r")) {
            int v = 0;
            while (std::fscanf(f, "%d", &v) == 1) forced_toks.push_back(v);
            std::fclose(f);
        }
    }
    size_t forced_i = 0;
    struct TopkCloser { FILE* f; ~TopkCloser() { if (f) std::fclose(f); } } topk_closer{dbg_topk};
    auto sample_row = [&](uint32_t row_idx) -> int32_t {
        if (dbg_topk) {
            const float* row = static_cast<const float*>(impl_->logits_buf.contents()) +
                               static_cast<size_t>(row_idx) * cfg_.unpadded_vocab_size;
            std::vector<int32_t> idx(static_cast<size_t>(cfg_.unpadded_vocab_size));
            for (int32_t i = 0; i < cfg_.unpadded_vocab_size; ++i) idx[static_cast<size_t>(i)] = i;
            std::partial_sort(idx.begin(), idx.begin() + 32, idx.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
            std::fprintf(dbg_topk, "%u", kv_.seq_len());
            for (int k = 0; k < 32; ++k) std::fprintf(dbg_topk, " %d:%.9g", idx[k], row[idx[k]]);
            // FNV-1a of the full logit row's bits: equal hashes <=> (practically) bitwise-equal logits
            uint64_t h = 1469598103934665603ULL;
            const uint8_t* rb = reinterpret_cast<const uint8_t*>(row);
            for (size_t i = 0; i < static_cast<size_t>(cfg_.unpadded_vocab_size) * 4u; ++i) h = (h ^ rb[i]) * 1099511628211ULL;
            std::fprintf(dbg_topk, " h:%016llx\n", static_cast<unsigned long long>(h));
        }
        if (forced_i < forced_toks.size()) {
            (void)row_idx;
            return forced_toks[forced_i++];
        }
        if (dbg_top2) {
            const float* row = static_cast<const float*>(impl_->logits_buf.contents()) +
                               static_cast<size_t>(row_idx) * cfg_.unpadded_vocab_size;
            int32_t i1 = 0, i2 = -1;
            for (int32_t i = 1; i < cfg_.unpadded_vocab_size; ++i) {
                if (row[i] > row[i1]) { i2 = i1; i1 = i; }
                else if (i2 < 0 || row[i] > row[i2]) { i2 = i; }
            }
            fprintf(stderr, "[top2] pos=%u row=%u t1=%d %.6f t2=%d %.6f gap=%.6f\n", kv_.seq_len(), row_idx,
                    i1, row[i1], i2, row[i2], row[i1] - row[i2]);
        }
        if (opts_.temperature <= 0.0f) {
            return static_cast<const int32_t*>(impl_->out_tokens_buf.contents())[row_idx];
        }
        const float* row = static_cast<const float*>(impl_->logits_buf.contents()) +
                           static_cast<size_t>(row_idx) * cfg_.unpadded_vocab_size;
        return sample_logits_cpu(row, cfg_.unpadded_vocab_size, opts_.temperature, opts_.top_p, opts_.top_k, rng);
    };

    int32_t next_tok = sample_row(0);
    int32_t generated = 0;

    if (!on_token(next_tok)) {
        stats.generated_tokens = 1;
        return true;
    }
    generated = 1;
    if (generated >= max_new_tokens) {
        stats.generated_tokens = generated;
        return true;
    }

    auto dec_t0 = std::chrono::steady_clock::now();
    const uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);

    if (!use_dspark) {
        // Raw target decode (M = 1 per step)
        bool profiled_one = false;
        while (generated < max_new_tokens && static_cast<int32_t>(kv_.seq_len()) < opts_.max_context) {
            double gpu_ms = 0.0;
            StageTimings* sp = (opts_.gpu_timings && !profiled_one) ? &stats.stages : nullptr;
            if (!impl_->run_forward(cfg_, metal_, kv_, &next_tok, 1, kv_.seq_len(),
                                    false, true, true, opts_.temperature, sp, &gpu_ms, err)) {
                return false;
            }
            profiled_one = true;
            stats.stages.total_gpu_ms += gpu_ms;
            next_tok = sample_row(0);
            generated++;
            if (!on_token(next_tok)) {
                break;
            }
        }
    } else {
        // DSpark speculative decode with confidence-scheduled M* in [1..8] + exact rollback
        uint32_t pending_tokens = 0;
        uint32_t pending_ctx_off = 0;

        while (generated < max_new_tokens && static_cast<int32_t>(kv_.seq_len()) < opts_.max_context) {
            int32_t remaining = max_new_tokens - generated;
            int32_t ctx_rem = opts_.max_context - static_cast<int32_t>(kv_.seq_len());
            int32_t max_M = std::min<int32_t>(1 + std::clamp<int32_t>(opts_.dspark_max_draft, 1, 7),
                                              std::min(remaining, ctx_rem));
            max_M = std::max<int32_t>(1, max_M);

            DSparkDraftResult draft{};
            bool do_draft = (max_M > 1) && (!opts_.dspark_dynhorizon || scheduler_.should_draft());
            if (do_draft) {
                id<MTLBuffer> p0 = (pending_tokens > 0) ? impl_->pending_tap_bufs[0].mtl_buffer() : nil;
                id<MTLBuffer> p1 = (pending_tokens > 0) ? impl_->pending_tap_bufs[1].mtl_buffer() : nil;
                id<MTLBuffer> p2 = (pending_tokens > 0) ? impl_->pending_tap_bufs[2].mtl_buffer() : nil;
                id<MTLBuffer> p3 = (pending_tokens > 0) ? impl_->pending_tap_bufs[3].mtl_buffer() : nil;
                if (!dspark_.draft_step(next_tok, p0, p1, p2, p3,
                                        pending_tokens, pending_ctx_off,
                                        max_M - 1, opts_.temperature, rng, draft, err)) {
                    return false;
                }
                pending_tokens = 0;
                stats.stages.dspark_draft_ms += draft.gpu_ms;
                stats.stages.total_gpu_ms += draft.gpu_ms;
            }

            int32_t M = 1;
            if (do_draft) {
                DSparkHorizonDecision dec = scheduler_.select_horizon(
                    draft.confidences.data(), draft.num_drafts, max_M, opts_.dspark_dynhorizon);
                M = dec.horizon;
            }
            int32_t verify_toks[8];
            verify_toks[0] = next_tok;
            for (int32_t i = 0; i < M - 1; ++i) {
                verify_toks[i + 1] = draft.tokens[i];
            }

            uint32_t cur_pos = kv_.seq_len();
            double verify_ms = 0.0;
            StageTimings* sp = (opts_.gpu_timings && stats.dspark_steps == 0) ? &stats.stages : nullptr;
            if (!impl_->run_forward(cfg_, metal_, kv_, verify_toks, static_cast<uint32_t>(M),
                                    cur_pos, true, true, false, opts_.temperature, sp, &verify_ms, err)) {
                return false;
            }
            stats.stages.dspark_verify_ms += verify_ms;
            stats.stages.total_gpu_ms += verify_ms;
            // INK_DEBUG_TAPS=<file>: per verify forward, FNV-1a of each of the 4 DSpark tap buffers (M rows)
            static FILE* dbg_taps = std::getenv("INK_DEBUG_TAPS") ? std::fopen(std::getenv("INK_DEBUG_TAPS"), "w") : nullptr;
            if (dbg_taps) {
                std::fprintf(dbg_taps, "%u M=%d", cur_pos, M);
                for (int t = 0; t < 4; ++t) {
                    uint64_t h = 1469598103934665603ULL;
                    const uint8_t* tb = static_cast<const uint8_t*>(impl_->tap_bufs[t].contents());
                    for (size_t i = 0; i < static_cast<size_t>(M) * D * sizeof(float); ++i) h = (h ^ tb[i]) * 1099511628211ULL;
                    std::fprintf(dbg_taps, " %016llx", static_cast<unsigned long long>(h));
                }
                std::fprintf(dbg_taps, "\n");
                std::fflush(dbg_taps);
            }

            int32_t accepted_drafts = 0;
            int32_t bonus_tok = 0;
            bool stopped = false;

            for (int32_t i = 0; i < M - 1; ++i) {
                int32_t target_pred = sample_row(static_cast<uint32_t>(i));
                if (target_pred == verify_toks[i + 1]) {
                    accepted_drafts++;
                    generated++;
                    if (!on_token(target_pred)) {
                        stopped = true;
                        break;
                    }
                    if (generated >= max_new_tokens) {
                        stopped = true;
                        break;
                    }
                } else {
                    bonus_tok = target_pred;
                    break;
                }
            }
            if (!stopped && accepted_drafts == M - 1) {
                bonus_tok = sample_row(static_cast<uint32_t>(M - 1));
            }

            // Rollback target KV & sconv rings to exact committed length (O(1), zero copy!)
            uint32_t committed = static_cast<uint32_t>(accepted_drafts + 1);
            kv_.set_seq_len(cur_pos + committed);

            // Save committed taps [0..committed-1] for async DSpark context update
            if (pending_tokens + committed > 8) {
                if (!dspark_.update_context(impl_->pending_tap_bufs[0].mtl_buffer(),
                                            impl_->pending_tap_bufs[1].mtl_buffer(),
                                            impl_->pending_tap_bufs[2].mtl_buffer(),
                                            impl_->pending_tap_bufs[3].mtl_buffer(),
                                            pending_tokens, pending_ctx_off, err)) {
                    return false;
                }
                pending_tokens = 0;
            }
            if (pending_tokens == 0) {
                pending_ctx_off = cur_pos;
            }
            for (int t = 0; t < 4; ++t) {
                float* dst = static_cast<float*>(impl_->pending_tap_bufs[t].contents()) +
                             static_cast<size_t>(pending_tokens) * D;
                std::memcpy(dst,
                            impl_->tap_bufs[t].contents(),
                            static_cast<size_t>(committed) * D * sizeof(float));
            }
            pending_tokens += committed;

            static const bool dbg_sched = std::getenv("INK_DEBUG_SCHED") != nullptr;
            if (dbg_sched) {
                fprintf(stderr, "[sched] pos=%u draft=%d M=%d acc=%d draft_ms=%.2f verify_ms=%.2f conf=",
                        cur_pos, do_draft ? 1 : 0, M, accepted_drafts, draft.gpu_ms, verify_ms);
                for (int32_t i = 0; i < draft.num_drafts; ++i) fprintf(stderr, "%.2f ", draft.confidences[i]);
                fprintf(stderr, "\n");
            }
            if (do_draft) {
                scheduler_.observe_step(draft.gpu_ms, M, verify_ms, accepted_drafts,
                                        draft.confidences.data(), draft.num_drafts);
            } else {
                scheduler_.observe_raw_step(verify_ms);
            }

            stats.dspark_steps++;
            stats.dspark_drafted += static_cast<uint64_t>(M - 1);
            stats.dspark_accepted += static_cast<uint64_t>(accepted_drafts);
            stats.avg_horizon += static_cast<double>(M);

            if (stopped) {
                break;
            }

            generated++;
            if (!on_token(bonus_tok)) {
                break;
            }
            next_tok = bonus_tok;
        }

        if (stats.dspark_steps > 0) {
            stats.avg_horizon /= static_cast<double>(stats.dspark_steps);
            stats.mean_tokens_per_step = static_cast<double>(generated - 1) /
                                         static_cast<double>(stats.dspark_steps);
        }
        if (stats.dspark_drafted > 0) {
            stats.dspark_accept_rate = static_cast<double>(stats.dspark_accepted) /
                                       static_cast<double>(stats.dspark_drafted);
        }
    }

    auto dec_t1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(dec_t1 - dec_t0).count();
    stats.generated_tokens = generated;
    stats.decode_ms = dec_ms;
    stats.decode_tok_per_s = (dec_ms > 0.0 && generated > 1)
        ? (static_cast<double>(generated - 1) * 1000.0 / dec_ms)
        : 0.0;

    // Effective bandwidth estimate: active bytes per decode token (~2.45 GB per target step)
    constexpr double kActiveBytesPerToken = 2.45e9;
    stats.effective_bandwidth_gb_s = (stats.decode_tok_per_s * kActiveBytesPerToken) / 1e9;
    return true;
}

} // namespace inkling
