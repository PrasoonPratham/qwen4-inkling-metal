#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

// Configuration for DSpark / DynHorizon confidence-scheduled verification.
// Reusable across both DFlash2 (max_horizon = 8) and MTP (max_horizon = K + 1).
struct DSparkConfig {
    bool enabled = true;                 // If false, always selects max available horizon
    int32_t max_horizon = 8;             // Maximum verify batch M (1 anchor + up to 7 drafts)

    // Temperature calibration for raw draft probabilities p_i in (0, 1]:
    //   c_i = sigmoid(conf_inv_temp * logit(p_i) + conf_bias)
    float conf_inv_temp = 1.0f;          // 1.0 = identity in logit space
    float conf_bias = 0.0f;
    bool online_conf_calibration = true; // Gently adjust per-position logit bias from observed accepts
    float conf_cal_lr = 0.03f;           // Online bias learning rate (clamped safely)

    // Online timing EWMAs (milliseconds) calibrated on Apple M4 Max Qwen4-35B-A3B BF16
    float default_draft_ms = 5.0f;       // Initial T_draft prior (overridden once observed)
    float default_verify_base_ms = 20.4f;// Initial T_verify(1) prior before first measurement
    float default_verify_slope_ms = 4.0f;// Initial M=1->2 marginal cost (MoE unique-expert union)
    float timing_ema_alpha = 0.15f;      // Steady-state EWMA smoothing factor

    // MoE expert-union verify scaling model: T_verify(M) grows concavely with E_unique(M)
    // (~8 -> ~35 -> ~53 unique active experts across M=1..8 for 256-expert top-8 MoE).
    bool moe_union_curve = true;
    int32_t moe_num_experts = 256;
    int32_t moe_top_k = 8;

    // Exploration: occasionally probe full horizon during early warmup so T_verify(M)
    // stays grounded across M values, without hurting steady-state throughput.
    int32_t warmup_probe_interval = 0;   // 0 = disabled (pure Bayes-optimal), >0 = every N steps
};

struct HorizonDecision {
    int32_t horizon = 1;                 // Chosen M* in [1, max_avail] (1 anchor + M*-1 drafts)
    int32_t num_drafts_to_verify = 0;    // M* - 1
    float expected_accepted_tokens = 1.0f;// 1 + sum_{k=1}^{M*-1} prod_{i=1}^k c_i
    float expected_latency_per_tok_ms = 0.0f; // L(M*)
    float est_draft_ms = 0.0f;
    float est_verify_ms = 0.0f;
    std::array<float, 8> calibrated_confidences{}; // c_1..c_{M-1} at indices 0..M-2
    std::array<float, 8> survival_probs{};         // a_k = prod_{i=1}^k c_i at indices 0..M-2
};

struct DSparkStats {
    int64_t total_steps = 0;
    int64_t total_verified_tokens = 0;
    int64_t total_accepted_drafts = 0;
    int64_t total_proposed_drafts = 0;

    float t_draft_ms = 0.0f;
    std::array<float, 9> t_verify_ms{};        // indexed 1..8
    std::array<int64_t, 9> horizon_counts{};   // indexed 1..8
    std::array<float, 8> pos_accept_ema{};     // empirical acceptance rate at draft pos 0..7
    std::array<float, 8> pos_conf_bias{};      // learned per-position logit bias

    double mean_horizon() const {
        if (total_steps <= 0) return 1.0;
        double sum = 0.0;
        for (int m = 1; m <= 8; ++m) {
            sum += static_cast<double>(m) * static_cast<double>(horizon_counts[m]);
        }
        return sum / static_cast<double>(total_steps);
    }

    double empirical_accept_rate() const {
        if (total_proposed_drafts <= 0) return 0.0;
        return static_cast<double>(total_accepted_drafts) / static_cast<double>(total_proposed_drafts);
    }
};

// Bayes-optimal confidence-scheduled verification horizon selector (DSpark / DynHorizon).
// Chooses M* in [1..M_avail] minimizing:
//   L(M) = (T_draft + T_verify(M)) / (1 + sum_{k=1}^{M-1} prod_{i=1}^k c_i)
class DSparkScheduler {
public:
    static constexpr int32_t kMaxSupportedHorizon = 8;

    explicit DSparkScheduler(const DSparkConfig& cfg = DSparkConfig{});

    void reset(const DSparkConfig& cfg);
    void reset_state(); // Preserves config, resets online stats/timings

    const DSparkConfig& config() const { return cfg_; }
    const DSparkStats& stats() const { return stats_; }

    // Calibrate a raw draft probability p in [0, 1] at draft position pos_idx (0-based: 0 -> c_1).
    float calibrate_confidence(float raw_prob, int32_t pos_idx) const;

    // Select Bayes-optimal M* in [1, max_avail] given raw per-draft probabilities [0..num_drafts-1].
    // max_allowed_horizon (if > 0) caps M* (e.g., remaining generation budget).
    HorizonDecision select_horizon(const float* raw_confidences,
                                   int32_t num_drafts,
                                   int32_t max_allowed_horizon = 0) const;

    HorizonDecision select_horizon(const std::vector<float>& raw_confidences,
                                   int32_t max_allowed_horizon = 0) const {
        return select_horizon(
            raw_confidences.empty() ? nullptr : raw_confidences.data(),
            static_cast<int32_t>(raw_confidences.size()),
            max_allowed_horizon);
    }

    // Record observed draft time, verified horizon M, target verify time, and accepted draft count.
    // Updates T_draft, T_verify(M) online EWMAs and (optionally) per-position confidence calibration.
    void observe_step(float draft_ms,
                      int32_t verified_horizon,
                      float verify_ms,
                      int32_t accepted_drafts,
                      const float* raw_confidences = nullptr,
                      int32_t num_raw_confidences = 0);

    // Estimate T_verify(M) in ms (monotonically non-decreasing across M in [1..max_horizon]).
    float estimate_verify_ms(int32_t horizon) const;
    float estimate_draft_ms() const;

    // Fill monotonically smoothed T_verify(1..max_m) array into out[1..max_m].
    void get_monotone_verify_curve(std::array<float, 9>& out, int32_t max_m) const;

private:
    DSparkConfig cfg_{};
    DSparkStats stats_{};

    float t_draft_ema_ms_ = 5.0f;
    int64_t draft_obs_count_ = 0;

    std::array<float, 9> t_verify_ema_ms_{};   // indexed 1..8
    std::array<int64_t, 9> verify_obs_count_{}; // indexed 1..8
    float verify_slope_ema_ms_ = 4.0f;

    std::array<int64_t, 8> pos_obs_count_{};
};

} // namespace qwen4
