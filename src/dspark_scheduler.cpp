#include "qwen4/dspark_scheduler.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace qwen4 {

namespace {

inline float clamp_prob(float p) {
    if (!std::isfinite(p)) {
        return 0.0f;
    }
    return std::clamp(p, 1e-5f, 1.0f - 1e-5f);
}

inline float safe_sigmoid(float x) {
    if (x >= 20.0f) return 1.0f - 1e-6f;
    if (x <= -20.0f) return 1e-6f;
    return 1.0f / (1.0f + std::exp(-x));
}

inline float safe_logit(float p) {
    const float pc = clamp_prob(p);
    return std::log(pc / (1.0f - pc));
}

// Normalized concave MoE unique-expert growth factor phi(M):
//   phi(1) = 0, phi(2) = 1, phi(M) = (E(M) - E(1)) / (E(2) - E(1))
// where E(M) = N_exp * (1 - (1 - p)^M), p = 0.9 * top_k / N_exp (~10% adjacent overlap).
inline float moe_phi(const DSparkConfig& cfg, int32_t m) {
    if (m <= 1) return 0.0f;
    if (!cfg.moe_union_curve || cfg.moe_num_experts <= cfg.moe_top_k || cfg.moe_top_k <= 0) {
        return static_cast<float>(m - 1);
    }
    const double n_exp = static_cast<double>(cfg.moe_num_experts);
    const double p = std::clamp(0.9 * static_cast<double>(cfg.moe_top_k) / n_exp, 1e-4, 0.95);
    const double q = 1.0 - p;
    const double e1 = n_exp * (1.0 - q);
    const double e2 = n_exp * (1.0 - q * q);
    const double em = n_exp * (1.0 - std::pow(q, static_cast<double>(m)));
    const double denom = std::max(1e-6, e2 - e1);
    return static_cast<float>((em - e1) / denom);
}

} // namespace

DSparkScheduler::DSparkScheduler(const DSparkConfig& cfg) {
    reset(cfg);
}

void DSparkScheduler::reset(const DSparkConfig& cfg) {
    cfg_ = cfg;
    cfg_.max_horizon = std::clamp(cfg_.max_horizon, 1, kMaxSupportedHorizon);
    if (cfg_.conf_inv_temp <= 0.0f || !std::isfinite(cfg_.conf_inv_temp)) {
        cfg_.conf_inv_temp = 1.0f;
    }
    if (cfg_.timing_ema_alpha <= 0.0f || cfg_.timing_ema_alpha > 1.0f) {
        cfg_.timing_ema_alpha = 0.15f;
    }
    reset_state();
}

void DSparkScheduler::reset_state() {
    stats_ = DSparkStats{};
    t_draft_ema_ms_ = std::max(0.01f, cfg_.default_draft_ms);
    draft_obs_count_ = 0;

    verify_slope_ema_ms_ = std::max(0.0f, cfg_.default_verify_slope_ms);
    const float base = std::max(0.05f, cfg_.default_verify_base_ms);
    t_verify_ema_ms_.fill(0.0f);
    verify_obs_count_.fill(0);
    for (int32_t m = 1; m <= kMaxSupportedHorizon; ++m) {
        t_verify_ema_ms_[m] = base + moe_phi(cfg_, m) * verify_slope_ema_ms_;
        stats_.t_verify_ms[m] = t_verify_ema_ms_[m];
    }
    stats_.t_draft_ms = t_draft_ema_ms_;
    stats_.pos_accept_ema.fill(0.5f);
    stats_.pos_conf_bias.fill(0.0f);
    pos_obs_count_.fill(0);
}

float DSparkScheduler::calibrate_confidence(float raw_prob, int32_t pos_idx) const {
    if (!std::isfinite(raw_prob) || raw_prob <= 0.0f) {
        return 0.0f;
    }
    if (raw_prob >= 1.0f && cfg_.conf_inv_temp == 1.0f && cfg_.conf_bias == 0.0f &&
        (!cfg_.online_conf_calibration || pos_idx < 0 || pos_idx >= 8 || pos_obs_count_[pos_idx] == 0)) {
        return 1.0f;
    }
    const float pos_bias =
        (cfg_.online_conf_calibration && pos_idx >= 0 && pos_idx < 8) ? stats_.pos_conf_bias[pos_idx] : 0.0f;

    // Fast path when calibration is exact identity
    if (cfg_.conf_inv_temp == 1.0f && cfg_.conf_bias == 0.0f && pos_bias == 0.0f) {
        return std::clamp(raw_prob, 0.0f, 1.0f);
    }

    const float z = safe_logit(raw_prob);
    return safe_sigmoid(cfg_.conf_inv_temp * z + cfg_.conf_bias + pos_bias);
}

float DSparkScheduler::estimate_draft_ms() const {
    return t_draft_ema_ms_;
}

void DSparkScheduler::get_monotone_verify_curve(std::array<float, 9>& out, int32_t max_m) const {
    const int32_t clamped_max = std::clamp(max_m, 1, kMaxSupportedHorizon);
    out.fill(0.0f);

    // Build initial curve from observed buckets + MoE-phi interpolation for unvisited M
    int32_t last_obs_m = 0;
    float anchor_base = t_verify_ema_ms_[1];
    if (verify_obs_count_[1] == 0) {
        // Find smallest observed M and extrapolate back to M=1 using learned MoE curve
        for (int32_t m = 2; m <= clamped_max; ++m) {
            if (verify_obs_count_[m] > 0) {
                anchor_base = std::max(0.1f, t_verify_ema_ms_[m] - moe_phi(cfg_, m) * verify_slope_ema_ms_);
                break;
            }
        }
    }

    for (int32_t m = 1; m <= clamped_max; ++m) {
        if (verify_obs_count_[m] > 0) {
            out[m] = t_verify_ema_ms_[m];
            // Interpolate any gap between last_obs_m and m along phi(k)
            if (last_obs_m > 0 && m - last_obs_m > 1) {
                const float y0 = out[last_obs_m];
                const float y1 = out[m];
                const float p0 = moe_phi(cfg_, last_obs_m);
                const float p1 = moe_phi(cfg_, m);
                const float span = std::max(1e-6f, p1 - p0);
                for (int32_t k = last_obs_m + 1; k < m; ++k) {
                    const float frac = (moe_phi(cfg_, k) - p0) / span;
                    out[k] = y0 + frac * (y1 - y0);
                }
            } else if (last_obs_m == 0 && m > 1) {
                for (int32_t k = 1; k < m; ++k) {
                    out[k] = anchor_base + moe_phi(cfg_, k) * verify_slope_ema_ms_;
                }
            }
            last_obs_m = m;
        } else if (last_obs_m > 0) {
            out[m] = out[last_obs_m] + (moe_phi(cfg_, m) - moe_phi(cfg_, last_obs_m)) * verify_slope_ema_ms_;
        } else {
            out[m] = anchor_base + moe_phi(cfg_, m) * verify_slope_ema_ms_;
        }
    }

    // Enforce monotonic non-decreasing T_verify(M) so timer noise never inverts ordering
    for (int32_t m = 2; m <= clamped_max; ++m) {
        if (out[m] < out[m - 1]) {
            out[m] = out[m - 1];
        }
    }
}

float DSparkScheduler::estimate_verify_ms(int32_t horizon) const {
    const int32_t m = std::clamp(horizon, 1, kMaxSupportedHorizon);
    std::array<float, 9> curve{};
    get_monotone_verify_curve(curve, std::max(m, cfg_.max_horizon));
    return curve[m];
}

HorizonDecision DSparkScheduler::select_horizon(const float* raw_confidences,
                                                int32_t num_drafts,
                                                int32_t max_allowed_horizon) const {
    HorizonDecision decision{};

    int32_t avail_drafts = std::max(0, num_drafts);
    int32_t max_avail = std::min(cfg_.max_horizon, 1 + avail_drafts);
    if (max_allowed_horizon > 0) {
        max_avail = std::min(max_avail, max_allowed_horizon);
    }
    max_avail = std::clamp(max_avail, 1, kMaxSupportedHorizon);

    std::array<float, 9> t_verify{};
    get_monotone_verify_curve(t_verify, max_avail);
    const float t_draft = estimate_draft_ms();

    decision.est_draft_ms = t_draft;

    // Calibrate per-position probabilities and sequential survival probabilities a_k = prod_{i=1}^k c_i
    float survival = 1.0f;
    std::array<float, 9> expected_tokens{};
    expected_tokens[1] = 1.0f;

    const int32_t num_pairs = max_avail - 1;
    for (int32_t i = 0; i < num_pairs; ++i) {
        const float raw_p = (raw_confidences != nullptr) ? raw_confidences[i] : 0.0f;
        const float c = calibrate_confidence(raw_p, i);
        survival *= c;
        decision.calibrated_confidences[i] = c;
        decision.survival_probs[i] = survival;
        expected_tokens[i + 2] = expected_tokens[i + 1] + survival;
    }

    // Static horizon mode (or periodic warmup probe)
    if (!cfg_.enabled ||
        (cfg_.warmup_probe_interval > 0 && stats_.total_steps > 0 &&
         (stats_.total_steps % cfg_.warmup_probe_interval) == 0)) {
        decision.horizon = max_avail;
        decision.num_drafts_to_verify = max_avail - 1;
        decision.expected_accepted_tokens = expected_tokens[max_avail];
        decision.est_verify_ms = t_verify[max_avail];
        decision.expected_latency_per_tok_ms =
            (t_draft + t_verify[max_avail]) / std::max(1.0f, expected_tokens[max_avail]);
        return decision;
    }

    // Bayes-optimal horizon M* in [1..max_avail] minimizing:
    //   L(M) = (T_draft + T_verify(M)) / (1 + sum_{k=1}^{M-1} prod_{i=1}^k c_i)
    int32_t best_m = 1;
    float best_loss = std::numeric_limits<float>::infinity();

    for (int32_t m = 1; m <= max_avail; ++m) {
        const float denom = std::max(1.0f, expected_tokens[m]);
        const float loss = (t_draft + t_verify[m]) / denom;
        if (loss + 1e-6f < best_loss) {
            best_loss = loss;
            best_m = m;
        }
    }

    decision.horizon = best_m;
    decision.num_drafts_to_verify = best_m - 1;
    decision.expected_accepted_tokens = expected_tokens[best_m];
    decision.est_verify_ms = t_verify[best_m];
    decision.expected_latency_per_tok_ms = best_loss;
    return decision;
}

void DSparkScheduler::observe_step(float draft_ms,
                                   int32_t verified_horizon,
                                   float verify_ms,
                                   int32_t accepted_drafts,
                                   const float* raw_confidences,
                                   int32_t num_raw_confidences) {
    const int32_t m = std::clamp(verified_horizon, 1, kMaxSupportedHorizon);
    const int32_t drafts_verified = m - 1;
    const int32_t acc = std::clamp(accepted_drafts, 0, drafts_verified);

    stats_.total_steps += 1;
    stats_.total_verified_tokens += m;
    stats_.total_proposed_drafts += drafts_verified;
    stats_.total_accepted_drafts += acc;
    stats_.horizon_counts[m] += 1;

    // Update T_draft EWMA
    if (std::isfinite(draft_ms) && draft_ms > 0.0f) {
        ++draft_obs_count_;
        const float alpha = (draft_obs_count_ <= 8) ? (1.0f / static_cast<float>(draft_obs_count_))
                                                    : cfg_.timing_ema_alpha;
        t_draft_ema_ms_ = (1.0f - alpha) * t_draft_ema_ms_ + alpha * draft_ms;
        stats_.t_draft_ms = t_draft_ema_ms_;
    }

    // Update T_verify(M) EWMA and online marginal slope
    if (std::isfinite(verify_ms) && verify_ms > 0.0f) {
        ++verify_obs_count_[m];
        const int64_t cnt = verify_obs_count_[m];
        const float alpha = (cnt <= 4) ? (1.0f / static_cast<float>(cnt)) : cfg_.timing_ema_alpha;
        t_verify_ema_ms_[m] = (1.0f - alpha) * t_verify_ema_ms_[m] + alpha * verify_ms;
        stats_.t_verify_ms[m] = t_verify_ema_ms_[m];

        // Estimate marginal cost per unit MoE phi(M) from any observed pair (preferring k=1 anchor,
        // or the widest-span observed bucket k != m when M=1 has not been visited yet)
        const float phi_m = moe_phi(cfg_, m);
        int32_t ref_k = 0;
        if (m > 1 && verify_obs_count_[1] > 0) {
            ref_k = 1;
        } else {
            float best_span = 0.5f;
            for (int32_t k = 1; k <= cfg_.max_horizon; ++k) {
                if (k == m || verify_obs_count_[k] <= 0) continue;
                const float span = std::fabs(phi_m - moe_phi(cfg_, k));
                if (span > best_span) {
                    best_span = span;
                    ref_k = k;
                }
            }
        }
        if (ref_k > 0) {
            const float dphi = phi_m - moe_phi(cfg_, ref_k);
            if (std::fabs(dphi) > 1e-4f) {
                const float raw_slope = std::clamp(
                    (t_verify_ema_ms_[m] - t_verify_ema_ms_[ref_k]) / dphi,
                    0.0f,
                    3.0f * std::max(1.0f, cfg_.default_verify_slope_ms));
                verify_slope_ema_ms_ = 0.85f * verify_slope_ema_ms_ + 0.15f * raw_slope;
            }
        }
    }

    // Update per-position acceptance tracking & gentle online Platt bias calibration
    // Note: if position i < acc, draft i was accepted (y=1). If i == acc and acc < drafts_verified,
    // draft i was rejected (y=0). Positions > acc were not reached due to causal prefix rejection.
    const int32_t observed_positions = std::min(drafts_verified, acc + 1);
    for (int32_t i = 0; i < observed_positions && i < 8; ++i) {
        const float y = (i < acc) ? 1.0f : 0.0f;
        ++pos_obs_count_[i];
        const float p_alpha = (pos_obs_count_[i] <= 8) ? (1.0f / static_cast<float>(pos_obs_count_[i])) : 0.08f;
        stats_.pos_accept_ema[i] = (1.0f - p_alpha) * stats_.pos_accept_ema[i] + p_alpha * y;

        if (cfg_.online_conf_calibration && raw_confidences != nullptr && i < num_raw_confidences) {
            const float pred = calibrate_confidence(raw_confidences[i], i);
            if (pred > 0.0f && pred < 1.0f) {
                // Fast warmup over first 8 position observations, decaying to steady-state conf_cal_lr
                const float eff_lr = (pos_obs_count_[i] <= 8)
                    ? std::max(cfg_.conf_cal_lr, 0.25f / static_cast<float>(pos_obs_count_[i]))
                    : cfg_.conf_cal_lr;
                // Gradient step on BCE loss wrt bias: dL/dbias = pred - y
                const float new_bias = stats_.pos_conf_bias[i] - eff_lr * (pred - y);
                stats_.pos_conf_bias[i] = std::clamp(new_bias, -2.5f, 2.5f);
            }
        }
    }
}

} // namespace qwen4
