// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh
//
// DynamicVerifyGuard: Clean-Room Zero-Opt-In Adaptive Speculative Verify Width Controller
// for Tarkh Edge MoE Champions (Qwen4-35B-A3B, MiniCPM5-15B-A2.5B, Inkling-2-Mini).
//
// Solves the closed-form throughput-optimal verify width at every decode step:
//     K* = argmax_{K in [0..K_max]} (1 + sum_{j=1..K} prod_{i=1..j} h_hat_i) / c_eff(K)
// where:
//   - For geometric external drafters (DFlash2/MTP/EAGLE-3), h_hat_i == alpha_hat and the
//     objective reduces identically to 1 + sum_{j=1..K} alpha_hat^j.
//   - For non-geometric block-diffusion drafters (SoloSpec) and suffix/prompt-lookup,
//     per-position conditional survival rates h_hat_j = P(acc_j | acc_{1..j-1}) with
//     stale-position optimistic UCB decay prevent both tail over-drafting (seen in naive
//     single-scalar estimators when p_1 >> p_2) and K=1 lock-in across domain shifts.
//   - Also tracks the unbiased exponentially discounted survival-trial scalar MLE alpha_hat:
//         S_acc <- gamma * S_acc + accepted
//         S_tr  <- gamma * S_tr  + min(accepted + 1, k_drafted)
//         alpha_hat = S_acc / S_tr
//   - c_eff(K) = t(K) / t(0) is initialized from the device+model hardware roofline curve
//     (Raspberry Pi 5, Galaxy S24 Ultra, Apple Silicon, x86-64 AVX2, Discrete GPU) and
//     optionally refined online from observed wall-clock step timings so thermal throttling
//     and 4K->256K context KV growth recalibrate K* automatically with zero CLI flags.
//   - K* = 0 selects pure lossless autoregressive B=1 decoding (enforcing Zero Decode
//     Regression on high-entropy tokens) with periodic lightweight re-probing so code/JSON
//     transitions re-engage speculation within one probe step.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace qc {

enum class VerifyHwProfile : uint8_t {
    RaspberryPi5   = 0, // 4x Cortex-A76 SDOT, effective TVQ3 ridge B* = 5.0
    GalaxyS24Ultra = 1, // Cortex-X4 + A720 i8mm, effective TVQ3 ridge B* = 9.5
    AppleSilicon   = 2, // Apple M/A-series AMX/NEON UMA, effective ridge B* = 10.5
    HostX86Avx2    = 3, // Desktop x86-64 AVX2 4T, measured TVQ3 ridge B* = 2.65
    DiscreteGpu    = 4, // Discrete Vulkan/CUDA VRAM, high compute ridge B* = 24.0
};

enum class VerifyModelArch : uint8_t {
    Qwen4_35B    = 0, // 40L (30 GDN + 10 Attn), 256E top-8, dense=60% exp=40%
    MiniCPM5_15B = 1, // 28L GQA, 160E top-16, dense=48% exp=52%
    Inkling2Mini = 2, // 48 logical / 24 phys looped, 128E top-8, dense=25% exp=75%
    GenericDense = 3, // Dense model (no routed expert union penalty)
};

enum class VerifySchedule : uint8_t {
    VerifyOnly     = 0, // External/zero-cost drafter (Prompt-Lookup, SuffixDrafter, tiny DFlash2/MTP)
    OnePassExact   = 1, // One-Pass self-speculation (V=K exact + D=K block-shared experts)
    OnePassRootCap = 2, // One-Pass self-speculation with root-protected verify expert cap (<=1.6x)
    Loop1TwoPass   = 3, // Loop-1 half-depth self-draft + full-depth exact verify
};

struct DynamicVerifyConfig {
    bool   enabled            = true;   // Zero-opt-in default (always guards speculation)
    bool   use_hazard_ucb     = true;   // Per-position conditional survival + UCB staleness decay (beats scalar on SoloSpec!)
    int    max_k              = 8;      // Maximum draft width K (capped at kMaxK = 16)
    float  gamma              = 0.88f;  // Exponential discount factor for survival MLE
    float  prior_alpha        = 0.65f;  // Mild Beta-style warmup prior before first observations
    float  prior_weight       = 3.0f;   // Effective prior trial count
    float  ar_safety_margin   = 1.02f;  // Require >= +2% predicted speedup to leave pure AR (Zero Regression!)
    int    reprobe_interval   = 12;     // Pure AR steps between lightweight K=2 re-probes
    int    reprobe_max_int    = 24;     // Exponential backoff cap if consecutive re-probes stay low
    int    reprobe_k          = 2;      // Cheap probe width to detect sudden domain shift (EN -> Code/JSON)
    float  ucb_stale_rate     = 0.02f;  // Per-step optimistic drift toward neutral prior for untested deep slots
    float  ucb_stale_cap      = 0.50f;  // Max staleness pull weight
    float  cost_ema_beta      = 0.15f;  // Smoothing factor for online wall-clock cost ratio calibration
    int    cost_min_samples   = 3;      // Minimum observed steps before blending live ms into c_eff(K)
    float  routing_locality   = 0.35f;  // Inter-token MoE expert reuse correlation rho in [0, 1]
};

struct DynamicVerifyStats {
    uint64_t total_steps       = 0;
    uint64_t ar_steps          = 0;
    uint64_t spec_steps        = 0;
    uint64_t reprobe_steps     = 0;
    uint64_t total_drafted     = 0;
    uint64_t total_accepted    = 0;
    uint64_t total_committed   = 0;
    uint64_t sum_k_selected    = 0;
    float    alpha_hat         = 0.0f;
    float    predicted_speedup = 1.0f;
    int      last_k            = 0;

    double mean_k() const noexcept {
        return total_steps ? static_cast<double>(sum_k_selected) / static_cast<double>(total_steps) : 0.0;
    }
    double mean_committed() const noexcept {
        return total_steps ? static_cast<double>(total_committed) / static_cast<double>(total_steps) : 1.0;
    }
};

class DynamicVerifyGuard {
public:
    static constexpr int kMaxK = 16;

    DynamicVerifyGuard() noexcept {
        init(VerifyModelArch::Qwen4_35B, VerifyHwProfile::GalaxyS24Ultra, VerifySchedule::OnePassRootCap);
    }

    explicit DynamicVerifyGuard(const DynamicVerifyConfig & cfg) noexcept : cfg_(cfg) {
        init(VerifyModelArch::Qwen4_35B, VerifyHwProfile::GalaxyS24Ultra, VerifySchedule::OnePassRootCap, cfg);
    }

    // Initialize with calibrated hardware + model roofline cost curve c(0..max_k).
    void init(VerifyModelArch arch, VerifyHwProfile hw, VerifySchedule sched,
              const DynamicVerifyConfig & cfg = DynamicVerifyConfig{}) noexcept {
        cfg_ = cfg;
        cfg_.max_k = std::clamp(cfg_.max_k, 0, kMaxK);
        cfg_.gamma = std::clamp(cfg_.gamma, 0.50f, 0.99f);
        cfg_.prior_alpha = std::clamp(cfg_.prior_alpha, 0.01f, 0.99f);
        cfg_.prior_weight = std::max(0.5f, cfg_.prior_weight);
        cfg_.ar_safety_margin = std::max(1.0f, cfg_.ar_safety_margin);
        cfg_.reprobe_interval = std::max(2, cfg_.reprobe_interval);
        cfg_.reprobe_max_int = std::max(cfg_.reprobe_interval, cfg_.reprobe_max_int);
        cfg_.reprobe_k = std::clamp(cfg_.reprobe_k, 1, std::max(1, cfg_.max_k));
        cfg_.cost_ema_beta = std::clamp(cfg_.cost_ema_beta, 0.01f, 0.50f);
        cfg_.cost_min_samples = std::max(1, cfg_.cost_min_samples);
        cfg_.routing_locality = std::clamp(cfg_.routing_locality, 0.0f, 0.95f);

        build_roofline_cost_curve(arch, hw, sched, cfg_.max_k, cfg_.routing_locality, c_prior_.data());
        c_eff_ = c_prior_;
        reset_online_state();
    }

    // Override offline hardware cost curve directly (e.g. from boot micro-probe).
    // Requires c[0] = 1.0 and c[k] >= 1.0 for k = 1..max_k.
    void set_cost_curve(const float * costs, int max_k) noexcept {
        if (!costs || max_k < 0) return;
        const int mk = std::clamp(max_k, 0, kMaxK);
        cfg_.max_k = mk;
        cfg_.reprobe_k = std::clamp(cfg_.reprobe_k, 1, std::max(1, mk));
        c_prior_[0] = 1.0f;
        for (int k = 1; k <= mk; ++k) {
            c_prior_[static_cast<size_t>(k)] = std::max(c_prior_[static_cast<size_t>(k - 1)], costs[k]);
        }
        for (int k = mk + 1; k <= kMaxK; ++k) {
            c_prior_[static_cast<size_t>(k)] = c_prior_[static_cast<size_t>(mk)];
        }
        c_eff_ = c_prior_;
        reset_cost_ema();
    }

    void reset_online_state() noexcept {
        s_acc_ = cfg_.prior_alpha * cfg_.prior_weight;
        s_tr_  = cfg_.prior_weight;
        h_hit_.fill(0.0f);
        h_tst_.fill(0.0f);
        h_stale_.fill(0u);
        for (int j = 1; j <= kMaxK; ++j) {
            const float p0 = std::max(0.35f, 0.78f * std::pow(0.82f, static_cast<float>(j - 1)));
            h_tst_[static_cast<size_t>(j)] = 1.5f;
            h_hit_[static_cast<size_t>(j)] = 1.5f * p0;
        }
        cooldown_ = 0;
        cur_reprobe_int_ = cfg_.reprobe_interval;
        reprobe_pending_ = false;
        in_reprobe_step_ = false;
        stats_ = DynamicVerifyStats{};
        stats_.alpha_hat = cfg_.prior_alpha;
        reset_cost_ema();
    }

    bool enabled() const noexcept { return cfg_.enabled; }
    int  max_k()   const noexcept { return cfg_.max_k; }

    float alpha_hat() const noexcept {
        return std::clamp(s_acc_ / std::max(1e-6f, s_tr_), 0.0f, 0.995f);
    }

    float cost_at(int k) const noexcept {
        const int idx = std::clamp(k, 0, kMaxK);
        return c_eff_[static_cast<size_t>(idx)];
    }

    float prior_cost_at(int k) const noexcept {
        const int idx = std::clamp(k, 0, kMaxK);
        return c_prior_[static_cast<size_t>(idx)];
    }

    const DynamicVerifyStats & stats() const noexcept { return stats_; }

    // Expected committed tokens E[AL(K; alpha)] = 1 + sum_{j=1..K} alpha^j
    static inline float expected_committed(int k, float alpha) noexcept {
        if (k <= 0) return 1.0f;
        float al = 1.0f;
        float p  = 1.0f;
        for (int j = 1; j <= k; ++j) {
            p *= alpha;
            al += p;
        }
        return al;
    }

    // Pure closed-form argmax query without mutating cooldown state (useful for inspection/tests).
    int optimal_k_for(float alpha, int cap_k = -1, float * out_pred_speedup = nullptr) const noexcept {
        const int lim = (cap_k >= 0) ? std::min(cap_k, cfg_.max_k) : cfg_.max_k;
        if (lim <= 0) {
            if (out_pred_speedup) *out_pred_speedup = 1.0f;
            return 0;
        }
        const float a = std::clamp(alpha, 0.0f, 0.995f);
        int best_k = 0;
        float best_score = 1.0f; // K=0 AR baseline: 1.0 token / 1.0 cost = 1.0x
        float al = 1.0f;
        float p  = 1.0f;
        for (int k = 1; k <= lim; ++k) {
            p *= a;
            al += p;
            const float ck = std::max(1.0f, c_eff_[static_cast<size_t>(k)]);
            const float score = al / ck;
            const float thresh = (best_k == 0) ? (best_score * cfg_.ar_safety_margin) : best_score;
            if (score > thresh) {
                best_score = score;
                best_k = k;
            }
        }
        if (out_pred_speedup) *out_pred_speedup = best_score;
        return best_k;
    }

    // Live non-geometric Hazard-UCB argmax solver (exact generalization of MiniMax Dynamic Verify).
    int optimal_k_hazard(int cap_k = -1, float * out_pred_speedup = nullptr) const noexcept {
        const int lim = (cap_k >= 0) ? std::min(cap_k, cfg_.max_k) : cfg_.max_k;
        if (lim <= 0) {
            if (out_pred_speedup) *out_pred_speedup = 1.0f;
            return 0;
        }
        const float scalar_a = alpha_hat();
        if (!cfg_.use_hazard_ucb) {
            return optimal_k_for(scalar_a, lim, out_pred_speedup);
        }
        int best_k = 0;
        float best_score = 1.0f;
        float al = 1.0f;
        float surv = 1.0f;
        const float neutral_prior = std::max(0.55f, scalar_a * 0.85f);
        for (int k = 1; k <= lim; ++k) {
            const size_t ki = static_cast<size_t>(k);
            const float raw_h = h_hit_[ki] / std::max(1e-6f, h_tst_[ki]);
            const float pull  = std::min(cfg_.ucb_stale_cap, cfg_.ucb_stale_rate * static_cast<float>(h_stale_[ki]));
            const float hj    = std::clamp((1.0f - pull) * raw_h + pull * neutral_prior, 0.0f, 0.99f);
            surv *= hj;
            al += surv;
            const float ck = std::max(1.0f, c_eff_[ki]);
            const float score = al / ck;
            const float thresh = (best_k == 0) ? (best_score * cfg_.ar_safety_margin) : best_score;
            if (score > thresh) {
                best_score = score;
                best_k = k;
            }
        }
        if (out_pred_speedup) *out_pred_speedup = best_score;
        return best_k;
    }

    // Select optimal draft width K* in [0..min(max_k, avail_cap)] for the upcoming decode step.
    // Returns 0 to stay in pure lossless AR (B=1) when speculation would regress throughput.
    int select_k(int avail_cap = -1) noexcept {
        const int lim = (avail_cap >= 0) ? std::min(avail_cap, cfg_.max_k) : cfg_.max_k;
        if (!cfg_.enabled || lim <= 0) {
            in_reprobe_step_ = false;
            stats_.last_k = std::max(0, lim);
            return std::max(0, lim);
        }

        if (cooldown_ > 0) {
            --cooldown_;
            in_reprobe_step_ = false;
            stats_.last_k = 0;
            stats_.predicted_speedup = 1.0f;
            return 0;
        }

        if (reprobe_pending_) {
            reprobe_pending_ = false;
            in_reprobe_step_ = true;
            const int pk = std::min(cfg_.reprobe_k, lim);
            stats_.last_k = pk;
            ++stats_.reprobe_steps;
            return pk;
        }

        in_reprobe_step_ = false;
        float pred_spd = 1.0f;
        const float a = alpha_hat();
        const int k_star = cfg_.use_hazard_ucb ? optimal_k_hazard(lim, &pred_spd) : optimal_k_for(a, lim, &pred_spd);
        stats_.alpha_hat = a;
        stats_.predicted_speedup = pred_spd;
        stats_.last_k = k_star;

        if (k_star == 0) {
            // Enter AR cooldown and schedule a lightweight re-probe after cur_reprobe_int_ steps.
            cooldown_ = std::max(0, cur_reprobe_int_ - 1);
            reprobe_pending_ = true;
        }
        return k_star;
    }

    // Record the realized outcome of a decode step.
    //   k_drafted : number of draft tokens proposed (0 for pure AR step)
    //   accepted  : number of accepted draft tokens in [0..k_drafted] (committed = accepted + 1)
    //   step_ms   : optional wall-clock duration in ms (>0 enables online c_eff(K) calibration)
    void observe_step(int k_drafted, int accepted, double step_ms = 0.0) noexcept {
        const int k = std::clamp(k_drafted, 0, kMaxK);
        const int a = std::clamp(accepted, 0, k);
        const int committed = a + 1;

        ++stats_.total_steps;
        stats_.total_drafted   += static_cast<uint64_t>(k);
        stats_.total_accepted  += static_cast<uint64_t>(a);
        stats_.total_committed += static_cast<uint64_t>(committed);
        stats_.sum_k_selected  += static_cast<uint64_t>(k);
        if (k == 0) ++stats_.ar_steps;
        else        ++stats_.spec_steps;

        for (int j = 1; j <= cfg_.max_k; ++j) {
            if (h_stale_[static_cast<size_t>(j)] < 50u) ++h_stale_[static_cast<size_t>(j)];
        }

        if (k > 0) {
            const float trial_cnt = static_cast<float>(std::min(a + 1, k));
            const float g_eff = (in_reprobe_step_ && a >= 1) ? 0.55f : cfg_.gamma;
            s_acc_ = g_eff * s_acc_ + static_cast<float>(a);
            s_tr_  = g_eff * s_tr_  + trial_cnt;

            // Update exact per-position conditional survival for every tested position 1..min(a+1, k)
            const int tested = std::min(a + 1, k);
            for (int j = 1; j <= tested; ++j) {
                const size_t ji = static_cast<size_t>(j);
                const float hit = (j <= a) ? 1.0f : 0.0f;
                h_hit_[ji] = g_eff * h_hit_[ji] + hit;
                h_tst_[ji] = g_eff * h_tst_[ji] + 1.0f;
                h_stale_[ji] = 0u;
            }

            const int probe_opt = cfg_.use_hazard_ucb ? optimal_k_hazard() : optimal_k_for(alpha_hat());
            if (in_reprobe_step_) {
                if (probe_opt > 0) {
                    cur_reprobe_int_ = cfg_.reprobe_interval;
                } else {
                    cur_reprobe_int_ = std::min(cfg_.reprobe_max_int, cur_reprobe_int_ + 4);
                }
                in_reprobe_step_ = false;
            } else if (probe_opt > 0) {
                cur_reprobe_int_ = cfg_.reprobe_interval;
            }
        }
        stats_.alpha_hat = alpha_hat();

        // Optional online wall-clock cost curve calibration (adapts to thermal / ctx-len shifts!)
        if (step_ms > 0.0 && std::isfinite(step_ms)) {
            update_cost_ema(k, static_cast<float>(step_ms));
        }
    }

    // Build calibrated offline roofline cost curve c[0..max_k] matching bench_solospec_edge.cpp.
    static void build_roofline_cost_curve(VerifyModelArch arch, VerifyHwProfile hw,
                                          VerifySchedule sched, int max_k,
                                          float rho, float * out_c) noexcept {
        if (!out_c) return;
        const int mk = std::clamp(max_k, 0, kMaxK);

        double b_ridge = 5.0;
        switch (hw) {
            case VerifyHwProfile::RaspberryPi5:   b_ridge = 5.0;  break;
            case VerifyHwProfile::GalaxyS24Ultra: b_ridge = 9.5;  break;
            case VerifyHwProfile::AppleSilicon:   b_ridge = 10.5; break;
            case VerifyHwProfile::HostX86Avx2:    b_ridge = 2.65; break;
            case VerifyHwProfile::DiscreteGpu:    b_ridge = 24.0; break;
        }

        int E_m = 256, K_m = 8;
        double dm = 560.0, em = 378.0, lm = 24.5, d_scale = 1.0;
        switch (arch) {
            case VerifyModelArch::Qwen4_35B:
                E_m = 256; K_m = 8; dm = 560.0; em = 378.0; lm = 24.5; d_scale = 1.0; break;
            case VerifyModelArch::MiniCPM5_15B:
                E_m = 160; K_m = 16; dm = 430.0; em = 470.0; lm = 26.0; d_scale = 1.0; break;
            case VerifyModelArch::Inkling2Mini:
                E_m = 128; K_m = 8; dm = 310.0; em = 950.0; lm = 16.6; d_scale = 0.5; break;
            case VerifyModelArch::GenericDense:
                E_m = 1;   K_m = 1; dm = 900.0; em = 0.0;   lm = 18.0; d_scale = 1.0; break;
        }

        const double tot = std::max(1.0, dm + em);
        const double fd = dm / tot;
        const double fe = em / tot;
        const double fl = lm / tot;

        auto exp_unique_ratio = [&](int B) -> double {
            if (em <= 0.0 || B <= 1 || E_m <= K_m) return 1.0;
            const double q = 1.0 - static_cast<double>(K_m) / static_cast<double>(E_m);
            const double e_ind = static_cast<double>(E_m) * (1.0 - std::pow(q, static_cast<double>(B)));
            const double b_eff = 1.0 + (1.0 - static_cast<double>(rho)) * static_cast<double>(B - 1);
            const double e_cor = static_cast<double>(E_m) * (1.0 - std::pow(q, b_eff));
            return std::min(e_ind, e_cor) / static_cast<double>(K_m);
        };
        auto roofline = [&](double bytes_r, double flops_r) -> double {
            return std::hypot(bytes_r, flops_r / b_ridge) / std::hypot(1.0, 1.0 / b_ridge);
        };

        out_c[0] = 1.0f;
        for (int k = 1; k <= mk; ++k) {
            double ck = 1.0;
            switch (sched) {
                case VerifySchedule::VerifyOnly: {
                    const double eu = exp_unique_ratio(k + 1);
                    ck = roofline(fd + fe * eu, static_cast<double>(k + 1)) + 0.04 * static_cast<double>(k);
                    break;
                }
                case VerifySchedule::OnePassExact: {
                    const double eu = exp_unique_ratio(k);
                    const double exp_r = (em > 0.0) ? (eu + 0.25) : 0.0;
                    ck = roofline(fd + fe * exp_r + fl, 2.0 * static_cast<double>(k) + fl * static_cast<double>(k));
                    break;
                }
                case VerifySchedule::OnePassRootCap: {
                    const double eu = exp_unique_ratio(k);
                    const double exp_r = (em > 0.0) ? std::min(eu + 0.20, 1.60) : 0.0;
                    ck = roofline(fd + fe * exp_r + fl, static_cast<double>(k + 1) + fl * static_cast<double>(k));
                    break;
                }
                case VerifySchedule::Loop1TwoPass: {
                    const double eu = exp_unique_ratio(k + 1);
                    const double cv = roofline(fd + fe * eu, static_cast<double>(k + 1));
                    const double cd = roofline(d_scale * (fd + fe * 1.0) + fl,
                                               d_scale * static_cast<double>(k) + fl * static_cast<double>(k));
                    ck = cv + cd;
                    break;
                }
            }
            out_c[k] = static_cast<float>(std::max(static_cast<double>(out_c[k - 1]), ck));
        }
        for (int k = mk + 1; k <= kMaxK; ++k) {
            out_c[k] = out_c[mk];
        }
    }

private:
    void reset_cost_ema() noexcept {
        ema_ms_.fill(0.0f);
        ms_cnt_.fill(0);
    }

    void update_cost_ema(int k, float ms) noexcept {
        const size_t idx = static_cast<size_t>(k);
        if (ms_cnt_[idx] == 0) {
            ema_ms_[idx] = ms;
        } else {
            ema_ms_[idx] = (1.0f - cfg_.cost_ema_beta) * ema_ms_[idx] + cfg_.cost_ema_beta * ms;
        }
        ++ms_cnt_[idx];

        // Need an empirical AR baseline (k=0) to normalize wall-clock cost ratios c_obs(k) = ms(k)/ms(0).
        const uint32_t min_s = static_cast<uint32_t>(std::max(1, cfg_.cost_min_samples));
        if (ms_cnt_[0] < min_s || ema_ms_[0] <= 1e-4f) return;

        for (int j = 1; j <= cfg_.max_k; ++j) {
            const size_t ji = static_cast<size_t>(j);
            if (ms_cnt_[ji] >= min_s) {
                const float raw_ratio = ema_ms_[ji] / ema_ms_[0];
                const float lo = std::max(1.0f, 0.65f * c_prior_[ji]);
                const float hi = 2.50f * c_prior_[ji];
                const float clamped = std::clamp(raw_ratio, lo, hi);
                // Smoothly blend prior -> observed as sample count grows (weight saturates at 0.85)
                const float w = std::min(0.85f, static_cast<float>(ms_cnt_[ji]) / static_cast<float>(ms_cnt_[ji] + 4));
                c_eff_[ji] = (1.0f - w) * c_prior_[ji] + w * clamped;
            }
        }
        // Enforce monotonic non-decreasing cost curve across K = 1..max_k
        c_eff_[0] = 1.0f;
        for (int j = 1; j <= cfg_.max_k; ++j) {
            const size_t ji = static_cast<size_t>(j);
            if (c_eff_[ji] < c_eff_[ji - 1]) c_eff_[ji] = c_eff_[ji - 1];
        }
    }

    DynamicVerifyConfig cfg_{};
    std::array<float, kMaxK + 1>    c_prior_{};
    std::array<float, kMaxK + 1>    c_eff_{};
    std::array<float, kMaxK + 1>    ema_ms_{};
    std::array<uint32_t, kMaxK + 1> ms_cnt_{};

    float s_acc_ = 1.95f;
    float s_tr_  = 3.00f;
    std::array<float, kMaxK + 1>    h_hit_{};
    std::array<float, kMaxK + 1>    h_tst_{};
    std::array<uint16_t, kMaxK + 1> h_stale_{};
    int   cooldown_ = 0;
    int   cur_reprobe_int_ = 12;
    bool  reprobe_pending_ = false;
    bool  in_reprobe_step_ = false;

    DynamicVerifyStats stats_{};
};

} // namespace qc
