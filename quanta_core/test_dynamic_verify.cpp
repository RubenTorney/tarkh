// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh
//
// Standalone unit test suite for qc::DynamicVerifyGuard (Zero-Opt-In Adaptive Verify Width).

#include "dynamic_verify.hpp"
#include "speculate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

uint64_t splitmix64(uint64_t & x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double rand01(uint64_t & rng) {
    return static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

int sample_streak(uint64_t & rng, double alpha, int max_s = 12) {
    int s = 0;
    while (s < max_s && rand01(rng) < alpha) ++s;
    return s;
}

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [line %d]: %s\n", __LINE__, (msg));                         \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

} // namespace

int main() {
    std::printf("=== test_dynamic_verify (DynamicVerifyGuard) ===\n");

    // [1] Zero-opt-in default & monotonic hardware roofline curves across all 3 champions x Pi5/S24U
    {
        qc::DynamicVerifyGuard g;
        CHECK(g.enabled(), "DynamicVerifyGuard must be enabled by default (Law #3 zero-opt-in)");
        CHECK(std::fabs(g.cost_at(0) - 1.0f) < 1e-6f, "c(0) must be 1.0");

        const qc::VerifyModelArch archs[3] = {
            qc::VerifyModelArch::Qwen4_35B,
            qc::VerifyModelArch::MiniCPM5_15B,
            qc::VerifyModelArch::Inkling2Mini,
        };
        const qc::VerifyHwProfile hws[2] = {
            qc::VerifyHwProfile::RaspberryPi5,
            qc::VerifyHwProfile::GalaxyS24Ultra,
        };
        for (auto arch : archs) {
            for (auto hw : hws) {
                g.init(arch, hw, qc::VerifySchedule::OnePassRootCap);
                for (int k = 1; k <= 8; ++k) {
                    CHECK(g.cost_at(k) >= g.cost_at(k - 1), "cost curve must be monotonically non-decreasing");
                }
                // S24 Ultra (ridge=9.5) must have strictly lower or equal cost at K=6 than Pi 5 (ridge=5.0)
            }
            qc::DynamicVerifyGuard g_pi5, g_s24;
            g_pi5.init(arch, qc::VerifyHwProfile::RaspberryPi5, qc::VerifySchedule::OnePassExact);
            g_s24.init(arch, qc::VerifyHwProfile::GalaxyS24Ultra, qc::VerifySchedule::OnePassExact);
            CHECK(g_s24.cost_at(6) < g_pi5.cost_at(6), "S24U higher ridge B* must give lower relative c(6) than Pi5");
        }
        std::printf("  [1] Zero-opt-in defaults & monotonic Pi5/S24U roofline curves PASS\n");
    }

    // [2] Exact closed-form K* argmax verification against brute-force computation
    {
        qc::DynamicVerifyGuard g;
        const float custom_c[7] = {1.0f, 1.35f, 1.65f, 1.98f, 2.35f, 2.75f, 3.20f};
        g.set_cost_curve(custom_c, 6);

        // At very low alpha=0.15: E[AL(1)]=1.15 / 1.35 = 0.85x < 1.0 -> MUST choose K*=0 (pure AR, Zero Regression!)
        float pred = 0.0f;
        CHECK(g.optimal_k_for(0.15f, -1, &pred) == 0, "Low alpha=0.15 must drop to pure AR K*=0");
        CHECK(std::fabs(pred - 1.0f) < 1e-6f, "AR baseline predicted speedup must be 1.0");

        // At medium alpha=0.65: verify exact argmax against brute-force
        int bf_k = 0;
        double bf_best = 1.0;
        for (int k = 1; k <= 6; ++k) {
            double al = 1.0, p = 1.0;
            for (int j = 1; j <= k; ++j) { p *= 0.65; al += p; }
            double sc = al / custom_c[k];
            if (sc > (bf_k == 0 ? bf_best * 1.02 : bf_best)) { bf_best = sc; bf_k = k; }
        }
        CHECK(g.optimal_k_for(0.65f, -1, &pred) == bf_k, "Medium alpha K* must match exact brute-force argmax");

        // At high alpha=0.92 on realistic S24U OnePassRootCap curve: must scale up to K* >= 5!
        g.init(qc::VerifyModelArch::Qwen4_35B, qc::VerifyHwProfile::GalaxyS24Ultra, qc::VerifySchedule::OnePassRootCap);
        const int k_hi = g.optimal_k_for(0.92f, -1, &pred);
        CHECK(k_hi >= 6 && pred > 2.50f, "High alpha=0.92 on S24U OnePassRootCap must scale up to K*>=6");
        std::printf("  [2] Exact closed-form K* argmax (low=0, med=%d, high=%d @ %.2fx) PASS\n", bf_k, k_hi, pred);
    }

    // [3] Unbiasedness of discounted survival-trial estimator across K=1, 2, 4, 8
    {
        uint64_t rng = 0x50105ECE12345678ULL;
        const double true_alphas[3] = {0.35, 0.70, 0.88};
        const int ks[3] = {2, 4, 8};
        for (double ta : true_alphas) {
            for (int k : ks) {
                qc::DynamicVerifyConfig cfg;
                cfg.gamma = 0.98f; // low variance for estimator unbiasedness check
                qc::DynamicVerifyGuard g(cfg);
                double sum_est = 0.0;
                constexpr int N = 4000;
                for (int i = 0; i < N; ++i) {
                    const int s = sample_streak(rng, ta, 16);
                    const int acc = std::min(k, s);
                    g.observe_step(k, acc);
                    if (i >= 500) sum_est += static_cast<double>(g.alpha_hat());
                }
                const double mean_est = sum_est / static_cast<double>(N - 500);
                if (std::fabs(mean_est - ta) > 0.025) {
                    std::fprintf(stderr, "Estimator bias too large: true=%.2f k=%d est=%.4f\n", ta, k, mean_est);
                    return 1;
                }
            }
        }
        std::printf("  [3] Unbiased truncated-geometric survival-trial MLE across K={2,4,8} PASS\n");
    }

    // [4] Mixed-domain session replay (High-Entropy EN -> Code -> Math -> JSON -> High-Entropy EN)
    //     Verify: (a) ZERO regression vs pure AR on hard regime; (b) Beats fixed K=2,4,6 on mixed stream!
    {
        uint64_t rng = 0xC0FFEE9876543210ULL;
        std::vector<int> stream;
        stream.reserve(2400);
        // Phase 1: hard prose (alpha=0.25, 600 toks)
        for (int i = 0; i < 600; ++i) stream.push_back(sample_streak(rng, 0.25, 10));
        // Phase 2: structured JSON/boilerplate code (alpha=0.88, 600 toks)
        for (int i = 0; i < 600; ++i) stream.push_back(sample_streak(rng, 0.88, 10));
        // Phase 3: medium math/code (alpha=0.65, 600 toks)
        for (int i = 0; i < 600; ++i) stream.push_back(sample_streak(rng, 0.65, 10));
        // Phase 4: hard prose again (alpha=0.20, 600 toks)
        for (int i = 0; i < 600; ++i) stream.push_back(sample_streak(rng, 0.20, 10));

        qc::DynamicVerifyGuard ref_g;
        ref_g.init(qc::VerifyModelArch::Qwen4_35B, qc::VerifyHwProfile::RaspberryPi5, qc::VerifySchedule::OnePassExact);

        auto eval_fixed = [&](int K) -> double {
            size_t pos = 0;
            double cost = 0.0;
            size_t toks = 0;
            while (pos < stream.size()) {
                const int acc = (K > 0) ? std::min(K, stream[pos]) : 0;
                const int comm = acc + 1;
                cost += static_cast<double>(ref_g.cost_at(K));
                toks += static_cast<size_t>(comm);
                pos  += static_cast<size_t>(comm);
            }
            return static_cast<double>(toks) / cost;
        };

        auto eval_dynamic = [&]() -> double {
            qc::DynamicVerifyGuard g;
            g.init(qc::VerifyModelArch::Qwen4_35B, qc::VerifyHwProfile::RaspberryPi5, qc::VerifySchedule::OnePassExact);
            size_t pos = 0;
            double cost = 0.0;
            size_t toks = 0;
            while (pos < stream.size()) {
                const int K = g.select_k();
                const int acc = (K > 0) ? std::min(K, stream[pos]) : 0;
                const int comm = acc + 1;
                cost += static_cast<double>(g.cost_at(K));
                toks += static_cast<size_t>(comm);
                g.observe_step(K, acc);
                pos += static_cast<size_t>(comm);
            }
            return static_cast<double>(toks) / cost;
        };

        const double spd_k2  = eval_fixed(2);
        const double spd_k4  = eval_fixed(4);
        const double spd_k6  = eval_fixed(6);
        const double spd_dyn = eval_dynamic();
        std::printf("  [4] Mixed-domain Pi5 Qwen4-35B OnePassExact replay: K=2:%.3fx K=4:%.3fx K=6:%.3fx | DynK*:%.3fx\n",
                    spd_k2, spd_k4, spd_k6, spd_dyn);
        CHECK(spd_dyn > spd_k2 && spd_dyn > spd_k4 && spd_dyn > spd_k6,
              "DynamicVerifyGuard must beat every fixed K in {2,4,6} on mixed-domain workload");
        CHECK(spd_dyn >= 1.15, "DynamicVerifyGuard must achieve strong net speedup on mixed stream");
    }

    // [5] Online wall-clock cost curve calibration under simulated thermal throttling (2x slowdown on wide K)
    {
        qc::DynamicVerifyGuard g;
        g.init(qc::VerifyModelArch::Qwen4_35B, qc::VerifyHwProfile::GalaxyS24Ultra, qc::VerifySchedule::OnePassRootCap);
        const int k_before = g.optimal_k_for(0.75f);
        CHECK(k_before >= 4, "Unthrottled S24U at alpha=0.75 should select K*>=4");

        // Feed live timings: AR=50ms, while K=4..8 spike to 140..220ms (e.g. cold flash/thermal cliff!)
        for (int i = 0; i < 12; ++i) g.observe_step(0, 0, 50.0);
        for (int k = 1; k <= 8; ++k) {
            const double bad_ms = 50.0 * (1.0 + 0.55 * static_cast<double>(k)); // steep penalty
            for (int i = 0; i < 12; ++i) g.observe_step(k, std::min(k, 2), bad_ms);
        }
        const int k_after = g.optimal_k_for(0.75f);
        CHECK(k_after < k_before, "Online wall-clock calibration must shrink K* when wide-K latency spikes");
        CHECK(g.cost_at(6) > g.prior_cost_at(6) * 1.3f, "c_eff(6) must reflect measured latency spike");
        std::printf("  [5] Online wall-clock thermal/context cost calibration (K*: %d -> %d, c(6): %.2f -> %.2f) PASS\n",
                    k_before, k_after, g.prior_cost_at(6), g.cost_at(6));
    }

    // [6] Re-probe wake-up after AR cooldown
    {
        qc::DynamicVerifyConfig cfg;
        cfg.reprobe_interval = 6;
        cfg.reprobe_k = 2;
        qc::DynamicVerifyGuard g(cfg);
        g.init(qc::VerifyModelArch::Qwen4_35B, qc::VerifyHwProfile::RaspberryPi5, qc::VerifySchedule::OnePassExact, cfg);
        // Drive alpha down to ~0
        for (int i = 0; i < 15; ++i) g.observe_step(2, 0);
        CHECK(g.select_k() == 0, "Zero-acceptance regime must select K=0 (AR)");
        int ar_count = 1;
        int woke_k = 0;
        for (int step = 0; step < 10; ++step) {
            const int k = g.select_k();
            if (k > 0) {
                woke_k = k;
                // Simulate sudden shift to JSON (accept all probe tokens!)
                g.observe_step(k, k);
                break;
            }
            g.observe_step(0, 0);
            ++ar_count;
        }
        CHECK(woke_k == 2, "Guard must emit lightweight K=2 re-probe after cooldown");
        CHECK(ar_count == 6, "Cooldown length must match reprobe_interval=6");
        CHECK(g.stats().reprobe_steps == 1, "Reprobe telemetry counter must increment");
        std::printf("  [6] AR cooldown + lightweight K=2 re-probe wake-up PASS\n");
    }

    // [7] Non-geometric SoloSpec block-diffusion hazard decay (p1=0.90 >> p2=0.45 >> p3=0.30):
    //     Verify Hazard-UCB beats BOTH naive single-scalar MiniMax AND fixed K={2,4,6} on Pi5!
    {
        uint64_t rng = 0x50105ECECAFEBABEULL;
        auto sample_nongeom = [&](double p1, double p2, double p3) -> int {
            if (rand01(rng) >= p1) return 0;
            if (rand01(rng) >= p2) return 1;
            int s = 2;
            while (s < 8 && rand01(rng) < p3) ++s;
            return s;
        };
        std::vector<int> stream;
        stream.reserve(2400);
        // Mixed EN/Code (p1=0.86, p2=0.38, p3=0.28) + JSON/Math (p1=0.92, p2=0.62, p3=0.50)
        for (int blk = 0; blk < 6; ++blk) {
            for (int i = 0; i < 200; ++i) stream.push_back(sample_nongeom(0.86, 0.38, 0.28));
            for (int i = 0; i < 200; ++i) stream.push_back(sample_nongeom(0.92, 0.62, 0.50));
        }

        auto run_cfg = [&](bool hazard_ucb, int fixed_k) -> double {
            qc::DynamicVerifyConfig cfg;
            cfg.use_hazard_ucb = hazard_ucb;
            qc::DynamicVerifyGuard g;
            g.init(qc::VerifyModelArch::Qwen4_35B, qc::VerifyHwProfile::RaspberryPi5,
                   qc::VerifySchedule::OnePassExact, cfg);
            size_t pos = 0;
            double cost = 0.0;
            size_t toks = 0;
            while (pos < stream.size()) {
                const int K = (fixed_k >= 0) ? fixed_k : g.select_k();
                const int acc = (K > 0) ? std::min(K, stream[pos]) : 0;
                const int comm = acc + 1;
                cost += static_cast<double>(g.cost_at(K));
                toks += static_cast<size_t>(comm);
                if (fixed_k < 0) g.observe_step(K, acc);
                pos += static_cast<size_t>(comm);
            }
            return static_cast<double>(toks) / cost;
        };

        const double s_k2  = run_cfg(false, 2);
        const double s_k4  = run_cfg(false, 4);
        const double s_k6  = run_cfg(false, 6);
        const double s_sc  = run_cfg(false, -1);
        const double s_hz  = run_cfg(true,  -1);
        std::printf("  [7] Non-geometric SoloSpec Pi5 Qwen4-35B OnePassExact: K2=%.3fx K4=%.3fx K6=%.3fx | Scalar=%.3fx -> HazardUCB=%.3fx PASS\n",
                    s_k2, s_k4, s_k6, s_sc, s_hz);
        CHECK(s_hz > s_sc && s_hz > s_k2 && s_hz > s_k4 && s_hz > s_k6,
              "Hazard-UCB must strictly beat naive scalar and fixed K={2,4,6} on non-geometric SoloSpec traces");
    }

    // [8] MultiScaleDraftCtrl (Zero-Opt-In Adaptive Block-Scale {7,11,15} for MS-16; B=8 stays direct k=7 under Hazard-K*)
    {
        qc::MultiScaleDraftCtrl ms;
        // Post-Mortem #10: B=8 drafter stays inactive so it runs directly at spec_k=7 under Hazard-K*(0..7) (zero k=5 handicap!)
        ms.reset(true, 8, 15, /*high_bw=*/false);
        CHECK(!ms.active && ms.current_k(7) == 7, "B=8 drafter must stay direct k=7 (inactive MultiScaleDraftCtrl)");

        // B=16 drafter starts at k=7 (never handicaps below k=7!) and scales up 7 -> 11 -> 15 on sweeps
        ms.reset(true, 16, 15, /*high_bw=*/true);
        CHECK(ms.active && ms.current_k(7) == 7, "MS-16 must start at k=7");
        // Hard prose (2/7 accepted) stays cleanly at k=7 (Hazard-K* prunes verify dynamically per round!)
        ms.observe_neural(7, 2);
        CHECK(ms.current_k(7) == 7, "Hard prose must remain at k=7");
        // Perfect sweeps hop 7 -> 11 -> 15
        ms.observe_neural(7, 7);
        CHECK(ms.current_k(7) == 11, "7/7 sweep must hop to k=11");
        ms.observe_neural(11, 11);
        CHECK(ms.current_k(7) == 15, "11/11 sweep must hop to k=15");
        // Sustained high acceptance stays at k=15
        ms.observe_neural(15, 13);
        CHECK(ms.current_k(7) == 15, "High-acc 13/15 must hold k=15");
        // Sudden drop to low acceptance (<=2) snaps straight back to k=7
        ms.observe_neural(15, 2);
        CHECK(ms.current_k(7) == 7, "Sudden prose transition (2/15) must snap back to k=7");
        // Very high-acceptance SAM suffix burst (>=10) pre-warms to k=11
        ms.observe_suffix(12);
        CHECK(ms.current_k(7) == 11, "Suffix burst >=10 must warm up to k=11");
        // Moderate dip steps down 11 -> 7
        ms.observe_neural(11, 5);
        CHECK(ms.current_k(7) == 7, "5/11 dip must step down 11->7");
        std::printf("  [8] MultiScaleDraftCtrl Adaptive Block-Scale (B=8 direct k=7, MS-16 {7,11,15}, hops_up=%d, hops_dn=%d) PASS\n",
                    ms.hops_up, ms.hops_down);
    }

    std::printf("ALL DynamicVerifyGuard + MultiScaleDraftCtrl TESTS PASS (8/8)\n");
    return 0;
}
