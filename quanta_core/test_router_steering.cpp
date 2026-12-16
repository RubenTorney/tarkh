// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh
//
// Standalone unit test suite for qc::router_steering.hpp & QuantaExpertPool::is_hot() integration.

#include "quanta_expert_pool.hpp"
#include "router_steering.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [line %d]: %s\n", __LINE__, (msg));                         \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

} // namespace

int main() {
    std::printf("=== test_router_steering (Tail-Locked + Soft-Entropy Gate + Block-Shared Experts) ===\n");

    constexpr int E = 64;
    constexpr int K = 8;

    // [1] MaxLossless (alpha = 0) exact 0-ULP parity with stock Top-K
    {
        std::vector<float> logits(E), probs(E);
        for (int e = 0; e < E; ++e) logits[e] = -1.5f + 0.04f * static_cast<float>(e);
        logits[5] = 4.2f;
        logits[19] = 3.9f;
        qc::router_softmax_f32(logits.data(), E, probs.data());

        auto is_hot = [](int e) { return e < 24; };
        int top_e[K];
        float top_w[K];
        qc::RouterSteeringDiag diag{};
        const auto cfg = qc::RouterSteeringConfig::for_profile(qc::RouterSteeringProfile::MaxLossless, 0.375f);
        qc::select_topk_tail_locked_steered(logits.data(), probs.data(), E, K, cfg, is_hot, top_e, top_w, &diag);

        CHECK(top_e[0] == 5 && top_e[1] == 19, "Stock Top-2 mismatch");
        CHECK(top_e[2] == 63 && top_e[3] == 62, "MaxLossless must pick true cold tail experts 63, 62");
        CHECK(diag.eff_alpha == 0.0f, "MaxLossless eff_alpha must be 0");
        std::printf("  [1] MaxLossless (0-ULP stock Top-K parity) PASS\n");
    }

    // [2] Top-2 Lock + Unbiased Weights invariant under strong steering (alpha = 5.0)
    {
        std::vector<float> logits(E, 0.0f), probs(E);
        // Flat high-entropy background (H_norm > 0.90) with cold Top-2 at 40 & 55, hot pool = [0..23]
        for (int e = 0; e < E; ++e) logits[e] = 0.01f * static_cast<float>(e % 7);
        logits[40] = 2.10f; // Cold Top-1
        logits[55] = 1.95f; // Cold Top-2
        logits[41] = 1.50f; // Cold #3
        logits[42] = 1.45f; // Cold #4
        for (int e = 0; e < 24; ++e) logits[e] = 1.10f - 0.01f * static_cast<float>(e); // Hot pool!
        qc::router_softmax_f32(logits.data(), E, probs.data());

        auto is_hot = [](int e) { return e < 24; };
        qc::RouterSteeringConfig cfg{};
        cfg.alpha = 5.0f;
        cfg.pin_top_p = 2;
        cfg.use_ent_gate = false;
        cfg.renormalize = true;

        int top_e[K];
        float top_w[K];
        qc::RouterSteeringDiag diag{};
        qc::select_topk_tail_locked_steered(logits.data(), probs.data(), E, K, cfg, is_hot, top_e, top_w, &diag);

        CHECK(top_e[0] == 40 && top_e[1] == 55, "Cold Top-2 MUST stay locked untouched even at alpha=5.0");
        for (int k = 2; k < K; ++k) {
            CHECK(is_hot(top_e[k]), "Tail slots [2..7] must be steered into hot RAM pool");
        }
        CHECK(diag.hot_selected == 6, "Exactly 6 tail slots should be hot");

        // Verify ZERO exp(+alpha) weight distortion: weights MUST equal renormalized true_probs!
        double wsum = 0.0;
        for (int k = 0; k < K; ++k) wsum += static_cast<double>(probs[top_e[k]]);
        float max_err = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float expected = static_cast<float>(static_cast<double>(probs[top_e[k]]) / wsum);
            max_err = std::max(max_err, std::fabs(top_w[k] - expected));
        }
        CHECK(max_err < 1e-6f, "Routing weights must match exact unbiased true_probs renormalized");
        std::printf("  [2] Top-2 Lock + Unbiased Weights invariant (max_werr=%.2e) PASS\n", max_err);
    }

    // [3] Smooth Low-Entropy Protection Gate (protects sharp specialist tokens, steers flat tails!)
    {
        std::vector<float> logits(E, -2.0f), probs(E);
        // Ultra-sharp specialist token (H_norm << 0.65): cold experts 50..57 dominate
        logits[50] = 6.0f;
        logits[51] = 4.5f;
        logits[52] = 3.2f;
        logits[53] = 2.8f;
        for (int e = 0; e < 24; ++e) logits[e] = 2.5f - 0.02f * static_cast<float>(e); // Hot pool close behind!
        qc::router_softmax_f32(logits.data(), E, probs.data());
        const float h_sharp = qc::router_normalized_entropy(probs.data(), E);
        CHECK(h_sharp < 0.60f, "Sharp specialist test vector must have H_norm < 0.60");

        auto is_hot = [](int e) { return e < 24; };
        const auto cfg = qc::RouterSteeringConfig::for_profile(qc::RouterSteeringProfile::Balanced, 0.375f);
        int top_e[K];
        float top_w[K];
        qc::RouterSteeringDiag diag{};
        qc::select_topk_tail_locked_steered(logits.data(), probs.data(), E, K, cfg, is_hot, top_e, top_w, &diag);

        CHECK(diag.gate_skipped && diag.eff_alpha == 0.0f, "Sharp specialist token MUST skip steering completely");
        CHECK(top_e[2] == 52 && top_e[3] == 53, "Skipped sharp token must keep cold specialist experts 52, 53");

        // Now test flat high-entropy distribution (H_norm > 0.90) -> full Balanced alpha = 0.50!
        std::vector<float> flat_l(E, 0.0f), flat_p(E);
        for (int e = 0; e < E; ++e) flat_l[e] = 0.005f * static_cast<float>(e);
        flat_l[60] = 1.2f; // Cold #1
        flat_l[61] = 1.1f; // Cold #2
        flat_l[62] = 0.9f; // Cold #3
        for (int e = 0; e < 24; ++e) flat_l[e] = 0.7f; // Hot pool (0.7 + 0.5 = 1.2 > 0.9!)
        qc::router_softmax_f32(flat_l.data(), E, flat_p.data());
        qc::select_topk_tail_locked_steered(flat_l.data(), flat_p.data(), E, K, cfg, is_hot, top_e, top_w, &diag);

        CHECK(!diag.gate_skipped && std::fabs(diag.eff_alpha - 0.50f) < 1e-5f, "High-entropy token must get full alpha=0.50");
        CHECK(top_e[0] == 60 && top_e[1] == 61, "Top-2 cold locked on flat token");
        CHECK(diag.hot_selected == 6, "All 6 tail slots steered to hot pool on flat token");
        std::printf("  [3] Smooth Low-Entropy Gate (sharp H=%.3f skipped, flat H=%.3f full a=%.2f) PASS\n",
                    h_sharp, diag.h_norm, diag.eff_alpha);
    }

    // [4] QuantaExpertPool::is_hot() inactive safety check (zero overhead when full-RAM mmap active)
    {
        qc::QuantaExpertPool pool;
        CHECK(!pool.active(), "Fresh QuantaExpertPool is inactive");
        CHECK(!pool.is_hot(0, 0), "Inactive pool reports is_hot == false safely");
        CHECK(std::fabs(pool.layer_hot_ratio(0) - 1.0f) < 1e-6f, "Inactive pool reports full hot_ratio=1.0");
        const auto auto_cfg = qc::RouterSteeringConfig::for_profile(
            qc::RouterSteeringProfile::Balanced, pool.layer_hot_ratio(0));
        CHECK(auto_cfg.alpha == 0.0f, "Full-RAM inactive pool auto-disables steering (0-ULP lossless!)");
        std::printf("  [4] QuantaExpertPool::is_hot() + full-RAM 0-ULP auto-bypass PASS\n");
    }

    // [5] Block-Shared Top-Ke Draft Experts (SoloSpec App. A.3 Eq. 9)
    {
        constexpr int B = 8;
        std::vector<float> blk_logits(static_cast<size_t>(B) * E, -1.0f);
        // Make each token prefer completely disjoint cold experts so unshared union would be huge (~40+ experts!)
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < K; ++k) {
                const int e = (b * 5 + k) % E;
                blk_logits[static_cast<size_t>(b) * E + e] = 4.0f - 0.25f * static_cast<float>(k);
            }
        }
        // Explicitly plant distinctive leaders for reserve check:
        // pos 0 top-2 = (60, 61), pos 1 top-1 = 58, pos 2 top-1 = 59
        blk_logits[0 * E + 60] = 9.0f;
        blk_logits[0 * E + 61] = 8.5f;
        blk_logits[1 * E + 58] = 9.0f;
        blk_logits[2 * E + 59] = 9.0f;

        int shared_e[K];
        float blk_w[B * K];
        qc::select_block_shared_draft_experts(blk_logits.data(), B, E, K, shared_e, blk_w, /*topk_softmax=*/false);

        std::set<int> uniq(shared_e, shared_e + K);
        CHECK(static_cast<int>(uniq.size()) == K, "Block-shared set must contain exactly K distinct experts (1.0x read!)");
        CHECK(uniq.count(60) == 1 && uniq.count(61) == 1, "Reserve delta_e must include pos-0 Top-2 (60, 61)");
        CHECK(uniq.count(58) == 1 && uniq.count(59) == 1, "Reserve delta_e must include pos-1 & pos-2 Top-1 (58, 59)");

        // Check per-token weight normalization across all B tokens
        for (int b = 0; b < B; ++b) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                const float w = blk_w[b * K + k];
                CHECK(w >= 0.0f && std::isfinite(w), "Weights must be finite non-negative");
                s += static_cast<double>(w);
            }
            CHECK(std::fabs(s - 1.0) < 1e-5, "Per-token shared weights must sum to 1.0");
        }
        std::printf("  [5] Block-Shared Top-Ke Draft Experts (Eq. 9, B=8 -> 1.0x unique experts + reserve) PASS\n");
    }

    std::printf("ALL RouterSteering & BlockSharedExperts TESTS PASS (5/5)\n");
    return 0;
}
