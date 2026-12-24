// Monte Carlo mathematical proof of exact lossless Leviathan-Chen speculative sampling
// (ICML 2023 Theorem 1) + fast O(V) build_target_dist vs naive exact-match rejection at T > 0.
#include "http_server.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    constexpr int V = 248320; // Qwen4 full vocab size
    constexpr int K_ACTIVE = 12;
    std::vector<float> logits(V, -20.0f);
    // Realistic sharp-but-uncertain code/chat logits at T=0.7 (top-1 p ~ 0.42, top-5 cover 90%)
    const float top_vals[K_ACTIVE] = {
        8.40f, 8.05f, 7.65f, 7.30f, 6.95f, 6.60f,
        6.20f, 5.80f, 5.40f, 5.00f, 4.50f, 4.00f
    };
    const int32_t top_ids[K_ACTIVE] = {
        42, 1337, 2048, 9999, 15000, 44444,
        88888, 120000, 150000, 190000, 220000, 240000
    };
    for (int i = 0; i < K_ACTIVE; ++i) logits[top_ids[i]] = top_vals[i];

    // Slightly imperfect drafter logits (realistic DFlash-2 KL divergence from target)
    float draft_raw[K_ACTIVE] = {
        8.25f, 8.10f, 7.50f, 7.45f, 6.80f, 6.70f,
        6.00f, 5.90f, 5.10f, 4.80f, 4.20f, 3.80f
    };

    qc::SamplingParams sp;
    sp.temperature = 0.7f;
    sp.top_p = 0.95f;
    sp.top_k = 40;
    sp.min_p = 0.05f;
    sp.repeat_penalty = 1.05f;
    const std::vector<int32_t> recent = {1337, 9999, 44444};
    const std::map<int32_t, float> no_bias;

    // 1. Exact target distribution p(x)
    std::vector<std::pair<float, int32_t>> target_dist;
    qc::build_target_dist(logits.data(), V, sp, no_bias, recent.data(),
                          static_cast<int>(recent.size()), 0, target_dist);
    std::map<int32_t, double> exact_p;
    double p_sum = 0.0;
    for (const auto & [p, id] : target_dist) {
        exact_p[id] = p;
        p_sum += p;
    }
    if (std::abs(p_sum - 1.0) > 1e-5) {
        std::fprintf(stderr, "FAIL: target_dist sum = %.8f\n", p_sum);
        return 1;
    }

    // 2. Build DFlash-2 SpecDraftDist q(x) at T=0.7
    qc::SpecDraftDist ddist{};
    ddist.count = K_ACTIVE;
    float dmax = draft_raw[0];
    for (int i = 1; i < K_ACTIVE; ++i) dmax = std::max(dmax, draft_raw[i]);
    float dsum = 0.0f;
    for (int i = 0; i < K_ACTIVE; ++i) {
        ddist.toks[i] = top_ids[i];
        ddist.probs[i] = std::exp((draft_raw[i] - dmax) / sp.temperature);
        dsum += ddist.probs[i];
    }
    for (int i = 0; i < K_ACTIVE; ++i) ddist.probs[i] /= dsum;

    // 3. Monte Carlo check (40000 trials):
    //    (a) Exact Leviathan-Chen distribution parity (Theorem 1)
    //    (b) Acceptance rate vs old naive exact-match rejection
    constexpr int N_TRIALS = 40000;
    std::mt19937_64 rng_lc(123456789ULL);
    std::mt19937_64 rng_naive(987654321ULL);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    auto sample_q = [&](std::mt19937_64 & r) -> int32_t {
        float u = u01(r), acc = 0.0f;
        for (int i = 0; i < ddist.count; ++i) {
            acc += ddist.probs[i];
            if (u <= acc) return ddist.toks[i];
        }
        return ddist.toks[0];
    };

    std::map<int32_t, int> emp_lc;
    int acc_lc = 0;
    int acc_naive = 0;
    for (int t = 0; t < N_TRIALS; ++t) {
        // Leviathan-Chen
        const int32_t d_tok = sample_q(rng_lc);
        bool ok = false;
        const int32_t out = qc::spec_verify_token(
            logits.data(), V, sp, no_bias, recent.data(),
            static_cast<int>(recent.size()), 0, d_tok, &ddist, rng_lc, ok);
        if (ok) ++acc_lc;
        emp_lc[out]++;

        // Old naive exact-match (argmax draft vs stochastic target)
        const int32_t naive_d = top_ids[0];
        const int32_t naive_t = qc::sample_logits(
            logits.data(), V, sp, no_bias, recent.data(),
            static_cast<int>(recent.size()), 0, rng_naive);
        if (naive_t == naive_d) ++acc_naive;
    }

    double max_abs_err = 0.0;
    double l1_err = 0.0;
    for (const auto & [id, p] : exact_p) {
        const double emp = static_cast<double>(emp_lc[id]) / static_cast<double>(N_TRIALS);
        const double diff = std::abs(emp - p);
        max_abs_err = std::max(max_abs_err, diff);
        l1_err += diff;
    }
    for (const auto & [id, cnt] : emp_lc) {
        if (exact_p.find(id) == exact_p.end()) {
            std::fprintf(stderr, "FAIL: sampled out-of-support token %d (%d times)!\n", id, cnt);
            return 1;
        }
    }

    const double lc_rate = 100.0 * static_cast<double>(acc_lc) / N_TRIALS;
    const double naive_rate = 100.0 * static_cast<double>(acc_naive) / N_TRIALS;

    // 4. Latency benchmark of fast O(V) sampler on V=248,320
    auto t0 = std::chrono::steady_clock::now();
    volatile int32_t sink = 0;
    constexpr int N_BENCH = 200;
    for (int i = 0; i < N_BENCH; ++i) {
        bool ok = false;
        sink ^= qc::spec_verify_token(
            logits.data(), V, sp, no_bias, recent.data(),
            static_cast<int>(recent.size()), 0, top_ids[0], &ddist, rng_lc, ok);
    }
    const double ms_per_tok = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count() / N_BENCH;

    std::printf("test_spec_sampling_t: trials=%d | max_abs_err=%.5f | L1=%.5f | "
                "naive_acc=%.1f%% -> leviathan_chen_acc=%.1f%% (+%.1f pts!) | "
                "sampler=%.3f ms/tok (V=%d)\n",
                N_TRIALS, max_abs_err, l1_err, naive_rate, lc_rate, lc_rate - naive_rate,
                ms_per_tok, V);

    if (max_abs_err > 0.012) {
        std::fprintf(stderr, "FAIL: Theorem 1 parity exceeded 0.012 (got %.5f)\n", max_abs_err);
        return 1;
    }
    if (lc_rate < naive_rate + 20.0) {
        std::fprintf(stderr, "FAIL: expected >= +20 pts acceptance boost (got %.1f%% vs %.1f%%)\n",
                     lc_rate, naive_rate);
        return 1;
    }

    // 5. SpecInfer 2-branch lossless tree rejection sampling parity check
    {
        std::mt19937_64 rng_tree(20260708ULL);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::map<int32_t, int> emp_tree;
        int acc0 = 0, acc1 = 0;
        for (int t = 0; t < N_TRIALS; ++t) {
            float r0 = u01(rng_tree), a0 = 0.0f;
            int i0 = 0;
            for (int j = 0; j < ddist.count; ++j) {
                a0 += ddist.probs[j];
                if (r0 <= a0) { i0 = j; break; }
            }
            qc::SpecDraftDist q1;
            q1.count = ddist.count;
            const float inv_rem = 1.0f / std::max(1.0f - ddist.probs[i0], 1e-12f);
            float r1 = u01(rng_tree), a1 = 0.0f;
            int i1 = -1;
            for (int j = 0; j < ddist.count; ++j) {
                q1.toks[j] = ddist.toks[j];
                q1.probs[j] = (j == i0) ? 0.0f : (ddist.probs[j] * inv_rem);
                if (j != i0 && i1 < 0) {
                    a1 += q1.probs[j];
                    if (r1 <= a1) i1 = j;
                }
            }
            if (i1 < 0) i1 = (i0 == 0) ? 1 : 0;

            int ch_nodes[2] = {1, 2};
            int32_t ch_toks[2] = {ddist.toks[i0], q1.toks[i1]};
            const qc::SpecDraftDist * ch_dists[2] = {&ddist, &q1};
            int acc_ch = -1;
            const int32_t out = qc::spec_verify_tree_node(
                logits.data(), V, sp, no_bias, recent.data(),
                static_cast<int>(recent.size()), 0,
                ch_nodes, ch_toks, ch_dists, 2, rng_tree, acc_ch);
            if (acc_ch == 1) ++acc0;
            else if (acc_ch == 2) ++acc1;
            emp_tree[out]++;
        }
        double tree_max_err = 0.0;
        for (const auto & [id, p] : exact_p) {
            const double emp = static_cast<double>(emp_tree[id]) / static_cast<double>(N_TRIALS);
            tree_max_err = std::max(tree_max_err, std::abs(emp - p));
        }
        for (const auto & [id, cnt] : emp_tree) {
            if (exact_p.find(id) == exact_p.end()) {
                std::fprintf(stderr, "FAIL: spec_verify_tree_node sampled out-of-support token %d (%d times)!\n", id, cnt);
                return 1;
            }
        }
        const double tree_acc0 = 100.0 * static_cast<double>(acc0) / N_TRIALS;
        const double tree_acc1 = 100.0 * static_cast<double>(acc1) / N_TRIALS;
        std::printf("test_spec_sampling_t (SpecInfer 2-branch): max_abs_err=%.5f | acc0=%.1f%% + rescue=%.1f%% -> total=%.1f%%\n",
                    tree_max_err, tree_acc0, tree_acc1, tree_acc0 + tree_acc1);
        if (tree_max_err > 0.012) {
            std::fprintf(stderr, "FAIL: SpecInfer tree parity exceeded 0.012 (got %.5f)\n", tree_max_err);
            return 1;
        }
        if (tree_acc1 <= 0.5) {
            std::fprintf(stderr, "FAIL: expected sibling rescue acceptance > 0.5%% (got %.2f%%)\n", tree_acc1);
            return 1;
        }
    }

    std::printf("test_spec_sampling_t PASS (Theorem 1 exact lossless parity + massive T>0 acceptance boost verified!)\n");
    return 0;
}
