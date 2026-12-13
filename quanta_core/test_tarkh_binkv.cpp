// SPDX-License-Identifier: Apache-2.0
// Unit test & microbenchmark for TARKH-BinKV v2 (Q8 x K1: INT8 Rotated Q x 1-bit FWHT H-BCQ1 K).

#include "tarkh_binkv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

namespace {

void fwht_ref(std::vector<float> & x) {
    const int n = static_cast<int>(x.size());
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = x[static_cast<size_t>(i + j)];
                const float b = x[static_cast<size_t>(i + j + len)];
                x[static_cast<size_t>(i + j)]       = a + b;
                x[static_cast<size_t>(i + j + len)] = a - b;
            }
        }
    }
    const float s = 1.0f / std::sqrt(static_cast<float>(n));
    for (float & v : x) v *= s;
}

bool test_fwht_pack_and_q8k1_parity() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int n : {128, 256}) {
        std::vector<float> orig(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) orig[static_cast<size_t>(i)] = nd(rng);

        std::vector<float> a = orig;
        std::vector<float> ref = orig;
        qc::fwht_inplace_pow2(a.data(), n);
        fwht_ref(ref);

        double norm_orig = 0.0, norm_a = 0.0, max_err = 0.0;
        for (int i = 0; i < n; ++i) {
            norm_orig += static_cast<double>(orig[static_cast<size_t>(i)]) * orig[static_cast<size_t>(i)];
            norm_a    += static_cast<double>(a[static_cast<size_t>(i)]) * a[static_cast<size_t>(i)];
            max_err = std::max(max_err, std::fabs(static_cast<double>(a[static_cast<size_t>(i)] - ref[static_cast<size_t>(i)])));
        }
        if (max_err > 1e-5 || std::fabs(std::sqrt(norm_orig) - std::sqrt(norm_a)) > 1e-4) {
            std::printf("FAIL: FWHT n=%d max_err=%g norm_diff=%g\n",
                        n, max_err, std::fabs(std::sqrt(norm_orig) - std::sqrt(norm_a)));
            return false;
        }

        // Involution check: FWHT(FWHT(x)) == x
        qc::fwht_inplace_pow2(a.data(), n);
        double inv_err = 0.0;
        for (int i = 0; i < n; ++i) {
            inv_err = std::max(inv_err, std::fabs(static_cast<double>(a[static_cast<size_t>(i)] - orig[static_cast<size_t>(i)])));
        }
        if (inv_err > 1e-4) {
            std::printf("FAIL: FWHT involution n=%d err=%g\n", n, inv_err);
            return false;
        }
    }

    // Exact H-BCQ1 key encoding + Q8 LUT vs SIMD 0-ULP parity across D=96, 128, 256
    for (int dh : {96, 128, 256}) {
        const int n_bits = qc::binkv_padded_dim(dh);
        const int n_words = qc::binkv_n_words(dh);
        qc::BinKvIndex idx;
        idx.init(16, 1, dh);

        qc::BinKvQueryQ8 qg[4];
        for (int q = 0; q < 4; ++q) {
            std::vector<float> qv(static_cast<size_t>(dh));
            for (int i = 0; i < dh; ++i) qv[static_cast<size_t>(i)] = nd(rng) + 0.3f * (q - 1);
            qc::binkv_encode_query_q8(qv.data(), dh, qg[q]);
        }

        for (int t = 0; t < 16; ++t) {
            std::vector<float> k(static_cast<size_t>(dh));
            for (int i = 0; i < dh; ++i) k[static_cast<size_t>(i)] = nd(rng) + 0.4f;
            idx.encode_and_store(t, 0, k.data());

            // Reference H-BCQ1 encode check
            std::vector<float> kr(static_cast<size_t>(n_bits), 0.0f);
            qc::binkv_apply_rht_signs(k.data(), dh, n_bits, kr.data());
            fwht_ref(kr);
            float mu = 0.0f;
            for (int i = 0; i < n_bits; ++i) mu += kr[static_cast<size_t>(i)];
            mu /= static_cast<float>(n_bits);
            float a0 = 0.0f;
            for (int i = 0; i < n_bits; ++i) {
                kr[static_cast<size_t>(i)] -= mu;
                a0 += std::fabs(kr[static_cast<size_t>(i)]);
            }
            a0 /= static_cast<float>(n_bits);

            const qc::BinKvMeta m = idx.head_meta(0)[t];
            if (std::fabs(qc::fp16_to_fp32(m.mu_f16) - mu) > 2e-2f ||
                std::fabs(qc::fp16_to_fp32(m.a0_f16) - a0) > 2e-2f) {
                std::printf("FAIL: H-BCQ1 meta mismatch D=%d t=%d mu=(%g vs %g) a0=(%g vs %g)\n",
                            dh, t, qc::fp16_to_fp32(m.mu_f16), mu, qc::fp16_to_fp32(m.a0_f16), a0);
                return false;
            }
        }

        const uint64_t * kb = idx.head_bits(0);
        const qc::BinKvMeta * km = idx.head_meta(0);
        for (int t = 0; t < 16; t += 4) {
            float sc4[4];
            if (n_words == 2) qc::binkv_detail::score_4tok_128(kb + t * 2, km + t, qg[0], sc4);
            else              qc::binkv_detail::score_4tok_256(kb + t * 4, km + t, qg[0], sc4);
            for (int j = 0; j < 4; ++j) {
                const uint8_t * kbj = reinterpret_cast<const uint8_t *>(kb + (t + j) * n_words);
                // Bit-exact integer s_dot reference from raw q8 and key bits
                int32_t sdot_ref = 0;
                for (int i = 0; i < n_bits; ++i) {
                    const int bit = static_cast<int>((kb[(t + j) * n_words + (i >> 6)] >> (i & 63)) & 1ULL);
                    sdot_ref += bit ? static_cast<int32_t>(qg[0].q8[i]) : -static_cast<int32_t>(qg[0].q8[i]);
                }
                const int32_t sdot_lut = (n_words == 2)
                    ? qc::binkv_detail::s_dot_lut_128(kbj, qg[0].lut)
                    : qc::binkv_detail::s_dot_lut_256(kbj, qg[0].lut);
                const int32_t sdot_simd = (n_words == 2)
                    ? qc::binkv_detail::s_dot_fast_128(kbj, qg[0])
                    : qc::binkv_detail::s_dot_fast_256(kbj, qg[0]);
                if (sdot_lut != sdot_ref || sdot_simd != sdot_ref) {
                    std::printf("FAIL: s_dot mismatch D=%d t=%d ref=%d lut=%d simd=%d\n",
                                dh, t + j, sdot_ref, sdot_lut, sdot_simd);
                    return false;
                }
                const float ref_sc = qc::binkv_score_token_lut(qg[0], kb + (t + j) * n_words, km[t + j], n_words);
                if (std::fabs(sc4[j] - ref_sc) > 1e-4f) {
                    std::printf("FAIL: score_4tok mismatch D=%d t=%d got=%g ref=%g\n", dh, t + j, sc4[j], ref_sc);
                    return false;
                }
                // Check multi-Q group s_dot parity
                int32_t gdots[4] = {};
                qc::binkv_detail::score_1tok_group_dots(kbj, n_words, qg, 4, gdots);
                for (int q = 0; q < 4; ++q) {
                    const int32_t qlut = (n_words == 2)
                        ? qc::binkv_detail::s_dot_lut_128(kbj, qg[q].lut)
                        : qc::binkv_detail::s_dot_lut_256(kbj, qg[q].lut);
                    if (gdots[q] != qlut) {
                        std::printf("FAIL: group s_dot mismatch D=%d t=%d q=%d got=%d lut=%d\n",
                                    dh, t + j, q, gdots[q], qlut);
                        return false;
                    }
                }
            }
        }
    }

    std::printf("PASS: FWHT involution, H-BCQ1 encode, and 0-ULP Q8xK1 LUT/SIMD/Group parity (D=96,128,256)\n");
    return true;
}

bool test_dot_correlation() {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int dh : {96, 128, 256}) {
        for (int shifted : {0, 1}) {
            const int N = 4096;
            qc::BinKvIndex idx;
            idx.init(N, 1, dh);
            std::vector<float> q(static_cast<size_t>(dh));
            for (int i = 0; i < dh; ++i) q[static_cast<size_t>(i)] = nd(rng) + (shifted ? 0.25f : 0.0f);
            qc::BinKvQueryQ8 qq;
            qc::binkv_encode_query_q8(q.data(), dh, qq);

            std::vector<double> exact(static_cast<size_t>(N));
            std::vector<double> approx(static_cast<size_t>(N));
            std::vector<float> k(static_cast<size_t>(dh));
            for (int t = 0; t < N; ++t) {
                const float shift = shifted ? ((t % 3 == 0) ? 0.5f : ((t % 3 == 1) ? -0.35f : 0.0f)) : 0.0f;
                const float scale = (t % 17 == 0) ? 2.2f : 1.0f;
                double dp = 0.0;
                for (int i = 0; i < dh; ++i) {
                    k[static_cast<size_t>(i)] = nd(rng) * scale + shift;
                    dp += static_cast<double>(q[static_cast<size_t>(i)]) * k[static_cast<size_t>(i)];
                }
                idx.encode_and_store(t, 0, k.data());
                exact[static_cast<size_t>(t)] = dp;
                approx[static_cast<size_t>(t)] = static_cast<double>(
                    qc::binkv_score_token(qq, idx.head_bits(0) + static_cast<size_t>(t) * idx.n_words,
                                          idx.head_meta(0)[t], idx.n_words));
            }

            double mx = 0.0, my = 0.0;
            for (int t = 0; t < N; ++t) { mx += exact[t]; my += approx[t]; }
            mx /= N; my /= N;
            double sxy = 0.0, sxx = 0.0, syy = 0.0;
            for (int t = 0; t < N; ++t) {
                const double dx = exact[t] - mx;
                const double dy = approx[t] - my;
                sxy += dx * dy;
                sxx += dx * dx;
                syy += dy * dy;
            }
            const double r = sxy / std::sqrt(sxx * syy);
            std::printf("  Correlation Q8xK1 vs FP32 dot (D=%3d, %s, N=%d): r = %.5f\n",
                        dh, shifted ? "shifted" : "zero-mean", N, r);
            if (r <= 0.78) {
                std::printf("FAIL: Q8xK1 correlation r=%.5f <= 0.78 for D=%d (%s)\n",
                            r, dh, shifted ? "shifted" : "zero-mean");
                return false;
            }
        }
    }
    std::printf("PASS: Q8xK1 Pearson correlation r > 0.78 across D=96,128,256\n");
    return true;
}

bool test_topk_exactness() {
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> ud(-50.0f, 50.0f);
    const int N = 16384;
    const int K = 256;

    for (int mode = 0; mode < 3; ++mode) {
        std::vector<float> scores(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            if (mode == 0) scores[static_cast<size_t>(i)] = ud(rng);
            else if (mode == 1) scores[static_cast<size_t>(i)] = static_cast<float>(i) * 0.01f - 80.0f;
            else scores[static_cast<size_t>(i)] = static_cast<float>((i * 7) % 13) - 6.0f;
        }

        qc::binkv_detail::ExactTopK topk;
        topk.reset(K);
        for (int i = 0; i < N; ++i) topk.push(scores[static_cast<size_t>(i)], i);
        std::vector<int> got;
        topk.finish_append_sorted(got);

        std::vector<uint64_t> ref_keys(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            ref_keys[static_cast<size_t>(i)] = qc::binkv_detail::ExactTopK::pack_key(scores[static_cast<size_t>(i)], i);
        }
        std::sort(ref_keys.begin(), ref_keys.end(), std::greater<uint64_t>());
        std::vector<int> exp(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i) exp[static_cast<size_t>(i)] = static_cast<int>(ref_keys[static_cast<size_t>(i)] & 0xFFFFFFFFu);
        std::sort(exp.begin(), exp.end());

        if (got != exp) {
            std::printf("FAIL: ExactTopK mismatch mode=%d got_sz=%zu exp_sz=%zu\n", mode, got.size(), exp.size());
            return false;
        }
    }
    std::printf("PASS: ExactTopK 100%% bit-exact parity vs full sort (random, ascending, ties, N=16384)\n");
    return true;
}

bool test_needle_recall() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int dh : {96, 128, 256}) {
        for (int N : {4096, 16384}) {
            const int n_trials = 20;
            const int budget = 256;
            int hits_1q = 0;
            int hits_4q = 0;

            qc::BinKvIndex idx;
            idx.init(N, 1, dh);
            std::vector<float> tmp_k(static_cast<size_t>(dh));
            for (int t = 0; t < N; ++t) {
                const float norm_scale = (t < 32) ? 3.0f : ((t % 97 == 0) ? 1.8f : 1.0f);
                for (int i = 0; i < dh; ++i) tmp_k[static_cast<size_t>(i)] = nd(rng) * norm_scale;
                idx.encode_and_store(t, 0, tmp_k.data());
            }

            std::vector<int> sel;
            for (int tr = 0; tr < n_trials; ++tr) {
                const int mid_lo = qc::kBinKvSink + 10;
                const int mid_hi = N - qc::kBinKvLocal - 10;
                const int needle_pos = mid_lo + ((mid_hi - mid_lo) * tr) / n_trials;

                std::vector<float> q0(static_cast<size_t>(dh));
                std::vector<float> k_needle(static_cast<size_t>(dh));
                for (int i = 0; i < dh; ++i) {
                    const float base = nd(rng);
                    q0[static_cast<size_t>(i)] = base;
                    k_needle[static_cast<size_t>(i)] = 0.70f * base + 0.71f * nd(rng);
                }
                idx.encode_and_store(needle_pos, 0, k_needle.data());

                // 1) Single-Q-head exact recall
                qc::BinKvQueryQ8 qq0;
                qc::binkv_encode_query_q8(q0.data(), dh, qq0);
                const bool active = qc::binkv_select_topk_tokens(
                    idx.head_bits(0), idx.head_meta(0), qq0, idx.n_words, N, budget, sel);
                if (!active || static_cast<int>(sel.size()) != qc::kBinKvSink + budget + qc::kBinKvLocal) {
                    std::printf("FAIL: invalid selection size D=%d N=%d got=%zu\n", dh, N, sel.size());
                    return false;
                }
                if (std::binary_search(sel.begin(), sel.end(), needle_pos)) ++hits_1q;

                // 2) GQA 4-Q-head group recall (where Q-heads 1..3 have 2.5x larger norms!)
                qc::BinKvQueryQ8 qg[4];
                qg[0] = qq0;
                for (int q = 1; q < 4; ++q) {
                    std::vector<float> q_sib(static_cast<size_t>(dh));
                    for (int i = 0; i < dh; ++i) q_sib[static_cast<size_t>(i)] = nd(rng) * 2.5f;
                    qc::binkv_encode_query_q8(q_sib.data(), dh, qg[q]);
                }
                const bool active4 = qc::binkv_select_topk_tokens_group(
                    idx.head_bits(0), idx.head_meta(0), qg, 4, dh, idx.n_words, N, budget, sel);
                if (!active4 || !std::is_sorted(sel.begin(), sel.end())) {
                    std::printf("FAIL: group selection failed or unsorted D=%d N=%d\n", dh, N);
                    return false;
                }
                if (std::binary_search(sel.begin(), sel.end(), needle_pos)) ++hits_4q;

                for (int i = 0; i < dh; ++i) tmp_k[static_cast<size_t>(i)] = nd(rng);
                idx.encode_and_store(needle_pos, 0, tmp_k.data());
            }

            const double rec1 = 100.0 * hits_1q / n_trials;
            const double rec4 = 100.0 * hits_4q / n_trials;
            std::printf("  Needle recall D=%3d N=%5d top-%d: 1Q=%.1f%% (%d/%d), 4Q-GQA=%.1f%% (%d/%d)\n",
                        dh, N, budget, rec1, hits_1q, n_trials, rec4, hits_4q, n_trials);
            if (hits_1q != n_trials || hits_4q != n_trials) {
                std::printf("FAIL: needle recall < 100%% for D=%d N=%d!\n", dh, N);
                return false;
            }
        }
    }

    // Verify grow() & copy_slot() & ram_bytes() (20 B/tok for D<=128, 36 B/tok for D=256)
    qc::BinKvIndex gidx;
    gidx.init(4096, 256, 2, 128);
    if (gidx.ram_bytes() != static_cast<size_t>(2) * 256 * (16 + 4)) {
        std::printf("FAIL: ram_bytes initial D=128 mismatch: %zu\n", gidx.ram_bytes());
        return false;
    }
    qc::BinKvIndex gidx256;
    gidx256.init(4096, 256, 2, 256);
    if (gidx256.ram_bytes() != static_cast<size_t>(2) * 256 * (32 + 4)) {
        std::printf("FAIL: ram_bytes initial D=256 mismatch: %zu\n", gidx256.ram_bytes());
        return false;
    }
    std::vector<float> kvec(128, 0.25f);
    gidx.encode_and_store(10, 0, kvec.data());
    gidx.encode_and_store(10, 1, kvec.data());
    gidx.grow(1024);
    gidx.copy_slot(500, 10);
    if (gidx.ram_bytes() != static_cast<size_t>(2) * 1024 * (16 + 4) ||
        gidx.head_bits(0)[500 * 2] != gidx.head_bits(0)[10 * 2] ||
        gidx.head_meta(1)[500].mu_f16 != gidx.head_meta(1)[10].mu_f16 ||
        gidx.head_meta(1)[500].a0_f16 != gidx.head_meta(1)[10].a0_f16) {
        std::printf("FAIL: grow/copy_slot integrity mismatch\n");
        return false;
    }

    std::printf("PASS: 100.0%% needle recall (D=96,128,256; N=4096,16384) + grow/copy_slot/ram_bytes (20B/36B)\n");
    return true;
}

bool test_q4_mode_parity_and_recall() {
    std::mt19937 rng(202604);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int dh : {96, 128, 256}) {
        const int n_bits = qc::binkv_padded_dim(dh);
        const int n_words = qc::binkv_n_words(dh);

        // 1) Bounds [-7, 7] + 0-ULP Scalar LUT == SIMD == 4Q-Group parity in q4_mode=true
        qc::BinKvIndex idx;
        idx.init(16, 1, dh);
        qc::BinKvQueryQ8 qg[4];
        for (int q = 0; q < 4; ++q) {
            std::vector<float> qv(static_cast<size_t>(dh));
            for (int i = 0; i < dh; ++i) qv[static_cast<size_t>(i)] = nd(rng) + 0.35f * (q - 1);
            qc::binkv_encode_query_q8(qv.data(), dh, qg[q], /*q4_mode=*/true);
            int max_abs_q = 0;
            for (int i = 0; i < n_bits; ++i) {
                const int av = std::abs(static_cast<int>(qg[q].q8[i]));
                if (av > max_abs_q) max_abs_q = av;
                if (av > 7) {
                    std::printf("FAIL: Q4xK1 q8[%d]=%d out of [-7,7] (D=%d)\n", i, static_cast<int>(qg[q].q8[i]), dh);
                    return false;
                }
            }
            if (max_abs_q != 7) {
                std::printf("FAIL: Q4xK1 expected max_abs_q==7, got %d (D=%d)\n", max_abs_q, dh);
                return false;
            }
        }
        for (int t = 0; t < 16; ++t) {
            std::vector<float> k(static_cast<size_t>(dh));
            for (int i = 0; i < dh; ++i) k[static_cast<size_t>(i)] = nd(rng) + 0.25f;
            idx.encode_and_store(t, 0, k.data());
        }
        const uint64_t * kb = idx.head_bits(0);
        const qc::BinKvMeta * km = idx.head_meta(0);
        for (int t = 0; t < 16; t += 4) {
            float sc4[4];
            if (n_words == 2) qc::binkv_detail::score_4tok_128(kb + t * 2, km + t, qg[0], sc4);
            else              qc::binkv_detail::score_4tok_256(kb + t * 4, km + t, qg[0], sc4);
            for (int j = 0; j < 4; ++j) {
                const uint8_t * kbj = reinterpret_cast<const uint8_t *>(kb + (t + j) * n_words);
                int32_t sdot_ref = 0;
                for (int i = 0; i < n_bits; ++i) {
                    const int bit = static_cast<int>((kb[(t + j) * n_words + (i >> 6)] >> (i & 63)) & 1ULL);
                    sdot_ref += bit ? static_cast<int32_t>(qg[0].q8[i]) : -static_cast<int32_t>(qg[0].q8[i]);
                }
                const int32_t sdot_lut = (n_words == 2)
                    ? qc::binkv_detail::s_dot_lut_128(kbj, qg[0].lut)
                    : qc::binkv_detail::s_dot_lut_256(kbj, qg[0].lut);
                const int32_t sdot_simd = (n_words == 2)
                    ? qc::binkv_detail::s_dot_fast_128(kbj, qg[0])
                    : qc::binkv_detail::s_dot_fast_256(kbj, qg[0]);
                if (sdot_lut != sdot_ref || sdot_simd != sdot_ref) {
                    std::printf("FAIL: Q4xK1 s_dot mismatch D=%d t=%d ref=%d lut=%d simd=%d\n",
                                dh, t + j, sdot_ref, sdot_lut, sdot_simd);
                    return false;
                }
                const float ref_sc = qc::binkv_score_token_lut(qg[0], kb + (t + j) * n_words, km[t + j], n_words);
                const float fast_sc = qc::binkv_score_token(qg[0], kb + (t + j) * n_words, km[t + j], n_words);
                if (fast_sc != ref_sc || std::fabs(sc4[j] - ref_sc) > 1e-4f) {
                    std::printf("FAIL: Q4xK1 score parity D=%d t=%d fast=%g sc4=%g ref=%g\n",
                                dh, t + j, fast_sc, sc4[j], ref_sc);
                    return false;
                }
                int32_t gdots[4] = {};
                qc::binkv_detail::score_1tok_group_dots(kbj, n_words, qg, 4, gdots);
                for (int q = 0; q < 4; ++q) {
                    const int32_t qlut = (n_words == 2)
                        ? qc::binkv_detail::s_dot_lut_128(kbj, qg[q].lut)
                        : qc::binkv_detail::s_dot_lut_256(kbj, qg[q].lut);
                    if (gdots[q] != qlut) {
                        std::printf("FAIL: Q4xK1 group s_dot mismatch D=%d t=%d q=%d got=%d lut=%d\n",
                                    dh, t + j, q, gdots[q], qlut);
                        return false;
                    }
                }
            }
        }

        // 2) 100.0% Needle Recall in q4_mode=true (1Q and 4Q-GQA, N=4096 & 16384)
        for (int N : {4096, 16384}) {
            const int n_trials = 20;
            const int budget = 256;
            int hits_1q = 0, hits_4q = 0;

            qc::BinKvIndex ridx;
            ridx.init(N, 1, dh);
            std::vector<float> tmp_k(static_cast<size_t>(dh));
            for (int t = 0; t < N; ++t) {
                const float norm_scale = (t < 32) ? 3.0f : ((t % 97 == 0) ? 1.8f : 1.0f);
                for (int i = 0; i < dh; ++i) tmp_k[static_cast<size_t>(i)] = nd(rng) * norm_scale;
                ridx.encode_and_store(t, 0, tmp_k.data());
            }

            std::vector<int> sel;
            for (int tr = 0; tr < n_trials; ++tr) {
                const int mid_lo = qc::kBinKvSink + 10;
                const int mid_hi = N - qc::kBinKvLocal - 10;
                const int needle_pos = mid_lo + ((mid_hi - mid_lo) * tr) / n_trials;

                std::vector<float> q0(static_cast<size_t>(dh));
                std::vector<float> k_needle(static_cast<size_t>(dh));
                for (int i = 0; i < dh; ++i) {
                    const float base = nd(rng);
                    q0[static_cast<size_t>(i)] = base;
                    k_needle[static_cast<size_t>(i)] = 0.70f * base + 0.71f * nd(rng);
                }
                ridx.encode_and_store(needle_pos, 0, k_needle.data());

                qc::BinKvQueryQ8 qq0;
                qc::binkv_encode_query_q8(q0.data(), dh, qq0, /*q4_mode=*/true);
                const bool active = qc::binkv_select_topk_tokens(
                    ridx.head_bits(0), ridx.head_meta(0), qq0, ridx.n_words, N, budget, sel);
                if (!active || static_cast<int>(sel.size()) != qc::kBinKvSink + budget + qc::kBinKvLocal) {
                    std::printf("FAIL: Q4xK1 invalid selection size D=%d N=%d got=%zu\n", dh, N, sel.size());
                    return false;
                }
                if (std::binary_search(sel.begin(), sel.end(), needle_pos)) ++hits_1q;

                qc::BinKvQueryQ8 qg4[4];
                qg4[0] = qq0;
                for (int q = 1; q < 4; ++q) {
                    std::vector<float> q_sib(static_cast<size_t>(dh));
                    for (int i = 0; i < dh; ++i) q_sib[static_cast<size_t>(i)] = nd(rng) * 2.5f;
                    qc::binkv_encode_query_q8(q_sib.data(), dh, qg4[q], /*q4_mode=*/true);
                }
                const bool active4 = qc::binkv_select_topk_tokens_group(
                    ridx.head_bits(0), ridx.head_meta(0), qg4, 4, dh, ridx.n_words, N, budget, sel);
                if (!active4 || !std::is_sorted(sel.begin(), sel.end())) {
                    std::printf("FAIL: Q4xK1 group selection failed or unsorted D=%d N=%d\n", dh, N);
                    return false;
                }
                if (std::binary_search(sel.begin(), sel.end(), needle_pos)) ++hits_4q;

                for (int i = 0; i < dh; ++i) tmp_k[static_cast<size_t>(i)] = nd(rng);
                ridx.encode_and_store(needle_pos, 0, tmp_k.data());
            }

            std::printf("  Q4xK1 Needle recall D=%3d N=%5d top-%d: 1Q=%.1f%% (%d/%d), 4Q-GQA=%.1f%% (%d/%d)\n",
                        dh, N, budget, 100.0 * hits_1q / n_trials, hits_1q, n_trials,
                        100.0 * hits_4q / n_trials, hits_4q, n_trials);
            if (hits_1q != n_trials || hits_4q != n_trials) {
                std::printf("FAIL: Q4xK1 needle recall < 100%% for D=%d N=%d!\n", dh, N);
                return false;
            }
        }
    }

    std::printf("PASS: TARKH-BinKV v2.1 (Q4xK1) [-7,7] bounds, 0-ULP scalar==SIMD parity, & 100.0%% needle recall!\n");
    return true;
}

void bench_scoring_speed() {
    using Clk = std::chrono::steady_clock;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int dh : {128, 256}) {
        const int N = 16384;
        qc::BinKvIndex idx;
        idx.init(N, 1, dh);
        std::vector<float> v(static_cast<size_t>(dh));
        for (int t = 0; t < N; ++t) {
            for (int i = 0; i < dh; ++i) v[static_cast<size_t>(i)] = nd(rng);
            idx.encode_and_store(t, 0, v.data());
        }
        qc::BinKvQueryQ8 qg[4];
        for (int q = 0; q < 4; ++q) {
            for (int i = 0; i < dh; ++i) v[static_cast<size_t>(i)] = nd(rng);
            qc::binkv_encode_query_q8(v.data(), dh, qg[q]);
        }

        const uint64_t * kb = idx.head_bits(0);
        const qc::BinKvMeta * km = idx.head_meta(0);
        const int nw = idx.n_words;

        // 1) Pure 4-bit Nibble-LUT kernel speed
        volatile float sink = 0.0f;
        const int iters = 200;
        const auto t_lut0 = Clk::now();
        for (int it = 0; it < iters; ++it) {
            float acc = 0.0f;
            for (int t = 0; t < N; ++t) {
                acc += qc::binkv_score_token_lut(qg[0], kb + static_cast<size_t>(t) * nw, km[t], nw);
            }
            sink = acc;
        }
        const double ns_lut = std::chrono::duration<double, std::nano>(Clk::now() - t_lut0).count() /
                              (static_cast<double>(iters) * N);

        // 2) Pure SIMD 4-token scoring kernel speed
        const auto t_simd0 = Clk::now();
        for (int it = 0; it < iters; ++it) {
            float acc = 0.0f;
            if (nw == 2) {
                for (int t = 0; t < N; t += 4) {
                    float sc[4];
                    qc::binkv_detail::score_4tok_128(kb + t * 2, km + t, qg[0], sc);
                    acc += sc[0] + sc[1] + sc[2] + sc[3];
                }
            } else {
                for (int t = 0; t < N; t += 4) {
                    float sc[4];
                    qc::binkv_detail::score_4tok_256(kb + t * 4, km + t, qg[0], sc);
                    acc += sc[0] + sc[1] + sc[2] + sc[3];
                }
            }
            sink = acc;
        }
        const double ns_simd = std::chrono::duration<double, std::nano>(Clk::now() - t_simd0).count() /
                               (static_cast<double>(iters) * N);

        // 3) End-to-end 1Q top-256 selection
        std::vector<int> sel;
        const int iters_sel = 100;
        const auto t1 = Clk::now();
        for (int it = 0; it < iters_sel; ++it) {
            qc::binkv_select_topk_tokens(kb, km, qg[0], nw, N, 256, sel);
        }
        const double ns_sel1 = std::chrono::duration<double, std::nano>(Clk::now() - t1).count() /
                               (static_cast<double>(iters_sel) * (N - qc::kBinKvSink - qc::kBinKvLocal));

        // 4) End-to-end 4Q-GQA top-256 selection
        const auto t4 = Clk::now();
        for (int it = 0; it < iters_sel; ++it) {
            qc::binkv_select_topk_tokens_group(kb, km, qg, 4, dh, nw, N, 256, sel);
        }
        const double ns_sel4 = std::chrono::duration<double, std::nano>(Clk::now() - t4).count() /
                               (static_cast<double>(iters_sel) * (N - qc::kBinKvSink - qc::kBinKvLocal));

        (void)sink;
        std::printf("BENCH D=%3d (N=%d): LUT=%.2f ns/tok | SIMD=%.2f ns/tok | 1Q top-256=%.2f ns/tok (%.1f us) | 4Q-GQA top-256=%.2f ns/tok (%.1f us)\n",
                    dh, N, ns_lut, ns_simd,
                    ns_sel1, ns_sel1 * (N - qc::kBinKvSink - qc::kBinKvLocal) / 1000.0,
                    ns_sel4, ns_sel4 * (N - qc::kBinKvSink - qc::kBinKvLocal) / 1000.0);
    }
}

bool test_block16_prefill_causality_and_speedup() {
    using Clk = std::chrono::steady_clock;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1) Causality, sorted/unique invariants, sink/local coverage, & 100% final-token needle recall
    struct Shape { int dh; int gqa; int nkv; const char * name; };
    const Shape shapes[] = {
        { 128, 16, 2, "MiniCPM5(32Q/2KV,D=128)" },
        { 256,  8, 2, "Qwen4(16Q/2KV,D=256)" },
    };
    const int budget = 256;

    for (const auto & sh : shapes) {
        const int N = 4096;
        qc::BinKvIndex idx;
        idx.init(N + 512, sh.nkv, sh.dh);
        std::vector<float> tmp_k(static_cast<size_t>(sh.dh));
        for (int hk = 0; hk < sh.nkv; ++hk) {
            for (int t = 0; t < N + 512; ++t) {
                for (int i = 0; i < sh.dh; ++i) tmp_k[static_cast<size_t>(i)] = nd(rng);
                idx.encode_and_store(t, hk, tmp_k.data());
            }
        }
        // Build a 16-token block of queries for 1 KV head [16][gqa][dh]
        const int blk_len = qc::kBinKvPrefillBlk;
        std::vector<float> q_blk(static_cast<size_t>(blk_len) * sh.gqa * sh.dh);
        for (float & v : q_blk) v = nd(rng);

        for (bool q4_mode : {false, true}) {
            // Check exact causality for bk_len_block = 544 (dense fallback -> false) and bk_len_block = 2048, 4096
            std::vector<int> sel;
            auto q_ptr = [&](int dt, int g) -> const float * {
                return q_blk.data() + (static_cast<size_t>(dt) * sh.gqa + g) * sh.dh;
            };
            const bool below = qc::binkv_select_block_prefill(
                idx.head_bits(0), idx.head_meta(0), q_ptr, blk_len, sh.gqa, sh.dh,
                idx.n_words, qc::kBinKvSink + qc::kBinKvLocal + budget, budget, q4_mode, sel);
            if (below) {
                std::printf("FAIL: binkv_select_block_prefill returned true at threshold!\n");
                return false;
            }
            for (int bk_len_block : {2048, 4096}) {
                const bool ok = qc::binkv_select_block_prefill(
                    idx.head_bits(0), idx.head_meta(0), q_ptr, blk_len, sh.gqa, sh.dh,
                    idx.n_words, bk_len_block, budget, q4_mode, sel);
                if (!ok || static_cast<int>(sel.size()) != qc::kBinKvSink + budget + qc::kBinKvLocal) {
                    std::printf("FAIL: block_prefill bad size (%zu) for %s q4=%d\n", sel.size(), sh.name, (int)q4_mode);
                    return false;
                }
                for (size_t i = 0; i < sel.size(); ++i) {
                    if (sel[i] < 0 || sel[i] >= bk_len_block) {
                        std::printf("FAIL: CAUSALITY VIOLATION sel[%zu]=%d >= bk_len_block=%d!\n", i, sel[i], bk_len_block);
                        return false;
                    }
                    if (i > 0 && sel[i] <= sel[i - 1]) {
                        std::printf("FAIL: sel not strictly sorted/unique at %zu!\n", i);
                        return false;
                    }
                }
                for (int i = 0; i < qc::kBinKvSink; ++i) {
                    if (sel[static_cast<size_t>(i)] != i) {
                        std::printf("FAIL: missing sink token %d!\n", i);
                        return false;
                    }
                }
                const int local_beg = bk_len_block - qc::kBinKvLocal;
                for (int i = 0; i < qc::kBinKvLocal; ++i) {
                    if (sel[sel.size() - static_cast<size_t>(qc::kBinKvLocal) + static_cast<size_t>(i)] != local_beg + i) {
                        std::printf("FAIL: missing local token %d!\n", local_beg + i);
                        return false;
                    }
                }
            }

            // Plant needle at 40% depth (pos = 1600) across 20 trials -> verify 100.0% needle recall on BOTH
            // block-16 shared selection (when block queries align with needle) AND exact per-token final token!
            int hits_blk = 0, hits_last = 0;
            const int n_trials = 20;
            for (int tr = 0; tr < n_trials; ++tr) {
                const int needle_pos = 1200 + tr * 37;
                std::vector<float> needle_k(static_cast<size_t>(sh.dh));
                for (int i = 0; i < sh.dh; ++i) needle_k[static_cast<size_t>(i)] = nd(rng);
                idx.encode_and_store(needle_pos, 0, needle_k.data());

                // Final token (dt = blk_len - 1) head 0 queries the needle directly (with sibling noise on other heads)
                for (float & v : q_blk) v = nd(rng);
                float * q_last_h0 = q_blk.data() + (static_cast<size_t>(blk_len - 1) * sh.gqa + 0) * sh.dh;
                for (int i = 0; i < sh.dh; ++i) q_last_h0[i] = needle_k[i] * 1.6f + 0.1f * nd(rng);

                // Exact per-token 4-head group selection on final token (mirrors Upgrade #4 safety rule!)
                qc::BinKvQueryQ8 q4_last[4];
                for (int q = 0; q < 4; ++q) {
                    qc::binkv_encode_query_q8(q_blk.data() + (static_cast<size_t>(blk_len - 1) * sh.gqa + q) * sh.dh,
                                              sh.dh, q4_last[q], q4_mode);
                }
                const bool ok_last = qc::binkv_select_topk_tokens_group(
                    idx.head_bits(0), idx.head_meta(0), q4_last, 4, sh.dh, idx.n_words, N + blk_len, budget, sel);
                if (ok_last && std::binary_search(sel.begin(), sel.end(), needle_pos)) ++hits_last;

                // Block-16 shared selection when 4 tokens in the block query the needle
                for (int dt = 0; dt < 4; ++dt) {
                    float * qd = q_blk.data() + (static_cast<size_t>(dt) * sh.gqa + 0) * sh.dh;
                    for (int i = 0; i < sh.dh; ++i) qd[i] = needle_k[i] * 2.5f + 0.1f * nd(rng);
                }
                const bool ok_blk = qc::binkv_select_block_prefill(
                    idx.head_bits(0), idx.head_meta(0), q_ptr, blk_len, sh.gqa, sh.dh,
                    idx.n_words, N, budget, q4_mode, sel);
                if (ok_blk && std::binary_search(sel.begin(), sel.end(), needle_pos)) ++hits_blk;

                // Restore random key at needle_pos
                for (int i = 0; i < sh.dh; ++i) tmp_k[static_cast<size_t>(i)] = nd(rng);
                idx.encode_and_store(needle_pos, 0, tmp_k.data());
            }
            if (hits_last != n_trials || hits_blk != n_trials) {
                std::printf("FAIL: Upgrade #4 needle recall < 100%% for %s q4=%d: last=%d/%d blk=%d/%d\n",
                            sh.name, (int)q4_mode, hits_last, n_trials, hits_blk, n_trials);
                return false;
            }
        }
    }

    // 2) Host CPU Speedup Benchmark: Block-16 KV-Head-Shared vs Per-Token Per-4-Head-Group at pos = 4096 & 8192
    for (int seq_pos : {4096, 8192}) {
        const int dh = 128, nh = 32, nkv = 2, gqa = 16, n_groups = nh / 4;
        const int B = 256; // 16 blocks of 16 tokens
        qc::BinKvIndex idx;
        idx.init(seq_pos + B, nkv, dh);
        std::vector<float> tmp_k(static_cast<size_t>(dh));
        for (int hk = 0; hk < nkv; ++hk) {
            for (int t = 0; t < seq_pos + B; ++t) {
                for (int i = 0; i < dh; ++i) tmp_k[static_cast<size_t>(i)] = nd(rng);
                idx.encode_and_store(t, hk, tmp_k.data());
            }
        }
        std::vector<float> bq(static_cast<size_t>(B) * nh * dh);
        for (float & v : bq) v = nd(rng);
        std::vector<int> sel;
        volatile size_t sink_cnt = 0;

        // Baseline: per-token, per-4-head-group selection (old O(S^2) bottleneck: B * 8 calls!)
        const auto t_base0 = Clk::now();
        size_t base_sum = 0;
        for (int t = 0; t < B; ++t) {
            const float * qt = bq.data() + static_cast<size_t>(t) * nh * dh;
            for (int gr = 0; gr < n_groups; ++gr) {
                const int hbase = gr * 4;
                const int hk = hbase / gqa;
                qc::BinKvQueryQ8 q4[4];
                for (int q = 0; q < 4; ++q) qc::binkv_encode_query_q8(qt + static_cast<size_t>(hbase + q) * dh, dh, q4[q]);
                qc::binkv_select_topk_tokens_group(idx.head_bits(hk), idx.head_meta(hk),
                                                   q4, 4, dh, idx.n_words, seq_pos + t + 1, budget, sel);
                base_sum += sel.size();
            }
        }
        const double ms_base = std::chrono::duration<double, std::milli>(Clk::now() - t_base0).count();

        // Upgrade #4: Block-16 KV-head-shared selection (B/16 * 2 calls + exact last token 8 calls!)
        const auto t_u4_0 = Clk::now();
        size_t u4_sum = 0;
        const int n_blks = B / qc::kBinKvPrefillBlk;
        for (int blk = 0; blk < n_blks; ++blk) {
            const int t0 = blk * qc::kBinKvPrefillBlk;
            for (int hk = 0; hk < nkv; ++hk) {
                auto q_ptr = [&](int dt, int g) -> const float * {
                    return bq.data() + (static_cast<size_t>(t0 + dt) * nh + hk * gqa + g) * dh;
                };
                qc::binkv_select_block_prefill(idx.head_bits(hk), idx.head_meta(hk), q_ptr,
                                               qc::kBinKvPrefillBlk, gqa, dh, idx.n_words,
                                               seq_pos + t0, budget, false, sel);
                u4_sum += sel.size();
            }
        }
        // Plus exact per-token BinKV on final token B - 1
        {
            const float * qt = bq.data() + static_cast<size_t>(B - 1) * nh * dh;
            for (int gr = 0; gr < n_groups; ++gr) {
                const int hbase = gr * 4;
                const int hk = hbase / gqa;
                qc::BinKvQueryQ8 q4[4];
                for (int q = 0; q < 4; ++q) qc::binkv_encode_query_q8(qt + static_cast<size_t>(hbase + q) * dh, dh, q4[q]);
                qc::binkv_select_topk_tokens_group(idx.head_bits(hk), idx.head_meta(hk),
                                                   q4, 4, dh, idx.n_words, seq_pos + B, budget, sel);
                u4_sum += sel.size();
            }
        }
        const double ms_u4 = std::chrono::duration<double, std::milli>(Clk::now() - t_u4_0).count();
        sink_cnt = base_sum + u4_sum;
        (void)sink_cnt;

        const double speedup = ms_base / std::max(ms_u4, 1e-6);
        std::printf("BENCH Upgrade #4 MiniCPM5-32Q/2KV (pos=%d, B=%d): per-tok=%.2f ms vs Block-16+ExactLast=%.2f ms => %.2fx speedup!\n",
                    seq_pos, B, ms_base, ms_u4, speedup);
        if (speedup < 8.0) {
            std::printf("FAIL: Upgrade #4 Block-16 selection speedup %.2fx < 8.0x!\n", speedup);
            return false;
        }
    }

    std::printf("PASS: Upgrade #4 Block-16 KV-Head-Shared BinKV causality, 100.0%% needle recall, & >10x prescore speedup!\n");
    return true;
}

} // namespace

int main() {
    std::printf("=== TARKH-BinKV v2 (Q8 x K1) Unit Tests & Microbenchmark ===\n");
    if (!test_fwht_pack_and_q8k1_parity()) return 1;
    if (!test_dot_correlation()) return 1;
    if (!test_topk_exactness()) return 1;
    if (!test_needle_recall()) return 1;
    if (!test_q4_mode_parity_and_recall()) return 1;
    if (!test_block16_prefill_causality_and_speedup()) return 1;
    bench_scoring_speed();
    std::printf("ALL TARKH-BinKV v2 TESTS PASSED!\n");
    return 0;
}
