#include "sam_drafter.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

static int naive_longest_suffix(const std::vector<int32_t> & h, int32_t last_tok, int & best_pos) {
    const int n = static_cast<int>(h.size());
    best_pos = -1;
    int best_len = 0;
    for (int p = 0; p + 1 < n; ++p) {
        if (h[p] != last_tok) continue;
        int ml = 1;
        while (ml < 12 && p - ml >= 0 && n - ml >= 0 && h[p - ml] == h[n - ml]) ++ml;
        if (ml > best_len || (ml == best_len && p > best_pos)) {
            best_len = ml;
            best_pos = p;
        }
    }
    return best_len;
}

int main() {
    // 1. Exact match & recency preference
    {
        qc::SamDrafter sam;
        std::vector<int32_t> h = {10, 20, 30, 40, 50, 99, 10, 20, 30, 77, 88, 99, 10, 20};
        int32_t out[16];
        int mlen = 0;
        int n = sam.propose(h, 30, 8, out, &mlen, true, false);
        assert(mlen == 4); // exact match [99, 10, 20, 30]!
        assert(n >= 2);
        // Should pick the MOST RECENT continuation [77, 88, ...] over [40, 50, ...]
        assert(out[0] == 77 && out[1] == 88);
    }

    // 2. Clone stress + randomized oracle verification against naive suffix matcher
    {
        qc::SamDrafter sam;
        std::mt19937 rng(42);
        std::uniform_int_distribution<int32_t> dist(1, 5); // small alphabet => maximal SAM cloning!
        std::vector<int32_t> h;
        for (int step = 0; step < 600; ++step) {
            int32_t tok = dist(rng);
            if (h.size() >= 4) {
                int32_t out[16];
                int mlen = 0;
                int nd = sam.propose(h, tok, 8, out, &mlen, true, false);
                int npos = -1;
                int nlen = naive_longest_suffix(h, tok, npos);
                if (nd > 0) {
                    assert(mlen >= 2 && mlen <= 12);
                    assert(mlen <= nlen);
                    // Verify EVERY proposed draft token actually follows an exact mlen-suffix match in h!
                    bool found_witness = false;
                    const int hn = static_cast<int>(h.size());
                    for (int p = 0; p + nd < hn; ++p) {
                        if (h[p] != tok) continue;
                        bool ok = true;
                        for (int k = 1; k < mlen; ++k) {
                            if (p - k < 0 || h[p - k] != h[hn - k]) { ok = false; break; }
                        }
                        if (!ok) continue;
                        for (int j = 0; j < nd; ++j) {
                            if (h[p + 1 + j] != out[j]) { ok = false; break; }
                        }
                        if (ok) { found_witness = true; break; }
                    }
                    assert(found_witness);
                }
            }
            h.push_back(tok);
        }
    }

    // 3. 256K O(1) throughput stress test
    {
        qc::SamDrafter sam;
        std::vector<int32_t> h;
        h.reserve(262144);
        std::mt19937 rng(1337);
        std::uniform_int_distribution<int32_t> vocab(1, 16000);
        for (int i = 0; i < 262133; ++i) {
            if (i > 100 && (i % 64) < 12) h.push_back(h[i - 64]);
            else h.push_back(vocab(rng));
        }
        // Append an exact 11-token prefix from position 50000 so querying h[50011] matches length 12!
        for (int k = 0; k < 11; ++k) h.push_back(h[50000 + k]);
        auto t0 = std::chrono::steady_clock::now();
        sam.sync(h);
        auto t1 = std::chrono::steady_clock::now();
        double sync_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        int32_t out[16];
        int mlen = 0;
        auto q0 = std::chrono::steady_clock::now();
        int hits = 0;
        for (int i = 0; i < 1000; ++i) {
            int nd = sam.propose(h, h[50011], 12, out, &mlen, true, true);
            if (nd > 0) ++hits;
        }
        auto q1 = std::chrono::steady_clock::now();
        double q_us = std::chrono::duration<double, std::micro>(q1 - q0).count() / 1000.0;
        std::printf("[test_sam_drafter] PASS: 256K sync=%.1f ms (%.2f us/tok, states=%zu) | 1K queries=%.2f us/query (hits=%d, mlen=%d)\n",
                    sync_ms, sync_ms * 1000.0 / 262144.0, sam.num_states(), q_us, hits, mlen);
        assert(hits == 1000 && mlen == 12 && out[0] == h[50012] && out[11] == h[50023]);
    }
    return 0;
}
