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

    // 4. Tarkh-Spec v3 Weapon #3a: Edit-Aware SAM rename discovery, substitution & auto-eviction
    {
        qc::SamDrafter sam;
        // Source code block with two distinct functions referencing [501, 502] ("retry_count") and literal 30 -> 45
        std::vector<int32_t> h = {
            10, 11, 12, 13, 14, 15, 501, 502, 20, 21, 22, 23, 24, 25, 30, 26, 27, 28,
            70, 71, 72, 73, 74, 75, 501, 502, 80, 81, 82, 83, 84, 85, 30, 86, 87, 88,
            // Start of refactored assistant output: function 1 matches [10..15]
            10, 11, 12, 13, 14
        };
        int32_t out[32];
        int mlen = 0;
        // Round 1: SAM proposes verbatim [501, 502, 20, 21, 22, 23, 24, 25, 30, ...]
        int nd = sam.propose(h, 15, 16, out, &mlen, false, true);
        assert(nd >= 6 && out[0] == 501 && out[1] == 502);
        // Target rejects at pos 0 (emits 601 instead of 501), then generates 602, 20, 21, 22, 23!
        h.push_back(15);
        sam.note_result(nd, 0);
        h.push_back(601); h.push_back(602);
        h.push_back(20); h.push_back(21); h.push_back(22);
        // Round 2: SAM resumes verbatim match on [20, 21, 22, 23] -> discovers rule [501, 502] -> [601, 602]!
        nd = sam.propose(h, 23, 16, out, &mlen, false, true);
        assert(sam.active_edit_rules() == 1);
        assert(nd >= 3 && out[0] == 24 && out[1] == 25 && out[2] == 30);
        // Target accepts [24, 25], rejects 30 (emits 45 instead), then enters function 2 [26, 27, 28, 70..74]
        h.push_back(23); h.push_back(24); h.push_back(25);
        sam.note_result(nd, 2);
        h.push_back(45);
        for (int32_t t : {26, 27, 28, 70, 71, 72, 73, 74}) h.push_back(t);
        // Round 3: SAM resumes on [70..75] (unique to function 2!) -> discovers 2nd rule [30]->[45] AND substitutes BOTH!
        nd = sam.propose(h, 75, 16, out, &mlen, false, true);
        assert(sam.active_edit_rules() == 2);
        assert(nd >= 10);
        assert(out[0] == 601 && out[1] == 602); // [501, 502] -> [601, 602] substituted!
        assert(out[2] == 80 && out[7] == 85 && out[8] == 45); // [30] -> [45] substituted!
        sam.note_result(nd, nd);
        assert(sam.edit_rule_hits() == 1);

        // Verify auto-eviction: repeated rejections at pos 0 on rule-substituted draft evict rule [501, 502]->[601, 602]!
        for (int fail = 0; fail < 5; ++fail) {
            int n2 = sam.propose(h, 75, 16, out, &mlen, false, true);
            if (n2 > 0) sam.note_result(n2, 0);
        }
        assert(sam.active_edit_rules() == 1); // [501, 502] evicted, [30]->[45] untouched!
        std::printf("[test_sam_drafter] PASS: Edit-Aware SAM (2-tok & 1-tok rename discovery + substitution + eviction)\n");
    }
    return 0;
}
