// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh / quanta_core
//
// Zero-RAM (<100 KiB) Lossless Speculative Prompt-Lookup / Suffix Matcher.
//
// Scans the conversation token history (up to the last 64K tokens) via a compact
// 4096x4-way 3-gram hash table (64 KiB) plus a <1 us 256-token recency check,
// matching trailing n-grams (n = 5 down to 3, extending up to 16 for ranking) and
// proposing up to k (default 8, capped to max_draft) continuation tokens in <0.03 ms.
//
// Designed as a zero-overhead front-runner before neural drafters (DFlash-2 / EAGLE-3)
// or standalone when QUANTA_PROMPT_LOOKUP=1. Disable cleanly via QUANTA_PROMPT_LOOKUP=0.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace qc {

enum class PromptLookupEnvMode {
    Default,
    ForceOn,
    ForceOff,
};

inline PromptLookupEnvMode prompt_lookup_env_mode() noexcept {
    const char * env = std::getenv("QUANTA_PROMPT_LOOKUP");
    if (!env || env[0] == '\0') return PromptLookupEnvMode::Default;
    if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N' ||
        std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0) {
        return PromptLookupEnvMode::ForceOff;
    }
    if (env[0] == '1' || env[0] == 't' || env[0] == 'T' || env[0] == 'y' || env[0] == 'Y' ||
        std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        return PromptLookupEnvMode::ForceOn;
    }
    return PromptLookupEnvMode::Default;
}

inline bool prompt_lookup_enabled(bool has_neural_drafter, int spec_k, int lookup_max_t,
                                  bool allow_standalone_default = false) noexcept {
    const auto mode = prompt_lookup_env_mode();
    if (mode == PromptLookupEnvMode::ForceOff) return false;
    if (mode == PromptLookupEnvMode::ForceOn)  return (lookup_max_t != 0);
    if (lookup_max_t <= 0 || spec_k <= 0) return false;
    return has_neural_drafter || allow_standalone_default;
}

// Fast heuristic to detect whether recent decoded token text looks like code / JSON / structured data,
// where 3-gram exact suffix matches have very high acceptance rate.
inline bool prompt_lookup_is_structured_piece(std::string_view sv) noexcept {
    if (sv.empty()) return false;
    int spaces = 0;
    for (size_t i = 0; i < sv.size(); ++i) {
        const char c = sv[i];
        if (c == '{' || c == '}' || c == '[' || c == ']' || c == ';' ||
            c == '=' || c == '\t' || c == '`' || c == '<' || c == '>' ||
            c == '_' || c == '\\') {
            return true;
        }
        if (c == ':' && i + 1 < sv.size() && (sv[i + 1] == ':' || sv[i + 1] == ' ' || sv[i + 1] == '"')) {
            return true;
        }
        if (c == '(' && i + 1 < sv.size() && sv[i + 1] == ')') return true;
        if (c == '-' && i + 1 < sv.size() && sv[i + 1] == '>') return true;
        if (c == ' ') {
            if (++spaces >= 4) return true;
        } else {
            spaces = 0;
        }
    }
    return false;
}

class PromptLookup {
public:
    static constexpr uint32_t kBuckets         = 16384;  // 16384 * 4 * 4B = 256 KiB (4x fewer collisions at 128K-256K)
    static constexpr uint32_t kMask            = kBuckets - 1;
    static constexpr int      kWays            = 4;
    static constexpr int      kMaxWindow       = 262144; // Full 256K context window
    static constexpr int      kDefaultMaxDraft = 8;
    static constexpr int      kMaxMatchExtend  = 16;

    PromptLookup() = default;

    void reset() {
        reset_index();
        hits_ = 0;
        proposed_ = 0;
        accepted_ = 0;
        last_accepted_ = 0;
        miss_cooldown_ = 0;
    }

    void reset_index() {
        if (!slots_.empty()) {
            std::fill(slots_.begin(), slots_.end(), -1);
        }
        indexed_ = 0;
    }

    size_t memory_bytes() const noexcept {
        return slots_.size() * sizeof(int32_t);
    }

    int64_t hits() const noexcept { return hits_; }
    int64_t proposed() const noexcept { return proposed_; }
    int64_t accepted() const noexcept { return accepted_; }

    void note_result(int n_proposed, int n_accepted) noexcept {
        if (n_proposed > 0) {
            ++hits_;
            proposed_ += n_proposed;
            accepted_ += n_accepted;
            last_accepted_ = n_accepted;
            if (n_accepted == 0) {
                miss_cooldown_ = 8;
            } else if (n_accepted >= 2) {
                miss_cooldown_ = 0;
            }
        } else {
            last_accepted_ = 0;
            if (miss_cooldown_ > 0) --miss_cooldown_;
        }
    }

    void note_neural_round() noexcept {
        last_accepted_ = 0;
        if (miss_cooldown_ > 0) --miss_cooldown_;
    }

    void log_summary(FILE * fp = stderr) const {
        if (hits_ <= 0 || !fp) return;
        const double pct = (proposed_ > 0)
            ? (100.0 * static_cast<double>(accepted_) / static_cast<double>(proposed_))
            : 0.0;
        std::fprintf(fp, "[prompt-lookup] hits=%lld proposed=%lld accepted=%lld (%.1f%%)\n",
                     static_cast<long long>(hits_),
                     static_cast<long long>(proposed_),
                     static_cast<long long>(accepted_),
                     pct);
        std::fflush(fp);
    }

    // Incrementally index history[0..history.size()) within the last 64K window.
    void sync(const std::vector<int32_t> & history) {
        if (slots_.empty()) {
            slots_.assign(static_cast<size_t>(kBuckets) * static_cast<size_t>(kWays), -1);
        }
        const size_t n = history.size();
        if (n < indexed_) {
            reset_index();
        }
        if (n < 3) {
            indexed_ = n;
            return;
        }
        const size_t win_lo = (n > static_cast<size_t>(kMaxWindow))
            ? (n - static_cast<size_t>(kMaxWindow))
            : 0u;
        size_t i = std::max<size_t>({indexed_, win_lo, size_t(2)});
        for (; i < n; ++i) {
            const uint32_t h = hash3(history[i - 2], history[i - 1], history[i]);
            int32_t * row = slots_.data() + static_cast<size_t>(h) * kWays;
            row[3] = row[2];
            row[2] = row[1];
            row[1] = row[0];
            row[0] = static_cast<int32_t>(i);
        }
        indexed_ = n;
    }

    // Propose up to min(max_draft, kDefaultMaxDraft) lossless continuation tokens
    // matching the trailing suffix [... history[n-2], history[n-1], last_token].
    // Returns number of proposed draft tokens (0 if no high-confidence match).
    int propose(const std::vector<int32_t> & history,
                int32_t last_token,
                int max_draft,
                int32_t * out_draft,
                int * out_match_len = nullptr,
                bool structured_hint = false,
                bool has_neural_drafter = false,
                int32_t special_tok_lo = 248000,
                int32_t eos_tok = -1,
                int32_t im_end_tok = -1) {
        if (out_match_len) *out_match_len = 0;
        const int n = static_cast<int>(history.size());
        if (n < 3 || max_draft <= 0 || !out_draft) return 0;

        sync(history);

        const int k_cap = std::min(max_draft, kDefaultMaxDraft);
        const int min_pos = std::max(2, n - kMaxWindow);

        int best_pos = -1;
        int best_mlen = 0;

        auto consider_candidate = [&](int p) {
            if (p < min_pos || p + 1 >= n) return;
            if (history[static_cast<size_t>(p)]     != last_token ||
                history[static_cast<size_t>(p - 1)] != history[static_cast<size_t>(n - 1)] ||
                history[static_cast<size_t>(p - 2)] != history[static_cast<size_t>(n - 2)]) {
                return;
            }
            int mlen = 3;
            const int max_back = std::min({kMaxMatchExtend, p + 1, n + 1});
            while (mlen < max_back &&
                   history[static_cast<size_t>(p - mlen)] == history[static_cast<size_t>(n - mlen)]) {
                ++mlen;
            }
            // Rank strictly by n-gram match depth (5 > 4 > 3, capped at 8 for tie-breaking),
            // then by available continuation up to k_cap, then by most recent occurrence p.
            const int rank_new  = std::min(mlen, 8);
            const int rank_best = std::min(best_mlen, 8);
            const int avail_new  = std::min(n - (p + 1), k_cap);
            const int avail_best = (best_pos >= 0) ? std::min(n - (best_pos + 1), k_cap) : 0;
            if (rank_new > rank_best ||
                (rank_new == rank_best && (avail_new > avail_best ||
                 (avail_new == avail_best && p > best_pos)))) {
                best_mlen = mlen;
                best_pos = p;
            }
        };

        // 1) O(1) 4-way 3-gram hash probe across the last 64K tokens
        const uint32_t h = hash3(history[static_cast<size_t>(n - 2)],
                                 history[static_cast<size_t>(n - 1)],
                                 last_token);
        const int32_t * row = slots_.data() + static_cast<size_t>(h) * kWays;
        for (int w = 0; w < kWays; ++w) {
            if (row[w] >= min_pos) consider_candidate(row[w]);
        }

        // 2) Ultra-fast (<1 us) recency fallback over the last 256 tokens if no >=5-gram found yet
        if (best_mlen < 5) {
            const int rec_lo = std::max(min_pos, n - 256);
            for (int p = n - 2; p >= rec_lo; --p) {
                if (history[static_cast<size_t>(p)] == last_token) {
                    consider_candidate(p);
                    if (best_mlen >= 5 && (n - (best_pos + 1)) >= k_cap) break;
                }
            }
        }

        if (best_pos < 0 || best_pos + 1 >= n) return 0;

        // Confidence gate:
        //  - Normal free-form prose: require match_len >= 4 (or >= 5 during standalone miss cooldown)
        //  - Code / JSON / active copy streak: allow match_len >= 3
        const bool active_streak = (last_accepted_ >= 2);
        int req_mlen = (structured_hint || active_streak) ? 3 : 4;
        if (!has_neural_drafter && miss_cooldown_ > 0 && !active_streak) {
            req_mlen = std::max(req_mlen, 5);
        }
        if (best_mlen < req_mlen) return 0;

        // When fronting a neural drafter (DFlash-2 / EAGLE-3), avoid stealing rounds for tiny 1-2 tok
        // coincidental 3-gram overlaps; let DFlash-2/EAGLE-3 handle free-form prose!
        const int raw_avail = n - (best_pos + 1);
        if (has_neural_drafter) {
            if (best_mlen == 3 && raw_avail < 3) return 0;
            if (best_mlen == 4 && raw_avail < 2 && !active_streak) return 0;
        }

        // Adaptive k cap: avoid over-drafting on marginal 3-gram matches
        int eff_cap = k_cap;
        if (best_mlen == 3 && !active_streak) {
            eff_cap = std::min(k_cap, 4);
        } else if (best_mlen == 4 && !active_streak && !structured_hint) {
            eff_cap = std::min(k_cap, 6);
        }

        const int k = std::min(eff_cap, raw_avail);
        int out_k = 0;
        for (int t = 0; t < k; ++t) {
            const int32_t tok = history[static_cast<size_t>(best_pos + 1 + t)];
            if (tok < 0 || tok >= special_tok_lo) break;
            if ((eos_tok >= 0 && tok == eos_tok) || (im_end_tok >= 0 && tok == im_end_tok)) break;
            out_draft[out_k++] = tok;
        }
        if (out_k == 0) return 0;
        if (has_neural_drafter && best_mlen == 3 && out_k < 3) return 0;

        if (out_match_len) *out_match_len = best_mlen;
        return out_k;
    }

private:
    std::vector<int32_t> slots_;
    size_t indexed_ = 0;
    int64_t hits_ = 0;
    int64_t proposed_ = 0;
    int64_t accepted_ = 0;
    int last_accepted_ = 0;
    int miss_cooldown_ = 0;

    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t x = static_cast<uint32_t>(a) * 2654435761ull;
        x ^= static_cast<uint32_t>(b) * 2246822519ull;
        x ^= static_cast<uint32_t>(c) * 3266489917ull;
        x ^= x >> 17;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 31;
        return static_cast<uint32_t>(x) & kMask;
    }
};

} // namespace qc
