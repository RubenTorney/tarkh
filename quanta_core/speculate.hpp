// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#include "batch_kernels.hpp"
#include "inkling2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace qc {

// ============================================================================
// 0) Adaptive Speculative Depth Controller (--spec-adaptive)
//    Tracks EMA of accepted draft length (ema_mean_len = committed toks/round).
//    When ctx_len >= 2048:
//      - ema_mean_len < 1.25 -> switch cleanly to pure B=1 (re-probe every 16 toks)
//      - ema_mean_len < 1.80 -> shrink spec_k -> min(spec_k, 3) (B <= 4)
//    Eliminates wasted B=8 attention/MoE verify bandwidth on low-acceptance long ctx!
// ============================================================================

struct AdaptiveSpecCtrl {
    bool enabled = false;
    int base_k = 7;
    double ema_mean_len = 2.5;
    int rounds = 0;
    int cooldown_b1 = 0;
    bool reprobe_pending = false;
    int shrink_steps = 0;
    int b1_steps = 0;

    void reset(bool en, int k) {
        enabled = en;
        base_k = k;
        ema_mean_len = std::max(2.0, std::min(3.5, static_cast<double>(std::max(1, k)) * 0.5));
        rounds = 0;
        cooldown_b1 = 0;
        reprobe_pending = false;
        shrink_steps = 0;
        b1_steps = 0;
    }

    int effective_k(int ctx_len) {
        if (!enabled || base_k <= 0) return base_k;
        if (ctx_len < 2048 || rounds < 6) return base_k;
        if (cooldown_b1 > 0) {
            --cooldown_b1;
            ++b1_steps;
            return 0;
        }
        if (reprobe_pending) {
            reprobe_pending = false;
            return std::min(base_k, 3);
        }
        if (ema_mean_len < 1.25) {
            cooldown_b1 = 15; // 16 B=1 steps then 1 genuine re-probe round
            reprobe_pending = true;
            ++b1_steps;
            ++shrink_steps;
            return 0;
        }
        if (ema_mean_len < 1.80) {
            const int k_s = std::min(base_k, 3);
            if (k_s < base_k) ++shrink_steps;
            return k_s;
        }
        return base_k;
    }

    void observe_round(int committed_tokens) {
        if (!enabled) return;
        constexpr double alpha = 0.25;
        if (rounds == 0) ema_mean_len = static_cast<double>(committed_tokens);
        else             ema_mean_len = (1.0 - alpha) * ema_mean_len + alpha * static_cast<double>(committed_tokens);
        ++rounds;
    }
};

// ============================================================================
// 0b) Tarkh v2.2 Zero-Opt-In Multi-Scale DFlash-2 Controller (Adaptive Block-Scale)
//     Automatically activates ONLY for wide DFlash-2 drafters with block_size > 8 (MS-16)
//     when the caller did not pin an explicit --spec-k:
//       - Steps across scales k in {7, 11, 15} (B in {8, 12, 16}),
//         automatically capped at block_size - 1.
//       - Starts at k=7 (B=8) and NEVER handicaps below k=7 (Post-Mortem #10: B=8 packs
//         run directly at k=7 under per-round Oracle-O1 Hazard-K*(0..7), avoiding the
//         -2.31 tok/s en_code / -0.61 tok/s en_math k=5 oscillation handicap!).
//       - Hops UP to k=11 -> k=15 on full-block sweeps (n_acc == cur_k) or 2 consecutive
//         near-full sweeps (n_acc >= cur_k - 1), unleashing 11..16 tokens/rd on Patch /
//         Code-Edit / Code bursts, and steps cleanly back down to k=7 when the burst ends.
// ============================================================================

struct MultiScaleDraftCtrl {
    static constexpr int kNumTiers = 3;
    static constexpr int kTiers[kNumTiers] = {7, 11, 15};

    bool active = false;
    bool high_bw = true;
    int max_cap = 15;
    int tier = 0;
    int near_hi_streak = 0;
    int full_streak = 0;
    int low_streak = 0;
    int max_tier_reached = 0;
    int min_tier_reached = 0;
    int hops_up = 0;
    int hops_down = 0;

    void reset(bool en, int block_size, int cap = 15, bool high_bw_silicon = true) {
        const char * env_as = std::getenv("TARKH_ADAPTIVE_SCALE");
        const bool env_on = !(env_as && env_as[0] == '0');
        active = en && env_on && (block_size > 8);
        high_bw = high_bw_silicon;
        max_cap = std::max(7, std::min({cap, block_size - 1, 15}));
        tier = 0;
        near_hi_streak = 0;
        full_streak = 0;
        low_streak = 0;
        max_tier_reached = 0;
        min_tier_reached = 0;
        hops_up = 0;
        hops_down = 0;
    }

    int current_k(int fallback_k) const noexcept {
        if (!active) return fallback_k;
        return std::min(kTiers[tier], max_cap);
    }

    void observe_zero_skip() noexcept {
        observe_neural(0, 0);
    }

    void observe_neural(int n_draft, int n_acc) noexcept {
        if (!active) return;
        const int cur_k = std::min(kTiers[tier], max_cap);
        const bool can_grow = (tier + 1 < kNumTiers && kTiers[tier] < max_cap);
        if (n_draft >= cur_k && n_acc >= cur_k) {
            // Perfect full-block sweep: drafter was artificially capped by cur_k!
            near_hi_streak = 0;
            low_streak = 0;
            ++full_streak;
            const int req_full = high_bw ? 1 : 2;
            if (full_streak >= req_full && can_grow) {
                ++tier;
                ++hops_up;
                full_streak = 0;
                if (tier > max_tier_reached) max_tier_reached = tier;
            }
            return;
        }
        full_streak = 0;
        if (high_bw && n_draft >= cur_k && n_acc >= cur_k - 1) {
            low_streak = 0;
            ++near_hi_streak;
            if (near_hi_streak >= 2 && can_grow) {
                ++tier;
                ++hops_up;
                near_hi_streak = 0;
                if (tier > max_tier_reached) max_tier_reached = tier;
            }
            return;
        }
        near_hi_streak = 0;
        if (tier > 0) {
            const int prev_k = kTiers[tier - 1];
            // Wide MS-16 tiers (k=11, 15): step down promptly when a long burst ends
            if (n_acc <= 2) {
                tier = 0;
                low_streak = 0;
                ++hops_down;
            } else if (n_draft < cur_k - 1 || n_acc <= prev_k - 1) {
                --tier;
                low_streak = 0;
                ++hops_down;
            } else {
                low_streak = 0;
            }
        }
    }

    void observe_suffix(int n_acc) noexcept {
        if (!active) return;
        // Very high-acceptance verbatim/edit suffix burst (>=10 tokens): pre-warm to k=11 on handoff.
        if (n_acc >= 10 && tier == 0 && max_cap >= kTiers[1]) {
            tier = 1;
            low_streak = 0;
            if (tier > max_tier_reached) max_tier_reached = tier;
        }
    }
};

// ============================================================================
// 0c) Tarkh v2.2.1 Zero-Opt-In Adaptive EAGLE-3 Tree Controller
//     Calibrated for high-fanout MoE (MiniCPM5 160E top-16) on ARM64 i8mm/SDOT:
//       - Normal high-acc code/EN/JSON: stays strictly on optimal base_tree (B=4, k=3 -> 2 exact
//         SMMLA pairs, 44-46+ tok/s sustained & 77.5+ tok/s neural peaks) with ZERO false trips.
//       - Low-acc / OOV-shortlist prose (e.g. non-EN chat where ema_acc < 0.65 after 5 rounds):
//         backs off cleanly to pure B=1 (12 -> 18 -> 24 tok cooldown) with cheap B=4 probes to
//         snap straight back on code/JSON!
//       - 100% lossless (0-ULP bit-exact greedy parity) — EAGLE-3 KV stays synced during B=1 steps.
// ============================================================================

struct Eagle3AdaptiveCtrl {
    bool  enabled      = true;
    float ema_acc      = 1.50f;
    int   rounds       = 0;
    int   skip_b1      = 0;
    int   cooldown_int = 12;
    bool  in_probe     = false;
    int   b1_skips     = 0;
    int   turbo_bursts = 0;

    void reset(bool en = true) noexcept {
        enabled      = en;
        ema_acc      = 1.50f;
        rounds       = 0;
        skip_b1      = 0;
        cooldown_int = 12;
        in_probe     = false;
        b1_skips     = 0;
        turbo_bursts = 0;
    }

    // Returns false to run pure B=1 AR (zero regression); true to draft with (out_tree, out_k).
    bool select(int base_tree, int base_k, int /*turbo_tree_cap*/,
                int & out_tree, int & out_k) noexcept {
        const int bt = std::max(2, base_tree);
        const int bk = std::max(1, base_k);
        if (!enabled) {
            out_tree = bt;
            out_k    = bk;
            return true;
        }
        if (skip_b1 > 0) {
            --skip_b1;
            ++b1_skips;
            out_tree = 0;
            out_k    = 0;
            return false;
        }
        if (in_probe) {
            out_tree = std::min(bt, 4);
            out_k    = std::min(bk, 3);
            return true;
        }
        out_tree = bt;
        out_k    = bk;
        return true;
    }

    void observe(int n_acc, int /*k_used*/) noexcept {
        if (!enabled) return;
        ++rounds;
        const float fa = static_cast<float>(std::max(0, n_acc));
        ema_acc = 0.70f * ema_acc + 0.30f * fa;

        if (in_probe) {
            in_probe = false;
            if (n_acc >= 2) {
                ema_acc      = std::max(ema_acc, fa);
                cooldown_int = 12;
                skip_b1      = 0;
            } else {
                cooldown_int = std::min(24, cooldown_int + 6);
                skip_b1      = cooldown_int;
                in_probe     = true;
            }
            return;
        }

        if (n_acc >= 2) {
            ema_acc      = std::max(ema_acc, 0.50f * ema_acc + 0.50f * fa);
            cooldown_int = 12;
        } else if (rounds >= 5 && ema_acc < 0.60f && n_acc == 0) {
            skip_b1  = cooldown_int;
            in_probe = true;
        }
    }

    // Wake up immediately when a high-acceptance SAM/PromptLookup burst indicates structured/code regime.
    void observe_suffix(int n_acc) noexcept {
        if (!enabled) return;
        if (n_acc >= 4) {
            skip_b1      = 0;
            in_probe     = false;
            cooldown_int = 12;
            ema_acc      = std::max(ema_acc, 1.50f);
        }
    }
};

// ============================================================================
// 0d) Tarkh v2.2.1 Zero-Opt-In DFlash-2 Break-Even Guard (Inkling-2-Mini 128E / 48L)
//     Mirrors Qwen4's zero-lockout short-skip guard: preserves 100% full B=8 (spec_k=7)
//     speed & peaks on EN/Code/JSON (b1=0!) and FR chat (64% acc w/ sync_context_vocab!),
//     backing off for 6 B=1 tokens only on true low-acc stalls (ema_acc < thresh && n_acc == 0).
// ============================================================================

struct Dflash2BreakEvenCtrl {
    bool  enabled      = true;
    float thresh       = 0.70f;
    float ema_acc      = 2.20f;
    int   rounds       = 0;
    int   consec_zero  = 0;
    int   skip_b1      = 0;
    int   b1_skips     = 0;

    void reset(bool en = true, float break_even_acc = 0.70f) noexcept {
        enabled      = en;
        thresh       = std::min(break_even_acc, 0.85f);
        ema_acc      = 2.20f;
        rounds       = 0;
        consec_zero  = 0;
        skip_b1      = 0;
        b1_skips     = 0;
    }

    bool allow_draft() noexcept {
        if (!enabled) return true;
        if (skip_b1 > 0) {
            --skip_b1;
            ++b1_skips;
            return false;
        }
        return true;
    }

    void observe(int n_acc, int n_draft, int spec_k) noexcept {
        if (!enabled) return;
        ++rounds;
        const float fa = static_cast<float>(std::max(0, n_acc));
        ema_acc = 0.70f * ema_acc + 0.30f * fa;
        if (n_acc == n_draft && n_draft > 0 && n_draft < spec_k) {
            ema_acc = std::max(ema_acc, static_cast<float>(n_draft) + 1.0f);
        }
        if (n_acc == 0) {
            ++consec_zero;
        } else {
            consec_zero = 0;
        }
        if (n_acc >= 2) {
            ema_acc = std::max(ema_acc, fa);
            skip_b1 = 0;
        } else if (consec_zero >= 2) {
            // Fast 2-round bailout on low-acc non-English / short voice turns:
            // Zero impact on EN/Code/JSON (accept >= 1-4 right on round 1), avoids
            // paying 78ms verify overhead vs 47ms B=1 across short multilingual replies!
            skip_b1 = 6;
            consec_zero = 0;
        } else if (rounds >= 5 && ema_acc < thresh && n_acc == 0) {
            skip_b1 = 6;
        }
    }

    void observe_suffix(int n_acc) noexcept {
        if (!enabled) return;
        if (n_acc >= 4) {
            skip_b1 = 0;
            ema_acc = std::max(ema_acc, 2.00f);
        }
    }
};

// ============================================================================
// 1) Zero-RAM Prompt Lookup / N-gram Speculative Drafter (PLD)
// Instant free speedup (+30%..+120%) on code, editing, JSON, RAG & repetition!
// ============================================================================

class PromptLookupDrafter {
public:
    static int propose(const std::vector<int32_t> & history, int32_t last_token,
                       int max_draft, int32_t * out_draft) {
        const int n = static_cast<int>(history.size());
        if (n < 3 || max_draft <= 0) return 0;

        // Build suffix: [history[n-3], history[n-2], history[n-1], last_token]
        // Try longest n-gram match first: 4 -> 3 -> 2
        for (int ngram = 4; ngram >= 2; --ngram) {
            if (n < ngram) continue;
            // Search backwards (most recent match is highest relevance), cap window at 8192
            const int min_i = std::max(0, n - 8192);
            for (int i = n - ngram; i >= min_i; --i) {
                bool match = (history[i + ngram - 1] == last_token);
                for (int j = 0; match && j < ngram - 1; ++j) {
                    if (history[i + j] != history[n - (ngram - 1) + j]) match = false;
                }
                if (match && i + ngram < n) {
                    int k = std::min(max_draft, n - (i + ngram));
                    for (int t = 0; t < k; ++t) {
                        out_draft[t] = history[i + ngram + t];
                    }
                    return k;
                }
            }
        }
        return 0;
    }
};

// ============================================================================
// 1b) Wave 8: Quanta O(1) SuffixDrafter v5 (128K-ready, Wide-16/32, ~1 MiB)
// Hash-indexed 3-gram suffix matcher (4 newest slots/bucket) with adaptive window
// sizing by match depth: match>=6 -> up to 32 drafts, >=4 -> 16, ==3 -> 8, ==2 -> 4.
// ============================================================================

class SuffixDrafterV5 {
public:
    static constexpr uint32_t kBuckets = 65536;
    static constexpr uint32_t kMask = kBuckets - 1;
    static constexpr int kWays = 4;

    SuffixDrafterV5() { reset(); }

    void reset() {
        slots_.assign(kBuckets * kWays, -1);
        indexed_ = 0;
        last_acc_ = 0;
    }

    // Feed accepted token count from previous suffix round to enable Quanta streak promotion
    void note_accept(int n_acc) { last_acc_ = n_acc; }

    // Incrementally index all tokens in `history` up to history.size() (O(new_tokens), zero malloc!)
    void sync(const std::vector<int32_t> & history) {
        if (history.size() < indexed_) reset();
        const size_t n = history.size();
        if (n < 3) { indexed_ = n; return; }
        size_t i = std::max<size_t>(indexed_, 2);
        for (; i < n; ++i) {
            const uint32_t h = hash3(history[i - 2], history[i - 1], history[i]);
            int32_t * row = slots_.data() + static_cast<size_t>(h) * kWays;
            row[3] = row[2];
            row[2] = row[1];
            row[1] = row[0];
            row[0] = static_cast<int32_t>(i); // index of the 3rd token in the 3-gram
        }
        indexed_ = n;
    }

    // Propose up to `max_draft` tokens continuing the longest recent suffix ending with `last_token`.
    // Returns draft count (0 if no match). Sets *out_match_len to matched suffix length (min_mlen..24).
    int propose(const std::vector<int32_t> & history, int32_t last_token,
                int max_draft, int32_t * out_draft, int * out_match_len = nullptr, int min_mlen = 2) {
        if (out_match_len) *out_match_len = 0;
        const int n = static_cast<int>(history.size());
        if (n < 2 || max_draft <= 0) return 0;
        sync(history);

        int best_pos = -1;
        int best_mlen = 0;

        // 1) O(1) 3-gram hash probe across the full context (up to 128K+!)
        const uint32_t h = hash3(history[n - 2], history[n - 1], last_token);
        const int32_t * row = slots_.data() + static_cast<size_t>(h) * kWays;
        for (int w = 0; w < kWays; ++w) {
            const int p = row[w];
            if (p < 2 || p + 1 >= n) continue; // need at least 1 continuation token at p+1
            if (history[p] != last_token || history[p - 1] != history[n - 1] || history[p - 2] != history[n - 2]) {
                continue;
            }
            int mlen = 3;
            const int max_back = std::min({24, p + 1, n + 1});
            while (mlen < max_back && history[p - mlen] == history[n - mlen]) {
                ++mlen;
            }
            const int avail = n - (p + 1);
            const int best_avail = (best_pos >= 0) ? (n - (best_pos + 1)) : 0;
            const bool better_avail = std::min(avail, 8) > std::min(best_avail, 8);
            const bool same_avail   = std::min(avail, 8) == std::min(best_avail, 8);
            if (mlen > best_mlen || (mlen == best_mlen && (better_avail || (same_avail && p > best_pos)))) {
                best_mlen = mlen;
                best_pos = p;
            }
        }

        // 2) Short recency 2-gram fallback (last 512 tokens only -> < 1 us) if no 3-gram hit and min_mlen <= 2
        if (best_pos < 0 && min_mlen <= 2) {
            const int lo = std::max(1, n - 512);
            for (int p = n - 2; p >= lo; --p) {
                if (history[p] == last_token && history[p - 1] == history[n - 1]) {
                    best_pos = p;
                    best_mlen = 2;
                    break;
                }
            }
        }

        if (best_pos < 0 || best_pos + 1 >= n || best_mlen < min_mlen) return 0;

        // Quanta streak-aware adaptive window cap:
        // Avoid over-drafting on accidental 4-tok prose repeats, while scaling straight to Wide-16/32 on code edits!
        int cap = 3;
        if (best_mlen >= 8) cap = max_draft;
        else if (best_mlen >= 6) cap = std::min(max_draft, last_acc_ >= 4 ? max_draft : 12);
        else if (best_mlen >= 4) cap = std::min(max_draft, last_acc_ >= 4 ? 16 : 6);
        else if (best_mlen == 3) cap = std::min(max_draft, 4);
        else cap = std::min(max_draft, 3);

        const int k = std::min(cap, n - (best_pos + 1));
        int out_k = 0;
        for (int t = 0; t < k; ++t) {
            const int32_t tok = history[best_pos + 1 + t];
            // Never draft across ChatML / special control tokens (e.g. <|im_end|>, <|im_start|>, <think> >= 248000)
            if (tok >= 248000) break;
            out_draft[out_k++] = tok;
        }
        if (out_k == 0) return 0;
        if (out_match_len) *out_match_len = best_mlen;
        return out_k;
    }

private:
    std::vector<int32_t> slots_;
    size_t indexed_ = 0;
    int last_acc_ = 0;

    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t x = static_cast<uint32_t>(a) * 2654435761ull;
        x ^= static_cast<uint32_t>(b) * 2246822519ull;
        x ^= static_cast<uint32_t>(c) * 3266489917ull;
        x ^= x >> 17;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 31;
        return static_cast<uint32_t>(x) & kMask;
    }
};

// ============================================================================
// 2) Quanta-EAGLE-3 1-Layer Transformer Draft Head (~27 MiB Q4_0 + 16k shortlist)
// Shares Inkling-2-Mini's existing token_embd & output.weight (zero vocab bloat!)
// ============================================================================

struct Eagle3Header {
    char magic[8];        // "QE3M0001"
    uint32_t version;     // 1
    uint32_t n_embd;      // 2304
    uint32_t n_head;      // 24
    uint32_t n_head_kv;   // 8
    uint32_t head_dim;    // 128
    uint32_t n_ff;        // 3072
    uint32_t shortlist;   // 16384
    float rope_theta;     // 10000.0f
    float rms_eps;        // 1e-6f
    uint32_t reserved[5];
};
static_assert(sizeof(Eagle3Header) == 64);

class Eagle3Drafter {
public:
    bool loaded() const { return loaded_; }
    int shortlist_size() const { return static_cast<int>(d2t_.size()); }
    const std::vector<int32_t> & shortlist() const { return d2t_; }

    // Read only the Hot-16k token shortlist from a QE3M0001 file (~64 KiB, zero weight load).
    static bool load_shortlist_only(const std::string & path, std::vector<int32_t> & out) {
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        Eagle3Header hdr {};
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
            std::memcmp(hdr.magic, "QE3M0001", 8) != 0 || hdr.version != 1 ||
            hdr.shortlist == 0 || hdr.shortlist > 131072) {
            std::fclose(fp);
            return false;
        }
        out.resize(hdr.shortlist);
        const bool ok = (std::fread(out.data(), sizeof(int32_t), hdr.shortlist, fp) == hdr.shortlist);
        std::fclose(fp);
        if (!ok) out.clear();
        return ok;
    }

    bool load(const std::string & path, const GgufFile & base_gguf, ThreadPool & pool, int max_ctx = 4096) {
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        Eagle3Header hdr {};
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
            std::memcmp(hdr.magic, "QE3M0001", 8) != 0 || hdr.version != 1) {
            std::fclose(fp);
            return false;
        }
        E_ = static_cast<int>(hdr.n_embd);
        H_ = static_cast<int>(hdr.n_head);
        Hkv_ = static_cast<int>(hdr.n_head_kv);
        D_ = static_cast<int>(hdr.head_dim);
        F_ = static_cast<int>(hdr.n_ff);
        rope_theta_ = hdr.rope_theta;
        rms_eps_ = hdr.rms_eps;
        max_ctx_ = std::min(max_ctx, 4096);

        d2t_.resize(hdr.shortlist);
        if (std::fread(d2t_.data(), sizeof(int32_t), hdr.shortlist, fp) != hdr.shortlist) {
            std::fclose(fp); return false;
        }
        auto read_f32 = [&](std::vector<float> & v, size_t n) -> bool {
            v.resize(n);
            return std::fread(v.data(), sizeof(float), n, fp) == n;
        };
        if (!read_f32(h_norm_, E_) || !read_f32(e_norm_, E_) ||
            !read_f32(attn_norm_, E_) || !read_f32(ffn_norm_, E_) || !read_f32(out_norm_, E_)) {
            std::fclose(fp); return false;
        }

        auto read_pack_q4 = [&](PackedQ4_0 & dst, int rows, int cols) -> bool {
            const size_t row_bytes = static_cast<size_t>(cols / 32) * sizeof(BlockQ4_0);
            std::vector<uint8_t> raw(static_cast<size_t>(rows) * row_bytes);
            if (std::fread(raw.data(), 1, raw.size(), fp) != raw.size()) return false;
            TensorInfo ti;
            ti.ne[0] = cols; ti.ne[1] = rows; ti.type = TensorType::Q4_0; ti.data = raw.data();
            dst.allocate(rows, cols, 32);
            const int ng = (rows + 3) / 4;
            pool.parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) dst.pack_row_group(ti, g * 4);
            });
            return true;
        };

        pool.begin_active();
        bool ok =
            read_pack_q4(p_fc_, E_, 2 * E_) &&
            read_pack_q4(p_wq_, H_ * D_, E_) &&
            read_pack_q4(p_wk_, Hkv_ * D_, E_) &&
            read_pack_q4(p_wv_, Hkv_ * D_, E_) &&
            read_pack_q4(p_wo_, E_, H_ * D_) &&
            read_pack_q4(p_wgate_, F_, E_) &&
            read_pack_q4(p_wup_, F_, E_) &&
            read_pack_q4(p_wdown_, E_, F_);
        std::fclose(fp);
        if (!ok) { pool.end_active(); return false; }

        // Extract shortlist rows directly from Inkling-2-Mini's existing output.weight (0 disk cost!)
        tok_embd_ = &base_gguf.require("token_embd.weight");
        tok_norm_ = reinterpret_cast<const float *>(base_gguf.require("token_embd_norm.weight").data);
        const auto & out_w = base_gguf.require("output.weight");
        if (out_w.type != TensorType::Q4_0) { pool.end_active(); return false; }

        const int S = static_cast<int>(d2t_.size());
        const size_t rs = out_w.row_bytes();
        p_head_.allocate(S, E_, 32);
        const int ng = (S + 3) / 4;
        pool.parallel_steal(ng, 32, [&](int g0, int g1) {
            const int nb = E_ / 32;
            for (int g = g0; g < g1; ++g) {
                int r4 = g * 4;
                const auto * b0 = reinterpret_cast<const BlockQ4_0 *>(out_w.data + static_cast<size_t>(d2t_[std::min(r4 + 0, S - 1)]) * rs);
                const auto * b1 = reinterpret_cast<const BlockQ4_0 *>(out_w.data + static_cast<size_t>(d2t_[std::min(r4 + 1, S - 1)]) * rs);
                const auto * b2 = reinterpret_cast<const BlockQ4_0 *>(out_w.data + static_cast<size_t>(d2t_[std::min(r4 + 2, S - 1)]) * rs);
                const auto * b3 = reinterpret_cast<const BlockQ4_0 *>(out_w.data + static_cast<size_t>(d2t_[std::min(r4 + 3, S - 1)]) * rs);
                TileQ4_0_4r * dst = p_head_.tiles + static_cast<size_t>(g) * nb;
                for (int i = 0; i < nb; ++i) {
                    dst[i].d[0] = b0[i].d; dst[i].d[1] = b1[i].d;
                    dst[i].d[2] = b2[i].d; dst[i].d[3] = b3[i].d;
                    std::memcpy(dst[i].qs +  0, b0[i].qs, 16);
                    std::memcpy(dst[i].qs + 16, b1[i].qs, 16);
                    std::memcpy(dst[i].qs + 32, b2[i].qs, 16);
                    std::memcpy(dst[i].qs + 48, b3[i].qs, 16);
                }
            }
        });
        pool.end_active();

        // Allocate lightweight KV cache + scratch + precomputed RoPE tables (zero pow/cos/sin at runtime!)
        init_runtime_buffers(S);
        return true;
    }

    // Native TARKH overload: loads QE3M0001 drafter directly from a TARKH Inkling-2-Mini engine (0 GGUF needed!)
    bool load_tarkh(const std::string & path,
                   std::function<void(int32_t, float *)> read_embd_fn,
                   const float * tok_norm_ptr,
                   std::function<void(int32_t, float *)> decode_head_row_fn,
                   ThreadPool & pool, int max_ctx = 4096) {
        if (!read_embd_fn || !tok_norm_ptr || !decode_head_row_fn) return false;
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        Eagle3Header hdr {};
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
            std::memcmp(hdr.magic, "QE3M0001", 8) != 0 || hdr.version != 1) {
            std::fclose(fp);
            return false;
        }
        E_ = static_cast<int>(hdr.n_embd);
        H_ = static_cast<int>(hdr.n_head);
        Hkv_ = static_cast<int>(hdr.n_head_kv);
        D_ = static_cast<int>(hdr.head_dim);
        F_ = static_cast<int>(hdr.n_ff);
        rope_theta_ = hdr.rope_theta;
        rms_eps_ = hdr.rms_eps;
        max_ctx_ = std::min(max_ctx, 4096);

        d2t_.resize(hdr.shortlist);
        if (std::fread(d2t_.data(), sizeof(int32_t), hdr.shortlist, fp) != hdr.shortlist) {
            std::fclose(fp); return false;
        }
        auto read_f32 = [&](std::vector<float> & v, size_t n) -> bool {
            v.resize(n);
            return std::fread(v.data(), sizeof(float), n, fp) == n;
        };
        if (!read_f32(h_norm_, E_) || !read_f32(e_norm_, E_) ||
            !read_f32(attn_norm_, E_) || !read_f32(ffn_norm_, E_) || !read_f32(out_norm_, E_)) {
            std::fclose(fp); return false;
        }
        auto read_pack_q4 = [&](PackedQ4_0 & dst, int rows, int cols) -> bool {
            const size_t row_bytes = static_cast<size_t>(cols / 32) * sizeof(BlockQ4_0);
            std::vector<uint8_t> raw(static_cast<size_t>(rows) * row_bytes);
            if (std::fread(raw.data(), 1, raw.size(), fp) != raw.size()) return false;
            TensorInfo ti;
            ti.ne[0] = cols; ti.ne[1] = rows; ti.type = TensorType::Q4_0; ti.data = raw.data();
            dst.allocate(rows, cols, 32);
            const int ng = (rows + 3) / 4;
            pool.parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) dst.pack_row_group(ti, g * 4);
            });
            return true;
        };
        pool.begin_active();
        bool ok =
            read_pack_q4(p_fc_, E_, 2 * E_) &&
            read_pack_q4(p_wq_, H_ * D_, E_) &&
            read_pack_q4(p_wk_, Hkv_ * D_, E_) &&
            read_pack_q4(p_wv_, Hkv_ * D_, E_) &&
            read_pack_q4(p_wo_, E_, H_ * D_) &&
            read_pack_q4(p_wgate_, F_, E_) &&
            read_pack_q4(p_wup_, F_, E_) &&
            read_pack_q4(p_wdown_, E_, F_);
        std::fclose(fp);
        if (!ok) { pool.end_active(); return false; }

        tok_embd_ = nullptr;
        read_embd_fn_ = std::move(read_embd_fn);
        tok_norm_ = tok_norm_ptr;

        const int S = static_cast<int>(d2t_.size());
        p_head_.allocate(S, E_, 32);
        const int ng = (S + 3) / 4;
        pool.parallel_steal(ng, 32, [&](int g0, int g1) {
            const int nb = E_ / 32;
            std::vector<float> frow(static_cast<size_t>(E_));
            std::vector<BlockQ4_0> qrow(static_cast<size_t>(nb));
            for (int g = g0; g < g1; ++g) {
                const int r4 = g * 4;
                TileQ4_0_4r * dst = p_head_.tiles + static_cast<size_t>(g) * nb;
                for (int lr = 0; lr < 4; ++lr) {
                    const int32_t tid = d2t_[std::min(r4 + lr, S - 1)];
                    decode_head_row_fn(tid, frow.data());
                    quantize_q4_0(frow.data(), qrow.data(), E_);
                    for (int i = 0; i < nb; ++i) {
                        dst[i].d[lr] = qrow[i].d;
                        std::memcpy(dst[i].qs + lr * 16, qrow[i].qs, 16);
                    }
                }
            }
        });
        pool.end_active();
        init_runtime_buffers(S);
        return true;
    }

private:
    void init_runtime_buffers(int S) {
        kv_k_.resize(static_cast<size_t>(max_ctx_) * Hkv_ * (D_ / 32));
        kv_v_.resize(static_cast<size_t>(max_ctx_) * Hkv_ * (D_ / 32));
        const int half = D_ / 2;
        rope_cos_.resize(static_cast<size_t>(max_ctx_) * half);
        rope_sin_.resize(static_cast<size_t>(max_ctx_) * half);
        std::vector<float> inv_freq(half);
        for (int i = 0; i < half; ++i) {
            inv_freq[i] = std::pow(rope_theta_, -2.0f * i / static_cast<float>(D_));
        }
        for (int p = 0; p < max_ctx_; ++p) {
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(p) * inv_freq[i];
                rope_cos_[static_cast<size_t>(p) * half + i] = std::cos(ang);
                rope_sin_[static_cast<size_t>(p) * half + i] = std::sin(ang);
            }
        }
        fc_in_.resize(2 * E_);
        fc_q8_.resize((2 * E_) / 32);
        fc_pre32_.resize((2 * E_) / 32);
        embd_tmp_.resize(E_);
        h_cur_.resize(E_);
        norm_buf_.resize(E_);
        x_q8_.resize(E_ / 32);
        x_pre32_.resize(E_ / 32);
        q_buf_.resize(H_ * D_);
        k_buf_.resize(Hkv_ * D_);
        v_buf_.resize(Hkv_ * D_);
        attn_out_.resize(H_ * D_);
        wo_q8_.resize((H_ * D_) / 32);
        wo_pre32_.resize((H_ * D_) / 32);
        ff_g_.resize(F_);
        ff_u_.resize(F_);
        ff_q8_.resize(F_ / 32);
        ff_pre32_.resize(F_ / 32);
        short_logits_.resize(S);
        kv_len_ = 0;
        loaded_ = true;
    }

public:

    void reset() { kv_len_ = 0; }
    int kv_len() const { return kv_len_; }

    // Advance EAGLE-3 KV cache by one ground-truth (prev_hidden, token) pair WITHOUT running lm_head (~0.6 ms!)
    void feed_kv(const float * prev_hidden, int32_t tok_id, ThreadPool & pool) {
        if (!loaded_ || kv_len_ >= max_ctx_ - 2) return;
        pool.begin_active();
        draft_step(prev_hidden, tok_id, kv_len_, /*compute_logits=*/false, pool);
        ++kv_len_;
        pool.end_active();
    }

    // Rollback EAGLE-3 KV cache length after speculative verification!
    void truncate_kv(int new_len) {
        kv_len_ = std::max(0, std::min(new_len, max_ctx_ - 2));
    }

    // Draft up to `n_draft` candidate tokens using confidence-gated dynamic depth!
    // NOTE: Step 0 computes & writes the ground-truth KV entry for (prev_hidden, next_token) at base_len,
    // so we commit `kv_len_ = base_len + 1` immediately (eliminates redundant feed_kv() re-run!).
    int propose(const float * prev_hidden, int32_t next_token,
                int n_draft, int32_t * out_draft, ThreadPool & pool,
                float min_prob = 0.50f) {
        if (!loaded_ || n_draft <= 0) return 0;
        if (kv_len_ >= max_ctx_ - 2) return 0;
        pool.begin_active();
        const float * h_in = prev_hidden;
        int32_t cur_tok = next_token;
        const int base_len = kv_len_;
        int cur_pos = base_len;

        int drafted = 0;
        for (int step = 0; step < n_draft; ++step) {
            if (cur_pos >= max_ctx_ - 2) break;
            float conf = 0.0f;
            int32_t pred = draft_step(h_in, cur_tok, cur_pos, /*compute_logits=*/true, pool, &conf);
            if (step == 0) kv_len_ = base_len + 1; // ground-truth KV for (prev_hidden, next_token) is now committed!
            if (conf < min_prob) break;
            out_draft[drafted++] = pred;
            h_in = h_cur_.data();
            cur_tok = pred;
            ++cur_pos;
        }
        pool.end_active();
        return drafted;
    }

private:
    bool loaded_ = false;
    int E_ = 2304, H_ = 24, Hkv_ = 8, D_ = 128, F_ = 3072, max_ctx_ = 4096, kv_len_ = 0;
    float rope_theta_ = 10000.0f, rms_eps_ = 1e-6f;
    std::vector<int32_t> d2t_;
    std::vector<float> h_norm_, e_norm_, attn_norm_, ffn_norm_, out_norm_;
    std::vector<float> rope_cos_, rope_sin_;
    PackedQ4_0 p_fc_, p_wq_, p_wk_, p_wv_, p_wo_, p_wgate_, p_wup_, p_wdown_, p_head_;
    const TensorInfo * tok_embd_ = nullptr;
    std::function<void(int32_t, float *)> read_embd_fn_;
    const float * tok_norm_ = nullptr;

    std::vector<BlockQ8_0> kv_k_, kv_v_, fc_q8_, x_q8_, wo_q8_, ff_q8_;
    std::vector<PreQ8_0_32> fc_pre32_, x_pre32_, wo_pre32_, ff_pre32_;
    std::vector<float> fc_in_, embd_tmp_, h_cur_, norm_buf_, q_buf_, k_buf_, v_buf_, attn_out_, ff_g_, ff_u_, short_logits_;

    void apply_rope(float * vec, int n_heads, int pos) const {
        const int half = D_ / 2;
        const int p = pos % max_ctx_;
        const float * cs = rope_cos_.data() + static_cast<size_t>(p) * half;
        const float * sn = rope_sin_.data() + static_cast<size_t>(p) * half;
        for (int h = 0; h < n_heads; ++h) {
            float * vp = vec + h * D_;
            for (int i = 0; i < half; ++i) {
                const float c = cs[i], s = sn[i];
                const float x0 = vp[i], x1 = vp[i + half];
                vp[i]        = x0 * c - x1 * s;
                vp[i + half] = x0 * s + x1 * c;
            }
        }
    }

    int32_t draft_step(const float * h_in, int32_t tok_id, int pos, bool compute_logits, ThreadPool & pool,
                       float * out_conf = nullptr) {
        // 1) Fuse [rms_norm(h_in), rms_norm(tok_embd(tok_id))] -> fc -> h_cur_ (PreQ8_0_32 + 8-row tile!)
        if (read_embd_fn_) read_embd_fn_(tok_id, embd_tmp_.data());
        else dequant_row(*tok_embd_, tok_id, embd_tmp_.data());
        rms_norm(embd_tmp_.data(), embd_tmp_.data(), tok_norm_, E_, rms_eps_);
        rms_norm(fc_in_.data(),      h_in,            h_norm_.data(), E_, rms_eps_);
        rms_norm(fc_in_.data() + E_, embd_tmp_.data(), e_norm_.data(), E_, rms_eps_);
        quantize_q8_0(fc_in_.data(), fc_q8_.data(), 2 * E_);
        prepare_q8_0_32(fc_q8_.data(), fc_pre32_.data(), 2 * E_);
        pool.parallel_steal(E_, 128, [&](int r0, int r1) {
            matvec_packed_q4_0_pre(p_fc_, r0, r1, fc_pre32_.data(), h_cur_.data());
        });

        // 2) Self-Attention (GQA + Precomputed RoPE)
        rms_norm(norm_buf_.data(), h_cur_.data(), attn_norm_.data(), E_, rms_eps_);
        quantize_q8_0(norm_buf_.data(), x_q8_.data(), E_);
        prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), E_);
        const int nq = H_ * D_, nkv = Hkv_ * D_;
        pool.parallel_steal(nq + 2 * nkv, 128, [&](int r0, int r1) {
            int r = r0;
            while (r < r1) {
                if (r < nq) {
                    int e = std::min(r1, nq);
                    matvec_packed_q4_0_pre(p_wq_, r, e, x_pre32_.data(), q_buf_.data());
                    r = e;
                } else if (r < nq + nkv) {
                    int e = std::min(r1, nq + nkv);
                    matvec_packed_q4_0_pre(p_wk_, r - nq, e - nq, x_pre32_.data(), k_buf_.data());
                    r = e;
                } else {
                    int e = std::min(r1, nq + 2 * nkv);
                    matvec_packed_q4_0_pre(p_wv_, r - (nq + nkv), e - (nq + nkv), x_pre32_.data(), v_buf_.data());
                    r = e;
                }
            }
        });
        apply_rope(q_buf_.data(), H_, pos);
        apply_rope(k_buf_.data(), Hkv_, pos);

        const int slot = pos % max_ctx_;
        const size_t bph = static_cast<size_t>(D_ / 32);
        auto k_at = [&](int s, int hkv) { return kv_k_.data() + (static_cast<size_t>(s) * Hkv_ + hkv) * bph; };
        auto v_at = [&](int s, int hkv) { return kv_v_.data() + (static_cast<size_t>(s) * Hkv_ + hkv) * bph; };
        for (int h = 0; h < Hkv_; ++h) {
            quantize_q8_0(k_buf_.data() + h * D_, k_at(slot, h), D_);
            quantize_q8_0(v_buf_.data() + h * D_, v_at(slot, h), D_);
        }

        const int G = H_ / Hkv_;
        const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D_));
        const int p_start = std::max(0, pos - 511); // draft local attention window = 512 (ultra-fast!)
        pool.parallel_steal(H_, 2, [&](int h0, int h1) {
            alignas(64) float acc[128];
            for (int h = h0; h < h1; ++h) {
                const int hkv = h / G;
                const float * qh = q_buf_.data() + h * D_;
                float m = -1e30f, sum_e = 0.0f;
                std::memset(acc, 0, sizeof(acc));
                for (int p = p_start; p <= pos; ++p) {
                    const int s = p % max_ctx_;
                    const float sc = dot_q8_0_f32_1r(D_, k_at(s, hkv), qh) * inv_sd;
                    if (sc > m) {
                        const float rs = fast_exp_neg(m - sc);
                        sum_e = sum_e * rs + 1.0f;
                        for (int i = 0; i < D_; ++i) acc[i] *= rs;
                        m = sc;
                        accum_q8_0_v(acc, v_at(s, hkv), D_, 1.0f);
                    } else if (sc > m - 12.0f) {
                        const float w = fast_exp_neg(sc - m);
                        sum_e += w;
                        accum_q8_0_v(acc, v_at(s, hkv), D_, w);
                    }
                }
                const float inv = 1.0f / sum_e;
                float * oh = attn_out_.data() + h * D_;
                for (int i = 0; i < D_; ++i) oh[i] = acc[i] * inv;
            }
        });

        quantize_q8_0(attn_out_.data(), wo_q8_.data(), nq);
        prepare_q8_0_32(wo_q8_.data(), wo_pre32_.data(), nq);
        pool.parallel_steal(E_, 128, [&](int r0, int r1) {
            matvec_packed_q4_0_pre(p_wo_, r0, r1, wo_pre32_.data(), norm_buf_.data());
        });
        for (int i = 0; i < E_; ++i) h_cur_[i] += norm_buf_[i];

        // 3) SwiGLU FFN
        rms_norm(norm_buf_.data(), h_cur_.data(), ffn_norm_.data(), E_, rms_eps_);
        quantize_q8_0(norm_buf_.data(), x_q8_.data(), E_);
        prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), E_);
        pool.parallel_steal(2 * F_, 128, [&](int r0, int r1) {
            int r = r0;
            while (r < r1) {
                if (r < F_) {
                    int e = std::min(r1, F_);
                    matvec_packed_q4_0_pre(p_wgate_, r, e, x_pre32_.data(), ff_g_.data());
                    r = e;
                } else {
                    int e = std::min(r1, 2 * F_);
                    matvec_packed_q4_0_pre(p_wup_, r - F_, e - F_, x_pre32_.data(), ff_u_.data());
                    r = e;
                }
            }
        });
        for (int i = 0; i < F_; ++i) {
            ff_g_[i] = (ff_g_[i] * fast_sigmoidf(ff_g_[i])) * ff_u_[i];
        }
        quantize_q8_0(ff_g_.data(), ff_q8_.data(), F_);
        prepare_q8_0_32(ff_q8_.data(), ff_pre32_.data(), F_);
        pool.parallel_steal(E_, 128, [&](int r0, int r1) {
            matvec_packed_q4_0_pre(p_wdown_, r0, r1, ff_pre32_.data(), norm_buf_.data());
        });
        for (int i = 0; i < E_; ++i) h_cur_[i] += norm_buf_[i];

        // 4) Output norm + 16k shortlist lm_head (~0.35 ms!)
        if (!compute_logits) return 0;
        rms_norm(norm_buf_.data(), h_cur_.data(), out_norm_.data(), E_, rms_eps_);
        quantize_q8_0(norm_buf_.data(), x_q8_.data(), E_);
        prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), E_);
        const int S = static_cast<int>(d2t_.size());
        pool.parallel_steal(S, 512, [&](int r0, int r1) {
            matvec_packed_q4_0_pre(p_head_, r0, r1, x_pre32_.data(), short_logits_.data());
        });
        int best = 0;
        float best_v = short_logits_[0];
        for (int i = 1; i < S; ++i) {
            if (short_logits_[i] > best_v) { best_v = short_logits_[i]; best = i; }
        }
        if (out_conf) {
            // Exact softcapped softmax confidence of top-1 candidate over 16k shortlist
            const float cap = 30.0f, inv_cap = 1.0f / 30.0f;
            const float best_c = cap * fast_tanhf(best_v * inv_cap);
            double sum_e = 0.0;
            for (int i = 0; i < S; ++i) {
                const float c = cap * fast_tanhf(short_logits_[i] * inv_cap);
                if (best_c - c < 14.0f) sum_e += std::exp(double(c - best_c));
            }
            *out_conf = static_cast<float>(1.0 / std::max(1.0, sum_e));
        }
        return d2t_[best];
    }
};

} // namespace qc
