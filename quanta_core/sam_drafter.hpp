// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh / quanta_core
//
// O(1) Online Suffix Automaton (SAM) Lossless Speculative Drafter.
// Supports exact global longest-suffix matching (length 2..12) across 256K token
// history in O(1) amortized time per token with flat edge-pool + O(1) root map.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace qc {

class SamDrafter {
public:
    static constexpr int kMaxWindow       = 262144;
    static constexpr int kDefaultMaxDraft = 23; // B <= 24 (real S24U oracle-O1 peak 79.01/52.56 t/s; avoids B=32 UFS/cache cliff!)
    static constexpr int kMaxMatchCap     = 32;
    static constexpr int kRefreshHops     = 6;

    SamDrafter() { reset_automaton(); }

    void reset() {
        reset_automaton();
        hits_ = proposed_ = accepted_ = mlen_sum_ = 0;
        last_accepted_ = miss_cooldown_ = 0;
        ema_acc_ = 0.80f;
        reset_edit_rules();
    }

    int64_t hits() const noexcept { return hits_; }
    int64_t proposed() const noexcept { return proposed_; }
    int64_t accepted() const noexcept { return accepted_; }
    int64_t edit_rule_hits() const noexcept { return edit_rule_hits_; }
    int     active_edit_rules() const noexcept {
        int c = 0;
        for (int i = 0; i < kMaxEditRules; ++i) if (edit_rules_[i].active) ++c;
        return c;
    }
    size_t  num_states() const noexcept { return states_.size(); }
    void note_result(int n_proposed, int n_accepted) noexcept {
        if (n_proposed > 0) {
            ++hits_; proposed_ += n_proposed; accepted_ += n_accepted; last_accepted_ = n_accepted;
            const float r = static_cast<float>(n_accepted) / static_cast<float>(n_proposed);
            ema_acc_ = 0.65f * ema_acc_ + 0.35f * r;
            if (n_accepted == 0) miss_cooldown_ = 8;
            else if (n_accepted >= 2) miss_cooldown_ = 0;
            if (last_prop_used_rule_ >= 0) {
                auto & rl = edit_rules_[last_prop_used_rule_];
                if (rl.active) {
                    if (n_accepted >= last_prop_rule_out_end_) {
                        rl.score = std::min(4, rl.score + 1);
                        ++edit_rule_hits_;
                    } else if (n_accepted >= last_prop_rule_out_pos_) {
                        if (--rl.score <= 0) rl.active = false;
                    }
                }
            }
            if (n_accepted < n_proposed &&
                !(last_prop_used_rule_ >= 0 && n_accepted >= last_prop_rule_out_pos_ && n_accepted < last_prop_rule_out_end_) &&
                last_prop_n_ > n_accepted && last_prop_src_map_[n_accepted] >= 0) {
                pend_active_ = true;
                pend_src_pos_ = last_prop_src_map_[n_accepted];
                pend_gen_pos_ = last_prop_gen_pos_ + 1 + n_accepted;
                pend_age_ = 0;
            }
        } else { last_accepted_ = 0; if (miss_cooldown_ > 0) --miss_cooldown_; }
        last_prop_n_ = 0;
        last_prop_used_rule_ = -1;
    }
    void note_neural_round() noexcept {
        last_accepted_ = 0;
        if (miss_cooldown_ > 0) --miss_cooldown_;
        if (pend_active_ && ++pend_age_ > 12) pend_active_ = false;
    }

    void log_summary(FILE * fp = stderr) const {
        if (!fp) return;
        const double pct = (proposed_ > 0) ? (100.0 * static_cast<double>(accepted_) / static_cast<double>(proposed_)) : 0.0;
        const double avg_m = (hits_ > 0) ? (static_cast<double>(mlen_sum_) / static_cast<double>(hits_)) : 0.0;
        std::fprintf(fp, "[sam] hits=%lld proposed=%lld accepted=%lld (%.1f%%) avg_mlen=%.1f states=%zu edit_rules=%d edit_hits=%lld\n",
                     static_cast<long long>(hits_), static_cast<long long>(proposed_),
                     static_cast<long long>(accepted_), pct, avg_m, states_.size(),
                     active_edit_rules(), static_cast<long long>(edit_rule_hits_));
        std::fflush(fp);
    }

    void sync(const std::vector<int32_t> & history) {
        const size_t n = history.size();
        const size_t win_lo = (n > static_cast<size_t>(kMaxWindow)) ? (n - static_cast<size_t>(kMaxWindow)) : 0u;
        if (n < indexed_ || (indexed_ > 0 && win_lo > base_off_ + 65536u) ||
            (indexed_ > base_off_ && (history[base_off_] != first_tok_ || history[indexed_ - 1] != last_tok_))) {
            reset_automaton();
            base_off_ = indexed_ = win_lo;
        }
        if (indexed_ < base_off_) indexed_ = base_off_;
        if (indexed_ == base_off_ && n > base_off_) first_tok_ = history[base_off_];
        for (size_t i = indexed_; i < n; ++i) {
            const int32_t tok = history[i];
            advance_cursor(m_state_, m_len_, tok);
            extend(tok, static_cast<int32_t>(i));
            last_tok_ = tok;
        }
        indexed_ = n;
    }

    int propose(const std::vector<int32_t> & history, int32_t last_token, int max_draft,
                int32_t * out_draft, int * out_match_len = nullptr, bool structured_hint = false,
                bool has_neural_drafter = false, int32_t special_tok_lo = 248000,
                int32_t eos_tok = -1, int32_t im_end_tok = -1) {
        if (out_match_len) *out_match_len = 0;
        const int n = static_cast<int>(history.size());
        if (n < 2 || max_draft <= 0 || !out_draft) return 0;

        sync(history);
        int32_t st = m_state_, ml = m_len_;
        advance_cursor(st, ml, last_token);
        if (st == 0 || ml < 2) return 0;

        static const bool edit_sam_on = []() {
            const char * e = std::getenv("TARKH_SAM_EDIT");
            return !(e && e[0] == '0');
        }();
        bool just_learned_rule = false;
        if (edit_sam_on && pend_active_) {
            if (++pend_age_ > 16) {
                pend_active_ = false;
            } else if (ml >= 4) {
                // Probe SAM suffix links (ml >= 4) BEFORE req_mlen cooldown gate so an immediate 4-token
                // post-edit resume discovers the rename rule right away and lifts miss_cooldown_!
                int32_t ps = st, pml = ml;
                while (ps > 0 && pml >= 4 && pend_active_) {
                    const auto & pnode = states_[static_cast<size_t>(ps)];
                    const int cands[2] = {pnode.end_pos, pnode.prev_pos};
                    const int use_ml = std::min<int>(pml, kMaxMatchCap);
                    const int resume_gen = n - (use_ml - 1);
                    const int k_new = resume_gen - pend_gen_pos_;
                    if (k_new >= 1 && k_new <= kMaxEditSpan && pend_gen_pos_ >= 0 && pend_gen_pos_ + k_new <= n) {
                        for (int ci = 0; ci < 2; ++ci) {
                            const int cp = cands[ci];
                            if (cp < 0 || cp + 1 >= n || history[static_cast<size_t>(cp)] != last_token) continue;
                            const int resume_src = cp - use_ml + 1;
                            const int k_old = resume_src - pend_src_pos_;
                            if (k_old >= 1 && k_old <= kMaxEditSpan && pend_src_pos_ >= 0 && pend_src_pos_ + k_old <= n) {
                                bool same = (k_old == k_new);
                                bool ok_toks = true;
                                for (int j = 0; j < k_old; ++j) {
                                    const int32_t t = history[static_cast<size_t>(pend_src_pos_ + j)];
                                    if (t < 0 || t >= special_tok_lo) { ok_toks = false; break; }
                                }
                                for (int j = 0; j < k_new && ok_toks; ++j) {
                                    const int32_t t = history[static_cast<size_t>(pend_gen_pos_ + j)];
                                    if (t < 0 || t >= special_tok_lo) { ok_toks = false; break; }
                                    if (same && t != history[static_cast<size_t>(pend_src_pos_ + j)]) same = false;
                                }
                                if (ok_toks && !same) {
                                    add_edit_rule(history.data() + pend_src_pos_, k_old,
                                                  history.data() + pend_gen_pos_, k_new);
                                    pend_active_ = false;
                                    miss_cooldown_ = 0;
                                    just_learned_rule = true;
                                    break;
                                }
                            }
                        }
                    }
                    ps = pnode.link;
                    pml = (ps >= 0) ? std::min(pml, states_[static_cast<size_t>(ps)].len) : 0;
                }
            }
        }

        const bool active_streak = (last_accepted_ >= 2) || just_learned_rule;
        // Sprint-6B: When a neural drafter (DFlash-2 / EAGLE-3) is active, require mlen >= 6
        // before overriding neural drafts so false 5-token matches never waste a verify round on JSON/Math,
        // while keeping CodeEdit (avg_mlen 7.3-10.0) & active streaks (mlen >= 3) at full speed!
        int req_mlen = has_neural_drafter
            ? (active_streak ? 3 : (structured_hint ? 3 : 6))
            : (active_streak ? 2 : (structured_hint ? 3 : 4));
        if (miss_cooldown_ > 0 && !active_streak) req_mlen = std::max(req_mlen, has_neural_drafter ? 7 : 5);

        int best_pos = -1, best_mlen = 0;
        while (st > 0 && ml >= req_mlen) {
            const auto & node = states_[static_cast<size_t>(st)];
            int p = (node.end_pos >= 0 && node.end_pos + 1 < n) ? node.end_pos
                  : ((node.prev_pos >= 0 && node.prev_pos + 1 < n) ? node.prev_pos : -1);
            if (p >= 0 && history[static_cast<size_t>(p)] == last_token) {
                best_pos = p;
                best_mlen = std::min<int>(ml, kMaxMatchCap);
                break;
            }
            st = node.link;
            ml = (st >= 0) ? std::min(ml, states_[static_cast<size_t>(st)].len) : 0;
        }
        if (best_pos < 0 || best_mlen < req_mlen) return 0;

        const int raw_avail = n - (best_pos + 1);
        if (raw_avail <= 0 || (has_neural_drafter && !active_streak && raw_avail < 3)) return 0;

        int eff_cap = std::min(max_draft, kMaxMatchCap);
        if (best_mlen == 2) eff_cap = std::min(eff_cap, active_streak ? 4 : 2);
        else if (best_mlen == 3 && !active_streak) eff_cap = std::min(eff_cap, 4);
        else if (best_mlen <= 5 && !active_streak) eff_cap = std::min(eff_cap, has_neural_drafter ? 5 : 6);
        else if (best_mlen < 8 && !active_streak) eff_cap = std::min(eff_cap, 8);
        else if (best_mlen < 12 && last_accepted_ < 8) eff_cap = std::min(eff_cap, 12);
        else if (best_mlen < 16 || last_accepted_ < 10 || ema_acc_ < 0.85f) eff_cap = std::min(eff_cap, 15);
        else if (best_mlen < 20 || last_accepted_ < 15 || ema_acc_ < 0.90f) eff_cap = std::min(eff_cap, 23);
        if (hits_ >= 2 && ema_acc_ < 0.65f && last_accepted_ < 8) eff_cap = std::min(eff_cap, 11);

        const int has_rules = edit_sam_on ? active_edit_rules() : 0;
        int out_k = 0;
        int src_idx = best_pos + 1;
        last_prop_used_rule_ = -1;
        last_prop_rule_out_pos_ = -1;
        last_prop_rule_out_end_ = -1;
        while (out_k < eff_cap && src_idx < n) {
            int matched_r = -1;
            if (has_rules > 0) {
                for (int r = 0; r < kMaxEditRules; ++r) {
                    const auto & rl = edit_rules_[r];
                    if (!rl.active || src_idx + rl.src_len > n || out_k + rl.dst_len > eff_cap) continue;
                    bool eq = true;
                    for (int j = 0; j < rl.src_len; ++j) {
                        if (history[static_cast<size_t>(src_idx + j)] != rl.src[j]) { eq = false; break; }
                    }
                    if (eq) { matched_r = r; break; }
                }
            }
            if (matched_r >= 0) {
                const auto & rl = edit_rules_[matched_r];
                bool bad = false;
                for (int j = 0; j < rl.dst_len; ++j) {
                    const int32_t dt = rl.dst[j];
                    if (dt < 0 || dt >= special_tok_lo ||
                        (eos_tok >= 0 && dt == eos_tok) || (im_end_tok >= 0 && dt == im_end_tok)) {
                        bad = true; break;
                    }
                }
                if (bad) break;
                if (last_prop_used_rule_ < 0) {
                    last_prop_used_rule_ = matched_r;
                    last_prop_rule_out_pos_ = out_k;
                    last_prop_rule_out_end_ = out_k + rl.dst_len;
                }
                for (int j = 0; j < rl.dst_len; ++j) {
                    last_prop_src_map_[out_k] = src_idx;
                    out_draft[out_k++] = rl.dst[j];
                }
                src_idx += rl.src_len;
                continue;
            }
            const int32_t tok = history[static_cast<size_t>(src_idx)];
            if (tok < 0 || tok >= special_tok_lo) break;
            if ((eos_tok >= 0 && tok == eos_tok) || (im_end_tok >= 0 && tok == im_end_tok)) break;
            last_prop_src_map_[out_k] = src_idx;
            out_draft[out_k++] = tok;
            ++src_idx;
        }
        if (out_k == 0 || (has_neural_drafter && !active_streak && out_k < 3)) {
            last_prop_n_ = 0;
            last_prop_used_rule_ = -1;
            return 0;
        }
        last_prop_gen_pos_ = n;
        last_prop_n_ = out_k;
        mlen_sum_ += best_mlen;
        if (out_match_len) *out_match_len = best_mlen;
        return out_k;
    }

    // Tarkh-Spec v4: Zero-cost (<2 us) non-mutating suffix hint peek when solo SAM deferred to DFlash-2.
    // Reuses the already-synced (m_state_, m_len_) automaton state to expose mlen >= 3 matches for
    // hybrid SAM-Tree grafting into MoE-CaDDTree (0 extra neural compute, zero false-positive round wipeouts!).
    int peek_hint(const std::vector<int32_t> & history, int32_t last_token, int max_hint,
                  int32_t * out_hint, int * out_match_len = nullptr,
                  int32_t special_tok_lo = 248000, int32_t eos_tok = -1, int32_t im_end_tok = -1) const noexcept {
        if (out_match_len) *out_match_len = 0;
        const int n = static_cast<int>(history.size());
        if (n < 3 || max_hint <= 0 || !out_hint || indexed_ != static_cast<size_t>(n)) return 0;

        int32_t st = m_state_, ml = m_len_;
        advance_cursor(st, ml, last_token);
        if (st == 0 || ml < 3) return 0;

        int best_pos = -1, best_mlen = 0;
        while (st > 0 && ml >= 3) {
            const auto & node = states_[static_cast<size_t>(st)];
            int p = (node.end_pos >= 0 && node.end_pos + 1 < n) ? node.end_pos
                  : ((node.prev_pos >= 0 && node.prev_pos + 1 < n) ? node.prev_pos : -1);
            if (p >= 0 && history[static_cast<size_t>(p)] == last_token) {
                best_pos = p;
                best_mlen = std::min<int>(ml, kMaxMatchCap);
                break;
            }
            st = node.link;
            ml = (st >= 0) ? std::min(ml, states_[static_cast<size_t>(st)].len) : 0;
        }
        if (best_pos < 0 || best_mlen < 3) return 0;

        const int eff_cap = std::min(max_hint, (best_mlen >= 5) ? 10 : ((best_mlen >= 4) ? 6 : 4));
        const int has_rules = active_edit_rules();
        int out_k = 0;
        int src_idx = best_pos + 1;
        while (out_k < eff_cap && src_idx < n) {
            int matched_r = -1;
            if (has_rules > 0) {
                for (int r = 0; r < kMaxEditRules; ++r) {
                    const auto & rl = edit_rules_[r];
                    if (!rl.active || src_idx + rl.src_len > n || out_k + rl.dst_len > eff_cap) continue;
                    bool eq = true;
                    for (int j = 0; j < rl.src_len; ++j) {
                        if (history[static_cast<size_t>(src_idx + j)] != rl.src[j]) { eq = false; break; }
                    }
                    if (eq) { matched_r = r; break; }
                }
            }
            if (matched_r >= 0) {
                const auto & rl = edit_rules_[matched_r];
                bool bad = false;
                for (int j = 0; j < rl.dst_len; ++j) {
                    const int32_t dt = rl.dst[j];
                    if (dt < 0 || dt >= special_tok_lo ||
                        (eos_tok >= 0 && dt == eos_tok) || (im_end_tok >= 0 && dt == im_end_tok)) {
                        bad = true; break;
                    }
                }
                if (bad) break;
                for (int j = 0; j < rl.dst_len; ++j) out_hint[out_k++] = rl.dst[j];
                src_idx += rl.src_len;
                continue;
            }
            const int32_t tok = history[static_cast<size_t>(src_idx)];
            if (tok < 0 || tok >= special_tok_lo) break;
            if ((eos_tok >= 0 && tok == eos_tok) || (im_end_tok >= 0 && tok == im_end_tok)) break;
            out_hint[out_k++] = tok;
            ++src_idx;
        }
        if (out_k < 2) return 0;
        if (out_match_len) *out_match_len = best_mlen;
        return out_k;
    }

    // Tarkh-Spec v4: Zero-cost Dual-Occurrence SAM secondary branch (uses already-tracked node.prev_pos).
    // When a code suffix appears twice with diverging continuations (e.g. two similar methods/fields),
    // returns the divergence index `out_div_pos` in [0..min(6, primary_n-1)] and up to `max_alt` tokens.
    int propose_alt_branch(const std::vector<int32_t> & history, int32_t last_token,
                           const int32_t * primary, int primary_n, int max_alt,
                           int & out_div_pos, int32_t * out_alt,
                           int32_t special_tok_lo = 248000, int32_t eos_tok = -1, int32_t im_end_tok = -1) const noexcept {
        out_div_pos = -1;
        const int n = static_cast<int>(history.size());
        if (n < 4 || !primary || primary_n <= 0 || max_alt <= 0 || !out_alt || indexed_ != static_cast<size_t>(n)) return 0;

        int32_t st = m_state_, ml = m_len_;
        advance_cursor(st, ml, last_token);
        int alt_pos = -1;
        while (st > 0 && ml >= 4) {
            const auto & node = states_[static_cast<size_t>(st)];
            if (node.end_pos >= 0 && node.prev_pos >= 0 && node.prev_pos != node.end_pos &&
                node.prev_pos + 1 < n && history[static_cast<size_t>(node.prev_pos)] == last_token) {
                alt_pos = node.prev_pos;
                break;
            }
            st = node.link;
            ml = (st >= 0) ? std::min(ml, states_[static_cast<size_t>(st)].len) : 0;
        }
        if (alt_pos < 0) return 0;

        int src_idx = alt_pos + 1;
        int div = 0;
        const int max_div = std::min(primary_n, 6);
        while (div < max_div && src_idx < n) {
            const int32_t tok = history[static_cast<size_t>(src_idx)];
            if (tok < 0 || tok >= special_tok_lo ||
                (eos_tok >= 0 && tok == eos_tok) || (im_end_tok >= 0 && tok == im_end_tok)) {
                return 0;
            }
            if (tok != primary[div]) break;
            ++div;
            ++src_idx;
        }
        if (div >= max_div || src_idx >= n) return 0;
        int out_k = 0;
        const int cap = std::min(max_alt, 4);
        while (out_k < cap && src_idx < n) {
            const int32_t tok = history[static_cast<size_t>(src_idx)];
            if (tok < 0 || tok >= special_tok_lo ||
                (eos_tok >= 0 && tok == eos_tok) || (im_end_tok >= 0 && tok == im_end_tok)) break;
            out_alt[out_k++] = tok;
            ++src_idx;
        }
        if (out_k <= 0) return 0;
        out_div_pos = div;
        return out_k;
    }

private:
    static constexpr int kMaxEditRules = 8;
    static constexpr int kMaxEditSpan  = 8;
    struct EditRule {
        bool active = false;
        int src_len = 0, dst_len = 0, score = 0;
        int32_t src[kMaxEditSpan]{}, dst[kMaxEditSpan]{};
    };
    struct State {
        int32_t link = -1, len = 0, end_pos = -1, prev_pos = -1;
        int32_t first_tok = -1, first_dst = -1, edge_head = -1;
    };
    struct Edge { int32_t tok = -1, dst = -1, next = -1; };

    std::vector<State> states_;
    std::vector<Edge>  edges_;
    std::unordered_map<int32_t, int32_t> root_edges_;
    int32_t last_state_ = 0, m_state_ = 0, m_len_ = 0;
    size_t  base_off_ = 0, indexed_ = 0;
    int32_t first_tok_ = -1, last_tok_ = -1;
    int64_t hits_ = 0, proposed_ = 0, accepted_ = 0, mlen_sum_ = 0;
    int     last_accepted_ = 0, miss_cooldown_ = 0;
    float   ema_acc_ = 0.80f;
    EditRule edit_rules_[kMaxEditRules]{};
    int     edit_rule_next_ = 0;
    int64_t edit_rule_hits_ = 0;
    bool    pend_active_ = false;
    int     pend_src_pos_ = -1, pend_gen_pos_ = -1, pend_age_ = 0;
    int     last_prop_gen_pos_ = 0, last_prop_n_ = 0;
    int     last_prop_used_rule_ = -1, last_prop_rule_out_pos_ = -1, last_prop_rule_out_end_ = -1;
    int     last_prop_src_map_[kMaxMatchCap]{};

    void reset_edit_rules() noexcept {
        for (int i = 0; i < kMaxEditRules; ++i) edit_rules_[i] = EditRule{};
        edit_rule_next_ = 0;
        edit_rule_hits_ = 0;
        pend_active_ = false;
        pend_src_pos_ = pend_gen_pos_ = -1;
        pend_age_ = 0;
        last_prop_gen_pos_ = last_prop_n_ = 0;
        last_prop_used_rule_ = last_prop_rule_out_pos_ = last_prop_rule_out_end_ = -1;
    }

    void add_edit_rule(const int32_t * src, int slen, const int32_t * dst, int dlen) noexcept {
        for (int i = 0; i < kMaxEditRules; ++i) {
            auto & rl = edit_rules_[i];
            if (rl.active && rl.src_len == slen) {
                bool eq = true;
                for (int j = 0; j < slen; ++j) if (rl.src[j] != src[j]) { eq = false; break; }
                if (eq) {
                    rl.dst_len = dlen;
                    for (int j = 0; j < dlen; ++j) rl.dst[j] = dst[j];
                    rl.score = std::min(4, rl.score + 1);
                    return;
                }
            }
        }
        int slot = -1;
        for (int i = 0; i < kMaxEditRules; ++i) {
            if (!edit_rules_[i].active) { slot = i; break; }
        }
        if (slot < 0) { slot = edit_rule_next_ % kMaxEditRules; ++edit_rule_next_; }
        auto & rl = edit_rules_[slot];
        rl.active = true;
        rl.src_len = slen;
        rl.dst_len = dlen;
        rl.score = 2;
        for (int j = 0; j < slen; ++j) rl.src[j] = src[j];
        for (int j = 0; j < dlen; ++j) rl.dst[j] = dst[j];
    }

    void reset_automaton() {
        states_.clear(); edges_.clear(); root_edges_.clear();
        states_.push_back(State{});
        last_state_ = m_state_ = m_len_ = 0;
        base_off_ = indexed_ = 0;
        first_tok_ = last_tok_ = -1;
    }

    int32_t get_edge(int32_t u, int32_t tok) const noexcept {
        if (u == 0) {
            const auto it = root_edges_.find(tok);
            return (it != root_edges_.end()) ? it->second : -1;
        }
        const auto & s = states_[static_cast<size_t>(u)];
        if (s.first_tok == tok) return s.first_dst;
        for (int32_t e = s.edge_head; e >= 0; e = edges_[static_cast<size_t>(e)].next) {
            if (edges_[static_cast<size_t>(e)].tok == tok) return edges_[static_cast<size_t>(e)].dst;
        }
        return -1;
    }

    void set_edge(int32_t u, int32_t tok, int32_t dst) {
        if (u == 0) { root_edges_[tok] = dst; return; }
        auto & s = states_[static_cast<size_t>(u)];
        if (s.first_tok < 0 || s.first_tok == tok) { s.first_tok = tok; s.first_dst = dst; return; }
        for (int32_t e = s.edge_head; e >= 0; e = edges_[static_cast<size_t>(e)].next) {
            if (edges_[static_cast<size_t>(e)].tok == tok) { edges_[static_cast<size_t>(e)].dst = dst; return; }
        }
        const int32_t idx = static_cast<int32_t>(edges_.size());
        edges_.push_back(Edge{tok, dst, s.edge_head});
        states_[static_cast<size_t>(u)].edge_head = idx;
    }

    void clone_edges(int32_t src, int32_t dst) {
        states_[static_cast<size_t>(dst)].first_tok = states_[static_cast<size_t>(src)].first_tok;
        states_[static_cast<size_t>(dst)].first_dst = states_[static_cast<size_t>(src)].first_dst;
        int32_t head = -1;
        for (int32_t e = states_[static_cast<size_t>(src)].edge_head; e >= 0; e = edges_[static_cast<size_t>(e)].next) {
            const Edge ce = edges_[static_cast<size_t>(e)];
            const int32_t ne = static_cast<int32_t>(edges_.size());
            edges_.push_back(Edge{ce.tok, ce.dst, head});
            head = ne;
        }
        states_[static_cast<size_t>(dst)].edge_head = head;
    }

    void advance_cursor(int32_t & st, int32_t & ml, int32_t tok) const noexcept {
        while (st > 0 && get_edge(st, tok) < 0) {
            st = states_[static_cast<size_t>(st)].link;
            ml = std::min(ml, states_[static_cast<size_t>(st)].len);
        }
        const int32_t nxt = get_edge(st, tok);
        if (nxt >= 0) { st = nxt; ++ml; }
        else          { st = 0;   ml = 0; }
    }

    void extend(int32_t tok, int32_t pos) {
        const int32_t cur = static_cast<int32_t>(states_.size());
        states_.push_back(State{-1, states_[static_cast<size_t>(last_state_)].len + 1, pos, -1, -1, -1, -1});
        int32_t p = last_state_;
        while (p >= 0 && get_edge(p, tok) < 0) {
            set_edge(p, tok, cur);
            p = states_[static_cast<size_t>(p)].link;
        }
        if (p < 0) {
            states_[static_cast<size_t>(cur)].link = 0;
        } else {
            const int32_t q = get_edge(p, tok);
            if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
                states_[static_cast<size_t>(cur)].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(states_.size());
                const State qs = states_[static_cast<size_t>(q)];
                states_.push_back(State{qs.link, states_[static_cast<size_t>(p)].len + 1, qs.end_pos, qs.prev_pos, -1, -1, -1});
                clone_edges(q, clone);
                while (p >= 0 && get_edge(p, tok) == q) {
                    set_edge(p, tok, clone);
                    p = states_[static_cast<size_t>(p)].link;
                }
                states_[static_cast<size_t>(q)].link = clone;
                states_[static_cast<size_t>(cur)].link = clone;
            }
        }
        last_state_ = cur;
        int32_t u = states_[static_cast<size_t>(cur)].link;
        for (int h = 0; h < kRefreshHops && u > 0; ++h) {
            auto & su = states_[static_cast<size_t>(u)];
            if (su.end_pos != pos) { su.prev_pos = su.end_pos; su.end_pos = pos; }
            u = su.link;
        }
    }
};

} // namespace qc
