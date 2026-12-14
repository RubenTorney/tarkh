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
    static constexpr int kDefaultMaxDraft = 12;
    static constexpr int kMaxMatchCap     = 12;
    static constexpr int kRefreshHops     = 6;

    SamDrafter() { reset_automaton(); }

    void reset() {
        reset_automaton();
        hits_ = proposed_ = accepted_ = mlen_sum_ = 0;
        last_accepted_ = miss_cooldown_ = 0;
    }

    int64_t hits() const noexcept { return hits_; }
    int64_t proposed() const noexcept { return proposed_; }
    int64_t accepted() const noexcept { return accepted_; }
    size_t  num_states() const noexcept { return states_.size(); }
    void note_result(int n_proposed, int n_accepted) noexcept {
        if (n_proposed > 0) {
            ++hits_; proposed_ += n_proposed; accepted_ += n_accepted; last_accepted_ = n_accepted;
            if (n_accepted == 0) miss_cooldown_ = 8;
            else if (n_accepted >= 2) miss_cooldown_ = 0;
        } else { last_accepted_ = 0; if (miss_cooldown_ > 0) --miss_cooldown_; }
    }
    void note_neural_round() noexcept { last_accepted_ = 0; if (miss_cooldown_ > 0) --miss_cooldown_; }

    void log_summary(FILE * fp = stderr) const {
        if (!fp) return;
        const double pct = (proposed_ > 0) ? (100.0 * static_cast<double>(accepted_) / static_cast<double>(proposed_)) : 0.0;
        const double avg_m = (hits_ > 0) ? (static_cast<double>(mlen_sum_) / static_cast<double>(hits_)) : 0.0;
        std::fprintf(fp, "[sam] hits=%lld proposed=%lld accepted=%lld (%.1f%%) avg_mlen=%.1f states=%zu\n",
                     static_cast<long long>(hits_), static_cast<long long>(proposed_),
                     static_cast<long long>(accepted_), pct, avg_m, states_.size());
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

        const bool active_streak = (last_accepted_ >= 2);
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

        int eff_cap = std::min(max_draft, kDefaultMaxDraft);
        if (best_mlen == 2) eff_cap = std::min(eff_cap, active_streak ? 4 : 2);
        else if (best_mlen == 3 && !active_streak) eff_cap = std::min(eff_cap, 4);
        else if (best_mlen <= 5 && !active_streak) eff_cap = std::min(eff_cap, has_neural_drafter ? 5 : 6);
        else if (best_mlen < 8 && !active_streak) eff_cap = std::min(eff_cap, 8);

        const int k = std::min(eff_cap, raw_avail);
        int out_k = 0;
        for (int t = 0; t < k; ++t) {
            const int32_t tok = history[static_cast<size_t>(best_pos + 1 + t)];
            if (tok < 0 || tok >= special_tok_lo) break;
            if ((eos_tok >= 0 && tok == eos_tok) || (im_end_tok >= 0 && tok == im_end_tok)) break;
            out_draft[out_k++] = tok;
        }
        if (out_k == 0 || (has_neural_drafter && !active_streak && out_k < 3)) return 0;
        mlen_sum_ += best_mlen;
        if (out_match_len) *out_match_len = best_mlen;
        return out_k;
    }

private:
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
