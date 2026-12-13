// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace qc {

// Ultra-lightweight Native Qwen4-35B-A3B Multi-Token Prediction (MTP) Drafter
// Tarkh Native Qwen4 Multi-Token Prediction (MTP) Drafter (0 duplicate tok_embd/output RAM,
// Script-Adaptive Multilingual Hot Vocab, and FreeLong O(1) 4K Sliding-Sink KV for 128K context).
class Qwen4MtpDrafter {
public:
    bool load(const std::string & mtp_path,
              const TensorInfo * trunk_tok_embd,
              const TensorInfo * trunk_output,
              ThreadPool & pool,
              int max_ctx,
              float rms_eps,
              float rope_theta,
              int n_rot = 64,
              int draft_vocab = 0,
              int override_k = 0,
              const std::string & hot_vocab_path = "") {
        pool_ = &pool;
        tok_embd_ = trunk_tok_embd;
        output_ = trunk_output;
        max_ctx_ = max_ctx;
        rms_eps_ = rms_eps;
        rope_theta_ = rope_theta;
        n_rot_ = n_rot;
        draft_vocab_ = draft_vocab;

        mtp_gguf_.open(mtp_path);
        // Advise OS: don't prefault duplicate token_embd/output inside MTP GGUF (0 MB wasted RAM!)
        const int n_blk = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.block_count", 41));
        int il = n_blk - 1;
        if (!mtp_gguf_.find("blk." + std::to_string(il) + ".nextn.eh_proj.weight")) il = n_blk;
        const std::string p = "blk." + std::to_string(il) + ".";

        n_embd_      = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.embedding_length", 2048));
        n_head_      = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.attention.head_count", 16));
        n_head_kv_   = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.attention.head_count_kv", 2));
        n_head_dim_  = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.attention.key_length", 256));
        n_ff_exp_    = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.expert_feed_forward_length", 512));
        n_ff_shexp_  = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.expert_shared_feed_forward_length", 512));
        n_expert_used_ = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.expert_used_count", 8));
        if (override_k > 0) n_expert_used_ = std::max(1, std::min(16, override_k));
        hc_count_    = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.hyper_connection.count", 4));
        hc_lr_       = static_cast<int>(mtp_gguf_.get_u32("qwen4exp.hyper_connection.low_rank", 256));
        n_vocab_     = static_cast<int>(output_->ne[1]);

        eh_proj_      = &mtp_gguf_.require(p + "nextn.eh_proj.weight");
        enorm_        = &mtp_gguf_.require(p + "nextn.enorm.weight");
        hnorm_        = &mtp_gguf_.require(p + "nextn.hnorm.weight");
        hc_head_norm_ = &mtp_gguf_.require(p + "nextn.hc_head_norm.weight");
        hc_head_down_ = &mtp_gguf_.require(p + "nextn.hc_head_down.weight");
        hc_head_up_   = &mtp_gguf_.require(p + "nextn.hc_head_up.weight");

        hc_attn_norm_        = &mtp_gguf_.require(p + "hc_attn_norm.weight");
        hc_attn_up_          = &mtp_gguf_.require(p + "hc_attn_up.weight");
        hc_attn_down_inject_ = mtp_gguf_.find(p + "hc_attn_down_inject.weight");
        if (!hc_attn_down_inject_) {
            hc_attn_down_   = &mtp_gguf_.require(p + "hc_attn_down.weight");
            hc_attn_inject_ = &mtp_gguf_.require(p + "hc_attn_inject.weight");
        }
        hc_ffn_norm_        = &mtp_gguf_.require(p + "hc_ffn_norm.weight");
        hc_ffn_up_          = &mtp_gguf_.require(p + "hc_ffn_up.weight");
        hc_ffn_down_inject_ = mtp_gguf_.find(p + "hc_ffn_down_inject.weight");
        if (!hc_ffn_down_inject_) {
            hc_ffn_down_   = &mtp_gguf_.require(p + "hc_ffn_down.weight");
            hc_ffn_inject_ = &mtp_gguf_.require(p + "hc_ffn_inject.weight");
        }

        wq_     = &mtp_gguf_.require(p + "attn_q.weight");
        wk_     = &mtp_gguf_.require(p + "attn_k.weight");
        wv_     = &mtp_gguf_.require(p + "attn_v.weight");
        wo_     = &mtp_gguf_.require(p + "attn_output.weight");
        q_norm_ = &mtp_gguf_.require(p + "attn_q_norm.weight");
        k_norm_ = &mtp_gguf_.require(p + "attn_k_norm.weight");

        ffn_gate_inp_       = &mtp_gguf_.require(p + "ffn_gate_inp.weight");
        ffn_gate_exps_      = &mtp_gguf_.require(p + "ffn_gate_exps.weight");
        ffn_up_exps_        = &mtp_gguf_.require(p + "ffn_up_exps.weight");
        ffn_down_exps_      = &mtp_gguf_.require(p + "ffn_down_exps.weight");
        ffn_gate_inp_shexp_ = mtp_gguf_.find(p + "ffn_gate_inp_shexp.weight");
        ffn_gate_shexp_     = mtp_gguf_.find(p + "ffn_gate_shexp.weight");
        ffn_up_shexp_       = mtp_gguf_.find(p + "ffn_up_shexp.weight");
        ffn_down_shexp_     = mtp_gguf_.find(p + "ffn_down_shexp.weight");
        n_expert_ = static_cast<int>(ffn_gate_inp_->ne[1]);
        if (n_expert_used_ > n_expert_) n_expert_used_ = n_expert_;
        q2_sym_   = (mtp_gguf_.get_u32("quanta.q2_sym", 0) != 0);
        q2_vq16_  = (mtp_gguf_.get_u32("quanta.q2_vq16", 0) != 0);
        had_seed_ = mtp_gguf_.get_u32("quanta.had_seed", 0);
        had_mask_ = mtp_gguf_.get_u32("quanta.had_mask", 0);
        if (had_seed_ != 0 && (had_mask_ & 1u) != 0 && (n_embd_ % 128) == 0) {
            had_signs_in_.resize(static_cast<size_t>(n_embd_));
            hadamard_make_signs(had_seed_, il, 0, n_embd_, had_signs_in_.data());
        }
        if (had_seed_ != 0 && (had_mask_ & 2u) != 0 && (n_ff_exp_ % 128) == 0) {
            had_signs_dn_.resize(static_cast<size_t>(n_ff_exp_));
            hadamard_make_signs(had_seed_, il, 1, n_ff_exp_, had_signs_dn_.data());
        }

        // Release page cache on unused MTP tok_embd & output tensors (saves ~700 MiB RAM!)
        for (const char * drop_name : {"token_embd.weight", "output.weight"}) {
            if (const auto * t = mtp_gguf_.find(drop_name)) {
                const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
                const uintptr_t a0 = reinterpret_cast<uintptr_t>(t->data) & ~(ps - 1);
                const uintptr_t a1 = (reinterpret_cast<uintptr_t>(t->data) + t->total_bytes() + ps - 1) & ~(ps - 1);
                ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_DONTNEED);
            }
        }

        // Precompute RoPE & scratch buffers (ZERO malloc during draft!)
        const int H = n_embd_;
        const int HC_DIM = hc_count_ * H;
        rope_inv_freq_.resize(n_rot_ / 2);
        for (int i = 0; i < n_rot_ / 2; ++i) {
            rope_inv_freq_[i] = 1.0f / std::pow(rope_theta_, (2.0f * i) / n_rot_);
        }
        kv_n_blk_ = n_head_dim_ / 32;
        kv_win_ = std::max(1, std::min(max_ctx_, kMtpKvCap));
        kv_k_.resize(static_cast<size_t>(kv_win_) * n_head_kv_ * kv_n_blk_);
        kv_v_.resize(static_cast<size_t>(kv_win_) * n_head_kv_ * kv_n_blk_);

        e_buf_.resize(H);
        h_norm_.resize(HC_DIM);
        eh_cat_.resize(static_cast<size_t>(hc_count_) * (2 * H));
        res_hc_.resize(HC_DIM);
        hc_xn_.resize(HC_DIM);
        hc_lo_inj_.resize(hc_lr_ + hc_count_);
        hc_gate_.resize(HC_DIM);
        cur_.resize(H);
        block_out_.resize(H);
        attn_q_full_.resize(n_head_ * n_head_dim_ * 2);
        attn_k_.resize(n_head_kv_ * n_head_dim_);
        attn_v_.resize(n_head_kv_ * n_head_dim_);
        attn_out_.resize(n_head_ * n_head_dim_);
        attn_scores_.assign(n_head_, std::vector<float>(kv_win_));
        router_logits_.resize(n_expert_);
        exp_outs_.resize(static_cast<size_t>(n_expert_used_) * H);
        exp_tg_.assign(n_expert_used_, std::vector<float>(n_ff_exp_));
        exp_tu_.assign(n_expert_used_, std::vector<float>(n_ff_exp_));
        exp_tmid_.assign(n_expert_used_, std::vector<float>(n_ff_exp_));
        exp_mq8_.assign(n_expert_used_, std::vector<BlockQ8_0>(n_ff_exp_ / 32 + 2));
        exp_mq8k_.assign(n_expert_used_, std::vector<BlockQ8_K>(n_ff_exp_ / 256 + 2));
        exp_mpre64_.assign(n_expert_used_, std::vector<PreQ8_0_64>(n_ff_exp_ / 64 + 2));
        sh_gate_.resize(n_ff_shexp_);
        sh_up_.resize(n_ff_shexp_);
        sh_out_.resize(H);
        head_h_.resize(H);
        logits_.resize(n_vocab_);
        x_q8_.resize(std::max(HC_DIM, n_head_ * n_head_dim_) / 32 + 4);
        x_q8k_.resize(std::max(HC_DIM, n_head_ * n_head_dim_) / 256 + 4);
        x_pre32_.resize(std::max(HC_DIM, n_head_ * n_head_dim_) / 32 + 4);
        x_pre64_.resize(std::max(HC_DIM, n_head_ * n_head_dim_) / 64 + 4);
        eh_q8_.resize(static_cast<size_t>(hc_count_) * ((2 * H) / 32));
        eh_q8k_.resize(static_cast<size_t>(hc_count_) * ((2 * H) / 256));
        eh_pre_.resize(static_cast<size_t>(hc_count_) * ((2 * H) / 32));
        x_rot_.resize(H);
        x_tmac_.resize(H / 64 + 2);
        exp_mtmac_.assign(n_expert_used_, std::vector<TmacLut64>(n_ff_exp_ / 64 + 2));
        pack_mtp_q4();
        build_hot_vocab_q4_head(hot_vocab_path);
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    bool q2_sym() const { return q2_sym_; }
    bool q2_vq16() const { return q2_vq16_; }
    bool has_hadamard() const { return !had_signs_in_.empty() || !had_signs_dn_.empty(); }
    int hot_vocab_size() const { return hot_lm_q4_.valid() ? static_cast<int>(hot_vocab_ids_.size()) : 0; }
    int expert_used_count() const { return n_expert_used_; }
    size_t packed_count() const { return packed_q4_.size(); }

    void clear_prompt_tokens() {
        for (int32_t id : prompt_extra_ids_) {
            if (id >= 0 && id < static_cast<int32_t>(in_prompt_extra_.size())) in_prompt_extra_[id] = 0;
        }
        prompt_extra_ids_.clear();
        prompt_cjk_hits_ = 0;
        prompt_multi_hits_ = 0;
        prompt_total_seen_ = 0;
        use_cjk_slab_ = false;
        use_multi_slab_ = false;
    }

    // v1.4 Dynamic Prompt/Context Token Injection + Script-Adaptive Multilingual Hot Vocab:
    // - English/Code/European turns pay 0 extra RAM / 0 extra ms (staying strictly on base 32K hot_lm_q4_).
    // - CJK turns (>=2 tokens in [95K..145K)) lazily activate a cached 32K Q4_0 CJK slab ([98K..130K)) -> +33.6% ZH tok/s.
    // - Cyrillic/Arabic/Indic/Thai turns (>=6 tokens AND >=20% of tokens in [140K..248040)) lazily activate cached 40K slab.
    void register_prompt_tokens(const int32_t * toks, int n) {
        if (!hot_lm_q4_.valid() || !toks || n <= 0) return;
        const bool adaptive_ok = (n_vocab_ >= 248000 && static_cast<int>(hot_vocab_ids_.size()) < 90000);
        prompt_total_seen_ += n;
        for (int i = 0; i < n; ++i) {
            const int32_t id = toks[i];
            if (id < 0 || id >= n_vocab_) continue;
            if (adaptive_ok) {
                if (id >= 95000 && id < 145000) {
                    if (++prompt_cjk_hits_ >= 2 && !use_cjk_slab_) {
                        ensure_script_slab(cjk_vocab_ids_, cjk_lm_q4_, cjk_logits_, 98000, 130000);
                        if (cjk_lm_q4_.valid()) use_cjk_slab_ = true;
                    }
                } else if (id >= 140000 && id < 248040) {
                    if (++prompt_multi_hits_ >= 6 && prompt_multi_hits_ * 5 >= prompt_total_seen_ && !use_multi_slab_) {
                        ensure_script_slab(multi_vocab_ids_, multi_lm_q4_, multi_logits_, 140000, 180000);
                        if (multi_lm_q4_.valid()) use_multi_slab_ = true;
                    }
                }
            }
            if (in_hot_vocab_[id] || in_prompt_extra_[id]) continue;
            if (use_cjk_slab_ && id >= 98000 && id < 130000) continue;
            if (use_multi_slab_ && id >= 140000 && id < 180000) continue;
            if (prompt_extra_ids_.size() >= kMaxPromptExtra) break;
            in_prompt_extra_[id] = 1;
            prompt_extra_ids_.push_back(id);
        }
    }

    void reset() {
        kv_len_ = 0;
        clear_prompt_tokens();
    }
    void truncate_kv(int new_len) { kv_len_ = std::max(0, std::min(new_len, max_ctx_)); }
    const std::vector<float> & last_res_hc() const { return res_hc_; }

    int kv_window() const { return kv_win_; }

    // v1.3m + FreeLong O(1) 128K sync: Batched MTP KV + Hidden-State Resync.
    // On >4K prompts starting at 0, only populates sinks [0..63] + recent local tail [B-(kv_win-64)..B-1]
    // so 128K prefill MTP sync stays O(4096) instead of O(128K)!
    void step_batch_sync(const int32_t * tokens, const float * const * hs, int B, int start_pos) {
        if (!loaded_ || B <= 0) return;
        register_prompt_tokens(tokens, B);
        if (B == 1) {
            step(tokens[0], hs[0], start_pos, false);
            return;
        }
        auto run_range = [&](int lo, int hi) {
            constexpr int kChunk = 16;
            for (int off = lo; off < hi; off += kChunk) {
                const int C = std::min(kChunk, hi - off);
                if (C == 1) {
                    step(tokens[off], hs[off], start_pos + off, false);
                } else {
                    step_batch_sync_chunk(tokens + off, hs + off, C, start_pos + off);
                }
            }
        };
        if (start_pos == 0 && B > kv_win_) {
            const int sinks = std::min(kMtpKvSinks, kv_win_ / 2);
            const int tail_len = kv_win_ - sinks;
            run_range(0, sinks);
            run_range(B - tail_len, B);
            return;
        }
        run_range(0, B);
    }

    // Advance MTP KV cache + predict next draft token from (token_id, h_in[8192]) at position `pos`!
    // If compute_logits == false, only updates MTP KV cache & res_hc_ (fast sync on accepted prompt/tokens!).
    int32_t step(int32_t token_id, const float * h_in, int pos, bool compute_logits = true, float * out_conf = nullptr) {
        if (!compute_logits) register_prompt_tokens(&token_id, 1);
        const int H = n_embd_;
        const int HC = hc_count_;
        pool_->begin_active();

        // 1. e_norm = RMSNorm(tok_embd[token_id], enorm)
        dequant_row(*tok_embd_, token_id, e_buf_.data());
        rmsnorm_1d(e_buf_.data(), reinterpret_cast<const float *>(enorm_->data), e_buf_.data(), H, rms_eps_);

        // 2. h_norm[c] = RMSNorm(h_in[c], hnorm[c]), batched eh_proj across ALL HC=4 streams in 1 PackedQ4_0 i8mm pass!
        const float * whn = reinterpret_cast<const float *>(hnorm_->data);
        const int eh_k = 2 * H;
        const int eh_nb = eh_k / 32;
        const int eh_nbk = eh_k / 256;
        const bool eh_q8k = needs_q8k(eh_proj_->type);
        const float * eh_f_ptrs[8];
        const BlockQ8_0 * eh_q8_ptrs[8];
        const BlockQ8_K * eh_q8k_ptrs[8];
        const PreQ8_0_32 * eh_pre_ptrs[8];
        float * eh_dst_ptrs[8];
        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(h_in + c * H, whn + c * H, h_norm_.data() + c * H, H, rms_eps_);
            float * cat_c = eh_cat_.data() + static_cast<size_t>(c) * eh_k;
            std::memcpy(cat_c,     e_buf_.data(),          H * sizeof(float));
            std::memcpy(cat_c + H, h_norm_.data() + c * H, H * sizeof(float));
            eh_f_ptrs[c] = cat_c;
            if (eh_q8k) {
                quantize_q8_K(cat_c, eh_q8k_.data() + static_cast<size_t>(c) * eh_nbk, eh_k);
                eh_q8k_ptrs[c] = eh_q8k_.data() + static_cast<size_t>(c) * eh_nbk;
                eh_q8_ptrs[c] = nullptr;
                eh_pre_ptrs[c] = nullptr;
            } else {
                quantize_q8_0(cat_c, eh_q8_.data() + static_cast<size_t>(c) * eh_nb, eh_k);
                eh_q8_ptrs[c] = eh_q8_.data() + static_cast<size_t>(c) * eh_nb;
                prepare_q8_0_32(eh_q8_ptrs[c], eh_pre_.data() + static_cast<size_t>(c) * eh_nb, eh_k);
                eh_pre_ptrs[c] = eh_pre_.data() + static_cast<size_t>(c) * eh_nb;
                eh_q8k_ptrs[c] = nullptr;
            }
            eh_dst_ptrs[c] = res_hc_.data() + c * H;
        }
        const PackedQ4_0 * peh = find_packed(eh_proj_);
        pool_->parallel_steal(H, 64, [&](int r0, int r1) {
            if (peh) {
                matvec_packed_q4_0_pre_batch(*peh, r0, r1, eh_pre_ptrs, HC, eh_dst_ptrs);
            } else {
                matvec_rows_batch(eh_proj_->type, eh_proj_->data, eh_proj_->row_bytes(), eh_k, r0, r1,
                                  eh_f_ptrs, eh_q8_ptrs, eh_q8k_ptrs, HC, eh_dst_ptrs);
            }
        });

        // 3. Attention HC mix + Full GQA Attn + HC combine
        float attn_inj[8];
        run_hc_mix(res_hc_.data(), hc_attn_norm_, hc_attn_down_inject_, hc_attn_down_,
                   hc_attn_inject_, hc_attn_up_, cur_.data(), attn_inj);
        run_full_attn(pos, cur_.data(), block_out_.data());
        hc_combine_inplace(res_hc_.data(), block_out_.data(), attn_inj);

        // 4. FFN HC mix + MoE + Shared Expert + HC combine
        float ffn_inj[8];
        run_hc_mix(res_hc_.data(), hc_ffn_norm_, hc_ffn_down_inject_, hc_ffn_down_,
                   hc_ffn_inject_, hc_ffn_up_, cur_.data(), ffn_inj);
        run_moe(cur_.data(), block_out_.data());
        hc_combine_inplace(res_hc_.data(), block_out_.data(), ffn_inj);

        kv_len_ = pos + 1;
        if (!compute_logits) {
            pool_->end_active();
            return -1;
        }

        // 5. MTP Head HC mix + BalancedFreq Hot-16K/32K Packed Q4_0 Draft LM head + Dynamic Prompt Token Injection!
        run_hc_mix(res_hc_.data(), hc_head_norm_, nullptr, hc_head_down_, nullptr, hc_head_up_, head_h_.data(), nullptr);
        const int V = n_vocab_;
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();

        if (hot_lm_q4_.valid() && !hot_vocab_ids_.empty()) {
            const int hot_n = static_cast<int>(hot_vocab_ids_.size());
            const int n_extra = static_cast<int>(prompt_extra_ids_.size());
            quantize_q8_0(head_h_.data(), x_q8_.data(), k);
            if (x_pre32_.size() < static_cast<size_t>(k / 32 + 2)) x_pre32_.resize(k / 32 + 4);
            prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), k);
            if (n_extra > 0 && needs_q8k(output_->type)) {
                quantize_q8_K(head_h_.data(), x_q8k_.data(), k);
            }
            pool_->parallel_steal(hot_n, 256, [&](int r0, int r1) {
                matvec_packed_q4_0_pre(hot_lm_q4_, r0, r1, x_pre32_.data(), hot_logits_.data());
            });
            const int cjk_n = (use_cjk_slab_ && cjk_lm_q4_.valid()) ? static_cast<int>(cjk_vocab_ids_.size()) : 0;
            if (cjk_n > 0) {
                pool_->parallel_steal(cjk_n, 256, [&](int r0, int r1) {
                    matvec_packed_q4_0_pre(cjk_lm_q4_, r0, r1, x_pre32_.data(), cjk_logits_.data());
                });
            }
            const int multi_n = (use_multi_slab_ && multi_lm_q4_.valid()) ? static_cast<int>(multi_vocab_ids_.size()) : 0;
            if (multi_n > 0) {
                pool_->parallel_steal(multi_n, 256, [&](int r0, int r1) {
                    matvec_packed_q4_0_pre(multi_lm_q4_, r0, r1, x_pre32_.data(), multi_logits_.data());
                });
            }
            if (n_extra > 0) {
                auto score_extra = [&](int j0, int j1) {
                    for (int j = j0; j < j1; ++j) {
                        const int32_t id = prompt_extra_ids_[j];
                        matvec_rows(output_->type, output_->data + static_cast<size_t>(id) * rs, rs, k, 0, 1,
                                    head_h_.data(), x_q8_.data(), x_q8k_.data(), &prompt_logits_[j]);
                    }
                };
                if (n_extra >= 64) {
                    pool_->parallel_steal(n_extra, 16, score_extra);
                } else {
                    score_extra(0, n_extra);
                }
            }
            int32_t best = hot_vocab_ids_[0];
            float m1 = hot_logits_[0];
            for (int i = 1; i < hot_n; ++i) {
                if (hot_logits_[i] > m1) { m1 = hot_logits_[i]; best = hot_vocab_ids_[i]; }
            }
            for (int i = 0; i < cjk_n; ++i) {
                if (cjk_logits_[i] > m1) { m1 = cjk_logits_[i]; best = cjk_vocab_ids_[i]; }
            }
            for (int i = 0; i < multi_n; ++i) {
                if (multi_logits_[i] > m1) { m1 = multi_logits_[i]; best = multi_vocab_ids_[i]; }
            }
            for (int j = 0; j < n_extra; ++j) {
                if (prompt_logits_[j] > m1) { m1 = prompt_logits_[j]; best = prompt_extra_ids_[j]; }
            }
            if (out_conf) {
                float se = 0.0f;
                for (int i = 0; i < hot_n; ++i) se += fast_exp_neg(hot_logits_[i] - m1);
                for (int i = 0; i < cjk_n; ++i) se += fast_exp_neg(cjk_logits_[i] - m1);
                for (int i = 0; i < multi_n; ++i) se += fast_exp_neg(multi_logits_[i] - m1);
                for (int j = 0; j < n_extra; ++j) se += fast_exp_neg(prompt_logits_[j] - m1);
                *out_conf = 1.0f / std::max(se, 1e-12f);
            }
            pool_->end_active();
            return best;
        }

        const int eff_dv = (draft_vocab_ == 0) ? 32768 : draft_vocab_;
        const int hot_n = (eff_dv > 0 && eff_dv < V) ? eff_dv : V;
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        quantize_in(head_h_.data(), k, output_->type);

        pool_->parallel_steal(hot_n, 256, [&](int r0, int r1) {
            matvec_rows(output_->type, output_->data, rs, k, r0, r1, head_h_.data(), x_q8_.data(), x_q8k_.data(), logits_.data());
        });
        if (hot_n < V && sp_end > sp_start) {
            matvec_rows(output_->type, output_->data, rs, k, sp_start, sp_end, head_h_.data(), x_q8_.data(), x_q8k_.data(), logits_.data());
        }

        int32_t best = 0;
        float m1 = -1e30f;
        for (int i = 0; i < hot_n; ++i) {
            if (logits_[i] > m1) { m1 = logits_[i]; best = i; }
        }
        if (hot_n < V && sp_end > sp_start) {
            for (int i = sp_start; i < sp_end; ++i) {
                if (logits_[i] > m1) { m1 = logits_[i]; best = i; }
            }
        }
        if (out_conf) {
            float se = 0.0f;
            for (int i = 0; i < hot_n; ++i) se += fast_exp_neg(logits_[i] - m1);
            if (hot_n < V && sp_end > sp_start) {
                for (int i = sp_start; i < sp_end; ++i) se += fast_exp_neg(logits_[i] - m1);
            }
            *out_conf = 1.0f / std::max(se, 1e-12f);
        }
        pool_->end_active();
        return best;
    }

private:
    static constexpr size_t kMaxPromptExtra = 1024;
    static constexpr int kMtpKvCap = 4096;
    static constexpr int kMtpKvSinks = 64;
    bool loaded_ = false;
    bool q2_sym_ = false;
    bool q2_vq16_ = false;
    uint32_t had_seed_ = 0;
    uint32_t had_mask_ = 0;
    GgufFile mtp_gguf_;
    ThreadPool * pool_ = nullptr;
    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_ = nullptr;

    int max_ctx_ = 2048, kv_win_ = 2048, kv_len_ = 0, kv_n_blk_ = 8;
    int n_embd_ = 2048, n_head_ = 16, n_head_kv_ = 2, n_head_dim_ = 256, n_rot_ = 64;
    int n_ff_exp_ = 512, n_ff_shexp_ = 512, n_expert_ = 256, n_expert_used_ = 8;
    int hc_count_ = 4, hc_lr_ = 256, n_vocab_ = 248320, draft_vocab_ = 32768;
    float rms_eps_ = 1e-6f, rope_theta_ = 10000000.0f;

    const TensorInfo * eh_proj_ = nullptr, * enorm_ = nullptr, * hnorm_ = nullptr;
    const TensorInfo * hc_head_norm_ = nullptr, * hc_head_down_ = nullptr, * hc_head_up_ = nullptr;
    const TensorInfo * hc_attn_norm_ = nullptr, * hc_attn_up_ = nullptr;
    const TensorInfo * hc_attn_down_inject_ = nullptr, * hc_attn_down_ = nullptr, * hc_attn_inject_ = nullptr;
    const TensorInfo * hc_ffn_norm_ = nullptr, * hc_ffn_up_ = nullptr;
    const TensorInfo * hc_ffn_down_inject_ = nullptr, * hc_ffn_down_ = nullptr, * hc_ffn_inject_ = nullptr;
    const TensorInfo * wq_ = nullptr, * wk_ = nullptr, * wv_ = nullptr, * wo_ = nullptr;
    const TensorInfo * q_norm_ = nullptr, * k_norm_ = nullptr;
    const TensorInfo * ffn_gate_inp_ = nullptr, * ffn_gate_exps_ = nullptr, * ffn_up_exps_ = nullptr, * ffn_down_exps_ = nullptr;
    const TensorInfo * ffn_gate_inp_shexp_ = nullptr, * ffn_gate_shexp_ = nullptr, * ffn_up_shexp_ = nullptr, * ffn_down_shexp_ = nullptr;

    std::vector<float> rope_inv_freq_;
    std::vector<BlockQ8_0> kv_k_, kv_v_;
    std::vector<float> e_buf_, h_norm_, eh_cat_, res_hc_, hc_xn_, hc_lo_inj_, hc_gate_, cur_, block_out_;
    std::vector<float> attn_q_full_, attn_k_, attn_v_, attn_out_, router_logits_, exp_outs_, sh_gate_, sh_up_, sh_out_, head_h_, logits_;
    std::vector<std::vector<float>> attn_scores_, exp_tg_, exp_tu_, exp_tmid_;
    std::vector<std::vector<BlockQ8_0>> exp_mq8_;
    std::vector<std::vector<BlockQ8_K>> exp_mq8k_;
    std::vector<std::vector<PreQ8_0_64>> exp_mpre64_;
    std::vector<BlockQ8_0> x_q8_, eh_q8_;
    std::vector<BlockQ8_K> x_q8k_, eh_q8k_;
    std::vector<PreQ8_0_32> x_pre32_, eh_pre_;
    std::vector<PreQ8_0_64> x_pre64_;
    std::vector<float> had_signs_in_, had_signs_dn_, x_rot_;
    std::vector<TmacLut64> x_tmac_;
    std::vector<std::vector<TmacLut64>> exp_mtmac_;
    std::vector<int32_t> hot_vocab_ids_, prompt_extra_ids_;
    std::vector<int32_t> cjk_vocab_ids_, multi_vocab_ids_;
    std::vector<uint8_t> in_hot_vocab_, in_prompt_extra_;
    std::vector<float> hot_logits_, prompt_logits_;
    std::vector<float> cjk_logits_, multi_logits_;
    PackedQ4_0 hot_lm_q4_, cjk_lm_q4_, multi_lm_q4_;
    int prompt_cjk_hits_ = 0, prompt_multi_hits_ = 0, prompt_total_seen_ = 0;
    bool use_cjk_slab_ = false, use_multi_slab_ = false;
    std::unordered_map<const TensorInfo *, PackedQ4_0> packed_q4_;

    inline const PackedQ4_0 * find_packed(const TensorInfo * t) const {
        if (!t || packed_q4_.empty()) return nullptr;
        auto it = packed_q4_.find(t);
        return (it != packed_q4_.end()) ? &it->second : nullptr;
    }

    void pack_mtp_q4() {
        const TensorInfo * list[] = {
            eh_proj_, hc_head_down_, hc_head_up_,
            hc_attn_down_inject_, hc_attn_down_, hc_attn_up_,
            hc_ffn_down_inject_, hc_ffn_down_, hc_ffn_up_,
            wq_, wk_, wv_, wo_,
            ffn_gate_shexp_, ffn_up_shexp_, ffn_down_shexp_
        };
        pool_->begin_active();
        for (const TensorInfo * src : list) {
            if (!src || src->type != TensorType::Q4_0) continue;
            const int rows = static_cast<int>(src->ne[1]);
            const int cols = static_cast<int>(src->ne[0]);
            if (rows < 4 || (cols & 31) != 0) continue;
            auto & dst = packed_q4_[src];
            dst.allocate(rows, cols, 32);
            const int ng = (rows + 3) / 4;
            pool_->parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) dst.pack_row_group(*src, g * 4);
            });
            mtp_gguf_.drop_tensor_page_cache(*src);
        }
        pool_->end_active();
    }

    void build_hot_vocab_q4_head(const std::string & hot_vocab_path) {
        if (draft_vocab_ < 0 || !output_) return;
        std::vector<int32_t> raw_ids;
        if (!hot_vocab_path.empty()) {
            FILE * f = std::fopen(hot_vocab_path.c_str(), "rb");
            if (f) {
                char magic[4] = {};
                uint32_t cnt = 0;
                if (std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "QHV1", 4) == 0 &&
                    std::fread(&cnt, sizeof(uint32_t), 1, f) == 1 && cnt > 0 && cnt <= static_cast<uint32_t>(n_vocab_)) {
                    std::vector<uint32_t> tmp(cnt);
                    if (std::fread(tmp.data(), sizeof(uint32_t), cnt, f) == cnt) {
                        raw_ids.reserve(cnt);
                        for (uint32_t v : tmp) {
                            if (v < static_cast<uint32_t>(n_vocab_)) raw_ids.push_back(static_cast<int32_t>(v));
                        }
                    }
                }
                std::fclose(f);
            }
        }
        if (raw_ids.empty()) {
            if (const auto * hv = mtp_gguf_.get_kv("quanta.hot_vocab_ids"); hv && !hv->arr_i.empty()) {
                raw_ids.reserve(hv->arr_i.size());
                for (int64_t v : hv->arr_i) {
                    if (v >= 0 && v < n_vocab_) raw_ids.push_back(static_cast<int32_t>(v));
                }
            }
        }
        if (raw_ids.empty()) {
            const int fallback_n = (draft_vocab_ > 0)
                ? std::min(draft_vocab_, n_vocab_)
                : std::min(32768, n_vocab_);
            raw_ids.reserve(static_cast<size_t>(fallback_n));
            for (int32_t id = 0; id < fallback_n; ++id) raw_ids.push_back(id);
        }

        const int target_n = (draft_vocab_ > 0)
            ? std::min<int>(draft_vocab_, static_cast<int>(raw_ids.size()))
            : std::min<int>(32768, static_cast<int>(raw_ids.size()));

        in_hot_vocab_.assign(static_cast<size_t>(n_vocab_), 0);
        in_prompt_extra_.assign(static_cast<size_t>(n_vocab_), 0);
        hot_vocab_ids_.clear();
        hot_vocab_ids_.reserve(static_cast<size_t>(target_n) + 64);

        // Always pin Qwen4 special tokens [248040..248076) inside the Hot-Q4_0 head so EOS/im_end are 100% present!
        const int sp0 = std::min(n_vocab_, 248040);
        const int sp1 = std::min(n_vocab_, 248076);
        for (int id = sp0; id < sp1; ++id) {
            if (!in_hot_vocab_[id]) {
                in_hot_vocab_[id] = 1;
                hot_vocab_ids_.push_back(id);
            }
        }
        for (int32_t id : raw_ids) {
            if (static_cast<int>(hot_vocab_ids_.size()) >= target_n) break;
            if (!in_hot_vocab_[id]) {
                in_hot_vocab_[id] = 1;
                hot_vocab_ids_.push_back(id);
            }
        }
        if (hot_vocab_ids_.empty()) return;

        const int hot_n = static_cast<int>(hot_vocab_ids_.size());
        const int cols = static_cast<int>(output_->ne[0]);
        if ((cols & 31) != 0) return;
        const int nb = cols / 32;
        hot_lm_q4_.allocate(hot_n, cols, 32);
        const int ng = (hot_n + 3) / 4;
        pool_->begin_active();
        if (output_->type == TensorType::Q4_0) {
            pool_->parallel_steal(ng, 32, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) {
                    hot_lm_q4_.pack_indexed_row_group(*output_, g, hot_vocab_ids_.data(), hot_n);
                }
            });
        } else {
            pool_->parallel_steal(ng, 16, [&](int g0, int g1) {
                std::vector<float> frow(static_cast<size_t>(cols));
                std::vector<BlockQ4_0> q4[4];
                for (int j = 0; j < 4; ++j) q4[j].resize(static_cast<size_t>(nb));
                for (int g = g0; g < g1; ++g) {
                    const int r4 = g * 4;
                    for (int j = 0; j < 4; ++j) {
                        const int32_t id = (r4 + j < hot_n) ? hot_vocab_ids_[r4 + j] : hot_vocab_ids_[hot_n - 1];
                        dequant_row(*output_, id, frow.data());
                        quantize_q4_0(frow.data(), q4[j].data(), cols);
                    }
                    TileQ4_0_4r * dst = hot_lm_q4_.tiles + static_cast<size_t>(g) * nb;
                    for (int i = 0; i < nb; ++i) {
                        dst[i].d[0] = q4[0][i].d;
                        dst[i].d[1] = q4[1][i].d;
                        dst[i].d[2] = q4[2][i].d;
                        dst[i].d[3] = q4[3][i].d;
                        std::memcpy(dst[i].qs +  0, q4[0][i].qs, 16);
                        std::memcpy(dst[i].qs + 16, q4[1][i].qs, 16);
                        std::memcpy(dst[i].qs + 32, q4[2][i].qs, 16);
                        std::memcpy(dst[i].qs + 48, q4[3][i].qs, 16);
                    }
                }
            });
        }
        pool_->end_active();
        hot_logits_.resize(static_cast<size_t>(hot_n) + 4);
        prompt_logits_.resize(kMaxPromptExtra);
    }

    void ensure_script_slab(std::vector<int32_t> & ids_out, PackedQ4_0 & q4_out,
                            std::vector<float> & logits_out, int id_begin, int id_end) {
        if (q4_out.valid() || !output_ || !pool_) return;
        const int lo = std::max(0, std::min(id_begin, n_vocab_));
        const int hi = std::max(lo, std::min(id_end, n_vocab_));
        if (hi <= lo) return;
        ids_out.clear();
        ids_out.reserve(static_cast<size_t>(hi - lo));
        for (int32_t id = lo; id < hi; ++id) {
            if (!in_hot_vocab_[id]) ids_out.push_back(id);
        }
        const int n = static_cast<int>(ids_out.size());
        if (n <= 0) return;
        const int cols = static_cast<int>(output_->ne[0]);
        if ((cols & 31) != 0) return;
        const int nb = cols / 32;
        q4_out.allocate(n, cols, 32);
        const int ng = (n + 3) / 4;
        pool_->begin_active();
        if (output_->type == TensorType::Q4_0) {
            pool_->parallel_steal(ng, 32, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) {
                    q4_out.pack_indexed_row_group(*output_, g, ids_out.data(), n);
                }
            });
        } else {
            pool_->parallel_steal(ng, 16, [&](int g0, int g1) {
                std::vector<float> frow(static_cast<size_t>(cols));
                std::vector<BlockQ4_0> q4[4];
                for (int j = 0; j < 4; ++j) q4[j].resize(static_cast<size_t>(nb));
                for (int g = g0; g < g1; ++g) {
                    const int r4 = g * 4;
                    for (int j = 0; j < 4; ++j) {
                        const int32_t id = (r4 + j < n) ? ids_out[r4 + j] : ids_out[n - 1];
                        dequant_row(*output_, id, frow.data());
                        quantize_q4_0(frow.data(), q4[j].data(), cols);
                    }
                    TileQ4_0_4r * dst = q4_out.tiles + static_cast<size_t>(g) * nb;
                    for (int i = 0; i < nb; ++i) {
                        dst[i].d[0] = q4[0][i].d;
                        dst[i].d[1] = q4[1][i].d;
                        dst[i].d[2] = q4[2][i].d;
                        dst[i].d[3] = q4[3][i].d;
                        std::memcpy(dst[i].qs +  0, q4[0][i].qs, 16);
                        std::memcpy(dst[i].qs + 16, q4[1][i].qs, 16);
                        std::memcpy(dst[i].qs + 32, q4[2][i].qs, 16);
                        std::memcpy(dst[i].qs + 48, q4[3][i].qs, 16);
                    }
                }
            });
        }
        pool_->end_active();
        logits_out.resize(static_cast<size_t>(n) + 4);
    }

    static inline float silu_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return x;
        return x / (1.0f + std::exp(-x));
    }
    static inline float sigmoid_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return 1.0f;
        return 1.0f / (1.0f + std::exp(-x));
    }
    static inline void rmsnorm_1d(const float * x, const float * w, float * out, int n, float eps) {
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            float32x4_t a0 = vld1q_f32(x + i +  0), a1 = vld1q_f32(x + i +  4);
            float32x4_t a2 = vld1q_f32(x + i +  8), a3 = vld1q_f32(x + i + 12);
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / n + eps);
        const float32x4_t vinv = vdupq_n_f32(inv);
        i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(out + i +  0, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  0), vinv), vld1q_f32(w + i +  0)));
            vst1q_f32(out + i +  4, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  4), vinv), vld1q_f32(w + i +  4)));
            vst1q_f32(out + i +  8, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  8), vinv), vld1q_f32(w + i +  8)));
            vst1q_f32(out + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
        }
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#else
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / n + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
    }
    static inline bool needs_q8k(TensorType t) {
        return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K;
    }
    void quantize_in(const float * x, int k, TensorType t) {
        if (t == TensorType::F32) return;
        if (needs_q8k(t)) quantize_q8_K(x, x_q8k_.data(), k);
        else quantize_q8_0(x, x_q8_.data(), k);
    }
    void matvec_parallel(const TensorInfo & w, const float * x, float * dst) {
        const int k = static_cast<int>(w.ne[0]), m = static_cast<int>(w.ne[1]);
        const size_t rs = w.row_bytes();
        quantize_in(x, k, w.type);
        if (w.type == TensorType::Q4_0) {
            if (x_pre32_.size() < static_cast<size_t>(k / 32 + 2)) x_pre32_.resize(k / 32 + 4);
            prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), k);
        }
        const PackedQ4_0 * pq = (w.type == TensorType::Q4_0) ? find_packed(&w) : nullptr;
        const int grain = (m >= 1024) ? 64 : 16;
        pool_->parallel_steal(m, grain, [&](int r0, int r1) {
            if (pq) {
                matvec_packed_q4_0_pre(*pq, r0, r1, x_pre32_.data(), dst);
            } else if (w.type == TensorType::Q4_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = w.data + r * rs;
                    dot_q4_0_pre_4r(k, dst + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(k, w.data + r * rs, x_q8_.data());
            } else {
                matvec_rows(w.type, w.data, rs, k, r0, r1, x, x_q8_.data(), x_q8k_.data(), dst);
            }
        });
    }
    int kv_slot(int p) const {
        if (p < kv_win_) return p;
        const int sinks = std::min(kMtpKvSinks, kv_win_ / 2);
        const int ring = std::max(1, kv_win_ - sinks);
        return sinks + ((p - sinks) % ring);
    }
    BlockQ8_0 * kv_k_ptr(int p, int h) { return kv_k_.data() + (static_cast<size_t>(kv_slot(p)) * n_head_kv_ + h) * kv_n_blk_; }
    BlockQ8_0 * kv_v_ptr(int p, int h) { return kv_v_.data() + (static_cast<size_t>(kv_slot(p)) * n_head_kv_ + h) * kv_n_blk_; }

    void run_hc_mix(const float * res_hc, const TensorInfo * w_norm, const TensorInfo * w_down_inj,
                    const TensorInfo * w_down, const TensorInfo * w_inj, const TensorInfo * w_up,
                    float * out_mixed, float * out_inj) {
        const int H = n_embd_, HC = hc_count_;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);
        for (int c = 0; c < HC; ++c) rmsnorm_1d(res_hc + c * H, wn + c * H, hc_xn_.data() + c * H, H, rms_eps_);
        if (w_down_inj) {
            matvec_parallel(*w_down_inj, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < hc_lr_; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj) for (int c = 0; c < HC; ++c) out_inj[c] = hc_lo_inj_[hc_lr_ + c] * inv_hc;
        } else {
            matvec_parallel(*w_down, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < hc_lr_; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj && w_inj) {
                matvec_parallel(*w_inj, hc_xn_.data(), out_inj);
                for (int c = 0; c < HC; ++c) out_inj[c] *= inv_hc;
            }
        }
        matvec_parallel(*w_up, hc_lo_inj_.data(), hc_gate_.data());
        for (int i = 0; i < H; ++i) {
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) s += hc_xn_[c * H + i] * sigmoid_f(hc_gate_[c * H + i]);
            out_mixed[i] = s * inv_hc;
        }
    }
    void hc_combine_inplace(float * res_hc, const float * block_out, const float * inj) {
        const int H = n_embd_, HC = hc_count_;
        for (int c = 0; c < HC; ++c) {
            const float w = 2.0f * sigmoid_f(inj[c]);
            float * dst = res_hc + c * H;
            for (int i = 0; i < H; ++i) dst[i] += block_out[i] * w;
        }
    }
    void run_full_attn(int pos, const float * x, float * out) {
        const int nh = n_head_, nkv = n_head_kv_, dh = n_head_dim_, half = n_rot_ / 2;
        const int mq = static_cast<int>(wq_->ne[1]), mk = static_cast<int>(wk_->ne[1]), mv = static_cast<int>(wv_->ne[1]);
        const int k_in = static_cast<int>(wq_->ne[0]);
        if (needs_q8k(wq_->type) || needs_q8k(wk_->type) || needs_q8k(wv_->type)) quantize_q8_K(x, x_q8k_.data(), k_in);
        if (!needs_q8k(wq_->type) || !needs_q8k(wk_->type) || !needs_q8k(wv_->type)) quantize_q8_0(x, x_q8_.data(), k_in);
        const bool q4_pre = (wq_->type == TensorType::Q4_0);
        if (q4_pre) {
            if (x_pre32_.size() < static_cast<size_t>(k_in / 32 + 2)) x_pre32_.resize(k_in / 32 + 4);
            prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), k_in);
        }
        const PackedQ4_0 * pq = q4_pre ? find_packed(wq_) : nullptr;
        const PackedQ4_0 * pk = q4_pre ? find_packed(wk_) : nullptr;
        const PackedQ4_0 * pv = q4_pre ? find_packed(wv_) : nullptr;
        auto mv_qkv = [&](const TensorInfo * t, const PackedQ4_0 * pt, int r0, int r1, float * dst) {
            if (pt) { matvec_packed_q4_0_pre(*pt, r0, r1, x_pre32_.data(), dst); return; }
            matvec_rows(t->type, t->data, t->row_bytes(), k_in, r0, r1, x, x_q8_.data(), x_q8k_.data(), dst);
        };
        pool_->parallel_steal(mq + mk + mv, 64, [&](int r0, int r1) {
            if (r0 < mq) mv_qkv(wq_, pq, r0, std::min(r1, mq), attn_q_full_.data());
            if (r1 > mq && r0 < mq + mk) mv_qkv(wk_, pk, std::max(0, r0 - mq), std::min(r1 - mq, mk), attn_k_.data());
            if (r1 > mq + mk) mv_qkv(wv_, pv, std::max(0, r0 - mq - mk), std::min(r1 - mq - mk, mv), attn_v_.data());
        });
        const float * qnw = reinterpret_cast<const float *>(q_norm_->data);
        const float * knw = reinterpret_cast<const float *>(k_norm_->data);
        float ct[64], st[64];
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(pos) * rope_inv_freq_[i];
            ct[i] = std::cos(ang); st[i] = std::sin(ang);
        }
        for (int hk = 0; hk < nkv; ++hk) {
            float * kh = attn_k_.data() + hk * dh;
            rmsnorm_1d(kh, knw, kh, dh, rms_eps_);
            for (int i = 0; i < half; ++i) {
                const float x0 = kh[i], x1 = kh[i + half];
                kh[i] = x0 * ct[i] - x1 * st[i]; kh[i + half] = x0 * st[i] + x1 * ct[i];
            }
            quantize_q8_0(kh, kv_k_ptr(pos, hk), dh);
            quantize_q8_0(attn_v_.data() + hk * dh, kv_v_ptr(pos, hk), dh);
        }
        const int seq_len = pos + 1, gqa = nh / nkv;
        const int sinks = std::min(kMtpKvSinks, kv_win_ / 2);
        const int win_start = (seq_len > kv_win_) ? (seq_len - (kv_win_ - sinks)) : 0;
        const int active_len = (seq_len > kv_win_) ? kv_win_ : seq_len;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;
        if ((gqa & 3) == 0 && dh <= 256) {
            const int n_groups = nh / 4;
            pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                alignas(64) float acc[4][256];
                for (int gr = g0; gr < g1; ++gr) {
                    const int hbase = gr * 4;
                    const int hk = hbase / gqa;
                    const float * gh[4];
                    for (int q = 0; q < 4; ++q) {
                        float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                        gh[q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, rms_eps_);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i] = x0 * ct[i] - x1 * st[i]; qh[i + half] = x0 * st[i] + x1 * ct[i];
                        }
                        quantize_q8_0(qh, qq[q], dh);
                        for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                        std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                    }
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    auto attend_pos = [&](int t) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d, kv_k_ptr(t, hk), qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_v_ptr(t, hk), w[0], w[1], w[2], w[3]);
                    };
                    if (seq_len <= kv_win_) {
                        for (int t = 0; t < seq_len; ++t) attend_pos(t);
                    } else {
                        for (int t = 0; t < sinks; ++t) attend_pos(t);
                        for (int t = win_start; t < seq_len; ++t) attend_pos(t);
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        float * oh = attn_out_.data() + (hbase + q) * dh;
                        for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
                    }
                }
            });
        } else {
            pool_->parallel_steal(nh, 2, [&](int h0, int h1) {
                for (int h = h0; h < h1; ++h) {
                    float * scores = attn_scores_[h].data();
                    float * qh = attn_q_full_.data() + h * (2 * dh);
                    const float * gh = qh + dh;
                    rmsnorm_1d(qh, qnw, qh, dh, rms_eps_);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i] = x0 * ct[i] - x1 * st[i]; qh[i + half] = x0 * st[i] + x1 * ct[i];
                    }
                    const int hk = h / gqa;
                    float ms = -1e30f;
                    int idx_s = 0;
                    if (seq_len <= kv_win_) {
                        for (int t = 0; t < seq_len; ++t) {
                            const float sc = dot_q8_0_f32_1r(dh, kv_k_ptr(t, hk), qh) * scale;
                            scores[idx_s++] = sc; if (sc > ms) ms = sc;
                        }
                    } else {
                        for (int t = 0; t < sinks; ++t) {
                            const float sc = dot_q8_0_f32_1r(dh, kv_k_ptr(t, hk), qh) * scale;
                            scores[idx_s++] = sc; if (sc > ms) ms = sc;
                        }
                        for (int t = win_start; t < seq_len; ++t) {
                            const float sc = dot_q8_0_f32_1r(dh, kv_k_ptr(t, hk), qh) * scale;
                            scores[idx_s++] = sc; if (sc > ms) ms = sc;
                        }
                    }
                    float se = 0.0f;
                    for (int t = 0; t < active_len; ++t) { scores[t] = fast_exp_neg(scores[t] - ms); se += scores[t]; }
                    const float inv_e = 1.0f / se;
                    float * oh = attn_out_.data() + h * dh;
                    std::memset(oh, 0, dh * sizeof(float));
                    idx_s = 0;
                    if (seq_len <= kv_win_) {
                        for (int t = 0; t < seq_len; ++t) accum_q8_0_v(oh, kv_v_ptr(t, hk), dh, scores[idx_s++] * inv_e);
                    } else {
                        for (int t = 0; t < sinks; ++t) accum_q8_0_v(oh, kv_v_ptr(t, hk), dh, scores[idx_s++] * inv_e);
                        for (int t = win_start; t < seq_len; ++t) accum_q8_0_v(oh, kv_v_ptr(t, hk), dh, scores[idx_s++] * inv_e);
                    }
                    for (int i = 0; i < dh; ++i) oh[i] *= sigmoid_f(gh[i]);
                }
            });
        }
        matvec_parallel(*wo_, attn_out_.data(), out);
    }
    void run_moe(const float * x, float * out) {
        const int H = n_embd_, MI = n_ff_exp_, E = n_expert_, K = n_expert_used_;
        matvec_rows(ffn_gate_inp_->type, ffn_gate_inp_->data, ffn_gate_inp_->row_bytes(), H, 0, E, x, nullptr, nullptr, router_logits_.data());
        float ml = *std::max_element(router_logits_.begin(), router_logits_.end());
        float se = 0.0f;
        for (int e = 0; e < E; ++e) { router_logits_[e] = fast_exp_neg(router_logits_[e] - ml); se += router_logits_[e]; }
        for (int e = 0; e < E; ++e) router_logits_[e] /= se;
        int te[16]; float tw[16]; float ws = 0.0f;
        for (int k = 0; k < K; ++k) {
            int best = 0; float bv = -1.0f;
            for (int e = 0; e < E; ++e) if (router_logits_[e] > bv) { bv = router_logits_[e]; best = e; }
            te[k] = best; tw[k] = bv; ws += bv; router_logits_[best] = -2.0f;
        }
        const float inv_ws = 1.0f / std::max(ws, 1e-12f);
        for (int k = 0; k < K; ++k) tw[k] *= inv_ws;
        const bool gu_q2 = (ffn_gate_exps_->type == TensorType::Q2_0);
        const bool dn_q2 = (ffn_down_exps_->type == TensorType::Q2_0);
        const bool has_had_in = !had_signs_in_.empty();
        const bool has_had_dn = !had_signs_dn_.empty();
        const bool sh_q8k = (ffn_gate_shexp_ && needs_q8k(ffn_gate_shexp_->type)) ||
                            (ffn_up_shexp_   && needs_q8k(ffn_up_shexp_->type));
        const bool sh_q8  = (ffn_gate_shexp_ && !needs_q8k(ffn_gate_shexp_->type)) ||
                            (ffn_up_shexp_   && !needs_q8k(ffn_up_shexp_->type));
        const bool exp_q8k = needs_q8k(ffn_gate_exps_->type) || needs_q8k(ffn_up_exps_->type);
        const bool exp_q8  = gu_q2 || !needs_q8k(ffn_gate_exps_->type) || !needs_q8k(ffn_up_exps_->type);
        const float * x_moe = x;
        if (has_had_in) {
            hadamard_rotate_128(x, had_signs_in_.data(), x_rot_.data(), H);
            x_moe = x_rot_.data();
        }
        if (exp_q8k) quantize_q8_K(x_moe, x_q8k_.data(), H);
        if (exp_q8)  quantize_q8_0(x_moe, x_q8_.data(), H);
        if (gu_q2)   prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), H);
        const bool down_q8k = needs_q8k(ffn_down_exps_->type);
        std::memset(out, 0, H * sizeof(float));
        const size_t g_sl = ffn_gate_exps_->slice_bytes(), u_sl = ffn_up_exps_->slice_bytes(), d_sl = ffn_down_exps_->slice_bytes();
        const size_t g_rs = ffn_gate_exps_->row_bytes(),   u_rs = ffn_up_exps_->row_bytes(),   d_rs = ffn_down_exps_->row_bytes();
        pool_->parallel_steal(K, 1, [&](int k0, int k1) {
            for (int k = k0; k < k1; ++k) {
                const int eid = te[k];
                const uint8_t * gp = ffn_gate_exps_->data + static_cast<size_t>(eid) * g_sl;
                const uint8_t * up = ffn_up_exps_->data   + static_cast<size_t>(eid) * u_sl;
                const uint8_t * dp = ffn_down_exps_->data + static_cast<size_t>(eid) * d_sl;
                if (gu_q2 && q2_vq16_) {
                    matvec_q2_0_vq16_pre(gp, g_rs, H, 0, MI, x_pre64_.data(), exp_tg_[k].data());
                    matvec_q2_0_vq16_pre(up, u_rs, H, 0, MI, x_pre64_.data(), exp_tu_[k].data());
                } else if (gu_q2) {
                    matvec_q2_0_pre(gp, g_rs, H, 0, MI, x_pre64_.data(), exp_tg_[k].data(), q2_sym_);
                    matvec_q2_0_pre(up, u_rs, H, 0, MI, x_pre64_.data(), exp_tu_[k].data(), q2_sym_);
                } else {
                    matvec_rows(ffn_gate_exps_->type, gp, g_rs, H, 0, MI, x_moe, x_q8_.data(), x_q8k_.data(), exp_tg_[k].data());
                    matvec_rows(ffn_up_exps_->type,   up, u_rs, H, 0, MI, x_moe, x_q8_.data(), x_q8k_.data(), exp_tu_[k].data());
                }
                for (int i = 0; i < MI; ++i) exp_tmid_[k][i] = silu_f(exp_tg_[k][i]) * exp_tu_[k][i];
                if (has_had_dn) {
                    hadamard_rotate_128(exp_tmid_[k].data(), had_signs_dn_.data(), exp_tmid_[k].data(), MI);
                }
                if (dn_q2) {
                    quantize_q8_0(exp_tmid_[k].data(), exp_mq8_[k].data(), MI);
                    prepare_q8_0_64(exp_mq8_[k].data(), exp_mpre64_[k].data(), MI);
                    if (q2_vq16_) {
                        matvec_q2_0_vq16_pre(dp, d_rs, MI, 0, H, exp_mpre64_[k].data(), exp_outs_.data() + static_cast<size_t>(k) * H);
                    } else {
                        matvec_q2_0_pre(dp, d_rs, MI, 0, H, exp_mpre64_[k].data(), exp_outs_.data() + static_cast<size_t>(k) * H, q2_sym_);
                    }
                } else {
                    if (down_q8k) quantize_q8_K(exp_tmid_[k].data(), exp_mq8k_[k].data(), MI);
                    else          quantize_q8_0(exp_tmid_[k].data(), exp_mq8_[k].data(),  MI);
                    matvec_rows(ffn_down_exps_->type, dp, d_rs, MI, 0, H, exp_tmid_[k].data(), exp_mq8_[k].data(), exp_mq8k_[k].data(), exp_outs_.data() + static_cast<size_t>(k) * H);
                }
            }
        });
        for (int k = 0; k < K; ++k) {
            const float wk = tw[k];
            const float * y = exp_outs_.data() + static_cast<size_t>(k) * H;
            for (int i = 0; i < H; ++i) out[i] += y[i] * wk;
        }
        if (ffn_gate_shexp_ && ffn_up_shexp_ && ffn_down_shexp_) {
            // Re-quantize unrotated x for shared expert whenever routed MoE used Hadamard!
            if (has_had_in) {
                if (sh_q8k) quantize_q8_K(x, x_q8k_.data(), H);
                if (sh_q8)  quantize_q8_0(x, x_q8_.data(), H);
            }
            const int SI = n_ff_shexp_;
            float sh_g = 1.0f;
            if (ffn_gate_inp_shexp_) {
                const float * wg = reinterpret_cast<const float *>(ffn_gate_inp_shexp_->data);
                float d = 0.0f; for (int i = 0; i < H; ++i) d += wg[i] * x[i];
                sh_g = sigmoid_f(d);
            }
            const PackedQ4_0 * psg = (ffn_gate_shexp_->type == TensorType::Q4_0) ? find_packed(ffn_gate_shexp_) : nullptr;
            const PackedQ4_0 * psu = (ffn_up_shexp_->type == TensorType::Q4_0) ? find_packed(ffn_up_shexp_) : nullptr;
            if (psg || psu) {
                if (x_pre32_.size() < static_cast<size_t>(H / 32 + 2)) x_pre32_.resize(H / 32 + 4);
                prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), H);
            }
            pool_->parallel_steal(2 * SI, 32, [&](int r0, int r1) {
                if (r0 < SI) {
                    const int re = std::min(r1, SI);
                    if (psg) matvec_packed_q4_0_pre(*psg, r0, re, x_pre32_.data(), sh_gate_.data());
                    else matvec_rows(ffn_gate_shexp_->type, ffn_gate_shexp_->data, ffn_gate_shexp_->row_bytes(), H, r0, re, x, x_q8_.data(), x_q8k_.data(), sh_gate_.data());
                }
                if (r1 > SI) {
                    const int rs = std::max(0, r0 - SI), re = r1 - SI;
                    if (psu) matvec_packed_q4_0_pre(*psu, rs, re, x_pre32_.data(), sh_up_.data());
                    else matvec_rows(ffn_up_shexp_->type, ffn_up_shexp_->data, ffn_up_shexp_->row_bytes(), H, rs, re, x, x_q8_.data(), x_q8k_.data(), sh_up_.data());
                }
            });
            for (int i = 0; i < SI; ++i) sh_gate_[i] = silu_f(sh_gate_[i]) * sh_up_[i];
            matvec_parallel(*ffn_down_shexp_, sh_gate_.data(), sh_out_.data());
            for (int i = 0; i < H; ++i) out[i] += sh_out_[i] * sh_g;
        }
    }

    void matvec_batch_parallel(const TensorInfo & w, int C, const float * x_b, int x_stride,
                               float * y_b, int y_stride) {
        const int k = static_cast<int>(w.ne[0]), m = static_cast<int>(w.ne[1]);
        const size_t rs = w.row_bytes();
        const PackedQ4_0 * pq = (w.type == TensorType::Q4_0) ? find_packed(&w) : nullptr;
        const bool is_q8k = needs_q8k(w.type);
        const bool is_f32 = (w.type == TensorType::F32);
        const int nb32 = k / 32;
        const int nbk  = k / 256;
        std::vector<BlockQ8_0> q8_buf;
        std::vector<BlockQ8_K> q8k_buf;
        std::vector<PreQ8_0_32> pre_buf;
        const float * xf[64];
        const BlockQ8_0 * q8p[64];
        const BlockQ8_K * q8kp[64];
        const PreQ8_0_32 * prep[64];
        float * dstp[64];
        if (!is_f32) {
            if (is_q8k) q8k_buf.resize(static_cast<size_t>(C) * nbk);
            else        q8_buf.resize(static_cast<size_t>(C) * nb32);
            if (pq)     pre_buf.resize(static_cast<size_t>(C) * nb32);
        }
        for (int t = 0; t < C; ++t) {
            xf[t] = x_b + static_cast<size_t>(t) * x_stride;
            dstp[t] = y_b + static_cast<size_t>(t) * y_stride;
            if (is_f32) {
                q8p[t] = nullptr; q8kp[t] = nullptr; prep[t] = nullptr;
            } else if (is_q8k) {
                quantize_q8_K(xf[t], q8k_buf.data() + static_cast<size_t>(t) * nbk, k);
                q8kp[t] = q8k_buf.data() + static_cast<size_t>(t) * nbk;
                q8p[t] = nullptr; prep[t] = nullptr;
            } else {
                quantize_q8_0(xf[t], q8_buf.data() + static_cast<size_t>(t) * nb32, k);
                q8p[t] = q8_buf.data() + static_cast<size_t>(t) * nb32;
                q8kp[t] = nullptr;
                if (pq) {
                    prepare_q8_0_32(q8p[t], pre_buf.data() + static_cast<size_t>(t) * nb32, k);
                    prep[t] = pre_buf.data() + static_cast<size_t>(t) * nb32;
                } else {
                    prep[t] = nullptr;
                }
            }
        }
        const int grain = (m >= 1024) ? 64 : 16;
        pool_->parallel_steal(m, grain, [&](int r0, int r1) {
            if (pq) {
                matvec_packed_q4_0_pre_batch(*pq, r0, r1, prep, C, dstp);
            } else {
                matvec_rows_batch(w.type, w.data, rs, k, r0, r1, xf, q8p, q8kp, C, dstp);
            }
        });
    }

    void run_hc_mix_batch(int C, const float * res_hc_b, const TensorInfo * w_norm,
                          const TensorInfo * w_down_inj, const TensorInfo * w_down,
                          const TensorInfo * w_inj, const TensorInfo * w_up,
                          float * out_mixed_b, float * out_inj_b) {
        const int H = n_embd_, HC = hc_count_, HC_DIM = HC * H;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);
        std::vector<float> xn_b(static_cast<size_t>(C) * HC_DIM);
        for (int t = 0; t < C; ++t) {
            for (int c = 0; c < HC; ++c) {
                rmsnorm_1d(res_hc_b + static_cast<size_t>(t) * HC_DIM + c * H,
                           wn + c * H,
                           xn_b.data() + static_cast<size_t>(t) * HC_DIM + c * H,
                           H, rms_eps_);
            }
        }
        const int lo_stride = hc_lr_ + HC;
        std::vector<float> lo_b(static_cast<size_t>(C) * lo_stride);
        if (w_down_inj) {
            matvec_batch_parallel(*w_down_inj, C, xn_b.data(), HC_DIM, lo_b.data(), lo_stride);
            for (int t = 0; t < C; ++t) {
                float * lt = lo_b.data() + static_cast<size_t>(t) * lo_stride;
                for (int i = 0; i < hc_lr_; ++i) lt[i] = silu_f(lt[i] * inv_hc);
                if (out_inj_b) {
                    for (int c = 0; c < HC; ++c) out_inj_b[t * HC + c] = lt[hc_lr_ + c] * inv_hc;
                }
            }
        } else {
            matvec_batch_parallel(*w_down, C, xn_b.data(), HC_DIM, lo_b.data(), lo_stride);
            for (int t = 0; t < C; ++t) {
                float * lt = lo_b.data() + static_cast<size_t>(t) * lo_stride;
                for (int i = 0; i < hc_lr_; ++i) lt[i] = silu_f(lt[i] * inv_hc);
            }
            if (out_inj_b && w_inj) {
                matvec_batch_parallel(*w_inj, C, xn_b.data(), HC_DIM, out_inj_b, HC);
                for (int i = 0; i < C * HC; ++i) out_inj_b[i] *= inv_hc;
            }
        }
        std::vector<float> gate_b(static_cast<size_t>(C) * HC_DIM);
        matvec_batch_parallel(*w_up, C, lo_b.data(), lo_stride, gate_b.data(), HC_DIM);
        for (int t = 0; t < C; ++t) {
            const float * xt = xn_b.data() + static_cast<size_t>(t) * HC_DIM;
            const float * gt = gate_b.data() + static_cast<size_t>(t) * HC_DIM;
            float * om = out_mixed_b + static_cast<size_t>(t) * H;
            for (int i = 0; i < H; ++i) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += xt[c * H + i] * sigmoid_f(gt[c * H + i]);
                om[i] = s * inv_hc;
            }
        }
    }

    void step_batch_sync_chunk(const int32_t * tokens, const float * const * hs, int C, int p0) {
        const int H = n_embd_, HC = hc_count_, HC_DIM = HC * H;
        const int nh = n_head_, nkv = n_head_kv_, dh = n_head_dim_, half = n_rot_ / 2;
        const int q_dim = nh * dh * 2, kv_dim = nkv * dh, o_dim = nh * dh;
        pool_->begin_active();

        // 1. Batched e_norm + h_norm + eh_proj across ALL C*HC streams in ONE pass!
        const float * wen = reinterpret_cast<const float *>(enorm_->data);
        const float * whn = reinterpret_cast<const float *>(hnorm_->data);
        std::vector<float> b_eh_cat(static_cast<size_t>(C) * HC * (2 * H));
        std::vector<float> b_res_hc(static_cast<size_t>(C) * HC_DIM);
        for (int t = 0; t < C; ++t) {
            dequant_row(*tok_embd_, tokens[t], e_buf_.data());
            rmsnorm_1d(e_buf_.data(), wen, e_buf_.data(), H, rms_eps_);
            for (int c = 0; c < HC; ++c) {
                float * dst_cat = b_eh_cat.data() + static_cast<size_t>(t * HC + c) * (2 * H);
                std::memcpy(dst_cat, e_buf_.data(), static_cast<size_t>(H) * sizeof(float));
                rmsnorm_1d(hs[t] + c * H, whn + c * H, dst_cat + H, H, rms_eps_);
            }
        }
        matvec_batch_parallel(*eh_proj_, C * HC, b_eh_cat.data(), 2 * H, b_res_hc.data(), H);

        // 2. Batched Attention HC mix + QKV + Causal GQA-4x + Wo + HC combine
        std::vector<float> b_cur(static_cast<size_t>(C) * H);
        std::vector<float> b_inj(static_cast<size_t>(C) * HC);
        std::vector<float> b_blk(static_cast<size_t>(C) * H);
        run_hc_mix_batch(C, b_res_hc.data(), hc_attn_norm_, hc_attn_down_inject_,
                         hc_attn_down_, hc_attn_inject_, hc_attn_up_, b_cur.data(), b_inj.data());

        std::vector<float> b_q(static_cast<size_t>(C) * q_dim);
        std::vector<float> b_k(static_cast<size_t>(C) * kv_dim);
        std::vector<float> b_v(static_cast<size_t>(C) * kv_dim);
        matvec_batch_parallel(*wq_, C, b_cur.data(), H, b_q.data(), q_dim);
        matvec_batch_parallel(*wk_, C, b_cur.data(), H, b_k.data(), kv_dim);
        matvec_batch_parallel(*wv_, C, b_cur.data(), H, b_v.data(), kv_dim);

        const float * qnw = reinterpret_cast<const float *>(q_norm_->data);
        const float * knw = reinterpret_cast<const float *>(k_norm_->data);
        std::vector<float> c_all(static_cast<size_t>(C) * half);
        std::vector<float> s_all(static_cast<size_t>(C) * half);
        for (int t = 0; t < C; ++t) {
            const int pos = p0 + t;
            float * ct = c_all.data() + static_cast<size_t>(t) * half;
            float * st = s_all.data() + static_cast<size_t>(t) * half;
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(pos) * rope_inv_freq_[i];
                ct[i] = std::cos(ang); st[i] = std::sin(ang);
            }
            for (int hk = 0; hk < nkv; ++hk) {
                float * kh = b_k.data() + static_cast<size_t>(t) * kv_dim + hk * dh;
                rmsnorm_1d(kh, knw, kh, dh, rms_eps_);
                for (int i = 0; i < half; ++i) {
                    const float x0 = kh[i], x1 = kh[i + half];
                    kh[i] = x0 * ct[i] - x1 * st[i]; kh[i + half] = x0 * st[i] + x1 * ct[i];
                }
                quantize_q8_0(kh, kv_k_ptr(pos, hk), dh);
                quantize_q8_0(b_v.data() + static_cast<size_t>(t) * kv_dim + hk * dh, kv_v_ptr(pos, hk), dh);
            }
        }

        std::vector<float> b_aout(static_cast<size_t>(C) * o_dim);
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;
        if ((gqa & 3) == 0 && dh <= 256) {
            const int n_groups = nh / 4;
            pool_->parallel_steal(C * n_groups, 1, [&](int idx0, int idx1) {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                alignas(64) float acc[4][256];
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t = idx / n_groups;
                    const int gr = idx % n_groups;
                    const int hbase = gr * 4;
                    const int hk = hbase / gqa;
                    const int seq_len = p0 + t + 1;
                    const float * ct = c_all.data() + static_cast<size_t>(t) * half;
                    const float * st = s_all.data() + static_cast<size_t>(t) * half;
                    const float * gh[4];
                    for (int q = 0; q < 4; ++q) {
                        float * qh = b_q.data() + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                        gh[q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, rms_eps_);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i] = x0 * ct[i] - x1 * st[i]; qh[i + half] = x0 * st[i] + x1 * ct[i];
                        }
                        quantize_q8_0(qh, qq[q], dh);
                        for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                        std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                    }
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const int sinks = std::min(kMtpKvSinks, kv_win_ / 2);
                    const int win_start = (seq_len > kv_win_) ? (seq_len - (kv_win_ - sinks)) : 0;
                    auto attend_pos = [&](int s) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d, kv_k_ptr(s, hk), qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                m[q] = sc[q]; w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]); se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_v_ptr(s, hk), w[0], w[1], w[2], w[3]);
                    };
                    if (seq_len <= kv_win_) {
                        for (int s = 0; s < seq_len; ++s) attend_pos(s);
                    } else {
                        for (int s = 0; s < sinks; ++s) attend_pos(s);
                        for (int s = win_start; s < seq_len; ++s) attend_pos(s);
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        float * oh = b_aout.data() + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
                        for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
                    }
                }
            });
        } else {
            pool_->parallel_steal(C * nh, 2, [&](int idx0, int idx1) {
                std::vector<float> scores;
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t = idx / nh, h = idx % nh;
                    const int seq_len = p0 + t + 1;
                    const int sinks = std::min(kMtpKvSinks, kv_win_ / 2);
                    const int win_start = (seq_len > kv_win_) ? (seq_len - (kv_win_ - sinks)) : 0;
                    const int active_len = (seq_len > kv_win_) ? kv_win_ : seq_len;
                    scores.resize(static_cast<size_t>(active_len));
                    const float * ct = c_all.data() + static_cast<size_t>(t) * half;
                    const float * st = s_all.data() + static_cast<size_t>(t) * half;
                    float * qh = b_q.data() + static_cast<size_t>(t) * q_dim + h * (2 * dh);
                    const float * gh = qh + dh;
                    rmsnorm_1d(qh, qnw, qh, dh, rms_eps_);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i] = x0 * ct[i] - x1 * st[i]; qh[i + half] = x0 * st[i] + x1 * ct[i];
                    }
                    const int hk = h / gqa;
                    float ms = -1e30f;
                    int idx_s = 0;
                    if (seq_len <= kv_win_) {
                        for (int s = 0; s < seq_len; ++s) {
                            const float sc = dot_q8_0_f32_1r(dh, kv_k_ptr(s, hk), qh) * scale;
                            scores[idx_s++] = sc; if (sc > ms) ms = sc;
                        }
                    } else {
                        for (int s = 0; s < sinks; ++s) {
                            const float sc = dot_q8_0_f32_1r(dh, kv_k_ptr(s, hk), qh) * scale;
                            scores[idx_s++] = sc; if (sc > ms) ms = sc;
                        }
                        for (int s = win_start; s < seq_len; ++s) {
                            const float sc = dot_q8_0_f32_1r(dh, kv_k_ptr(s, hk), qh) * scale;
                            scores[idx_s++] = sc; if (sc > ms) ms = sc;
                        }
                    }
                    float se = 0.0f;
                    for (int s = 0; s < active_len; ++s) { scores[s] = fast_exp_neg(scores[s] - ms); se += scores[s]; }
                    const float inv_e = 1.0f / se;
                    float * oh = b_aout.data() + static_cast<size_t>(t) * o_dim + h * dh;
                    std::memset(oh, 0, static_cast<size_t>(dh) * sizeof(float));
                    idx_s = 0;
                    if (seq_len <= kv_win_) {
                        for (int s = 0; s < seq_len; ++s) accum_q8_0_v(oh, kv_v_ptr(s, hk), dh, scores[idx_s++] * inv_e);
                    } else {
                        for (int s = 0; s < sinks; ++s) accum_q8_0_v(oh, kv_v_ptr(s, hk), dh, scores[idx_s++] * inv_e);
                        for (int s = win_start; s < seq_len; ++s) accum_q8_0_v(oh, kv_v_ptr(s, hk), dh, scores[idx_s++] * inv_e);
                    }
                    for (int i = 0; i < dh; ++i) oh[i] *= sigmoid_f(gh[i]);
                }
            });
        }
        matvec_batch_parallel(*wo_, C, b_aout.data(), o_dim, b_blk.data(), H);
        for (int t = 0; t < C; ++t) {
            hc_combine_inplace(b_res_hc.data() + static_cast<size_t>(t) * HC_DIM,
                               b_blk.data() + static_cast<size_t>(t) * H,
                               b_inj.data() + static_cast<size_t>(t) * HC);
        }

        // 3. Batched FFN HC mix + Grouped Deduplicated MoE + Batched Shared Expert + HC combine
        run_hc_mix_batch(C, b_res_hc.data(), hc_ffn_norm_, hc_ffn_down_inject_,
                         hc_ffn_down_, hc_ffn_inject_, hc_ffn_up_, b_cur.data(), b_inj.data());

        const int MI = n_ff_exp_, E = n_expert_, K = n_expert_used_;
        std::vector<float> b_rlog(static_cast<size_t>(C) * E);
        matvec_batch_parallel(*ffn_gate_inp_, C, b_cur.data(), H, b_rlog.data(), E);
        int top_e[16 * 16];
        float top_w[16 * 16];
        std::vector<int> exp_cnt(static_cast<size_t>(E), 0);
        for (int t = 0; t < C; ++t) {
            float * rl = b_rlog.data() + static_cast<size_t>(t) * E;
            float ml = *std::max_element(rl, rl + E);
            float se = 0.0f;
            for (int e = 0; e < E; ++e) { rl[e] = fast_exp_neg(rl[e] - ml); se += rl[e]; }
            for (int e = 0; e < E; ++e) rl[e] /= se;
            float ws = 0.0f;
            for (int k = 0; k < K; ++k) {
                int best = 0; float bv = -1.0f;
                for (int e = 0; e < E; ++e) if (rl[e] > bv) { bv = rl[e]; best = e; }
                top_e[t * K + k] = best; top_w[t * K + k] = bv; ws += bv; rl[best] = -2.0f;
                exp_cnt[best] += 1;
            }
            const float inv_ws = 1.0f / std::max(ws, 1e-12f);
            for (int k = 0; k < K; ++k) top_w[t * K + k] *= inv_ws;
        }
        std::vector<int> active_exps;
        std::vector<int> exp_off(static_cast<size_t>(E + 1), 0);
        int running = 0;
        for (int e = 0; e < E; ++e) {
            exp_off[e] = running;
            if (exp_cnt[e] > 0) active_exps.push_back(e);
            running += exp_cnt[e];
            exp_cnt[e] = exp_off[e];
        }
        exp_off[E] = running;
        std::vector<int> bkt_tok(static_cast<size_t>(running));
        std::vector<float> bkt_w(static_cast<size_t>(running));
        for (int t = 0; t < C; ++t) {
            for (int k = 0; k < K; ++k) {
                const int p = exp_cnt[top_e[t * K + k]]++;
                bkt_tok[p] = t; bkt_w[p] = top_w[t * K + k];
            }
        }

        const bool gu_q2 = (ffn_gate_exps_->type == TensorType::Q2_0);
        const bool dn_q2 = (ffn_down_exps_->type == TensorType::Q2_0);
        const bool has_had_in = !had_signs_in_.empty();
        const bool has_had_dn = !had_signs_dn_.empty();
        const bool gu_q8k = needs_q8k(ffn_gate_exps_->type) || needs_q8k(ffn_up_exps_->type);
        const bool dn_q8k = needs_q8k(ffn_down_exps_->type);
        const int nb32_h = H / 32, nb64_h = H / 64, nbk_h = H / 256;
        std::vector<float> b_cur_rot(has_had_in ? static_cast<size_t>(C) * H : 0);
        std::vector<BlockQ8_0> b_xq8(static_cast<size_t>(C) * nb32_h);
        std::vector<BlockQ8_K> b_xq8k(gu_q8k ? static_cast<size_t>(C) * nbk_h : 0);
        std::vector<PreQ8_0_64> b_xpre64(gu_q2 ? static_cast<size_t>(C) * nb64_h : 0);
        for (int t = 0; t < C; ++t) {
            const float * xt = b_cur.data() + static_cast<size_t>(t) * H;
            if (has_had_in) {
                float * xr = b_cur_rot.data() + static_cast<size_t>(t) * H;
                hadamard_rotate_128(xt, had_signs_in_.data(), xr, H);
                xt = xr;
            }
            quantize_q8_0(xt, b_xq8.data() + static_cast<size_t>(t) * nb32_h, H);
            if (gu_q8k) quantize_q8_K(xt, b_xq8k.data() + static_cast<size_t>(t) * nbk_h, H);
            if (gu_q2)  prepare_q8_0_64(b_xq8.data() + static_cast<size_t>(t) * nb32_h,
                                        b_xpre64.data() + static_cast<size_t>(t) * nb64_h, H);
        }

        std::vector<float> bkt_out(static_cast<size_t>(running) * H);
        const size_t g_sl = ffn_gate_exps_->slice_bytes(), u_sl = ffn_up_exps_->slice_bytes(), d_sl = ffn_down_exps_->slice_bytes();
        const size_t g_rs = ffn_gate_exps_->row_bytes(),   u_rs = ffn_up_exps_->row_bytes(),   d_rs = ffn_down_exps_->row_bytes();
        const int n_act = static_cast<int>(active_exps.size());
        pool_->parallel_steal(n_act, 1, [&](int a0, int a1) {
            std::vector<float> tg(static_cast<size_t>(C) * MI);
            std::vector<float> tu(static_cast<size_t>(C) * MI);
            std::vector<BlockQ8_0> mq8(static_cast<size_t>(C) * (MI / 32 + 2));
            std::vector<BlockQ8_K> mq8k(dn_q8k ? static_cast<size_t>(C) * (MI / 256 + 2) : 0);
            std::vector<PreQ8_0_64> mpre64(dn_q2 ? static_cast<size_t>(C) * (MI / 64 + 2) : 0);
            for (int a = a0; a < a1; ++a) {
                const int eid = active_exps[a];
                const int off = exp_off[eid];
                const int nb = exp_off[eid + 1] - off;
                const uint8_t * gp = ffn_gate_exps_->data + static_cast<size_t>(eid) * g_sl;
                const uint8_t * up = ffn_up_exps_->data   + static_cast<size_t>(eid) * u_sl;
                const uint8_t * dp = ffn_down_exps_->data + static_cast<size_t>(eid) * d_sl;
                const float * xfp[16];
                const BlockQ8_0 * q8p[16];
                const BlockQ8_K * q8kp[16];
                const PreQ8_0_64 * pre64p[16];
                float * tgp[16]; float * tup[16]; float * dop[16];
                for (int j = 0; j < nb; ++j) {
                    const int t = bkt_tok[off + j];
                    xfp[j] = (has_had_in ? b_cur_rot.data() : b_cur.data()) + static_cast<size_t>(t) * H;
                    q8p[j] = b_xq8.data() + static_cast<size_t>(t) * nb32_h;
                    q8kp[j] = gu_q8k ? (b_xq8k.data() + static_cast<size_t>(t) * nbk_h) : nullptr;
                    pre64p[j] = gu_q2 ? (b_xpre64.data() + static_cast<size_t>(t) * nb64_h) : nullptr;
                    tgp[j] = tg.data() + static_cast<size_t>(j) * MI;
                    tup[j] = tu.data() + static_cast<size_t>(j) * MI;
                    dop[j] = bkt_out.data() + static_cast<size_t>(off + j) * H;
                }
                if (gu_q2 && q2_vq16_) {
                    matvec_q2_0_vq16_pre_batch(gp, g_rs, H, 0, MI, pre64p, nb, tgp);
                    matvec_q2_0_vq16_pre_batch(up, u_rs, H, 0, MI, pre64p, nb, tup);
                } else if (gu_q2) {
                    matvec_q2_0_pre_batch(gp, g_rs, H, 0, MI, pre64p, nb, tgp, q2_sym_);
                    matvec_q2_0_pre_batch(up, u_rs, H, 0, MI, pre64p, nb, tup, q2_sym_);
                } else {
                    matvec_rows_batch(ffn_gate_exps_->type, gp, g_rs, H, 0, MI, xfp, q8p, q8kp, nb, tgp);
                    matvec_rows_batch(ffn_up_exps_->type,   up, u_rs, H, 0, MI, xfp, q8p, q8kp, nb, tup);
                }
                const float * mfp[16];
                const BlockQ8_0 * mq8p[16];
                const BlockQ8_K * mq8kp[16];
                const PreQ8_0_64 * mpre64p[16];
                for (int j = 0; j < nb; ++j) {
                    float * mj = tgp[j];
                    const float * uj = tup[j];
                    for (int i = 0; i < MI; ++i) mj[i] = silu_f(mj[i]) * uj[i];
                    if (has_had_dn) {
                        hadamard_rotate_128(mj, had_signs_dn_.data(), mj, MI);
                    }
                    mfp[j] = mj;
                    if (dn_q2) {
                        BlockQ8_0 * qj = mq8.data() + static_cast<size_t>(j) * (MI / 32 + 2);
                        PreQ8_0_64 * pj = mpre64.data() + static_cast<size_t>(j) * (MI / 64 + 2);
                        quantize_q8_0(mj, qj, MI);
                        prepare_q8_0_64(qj, pj, MI);
                        mq8p[j] = qj; mq8kp[j] = nullptr; mpre64p[j] = pj;
                    } else if (dn_q8k) {
                        BlockQ8_K * qkj = mq8k.data() + static_cast<size_t>(j) * (MI / 256 + 2);
                        quantize_q8_K(mj, qkj, MI);
                        mq8p[j] = nullptr; mq8kp[j] = qkj; mpre64p[j] = nullptr;
                    } else {
                        BlockQ8_0 * qj = mq8.data() + static_cast<size_t>(j) * (MI / 32 + 2);
                        quantize_q8_0(mj, qj, MI);
                        mq8p[j] = qj; mq8kp[j] = nullptr; mpre64p[j] = nullptr;
                    }
                }
                if (dn_q2 && q2_vq16_) {
                    matvec_q2_0_vq16_pre_batch(dp, d_rs, MI, 0, H, mpre64p, nb, dop);
                } else if (dn_q2) {
                    matvec_q2_0_pre_batch(dp, d_rs, MI, 0, H, mpre64p, nb, dop, q2_sym_);
                } else {
                    matvec_rows_batch(ffn_down_exps_->type, dp, d_rs, MI, 0, H, mfp, mq8p, mq8kp, nb, dop);
                }
            }
        });
        std::memset(b_blk.data(), 0, static_cast<size_t>(C) * H * sizeof(float));
        for (int p = 0; p < running; ++p) {
            const int t = bkt_tok[p];
            const float w = bkt_w[p];
            const float * src = bkt_out.data() + static_cast<size_t>(p) * H;
            float * dst = b_blk.data() + static_cast<size_t>(t) * H;
            for (int i = 0; i < H; ++i) dst[i] += src[i] * w;
        }

        if (ffn_gate_shexp_ && ffn_up_shexp_ && ffn_down_shexp_) {
            const int SI = n_ff_shexp_;
            std::vector<float> b_sg(static_cast<size_t>(C) * SI);
            std::vector<float> b_su(static_cast<size_t>(C) * SI);
            std::vector<float> b_so(static_cast<size_t>(C) * H);
            matvec_batch_parallel(*ffn_gate_shexp_, C, b_cur.data(), H, b_sg.data(), SI);
            matvec_batch_parallel(*ffn_up_shexp_,   C, b_cur.data(), H, b_su.data(), SI);
            for (int i = 0; i < C * SI; ++i) b_sg[i] = silu_f(b_sg[i]) * b_su[i];
            matvec_batch_parallel(*ffn_down_shexp_, C, b_sg.data(), SI, b_so.data(), H);
            for (int t = 0; t < C; ++t) {
                float sh_g = 1.0f;
                if (ffn_gate_inp_shexp_) {
                    const float * wg = reinterpret_cast<const float *>(ffn_gate_inp_shexp_->data);
                    const float * xt = b_cur.data() + static_cast<size_t>(t) * H;
                    float d = 0.0f; for (int i = 0; i < H; ++i) d += wg[i] * xt[i];
                    sh_g = sigmoid_f(d);
                }
                const float * so = b_so.data() + static_cast<size_t>(t) * H;
                float * dst = b_blk.data() + static_cast<size_t>(t) * H;
                for (int i = 0; i < H; ++i) dst[i] += so[i] * sh_g;
            }
        }
        for (int t = 0; t < C; ++t) {
            hc_combine_inplace(b_res_hc.data() + static_cast<size_t>(t) * HC_DIM,
                               b_blk.data() + static_cast<size_t>(t) * H,
                               b_inj.data() + static_cast<size_t>(t) * HC);
        }

        kv_len_ = p0 + C;
        std::memcpy(res_hc_.data(), b_res_hc.data() + static_cast<size_t>(C - 1) * HC_DIM,
                    static_cast<size_t>(HC_DIM) * sizeof(float));
        pool_->end_active();
    }
};

} // namespace qc
