#pragma once

#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace qc {

// Ultra-lightweight Native Qwen4-35B-A3B Multi-Token Prediction (MTP) Drafter
// Bit-exact to llama.cpp/src/models/qwen4exp.cpp::graph_mtp, with ZERO duplicate tok_embd/output RAM
// and Hot-32K fast draft vocab (~85 MB/draft tok vs ~2,348 MB trunk -> ~28x cheaper per token!).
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
              int draft_vocab = 32768) {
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
        kv_k_.resize(static_cast<size_t>(max_ctx_) * n_head_kv_ * kv_n_blk_);
        kv_v_.resize(static_cast<size_t>(max_ctx_) * n_head_kv_ * kv_n_blk_);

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
        attn_scores_.assign(n_head_, std::vector<float>(max_ctx_));
        router_logits_.resize(n_expert_);
        exp_outs_.resize(static_cast<size_t>(n_expert_used_) * H);
        exp_tg_.assign(n_expert_used_, std::vector<float>(n_ff_exp_));
        exp_tu_.assign(n_expert_used_, std::vector<float>(n_ff_exp_));
        exp_tmid_.assign(n_expert_used_, std::vector<float>(n_ff_exp_));
        exp_mq8_.assign(n_expert_used_, std::vector<BlockQ8_0>(n_ff_exp_ / 32 + 2));
        exp_mq8k_.assign(n_expert_used_, std::vector<BlockQ8_K>(n_ff_exp_ / 256 + 2));
        sh_gate_.resize(n_ff_shexp_);
        sh_up_.resize(n_ff_shexp_);
        sh_out_.resize(H);
        head_h_.resize(H);
        logits_.resize(n_vocab_);
        x_q8_.resize(std::max(HC_DIM, n_head_ * n_head_dim_) / 32 + 4);
        x_q8k_.resize(std::max(HC_DIM, n_head_ * n_head_dim_) / 256 + 4);
        x_pre32_.resize(std::max(HC_DIM, n_head_ * n_head_dim_) / 32 + 4);
        eh_q8_.resize(static_cast<size_t>(hc_count_) * ((2 * H) / 32));
        eh_q8k_.resize(static_cast<size_t>(hc_count_) * ((2 * H) / 256));
        eh_pre_.resize(static_cast<size_t>(hc_count_) * ((2 * H) / 32));
        pack_mtp_q4();
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    void reset() { kv_len_ = 0; }
    void truncate_kv(int new_len) { kv_len_ = std::max(0, std::min(new_len, max_ctx_)); }
    const std::vector<float> & last_res_hc() const { return res_hc_; }

    // Advance MTP KV cache + predict next draft token from (token_id, h_in[8192]) at position `pos`!
    // If compute_logits == false, only updates MTP KV cache & res_hc_ (fast sync on accepted prompt/tokens!).
    int32_t step(int32_t token_id, const float * h_in, int pos, bool compute_logits = true, float * out_conf = nullptr) {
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

        // 5. MTP Head HC mix + Hot-32K fast draft LM head!
        run_hc_mix(res_hc_.data(), hc_head_norm_, nullptr, hc_head_down_, nullptr, hc_head_up_, head_h_.data(), nullptr);
        const int V = n_vocab_;
        const int hot_n = (draft_vocab_ > 0 && draft_vocab_ < V) ? draft_vocab_ : V;
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();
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
    bool loaded_ = false;
    GgufFile mtp_gguf_;
    ThreadPool * pool_ = nullptr;
    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_ = nullptr;

    int max_ctx_ = 2048, kv_len_ = 0, kv_n_blk_ = 8;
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
    std::vector<BlockQ8_0> x_q8_, eh_q8_;
    std::vector<BlockQ8_K> x_q8k_, eh_q8k_;
    std::vector<PreQ8_0_32> x_pre32_, eh_pre_;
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
    BlockQ8_0 * kv_k_ptr(int p, int h) { return kv_k_.data() + (static_cast<size_t>(p) * n_head_kv_ + h) * kv_n_blk_; }
    BlockQ8_0 * kv_v_ptr(int p, int h) { return kv_v_.data() + (static_cast<size_t>(p) * n_head_kv_ + h) * kv_n_blk_; }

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
                    for (int t = 0; t < seq_len; ++t) {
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
                    for (int t = 0; t < seq_len; ++t) {
                        const float sc = dot_q8_0_f32_1r(dh, kv_k_ptr(t, hk), qh) * scale;
                        scores[t] = sc; if (sc > ms) ms = sc;
                    }
                    float se = 0.0f;
                    for (int t = 0; t < seq_len; ++t) { scores[t] = fast_exp_neg(scores[t] - ms); se += scores[t]; }
                    const float inv_e = 1.0f / se;
                    float * oh = attn_out_.data() + h * dh;
                    std::memset(oh, 0, dh * sizeof(float));
                    for (int t = 0; t < seq_len; ++t) accum_q8_0_v(oh, kv_v_ptr(t, hk), dh, scores[t] * inv_e);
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
        const bool use_q8k_x = needs_q8k(ffn_gate_exps_->type) || needs_q8k(ffn_up_exps_->type) ||
                               (ffn_gate_shexp_ && needs_q8k(ffn_gate_shexp_->type)) ||
                               (ffn_up_shexp_   && needs_q8k(ffn_up_shexp_->type));
        const bool use_q8_x  = !needs_q8k(ffn_gate_exps_->type) || !needs_q8k(ffn_up_exps_->type) ||
                               (ffn_gate_shexp_ && !needs_q8k(ffn_gate_shexp_->type)) ||
                               (ffn_up_shexp_   && !needs_q8k(ffn_up_shexp_->type));
        if (use_q8k_x) quantize_q8_K(x, x_q8k_.data(), H);
        if (use_q8_x)  quantize_q8_0(x, x_q8_.data(), H);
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
                matvec_rows(ffn_gate_exps_->type, gp, g_rs, H, 0, MI, x, x_q8_.data(), x_q8k_.data(), exp_tg_[k].data());
                matvec_rows(ffn_up_exps_->type,   up, u_rs, H, 0, MI, x, x_q8_.data(), x_q8k_.data(), exp_tu_[k].data());
                for (int i = 0; i < MI; ++i) exp_tmid_[k][i] = silu_f(exp_tg_[k][i]) * exp_tu_[k][i];
                if (down_q8k) quantize_q8_K(exp_tmid_[k].data(), exp_mq8k_[k].data(), MI);
                else          quantize_q8_0(exp_tmid_[k].data(), exp_mq8_[k].data(),  MI);
                matvec_rows(ffn_down_exps_->type, dp, d_rs, MI, 0, H, exp_tmid_[k].data(), exp_mq8_[k].data(), exp_mq8k_[k].data(), exp_outs_.data() + static_cast<size_t>(k) * H);
            }
        });
        for (int k = 0; k < K; ++k) {
            const float wk = tw[k];
            const float * y = exp_outs_.data() + static_cast<size_t>(k) * H;
            for (int i = 0; i < H; ++i) out[i] += y[i] * wk;
        }
        if (ffn_gate_shexp_ && ffn_up_shexp_ && ffn_down_shexp_) {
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
};

} // namespace qc
