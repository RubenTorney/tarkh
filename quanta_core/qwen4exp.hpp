#pragma once

#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "inkling2.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace qc {

struct Qwen4ExpConfig {
    int n_layer = 40;
    int n_embd = 2048;
    int n_head = 16;
    int n_head_kv = 2;
    int n_head_dim = 256;
    int n_rot = 64;
    int n_ff_exp = 512;
    int n_ff_shexp = 512;
    int n_expert = 128;
    int n_expert_used = 8;
    int hc_count = 4;
    int hc_lr = 256;
    int ssm_d_state = 128;
    int ssm_n_group = 16;
    int ssm_dt_rank = 32;
    int ssm_conv_k = 4;
    int n_vocab = 248320;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;

    // PLE n-gram hash table (TENSOR_READ_LAZY via direct pread -> 0 MB RAM!)
    bool has_ple = false;
    int ple_layer = -1;
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_n_heads = 16;
    int ple_head_dim = 128;
    int ple_conv_k = 4;
    int32_t ple_eos_token_id = 248044;
    std::vector<uint64_t> ple_mults;
    std::vector<uint64_t> ple_offsets;
    std::vector<uint64_t> ple_vsizes;

    std::vector<bool> is_recr; // true = Gated DeltaNet linear attention, false = full attention
};

struct Qwen4Layer {
    bool is_recr = true;
    bool is_ple = false;

    // Hyper-connections (attn & ffn)
    const TensorInfo * hc_attn_norm = nullptr;
    const TensorInfo * hc_attn_up = nullptr;
    const TensorInfo * hc_attn_down_inject = nullptr;
    const TensorInfo * hc_attn_down = nullptr;
    const TensorInfo * hc_attn_inject = nullptr;

    const TensorInfo * hc_ffn_norm = nullptr;
    const TensorInfo * hc_ffn_up = nullptr;
    const TensorInfo * hc_ffn_down_inject = nullptr;
    const TensorInfo * hc_ffn_down = nullptr;
    const TensorInfo * hc_ffn_inject = nullptr;

    // Gated DeltaNet (linear attention)
    const TensorInfo * wqkv_z = nullptr;
    const TensorInfo * ssm_conv1d = nullptr;
    const TensorInfo * ssm_dt = nullptr;
    const TensorInfo * ssm_a = nullptr;
    const TensorInfo * ssm_beta_alpha = nullptr;
    const TensorInfo * ssm_norm = nullptr;
    const TensorInfo * ssm_out = nullptr;

    // Full Attention (QSA / GQA with interleaved Q+Gate)
    const TensorInfo * wq = nullptr;
    const TensorInfo * wk = nullptr;
    const TensorInfo * wv = nullptr;
    const TensorInfo * wo = nullptr;
    const TensorInfo * q_norm = nullptr;
    const TensorInfo * k_norm = nullptr;

    // PLE projections (layer 1 only)
    const TensorInfo * ple_key = nullptr;
    const TensorInfo * ple_value = nullptr;
    const TensorInfo * ple_norm_key = nullptr;
    const TensorInfo * ple_norm_query = nullptr;
    const TensorInfo * ple_norm_conv = nullptr;
    const TensorInfo * ple_conv1d = nullptr;

    // MoE + Shared Expert
    const TensorInfo * ffn_gate_inp = nullptr;
    const TensorInfo * ffn_gate_exps = nullptr;
    const TensorInfo * ffn_up_exps = nullptr;
    const TensorInfo * ffn_down_exps = nullptr;
    const TensorInfo * ffn_gate_inp_shexp = nullptr;
    const TensorInfo * ffn_gate_shexp = nullptr;
    const TensorInfo * ffn_up_shexp = nullptr;
    const TensorInfo * ffn_down_shexp = nullptr;
};

class Qwen4ExpEngine {
public:
    Qwen4ExpEngine(const GgufFile & gguf, ThreadPool & pool, const EngineOptions & opts)
        : gguf_(gguf), pool_(pool), opts_(opts) {
        load_config();
        load_tensors();
        init_buffers();
        if (opts_.pack_dense) pack_dense_q4_weights();
    }

    ~Qwen4ExpEngine() {
        for (auto & kv : packed_q4_) {
            if (kv.second.vk_uma.buf) vk_.free_uma(kv.second.vk_uma);
        }
    }

    bool adreno_active() const { return adreno_uma_count_ > 0; }
    int packed_q4_count() const { return static_cast<int>(packed_q4_.size()); }

    const Qwen4ExpConfig & config() const { return cfg_; }
    int pos() const { return pos_; }
    const TensorInfo * tok_embd_tensor() const { return tok_embd_; }
    const TensorInfo * output_tensor() const { return output_; }
    const std::vector<float> & logits() const { return logits_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<float> & last_res_hc() const { return res_hc_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<std::vector<float>> & batch_res_hc() const { return batch_res_hc_; }
    const std::vector<std::vector<float>> & chunk_hidden() const { return batch_hidden_; }
    const StepProfile & profile() const { return prof_; }
    void reset_profile() { prof_ = {}; }

    // 1-Snapshot Exact Rewind for Lossless Native MTP Speculative Verification (6-core parallel memcpy + 1-barrier replay!)
    void begin_spec_verify(int B) {
        spec_recording_ = true;
        spec_B_ = B;
        spec_pos_ = pos_;
        spec_tok_len_ = tok_history_.size();
        spec_ple_hist_pos_ = ple_hist_pos_;
        if (cfg_.has_ple) spec_ple_hist_ = ple_conv_hist_;
        if (spec_conv_state_.size() != static_cast<size_t>(cfg_.n_layer)) {
            spec_conv_state_.resize(cfg_.n_layer);
            spec_ssm_state_.resize(cfg_.n_layer);
            for (int l = 0; l < cfg_.n_layer; ++l) {
                if (cfg_.is_recr[l]) {
                    spec_conv_state_[l].resize(ssm_conv_state_[l].size());
                    spec_ssm_state_[l].resize(ssm_state_[l].size());
                }
            }
        }
        spec_rec_qkv_.resize(cfg_.n_layer);
        spec_rec_ba_.resize(cfg_.n_layer);
        pool_.begin_active();
        pool_.parallel_steal(cfg_.n_layer, 1, [&](int l0, int l1) {
            for (int l = l0; l < l1; ++l) {
                if (!cfg_.is_recr[l]) continue;
                std::memcpy(spec_conv_state_[l].data(), ssm_conv_state_[l].data(), ssm_conv_state_[l].size() * sizeof(float));
                std::memcpy(spec_ssm_state_[l].data(),  ssm_state_[l].data(),      ssm_state_[l].size() * sizeof(float));
            }
        });
        pool_.end_active();
    }

    void commit_spec_verify(int n_acc) {
        spec_recording_ = false;
        if (n_acc >= spec_B_) return; // All drafted tokens accepted -> ZERO rewind cost!
        pos_ = spec_pos_ + n_acc;
        tok_history_.resize(spec_tok_len_ + static_cast<size_t>(n_acc));
        if (cfg_.has_ple) {
            ple_conv_hist_ = spec_ple_hist_;
            ple_hist_pos_ = spec_ple_hist_pos_;
            const int HC_DIM = cfg_.hc_count * cfg_.n_embd;
            const int ring_len = (cfg_.ple_conv_k - 1) * cfg_.ple_ngram_size + 1;
            for (int t = 0; t < n_acc; ++t) {
                const int slot = ple_hist_pos_ % ring_len;
                std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(slot) * HC_DIM,
                            spec_rec_ple_.data() + static_cast<size_t>(t) * HC_DIM, HC_DIM * sizeof(float));
                ple_hist_pos_ += 1;
            }
        }
        // Replay ALL 30 DeltaNet layers in ONE SINGLE 6-core parallel_steal barrier (ZERO matmuls, ~2ms total!)
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int qkvz_dim = c_dim + v_dim;
        const int K = cfg_.ssm_conv_k;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));
        pool_.begin_active();
        pool_.parallel_steal(cfg_.n_layer, 1, [&](int l0, int l1) {
            float dummy_y[128];
            for (int l = l0; l < l1; ++l) {
                if (!cfg_.is_recr[l]) continue;
                std::memcpy(ssm_conv_state_[l].data(), spec_conv_state_[l].data(), ssm_conv_state_[l].size() * sizeof(float));
                std::memcpy(ssm_state_[l].data(),      spec_ssm_state_[l].data(),  ssm_state_[l].size() * sizeof(float));
                if (n_acc <= 0) continue;
                const auto & ly = layers_[l];
                float * cstate = ssm_conv_state_[l].data();
                const float * wconv = reinterpret_cast<const float *>(ly.ssm_conv1d->data);
                auto & qkvz_b = spec_rec_qkv_[l];
                const auto & ba_b = spec_rec_ba_[l];
                for (int t = 0; t < n_acc; ++t) {
                    float * qkv = qkvz_b.data() + static_cast<size_t>(t) * qkvz_dim;
                    for (int ch = 0; ch < c_dim; ++ch) {
                        const float cur_v = qkv[ch];
                        float * h = cstate + ch * (K - 1);
                        float acc = wconv[ch * K + (K - 1)] * cur_v;
                        for (int k = 0; k < K - 1; ++k) acc += wconv[ch * K + k] * h[k];
                        for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
                        h[K - 2] = cur_v;
                        qkv[ch] = silu_f(acc);
                    }
                    for (int h = 0; h < nk; ++h) {
                        float * qh = qkv + h * dk;
                        float * kh = qkv + k_dim + h * dk;
                        float sq = 0.0f, sk = 0.0f;
                        for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                        const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
                        const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
                        for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
                    }
                }
                const float * ssm_a  = reinterpret_cast<const float *>(ly.ssm_a->data);
                const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
                const float * ssm_nw = reinterpret_cast<const float *>(ly.ssm_norm->data);
                for (int hv = 0; hv < nv; ++hv) {
                    const int hk = hv % nk;
                    float * S = ssm_state_[l].data() + static_cast<size_t>(hv) * dk * dk;
                    for (int t = 0; t < n_acc; ++t) {
                        const float * qkv = qkvz_b.data() + static_cast<size_t>(t) * qkvz_dim;
                        const float * ba  = ba_b.data()   + static_cast<size_t>(t) * 2 * nv;
                        deltanet_head_fused(
                            dk, S,
                            qkv + hk * dk, qkv + k_dim + hk * dk, qkv + 2 * k_dim + hv * dk, qkv + c_dim + hv * dk,
                            ssm_nw, sigmoid_f(ba[hv]),
                            std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])),
                            scale, cfg_.rms_eps, dummy_y);
                    }
                }
            }
        });
        pool_.end_active();
    }

    void reset_state() {
        pos_ = 0;
        tok_history_.clear();
        for (auto & s : ssm_conv_state_) std::fill(s.begin(), s.end(), 0.0f);
        for (auto & s : ssm_state_) std::fill(s.begin(), s.end(), 0.0f);
        std::fill(ple_conv_hist_.begin(), ple_conv_hist_.end(), 0.0f);
        ple_hist_pos_ = 0;
    }

    void restore_batch_step(int /*step_idx*/) {}
    bool save_slot(const std::string & /*path*/, const std::vector<int32_t> & /*tokens*/) const { return false; }
    bool restore_slot(const std::string & /*path*/, std::vector<int32_t> & /*tokens*/) { return false; }

    int32_t argmax_vec(const std::vector<float> & v) const {
        return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
    }
    int32_t argmax_logit() const { return argmax_vec(logits_); }

    // Ultra-fast single-token decode step (Zero-LUT Q2_0/Q1_0 NEON + Fused Single-Pass DeltaNet + Zero-RAM pread PLE!)
    void step(int32_t token_id, bool compute_logits = true) {
        using Clock = std::chrono::steady_clock;
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        pool_.begin_active();

        // 1. Token embedding -> broadcast across HC streams
        dequant_row(*tok_embd_, token_id, buf_emb_.data());
        for (int c = 0; c < HC; ++c) {
            std::memcpy(res_hc_.data() + c * H, buf_emb_.data(), H * sizeof(float));
        }

        // Precompute PLE row indices & direct pread() from flash (0 MB RAM!)
        if (cfg_.has_ple) {
            read_ple_embedding_pread(token_id, ple_emb_.data());
        }
        tok_history_.push_back(token_id);

        // 2. 40 Layers (30 Gated DeltaNet + 10 Full GQA Attention)
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & ly = layers_[l];
            if (ly.is_ple && cfg_.has_ple) {
                run_ple_block(ly, ple_emb_.data(), res_hc_.data());
            }

            // Attention Hyper-Connection pre-mix
            auto t0 = Clock::now();
            float attn_inj[8];
            run_hc_mix(res_hc_.data(), ly.hc_attn_norm, ly.hc_attn_down_inject, ly.hc_attn_down,
                       ly.hc_attn_inject, ly.hc_attn_up, cur_.data(), attn_inj);
            prof_.ctrl_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

            // Token Mixer
            auto t1 = Clock::now();
            if (ly.is_recr) {
                run_deltanet_step(l, ly, cur_.data(), block_out_.data());
            } else {
                run_full_attn_step(l, ly, cur_.data(), block_out_.data());
            }
            prof_.attn_core_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();

            // Attention Hyper-Connection combine
            hc_combine_inplace(res_hc_.data(), block_out_.data(), attn_inj);

            // MoE Hyper-Connection pre-mix
            auto t2 = Clock::now();
            float ffn_inj[8];
            run_hc_mix(res_hc_.data(), ly.hc_ffn_norm, ly.hc_ffn_down_inject, ly.hc_ffn_down,
                       ly.hc_ffn_inject, ly.hc_ffn_up, cur_.data(), ffn_inj);
            prof_.ctrl_ms += std::chrono::duration<double, std::milli>(Clock::now() - t2).count();

            // MoE + Shared Expert
            run_moe_step(ly, cur_.data(), block_out_.data());

            // MoE Hyper-Connection combine
            hc_combine_inplace(res_hc_.data(), block_out_.data(), ffn_inj);
        }

        // 3. Final HC Head + LM Head (supports optional Two-Stage Hot-32K fast path via --hot-head-tau!)
        auto t_h = Clock::now();
        run_hc_mix(res_hc_.data(), hc_head_norm_, nullptr, hc_head_down_, nullptr, hc_head_up_, last_hidden_.data(), nullptr);
        if (compute_logits) {
            compute_lm_head(last_hidden_.data(), logits_.data());
        }
        prof_.lm_head_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_h).count();
        prof_.tokens += 1;
        pos_ += 1;
        pool_.end_active();
    }

    // Ultra-Fast Batched Prefill (Token-Sorted Grouped MoE GEMM using ARMv8.6 i8mm SMMLA!)
    void step_batch(const int32_t * tokens, int n_tokens, int logits_from = -1) {
        if (n_tokens <= 0) return;
        if (logits_from < 0) logits_from = n_tokens - 1;
        if (n_tokens == 1) {
            step(tokens[0], logits_from == 0);
            batch_logits_.resize(1);
            batch_hidden_.resize(1);
            batch_res_hc_.resize(1);
            if (logits_from == 0) batch_logits_[0] = logits_;
            batch_hidden_[0] = last_hidden_;
            batch_res_hc_[0] = res_hc_;
            return;
        }

        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        const int CHUNK = (adreno_uma_count_ > 0) ? 64 : 32; // 64 for Adreno 750 Vulkan (531 GF/s), 32 for CPU L2!
        pool_.begin_active();

        batch_logits_.assign(static_cast<size_t>(n_tokens), {});
        batch_hidden_.assign(static_cast<size_t>(n_tokens), {});
        batch_res_hc_.assign(static_cast<size_t>(n_tokens), {});

        for (int b0 = 0; b0 < n_tokens; b0 += CHUNK) {
            const int B = std::min(CHUNK, n_tokens - b0);
            std::vector<float> res_b(static_cast<size_t>(B) * HC_DIM);
            std::vector<float> cur_b(static_cast<size_t>(B) * H);
            std::vector<float> out_b(static_cast<size_t>(B) * H);
            std::vector<float> ple_b(cfg_.has_ple ? static_cast<size_t>(B) * H : 0);

            // 1. Embeddings + Zero-RAM pread PLE for all B tokens
            for (int t = 0; t < B; ++t) {
                int32_t tid = tokens[b0 + t];
                dequant_row(*tok_embd_, tid, buf_emb_.data());
                for (int c = 0; c < HC; ++c) {
                    std::memcpy(res_b.data() + t * HC_DIM + c * H, buf_emb_.data(), H * sizeof(float));
                }
                if (cfg_.has_ple) {
                    read_ple_embedding_pread(tid, ple_b.data() + t * H);
                }
                tok_history_.push_back(tid);
            }

            // 2. Layers 0..39
            std::vector<float> inj_b(static_cast<size_t>(B) * HC);
            for (int l = 0; l < cfg_.n_layer; ++l) {
                const auto & ly = layers_[l];
                if (ly.is_ple && cfg_.has_ple) {
                    run_ple_batch(ly, B, ple_b.data(), res_b.data());
                }

                // Attn HC pre-mix (Batched Q8_0 i8mm SMMLA!)
                run_hc_mix_batch(B, res_b.data(), ly.hc_attn_norm, ly.hc_attn_down_inject,
                                 ly.hc_attn_down, ly.hc_attn_inject, ly.hc_attn_up,
                                 cur_b.data(), inj_b.data());

                // Token mixer (Batched Q8_0 i8mm DeltaNet & Batched Q4_K Full GQA!)
                if (ly.is_recr) {
                    run_deltanet_batch(l, ly, B, cur_b.data(), out_b.data());
                } else {
                    run_full_attn_batch(l, ly, B, cur_b.data(), out_b.data());
                }

                for (int t = 0; t < B; ++t) {
                    hc_combine_inplace(res_b.data() + t * HC_DIM, out_b.data() + t * H, inj_b.data() + t * HC);
                }

                // MoE HC pre-mix (Batched Q8_0 i8mm SMMLA!)
                run_hc_mix_batch(B, res_b.data(), ly.hc_ffn_norm, ly.hc_ffn_down_inject,
                                 ly.hc_ffn_down, ly.hc_ffn_inject, ly.hc_ffn_up,
                                 cur_b.data(), inj_b.data());

                // Token-Sorted Grouped MoE GEMM (i8mm SMMLA on Q2_0 -> 4x-8x less DRAM traffic!)
                run_moe_batch_grouped(ly, B, cur_b.data(), out_b.data());

                for (int t = 0; t < B; ++t) {
                    hc_combine_inplace(res_b.data() + t * HC_DIM, out_b.data() + t * H, inj_b.data() + t * HC);
                }
            }

            // 3. Final head for requested tokens (save res_hc_ for native MTP drafter + BATCHED lm_head -> reads output.weight ONCE!)
            std::vector<int> logit_gpos;
            std::vector<float> head_h_batch;
            for (int t = 0; t < B; ++t) {
                const int gpos = b0 + t;
                if (gpos >= logits_from || gpos == n_tokens - 1) {
                    batch_res_hc_[gpos].assign(res_b.data() + static_cast<size_t>(t) * HC_DIM,
                                               res_b.data() + static_cast<size_t>(t + 1) * HC_DIM);
                    if (gpos == n_tokens - 1) {
                        std::memcpy(res_hc_.data(), res_b.data() + static_cast<size_t>(t) * HC_DIM, HC_DIM * sizeof(float));
                    }
                    run_hc_mix(res_b.data() + t * HC_DIM, hc_head_norm_, nullptr, hc_head_down_,
                               nullptr, hc_head_up_, last_hidden_.data(), nullptr);
                    batch_hidden_[gpos] = last_hidden_;
                    if (gpos >= logits_from) {
                        logit_gpos.push_back(gpos);
                        head_h_batch.insert(head_h_batch.end(), last_hidden_.begin(), last_hidden_.end());
                    }
                }
            }
            if (!logit_gpos.empty()) {
                const int nb_l = static_cast<int>(logit_gpos.size());
                if (nb_l == 1) {
                    compute_lm_head(head_h_batch.data(), logits_.data());
                    batch_logits_[logit_gpos[0]] = logits_;
                } else {
                    for (int gpos : logit_gpos) batch_logits_[gpos].resize(cfg_.n_vocab);
                    std::vector<float *> y_ptrs(nb_l);
                    for (int i = 0; i < nb_l; ++i) y_ptrs[i] = batch_logits_[logit_gpos[i]].data();
                    compute_lm_head_batch(nb_l, head_h_batch.data(), y_ptrs.data());
                    logits_ = batch_logits_[logit_gpos.back()];
                }
            }
            pos_ += B;
        }
        pool_.end_active();
    }

private:
    const GgufFile & gguf_;
    ThreadPool & pool_;
    EngineOptions opts_;
    Qwen4ExpConfig cfg_;
    StepProfile prof_;
    int pos_ = 0;

    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_ = nullptr;
    const TensorInfo * hc_head_norm_ = nullptr;
    const TensorInfo * hc_head_down_ = nullptr;
    const TensorInfo * hc_head_up_ = nullptr;
    const TensorInfo * ple_table_ = nullptr;
    size_t ple_file_off_ = 0;
    size_t ple_row_bytes_ = 0;

    std::vector<Qwen4Layer> layers_;
    std::vector<int> full_attn_idx_; // maps layer l -> 0..9 full-attn KV slot

    // Recurrent states (30 linear layers)
    std::vector<std::vector<float>> ssm_conv_state_; // [30][conv_k-1, c_dim]
    std::vector<std::vector<float>> ssm_state_;      // [30][nv, dv, dv] transposed S[j][i]
    std::vector<float> ple_conv_hist_;               // [ple_hist, hc_dim] ring buffer
    int ple_hist_pos_ = 0;
    std::vector<int32_t> tok_history_;

    // Q8_0 KV Cache for the 10 full attention layers (only 10.9 KB/tok across ALL 10 layers!)
    struct KvCacheQ8 {
        int max_ctx = 0;
        int n_kv = 0;
        int d_head = 0;
        int n_blk = 0;
        std::vector<BlockQ8_0> k; // [max_ctx, n_kv, d_head/32]
        std::vector<BlockQ8_0> v;
        void init(int ctx, int nkv, int dh) {
            max_ctx = ctx; n_kv = nkv; d_head = dh; n_blk = dh / 32;
            k.resize(static_cast<size_t>(ctx) * nkv * n_blk);
            v.resize(static_cast<size_t>(ctx) * nkv * n_blk);
        }
        BlockQ8_0 * k_ptr(int pos, int h) { return k.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        BlockQ8_0 * v_ptr(int pos, int h) { return v.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
    };
    std::vector<KvCacheQ8> kv_caches_;

    // Pre-computed RoPE cos/sin table for n_rot/2 frequencies
    std::vector<float> rope_inv_freq_;

    // Scratch buffers (ZERO malloc/free during decode!)
    std::vector<float> buf_emb_, res_hc_, cur_, block_out_, last_hidden_, logits_, ple_emb_;
    std::vector<float> ple_key_buf_, ple_val_buf_, ple_qry_buf_, ple_gated_buf_, ple_normed_buf_;
    std::vector<float> hc_xn_, hc_lo_inj_, hc_gate_;
    std::vector<float> qkvz_buf_, ba_buf_, ssm_y_all_, attn_q_full_, attn_k_, attn_v_, attn_out_;
    std::vector<std::vector<float>> attn_scores_; // [nh][max_ctx]
    std::vector<float> router_logits_, exp_outs_;
    std::vector<std::vector<float>> exp_tg_, exp_tu_, exp_tmid_;
    std::vector<std::vector<BlockQ8_0>> exp_mq8_;
    std::vector<std::vector<BlockQ8_K>> exp_mq8k_;
    std::vector<std::vector<PreQ8_0_64>> exp_mpre_;
    std::vector<float> sh_gate_, sh_up_, sh_out_;
    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<PreQ8_0_32> x_pre32_;
    std::vector<PreQ8_0_64> x_pre64_;
    std::vector<std::vector<float>> batch_logits_, batch_hidden_, batch_res_hc_;

    // Speculative verification 1-snapshot + zero-matmul replay state
    bool spec_recording_ = false;
    int spec_B_ = 0, spec_pos_ = 0, spec_ple_hist_pos_ = 0;
    size_t spec_tok_len_ = 0;
    std::vector<float> spec_ple_hist_, spec_rec_ple_;
    std::vector<std::vector<float>> spec_conv_state_, spec_ssm_state_, spec_rec_qkv_, spec_rec_ba_;

    // Wave 7: Zero-Extra-RAM PackedQ4_0 (1-stream 65.5 GB/s CPU NEON) + Zero-Copy Adreno 750 Vulkan UMA (531 GF/s prefill!)
    struct PackedQ4Slot {
        PackedQ4_0 packed;
        AdrenoVk::Buf vk_uma;
    };
    AdrenoVk vk_;
    std::unordered_map<const TensorInfo *, PackedQ4Slot> packed_q4_;
    int adreno_uma_count_ = 0;

    inline const PackedQ4Slot * find_packed_q4(const TensorInfo * t) const {
        if (!t || packed_q4_.empty()) return nullptr;
        auto it = packed_q4_.find(t);
        return (it != packed_q4_.end()) ? &it->second : nullptr;
    }

    void pack_one_q4(const TensorInfo * src, bool allow_vk_uma) {
        if (!src || src->type != TensorType::Q4_0) return;
        const int rows = static_cast<int>(src->ne[1]);
        const int cols = static_cast<int>(src->ne[0]);
        if (rows < 4 || (cols & 31) != 0) return;
        auto & slot = packed_q4_[src];
        const size_t bytes = PackedQ4_0::required_bytes(rows, cols, 32);
        const bool try_vk = allow_vk_uma && opts_.use_adreno_prefill && vk_.unified_uma() &&
                            ((rows & 3) == 0) && (static_cast<size_t>(rows) * cols >= 2048u * 512u);
        if (try_vk && vk_.alloc_uma(bytes, slot.vk_uma, /*prefer_cached=*/true) && slot.vk_uma.mapped) {
            slot.packed.attach_external(slot.vk_uma.mapped, rows, cols, 32);
            ++adreno_uma_count_;
        } else {
            slot.packed.allocate(rows, cols, 32);
        }
        const int n_groups = (rows + 3) / 4;
        pool_.parallel_steal(n_groups, 16, [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g) slot.packed.pack_row_group(*src, g * 4);
        });
        if (slot.vk_uma.mapped) vk_.flush_uma(slot.vk_uma);
        gguf_.drop_tensor_page_cache(*src);
    }

    void pack_dense_q4_weights() {
        std::vector<std::pair<const TensorInfo *, bool>> list;
        auto add = [&](const TensorInfo * t, bool allow_vk) {
            if (t && t->type == TensorType::Q4_0) list.emplace_back(t, allow_vk);
        };
        for (const auto & ly : layers_) {
            add(ly.hc_attn_down_inject, true);
            add(ly.hc_attn_down,        false);
            add(ly.hc_attn_up,          true);
            add(ly.hc_ffn_down_inject,  true);
            add(ly.hc_ffn_down,         false);
            add(ly.hc_ffn_up,           true);
            if (ly.is_recr) {
                add(ly.wqkv_z,         true);
                add(ly.ssm_beta_alpha, false);
                add(ly.ssm_out,        true);
            } else {
                add(ly.wq, true);
                add(ly.wk, false);
                add(ly.wv, false);
                add(ly.wo, true);
            }
            if (ly.is_ple) {
                add(ly.ple_key,   false);
                add(ly.ple_value, false);
            }
            add(ly.ffn_gate_shexp, true);
            add(ly.ffn_up_shexp,   true);
            add(ly.ffn_down_shexp, true);
        }
        add(hc_head_down_, false);
        add(hc_head_up_,   false);
        if (opts_.pack_lm_head) add(output_, false); // CPU PackedQ4_0 (avoids huge 272 MiB single VkBuffer)
        if (list.empty()) return;

        if (opts_.use_adreno_prefill) vk_.init();
        packed_q4_.reserve(list.size() * 2);
        pool_.begin_active();
        for (const auto & item : list) pack_one_q4(item.first, item.second);
        pool_.end_active();
    }

    static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
    static inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    static inline float softplus_f(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

    void load_config() {
        const std::string p = "qwen4exp.";
        cfg_.n_layer        = static_cast<int>(gguf_.get_u32(p + "block_count", 40));
        cfg_.n_embd         = static_cast<int>(gguf_.get_u32(p + "embedding_length", 2048));
        cfg_.n_head         = static_cast<int>(gguf_.get_u32(p + "attention.head_count", 16));
        cfg_.n_head_kv      = static_cast<int>(gguf_.get_u32(p + "attention.head_count_kv", 2));
        cfg_.n_head_dim     = static_cast<int>(gguf_.get_u32(p + "attention.key_length", 256));
        cfg_.n_rot          = static_cast<int>(gguf_.get_u32(p + "rope.dimension_count", 64));
        cfg_.n_ff_exp       = static_cast<int>(gguf_.get_u32(p + "expert_feed_forward_length", 512));
        cfg_.n_ff_shexp     = static_cast<int>(gguf_.get_u32(p + "expert_shared_feed_forward_length", 512));
        cfg_.n_expert       = static_cast<int>(gguf_.get_u32(p + "expert_count", 256));
        cfg_.n_expert_used  = static_cast<int>(gguf_.get_u32(p + "expert_used_count", 8));
        if (opts_.override_k > 0) cfg_.n_expert_used = opts_.override_k;
        cfg_.hc_count       = static_cast<int>(gguf_.get_u32(p + "hyper_connection.count",
                                               gguf_.get_u32(p + "hc_count", 4)));
        cfg_.hc_lr          = static_cast<int>(gguf_.get_u32(p + "hyper_connection.low_rank",
                                               gguf_.get_u32(p + "hc_low_rank", 256)));
        cfg_.ssm_d_state    = static_cast<int>(gguf_.get_u32(p + "ssm.state_size", 128));
        cfg_.ssm_n_group    = static_cast<int>(gguf_.get_u32(p + "ssm.group_count", 16));
        cfg_.ssm_dt_rank    = static_cast<int>(gguf_.get_u32(p + "ssm.time_step_rank", 32));
        cfg_.ssm_conv_k     = static_cast<int>(gguf_.get_u32(p + "ssm.conv_kernel", 4));
        cfg_.rms_eps        = gguf_.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.rope_theta     = gguf_.get_f32(p + "rope.freq_base", 10000000.0f);

        // Recurrent layer mask
        cfg_.is_recr.assign(cfg_.n_layer, true);
        int full_interval = static_cast<int>(gguf_.get_u32(p + "full_attention_interval", 4));
        if (const auto * rec_kv = gguf_.get_kv(p + "attention.recurrent_layers")) {
            if (rec_kv->arr_b.size() >= static_cast<size_t>(cfg_.n_layer)) {
                for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = rec_kv->arr_b[l];
            } else {
                for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = ((l + 1) % full_interval != 0);
            }
        } else {
            for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = ((l + 1) % full_interval != 0);
        }

        // PLE metadata (supports both canonical qwen4exp.ple.* and underscore fallback)
        const auto * ple_kv = gguf_.get_kv(p + "ple.layers");
        if (!ple_kv) ple_kv = gguf_.get_kv(p + "ple_layers");
        if (ple_kv && !ple_kv->arr_i.empty()) {
            cfg_.has_ple = true;
            cfg_.ple_layer = static_cast<int>(ple_kv->arr_i[0]);
            cfg_.ple_ngram_size = static_cast<int>(gguf_.get_u32(p + "ple.ngram_size",
                                                   gguf_.get_u32(p + "ple_ngram_size", 3)));
            cfg_.ple_heads_per_ngram = static_cast<int>(gguf_.get_u32(p + "ple.heads_per_ngram",
                                                        gguf_.get_u32(p + "ple_heads_per_ngram", 8)));
            cfg_.ple_n_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
            cfg_.ple_head_dim = static_cast<int>(gguf_.get_u32(p + "embedding_length_per_layer_input", 128));
            cfg_.ple_conv_k = static_cast<int>(gguf_.get_u32(p + "ple.conv_kernel",
                                               gguf_.get_u32(p + "ple_conv_kernel", 4)));
            cfg_.ple_eos_token_id = static_cast<int32_t>(gguf_.get_u32(p + "ple.eos_token_id",
                                                         gguf_.get_u32(p + "ple_eos_token_id", 248044)));
            const auto * mk = gguf_.get_kv(p + "ple.layer_multipliers");
            if (!mk) mk = gguf_.get_kv(p + "ple_layer_multipliers");
            if (mk) {
                for (auto v : mk->arr_i) cfg_.ple_mults.push_back(static_cast<uint64_t>(v));
            }
            const auto * ok = gguf_.get_kv(p + "ple.head_offsets");
            if (!ok) ok = gguf_.get_kv(p + "ple_head_offsets");
            if (ok) {
                for (auto v : ok->arr_i) cfg_.ple_offsets.push_back(static_cast<uint64_t>(v));
            }
            const auto * vk = gguf_.get_kv(p + "ple.head_vocab_sizes");
            if (!vk) vk = gguf_.get_kv(p + "ple_head_vocab_sizes");
            if (vk) {
                for (auto v : vk->arr_i) cfg_.ple_vsizes.push_back(static_cast<uint64_t>(v));
            }
            if (cfg_.ple_mults.size() < static_cast<size_t>(cfg_.ple_ngram_size) ||
                cfg_.ple_offsets.size() < static_cast<size_t>(cfg_.ple_n_heads) ||
                cfg_.ple_vsizes.size() < static_cast<size_t>(cfg_.ple_n_heads)) {
                cfg_.has_ple = false;
            }
        }
    }

    void load_tensors() {
        tok_embd_ = &gguf_.require("token_embd.weight");
        cfg_.n_vocab = static_cast<int>(tok_embd_->ne[1]);
        output_ = gguf_.find("output.weight");
        if (!output_) output_ = tok_embd_;
        hc_head_norm_ = &gguf_.require("output_hc_norm.weight");
        hc_head_down_ = &gguf_.require("output_hc_down.weight");
        hc_head_up_   = &gguf_.require("output_hc_up.weight");

        if (cfg_.has_ple) {
            ple_table_ = gguf_.find("per_layer_token_embd.weight");
            if (ple_table_) {
                ple_file_off_ = gguf_.tensor_file_offset(*ple_table_);
                ple_row_bytes_ = ple_table_->row_bytes();
            } else {
                cfg_.has_ple = false;
            }
        }

        layers_.resize(cfg_.n_layer);
        full_attn_idx_.assign(cfg_.n_layer, -1);
        int n_full = 0;

        for (int l = 0; l < cfg_.n_layer; ++l) {
            auto & ly = layers_[l];
            std::string p = "blk." + std::to_string(l) + ".";
            ly.is_recr = cfg_.is_recr[l];
            ly.is_ple = (cfg_.has_ple && l == cfg_.ple_layer);

            ly.hc_attn_norm        = &gguf_.require(p + "hc_attn_norm.weight");
            ly.hc_attn_up          = &gguf_.require(p + "hc_attn_up.weight");
            ly.hc_attn_down_inject = gguf_.find(p + "hc_attn_down_inject.weight");
            if (!ly.hc_attn_down_inject) {
                ly.hc_attn_down   = &gguf_.require(p + "hc_attn_down.weight");
                ly.hc_attn_inject = &gguf_.require(p + "hc_attn_inject.weight");
            }
            ly.hc_ffn_norm        = &gguf_.require(p + "hc_ffn_norm.weight");
            ly.hc_ffn_up          = &gguf_.require(p + "hc_ffn_up.weight");
            ly.hc_ffn_down_inject = gguf_.find(p + "hc_ffn_down_inject.weight");
            if (!ly.hc_ffn_down_inject) {
                ly.hc_ffn_down   = &gguf_.require(p + "hc_ffn_down.weight");
                ly.hc_ffn_inject = &gguf_.require(p + "hc_ffn_inject.weight");
            }

            if (ly.is_recr) {
                ly.wqkv_z         = &gguf_.require(p + "attn_qkv_gate.weight");
                ly.ssm_conv1d     = &gguf_.require(p + "ssm_conv1d.weight");
                ly.ssm_dt         = &gguf_.require(p + "ssm_dt.bias");
                ly.ssm_a          = &gguf_.require(p + "ssm_a");
                ly.ssm_beta_alpha = &gguf_.require(p + "ssm_beta_alpha.weight");
                ly.ssm_norm       = &gguf_.require(p + "ssm_norm.weight");
                ly.ssm_out        = &gguf_.require(p + "ssm_out.weight");
            } else {
                full_attn_idx_[l] = n_full++;
                ly.wq     = &gguf_.require(p + "attn_q.weight");
                ly.wk     = &gguf_.require(p + "attn_k.weight");
                ly.wv     = &gguf_.require(p + "attn_v.weight");
                ly.wo     = &gguf_.require(p + "attn_output.weight");
                ly.q_norm = &gguf_.require(p + "attn_q_norm.weight");
                ly.k_norm = &gguf_.require(p + "attn_k_norm.weight");
            }

            if (ly.is_ple) {
                ly.ple_key        = &gguf_.require(p + "ple_key.weight");
                ly.ple_value      = &gguf_.require(p + "ple_value.weight");
                ly.ple_norm_key   = &gguf_.require(p + "ple_norm_key.weight");
                ly.ple_norm_query = &gguf_.require(p + "ple_norm_query.weight");
                ly.ple_norm_conv  = &gguf_.require(p + "ple_norm_conv.weight");
                ly.ple_conv1d     = &gguf_.require(p + "ple_conv1d.weight");
            }

            ly.ffn_gate_inp       = &gguf_.require(p + "ffn_gate_inp.weight");
            ly.ffn_gate_exps      = &gguf_.require(p + "ffn_gate_exps.weight");
            ly.ffn_up_exps        = &gguf_.require(p + "ffn_up_exps.weight");
            ly.ffn_down_exps      = &gguf_.require(p + "ffn_down_exps.weight");
            ly.ffn_gate_inp_shexp = gguf_.find(p + "ffn_gate_inp_shexp.weight");
            ly.ffn_gate_shexp     = gguf_.find(p + "ffn_gate_shexp.weight");
            ly.ffn_up_shexp       = gguf_.find(p + "ffn_up_shexp.weight");
            ly.ffn_down_shexp     = gguf_.find(p + "ffn_down_shexp.weight");
        }
        // Sync actual expert count from tensor dims
        cfg_.n_expert = static_cast<int>(layers_[0].ffn_gate_inp->ne[1]);
        kv_caches_.resize(n_full);
        for (int i = 0; i < n_full; ++i) kv_caches_[i].init(opts_.max_ctx, cfg_.n_head_kv, cfg_.n_head_dim);
    }

    void init_buffers() {
        const int H = cfg_.n_embd;
        const int HC_DIM = cfg_.hc_count * H;
        const int k_dim = cfg_.ssm_n_group * cfg_.ssm_d_state;
        const int v_dim = cfg_.ssm_dt_rank * cfg_.ssm_d_state;
        const int c_dim = 2 * k_dim + v_dim;

        ssm_conv_state_.resize(cfg_.n_layer);
        ssm_state_.resize(cfg_.n_layer);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            if (cfg_.is_recr[l]) {
                ssm_conv_state_[l].assign(static_cast<size_t>(cfg_.ssm_conv_k - 1) * c_dim, 0.0f);
                ssm_state_[l].assign(static_cast<size_t>(cfg_.ssm_dt_rank) * cfg_.ssm_d_state * cfg_.ssm_d_state, 0.0f);
            }
        }
        if (cfg_.has_ple) {
            const int hist = (cfg_.ple_conv_k - 1) * cfg_.ple_ngram_size;
            ple_conv_hist_.assign(static_cast<size_t>(hist + 1) * HC_DIM, 0.0f);
            ple_emb_.resize(H);
        }

        rope_inv_freq_.resize(cfg_.n_rot / 2);
        for (int i = 0; i < cfg_.n_rot / 2; ++i) {
            rope_inv_freq_[i] = 1.0f / std::pow(cfg_.rope_theta, (2.0f * i) / cfg_.n_rot);
        }

        buf_emb_.resize(H);
        res_hc_.resize(HC_DIM);
        cur_.resize(H);
        block_out_.resize(H);
        last_hidden_.resize(H);
        logits_.resize(cfg_.n_vocab);
        ple_key_buf_.resize(HC_DIM);
        ple_val_buf_.resize(H);
        ple_qry_buf_.resize(HC_DIM);
        ple_gated_buf_.resize(HC_DIM);
        ple_normed_buf_.resize(HC_DIM);
        hc_xn_.resize(HC_DIM);
        hc_lo_inj_.resize(cfg_.hc_lr + cfg_.hc_count);
        hc_gate_.resize(HC_DIM);
        qkvz_buf_.resize(c_dim + v_dim);
        ba_buf_.resize(2 * cfg_.ssm_dt_rank);
        ssm_y_all_.resize(v_dim);
        attn_q_full_.resize(cfg_.n_head * cfg_.n_head_dim * 2);
        attn_k_.resize(cfg_.n_head_kv * cfg_.n_head_dim);
        attn_v_.resize(cfg_.n_head_kv * cfg_.n_head_dim);
        attn_out_.resize(cfg_.n_head * cfg_.n_head_dim);
        attn_scores_.assign(cfg_.n_head, std::vector<float>(opts_.max_ctx));
        router_logits_.resize(cfg_.n_expert);
        const int K = cfg_.n_expert_used;
        const int MI = cfg_.n_ff_exp;
        exp_outs_.resize(static_cast<size_t>(K) * H);
        exp_tg_.assign(K, std::vector<float>(MI));
        exp_tu_.assign(K, std::vector<float>(MI));
        exp_tmid_.assign(K, std::vector<float>(MI));
        exp_mq8_.assign(K, std::vector<BlockQ8_0>(MI / 32 + 2));
        exp_mq8k_.assign(K, std::vector<BlockQ8_K>(MI / 256 + 2));
        exp_mpre_.assign(K, std::vector<PreQ8_0_64>(MI / 64 + 2));
        sh_gate_.resize(cfg_.n_ff_shexp);
        sh_up_.resize(cfg_.n_ff_shexp);
        sh_out_.resize(H);

        const int max_k = std::max({HC_DIM, c_dim, cfg_.n_head * cfg_.n_head_dim});
        x_q8_.resize(max_k / 32 + 4);
        x_q8k_.resize(max_k / 256 + 4);
        x_pre32_.resize(max_k / 32 + 4);
        x_pre64_.resize(max_k / 64 + 4);
    }

    static inline bool needs_q8k(TensorType t) {
        return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K ||
               t == TensorType::IQ2_XXS || t == TensorType::IQ2_XS || t == TensorType::IQ1_S ||
               t == TensorType::IQ1_M;
    }

    void quantize_input(const float * x, int k, TensorType t) {
        if (t == TensorType::F32) return;
        if (needs_q8k(t)) {
            quantize_q8_K(x, x_q8k_.data(), k);
        } else {
            quantize_q8_0(x, x_q8_.data(), k);
            if (t == TensorType::Q2_0) prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), k);
            else if (t == TensorType::Q4_0 || t == TensorType::Q8_0) prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), k);
        }
    }

    void matvec_parallel(const TensorInfo & w, const float * x, float * dst) {
        const int k = static_cast<int>(w.ne[0]);
        const int m = static_cast<int>(w.ne[1]);
        const size_t rs = w.row_bytes();
        quantize_input(x, k, w.type);
        const PackedQ4Slot * pslot = (w.type == TensorType::Q4_0) ? find_packed_q4(&w) : nullptr;
        const int grain = (m >= 65536) ? 256 : ((m >= 1024) ? 64 : 16);
        pool_.parallel_steal(m, grain, [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre(pslot->packed, r0, r1, x_pre32_.data(), dst);
            } else if (w.type == TensorType::Q2_0) {
                matvec_q2_0_pre(w.data, rs, k, r0, r1, x_pre64_.data(), dst);
            } else if (w.type == TensorType::Q4_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = w.data + r * rs;
                    dot_q4_0_pre_4r(k, dst + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(k, w.data + r * rs, x_q8_.data());
            } else if (w.type == TensorType::Q8_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = w.data + r * rs;
                    dot_q8_0_pre_4r(k, dst + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) dst[r] = dot_q8_0_q8_0_1r(k, w.data + r * rs, x_q8_.data());
            } else {
                matvec_rows(w.type, w.data, rs, k, r0, r1, x, x_q8_.data(), x_q8k_.data(), dst);
            }
        });
    }

    // Batched LM Head across B tokens (reads output.weight ONCE across all B verify tokens + PreQ8_0_32 i8mm!)
    void compute_lm_head_batch(int B, const float * H_in, float * const * y_ptrs) {
        const int V = cfg_.n_vocab;
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();
        const bool use_q8k = needs_q8k(output_->type);
        const bool use_f32 = (output_->type == TensorType::F32);
        const bool use_pre32 = (output_->type == TensorType::Q4_0 || output_->type == TensorType::Q8_0);
        std::vector<const float *> xf_ptrs(B);
        std::vector<BlockQ8_0> b_q8;
        std::vector<BlockQ8_K> b_q8k;
        std::vector<PreQ8_0_32> b_pre32;
        std::vector<const BlockQ8_0 *> q8_ptrs(B, nullptr);
        std::vector<const BlockQ8_K *> q8k_ptrs(B, nullptr);
        std::vector<const PreQ8_0_32 *> pre32_ptrs(B, nullptr);
        for (int t = 0; t < B; ++t) xf_ptrs[t] = H_in + static_cast<size_t>(t) * k;
        if (!use_f32 && !use_q8k) {
            const int nb = k / 32;
            b_q8.resize(static_cast<size_t>(B) * nb);
            if (use_pre32) b_pre32.resize(static_cast<size_t>(B) * nb);
            for (int t = 0; t < B; ++t) {
                quantize_q8_0(xf_ptrs[t], b_q8.data() + static_cast<size_t>(t) * nb, k);
                q8_ptrs[t] = b_q8.data() + static_cast<size_t>(t) * nb;
                if (use_pre32) {
                    prepare_q8_0_32(q8_ptrs[t], b_pre32.data() + static_cast<size_t>(t) * nb, k);
                    pre32_ptrs[t] = b_pre32.data() + static_cast<size_t>(t) * nb;
                }
            }
        } else if (use_q8k) {
            const int nb = k / 256;
            b_q8k.resize(static_cast<size_t>(B) * nb);
            for (int t = 0; t < B; ++t) {
                quantize_q8_K(xf_ptrs[t], b_q8k.data() + static_cast<size_t>(t) * nb, k);
                q8k_ptrs[t] = b_q8k.data() + static_cast<size_t>(t) * nb;
            }
        }
        const PackedQ4Slot * pslot = (output_->type == TensorType::Q4_0) ? find_packed_q4(output_) : nullptr;
        auto run_sub = [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, pre32_ptrs.data(), B, y_ptrs);
            } else if (use_pre32) {
                matvec_rows_pre32_batch(output_->type, output_->data, rs, k, r0, r1,
                                        pre32_ptrs.data(), q8_ptrs.data(), B, y_ptrs);
            } else {
                matvec_rows_batch(output_->type, output_->data, rs, k, r0, r1,
                                  use_f32 ? xf_ptrs.data() : nullptr,
                                  (!use_f32 && !use_q8k) ? q8_ptrs.data() : nullptr,
                                  use_q8k ? q8k_ptrs.data() : nullptr,
                                  B, y_ptrs);
            }
        };
        auto run_range = [&](int start_r, int count_r) {
            if (count_r <= 0) return;
            pool_.parallel_steal(count_r, 256, [&](int o0, int o1) {
                run_sub(start_r + o0, start_r + o1);
            });
        };
        if (opts_.hot_head_tau <= 0.0f || V <= 32768) {
            run_range(0, V);
            return;
        }
        const int hot_n = 32768;
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        run_range(0, hot_n);
        if (sp_end > sp_start) run_sub(sp_start, sp_end);
        bool all_conf = true;
        for (int t = 0; t < B; ++t) {
            const float * d = y_ptrs[t];
            float m1 = -1e30f, m2 = -1e30f;
            for (int i = 0; i < hot_n; ++i) { float v = d[i]; if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v; }
            for (int i = sp_start; i < sp_end; ++i) { float v = d[i]; if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v; }
            bool ok = false;
            if (opts_.hot_head_tau >= 1.0f) ok = ((m1 - m2) >= opts_.hot_head_tau);
            else {
                float se = 0.0f;
                for (int i = 0; i < hot_n; ++i) se += std::exp(d[i] - m1);
                for (int i = sp_start; i < sp_end; ++i) se += std::exp(d[i] - m1);
                ok = ((1.0f / se) >= opts_.hot_head_tau);
            }
            if (!ok) { all_conf = false; break; }
        }
        if (all_conf) {
            for (int t = 0; t < B; ++t) {
                for (int i = hot_n; i < sp_start; ++i) y_ptrs[t][i] = -1e30f;
                for (int i = sp_end; i < V; ++i) y_ptrs[t][i] = -1e30f;
            }
            return;
        }
        run_range(hot_n, sp_start - hot_n);
        run_range(sp_end, V - sp_end);
    }

    // Two-Stage Hot-32K LM Head (0 extra RAM! Evaluates top 32K BPE + special tokens first -> skips 87% of output.weight when confident!)
    void compute_lm_head(const float * h, float * dst) {
        const int V = cfg_.n_vocab;
        if (opts_.hot_head_tau <= 0.0f || V <= 32768) {
            matvec_parallel(*output_, h, dst);
            return;
        }
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();
        const int hot_n = 32768;
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        quantize_input(h, k, output_->type);

        // Stage 1: Hot 32K BPE tokens + Qwen4 special tokens (~36 MB in Q4_0 / 46 MB in Q5_K!)
        const PackedQ4Slot * pslot = (output_->type == TensorType::Q4_0) ? find_packed_q4(output_) : nullptr;
        auto lm_rows = [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre(pslot->packed, r0, r1, x_pre32_.data(), dst);
            } else if (output_->type == TensorType::Q2_0) {
                matvec_q2_0_pre(output_->data, rs, k, r0, r1, x_pre64_.data(), dst);
            } else if (output_->type == TensorType::Q4_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = output_->data + r * rs;
                    dot_q4_0_pre_4r(k, dst + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(k, output_->data + r * rs, x_q8_.data());
            } else {
                matvec_rows(output_->type, output_->data, rs, k, r0, r1, h, x_q8_.data(), x_q8k_.data(), dst);
            }
        };
        pool_.parallel_steal(hot_n, 256, [&](int r0, int r1) { lm_rows(r0, r1); });
        if (sp_end > sp_start) lm_rows(sp_start, sp_end);

        // Check confidence: Top-1 vs Top-2 margin >= hot_head_tau (or softmax mass >= hot_head_tau if tau < 1.0)
        float m1 = -1e30f, m2 = -1e30f;
        auto scan_range = [&](int a, int b) {
            for (int i = a; i < b; ++i) {
                const float v = dst[i];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
        };
        scan_range(0, hot_n);
        if (sp_end > sp_start) scan_range(sp_start, sp_end);

        bool confident = false;
        if (opts_.hot_head_tau >= 1.0f) {
            confident = ((m1 - m2) >= opts_.hot_head_tau);
        } else {
            // Softmax probability check over hot set
            float sum_e = 0.0f;
            for (int i = 0; i < hot_n; ++i) sum_e += std::exp(dst[i] - m1);
            for (int i = sp_start; i < sp_end; ++i) sum_e += std::exp(dst[i] - m1);
            confident = ((1.0f / sum_e) >= opts_.hot_head_tau);
        }
        if (confident) {
            // Fill skipped cold logits with -1e30f so argmax / sampling ignores them cleanly
            for (int i = hot_n; i < sp_start; ++i) dst[i] = -1e30f;
            for (int i = sp_end; i < V; ++i) dst[i] = -1e30f;
            return;
        }

        // Stage 2: Exact fallback on remaining cold rows!
        if (sp_start > hot_n) {
            pool_.parallel_steal(sp_start - hot_n, 256, [&](int o0, int o1) {
                lm_rows(hot_n + o0, hot_n + o1);
            });
        }
        if (V > sp_end) {
            pool_.parallel_steal(V - sp_end, 256, [&](int o0, int o1) {
                lm_rows(sp_end + o0, sp_end + o1);
            });
        }
    }

    // Batched dense projection across B tokens (Zero-Copy Adreno 750 Vulkan UMA -> PackedQ4_0 i8mm -> PreQ8_0_32!)
    void matvec_batch_parallel(const TensorInfo & w, int B, const float * X, int x_stride, float * Y, int y_stride) {
        if (B == 1) { matvec_parallel(w, X, Y); return; }
        const int k = static_cast<int>(w.ne[0]);
        const int m = static_cast<int>(w.ne[1]);
        const size_t rs = w.row_bytes();
        const PackedQ4Slot * pslot = (w.type == TensorType::Q4_0) ? find_packed_q4(&w) : nullptr;
        std::vector<const float *> xf_ptrs(B);
        std::vector<float *> y_ptrs(B);
        for (int t = 0; t < B; ++t) {
            xf_ptrs[t] = X + static_cast<size_t>(t) * x_stride;
            y_ptrs[t]  = Y + static_cast<size_t>(t) * y_stride;
        }
        // Adreno 750 Zero-Copy Vulkan UMA fast path: 530.9 GF/s (2.07x faster than CPU NEON for B>=8!)
        if (pslot && pslot->vk_uma.buf && B >= 8 && B <= 64 && (m & 3) == 0) {
            if (vk_.gemm_packed_q4(pslot->vk_uma, static_cast<uint32_t>(m), static_cast<uint32_t>(k),
                                   xf_ptrs.data(), B, y_ptrs.data())) {
                return;
            }
        }
        const bool use_q8k = needs_q8k(w.type);
        const bool use_f32 = (w.type == TensorType::F32);
        const bool use_pre32 = (w.type == TensorType::Q4_0 || w.type == TensorType::Q8_0);
        std::vector<BlockQ8_0> b_q8;
        std::vector<BlockQ8_K> b_q8k;
        std::vector<PreQ8_0_32> b_pre32;
        std::vector<const BlockQ8_0 *> q8_ptrs(B, nullptr);
        std::vector<const BlockQ8_K *> q8k_ptrs(B, nullptr);
        std::vector<const PreQ8_0_32 *> pre32_ptrs(B, nullptr);
        if (!use_f32 && !use_q8k) {
            const int nb = k / 32;
            b_q8.resize(static_cast<size_t>(B) * nb);
            if (use_pre32) b_pre32.resize(static_cast<size_t>(B) * nb);
            for (int t = 0; t < B; ++t) {
                quantize_q8_0(xf_ptrs[t], b_q8.data() + static_cast<size_t>(t) * nb, k);
                q8_ptrs[t] = b_q8.data() + static_cast<size_t>(t) * nb;
                if (use_pre32) {
                    prepare_q8_0_32(q8_ptrs[t], b_pre32.data() + static_cast<size_t>(t) * nb, k);
                    pre32_ptrs[t] = b_pre32.data() + static_cast<size_t>(t) * nb;
                }
            }
        } else if (use_q8k) {
            const int nb = k / 256;
            b_q8k.resize(static_cast<size_t>(B) * nb);
            for (int t = 0; t < B; ++t) {
                quantize_q8_K(xf_ptrs[t], b_q8k.data() + static_cast<size_t>(t) * nb, k);
                q8k_ptrs[t] = b_q8k.data() + static_cast<size_t>(t) * nb;
            }
        }
        const int grain = (m >= 256) ? 64 : 16;
        pool_.parallel_steal(m, grain, [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, pre32_ptrs.data(), B, y_ptrs.data());
            } else if (use_pre32) {
                matvec_rows_pre32_batch(w.type, w.data, rs, k, r0, r1,
                                        pre32_ptrs.data(), q8_ptrs.data(), B, y_ptrs.data());
            } else {
                matvec_rows_batch(w.type, w.data, rs, k, r0, r1,
                                  use_f32 ? xf_ptrs.data() : nullptr,
                                  (!use_f32 && !use_q8k) ? q8_ptrs.data() : nullptr,
                                  use_q8k ? q8k_ptrs.data() : nullptr,
                                  B, y_ptrs.data());
            }
        });
    }

    // Fast exact ARM64 NEON exp / sigmoid / silu (relative error < 3e-7, eliminates >1M scalar libm expf/token!)
#if defined(__aarch64__)
    static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
        const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        const float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
        // Minimax degree-5 polynomial for exp(r) on [-ln2/2, ln2/2]
        float32x4_t p = vdupq_n_f32(1.3888889e-3f);
        p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
        return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
    }

    static inline float32x4_t neon_sigmoid_f32x4(float32x4_t x) {
        const float32x4_t one = vdupq_n_f32(1.0f);
        return vdivq_f32(one, vaddq_f32(one, neon_exp_f32x4(vnegq_f32(x))));
    }

    static inline float32x4_t neon_silu_f32x4(float32x4_t x) {
        return vmulq_f32(x, neon_sigmoid_f32x4(x));
    }
#endif

    static inline void rmsnorm_1d(const float * __restrict x, const float * __restrict w,
                                  float * __restrict out, int n, float eps) {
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

    // Zero-RAM direct pread() PLE lookup (reads ONLY 16 tiny rows = 576B in Q2_0 from UFS flash!)
    void read_ple_embedding_pread(int32_t token_id, float * out_emb) {
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        const int32_t eos = cfg_.ple_eos_token_id;
        int64_t ctx[8];
        ctx[0] = token_id;
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut && static_cast<int>(tok_history_.size()) >= s) {
                t = tok_history_[tok_history_.size() - s];
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        uint8_t raw_row[256]; // ple_row_bytes_ is 36B (Q2_0) or 72B (Q4_0)
        const int fd = gguf_.fd();
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg_.ple_mults[0];
            for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg_.ple_mults[j];
            const int base_h = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base_h + g;
                const uint64_t row = (mixed % cfg_.ple_vsizes[h]) + cfg_.ple_offsets[h];
                const off_t off = static_cast<off_t>(ple_file_off_ + row * ple_row_bytes_);
                const ssize_t got = ::pread(fd, raw_row, ple_row_bytes_, off);
                if (got == static_cast<ssize_t>(ple_row_bytes_)) {
                    dequant_row_raw(ple_table_->type, raw_row, cfg_.ple_head_dim, out_emb + h * cfg_.ple_head_dim);
                } else {
                    std::memset(out_emb + h * cfg_.ple_head_dim, 0, cfg_.ple_head_dim * sizeof(float));
                }
            }
        }
    }

    // Exact PLE block at layer 1 (zero-malloc! signed-sqrt sigmoid gate + dilated depthwise conv1d + silu)
    void run_ple_block(const Qwen4Layer & ly, const float * emb, float * res_hc) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        auto & key = ple_key_buf_;
        auto & val = ple_val_buf_;
        auto & qry = ple_qry_buf_;
        auto & gated = ple_gated_buf_;
        auto & normed = ple_normed_buf_;
        matvec_parallel(*ly.ple_key, emb, key.data());
        matvec_parallel(*ly.ple_value, emb, val.data());

        const float * wk = reinterpret_cast<const float *>(ly.ple_norm_key->data);
        const float * wq = reinterpret_cast<const float *>(ly.ple_norm_query->data);
        const float * wc = reinterpret_cast<const float *>(ly.ple_norm_conv->data);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(key.data() + c * H, wk + c * H, key.data() + c * H, H, cfg_.rms_eps);
            rmsnorm_1d(res_hc + c * H,     wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
            float s = 0.0f;
            for (int i = 0; i < H; ++i) s += key[c * H + i] * qry[c * H + i];
            s *= inv_sqrt_h;
            const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
            for (int i = 0; i < H; ++i) gated[c * H + i] = val[i] * g;
            rmsnorm_1d(gated.data() + c * H, wc + c * H, normed.data() + c * H, H, cfg_.rms_eps);
        }

        // Dilated depthwise causal conv (kern=4, dil=3 -> ring buffer of size hist+1 = 10)
        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;
        const int cur_slot = ple_hist_pos_ % ring_len;
        std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed.data(), HC_DIM * sizeof(float));

        const float * wconv = reinterpret_cast<const float *>(ly.ple_conv1d->data);
        for (int ch = 0; ch < HC_DIM; ++ch) {
            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                const int back = (kern - 1 - k) * dil;
                if (ple_hist_pos_ >= back) {
                    const int slot = (ple_hist_pos_ - back) % ring_len;
                    acc += wconv[ch * kern + k] * ple_conv_hist_[static_cast<size_t>(slot) * HC_DIM + ch];
                }
            }
            res_hc[ch] += gated[ch] + silu_f(acc);
        }
        ple_hist_pos_ += 1;
    }

    // Batched PLE block at layer 1 (reads ple_key & ple_value ONCE for all B tokens via i8mm SMMLA!)
    void run_ple_batch(const Qwen4Layer & ly, int B, const float * emb_b, float * res_b) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        std::vector<float> key_b(static_cast<size_t>(B) * HC_DIM);
        std::vector<float> val_b(static_cast<size_t>(B) * H);
        matvec_batch_parallel(*ly.ple_key,   B, emb_b, H, key_b.data(), HC_DIM);
        matvec_batch_parallel(*ly.ple_value, B, emb_b, H, val_b.data(), H);

        const float * wk = reinterpret_cast<const float *>(ly.ple_norm_key->data);
        const float * wq = reinterpret_cast<const float *>(ly.ple_norm_query->data);
        const float * wc = reinterpret_cast<const float *>(ly.ple_norm_conv->data);
        const float * wconv = reinterpret_cast<const float *>(ly.ple_conv1d->data);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;

        if (spec_recording_) spec_rec_ple_.resize(static_cast<size_t>(B) * HC_DIM);
        for (int t = 0; t < B; ++t) {
            float * key = key_b.data() + static_cast<size_t>(t) * HC_DIM;
            const float * val = val_b.data() + static_cast<size_t>(t) * H;
            float * res_hc = res_b + static_cast<size_t>(t) * HC_DIM;
            auto & qry = ple_qry_buf_;
            auto & gated = ple_gated_buf_;
            auto & normed = ple_normed_buf_;
            for (int c = 0; c < HC; ++c) {
                rmsnorm_1d(key + c * H,    wk + c * H, key + c * H,        H, cfg_.rms_eps);
                rmsnorm_1d(res_hc + c * H, wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
                float s = 0.0f;
                for (int i = 0; i < H; ++i) s += key[c * H + i] * qry[c * H + i];
                s *= inv_sqrt_h;
                const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
                const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
                for (int i = 0; i < H; ++i) gated[c * H + i] = val[i] * g;
                rmsnorm_1d(gated.data() + c * H, wc + c * H, normed.data() + c * H, H, cfg_.rms_eps);
            }
            if (spec_recording_) {
                std::memcpy(spec_rec_ple_.data() + static_cast<size_t>(t) * HC_DIM, normed.data(), HC_DIM * sizeof(float));
            }
            const int cur_slot = ple_hist_pos_ % ring_len;
            std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed.data(), HC_DIM * sizeof(float));
            for (int ch = 0; ch < HC_DIM; ++ch) {
                float acc = 0.0f;
                for (int k = 0; k < kern; ++k) {
                    const int back = (kern - 1 - k) * dil;
                    if (ple_hist_pos_ >= back) {
                        const int slot = (ple_hist_pos_ - back) % ring_len;
                        acc += wconv[ch * kern + k] * ple_conv_hist_[static_cast<size_t>(slot) * HC_DIM + ch];
                    }
                }
                res_hc[ch] += gated[ch] + silu_f(acc);
            }
            ple_hist_pos_ += 1;
        }
    }

    // Fused Hyper-Connection Pre-Mix
    void run_hc_mix(const float * res_hc, const TensorInfo * w_norm, const TensorInfo * w_down_inj,
                    const TensorInfo * w_down, const TensorInfo * w_inj, const TensorInfo * w_up,
                    float * out_mixed, float * out_inj) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(res_hc + c * H, wn + c * H, hc_xn_.data() + c * H, H, cfg_.rms_eps);
        }
        if (w_down_inj) {
            matvec_parallel(*w_down_inj, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < cfg_.hc_lr; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj) {
                for (int c = 0; c < HC; ++c) out_inj[c] = hc_lo_inj_[cfg_.hc_lr + c] * inv_hc;
            }
        } else {
            matvec_parallel(*w_down, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < cfg_.hc_lr; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj && w_inj) {
                matvec_parallel(*w_inj, hc_xn_.data(), out_inj);
                for (int c = 0; c < HC; ++c) out_inj[c] *= inv_hc;
            }
        }
        matvec_parallel(*w_up, hc_lo_inj_.data(), hc_gate_.data());
#if defined(__aarch64__)
        if (HC == 4) {
            const float * x0 = hc_xn_.data() + 0 * H, * x1 = hc_xn_.data() + 1 * H;
            const float * x2 = hc_xn_.data() + 2 * H, * x3 = hc_xn_.data() + 3 * H;
            const float * g0 = hc_gate_.data() + 0 * H, * g1 = hc_gate_.data() + 1 * H;
            const float * g2 = hc_gate_.data() + 2 * H, * g3 = hc_gate_.data() + 3 * H;
            const float32x4_t v_inv = vdupq_n_f32(inv_hc);
            for (int i = 0; i < H; i += 4) {
                float32x4_t s = vmulq_f32(vld1q_f32(x0 + i), neon_sigmoid_f32x4(vld1q_f32(g0 + i)));
                s = vfmaq_f32(s, vld1q_f32(x1 + i), neon_sigmoid_f32x4(vld1q_f32(g1 + i)));
                s = vfmaq_f32(s, vld1q_f32(x2 + i), neon_sigmoid_f32x4(vld1q_f32(g2 + i)));
                s = vfmaq_f32(s, vld1q_f32(x3 + i), neon_sigmoid_f32x4(vld1q_f32(g3 + i)));
                vst1q_f32(out_mixed + i, vmulq_f32(s, v_inv));
            }
        } else {
            for (int i = 0; i < H; ++i) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += hc_xn_[c * H + i] * sigmoid_f(hc_gate_[c * H + i]);
                out_mixed[i] = s * inv_hc;
            }
        }
#else
        for (int i = 0; i < H; ++i) {
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) {
                const int idx = c * H + i;
                s += hc_xn_[idx] * sigmoid_f(hc_gate_[idx]);
            }
            out_mixed[i] = s * inv_hc;
        }
#endif
    }

    void hc_combine_inplace(float * __restrict res_hc, const float * __restrict block_out, const float * __restrict inj) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
#if defined(__aarch64__)
        if (HC == 4) {
            const float32x4_t w0 = vdupq_n_f32(2.0f * sigmoid_f(inj[0]));
            const float32x4_t w1 = vdupq_n_f32(2.0f * sigmoid_f(inj[1]));
            const float32x4_t w2 = vdupq_n_f32(2.0f * sigmoid_f(inj[2]));
            const float32x4_t w3 = vdupq_n_f32(2.0f * sigmoid_f(inj[3]));
            float * d0 = res_hc + 0 * H, * d1 = res_hc + 1 * H;
            float * d2 = res_hc + 2 * H, * d3 = res_hc + 3 * H;
            for (int i = 0; i < H; i += 4) {
                const float32x4_t b = vld1q_f32(block_out + i);
                vst1q_f32(d0 + i, vfmaq_f32(vld1q_f32(d0 + i), b, w0));
                vst1q_f32(d1 + i, vfmaq_f32(vld1q_f32(d1 + i), b, w1));
                vst1q_f32(d2 + i, vfmaq_f32(vld1q_f32(d2 + i), b, w2));
                vst1q_f32(d3 + i, vfmaq_f32(vld1q_f32(d3 + i), b, w3));
            }
            return;
        }
#endif
        for (int c = 0; c < HC; ++c) {
            const float w = 2.0f * sigmoid_f(inj[c]);
            float * dst = res_hc + c * H;
            for (int i = 0; i < H; ++i) dst[i] += block_out[i] * w;
        }
    }

    // Batched Hyper-Connection Pre-Mix using PreQ8_0_32 i8mm SMMLA + 6-core NEON norm & gated sum!
    void run_hc_mix_batch(int B, const float * res_b, const TensorInfo * w_norm, const TensorInfo * w_down_inj,
                          const TensorInfo * w_down, const TensorInfo * w_inj, const TensorInfo * w_up,
                          float * out_mixed_b, float * out_inj_b) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        const int LR = cfg_.hc_lr;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);

        std::vector<float> xn_b(static_cast<size_t>(B) * HC_DIM);
        auto do_norm = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                for (int c = 0; c < HC; ++c) {
                    rmsnorm_1d(res_b + t * HC_DIM + c * H, wn + c * H, xn_b.data() + t * HC_DIM + c * H, H, cfg_.rms_eps);
                }
            }
        };
        if (B >= 6) pool_.parallel_steal(B, 2, [&](int a, int b) { do_norm(a, b); });
        else do_norm(0, B);

        std::vector<float> lo_b(static_cast<size_t>(B) * LR);
        if (w_down_inj) {
            std::vector<float> li_b(static_cast<size_t>(B) * (LR + HC));
            matvec_batch_parallel(*w_down_inj, B, xn_b.data(), HC_DIM, li_b.data(), LR + HC);
            for (int t = 0; t < B; ++t) {
                const float * src = li_b.data() + t * (LR + HC);
                float * lo = lo_b.data() + t * LR;
                for (int i = 0; i < LR; ++i) lo[i] = silu_f(src[i] * inv_hc);
                if (out_inj_b) {
                    for (int c = 0; c < HC; ++c) out_inj_b[t * HC + c] = src[LR + c] * inv_hc;
                }
            }
        } else {
            matvec_batch_parallel(*w_down, B, xn_b.data(), HC_DIM, lo_b.data(), LR);
            for (float & v : lo_b) v = silu_f(v * inv_hc);
            if (out_inj_b && w_inj) {
                matvec_batch_parallel(*w_inj, B, xn_b.data(), HC_DIM, out_inj_b, HC);
                for (int i = 0; i < B * HC; ++i) out_inj_b[i] *= inv_hc;
            }
        }
        std::vector<float> gate_b(static_cast<size_t>(B) * HC_DIM);
        matvec_batch_parallel(*w_up, B, lo_b.data(), LR, gate_b.data(), HC_DIM);
        auto do_mix = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const float * xn = xn_b.data() + t * HC_DIM;
                const float * gt = gate_b.data() + t * HC_DIM;
                float * om = out_mixed_b + t * H;
#if defined(__aarch64__)
                if (HC == 4) {
                    const float32x4_t v_inv = vdupq_n_f32(inv_hc);
                    for (int i = 0; i < H; i += 4) {
                        float32x4_t s = vmulq_f32(vld1q_f32(xn + 0 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 0 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 1 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 1 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 2 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 2 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 3 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 3 * H + i)));
                        vst1q_f32(om + i, vmulq_f32(s, v_inv));
                    }
                    continue;
                }
#endif
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < HC; ++c) s += xn[c * H + i] * sigmoid_f(gt[c * H + i]);
                    om[i] = s * inv_hc;
                }
            }
        };
        if (B >= 6) pool_.parallel_steal(B, 2, [&](int a, int b) { do_mix(a, b); });
        else do_mix(0, B);
    }

    // Explicit ARM64 NEON 4x-unrolled Single-Store Fused DeltaNet head step (ZERO store-to-load stalls, 2x fewer L1D writes!)
    static inline void deltanet_head_fused(int dk, float * __restrict S,
                                           const float * __restrict qh, const float * __restrict kh,
                                           const float * __restrict vh, const float * __restrict zh,
                                           const float * __restrict ssm_nw,
                                           float beta, float decay, float scale, float rms_eps,
                                           float * __restrict yh) {
#if defined(__aarch64__)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            // Pass 1: READ-ONLY dot(srow, kh) -> ZERO stores, ZERO store-to-load forwarding stalls!
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                dk0 = vfmaq_f32(dk0, vld1q_f32(srow + i +  0), vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vld1q_f32(srow + i +  4), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vld1q_f32(srow + i +  8), vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vld1q_f32(srow + i + 12), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            // Pass 2: Fused decay + rank-1 update + SINGLE store + output dot_q!
            float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
            float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0));
                float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4));
                float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8));
                float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12));
                vst1q_f32(srow + i +  0, s0); vst1q_f32(srow + i +  4, s1);
                vst1q_f32(srow + i +  8, s2); vst1q_f32(srow + i + 12, s3);
                dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
                dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
                dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
                dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
            }
            yh[j] = vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) * scale;
        }
        float32x4_t ss0 = vdupq_n_f32(0), ss1 = vdupq_n_f32(0);
        for (int j = 0; j < dk; j += 8) {
            float32x4_t y0 = vld1q_f32(yh + j + 0), y1 = vld1q_f32(yh + j + 4);
            ss0 = vfmaq_f32(ss0, y0, y0); ss1 = vfmaq_f32(ss1, y1, y1);
        }
        const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vaddq_f32(ss0, ss1)) / dk + rms_eps));
        for (int j = 0; j < dk; j += 4) {
            float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + j), vinv), vld1q_f32(ssm_nw + j));
            vst1q_f32(yh + j, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + j))));
        }
#else
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float dot_k = 0.0f;
            for (int i = 0; i < dk; ++i) {
                const float sv = srow[i] * decay;
                srow[i] = sv;
                dot_k += sv * kh[i];
            }
            const float dj = (vh[j] - dot_k) * beta;
            float dot_q = 0.0f;
            for (int i = 0; i < dk; ++i) {
                const float sv = srow[i] + dj * kh[i];
                srow[i] = sv;
                dot_q += sv * qh[i];
            }
            yh[j] = dot_q * scale;
        }
        float ss = 0.0f;
        for (int j = 0; j < dk; ++j) ss += yh[j] * yh[j];
        const float inv = 1.0f / std::sqrt(ss / dk + rms_eps);
        for (int j = 0; j < dk; ++j) yh[j] = yh[j] * inv * ssm_nw[j] * sigmoid_f(zh[j]);
#endif
    }

    // Fused Single-Pass Gated DeltaNet (Single-barrier wqkv_z+beta_alpha + NEON conv1d+silu + 1-store DeltaNet!)
    void run_deltanet_step(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        // Fused single-quantization + single-barrier wqkv_z + ssm_beta_alpha dispatch!
        if (ly.wqkv_z->type == ly.ssm_beta_alpha->type &&
            (ly.wqkv_z->type == TensorType::Q4_0 || ly.wqkv_z->type == TensorType::Q8_0)) {
            const int k_in = static_cast<int>(ly.wqkv_z->ne[0]);
            const int m1 = static_cast<int>(ly.wqkv_z->ne[1]);
            const int m2 = static_cast<int>(ly.ssm_beta_alpha->ne[1]);
            const size_t rs1 = ly.wqkv_z->row_bytes(), rs2 = ly.ssm_beta_alpha->row_bytes();
            const TensorType wt = ly.wqkv_z->type;
            quantize_input(x, k_in, wt);
            const PackedQ4Slot * ps1 = (wt == TensorType::Q4_0) ? find_packed_q4(ly.wqkv_z) : nullptr;
            const PackedQ4Slot * ps2 = (wt == TensorType::Q4_0) ? find_packed_q4(ly.ssm_beta_alpha) : nullptr;
            auto mv_dn = [&](const TensorInfo * t, const PackedQ4Slot * ps, size_t rs, int r0, int r1, float * d) {
                if (ps) {
                    matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                    return;
                }
                int r = r0;
                if (wt == TensorType::Q4_0) {
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = t->data + r * rs;
                        dot_q4_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                } else {
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = t->data + r * rs;
                        dot_q8_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) d[r] = dot_q8_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                }
            };
            pool_.parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
                if (r0 < m1) mv_dn(ly.wqkv_z, ps1, rs1, r0, std::min(r1, m1), qkvz_buf_.data());
                if (r1 > m1) mv_dn(ly.ssm_beta_alpha, ps2, rs2, std::max(0, r0 - m1), r1 - m1, ba_buf_.data());
            });
        } else {
            matvec_parallel(*ly.wqkv_z, x, qkvz_buf_.data());
            matvec_parallel(*ly.ssm_beta_alpha, x, ba_buf_.data());
        }

        float * cstate = ssm_conv_state_[l].data();
        const float * wconv = reinterpret_cast<const float *>(ly.ssm_conv1d->data);
        for (int ch = 0; ch < c_dim; ++ch) {
            const float cur_v = qkvz_buf_[ch];
            float * h = cstate + ch * (K - 1);
            float acc = wconv[ch * K + (K - 1)] * cur_v;
            for (int k = 0; k < K - 1; ++k) acc += wconv[ch * K + k] * h[k];
            for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
            h[K - 2] = cur_v;
            qkvz_buf_[ch] = acc;
        }
#if defined(__aarch64__)
        for (int ch = 0; ch < c_dim; ch += 4) {
            vst1q_f32(qkvz_buf_.data() + ch, neon_silu_f32x4(vld1q_f32(qkvz_buf_.data() + ch)));
        }
#else
        for (int ch = 0; ch < c_dim; ++ch) qkvz_buf_[ch] = silu_f(qkvz_buf_[ch]);
#endif

        float * q_base = qkvz_buf_.data();
        float * k_base = qkvz_buf_.data() + k_dim;
        float * v_base = qkvz_buf_.data() + 2 * k_dim;
        const float * z_base = qkvz_buf_.data() + c_dim;
        for (int h = 0; h < nk; ++h) {
            float * qh = q_base + h * dk;
            float * kh = k_base + h * dk;
            float sq = 0.0f, sk = 0.0f;
            for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
            const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
            const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
            for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
        }

        const float * ssm_a = reinterpret_cast<const float *>(ly.ssm_a->data);
        const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
        const float * ssm_nw = reinterpret_cast<const float *>(ly.ssm_norm->data);
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

        pool_.parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv % nk;
                deltanet_head_fused(
                    dk, ssm_state_[l].data() + static_cast<size_t>(hv) * dk * dk,
                    q_base + hk * dk, k_base + hk * dk, v_base + hv * dk, z_base + hv * dk,
                    ssm_nw, sigmoid_f(ba_buf_[hv]),
                    std::exp(ssm_a[hv] * softplus_f(ba_buf_[nv + hv] + ssm_dt[hv])),
                    scale, cfg_.rms_eps, ssm_y_all_.data() + hv * dk);
            }
        });

        matvec_parallel(*ly.ssm_out, ssm_y_all_.data(), out);
    }

    // Batched DeltaNet Prefill: Q8_0 i8mm SMMLA for wqkv_z + ssm_out, NEON recurrent scan across 32 V-heads!
    void run_deltanet_batch(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int qkvz_dim = c_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        std::vector<float> qkvz_b(static_cast<size_t>(B) * qkvz_dim);
        std::vector<float> ba_b(static_cast<size_t>(B) * 2 * nv);
        std::vector<float> y_b(static_cast<size_t>(B) * v_dim);

        matvec_batch_parallel(*ly.wqkv_z, B, cur_b, H, qkvz_b.data(), qkvz_dim);
        matvec_batch_parallel(*ly.ssm_beta_alpha, B, cur_b, H, ba_b.data(), 2 * nv);
        if (spec_recording_) {
            spec_rec_qkv_[l] = qkvz_b;
            spec_rec_ba_[l]  = ba_b;
        }

        // Conv1d + NEON SiLU + L2-norm across B tokens (6-core parallelized across channels!)
        float * cstate = ssm_conv_state_[l].data();
        const float * wconv = reinterpret_cast<const float *>(ly.ssm_conv1d->data);
        auto do_conv = [&](int ch0, int ch1) {
            for (int t = 0; t < B; ++t) {
                float * qkv = qkvz_b.data() + static_cast<size_t>(t) * qkvz_dim;
                for (int ch = ch0; ch < ch1; ++ch) {
                    const float cur_v = qkv[ch];
                    float * h = cstate + ch * (K - 1);
                    float acc = wconv[ch * K + (K - 1)] * cur_v;
                    for (int k = 0; k < K - 1; ++k) acc += wconv[ch * K + k] * h[k];
                    for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
                    h[K - 2] = cur_v;
                    qkv[ch] = acc;
                }
#if defined(__aarch64__)
                int ch = ch0;
                for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
            }
        };
        if (B >= 4) pool_.parallel_steal(c_dim, 256, [&](int a, int b) { do_conv(a, b); });
        else do_conv(0, c_dim);
        for (int t = 0; t < B; ++t) {
            float * qkv = qkvz_b.data() + static_cast<size_t>(t) * qkvz_dim;
            for (int h = 0; h < nk; ++h) {
                float * qh = qkv + h * dk;
                float * kh = qkv + k_dim + h * dk;
                float sq = 0.0f, sk = 0.0f;
                for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
                const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
                for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
            }
        }

        const float * ssm_a = reinterpret_cast<const float *>(ly.ssm_a->data);
        const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
        const float * ssm_nw = reinterpret_cast<const float *>(ly.ssm_norm->data);
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

        // Parallelize across the 32 independent V-heads: each thread runs all B tokens while S stays HOT in L1D!!
        pool_.parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv % nk;
                float * S = ssm_state_[l].data() + static_cast<size_t>(hv) * dk * dk;
                for (int t = 0; t < B; ++t) {
                    const float * qkv = qkvz_b.data() + static_cast<size_t>(t) * qkvz_dim;
                    const float * ba  = ba_b.data()   + static_cast<size_t>(t) * 2 * nv;
                    deltanet_head_fused(
                        dk, S,
                        qkv + hk * dk, qkv + k_dim + hk * dk, qkv + 2 * k_dim + hv * dk, qkv + c_dim + hv * dk,
                        ssm_nw, sigmoid_f(ba[hv]),
                        std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])),
                        scale, cfg_.rms_eps, y_b.data() + static_cast<size_t>(t) * v_dim + hv * dk);
                }
            }
        });

        matvec_batch_parallel(*ly.ssm_out, B, y_b.data(), v_dim, out_b, H);
    }

    // Full GQA Attention (16Q / 2KV, Q8_0 KV Cache, NeoX Partial RoPE 64/256, Sigmoid Output Gate!)
    void run_full_attn_step(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int nrot = cfg_.n_rot;
        const int half = nrot / 2;
        const int kv_idx = full_attn_idx_[l];
        auto & kv = kv_caches_[kv_idx];

        // Fused single-quantization + single-barrier Q+K+V dispatch (PreQ8_0_32 for Q4_0/Q8_0!)
        const int mq = static_cast<int>(ly.wq->ne[1]);
        const int mk = static_cast<int>(ly.wk->ne[1]);
        const int mv = static_cast<int>(ly.wv->ne[1]);
        const int k_in = static_cast<int>(ly.wq->ne[0]);
        if (ly.wq->type == ly.wk->type && ly.wq->type == ly.wv->type && ly.wq->type != TensorType::Q2_0) {
            quantize_input(x, k_in, ly.wq->type);
            const size_t rsq = ly.wq->row_bytes(), rsk = ly.wk->row_bytes(), rsv = ly.wv->row_bytes();
            const int total = mq + mk + mv;
            const PackedQ4Slot * psq = (ly.wq->type == TensorType::Q4_0) ? find_packed_q4(ly.wq) : nullptr;
            const PackedQ4Slot * psk = (ly.wk->type == TensorType::Q4_0) ? find_packed_q4(ly.wk) : nullptr;
            const PackedQ4Slot * psv = (ly.wv->type == TensorType::Q4_0) ? find_packed_q4(ly.wv) : nullptr;
            auto mv_sub = [&](const TensorInfo * t, const PackedQ4Slot * ps, size_t rs, int r0, int r1, float * d) {
                if (ps) {
                    matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                    return;
                }
                if (t->type == TensorType::Q4_0) {
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = t->data + r * rs;
                        dot_q4_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                } else {
                    matvec_rows(t->type, t->data, rs, k_in, r0, r1, x, x_q8_.data(), x_q8k_.data(), d);
                }
            };
            pool_.parallel_steal(total, 64, [&](int r0, int r1) {
                if (r0 < mq) mv_sub(ly.wq, psq, rsq, r0, std::min(r1, mq), attn_q_full_.data());
                if (r1 > mq && r0 < mq + mk) mv_sub(ly.wk, psk, rsk, std::max(0, r0 - mq), std::min(r1 - mq, mk), attn_k_.data());
                if (r1 > mq + mk) mv_sub(ly.wv, psv, rsv, std::max(0, r0 - mq - mk), std::min(r1 - mq - mk, mv), attn_v_.data());
            });
        } else {
            matvec_parallel(*ly.wq, x, attn_q_full_.data());
            matvec_parallel(*ly.wk, x, attn_k_.data());
            matvec_parallel(*ly.wv, x, attn_v_.data());
        }

        const float * qnw = reinterpret_cast<const float *>(ly.q_norm->data);
        const float * knw = reinterpret_cast<const float *>(ly.k_norm->data);

        // Precompute cos/sin for current position
        float c_tab[64], s_tab[64];
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(pos_) * rope_inv_freq_[i];
            c_tab[i] = std::cos(ang);
            s_tab[i] = std::sin(ang);
        }

        // Normalize & RoPE K, then store Q8_0 K & V into KV cache
        for (int hk = 0; hk < nkv; ++hk) {
            float * kh = attn_k_.data() + hk * dh;
            rmsnorm_1d(kh, knw, kh, dh, cfg_.rms_eps);
            for (int i = 0; i < half; ++i) {
                const float x0 = kh[i], x1 = kh[i + half];
                kh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                kh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
            }
            quantize_q8_0(kh, kv.k_ptr(pos_, hk), dh);
            quantize_q8_0(attn_v_.data() + hk * dh, kv.v_ptr(pos_, hk), dh);
        }

        const int seq_len = pos_ + 1;
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

        // Parallelize across all 16 Q heads (zero-malloc pre-allocated score buffers!)
        pool_.parallel_steal(nh, 2, [&](int h0, int h1) {
            for (int h = h0; h < h1; ++h) {
                float * scores = attn_scores_[h].data();
                float * qh = attn_q_full_.data() + h * (2 * dh);
                const float * gh = qh + dh;
                rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                for (int i = 0; i < half; ++i) {
                    const float x0 = qh[i], x1 = qh[i + half];
                    qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                    qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                }
                const int hk = h / gqa;
                float max_s = -1e30f;
                for (int t = 0; t < seq_len; ++t) {
                    const float sc = dot_q8_0_f32_1r(dh, kv.k_ptr(t, hk), qh) * scale;
                    scores[t] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int t = 0; t < seq_len; ++t) {
                    scores[t] = std::exp(scores[t] - max_s);
                    sum_e += scores[t];
                }
                const float inv_e = 1.0f / sum_e;
                float * oh = attn_out_.data() + h * dh;
                std::memset(oh, 0, dh * sizeof(float));
                for (int t = 0; t < seq_len; ++t) {
                    accum_q8_0_v(oh, kv.v_ptr(t, hk), dh, scores[t] * inv_e);
                }
                for (int i = 0; i < dh; ++i) oh[i] *= sigmoid_f(gh[i]);
            }
        });

        matvec_parallel(*ly.wo, attn_out_.data(), out);
    }

    // Batched Full GQA Attention Prefill (reads wq/wk/wv/wo ONCE across all B tokens -> 32x less DRAM!)
    void run_full_attn_batch(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int nrot = cfg_.n_rot;
        const int half = nrot / 2;
        const int q_dim = nh * dh * 2;
        const int kv_dim = nkv * dh;
        const int o_dim = nh * dh;
        const int kv_idx = full_attn_idx_[l];
        auto & kv = kv_caches_[kv_idx];

        std::vector<float> q_b(static_cast<size_t>(B) * q_dim);
        std::vector<float> k_b(static_cast<size_t>(B) * kv_dim);
        std::vector<float> v_b(static_cast<size_t>(B) * kv_dim);
        std::vector<float> aout_b(static_cast<size_t>(B) * o_dim);

        matvec_batch_parallel(*ly.wq, B, cur_b, H, q_b.data(), q_dim);
        matvec_batch_parallel(*ly.wk, B, cur_b, H, k_b.data(), kv_dim);
        matvec_batch_parallel(*ly.wv, B, cur_b, H, v_b.data(), kv_dim);

        const float * qnw = reinterpret_cast<const float *>(ly.q_norm->data);
        const float * knw = reinterpret_cast<const float *>(ly.k_norm->data);
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

        // 1. Precompute cos/sin for all B positions & populate Q8_0 KV cache
        std::vector<float> c_all(static_cast<size_t>(B) * half);
        std::vector<float> s_all(static_cast<size_t>(B) * half);
        for (int t = 0; t < B; ++t) {
            const int p = pos_ + t;
            float * ct = c_all.data() + t * half;
            float * st = s_all.data() + t * half;
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(p) * rope_inv_freq_[i];
                ct[i] = std::cos(ang);
                st[i] = std::sin(ang);
            }
            for (int hk = 0; hk < nkv; ++hk) {
                float * kh = k_b.data() + static_cast<size_t>(t) * kv_dim + hk * dh;
                rmsnorm_1d(kh, knw, kh, dh, cfg_.rms_eps);
                for (int i = 0; i < half; ++i) {
                    const float x0 = kh[i], x1 = kh[i + half];
                    kh[i]        = x0 * ct[i] - x1 * st[i];
                    kh[i + half] = x0 * st[i] + x1 * ct[i];
                }
                quantize_q8_0(kh, kv.k_ptr(p, hk), dh);
                quantize_q8_0(v_b.data() + static_cast<size_t>(t) * kv_dim + hk * dh, kv.v_ptr(p, hk), dh);
            }
        }

        // 2. Parallelize across all 16 Q heads (each head scans causal t=0..B-1)
        pool_.parallel_steal(nh, 2, [&](int h0, int h1) {
            for (int h = h0; h < h1; ++h) {
                float * scores = attn_scores_[h].data();
                const int hk = h / gqa;
                for (int t = 0; t < B; ++t) {
                    const int p = pos_ + t;
                    const float * ct = c_all.data() + t * half;
                    const float * st = s_all.data() + t * half;
                    float * qh = q_b.data() + static_cast<size_t>(t) * q_dim + h * (2 * dh);
                    const float * gh = qh + dh;
                    rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i]        = x0 * ct[i] - x1 * st[i];
                        qh[i + half] = x0 * st[i] + x1 * ct[i];
                    }
                    const int seq_len = p + 1;
                    float max_s = -1e30f;
                    for (int s = 0; s < seq_len; ++s) {
                        const float sc = dot_q8_0_f32_1r(dh, kv.k_ptr(s, hk), qh) * scale;
                        scores[s] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (int s = 0; s < seq_len; ++s) {
                        scores[s] = std::exp(scores[s] - max_s);
                        sum_e += scores[s];
                    }
                    const float inv_e = 1.0f / sum_e;
                    float * oh = aout_b.data() + static_cast<size_t>(t) * o_dim + h * dh;
                    std::memset(oh, 0, dh * sizeof(float));
                    for (int s = 0; s < seq_len; ++s) {
                        accum_q8_0_v(oh, kv.v_ptr(s, hk), dh, scores[s] * inv_e);
                    }
                    for (int i = 0; i < dh; ++i) oh[i] *= sigmoid_f(gh[i]);
                }
            }
        });

        matvec_batch_parallel(*ly.wo, B, aout_b.data(), o_dim, out_b, H);
    }

    // Ultra-Fast MoE + Shared Expert (Decode: Zero-LUT PreQ8_0_64 8-row Q2_0 & Q1_0!)
    void run_moe_step(const Qwen4Layer & ly, const float * x, float * out) {
        using Clock = std::chrono::steady_clock;
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;

        auto tr0 = Clock::now();
        // Router (F32 -> tiny [E, H], fast!)
        matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, ly.ffn_gate_inp->row_bytes(), H,
                    0, E, x, nullptr, nullptr, router_logits_.data());
        float max_l = *std::max_element(router_logits_.begin(), router_logits_.end());
        float sum_e = 0.0f;
        for (int e = 0; e < E; ++e) { router_logits_[e] = std::exp(router_logits_[e] - max_l); sum_e += router_logits_[e]; }
        for (int e = 0; e < E; ++e) router_logits_[e] /= sum_e;

        int top_e[16];
        float top_w[16];
        for (int k = 0; k < K; ++k) {
            int best = 0;
            float bv = -1.0f;
            for (int e = 0; e < E; ++e) {
                if (router_logits_[e] > bv) { bv = router_logits_[e]; best = e; }
            }
            top_e[k] = best;
            top_w[k] = bv;
            router_logits_[best] = -2.0f;
        }
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += top_w[k];
        float inv_ws = 1.0f / std::max(wsum, 1e-12f);
        for (int k = 0; k < K; ++k) top_w[k] *= inv_ws;
        int K_act = K;
        if (opts_.moe_drop_thresh > 0.0f) {
            const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
            while (K_act > k_min && top_w[K_act - 1] < opts_.moe_drop_thresh) --K_act;
            if (K_act < K) {
                float w2 = 0.0f;
                for (int k = 0; k < K_act; ++k) w2 += top_w[k];
                const float inv2 = 1.0f / std::max(w2, 1e-12f);
                for (int k = 0; k < K_act; ++k) top_w[k] *= inv2;
            }
        }
        prof_.router_ms += std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();

        // Quantize input x ONCE for all active experts + shared expert!
        quantize_q8_0(x, x_q8_.data(), H);
        if (ly.ffn_gate_exps->type == TensorType::Q2_0) prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), H);
        if (needs_q8k(ly.ffn_gate_exps->type)) quantize_q8_K(x, x_q8k_.data(), H);

        std::memset(out, 0, H * sizeof(float));
        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();

        auto tm0 = Clock::now();
        // Run all K_act active experts in parallel (ZERO malloc/free, ZERO inner barrier overhead!)
        pool_.parallel_steal(K_act, 1, [&](int k0, int k1) {
            for (int k = k0; k < k1; ++k) {
                auto & tg = exp_tg_[k];
                auto & tu = exp_tu_[k];
                auto & tmid = exp_tmid_[k];
                auto & mq8 = exp_mq8_[k];
                auto & mq8k = exp_mq8k_[k];
                auto & mpre = exp_mpre_[k];
                const int eid = top_e[k];
                const uint8_t * gp = ly.ffn_gate_exps->data + static_cast<size_t>(eid) * g_slice;
                const uint8_t * up = ly.ffn_up_exps->data   + static_cast<size_t>(eid) * u_slice;
                const uint8_t * dp = ly.ffn_down_exps->data + static_cast<size_t>(eid) * d_slice;

                if (ly.ffn_gate_exps->type == TensorType::Q2_0) {
                    matvec_q2_0_pre(gp, g_rs, H, 0, MI, x_pre64_.data(), tg.data());
                    matvec_q2_0_pre(up, u_rs, H, 0, MI, x_pre64_.data(), tu.data());
                } else {
                    matvec_rows(ly.ffn_gate_exps->type, gp, g_rs, H, 0, MI, x, x_q8_.data(), x_q8k_.data(), tg.data());
                    matvec_rows(ly.ffn_up_exps->type,   up, u_rs, H, 0, MI, x, x_q8_.data(), x_q8k_.data(), tu.data());
                }
#if defined(__aarch64__)
                for (int i = 0; i < MI; i += 4) {
                    vst1q_f32(tmid.data() + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(tg.data() + i)), vld1q_f32(tu.data() + i)));
                }
#else
                for (int i = 0; i < MI; ++i) tmid[i] = silu_f(tg[i]) * tu[i];
#endif

                float * ydst = exp_outs_.data() + static_cast<size_t>(k) * H;
                if (ly.ffn_down_exps->type == TensorType::Q2_0) {
                    quantize_q8_0(tmid.data(), mq8.data(), MI);
                    prepare_q8_0_64(mq8.data(), mpre.data(), MI);
                    matvec_q2_0_pre(dp, d_rs, MI, 0, H, mpre.data(), ydst);
                } else {
                    if (needs_q8k(ly.ffn_down_exps->type)) quantize_q8_K(tmid.data(), mq8k.data(), MI);
                    else quantize_q8_0(tmid.data(), mq8.data(), MI);
                    matvec_rows(ly.ffn_down_exps->type, dp, d_rs, MI, 0, H, tmid.data(), mq8.data(), mq8k.data(), ydst);
                }
            }
        });
        for (int k = 0; k < K_act; ++k) {
            const float wk = top_w[k];
            const float * y = exp_outs_.data() + static_cast<size_t>(k) * H;
            for (int i = 0; i < H; ++i) out[i] += y[i] * wk;
        }
        prof_.moe_gate_up_ms += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
        prof_.experts_used += K_act;
        prof_.experts_total += E;

        // Shared Expert (Q8_0, gated by sigmoid(dot(ffn_gate_inp_shexp, x))):
        // Reuse x_q8_ ALREADY quantized for MoE + fuse gate+up into 1 barrier!
        if (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp) {
            const int SI = cfg_.n_ff_shexp;
            float sh_g = 1.0f;
            if (ly.ffn_gate_inp_shexp) {
                const float * wg = reinterpret_cast<const float *>(ly.ffn_gate_inp_shexp->data);
                float d = 0.0f;
                for (int i = 0; i < H; ++i) d += wg[i] * x[i];
                sh_g = sigmoid_f(d);
            }
            if ((ly.ffn_gate_shexp->type == TensorType::Q8_0 || ly.ffn_gate_shexp->type == TensorType::Q4_0) &&
                ly.ffn_gate_shexp->type == ly.ffn_up_shexp->type) {
                prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), H);
                const TensorType st = ly.ffn_gate_shexp->type;
                const size_t rsg = ly.ffn_gate_shexp->row_bytes();
                const size_t rsu = ly.ffn_up_shexp->row_bytes();
                const PackedQ4Slot * psg = (st == TensorType::Q4_0) ? find_packed_q4(ly.ffn_gate_shexp) : nullptr;
                const PackedQ4Slot * psu = (st == TensorType::Q4_0) ? find_packed_q4(ly.ffn_up_shexp) : nullptr;
                auto sh_sub = [&](const TensorInfo * t, const PackedQ4Slot * ps, size_t rs, int r0, int r1, float * d) {
                    if (ps) {
                        matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                        return;
                    }
                    int r = r0;
                    if (st == TensorType::Q4_0) {
                        for (; r + 3 < r1; r += 4) {
                            const uint8_t * p = t->data + r * rs;
                            dot_q4_0_pre_4r(H, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                        }
                        for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(H, t->data + r * rs, x_q8_.data());
                    } else {
                        for (; r + 3 < r1; r += 4) {
                            const uint8_t * p = t->data + r * rs;
                            dot_q8_0_pre_4r(H, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                        }
                        for (; r < r1; ++r) d[r] = dot_q8_0_q8_0_1r(H, t->data + r * rs, x_q8_.data());
                    }
                };
                pool_.parallel_steal(2 * SI, 32, [&](int r0, int r1) {
                    if (r0 < SI) sh_sub(ly.ffn_gate_shexp, psg, rsg, r0, std::min(r1, SI), sh_gate_.data());
                    if (r1 > SI) sh_sub(ly.ffn_up_shexp, psu, rsu, std::max(0, r0 - SI), r1 - SI, sh_up_.data());
                });
            } else {
                matvec_parallel(*ly.ffn_gate_shexp, x, sh_gate_.data());
                matvec_parallel(*ly.ffn_up_shexp, x, sh_up_.data());
            }
            for (int i = 0; i < SI; ++i) sh_gate_[i] = silu_f(sh_gate_[i]) * sh_up_[i];
            matvec_parallel(*ly.ffn_down_shexp, sh_gate_.data(), sh_out_.data());
            for (int i = 0; i < H; ++i) out[i] += sh_out_[i] * sh_g;
        }
    }

    // Token-Sorted Grouped MoE Prefill (ARMv8.6 i8mm SMMLA on Q2_0 -> reads each expert ONCE for all routed tokens!)
    void run_moe_batch_grouped(const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        if (ly.ffn_gate_exps->type != TensorType::Q2_0 || ly.ffn_down_exps->type != TensorType::Q2_0) {
            for (int t = 0; t < B; ++t) run_moe_step(ly, cur_b + t * cfg_.n_embd, out_b + t * cfg_.n_embd);
            return;
        }

        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        std::memset(out_b, 0, static_cast<size_t>(B) * H * sizeof(float));

        // 1. Pre-quantize ALL B token inputs ONCE into PreQ8_0_64 + route all B tokens
        std::vector<PreQ8_0_64> all_pre(static_cast<size_t>(B) * (H / 64));
        std::vector<std::vector<std::pair<int, float>>> exp_buckets(E);
        std::vector<BlockQ8_0> q8_tmp(H / 32);
        std::vector<float> rlog(E);

        for (int t = 0; t < B; ++t) {
            const float * x = cur_b + t * H;
            quantize_q8_0(x, q8_tmp.data(), H);
            prepare_q8_0_64(q8_tmp.data(), all_pre.data() + static_cast<size_t>(t) * (H / 64), H);

            matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, ly.ffn_gate_inp->row_bytes(), H,
                        0, E, x, nullptr, nullptr, rlog.data());
            float mx = *std::max_element(rlog.begin(), rlog.end());
            float se = 0.0f;
            for (int e = 0; e < E; ++e) { rlog[e] = std::exp(rlog[e] - mx); se += rlog[e]; }
            for (int e = 0; e < E; ++e) rlog[e] /= se;

            int te[16]; float tw[16]; float ws = 0.0f;
            for (int k = 0; k < K; ++k) {
                int best = 0; float bv = -1.0f;
                for (int e = 0; e < E; ++e) if (rlog[e] > bv) { bv = rlog[e]; best = e; }
                te[k] = best; tw[k] = bv; ws += bv; rlog[best] = -2.0f;
            }
            for (int k = 0; k < K; ++k) exp_buckets[te[k]].emplace_back(t, tw[k] / std::max(ws, 1e-12f));
        }

        // 2. Collect active experts and execute Grouped i8mm SMMLA GEMM across active experts in parallel!
        std::vector<int> active_exps;
        for (int e = 0; e < E; ++e) if (!exp_buckets[e].empty()) active_exps.push_back(e);

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();

        // Per-active-expert output accumulation buffers to avoid lock contention
        std::vector<std::vector<float>> partial_out(active_exps.size());
        pool_.parallel_steal(static_cast<int>(active_exps.size()), 1, [&](int a0, int a1) {
            std::vector<BlockQ8_0> mq8(MI / 32 + 2);
            for (int ai = a0; ai < a1; ++ai) {
                const int eid = active_exps[ai];
                const auto & bkt = exp_buckets[eid];
                const int nb_tok = static_cast<int>(bkt.size());
                partial_out[ai].resize(static_cast<size_t>(nb_tok) * H);

                const uint8_t * gp = ly.ffn_gate_exps->data + static_cast<size_t>(eid) * g_slice;
                const uint8_t * up = ly.ffn_up_exps->data   + static_cast<size_t>(eid) * u_slice;
                const uint8_t * dp = ly.ffn_down_exps->data + static_cast<size_t>(eid) * d_slice;

                std::vector<const PreQ8_0_64 *> in_ptrs(nb_tok);
                std::vector<std::vector<float>> tg(nb_tok, std::vector<float>(MI));
                std::vector<std::vector<float>> tu(nb_tok, std::vector<float>(MI));
                std::vector<float *> g_dsts(nb_tok), u_dsts(nb_tok), y_dsts(nb_tok);
                std::vector<PreQ8_0_64> mid_pre(static_cast<size_t>(nb_tok) * (MI / 64));
                std::vector<const PreQ8_0_64 *> mid_ptrs(nb_tok);

                for (int i = 0; i < nb_tok; ++i) {
                    in_ptrs[i] = all_pre.data() + static_cast<size_t>(bkt[i].first) * (H / 64);
                    g_dsts[i] = tg[i].data();
                    u_dsts[i] = tu[i].data();
                    y_dsts[i] = partial_out[ai].data() + static_cast<size_t>(i) * H;
                    mid_ptrs[i] = mid_pre.data() + static_cast<size_t>(i) * (MI / 64);
                }

                // Batched Q2_0 x PreQ8_0_64 (ARMv8.6 i8mm SMMLA for 4 tokens at once!)
                matvec_q2_0_pre_batch(gp, g_rs, H, 0, MI, in_ptrs.data(), nb_tok, g_dsts.data());
                matvec_q2_0_pre_batch(up, u_rs, H, 0, MI, in_ptrs.data(), nb_tok, u_dsts.data());
                for (int i = 0; i < nb_tok; ++i) {
                    for (int m = 0; m < MI; ++m) tg[i][m] = silu_f(tg[i][m]) * tu[i][m];
                    quantize_q8_0(tg[i].data(), mq8.data(), MI);
                    prepare_q8_0_64(mq8.data(), mid_pre.data() + static_cast<size_t>(i) * (MI / 64), MI);
                }
                matvec_q2_0_pre_batch(dp, d_rs, MI, 0, H, mid_ptrs.data(), nb_tok, y_dsts.data());
            }
        });

        for (size_t ai = 0; ai < active_exps.size(); ++ai) {
            const auto & bkt = exp_buckets[active_exps[ai]];
            for (size_t i = 0; i < bkt.size(); ++i) {
                const int tok_i = bkt[i].first;
                const float w = bkt[i].second;
                const float * src = partial_out[ai].data() + i * H;
                float * dst = out_b + tok_i * H;
                for (int j = 0; j < H; ++j) dst[j] += src[j] * w;
            }
        }

        // Batched Shared Expert across all B tokens (Q8_0 i8mm SMMLA!)
        if (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp) {
            const int SI = cfg_.n_ff_shexp;
            std::vector<float> sg_b(static_cast<size_t>(B) * SI);
            std::vector<float> su_b(static_cast<size_t>(B) * SI);
            std::vector<float> so_b(static_cast<size_t>(B) * H);
            matvec_batch_parallel(*ly.ffn_gate_shexp, B, cur_b, H, sg_b.data(), SI);
            matvec_batch_parallel(*ly.ffn_up_shexp, B, cur_b, H, su_b.data(), SI);
            for (int i = 0; i < B * SI; ++i) sg_b[i] = silu_f(sg_b[i]) * su_b[i];
            matvec_batch_parallel(*ly.ffn_down_shexp, B, sg_b.data(), SI, so_b.data(), H);
            for (int t = 0; t < B; ++t) {
                float sh_g = 1.0f;
                if (ly.ffn_gate_inp_shexp) {
                    const float * wg = reinterpret_cast<const float *>(ly.ffn_gate_inp_shexp->data);
                    const float * x = cur_b + t * H;
                    float d = 0.0f;
                    for (int i = 0; i < H; ++i) d += wg[i] * x[i];
                    sh_g = sigmoid_f(d);
                }
                const float * so = so_b.data() + t * H;
                float * dst = out_b + t * H;
                for (int i = 0; i < H; ++i) dst[i] += so[i] * sh_g;
            }
        }
    }
};

} // namespace qc
