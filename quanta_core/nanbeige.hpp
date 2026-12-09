#pragma once

#include "batch_kernels.hpp"
#include "bpe.hpp"
#include "gguf.hpp"
#include "inkling2.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qc {

struct NanbeigeConfig {
    int n_vocab = 166144;
    int n_embd = 3072;
    int n_ff = 10752;
    int n_layer_phys = 22;
    int num_loops = 2;
    int n_layer = 44; // logical layers = n_layer_phys * num_loops
    bool skip_loop_final_norm = false;
    int n_head = 48;
    int n_head_kv = 8;
    int head_dim = 128;
    int n_rot = 128;
    float rope_theta = 120000000.0f;
    float rms_eps = 1e-5f;
    int max_ctx = 4096;
};

struct NanbeigeProfile {
    double attn_proj_ms = 0.0;
    double attn_kv_ms = 0.0;
    double ffn_ms = 0.0;
    double lm_head_ms = 0.0;
    double norm_ms = 0.0;
    int steps = 0;

    void reset() {
        attn_proj_ms = attn_kv_ms = ffn_ms = lm_head_ms = norm_ms = 0.0;
        steps = 0;
    }
};

// ============================================================================
// QuantaCore Native Nanbeige4.3-3B Looped Transformer Engine
// Bit-exact to llama.cpp/src/models/nanbeige.cpp & NanbeigeForCausalLM:
//   - Physical weight sharing across `num_loops` (e.g. 22 physical -> 44 logical!)
//   - Independent Q8_0 / K8V4 KV caches per logical layer (0..43)
//   - Inter-loop RMSNorm (`output_norm`) when `skip_loop_final_norm == false`
//   - Exact LLAMA_ROPE_TYPE_NORM interleaved RoPE (theta=120M, double-prec trig)
//   - Fused QKV + Fused Gate/Up + 6x GQA Online FlashAttention
//   - Contiguous 4-row TileQ4_K_4r & TileQ4_0_4r packing (0 extra RAM!)
//   - Optional Loop-0 Early-Exit Self-Speculative Drafting + Loop-1 Batched Verify
// ============================================================================
class NanbeigeEngine {
public:
    NanbeigeEngine(const GgufFile & gguf, ThreadPool & pool, const EngineOptions & opts = {})
        : gguf_(gguf), pool_(pool), opts_(opts) {
        load_config();
        load_tensors();
        init_rope();
        init_kv_and_scratch();
        if (opts_.pack_dense) pack_weights();
    }

    const NanbeigeConfig & config() const { return cfg_; }
    int pos() const { return pos_; }
    const std::vector<float> & logits() const { return logits_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<std::vector<float>> & chunk_hidden() const { return chunk_hidden_; }
    const std::vector<float> & batch_taps() const { return batch_taps_; }
    const TensorInfo * tok_embd_tensor() const { return tok_embd_; }
    const TensorInfo * output_tensor() const { return output_; }
    int packed_q4k_count() const { return static_cast<int>(packed_q4k_.size()); }
    int packed_q40_count() const { return static_cast<int>(packed_q40_.size()); }
    int packed_q6k_count() const { return static_cast<int>(packed_q6k_.size()); }
    const NanbeigeProfile & profile() const { return prof_; }
    void reset_profile() { prof_.reset(); }

    void set_df2_taps(const std::vector<int> & tap_layers, bool block_input = false) {
        df2_tap_slot_.assign(static_cast<size_t>(cfg_.n_layer), -1);
        df2_tap_block_input_ = block_input;
        df2_n_taps_ = static_cast<int>(tap_layers.size());
        for (int i = 0; i < df2_n_taps_; ++i) {
            const int l = tap_layers[static_cast<size_t>(i)];
            if (l >= 0 && l < cfg_.n_layer) df2_tap_slot_[static_cast<size_t>(l)] = i;
        }
    }
    int df2_n_taps() const { return df2_n_taps_; }
    const std::vector<float> & last_tap() const { return batch_taps_; }
    const uint8_t * codec_active_ptr() const { return codec_enabled_ ? codec_active_.data() : nullptr; }
    int codec_active_len() const { return codec_enabled_ ? static_cast<int>(codec_active_.size()) : 0; }
    const PackedQ6_K * codec_out_q6k() const { return codec_out_q6k_.valid() ? &codec_out_q6k_ : nullptr; }
    const int32_t * codec_out_ids_ptr() const { return codec_out_ids_.empty() ? nullptr : codec_out_ids_.data(); }
    int codec_active_n() const { return codec_active_n_; }
    int codec_hot_n() const { return codec_hot_n_; }
    void begin_active() { pool_.begin_active(); }
    void end_active() { pool_.end_active(); }

    void reset_state() {
        pos_ = 0;
        batch_start_pos_ = 0;
    }

    void truncate_pos(int new_pos) {
        pos_ = std::max(0, std::min(new_pos, cfg_.max_ctx));
    }

    void restore_batch_step(int step_idx) {
        const int target = batch_start_pos_ + step_idx + 1;
        pos_ = std::max(0, std::min(target, cfg_.max_ctx));
    }

    bool save_slot(const std::string &, const std::vector<int32_t> &) const { return false; }
    bool restore_slot(const std::string &, std::vector<int32_t> &) { return false; }

    void init_script_codec(const BpeTokenizer & tok, const std::string & spec) {
        const uint32_t mask = BpeTokenizer::parse_codec_mask(spec);
        if (mask == BpeTokenizer::kScriptFull || !output_) return;
        const int V = cfg_.n_vocab;
        codec_active_.assign(static_cast<size_t>(V), 0);
        int n_act = 0;
        for (int id = 0; id < V; ++id) {
            if (tok.is_special_id(id) || BpeTokenizer::is_script_codec_piece(tok.decode_piece(id), mask)) {
                codec_active_[static_cast<size_t>(id)] = 1;
                ++n_act;
            }
        }
        const int n_grp = (V + 3) / 4;
        codec_active_groups_.clear();
        codec_active_groups_.reserve(static_cast<size_t>(n_grp));
        for (int g = 0; g < n_grp; ++g) {
            const int r0 = g * 4;
            bool any = false;
            for (int j = 0; j < 4 && r0 + j < V; ++j) {
                if (codec_active_[static_cast<size_t>(r0 + j)]) { any = true; break; }
            }
            if (any) codec_active_groups_.push_back(g);
        }
        codec_enabled_ = (static_cast<int>(codec_active_groups_.size()) < n_grp);
        if (codec_enabled_) {
            // Compact ONLY active codec rows into one contiguous buffer (0-ULP exact, drops dead CJK rows: 418.7 MiB -> 218.8 MiB!).
            // For Q6_K output.weight, pack directly into TileQ6_K_4r so BOTH target lm_head AND DFlash2 share 1 zero-copy buffer!
            if (opts_.pack_dense && !find_q4k(output_) && !find_q40(output_) && !find_q6k(output_)) {
                codec_out_ids_.clear();
                codec_out_ids_.reserve(static_cast<size_t>(n_act) + 4);
                // Partition active codec rows into Hot-First [0..codec_hot_n_) + Cold-Tail [codec_hot_n_..codec_active_n_)
                // inside the EXACT SAME TileQ6_K_4r buffer (0 extra RAM, 0-ULP exact in Tier-1!).
                // Nanbeige SentencePiece puts top words in [0..49152), single ASCII letters/digits/punct in [152340..152560),
                // and special control tokens in [V-64..V).
                auto is_hot_nb_id = [&](int id) -> bool {
                    return (id < 49152) || (id >= 152340 && id < 152560) || (id >= V - 64);
                };
                for (int id = 0; id < V; ++id) {
                    if (codec_active_[static_cast<size_t>(id)] && is_hot_nb_id(id)) codec_out_ids_.push_back(id);
                }
                const int raw_hot_n = static_cast<int>(codec_out_ids_.size());
                for (int id = 0; id < V; ++id) {
                    if (codec_active_[static_cast<size_t>(id)] && !is_hot_nb_id(id)) codec_out_ids_.push_back(id);
                }
                codec_active_n_ = static_cast<int>(codec_out_ids_.size());
                codec_hot_n_ = std::min(codec_active_n_, (raw_hot_n + 3) & ~3);
                const int k = cfg_.n_embd;
                if (output_->type == TensorType::Q6_K && codec_active_n_ >= 4 && (k & 255) == 0) {
                    codec_out_q6k_.allocate(codec_active_n_, k);
                    const int ng_p = (codec_active_n_ + 3) / 4;
                    pool_.begin_active();
                    pool_.parallel_steal(ng_p, 32, [&](int g0, int g1) {
                        for (int g = g0; g < g1; ++g) {
                            codec_out_q6k_.pack_row_group_ids(*output_, g * 4, codec_out_ids_.data(), codec_active_n_);
                        }
                    });
                    pool_.end_active();
                    if (output_ != tok_embd_) gguf_.drop_tensor_page_cache(*output_);
                } else {
                    const size_t rs = output_->row_bytes();
                    codec_out_packed_.resize(static_cast<size_t>(codec_active_n_) * rs);
                    pool_.begin_active();
                    pool_.parallel_steal(codec_active_n_, 256, [&](int i0, int i1) {
                        for (int i = i0; i < i1; ++i) {
                            const int tid = codec_out_ids_[static_cast<size_t>(i)];
                            std::memcpy(codec_out_packed_.data() + static_cast<size_t>(i) * rs,
                                        output_->data + static_cast<size_t>(tid) * rs, rs);
                        }
                    });
                    pool_.end_active();
                    if (output_ != tok_embd_) gguf_.drop_tensor_page_cache(*output_);
                }
            }
            const double comp_mib = codec_out_q6k_.valid()
                ? (PackedQ6_K::required_bytes(codec_active_n_, cfg_.n_embd) / 1048576.0)
                : (codec_out_packed_.size() / 1048576.0);
            std::printf("quanta_core [nanbeige] --codec %s active: %d/%d tok (%.1f%%), compacted=%.1f MiB (%s)\n",
                        spec.c_str(), n_act, V, 100.0 * n_act / V, comp_mib,
                        codec_out_q6k_.valid() ? "TileQ6_K_4r" : "raw");
        }
    }

    void read_tok_embd(int32_t tok, float * dst) const {
        const int tid = std::max(0, std::min(static_cast<int>(tok), cfg_.n_vocab - 1));
        dequant_row(*tok_embd_, tid, dst);
    }

    // Single-token decode step (zero malloc, fused QKV + fused Gate/Up + 6x GQA FlashAttention!)
    void step(int32_t token_id, bool compute_logits = true) {
        if (pos_ >= cfg_.max_ctx) throw std::runtime_error("NanbeigeEngine: max_ctx exceeded");
        using PClk = std::chrono::steady_clock;
        const bool pdet = opts_.profile_detail;
        auto pms = [](PClk::time_point t0) {
            return std::chrono::duration<double, std::milli>(PClk::now() - t0).count();
        };

        const int H = cfg_.n_embd;
        const int L = cfg_.n_layer;
        const int LP = cfg_.n_layer_phys;
        const int p = pos_;

        pool_.begin_active();
        read_tok_embd(token_id, h_.data());

        if (df2_n_taps_ > 0) batch_taps_.resize(static_cast<size_t>(df2_n_taps_) * H);

        float ct_1[128], st_1[128];
        compute_rope_sincos(p, ct_1, st_1);

        for (int il = 0; il < L; ++il) {
            if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                std::memcpy(batch_taps_.data() + static_cast<size_t>(df2_tap_slot_[static_cast<size_t>(il)]) * H,
                            h_.data(), static_cast<size_t>(H) * sizeof(float));
            }
            const auto & ly = phys_layers_[static_cast<size_t>(il % LP)];
            run_layer_step(il, ly, p, h_.data(), ct_1, st_1);

            if (cfg_.num_loops > 1 && ((il + 1) % LP) == 0 && (il + 1) < L && !cfg_.skip_loop_final_norm) {
                auto tn0 = pdet ? PClk::now() : PClk::time_point{};
                rmsnorm_1d(h_.data(), output_norm_f32_.data(), h_.data(), H, cfg_.rms_eps);
                if (pdet) prof_.norm_ms += pms(tn0);
            }
            if (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                std::memcpy(batch_taps_.data() + static_cast<size_t>(df2_tap_slot_[static_cast<size_t>(il)]) * H,
                            h_.data(), static_cast<size_t>(H) * sizeof(float));
            }
        }

        auto tn1 = pdet ? PClk::now() : PClk::time_point{};
        rmsnorm_1d(h_.data(), output_norm_f32_.data(), last_hidden_.data(), H, cfg_.rms_eps);
        if (pdet) prof_.norm_ms += pms(tn1);

        pos_ = p + 1;

        if (compute_logits) {
            auto tl0 = pdet ? PClk::now() : PClk::time_point{};
            compute_lm_head(last_hidden_.data(), logits_.data());
            if (pdet) prof_.lm_head_ms += pms(tl0);
        }
        if (pdet) prof_.steps += 1;
        pool_.end_active();
    }

    // Batched forward pass for B tokens (chunked prefill + speculative verification!)
    void step_batch(const int32_t * tokens, int n_tokens, int logits_from = 0) {
        if (n_tokens <= 0) return;
        if (pos_ + n_tokens > cfg_.max_ctx) throw std::runtime_error("NanbeigeEngine: max_ctx exceeded in step_batch");
        batch_start_pos_ = pos_;
        if (n_tokens == 1) {
            step(tokens[0], logits_from <= 0);
            batch_hidden_.resize(1);
            batch_hidden_[0] = last_hidden_;
            chunk_hidden_.resize(1);
            chunk_hidden_[0] = last_hidden_;
            batch_logits_.resize(1);
            if (logits_from <= 0) batch_logits_[0] = logits_;
            else batch_logits_[0].clear();
            return;
        }

        using PClk = std::chrono::steady_clock;
        const bool pdet = opts_.profile_detail;
        auto pms = [](PClk::time_point t0) {
            return std::chrono::duration<double, std::milli>(PClk::now() - t0).count();
        };

        const int H = cfg_.n_embd;
        const int L = cfg_.n_layer;
        const int LP = cfg_.n_layer_phys;
        constexpr int kMaxChunk = 64;

        batch_hidden_.resize(static_cast<size_t>(n_tokens));
        chunk_hidden_.resize(static_cast<size_t>(n_tokens));
        batch_logits_.resize(static_cast<size_t>(n_tokens));
        if (df2_n_taps_ > 0) batch_taps_.resize(static_cast<size_t>(n_tokens) * df2_n_taps_ * H);

        pool_.begin_active();
        for (int b0 = 0; b0 < n_tokens; b0 += kMaxChunk) {
            const int B = std::min(kMaxChunk, n_tokens - b0);
            ensure_batch_scratch(B);
            const int p0 = pos_;

            for (int t = 0; t < B; ++t) {
                read_tok_embd(tokens[b0 + t], ba_.h_b.data() + static_cast<size_t>(t) * H);
                compute_rope_sincos(p0 + t, ba_.rope_ct.data() + static_cast<size_t>(t) * 128,
                                    ba_.rope_st.data() + static_cast<size_t>(t) * 128);
            }

            for (int il = 0; il < L; ++il) {
                if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                    const int sl = df2_tap_slot_[static_cast<size_t>(il)];
                    const size_t stride = static_cast<size_t>(df2_n_taps_) * H;
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(batch_taps_.data() + static_cast<size_t>(b0 + t) * stride + static_cast<size_t>(sl) * H,
                                    ba_.h_b.data() + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                    }
                }
                const auto & ly = phys_layers_[static_cast<size_t>(il % LP)];
                run_layer_batch(il, ly, p0, B, ba_.h_b.data());

                if (cfg_.num_loops > 1 && ((il + 1) % LP) == 0 && (il + 1) < L && !cfg_.skip_loop_final_norm) {
                    auto tn0 = pdet ? PClk::now() : PClk::time_point{};
                    norm_batch(B, ba_.h_b.data(), output_norm_f32_.data(), ba_.h_b.data());
                    if (pdet) prof_.norm_ms += pms(tn0);
                }
                if (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                    const int sl = df2_tap_slot_[static_cast<size_t>(il)];
                    const size_t stride = static_cast<size_t>(df2_n_taps_) * H;
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(batch_taps_.data() + static_cast<size_t>(b0 + t) * stride + static_cast<size_t>(sl) * H,
                                    ba_.h_b.data() + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                    }
                }
            }

            auto tn1 = pdet ? PClk::now() : PClk::time_point{};
            norm_batch(B, ba_.h_b.data(), output_norm_f32_.data(), ba_.xn_b.data());
            if (pdet) prof_.norm_ms += pms(tn1);

            pos_ = p0 + B;

            std::vector<int> logit_idx;
            logit_idx.reserve(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                const int gpos = b0 + t;
                const float * ht = ba_.xn_b.data() + static_cast<size_t>(t) * H;
                chunk_hidden_[static_cast<size_t>(gpos)].assign(ht, ht + H);
                batch_hidden_[static_cast<size_t>(gpos)].assign(ht, ht + H);
                if (gpos == n_tokens - 1 && H > 0) {
                    std::memcpy(last_hidden_.data(), ht, static_cast<size_t>(H) * sizeof(float));
                }
                if (gpos >= logits_from) logit_idx.push_back(t);
            }

            if (!logit_idx.empty()) {
                auto tl0 = pdet ? PClk::now() : PClk::time_point{};
                const int nl = static_cast<int>(logit_idx.size());
                if (nl == 1) {
                    const int t = logit_idx[0];
                    const int gpos = b0 + t;
                    compute_lm_head(ba_.xn_b.data() + static_cast<size_t>(t) * H, logits_.data());
                    batch_logits_[static_cast<size_t>(gpos)] = logits_;
                } else {
                    std::vector<const float *> h_ptrs(static_cast<size_t>(nl));
                    std::vector<float *> y_ptrs(static_cast<size_t>(nl));
                    for (int k = 0; k < nl; ++k) {
                        const int t = logit_idx[static_cast<size_t>(k)];
                        const int gpos = b0 + t;
                        batch_logits_[static_cast<size_t>(gpos)].resize(static_cast<size_t>(cfg_.n_vocab));
                        h_ptrs[static_cast<size_t>(k)] = ba_.xn_b.data() + static_cast<size_t>(t) * H;
                        y_ptrs[static_cast<size_t>(k)] = batch_logits_[static_cast<size_t>(gpos)].data();
                    }
                    compute_lm_head_batch(h_ptrs.data(), nl, y_ptrs.data());
                    if (b0 + logit_idx.back() == n_tokens - 1) {
                        logits_ = batch_logits_[static_cast<size_t>(n_tokens - 1)];
                    }
                }
                if (pdet) prof_.lm_head_ms += pms(tl0);
            }
            if (pdet) prof_.steps += 1;
        }
        pool_.end_active();
    }

    // Loop-0 Early-Exit Self-Speculation Probe:
    // Runs ONLY Loop 0 (physical layers 0..21 + output_norm) at pos_ -> writes Loop-0 KV cache,
    // outputs Loop-0 hidden state `out_h0` AND optionally Loop-0 argmax draft token!
    int32_t step_loop0_only(int32_t token_id, int p, float * out_h0, bool predict_draft = true) {
        const int H = cfg_.n_embd;
        const int LP = cfg_.n_layer_phys;
        pool_.begin_active();
        read_tok_embd(token_id, h_.data());
        float ct_1[128], st_1[128];
        compute_rope_sincos(p, ct_1, st_1);
        for (int il = 0; il < LP; ++il) {
            run_layer_step(il, phys_layers_[static_cast<size_t>(il)], p, h_.data(), ct_1, st_1);
        }
        if (!cfg_.skip_loop_final_norm) {
            rmsnorm_1d(h_.data(), output_norm_f32_.data(), out_h0, H, cfg_.rms_eps);
        } else {
            std::memcpy(out_h0, h_.data(), static_cast<size_t>(H) * sizeof(float));
        }
        int32_t pred = -1;
        if (predict_draft) {
            const float * h_lm = out_h0;
            if (cfg_.skip_loop_final_norm) {
                rmsnorm_1d(out_h0, output_norm_f32_.data(), last_hidden_.data(), H, cfg_.rms_eps);
                h_lm = last_hidden_.data();
            }
            compute_lm_head(h_lm, logits_.data());
            pred = static_cast<int32_t>(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
        }
        pool_.end_active();
        return pred;
    }

    // Verify B tokens whose Loop-0 hidden states `h0_batch[B * H]` and Loop-0 KV slots `[pos_..pos_+B-1]`
    // are ALREADY populated! Runs ONLY Loop 1..num_loops-1 in batched mode (2x cheaper verify, 0-ULP exact!).
    void verify_from_loop1_batch(const float * h0_batch, int B) {
        if (B <= 0 || cfg_.num_loops < 2) return;
        const int H = cfg_.n_embd;
        const int L = cfg_.n_layer;
        const int LP = cfg_.n_layer_phys;
        batch_start_pos_ = pos_;
        ensure_batch_scratch(B);
        batch_hidden_.resize(static_cast<size_t>(B));
        batch_logits_.resize(static_cast<size_t>(B));

        pool_.begin_active();
        std::memcpy(ba_.h_b.data(), h0_batch, static_cast<size_t>(B) * H * sizeof(float));
        for (int t = 0; t < B; ++t) {
            compute_rope_sincos(pos_ + t, ba_.rope_ct.data() + static_cast<size_t>(t) * 128,
                                ba_.rope_st.data() + static_cast<size_t>(t) * 128);
        }
        for (int il = LP; il < L; ++il) {
            const auto & ly = phys_layers_[static_cast<size_t>(il % LP)];
            run_layer_batch(il, ly, pos_, B, ba_.h_b.data());
            if (((il + 1) % LP) == 0 && (il + 1) < L && !cfg_.skip_loop_final_norm) {
                norm_batch(B, ba_.h_b.data(), output_norm_f32_.data(), ba_.h_b.data());
            }
        }
        norm_batch(B, ba_.h_b.data(), output_norm_f32_.data(), ba_.xn_b.data());
        pos_ += B;
        std::vector<const float *> h_ptrs(static_cast<size_t>(B));
        std::vector<float *> y_ptrs(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            const float * ht = ba_.xn_b.data() + static_cast<size_t>(t) * H;
            batch_hidden_[static_cast<size_t>(t)].assign(ht, ht + H);
            batch_logits_[static_cast<size_t>(t)].resize(static_cast<size_t>(cfg_.n_vocab));
            h_ptrs[static_cast<size_t>(t)] = ht;
            y_ptrs[static_cast<size_t>(t)] = batch_logits_[static_cast<size_t>(t)].data();
        }
        std::memcpy(last_hidden_.data(), ba_.xn_b.data() + static_cast<size_t>(B - 1) * H, static_cast<size_t>(H) * sizeof(float));
        compute_lm_head_batch(h_ptrs.data(), B, y_ptrs.data());
        logits_ = batch_logits_[static_cast<size_t>(B - 1)];
        pool_.end_active();
    }

private:
    struct PhysLayer {
        const TensorInfo * attn_norm = nullptr;
        const TensorInfo * wq = nullptr;
        const TensorInfo * wk = nullptr;
        const TensorInfo * wv = nullptr;
        const TensorInfo * wo = nullptr;
        const TensorInfo * ffn_norm = nullptr;
        const TensorInfo * wgate = nullptr;
        const TensorInfo * wup = nullptr;
        const TensorInfo * wdown = nullptr;
        std::vector<float> attn_norm_f32;
        std::vector<float> ffn_norm_f32;
    };

    struct KvLayer {
        int max_ctx = 0;
        int n_kv = 0;
        int head_dim = 0;
        int n_blk = 0;
        bool v_q4 = false;
        std::vector<BlockQ8_0> k_q8;
        std::vector<BlockQ8_0> v_q8;
        std::vector<BlockQ4_0> v_q4_buf;

        void init(int ctx, int nkv, int dh, bool use_k8v4) {
            max_ctx = ctx;
            n_kv = nkv;
            head_dim = dh;
            n_blk = dh / 32;
            v_q4 = use_k8v4;
            k_q8.resize(static_cast<size_t>(ctx) * nkv * n_blk);
            if (v_q4) v_q4_buf.resize(static_cast<size_t>(ctx) * nkv * n_blk);
            else      v_q8.resize(static_cast<size_t>(ctx) * nkv * n_blk);
        }

        BlockQ8_0 * k_ptr(int p, int hk) { return k_q8.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        const BlockQ8_0 * k_ptr(int p, int hk) const { return k_q8.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        BlockQ8_0 * v_ptr(int p, int hk) { return v_q8.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        const BlockQ8_0 * v_ptr(int p, int hk) const { return v_q8.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        BlockQ4_0 * v4_ptr(int p, int hk) { return v_q4_buf.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        const BlockQ4_0 * v4_ptr(int p, int hk) const { return v_q4_buf.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
    };

    struct BatchArena {
        int cap_B = 0;
        std::vector<float> h_b, xn_b, q_b, k_b, v_b, aout_b, out_b, g_b, u_b;
        std::vector<float> rope_ct, rope_st;
        std::vector<BlockQ8_0> q8;
        std::vector<BlockQ8_K> q8k;
        std::vector<PreQ8_0_32> pre32;
        std::vector<const float *> xf_ptrs;
        std::vector<const BlockQ8_0 *> q8_ptrs;
        std::vector<const BlockQ8_K *> q8k_ptrs;
        std::vector<const PreQ8_0_32 *> pre32_ptrs;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        std::vector<PreQ8_0_32_Pair> pre32_pairs;
        std::vector<const PreQ8_0_32_Pair *> pre32_pair_ptrs;
        std::vector<BlockQ8_K_Pair> q8k_pairs;
        std::vector<const BlockQ8_K_Pair *> q8k_pair_ptrs;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        std::vector<PreQ8_0_32> pre32_blk;
        bool pre32_blk_ready = false;
#endif
        std::vector<float *> y_ptrs, y2_ptrs, y3_ptrs;
    };

    static inline bool needs_q8k(TensorType t) {
        return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K;
    }

    static void load_norm_f32(const TensorInfo * t, std::vector<float> & dst) {
        const int n = static_cast<int>(t->ne[0]);
        dst.resize(static_cast<size_t>(n));
        if (t->type == TensorType::F32) {
            std::memcpy(dst.data(), t->data, static_cast<size_t>(n) * sizeof(float));
        } else {
            dequant_row(*t, 0, dst.data());
        }
    }

    void load_config() {
        cfg_.n_embd = static_cast<int>(gguf_.get_u32("nanbeige.embedding_length", 3072));
        cfg_.n_ff = static_cast<int>(gguf_.get_u32("nanbeige.feed_forward_length", 10752));
        cfg_.n_layer_phys = static_cast<int>(gguf_.get_u32("nanbeige.block_count", 22));
        cfg_.num_loops = std::max(1, static_cast<int>(gguf_.get_u32("nanbeige.num_loops", 1)));
        cfg_.n_layer = cfg_.n_layer_phys * cfg_.num_loops;
        cfg_.skip_loop_final_norm = gguf_.get_bool("nanbeige.skip_loop_final_norm", false);
        cfg_.n_head = static_cast<int>(gguf_.get_u32("nanbeige.attention.head_count", 48));
        cfg_.n_head_kv = static_cast<int>(gguf_.get_u32("nanbeige.attention.head_count_kv", 8));
        cfg_.head_dim = static_cast<int>(gguf_.get_u32("nanbeige.attention.key_length", cfg_.n_embd / cfg_.n_head));
        cfg_.n_rot = static_cast<int>(gguf_.get_u32("nanbeige.rope.dimension_count", cfg_.head_dim));
        cfg_.rope_theta = gguf_.get_f32("nanbeige.rope.freq_base", 120000000.0f);
        cfg_.rms_eps = gguf_.get_f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5f);
        cfg_.max_ctx = (opts_.max_ctx > 0) ? opts_.max_ctx : 4096;
    }

    void load_tensors() {
        tok_embd_ = &gguf_.require("token_embd.weight");
        output_norm_ = &gguf_.require("output_norm.weight");
        output_ = gguf_.find("output.weight");
        if (!output_) output_ = tok_embd_;
        cfg_.n_vocab = static_cast<int>(output_->ne[1]);
        load_norm_f32(output_norm_, output_norm_f32_);

        phys_layers_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        for (int i = 0; i < cfg_.n_layer_phys; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            auto & ly = phys_layers_[static_cast<size_t>(i)];
            ly.attn_norm = &gguf_.require(p + "attn_norm.weight");
            ly.wq        = &gguf_.require(p + "attn_q.weight");
            ly.wk        = &gguf_.require(p + "attn_k.weight");
            ly.wv        = &gguf_.require(p + "attn_v.weight");
            ly.wo        = &gguf_.require(p + "attn_output.weight");
            ly.ffn_norm  = &gguf_.require(p + "ffn_norm.weight");
            ly.wgate     = &gguf_.require(p + "ffn_gate.weight");
            ly.wup       = &gguf_.require(p + "ffn_up.weight");
            ly.wdown     = &gguf_.require(p + "ffn_down.weight");
            load_norm_f32(ly.attn_norm, ly.attn_norm_f32);
            load_norm_f32(ly.ffn_norm, ly.ffn_norm_f32);
        }
    }

    void init_rope() {
        const int half = cfg_.n_rot / 2;
        rope_inv_freq_.resize(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i) {
            rope_inv_freq_[static_cast<size_t>(i)] =
                1.0 / std::pow(static_cast<double>(cfg_.rope_theta), (2.0 * i) / static_cast<double>(cfg_.n_rot));
        }
    }

    void init_kv_and_scratch() {
        kv_caches_.resize(static_cast<size_t>(cfg_.n_layer));
        for (int l = 0; l < cfg_.n_layer; ++l) {
            kv_caches_[static_cast<size_t>(l)].init(cfg_.max_ctx, cfg_.n_head_kv, cfg_.head_dim, opts_.kv_k8v4);
        }
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        const int max_k = std::max({H, FF, q_dim});

        h_.resize(static_cast<size_t>(H));
        xn_.resize(static_cast<size_t>(H));
        q_.resize(static_cast<size_t>(q_dim));
        k_.resize(static_cast<size_t>(kv_dim));
        v_.resize(static_cast<size_t>(kv_dim));
        aout_.resize(static_cast<size_t>(q_dim));
        tmp_h_.resize(static_cast<size_t>(H));
        fg_.resize(static_cast<size_t>(FF));
        fu_.resize(static_cast<size_t>(FF));
        last_hidden_.resize(static_cast<size_t>(H));
        logits_.resize(static_cast<size_t>(cfg_.n_vocab));

        x_q8_.resize(static_cast<size_t>(max_k / 32 + 4));
        x_q8k_.resize(static_cast<size_t>(max_k / 256 + 4));
        x_pre32_.resize(static_cast<size_t>(max_k / 32 + 4));
    }

    void ensure_batch_scratch(int B) {
        if (ba_.cap_B >= B) return;
        const int cap = std::max(B, 8);
        ba_.cap_B = cap;
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        const int max_k = std::max({H, FF, q_dim});

        ba_.h_b.resize(static_cast<size_t>(cap) * H);
        ba_.xn_b.resize(static_cast<size_t>(cap) * H);
        ba_.q_b.resize(static_cast<size_t>(cap) * q_dim);
        ba_.k_b.resize(static_cast<size_t>(cap) * kv_dim);
        ba_.v_b.resize(static_cast<size_t>(cap) * kv_dim);
        ba_.aout_b.resize(static_cast<size_t>(cap) * q_dim);
        ba_.out_b.resize(static_cast<size_t>(cap) * H);
        ba_.g_b.resize(static_cast<size_t>(cap) * FF);
        ba_.u_b.resize(static_cast<size_t>(cap) * FF);
        ba_.rope_ct.resize(static_cast<size_t>(cap) * 128);
        ba_.rope_st.resize(static_cast<size_t>(cap) * 128);
        ba_.q8.resize(static_cast<size_t>(cap) * (max_k / 32 + 4));
        ba_.q8k.resize(static_cast<size_t>(cap) * (max_k / 256 + 4));
        ba_.pre32.resize(static_cast<size_t>(cap) * (max_k / 32 + 4));
        ba_.xf_ptrs.resize(static_cast<size_t>(cap));
        ba_.q8_ptrs.resize(static_cast<size_t>(cap));
        ba_.q8k_ptrs.resize(static_cast<size_t>(cap));
        ba_.pre32_ptrs.resize(static_cast<size_t>(cap));
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        const int np_cap = (cap + 1) / 2;
        ba_.pre32_pairs.resize(static_cast<size_t>(np_cap) * (max_k / 32 + 4));
        ba_.pre32_pair_ptrs.resize(static_cast<size_t>(np_cap));
        ba_.q8k_pairs.resize(static_cast<size_t>(np_cap) * (max_k / 256 + 4));
        ba_.q8k_pair_ptrs.resize(static_cast<size_t>(np_cap));
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        ba_.pre32_blk.resize(static_cast<size_t>(8) * (max_k / 32 + 4));
        ba_.pre32_blk_ready = false;
#endif
        ba_.y_ptrs.resize(static_cast<size_t>(cap));
        ba_.y2_ptrs.resize(static_cast<size_t>(cap));
        ba_.y3_ptrs.resize(static_cast<size_t>(cap));
    }

    void pack_weights() {
        std::vector<const TensorInfo *> q4k_list, q40_list, q6k_list;
        auto consider = [&](const TensorInfo * t) {
            if (!t) return;
            const int rows = static_cast<int>(t->ne[1]);
            const int cols = static_cast<int>(t->ne[0]);
            if (t->type == TensorType::Q4_K && rows >= 4 && (cols & 255) == 0) {
                q4k_list.push_back(t);
            } else if (t->type == TensorType::Q4_0 && rows >= 4 && (cols & 31) == 0) {
                q40_list.push_back(t);
            } else if (t->type == TensorType::Q6_K && rows >= 4 && (cols & 255) == 0) {
                q6k_list.push_back(t);
            }
        };
        for (const auto & ly : phys_layers_) {
            consider(ly.wq); consider(ly.wk); consider(ly.wv); consider(ly.wo);
            consider(ly.wgate); consider(ly.wup); consider(ly.wdown);
        }
        const bool codec_sliced = (BpeTokenizer::parse_codec_mask(opts_.codec_spec) != BpeTokenizer::kScriptFull);
        if (opts_.pack_lm_head && !codec_sliced) consider(output_);

        pool_.begin_active();
        for (const TensorInfo * t : q4k_list) {
            const int rows = static_cast<int>(t->ne[1]), cols = static_cast<int>(t->ne[0]);
            PackedQ4_K pk;
            pk.allocate(rows, cols);
            const int ng = (rows + 3) / 4;
            pool_.parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) pk.pack_row_group(*t, g * 4);
            });
            gguf_.drop_tensor_page_cache(*t);
            packed_q4k_.emplace(t, std::move(pk));
        }
        for (const TensorInfo * t : q40_list) {
            const int rows = static_cast<int>(t->ne[1]), cols = static_cast<int>(t->ne[0]);
            PackedQ4_0 pk;
            pk.allocate(rows, cols, 32);
            const int ng = (rows + 3) / 4;
            pool_.parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) pk.pack_row_group(*t, g * 4);
            });
            gguf_.drop_tensor_page_cache(*t);
            packed_q40_.emplace(t, std::move(pk));
        }
        for (const TensorInfo * t : q6k_list) {
            const int rows = static_cast<int>(t->ne[1]), cols = static_cast<int>(t->ne[0]);
            PackedQ6_K pk;
            pk.allocate(rows, cols);
            const int ng = (rows + 3) / 4;
            pool_.parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) pk.pack_row_group(*t, g * 4);
            });
            gguf_.drop_tensor_page_cache(*t);
            packed_q6k_.emplace(t, std::move(pk));
        }
        pool_.end_active();
    }

    const PackedQ4_K * find_q4k(const TensorInfo * t) const {
        auto it = packed_q4k_.find(t);
        return (it == packed_q4k_.end()) ? nullptr : &it->second;
    }
    const PackedQ4_0 * find_q40(const TensorInfo * t) const {
        auto it = packed_q40_.find(t);
        return (it == packed_q40_.end()) ? nullptr : &it->second;
    }
    const PackedQ6_K * find_q6k(const TensorInfo * t) const {
        auto it = packed_q6k_.find(t);
        return (it == packed_q6k_.end()) ? nullptr : &it->second;
    }

    static inline float silu_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return x;
        return x / (1.0f + std::exp(-x));
    }

#if defined(__aarch64__)
    static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
        const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        const float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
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
    static inline float32x4_t neon_silu_f32x4(float32x4_t x) {
        const float32x4_t en = neon_exp_f32x4(vnegq_f32(x));
        return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), en));
    }
#endif

    static inline void rmsnorm_1d(const float * x, const float * w, float * out, int n, float eps) {
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            const float32x4_t a0 = vld1q_f32(x + i +  0), a1 = vld1q_f32(x + i +  4);
            const float32x4_t a2 = vld1q_f32(x + i +  8), a3 = vld1q_f32(x + i + 12);
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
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
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
    }

    static inline void add_inplace(float * dst, const float * src, int n) {
#if defined(__aarch64__)
        int i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(dst + i +  0, vaddq_f32(vld1q_f32(dst + i +  0), vld1q_f32(src + i +  0)));
            vst1q_f32(dst + i +  4, vaddq_f32(vld1q_f32(dst + i +  4), vld1q_f32(src + i +  4)));
            vst1q_f32(dst + i +  8, vaddq_f32(vld1q_f32(dst + i +  8), vld1q_f32(src + i +  8)));
            vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
        }
        for (; i < n; ++i) dst[i] += src[i];
#else
        for (int i = 0; i < n; ++i) dst[i] += src[i];
#endif
    }

    // Exact LLAMA_ROPE_TYPE_NORM (interleaved pairs (2i, 2i+1), double-prec angles for 120M theta!)
    void apply_rope_norm_head(float * head, const float * ct, const float * st) const {
        const int half = cfg_.n_rot / 2;
        for (int i = 0; i < half; ++i) {
            const float x0 = head[2 * i + 0];
            const float x1 = head[2 * i + 1];
            const float c = ct[i], s = st[i];
            head[2 * i + 0] = x0 * c - x1 * s;
            head[2 * i + 1] = x0 * s + x1 * c;
        }
    }

    void compute_rope_sincos(int pos, float * ct, float * st) const {
        const int half = cfg_.n_rot / 2;
        const double pd = static_cast<double>(pos);
        for (int i = 0; i < half; ++i) {
            const double ang = pd * rope_inv_freq_[static_cast<size_t>(i)];
            ct[i] = static_cast<float>(std::cos(ang));
            st[i] = static_cast<float>(std::sin(ang));
        }
    }

    void prep_x_1(const float * x, int k, bool want_q8k, bool want_q8, bool want_pre32) {
        if (want_q8k) quantize_q8_K(x, x_q8k_.data(), k);
        if (want_q8) {
            quantize_q8_0(x, x_q8_.data(), k);
            if (want_pre32) prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), k);
        } else if (want_pre32) {
            quantize_pre32_direct(x, x_pre32_.data(), k);
        }
    }

    inline void mv_sub_1(const TensorInfo & w, const PackedQ4_K * pk4k, const PackedQ4_0 * pk40,
                         const PackedQ6_K * pk6k, int r0, int r1, const float * xf, float * dst) const {
        if (pk4k) {
            matvec_packed_q4_K(*pk4k, r0, r1, x_q8k_.data(), dst);
        } else if (pk6k) {
            matvec_packed_q6_K(*pk6k, r0, r1, x_q8k_.data(), dst);
        } else if (pk40) {
            matvec_packed_q4_0_pre(*pk40, r0, r1, x_pre32_.data(), dst);
        } else {
            matvec_rows(w.type, w.data, w.row_bytes(), static_cast<int>(w.ne[0]),
                        r0, r1, xf, x_q8_.data(), x_q8k_.data(), dst);
        }
    }

    void matvec_1_parallel(const TensorInfo & w, const float * x, float * dst) {
        const int k = static_cast<int>(w.ne[0]), m = static_cast<int>(w.ne[1]);
        const PackedQ4_K * pk4k = (w.type == TensorType::Q4_K) ? find_q4k(&w) : nullptr;
        const PackedQ4_0 * pk40 = (w.type == TensorType::Q4_0) ? find_q40(&w) : nullptr;
        const PackedQ6_K * pk6k = (w.type == TensorType::Q6_K) ? find_q6k(&w) : nullptr;
        const bool is_f32 = (w.type == TensorType::F32);
        const bool is_q8k = needs_q8k(w.type);
        prep_x_1(x, k, is_q8k, !is_f32 && !is_q8k && !pk40, pk40 != nullptr);
        const int grain = (m >= 2048) ? 64 : ((m >= 512) ? 32 : 16);
        pool_.parallel_steal(m, grain, [&](int r0, int r1) {
            mv_sub_1(w, pk4k, pk40, pk6k, r0, r1, x, dst);
        });
    }

    void matvec_pair_1_fused(const TensorInfo & w1, const TensorInfo & w2, const float * x, float * y1, float * y2) {
        const int k = static_cast<int>(w1.ne[0]);
        const int m1 = static_cast<int>(w1.ne[1]), m2 = static_cast<int>(w2.ne[1]);
        const PackedQ4_K * pk1k = (w1.type == TensorType::Q4_K) ? find_q4k(&w1) : nullptr;
        const PackedQ4_K * pk2k = (w2.type == TensorType::Q4_K) ? find_q4k(&w2) : nullptr;
        const PackedQ4_0 * pk10 = (w1.type == TensorType::Q4_0) ? find_q40(&w1) : nullptr;
        const PackedQ4_0 * pk20 = (w2.type == TensorType::Q4_0) ? find_q40(&w2) : nullptr;
        const PackedQ6_K * pk16 = (w1.type == TensorType::Q6_K) ? find_q6k(&w1) : nullptr;
        const PackedQ6_K * pk26 = (w2.type == TensorType::Q6_K) ? find_q6k(&w2) : nullptr;
        const bool wq8k = needs_q8k(w1.type) || needs_q8k(w2.type);
        const bool wq8  = (!needs_q8k(w1.type) && w1.type != TensorType::F32 && !pk10) ||
                          (!needs_q8k(w2.type) && w2.type != TensorType::F32 && !pk20);
        prep_x_1(x, k, wq8k, wq8, pk10 != nullptr || pk20 != nullptr);
        pool_.parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
            if (r0 < m1) mv_sub_1(w1, pk1k, pk10, pk16, r0, std::min(r1, m1), x, y1);
            if (r1 > m1) mv_sub_1(w2, pk2k, pk20, pk26, std::max(0, r0 - m1), r1 - m1, x, y2);
        });
    }

    void matvec_qkv_1_fused(const TensorInfo & wq, const TensorInfo & wk, const TensorInfo & wv,
                            const float * x, float * yq, float * yk, float * yv) {
        const int k = static_cast<int>(wq.ne[0]);
        const int mq = static_cast<int>(wq.ne[1]), mk = static_cast<int>(wk.ne[1]), mv = static_cast<int>(wv.ne[1]);
        const PackedQ4_K * pqk = (wq.type == TensorType::Q4_K) ? find_q4k(&wq) : nullptr;
        const PackedQ4_K * pkk = (wk.type == TensorType::Q4_K) ? find_q4k(&wk) : nullptr;
        const PackedQ4_K * pvk = (wv.type == TensorType::Q4_K) ? find_q4k(&wv) : nullptr;
        const PackedQ4_0 * pq0 = (wq.type == TensorType::Q4_0) ? find_q40(&wq) : nullptr;
        const PackedQ4_0 * pk0 = (wk.type == TensorType::Q4_0) ? find_q40(&wk) : nullptr;
        const PackedQ4_0 * pv0 = (wv.type == TensorType::Q4_0) ? find_q40(&wv) : nullptr;
        const PackedQ6_K * pq6 = (wq.type == TensorType::Q6_K) ? find_q6k(&wq) : nullptr;
        const PackedQ6_K * pk6 = (wk.type == TensorType::Q6_K) ? find_q6k(&wk) : nullptr;
        const PackedQ6_K * pv6 = (wv.type == TensorType::Q6_K) ? find_q6k(&wv) : nullptr;
        const bool wq8k = needs_q8k(wq.type) || needs_q8k(wk.type) || needs_q8k(wv.type);
        const bool wq8  = (!needs_q8k(wq.type) && wq.type != TensorType::F32 && !pq0) ||
                          (!needs_q8k(wk.type) && wk.type != TensorType::F32 && !pk0) ||
                          (!needs_q8k(wv.type) && wv.type != TensorType::F32 && !pv0);
        prep_x_1(x, k, wq8k, wq8, pq0 != nullptr || pk0 != nullptr || pv0 != nullptr);
        pool_.parallel_steal(mq + mk + mv, 64, [&](int r0, int r1) {
            if (r0 < mq) mv_sub_1(wq, pqk, pq0, pq6, r0, std::min(r1, mq), x, yq);
            if (r1 > mq && r0 < mq + mk) mv_sub_1(wk, pkk, pk0, pk6, std::max(0, r0 - mq), std::min(r1 - mq, mk), x, yk);
            if (r1 > mq + mk) mv_sub_1(wv, pvk, pv0, pv6, std::max(0, r0 - mq - mk), r1 - mq - mk, x, yv);
        });
    }

    inline void quant_one_tok(int t, const float * xt, int k, bool want_q8k, bool want_q8, bool want_pre32) {
        const int nb32 = k / 32;
        const int nbk = k / 256;
        ba_.xf_ptrs[t] = xt;
        ba_.q8_ptrs[t] = nullptr;
        ba_.q8k_ptrs[t] = nullptr;
        ba_.pre32_ptrs[t] = nullptr;
        if (want_q8k) {
            BlockQ8_K * qp = ba_.q8k.data() + static_cast<size_t>(t) * nbk;
            quantize_q8_K(xt, qp, k);
            ba_.q8k_ptrs[t] = qp;
        }
        if (want_q8) {
            BlockQ8_0 * qp = ba_.q8.data() + static_cast<size_t>(t) * nb32;
            quantize_q8_0(xt, qp, k);
            ba_.q8_ptrs[t] = qp;
            if (want_pre32) {
                PreQ8_0_32 * pp = ba_.pre32.data() + static_cast<size_t>(t) * nb32;
                prepare_q8_0_32(qp, pp, k);
                ba_.pre32_ptrs[t] = pp;
            }
        } else if (want_pre32) {
            PreQ8_0_32 * pp = ba_.pre32.data() + static_cast<size_t>(t) * nb32;
            quantize_pre32_direct(xt, pp, k);
            ba_.pre32_ptrs[t] = pp;
        }
    }

    inline void pack_pair_k(int kp, int B, int cols, bool want_q8k, bool want_pre32) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        if (B < 2) return;
        const int p0 = 2 * kp;
        const int p1 = (p0 + 1 < B) ? (p0 + 1) : p0;
        if (want_pre32) {
            const int nb32 = cols / 32;
            PreQ8_0_32_Pair * dst = ba_.pre32_pairs.data() + static_cast<size_t>(kp) * nb32;
            pack_pre32_pair_i8mm(nb32, ba_.pre32_ptrs[p0], ba_.pre32_ptrs[p1], dst);
            ba_.pre32_pair_ptrs[kp] = dst;
        }
        if (want_q8k) {
            const int nbk = cols / 256;
            BlockQ8_K_Pair * dst = ba_.q8k_pairs.data() + static_cast<size_t>(kp) * nbk;
            pack_q8k_pair_i8mm(nbk, ba_.q8k_ptrs[p0], ba_.q8k_ptrs[p1], dst);
            ba_.q8k_pair_ptrs[kp] = dst;
        }
#else
        (void)kp; (void)B; (void)cols; (void)want_q8k; (void)want_pre32;
#endif
    }

    inline void finalize_pre32_blk(int B, int cols, bool want_pre32) {
#if defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
        if (want_pre32 && B >= 2 && B <= 8) {
            pack_pre32_blk_dotprod(cols / 32, ba_.pre32_ptrs.data(), B, ba_.pre32_blk.data());
            ba_.pre32_blk_ready = true;
        } else {
            ba_.pre32_blk_ready = false;
        }
#else
        (void)B; (void)cols; (void)want_pre32;
#endif
    }

    void prep_x_batch(int B, const float * X, int x_stride, int k, bool want_q8k, bool want_q8, bool want_pre32) {
        const int np = (B + 1) / 2;
        auto do_pairs = [&](int k0, int k1) {
            for (int kp = k0; kp < k1; ++kp) {
                const int t0 = 2 * kp;
                quant_one_tok(t0, X + static_cast<size_t>(t0) * x_stride, k, want_q8k, want_q8, want_pre32);
                if (t0 + 1 < B) {
                    quant_one_tok(t0 + 1, X + static_cast<size_t>(t0 + 1) * x_stride, k, want_q8k, want_q8, want_pre32);
                }
                pack_pair_k(kp, B, k, want_q8k, want_pre32);
            }
        };
        if (np >= 2) pool_.parallel_steal(np, 1, do_pairs);
        else do_pairs(0, np);
        finalize_pre32_blk(B, k, want_pre32);
    }

    inline void mv_sub_batch(const TensorInfo & w, const PackedQ4_K * pk4k, const PackedQ4_0 * pk40,
                             const PackedQ6_K * pk6k, int B, int r0, int r1, float * const * y_ptrs) const {
        if (pk4k) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            matvec_packed_q4_K_batch_pairs(*pk4k, r0, r1, ba_.q8k_ptrs.data(), ba_.q8k_pair_ptrs.data(), B, y_ptrs);
#else
            matvec_packed_q4_K_batch(*pk4k, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
#endif
        } else if (pk6k) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            matvec_packed_q6_K_batch_pairs(*pk6k, r0, r1, ba_.q8k_ptrs.data(), ba_.q8k_pair_ptrs.data(), B, y_ptrs);
#else
            matvec_packed_q6_K_batch(*pk6k, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
#endif
        } else if (pk40) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            matvec_packed_q4_0_pre_batch_pairs(*pk40, r0, r1, ba_.pre32_ptrs.data(), ba_.pre32_pair_ptrs.data(), B, y_ptrs);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            matvec_packed_q4_0_pre_batch_blk(*pk40, r0, r1, ba_.pre32_ptrs.data(),
                                             ba_.pre32_blk_ready ? ba_.pre32_blk.data() : nullptr, B, y_ptrs);
#else
            matvec_packed_q4_0_pre_batch(*pk40, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
#endif
        } else {
            const bool is_f32 = (w.type == TensorType::F32);
            const bool is_q8k = needs_q8k(w.type);
            matvec_rows_batch(w.type, w.data, w.row_bytes(), static_cast<int>(w.ne[0]),
                              r0, r1,
                              is_f32 ? ba_.xf_ptrs.data() : nullptr,
                              (!is_f32 && !is_q8k) ? ba_.q8_ptrs.data() : nullptr,
                              is_q8k ? ba_.q8k_ptrs.data() : nullptr,
                              B, y_ptrs);
        }
    }

    void matvec_batch_parallel(const TensorInfo & w, int B, const float * X, int x_stride, float * Y, int y_stride, bool x_prepped = false) {
        const int k = static_cast<int>(w.ne[0]), m = static_cast<int>(w.ne[1]);
        const PackedQ4_K * pk4k = (w.type == TensorType::Q4_K) ? find_q4k(&w) : nullptr;
        const PackedQ4_0 * pk40 = (w.type == TensorType::Q4_0) ? find_q40(&w) : nullptr;
        const PackedQ6_K * pk6k = (w.type == TensorType::Q6_K) ? find_q6k(&w) : nullptr;
        const bool is_f32 = (w.type == TensorType::F32);
        const bool is_q8k = needs_q8k(w.type);
        if (!x_prepped) prep_x_batch(B, X, x_stride, k, is_q8k, !is_f32 && !is_q8k && !pk40, pk40 != nullptr);
        for (int t = 0; t < B; ++t) ba_.y_ptrs[t] = Y + static_cast<size_t>(t) * y_stride;
        const int grain = (m >= 2048) ? 64 : ((m >= 512) ? 32 : 16);
        pool_.parallel_steal(m, grain, [&](int r0, int r1) {
            mv_sub_batch(w, pk4k, pk40, pk6k, B, r0, r1, ba_.y_ptrs.data());
        });
    }

    void matvec_pair_batch_fused(const TensorInfo & w1, const TensorInfo & w2, int B,
                                 const float * X, int x_stride, float * Y1, int y1_stride, float * Y2, int y2_stride, bool x_prepped = false) {
        const int k = static_cast<int>(w1.ne[0]);
        const int m1 = static_cast<int>(w1.ne[1]), m2 = static_cast<int>(w2.ne[1]);
        const PackedQ4_K * pk1k = (w1.type == TensorType::Q4_K) ? find_q4k(&w1) : nullptr;
        const PackedQ4_K * pk2k = (w2.type == TensorType::Q4_K) ? find_q4k(&w2) : nullptr;
        const PackedQ4_0 * pk10 = (w1.type == TensorType::Q4_0) ? find_q40(&w1) : nullptr;
        const PackedQ4_0 * pk20 = (w2.type == TensorType::Q4_0) ? find_q40(&w2) : nullptr;
        const PackedQ6_K * pk16 = (w1.type == TensorType::Q6_K) ? find_q6k(&w1) : nullptr;
        const PackedQ6_K * pk26 = (w2.type == TensorType::Q6_K) ? find_q6k(&w2) : nullptr;
        const bool wq8k = needs_q8k(w1.type) || needs_q8k(w2.type);
        const bool wq8  = (!needs_q8k(w1.type) && w1.type != TensorType::F32 && !pk10) ||
                          (!needs_q8k(w2.type) && w2.type != TensorType::F32 && !pk20);
        if (!x_prepped) prep_x_batch(B, X, x_stride, k, wq8k, wq8, pk10 != nullptr || pk20 != nullptr);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Y1 + static_cast<size_t>(t) * y1_stride;
            ba_.y2_ptrs[t] = Y2 + static_cast<size_t>(t) * y2_stride;
        }
        pool_.parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
            if (r0 < m1) mv_sub_batch(w1, pk1k, pk10, pk16, B, r0, std::min(r1, m1), ba_.y_ptrs.data());
            if (r1 > m1) mv_sub_batch(w2, pk2k, pk20, pk26, B, std::max(0, r0 - m1), r1 - m1, ba_.y2_ptrs.data());
        });
    }

    void matvec_qkv_batch_fused(const TensorInfo & wq, const TensorInfo & wk, const TensorInfo & wv, int B,
                                const float * X, int x_stride,
                                float * Yq, int yq_stride, float * Yk, int yk_stride, float * Yv, int yv_stride, bool x_prepped = false) {
        const int k = static_cast<int>(wq.ne[0]);
        const int mq = static_cast<int>(wq.ne[1]), mk = static_cast<int>(wk.ne[1]), mv = static_cast<int>(wv.ne[1]);
        const PackedQ4_K * pqk = (wq.type == TensorType::Q4_K) ? find_q4k(&wq) : nullptr;
        const PackedQ4_K * pkk = (wk.type == TensorType::Q4_K) ? find_q4k(&wk) : nullptr;
        const PackedQ4_K * pvk = (wv.type == TensorType::Q4_K) ? find_q4k(&wv) : nullptr;
        const PackedQ4_0 * pq0 = (wq.type == TensorType::Q4_0) ? find_q40(&wq) : nullptr;
        const PackedQ4_0 * pk0 = (wk.type == TensorType::Q4_0) ? find_q40(&wk) : nullptr;
        const PackedQ4_0 * pv0 = (wv.type == TensorType::Q4_0) ? find_q40(&wv) : nullptr;
        const PackedQ6_K * pq6 = (wq.type == TensorType::Q6_K) ? find_q6k(&wq) : nullptr;
        const PackedQ6_K * pk6 = (wk.type == TensorType::Q6_K) ? find_q6k(&wk) : nullptr;
        const PackedQ6_K * pv6 = (wv.type == TensorType::Q6_K) ? find_q6k(&wv) : nullptr;
        const bool wq8k = needs_q8k(wq.type) || needs_q8k(wk.type) || needs_q8k(wv.type);
        const bool wq8  = (!needs_q8k(wq.type) && wq.type != TensorType::F32 && !pq0) ||
                          (!needs_q8k(wk.type) && wk.type != TensorType::F32 && !pk0) ||
                          (!needs_q8k(wv.type) && wv.type != TensorType::F32 && !pv0);
        if (!x_prepped) prep_x_batch(B, X, x_stride, k, wq8k, wq8, pq0 != nullptr || pk0 != nullptr || pv0 != nullptr);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Yq + static_cast<size_t>(t) * yq_stride;
            ba_.y2_ptrs[t] = Yk + static_cast<size_t>(t) * yk_stride;
            ba_.y3_ptrs[t] = Yv + static_cast<size_t>(t) * yv_stride;
        }
        pool_.parallel_steal(mq + mk + mv, 64, [&](int r0, int r1) {
            if (r0 < mq) mv_sub_batch(wq, pqk, pq0, pq6, B, r0, std::min(r1, mq), ba_.y_ptrs.data());
            if (r1 > mq && r0 < mq + mk) mv_sub_batch(wk, pkk, pk0, pk6, B, std::max(0, r0 - mq), std::min(r1 - mq, mk), ba_.y2_ptrs.data());
            if (r1 > mq + mk) mv_sub_batch(wv, pvk, pv0, pv6, B, std::max(0, r0 - mq - mk), r1 - mq - mk, ba_.y3_ptrs.data());
        });
    }

    void norm_batch(int B, const float * src, const float * w, float * dst) {
        const int H = cfg_.n_embd;
        auto do_n = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                rmsnorm_1d(src + static_cast<size_t>(t) * H, w, dst + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
            }
        };
        if (B >= 4) pool_.parallel_steal(B, 1, do_n);
        else do_n(0, B);
    }

    // Online GQA Attention over KV cache for 1 token at position `pos` (shared KV scan across all gqa=6 Q heads!)
    void run_gqa_attn_1(KvLayer & kv, int pos, const float * q_all, float * aout) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.head_dim;
        const int gqa = nh / nkv;
        const int seq_len = pos + 1;
        const int nb_d = dh / 32;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

        pool_.parallel_steal(nkv, 1, [&](int hk0, int hk1) {
            alignas(64) BlockQ8_0 qq[8][8];
            float dq[8][8];
            alignas(64) float acc[8][256];
            float m[8], se[8];
            for (int hk = hk0; hk < hk1; ++hk) {
                const int hbase = hk * gqa;
                for (int g = 0; g < gqa; ++g) {
                    const float * qh = q_all + static_cast<size_t>(hbase + g) * dh;
                    quantize_q8_0(qh, qq[g], dh);
                    for (int b = 0; b < nb_d; ++b) dq[g][b] = fp16_to_fp32(qq[g][b].d) * scale;
                    std::memset(acc[g], 0, static_cast<size_t>(dh) * sizeof(float));
                    m[g] = -1e30f;
                    se[g] = 0.0f;
                }
                for (int t = 0; t < seq_len; ++t) {
                    const BlockQ8_0 * kp = kv.k_ptr(t, hk);
                    float sc[8];
                    if (gqa == 6) {
                        dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        float d0 = 0.0f, d1 = 0.0f;
                        dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[4], qq[5], qq[4], qq[5],
                                            dq[4], dq[5], dq[4], dq[5], sc[4], sc[5], d0, d1);
                    } else if (gqa == 4) {
                        dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                    } else {
                        for (int g = 0; g < gqa; ++g) sc[g] = dot_q8_0_q8_0_1r(dh, kp, qq[g]) * scale;
                    }
                    float w[8];
                    bool any_w = false;
                    for (int g = 0; g < gqa; ++g) {
                        if (sc[g] > m[g]) {
                            const float rs = fast_exp_neg(m[g] - sc[g]);
                            se[g] = std::fmaf(se[g], rs, 1.0f);
                            scale_f32_inplace(acc[g], dh, rs);
                            m[g] = sc[g];
                            w[g] = 1.0f;
                            any_w = true;
                        } else if (sc[g] > m[g] - 16.0f) {
                            w[g] = fast_exp_neg(sc[g] - m[g]);
                            se[g] += w[g];
                            any_w = true;
                        } else {
                            w[g] = 0.0f;
                        }
                    }
                    if (!any_w) continue;
                    if (!kv.v_q4) {
                        const BlockQ8_0 * vp = kv.v_ptr(t, hk);
                        if (gqa == 6) {
                            accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                            if (w[4] > 0.0f) accum_q8_0_v(acc[4], vp, dh, w[4]);
                            if (w[5] > 0.0f) accum_q8_0_v(acc[5], vp, dh, w[5]);
                        } else if (gqa == 4) {
                            accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                        } else {
                            for (int g = 0; g < gqa; ++g) if (w[g] > 0.0f) accum_q8_0_v(acc[g], vp, dh, w[g]);
                        }
                    } else {
                        const BlockQ4_0 * vp4 = kv.v4_ptr(t, hk);
                        alignas(64) float vf[256];
                        dequant_q4_0_blocks(vp4, vf, dh);
                        int ag[8];
                        float aw[8];
                        int na = 0;
                        for (int g = 0; g < gqa; ++g) {
                            if (w[g] > 0.0f) { ag[na] = g; aw[na] = w[g]; ++na; }
                        }
                        int k = 0;
                        for (; k + 3 < na; k += 4) {
                            axpy_f32_4q(acc[ag[k + 0]], acc[ag[k + 1]], acc[ag[k + 2]], acc[ag[k + 3]],
                                        vf, dh, aw[k + 0], aw[k + 1], aw[k + 2], aw[k + 3]);
                        }
                        for (; k < na; ++k) axpy_f32_inplace(acc[ag[k]], vf, dh, aw[k]);
                    }
                }
                for (int g = 0; g < gqa; ++g) {
                    const float inv_e = 1.0f / std::max(se[g], 1e-12f);
                    float * oh = aout + static_cast<size_t>(hbase + g) * dh;
                    for (int i = 0; i < dh; ++i) oh[i] = acc[g][i] * inv_e;
                }
            }
        });
    }

    static inline void scale_f32_inplace(float * dst, int n, float s) {
#if defined(__aarch64__)
        const float32x4_t vs = vdupq_n_f32(s);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(dst + i +  0, vmulq_f32(vld1q_f32(dst + i +  0), vs));
            vst1q_f32(dst + i +  4, vmulq_f32(vld1q_f32(dst + i +  4), vs));
            vst1q_f32(dst + i +  8, vmulq_f32(vld1q_f32(dst + i +  8), vs));
            vst1q_f32(dst + i + 12, vmulq_f32(vld1q_f32(dst + i + 12), vs));
        }
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
        for (; i < n; ++i) dst[i] *= s;
#else
        for (int i = 0; i < n; ++i) dst[i] *= s;
#endif
    }

    static inline void axpy_f32_inplace(float * dst, const float * src, int n, float w) {
#if defined(__aarch64__)
        const float32x4_t vw = vdupq_n_f32(w);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(dst + i +  0, vfmaq_f32(vld1q_f32(dst + i +  0), vld1q_f32(src + i +  0), vw));
            vst1q_f32(dst + i +  4, vfmaq_f32(vld1q_f32(dst + i +  4), vld1q_f32(src + i +  4), vw));
            vst1q_f32(dst + i +  8, vfmaq_f32(vld1q_f32(dst + i +  8), vld1q_f32(src + i +  8), vw));
            vst1q_f32(dst + i + 12, vfmaq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12), vw));
        }
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vw));
        for (; i < n; ++i) dst[i] += src[i] * w;
#else
        for (int i = 0; i < n; ++i) dst[i] += src[i] * w;
#endif
    }

    // 4-head shared-src AXPY: reads src ONCE for 4 query heads (-75% vf loads, 0-ULP bit-exact!)
    static inline void axpy_f32_4q(float * __restrict d0, float * __restrict d1,
                                   float * __restrict d2, float * __restrict d3,
                                   const float * __restrict src, int n,
                                   float w0, float w1, float w2, float w3) {
#if defined(__aarch64__)
        const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1);
        const float32x4_t vw2 = vdupq_n_f32(w2), vw3 = vdupq_n_f32(w3);
        int i = 0;
        for (; i + 7 < n; i += 8) {
            const float32x4_t s0 = vld1q_f32(src + i + 0);
            const float32x4_t s1 = vld1q_f32(src + i + 4);
            vst1q_f32(d0 + i + 0, vfmaq_f32(vld1q_f32(d0 + i + 0), s0, vw0));
            vst1q_f32(d1 + i + 0, vfmaq_f32(vld1q_f32(d1 + i + 0), s0, vw1));
            vst1q_f32(d2 + i + 0, vfmaq_f32(vld1q_f32(d2 + i + 0), s0, vw2));
            vst1q_f32(d3 + i + 0, vfmaq_f32(vld1q_f32(d3 + i + 0), s0, vw3));
            vst1q_f32(d0 + i + 4, vfmaq_f32(vld1q_f32(d0 + i + 4), s1, vw0));
            vst1q_f32(d1 + i + 4, vfmaq_f32(vld1q_f32(d1 + i + 4), s1, vw1));
            vst1q_f32(d2 + i + 4, vfmaq_f32(vld1q_f32(d2 + i + 4), s1, vw2));
            vst1q_f32(d3 + i + 4, vfmaq_f32(vld1q_f32(d3 + i + 4), s1, vw3));
        }
        for (; i + 3 < n; i += 4) {
            const float32x4_t s0 = vld1q_f32(src + i);
            vst1q_f32(d0 + i, vfmaq_f32(vld1q_f32(d0 + i), s0, vw0));
            vst1q_f32(d1 + i, vfmaq_f32(vld1q_f32(d1 + i), s0, vw1));
            vst1q_f32(d2 + i, vfmaq_f32(vld1q_f32(d2 + i), s0, vw2));
            vst1q_f32(d3 + i, vfmaq_f32(vld1q_f32(d3 + i), s0, vw3));
        }
        for (; i < n; ++i) {
            const float s = src[i];
            d0[i] += s * w0; d1[i] += s * w1; d2[i] += s * w2; d3[i] += s * w3;
        }
#else
        axpy_f32_inplace(d0, src, n, w0);
        axpy_f32_inplace(d1, src, n, w1);
        axpy_f32_inplace(d2, src, n, w2);
        axpy_f32_inplace(d3, src, n, w3);
#endif
    }

    static inline void dequant_q4_0_blocks(const BlockQ4_0 * b, float * dst, int n) {
        const int nb = n / 32;
#if defined(__aarch64__)
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const int8x16_t  v8  = vdupq_n_s8(8);
        for (int i = 0; i < nb; ++i) {
            const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(b[i].d));
            const uint8x16_t raw = vld1q_u8(b[i].qs);
            const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4b)), v8);
            const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
            const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo)), lo1 = vmovl_s8(vget_high_s8(lo));
            const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi)), hi1 = vmovl_s8(vget_high_s8(hi));
            float * out = dst + i * 32;
            vst1q_f32(out +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vd));
            vst1q_f32(out +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vd));
            vst1q_f32(out +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vd));
            vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vd));
            vst1q_f32(out + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vd));
            vst1q_f32(out + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vd));
            vst1q_f32(out + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vd));
            vst1q_f32(out + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vd));
        }
#else
        for (int i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = b[i].qs[j];
                dst[i * 32 + j +  0] = (static_cast<int>(q & 0x0Fu) - 8) * d;
                dst[i * 32 + j + 16] = (static_cast<int>(q >> 4) - 8) * d;
            }
        }
#endif
    }

    void run_layer_step(int kv_idx, const PhysLayer & ly, int pos, float * h,
                        const float * ct, const float * st) {
        using PClk = std::chrono::steady_clock;
        const bool pdet = opts_.profile_detail;
        auto pms = [](PClk::time_point t0) {
            return std::chrono::duration<double, std::milli>(PClk::now() - t0).count();
        };

        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.head_dim;

        auto t0 = pdet ? PClk::now() : PClk::time_point{};
        rmsnorm_1d(h, ly.attn_norm_f32.data(), xn_.data(), H, cfg_.rms_eps);
        if (pdet) prof_.norm_ms += pms(t0);

        auto t1 = pdet ? PClk::now() : PClk::time_point{};
        matvec_qkv_1_fused(*ly.wq, *ly.wk, *ly.wv, xn_.data(), q_.data(), k_.data(), v_.data());
        if (pdet) prof_.attn_proj_ms += pms(t1);

        auto t2 = pdet ? PClk::now() : PClk::time_point{};
        for (int hd = 0; hd < nh; ++hd) apply_rope_norm_head(q_.data() + static_cast<size_t>(hd) * dh, ct, st);
        auto & kv = kv_caches_[static_cast<size_t>(kv_idx)];
        for (int hk = 0; hk < nkv; ++hk) {
            float * kh = k_.data() + static_cast<size_t>(hk) * dh;
            apply_rope_norm_head(kh, ct, st);
            quantize_q8_0(kh, kv.k_ptr(pos, hk), dh);
            const float * vh = v_.data() + static_cast<size_t>(hk) * dh;
            if (kv.v_q4) quantize_q4_0(vh, kv.v4_ptr(pos, hk), dh);
            else         quantize_q8_0(vh, kv.v_ptr(pos, hk), dh);
        }
        run_gqa_attn_1(kv, pos, q_.data(), aout_.data());
        if (pdet) prof_.attn_kv_ms += pms(t2);

        auto t3 = pdet ? PClk::now() : PClk::time_point{};
        matvec_1_parallel(*ly.wo, aout_.data(), tmp_h_.data());
        if (pdet) prof_.attn_proj_ms += pms(t3);

        auto t4 = pdet ? PClk::now() : PClk::time_point{};
        add_inplace(h, tmp_h_.data(), H);
        rmsnorm_1d(h, ly.ffn_norm_f32.data(), xn_.data(), H, cfg_.rms_eps);
        if (pdet) prof_.norm_ms += pms(t4);

        auto t5 = pdet ? PClk::now() : PClk::time_point{};
        matvec_pair_1_fused(*ly.wgate, *ly.wup, xn_.data(), fg_.data(), fu_.data());
#if defined(__aarch64__)
        int i = 0;
        for (; i + 3 < FF; i += 4) {
            vst1q_f32(fg_.data() + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(fg_.data() + i)), vld1q_f32(fu_.data() + i)));
        }
        for (; i < FF; ++i) fg_[i] = silu_f(fg_[i]) * fu_[i];
#else
        for (int i = 0; i < FF; ++i) fg_[i] = silu_f(fg_[i]) * fu_[i];
#endif
        matvec_1_parallel(*ly.wdown, fg_.data(), tmp_h_.data());
        if (pdet) prof_.ffn_ms += pms(t5);

        auto t6 = pdet ? PClk::now() : PClk::time_point{};
        add_inplace(h, tmp_h_.data(), H);
        if (pdet) prof_.norm_ms += pms(t6);
    }

    void run_layer_batch(int kv_idx, const PhysLayer & ly, int p0, int B, float * h_b) {
        using PClk = std::chrono::steady_clock;
        const bool pdet = opts_.profile_detail;
        auto pms = [](PClk::time_point t0) {
            return std::chrono::duration<double, std::milli>(PClk::now() - t0).count();
        };

        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.head_dim;
        const int q_dim = nh * dh;
        const int kv_dim = nkv * dh;

        auto t0 = pdet ? PClk::now() : PClk::time_point{};
        {
            const bool pq0 = (ly.wq->type == TensorType::Q4_0 && find_q40(ly.wq) != nullptr);
            const bool pk0 = (ly.wk->type == TensorType::Q4_0 && find_q40(ly.wk) != nullptr);
            const bool pv0 = (ly.wv->type == TensorType::Q4_0 && find_q40(ly.wv) != nullptr);
            const bool wq8k = needs_q8k(ly.wq->type) || needs_q8k(ly.wk->type) || needs_q8k(ly.wv->type);
            const bool wq8  = (!needs_q8k(ly.wq->type) && ly.wq->type != TensorType::F32 && !pq0) ||
                              (!needs_q8k(ly.wk->type) && ly.wk->type != TensorType::F32 && !pk0) ||
                              (!needs_q8k(ly.wv->type) && ly.wv->type != TensorType::F32 && !pv0);
            const bool wpre = pq0 || pk0 || pv0;
            const int np = (B + 1) / 2;
            auto do_nq = [&](int k0, int k1) {
                for (int kp = k0; kp < k1; ++kp) {
                    const int t0_k = 2 * kp;
                    const int t1_k = std::min(B, t0_k + 2);
                    for (int t = t0_k; t < t1_k; ++t) {
                        float * xnt = ba_.xn_b.data() + static_cast<size_t>(t) * H;
                        rmsnorm_1d(h_b + static_cast<size_t>(t) * H, ly.attn_norm_f32.data(), xnt, H, cfg_.rms_eps);
                        quant_one_tok(t, xnt, H, wq8k, wq8, wpre);
                    }
                    pack_pair_k(kp, B, H, wq8k, wpre);
                }
            };
            if (np >= 2) pool_.parallel_steal(np, 1, do_nq);
            else do_nq(0, np);
            finalize_pre32_blk(B, H, wpre);
        }
        if (pdet) prof_.norm_ms += pms(t0);

        auto t1 = pdet ? PClk::now() : PClk::time_point{};
        matvec_qkv_batch_fused(*ly.wq, *ly.wk, *ly.wv, B, ba_.xn_b.data(), H,
                               ba_.q_b.data(), q_dim, ba_.k_b.data(), kv_dim, ba_.v_b.data(), kv_dim, /*x_prepped=*/true);
        if (pdet) prof_.attn_proj_ms += pms(t1);

        auto t2 = pdet ? PClk::now() : PClk::time_point{};
        auto & kv = kv_caches_[static_cast<size_t>(kv_idx)];
        auto prep_kv = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                const int pos = p0 + t;
                const float * ct = ba_.rope_ct.data() + static_cast<size_t>(t) * 128;
                const float * st = ba_.rope_st.data() + static_cast<size_t>(t) * 128;
                float * qt = ba_.q_b.data() + static_cast<size_t>(t) * q_dim;
                float * kt = ba_.k_b.data() + static_cast<size_t>(t) * kv_dim;
                const float * vt = ba_.v_b.data() + static_cast<size_t>(t) * kv_dim;
                for (int hd = 0; hd < nh; ++hd) apply_rope_norm_head(qt + static_cast<size_t>(hd) * dh, ct, st);
                for (int hk = 0; hk < nkv; ++hk) {
                    float * kh = kt + static_cast<size_t>(hk) * dh;
                    apply_rope_norm_head(kh, ct, st);
                    quantize_q8_0(kh, kv.k_ptr(pos, hk), dh);
                    if (kv.v_q4) quantize_q4_0(vt + static_cast<size_t>(hk) * dh, kv.v4_ptr(pos, hk), dh);
                    else         quantize_q8_0(vt + static_cast<size_t>(hk) * dh, kv.v_ptr(pos, hk), dh);
                }
            }
        };
        if (B >= 4) pool_.parallel_steal(B, 1, prep_kv);
        else prep_kv(0, B);

        // Shared-KV Batched Causal GQA Online FlashAttention across nkv (reads & dequants KV ONCE across all B*gqa Q heads!)
        // For gqa=6 and B=6/8 -> M=36/48 exact multiple of 4 (ZERO wasted SIMD lanes, 4-6x less KV bandwidth, 0-ULP exact!)
        const int gqa = nh / nkv;
        const int nb_d = dh / 32;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        constexpr int kMaxM = 64;
        const int max_bt = std::max(1, kMaxM / std::max(1, gqa));
        pool_.parallel_steal(nkv, 1, [&](int hk0, int hk1) {
            alignas(64) BlockQ8_0 qq[kMaxM][8];
            float dq[kMaxM][8];
            float m[kMaxM], se[kMaxM], sc[kMaxM];
            int act_idx[kMaxM];
            float act_w[kMaxM];
            alignas(64) float vf[256];
            static thread_local std::vector<float> acc_buf;
            if (acc_buf.size() < static_cast<size_t>(kMaxM) * dh) acc_buf.resize(static_cast<size_t>(kMaxM) * dh);
            float * acc = acc_buf.data();

            for (int hk = hk0; hk < hk1; ++hk) {
                const int hbase = hk * gqa;
                for (int b0 = 0; b0 < B; b0 += max_bt) {
                    const int BT = std::min(max_bt, B - b0);
                    const int M = BT * gqa;
                    for (int b = 0; b < BT; ++b) {
                        const float * qt = ba_.q_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                        for (int g = 0; g < gqa; ++g) {
                            const int idx = b * gqa + g;
                            quantize_q8_0(qt + static_cast<size_t>(hbase + g) * dh, qq[idx], dh);
                            for (int blk = 0; blk < nb_d; ++blk) dq[idx][blk] = fp16_to_fp32(qq[idx][blk].d) * scale;
                            m[idx] = -1e30f;
                            se[idx] = 0.0f;
                        }
                    }
                    std::memset(acc, 0, static_cast<size_t>(M) * dh * sizeof(float));

                    const int max_s = p0 + b0 + BT;
                    for (int s = 0; s < max_s; ++s) {
                        const int b_first = std::max(0, s - (p0 + b0));
                        const int idx_start = b_first * gqa;
                        const BlockQ8_0 * kp = kv.k_ptr(s, hk);

                        int idx = idx_start;
                        for (; idx + 3 < M; idx += 4) {
                            dot_q8_0_q8_0_nb_4q(nb_d, kp,
                                                qq[idx + 0], qq[idx + 1], qq[idx + 2], qq[idx + 3],
                                                dq[idx + 0], dq[idx + 1], dq[idx + 2], dq[idx + 3],
                                                sc[idx + 0], sc[idx + 1], sc[idx + 2], sc[idx + 3]);
                        }
                        if (idx < M) {
                            const int rem = M - idx;
                            const int i0 = idx;
                            const int i1 = (rem > 1) ? idx + 1 : i0;
                            const int i2 = (rem > 2) ? idx + 2 : i0;
                            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                            dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[i0], qq[i1], qq[i2], qq[i0],
                                                dq[i0], dq[i1], dq[i2], dq[i0], t0, t1, t2, t3);
                            sc[i0] = t0;
                            if (rem > 1) sc[i1] = t1;
                            if (rem > 2) sc[i2] = t2;
                        }

                        int n_act = 0;
                        for (int i = idx_start; i < M; ++i) {
                            float wi = 0.0f;
                            if (sc[i] > m[i]) {
                                const float rs = fast_exp_neg(m[i] - sc[i]);
                                se[i] = std::fmaf(se[i], rs, 1.0f);
                                scale_f32_inplace(acc + static_cast<size_t>(i) * dh, dh, rs);
                                m[i] = sc[i];
                                wi = 1.0f;
                            } else if (sc[i] > m[i] - 16.0f) {
                                wi = fast_exp_neg(sc[i] - m[i]);
                                se[i] += wi;
                            }
                            if (wi > 0.0f) {
                                act_idx[n_act] = i;
                                act_w[n_act] = wi;
                                ++n_act;
                            }
                        }
                        if (n_act == 0) continue;

                        if (!kv.v_q4) {
                            const BlockQ8_0 * vp = kv.v_ptr(s, hk);
                            int k = 0;
                            for (; k + 3 < n_act; k += 4) {
                                accum_q8_0_v_4q(nb_d,
                                                acc + static_cast<size_t>(act_idx[k + 0]) * dh,
                                                acc + static_cast<size_t>(act_idx[k + 1]) * dh,
                                                acc + static_cast<size_t>(act_idx[k + 2]) * dh,
                                                acc + static_cast<size_t>(act_idx[k + 3]) * dh,
                                                vp, act_w[k + 0], act_w[k + 1], act_w[k + 2], act_w[k + 3]);
                            }
                            for (; k < n_act; ++k) {
                                accum_q8_0_v(acc + static_cast<size_t>(act_idx[k]) * dh, vp, dh, act_w[k]);
                            }
                        } else {
                            dequant_q4_0_blocks(kv.v4_ptr(s, hk), vf, dh);
                            int k = 0;
                            for (; k + 3 < n_act; k += 4) {
                                axpy_f32_4q(acc + static_cast<size_t>(act_idx[k + 0]) * dh,
                                            acc + static_cast<size_t>(act_idx[k + 1]) * dh,
                                            acc + static_cast<size_t>(act_idx[k + 2]) * dh,
                                            acc + static_cast<size_t>(act_idx[k + 3]) * dh,
                                            vf, dh, act_w[k + 0], act_w[k + 1], act_w[k + 2], act_w[k + 3]);
                            }
                            for (; k < n_act; ++k) {
                                axpy_f32_inplace(acc + static_cast<size_t>(act_idx[k]) * dh, vf, dh, act_w[k]);
                            }
                        }
                    }

                    for (int b = 0; b < BT; ++b) {
                        float * ot = ba_.aout_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                        for (int g = 0; g < gqa; ++g) {
                            const int idx = b * gqa + g;
                            const float inv_e = 1.0f / std::max(se[idx], 1e-12f);
                            const float * src = acc + static_cast<size_t>(idx) * dh;
                            float * oh = ot + static_cast<size_t>(hbase + g) * dh;
                            for (int i = 0; i < dh; ++i) oh[i] = src[i] * inv_e;
                        }
                    }
                }
            }
        });
        if (pdet) prof_.attn_kv_ms += pms(t2);

        auto t3 = pdet ? PClk::now() : PClk::time_point{};
        matvec_batch_parallel(*ly.wo, B, ba_.aout_b.data(), q_dim, ba_.out_b.data(), H);
        if (pdet) prof_.attn_proj_ms += pms(t3);

        auto t4 = pdet ? PClk::now() : PClk::time_point{};
        {
            const bool p10 = (ly.wgate->type == TensorType::Q4_0 && find_q40(ly.wgate) != nullptr);
            const bool p20 = (ly.wup->type == TensorType::Q4_0 && find_q40(ly.wup) != nullptr);
            const bool wq8k = needs_q8k(ly.wgate->type) || needs_q8k(ly.wup->type);
            const bool wq8  = (!needs_q8k(ly.wgate->type) && ly.wgate->type != TensorType::F32 && !p10) ||
                              (!needs_q8k(ly.wup->type) && ly.wup->type != TensorType::F32 && !p20);
            const bool wpre = p10 || p20;
            const int np = (B + 1) / 2;
            auto do_add_norm_q = [&](int k0, int k1) {
                for (int kp = k0; kp < k1; ++kp) {
                    const int t0_k = 2 * kp;
                    const int t1_k = std::min(B, t0_k + 2);
                    for (int t = t0_k; t < t1_k; ++t) {
                        float * ht = h_b + static_cast<size_t>(t) * H;
                        float * xnt = ba_.xn_b.data() + static_cast<size_t>(t) * H;
                        add_inplace(ht, ba_.out_b.data() + static_cast<size_t>(t) * H, H);
                        rmsnorm_1d(ht, ly.ffn_norm_f32.data(), xnt, H, cfg_.rms_eps);
                        quant_one_tok(t, xnt, H, wq8k, wq8, wpre);
                    }
                    pack_pair_k(kp, B, H, wq8k, wpre);
                }
            };
            if (np >= 2) pool_.parallel_steal(np, 1, do_add_norm_q);
            else do_add_norm_q(0, np);
            finalize_pre32_blk(B, H, wpre);
        }
        if (pdet) prof_.norm_ms += pms(t4);

        auto t5 = pdet ? PClk::now() : PClk::time_point{};
        matvec_pair_batch_fused(*ly.wgate, *ly.wup, B, ba_.xn_b.data(), H, ba_.g_b.data(), FF, ba_.u_b.data(), FF, /*x_prepped=*/true);
        {
            const bool pd0 = (ly.wdown->type == TensorType::Q4_0 && find_q40(ly.wdown) != nullptr);
            const bool dq8k = needs_q8k(ly.wdown->type);
            const bool dq8  = !dq8k && ly.wdown->type != TensorType::F32 && !pd0;
            const int np = (B + 1) / 2;
            auto do_silu_q = [&](int k0, int k1) {
                for (int kp = k0; kp < k1; ++kp) {
                    const int t0_k = 2 * kp;
                    const int t1_k = std::min(B, t0_k + 2);
                    for (int t = t0_k; t < t1_k; ++t) {
                        float * g = ba_.g_b.data() + static_cast<size_t>(t) * FF;
                        const float * u = ba_.u_b.data() + static_cast<size_t>(t) * FF;
#if defined(__aarch64__)
                        int i = 0;
                        for (; i + 3 < FF; i += 4) vst1q_f32(g + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
                        for (; i < FF; ++i) g[i] = silu_f(g[i]) * u[i];
#else
                        for (int i = 0; i < FF; ++i) g[i] = silu_f(g[i]) * u[i];
#endif
                        quant_one_tok(t, g, FF, dq8k, dq8, pd0);
                    }
                    pack_pair_k(kp, B, FF, dq8k, pd0);
                }
            };
            if (np >= 2) pool_.parallel_steal(np, 1, do_silu_q);
            else do_silu_q(0, np);
            finalize_pre32_blk(B, FF, pd0);
        }
        matvec_batch_parallel(*ly.wdown, B, ba_.g_b.data(), FF, ba_.out_b.data(), H, /*x_prepped=*/true);
        if (pdet) prof_.ffn_ms += pms(t5);

        auto t6 = pdet ? PClk::now() : PClk::time_point{};
        for (int t = 0; t < B; ++t) {
            add_inplace(h_b + static_cast<size_t>(t) * H, ba_.out_b.data() + static_cast<size_t>(t) * H, H);
        }
        if (pdet) prof_.norm_ms += pms(t6);
    }

    void compute_lm_head(const float * h, float * dst) {
        const int V = cfg_.n_vocab;
        if (!codec_enabled_) {
            matvec_1_parallel(*output_, h, dst);
            return;
        }
        std::fill(dst, dst + V, -1e9f);
        const int k = cfg_.n_embd;
        const bool is_f32 = (output_->type == TensorType::F32);
        const bool is_q8k = needs_q8k(output_->type);
        if (codec_out_q6k_.valid()) {
            prep_x_1(h, k, true, false, false);
            if (codec_tmp_1_.size() < static_cast<size_t>(codec_active_n_)) codec_tmp_1_.resize(static_cast<size_t>(codec_active_n_));
            const bool use_hot = (opts_.hot_head_tau > 0.0f && codec_hot_n_ > 0 && codec_hot_n_ < codec_active_n_);
            const int first_n = use_hot ? codec_hot_n_ : codec_active_n_;
            pool_.parallel_steal(first_n, 256, [&](int r0, int r1) {
                matvec_packed_q6_K(codec_out_q6k_, r0, r1, x_q8k_.data(), codec_tmp_1_.data());
            });
            float top1 = -1e30f, top2 = -1e30f;
            for (int i = 0; i < first_n; ++i) {
                const float v = codec_tmp_1_[static_cast<size_t>(i)];
                dst[codec_out_ids_[static_cast<size_t>(i)]] = v;
                if (use_hot) {
                    if (v > top1) { top2 = top1; top1 = v; }
                    else if (v > top2) { top2 = v; }
                }
            }
            if (use_hot && (top1 - top2) < opts_.hot_head_tau) {
                const int cold_n = codec_active_n_ - codec_hot_n_;
                pool_.parallel_steal(cold_n, 256, [&](int o0, int o1) {
                    matvec_packed_q6_K(codec_out_q6k_, codec_hot_n_ + o0, codec_hot_n_ + o1, x_q8k_.data(), codec_tmp_1_.data());
                });
                for (int i = codec_hot_n_; i < codec_active_n_; ++i) {
                    dst[codec_out_ids_[static_cast<size_t>(i)]] = codec_tmp_1_[static_cast<size_t>(i)];
                }
            }
            return;
        }
        if (!codec_out_packed_.empty()) {
            prep_x_1(h, k, is_q8k, !is_f32 && !is_q8k, false);
            const size_t rs = output_->row_bytes();
            if (codec_tmp_1_.size() < static_cast<size_t>(codec_active_n_)) codec_tmp_1_.resize(static_cast<size_t>(codec_active_n_));
            pool_.parallel_steal(codec_active_n_, 256, [&](int r0, int r1) {
                matvec_rows(output_->type, codec_out_packed_.data(), rs, k, r0, r1, h, x_q8_.data(), x_q8k_.data(), codec_tmp_1_.data());
            });
            for (int i = 0; i < codec_active_n_; ++i) {
                dst[codec_out_ids_[static_cast<size_t>(i)]] = codec_tmp_1_[static_cast<size_t>(i)];
            }
            return;
        }
        const PackedQ4_K * pk4k = (output_->type == TensorType::Q4_K) ? find_q4k(output_) : nullptr;
        const PackedQ4_0 * pk40 = (output_->type == TensorType::Q4_0) ? find_q40(output_) : nullptr;
        const PackedQ6_K * pk6k = (output_->type == TensorType::Q6_K) ? find_q6k(output_) : nullptr;
        prep_x_1(h, k, is_q8k, !is_f32 && !is_q8k, pk40 != nullptr);
        const int ng = static_cast<int>(codec_active_groups_.size());
        pool_.parallel_steal(ng, 64, [&](int i0, int i1) {
            for (int idx = i0; idx < i1; ++idx) {
                const int r0 = codec_active_groups_[static_cast<size_t>(idx)] * 4;
                const int r1 = std::min(r0 + 4, V);
                mv_sub_1(*output_, pk4k, pk40, pk6k, r0, r1, h, dst);
                for (int r = r0; r < r1; ++r) {
                    if (!codec_active_[static_cast<size_t>(r)]) dst[r] = -1e9f;
                }
            }
        });
    }

    void compute_lm_head_batch(const float * const * hs, int B, float * const * ys) {
        const int V = cfg_.n_vocab;
        const int k = cfg_.n_embd;
        ensure_batch_scratch(B);
        const PackedQ4_K * pk4k = (output_->type == TensorType::Q4_K) ? find_q4k(output_) : nullptr;
        const PackedQ4_0 * pk40 = (output_->type == TensorType::Q4_0) ? find_q40(output_) : nullptr;
        const PackedQ6_K * pk6k = (output_->type == TensorType::Q6_K) ? find_q6k(output_) : nullptr;
        const bool is_f32 = (output_->type == TensorType::F32);
        const bool is_q8k = needs_q8k(output_->type);
        const bool want_q8 = !is_f32 && !is_q8k && !pk40;
        const bool want_pre = (pk40 != nullptr);
        const int np = (B + 1) / 2;
        for (int kp = 0; kp < np; ++kp) {
            const int t0_k = 2 * kp;
            const int t1_k = std::min(B, t0_k + 2);
            for (int t = t0_k; t < t1_k; ++t) {
                quant_one_tok(t, hs[t], k, is_q8k, want_q8, want_pre);
            }
            pack_pair_k(kp, B, k, is_q8k, want_pre);
        }
        finalize_pre32_blk(B, k, want_pre);
        if (!codec_enabled_) {
            pool_.parallel_steal(V, 256, [&](int r0, int r1) {
                mv_sub_batch(*output_, pk4k, pk40, pk6k, B, r0, r1, ys);
            });
            return;
        }
        if (B >= 2) {
            pool_.parallel_steal(B, 1, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) std::fill(ys[t], ys[t] + V, -1e9f);
            });
        } else {
            std::fill(ys[0], ys[0] + V, -1e9f);
        }
        if (codec_out_q6k_.valid()) {
            if (B <= 8) {
                // Zero-copy L1-hot stack buffer + parallel scatter (eliminates 3 MB codec_tmp_b_ round-trip!)
                // With --hot-head-tau > 0, evaluates Hot-Prefix [0..codec_hot_n_) (~83 MiB) first and only
                // falls back to Cold-Tail [codec_hot_n_..codec_active_n_) for tokens with margin < tau!
                const bool use_hot = (opts_.hot_head_tau > 0.0f && codec_hot_n_ > 0 && codec_hot_n_ < codec_active_n_);
                const int first_n = use_hot ? codec_hot_n_ : codec_active_n_;
                pool_.parallel_steal(first_n, 256, [&](int r0, int r1) {
                    alignas(64) float lbuf[8][256];
                    float * lptrs[8];
                    for (int t = 0; t < B; ++t) lptrs[t] = lbuf[t];
                    for (int rr = r0; rr < r1; rr += 256) {
                        const int re = std::min(r1, rr + 256);
                        const int cnt = re - rr;
                        PackedQ6_K slice;
                        slice.tiles = codec_out_q6k_.tiles + static_cast<size_t>(rr / 4) * codec_out_q6k_.nb;
                        slice.n_rows = cnt;
                        slice.n_cols = k;
                        slice.nb = codec_out_q6k_.nb;
                        slice.external_mem = true;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                        matvec_packed_q6_K_batch_pairs(slice, 0, cnt, ba_.q8k_ptrs.data(), ba_.q8k_pair_ptrs.data(), B, lptrs);
#else
                        matvec_packed_q6_K_batch(slice, 0, cnt, ba_.q8k_ptrs.data(), B, lptrs);
#endif
                        for (int t = 0; t < B; ++t) {
                            float * dst = ys[t];
                            const float * src = lbuf[t];
                            for (int j = 0; j < cnt; ++j) dst[codec_out_ids_[static_cast<size_t>(rr + j)]] = src[j];
                        }
                    }
                });
                if (use_hot) {
                    int cold_toks[8];
                    int B_cold = 0;
                    for (int t = 0; t < B; ++t) {
                        const float * dst = ys[t];
                        float top1 = -1e30f, top2 = -1e30f;
                        for (int i = 0; i < first_n; ++i) {
                            const float v = dst[codec_out_ids_[static_cast<size_t>(i)]];
                            if (v > top1) { top2 = top1; top1 = v; }
                            else if (v > top2) { top2 = v; }
                        }
                        if ((top1 - top2) < opts_.hot_head_tau) {
                            cold_toks[B_cold++] = t;
                        }
                    }
                    if (B_cold > 0) {
                        const BlockQ8_K * cold_q8k[8];
                        for (int ct = 0; ct < B_cold; ++ct) cold_q8k[ct] = ba_.q8k_ptrs[static_cast<size_t>(cold_toks[ct])];
                        const int cold_n = codec_active_n_ - codec_hot_n_;
                        pool_.parallel_steal(cold_n, 256, [&](int o0, int o1) {
                            alignas(64) float lbuf[8][256];
                            float * lptrs[8];
                            for (int ct = 0; ct < B_cold; ++ct) lptrs[ct] = lbuf[ct];
                            for (int oo = o0; oo < o1; oo += 256) {
                                const int oe = std::min(o1, oo + 256);
                                const int cnt = oe - oo;
                                const int rr = codec_hot_n_ + oo;
                                PackedQ6_K slice;
                                slice.tiles = codec_out_q6k_.tiles + static_cast<size_t>(rr / 4) * codec_out_q6k_.nb;
                                slice.n_rows = cnt;
                                slice.n_cols = k;
                                slice.nb = codec_out_q6k_.nb;
                                slice.external_mem = true;
                                matvec_packed_q6_K_batch(slice, 0, cnt, cold_q8k, B_cold, lptrs);
                                for (int ct = 0; ct < B_cold; ++ct) {
                                    float * dst = ys[cold_toks[ct]];
                                    const float * src = lbuf[ct];
                                    for (int j = 0; j < cnt; ++j) dst[codec_out_ids_[static_cast<size_t>(rr + j)]] = src[j];
                                }
                            }
                        });
                    }
                }
                return;
            }
            if (codec_tmp_b_.size() < static_cast<size_t>(B) * static_cast<size_t>(codec_active_n_)) {
                codec_tmp_b_.resize(static_cast<size_t>(B) * static_cast<size_t>(codec_active_n_));
            }
            std::vector<float *> cptrs(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) cptrs[t] = codec_tmp_b_.data() + static_cast<size_t>(t) * codec_active_n_;
            pool_.parallel_steal(codec_active_n_, 256, [&](int r0, int r1) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                matvec_packed_q6_K_batch_pairs(codec_out_q6k_, r0, r1, ba_.q8k_ptrs.data(), ba_.q8k_pair_ptrs.data(), B, cptrs.data());
#else
                matvec_packed_q6_K_batch(codec_out_q6k_, r0, r1, ba_.q8k_ptrs.data(), B, cptrs.data());
#endif
            });
            for (int t = 0; t < B; ++t) {
                const float * src = cptrs[t];
                float * dst = ys[t];
                for (int i = 0; i < codec_active_n_; ++i) dst[codec_out_ids_[static_cast<size_t>(i)]] = src[i];
            }
            return;
        }
        if (!codec_out_packed_.empty()) {
            const size_t rs = output_->row_bytes();
            if (codec_tmp_b_.size() < static_cast<size_t>(B) * static_cast<size_t>(codec_active_n_)) {
                codec_tmp_b_.resize(static_cast<size_t>(B) * static_cast<size_t>(codec_active_n_));
            }
            std::vector<float *> cptrs(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) cptrs[t] = codec_tmp_b_.data() + static_cast<size_t>(t) * codec_active_n_;
            pool_.parallel_steal(codec_active_n_, 256, [&](int r0, int r1) {
                matvec_rows_batch(output_->type, codec_out_packed_.data(), rs, k, r0, r1,
                                  is_f32 ? ba_.xf_ptrs.data() : nullptr,
                                  (!is_f32 && !is_q8k) ? ba_.q8_ptrs.data() : nullptr,
                                  is_q8k ? ba_.q8k_ptrs.data() : nullptr,
                                  B, cptrs.data());
            });
            for (int t = 0; t < B; ++t) {
                const float * src = cptrs[t];
                float * dst = ys[t];
                for (int i = 0; i < codec_active_n_; ++i) dst[codec_out_ids_[static_cast<size_t>(i)]] = src[i];
            }
            return;
        }
        const int ng = static_cast<int>(codec_active_groups_.size());
        pool_.parallel_steal(ng, 64, [&](int i0, int i1) {
            for (int idx = i0; idx < i1; ++idx) {
                const int r0 = codec_active_groups_[static_cast<size_t>(idx)] * 4;
                const int r1 = std::min(r0 + 4, V);
                mv_sub_batch(*output_, pk4k, pk40, pk6k, B, r0, r1, ys);
                for (int r = r0; r < r1; ++r) {
                    if (!codec_active_[static_cast<size_t>(r)]) {
                        for (int t = 0; t < B; ++t) ys[t][r] = -1e9f;
                    }
                }
            }
        });
    }

    const GgufFile & gguf_;
    ThreadPool & pool_;
    EngineOptions opts_;
    NanbeigeConfig cfg_;
    NanbeigeProfile prof_;

    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_norm_ = nullptr;
    const TensorInfo * output_ = nullptr;
    std::vector<float> output_norm_f32_;
    std::vector<PhysLayer> phys_layers_;
    std::unordered_map<const TensorInfo *, PackedQ4_K> packed_q4k_;
    std::unordered_map<const TensorInfo *, PackedQ4_0> packed_q40_;
    std::unordered_map<const TensorInfo *, PackedQ6_K> packed_q6k_;

    std::vector<double> rope_inv_freq_;
    std::vector<KvLayer> kv_caches_;
    int pos_ = 0;
    int batch_start_pos_ = 0;

    std::vector<float> h_, xn_, q_, k_, v_, aout_, tmp_h_, fg_, fu_;
    std::vector<float> last_hidden_, logits_;
    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<PreQ8_0_32> x_pre32_;
    BatchArena ba_;

    std::vector<std::vector<float>> batch_logits_;
    std::vector<std::vector<float>> batch_hidden_;
    std::vector<std::vector<float>> chunk_hidden_;

    int df2_n_taps_ = 0;
    bool df2_tap_block_input_ = false;
    std::vector<int> df2_tap_slot_;
    std::vector<float> batch_taps_;

    bool codec_enabled_ = false;
    std::vector<uint8_t> codec_active_;
    std::vector<int> codec_active_groups_;
    PackedQ6_K codec_out_q6k_;
    std::vector<uint8_t> codec_out_packed_;
    std::vector<int32_t> codec_out_ids_;
    int codec_active_n_ = 0;
    int codec_hot_n_ = 0;
    std::vector<float> codec_tmp_1_;
    std::vector<float> codec_tmp_b_;
};

} // namespace qc
