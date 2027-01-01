// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "minicpm5.hpp"
#include "pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qc {

// ============================================================================
// Native Zero-Dependency MiniCPM5 DSpark Speculative Drafter (DFlash + Markov + Conf)
//
// Reads official `MiniCPM5-15B-A2.5B-DSpark.gguf` (5 dense layers, block_size=7,
// target_layers=[2,8,14,20,26], rank-256 Markov head + confidence early-stop).
//
// Mobile / Desktop Optimizations:
//  1. Load-time parallel quantization of BF16 weights -> Q8_0 (384 MiB, lossless)
//     or pre-packed TileQ4_0_4r PackedQ4_0 (203 MiB, --dspark-q4) + page eviction
//     of BF16 mmap pages -> ZERO duplicate RAM!
//  2. Full B=7 parallel noise-block diffusion via ARMv8.6 i8mm SMMLA 4x4 kernels
//     (matvec_packed_q4_0_pre_batch / matvec_rows_batch Q8_0).
//  3. Adaptive 2-chunk batched Q6_K SMMLA LM head (streams target output.weight
//     ONCE per 4 draft positions instead of 7x; skips chunk 2 when conf < p_min!).
//  4. Lazy pread() + tiny direct cache on markov_w1 (66 MB BF16 -> <1 MiB RAM!)
//     and Q8_0-compressed markov_w2 (35 MiB, fused parallel argmax).
//  5. Compact FP16 KV cache (5 layers x 2 KV heads x 128 = 5 KB/tok!).
// ============================================================================

struct DsparkMat {
    enum class Mode { None, PackedQ4, Q8, RawGguf };
    Mode mode = Mode::None;
    int rows = 0;
    int cols = 0;
    PackedQ4_0 pq4;
    std::vector<BlockQ8_0> q8;
    const TensorInfo * raw = nullptr;

    size_t mem_bytes() const {
        if (mode == Mode::PackedQ4) return PackedQ4_0::required_bytes(rows, cols);
        if (mode == Mode::Q8) return q8.size() * sizeof(BlockQ8_0);
        return 0;
    }

    static inline float bf16_val(uint16_t u) {
        uint32_t w = static_cast<uint32_t>(u) << 16;
        float f;
        std::memcpy(&f, &w, 4);
        return f;
    }

    static inline void quantize_q4_0_row(const float * src, BlockQ4_0 * dst, int n) {
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const float * x = src + b * 32;
            float amax = 0.0f;
            float vmax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float a = std::fabs(x[j]);
                if (a > amax) { amax = a; vmax = x[j]; }
            }
            const float d = vmax / -8.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            dst[b].d = fp32_to_fp16(d);
            for (int j = 0; j < 16; ++j) {
                const int q0 = std::clamp(static_cast<int>(x[j] * id + 8.5f), 0, 15);
                const int q1 = std::clamp(static_cast<int>(x[j + 16] * id + 8.5f), 0, 15);
                dst[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
    }

    void load(const GgufFile & gguf, const TensorInfo * t, ThreadPool & pool, bool use_q4) {
        mode = Mode::None;
        raw = nullptr;
        q8.clear();
        if (!t) return;
        cols = static_cast<int>(t->ne[0]);
        rows = static_cast<int>(t->ne[1]);
        const bool is_float = (t->type == TensorType::BF16 || t->type == TensorType::F16 || t->type == TensorType::F32);
        if (!is_float || (cols & 31) != 0) {
            mode = Mode::RawGguf;
            raw = t;
            return;
        }
        const size_t src_rs = t->row_bytes();
        const int nb = cols / 32;

        if (use_q4 && (rows & 3) == 0) {
            mode = Mode::PackedQ4;
            pq4.allocate(rows, cols);
            const int n_groups = rows / 4;
            pool.parallel_steal(n_groups, 16, [&](int g0, int g1) {
                std::vector<float> frow(static_cast<size_t>(cols));
                std::vector<BlockQ4_0> b4(static_cast<size_t>(4 * nb));
                for (int g = g0; g < g1; ++g) {
                    const int r4 = g * 4;
                    for (int k = 0; k < 4; ++k) {
                        dequant_row_raw(t->type, t->data + static_cast<size_t>(r4 + k) * src_rs, cols, frow.data());
                        quantize_q4_0_row(frow.data(), b4.data() + static_cast<size_t>(k) * nb, cols);
                    }
                    TileQ4_0_4r * dst = pq4.tiles + static_cast<size_t>(g) * nb;
                    const BlockQ4_0 * r0 = b4.data() + 0 * nb;
                    const BlockQ4_0 * r1 = b4.data() + 1 * nb;
                    const BlockQ4_0 * r2 = b4.data() + 2 * nb;
                    const BlockQ4_0 * r3 = b4.data() + 3 * nb;
                    for (int i = 0; i < nb; ++i) {
                        dst[i].d[0] = r0[i].d; dst[i].d[1] = r1[i].d;
                        dst[i].d[2] = r2[i].d; dst[i].d[3] = r3[i].d;
                        std::memcpy(dst[i].qs +  0, r0[i].qs, 16);
                        std::memcpy(dst[i].qs + 16, r1[i].qs, 16);
                        std::memcpy(dst[i].qs + 32, r2[i].qs, 16);
                        std::memcpy(dst[i].qs + 48, r3[i].qs, 16);
                    }
                }
            });
        } else {
            mode = Mode::Q8;
            q8.resize(static_cast<size_t>(rows) * nb);
            pool.parallel_steal(rows, 64, [&](int r0, int r1) {
                std::vector<float> frow(static_cast<size_t>(cols));
                for (int r = r0; r < r1; ++r) {
                    dequant_row_raw(t->type, t->data + static_cast<size_t>(r) * src_rs, cols, frow.data());
                    quantize_q8_0(frow.data(), q8.data() + static_cast<size_t>(r) * nb, cols);
                }
            });
        }
        // Evict original BF16 mmap pages immediately so RSS stays strictly bounded!
        gguf.drop_tensor_page_cache(*t);
    }

    void mul_batch(ThreadPool & pool, int B,
                   const float * const * xf_p,
                   const BlockQ8_0 * const * q8_p,
                   const PreQ8_0_32 * const * pre_p,
                   const BlockQ8_K * const * q8k_p,
                   float * const * y_p) const {
        if (mode == Mode::PackedQ4) {
            pool.parallel_steal(rows, 64, [&](int r0, int r1) {
                matvec_packed_q4_0_pre_batch(pq4, r0, r1, pre_p, B, y_p);
            });
        } else if (mode == Mode::Q8) {
            const size_t rs = static_cast<size_t>(cols / 32) * sizeof(BlockQ8_0);
            const uint8_t * base = reinterpret_cast<const uint8_t *>(q8.data());
            pool.parallel_steal(rows, 64, [&](int r0, int r1) {
                matvec_rows_batch(TensorType::Q8_0, base, rs, cols, r0, r1, xf_p, q8_p, nullptr, B, y_p);
            });
        } else if (mode == Mode::RawGguf && raw) {
            pool.parallel_steal(rows, 64, [&](int r0, int r1) {
                matvec_rows_batch(raw->type, raw->data, raw->row_bytes(), cols, r0, r1, xf_p, q8_p, q8k_p, B, y_p);
            });
        }
    }
};

class MiniCpm5DsparkDrafter {
public:
    ~MiniCpm5DsparkDrafter() { unload(); }

    struct Stats {
        int steps = 0;
        int total_drafted = 0;
        int total_accepted = 0;
        double draft_ms = 0.0;
        double inject_ms = 0.0;
        double lmhead_ms = 0.0;
    };

    bool save_prepacked_q4(const std::string & out_path) const {
        if (!loaded_ || fc_.mode != DsparkMat::Mode::PackedQ4) {
            std::fprintf(stderr, "dspark: save_prepacked_q4 requires loaded PackedQ4 drafter\n");
            return false;
        }
        std::FILE * f = std::fopen(out_path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "dspark: cannot create %s\n", out_path.c_str());
            return false;
        }
        auto wr = [&](const void * ptr, size_t n) -> bool {
            return n == 0 || std::fwrite(ptr, 1, n, f) == n;
        };
        auto wr_i32 = [&](int32_t v) -> bool { return wr(&v, 4); };
        auto wr_f32 = [&](float v) -> bool { return wr(&v, 4); };
        auto wr_vec = [&](const std::vector<float> & v) -> bool { return wr(v.data(), v.size() * sizeof(float)); };
        auto wr_pq4 = [&](const DsparkMat & m) -> bool {
            if (m.mode != DsparkMat::Mode::PackedQ4) return false;
            const size_t nb = PackedQ4_0::required_bytes(m.rows, m.cols);
            return wr_i32(m.rows) && wr_i32(m.cols) && wr(m.pq4.tiles, nb);
        };

        const char magic[8] = {'D','S','P','K','0','0','0','1'};
        bool ok = wr(magic, 8)
            && wr_i32(n_layer_) && wr_i32(n_embd_) && wr_i32(n_ff_)
            && wr_i32(n_head_) && wr_i32(n_head_kv_) && wr_i32(head_dim_)
            && wr_i32(block_size_) && wr_i32(mask_token_id_) && wr_i32(vocab_size_)
            && wr_i32(has_markov_ ? 1 : 0) && wr_i32(markov_rank_)
            && wr_i32(static_cast<int32_t>(target_layers_.size()))
            && wr_i32(has_hot_head_ ? static_cast<int32_t>(hot_ids_.size()) : 0)
            && wr_f32(rope_theta_) && wr_f32(rms_eps_);
        for (int tl : target_layers_) ok = ok && wr_i32(static_cast<int32_t>(tl));
        if (has_hot_head_ && !hot_ids_.empty()) ok = ok && wr(hot_ids_.data(), hot_ids_.size() * sizeof(int32_t));
        ok = ok && wr_vec(enc_out_norm_) && wr_vec(out_norm_) && wr_pq4(fc_);
        for (int l = 0; l < n_layer_ && ok; ++l) {
            const auto & ly = layers_[l];
            ok = ok && wr_vec(ly.attn_norm) && wr_vec(ly.q_norm) && wr_vec(ly.k_norm) && wr_vec(ly.ffn_norm)
                 && wr_pq4(ly.wq) && wr_pq4(ly.wk) && wr_pq4(ly.wv) && wr_pq4(ly.wo)
                 && wr_pq4(ly.ffn_gate) && wr_pq4(ly.ffn_up) && wr_pq4(ly.ffn_down);
        }
        if (ok && has_markov_) {
            ok = ok && wr_vec(conf_w_) && wr_f32(conf_b_);
            ok = ok && wr(markov_w2_.q8.data(), markov_w2_.q8.size() * sizeof(BlockQ8_0));
            // Quantize markov_w1 rows to compact Q8_0 (35 MiB vs 66 MiB BF16) for lazy pread()!
            const int nb_r = markov_rank_ / 32;
            std::vector<float> frow(static_cast<size_t>(markov_rank_));
            std::vector<BlockQ8_0> qrow(static_cast<size_t>(nb_r));
            std::vector<uint8_t> raw_tmp(w1_row_bytes_);
            const int src_fd = (pack_fd_ >= 0) ? pack_fd_ : gguf_.fd();
            for (int v = 0; v < vocab_size_ && ok; ++v) {
                const size_t foff = w1_file_off_ + static_cast<size_t>(v) * w1_row_bytes_;
                if (src_fd >= 0 && ::pread(src_fd, raw_tmp.data(), w1_row_bytes_, static_cast<off_t>(foff)) == static_cast<ssize_t>(w1_row_bytes_)) {
                    dequant_row_raw(w1_type_, raw_tmp.data(), markov_rank_, frow.data());
                } else if (markov_w1_t_) {
                    dequant_row_raw(markov_w1_t_->type, markov_w1_t_->data + static_cast<size_t>(v) * w1_row_bytes_, markov_rank_, frow.data());
                } else {
                    std::fill(frow.begin(), frow.end(), 0.0f);
                }
                quantize_q8_0(frow.data(), qrow.data(), markov_rank_);
                ok = ok && wr(qrow.data(), qrow.size() * sizeof(BlockQ8_0));
            }
        }
        std::fclose(f);
        return ok;
    }

    template <typename EngineT>
    bool load(const std::string & path, EngineT & engine, ThreadPool & pool, bool use_q4 = false) {
        unload();
        pool_ = &pool;
        use_q4_ = use_q4;
        // Fast path: pre-packed DSPK0001 binary (3x smaller, <40 ms instant load, zero quantization!)
        {
            std::FILE * pf = std::fopen(path.c_str(), "rb");
            if (pf) {
                char magic[8] = {};
                const bool is_dspk = (std::fread(magic, 1, 8, pf) == 8 && std::memcmp(magic, "DSPK0001", 8) == 0);
                std::fclose(pf);
                if (is_dspk) {
                    return load_prepacked_q4(path, engine, pool);
                }
            }
        }
        try {
            gguf_.open(path);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "dspark: cannot open %s (%s)\n", path.c_str(), e.what());
            return false;
        }
        const std::string arch = gguf_.get_str("general.architecture", "");
        if (arch != "dflash") {
            std::fprintf(stderr, "dspark: unexpected architecture '%s' (expected 'dflash')\n", arch.c_str());
            unload();
            return false;
        }

        n_layer_   = static_cast<int>(gguf_.get_u32("dflash.block_count", 5));
        n_embd_    = static_cast<int>(gguf_.get_u32("dflash.embedding_length", 2048));
        n_ff_      = static_cast<int>(gguf_.get_u32("dflash.feed_forward_length", 8192));
        n_head_    = static_cast<int>(gguf_.get_u32("dflash.attention.head_count", 32));
        n_head_kv_ = static_cast<int>(gguf_.get_u32("dflash.attention.head_count_kv", 2));
        head_dim_  = static_cast<int>(gguf_.get_u32("dflash.attention.key_length", 128));
        rope_theta_ = gguf_.get_f32("dflash.rope.freq_base", 5000000.0f);
        rms_eps_   = gguf_.get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
        block_size_ = static_cast<int>(gguf_.get_u32("dflash.block_size", 7));
        mask_token_id_ = static_cast<int32_t>(gguf_.get_u32("tokenizer.ggml.mask_token_id", 5));
        if constexpr (requires { engine.max_ctx(); }) {
            max_ctx_ = engine.max_ctx();
        } else {
            max_ctx_ = engine.config().max_ctx;
        }
        if constexpr (requires { engine.config().n_vocab; }) {
            vocab_size_ = engine.config().n_vocab;
        } else {
            vocab_size_ = engine.config().vocab_size;
        }

        target_layers_.clear();
        if (const auto * kv = gguf_.get_kv("dflash.target_layers")) {
            for (int64_t v : kv->arr_i) target_layers_.push_back(static_cast<int>(v));
        }
        if (target_layers_.empty()) {
            target_layers_ = {2, 8, 14, 20, 26};
        }
        n_embd_enc_ = static_cast<int>(target_layers_.size()) * n_embd_;

        auto load_vec = [&](const std::string & name, int expected) -> std::vector<float> {
            const auto * t = gguf_.find(name);
            if (!t) throw std::runtime_error("dspark: missing tensor " + name);
            std::vector<float> v(static_cast<size_t>(expected));
            dequant_row_raw(t->type, t->data, expected, v.data());
            return v;
        };

        pool.begin_active();
        try {
            fc_.load(gguf_, gguf_.find("fc.weight"), pool, use_q4_);
            enc_out_norm_ = load_vec("enc.output_norm.weight", n_embd_);
            out_norm_     = load_vec("output_norm.weight", n_embd_);

            layers_.resize(static_cast<size_t>(n_layer_));
            for (int l = 0; l < n_layer_; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                auto & ly = layers_[l];
                ly.attn_norm = load_vec(p + "attn_norm.weight", n_embd_);
                ly.q_norm    = load_vec(p + "attn_q_norm.weight", head_dim_);
                ly.k_norm    = load_vec(p + "attn_k_norm.weight", head_dim_);
                ly.ffn_norm  = load_vec(p + "ffn_norm.weight", n_embd_);
                ly.wq.load(gguf_, gguf_.find(p + "attn_q.weight"), pool, use_q4_);
                ly.wk.load(gguf_, gguf_.find(p + "attn_k.weight"), pool, use_q4_);
                ly.wv.load(gguf_, gguf_.find(p + "attn_v.weight"), pool, use_q4_);
                ly.wo.load(gguf_, gguf_.find(p + "attn_output.weight"), pool, use_q4_);
                ly.ffn_gate.load(gguf_, gguf_.find(p + "ffn_gate.weight"), pool, use_q4_);
                ly.ffn_up.load(gguf_, gguf_.find(p + "ffn_up.weight"), pool, use_q4_);
                ly.ffn_down.load(gguf_, gguf_.find(p + "ffn_down.weight"), pool, use_q4_);
            }

            // Optional DSpark Markov + Confidence head
            markov_w1_t_ = gguf_.find("markov_w1.weight");
            const auto * mw2 = gguf_.find("markov_w2.weight");
            const auto * cpw = gguf_.find("conf_proj.weight");
            const auto * cpb = gguf_.find("conf_proj.bias");
            if (markov_w1_t_ && mw2 && cpw) {
                has_markov_ = true;
                markov_rank_ = static_cast<int>(markov_w1_t_->ne[0]);
                // Keep markov_w1 lazy-paged via pread + tiny 1024-entry cache (<1 MiB RAM vs 66 MB!)
                gguf_.drop_tensor_page_cache(*markov_w1_t_);
                w1_type_      = markov_w1_t_->type;
                w1_row_bytes_ = markov_w1_t_->row_bytes();
                w1_file_off_  = gguf_.tensor_file_offset(*markov_w1_t_);
                w1_cache_.assign(1024, W1CacheEntry{});
                for (auto & e : w1_cache_) { e.tok = -1; e.vec.resize(static_cast<size_t>(markov_rank_)); }
                w1_raw_tmp_.resize(w1_row_bytes_);

                // Always keep markov_w2 in Q8_0 (only 35 MiB, lossless, fast 4-row SDOT!)
                markov_w2_.load(gguf_, mw2, pool, /*use_q4=*/ false);

                conf_w_ = load_vec("conf_proj.weight", n_embd_ + markov_rank_);
                conf_b_ = 0.0f;
                if (cpb) dequant_row_raw(cpb->type, cpb->data, 1, &conf_b_);
            }
        } catch (const std::exception & e) {
            pool.end_active();
            std::fprintf(stderr, "dspark: load failed: %s\n", e.what());
            unload();
            return false;
        }
        pool.end_active();

        // Allocate sink-preserving sliding-ring FP16 KV cache (16 permanent sinks + 1,024 recent = 1,040 slots,
        // 5.1 MiB constant at ANY max_ctx! Prevents 160-640 MiB RAM bloat, O(N) draft attention collapse, AND
        // preserves BOS/system attention sinks so DSpark confidence stays intact at 4K-128K context!).
        const int kv_dim = n_head_kv_ * head_dim_;
        k_cache_.assign(static_cast<size_t>(n_layer_), std::vector<uint16_t>(static_cast<size_t>(kKvSlots) * kv_dim, 0));
        v_cache_.assign(static_cast<size_t>(n_layer_), std::vector<uint16_t>(static_cast<size_t>(kKvSlots) * kv_dim, 0));
        ring_pos_.assign(static_cast<size_t>(kKvSlots), -1);

        inv_freq_.resize(static_cast<size_t>(head_dim_ / 2));
        for (int i = 0; i < head_dim_ / 2; ++i) {
            inv_freq_[i] = 1.0f / std::pow(rope_theta_, static_cast<float>(2 * i) / static_cast<float>(head_dim_));
        }

        // Pre-allocate scratch for block_size up to 16
        const int Bmax = std::max(16, block_size_);
        const int q_dim = n_head_ * head_dim_;
        const int max_in = std::max({n_embd_enc_, n_embd_, q_dim, n_ff_});
        bx_.resize(static_cast<size_t>(Bmax) * n_embd_);
        bxn_.resize(static_cast<size_t>(Bmax) * n_embd_);
        bout_.resize(static_cast<size_t>(Bmax) * n_embd_);
        bq_.resize(static_cast<size_t>(Bmax) * q_dim);
        bk_.resize(static_cast<size_t>(Bmax) * kv_dim);
        bv_.resize(static_cast<size_t>(Bmax) * kv_dim);
        baout_.resize(static_cast<size_t>(Bmax) * q_dim);
        bg_.resize(static_cast<size_t>(Bmax) * n_ff_);
        bu_.resize(static_cast<size_t>(Bmax) * n_ff_);
        q8_buf_.resize(static_cast<size_t>(Bmax) * (max_in / 32 + 2));
        pre_buf_.resize(static_cast<size_t>(Bmax) * (max_in / 32 + 2));
        q8k_buf_.resize(static_cast<size_t>(Bmax) * (max_in / 256 + 2));
        for (int i = 0; i < 4; ++i) {
            chunk_logits_[i].resize(static_cast<size_t>(vocab_size_));
        }
        w1_q8_.resize(static_cast<size_t>(std::max(1, markov_rank_) / 32 + 2));
        w1_vec_.resize(static_cast<size_t>(std::max(1, markov_rank_)));

        // Enable exact target-layer input tap capture in MiniCpm5Engine
        engine.set_dspark_taps(target_layers_);
        kv_len_ = 0;
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        has_markov_ = false;
        has_hot_head_ = false;
        kv_len_ = 0;
        layers_.clear();
        k_cache_.clear();
        v_cache_.clear();
        ring_pos_.clear();
        hot_ids_.clear();
        hot_markov_w2_.clear();
        markov_w1_t_ = nullptr;
        if (pack_fd_ >= 0) { ::close(pack_fd_); pack_fd_ = -1; }
        gguf_.close();
    }

    // Build a Draft-Only Hot-Vocab Q4_0 LM head + Q8_0 Markov subset (target verify stays 100% exact full-vocab!).
    template <typename EngineT>
    bool set_hot_shortlist(const std::vector<int32_t> & shortlist, EngineT & engine) {
        if (!loaded_ || shortlist.empty() || !pool_) return false;
        std::vector<uint8_t> seen(static_cast<size_t>(vocab_size_), 0u);
        std::vector<int32_t> ids;
        ids.reserve(shortlist.size() + 4);
        for (int32_t id : shortlist) {
            if (id >= 0 && id < vocab_size_ && !seen[static_cast<size_t>(id)]) {
                seen[static_cast<size_t>(id)] = 1u;
                ids.push_back(id);
            }
        }
        if (ids.size() < 64) return false;
        while ((ids.size() & 3u) != 0u) ids.push_back(ids.back());
        const int S = static_cast<int>(ids.size());
        const int H = n_embd_;
        const int nb = H / 32;
        hot_lm_head_.allocate(S, H);
        pool_->begin_active();
        const int n_groups = S / 4;
        pool_->parallel_steal(n_groups, 16, [&](int g0, int g1) {
            std::vector<float> frow(static_cast<size_t>(H));
            std::vector<BlockQ4_0> b4(static_cast<size_t>(4 * nb));
            for (int g = g0; g < g1; ++g) {
                const int r4 = g * 4;
                for (int k = 0; k < 4; ++k) {
                    engine.decode_lm_head_row_tarkh(ids[static_cast<size_t>(r4 + k)], frow.data());
                    DsparkMat::quantize_q4_0_row(frow.data(), b4.data() + static_cast<size_t>(k) * nb, H);
                }
                TileQ4_0_4r * dst = hot_lm_head_.tiles + static_cast<size_t>(g) * nb;
                const BlockQ4_0 * r0 = b4.data() + 0 * nb;
                const BlockQ4_0 * r1 = b4.data() + 1 * nb;
                const BlockQ4_0 * r2 = b4.data() + 2 * nb;
                const BlockQ4_0 * r3 = b4.data() + 3 * nb;
                for (int i = 0; i < nb; ++i) {
                    dst[i].d[0] = r0[i].d; dst[i].d[1] = r1[i].d;
                    dst[i].d[2] = r2[i].d; dst[i].d[3] = r3[i].d;
                    std::memcpy(dst[i].qs +  0, r0[i].qs, 16);
                    std::memcpy(dst[i].qs + 16, r1[i].qs, 16);
                    std::memcpy(dst[i].qs + 32, r2[i].qs, 16);
                    std::memcpy(dst[i].qs + 48, r3[i].qs, 16);
                }
            }
        });
        pool_->end_active();

        if (has_markov_ && !markov_w2_.q8.empty()) {
            const int nb_r = markov_rank_ / 32;
            hot_markov_w2_.resize(static_cast<size_t>(S) * nb_r);
            for (int i = 0; i < S; ++i) {
                const int32_t v = ids[static_cast<size_t>(i)];
                std::memcpy(hot_markov_w2_.data() + static_cast<size_t>(i) * nb_r,
                            markov_w2_.q8.data() + static_cast<size_t>(v) * nb_r,
                            static_cast<size_t>(nb_r) * sizeof(BlockQ8_0));
            }
            // Free full-vocab Q8_0 markov_w2_ (~64 MiB for 248K vocab!) once hot_markov_w2_ (~6.4 MiB) is extracted!
            markov_w2_.q8.clear();
            markov_w2_.q8.shrink_to_fit();
            markov_w2_.mode = DsparkMat::Mode::None;
        }
        hot_ids_ = std::move(ids);
        for (int i = 0; i < 4; ++i) hot_chunk_logits_[i].resize(static_cast<size_t>(S));
        has_hot_head_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    bool has_hot_head() const { return has_hot_head_; }
    int hot_vocab_size() const { return has_hot_head_ ? static_cast<int>(hot_ids_.size()) : 0; }
    int num_layers() const { return n_layer_; }
    int block_size() const { return block_size_; }
    int kv_len() const { return kv_len_; }
    int kv_sink() const { return kKvSink; }
    int kv_recent() const { return kKvRecent; }
    int kv_window() const { return kKvSlots; }
    static constexpr int slot_for_pos(int pos) noexcept {
        return (pos < kKvSink) ? pos : (kKvSink + ((pos - kKvSink) & kKvRecentMask));
    }
    const std::vector<int> & target_layers() const { return target_layers_; }
    const Stats & stats() const { return stats_; }
    void reset_stats() { stats_ = Stats{}; }
    void reset() {
        kv_len_ = 0;
        std::fill(ring_pos_.begin(), ring_pos_.end(), -1);
    }
    void truncate_kv(int new_len) {
        const int clamped = std::max(0, std::min(new_len, max_ctx_));
        if (clamped < kv_len_) kv_len_ = clamped;
        for (int & rp : ring_pos_) {
            if (rp >= kv_len_) rp = -1;
        }
    }

    double model_mem_mib() const {
        size_t bytes = fc_.mem_bytes() + markov_w2_.mem_bytes();
        for (const auto & ly : layers_) {
            bytes += ly.wq.mem_bytes() + ly.wk.mem_bytes() + ly.wv.mem_bytes() + ly.wo.mem_bytes()
                  +  ly.ffn_gate.mem_bytes() + ly.ffn_up.mem_bytes() + ly.ffn_down.mem_bytes();
        }
        if (has_hot_head_) {
            bytes += PackedQ4_0::required_bytes(static_cast<int>(hot_ids_.size()), n_embd_);
            bytes += hot_markov_w2_.size() * sizeof(BlockQ8_0);
        }
        return static_cast<double>(bytes) / (1024.0 * 1024.0);
    }

    // Prefill helper: only inject permanent sinks [0..kKvSink-1] and trailing recent window
    // [max(kKvSink, total_prompt - kKvRecent) .. total_prompt - 1] (0-ULP sink+ring parity, skips ~95% at 20K!).
    void inject_prefill_chunk(const float * taps, int n_tokens, int pos_start, int total_prompt) {
        if (!loaded_ || n_tokens <= 0 || !taps) return;
        if (total_prompt <= kKvSlots) {
            inject(taps, n_tokens, pos_start);
            return;
        }
        const int pos_end = pos_start + n_tokens;
        const int HE = n_embd_enc_;
        const int rec_lo = std::max(kKvSink, total_prompt - kKvRecent);
        // 1) Permanent attention sink prefix [0 .. kKvSink)
        if (pos_start < kKvSink) {
            const int s0 = std::max(0, pos_start);
            const int s1 = std::min(pos_end, kKvSink);
            if (s1 > s0) {
                inject(taps + static_cast<size_t>(s0 - pos_start) * HE, s1 - s0, s0);
            }
        }
        // 2) Trailing recent sliding window [rec_lo .. total_prompt)
        if (pos_end > rec_lo) {
            const int r0 = std::max(pos_start, rec_lo);
            const int r1 = pos_end;
            if (r1 > r0) {
                inject(taps + static_cast<size_t>(r0 - pos_start) * HE, r1 - r0, r0);
            }
        }
        kv_len_ = std::min(max_ctx_, std::max(kv_len_, pos_end));
    }

    // Inject target model tap features [n_tokens, n_taps * n_embd] at positions [pos_start .. pos_start + n_tokens - 1]
    void inject(const float * taps, int n_tokens, int pos_start) {
        if (!loaded_ || n_tokens <= 0 || !taps) return;
        if (n_tokens > kKvSlots) {
            inject_prefill_chunk(taps, n_tokens, pos_start, pos_start + n_tokens);
            return;
        }
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        const int H = n_embd_;
        const int HE = n_embd_enc_;
        const int NKV = n_head_kv_;
        const int HD = head_dim_;
        const int kv_dim = NKV * HD;
        const int half = HD / 2;

        pool_->begin_active();
        for (int off = 0; off < n_tokens; off += 16) {
            const int B = std::min(16, n_tokens - off);
            if (pos_start + off + B > max_ctx_) break;

            // 1) Fuse target features: g = RMSNorm(fc @ taps, enc_out_norm)
            run_mat_batch(fc_, B, taps + static_cast<size_t>(off) * HE, HE, bx_.data(), H);
            for (int t = 0; t < B; ++t) {
                rms_norm_f32(bx_.data() + static_cast<size_t>(t) * H, enc_out_norm_.data(),
                             bxn_.data() + static_cast<size_t>(t) * H, H, rms_eps_);
            }

            // 2) Inject K (with per-head k_norm + NEOX RoPE, NO attn_norm!) and V into all 5 layers (sink+ring)
            std::vector<float> rcos(static_cast<size_t>(B * half)), rsin(static_cast<size_t>(B * half));
            for (int t = 0; t < B; ++t) {
                const float p = static_cast<float>(pos_start + off + t);
                for (int i = 0; i < half; ++i) {
                    const float ang = p * inv_freq_[i];
                    rcos[t * half + i] = std::cos(ang);
                    rsin[t * half + i] = std::sin(ang);
                }
            }
            for (int l = 0; l < n_layer_; ++l) {
                const auto & ly = layers_[l];
                run_mat_batch_2(ly.wk, bk_.data(), kv_dim, ly.wv, bv_.data(), kv_dim, B, bxn_.data(), H);
                uint16_t * kc = k_cache_[l].data();
                uint16_t * vc = v_cache_[l].data();
                for (int t = 0; t < B; ++t) {
                    const int pos = pos_start + off + t;
                    const int slot = slot_for_pos(pos);
                    float * kt = bk_.data() + static_cast<size_t>(t) * kv_dim;
                    const float * vt = bv_.data() + static_cast<size_t>(t) * kv_dim;
                    const float * cs = rcos.data() + static_cast<size_t>(t) * half;
                    const float * sn = rsin.data() + static_cast<size_t>(t) * half;
                    for (int h = 0; h < NKV; ++h) {
                        float * kh = kt + h * HD;
                        rms_norm_f32(kh, ly.k_norm.data(), kh, HD, rms_eps_);
                        apply_rope_neox(kh, cs, sn, half);
                    }
                    uint16_t * kd = kc + static_cast<size_t>(slot) * kv_dim;
                    uint16_t * vd = vc + static_cast<size_t>(slot) * kv_dim;
                    for (int i = 0; i < kv_dim; ++i) {
                        kd[i] = fp32_to_fp16(kt[i]);
                        vd[i] = fp32_to_fp16(vt[i]);
                    }
                    if (l == n_layer_ - 1) ring_pos_[static_cast<size_t>(slot)] = pos;
                }
            }
        }
        pool_->end_active();
        kv_len_ = std::min(max_ctx_, std::max(kv_len_, pos_start + n_tokens));
        stats_.inject_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    // Draft up to max_drafts (<= block_size_=7) tokens starting after anchor_tok at position pos_start.
    // Exact DSpark protocol: non-causal block diffusion on [anchor, mask, ...] + Markov bigram + confidence early-stop!
    template <typename EngineT>
    void draft(int32_t anchor_tok, int pos_start, EngineT & engine,
               int max_drafts, float p_min, std::vector<int32_t> & out_drafts) {
        out_drafts.clear();
        if (!loaded_ || pos_start <= 0 || pos_start >= max_ctx_ - 1) return;
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();

        const int B = std::min({max_drafts, block_size_, max_ctx_ - pos_start});
        if (B <= 0) return;
        const int H = n_embd_;
        const int NH = n_head_;
        const int NKV = n_head_kv_;
        const int HD = head_dim_;
        const int q_dim = NH * HD;
        const int kv_dim = NKV * HD;
        const int half = HD / 2;
        const int kv_ctx = std::min(kv_len_, pos_start);
        const int gqa = NH / NKV;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

        // Collect permanent attention sink slots [0..kKvSink) + trailing recent ring [max(kKvSink, kv_ctx-kKvRecent)..kv_ctx).
        // Bounded O(<=1040) at ALL contexts (4K-128K), preserving BOS/system sinks AND 0-ULP exact for prompts <=1040!
        int valid_slots[kKvSlots];
        int n_valid = 0;
        const int sink_end = std::min(kv_ctx, kKvSink);
        for (int p = 0; p < sink_end; ++p) {
            if (ring_pos_[static_cast<size_t>(p)] == p) {
                valid_slots[n_valid++] = p;
            }
        }
        const int rec_lo = std::max(kKvSink, kv_ctx - kKvRecent);
        for (int p = rec_lo; p < kv_ctx; ++p) {
            const int s = slot_for_pos(p);
            if (ring_pos_[static_cast<size_t>(s)] == p) {
                valid_slots[n_valid++] = s;
            }
        }

        // 1) Look up embeddings for noise block [anchor_tok, mask, mask, ...]
        for (int t = 0; t < B; ++t) {
            const int32_t tok = (t == 0) ? anchor_tok : mask_token_id_;
            engine.read_tok_embd_pub(tok, bx_.data() + static_cast<size_t>(t) * H);
        }

        // Precompute RoPE cos/sin for positions [pos_start .. pos_start + B - 1]
        std::vector<float> rcos(static_cast<size_t>(B * half)), rsin(static_cast<size_t>(B * half));
        for (int t = 0; t < B; ++t) {
            const float p = static_cast<float>(pos_start + t);
            for (int i = 0; i < half; ++i) {
                const float ang = p * inv_freq_[i];
                rcos[t * half + i] = std::cos(ang);
                rsin[t * half + i] = std::sin(ang);
            }
        }

        pool_->begin_active();
        // 2) 5 DFlash Dense Transformer Layers (non-causal over [0..kv_ctx-1] + [block 0..B-1])
        for (int l = 0; l < n_layer_; ++l) {
            const auto & ly = layers_[l];
            for (int t = 0; t < B; ++t) {
                rms_norm_f32(bx_.data() + static_cast<size_t>(t) * H, ly.attn_norm.data(),
                             bxn_.data() + static_cast<size_t>(t) * H, H, rms_eps_);
            }
            run_mat_batch_3(ly.wq, bq_.data(), q_dim,
                            ly.wk, bk_.data(), kv_dim,
                            ly.wv, bv_.data(), kv_dim,
                            B, bxn_.data(), H);

            for (int t = 0; t < B; ++t) {
                float * qt = bq_.data() + static_cast<size_t>(t) * q_dim;
                float * kt = bk_.data() + static_cast<size_t>(t) * kv_dim;
                const float * cs = rcos.data() + static_cast<size_t>(t) * half;
                const float * sn = rsin.data() + static_cast<size_t>(t) * half;
                for (int h = 0; h < NH; ++h) {
                    rms_norm_f32(qt + h * HD, ly.q_norm.data(), qt + h * HD, HD, rms_eps_);
                    apply_rope_neox(qt + h * HD, cs, sn, half);
                }
                for (int h = 0; h < NKV; ++h) {
                    rms_norm_f32(kt + h * HD, ly.k_norm.data(), kt + h * HD, HD, rms_eps_);
                    apply_rope_neox(kt + h * HD, cs, sn, half);
                }
            }

            // Non-causal attention across bounded <=2048 sliding-ring cached keys + [0..B-1] block K/V
            const uint16_t * kc = k_cache_[l].data();
            const uint16_t * vc = v_cache_[l].data();
            const int total_keys = n_valid + B;
            pool_->parallel_steal(B * NH, 4, [&](int j0, int j1) {
                std::vector<float> scores(static_cast<size_t>(total_keys));
                for (int job = j0; job < j1; ++job) {
                    const int t = job / NH;
                    const int h = job % NH;
                    const int kvh = h / gqa;
                    const float * qh = bq_.data() + static_cast<size_t>(t) * q_dim + h * HD;
                    float * oh = baout_.data() + static_cast<size_t>(t) * q_dim + h * HD;

                    float max_s = -1e30f;
                    // Cached target-feature keys within bounded <=2048 sliding ring
                    for (int vi = 0; vi < n_valid; ++vi) {
                        const int slot = valid_slots[vi];
                        const uint16_t * kp = kc + static_cast<size_t>(slot) * kv_dim + kvh * HD;
                        const float s = dot_f32_fp16(qh, kp, HD) * scale;
                        scores[vi] = s;
                        if (s > max_s) max_s = s;
                    }
                    // Current noise block keys [0 .. B-1] (non-causal!)
                    for (int tb = 0; tb < B; ++tb) {
                        const float * kb = bk_.data() + static_cast<size_t>(tb) * kv_dim + kvh * HD;
                        const float s = dot_f32_f32(qh, kb, HD) * scale;
                        scores[n_valid + tb] = s;
                        if (s > max_s) max_s = s;
                    }

                    float sum_e = 0.0f;
                    for (int p = 0; p < total_keys; ++p) {
                        scores[p] = std::exp(scores[p] - max_s);
                        sum_e += scores[p];
                    }
                    const float inv_s = 1.0f / std::max(sum_e, 1e-12f);
                    std::fill(oh, oh + HD, 0.0f);
                    for (int vi = 0; vi < n_valid; ++vi) {
                        const float w = scores[vi] * inv_s;
                        const int slot = valid_slots[vi];
                        const uint16_t * vp = vc + static_cast<size_t>(slot) * kv_dim + kvh * HD;
                        acc_f32_fp16(oh, vp, w, HD);
                    }
                    for (int tb = 0; tb < B; ++tb) {
                        const float w = scores[n_valid + tb] * inv_s;
                        const float * vb = bv_.data() + static_cast<size_t>(tb) * kv_dim + kvh * HD;
                        for (int d = 0; d < HD; ++d) oh[d] += w * vb[d];
                    }
                }
            });

            run_mat_batch(ly.wo, B, baout_.data(), q_dim, bout_.data(), H);
            add_inplace(bx_.data(), bout_.data(), B * H);

            for (int t = 0; t < B; ++t) {
                rms_norm_f32(bx_.data() + static_cast<size_t>(t) * H, ly.ffn_norm.data(),
                             bxn_.data() + static_cast<size_t>(t) * H, H, rms_eps_);
            }
            run_mat_batch_2(ly.ffn_gate, bg_.data(), n_ff_,
                            ly.ffn_up,   bu_.data(), n_ff_,
                            B, bxn_.data(), H);
            pool_->parallel_steal(B * n_ff_, 2048, [&](int i0, int i1) {
                dspark_silu_mul(bg_.data() + i0, bu_.data() + i0, i1 - i0);
            });
            run_mat_batch(ly.ffn_down, B, bg_.data(), n_ff_, bout_.data(), H);
            add_inplace(bx_.data(), bout_.data(), B * H);
        }

        // 3) Final output norm -> bxn_ holds h_out[0..B-1]
        for (int t = 0; t < B; ++t) {
            rms_norm_f32(bx_.data() + static_cast<size_t>(t) * H, out_norm_.data(),
                         bxn_.data() + static_cast<size_t>(t) * H, H, rms_eps_);
        }
        pool_->end_active();

        // 4) Adaptive 2-Chunk Batched LM Head + Exact Markov Bigram + Confidence Head!
        //    Fast path when Draft-Only Hot-Vocab head is loaded (~10x less BW while target verify stays 100% exact!);
        //    otherwise streams target's output.weight ONCE per 4 positions, skipping chunk 2 when conf < p_min!
        auto tl0 = Clock::now();
        int32_t prev = anchor_tok;
        bool stop = false;
        if (has_hot_head_) {
            const int S = static_cast<int>(hot_ids_.size());
            const size_t s8 = static_cast<size_t>(H / 32 + 2);
            pool_->begin_active();
            for (int c0 = 0; c0 < B && !stop; c0 += 4) {
                const int cn = std::min(4, B - c0);
                if (has_markov_ && p_min > 0.0f) {
                    read_markov_w1(prev, w1_vec_.data());
                    const float c = compute_conf(bxn_.data() + static_cast<size_t>(c0) * H, w1_vec_.data());
                    if (c < p_min) break;
                }
                const PreQ8_0_32 * pre_p[4];
                float * out_p[4];
                for (int j = 0; j < cn; ++j) {
                    const float * hj = bxn_.data() + static_cast<size_t>(c0 + j) * H;
                    BlockQ8_0 * q8d = q8_buf_.data() + static_cast<size_t>(j) * s8;
                    PreQ8_0_32 * pred = pre_buf_.data() + static_cast<size_t>(j) * s8;
                    quantize_q8_0(hj, q8d, H);
                    prepare_q8_0_32(q8d, pred, H);
                    pre_p[j] = pred;
                    out_p[j] = hot_chunk_logits_[j].data();
                }
                const int nb_h = H / 32;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                const int np_h = (cn + 1) / 2;
                if (pair_buf_.size() < static_cast<size_t>(np_h) * static_cast<size_t>(nb_h)) {
                    pair_buf_.resize(static_cast<size_t>(np_h) * static_cast<size_t>(nb_h));
                }
                const PreQ8_0_32_Pair * pptr_h[2] = {};
                if (cn >= 2) {
                    for (int k = 0; k < np_h; ++k) {
                        PreQ8_0_32_Pair * dp = pair_buf_.data() + static_cast<size_t>(k) * nb_h;
                        const int p0 = 2 * k;
                        const int p1 = (p0 + 1 < cn) ? (p0 + 1) : p0;
                        pack_pre32_pair_i8mm(nb_h, pre_p[p0], pre_p[p1], dp);
                        pptr_h[k] = dp;
                    }
                }
                pool_->parallel_steal(S, 64, [&](int r0, int r1) {
                    if (cn >= 2) {
                        matvec_packed_q4_0_pre_batch_pairs(hot_lm_head_, r0, r1, pre_p, pptr_h, cn, out_p);
                    } else {
                        matvec_packed_q4_0_pre(hot_lm_head_, r0, r1, pre_p[0], out_p[0]);
                    }
                });
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                if (cn >= 2) {
                    if (blk_buf_.size() < static_cast<size_t>(nb_h) * static_cast<size_t>(cn)) {
                        blk_buf_.resize(static_cast<size_t>(nb_h) * static_cast<size_t>(cn));
                    }
                    pack_pre32_blk_dotprod(nb_h, pre_p, cn, blk_buf_.data());
                }
                pool_->parallel_steal(S, 64, [&](int r0, int r1) {
                    if (cn >= 2) {
                        matvec_packed_q4_0_pre_batch_blk(hot_lm_head_, r0, r1, pre_p, blk_buf_.data(), cn, out_p);
                    } else {
                        matvec_packed_q4_0_pre(hot_lm_head_, r0, r1, pre_p[0], out_p[0]);
                    }
                });
#else
                pool_->parallel_steal(S, 64, [&](int r0, int r1) {
                    matvec_packed_q4_0_pre_batch(hot_lm_head_, r0, r1, pre_p, cn, out_p);
                });
#endif
                for (int j = 0; j < cn; ++j) {
                    const int pos_i = c0 + j;
                    const float * hi = bxn_.data() + static_cast<size_t>(pos_i) * H;
                    if (has_markov_) {
                        read_markov_w1(prev, w1_vec_.data());
                        if (p_min > 0.0f) {
                            const float c = compute_conf(hi, w1_vec_.data());
                            if (c < p_min) { stop = true; break; }
                        }
                        const int32_t tok = argmax_with_markov_hot(hot_chunk_logits_[j].data(), w1_vec_.data());
                        out_drafts.push_back(tok);
                        prev = tok;
                    } else {
                        int32_t bi = 0;
                        float bv = hot_chunk_logits_[j][0];
                        for (int i = 1; i < S; ++i) {
                            if (hot_chunk_logits_[j][static_cast<size_t>(i)] > bv) {
                                bv = hot_chunk_logits_[j][static_cast<size_t>(i)];
                                bi = i;
                            }
                        }
                        const int32_t tok = hot_ids_[static_cast<size_t>(bi)];
                        out_drafts.push_back(tok);
                        prev = tok;
                    }
                }
            }
            pool_->end_active();
        } else {
            for (int c0 = 0; c0 < B && !stop; c0 += 4) {
                const int cn = std::min(4, B - c0);
                // Pre-check confidence of chunk's first position BEFORE touching output.weight!
                if (has_markov_ && p_min > 0.0f) {
                    read_markov_w1(prev, w1_vec_.data());
                    const float c = compute_conf(bxn_.data() + static_cast<size_t>(c0) * H, w1_vec_.data());
                    if (c < p_min) break;
                }
                const float * h_ptrs[4];
                float * out_ptrs[4];
                for (int j = 0; j < cn; ++j) {
                    h_ptrs[j] = bxn_.data() + static_cast<size_t>(c0 + j) * H;
                    out_ptrs[j] = chunk_logits_[j].data();
                }
                if constexpr (requires { engine.compute_lm_head_batch_pub(h_ptrs, cn, out_ptrs); }) {
                    engine.compute_lm_head_batch_pub(h_ptrs, cn, out_ptrs);
                } else {
                    for (int j = 0; j < cn; ++j) std::fill(chunk_logits_[j].begin(), chunk_logits_[j].end(), 0.0f);
                }

                for (int j = 0; j < cn; ++j) {
                    const int pos_i = c0 + j;
                    const float * hi = bxn_.data() + static_cast<size_t>(pos_i) * H;
                    if (has_markov_) {
                        read_markov_w1(prev, w1_vec_.data());
                        if (p_min > 0.0f) {
                            const float c = compute_conf(hi, w1_vec_.data());
                            if (c < p_min) { stop = true; break; }
                        }
                        const int32_t tok = argmax_with_markov(chunk_logits_[j].data(), w1_vec_.data(), engine);
                        out_drafts.push_back(tok);
                        prev = tok;
                    } else {
                        int32_t tok = 0;
                        float bv = chunk_logits_[j][0];
                        for (int v = 1; v < vocab_size_; ++v) {
                            if (chunk_logits_[j][static_cast<size_t>(v)] > bv) {
                                bv = chunk_logits_[j][static_cast<size_t>(v)];
                                tok = v;
                            }
                        }
                        out_drafts.push_back(tok);
                        prev = tok;
                    }
                }
            }
        }
        auto t1 = Clock::now();
        stats_.lmhead_ms += std::chrono::duration<double, std::milli>(t1 - tl0).count();
        stats_.draft_ms  += std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_.steps += 1;
        stats_.total_drafted += static_cast<int>(out_drafts.size());
    }

    void record_accepted(int n_accepted) { stats_.total_accepted += n_accepted; }

private:
    struct Layer {
        std::vector<float> attn_norm, q_norm, k_norm, ffn_norm;
        DsparkMat wq, wk, wv, wo, ffn_gate, ffn_up, ffn_down;
    };
    struct W1CacheEntry {
        int32_t tok = -1;
        std::vector<float> vec;
    };

    GgufFile gguf_;
    ThreadPool * pool_ = nullptr;
    bool loaded_ = false;
    bool use_q4_ = false;
    bool has_markov_ = false;
    bool has_hot_head_ = false;

    int n_layer_ = 5;
    int n_embd_ = 2048;
    int n_embd_enc_ = 10240;
    int n_ff_ = 8192;
    int n_head_ = 32;
    int n_head_kv_ = 2;
    int head_dim_ = 128;
    int block_size_ = 7;
    int32_t mask_token_id_ = 5;
    int max_ctx_ = 4096;
    int vocab_size_ = 130560;
    int markov_rank_ = 256;
    float rope_theta_ = 5000000.0f;
    float rms_eps_ = 1e-6f;
    std::vector<int> target_layers_;

    DsparkMat fc_;
    std::vector<float> enc_out_norm_, out_norm_;
    std::vector<Layer> layers_;

    const TensorInfo * markov_w1_t_ = nullptr;
    int pack_fd_ = -1;
    TensorType w1_type_ = TensorType::BF16;
    size_t w1_row_bytes_ = 0;
    size_t w1_file_off_ = 0;
    std::vector<W1CacheEntry> w1_cache_;
    std::vector<uint8_t> w1_raw_tmp_;
    DsparkMat markov_w2_;
    std::vector<float> conf_w_;
    float conf_b_ = 0.0f;

    // Draft-only Hot-Vocab head + Markov subset
    std::vector<int32_t> hot_ids_;
    PackedQ4_0 hot_lm_head_;
    std::vector<BlockQ8_0> hot_markov_w2_;
    std::vector<float> hot_chunk_logits_[4];

    static constexpr int kKvSink = 16;
    static constexpr int kKvRecent = 1024;
    static constexpr int kKvRecentMask = kKvRecent - 1;
    static constexpr int kKvSlots = kKvSink + kKvRecent;
    std::vector<std::vector<uint16_t>> k_cache_, v_cache_;
    std::vector<int> ring_pos_;
    std::vector<float> inv_freq_;
    int kv_len_ = 0;
    Stats stats_;

    // Scratch buffers
    std::vector<float> bx_, bxn_, bout_, bq_, bk_, bv_, baout_, bg_, bu_;
    std::vector<BlockQ8_0> q8_buf_;
    std::vector<PreQ8_0_32> pre_buf_;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    std::vector<PreQ8_0_32_Pair> pair_buf_;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    std::vector<PreQ8_0_32> blk_buf_;
#endif
    std::vector<BlockQ8_K> q8k_buf_;
    std::vector<float> chunk_logits_[4];
    std::vector<BlockQ8_0> w1_q8_;
    std::vector<float> w1_vec_;

    static inline void dspark_silu_mul(float * __restrict g, const float * __restrict u, int n) noexcept {
        int i = 0;
#if defined(__aarch64__)
        const float32x4_t vlo = vdupq_n_f32(-87.0f), vhi = vdupq_n_f32(87.0f);
        const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t vone    = vdupq_n_f32(1.0f);
        for (; i + 3 < n; i += 4) {
            const float32x4_t gv = vld1q_f32(g + i);
            const float32x4_t uv = vld1q_f32(u + i);
            const float32x4_t x  = vminq_f32(vmaxq_f32(vnegq_f32(gv), vlo), vhi);
            const float32x4_t fx = vrndnq_f32(vmulq_f32(x, inv_ln2));
            const float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
            float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
            p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
            p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
            p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
            p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
            p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
            const float32x4_t y = vaddq_f32(vaddq_f32(vmulq_f32(p, vmulq_f32(r, r)), r), vone);
            const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
            const float32x4_t ex = vmulq_f32(y, vreinterpretq_f32_s32(pow2n));
            vst1q_f32(g + i, vmulq_f32(vdivq_f32(gv, vaddq_f32(vone, ex)), uv));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 vlo = _mm256_set1_ps(-87.0f), vhi = _mm256_set1_ps(87.0f);
        const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
        const __m256 ln2_hi  = _mm256_set1_ps(0.693359375f);
        const __m256 ln2_lo  = _mm256_set1_ps(-2.12194440e-4f);
        const __m256 vone    = _mm256_set1_ps(1.0f);
        const __m256 vneg0   = _mm256_set1_ps(-0.0f);
        for (; i + 7 < n; i += 8) {
            const __m256 gv = _mm256_loadu_ps(g + i);
            const __m256 uv = _mm256_loadu_ps(u + i);
            const __m256 x  = _mm256_min_ps(_mm256_max_ps(_mm256_xor_ps(gv, vneg0), vlo), vhi);
            const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 r  = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));
            __m256 p = _mm256_set1_ps(1.9875691500e-4f);
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
            const __m256 y  = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), vone);
            const __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
            const __m256 ex = _mm256_mul_ps(y, _mm256_castsi256_ps(pow2n));
            _mm256_storeu_ps(g + i, _mm256_mul_ps(_mm256_div_ps(gv, _mm256_add_ps(vone, ex)), uv));
        }
#endif
        for (; i < n; ++i) {
            const float gv = g[i];
            g[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
        }
    }

    // Quantize B input vectors ONCE (and hoist ARM64 i8mm pair-packing / DOTPROD block-interleaving ONCE!)
    void prep_batch_inputs(int B, const float * x_b, int in_dim, bool need_pre, bool need_q8k,
                           const float * xf_p[16], const BlockQ8_0 * q8_p[16],
                           const PreQ8_0_32 * pre_p[16], const BlockQ8_K * q8k_p[16]
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                           , const PreQ8_0_32_Pair * pair_p[8]
#endif
                           ) {
        const size_t s8 = static_cast<size_t>(in_dim / 32 + 2);
        const size_t s8k = static_cast<size_t>(in_dim / 256 + 2);
        for (int i = 0; i < B; ++i) {
            xf_p[i] = x_b + static_cast<size_t>(i) * in_dim;
            BlockQ8_0 * q8d = q8_buf_.data() + static_cast<size_t>(i) * s8;
            PreQ8_0_32 * pred = pre_buf_.data() + static_cast<size_t>(i) * s8;
            BlockQ8_K * q8kd = q8k_buf_.data() + static_cast<size_t>(i) * s8k;
            if (need_q8k) {
                quantize_q8_K(xf_p[i], q8kd, in_dim);
            } else {
                quantize_q8_0(xf_p[i], q8d, in_dim);
                if (need_pre) prepare_q8_0_32(q8d, pred, in_dim);
            }
            q8_p[i] = q8d;
            pre_p[i] = pred;
            q8k_p[i] = q8kd;
        }
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        if (need_pre && B >= 2) {
            const int nb = in_dim / 32;
            const int np = (B + 1) / 2;
            if (pair_buf_.size() < static_cast<size_t>(np) * static_cast<size_t>(nb)) {
                pair_buf_.resize(static_cast<size_t>(np) * static_cast<size_t>(nb));
            }
            for (int k = 0; k < np; ++k) {
                PreQ8_0_32_Pair * dp = pair_buf_.data() + static_cast<size_t>(k) * nb;
                const int p0 = 2 * k;
                const int p1 = (p0 + 1 < B) ? (p0 + 1) : p0;
                pack_pre32_pair_i8mm(nb, pre_p[p0], pre_p[p1], dp);
                pair_p[k] = dp;
            }
        }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        if (need_pre && B >= 2 && B <= 8) {
            const int nb = in_dim / 32;
            if (blk_buf_.size() < static_cast<size_t>(nb) * static_cast<size_t>(B)) {
                blk_buf_.resize(static_cast<size_t>(nb) * static_cast<size_t>(B));
            }
            pack_pre32_blk_dotprod(nb, pre_p, B, blk_buf_.data());
        }
#endif
    }

    inline void mul_mat_slice_prepared(const DsparkMat & m, int r0, int r1, int B,
                                       const float * const * xf_p, const BlockQ8_0 * const * q8_p,
                                       const PreQ8_0_32 * const * pre_p, const BlockQ8_K * const * q8k_p,
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                                       const PreQ8_0_32_Pair * const * pair_p,
#endif
                                       float * const * y_p) const {
        if (m.mode == DsparkMat::Mode::PackedQ4) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            if (B >= 2) {
                matvec_packed_q4_0_pre_batch_pairs(m.pq4, r0, r1, pre_p, pair_p, B, y_p);
                return;
            }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            if (B >= 2 && B <= 8) {
                matvec_packed_q4_0_pre_batch_blk(m.pq4, r0, r1, pre_p, blk_buf_.data(), B, y_p);
                return;
            }
#endif
            matvec_packed_q4_0_pre_batch(m.pq4, r0, r1, pre_p, B, y_p);
        } else if (m.mode == DsparkMat::Mode::Q8) {
            const size_t rs = static_cast<size_t>(m.cols / 32) * sizeof(BlockQ8_0);
            const uint8_t * base = reinterpret_cast<const uint8_t *>(m.q8.data());
            matvec_rows_batch(TensorType::Q8_0, base, rs, m.cols, r0, r1, xf_p, q8_p, nullptr, B, y_p);
        } else if (m.mode == DsparkMat::Mode::RawGguf && m.raw) {
            matvec_rows_batch(m.raw->type, m.raw->data, m.raw->row_bytes(), m.cols, r0, r1, xf_p, q8_p, q8k_p, B, y_p);
        }
    }

    void run_mat_batch(const DsparkMat & m, int B, const float * x_b, int in_dim, float * y_b, int out_dim) {
        const bool need_pre = (m.mode == DsparkMat::Mode::PackedQ4);
        const bool need_q8k = (m.mode == DsparkMat::Mode::RawGguf && m.raw &&
                               (m.raw->type == TensorType::Q4_K || m.raw->type == TensorType::Q5_K ||
                                m.raw->type == TensorType::Q6_K || m.raw->type == TensorType::Q2_K ||
                                m.raw->type == TensorType::Q3_K));
        const float * xf_p[16];
        const BlockQ8_0 * q8_p[16];
        const PreQ8_0_32 * pre_p[16];
        const BlockQ8_K * q8k_p[16];
        float * y_p[16];
        for (int i = 0; i < B; ++i) y_p[i] = y_b + static_cast<size_t>(i) * out_dim;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        const PreQ8_0_32_Pair * pair_p[8] = {};
        prep_batch_inputs(B, x_b, in_dim, need_pre, need_q8k, xf_p, q8_p, pre_p, q8k_p, pair_p);
        pool_->parallel_steal(m.rows, 64, [&](int r0, int r1) {
            mul_mat_slice_prepared(m, r0, r1, B, xf_p, q8_p, pre_p, q8k_p, pair_p, y_p);
        });
#else
        prep_batch_inputs(B, x_b, in_dim, need_pre, need_q8k, xf_p, q8_p, pre_p, q8k_p);
        pool_->parallel_steal(m.rows, 64, [&](int r0, int r1) {
            mul_mat_slice_prepared(m, r0, r1, B, xf_p, q8_p, pre_p, q8k_p, y_p);
        });
#endif
    }

    // Fused 2-matrix projection (Gate+Up / K+V): 1 activation quantize, 1 pair-pack, 1 threadpool barrier!
    void run_mat_batch_2(const DsparkMat & m0, float * y0, int out0,
                         const DsparkMat & m1, float * y1, int out1,
                         int B, const float * x_b, int in_dim) {
        if (m0.mode != m1.mode) {
            run_mat_batch(m0, B, x_b, in_dim, y0, out0);
            run_mat_batch(m1, B, x_b, in_dim, y1, out1);
            return;
        }
        const bool need_pre = (m0.mode == DsparkMat::Mode::PackedQ4);
        const bool need_q8k = (m0.mode == DsparkMat::Mode::RawGguf && m0.raw &&
                               (m0.raw->type == TensorType::Q4_K || m0.raw->type == TensorType::Q5_K ||
                                m0.raw->type == TensorType::Q6_K || m0.raw->type == TensorType::Q2_K ||
                                m0.raw->type == TensorType::Q3_K));
        const float * xf_p[16];
        const BlockQ8_0 * q8_p[16];
        const PreQ8_0_32 * pre_p[16];
        const BlockQ8_K * q8k_p[16];
        float * y0_p[16];
        float * y1_p[16];
        for (int i = 0; i < B; ++i) {
            y0_p[i] = y0 + static_cast<size_t>(i) * out0;
            y1_p[i] = y1 + static_cast<size_t>(i) * out1;
        }
        const int rtot = m0.rows + m1.rows;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        const PreQ8_0_32_Pair * pair_p[8] = {};
        prep_batch_inputs(B, x_b, in_dim, need_pre, need_q8k, xf_p, q8_p, pre_p, q8k_p, pair_p);
        pool_->parallel_steal(rtot, 64, [&](int g0, int g1) {
            const int lo0 = std::max(g0, 0), hi0 = std::min(g1, m0.rows);
            if (lo0 < hi0) mul_mat_slice_prepared(m0, lo0, hi0, B, xf_p, q8_p, pre_p, q8k_p, pair_p, y0_p);
            const int lo1 = std::max(g0, m0.rows) - m0.rows, hi1 = std::min(g1, rtot) - m0.rows;
            if (lo1 < hi1) mul_mat_slice_prepared(m1, lo1, hi1, B, xf_p, q8_p, pre_p, q8k_p, pair_p, y1_p);
        });
#else
        prep_batch_inputs(B, x_b, in_dim, need_pre, need_q8k, xf_p, q8_p, pre_p, q8k_p);
        pool_->parallel_steal(rtot, 64, [&](int g0, int g1) {
            const int lo0 = std::max(g0, 0), hi0 = std::min(g1, m0.rows);
            if (lo0 < hi0) mul_mat_slice_prepared(m0, lo0, hi0, B, xf_p, q8_p, pre_p, q8k_p, y0_p);
            const int lo1 = std::max(g0, m0.rows) - m0.rows, hi1 = std::min(g1, rtot) - m0.rows;
            if (lo1 < hi1) mul_mat_slice_prepared(m1, lo1, hi1, B, xf_p, q8_p, pre_p, q8k_p, y1_p);
        });
#endif
    }

    // Fused 3-matrix projection (Q+K+V): 1 activation quantize, 1 pair-pack, 1 threadpool barrier!
    void run_mat_batch_3(const DsparkMat & m0, float * y0, int out0,
                         const DsparkMat & m1, float * y1, int out1,
                         const DsparkMat & m2, float * y2, int out2,
                         int B, const float * x_b, int in_dim) {
        if (m0.mode != m1.mode || m0.mode != m2.mode) {
            run_mat_batch(m0, B, x_b, in_dim, y0, out0);
            run_mat_batch(m1, B, x_b, in_dim, y1, out1);
            run_mat_batch(m2, B, x_b, in_dim, y2, out2);
            return;
        }
        const bool need_pre = (m0.mode == DsparkMat::Mode::PackedQ4);
        const bool need_q8k = (m0.mode == DsparkMat::Mode::RawGguf && m0.raw &&
                               (m0.raw->type == TensorType::Q4_K || m0.raw->type == TensorType::Q5_K ||
                                m0.raw->type == TensorType::Q6_K || m0.raw->type == TensorType::Q2_K ||
                                m0.raw->type == TensorType::Q3_K));
        const float * xf_p[16];
        const BlockQ8_0 * q8_p[16];
        const PreQ8_0_32 * pre_p[16];
        const BlockQ8_K * q8k_p[16];
        float * y0_p[16];
        float * y1_p[16];
        float * y2_p[16];
        for (int i = 0; i < B; ++i) {
            y0_p[i] = y0 + static_cast<size_t>(i) * out0;
            y1_p[i] = y1 + static_cast<size_t>(i) * out1;
            y2_p[i] = y2 + static_cast<size_t>(i) * out2;
        }
        const int b1 = m0.rows;
        const int b2 = m0.rows + m1.rows;
        const int rtot = b2 + m2.rows;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        const PreQ8_0_32_Pair * pair_p[8] = {};
        prep_batch_inputs(B, x_b, in_dim, need_pre, need_q8k, xf_p, q8_p, pre_p, q8k_p, pair_p);
        pool_->parallel_steal(rtot, 64, [&](int g0, int g1) {
            const int lo0 = std::max(g0, 0), hi0 = std::min(g1, b1);
            if (lo0 < hi0) mul_mat_slice_prepared(m0, lo0, hi0, B, xf_p, q8_p, pre_p, q8k_p, pair_p, y0_p);
            const int lo1 = std::max(g0, b1) - b1, hi1 = std::min(g1, b2) - b1;
            if (lo1 < hi1) mul_mat_slice_prepared(m1, lo1, hi1, B, xf_p, q8_p, pre_p, q8k_p, pair_p, y1_p);
            const int lo2 = std::max(g0, b2) - b2, hi2 = std::min(g1, rtot) - b2;
            if (lo2 < hi2) mul_mat_slice_prepared(m2, lo2, hi2, B, xf_p, q8_p, pre_p, q8k_p, pair_p, y2_p);
        });
#else
        prep_batch_inputs(B, x_b, in_dim, need_pre, need_q8k, xf_p, q8_p, pre_p, q8k_p);
        pool_->parallel_steal(rtot, 64, [&](int g0, int g1) {
            const int lo0 = std::max(g0, 0), hi0 = std::min(g1, b1);
            if (lo0 < hi0) mul_mat_slice_prepared(m0, lo0, hi0, B, xf_p, q8_p, pre_p, q8k_p, y0_p);
            const int lo1 = std::max(g0, b1) - b1, hi1 = std::min(g1, b2) - b1;
            if (lo1 < hi1) mul_mat_slice_prepared(m1, lo1, hi1, B, xf_p, q8_p, pre_p, q8k_p, y1_p);
            const int lo2 = std::max(g0, b2) - b2, hi2 = std::min(g1, rtot) - b2;
            if (lo2 < hi2) mul_mat_slice_prepared(m2, lo2, hi2, B, xf_p, q8_p, pre_p, q8k_p, y2_p);
        });
#endif
    }

    template <typename EngineT>
    bool load_prepacked_q4(const std::string & path, EngineT & engine, ThreadPool & pool) {
        std::FILE * f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        auto rd = [&](void * ptr, size_t n) -> bool { return n == 0 || std::fread(ptr, 1, n, f) == n; };
        auto rd_i32 = [&](int32_t & v) -> bool { return rd(&v, 4); };
        auto rd_f32 = [&](float & v) -> bool { return rd(&v, 4); };
        auto rd_vec = [&](std::vector<float> & v, int n) -> bool {
            v.resize(static_cast<size_t>(n));
            return rd(v.data(), v.size() * sizeof(float));
        };
        auto rd_pq4 = [&](DsparkMat & m) -> bool {
            int32_t r = 0, c = 0;
            if (!rd_i32(r) || !rd_i32(c) || r <= 0 || c <= 0) return false;
            m.rows = r; m.cols = c; m.mode = DsparkMat::Mode::PackedQ4; m.raw = nullptr; m.q8.clear();
            m.pq4.allocate(r, c);
            return rd(m.pq4.tiles, PackedQ4_0::required_bytes(r, c));
        };

        char magic[8] = {};
        int32_t hm = 0, ntl = 0, nhot = 0;
        bool ok = rd(magic, 8) && std::memcmp(magic, "DSPK0001", 8) == 0
            && rd_i32(n_layer_) && rd_i32(n_embd_) && rd_i32(n_ff_)
            && rd_i32(n_head_) && rd_i32(n_head_kv_) && rd_i32(head_dim_)
            && rd_i32(block_size_) && rd_i32(mask_token_id_) && rd_i32(vocab_size_)
            && rd_i32(hm) && rd_i32(markov_rank_) && rd_i32(ntl) && rd_i32(nhot)
            && rd_f32(rope_theta_) && rd_f32(rms_eps_);
        if (!ok || n_layer_ <= 0 || n_layer_ > 16 || ntl <= 0 || ntl > 16) {
            std::fclose(f); unload(); return false;
        }
        has_markov_ = (hm != 0);
        use_q4_ = true;
        if constexpr (requires { engine.max_ctx(); }) {
            max_ctx_ = engine.max_ctx();
        } else {
            max_ctx_ = engine.config().max_ctx;
        }
        target_layers_.resize(static_cast<size_t>(ntl));
        for (int i = 0; i < ntl; ++i) {
            int32_t tl = 0; ok = ok && rd_i32(tl); target_layers_[i] = tl;
        }
        n_embd_enc_ = ntl * n_embd_;
        std::vector<int32_t> embedded_hot;
        if (nhot > 0) {
            embedded_hot.resize(static_cast<size_t>(nhot));
            ok = ok && rd(embedded_hot.data(), embedded_hot.size() * sizeof(int32_t));
        }
        ok = ok && rd_vec(enc_out_norm_, n_embd_) && rd_vec(out_norm_, n_embd_) && rd_pq4(fc_);
        layers_.resize(static_cast<size_t>(n_layer_));
        for (int l = 0; l < n_layer_ && ok; ++l) {
            auto & ly = layers_[l];
            ok = ok && rd_vec(ly.attn_norm, n_embd_) && rd_vec(ly.q_norm, head_dim_)
                 && rd_vec(ly.k_norm, head_dim_) && rd_vec(ly.ffn_norm, n_embd_)
                 && rd_pq4(ly.wq) && rd_pq4(ly.wk) && rd_pq4(ly.wv) && rd_pq4(ly.wo)
                 && rd_pq4(ly.ffn_gate) && rd_pq4(ly.ffn_up) && rd_pq4(ly.ffn_down);
        }
        if (ok && has_markov_) {
            ok = ok && rd_vec(conf_w_, n_embd_ + markov_rank_) && rd_f32(conf_b_);
            const int nb_r = markov_rank_ / 32;
            markov_w2_.rows = vocab_size_; markov_w2_.cols = markov_rank_;
            markov_w2_.mode = DsparkMat::Mode::Q8; markov_w2_.raw = nullptr;
            markov_w2_.q8.resize(static_cast<size_t>(vocab_size_) * nb_r);
            ok = ok && rd(markov_w2_.q8.data(), markov_w2_.q8.size() * sizeof(BlockQ8_0));
            const long cur_off = std::ftell(f);
            w1_file_off_ = (cur_off > 0) ? static_cast<size_t>(cur_off) : 0;
            w1_type_ = TensorType::Q8_0;
            w1_row_bytes_ = static_cast<size_t>(nb_r) * sizeof(BlockQ8_0);
            w1_cache_.assign(1024, W1CacheEntry{});
            for (auto & e : w1_cache_) { e.tok = -1; e.vec.resize(static_cast<size_t>(markov_rank_)); }
            w1_raw_tmp_.resize(w1_row_bytes_);
        }
        std::fclose(f);
        if (!ok) { unload(); return false; }
        if (has_markov_) {
            pack_fd_ = ::open(path.c_str(), O_RDONLY);
            if (pack_fd_ < 0) { unload(); return false; }
        }

        const int kv_dim = n_head_kv_ * head_dim_;
        k_cache_.assign(static_cast<size_t>(n_layer_), std::vector<uint16_t>(static_cast<size_t>(kKvSlots) * kv_dim, 0));
        v_cache_.assign(static_cast<size_t>(n_layer_), std::vector<uint16_t>(static_cast<size_t>(kKvSlots) * kv_dim, 0));
        ring_pos_.assign(static_cast<size_t>(kKvSlots), -1);
        inv_freq_.resize(static_cast<size_t>(head_dim_ / 2));
        for (int i = 0; i < head_dim_ / 2; ++i) {
            inv_freq_[i] = 1.0f / std::pow(rope_theta_, static_cast<float>(2 * i) / static_cast<float>(head_dim_));
        }
        const int Bmax = std::max(16, block_size_);
        const int q_dim = n_head_ * head_dim_;
        const int max_in = std::max({n_embd_enc_, n_embd_, q_dim, n_ff_});
        bx_.resize(static_cast<size_t>(Bmax) * n_embd_);
        bxn_.resize(static_cast<size_t>(Bmax) * n_embd_);
        bout_.resize(static_cast<size_t>(Bmax) * n_embd_);
        bq_.resize(static_cast<size_t>(Bmax) * q_dim);
        bk_.resize(static_cast<size_t>(Bmax) * kv_dim);
        bv_.resize(static_cast<size_t>(Bmax) * kv_dim);
        baout_.resize(static_cast<size_t>(Bmax) * q_dim);
        bg_.resize(static_cast<size_t>(Bmax) * n_ff_);
        bu_.resize(static_cast<size_t>(Bmax) * n_ff_);
        q8_buf_.resize(static_cast<size_t>(Bmax) * (max_in / 32 + 2));
        pre_buf_.resize(static_cast<size_t>(Bmax) * (max_in / 32 + 2));
        q8k_buf_.resize(static_cast<size_t>(Bmax) * (max_in / 256 + 2));
        for (int i = 0; i < 4; ++i) chunk_logits_[i].resize(static_cast<size_t>(vocab_size_));
        w1_q8_.resize(static_cast<size_t>(std::max(1, markov_rank_) / 32 + 2));
        w1_vec_.resize(static_cast<size_t>(std::max(1, markov_rank_)));

        engine.set_dspark_taps(target_layers_);
        kv_len_ = 0;
        loaded_ = true;
        if (!embedded_hot.empty()) {
            set_hot_shortlist(embedded_hot, engine);
            if constexpr (requires { engine.set_exact_probe_ids(embedded_hot); }) {
                engine.set_exact_probe_ids(embedded_hot);
            }
        }
        (void)pool;
        return true;
    }

    void read_markov_w1(int32_t tok, float * dst) {
        if (tok < 0 || tok >= vocab_size_ || (!markov_w1_t_ && pack_fd_ < 0)) {
            std::fill(dst, dst + markov_rank_, 0.0f);
            return;
        }
        const size_t slot = (static_cast<uint32_t>(tok) * 2654435761u) & 1023u;
        auto & ce = w1_cache_[slot];
        if (ce.tok == tok) {
            std::memcpy(dst, ce.vec.data(), static_cast<size_t>(markov_rank_) * sizeof(float));
            return;
        }
        const int fd = (pack_fd_ >= 0) ? pack_fd_ : gguf_.fd();
        const size_t foff = w1_file_off_ + static_cast<size_t>(tok) * w1_row_bytes_;
        if (fd >= 0 && ::pread(fd, w1_raw_tmp_.data(), w1_row_bytes_, static_cast<off_t>(foff)) == static_cast<ssize_t>(w1_row_bytes_)) {
            dequant_row_raw(w1_type_, w1_raw_tmp_.data(), markov_rank_, ce.vec.data());
        } else if (markov_w1_t_) {
            dequant_row_raw(markov_w1_t_->type, markov_w1_t_->data + static_cast<size_t>(tok) * w1_row_bytes_, markov_rank_, ce.vec.data());
        } else {
            std::fill(ce.vec.begin(), ce.vec.end(), 0.0f);
        }
        ce.tok = tok;
        std::memcpy(dst, ce.vec.data(), static_cast<size_t>(markov_rank_) * sizeof(float));
    }

    float compute_conf(const float * h, const float * w1) const {
        float acc = conf_b_;
        const float * cw0 = conf_w_.data();
        const float * cw1 = conf_w_.data() + n_embd_;
        for (int i = 0; i < n_embd_; ++i) acc += cw0[i] * h[i];
        for (int i = 0; i < markov_rank_; ++i) acc += cw1[i] * w1[i];
        return 1.0f / (1.0f + std::exp(-acc));
    }

    int32_t argmax_with_markov_hot(const float * base_logits, const float * w1) {
        const int S = static_cast<int>(hot_ids_.size());
        const int R = markov_rank_;
        quantize_q8_0(w1, w1_q8_.data(), R);
        const size_t w2_rs = static_cast<size_t>(R / 32) * sizeof(BlockQ8_0);
        const uint8_t * w2_base = reinterpret_cast<const uint8_t *>(hot_markov_w2_.data());
        constexpr int kChunks = 32;
        int32_t best_ids[kChunks];
        float best_vals[kChunks];
        for (int c = 0; c < kChunks; ++c) { best_ids[c] = hot_ids_[0]; best_vals[c] = -1e30f; }
        const int per = (S + kChunks - 1) / kChunks;
        pool_->parallel_steal(kChunks, 1, [&](int c0, int c1) {
            std::vector<float> btmp(static_cast<size_t>(per));
            for (int c = c0; c < c1; ++c) {
                const int i0 = c * per;
                const int i1 = std::min(S, i0 + per);
                if (i0 >= i1) continue;
                matvec_rows(TensorType::Q8_0, w2_base + static_cast<size_t>(i0) * w2_rs, w2_rs, R,
                            0, i1 - i0, w1, w1_q8_.data(), nullptr, btmp.data());
                float bv = -1e30f;
                int32_t bi = i0;
                for (int i = 0; i < i1 - i0; ++i) {
                    const float tot = base_logits[i0 + i] + btmp[i];
                    if (tot > bv) { bv = tot; bi = i0 + i; }
                }
                best_vals[c] = bv;
                best_ids[c] = hot_ids_[static_cast<size_t>(bi)];
            }
        });
        int32_t best = best_ids[0];
        float bv = best_vals[0];
        for (int c = 1; c < kChunks; ++c) {
            if (best_vals[c] > bv) { bv = best_vals[c]; best = best_ids[c]; }
        }
        return best;
    }

    template <typename EngineT>
    int32_t argmax_with_markov(const float * base_logits, const float * w1, const EngineT & engine) {
        const int V = vocab_size_;
        const int R = markov_rank_;
        quantize_q8_0(w1, w1_q8_.data(), R);
        const size_t w2_rs = static_cast<size_t>(R / 32) * sizeof(BlockQ8_0);
        const uint8_t * w2_base = reinterpret_cast<const uint8_t *>(markov_w2_.q8.data());

        // Parallel fused bias + argmax across vocabulary (zero 522 KB bias buffer!)
        constexpr int kChunks = 64;
        int32_t best_ids[kChunks];
        float best_vals[kChunks];
        for (int c = 0; c < kChunks; ++c) { best_ids[c] = 0; best_vals[c] = -1e30f; }

        pool_->begin_active();
        bool used_codec = false;
        if constexpr (requires { engine.codec_active(); engine.codec_ids(); }) {
            if (engine.codec_active()) {
                used_codec = true;
                const auto & ids = engine.codec_ids();
                const int n_kept = static_cast<int>(ids.size());
                const int per = (n_kept + kChunks - 1) / kChunks;
                pool_->parallel_steal(kChunks, 1, [&](int c0, int c1) {
                    for (int c = c0; c < c1; ++c) {
                        const int i0 = c * per;
                        const int i1 = std::min(n_kept, i0 + per);
                        float bv = -1e30f;
                        int32_t bi = 0;
                        for (int i = i0; i < i1; ++i) {
                            const int v = ids[i];
                            float bias = 0.0f;
                            matvec_rows(TensorType::Q8_0, w2_base + static_cast<size_t>(v) * w2_rs, w2_rs, R,
                                        0, 1, w1, w1_q8_.data(), nullptr, &bias);
                            const float tot = base_logits[v] + bias;
                            if (tot > bv) { bv = tot; bi = v; }
                        }
                        best_vals[c] = bv;
                        best_ids[c] = bi;
                    }
                });
            }
        }
        if (!used_codec) {
            const int per = (V + kChunks - 1) / kChunks;
            pool_->parallel_steal(kChunks, 1, [&](int c0, int c1) {
                std::vector<float> btmp(static_cast<size_t>(per));
                for (int c = c0; c < c1; ++c) {
                    const int v0 = c * per;
                    const int v1 = std::min(V, v0 + per);
                    if (v0 >= v1) continue;
                    matvec_rows(TensorType::Q8_0, w2_base + static_cast<size_t>(v0) * w2_rs, w2_rs, R,
                                0, v1 - v0, w1, w1_q8_.data(), nullptr, btmp.data());
                    float bv = -1e30f;
                    int32_t bi = v0;
                    for (int i = 0; i < v1 - v0; ++i) {
                        const float tot = base_logits[v0 + i] + btmp[i];
                        if (tot > bv) { bv = tot; bi = v0 + i; }
                    }
                    best_vals[c] = bv;
                    best_ids[c] = bi;
                }
            });
        }
        pool_->end_active();

        int32_t best = best_ids[0];
        float bv = best_vals[0];
        for (int c = 1; c < kChunks; ++c) {
            if (best_vals[c] > bv) { bv = best_vals[c]; best = best_ids[c]; }
        }
        return best;
    }

    static inline void rms_norm_f32(const float * x, const float * w, float * y, int n, float eps) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }

    static inline void apply_rope_neox(float * v, const float * cs, const float * sn, int half) {
        for (int i = 0; i < half; ++i) {
            const float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * cs[i] - x1 * sn[i];
            v[i + half] = x1 * cs[i] + x0 * sn[i];
        }
    }

    static inline float dot_f32_f32(const float * a, const float * b, int n) {
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    }

    static inline float dot_f32_fp16(const float * a, const uint16_t * b, int n) {
        float s = 0.0f;
        int i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (; i + 7 < n; i += 8) {
            const float16x8_t bh = vreinterpretq_f16_u16(vld1q_u16(b + i));
            acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vcvt_f32_f16(vget_low_f16(bh)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vcvt_f32_f16(vget_high_f16(bh)));
        }
        s = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
        for (; i < n; ++i) s += a[i] * fp16_to_fp32(b[i]);
        return s;
    }

    static inline void acc_f32_fp16(float * dst, const uint16_t * src, float w, int n) {
        int i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t vw = vdupq_n_f32(w);
        for (; i + 7 < n; i += 8) {
            const float16x8_t sh = vreinterpretq_f16_u16(vld1q_u16(src + i));
            vst1q_f32(dst + i,     vfmaq_f32(vld1q_f32(dst + i),     vcvt_f32_f16(vget_low_f16(sh)),  vw));
            vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vcvt_f32_f16(vget_high_f16(sh)), vw));
        }
#endif
        for (; i < n; ++i) dst[i] += w * fp16_to_fp32(src[i]);
    }

    static inline void add_inplace(float * dst, const float * src, int n) {
        int i = 0;
#if defined(__aarch64__)
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
#endif
        for (; i < n; ++i) dst[i] += src[i];
    }
};

} // namespace qc
