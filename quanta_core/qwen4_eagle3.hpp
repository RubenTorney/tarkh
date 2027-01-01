// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "pool.hpp"
#include "qwen4_dflash2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <string>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qc {

// ============================================================================
// Wave 10: Native ARM64 i8mm Qwen4 1-Layer Frequency-Shortlist EAGLE-3 Drafter
//
// Format: QE3Q4001 (~63.8 MiB Q4_0 with 24,576-token shortlist head + 3-tap fuse
// + 1 Full GQA layer H=2048 NH=16 NKV=2 HD=128 I=6144).
// Supports optional 32-byte Q4PACK4R footer for 0-extra-RAM TileQ4_0_4r direct mmap!
// Produces dynamic probability-pruned SpecTree (T=8..12 nodes) in ~4-5 ms on S24 Ultra,
// saving -148 MiB RAM vs 212 MiB 5-layer DFlash2!
// ============================================================================

class Qwen4Eagle3Drafter {
public:
    struct Header {
        char magic[8];           // "QE3Q4001"
        uint32_t version;        // 1
        uint32_t n_embd;         // 2048
        uint32_t n_head;         // 16
        uint32_t n_head_kv;      // 2
        uint32_t head_dim;       // 128
        uint32_t n_ff;           // 6144
        uint32_t shortlist_size; // 24576
        uint32_t n_taps;         // 3 (or 1)
        float rope_theta;        // 10000000.0f
        float rms_eps;           // 1e-6f
        int32_t tap_layers[3];   // e.g. {1, 19, 38}
        uint32_t flags;          // bit 0: embedded head_w[S, H]
    };
    static_assert(sizeof(Header) == 64);

    static constexpr int kMaxBatch = 32;

    ~Qwen4Eagle3Drafter() { unload(); }

    static bool load_shortlist_only(const std::string & path, std::vector<int32_t> & out) {
        out.clear();
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        Header hdr {};
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
            std::memcmp(hdr.magic, "QE3Q4001", 8) != 0 || hdr.version != 1u ||
            hdr.shortlist_size == 0u || hdr.shortlist_size > 131072u) {
            std::fclose(fp);
            return false;
        }
        out.resize(hdr.shortlist_size);
        const bool ok = (std::fread(out.data(), sizeof(int32_t), hdr.shortlist_size, fp) == hdr.shortlist_size);
        std::fclose(fp);
        if (!ok) out.clear();
        return ok;
    }

    void unload() {
        if (mmap_ptr_ && mmap_ptr_ != MAP_FAILED) {
            ::munmap(mmap_ptr_, mmap_size_);
            mmap_ptr_ = nullptr;
            mmap_size_ = 0;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        loaded_ = false;
    }

    bool load(const std::string & path, const TensorInfo * tok_embd, const TensorInfo * output_w,
              ThreadPool & pool, int max_ctx = 4096,
              std::function<void(int32_t, float *)> read_embd = {}) {
        unload();
        if (!tok_embd && !read_embd) return false;
        pool_ = &pool;
        tok_embd_ = tok_embd;
        output_w_ = output_w;
        read_embd_ = std::move(read_embd);

        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            std::fprintf(stderr, "qwen4_eagle3: cannot open %s\n", path.c_str());
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(Header)) {
            unload();
            return false;
        }
        mmap_size_ = static_cast<size_t>(st.st_size);
        mmap_ptr_ = ::mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mmap_ptr_ == MAP_FAILED) {
            mmap_ptr_ = nullptr;
            unload();
            return false;
        }
        // Pre-touch compact EAGLE-3 pack (~29 MiB) so speculative tree decode has 0 majflt from token #1
        if (!std::getenv("QUANTA_PRELOAD") || std::getenv("QUANTA_PRELOAD")[0] != '0') {
            ::madvise(mmap_ptr_, mmap_size_, MADV_WILLNEED);
            const uint8_t * pp = static_cast<const uint8_t *>(mmap_ptr_);
            volatile uint8_t acc = 0;
            for (size_t off = 0; off < mmap_size_; off += 4096) acc ^= pp[off];
            (void)acc;
        }
        const uint8_t * base = static_cast<const uint8_t *>(mmap_ptr_);
        Header hdr {};
        std::memcpy(&hdr, base, sizeof(Header));
        if (std::memcmp(hdr.magic, "QE3Q4001", 8) != 0 || hdr.version != 1) {
            std::fprintf(stderr, "qwen4_eagle3: invalid QE3Q4001 header in %s\n", path.c_str());
            unload();
            return false;
        }

        H_ = static_cast<int>(hdr.n_embd);
        NH_ = static_cast<int>(hdr.n_head);
        NKV_ = static_cast<int>(hdr.n_head_kv);
        HD_ = static_cast<int>(hdr.head_dim);
        I_ = static_cast<int>(hdr.n_ff);
        S_ = static_cast<int>(hdr.shortlist_size);
        n_taps_ = static_cast<int>(hdr.n_taps);
        rope_theta_ = hdr.rope_theta;
        eps_ = hdr.rms_eps;
        has_embedded_head_ = (hdr.flags & 1u) != 0;
        if (!has_embedded_head_ && !output_w_) {
            std::fprintf(stderr, "qwen4_eagle3: external output_w required when embedded head absent in %s\n", path.c_str());
            unload();
            return false;
        }
        tap_layers_.clear();
        for (int i = 0; i < std::min(n_taps_, 3); ++i) {
            if (hdr.tap_layers[i] >= 0) tap_layers_.push_back(hdr.tap_layers[i]);
        }

        // Detect optional 32-byte Q4PACK4R footer for zero-RAM direct mmap TileQ4_0_4r!
        prepacked_ = false;
        size_t data_end_off = mmap_size_;
        if (mmap_size_ > sizeof(Header) + sizeof(GgufFile::PrepackFooter)) {
            GgufFile::PrepackFooter ft {};
            std::memcpy(&ft, base + mmap_size_ - sizeof(ft), sizeof(ft));
            if (std::memcmp(ft.magic, "Q4PACK4R", 8) == 0 && ft.version == 1 &&
                ft.magic_tail == 0x51345041434B3452ull &&
                ft.orig_size == mmap_size_ - sizeof(ft)) {
                prepacked_ = true;
                data_end_off = static_cast<size_t>(ft.orig_size);
            }
        }

        const uint8_t * p = base + sizeof(Header);
        const uint8_t * end = base + data_end_off;
        auto need = [&](size_t bytes) -> const uint8_t * {
            if (p + bytes > end) return nullptr;
            const uint8_t * cur = p;
            p += bytes;
            return cur;
        };

        // 1. Shortlist token table d2t[S]
        const uint8_t * d2t_raw = need(static_cast<size_t>(S_) * sizeof(int32_t));
        if (!d2t_raw) { unload(); return false; }
        d2t_.resize(S_);
        std::memcpy(d2t_.data(), d2t_raw, static_cast<size_t>(S_) * sizeof(int32_t));

        // 2. Five F32 RMSNorm weights (6 if n_taps > 1: fuse_norm? No: h_norm, e_norm, attn_norm, ffn_norm, out_norm)
        const size_t norm_bytes = static_cast<size_t>(H_) * sizeof(float);
        h_norm_    = reinterpret_cast<const float *>(need(norm_bytes));
        e_norm_    = reinterpret_cast<const float *>(need(norm_bytes));
        attn_norm_ = reinterpret_cast<const float *>(need(norm_bytes));
        ffn_norm_  = reinterpret_cast<const float *>(need(norm_bytes));
        out_norm_  = reinterpret_cast<const float *>(need(norm_bytes));
        if (!h_norm_ || !e_norm_ || !attn_norm_ || !ffn_norm_ || !out_norm_) { unload(); return false; }

        // 3. Q4_0 matrices (in exact canonical order)
        const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        pool_->begin_active();
        auto bind_q4 = [&](int rows, int cols, PackedQ4_0 & dst) -> bool {
            const size_t bytes = static_cast<size_t>(rows) * (static_cast<size_t>(cols) / 32u) * 18u;
            const uint8_t * raw = need(bytes);
            if (!raw) return false;
            if (prepacked_ && (rows & 3) == 0 && (cols & 31) == 0) {
                dst.attach_external(const_cast<uint8_t *>(raw), rows, cols, 32);
                return true;
            }
            dst.allocate(rows, cols, 32);
            TensorInfo ti;
            ti.ne[0] = cols; ti.ne[1] = rows; ti.type = TensorType::Q4_0; ti.data = raw;
            const int ng = (rows + 3) / 4;
            pool_->parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) dst.pack_row_group(ti, g * 4);
            });
            const uintptr_t a0 = (reinterpret_cast<uintptr_t>(raw) + ps - 1) & ~(ps - 1);
            const uintptr_t a1 = (reinterpret_cast<uintptr_t>(raw + bytes)) & ~(ps - 1);
            if (a1 > a0) {
                const size_t clen = a1 - a0;
                ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                const off_t foff = static_cast<off_t>(a0 - reinterpret_cast<uintptr_t>(mmap_ptr_));
                ::posix_fadvise(fd_, foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
#endif
            }
            return true;
        };

        bool ok = true;
        if (n_taps_ > 1) ok = ok && bind_q4(H_, n_taps_ * H_, p_fc_fuse_);
        ok = ok && bind_q4(H_, 2 * H_, p_fc_)
                && bind_q4(NH_ * HD_, H_, p_wq_)
                && bind_q4(NKV_ * HD_, H_, p_wk_)
                && bind_q4(NKV_ * HD_, H_, p_wv_)
                && bind_q4(H_, NH_ * HD_, p_wo_)
                && bind_q4(I_, H_, p_wgate_)
                && bind_q4(I_, H_, p_wup_)
                && bind_q4(H_, I_, p_wdown_);
        if (has_embedded_head_) {
            ok = ok && bind_q4(S_, H_, p_head_);
        }
        pool_->end_active();
        if (!ok) {
            std::fprintf(stderr, "qwen4_eagle3: truncated Q4_0 matrix data in %s\n", path.c_str());
            unload();
            return false;
        }

        // Precompute RoPE table + allocate FP16 KV cache & zero-malloc scratch buffers
        max_ctx_ = std::max(max_ctx, 512);
        rope_inv_.resize(HD_ / 2);
        for (int i = 0; i < HD_ / 2; ++i) {
            rope_inv_[i] = 1.0 / std::pow(static_cast<double>(rope_theta_), (2.0 * i) / static_cast<double>(HD_));
        }
        const size_t kv_elems = static_cast<size_t>(max_ctx_ + 64) * NKV_ * HD_;
        k_cache_.assign(kv_elems, static_cast<KvElem>(0.0f));
        v_cache_.assign(kv_elems, static_cast<KvElem>(0.0f));

        const int q_dim = NH_ * HD_;
        const int kv_dim = NKV_ * HD_;
        const int max_k = std::max({n_taps_ * H_, 2 * H_, I_, q_dim});

        cur_fused_h_.assign(H_, 0.0f);
        fuse_in_buf_.resize(static_cast<size_t>(kMaxBatch) * n_taps_ * H_);
        fuse_out_buf_.resize(static_cast<size_t>(kMaxBatch) * H_);
        cat_buf_.resize(static_cast<size_t>(kMaxBatch) * 2 * H_);
        h_buf_.resize(static_cast<size_t>(kMaxBatch) * H_);
        xn_buf_.resize(static_cast<size_t>(kMaxBatch) * H_);
        q_buf_.resize(static_cast<size_t>(kMaxBatch) * q_dim);
        k_buf_.resize(static_cast<size_t>(kMaxBatch) * kv_dim);
        v_buf_.resize(static_cast<size_t>(kMaxBatch) * kv_dim);
        ao_buf_.resize(static_cast<size_t>(kMaxBatch) * q_dim);
        o_buf_.resize(static_cast<size_t>(kMaxBatch) * H_);
        gate_buf_.resize(static_cast<size_t>(kMaxBatch) * I_);
        up_buf_.resize(static_cast<size_t>(kMaxBatch) * I_);
        logits_buf_.resize(static_cast<size_t>(4) * S_);
        tree_h_out_.resize(static_cast<size_t>(SpecTree::kMaxNodes) * H_);
        emb_tmp_.resize(H_);
        step_hin_buf_.resize(static_cast<size_t>(2) * H_);
        step_hout_buf_.resize(static_cast<size_t>(2) * H_);
        commit_fused_buf_.resize(static_cast<size_t>(kMaxBatch) * H_);
        commit_hseq_buf_.resize(static_cast<size_t>(kMaxBatch) * H_);
        b_q8_.resize(static_cast<size_t>(kMaxBatch) * (max_k / 32 + 2));
        b_pre32_.resize(static_cast<size_t>(kMaxBatch) * (max_k / 32 + 2));
        q8_ptrs_.resize(kMaxBatch);
        pre32_ptrs_.resize(kMaxBatch);
        y_ptrs_.resize(kMaxBatch);
        y2_ptrs_.resize(kMaxBatch);
        y3_ptrs_.resize(kMaxBatch);

        reset();
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    bool prepacked() const { return prepacked_; }
    int shortlist_size() const { return S_; }
    const std::vector<int32_t> & shortlist() const { return d2t_; }
    int n_taps() const { return n_taps_; }
    const std::vector<int> & tap_layers() const { return tap_layers_; }
    int kv_pos() const { return kv_pos_; }
    bool is_synced(int n_cached) const { return has_cur_h_ && (kv_pos_ + 1 == n_cached); }

    void reset() {
        kv_pos_ = 0;
        hist_len_ = 0;
        has_cur_h_ = false;
        std::fill(cur_fused_h_.begin(), cur_fused_h_.end(), 0.0f);
    }

    // Tarkh v2.1.4: Bit-exact O(1) EAGLE-3 KV truncation on multi-turn prefix cache hits
    // (e.g. MiniCPM5-15B Turn 2+ Chat / Pi / OpenCode / Hermes Agent). Without this,
    // any engine_.truncate_pos(lcp) desynced EAGLE-3 and permanently disabled drafting (spec=0/0)!
    bool truncate_kv(int new_n_cached) {
        if (!loaded_) return false;
        if (new_n_cached <= 0) {
            reset();
            return true;
        }
        const int last_pos = new_n_cached - 1;
        if (has_cur_h_ && last_pos >= 0 && last_pos <= kv_pos_ && last_pos < hist_len_) {
            kv_pos_ = last_pos;
            hist_len_ = new_n_cached;
            const KvElem * src = fused_h_hist_.data() + static_cast<size_t>(last_pos) * H_;
            for (int i = 0; i < H_; ++i) cur_fused_h_[i] = static_cast<float>(src[i]);
            has_cur_h_ = true;
            return true;
        }
        reset();
        return false;
    }

    struct Checkpoint {
        int kv_pos = 0;
        bool has_cur_h = false;
        std::vector<float> cur_fused_h;
        void clear() { kv_pos = 0; has_cur_h = false; cur_fused_h.clear(); }
    };

    void save_checkpoint(Checkpoint & c) const {
        if (!loaded_ || !has_cur_h_) { c.clear(); return; }
        c.kv_pos = kv_pos_;
        c.has_cur_h = has_cur_h_;
        c.cur_fused_h = cur_fused_h_;
    }

    // Restores append-only EAGLE-3 KV cursor + cur_fused_h_ if the KV prefix [0..c.kv_pos-1] is intact.
    bool restore_checkpoint(const Checkpoint & c) {
        if (!loaded_ || !c.has_cur_h || c.kv_pos > kv_pos_ ||
            static_cast<int>(c.cur_fused_h.size()) != H_) {
            reset();
            return false;
        }
        kv_pos_ = c.kv_pos;
        has_cur_h_ = true;
        cur_fused_h_ = c.cur_fused_h;
        return true;
    }

    // Fuse `n` target tap rows [n, n_taps * H] -> out [n, H] (or passthrough if n_taps == 1)
    void fuse_taps(const float * taps, int n, float * out) {
        if (n <= 0) return;
        if (n_taps_ <= 1) {
            std::memcpy(out, taps, static_cast<size_t>(n) * H_ * sizeof(float));
            return;
        }
        const int in_dim = n_taps_ * H_;
        for (int off = 0; off < n; off += kMaxBatch) {
            const int B = std::min(kMaxBatch, n - off);
            quant_prepare_pre32(taps + static_cast<size_t>(off) * in_dim, in_dim, in_dim, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = out + static_cast<size_t>(off + b) * H_;
            pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
                matvec_packed_q4_0_pre_batch(p_fc_fuse_, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
            });
        }
    }

    // Prefill EAGLE-3 context after target prompt prefill of P tokens [0..P-1]:
    // Feeds (fuse(taps[0..P-2]), tokens[1..P-1]) into KV slots [0..P-2], saves cur_fused_h_ = fuse(taps[P-1]).
    void prefill_context(const float * all_taps, const int32_t * tokens, int P) {
        if (!loaded_ || P <= 0) return;
        reset();
        pool_->begin_active();
        if (P > 1) {
            const int N = P - 1;
            const int in_dim = n_taps_ * H_;
            for (int off = 0; off < N; off += kMaxBatch) {
                const int B = std::min(kMaxBatch, N - off);
                if (kv_pos_ + B >= max_ctx_) break;
                fuse_taps(all_taps + static_cast<size_t>(off) * in_dim, B, fuse_out_buf_.data());
                save_fused_hist(off, B, fuse_out_buf_.data());
                run_layer_batch(B, fuse_out_buf_.data(), tokens + off + 1, kv_pos_, /*write_committed=*/true, nullptr);
                kv_pos_ += B;
            }
        }
        // Save last prompt position's fused hidden for first draft round!
        fuse_taps(all_taps + static_cast<size_t>(P - 1) * n_taps_ * H_, 1, cur_fused_h_.data());
        save_fused_hist(P - 1, 1, cur_fused_h_.data());
        has_cur_h_ = true;
        pool_->end_active();
    }

    // Advance committed context after a prompt chunk, plain step (1 token), or accepted path of length n_acc_path (>= 1).
    // Handles both initial chunk (!has_cur_h_: pairs taps[0..n-2] with toks[1..n-1]) and continuation chunks!
    void commit_accepted(const float * acc_taps, const int32_t * acc_toks, int n_acc_path) {
        if (!loaded_ || n_acc_path <= 0) return;
        pool_->begin_active();
        if (commit_fused_buf_.size() < static_cast<size_t>(n_acc_path) * H_) {
            commit_fused_buf_.resize(static_cast<size_t>(n_acc_path) * H_);
        }
        float * fused_p = commit_fused_buf_.data();
        fuse_taps(acc_taps, n_acc_path, fused_p);

        if (!has_cur_h_) {
            save_fused_hist(0, n_acc_path, fused_p);
            if (n_acc_path > 1) {
                const int N = n_acc_path - 1;
                for (int off = 0; off < N; off += kMaxBatch) {
                    const int B = std::min(kMaxBatch, N - off);
                    if (kv_pos_ + B >= max_ctx_) break;
                    run_layer_batch(B, fused_p + static_cast<size_t>(off) * H_, acc_toks + off + 1, kv_pos_, true, nullptr);
                    kv_pos_ += B;
                }
            }
            std::memcpy(cur_fused_h_.data(), fused_p + static_cast<size_t>(n_acc_path - 1) * H_, static_cast<size_t>(H_) * sizeof(float));
            has_cur_h_ = true;
            pool_->end_active();
            return;
        }

        const int pos_start = kv_pos_ + 1;
        save_fused_hist(pos_start, n_acc_path, fused_p);
        if (commit_hseq_buf_.size() < static_cast<size_t>(n_acc_path) * H_) {
            commit_hseq_buf_.resize(static_cast<size_t>(n_acc_path) * H_);
        }
        float * hseq_p = commit_hseq_buf_.data();
        std::memcpy(hseq_p, cur_fused_h_.data(), static_cast<size_t>(H_) * sizeof(float));
        if (n_acc_path > 1) {
            std::memcpy(hseq_p + H_, fused_p, static_cast<size_t>(n_acc_path - 1) * H_ * sizeof(float));
        }
        for (int off = 0; off < n_acc_path; off += kMaxBatch) {
            const int B = std::min(kMaxBatch, n_acc_path - off);
            if (kv_pos_ + B >= max_ctx_) break;
            run_layer_batch(B, hseq_p + static_cast<size_t>(off) * H_, acc_toks + off, kv_pos_, true, nullptr);
            kv_pos_ += B;
        }
        std::memcpy(cur_fused_h_.data(), fused_p + static_cast<size_t>(n_acc_path - 1) * H_, static_cast<size_t>(H_) * sizeof(float));
        pool_->end_active();
    }

    // Dynamic Probability-Pruned Beam-Tree Draft (READ-ONLY on committed kv_pos_!):
    // Builds topological SpecTree (node 0 = anchor_tok) up to `max_nodes` (default 10) and `max_depth` (default 5).
    // Returns number of drafted tokens (tree.n_nodes - 1).
    int draft_tree(int32_t anchor_tok, int max_depth, SpecTree & tree,
                   int max_nodes = 10, float branch_thresh = 0.14f, float min_cum_p = 0.10f,
                   int depth_shortlist_limit = 0, float min_root_p = 0.0f) {
        tree.n_nodes = 0;
        if (!loaded_ || !has_cur_h_ || max_depth <= 0 || max_nodes < 2 || kv_pos_ + max_nodes + 2 >= max_ctx_) {
            return 0;
        }
        const int cap = std::min(max_nodes, SpecTree::kMaxNodes);
        const int depth_cap = std::min(max_depth, 6);

        tree.tokens[0] = anchor_tok;
        tree.parents[0] = -1;
        tree.n_nodes = 1;

        // Track per-node ancestor chain inside draft KV slots [kv_pos_ + 0 .. kv_pos_ + cap - 1]
        int node_depth[SpecTree::kMaxNodes] = {};
        int node_anc_len[SpecTree::kMaxNodes] = {};
        int node_anc[SpecTree::kMaxNodes][8] = {};
        node_depth[0] = 0;
        node_anc_len[0] = 1;
        node_anc[0][0] = 0;

        pool_->begin_active();

        // Depth 0: evaluate root (cur_fused_h_, anchor_tok) at temp KV slot kv_pos_ + 0
        run_layer_tree_step(1, cur_fused_h_.data(), &anchor_tok,
                            /*kv_slots=*/&node_anc[0][0], /*rope_depths=*/&node_depth[0],
                            /*anc_lists=*/node_anc, /*anc_lens=*/node_anc_len,
                            tree_h_out_.data());

        struct Cand { int parent; int32_t tok; float prob; float cum_p; int depth; };
        // Depth-adaptive frequency-prefix shortlist truncation (100% lossless via exact target verify!)
        const int root_sl  = S_;
        const int depth_sl = (depth_shortlist_limit >= 256 && depth_shortlist_limit < S_)
                           ? ((depth_shortlist_limit + 3) & ~3) : S_;
        const float bail_p = min_root_p;
        auto topk_from_h = [&](int B, const int * parents, const float * parent_cum, const int * parent_depth,
                               const float * h_rows, int k_per_node, int s_lim, std::vector<Cand> & out) {
            const int S_eff = std::min(S_, std::max(256, s_lim));
            score_shortlist_batch(B, h_rows, logits_buf_.data(), S_eff);
            for (int b = 0; b < B; ++b) {
                const float * lg = logits_buf_.data() + static_cast<size_t>(b) * S_;
                float max_v = -1e30f;
                int top_idx[4] = {-1, -1, -1, -1};
                float top_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                for (int i = 0; i < S_eff; ++i) {
                    const float v = lg[i];
                    if (v > max_v) max_v = v;
                    if (v > top_v[k_per_node - 1]) {
                        int pos = k_per_node - 1;
                        while (pos > 0 && v > top_v[pos - 1]) {
                            top_v[pos] = top_v[pos - 1];
                            top_idx[pos] = top_idx[pos - 1];
                            --pos;
                        }
                        top_v[pos] = v;
                        top_idx[pos] = i;
                    }
                }
                float z = 0.0f;
                for (int i = 0; i < S_eff; ++i) {
                    const float diff = lg[i] - max_v;
                    if (diff > -14.0f) z += fast_exp_neg(diff);
                }
                const float inv_z = 1.0f / std::max(z, 1e-12f);
                for (int k = 0; k < k_per_node; ++k) {
                    if (top_idx[k] < 0) continue;
                    const float p = fast_exp_neg(top_v[k] - max_v) * inv_z;
                    out.push_back({parents[b], d2t_[top_idx[k]], p, parent_cum[b] * p, parent_depth[b] + 1});
                }
            }
        };

        std::vector<Cand> pool_cands;
        pool_cands.reserve(32);
        const int root_id = 0;
        const float root_cum = 1.0f;
        const int root_dep = 0;
        topk_from_h(1, &root_id, &root_cum, &root_dep, tree_h_out_.data(), std::min(3, cap - 1), root_sl, pool_cands);

        // Respect caller's min_cum_p on non-i8mm SDOT where every extra MoE node has steep marginal cost!
        float min_eff = std::max(0.01f, min_cum_p);
#if defined(__ARM_FEATURE_MATMUL_INT8)
        min_eff = std::min(min_cum_p, 0.03f);
#endif
        const int max_step_b = (cap <= 4) ? 1 : 2;
        int child_count[SpecTree::kMaxNodes] = {};

        while (tree.n_nodes < cap && !pool_cands.empty()) {
            std::sort(pool_cands.begin(), pool_cands.end(), [](const Cand & a, const Cand & b) {
                return a.cum_p > b.cum_p;
            });

            int exp_ids[2];
            float exp_cum[2];
            int exp_dep[2];
            int32_t step_toks[2];
            int step_slots[2];
            int step_depths[2];
            int step_anc[2][8];
            int step_anc_len[2];
            int n_exp = 0;

            float first_cum = -1.0f;
            size_t pick_idx = 0;
            while (pick_idx < pool_cands.size() && tree.n_nodes < cap && n_exp < max_step_b) {
                const Cand c = pool_cands[pick_idx];
                if (c.depth > depth_cap) {
                    pool_cands.erase(pool_cands.begin() + static_cast<ptrdiff_t>(pick_idx));
                    continue;
                }
                if (tree.n_nodes == 1 && bail_p > 0.0f && c.cum_p < bail_p) break;
                if (tree.n_nodes > 1 && c.cum_p < min_eff) break;
                if (child_count[c.parent] > 0 && (branch_thresh > 1.0f || (c.prob < branch_thresh && c.cum_p < 0.20f))) {
                    pool_cands.erase(pool_cands.begin() + static_cast<ptrdiff_t>(pick_idx));
                    continue;
                }
                if (n_exp > 0 && c.cum_p < 0.50f * first_cum) break;

                pool_cands.erase(pool_cands.begin() + static_cast<ptrdiff_t>(pick_idx));
                if (first_cum < 0.0f) first_cum = c.cum_p;

                const int nid = tree.n_nodes++;
                tree.tokens[nid] = c.tok;
                tree.parents[nid] = c.parent;
                node_depth[nid] = c.depth;
                ++child_count[c.parent];
                const int plen = node_anc_len[c.parent];
                for (int a = 0; a < plen; ++a) node_anc[nid][a] = node_anc[c.parent][a];
                node_anc[nid][plen] = nid;
                node_anc_len[nid] = plen + 1;

                if (tree.n_nodes < cap && c.depth < depth_cap) {
                    exp_ids[n_exp] = nid;
                    exp_cum[n_exp] = c.cum_p;
                    exp_dep[n_exp] = c.depth;
                    step_toks[n_exp] = c.tok;
                    step_slots[n_exp] = nid;
                    step_depths[n_exp] = c.depth;
                    for (int a = 0; a < node_anc_len[nid]; ++a) step_anc[n_exp][a] = node_anc[nid][a];
                    step_anc_len[n_exp] = node_anc_len[nid];
                    const float * ph = tree_h_out_.data() + static_cast<size_t>(c.parent) * H_;
                    std::memcpy(step_hin_buf_.data() + static_cast<size_t>(n_exp) * H_, ph, static_cast<size_t>(H_) * sizeof(float));
                    ++n_exp;
                }
            }
            if (n_exp == 0) {
                if (tree.n_nodes >= cap || first_cum < 0.0f) break;
                continue;
            }
            run_layer_tree_step(n_exp, step_hin_buf_.data(), step_toks,
                                step_slots, step_depths, step_anc, step_anc_len, step_hout_buf_.data());
            for (int f = 0; f < n_exp; ++f) {
                std::memcpy(tree_h_out_.data() + static_cast<size_t>(exp_ids[f]) * H_,
                            step_hout_buf_.data() + static_cast<size_t>(f) * H_,
                            static_cast<size_t>(H_) * sizeof(float));
            }
            topk_from_h(n_exp, exp_ids, exp_cum, exp_dep, step_hout_buf_.data(), 2, depth_sl, pool_cands);
        }

        pool_->end_active();
        return tree.n_nodes - 1;
    }

    // In-place bijective TileQ4_0_4r pre-pack / unpack for QE3Q4001 files (0 extra RAM at load!)
    static int repack_inplace(const std::string & path, bool unpack = false) {
        int fd = ::open(path.c_str(), O_RDWR);
        if (fd < 0) { std::perror("open QE3Q4001 O_RDWR"); return 1; }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(Header)) { ::close(fd); return 1; }
        const size_t fsz = static_cast<size_t>(st.st_size);
        Header hdr {};
        if (::pread(fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr)) ||
            std::memcmp(hdr.magic, "QE3Q4001", 8) != 0) {
            std::fprintf(stderr, "qwen4_eagle3 repack: not a QE3Q4001 file\n");
            ::close(fd); return 1;
        }
        bool already = false;
        if (fsz > sizeof(Header) + sizeof(GgufFile::PrepackFooter)) {
            GgufFile::PrepackFooter ft {};
            if (::pread(fd, &ft, sizeof(ft), static_cast<off_t>(fsz - sizeof(ft))) == static_cast<ssize_t>(sizeof(ft)) &&
                std::memcmp(ft.magic, "Q4PACK4R", 8) == 0 && ft.version == 1 &&
                ft.magic_tail == 0x51345041434B3452ull && ft.orig_size == fsz - sizeof(ft)) {
                already = true;
            }
        }
        if (!unpack && already) { std::printf("qwen4_eagle3: %s already pre-packed\n", path.c_str()); ::close(fd); return 0; }
        if (unpack && !already) { std::printf("qwen4_eagle3: %s not pre-packed\n", path.c_str()); ::close(fd); return 0; }

        const int H = static_cast<int>(hdr.n_embd);
        const int NH = static_cast<int>(hdr.n_head);
        const int NKV = static_cast<int>(hdr.n_head_kv);
        const int HD = static_cast<int>(hdr.head_dim);
        const int I = static_cast<int>(hdr.n_ff);
        const int S = static_cast<int>(hdr.shortlist_size);
        const int NT = static_cast<int>(hdr.n_taps);

        std::vector<std::pair<int, int>> mats;
        if (NT > 1) mats.push_back({H, NT * H});
        mats.push_back({H, 2 * H});
        mats.push_back({NH * HD, H});
        mats.push_back({NKV * HD, H});
        mats.push_back({NKV * HD, H});
        mats.push_back({H, NH * HD});
        mats.push_back({I, H});
        mats.push_back({I, H});
        mats.push_back({H, I});
        if (hdr.flags & 1u) mats.push_back({S, H});

        size_t off = sizeof(Header) + static_cast<size_t>(S) * sizeof(int32_t) + 5u * static_cast<size_t>(H) * sizeof(float);
        std::vector<uint8_t> buf, tmp_u;
        std::vector<TileQ4_0_4r> tmp_p;
        size_t total_b = 0;
        for (const auto & [rows, cols] : mats) {
            const size_t rb = (static_cast<size_t>(cols) / 32u) * 18u;
            const size_t gb = 4u * rb;
            buf.resize(gb);
            for (int r = 0; r < rows; r += 4) {
                const off_t roff = static_cast<off_t>(off + static_cast<size_t>(r) * rb);
                if (::pread(fd, buf.data(), gb, roff) != static_cast<ssize_t>(gb)) { ::close(fd); return 1; }
                if (!unpack) PackedQ4_0::pack_4rows_inplace(buf.data(), cols, tmp_p);
                else         PackedQ4_0::unpack_4rows_inplace(buf.data(), cols, tmp_u);
                if (::pwrite(fd, buf.data(), gb, roff) != static_cast<ssize_t>(gb)) { ::close(fd); return 1; }
            }
            off += static_cast<size_t>(rows) * rb;
            total_b += static_cast<size_t>(rows) * rb;
        }
        if (!unpack) {
            GgufFile::PrepackFooter ft {};
            std::memcpy(ft.magic, "Q4PACK4R", 8);
            ft.version = 1;
            ft.n_tensors = static_cast<uint32_t>(mats.size());
            ft.orig_size = static_cast<uint64_t>(fsz);
            ft.magic_tail = 0x51345041434B3452ull;
            if (::pwrite(fd, &ft, sizeof(ft), static_cast<off_t>(fsz)) != static_cast<ssize_t>(sizeof(ft))) { ::close(fd); return 1; }
        } else {
            if (::ftruncate(fd, static_cast<off_t>(fsz - sizeof(GgufFile::PrepackFooter))) != 0) { ::close(fd); return 1; }
        }
        ::fsync(fd);
        ::close(fd);
        std::printf("qwen4_eagle3: %s %zu Q4_0 matrices (%.2f MiB) in-place (0 extra RAM)\n",
                    unpack ? "UNPACKED" : "PRE-PACKED TileQ4_0_4r", mats.size(), total_b / 1048576.0);
        return 0;
    }

private:
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    using KvElem = __fp16;
#else
    using KvElem = float;
#endif

    int fd_ = -1;
    void * mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    bool loaded_ = false;
    bool prepacked_ = false;
    bool has_embedded_head_ = true;

    ThreadPool * pool_ = nullptr;
    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_w_ = nullptr;
    std::function<void(int32_t, float *)> read_embd_;

    int H_ = 2048, NH_ = 16, NKV_ = 2, HD_ = 128, I_ = 6144, S_ = 24576, n_taps_ = 3;
    float rope_theta_ = 10000000.0f, eps_ = 1e-6f;
    std::vector<int> tap_layers_;
    std::vector<int32_t> d2t_;

    const float * h_norm_ = nullptr;
    const float * e_norm_ = nullptr;
    const float * attn_norm_ = nullptr;
    const float * ffn_norm_ = nullptr;
    const float * out_norm_ = nullptr;

    PackedQ4_0 p_fc_fuse_, p_fc_, p_wq_, p_wk_, p_wv_, p_wo_, p_wgate_, p_wup_, p_wdown_, p_head_;

    int max_ctx_ = 4096;
    int kv_pos_ = 0;
    int hist_len_ = 0;
    bool has_cur_h_ = false;
    std::vector<double> rope_inv_;
    std::vector<KvElem> k_cache_, v_cache_; // [max_ctx + 64, NKV, HD]
    std::vector<float> cur_fused_h_;
    std::vector<KvElem> fused_h_hist_; // Lazy FP16 history [<=4096, H] for O(1) truncate_kv()

    void save_fused_hist(int pos0, int n, const float * src) {
        static constexpr int kMaxHistPos = 4096;
        if (pos0 < 0 || n <= 0 || pos0 >= kMaxHistPos) return;
        const int end_p = std::min(kMaxHistPos, pos0 + n);
        const size_t need = static_cast<size_t>(end_p) * static_cast<size_t>(H_);
        if (fused_h_hist_.size() < need) {
            const size_t cap = std::min<size_t>(
                static_cast<size_t>(kMaxHistPos) * static_cast<size_t>(H_),
                std::max<size_t>(need, fused_h_hist_.size() * 2u));
            fused_h_hist_.resize(cap);
        }
        const int cnt = end_p - pos0;
        for (int i = 0; i < cnt; ++i) {
            store_kv(fused_h_hist_.data() + static_cast<size_t>(pos0 + i) * H_,
                     src + static_cast<size_t>(i) * H_, H_);
        }
        if (end_p > hist_len_) hist_len_ = end_p;
    }

    std::vector<float> fuse_in_buf_, fuse_out_buf_, cat_buf_, h_buf_, xn_buf_;
    std::vector<float> q_buf_, k_buf_, v_buf_, ao_buf_, o_buf_, gate_buf_, up_buf_, logits_buf_, tree_h_out_;
    std::vector<float> emb_tmp_, step_hin_buf_, step_hout_buf_, commit_fused_buf_, commit_hseq_buf_;
    std::vector<BlockQ8_0> b_q8_;
    std::vector<PreQ8_0_32> b_pre32_;
    std::vector<const BlockQ8_0 *> q8_ptrs_;
    std::vector<const PreQ8_0_32 *> pre32_ptrs_;
    std::vector<float *> y_ptrs_, y2_ptrs_, y3_ptrs_;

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
        const float32x4_t one = vdupq_n_f32(1.0f);
        return vmulq_f32(x, vdivq_f32(one, vaddq_f32(one, neon_exp_f32x4(vnegq_f32(x)))));
    }
#endif

    static inline void rmsnorm_1d(const float * x, const float * w, float * out, int n, float eps) {
#if defined(__aarch64__)
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 7 < n; i += 8) {
            const float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
            a0 = vfmaq_f32(a0, v0, v0); a1 = vfmaq_f32(a1, v1, v1);
        }
        float ss = vaddvq_f32(vaddq_f32(a0, a1));
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        const float32x4_t vinv = vdupq_n_f32(inv);
        i = 0;
        for (; i + 7 < n; i += 8) {
            vst1q_f32(out + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vinv), vld1q_f32(w + i)));
            vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
        }
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#else
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
    }

    void compute_rope_cs(int pos, float * ct, float * st) const {
        const int half = HD_ / 2;
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(pos) * rope_inv_[i];
            ct[i] = static_cast<float>(std::cos(ang));
            st[i] = static_cast<float>(std::sin(ang));
        }
    }

    static inline void apply_rope_neox(float * x, const float * ct, const float * st, int hd) {
        const int half = hd / 2;
        int i = 0;
#if defined(__aarch64__)
        for (; i + 3 < half; i += 4) {
            const float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + half);
            const float32x4_t c  = vld1q_f32(ct + i), s = vld1q_f32(st + i);
            vst1q_f32(x + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
            vst1q_f32(x + i + half, vfmaq_f32(vmulq_f32(x0, s), x1, c));
        }
#endif
        for (; i < half; ++i) {
            const float x0 = x[i], x1 = x[i + half];
            x[i]        = x0 * ct[i] - x1 * st[i];
            x[i + half] = x0 * st[i] + x1 * ct[i];
        }
    }

    static inline void store_kv(KvElem * dst, const float * src, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        int i = 0;
        for (; i + 7 < n; i += 8) {
            vst1q_f16(dst + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)), vcvt_f16_f32(vld1q_f32(src + i + 4))));
        }
        for (; i < n; ++i) dst[i] = static_cast<KvElem>(src[i]);
#else
        for (int i = 0; i < n; ++i) dst[i] = static_cast<KvElem>(src[i]);
#endif
    }

    static inline float dot_kv_f32(const KvElem * k, const float * q, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        for (int i = 0; i < n; i += 8) {
            const float16x8_t kh = vld1q_f16(k + i);
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(kh)),  vld1q_f32(q + i));
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(kh)), vld1q_f32(q + i + 4));
        }
        return vaddvq_f32(vaddq_f32(a0, a1));
#else
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += static_cast<float>(k[i]) * q[i];
        return s;
#endif
    }

    static inline void accum_kv_f32(float * acc, const KvElem * v, float w, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t vw = vdupq_n_f32(w);
        for (int i = 0; i < n; i += 8) {
            const float16x8_t vh = vld1q_f16(v + i);
            vst1q_f32(acc + i,     vfmaq_f32(vld1q_f32(acc + i),     vcvt_f32_f16(vget_low_f16(vh)),  vw));
            vst1q_f32(acc + i + 4, vfmaq_f32(vld1q_f32(acc + i + 4), vcvt_f32_f16(vget_high_f16(vh)), vw));
        }
#else
        for (int i = 0; i < n; ++i) acc[i] += static_cast<float>(v[i]) * w;
#endif
    }

    void quant_prepare_pre32(const float * X, int x_stride, int k, int B) {
        const int nb = k / 32;
        for (int b = 0; b < B; ++b) {
            BlockQ8_0 * qptr = b_q8_.data() + static_cast<size_t>(b) * nb;
            PreQ8_0_32 * pptr = b_pre32_.data() + static_cast<size_t>(b) * nb;
            quantize_q8_0(X + static_cast<size_t>(b) * x_stride, qptr, k);
            prepare_q8_0_32(qptr, pptr, k);
            q8_ptrs_[b] = qptr;
            pre32_ptrs_[b] = pptr;
        }
    }

    void score_shortlist_batch(int B, const float * h_rows, float * out_logits, int s_limit = 0) {
        const int S_eff = (s_limit > 0 && s_limit < S_) ? s_limit : S_;
        for (int b = 0; b < B; ++b) {
            rmsnorm_1d(h_rows + static_cast<size_t>(b) * H_, out_norm_, xn_buf_.data() + static_cast<size_t>(b) * H_, H_, eps_);
        }
        quant_prepare_pre32(xn_buf_.data(), H_, H_, B);
        for (int b = 0; b < B; ++b) y_ptrs_[b] = out_logits + static_cast<size_t>(b) * S_;
        if (has_embedded_head_) {
            pool_->parallel_steal(S_eff, 256, [&](int r0, int r1) {
                matvec_packed_q4_0_pre_batch(p_head_, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
            });
        } else {
            const size_t rs = output_w_->row_bytes();
            pool_->parallel_steal(S_eff, 256, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const uint8_t * wp = output_w_->data + static_cast<size_t>(d2t_[r]) * rs;
                    for (int b = 0; b < B; ++b) {
                        y_ptrs_[b][r] = dot_q4_0_q8_0_1r(H_, wp, q8_ptrs_[b]);
                    }
                }
            });
        }
    }

    // Sequential causal batch forward (for prefill / committed catch-up)
    void run_layer_batch(int B, const float * h_in, const int32_t * toks, int pos0, bool /*write_committed*/, float * out_h) {
        int slots[kMaxBatch];
        int depths[kMaxBatch];
        int anc[kMaxBatch][8]; // unused for linear causal path
        int anc_len[kMaxBatch];
        for (int b = 0; b < B; ++b) {
            slots[b] = b;
            depths[b] = b;
            anc_len[b] = 0;
        }
        run_layer_core(B, h_in, toks, pos0, slots, depths, anc, anc_len, /*tree_mode=*/false, out_h);
    }

    // Tree step forward (for read-only draft_tree at arbitrary depth!)
    void run_layer_tree_step(int B, const float * h_in, const int32_t * toks,
                             const int * kv_slots, const int * rope_depths,
                             const int anc_lists[][8], const int * anc_lens, float * out_h) {
        run_layer_core(B, h_in, toks, kv_pos_, kv_slots, rope_depths, anc_lists, anc_lens, /*tree_mode=*/true, out_h);
    }

    void run_layer_core(int B, const float * h_in, const int32_t * toks, int base_pos,
                        const int * kv_slots, const int * rope_depths,
                        const int anc_lists[][8], const int * anc_lens,
                        bool tree_mode, float * out_h) {
        const int q_dim = NH_ * HD_;
        const int kv_dim = NKV_ * HD_;
        const int gqa = NH_ / NKV_;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD_));

        // 1. Fuse [rms_norm(h_in, h_norm), rms_norm(emb(tok), e_norm)] -> p_fc_ -> h_buf_
        for (int b = 0; b < B; ++b) {
            float * cat = cat_buf_.data() + static_cast<size_t>(b) * (2 * H_);
            rmsnorm_1d(h_in + static_cast<size_t>(b) * H_, h_norm_, cat, H_, eps_);
            if (read_embd_) read_embd_(toks[b], emb_tmp_.data());
            else dequant_row(*tok_embd_, toks[b], emb_tmp_.data());
            rmsnorm_1d(emb_tmp_.data(), e_norm_, cat + H_, H_, eps_);
        }
        quant_prepare_pre32(cat_buf_.data(), 2 * H_, 2 * H_, B);
        for (int b = 0; b < B; ++b) y_ptrs_[b] = h_buf_.data() + static_cast<size_t>(b) * H_;
        pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
            matvec_packed_q4_0_pre_batch(p_fc_, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
        });

        // 2. Attn RMSNorm + Fused Q/K/V (or K/V-only fast path when out_h == nullptr -> skips 95% of FLOPs!)
        for (int b = 0; b < B; ++b) {
            rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, attn_norm_,
                       xn_buf_.data() + static_cast<size_t>(b) * H_, H_, eps_);
        }
        quant_prepare_pre32(xn_buf_.data(), H_, H_, B);
        for (int b = 0; b < B; ++b) {
            y_ptrs_[b]  = q_buf_.data() + static_cast<size_t>(b) * q_dim;
            y2_ptrs_[b] = k_buf_.data() + static_cast<size_t>(b) * kv_dim;
            y3_ptrs_[b] = v_buf_.data() + static_cast<size_t>(b) * kv_dim;
        }
        if (!out_h) {
            pool_->parallel_steal(2 * kv_dim, 32, [&](int r0, int r1) {
                if (r0 < kv_dim) matvec_packed_q4_0_pre_batch(p_wk_, r0, std::min(r1, kv_dim), pre32_ptrs_.data(), B, y2_ptrs_.data());
                if (r1 > kv_dim) matvec_packed_q4_0_pre_batch(p_wv_, std::max(0, r0 - kv_dim), r1 - kv_dim, pre32_ptrs_.data(), B, y3_ptrs_.data());
            });
            alignas(64) float ct[64], st[64];
            for (int b = 0; b < B; ++b) {
                compute_rope_cs(base_pos + rope_depths[b], ct, st);
                const int slot = base_pos + kv_slots[b];
                for (int hk = 0; hk < NKV_; ++hk) {
                    float * kh = k_buf_.data() + (static_cast<size_t>(b) * NKV_ + hk) * HD_;
                    apply_rope_neox(kh, ct, st, HD_);
                    const size_t koff = (static_cast<size_t>(slot) * NKV_ + hk) * HD_;
                    store_kv(k_cache_.data() + koff, kh, HD_);
                    store_kv(v_cache_.data() + koff, v_buf_.data() + (static_cast<size_t>(b) * NKV_ + hk) * HD_, HD_);
                }
            }
            return;
        }
        pool_->parallel_steal(q_dim + 2 * kv_dim, 64, [&](int r0, int r1) {
            if (r0 < q_dim) matvec_packed_q4_0_pre_batch(p_wq_, r0, std::min(r1, q_dim), pre32_ptrs_.data(), B, y_ptrs_.data());
            const int kv0 = std::max(0, r0 - q_dim), kv1 = std::min(kv_dim, r1 - q_dim);
            if (kv0 < kv1) matvec_packed_q4_0_pre_batch(p_wk_, kv0, kv1, pre32_ptrs_.data(), B, y2_ptrs_.data());
            const int vv0 = std::max(0, r0 - q_dim - kv_dim), vv1 = std::min(kv_dim, r1 - q_dim - kv_dim);
            if (vv0 < vv1) matvec_packed_q4_0_pre_batch(p_wv_, vv0, vv1, pre32_ptrs_.data(), B, y3_ptrs_.data());
        });

        // 3. RoPE + store K/V into cache slot `base_pos + kv_slots[b]`
        alignas(64) float ct[64], st[64];
        for (int b = 0; b < B; ++b) {
            compute_rope_cs(base_pos + rope_depths[b], ct, st);
            for (int h = 0; h < NH_; ++h) {
                apply_rope_neox(q_buf_.data() + (static_cast<size_t>(b) * NH_ + h) * HD_, ct, st, HD_);
            }
            const int slot = base_pos + kv_slots[b];
            for (int hk = 0; hk < NKV_; ++hk) {
                float * kh = k_buf_.data() + (static_cast<size_t>(b) * NKV_ + hk) * HD_;
                apply_rope_neox(kh, ct, st, HD_);
                const size_t koff = (static_cast<size_t>(slot) * NKV_ + hk) * HD_;
                store_kv(k_cache_.data() + koff, kh, HD_);
                store_kv(v_cache_.data() + koff, v_buf_.data() + (static_cast<size_t>(b) * NKV_ + hk) * HD_, HD_);
            }
        }

        // 4. Exact Causal / Tree GQA FlashAttention (parallel across 16 Q heads!)
        pool_->parallel_steal(NH_, 2, [&](int h0, int h1) {
            alignas(64) float acc[128];
            for (int h = h0; h < h1; ++h) {
                const int hk = h / gqa;
                for (int b = 0; b < B; ++b) {
                    const float * qh = q_buf_.data() + (static_cast<size_t>(b) * NH_ + h) * HD_;
                    std::memset(acc, 0, static_cast<size_t>(HD_) * sizeof(float));
                    float m = -1e30f, se = 0.0f;
                    auto attend = [&](int s) {
                        const size_t off = (static_cast<size_t>(s) * NKV_ + hk) * HD_;
                        const float sc = dot_kv_f32(k_cache_.data() + off, qh, HD_) * scale;
                        float w = 0.0f;
                        if (sc > m) {
                            const float rs = fast_exp_neg(m - sc);
                            se = se * rs + 1.0f;
                            for (int i = 0; i < HD_; ++i) acc[i] *= rs;
                            m = sc; w = 1.0f;
                        } else if (sc > m - 14.0f) {
                            w = fast_exp_neg(sc - m);
                            se += w;
                        }
                        if (w > 0.0f) accum_kv_f32(acc, v_cache_.data() + off, w, HD_);
                    };
                    // Tarkh-Turbo v16.5: O(1) Sink(32)+Local(512) window on 1-layer EAGLE-3 drafter!
                    // Target verifies exact 128K attention (100% lossless output!), keeping draft O(1) ~8.5ms even at 128K!
                    static constexpr int kDraftSink = 32;
                    static constexpr int kDraftLocal = 512;
                    if (tree_mode) {
                        if (base_pos <= kDraftSink + kDraftLocal) {
                            for (int s = 0; s < base_pos; ++s) attend(s);
                        } else {
                            for (int s = 0; s < kDraftSink; ++s) attend(s);
                            for (int s = base_pos - kDraftLocal; s < base_pos; ++s) attend(s);
                        }
                        for (int ai = 0; ai < anc_lens[b]; ++ai) attend(base_pos + anc_lists[b][ai]);
                    } else {
                        const int seq_len = base_pos + b + 1;
                        if (seq_len <= kDraftSink + kDraftLocal) {
                            for (int s = 0; s < seq_len; ++s) attend(s);
                        } else {
                            for (int s = 0; s < kDraftSink; ++s) attend(s);
                            for (int s = seq_len - kDraftLocal; s < seq_len; ++s) attend(s);
                        }
                    }
                    const float inv_e = 1.0f / std::max(se, 1e-12f);
                    float * oh = ao_buf_.data() + (static_cast<size_t>(b) * NH_ + h) * HD_;
                    for (int i = 0; i < HD_; ++i) oh[i] = acc[i] * inv_e;
                }
            }
        });

        // If caller only wanted KV cache populated (e.g. prefill / commit), we're DONE!
        if (!out_h) return;

        // 5. Output projection + residual + FFN RMSNorm + SwiGLU FFN + residual
        quant_prepare_pre32(ao_buf_.data(), q_dim, q_dim, B);
        for (int b = 0; b < B; ++b) y_ptrs_[b] = o_buf_.data() + static_cast<size_t>(b) * H_;
        pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
            matvec_packed_q4_0_pre_batch(p_wo_, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
        });
        for (int i = 0; i < B * H_; ++i) h_buf_[i] += o_buf_[i];
        for (int b = 0; b < B; ++b) {
            rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, ffn_norm_,
                       xn_buf_.data() + static_cast<size_t>(b) * H_, H_, eps_);
        }
        quant_prepare_pre32(xn_buf_.data(), H_, H_, B);
        for (int b = 0; b < B; ++b) {
            y_ptrs_[b]  = gate_buf_.data() + static_cast<size_t>(b) * I_;
            y2_ptrs_[b] = up_buf_.data()   + static_cast<size_t>(b) * I_;
        }
        pool_->parallel_steal(2 * I_, 64, [&](int r0, int r1) {
            if (r0 < I_) matvec_packed_q4_0_pre_batch(p_wgate_, r0, std::min(r1, I_), pre32_ptrs_.data(), B, y_ptrs_.data());
            if (r1 > I_) matvec_packed_q4_0_pre_batch(p_wup_, std::max(0, r0 - I_), r1 - I_, pre32_ptrs_.data(), B, y2_ptrs_.data());
        });
        const int tot_i = B * I_;
        int si = 0;
#if defined(__aarch64__)
        for (; si + 3 < tot_i; si += 4) {
            vst1q_f32(gate_buf_.data() + si, vmulq_f32(neon_silu_f32x4(vld1q_f32(gate_buf_.data() + si)), vld1q_f32(up_buf_.data() + si)));
        }
#endif
        for (; si < tot_i; ++si) gate_buf_[si] = silu_f(gate_buf_[si]) * up_buf_[si];
        quant_prepare_pre32(gate_buf_.data(), I_, I_, B);
        for (int b = 0; b < B; ++b) y_ptrs_[b] = o_buf_.data() + static_cast<size_t>(b) * H_;
        pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
            matvec_packed_q4_0_pre_batch(p_wdown_, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
        });
        for (int i = 0; i < B * H_; ++i) out_h[i] = h_buf_[i] + o_buf_[i];
    }
};

} // namespace qc
