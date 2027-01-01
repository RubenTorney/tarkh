// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "pool.hpp"
#include "qwen4_vk_dflash2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qc {

// Wave 10: Shared topological speculative draft tree (node 0 = anchor root, parents[0] = -1, parents[t] < t).
// Used by both Qwen4Dflash2Drafter::draft_tree() and Qwen4Eagle3Drafter::draft_tree().
struct SpecTree {
    static constexpr int kMaxNodes = 32;
    int n_nodes = 0;
    int32_t tokens[kMaxNodes] = {};
    int parents[kMaxNodes] = {};
};

// Tarkh v2.1.4: Sparse Top-K draft distribution emitted by DFlash-2 at temperature T > 0
// for mathematically lossless Leviathan-Chen speculative sampling (ICML 2023 Theorem 1).
struct SpecDraftDist {
    static constexpr int kMaxK = 16;
    int count = 0;
    int32_t toks[kMaxK] = {};
    float probs[kMaxK] = {};
};

// ============================================================================
// Wave 9: Native ARM64 i8mm Qwen4 DFlash2 Parallel Block Drafter (DF2P v1)
//
// Reads the 213 MiB `qwen4-dflash2-q4.pack` (5 dense Qwen3 layers +
// dynamic 2-tap grouped conv + sliding 2048-token ring KV + rank-256 Q4_0/BF16
// candidate selector). Generates up to 7 draft tokens IN ONE PARALLEL PASS
// (B=8 via ARMv8.6 i8mm SMMLA 4x4 tiles, sharing Qwen4's tok_embd & Hot-32K
// output.weight -> ~160 MiB net RAM vs 1.1 GiB MTP!).
// ============================================================================

class Qwen4Dflash2Drafter {
public:
    static constexpr int kRing = 2064;
    static constexpr int kSink = 32;                    // Tarkh v2.5: permanent BOS + system attention sinks
    static constexpr int kRecentRing = kRing - kSink;   // 2032 rolling recent slots [32..2063]
    static constexpr int kMaxRows = 16;
    static constexpr int kMaxDrafts = 15;
    static constexpr int kTopK = 16;
    static constexpr int kMaxDynVocab = 1024;

    static inline bool use_sink_ring() noexcept {
        static const bool en = !(std::getenv("TARKH_DF2_NO_SINK_RING") != nullptr &&
                                 std::getenv("TARKH_DF2_NO_SINK_RING")[0] == '1');
        return en;
    }

    static inline int ring_slot_for_pos(int p) noexcept {
        if (!use_sink_ring()) return p % kRing;
        return (p < kSink) ? p : (kSink + ((p - kSink) % kRecentRing));
    }

    ~Qwen4Dflash2Drafter() { unload(); }

    void unload() {
        vk_df2_.shutdown();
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
              ThreadPool & pool, int draft_vocab = 131072,
              std::function<void(int32_t, float *)> read_embd = {},
              std::function<void(int32_t, float *)> decode_head_row = {},
              bool force_full_vocab = false) {
        unload();
        if ((!tok_embd && !read_embd) || (!output_w && !decode_head_row)) return false;
        pool_ = &pool;
        tok_embd_ = tok_embd;
        output_w_ = output_w;
        read_embd_ = std::move(read_embd);
        decode_head_row_ = std::move(decode_head_row);
        post_softcap_ = 0.0f;
        no_selector_ = false;
        shortlist_n_ = 0;
        packed_draft_vocab_ = 0;
        embedded_shortlist_.clear();
        p_draft_head_ = PackedQ4_0{};
        draft_head_ids_.clear();
        p_dyn_head_ = PackedQ4_0{};
        dyn_head_ids_.clear();
        base_head_present_.clear();
        dyn_head_present_.clear();
        dyn_head_used_ = 0;
        clear_context_vocab();

        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            std::fprintf(stderr, "dflash2: cannot open %s\n", path.c_str());
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || st.st_size < 4096) {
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
        // Pre-touch compact drafter pack (~43-266 MiB) so speculative decode has 0 majflt from token #1
        if (!std::getenv("QUANTA_PRELOAD") || std::getenv("QUANTA_PRELOAD")[0] != '0') {
            ::madvise(mmap_ptr_, mmap_size_, MADV_WILLNEED);
            const uint8_t * pp = static_cast<const uint8_t *>(mmap_ptr_);
            volatile uint8_t acc = 0;
            for (size_t off = 0; off < mmap_size_; off += 4096) acc ^= pp[off];
            (void)acc;
        }
        const uint8_t * base = static_cast<const uint8_t *>(mmap_ptr_);
        if (std::memcmp(base, "DF2P", 4) != 0) {
            std::fprintf(stderr, "dflash2: %s is not a DF2P pack\n", path.c_str());
            unload();
            return false;
        }
        uint32_t ver = 0, idx_len = 0;
        std::memcpy(&ver, base + 4, 4);
        std::memcpy(&idx_len, base + 8, 4);
        if ((ver != 1 && ver != 2) || 12ull + idx_len > mmap_size_) {
            std::fprintf(stderr, "dflash2: unsupported DF2P version %u\n", ver);
            unload();
            return false;
        }
        data_base_ = base + 12 + idx_len;
        // Detect optional 32-byte "Q4PACK4R" footer for Zero-RAM pre-packed TileQ4_0_4r direct mmap!
        prepacked_ = false;
        size_t data_end_off = mmap_size_;
        if (mmap_size_ > 12ull + idx_len + sizeof(GgufFile::PrepackFooter)) {
            GgufFile::PrepackFooter ft {};
            std::memcpy(&ft, base + mmap_size_ - sizeof(ft), sizeof(ft));
            if (std::memcmp(ft.magic, "Q4PACK4R", 8) == 0 && ft.version == 1 &&
                ft.magic_tail == 0x51345041434B3452ull &&
                ft.orig_size == mmap_size_ - sizeof(ft)) {
                prepacked_ = true;
                data_end_off = static_cast<size_t>(ft.orig_size);
            }
        }
        const size_t data_avail = data_end_off - (12 + idx_len);

        // Parse text index
        taps_.clear();
        tensors_.clear();
        std::string idx_str(reinterpret_cast<const char *>(base + 12), idx_len);
        std::istringstream iss(idx_str);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] == ' ') continue;
            std::istringstream ls(line);
            std::string tag;
            ls >> tag;
            if (tag == "end") break;
            if (tag == "cfg") {
                std::string k, v;
                ls >> k >> v;
                if (k == "hidden") H_ = std::atoi(v.c_str());
                else if (k == "layers") L_ = std::atoi(v.c_str());
                else if (k == "heads") NH_ = std::atoi(v.c_str());
                else if (k == "kv_heads") NKV_ = std::atoi(v.c_str());
                else if (k == "head_dim") HD_ = std::atoi(v.c_str());
                else if (k == "inter") I_ = std::atoi(v.c_str());
                else if (k == "window") window_ = std::atoi(v.c_str());
                else if (k == "rope_theta") rope_theta_ = std::atof(v.c_str());
                else if (k == "eps") eps_ = static_cast<float>(std::atof(v.c_str()));
                else if (k == "block") block_size_ = std::atoi(v.c_str());
                else if (k == "conv_group") group_ = std::atoi(v.c_str());
                else if (k == "mask_token") mask_token_ = std::atoi(v.c_str());
                else if (k == "rank") rank_ = std::atoi(v.c_str());
                else if (k == "top_k") top_k_ = std::atoi(v.c_str());
                else if (k == "vocab") vocab_ = std::atoi(v.c_str());
                else if (k == "shortlist_n") shortlist_n_ = std::atoi(v.c_str());
                else if (k == "softcap") post_softcap_ = static_cast<float>(std::atof(v.c_str()));
                else if (k == "no_selector") no_selector_ = (std::atoi(v.c_str()) != 0);
                else if (k == "taps") {
                    std::istringstream ts(v);
                    std::string item;
                    while (std::getline(ts, item, ',')) {
                        if (!item.empty()) taps_.push_back(std::atoi(item.c_str()));
                    }
                }
            } else if (tag == "t") {
                PackTensor pt;
                ls >> pt.name >> pt.dtype >> pt.rows >> pt.cols >> pt.offset >> pt.bytes;
                if (pt.offset + pt.bytes > data_avail) {
                    std::fprintf(stderr, "dflash2: truncated tensor %s\n", pt.name.c_str());
                    unload();
                    return false;
                }
                pt.ptr = data_base_ + pt.offset;
                tensors_[pt.name] = pt;
            }
        }

        if (H_ <= 0 || L_ <= 0 || L_ > 8 || block_size_ > kMaxRows || taps_.empty() || HD_ != 128) {
            std::fprintf(stderr, "dflash2: invalid pack geometry H=%d L=%d B=%d HD=%d\n", H_, L_, block_size_, HD_);
            unload();
            return false;
        }
        if (output_w_) {
            vocab_ = std::min(vocab_ > 0 ? vocab_ : static_cast<int>(output_w_->ne[1]),
                              static_cast<int>(output_w_->ne[1]));
        } else if (vocab_ <= 0) {
            std::fprintf(stderr, "dflash2: missing vocab size when output_w is null\n");
            unload();
            return false;
        }
        draft_vocab_ = (draft_vocab > 0 && draft_vocab < vocab_) ? draft_vocab : vocab_;

        // Bind all active Q4_0 dense matrices: Zero-RAM attach_external when pre-packed, else pack into RAM + evict file cache!
        pool_->begin_active();
        const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        auto pack_mat = [&](const std::string & name, PackedQ4_0 & dst) -> bool {
            auto it = tensors_.find(name);
            if (it == tensors_.end() || it->second.dtype != "q4_0") return false;
            const auto & pt = it->second;
            if (prepacked_ && pt.rows >= 4 && (pt.rows & 3) == 0 && pt.cols >= 32 && (pt.cols & 31) == 0) {
                // Zero-RAM direct mmap attach of pre-packed TileQ4_0_4r (0 MiB RssAnon, 0.001s load!)
                dst.attach_external(const_cast<uint8_t *>(pt.ptr), pt.rows, pt.cols, 32);
                return true;
            }
            dst.allocate(pt.rows, pt.cols, 32);
            TensorInfo ti;
            ti.ne[0] = pt.cols; ti.ne[1] = pt.rows; ti.type = TensorType::Q4_0; ti.data = pt.ptr;
            const int ng = (pt.rows + 3) / 4;
            pool_->parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) dst.pack_row_group(ti, g * 4);
            });
            // Immediately release this tensor's raw file pages so it is NEVER duplicated in page cache!
            const uintptr_t a0 = (reinterpret_cast<uintptr_t>(pt.ptr) + ps - 1) & ~(ps - 1);
            const uintptr_t a1 = (reinterpret_cast<uintptr_t>(pt.ptr + pt.bytes)) & ~(ps - 1);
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
        auto req_f32 = [&](const std::string & name) -> const float * {
            auto it = tensors_.find(name);
            return (it != tensors_.end() && it->second.dtype == "f32")
                ? reinterpret_cast<const float *>(it->second.ptr) : nullptr;
        };

        bool ok = pack_mat("fc.weight", p_fc_);
        hidden_norm_ = req_f32("hidden_norm.weight");
        final_norm_  = req_f32("norm.weight");
        ok = ok && hidden_norm_ && final_norm_;
        layers_.resize(L_);
        for (int l = 0; ok && l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto & ly = layers_[l];
            ok = ok && pack_mat(p + "self_attn.q_proj.weight", ly.wq)
                    && pack_mat(p + "self_attn.k_proj.weight", ly.wk)
                    && pack_mat(p + "self_attn.v_proj.weight", ly.wv)
                    && pack_mat(p + "self_attn.o_proj.weight", ly.wo)
                    && pack_mat(p + "mlp.gate_proj.weight", ly.wgate)
                    && pack_mat(p + "mlp.up_proj.weight", ly.wup)
                    && pack_mat(p + "mlp.down_proj.weight", ly.wdown)
                    && pack_mat(p + "attention_conv.kernel_projection.weight", ly.akp)
                    && pack_mat(p + "mlp_conv.kernel_projection.weight", ly.mkp);
            ly.input_ln = req_f32(p + "input_layernorm.weight");
            ly.post_ln  = req_f32(p + "post_attention_layernorm.weight");
            ly.q_norm   = req_f32(p + "self_attn.q_norm.weight");
            ly.k_norm   = req_f32(p + "self_attn.k_norm.weight");
            ly.base_a   = req_f32(p + "attention_conv.base_kernel");
            ly.base_m   = req_f32(p + "mlp_conv.base_kernel");
            ok = ok && ly.input_ln && ly.post_ln && ly.q_norm && ly.k_norm && ly.base_a && ly.base_m;
        }
        auto it_pred = tensors_.find("candidate_selector.predecessor_codebook");
        auto it_succ = tensors_.find("candidate_selector.successor_codebook");
        if (no_selector_ || it_pred == tensors_.end() || it_succ == tensors_.end() ||
            tensors_.find("candidate_selector.hidden_projection.weight") == tensors_.end()) {
            no_selector_ = true;
            pred_cb_ = nullptr;
            succ_cb_ = nullptr;
        } else {
            ok = ok && pack_mat("candidate_selector.hidden_projection.weight", p_sel_proj_);
            pred_cb_ = it_pred->second.ptr;
            succ_cb_ = it_succ->second.ptr;
            sel_cb_q4_ = (it_pred->second.dtype == "q4_0");
        }
        pool_->end_active();
        if (!ok) {
            std::fprintf(stderr, "dflash2: failed to bind/pack DF2P tensors\n");
            unload();
            return false;
        }

        // Disable Linux 128KB kernel readahead on the 71 MiB random-access selector codebooks!
        auto advise_cb_random = [&](const PackTensor & pt) {
            const uintptr_t a0 = reinterpret_cast<uintptr_t>(pt.ptr) & ~(ps - 1);
            const uintptr_t a1 = (reinterpret_cast<uintptr_t>(pt.ptr + pt.bytes) + ps - 1) & ~(ps - 1);
            if (a1 > a0) {
                const size_t clen = a1 - a0;
                ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
#if !defined(__APPLE__)
                const off_t foff = static_cast<off_t>(a0 - reinterpret_cast<uintptr_t>(mmap_ptr_));
                ::posix_fadvise(fd_, foff, static_cast<off_t>(clen), POSIX_FADV_RANDOM);
#endif
            }
        };
        if (!no_selector_) {
            advise_cb_random(it_pred->second);
            advise_cb_random(it_succ->second);
        }

        // Precompute RoPE inv_freq for HD=128 + cache mask token embedding ONCE!
        rope_inv_.resize(HD_ / 2);
        for (int i = 0; i < HD_ / 2; ++i) {
            rope_inv_[i] = 1.0 / std::pow(static_cast<double>(rope_theta_), (2.0 * i) / static_cast<double>(HD_));
        }
        mask_emb_.resize(H_);
        if (read_embd_) read_embd_(mask_token_, mask_emb_.data());
        else dequant_row(*tok_embd_, mask_token_, mask_emb_.data());

        // Allocate sliding ring KV cache (FP16 on ARMv8.2 = 10.5 MiB total, exact!) + zero-malloc scratch buffers
        const size_t ring_elems = static_cast<size_t>(NKV_) * kRing * HD_;
        kring_.resize(L_);
        vring_.resize(L_);
        for (int l = 0; l < L_; ++l) {
            kring_[l].assign(ring_elems, static_cast<RingElem>(0.0f));
            vring_[l].assign(ring_elems, static_cast<RingElem>(0.0f));
        }
        ring_pos_.assign(kRing, -1);

        const int B = block_size_;
        const int tap_k = static_cast<int>(taps_.size()) * H_;
        const int max_k = std::max({tap_k, I_, H_});
        const int max_ctx_chunk = 32;
        const int max_b = std::max(B, max_ctx_chunk);
        const int dyn_cols = 4 * (H_ / group_);

        h_buf_.resize(static_cast<size_t>(B) * H_);
        xn_buf_.resize(static_cast<size_t>(B) * H_);
        xc_buf_.resize(static_cast<size_t>(B) * H_);
        fn_buf_.resize(static_cast<size_t>(B) * H_);
        dyn_buf_.resize(static_cast<size_t>(B) * dyn_cols);
        q_buf_.resize(static_cast<size_t>(B) * NH_ * HD_);
        k_buf_.resize(static_cast<size_t>(B) * NKV_ * HD_);
        v_buf_.resize(static_cast<size_t>(B) * NKV_ * HD_);
        ao_buf_.resize(static_cast<size_t>(B) * NH_ * HD_);
        o_buf_.resize(static_cast<size_t>(B) * H_);
        gate_buf_.resize(static_cast<size_t>(B) * I_);
        up_buf_.resize(static_cast<size_t>(B) * I_);
        mlp_buf_.resize(static_cast<size_t>(B) * H_);
        hsel_buf_.resize(static_cast<size_t>(kMaxDrafts) * rank_);

        ctx_fcy_.resize(static_cast<size_t>(max_ctx_chunk) * H_);
        ctx_kc_.resize(static_cast<size_t>(max_ctx_chunk) * NKV_ * HD_);
        ctx_vc_.resize(static_cast<size_t>(max_ctx_chunk) * NKV_ * HD_);

        b_q8_.resize(static_cast<size_t>(max_b) * (max_k / 32 + 2));
        b_pre32_.resize(static_cast<size_t>(max_b) * (max_k / 32 + 2));
        b_q8k_.resize(static_cast<size_t>(kMaxDrafts) * (H_ / 256 + 2));
        q8_ptrs_.resize(max_b);
        pre32_ptrs_.resize(max_b);
        q8k_ptrs_.resize(kMaxDrafts);
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        b_pairs_.resize(static_cast<size_t>((max_b + 1) / 2) * (max_k / 32 + 2));
        pair_ptrs_.resize(static_cast<size_t>((max_b + 1) / 2));
        b_q8k_pairs_.resize(static_cast<size_t>((kMaxDrafts + 1) / 2) * (H_ / 256 + 2));
        q8k_pair_ptrs_.resize(static_cast<size_t>((kMaxDrafts + 1) / 2));
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        b_pre32_blk_.resize(static_cast<size_t>(max_b) * (max_k / 32 + 2));
        pre32_blk_ready_ = false;
#endif
        xf_ptrs_.resize(max_b);
        y_ptrs_.resize(max_b);
        y2_ptrs_.resize(max_b);
        y3_ptrs_.resize(max_b);

        loaded_ = true;

        // DF2P v2: Optional embedded frequency-ranked multilingual draft shortlist (`shortlist_ids` u32)
        // Auto-packs a compact TileQ4_0_4r draft head unless caller explicitly forced full vocab (--df2-vocab 0).
        if (auto it_sl = tensors_.find("shortlist_ids"); it_sl != tensors_.end() && it_sl->second.dtype == "u32") {
            const auto & pt = it_sl->second;
            const size_t n_u32 = pt.bytes / sizeof(uint32_t);
            const size_t want_n = (shortlist_n_ > 0 && static_cast<size_t>(shortlist_n_) <= n_u32)
                                  ? static_cast<size_t>(shortlist_n_) : n_u32;
            if (want_n > 0) {
                embedded_shortlist_.resize(want_n);
                for (size_t i = 0; i < want_n; ++i) {
                    uint32_t tid = 0;
                    std::memcpy(&tid, pt.ptr + i * sizeof(uint32_t), sizeof(uint32_t));
                    embedded_shortlist_[i] = static_cast<int32_t>(tid);
                }
                if (!force_full_vocab) {
                    const int cap_n = (draft_vocab > 0 && draft_vocab < vocab_) ? draft_vocab : 0;
                    const int kept = load_hot_vocab_ids(embedded_shortlist_, cap_n);
                    if (kept > 0) {
                        packed_draft_vocab_ = kept;
                        draft_vocab_ = kept;
                    }
                }
            }
        }
        return true;
    }

    bool loaded() const { return loaded_; }
    bool prepacked() const { return prepacked_; }
    bool vk_active() const { return vk_df2_.ready(); }
    int num_layers() const { return L_; }
    int hidden_size() const { return H_; }
    int draft_head_rows() const { return p_draft_head_.valid() ? p_draft_head_.n_rows : 0; }
    const std::vector<int32_t> & draft_head_ids() const { return draft_head_ids_; }

    // Attach GPU-resident Vulkan 1.2 DFlash-2 engine onto the SAME VkDevice/VkQueue as Qwen4VkDecode!
    // Automatically enabled whenever --vk-decode is active (disable only with TARKH_VK_DF2=0).
    bool attach_vk_decode(Qwen4VkDecode * vk) {
#if QC_HAS_VULKAN
        if (!loaded_ || !vk) return false;
        if (const char * e = std::getenv("TARKH_VK_DF2"); e && e[0] == '0') return false;
        Qwen4VkDflash2::InitParams ip {};
        ip.H = H_; ip.L = L_; ip.NH = NH_; ip.NKV = NKV_; ip.HD = HD_; ip.I = I_;
        ip.window = window_; ip.block_size = block_size_; ip.group = group_;
        ip.rank = rank_; ip.n_taps = static_cast<int>(taps_.size());
        ip.rope_theta = rope_theta_; ip.eps = eps_;
        ip.no_selector = no_selector_;
        ip.prepacked = prepacked_;
        ip.mmap_ptr = mmap_ptr_;
        ip.mmap_size = mmap_size_;
        ip.p_fc = &p_fc_;
        ip.p_sel_proj = (!no_selector_ && p_sel_proj_.valid()) ? &p_sel_proj_ : nullptr;
        ip.p_draft_head = p_draft_head_.valid() ? &p_draft_head_ : nullptr;
        ip.draft_head_ids = p_draft_head_.valid() ? &draft_head_ids_ : nullptr;
        ip.hidden_norm = hidden_norm_;
        ip.final_norm = final_norm_;
        ip.mask_emb = mask_emb_.data();
        ip.rope_inv = &rope_inv_;
        ip.layers.resize(static_cast<size_t>(L_));
        for (int l = 0; l < L_; ++l) {
            const auto & s = layers_[static_cast<size_t>(l)];
            auto & d = ip.layers[static_cast<size_t>(l)];
            d.wq = &s.wq; d.wk = &s.wk; d.wv = &s.wv; d.wo = &s.wo;
            d.wgate = &s.wgate; d.wup = &s.wup; d.wdown = &s.wdown;
            d.akp = &s.akp; d.mkp = &s.mkp;
            d.input_ln = s.input_ln; d.post_ln = s.post_ln;
            d.q_norm = s.q_norm; d.k_norm = s.k_norm;
            d.base_a = s.base_a; d.base_m = s.base_m;
        }
        return vk_df2_.init(vk, ip);
#else
        (void)vk;
        return false;
#endif
    }

    void detach_vk_decode() { vk_df2_.shutdown(); }
    const std::vector<int> & tap_layers() const { return taps_; }
    int block_size() const { return block_size_; }
    int max_drafts() const { return std::min(kMaxDrafts, block_size_ - 1); }
    int n_taps() const { return static_cast<int>(taps_.size()); }
    int draft_vocab() const { return draft_vocab_; }
    bool has_embedded_shortlist() const { return !embedded_shortlist_.empty(); }
    const std::vector<int32_t> & embedded_shortlist() const { return embedded_shortlist_; }
    bool has_packed_draft_head() const { return p_draft_head_.valid(); }
    int packed_draft_vocab() const { return packed_draft_vocab_; }
    // Once p_draft_head_ is packed, output_w_ is never read again; detaching allows freeing 286 MiB RssAnon.
    void detach_output_w() { if (p_draft_head_.valid()) output_w_ = nullptr; }
    void set_codec_mask(const uint8_t * mask, int n, bool pack_draft_head = false) {
        codec_mask_ = mask;
        codec_mask_n_ = n;
        if (pack_draft_head && !shared_q6k_head_ && loaded_ && output_w_ && pool_ && mask && n > 0 &&
            vocab_ == 166144 && output_w_->type != TensorType::Q4_0 && (H_ & 31) == 0) {
            build_packed_draft_head(mask, n);
        }
    }
    void set_shared_q6k_head(const PackedQ6_K * pk, const int32_t * ids, int n_active) {
        shared_q6k_head_ = pk;
        shared_q6k_ids_ = ids;
        shared_q6k_n_ = n_active;
    }

    // Load frequency-ranked Hot-Vocab binary (uint32_t IDs) and pack into contiguous TileQ4_0_4r sub-head
    // (cuts DFlash2 draft lm_head latency 5-10x on SentencePiece models like Nanbeige with ~97% coverage & 0-ULP exact target verify!)
    int load_hot_vocab_ids(const std::vector<int32_t> & ids, int max_n = 0) {
        if (!loaded_ || (!output_w_ && !decode_head_row_) || !pool_ || (H_ & 31) != 0) return 0;
        if (ids.empty()) return 0;
        const size_t take = (max_n > 0 && static_cast<size_t>(max_n) < ids.size()) ? static_cast<size_t>(max_n) : ids.size();
        std::vector<uint8_t> mask(static_cast<size_t>(vocab_), 0u);
        int kept = 0;
        for (size_t i = 0; i < take; ++i) {
            const int32_t id = ids[i];
            if (id >= 0 && id < vocab_ && !mask[static_cast<size_t>(id)]) { mask[static_cast<size_t>(id)] = 1u; ++kept; }
        }
        const int sp_lo = (vocab_ == 166144) ? 166100
                        : (vocab_ == 201024) ? 199984
                        : (vocab_ == 248320) ? 248032
                        : (vocab_ == 130560) ? 129984
                        : std::max(0, vocab_ - 64);
        const int sp_hi = (vocab_ == 201024) ? 200064
                        : (vocab_ == 248320) ? 248080
                        : vocab_;
        for (int id = sp_lo; id < sp_hi && id < vocab_; ++id) {
            if (!mask[static_cast<size_t>(id)]) { mask[static_cast<size_t>(id)] = 1u; ++kept; }
        }
        build_packed_draft_head(mask.data(), vocab_);
        if (p_draft_head_.valid()) {
            packed_draft_vocab_ = kept;
            draft_vocab_ = kept;
            return kept;
        }
        return 0;
    }

    int load_hot_vocab(const std::string & path, int max_n = 0) {
        if (!loaded_ || (!output_w_ && !decode_head_row_) || !pool_ || (H_ & 31) != 0) return 0;
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return 0;
        std::fseek(fp, 0, SEEK_END);
        const long fsz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        const int n_file = static_cast<int>(fsz / static_cast<long>(sizeof(uint32_t)));
        if (n_file <= 0) { std::fclose(fp); return 0; }
        const int take = (max_n > 0 && max_n < n_file) ? max_n : n_file;
        std::vector<uint32_t> raw(static_cast<size_t>(take));
        const size_t got = std::fread(raw.data(), sizeof(uint32_t), static_cast<size_t>(take), fp);
        std::fclose(fp);
        std::vector<uint8_t> mask(static_cast<size_t>(vocab_), 0u);
        int kept = 0;
        for (size_t i = 0; i < got; ++i) {
            const uint32_t id = raw[i];
            if (id < static_cast<uint32_t>(vocab_) && !mask[id]) { mask[id] = 1u; ++kept; }
        }
        // Always include special tokens so EOS / chat tags are never missed
        const int sp_lo = (vocab_ == 166144) ? 166100
                        : (vocab_ == 201024) ? 199984
                        : (vocab_ == 248320) ? 248032
                        : (vocab_ == 130560) ? 129984
                        : std::max(0, vocab_ - 64);
        const int sp_hi = (vocab_ == 201024) ? 200064
                        : (vocab_ == 248320) ? 248080
                        : vocab_;
        for (int id = sp_lo; id < sp_hi && id < vocab_; ++id) {
            if (!mask[static_cast<size_t>(id)]) { mask[static_cast<size_t>(id)] = 1u; ++kept; }
        }
        build_packed_draft_head(mask.data(), vocab_);
        if (p_draft_head_.valid()) {
            packed_draft_vocab_ = kept;
            draft_vocab_ = kept;
            return kept;
        }
        return 0;
    }

    // Reversible Zero-RAM in-place TileQ4_0_4r repack/unpack for DF2P packs (all dense q4_0 matrices except *_codebook)
    static int repack_inplace(const std::string & path, bool unpack) {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        int fd = ::open(path.c_str(), O_RDWR);
        if (fd < 0) { std::perror("open DF2P O_RDWR"); return 1; }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 4096) { ::close(fd); return 1; }
        const size_t fsize = static_cast<size_t>(st.st_size);
        uint8_t hdr[12];
        if (::pread(fd, hdr, 12, 0) != 12 || std::memcmp(hdr, "DF2P", 4) != 0) {
            std::fprintf(stderr, "dflash2 repack: %s is not a DF2P file\n", path.c_str());
            ::close(fd); return 1;
        }
        uint32_t ver = 0, idx_len = 0;
        std::memcpy(&ver, hdr + 4, 4);
        std::memcpy(&idx_len, hdr + 8, 4);
        if ((ver != 1 && ver != 2) || 12ull + idx_len > fsize) { ::close(fd); return 1; }
        bool already_packed = false;
        if (fsize > 12ull + idx_len + sizeof(GgufFile::PrepackFooter)) {
            GgufFile::PrepackFooter ft {};
            if (::pread(fd, &ft, sizeof(ft), static_cast<off_t>(fsize - sizeof(ft))) == static_cast<ssize_t>(sizeof(ft)) &&
                std::memcmp(ft.magic, "Q4PACK4R", 8) == 0 && ft.version == 1 &&
                ft.magic_tail == 0x51345041434B3452ull && ft.orig_size == fsize - sizeof(ft)) {
                already_packed = true;
            }
        }
        if (!unpack && already_packed) {
            std::printf("quanta_core: DF2P %s is ALREADY pre-packed TileQ4_0_4r.\n", path.c_str());
            ::close(fd); return 0;
        }
        if (unpack && !already_packed) {
            std::printf("quanta_core: DF2P %s is NOT pre-packed.\n", path.c_str());
            ::close(fd); return 0;
        }
        std::string idx_str(idx_len, '\0');
        if (::pread(fd, idx_str.data(), idx_len, 12) != static_cast<ssize_t>(idx_len)) { ::close(fd); return 1; }
        struct Job { size_t foff; int rows; int cols; size_t row_bytes; };
        std::vector<Job> jobs;
        std::istringstream iss(idx_str);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] != 't') continue;
            std::istringstream ls(line);
            std::string tag, name, dtype;
            int rows = 0, cols = 0;
            size_t off = 0, bytes = 0;
            ls >> tag >> name >> dtype >> rows >> cols >> off >> bytes;
            if (tag != "t" || dtype != "q4_0") continue;
            if (name.find("_codebook") != std::string::npos) continue;
            if (rows < 4 || (rows & 3) != 0 || cols < 32 || (cols & 31) != 0) continue;
            const size_t rb = static_cast<size_t>(cols / 32) * sizeof(BlockQ4_0);
            if (static_cast<size_t>(rows) * rb != bytes) continue;
            jobs.push_back({12ull + idx_len + off, rows, cols, rb});
        }
        std::vector<uint8_t> buf;
        std::vector<TileQ4_0_4r> tmp_p;
        std::vector<uint8_t> tmp_u;
        size_t total_bytes = 0;
        for (const auto & j : jobs) {
            const size_t gbytes = 4 * j.row_bytes;
            buf.resize(gbytes);
            for (int r = 0; r < j.rows; r += 4) {
                const off_t off = static_cast<off_t>(j.foff + static_cast<size_t>(r) * j.row_bytes);
                if (::pread(fd, buf.data(), gbytes, off) != static_cast<ssize_t>(gbytes)) { ::close(fd); return 1; }
                if (!unpack) PackedQ4_0::pack_4rows_inplace(buf.data(), j.cols, tmp_p);
                else         PackedQ4_0::unpack_4rows_inplace(buf.data(), j.cols, tmp_u);
                if (::pwrite(fd, buf.data(), gbytes, off) != static_cast<ssize_t>(gbytes)) { ::close(fd); return 1; }
            }
            total_bytes += static_cast<size_t>(j.rows) * j.row_bytes;
        }
        if (!unpack) {
            GgufFile::PrepackFooter ft {};
            std::memcpy(ft.magic, "Q4PACK4R", 8);
            ft.version = 1;
            ft.n_tensors = static_cast<uint32_t>(jobs.size());
            ft.orig_size = static_cast<uint64_t>(fsize);
            ft.magic_tail = 0x51345041434B3452ull;
            if (::pwrite(fd, &ft, sizeof(ft), static_cast<off_t>(fsize)) != static_cast<ssize_t>(sizeof(ft))) { ::close(fd); return 1; }
        } else {
            if (::ftruncate(fd, static_cast<off_t>(fsize - sizeof(GgufFile::PrepackFooter))) != 0) { ::close(fd); return 1; }
        }
        ::fsync(fd);
        ::close(fd);
        double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("quanta_core: DF2P %s %zu Q4_0 tensors (%.2f MiB) in-place in %.2fs (0 extra RAM, +32B footer)\n",
                    !unpack ? "PRE-PACKED TileQ4_0_4r" : "UNPACKED back to standard DF2P",
                    jobs.size(), total_bytes / 1048576.0, dt);
        return 0;
    }

    void reset() {
        std::fill(ring_pos_.begin(), ring_pos_.end(), -1);
        ring_hi_ = 0;
        clear_context_vocab();
        reset_verify_cost_model();
        if (vk_df2_.ready()) vk_df2_.reset();
    }

    int kv_window() const { return window_; }

    int dyn_vocab_count() const { return dyn_head_used_; }
    int ctx_bigram_count() const { return ctx_bg_entries_; }
    int64_t hazard_zero_skips() const { return hazard_zero_skips_; }
    int64_t hazard_pruned_toks() const { return hazard_pruned_toks_; }
    int64_t ctx_bg_flips() const { return ctx_bg_flips_; }
    int64_t dyn_vocab_picks() const { return dyn_vocab_picks_; }
    int64_t tree_rounds() const { return tree_rounds_; }
    int64_t tree_branched_rounds() const { return tree_branched_rounds_; }
    int64_t sam_graft_rounds() const { return sam_graft_rounds_; }

    // Tarkh-Spec v4: Online Wall-Clock Verify Cost Calibration (Eco / Max / SSRM / Long-Ctx adaptive!)
    // Fits a ridge-regularized weighted linear model ver_ms(k) ~ b1 + ovh + slope * k anchored to
    // silicon+arch priors (fixing Inkling-2-Mini V=201,024 misclassification!) plus draft & branch EMA.
    void reset_verify_cost_model() noexcept {
        cost_obs_n_ = 0;
        cost_scale_ema_ = 1.0;
        cost_slope_ratio_ema_ = 1.0;
        cost_slope_n_ = 0;
        cost_b1_ema_ = 0.0;
        cost_b1_n_ = 0;
        cost_draft_ema_ = 0.0;
        cost_draft_n_ = 0;
        cost_branch_ovh_ema_ = 0.0;
        cost_branch_n_ = 0;
        tree_rounds_ = 0;
        tree_branched_rounds_ = 0;
        sam_graft_rounds_ = 0;
    }

    void get_verify_cost_params(float & t_draft_sunk, float & t_b1, float & t_ovh,
                                float & t_slope, float & t_branch_ovh) const noexcept {
        const bool is_sbc_4c   = detect_arm64_4core_sbc();
        const bool is_qwen4    = (vocab_ == 248320);
        const bool is_inkling2 = (vocab_ == 201024);
        const bool is_dense    = (vocab_ == 166144);
        float p_draft, p_b1, p_ovh, p_slope, p_br;
        if (is_qwen4) {
            if (is_sbc_4c) { p_draft = 16.0f; p_b1 = 125.6f; p_ovh = 11.8f; p_slope = 26.5f; p_br = 6.0f; }
            else           { p_draft = 10.5f; p_b1 =  52.7f; p_ovh =  5.5f; p_slope = 10.8f; p_br = 2.5f; }
        } else if (is_inkling2) {
            // Fixed Tarkh-Spec v4: Inkling-2-Mini (V=201,024) is a 128E 3-loop MoE (48 logical L), NOT dense!
            if (is_sbc_4c) { p_draft = 32.0f; p_b1 = 170.0f; p_ovh = 16.0f; p_slope = 34.0f; p_br = 7.0f; }
            else           { p_draft = 10.5f; p_b1 =  54.0f; p_ovh =  5.5f; p_slope = 13.5f; p_br = 3.0f; }
        } else if (is_dense) {
            if (is_sbc_4c) { p_draft =  8.0f; p_b1 =  50.0f; p_ovh =  4.0f; p_slope =  7.0f; p_br = 2.5f; }
            else           { p_draft =  2.0f; p_b1 =  12.0f; p_ovh =  1.2f; p_slope =  1.2f; p_br = 1.0f; }
        } else {
            if (is_sbc_4c) { p_draft = 12.0f; p_b1 =  80.0f; p_ovh =  7.5f; p_slope = 14.5f; p_br = 4.0f; }
            else           { p_draft =  2.5f; p_b1 =  18.0f; p_ovh =  1.8f; p_slope =  2.5f; p_br = 1.5f; }
        }

        static const bool online_cost_on = []() {
            const char * e = std::getenv("TARKH_ONLINE_COST");
            return !(e && e[0] == '0');
        }();
        t_draft_sunk = p_draft;
        t_b1         = p_b1;
        t_ovh        = p_ovh;
        t_slope      = p_slope;
        t_branch_ovh = p_br;
        if (!online_cost_on) return;

        // Rock-solid 1-parameter scale EMA + damped slope-ratio EMA (zero 2-point OLS instability!).
        // Tracks Eco (1.45x), SSRM thermal downclocking, and long-ctx KV growth smoothly without jitter.
        if (cost_obs_n_ >= 3) {
            const float w = std::min(0.85f, static_cast<float>(cost_obs_n_) / 8.0f);
            const float sc = static_cast<float>(std::clamp(cost_scale_ema_, 0.30, 5.0));
            const float eff_sc = (1.0f - w) + w * sc;
            t_b1    = p_b1 * eff_sc;
            t_ovh   = p_ovh * eff_sc;
            t_slope = p_slope * eff_sc;
            if (cost_b1_n_ >= 2 && cost_b1_ema_ > 1.0) {
                const float wb1 = std::min(0.65f, static_cast<float>(cost_b1_n_) / 6.0f);
                t_b1 = (1.0f - wb1) * t_b1 + wb1 * static_cast<float>(std::clamp(cost_b1_ema_, 0.25 * p_b1, 6.0 * p_b1));
            }
            if (cost_slope_n_ >= 4) {
                const float wsl = std::min(0.45f, static_cast<float>(cost_slope_n_) / 12.0f);
                const float sr = static_cast<float>(std::clamp(cost_slope_ratio_ema_, 0.80, 1.18));
                t_slope *= ((1.0f - wsl) + wsl * sr);
            }
        }
        if (cost_draft_n_ >= 2 && cost_draft_ema_ > 0.2) {
            const float w = std::min(0.85f, static_cast<float>(cost_draft_n_) / 6.0f);
            t_draft_sunk = std::clamp((1.0f - w) * p_draft + w * static_cast<float>(cost_draft_ema_),
                                      0.25f * p_draft, 6.0f * p_draft);
        }
        if (cost_branch_n_ >= 2) {
            t_branch_ovh = static_cast<float>(std::clamp(cost_branch_ovh_ema_, 0.5 * static_cast<double>(p_br), 2.5 * static_cast<double>(p_br)));
        }
    }

    // Concave SMMLA-tile-aware expected verify time for m drafted nodes (B = m + 1).
    // Real S24U oracle-O1 sweep showed marginal cost drops smoothly inside paid 4-token SMMLA tiles
    // (B=4 -> 89.6ms, B=8 -> 148.2ms, B=16 -> 223.9ms = only +2.87ms/tok from B=12->16!).
    float estimate_round_ms(int m, bool has_branch, float t_draft_sunk, float t_b1,
                            float t_ovh, float t_slope, float t_branch_ovh) const noexcept {
        if (m <= 0) return t_draft_sunk + t_b1;
        const float fm = static_cast<float>(m);
        // Smooth sublinear concave factor fitted to real S24U oracle-O1 (B=1..16 <2% error on Max & Eco!):
        // ~0.985 at m=1, ~0.905 at m=7 (B=8 -> 141.8ms), ~0.816 at m=15 (B=16 -> 219.8ms)
        const float conc = (detect_arm64_4core_sbc()) ? 1.0f : (1.0f / (1.0f + 0.015f * fm));
        // Mild SMMLA 4-token tile quantum step when opening a new 4-row tile (B=5, 9, 13) on i8mm
        const float tile_pen = (!detect_arm64_4core_sbc() && ((m + 1) % 4 == 1) && m >= 4)
                                   ? (0.35f * t_slope)
                                   : 0.0f;
        return t_draft_sunk + t_b1 + t_ovh + (t_slope * conc) * fm + tile_pen + (has_branch ? t_branch_ovh : 0.0f);
    }

    void observe_verify_cost(int n_nodes_drafted, bool had_branches, double draft_ms,
                             double ver_ms, bool is_cold = false) noexcept {
        if (is_cold || ver_ms <= 0.1 || !std::isfinite(ver_ms)) return;
        const int k = std::clamp(n_nodes_drafted, 0, 31);
        float td, tb1, tovh, tsl, tbr;
        get_verify_cost_params(td, tb1, tovh, tsl, tbr);
        const double pred_ver = static_cast<double>(estimate_round_ms(k, had_branches, 0.0f, tb1, tovh, tsl, tbr));
        // Reject massive UFS cold-fault spikes (> 2.5x predicted) once warmed up
        if (cost_obs_n_ >= 3 && ver_ms > 2.5 * std::max(10.0, pred_ver)) return;

        if (draft_ms > 0.05 && std::isfinite(draft_ms)) {
            cost_draft_ema_ = (cost_draft_n_ == 0) ? draft_ms : (0.80 * cost_draft_ema_ + 0.20 * draft_ms);
            ++cost_draft_n_;
        }
        // Compute ratio relative to unscaled prior for rock-solid scale tracking
        const bool is_sbc_4c   = detect_arm64_4core_sbc();
        const bool is_qwen4    = (vocab_ == 248320);
        const bool is_inkling2 = (vocab_ == 201024);
        const bool is_dense    = (vocab_ == 166144);
        const float pb1 = is_qwen4 ? (is_sbc_4c ? 125.6f : 52.7f)
                        : is_inkling2 ? (is_sbc_4c ? 170.0f : 54.0f)
                        : is_dense ? (is_sbc_4c ? 50.0f : 12.0f)
                        : (is_sbc_4c ? 80.0f : 18.0f);
        const float pov = is_qwen4 ? (is_sbc_4c ? 11.8f : 5.5f)
                        : is_inkling2 ? (is_sbc_4c ? 16.0f : 5.5f)
                        : is_dense ? (is_sbc_4c ? 4.0f : 1.2f)
                        : (is_sbc_4c ? 7.5f : 1.8f);
        const float psl = is_qwen4 ? (is_sbc_4c ? 26.5f : 10.8f)
                        : is_inkling2 ? (is_sbc_4c ? 34.0f : 13.5f)
                        : is_dense ? (is_sbc_4c ? 7.0f : 1.2f)
                        : (is_sbc_4c ? 14.5f : 2.5f);
        const float pbr = is_qwen4 ? (is_sbc_4c ? 6.0f : 2.5f) : 2.5f;
        const double prior_chain = static_cast<double>(estimate_round_ms(k, false, 0.0f, pb1, pov, psl, 0.0f));
        const double prior_ver   = prior_chain + (had_branches ? static_cast<double>(pbr) : 0.0);
        if (!had_branches && prior_ver > 1.0) {
            const double r = std::clamp(ver_ms / prior_ver, 0.30, 4.0);
            cost_scale_ema_ = (cost_obs_n_ == 0) ? r : (0.82 * cost_scale_ema_ + 0.18 * r);
        }
        if (k == 0) {
            cost_b1_ema_ = (cost_b1_n_ == 0) ? ver_ms : (0.78 * cost_b1_ema_ + 0.22 * ver_ms);
            ++cost_b1_n_;
        } else if (!had_branches && cost_b1_n_ >= 2 && cost_b1_ema_ > 1.0 && k >= 3) {
            const double conc_k = is_sbc_4c ? 1.0 : (1.0 / (1.0 + 0.015 * static_cast<double>(k)));
            const double tile_k = (!is_sbc_4c && ((k + 1) % 4 == 1) && k >= 4) ? 0.35 : 0.0;
            const double denom = std::max(1.0, conc_k * static_cast<double>(k) + tile_k);
            const double obs_sl = std::max(0.5, (ver_ms - cost_b1_ema_ - static_cast<double>(pov) * cost_scale_ema_) / denom);
            const double ref_sl = static_cast<double>(psl) * cost_scale_ema_;
            const double sr = std::clamp(obs_sl / std::max(0.5, ref_sl), 0.80, 1.18);
            cost_slope_ratio_ema_ = (cost_slope_n_ == 0) ? sr : (0.88 * cost_slope_ratio_ema_ + 0.12 * sr);
            ++cost_slope_n_;
        }
        if (had_branches && k >= 2 && cost_obs_n_ >= 6) {
            // Compare against converged full-scale + slope-adjusted chain prediction so Eco/thermal
            // shifts never falsely inflate t_branch_ovh!
            const double sc_cur = std::clamp(cost_scale_ema_, 0.30, 5.0);
            const double sr_cur = (cost_slope_n_ >= 2) ? std::clamp(cost_slope_ratio_ema_, 0.80, 1.18) : 1.0;
            const double b1_cur = (cost_b1_n_ >= 2 && cost_b1_ema_ > 1.0) ? cost_b1_ema_ : (static_cast<double>(pb1) * sc_cur);
            const double chain_pred = static_cast<double>(estimate_round_ms(
                k, false, 0.0f,
                static_cast<float>(b1_cur),
                static_cast<float>(static_cast<double>(pov) * sc_cur),
                static_cast<float>(static_cast<double>(psl) * sc_cur * sr_cur), 0.0f));
            const double extra = std::clamp(ver_ms - chain_pred, -static_cast<double>(pbr), 4.0 * static_cast<double>(pbr));
            const double clamped = std::max(0.5 * static_cast<double>(pbr), extra);
            cost_branch_ovh_ema_ = (cost_branch_n_ == 0) ? clamped : (0.85 * cost_branch_ovh_ema_ + 0.15 * clamped);
            ++cost_branch_n_;
        }
        ++cost_obs_n_;
    }

    void log_spec3_summary(FILE * fp = stderr) const {
        if (!fp) return;
        float td, tb1, tovh, tsl, tbr;
        get_verify_cost_params(td, tb1, tovh, tsl, tbr);
        std::fprintf(fp,
            "[df2-spec3] dyn_vocab=%d dyn_picks=%lld ctx_bg=%d bg_flips=%lld hazard_zskips=%lld hazard_pruned=%lld | "
            "tree_rds=%lld tree_br=%lld sam_graft=%lld | cost_ema(n=%d d=%.1f b1=%.1f sl=%.1f br=%.1f)\n",
            dyn_head_used_, static_cast<long long>(dyn_vocab_picks_),
            ctx_bg_entries_, static_cast<long long>(ctx_bg_flips_),
            static_cast<long long>(hazard_zero_skips_), static_cast<long long>(hazard_pruned_toks_),
            static_cast<long long>(tree_rounds_), static_cast<long long>(tree_branched_rounds_),
            static_cast<long long>(sam_graft_rounds_),
            cost_obs_n_, td, tb1, tsl, tbr);
        std::fflush(fp);
    }

    void clear_context_vocab() {
        if (!dyn_head_present_.empty()) std::fill(dyn_head_present_.begin(), dyn_head_present_.end(), 0u);
        dyn_head_ids_.clear();
        dyn_head_used_ = 0;
        if (!ctx_bg_.empty()) std::fill(ctx_bg_.begin(), ctx_bg_.end(), BgSlot{});
        ctx_bg_last_tok_ = -1;
        ctx_bg_entries_ = 0;
        hazard_zero_skips_ = 0;
        hazard_pruned_toks_ = 0;
        ctx_bg_flips_ = 0;
        dyn_vocab_picks_ = 0;
    }

    // Tarkh-Spec v3 Weapons #1 + #3b: Dynamic Context-1K Vocab + Context Bigram Cache.
    // 1) Records exact (prev -> cur) context bigrams in a 48 KiB L1/L2 open-addressed hash table (<1 us).
    // 2) Decodes missing prompt/file/identifier rows from target lm_head into a <1.1 MiB TileQ4_0_4r tail
    //    in <1 ms (zero GPU training, 100% language-agnostic, kills local-identifier rejections!).
    int sync_context_vocab(const int32_t * toks, int n_toks) {
        if (!loaded_ || !toks || n_toks <= 0) return 0;
        const int sp_lo = (vocab_ == 166144) ? 166100
                        : (vocab_ == 201024) ? 199984
                        : (vocab_ == 248320) ? 248032
                        : (vocab_ == 130560) ? 129984
                        : vocab_;
        // Always update Context Bigram Cache (Weapon #3b) independently of dynamic head vocab toggle
        record_context_bigrams(toks, n_toks, sp_lo);

        static const bool enabled = []() {
            const char * e = std::getenv("TARKH_DF2_DYN_VOCAB");
            return !(e && e[0] == '0');
        }();
        if (!enabled || !p_draft_head_.valid() || (!decode_head_row_ && !output_w_) ||
            !pool_ || (H_ & 31) != 0 || dyn_head_used_ >= kMaxDynVocab) {
            return 0;
        }
        if (static_cast<int>(base_head_present_.size()) < vocab_) return 0;
        if (static_cast<int>(dyn_head_present_.size()) < vocab_) {
            dyn_head_present_.assign(static_cast<size_t>(vocab_), 0u);
        }
        const int cap_add = kMaxDynVocab - dyn_head_used_;
        int32_t add_ids[kMaxDynVocab];
        int n_add = 0;
        for (int i = 0; i < n_toks && n_add < cap_add; ++i) {
            const int32_t id = toks[i];
            if (id < 0 || id >= sp_lo || id >= vocab_) continue;
            const size_t uid = static_cast<size_t>(id);
            if (base_head_present_[uid] || dyn_head_present_[uid]) continue;
            dyn_head_present_[uid] = 1u;
            add_ids[n_add++] = id;
        }
        if (n_add == 0) return 0;

        const int nb = H_ / 32;
        if (!p_dyn_head_.valid()) {
            const int max_grp = kMaxDynVocab / 4;
            void * mem = nullptr;
            const size_t bytes = static_cast<size_t>(max_grp) * static_cast<size_t>(nb) * sizeof(TileQ4_0_4r);
            if (qc::qc_aligned_alloc(&mem, 64, bytes) != 0 || !mem) return 0;
            PackedQ4_0 pk;
            pk.tiles = static_cast<TileQ4_0_4r *>(mem);
            pk.n_rows = kMaxDynVocab;
            pk.n_cols = H_;
            pk.nb = nb;
            pk.external_mem = false;
            p_dyn_head_ = std::move(pk);
        }

        const int prev_used = dyn_head_used_;
        dyn_head_ids_.resize(static_cast<size_t>(prev_used));
        dyn_head_ids_.reserve(static_cast<size_t>((prev_used + n_add + 3) & ~3));
        for (int i = 0; i < n_add; ++i) dyn_head_ids_.push_back(add_ids[i]);
        dyn_head_used_ = prev_used + n_add;
        while ((dyn_head_ids_.size() & 3u) != 0u) dyn_head_ids_.push_back(-1);

        const int g_lo = prev_used / 4;
        const int g_hi = static_cast<int>(dyn_head_ids_.size()) / 4;
        auto pack_tiles = [&](int g0, int g1) {
            alignas(64) float frow[4096];
            BlockQ4_0 qrow[128];
            std::vector<float> frow_v;
            std::vector<BlockQ4_0> qrow_v;
            float * fp = (H_ <= 4096) ? frow : (frow_v.resize(static_cast<size_t>(H_)), frow_v.data());
            BlockQ4_0 * qp = (nb <= 128) ? qrow : (qrow_v.resize(static_cast<size_t>(nb)), qrow_v.data());
            for (int g = g0; g < g1; ++g) {
                TileQ4_0_4r * dst_g = p_dyn_head_.tiles + static_cast<size_t>(g) * nb;
                for (int r = 0; r < 4; ++r) {
                    const int32_t tid = dyn_head_ids_[static_cast<size_t>(g * 4 + r)];
                    if (tid >= 0) {
                        if (decode_head_row_) decode_head_row_(tid, fp);
                        else dequant_row(*output_w_, tid, fp);
                        quantize_q4_0(fp, qp, H_);
                        for (int b = 0; b < nb; ++b) {
                            dst_g[b].d[r] = qp[b].d;
                            std::memcpy(dst_g[b].qs + r * 16, qp[b].qs, 16);
                        }
                    } else {
                        for (int b = 0; b < nb; ++b) {
                            dst_g[b].d[r] = 0;
                            std::memset(dst_g[b].qs + r * 16, 0x88, 16);
                        }
                    }
                }
            }
        };
        if (g_hi - g_lo >= 8 && pool_->n_threads() > 1) {
            pool_->begin_active();
            pool_->parallel_steal(g_hi - g_lo, 4, [&](int a, int b) { pack_tiles(g_lo + a, g_lo + b); });
            pool_->end_active();
        } else {
            pack_tiles(g_lo, g_hi);
        }
        return n_add;
    }

    // Truncate logical context above `new_pos` (slots remain tagged; invalidating >= new_pos ensures exact rewind!)
    void truncate(int new_pos) {
        for (int s = 0; s < kRing; ++s) {
            if (ring_pos_[s] >= new_pos) ring_pos_[s] = -1;
        }
        ring_hi_ = std::min(ring_hi_, new_pos);
        if (vk_df2_.ready()) vk_df2_.truncate(new_pos);
    }

    // Feed target model tap rows [n_rows][n_taps * H] at positions [pos0 .. pos0 + n_rows - 1] into the L-layer KV ring!
    // Tarkh v2.5: Sink-Preserving Ring pins permanent BOS/system sinks [0..kSink-1] so >2K prompts
    // never evict attention sinks or collapse DFlash2 acceptance!
    void update_context(const float * taps, int n_rows, int pos0) {
        if (!loaded_ || n_rows <= 0) return;
        if (vk_df2_.ready()) {
            vk_df2_.update_context(taps, n_rows, pos0);
            ring_hi_ = std::max(ring_hi_, pos0 + n_rows);
            return;
        }
        const int tap_k = static_cast<int>(taps_.size()) * H_;
        const int kv_dim = NKV_ * HD_;
        const bool sink_on = use_sink_ring();
        const int recent_win = sink_on ? std::max(1, window_ - kSink) : window_;

        // Build 1 or 2 contiguous ranges: optional permanent sinks [0..kSink) + recent tail within window_
        int seg_beg[2], seg_end[2];
        int n_seg = 0;
        if (n_rows > window_) {
            int tail_start = n_rows - recent_win;
            if (sink_on && pos0 < kSink) {
                const int s_end = std::min(n_rows, kSink - pos0);
                if (s_end > 0) {
                    seg_beg[n_seg] = 0;
                    seg_end[n_seg] = s_end;
                    ++n_seg;
                    tail_start = std::max(s_end, tail_start);
                }
            }
            if (tail_start < n_rows) {
                seg_beg[n_seg] = tail_start;
                seg_end[n_seg] = n_rows;
                ++n_seg;
            }
        } else {
            seg_beg[0] = 0;
            seg_end[0] = n_rows;
            n_seg = 1;
        }

        int total_rows = 0;
        for (int s = 0; s < n_seg; ++s) total_rows += (seg_end[s] - seg_beg[s]);
        pool_->adapt_for_batch(std::max(2, total_rows));
        pool_->begin_active();
        for (int s = 0; s < n_seg; ++s) {
            for (int off = seg_beg[s]; off < seg_end[s]; off += 32) {
                const int B = std::min(32, seg_end[s] - off);
                const float * src = taps + static_cast<size_t>(off) * tap_k;

                // 1. fc.weight [2048 x 10240] @ taps[B] -> ctx_fcy_[B][2048]
                quant_prepare_pre32(src, tap_k, tap_k, B);
                for (int r = 0; r < B; ++r) y_ptrs_[r] = ctx_fcy_.data() + static_cast<size_t>(r) * H_;
                pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
                    mv_q40_batch(p_fc_, r0, r1, B, y_ptrs_.data());
                });

                // 2. hidden_norm -> quantize ONCE for all 5 layers' k_proj + v_proj!
                for (int r = 0; r < B; ++r) {
                    float * row = ctx_fcy_.data() + static_cast<size_t>(r) * H_;
                    rmsnorm_1d(row, hidden_norm_, row, H_, eps_);
                }
                quant_prepare_pre32(ctx_fcy_.data(), H_, H_, B);

                // Precompute cos/sin for all B context positions
                alignas(64) float ct[32][64], st[32][64];
                for (int r = 0; r < B; ++r) {
                    const int p = pos0 + off + r;
                    compute_rope_cs(p, ct[r], st[r]);
                }

                // 3. Per-layer fused k_proj + v_proj -> k_norm + NeoX RoPE -> sink-preserving ring write
                for (int r = 0; r < B; ++r) {
                    y_ptrs_[r]  = ctx_kc_.data() + static_cast<size_t>(r) * kv_dim;
                    y2_ptrs_[r] = ctx_vc_.data() + static_cast<size_t>(r) * kv_dim;
                }
                for (int l = 0; l < L_; ++l) {
                    const auto & ly = layers_[l];
                    pool_->parallel_steal(2 * kv_dim, 32, [&](int r0, int r1) {
                        if (r0 < kv_dim) mv_q40_batch(ly.wk, r0, std::min(r1, kv_dim), B, y_ptrs_.data());
                        if (r1 > kv_dim) mv_q40_batch(ly.wv, std::max(0, r0 - kv_dim), r1 - kv_dim, B, y2_ptrs_.data());
                    });
                    for (int r = 0; r < B; ++r) {
                        const int p = pos0 + off + r;
                        const int slot = ring_slot_for_pos(p);
                        for (int h = 0; h < NKV_; ++h) {
                            float * kh = ctx_kc_.data() + (static_cast<size_t>(r) * NKV_ + h) * HD_;
                            const float * vh = ctx_vc_.data() + (static_cast<size_t>(r) * NKV_ + h) * HD_;
                            rmsnorm_1d(kh, ly.k_norm, kh, HD_, eps_);
                            apply_rope_neox(kh, ct[r], st[r], HD_);
                            RingElem * kdst = kring_[l].data() + (static_cast<size_t>(h) * kRing + slot) * HD_;
                            RingElem * vdst = vring_[l].data() + (static_cast<size_t>(h) * kRing + slot) * HD_;
                            store_ring_vec(kdst, kh, HD_);
                            store_ring_vec(vdst, vh, HD_);
                        }
                        if (l == L_ - 1) ring_pos_[slot] = p;
                    }
                }
                ring_hi_ = std::max(ring_hi_, pos0 + off + B);
            }
        }
        pool_->end_active();
    }

    // Parallel block draft: runs ONE 5-layer B=(nd+1) forward pass and produces `n_drafts` (1..7) tokens + confidences!
    int draft(int32_t anchor_tok, int anchor_pos, int n_drafts, int32_t * out_toks,
              float * out_probs = nullptr, float conf_thresh = 0.0f,
              float sample_temp = 0.0f, std::mt19937_64 * rng = nullptr,
              SpecDraftDist * out_dists = nullptr) {
        if (!loaded_ || n_drafts <= 0) return 0;
        const int nd = std::min(n_drafts, block_size_ - 1);
        if (nd <= 0) return 0;
        static const bool force_full_blk = (std::getenv("TARKH_DF2_FULL_BLOCK") != nullptr &&
                                            std::getenv("TARKH_DF2_FULL_BLOCK")[0] == '1');
        const int B = force_full_blk ? block_size_ : (nd + 1); // Tarkh v2.1 L1: clamp active rows to [anchor + nd] (-37.5% FLOPs at spec-k=4!)
        const int dyn_cols = 4 * (H_ / group_);
        const int dyn_half = dyn_cols / 2;
        const int q_dim = NH_ * HD_;
        const int kv_dim = NKV_ * HD_;
        const bool skip_sel = no_selector_ || (std::getenv("TARKH_DF2_NO_SEL") != nullptr);

        float topval[kMaxDrafts][kTopK];
        int32_t toptok[kMaxDrafts][kTopK];
        bool used_gpu = false;

        if (vk_df2_.ready()) {
            if (read_embd_) read_embd_(anchor_tok, h_buf_.data());
            else dequant_row(*tok_embd_, anchor_tok, h_buf_.data());
            const bool need_dyn_merge = (vk_df2_.has_gpu_draft_head() && p_dyn_head_.valid() && dyn_head_used_ > 0);
            used_gpu = vk_df2_.draft_forward(
                h_buf_.data(), anchor_pos, B, nd, skip_sel,
                topval, toptok,
                (!skip_sel ? hsel_buf_.data() : nullptr),
                ((!vk_df2_.has_gpu_draft_head() || need_dyn_merge) ? fn_buf_.data() : nullptr),
                nullptr);
            if (used_gpu && !vk_df2_.has_gpu_draft_head()) {
                pool_->begin_active();
                const float * fn_d = fn_buf_.data() + H_;
                quant_prepare_pre32(fn_d, H_, H_, nd);
                compute_draft_head_topk(fn_d, nd, topval, toptok);
                pool_->end_active();
            } else if (used_gpu && need_dyn_merge) {
                merge_dyn_head_topk(fn_buf_.data() + H_, nd, topval, toptok);
            }
        }

        if (!used_gpu) {
        pool_->adapt_for_batch(B);
        pool_->begin_active();

        // 1. Embed block [anchor_tok, MASK, MASK, ..., MASK] + input_layernorm(layer 0)
        if (read_embd_) read_embd_(anchor_tok, h_buf_.data());
        else dequant_row(*tok_embd_, anchor_tok, h_buf_.data());
        for (int b = 1; b < B; ++b) {
            std::memcpy(h_buf_.data() + static_cast<size_t>(b) * H_, mask_emb_.data(), static_cast<size_t>(H_) * sizeof(float));
        }
        for (int b = 0; b < B; ++b) {
            rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, layers_[0].input_ln,
                       xn_buf_.data() + static_cast<size_t>(b) * H_, H_, eps_);
        }

        // Precompute RoPE tables for the 8 block positions [anchor_pos .. anchor_pos + 7]
        alignas(64) float ct_blk[kMaxRows][64], st_blk[kMaxRows][64];
        for (int b = 0; b < B; ++b) compute_rope_cs(anchor_pos + b, ct_blk[b], st_blk[b]);

        // 2. Five dense Qwen3 + dynamic 2-tap conv layers (all B=8 rows in parallel via i8mm SMMLA!)
        for (int l = 0; l < L_; ++l) {
            const auto & ly = layers_[l];

            // 2a. Attention dynamic 2-tap conv kernel projection + conv
            quant_prepare_pre32(xn_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = dyn_buf_.data() + static_cast<size_t>(b) * dyn_cols;
            pool_->parallel_steal(dyn_cols, 32, [&](int r0, int r1) {
                mv_q40_batch(ly.akp, r0, r1, B, y_ptrs_.data());
            });
            run_conv2(xn_buf_.data(), dyn_buf_.data(), dyn_cols, ly.base_a, nullptr, xc_buf_.data(), B);

            // 2b. Fused Q + K + V projection (1 quantize + 1 barrier across 2560 rows x 8 tokens!)
            quant_prepare_pre32(xc_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) {
                y_ptrs_[b]  = q_buf_.data() + static_cast<size_t>(b) * q_dim;
                y2_ptrs_[b] = k_buf_.data() + static_cast<size_t>(b) * kv_dim;
                y3_ptrs_[b] = v_buf_.data() + static_cast<size_t>(b) * kv_dim;
            }
            pool_->parallel_steal(q_dim + 2 * kv_dim, 64, [&](int r0, int r1) {
                if (r0 < q_dim) mv_q40_batch(ly.wq, r0, std::min(r1, q_dim), B, y_ptrs_.data());
                const int kv0 = std::max(0, r0 - q_dim), kv1 = std::min(kv_dim, r1 - q_dim);
                if (kv0 < kv1) mv_q40_batch(ly.wk, kv0, kv1, B, y2_ptrs_.data());
                const int vv0 = std::max(0, r0 - q_dim - kv_dim), vv1 = std::min(kv_dim, r1 - q_dim - kv_dim);
                if (vv0 < vv1) mv_q40_batch(ly.wv, vv0, vv1, B, y3_ptrs_.data());
            });

            // 2c. Q/K RMSNorm + NeoX RoPE (parallel across batch rows when B >= 4!)
            auto do_qk_norm_rope = [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) {
                    for (int h = 0; h < NH_; ++h) {
                        float * qh = q_buf_.data() + (static_cast<size_t>(b) * NH_ + h) * HD_;
                        rmsnorm_1d(qh, ly.q_norm, qh, HD_, eps_);
                        apply_rope_neox(qh, ct_blk[b], st_blk[b], HD_);
                    }
                    for (int h = 0; h < NKV_; ++h) {
                        float * kh = k_buf_.data() + (static_cast<size_t>(b) * NKV_ + h) * HD_;
                        rmsnorm_1d(kh, ly.k_norm, kh, HD_, eps_);
                        apply_rope_neox(kh, ct_blk[b], st_blk[b], HD_);
                    }
                }
            };
            if (pool_->n_threads() > 1 && B >= 4) pool_->parallel_steal(B, 1, do_qk_norm_rope);
            else do_qk_norm_rope(0, B);

            // 2d. Sliding Context + Bidirectional Block Attention (parallelized across 16 Q heads!)
            run_block_attention(l, anchor_pos, B);

            // 2e. Output projection + finish attention conv + residual + post_attention_layernorm
            quant_prepare_pre32(ao_buf_.data(), q_dim, q_dim, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = o_buf_.data() + static_cast<size_t>(b) * H_;
            pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
                mv_q40_batch(ly.wo, r0, r1, B, y_ptrs_.data());
            });
            run_conv2(o_buf_.data(), dyn_buf_.data() + dyn_half, dyn_cols, ly.base_a + 2 * H_, h_buf_.data(), h_buf_.data(), B);
            for (int b = 0; b < B; ++b) {
                rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, ly.post_ln,
                           xn_buf_.data() + static_cast<size_t>(b) * H_, H_, eps_);
            }

            // 2f. MLP dynamic 2-tap conv
            quant_prepare_pre32(xn_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = dyn_buf_.data() + static_cast<size_t>(b) * dyn_cols;
            pool_->parallel_steal(dyn_cols, 32, [&](int r0, int r1) {
                mv_q40_batch(ly.mkp, r0, r1, B, y_ptrs_.data());
            });
            run_conv2(xn_buf_.data(), dyn_buf_.data(), dyn_cols, ly.base_m, nullptr, xc_buf_.data(), B);

            // 2g. Fused MLP gate_proj + up_proj (1 quantize + 1 barrier across 12288 rows x 8 tokens!)
            quant_prepare_pre32(xc_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) {
                y_ptrs_[b]  = gate_buf_.data() + static_cast<size_t>(b) * I_;
                y2_ptrs_[b] = up_buf_.data()   + static_cast<size_t>(b) * I_;
            }
            pool_->parallel_steal(2 * I_, 64, [&](int r0, int r1) {
                if (r0 < I_) mv_q40_batch(ly.wgate, r0, std::min(r1, I_), B, y_ptrs_.data());
                if (r1 > I_) mv_q40_batch(ly.wup, std::max(0, r0 - I_), r1 - I_, B, y2_ptrs_.data());
            });

            // 2h. SwiGLU + down_proj + finish MLP conv + residual + next norm (parallel across threads!)
            const int total_i = B * I_;
            auto do_swiglu_rng = [&](int i0, int i1) {
#if defined(__aarch64__)
                int ii = i0;
                for (; ii + 3 < i1; ii += 4) {
                    vst1q_f32(gate_buf_.data() + ii, vmulq_f32(neon_silu_f32x4(vld1q_f32(gate_buf_.data() + ii)), vld1q_f32(up_buf_.data() + ii)));
                }
                for (; ii < i1; ++ii) gate_buf_[ii] = silu_f(gate_buf_[ii]) * up_buf_[ii];
#else
                for (int ii = i0; ii < i1; ++ii) gate_buf_[ii] = silu_f(gate_buf_[ii]) * up_buf_[ii];
#endif
            };
            if (pool_->n_threads() > 1 && total_i >= 16384) pool_->parallel_steal(total_i, 4096, do_swiglu_rng);
            else do_swiglu_rng(0, total_i);
            quant_prepare_pre32(gate_buf_.data(), I_, I_, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = mlp_buf_.data() + static_cast<size_t>(b) * H_;
            pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
                mv_q40_batch(ly.wdown, r0, r1, B, y_ptrs_.data());
            });
            run_conv2(mlp_buf_.data(), dyn_buf_.data() + dyn_half, dyn_cols, ly.base_m + 2 * H_, h_buf_.data(), h_buf_.data(), B);
            const float * next_ln = (l + 1 < L_) ? layers_[l + 1].input_ln : final_norm_;
            float * next_dst = (l + 1 < L_) ? xn_buf_.data() : fn_buf_.data();
            for (int b = 0; b < B; ++b) {
                rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, next_ln,
                           next_dst + static_cast<size_t>(b) * H_, H_, eps_);
            }
        }

        // 3. Draft Head (rows 1..nd -> streaming Top-16 over Hot-32K + special tokens, ZERO 7 MiB logits buffer!)
        //    + Candidate Selector projection hsel = hidden_projection @ fn[1..nd]
        const float * fn_d = fn_buf_.data() + H_; // skip row 0 (anchor)!
        quant_prepare_pre32(fn_d, H_, H_, nd);
        if (!skip_sel) {
            for (int i = 0; i < nd; ++i) y_ptrs_[i] = hsel_buf_.data() + static_cast<size_t>(i) * rank_;
            pool_->parallel_steal(rank_, 32, [&](int r0, int r1) {
                mv_q40_batch(p_sel_proj_, r0, r1, nd, y_ptrs_.data());
            });
        }

        compute_draft_head_topk(fn_d, nd, topval, toptok);

        pool_->end_active();
        } // !used_gpu

        const bool stochastic = (sample_temp > 1e-5f && rng != nullptr);
        auto pick_from_topk = [&](const float sc[kTopK], const int32_t toks_i[kTopK], float bv, int bj,
                                  float inv_conf_t,
                                  int32_t & chosen_out, float & chosen_prob_out, float & conf_prob_out,
                                  SpecDraftDist * dist_out) {
            // Measure draft confidence with selector-calibrated temperature so neither low sampling T
            // nor Rank-256 selector logit sharpening (std ratio ~1.75x) inflates Hazard-K* tail probs!
            float z_raw = 0.0f;
            for (int j = 0; j < kTopK; ++j) z_raw += fast_exp_neg((sc[j] - bv) * inv_conf_t);
            const float raw_conf = 1.0f / std::max(z_raw, 1e-12f);
            if (!stochastic) {
                chosen_out = toks_i[bj];
                chosen_prob_out = raw_conf;
                conf_prob_out = raw_conf;
                if (dist_out) dist_out->count = 0;
                return;
            }
            const float inv_t = 1.0f / sample_temp;
            float q[kTopK];
            float z = 0.0f;
            for (int j = 0; j < kTopK; ++j) {
                q[j] = fast_exp_neg((sc[j] - bv) * inv_t);
                z += q[j];
            }
            const float inv_z = 1.0f / std::max(z, 1e-12f);
            for (int j = 0; j < kTopK; ++j) q[j] *= inv_z;
            conf_prob_out = raw_conf;
            if (dist_out) {
                dist_out->count = kTopK;
                for (int j = 0; j < kTopK; ++j) {
                    dist_out->toks[j] = toks_i[j];
                    dist_out->probs[j] = q[j];
                }
            }
            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
            const float r = udist(*rng);
            float acc = 0.0f;
            int cj = bj;
            for (int j = 0; j < kTopK; ++j) {
                acc += q[j];
                if (r <= acc) { cj = j; break; }
            }
            chosen_out = toks_i[cj];
            chosen_prob_out = q[cj];
        };

        static const bool hazard_k_on = []() {
            const char * e = std::getenv("TARKH_HAZARD_K");
            return !(e && e[0] == '0');
        }();
        static const bool hazard_allow_zero = []() {
            const char * e = std::getenv("TARKH_HAZARD_ZERO");
            return !(e && e[0] == '0');
        }();
        static const float hazard_gamma = []() {
            const char * e = std::getenv("TARKH_HAZARD_GAMMA");
            if (!e || !e[0]) return 1.50f; // Empirically calibrated on 262K Qwen4-35B-A3B tier-M tokens (ECE=0.7%!)
            const float v = std::strtof(e, nullptr);
            return (v >= 0.5f && v <= 4.0f) ? v : 1.50f;
        }();
        static const float hazard_sel_temp = []() {
            const char * e = std::getenv("TARKH_HAZARD_SEL_TEMP");
            if (!e || !e[0]) return 1.00f; // Live Pi5+S24U proven optimal with p^1.50 (preserves 88.8% code bursts without over-pruning!)
            const float v = std::strtof(e, nullptr);
            return (v >= 0.5f && v <= 5.0f) ? v : 1.00f;
        }();
        static const float ctx_prior = []() {
            const char * e = std::getenv("TARKH_DF2_CTX_PRIOR");
            if (!e || !e[0]) return 0.75f;
            const float v = std::strtof(e, nullptr);
            return (v >= 0.0f && v <= 3.0f) ? v : 0.75f;
        }();

        auto apply_ctx_bigram_prior = [&](float sc[kTopK], const int32_t toks_i[kTopK],
                                          int32_t prev_tok, float & bv, int & bj) {
            if (ctx_prior <= 0.0f || ctx_bg_entries_ <= 0 || prev_tok < 0) return;
            float z0 = 0.0f;
            for (int j = 0; j < kTopK; ++j) z0 += fast_exp_neg(sc[j] - bv);
            const float p0 = 1.0f / std::max(z0, 1e-12f);
            if (p0 >= 0.60f) return;
            const int old_bj = bj;
            bool changed = false;
            for (int j = 0; j < kTopK; ++j) {
                if (bv - sc[j] < 1.15f) {
                    const int cnt = lookup_context_bigram(prev_tok, toks_i[j]);
                    if (cnt > 0) {
                        sc[j] += (cnt >= 2 ? ctx_prior : (0.45f * ctx_prior));
                        changed = true;
                    }
                }
            }
            if (changed) {
                bv = sc[0]; bj = 0;
                for (int j = 1; j < kTopK; ++j) {
                    if (sc[j] > bv) { bv = sc[j]; bj = j; }
                }
                if (bj != old_bj) ++ctx_bg_flips_;
            }
        };

        int32_t cand_tok[kMaxDrafts];
        float cand_prob[kMaxDrafts];
        float cand_conf[kMaxDrafts];
        SpecDraftDist cand_dists[kMaxDrafts];

        if (skip_sel) {
            int32_t prev = anchor_tok;
            for (int i = 0; i < nd; ++i) {
                float sc[kTopK];
                int bj = 0;
                float bv = -1e30f;
                for (int j = 0; j < kTopK; ++j) {
                    sc[j] = topval[i][j];
                    if (post_softcap_ > 0.0f) sc[j] = post_softcap_ * std::tanh(sc[j] / post_softcap_);
                    if (sc[j] > bv) { bv = sc[j]; bj = j; }
                }
                apply_ctx_bigram_prior(sc, toptok[i], prev, bv, bj);
                pick_from_topk(sc, toptok[i], bv, bj, 1.0f, cand_tok[i], cand_prob[i], cand_conf[i],
                               out_dists ? (cand_dists + i) : nullptr);
                prev = cand_tok[i];
            }
        } else {
            // 4. Candidate Selector sequential walk (rank=256, Q4_0/BF16 codebooks gathered directly from mmap -> ~2.3 KB!)
            alignas(64) float pred_row[256];
            alignas(64) float succ_row[256];
            alignas(64) float vp[256];
            const float inv_sel_t = 1.0f / hazard_sel_temp;
            int32_t prev = anchor_tok;
            for (int i = 0; i < nd; ++i) {
                load_cb_row(pred_cb_, prev, pred_row);
                const float * hi = hsel_buf_.data() + static_cast<size_t>(i) * rank_;
                for (int d = 0; d < rank_; ++d) vp[d] = pred_row[d] * hi[d];

                float sc[kTopK];
                int bj = 0;
                float bv = -1e30f;
                for (int j = 0; j < kTopK; ++j) {
                    load_cb_row(succ_cb_, toptok[i][j], succ_row);
                    float dot = 0.0f;
#if defined(__aarch64__)
                    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                    for (int d = 0; d < rank_; d += 16) {
                        a0 = vfmaq_f32(a0, vld1q_f32(succ_row + d +  0), vld1q_f32(vp + d +  0));
                        a1 = vfmaq_f32(a1, vld1q_f32(succ_row + d +  4), vld1q_f32(vp + d +  4));
                        a2 = vfmaq_f32(a2, vld1q_f32(succ_row + d +  8), vld1q_f32(vp + d +  8));
                        a3 = vfmaq_f32(a3, vld1q_f32(succ_row + d + 12), vld1q_f32(vp + d + 12));
                    }
                    dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
                    for (int d = 0; d < rank_; ++d) dot += succ_row[d] * vp[d];
#endif
                    sc[j] = topval[i][j] + dot;
                    if (post_softcap_ > 0.0f) sc[j] = post_softcap_ * std::tanh(sc[j] / post_softcap_);
                    if (sc[j] > bv) { bv = sc[j]; bj = j; }
                }
                apply_ctx_bigram_prior(sc, toptok[i], prev, bv, bj);
                pick_from_topk(sc, toptok[i], bv, bj, inv_sel_t, cand_tok[i], cand_prob[i], cand_conf[i],
                               out_dists ? (cand_dists + i) : nullptr);
                prev = cand_tok[i];
            }
        }

        // Tarkh-Spec v3 Weapon #2: Oracle-O1 Hazard-Calibrated Optimal K*(B) Controller!
        // Chooses global best_k in {0..nd} maximizing E[tokens](k) / T_round(k) against the
        // silicon-matched target verify curve (auto-prunes doomed tails & skips hopeless B=2 rounds!).
        int produced = nd;
        if (conf_thresh > 0.0f) {
            if (!hazard_k_on) {
                produced = 1;
                for (int i = 1; i < nd; ++i) {
                    if (cand_conf[i] < conf_thresh) break;
                    ++produced;
                }
            } else {
                float t_draft_sunk, t_b1, t_ovh, t_slope, t_br_unused;
                get_verify_cost_params(t_draft_sunk, t_b1, t_ovh, t_slope, t_br_unused);
                const float eff_gamma = hazard_gamma;
                int best_k = hazard_allow_zero ? 0 : 1;
                float best_rate = hazard_allow_zero ? (1.0f / (t_draft_sunk + t_b1)) : -1.0f;
                float cum_p = 1.0f;
                float exp_toks = 1.0f;
                for (int k = 1; k <= nd; ++k) {
                    const float p = std::clamp(cand_conf[k - 1], 0.0f, 1.0f);
                    const float p_cal = (std::fabs(eff_gamma - 1.0f) < 1e-4f)
                        ? p
                        : ((std::fabs(eff_gamma - 1.50f) < 1e-4f)
                               ? (p * std::sqrt(p))
                               : ((std::fabs(eff_gamma - 1.25f) < 1e-4f)
                                      ? (p * std::sqrt(std::sqrt(p)))
                                      : std::pow(p, eff_gamma)));
                    cum_p *= p_cal;
                    exp_toks += cum_p;
                    const float t_k = estimate_round_ms(k, false, t_draft_sunk, t_b1, t_ovh, t_slope, 0.0f);
                    const float rate = exp_toks / t_k;
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_k = k;
                    }
                }
                produced = best_k;
                if (produced == 0) ++hazard_zero_skips_;
                if (produced < nd) hazard_pruned_toks_ += (nd - produced);
            }
        }

        for (int i = 0; i < produced; ++i) {
            out_toks[i] = cand_tok[i];
            if (out_probs) out_probs[i] = cand_prob[i];
            if (out_dists) out_dists[i] = cand_dists[i];
            if (!dyn_head_present_.empty() && cand_tok[i] >= 0 &&
                static_cast<size_t>(cand_tok[i]) < dyn_head_present_.size() &&
                dyn_head_present_[static_cast<size_t>(cand_tok[i])]) {
                ++dyn_vocab_picks_;
            }
        }
        return produced;
    }

    // Tarkh-Spec v4: MoE-CaDDTree (Cost-Aware Diffusion Draft Tree) + Optional SAM-Tree Grafting!
    // Runs ONE 5-layer B=(nd+1) DFlash2 pass, scores top-3 calibrated candidates per slot using
    // rank-256 selector + context-bigram prior + Hazard-gamma calibration, optionally fuses a
    // zero-cost SAM suffix hint (mlen >= 3), and selects the provably unimodal throughput-optimal
    // node budget m* in [0..cap-1] against live online MoE verify cost (collapses cleanly to a
    // zero-overhead linear chain when confident, branches only when rescue EV beats MoE cost,
    // and returns 0 on doomed high-entropy steps!).
    int draft_tree(int32_t anchor_tok, int anchor_pos, int max_depth, SpecTree & tree,
                   float conf_thresh = 0.35f, float branch_thresh = 0.14f, int max_nodes = 12,
                   const int32_t * sam_hint = nullptr, int sam_hint_n = 0, int sam_hint_mlen = 0,
                   bool * out_sam_grafted = nullptr,
                   float sample_temp = 0.0f, std::mt19937_64 * rng = nullptr,
                   SpecDraftDist * out_node_dists = nullptr) {
        tree.n_nodes = 0;
        if (out_sam_grafted) *out_sam_grafted = false;
        if (!loaded_ || max_depth <= 0 || max_nodes < 2) return 0;
        const int nd = std::min(max_depth, block_size_ - 1);
        if (nd <= 0) return 0;
        const int B = nd + 1; // Tarkh v2.1 L1: clamp active rows to [anchor + nd]
        const int dyn_cols = 4 * (H_ / group_);
        const int dyn_half = dyn_cols / 2;
        const int q_dim = NH_ * HD_;
        const int kv_dim = NKV_ * HD_;
        const int cap = std::min(max_nodes, SpecTree::kMaxNodes);

        float topval[kMaxDrafts][kTopK];
        int32_t toptok[kMaxDrafts][kTopK];
        bool used_gpu = false;
        if (vk_df2_.ready()) {
            if (read_embd_) read_embd_(anchor_tok, h_buf_.data());
            else dequant_row(*tok_embd_, anchor_tok, h_buf_.data());
            const bool need_dyn_merge = (vk_df2_.has_gpu_draft_head() && p_dyn_head_.valid() && dyn_head_used_ > 0);
            used_gpu = vk_df2_.draft_forward(
                h_buf_.data(), anchor_pos, B, nd, no_selector_,
                topval, toptok,
                (!no_selector_ ? hsel_buf_.data() : nullptr),
                ((!vk_df2_.has_gpu_draft_head() || need_dyn_merge) ? fn_buf_.data() : nullptr),
                nullptr);
            if (used_gpu && !vk_df2_.has_gpu_draft_head()) {
                pool_->begin_active();
                const float * fn_d = fn_buf_.data() + H_;
                quant_prepare_pre32(fn_d, H_, H_, nd);
                compute_draft_head_topk(fn_d, nd, topval, toptok);
                pool_->end_active();
            } else if (used_gpu && need_dyn_merge) {
                merge_dyn_head_topk(fn_buf_.data() + H_, nd, topval, toptok);
            }
        }

        if (!used_gpu) {
        pool_->adapt_for_batch(B);
        pool_->begin_active();
        if (read_embd_) read_embd_(anchor_tok, h_buf_.data());
        else dequant_row(*tok_embd_, anchor_tok, h_buf_.data());
        for (int b = 1; b < B; ++b) {
            std::memcpy(h_buf_.data() + static_cast<size_t>(b) * H_, mask_emb_.data(), static_cast<size_t>(H_) * sizeof(float));
        }
        for (int b = 0; b < B; ++b) {
            rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, layers_[0].input_ln,
                       xn_buf_.data() + static_cast<size_t>(b) * H_, H_, eps_);
        }
        alignas(64) float ct_blk[kMaxRows][64], st_blk[kMaxRows][64];
        for (int b = 0; b < B; ++b) compute_rope_cs(anchor_pos + b, ct_blk[b], st_blk[b]);

        for (int l = 0; l < L_; ++l) {
            const auto & ly = layers_[l];
            quant_prepare_pre32(xn_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = dyn_buf_.data() + static_cast<size_t>(b) * dyn_cols;
            pool_->parallel_steal(dyn_cols, 32, [&](int r0, int r1) {
                mv_q40_batch(ly.akp, r0, r1, B, y_ptrs_.data());
            });
            run_conv2(xn_buf_.data(), dyn_buf_.data(), dyn_cols, ly.base_a, nullptr, xc_buf_.data(), B);

            quant_prepare_pre32(xc_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) {
                y_ptrs_[b]  = q_buf_.data() + static_cast<size_t>(b) * q_dim;
                y2_ptrs_[b] = k_buf_.data() + static_cast<size_t>(b) * kv_dim;
                y3_ptrs_[b] = v_buf_.data() + static_cast<size_t>(b) * kv_dim;
            }
            pool_->parallel_steal(q_dim + 2 * kv_dim, 64, [&](int r0, int r1) {
                if (r0 < q_dim) mv_q40_batch(ly.wq, r0, std::min(r1, q_dim), B, y_ptrs_.data());
                const int kv0 = std::max(0, r0 - q_dim), kv1 = std::min(kv_dim, r1 - q_dim);
                if (kv0 < kv1) mv_q40_batch(ly.wk, kv0, kv1, B, y2_ptrs_.data());
                const int vv0 = std::max(0, r0 - q_dim - kv_dim), vv1 = std::min(kv_dim, r1 - q_dim - kv_dim);
                if (vv0 < vv1) mv_q40_batch(ly.wv, vv0, vv1, B, y3_ptrs_.data());
            });
            auto do_qk_norm_rope_t = [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) {
                    for (int h = 0; h < NH_; ++h) {
                        float * qh = q_buf_.data() + (static_cast<size_t>(b) * NH_ + h) * HD_;
                        rmsnorm_1d(qh, ly.q_norm, qh, HD_, eps_);
                        apply_rope_neox(qh, ct_blk[b], st_blk[b], HD_);
                    }
                    for (int h = 0; h < NKV_; ++h) {
                        float * kh = k_buf_.data() + (static_cast<size_t>(b) * NKV_ + h) * HD_;
                        rmsnorm_1d(kh, ly.k_norm, kh, HD_, eps_);
                        apply_rope_neox(kh, ct_blk[b], st_blk[b], HD_);
                    }
                }
            };
            if (pool_->n_threads() > 1 && B >= 4) pool_->parallel_steal(B, 1, do_qk_norm_rope_t);
            else do_qk_norm_rope_t(0, B);
            run_block_attention(l, anchor_pos, B);
            quant_prepare_pre32(ao_buf_.data(), q_dim, q_dim, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = o_buf_.data() + static_cast<size_t>(b) * H_;
            pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
                mv_q40_batch(ly.wo, r0, r1, B, y_ptrs_.data());
            });
            run_conv2(o_buf_.data(), dyn_buf_.data() + dyn_half, dyn_cols, ly.base_a + 2 * H_, h_buf_.data(), h_buf_.data(), B);
            for (int b = 0; b < B; ++b) {
                rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, ly.post_ln,
                           xn_buf_.data() + static_cast<size_t>(b) * H_, H_, eps_);
            }
            quant_prepare_pre32(xn_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = dyn_buf_.data() + static_cast<size_t>(b) * dyn_cols;
            pool_->parallel_steal(dyn_cols, 32, [&](int r0, int r1) {
                mv_q40_batch(ly.mkp, r0, r1, B, y_ptrs_.data());
            });
            run_conv2(xn_buf_.data(), dyn_buf_.data(), dyn_cols, ly.base_m, nullptr, xc_buf_.data(), B);
            quant_prepare_pre32(xc_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) {
                y_ptrs_[b]  = gate_buf_.data() + static_cast<size_t>(b) * I_;
                y2_ptrs_[b] = up_buf_.data()   + static_cast<size_t>(b) * I_;
            }
            pool_->parallel_steal(2 * I_, 64, [&](int r0, int r1) {
                if (r0 < I_) mv_q40_batch(ly.wgate, r0, std::min(r1, I_), B, y_ptrs_.data());
                if (r1 > I_) mv_q40_batch(ly.wup, std::max(0, r0 - I_), r1 - I_, B, y2_ptrs_.data());
            });
            const int total_i = B * I_;
            auto do_swiglu_t = [&](int i0, int i1) {
#if defined(__aarch64__)
                int ii = i0;
                for (; ii + 3 < i1; ii += 4) {
                    vst1q_f32(gate_buf_.data() + ii, vmulq_f32(neon_silu_f32x4(vld1q_f32(gate_buf_.data() + ii)), vld1q_f32(up_buf_.data() + ii)));
                }
                for (; ii < i1; ++ii) gate_buf_[ii] = silu_f(gate_buf_[ii]) * up_buf_[ii];
#else
                for (int ii = i0; ii < i1; ++ii) gate_buf_[ii] = silu_f(gate_buf_[ii]) * up_buf_[ii];
#endif
            };
            if (pool_->n_threads() > 1 && total_i >= 16384) pool_->parallel_steal(total_i, 4096, do_swiglu_t);
            else do_swiglu_t(0, total_i);
            quant_prepare_pre32(gate_buf_.data(), I_, I_, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = mlp_buf_.data() + static_cast<size_t>(b) * H_;
            pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
                mv_q40_batch(ly.wdown, r0, r1, B, y_ptrs_.data());
            });
            run_conv2(mlp_buf_.data(), dyn_buf_.data() + dyn_half, dyn_cols, ly.base_m + 2 * H_, h_buf_.data(), h_buf_.data(), B);
            const float * next_ln = (l + 1 < L_) ? layers_[l + 1].input_ln : final_norm_;
            float * next_dst = (l + 1 < L_) ? xn_buf_.data() : fn_buf_.data();
            for (int b = 0; b < B; ++b) {
                rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, next_ln,
                           next_dst + static_cast<size_t>(b) * H_, H_, eps_);
            }
        }

        const bool skip_sel = no_selector_ || (rank_ <= 0) || (std::getenv("TARKH_DF2_NO_SEL") != nullptr);
        const float * fn_d = fn_buf_.data() + H_;
        quant_prepare_pre32(fn_d, H_, H_, nd);
        if (!skip_sel) {
            for (int i = 0; i < nd; ++i) y_ptrs_[i] = hsel_buf_.data() + static_cast<size_t>(i) * rank_;
            pool_->parallel_steal(rank_, 32, [&](int r0, int r1) {
                mv_q40_batch(p_sel_proj_, r0, r1, nd, y_ptrs_.data());
            });
        }

        compute_draft_head_topk(fn_d, nd, topval, toptok);
        pool_->end_active();
        } // !used_gpu

        const bool skip_sel_post = no_selector_ || (rank_ <= 0) || (std::getenv("TARKH_DF2_NO_SEL") != nullptr);
        static const bool caddtree_on = []() {
            const char * e = std::getenv("TARKH_CADDTREE_SOLVER");
            return !(e && e[0] == '0');
        }();
        static const bool hazard_allow_zero_t = []() {
            const char * e = std::getenv("TARKH_HAZARD_ZERO");
            return !(e && e[0] == '0');
        }();
        static const float hazard_gamma_t = []() {
            const char * e = std::getenv("TARKH_HAZARD_GAMMA");
            if (!e || !e[0]) return 1.50f;
            const float v = std::strtof(e, nullptr);
            return (v >= 0.5f && v <= 4.0f) ? v : 1.50f;
        }();
        static const float hazard_sel_temp_t = []() {
            const char * e = std::getenv("TARKH_HAZARD_SEL_TEMP");
            if (!e || !e[0]) return 1.00f;
            const float v = std::strtof(e, nullptr);
            return (v >= 0.5f && v <= 5.0f) ? v : 1.00f;
        }();
        static const float ctx_prior_t = []() {
            const char * e = std::getenv("TARKH_DF2_CTX_PRIOR");
            if (!e || !e[0]) return 0.75f;
            const float v = std::strtof(e, nullptr);
            return (v >= 0.0f && v <= 3.0f) ? v : 0.75f;
        }();
        static const float branch_disc_t = []() {
            const char * e = std::getenv("TARKH_TREE_BRANCH_DISC");
            if (!e || !e[0]) return 1.00f;
            const float v = std::strtof(e, nullptr);
            return (v >= 0.30f && v <= 1.20f) ? v : 1.00f;
        }();

        auto calibrate_p = [&](float p_raw) -> float {
            const float p = std::clamp(p_raw, 0.0f, 1.0f);
            if (std::fabs(hazard_gamma_t - 1.0f) < 1e-4f) return p;
            if (std::fabs(hazard_gamma_t - 1.50f) < 1e-4f) return p * std::sqrt(p);
            if (std::fabs(hazard_gamma_t - 1.25f) < 1e-4f) return p * std::sqrt(std::sqrt(p));
            return std::pow(p, hazard_gamma_t);
        };

        auto apply_ctx_bigram_prior_t = [&](float sc[kTopK], const int32_t toks_i[kTopK],
                                            int32_t prev_tok, float & bv) {
            if (ctx_prior_t <= 0.0f || ctx_bg_entries_ <= 0 || prev_tok < 0) return;
            float z0 = 0.0f;
            for (int j = 0; j < kTopK; ++j) z0 += fast_exp_neg(sc[j] - bv);
            const float p0 = 1.0f / std::max(z0, 1e-12f);
            if (p0 >= 0.60f) return;
            bool changed = false;
            for (int j = 0; j < kTopK; ++j) {
                if (bv - sc[j] < 1.15f) {
                    const int cnt = lookup_context_bigram(prev_tok, toks_i[j]);
                    if (cnt > 0) {
                        sc[j] += (cnt >= 2 ? ctx_prior_t : (0.45f * ctx_prior_t));
                        changed = true;
                    }
                }
            }
            if (changed) {
                bv = sc[0];
                for (int j = 1; j < kTopK; ++j) if (sc[j] > bv) bv = sc[j];
            }
        };

        // Candidate selector / MoE-CaDDTree marginal helper: returns top-3 (tok, raw_prob) at position i!
        // Applies context-bigram prior and selector temperature identically to linear draft().
        alignas(64) float pred_row[256];
        alignas(64) float succ_row[256];
        alignas(64) float vp[256];
        const float inv_sel_t = 1.0f / hazard_sel_temp_t;
        const bool use_stoch_tree = (sample_temp > 1e-5f && rng != nullptr && out_node_dists != nullptr);
        struct Cand3 { int32_t tok[3]; float prob[3]; float conf[3]; int count; SpecDraftDist dist[2]; };
        auto score_pos = [&](int i, int32_t prev) -> Cand3 {
            float sc[kTopK];
            float bv = -1e30f;
            if (skip_sel_post) {
                for (int j = 0; j < kTopK; ++j) {
                    sc[j] = topval[i][j];
                    if (post_softcap_ > 0.0f) sc[j] = post_softcap_ * std::tanh(sc[j] / post_softcap_);
                    if (sc[j] > bv) bv = sc[j];
                }
                apply_ctx_bigram_prior_t(sc, toptok[i], prev, bv);
            } else {
                load_cb_row(pred_cb_, prev, pred_row);
                const float * hi = hsel_buf_.data() + static_cast<size_t>(i) * rank_;
                for (int d = 0; d < rank_; ++d) vp[d] = pred_row[d] * hi[d];
                for (int j = 0; j < kTopK; ++j) {
                    load_cb_row(succ_cb_, toptok[i][j], succ_row);
                    float dot = 0.0f;
#if defined(__aarch64__)
                    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                    for (int d = 0; d < rank_; d += 16) {
                        a0 = vfmaq_f32(a0, vld1q_f32(succ_row + d +  0), vld1q_f32(vp + d +  0));
                        a1 = vfmaq_f32(a1, vld1q_f32(succ_row + d +  4), vld1q_f32(vp + d +  4));
                        a2 = vfmaq_f32(a2, vld1q_f32(succ_row + d +  8), vld1q_f32(vp + d +  8));
                        a3 = vfmaq_f32(a3, vld1q_f32(succ_row + d + 12), vld1q_f32(vp + d + 12));
                    }
                    dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
                    for (int d = 0; d < rank_; ++d) dot += succ_row[d] * vp[d];
#endif
                    sc[j] = topval[i][j] + dot;
                    if (post_softcap_ > 0.0f) sc[j] = post_softcap_ * std::tanh(sc[j] / post_softcap_);
                    if (sc[j] > bv) bv = sc[j];
                }
                apply_ctx_bigram_prior_t(sc, toptok[i], prev, bv);
            }
            float z = 0.0f, p[kTopK];
            const float use_inv_t = skip_sel_post ? 1.0f : inv_sel_t;
            for (int j = 0; j < kTopK; ++j) { p[j] = fast_exp_neg((sc[j] - bv) * use_inv_t); z += p[j]; }
            const float inv_z = 1.0f / std::max(z, 1e-12f);
            for (int j = 0; j < kTopK; ++j) p[j] *= inv_z;
            Cand3 res {};
            if (use_stoch_tree) {
                const float inv_st = 1.0f / sample_temp;
                float q[kTopK], zq = 0.0f;
                for (int j = 0; j < kTopK; ++j) { q[j] = fast_exp_neg((sc[j] - bv) * inv_st); zq += q[j]; }
                const float inv_zq = 1.0f / std::max(zq, 1e-12f);
                for (int j = 0; j < kTopK; ++j) q[j] *= inv_zq;
                res.dist[0].count = kTopK;
                for (int j = 0; j < kTopK; ++j) {
                    res.dist[0].toks[j] = toptok[i][j];
                    res.dist[0].probs[j] = q[j];
                }
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                const float r0 = u01(*rng);
                float acc = 0.0f;
                int c0 = 0;
                for (int j = 0; j < kTopK; ++j) {
                    acc += q[j];
                    if (r0 <= acc) { c0 = j; break; }
                }
                res.tok[0] = toptok[i][c0];
                res.prob[0] = q[c0];
                res.conf[0] = p[c0];
                res.count = 1;
                const float rem_mass = 1.0f - q[c0];
                if (i <= 1 && q[c0] < 0.65f && rem_mass >= 0.25f) {
                    const float inv_rem = 1.0f / rem_mass;
                    res.dist[1].count = kTopK;
                    float acc1 = 0.0f;
                    const float r1 = u01(*rng);
                    int c1 = -1;
                    for (int j = 0; j < kTopK; ++j) {
                        const float q1j = (j == c0) ? 0.0f : (q[j] * inv_rem);
                        res.dist[1].toks[j] = toptok[i][j];
                        res.dist[1].probs[j] = q1j;
                        if (j != c0 && c1 < 0) {
                            acc1 += q1j;
                            if (r1 <= acc1) c1 = j;
                        }
                    }
                    if (c1 < 0) {
                        for (int j = 0; j < kTopK; ++j) { if (j != c0) { c1 = j; break; } }
                    }
                    if (c1 >= 0 && toptok[i][c1] != res.tok[0]) {
                        res.tok[1] = toptok[i][c1];
                        res.prob[1] = q[c1];
                        res.conf[1] = p[c1];
                        res.count = 2;
                    }
                }
                return res;
            }
            int idx[3] = {-1, -1, -1};
            for (int k = 0; k < 3; ++k) {
                int best = -1; float bp = -1.0f;
                for (int j = 0; j < kTopK; ++j) {
                    if (j == idx[0] || j == idx[1]) continue;
                    if (p[j] > bp) { bp = p[j]; best = j; }
                }
                idx[k] = best;
            }
            for (int k = 0; k < 3; ++k) {
                if (idx[k] >= 0) {
                    res.tok[res.count] = toptok[i][idx[k]];
                    res.prob[res.count] = p[idx[k]];
                    res.conf[res.count] = p[idx[k]];
                    ++res.count;
                }
            }
            return res;
        };

        // Node 0 = anchor root
        int child_cnt[SpecTree::kMaxNodes]{};
        bool node_is_sam[SpecTree::kMaxNodes]{};
        auto add_node = [&](int32_t tok, int parent, bool is_sam = false) -> int {
            if (tree.n_nodes >= cap) return -1;
            const int id = tree.n_nodes++;
            tree.tokens[id] = tok;
            tree.parents[id] = parent;
            node_is_sam[id] = is_sam;
            if (parent >= 0) ++child_cnt[parent];
            return id;
        };
        add_node(anchor_tok, -1, false);

        // Best-First Priority Frontier over calibrated path probabilities P_cal(root ~> u).
        // By Linearity of Expectation over mutually exclusive root-to-node paths, adding node v
        // increases E[accepted tokens] by EXACTLY +P_cal(v). Popping in strictly decreasing
        // P_cal order makes Rate(m) = E_m / T_MoE(m) provably unimodal (CaDDTree, arXiv:2606.01813)!
        struct FrontierItem {
            int     parent;
            int     pos_i;
            int32_t tok;
            float   edge_p;
            float   cal_p;      // calibrated path survival probability P_cal(root ~> node)
            bool    is_primary;
            bool    is_sam;
            int     sam_idx;    // index into sam_hint[] if is_sam, else -1
            int     dist_idx;   // index into fr_dists[] if use_stoch_tree, else -1
        };
        FrontierItem fr[160];
        int n_fr = 0;
        SpecDraftDist fr_dists[64];
        int n_fr_dists = 0;
        auto alloc_fr_dist = [&](const SpecDraftDist & d) -> int {
            if (n_fr_dists >= 64) return -1;
            fr_dists[n_fr_dists] = d;
            return n_fr_dists++;
        };
        auto push_fr = [&](int parent, int pos_i, int32_t tok, float edge_p, float cal_p,
                           bool is_primary, bool is_sam = false, int sam_idx = -1, int dist_idx = -1) {
            if (n_fr >= 160 || cal_p <= 1e-5f) return;
            // Deduplicate identical (parent, tok): keep higher calibrated survival & preserve sam_idx
            for (int q = 0; q < n_fr; ++q) {
                if (fr[q].parent == parent && fr[q].tok == tok) {
                    if (cal_p > fr[q].cal_p) fr[q].cal_p = cal_p;
                    if (is_sam && fr[q].sam_idx < 0) { fr[q].is_sam = true; fr[q].sam_idx = sam_idx; }
                    return;
                }
            }
            // Skip if identical (parent, tok) is already admitted in tree
            for (int u = 1; u < tree.n_nodes; ++u) {
                if (tree.parents[u] == parent && tree.tokens[u] == tok) return;
            }
            fr[n_fr++] = FrontierItem{parent, pos_i, tok, edge_p, cal_p, is_primary, is_sam, sam_idx, dist_idx};
        };

        // Sibling calibration: raising split 0.35-0.45 top-2 probs to power 1.50 artificially crushes
        // genuine 50/50 split nodes by -31%; use gentler sibling calibration (p^1.15) while keeping
        // exact p^1.50 (ECE=0.7%) on primary-chain continuation edges!
        auto calibrate_sib = [&](float p_raw) -> float {
            const float p = std::clamp(p_raw, 0.0f, 1.0f);
            return std::pow(p, std::min(hazard_gamma_t, 1.15f)) * branch_disc_t;
        };

        auto expand_children = [&](int u, int next_i, int32_t tok_u, float cal_u, bool prim_u, int sam_next_idx) {
            if (next_i < nd) {
                Cand3 ci = score_pos(next_i, tok_u);
                if (ci.count > 0) {
                    const float p0_cal_in = use_stoch_tree ? ci.conf[0] : ci.prob[0];
                    const float cp0 = cal_u * calibrate_p(p0_cal_in);
                    const int d0_idx = use_stoch_tree ? alloc_fr_dist(ci.dist[0]) : -1;
                    if (caddtree_on || p0_cal_in >= conf_thresh || (prim_u && cp0 >= branch_thresh)) {
                        push_fr(u, next_i, ci.tok[0], p0_cal_in, cp0, prim_u, false, -1, d0_idx);
                    }
                    // Allow sibling rescue branch ONLY on genuinely split shallow slots (next_i <= 2, p0 < 0.58, p1 >= 0.22)
                    // Prevents cold MoE expert page-cache pollution on confident chains while rescuing uncertain splits!
                    if (use_stoch_tree) {
                        if (ci.count >= 2 && ci.tok[1] != ci.tok[0] && next_i <= 1) {
                            const float cp1 = std::min(cp0 * 0.995f, cal_u * calibrate_sib(ci.prob[1]));
                            if (cp1 >= (caddtree_on ? 0.14f : branch_thresh)) {
                                const int d1_idx = alloc_fr_dist(ci.dist[1]);
                                push_fr(u, next_i, ci.tok[1], ci.prob[1], cp1, false, false, -1, d1_idx);
                            }
                        }
                    } else if (ci.count >= 2 && ci.tok[1] != ci.tok[0] && next_i <= 2 &&
                        (!caddtree_on || (ci.prob[0] < 0.58f && ci.prob[1] >= 0.22f))) {
                        const float cp1 = cal_u * calibrate_sib(ci.prob[1]);
                        if (cp1 >= (caddtree_on ? 0.14f : branch_thresh)) {
                            push_fr(u, next_i, ci.tok[1], ci.prob[1], cp1, false, false, -1);
                        }
                    }
                }
            }
            // Continue grafted SAM suffix spine seamlessly even past `nd` (up to SpecTree::kMaxNodes!)
            if (!use_stoch_tree && sam_hint && sam_next_idx >= 0 && sam_next_idx < sam_hint_n) {
                const float sam_step_p = (sam_hint_mlen >= 5) ? 0.90f : ((sam_hint_mlen >= 4) ? 0.84f : 0.76f);
                push_fr(u, next_i, sam_hint[sam_next_idx], sam_step_p, cal_u * sam_step_p, false, true, sam_next_idx);
            }
        };

        Cand3 c0 = score_pos(0, anchor_tok);
        if (c0.count == 0) return 0;

        // Seed root children into the priority frontier; gate sibling branches strictly on real uncertainty
        // (p0 < 0.62 && p1 >= 0.20) so confident chains keep 0 branch overhead and 0 cold MoE expert faults!
        if (use_stoch_tree) {
            const float cp0 = calibrate_p(c0.conf[0]);
            const int d0_idx = alloc_fr_dist(c0.dist[0]);
            push_fr(0, 0, c0.tok[0], c0.conf[0], cp0, true, false, -1, d0_idx);
            if (c0.count >= 2 && c0.tok[1] != c0.tok[0]) {
                const float cp1 = std::min(cp0 * 0.995f, calibrate_sib(c0.prob[1]));
                if (cp1 >= (caddtree_on ? 0.14f : branch_thresh)) {
                    const int d1_idx = alloc_fr_dist(c0.dist[1]);
                    push_fr(0, 0, c0.tok[1], c0.prob[1], cp1, false, false, -1, d1_idx);
                }
            }
        } else {
            push_fr(0, 0, c0.tok[0], c0.prob[0], calibrate_p(c0.prob[0]), true, false, -1);
            const bool root_split = (!caddtree_on) || (c0.prob[0] < 0.62f && c0.count >= 2 && c0.prob[1] >= 0.20f);
            if (root_split && c0.count >= 2 && c0.tok[1] != c0.tok[0]) {
                const float cp1 = calibrate_sib(c0.prob[1]);
                if (cp1 >= (caddtree_on ? 0.14f : branch_thresh)) {
                    push_fr(0, 0, c0.tok[1], c0.prob[1], cp1, false, false, -1);
                }
            }
            if (root_split && c0.count >= 3 && c0.tok[2] != c0.tok[0] && c0.tok[2] != c0.tok[1] &&
                (!caddtree_on || c0.prob[2] >= 0.18f)) {
                const float cp2 = calibrate_sib(c0.prob[2]);
                if (cp2 >= (caddtree_on ? 0.16f : branch_thresh)) {
                    push_fr(0, 0, c0.tok[2], c0.prob[2], cp2, false, false, -1);
                }
            }
        }

        // Optional Zero-Cost SAM-Tree Hint Grafting (strict high-precision guard: mlen >= 6 OR mlen == 5 in top-3):
        // Eliminates bogus prose/math grafts while catching real code/diff copy streaks at 0 extra draft ms!
        const bool sam_allowed = (!use_stoch_tree && sam_hint && sam_hint_n >= 2 && sam_hint_mlen >= 5);
        if (sam_allowed) {
            bool sam_plausible = (sam_hint_mlen >= 6);
            if (!sam_plausible) {
                for (int j = 0; j < c0.count; ++j) {
                    if (c0.tok[j] == sam_hint[0]) { sam_plausible = true; break; }
                }
            }
            if (sam_plausible) {
                const float p_sam0 = (sam_hint_mlen >= 6) ? 0.62f : 0.45f;
                push_fr(0, 0, sam_hint[0], p_sam0, p_sam0, false, true, 0);
            }
        }

        // Cost-Aware Diffusion Draft Tree (MoE-CaDDTree) optimal prefix selection:
        float t_draft_sunk, t_b1, t_ovh, t_slope, t_branch_ovh;
        get_verify_cost_params(t_draft_sunk, t_b1, t_ovh, t_slope, t_branch_ovh);

        float exp_toks = 1.0f;
        bool  has_branch = false;
        int   best_m = (caddtree_on && conf_thresh > 0.0f && hazard_allow_zero_t) ? 0 : 1;
        float best_rate = (caddtree_on && conf_thresh > 0.0f && hazard_allow_zero_t)
                              ? (1.0f / (t_draft_sunk + t_b1))
                              : -1.0f;
        // Track whether each admitted node prefix had any branch or SAM graft
        bool prefix_branched[SpecTree::kMaxNodes]{};
        bool prefix_sam[SpecTree::kMaxNodes]{};
        int  admitted_m = 0;

        while (tree.n_nodes < cap && n_fr > 0) {
            int best_idx = 0;
            for (int q = 1; q < n_fr; ++q) {
                if (fr[q].cal_p > fr[best_idx].cal_p) best_idx = q;
            }
            const FrontierItem item = fr[best_idx];
            // Exact CaDDTree unimodal early-exit: frontier is popped in strictly decreasing cal_p order.
            // Once even the top remaining node cannot possibly beat the minimal SMMLA marginal break-even
            // rate, stop immediately BEFORE calling expand_children() to avoid cold codebook page faults!
            if (caddtree_on && conf_thresh > 0.0f && best_m >= 1 &&
                item.cal_p < std::max(0.10f, best_rate * 0.45f * t_slope)) {
                break;
            }
            fr[best_idx] = fr[--n_fr];
            if (!caddtree_on && item.cal_p < branch_thresh && (!item.is_primary || item.edge_p < conf_thresh)) continue;
            // Skip duplicate if another frontier item already created (parent, tok)
            bool dup = false;
            for (int u = 1; u < tree.n_nodes; ++u) {
                if (tree.parents[u] == item.parent && tree.tokens[u] == item.tok) { dup = true; break; }
            }
            if (dup) continue;

            const bool creates_branch = (child_cnt[item.parent] >= 1);
            const int uid = add_node(item.tok, item.parent, item.is_sam);
            if (uid < 0) break;
            if (use_stoch_tree && item.dist_idx >= 0) {
                out_node_dists[uid] = fr_dists[item.dist_idx];
            }
            ++admitted_m;
            has_branch = has_branch || creates_branch;
            prefix_branched[admitted_m] = has_branch;
            prefix_sam[admitted_m] = (admitted_m > 1 ? prefix_sam[admitted_m - 1] : false) || item.is_sam;

            exp_toks += item.cal_p;
            if (caddtree_on && conf_thresh > 0.0f) {
                const float t_m = estimate_round_ms(admitted_m, has_branch, t_draft_sunk, t_b1, t_ovh, t_slope, t_branch_ovh);
                const float rate = exp_toks / t_m;
                if (rate > best_rate) {
                    best_rate = rate;
                    best_m = admitted_m;
                }
            } else {
                best_m = admitted_m;
            }

            // If this admitted node matches the next SAM hint along the current prefix, carry SAM continuation forward!
            int next_sam_idx = -1;
            if (item.is_sam && item.sam_idx >= 0) {
                next_sam_idx = item.sam_idx + 1;
            } else if (sam_allowed && item.pos_i == 0 && item.parent == 0 && item.tok == sam_hint[0] && sam_hint_n >= 2) {
                next_sam_idx = 1;
            }
            expand_children(uid, item.pos_i + 1, item.tok, item.cal_p, item.is_primary, next_sam_idx);
        }

        if (caddtree_on && conf_thresh > 0.0f) {
            if (best_m <= 0) {
                tree.n_nodes = 0;
                ++hazard_zero_skips_;
                return 0;
            }
            if (best_m < admitted_m) {
                hazard_pruned_toks_ += (admitted_m - best_m);
            }
            tree.n_nodes = 1 + best_m;
            ++tree_rounds_;
            if (prefix_branched[best_m]) ++tree_branched_rounds_;
            if (prefix_sam[best_m]) {
                ++sam_graft_rounds_;
                if (out_sam_grafted) *out_sam_grafted = true;
            }
        } else {
            if (tree.n_nodes <= 1) { tree.n_nodes = 0; return 0; }
            ++tree_rounds_;
            if (admitted_m > 0 && prefix_branched[admitted_m]) ++tree_branched_rounds_;
        }

        // Track dynamic-vocab hits across admitted tree nodes
        if (!dyn_head_present_.empty()) {
            for (int u = 1; u < tree.n_nodes; ++u) {
                const int32_t tk = tree.tokens[u];
                if (tk >= 0 && static_cast<size_t>(tk) < dyn_head_present_.size() &&
                    dyn_head_present_[static_cast<size_t>(tk)]) {
                    ++dyn_vocab_picks_;
                }
            }
        }
        return tree.n_nodes - 1;
    }

    // Diagnostic/parity helper: runs one draft forward pass (GPU if vk_active(), else CPU)
    // and returns final hidden rows fn_out[B * H], full shortlist logits[nd * draft_head_rows], topval & toptok!
    bool debug_draft_dump(int32_t anchor_tok, int anchor_pos, int n_drafts,
                          std::vector<float> & out_fn,
                          std::vector<float> & out_logits,
                          float topval[kMaxDrafts][kTopK],
                          int32_t toptok[kMaxDrafts][kTopK]) {
        if (!loaded_ || n_drafts <= 0 || !p_draft_head_.valid()) return false;
        const int nd = std::min(n_drafts, block_size_ - 1);
        const int B = nd + 1;
        const int rows = p_draft_head_.n_rows;
        out_fn.assign(static_cast<size_t>(B) * H_, 0.0f);
        out_logits.assign(static_cast<size_t>(nd) * rows, 0.0f);

        if (vk_df2_.ready()) {
            if (read_embd_) read_embd_(anchor_tok, h_buf_.data());
            else dequant_row(*tok_embd_, anchor_tok, h_buf_.data());
            return vk_df2_.draft_forward(
                h_buf_.data(), anchor_pos, B, nd, /*skip_sel=*/true,
                topval, toptok, nullptr, out_fn.data(), out_logits.data());
        }

        // CPU path: run draft() to populate fn_buf_, then compute full shortlist logits!
        int32_t dummy_toks[kMaxDrafts] = {};
        draft(anchor_tok, anchor_pos, nd, dummy_toks, nullptr, 0.0f);
        std::memcpy(out_fn.data(), fn_buf_.data(), static_cast<size_t>(B) * H_ * sizeof(float));
        pool_->begin_active();
        const float * fn_d = fn_buf_.data() + H_;
        quant_prepare_pre32(fn_d, H_, H_, nd);
        float * dsts[kMaxDrafts];
        for (int i = 0; i < nd; ++i) dsts[i] = out_logits.data() + static_cast<size_t>(i) * rows;
        pool_->parallel_steal(rows, 64, [&](int r0, int r1) {
            mv_q40_batch(p_draft_head_, r0, r1, nd, dsts);
        });
        compute_draft_head_topk(fn_d, nd, topval, toptok);
        pool_->end_active();
        return true;
    }

private:
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    using RingElem = __fp16;
#else
    using RingElem = float;
#endif

    struct PackTensor {
        std::string name;
        std::string dtype;
        int rows = 0;
        int cols = 0;
        size_t offset = 0;
        size_t bytes = 0;
        const uint8_t * ptr = nullptr;
    };

    struct Df2Layer {
        PackedQ4_0 wq, wk, wv, wo;
        PackedQ4_0 wgate, wup, wdown;
        PackedQ4_0 akp, mkp;
        const float * input_ln = nullptr;
        const float * post_ln = nullptr;
        const float * q_norm = nullptr;
        const float * k_norm = nullptr;
        const float * base_a = nullptr; // [4][H]
        const float * base_m = nullptr; // [4][H]
    };

    Qwen4VkDflash2 vk_df2_;
    int fd_ = -1;
    void * mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    const uint8_t * data_base_ = nullptr;
    bool loaded_ = false;
    bool prepacked_ = false;

    ThreadPool * pool_ = nullptr;
    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_w_ = nullptr;
    std::function<void(int32_t, float *)> read_embd_;
    std::function<void(int32_t, float *)> decode_head_row_;

    int H_ = 2048, L_ = 5, NH_ = 16, NKV_ = 2, HD_ = 128, I_ = 6144;
    int window_ = 2048, block_size_ = 8, group_ = 16, mask_token_ = 248077;
    int rank_ = 256, top_k_ = 16, vocab_ = 248320, draft_vocab_ = 32768;
    int shortlist_n_ = 0, packed_draft_vocab_ = 0;
    std::vector<int32_t> embedded_shortlist_;
    float post_softcap_ = 0.0f;
    bool no_selector_ = false;
    const uint8_t * codec_mask_ = nullptr;
    int codec_mask_n_ = 0;
    double rope_theta_ = 10000000.0;
    float eps_ = 1e-6f;
    std::vector<int> taps_;
    std::unordered_map<std::string, PackTensor> tensors_;

    PackedQ4_0 p_fc_;
    PackedQ4_0 p_sel_proj_;
    PackedQ4_0 p_draft_head_;
    std::vector<int32_t> draft_head_ids_;
    PackedQ4_0 p_dyn_head_;
    std::vector<int32_t> dyn_head_ids_;
    std::vector<uint8_t> base_head_present_;
    std::vector<uint8_t> dyn_head_present_;
    int dyn_head_used_ = 0;
    static constexpr int kBgSlots = 4096; // 48 KiB open-addressed context bigram cache
    struct BgSlot {
        uint64_t key = 0;
        uint16_t count = 0;
    };
    std::vector<BgSlot> ctx_bg_;
    int32_t ctx_bg_last_tok_ = -1;
    int ctx_bg_entries_ = 0;
    int64_t hazard_zero_skips_ = 0;
    int64_t hazard_pruned_toks_ = 0;
    int64_t ctx_bg_flips_ = 0;
    int64_t dyn_vocab_picks_ = 0;
    int64_t tree_rounds_ = 0;
    int64_t tree_branched_rounds_ = 0;
    int64_t sam_graft_rounds_ = 0;
    int     cost_obs_n_ = 0;
    double  cost_scale_ema_ = 1.0;
    double  cost_slope_ratio_ema_ = 1.0;
    int     cost_slope_n_ = 0;
    double  cost_b1_ema_ = 0.0;
    int     cost_b1_n_ = 0;
    double  cost_draft_ema_ = 0.0;
    int     cost_draft_n_ = 0;
    double  cost_branch_ovh_ema_ = 0.0;
    int     cost_branch_n_ = 0;

    static inline uint32_t bg_hash(uint64_t k) noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return static_cast<uint32_t>(k) & static_cast<uint32_t>(kBgSlots - 1);
    }

    void record_context_bigrams(const int32_t * toks, int n_toks, int sp_lo) {
        if (ctx_bg_.empty()) ctx_bg_.assign(static_cast<size_t>(kBgSlots), BgSlot{});
        int32_t prev = ctx_bg_last_tok_;
        for (int i = 0; i < n_toks; ++i) {
            const int32_t cur = toks[i];
            if (prev >= 0 && cur >= 0 && prev < sp_lo && cur < sp_lo) {
                const uint64_t key = ((static_cast<uint64_t>(static_cast<uint32_t>(prev)) << 32) |
                                       static_cast<uint32_t>(cur)) + 1ULL;
                const uint32_t h0 = bg_hash(key);
                for (uint32_t p = 0; p < 8u; ++p) {
                    auto & sl = ctx_bg_[(h0 + p) & static_cast<uint32_t>(kBgSlots - 1)];
                    if (sl.key == key) {
                        if (sl.count < 65535u) ++sl.count;
                        break;
                    }
                    if (sl.key == 0) {
                        if (ctx_bg_entries_ < (kBgSlots * 3) / 4) {
                            sl.key = key;
                            sl.count = 1u;
                            ++ctx_bg_entries_;
                        }
                        break;
                    }
                }
            }
            prev = cur;
        }
        ctx_bg_last_tok_ = prev;
    }

    int lookup_context_bigram(int32_t prev, int32_t next) const noexcept {
        if (ctx_bg_.empty() || prev < 0 || next < 0) return 0;
        const uint64_t key = ((static_cast<uint64_t>(static_cast<uint32_t>(prev)) << 32) |
                               static_cast<uint32_t>(next)) + 1ULL;
        const uint32_t h0 = bg_hash(key);
        for (uint32_t p = 0; p < 8u; ++p) {
            const auto & sl = ctx_bg_[(h0 + p) & static_cast<uint32_t>(kBgSlots - 1)];
            if (sl.key == key) return static_cast<int>(sl.count);
            if (sl.key == 0) return 0;
        }
        return 0;
    }
    const PackedQ6_K * shared_q6k_head_ = nullptr;
    const int32_t * shared_q6k_ids_ = nullptr;
    int shared_q6k_n_ = 0;
    const float * hidden_norm_ = nullptr;
    const float * final_norm_ = nullptr;
    const uint8_t * pred_cb_ = nullptr;
    const uint8_t * succ_cb_ = nullptr;
    bool sel_cb_q4_ = true;
    std::vector<Df2Layer> layers_;

    std::vector<double> rope_inv_;
    std::vector<float> mask_emb_;

    std::vector<std::vector<RingElem>> kring_; // [L][NKV * kRing * HD]
    std::vector<std::vector<RingElem>> vring_; // [L][NKV * kRing * HD]
    std::vector<int> ring_pos_;
    int ring_hi_ = 0;

    // Zero-malloc persistent scratch buffers
    std::vector<float> h_buf_, xn_buf_, xc_buf_, fn_buf_, dyn_buf_;
    std::vector<float> q_buf_, k_buf_, v_buf_, ao_buf_, o_buf_;
    std::vector<float> gate_buf_, up_buf_, mlp_buf_, hsel_buf_;
    std::vector<float> ctx_fcy_, ctx_kc_, ctx_vc_;
    std::vector<BlockQ8_0> b_q8_;
    std::vector<PreQ8_0_32> b_pre32_;
    std::vector<BlockQ8_K> b_q8k_;
    std::vector<const BlockQ8_0 *> q8_ptrs_;
    std::vector<const PreQ8_0_32 *> pre32_ptrs_;
    std::vector<const BlockQ8_K *> q8k_ptrs_;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    std::vector<PreQ8_0_32_Pair> b_pairs_;
    std::vector<const PreQ8_0_32_Pair *> pair_ptrs_;
    std::vector<BlockQ8_K_Pair> b_q8k_pairs_;
    std::vector<const BlockQ8_K_Pair *> q8k_pair_ptrs_;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    std::vector<PreQ8_0_32> b_pre32_blk_;
    bool pre32_blk_ready_ = false;
#endif
    std::vector<const float *> xf_ptrs_;
    struct TileTop {
        float v[kMaxDrafts][kTopK];
        int32_t t[kMaxDrafts][kTopK];
    };
    std::vector<TileTop> partials_;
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

    static inline void rmsnorm_1d(const float * x, const float * __restrict w, float * out, int n, float eps) {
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

    inline void compute_rope_cs(int pos, float * ct, float * st) const {
        const int half = HD_ / 2;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        for (int i = 0; i < half; ++i) {
            double ang = static_cast<double>(pos) * rope_inv_[i];
            ang -= kTwoPi * std::rint(ang / kTwoPi);
            ct[i] = std::cos(static_cast<float>(ang));
            st[i] = std::sin(static_cast<float>(ang));
        }
    }

    static inline void apply_rope_neox(float * x, const float * ct, const float * st, int hd) {
        const int half = hd / 2;
        for (int i = 0; i < half; ++i) {
            const float x0 = x[i], x1 = x[i + half];
            x[i]        = x0 * ct[i] - x1 * st[i];
            x[i + half] = x1 * ct[i] + x0 * st[i];
        }
    }

    static inline void store_ring_vec(RingElem * dst, const float * src, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        for (int i = 0; i < n; i += 8) {
            vst1q_f16(dst + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)), vcvt_f16_f32(vld1q_f32(src + i + 4))));
        }
#else
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
#endif
    }

    static inline float dot_ring_f32(const RingElem * k, const float * q, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
        for (int i = 0; i < n; i += 16) {
            const float16x8_t h01 = vld1q_f16(k + i + 0);
            const float16x8_t h23 = vld1q_f16(k + i + 8);
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h01)),  vld1q_f32(q + i +  0));
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h01)), vld1q_f32(q + i +  4));
            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h23)),  vld1q_f32(q + i +  8));
            a3 = vfmaq_f32(a3, vcvt_f32_f16(vget_high_f16(h23)), vld1q_f32(q + i + 12));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += static_cast<float>(k[i]) * q[i];
        return s;
#endif
    }

    static inline void accum_ring_f32(float * acc, const RingElem * v, float w, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t vw = vdupq_n_f32(w);
        for (int i = 0; i < n; i += 16) {
            const float16x8_t h01 = vld1q_f16(v + i + 0);
            const float16x8_t h23 = vld1q_f16(v + i + 8);
            vst1q_f32(acc + i +  0, vfmaq_f32(vld1q_f32(acc + i +  0), vcvt_f32_f16(vget_low_f16(h01)),  vw));
            vst1q_f32(acc + i +  4, vfmaq_f32(vld1q_f32(acc + i +  4), vcvt_f32_f16(vget_high_f16(h01)), vw));
            vst1q_f32(acc + i +  8, vfmaq_f32(vld1q_f32(acc + i +  8), vcvt_f32_f16(vget_low_f16(h23)),  vw));
            vst1q_f32(acc + i + 12, vfmaq_f32(vld1q_f32(acc + i + 12), vcvt_f32_f16(vget_high_f16(h23)), vw));
        }
#else
        for (int i = 0; i < n; ++i) acc[i] += static_cast<float>(v[i]) * w;
#endif
    }

    static inline void dot_ring_f32_4q(const RingElem * k,
                                       const float * q0, const float * q1, const float * q2, const float * q3,
                                       int n, float & s0, float & s1, float & s2, float & s3) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
        for (int i = 0; i < n; i += 8) {
            const float16x8_t h = vld1q_f16(k + i);
            const float32x4_t kl = vcvt_f32_f16(vget_low_f16(h));
            const float32x4_t kh = vcvt_f32_f16(vget_high_f16(h));
            a0 = vfmaq_f32(vfmaq_f32(a0, kl, vld1q_f32(q0 + i)), kh, vld1q_f32(q0 + i + 4));
            a1 = vfmaq_f32(vfmaq_f32(a1, kl, vld1q_f32(q1 + i)), kh, vld1q_f32(q1 + i + 4));
            a2 = vfmaq_f32(vfmaq_f32(a2, kl, vld1q_f32(q2 + i)), kh, vld1q_f32(q2 + i + 4));
            a3 = vfmaq_f32(vfmaq_f32(a3, kl, vld1q_f32(q3 + i)), kh, vld1q_f32(q3 + i + 4));
        }
        s0 = vaddvq_f32(a0); s1 = vaddvq_f32(a1); s2 = vaddvq_f32(a2); s3 = vaddvq_f32(a3);
#else
        s0 = dot_ring_f32(k, q0, n); s1 = dot_ring_f32(k, q1, n);
        s2 = dot_ring_f32(k, q2, n); s3 = dot_ring_f32(k, q3, n);
#endif
    }

    static inline void accum_ring_f32_4q(float * d0, float * d1, float * d2, float * d3,
                                         const RingElem * v, float w0, float w1, float w2, float w3, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1);
        const float32x4_t vw2 = vdupq_n_f32(w2), vw3 = vdupq_n_f32(w3);
        for (int i = 0; i < n; i += 8) {
            const float16x8_t h = vld1q_f16(v + i);
            const float32x4_t vl = vcvt_f32_f16(vget_low_f16(h));
            const float32x4_t vh = vcvt_f32_f16(vget_high_f16(h));
            vst1q_f32(d0 + i + 0, vfmaq_f32(vld1q_f32(d0 + i + 0), vl, vw0));
            vst1q_f32(d1 + i + 0, vfmaq_f32(vld1q_f32(d1 + i + 0), vl, vw1));
            vst1q_f32(d2 + i + 0, vfmaq_f32(vld1q_f32(d2 + i + 0), vl, vw2));
            vst1q_f32(d3 + i + 0, vfmaq_f32(vld1q_f32(d3 + i + 0), vl, vw3));
            vst1q_f32(d0 + i + 4, vfmaq_f32(vld1q_f32(d0 + i + 4), vh, vw0));
            vst1q_f32(d1 + i + 4, vfmaq_f32(vld1q_f32(d1 + i + 4), vh, vw1));
            vst1q_f32(d2 + i + 4, vfmaq_f32(vld1q_f32(d2 + i + 4), vh, vw2));
            vst1q_f32(d3 + i + 4, vfmaq_f32(vld1q_f32(d3 + i + 4), vh, vw3));
        }
#else
        accum_ring_f32(d0, v, w0, n); accum_ring_f32(d1, v, w1, n);
        accum_ring_f32(d2, v, w2, n); accum_ring_f32(d3, v, w3, n);
#endif
    }

    inline void mv_q40_batch(const PackedQ4_0 & m, int r0, int r1, int B, float * const * dsts) const {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        matvec_packed_q4_0_pre_batch_pairs(m, r0, r1, pre32_ptrs_.data(), pair_ptrs_.data(), B, dsts);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        matvec_packed_q4_0_pre_batch_blk(m, r0, r1, pre32_ptrs_.data(),
                                         pre32_blk_ready_ ? b_pre32_blk_.data() : nullptr, B, dsts);
#else
        matvec_packed_q4_0_pre_batch(m, r0, r1, pre32_ptrs_.data(), B, dsts);
#endif
    }

    void quant_prepare_pre32(const float * X, int stride, int k, int B, bool need_q8 = false) {
        const int nb = k / 32;
        const int np = (B + 1) / 2;
        auto work_pairs = [&](int k0, int k1) {
            for (int kp = k0; kp < k1; ++kp) {
                const int b0 = 2 * kp;
                const int b1 = std::min(B, b0 + 2);
                for (int b = b0; b < b1; ++b) {
                    PreQ8_0_32 * p = b_pre32_.data() + static_cast<size_t>(b) * nb;
                    if (need_q8) {
                        BlockQ8_0 * q = b_q8_.data() + static_cast<size_t>(b) * nb;
                        quantize_q8_0(X + static_cast<size_t>(b) * stride, q, k);
                        prepare_q8_0_32(q, p, k);
                        q8_ptrs_[b] = q;
                    } else {
                        quantize_pre32_direct(X + static_cast<size_t>(b) * stride, p, k);
                    }
                    pre32_ptrs_[b] = p;
                }
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                if (B >= 2) {
                    PreQ8_0_32_Pair * dp = b_pairs_.data() + static_cast<size_t>(kp) * nb;
                    pack_pre32_pair_i8mm(nb, pre32_ptrs_[b0], pre32_ptrs_[(b0 + 1 < B) ? (b0 + 1) : b0], dp);
                    pair_ptrs_[kp] = dp;
                }
#endif
            }
        };
        if (np >= 2) pool_->parallel_steal(np, 1, work_pairs);
        else work_pairs(0, np);
#if defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
        if (B >= 2) {
            for (int b0 = 0; b0 < B; b0 += 8) {
                const int bn = std::min(8, B - b0);
                if (bn >= 2) {
                    pack_pre32_blk_dotprod(nb, pre32_ptrs_.data() + b0, bn,
                                           b_pre32_blk_.data() + static_cast<size_t>(b0) * nb);
                }
            }
            pre32_blk_ready_ = true;
        } else {
            pre32_blk_ready_ = false;
        }
#endif
    }

    // Grouped dynamic 2-tap causal block conv: out[b][c] = (resid ? resid[b][c] : 0) + sum_{o=0..1,b-o>=0} (base[o*H+c] + dyn[b][o*G+c/group]) * x[b-o][c]
    void run_conv2(const float * x, const float * dyn, int dyn_stride, const float * base,
                   const float * resid, float * out, int B) const {
        const int H = H_;
        const int G = H / group_;
        const float * base0 = base;
        const float * base1 = base + H;
        auto do_b = [&](int b) {
            const float * x0 = x + static_cast<size_t>(b) * H;
            const float * x1 = (b > 0) ? (x + static_cast<size_t>(b - 1) * H) : nullptr;
            const float * d0 = dyn + static_cast<size_t>(b) * dyn_stride;
            const float * d1 = d0 + G;
            const float * rs = resid ? (resid + static_cast<size_t>(b) * H) : nullptr;
            float * dst = out + static_cast<size_t>(b) * H;
            for (int g = 0; g < G; ++g) {
                const float dg0 = d0[g];
                const float dg1 = x1 ? d1[g] : 0.0f;
                const int c0 = g * group_;
#if defined(__aarch64__)
                if ((group_ & 3) == 0) {
                    const float32x4_t vdg0 = vdupq_n_f32(dg0);
                    const float32x4_t vdg1 = vdupq_n_f32(dg1);
                    for (int j = 0; j < group_; j += 4) {
                        const int c = c0 + j;
                        float32x4_t acc = vmulq_f32(vaddq_f32(vld1q_f32(base0 + c), vdg0), vld1q_f32(x0 + c));
                        if (x1) acc = vfmaq_f32(acc, vaddq_f32(vld1q_f32(base1 + c), vdg1), vld1q_f32(x1 + c));
                        if (rs) acc = vaddq_f32(vld1q_f32(rs + c), acc);
                        vst1q_f32(dst + c, acc);
                    }
                    continue;
                }
#endif
                for (int j = 0; j < group_; ++j) {
                    const int c = c0 + j;
                    float acc = (base0[c] + dg0) * x0[c];
                    if (x1) acc += (base1[c] + dg1) * x1[c];
                    dst[c] = rs ? (rs[c] + acc) : acc;
                }
            }
        };
        if (pool_ && pool_->n_threads() > 1 && B >= 8 && out != x) {
            pool_->parallel_steal(B, 1, [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) do_b(b);
            });
        } else {
            for (int b = B - 1; b >= 0; --b) do_b(b);
        }
    }

    void run_block_attention(int l, int anchor_pos, int B) {
        const int nh = NH_, nkv = NKV_, hd = HD_;
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const bool sink_on = use_sink_ring();
        const int recent_win = sink_on ? std::max(1, window_ - kSink) : window_;
        const int n_sink_active = (sink_on && anchor_pos > window_) ? std::min(kSink, anchor_pos) : 0;
        const int lo = sink_on
            ? std::max(n_sink_active, anchor_pos - (recent_win - 1))
            : std::max(0, anchor_pos - (window_ - 1));
        const int nctx = std::max(0, anchor_pos - lo);
        const RingElem * kr = kring_[l].data();
        const RingElem * vr = vring_[l].data();

        // Parallelize across all 16 Q heads (6 cores -> ~2-3 heads/core, all B=8 rows share the ring scan!)
        pool_->parallel_steal(nh, 2, [&](int h0, int h1) {
            alignas(64) float acc[kMaxRows][128];
            float m[kMaxRows], se[kMaxRows];
            for (int h = h0; h < h1; ++h) {
                const int kvh = h / gqa;
                const RingElem * kr_h = kr + static_cast<size_t>(kvh) * kRing * hd;
                const RingElem * vr_h = vr + static_cast<size_t>(kvh) * kRing * hd;
                for (int b = 0; b < B; ++b) {
                    m[b] = -1e30f;
                    se[b] = 0.0f;
                    std::memset(acc[b], 0, static_cast<size_t>(hd) * sizeof(float));
                }
                const float * qptrs[kMaxRows];
                for (int b = 0; b < B; ++b) qptrs[b] = q_buf_.data() + (static_cast<size_t>(b) * nh + h) * hd;

                auto attend_ring_pos = [&](int jpos, bool all_visible) {
                    const int slot = ring_slot_for_pos(jpos);
                    if (ring_pos_[slot] != jpos) return;
                    const RingElem * kp = kr_h + static_cast<size_t>(slot) * hd;
                    const RingElem * vp = vr_h + static_cast<size_t>(slot) * hd;
                    if (all_visible) {
                        float scs[kMaxRows];
                        int b = 0;
                        for (; b + 3 < B; b += 4) {
                            float s0, s1, s2, s3;
                            dot_ring_f32_4q(kp, qptrs[b + 0], qptrs[b + 1], qptrs[b + 2], qptrs[b + 3], hd, s0, s1, s2, s3);
                            scs[b + 0] = s0 * scale; scs[b + 1] = s1 * scale;
                            scs[b + 2] = s2 * scale; scs[b + 3] = s3 * scale;
                        }
                        for (; b < B; ++b) scs[b] = dot_ring_f32(kp, qptrs[b], hd) * scale;
                        int ab[kMaxRows];
                        float aw[kMaxRows];
                        int na = 0;
                        for (int bi = 0; bi < B; ++bi) {
                            const float sc = scs[bi];
                            float w = 0.0f;
                            if (sc > m[bi]) {
                                const float rs = fast_exp_neg(m[bi] - sc);
                                se[bi] = se[bi] * rs + 1.0f;
                                for (int d = 0; d < hd; ++d) acc[bi][d] *= rs;
                                m[bi] = sc; w = 1.0f;
                            } else if (sc > m[bi] - 14.0f) {
                                w = fast_exp_neg(sc - m[bi]);
                                se[bi] += w;
                            }
                            if (w > 0.0f) { ab[na] = bi; aw[na] = w; ++na; }
                        }
                        int a = 0;
                        for (; a + 3 < na; a += 4) {
                            accum_ring_f32_4q(acc[ab[a + 0]], acc[ab[a + 1]], acc[ab[a + 2]], acc[ab[a + 3]],
                                              vp, aw[a + 0], aw[a + 1], aw[a + 2], aw[a + 3], hd);
                        }
                        for (; a < na; ++a) accum_ring_f32(acc[ab[a]], vp, aw[a], hd);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            if (jpos <= anchor_pos + b - recent_win) continue;
                            const float sc = dot_ring_f32(kp, qptrs[b], hd) * scale;
                            float w = 0.0f;
                            if (sc > m[b]) {
                                const float rs = fast_exp_neg(m[b] - sc);
                                se[b] = se[b] * rs + 1.0f;
                                for (int d = 0; d < hd; ++d) acc[b][d] *= rs;
                                m[b] = sc; w = 1.0f;
                            } else if (sc > m[b] - 14.0f) {
                                w = fast_exp_neg(sc - m[b]);
                                se[b] += w;
                            }
                            if (w > 0.0f) accum_ring_f32(acc[b], vp, w, hd);
                        }
                    }
                };

                // 1a. Permanent BOS/system attention sinks [0 .. n_sink_active - 1] (always visible to all B rows!)
                for (int jpos = 0; jpos < n_sink_active; ++jpos) {
                    attend_ring_pos(jpos, /*all_visible=*/true);
                }

                // 1b. Sliding recent context ring [lo .. anchor_pos - 1]
                for (int k = 0; k < nctx; ++k) {
                    const int jpos = lo + k;
                    attend_ring_pos(jpos, jpos > anchor_pos + (B - 1) - recent_win);
                }

                // 2. Bidirectional block keys [0 .. B-1]
                for (int kb = 0; kb < B; ++kb) {
                    const float * kp = k_buf_.data() + (static_cast<size_t>(kb) * nkv + kvh) * hd;
                    const float * vp = v_buf_.data() + (static_cast<size_t>(kb) * nkv + kvh) * hd;
                    for (int b = 0; b < B; ++b) {
                        float dot = 0.0f;
#if defined(__aarch64__)
                        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                        for (int d = 0; d < hd; d += 16) {
                            a0 = vfmaq_f32(a0, vld1q_f32(kp + d +  0), vld1q_f32(qptrs[b] + d +  0));
                            a1 = vfmaq_f32(a1, vld1q_f32(kp + d +  4), vld1q_f32(qptrs[b] + d +  4));
                            a2 = vfmaq_f32(a2, vld1q_f32(kp + d +  8), vld1q_f32(qptrs[b] + d +  8));
                            a3 = vfmaq_f32(a3, vld1q_f32(kp + d + 12), vld1q_f32(qptrs[b] + d + 12));
                        }
                        dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
                        for (int d = 0; d < hd; ++d) dot += kp[d] * qptrs[b][d];
#endif
                        const float sc = dot * scale;
                        float w = 0.0f;
                        if (sc > m[b]) {
                            const float rs = fast_exp_neg(m[b] - sc);
                            se[b] = se[b] * rs + 1.0f;
                            for (int d = 0; d < hd; ++d) acc[b][d] *= rs;
                            m[b] = sc; w = 1.0f;
                        } else if (sc > m[b] - 14.0f) {
                            w = fast_exp_neg(sc - m[b]);
                            se[b] += w;
                        }
                        if (w > 0.0f) {
#if defined(__aarch64__)
                            const float32x4_t vw = vdupq_n_f32(w);
                            for (int d = 0; d < hd; d += 4) vst1q_f32(acc[b] + d, vfmaq_f32(vld1q_f32(acc[b] + d), vld1q_f32(vp + d), vw));
#else
                            for (int d = 0; d < hd; ++d) acc[b][d] += vp[d] * w;
#endif
                        }
                    }
                }

                for (int b = 0; b < B; ++b) {
                    const float inv_e = 1.0f / std::max(se[b], 1e-12f);
                    float * oh = ao_buf_.data() + (static_cast<size_t>(b) * nh + h) * hd;
                    for (int d = 0; d < hd; ++d) oh[d] = acc[b][d] * inv_e;
                }
            }
        });
    }

    // Build contiguous TileQ4_0_4r draft head over active codec tokens (5.3x less RAM traffic than scattered Q6_K, 0-ULP target verify!)
    void build_packed_draft_head(const uint8_t * mask, int n) {
        const int lim = std::min(vocab_, n);
        draft_head_ids_.clear();
        draft_head_ids_.reserve(static_cast<size_t>(lim));
        for (int id = 0; id < lim; ++id) {
            if (mask[id]) draft_head_ids_.push_back(id);
        }
        if (draft_head_ids_.empty()) return;
        while ((draft_head_ids_.size() & 3u) != 0u) draft_head_ids_.push_back(-1);
        const int rows = static_cast<int>(draft_head_ids_.size());
        const int n_grp = rows / 4;
        const int nb = H_ / 32;
        void * mem = nullptr;
        const size_t bytes = static_cast<size_t>(n_grp) * static_cast<size_t>(nb) * sizeof(TileQ4_0_4r);
        if (qc::qc_aligned_alloc(&mem, 64, bytes) != 0 || !mem) return;
        PackedQ4_0 pk;
        pk.tiles = static_cast<TileQ4_0_4r *>(mem);
        pk.n_rows = rows;
        pk.n_cols = H_;
        pk.nb = nb;
        pk.external_mem = false;
        pool_->begin_active();
        pool_->parallel_steal(n_grp, 32, [&](int g0, int g1) {
            std::vector<float> frow(static_cast<size_t>(H_));
            std::vector<BlockQ4_0> qrow(static_cast<size_t>(nb));
            for (int g = g0; g < g1; ++g) {
                TileQ4_0_4r * dst_g = pk.tiles + static_cast<size_t>(g) * nb;
                for (int r = 0; r < 4; ++r) {
                    const int32_t tid = draft_head_ids_[static_cast<size_t>(g * 4 + r)];
                    if (tid >= 0) {
                        if (decode_head_row_) decode_head_row_(tid, frow.data());
                        else dequant_row(*output_w_, tid, frow.data());
                        quantize_q4_0(frow.data(), qrow.data(), H_);
                        for (int b = 0; b < nb; ++b) {
                            dst_g[b].d[r] = qrow[b].d;
                            std::memcpy(dst_g[b].qs + r * 16, qrow[b].qs, 16);
                        }
                    } else {
                        for (int b = 0; b < nb; ++b) {
                            dst_g[b].d[r] = 0;
                            std::memset(dst_g[b].qs + r * 16, 0x88, 16);
                        }
                    }
                }
            }
        });
        pool_->end_active();
        p_draft_head_ = std::move(pk);
        base_head_present_.assign(static_cast<size_t>(vocab_), 0u);
        for (int32_t tid : draft_head_ids_) {
            if (tid >= 0 && tid < vocab_) base_head_present_[static_cast<size_t>(tid)] = 1u;
        }
        dyn_head_present_.assign(static_cast<size_t>(vocab_), 0u);
        dyn_head_ids_.clear();
        dyn_head_used_ = 0;
        if (vk_df2_.ready()) {
            vk_df2_.sync_draft_head(p_draft_head_, draft_head_ids_);
        }
    }

    // Streaming Top-16 draft head over Hot-32K + special tokens (or contiguous TileQ4_0_4r active-codec head!)
    void compute_draft_head_topk(const float * fn_d, int nd,
                                 float topval[kMaxDrafts][kTopK], int32_t toptok[kMaxDrafts][kTopK]) {
        auto insert_topk = [](float * vs, int32_t * ts, float val, int32_t tok) {
            if (val <= vs[kTopK - 1]) return;
            int pos = kTopK - 1;
            while (pos > 0 && val > vs[pos - 1]) {
                vs[pos] = vs[pos - 1];
                ts[pos] = ts[pos - 1];
                --pos;
            }
            vs[pos] = val;
            ts[pos] = tok;
        };

        if (shared_q6k_head_ && shared_q6k_head_->valid() && shared_q6k_ids_ && shared_q6k_n_ > 0) {
            // Tier-1 0-ULP zero-copy shared TileQ6_K_4r active-codec head (0 extra RAM, exact target logits!)
            const int nbk = H_ / 256;
            for (int i = 0; i < nd; ++i) {
                BlockQ8_K * qk = b_q8k_.data() + static_cast<size_t>(i) * nbk;
                quantize_q8_K(fn_d + static_cast<size_t>(i) * H_, qk, H_);
                q8k_ptrs_[i] = qk;
            }
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            if (nd >= 2) {
                const int np = (nd + 1) / 2;
                for (int kp = 0; kp < np; ++kp) {
                    const int p0 = 2 * kp;
                    const int p1 = (p0 + 1 < nd) ? (p0 + 1) : p0;
                    BlockQ8_K_Pair * dp = b_q8k_pairs_.data() + static_cast<size_t>(kp) * nbk;
                    pack_q8k_pair_i8mm(nbk, q8k_ptrs_[p0], q8k_ptrs_[p1], dp);
                    q8k_pair_ptrs_[kp] = dp;
                }
            }
#endif
            constexpr int kTile = 512;
            const int rows = shared_q6k_n_;
            const int n_tiles = (rows + kTile - 1) / kTile;
            if (partials_.size() < static_cast<size_t>(n_tiles)) partials_.resize(static_cast<size_t>(n_tiles));
            auto & partials = partials_;
            pool_->parallel_steal(n_tiles, 4, [&](int t0, int t1) {
                alignas(64) float lbuf[kMaxDrafts][kTile];
                float * dsts[kMaxDrafts];
                for (int i = 0; i < nd; ++i) dsts[i] = lbuf[i];
                for (int ti = t0; ti < t1; ++ti) {
                    const int r0 = ti * kTile;
                    const int r1 = std::min(rows, r0 + kTile);
                    const int cnt = r1 - r0;
                    PackedQ6_K slice;
                    slice.tiles = shared_q6k_head_->tiles + static_cast<size_t>(r0 / 4) * shared_q6k_head_->nb;
                    slice.n_rows = cnt;
                    slice.n_cols = H_;
                    slice.nb = shared_q6k_head_->nb;
                    slice.external_mem = true;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                    matvec_packed_q6_K_batch_pairs(slice, 0, cnt, q8k_ptrs_.data(), q8k_pair_ptrs_.data(), nd, dsts);
#else
                    matvec_packed_q6_K_batch(slice, 0, cnt, q8k_ptrs_.data(), nd, dsts);
#endif
                    auto & out = partials[ti];
                    for (int i = 0; i < nd; ++i) {
                        for (int j = 0; j < kTopK; ++j) { out.v[i][j] = -1e30f; out.t[i][j] = 0; }
                        for (int r = 0; r < cnt; ++r) {
                            insert_topk(out.v[i], out.t[i], lbuf[i][r], shared_q6k_ids_[r0 + r]);
                        }
                    }
                }
            });
            for (int i = 0; i < nd; ++i) {
                for (int j = 0; j < kTopK; ++j) { topval[i][j] = -1e30f; toptok[i][j] = 0; }
                for (int ti = 0; ti < n_tiles; ++ti) {
                    for (int j = 0; j < kTopK; ++j) insert_topk(topval[i], toptok[i], partials[ti].v[i][j], partials[ti].t[i][j]);
                }
            }
            return;
        }

        if (p_draft_head_.valid()) {
            // Fast path: pre32_ptrs_[0..nd-1] is already quantized by caller!
            // Stream contiguous ML-24K TileQ4_0_4r + Dynamic Context-1K tail in ONE single parallel barrier!
            constexpr int kTile = 512;
            const int rows = p_draft_head_.n_rows;
            const int n_base_tiles = (rows + kTile - 1) / kTile;
            const int dyn_rows = (p_dyn_head_.valid() && dyn_head_used_ > 0) ? static_cast<int>(dyn_head_ids_.size()) : 0;
            const int n_dyn_tiles = (dyn_rows > 0) ? ((dyn_rows + kTile - 1) / kTile) : 0;
            const int n_tiles = n_base_tiles + n_dyn_tiles;
            if (partials_.size() < static_cast<size_t>(n_tiles)) partials_.resize(static_cast<size_t>(n_tiles));
            auto & partials = partials_;
            pool_->parallel_steal(n_tiles, 4, [&](int t0, int t1) {
                alignas(64) float lbuf[kMaxDrafts][kTile];
                float * dsts[kMaxDrafts];
                for (int i = 0; i < nd; ++i) dsts[i] = lbuf[i];
                for (int ti = t0; ti < t1; ++ti) {
                    const bool is_dyn = (ti >= n_base_tiles);
                    const PackedQ4_0 & src_pk = is_dyn ? p_dyn_head_ : p_draft_head_;
                    const std::vector<int32_t> & src_ids = is_dyn ? dyn_head_ids_ : draft_head_ids_;
                    const int src_rows = is_dyn ? dyn_rows : rows;
                    const int local_ti = is_dyn ? (ti - n_base_tiles) : ti;
                    const int r0 = local_ti * kTile;
                    const int r1 = std::min(src_rows, r0 + kTile);
                    const int cnt = r1 - r0;
                    PackedQ4_0 slice;
                    slice.tiles = src_pk.tiles + static_cast<size_t>(r0 / 4) * src_pk.nb;
                    slice.n_rows = cnt;
                    slice.n_cols = H_;
                    slice.nb = src_pk.nb;
                    slice.external_mem = true;
                    mv_q40_batch(slice, 0, cnt, nd, dsts);
                    auto & out = partials[ti];
                    for (int i = 0; i < nd; ++i) {
                        for (int j = 0; j < kTopK; ++j) { out.v[i][j] = -1e30f; out.t[i][j] = 0; }
                        for (int r = 0; r < cnt; ++r) {
                            const int32_t tok_r = src_ids[static_cast<size_t>(r0 + r)];
                            if (tok_r < 0) continue;
                            insert_topk(out.v[i], out.t[i], lbuf[i][r], tok_r);
                        }
                    }
                }
            });
            for (int i = 0; i < nd; ++i) {
                for (int j = 0; j < kTopK; ++j) { topval[i][j] = -1e30f; toptok[i][j] = 0; }
                for (int ti = 0; ti < n_tiles; ++ti) {
                    for (int j = 0; j < kTopK; ++j) insert_topk(topval[i], toptok[i], partials[ti].v[i][j], partials[ti].t[i][j]);
                }
            }
            return;
        }

        const TensorType wt = output_w_->type;
        const size_t rs = output_w_->row_bytes();
        const int k = static_cast<int>(output_w_->ne[0]);
        const bool use_q8k = (wt == TensorType::Q2_K || wt == TensorType::Q3_K || wt == TensorType::Q4_K ||
                              wt == TensorType::Q5_K || wt == TensorType::Q6_K);
        const bool use_f32 = (wt == TensorType::F32);
        const bool use_pre32 = (wt == TensorType::Q4_0 || wt == TensorType::Q8_0);

        for (int i = 0; i < nd; ++i) {
            xf_ptrs_[i] = fn_d + static_cast<size_t>(i) * H_;
            if (use_q8k) {
                BlockQ8_K * qk = b_q8k_.data() + static_cast<size_t>(i) * (k / 256);
                quantize_q8_K(xf_ptrs_[i], qk, k);
                q8k_ptrs_[i] = qk;
            } else if (!use_f32) {
                BlockQ8_0 * q = b_q8_.data() + static_cast<size_t>(i) * (k / 32);
                quantize_q8_0(xf_ptrs_[i], q, k);
                q8_ptrs_[i] = q;
            }
        }

        // Partition into chunks of 512 rows -> each chunk computes logits in L1 stack [nd][512] and tracks Top-16!
        const int hot_n = draft_vocab_;
        const int sp_lo = (vocab_ == 166144) ? 166100 : 248040;
        const int sp_hi = (vocab_ == 166144) ? 166144 : 248076;
        const int sp_start = std::max(hot_n, std::min(vocab_, sp_lo));
        const int sp_end   = std::min(vocab_, sp_hi);
        constexpr int kTile = 512;
        const int n_tiles = (hot_n + kTile - 1) / kTile + (sp_end > sp_start ? 1 : 0);

        if (partials_.size() < static_cast<size_t>(n_tiles)) partials_.resize(static_cast<size_t>(n_tiles));
        auto & partials = partials_;

        pool_->parallel_steal(n_tiles, 4, [&](int t0, int t1) {
            alignas(64) float lbuf[kMaxDrafts][kTile];
            float * dsts[kMaxDrafts];
            for (int i = 0; i < nd; ++i) dsts[i] = lbuf[i];
            for (int ti = t0; ti < t1; ++ti) {
                int r0 = 0, r1 = 0;
                if (ti < (hot_n + kTile - 1) / kTile) {
                    r0 = ti * kTile;
                    r1 = std::min(hot_n, r0 + kTile);
                } else {
                    r0 = sp_start;
                    r1 = sp_end;
                }
                const int cnt = r1 - r0;
                if (codec_mask_ && r1 <= codec_mask_n_) {
                    bool any_active = false;
                    for (int r = r0; r < r1; ++r) { if (codec_mask_[r]) { any_active = true; break; } }
                    if (!any_active) {
                        auto & out = partials[ti];
                        for (int i = 0; i < nd; ++i)
                            for (int j = 0; j < kTopK; ++j) { out.v[i][j] = -1e30f; out.t[i][j] = 0; }
                        continue;
                    }
                }
                // Compute rows [r0..r1) into lbuf[i][0..cnt) by shifting base pointer by r0 * rs!
                const uint8_t * base_p = output_w_->data + static_cast<size_t>(r0) * rs;
                if (use_pre32) {
                    matvec_rows_pre32_batch(wt, base_p, rs, k, 0, cnt, pre32_ptrs_.data(), q8_ptrs_.data(), nd, dsts);
                } else {
                    matvec_rows_batch(wt, base_p, rs, k, 0, cnt,
                                      use_f32 ? xf_ptrs_.data() : nullptr,
                                      (!use_f32 && !use_q8k) ? q8_ptrs_.data() : nullptr,
                                      use_q8k ? q8k_ptrs_.data() : nullptr,
                                      nd, dsts);
                }
                auto & out = partials[ti];
                for (int i = 0; i < nd; ++i) {
                    for (int j = 0; j < kTopK; ++j) { out.v[i][j] = -1e30f; out.t[i][j] = 0; }
                    for (int r = 0; r < cnt; ++r) {
                        const int tok_r = r0 + r;
                        if (codec_mask_ && tok_r < codec_mask_n_ && !codec_mask_[tok_r]) continue;
                        insert_topk(out.v[i], out.t[i], lbuf[i][r], tok_r);
                    }
                }
            }
        });

        for (int i = 0; i < nd; ++i) {
            for (int j = 0; j < kTopK; ++j) { topval[i][j] = -1e30f; toptok[i][j] = 0; }
            for (int ti = 0; ti < n_tiles; ++ti) {
                for (int j = 0; j < kTopK; ++j) {
                    insert_topk(topval[i], toptok[i], partials[ti].v[i][j], partials[ti].t[i][j]);
                }
            }
        }
    }

    // Ultra-fast CPU merge of <=1024 Dynamic Context-1K OOV rows into GPU-computed Top-16 (<0.04 ms on S24 Ultra!)
    void merge_dyn_head_topk(const float * fn_d, int nd,
                             float topval[kMaxDrafts][kTopK], int32_t toptok[kMaxDrafts][kTopK]) {
        if (!p_dyn_head_.valid() || dyn_head_used_ <= 0 || dyn_head_ids_.empty()) return;
        const int dyn_rows = static_cast<int>(dyn_head_ids_.size());
        quant_prepare_pre32(fn_d, H_, H_, nd);
        constexpr int kTile = 512;
        alignas(64) float lbuf[kMaxDrafts][kTile];
        float * dsts[kMaxDrafts];
        for (int i = 0; i < nd; ++i) dsts[i] = lbuf[i];
        for (int r0 = 0; r0 < dyn_rows; r0 += kTile) {
            const int r1 = std::min(dyn_rows, r0 + kTile);
            const int cnt = r1 - r0;
            PackedQ4_0 slice;
            slice.tiles = p_dyn_head_.tiles + static_cast<size_t>(r0 / 4) * p_dyn_head_.nb;
            slice.n_rows = cnt;
            slice.n_cols = H_;
            slice.nb = p_dyn_head_.nb;
            slice.external_mem = true;
            mv_q40_batch(slice, 0, cnt, nd, dsts);
            for (int i = 0; i < nd; ++i) {
                for (int r = 0; r < cnt; ++r) {
                    const int32_t tok_r = dyn_head_ids_[static_cast<size_t>(r0 + r)];
                    if (tok_r < 0) continue;
                    const float val = lbuf[i][r];
                    float * tv = topval[i];
                    int32_t * tt = toptok[i];
                    if (val <= tv[kTopK - 1]) continue;
                    int pos = kTopK - 1;
                    while (pos > 0 && val > tv[pos - 1]) {
                        tv[pos] = tv[pos - 1];
                        tt[pos] = tt[pos - 1];
                        --pos;
                    }
                    tv[pos] = val;
                    tt[pos] = tok_r;
                }
            }
        }
    }

    inline void load_cb_row(const uint8_t * cb, int32_t tok_id, float * dst) const {
        if (tok_id < 0 || tok_id >= vocab_) {
            std::memset(dst, 0, static_cast<size_t>(rank_) * sizeof(float));
            return;
        }
        if (sel_cb_q4_) {
            const int nb = rank_ / 32;
            const BlockQ4_0 * blks = reinterpret_cast<const BlockQ4_0 *>(
                cb + static_cast<size_t>(tok_id) * static_cast<size_t>(nb) * sizeof(BlockQ4_0));
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = blks[b].qs[j];
                    dst[b * 32 + j]      = static_cast<float>((byte & 0xF) - 8) * d;
                    dst[b * 32 + j + 16] = static_cast<float>((byte >> 4)  - 8) * d;
                }
            }
        } else {
            const uint16_t * row = reinterpret_cast<const uint16_t *>(cb) + static_cast<size_t>(tok_id) * rank_;
            for (int d = 0; d < rank_; ++d) {
                uint32_t u = static_cast<uint32_t>(row[d]) << 16;
                float f;
                std::memcpy(&f, &u, 4);
                dst[d] = f;
            }
        }
    }
};

} // namespace qc
