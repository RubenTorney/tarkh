// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
// Tarkh v2.1 Sprint-3B GPU-Resident Vulkan 1.2 DFlash-2 Parallel Block Drafter.
//
// Shares the EXACT SAME VkDevice / VkQueue as Qwen4VkDecode (zero duplicate device/dlopen):
//   - Reads TileQ4_0_4r directly via hardware OpSDot DP4A (0-ULP match with CPU PackedQ4_0!).
//   - Supports BOTH 5L (144 MiB) and 3L (91 MiB) DF2P packs dynamically from pack cfg (L = 1..8).
//   - Supports BOTH no_selector=1 (v2 24K shortlist) AND no_selector=0 (v1 rank-256 selector + draft_tree).
//   - Zero-copy GPU tap handoff directly from Qwen4VkDecode scratch VRAM on the hot decode path!
//   - TRUE 1-Submit per draft round: pending reset/truncate + pending context KV update +
//     embed/norm + L x (conv2 + QKV + NeoX RoPE + FP16 ring/blk attn + O + conv2 + SwiGLU MLP) +
//     24K shortlist head + exact 2-pass Top-16 in ONE vkQueueSubmit!
//   - 100% wave32 (RTX 3070) & wave64 (Adreno 750) safe, <= 120 MiB slabs, UMA zero-copy aware!
#pragma once

#include "qwen4_vk_decode.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace qc {

#if QC_HAS_VULKAN

class Qwen4VkDflash2 {
public:
    static constexpr int kRing      = 2064;
    static constexpr int kSink      = 32;   // Tarkh v2.5: permanent BOS + system attention sinks [0..31]
    static constexpr int kMaxRows   = 16;

    static inline bool use_sink_ring() noexcept {
        static const bool en = !(std::getenv("TARKH_DF2_NO_SINK_RING") != nullptr &&
                                 std::getenv("TARKH_DF2_NO_SINK_RING")[0] == '1');
        return en;
    }
    static constexpr int kMaxDrafts = 15;
    static constexpr int kTopK      = 16;
    static constexpr int kMaxCtxQ   = 8;    // deferred decode ctx queue size (fused into 1-submit draft!)
    static constexpr int kCtxSuper  = 64;   // prefill super-batch rows per submit
    static constexpr size_t kSlabBytes = 120ULL * 1024 * 1024; // strictly <= 128 MiB Adreno 750 limit!

    struct InitParams {
        int H = 2048;
        int L = 5;
        int NH = 16;
        int NKV = 2;
        int HD = 128;
        int I = 6144;
        int window = 2048;
        int block_size = 8;
        int group = 16;
        int rank = 0;
        int n_taps = 5;
        double rope_theta = 10000000.0;
        float eps = 1e-6f;
        bool no_selector = true;
        bool prepacked = false;
        const void * mmap_ptr = nullptr;
        size_t mmap_size = 0;

        const PackedQ4_0 * p_fc = nullptr;
        const PackedQ4_0 * p_sel_proj = nullptr;
        const PackedQ4_0 * p_draft_head = nullptr;
        const std::vector<int32_t> * draft_head_ids = nullptr;
        const float * hidden_norm = nullptr;
        const float * final_norm = nullptr;
        const float * mask_emb = nullptr;
        const std::vector<double> * rope_inv = nullptr;

        struct LayerSrc {
            const PackedQ4_0 * wq = nullptr;
            const PackedQ4_0 * wk = nullptr;
            const PackedQ4_0 * wv = nullptr;
            const PackedQ4_0 * wo = nullptr;
            const PackedQ4_0 * wgate = nullptr;
            const PackedQ4_0 * wup = nullptr;
            const PackedQ4_0 * wdown = nullptr;
            const PackedQ4_0 * akp = nullptr;
            const PackedQ4_0 * mkp = nullptr;
            const float * input_ln = nullptr;
            const float * post_ln = nullptr;
            const float * q_norm = nullptr;
            const float * k_norm = nullptr;
            const float * base_a = nullptr;
            const float * base_m = nullptr;
        };
        std::vector<LayerSrc> layers;
    };

    Qwen4VkDflash2() = default;
    ~Qwen4VkDflash2() { shutdown(); }
    Qwen4VkDflash2(const Qwen4VkDflash2 &) = delete;
    Qwen4VkDflash2 & operator=(const Qwen4VkDflash2 &) = delete;

    bool ready() const { return ready_; }
    bool has_gpu_draft_head() const { return has_gpu_draft_head_; }
    int draft_head_rows() const { return draft_head_rows_; }

    bool init(Qwen4VkDecode * vk, const InitParams & ip) {
        shutdown();
        if (!vk || !vk->dev_ready_) return false;
        if (ip.H <= 0 || (ip.H & 31) != 0 || ip.L <= 0 || ip.L > 8 || ip.HD != 128 ||
            ip.NH <= 0 || ip.NKV <= 0 || (ip.NH % ip.NKV) != 0 || ip.I <= 0 || (ip.I & 31) != 0 ||
            ip.n_taps <= 0 || ip.group <= 0 || (ip.H % ip.group) != 0 ||
            static_cast<int>(ip.layers.size()) != ip.L || !ip.p_fc || !ip.p_fc->valid() ||
            !ip.hidden_norm || !ip.final_norm || !ip.mask_emb || !ip.rope_inv ||
            static_cast<int>(ip.rope_inv->size()) < 64) {
            return false;
        }

        vk_ = vk;
        vk_->register_shutdown_hook(this, &Qwen4VkDflash2::on_vk_shutdown_trampoline);

        H_ = ip.H; L_ = ip.L; NH_ = ip.NH; NKV_ = ip.NKV; HD_ = ip.HD; I_ = ip.I;
        window_ = ip.window; block_size_ = ip.block_size; group_ = ip.group;
        rank_ = ip.rank; n_taps_ = ip.n_taps; eps_ = ip.eps;
        no_selector_ = ip.no_selector;
        tap_k_ = n_taps_ * H_;
        dyn_cols_ = 4 * (H_ / group_);
        q_dim_ = NH_ * HD_;
        kv_dim_ = NKV_ * HD_;
        max_nb_ = std::max({ tap_k_, I_, H_, q_dim_ }) / 32;

        // Allocate own command buffer + fence on the shared VkDevice/VkCommandPool
        VkCommandBufferAllocateInfo cbai {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, vk_->cpool_,
            VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1
        };
        if (vk_->vkAllocateCommandBuffers_(vk_->dev_, &cbai, &cmd_) != VK_SUCCESS) {
            shutdown();
            return false;
        }
        VkFenceCreateInfo fci { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
        if (vk_->vkCreateFence_(vk_->dev_, &fci, nullptr, &fence_) != VK_SUCCESS) {
            shutdown();
            return false;
        }

        if (!create_pipelines()) {
            shutdown();
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();

        // Estimate total weight + KV + head VRAM requirement
        auto q4_bytes = [](const PackedQ4_0 * m) -> size_t {
            if (!m || !m->valid()) return 0u;
            return static_cast<size_t>((m->n_rows + 3) / 4) * static_cast<size_t>(m->nb) * sizeof(TileQ4_0_4r);
        };
        size_t est_w = q4_bytes(ip.p_fc) + q4_bytes(ip.p_sel_proj) + q4_bytes(ip.p_draft_head);
        for (int l = 0; l < L_; ++l) {
            const auto & ls = ip.layers[l];
            est_w += q4_bytes(ls.wq) + q4_bytes(ls.wk) + q4_bytes(ls.wv) + q4_bytes(ls.wo) +
                     q4_bytes(ls.wgate) + q4_bytes(ls.wup) + q4_bytes(ls.wdown) +
                     q4_bytes(ls.akp) + q4_bytes(ls.mkp);
        }
        const size_t ring_bytes = static_cast<size_t>(L_) * NKV_ * kRing * 64u * 4u; // FP16x2 per ring
        const size_t total_need = est_w + 2u * ring_bytes + 16ULL * 1024 * 1024;

        // On UMA (Adreno 750), attempt zero-copy host import of the pre-packed DF2P mmap file!
        bool uma_zc = false;
#if defined(VK_EXT_external_memory_host)
        if (vk_->is_uma_ && vk_->has_ext_host_mem_ && ip.prepacked && ip.mmap_ptr && ip.mmap_size >= 4096u) {
            uma_zc = try_import_host_slices(ip.mmap_ptr, ip.mmap_size);
        }
#endif
        // Decide VRAM vs HOST_VISIBLE placement for discrete GPUs (never OOM!)
        const size_t free_vram = vk_->query_free_vram_bytes();
        weights_in_vram_ = vk_->is_uma_ || (free_vram >= total_need + (96ULL * 1024 * 1024));
        w_pool_.prefer_vram = weights_in_vram_;
        w_pool_.is_uma = vk_->is_uma_;

        // Temporary 32 MiB staging buffer for fast DEVICE_LOCAL uploads
        if (!vk_->is_uma_) {
            if (!vk_->alloc_buf(32ULL * 1024 * 1024, false, false, stage_)) {
                shutdown();
                return false;
            }
        }

        auto upload_bytes = [&](const void * src, size_t nbytes, size_t align = 64u) -> uint64_t {
            if (!src || nbytes == 0u) return 0u;
            if (uma_zc) {
                const uint64_t zb = resolve_imported_bda(src, nbytes);
                if (zb != 0u) return zb;
            }
            const size_t sz_al = ((nbytes + align - 1u) / align) * align;
            if (w_pool_.slabs.empty() || w_pool_.cur_off + sz_al > w_pool_.slabs.back().sz) {
                const size_t slab_sz = std::max(kSlabBytes, sz_al);
                Qwen4VkDecode::Buf sb {};
                if (!vk_->alloc_buf(slab_sz, w_pool_.prefer_vram, /*cached=*/vk_->is_uma_, sb)) return 0u;
                w_pool_.slabs.push_back(sb);
                w_pool_.cur_off = 0u;
                w_pool_.total_allocated += sb.sz;
            }
            auto & dst = w_pool_.slabs.back();
            const size_t off = w_pool_.cur_off;
            w_pool_.cur_off += sz_al;
            if (dst.map) {
                std::memcpy(static_cast<uint8_t *>(dst.map) + off, src, nbytes);
            } else {
                upload_via_stage(dst, off, src, nbytes);
            }
            return dst.bda + off;
        };

        auto upload_q4 = [&](const PackedQ4_0 * m) -> uint64_t {
            if (!m || !m->valid()) return 0u;
            return upload_bytes(m->tiles, q4_bytes(m), 64u);
        };

        // 1. Upload global weights, norms, mask embedding, and exact RoPE range-reduction tables
        fc_bda_          = upload_q4(ip.p_fc);
        hidden_norm_bda_ = upload_bytes(ip.hidden_norm, static_cast<size_t>(H_) * 4u, 64u);
        final_norm_bda_  = upload_bytes(ip.final_norm,  static_cast<size_t>(H_) * 4u, 64u);
        mask_emb_bda_    = upload_bytes(ip.mask_emb,    static_cast<size_t>(H_) * 4u, 64u);
        if (!no_selector_ && ip.p_sel_proj && ip.p_sel_proj->valid() && rank_ > 0) {
            sel_proj_bda_ = upload_q4(ip.p_sel_proj);
        }

        uint32_t rope_m[64];
        float    rope_r[64];
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        for (int i = 0; i < 64; ++i) {
            const double f = (*ip.rope_inv)[static_cast<size_t>(i)] * kInvTwoPi;
            const double mf = std::floor(f * 4096.0);
            rope_m[i] = static_cast<uint32_t>(mf);
            rope_r[i] = static_cast<float>(f - mf / 4096.0);
        }
        rope_m_bda_ = upload_bytes(rope_m, sizeof(rope_m), 64u);
        rope_r_bda_ = upload_bytes(rope_r, sizeof(rope_r), 64u);

        if (!fc_bda_ || !hidden_norm_bda_ || !final_norm_bda_ || !mask_emb_bda_ || !rope_m_bda_ || !rope_r_bda_) {
            shutdown();
            return false;
        }

        // 2. Upload all L layers (dynamic: 3L, 5L, etc.)
        layers_.resize(static_cast<size_t>(L_));
        for (int l = 0; l < L_; ++l) {
            const auto & src = ip.layers[static_cast<size_t>(l)];
            auto & dst = layers_[static_cast<size_t>(l)];
            dst.wq    = upload_q4(src.wq);
            dst.wk    = upload_q4(src.wk);
            dst.wv    = upload_q4(src.wv);
            dst.wo    = upload_q4(src.wo);
            dst.wgate = upload_q4(src.wgate);
            dst.wup   = upload_q4(src.wup);
            dst.wdown = upload_q4(src.wdown);
            dst.akp   = upload_q4(src.akp);
            dst.mkp   = upload_q4(src.mkp);
            dst.input_ln = upload_bytes(src.input_ln, static_cast<size_t>(H_) * 4u, 64u);
            dst.post_ln  = upload_bytes(src.post_ln,  static_cast<size_t>(H_) * 4u, 64u);
            dst.q_norm   = upload_bytes(src.q_norm,   static_cast<size_t>(HD_) * 4u, 64u);
            dst.k_norm   = upload_bytes(src.k_norm,   static_cast<size_t>(HD_) * 4u, 64u);
            dst.base_a   = upload_bytes(src.base_a,   static_cast<size_t>(4 * H_) * 4u, 64u);
            dst.base_m   = upload_bytes(src.base_m,   static_cast<size_t>(4 * H_) * 4u, 64u);
            if (!dst.wq || !dst.wk || !dst.wv || !dst.wo || !dst.wgate || !dst.wup || !dst.wdown ||
                !dst.akp || !dst.mkp || !dst.input_ln || !dst.post_ln || !dst.q_norm || !dst.k_norm ||
                !dst.base_a || !dst.base_m) {
                shutdown();
                return false;
            }
        }

        // 3. Allocate persistent FP16 KV rings + ring_pos
        ring_layer_bytes_ = static_cast<size_t>(NKV_) * kRing * 64u * 4u;
        if (!vk_->alloc_buf(ring_bytes, true, false, kring_buf_) ||
            !vk_->alloc_buf(ring_bytes, true, false, vring_buf_) ||
            !vk_->alloc_buf(static_cast<size_t>(kRing) * 4u, true, false, ring_pos_buf_)) {
            shutdown();
            return false;
        }

        // 4. Allocate scratch, upload, and HOST_CACHED readback buffers
        if (!alloc_scratch_and_io()) {
            shutdown();
            return false;
        }

        // 5. Upload optional packed shortlist draft head (e.g. 24,576 x 2048 TileQ4_0_4r)
        if (ip.p_draft_head && ip.p_draft_head->valid() && ip.draft_head_ids && !ip.draft_head_ids->empty()) {
            sync_draft_head(*ip.p_draft_head, *ip.draft_head_ids);
        }

        // Free temporary staging buffer
        vk_->free_buf(stage_);

        // Prepare pending context CPU scratch
        pending_ctx_taps_.resize(static_cast<size_t>(kMaxCtxQ) * tap_k_);
        pending_ctx_pos_.assign(static_cast<size_t>(kMaxCtxQ), -1);
        pending_ctx_n_ = 0;
        pending_reset_ = true;
        pending_trunc_pos_ = -1;
        gpu_tap_fast_ = false;
        gpu_tap_gen_ = 0;

        ready_ = true;
        prof_enabled_ = (std::getenv("TARKH_VK_PROF") != nullptr) ? 1 : 0;

        const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
            "[vk-df2] READY on %s in %.1f ms | L=%d H=%d I=%d NH=%d NKV=%d win=%d | w=%.1f MiB (%s, zc=%d) | head=%d rows (%.1f MiB) | kv=%.1f MiB\n",
            vk_->device_name().c_str(), dt_ms, L_, H_, I_, NH_, NKV_, window_,
            static_cast<double>(w_pool_.total_allocated) / 1048576.0,
            weights_in_vram_ ? "VRAM" : "HOST", uma_zc ? 1 : 0,
            has_gpu_draft_head_ ? draft_head_rows_ : 0,
            static_cast<double>(draft_head_buf_.sz) / 1048576.0,
            static_cast<double>(kring_buf_.sz + vring_buf_.sz) / 1048576.0);
        std::fflush(stderr);
        return true;
    }

    // Upload / refresh packed TileQ4_0_4r shortlist draft head (e.g. 24,576 x 2048 = 27 MiB)
    bool sync_draft_head(const PackedQ4_0 & p_draft_head, const std::vector<int32_t> & ids) {
        if (!vk_ || !vk_->dev_ready_) return false;
        vk_->free_buf(draft_head_buf_);
        vk_->free_buf(draft_head_ids_buf_);
        vk_->free_buf(logits_buf_);
        has_gpu_draft_head_ = false;
        draft_head_rows_ = 0;
        if (!p_draft_head.valid() || p_draft_head.n_rows <= 0 || p_draft_head.n_rows > 65536 ||
            static_cast<int>(ids.size()) < p_draft_head.n_rows) {
            return false;
        }
        const size_t wbytes = static_cast<size_t>((p_draft_head.n_rows + 3) / 4) *
                              static_cast<size_t>(p_draft_head.nb) * sizeof(TileQ4_0_4r);
        const size_t ibytes = static_cast<size_t>(p_draft_head.n_rows) * sizeof(int32_t);
        const size_t lbytes = static_cast<size_t>(kMaxDrafts) * static_cast<size_t>(p_draft_head.n_rows) * 4u;
        const bool put_vram = vk_->is_uma_ || (vk_->query_free_vram_bytes() >= wbytes + lbytes + (64ULL * 1024 * 1024));

        if (!vk_->alloc_buf(wbytes, put_vram, /*cached=*/vk_->is_uma_, draft_head_buf_) ||
            !vk_->alloc_buf(ibytes, put_vram, /*cached=*/vk_->is_uma_, draft_head_ids_buf_) ||
            !vk_->alloc_buf(lbytes, true, false, logits_buf_)) {
            vk_->free_buf(draft_head_buf_);
            vk_->free_buf(draft_head_ids_buf_);
            vk_->free_buf(logits_buf_);
            return false;
        }

        auto copy_to = [&](Qwen4VkDecode::Buf & dst, const void * src, size_t nbytes) -> bool {
            if (dst.map) {
                std::memcpy(dst.map, src, nbytes);
                return true;
            }
            bool temp_stage = (stage_.buf == VK_NULL_HANDLE);
            if (temp_stage && !vk_->alloc_buf(std::min<size_t>(nbytes, 32ULL * 1024 * 1024), false, false, stage_)) {
                return false;
            }
            upload_via_stage(dst, 0u, src, nbytes);
            if (temp_stage) vk_->free_buf(stage_);
            return true;
        };

        if (!copy_to(draft_head_buf_, p_draft_head.tiles, wbytes) ||
            !copy_to(draft_head_ids_buf_, ids.data(), ibytes)) {
            vk_->free_buf(draft_head_buf_);
            vk_->free_buf(draft_head_ids_buf_);
            vk_->free_buf(logits_buf_);
            return false;
        }

        // Ensure readback buffer can optionally hold full logits for parity tests if requested
        draft_head_rows_ = p_draft_head.n_rows;
        has_gpu_draft_head_ = true;
        return true;
    }

    void reset() {
        pending_ctx_n_ = 0;
        gpu_tap_fast_ = false;
        gpu_tap_gen_ = 0;
        pending_trunc_pos_ = -1;
        pending_reset_ = true;
    }

    void truncate(int new_pos) {
        if (pending_ctx_n_ > 0) {
            int keep = 0;
            for (int r = 0; r < pending_ctx_n_; ++r) {
                if (pending_ctx_pos_[static_cast<size_t>(r)] < new_pos) {
                    if (keep != r) {
                        pending_ctx_pos_[static_cast<size_t>(keep)] = pending_ctx_pos_[static_cast<size_t>(r)];
                        std::memcpy(pending_ctx_taps_.data() + static_cast<size_t>(keep) * tap_k_,
                                    pending_ctx_taps_.data() + static_cast<size_t>(r) * tap_k_,
                                    static_cast<size_t>(tap_k_) * sizeof(float));
                    }
                    ++keep;
                }
            }
            if (keep != pending_ctx_n_) gpu_tap_fast_ = false;
            pending_ctx_n_ = keep;
        }
        if (!pending_reset_) {
            pending_trunc_pos_ = (pending_trunc_pos_ < 0) ? new_pos : std::min(pending_trunc_pos_, new_pos);
        }
    }

    // Queue tiny decode context updates (1..8 rows) to fuse into next draft()'s 1-submit,
    // or execute immediately on GPU for prefill batches (n_rows > 8)!
    // Tarkh v2.5: Sink-Preserving Ring pins [0..kSink-1] before tail on >2K prefills (matches CPU!).
    void update_context(const float * taps, int n_rows, int pos0) {
        if (!ready_ || !taps || n_rows <= 0) return;
        const bool sink_on = use_sink_ring();
        const int recent_win = sink_on ? std::max(1, window_ - kSink) : window_;

        if (n_rows > window_ && sink_on && pos0 < kSink) {
            const int s_end = std::min(n_rows, kSink - pos0);
            if (s_end > 0) {
                if (pending_reset_ || pending_trunc_pos_ >= 0 || pending_ctx_n_ > 0) {
                    flush_pending_ops();
                }
                run_context_immediate(taps, s_end, pos0);
            }
            const int tail_start = std::max(s_end, n_rows - recent_win);
            if (tail_start < n_rows) {
                run_context_immediate(taps + static_cast<size_t>(tail_start) * tap_k_,
                                      n_rows - tail_start, pos0 + tail_start);
            }
            return;
        }

        int start = 0;
        if (n_rows > window_) start = n_rows - recent_win;
        const float * src = taps + static_cast<size_t>(start) * tap_k_;
        const int eff_n = n_rows - start;
        const int eff_pos0 = pos0 + start;

        if (eff_n <= kMaxCtxQ && pending_ctx_n_ + eff_n <= kMaxCtxQ) {
            const bool can_zc = (pending_ctx_n_ == 0 && start == 0 &&
                                 taps == vk_->last_taps_cpu_ptr() &&
                                 eff_n <= vk_->last_taps_rows() &&
                                 vk_->taps_bda() != 0u);
            gpu_tap_fast_ = can_zc;
            gpu_tap_gen_  = can_zc ? vk_->taps_gen() : 0u;
            // Always stash tiny <= 320 KB backup in case an intervening SAM/forward overwrites vk_->taps_bda()!
            std::memcpy(pending_ctx_taps_.data() + static_cast<size_t>(pending_ctx_n_) * tap_k_,
                        src, static_cast<size_t>(eff_n) * tap_k_ * sizeof(float));
            for (int r = 0; r < eff_n; ++r) {
                pending_ctx_pos_[static_cast<size_t>(pending_ctx_n_ + r)] = eff_pos0 + r;
            }
            pending_ctx_n_ += eff_n;
            return;
        }

        // Prefill or queue full: flush pending ops + execute new rows on GPU immediately!
        if (pending_reset_ || pending_trunc_pos_ >= 0 || pending_ctx_n_ > 0) {
            flush_pending_ops();
        }
        run_context_immediate(src, eff_n, eff_pos0);
    }

    // TRUE 1-SUBMIT FULL DFLASH-2 DRAFT ROUND!
    // Executes pending reset/truncate + pending context KV update + embed/norm + L layers +
    // optional sel_proj + 24K shortlist head + exact 2-pass Top-16 in ONE vkQueueSubmit!
    bool draft_forward(const float * anchor_emb,
                       int anchor_pos,
                       int B_blk,
                       int nd,
                       bool skip_sel,
                       float topval[kMaxDrafts][kTopK],
                       int32_t toptok[kMaxDrafts][kTopK],
                       float * out_hsel = nullptr,
                       float * out_fn_all = nullptr,
                       float * out_logits_all = nullptr) {
        if (!ready_ || !anchor_emb || B_blk <= 0 || B_blk > kMaxRows || nd <= 0 || nd > kMaxDrafts) {
            return false;
        }
        const bool do_sel  = (!skip_sel && sel_proj_bda_ != 0u && rank_ > 0);
        const bool do_head = has_gpu_draft_head_;
        const bool want_fn = (!do_head || out_fn_all != nullptr);
        const bool want_lg = (do_head && out_logits_all != nullptr);

        // 0. Stage tiny upload payload (anchor_emb 8 KB + optional ctx_pos 32 B + optional ctx_taps if not GPU zero-copy!)
        const bool use_zc_taps = (pending_ctx_n_ > 0 && gpu_tap_fast_ &&
                                  vk_->taps_gen() == gpu_tap_gen_ && vk_->taps_bda() != 0u);
        const size_t anc_bytes  = static_cast<size_t>(H_) * 4u;
        const size_t pos_bytes  = (pending_ctx_n_ > 0) ? (static_cast<size_t>(pending_ctx_n_) * 4u) : 0u;
        const size_t tap_bytes  = (pending_ctx_n_ > 0 && !use_zc_taps)
                                ? (static_cast<size_t>(pending_ctx_n_) * tap_k_ * 4u) : 0u;

        uint8_t * up = static_cast<uint8_t *>(upload_buf_.map);
        std::memcpy(up, anchor_emb, anc_bytes);
        const size_t up_off_pos = ((anc_bytes + 63u) / 64u) * 64u;
        const size_t up_off_tap = ((up_off_pos + pos_bytes + 63u) / 64u) * 64u;
        if (pos_bytes > 0u) std::memcpy(up + up_off_pos, pending_ctx_pos_.data(), pos_bytes);
        if (tap_bytes > 0u) std::memcpy(up + up_off_tap, pending_ctx_taps_.data(), tap_bytes);

        vk_->vkResetFences_(vk_->dev_, 1, &fence_);
        vk_->vkResetCommandBuffer_(cmd_, 0);
        VkCommandBufferBeginInfo cbi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
        if (vk_->vkBeginCommandBuffer_(cmd_, &cbi) != VK_SUCCESS) return false;

        // 1. Transfer tiny uploads -> DEVICE_LOCAL scratch
        {
            VkBufferCopy c0 { 0u, off_anchor_emb_, anc_bytes };
            vk_->vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &c0);
            if (pos_bytes > 0u) {
                VkBufferCopy c1 { up_off_pos, off_ctx_pos_, pos_bytes };
                vk_->vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &c1);
            }
            if (tap_bytes > 0u) {
                VkBufferCopy c2 { up_off_tap, off_ctx_taps_, tap_bytes };
                vk_->vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &c2);
            }
        }
        cmd_barrier_transfer_to_compute();

        // 2. Piggyback deferred ring reset / truncate (0 extra submits!)
        if (pending_reset_) {
            record_ring_maint(0u, true);
            cmd_barrier();
        } else if (pending_trunc_pos_ >= 0) {
            record_ring_maint(static_cast<uint32_t>(pending_trunc_pos_), false);
            cmd_barrier();
        }

        // 3. Piggyback deferred context KV ring update (0 extra submits, zero-copy GPU taps when available!)
        if (pending_ctx_n_ > 0) {
            const uint64_t taps_src = use_zc_taps ? vk_->taps_bda() : (scratch_buf_.bda + off_ctx_taps_);
            record_ctx_chunk(taps_src, scratch_buf_.bda + off_ctx_pos_, 0u, static_cast<uint32_t>(pending_ctx_n_));
            if (use_zc_taps) ++prof_zc_taps_;
        }

        const uint64_t sb = scratch_buf_.bda;
        const uint64_t bda_anc  = sb + off_anchor_emb_;
        const uint64_t bda_h    = sb + off_h_;
        const uint64_t bda_xn   = sb + off_xn_;
        const uint64_t bda_fn   = sb + off_fn_;
        const uint64_t bda_dyn  = sb + off_dyn_;
        const uint64_t bda_q    = sb + off_q_;
        const uint64_t bda_k    = sb + off_k_;
        const uint64_t bda_v    = sb + off_v_;
        const uint64_t bda_ao   = sb + off_ao_;
        const uint64_t bda_o    = sb + off_o_;
        const uint64_t bda_gate = sb + off_gate_;
        const uint64_t bda_up   = sb + off_up_;
        const uint64_t bda_mlp  = sb + off_mlp_;
        const uint64_t bda_xq   = sb + off_xq_;
        const uint64_t bda_xm   = sb + off_xm_;
        const uint64_t bda_hsel = sb + off_hsel_;
        const uint64_t bda_pv   = sb + off_part_v_;
        const uint64_t bda_pt   = sb + off_part_t_;
        const uint64_t bda_tv   = sb + off_top_v_;
        const uint64_t bda_tt   = sb + off_top_t_;

        const uint32_t uB    = static_cast<uint32_t>(B_blk);
        const uint32_t uNd   = static_cast<uint32_t>(nd);
        const uint32_t uH    = static_cast<uint32_t>(H_);
        const uint32_t uI    = static_cast<uint32_t>(I_);
        const uint32_t uDyn  = static_cast<uint32_t>(dyn_cols_);
        const uint32_t uDynH = uDyn >> 1u;
        const uint32_t uQdim = static_cast<uint32_t>(q_dim_);
        const uint32_t uKv   = static_cast<uint32_t>(kv_dim_);

        // 4. Embed [anchor, MASK, ..., MASK] + Layer 0 input_layernorm + PreQ8_0_32 quantize
        {
            PcDf2Quant pc {
                bda_anc, mask_emb_bda_, layers_[0].input_ln, bda_h, bda_xn, bda_xq, bda_xm,
                uB, uH, 3u, eps_
            };
            vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_);
            vk_->vkCmdPushConstants_(cmd_, pl_quant_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk_->vkCmdDispatch_(cmd_, uB, 1u, 1u);
        }
        cmd_barrier();

        // 5. Dynamic L-layer DFlash-2 forward (L=3 or L=5!)
        for (int l = 0; l < L_; ++l) {
            const auto & ly = layers_[static_cast<size_t>(l)];

            // 5a. Attention conv kernel proj (akp) + fused pre-attn conv2 + quant
            record_q40_gemv(ly.akp, bda_xq, bda_xm, bda_dyn, uDyn, uH, uB);
            cmd_barrier();
            {
                PcDf2Conv2 pc {
                    bda_xn, bda_dyn, ly.base_a, 0u, 0u, 0u, bda_xq, bda_xm,
                    uB, uH, static_cast<uint32_t>(group_), uDyn, 0u, 0u, 0u, eps_
                };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_conv2_);
                vk_->vkCmdPushConstants_(cmd_, pl_conv2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, ((uH >> 5u) + 3u) >> 2u, uB, 1u);
            }
            cmd_barrier();

            // 5b. CONCURRENT Q + K + V projections (1 single barrier!)
            record_q40_gemv(ly.wq, bda_xq, bda_xm, bda_q, uQdim, uH, uB);
            record_q40_gemv(ly.wk, bda_xq, bda_xm, bda_k, uKv,   uH, uB);
            record_q40_gemv(ly.wv, bda_xq, bda_xm, bda_v, uKv,   uH, uB);
            cmd_barrier();

            // 5c. Q/K RMSNorm + exact NeoX RoPE
            {
                PcDf2QkRope pc {
                    bda_q, bda_k, ly.q_norm, ly.k_norm, 0u, 0u, rope_m_bda_, rope_r_bda_, 0u,
                    uB, static_cast<uint32_t>(NH_), static_cast<uint32_t>(NKV_),
                    static_cast<uint32_t>(anchor_pos), 0u, 0u, static_cast<uint32_t>(kRing), eps_
                };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qk_rope_);
                vk_->vkCmdPushConstants_(cmd_, pl_qk_rope_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, uB * static_cast<uint32_t>(NH_ + NKV_), 1u, 1u);
            }
            cmd_barrier();

            // 5d. Sliding FP16 context ring + bidirectional FP32 block attention
            {
                const uint64_t kr_l = kring_buf_.bda + static_cast<uint64_t>(l) * ring_layer_bytes_;
                const uint64_t vr_l = vring_buf_.bda + static_cast<uint64_t>(l) * ring_layer_bytes_;
                const uint32_t win_packed = static_cast<uint32_t>(window_) | (use_sink_ring() ? 0u : 0x80000000u);
                PcDf2Attn pc {
                    bda_q, bda_k, bda_v, kr_l, vr_l, ring_pos_buf_.bda, bda_ao,
                    uB, static_cast<uint32_t>(NH_), static_cast<uint32_t>(NKV_),
                    static_cast<uint32_t>(anchor_pos), win_packed,
                    static_cast<uint32_t>(kRing)
                };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn_);
                vk_->vkCmdPushConstants_(cmd_, pl_attn_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, uB * static_cast<uint32_t>(NH_), 1u, 1u);
            }
            cmd_barrier();

            // 5e. Quantize ao -> o_proj -> fused post-attn conv2 + residual + post_ln + quant
            {
                PcDf2Quant pc { bda_ao, 0u, 0u, 0u, 0u, bda_xq, bda_xm, uB, uQdim, 0u, eps_ };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_);
                vk_->vkCmdPushConstants_(cmd_, pl_quant_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, ((uQdim >> 5u) + 3u) >> 2u, uB, 1u);
            }
            cmd_barrier();
            record_q40_gemv(ly.wo, bda_xq, bda_xm, bda_o, uH, uQdim, uB);
            cmd_barrier();
            {
                PcDf2Conv2 pc {
                    bda_o, bda_dyn, ly.base_a + static_cast<uint64_t>(2 * H_) * 4u,
                    bda_h, ly.post_ln, bda_xn, bda_xq, bda_xm,
                    uB, uH, static_cast<uint32_t>(group_), uDyn, uDynH, 1u, 0u, eps_
                };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_conv2_);
                vk_->vkCmdPushConstants_(cmd_, pl_conv2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, uB, 1u, 1u);
            }
            cmd_barrier();

            // 5f. MLP conv kernel proj (mkp) + fused pre-mlp conv2 + quant
            record_q40_gemv(ly.mkp, bda_xq, bda_xm, bda_dyn, uDyn, uH, uB);
            cmd_barrier();
            {
                PcDf2Conv2 pc {
                    bda_xn, bda_dyn, ly.base_m, 0u, 0u, 0u, bda_xq, bda_xm,
                    uB, uH, static_cast<uint32_t>(group_), uDyn, 0u, 0u, 0u, eps_
                };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_conv2_);
                vk_->vkCmdPushConstants_(cmd_, pl_conv2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, ((uH >> 5u) + 3u) >> 2u, uB, 1u);
            }
            cmd_barrier();

            // 5g. CONCURRENT MLP gate_proj + up_proj -> fused SwiGLU + quant -> down_proj
            record_q40_gemv(ly.wgate, bda_xq, bda_xm, bda_gate, uI, uH, uB);
            record_q40_gemv(ly.wup,   bda_xq, bda_xm, bda_up,   uI, uH, uB);
            cmd_barrier();
            {
                PcDf2Quant pc { bda_gate, bda_up, 0u, 0u, 0u, bda_xq, bda_xm, uB, uI, 1u, eps_ };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_);
                vk_->vkCmdPushConstants_(cmd_, pl_quant_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, ((uI >> 5u) + 3u) >> 2u, uB, 1u);
            }
            cmd_barrier();
            record_q40_gemv(ly.wdown, bda_xq, bda_xm, bda_mlp, uH, uI, uB);
            cmd_barrier();

            // 5h. Fused post-mlp conv2 + residual + (next layer input_ln OR final_norm) + quant!
            const bool last_l = (l + 1 == L_);
            const uint64_t next_ln = last_l ? final_norm_bda_ : layers_[static_cast<size_t>(l + 1)].input_ln;
            const uint64_t next_xn = last_l ? (want_fn ? bda_fn : 0u) : bda_xn;
            {
                PcDf2Conv2 pc {
                    bda_mlp, bda_dyn, ly.base_m + static_cast<uint64_t>(2 * H_) * 4u,
                    bda_h, next_ln, next_xn, bda_xq, bda_xm,
                    uB, uH, static_cast<uint32_t>(group_), uDyn, uDynH, 1u, last_l ? 1u : 0u, eps_
                };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_conv2_);
                vk_->vkCmdPushConstants_(cmd_, pl_conv2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, uB, 1u, 1u);
            }
            cmd_barrier();
        }

        // 6. CONCURRENT 24K Shortlist Draft Head + Optional Candidate Selector Projection!
        if (do_sel) {
            record_q40_gemv(sel_proj_bda_, bda_xq, bda_xm, bda_hsel, static_cast<uint32_t>(rank_), uH, uNd);
        }
        if (do_head) {
            record_q40_gemv(draft_head_buf_.bda, bda_xq, bda_xm, logits_buf_.bda,
                            static_cast<uint32_t>(draft_head_rows_), uH, uNd);
        }
        if (do_sel || do_head) cmd_barrier();

        // 7. Exact 2-Pass Top-16 Reduction on GPU (0.01 ms -> 512-byte readback!)
        if (do_head) {
            const uint32_t n_rows  = static_cast<uint32_t>(draft_head_rows_);
            const uint32_t n_tiles = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (n_rows + 511u) / 512u));
            {
                PcDf2Topk pc {
                    logits_buf_.bda, draft_head_ids_buf_.bda, bda_pv, bda_pt,
                    n_rows, uNd, n_tiles, 0u
                };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_topk_);
                vk_->vkCmdPushConstants_(cmd_, pl_topk_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, n_tiles, uNd, 1u);
            }
            cmd_barrier();
            {
                PcDf2Topk pc {
                    bda_pv, bda_pt, bda_tv, bda_tt,
                    n_tiles * 16u, uNd, n_tiles, 1u
                };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_topk_);
                vk_->vkCmdPushConstants_(cmd_, pl_topk_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, uNd, 1u, 1u);
            }
            cmd_barrier();
        }

        // 8. Copy compact outputs -> HOST_CACHED readback buffer in the EXACT SAME command buffer!
        cmd_barrier_compute_to_transfer();
        const size_t top_bytes  = do_head ? (static_cast<size_t>(nd) * kTopK * 4u) : 0u;
        const size_t hsel_bytes = (do_sel && out_hsel) ? (static_cast<size_t>(nd) * rank_ * 4u) : 0u;
        const size_t fn_bytes   = want_fn ? (static_cast<size_t>(B_blk) * H_ * 4u) : 0u;
        const size_t lg_bytes   = want_lg ? (static_cast<size_t>(nd) * draft_head_rows_ * 4u) : 0u;

        size_t rb_off = 0u;
        const size_t rb_tv = rb_off; rb_off += ((top_bytes + 63u) / 64u) * 64u;
        const size_t rb_tt = rb_off; rb_off += ((top_bytes + 63u) / 64u) * 64u;
        const size_t rb_hs = rb_off; rb_off += ((hsel_bytes + 63u) / 64u) * 64u;
        const size_t rb_fn = rb_off; rb_off += ((fn_bytes + 63u) / 64u) * 64u;

        if (top_bytes > 0u) {
            VkBufferCopy c0 { off_top_v_, rb_tv, top_bytes };
            VkBufferCopy c1 { off_top_t_, rb_tt, top_bytes };
            vk_->vkCmdCopyBuffer_(cmd_, scratch_buf_.buf, readback_buf_.buf, 1, &c0);
            vk_->vkCmdCopyBuffer_(cmd_, scratch_buf_.buf, readback_buf_.buf, 1, &c1);
        }
        if (hsel_bytes > 0u) {
            VkBufferCopy c { off_hsel_, rb_hs, hsel_bytes };
            vk_->vkCmdCopyBuffer_(cmd_, scratch_buf_.buf, readback_buf_.buf, 1, &c);
        }
        if (fn_bytes > 0u) {
            VkBufferCopy c { off_fn_, rb_fn, fn_bytes };
            vk_->vkCmdCopyBuffer_(cmd_, scratch_buf_.buf, readback_buf_.buf, 1, &c);
        }
        // Optional debug/parity logits readback (allocated lazily so production uses 0 extra RAM!)
        if (want_lg) {
            if (debug_lg_rb_.sz < lg_bytes) {
                vk_->free_buf(debug_lg_rb_);
                if (!vk_->alloc_buf(lg_bytes, vk_->is_uma_, /*cached=*/true, debug_lg_rb_)) return false;
            }
            VkBufferCopy c { 0u, 0u, lg_bytes };
            vk_->vkCmdCopyBuffer_(cmd_, logits_buf_.buf, debug_lg_rb_.buf, 1, &c);
        }

        if (vk_->vkEndCommandBuffer_(cmd_) != VK_SUCCESS) return false;

        // ONE SINGLE vkQueueSubmit + ONE vkWaitForFences!
        const bool do_prof = (prof_enabled_ != 0);
        const auto tp0 = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
        if (vk_->vkQueueSubmit_(vk_->queue_, 1, &si, fence_) != VK_SUCCESS) return false;
        if (vk_->vkWaitForFences_(vk_->dev_, 1, &fence_, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
            std::fprintf(stderr, "[vk-df2] ERROR: GPU fence wait failed!\n");
            return false;
        }
        if (do_prof) {
            prof_gpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            ++prof_rounds_;
        }

        // Clear all deferred ops (now committed on GPU!)
        pending_reset_ = false;
        pending_trunc_pos_ = -1;
        pending_ctx_n_ = 0;
        gpu_tap_fast_ = false;

        // Read back tiny results from HOST_CACHED buffer
        const uint8_t * rb = static_cast<const uint8_t *>(readback_buf_.map);
        if (top_bytes > 0u) {
            const float   * tv = reinterpret_cast<const float *>(rb + rb_tv);
            const int32_t * tt = reinterpret_cast<const int32_t *>(rb + rb_tt);
            for (int i = 0; i < nd; ++i) {
                std::memcpy(topval[i], tv + static_cast<size_t>(i) * kTopK, static_cast<size_t>(kTopK) * 4u);
                std::memcpy(toptok[i], tt + static_cast<size_t>(i) * kTopK, static_cast<size_t>(kTopK) * 4u);
            }
        }
        if (hsel_bytes > 0u) std::memcpy(out_hsel, rb + rb_hs, hsel_bytes);
        if (fn_bytes > 0u && out_fn_all) std::memcpy(out_fn_all, rb + rb_fn, fn_bytes);
        if (want_lg) std::memcpy(out_logits_all, debug_lg_rb_.map, lg_bytes);

        return true;
    }

    void shutdown() {
        if (vk_) {
            vk_->unregister_shutdown_hook(this);
            if (vk_->dev_) {
                if (vk_->vkDeviceWaitIdle_) vk_->vkDeviceWaitIdle_(vk_->dev_);
                if (ready_ && prof_enabled_) {
                    std::fprintf(stderr, "[vk-df2-prof] rounds=%llu | gpu=%.1fms (%.2fms/rd) | zc_taps=%llu | ctx_imm=%llu (%.1fms)\n",
                        (unsigned long long)prof_rounds_, prof_gpu_ms_,
                        prof_rounds_ ? (prof_gpu_ms_ / double(prof_rounds_)) : 0.0,
                        (unsigned long long)prof_zc_taps_,
                        (unsigned long long)prof_ctx_imm_, prof_ctx_imm_ms_);
                }
                for (auto & b : w_pool_.slabs) vk_->free_buf(b);
                w_pool_.slabs.clear();
                w_pool_.cur_off = 0u;
                w_pool_.total_allocated = 0u;
                for (auto & s : imported_slices_) vk_->free_buf(s.buf);
                imported_slices_.clear();
                vk_->free_buf(draft_head_buf_);
                vk_->free_buf(draft_head_ids_buf_);
                vk_->free_buf(logits_buf_);
                vk_->free_buf(kring_buf_);
                vk_->free_buf(vring_buf_);
                vk_->free_buf(ring_pos_buf_);
                vk_->free_buf(scratch_buf_);
                vk_->free_buf(upload_buf_);
                vk_->free_buf(readback_buf_);
                vk_->free_buf(debug_lg_rb_);
                vk_->free_buf(stage_);

                auto dp = [&](VkPipeline & p, VkPipelineLayout & pl) {
                    if (p && vk_->vkDestroyPipeline_) { vk_->vkDestroyPipeline_(vk_->dev_, p, nullptr); p = VK_NULL_HANDLE; }
                    if (pl && vk_->vkDestroyPipelineLayout_) { vk_->vkDestroyPipelineLayout_(vk_->dev_, pl, nullptr); pl = VK_NULL_HANDLE; }
                };
                if (pipe_q40_b5_ && vk_->vkDestroyPipeline_) { vk_->vkDestroyPipeline_(vk_->dev_, pipe_q40_b5_, nullptr); pipe_q40_b5_ = VK_NULL_HANDLE; }
                if (pipe_q40_b6_ && vk_->vkDestroyPipeline_) { vk_->vkDestroyPipeline_(vk_->dev_, pipe_q40_b6_, nullptr); pipe_q40_b6_ = VK_NULL_HANDLE; }
                dp(pipe_q40_,     pl_q40_);
                dp(pipe_quant_,   pl_quant_);
                dp(pipe_conv2_,   pl_conv2_);
                dp(pipe_qk_rope_, pl_qk_rope_);
                dp(pipe_attn_,    pl_attn_);
                dp(pipe_topk_,    pl_topk_);

                if (fence_ && vk_->vkDestroyFence_) {
                    vk_->vkDestroyFence_(vk_->dev_, fence_, nullptr);
                    fence_ = VK_NULL_HANDLE;
                }
                // cmd_ is freed when vk_->cpool_ is destroyed (or reused cleanly if re-inited)
                cmd_ = VK_NULL_HANDLE;
            }
            vk_ = nullptr;
        }
        ready_ = false;
        has_gpu_draft_head_ = false;
        draft_head_rows_ = 0;
        layers_.clear();
    }

private:
    static void on_vk_shutdown_trampoline(void * self) {
        if (self) static_cast<Qwen4VkDflash2 *>(self)->shutdown();
    }

    // Push-constant structs (EXACT match with shaders/vk_df2_*.comp!)
    struct PcDf2Q40 {
        uint64_t w_ptr, xq_ptr, xm_ptr, y_ptr;
        uint32_t N, K, B, y_stride, y_col_off, pad0;
    };
    static_assert(sizeof(PcDf2Q40) == 56, "PcDf2Q40 layout mismatch");

    struct PcDf2Quant {
        uint64_t x_ptr, aux_ptr, norm_ptr, y_out_ptr, y2_out_ptr, xq_ptr, xm_ptr;
        uint32_t B, K, mode;
        float eps;
    };
    static_assert(sizeof(PcDf2Quant) == 72, "PcDf2Quant layout mismatch");

    struct PcDf2Conv2 {
        uint64_t x_ptr, dyn_ptr, base_ptr, h_ptr, ln_ptr, xn_ptr, xq_ptr, xm_ptr;
        uint32_t B, H, group, dyn_cols, dyn_off, mode, skip_row0_q;
        float eps;
    };
    static_assert(sizeof(PcDf2Conv2) == 96, "PcDf2Conv2 layout mismatch");

    struct PcDf2QkRope {
        uint64_t q_ptr, k_ptr, qnorm_ptr, knorm_ptr, vring_ptr, rpos_ptr, rope_m_ptr, rope_r_ptr, pos_arr_ptr;
        uint32_t B, NH, NKV, pos0, mode, flags, kRing;
        float eps;
    };
    static_assert(sizeof(PcDf2QkRope) == 104, "PcDf2QkRope layout mismatch");

    struct PcDf2Attn {
        uint64_t q_ptr, kb_ptr, vb_ptr, kr_ptr, vr_ptr, rpos_ptr, ao_ptr;
        uint32_t B, NH, NKV, anchor_pos, window, kRing;
    };
    static_assert(sizeof(PcDf2Attn) == 80, "PcDf2Attn layout mismatch");

    struct PcDf2Topk {
        uint64_t in_v_ptr, in_t_ptr, out_v_ptr, out_t_ptr;
        uint32_t N, nd, n_tiles, mode;
    };
    static_assert(sizeof(PcDf2Topk) == 48, "PcDf2Topk layout mismatch");

    struct LayerGpu {
        uint64_t wq = 0, wk = 0, wv = 0, wo = 0;
        uint64_t wgate = 0, wup = 0, wdown = 0;
        uint64_t akp = 0, mkp = 0;
        uint64_t input_ln = 0, post_ln = 0, q_norm = 0, k_norm = 0;
        uint64_t base_a = 0, base_m = 0;
    };

    bool create_pipelines() {
        using namespace qc::vk_qwen4_spv;
        return vk_->make_pipe(kSpvVkDf2Q40Gemv, kSpvVkDf2Q40GemvSize, sizeof(PcDf2Q40),    pl_q40_,     pipe_q40_) &&
               vk_->make_pipe_with_pl(kSpvVkDf2Q40GemvB5, kSpvVkDf2Q40GemvB5Size, pl_q40_, pipe_q40_b5_) &&
               vk_->make_pipe_with_pl(kSpvVkDf2Q40GemvB6, kSpvVkDf2Q40GemvB6Size, pl_q40_, pipe_q40_b6_) &&
               vk_->make_pipe(kSpvVkDf2QuantQ8, kSpvVkDf2QuantQ8Size, sizeof(PcDf2Quant),  pl_quant_,   pipe_quant_) &&
               vk_->make_pipe(kSpvVkDf2Conv2,   kSpvVkDf2Conv2Size,   sizeof(PcDf2Conv2),  pl_conv2_,   pipe_conv2_) &&
               vk_->make_pipe(kSpvVkDf2QkRope,  kSpvVkDf2QkRopeSize,  sizeof(PcDf2QkRope), pl_qk_rope_, pipe_qk_rope_) &&
               vk_->make_pipe(kSpvVkDf2Attn,    kSpvVkDf2AttnSize,    sizeof(PcDf2Attn),   pl_attn_,    pipe_attn_) &&
               vk_->make_pipe(kSpvVkDf2Topk,    kSpvVkDf2TopkSize,    sizeof(PcDf2Topk),   pl_topk_,    pipe_topk_);
    }

    bool alloc_scratch_and_io() {
        size_t off = 0u;
        auto add = [&](size_t bytes) -> size_t {
            const size_t r = off;
            off += ((std::max<size_t>(bytes, 64u) + 255u) / 256u) * 256u;
            return r;
        };
        const size_t MB = static_cast<size_t>(kMaxRows);
        off_anchor_emb_ = add(static_cast<size_t>(H_) * 4u);
        off_ctx_taps_   = add(static_cast<size_t>(kMaxCtxQ) * tap_k_ * 4u);
        off_ctx_pos_    = add(static_cast<size_t>(kMaxCtxQ) * 4u);
        off_h_          = add(MB * H_ * 4u);
        off_xn_         = add(MB * H_ * 4u);
        off_fn_         = add(MB * H_ * 4u);
        off_dyn_        = add(MB * dyn_cols_ * 4u);
        off_q_          = add(MB * q_dim_ * 4u);
        off_k_          = add(MB * kv_dim_ * 4u);
        off_v_          = add(MB * kv_dim_ * 4u);
        off_ao_         = add(MB * q_dim_ * 4u);
        off_o_          = add(MB * H_ * 4u);
        off_gate_       = add(MB * I_ * 4u);
        off_up_         = add(MB * I_ * 4u);
        off_mlp_        = add(MB * H_ * 4u);
        off_xq_         = add(MB * max_nb_ * 32u);
        off_xm_         = add(MB * max_nb_ * 8u);
        off_hsel_       = add(static_cast<size_t>(kMaxDrafts) * std::max(1, rank_) * 4u);
        off_part_v_     = add(static_cast<size_t>(kMaxDrafts) * 64u * kTopK * 4u);
        off_part_t_     = add(static_cast<size_t>(kMaxDrafts) * 64u * kTopK * 4u);
        off_top_v_      = add(static_cast<size_t>(kMaxDrafts) * kTopK * 4u);
        off_top_t_      = add(static_cast<size_t>(kMaxDrafts) * kTopK * 4u);

        if (!vk_->alloc_buf(off, true, false, scratch_buf_)) return false;

        // Upload buffer sized to hold kCtxSuper prefill rows (e.g. 64 * 40 KB = 2.56 MiB!)
        const size_t up_bytes = static_cast<size_t>(kCtxSuper) * tap_k_ * 4u +
                                static_cast<size_t>(H_) * 4u + 1024u;
        if (!vk_->alloc_buf(up_bytes, vk_->is_uma_, /*cached=*/false, upload_buf_)) return false;

        // Readback buffer (HOST_CACHED): top_v + top_t + hsel + fn_all (~150 KB total!)
        const size_t rb_bytes = 2u * static_cast<size_t>(kMaxDrafts) * kTopK * 4u +
                                static_cast<size_t>(kMaxDrafts) * std::max(1, rank_) * 4u +
                                MB * H_ * 4u + 1024u;
        if (!vk_->alloc_buf(rb_bytes, vk_->is_uma_, /*cached=*/true, readback_buf_)) return false;
        return true;
    }

    inline void cmd_barrier() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        vk_->vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void cmd_barrier_transfer_to_compute() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        vk_->vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void cmd_barrier_compute_to_transfer() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_TRANSFER_READ_BIT };
        vk_->vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void cmd_barrier_compute_to_transfer_write() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_TRANSFER_WRITE_BIT };
        vk_->vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void record_q40_gemv(uint64_t w_bda, uint64_t xq_bda, uint64_t xm_bda, uint64_t y_bda,
                                uint32_t N, uint32_t K, uint32_t B,
                                uint32_t y_stride = 0u, uint32_t y_col_off = 0u) {
        const uint32_t gx = (N + 15u) >> 4u;
        const uint32_t nb = K >> 5u;
        const uint32_t ys = (y_stride > 0u) ? y_stride : N;
        for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
            const uint32_t bn = std::min<uint32_t>(8u, B - b0);
            VkPipeline p = (bn <= 5u) ? pipe_q40_b5_ : ((bn == 6u) ? pipe_q40_b6_ : pipe_q40_);
            vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
            PcDf2Q40 pc {
                w_bda,
                xq_bda + static_cast<uint64_t>(b0) * nb * 32u,
                xm_bda + static_cast<uint64_t>(b0) * nb * 8u,
                y_bda  + static_cast<uint64_t>(b0) * ys * 4u,
                N, K, bn, y_stride, y_col_off, 0u
            };
            vk_->vkCmdPushConstants_(cmd_, pl_q40_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk_->vkCmdDispatch_(cmd_, gx, 1u, 1u);
        }
    }

    inline void record_ring_maint(uint32_t trunc_pos, bool is_reset) {
        PcDf2QkRope pc {};
        pc.rpos_ptr = ring_pos_buf_.bda;
        pc.pos0     = trunc_pos;
        pc.mode     = 2u;
        pc.flags    = is_reset ? 1u : 0u;
        pc.kRing    = static_cast<uint32_t>(kRing);
        vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qk_rope_);
        vk_->vkCmdPushConstants_(cmd_, pl_qk_rope_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vk_->vkCmdDispatch_(cmd_, (static_cast<uint32_t>(kRing) + 127u) >> 7u, 1u, 1u);
    }

    // Record fc + hidden_norm + L x (k_proj, v_proj, k_norm + NeoX RoPE -> FP16 ring) for nc in 1..8 rows!
    void record_ctx_chunk(uint64_t taps_bda, uint64_t pos_arr_bda, uint32_t pos0, uint32_t nc) {
        const uint64_t sb = scratch_buf_.bda;
        const uint64_t bda_xq  = sb + off_xq_;
        const uint64_t bda_xm  = sb + off_xm_;
        const uint64_t bda_fcy = sb + off_o_;
        const uint64_t bda_kc  = sb + off_k_;
        const uint64_t bda_vc  = sb + off_v_;
        const uint32_t uH   = static_cast<uint32_t>(H_);
        const uint32_t uTk  = static_cast<uint32_t>(tap_k_);
        const uint32_t uKv  = static_cast<uint32_t>(kv_dim_);

        // 1. Quantize taps -> fc.weight [H, tap_k] -> bda_fcy
        {
            PcDf2Quant pc { taps_bda, 0u, 0u, 0u, 0u, bda_xq, bda_xm, nc, uTk, 0u, eps_ };
            vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_);
            vk_->vkCmdPushConstants_(cmd_, pl_quant_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk_->vkCmdDispatch_(cmd_, ((uTk >> 5u) + 3u) >> 2u, nc, 1u);
        }
        cmd_barrier();
        record_q40_gemv(fc_bda_, bda_xq, bda_xm, bda_fcy, uH, uTk, nc);
        cmd_barrier();

        // 2. Fused hidden_norm + PreQ8_0_32 quantize (reused across all L layers!)
        {
            PcDf2Quant pc { bda_fcy, hidden_norm_bda_, 0u, 0u, 0u, bda_xq, bda_xm, nc, uH, 2u, eps_ };
            vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_);
            vk_->vkCmdPushConstants_(cmd_, pl_quant_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk_->vkCmdDispatch_(cmd_, nc, 1u, 1u);
        }
        cmd_barrier();

        // 3. Per-layer CONCURRENT k_proj + v_proj -> k_norm + NeoX RoPE + FP16 ring write
        for (int l = 0; l < L_; ++l) {
            const auto & ly = layers_[static_cast<size_t>(l)];
            record_q40_gemv(ly.wk, bda_xq, bda_xm, bda_kc, uKv, uH, nc);
            record_q40_gemv(ly.wv, bda_xq, bda_xm, bda_vc, uKv, uH, nc);
            cmd_barrier();
            {
                const uint64_t kr_l = kring_buf_.bda + static_cast<uint64_t>(l) * ring_layer_bytes_;
                const uint64_t vr_l = vring_buf_.bda + static_cast<uint64_t>(l) * ring_layer_bytes_;
                const uint32_t ring_flags = ((l + 1 == L_) ? 1u : 0u) | (use_sink_ring() ? 0u : 2u);
                PcDf2QkRope pc {
                    bda_kc, bda_vc, kr_l, ly.k_norm, vr_l, ring_pos_buf_.bda,
                    rope_m_bda_, rope_r_bda_, pos_arr_bda,
                    nc, static_cast<uint32_t>(NH_), static_cast<uint32_t>(NKV_),
                    pos0, 1u, ring_flags, static_cast<uint32_t>(kRing), eps_
                };
                vk_->vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qk_rope_);
                vk_->vkCmdPushConstants_(cmd_, pl_qk_rope_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk_->vkCmdDispatch_(cmd_, nc * static_cast<uint32_t>(NKV_), 1u, 1u);
            }
            cmd_barrier();
        }
    }

    void flush_pending_ops() {
        if (!ready_) return;
        if (!pending_reset_ && pending_trunc_pos_ < 0 && pending_ctx_n_ == 0) return;

        const bool use_zc = (pending_ctx_n_ > 0 && gpu_tap_fast_ &&
                             vk_->taps_gen() == gpu_tap_gen_ && vk_->taps_bda() != 0u);
        const size_t pos_bytes = (pending_ctx_n_ > 0) ? (static_cast<size_t>(pending_ctx_n_) * 4u) : 0u;
        const size_t tap_bytes = (pending_ctx_n_ > 0 && !use_zc)
                               ? (static_cast<size_t>(pending_ctx_n_) * tap_k_ * 4u) : 0u;
        uint8_t * up = static_cast<uint8_t *>(upload_buf_.map);
        if (pos_bytes > 0u) std::memcpy(up, pending_ctx_pos_.data(), pos_bytes);
        const size_t up_off_tap = ((pos_bytes + 63u) / 64u) * 64u;
        if (tap_bytes > 0u) std::memcpy(up + up_off_tap, pending_ctx_taps_.data(), tap_bytes);

        vk_->vkResetFences_(vk_->dev_, 1, &fence_);
        vk_->vkResetCommandBuffer_(cmd_, 0);
        VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vk_->vkBeginCommandBuffer_(cmd_, &bi);

        if (pos_bytes > 0u) {
            VkBufferCopy c0 { 0u, off_ctx_pos_, pos_bytes };
            vk_->vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &c0);
        }
        if (tap_bytes > 0u) {
            VkBufferCopy c1 { up_off_tap, off_ctx_taps_, tap_bytes };
            vk_->vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &c1);
        }
        if (pos_bytes > 0u || tap_bytes > 0u) cmd_barrier_transfer_to_compute();

        if (pending_reset_) {
            record_ring_maint(0u, true);
            cmd_barrier();
        } else if (pending_trunc_pos_ >= 0) {
            record_ring_maint(static_cast<uint32_t>(pending_trunc_pos_), false);
            cmd_barrier();
        }
        if (pending_ctx_n_ > 0) {
            const uint64_t tsrc = use_zc ? vk_->taps_bda() : (scratch_buf_.bda + off_ctx_taps_);
            record_ctx_chunk(tsrc, scratch_buf_.bda + off_ctx_pos_, 0u, static_cast<uint32_t>(pending_ctx_n_));
        }

        vk_->vkEndCommandBuffer_(cmd_);
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
        vk_->vkQueueSubmit_(vk_->queue_, 1, &si, fence_);
        vk_->vkWaitForFences_(vk_->dev_, 1, &fence_, VK_TRUE, UINT64_MAX);

        pending_reset_ = false;
        pending_trunc_pos_ = -1;
        pending_ctx_n_ = 0;
        gpu_tap_fast_ = false;
    }

    // Immediate GPU prefill context update in kCtxSuper (64)-row super-batches (<= 8 chunks of B=8 per submit!)
    void run_context_immediate(const float * taps, int n_rows, int pos0) {
        const auto tp0 = prof_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (int s0 = 0; s0 < n_rows; s0 += kCtxSuper) {
            const int sn = std::min(kCtxSuper, n_rows - s0);
            const size_t sbytes = static_cast<size_t>(sn) * tap_k_ * 4u;
            std::memcpy(upload_buf_.map, taps + static_cast<size_t>(s0) * tap_k_, sbytes);

            vk_->vkResetFences_(vk_->dev_, 1, &fence_);
            vk_->vkResetCommandBuffer_(cmd_, 0);
            VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            vk_->vkBeginCommandBuffer_(cmd_, &bi);

            for (int c0 = 0; c0 < sn; c0 += kMaxCtxQ) {
                const int cn = std::min(kMaxCtxQ, sn - c0);
                const size_t coff = static_cast<size_t>(c0) * tap_k_ * 4u;
                const size_t clen = static_cast<size_t>(cn) * tap_k_ * 4u;
                if (c0 > 0) cmd_barrier_compute_to_transfer_write();
                VkBufferCopy cp { coff, off_ctx_taps_, clen };
                vk_->vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &cp);
                cmd_barrier_transfer_to_compute();
                record_ctx_chunk(scratch_buf_.bda + off_ctx_taps_, 0u,
                                 static_cast<uint32_t>(pos0 + s0 + c0), static_cast<uint32_t>(cn));
            }

            vk_->vkEndCommandBuffer_(cmd_);
            VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
            vk_->vkQueueSubmit_(vk_->queue_, 1, &si, fence_);
            vk_->vkWaitForFences_(vk_->dev_, 1, &fence_, VK_TRUE, UINT64_MAX);
        }
        if (prof_enabled_) {
            prof_ctx_imm_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            ++prof_ctx_imm_;
        }
    }

    void copy_buf_sync(const Qwen4VkDecode::Buf & src, size_t src_off,
                       const Qwen4VkDecode::Buf & dst, size_t dst_off, size_t nbytes) {
        vk_->vkResetFences_(vk_->dev_, 1, &fence_);
        vk_->vkResetCommandBuffer_(cmd_, 0);
        VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vk_->vkBeginCommandBuffer_(cmd_, &bi);
        VkBufferCopy c { src_off, dst_off, nbytes };
        vk_->vkCmdCopyBuffer_(cmd_, src.buf, dst.buf, 1, &c);
        vk_->vkEndCommandBuffer_(cmd_);
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
        vk_->vkQueueSubmit_(vk_->queue_, 1, &si, fence_);
        vk_->vkWaitForFences_(vk_->dev_, 1, &fence_, VK_TRUE, UINT64_MAX);
    }

    void upload_via_stage(const Qwen4VkDecode::Buf & dst, size_t dst_off, const void * src, size_t nbytes) {
        const auto * p = static_cast<const uint8_t *>(src);
        size_t done = 0u;
        while (done < nbytes) {
            const size_t ch = std::min(stage_.sz, nbytes - done);
            std::memcpy(stage_.map, p + done, ch);
            copy_buf_sync(stage_, 0u, dst, dst_off + done, ch);
            done += ch;
        }
    }

    bool try_import_host_slices(const void * base_ptr, size_t total_bytes) {
#if defined(VK_EXT_external_memory_host)
        if (!vk_->has_ext_host_mem_ || !vk_->vkGetMemoryHostPointerPropertiesEXT_ || !base_ptr || total_bytes == 0u) {
            return false;
        }
        const size_t align = std::max<size_t>(vk_->host_mem_align_, 4096u);
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(base_ptr);
        if ((p0 & (align - 1u)) != 0u) return false;
        const size_t max_slice = (kSlabBytes / align) * align;
        size_t off = 0u;
        while (off < total_bytes) {
            const size_t sz = (std::min(max_slice, total_bytes - off) / align) * align;
            if (sz == 0u) break;
            void * hp = reinterpret_cast<void *>(p0 + off);
            VkMemoryHostPointerPropertiesEXT hpp {
                VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT, nullptr, 0
            };
            if (vk_->vkGetMemoryHostPointerPropertiesEXT_(
                    vk_->dev_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, hp, &hpp) != VK_SUCCESS ||
                hpp.memoryTypeBits == 0u) {
                for (auto & s : imported_slices_) vk_->free_buf(s.buf);
                imported_slices_.clear();
                return false;
            }
            VkExternalMemoryBufferCreateInfo embci {
                VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
            };
            VkBufferCreateInfo bci {
                VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &embci, 0, sz,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr
            };
            Qwen4VkDecode::Buf sb {};
            sb.sz = sz;
            if (vk_->vkCreateBuffer_(vk_->dev_, &bci, nullptr, &sb.buf) != VK_SUCCESS) {
                for (auto & s : imported_slices_) vk_->free_buf(s.buf);
                imported_slices_.clear();
                return false;
            }
            VkMemoryRequirements mr {};
            vk_->vkGetBufferMemoryRequirements_(vk_->dev_, sb.buf, &mr);
            const uint32_t valid_bits = mr.memoryTypeBits & hpp.memoryTypeBits;
            uint32_t mt = vk_->find_mem_type(valid_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            if (mt == UINT32_MAX) mt = vk_->find_mem_type(valid_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            if (mt == UINT32_MAX) {
                vk_->vkDestroyBuffer_(vk_->dev_, sb.buf, nullptr);
                for (auto & s : imported_slices_) vk_->free_buf(s.buf);
                imported_slices_.clear();
                return false;
            }
            VkImportMemoryHostPointerInfoEXT imp {
                VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, nullptr,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, hp
            };
            VkMemoryAllocateFlagsInfo afi {
                VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &imp,
                VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0
            };
            VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, sz, mt };
            if (vk_->vkAllocateMemory_(vk_->dev_, &mai, nullptr, &sb.mem) != VK_SUCCESS ||
                vk_->vkBindBufferMemory_(vk_->dev_, sb.buf, sb.mem, 0) != VK_SUCCESS) {
                vk_->free_buf(sb);
                for (auto & s : imported_slices_) vk_->free_buf(s.buf);
                imported_slices_.clear();
                return false;
            }
            VkBufferDeviceAddressInfo bdai { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sb.buf };
            sb.bda = vk_->vkGetBufferDeviceAddress_(vk_->dev_, &bdai);
            if (sb.bda == 0u) {
                vk_->free_buf(sb);
                for (auto & s : imported_slices_) vk_->free_buf(s.buf);
                imported_slices_.clear();
                return false;
            }
            imported_slices_.push_back({ p0 + off, p0 + off + sz, sb });
            off += sz;
        }
        return !imported_slices_.empty();
#else
        (void)base_ptr; (void)total_bytes;
        return false;
#endif
    }

    uint64_t resolve_imported_bda(const void * ptr, size_t nbytes) const {
        if (!ptr || imported_slices_.empty()) return 0u;
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t pend = p + nbytes;
        for (const auto & s : imported_slices_) {
            if (p >= s.host_lo && pend <= s.host_hi) {
                return s.buf.bda + static_cast<uint64_t>(p - s.host_lo);
            }
        }
        return 0u;
    }

    Qwen4VkDecode * vk_ = nullptr;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;

    VkPipelineLayout pl_q40_{}, pl_quant_{}, pl_conv2_{}, pl_qk_rope_{}, pl_attn_{}, pl_topk_{};
    VkPipeline pipe_q40_{}, pipe_q40_b5_{}, pipe_q40_b6_{}, pipe_quant_{}, pipe_conv2_{}, pipe_qk_rope_{}, pipe_attn_{}, pipe_topk_{};

    bool ready_ = false;
    bool weights_in_vram_ = true;
    bool has_gpu_draft_head_ = false;
    int  draft_head_rows_ = 0;

    int H_ = 2048, L_ = 5, NH_ = 16, NKV_ = 2, HD_ = 128, I_ = 6144;
    int window_ = 2048, block_size_ = 8, group_ = 16, rank_ = 0, n_taps_ = 5;
    int tap_k_ = 10240, dyn_cols_ = 512, q_dim_ = 2048, kv_dim_ = 256, max_nb_ = 320;
    float eps_ = 1e-6f;
    bool no_selector_ = true;

    Qwen4VkDecode::SlabPool w_pool_;
    std::vector<Qwen4VkDecode::ImportedSlice> imported_slices_;
    uint64_t fc_bda_ = 0, hidden_norm_bda_ = 0, final_norm_bda_ = 0, mask_emb_bda_ = 0;
    uint64_t sel_proj_bda_ = 0, rope_m_bda_ = 0, rope_r_bda_ = 0;
    std::vector<LayerGpu> layers_;

    Qwen4VkDecode::Buf draft_head_buf_, draft_head_ids_buf_, logits_buf_;
    Qwen4VkDecode::Buf kring_buf_, vring_buf_, ring_pos_buf_;
    size_t ring_layer_bytes_ = 0;

    Qwen4VkDecode::Buf scratch_buf_, upload_buf_, readback_buf_, debug_lg_rb_, stage_;
    size_t off_anchor_emb_{}, off_ctx_taps_{}, off_ctx_pos_{};
    size_t off_h_{}, off_xn_{}, off_fn_{}, off_dyn_{};
    size_t off_q_{}, off_k_{}, off_v_{}, off_ao_{}, off_o_{};
    size_t off_gate_{}, off_up_{}, off_mlp_{};
    size_t off_xq_{}, off_xm_{}, off_hsel_{};
    size_t off_part_v_{}, off_part_t_{}, off_top_v_{}, off_top_t_{};

    std::vector<float> pending_ctx_taps_;
    std::vector<int32_t> pending_ctx_pos_;
    int pending_ctx_n_ = 0;
    bool pending_reset_ = true;
    int pending_trunc_pos_ = -1;
    bool gpu_tap_fast_ = false;
    uint64_t gpu_tap_gen_ = 0;

    int prof_enabled_ = 0;
    uint64_t prof_rounds_ = 0, prof_zc_taps_ = 0, prof_ctx_imm_ = 0;
    double prof_gpu_ms_ = 0.0, prof_ctx_imm_ms_ = 0.0;
};

#else

class Qwen4VkDflash2 {
public:
    static constexpr int kMaxDrafts = 15;
    static constexpr int kTopK = 16;
    struct InitParams { struct LayerSrc {}; std::vector<LayerSrc> layers; };
    bool ready() const { return false; }
    bool has_gpu_draft_head() const { return false; }
    int draft_head_rows() const { return 0; }
    bool init(Qwen4VkDecode *, const InitParams &) { return false; }
    bool sync_draft_head(const PackedQ4_0 &, const std::vector<int32_t> &) { return false; }
    void reset() {}
    void truncate(int) {}
    void update_context(const float *, int, int) {}
    bool draft_forward(const float *, int, int, int, bool,
                       float [kMaxDrafts][kTopK], int32_t [kMaxDrafts][kTopK],
                       float * = nullptr, float * = nullptr, float * = nullptr) { return false; }
    void shutdown() {}
};

#endif // QC_HAS_VULKAN

} // namespace qc
