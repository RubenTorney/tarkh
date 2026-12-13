// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#include "kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace qc {

// Lazy 512-token paged Head-Major KV cache with:
//   - Hot RAM pages in Q8_0 (136 B/head/tok)
//   - Optional Cold UFS/NVMe NAND spill pages in Q8_0 OR compressed Q4_0 (72 B/head/tok = -47%!)
//   - Compact 128-token Quest exact min/max bounding-box landmarks in RAM (16.9 MiB @ 128k!)
//   - Streaming binary snapshot save/restore.
class PagedKvStore {
public:
    static constexpr int kPageShift   = 9;
    static constexpr int kPageSize    = 1 << kPageShift; // 512 tokens/page
    static constexpr int kPageMask    = kPageSize - 1;
    static constexpr int kQuestShift  = 7;
    static constexpr int kQuestSize   = 1 << kQuestShift; // 128 tokens/Quest block
    static constexpr int kQuestMask   = kQuestSize - 1;

    PagedKvStore() = default;
    ~PagedKvStore() { cleanup(); }
    PagedKvStore(const PagedKvStore &) = delete;
    PagedKvStore & operator=(const PagedKvStore &) = delete;

    void init(int n_layer, const std::vector<bool> & is_swa, int max_ctx, int n_swa,
              int n_head_kv, int n_head_dim, const std::string & spill_dir = "",
              int ram_hot_tokens = 8192, bool cold_q4 = false, bool enable_quest = false) {
        cleanup();
        n_layer_ = n_layer;
        n_head_kv_ = n_head_kv;
        n_head_dim_ = n_head_dim;
        blocks_per_head_ = static_cast<size_t>(n_head_dim / 32);
        slot_blocks_ = static_cast<size_t>(n_head_kv) * blocks_per_head_;
        page_blocks_ = static_cast<size_t>(kPageSize) * slot_blocks_;
        page_bytes_q8_ = page_blocks_ * sizeof(BlockQ8_0);
        page_bytes_q4_ = page_blocks_ * sizeof(BlockQ4_0);
        const long sys_pg = ::sysconf(_SC_PAGESIZE);
        os_page_sz_ = (sys_pg > 0) ? static_cast<size_t>(sys_pg) : size_t(4096);
        const size_t align_mask = os_page_sz_ - 1u;
        spill_stride_q8_ = (page_bytes_q8_ + align_mask) & ~align_mask;
        spill_stride_q4_ = (page_bytes_q4_ + align_mask) & ~align_mask;
        ram_hot_pages_ = std::max(1, (ram_hot_tokens + kPageSize - 1) / kPageSize);
        spill_dir_ = spill_dir;
        cold_q4_ = cold_q4;
        enable_quest_ = enable_quest;

        cap_.resize(static_cast<size_t>(n_layer));
        is_swa_ = is_swa;
        pages_k_.assign(static_cast<size_t>(n_layer), {});
        pages_v_.assign(static_cast<size_t>(n_layer), {});
        page_is_spill_.assign(static_cast<size_t>(n_layer), {});
        page_is_q4_.assign(static_cast<size_t>(n_layer), {});
        page_stride_.assign(static_cast<size_t>(n_layer), {});

        quest_lm_.assign(static_cast<size_t>(n_layer), {});
        quest_cur_blk_.assign(static_cast<size_t>(n_layer), std::vector<int>(static_cast<size_t>(n_head_kv), -1));
        quest_cur_min_.assign(static_cast<size_t>(n_layer), std::vector<float>(static_cast<size_t>(n_head_kv * 128), 1e30f));
        quest_cur_max_.assign(static_cast<size_t>(n_layer), std::vector<float>(static_cast<size_t>(n_head_kv * 128), -1e30f));

        size_t q_bytes = 0u;
        for (int il = 0; il < n_layer; ++il) {
            cap_[il] = is_swa[il] ? std::min(max_ctx, n_swa) : max_ctx;
            const int n_pages = (cap_[il] + kPageSize - 1) / kPageSize;
            pages_k_[il].assign(static_cast<size_t>(n_pages), nullptr);
            pages_v_[il].assign(static_cast<size_t>(n_pages), nullptr);
            page_is_spill_[il].assign(static_cast<size_t>(n_pages), false);
            page_is_q4_[il].assign(static_cast<size_t>(n_pages), false);
            page_stride_[il].assign(static_cast<size_t>(n_pages), 0);
            if (enable_quest_ && !is_swa[il] && n_head_dim == 128) {
                const int n_qblks = (cap_[il] + kQuestSize - 1) / kQuestSize;
                quest_lm_[il].resize(static_cast<size_t>(n_head_kv) * static_cast<size_t>(n_qblks));
                q_bytes += quest_lm_[il].size() * sizeof(QuestLandmark);
            }
        }
        quest_ram_bytes_cached_.store(q_bytes, std::memory_order_relaxed);
    }

    int cap(int il) const { return cap_[il]; }
    int n_layer() const { return n_layer_; }
    bool cold_q4() const { return cold_q4_; }
    bool quest_enabled() const { return enable_quest_; }
    size_t ram_bytes() const noexcept {
        return ram_bytes_alloc_.load(std::memory_order_relaxed) +
               quest_ram_bytes_cached_.load(std::memory_order_relaxed);
    }
    size_t spill_bytes() const noexcept {
        return spill_bytes_alloc_.load(std::memory_order_relaxed);
    }
    size_t quest_ram_bytes() const noexcept {
        return quest_ram_bytes_cached_.load(std::memory_order_relaxed);
    }

    bool is_page_q4(int il, int pg) const { return page_is_q4_[il][pg]; }

    // Ensure the page containing `slot` is allocated (Hot RAM Q8_0 or Cold UFS spill Q8_0/Q4_0).
    void ensure_slot(int il, int slot) {
        if (il < 0 || il >= n_layer_ || slot < 0 || slot >= cap_[il]) {
            throw std::out_of_range("PagedKvStore::ensure_slot out of range");
        }
        const int pg = slot >> kPageShift;
        if (pages_k_[il][pg] != nullptr) return;
        const bool is_cold = (!is_swa_[il] && pg >= ram_hot_pages_);
        const bool use_q4 = (is_cold && cold_q4_);
        const size_t pbytes = use_q4 ? page_bytes_q4_ : page_bytes_q8_;
        const size_t stride = use_q4 ? spill_stride_q4_ : spill_stride_q8_;

        if (is_cold && !spill_dir_.empty() && open_spill_fd()) {
            void * pk = alloc_spill_page(stride);
            void * pv = pk ? alloc_spill_page(stride) : nullptr;
            if (pk && pv) {
                pages_k_[il][pg] = pk;
                pages_v_[il][pg] = pv;
                page_is_spill_[il][pg] = true;
                page_is_q4_[il][pg] = use_q4;
                page_stride_[il][pg] = stride;
                spill_bytes_alloc_.fetch_add(2 * stride, std::memory_order_relaxed);
                return;
            }
            // Note: slab-owned spill mappings are released cleanly in cleanup(); do not munmap sub-slices.
        }
        pages_k_[il][pg] = alloc_ram_page(pbytes);
        pages_v_[il][pg] = alloc_ram_page(pbytes);
        page_is_spill_[il][pg] = false;
        page_is_q4_[il][pg] = use_q4;
        page_stride_[il][pg] = pbytes;
        ram_bytes_alloc_.fetch_add(2 * pbytes, std::memory_order_relaxed);
    }

    // Head-major contiguous page pointers: [hkv][slot_in_page][blocks_per_head]
    BlockQ8_0 * k_ptr(int il, int slot, int hkv) const {
        const int pg = slot >> kPageShift;
        const int off = slot & kPageMask;
        return static_cast<BlockQ8_0 *>(pages_k_[il][pg]) +
               (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * blocks_per_head_;
    }

    BlockQ8_0 * v_ptr(int il, int slot, int hkv) const {
        const int pg = slot >> kPageShift;
        const int off = slot & kPageMask;
        return static_cast<BlockQ8_0 *>(pages_v_[il][pg]) +
               (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * blocks_per_head_;
    }

    BlockQ4_0 * k_ptr_q4(int il, int slot, int hkv) const {
        const int pg = slot >> kPageShift;
        const int off = slot & kPageMask;
        return static_cast<BlockQ4_0 *>(pages_k_[il][pg]) +
               (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * blocks_per_head_;
    }

    BlockQ4_0 * v_ptr_q4(int il, int slot, int hkv) const {
        const int pg = slot >> kPageShift;
        const int off = slot & kPageMask;
        return static_cast<BlockQ4_0 *>(pages_v_[il][pg]) +
               (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * blocks_per_head_;
    }

    const BlockQ8_0 * k_page_head(int il, int pg, int hkv) const {
        return static_cast<const BlockQ8_0 *>(pages_k_[il][pg]) + static_cast<size_t>(hkv) * kPageSize * blocks_per_head_;
    }

    const BlockQ8_0 * v_page_head(int il, int pg, int hkv) const {
        return static_cast<const BlockQ8_0 *>(pages_v_[il][pg]) + static_cast<size_t>(hkv) * kPageSize * blocks_per_head_;
    }

    const BlockQ4_0 * k_page_head_q4(int il, int pg, int hkv) const {
        return static_cast<const BlockQ4_0 *>(pages_k_[il][pg]) + static_cast<size_t>(hkv) * kPageSize * blocks_per_head_;
    }

    const BlockQ4_0 * v_page_head_q4(int il, int pg, int hkv) const {
        return static_cast<const BlockQ4_0 *>(pages_v_[il][pg]) + static_cast<size_t>(hkv) * kPageSize * blocks_per_head_;
    }

    // Unified write: quantizes K/V into Q8_0 (hot) or Q4_0 (cold) AND updates 128-token Quest landmark!
    void write_kv(int il, int slot, int hkv, const float * k_f32, const float * v_f32) {
        const int pg = slot >> kPageShift;
        if (page_is_q4_[il][pg]) {
            quantize_q4_0(k_f32, k_ptr_q4(il, slot, hkv), n_head_dim_);
            quantize_q4_0(v_f32, v_ptr_q4(il, slot, hkv), n_head_dim_);
        } else {
            quantize_q8_0(k_f32, k_ptr(il, slot, hkv), n_head_dim_);
            quantize_q8_0(v_f32, v_ptr(il, slot, hkv), n_head_dim_);
        }
        if (enable_quest_ && !quest_lm_[il].empty()) {
            const int blk = slot >> kQuestShift;
            float * mn = quest_cur_min_[il].data() + static_cast<size_t>(hkv) * 128;
            float * mx = quest_cur_max_[il].data() + static_cast<size_t>(hkv) * 128;
            if (quest_cur_blk_[il][hkv] != blk || (slot & kQuestMask) == 0) {
                quest_cur_blk_[il][hkv] = blk;
                for (int i = 0; i < 128; ++i) { mn[i] = k_f32[i]; mx[i] = k_f32[i]; }
            } else {
                for (int i = 0; i < 128; ++i) {
                    if (k_f32[i] < mn[i]) mn[i] = k_f32[i];
                    if (k_f32[i] > mx[i]) mx[i] = k_f32[i];
                }
            }
            const int n_qblks = (cap_[il] + kQuestSize - 1) / kQuestSize;
            quest_landmark_from_minmax(mn, mx, quest_lm_[il][static_cast<size_t>(hkv) * n_qblks + blk]);
        }
        // When the last token of a cold spilled page is written (and last KV head finishes),
        // flush asynchronously to NAND and hint kernel not to keep cold KV in RAM over hot MoE weights!
        if ((slot & kPageMask) == kPageMask && hkv == n_head_kv_ - 1 && page_is_spill_[il][pg]) {
            ::msync(pages_k_[il][pg], page_stride_[il][pg], MS_ASYNC);
            ::msync(pages_v_[il][pg], page_stride_[il][pg], MS_ASYNC);
            ::madvise(pages_k_[il][pg], page_stride_[il][pg], MADV_DONTNEED);
            ::madvise(pages_v_[il][pg], page_stride_[il][pg], MADV_DONTNEED);
        }
    }

    const QuestLandmark * quest_landmarks(int il, int hkv) const {
        if (quest_lm_[il].empty()) return nullptr;
        const int n_qblks = (cap_[il] + kQuestSize - 1) / kQuestSize;
        return quest_lm_[il].data() + static_cast<size_t>(hkv) * n_qblks;
    }

    size_t blocks_per_head() const { return blocks_per_head_; }

    // Populate realistic varied Q8_0 / Q4_0 K/V blocks + Quest landmarks up to `target_pos`.
    void populate_synthetic(int target_pos) {
        std::vector<float> k_bank[16];
        BlockQ8_0 q8_bank[16][4] {};
        BlockQ4_0 q4_bank[16][4] {};
        for (int b = 0; b < 16; ++b) {
            k_bank[b].resize(128);
            for (int i = 0; i < 128; ++i) {
                uint32_t h = static_cast<uint32_t>((b + 1) * 2654435761u ^ (i + 1) * 2246822519u);
                k_bank[b][i] = (static_cast<float>((h >> 24) & 0x3F) - 32.0f) * 0.0625f;
            }
            quantize_q8_0(k_bank[b].data(), q8_bank[b], 128);
            quantize_q4_0(k_bank[b].data(), q4_bank[b], 128);
        }
        // Precompute realistic Quest landmarks for each of 16 block archetypes
        QuestLandmark lm_bank[16] {};
        for (int b = 0; b < 16; ++b) {
            float mn[128], mx[128];
            for (int i = 0; i < 128; ++i) { mn[i] = 1e30f; mx[i] = -1e30f; }
            for (int m = 0; m < 4; ++m) {
                const auto & v = k_bank[(b + m) & 15];
                for (int i = 0; i < 128; ++i) {
                    mn[i] = std::min(mn[i], v[i]);
                    mx[i] = std::max(mx[i], v[i]);
                }
            }
            quest_landmark_from_minmax(mn, mx, lm_bank[b]);
        }

        for (int il = 0; il < n_layer_; ++il) {
            const int n_fill = std::min(target_pos, cap_[il]);
            int done = 0;
            while (done < n_fill) {
                ensure_slot(il, done);
                const int pg = done >> kPageShift;
                const int off = done & kPageMask;
                const int chunk = std::min(n_fill - done, kPageSize - off);
                const bool q4 = page_is_q4_[il][pg];
                for (int hkv = 0; hkv < n_head_kv_; ++hkv) {
                    if (q4) {
                        BlockQ4_0 * pk = static_cast<BlockQ4_0 *>(pages_k_[il][pg]) +
                                         (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * 4;
                        BlockQ4_0 * pv = static_cast<BlockQ4_0 *>(pages_v_[il][pg]) +
                                         (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * 4;
                        for (int s = 0; s < chunk; ++s) {
                            const int idx = (done + s + hkv) & 15;
                            std::memcpy(pk + static_cast<size_t>(s) * 4, q4_bank[idx], 4 * sizeof(BlockQ4_0));
                            std::memcpy(pv + static_cast<size_t>(s) * 4, q4_bank[(idx + 3) & 15], 4 * sizeof(BlockQ4_0));
                        }
                    } else {
                        BlockQ8_0 * pk = static_cast<BlockQ8_0 *>(pages_k_[il][pg]) +
                                         (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * 4;
                        BlockQ8_0 * pv = static_cast<BlockQ8_0 *>(pages_v_[il][pg]) +
                                         (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * 4;
                        for (int s = 0; s < chunk; ++s) {
                            const int idx = (done + s + hkv) & 15;
                            std::memcpy(pk + static_cast<size_t>(s) * 4, q8_bank[idx], 4 * sizeof(BlockQ8_0));
                            std::memcpy(pv + static_cast<size_t>(s) * 4, q8_bank[(idx + 3) & 15], 4 * sizeof(BlockQ8_0));
                        }
                    }
                }
                done += chunk;
            }
            if (enable_quest_ && !quest_lm_[il].empty()) {
                const int n_qblks_cap = (cap_[il] + kQuestSize - 1) / kQuestSize;
                const int n_qblks_fill = (n_fill + kQuestSize - 1) / kQuestSize;
                for (int hkv = 0; hkv < n_head_kv_; ++hkv) {
                    QuestLandmark * lms = quest_lm_[il].data() + static_cast<size_t>(hkv) * n_qblks_cap;
                    for (int b = 0; b < n_qblks_fill; ++b) {
                        lms[b] = lm_bank[(b + hkv) & 15];
                    }
                }
            }
        }
        release_cold_spill_cache();
    }

    // Drop cold spilled pages from Linux page cache so they never evict hot MoE weights from RAM!
    void release_cold_spill_cache() {
#if defined(__linux__)
        if (spill_fd_ >= 0) {
            ::fdatasync(spill_fd_);
            ::posix_fadvise(spill_fd_, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
        for (int il = 0; il < n_layer_; ++il) {
            const int n_pages = static_cast<int>(pages_k_[il].size());
            for (int pg = 0; pg < n_pages; ++pg) {
                if (pages_k_[il][pg] && page_is_spill_[il][pg]) {
                    ::madvise(pages_k_[il][pg], page_stride_[il][pg], MADV_DONTNEED);
                    ::madvise(pages_v_[il][pg], page_stride_[il][pg], MADV_DONTNEED);
                }
            }
        }
    }

    void reset(bool release_excess_ram = true) {
        for (int il = 0; il < n_layer_; ++il) {
            const int n_pages = static_cast<int>(pages_k_[il].size());
            for (int pg = 0; pg < n_pages; ++pg) {
                if (!pages_k_[il][pg]) continue;
                if (page_is_spill_[il][pg]) {
                    ::madvise(pages_k_[il][pg], page_stride_[il][pg], MADV_DONTNEED);
                    ::madvise(pages_v_[il][pg], page_stride_[il][pg], MADV_DONTNEED);
                } else if (release_excess_ram && !is_swa_[il] && pg >= 4) {
                    const size_t pb = page_stride_[il][pg];
                    std::free(pages_k_[il][pg]);
                    std::free(pages_v_[il][pg]);
                    pages_k_[il][pg] = nullptr;
                    pages_v_[il][pg] = nullptr;
                    const size_t cur_rb = ram_bytes_alloc_.load(std::memory_order_relaxed);
                    ram_bytes_alloc_.store((cur_rb >= 2 * pb) ? (cur_rb - 2 * pb) : 0u, std::memory_order_relaxed);
                }
            }
            std::fill(quest_cur_blk_[il].begin(), quest_cur_blk_[il].end(), -1);
        }
    }

    bool save_active(FILE * fp, int pos) const {
        for (int il = 0; il < n_layer_; ++il) {
            const int n_save = std::min(pos, cap_[il]);
            int done = 0;
            while (done < n_save) {
                const int pg = done >> kPageShift;
                const int off = done & kPageMask;
                const int chunk = std::min(n_save - done, kPageSize - off);
                const size_t n_blk = static_cast<size_t>(chunk) * blocks_per_head_;
                if (!pages_k_[il][pg] || !pages_v_[il][pg]) return false;
                const uint8_t q4_flag = page_is_q4_[il][pg] ? 1 : 0;
                if (std::fwrite(&q4_flag, 1, 1, fp) != 1) return false;
                const size_t elem_sz = q4_flag ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
                for (int hkv = 0; hkv < n_head_kv_; ++hkv) {
                    const size_t base = (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * blocks_per_head_;
                    if (std::fwrite(static_cast<const uint8_t *>(pages_k_[il][pg]) + base * elem_sz, elem_sz, n_blk, fp) != n_blk) return false;
                    if (std::fwrite(static_cast<const uint8_t *>(pages_v_[il][pg]) + base * elem_sz, elem_sz, n_blk, fp) != n_blk) return false;
                }
                done += chunk;
            }
        }
        return true;
    }

    bool restore_active(FILE * fp, int pos) {
        for (int il = 0; il < n_layer_; ++il) {
            const int n_load = std::min(pos, cap_[il]);
            int done = 0;
            while (done < n_load) {
                ensure_slot(il, done);
                const int pg = done >> kPageShift;
                const int off = done & kPageMask;
                const int chunk = std::min(n_load - done, kPageSize - off);
                const size_t n_blk = static_cast<size_t>(chunk) * blocks_per_head_;
                uint8_t q4_flag = 0;
                if (std::fread(&q4_flag, 1, 1, fp) != 1) return false;
                if ((q4_flag != 0) != page_is_q4_[il][pg]) return false;
                const size_t elem_sz = q4_flag ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
                for (int hkv = 0; hkv < n_head_kv_; ++hkv) {
                    const size_t base = (static_cast<size_t>(hkv) * kPageSize + static_cast<size_t>(off)) * blocks_per_head_;
                    if (std::fread(static_cast<uint8_t *>(pages_k_[il][pg]) + base * elem_sz, elem_sz, n_blk, fp) != n_blk) return false;
                    if (std::fread(static_cast<uint8_t *>(pages_v_[il][pg]) + base * elem_sz, elem_sz, n_blk, fp) != n_blk) return false;
                }
                done += chunk;
            }
        }
        return true;
    }

private:
    int n_layer_ = 0;
    int n_head_kv_ = 0;
    int n_head_dim_ = 128;
    int ram_hot_pages_ = 16;
    bool cold_q4_ = false;
    bool enable_quest_ = false;
    size_t blocks_per_head_ = 0;
    size_t slot_blocks_ = 0;
    size_t page_blocks_ = 0;
    size_t page_bytes_q8_ = 0;
    size_t page_bytes_q4_ = 0;
    size_t os_page_sz_ = 4096;
    size_t spill_stride_q8_ = 0;
    size_t spill_stride_q4_ = 0;
    std::atomic<size_t> ram_bytes_alloc_{0};
    std::atomic<size_t> spill_bytes_alloc_{0};
    std::atomic<size_t> quest_ram_bytes_cached_{0};

    std::string spill_dir_;
    int spill_fd_ = -1;
    off_t spill_next_off_ = 0;
    struct SpillSlab {
        void * base = nullptr;
        size_t bytes = 0;
        size_t used = 0;
    };
    std::vector<SpillSlab> spill_slabs_;

    std::vector<int> cap_;
    std::vector<bool> is_swa_;
    std::vector<std::vector<void *>> pages_k_;
    std::vector<std::vector<void *>> pages_v_;
    std::vector<std::vector<bool>> page_is_spill_;
    std::vector<std::vector<bool>> page_is_q4_;
    std::vector<std::vector<size_t>> page_stride_;

    // Quest 128-token exact min/max bounding boxes (resident in RAM for full-attention layers only!)
    std::vector<std::vector<QuestLandmark>> quest_lm_;
    std::vector<std::vector<int>> quest_cur_blk_;
    std::vector<std::vector<float>> quest_cur_min_;
    std::vector<std::vector<float>> quest_cur_max_;

    void * alloc_ram_page(size_t bytes) const {
        void * p = nullptr;
        const size_t sz = (bytes + 63u) & ~size_t(63u);
        if (posix_memalign(&p, 64, sz) != 0 || !p) {
            throw std::runtime_error("posix_memalign failed for PagedKvStore");
        }
        return p;
    }

    bool open_spill_fd() {
        if (spill_fd_ >= 0) return true;
        if (spill_dir_.empty()) return false;
        std::string cur;
        cur.reserve(spill_dir_.size());
        for (size_t i = 0; i < spill_dir_.size(); ++i) {
            cur.push_back(spill_dir_[i]);
            if (spill_dir_[i] == '/' && cur.size() > 1) {
                ::mkdir(cur.c_str(), 0700);
            }
        }
        ::mkdir(spill_dir_.c_str(), 0700);
        std::string path = spill_dir_ + "/quanta_kv_" + std::to_string(::getpid()) + ".bin";
        spill_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (spill_fd_ < 0) return false;
        ::unlink(path.c_str());
        spill_next_off_ = 0;
        return true;
    }

    // Slab-mapped spill allocator: maps 32 MiB contiguous file slabs so 256K context uses
    // ~80-110 kernel VMAs instead of 10,000-28,000 individual mmap calls (avoids vm.max_map_count!).
    void * alloc_spill_page(size_t stride) {
        if (stride == 0) return nullptr;
        if (!spill_slabs_.empty()) {
            auto & cur = spill_slabs_.back();
            if (cur.used + stride <= cur.bytes) {
                void * p = static_cast<uint8_t *>(cur.base) + cur.used;
                cur.used += stride;
                return p;
            }
        }
        constexpr size_t kTargetSlabBytes = 32ULL << 20; // 32 MiB
        const size_t pages_per_slab = std::max<size_t>(2u, kTargetSlabBytes / stride);
        size_t slab_bytes = pages_per_slab * stride;
        const off_t off = spill_next_off_;
        if (::ftruncate(spill_fd_, off + static_cast<off_t>(slab_bytes)) != 0) {
            // Tight disk fallback: try a 2-page slab
            slab_bytes = 2u * stride;
            if (::ftruncate(spill_fd_, off + static_cast<off_t>(slab_bytes)) != 0) return nullptr;
        }
        void * base = ::mmap(nullptr, slab_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, spill_fd_, off);
        if (base == MAP_FAILED) return nullptr;
        spill_next_off_ = off + static_cast<off_t>(slab_bytes);
        spill_slabs_.push_back(SpillSlab{base, slab_bytes, stride});
        return base;
    }

    void cleanup() {
        for (int il = 0; il < n_layer_; ++il) {
            for (size_t pg = 0; pg < pages_k_[il].size(); ++pg) {
                if (pages_k_[il][pg] && !page_is_spill_[il][pg]) {
                    std::free(pages_k_[il][pg]);
                }
                if (pages_v_[il][pg] && !page_is_spill_[il][pg]) {
                    std::free(pages_v_[il][pg]);
                }
            }
        }
        for (const auto & sl : spill_slabs_) {
            if (sl.base && sl.base != MAP_FAILED) {
                ::munmap(sl.base, sl.bytes);
            }
        }
        spill_slabs_.clear();
        pages_k_.clear();
        pages_v_.clear();
        page_is_spill_.clear();
        page_is_q4_.clear();
        page_stride_.clear();
        quest_lm_.clear();
        quest_cur_blk_.clear();
        quest_cur_min_.clear();
        quest_cur_max_.clear();
        cap_.clear();
        ram_bytes_alloc_.store(0u, std::memory_order_relaxed);
        spill_bytes_alloc_.store(0u, std::memory_order_relaxed);
        quest_ram_bytes_cached_.store(0u, std::memory_order_relaxed);
        if (spill_fd_ >= 0) {
            ::close(spill_fd_);
            spill_fd_ = -1;
        }
        spill_next_off_ = 0;
    }
};

} // namespace qc
