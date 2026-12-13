// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh / quanta_core
//
// TARKH-MFlashKV-Edge: 16-Token 4 KiB-Aligned Cold KV Store + Exact-LRU Hot Block RAM Pool
// Co-designed with 1-bit TARKH-BinKV (Q4xK1) for zero-page-fault 32K-256K mobile inference.
//
// Guarantees:
//   - 0-ULP bit-exact parity with full-RAM K8V4 and Q8_0 KV caches
//   - 16-token blocks tightly packed in head-major [hkv][t_in_blk][blocks_per_head] layout
//     inside 4096-byte aligned strides (Qwen4 K8V4: 13,312 B -> 16,384 B = 4 x 4 KiB UFS pages)
//   - O(1) intrusive doubly-linked Exact-LRU with sink + recent-frontier pin protection
//   - Lazy backing-file open + immediate unlink() (0 syscalls / 0 temp files for ctx <= hot pool,
//     0 orphan files on crash/SIGKILL)
//   - Zero OS page-cache pollution (::pread / ::pwrite + POSIX_FADV_DONTNEED on Linux/Android,
//     F_NOCACHE on Apple macOS/iOS)
//   - Bit-exact .kvcache token-major save/restore interoperability with full-RAM KvCacheQ8

#pragma once

#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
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

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

namespace qc {

static_assert(sizeof(off_t) >= 8, "MFlashKvStore requires 64-bit off_t (-D_FILE_OFFSET_BITS=64)");

// Parse QUANTA_MFLASH_KV env override:
//   0 / false / off / no  -> force OFF (returns 0)
//   1 / true  / on  / yes -> force ON  (returns 1)
//   unset / empty         -> auto policy (returns -1)
inline int read_mflash_kv_env() noexcept {
    const char * s = std::getenv("QUANTA_MFLASH_KV");
    if (!s || s[0] == '\0') return -1;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 ||
        std::strcmp(s, "FALSE") == 0 || std::strcmp(s, "off") == 0 ||
        std::strcmp(s, "OFF") == 0 || std::strcmp(s, "no") == 0 ||
        std::strcmp(s, "NO") == 0) {
        return 0;
    }
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 ||
        std::strcmp(s, "TRUE") == 0 || std::strcmp(s, "on") == 0 ||
        std::strcmp(s, "ON") == 0 || std::strcmp(s, "yes") == 0 ||
        std::strcmp(s, "YES") == 0) {
        return 1;
    }
    return -1;
}

// Parse optional QUANTA_MFLASH_HOT_BLOCKS env override (>= 8). Returns 0 if unset/invalid.
inline int read_mflash_hot_blocks_env() noexcept {
    const char * s = std::getenv("QUANTA_MFLASH_HOT_BLOCKS");
    if (!s || s[0] == '\0') return 0;
    const long v = std::strtol(s, nullptr, 10);
    return (v >= 8) ? static_cast<int>(v) : 0;
}

// Parse optional QUANTA_MFLASH_BLK_SELECT env override (default 1 = Block-16 co-designed BinKV!).
// Set QUANTA_MFLASH_BLK_SELECT=0 to A/B against scattered token-level BinKV selection.
inline bool read_mflash_blk_select_env() noexcept {
    const char * s = std::getenv("QUANTA_MFLASH_BLK_SELECT");
    if (!s || s[0] == '\0') return true;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 ||
        std::strcmp(s, "FALSE") == 0 || std::strcmp(s, "off") == 0 ||
        std::strcmp(s, "OFF") == 0 || std::strcmp(s, "no") == 0 ||
        std::strcmp(s, "NO") == 0) {
        return false;
    }
    return true;
}

class MFlashKvStore {
public:
    static constexpr int    kBlockShift       = 4;
    static constexpr int    kBlockSize        = 1 << kBlockShift; // 16 tokens/block
    static constexpr int    kBlockMask        = kBlockSize - 1;
    static constexpr size_t kAlignBytes       = 4096u;              // 4 KiB flash page stride
    static constexpr int    kDefaultHotBlocks = 512;                // 512 * 16 = 8,192 tok/layer

    struct Stats {
        uint64_t hits           = 0;
        uint64_t misses         = 0;
        uint64_t evicts_written = 0;
        uint64_t evicts_clean   = 0;
        uint64_t pread_bytes    = 0;
        uint64_t pwrite_bytes   = 0;
        uint64_t prefetch_calls = 0;
        size_t   ram_bytes      = 0;
        size_t   max_ram_bytes  = 0;
        size_t   spill_bytes    = 0;
    };

    MFlashKvStore() = default;
    ~MFlashKvStore() { cleanup(); }
    MFlashKvStore(const MFlashKvStore &) = delete;
    MFlashKvStore & operator=(const MFlashKvStore &) = delete;

    // Compute 4 KiB-aligned stride for one 16-token block (used for RAM/disk budgeting before init).
    static size_t compute_block_stride_bytes(int n_head_kv, int head_dim, bool k8v4) noexcept {
        if (n_head_kv <= 0 || head_dim <= 0) return 0u;
        const size_t nb = static_cast<size_t>(head_dim / 32);
        const size_t k_sec = static_cast<size_t>(n_head_kv) * kBlockSize * nb * sizeof(BlockQ8_0);
        const size_t v_off = (k_sec + 63u) & ~size_t(63u);
        const size_t v_sec = static_cast<size_t>(n_head_kv) * kBlockSize * nb *
                             (k8v4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        return (v_off + v_sec + kAlignBytes - 1u) & ~(kAlignBytes - 1u);
    }

    void init(int n_layer, int max_ctx, int n_head_kv, int head_dim, bool k8v4,
              int hot_blocks_per_layer = kDefaultHotBlocks,
              const std::string & spill_dir = "",
              const std::string & model_dir = "") {
        cleanup();
        if (n_layer <= 0 || max_ctx <= 0 || n_head_kv <= 0 || head_dim <= 0 || (head_dim % 32) != 0) {
            throw std::invalid_argument("MFlashKvStore::init invalid geometry");
        }

        n_layer_         = n_layer;
        max_ctx_         = max_ctx;
        n_head_kv_       = n_head_kv;
        head_dim_        = head_dim;
        blocks_per_head_ = static_cast<size_t>(head_dim / 32);
        k8v4_            = k8v4;

        blocks_per_layer_cap_ = (max_ctx_ + kBlockSize - 1) / kBlockSize;
        const int req_hot     = (hot_blocks_per_layer > 0) ? hot_blocks_per_layer : kDefaultHotBlocks;
        // Clamp hot_blocks_ to [min(8, cap), cap] so small-ctx configs never over-allocate.
        hot_blocks_ = std::min(blocks_per_layer_cap_, std::max(std::min(8, blocks_per_layer_cap_), req_hot));

        // Adaptive pin protection: default 4 sink blocks (64 tok) + 32 recent blocks (512 tok = 2x BinKV local)
        // when hot_blocks_ >= 256, leaving ~476 historical Exact-LRU slots inside an 80 MiB (512-blk) pool!
        sink_blocks_   = std::min(4, std::max(0, hot_blocks_ / 8));
        recent_blocks_ = std::min(32, std::max(1, hot_blocks_ / 8));

        k_tok_bytes_        = blocks_per_head_ * sizeof(BlockQ8_0);
        v_tok_bytes_        = blocks_per_head_ * (k8v4_ ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        k_section_bytes_    = static_cast<size_t>(n_head_kv_) * kBlockSize * k_tok_bytes_;
        v_section_off_      = (k_section_bytes_ + 63u) & ~size_t(63u);
        v_section_bytes_    = static_cast<size_t>(n_head_kv_) * kBlockSize * v_tok_bytes_;
        block_stride_bytes_ = (v_section_off_ + v_section_bytes_ + kAlignBytes - 1u) & ~(kAlignBytes - 1u);

        spill_dir_ = spill_dir;
        model_dir_ = model_dir;

        // Reserve 4 KiB-aligned anonymous virtual arena; OS faults physical pages lazily per slot!
        arena_bytes_ = static_cast<size_t>(n_layer_) * static_cast<size_t>(hot_blocks_) * block_stride_bytes_;
        void * mem = ::mmap(nullptr, arena_bytes_, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            cleanup();
            throw std::runtime_error("MFlashKvStore: mmap anonymous hot arena failed");
        }
        arena_ = static_cast<uint8_t *>(mem);

        layers_.resize(static_cast<size_t>(n_layer_));
        const size_t layer_arena_bytes = static_cast<size_t>(hot_blocks_) * block_stride_bytes_;
        for (int il = 0; il < n_layer_; ++il) {
            auto & L = layers_[static_cast<size_t>(il)];
            L.arena = arena_ + static_cast<size_t>(il) * layer_arena_bytes;
            L.blk_to_slot.assign(static_cast<size_t>(blocks_per_layer_cap_), -1);
            L.blk_on_disk.assign(static_cast<size_t>(blocks_per_layer_cap_), 0u);
            L.slots.assign(static_cast<size_t>(hot_blocks_), SlotMeta{});
            L.lru_head        = -1;
            L.lru_tail        = -1;
            L.next_fresh_slot = 0;
            L.high_water_slots = 0;
            L.max_written_blk = -1;
            L.cur_pin_epoch   = 0u;
        }

        dedup_epoch_.assign(static_cast<size_t>(blocks_per_layer_cap_), 0u);
        cur_dedup_epoch_ = 0u;
        miss_blks_.reserve(static_cast<size_t>(hot_blocks_));
        assigned_misses_.reserve(static_cast<size_t>(hot_blocks_));
        evict_jobs_.reserve(static_cast<size_t>(hot_blocks_));
        read_jobs_.reserve(static_cast<size_t>(hot_blocks_));
        tmp_blks_.reserve(static_cast<size_t>(hot_blocks_));

        on_disk_blocks_ = 0;
        total_high_water_slots_ = 0;
        cached_metadata_bytes_ = metadata_bytes_uncached();
        active_ = true;
        cached_ram_bytes_.store(cached_metadata_bytes_, std::memory_order_relaxed);
        cached_max_ram_bytes_.store(arena_bytes_ + cached_metadata_bytes_, std::memory_order_relaxed);
        cached_spill_bytes_.store(0u, std::memory_order_relaxed);
        reset_stats();
    }

    bool   active() const noexcept              { return active_; }
    int    n_layer() const noexcept             { return n_layer_; }
    int    max_ctx() const noexcept             { return max_ctx_; }
    int    n_head_kv() const noexcept           { return n_head_kv_; }
    int    head_dim() const noexcept            { return head_dim_; }
    bool   k8v4() const noexcept                { return k8v4_; }
    int    hot_blocks() const noexcept          { return hot_blocks_; }
    int    hot_tokens() const noexcept          { return hot_blocks_ * kBlockSize; }
    int    sink_blocks() const noexcept         { return sink_blocks_; }
    int    recent_blocks() const noexcept       { return recent_blocks_; }
    int    blocks_per_layer_cap() const noexcept { return blocks_per_layer_cap_; }
    size_t blocks_per_head() const noexcept     { return blocks_per_head_; }
    size_t block_stride_bytes() const noexcept  { return block_stride_bytes_; }
    bool   spill_file_open() const noexcept     { return spill_fd_ >= 0; }
    const std::string & active_spill_dir() const noexcept { return opened_spill_dir_; }

    size_t metadata_bytes() const noexcept {
        return active_ ? cached_metadata_bytes_ : 0u;
    }

    size_t ram_bytes() const noexcept {
        return cached_ram_bytes_.load(std::memory_order_relaxed);
    }

    size_t max_ram_bytes() const noexcept {
        return cached_max_ram_bytes_.load(std::memory_order_relaxed);
    }

    size_t spill_bytes() const noexcept {
        return cached_spill_bytes_.load(std::memory_order_relaxed);
    }

    Stats stats() const noexcept {
        Stats st;
        st.hits           = stat_hits_;
        st.misses         = stat_misses_;
        st.evicts_written = stat_evicts_written_;
        st.evicts_clean   = stat_evicts_clean_;
        st.pread_bytes    = stat_pread_bytes_;
        st.pwrite_bytes   = stat_pwrite_bytes_;
        st.prefetch_calls = stat_prefetch_calls_;
        st.ram_bytes      = ram_bytes();
        st.max_ram_bytes  = max_ram_bytes();
        st.spill_bytes    = spill_bytes();
        return st;
    }

    void reset_stats() noexcept {
        stat_hits_                 = 0;
        stat_misses_               = 0;
        stat_evicts_written_       = 0;
        stat_evicts_clean_         = 0;
        stat_pread_bytes_          = 0;
        stat_pwrite_bytes_         = 0;
        stat_prefetch_calls_       = 0;
        fadv_evicts_since_sweep_   = 0;
        last_printed_lookups_      = ~0ULL;
    }

    void print_startup_banner(bool blk16_select = true) const {
        if (!active_) return;
        const auto dirs = candidate_spill_dirs();
        const char * dir_hint = !dirs.empty() ? dirs.front().c_str() : "auto-tmp";
        std::fprintf(stderr,
            "[mflash-kv] enabled: 16-tok 4K-aligned blocks (stride=%zu B, %s, blk16=%d), "
            "hot_ram=%.1f MiB (%d blks/L x %dL, sink=%d, recent=%d), spill_fd=lazy-unlinked (pref_dir=%s)\n",
            block_stride_bytes_, k8v4_ ? "K8V4" : "Q8_0", blk16_select ? 1 : 0,
            static_cast<double>(max_ram_bytes()) / 1048576.0,
            hot_blocks_, n_layer_, sink_blocks_, recent_blocks_, dir_hint);
        std::fflush(stderr);
    }

    void print_summary(bool force = false) const {
        if (!active_) return;
        const uint64_t total_lookups = stat_hits_ + stat_misses_;
        if (!force && stat_misses_ == 0 && stat_evicts_written_ == 0) return;
        if (!force && total_lookups == last_printed_lookups_) return;
        last_printed_lookups_ = total_lookups;
        const double hit_pct = (total_lookups > 0)
            ? (100.0 * static_cast<double>(stat_hits_) / static_cast<double>(total_lookups))
            : 100.0;
        std::fprintf(stderr,
            "[mflash-kv] hit=%.1f%% (hits=%llu, misses=%llu) pread=%.2f MiB pwrite=%.2f MiB "
            "evicts=%llu (dirty=%llu) hot_ram=%.1f/%.1f MiB spill=%.1f MiB (dir=%s)\n",
            hit_pct,
            static_cast<unsigned long long>(stat_hits_),
            static_cast<unsigned long long>(stat_misses_),
            static_cast<double>(stat_pread_bytes_) / 1048576.0,
            static_cast<double>(stat_pwrite_bytes_) / 1048576.0,
            static_cast<unsigned long long>(stat_evicts_written_ + stat_evicts_clean_),
            static_cast<unsigned long long>(stat_evicts_written_),
            static_cast<double>(ram_bytes()) / 1048576.0,
            static_cast<double>(max_ram_bytes()) / 1048576.0,
            static_cast<double>(spill_bytes()) / 1048576.0,
            opened_spill_dir_.empty() ? "none" : opened_spill_dir_.c_str());
        std::fflush(stderr);
    }

    // Clears LRU state and marks all blocks clean without reallocating the hot RAM arena!
    void reset(bool release_disk = true) {
        if (!active_) return;
        for (auto & L : layers_) {
            std::fill(L.blk_to_slot.begin(), L.blk_to_slot.end(), -1);
            std::fill(L.blk_on_disk.begin(), L.blk_on_disk.end(), 0u);
            std::fill(L.slots.begin(), L.slots.end(), SlotMeta{});
            L.lru_head        = -1;
            L.lru_tail        = -1;
            L.next_fresh_slot = 0;
            L.max_written_blk = -1;
            L.cur_pin_epoch   = 0u;
        }
        on_disk_blocks_ = 0;
        publish_spill_bytes();
        if (release_disk && spill_fd_ >= 0) {
            if (::ftruncate(spill_fd_, 0) != 0) {
                // Best-effort space release on unlinked temporary fd
            }
            fadvise_dontneed_all();
        }
        reset_stats();
    }

    // Truncate logical KV length to `new_n_tokens` tokens.
    // Keeps partial boundary block `(new_n_tokens - 1) >> 4` intact while invalidating all blocks
    // beyond `(new_n_tokens + 15) / 16 - 1` so dead tail blocks are never left pinned or re-read.
    void truncate(int new_n_tokens) {
        if (!active_) return;
        if (new_n_tokens <= 0) {
            reset(/*release_disk=*/true);
            return;
        }
        const int eff_tok = std::min(new_n_tokens, max_ctx_);
        const int32_t new_n_blks = (eff_tok + kBlockSize - 1) / kBlockSize;
        const int32_t new_max_blk = new_n_blks - 1;
        for (auto & L : layers_) {
            for (int32_t b = new_n_blks; b < blocks_per_layer_cap_; ++b) {
                const int32_t s = L.blk_to_slot[static_cast<size_t>(b)];
                if (s >= 0) {
                    L.blk_to_slot[static_cast<size_t>(b)] = -1;
                    auto & sm = L.slots[static_cast<size_t>(s)];
                    sm.blk_id = -1;
                    sm.dirty = 0u;
                    sm.pin_epoch = 0u;
                    lru_move_tail(L, s);
                }
                if (L.blk_on_disk[static_cast<size_t>(b)] != 0u) {
                    L.blk_on_disk[static_cast<size_t>(b)] = 0u;
                    if (on_disk_blocks_ > 0) --on_disk_blocks_;
                }
            }
            if (L.max_written_blk > new_max_blk) {
                L.max_written_blk = new_max_blk;
            }
        }
        publish_spill_bytes();
    }

    // ------------------------------------------------------------------------
    // Write Path: ensure block for token `pos` is resident & marked dirty.
    // Returns the RAM slot index `s` so caller can write directly via *_in_slot().
    // ------------------------------------------------------------------------
    int32_t prepare_write_token(int kvi, int pos, uint32_t protect_epoch = 0u) {
        if (kvi < 0 || kvi >= n_layer_ || pos < 0 || pos >= max_ctx_) {
            throw std::out_of_range("MFlashKvStore::prepare_write_token out of range");
        }
        auto & L = layers_[static_cast<size_t>(kvi)];
        const int32_t blk = pos >> kBlockShift;
        const int off     = pos & kBlockMask;

        int32_t s = L.blk_to_slot[static_cast<size_t>(blk)];
        if (s >= 0) {
            L.slots[static_cast<size_t>(s)].dirty = 1u;
            lru_touch(L, s);
            if (blk > L.max_written_blk) L.max_written_blk = blk;
            return s;
        }

        // Block not currently in RAM: allocate or evict an LRU slot.
        bool was_fresh = false;
        s = claim_slot_single(kvi, L, protect_epoch, was_fresh);

        // If writing into a block that already exists on disk (e.g. continuing a partially filled
        // block after eviction/restore, or updating an existing token), load its contents first!
        if (L.blk_on_disk[static_cast<size_t>(blk)] != 0u && (off != 0 || blk <= L.max_written_blk)) {
            const off_t foff = file_offset(kvi, blk);
            const int rd_err = pread_exact_noexcept(spill_fd_, slot_data(kvi, s), block_stride_bytes_, foff);
            if (rd_err != 0) {
                if (was_fresh) {
                    --L.next_fresh_slot;
                } else {
                    auto & sm = L.slots[static_cast<size_t>(s)];
                    sm.blk_id = -1;
                    sm.dirty = 0u;
                    sm.pin_epoch = 0u;
                    lru_move_tail(L, s);
                }
                throw std::runtime_error("MFlashKvStore: pread failed (errno=" + std::to_string(rd_err) + ")");
            }
            fadvise_dontneed(foff, block_stride_bytes_);
            stat_pread_bytes_ += block_stride_bytes_;
        }

        if (was_fresh) {
            note_high_water(L);
        }
        L.blk_to_slot[static_cast<size_t>(blk)] = s;
        auto & sm   = L.slots[static_cast<size_t>(s)];
        sm.blk_id   = blk;
        sm.dirty    = 1u;
        sm.pin_epoch = protect_epoch;
        if (was_fresh) lru_link_front(L, s);
        else           lru_touch(L, s);
        if (blk > L.max_written_blk) L.max_written_blk = blk;
        return s;
    }

    // Convenience: quantize & store one head's K (Q8_0) and V (Q4_0 or Q8_0) at token `pos`.
    // Note: call prepare_write_token(kvi, pos) once per token, then write_kv_in_slot() per head!
    void write_kv_in_slot(int kvi, int32_t ram_slot, int pos, int hkv,
                          const float * k_f32, const float * v_f32) noexcept {
        const int off = pos & kBlockMask;
        quantize_q8_0(k_f32, k_ptr_in_slot(kvi, ram_slot, off, hkv), head_dim_);
        if (k8v4_) {
            quantize_q4_0(v_f32, v4_ptr_in_slot(kvi, ram_slot, off, hkv), head_dim_);
        } else {
            quantize_q8_0(v_f32, v8_ptr_in_slot(kvi, ram_slot, off, hkv), head_dim_);
        }
    }

    void write_kv(int kvi, int pos, int hkv, const float * k_f32, const float * v_f32) {
        const int32_t s = prepare_write_token(kvi, pos);
        write_kv_in_slot(kvi, s, pos, hkv, k_f32, v_f32);
    }

    // Copy one token slot (all KV heads) from `src_pos` to `dst_pos` (e.g. tree spec compaction).
    void copy_slot(int kvi, int dst_pos, int src_pos) {
        if (src_pos == dst_pos) return;
        if (kvi < 0 || kvi >= n_layer_ || src_pos < 0 || src_pos >= max_ctx_ ||
            dst_pos < 0 || dst_pos >= max_ctx_) {
            throw std::out_of_range("MFlashKvStore::copy_slot out of range");
        }
        auto & L = layers_[static_cast<size_t>(kvi)];
        const int32_t src_blk = src_pos >> kBlockShift;
        const int     src_off = src_pos & kBlockMask;
        const int     dst_off = dst_pos & kBlockMask;

        // Pin src_blk in RAM first so preparing dst_blk can never evict src_blk.
        const int b_arr[1] = {src_blk};
        prefetch_blocks(kvi, b_arr, 1, nullptr);
        const uint32_t src_epoch = L.cur_pin_epoch;
        const int32_t  src_slot  = L.blk_to_slot[static_cast<size_t>(src_blk)];

        const int32_t dst_slot = prepare_write_token(kvi, dst_pos, src_epoch);
        for (int hk = 0; hk < n_head_kv_; ++hk) {
            std::memcpy(k_ptr_in_slot(kvi, dst_slot, dst_off, hk),
                        k_ptr_in_slot_const(kvi, src_slot, src_off, hk),
                        k_tok_bytes_);
            if (k8v4_) {
                std::memcpy(v4_ptr_in_slot(kvi, dst_slot, dst_off, hk),
                            v4_ptr_in_slot_const(kvi, src_slot, src_off, hk),
                            v_tok_bytes_);
            } else {
                std::memcpy(v8_ptr_in_slot(kvi, dst_slot, dst_off, hk),
                            v8_ptr_in_slot_const(kvi, src_slot, src_off, hk),
                            v_tok_bytes_);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Batched Prefetch Path (Stage 2: deduplicate -> touch hits -> parallel pwrite/pread misses)
    // Guarantees every requested block in `blk_ids[0..n_blks)` is resident & pinned in RAM!
    // Precondition: number of unique valid blocks <= hot_blocks().
    // ------------------------------------------------------------------------
    void prefetch_blocks(int kvi, const int * blk_ids, int n_blks, ThreadPool * pool) {
        if (!active_ || n_blks <= 0 || !blk_ids) return;
        if (kvi < 0 || kvi >= n_layer_) {
            throw std::out_of_range("MFlashKvStore::prefetch_blocks layer out of range");
        }
        auto & L = layers_[static_cast<size_t>(kvi)];
        ++stat_prefetch_calls_;

        const uint32_t pin_ep   = next_pin_epoch(L);
        const uint32_t dedup_ep = next_dedup_epoch();
        miss_blks_.clear();

        int unique_cnt = 0;
        for (int i = 0; i < n_blks; ++i) {
            const int b = blk_ids[i];
            if (b < 0 || b >= blocks_per_layer_cap_) continue;
            if (dedup_epoch_[static_cast<size_t>(b)] == dedup_ep) continue;
            dedup_epoch_[static_cast<size_t>(b)] = dedup_ep;
            ++unique_cnt;

            const int32_t s = L.blk_to_slot[static_cast<size_t>(b)];
            if (s >= 0) {
                L.slots[static_cast<size_t>(s)].pin_epoch = pin_ep;
                lru_touch(L, s);
                ++stat_hits_;
            } else {
                miss_blks_.push_back(b);
                ++stat_misses_;
            }
        }

        if (miss_blks_.empty()) return;

        if (unique_cnt > hot_blocks_) {
            throw std::runtime_error("MFlashKvStore::prefetch_blocks unique blocks exceed hot_blocks capacity");
        }

        // Phase A: select victim/fresh slots for all misses (protecting all hits + earlier victims via pin_ep).
        // Roll back fresh-slot allocations cleanly if Phase A or Phase B fails before commit.
        struct PoolActiveGuard {
            ThreadPool * p;
            explicit PoolActiveGuard(ThreadPool * tp) : p(tp) { if (p) p->begin_active(); }
            ~PoolActiveGuard() { if (p) p->end_active(); }
        };
        const int32_t saved_fresh_slot = L.next_fresh_slot;
        bool phase_ab_committed = false;
        struct FreshRollbackGuard {
            Layer & L;
            int32_t saved;
            bool & committed;
            ~FreshRollbackGuard() {
                if (!committed) L.next_fresh_slot = saved;
            }
        } fresh_rb{L, saved_fresh_slot, phase_ab_committed};

        assigned_misses_.clear();
        evict_jobs_.clear();
        uint64_t clean_evicts = 0;
        for (int b : miss_blks_) {
            AssignedMiss am{};
            am.new_blk = b;
            if (L.next_fresh_slot < hot_blocks_) {
                am.slot      = L.next_fresh_slot++;
                am.old_blk   = -1;
                am.was_dirty = 0u;
                am.was_fresh = 1u;
                L.slots[static_cast<size_t>(am.slot)].pin_epoch = pin_ep;
            } else {
                const int32_t vic = pick_lru_victim(L, pin_ep);
                if (vic < 0) {
                    throw std::runtime_error("MFlashKvStore::prefetch_blocks no evictable slot available");
                }
                auto & sm    = L.slots[static_cast<size_t>(vic)];
                am.slot      = vic;
                am.old_blk   = sm.blk_id;
                am.was_dirty = sm.dirty;
                am.was_fresh = 0u;
                sm.pin_epoch = pin_ep; // lock victim so subsequent misses in this batch cannot reuse it
                if (am.old_blk >= 0) {
                    if (am.was_dirty) {
                        evict_jobs_.push_back(IoJob{am.old_blk, vic, file_offset(kvi, am.old_blk)});
                    } else {
                        ++clean_evicts;
                    }
                }
            }
            assigned_misses_.push_back(am);
        }

        // Phase B: flush all dirty evicted victims in parallel BEFORE overwriting their slot buffers.
        if (!evict_jobs_.empty()) {
            ensure_spill_fd();
            const int n_ev = static_cast<int>(evict_jobs_.size());
            if (pool != nullptr && n_ev >= 2 && pool->n_threads() > 1) {
                std::atomic<int> io_err{0};
                {
                    PoolActiveGuard guard(pool);
                    pool->parallel_dynamic(n_ev, [&](int j0, int j1) {
                        for (int j = j0; j < j1; ++j) {
                            const auto & job = evict_jobs_[static_cast<size_t>(j)];
                            const int err = pwrite_exact_noexcept(spill_fd_, slot_data(kvi, job.slot),
                                                                  block_stride_bytes_, job.off);
                            if (err != 0) {
                                int expected = 0;
                                io_err.compare_exchange_strong(expected, err, std::memory_order_relaxed);
                            } else {
                                fadvise_dontneed(job.off, block_stride_bytes_);
                            }
                        }
                    });
                }
                const int err = io_err.load(std::memory_order_relaxed);
                if (err != 0) {
                    throw std::runtime_error("MFlashKvStore: parallel pwrite failed (errno=" +
                                             std::to_string(err) + ")");
                }
            } else {
                for (int j = 0; j < n_ev; ++j) {
                    const auto & job = evict_jobs_[static_cast<size_t>(j)];
                    pwrite_exact(spill_fd_, slot_data(kvi, job.slot), block_stride_bytes_, job.off);
                    fadvise_dontneed(job.off, block_stride_bytes_);
                }
            }
            for (const auto & job : evict_jobs_) {
                if (L.blk_on_disk[static_cast<size_t>(job.blk_id)] == 0u) {
                    L.blk_on_disk[static_cast<size_t>(job.blk_id)] = 1u;
                    ++on_disk_blocks_;
                }
            }
            publish_spill_bytes();
            stat_evicts_written_ += static_cast<uint64_t>(n_ev);
            stat_pwrite_bytes_   += static_cast<uint64_t>(n_ev) * block_stride_bytes_;
            fadv_evicts_since_sweep_ += static_cast<uint64_t>(n_ev);
            if (fadv_evicts_since_sweep_ >= 256u) {
                fadvise_dontneed_all();
                fadv_evicts_since_sweep_ = 0u;
            }
        }
        phase_ab_committed = true;
        note_high_water(L);
        stat_evicts_clean_ += clean_evicts;

        // Phase C (prepare): detach evicted blocks & link fresh slots as empty before overwriting memory,
        // then collect cold read jobs. New block bindings are committed strictly AFTER Phase D succeeds!
        for (const auto & am : assigned_misses_) {
            if (am.old_blk >= 0) {
                L.blk_to_slot[static_cast<size_t>(am.old_blk)] = -1;
            }
            auto & sm    = L.slots[static_cast<size_t>(am.slot)];
            sm.blk_id    = -1;
            sm.dirty     = 0u;
            sm.pin_epoch = pin_ep;
            if (am.was_fresh) lru_link_front(L, am.slot);
        }
        read_jobs_.clear();
        for (const auto & am : assigned_misses_) {
            if (L.blk_on_disk[static_cast<size_t>(am.new_blk)] != 0u) {
                read_jobs_.push_back(IoJob{am.new_blk, am.slot, file_offset(kvi, am.new_blk)});
            }
        }

        // Phase D: read all cold misses via parallel ::pread() + POSIX_FADV_DONTNEED.
        if (!read_jobs_.empty()) {
            const int n_rd = static_cast<int>(read_jobs_.size());
            int read_err = 0;
            if (pool != nullptr && n_rd >= 2 && pool->n_threads() > 1) {
                std::atomic<int> io_err{0};
                {
                    PoolActiveGuard guard(pool);
                    pool->parallel_dynamic(n_rd, [&](int j0, int j1) {
                        for (int j = j0; j < j1; ++j) {
                            const auto & job = read_jobs_[static_cast<size_t>(j)];
                            const int err = pread_exact_noexcept(spill_fd_, slot_data(kvi, job.slot),
                                                                 block_stride_bytes_, job.off);
                            if (err != 0) {
                                int expected = 0;
                                io_err.compare_exchange_strong(expected, err, std::memory_order_relaxed);
                            } else {
                                fadvise_dontneed(job.off, block_stride_bytes_);
                            }
                        }
                    });
                }
                read_err = io_err.load(std::memory_order_relaxed);
            } else {
                for (int j = 0; j < n_rd; ++j) {
                    const auto & job = read_jobs_[static_cast<size_t>(j)];
                    const int err = pread_exact_noexcept(spill_fd_, slot_data(kvi, job.slot),
                                                         block_stride_bytes_, job.off);
                    if (err != 0) {
                        read_err = err;
                        break;
                    }
                    fadvise_dontneed(job.off, block_stride_bytes_);
                }
            }
            if (read_err != 0) {
                // Roll back cleanly: leave all target slots unmapped & queued at LRU tail for instant reuse.
                for (const auto & am : assigned_misses_) {
                    auto & sm    = L.slots[static_cast<size_t>(am.slot)];
                    sm.blk_id    = -1;
                    sm.dirty     = 0u;
                    sm.pin_epoch = 0u;
                    lru_move_tail(L, am.slot);
                }
                throw std::runtime_error("MFlashKvStore: pread failed (errno=" +
                                         std::to_string(read_err) + ")");
            }
            stat_pread_bytes_ += static_cast<uint64_t>(n_rd) * block_stride_bytes_;
        }

        // Phase E (commit): bind new block metadata strictly AFTER Phase D succeeded!
        for (const auto & am : assigned_misses_) {
            if (L.blk_on_disk[static_cast<size_t>(am.new_blk)] == 0u) {
                std::memset(slot_data(kvi, am.slot), 0, block_stride_bytes_);
            }
            L.blk_to_slot[static_cast<size_t>(am.new_blk)] = am.slot;
            auto & sm    = L.slots[static_cast<size_t>(am.slot)];
            sm.blk_id    = am.new_blk;
            sm.dirty     = 0u;
            sm.pin_epoch = pin_ep;
            lru_touch(L, am.slot);
        }
    }

    // Convenience: convert token indices -> block IDs and prefetch them in one batched call.
    void prefetch_tokens(int kvi, const int * tok_ids, int n_toks, ThreadPool * pool) {
        if (!active_ || n_toks <= 0 || !tok_ids) return;
        tmp_blks_.clear();
        int prev_b = -1;
        for (int i = 0; i < n_toks; ++i) {
            const int b = tok_ids[i] >> kBlockShift;
            if (b != prev_b) {
                tmp_blks_.push_back(b);
                prev_b = b;
            }
        }
        prefetch_blocks(kvi, tmp_blks_.data(), static_cast<int>(tmp_blks_.size()), pool);
    }

    // Convenience: prefetch a contiguous block range [blk_beg, blk_end).
    void prefetch_block_range(int kvi, int blk_beg, int blk_end, ThreadPool * pool) {
        if (!active_ || blk_end <= blk_beg) return;
        const int b0 = std::max(0, blk_beg);
        const int b1 = std::min(blocks_per_layer_cap_, blk_end);
        if (b1 <= b0) return;
        tmp_blks_.clear();
        for (int b = b0; b < b1; ++b) tmp_blks_.push_back(b);
        prefetch_blocks(kvi, tmp_blks_.data(), static_cast<int>(tmp_blks_.size()), pool);
    }

    // Check if a block is currently resident in RAM (thread-safe read after prefetch_blocks).
    bool is_block_resident(int kvi, int blk_id) const noexcept {
        return layers_[static_cast<size_t>(kvi)].blk_to_slot[static_cast<size_t>(blk_id)] >= 0;
    }

    // ------------------------------------------------------------------------
    // Zero-Branch, Zero-Lock Inner-Loop Pointers (for resident pinned blocks!)
    // Safe to call concurrently from all attention worker threads after prefetch_blocks().
    // ------------------------------------------------------------------------
    const BlockQ8_0 * k_ptr_resident(int kvi, int tok, int hkv) const noexcept {
        const auto & L   = layers_[static_cast<size_t>(kvi)];
        const int32_t s  = L.blk_to_slot[static_cast<size_t>(tok >> kBlockShift)];
        const int    off = tok & kBlockMask;
        return k_ptr_in_slot_const(kvi, s, off, hkv);
    }

    const BlockQ4_0 * v4_ptr_resident(int kvi, int tok, int hkv) const noexcept {
        const auto & L   = layers_[static_cast<size_t>(kvi)];
        const int32_t s  = L.blk_to_slot[static_cast<size_t>(tok >> kBlockShift)];
        const int    off = tok & kBlockMask;
        return v4_ptr_in_slot_const(kvi, s, off, hkv);
    }

    const BlockQ8_0 * v8_ptr_resident(int kvi, int tok, int hkv) const noexcept {
        const auto & L   = layers_[static_cast<size_t>(kvi)];
        const int32_t s  = L.blk_to_slot[static_cast<size_t>(tok >> kBlockShift)];
        const int    off = tok & kBlockMask;
        return v8_ptr_in_slot_const(kvi, s, off, hkv);
    }

    // Direct slot-indexed pointers (used in write loops where slot is already known).
    BlockQ8_0 * k_ptr_in_slot(int kvi, int32_t ram_slot, int off_in_blk, int hkv) noexcept {
        return reinterpret_cast<BlockQ8_0 *>(slot_data(kvi, ram_slot)) +
               (static_cast<size_t>(hkv) * kBlockSize + static_cast<size_t>(off_in_blk)) * blocks_per_head_;
    }

    const BlockQ8_0 * k_ptr_in_slot_const(int kvi, int32_t ram_slot, int off_in_blk, int hkv) const noexcept {
        return reinterpret_cast<const BlockQ8_0 *>(slot_data_const(kvi, ram_slot)) +
               (static_cast<size_t>(hkv) * kBlockSize + static_cast<size_t>(off_in_blk)) * blocks_per_head_;
    }

    BlockQ4_0 * v4_ptr_in_slot(int kvi, int32_t ram_slot, int off_in_blk, int hkv) noexcept {
        return reinterpret_cast<BlockQ4_0 *>(slot_data(kvi, ram_slot) + v_section_off_) +
               (static_cast<size_t>(hkv) * kBlockSize + static_cast<size_t>(off_in_blk)) * blocks_per_head_;
    }

    const BlockQ4_0 * v4_ptr_in_slot_const(int kvi, int32_t ram_slot, int off_in_blk, int hkv) const noexcept {
        return reinterpret_cast<const BlockQ4_0 *>(slot_data_const(kvi, ram_slot) + v_section_off_) +
               (static_cast<size_t>(hkv) * kBlockSize + static_cast<size_t>(off_in_blk)) * blocks_per_head_;
    }

    BlockQ8_0 * v8_ptr_in_slot(int kvi, int32_t ram_slot, int off_in_blk, int hkv) noexcept {
        return reinterpret_cast<BlockQ8_0 *>(slot_data(kvi, ram_slot) + v_section_off_) +
               (static_cast<size_t>(hkv) * kBlockSize + static_cast<size_t>(off_in_blk)) * blocks_per_head_;
    }

    const BlockQ8_0 * v8_ptr_in_slot_const(int kvi, int32_t ram_slot, int off_in_blk, int hkv) const noexcept {
        return reinterpret_cast<const BlockQ8_0 *>(slot_data_const(kvi, ram_slot) + v_section_off_) +
               (static_cast<size_t>(hkv) * kBlockSize + static_cast<size_t>(off_in_blk)) * blocks_per_head_;
    }

    // ------------------------------------------------------------------------
    // Bit-Exact Token-Major .kvcache Save / Restore (100% interoperable with KvCacheQ8!)
    // On-disk format per layer:
    //   K: [n_tokens][n_head_kv][blocks_per_head] BlockQ8_0
    //   V: [n_tokens][n_head_kv][blocks_per_head] BlockQ4_0 (if k8v4) or BlockQ8_0 (if !k8v4)
    // ------------------------------------------------------------------------
    bool save_active_token_major(FILE * fp, int n_tokens) const {
        if (!active_ || !fp || n_tokens < 0 || n_tokens > max_ctx_) return false;
        if (n_tokens == 0) return true;

        const int n_blks = (n_tokens + kBlockSize - 1) / kBlockSize;
        std::vector<uint8_t> blk_buf(block_stride_bytes_);
        std::vector<uint8_t> k_out(static_cast<size_t>(kBlockSize) * static_cast<size_t>(n_head_kv_) * k_tok_bytes_);
        std::vector<uint8_t> v_out(static_cast<size_t>(kBlockSize) * static_cast<size_t>(n_head_kv_) * v_tok_bytes_);

        for (int kvi = 0; kvi < n_layer_; ++kvi) {
            const auto & L = layers_[static_cast<size_t>(kvi)];

            // Pass 1: K [n_tokens][n_head_kv][blocks_per_head]
            for (int blk = 0; blk < n_blks; ++blk) {
                const int chunk = std::min(kBlockSize, n_tokens - blk * kBlockSize);
                const uint8_t * k_src = nullptr;
                const int32_t s = L.blk_to_slot[static_cast<size_t>(blk)];
                if (s >= 0) {
                    k_src = slot_data_const(kvi, s);
                } else if (L.blk_on_disk[static_cast<size_t>(blk)] != 0u && spill_fd_ >= 0) {
                    const off_t foff = file_offset(kvi, blk);
                    if (pread_exact_noexcept(spill_fd_, blk_buf.data(), k_section_bytes_, foff) != 0) return false;
                    fadvise_dontneed(foff, k_section_bytes_);
                    k_src = blk_buf.data();
                } else {
                    std::memset(blk_buf.data(), 0, k_section_bytes_);
                    k_src = blk_buf.data();
                }

                for (int dt = 0; dt < chunk; ++dt) {
                    for (int hk = 0; hk < n_head_kv_; ++hk) {
                        const uint8_t * src_tok =
                            k_src + (static_cast<size_t>(hk) * kBlockSize + static_cast<size_t>(dt)) * k_tok_bytes_;
                        uint8_t * dst_tok =
                            k_out.data() + (static_cast<size_t>(dt) * static_cast<size_t>(n_head_kv_) +
                                            static_cast<size_t>(hk)) * k_tok_bytes_;
                        std::memcpy(dst_tok, src_tok, k_tok_bytes_);
                    }
                }
                const size_t n_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(n_head_kv_) * k_tok_bytes_;
                if (std::fwrite(k_out.data(), 1, n_bytes, fp) != n_bytes) return false;
            }

            // Pass 2: V [n_tokens][n_head_kv][blocks_per_head]
            for (int blk = 0; blk < n_blks; ++blk) {
                const int chunk = std::min(kBlockSize, n_tokens - blk * kBlockSize);
                const uint8_t * v_src = nullptr;
                const int32_t s = L.blk_to_slot[static_cast<size_t>(blk)];
                if (s >= 0) {
                    v_src = slot_data_const(kvi, s) + v_section_off_;
                } else if (L.blk_on_disk[static_cast<size_t>(blk)] != 0u && spill_fd_ >= 0) {
                    const off_t foff = file_offset(kvi, blk) + static_cast<off_t>(v_section_off_);
                    if (pread_exact_noexcept(spill_fd_, blk_buf.data(), v_section_bytes_, foff) != 0) return false;
                    fadvise_dontneed(file_offset(kvi, blk), block_stride_bytes_);
                    v_src = blk_buf.data();
                } else {
                    std::memset(blk_buf.data(), 0, v_section_bytes_);
                    v_src = blk_buf.data();
                }

                for (int dt = 0; dt < chunk; ++dt) {
                    for (int hk = 0; hk < n_head_kv_; ++hk) {
                        const uint8_t * src_tok =
                            v_src + (static_cast<size_t>(hk) * kBlockSize + static_cast<size_t>(dt)) * v_tok_bytes_;
                        uint8_t * dst_tok =
                            v_out.data() + (static_cast<size_t>(dt) * static_cast<size_t>(n_head_kv_) +
                                            static_cast<size_t>(hk)) * v_tok_bytes_;
                        std::memcpy(dst_tok, src_tok, v_tok_bytes_);
                    }
                }
                const size_t n_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(n_head_kv_) * v_tok_bytes_;
                if (std::fwrite(v_out.data(), 1, n_bytes, fp) != n_bytes) return false;
            }
        }
        return true;
    }

    bool restore_active_token_major(FILE * fp, int n_tokens, int keep_n = -1) {
        if (!active_ || !fp || n_tokens < 0 || n_tokens > max_ctx_) return false;
        reset(/*release_disk=*/true);
        if (n_tokens == 0) return true;

        const int fd = ::fileno(fp);
        if (fd < 0) return false;
        const off_t base_off = ::ftello(fp);
        if (base_off < 0) return false;

        const int    eff_tokens    = (keep_n >= 0) ? std::min(keep_n, n_tokens) : n_tokens;
        const size_t k_row_bytes   = static_cast<size_t>(n_head_kv_) * k_tok_bytes_;
        const size_t v_row_bytes   = static_cast<size_t>(n_head_kv_) * v_tok_bytes_;
        const off_t  k_layer_bytes = static_cast<off_t>(static_cast<uint64_t>(n_tokens) * k_row_bytes);
        const off_t  v_layer_bytes = static_cast<off_t>(static_cast<uint64_t>(n_tokens) * v_row_bytes);

        if (eff_tokens <= 0) {
            const off_t end_off = base_off + static_cast<off_t>(n_layer_) * (k_layer_bytes + v_layer_bytes);
            return (::fseeko(fp, end_off, SEEK_SET) == 0);
        }

        const int  n_blks     = (eff_tokens + kBlockSize - 1) / kBlockSize;
        const bool will_spill = (n_blks > hot_blocks_);
        const int  keep_sink  = will_spill ? std::min(sink_blocks_, hot_blocks_) : n_blks;
        const int  keep_tail  = will_spill ? std::max(0, hot_blocks_ - keep_sink) : 0;
        const int  tail_start = will_spill ? std::max(keep_sink, n_blks - keep_tail) : n_blks;

        if (will_spill) {
            ensure_spill_fd();
        }

        // Stream in 64-block (1,024-token) sequential batches for fast UFS/NVMe reads.
        constexpr int kBatchBlks = 64;
        std::vector<uint8_t> k_in(static_cast<size_t>(kBatchBlks) * kBlockSize * k_row_bytes);
        std::vector<uint8_t> v_in(static_cast<size_t>(kBatchBlks) * kBlockSize * v_row_bytes);
        std::vector<uint8_t> stage_blk(block_stride_bytes_, 0u);

        off_t layer_off = base_off;
        for (int kvi = 0; kvi < n_layer_; ++kvi) {
            auto & L = layers_[static_cast<size_t>(kvi)];
            const off_t k_base = layer_off;
            const off_t v_base = layer_off + k_layer_bytes;

            for (int blk0 = 0; blk0 < n_blks; blk0 += kBatchBlks) {
                const int blk1     = std::min(n_blks, blk0 + kBatchBlks);
                const int tok0     = blk0 * kBlockSize;
                const int tok1     = std::min(eff_tokens, blk1 * kBlockSize);
                const int n_t      = tok1 - tok0;
                const size_t k_rd  = static_cast<size_t>(n_t) * k_row_bytes;
                const size_t v_rd  = static_cast<size_t>(n_t) * v_row_bytes;
                const off_t  k_off = k_base + static_cast<off_t>(static_cast<uint64_t>(tok0) * k_row_bytes);
                const off_t  v_off = v_base + static_cast<off_t>(static_cast<uint64_t>(tok0) * v_row_bytes);

                if (pread_exact_noexcept(fd, k_in.data(), k_rd, k_off) != 0) return false;
                if (pread_exact_noexcept(fd, v_in.data(), v_rd, v_off) != 0) return false;

                for (int blk = blk0; blk < blk1; ++blk) {
                    const int rel_tok0 = (blk - blk0) * kBlockSize;
                    const int chunk    = std::min(kBlockSize, eff_tokens - blk * kBlockSize);
                    const bool keep_hot = (!will_spill) || (blk < keep_sink) || (blk >= tail_start);

                    uint8_t * dst_blk = nullptr;
                    int32_t   slot    = -1;
                    if (keep_hot) {
                        slot = L.next_fresh_slot++;
                        note_high_water(L);
                        dst_blk = slot_data(kvi, slot);
                    } else {
                        dst_blk = stage_blk.data();
                    }

                    // Zero tail if partial block or padding region
                    if (chunk < kBlockSize) {
                        std::memset(dst_blk, 0, block_stride_bytes_);
                    }

                    for (int dt = 0; dt < chunk; ++dt) {
                        const int rt = rel_tok0 + dt;
                        for (int hk = 0; hk < n_head_kv_; ++hk) {
                            const uint8_t * src_k =
                                k_in.data() + (static_cast<size_t>(rt) * static_cast<size_t>(n_head_kv_) +
                                               static_cast<size_t>(hk)) * k_tok_bytes_;
                            uint8_t * dst_k =
                                dst_blk + (static_cast<size_t>(hk) * kBlockSize + static_cast<size_t>(dt)) * k_tok_bytes_;
                            std::memcpy(dst_k, src_k, k_tok_bytes_);

                            const uint8_t * src_v =
                                v_in.data() + (static_cast<size_t>(rt) * static_cast<size_t>(n_head_kv_) +
                                               static_cast<size_t>(hk)) * v_tok_bytes_;
                            uint8_t * dst_v =
                                dst_blk + v_section_off_ +
                                (static_cast<size_t>(hk) * kBlockSize + static_cast<size_t>(dt)) * v_tok_bytes_;
                            std::memcpy(dst_v, src_v, v_tok_bytes_);
                        }
                    }

                    if (keep_hot) {
                        L.blk_to_slot[static_cast<size_t>(blk)] = slot;
                        auto & sm   = L.slots[static_cast<size_t>(slot)];
                        sm.blk_id   = blk;
                        sm.dirty    = 1u; // not written to spill_fd_ yet; flushed lazily only if ever evicted!
                        sm.pin_epoch = 0u;
                        lru_link_front(L, slot);
                    } else {
                        const off_t foff = file_offset(kvi, blk);
                        if (pwrite_exact_noexcept(spill_fd_, dst_blk, block_stride_bytes_, foff) != 0) return false;
                        fadvise_dontneed(foff, block_stride_bytes_);
                        L.blk_on_disk[static_cast<size_t>(blk)] = 1u;
                        ++on_disk_blocks_;
                        stat_pwrite_bytes_ += block_stride_bytes_;
                    }
                }
            }

            L.max_written_blk = n_blks - 1;
            layer_off += k_layer_bytes + v_layer_bytes;
        }

        publish_spill_bytes();
        if (will_spill) {
            fadvise_dontneed_all();
        }
        return (::fseeko(fp, layer_off, SEEK_SET) == 0);
    }

private:
    struct SlotMeta {
        int32_t  blk_id    = -1;
        int32_t  prev      = -1;
        int32_t  next      = -1;
        uint32_t pin_epoch = 0u;
        uint8_t  dirty     = 0u;
    };

    struct Layer {
        uint8_t *              arena = nullptr;
        std::vector<int32_t>   blk_to_slot;
        std::vector<uint8_t>   blk_on_disk;
        std::vector<SlotMeta>  slots;
        int32_t                lru_head         = -1;
        int32_t                lru_tail         = -1;
        int32_t                next_fresh_slot  = 0;
        int32_t                high_water_slots = 0;
        int32_t                max_written_blk  = -1;
        uint32_t               cur_pin_epoch    = 0u;
    };

    struct AssignedMiss {
        int32_t new_blk   = -1;
        int32_t slot      = -1;
        int32_t old_blk   = -1;
        uint8_t was_dirty = 0u;
        uint8_t was_fresh = 0u;
    };

    struct IoJob {
        int32_t blk_id = -1;
        int32_t slot   = -1;
        off_t   off    = 0;
    };

    bool        active_               = false;
    int         n_layer_              = 0;
    int         max_ctx_              = 0;
    int         n_head_kv_            = 0;
    int         head_dim_             = 0;
    bool        k8v4_                 = true;
    int         blocks_per_layer_cap_ = 0;
    int         hot_blocks_           = kDefaultHotBlocks;
    int         sink_blocks_          = 4;
    int         recent_blocks_        = 32;

    size_t      blocks_per_head_      = 0;
    size_t      k_tok_bytes_          = 0;
    size_t      v_tok_bytes_          = 0;
    size_t      k_section_bytes_      = 0;
    size_t      v_section_off_        = 0;
    size_t      v_section_bytes_      = 0;
    size_t      block_stride_bytes_   = 0;

    uint8_t *   arena_                = nullptr;
    size_t      arena_bytes_          = 0;
    std::vector<Layer> layers_;

    std::string spill_dir_;
    std::string model_dir_;
    std::string opened_spill_dir_;
    int         spill_fd_             = -1;
    size_t      on_disk_blocks_       = 0;
    size_t      total_high_water_slots_ = 0;
    size_t      cached_metadata_bytes_  = 0;
    std::atomic<size_t> cached_ram_bytes_{0};
    std::atomic<size_t> cached_max_ram_bytes_{0};
    std::atomic<size_t> cached_spill_bytes_{0};

    size_t metadata_bytes_uncached() const noexcept {
        const size_t per_layer =
            static_cast<size_t>(blocks_per_layer_cap_) * (sizeof(int32_t) + sizeof(uint8_t)) +
            static_cast<size_t>(hot_blocks_) * sizeof(SlotMeta);
        return static_cast<size_t>(n_layer_) * per_layer +
               dedup_epoch_.size() * sizeof(uint32_t);
    }

    inline void note_high_water(Layer & L) noexcept {
        if (L.next_fresh_slot > L.high_water_slots) {
            const size_t delta = static_cast<size_t>(L.next_fresh_slot - L.high_water_slots);
            L.high_water_slots = L.next_fresh_slot;
            total_high_water_slots_ += delta;
            cached_ram_bytes_.store(
                total_high_water_slots_ * block_stride_bytes_ + cached_metadata_bytes_,
                std::memory_order_relaxed);
        }
    }

    inline void publish_spill_bytes() noexcept {
        cached_spill_bytes_.store(on_disk_blocks_ * block_stride_bytes_, std::memory_order_relaxed);
    }

    // Reusable zero-alloc scratch for prefetch_blocks / prefetch_tokens
    std::vector<uint32_t>     dedup_epoch_;
    uint32_t                  cur_dedup_epoch_ = 0u;
    std::vector<int>          miss_blks_;
    std::vector<AssignedMiss> assigned_misses_;
    std::vector<IoJob>        evict_jobs_;
    std::vector<IoJob>        read_jobs_;
    std::vector<int>          tmp_blks_;

    // Telemetry
    uint64_t stat_hits_               = 0;
    uint64_t stat_misses_             = 0;
    uint64_t stat_evicts_written_     = 0;
    uint64_t stat_evicts_clean_       = 0;
    uint64_t stat_pread_bytes_        = 0;
    uint64_t stat_pwrite_bytes_       = 0;
    uint64_t stat_prefetch_calls_     = 0;
    uint64_t fadv_evicts_since_sweep_ = 0;
    mutable uint64_t last_printed_lookups_ = ~0ULL;

    uint8_t * slot_data(int kvi, int32_t slot) noexcept {
        return layers_[static_cast<size_t>(kvi)].arena +
               static_cast<size_t>(slot) * block_stride_bytes_;
    }

    const uint8_t * slot_data_const(int kvi, int32_t slot) const noexcept {
        return layers_[static_cast<size_t>(kvi)].arena +
               static_cast<size_t>(slot) * block_stride_bytes_;
    }

    off_t file_offset(int kvi, int32_t blk_id) const noexcept {
        const uint64_t idx =
            static_cast<uint64_t>(kvi) * static_cast<uint64_t>(blocks_per_layer_cap_) +
            static_cast<uint64_t>(blk_id);
        return static_cast<off_t>(idx * static_cast<uint64_t>(block_stride_bytes_));
    }

    bool is_protected_blk(const Layer & L, int32_t blk_id) const noexcept {
        if (blk_id < sink_blocks_) return true;
        if (L.max_written_blk >= 0 && blk_id > L.max_written_blk - recent_blocks_) return true;
        return false;
    }

    static uint32_t next_pin_epoch(Layer & L) noexcept {
        if (++L.cur_pin_epoch == 0u) {
            for (auto & sm : L.slots) sm.pin_epoch = 0u;
            L.cur_pin_epoch = 1u;
        }
        return L.cur_pin_epoch;
    }

    uint32_t next_dedup_epoch() noexcept {
        if (++cur_dedup_epoch_ == 0u) {
            std::fill(dedup_epoch_.begin(), dedup_epoch_.end(), 0u);
            cur_dedup_epoch_ = 1u;
        }
        return cur_dedup_epoch_;
    }

    static void lru_link_front(Layer & L, int32_t s) noexcept {
        auto & sm = L.slots[static_cast<size_t>(s)];
        sm.prev = -1;
        sm.next = L.lru_head;
        if (L.lru_head >= 0) {
            L.slots[static_cast<size_t>(L.lru_head)].prev = s;
        } else {
            L.lru_tail = s;
        }
        L.lru_head = s;
    }

    static void lru_unlink(Layer & L, int32_t s) noexcept {
        auto & sm = L.slots[static_cast<size_t>(s)];
        if (sm.prev >= 0) {
            L.slots[static_cast<size_t>(sm.prev)].next = sm.next;
        } else if (L.lru_head == s) {
            L.lru_head = sm.next;
        }
        if (sm.next >= 0) {
            L.slots[static_cast<size_t>(sm.next)].prev = sm.prev;
        } else if (L.lru_tail == s) {
            L.lru_tail = sm.prev;
        }
        sm.prev = -1;
        sm.next = -1;
    }

    static void lru_touch(Layer & L, int32_t s) noexcept {
        if (L.lru_head == s) return;
        lru_unlink(L, s);
        lru_link_front(L, s);
    }

    static void lru_move_tail(Layer & L, int32_t s) noexcept {
        if (L.lru_tail == s) return;
        lru_unlink(L, s);
        auto & sm = L.slots[static_cast<size_t>(s)];
        sm.next = -1;
        sm.prev = L.lru_tail;
        if (L.lru_tail >= 0) {
            L.slots[static_cast<size_t>(L.lru_tail)].next = s;
        } else {
            L.lru_head = s;
        }
        L.lru_tail = s;
    }

    int32_t pick_lru_victim(const Layer & L, uint32_t pin_ep) const noexcept {
        // Pass 1: strict protection (skip current pin_ep, sink blocks, and active recent frontier).
        for (int32_t s = L.lru_tail; s >= 0; s = L.slots[static_cast<size_t>(s)].prev) {
            const auto & sm = L.slots[static_cast<size_t>(s)];
            if (pin_ep != 0u && sm.pin_epoch == pin_ep) continue;
            if (sm.blk_id >= 0 && is_protected_blk(L, sm.blk_id)) continue;
            return s;
        }
        // Pass 2: fallback if all unpinned slots are sink/recent (e.g. tiny hot pool).
        for (int32_t s = L.lru_tail; s >= 0; s = L.slots[static_cast<size_t>(s)].prev) {
            const auto & sm = L.slots[static_cast<size_t>(s)];
            if (pin_ep != 0u && sm.pin_epoch == pin_ep) continue;
            return s;
        }
        return -1;
    }

    int32_t claim_slot_single(int kvi, Layer & L, uint32_t protect_epoch, bool & out_was_fresh) {
        if (L.next_fresh_slot < hot_blocks_) {
            out_was_fresh = true;
            const int32_t s = L.next_fresh_slot++;
            return s;
        }
        out_was_fresh = false;
        const int32_t vic = pick_lru_victim(L, protect_epoch);
        if (vic < 0) {
            throw std::runtime_error("MFlashKvStore: no evictable slot available for write");
        }
        auto & sm = L.slots[static_cast<size_t>(vic)];
        const int32_t old_blk = sm.blk_id;
        if (old_blk >= 0) {
            if (sm.dirty) {
                ensure_spill_fd();
                const off_t foff = file_offset(kvi, old_blk);
                pwrite_exact(spill_fd_, slot_data(kvi, vic), block_stride_bytes_, foff);
                fadvise_dontneed(foff, block_stride_bytes_);
                if (L.blk_on_disk[static_cast<size_t>(old_blk)] == 0u) {
                    L.blk_on_disk[static_cast<size_t>(old_blk)] = 1u;
                    ++on_disk_blocks_;
                    publish_spill_bytes();
                }
                ++stat_evicts_written_;
                stat_pwrite_bytes_ += block_stride_bytes_;
                if (++fadv_evicts_since_sweep_ >= 256u) {
                    fadvise_dontneed_all();
                    fadv_evicts_since_sweep_ = 0u;
                }
            } else {
                ++stat_evicts_clean_;
            }
            L.blk_to_slot[static_cast<size_t>(old_blk)] = -1;
            sm.blk_id = -1;
            sm.dirty  = 0u;
        }
        return vic;
    }

    static void mkdir_p(const std::string & dir) noexcept {
        if (dir.empty()) return;
        std::string cur;
        cur.reserve(dir.size());
        for (size_t i = 0; i < dir.size(); ++i) {
            cur.push_back(dir[i]);
            if (dir[i] == '/' && cur.size() > 1) {
                (void)::mkdir(cur.c_str(), 0700);
            }
        }
        (void)::mkdir(dir.c_str(), 0700);
    }

    // Spill directory search order: strictly prefer fast native f2fs/ext4/tmpfs over Android /sdcard FUSE!
    //   1) Explicit spill_dir_ (e.g. --kv-spill-dir or Android app cacheDir)
    //   2) QUANTA_MFLASH_DIR env override
    //   3) TMPDIR env (e.g. /data/local/tmp or app native f2fs cache dir)
    //   4) /data/local/tmp on Android (native f2fs, 3x-5x faster than /sdcard FUSE!)
    //   5) /tmp
    //   6) model_dir_ ONLY as last-resort fallback
    std::vector<std::string> candidate_spill_dirs() const {
        std::vector<std::string> dirs;
        auto push_dir = [&](const std::string & d) {
            if (d.empty()) return;
            for (const auto & e : dirs) if (e == d) return;
            dirs.push_back(d);
        };
        push_dir(spill_dir_);
        if (const char * env_mf = std::getenv("QUANTA_MFLASH_DIR"); env_mf && env_mf[0] != '\0') {
            push_dir(env_mf);
        }
        if (const char * env_tmp = std::getenv("TMPDIR"); env_tmp && env_tmp[0] != '\0') {
            push_dir(env_tmp);
        }
#if defined(__APPLE__) && defined(_CS_DARWIN_USER_TEMP_DIR)
        {
            char darwin_tmp[4096];
            const size_t n = ::confstr(_CS_DARWIN_USER_TEMP_DIR, darwin_tmp, sizeof(darwin_tmp));
            if (n > 0 && n < sizeof(darwin_tmp) && darwin_tmp[0] != '\0') {
                push_dir(darwin_tmp);
            }
        }
#endif
#if defined(__ANDROID__)
        push_dir("/data/local/tmp");
#endif
        push_dir("/tmp");
        push_dir(model_dir_);
        return dirs;
    }

    void ensure_spill_fd() {
        if (spill_fd_ >= 0) return;

        const std::vector<std::string> dirs = candidate_spill_dirs();

        static std::atomic<uint64_t> s_seq{0};
        const long long pid = static_cast<long long>(::getpid());
        int last_err = 0;

        for (const auto & dir : dirs) {
            mkdir_p(dir);
            for (int attempt = 0; attempt < 8; ++attempt) {
                const uint64_t seq = s_seq.fetch_add(1u, std::memory_order_relaxed);
                std::string path = dir;
                if (!path.empty() && path.back() != '/') path.push_back('/');
                path += "tarkh_mflash_kv_" + std::to_string(pid) + "_" + std::to_string(seq) + ".bin";
                const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
                if (fd >= 0) {
                    // Immediately unlink so even SIGKILL/OOM leaves ZERO orphan files on UFS/SSD!
                    (void)::unlink(path.c_str());
#if defined(__APPLE__)
#if defined(F_NOCACHE)
                    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#if defined(F_RDAHEAD)
                    (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
#endif
                    spill_fd_        = fd;
                    opened_spill_dir_ = dir;
                    return;
                }
                last_err = errno;
                if (last_err != EEXIST) break;
            }
        }
        throw std::runtime_error("MFlashKvStore: failed to create unlinked spill file in any writable directory (errno=" +
                                 std::to_string(last_err) + ")");
    }

    static int pwrite_exact_noexcept(int fd, const void * buf, size_t nbytes, off_t off) noexcept {
        const auto * p = static_cast<const uint8_t *>(buf);
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t w = ::pwrite(fd, p + done, nbytes - done, off + static_cast<off_t>(done));
            if (w > 0) {
                done += static_cast<size_t>(w);
            } else if (w < 0 && errno == EINTR) {
                continue;
            } else {
                const int e = (w < 0) ? errno : EIO;
                return (e != 0) ? e : EIO;
            }
        }
        return 0;
    }

    static void pwrite_exact(int fd, const void * buf, size_t nbytes, off_t off) {
        const int err = pwrite_exact_noexcept(fd, buf, nbytes, off);
        if (err != 0) {
            throw std::runtime_error("MFlashKvStore: pwrite failed (errno=" + std::to_string(err) + ")");
        }
    }

    static int pread_exact_noexcept(int fd, void * buf, size_t nbytes, off_t off) noexcept {
        auto * p = static_cast<uint8_t *>(buf);
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t r = ::pread(fd, p + done, nbytes - done, off + static_cast<off_t>(done));
            if (r > 0) {
                done += static_cast<size_t>(r);
            } else if (r < 0 && errno == EINTR) {
                continue;
            } else {
                const int e = (r < 0) ? errno : EIO;
                return (e != 0) ? e : EIO;
            }
        }
        return 0;
    }

    static void pread_exact(int fd, void * buf, size_t nbytes, off_t off) {
        const int err = pread_exact_noexcept(fd, buf, nbytes, off);
        if (err != 0) {
            throw std::runtime_error("MFlashKvStore: pread failed (errno=" + std::to_string(err) + ")");
        }
    }

    void fadvise_dontneed(off_t off, size_t len) const noexcept {
#if (defined(__linux__) || defined(__ANDROID__)) && defined(POSIX_FADV_DONTNEED)
        if (spill_fd_ >= 0 && len > 0) {
            (void)::posix_fadvise(spill_fd_, off, static_cast<off_t>(len), POSIX_FADV_DONTNEED);
        }
#else
        (void)off;
        (void)len;
#endif
    }

    void fadvise_dontneed_all() const noexcept {
#if (defined(__linux__) || defined(__ANDROID__)) && defined(POSIX_FADV_DONTNEED)
        if (spill_fd_ >= 0) {
            (void)::posix_fadvise(spill_fd_, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
    }

    void cleanup() noexcept {
        if (arena_ != nullptr && arena_bytes_ > 0) {
            ::munmap(arena_, arena_bytes_);
        }
        arena_       = nullptr;
        arena_bytes_ = 0;
        if (spill_fd_ >= 0) {
            ::close(spill_fd_);
            spill_fd_ = -1;
        }
        layers_.clear();
        dedup_epoch_.clear();
        miss_blks_.clear();
        assigned_misses_.clear();
        evict_jobs_.clear();
        read_jobs_.clear();
        tmp_blks_.clear();
        opened_spill_dir_.clear();
        on_disk_blocks_ = 0;
        total_high_water_slots_ = 0;
        cached_metadata_bytes_ = 0;
        cached_ram_bytes_.store(0u, std::memory_order_relaxed);
        cached_max_ram_bytes_.store(0u, std::memory_order_relaxed);
        cached_spill_bytes_.store(0u, std::memory_order_relaxed);
        active_ = false;
    }
};

} // namespace qc
