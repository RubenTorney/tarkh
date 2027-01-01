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
#include "win_compat.hpp"

#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <thread>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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

// Parse optional QUANTA_MFLASH_PREROPE env override (default -1 = auto: OFF for <=256K, ON for >256K).
//   0 / false / off / no  -> force OFF (returns 0)
//   1 / true  / on  / yes -> force ON  (returns 1)
inline int read_mflash_prerope_env() noexcept {
    const char * s = std::getenv("QUANTA_MFLASH_PREROPE");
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

// Parse optional QUANTA_MFLASH_TOMO env override (default 0: static bell-curve tomography can
// starve early QSA layers on tight hot pools; superseded by MFlashKV v3.2 online elastic rebalancing).
inline bool read_mflash_tomo_env() noexcept {
    const char * s = std::getenv("QUANTA_MFLASH_TOMO");
    if (!s || s[0] == '\0') return false;
    return (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "on") == 0);
}

// Parse optional QUANTA_MFLASH_ELASTIC env override (-1 = auto: ON when adaptive per-layer BinKV
// creates real working-set asymmetry, OFF under uniform BinKV-256 to avoid uniform-budget churn).
inline int read_mflash_elastic_env() noexcept {
    const char * s = std::getenv("QUANTA_MFLASH_ELASTIC");
    if (!s || s[0] == '\0') return -1;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "off") == 0) return 0;
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "on") == 0) return 1;
    return -1;
}

// Parse optional QUANTA_MFLASH_ASYNC env override (default 1 = L-3 async background I/O prefetcher).
inline bool read_mflash_async_env() noexcept {
    const char * s = std::getenv("QUANTA_MFLASH_ASYNC");
    if (!s || s[0] == '\0') return true;
    return !(std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "off") == 0);
}

// Parse optional QUANTA_MFLASH_RI env override (HorizonKV v0.3/v0.4 adaptive refresh cadence; default 16, 1 = every token).
inline int read_mflash_ri_env() noexcept {
    const char * s = std::getenv("QUANTA_MFLASH_RI");
    if (!s || s[0] == '\0') return 4;
    const long v = std::strtol(s, nullptr, 10);
    if (v < 1) return 1;
    if (v > 64) return 64;
    return static_cast<int>(v);
}

class MFlashKvStore {
public:
    static constexpr int    kBlockShift       = 4;
    static constexpr int    kBlockSize        = 1 << kBlockShift; // 16 tokens/block
    static constexpr int    kBlockMask        = kBlockSize - 1;
    static constexpr size_t kAlignBytes       = 4096u;              // 4 KiB flash page stride
    static constexpr int    kDefaultHotBlocks = 512;                // 512 * 16 = 8,192 tok/layer

    struct Stats {
        uint64_t hits              = 0;
        uint64_t misses            = 0;
        uint64_t evicts_written    = 0;
        uint64_t evicts_clean      = 0;
        uint64_t pread_bytes       = 0;
        uint64_t pwrite_bytes      = 0;
        uint64_t prefetch_calls    = 0;
        uint64_t async_submits       = 0;
        uint64_t async_all_hit       = 0;
        uint64_t async_pread_bytes   = 0;
        uint64_t rebalance_transfers = 0;
        size_t   ram_bytes           = 0;
        size_t   max_ram_bytes       = 0;
        size_t   spill_bytes         = 0;
    };

    MFlashKvStore() = default;
    ~MFlashKvStore() { cleanup(); }
    MFlashKvStore(const MFlashKvStore &) = delete;
    MFlashKvStore & operator=(const MFlashKvStore &) = delete;

    // Compute 4 KiB-aligned stride for one 16-token block (used for RAM/disk budgeting before init).
    static size_t compute_block_stride_bytes(int n_head_kv, int head_dim, bool k8v4, bool k_q4 = false) noexcept {
        if (n_head_kv <= 0 || head_dim <= 0) return 0u;
        const size_t nb = static_cast<size_t>(head_dim / 32);
        const size_t k_sec = static_cast<size_t>(n_head_kv) * kBlockSize * nb *
                             (k_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        const size_t v_off = (k_sec + 63u) & ~size_t(63u);
        const size_t v_sec = static_cast<size_t>(n_head_kv) * kBlockSize * nb *
                             ((k8v4 || k_q4) ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        return (v_off + v_sec + kAlignBytes - 1u) & ~(kAlignBytes - 1u);
    }

    // Tarkh v2.5 RAM-Aware Zero-Write SSD Hot-Pool Auto-Sizer:
    // - Keeps tight 6-12 GB mobile devices and 8 GB SBCs strictly at `base_hot_blocks` (~60-112 MiB)
    //   so Android kswapd and iOS Jetsam remain 100% protected.
    // - On 16 GB+ Pi 5 / Desktop / Mac hosts with ample post-model free RAM above a 3.5 GiB OS floor,
    //   scales the lazy anonymous mmap hot pool up to 512 MiB (1024 MiB on >=24 GB hosts) so 32K-128K
    //   sessions stay 100% in RAM with 0 bytes written to SSD and 0 extra physical pages on short chats.
    static int compute_ram_aware_hot_blocks(
        int n_layer,
        int max_ctx,
        size_t blk_stride,
        int base_hot_blocks,
        uint64_t total_ram_bytes,
        uint64_t safe_usable_bytes,
        uint64_t model_footprint_bytes,
        bool is_mobile_os) noexcept {
        const int base = std::max(8, base_hot_blocks);
        if (n_layer <= 0 || max_ctx <= 0 || blk_stride == 0u || total_ram_bytes == 0u) {
            return base;
        }
        const int cap_blocks = std::max(8, (max_ctx + kBlockSize - 1) / kBlockSize);
        if (cap_blocks <= base) return cap_blocks;

        constexpr uint64_t kGiB = 1ULL << 30;
        constexpr uint64_t kMiB = 1ULL << 20;
        const uint64_t min_total = is_mobile_os ? ((14ULL * kGiB) + (512ULL * kMiB))
                                                : ((13ULL * kGiB) + (512ULL * kMiB));
        if (total_ram_bytes <= min_total) {
            return base;
        }

        const uint64_t post_model = (total_ram_bytes > model_footprint_bytes)
            ? (total_ram_bytes - model_footprint_bytes)
            : 0ULL;
        const uint64_t eff_free = (safe_usable_bytes > 0ULL)
            ? std::min(safe_usable_bytes, post_model)
            : post_model;
        const uint64_t reserve_floor = (3ULL * kGiB) + (512ULL * kMiB); // 3.5 GiB OS + page-cache headroom
        if (eff_free <= reserve_floor) {
            return base;
        }

        const uint64_t surplus = eff_free - reserve_floor;
        uint64_t cap_bytes = 512ULL * kMiB;
        if (is_mobile_os) {
            cap_bytes = 256ULL * kMiB;
        } else if (total_ram_bytes >= 24ULL * kGiB) {
            cap_bytes = 1024ULL * kMiB;
        }
        const uint64_t per_step_bytes = static_cast<uint64_t>(n_layer) * static_cast<uint64_t>(blk_stride);
        if (per_step_bytes == 0ULL) return base;

        const uint64_t base_bytes = static_cast<uint64_t>(base) * per_step_bytes;
        const uint64_t div_share = is_mobile_os ? uint64_t(4) : uint64_t(3);
        const uint64_t target_bytes = std::min(cap_bytes, std::max(base_bytes, surplus / div_share));
        int scaled = static_cast<int>(target_bytes / per_step_bytes);
        scaled = (scaled / 64) * 64;
        if (scaled < base) scaled = base;
        if (scaled > cap_blocks) scaled = cap_blocks;
        return scaled;
    }

    void init(int n_layer, int max_ctx, int n_head_kv, int head_dim, bool k8v4,
              int hot_blocks_per_layer = kDefaultHotBlocks,
              const std::string & spill_dir = "",
              const std::string & model_dir = "",
              bool k_q4 = false,
              bool elastic_hint = false) {
        cleanup();
        if (n_layer <= 0 || max_ctx <= 0 || n_head_kv <= 0 || head_dim <= 0 || (head_dim % 32) != 0) {
            throw std::invalid_argument("MFlashKvStore::init invalid geometry");
        }

        n_layer_         = n_layer;
        max_ctx_         = max_ctx;
        n_head_kv_       = n_head_kv;
        head_dim_        = head_dim;
        blocks_per_head_ = static_cast<size_t>(head_dim / 32);
        k_q4_            = k_q4;
        k8v4_            = k8v4 || k_q4;

        blocks_per_layer_cap_ = (max_ctx_ + kBlockSize - 1) / kBlockSize;
        const int req_hot     = (hot_blocks_per_layer > 0) ? hot_blocks_per_layer : kDefaultHotBlocks;
        // Clamp hot_blocks_ to [min(8, cap), cap] so small-ctx configs never over-allocate.
        hot_blocks_ = std::min(blocks_per_layer_cap_, std::max(std::min(8, blocks_per_layer_cap_), req_hot));

        // Adaptive pin protection: default 4 sink blocks (64 tok) + 32 recent blocks (512 tok = 2x BinKV local)
        // when hot_blocks_ >= 256, leaving ~476 historical Exact-LRU slots inside an 80 MiB (512-blk) pool!
        sink_blocks_   = std::min(4, std::max(0, hot_blocks_ / 8));
        recent_blocks_ = std::min(32, std::max(1, hot_blocks_ / 8));

        // Tarkh v2.5 (HorizonKV Per-Layer Tomography): weight middle/deep QSA induction layers higher
        // inside the EXACT SAME total hot RAM budget (0 extra bytes!) when n_layer == 10 and spilling.
        std::vector<int32_t> per_layer_hot(static_cast<size_t>(n_layer_), static_cast<int32_t>(hot_blocks_));
        const bool use_tomo = read_mflash_tomo_env() &&
                              (n_layer_ == 10) &&
                              (hot_blocks_ >= 48) &&
                              (hot_blocks_ < blocks_per_layer_cap_);
        if (use_tomo) {
            static constexpr double kQwen4TomoW[10] = {
                0.80, 0.85, 0.95, 1.05, 1.15, 1.20, 1.15, 1.05, 0.95, 0.85
            };
            const int32_t min_l = std::max<int32_t>(32, std::min<int32_t>(hot_blocks_, sink_blocks_ + recent_blocks_ + 16));
            const int64_t target_sum = static_cast<int64_t>(n_layer_) * static_cast<int64_t>(hot_blocks_);
            int64_t cur_sum = 0;
            for (int il = 0; il < n_layer_; ++il) {
                int32_t h = static_cast<int32_t>(std::lround(static_cast<double>(hot_blocks_) * kQwen4TomoW[il]));
                h = std::clamp<int32_t>(h, min_l, static_cast<int32_t>(blocks_per_layer_cap_));
                per_layer_hot[static_cast<size_t>(il)] = h;
                cur_sum += h;
            }
            // Rebalance rounding delta strictly so sum(per_layer_hot) == target_sum (0 extra bytes RAM!)
            for (int guard = 0; cur_sum != target_sum && guard < 256; ++guard) {
                const int il = 5 + ((guard & 1) ? -(guard / 2) : (guard / 2));
                const int idx = ((il % n_layer_) + n_layer_) % n_layer_;
                if (cur_sum < target_sum && per_layer_hot[static_cast<size_t>(idx)] < blocks_per_layer_cap_) {
                    ++per_layer_hot[static_cast<size_t>(idx)];
                    ++cur_sum;
                } else if (cur_sum > target_sum && per_layer_hot[static_cast<size_t>(idx)] > min_l) {
                    --per_layer_hot[static_cast<size_t>(idx)];
                    --cur_sum;
                }
            }
        }
        min_hot_blocks_ = hot_blocks_;
        total_hot_blocks_ = 0;
        for (int il = 0; il < n_layer_; ++il) {
            min_hot_blocks_ = std::min<int>(min_hot_blocks_, per_layer_hot[static_cast<size_t>(il)]);
            total_hot_blocks_ += static_cast<size_t>(per_layer_hot[static_cast<size_t>(il)]);
        }

        k_tok_bytes_        = blocks_per_head_ * (k_q4_ ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        v_tok_bytes_        = blocks_per_head_ * (k8v4_ ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        k_section_bytes_    = static_cast<size_t>(n_head_kv_) * kBlockSize * k_tok_bytes_;
        v_section_off_      = (k_section_bytes_ + 63u) & ~size_t(63u);
        v_section_bytes_    = static_cast<size_t>(n_head_kv_) * kBlockSize * v_tok_bytes_;
        block_stride_bytes_ = (v_section_off_ + v_section_bytes_ + kAlignBytes - 1u) & ~(kAlignBytes - 1u);

        spill_dir_ = spill_dir;
        model_dir_ = model_dir;

        // Reserve 4 KiB-aligned anonymous virtual arena; OS faults physical pages lazily per slot!
        arena_bytes_ = total_hot_blocks_ * block_stride_bytes_;
        void * mem = ::mmap(nullptr, arena_bytes_, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            cleanup();
            throw std::runtime_error("MFlashKvStore: mmap anonymous hot arena failed");
        }
        arena_ = static_cast<uint8_t *>(mem);

        const int el_env = read_mflash_elastic_env();
        const bool want_elastic = (el_env == 1) || (el_env < 0 && elastic_hint);
        elastic_enabled_ = want_elastic && !use_tomo &&
                           (n_layer_ >= 2) && (hot_blocks_ >= 32) &&
                           (hot_blocks_ < blocks_per_layer_cap_);
        slots_.assign(total_hot_blocks_, SlotMeta{});
        slot_touched_.assign(total_hot_blocks_, 0u);
        layers_.resize(static_cast<size_t>(n_layer_));
        int32_t slot_off = 0;
        int32_t max_l_hot = hot_blocks_;
        for (int il = 0; il < n_layer_; ++il) {
            auto & L = layers_[static_cast<size_t>(il)];
            const int32_t l_hot = per_layer_hot[static_cast<size_t>(il)];
            max_l_hot = std::max(max_l_hot, l_hot);
            L.hot_blocks      = l_hot;
            L.init_hot_blocks = l_hot;
            L.init_slot_beg   = slot_off;
            L.init_slot_end   = slot_off + l_hot;
            L.next_init_slot  = slot_off;
            slot_off += l_hot;
            L.live_slots      = 0;
            L.free_slots.clear();
            L.blk_to_slot.assign(static_cast<size_t>(blocks_per_layer_cap_), -1);
            L.blk_on_disk.assign(static_cast<size_t>(blocks_per_layer_cap_), 0u);
            L.lru_head        = -1;
            L.lru_tail        = -1;
            L.max_written_blk = -1;
            L.cur_pin_epoch   = 0u;
            L.miss_ema        = 0.0;
        }
        const int32_t scratch_cap = elastic_enabled_
            ? std::min<int32_t>(blocks_per_layer_cap_, std::max<int32_t>(max_l_hot, hot_blocks_ * 2))
            : max_l_hot;
        main_sc_.init(blocks_per_layer_cap_, scratch_cap);
        async_sc_.init(blocks_per_layer_cap_, scratch_cap);
        async_req_blks_.reserve(static_cast<size_t>(scratch_cap));
        tmp_blks_.reserve(static_cast<size_t>(scratch_cap));

        on_disk_blocks_ = 0;
        total_high_water_slots_ = 0;
        rebalance_step_cnt_ = 0;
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
    bool   k4v4() const noexcept                { return k_q4_ && k8v4_; }
    bool   elastic_enabled() const noexcept     { return elastic_enabled_; }
    int    hot_blocks() const noexcept          { return min_hot_blocks_; }
    int    hot_blocks_for_layer(int kvi) const noexcept {
        return (kvi >= 0 && kvi < n_layer_) ? layers_[static_cast<size_t>(kvi)].hot_blocks : min_hot_blocks_;
    }
    int    hot_tokens() const noexcept          { return min_hot_blocks_ * kBlockSize; }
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
        st.hits              = stat_hits_;
        st.misses            = stat_misses_;
        st.evicts_written    = stat_evicts_written_;
        st.evicts_clean      = stat_evicts_clean_;
        st.pread_bytes       = stat_pread_bytes_;
        st.pwrite_bytes      = stat_pwrite_bytes_;
        st.prefetch_calls    = stat_prefetch_calls_;
        st.async_submits       = stat_async_submits_;
        st.async_all_hit       = stat_async_all_hit_;
        st.async_pread_bytes   = stat_async_pread_bytes_;
        st.rebalance_transfers = stat_rebalance_transfers_;
        st.ram_bytes           = ram_bytes();
        st.max_ram_bytes       = max_ram_bytes();
        st.spill_bytes         = spill_bytes();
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
        stat_async_submits_        = 0;
        stat_async_all_hit_        = 0;
        stat_async_pread_bytes_    = 0;
        stat_rebalance_transfers_  = 0;
        fadv_evicts_since_sweep_   = 0;
        last_printed_lookups_      = ~0ULL;
    }

    void print_startup_banner(bool blk16_select = true) const {
        if (!active_) return;
        const auto dirs = candidate_spill_dirs();
        const char * dir_hint = !dirs.empty() ? dirs.front().c_str() : "auto-tmp";
        std::fprintf(stderr,
            "[mflash-kv] enabled: 16-tok 4K-aligned blocks (stride=%zu B, %s, blk16=%d, elastic=%d), "
            "hot_ram=%.1f MiB (avg %d blks/L x %dL, min=%d, sink=%d, recent=%d), spill_fd=lazy-unlinked (pref_dir=%s)\n",
            block_stride_bytes_, k_q4_ ? "K4V4" : (k8v4_ ? "K8V4" : "Q8_0"), blk16_select ? 1 : 0, elastic_enabled_ ? 1 : 0,
            static_cast<double>(max_ram_bytes()) / 1048576.0,
            hot_blocks_, n_layer_, min_hot_blocks_, sink_blocks_, recent_blocks_, dir_hint);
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
            "[mflash-kv] hit=%.1f%% (hits=%llu, misses=%llu) pread=%.2f MiB (async=%.2f MiB, sub=%llu, allhit=%llu) "
            "pwrite=%.2f MiB evicts=%llu (dirty=%llu) rebal=%llu hot_ram=%.1f/%.1f MiB spill=%.1f MiB (dir=%s)\n",
            hit_pct,
            static_cast<unsigned long long>(stat_hits_),
            static_cast<unsigned long long>(stat_misses_),
            static_cast<double>(stat_pread_bytes_) / 1048576.0,
            static_cast<double>(stat_async_pread_bytes_) / 1048576.0,
            static_cast<unsigned long long>(stat_async_submits_),
            static_cast<unsigned long long>(stat_async_all_hit_),
            static_cast<double>(stat_pwrite_bytes_) / 1048576.0,
            static_cast<unsigned long long>(stat_evicts_written_ + stat_evicts_clean_),
            static_cast<unsigned long long>(stat_evicts_written_),
            static_cast<unsigned long long>(stat_rebalance_transfers_),
            static_cast<double>(ram_bytes()) / 1048576.0,
            static_cast<double>(max_ram_bytes()) / 1048576.0,
            static_cast<double>(spill_bytes()) / 1048576.0,
            opened_spill_dir_.empty() ? "none" : opened_spill_dir_.c_str());
        if (stat_rebalance_transfers_ > 0 && n_layer_ <= 32) {
            std::fprintf(stderr, "[mflash-v3.2] elastic per-layer hot_blocks=[");
            for (int il = 0; il < n_layer_; ++il) {
                std::fprintf(stderr, "%s%d", (il > 0) ? "," : "", layers_[static_cast<size_t>(il)].hot_blocks);
            }
            std::fprintf(stderr, "]\n");
        }
        std::fflush(stderr);
    }

    // Tarkh v2.5 (MFlashKV v3.2): Closed-Loop Online Miss-Driven Elastic Hot-Pool Rebalancer.
    // Every `stride_steps` decode steps, shifts up to 4 hot RAM slots (O(1), 0 memcpy, 0 extra RAM!)
    // from the coolest layer (lowest cold-miss EMA, strictly above anti-starvation floor) to the hottest
    // retrieval layer (highest cold-miss EMA), automatically adapting to real per-layer attention entropy!
    bool maybe_rebalance(int stride_steps = 16) noexcept {
        if (!active_ || !elastic_enabled_ || n_layer_ < 2 || spill_fd_ < 0) return false;
        if (stride_steps > 1 && (++rebalance_step_cnt_ % static_cast<uint64_t>(stride_steps)) != 0u) {
            return false;
        }
        try { async_prefetch_drain_all(); } catch (...) { return false; }

        const int32_t floor_l = std::min<int32_t>(
            hot_blocks_,
            std::max<int32_t>(sink_blocks_ + recent_blocks_ + 8, (hot_blocks_ * 55) / 100));
        const int32_t ceil_l = std::min<int32_t>(blocks_per_layer_cap_, hot_blocks_ * 2);

        int recv_i = -1;
        double max_ema = 1.25;
        for (int il = 0; il < n_layer_; ++il) {
            const auto & L = layers_[static_cast<size_t>(il)];
            if (L.hot_blocks < ceil_l && L.miss_ema > max_ema) {
                max_ema = L.miss_ema;
                recv_i = il;
            }
        }
        if (recv_i < 0) return false;

        int donor_i = -1;
        double min_ema = max_ema * 0.50;
        for (int il = 0; il < n_layer_; ++il) {
            if (il == recv_i) continue;
            const auto & L = layers_[static_cast<size_t>(il)];
            if (L.hot_blocks > floor_l && L.miss_ema <= min_ema && (max_ema - L.miss_ema) >= 0.75) {
                min_ema = L.miss_ema;
                donor_i = il;
            }
        }
        if (donor_i < 0) return false;

        auto & donor = layers_[static_cast<size_t>(donor_i)];
        auto & recv  = layers_[static_cast<size_t>(recv_i)];
        const int32_t n_xfer = std::min<int32_t>(4, std::min<int32_t>(donor.hot_blocks - floor_l, ceil_l - recv.hot_blocks));
        if (n_xfer <= 0) return false;

        int transferred = 0;
        for (int k = 0; k < n_xfer; ++k) {
            int32_t s = -1;
            if (!donor.free_slots.empty()) {
                s = donor.free_slots.back();
                donor.free_slots.pop_back();
            } else if (donor.next_init_slot < donor.init_slot_end) {
                s = --donor.init_slot_end;
            } else {
                const int32_t vic = pick_lru_victim(donor, 0u);
                if (vic < 0) break;
                auto & sm = slots_[static_cast<size_t>(vic)];
                const int32_t old_blk = sm.blk_id;
                if (old_blk >= 0) {
                    if (sm.dirty) {
                        const off_t foff = file_offset(donor_i, old_blk);
                        if (pwrite_exact_noexcept(spill_fd_, slot_data(donor_i, vic), block_stride_bytes_, foff) != 0) {
                            break;
                        }
                        fadvise_dontneed(foff, block_stride_bytes_);
                        if (donor.blk_on_disk[static_cast<size_t>(old_blk)] == 0u) {
                            donor.blk_on_disk[static_cast<size_t>(old_blk)] = 1u;
                            ++on_disk_blocks_;
                            publish_spill_bytes();
                        }
                        ++stat_evicts_written_;
                        stat_pwrite_bytes_ += block_stride_bytes_;
                    } else {
                        ++stat_evicts_clean_;
                    }
                    donor.blk_to_slot[static_cast<size_t>(old_blk)] = -1;
                }
                lru_unlink(donor, vic);
                --donor.live_slots;
                sm = SlotMeta{};
                s = vic;
            }
            if (s < 0) break;
            recv.free_slots.push_back(s);
            --donor.hot_blocks;
            ++recv.hot_blocks;
            ++stat_rebalance_transfers_;
            ++transferred;
        }
        if (transferred > 0) {
            int32_t new_min = layers_[0].hot_blocks;
            for (int il = 1; il < n_layer_; ++il) {
                new_min = std::min(new_min, layers_[static_cast<size_t>(il)].hot_blocks);
            }
            min_hot_blocks_ = new_min;
            // Damp receiver/donor EMA slightly so we converge smoothly without ping-pong oscillation!
            recv.miss_ema  *= 0.75;
            donor.miss_ema  = std::max(donor.miss_ema, 0.25);
        }
        return transferred > 0;
    }

    // Clears LRU state and marks all blocks clean without reallocating the hot RAM arena!
    void reset(bool release_disk = true) {
        if (!active_) return;
        async_prefetch_drain_all();
        std::fill(slots_.begin(), slots_.end(), SlotMeta{});
        int32_t slot_off = 0;
        min_hot_blocks_ = hot_blocks_;
        for (auto & L : layers_) {
            L.hot_blocks      = L.init_hot_blocks;
            L.init_slot_beg   = slot_off;
            L.init_slot_end   = slot_off + L.init_hot_blocks;
            L.next_init_slot  = slot_off;
            slot_off += L.init_hot_blocks;
            min_hot_blocks_   = std::min<int>(min_hot_blocks_, L.hot_blocks);
            L.live_slots      = 0;
            L.free_slots.clear();
            std::fill(L.blk_to_slot.begin(), L.blk_to_slot.end(), -1);
            std::fill(L.blk_on_disk.begin(), L.blk_on_disk.end(), 0u);
            L.lru_head        = -1;
            L.lru_tail        = -1;
            L.max_written_blk = -1;
            L.cur_pin_epoch   = 0u;
            L.miss_ema        = 0.0;
        }
        rebalance_step_cnt_ = 0;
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
        async_prefetch_drain_all();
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
                    auto & sm = slots_[static_cast<size_t>(s)];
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
        async_prefetch_wait(kvi);
        auto & L = layers_[static_cast<size_t>(kvi)];
        const int32_t blk = pos >> kBlockShift;
        const int off     = pos & kBlockMask;

        int32_t s = L.blk_to_slot[static_cast<size_t>(blk)];
        if (s >= 0) {
            slots_[static_cast<size_t>(s)].dirty = 1u;
            lru_touch(L, s);
            if (blk > L.max_written_blk) L.max_written_blk = blk;
            return s;
        }

        // Block not currently in RAM: allocate or evict an LRU slot.
        uint8_t fresh_kind = 0u; // 0=evicted, 1=init_slice, 2=donated_free
        s = claim_slot_single(kvi, L, protect_epoch, fresh_kind);

        // If writing into a block that already exists on disk (e.g. continuing a partially filled
        // block after eviction/restore, or updating an existing token), load its contents first!
        if (L.blk_on_disk[static_cast<size_t>(blk)] != 0u && (off != 0 || blk <= L.max_written_blk)) {
            const off_t foff = file_offset(kvi, blk);
            const int rd_err = pread_exact_noexcept(spill_fd_, slot_data(kvi, s), block_stride_bytes_, foff);
            if (rd_err != 0) {
                if (fresh_kind == 1u) {
                    --L.next_init_slot;
                    --L.live_slots;
                } else if (fresh_kind == 2u) {
                    L.free_slots.push_back(s);
                    --L.live_slots;
                } else {
                    auto & sm = slots_[static_cast<size_t>(s)];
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

        if (fresh_kind != 0u) {
            note_slot_touched(s);
        }
        L.blk_to_slot[static_cast<size_t>(blk)] = s;
        auto & sm   = slots_[static_cast<size_t>(s)];
        sm.blk_id   = blk;
        sm.dirty    = 1u;
        sm.pin_epoch = protect_epoch;
        if (fresh_kind != 0u) lru_link_front(L, s);
        else                  lru_touch(L, s);
        if (blk > L.max_written_blk) L.max_written_blk = blk;
        return s;
    }

    // Convenience: quantize & store one head's K (Q8_0) and V (Q4_0 or Q8_0) at token `pos`.
    // Note: call prepare_write_token(kvi, pos) once per token, then write_kv_in_slot() per head!
    void write_kv_in_slot(int kvi, int32_t ram_slot, int pos, int hkv,
                          const float * k_f32, const float * v_f32) noexcept {
        const int off = pos & kBlockMask;
        if (k_q4_) {
            quantize_q4_0(k_f32, k4_ptr_in_slot(kvi, ram_slot, off, hkv), head_dim_);
        } else {
            quantize_q8_0(k_f32, k_ptr_in_slot(kvi, ram_slot, off, hkv), head_dim_);
        }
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
            if (k_q4_) {
                std::memcpy(k4_ptr_in_slot(kvi, dst_slot, dst_off, hk),
                            k4_ptr_in_slot_const(kvi, src_slot, src_off, hk),
                            k_tok_bytes_);
            } else {
                std::memcpy(k_ptr_in_slot(kvi, dst_slot, dst_off, hk),
                            k_ptr_in_slot_const(kvi, src_slot, src_off, hk),
                            k_tok_bytes_);
            }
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

    // Copy one token's KV across full-attention layers (e.g. LoopFill Pass-1 -> Pass-2 KV sharing).
    void copy_token_across_layers(int dst_kvi, int src_kvi, int pos) {
        if (!active_ || dst_kvi == src_kvi) return;
        if (dst_kvi < 0 || dst_kvi >= n_layer_ || src_kvi < 0 || src_kvi >= n_layer_) return;
        if (pos < 0 || pos >= max_ctx_) return;

        async_prefetch_drain_all();

        const int32_t blk = pos >> kBlockShift;
        const int     off = pos & kBlockMask;
        const int b_arr[1] = {blk};
        prefetch_blocks(src_kvi, b_arr, 1, nullptr);
        const int32_t src_slot = layers_[static_cast<size_t>(src_kvi)].blk_to_slot[static_cast<size_t>(blk)];
        const int32_t dst_slot = prepare_write_token(dst_kvi, pos);
        for (int hk = 0; hk < n_head_kv_; ++hk) {
            if (k_q4_) {
                std::memcpy(k4_ptr_in_slot(dst_kvi, dst_slot, off, hk),
                            k4_ptr_in_slot_const(src_kvi, src_slot, off, hk),
                            k_tok_bytes_);
            } else {
                std::memcpy(k_ptr_in_slot(dst_kvi, dst_slot, off, hk),
                            k_ptr_in_slot_const(src_kvi, src_slot, off, hk),
                            k_tok_bytes_);
            }
            if (k8v4_) {
                std::memcpy(v4_ptr_in_slot(dst_kvi, dst_slot, off, hk),
                            v4_ptr_in_slot_const(src_kvi, src_slot, off, hk),
                            v_tok_bytes_);
            } else {
                std::memcpy(v8_ptr_in_slot(dst_kvi, dst_slot, off, hk),
                            v8_ptr_in_slot_const(src_kvi, src_slot, off, hk),
                            v_tok_bytes_);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Tarkh v2.5: Asynchronous L-3 Lookahead Background I/O Prefetcher
    // Overlaps UFS/NVMe pwrite/pread for QSA layer `kvi` behind intervening GDN layers!
    // Thread-safety contract: main thread MUST NOT touch `layers_[kvi]` between
    // `async_prefetch_begin(kvi, ...)` and `async_prefetch_wait(kvi)`.
    // ------------------------------------------------------------------------
    void async_prefetch_begin(int kvi, const int * blk_ids, int n_blks) {
        if (!active_ || n_blks <= 0 || !blk_ids || kvi < 0 || kvi >= n_layer_) return;
        if (spill_fd_ < 0) return;

        async_prefetch_drain_all();

        const auto & L = layers_[static_cast<size_t>(kvi)];
        const int cap_hot = L.hot_blocks;
        const uint32_t dep = next_dedup_epoch(main_sc_);
        async_req_blks_.clear();
        int n_cold_misses = 0;
        for (int i = 0; i < n_blks; ++i) {
            const int b = blk_ids[i];
            if (b < 0 || b >= blocks_per_layer_cap_) continue;
            if (main_sc_.dedup_epoch[static_cast<size_t>(b)] == dep) continue;
            if (static_cast<int>(async_req_blks_.size()) >= cap_hot) break;
            main_sc_.dedup_epoch[static_cast<size_t>(b)] = dep;
            async_req_blks_.push_back(b);
            if (L.blk_to_slot[static_cast<size_t>(b)] < 0 && L.blk_on_disk[static_cast<size_t>(b)] != 0u) {
                ++n_cold_misses;
            }
        }
        if (n_cold_misses == 0) {
            ++stat_async_all_hit_;
            return;
        }

        ensure_async_worker_started();
        ++stat_async_submits_;
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            async_delta_ = AsyncDelta{};
            async_err_ = 0;
            async_job_kvi_ = kvi;
            async_job_active_ = true;
            async_busy_layer_.store(kvi, std::memory_order_release);
        }
        async_cv_.notify_one();
    }

    void async_prefetch_wait(int kvi) {
        if (async_busy_layer_.load(std::memory_order_acquire) != kvi) return;
        async_prefetch_drain_all();
    }

    void async_prefetch_drain_all() {
        if (async_busy_layer_.load(std::memory_order_acquire) < 0) return;
        int err = 0;
        AsyncDelta delta{};
        {
            std::unique_lock<std::mutex> lk(async_mu_);
            async_done_cv_.wait(lk, [&]() { return !async_job_active_; });
            err = async_err_;
            delta = async_delta_;
            async_delta_ = AsyncDelta{};
            async_err_ = 0;
            async_busy_layer_.store(-1, std::memory_order_release);
        }
        merge_async_delta(delta);
        if (err != 0) {
            throw std::runtime_error("MFlashKvStore: async prefetch I/O failed (errno=" +
                                     std::to_string(err) + ")");
        }
    }

    // ------------------------------------------------------------------------
    // Batched Prefetch Path (Stage 2: deduplicate -> touch hits -> parallel pwrite/pread misses)
    // Guarantees every requested block in `blk_ids[0..n_blks)` is resident & pinned in RAM!
    // Precondition: number of unique valid blocks <= hot_blocks_for_layer(kvi).
    // ------------------------------------------------------------------------
    void prefetch_blocks(int kvi, const int * blk_ids, int n_blks, ThreadPool * pool) {
        if (!active_ || n_blks <= 0 || !blk_ids) return;
        if (kvi < 0 || kvi >= n_layer_) {
            throw std::out_of_range("MFlashKvStore::prefetch_blocks layer out of range");
        }
        async_prefetch_wait(kvi);
        ++stat_prefetch_calls_;
        AsyncDelta delta{};
        const int err = prefetch_blocks_core(kvi, blk_ids, n_blks, pool, main_sc_, /*is_async=*/false, delta);
        merge_async_delta(delta);
        if (err == -2) {
            throw std::runtime_error("MFlashKvStore::prefetch_blocks unique blocks exceed hot_blocks capacity");
        } else if (err == -3) {
            throw std::runtime_error("MFlashKvStore::prefetch_blocks no evictable slot available");
        } else if (err != 0) {
            throw std::runtime_error("MFlashKvStore: prefetch I/O failed (errno=" +
                                     std::to_string(err) + ")");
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

    const BlockQ4_0 * k4_ptr_resident(int kvi, int tok, int hkv) const noexcept {
        const auto & L   = layers_[static_cast<size_t>(kvi)];
        const int32_t s  = L.blk_to_slot[static_cast<size_t>(tok >> kBlockShift)];
        const int    off = tok & kBlockMask;
        return k4_ptr_in_slot_const(kvi, s, off, hkv);
    }

    const void * k_raw_ptr_resident(int kvi, int tok, int hkv) const noexcept {
        if (k_q4_) return static_cast<const void *>(k4_ptr_resident(kvi, tok, hkv));
        return static_cast<const void *>(k_ptr_resident(kvi, tok, hkv));
    }

    void dot_k_resident_4q(int kvi, int tok, int hkv, int nb_d,
                           const BlockQ8_0 * q0, const BlockQ8_0 * q1,
                           const BlockQ8_0 * q2, const BlockQ8_0 * q3,
                           const float * dq0, const float * dq1,
                           const float * dq2, const float * dq3,
                           float & s0, float & s1, float & s2, float & s3) const noexcept {
        if (k_q4_) {
            dot_q4_0_q8_0_nb_4q(nb_d, k4_ptr_resident(kvi, tok, hkv), q0, q1, q2, q3, dq0, dq1, dq2, dq3, s0, s1, s2, s3);
        } else {
            dot_q8_0_q8_0_nb_4q(nb_d, k_ptr_resident(kvi, tok, hkv), q0, q1, q2, q3, dq0, dq1, dq2, dq3, s0, s1, s2, s3);
        }
    }

    float dot_k_resident_f32_1r(int kvi, int tok, int hkv, int dh, const float * q) const noexcept {
        if (k_q4_) return dot_q4_0_f32_1r(dh, k4_ptr_resident(kvi, tok, hkv), q);
        return dot_q8_0_f32_1r(dh, k_ptr_resident(kvi, tok, hkv), q);
    }

    float dot_k_resident_q8_1r(int kvi, int tok, int hkv, int dh, const BlockQ8_0 * q) const noexcept {
        if (k_q4_) return dot_q4_0_q8_0_1r(dh, k4_ptr_resident(kvi, tok, hkv), q);
        return dot_q8_0_q8_0_1r(dh, k_ptr_resident(kvi, tok, hkv), q);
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

    BlockQ4_0 * k4_ptr_in_slot(int kvi, int32_t ram_slot, int off_in_blk, int hkv) noexcept {
        return reinterpret_cast<BlockQ4_0 *>(slot_data(kvi, ram_slot)) +
               (static_cast<size_t>(hkv) * kBlockSize + static_cast<size_t>(off_in_blk)) * blocks_per_head_;
    }

    const BlockQ4_0 * k4_ptr_in_slot_const(int kvi, int32_t ram_slot, int off_in_blk, int hkv) const noexcept {
        return reinterpret_cast<const BlockQ4_0 *>(slot_data_const(kvi, ram_slot)) +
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
        const_cast<MFlashKvStore *>(this)->async_prefetch_drain_all();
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
        bool any_spill = false;
        for (int kvi = 0; kvi < n_layer_; ++kvi) {
            if (n_blks > layers_[static_cast<size_t>(kvi)].hot_blocks) { any_spill = true; break; }
        }
        if (any_spill) {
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
            const int  l_hot      = L.hot_blocks;
            const bool will_spill = (n_blks > l_hot);
            const int  keep_sink  = will_spill ? std::min(sink_blocks_, l_hot) : n_blks;
            const int  keep_tail  = will_spill ? std::max(0, l_hot - keep_sink) : 0;
            const int  tail_start = will_spill ? std::max(keep_sink, n_blks - keep_tail) : n_blks;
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
                        slot = L.next_init_slot++;
                        ++L.live_slots;
                        note_slot_touched(slot);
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
                        auto & sm   = slots_[static_cast<size_t>(slot)];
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
        if (any_spill) {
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
        int32_t                hot_blocks       = kDefaultHotBlocks;
        int32_t                init_hot_blocks  = kDefaultHotBlocks;
        int32_t                init_slot_beg    = 0;
        int32_t                init_slot_end    = 0;
        int32_t                next_init_slot   = 0;
        int32_t                live_slots       = 0;
        std::vector<int32_t>   free_slots;
        std::vector<int32_t>   blk_to_slot;
        std::vector<uint8_t>   blk_on_disk;
        int32_t                lru_head         = -1;
        int32_t                lru_tail         = -1;
        int32_t                max_written_blk  = -1;
        uint32_t               cur_pin_epoch    = 0u;
        double                 miss_ema         = 0.0;
    };

    struct AssignedMiss {
        int32_t new_blk   = -1;
        int32_t slot      = -1;
        int32_t old_blk   = -1;
        uint8_t was_dirty = 0u;
        uint8_t was_fresh = 0u; // 0=evicted, 1=init_slice, 2=donated_free
    };

    struct IoJob {
        int32_t blk_id = -1;
        int32_t slot   = -1;
        off_t   off    = 0;
    };

    struct PrefetchScratch {
        std::vector<uint32_t>     dedup_epoch;
        uint32_t                  cur_dedup_epoch = 0u;
        std::vector<int>          miss_blks;
        std::vector<AssignedMiss> assigned_misses;
        std::vector<IoJob>        evict_jobs;
        std::vector<IoJob>        read_jobs;

        void init(int cap, int max_hot) {
            dedup_epoch.assign(static_cast<size_t>(cap), 0u);
            cur_dedup_epoch = 0u;
            miss_blks.reserve(static_cast<size_t>(max_hot));
            assigned_misses.reserve(static_cast<size_t>(max_hot));
            evict_jobs.reserve(static_cast<size_t>(max_hot));
            read_jobs.reserve(static_cast<size_t>(max_hot));
        }
        void clear() {
            dedup_epoch.clear();
            cur_dedup_epoch = 0u;
            miss_blks.clear();
            assigned_misses.clear();
            evict_jobs.clear();
            read_jobs.clear();
        }
    };

    struct AsyncDelta {
        int      kvi               = -1;
        uint64_t hits              = 0;
        uint64_t misses            = 0;
        uint64_t cold_reads        = 0;
        uint64_t evicts_written    = 0;
        uint64_t evicts_clean      = 0;
        uint64_t pread_bytes       = 0;
        uint64_t pwrite_bytes      = 0;
        uint64_t async_pread_bytes = 0;
        size_t   on_disk_added     = 0;
        size_t   high_water_added  = 0;
    };

    bool        active_               = false;
    bool        elastic_enabled_      = false;
    int         n_layer_              = 0;
    int         max_ctx_              = 0;
    int         n_head_kv_            = 0;
    int         head_dim_             = 0;
    bool        k8v4_                 = true;
    bool        k_q4_                 = false;
    int         blocks_per_layer_cap_ = 0;
    int         hot_blocks_           = kDefaultHotBlocks;
    int         min_hot_blocks_       = kDefaultHotBlocks;
    size_t      total_hot_blocks_     = 0;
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
    std::vector<SlotMeta> slots_;
    std::vector<uint8_t>  slot_touched_;
    std::vector<Layer>    layers_;
    uint64_t    rebalance_step_cnt_   = 0;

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
        const size_t blk_maps =
            static_cast<size_t>(n_layer_) * static_cast<size_t>(blocks_per_layer_cap_) *
            (sizeof(int32_t) + sizeof(uint8_t));
        const size_t slot_meta = total_hot_blocks_ * (sizeof(SlotMeta) + sizeof(uint8_t));
        return blk_maps + slot_meta +
               (main_sc_.dedup_epoch.size() + async_sc_.dedup_epoch.size()) * sizeof(uint32_t);
    }

    inline void note_slot_touched(int32_t slot) noexcept {
        if (slot >= 0 && static_cast<size_t>(slot) < slot_touched_.size() && slot_touched_[static_cast<size_t>(slot)] == 0u) {
            slot_touched_[static_cast<size_t>(slot)] = 1u;
            ++total_high_water_slots_;
            cached_ram_bytes_.store(
                total_high_water_slots_ * block_stride_bytes_ + cached_metadata_bytes_,
                std::memory_order_relaxed);
        }
    }

    inline void publish_spill_bytes() noexcept {
        cached_spill_bytes_.store(on_disk_blocks_ * block_stride_bytes_, std::memory_order_relaxed);
    }

    inline void merge_async_delta(const AsyncDelta & d) noexcept {
        stat_hits_              += d.hits;
        stat_misses_            += d.misses;
        stat_evicts_written_    += d.evicts_written;
        stat_evicts_clean_      += d.evicts_clean;
        stat_pread_bytes_       += d.pread_bytes;
        stat_pwrite_bytes_      += d.pwrite_bytes;
        stat_async_pread_bytes_ += d.async_pread_bytes;
        if (d.kvi >= 0 && d.kvi < n_layer_) {
            auto & L = layers_[static_cast<size_t>(d.kvi)];
            L.miss_ema = 0.85 * L.miss_ema + 0.15 * static_cast<double>(d.cold_reads);
        }
        if (d.high_water_added > 0) {
            total_high_water_slots_ += d.high_water_added;
            cached_ram_bytes_.store(
                total_high_water_slots_ * block_stride_bytes_ + cached_metadata_bytes_,
                std::memory_order_relaxed);
        }
        if (d.on_disk_added > 0) {
            on_disk_blocks_ += d.on_disk_added;
            publish_spill_bytes();
        }
        if (d.evicts_written > 0) {
            fadv_evicts_since_sweep_ += d.evicts_written;
            if (fadv_evicts_since_sweep_ >= 256u) {
                fadvise_dontneed_all();
                fadv_evicts_since_sweep_ = 0u;
            }
        }
    }

    // Reusable zero-alloc scratch for sync & async prefetch_blocks
    PrefetchScratch   main_sc_;
    PrefetchScratch   async_sc_;
    std::vector<int>  tmp_blks_;
    std::vector<int>  async_req_blks_;

    // Persistent background I/O worker (spawned lazily on first async_prefetch_begin with >= 1 miss)
    std::mutex              async_mu_;
    std::condition_variable async_cv_;
    std::condition_variable async_done_cv_;
    std::thread             async_thread_;
    bool                    async_started_    = false;
    bool                    async_stop_       = false;
    bool                    async_job_active_ = false;
    int                     async_job_kvi_    = -1;
    int                     async_err_        = 0;
    AsyncDelta              async_delta_{};
    std::atomic<int>        async_busy_layer_{-1};

    // Telemetry
    uint64_t stat_hits_               = 0;
    uint64_t stat_misses_             = 0;
    uint64_t stat_evicts_written_     = 0;
    uint64_t stat_evicts_clean_       = 0;
    uint64_t stat_pread_bytes_        = 0;
    uint64_t stat_pwrite_bytes_       = 0;
    uint64_t stat_prefetch_calls_     = 0;
    uint64_t stat_async_submits_      = 0;
    uint64_t stat_async_all_hit_      = 0;
    uint64_t stat_async_pread_bytes_  = 0;
    uint64_t stat_rebalance_transfers_ = 0;
    uint64_t fadv_evicts_since_sweep_ = 0;
    mutable uint64_t last_printed_lookups_ = ~0ULL;

    void ensure_async_worker_started() {
        if (async_started_) return;
        async_stop_ = false;
        async_started_ = true;
        async_thread_ = std::thread([this]() { async_worker_loop(); });
    }

    void stop_async_worker() noexcept {
        if (!async_started_) return;
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            async_stop_ = true;
        }
        async_cv_.notify_one();
        if (async_thread_.joinable()) {
            async_thread_.join();
        }
        async_started_    = false;
        async_stop_       = false;
        async_job_active_ = false;
        async_job_kvi_    = -1;
        async_err_        = 0;
        async_busy_layer_.store(-1, std::memory_order_release);
    }

    void async_worker_loop() {
        for (;;) {
            int job_kvi = -1;
            {
                std::unique_lock<std::mutex> lk(async_mu_);
                async_cv_.wait(lk, [&]() { return async_stop_ || async_job_active_; });
                if (async_stop_ && !async_job_active_) break;
                job_kvi = async_job_kvi_;
            }
            AsyncDelta delta{};
            int err = 0;
            if (job_kvi >= 0 && job_kvi < n_layer_ && !async_req_blks_.empty()) {
                err = prefetch_blocks_core(job_kvi, async_req_blks_.data(),
                                           static_cast<int>(async_req_blks_.size()),
                                           /*pool=*/nullptr, async_sc_, /*is_async=*/true, delta);
            }
            {
                std::lock_guard<std::mutex> lk(async_mu_);
                async_delta_ = delta;
                async_err_ = err;
                async_job_active_ = false;
                async_job_kvi_ = -1;
            }
            async_done_cv_.notify_all();
        }
    }

    static uint32_t next_dedup_epoch(PrefetchScratch & sc) noexcept {
        if (++sc.cur_dedup_epoch == 0u) {
            std::fill(sc.dedup_epoch.begin(), sc.dedup_epoch.end(), 0u);
            sc.cur_dedup_epoch = 1u;
        }
        return sc.cur_dedup_epoch;
    }

    // Core batched prefetch implementation shared by synchronous & async L-3 worker paths.
    // Returns 0 on success, -2 if unique_cnt > L.hot_blocks, -3 if no evictable slot, or POSIX errno > 0.
    int prefetch_blocks_core(int kvi, const int * blk_ids, int n_blks, ThreadPool * pool,
                             PrefetchScratch & sc, bool is_async, AsyncDelta & delta) noexcept {
        delta.kvi = kvi;
        auto & L = layers_[static_cast<size_t>(kvi)];
        const uint32_t pin_ep   = next_pin_epoch(L);
        const uint32_t dedup_ep = next_dedup_epoch(sc);
        sc.miss_blks.clear();

        int unique_cnt = 0;
        for (int i = 0; i < n_blks; ++i) {
            const int b = blk_ids[i];
            if (b < 0 || b >= blocks_per_layer_cap_) continue;
            if (sc.dedup_epoch[static_cast<size_t>(b)] == dedup_ep) continue;
            sc.dedup_epoch[static_cast<size_t>(b)] = dedup_ep;
            ++unique_cnt;

            const int32_t s = L.blk_to_slot[static_cast<size_t>(b)];
            if (s >= 0) {
                slots_[static_cast<size_t>(s)].pin_epoch = pin_ep;
                lru_touch(L, s);
                if (!is_async) ++delta.hits;
            } else {
                sc.miss_blks.push_back(b);
                if (!is_async) ++delta.misses;
            }
        }

        if (sc.miss_blks.empty()) return 0;
        if (unique_cnt > L.hot_blocks) return -2;

        struct PoolActiveGuard {
            ThreadPool * p;
            explicit PoolActiveGuard(ThreadPool * tp) : p(tp) { if (p) p->begin_active(); }
            ~PoolActiveGuard() { if (p) p->end_active(); }
        };
        const int32_t saved_init_slot = L.next_init_slot;
        const int32_t saved_live      = L.live_slots;
        bool phase_ab_committed = false;
        struct FreshRollbackGuard {
            Layer & L;
            std::vector<AssignedMiss> & ams;
            int32_t saved_init;
            int32_t saved_live;
            bool & committed;
            ~FreshRollbackGuard() {
                if (!committed) {
                    L.next_init_slot = saved_init;
                    L.live_slots     = saved_live;
                    for (const auto & am : ams) {
                        if (am.was_fresh == 2u && am.slot >= 0) {
                            L.free_slots.push_back(am.slot);
                        }
                    }
                }
            }
        } fresh_rb{L, sc.assigned_misses, saved_init_slot, saved_live, phase_ab_committed};

        sc.assigned_misses.clear();
        sc.evict_jobs.clear();
        uint64_t clean_evicts = 0;
        for (int b : sc.miss_blks) {
            AssignedMiss am{};
            am.new_blk = b;
            if (!L.free_slots.empty()) {
                am.slot      = L.free_slots.back();
                L.free_slots.pop_back();
                ++L.live_slots;
                am.old_blk   = -1;
                am.was_dirty = 0u;
                am.was_fresh = 2u;
                slots_[static_cast<size_t>(am.slot)].pin_epoch = pin_ep;
            } else if (L.next_init_slot < L.init_slot_end) {
                am.slot      = L.next_init_slot++;
                ++L.live_slots;
                am.old_blk   = -1;
                am.was_dirty = 0u;
                am.was_fresh = 1u;
                slots_[static_cast<size_t>(am.slot)].pin_epoch = pin_ep;
            } else {
                const int32_t vic = pick_lru_victim(L, pin_ep);
                if (vic < 0) return -3;
                auto & sm    = slots_[static_cast<size_t>(vic)];
                am.slot      = vic;
                am.old_blk   = sm.blk_id;
                am.was_dirty = sm.dirty;
                am.was_fresh = 0u;
                sm.pin_epoch = pin_ep;
                if (am.old_blk >= 0) {
                    if (am.was_dirty) {
                        sc.evict_jobs.push_back(IoJob{am.old_blk, vic, file_offset(kvi, am.old_blk)});
                    } else {
                        ++clean_evicts;
                    }
                }
            }
            sc.assigned_misses.push_back(am);
        }

        // Phase B: flush dirty evicted victims BEFORE overwriting their slot buffers.
        if (!sc.evict_jobs.empty()) {
            if (!is_async) {
                try { ensure_spill_fd(); } catch (...) { return EIO; }
            }
            if (spill_fd_ < 0) return EBADF;
            const int n_ev = static_cast<int>(sc.evict_jobs.size());
            int wr_err = 0;
            if (pool != nullptr && n_ev >= 2 && pool->n_threads() > 1) {
                std::atomic<int> io_err{0};
                {
                    PoolActiveGuard guard(pool);
                    pool->parallel_dynamic(n_ev, [&](int j0, int j1) {
                        for (int j = j0; j < j1; ++j) {
                            const auto & job = sc.evict_jobs[static_cast<size_t>(j)];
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
                wr_err = io_err.load(std::memory_order_relaxed);
            } else {
                for (int j = 0; j < n_ev; ++j) {
                    const auto & job = sc.evict_jobs[static_cast<size_t>(j)];
                    const int err = pwrite_exact_noexcept(spill_fd_, slot_data(kvi, job.slot),
                                                          block_stride_bytes_, job.off);
                    if (err != 0) { wr_err = err; break; }
                    fadvise_dontneed(job.off, block_stride_bytes_);
                }
            }
            if (wr_err != 0) return wr_err;
            for (const auto & job : sc.evict_jobs) {
                if (L.blk_on_disk[static_cast<size_t>(job.blk_id)] == 0u) {
                    L.blk_on_disk[static_cast<size_t>(job.blk_id)] = 1u;
                    ++delta.on_disk_added;
                }
            }
            delta.evicts_written += static_cast<uint64_t>(n_ev);
            delta.pwrite_bytes   += static_cast<uint64_t>(n_ev) * block_stride_bytes_;
        }
        phase_ab_committed = true;
        for (const auto & am : sc.assigned_misses) {
            if (am.was_fresh != 0u && slot_touched_[static_cast<size_t>(am.slot)] == 0u) {
                slot_touched_[static_cast<size_t>(am.slot)] = 1u;
                ++delta.high_water_added;
            }
        }
        delta.evicts_clean += clean_evicts;

        // Phase C (prepare): detach evicted blocks & collect cold read jobs.
        for (const auto & am : sc.assigned_misses) {
            if (am.old_blk >= 0) {
                L.blk_to_slot[static_cast<size_t>(am.old_blk)] = -1;
            }
            auto & sm    = slots_[static_cast<size_t>(am.slot)];
            sm.blk_id    = -1;
            sm.dirty     = 0u;
            sm.pin_epoch = pin_ep;
            if (am.was_fresh != 0u) lru_link_front(L, am.slot);
        }
        sc.read_jobs.clear();
        for (const auto & am : sc.assigned_misses) {
            if (L.blk_on_disk[static_cast<size_t>(am.new_blk)] != 0u) {
                sc.read_jobs.push_back(IoJob{am.new_blk, am.slot, file_offset(kvi, am.new_blk)});
            }
        }

        // Phase D: load all cold on-disk blocks via ::pread() + POSIX_FADV_DONTNEED.
        if (!sc.read_jobs.empty()) {
            const int n_rd = static_cast<int>(sc.read_jobs.size());
            int read_err = 0;
            if (pool != nullptr && n_rd >= 2 && pool->n_threads() > 1) {
                std::atomic<int> io_err{0};
                {
                    PoolActiveGuard guard(pool);
                    pool->parallel_dynamic(n_rd, [&](int j0, int j1) {
                        for (int j = j0; j < j1; ++j) {
                            const auto & job = sc.read_jobs[static_cast<size_t>(j)];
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
                    const auto & job = sc.read_jobs[static_cast<size_t>(j)];
                    const int err = pread_exact_noexcept(spill_fd_, slot_data(kvi, job.slot),
                                                         block_stride_bytes_, job.off);
                    if (err != 0) { read_err = err; break; }
                    fadvise_dontneed(job.off, block_stride_bytes_);
                }
            }
            if (read_err != 0) {
                for (const auto & am : sc.assigned_misses) {
                    auto & sm    = slots_[static_cast<size_t>(am.slot)];
                    sm.blk_id    = -1;
                    sm.dirty     = 0u;
                    sm.pin_epoch = 0u;
                    lru_move_tail(L, am.slot);
                }
                return read_err;
            }
            const uint64_t rbytes = static_cast<uint64_t>(n_rd) * block_stride_bytes_;
            delta.cold_reads  += static_cast<uint64_t>(n_rd);
            delta.pread_bytes += rbytes;
            if (is_async) delta.async_pread_bytes += rbytes;
        }

        // Phase E (commit): bind new block metadata strictly AFTER Phase D succeeded!
        for (const auto & am : sc.assigned_misses) {
            if (L.blk_on_disk[static_cast<size_t>(am.new_blk)] == 0u) {
                std::memset(slot_data(kvi, am.slot), 0, block_stride_bytes_);
            }
            L.blk_to_slot[static_cast<size_t>(am.new_blk)] = am.slot;
            auto & sm    = slots_[static_cast<size_t>(am.slot)];
            sm.blk_id    = am.new_blk;
            sm.dirty     = 0u;
            sm.pin_epoch = pin_ep;
            lru_touch(L, am.slot);
        }
        return 0;
    }

    uint8_t * slot_data(int /*kvi*/, int32_t slot) noexcept {
        return arena_ + static_cast<size_t>(slot) * block_stride_bytes_;
    }

    const uint8_t * slot_data_const(int /*kvi*/, int32_t slot) const noexcept {
        return arena_ + static_cast<size_t>(slot) * block_stride_bytes_;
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

    uint32_t next_pin_epoch(Layer & L) noexcept {
        if (++L.cur_pin_epoch == 0u) {
            for (int32_t s = L.lru_head; s >= 0; s = slots_[static_cast<size_t>(s)].next) {
                slots_[static_cast<size_t>(s)].pin_epoch = 0u;
            }
            L.cur_pin_epoch = 1u;
        }
        return L.cur_pin_epoch;
    }

    void lru_link_front(Layer & L, int32_t s) noexcept {
        auto & sm = slots_[static_cast<size_t>(s)];
        sm.prev = -1;
        sm.next = L.lru_head;
        if (L.lru_head >= 0) {
            slots_[static_cast<size_t>(L.lru_head)].prev = s;
        } else {
            L.lru_tail = s;
        }
        L.lru_head = s;
    }

    void lru_unlink(Layer & L, int32_t s) noexcept {
        auto & sm = slots_[static_cast<size_t>(s)];
        if (sm.prev >= 0) {
            slots_[static_cast<size_t>(sm.prev)].next = sm.next;
        } else if (L.lru_head == s) {
            L.lru_head = sm.next;
        }
        if (sm.next >= 0) {
            slots_[static_cast<size_t>(sm.next)].prev = sm.prev;
        } else if (L.lru_tail == s) {
            L.lru_tail = sm.prev;
        }
        sm.prev = -1;
        sm.next = -1;
    }

    void lru_touch(Layer & L, int32_t s) noexcept {
        if (L.lru_head == s) return;
        lru_unlink(L, s);
        lru_link_front(L, s);
    }

    void lru_move_tail(Layer & L, int32_t s) noexcept {
        if (L.lru_tail == s) return;
        lru_unlink(L, s);
        auto & sm = slots_[static_cast<size_t>(s)];
        sm.next = -1;
        sm.prev = L.lru_tail;
        if (L.lru_tail >= 0) {
            slots_[static_cast<size_t>(L.lru_tail)].next = s;
        } else {
            L.lru_head = s;
        }
        L.lru_tail = s;
    }

    int32_t pick_lru_victim(const Layer & L, uint32_t pin_ep) const noexcept {
        // Pass 1: strict protection (skip current pin_ep, sink blocks, and active recent frontier).
        for (int32_t s = L.lru_tail; s >= 0; s = slots_[static_cast<size_t>(s)].prev) {
            const auto & sm = slots_[static_cast<size_t>(s)];
            if (pin_ep != 0u && sm.pin_epoch == pin_ep) continue;
            if (sm.blk_id >= 0 && is_protected_blk(L, sm.blk_id)) continue;
            return s;
        }
        // Pass 2: fallback if all unpinned slots are sink/recent (e.g. tiny hot pool).
        for (int32_t s = L.lru_tail; s >= 0; s = slots_[static_cast<size_t>(s)].prev) {
            const auto & sm = slots_[static_cast<size_t>(s)];
            if (pin_ep != 0u && sm.pin_epoch == pin_ep) continue;
            return s;
        }
        return -1;
    }

    int32_t claim_slot_single(int kvi, Layer & L, uint32_t protect_epoch, uint8_t & out_fresh_kind) {
        if (!L.free_slots.empty()) {
            out_fresh_kind = 2u;
            const int32_t s = L.free_slots.back();
            L.free_slots.pop_back();
            ++L.live_slots;
            return s;
        }
        if (L.next_init_slot < L.init_slot_end) {
            out_fresh_kind = 1u;
            const int32_t s = L.next_init_slot++;
            ++L.live_slots;
            return s;
        }
        out_fresh_kind = 0u;
        const int32_t vic = pick_lru_victim(L, protect_epoch);
        if (vic < 0) {
            throw std::runtime_error("MFlashKvStore: no evictable slot available for write");
        }
        auto & sm = slots_[static_cast<size_t>(vic)];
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
        qc::qc_mkdir_p(dir);
    }

    // Spill directory search order: strictly prefer fast native f2fs/ext4/tmpfs over Android /sdcard FUSE!
    //   1) Explicit spill_dir_ (e.g. --kv-spill-dir or Android app cacheDir)
    //   2) QUANTA_MFLASH_DIR env override
    //   3) TMPDIR env (e.g. /data/local/tmp or app native f2fs cache dir) / Windows GetTempPathA
    //   4) /data/local/tmp on Android (native f2fs, 3x-5x faster than /sdcard FUSE!)
    //   5) /tmp (POSIX)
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
#if defined(_WIN32)
        push_dir(qc::qc_temp_dir());
#else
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
#endif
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
                if (!path.empty() && path.back() != '/' && path.back() != '\\') path.push_back('/');
                path += "tarkh_mflash_kv_" + std::to_string(pid) + "_" + std::to_string(seq) + ".bin";
#if defined(_WIN32)
                const int fd = qc::qc_open_unlinked_temp(path);
#else
                const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
#endif
                if (fd >= 0) {
#if !defined(_WIN32)
                    // Immediately unlink so even SIGKILL/OOM leaves ZERO orphan files on UFS/SSD!
                    (void)::unlink(path.c_str());
#endif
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
        stop_async_worker();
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
        slots_.clear();
        slot_touched_.clear();
        elastic_enabled_ = false;
        rebalance_step_cnt_ = 0;
        main_sc_.clear();
        async_sc_.clear();
        async_req_blks_.clear();
        tmp_blks_.clear();
        opened_spill_dir_.clear();
        on_disk_blocks_ = 0;
        total_high_water_slots_ = 0;
        total_hot_blocks_ = 0;
        cached_metadata_bytes_ = 0;
        cached_ram_bytes_.store(0u, std::memory_order_relaxed);
        cached_max_ram_bytes_.store(0u, std::memory_order_relaxed);
        cached_spill_bytes_.store(0u, std::memory_order_relaxed);
        active_ = false;
    }
};

// ============================================================================
// TARKH-MFlashKV-Edge v3 Building Block E1:
// Clean-Room Pre-RoPE Partial NeoX Rotator & Bounded-Frame Position Mapper
// (Open prior art: ReAttention, RecSA, PickPack — read-time composed R(pos_frame))
//
// Stores keys post-RMSNorm / pre-RoPE (0 extra bytes/tok) and rotates ONLY the
// active RoPE subspace (e.g. 64/256 dims = 25% on Qwen4-35B-A3B, exact Blocks 0..1)
// at attention read time. Dims [n_rot..head_dim) are 100% RoPE-invariant and scored
// directly via existing Q8_0 SIMD dot kernels with zero rotation work.
// ============================================================================
struct BoundedFrameLayout {
    int64_t exact_ctx_cap = 262144; // <= exact_ctx_cap: identity pos_frame == t (Tier 1)
    int     n_anchor      = 512;    // Pinned initial sink/anchor tokens [0, n_anchor)
    int     n_gist        = 1024;   // Mass-weighted Pre-RoPE gist centroids
    int     n_recalled    = 1024;   // Transient recalled episodic slots
    int     n_recent      = 2048;   // Exact recent sliding window

    int total_slots() const noexcept {
        return n_anchor + n_gist + n_recalled + n_recent; // default: 4,608 entries/layer
    }

    bool is_bounded(int64_t seq_len) const noexcept {
        return seq_len > exact_ctx_cap;
    }

    // Monotonic position remapping for sparse/streaming token subsets when seq_len > exact_ctx_cap.
    // Guarantees 0 <= map_token_pos(t) < query_frame_pos(seq_len) <= exact_ctx_cap (in-distribution RoPE!).
    int map_token_pos(int64_t t, int64_t seq_len) const noexcept {
        if (seq_len <= exact_ctx_cap) {
            return static_cast<int>(t);
        }
        const int mid_cap = n_gist + n_recalled;
        const int64_t recent_start = std::max<int64_t>(n_anchor, seq_len - n_recent);
        if (t < n_anchor) {
            return static_cast<int>(t);
        }
        if (t >= recent_start) {
            return n_anchor + mid_cap + static_cast<int>(t - recent_start);
        }
        // Monotonic linear compression of historical middle [n_anchor, recent_start) into [n_anchor, n_anchor + mid_cap)
        const int64_t span = std::max<int64_t>(1, recent_start - n_anchor);
        const int64_t rel  = ((t - n_anchor) * mid_cap) / span;
        const int clamped  = static_cast<int>(std::min<int64_t>(mid_cap - 1, std::max<int64_t>(0, rel)));
        return n_anchor + clamped;
    }

    int query_frame_pos(int64_t seq_len) const noexcept {
        if (seq_len <= exact_ctx_cap) {
            return static_cast<int>(seq_len);
        }
        const int64_t recent_start = std::max<int64_t>(n_anchor, seq_len - n_recent);
        const int actual_recent = static_cast<int>(seq_len - recent_start);
        return n_anchor + n_gist + n_recalled + actual_recent;
    }
};

class PreRopeFrameRotator {
public:
    PreRopeFrameRotator() = default;

    void init(int n_rot, float rope_theta = 10000000.0f, int cached_frame_len = 4608) {
        n_rot_            = std::max(0, n_rot);
        half_             = n_rot_ / 2;
        rope_theta_       = rope_theta;
        cached_frame_len_ = std::max(0, cached_frame_len);
        inv_freq_.resize(static_cast<size_t>(half_));
        for (int i = 0; i < half_; ++i) {
            inv_freq_[static_cast<size_t>(i)] =
                1.0f / std::pow(rope_theta_, (2.0f * static_cast<float>(i)) / static_cast<float>(n_rot_));
        }
        const size_t n_rows = static_cast<size_t>(cached_frame_len_) + 1u;
        cos_tab_.resize(n_rows * static_cast<size_t>(half_));
        sin_tab_.resize(n_rows * static_cast<size_t>(half_));
        for (int p = 0; p <= cached_frame_len_; ++p) {
            float * cp = cos_tab_.data() + static_cast<size_t>(p) * static_cast<size_t>(half_);
            float * sp = sin_tab_.data() + static_cast<size_t>(p) * static_cast<size_t>(half_);
            const float fp = static_cast<float>(p);
            for (int i = 0; i < half_; ++i) {
                const float ang = fp * inv_freq_[static_cast<size_t>(i)];
                cp[i] = std::cos(ang);
                sp[i] = std::sin(ang);
            }
        }
    }

    bool   initialized() const noexcept      { return half_ > 0; }
    int    n_rot() const noexcept            { return n_rot_; }
    int    half() const noexcept             { return half_; }
    float  rope_theta() const noexcept       { return rope_theta_; }
    int    cached_frame_len() const noexcept { return cached_frame_len_; }
    size_t table_ram_bytes() const noexcept {
        return (cos_tab_.size() + sin_tab_.size() + inv_freq_.size()) * sizeof(float);
    }

    // Zero-copy pointer lookup for cached frame positions [0..cached_frame_len_].
    inline const float * cos_ptr_cached(int pos) const noexcept {
        return cos_tab_.data() + static_cast<size_t>(pos) * static_cast<size_t>(half_);
    }
    inline const float * sin_ptr_cached(int pos) const noexcept {
        return sin_tab_.data() + static_cast<size_t>(pos) * static_cast<size_t>(half_);
    }

    // Retrieve (cos, sin) for ANY position (O(1) L1 table hit inside frame, exact trig fallback outside).
    inline void get_cs(int pos, float * __restrict c_out, float * __restrict s_out) const noexcept {
        if (pos >= 0 && pos <= cached_frame_len_) {
            std::memcpy(c_out, cos_ptr_cached(pos), static_cast<size_t>(half_) * sizeof(float));
            std::memcpy(s_out, sin_ptr_cached(pos), static_cast<size_t>(half_) * sizeof(float));
            return;
        }
        const float fp = static_cast<float>(pos);
        for (int i = 0; i < half_; ++i) {
            const float ang = fp * inv_freq_[static_cast<size_t>(i)];
            c_out[i] = std::cos(ang);
            s_out[i] = std::sin(ang);
        }
    }

    // Vectorized partial NeoX RoPE on FP32 vector [0..dh): rotates [0..n_rot), copies [n_rot..dh).
    // Supports in-place rotation (src == dst).
    inline void rotate_neox_f32(const float * src, float * dst,
                                int dh, const float * __restrict c_tab,
                                const float * __restrict s_tab) const noexcept {
        const int half = half_;
        int i = 0;
#if defined(__aarch64__)
        for (; i + 3 < half; i += 4) {
            const float32x4_t x0 = vld1q_f32(src + i);
            const float32x4_t x1 = vld1q_f32(src + i + half);
            const float32x4_t c  = vld1q_f32(c_tab + i);
            const float32x4_t s  = vld1q_f32(s_tab + i);
            vst1q_f32(dst + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
            vst1q_f32(dst + i + half, vfmaq_f32(vmulq_f32(x0, s), x1, c));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; i + 7 < half; i += 8) {
            const __m256 x0 = _mm256_loadu_ps(src + i);
            const __m256 x1 = _mm256_loadu_ps(src + i + half);
            const __m256 c  = _mm256_loadu_ps(c_tab + i);
            const __m256 s  = _mm256_loadu_ps(s_tab + i);
            _mm256_storeu_ps(dst + i,        _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s)));
            _mm256_storeu_ps(dst + i + half, _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c)));
        }
#endif
        for (; i < half; ++i) {
            const float x0 = src[i], x1 = src[i + half];
            dst[i]        = x0 * c_tab[i] - x1 * s_tab[i];
            dst[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
        }
        if (dst != src && n_rot_ < dh) {
            std::memcpy(dst + n_rot_, src + n_rot_, static_cast<size_t>(dh - n_rot_) * sizeof(float));
        }
    }

    // Rotate a Q8_0 Pre-RoPE key to position `pos` into an output Q8_0 buffer.
    // On Qwen4 (dh=256, n_rot=64), ONLY Blocks 0..1 are dequantized/rotated/requantized;
    // Blocks 2..7 (75% of the head) are untouched memcpy pass-through!
    inline void rotate_prerope_q8_key(const BlockQ8_0 * __restrict k_pre, int dh,
                                      int pos, BlockQ8_0 * __restrict k_rot_out) const noexcept {
        const float * cp = nullptr;
        const float * sp = nullptr;
        alignas(64) float c_tmp[64], s_tmp[64];
        if (pos >= 0 && pos <= cached_frame_len_) {
            cp = cos_ptr_cached(pos);
            sp = sin_ptr_cached(pos);
        } else {
            get_cs(pos, c_tmp, s_tmp);
            cp = c_tmp;
            sp = s_tmp;
        }
        rotate_prerope_q8_key_cs(k_pre, dh, cp, sp, k_rot_out);
    }

    inline void rotate_prerope_q8_key_cs(const BlockQ8_0 * __restrict k_pre, int dh,
                                         const float * __restrict c_tab,
                                         const float * __restrict s_tab,
                                         BlockQ8_0 * __restrict k_rot_out) const noexcept {
        const int nb_d     = dh / 32;
        const int rot_blks = std::min(nb_d, (n_rot_ + 31) / 32);
        const int rot_dims = rot_blks * 32;
        alignas(64) float kf[256];
        dequant_q8_blocks(k_pre, rot_blks, kf);
        rotate_neox_f32(kf, kf, rot_dims, c_tab, s_tab);
        quantize_q8_0(kf, k_rot_out, rot_dims);
        if (rot_blks < nb_d && k_rot_out != k_pre) {
            std::memcpy(k_rot_out + rot_blks, k_pre + rot_blks,
                        static_cast<size_t>(nb_d - rot_blks) * sizeof(BlockQ8_0));
        }
    }

    // Zero-requantization Hybrid Partial-RoPE 4Q-GQA scorer:
    //   - Rotates ONLY k_pre[0..rot_dims) in registers (e.g. 64 dims on Qwen4) and dots with 4 FP32 queries
    //   - Scores RoPE-invariant tail [rot_dims..dh) (192 dims on Qwen4) via native Q8_0xQ8_0 4Q SIMD!
    inline void dot_q_prerope_k_q8_4q(int dh, const BlockQ8_0 * __restrict k_pre, int key_pos,
                                      const float * __restrict qf0, const float * __restrict qf1,
                                      const float * __restrict qf2, const float * __restrict qf3,
                                      const BlockQ8_0 * __restrict qq0, const BlockQ8_0 * __restrict qq1,
                                      const BlockQ8_0 * __restrict qq2, const BlockQ8_0 * __restrict qq3,
                                      const float * __restrict dq0, const float * __restrict dq1,
                                      const float * __restrict dq2, const float * __restrict dq3,
                                      float scale,
                                      float & out0, float & out1, float & out2, float & out3) const noexcept {
        const float * cp = nullptr;
        const float * sp = nullptr;
        alignas(64) float c_tmp[64], s_tmp[64];
        if (key_pos >= 0 && key_pos <= cached_frame_len_) {
            cp = cos_ptr_cached(key_pos);
            sp = sin_ptr_cached(key_pos);
        } else {
            get_cs(key_pos, c_tmp, s_tmp);
            cp = c_tmp;
            sp = s_tmp;
        }
        dot_q_prerope_k_q8_4q_cs(dh, k_pre, cp, sp, qf0, qf1, qf2, qf3,
                                 qq0, qq1, qq2, qq3, dq0, dq1, dq2, dq3, scale,
                                 out0, out1, out2, out3);
    }

    inline void dot_q_prerope_k_q8_4q_cs(int dh, const BlockQ8_0 * __restrict k_pre,
                                         const float * __restrict c_tab, const float * __restrict s_tab,
                                         const float * __restrict qf0, const float * __restrict qf1,
                                         const float * __restrict qf2, const float * __restrict qf3,
                                         const BlockQ8_0 * __restrict qq0, const BlockQ8_0 * __restrict qq1,
                                         const BlockQ8_0 * __restrict qq2, const BlockQ8_0 * __restrict qq3,
                                         const float * __restrict dq0, const float * __restrict dq1,
                                         const float * __restrict dq2, const float * __restrict dq3,
                                         float scale,
                                         float & out0, float & out1, float & out2, float & out3) const noexcept {
        const int nb_d     = dh / 32;
        const int rot_blks = std::min(nb_d, (n_rot_ + 31) / 32);
        const int rot_dims = rot_blks * 32;

        alignas(64) float krot[256];
        dequant_q8_blocks(k_pre, rot_blks, krot);
        rotate_neox_f32(krot, krot, rot_dims, c_tab, s_tab);

        float sr0 = 0.0f, sr1 = 0.0f, sr2 = 0.0f, sr3 = 0.0f;
#if defined(__aarch64__)
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
        for (int i = 0; i < rot_dims; i += 4) {
            const float32x4_t kv = vld1q_f32(krot + i);
            a0 = vfmaq_f32(a0, kv, vld1q_f32(qf0 + i));
            a1 = vfmaq_f32(a1, kv, vld1q_f32(qf1 + i));
            a2 = vfmaq_f32(a2, kv, vld1q_f32(qf2 + i));
            a3 = vfmaq_f32(a3, kv, vld1q_f32(qf3 + i));
        }
        sr0 = vaddvq_f32(a0) * scale; sr1 = vaddvq_f32(a1) * scale;
        sr2 = vaddvq_f32(a2) * scale; sr3 = vaddvq_f32(a3) * scale;
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int i = 0; i < rot_dims; i += 8) {
            const __m256 kv = _mm256_loadu_ps(krot + i);
            a0 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qf0 + i), a0);
            a1 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qf1 + i), a1);
            a2 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qf2 + i), a2);
            a3 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qf3 + i), a3);
        }
        auto hsum = [](__m256 v) -> float {
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 hi = _mm256_extractf128_ps(v, 1);
            __m128 s  = _mm_add_ps(lo, hi);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            return _mm_cvtss_f32(s);
        };
        sr0 = hsum(a0) * scale; sr1 = hsum(a1) * scale;
        sr2 = hsum(a2) * scale; sr3 = hsum(a3) * scale;
#else
        for (int i = 0; i < rot_dims; ++i) {
            const float kv = krot[i];
            sr0 += kv * qf0[i]; sr1 += kv * qf1[i];
            sr2 += kv * qf2[i]; sr3 += kv * qf3[i];
        }
        sr0 *= scale; sr1 *= scale; sr2 *= scale; sr3 *= scale;
#endif

        float sp0 = 0.0f, sp1 = 0.0f, sp2 = 0.0f, sp3 = 0.0f;
        if (rot_blks < nb_d) {
            dot_q8_0_q8_0_nb_4q(nb_d - rot_blks, k_pre + rot_blks,
                                qq0 + rot_blks, qq1 + rot_blks, qq2 + rot_blks, qq3 + rot_blks,
                                dq0 + rot_blks, dq1 + rot_blks, dq2 + rot_blks, dq3 + rot_blks,
                                sp0, sp1, sp2, sp3);
        }
        out0 = sr0 + sp0; out1 = sr1 + sp1; out2 = sr2 + sp2; out3 = sr3 + sp3;
    }

    // Single-query Hybrid Partial-RoPE scorer (returns scaled dot product q_rot . R(key_pos) k_pre).
    inline float dot_q_prerope_k_q8_1q(int dh, const BlockQ8_0 * __restrict k_pre, int key_pos,
                                       const float * __restrict qf, float scale) const noexcept {
        const float * cp = nullptr;
        const float * sp = nullptr;
        alignas(64) float c_tmp[64], s_tmp[64];
        if (key_pos >= 0 && key_pos <= cached_frame_len_) {
            cp = cos_ptr_cached(key_pos);
            sp = sin_ptr_cached(key_pos);
        } else {
            get_cs(key_pos, c_tmp, s_tmp);
            cp = c_tmp;
            sp = s_tmp;
        }
        const int nb_d     = dh / 32;
        const int rot_blks = std::min(nb_d, (n_rot_ + 31) / 32);
        const int rot_dims = rot_blks * 32;

        alignas(64) float krot[256];
        dequant_q8_blocks(k_pre, rot_blks, krot);
        rotate_neox_f32(krot, krot, rot_dims, cp, sp);

        float acc = 0.0f;
        for (int i = 0; i < rot_dims; ++i) acc += krot[i] * qf[i];
        if (rot_blks < nb_d) {
            acc += dot_q8_0_f32_1r(dh - rot_dims, k_pre + rot_blks, qf + rot_dims);
        }
        return acc * scale;
    }

    static inline void dequant_q8_blocks(const BlockQ8_0 * __restrict src, int n_blk,
                                         float * __restrict dst) noexcept {
        for (int b = 0; b < n_blk; ++b) {
            const float d = fp16_to_fp32(src[b].d);
            const int8_t * qs = src[b].qs;
            float * out = dst + b * 32;
#if defined(__aarch64__)
            const float32x4_t vd = vdupq_n_f32(d);
            for (int j = 0; j < 32; j += 8) {
                const int16x8_t q16 = vmovl_s8(vld1_s8(qs + j));
                vst1q_f32(out + j + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vd));
                vst1q_f32(out + j + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vd));
            }
#elif defined(__AVX2__)
            const __m256 vd = _mm256_set1_ps(d);
            for (int j = 0; j < 32; j += 8) {
                const __m128i q8  = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + j));
                const __m256i q32 = _mm256_cvtepi8_epi32(q8);
                _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vd));
            }
#else
            for (int j = 0; j < 32; ++j) out[j] = static_cast<float>(qs[j]) * d;
#endif
        }
    }

    static inline void dequant_q4_blocks(const BlockQ4_0 * __restrict src, int n_blk,
                                         float * __restrict dst) noexcept {
        for (int b = 0; b < n_blk; ++b) {
            const float d = fp16_to_fp32(src[b].d);
            const uint8_t * qs = src[b].qs;
            float * out = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                out[j]      = static_cast<float>(static_cast<int>(q & 0x0Fu) - 8) * d;
                out[j + 16] = static_cast<float>(static_cast<int>(q >> 4) - 8) * d;
            }
        }
    }

private:
    int    n_rot_            = 0;
    int    half_             = 0;
    float  rope_theta_       = 10000000.0f;
    int    cached_frame_len_ = 0;
    std::vector<float> inv_freq_;
    std::vector<float> cos_tab_;
    std::vector<float> sin_tab_;
};

// ============================================================================
// TARKH-MFlashKV-Edge v3 Building Block E3:
// Clean-Room AsymKV (NeurIPS 2025) Mass-Weighted Pre-RoPE Centroid Gist Pool
//
// Strictly caps resident KV RAM per layer at fixed `total_slots = 4,608` entries
// (`512` Anchor + `1,024` Gist Centroids + `1,024` Recalled + `2,048` Exact Recent)
// from 4,608 tokens to 4,000,000+ tokens with ZERO heap reallocations after init():
//   - Qwen4-35B-A3B (10L, 2 KV heads, dh=256, K8V4):
//       KV payload = 36.56 MiB + metadata = 0.70 MiB => 37.27 MiB FLAT @ 4M tokens!
//   - Exact mass-weighted Pre-RoPE merge:
//       M' = M_i + M_j,  kappa' = (M_i k_i + M_j k_j)/M',  nu' = (M_i v_i + M_j v_j)/M'
//   - Exact softmax mass conservation via `+log(M)` attention logit bias!
// ============================================================================
class AsymKvGistPool {
public:
    static constexpr int kDefaultAnchor   = 512;
    static constexpr int kDefaultGist     = 1024;
    static constexpr int kDefaultRecalled = 1024;
    static constexpr int kDefaultRecent   = 2048;

    struct EntryMeta {
        int64_t logical_pos = 0;
        float   mass        = 1.0f;
        float   log_mass    = 0.0f;
    };
    static_assert(sizeof(EntryMeta) == 16, "AsymKvGistPool::EntryMeta must be 16 bytes");

    struct Stats {
        uint64_t tokens_ingested  = 0;
        uint64_t compactions      = 0;
        uint64_t pairs_merged     = 0;
        size_t   kv_payload_bytes = 0;
        size_t   meta_bytes       = 0;
        size_t   total_ram_bytes  = 0;
    };

    AsymKvGistPool() = default;

    void init(int n_layer, int n_head_kv, int head_dim, bool k8v4 = true,
              int n_anchor = kDefaultAnchor, int n_gist = kDefaultGist,
              int n_recalled = kDefaultRecalled, int n_recent = kDefaultRecent,
              int compact_batch = 0) {
        if (n_layer <= 0 || n_head_kv <= 0 || head_dim <= 0 || (head_dim % 32) != 0 ||
            n_anchor < 0 || n_gist < 4 || n_recalled < 0 || n_recent < 1) {
            throw std::invalid_argument("AsymKvGistPool::init invalid geometry");
        }
        n_layer_     = n_layer;
        n_head_kv_   = n_head_kv;
        head_dim_    = head_dim;
        n_blk_       = head_dim / 32;
        k8v4_        = k8v4;
        n_anchor_    = n_anchor;
        n_gist_      = n_gist;
        n_recalled_  = n_recalled;
        n_recent_    = n_recent;
        total_slots_ = n_anchor_ + n_gist_ + n_recalled_ + n_recent_;
        compact_batch_ = (compact_batch > 0)
            ? std::min(n_gist_ / 2, compact_batch)
            : std::max(1, n_gist_ / 4); // default: free 25% (256 slots) per O(n_gist) pass!

        off_anchor_   = 0;
        off_gist_     = off_anchor_ + n_anchor_;
        off_recalled_ = off_gist_ + n_gist_;
        off_recent_   = off_recalled_ + n_recalled_;

        k_entry_blks_ = static_cast<size_t>(n_head_kv_) * static_cast<size_t>(n_blk_);
        const size_t total_entries = static_cast<size_t>(n_layer_) * static_cast<size_t>(total_slots_);

        // Allocate strictly fixed-size flat arrays ONCE (zero allocations during streaming!).
        k_pool_.assign(total_entries * k_entry_blks_, BlockQ8_0{});
        if (k8v4_) {
            v8_pool_.clear();
            v4_pool_.assign(total_entries * k_entry_blks_, BlockQ4_0{});
        } else {
            v4_pool_.clear();
            v8_pool_.assign(total_entries * k_entry_blks_, BlockQ8_0{});
        }
        meta_.assign(total_entries, EntryMeta{});
        layers_.assign(static_cast<size_t>(n_layer_), LayerState{});

        // Reusable compaction scratch (sized to n_gist_/2 -> ~8 KiB total!)
        pair_scores_.resize(static_cast<size_t>(n_gist_ / 2));
        pair_merge_flag_.resize(static_cast<size_t>(n_gist_ / 2), 0u);
        active_ = true;
        reset();
    }

    void reset() noexcept {
        for (auto & ls : layers_) ls = LayerState{};
        stat_tokens_      = 0;
        stat_compactions_ = 0;
        stat_merges_      = 0;
    }

    bool   active() const noexcept          { return active_; }
    int    n_layer() const noexcept         { return n_layer_; }
    int    n_head_kv() const noexcept       { return n_head_kv_; }
    int    head_dim() const noexcept        { return head_dim_; }
    bool   k8v4() const noexcept            { return k8v4_; }
    int    total_slots() const noexcept     { return total_slots_; }
    int    anchor_cap() const noexcept      { return n_anchor_; }
    int    gist_cap() const noexcept        { return n_gist_; }
    int    recalled_cap() const noexcept    { return n_recalled_; }
    int    recent_cap() const noexcept      { return n_recent_; }

    int anchor_count(int layer) const noexcept   { return layers_[static_cast<size_t>(layer)].anchor_cnt; }
    int gist_count(int layer) const noexcept     { return layers_[static_cast<size_t>(layer)].gist_cnt; }
    int recalled_count(int layer) const noexcept { return layers_[static_cast<size_t>(layer)].recalled_cnt; }
    int recent_count(int layer) const noexcept   { return layers_[static_cast<size_t>(layer)].recent_cnt; }
    int active_entries(int layer) const noexcept {
        const auto & ls = layers_[static_cast<size_t>(layer)];
        return ls.anchor_cnt + ls.gist_cnt + ls.recalled_cnt + ls.recent_cnt;
    }

    size_t kv_payload_bytes() const noexcept {
        return k_pool_.size() * sizeof(BlockQ8_0) +
               v4_pool_.size() * sizeof(BlockQ4_0) +
               v8_pool_.size() * sizeof(BlockQ8_0);
    }

    size_t meta_bytes() const noexcept {
        return meta_.size() * sizeof(EntryMeta);
    }

    size_t ram_bytes() const noexcept {
        return kv_payload_bytes() + meta_bytes();
    }

    Stats stats() const noexcept {
        Stats st;
        st.tokens_ingested  = stat_tokens_;
        st.compactions      = stat_compactions_;
        st.pairs_merged     = stat_merges_;
        st.kv_payload_bytes = kv_payload_bytes();
        st.meta_bytes       = meta_bytes();
        st.total_ram_bytes  = ram_bytes();
        return st;
    }

    // Total conserved token mass across anchor + gist + recent for `layer` (excludes transient recalled).
    double total_conserved_mass(int layer) const noexcept {
        const auto & ls = layers_[static_cast<size_t>(layer)];
        double sum = 0.0;
        for (int i = 0; i < ls.anchor_cnt; ++i) sum += meta_at(layer, off_anchor_ + i).mass;
        for (int i = 0; i < ls.gist_cnt; ++i)   sum += meta_at(layer, off_gist_ + i).mass;
        for (int i = 0; i < ls.recent_cnt; ++i) {
            const int rslot = (ls.recent_head + i) % n_recent_;
            sum += meta_at(layer, off_recent_ + rslot).mass;
        }
        return sum;
    }

    // Ingest one Pre-RoPE token (FP32 k_pre [n_head_kv * dh], v [n_head_kv * dh]) into `layer`.
    void append_token(int layer, int64_t logical_pos,
                      const float * k_pre_all_heads, const float * v_all_heads) noexcept {
        auto & ls = layers_[static_cast<size_t>(layer)];
        ++stat_tokens_;

        int dst_slot = -1;
        if (ls.anchor_cnt < n_anchor_) {
            dst_slot = off_anchor_ + ls.anchor_cnt++;
        } else if (ls.recent_cnt < n_recent_) {
            const int tail = (ls.recent_head + ls.recent_cnt) % n_recent_;
            ++ls.recent_cnt;
            dst_slot = off_recent_ + tail;
        } else {
            // Evict oldest recent token into gist pool (compacting gist if full), reuse slot in-place!
            const int oldest_slot = off_recent_ + ls.recent_head;
            if (ls.gist_cnt >= n_gist_) {
                compact_gist_layer(layer);
            }
            const int g_dst = off_gist_ + ls.gist_cnt++;
            copy_entry(layer, g_dst, oldest_slot);
            dst_slot = oldest_slot;
            ls.recent_head = (ls.recent_head + 1) % n_recent_;
        }

        write_entry_f32(layer, dst_slot, logical_pos, 1.0f, k_pre_all_heads, v_all_heads);
    }

    // Ultra-fast quantized ingestion path (e.g., streaming already-quantized Pre-RoPE K8V4 blocks).
    void append_token_q(int layer, int64_t logical_pos,
                        const BlockQ8_0 * k_pre_q8, const BlockQ4_0 * v_q4,
                        const BlockQ8_0 * v_q8 = nullptr) noexcept {
        auto & ls = layers_[static_cast<size_t>(layer)];
        ++stat_tokens_;

        int dst_slot = -1;
        if (ls.anchor_cnt < n_anchor_) {
            dst_slot = off_anchor_ + ls.anchor_cnt++;
        } else if (ls.recent_cnt < n_recent_) {
            const int tail = (ls.recent_head + ls.recent_cnt) % n_recent_;
            ++ls.recent_cnt;
            dst_slot = off_recent_ + tail;
        } else {
            const int oldest_slot = off_recent_ + ls.recent_head;
            if (ls.gist_cnt >= n_gist_) {
                compact_gist_layer(layer);
            }
            const int g_dst = off_gist_ + ls.gist_cnt++;
            copy_entry(layer, g_dst, oldest_slot);
            dst_slot = oldest_slot;
            ls.recent_head = (ls.recent_head + 1) % n_recent_;
        }

        std::memcpy(k_ptr(layer, dst_slot, 0), k_pre_q8, k_entry_blks_ * sizeof(BlockQ8_0));
        if (k8v4_) {
            if (v_q4) std::memcpy(v4_ptr(layer, dst_slot, 0), v_q4, k_entry_blks_ * sizeof(BlockQ4_0));
        } else {
            if (v_q8) std::memcpy(v8_ptr(layer, dst_slot, 0), v_q8, k_entry_blks_ * sizeof(BlockQ8_0));
        }
        auto & m = meta_at(layer, dst_slot);
        m.logical_pos = logical_pos;
        m.mass        = 1.0f;
        m.log_mass    = 0.0f;
    }

    // Transient recalled episodic slots (injected per turn from cold storage, purged next turn).
    void clear_recalled(int layer) noexcept {
        layers_[static_cast<size_t>(layer)].recalled_cnt = 0;
    }

    bool push_recalled(int layer, int64_t logical_pos,
                       const float * k_pre_all_heads, const float * v_all_heads,
                       float mass = 1.0f) noexcept {
        auto & ls = layers_[static_cast<size_t>(layer)];
        if (ls.recalled_cnt >= n_recalled_) return false;
        const int dst = off_recalled_ + ls.recalled_cnt++;
        write_entry_f32(layer, dst, logical_pos, mass, k_pre_all_heads, v_all_heads);
        return true;
    }

    // Zero-copy quantized recalled injection (used by MFlashKV-Edge v3 Tier-3 EpisodicKvArchive
    // to rehydrate 4 KiB-aligned Pre-RoPE K8V4/Q8_0 blocks directly from NVMe/UFS via pread()).
    bool push_recalled_q(int layer, int64_t logical_pos,
                         const BlockQ8_0 * k_pre_q8, const BlockQ4_0 * v_q4,
                         const BlockQ8_0 * v_q8 = nullptr,
                         float mass = 1.0f) noexcept {
        auto & ls = layers_[static_cast<size_t>(layer)];
        if (ls.recalled_cnt >= n_recalled_ || !k_pre_q8) return false;
        const int dst = off_recalled_ + ls.recalled_cnt++;
        std::memcpy(k_ptr(layer, dst, 0), k_pre_q8, k_entry_blks_ * sizeof(BlockQ8_0));
        if (k8v4_) {
            if (v_q4) std::memcpy(v4_ptr(layer, dst, 0), v_q4, k_entry_blks_ * sizeof(BlockQ4_0));
        } else {
            if (v_q8) std::memcpy(v8_ptr(layer, dst, 0), v_q8, k_entry_blks_ * sizeof(BlockQ8_0));
        }
        auto & m = meta_at(layer, dst);
        m.logical_pos = logical_pos;
        m.mass        = mass;
        m.log_mass    = (mass > 1.0f) ? std::log(mass) : 0.0f;
        return true;
    }

    // Direct AsymKV pairwise merge of two explicit gist indices [idx_a, idx_b] -> dst_idx (useful for exact unit tests).
    void merge_entries_into(int layer, int dst_slot, int slot_a, int slot_b) noexcept {
        const auto ma = meta_at(layer, slot_a);
        const auto mb = meta_at(layer, slot_b);
        const float m_new = ma.mass + mb.mass;
        const float wa    = ma.mass / m_new;
        const float wb    = mb.mass / m_new;

        alignas(64) float ka[256], kb[256], km[256];
        alignas(64) float va[256], vb[256], vm[256];
        for (int hk = 0; hk < n_head_kv_; ++hk) {
            PreRopeFrameRotator::dequant_q8_blocks(k_ptr(layer, slot_a, hk), n_blk_, ka);
            PreRopeFrameRotator::dequant_q8_blocks(k_ptr(layer, slot_b, hk), n_blk_, kb);
            for (int d = 0; d < head_dim_; ++d) km[d] = wa * ka[d] + wb * kb[d];
            quantize_q8_0(km, k_ptr(layer, dst_slot, hk), head_dim_);

            if (k8v4_) {
                PreRopeFrameRotator::dequant_q4_blocks(v4_ptr(layer, slot_a, hk), n_blk_, va);
                PreRopeFrameRotator::dequant_q4_blocks(v4_ptr(layer, slot_b, hk), n_blk_, vb);
                for (int d = 0; d < head_dim_; ++d) vm[d] = wa * va[d] + wb * vb[d];
                quantize_q4_0(vm, v4_ptr(layer, dst_slot, hk), head_dim_);
            } else {
                PreRopeFrameRotator::dequant_q8_blocks(v8_ptr(layer, slot_a, hk), n_blk_, va);
                PreRopeFrameRotator::dequant_q8_blocks(v8_ptr(layer, slot_b, hk), n_blk_, vb);
                for (int d = 0; d < head_dim_; ++d) vm[d] = wa * va[d] + wb * vb[d];
                quantize_q8_0(vm, v8_ptr(layer, dst_slot, hk), head_dim_);
            }
        }
        auto & md = meta_at(layer, dst_slot);
        md.logical_pos = static_cast<int64_t>(wa * static_cast<double>(ma.logical_pos) +
                                              wb * static_cast<double>(mb.logical_pos) + 0.5);
        md.mass        = m_new;
        md.log_mass    = std::log(m_new);
    }

    // Exact bounded-frame Pre-RoPE attention over [anchor | gist | recalled | recent]
    // with AsymKV `+log(M)` mass-conservation logit bias!
    // `q_pre` is the post-RMSNorm pre-RoPE query for KV head `hk`.
    void attend_bounded_frame_1q(int layer, int hk, const float * q_pre,
                                 const PreRopeFrameRotator & rot,
                                 float * out_f32) const noexcept {
        const auto & ls = layers_[static_cast<size_t>(layer)];
        const int total_active = active_entries(layer);
        std::memset(out_f32, 0, static_cast<size_t>(head_dim_) * sizeof(float));
        if (total_active <= 0) return;

        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        alignas(64) float q_rot[256];
        alignas(64) float cq[64], sq[64];
        rot.get_cs(total_active, cq, sq);
        rot.rotate_neox_f32(q_pre, q_rot, head_dim_, cq, sq);

        float m_max = -1e30f;
        float se    = 0.0f;
        int fpos    = 0;

        auto attend_slot = [&](int slot) {
            const EntryMeta & em = meta_at(layer, slot);
            const float mass_bias = (em.log_mass > 0.0f && log_mass_beta_ > 0.0f)
                                    ? std::min(log_mass_cap_, log_mass_beta_ * em.log_mass)
                                    : 0.0f;
            const float sc = rot.dot_q_prerope_k_q8_1q(head_dim_, k_ptr(layer, slot, hk), fpos, q_rot, scale) +
                             mass_bias;
            ++fpos;
            float w = 0.0f;
            if (sc > m_max) {
                const float rs = std::exp(m_max - sc);
                se = se * rs + 1.0f;
                for (int d = 0; d < head_dim_; ++d) out_f32[d] *= rs;
                m_max = sc;
                w = 1.0f;
            } else if (sc > m_max - 20.0f) {
                w = std::exp(sc - m_max);
                se += w;
            }
            if (w > 0.0f) {
                if (k8v4_) accum_q4_0_v(out_f32, v4_ptr(layer, slot, hk), head_dim_, w);
                else       accum_q8_0_v(out_f32, v8_ptr(layer, slot, hk), head_dim_, w);
            }
        };

        for (int i = 0; i < ls.anchor_cnt; ++i)   attend_slot(off_anchor_ + i);
        for (int i = 0; i < ls.gist_cnt; ++i)     attend_slot(off_gist_ + i);
        for (int i = 0; i < ls.recalled_cnt; ++i) attend_slot(off_recalled_ + i);
        for (int i = 0; i < ls.recent_cnt; ++i) {
            const int rslot = (ls.recent_head + i) % n_recent_;
            attend_slot(off_recent_ + rslot);
        }

        const float inv_se = 1.0f / std::max(se, 1e-12f);
        for (int d = 0; d < head_dim_; ++d) out_f32[d] *= inv_se;
    }

    const EntryMeta & gist_meta(int layer, int idx) const noexcept {
        return meta_at(layer, off_gist_ + idx);
    }

    // Track M3 real-weights calibrated mass bias exponent (default 0.25f beats 64K Full Exact KV at 128K;
    // set 1.0f for identical-vector conservation unit tests).
    void set_log_mass_beta(float beta) noexcept { log_mass_beta_ = beta; }
    float log_mass_beta() const noexcept { return log_mass_beta_; }

    const BlockQ8_0 * k_ptr(int layer, int slot, int hk) const noexcept {
        const size_t idx = (static_cast<size_t>(layer) * static_cast<size_t>(total_slots_) +
                            static_cast<size_t>(slot)) * k_entry_blks_ +
                           static_cast<size_t>(hk) * static_cast<size_t>(n_blk_);
        return k_pool_.data() + idx;
    }

private:
    struct LayerState {
        int anchor_cnt   = 0;
        int gist_cnt     = 0;
        int recalled_cnt = 0;
        int recent_cnt   = 0;
        int recent_head  = 0; // oldest entry in circular recent ring
    };

    struct PairScore {
        int   pair_idx = 0;
        float score    = -1e30f;
    };

    bool active_        = false;
    int  n_layer_       = 0;
    int  n_head_kv_     = 0;
    int  head_dim_      = 0;
    int  n_blk_         = 0;
    bool k8v4_          = true;
    int  n_anchor_      = kDefaultAnchor;
    int  n_gist_        = kDefaultGist;
    int  n_recalled_    = kDefaultRecalled;
    int  n_recent_      = kDefaultRecent;
    int  total_slots_   = 0;
    int  compact_batch_ = 256;
    float log_mass_beta_ = 0.25f;
    float log_mass_cap_  = 2.25f;

    int off_anchor_   = 0;
    int off_gist_     = 0;
    int off_recalled_ = 0;
    int off_recent_   = 0;
    size_t k_entry_blks_ = 0;

    std::vector<BlockQ8_0>  k_pool_;
    std::vector<BlockQ4_0>  v4_pool_;
    std::vector<BlockQ8_0>  v8_pool_;
    std::vector<EntryMeta>  meta_;
    std::vector<LayerState> layers_;

    std::vector<PairScore>  pair_scores_;
    std::vector<uint8_t>    pair_merge_flag_;

    uint64_t stat_tokens_      = 0;
    uint64_t stat_compactions_ = 0;
    uint64_t stat_merges_      = 0;

    BlockQ8_0 * k_ptr(int layer, int slot, int hk) noexcept {
        return const_cast<BlockQ8_0 *>(static_cast<const AsymKvGistPool *>(this)->k_ptr(layer, slot, hk));
    }

    BlockQ4_0 * v4_ptr(int layer, int slot, int hk) noexcept {
        const size_t idx = (static_cast<size_t>(layer) * static_cast<size_t>(total_slots_) +
                            static_cast<size_t>(slot)) * k_entry_blks_ +
                           static_cast<size_t>(hk) * static_cast<size_t>(n_blk_);
        return v4_pool_.data() + idx;
    }
    const BlockQ4_0 * v4_ptr(int layer, int slot, int hk) const noexcept {
        const size_t idx = (static_cast<size_t>(layer) * static_cast<size_t>(total_slots_) +
                            static_cast<size_t>(slot)) * k_entry_blks_ +
                           static_cast<size_t>(hk) * static_cast<size_t>(n_blk_);
        return v4_pool_.data() + idx;
    }

    BlockQ8_0 * v8_ptr(int layer, int slot, int hk) noexcept {
        const size_t idx = (static_cast<size_t>(layer) * static_cast<size_t>(total_slots_) +
                            static_cast<size_t>(slot)) * k_entry_blks_ +
                           static_cast<size_t>(hk) * static_cast<size_t>(n_blk_);
        return v8_pool_.data() + idx;
    }
    const BlockQ8_0 * v8_ptr(int layer, int slot, int hk) const noexcept {
        const size_t idx = (static_cast<size_t>(layer) * static_cast<size_t>(total_slots_) +
                            static_cast<size_t>(slot)) * k_entry_blks_ +
                           static_cast<size_t>(hk) * static_cast<size_t>(n_blk_);
        return v8_pool_.data() + idx;
    }

    EntryMeta & meta_at(int layer, int slot) noexcept {
        return meta_[static_cast<size_t>(layer) * static_cast<size_t>(total_slots_) + static_cast<size_t>(slot)];
    }
    const EntryMeta & meta_at(int layer, int slot) const noexcept {
        return meta_[static_cast<size_t>(layer) * static_cast<size_t>(total_slots_) + static_cast<size_t>(slot)];
    }

    void copy_entry(int layer, int dst_slot, int src_slot) noexcept {
        if (dst_slot == src_slot) return;
        std::memcpy(k_ptr(layer, dst_slot, 0), k_ptr(layer, src_slot, 0), k_entry_blks_ * sizeof(BlockQ8_0));
        if (k8v4_) {
            std::memcpy(v4_ptr(layer, dst_slot, 0), v4_ptr(layer, src_slot, 0), k_entry_blks_ * sizeof(BlockQ4_0));
        } else {
            std::memcpy(v8_ptr(layer, dst_slot, 0), v8_ptr(layer, src_slot, 0), k_entry_blks_ * sizeof(BlockQ8_0));
        }
        meta_at(layer, dst_slot) = meta_at(layer, src_slot);
    }

    void write_entry_f32(int layer, int dst_slot, int64_t logical_pos, float mass,
                         const float * k_pre_all_heads, const float * v_all_heads) noexcept {
        for (int hk = 0; hk < n_head_kv_; ++hk) {
            quantize_q8_0(k_pre_all_heads + static_cast<size_t>(hk) * head_dim_,
                          k_ptr(layer, dst_slot, hk), head_dim_);
            if (k8v4_) {
                quantize_q4_0(v_all_heads + static_cast<size_t>(hk) * head_dim_,
                              v4_ptr(layer, dst_slot, hk), head_dim_);
            } else {
                quantize_q8_0(v_all_heads + static_cast<size_t>(hk) * head_dim_,
                              v8_ptr(layer, dst_slot, hk), head_dim_);
            }
        }
        auto & m = meta_at(layer, dst_slot);
        m.logical_pos = logical_pos;
        m.mass        = mass;
        m.log_mass    = (mass > 1.0f) ? std::log(mass) : 0.0f;
    }

    // Fast integer Q8_0 cosine similarity between two Pre-RoPE keys (for adjacent-pair compaction).
    inline float q8_cosine_sim(const BlockQ8_0 * a, const BlockQ8_0 * b) const noexcept {
        float dot = 0.0f, na = 0.0f, nb = 0.0f;
        for (int bl = 0; bl < n_blk_; ++bl) {
            const float da = fp16_to_fp32(a[bl].d);
            const float db = fp16_to_fp32(b[bl].d);
            int32_t sd = 0, sa = 0, sb = 0;
            const int8_t * qa = a[bl].qs;
            const int8_t * qb = b[bl].qs;
            for (int j = 0; j < 32; ++j) {
                const int32_t xa = qa[j], xb = qb[j];
                sd += xa * xb;
                sa += xa * xa;
                sb += xb * xb;
            }
            dot += (da * db) * static_cast<float>(sd);
            na  += (da * da) * static_cast<float>(sa);
            nb  += (db * db) * static_cast<float>(sb);
        }
        const float denom = std::sqrt(na * nb);
        return (denom > 1e-12f) ? (dot / denom) : 0.0f;
    }

    // Amortized O(1)/token batch compaction of adjacent Pre-RoPE gist pairs.
    // Preserves strict chronological ordering and exact total token mass!
    void compact_gist_layer(int layer) noexcept {
        auto & ls = layers_[static_cast<size_t>(layer)];
        const int n_cur   = ls.gist_cnt;
        const int n_pairs = n_cur / 2;
        if (n_pairs <= 0) return;

        const int k_merge = std::min(compact_batch_, n_pairs);
        for (int p = 0; p < n_pairs; ++p) {
            const int s0 = off_gist_ + 2 * p;
            const int s1 = off_gist_ + 2 * p + 1;
            float sim = 0.0f;
            for (int hk = 0; hk < n_head_kv_; ++hk) {
                sim += q8_cosine_sim(k_ptr(layer, s0, hk), k_ptr(layer, s1, hk));
            }
            sim /= static_cast<float>(n_head_kv_);
            // Mild mass-balance penalty prevents runaway mega-centroids while favoring similar neighbors
            const float m_sum = meta_at(layer, s0).mass + meta_at(layer, s1).mass;
            pair_scores_[static_cast<size_t>(p)] = PairScore{p, sim - 0.05f * std::log1pf(m_sum)};
            pair_merge_flag_[static_cast<size_t>(p)] = 0u;
        }

        // O(n_pairs) partial selection of top k_merge pairs!
        auto mid_it = pair_scores_.begin() + k_merge;
        std::nth_element(pair_scores_.begin(), mid_it, pair_scores_.begin() + n_pairs,
                         [](const PairScore & a, const PairScore & b) { return a.score > b.score; });
        for (int i = 0; i < k_merge; ++i) {
            pair_merge_flag_[static_cast<size_t>(pair_scores_[static_cast<size_t>(i)].pair_idx)] = 1u;
        }

        // Single linear in-place write pass preserving chronological order!
        int write_idx = 0;
        for (int p = 0; p < n_pairs; ++p) {
            const int s0 = off_gist_ + 2 * p;
            const int s1 = off_gist_ + 2 * p + 1;
            if (pair_merge_flag_[static_cast<size_t>(p)]) {
                merge_entries_into(layer, off_gist_ + write_idx, s0, s1);
                ++write_idx;
            } else {
                copy_entry(layer, off_gist_ + write_idx, s0);
                ++write_idx;
                copy_entry(layer, off_gist_ + write_idx, s1);
                ++write_idx;
            }
        }
        if ((n_cur & 1) != 0) {
            copy_entry(layer, off_gist_ + write_idx, off_gist_ + n_cur - 1);
            ++write_idx;
        }
        ls.gist_cnt = write_idx;
        ++stat_compactions_;
        stat_merges_ += static_cast<uint64_t>(k_merge);
    }
};

} // namespace qc
