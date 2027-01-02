// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh
//
// Quanta Explicit Hot-Expert RAM Pool (RssAnon) + Zero-Pollution ::pread() Cold Bypass
// for TARKH MoE models (Qwen4-35B-A3B, MiniCPM5, Inkling-2, etc.).
//
// Eliminates mmap / kswapd page-cache thrashing on memory-constrained devices
// (8-12 GB Android, 8-12 GB iPhone/iOS, 8 GB Raspberry Pi 5) while staying
// 100% inactive (zero overhead, untouched Full-RAM mmap) on >=16 GB devices.
//
// Guarantees:
//   - 0-ULP bit-exact parity with Full-RAM mmap (identical byte payloads & kernel math)
//   - Supports TarkhVQ (TVQ2/TVQ2p5/TVQ3/TVQ4) and TarkhBCQ (uniform & mixed k=1..4)
//   - Supports both fused gate_up+down and separate gate+up+down routed experts
//   - Zero page-cache pollution on cold misses (::pread + interior-clamped POSIX_FADV_DONTNEED
//     on Linux/Android; dedicated F_NOCACHE fd on Apple macOS/iOS)
//   - Zero-lock 2-phase resolution + post-compute LFU-Aging promotion (zero extra disk I/O)

#pragma once
#include "win_compat.hpp"

#include "pool.hpp"
#include "tarkh_container.hpp"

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
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif

namespace qc {

// ============================================================================
// 1. Cross-Platform Host Memory & Env Policy
// ============================================================================

struct QuantaPoolMemInfo {
    uint64_t total_bytes        = 0; // Physical RAM total
    uint64_t safe_usable_bytes  = 0; // MemAvailable (Linux/Android), os_proc_available_memory (iOS), free+inact+purge (macOS)
    uint64_t safety_floor_bytes = 1350ULL << 20; // 1350 MiB Linux/Android/macOS; 512 MiB strict Jetsam floor on iOS
    bool     is_ios             = false;
};

inline QuantaPoolMemInfo read_quanta_pool_mem_info() noexcept {
    QuantaPoolMemInfo info{};
#if defined(__APPLE__)
    uint64_t tot_b = 0;
    size_t sz = sizeof(tot_b);
    if (::sysctlbyname("hw.memsize", &tot_b, &sz, nullptr, 0) == 0) {
        info.total_bytes = tot_b;
    }
#if TARGET_OS_IPHONE
    info.is_ios = true;
    info.safe_usable_bytes = static_cast<uint64_t>(::os_proc_available_memory());
    info.safety_floor_bytes = 512ULL << 20; // Strict 512 MiB Jetsam safety floor
#else
    vm_size_t pg_sz = 4096;
    ::host_page_size(::mach_host_self(), &pg_sz);
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (::host_statistics64(::mach_host_self(), HOST_VM_INFO64,
                            reinterpret_cast<host_info64_t>(&vm_stat), &cnt) == KERN_SUCCESS) {
        const uint64_t pages = static_cast<uint64_t>(vm_stat.free_count) +
                               static_cast<uint64_t>(vm_stat.inactive_count) +
                               static_cast<uint64_t>(vm_stat.purgeable_count);
        info.safe_usable_bytes = pages * static_cast<uint64_t>(pg_sz);
    }
    info.safety_floor_bytes = 1350ULL << 20;
#endif
#elif defined(__linux__) || defined(__ANDROID__)
    if (std::FILE * f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        int64_t tot_kb = -1;
        int64_t av_kb  = -1;
        while (std::fgets(line, sizeof(line), f)) {
            if (tot_kb < 0 && std::strncmp(line, "MemTotal:", 9) == 0) {
                tot_kb = std::strtoll(line + 9, nullptr, 10);
            } else if (av_kb < 0 && std::strncmp(line, "MemAvailable:", 13) == 0) {
                av_kb = std::strtoll(line + 13, nullptr, 10);
            }
            if (tot_kb >= 0 && av_kb >= 0) break;
        }
        std::fclose(f);
        if (tot_kb > 0) info.total_bytes       = static_cast<uint64_t>(tot_kb) * 1024ULL;
        if (av_kb  > 0) info.safe_usable_bytes = static_cast<uint64_t>(av_kb)  * 1024ULL;
    }
#if defined(__ANDROID__)
    // Reserve 1300 MiB Android headroom for DFlash2 + B=512 prefill arena + Vulkan staging + PLE cache
    // (Lazy Vision already reclaimed 586 MiB of idle RAM) so kswapd never swaps hot RssAnon expert slots.
    info.safety_floor_bytes = 1300ULL << 20;
#else
    info.safety_floor_bytes = 1350ULL << 20;
#endif
#elif defined(_WIN32)
    uint64_t tot_b = 0, avail_b = 0;
    if (qc::win_read_mem_bytes(tot_b, avail_b)) {
        info.total_bytes       = tot_b;
        info.safe_usable_bytes = avail_b;
    }
    info.safety_floor_bytes = 1350ULL << 20;
#endif
    return info;
}

// Parse optional QUANTA_EXPERT_POOL_DIRECT env override:
//   1 = enable O_DIRECT (for raw ext4/f2fs block storage), 0/unset = buffered pread + FADV_DONTNEED
//   (empirically +26% faster on Android FUSE /sdcard/ where O_DIRECT stalls kernel readahead).
inline int read_qpool_direct_env() noexcept {
    const char * s = std::getenv("QUANTA_EXPERT_POOL_DIRECT");
    if (!s || s[0] == '\0') return 0;
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 ||
        std::strcmp(s, "TRUE") == 0 || std::strcmp(s, "on") == 0 ||
        std::strcmp(s, "ON") == 0 || std::strcmp(s, "yes") == 0 ||
        std::strcmp(s, "YES") == 0) {
        return 1;
    }
    return 0;
}

// Parse QUANTA_EXPERT_POOL_POOL env override:
//   0 = force OFF, 1 = force ON, -1 = auto (default: active iff file_size > 0.78 * safe_usable_ram).
inline int read_quanta_pool_env() noexcept {
    const char * s = std::getenv("QUANTA_EXPERT_POOL_POOL");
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

// Parse optional QUANTA_EXPERT_POOL_BUDGET_MB env override (>0 MiB). Returns 0 if unset/invalid.
// OEM-aware Android lmkd reclaim headroom model (pure & unit-testable across all OEMs):
//   - Samsung One UI (`oneui`): aggressive lmkd background reclaim (+1024 MiB up to 62% MemTotal) ->
//     preserves exact S24 Ultra behavior for 7-8 GiB models while still enabling QuantaPool on >9 GiB.
//   - Xiaomi HyperOS / MIUI / POCO / Redmi (`hyperos_miui`): tighter OS/ZRAM reservation (+256 MiB cap) ->
//     prevents 9 GiB models at 15K ctx from stalling in mmap+zipf UFS thrash on 12 GB phones!
//   - OPPO ColorOS / OnePlus OxygenOS / Realme / Vivo (`oplus_vivo`): moderate reclaim (+384 MiB cap).
//   - Generic AOSP / Pixel (`aosp`): clean reclaim (+512 MiB cap).
inline uint64_t android_oem_reclaim_bonus_bytes(const char * oem_profile_tag = nullptr) noexcept {
    const char * tag = oem_profile_tag;
#if defined(__ANDROID__)
    static const std::string detected_tag = []() -> std::string {
        char miui[PROP_VALUE_MAX] = {};
        char oplus[PROP_VALUE_MAX] = {};
        char mfr[PROP_VALUE_MAX] = {};
        char brand[PROP_VALUE_MAX] = {};
        __system_property_get("ro.miui.ui.version.name", miui);
        __system_property_get("ro.build.version.oplusrom", oplus);
        __system_property_get("ro.product.manufacturer", mfr);
        __system_property_get("ro.product.brand", brand);
        auto lower = [](const char * s) {
            std::string r = s ? s : "";
            for (char & c : r) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            return r;
        };
        const std::string lm = lower(mfr);
        const std::string lb = lower(brand);
        if (miui[0] != '\0' || lm.find("xiaomi") != std::string::npos ||
            lb.find("xiaomi") != std::string::npos || lb.find("poco") != std::string::npos ||
            lb.find("redmi") != std::string::npos) {
            return "hyperos_miui";
        }
        if (oplus[0] != '\0' || lm.find("oppo") != std::string::npos ||
            lm.find("oneplus") != std::string::npos || lm.find("realme") != std::string::npos ||
            lm.find("vivo") != std::string::npos || lb.find("iqoo") != std::string::npos) {
            return "oplus_vivo";
        }
        if (lm.find("samsung") != std::string::npos || lb.find("samsung") != std::string::npos) {
            return "oneui";
        }
        return "aosp";
    }();
    if (!tag) tag = detected_tag.c_str();
#else
    if (!tag) tag = "aosp";
#endif
    if (std::strcmp(tag, "hyperos_miui") == 0) return 256ULL << 20;
    if (std::strcmp(tag, "oplus_vivo") == 0)   return 384ULL << 20;
    if (std::strcmp(tag, "oneui") == 0)        return 1024ULL << 20;
    return 512ULL << 20;
}

inline uint64_t compute_android_qpool_effective_avail(uint64_t mem_total_bytes,
                                                      uint64_t mem_avail_bytes,
                                                      const char * oem_profile_tag = nullptr) noexcept {
    const uint64_t pct_floor = (mem_total_bytes * 62ULL) / 100ULL;
    const uint64_t bonus = android_oem_reclaim_bonus_bytes(oem_profile_tag);
    const uint64_t capped_avail = (mem_avail_bytes <= (UINT64_MAX - bonus))
        ? (mem_avail_bytes + bonus)
        : UINT64_MAX;
    return std::max<uint64_t>(mem_avail_bytes, std::min<uint64_t>(pct_floor, capped_avail));
}

inline bool should_activate_android_quanta_pool(uint64_t mem_total_bytes,
                                                uint64_t mem_avail_bytes,
                                                uint64_t file_size,
                                                uint64_t core_bytes,
                                                uint64_t kv_working_bytes,
                                                const char * oem_profile_tag = nullptr) noexcept {
    if (mem_avail_bytes == 0u) return false;
    const uint64_t reserve = core_bytes + kv_working_bytes + (512ULL << 20);
    const uint64_t effective_avail =
        compute_android_qpool_effective_avail(mem_total_bytes, mem_avail_bytes, oem_profile_tag);
    const uint64_t clean_cache_headroom =
        (effective_avail > reserve) ? (effective_avail - reserve) : 0ULL;
    const uint64_t est_expert_bytes =
        (file_size > core_bytes) ? (file_size - core_bytes) : file_size;
    return static_cast<double>(clean_cache_headroom) < 0.65 * static_cast<double>(est_expert_bytes);
}

inline uint64_t read_qpool_budget_mb_env() noexcept {
    const char * s = std::getenv("QUANTA_EXPERT_POOL_BUDGET_MB");
    if (!s || s[0] == '\0') return 0ULL;
    const long long v = std::strtoll(s, nullptr, 10);
    return (v > 0) ? static_cast<uint64_t>(v) : 0ULL;
}

// ============================================================================
// 2. Model-Agnostic Expert Matrix Registration Descriptors
// ============================================================================

struct QuantaMatrixInput {
    qc::tarkh::StorageKind kind = qc::tarkh::StorageKind::Unknown;
    const uint8_t * main_ptr    = nullptr; // tvq.packed OR hbcq.data
    size_t          main_bytes  = 0;
    const uint8_t * aux0_ptr    = nullptr; // tvq.codebook OR hbcq.row_kbits
    size_t          aux0_bytes  = 0;
    const uint8_t * aux1_ptr    = nullptr; // tvq.s_row OR hbcq.row_off
    size_t          aux1_bytes  = 0;
    const uint8_t * aux2_ptr    = nullptr; // tvq.out_signs (optional)
    size_t          aux2_bytes  = 0;

    bool valid() const noexcept {
        return (kind == qc::tarkh::StorageKind::TarkhVQ ||
                kind == qc::tarkh::StorageKind::TarkhBCQ) &&
               main_ptr != nullptr && main_bytes > 0u;
    }

    static QuantaMatrixInput from_tvq(const qc::tarkh::TarkhVqMatrixView & v) {
        QuantaMatrixInput out{};
        if (!v.packed || !v.codebook || !v.s_row ||
            v.N <= 0 || v.K <= 0 || v.code == qc::tarkh::TvqCode::Unknown) {
            return out;
        }
        out.kind       = qc::tarkh::StorageKind::TarkhVQ;
        out.main_ptr   = v.packed;
        out.main_bytes = static_cast<size_t>(v.N / 4) * qc::tarkh::tvq_strip_bytes(v.code, v.K);
        out.aux0_ptr   = reinterpret_cast<const uint8_t *>(v.codebook);
        out.aux0_bytes = static_cast<size_t>(qc::tarkh::tvq_code_spec(v.code).cb_bytes);
        out.aux1_ptr   = reinterpret_cast<const uint8_t *>(v.s_row);
        out.aux1_bytes = static_cast<size_t>(v.N) * sizeof(uint16_t);
        if (v.out_signs != nullptr) {
            out.aux2_ptr   = reinterpret_cast<const uint8_t *>(v.out_signs);
            out.aux2_bytes = static_cast<size_t>((v.N + 31) / 32) * sizeof(uint32_t);
        }
        return out;
    }

    static QuantaMatrixInput from_hbcq(const qc::tarkh::HbcqMatrixView & v) {
        QuantaMatrixInput out{};
        if (!v.data || v.data_nbytes == 0u || v.N <= 0 || v.K <= 0) {
            return out;
        }
        out.kind       = qc::tarkh::StorageKind::TarkhBCQ;
        out.main_ptr   = v.data;
        out.main_bytes = v.total_bytes();
        if (v.is_mixed()) {
            if (!v.row_kbits || !v.row_off) {
                out.kind = qc::tarkh::StorageKind::Unknown;
                return out;
            }
            out.aux0_ptr   = v.row_kbits;
            out.aux0_bytes = static_cast<size_t>(v.N);
            out.aux1_ptr   = reinterpret_cast<const uint8_t *>(v.row_off);
            out.aux1_bytes = static_cast<size_t>(v.N) * sizeof(uint64_t);
        }
        return out;
    }
};

struct QuantaExpertInput {
    bool              fused_gu = true; // true: mats[0]=gate_up, mats[1]=down; false: [0]=gate, [1]=up, [2]=down
    QuantaMatrixInput mats[3];
};

struct QuantaPoolConfig {
    int             n_layer          = 0;
    int             fd               = -1;
    const uint8_t * file_base        = nullptr;
    size_t          file_size        = 0;
    std::string     file_path;          // optional: enables dedicated F_NOCACHE fd on Apple
    uint64_t        core_bytes       = 0;
    uint64_t        kv_working_bytes = 0;
    QuantaPoolMemInfo   mem_snapshot{};     // optional pre-load snapshot (populated if safe_usable_bytes == 0)
    const char *    tag              = "tarkh";
};

// ============================================================================
// 3. QuantaExpertPool: Explicit RssAnon Hot Pool + Zero-Pollution ::pread()
// ============================================================================

class QuantaExpertPool {
public:
    struct PartRef {
        uint64_t file_off = 0;
        uint32_t nbytes   = 0;
        uint32_t slot_off = 0;
    };

    struct MatrixLayout {
        qc::tarkh::StorageKind kind = qc::tarkh::StorageKind::Unknown;
        PartRef main_part{};
        PartRef aux0{};
        PartRef aux1{};
        PartRef aux2{};
    };

    struct ExpertLayout {
        bool         contiguous    = false;
        bool         fused_gu      = true;
        uint8_t      n_mats        = 0;
        uint64_t     span_file_off = 0;
        uint32_t     span_bytes    = 0;
        MatrixLayout mats[3];
    };

    struct ResolvedExpert {
        int32_t   eid          = -1;
        uint8_t * ptr          = nullptr; // non-null: RssAnon slot or promo_scratch; nullptr: thread-local scratch
        bool      is_hot       = false;   // resident in RssAnon right now (0 syscalls, GPU-eligible)
        bool      needs_pread  = false;   // worker must stream from disk into ptr (or TLS scratch)
        bool      want_promo   = false;   // Phase 3 should consider memcpy into coldest RssAnon slot
        bool      is_free_fill = false;   // claimed an empty RssAnon slot (ptr is permanent slot)
    };

    struct LayerPlan {
        int                         layer              = -1;
        bool                        is_prefill         = false;
        uint32_t                    min_hot_score      = 0;
        std::vector<ResolvedExpert> items;
        std::vector<int32_t>        eid_to_plan;       // [E] -> index in items, or -1
        std::vector<int32_t>        free_fill_indices; // indices in items with is_free_fill == true
        int                         n_cold_pread       = 0;
        int                         n_promo_candidates = 0;
    };

    struct Stats {
        uint64_t hot_hits_decode     = 0;
        uint64_t cold_misses_decode  = 0;
        uint64_t hot_hits_prefill    = 0;
        uint64_t cold_misses_prefill = 0;
        uint64_t promotions          = 0;
        uint64_t cold_pread_bytes    = 0;
    };

    QuantaExpertPool() = default;
    ~QuantaExpertPool() { shutdown(); }

    QuantaExpertPool(const QuantaExpertPool &) = delete;
    QuantaExpertPool & operator=(const QuantaExpertPool &) = delete;

    bool     active()             const noexcept { return active_; }
    uint64_t pool_bytes()         const noexcept { return pool_bytes_; }
    uint64_t core_bytes()         const noexcept { return core_bytes_; }
    uint64_t total_expert_bytes() const noexcept { return total_expert_bytes_; }
    int      total_slots()        const noexcept { return total_slots_; }
    int      total_experts()      const noexcept { return total_experts_; }
    int      last_moe_layer()     const noexcept { return last_moe_layer_; }

    int layer_k_hot(int l) const noexcept {
        if (l < 0 || l >= static_cast<int>(layers_.size())) return 0;
        return layers_[static_cast<size_t>(l)].k_hot;
    }

    // O(1) lock-free residency query for zero-RAM-overhead hot-expert router steering.
    bool is_hot(int l, int eid) const noexcept {
        if (!active_ || l < 0 || l >= static_cast<int>(layers_.size())) return false;
        const auto & ly = layers_[static_cast<size_t>(l)];
        if (eid < 0 || eid >= ly.n_expert) return false;
        return ly.slot_of_exp[static_cast<size_t>(eid)] >= 0;
    }

    float layer_hot_ratio(int l) const noexcept {
        if (!active_ || l < 0 || l >= static_cast<int>(layers_.size())) return 1.0f;
        const auto & ly = layers_[static_cast<size_t>(l)];
        if (ly.n_expert <= 0) return 1.0f;
        return static_cast<float>(ly.k_hot) / static_cast<float>(ly.n_expert);
    }

    Stats stats() const noexcept {
        Stats s{};
        s.hot_hits_decode     = hot_hits_decode_;
        s.cold_misses_decode  = cold_misses_decode_;
        s.hot_hits_prefill    = hot_hits_prefill_;
        s.cold_misses_prefill = cold_misses_prefill_;
        s.promotions          = promotions_;
        s.cold_pread_bytes    = cold_pread_bytes_.load(std::memory_order_relaxed);
        return s;
    }

    // Estimate Dense Core (Tier-0) byte footprint from a TarkhFile (excludes embed_tokens & routed experts).
    static uint64_t estimate_tarkh_core_bytes(const qc::tarkh::TarkhFile & file) noexcept {
        uint64_t core = 0;
        for (const auto & kv : file.tensors()) {
            const std::string & tname = kv.first;
            const auto & rec = kv.second;
            const bool is_embed =
                (tname.find("embed_tokens") != std::string::npos ||
                 tname.find("token_embd") != std::string::npos ||
                 tname.find(".embed.") != std::string::npos ||
                 rec.role == "embed" || rec.role == "embedding") &&
                (tname.find("lm_head") == std::string::npos);
            const bool is_meta =
                (rec.kind == qc::tarkh::StorageKind::Signs ||
                 rec.kind == qc::tarkh::StorageKind::Perm);
            const bool is_expert =
                !is_embed && !is_meta &&
                (tname.find("experts") != std::string::npos ||
                 tname.find("_exps") != std::string::npos ||
                 rec.role == "expert" || rec.role == "experts") &&
                (tname.find("shared") == std::string::npos &&
                 tname.find("shexp") == std::string::npos);
            if (!is_embed && !is_expert) {
                for (const auto & pkv : rec.parts) {
                    core += pkv.second.nbytes;
                }
            }
        }
        return core;
    }

    void shutdown() noexcept {
        if (active_) {
            print_summary(/*force=*/false);
        }
        if (pool_mem_) {
            qc::qc_aligned_free(pool_mem_);
            pool_mem_ = nullptr;
        }
        promo_scratch_.clear();
        if (owned_pread_fd_ >= 0) {
            ::close(owned_pread_fd_);
            owned_pread_fd_ = -1;
        }
        pread_fd_ = -1;
        mmap_fd_  = -1;
        file_base_ = nullptr;
        file_size_ = 0;
        active_ = false;
        pool_bytes_ = 0;
        core_bytes_ = 0;
        total_expert_bytes_ = 0;
        direct_io_ = false;
        total_slots_ = 0;
        total_experts_ = 0;
        n_moe_layers_ = 0;
        last_moe_layer_ = -1;
        layers_.clear();
        hot_hits_decode_ = 0;
        cold_misses_decode_ = 0;
        hot_hits_prefill_ = 0;
        cold_misses_prefill_ = 0;
        promotions_ = 0;
        cold_pread_bytes_.store(0, std::memory_order_relaxed);
        telemetry_decode_steps_ = 0;
        last_printed_ops_ = 0;
    }

    // Initialize Quanta Hot-Expert Pool.
    // `get_expert(int l, int e, QuantaExpertInput & out)` must return true for routed experts
    // in MoE layers (layers with `layer_n_experts[l] > 0`).
    // Returns true if activated, false if Full-RAM mmap should remain untouched.
    template <typename GetExpertFn>
    bool init(const QuantaPoolConfig & cfg,
              const std::vector<int> & layer_n_experts,
              GetExpertFn && get_expert) {
        shutdown();

        if (cfg.n_layer <= 0 || cfg.fd < 0 || !cfg.file_base || cfg.file_size == 0u ||
            static_cast<int>(layer_n_experts.size()) < cfg.n_layer) {
            return false;
        }

        const int env_mode = read_quanta_pool_env();
        if (env_mode == 0) {
            return false;
        }

        QuantaPoolMemInfo mem = (cfg.mem_snapshot.safe_usable_bytes > 0u || cfg.mem_snapshot.total_bytes > 0u)
            ? cfg.mem_snapshot
            : read_quanta_pool_mem_info();
        if (mem.safety_floor_bytes == 0u) {
            mem.safety_floor_bytes = mem.is_ios ? (512ULL << 20)
#if defined(__ANDROID__)
                                                : (1300ULL << 20);
#else
                                                : (1350ULL << 20);
#endif
        }

        // Auto-activation policy (zero opt-in):
        // - iOS/Jetsam: activate whenever file_size > 0.78 * ProcAvail (strict Jetsam VM guard).
        // - Linux/Android: with lean boot (Lazy Vision + Lazy 8K KV + immediate release of temporary
        //   draft-head staging buffers), clean file-backed mmap + zipf-pin + bg_experts preload holds
        //   ~6.3 GiB on 12 GB phones and ~9.4 GiB on 16 GB Pi 5 with minimal ZRAM pressure.
        //   Activate QuantaExpertPool only when clean page-cache headroom covers < 65% of routed experts
        //   (e.g. 8 GB Android phones, 8 GB Raspberry Pi 5, or low-memory pressure where mmap thrashes).
        if (env_mode < 0) {
            if (mem.safe_usable_bytes == 0u) {
                return false;
            }
            if (mem.is_ios) {
                const bool exceeds_ram =
                    static_cast<double>(cfg.file_size) > 0.78 * static_cast<double>(mem.safe_usable_bytes);
                if (!exceeds_ram) {
                    return false;
                }
            } else {
                const uint64_t reserve = cfg.core_bytes + cfg.kv_working_bytes + (512ULL << 20);
#if defined(__ANDROID__)
                // OEM-aware Android lmkd clean page-cache capacity: One UI reclaims aggressively
                // (+1024 MiB up to 62% MemTotal, preserving S24 Ultra 0-overhead mmap on 7-8 GiB models),
                // while HyperOS/MIUI (+256 MiB) and ColorOS/OxygenOS (+384 MiB) activate QuantaExpertPool
                // cleanly on 9 GiB models at 15K ctx instead of thrashing UFS in mmap+zipf!
                const uint64_t effective_avail = compute_android_qpool_effective_avail(
                    mem.total_bytes, mem.safe_usable_bytes);
#else
                const uint64_t effective_avail = mem.safe_usable_bytes;
#endif
                const uint64_t clean_cache_headroom =
                    (effective_avail > reserve) ? (effective_avail - reserve) : 0ULL;
                const uint64_t est_expert_bytes =
                    (cfg.file_size > cfg.core_bytes) ? (cfg.file_size - cfg.core_bytes) : cfg.file_size;
                const bool mmap_would_thrash =
                    static_cast<double>(clean_cache_headroom) < 0.65 * static_cast<double>(est_expert_bytes);
                if (!mmap_would_thrash) {
                    return false;
                }
            }
        }

        const long ps_raw = ::sysconf(_SC_PAGESIZE);
        page_size_ = (ps_raw > 0) ? static_cast<size_t>(ps_raw) : size_t(4096);

        const uintptr_t fb_addr = reinterpret_cast<uintptr_t>(cfg.file_base);
        const uintptr_t fe_addr = fb_addr + cfg.file_size;

        std::vector<LayerState> layers(static_cast<size_t>(cfg.n_layer));
        uint64_t tot_exp_bytes = 0;
        uint64_t sum_one_slot  = 0;
        int tot_exps = 0;
        int n_moe_l  = 0;
        int last_moe = -1;
        int max_E    = 0;

        auto to_part_ref = [&](const uint8_t * ptr, size_t nbytes, PartRef & out) -> bool {
            if (!ptr || nbytes == 0u) {
                out = {};
                return true;
            }
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t p1 = p0 + nbytes;
            if (p0 < fb_addr || p1 > fe_addr || nbytes > std::numeric_limits<uint32_t>::max()) {
                return false;
            }
            out.file_off = static_cast<uint64_t>(p0 - fb_addr);
            out.nbytes   = static_cast<uint32_t>(nbytes);
            out.slot_off = 0;
            return true;
        };

        for (int l = 0; l < cfg.n_layer; ++l) {
            const int E = layer_n_experts[static_cast<size_t>(l)];
            if (E <= 0) continue;

            auto & ly = layers[static_cast<size_t>(l)];
            ly.n_expert = E;
            ly.layouts.resize(static_cast<size_t>(E));
            uint64_t l_min_off = std::numeric_limits<uint64_t>::max();
            uint64_t l_max_end = 0;
            size_t   l_max_slot = 0;

            for (int e = 0; e < E; ++e) {
                QuantaExpertInput ein{};
                if (!get_expert(l, e, ein)) {
                    return false;
                }
                ExpertLayout & el = ly.layouts[static_cast<size_t>(e)];
                el.fused_gu = ein.fused_gu;
                el.n_mats   = ein.fused_gu ? 2u : 3u;

                uint64_t min_off   = std::numeric_limits<uint64_t>::max();
                uint64_t max_end   = 0;
                uint64_t sum_parts = 0;

                for (uint8_t m = 0; m < el.n_mats; ++m) {
                    const QuantaMatrixInput & mi = ein.mats[m];
                    if (!mi.valid()) {
                        // Unsupported storage kind (e.g. Packed/Plain8/Exact) -> decline cleanly.
                        return false;
                    }
                    MatrixLayout & ml = el.mats[m];
                    ml.kind = mi.kind;
                    if (!to_part_ref(mi.main_ptr, mi.main_bytes, ml.main_part) ||
                        !to_part_ref(mi.aux0_ptr, mi.aux0_bytes, ml.aux0) ||
                        !to_part_ref(mi.aux1_ptr, mi.aux1_bytes, ml.aux1) ||
                        !to_part_ref(mi.aux2_ptr, mi.aux2_bytes, ml.aux2)) {
                        return false;
                    }
                    auto acc_part = [&](const PartRef & pr) {
                        if (pr.nbytes == 0u) return;
                        min_off   = std::min(min_off, pr.file_off);
                        max_end   = std::max(max_end, pr.file_off + static_cast<uint64_t>(pr.nbytes));
                        sum_parts += static_cast<uint64_t>(pr.nbytes);
                    };
                    acc_part(ml.main_part);
                    acc_part(ml.aux0);
                    acc_part(ml.aux1);
                    acc_part(ml.aux2);
                }

                if (min_off >= max_end || sum_parts == 0u) {
                    return false;
                }

                const uint64_t raw_span = max_end - min_off;
                bool can_contig = (raw_span <= sum_parts + 4096ULL) &&
                                  (raw_span <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max() - 128u));
                if (can_contig) {
                    // Verify relative offsets preserve safe alignment inside a 64B-aligned RAM slot.
                    auto check_rel = [&](const PartRef & pr, uint64_t req_align) -> bool {
                        if (pr.nbytes == 0u) return true;
                        return ((pr.file_off - min_off) & (req_align - 1u)) == 0u;
                    };
                    for (uint8_t m = 0; m < el.n_mats && can_contig; ++m) {
                        const MatrixLayout & ml = el.mats[m];
                        if (!check_rel(ml.main_part, 16u)) can_contig = false;
                        if (ml.kind == qc::tarkh::StorageKind::TarkhVQ) {
                            if (!check_rel(ml.aux1, 2u)) can_contig = false; // fp16 s_row
                            if (!check_rel(ml.aux2, 4u)) can_contig = false; // u32 out_signs
                        } else if (ml.kind == qc::tarkh::StorageKind::TarkhBCQ) {
                            if (!check_rel(ml.aux1, 8u)) can_contig = false; // u64 row_off
                        }
                    }
                }

                if (can_contig) {
                    el.contiguous    = true;
                    el.span_file_off = min_off;
                    el.span_bytes    = static_cast<uint32_t>(raw_span);
                    for (uint8_t m = 0; m < el.n_mats; ++m) {
                        auto set_off = [&](PartRef & pr) {
                            if (pr.nbytes > 0u) pr.slot_off = static_cast<uint32_t>(pr.file_off - min_off);
                        };
                        set_off(el.mats[m].main_part);
                        set_off(el.mats[m].aux0);
                        set_off(el.mats[m].aux1);
                        set_off(el.mats[m].aux2);
                    }
                } else {
                    el.contiguous    = false;
                    el.span_file_off = min_off;
                    uint32_t cursor  = 0u;
                    for (uint8_t m = 0; m < el.n_mats; ++m) {
                        auto pack_part = [&](PartRef & pr) {
                            if (pr.nbytes == 0u) return;
                            cursor = static_cast<uint32_t>(align_up_64(cursor));
                            pr.slot_off = cursor;
                            cursor += pr.nbytes;
                        };
                        pack_part(el.mats[m].main_part);
                        pack_part(el.mats[m].aux0);
                        pack_part(el.mats[m].aux1);
                        pack_part(el.mats[m].aux2);
                    }
                    el.span_bytes = cursor;
                }

                l_min_off  = std::min(l_min_off, min_off);
                l_max_end  = std::max(l_max_end, max_end);
                l_max_slot = std::max(l_max_slot, align_up_64(static_cast<size_t>(el.span_bytes) + 64u));
                tot_exp_bytes += static_cast<uint64_t>(el.span_bytes);
            }

            ly.slot_bytes = l_max_slot;
            // Strictly interior 4K page range for this layer's routed experts (never evicts Tier-0 boundary pages).
            ly.interior_lo = align_up_page(l_min_off);
            ly.interior_hi = align_down_page(l_max_end);
            sum_one_slot  += static_cast<uint64_t>(ly.slot_bytes);
            tot_exps      += E;
            max_E          = std::max(max_E, E);
            ++n_moe_l;
            last_moe = l;
        }

        if (n_moe_l == 0 || sum_one_slot == 0u || tot_exp_bytes == 0u) {
            return false;
        }

        // Strict safe RssAnon budget calculation
        const uint64_t override_mb = read_qpool_budget_mb_env();
        uint64_t budget_bytes = 0u;
        if (override_mb > 0u) {
            budget_bytes = std::min<uint64_t>(tot_exp_bytes, override_mb << 20);
            if (budget_bytes < sum_one_slot) budget_bytes = sum_one_slot;
        } else if (mem.is_ios) {
            // iOS: strictly respect os_proc_available_memory() minus core, KV, and 512 MiB Jetsam floor.
            const uint64_t reserve = cfg.core_bytes + cfg.kv_working_bytes + mem.safety_floor_bytes;
            const uint64_t headroom = (mem.safe_usable_bytes > reserve) ? (mem.safe_usable_bytes - reserve) : 0ULL;
            // Also verify live remaining Jetsam budget right now (after KV allocations).
            const uint64_t live_avail = read_quanta_pool_mem_info().safe_usable_bytes;
            const uint64_t live_reserve = cfg.core_bytes + mem.safety_floor_bytes;
            const uint64_t live_headroom = (live_avail > live_reserve) ? (live_avail - live_reserve) : 0ULL;
            const uint64_t safe_cap = (live_avail > 0u) ? std::min(headroom, live_headroom) : headroom;
            budget_bytes = std::min<uint64_t>(tot_exp_bytes, safe_cap);
            if (budget_bytes < sum_one_slot) {
                std::fprintf(stderr,
                    "[quanta-pool] skipped on iOS (ProcAvail=%.0f MiB, core=%.0f MiB, kv=%.0f MiB, floor=512 MiB)\n",
                    static_cast<double>(mem.safe_usable_bytes) / 1048576.0,
                    static_cast<double>(cfg.core_bytes) / 1048576.0,
                    static_cast<double>(cfg.kv_working_bytes) / 1048576.0);
                return false;
            }
        } else {
            // Linux / Android / Raspberry Pi 5 / macOS:
            // Android <=13 GB ZRAM guard: single-process RssAnon > ~4.5 GiB triggers aggressive
            // kswapd ZRAM swapping even with MemAvailable > 7 GiB. Cap <=13 GB Android
            // pools strictly to 26% of MemTotal (~2.85 GiB on 12 GB) so total RSS stays <=4.2 GiB.
#if defined(__ANDROID__)
            const uint64_t cap_pct    = (mem.total_bytes <= (13ULL << 30)) ? 28ULL : 44ULL;
            const uint64_t half_total = (mem.total_bytes > 0u) ? ((mem.total_bytes * cap_pct) / 100ULL) : tot_exp_bytes;
            const uint64_t extra_res  = (mem.total_bytes <= (13ULL << 30)) ? (1500ULL << 20) : mem.safety_floor_bytes;
            const uint64_t reserve    = cfg.core_bytes + cfg.kv_working_bytes + extra_res;
            const uint64_t eff_usable = std::max<uint64_t>(
                mem.safe_usable_bytes, (mem.total_bytes * 58ULL) / 100ULL);
#else
            const uint64_t half_total = (mem.total_bytes > 0u) ? (mem.total_bytes / 2ULL) : tot_exp_bytes;
            const uint64_t reserve    = cfg.core_bytes + cfg.kv_working_bytes + mem.safety_floor_bytes;
            const uint64_t eff_usable = mem.safe_usable_bytes;
#endif
            const uint64_t headroom   = (eff_usable > reserve) ? (eff_usable - reserve) : 0ULL;
            budget_bytes = std::min<uint64_t>(tot_exp_bytes, std::min<uint64_t>(half_total, headroom));
            const uint64_t min_floor  = std::min<uint64_t>(tot_exp_bytes, 256ULL << 20);
            if (budget_bytes < min_floor) budget_bytes = min_floor;
            if (budget_bytes < sum_one_slot) budget_bytes = sum_one_slot;
        }

        const int k_hot_global = std::clamp(static_cast<int>(budget_bytes / sum_one_slot), 1, max_E);

        // Compute total contiguous 64-byte aligned RssAnon pool size
        uint64_t actual_bytes = 0;
        int actual_slots = 0;
        for (auto & ly : layers) {
            if (ly.n_expert <= 0) continue;
            ly.k_hot = std::min(k_hot_global, ly.n_expert);
            ly.orig_k_hot = ly.k_hot;
            actual_bytes += static_cast<uint64_t>(ly.k_hot) * static_cast<uint64_t>(ly.slot_bytes);
            actual_slots += ly.k_hot;
        }

        void * raw_mem = nullptr;
        if (qc::qc_aligned_alloc(&raw_mem, 64, static_cast<size_t>(actual_bytes)) != 0 || !raw_mem) {
            std::fprintf(stderr,
                "[quanta-pool] WARNING: qc::qc_aligned_alloc(%.1f MiB) failed, falling back to mmap\n",
                static_cast<double>(actual_bytes) / 1048576.0);
            return false;
        }

        pool_mem_ = static_cast<uint8_t *>(raw_mem);
        uint8_t * cur = pool_mem_;
        for (auto & ly : layers) {
            if (ly.n_expert <= 0) continue;
            ly.base = cur;
            cur += static_cast<size_t>(ly.k_hot) * ly.slot_bytes;
            ly.used = 0;
            ly.decode_steps = 0;
            ly.slot_of_exp.assign(static_cast<size_t>(ly.n_expert), -1);
            ly.exp_of_slot.assign(static_cast<size_t>(ly.k_hot), -1);
            ly.score.assign(static_cast<size_t>(ly.n_expert), 0u);
        }

        // Prepare zero-pollution ::pread() file descriptor
        mmap_fd_   = cfg.fd;
        pread_fd_  = cfg.fd;
        direct_io_ = false;
#if defined(__APPLE__)
        if (!cfg.file_path.empty()) {
            const int nfd = ::open(cfg.file_path.c_str(), O_RDONLY);
            if (nfd >= 0) {
                (void)::fcntl(nfd, F_NOCACHE, 1);
                owned_pread_fd_ = nfd;
                pread_fd_ = nfd;
            }
        }
#elif (defined(__linux__) || defined(__ANDROID__)) && defined(O_DIRECT)
        if (!cfg.file_path.empty() && read_qpool_direct_env() == 1 && cfg.file_size >= 4096u) {
            const int dfd = ::open(cfg.file_path.c_str(), O_RDONLY | O_DIRECT);
            if (dfd >= 0) {
                void * probe = nullptr;
                bool dio_ok = false;
                if (qc::qc_aligned_alloc(&probe, 4096, 4096) == 0 && probe) {
                    const ssize_t pr = ::pread(dfd, probe, 4096, 0);
                    dio_ok = (pr == 4096);
                    qc::qc_aligned_free(probe);
                }
                if (dio_ok) {
                    owned_pread_fd_ = dfd;
                    pread_fd_       = dfd;
                    direct_io_      = true;
                } else {
                    ::close(dfd);
                }
            }
        }
#endif

        file_base_          = cfg.file_base;
        file_size_          = cfg.file_size;
        core_bytes_         = cfg.core_bytes;
        total_expert_bytes_ = tot_exp_bytes;
        pool_bytes_         = actual_bytes;
        total_slots_        = actual_slots;
        total_experts_      = tot_exps;
        n_moe_layers_       = n_moe_l;
        last_moe_layer_     = last_moe;
        tag_                = cfg.tag ? cfg.tag : "tarkh";
        layers_             = std::move(layers);
        active_             = true;

        // Evict any existing OS page-cache pages for routed expert byte ranges ONCE
        evict_all_routed_expert_pages();

        std::fprintf(stderr,
            "[quanta-pool] enabled: slots=%d/%d (%.1f MiB RssAnon, %d/layer, dio=%s) | MemTotal=%llu MiB %s=%llu MiB\n",
            total_slots_, total_experts_,
            static_cast<double>(pool_bytes_) / 1048576.0,
            k_hot_global,
            direct_io_ ? "on" : "off",
            static_cast<unsigned long long>(mem.total_bytes >> 20),
            mem.is_ios ? "ProcAvail" : "MemAvail",
            static_cast<unsigned long long>(mem.safe_usable_bytes >> 20));
        std::fflush(stderr);
        return true;
    }

    // Optional pre-seeding from a per-layer Zipf heat order array (e.g. hottest expert IDs first).
    // Sets descending Zipf priority scores across all top-k_hot experts (0 ms) and synchronously
    // pre-reads up to 16 super-hot experts/layer (~480 MiB, <0.6s on UFS 4.0) so boot stays instant.
    void preseed_hot_experts(const std::vector<std::vector<int>> & heat_order_per_layer,
                             ThreadPool * pool = nullptr) {
        if (!active_) return;
        struct SeedJob { int layer; int eid; uint8_t * dst; };
        std::vector<SeedJob> jobs;
        size_t n_priors = 0;
        const int n_l = std::min(static_cast<int>(layers_.size()),
                                 static_cast<int>(heat_order_per_layer.size()));
        for (int l = 0; l < n_l; ++l) {
            auto & ly = layers_[static_cast<size_t>(l)];
            if (ly.n_expert <= 0 || ly.k_hot <= 0) continue;
            const auto & ord = heat_order_per_layer[static_cast<size_t>(l)];
            const int n_prior = std::min(ly.k_hot, static_cast<int>(ord.size()));
            const int n_sync  = std::min(ly.k_hot - ly.used, std::min(16, n_prior));
            for (int i = 0; i < n_prior; ++i) {
                const int e = ord[static_cast<size_t>(i)];
                if (e < 0 || e >= ly.n_expert) continue;
                // Descending initial Zipf heat prior so hot experts stay protected from cold tail eviction.
                const uint32_t init_sc = static_cast<uint32_t>(std::max(2, 16 - (i * 14) / std::max(1, ly.k_hot)));
                ly.score[static_cast<size_t>(e)] = std::max(ly.score[static_cast<size_t>(e)], init_sc);
                ++n_priors;
                if (i < n_sync && ly.slot_of_exp[static_cast<size_t>(e)] < 0) {
                    const int slot = ly.used++;
                    ly.slot_of_exp[static_cast<size_t>(e)] = slot;
                    ly.exp_of_slot[static_cast<size_t>(slot)] = e;
                    jobs.push_back(SeedJob{ l, e, ly.base + static_cast<size_t>(slot) * ly.slot_bytes });
                }
            }
        }
        if (jobs.empty()) return;
        if (pool && pool->n_threads() > 1 && jobs.size() >= 2u) {
            std::atomic<int> io_err{0};
            {
                struct ActiveGuard {
                    ThreadPool * p;
                    explicit ActiveGuard(ThreadPool * tp) : p(tp) { p->begin_active(); }
                    ~ActiveGuard() { p->end_active(); }
                } guard(pool);
                pool->parallel_dynamic(static_cast<int>(jobs.size()), [&](int a0, int a1) {
                    for (int i = a0; i < a1; ++i) {
                        const auto & j = jobs[static_cast<size_t>(i)];
                        const int err = pread_expert_into_noexcept(j.layer, j.eid, j.dst);
                        if (err != 0) {
                            int expected = 0;
                            io_err.compare_exchange_strong(expected, err, std::memory_order_relaxed);
                        }
                    }
                });
            }
            const int err = io_err.load(std::memory_order_relaxed);
            if (err != 0) {
                throw std::runtime_error("QuantaExpertPool::preseed_hot_experts ::pread() failed (errno=" +
                                         std::to_string(err) + ")");
            }
        } else {
            for (const auto & j : jobs) {
                const int err = pread_expert_into_noexcept(j.layer, j.eid, j.dst);
                if (err != 0) {
                    throw std::runtime_error("QuantaExpertPool::preseed_hot_experts ::pread() failed (errno=" +
                                             std::to_string(err) + ")");
                }
            }
        }
        std::fprintf(stderr, "[quanta-pool] pre-seeded %zu hot experts + %zu Zipf priors\n", jobs.size(), n_priors);
    }

    // Check TarkhFile metadata JSON for an optional 2D Zipf heat order array (`zipf_heat_order` / `expert_heat_order`).
    bool try_preseed_from_tarkh_meta(const qc::tarkh::TarkhFile & file, ThreadPool * pool = nullptr) {
        if (!active_) return false;
        const auto & mj = file.meta_json();
        const qc::tarkh::JsonValue * arr = mj.find("zipf_heat_order");
        if (!arr) arr = mj.find("expert_heat_order");
        if (!arr || !arr->is_array() || arr->arr.empty()) return false;

        std::vector<std::vector<int>> heat(layers_.size());
        bool any = false;
        const size_t n_l = std::min(layers_.size(), arr->arr.size());
        for (size_t l = 0; l < n_l; ++l) {
            const auto & row = arr->arr[l];
            if (!row.is_array()) continue;
            heat[l].reserve(row.arr.size());
            for (const auto & v : row.arr) {
                if (v.is_int()) {
                    heat[l].push_back(static_cast<int>(v.ival));
                    any = true;
                }
            }
        }
        if (!any) return false;
        preseed_hot_experts(heat, pool);
        return true;
    }

    // Dynamically release anonymous RssAnon pages from the tail of each MoE layer's hot-expert
    // pool to make room for geometric KV cache growth (8K -> 16K -> 32K -> 64K -> 128K -> max_ctx)
    // with zero ZRAM swap. Safe to call between forward/prefill/decode calls (outside active MoE).
    uint64_t shrink_bytes(uint64_t release_bytes) noexcept {
        if (!active_ || release_bytes == 0u || n_moe_layers_ == 0) {
            return 0u;
        }
        uint64_t sum_one_slot = 0u;
        for (const auto & ly : layers_) {
            if (ly.n_expert > 0 && ly.k_hot > 16) {
                sum_one_slot += static_cast<uint64_t>(ly.slot_bytes);
            }
        }
        if (sum_one_slot == 0u) {
            return 0u;
        }
        const uint64_t drop_per_layer = (release_bytes + sum_one_slot - 1u) / sum_one_slot;
        const uintptr_t pg = static_cast<uintptr_t>(page_size_ > 0u ? page_size_ : 4096u);
        uint64_t released_bytes = 0u;

        for (auto & ly : layers_) {
            if (ly.n_expert <= 0 || ly.k_hot <= 0) continue;
            const int old_k_hot = ly.k_hot;
            const int min_hot = std::min(old_k_hot, 16);
            const int drop_i = static_cast<int>(std::min<uint64_t>(drop_per_layer, static_cast<uint64_t>(old_k_hot)));
            const int new_k_hot = std::max(min_hot, old_k_hot - drop_i);
            if (new_k_hot >= old_k_hot) continue;

            // Preserve highest-score experts inside [0 .. new_k_hot - 1] before reclaiming tail slots.
            for (int s = new_k_hot; s < old_k_hot; ++s) {
                const int32_t tail_e = ly.exp_of_slot[static_cast<size_t>(s)];
                if (tail_e < 0) continue;
                const uint32_t tail_sc = ly.score[static_cast<size_t>(tail_e)];

                int best_v = -1;
                uint32_t best_v_sc = std::numeric_limits<uint32_t>::max();
                for (int v = 0; v < new_k_hot; ++v) {
                    const int32_t head_e = ly.exp_of_slot[static_cast<size_t>(v)];
                    if (head_e < 0) {
                        best_v = v;
                        best_v_sc = 0u;
                        break;
                    }
                    const uint32_t head_sc = ly.score[static_cast<size_t>(head_e)];
                    if (head_sc < best_v_sc) {
                        best_v_sc = head_sc;
                        best_v = v;
                    }
                }

                if (best_v >= 0 && (ly.exp_of_slot[static_cast<size_t>(best_v)] < 0 || tail_sc > best_v_sc)) {
                    const int32_t old_head_e = ly.exp_of_slot[static_cast<size_t>(best_v)];
                    if (old_head_e >= 0) {
                        ly.slot_of_exp[static_cast<size_t>(old_head_e)] = -1;
                    }
                    std::memcpy(ly.base + static_cast<size_t>(best_v) * ly.slot_bytes,
                                ly.base + static_cast<size_t>(s) * ly.slot_bytes,
                                ly.slot_bytes);
                    ly.slot_of_exp[static_cast<size_t>(tail_e)] = best_v;
                    ly.exp_of_slot[static_cast<size_t>(best_v)] = tail_e;
                    ly.exp_of_slot[static_cast<size_t>(s)] = -1;
                } else {
                    ly.slot_of_exp[static_cast<size_t>(tail_e)] = -1;
                    ly.exp_of_slot[static_cast<size_t>(s)] = -1;
                }
            }

            ly.exp_of_slot.resize(static_cast<size_t>(new_k_hot));
            ly.used = std::min(ly.used, new_k_hot);

            // Reclaim strictly interior page-aligned tail range (never touches adjacent layer's live memory!).
            const uintptr_t raw_lo  = reinterpret_cast<uintptr_t>(ly.base + static_cast<size_t>(new_k_hot) * ly.slot_bytes);
            const uintptr_t raw_hi  = reinterpret_cast<uintptr_t>(ly.base + static_cast<size_t>(old_k_hot) * ly.slot_bytes);
            const uintptr_t orig_hi = reinterpret_cast<uintptr_t>(ly.base + static_cast<size_t>(ly.orig_k_hot) * ly.slot_bytes);
            const uintptr_t a0      = (raw_lo + pg - 1u) & ~(pg - 1u);
            const uintptr_t a1_lim  = orig_hi & ~(pg - 1u);
            const uintptr_t a1      = std::min(a1_lim, (raw_hi + pg - 1u) & ~(pg - 1u));
            if (a1 > a0) {
#if defined(__APPLE__) && defined(MADV_FREE)
                (void)::madvise(reinterpret_cast<void *>(a0), static_cast<size_t>(a1 - a0), MADV_FREE);
#else
                (void)::madvise(reinterpret_cast<void *>(a0), static_cast<size_t>(a1 - a0), MADV_DONTNEED);
#endif
            }

            const int dropped = old_k_hot - new_k_hot;
            const uint64_t layer_rel = static_cast<uint64_t>(dropped) * static_cast<uint64_t>(ly.slot_bytes);
            ly.k_hot = new_k_hot;
            total_slots_ -= dropped;
            pool_bytes_ = (pool_bytes_ >= layer_rel) ? (pool_bytes_ - layer_rel) : 0ULL;
            released_bytes += layer_rel;
        }

        if (released_bytes > 0u) {
            std::fprintf(stderr,
                "[quanta-pool] shrunk -%.1f MiB for KV growth (now %d/%d slots, %.1f MiB RssAnon)\n",
                static_cast<double>(released_bytes) / 1048576.0,
                total_slots_, total_experts_,
                static_cast<double>(pool_bytes_) / 1048576.0);
            std::fflush(stderr);
        }
        return released_bytes;
    }

    // ========================================================================
    // Phase 1 (Single-Threaded, Lock-Free): Classify active experts into HOT vs COLD
    // ========================================================================
    void plan_layer(int l, const int * eids, const int * counts_or_null,
                    int n_act, bool is_prefill, LayerPlan & plan) {
        auto & ly = layers_[static_cast<size_t>(l)];
        const int E = ly.n_expert;

        plan.layer = l;
        plan.is_prefill = is_prefill;
        plan.min_hot_score = 0;
        plan.n_cold_pread = 0;
        plan.n_promo_candidates = 0;
        plan.free_fill_indices.clear();
        plan.items.resize(static_cast<size_t>(n_act));
        plan.eid_to_plan.assign(static_cast<size_t>(E), -1);

        // LFU-Aging: halve all scores every 64 decode/verify steps so the pool adapts to topic/language shifts.
        if (!is_prefill) {
            if ((++ly.decode_steps & 63ULL) == 0ULL) {
                for (uint32_t & sc : ly.score) sc >>= 1;
            }
        }

        bool min_hot_computed = false;
        uint32_t min_hot = 0;
        auto get_min_hot_score = [&]() -> uint32_t {
            if (!min_hot_computed) {
                min_hot = std::numeric_limits<uint32_t>::max();
                for (int s = 0; s < ly.k_hot; ++s) {
                    const int32_t ve = ly.exp_of_slot[static_cast<size_t>(s)];
                    const uint32_t vs = (ve >= 0) ? ly.score[static_cast<size_t>(ve)] : 0u;
                    if (vs < min_hot) min_hot = vs;
                }
                if (min_hot == std::numeric_limits<uint32_t>::max()) min_hot = 0u;
                min_hot_computed = true;
                plan.min_hot_score = min_hot;
            }
            return min_hot;
        };

        const int max_promos = is_prefill ? 8 : 16;

        for (int i = 0; i < n_act; ++i) {
            const int e = eids[i];
            ResolvedExpert & item = plan.items[static_cast<size_t>(i)];
            item = {};
            item.eid = e;
            plan.eid_to_plan[static_cast<size_t>(e)] = i;

            // Update LFU-Aging heat score
            uint32_t add = 1u;
            if (is_prefill && counts_or_null) {
                const int cnt = counts_or_null[e];
                if (cnt >= 8) {
                    add = std::min<uint32_t>(4u, static_cast<uint32_t>(cnt / 8));
                }
            }
            uint32_t & sc = ly.score[static_cast<size_t>(e)];
            sc = std::min<uint32_t>(0x00FFFFFFu, sc + add);

            const int32_t slot = ly.slot_of_exp[static_cast<size_t>(e)];
            if (slot >= 0) {
                // HOT RAM HIT (0 syscalls, 0 page faults, 100% immune to kswapd)
                item.ptr         = ly.base + static_cast<size_t>(slot) * ly.slot_bytes;
                item.is_hot      = true;
                item.needs_pread = false;
                if (is_prefill) ++hot_hits_prefill_;
                else            ++hot_hits_decode_;
            } else {
                // COLD MISS
                if (is_prefill) ++cold_misses_prefill_;
                else            ++cold_misses_decode_;

                if (ly.used < ly.k_hot) {
                    // Free RssAnon slot available -> ::pread() writes DIRECTLY into permanent slot!
                    const int32_t ns = ly.used++;
                    ly.slot_of_exp[static_cast<size_t>(e)]  = ns;
                    ly.exp_of_slot[static_cast<size_t>(ns)] = e;
                    item.ptr          = ly.base + static_cast<size_t>(ns) * ly.slot_bytes;
                    item.is_hot       = false;
                    item.needs_pread  = true;
                    item.is_free_fill = true;
                    plan.free_fill_indices.push_back(i);
                } else {
                    // Pool FULL -> zero-pollution ::pread() cold bypass
                    const uint32_t mh = get_min_hot_score();
                    const bool promo_elig = is_prefill
                        ? (sc >= 2u * mh + 4u)
                        : (sc > mh);
                    if (promo_elig && plan.n_promo_candidates < max_promos) {
                        item.ptr         = ensure_promo_buf(plan.n_promo_candidates++, ly.slot_bytes);
                        item.is_hot      = false;
                        item.needs_pread = true;
                        item.want_promo  = true;
                    } else {
                        // Worker streams into its thread-local 1 MiB scratch buffer (ZERO hot evictions!)
                        item.ptr         = nullptr;
                        item.is_hot      = false;
                        item.needs_pread = true;
                        item.want_promo  = false;
                    }
                }
                ++plan.n_cold_pread;
            }
        }
    }

    // Parallel pre-fill for newly claimed empty RssAnon slots (used before Vulkan hybrid prefill
    // so GPU immediately sees newly filled slots as 100% RAM-resident HOT experts).
    void prefill_free_slots(LayerPlan & plan, ThreadPool * pool) const {
        if (plan.free_fill_indices.empty()) return;
        const int n_fill = static_cast<int>(plan.free_fill_indices.size());
        const int l = plan.layer;
        std::atomic<int> io_err{0};
        auto do_one = [&](int idx) noexcept {
            ResolvedExpert & item = plan.items[static_cast<size_t>(plan.free_fill_indices[static_cast<size_t>(idx)])];
            if (item.needs_pread && item.ptr) {
                const int err = pread_expert_into_noexcept(l, item.eid, item.ptr);
                if (err != 0) {
                    int expected = 0;
                    io_err.compare_exchange_strong(expected, err, std::memory_order_relaxed);
                    return;
                }
                item.needs_pread = false;
                item.is_hot = true;
            }
        };
        if (pool && pool->n_threads() > 1 && n_fill >= 2) {
            struct ActiveGuard {
                ThreadPool * p;
                explicit ActiveGuard(ThreadPool * tp) : p(tp) { p->begin_active(); }
                ~ActiveGuard() { p->end_active(); }
            } guard(pool);
            pool->parallel_dynamic(n_fill, [&](int a0, int a1) {
                for (int i = a0; i < a1; ++i) do_one(i);
            });
        } else {
            for (int i = 0; i < n_fill; ++i) do_one(i);
        }
        const int err = io_err.load(std::memory_order_relaxed);
        if (err != 0) {
            throw std::runtime_error("QuantaExpertPool::prefill_free_slots ::pread() failed (errno=" +
                                     std::to_string(err) + ")");
        }
        plan.n_cold_pread = std::max(0, plan.n_cold_pread - n_fill);
        plan.free_fill_indices.clear();
    }

    // ========================================================================
    // Phase 2 (Thread-Safe Worker Hot Path): Acquire Expert Bytes & Patch Views
    // ========================================================================
    const uint8_t * acquire_expert_bytes_noexcept(int l, const ResolvedExpert & item, int & err_out) const noexcept {
        err_out = 0;
        if (!item.needs_pread) {
            return item.ptr; // HOT RAM HIT: zero syscalls, zero page faults!
        }
        const size_t sb = layers_[static_cast<size_t>(l)].slot_bytes;
        uint8_t * dst = (item.ptr != nullptr) ? item.ptr : tls_scratch_buf_noexcept(sb);
        if (!dst) {
            err_out = ENOMEM;
            return nullptr;
        }
        const int err = pread_expert_into_noexcept(l, item.eid, dst);
        if (err != 0) {
            err_out = err;
            return nullptr;
        }
        return dst;
    }

    const uint8_t * acquire_expert_bytes(int l, const ResolvedExpert & item) const {
        int err = 0;
        const uint8_t * ptr = acquire_expert_bytes_noexcept(l, item, err);
        if (err != 0) {
            throw std::runtime_error("QuantaExpertPool::acquire_expert_bytes failed (errno=" +
                                     std::to_string(err) + ")");
        }
        return ptr;
    }

    inline void patch_tvq(int l, int eid, int mat_idx, const uint8_t * base,
                          qc::tarkh::TarkhVqMatrixView & view) const noexcept {
        const MatrixLayout & ml =
            layers_[static_cast<size_t>(l)].layouts[static_cast<size_t>(eid)].mats[mat_idx];
        view.packed   = base + ml.main_part.slot_off;
        view.codebook = reinterpret_cast<const int8_t *>(base + ml.aux0.slot_off);
        view.s_row    = reinterpret_cast<const uint16_t *>(base + ml.aux1.slot_off);
        if (ml.aux2.nbytes > 0u) {
            view.out_signs = reinterpret_cast<const uint32_t *>(base + ml.aux2.slot_off);
        }
    }

    inline void patch_hbcq(int l, int eid, int mat_idx, const uint8_t * base,
                           qc::tarkh::HbcqMatrixView & view) const noexcept {
        const MatrixLayout & ml =
            layers_[static_cast<size_t>(l)].layouts[static_cast<size_t>(eid)].mats[mat_idx];
        view.data = base + ml.main_part.slot_off;
        if (ml.aux0.nbytes > 0u) {
            view.row_kbits = base + ml.aux0.slot_off;
        }
        if (ml.aux1.nbytes > 0u) {
            view.row_off = reinterpret_cast<const uint64_t *>(base + ml.aux1.slot_off);
        }
    }

    inline void patch_linear(int l, int eid, int mat_idx, const uint8_t * base,
                             qc::tarkh::StorageKind kind,
                             qc::tarkh::TarkhVqMatrixView & tvq,
                             qc::tarkh::HbcqMatrixView & hbcq) const noexcept {
        if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            patch_tvq(l, eid, mat_idx, base, tvq);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            patch_hbcq(l, eid, mat_idx, base, hbcq);
        }
    }

    // ========================================================================
    // Phase 3 (Single-Threaded, Post-Compute): Zero-Extra-I/O Promotion via memcpy
    // ========================================================================
    void commit_promotions(const LayerPlan & plan) noexcept {
        if (plan.n_promo_candidates <= 0 || plan.layer < 0) return;
        auto & ly = layers_[static_cast<size_t>(plan.layer)];
        if (ly.k_hot <= 0) return;

        for (const ResolvedExpert & item : plan.items) {
            if (!item.want_promo || !item.ptr) continue;
            const int e = item.eid;
            if (e < 0 || e >= ly.n_expert || ly.slot_of_exp[static_cast<size_t>(e)] >= 0) continue;

            const uint32_t e_score = ly.score[static_cast<size_t>(e)];
            // Prefer evicting an inactive resident slot first; fall back to lowest-score active slot
            // (100% safe because Phase 2 compute has already completed!).
            int best_inact_slot = -1;
            uint32_t best_inact_sc = std::numeric_limits<uint32_t>::max();
            int best_any_slot = -1;
            uint32_t best_any_sc = std::numeric_limits<uint32_t>::max();

            for (int s = 0; s < ly.k_hot; ++s) {
                const int32_t ve = ly.exp_of_slot[static_cast<size_t>(s)];
                const uint32_t vs = (ve >= 0) ? ly.score[static_cast<size_t>(ve)] : 0u;
                if (vs < best_any_sc) {
                    best_any_sc = vs;
                    best_any_slot = s;
                }
                const bool ve_active = (ve >= 0 && plan.eid_to_plan[static_cast<size_t>(ve)] >= 0);
                if (!ve_active && vs < best_inact_sc) {
                    best_inact_sc = vs;
                    best_inact_slot = s;
                }
            }

            const auto qualifies = [&](uint32_t vsc) -> bool {
                return plan.is_prefill ? (e_score >= 2u * vsc + 4u) : (e_score > vsc);
            };

            int victim_slot = -1;
            if (best_inact_slot >= 0 && qualifies(best_inact_sc)) {
                victim_slot = best_inact_slot;
            } else if (best_any_slot >= 0 && qualifies(best_any_sc)) {
                victim_slot = best_any_slot;
            }
            if (victim_slot < 0) continue;

            const int32_t old_e = ly.exp_of_slot[static_cast<size_t>(victim_slot)];
            if (old_e >= 0) {
                ly.slot_of_exp[static_cast<size_t>(old_e)] = -1;
            }
            uint8_t * dst_slot = ly.base + static_cast<size_t>(victim_slot) * ly.slot_bytes;
            const uint32_t nbytes = ly.layouts[static_cast<size_t>(e)].span_bytes;
            std::memcpy(dst_slot, item.ptr, static_cast<size_t>(nbytes));
            if (static_cast<size_t>(nbytes) < ly.slot_bytes) {
                const size_t pad = std::min<size_t>(64u, ly.slot_bytes - static_cast<size_t>(nbytes));
                std::memset(dst_slot + nbytes, 0, pad);
            }
            ly.slot_of_exp[static_cast<size_t>(e)] = victim_slot;
            ly.exp_of_slot[static_cast<size_t>(victim_slot)] = e;
            ++promotions_;
        }
    }

    // ========================================================================
    // Telemetry
    // ========================================================================
    void on_decode_step_done() noexcept {
        if (!active_) return;
        if ((++telemetry_decode_steps_ & 63ULL) == 0ULL) {
            print_summary(/*force=*/false);
        }
    }

    void on_prefill_done() noexcept {
        if (!active_) return;
        print_summary(/*force=*/false);
    }

    void print_summary(bool force = false) noexcept {
        if (!active_) return;
        const uint64_t dec_tot = hot_hits_decode_ + cold_misses_decode_;
        const uint64_t pf_tot  = hot_hits_prefill_ + cold_misses_prefill_;
        const uint64_t tot_ops = dec_tot + pf_tot;
        if (!force && (tot_ops == 0u || tot_ops == last_printed_ops_)) return;
        last_printed_ops_ = tot_ops;

        const double dec_pct = (dec_tot > 0u)
            ? (100.0 * static_cast<double>(hot_hits_decode_) / static_cast<double>(dec_tot))
            : 0.0;
        const double pf_pct = (pf_tot > 0u)
            ? (100.0 * static_cast<double>(hot_hits_prefill_) / static_cast<double>(pf_tot))
            : 0.0;
        const double pread_mib =
            static_cast<double>(cold_pread_bytes_.load(std::memory_order_relaxed)) / 1048576.0;

        std::fprintf(stderr,
            "[quanta-pool] dec_hit=%.1f%% (%llu/%llu) | pf_hit=%.1f%% | promo=%llu | pread=%.1f MiB\n",
            dec_pct,
            static_cast<unsigned long long>(hot_hits_decode_),
            static_cast<unsigned long long>(dec_tot),
            pf_pct,
            static_cast<unsigned long long>(promotions_),
            pread_mib);
        std::fflush(stderr);
    }

private:
    struct AlignedBuf {
        uint8_t * ptr = nullptr;
        size_t    cap = 0;

        AlignedBuf() = default;
        ~AlignedBuf() { reset(); }
        AlignedBuf(const AlignedBuf &) = delete;
        AlignedBuf & operator=(const AlignedBuf &) = delete;
        AlignedBuf(AlignedBuf && o) noexcept : ptr(o.ptr), cap(o.cap) { o.ptr = nullptr; o.cap = 0; }
        AlignedBuf & operator=(AlignedBuf && o) noexcept {
            if (this != &o) {
                reset();
                ptr = o.ptr;
                cap = o.cap;
                o.ptr = nullptr;
                o.cap = 0;
            }
            return *this;
        }

        void reset() noexcept {
            if (ptr) {
                qc::qc_aligned_free(ptr);
                ptr = nullptr;
            }
            cap = 0;
        }

        uint8_t * ensure_noexcept(size_t need, size_t align = 64u) noexcept {
            if (need == 0u) return ptr;
            if (cap < need || (align > 64u && (reinterpret_cast<uintptr_t>(ptr) & (align - 1u)) != 0u)) {
                reset();
                const size_t mask = align - 1u;
                const size_t alloc_sz = (need + mask) & ~mask;
                void * p = nullptr;
                if (qc::qc_aligned_alloc(&p, align, alloc_sz) != 0 || !p) {
                    return nullptr;
                }
                ptr = static_cast<uint8_t *>(p);
                cap = alloc_sz;
            }
            return ptr;
        }

        uint8_t * ensure(size_t need, size_t align = 64u) {
            if (need == 0u) return ptr;
            uint8_t * p = ensure_noexcept(need, align);
            if (!p) throw std::bad_alloc();
            return p;
        }
    };

    struct LayerState {
        int                      n_expert    = 0;
        int                      k_hot       = 0;
        int                      orig_k_hot  = 0;
        int                      used        = 0;
        size_t                   slot_bytes  = 0;
        uint8_t *                base        = nullptr;
        uint64_t                 interior_lo = 0;
        uint64_t                 interior_hi = 0;
        uint64_t                 decode_steps = 0;
        std::vector<int32_t>     slot_of_exp;
        std::vector<int32_t>     exp_of_slot;
        std::vector<uint32_t>    score;
        std::vector<ExpertLayout> layouts;
    };

    static inline size_t align_up_64(size_t v) noexcept {
        return (v + 63u) & ~size_t(63u);
    }

    inline uint64_t align_up_page(uint64_t v) const noexcept {
        const uint64_t ps = static_cast<uint64_t>(page_size_);
        return (v + ps - 1u) & ~(ps - 1u);
    }

    inline uint64_t align_down_page(uint64_t v) const noexcept {
        const uint64_t ps = static_cast<uint64_t>(page_size_);
        return v & ~(ps - 1u);
    }

    static uint8_t * tls_scratch_buf_noexcept(size_t need) noexcept {
        static thread_local AlignedBuf tl_buf;
        return tl_buf.ensure_noexcept(need, 64u);
    }

    static uint8_t * tls_direct_buf_noexcept(size_t need) noexcept {
        static thread_local AlignedBuf tl_dio;
        return tl_dio.ensure_noexcept(need, 4096u);
    }

    int pread_bytes_noexcept(const LayerState & ly, uint8_t * dst, size_t nbytes, uint64_t file_off) const noexcept {
        if (nbytes == 0u) return 0;
        if (direct_io_) {
            const uint64_t a0 = file_off & ~4095ULL;
            const uint64_t lead = file_off - a0;
            const uint64_t req_end = file_off + static_cast<uint64_t>(nbytes);
            const uint64_t a1 = (req_end + 4095ULL) & ~4095ULL;
            const size_t aligned_len = static_cast<size_t>(a1 - a0);
            const bool zero_copy = (lead == 0u) && ((nbytes & 4095u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(dst) & 4095u) == 0u);
            uint8_t * rbuf = zero_copy ? dst : tls_direct_buf_noexcept(aligned_len);
            if (rbuf != nullptr) {
                size_t done = 0;
                bool ok = true;
                while (a0 + static_cast<uint64_t>(done) < req_end) {
                    const ssize_t r = ::pread(pread_fd_, rbuf + done, aligned_len - done,
                                              static_cast<off_t>(a0 + static_cast<uint64_t>(done)));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        ok = false;
                        break;
                    }
                    if (r == 0) {
                        ok = false;
                        break;
                    }
                    done += static_cast<size_t>(r);
                }
                if (ok) {
                    if (!zero_copy) {
                        std::memcpy(dst, rbuf + lead, nbytes);
                    }
                    return 0;
                }
            }
            // Fallback to buffered fd on unexpected EINVAL/alignment/alloc edge case
            const int err = pread_full_noexcept(mmap_fd_, dst, nbytes, file_off);
            if (err == 0) fadvise_dontneed_layer(ly, file_off, nbytes);
            return err;
        }
        const int err = pread_full_noexcept(pread_fd_, dst, nbytes, file_off);
        if (err == 0) fadvise_dontneed_layer(ly, file_off, nbytes);
        return err;
    }

    uint8_t * ensure_promo_buf(int idx, size_t need) {
        if (idx >= static_cast<int>(promo_scratch_.size())) {
            promo_scratch_.resize(static_cast<size_t>(idx + 1));
        }
        return promo_scratch_[static_cast<size_t>(idx)].ensure(need);
    }

    static int pread_full_noexcept(int fd, uint8_t * dst, size_t nbytes, uint64_t file_off) noexcept {
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t r = ::pread(fd, dst + done, nbytes - done,
                                      static_cast<off_t>(file_off + static_cast<uint64_t>(done)));
            if (r < 0) {
                if (errno == EINTR) continue;
                const int e = errno;
                return (e != 0) ? e : EIO;
            }
            if (r == 0) {
                return EIO;
            }
            done += static_cast<size_t>(r);
        }
        return 0;
    }

    inline void fadvise_dontneed_layer(const LayerState & ly, uint64_t file_off, size_t nbytes) const noexcept {
#if defined(__linux__) || defined(__ANDROID__)
        if (pread_fd_ < 0 || nbytes == 0u || ly.interior_hi <= ly.interior_lo) return;
        const uint64_t p0 = std::max(ly.interior_lo, align_down_page(file_off));
        const uint64_t p1 = std::min(ly.interior_hi, align_up_page(file_off + static_cast<uint64_t>(nbytes)));
        if (p1 > p0) {
            (void)::posix_fadvise(pread_fd_, static_cast<off_t>(p0),
                                  static_cast<off_t>(p1 - p0), POSIX_FADV_DONTNEED);
        }
#else
        (void)ly;
        (void)file_off;
        (void)nbytes;
#endif
    }

    int pread_expert_into_noexcept(int l, int eid, uint8_t * dst) const noexcept {
        const LayerState & ly = layers_[static_cast<size_t>(l)];
        const ExpertLayout & el = ly.layouts[static_cast<size_t>(eid)];
        if (el.contiguous) {
            const size_t nbytes = static_cast<size_t>(el.span_bytes);
            const int err = pread_bytes_noexcept(ly, dst, nbytes, el.span_file_off);
            if (err != 0) return err;
            if (nbytes < ly.slot_bytes) {
                const size_t pad = std::min<size_t>(64u, ly.slot_bytes - nbytes);
                std::memset(dst + nbytes, 0, pad);
            }
            cold_pread_bytes_.fetch_add(static_cast<uint64_t>(nbytes), std::memory_order_relaxed);
            return 0;
        } else {
            uint64_t tot = 0;
            for (uint8_t m = 0; m < el.n_mats; ++m) {
                auto read_part = [&](const PartRef & pr) -> int {
                    if (pr.nbytes == 0u) return 0;
                    const int err = pread_bytes_noexcept(ly, dst + pr.slot_off, static_cast<size_t>(pr.nbytes), pr.file_off);
                    if (err != 0) return err;
                    tot += static_cast<uint64_t>(pr.nbytes);
                    return 0;
                };
                int err = read_part(el.mats[m].main_part);
                if (err != 0) return err;
                err = read_part(el.mats[m].aux0);
                if (err != 0) return err;
                err = read_part(el.mats[m].aux1);
                if (err != 0) return err;
                err = read_part(el.mats[m].aux2);
                if (err != 0) return err;
            }
            if (static_cast<size_t>(el.span_bytes) < ly.slot_bytes) {
                const size_t pad = std::min<size_t>(64u, ly.slot_bytes - static_cast<size_t>(el.span_bytes));
                std::memset(dst + el.span_bytes, 0, pad);
            }
            cold_pread_bytes_.fetch_add(tot, std::memory_order_relaxed);
            return 0;
        }
    }

    void evict_all_routed_expert_pages() const noexcept {
        if (!file_base_ || file_size_ == 0u) return;
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(layers_.size());
        for (const auto & ly : layers_) {
            if (ly.n_expert > 0 && ly.interior_hi > ly.interior_lo) {
                spans.emplace_back(ly.interior_lo, ly.interior_hi);
            }
        }
        if (spans.empty()) return;
        std::sort(spans.begin(), spans.end());
        std::vector<std::pair<uint64_t, uint64_t>> merged;
        merged.reserve(spans.size());
        merged.push_back(spans[0]);
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].first <= merged.back().second) {
                if (spans[i].second > merged.back().second) merged.back().second = spans[i].second;
            } else {
                merged.push_back(spans[i]);
            }
        }
        for (const auto & sp : merged) {
            const uint64_t off = sp.first;
            const uint64_t len = sp.second - sp.first;
            if (len == 0u || off + len > file_size_) continue;
            void * addr = const_cast<uint8_t *>(file_base_ + off);
            (void)::madvise(addr, static_cast<size_t>(len), MADV_DONTNEED);
#if defined(__linux__) || defined(__ANDROID__)
            if (mmap_fd_ >= 0) {
                (void)::posix_fadvise(mmap_fd_, static_cast<off_t>(off),
                                      static_cast<off_t>(len), POSIX_FADV_DONTNEED);
            }
#endif
        }
    }

    bool                    active_             = false;
    bool                    direct_io_          = false;
    int                     mmap_fd_            = -1;
    int                     pread_fd_           = -1;
    int                     owned_pread_fd_     = -1;
    const uint8_t *         file_base_          = nullptr;
    size_t                  file_size_          = 0;
    size_t                  page_size_          = 4096;
    uint8_t *               pool_mem_           = nullptr;
    uint64_t                pool_bytes_         = 0;
    uint64_t                core_bytes_         = 0;
    uint64_t                total_expert_bytes_ = 0;
    int                     total_slots_        = 0;
    int                     total_experts_      = 0;
    int                     n_moe_layers_       = 0;
    int                     last_moe_layer_     = -1;
    std::string             tag_                = "tarkh";
    std::vector<LayerState> layers_;
    std::vector<AlignedBuf> promo_scratch_;

    // Telemetry counters (main-thread updated except atomic cold_pread_bytes_)
    uint64_t                      hot_hits_decode_        = 0;
    uint64_t                      cold_misses_decode_     = 0;
    uint64_t                      hot_hits_prefill_       = 0;
    uint64_t                      cold_misses_prefill_    = 0;
    uint64_t                      promotions_             = 0;
    mutable std::atomic<uint64_t> cold_pread_bytes_{0};
    uint64_t                      telemetry_decode_steps_ = 0;
    uint64_t                      last_printed_ops_       = 0;
};

} // namespace qc
