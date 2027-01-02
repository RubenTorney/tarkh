// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#include "batch_kernels.hpp"
#include "kernels.hpp"
#include "pool.hpp"
#include "tarkh_container.hpp"

#ifndef QC_HAS_VULKAN
#if (defined(__ANDROID__) || defined(__linux__)) && __has_include(<vulkan/vulkan.h>)
#define QC_HAS_VULKAN 1
#else
#define QC_HAS_VULKAN 0
#endif
#endif

#if QC_HAS_VULKAN
#include <vulkan/vulkan.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include "adreno_vk_spv.h"
#include "tarkh_vk_prefill_spv.h"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace qc {

inline std::string normalize_compute_mode(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "cpu" || s == "hybrid" || s == "auto") return s;
    return "auto";
}

// Single expert job descriptor for batched multi-expert async Vulkan MoE prefill.
// Supports both uniform H-BCQ (k in {1..4}) and mixed per-row H-BCQ (hbcq1p5 / hbcq2p5).
struct HbcqMoeJob {
    const qc::tarkh::HbcqMatrixView * w = nullptr;             // uniform H-BCQ (k=1..4) OR mixed H-BCQ (k_r in {1..4})
    const qc::tarkh::QuantInputA8 * const * xq_ptrs = nullptr; // m pointers to pre-quantized A8 inputs
    int m = 0;                                                 // number of routed tokens for this expert
    float * const * y_ptrs = nullptr;                          // m output row pointers (each length N)
};

// Single expert job descriptor for batched multi-expert async Vulkan DP4A TVQ MoE prefill.
// Supports TVQ2 / TVQ2p5 / TVQ3 / TVQ4 (uses contiguous A8 xq.q + xq.scale directly, zero deinterleave).
struct TvqMoeJob {
    const qc::tarkh::TarkhVqMatrixView * w = nullptr;          // TVQ2 / TVQ2p5 / TVQ3 / TVQ4 (rot_out <= 1)
    const qc::tarkh::QuantInputA8 * const * xq_ptrs = nullptr; // m pointers to pre-quantized A8 inputs
    int m = 0;                                                 // number of routed tokens for this expert
    float * const * y_ptrs = nullptr;                          // m output row pointers (each length N)
};

// Lightweight Linux/Android /proc/meminfo reader (MiB). Returns 0 on non-Linux hosts.
inline void read_host_meminfo_mib(int64_t & total_mib, int64_t & avail_mib) {
    total_mib = 0;
    avail_mib = 0;
#if defined(__linux__) || defined(__ANDROID__)
    if (std::FILE * f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        int64_t tot_kb = -1, av_kb = -1;
        while (std::fgets(line, sizeof(line), f)) {
            if (tot_kb < 0 && std::strncmp(line, "MemTotal:", 9) == 0) {
                tot_kb = std::strtoll(line + 9, nullptr, 10);
            } else if (av_kb < 0 && std::strncmp(line, "MemAvailable:", 13) == 0) {
                av_kb = std::strtoll(line + 13, nullptr, 10);
            }
            if (tot_kb >= 0 && av_kb >= 0) break;
        }
        std::fclose(f);
        if (tot_kb > 0) total_mib = tot_kb / 1024;
        if (av_kb > 0) avail_mib = av_kb / 1024;
    }
#endif
}

// Parse optional TARKH_PREFILL_CHUNK env override, clamped to [min_ch, max_ch]. Returns 0 if unset/invalid.
inline int read_tarkh_prefill_chunk_env(int min_ch = 64, int max_ch = 1024) {
    const char * s = std::getenv("TARKH_PREFILL_CHUNK");
    if (!s || s[0] == '\0') return 0;
    const int v = std::atoi(s);
    if (v <= 0) return 0;
    return std::clamp(v, min_ch, max_ch);
}

// Parse optional TARKH_VK_MOE_GPU_FRAC env override in [0.0, 1.0]. Returns true if explicitly set.
inline bool read_tarkh_vk_moe_frac_env(double & out_frac) {
    const char * s = std::getenv("TARKH_VK_MOE_GPU_FRAC");
    if (!s || s[0] == '\0') return false;
    out_frac = std::clamp(std::atof(s), 0.0, 1.0);
    return true;
}

// Parse optional TARKH_PREFILL_DROP_COLD env override:
//   0 = force OFF (disables auto drop), 1 = force ON, -1 = auto (default).
inline int read_tarkh_prefill_drop_cold_env() {
    const char * s = std::getenv("TARKH_PREFILL_DROP_COLD");
    if (!s || s[0] == '\0') return -1;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "off") == 0) return 0;
    return 1;
}

// Parse optional TARKH_ZIPF_PIN env override (default ON; "0"/"false"/"off" disables).
inline bool read_tarkh_zipf_pin_enabled() {
    const char * s = std::getenv("TARKH_ZIPF_PIN");
    if (!s || s[0] == '\0') return true;
    return !(std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "off") == 0);
}

enum class TarkhMoeArch {
    Qwen4_256E = 0,
    MiniCpm5_64E = 1,
    Inkling2_128E = 2,
};

// RAM-aware auto-tuner for batched Vulkan MoE split fraction.
// Always honors explicit TARKH_VK_MOE_GPU_FRAC override; with release_prefill_stage() freeing
// staging DMA-BUF right after prefill (zero decode RAM penalty!), Qwen4_256E enables auto 0.35
// when batch_b >= 256 && avg_m_e >= 8.0 (0.45 when RAM-resident & avg_m_e >= 16.0).
inline double resolve_tarkh_vk_moe_gpu_frac(TarkhMoeArch arch,
                                            uint64_t file_bytes,
                                            int64_t mem_avail_mib,
                                            int64_t mem_total_mib,
                                            double avg_m_e,
                                            bool env_overridden,
                                            double env_frac,
                                            int batch_b = 0,
                                            uint64_t kv_ram_bytes = 0) {
    if (env_overridden) return std::clamp(env_frac, 0.0, 1.0);
    const double avail_bytes = (mem_avail_mib > 0) ? (static_cast<double>(mem_avail_mib) * 1048576.0) : 0.0;
    const double fbytes = static_cast<double>(file_bytes) + static_cast<double>(kv_ram_bytes);
    if (arch == TarkhMoeArch::MiniCpm5_64E) {
        const bool fits_avail = (avail_bytes <= 0.0) || (fbytes <= avail_bytes * 0.90);
        const bool fits_10g_dev = (mem_total_mib >= 10000) && (fbytes <= 7.0 * 1073741824.0);
        return (fits_avail || fits_10g_dev) ? 0.55 : 0.0;
    }
    const bool is_spilling = (avail_bytes > 0.0) && (fbytes > avail_bytes * 0.85);
    if (arch == TarkhMoeArch::Qwen4_256E) {
        // Tarkh v2.5 (Spill-Safe Bounded-Staging Vulkan MoE Prefill):
        // Previously returned 0.0 whenever model + KV > 0.85 * avail_bytes, locking 12 GB phones
        // out of Adreno 750 prefill even when MFlashKV caps KV RAM and release_prefill_stage()
        // frees staging immediately after prefill! Allow a bounded 0.30 GPU split when MemAvail >= 2.2 GiB.
        if (is_spilling) {
            const bool safe_bounded_spill = (mem_avail_mib >= 2200) && (batch_b >= 256) && (avg_m_e >= 8.0);
            return safe_bounded_spill ? 0.30 : 0.0;
        }
        if (batch_b >= 256 && avg_m_e >= 8.0) {
            return (avg_m_e >= 16.0) ? 0.45 : 0.35;
        }
        return (avg_m_e >= 16.0) ? 0.45 : 0.0;
    }
    // Inkling2 (128E)
    if (is_spilling) return 0.0;
    return (avg_m_e >= 12.0) ? 0.45 : 0.0;
}

// Compute safe Vulkan batch wave size <= max_b_chunk that keeps X & Y staging buffers within limits.
inline uint32_t compute_tarkh_vk_b_chunk(uint32_t B, uint32_t N, uint32_t K,
                                         size_t x_elem_bytes,
                                         size_t max_x_stage, size_t max_y_stage,
                                         size_t ssbo_lim, uint32_t max_b_chunk) {
    if (B == 0u) return 1u;
    const size_t x_cap = std::min(max_x_stage, ssbo_lim);
    const size_t y_cap = std::min(max_y_stage, ssbo_lim);
    const size_t x_row = std::max<size_t>(1u, static_cast<size_t>(K) * x_elem_bytes);
    const size_t y_row = std::max<size_t>(1u, static_cast<size_t>(N) * sizeof(float));
    const size_t lim_x = (x_cap > 16u) ? ((x_cap - 16u) / x_row) : 1u;
    const size_t lim_y = y_cap / y_row;
    size_t ch = std::min<size_t>({ static_cast<size_t>(max_b_chunk), lim_x, lim_y });
    if (ch >= 64u) ch &= ~size_t(63u);
    if (ch == 0u) ch = 1u;
    return static_cast<uint32_t>(ch);
}

#if QC_HAS_VULKAN

// Zero-bloat Vulkan 1.1+ Compute Backend for Qualcomm Adreno 750 (dlopen("libvulkan.so")).
// Works natively in BOTH adb shell AND Android APKs with ZERO namespace restrictions!
class AdrenoVk {
public:
    using HbcqMoeJob = qc::HbcqMoeJob;
    using TvqMoeJob = qc::TvqMoeJob;

    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void * mapped = nullptr;
        size_t size = 0;
        bool non_coherent = false;
        uint64_t gen = 0;
    };

    AdrenoVk() = default;
    ~AdrenoVk() { shutdown(); }
    AdrenoVk(const AdrenoVk &) = delete;
    AdrenoVk & operator=(const AdrenoVk &) = delete;

    bool available() const { return ready_; }
    bool tarkh_ready() const { return ready_ && tarkh_ready_; }
    bool tarkh_dp4a_active() const { return ready_ && tarkh_ready_ && tarkh_dp4a_active_; }
    bool tarkh_tvq_active() const { return ready_ && tarkh_ready_ && tarkh_tvq_active_; }
    bool tarkh_a8_ready() const { return ready_ && tarkh_ready_ && tarkh_a8_ready_; }
    bool tarkh_moe_batch_ready() const { return ready_ && tarkh_ready_ && tarkh_a8_ready_ && !ds_moe_.empty(); }
    bool tarkh_tvq_moe_batch_ready() const { return ready_ && tarkh_ready_ && tarkh_tvq_active_ && !ds_moe_tvq_.empty(); }
    bool tarkh_fp16_active() const { return ready_ && tarkh_ready_ && tarkh_fp16_active_; }
    bool tarkh_host_zerocopy_active() const { return ready_ && ext_host_mem_active_; }
    double tarkh_moe_gpu_frac() const { return moe_gpu_frac_; }
    bool tarkh_moe_gpu_frac_overridden() const { return moe_gpu_frac_overridden_; }
    void set_tarkh_moe_gpu_frac(double f) {
        moe_gpu_frac_ = std::clamp(f, 0.0, 1.0);
        moe_gpu_frac_overridden_ = true;
    }
    size_t min_ssbo_align() const { return min_ssbo_align_; }
    static constexpr size_t max_moe_w_stage_bytes() { return kMaxWStageBytes; }
    static constexpr size_t max_moe_s_stage_bytes() { return kMaxMoeSStageBytes; }
    static constexpr size_t max_moe_x_stage_bytes() { return kMaxMoeXStageBytes; }
    static constexpr size_t max_moe_y_stage_bytes() { return kMaxMoeYStageBytes; }
    static constexpr uint32_t max_moe_batch_sets() { return kMaxMoeBatchSets; }

    static inline bool can_tvq_moe_job(const qc::tarkh::TarkhVqMatrixView & w) {
        if (!w.packed || !w.codebook || !w.s_row || w.N <= 0 || (w.N & 3) != 0 || w.K <= 0 || w.rot_out > 1) {
            return false;
        }
        if (qc::tarkh::tvq_is_4d(w.code)) return false;
        const size_t cidx = static_cast<size_t>(w.code);
        if (cidx >= 4u) return false;
        return (w.K % qc::tarkh::kTvqCodeSpecs[cidx].k_block) == 0;
    }

    static inline size_t tvq_moe_job_w_bytes(const qc::tarkh::TarkhVqMatrixView & w, size_t align = 256u) {
        if (!can_tvq_moe_job(w)) return 0u;
        align = std::max<size_t>(64u, align);
        const size_t wb = static_cast<size_t>(w.N / 4) * qc::tarkh::tvq_strip_bytes(w.code, w.K) + 16u;
        return ((wb + align - 1u) / align) * align;
    }

    static inline size_t tvq_moe_job_s_bytes(const qc::tarkh::TarkhVqMatrixView & w, size_t align = 256u) {
        if (!can_tvq_moe_job(w)) return 0u;
        align = std::max<size_t>(64u, align);
        const size_t sb = 128u + ((static_cast<size_t>(w.N) + 1u) / 2u) * 4u + 16u;
        return ((sb + align - 1u) / align) * align;
    }

    static inline bool can_hbcq_moe_job(const qc::tarkh::HbcqMatrixView & w) {
        if (!w.data || w.N <= 0 || w.K <= 0 || (w.K & 127) != 0 || w.group_size != 128 || w.rot_out > 1) {
            return false;
        }
        if (!w.is_mixed()) {
            const int kb = w.uniform_k();
            return kb >= 1 && kb <= 4;
        }
        return w.row_kbits != nullptr && w.row_off != nullptr;
    }

    static inline uint32_t hbcq_moe_job_sub_count(const qc::tarkh::HbcqMatrixView & w) {
        if (!can_hbcq_moe_job(w)) return 0u;
        if (!w.is_mixed()) return 1u;
        uint32_t mask = 0u;
        for (int r = 0; r < w.N; ++r) {
            const uint8_t k = w.row_kbits[r];
            if (k < 1u || k > 4u) return 0u;
            mask |= (1u << k);
        }
        uint32_t cnt = 0u;
        for (uint32_t k = 1u; k <= 4u; ++k) {
            if (mask & (1u << k)) ++cnt;
        }
        return cnt;
    }

    static inline size_t hbcq_moe_job_w_bytes(const qc::tarkh::HbcqMatrixView & w, size_t align = 256u) {
        if (!can_hbcq_moe_job(w)) return 0u;
        align = std::max<size_t>(64u, align);
        auto aup = [&](size_t v) -> size_t { return ((v + align - 1u) / align) * align; };
        if (!w.is_mixed()) {
            const size_t rb = qc::tarkh::hbcq_row_bytes(w.uniform_k(), w.K);
            return aup(static_cast<size_t>(w.N) * rb + 16u);
        }
        uint32_t cnt[5] = { 0u, 0u, 0u, 0u, 0u };
        for (int r = 0; r < w.N; ++r) {
            const uint8_t k = w.row_kbits[r];
            if (k < 1u || k > 4u) return 0u;
            ++cnt[k];
        }
        size_t tot = 0u;
        for (int k = 1; k <= 4; ++k) {
            if (cnt[k] > 0u) {
                tot += aup(static_cast<size_t>(cnt[k]) * qc::tarkh::hbcq_row_bytes(k, w.K) + 16u);
            }
        }
        return tot;
    }
    bool unified_uma() const { return ready_ && has_unified_mem(); }
    bool has_host_cached_uma() const {
        if (!ready_) return false;
        if (dev_type_ == VK_PHYSICAL_DEVICE_TYPE_CPU || dev_type_ == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) return false;
        const VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((mem_props_.memoryTypes[i].propertyFlags & want) == want) return true;
        }
        return false;
    }
    // Universal mobile GPU UMA prefill eligibility (Qualcomm Adreno, ARM Mali / Immortalis,
    // Samsung Xclipse, MediaTek Dimensity): allows both coherent+cached UMA (Adreno KGSL) AND
    // non-coherent / uncached integrated UMA (Mali/Xclipse, whose staging buffers already call
    // flush_uma/invalidate_uma + explicit compute memory barriers) ONLY when the runtime <0.5 ms
    // Plain8 + TVQ2-DP4A numerical canary passes!
    static bool is_xclipse_gpu(uint32_t vendor_id, const std::string & dev_name,
                               bool is_integrated, bool is_android) {
        if (vendor_id == 0x144Du) return true;
        std::string ln;
        ln.reserve(dev_name.size());
        for (unsigned char c : dev_name) {
            ln.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : static_cast<char>(c));
        }
        if (ln.find("xclipse") != std::string::npos) return true;
        if (is_android && vendor_id == 0x1002u && is_integrated) return true;
        return false;
    }
    static bool is_mali_or_xclipse_gpu(uint32_t vendor_id, const std::string & dev_name,
                                       bool is_integrated, bool is_android) {
        return vendor_id == 0x13B5u || is_xclipse_gpu(vendor_id, dev_name, is_integrated, is_android);
    }
    bool has_mobile_uma_prefill() const {
        if (!ready_ || !tarkh_ready_) return false;
        if (has_host_cached_uma() && !is_mali_or_xclipse()) return true;
        if (dev_type_ != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return false;
        if (!mobile_uma_canary_ok_) return false;
        return has_unified_mem();
    }
    uint32_t vendor_id() const { return vendor_id_; }
    bool mobile_uma_canary_ok() const { return mobile_uma_canary_ok_; }
    bool is_xclipse() const {
#if defined(__ANDROID__)
        constexpr bool kIsAndroid = true;
#else
        constexpr bool kIsAndroid = false;
#endif
        return is_xclipse_gpu(vendor_id_, dev_name_,
                              dev_type_ == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, kIsAndroid);
    }
    bool is_mali_or_xclipse() const {
        return vendor_id_ == 0x13B5u || is_xclipse();
    }
    // Public numerical self-test entrypoint (used by unit tests & --doctor):
    // validates both Plain8 offset-128 AND TVQ2 DP4A pipelines against exact CPU references.
    bool run_mobile_prefill_self_test(double * out_p8_err = nullptr, double * out_tvq_err = nullptr) {
        if (!ready_ || !tarkh_ready_) return false;
        std::lock_guard<std::mutex> lk(tarkh_mu_);
        return verify_mobile_uma_canary(out_p8_err, out_tvq_err, /*disable_tvq_on_fail=*/false);
    }
    const std::string & device_name() const { return dev_name_; }

    // Allocate zero-copy UMA buffer preferring HOST_CACHED for read-only weights so CPU B=1 decode
    // keeps 100% L1/L2 caching (zero penalty vs CPU-only!) while Adreno 750 reads the exact same memory!
    bool alloc_uma(size_t sz, Buf & out, bool prefer_cached = true) {
        if (!ready_) return false;
        if (!alloc_buf(sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, out, prefer_cached)) return false;
        register_uma_span(out);
        return true;
    }
    // Strict HOST_CACHED + HOST_COHERENT + DEVICE_LOCAL UMA allocation ONLY (never silently drops to uncached!).
    // On Android Adreno KGSL, this allocates physically non-swappable DRAM (0 kB VmSwap, +12-18% CPU NEON BW!).
    bool alloc_uma_cached_only(size_t sz, Buf & out) {
        if (!ready_ || !has_host_cached_uma() || sz == 0) return false;
        out = {};
        VkBufferCreateInfo bci { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr };
        if (vkCreateBuffer_(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr {};
        vkGetBufferMemoryRequirements_(dev_, out.buf, &mr);
        const VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const uint32_t mt = find_mem_type(mr.memoryTypeBits, want);
        if (mt == UINT32_MAX) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }
        VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt };
        if (vkAllocateMemory_(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }
        if (vkBindBufferMemory_(dev_, out.buf, out.mem, 0) != VK_SUCCESS ||
            vkMapMemory_(dev_, out.mem, 0, sz, 0, &out.mapped) != VK_SUCCESS || !out.mapped) {
            free_buf(out);
            return false;
        }
        out.size = sz;
        out.non_coherent = false;
        out.gen = ++buf_gen_;
        register_uma_span(out);
        return true;
    }
    void flush_uma(const Buf & b) {
        if (!ready_ || !b.mem || !b.non_coherent || !vkFlushMappedMemoryRanges_) return;
        VkMappedMemoryRange mr { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, 0, VK_WHOLE_SIZE };
        vkFlushMappedMemoryRanges_(dev_, 1, &mr);
    }
    void free_uma(Buf & b) { if (ready_) free_buf(b); }

    // Release Vulkan prefill DMA-BUF staging buffers immediately after prefill ends (~96 MiB pinned RAM)
    // while keeping compiled compute pipelines and descriptor pools warm for the next prompt.
    void release_prefill_stage() {
        std::lock_guard<std::mutex> lk(tarkh_mu_);
        release_prefill_stage_locked();
    }

    // Asynchronous submit: launches Adreno 750 Vulkan PackedQ4_0 GEMM immediately and returns WITHOUT waiting
    // so the 6 CPU cores can compute other projections or the remaining rows of the same matrix SIMULTANEOUSLY!
    bool gemm_packed_q4_submit(const Buf & w_uma, uint32_t M, uint32_t K,
                               const float * const * xs, int B) {
        if (!ready_ || !w_uma.buf || B <= 0 || B > 256 || M == 0 || (M & 3u) != 0) return false;
        const size_t x_need = size_t(B) * K * sizeof(float);
        const size_t y_need = size_t(B) * M * sizeof(float);
        if (scratch_x_.size < x_need) {
            free_buf(scratch_x_);
            if (!alloc_buf(std::max(x_need, size_t(64 * 3072 * 4)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, scratch_x_, /*prefer_cached=*/true)) return false;
        }
        if (scratch_y_.size < y_need) {
            free_buf(scratch_y_);
            if (!alloc_buf(std::max(y_need, size_t(64 * 3072 * 4)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, scratch_y_, /*prefer_cached=*/false)) return false;
        }
        auto * xm = static_cast<float *>(scratch_x_.mapped);
        for (int b = 0; b < B; ++b) std::memcpy(xm + size_t(b) * K, xs[b], size_t(K) * sizeof(float));
        if (scratch_x_.non_coherent) flush_uma(scratch_x_);

        bind_bufs(ds_gemm_, {w_uma.buf, scratch_x_.buf, scratch_y_.buf});
        VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
        vkResetCommandBuffer_(cmd_, 0);
        vkBeginCommandBuffer_(cmd_, &bi);
        emit_host_to_compute_barrier();
        vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemm_);
        vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_gemm_, 0, 1, &ds_gemm_, 0, nullptr);
        uint32_t pc[3] = { M, K / 32u, static_cast<uint32_t>(B) };
        vkCmdPushConstants_(cmd_, layout_gemm_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
        vkCmdDispatch_(cmd_, ((M / 4u) + 63u) / 64u, (static_cast<uint32_t>(B) + 3u) / 4u, 1u);
        emit_compute_to_host_barrier();
        vkEndCommandBuffer_(cmd_);
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
        vkQueueSubmit_(queue_, 1, &si, VK_NULL_HANDLE);
        return true;
    }

    void gemm_packed_q4_wait(uint32_t M, int B, float * const * ys) {
        if (!ready_) return;
        vkQueueWaitIdle_(queue_);
        if (scratch_y_.non_coherent) invalidate_uma(scratch_y_);
        const auto * ym = static_cast<const float *>(scratch_y_.mapped);
        for (int b = 0; b < B; ++b) std::memcpy(ys[b], ym + size_t(b) * M, size_t(M) * sizeof(float));
    }

    // Synchronous convenience wrapper (used by calibrate/benchmarks)
    bool gemm_packed_q4(const Buf & w_uma, uint32_t M, uint32_t K,
                        const float * const * xs, int B, float * const * ys) {
        if (!gemm_packed_q4_submit(w_uma, M, K, xs, B)) return false;
        gemm_packed_q4_wait(M, B, ys);
        return true;
    }

    // ========================================================================
    // Tarkh v2.0.0 Portable Vulkan 1.1 Phase-Split Prefill GEMM (Zero Weight Duplication!)
    // Reusable HOST_CACHED UMA staging buffer (grows up to 48 MiB, automatic row-tiled
    // streaming for larger matrices) + automatic FP16 (f16vec4) / FP32 shader selection.
    // ========================================================================
    bool gemm_tarkh_plain8(const uint8_t * u8, const uint16_t * s_f16,
                           uint32_t N, uint32_t K,
                           const float * X_rowmajor, uint32_t B,
                           float * Y_rowmajor, ThreadPool * pool = nullptr) {
        if (!X_rowmajor || !Y_rowmajor) return false;
        return gemm_tarkh_plain8_impl(
            u8, s_f16, N, K, B, pool,
            [&](float * dst, uint32_t b0, uint32_t nb) {
                std::memcpy(dst, X_rowmajor + size_t(b0) * K, size_t(nb) * K * sizeof(float));
            },
            [&](const float * src, uint32_t b0, uint32_t nb, uint32_t r0, uint32_t nr) {
                if (r0 == 0u && nr == N) {
                    std::memcpy(Y_rowmajor + size_t(b0) * N, src, size_t(nb) * N * sizeof(float));
                } else {
                    for (uint32_t b = 0; b < nb; ++b) {
                        std::memcpy(Y_rowmajor + size_t(b0 + b) * N + r0,
                                    src + size_t(b) * nr, size_t(nr) * sizeof(float));
                    }
                }
            });
    }

    bool gemm_tarkh_plain8(const uint8_t * u8, const uint16_t * s_f16,
                           uint32_t N, uint32_t K,
                           const float * const * xs, uint32_t B,
                           float * const * ys, ThreadPool * pool = nullptr) {
        if (!xs || !ys) return false;
        return gemm_tarkh_plain8_impl(
            u8, s_f16, N, K, B, pool,
            [&](float * dst, uint32_t b0, uint32_t nb) {
                for (uint32_t b = 0; b < nb; ++b) {
                    std::memcpy(dst + size_t(b) * K, xs[b0 + b], size_t(K) * sizeof(float));
                }
            },
            [&](const float * src, uint32_t b0, uint32_t nb, uint32_t r0, uint32_t nr) {
                for (uint32_t b = 0; b < nb; ++b) {
                    std::memcpy(ys[b0 + b] + r0, src + size_t(b) * nr, size_t(nr) * sizeof(float));
                }
            });
    }

    bool gemm_tarkh_plain8(const uint8_t * u8, const uint16_t * s_f16,
                           uint32_t N, uint32_t K,
                           const float * X_rowmajor, uint32_t B,
                           float * const * ys, ThreadPool * pool = nullptr) {
        if (!X_rowmajor || !ys) return false;
        return gemm_tarkh_plain8_impl(
            u8, s_f16, N, K, B, pool,
            [&](float * dst, uint32_t b0, uint32_t nb) {
                std::memcpy(dst, X_rowmajor + size_t(b0) * K, size_t(nb) * K * sizeof(float));
            },
            [&](const float * src, uint32_t b0, uint32_t nb, uint32_t r0, uint32_t nr) {
                for (uint32_t b = 0; b < nb; ++b) {
                    std::memcpy(ys[b0 + b] + r0, src + size_t(b) * nr, size_t(nr) * sizeof(float));
                }
            });
    }

    bool gemm_tarkh_hbcq(const uint8_t * raw, uint32_t kbits,
                         uint32_t N, uint32_t K,
                         const float * X_rot_rowmajor, uint32_t B,
                         float * Y_rowmajor, ThreadPool * pool = nullptr) {
        if (!X_rot_rowmajor || !Y_rowmajor) return false;
        return gemm_tarkh_hbcq_impl(
            raw, kbits, N, K, B, pool,
            [&](float * dst, uint32_t b0, uint32_t nb) {
                std::memcpy(dst, X_rot_rowmajor + size_t(b0) * K, size_t(nb) * K * sizeof(float));
            },
            [&](const float * src, uint32_t b0, uint32_t nb, uint32_t r0, uint32_t nr) {
                if (r0 == 0u && nr == N) {
                    std::memcpy(Y_rowmajor + size_t(b0) * N, src, size_t(nb) * N * sizeof(float));
                } else {
                    for (uint32_t b = 0; b < nb; ++b) {
                        std::memcpy(Y_rowmajor + size_t(b0 + b) * N + r0,
                                    src + size_t(b) * nr, size_t(nr) * sizeof(float));
                    }
                }
            });
    }

    bool gemm_tarkh_hbcq(const uint8_t * raw, uint32_t kbits,
                         uint32_t N, uint32_t K,
                         const float * const * xs_rot, uint32_t B,
                         float * const * ys, ThreadPool * pool = nullptr) {
        if (!xs_rot || !ys) return false;
        return gemm_tarkh_hbcq_impl(
            raw, kbits, N, K, B, pool,
            [&](float * dst, uint32_t b0, uint32_t nb) {
                for (uint32_t b = 0; b < nb; ++b) {
                    std::memcpy(dst + size_t(b) * K, xs_rot[b0 + b], size_t(K) * sizeof(float));
                }
            },
            [&](const float * src, uint32_t b0, uint32_t nb, uint32_t r0, uint32_t nr) {
                for (uint32_t b = 0; b < nb; ++b) {
                    std::memcpy(ys[b0 + b] + r0, src + size_t(b) * nr, size_t(nr) * sizeof(float));
                }
            });
    }

    bool gemm_tarkh_hbcq(const uint8_t * raw, uint32_t kbits,
                         uint32_t N, uint32_t K,
                         const float * X_rot_rowmajor, uint32_t B,
                         float * const * ys, ThreadPool * pool = nullptr) {
        if (!X_rot_rowmajor || !ys) return false;
        return gemm_tarkh_hbcq_impl(
            raw, kbits, N, K, B, pool,
            [&](float * dst, uint32_t b0, uint32_t nb) {
                std::memcpy(dst, X_rot_rowmajor + size_t(b0) * K, size_t(nb) * K * sizeof(float));
            },
            [&](const float * src, uint32_t b0, uint32_t nb, uint32_t r0, uint32_t nr) {
                for (uint32_t b = 0; b < nb; ++b) {
                    std::memcpy(ys[b0 + b] + r0, src + size_t(b) * nr, size_t(nr) * sizeof(float));
                }
            });
    }

    // ========================================================================
    // Tarkh v2.0.0 TRUE ASYNC SPLIT-N CPU+GPU Heterogeneous Co-Execution!
    // Consumes ALREADY-QUANTIZED QuantInputA8 (int8 xq + float sx: 4x smaller
    // upload, ZERO redundant rotation!), launches GPU rows [0..N_gpu) via
    // non-blocking vkQueueSubmit + VkFence, IMMEDIATELY executes CPU I8MM/SDOT
    // rows [N_gpu..N) across ALL CPU threads simultaneously, then joins fence!
    // Exact 0-ULP / <1e-5 parity between GPU and CPU halves!
    // ========================================================================
    template <typename CpuTailFn>
    bool gemm_tarkh_plain8_a8_hybrid(const uint8_t * u8, const uint16_t * s_f16,
                                     uint32_t N, uint32_t K,
                                     const int8_t * const * xq_ptrs, const float * sx_arr,
                                     uint32_t B, float * const * ys, ThreadPool * pool,
                                     CpuTailFn && cpu_tail_fn) {
        if (!tarkh_dp4a_active() || !u8 || !s_f16 || !xq_ptrs || !sx_arr || !ys) return false;
        if (N < 512u || K == 0u || (K & 31u) != 0u || B < 48u) return false;
        if (static_cast<size_t>(N) * static_cast<size_t>(K) < 2097152u) return false;

        int gpu_pct = is_mali_or_xclipse()
            ? ((B >= 64u) ? 45 : 35)
            : ((B >= 64u) ? 60 : 50);
        if (gpu_pct_override_ >= 0) gpu_pct = gpu_pct_override_;
        if (gpu_pct <= 0) return false;

        const size_t row_bytes = static_cast<size_t>(K);
        const uint32_t max_stage_rows = std::max<uint32_t>(
            64u, static_cast<uint32_t>((kMaxWStageBytes / row_bytes) & ~size_t(63u)));
        uint32_t n_gpu = (gpu_pct >= 100)
            ? std::min(N, max_stage_rows)
            : std::min(max_stage_rows, ((N * static_cast<uint32_t>(gpu_pct) / 100u) + 32u) & ~63u);
        if (n_gpu < 64u) return false;
        if (n_gpu > N) n_gpu = N;

        std::unique_lock<std::mutex> lk(tarkh_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;
        const size_t ssbo_lim = (max_ssbo_range_ > 0u) ? max_ssbo_range_ : (128ULL * 1024 * 1024);
        const uint32_t b_chunk = compute_tarkh_vk_b_chunk(B, n_gpu, K, sizeof(int8_t),
                                                          kMaxMoeXStageBytes, kMaxMoeYStageBytes,
                                                          ssbo_lim, kMaxBChunk);
        const uint32_t b_cap = std::min(B, b_chunk);
        const size_t w_copy = static_cast<size_t>(n_gpu) * row_bytes;
        const size_t w_need = w_copy + 16u;
        const size_t s_need = ((static_cast<size_t>(n_gpu) + 1u) / 2u) * 4u + 16u;
        const size_t x_need = static_cast<size_t>(b_cap) * static_cast<size_t>(K) + 16u;
        const size_t sx_need = static_cast<size_t>(b_cap) * sizeof(float);
        const size_t y_need = static_cast<size_t>(b_cap) * static_cast<size_t>(n_gpu) * sizeof(float);

        VkBuffer zc_w_buf = VK_NULL_HANDLE;
        size_t zc_w_off = 0u, zc_w_range = 0u;
        HostImportGuard host_w_guard;
        if (!lookup_owned_uma_buf(u8, w_copy, 16u, ssbo_lim, zc_w_buf, zc_w_off, zc_w_range)) {
            if (try_import_host_ro(u8, w_copy, 16u, ssbo_lim, host_w_guard)) {
                zc_w_buf = host_w_guard.buf;
                zc_w_off = host_w_guard.offset;
                zc_w_range = host_w_guard.range;
            }
        }
        const bool use_zc_w = (zc_w_buf != VK_NULL_HANDLE);

        if ((!use_zc_w && !ensure_stage(w_stage_, w_need, 24ULL * 1024 * 1024)) ||
            !ensure_stage(s_stage_, s_need, 64ULL * 1024) ||
            !ensure_stage(x_stage_, x_need, 1ULL * 1024 * 1024) ||
            !ensure_stage(sx_stage_, sx_need, 4ULL * 1024) ||
            !ensure_stage(y_stage_, y_need, 4ULL * 1024 * 1024)) {
            return false;
        }
        if (use_zc_w) {
            const VkDescriptorBufferInfo infos[5] = {
                { zc_w_buf, zc_w_off, zc_w_range },
                { s_stage_.buf, 0u, VK_WHOLE_SIZE },
                { x_stage_.buf, 0u, VK_WHOLE_SIZE },
                { sx_stage_.buf, 0u, VK_WHOLE_SIZE },
                { y_stage_.buf, 0u, VK_WHOLE_SIZE }
            };
            bind_buf_infos(ds_tarkh_plain8_dp4a_, infos, 5u);
            bound_p8_dp4a_gen_[0] = 0u;
            bound_p8_dp4a_gen_[1] = s_stage_.gen;
            bound_p8_dp4a_gen_[2] = x_stage_.gen;
            bound_p8_dp4a_gen_[3] = sx_stage_.gen;
            bound_p8_dp4a_gen_[4] = y_stage_.gen;
        } else {
            ensure_bound_p8_dp4a();
            copy_bytes_fast(w_stage_.mapped, u8, w_copy, pool);
            std::memset(static_cast<uint8_t *>(w_stage_.mapped) + w_copy, 0, 16u);
            if (w_stage_.non_coherent) flush_uma(w_stage_);
        }
        std::memcpy(s_stage_.mapped, s_f16, static_cast<size_t>(n_gpu) * sizeof(uint16_t));
        if (n_gpu & 1u) {
            uint16_t z = 0;
            std::memcpy(static_cast<uint8_t *>(s_stage_.mapped) + static_cast<size_t>(n_gpu) * 2u, &z, 2);
        }
        if (s_stage_.non_coherent) flush_uma(s_stage_);

        bool cpu_done = (n_gpu >= N);
        for (uint32_t b0 = 0; b0 < B; b0 += b_chunk) {
            const uint32_t nb = std::min(b_chunk, B - b0);
            auto * xm = static_cast<int8_t *>(x_stage_.mapped);
            auto * sxm = static_cast<float *>(sx_stage_.mapped);
            for (uint32_t b = 0; b < nb; ++b) {
                std::memcpy(xm + static_cast<size_t>(b) * K, xq_ptrs[b0 + b], static_cast<size_t>(K));
                sxm[b] = sx_arr[b0 + b];
            }
            if (x_stage_.non_coherent) flush_uma(x_stage_);
            if (sx_stage_.non_coherent) flush_uma(sx_stage_);

            const uint32_t pc[4] = { n_gpu, K, nb, 0u };
            if (!dispatch_tarkh_async(pipe_tarkh_plain8_dp4a_, layout_tarkh_plain8_dp4a_, ds_tarkh_plain8_dp4a_,
                                      pc, 16u, (n_gpu + 63u) / 64u, (nb + 63u) / 64u)) {
                return false;
            }
            if (!cpu_done) {
                cpu_tail_fn(static_cast<int>(n_gpu), static_cast<int>(N));
                cpu_done = true;
            }
            if (!wait_tarkh_async()) {
                if (host_w_guard.active() && vkQueueWaitIdle_ && queue_) vkQueueWaitIdle_(queue_);
                return false;
            }
            if (y_stage_.non_coherent) invalidate_uma(y_stage_);
            const auto * ym = static_cast<const float *>(y_stage_.mapped);
            for (uint32_t b = 0; b < nb; ++b) {
                std::memcpy(ys[b0 + b], ym + static_cast<size_t>(b) * n_gpu, static_cast<size_t>(n_gpu) * sizeof(float));
            }
        }
        return true;
    }

    template <typename CpuTailFn>
    bool gemm_tarkh_hbcq_a8_hybrid(const uint8_t * raw, uint32_t kbits,
                                   uint32_t N, uint32_t K,
                                   const int8_t * const * xq_ptrs, const float * sx_arr,
                                   uint32_t B, float * const * ys, ThreadPool * pool,
                                   CpuTailFn && cpu_tail_fn) {
        if (!tarkh_a8_ready() || !raw || !xq_ptrs || !sx_arr || !ys) return false;
        if (kbits < 1u || kbits > 4u || N < 512u || K == 0u || (K & 127u) != 0u || B < 32u) return false;
        if (static_cast<size_t>(N) * static_cast<size_t>(K) < 2097152u) return false;

        // Dispatch policy verified on real S24 Ultra (Adreno 750 + Cortex-X4 I8MM):
        //  - kbits <= 2 & B > 32 & DP4A: uvec4 DP4A (750 GF/s k=1, 460 GF/s k=2, rel=3e-7!)
        //  - kbits >= 3 or !DP4A or B <= 32: 1-pass outer-product FP32 on compact A8 (404 GF/s k=4, rel=2.3e-6!)
        const bool use_dp4a = (kbits <= 2u) && tarkh_dp4a_active_ && (B > 32u);
        const bool use_32x32 = !use_dp4a && (B <= 32u);

        const bool mali_xclipse = is_mali_or_xclipse();
        int gpu_pct = mali_xclipse ? 45 : 60;
        if (B < 64u) {
            gpu_pct = mali_xclipse ? 35 : ((kbits <= 2u) ? 50 : 55);
        } else {
            gpu_pct = mali_xclipse ? 45 : 60;
        }
        if (gpu_pct_override_ >= 0) gpu_pct = gpu_pct_override_;
        if (gpu_pct <= 0) return false;

        const size_t n_g = static_cast<size_t>(K >> 7u);
        const size_t row_bytes = static_cast<size_t>(2u * (1u + kbits)) + n_g * static_cast<size_t>(1u + 17u * kbits);
        const uint32_t max_stage_rows = std::max<uint32_t>(
            64u, static_cast<uint32_t>(((kMaxWStageBytes - 64u) / row_bytes) & ~size_t(63u)));
        uint32_t n_gpu = (gpu_pct >= 100)
            ? std::min(N, max_stage_rows)
            : std::min(max_stage_rows, ((N * static_cast<uint32_t>(gpu_pct) / 100u) + 32u) & ~63u);
        if (n_gpu < 64u) return false;
        if (n_gpu > N) n_gpu = N;

        std::unique_lock<std::mutex> lk(tarkh_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;
        const size_t ssbo_lim = (max_ssbo_range_ > 0u) ? max_ssbo_range_ : (128ULL * 1024 * 1024);
        const uint32_t b_chunk = compute_tarkh_vk_b_chunk(B, n_gpu, K, sizeof(int8_t),
                                                          kMaxMoeXStageBytes, kMaxMoeYStageBytes,
                                                          ssbo_lim, kMaxBChunk);
        const uint32_t b_cap = std::min(B, b_chunk);
        const size_t w_copy = static_cast<size_t>(n_gpu) * row_bytes;
        const size_t w_need = w_copy + 16u; // safe trailing guard for unaligned load_u16 on last row
        const size_t x_need = static_cast<size_t>(b_cap) * static_cast<size_t>(K) + 16u;
        const size_t sx_need = static_cast<size_t>(b_cap) * sizeof(float);
        const size_t y_need = static_cast<size_t>(b_cap) * static_cast<size_t>(n_gpu) * sizeof(float);

        VkBuffer zc_w_buf = VK_NULL_HANDLE;
        size_t zc_w_off = 0u, zc_w_range = 0u;
        HostImportGuard host_w_guard;
        if (!lookup_owned_uma_buf(raw, w_copy, 16u, ssbo_lim, zc_w_buf, zc_w_off, zc_w_range)) {
            if (try_import_host_ro(raw, w_copy, 16u, ssbo_lim, host_w_guard)) {
                zc_w_buf = host_w_guard.buf;
                zc_w_off = host_w_guard.offset;
                zc_w_range = host_w_guard.range;
            }
        }
        const bool use_zc_w = (zc_w_buf != VK_NULL_HANDLE);

        if ((!use_zc_w && !ensure_stage(w_stage_, w_need, 24ULL * 1024 * 1024)) ||
            !ensure_stage(x_stage_, x_need, 1ULL * 1024 * 1024) ||
            !ensure_stage(sx_stage_, sx_need, 4ULL * 1024) ||
            !ensure_stage(y_stage_, y_need, 4ULL * 1024 * 1024)) {
            return false;
        }

        VkPipeline pipe = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        uint64_t * gen_arr = nullptr;
        uint32_t bm = 64u, bn = 64u;
        if (use_dp4a) {
            pipe = pipe_tarkh_hbcq_dp4a_;
            layout = layout_tarkh_hbcq_dp4a_ ? layout_tarkh_hbcq_dp4a_ : layout_tarkh_hbcq_a8_64_;
            ds = ds_tarkh_hbcq_dp4a_;
            gen_arr = bound_hbcq_dp4a_gen_;
            bm = 32u; bn = 64u;
        } else if (use_32x32) {
            pipe = pipe_tarkh_hbcq_a8_32_;
            layout = layout_tarkh_hbcq_a8_32_ ? layout_tarkh_hbcq_a8_32_ : layout_tarkh_hbcq_a8_64_;
            ds = ds_tarkh_hbcq_a8_32_;
            gen_arr = bound_hbcq_a8_32_gen_;
            bm = 32u; bn = 32u;
        } else {
            pipe = pipe_tarkh_hbcq_a8_64_;
            layout = layout_tarkh_hbcq_a8_64_;
            ds = ds_tarkh_hbcq_a8_64_;
            gen_arr = bound_hbcq_a8_64_gen_;
            bm = 64u; bn = 64u;
        }

        if (use_zc_w) {
            const VkDescriptorBufferInfo infos[4] = {
                { zc_w_buf, zc_w_off, zc_w_range },
                { x_stage_.buf, 0u, VK_WHOLE_SIZE },
                { sx_stage_.buf, 0u, VK_WHOLE_SIZE },
                { y_stage_.buf, 0u, VK_WHOLE_SIZE }
            };
            bind_buf_infos(ds, infos, 4u);
            gen_arr[0] = 0u;
            gen_arr[1] = x_stage_.gen;
            gen_arr[2] = sx_stage_.gen;
            gen_arr[3] = y_stage_.gen;
        } else {
            if (use_dp4a) ensure_bound_hbcq_dp4a();
            else if (use_32x32) ensure_bound_hbcq_a8_32();
            else ensure_bound_hbcq_a8_64();
            copy_bytes_fast(w_stage_.mapped, raw, w_copy, pool);
            std::memset(static_cast<uint8_t *>(w_stage_.mapped) + w_copy, 0, 16u);
            if (w_stage_.non_coherent) flush_uma(w_stage_);
        }

        bool cpu_done = (n_gpu >= N);
        for (uint32_t b0 = 0; b0 < B; b0 += b_chunk) {
            const uint32_t nb = std::min(b_chunk, B - b0);
            auto * xm = static_cast<int8_t *>(x_stage_.mapped);
            auto * sxm = static_cast<float *>(sx_stage_.mapped);
            for (uint32_t b = 0; b < nb; ++b) {
                std::memcpy(xm + static_cast<size_t>(b) * K, xq_ptrs[b0 + b], static_cast<size_t>(K));
                sxm[b] = sx_arr[b0 + b];
            }
            if (x_stage_.non_coherent) flush_uma(x_stage_);
            if (sx_stage_.non_coherent) flush_uma(sx_stage_);

            const uint32_t pc[5] = { n_gpu, K, nb, kbits, 0u };
            if (!dispatch_tarkh_async(pipe, layout, ds, pc, 20u, (n_gpu + bm - 1u) / bm, (nb + bn - 1u) / bn)) {
                return false;
            }
            if (!cpu_done) {
                cpu_tail_fn(static_cast<int>(n_gpu), static_cast<int>(N));
                cpu_done = true;
            }
            if (!wait_tarkh_async()) {
                if (host_w_guard.active() && vkQueueWaitIdle_ && queue_) vkQueueWaitIdle_(queue_);
                return false;
            }
            if (y_stage_.non_coherent) invalidate_uma(y_stage_);
            const auto * ym = static_cast<const float *>(y_stage_.mapped);
            for (uint32_t b = 0; b < nb; ++b) {
                std::memcpy(ys[b0 + b], ym + static_cast<size_t>(b) * n_gpu, static_cast<size_t>(n_gpu) * sizeof(float));
            }
        }
        return true;
    }

    // ========================================================================
    // Tarkh v2.0.2 SINGLE-SUBMIT BATCHED VULKAN MoE PREFILL (CPU + GPU Split-Expert Co-Execution!)
    // Packs all GPU expert jobs (uniform hbcq1/2/3/4 AND mixed hbcq1p5/2p5 via per-k bucketing)
    // into reusable staging buffers (<= 48 MiB W, zero persistent RAM), records ALL sub-dispatches
    // into ONE VkCommandBuffer using pre-allocated Vulkan 1.1 descriptor sets, submits ONE
    // non-blocking vkQueueSubmit(..., fence_), IMMEDIATELY runs `cpu_work()` across all CPU cores
    // IN TRUE PARALLEL while Adreno 750 executes all GPU experts, then waits ONCE and scatters Y!
    // ========================================================================
    bool gemm_tarkh_hbcq_a8_batch_moe_hybrid(const std::vector<HbcqMoeJob> & gpu_jobs,
                                             const std::function<void()> & cpu_work,
                                             ThreadPool * pool = nullptr) {
        if (!tarkh_moe_batch_ready() || gpu_jobs.empty() || !layout_tarkh_hbcq_a8_64_) return false;

        // 1) Validate all jobs cleanly before acquiring lock or executing cpu_work().
        const size_t n_jobs = gpu_jobs.size();
        for (size_t ji = 0; ji < n_jobs; ++ji) {
            const auto & job = gpu_jobs[ji];
            if (!job.w || !can_hbcq_moe_job(*job.w) || job.m <= 0 || !job.xq_ptrs || !job.y_ptrs) return false;
            const size_t K = static_cast<size_t>(job.w->K);
            for (int t = 0; t < job.m; ++t) {
                if (!job.xq_ptrs[t] || job.xq_ptrs[t]->q.size() < K || !job.y_ptrs[t]) return false;
            }
            if (job.w->is_mixed()) {
                for (int r = 0; r < job.w->N; ++r) {
                    const uint8_t kr = job.w->row_kbits[r];
                    if (kr < 1u || kr > 4u) return false;
                }
            }
        }

        std::unique_lock<std::mutex> lk(tarkh_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;

        const size_t align = std::max<size_t>(64u, min_ssbo_align_);
        auto aup = [&](size_t v) -> size_t { return ((v + align - 1u) / align) * align; };
        const size_t ssbo_lim = (max_ssbo_range_ > 0u) ? max_ssbo_range_ : (128ULL * 1024 * 1024);
        const size_t max_w_cap  = std::min(kMaxWStageBytes, ssbo_lim);
        const size_t max_x_cap  = std::min(kMaxMoeXStageBytes, ssbo_lim);
        const size_t max_sx_cap = std::min(kMaxMoeSxStageBytes, ssbo_lim);
        const size_t max_y_cap  = std::min(kMaxMoeYStageBytes, ssbo_lim);
        const uint32_t max_sets = static_cast<uint32_t>(ds_moe_.size());

        auto run_cpu_fallback_jobs = [&](size_t from_ji) {
            for (size_t ji = from_ji; ji < n_jobs; ++ji) {
                const auto & job = gpu_jobs[ji];
                qc::tarkh::matmul_batch_q8_ptrs(*job.w, job.xq_ptrs, job.m, job.y_ptrs, pool);
            }
        };

        bool cpu_ran = false;
        size_t j_cur = 0;
        while (j_cur < n_jobs) {
            moe_subs_.clear();
            moe_job_spans_.clear();
            moe_mixed_row_map_.clear();

            size_t w_cursor = 0u, x_cursor = 0u, sx_cursor = 0u, y_cursor = 0u;
            size_t j_end = j_cur;
            while (j_end < n_jobs) {
                const auto & job = gpu_jobs[j_end];
                const auto & W = *job.w;
                const uint32_t m = static_cast<uint32_t>(job.m);
                const uint32_t K = static_cast<uint32_t>(W.K);
                const size_t x_bytes  = static_cast<size_t>(m) * static_cast<size_t>(K);
                const size_t sx_bytes = static_cast<size_t>(m) * sizeof(float);
                const size_t x_slot   = aup(x_bytes);
                const size_t sx_slot  = aup(sx_bytes);

                uint32_t cnt_k[5] = { 0u, 0u, 0u, 0u, 0u };
                uint32_t n_sub_add = 0u;
                if (!W.is_mixed()) {
                    const uint32_t kb = static_cast<uint32_t>(W.uniform_k());
                    cnt_k[kb] = static_cast<uint32_t>(W.N);
                    n_sub_add = 1u;
                } else {
                    for (int r = 0; r < W.N; ++r) ++cnt_k[W.row_kbits[r]];
                    for (uint32_t k = 1u; k <= 4u; ++k) {
                        if (cnt_k[k] > 0u) ++n_sub_add;
                    }
                }
                if (n_sub_add == 0u || n_sub_add > max_sets) {
                    if (!cpu_ran) return false;
                    run_cpu_fallback_jobs(j_cur);
                    return true;
                }

                size_t w_add = 0u, y_add = 0u;
                for (uint32_t k = 1u; k <= 4u; ++k) {
                    if (cnt_k[k] == 0u) continue;
                    const size_t wb = static_cast<size_t>(cnt_k[k]) * qc::tarkh::hbcq_row_bytes(static_cast<int>(k), W.K);
                    const size_t yb = static_cast<size_t>(m) * static_cast<size_t>(cnt_k[k]) * sizeof(float);
                    w_add += aup(wb + 16u);
                    y_add += aup(yb);
                }

                const bool empty_wave = (j_end == j_cur);
                if (!empty_wave &&
                    (moe_subs_.size() + n_sub_add > max_sets ||
                     w_cursor + w_add > max_w_cap ||
                     x_cursor + x_slot > max_x_cap ||
                     sx_cursor + sx_slot > max_sx_cap ||
                     y_cursor + y_add > max_y_cap)) {
                    break;
                }
                if (w_cursor + w_add > ssbo_lim || x_cursor + x_slot > ssbo_lim ||
                    sx_cursor + sx_slot > ssbo_lim || y_cursor + y_add > ssbo_lim) {
                    if (!cpu_ran) return false;
                    run_cpu_fallback_jobs(j_cur);
                    return true;
                }

                const size_t x_off  = x_cursor;  x_cursor  += x_slot;
                const size_t sx_off = sx_cursor; sx_cursor += sx_slot;
                const uint32_t sub_beg = static_cast<uint32_t>(moe_subs_.size());

                // Pre-build mixed row index maps if needed
                size_t bucket_map_off[5] = {};
                if (W.is_mixed()) {
                    size_t bucket_cur[5] = {};
                    for (uint32_t k = 1u; k <= 4u; ++k) {
                        if (cnt_k[k] == 0u) continue;
                        bucket_map_off[k] = moe_mixed_row_map_.size();
                        bucket_cur[k] = bucket_map_off[k];
                        moe_mixed_row_map_.resize(moe_mixed_row_map_.size() + cnt_k[k]);
                    }
                    for (int r = 0; r < W.N; ++r) {
                        const uint8_t kr = W.row_kbits[r];
                        moe_mixed_row_map_[bucket_cur[kr]++] = static_cast<uint32_t>(r);
                    }
                }

                for (uint32_t k = 1u; k <= 4u; ++k) {
                    if (cnt_k[k] == 0u) continue;
                    const uint32_t n_k = cnt_k[k];
                    const size_t wb = static_cast<size_t>(n_k) * qc::tarkh::hbcq_row_bytes(static_cast<int>(k), W.K);
                    const size_t w_range = (wb + 16u + 3u) & ~size_t(3u);
                    const size_t yb = static_cast<size_t>(m) * static_cast<size_t>(n_k) * sizeof(float);

                    const bool use_dp4a  = (k <= 2u) && tarkh_dp4a_active_ && (m > 32u);
                    const bool use_32x32 = !use_dp4a && (m <= 32u);
                    VkPipeline pipe = VK_NULL_HANDLE;
                    uint32_t bm = 64u, bn = 64u;
                    if (use_dp4a) {
                        pipe = pipe_tarkh_hbcq_dp4a_;
                        bm = 32u; bn = 64u;
                    } else if (use_32x32) {
                        pipe = pipe_tarkh_hbcq_a8_32_;
                        bm = 32u; bn = 32u;
                    } else {
                        pipe = pipe_tarkh_hbcq_a8_64_;
                        bm = 64u; bn = 64u;
                    }

                    MoeSubDispatch sd {};
                    sd.job_idx = static_cast<uint32_t>(j_end);
                    sd.kbits = k;
                    sd.N = n_k;
                    sd.K = K;
                    sd.m = m;
                    sd.is_mixed = W.is_mixed();
                    sd.row_map_off = bucket_map_off[k];
                    sd.w_off = w_cursor;
                    sd.w_bytes = wb;
                    sd.w_range = w_range;
                    sd.x_off = x_off;
                    sd.x_bytes = x_bytes;
                    sd.sx_off = sx_off;
                    sd.sx_bytes = sx_bytes;
                    sd.y_off = y_cursor;
                    sd.y_bytes = yb;
                    sd.pipe = pipe;
                    sd.gx = (n_k + bm - 1u) / bm;
                    sd.gy = (m + bn - 1u) / bn;
                    moe_subs_.push_back(sd);

                    w_cursor += aup(wb + 16u);
                    y_cursor += aup(yb);
                }

                MoeJobSpan span {};
                span.job_idx = static_cast<uint32_t>(j_end);
                span.sub_beg = sub_beg;
                span.sub_end = static_cast<uint32_t>(moe_subs_.size());
                span.x_off = x_off;
                span.sx_off = sx_off;
                moe_job_spans_.push_back(span);
                ++j_end;
            }

            if (moe_subs_.empty()) {
                if (!cpu_ran) return false;
                run_cpu_fallback_jobs(j_cur);
                return true;
            }

            // 2) Ensure reusable staging buffers (shared with dense prefill — ZERO persistent RAM growth!).
            if (!ensure_stage(w_stage_,  w_cursor,  24ULL * 1024 * 1024) ||
                !ensure_stage(x_stage_,  x_cursor,   1ULL * 1024 * 1024) ||
                !ensure_stage(sx_stage_, sx_cursor,  4ULL * 1024) ||
                !ensure_stage(y_stage_,  y_cursor,   4ULL * 1024 * 1024)) {
                if (!cpu_ran) return false;
                run_cpu_fallback_jobs(j_cur);
                return true;
            }

            // 3) Pack all wave jobs' W, X, SX into contiguous staging slots ONCE (parallel across pool when large!).
            auto pack_jobs = [&](int sp0, int sp1) {
                auto * w_base  = static_cast<uint8_t *>(w_stage_.mapped);
                auto * x_base  = static_cast<int8_t *>(x_stage_.mapped);
                auto * sx_base = static_cast<uint8_t *>(sx_stage_.mapped);
                for (int si = sp0; si < sp1; ++si) {
                    const auto & sp = moe_job_spans_[static_cast<size_t>(si)];
                    const auto & job = gpu_jobs[sp.job_idx];
                    const auto & W = *job.w;
                    const size_t K = static_cast<size_t>(W.K);
                    int8_t * xd = x_base + sp.x_off;
                    float * sxd = reinterpret_cast<float *>(sx_base + sp.sx_off);
                    for (int t = 0; t < job.m; ++t) {
                        std::memcpy(xd + static_cast<size_t>(t) * K, job.xq_ptrs[t]->q.data(), K);
                        sxd[t] = job.xq_ptrs[t]->scale;
                    }
                    for (uint32_t s = sp.sub_beg; s < sp.sub_end; ++s) {
                        const auto & sd = moe_subs_[s];
                        uint8_t * wd = w_base + sd.w_off;
                        if (!sd.is_mixed) {
                            std::memcpy(wd, W.data, sd.w_bytes);
                        } else {
                            const size_t rb = qc::tarkh::hbcq_row_bytes(static_cast<int>(sd.kbits), W.K);
                            const uint32_t * rmap = moe_mixed_row_map_.data() + sd.row_map_off;
                            for (uint32_t r = 0u; r < sd.N; ++r) {
                                std::memcpy(wd + static_cast<size_t>(r) * rb,
                                            W.row_ptr(static_cast<int>(rmap[r])), rb);
                            }
                        }
                        std::memset(wd + sd.w_bytes, 0, 16u);
                    }
                }
            };
            const int n_wjobs = static_cast<int>(moe_job_spans_.size());
            if (pool && pool->n_threads() > 1 && n_wjobs >= 4 && w_cursor >= 256ULL * 1024) {
                pool->parallel_steal(n_wjobs, 1, pack_jobs);
            } else {
                pack_jobs(0, n_wjobs);
            }
            if (w_stage_.non_coherent) flush_uma(w_stage_);
            if (x_stage_.non_coherent) flush_uma(x_stage_);
            if (sx_stage_.non_coherent) flush_uma(sx_stage_);

            // 4) Bind all wave sub-dispatches in ONE batched vkUpdateDescriptorSets call.
            const uint32_t n_subs = static_cast<uint32_t>(moe_subs_.size());
            moe_buf_infos_.resize(static_cast<size_t>(n_subs) * 4u);
            moe_writes_.resize(static_cast<size_t>(n_subs) * 4u);
            for (uint32_t s = 0u; s < n_subs; ++s) {
                const auto & sd = moe_subs_[s];
                VkDescriptorBufferInfo * bi = moe_buf_infos_.data() + static_cast<size_t>(s) * 4u;
                VkWriteDescriptorSet * wr   = moe_writes_.data() + static_cast<size_t>(s) * 4u;
                bi[0] = { w_stage_.buf,  sd.w_off,  sd.w_range  };
                bi[1] = { x_stage_.buf,  sd.x_off,  sd.x_bytes  };
                bi[2] = { sx_stage_.buf, sd.sx_off, sd.sx_bytes };
                bi[3] = { y_stage_.buf,  sd.y_off,  sd.y_bytes  };
                for (uint32_t b = 0u; b < 4u; ++b) {
                    wr[b] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_moe_[s], b, 0u, 1u,
                              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[b], nullptr };
                }
            }
            vkUpdateDescriptorSets_(dev_, static_cast<uint32_t>(moe_writes_.size()), moe_writes_.data(), 0u, nullptr);

            // 5) Record ALL sub-dispatches into ONE VkCommandBuffer & submit ONE non-blocking vkQueueSubmit!
            bool sub_ok = (vkResetFences_(dev_, 1, &fence_) == VK_SUCCESS);
            if (sub_ok) {
                VkCommandBufferBeginInfo cbi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
                sub_ok = (vkResetCommandBuffer_(cmd_, 0) == VK_SUCCESS &&
                          vkBeginCommandBuffer_(cmd_, &cbi) == VK_SUCCESS);
            }
            if (sub_ok) {
                emit_host_to_compute_barrier();
                VkPipeline cur_pipe = VK_NULL_HANDLE;
                for (uint32_t s = 0u; s < n_subs; ++s) {
                    const auto & sd = moe_subs_[s];
                    if (sd.pipe != cur_pipe) {
                        vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sd.pipe);
                        cur_pipe = sd.pipe;
                    }
                    vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_tarkh_hbcq_a8_64_,
                                             0u, 1u, &ds_moe_[s], 0u, nullptr);
                    const uint32_t pc[5] = { sd.N, sd.K, sd.m, sd.kbits, 0u };
                    vkCmdPushConstants_(cmd_, layout_tarkh_hbcq_a8_64_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 20u, pc);
                    vkCmdDispatch_(cmd_, sd.gx, sd.gy, 1u);
                }
                emit_compute_to_host_barrier();
                sub_ok = (vkEndCommandBuffer_(cmd_) == VK_SUCCESS);
            }
            if (sub_ok) {
                VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
                sub_ok = (vkQueueSubmit_(queue_, 1, &si, fence_) == VK_SUCCESS);
            }
            if (!sub_ok) {
                tarkh_ready_ = false; tarkh_a8_ready_ = false; tarkh_dp4a_active_ = false;
                if (!cpu_ran) return false;
                run_cpu_fallback_jobs(j_cur);
                return true;
            }

            // 6) IMMEDIATELY run CPU work on all ARM64/x86 cores IN TRUE PARALLEL with Adreno 750 GPU!
            if (!cpu_ran && cpu_work) {
                cpu_work();
                cpu_ran = true;
            }

            // 7) Wait ONCE for GPU wave completion & scatter Y outputs.
            if (!wait_tarkh_async()) {
                run_cpu_fallback_jobs(j_cur);
                return true;
            }
            if (y_stage_.non_coherent) invalidate_uma(y_stage_);

            auto scatter_jobs = [&](int sp0, int sp1) {
                const auto * y_base = static_cast<const uint8_t *>(y_stage_.mapped);
                for (int si = sp0; si < sp1; ++si) {
                    const auto & sp = moe_job_spans_[static_cast<size_t>(si)];
                    const auto & job = gpu_jobs[sp.job_idx];
                    for (uint32_t s = sp.sub_beg; s < sp.sub_end; ++s) {
                        const auto & sd = moe_subs_[s];
                        const auto * ym = reinterpret_cast<const float *>(y_base + sd.y_off);
                        if (!sd.is_mixed) {
                            const size_t row_bytes = static_cast<size_t>(sd.N) * sizeof(float);
                            for (uint32_t t = 0u; t < sd.m; ++t) {
                                std::memcpy(job.y_ptrs[t], ym + static_cast<size_t>(t) * sd.N, row_bytes);
                            }
                        } else {
                            const uint32_t * rmap = moe_mixed_row_map_.data() + sd.row_map_off;
                            for (uint32_t t = 0u; t < sd.m; ++t) {
                                float * dst = job.y_ptrs[t];
                                const float * src = ym + static_cast<size_t>(t) * sd.N;
                                for (uint32_t r = 0u; r < sd.N; ++r) {
                                    dst[rmap[r]] = src[r];
                                }
                            }
                        }
                    }
                }
            };
            if (pool && pool->n_threads() > 1 && n_wjobs >= 4 && y_cursor >= 256ULL * 1024) {
                pool->parallel_steal(n_wjobs, 1, scatter_jobs);
            } else {
                scatter_jobs(0, n_wjobs);
            }

            j_cur = j_end;
        }
        return true;
    }

    // ========================================================================
    // Tarkh v2.0.5 TRUE ASYNC SPLIT-N CPU+GPU DP4A TVQ2/TVQ2p5/TVQ3/TVQ4 Prefill!
    // Consumes ALREADY-QUANTIZED contiguous QuantInputA8 (int8 xq.q + float sx,
    // ZERO deinterleave needed!), unpacks codebook pairs in shared memory, runs
    // pure hardware DP4A (SPV_KHR_integer_dot_product) on rows [0..N_gpu) IN TRUE
    // PARALLEL with CPU NEON/AVX2 rows [N_gpu..N)! 0-ULP / <1e-5 exact parity!
    // Reuses the exact same 5 staging buffers released by release_prefill_stage()!
    // ========================================================================
    template <typename CpuTailFn>
    bool gemm_tarkh_tvq_a8_split_n(const qc::tarkh::TarkhVqMatrixView & W,
                                   const int8_t * const * xq_ptrs, const float * sx_arr,
                                   uint32_t B, float * const * ys, ThreadPool * pool,
                                   CpuTailFn && cpu_tail_fn) {
        if (!tarkh_tvq_active() || !W.packed || !W.codebook || !W.s_row || !xq_ptrs || !sx_arr || !ys) return false;
        if (qc::tarkh::tvq_is_4d(W.code)) return false;
        const size_t cidx = static_cast<size_t>(W.code);
        if (cidx >= 4u) return false;
        const auto & sp = qc::tarkh::kTvqCodeSpecs[cidx];
        const uint32_t N = static_cast<uint32_t>(W.N);
        const uint32_t K = static_cast<uint32_t>(W.K);
        if (N < 512u || (N & 3u) != 0u || K == 0u || (K % static_cast<uint32_t>(sp.k_block)) != 0u || B < 32u) {
            return false;
        }
        if (W.rot_out > 64 || (W.rot_out > 1 && (W.N % std::max(64, W.rot_out)) != 0)) return false;
        if (static_cast<size_t>(N) * static_cast<size_t>(K) < 2097152u) return false;

        int gpu_pct = is_mali_or_xclipse()
            ? ((B >= 64u) ? 45 : 35)
            : ((B >= 64u) ? 60 : 50);
        if (gpu_pct_override_ >= 0) gpu_pct = gpu_pct_override_;
        if (gpu_pct <= 0) return false;

        const uint32_t row_align = std::max<uint32_t>(64u, static_cast<uint32_t>(std::max(1, W.rot_out)));
        const size_t strip_bytes = qc::tarkh::tvq_strip_bytes(W.code, W.K);
        const size_t max_strips = (kMaxWStageBytes > 64u) ? ((kMaxWStageBytes - 64u) / std::max<size_t>(1u, strip_bytes)) : 0u;
        const uint32_t max_stage_rows = static_cast<uint32_t>(((max_strips * 4u) / row_align) * row_align);
        if (max_stage_rows < row_align) return false;

        uint32_t n_gpu = (gpu_pct >= 100)
            ? std::min(N, max_stage_rows)
            : std::min(max_stage_rows,
                       (((N * static_cast<uint32_t>(gpu_pct) / 100u) + (row_align / 2u)) / row_align) * row_align);
        if (n_gpu > N) n_gpu = (W.rot_out > 1) ? ((N / row_align) * row_align) : (N & ~3u);
        if (n_gpu < 64u || (n_gpu & 3u) != 0u) return false;

        std::unique_lock<std::mutex> lk(tarkh_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;

        const size_t ssbo_lim = (max_ssbo_range_ > 0u) ? max_ssbo_range_ : (128ULL * 1024 * 1024);
        const uint32_t b_chunk = compute_tarkh_vk_b_chunk(B, n_gpu, K, sizeof(int8_t),
                                                          kMaxMoeXStageBytes, kMaxMoeYStageBytes,
                                                          ssbo_lim, kMaxBChunk);
        const uint32_t b_cap = std::min(B, b_chunk);
        const size_t w_copy = static_cast<size_t>(n_gpu / 4u) * strip_bytes;
        const size_t w_need = w_copy + 16u;
        const size_t s_need = 128u + ((static_cast<size_t>(n_gpu) + 1u) / 2u) * 4u + 16u;
        const size_t x_need = static_cast<size_t>(b_cap) * static_cast<size_t>(K) + 16u;
        const size_t sx_need = static_cast<size_t>(b_cap) * sizeof(float);
        const size_t y_need = static_cast<size_t>(b_cap) * static_cast<size_t>(n_gpu) * sizeof(float);

        // Zero-copy weight binding priority:
        //   1) Owned coherent UMA slab (VkLockedSlabPool / alloc_uma — 10 ns, pure Vulkan 1.1, 0 bytes copied!)
        //   2) Transient VK_EXT_external_memory_host import (when supported & page-safe & >= 1 MiB, RAII-freed after fence!)
        //   3) Reusable w_stage_ staging buffer fallback (100% portable).
        VkBuffer zc_w_buf = VK_NULL_HANDLE;
        size_t zc_w_off = 0u, zc_w_range = 0u;
        HostImportGuard host_w_guard;
        if (!lookup_owned_uma_buf(W.packed, w_copy, 16u, ssbo_lim, zc_w_buf, zc_w_off, zc_w_range)) {
            if (try_import_host_ro(W.packed, w_copy, 16u, ssbo_lim, host_w_guard)) {
                zc_w_buf = host_w_guard.buf;
                zc_w_off = host_w_guard.offset;
                zc_w_range = host_w_guard.range;
            }
        }
        const bool use_zc_w = (zc_w_buf != VK_NULL_HANDLE);

        if ((!use_zc_w && !ensure_stage(w_stage_, w_need, 24ULL * 1024 * 1024)) ||
            !ensure_stage(s_stage_, s_need, 64ULL * 1024) ||
            !ensure_stage(x_stage_, x_need, 1ULL * 1024 * 1024) ||
            !ensure_stage(sx_stage_, sx_need, 4ULL * 1024) ||
            !ensure_stage(y_stage_, y_need, 4ULL * 1024 * 1024)) {
            return false;
        }
        if (use_zc_w) {
            const VkDescriptorBufferInfo infos[5] = {
                { zc_w_buf, zc_w_off, zc_w_range },
                { s_stage_.buf, 0u, VK_WHOLE_SIZE },
                { x_stage_.buf, 0u, VK_WHOLE_SIZE },
                { sx_stage_.buf, 0u, VK_WHOLE_SIZE },
                { y_stage_.buf, 0u, VK_WHOLE_SIZE }
            };
            bind_buf_infos(ds_tarkh_tvq_dp4a_, infos, 5u);
            bound_tvq_dp4a_gen_[0] = 0u;
            bound_tvq_dp4a_gen_[1] = s_stage_.gen;
            bound_tvq_dp4a_gen_[2] = x_stage_.gen;
            bound_tvq_dp4a_gen_[3] = sx_stage_.gen;
            bound_tvq_dp4a_gen_[4] = y_stage_.gen;
        } else {
            ensure_bound_tvq_dp4a();
            copy_bytes_fast(w_stage_.mapped, W.packed, w_copy, pool);
            std::memset(static_cast<uint8_t *>(w_stage_.mapped) + w_copy, 0, 16u);
            if (w_stage_.non_coherent) flush_uma(w_stage_);
        }

        auto * sm = static_cast<uint8_t *>(s_stage_.mapped);
        std::memset(sm, 0, 128u);
        std::memcpy(sm, W.codebook, static_cast<size_t>(sp.cb_bytes));
        const size_t sr_bytes = static_cast<size_t>(n_gpu) * sizeof(uint16_t);
        std::memcpy(sm + 128u, W.s_row, sr_bytes);
        std::memset(sm + 128u + sr_bytes, 0, s_need - (128u + sr_bytes));
        if (s_stage_.non_coherent) flush_uma(s_stage_);

        struct TvqPC { uint32_t N; uint32_t K; uint32_t B; float unit; };
        bool cpu_done = (n_gpu >= N);
        for (uint32_t b0 = 0; b0 < B; b0 += b_chunk) {
            const uint32_t nb = std::min(b_chunk, B - b0);
            auto * xm = static_cast<int8_t *>(x_stage_.mapped);
            auto * sxm = static_cast<float *>(sx_stage_.mapped);
            for (uint32_t b = 0; b < nb; ++b) {
                std::memcpy(xm + static_cast<size_t>(b) * K, xq_ptrs[b0 + b], static_cast<size_t>(K));
                sxm[b] = sx_arr[b0 + b];
            }
            if (x_stage_.non_coherent) flush_uma(x_stage_);
            if (sx_stage_.non_coherent) flush_uma(sx_stage_);

            const bool use_32 = (nb <= 32u);
            const VkPipeline pipe = use_32 ? pipe_tarkh_tvq_dp4a_32_[cidx] : pipe_tarkh_tvq_dp4a_64_[cidx];
            const uint32_t bn = use_32 ? 32u : 64u;
            const TvqPC pc { n_gpu, K, nb, W.unit };
            if (!dispatch_tarkh_async(pipe, layout_tarkh_tvq_dp4a_, ds_tarkh_tvq_dp4a_,
                                      &pc, sizeof(pc), (n_gpu + 63u) / 64u, (nb + bn - 1u) / bn)) {
                return false;
            }
            if (!cpu_done) {
                cpu_tail_fn(static_cast<int>(n_gpu), static_cast<int>(N));
                cpu_done = true;
            }
            if (!wait_tarkh_async()) {
                if (host_w_guard.active() && vkQueueWaitIdle_ && queue_) vkQueueWaitIdle_(queue_);
                return false;
            }
            if (y_stage_.non_coherent) invalidate_uma(y_stage_);
            const auto * ym = static_cast<const float *>(y_stage_.mapped);
            for (uint32_t b = 0; b < nb; ++b) {
                std::memcpy(ys[b0 + b], ym + static_cast<size_t>(b) * n_gpu, static_cast<size_t>(n_gpu) * sizeof(float));
                if (W.rot_out > 1) {
                    qc::tarkh::unrotate_out_f32_slice(ys[b0 + b], 0, static_cast<int>(n_gpu), W.rot_out, W.out_signs);
                }
            }
        }
        return true;
    }

    // ========================================================================
    // Tarkh v2.0.5 SINGLE-SUBMIT BATCHED VULKAN DP4A TVQ MoE PREFILL!
    // Packs all GPU TVQ expert jobs (TVQ2/TVQ2p5/TVQ3/TVQ4) into the exact same
    // reusable staging buffers (freed by release_prefill_stage()), records ALL
    // dispatches into ONE VkCommandBuffer, submits ONE non-blocking vkQueueSubmit,
    // IMMEDIATELY executes `cpu_work()` on all CPU cores IN TRUE PARALLEL, then
    // joins ONCE and scatters Y!
    // ========================================================================
    bool gemm_tarkh_tvq_a8_batch_moe_hybrid(const std::vector<TvqMoeJob> & gpu_jobs,
                                            const std::function<void()> & cpu_work,
                                            ThreadPool * pool = nullptr) {
        if (!tarkh_tvq_moe_batch_ready() || gpu_jobs.empty() || !layout_tarkh_tvq_dp4a_) return false;

        // 1) Validate all jobs cleanly before acquiring lock or executing cpu_work().
        const size_t n_jobs = gpu_jobs.size();
        for (size_t ji = 0; ji < n_jobs; ++ji) {
            const auto & job = gpu_jobs[ji];
            if (!job.w || !can_tvq_moe_job(*job.w) || job.m <= 0 || !job.xq_ptrs || !job.y_ptrs) return false;
            const size_t K = static_cast<size_t>(job.w->K);
            for (int t = 0; t < job.m; ++t) {
                if (!job.xq_ptrs[t] || job.xq_ptrs[t]->q.size() < K || !job.y_ptrs[t]) return false;
            }
        }

        std::unique_lock<std::mutex> lk(tarkh_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;

        const size_t align = std::max<size_t>(64u, min_ssbo_align_);
        auto aup = [&](size_t v) -> size_t { return ((v + align - 1u) / align) * align; };
        const size_t ssbo_lim = (max_ssbo_range_ > 0u) ? max_ssbo_range_ : (128ULL * 1024 * 1024);
        const size_t max_w_cap  = std::min(kMaxWStageBytes, ssbo_lim);
        const size_t max_s_cap  = std::min(kMaxMoeSStageBytes, ssbo_lim);
        const size_t max_x_cap  = std::min(kMaxMoeXStageBytes, ssbo_lim);
        const size_t max_sx_cap = std::min(kMaxMoeSxStageBytes, ssbo_lim);
        const size_t max_y_cap  = std::min(kMaxMoeYStageBytes, ssbo_lim);
        const uint32_t max_sets = static_cast<uint32_t>(ds_moe_tvq_.size());

        auto run_cpu_fallback_jobs = [&](size_t from_ji) {
            for (size_t ji = from_ji; ji < n_jobs; ++ji) {
                const auto & job = gpu_jobs[ji];
                qc::tarkh::matmul_batch_q8_ptrs(*job.w, job.xq_ptrs, job.m, job.y_ptrs, pool);
            }
        };

        bool cpu_ran = false;
        size_t j_cur = 0;
        while (j_cur < n_jobs) {
            tvq_moe_subs_.clear();

            size_t w_cursor = 0u, s_cursor = 0u, x_cursor = 0u, sx_cursor = 0u, y_cursor = 0u;
            size_t j_end = j_cur;
            while (j_end < n_jobs) {
                const auto & job = gpu_jobs[j_end];
                const auto & W = *job.w;
                const size_t cidx = static_cast<size_t>(W.code);
                const uint32_t N = static_cast<uint32_t>(W.N);
                const uint32_t K = static_cast<uint32_t>(W.K);
                const uint32_t m = static_cast<uint32_t>(job.m);

                const size_t wb = static_cast<size_t>(N / 4u) * qc::tarkh::tvq_strip_bytes(W.code, W.K);
                VkBuffer zc_w_buf = VK_NULL_HANDLE;
                size_t zc_w_off = 0u, zc_w_range = 0u;
                const bool has_zc_w = lookup_owned_uma_buf(W.packed, wb, 16u, ssbo_lim, zc_w_buf, zc_w_off, zc_w_range);
                const size_t w_range = has_zc_w ? zc_w_range : ((wb + 16u + 3u) & ~size_t(3u));
                const size_t w_slot = has_zc_w ? 0u : aup(wb + 16u);
                const size_t s_range = 128u + ((static_cast<size_t>(N) + 1u) / 2u) * 4u + 16u;
                const size_t s_slot = aup(s_range);
                const size_t x_bytes = static_cast<size_t>(m) * static_cast<size_t>(K);
                const size_t x_slot = aup(x_bytes);
                const size_t sx_bytes = static_cast<size_t>(m) * sizeof(float);
                const size_t sx_slot = aup(sx_bytes);
                const size_t y_bytes = static_cast<size_t>(m) * static_cast<size_t>(N) * sizeof(float);
                const size_t y_slot = aup(y_bytes);

                const bool empty_wave = (j_end == j_cur);
                if (!empty_wave &&
                    (tvq_moe_subs_.size() + 1u > max_sets ||
                     w_cursor + w_slot > max_w_cap ||
                     s_cursor + s_slot > max_s_cap ||
                     x_cursor + x_slot > max_x_cap ||
                     sx_cursor + sx_slot > max_sx_cap ||
                     y_cursor + y_slot > max_y_cap)) {
                    break;
                }
                if (w_cursor + w_slot > ssbo_lim || s_cursor + s_slot > ssbo_lim ||
                    x_cursor + x_slot > ssbo_lim || sx_cursor + sx_slot > ssbo_lim ||
                    y_cursor + y_slot > ssbo_lim) {
                    if (!cpu_ran) return false;
                    run_cpu_fallback_jobs(j_cur);
                    return true;
                }

                const bool use_32 = (m <= 32u);
                const uint32_t bn = use_32 ? 32u : 64u;
                TvqMoeSubDispatch sd {};
                sd.job_idx = static_cast<uint32_t>(j_end);
                sd.code_idx = static_cast<uint32_t>(cidx);
                sd.N = N;
                sd.K = K;
                sd.m = m;
                sd.unit = W.unit;
                sd.zc_w_buf = zc_w_buf;
                sd.w_off = has_zc_w ? zc_w_off : w_cursor;
                sd.w_bytes = wb;
                sd.w_range = w_range;
                sd.s_off = s_cursor;
                sd.s_range = s_range;
                sd.x_off = x_cursor;
                sd.x_bytes = x_bytes;
                sd.sx_off = sx_cursor;
                sd.sx_bytes = sx_bytes;
                sd.y_off = y_cursor;
                sd.y_bytes = y_bytes;
                sd.pipe = use_32 ? pipe_tarkh_tvq_dp4a_32_[cidx] : pipe_tarkh_tvq_dp4a_64_[cidx];
                sd.gx = (N + 63u) / 64u;
                sd.gy = (m + bn - 1u) / bn;
                tvq_moe_subs_.push_back(sd);

                w_cursor += w_slot;
                s_cursor += s_slot;
                x_cursor += x_slot;
                sx_cursor += sx_slot;
                y_cursor += y_slot;
                ++j_end;
            }

            if (tvq_moe_subs_.empty()) {
                if (!cpu_ran) return false;
                run_cpu_fallback_jobs(j_cur);
                return true;
            }

            if ((w_cursor > 0u && !ensure_stage(w_stage_,  w_cursor,  24ULL * 1024 * 1024)) ||
                !ensure_stage(s_stage_,  s_cursor,  64ULL * 1024) ||
                !ensure_stage(x_stage_,  x_cursor,   1ULL * 1024 * 1024) ||
                !ensure_stage(sx_stage_, sx_cursor,  4ULL * 1024) ||
                !ensure_stage(y_stage_,  y_cursor,   4ULL * 1024 * 1024)) {
                if (!cpu_ran) return false;
                run_cpu_fallback_jobs(j_cur);
                return true;
            }

            auto pack_jobs = [&](int s0, int s1) {
                auto * w_base  = static_cast<uint8_t *>(w_stage_.mapped);
                auto * s_base  = static_cast<uint8_t *>(s_stage_.mapped);
                auto * x_base  = static_cast<int8_t *>(x_stage_.mapped);
                auto * sx_base = static_cast<uint8_t *>(sx_stage_.mapped);
                for (int si = s0; si < s1; ++si) {
                    const auto & sd = tvq_moe_subs_[static_cast<size_t>(si)];
                    const auto & job = gpu_jobs[sd.job_idx];
                    const auto & W = *job.w;
                    const auto & sp = qc::tarkh::kTvqCodeSpecs[sd.code_idx];
                    const size_t K = static_cast<size_t>(sd.K);

                    if (sd.zc_w_buf == VK_NULL_HANDLE) {
                        uint8_t * wd = w_base + sd.w_off;
                        std::memcpy(wd, W.packed, sd.w_bytes);
                        std::memset(wd + sd.w_bytes, 0, 16u);
                    }

                    uint8_t * sdp = s_base + sd.s_off;
                    std::memset(sdp, 0, 128u);
                    std::memcpy(sdp, W.codebook, static_cast<size_t>(sp.cb_bytes));
                    const size_t sr_bytes = static_cast<size_t>(sd.N) * sizeof(uint16_t);
                    std::memcpy(sdp + 128u, W.s_row, sr_bytes);
                    std::memset(sdp + 128u + sr_bytes, 0, sd.s_range - (128u + sr_bytes));

                    int8_t * xd = x_base + sd.x_off;
                    float * sxd = reinterpret_cast<float *>(sx_base + sd.sx_off);
                    for (int t = 0; t < job.m; ++t) {
                        std::memcpy(xd + static_cast<size_t>(t) * K, job.xq_ptrs[t]->q.data(), K);
                        sxd[t] = job.xq_ptrs[t]->scale;
                    }
                }
            };
            const int n_subs_i = static_cast<int>(tvq_moe_subs_.size());
            if (pool && pool->n_threads() > 1 && n_subs_i >= 4 &&
                (w_cursor >= 256ULL * 1024 || x_cursor >= 256ULL * 1024)) {
                pool->parallel_steal(n_subs_i, 1, pack_jobs);
            } else {
                pack_jobs(0, n_subs_i);
            }
            if (w_cursor > 0u && w_stage_.non_coherent) flush_uma(w_stage_);
            if (s_stage_.non_coherent) flush_uma(s_stage_);
            if (x_stage_.non_coherent) flush_uma(x_stage_);
            if (sx_stage_.non_coherent) flush_uma(sx_stage_);

            const uint32_t n_subs = static_cast<uint32_t>(tvq_moe_subs_.size());
            moe_buf_infos_.resize(static_cast<size_t>(n_subs) * 5u);
            moe_writes_.resize(static_cast<size_t>(n_subs) * 5u);
            for (uint32_t s = 0u; s < n_subs; ++s) {
                const auto & sd = tvq_moe_subs_[s];
                VkDescriptorBufferInfo * bi = moe_buf_infos_.data() + static_cast<size_t>(s) * 5u;
                VkWriteDescriptorSet * wr   = moe_writes_.data() + static_cast<size_t>(s) * 5u;
                bi[0] = { sd.zc_w_buf ? sd.zc_w_buf : w_stage_.buf, sd.w_off, sd.w_range };
                bi[1] = { s_stage_.buf,  sd.s_off,  sd.s_range  };
                bi[2] = { x_stage_.buf,  sd.x_off,  sd.x_bytes  };
                bi[3] = { sx_stage_.buf, sd.sx_off, sd.sx_bytes };
                bi[4] = { y_stage_.buf,  sd.y_off,  sd.y_bytes  };
                for (uint32_t b = 0u; b < 5u; ++b) {
                    wr[b] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_moe_tvq_[s], b, 0u, 1u,
                              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[b], nullptr };
                }
            }
            vkUpdateDescriptorSets_(dev_, static_cast<uint32_t>(moe_writes_.size()), moe_writes_.data(), 0u, nullptr);

            bool sub_ok = (vkResetFences_(dev_, 1, &fence_) == VK_SUCCESS);
            if (sub_ok) {
                VkCommandBufferBeginInfo cbi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
                sub_ok = (vkResetCommandBuffer_(cmd_, 0) == VK_SUCCESS &&
                          vkBeginCommandBuffer_(cmd_, &cbi) == VK_SUCCESS);
            }
            if (sub_ok) {
                emit_host_to_compute_barrier();
                struct TvqPC { uint32_t N; uint32_t K; uint32_t B; float unit; };
                VkPipeline cur_pipe = VK_NULL_HANDLE;
                for (uint32_t s = 0u; s < n_subs; ++s) {
                    const auto & sd = tvq_moe_subs_[s];
                    if (sd.pipe != cur_pipe) {
                        vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sd.pipe);
                        cur_pipe = sd.pipe;
                    }
                    vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_tarkh_tvq_dp4a_,
                                             0u, 1u, &ds_moe_tvq_[s], 0u, nullptr);
                    const TvqPC pc { sd.N, sd.K, sd.m, sd.unit };
                    vkCmdPushConstants_(cmd_, layout_tarkh_tvq_dp4a_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                    vkCmdDispatch_(cmd_, sd.gx, sd.gy, 1u);
                }
                emit_compute_to_host_barrier();
                sub_ok = (vkEndCommandBuffer_(cmd_) == VK_SUCCESS);
            }
            if (sub_ok) {
                VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
                sub_ok = (vkQueueSubmit_(queue_, 1, &si, fence_) == VK_SUCCESS);
            }
            if (!sub_ok) {
                tarkh_ready_ = false; tarkh_a8_ready_ = false; tarkh_dp4a_active_ = false; tarkh_tvq_active_ = false;
                if (!cpu_ran) return false;
                run_cpu_fallback_jobs(j_cur);
                return true;
            }

            if (!cpu_ran && cpu_work) {
                cpu_work();
                cpu_ran = true;
            }

            if (!wait_tarkh_async()) {
                run_cpu_fallback_jobs(j_cur);
                return true;
            }
            if (y_stage_.non_coherent) invalidate_uma(y_stage_);

            auto scatter_jobs = [&](int s0, int s1) {
                const auto * y_base = static_cast<const uint8_t *>(y_stage_.mapped);
                for (int si = s0; si < s1; ++si) {
                    const auto & sd = tvq_moe_subs_[static_cast<size_t>(si)];
                    const auto & job = gpu_jobs[sd.job_idx];
                    const auto * ym = reinterpret_cast<const float *>(y_base + sd.y_off);
                    const size_t row_bytes = static_cast<size_t>(sd.N) * sizeof(float);
                    for (uint32_t t = 0u; t < sd.m; ++t) {
                        std::memcpy(job.y_ptrs[t], ym + static_cast<size_t>(t) * sd.N, row_bytes);
                    }
                }
            };
            if (pool && pool->n_threads() > 1 && n_subs_i >= 4 && y_cursor >= 256ULL * 1024) {
                pool->parallel_steal(n_subs_i, 1, scatter_jobs);
            } else {
                scatter_jobs(0, n_subs_i);
            }

            j_cur = j_end;
        }
        return true;
    }

    static bool env_vk_disabled() noexcept {
        const char * s = std::getenv("TARKH_NO_VK");
        if (s && s[0] && !(s[0] == '0' && s[1] == '\0')) return true;
        const char * cap = std::getenv("QUANTA_GPU_CAP_PCT");
        if (cap && cap[0] != '\0') {
            char * endp = nullptr;
            const long v = std::strtol(cap, &endp, 10);
            if (endp != cap && v <= 0) return true;
        }
        return false;
    }

    bool init(bool create_compute_pipelines = true, bool force_fp32 = true) {
        if (env_vk_disabled()) {
            if (ready_) shutdown();
            return false;
        }
        if (ready_) {
            if (!create_compute_pipelines || tarkh_ready_) return true;
            shutdown();
        }
        lib_ = ::dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) lib_ = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return false;

        vkGetInstanceProcAddr_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(lib_, "vkGetInstanceProcAddr"));
        if (!vkGetInstanceProcAddr_) { shutdown(); return false; }
        auto vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr_(nullptr, "vkCreateInstance"));
        if (!vkCreateInstance) { shutdown(); return false; }

        VkApplicationInfo ai {};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "quanta_core";
        ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici {};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst_) != VK_SUCCESS) { shutdown(); return false; }

        #define LOAD_I(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr_(inst_, #fn)); if (!fn##_) { shutdown(); return false; }
        LOAD_I(vkDestroyInstance);
        LOAD_I(vkEnumeratePhysicalDevices);
        LOAD_I(vkGetPhysicalDeviceProperties);
        LOAD_I(vkGetPhysicalDeviceMemoryProperties);
        LOAD_I(vkGetPhysicalDeviceQueueFamilyProperties);
        LOAD_I(vkCreateDevice);
        LOAD_I(vkGetDeviceProcAddr);
        #undef LOAD_I

        uint32_t nd = 0;
        vkEnumeratePhysicalDevices_(inst_, &nd, nullptr);
        if (nd == 0) { shutdown(); return false; }
        std::vector<VkPhysicalDevice> devs(nd);
        vkEnumeratePhysicalDevices_(inst_, &nd, devs.data());

        // Prefer GPU (Adreno / discrete / integrated), with optional TARKH_VK_GPU_INDEX override
        int want_gpu = -1;
        if (const char * ev = std::getenv("TARKH_VK_GPU_INDEX"); ev && ev[0] >= '0' && ev[0] <= '9') {
            want_gpu = std::atoi(ev);
        }
        phys_ = devs[0];
        int gpu_idx = 0;
        for (auto d : devs) {
            VkPhysicalDeviceProperties p {};
            vkGetPhysicalDeviceProperties_(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                if (want_gpu < 0) {
                    phys_ = d;
                    break;
                }
                if (gpu_idx == want_gpu) {
                    phys_ = d;
                    break;
                }
                ++gpu_idx;
            }
        }
        VkPhysicalDeviceProperties props {};
        vkGetPhysicalDeviceProperties_(phys_, &props);
        dev_name_ = props.deviceName;
        dev_type_ = props.deviceType;
        vendor_id_ = props.vendorID;
        api_ver_ = props.apiVersion;
        // Guard against software/virtual/V3D/PowerVR GPUs unless explicitly forced (TARKH_VK_FORCE=1).
        {
            const char * force_ev = std::getenv("TARKH_VK_FORCE");
            const bool forced = (force_ev && force_ev[0] && std::strcmp(force_ev, "0") != 0);
            if (!forced) {
                std::string lname = dev_name_;
                for (char & c : lname) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                const bool bad_gpu =
                    (dev_type_ == VK_PHYSICAL_DEVICE_TYPE_CPU) ||
                    (dev_type_ == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) ||
                    (vendor_id_ == 0x1AE0u) || (vendor_id_ == 0x10005u) ||
                    (vendor_id_ == 0x14E4u) || // Broadcom V3D (Raspberry Pi)
                    (vendor_id_ == 0x1010u) || // PowerVR (guarded)
                    (lname.find("llvmpipe") != std::string::npos) ||
                    (lname.find("swiftshader") != std::string::npos) ||
                    (lname.find("lavapipe") != std::string::npos) ||
                    (lname.find("v3d") != std::string::npos) ||
                    (lname.find("powervr") != std::string::npos);
                if (bad_gpu) {
                    shutdown();
                    return false;
                }
            }
        }
        min_ssbo_align_ = std::max<size_t>(64u, static_cast<size_t>(props.limits.minStorageBufferOffsetAlignment));
        max_ssbo_range_ = static_cast<size_t>(props.limits.maxStorageBufferRange);
        vkGetPhysicalDeviceMemoryProperties_(phys_, &mem_props_);

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &nq, qf.data());
        qfam_ = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i) {
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam_ = i; break; }
        }
        if (qfam_ == UINT32_MAX) { shutdown(); return false; }

        // Probe optional Vulkan 1.1+ shaderIntegerDotProduct (DP4A) and shaderFloat16 support.
        // Default: exact DP4A INT8->INT32 + compact-A8 FP32 outer-product (FP16 opt-in via force_fp32=false or TARKH_VK_FP16=1).
        const char * env_fp16_s = std::getenv("TARKH_VK_FP16");
        const bool env_fp16 = (env_fp16_s != nullptr && env_fp16_s[0] != '\0' && std::strcmp(env_fp16_s, "0") != 0);
        const char * env_fp32_s = std::getenv("TARKH_VK_FP32");
        const bool env_fp32 = (env_fp32_s != nullptr && env_fp32_s[0] != '\0' && std::strcmp(env_fp32_s, "0") != 0);
        const char * env_dp4a_s = std::getenv("TARKH_VK_DP4A");
        const bool allow_dp4a = !(env_dp4a_s != nullptr && env_dp4a_s[0] != '\0' && std::strcmp(env_dp4a_s, "0") == 0);
        const char * env_tvq_s = std::getenv("TARKH_VK_TVQ");
        tvq_env_allowed_ = !(env_tvq_s != nullptr && env_tvq_s[0] != '\0' &&
                             (std::strcmp(env_tvq_s, "0") == 0 ||
                              std::strcmp(env_tvq_s, "false") == 0 ||
                              std::strcmp(env_tvq_s, "off") == 0));
        const char * env_hzc_s = std::getenv("TARKH_VK_HOST_ZEROCOPY");
        const bool allow_host_zc = !(env_hzc_s != nullptr && env_hzc_s[0] != '\0' &&
                                     (std::strcmp(env_hzc_s, "0") == 0 ||
                                      std::strcmp(env_hzc_s, "false") == 0 ||
                                      std::strcmp(env_hzc_s, "off") == 0));
        const char * env_pct_s = std::getenv("TARKH_VK_GPU_PCT");
        gpu_pct_override_ = (env_pct_s != nullptr && env_pct_s[0] != '\0')
            ? std::clamp(std::atoi(env_pct_s), 0, 100) : -1;
        double env_mf = 0.45;
        moe_gpu_frac_overridden_ = read_tarkh_vk_moe_frac_env(env_mf);
        moe_gpu_frac_ = moe_gpu_frac_overridden_ ? env_mf : 0.45;
        const bool allow_fp16 = (!force_fp32 || env_fp16) && !env_fp32;
        fp16_supported_ = false;
        dp4a_supported_ = false;
        ext_host_mem_supported_ = false;
        ext_host_mem_active_ = false;
        host_mem_align_ = 0u;
        host_import_fail_streak_ = 0;
        tarkh_fp16_active_ = false;
        tarkh_dp4a_active_ = false;
        tarkh_tvq_active_ = false;
        tarkh_a8_ready_ = false;
        tarkh_ready_ = false;

        bool has_f16_ext = false;
        bool has_dp4a_ext = false;
        bool has_ext_host_mem_ext = false;
        auto pEnumDevExt = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
            vkGetInstanceProcAddr_(inst_, "vkEnumerateDeviceExtensionProperties"));
        if (pEnumDevExt) {
            uint32_t ext_cnt = 0;
            if (pEnumDevExt(phys_, nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0) {
                std::vector<VkExtensionProperties> exts(ext_cnt);
                if (pEnumDevExt(phys_, nullptr, &ext_cnt, exts.data()) == VK_SUCCESS) {
                    for (const auto & e : exts) {
                        if (std::strcmp(e.extensionName, "VK_KHR_shader_float16_int8") == 0) {
                            has_f16_ext = true;
                        } else if (std::strcmp(e.extensionName, "VK_KHR_shader_integer_dot_product") == 0) {
                            has_dp4a_ext = true;
                        } else if (std::strcmp(e.extensionName, "VK_EXT_external_memory_host") == 0) {
                            has_ext_host_mem_ext = true;
                        }
                    }
                }
            }
        }

        bool probed_f16 = false;
        bool probed_dp4a = false;
        bool probed_ext_host_mem = false;
        size_t probed_host_align = 0u;
        auto pGetFeat2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            vkGetInstanceProcAddr_(inst_, "vkGetPhysicalDeviceFeatures2"));
        auto pGetProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr_(inst_, "vkGetPhysicalDeviceProperties2"));
#if defined(VK_VERSION_1_2) || defined(VK_KHR_shader_float16_int8)
        if (allow_fp16 && pGetFeat2 && (has_f16_ext || api_ver_ >= VK_API_VERSION_1_2)) {
            VkPhysicalDeviceShaderFloat16Int8Features f16q {};
            f16q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
            VkPhysicalDeviceFeatures2 f2 {};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f16q;
            pGetFeat2(phys_, &f2);
            probed_f16 = (f16q.shaderFloat16 == VK_TRUE);
        }
#else
        (void)has_f16_ext;
#endif
#if defined(VK_VERSION_1_3) || defined(VK_KHR_shader_integer_dot_product)
        if (allow_dp4a && pGetFeat2 && (has_dp4a_ext || api_ver_ >= VK_API_VERSION_1_3)) {
            VkPhysicalDeviceShaderIntegerDotProductFeatures dpq {};
            dpq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
            VkPhysicalDeviceFeatures2 f2 {};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &dpq;
            pGetFeat2(phys_, &f2);
            bool accel_ok = (dpq.shaderIntegerDotProduct == VK_TRUE);
            if (accel_ok && pGetProps2) {
                VkPhysicalDeviceShaderIntegerDotProductProperties dpp {};
                dpp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
                VkPhysicalDeviceProperties2 p2 {};
                p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                p2.pNext = &dpp;
                pGetProps2(phys_, &p2);
                accel_ok = (dpp.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE ||
                            dpp.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated == VK_TRUE);
            }
            probed_dp4a = accel_ok;
        }
#else
        (void)allow_dp4a;
        (void)has_dp4a_ext;
#endif
#if defined(VK_EXT_external_memory_host)
        if (allow_host_zc && has_ext_host_mem_ext && api_ver_ >= VK_API_VERSION_1_1 && pGetProps2) {
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT hmp {};
            hmp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 p2 {};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &hmp;
            pGetProps2(phys_, &p2);
            const size_t ha = static_cast<size_t>(hmp.minImportedHostPointerAlignment);
            if (ha >= 1u && ha <= 65536u && (ha & (ha - 1u)) == 0u) {
                probed_ext_host_mem = true;
                probed_host_align = ha;
            }
        }
#else
        (void)allow_host_zc;
        (void)has_ext_host_mem_ext;
#endif
        (void)pGetFeat2;
        (void)pGetProps2;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci {};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci {};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;

        auto try_create_dev = [&](bool want_dp4a, bool want_f16, bool want_host_zc) -> VkResult {
            std::vector<const char *> enabled_exts;
            void * pnext_head = nullptr;
#if defined(VK_VERSION_1_2) || defined(VK_KHR_shader_float16_int8)
            VkPhysicalDeviceShaderFloat16Int8Features f16en {};
            if (want_f16) {
                f16en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
                f16en.shaderFloat16 = VK_TRUE;
                f16en.shaderInt8 = VK_FALSE;
                f16en.pNext = pnext_head;
                pnext_head = &f16en;
                if (has_f16_ext) enabled_exts.push_back("VK_KHR_shader_float16_int8");
            }
#endif
#if defined(VK_VERSION_1_3) || defined(VK_KHR_shader_integer_dot_product)
            VkPhysicalDeviceShaderIntegerDotProductFeatures dpen {};
            if (want_dp4a) {
                dpen.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
                dpen.shaderIntegerDotProduct = VK_TRUE;
                dpen.pNext = pnext_head;
                pnext_head = &dpen;
                if (has_dp4a_ext) enabled_exts.push_back("VK_KHR_shader_integer_dot_product");
            }
#endif
#if defined(VK_EXT_external_memory_host)
            if (want_host_zc) {
                enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
            }
#else
            (void)want_host_zc;
#endif
            dci.pNext = pnext_head;
            dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
            dci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();
            VkResult res = vkCreateDevice_(phys_, &dci, nullptr, &dev_);
            if (res == VK_SUCCESS) {
                fp16_supported_ = want_f16;
                dp4a_supported_ = want_dp4a;
                ext_host_mem_supported_ = want_host_zc;
                host_mem_align_ = want_host_zc ? probed_host_align : 0u;
            } else {
                dci.pNext = nullptr;
                dci.enabledExtensionCount = 0;
                dci.ppEnabledExtensionNames = nullptr;
                dev_ = VK_NULL_HANDLE;
            }
            return res;
        };

        VkResult dev_res = VK_ERROR_INITIALIZATION_FAILED;
        if (probed_dp4a || probed_f16 || probed_ext_host_mem) {
            dev_res = try_create_dev(probed_dp4a, probed_f16, probed_ext_host_mem);
            if (dev_res != VK_SUCCESS && probed_ext_host_mem && (probed_dp4a || probed_f16)) {
                dev_res = try_create_dev(probed_dp4a, probed_f16, false);
            }
        }
        if (dev_res != VK_SUCCESS) {
            if (vkCreateDevice_(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) { shutdown(); return false; }
        }

        #define LOAD_D(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr_(dev_, #fn)); if (!fn##_) { shutdown(); return false; }
        LOAD_D(vkDestroyDevice);
        LOAD_D(vkGetDeviceQueue);
        LOAD_D(vkCreateCommandPool);
        LOAD_D(vkDestroyCommandPool);
        LOAD_D(vkAllocateCommandBuffers);
        LOAD_D(vkBeginCommandBuffer);
        LOAD_D(vkEndCommandBuffer);
        LOAD_D(vkResetCommandBuffer);
        LOAD_D(vkQueueSubmit);
        LOAD_D(vkQueueWaitIdle);
        LOAD_D(vkCreateFence);
        LOAD_D(vkDestroyFence);
        LOAD_D(vkResetFences);
        LOAD_D(vkWaitForFences);
        LOAD_D(vkCreateBuffer);
        LOAD_D(vkDestroyBuffer);
        LOAD_D(vkGetBufferMemoryRequirements);
        LOAD_D(vkAllocateMemory);
        LOAD_D(vkFreeMemory);
        LOAD_D(vkBindBufferMemory);
        LOAD_D(vkMapMemory);
        LOAD_D(vkUnmapMemory);
        LOAD_D(vkFlushMappedMemoryRanges);
        LOAD_D(vkCreateShaderModule);
        LOAD_D(vkDestroyShaderModule);
        LOAD_D(vkCreateDescriptorSetLayout);
        LOAD_D(vkDestroyDescriptorSetLayout);
        LOAD_D(vkCreatePipelineLayout);
        LOAD_D(vkDestroyPipelineLayout);
        LOAD_D(vkCreateComputePipelines);
        LOAD_D(vkDestroyPipeline);
        LOAD_D(vkCreateDescriptorPool);
        LOAD_D(vkDestroyDescriptorPool);
        LOAD_D(vkAllocateDescriptorSets);
        LOAD_D(vkUpdateDescriptorSets);
        LOAD_D(vkCmdBindPipeline);
        LOAD_D(vkCmdBindDescriptorSets);
        LOAD_D(vkCmdPushConstants);
        LOAD_D(vkCmdDispatch);
        LOAD_D(vkCmdPipelineBarrier);
        #undef LOAD_D
        vkInvalidateMappedMemoryRanges_ = reinterpret_cast<PFN_vkInvalidateMappedMemoryRanges>(
            vkGetDeviceProcAddr_(dev_, "vkInvalidateMappedMemoryRanges"));
#if defined(VK_EXT_external_memory_host)
        if (ext_host_mem_supported_) {
            vkGetMemoryHostPointerPropertiesEXT_ = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr_(dev_, "vkGetMemoryHostPointerPropertiesEXT"));
            if (vkGetMemoryHostPointerPropertiesEXT_ && host_mem_align_ > 0u) {
                ext_host_mem_active_ = true;
            }
        }
#endif

        vkGetDeviceQueue_(dev_, qfam_, 0, &queue_);

        VkCommandPoolCreateInfo cpci {};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfam_;
        if (vkCreateCommandPool_(dev_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) { shutdown(); return false; }

        VkCommandBufferAllocateInfo cbai {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers_(dev_, &cbai, &cmd_) != VK_SUCCESS) { shutdown(); return false; }

        VkFenceCreateInfo fci {};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence_(dev_, &fci, nullptr, &fence_) != VK_SUCCESS) { shutdown(); return false; }

        if (create_compute_pipelines && !create_pipelines(allow_fp16 && fp16_supported_)) {
            shutdown();
            return false;
        }
        ready_ = true;
        mobile_uma_canary_ok_ = false;
        const bool needs_mobile_canary =
            tarkh_ready_ &&
            dev_type_ == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
            has_unified_mem() &&
            (!has_host_cached_uma() || is_mali_or_xclipse());
        if (needs_mobile_canary) {
            const char * ev = std::getenv("TARKH_VK_MALI");
            const bool allowed = (!ev || std::strcmp(ev, "0") != 0);
            if (allowed) {
                double p8_err = 0.0, tvq_err = 0.0;
                mobile_uma_canary_ok_ = verify_mobile_uma_canary(&p8_err, &tvq_err, /*disable_tvq_on_fail=*/true);
                if (mobile_uma_canary_ok_) {
                    std::fprintf(stderr,
                                 "[tarkh-vk] mobile UMA canary PASSED on %s (vendor=0x%04x, plain8_err=%.2e, tvq2_dp4a=%s err=%.2e) -> hybrid Vulkan prefill ACTIVE\n",
                                 dev_name_.c_str(), vendor_id_, p8_err,
                                 tarkh_tvq_active_ ? "on" : "off", tvq_err);
                } else {
                    std::fprintf(stderr,
                                 "[tarkh-vk] mobile UMA canary failed on %s (vendor=0x%04x, plain8_err=%.2e, tvq2_err=%.2e); keeping safe CPU prefill\n",
                                 dev_name_.c_str(), vendor_id_, p8_err, tvq_err);
                }
            }
        }
        return true;
    }

    void shutdown() {
        if (dev_) {
            if (vkQueueWaitIdle_ && queue_) vkQueueWaitIdle_(queue_);
            free_buf(scratch_x_);
            free_buf(scratch_y_);
            free_buf(w_stage_);
            free_buf(s_stage_);
            free_buf(x_stage_);
            free_buf(sx_stage_);
            free_buf(y_stage_);
            destroy_tarkh_pipelines();
            if (pipe_bw_ && vkDestroyPipeline_) vkDestroyPipeline_(dev_, pipe_bw_, nullptr);
            if (pipe_gemm_ && vkDestroyPipeline_) vkDestroyPipeline_(dev_, pipe_gemm_, nullptr);
            if (layout_bw_ && vkDestroyPipelineLayout_) vkDestroyPipelineLayout_(dev_, layout_bw_, nullptr);
            if (layout_gemm_ && vkDestroyPipelineLayout_) vkDestroyPipelineLayout_(dev_, layout_gemm_, nullptr);
            if (dsl_bw_ && vkDestroyDescriptorSetLayout_) vkDestroyDescriptorSetLayout_(dev_, dsl_bw_, nullptr);
            if (dsl_gemm_ && vkDestroyDescriptorSetLayout_) vkDestroyDescriptorSetLayout_(dev_, dsl_gemm_, nullptr);
            if (dpool_ && vkDestroyDescriptorPool_) vkDestroyDescriptorPool_(dev_, dpool_, nullptr);
            if (fence_ && vkDestroyFence_) vkDestroyFence_(dev_, fence_, nullptr);
            if (cmd_pool_ && vkDestroyCommandPool_) vkDestroyCommandPool_(dev_, cmd_pool_, nullptr);
            if (vkDestroyDevice_) vkDestroyDevice_(dev_, nullptr);
        }
        if (inst_ && vkDestroyInstance_) vkDestroyInstance_(inst_, nullptr);
        pipe_bw_ = VK_NULL_HANDLE; pipe_gemm_ = VK_NULL_HANDLE;
        layout_bw_ = VK_NULL_HANDLE; layout_gemm_ = VK_NULL_HANDLE;
        dsl_bw_ = VK_NULL_HANDLE; dsl_gemm_ = VK_NULL_HANDLE;
        ds_bw_ = VK_NULL_HANDLE; ds_gemm_ = VK_NULL_HANDLE;
        dpool_ = VK_NULL_HANDLE; dpool_moe_ = VK_NULL_HANDLE; ds_moe_.clear();
        dpool_moe_tvq_ = VK_NULL_HANDLE; ds_moe_tvq_.clear();
        fence_ = VK_NULL_HANDLE; cmd_pool_ = VK_NULL_HANDLE; cmd_ = VK_NULL_HANDLE;
        queue_ = VK_NULL_HANDLE; dev_ = VK_NULL_HANDLE; phys_ = VK_NULL_HANDLE; inst_ = VK_NULL_HANDLE;
        for (int i = 0; i < 4; ++i) bound_p8_gen_[i] = 0;
        for (int i = 0; i < 3; ++i) bound_hbcq_gen_[i] = 0;
        for (int i = 0; i < 5; ++i) bound_p8_dp4a_gen_[i] = 0;
        for (int i = 0; i < 5; ++i) bound_tvq_dp4a_gen_[i] = 0;
        for (int i = 0; i < 4; ++i) bound_hbcq_dp4a_gen_[i] = 0;
        for (int i = 0; i < 4; ++i) bound_hbcq_a8_64_gen_[i] = 0;
        for (int i = 0; i < 4; ++i) bound_hbcq_a8_32_gen_[i] = 0;
        {
            std::lock_guard<std::mutex> ulk(uma_mu_);
            uma_spans_.clear();
        }
        ready_ = false;
        tarkh_ready_ = false;
        fp16_supported_ = false;
        dp4a_supported_ = false;
        ext_host_mem_supported_ = false;
        ext_host_mem_active_ = false;
        host_mem_align_ = 0u;
        host_import_fail_streak_ = 0;
#if defined(VK_EXT_external_memory_host)
        vkGetMemoryHostPointerPropertiesEXT_ = nullptr;
#endif
        tarkh_fp16_active_ = false;
        tarkh_dp4a_active_ = false;
        tarkh_tvq_active_ = false;
        tarkh_a8_ready_ = false;
        if (lib_) { ::dlclose(lib_); lib_ = nullptr; }
    }

    void run_benchmark(ThreadPool & pool) {
        if (!init()) {
            std::printf("AdrenoVk: Vulkan compute GPU not available on this host.\n");
            return;
        }
        std::printf("=== Adreno 750 Vulkan Compute Benchmark ===\n");
        std::printf("Device: %s | Vulkan %u.%u.%u | unified_uma=%d\n",
                    dev_name_.c_str(),
                    VK_VERSION_MAJOR(api_ver_), VK_VERSION_MINOR(api_ver_), VK_VERSION_PATCH(api_ver_),
                    has_unified_mem() ? 1 : 0);

        using Clock = std::chrono::steady_clock;

        // 1) Adreno 750 standalone DRAM Read Bandwidth (256 MiB uvec4 coalesced stream)
        constexpr size_t kBytes = 256ULL * 1024 * 1024;
        constexpr uint32_t kVecs = static_cast<uint32_t>(kBytes / 16);
        constexpr uint32_t kWgs = 1024;
        Buf b_in, b_out;
        if (!alloc_buf(kBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_in) ||
            !alloc_buf(kWgs * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_out)) {
            std::printf("AdrenoVk: failed to allocate 256 MiB UMA buffer\n");
            return;
        }
        std::memset(b_in.mapped, 0x33, kBytes);

        bind_bufs(ds_bw_, {b_in.buf, b_out.buf});
        auto run_bw = [&](uint32_t n_vecs, uint32_t off_vecs, int iters) {
            VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
            vkResetCommandBuffer_(cmd_, 0);
            vkBeginCommandBuffer_(cmd_, &bi);
            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bw_);
            vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_bw_, 0, 1, &ds_bw_, 0, nullptr);
            uint32_t pc[2] = { n_vecs, off_vecs };
            vkCmdPushConstants_(cmd_, layout_bw_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
            for (int it = 0; it < iters; ++it) {
                vkCmdDispatch_(cmd_, kWgs, 1, 1);
            }
            vkEndCommandBuffer_(cmd_);
            VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
            vkQueueSubmit_(queue_, 1, &si, VK_NULL_HANDLE);
        };

        // Warmup GPU clocks!
        run_bw(kVecs, 0, 3);
        vkQueueWaitIdle_(queue_);

        constexpr int kIters = 10;
        auto t0 = Clock::now();
        run_bw(kVecs, 0, kIters);
        vkQueueWaitIdle_(queue_);
        double dt_gpu = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("1) Adreno 750 Vulkan standalone DRAM read (256 MiB): %.2f GB/s (%.2f ms/pass)\n",
                    (double(kBytes) * kIters / 1e9) / dt_gpu, (dt_gpu * 1000.0) / kIters);

        // 2) Dual-Channel Simultaneous CPU (6 fast cores) + Adreno 750 Vulkan DRAM read!
        // Sweep split ratio: 50% GPU / 50% CPU and 60% CPU / 40% GPU!
        volatile uint64_t cpu_sink = 0;
        for (int gpu_pct : {50, 40}) {
            const uint32_t gpu_vecs = static_cast<uint32_t>((uint64_t(kVecs) * gpu_pct) / 100);
            const size_t gpu_bytes = size_t(gpu_vecs) * 16;
            const size_t cpu_bytes = kBytes - gpu_bytes;
            const uint8_t * cpu_ptr = static_cast<const uint8_t *>(b_in.mapped) + gpu_bytes;

            pool.begin_active();
            auto t1 = Clock::now();
            for (int it = 0; it < kIters; ++it) {
                run_bw(gpu_vecs, 0, 1); // async submit on Adreno 750!
                const int n_chunks = 64;
                const size_t chunk_sz = (cpu_bytes / n_chunks) & ~size_t(63);
                pool.parallel_steal(n_chunks, 1, [&](int c0, int c1) {
                    uint64_t s = 0;
                    for (int c = c0; c < c1; ++c) {
                        const uint64_t * p = reinterpret_cast<const uint64_t *>(cpu_ptr + size_t(c) * chunk_sz);
                        const size_t cnt = chunk_sz / 8;
                        for (size_t j = 0; j < cnt; j += 8) s += p[j] + p[j + 4];
                    }
                    cpu_sink ^= s;
                });
                vkQueueWaitIdle_(queue_);
            }
            double dt_dual = std::chrono::duration<double>(Clock::now() - t1).count();
            pool.end_active();
            std::printf("2) Dual-Channel CPU(%d%%)+Adreno750(%d%%) simultaneous DRAM read: %.2f GB/s (%.2f ms/pass)\n",
                        100 - gpu_pct, gpu_pct, (double(kBytes) * kIters / 1e9) / dt_dual, (dt_dual * 1000.0) / kIters);
        }
        free_buf(b_in);
        free_buf(b_out);

        // 3) Zero-Copy PackedQ4_0 GEMM [M=3072, K=2304] (3.80 MiB): Adreno 750 Vulkan vs CPU NEON!
        constexpr uint32_t M = 3072, K = 2304, NB = K / 32;
        const size_t w_bytes = size_t(M / 4) * NB * sizeof(TileQ4_0_4r);
        Buf b_w, b_x, b_y;
        constexpr uint32_t kMaxB = 64;
        if (!alloc_buf(w_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_w) ||
            !alloc_buf(size_t(kMaxB) * K * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_x) ||
            !alloc_buf(size_t(kMaxB) * M * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_y)) {
            return;
        }
        // Fill deterministic TileQ4_0_4r weights
        auto * tiles = static_cast<TileQ4_0_4r *>(b_w.mapped);
        for (size_t i = 0; i < size_t(M / 4) * NB; ++i) {
            for (int r = 0; r < 4; ++r) tiles[i].d[r] = fp32_to_fp16(0.04f * (r + 1));
            for (int j = 0; j < 64; ++j) tiles[i].qs[j] = static_cast<uint8_t>((i * 7 + j * 13) & 0xFF);
        }
        PackedQ4_0 pcpu;
        pcpu.allocate(M, K, 32);
        std::memcpy(pcpu.tiles, tiles, w_bytes);

        auto * x_map = static_cast<float *>(b_x.mapped);
        for (size_t i = 0; i < size_t(kMaxB) * K; ++i) x_map[i] = float(int(i % 19) - 9) * 0.1f;

        bind_bufs(ds_gemm_, {b_w.buf, b_x.buf, b_y.buf});
        std::printf("3) Zero-Copy PackedQ4_0 GEMM [M=3072, K=2304] (3.80 MiB): Adreno 750 Vulkan vs CPU NEON\n");

        for (uint32_t B : {1u, 4u, 8u, 16u, 32u, 64u}) {
            auto run_gemm = [&](int reps) {
                VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
                vkResetCommandBuffer_(cmd_, 0);
                vkBeginCommandBuffer_(cmd_, &bi);
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemm_);
                vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_gemm_, 0, 1, &ds_gemm_, 0, nullptr);
                uint32_t pc[3] = { M, NB, B };
                vkCmdPushConstants_(cmd_, layout_gemm_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
                const uint32_t gx = ((M / 4) + 63) / 64;
                const uint32_t gy = (B + 3) / 4;
                for (int r = 0; r < reps; ++r) vkCmdDispatch_(cmd_, gx, gy, 1);
                vkEndCommandBuffer_(cmd_);
                VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
                vkQueueSubmit_(queue_, 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle_(queue_);
            };

            run_gemm(3); // warmup
            const int reps = B <= 8 ? 30 : 12;
            auto tg0 = Clock::now();
            run_gemm(reps);
            double gpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - tg0).count() / reps;

            // CPU NEON batched comparison
            std::vector<std::vector<BlockQ8_0>> xq8(B, std::vector<BlockQ8_0>(NB));
            std::vector<std::vector<float>> ycpu(B, std::vector<float>(M));
            std::vector<const BlockQ8_0 *> xp(B);
            std::vector<float *> yp(B);
            for (uint32_t b = 0; b < B; ++b) {
                quantize_q8_0(x_map + size_t(b) * K, xq8[b].data(), K);
                xp[b] = xq8[b].data();
                yp[b] = ycpu[b].data();
            }
            pool.begin_active();
            auto tc0 = Clock::now();
            for (int r = 0; r < reps; ++r) {
                pool.parallel_steal(M, 128, [&](int r0, int r1) {
                    matvec_packed_q4_0_batch(pcpu, r0, r1, xp.data(), int(B), yp.data());
                });
            }
            double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count() / reps;
            pool.end_active();

            // Check accuracy on token 0 row 0..7
            const auto * y_gpu = static_cast<const float *>(b_y.mapped);
            float max_err = 0.0f;
            for (uint32_t r = 0; r < 8; ++r) max_err = std::max(max_err, std::fabs(y_gpu[r] - ycpu[0][r]));

            const double gflops = (2.0 * M * K * B) / 1e9;
            std::printf("   B=%2u | Adreno750: %6.3f ms (%5.1f GF/s) | CPU NEON: %6.3f ms (%5.1f GF/s) | GPU/CPU=%.2fx | err=%.3f\n",
                        B, gpu_ms, gflops / (gpu_ms * 1e-3), cpu_ms, gflops / (cpu_ms * 1e-3), cpu_ms / gpu_ms, max_err);
        }

        free_buf(b_w);
        free_buf(b_x);
        free_buf(b_y);
        std::fflush(stdout);
    }

private:
    static constexpr size_t kMaxWStageBytes = 48ULL * 1024 * 1024;
    static constexpr size_t kMaxMoeSStageBytes = 4ULL * 1024 * 1024;
    static constexpr size_t kMaxMoeXStageBytes = 16ULL * 1024 * 1024;
    static constexpr size_t kMaxMoeSxStageBytes = 1ULL * 1024 * 1024;
    static constexpr size_t kMaxMoeYStageBytes = 32ULL * 1024 * 1024;
    static constexpr uint32_t kMaxBChunk = 512u;
    static constexpr uint32_t kMaxMoeBatchSets = 256u;
    static constexpr size_t kMinHostImportBytes = 1ULL * 1024 * 1024;

    struct UmaSpan {
        uintptr_t base = 0;
        size_t size = 0;
        VkBuffer buf = VK_NULL_HANDLE;
        uint64_t gen = 0;
        bool non_coherent = false;
    };

    struct HostImportGuard {
        AdrenoVk * owner = nullptr;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        size_t offset = 0;
        size_t range = 0;
        bool active() const { return buf != VK_NULL_HANDLE; }
        void release() {
            if (owner && owner->dev_) {
                if (buf && owner->vkDestroyBuffer_) owner->vkDestroyBuffer_(owner->dev_, buf, nullptr);
                if (mem && owner->vkFreeMemory_) owner->vkFreeMemory_(owner->dev_, mem, nullptr);
            }
            owner = nullptr;
            buf = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
            offset = 0;
            range = 0;
        }
        HostImportGuard() = default;
        ~HostImportGuard() { release(); }
        HostImportGuard(const HostImportGuard &) = delete;
        HostImportGuard & operator=(const HostImportGuard &) = delete;
    };

    struct MoeSubDispatch {
        uint32_t job_idx = 0;
        uint32_t kbits = 0;
        uint32_t N = 0;
        uint32_t K = 0;
        uint32_t m = 0;
        bool is_mixed = false;
        size_t row_map_off = 0;
        size_t w_off = 0, w_bytes = 0, w_range = 0;
        size_t x_off = 0, x_bytes = 0;
        size_t sx_off = 0, sx_bytes = 0;
        size_t y_off = 0, y_bytes = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        uint32_t gx = 0, gy = 0;
    };
    struct TvqMoeSubDispatch {
        uint32_t job_idx = 0;
        uint32_t code_idx = 0;
        uint32_t N = 0;
        uint32_t K = 0;
        uint32_t m = 0;
        float unit = 1.0f;
        VkBuffer zc_w_buf = VK_NULL_HANDLE;
        size_t w_off = 0, w_bytes = 0, w_range = 0;
        size_t s_off = 0, s_range = 0;
        size_t x_off = 0, x_bytes = 0;
        size_t sx_off = 0, sx_bytes = 0;
        size_t y_off = 0, y_bytes = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        uint32_t gx = 0, gy = 0;
    };
    struct MoeJobSpan {
        uint32_t job_idx = 0;
        uint32_t sub_beg = 0;
        uint32_t sub_end = 0;
        size_t x_off = 0;
        size_t sx_off = 0;
    };

    std::mutex tarkh_mu_;
    mutable std::mutex uma_mu_;
    std::vector<UmaSpan> uma_spans_;
    Buf scratch_x_, scratch_y_;
    Buf w_stage_, s_stage_, x_stage_, sx_stage_, y_stage_;
    std::vector<MoeSubDispatch> moe_subs_;
    std::vector<TvqMoeSubDispatch> tvq_moe_subs_;
    std::vector<MoeJobSpan> moe_job_spans_;
    std::vector<uint32_t> moe_mixed_row_map_;
    std::vector<VkDescriptorBufferInfo> moe_buf_infos_;
    std::vector<VkWriteDescriptorSet> moe_writes_;
    void * lib_ = nullptr;
    bool ready_ = false;
    bool tarkh_ready_ = false;
    bool mobile_uma_canary_ok_ = false;
    bool fp16_supported_ = false;
    bool dp4a_supported_ = false;
    bool ext_host_mem_supported_ = false;
    bool ext_host_mem_active_ = false;
    size_t host_mem_align_ = 0u;
    int host_import_fail_streak_ = 0;
    bool tvq_env_allowed_ = true;
    bool tarkh_fp16_active_ = false;
    bool tarkh_dp4a_active_ = false;
    bool tarkh_tvq_active_ = false;
    bool tarkh_a8_ready_ = false;
    int gpu_pct_override_ = -1;
    double moe_gpu_frac_ = 0.45;
    bool moe_gpu_frac_overridden_ = false;
    size_t min_ssbo_align_ = 256u;
    size_t max_ssbo_range_ = 128ULL * 1024 * 1024;
    std::string dev_name_;
    VkPhysicalDeviceType dev_type_ = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint32_t vendor_id_ = 0;
    uint32_t api_ver_ = 0;
    uint32_t qfam_ = 0;
    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_ {};
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;

    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorPool dpool_moe_ = VK_NULL_HANDLE;
    VkDescriptorPool dpool_moe_tvq_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> ds_moe_;
    std::vector<VkDescriptorSet> ds_moe_tvq_;
    VkDescriptorSetLayout dsl_bw_ = VK_NULL_HANDLE, dsl_gemm_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_bw_ = VK_NULL_HANDLE, layout_gemm_ = VK_NULL_HANDLE;
    VkPipeline pipe_bw_ = VK_NULL_HANDLE, pipe_gemm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_bw_ = VK_NULL_HANDLE, ds_gemm_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout dsl_tarkh_plain8_ = VK_NULL_HANDLE, dsl_tarkh_hbcq_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_tarkh_plain8_ = VK_NULL_HANDLE, layout_tarkh_hbcq_ = VK_NULL_HANDLE;
    VkPipeline pipe_tarkh_plain8_ = VK_NULL_HANDLE, pipe_tarkh_hbcq_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_tarkh_plain8_ = VK_NULL_HANDLE, ds_tarkh_hbcq_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout dsl_tarkh_plain8_dp4a_ = VK_NULL_HANDLE, dsl_tarkh_hbcq_dp4a_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_tarkh_plain8_dp4a_ = VK_NULL_HANDLE, layout_tarkh_hbcq_dp4a_ = VK_NULL_HANDLE;
    VkPipeline pipe_tarkh_plain8_dp4a_ = VK_NULL_HANDLE, pipe_tarkh_hbcq_dp4a_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_tarkh_plain8_dp4a_ = VK_NULL_HANDLE, ds_tarkh_hbcq_dp4a_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout dsl_tarkh_tvq_dp4a_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_tarkh_tvq_dp4a_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_tarkh_tvq_dp4a_ = VK_NULL_HANDLE;
    VkPipeline pipe_tarkh_tvq_dp4a_64_[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkPipeline pipe_tarkh_tvq_dp4a_32_[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };

    VkDescriptorSetLayout dsl_tarkh_hbcq_a8_64_ = VK_NULL_HANDLE, dsl_tarkh_hbcq_a8_32_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_tarkh_hbcq_a8_64_ = VK_NULL_HANDLE, layout_tarkh_hbcq_a8_32_ = VK_NULL_HANDLE;
    VkPipeline pipe_tarkh_hbcq_a8_64_ = VK_NULL_HANDLE, pipe_tarkh_hbcq_a8_32_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_tarkh_hbcq_a8_64_ = VK_NULL_HANDLE, ds_tarkh_hbcq_a8_32_ = VK_NULL_HANDLE;

    std::atomic<uint64_t> buf_gen_ { 0 };
    uint64_t bound_p8_gen_[4] = { 0, 0, 0, 0 };
    uint64_t bound_hbcq_gen_[3] = { 0, 0, 0 };
    uint64_t bound_p8_dp4a_gen_[5] = { 0, 0, 0, 0, 0 };
    uint64_t bound_tvq_dp4a_gen_[5] = { 0, 0, 0, 0, 0 };
    uint64_t bound_hbcq_dp4a_gen_[4] = { 0, 0, 0, 0 };
    uint64_t bound_hbcq_a8_64_gen_[4] = { 0, 0, 0, 0 };
    uint64_t bound_hbcq_a8_32_gen_[4] = { 0, 0, 0, 0 };

    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr_ = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance_ = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices_ = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties_ = nullptr;
    PFN_vkCreateDevice vkCreateDevice_ = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr_ = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice_ = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue_ = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool_ = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool_ = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers_ = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer_ = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer_ = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer_ = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle_ = nullptr;
    PFN_vkCreateFence vkCreateFence_ = nullptr;
    PFN_vkDestroyFence vkDestroyFence_ = nullptr;
    PFN_vkResetFences vkResetFences_ = nullptr;
    PFN_vkWaitForFences vkWaitForFences_ = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
    PFN_vkMapMemory vkMapMemory_ = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory_ = nullptr;
    PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges_ = nullptr;
    PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges_ = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule_ = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule_ = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout_ = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout_ = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout_ = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout_ = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines_ = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline_ = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool_ = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool_ = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets_ = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets_ = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline_ = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets_ = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants_ = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch_ = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier_ = nullptr;
#if defined(VK_EXT_external_memory_host)
    PFN_vkGetMemoryHostPointerPropertiesEXT vkGetMemoryHostPointerPropertiesEXT_ = nullptr;
#endif

    void register_uma_span(const Buf & b) {
        if (!b.buf || !b.mapped || b.size == 0u) return;
        std::lock_guard<std::mutex> lk(uma_mu_);
        uma_spans_.push_back(UmaSpan{
            reinterpret_cast<uintptr_t>(b.mapped), b.size, b.buf, b.gen, b.non_coherent
        });
    }

    void unregister_uma_span(VkBuffer buf) {
        if (!buf) return;
        std::lock_guard<std::mutex> lk(uma_mu_);
        for (size_t i = 0; i < uma_spans_.size(); ++i) {
            if (uma_spans_[i].buf == buf) {
                uma_spans_[i] = uma_spans_.back();
                uma_spans_.pop_back();
                return;
            }
        }
    }

    // 10 ns zero-copy lookup against live coherent UMA buffers owned by this AdrenoVk device
    // (automatically kept in sync with alloc_uma / alloc_uma_cached_only / free_buf -> zero stale handles!).
    bool lookup_owned_uma_buf(const void * ptr, size_t copy_bytes, size_t guard_bytes, size_t ssbo_lim,
                              VkBuffer & out_buf, size_t & out_off, size_t & out_range) const {
        if (!ptr || copy_bytes == 0u) return false;
        std::lock_guard<std::mutex> lk(uma_mu_);
        if (uma_spans_.empty()) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const size_t align = std::max<size_t>(64u, min_ssbo_align_);
        const size_t range = (copy_bytes + guard_bytes + 3u) & ~size_t(3u);
        if (range > ssbo_lim) return false;
        for (const auto & sp : uma_spans_) {
            if (sp.non_coherent || addr < sp.base) continue;
            const size_t off = static_cast<size_t>(addr - sp.base);
            if (off <= sp.size && range <= (sp.size - off) && (off % align) == 0u) {
                out_buf = sp.buf;
                out_off = off;
                out_range = range;
                return true;
            }
        }
        return false;
    }

    // Transient VK_EXT_external_memory_host import for large (>= 1 MiB) host weights.
    // Strictly bounded to pages already backing [ptr, ptr + copy_bytes), requires HOST_COHERENT,
    // and RAII-destroyed immediately after fence completion -> zero lifetime or validation hazards!
    bool try_import_host_ro(const void * ptr, size_t copy_bytes, size_t guard_bytes, size_t ssbo_lim,
                            HostImportGuard & out) {
#if defined(VK_EXT_external_memory_host)
        if (!ext_host_mem_active_ || !vkGetMemoryHostPointerPropertiesEXT_ || host_import_fail_streak_ >= 8) {
            return false;
        }
        if (!ptr || copy_bytes < kMinHostImportBytes || host_mem_align_ == 0u) return false;
        const size_t h_align = host_mem_align_;
        const size_t s_align = std::max<size_t>(64u, min_ssbo_align_);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t base = addr & ~static_cast<uintptr_t>(h_align - 1u);
        const size_t off = static_cast<size_t>(addr - base);
        if ((off % s_align) != 0u) return false;
        const size_t range = (copy_bytes + guard_bytes + 3u) & ~size_t(3u);
        if (range > ssbo_lim) return false;
        const size_t import_size = ((off + copy_bytes + h_align - 1u) / h_align) * h_align;
        if (off + range > import_size) return false;

        void * host_base = reinterpret_cast<void *>(base);
        VkMemoryHostPointerPropertiesEXT mhpp {};
        mhpp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (vkGetMemoryHostPointerPropertiesEXT_(dev_,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                host_base, &mhpp) != VK_SUCCESS || mhpp.memoryTypeBits == 0u) {
            ++host_import_fail_streak_;
            return false;
        }

        VkExternalMemoryBufferCreateInfo embci {};
        embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &embci;
        bci.size = import_size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        if (vkCreateBuffer_(dev_, &bci, nullptr, &buf) != VK_SUCCESS) {
            ++host_import_fail_streak_;
            return false;
        }

        VkMemoryRequirements mr {};
        vkGetBufferMemoryRequirements_(dev_, buf, &mr);
        const uint32_t compat_bits = mr.memoryTypeBits & mhpp.memoryTypeBits;
        if (mr.size > import_size || compat_bits == 0u) {
            vkDestroyBuffer_(dev_, buf, nullptr);
            ++host_import_fail_streak_;
            return false;
        }

        uint32_t mt = find_mem_type(compat_bits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) {
            mt = find_mem_type(compat_bits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if (mt == UINT32_MAX) {
            mt = find_mem_type(compat_bits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if (mt == UINT32_MAX) {
            vkDestroyBuffer_(dev_, buf, nullptr);
            ++host_import_fail_streak_;
            return false;
        }

        VkImportMemoryHostPointerInfoEXT imhpi {};
        imhpi.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        imhpi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imhpi.pHostPointer = host_base;
        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &imhpi;
        mai.allocationSize = import_size;
        mai.memoryTypeIndex = mt;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vkAllocateMemory_(dev_, &mai, nullptr, &mem) != VK_SUCCESS) {
            vkDestroyBuffer_(dev_, buf, nullptr);
            ++host_import_fail_streak_;
            return false;
        }
        if (vkBindBufferMemory_(dev_, buf, mem, 0) != VK_SUCCESS) {
            vkDestroyBuffer_(dev_, buf, nullptr);
            vkFreeMemory_(dev_, mem, nullptr);
            ++host_import_fail_streak_;
            return false;
        }

        host_import_fail_streak_ = 0;
        out.owner = this;
        out.buf = buf;
        out.mem = mem;
        out.offset = off;
        out.range = range;
        return true;
#else
        (void)ptr; (void)copy_bytes; (void)guard_bytes; (void)ssbo_lim; (void)out;
        return false;
#endif
    }

    bool has_unified_mem() const {
        const VkMemoryPropertyFlags want_coh = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags want_vis = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((mem_props_.memoryTypes[i].propertyFlags & want_coh) == want_coh) return true;
        }
        // Non-coherent integrated mobile UMA (some Mali / Xclipse drivers expose DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED
        // without HOST_COHERENT; our staging path already calls flush_uma/invalidate_uma + compute barriers).
        if (dev_type_ == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
                if ((mem_props_.memoryTypes[i].propertyFlags & want_vis) == want_vis) return true;
            }
        }
        return false;
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mem_props_.memoryTypes[i].propertyFlags & req) == req) return i;
        }
        return UINT32_MAX;
    }

    bool alloc_buf(size_t sz, VkBufferUsageFlags usage, bool host_vis, Buf & out, bool prefer_cached = false) {
        out = {};
        VkBufferCreateInfo bci { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr };
        if (vkCreateBuffer_(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) {
            out = {};
            return false;
        }
        VkMemoryRequirements mr {};
        vkGetBufferMemoryRequirements_(dev_, out.buf, &mr);
        uint32_t mt = UINT32_MAX;
        if (host_vis) {
            if (prefer_cached) {
                // First try DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT (best of all worlds!)
                mt = find_mem_type(mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                if (mt == UINT32_MAX) {
                    // Next try DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED (needs 1x flush_uma after packing!)
                    mt = find_mem_type(mr.memoryTypeBits,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                }
            }
            if (mt == UINT32_MAX) {
                mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
            if (mt == UINT32_MAX) {
                mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
            // Non-coherent mobile UMA fallbacks (ARM Mali / Immortalis / Samsung Xclipse drivers that omit HOST_COHERENT):
            // staging paths already call flush_uma/invalidate_uma + explicit HOST<->COMPUTE memory barriers.
            if (mt == UINT32_MAX) {
                mt = find_mem_type(mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            }
            if (mt == UINT32_MAX) {
                mt = find_mem_type(mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            }
            if (mt == UINT32_MAX) {
                mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            }
        } else {
            mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        if (mt == UINT32_MAX) {
            free_buf(out);
            return false;
        }
        VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt };
        if (vkAllocateMemory_(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            free_buf(out);
            return false;
        }
        if (vkBindBufferMemory_(dev_, out.buf, out.mem, 0) != VK_SUCCESS) {
            free_buf(out);
            return false;
        }
        if (host_vis) {
            if (vkMapMemory_(dev_, out.mem, 0, sz, 0, &out.mapped) != VK_SUCCESS || !out.mapped) {
                free_buf(out);
                return false;
            }
        }
        out.size = sz;
        out.non_coherent = ((mem_props_.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0);
        out.gen = ++buf_gen_;
        return true;
    }

    void free_buf(Buf & b) {
        if (b.buf) unregister_uma_span(b.buf);
        if (b.mapped) vkUnmapMemory_(dev_, b.mem);
        if (b.buf) vkDestroyBuffer_(dev_, b.buf, nullptr);
        if (b.mem) vkFreeMemory_(dev_, b.mem, nullptr);
        b = {};
    }

    void bind_buf_infos(VkDescriptorSet ds, const VkDescriptorBufferInfo * infos, uint32_t count) {
        VkWriteDescriptorSet writes[8];
        const uint32_t n = std::min<uint32_t>(count, 8u);
        for (uint32_t i = 0; i < n; ++i) {
            writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, i, 0u, 1u,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr };
        }
        vkUpdateDescriptorSets_(dev_, n, writes, 0u, nullptr);
    }

    void bind_bufs(VkDescriptorSet ds, const std::vector<VkBuffer> & bufs) {
        std::vector<VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<VkWriteDescriptorSet> writes(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            infos[i] = { bufs[i], 0, VK_WHOLE_SIZE };
            writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, uint32_t(i), 0, 1,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr };
        }
        vkUpdateDescriptorSets_(dev_, uint32_t(writes.size()), writes.data(), 0, nullptr);
    }

    bool make_pipe(const uint32_t * spv, size_t spv_bytes, uint32_t n_bufs, uint32_t pc_bytes,
                   VkDescriptorSetLayout & dsl, VkPipelineLayout & pl, VkPipeline & pipe, VkDescriptorSet & ds) {
        std::vector<VkDescriptorSetLayoutBinding> b(n_bufs);
        for (uint32_t i = 0; i < n_bufs; ++i) {
            b[i] = { i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        }
        VkDescriptorSetLayoutCreateInfo dslci { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, n_bufs, b.data() };
        if (vkCreateDescriptorSetLayout_(dev_, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes };
        VkPipelineLayoutCreateInfo plci { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr };
        if (vkCreatePipelineLayout_(dev_, &plci, nullptr, &pl) != VK_SUCCESS) return false;

        VkShaderModuleCreateInfo smci { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv_bytes, spv };
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule_(dev_, &smci, nullptr, &sm) != VK_SUCCESS) return false;

        VkPipelineShaderStageCreateInfo st { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                             VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr };
        VkComputePipelineCreateInfo cpci { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, pl, VK_NULL_HANDLE, 0 };
        VkResult r = vkCreateComputePipelines_(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
        vkDestroyShaderModule_(dev_, sm, nullptr);
        if (r != VK_SUCCESS) return false;

        VkDescriptorSetAllocateInfo dsai { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool_, 1, &dsl };
        return vkAllocateDescriptorSets_(dev_, &dsai, &ds) == VK_SUCCESS;
    }

    bool make_pipe_with_layout(const uint32_t * spv, size_t spv_bytes,
                               VkDescriptorSetLayout dsl, VkPipelineLayout pl,
                               VkPipeline & pipe, VkDescriptorSet & ds) {
        VkShaderModuleCreateInfo smci { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv_bytes, spv };
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule_(dev_, &smci, nullptr, &sm) != VK_SUCCESS) return false;

        VkPipelineShaderStageCreateInfo st { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                             VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr };
        VkComputePipelineCreateInfo cpci { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, pl, VK_NULL_HANDLE, 0 };
        VkResult r = vkCreateComputePipelines_(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
        vkDestroyShaderModule_(dev_, sm, nullptr);
        if (r != VK_SUCCESS) return false;

        VkDescriptorSetAllocateInfo dsai { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool_, 1, &dsl };
        return vkAllocateDescriptorSets_(dev_, &dsai, &ds) == VK_SUCCESS;
    }

    bool make_pipe_only(const uint32_t * spv, size_t spv_bytes, VkPipelineLayout pl, VkPipeline & pipe) {
        VkShaderModuleCreateInfo smci { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv_bytes, spv };
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule_(dev_, &smci, nullptr, &sm) != VK_SUCCESS) return false;

        VkPipelineShaderStageCreateInfo st { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                             VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr };
        VkComputePipelineCreateInfo cpci { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, pl, VK_NULL_HANDLE, 0 };
        VkResult r = vkCreateComputePipelines_(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
        vkDestroyShaderModule_(dev_, sm, nullptr);
        return r == VK_SUCCESS;
    }

    void invalidate_uma(const Buf & b) {
        if (!ready_ || !b.mem || !b.non_coherent || !vkInvalidateMappedMemoryRanges_) return;
        VkMappedMemoryRange mr { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, 0, VK_WHOLE_SIZE };
        vkInvalidateMappedMemoryRanges_(dev_, 1, &mr);
    }

    bool ensure_stage(Buf & b, size_t need, size_t min_alloc) {
        const size_t align = std::max<size_t>(64u, min_ssbo_align_);
        const size_t want = std::max(need, min_alloc);
        const size_t aligned = ((want + align - 1u) / align) * align;
        if (b.buf && b.mapped && b.size >= aligned) return true;
        free_buf(b);
        return alloc_buf(aligned, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, /*host_vis=*/true, b, /*prefer_cached=*/true) &&
               b.mapped != nullptr;
    }

    void ensure_bound_p8() {
        if (bound_p8_gen_[0] == w_stage_.gen && bound_p8_gen_[1] == s_stage_.gen &&
            bound_p8_gen_[2] == x_stage_.gen && bound_p8_gen_[3] == y_stage_.gen &&
            w_stage_.gen != 0) return;
        bind_bufs(ds_tarkh_plain8_, {w_stage_.buf, s_stage_.buf, x_stage_.buf, y_stage_.buf});
        bound_p8_gen_[0] = w_stage_.gen; bound_p8_gen_[1] = s_stage_.gen;
        bound_p8_gen_[2] = x_stage_.gen; bound_p8_gen_[3] = y_stage_.gen;
    }

    void ensure_bound_hbcq() {
        if (bound_hbcq_gen_[0] == w_stage_.gen && bound_hbcq_gen_[1] == x_stage_.gen &&
            bound_hbcq_gen_[2] == y_stage_.gen && w_stage_.gen != 0) return;
        bind_bufs(ds_tarkh_hbcq_, {w_stage_.buf, x_stage_.buf, y_stage_.buf});
        bound_hbcq_gen_[0] = w_stage_.gen; bound_hbcq_gen_[1] = x_stage_.gen; bound_hbcq_gen_[2] = y_stage_.gen;
    }

    void ensure_bound_p8_dp4a() {
        if (bound_p8_dp4a_gen_[0] == w_stage_.gen && bound_p8_dp4a_gen_[1] == s_stage_.gen &&
            bound_p8_dp4a_gen_[2] == x_stage_.gen && bound_p8_dp4a_gen_[3] == sx_stage_.gen &&
            bound_p8_dp4a_gen_[4] == y_stage_.gen && w_stage_.gen != 0) return;
        bind_bufs(ds_tarkh_plain8_dp4a_, {w_stage_.buf, s_stage_.buf, x_stage_.buf, sx_stage_.buf, y_stage_.buf});
        bound_p8_dp4a_gen_[0] = w_stage_.gen; bound_p8_dp4a_gen_[1] = s_stage_.gen;
        bound_p8_dp4a_gen_[2] = x_stage_.gen; bound_p8_dp4a_gen_[3] = sx_stage_.gen;
        bound_p8_dp4a_gen_[4] = y_stage_.gen;
    }

    void ensure_bound_tvq_dp4a() {
        if (bound_tvq_dp4a_gen_[0] == w_stage_.gen && bound_tvq_dp4a_gen_[1] == s_stage_.gen &&
            bound_tvq_dp4a_gen_[2] == x_stage_.gen && bound_tvq_dp4a_gen_[3] == sx_stage_.gen &&
            bound_tvq_dp4a_gen_[4] == y_stage_.gen && w_stage_.gen != 0) return;
        bind_bufs(ds_tarkh_tvq_dp4a_, {w_stage_.buf, s_stage_.buf, x_stage_.buf, sx_stage_.buf, y_stage_.buf});
        bound_tvq_dp4a_gen_[0] = w_stage_.gen; bound_tvq_dp4a_gen_[1] = s_stage_.gen;
        bound_tvq_dp4a_gen_[2] = x_stage_.gen; bound_tvq_dp4a_gen_[3] = sx_stage_.gen;
        bound_tvq_dp4a_gen_[4] = y_stage_.gen;
    }

    void ensure_bound_hbcq_dp4a() {
        if (bound_hbcq_dp4a_gen_[0] == w_stage_.gen && bound_hbcq_dp4a_gen_[1] == x_stage_.gen &&
            bound_hbcq_dp4a_gen_[2] == sx_stage_.gen && bound_hbcq_dp4a_gen_[3] == y_stage_.gen &&
            w_stage_.gen != 0) return;
        bind_bufs(ds_tarkh_hbcq_dp4a_, {w_stage_.buf, x_stage_.buf, sx_stage_.buf, y_stage_.buf});
        bound_hbcq_dp4a_gen_[0] = w_stage_.gen; bound_hbcq_dp4a_gen_[1] = x_stage_.gen;
        bound_hbcq_dp4a_gen_[2] = sx_stage_.gen; bound_hbcq_dp4a_gen_[3] = y_stage_.gen;
    }

    void ensure_bound_hbcq_a8_64() {
        if (bound_hbcq_a8_64_gen_[0] == w_stage_.gen && bound_hbcq_a8_64_gen_[1] == x_stage_.gen &&
            bound_hbcq_a8_64_gen_[2] == sx_stage_.gen && bound_hbcq_a8_64_gen_[3] == y_stage_.gen &&
            w_stage_.gen != 0) return;
        bind_bufs(ds_tarkh_hbcq_a8_64_, {w_stage_.buf, x_stage_.buf, sx_stage_.buf, y_stage_.buf});
        bound_hbcq_a8_64_gen_[0] = w_stage_.gen; bound_hbcq_a8_64_gen_[1] = x_stage_.gen;
        bound_hbcq_a8_64_gen_[2] = sx_stage_.gen; bound_hbcq_a8_64_gen_[3] = y_stage_.gen;
    }

    void ensure_bound_hbcq_a8_32() {
        if (bound_hbcq_a8_32_gen_[0] == w_stage_.gen && bound_hbcq_a8_32_gen_[1] == x_stage_.gen &&
            bound_hbcq_a8_32_gen_[2] == sx_stage_.gen && bound_hbcq_a8_32_gen_[3] == y_stage_.gen &&
            w_stage_.gen != 0) return;
        bind_bufs(ds_tarkh_hbcq_a8_32_, {w_stage_.buf, x_stage_.buf, sx_stage_.buf, y_stage_.buf});
        bound_hbcq_a8_32_gen_[0] = w_stage_.gen; bound_hbcq_a8_32_gen_[1] = x_stage_.gen;
        bound_hbcq_a8_32_gen_[2] = sx_stage_.gen; bound_hbcq_a8_32_gen_[3] = y_stage_.gen;
    }

    static void copy_bytes_fast(void * dst, const void * src, size_t nbytes, ThreadPool * pool) {
        if (pool && pool->n_threads() > 1 && nbytes >= 512ULL * 1024) {
            constexpr size_t kChunk = 128ULL * 1024;
            const int n_chunks = static_cast<int>((nbytes + kChunk - 1u) / kChunk);
            auto * d = static_cast<uint8_t *>(dst);
            const auto * s = static_cast<const uint8_t *>(src);
            pool->parallel_steal(n_chunks, 1, [&](int c0, int c1) {
                const size_t off = static_cast<size_t>(c0) * kChunk;
                const size_t end = std::min(nbytes, static_cast<size_t>(c1) * kChunk);
                if (end > off) std::memcpy(d + off, s + off, end - off);
            });
        } else {
            std::memcpy(dst, src, nbytes);
        }
    }

    void emit_host_to_compute_barrier() {
        if (!vkCmdPipelineBarrier_) return;
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void emit_compute_to_host_barrier() {
        if (!vkCmdPipelineBarrier_) return;
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT };
        vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    bool dispatch_tarkh_async(VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet ds,
                              const void * pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy) {
        if (vkResetFences_(dev_, 1, &fence_) != VK_SUCCESS) {
            tarkh_ready_ = false; tarkh_a8_ready_ = false; tarkh_dp4a_active_ = false; tarkh_tvq_active_ = false;
            return false;
        }
        VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
        if (vkResetCommandBuffer_(cmd_, 0) != VK_SUCCESS ||
            vkBeginCommandBuffer_(cmd_, &bi) != VK_SUCCESS) {
            tarkh_ready_ = false; tarkh_a8_ready_ = false; tarkh_dp4a_active_ = false; tarkh_tvq_active_ = false;
            return false;
        }
        emit_host_to_compute_barrier();
        vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants_(cmd_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
        vkCmdDispatch_(cmd_, gx, gy, 1u);
        emit_compute_to_host_barrier();
        if (vkEndCommandBuffer_(cmd_) != VK_SUCCESS) {
            tarkh_ready_ = false; tarkh_a8_ready_ = false; tarkh_dp4a_active_ = false; tarkh_tvq_active_ = false;
            return false;
        }
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
        if (vkQueueSubmit_(queue_, 1, &si, fence_) != VK_SUCCESS) {
            tarkh_ready_ = false; tarkh_a8_ready_ = false; tarkh_dp4a_active_ = false; tarkh_tvq_active_ = false;
            return false;
        }
        return true;
    }

    bool wait_tarkh_async() {
        constexpr uint64_t kFenceTimeoutNs = 5000000000ULL; // 5s hard safety timeout -> automatic CPU fallback
        if (vkWaitForFences_(dev_, 1, &fence_, VK_TRUE, kFenceTimeoutNs) != VK_SUCCESS) {
            tarkh_ready_ = false; tarkh_a8_ready_ = false; tarkh_dp4a_active_ = false; tarkh_tvq_active_ = false;
            return false;
        }
        return true;
    }

    bool dispatch_tarkh_sync(VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet ds,
                             const void * pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy) {
        return dispatch_tarkh_async(pipe, layout, ds, pc, pc_bytes, gx, gy) && wait_tarkh_async();
    }

    template <typename CopyXFn, typename CopyYFn>
    bool gemm_tarkh_plain8_impl(const uint8_t * u8, const uint16_t * s_f16,
                                uint32_t N, uint32_t K, uint32_t B, ThreadPool * pool,
                                CopyXFn && copy_x, CopyYFn && copy_y) {
        if (!tarkh_ready() || !u8 || !s_f16 || N == 0 || K == 0 || B == 0) return false;
        if ((K & 31u) != 0u) return false; // Shader K-tiles in 32-element slabs (8 x vec4)
        std::unique_lock<std::mutex> lk(tarkh_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;

        const size_t row_bytes = size_t(K);
        const size_t total_w_bytes = size_t(N) * row_bytes;
        const uint32_t chunk_rows = (total_w_bytes <= kMaxWStageBytes)
            ? N
            : std::max<uint32_t>(32u, static_cast<uint32_t>((kMaxWStageBytes / row_bytes) & ~size_t(31u)));
        const size_t ssbo_lim = (max_ssbo_range_ > 0u) ? max_ssbo_range_ : (128ULL * 1024 * 1024);
        const uint32_t b_chunk = compute_tarkh_vk_b_chunk(B, chunk_rows, K, sizeof(float),
                                                          kMaxMoeXStageBytes, kMaxMoeYStageBytes,
                                                          ssbo_lim, kMaxBChunk);
        const uint32_t b_cap = std::min(B, b_chunk);
        const size_t w_need = std::min(total_w_bytes, size_t(chunk_rows) * row_bytes);
        const size_t s_need = ((size_t(chunk_rows) + 1u) / 2u) * 4u;
        const size_t x_need = size_t(b_cap) * size_t(K) * sizeof(float);
        const size_t y_need = size_t(b_cap) * size_t(chunk_rows) * sizeof(float);

        if (!ensure_stage(w_stage_, w_need, 24ULL * 1024 * 1024) ||
            !ensure_stage(s_stage_, s_need, 64ULL * 1024) ||
            !ensure_stage(x_stage_, x_need, 1ULL * 1024 * 1024) ||
            !ensure_stage(y_stage_, y_need, 4ULL * 1024 * 1024)) {
            return false;
        }
        ensure_bound_p8();

        const bool single_b = (B <= b_chunk);
        if (single_b) {
            copy_x(static_cast<float *>(x_stage_.mapped), 0u, B);
            if (x_stage_.non_coherent) flush_uma(x_stage_);
        }
        for (uint32_t r0 = 0; r0 < N; r0 += chunk_rows) {
            const uint32_t nr = std::min(chunk_rows, N - r0);
            copy_bytes_fast(w_stage_.mapped, u8 + size_t(r0) * row_bytes, size_t(nr) * row_bytes, pool);
            if (w_stage_.non_coherent) flush_uma(w_stage_);
            std::memcpy(s_stage_.mapped, s_f16 + r0, size_t(nr) * sizeof(uint16_t));
            if (nr & 1u) {
                uint16_t z = 0;
                std::memcpy(static_cast<uint8_t *>(s_stage_.mapped) + size_t(nr) * 2u, &z, 2);
            }
            if (s_stage_.non_coherent) flush_uma(s_stage_);

            for (uint32_t b0 = 0; b0 < B; b0 += b_chunk) {
                const uint32_t nb = std::min(b_chunk, B - b0);
                if (!single_b) {
                    copy_x(static_cast<float *>(x_stage_.mapped), b0, nb);
                    if (x_stage_.non_coherent) flush_uma(x_stage_);
                }
                const uint32_t pc[4] = { nr, K, nb, 0u };
                if (!dispatch_tarkh_sync(pipe_tarkh_plain8_, layout_tarkh_plain8_, ds_tarkh_plain8_,
                                         pc, 16u, (nr + 31u) / 32u, (nb + 63u) / 64u)) return false;
                if (y_stage_.non_coherent) invalidate_uma(y_stage_);
                copy_y(static_cast<const float *>(y_stage_.mapped), b0, nb, r0, nr);
            }
        }
        return true;
    }

    template <typename CopyXFn, typename CopyYFn>
    bool gemm_tarkh_hbcq_impl(const uint8_t * raw, uint32_t kbits,
                              uint32_t N, uint32_t K, uint32_t B, ThreadPool * pool,
                              CopyXFn && copy_x, CopyYFn && copy_y) {
        if (!tarkh_ready() || !raw || N == 0 || K == 0 || B == 0) return false;
        if (kbits < 1u || kbits > 4u || (K & 127u) != 0u) return false;
        std::unique_lock<std::mutex> lk(tarkh_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;

        const size_t n_g = size_t(K >> 7u);
        const size_t row_bytes = size_t(2u * (1u + kbits)) + n_g * size_t(1u + 17u * kbits);
        const size_t total_w_bytes = size_t(N) * row_bytes;
        const uint32_t chunk_rows = (total_w_bytes <= kMaxWStageBytes)
            ? N
            : std::max<uint32_t>(32u, static_cast<uint32_t>((kMaxWStageBytes / row_bytes) & ~size_t(31u)));
        const size_t ssbo_lim = (max_ssbo_range_ > 0u) ? max_ssbo_range_ : (128ULL * 1024 * 1024);
        const uint32_t b_chunk = compute_tarkh_vk_b_chunk(B, chunk_rows, K, sizeof(float),
                                                          kMaxMoeXStageBytes, kMaxMoeYStageBytes,
                                                          ssbo_lim, kMaxBChunk);
        const uint32_t b_cap = std::min(B, b_chunk);
        const size_t w_need = std::min(total_w_bytes, size_t(chunk_rows) * row_bytes);
        const size_t x_need = size_t(b_cap) * size_t(K) * sizeof(float);
        const size_t y_need = size_t(b_cap) * size_t(chunk_rows) * sizeof(float);

        if (!ensure_stage(w_stage_, w_need, 24ULL * 1024 * 1024) ||
            !ensure_stage(x_stage_, x_need, 1ULL * 1024 * 1024) ||
            !ensure_stage(y_stage_, y_need, 4ULL * 1024 * 1024)) {
            return false;
        }
        ensure_bound_hbcq();

        const bool single_b = (B <= b_chunk);
        if (single_b) {
            copy_x(static_cast<float *>(x_stage_.mapped), 0u, B);
            if (x_stage_.non_coherent) flush_uma(x_stage_);
        }
        for (uint32_t r0 = 0; r0 < N; r0 += chunk_rows) {
            const uint32_t nr = std::min(chunk_rows, N - r0);
            copy_bytes_fast(w_stage_.mapped, raw + size_t(r0) * row_bytes, size_t(nr) * row_bytes, pool);
            if (w_stage_.non_coherent) flush_uma(w_stage_);

            for (uint32_t b0 = 0; b0 < B; b0 += b_chunk) {
                const uint32_t nb = std::min(b_chunk, B - b0);
                if (!single_b) {
                    copy_x(static_cast<float *>(x_stage_.mapped), b0, nb);
                    if (x_stage_.non_coherent) flush_uma(x_stage_);
                }
                const uint32_t pc[5] = { nr, K, nb, kbits, 0u };
                if (!dispatch_tarkh_sync(pipe_tarkh_hbcq_, layout_tarkh_hbcq_, ds_tarkh_hbcq_,
                                         pc, 20u, (nr + 31u) / 32u, (nb + 63u) / 64u)) return false;
                if (y_stage_.non_coherent) invalidate_uma(y_stage_);
                copy_y(static_cast<const float *>(y_stage_.mapped), b0, nb, r0, nr);
            }
        }
        return true;
    }

    void destroy_tarkh_pipelines() {
        if (!dev_) return;
        ds_moe_.clear();
        if (dpool_moe_ && vkDestroyDescriptorPool_) vkDestroyDescriptorPool_(dev_, dpool_moe_, nullptr);
        dpool_moe_ = VK_NULL_HANDLE;
        ds_moe_tvq_.clear();
        if (dpool_moe_tvq_ && vkDestroyDescriptorPool_) vkDestroyDescriptorPool_(dev_, dpool_moe_tvq_, nullptr);
        dpool_moe_tvq_ = VK_NULL_HANDLE;

        auto drop = [&](VkPipeline & p, VkPipelineLayout & pl, VkDescriptorSetLayout & dsl, VkDescriptorSet & ds) {
            if (p && vkDestroyPipeline_) vkDestroyPipeline_(dev_, p, nullptr);
            if (pl && vkDestroyPipelineLayout_) vkDestroyPipelineLayout_(dev_, pl, nullptr);
            if (dsl && vkDestroyDescriptorSetLayout_) vkDestroyDescriptorSetLayout_(dev_, dsl, nullptr);
            p = VK_NULL_HANDLE; pl = VK_NULL_HANDLE; dsl = VK_NULL_HANDLE; ds = VK_NULL_HANDLE;
        };
        drop(pipe_tarkh_plain8_, layout_tarkh_plain8_, dsl_tarkh_plain8_, ds_tarkh_plain8_);
        drop(pipe_tarkh_hbcq_, layout_tarkh_hbcq_, dsl_tarkh_hbcq_, ds_tarkh_hbcq_);
        drop(pipe_tarkh_plain8_dp4a_, layout_tarkh_plain8_dp4a_, dsl_tarkh_plain8_dp4a_, ds_tarkh_plain8_dp4a_);

        for (int i = 0; i < 4; ++i) {
            if (pipe_tarkh_tvq_dp4a_64_[i] && vkDestroyPipeline_) vkDestroyPipeline_(dev_, pipe_tarkh_tvq_dp4a_64_[i], nullptr);
            if (pipe_tarkh_tvq_dp4a_32_[i] && vkDestroyPipeline_) vkDestroyPipeline_(dev_, pipe_tarkh_tvq_dp4a_32_[i], nullptr);
            pipe_tarkh_tvq_dp4a_64_[i] = VK_NULL_HANDLE;
            pipe_tarkh_tvq_dp4a_32_[i] = VK_NULL_HANDLE;
        }
        if (layout_tarkh_tvq_dp4a_ && vkDestroyPipelineLayout_) vkDestroyPipelineLayout_(dev_, layout_tarkh_tvq_dp4a_, nullptr);
        if (dsl_tarkh_tvq_dp4a_ && vkDestroyDescriptorSetLayout_) vkDestroyDescriptorSetLayout_(dev_, dsl_tarkh_tvq_dp4a_, nullptr);
        layout_tarkh_tvq_dp4a_ = VK_NULL_HANDLE;
        dsl_tarkh_tvq_dp4a_ = VK_NULL_HANDLE;
        ds_tarkh_tvq_dp4a_ = VK_NULL_HANDLE;

        // Destroy pipes sharing layout_tarkh_hbcq_a8_64_ before destroying the shared layout!
        if (pipe_tarkh_hbcq_dp4a_ && vkDestroyPipeline_) vkDestroyPipeline_(dev_, pipe_tarkh_hbcq_dp4a_, nullptr);
        pipe_tarkh_hbcq_dp4a_ = VK_NULL_HANDLE;
        ds_tarkh_hbcq_dp4a_ = VK_NULL_HANDLE;
        if (layout_tarkh_hbcq_dp4a_ && layout_tarkh_hbcq_dp4a_ != layout_tarkh_hbcq_a8_64_ && vkDestroyPipelineLayout_) {
            vkDestroyPipelineLayout_(dev_, layout_tarkh_hbcq_dp4a_, nullptr);
        }
        layout_tarkh_hbcq_dp4a_ = VK_NULL_HANDLE;
        if (dsl_tarkh_hbcq_dp4a_ && dsl_tarkh_hbcq_dp4a_ != dsl_tarkh_hbcq_a8_64_ && vkDestroyDescriptorSetLayout_) {
            vkDestroyDescriptorSetLayout_(dev_, dsl_tarkh_hbcq_dp4a_, nullptr);
        }
        dsl_tarkh_hbcq_dp4a_ = VK_NULL_HANDLE;

        if (pipe_tarkh_hbcq_a8_32_ && vkDestroyPipeline_) vkDestroyPipeline_(dev_, pipe_tarkh_hbcq_a8_32_, nullptr);
        pipe_tarkh_hbcq_a8_32_ = VK_NULL_HANDLE;
        ds_tarkh_hbcq_a8_32_ = VK_NULL_HANDLE;
        if (layout_tarkh_hbcq_a8_32_ && layout_tarkh_hbcq_a8_32_ != layout_tarkh_hbcq_a8_64_ && vkDestroyPipelineLayout_) {
            vkDestroyPipelineLayout_(dev_, layout_tarkh_hbcq_a8_32_, nullptr);
        }
        layout_tarkh_hbcq_a8_32_ = VK_NULL_HANDLE;
        if (dsl_tarkh_hbcq_a8_32_ && dsl_tarkh_hbcq_a8_32_ != dsl_tarkh_hbcq_a8_64_ && vkDestroyDescriptorSetLayout_) {
            vkDestroyDescriptorSetLayout_(dev_, dsl_tarkh_hbcq_a8_32_, nullptr);
        }
        dsl_tarkh_hbcq_a8_32_ = VK_NULL_HANDLE;

        drop(pipe_tarkh_hbcq_a8_64_, layout_tarkh_hbcq_a8_64_, dsl_tarkh_hbcq_a8_64_, ds_tarkh_hbcq_a8_64_);
        for (int i = 0; i < 4; ++i) bound_p8_gen_[i] = 0;
        for (int i = 0; i < 3; ++i) bound_hbcq_gen_[i] = 0;
        for (int i = 0; i < 5; ++i) bound_p8_dp4a_gen_[i] = 0;
        for (int i = 0; i < 5; ++i) bound_tvq_dp4a_gen_[i] = 0;
        for (int i = 0; i < 4; ++i) bound_hbcq_dp4a_gen_[i] = 0;
        for (int i = 0; i < 4; ++i) bound_hbcq_a8_64_gen_[i] = 0;
        for (int i = 0; i < 4; ++i) bound_hbcq_a8_32_gen_[i] = 0;
        tarkh_ready_ = false;
        tarkh_fp16_active_ = false;
        tarkh_dp4a_active_ = false;
        tarkh_tvq_active_ = false;
        tarkh_a8_ready_ = false;
    }

    bool create_tarkh_pipelines(bool try_fp16) {
        bool base_ok = false;
        if (try_fp16) {
            const bool ok_p8 = make_pipe(qc::vk_tarkh::kSpvTarkhPlain8Fp16, sizeof(qc::vk_tarkh::kSpvTarkhPlain8Fp16),
                                         4, 16, dsl_tarkh_plain8_, layout_tarkh_plain8_, pipe_tarkh_plain8_, ds_tarkh_plain8_);
            const bool ok_hb = ok_p8 && make_pipe(qc::vk_tarkh::kSpvTarkhHbcqFp16, sizeof(qc::vk_tarkh::kSpvTarkhHbcqFp16),
                                                  3, 20, dsl_tarkh_hbcq_, layout_tarkh_hbcq_, pipe_tarkh_hbcq_, ds_tarkh_hbcq_);
            if (ok_hb) {
                tarkh_fp16_active_ = true;
                base_ok = true;
            } else {
                destroy_tarkh_pipelines();
            }
        }
        if (!base_ok) {
            const bool ok_p8 = make_pipe(qc::vk_tarkh::kSpvTarkhPlain8Fp32, sizeof(qc::vk_tarkh::kSpvTarkhPlain8Fp32),
                                         4, 16, dsl_tarkh_plain8_, layout_tarkh_plain8_, pipe_tarkh_plain8_, ds_tarkh_plain8_);
            const bool ok_hb = ok_p8 && make_pipe(qc::vk_tarkh::kSpvTarkhHbcqFp32, sizeof(qc::vk_tarkh::kSpvTarkhHbcqFp32),
                                                  3, 20, dsl_tarkh_hbcq_, layout_tarkh_hbcq_, pipe_tarkh_hbcq_, ds_tarkh_hbcq_);
            if (ok_hb) {
                tarkh_fp16_active_ = false;
                base_ok = true;
            } else {
                destroy_tarkh_pipelines();
                return false;
            }
        }
        // Always build pure-Vulkan-1.1 compact-A8 H-BCQ outer-product FP32 pipelines (4x smaller X upload, 404 GF/s!)
        // Share ONE VkDescriptorSetLayout + VkPipelineLayout across 64x64, 32x32, and DP4A for 100% single-submit MoE compatibility!
        const bool ok_a8_64 = make_pipe(qc::vk_tarkh::kSpvTarkhHbcqA8Fp32_64x64, sizeof(qc::vk_tarkh::kSpvTarkhHbcqA8Fp32_64x64),
                                        4, 20, dsl_tarkh_hbcq_a8_64_, layout_tarkh_hbcq_a8_64_, pipe_tarkh_hbcq_a8_64_, ds_tarkh_hbcq_a8_64_);
        const bool ok_a8_32 = ok_a8_64 && make_pipe_with_layout(
                                            qc::vk_tarkh::kSpvTarkhHbcqA8Fp32_32x32, sizeof(qc::vk_tarkh::kSpvTarkhHbcqA8Fp32_32x32),
                                            dsl_tarkh_hbcq_a8_64_, layout_tarkh_hbcq_a8_64_, pipe_tarkh_hbcq_a8_32_, ds_tarkh_hbcq_a8_32_);
        tarkh_a8_ready_ = ok_a8_32;

        // Pre-allocate Vulkan 1.1 descriptor set pool for single-submit batched MoE prefill (256 sets x 4 SSBOs).
        if (tarkh_a8_ready_ && dsl_tarkh_hbcq_a8_64_) {
            VkDescriptorPoolSize mps { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxMoeBatchSets * 4u };
            VkDescriptorPoolCreateInfo mdpci {
                VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, kMaxMoeBatchSets, 1, &mps
            };
            if (vkCreateDescriptorPool_(dev_, &mdpci, nullptr, &dpool_moe_) == VK_SUCCESS) {
                std::vector<VkDescriptorSetLayout> layouts(kMaxMoeBatchSets, dsl_tarkh_hbcq_a8_64_);
                ds_moe_.assign(kMaxMoeBatchSets, VK_NULL_HANDLE);
                VkDescriptorSetAllocateInfo mdsai {
                    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                    dpool_moe_, kMaxMoeBatchSets, layouts.data()
                };
                if (vkAllocateDescriptorSets_(dev_, &mdsai, ds_moe_.data()) != VK_SUCCESS) {
                    ds_moe_.clear();
                    vkDestroyDescriptorPool_(dev_, dpool_moe_, nullptr);
                    dpool_moe_ = VK_NULL_HANDLE;
                }
            }
        }

        // Build hardware DP4A (VK_KHR_shader_integer_dot_product) pipelines when supported!
        tarkh_dp4a_active_ = false;
        tarkh_tvq_active_ = false;
        if (dp4a_supported_) {
            const bool ok_p8d = make_pipe(qc::vk_tarkh::kSpvTarkhPlain8Dp4a, sizeof(qc::vk_tarkh::kSpvTarkhPlain8Dp4a),
                                          5, 16, dsl_tarkh_plain8_dp4a_, layout_tarkh_plain8_dp4a_, pipe_tarkh_plain8_dp4a_, ds_tarkh_plain8_dp4a_);
            const bool ok_hbd = ok_p8d && (
                (dsl_tarkh_hbcq_a8_64_ && layout_tarkh_hbcq_a8_64_)
                    ? make_pipe_with_layout(qc::vk_tarkh::kSpvTarkhHbcqDp4a, sizeof(qc::vk_tarkh::kSpvTarkhHbcqDp4a),
                                            dsl_tarkh_hbcq_a8_64_, layout_tarkh_hbcq_a8_64_, pipe_tarkh_hbcq_dp4a_, ds_tarkh_hbcq_dp4a_)
                    : make_pipe(qc::vk_tarkh::kSpvTarkhHbcqDp4a, sizeof(qc::vk_tarkh::kSpvTarkhHbcqDp4a),
                                4, 20, dsl_tarkh_hbcq_dp4a_, layout_tarkh_hbcq_dp4a_, pipe_tarkh_hbcq_dp4a_, ds_tarkh_hbcq_dp4a_));
            if (ok_hbd) {
                tarkh_dp4a_active_ = true;
            }

            // Tarkh v2.0.5 Hardware DP4A TVQ2 / TVQ2p5 / TVQ3 / TVQ4 pipelines (64x64 + 64x32),
            // sharing ONE 5-SSBO / 16B-push-constant layout (disabled cleanly via TARKH_VK_TVQ=0).
            if (tvq_env_allowed_) {
                const bool ok_tvq =
                    make_pipe(qc::vk_tarkh::kSpvTarkhTvq2Dp4a_64x64, sizeof(qc::vk_tarkh::kSpvTarkhTvq2Dp4a_64x64),
                              5, 16, dsl_tarkh_tvq_dp4a_, layout_tarkh_tvq_dp4a_,
                              pipe_tarkh_tvq_dp4a_64_[0], ds_tarkh_tvq_dp4a_) &&
                    make_pipe_only(qc::vk_tarkh::kSpvTarkhTvq2p5Dp4a_64x64, sizeof(qc::vk_tarkh::kSpvTarkhTvq2p5Dp4a_64x64),
                                   layout_tarkh_tvq_dp4a_, pipe_tarkh_tvq_dp4a_64_[1]) &&
                    make_pipe_only(qc::vk_tarkh::kSpvTarkhTvq3Dp4a_64x64, sizeof(qc::vk_tarkh::kSpvTarkhTvq3Dp4a_64x64),
                                   layout_tarkh_tvq_dp4a_, pipe_tarkh_tvq_dp4a_64_[2]) &&
                    make_pipe_only(qc::vk_tarkh::kSpvTarkhTvq4Dp4a_64x64, sizeof(qc::vk_tarkh::kSpvTarkhTvq4Dp4a_64x64),
                                   layout_tarkh_tvq_dp4a_, pipe_tarkh_tvq_dp4a_64_[3]) &&
                    make_pipe_only(qc::vk_tarkh::kSpvTarkhTvq2Dp4a_64x32, sizeof(qc::vk_tarkh::kSpvTarkhTvq2Dp4a_64x32),
                                   layout_tarkh_tvq_dp4a_, pipe_tarkh_tvq_dp4a_32_[0]) &&
                    make_pipe_only(qc::vk_tarkh::kSpvTarkhTvq2p5Dp4a_64x32, sizeof(qc::vk_tarkh::kSpvTarkhTvq2p5Dp4a_64x32),
                                   layout_tarkh_tvq_dp4a_, pipe_tarkh_tvq_dp4a_32_[1]) &&
                    make_pipe_only(qc::vk_tarkh::kSpvTarkhTvq3Dp4a_64x32, sizeof(qc::vk_tarkh::kSpvTarkhTvq3Dp4a_64x32),
                                   layout_tarkh_tvq_dp4a_, pipe_tarkh_tvq_dp4a_32_[2]) &&
                    make_pipe_only(qc::vk_tarkh::kSpvTarkhTvq4Dp4a_64x32, sizeof(qc::vk_tarkh::kSpvTarkhTvq4Dp4a_64x32),
                                   layout_tarkh_tvq_dp4a_, pipe_tarkh_tvq_dp4a_32_[3]);
                if (ok_tvq) {
                    tarkh_tvq_active_ = true;
                    // Pre-allocate Vulkan 1.1 descriptor set pool for single-submit batched TVQ MoE prefill (256 sets x 5 SSBOs).
                    VkDescriptorPoolSize tmps { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxMoeBatchSets * 5u };
                    VkDescriptorPoolCreateInfo tmdpci {
                        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, kMaxMoeBatchSets, 1, &tmps
                    };
                    if (vkCreateDescriptorPool_(dev_, &tmdpci, nullptr, &dpool_moe_tvq_) == VK_SUCCESS) {
                        std::vector<VkDescriptorSetLayout> tlayouts(kMaxMoeBatchSets, dsl_tarkh_tvq_dp4a_);
                        ds_moe_tvq_.assign(kMaxMoeBatchSets, VK_NULL_HANDLE);
                        VkDescriptorSetAllocateInfo tmdsai {
                            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                            dpool_moe_tvq_, kMaxMoeBatchSets, tlayouts.data()
                        };
                        if (vkAllocateDescriptorSets_(dev_, &tmdsai, ds_moe_tvq_.data()) != VK_SUCCESS) {
                            ds_moe_tvq_.clear();
                            vkDestroyDescriptorPool_(dev_, dpool_moe_tvq_, nullptr);
                            dpool_moe_tvq_ = VK_NULL_HANDLE;
                        }
                    }
                }
            }
        }
        tarkh_ready_ = true;
        return true;
    }

    void release_prefill_stage_locked() {
        if (!ready_ || !dev_) return;
        const bool had_stage = (w_stage_.buf || s_stage_.buf || x_stage_.buf || sx_stage_.buf || y_stage_.buf);
        if (had_stage && vkQueueWaitIdle_ && queue_) {
            vkQueueWaitIdle_(queue_);
        }
        free_buf(w_stage_);
        free_buf(s_stage_);
        free_buf(x_stage_);
        free_buf(sx_stage_);
        free_buf(y_stage_);
        for (int i = 0; i < 4; ++i) bound_p8_gen_[i] = 0;
        for (int i = 0; i < 3; ++i) bound_hbcq_gen_[i] = 0;
        for (int i = 0; i < 5; ++i) bound_p8_dp4a_gen_[i] = 0;
        for (int i = 0; i < 5; ++i) bound_tvq_dp4a_gen_[i] = 0;
        for (int i = 0; i < 4; ++i) bound_hbcq_dp4a_gen_[i] = 0;
        for (int i = 0; i < 4; ++i) bound_hbcq_a8_64_gen_[i] = 0;
        for (int i = 0; i < 4; ++i) bound_hbcq_a8_32_gen_[i] = 0;
        if (moe_subs_.capacity() > 64) { std::vector<MoeSubDispatch>().swap(moe_subs_); }
        else { moe_subs_.clear(); }
        if (tvq_moe_subs_.capacity() > 64) { std::vector<TvqMoeSubDispatch>().swap(tvq_moe_subs_); }
        else { tvq_moe_subs_.clear(); }
        if (moe_job_spans_.capacity() > 64) { std::vector<MoeJobSpan>().swap(moe_job_spans_); }
        else { moe_job_spans_.clear(); }
        if (moe_mixed_row_map_.capacity() > 1024) { std::vector<uint32_t>().swap(moe_mixed_row_map_); }
        else { moe_mixed_row_map_.clear(); }
        if (moe_buf_infos_.capacity() > 256) { std::vector<VkDescriptorBufferInfo>().swap(moe_buf_infos_); }
        else { moe_buf_infos_.clear(); }
        if (moe_writes_.capacity() > 256) { std::vector<VkWriteDescriptorSet>().swap(moe_writes_); }
        else { moe_writes_.clear(); }
    }

    // Universal <0.5 ms numerical self-check for non-Adreno mobile GPUs (ARM Mali / Immortalis /
    // Samsung Xclipse) whose UMA heap may be uncached or non-coherent.
    //  1) Verifies Plain8 offset-128 staging + flush/invalidate + compute barrier parity.
    //  2) When DP4A TVQ is active, ALSO verifies TVQ2 DP4A (`kSpvTarkhTvq2Dp4a_64x32`) parity against
    //     exact scalar CPU reference so buggy Mali DP4A drivers (e.g. older Mali-G615) are safely gated
    //     while compliant Mali-G720 / Immortalis-G925 / Xclipse GPUs unlock full Hybrid Vulkan Prefill!
    bool verify_mobile_uma_canary(double * out_p8_err = nullptr,
                                  double * out_tvq_err = nullptr,
                                  bool disable_tvq_on_fail = true) {
        if (out_p8_err) *out_p8_err = -1.0;
        if (out_tvq_err) *out_tvq_err = -1.0;
        if (!pipe_tarkh_plain8_ || !layout_tarkh_plain8_ || !ds_tarkh_plain8_) return false;
        constexpr uint32_t kN = 32u, kK = 64u, kB = 4u;
        const size_t w_need = size_t(kN) * size_t(kK);
        const size_t s_need = ((size_t(kN) + 1u) / 2u) * 4u;
        const size_t x_need = size_t(kB) * size_t(kK) * sizeof(float);
        const size_t y_need = size_t(kB) * size_t(kN) * sizeof(float);
        if (!ensure_stage(w_stage_, w_need, 64ULL * 1024) ||
            !ensure_stage(s_stage_, s_need, 16ULL * 1024) ||
            !ensure_stage(x_stage_, x_need, 64ULL * 1024) ||
            !ensure_stage(y_stage_, y_need, 64ULL * 1024)) {
            release_prefill_stage_locked();
            return false;
        }
        ensure_bound_p8();
        auto * wm = static_cast<uint8_t *>(w_stage_.mapped);
        auto * sm = static_cast<uint16_t *>(s_stage_.mapped);
        auto * xm = static_cast<float *>(x_stage_.mapped);
        for (uint32_t r = 0; r < kN; ++r) {
            sm[r] = fp32_to_fp16(0.25f);
            for (uint32_t k = 0; k < kK; ++k) {
                // Plain8 format stores signed weights with +128 unsigned bias (`int(u8) - 128`)!
                const int q = ((int(r * 7u + k * 3u) % 11) - 5);
                wm[r * kK + k] = static_cast<uint8_t>(q + 128);
            }
        }
        for (uint32_t b = 0; b < kB; ++b) {
            for (uint32_t k = 0; k < kK; ++k) {
                xm[b * kK + k] = static_cast<float>(((int(b * 5u + k) % 9) - 4)) * 0.125f;
            }
        }
        if (w_stage_.non_coherent) flush_uma(w_stage_);
        if (s_stage_.non_coherent) flush_uma(s_stage_);
        if (x_stage_.non_coherent) flush_uma(x_stage_);
        const uint32_t pc[4] = { kN, kK, kB, 0u };
        if (!dispatch_tarkh_sync(pipe_tarkh_plain8_, layout_tarkh_plain8_, ds_tarkh_plain8_,
                                 pc, 16u, 1u, 1u)) {
            release_prefill_stage_locked();
            return false;
        }
        if (y_stage_.non_coherent) invalidate_uma(y_stage_);
        const auto * ym = static_cast<const float *>(y_stage_.mapped);
        float max_err = 0.0f;
        bool p8_ok = true;
        for (uint32_t b = 0; b < kB && p8_ok; ++b) {
            for (uint32_t r = 0; r < kN; ++r) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < kK; ++k) {
                    const float wv = static_cast<float>(static_cast<int>(wm[r * kK + k]) - 128) * 0.25f;
                    ref += wv * xm[b * kK + k];
                }
                const float got = ym[b * kN + r];
                if (!std::isfinite(got)) { p8_ok = false; break; }
                max_err = std::max(max_err, std::fabs(got - ref));
            }
        }
        if (out_p8_err) *out_p8_err = static_cast<double>(max_err);
        if (!p8_ok || max_err >= 1e-2f) {
            if (disable_tvq_on_fail) {
                tarkh_ready_ = false;
                tarkh_a8_ready_ = false;
                tarkh_dp4a_active_ = false;
                tarkh_tvq_active_ = false;
            }
            release_prefill_stage_locked();
            return false;
        }

        // Phase 2: Live TVQ2 DP4A numerical parity canary (exact shader used by .tarkh hybrid prefill!)
        if (tarkh_tvq_active_ && pipe_tarkh_tvq_dp4a_32_[0] && layout_tarkh_tvq_dp4a_ && ds_tarkh_tvq_dp4a_) {
            constexpr uint32_t tN = 64u, tK = 128u, tB = 8u;
            constexpr float tUnit = 0.015625f;
            auto next_u32 = [](uint32_t & st) -> uint32_t {
                st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st;
            };
            uint32_t rng = 0x5A17D82Au;
            std::vector<int8_t> cb(32);
            for (auto & c : cb) c = static_cast<int8_t>(static_cast<int>(next_u32(rng) % 241u) - 120);
            std::vector<uint16_t> sr(tN);
            for (uint32_t r = 0; r < tN; ++r) {
                sr[r] = qc::tarkh::f32_to_f16_rne(0.20f + 0.015f * static_cast<float>(r & 31u));
            }
            std::vector<uint8_t> idx(size_t(tN) * size_t(tK / 2u));
            for (auto & v : idx) v = static_cast<uint8_t>(next_u32(rng) & 15u);
            std::vector<uint8_t> packed;
            qc::tarkh::pack_tvq_from_indices(qc::tarkh::TvqCode::TVQ2, int(tN), int(tK), idx.data(), packed);
            std::vector<int8_t> xq(size_t(tB) * size_t(tK));
            for (auto & x : xq) x = static_cast<int8_t>(static_cast<int>(next_u32(rng) % 201u) - 100);
            std::vector<float> sx(tB);
            for (uint32_t b = 0; b < tB; ++b) sx[b] = 0.02f + 0.005f * static_cast<float>(b);

            const size_t tw_need = packed.size() + 16u;
            const size_t ts_need = 128u + size_t(tN) * sizeof(uint16_t) + 16u;
            const size_t tx_need = xq.size() + 16u;
            const size_t tsx_need = size_t(tB) * sizeof(float);
            const size_t ty_need = size_t(tB) * size_t(tN) * sizeof(float);
            bool tvq_ok = false;
            float tvq_max_err = 1e9f;
            if (ensure_stage(w_stage_, tw_need, 64ULL * 1024) &&
                ensure_stage(s_stage_, ts_need, 16ULL * 1024) &&
                ensure_stage(x_stage_, tx_need, 64ULL * 1024) &&
                ensure_stage(sx_stage_, tsx_need, 4ULL * 1024) &&
                ensure_stage(y_stage_, ty_need, 64ULL * 1024)) {
                ensure_bound_tvq_dp4a();
                std::memcpy(w_stage_.mapped, packed.data(), packed.size());
                std::memset(static_cast<uint8_t *>(w_stage_.mapped) + packed.size(), 0, 16u);
                auto * sm_b = static_cast<uint8_t *>(s_stage_.mapped);
                std::memset(sm_b, 0, ts_need);
                std::memcpy(sm_b, cb.data(), cb.size());
                std::memcpy(sm_b + 128u, sr.data(), sr.size() * sizeof(uint16_t));
                std::memcpy(x_stage_.mapped, xq.data(), xq.size());
                std::memset(static_cast<uint8_t *>(x_stage_.mapped) + xq.size(), 0, 16u);
                std::memcpy(sx_stage_.mapped, sx.data(), tsx_need);
                if (w_stage_.non_coherent) flush_uma(w_stage_);
                if (s_stage_.non_coherent) flush_uma(s_stage_);
                if (x_stage_.non_coherent) flush_uma(x_stage_);
                if (sx_stage_.non_coherent) flush_uma(sx_stage_);

                struct TvqPC { uint32_t N; uint32_t K; uint32_t B; float unit; };
                const TvqPC tpc { tN, tK, tB, tUnit };
                if (dispatch_tarkh_sync(pipe_tarkh_tvq_dp4a_32_[0], layout_tarkh_tvq_dp4a_, ds_tarkh_tvq_dp4a_,
                                        &tpc, sizeof(tpc), 1u, 1u)) {
                    if (y_stage_.non_coherent) invalidate_uma(y_stage_);
                    const auto * tym = static_cast<const float *>(y_stage_.mapped);
                    tvq_max_err = 0.0f;
                    tvq_ok = true;
                    for (uint32_t b = 0; b < tB && tvq_ok; ++b) {
                        const int8_t * xb = xq.data() + size_t(b) * tK;
                        for (uint32_t r = 0; r < tN; ++r) {
                            const uint8_t * ri = idx.data() + size_t(r) * (tK / 2u);
                            int64_t dot = 0;
                            for (uint32_t p = 0; p < tK / 2u; ++p) {
                                const uint32_t ci = ri[p];
                                dot += int32_t(cb[ci]) * int32_t(xb[2u * p]) +
                                       int32_t(cb[16u + ci]) * int32_t(xb[2u * p + 1u]);
                            }
                            const float ref = float(dot) * (qc::tarkh::f16_to_f32(sr[r]) * tUnit * sx[b]);
                            const float got = tym[size_t(b) * tN + r];
                            if (!std::isfinite(got)) { tvq_ok = false; break; }
                            const float rel = std::fabs(got - ref) / std::max(1.0f, std::fabs(ref));
                            tvq_max_err = std::max(tvq_max_err, rel);
                        }
                    }
                    if (tvq_max_err >= 1e-3f) tvq_ok = false;
                }
            }
            if (out_tvq_err) *out_tvq_err = static_cast<double>(tvq_max_err);
            if (!tvq_ok) {
                if (disable_tvq_on_fail) {
                    // Fail closed for buggy DP4A drivers (e.g. broken Mali-G615 driver): disable DP4A/TVQ
                    // and fall back cleanly to safe CPU prefill rather than emitting garbage tokens!
                    tarkh_tvq_active_ = false;
                    tarkh_dp4a_active_ = false;
                }
                release_prefill_stage_locked();
                return false;
            }
        }
        release_prefill_stage_locked();
        return true;
    }

    bool create_pipelines(bool try_fp16) {
        VkDescriptorPoolSize ps { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128 };
        VkDescriptorPoolCreateInfo dpci { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 32, 1, &ps };
        if (vkCreateDescriptorPool_(dev_, &dpci, nullptr, &dpool_) != VK_SUCCESS) return false;
        const bool legacy_ok = make_pipe(kSpvBwStream, sizeof(kSpvBwStream), 2, 8, dsl_bw_, layout_bw_, pipe_bw_, ds_bw_) &&
                               make_pipe(kSpvGemmPackedQ4, sizeof(kSpvGemmPackedQ4), 3, 12, dsl_gemm_, layout_gemm_, pipe_gemm_, ds_gemm_);
        const bool tarkh_ok = create_tarkh_pipelines(try_fp16);
        return legacy_ok || tarkh_ok;
    }
};

#else
class AdrenoVk {
public:
    using HbcqMoeJob = qc::HbcqMoeJob;
    using TvqMoeJob = qc::TvqMoeJob;
    struct Buf { void * buf = nullptr; void * mapped = nullptr; size_t size = 0; bool non_coherent = false; };
    static bool env_vk_disabled() noexcept {
        const char * s = std::getenv("TARKH_NO_VK");
        if (s && s[0] && !(s[0] == '0' && s[1] == '\0')) return true;
        const char * cap = std::getenv("QUANTA_GPU_CAP_PCT");
        if (cap && cap[0] != '\0') {
            char * endp = nullptr;
            const long v = std::strtol(cap, &endp, 10);
            if (endp != cap && v <= 0) return true;
        }
        return false;
    }
    bool available() const { return false; }
    bool tarkh_ready() const { return false; }
    bool tarkh_dp4a_active() const { return false; }
    bool tarkh_tvq_active() const { return false; }
    bool tarkh_a8_ready() const { return false; }
    bool tarkh_moe_batch_ready() const { return false; }
    bool tarkh_tvq_moe_batch_ready() const { return false; }
    bool tarkh_fp16_active() const { return false; }
    bool tarkh_host_zerocopy_active() const { return false; }
    double tarkh_moe_gpu_frac() const { return 0.0; }
    bool tarkh_moe_gpu_frac_overridden() const { return false; }
    void set_tarkh_moe_gpu_frac(double) {}
    size_t min_ssbo_align() const { return 256u; }
    static constexpr size_t max_moe_w_stage_bytes() { return 48ULL * 1024 * 1024; }
    static constexpr size_t max_moe_s_stage_bytes() { return 4ULL * 1024 * 1024; }
    static constexpr size_t max_moe_x_stage_bytes() { return 16ULL * 1024 * 1024; }
    static constexpr size_t max_moe_y_stage_bytes() { return 32ULL * 1024 * 1024; }
    static constexpr uint32_t max_moe_batch_sets() { return 256u; }
    static inline bool can_hbcq_moe_job(const qc::tarkh::HbcqMatrixView &) { return false; }
    static inline uint32_t hbcq_moe_job_sub_count(const qc::tarkh::HbcqMatrixView &) { return 0u; }
    static inline size_t hbcq_moe_job_w_bytes(const qc::tarkh::HbcqMatrixView &, size_t = 256u) { return 0u; }
    static inline bool can_tvq_moe_job(const qc::tarkh::TarkhVqMatrixView &) { return false; }
    static inline size_t tvq_moe_job_w_bytes(const qc::tarkh::TarkhVqMatrixView &, size_t = 256u) { return 0u; }
    static inline size_t tvq_moe_job_s_bytes(const qc::tarkh::TarkhVqMatrixView &, size_t = 256u) { return 0u; }
    bool unified_uma() const { return false; }
    bool has_host_cached_uma() const { return false; }
    static bool is_xclipse_gpu(uint32_t vendor_id, const std::string & dev_name,
                               bool is_integrated, bool is_android) {
        if (vendor_id == 0x144Du) return true;
        std::string ln;
        ln.reserve(dev_name.size());
        for (unsigned char c : dev_name) {
            ln.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : static_cast<char>(c));
        }
        if (ln.find("xclipse") != std::string::npos) return true;
        if (is_android && vendor_id == 0x1002u && is_integrated) return true;
        return false;
    }
    static bool is_mali_or_xclipse_gpu(uint32_t vendor_id, const std::string & dev_name,
                                       bool is_integrated, bool is_android) {
        return vendor_id == 0x13B5u || is_xclipse_gpu(vendor_id, dev_name, is_integrated, is_android);
    }
    bool has_mobile_uma_prefill() const { return false; }
    uint32_t vendor_id() const { return 0u; }
    bool mobile_uma_canary_ok() const { return false; }
    bool is_xclipse() const { return false; }
    bool is_mali_or_xclipse() const { return false; }
    bool run_mobile_prefill_self_test(double * = nullptr, double * = nullptr) { return false; }
    const std::string & device_name() const { static const std::string kNone = "none"; return kNone; }
    bool init(bool = true, bool = true) { return false; }
    void shutdown() {}
    bool alloc_uma(size_t, Buf &, bool = true) { return false; }
    bool alloc_uma_cached_only(size_t, Buf &) { return false; }
    void flush_uma(const Buf &) {}
    void free_uma(Buf &) {}
    void release_prefill_stage() {}
    bool gemm_packed_q4_submit(const Buf &, uint32_t, uint32_t, const float * const *, int) { return false; }
    void gemm_packed_q4_wait(uint32_t, int, float * const *) {}
    bool gemm_packed_q4(const Buf &, uint32_t, uint32_t, const float * const *, int, float * const *) { return false; }
    bool gemm_tarkh_plain8(const uint8_t *, const uint16_t *, uint32_t, uint32_t, const float *, uint32_t, float *, ThreadPool * = nullptr) { return false; }
    bool gemm_tarkh_plain8(const uint8_t *, const uint16_t *, uint32_t, uint32_t, const float * const *, uint32_t, float * const *, ThreadPool * = nullptr) { return false; }
    bool gemm_tarkh_plain8(const uint8_t *, const uint16_t *, uint32_t, uint32_t, const float *, uint32_t, float * const *, ThreadPool * = nullptr) { return false; }
    bool gemm_tarkh_hbcq(const uint8_t *, uint32_t, uint32_t, uint32_t, const float *, uint32_t, float *, ThreadPool * = nullptr) { return false; }
    bool gemm_tarkh_hbcq(const uint8_t *, uint32_t, uint32_t, uint32_t, const float * const *, uint32_t, float * const *, ThreadPool * = nullptr) { return false; }
    bool gemm_tarkh_hbcq(const uint8_t *, uint32_t, uint32_t, uint32_t, const float *, uint32_t, float * const *, ThreadPool * = nullptr) { return false; }
    template <typename CpuTailFn>
    bool gemm_tarkh_plain8_a8_hybrid(const uint8_t *, const uint16_t *, uint32_t, uint32_t,
                                     const int8_t * const *, const float *, uint32_t, float * const *,
                                     ThreadPool *, CpuTailFn &&) { return false; }
    template <typename CpuTailFn>
    bool gemm_tarkh_hbcq_a8_hybrid(const uint8_t *, uint32_t, uint32_t, uint32_t,
                                   const int8_t * const *, const float *, uint32_t, float * const *,
                                   ThreadPool *, CpuTailFn &&) { return false; }
    bool gemm_tarkh_hbcq_a8_batch_moe_hybrid(const std::vector<HbcqMoeJob> &,
                                             const std::function<void()> &,
                                             ThreadPool * = nullptr) { return false; }
    template <typename CpuTailFn>
    bool gemm_tarkh_tvq_a8_split_n(const qc::tarkh::TarkhVqMatrixView &,
                                   const int8_t * const *, const float *, uint32_t, float * const *,
                                   ThreadPool *, CpuTailFn &&) { return false; }
    bool gemm_tarkh_tvq_a8_batch_moe_hybrid(const std::vector<TvqMoeJob> &,
                                            const std::function<void()> &,
                                            ThreadPool * = nullptr) { return false; }
    void run_benchmark(ThreadPool &) { std::printf("AdrenoVk: Vulkan headers not present.\n"); }
};
#endif

// Partition a list of TvqMoeJobs into wave index ranges [w_beg, w_end) that each fit
// within a single Vulkan submit (<= 48 MiB W, <= 4 MiB S+CB, <= 16 MiB X, <= 32 MiB Y, <= 256 sets).
inline void partition_tvq_moe_waves(const AdrenoVk & vk,
                                    const std::vector<TvqMoeJob> & jobs,
                                    std::vector<std::pair<size_t, size_t>> & out_waves) {
    out_waves.clear();
    if (jobs.empty()) return;
    const size_t align = std::max<size_t>(64u, vk.min_ssbo_align());
    auto aup = [&](size_t v) -> size_t { return ((v + align - 1u) / align) * align; };
    const size_t max_w = AdrenoVk::max_moe_w_stage_bytes();
    const size_t max_s = AdrenoVk::max_moe_s_stage_bytes();
    const size_t max_x = AdrenoVk::max_moe_x_stage_bytes();
    const size_t max_y = AdrenoVk::max_moe_y_stage_bytes();
    const uint32_t max_sets = AdrenoVk::max_moe_batch_sets();

    size_t j0 = 0;
    while (j0 < jobs.size()) {
        size_t w_acc = 0, s_acc = 0, x_acc = 0, y_acc = 0;
        uint32_t cnt = 0;
        size_t j1 = j0;
        while (j1 < jobs.size()) {
            const auto & jb = jobs[j1];
            const size_t w_add = AdrenoVk::tvq_moe_job_w_bytes(*jb.w, align);
            const size_t s_add = AdrenoVk::tvq_moe_job_s_bytes(*jb.w, align);
            const size_t x_add = aup(static_cast<size_t>(jb.m) * static_cast<size_t>(jb.w->K));
            const size_t y_add = aup(static_cast<size_t>(jb.m) * static_cast<size_t>(jb.w->N) * sizeof(float));
            if (j1 > j0 && (cnt + 1u > max_sets || w_acc + w_add > max_w || s_acc + s_add > max_s ||
                            x_acc + x_add > max_x || y_acc + y_add > max_y)) {
                break;
            }
            w_acc += w_add;
            s_acc += s_add;
            x_acc += x_add;
            y_acc += y_add;
            ++cnt;
            ++j1;
        }
        out_waves.emplace_back(j0, j1);
        j0 = j1;
    }
}

// Partition a list of HbcqMoeJobs into wave index ranges [w_beg, w_end) that each fit
// within a single Vulkan submit (<= 48 MiB W, <= 16 MiB X, <= 32 MiB Y, <= 256 descriptor sets).
inline void partition_hbcq_moe_waves(const AdrenoVk & vk,
                                     const std::vector<HbcqMoeJob> & jobs,
                                     std::vector<std::pair<size_t, size_t>> & out_waves) {
    out_waves.clear();
    if (jobs.empty()) return;
    const size_t align = std::max<size_t>(64u, vk.min_ssbo_align());
    auto aup = [&](size_t v) -> size_t { return ((v + align - 1u) / align) * align; };
    const size_t max_w = AdrenoVk::max_moe_w_stage_bytes();
    const size_t max_x = AdrenoVk::max_moe_x_stage_bytes();
    const size_t max_y = AdrenoVk::max_moe_y_stage_bytes();
    const uint32_t max_s = AdrenoVk::max_moe_batch_sets();

    size_t j0 = 0;
    while (j0 < jobs.size()) {
        size_t w_acc = 0, x_acc = 0, y_acc = 0;
        uint32_t s_acc = 0;
        size_t j1 = j0;
        while (j1 < jobs.size()) {
            const auto & jb = jobs[j1];
            const size_t w_add = AdrenoVk::hbcq_moe_job_w_bytes(*jb.w, align);
            const size_t x_add = aup(static_cast<size_t>(jb.m) * static_cast<size_t>(jb.w->K));
            const size_t y_add = aup(static_cast<size_t>(jb.m) * static_cast<size_t>(jb.w->N) * sizeof(float)) +
                                 (jb.w->is_mixed() ? 3u * align : 0u);
            const uint32_t s_add = AdrenoVk::hbcq_moe_job_sub_count(*jb.w);
            if (j1 > j0 && (s_acc + s_add > max_s || w_acc + w_add > max_w ||
                            x_acc + x_add > max_x || y_acc + y_add > max_y)) {
                break;
            }
            w_acc += w_add;
            x_acc += x_add;
            y_acc += y_add;
            s_acc += s_add;
            ++j1;
        }
        out_waves.emplace_back(j0, j1);
        j0 = j1;
    }
}

// ============================================================================
// v1.3: Non-Swappable Vulkan KGSL HOST_CACHED UMA Chunked Slab Pool
// Allocates 256 MiB DEVICE_LOCAL|HOST_VISIBLE|HOST_CACHED|HOST_COHERENT chunks
// on unrooted Android Adreno GPUs: 0 kB ZRAM swap, +12-18% faster CPU NEON read BW,
// and automatic graceful qc::qc_aligned_alloc() fallback when MemAvailable hits safety floor!
// ============================================================================
class VkLockedSlabPool {
public:
    static constexpr size_t kMaxChunkBytes = 256ULL * 1024 * 1024;
    static constexpr size_t kMinChunkBytes = 32ULL * 1024 * 1024;

    VkLockedSlabPool() = default;
    ~VkLockedSlabPool() { release_all(); }
    VkLockedSlabPool(const VkLockedSlabPool &) = delete;
    VkLockedSlabPool & operator=(const VkLockedSlabPool &) = delete;

    bool init(bool enable_vk, int64_t min_avail_mib = 750) {
        release_all();
        vk_ptr_ = &vk_;
        min_avail_mib_ = min_avail_mib;
        vk_enabled_ = false;
        vk_exhausted_ = false;
        if (!enable_vk) return false;
        if (vk_.init(/*create_compute_pipelines=*/false) && vk_.has_host_cached_uma()) {
            vk_enabled_ = true;
        }
        return vk_enabled_;
    }

    // Share an existing compute AdrenoVk device so allocated HOST_CACHED UMA slabs
    // participate directly in zero-copy GPU dispatch (0 bytes copied into w_stage_!).
    bool init_shared(AdrenoVk * shared_vk, int64_t min_avail_mib = 750) {
        release_all();
        min_avail_mib_ = min_avail_mib;
        vk_enabled_ = false;
        vk_exhausted_ = false;
        if (shared_vk && shared_vk->available() && shared_vk->has_host_cached_uma()) {
            vk_ptr_ = shared_vk;
            vk_enabled_ = true;
            return true;
        }
        vk_ptr_ = &vk_;
        return false;
    }

    bool vk_active() const { return vk_enabled_; }
    size_t vk_locked_bytes() const { return vk_bytes_; }
    int vk_locked_mib() const { return static_cast<int>(vk_bytes_ / (1024u * 1024u)); }
    size_t fallback_bytes() const { return fb_bytes_; }

    uint8_t * alloc_vk_only(size_t nbytes, size_t align = 64, size_t hint_remaining = 0) {
        if (!vk_enabled_ || vk_exhausted_ || !vk_ptr_ || nbytes == 0) return nullptr;
        align = std::max<size_t>(std::max<size_t>(64u, vk_ptr_->min_ssbo_align()), align);
        if (!vk_chunks_.empty()) {
            auto & cur = vk_chunks_.back();
            const size_t aligned_used = (cur.used + align - 1u) & ~(align - 1u);
            if (aligned_used + nbytes + 16u <= cur.buf.size) {
                cur.used = aligned_used + nbytes;
                return static_cast<uint8_t *>(cur.buf.mapped) + aligned_used;
            }
        }
        const size_t min_need = nbytes + 16u;
        size_t want = std::max(min_need, std::min(kMaxChunkBytes, std::max(kMinChunkBytes, hint_remaining)));
        want = (want + 4095u) & ~size_t(4095u);
        const int64_t avail = read_mem_avail_mib();
        if (avail >= 0) {
            const int64_t headroom_mib = avail - min_avail_mib_;
            if (headroom_mib <= 0) {
                vk_exhausted_ = true;
                return nullptr;
            }
            const size_t max_safe = static_cast<size_t>(headroom_mib) * 1024u * 1024u;
            if (want > max_safe) {
                if (min_need > max_safe) {
                    vk_exhausted_ = true;
                    return nullptr;
                }
                want = max_safe & ~size_t(4095u);
                if (want < min_need) {
                    vk_exhausted_ = true;
                    return nullptr;
                }
            }
        }
        AdrenoVk::Buf b{};
        if (!vk_ptr_->alloc_uma_cached_only(want, b) || !b.mapped) {
            vk_exhausted_ = true;
            return nullptr;
        }
        vk_bytes_ += b.size;
        vk_chunks_.push_back({b, nbytes});
        return static_cast<uint8_t *>(b.mapped);
    }

    uint8_t * alloc(size_t nbytes, size_t align = 64, size_t hint_remaining = 0) {
        if (uint8_t * p = alloc_vk_only(nbytes, align, hint_remaining)) return p;
        align = std::max<size_t>(64, align);
        if (!fb_chunks_.empty()) {
            auto & cur = fb_chunks_.back();
            const size_t aligned_used = (cur.used + align - 1u) & ~(align - 1u);
            if (aligned_used + nbytes <= cur.size) {
                cur.used = aligned_used + nbytes;
                return cur.ptr + aligned_used;
            }
        }
        size_t want = std::max(nbytes, std::min(kMaxChunkBytes, std::max<size_t>(nbytes, hint_remaining)));
        want = (want + 63u) & ~size_t(63u);
        void * raw = nullptr;
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L || defined(__APPLE__) || defined(__ANDROID__)
        if (qc::qc_aligned_alloc(&raw, 64, want) != 0 || !raw) throw std::bad_alloc();
#else
        raw = std::malloc(want);
        if (!raw) throw std::bad_alloc();
#endif
        fb_bytes_ += want;
        fb_chunks_.push_back({static_cast<uint8_t *>(raw), want, nbytes});
        return static_cast<uint8_t *>(raw);
    }

    static void * vk_alloc_cb(void * ctx, size_t nbytes, size_t align, size_t hint_remaining) {
        return ctx ? static_cast<VkLockedSlabPool *>(ctx)->alloc_vk_only(nbytes, align, hint_remaining) : nullptr;
    }

    void release_all() {
        if (vk_ptr_) {
            for (auto & c : vk_chunks_) vk_ptr_->free_uma(c.buf);
        }
        vk_chunks_.clear();
        for (auto & c : fb_chunks_) qc::qc_aligned_free(c.ptr);
        fb_chunks_.clear();
        vk_bytes_ = 0;
        fb_bytes_ = 0;
        vk_exhausted_ = false;
    }

private:
    struct VkChunk { AdrenoVk::Buf buf; size_t used = 0; };
    struct FbChunk { uint8_t * ptr = nullptr; size_t size = 0; size_t used = 0; };

    static int64_t read_mem_avail_mib() {
#if defined(__linux__) || defined(__ANDROID__)
        std::FILE * f = std::fopen("/proc/meminfo", "r");
        if (!f) return -1;
        char line[256];
        int64_t kb = -1;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                kb = std::strtoll(line + 13, nullptr, 10);
                break;
            }
        }
        std::fclose(f);
        return (kb >= 0) ? (kb / 1024) : -1;
#else
        return -1;
#endif
    }

    AdrenoVk vk_;
    AdrenoVk * vk_ptr_ = &vk_;
    bool vk_enabled_ = false;
    bool vk_exhausted_ = false;
    int64_t min_avail_mib_ = 750;
    size_t vk_bytes_ = 0;
    size_t fb_bytes_ = 0;
    std::vector<VkChunk> vk_chunks_;
    std::vector<FbChunk> fb_chunks_;
};

} // namespace qc
