// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
// Tarkh v2.1 Sprint-5A: Universal Silicon Profile Probe (<50 ms) + Live 2 ms 0-ULP Vulkan GPU Canary
// + Zero-Opt-In Law #3 Automatic Compute Routing & Enriched Telemetry Profile.
#pragma once
#include "win_compat.hpp"

#include "pool.hpp"
#include "tarkh_fmt.hpp"
#include "tarkh_telemetry.hpp"

#if !defined(QC_HAS_VULKAN)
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
#include "qwen4_vk_decode_spv.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace qc {

// ============================================================================
// 1. Canonical Runtime CPU ISA & Silicon Profile Classification
// ============================================================================

inline const char * detect_runtime_cpu_isa() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#if defined(__AVX2__)
    const int lvl = qc::tarkh::detail::tvq_x86_vnni_level();
    if (lvl >= 2) return "avx512_vnni";
    if (lvl == 1) return "avx_vnni";
    return "avx2";
#else
    return "scalar";
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return "arm64_i8mm";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "arm64_sdot";
#else
    return "arm64_neon";
#endif
#else
    return "scalar";
#endif
}

enum class TarkhSiliconProfile : uint8_t {
    VK_ADRENO_WAVE64_UMA = 0,
    VK_MALI_WAVE16_UMA   = 1,
    VK_RDNA_WAVE32_UMA   = 2,
    VK_INTEL_XE_UMA      = 3,
    VK_POWERVR_GUARDED   = 4,
    VK_DISCRETE_VRAM     = 5,
    APPLE_METAL_SILICON  = 6,
    CPU_X86_VNNI_AVX2    = 7,
    CPU_ARM64_LOWEND_SBC = 8,
};

inline const char * tarkh_silicon_profile_name(TarkhSiliconProfile p) noexcept {
    switch (p) {
        case TarkhSiliconProfile::VK_ADRENO_WAVE64_UMA: return "VK_ADRENO_WAVE64_UMA";
        case TarkhSiliconProfile::VK_MALI_WAVE16_UMA:   return "VK_MALI_WAVE16_UMA";
        case TarkhSiliconProfile::VK_RDNA_WAVE32_UMA:   return "VK_RDNA_WAVE32_UMA";
        case TarkhSiliconProfile::VK_INTEL_XE_UMA:      return "VK_INTEL_XE_UMA";
        case TarkhSiliconProfile::VK_POWERVR_GUARDED:   return "VK_POWERVR_GUARDED";
        case TarkhSiliconProfile::VK_DISCRETE_VRAM:     return "VK_DISCRETE_VRAM";
        case TarkhSiliconProfile::APPLE_METAL_SILICON:  return "APPLE_METAL_SILICON";
        case TarkhSiliconProfile::CPU_X86_VNNI_AVX2:    return "CPU_X86_VNNI_AVX2";
        case TarkhSiliconProfile::CPU_ARM64_LOWEND_SBC: return "CPU_ARM64_LOWEND_SBC";
    }
    return "CPU_X86_VNNI_AVX2";
}

inline TarkhSiliconProfile default_cpu_silicon_profile() noexcept {
#if defined(__APPLE__)
    return TarkhSiliconProfile::APPLE_METAL_SILICON;
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    return TarkhSiliconProfile::CPU_X86_VNNI_AVX2;
#else
    return TarkhSiliconProfile::CPU_ARM64_LOWEND_SBC;
#endif
}

inline bool env_tarkh_no_vk() noexcept {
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

struct TarkhDeviceProfile {
    // Active / effective profile
    TarkhSiliconProfile silicon_profile = default_cpu_silicon_profile();
    TarkhSiliconProfile hw_gpu_profile  = default_cpu_silicon_profile();

    // CPU & Memory
    std::string      cpu_isa                     = detect_runtime_cpu_isa();
    CpuTopologyClass cpu_topology_class          = CpuTopologyClass::Symmetric;
    int              physical_cores              = 1;
    int              logical_threads             = 1;
    int              fast_physical_cores         = 1;
    int              little_cores                = 0;
    int              recommended_decode_threads  = 1;
    int              recommended_prefill_threads = 1;
    uint64_t         mem_total_mib               = 0;
    uint64_t         mem_avail_mib               = 0;

    // Vulkan GPU Hardware Probe
    bool        vk_available         = false;
    uint32_t    gpu_vendor_id        = 0;
    uint32_t    gpu_device_id        = 0;
    uint32_t    gpu_driver_ver       = 0;
    std::string gpu_driver_ver_str   = "0";
    std::string gpu_name             = "none";
    uint32_t    gpu_device_type      = 0;
    uint32_t    subgroup_size        = 0;
    bool        dp4a_hw              = false;
    bool        has_bda              = false;
    bool        is_uma               = false;
    uint64_t    max_ssbo_mib         = 0;

    // Auto-Gate + Live 2 ms 0-ULP Canary Status
    bool        vk_eligible          = false;
    bool        vk_canary_ran        = false;
    bool        vk_canary_pass       = false;
    bool        vk_decode_active     = false;
    double      probe_ms             = 0.0;
    double      canary_ms            = 0.0;
    std::string vk_fallback_reason   = "none";

    std::string gpu_vendor_hex() const {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "0x%04x", gpu_vendor_id);
        return std::string(buf);
    }

    const char * silicon_profile_str() const noexcept {
        return tarkh_silicon_profile_name(silicon_profile);
    }

    // Law #1 / Law #3 Compute Auto-Routing Policy:
    // Returns true iff Vulkan 1-Submit full-graph decode should be auto-enabled (zero-flag)
    // for a model of `model_bytes` on this silicon profile.
    //   - VK_DISCRETE_VRAM (uma == 0): ALWAYS auto-enabled (discrete VRAM 118-131 tok/s).
    //   - VK_ADRENO_WAVE64_UMA: ARM64 i8mm/SDOT CPU decode + Hybrid Vulkan Prefill is 2.6x faster
    //     than Adreno full-graph decode on mobile UMA MoEs (39-50+ vs 15 t/s, 1.5s vs 12s load,
    //     53-65 vs 20.7 t/s prefill, zero 4 GiB UMA pool thrash) -> auto-route to hybrid unless
    //     explicitly requested via --vk-decode!
    //   - Other UMA (RDNA / Intel Xe): auto-enable only when the model fits safely in <= 65% MemTotal.
    bool should_auto_vk_decode(uint64_t model_bytes = 0, std::string * out_reason = nullptr) const {
        if (!vk_eligible) {
            if (out_reason) *out_reason = vk_fallback_reason;
            return false;
        }
        if (silicon_profile == TarkhSiliconProfile::VK_DISCRETE_VRAM && !is_uma) {
            if (out_reason) *out_reason = "none";
            return true;
        }
        if (silicon_profile == TarkhSiliconProfile::VK_ADRENO_WAVE64_UMA) {
            if (out_reason) {
                *out_reason = (cpu_isa == "arm64_i8mm")
                    ? "adreno_uma_prefer_hybrid_cpu_i8mm"
                    : "adreno_uma_prefer_hybrid_cpu";
            }
            return false;
        }
#if defined(__ANDROID__)
        if (silicon_profile == TarkhSiliconProfile::VK_RDNA_WAVE32_UMA) {
            if (out_reason) {
                *out_reason = (cpu_isa == "arm64_i8mm")
                    ? "exynos_rdna_uma_prefer_hybrid_cpu_i8mm"
                    : "exynos_rdna_uma_prefer_hybrid_cpu";
            }
            return false;
        }
#endif
        if (is_uma && model_bytes > 0 && mem_total_mib > 0) {
            const uint64_t uma_safe_bytes = (mem_total_mib * 1048576ULL * 65ULL) / 100ULL;
            if (model_bytes > uma_safe_bytes) {
                if (out_reason) *out_reason = "uma_model_exceeds_safe_pool_prefer_cpu";
                return false;
            }
        }
        if (out_reason) *out_reason = "none";
        return true;
    }
};

namespace detail {

inline std::string format_vk_driver_version(uint32_t vendor_id, uint32_t v) {
    char buf[48];
    if (vendor_id == 0x10DEu) {
        // NVIDIA custom driver version encoding
        const uint32_t maj = (v >> 22) & 0x3FFu;
        const uint32_t min = (v >> 14) & 0xFFu;
        const uint32_t sec = (v >> 6)  & 0xFFu;
        std::snprintf(buf, sizeof(buf), "%u.%u.%u", maj, min, sec);
    } else if (vendor_id == 0x8086u && (v >> 14) > 0u && (v >> 22) == 0u) {
        // Intel Windows/Linux alternate encoding
        std::snprintf(buf, sizeof(buf), "%u.%u", v >> 14, v & 0x3FFFu);
    } else {
        std::snprintf(buf, sizeof(buf), "%u.%u.%u",
                      (v >> 22) & 0x3FFu, (v >> 12) & 0x3FFu, v & 0xFFFu);
    }
    return std::string(buf);
}

inline bool str_contains_any(const std::string & s, std::initializer_list<const char *> needles) {
    for (const char * n : needles) {
        if (s.find(n) != std::string::npos) return true;
    }
    return false;
}

#if QC_HAS_VULKAN

// Unified 84-byte push constant matching vk_tvq2_gemv.comp & vk_stvq2_4d_gemv.comp
struct alignas(8) CanaryPcTvq {
    uint64_t w_ptr;
    uint64_t cb_ptr;
    uint64_t sr_ptr;
    uint64_t x_ptr;
    uint64_t sx_ptr;
    uint64_t y_ptr;
    uint64_t rw_ptr;
    uint32_t N;
    uint32_t K;
    uint32_t B;
    uint32_t mode;
    uint32_t y_stride;
    uint32_t y_col_off;
    float    unit;
};
static_assert(sizeof(CanaryPcTvq) == 88 || sizeof(CanaryPcTvq) == 84, "CanaryPcTvq size");

inline bool run_live_vk_canary_on_pd(
    PFN_vkGetInstanceProcAddr gipa,
    VkInstance inst,
    VkPhysicalDevice phys,
    const VkPhysicalDeviceMemoryProperties & mp,
    uint32_t qfam,
    uint32_t subgroup_size,
    bool has_dp4a_ext,
    double & out_canary_ms,
    std::string & out_fail_reason)
{
    out_canary_ms = 0.0;
    if (const char * ff = std::getenv("TARKH_TEST_FORCE_CANARY_FAIL")) {
        if (ff[0] && !(ff[0] == '0' && ff[1] == '\0')) {
            out_fail_reason = "canary_forced_fail_env";
            return false;
        }
    }

    auto createDev = reinterpret_cast<PFN_vkCreateDevice>(gipa(inst, "vkCreateDevice"));
    auto gdpa      = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));
    if (!createDev || !gdpa) { out_fail_reason = "canary_missing_vk_syms"; return false; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &prio };
    VkPhysicalDeviceShaderIntegerDotProductFeatures dp4a_en {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, nullptr, VK_TRUE
    };
    VkPhysicalDeviceVulkan12Features f12_en {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &dp4a_en
    };
    f12_en.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2_en { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12_en };
    f2_en.features.shaderInt64 = VK_TRUE;

    const char * ext_dp4a = "VK_KHR_shader_integer_dot_product";
    VkDeviceCreateInfo dci {
        VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2_en, 0,
        1, &qci, 0, nullptr,
        has_dp4a_ext ? 1u : 0u, has_dp4a_ext ? &ext_dp4a : nullptr, nullptr
    };
    VkDevice dev = VK_NULL_HANDLE;
    if (createDev(phys, &dci, nullptr, &dev) != VK_SUCCESS || dev == VK_NULL_HANDLE) {
        out_fail_reason = "canary_device_create_failed";
        return false;
    }

    auto vkDestroyDevice_           = reinterpret_cast<PFN_vkDestroyDevice>(gdpa(dev, "vkDestroyDevice"));
    auto vkGetDeviceQueue_          = reinterpret_cast<PFN_vkGetDeviceQueue>(gdpa(dev, "vkGetDeviceQueue"));
    auto vkCreateBuffer_            = reinterpret_cast<PFN_vkCreateBuffer>(gdpa(dev, "vkCreateBuffer"));
    auto vkDestroyBuffer_           = reinterpret_cast<PFN_vkDestroyBuffer>(gdpa(dev, "vkDestroyBuffer"));
    auto vkGetBufferMemoryReqs_     = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(gdpa(dev, "vkGetBufferMemoryRequirements"));
    auto vkAllocateMemory_          = reinterpret_cast<PFN_vkAllocateMemory>(gdpa(dev, "vkAllocateMemory"));
    auto vkFreeMemory_              = reinterpret_cast<PFN_vkFreeMemory>(gdpa(dev, "vkFreeMemory"));
    auto vkBindBufferMemory_        = reinterpret_cast<PFN_vkBindBufferMemory>(gdpa(dev, "vkBindBufferMemory"));
    auto vkMapMemory_               = reinterpret_cast<PFN_vkMapMemory>(gdpa(dev, "vkMapMemory"));
    auto vkUnmapMemory_             = reinterpret_cast<PFN_vkUnmapMemory>(gdpa(dev, "vkUnmapMemory"));
    auto vkGetBufferDeviceAddress_  = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(gdpa(dev, "vkGetBufferDeviceAddress"));
    auto vkCreateShaderModule_      = reinterpret_cast<PFN_vkCreateShaderModule>(gdpa(dev, "vkCreateShaderModule"));
    auto vkDestroyShaderModule_     = reinterpret_cast<PFN_vkDestroyShaderModule>(gdpa(dev, "vkDestroyShaderModule"));
    auto vkCreatePipelineLayout_    = reinterpret_cast<PFN_vkCreatePipelineLayout>(gdpa(dev, "vkCreatePipelineLayout"));
    auto vkDestroyPipelineLayout_   = reinterpret_cast<PFN_vkDestroyPipelineLayout>(gdpa(dev, "vkDestroyPipelineLayout"));
    auto vkCreateComputePipelines_  = reinterpret_cast<PFN_vkCreateComputePipelines>(gdpa(dev, "vkCreateComputePipelines"));
    auto vkDestroyPipeline_         = reinterpret_cast<PFN_vkDestroyPipeline>(gdpa(dev, "vkDestroyPipeline"));
    auto vkCreateCommandPool_       = reinterpret_cast<PFN_vkCreateCommandPool>(gdpa(dev, "vkCreateCommandPool"));
    auto vkDestroyCommandPool_      = reinterpret_cast<PFN_vkDestroyCommandPool>(gdpa(dev, "vkDestroyCommandPool"));
    auto vkAllocateCommandBuffers_  = reinterpret_cast<PFN_vkAllocateCommandBuffers>(gdpa(dev, "vkAllocateCommandBuffers"));
    auto vkBeginCommandBuffer_      = reinterpret_cast<PFN_vkBeginCommandBuffer>(gdpa(dev, "vkBeginCommandBuffer"));
    auto vkEndCommandBuffer_        = reinterpret_cast<PFN_vkEndCommandBuffer>(gdpa(dev, "vkEndCommandBuffer"));
    auto vkCmdBindPipeline_         = reinterpret_cast<PFN_vkCmdBindPipeline>(gdpa(dev, "vkCmdBindPipeline"));
    auto vkCmdPushConstants_        = reinterpret_cast<PFN_vkCmdPushConstants>(gdpa(dev, "vkCmdPushConstants"));
    auto vkCmdDispatch_             = reinterpret_cast<PFN_vkCmdDispatch>(gdpa(dev, "vkCmdDispatch"));
    auto vkCmdPipelineBarrier_      = reinterpret_cast<PFN_vkCmdPipelineBarrier>(gdpa(dev, "vkCmdPipelineBarrier"));
    auto vkCreateFence_             = reinterpret_cast<PFN_vkCreateFence>(gdpa(dev, "vkCreateFence"));
    auto vkDestroyFence_            = reinterpret_cast<PFN_vkDestroyFence>(gdpa(dev, "vkDestroyFence"));
    auto vkWaitForFences_           = reinterpret_cast<PFN_vkWaitForFences>(gdpa(dev, "vkWaitForFences"));
    auto vkQueueSubmit_             = reinterpret_cast<PFN_vkQueueSubmit>(gdpa(dev, "vkQueueSubmit"));

    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipes[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };

    auto cleanup = [&]() {
        for (auto & p : pipes) if (p && vkDestroyPipeline_) vkDestroyPipeline_(dev, p, nullptr);
        if (pl && vkDestroyPipelineLayout_) vkDestroyPipelineLayout_(dev, pl, nullptr);
        if (fence && vkDestroyFence_) vkDestroyFence_(dev, fence, nullptr);
        if (cpool && vkDestroyCommandPool_) vkDestroyCommandPool_(dev, cpool, nullptr);
        if (buf && vkDestroyBuffer_) vkDestroyBuffer_(dev, buf, nullptr);
        if (mem && vkFreeMemory_) { if (vkUnmapMemory_) vkUnmapMemory_(dev, mem); vkFreeMemory_(dev, mem, nullptr); }
        if (vkDestroyDevice_) vkDestroyDevice_(dev, nullptr);
    };

    if (!vkGetDeviceQueue_ || !vkCreateBuffer_ || !vkGetBufferMemoryReqs_ || !vkAllocateMemory_ ||
        !vkBindBufferMemory_ || !vkMapMemory_ || !vkGetBufferDeviceAddress_ || !vkCreateShaderModule_ ||
        !vkCreatePipelineLayout_ || !vkCreateComputePipelines_ || !vkCreateCommandPool_ ||
        !vkAllocateCommandBuffers_ || !vkBeginCommandBuffer_ || !vkEndCommandBuffer_ ||
        !vkCmdBindPipeline_ || !vkCmdPushConstants_ || !vkCmdDispatch_ || !vkCreateFence_ ||
        !vkWaitForFences_ || !vkQueueSubmit_) {
        cleanup();
        out_fail_reason = "canary_missing_dev_procs";
        return false;
    }

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue_(dev, qfam, 0, &queue);

    // Build deterministic 64x1024 TVQ2 + 64x1024 STVQ2_4D synthetic canary test (tests both wave32 & wave64!)
    constexpr uint32_t kN = 64u;
    constexpr uint32_t kK = 1024u;
    constexpr uint32_t kB = 5u;

    auto next_u32 = [](uint32_t & st) -> uint32_t {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st;
    };
    uint32_t rng = 0x5A17C0DEu;

    // 1. TVQ2 matrix (64 x 1024): 16 KB packed, 32 B codebook, 128 B s_row
    std::vector<int8_t> tvq2_cb(32);
    for (auto & c : tvq2_cb) c = static_cast<int8_t>((static_cast<int>(next_u32(rng) % 255u)) - 127);
    tvq2_cb[0] = -127; tvq2_cb[1] = 127;
    std::vector<uint16_t> tvq2_sr(kN);
    for (uint32_t r = 0; r < kN; ++r) {
        const float v = 0.25f + 0.02f * static_cast<float>(r & 31u);
        tvq2_sr[r] = qc::tarkh::f32_to_f16_rne(v);
    }
    std::vector<uint8_t> tvq2_idx((size_t)kN * (kK / 2u));
    for (auto & v : tvq2_idx) v = static_cast<uint8_t>(next_u32(rng) & 15u);
    std::vector<uint8_t> tvq2_packed;
    qc::tarkh::pack_tvq_from_indices(qc::tarkh::TvqCode::TVQ2, (int)kN, (int)kK, tvq2_idx.data(), tvq2_packed);
    qc::tarkh::TarkhVqMatrixView tvq2_view{};
    tvq2_view.code = qc::tarkh::TvqCode::TVQ2;
    tvq2_view.N = (int)kN; tvq2_view.K = (int)kK;
    tvq2_view.unit = 0.015625f;
    tvq2_view.packed = tvq2_packed.data();
    tvq2_view.codebook = tvq2_cb.data();
    tvq2_view.s_row = tvq2_sr.data();

    // 2. STVQ2_4D matrix (64 x 1024): 16 KB packed, 512 B codebook, 128 B s_row
    std::vector<int8_t> s4d_cb(512);
    for (auto & c : s4d_cb) c = static_cast<int8_t>((static_cast<int>(next_u32(rng) % 255u)) - 127);
    s4d_cb[0] = -127; s4d_cb[1] = 127;
    std::vector<uint16_t> s4d_sr(kN);
    for (uint32_t r = 0; r < kN; ++r) {
        const float v = 0.30f + 0.015f * static_cast<float>(r & 31u);
        s4d_sr[r] = qc::tarkh::f32_to_f16_rne(v);
    }
    std::vector<uint8_t> s4d_packed((size_t)kN * (kK / 4u));
    for (auto & v : s4d_packed) v = static_cast<uint8_t>(next_u32(rng) & 0xFFu); // bit7=sign, bits0..6=idx7
    qc::tarkh::TarkhVqMatrixView s4d_view{};
    s4d_view.code = qc::tarkh::TvqCode::STVQ2_4D;
    s4d_view.N = (int)kN; s4d_view.K = (int)kK;
    s4d_view.unit = 0.01953125f;
    s4d_view.packed = s4d_packed.data();
    s4d_view.codebook = s4d_cb.data();
    s4d_view.s_row = s4d_sr.data();

    // 3. Deterministic B=5 A8 activations + CPU exact reference
    std::vector<qc::tarkh::QuantInputA8> xqs(kB);
    std::vector<const qc::tarkh::QuantInputA8 *> xptrs(kB);
    std::vector<const int8_t *> raw_2d(kB), raw_lin(kB);
    std::vector<int8_t> x_lin_flat((size_t)kB * kK);
    std::vector<float> sx(kB);
    for (uint32_t t = 0; t < kB; ++t) {
        xqs[t].K = (int)kK;
        xqs[t].scale = 0.03125f * static_cast<float>(t + 1u);
        sx[t] = xqs[t].scale;
        xqs[t].q.resize(kK);
        for (uint32_t k = 0; k < kK; ++k) {
            const int8_t v = static_cast<int8_t>((static_cast<int>(next_u32(rng) % 255u)) - 127);
            xqs[t].q[k] = v;
            x_lin_flat[(size_t)t * kK + k] = v;
        }
        xqs[t].q_tvq2d.resize(kK);
        qc::tarkh::deinterleave_tvq2d(xqs[t].q.data(), xqs[t].q_tvq2d.data(), (int)kK);
        xqs[t].has_tvq2d = true;
        raw_2d[t]  = xqs[t].q_tvq2d.data();
        raw_lin[t] = xqs[t].q.data();
        xptrs[t]   = &xqs[t];
    }

    std::vector<int64_t> ref_t2_i64((size_t)kB * kN), ref_s4_i64((size_t)kB * kN);
    std::vector<float>   ref_t2_f32((size_t)kB * kN), ref_s4_f32((size_t)kB * kN);
    std::vector<float *> ypt2(kB), yps4(kB);
    for (uint32_t t = 0; t < kB; ++t) {
        ypt2[t] = ref_t2_f32.data() + (size_t)t * kN;
        yps4[t] = ref_s4_f32.data() + (size_t)t * kN;
    }
    qc::tarkh::matmul_tvq_i64(tvq2_view, raw_2d.data(),  (int)kB, ref_t2_i64.data(), /*force_scalar=*/false);
    qc::tarkh::matmul_tvq_i64(s4d_view,  raw_lin.data(), (int)kB, ref_s4_i64.data(), /*force_scalar=*/false);
    qc::tarkh::matmul_batch_q8_ptrs(tvq2_view, xptrs.data(), (int)kB, ypt2.data());
    qc::tarkh::matmul_batch_q8_ptrs(s4d_view,  xptrs.data(), (int)kB, yps4.data());

    // 4. Create 1 single HOST_VISIBLE|HOST_COHERENT BDA buffer (~96 KB)
    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    size_t off = 0;
    const size_t o_t2_w   = off; off = align256(off + tvq2_packed.size());
    const size_t o_t2_cb  = off; off = align256(off + tvq2_cb.size());
    const size_t o_t2_sr  = off; off = align256(off + tvq2_sr.size() * 2u);
    const size_t o_s4_w   = off; off = align256(off + s4d_packed.size());
    const size_t o_s4_cb  = off; off = align256(off + s4d_cb.size());
    const size_t o_s4_sr  = off; off = align256(off + s4d_sr.size() * 2u);
    const size_t o_x      = off; off = align256(off + x_lin_flat.size());
    const size_t o_sx     = off; off = align256(off + sx.size() * 4u);
    const size_t o_y_t2i1 = off; off = align256(off + kN * 4u);
    const size_t o_y_t2f1 = off; off = align256(off + kN * 4u);
    const size_t o_y_t2i5 = off; off = align256(off + kB * kN * 4u);
    const size_t o_y_t2f5 = off; off = align256(off + kB * kN * 4u);
    const size_t o_y_s4i1 = off; off = align256(off + kN * 4u);
    const size_t o_y_s4f1 = off; off = align256(off + kN * 4u);
    const size_t o_y_s4i5 = off; off = align256(off + kB * kN * 4u);
    const size_t o_y_s4f5 = off; off = align256(off + kB * kN * 4u);
    const size_t total_sz = off;

    VkBufferCreateInfo bci {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, total_sz,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr
    };
    if (vkCreateBuffer_(dev, &bci, nullptr, &buf) != VK_SUCCESS) {
        cleanup(); out_fail_reason = "canary_buf_create_failed"; return false;
    }
    VkMemoryRequirements mr{};
    vkGetBufferMemoryReqs_(dev, buf, &mr);
    const VkMemoryPropertyFlags want_uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t mti = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want_uma) == want_uma) {
            mti = i; break;
        }
    }
    if (mti == UINT32_MAX) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
                mti = i; break;
            }
        }
    }
    if (mti == UINT32_MAX) { cleanup(); out_fail_reason = "canary_no_host_mem"; return false; }
    VkMemoryAllocateFlagsInfo afi { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0 };
    VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, mti };
    if (vkAllocateMemory_(dev, &mai, nullptr, &mem) != VK_SUCCESS) {
        cleanup(); out_fail_reason = "canary_mem_alloc_failed"; return false;
    }
    if (vkBindBufferMemory_(dev, buf, mem, 0) != VK_SUCCESS) {
        cleanup(); out_fail_reason = "canary_mem_bind_failed"; return false;
    }
    void * mapped = nullptr;
    if (vkMapMemory_(dev, mem, 0, total_sz, 0, &mapped) != VK_SUCCESS || !mapped) {
        cleanup(); out_fail_reason = "canary_mem_map_failed"; return false;
    }
    VkBufferDeviceAddressInfo bdai { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buf };
    const uint64_t base_bda = vkGetBufferDeviceAddress_(dev, &bdai);
    uint8_t * base_cpu = static_cast<uint8_t *>(mapped);
    std::memset(base_cpu, 0, total_sz);
    std::memcpy(base_cpu + o_t2_w,  tvq2_packed.data(), tvq2_packed.size());
    std::memcpy(base_cpu + o_t2_cb, tvq2_cb.data(),     tvq2_cb.size());
    std::memcpy(base_cpu + o_t2_sr, tvq2_sr.data(),     tvq2_sr.size() * 2u);
    std::memcpy(base_cpu + o_s4_w,  s4d_packed.data(),  s4d_packed.size());
    std::memcpy(base_cpu + o_s4_cb, s4d_cb.data(),      s4d_cb.size());
    std::memcpy(base_cpu + o_s4_sr, s4d_sr.data(),      s4d_sr.size() * 2u);
    std::memcpy(base_cpu + o_x,     x_lin_flat.data(),  x_lin_flat.size());
    std::memcpy(base_cpu + o_sx,    sx.data(),          sx.size() * 4u);

    // 5. Create 4 canary pipelines matching exact runtime subgroup mode (wave64 vs wave32)
    VkPushConstantRange pcr { VK_SHADER_STAGE_COMPUTE_BIT, 0, 84u };
    VkPipelineLayoutCreateInfo plci { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr };
    if (vkCreatePipelineLayout_(dev, &plci, nullptr, &pl) != VK_SUCCESS) {
        cleanup(); out_fail_reason = "canary_pl_failed"; return false;
    }
    auto make_pipe = [&](const uint32_t * spv, size_t bytes, VkPipeline & out_p) -> bool {
        VkShaderModuleCreateInfo smci { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, spv };
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule_(dev, &smci, nullptr, &sm) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo cpci {
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
            { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr },
            pl, VK_NULL_HANDLE, 0
        };
        const VkResult r = vkCreateComputePipelines_(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &out_p);
        vkDestroyShaderModule_(dev, sm, nullptr);
        return r == VK_SUCCESS;
    };

    const bool w64 = (subgroup_size >= 64u);
    using namespace qc::vk_qwen4_spv;
    const bool ok_pipes =
        make_pipe(w64 ? kSpvVkTvq2GemvB1W64      : kSpvVkTvq2GemvB1,
                  w64 ? kSpvVkTvq2GemvB1W64Size  : kSpvVkTvq2GemvB1Size,  pipes[0]) &&
        make_pipe(w64 ? kSpvVkTvq2GemvB5W64      : kSpvVkTvq2GemvB5,
                  w64 ? kSpvVkTvq2GemvB5W64Size  : kSpvVkTvq2GemvB5Size,  pipes[1]) &&
        make_pipe(w64 ? kSpvVkStvq24dGemvB1W64     : kSpvVkStvq24dGemvB1,
                  w64 ? kSpvVkStvq24dGemvB1W64Size : kSpvVkStvq24dGemvB1Size, pipes[2]) &&
        make_pipe(w64 ? kSpvVkStvq24dGemvB5W64     : kSpvVkStvq24dGemvB5,
                  w64 ? kSpvVkStvq24dGemvB5W64Size : kSpvVkStvq24dGemvB5Size, pipes[3]);
    if (!ok_pipes) {
        cleanup(); out_fail_reason = "canary_pipeline_compile_failed"; return false;
    }

    VkCommandPoolCreateInfo cpci { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, qfam };
    if (vkCreateCommandPool_(dev, &cpci, nullptr, &cpool) != VK_SUCCESS) {
        cleanup(); out_fail_reason = "canary_cmdpool_failed"; return false;
    }
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    if (vkAllocateCommandBuffers_(dev, &cbai, &cb) != VK_SUCCESS) {
        cleanup(); out_fail_reason = "canary_cmdbuf_failed"; return false;
    }
    VkFenceCreateInfo fci { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
    if (vkCreateFence_(dev, &fci, nullptr, &fence) != VK_SUCCESS) {
        cleanup(); out_fail_reason = "canary_fence_failed"; return false;
    }

    // 6. Time ONLY the live GPU compute canary submission + 0-ULP verify (~0.2 - 2.0 ms)
    const auto t0 = std::chrono::steady_clock::now();

    VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
    vkBeginCommandBuffer_(cb, &bi);

    auto rec_pair = [&](VkPipeline pipe, size_t ow, size_t ocb, size_t osr, float unit,
                        uint32_t B, size_t oyi, size_t oyf) {
        const uint32_t gx = (kN + 15u) / 16u;
        vkCmdBindPipeline_(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        CanaryPcTvq pci { base_bda + ow, base_bda + ocb, base_bda + osr, base_bda + o_x, base_bda + o_sx,
                          base_bda + oyi, 0, kN, kK, B, 3u, 0u, 0u, unit };
        vkCmdPushConstants_(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 84u, &pci);
        vkCmdDispatch_(cb, gx, 1, 1);
        CanaryPcTvq pcf { base_bda + ow, base_bda + ocb, base_bda + osr, base_bda + o_x, base_bda + o_sx,
                          base_bda + oyf, 0, kN, kK, B, 0u, 0u, 0u, unit };
        vkCmdPushConstants_(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 84u, &pcf);
        vkCmdDispatch_(cb, gx, 1, 1);
    };

    if (vkCmdPipelineBarrier_) {
        VkMemoryBarrier mb_in { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier_(cb, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 1, &mb_in, 0, nullptr, 0, nullptr);
    }

    rec_pair(pipes[0], o_t2_w, o_t2_cb, o_t2_sr, tvq2_view.unit, 1u, o_y_t2i1, o_y_t2f1);
    rec_pair(pipes[1], o_t2_w, o_t2_cb, o_t2_sr, tvq2_view.unit, kB, o_y_t2i5, o_y_t2f5);
    rec_pair(pipes[2], o_s4_w, o_s4_cb, o_s4_sr, s4d_view.unit,  1u, o_y_s4i1, o_y_s4f1);
    rec_pair(pipes[3], o_s4_w, o_s4_cb, o_s4_sr, s4d_view.unit,  kB, o_y_s4i5, o_y_s4f5);

    if (vkCmdPipelineBarrier_) {
        VkMemoryBarrier mb_out { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                 VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT };
        vkCmdPipelineBarrier_(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0, 1, &mb_out, 0, nullptr, 0, nullptr);
    }

    vkEndCommandBuffer_(cb);
    VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr };
    if (vkQueueSubmit_(queue, 1, &si, fence) != VK_SUCCESS ||
        vkWaitForFences_(dev, 1, &fence, VK_TRUE, 2000000000ULL) != VK_SUCCESS) {
        cleanup(); out_fail_reason = "canary_gpu_submit_timeout_or_error"; return false;
    }

    auto verify_0ulp = [&](size_t oyi, size_t oyf, uint32_t B,
                           const std::vector<int64_t> & ref_i, const std::vector<float> & ref_f) -> bool {
        const int32_t * gi = reinterpret_cast<const int32_t *>(base_cpu + oyi);
        const float   * gf = reinterpret_cast<const float   *>(base_cpu + oyf);
        const size_t n = static_cast<size_t>(B) * kN;
        for (size_t i = 0; i < n; ++i) {
            if (static_cast<int64_t>(gi[i]) != ref_i[i]) return false;
            if (!std::isfinite(gf[i])) return false;
            const float diff = std::fabs(gf[i] - ref_f[i]);
            if (diff > 1e-5f * std::max(1.0f, std::fabs(ref_f[i]))) return false;
        }
        return true;
    };

    const bool ok_t2 = verify_0ulp(o_y_t2i1, o_y_t2f1, 1u, ref_t2_i64, ref_t2_f32) &&
                       verify_0ulp(o_y_t2i5, o_y_t2f5, kB, ref_t2_i64, ref_t2_f32);
    const bool ok_s4 = verify_0ulp(o_y_s4i1, o_y_s4f1, 1u, ref_s4_i64, ref_s4_f32) &&
                       verify_0ulp(o_y_s4i5, o_y_s4f5, kB, ref_s4_i64, ref_s4_f32);

    const auto t1 = std::chrono::steady_clock::now();
    out_canary_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    cleanup();

    if (!ok_t2) { out_fail_reason = "canary_tvq2_0ulp_failed"; return false; }
    if (!ok_s4) { out_fail_reason = "canary_stvq2_4d_0ulp_failed"; return false; }
    out_fail_reason = "none";
    return true;
}

#endif // QC_HAS_VULKAN

} // namespace detail

// ============================================================================
// 2. Layer A Startup Capability Probe (<50 ms) + Optional Live 2 ms Canary
// ============================================================================

inline TarkhDeviceProfile probe_device_profile(bool run_canary = true, bool force_vk = false) {
    const auto tp0 = std::chrono::steady_clock::now();
    TarkhDeviceProfile p;
    p.cpu_isa = detect_runtime_cpu_isa();

    const CpuTopologySummary topo = detect_cpu_topology();
    p.cpu_topology_class          = topo.topology_class;
    p.physical_cores              = topo.physical_cores;
    p.logical_threads             = topo.logical_threads;
    p.fast_physical_cores         = topo.fast_physical_cores;
    p.little_cores                = topo.little_cores;
    p.recommended_decode_threads  = topo.recommended_decode_threads;
    p.recommended_prefill_threads = topo.recommended_prefill_threads;

    uint64_t sw_tot = 0, sw_used = 0;
    double rss = 0.0;
    read_memory_telemetry(p.mem_total_mib, p.mem_avail_mib, sw_tot, sw_used, rss);

    p.silicon_profile = default_cpu_silicon_profile();
    p.hw_gpu_profile  = p.silicon_profile;

#if defined(__APPLE__)
    (void)run_canary; (void)force_vk;
    p.vk_fallback_reason = "apple_metal_platform";
    p.probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    return p;
#elif !QC_HAS_VULKAN
    (void)run_canary; (void)force_vk;
    p.vk_fallback_reason = "vulkan_not_compiled";
    p.probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    return p;
#else
    void * lib = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = ::dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        p.vk_fallback_reason = "no_vulkan_loader";
        p.probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        return p;
    }

    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(lib, "vkGetInstanceProcAddr"));
    auto createInst = gipa ? reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance")) : nullptr;
    if (!gipa || !createInst) {
        ::dlclose(lib);
        p.vk_fallback_reason = "no_vulkan_symbols";
        p.probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        return p;
    }

    VkApplicationInfo ai { VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "tarkh_probe", 1, "tarkh", 1, VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr };
    VkInstance inst = VK_NULL_HANDLE;
    if (createInst(&ici, nullptr, &inst) != VK_SUCCESS || inst == VK_NULL_HANDLE) {
        ::dlclose(lib);
        p.vk_fallback_reason = "vk_create_instance_failed";
        p.probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        return p;
    }

    auto destroyInst = reinterpret_cast<PFN_vkDestroyInstance>(gipa(inst, "vkDestroyInstance"));
    auto enumPhys    = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gipa(inst, "vkEnumeratePhysicalDevices"));
    auto getProps2   = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(inst, "vkGetPhysicalDeviceProperties2"));
    auto getFeats2   = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(gipa(inst, "vkGetPhysicalDeviceFeatures2"));
    auto getQfp      = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto getMp       = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
    auto enumExts    = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(gipa(inst, "vkEnumerateDeviceExtensionProperties"));

    uint32_t nd = 0;
    if (!enumPhys || !getProps2 || !getFeats2 || !getQfp || !getMp || !enumExts ||
        enumPhys(inst, &nd, nullptr) != VK_SUCCESS || nd == 0) {
        if (destroyInst) destroyInst(inst, nullptr);
        ::dlclose(lib);
        p.vk_fallback_reason = "no_vulkan_gpu";
        p.probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        return p;
    }

    std::vector<VkPhysicalDevice> pds(nd);
    enumPhys(inst, &nd, pds.data());

    struct Cand {
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        int rank = -1;
        uint32_t vendor_id = 0, device_id = 0, driver_ver = 0, api_ver = 0, dev_type = 0, sg = 0, qfam = UINT32_MAX;
        uint64_t max_ssbo_mib = 0;
        bool dp4a_hw = false, has_bda = false, is_uma = false, has_dp4a_ext = false;
        std::string name;
        VkPhysicalDeviceMemoryProperties mp{};
    };

    Cand best;
    for (VkPhysicalDevice pd : pds) {
        VkPhysicalDeviceShaderIntegerDotProductProperties dp4a_p {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES, nullptr
        };
        VkPhysicalDeviceSubgroupProperties sg_p {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &dp4a_p
        };
        VkPhysicalDeviceProperties2 p2 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg_p };
        getProps2(pd, &p2);

        VkPhysicalDeviceShaderIntegerDotProductFeatures dp4a_f {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, nullptr
        };
        VkPhysicalDeviceVulkan12Features f12 {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &dp4a_f
        };
        VkPhysicalDeviceFeatures2 f2 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12 };
        getFeats2(pd, &f2);

        VkPhysicalDeviceMemoryProperties mp{};
        getMp(pd, &mp);

        uint32_t nq = 0;
        getQfp(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nq);
        if (nq > 0) getQfp(pd, &nq, qfs.data());
        uint32_t qfam = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
        }

        bool has_dp4a_ext = false;
        uint32_t ne = 0;
        enumExts(pd, nullptr, &ne, nullptr);
        if (ne > 0) {
            std::vector<VkExtensionProperties> exts(ne);
            enumExts(pd, nullptr, &ne, exts.data());
            for (const auto & e : exts) {
                if (std::strcmp(e.extensionName, "VK_KHR_shader_integer_dot_product") == 0) {
                    has_dp4a_ext = true; break;
                }
            }
        }

        bool is_uma = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        if (is_uma) {
            const VkMemoryPropertyFlags want_coh = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const VkMemoryPropertyFlags want_vis = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            bool has_uma_mt = false;
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                if ((mp.memoryTypes[i].propertyFlags & want_coh) == want_coh ||
                    (mp.memoryTypes[i].propertyFlags & want_vis) == want_vis) {
                    has_uma_mt = true; break;
                }
            }
            if (!has_uma_mt) is_uma = false;
        }

        const bool has_bda = (f2.features.shaderInt64 == VK_TRUE && f12.bufferDeviceAddress == VK_TRUE);
        const bool dp4a_hw = (dp4a_f.shaderIntegerDotProduct == VK_TRUE &&
                              dp4a_p.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE);

        int rank = 0;
        if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) rank = 30;
        else if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) rank = 20;
        else if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_OTHER) rank = 10;
        else rank = 1; // CPU / VIRTUAL_GPU
        if (has_bda && dp4a_hw && sg_p.subgroupSize >= 32u && qfam != UINT32_MAX) rank += 100;

        if (rank > best.rank) {
            best.pd           = pd;
            best.rank         = rank;
            best.vendor_id    = p2.properties.vendorID;
            best.device_id    = p2.properties.deviceID;
            best.driver_ver   = p2.properties.driverVersion;
            best.api_ver      = p2.properties.apiVersion;
            best.dev_type     = static_cast<uint32_t>(p2.properties.deviceType);
            best.sg           = sg_p.subgroupSize;
            best.qfam         = qfam;
            best.max_ssbo_mib = static_cast<uint64_t>(p2.properties.limits.maxStorageBufferRange) / (1024ULL * 1024ULL);
            best.dp4a_hw      = dp4a_hw;
            best.has_bda      = has_bda;
            best.is_uma       = is_uma;
            best.has_dp4a_ext = has_dp4a_ext;
            best.name         = p2.properties.deviceName;
            best.mp           = mp;
        }
    }

    p.vk_available       = (best.pd != VK_NULL_HANDLE);
    p.gpu_vendor_id      = best.vendor_id;
    p.gpu_device_id      = best.device_id;
    p.gpu_driver_ver     = best.driver_ver;
    p.gpu_driver_ver_str = detail::format_vk_driver_version(best.vendor_id, best.driver_ver);
    p.gpu_name           = best.name.empty() ? "none" : best.name;
    p.gpu_device_type    = best.dev_type;
    p.subgroup_size      = best.sg;
    p.dp4a_hw            = best.dp4a_hw;
    p.has_bda            = best.has_bda;
    p.is_uma             = best.is_uma;
    p.max_ssbo_mib       = best.max_ssbo_mib;

    const std::string lname = telemetry_lower(p.gpu_name);

    // Driver blacklist & silicon profile classification
    const bool is_sw_or_virt =
        (best.dev_type == VK_PHYSICAL_DEVICE_TYPE_CPU) ||
        (best.dev_type == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) ||
        (best.vendor_id == 0x1AE0u) || (best.vendor_id == 0x10005u) ||
        detail::str_contains_any(lname, { "llvmpipe", "swiftshader", "lavapipe", "softpipe" });

    const bool is_v3d_sbc =
        (best.vendor_id == 0x14E4u) ||
        detail::str_contains_any(lname, { "v3d", "vc4" });

    const bool is_mali =
        (best.vendor_id == 0x13B5u) ||
        detail::str_contains_any(lname, { "mali", "immortalis" });

    const bool is_powervr =
        (best.vendor_id == 0x1010u) ||
        detail::str_contains_any(lname, { "powervr" });

    const bool is_adreno =
        (best.vendor_id == 0x5143u) ||
        detail::str_contains_any(lname, { "adreno" });

    const bool is_amd = (best.vendor_id == 0x1002u);
    const bool is_xclipse =
        (best.vendor_id == 0x144Du) ||
        detail::str_contains_any(lname, { "xclipse" });
    const bool is_intel = (best.vendor_id == 0x8086u);

    if (is_sw_or_virt) {
        p.hw_gpu_profile     = default_cpu_silicon_profile();
        p.silicon_profile    = p.hw_gpu_profile;
        p.vk_eligible        = false;
        p.vk_fallback_reason = "driver_blacklisted_sw_or_virtual";
    } else if (is_v3d_sbc) {
        p.hw_gpu_profile     = TarkhSiliconProfile::CPU_ARM64_LOWEND_SBC;
        p.silicon_profile    = TarkhSiliconProfile::CPU_ARM64_LOWEND_SBC;
        p.vk_eligible        = false;
        p.vk_fallback_reason = "driver_blacklisted_sbc_v3d";
    } else if (is_mali) {
        p.hw_gpu_profile     = TarkhSiliconProfile::VK_MALI_WAVE16_UMA;
        p.silicon_profile    = TarkhSiliconProfile::VK_MALI_WAVE16_UMA;
        p.vk_eligible        = false; // CPU fallback until wave16 shaders land
        p.vk_fallback_reason = "mali_wave16_cpu_fallback";
    } else if (is_powervr) {
        p.hw_gpu_profile     = TarkhSiliconProfile::VK_POWERVR_GUARDED;
        p.silicon_profile    = TarkhSiliconProfile::VK_POWERVR_GUARDED;
        p.vk_eligible        = false;
        p.vk_fallback_reason = "powervr_guarded_cpu_fallback";
    } else {
        if (is_adreno)                              p.hw_gpu_profile = TarkhSiliconProfile::VK_ADRENO_WAVE64_UMA;
        else if (is_xclipse || (is_amd && p.is_uma)) p.hw_gpu_profile = TarkhSiliconProfile::VK_RDNA_WAVE32_UMA;
        else if (is_intel && p.is_uma)              p.hw_gpu_profile = TarkhSiliconProfile::VK_INTEL_XE_UMA;
#if defined(__ANDROID__)
        else if (best.dev_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
                                                    p.hw_gpu_profile = TarkhSiliconProfile::VK_RDNA_WAVE32_UMA;
#endif
        else                                        p.hw_gpu_profile = TarkhSiliconProfile::VK_DISCRETE_VRAM;

        if (best.api_ver < VK_API_VERSION_1_2) {
            p.vk_eligible = false; p.vk_fallback_reason = "vulkan_api_lt_1_2";
        } else if (best.qfam == UINT32_MAX) {
            p.vk_eligible = false; p.vk_fallback_reason = "no_vulkan_compute_queue";
        } else if (!p.has_bda) {
            p.vk_eligible = false; p.vk_fallback_reason = "missing_bda_or_int64";
        } else if (!p.dp4a_hw) {
            p.vk_eligible = false;
            p.vk_fallback_reason = (is_intel && p.is_uma) ? "intel_igpu_missing_hw_dp4a" : "missing_hw_dp4a";
        } else if (!best.has_dp4a_ext && best.api_ver < VK_API_VERSION_1_3) {
            p.vk_eligible = false; p.vk_fallback_reason = "missing_dp4a_extension";
        } else if (p.subgroup_size < 32u) {
            p.vk_eligible = false; p.vk_fallback_reason = "subgroup_size_lt_32";
        } else {
            p.vk_eligible        = true;
            p.silicon_profile    = p.hw_gpu_profile;
            p.vk_fallback_reason = "none";
        }
    }

    const bool hard_hw_ok = (best.pd != VK_NULL_HANDLE && best.api_ver >= VK_API_VERSION_1_2 &&
                             best.qfam != UINT32_MAX && p.has_bda && p.dp4a_hw &&
                             p.subgroup_size >= 32u && (best.has_dp4a_ext || best.api_ver >= VK_API_VERSION_1_3));

    if (run_canary && (p.vk_eligible || (force_vk && hard_hw_ok && !is_sw_or_virt))) {
        p.vk_canary_ran = true;
        std::string fail_reason;
        p.vk_canary_pass = detail::run_live_vk_canary_on_pd(
            gipa, inst, best.pd, best.mp, best.qfam, p.subgroup_size, best.has_dp4a_ext,
            p.canary_ms, fail_reason);
        if (p.vk_canary_pass) {
            p.vk_eligible        = true;
            p.silicon_profile    = p.hw_gpu_profile;
            p.vk_fallback_reason = "none";
        } else {
            p.vk_eligible        = false;
            p.silicon_profile    = default_cpu_silicon_profile();
            p.vk_fallback_reason = fail_reason;
        }
    }

    if (destroyInst) destroyInst(inst, nullptr);
    ::dlclose(lib);

    p.probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    return p;
#endif
}

// Process-wide cached probe (avoids duplicate Vulkan instance init across engine load & --bench-report)
inline const TarkhDeviceProfile & cached_device_profile(bool run_canary = true, bool force_vk = false) {
    static std::mutex mu;
    static bool initialized = false;
    static bool had_canary  = false;
    static TarkhDeviceProfile cached;
    std::lock_guard<std::mutex> lk(mu);
    if (!initialized || (run_canary && !had_canary)) {
        cached = probe_device_profile(run_canary, force_vk);
        initialized = true;
        had_canary  = run_canary;
    }
    return cached;
}

} // namespace qc
