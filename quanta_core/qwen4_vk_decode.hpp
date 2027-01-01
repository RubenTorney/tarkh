// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
// Tarkh v2.1 Sprint-3A Real-Weight Qwen4-35B-A3B Full-40L 1-Submit Vulkan 1.2 Decode Engine.
//
// Features:
//   - Dynamic dlopen("libvulkan.so") (zero link-time Vulkan dep, works on Linux x86_64 & Android arm64).
//   - Hard Auto-Gate (Post-Mortem #13): subgroupSize >= 32 && integerDotProduct4x8BitPackedSignedAccelerated.
//   - Reads EXACT TARKH001 TarkhVqMatrixView layout directly (TVQ2, TVQ2p5, TVQ3 — zero weight repacking!).
//   - Chunked <= 120 MiB BDA Slabs (honors Adreno 750 128 MiB maxStorageBufferRange + RTX 3070 8 GB VRAM!).
//   - Smart 2-Tier Memory for Discrete 8 GB GPUs (RTX 3070): Dense + LM Head + auto-sized VRAM hot experts
//     in DEVICE_LOCAL VRAM + cold experts in HOST_VISIBLE pinned RAM via BDA (0 OOM, 0 CPU fallback) +
//     dynamic hot-expert VRAM promotion!
//   - UMA Zero-Duplicate Path for Mobile (Adreno 750): HOST_CACHED | HOST_COHERENT | DEVICE_LOCAL slabs
//     (plus VK_EXT_external_memory_host zero-copy when supported).
//   - TRUE 1-Submit Full-40L GPU Graph for BOTH B=1 decode AND B=2..8 speculative verify (DFlash-2 + SAM),
//     including pre-uploaded PLE embeddings, DeltaNet Chunk-WY FP16 state, GQA Q8_0/Q4_0 DP4A Flash-Decoding,
//     EMNLP 2026 Eq. 4 + Root-Protected budget-14 indirect MoE, DFlash-2 taps, and zero-stall deferred spec commit!
#pragma once
#include "win_compat.hpp"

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

#include "kernels.hpp"
#include "tarkh_fmt.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#endif

namespace qc {

#if QC_HAS_VULKAN

class Qwen4VkDflash2;

class Qwen4VkDecode {
    friend class Qwen4VkDflash2;
public:
    static constexpr int kMaxB       = 8;
    static constexpr int kMaxTaps    = 16;
    static constexpr int kNumLayers  = 40;
    static constexpr int kNumDn      = 30;
    static constexpr int kNumGqa     = 10;
    static constexpr int kNumExperts = 256;
    static constexpr size_t kSlabBytes = 120ULL * 1024 * 1024; // strictly <= 128 MiB Adreno 750 limit!

    // GPU-side descriptors (exact match with GLSL struct layouts!)
    struct alignas(8) GpuExpertDesc {
        uint64_t gu_w;
        uint64_t gu_cb;
        uint64_t gu_sr;
        uint64_t dn_w;
        uint64_t dn_cb;
        uint64_t dn_sr;
        float    gu_unit;
        float    dn_unit;
        uint32_t gu_code;   // canonical TvqCode id: 0=TVQ2, 1=TVQ2p5, 2=TVQ3, 3=TVQ4, 4=STVQ2_4D, 5=STVQ1p75_4D, 6=TVQ1p5_4D, 7=TVQ1p5_2D
        uint32_t dn_code;
    };
    static_assert(sizeof(GpuExpertDesc) == 64, "GpuExpertDesc layout mismatch");

    static inline uint32_t vk_moe_code_id(qc::tarkh::TvqCode c) {
        const uint32_t id = static_cast<uint32_t>(c);
        return (id <= 7u) ? id : 0xFFFFFFFFu;
    }

    struct alignas(8) GpuDnLayerDesc {
        uint64_t wconv;
        uint64_t ssm_a;
        uint64_t ssm_dt;
        uint64_t ssm_nw;
        uint64_t conv_state;
        uint64_t spec_rec_conv;
        uint64_t spec_rec_kv;
        uint64_t spec_rec_ba;
    };
    static_assert(sizeof(GpuDnLayerDesc) == 64, "GpuDnLayerDesc layout mismatch");

    struct alignas(8) GpuGqaLayerDesc {
        uint64_t q_norm;
        uint64_t k_norm;
        uint64_t kv_kd;
        uint64_t kv_kq;
        uint64_t kv_vd;
        uint64_t kv_vq;
    };
    static_assert(sizeof(GpuGqaLayerDesc) == 48, "GpuGqaLayerDesc layout mismatch");

    struct MatGpu {
        bool valid = false;
        bool is_exact = false;
        bool exact_is_f32 = false;
        qc::tarkh::TvqCode code = qc::tarkh::TvqCode::TVQ2;
        uint32_t N = 0;
        uint32_t K = 0;
        float    unit = 1.0f;
        uint32_t rot_in = 1;
        uint64_t w_bda = 0;     // TVQ packed OR exact_i8 / exact_f32
        uint64_t cb_bda = 0;    // TVQ codebook OR exact_i8_scale
        uint64_t sr_bda = 0;    // TVQ s_row
        uint64_t perm_bda = 0;  // raw U16 perm_in (0 if none)
        uint64_t sign_bda = 0;  // raw u32 sign_in (0 if none)
        const void * orig_perm_ptr = nullptr;
        const uint32_t * orig_sign_ptr = nullptr;
    };

    struct LayerGpu {
        bool is_recr = false;
        bool is_ple  = false;
        int  dn_idx  = -1;
        int  kv_idx  = -1;

        // PLE (layer 1 only)
        MatGpu ple_key, ple_val;
        uint64_t ple_wk = 0, ple_wq = 0, ple_wc = 0, ple_wconv = 0;

        // Attn HC
        uint64_t hc_attn_norm = 0;
        MatGpu hc_attn_down, hc_attn_inj, hc_attn_up;

        // DeltaNet
        MatGpu dn_qkv, dn_z, dn_b, dn_a, dn_out;

        // GQA
        MatGpu gqa_q, gqa_k, gqa_v, gqa_o;

        // MoE HC
        uint64_t hc_ffn_norm = 0;
        MatGpu hc_ffn_down, hc_ffn_inj, hc_ffn_up;

        // MoE Router + Shared Expert + Routed Perm/Sign
        MatGpu router;
        bool has_shexp = false;
        MatGpu sh_gate, sh_up, sh_down, sh_gate_inp;
        uint64_t exp_gu_perm = 0, exp_gu_sign = 0;
        uint64_t exp_dn_perm = 0, exp_dn_sign = 0;
        uint32_t exp_gu_rot = 256, exp_dn_rot = 256;
        const void * orig_exp_gu_perm = nullptr;
        const uint32_t * orig_exp_gu_sign = nullptr;
        uint32_t exp_code_mask = 0;         // bitmask of (1u << vk_moe_code_id(code)) present in this layer
        bool     exp_hetero = false;        // true if >1 distinct expert code in this layer (S/M/L/XL Zipf-Hybrid!)
        uint32_t exp_tier_count = 1;        // 1..3 distinct expert codes present in this layer
        uint32_t exp_tier_code[3] = { 0u, 0xFFu, 0xFFu }; // canonical TvqCode id for tier 0/1/2 (desc bpw)
        uint32_t exp_tier_codes_packed = 0; // byte0=tier0, byte1=tier1, byte2=tier2 for vk_moe_router_topk
    };

    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void * map = nullptr;
        uint64_t bda = 0;
        size_t sz = 0;
        bool device_local = false;
        uint32_t mt_idx = 0;
    };

    struct SlabPool {
        std::vector<Buf> slabs;
        size_t cur_off = 0;
        bool prefer_vram = true;
        bool is_uma = false;
        size_t total_allocated = 0;
    };

    // Expert dynamic VRAM/UMA placement bookkeeping (8 GB discrete GPUs & 12 GB UMA phones!)
    struct ExpSlotInfo {
        bool in_vram = false;
        uint32_t vram_slot = 0;   // index into layer's VRAM/UMA slots [0..vram_per_layer-1]
        uint64_t vram_gu_bda = 0;
        uint64_t vram_dn_bda = 0;
        uint64_t host_gu_bda = 0;
        uint64_t host_dn_bda = 0;
        const uint8_t * cpu_gu_ptr = nullptr;
        const uint8_t * cpu_dn_ptr = nullptr;
        int64_t file_gu_off = -1; // byte offset inside model.tarkh for zero-page-cache ::pread()
        int64_t file_dn_off = -1;
        size_t  gu_bytes = 0;     // exact packed byte size of this expert's gate_up (supports hetero 4D-VQ!)
        size_t  dn_bytes = 0;     // exact packed byte size of this expert's down
        uint32_t gu_code = 0;     // vk_moe_code_id
        uint32_t dn_code = 0;     // vk_moe_code_id
        uint32_t last_hits = 0;
    };

    Qwen4VkDecode() = default;
    ~Qwen4VkDecode() { shutdown(); }
    Qwen4VkDecode(const Qwen4VkDecode &) = delete;
    Qwen4VkDecode & operator=(const Qwen4VkDecode &) = delete;

    bool ready() const { return ready_; }
    bool is_uma() const { return is_uma_; }
    bool uma_quanta_pool() const { return uma_quanta_pool_; }
    const std::string & device_name() const { return dev_name_; }
    int vram_experts_per_layer() const { return vram_exp_per_layer_; }
    int total_vram_experts() const { return total_vram_experts_; }
    int total_host_experts() const { return total_host_experts_; }
    uint64_t promotions_done() const { return promotions_done_; }
    uint64_t uma_chunks_run() const { return uma_chunks_run_; }
    uint64_t uma_chunk_replays() const { return uma_chunk_replays_; }
    uint64_t uma_misses_promoted() const { return uma_misses_promoted_; }

    // Pending deferred spec commit (0 = none)
    void queue_spec_commit(int n_acc, int spec_ple_hist_pos) {
        if (!ready_ || n_acc <= 0) return;
        pending_commit_n_acc_ = n_acc;
        pending_commit_ple_pos_ = spec_ple_hist_pos;
    }
    void clear_pending_commit() { pending_commit_n_acc_ = 0; }
    void mark_state_dirty() { state_dirty_ = true; pending_commit_n_acc_ = 0; }
    bool state_dirty() const { return state_dirty_; }

    void set_df2_taps(int n_taps, bool block_input, const std::vector<int> & tap_slot) {
        df2_n_taps_ = std::min(n_taps, kMaxTaps);
        df2_tap_block_input_ = block_input;
        df2_tap_slot_ = tap_slot;
    }

    uint64_t taps_bda() const { return ready_ ? (scratch_buf_.bda + off_taps_) : 0u; }
    uint64_t taps_gen() const { return taps_gen_; }
    const float * last_taps_cpu_ptr() const { return last_taps_cpu_ptr_; }
    int last_taps_rows() const { return last_taps_rows_; }

    void register_shutdown_hook(void * owner, void (*fn)(void *)) {
        if (!owner || !fn) return;
        for (auto & h : shutdown_hooks_) {
            if (h.first == owner) { h.second = fn; return; }
        }
        shutdown_hooks_.push_back({ owner, fn });
    }
    void unregister_shutdown_hook(void * owner) {
        for (size_t i = 0; i < shutdown_hooks_.size(); ++i) {
            if (shutdown_hooks_[i].first == owner) {
                shutdown_hooks_.erase(shutdown_hooks_.begin() + static_cast<ptrdiff_t>(i));
                return;
            }
        }
    }

    // Flush any deferred spec commit immediately (used before syncing GPU state -> CPU)
    void flush_pending_commit() {
        if (!ready_ || pending_commit_n_acc_ <= 0) return;
        const uint32_t na = static_cast<uint32_t>(pending_commit_n_acc_);
        vkResetFences_(dev_, 1, &fence_);
        vkResetCommandBuffer_(cmd_, 0);
        VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer_(cmd_, &bi);
        if (has_ple_) {
            PcPle pc {};
            pc.p0 = ple_spec_buf_.bda;
            pc.p1 = ple_hist_buf_.bda;
            pc.B = na; pc.H = H_; pc.mode = 2u;
            pc.hist_pos = static_cast<uint32_t>(pending_commit_ple_pos_);
            pc.kern = ple_kern_; pc.dil = ple_dil_;
            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ple_);
            vkCmdPushConstants_(cmd_, pl_ple_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch_(cmd_, 32u, 1u, 1u);
        }
        {
            PcDnConv pc {};
            pc.dn_table = dn_table_bda_;
            pc.B = na; pc.mode = 2u;
            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dn_conv_);
            vkCmdPushConstants_(cmd_, pl_dn_conv_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch_(cmd_, 32u, kNumDn, 1u);
        }
        {
            PcDnWy pc {};
            pc.dn_table  = dn_table_bda_;
            pc.state_buf = dn_state_buf_.bda;
            pc.B = na; pc.mode = 1u;
            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dn_wy_commit_);
            vkCmdPushConstants_(cmd_, pl_dn_wy_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch_(cmd_, 32u, kNumDn, 1u);
        }
        vkEndCommandBuffer_(cmd_);
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
        vkQueueSubmit_(queue_, 1, &si, fence_);
        vkWaitForFences_(dev_, 1, &fence_, VK_TRUE, UINT64_MAX);
        pending_commit_n_acc_ = 0;
    }

    // Download GPU state -> CPU (only called if engine switches back to CPU prefill/save/rollback!)
    template <typename SsmElemT, typename KvVecT>
    void sync_state_to_cpu(int kv_from_pos,
                           int pos,
                           std::vector<float> & ple_conv_hist,
                           std::vector<std::vector<SsmElemT>> & ssm_state,
                           std::vector<std::vector<float>> & ssm_conv_state,
                           const std::vector<bool> & is_recr,
                           const std::vector<int> & full_attn_idx,
                           KvVecT & kv_caches) {
        if (!ready_) return;
        flush_pending_commit();
        const int s0 = std::max(0, kv_from_pos);
        const int s1 = std::min(pos, max_ctx_);
        const int n_sync = std::max(0, s1 - s0);
        const size_t max_dl = std::max<size_t>(
            dn_state_buf_.sz,
            std::max(dn_conv_buf_.sz, static_cast<size_t>(std::max(1, n_sync)) * 2u * 600u));
        Buf tmp;
        if (!alloc_buf(std::max<size_t>(max_dl, 4ULL * 1024 * 1024), false, /*cached=*/true, tmp)) return;

        // 1. DeltaNet FP16 states
        copy_buf_sync(dn_state_buf_, 0, tmp, 0, dn_state_buf_.sz);
        {
            const uint16_t * src = static_cast<const uint16_t *>(tmp.map);
            int dn_i = 0;
            for (int l = 0; l < n_layer_; ++l) {
                if (!is_recr[l]) continue;
                auto & S = ssm_state[l];
                const uint16_t * in = src + static_cast<size_t>(dn_i) * 32u * 128u * 128u;
                if constexpr (sizeof(SsmElemT) == 2) {
                    std::memcpy(S.data(), in, 32u * 128u * 128u * 2u);
                } else {
                    for (size_t i = 0; i < 32u * 128u * 128u; ++i) {
                        S[i] = static_cast<SsmElemT>(fp16_to_fp32(in[i]));
                    }
                }
                ++dn_i;
            }
        }
        // 2. DeltaNet conv states
        copy_buf_sync(dn_conv_buf_, 0, tmp, 0, dn_conv_buf_.sz);
        {
            const float * src = static_cast<const float *>(tmp.map);
            int dn_i = 0;
            for (int l = 0; l < n_layer_; ++l) {
                if (!is_recr[l]) continue;
                std::memcpy(ssm_conv_state[l].data(), src + static_cast<size_t>(dn_i) * 8192u * 3u, 8192u * 3u * 4u);
                ++dn_i;
            }
        }
        // 3. PLE ring
        if (has_ple_ && !ple_conv_hist.empty()) {
            copy_buf_sync(ple_hist_buf_, 0, tmp, 0, ple_hist_buf_.sz);
            std::memcpy(ple_conv_hist.data(), tmp.map, ple_hist_buf_.sz);
        }
        // 4. Newly written GQA KV slots [s0..s1-1]
        if (n_sync > 0) {
            const size_t kv_slots = static_cast<size_t>(max_ctx_) * 2u;
            const size_t kd_per_l = kv_slots * 16u;
            const size_t kq_per_l = kv_slots * 256u;
            const size_t vd_per_l = kv_slots * 16u;
            const size_t sl0 = static_cast<size_t>(s0) * 2u;
            const size_t sync_slots = static_cast<size_t>(n_sync) * 2u;
            const size_t vq_slot_b = kv_v_q4_ ? 128u : 256u;
            const size_t off_kq = sync_slots * 16u;
            const size_t off_vd = off_kq + sync_slots * 256u;
            const size_t off_vq = off_vd + sync_slots * 16u;

            for (int l = 0; l < n_layer_; ++l) {
                const int kvi = full_attn_idx[l];
                if (kvi < 0) continue;
                vkResetFences_(dev_, 1, &fence_);
                vkResetCommandBuffer_(cmd_, 0);
                VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                vkBeginCommandBuffer_(cmd_, &bi);
                VkBufferCopy r0 { sl0 * 16u,                             0,      sync_slots * 16u };
                VkBufferCopy r1 { kd_per_l + sl0 * 256u,                 off_kq, sync_slots * 256u };
                VkBufferCopy r2 { kd_per_l + kq_per_l + sl0 * 16u,       off_vd, sync_slots * 16u };
                VkBufferCopy r3 { kd_per_l + kq_per_l + vd_per_l + sl0 * vq_slot_b, off_vq, sync_slots * vq_slot_b };
                vkCmdCopyBuffer_(cmd_, kv_layer_bufs_[kvi].buf, tmp.buf, 1, &r0);
                vkCmdCopyBuffer_(cmd_, kv_layer_bufs_[kvi].buf, tmp.buf, 1, &r1);
                vkCmdCopyBuffer_(cmd_, kv_layer_bufs_[kvi].buf, tmp.buf, 1, &r2);
                vkCmdCopyBuffer_(cmd_, kv_layer_bufs_[kvi].buf, tmp.buf, 1, &r3);
                vkEndCommandBuffer_(cmd_);
                VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
                vkQueueSubmit_(queue_, 1, &si, fence_);
                vkWaitForFences_(dev_, 1, &fence_, VK_TRUE, UINT64_MAX);

                auto & kv = kv_caches[kvi];
                const uint8_t  * base   = static_cast<const uint8_t *>(tmp.map);
                const uint16_t * kd_in  = reinterpret_cast<const uint16_t *>(base);
                const uint8_t  * kq_in  = base + off_kq;
                const uint16_t * vd_in  = reinterpret_cast<const uint16_t *>(base + off_vd);
                const uint8_t  * vq_in  = base + off_vq;
                for (int i = 0; i < n_sync; ++i) {
                    const int s = s0 + i;
                    for (int hk = 0; hk < 2; ++hk) {
                        const size_t sl = static_cast<size_t>(i) * 2u + hk;
                        BlockQ8_0 * kb = kv.k_ptr(s, hk);
                        for (int b = 0; b < 8; ++b) {
                            kb[b].d = kd_in[sl * 8u + b];
                            std::memcpy(kb[b].qs, kq_in + sl * 256u + b * 32u, 32u);
                        }
                        if (kv_v_q4_) {
                            BlockQ4_0 * vb = kv.v4_ptr(s, hk);
                            for (int b = 0; b < 8; ++b) {
                                vb[b].d = vd_in[sl * 8u + b];
                                std::memcpy(vb[b].qs, vq_in + sl * 128u + b * 16u, 16u);
                            }
                        } else {
                            BlockQ8_0 * vb = kv.v_ptr(s, hk);
                            for (int b = 0; b < 8; ++b) {
                                vb[b].d = vd_in[sl * 8u + b];
                                std::memcpy(vb[b].qs, vq_in + sl * 256u + b * 32u, 32u);
                            }
                        }
                    }
                }
            }
        }
        free_buf(tmp);
    }

    // Initialize Vulkan 1.2 device + pipelines (auto-gated on hardware DP4A + BDA + subgroup >= 32)
    bool init_device() {
        if (dev_ready_) return true;
        lib_ = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) lib_ = ::dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return false;

        gipa_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(lib_, "vkGetInstanceProcAddr"));
        if (!gipa_) return false;
        auto createInst = reinterpret_cast<PFN_vkCreateInstance>(gipa_(nullptr, "vkCreateInstance"));
        if (!createInst) return false;

        VkApplicationInfo ai { VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "tarkh_vk_decode", 1, "tarkh", 1, VK_API_VERSION_1_2 };
        VkInstanceCreateInfo ici { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr };
        if (createInst(&ici, nullptr, &inst_) != VK_SUCCESS) return false;

        auto enumPhys  = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gipa_(inst_, "vkEnumeratePhysicalDevices"));
        auto getProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa_(inst_, "vkGetPhysicalDeviceProperties2"));
        auto getFeats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(gipa_(inst_, "vkGetPhysicalDeviceFeatures2"));
        auto getQfp    = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(gipa_(inst_, "vkGetPhysicalDeviceQueueFamilyProperties"));
        auto getMp     = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(gipa_(inst_, "vkGetPhysicalDeviceMemoryProperties"));
        auto getMp2    = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(gipa_(inst_, "vkGetPhysicalDeviceMemoryProperties2"));
        auto enumExts  = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(gipa_(inst_, "vkEnumerateDeviceExtensionProperties"));
        auto createDev = reinterpret_cast<PFN_vkCreateDevice>(gipa_(inst_, "vkCreateDevice"));
        getMemProps2_  = getMp2;
        if (!enumPhys || !getProps2 || !getFeats2 || !getQfp || !getMp || !enumExts || !createDev) return false;

        uint32_t nd = 0;
        enumPhys(inst_, &nd, nullptr);
        if (nd == 0) return false;
        std::vector<VkPhysicalDevice> pds(nd);
        enumPhys(inst_, &nd, pds.data());

        // Prefer DISCRETE_GPU, then INTEGRATED_GPU; reject CPU/llvmpipe and any GPU lacking HW DP4A + BDA + sg>=32!
        auto pick_score = [&](VkPhysicalDevice pd, std::string & out_name, bool & out_uma,
                              bool & out_budget, bool & out_dp4a_ext, bool & out_ext_host,
                              size_t & out_host_align, uint32_t & out_sg) -> int {
            VkPhysicalDeviceShaderIntegerDotProductProperties dp4a_props {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES, nullptr
            };
            VkPhysicalDeviceSubgroupProperties sg_props {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &dp4a_props
            };
            VkPhysicalDeviceProperties2 p2 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg_props };
            getProps2(pd, &p2);

            if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ||
                p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) return -1;
            if (p2.properties.apiVersion < VK_API_VERSION_1_2) return -1;
            if (sg_props.subgroupSize < 32u) return -1;

            VkPhysicalDeviceShaderIntegerDotProductFeatures dp4a_f {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, nullptr
            };
            VkPhysicalDeviceVulkan12Features f12 {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &dp4a_f
            };
            VkPhysicalDeviceFeatures2 f2 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12 };
            getFeats2(pd, &f2);

            if (!f2.features.shaderInt64 || !f12.bufferDeviceAddress || !dp4a_f.shaderIntegerDotProduct) return -1;
            if (!dp4a_props.integerDotProduct4x8BitPackedSignedAccelerated) return -1;

            uint32_t ne = 0;
            enumExts(pd, nullptr, &ne, nullptr);
            std::vector<VkExtensionProperties> exts(ne);
            enumExts(pd, nullptr, &ne, exts.data());
            bool has_dp4a = false, has_bud = false, has_hm = false;
            for (const auto & e : exts) {
                if (std::strcmp(e.extensionName, "VK_KHR_shader_integer_dot_product") == 0) has_dp4a = true;
                if (std::strcmp(e.extensionName, "VK_EXT_memory_budget") == 0) has_bud = true;
                if (std::strcmp(e.extensionName, "VK_EXT_external_memory_host") == 0) has_hm = true;
            }
            if (!has_dp4a && p2.properties.apiVersion < VK_API_VERSION_1_3) return -1;

            size_t h_align = 4096u;
#if defined(VK_EXT_external_memory_host)
            if (has_hm) {
                VkPhysicalDeviceExternalMemoryHostPropertiesEXT hmp {
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT, nullptr
                };
                VkPhysicalDeviceProperties2 hp2 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &hmp };
                getProps2(pd, &hp2);
                const size_t ha = static_cast<size_t>(hmp.minImportedHostPointerAlignment);
                if (ha >= 1u && ha <= 65536u && (ha & (ha - 1u)) == 0u) h_align = ha;
                else has_hm = false;
            }
#else
            has_hm = false;
#endif

            out_name       = p2.properties.deviceName;
            out_uma        = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
            out_budget     = has_bud;
            out_dp4a_ext   = has_dp4a;
            out_ext_host   = has_hm;
            out_host_align = h_align;
            out_sg         = sg_props.subgroupSize;
            return (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 2 : 1;
        };

        int want_gpu = -1;
        if (const char * ev = std::getenv("TARKH_VK_GPU_INDEX"); ev && ev[0] >= '0' && ev[0] <= '9') {
            want_gpu = std::atoi(ev);
        }
        int best_sc = -1;
        int valid_idx = 0;
        for (auto pd : pds) {
            std::string nm;
            bool uma = false, bud = false, dp4a_ext = false, ext_hm = false;
            size_t h_align = 4096u;
            uint32_t sg = 0;
            int sc = pick_score(pd, nm, uma, bud, dp4a_ext, ext_hm, h_align, sg);
            if (sc >= 0) {
                const bool force_pick = (want_gpu >= 0 && valid_idx == want_gpu);
                if (force_pick || (want_gpu < 0 && sc > best_sc) || best_sc < 0) {
                    best_sc = sc;
                    phys_ = pd;
                    dev_name_ = nm;
                    is_uma_ = uma;
                    has_mem_budget_ = bud;
                    has_dp4a_ext_ = dp4a_ext;
                    has_ext_host_mem_ = ext_hm;
                    host_mem_align_ = h_align;
                    subgroup_size_ = sg;
                    if (force_pick) break;
                }
                ++valid_idx;
            }
        }
        if (best_sc < 0 || phys_ == VK_NULL_HANDLE) return false;

        getMp(phys_, &mp_);
        // Confirm UMA has HOST_CACHED | HOST_COHERENT | DEVICE_LOCAL
        if (is_uma_) {
            const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            bool has_uma_mt = false;
            for (uint32_t i = 0; i < mp_.memoryTypeCount; ++i) {
                if ((mp_.memoryTypes[i].propertyFlags & want) == want) has_uma_mt = true;
            }
            if (!has_uma_mt) is_uma_ = false;
        }

        uint32_t nq = 0;
        getQfp(phys_, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nq);
        getQfp(phys_, &nq, qfs.data());
        qfam_ = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam_ = i; break; }
        }
        if (qfam_ == UINT32_MAX) return false;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam_, 1, &prio };

        VkPhysicalDeviceShaderIntegerDotProductFeatures dp4a_en {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, nullptr, VK_TRUE
        };
        VkPhysicalDeviceVulkan12Features f12_en { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &dp4a_en };
        f12_en.bufferDeviceAddress = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2_en { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12_en };
        f2_en.features.shaderInt64 = VK_TRUE;

        std::vector<const char *> enabled_exts;
        if (has_dp4a_ext_) enabled_exts.push_back("VK_KHR_shader_integer_dot_product");
#if defined(VK_EXT_external_memory_host)
        if (has_ext_host_mem_) enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
#endif
        VkDeviceCreateInfo dci {
            VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2_en, 0,
            1, &qci, 0, nullptr,
            static_cast<uint32_t>(enabled_exts.size()), enabled_exts.data(), nullptr
        };
        if (createDev(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) return false;

        gdpa_ = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa_(inst_, "vkGetDeviceProcAddr"));
        auto getQ = reinterpret_cast<PFN_vkGetDeviceQueue>(gdpa_(dev_, "vkGetDeviceQueue"));
        getQ(dev_, qfam_, 0, &queue_);
#if defined(VK_EXT_external_memory_host)
        if (has_ext_host_mem_) {
            vkGetMemoryHostPointerPropertiesEXT_ = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                gdpa_(dev_, "vkGetMemoryHostPointerPropertiesEXT"));
            if (!vkGetMemoryHostPointerPropertiesEXT_) has_ext_host_mem_ = false;
        }
#endif

        #define LD(M, FN) M = reinterpret_cast<PFN_##FN>(gdpa_(dev_, #FN)); if (!M) return false
        LD(vkCreateBuffer_, vkCreateBuffer);
        LD(vkDestroyBuffer_, vkDestroyBuffer);
        LD(vkGetBufferMemoryRequirements_, vkGetBufferMemoryRequirements);
        LD(vkAllocateMemory_, vkAllocateMemory);
        LD(vkFreeMemory_, vkFreeMemory);
        LD(vkBindBufferMemory_, vkBindBufferMemory);
        LD(vkMapMemory_, vkMapMemory);
        LD(vkGetBufferDeviceAddress_, vkGetBufferDeviceAddress);
        LD(vkCreateShaderModule_, vkCreateShaderModule);
        LD(vkDestroyShaderModule_, vkDestroyShaderModule);
        LD(vkCreatePipelineLayout_, vkCreatePipelineLayout);
        LD(vkDestroyPipelineLayout_, vkDestroyPipelineLayout);
        LD(vkCreateComputePipelines_, vkCreateComputePipelines);
        LD(vkDestroyPipeline_, vkDestroyPipeline);
        LD(vkCreateCommandPool_, vkCreateCommandPool);
        LD(vkDestroyCommandPool_, vkDestroyCommandPool);
        LD(vkAllocateCommandBuffers_, vkAllocateCommandBuffers);
        LD(vkResetCommandBuffer_, vkResetCommandBuffer);
        LD(vkBeginCommandBuffer_, vkBeginCommandBuffer);
        LD(vkEndCommandBuffer_, vkEndCommandBuffer);
        LD(vkCmdBindPipeline_, vkCmdBindPipeline);
        LD(vkCmdPushConstants_, vkCmdPushConstants);
        LD(vkCmdDispatch_, vkCmdDispatch);
        LD(vkCmdDispatchIndirect_, vkCmdDispatchIndirect);
        LD(vkCmdPipelineBarrier_, vkCmdPipelineBarrier);
        LD(vkCmdCopyBuffer_, vkCmdCopyBuffer);
        LD(vkCreateFence_, vkCreateFence);
        LD(vkDestroyFence_, vkDestroyFence);
        LD(vkResetFences_, vkResetFences);
        LD(vkQueueSubmit_, vkQueueSubmit);
        LD(vkWaitForFences_, vkWaitForFences);
        LD(vkDeviceWaitIdle_, vkDeviceWaitIdle);
        #undef LD

        VkCommandPoolCreateInfo cpci {
            VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
            VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam_
        };
        if (vkCreateCommandPool_(dev_, &cpci, nullptr, &cpool_) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo cbai {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool_,
            VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1
        };
        if (vkAllocateCommandBuffers_(dev_, &cbai, &cmd_) != VK_SUCCESS) return false;
        VkFenceCreateInfo fci { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
        if (vkCreateFence_(dev_, &fci, nullptr, &fence_) != VK_SUCCESS) return false;

        if (!create_pipelines()) return false;
        dev_ready_ = true;
        return true;
    }

    // Query free DEVICE_LOCAL VRAM in bytes (uses VK_EXT_memory_budget when available)
    size_t query_free_vram_bytes() const {
        if (has_mem_budget_ && getMemProps2_) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT bud {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT, nullptr
            };
            VkPhysicalDeviceMemoryProperties2 mp2 {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &bud
            };
            getMemProps2_(phys_, &mp2);
            size_t best = 0;
            for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; ++i) {
                if (mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    const size_t b = static_cast<size_t>(bud.heapBudget[i]);
                    const size_t u = static_cast<size_t>(bud.heapUsage[i]);
                    const size_t free_b = (b > u) ? (b - u) : 0u;
                    if (free_b > best) best = free_b;
                }
            }
            if (best > 0) return best;
        }
        size_t best = 0;
        for (uint32_t i = 0; i < mp_.memoryHeapCount; ++i) {
            if (mp_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                best = std::max(best, static_cast<size_t>(mp_.memoryHeaps[i].size));
            }
        }
        return best;
    }

    // Upload all real Qwen4-35B-A3B weights from already-loaded Qwen4ExpEngine members!
    // Template parameter LayerT matches Qwen4Layer, LinearT matches TarkhLinear.
    template <typename CfgT, typename LayerT, typename LinearT>
    bool init_weights(const CfgT & cfg,
                      const std::vector<LayerT> & layers,
                      const std::vector<float> & rope_inv_freq,
                      bool has_hc_head,
                      const std::vector<float> & hc_head_norm,
                      const LinearT & hc_head_down,
                      const LinearT & hc_head_up,
                      const LinearT & lm_head,
                      int max_ctx,
                      bool kv_v_q4,
                      int df2_n_taps,
                      bool df2_tap_block_input,
                      const std::vector<int> & df2_tap_slot,
                      const void * host_file_base = nullptr,
                      size_t host_file_size = 0,
                      int model_fd = -1) {
        if (!init_device()) return false;
        if (ready_) return true;

        const auto t0 = std::chrono::steady_clock::now();
        model_fd_       = model_fd;
        host_file_base_ = static_cast<const uint8_t *>(host_file_base);
        host_file_size_ = host_file_size;
        uma_quanta_pool_ = false;

        n_layer_ = cfg.n_layer;
        H_       = cfg.n_embd;
        HC_      = cfg.hc_count;
        HC_DIM_  = HC_ * H_;
        LR_      = cfg.hc_lr;
        V_       = cfg.n_vocab;
        E_       = cfg.n_expert;
        K_train_ = (cfg.n_expert_used_train > 0) ? cfg.n_expert_used_train : cfg.n_expert_used;
        MI_      = cfg.n_ff_exp;
        SI_      = cfg.n_ff_shexp;
        rms_eps_ = cfg.rms_eps;
        norm_topk_prob_ = cfg.norm_topk_prob;
        has_ple_ = cfg.has_ple;
        ple_kern_ = cfg.ple_conv_k;
        ple_dil_  = cfg.ple_ngram_size;
        ple_ring_len_ = (ple_kern_ - 1) * ple_dil_ + 1;
        has_hc_head_ = has_hc_head;
        max_ctx_ = std::max(64, max_ctx);
        kv_v_q4_ = kv_v_q4;
        df2_n_taps_ = df2_n_taps;
        df2_tap_block_input_ = df2_tap_block_input;
        df2_tap_slot_ = df2_tap_slot;

        if (n_layer_ != 40 || H_ != 2048 || HC_ != 4 || E_ != 256 || MI_ != 512) {
            std::fprintf(stderr, "[vk-decode] unsupported model geometry (L=%d H=%d HC=%d E=%d MI=%d)\n",
                         n_layer_, H_, HC_, E_, MI_);
            return false;
        }

        // Initialize slab pools
        dense_pool_.prefer_vram = true;
        dense_pool_.is_uma = is_uma_;
        exp_vram_pool_.prefer_vram = true;
        exp_vram_pool_.is_uma = is_uma_;
        exp_host_pool_.prefer_vram = false;
        exp_host_pool_.is_uma = is_uma_;

        // Temporary 64 MiB staging buffer for fast DEVICE_LOCAL uploads on discrete GPUs
        if (!is_uma_) {
            if (!alloc_buf(64ULL * 1024 * 1024, false, false, stage_)) return false;
        }

        // Helper: upload raw bytes to a SlabPool, returning BDA
        auto upload_to_pool = [&](SlabPool & pool, const void * src, size_t nbytes, size_t align = 64) -> uint64_t {
            if (!src || nbytes == 0) return 0;
            const size_t sz_al = ((nbytes + align - 1u) / align) * align;
            if (pool.slabs.empty() || pool.cur_off + sz_al > pool.slabs.back().sz) {
                const size_t slab_sz = std::max(kSlabBytes, sz_al);
                Buf sb;
                if (!alloc_buf(slab_sz, pool.prefer_vram, /*cached=*/is_uma_, sb)) return 0;
                pool.slabs.push_back(sb);
                pool.cur_off = 0;
                pool.total_allocated += sb.sz;
            }
            Buf & dst = pool.slabs.back();
            const size_t off = pool.cur_off;
            pool.cur_off += sz_al;
            if (dst.map) {
                std::memcpy(static_cast<uint8_t *>(dst.map) + off, src, nbytes);
            } else {
                upload_via_stage(dst, off, src, nbytes);
            }
            return dst.bda + off;
        };

        auto upload_mat = [&](const LinearT & lin, MatGpu & out) -> bool {
            out = {};
            if (!lin.valid()) return true;
            out.valid = true;
            out.N = static_cast<uint32_t>(lin.N);
            out.K = static_cast<uint32_t>(lin.K);
            if (lin.kind == qc::tarkh::StorageKind::TarkhVQ) {
                const auto & W = lin.tvq;
                const auto & sp = qc::tarkh::tvq_code_spec(W.code);
                out.is_exact = false;
                out.code = W.code;
                out.unit = W.unit;
                out.rot_in = static_cast<uint32_t>(W.rot_in);
                const size_t wb = static_cast<size_t>(W.N / 4) * qc::tarkh::tvq_strip_bytes(W.code, W.K);
                out.w_bda  = upload_to_pool(dense_pool_, W.packed, wb, 64);
                out.cb_bda = upload_to_pool(dense_pool_, W.codebook, static_cast<size_t>(sp.cb_bytes), 64);
                out.sr_bda = upload_to_pool(dense_pool_, W.s_row, static_cast<size_t>(W.N) * 2u, 64);
                if (W.perm_ptr) {
                    out.orig_perm_ptr = W.perm_ptr;
                    out.perm_bda = upload_to_pool(dense_pool_, W.perm_ptr, static_cast<size_t>(W.K) * (W.perm_is_u16 ? 2u : 4u), 64);
                }
                if (W.sign_in_bits) {
                    out.orig_sign_ptr = W.sign_in_bits;
                    out.sign_bda = upload_to_pool(dense_pool_, W.sign_in_bits, static_cast<size_t>((W.K + 31) / 32) * 4u, 64);
                }
                return out.w_bda != 0 && out.cb_bda != 0 && out.sr_bda != 0;
            } else if (lin.kind == qc::tarkh::StorageKind::Exact) {
                out.is_exact = true;
                if (!lin.exact_i8.empty()) {
                    out.exact_is_f32 = false;
                    out.w_bda  = upload_to_pool(dense_pool_, lin.exact_i8.data(), lin.exact_i8.size(), 64);
                    out.cb_bda = upload_to_pool(dense_pool_, lin.exact_i8_scale.data(), lin.exact_i8_scale.size() * 4u, 64);
                    return out.w_bda != 0 && out.cb_bda != 0;
                } else if (!lin.exact_f32.empty()) {
                    out.exact_is_f32 = true;
                    out.w_bda = upload_to_pool(dense_pool_, lin.exact_f32.data(), lin.exact_f32.size() * 4u, 64);
                    return out.w_bda != 0;
                }
            }
            return false;
        };

        // 1. Upload RoPE frequencies & Final HC Head
        rope_inv_bda_ = upload_to_pool(dense_pool_, rope_inv_freq.data(), rope_inv_freq.size() * 4u, 64);
        if (has_hc_head_) {
            hc_head_norm_bda_ = upload_to_pool(dense_pool_, hc_head_norm.data(), hc_head_norm.size() * 4u, 64);
            if (!upload_mat(hc_head_down, hc_head_down_) || !upload_mat(hc_head_up, hc_head_up_)) return false;
        }

        // 2. Upload LM Head (any TarkhVQ code: TVQ2/TVQ2p5/TVQ3/TVQ4/4D-VQ/TVQ1p5_2D) split into 2..4 chunks <= 100 MiB each (Adreno 750 safe!)
        if (lm_head.kind != qc::tarkh::StorageKind::TarkhVQ || vk_moe_code_id(lm_head.tvq.code) > 7u) {
            std::fprintf(stderr, "[vk-decode] lm_head must be TarkhVQ\n");
            return false;
        }
        {
            const auto & W = lm_head.tvq;
            const auto & sp = qc::tarkh::tvq_code_spec(W.code);
            lm_head_code_ = W.code;
            lm_head_K_ = static_cast<uint32_t>(W.K);
            lm_head_N_ = static_cast<uint32_t>(W.N);
            lm_head_unit_ = W.unit;
            lm_head_rot_  = static_cast<uint32_t>(W.rot_in);
            lm_head_cb_bda_ = upload_to_pool(dense_pool_, W.codebook, static_cast<size_t>(sp.cb_bytes), 64);
            if (W.perm_ptr) lm_head_perm_bda_ = upload_to_pool(dense_pool_, W.perm_ptr, static_cast<size_t>(W.K) * (W.perm_is_u16 ? 2u : 4u), 64);
            if (W.sign_in_bits) lm_head_sign_bda_ = upload_to_pool(dense_pool_, W.sign_in_bits, static_cast<size_t>((W.K + 31) / 32) * 4u, 64);

            const size_t strip_b = qc::tarkh::tvq_strip_bytes(W.code, W.K);
            const size_t total_lm_b = static_cast<size_t>(lm_head_N_ / 4u) * strip_b;
            const size_t target_chunk = 100ULL * 1024 * 1024;
            lm_n_chunks_ = std::clamp<int>(static_cast<int>((total_lm_b + target_chunk - 1u) / target_chunk), 2, 4);
            uint32_t cur_r = 0u;
            for (int ch = 0; ch < lm_n_chunks_; ++ch) {
                const uint32_t rem_ch = static_cast<uint32_t>(lm_n_chunks_ - ch);
                const uint32_t rem_r  = lm_head_N_ - cur_r;
                const uint32_t cnt    = (ch + 1 == lm_n_chunks_) ? rem_r : (((rem_r / rem_ch) & ~15u));
                lm_chunk_[ch].row_off = cur_r;
                lm_chunk_[ch].N = cnt;
                const size_t w_off = static_cast<size_t>(cur_r / 4u) * strip_b;
                const size_t w_len = static_cast<size_t>(cnt / 4u) * strip_b;
                lm_chunk_[ch].w_bda  = upload_to_pool(dense_pool_, W.packed + w_off, w_len, 64);
                lm_chunk_[ch].sr_bda = upload_to_pool(dense_pool_, W.s_row + cur_r, static_cast<size_t>(cnt) * 2u, 64);
                if (!lm_chunk_[ch].w_bda || !lm_chunk_[ch].sr_bda) return false;
                cur_r += cnt;
            }
        }

        // 3. Allocate Persistent GPU States (DeltaNet FP16 + conv + spec_rec + PLE + GQA KV Cache)
        // DeltaNet FP16 states: 30 * 32 * 128 * 128 * 2B = 30 MiB
        const size_t dn_state_bytes = static_cast<size_t>(kNumDn) * 32u * 128u * 128u * 2u;
        if (!alloc_buf(dn_state_bytes, true, false, dn_state_buf_)) return false;

        // DeltaNet conv states + spec_rec buffers
        const size_t dn_conv_per_l = 8192u * 3u * 4u;
        const size_t dn_recc_per_l = static_cast<size_t>(kMaxB) * 8192u * 4u;
        const size_t dn_reckv_per_l = static_cast<size_t>(kMaxB) * 6144u * 4u;
        const size_t dn_recba_per_l = static_cast<size_t>(kMaxB) * 64u * 4u;
        if (!alloc_buf(static_cast<size_t>(kNumDn) * dn_conv_per_l, true, false, dn_conv_buf_)) return false;
        if (!alloc_buf(static_cast<size_t>(kNumDn) * (dn_recc_per_l + dn_reckv_per_l + dn_recba_per_l), true, false, dn_spec_buf_)) return false;

        // PLE conv ring + spec_rec_ple
        if (has_ple_) {
            if (!alloc_buf(static_cast<size_t>(ple_ring_len_) * HC_DIM_ * 4u, true, false, ple_hist_buf_)) return false;
            if (!alloc_buf(static_cast<size_t>(kMaxB) * HC_DIM_ * 4u, true, false, ple_spec_buf_)) return false;
        }

        // GQA KV cache SOA per layer (10 layers, max_ctx_, 2 kv heads, 256 dim)
        const size_t kv_slots = static_cast<size_t>(max_ctx_) * 2u;
        const size_t kd_per_l = kv_slots * 4u * 4u;                           // 8 fp16 = 16B/slot
        const size_t kq_per_l = kv_slots * 64u * 4u;                          // 256 int8 = 256B/slot
        const size_t vd_per_l = kv_slots * 4u * 4u;                           // 8 fp16 = 16B/slot
        const size_t vq_per_l = kv_slots * (kv_v_q4_ ? 32u : 64u) * 4u;       // 128B (Q4_0) or 256B (Q8_0)
        const size_t kv_one_l = ((kd_per_l + kq_per_l + vd_per_l + vq_per_l + 255u) / 256u) * 256u;
        kv_layer_bufs_.resize(kNumGqa);
        for (int g = 0; g < kNumGqa; ++g) {
            if (!alloc_buf(kv_one_l, true, false, kv_layer_bufs_[g])) return false;
        }

        // 4. Upload all 40 layers' dense weights + build DnLayerDesc & GqaLayerDesc tables
        layers_gpu_.resize(n_layer_);
        std::vector<GpuDnLayerDesc> dn_descs(kNumDn);
        std::vector<GpuGqaLayerDesc> gqa_descs(kNumGqa);
        int dn_i = 0, kv_i = 0;

        for (int l = 0; l < n_layer_; ++l) {
            const auto & ly = layers[l];
            auto & lg = layers_gpu_[l];
            lg.is_recr = ly.is_recr;
            lg.is_ple  = ly.is_ple;

            if (ly.is_ple && has_ple_) {
                if (!upload_mat(ly.f_ple_key, lg.ple_key) || !upload_mat(ly.f_ple_value, lg.ple_val)) return false;
                lg.ple_wk    = upload_to_pool(dense_pool_, ly.f_ple_norm_key.data(),   ly.f_ple_norm_key.size() * 4u, 64);
                lg.ple_wq    = upload_to_pool(dense_pool_, ly.f_ple_norm_query.data(), ly.f_ple_norm_query.size() * 4u, 64);
                lg.ple_wc    = upload_to_pool(dense_pool_, ly.f_ple_norm_conv.data(),  ly.f_ple_norm_conv.size() * 4u, 64);
                lg.ple_wconv = upload_to_pool(dense_pool_, ly.f_ple_conv1d.data(),     ly.f_ple_conv1d.size() * 4u, 64);
            }

            lg.hc_attn_norm = upload_to_pool(dense_pool_, ly.f_hc_attn_norm.data(), ly.f_hc_attn_norm.size() * 4u, 64);
            if (!upload_mat(ly.f_hc_attn_down, lg.hc_attn_down) ||
                !upload_mat(ly.f_hc_attn_inject, lg.hc_attn_inj) ||
                !upload_mat(ly.f_hc_attn_up, lg.hc_attn_up)) return false;

            if (ly.is_recr) {
                lg.dn_idx = dn_i;
                if (!upload_mat(ly.f_in_proj_qkv, lg.dn_qkv) ||
                    !upload_mat(ly.f_in_proj_z,   lg.dn_z) ||
                    !upload_mat(ly.f_in_proj_b,   lg.dn_b) ||
                    !upload_mat(ly.f_in_proj_a,   lg.dn_a) ||
                    !upload_mat(ly.f_ssm_out,     lg.dn_out)) return false;

                auto & dd = dn_descs[dn_i];
                dd.wconv  = upload_to_pool(dense_pool_, ly.f_ssm_conv1d.data(), ly.f_ssm_conv1d.size() * 4u, 64);
                dd.ssm_a  = upload_to_pool(dense_pool_, ly.f_ssm_a.data(),      ly.f_ssm_a.size() * 4u, 64);
                dd.ssm_dt = upload_to_pool(dense_pool_, ly.f_ssm_dt.data(),     ly.f_ssm_dt.size() * 4u, 64);
                dd.ssm_nw = upload_to_pool(dense_pool_, ly.f_ssm_norm.data(),   ly.f_ssm_norm.size() * 4u, 64);
                dd.conv_state    = dn_conv_buf_.bda + static_cast<size_t>(dn_i) * dn_conv_per_l;
                const size_t sbase = static_cast<size_t>(dn_i) * (dn_recc_per_l + dn_reckv_per_l + dn_recba_per_l);
                dd.spec_rec_conv = dn_spec_buf_.bda + sbase;
                dd.spec_rec_kv   = dn_spec_buf_.bda + sbase + dn_recc_per_l;
                dd.spec_rec_ba   = dn_spec_buf_.bda + sbase + dn_recc_per_l + dn_reckv_per_l;
                ++dn_i;
            } else {
                lg.kv_idx = kv_i;
                if (!upload_mat(ly.f_wq, lg.gqa_q) ||
                    !upload_mat(ly.f_wk, lg.gqa_k) ||
                    !upload_mat(ly.f_wv, lg.gqa_v) ||
                    !upload_mat(ly.f_wo, lg.gqa_o)) return false;

                auto & gd = gqa_descs[kv_i];
                gd.q_norm = upload_to_pool(dense_pool_, ly.f_q_norm.data(), ly.f_q_norm.size() * 4u, 64);
                gd.k_norm = upload_to_pool(dense_pool_, ly.f_k_norm.data(), ly.f_k_norm.size() * 4u, 64);
                const uint64_t b0 = kv_layer_bufs_[kv_i].bda;
                gd.kv_kd = b0;
                gd.kv_kq = b0 + kd_per_l;
                gd.kv_vd = b0 + kd_per_l + kq_per_l;
                gd.kv_vq = b0 + kd_per_l + kq_per_l + vd_per_l;
                ++kv_i;
            }

            lg.hc_ffn_norm = upload_to_pool(dense_pool_, ly.f_hc_ffn_norm.data(), ly.f_hc_ffn_norm.size() * 4u, 64);
            if (!upload_mat(ly.f_hc_ffn_down, lg.hc_ffn_down) ||
                !upload_mat(ly.f_hc_ffn_inject, lg.hc_ffn_inj) ||
                !upload_mat(ly.f_hc_ffn_up, lg.hc_ffn_up)) return false;

            if (!upload_mat(ly.f_router, lg.router)) return false;
            lg.has_shexp = ly.f_has_shexp;
            if (lg.has_shexp) {
                if (!upload_mat(ly.f_sh_gate, lg.sh_gate) ||
                    !upload_mat(ly.f_sh_up,   lg.sh_up) ||
                    !upload_mat(ly.f_sh_down, lg.sh_down) ||
                    !upload_mat(ly.f_sh_gate_inp, lg.sh_gate_inp)) return false;
            }
            // Shared layer-wide perm_in & sign_in for all 256 routed experts!
            const auto & e0_gu = ly.f_exp_gate_up[0].tvq;
            const auto & e0_dn = ly.f_exp_down[0].tvq;
            lg.exp_gu_rot = static_cast<uint32_t>(e0_gu.rot_in);
            lg.exp_dn_rot = static_cast<uint32_t>(e0_dn.rot_in);
            lg.orig_exp_gu_perm = e0_gu.perm_ptr;
            lg.orig_exp_gu_sign = e0_gu.sign_in_bits;
            if (e0_gu.perm_ptr) lg.exp_gu_perm = upload_to_pool(dense_pool_, e0_gu.perm_ptr, static_cast<size_t>(e0_gu.K) * 2u, 64);
            if (e0_gu.sign_in_bits) lg.exp_gu_sign = upload_to_pool(dense_pool_, e0_gu.sign_in_bits, static_cast<size_t>(e0_gu.K / 32) * 4u, 64);
            if (e0_dn.perm_ptr) lg.exp_dn_perm = upload_to_pool(dense_pool_, e0_dn.perm_ptr, static_cast<size_t>(e0_dn.K) * 2u, 64);
            if (e0_dn.sign_in_bits) lg.exp_dn_sign = upload_to_pool(dense_pool_, e0_dn.sign_in_bits, static_cast<size_t>(e0_dn.K / 32) * 4u, 64);
        }

        dn_table_bda_  = upload_to_pool(dense_pool_, dn_descs.data(),  dn_descs.size() * sizeof(GpuDnLayerDesc), 64);
        gqa_table_bda_ = upload_to_pool(dense_pool_, gqa_descs.data(), gqa_descs.size() * sizeof(GpuGqaLayerDesc), 64);

        // 5. Allocate Scratch + Upload + HOST_CACHED Readback Buffers BEFORE sizing VRAM expert pool!
        if (!alloc_scratch_and_io()) return false;

        // 6. Upload ALL 10,240 Routed MoE Experts' tiny metadata (CB + SR = ~62–68 MiB) to DEVICE_LOCAL VRAM!
        //    Supports BOTH uniform (v2.0 TVQ2 or pure 4D-VQ) AND heterogeneous Zipf-Hybrid 4D-VQ layers
        //    (e.g. Top-64 hot STVQ2_4D 2.00 bpw + 192 cold STVQ1p75_4D 1.75 bpw [+ TVQ1p5_4D 1.50 bpw])!
        std::vector<GpuExpertDesc> exp_descs(static_cast<size_t>(n_layer_) * kNumExperts);
        exp_slots_.resize(static_cast<size_t>(n_layer_) * kNumExperts);
        std::vector<size_t> layer_max_gu(n_layer_, 0u);
        std::vector<size_t> layer_max_dn(n_layer_, 0u);
        size_t global_max_gu = 0u, global_max_dn = 0u;
        size_t total_all_exp_bytes = 0u;
        bool any_hetero_layer = false;

        // Upload CB & SR of all 10,240 experts into dense_pool_ (~62–68 MiB total -> 100% VRAM!)
        for (int l = 0; l < n_layer_; ++l) {
            const auto & ly = layers[l];
            auto & lg = layers_gpu_[l];
            lg.exp_code_mask = 0u;
            for (int e = 0; e < kNumExperts; ++e) {
                if (ly.f_exp_gate_up[e].kind != qc::tarkh::StorageKind::TarkhVQ ||
                    ly.f_exp_down[e].kind    != qc::tarkh::StorageKind::TarkhVQ) {
                    std::fprintf(stderr, "[vk-decode] expert L%d E%d must be TarkhVQ\n", l, e);
                    return false;
                }
                const auto & wgu = ly.f_exp_gate_up[e].tvq;
                const auto & wdn = ly.f_exp_down[e].tvq;
                const uint32_t gu_cid = vk_moe_code_id(wgu.code);
                const uint32_t dn_cid = vk_moe_code_id(wdn.code);
                if (gu_cid > 7u || dn_cid > 7u || gu_cid != dn_cid) {
                    std::fprintf(stderr, "[vk-decode] unsupported expert code L%d E%d (gu=%d dn=%d)\n",
                                 l, e, (int)wgu.code, (int)wdn.code);
                    return false;
                }
                const auto & sp_gu = qc::tarkh::tvq_code_spec(wgu.code);
                const auto & sp_dn = qc::tarkh::tvq_code_spec(wdn.code);
                const size_t gu_b = qc::tarkh::tvq_packed_bytes(wgu.code, wgu.N, wgu.K);
                const size_t dn_b = qc::tarkh::tvq_packed_bytes(wdn.code, wdn.N, wdn.K);
                layer_max_gu[l] = std::max(layer_max_gu[l], gu_b);
                layer_max_dn[l] = std::max(layer_max_dn[l], dn_b);
                global_max_gu   = std::max(global_max_gu, gu_b);
                global_max_dn   = std::max(global_max_dn, dn_b);
                total_all_exp_bytes += (gu_b + dn_b);
                lg.exp_code_mask |= (1u << gu_cid);

                const size_t idx = static_cast<size_t>(l) * kNumExperts + e;
                auto & ed = exp_descs[idx];
                auto & si = exp_slots_[idx];
                ed.gu_cb   = upload_to_pool(dense_pool_, wgu.codebook, static_cast<size_t>(sp_gu.cb_bytes), 64);
                ed.gu_sr   = upload_to_pool(dense_pool_, wgu.s_row, static_cast<size_t>(wgu.N) * 2u, 64);
                ed.dn_cb   = upload_to_pool(dense_pool_, wdn.codebook, static_cast<size_t>(sp_dn.cb_bytes), 64);
                ed.dn_sr   = upload_to_pool(dense_pool_, wdn.s_row, static_cast<size_t>(wdn.N) * 2u, 64);
                ed.gu_unit = wgu.unit;
                ed.dn_unit = wdn.unit;
                ed.gu_code = gu_cid;
                ed.dn_code = dn_cid;
                si.gu_bytes = gu_b;
                si.dn_bytes = dn_b;
                si.gu_code  = gu_cid;
                si.dn_code  = dn_cid;
                if (!ed.gu_cb || !ed.gu_sr || !ed.dn_cb || !ed.dn_sr) return false;
            }
            std::vector<uint32_t> present_codes;
            for (uint32_t cid = 0u; cid <= 7u; ++cid) {
                if (lg.exp_code_mask & (1u << cid)) present_codes.push_back(cid);
            }
            if (present_codes.empty() || present_codes.size() > 3u) {
                std::fprintf(stderr, "[vk-decode] L%d has %zu distinct expert codes (supported: 1..3)\n",
                             l, present_codes.size());
                return false;
            }
            // Sort tiers by descending bits_per_weight (tier 0 = highest-bpw hot experts!)
            std::stable_sort(present_codes.begin(), present_codes.end(), [](uint32_t a, uint32_t b) {
                const float ba = qc::tarkh::tvq_code_spec(static_cast<qc::tarkh::TvqCode>(a)).bits_per_weight;
                const float bb = qc::tarkh::tvq_code_spec(static_cast<qc::tarkh::TvqCode>(b)).bits_per_weight;
                return ba > bb;
            });
            lg.exp_tier_count = static_cast<uint32_t>(present_codes.size());
            lg.exp_hetero = (present_codes.size() > 1u);
            lg.exp_tier_code[0] = present_codes[0];
            lg.exp_tier_code[1] = (present_codes.size() > 1u) ? present_codes[1] : 0xFFu;
            lg.exp_tier_code[2] = (present_codes.size() > 2u) ? present_codes[2] : 0xFFu;
            lg.exp_tier_codes_packed = (lg.exp_tier_code[0] & 0xFFu) |
                                       ((lg.exp_tier_code[1] & 0xFFu) << 8u) |
                                       ((lg.exp_tier_code[2] & 0xFFu) << 16u);
            if (lg.exp_hetero) any_hetero_layer = true;
        }
        size_t per_epl_bytes = 0u;
        for (int l = 0; l < n_layer_; ++l) per_epl_bytes += (layer_max_gu[l] + layer_max_dn[l]);

        // On UMA (Adreno 750 12 GB S24 Ultra), try zero-copy VK_EXT_external_memory_host import of
        // file_bytes() in <=120 MiB 4K-aligned slices FIRST (0 MiB extra RAM!).
        // If unavailable AND MemAvailable cannot fit all 10,240 experts + 1.9 GiB headroom,
        // automatically activate Dynamic 8-Layer Chunked VkQuantaPool UMA Mode (0 OOM, zero page-cache pread)!
        bool uma_zc_experts = false;
#if defined(VK_EXT_external_memory_host)
        if (is_uma_ && has_ext_host_mem_ && host_file_base && host_file_size > 0u) {
            uma_zc_experts = try_import_host_file_slices(host_file_base, host_file_size);
        }
#else
        (void)host_file_base;
        (void)host_file_size;
#endif
        int test_uma_pool_epl = -1;
        if (const char * env_up = std::getenv("TARKH_VK_TEST_UMA_POOL")) {
            const int v = std::atoi(env_up);
            if (v >= 16 && v < kNumExperts) test_uma_pool_epl = v;
        }

        if (test_uma_pool_epl > 0) {
            uma_quanta_pool_ = true;
            uma_zc_experts = false;
            vram_exp_per_layer_ = test_uma_pool_epl;
        } else if (is_uma_ && !uma_zc_experts) {
            // Reclaim clean page cache warmed during dense_pool_ upload BEFORE reading MemAvailable!
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
            if (model_fd_ >= 0) (void)::posix_fadvise(model_fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
            const size_t sys_avail = read_linux_mem_avail_bytes();
            const size_t sys_total = read_linux_mem_total_bytes();
            // Reserve 1.25 GiB on UMA + hard-cap exp_vram_pool_ to 4.00 GiB on <=12 GB phones so total GPU UMA + prefill
            // ALWAYS stays safely below the 7.1 GiB Android kswapd cliff (keeps MemAvail >= 2.1 GiB, pp=25+ t/s,
            // pread=0.89ms/exp, 0 SSRM clamp: ~134/L on v2.0, ~156/L on v2.1-Zipf4D)!
            const size_t reserve_uma = 1280ULL * 1024 * 1024;
            const size_t cap_12gb    = (sys_total > 0u && sys_total <= 13ULL * 1024 * 1024 * 1024)
                                       ? (4096ULL * 1024 * 1024) : total_all_exp_bytes;
            if (sys_avail > 0u && (sys_avail < total_all_exp_bytes + reserve_uma || cap_12gb < total_all_exp_bytes)) {
                size_t usable_uma = (sys_avail > reserve_uma) ? (sys_avail - reserve_uma) : 0u;
                if (usable_uma > cap_12gb) usable_uma = cap_12gb;
                const int epl = std::clamp(static_cast<int>(usable_uma / std::max<size_t>(1u, per_epl_bytes)),
                                           0, kNumExperts - 1);
                if (epl < 32) {
                    std::fprintf(stderr,
                        "[vk-decode] UMA MemAvailable=%.1f MiB leaves only %d experts/L (<32 min after 1.88 GiB safety); falling back cleanly to CPU+QuantaPool.\n",
                        static_cast<double>(sys_avail) / 1048576.0, epl);
                    shutdown();
                    return false;
                }
                uma_quanta_pool_ = true;
                vram_exp_per_layer_ = epl;
            } else {
                vram_exp_per_layer_ = kNumExperts;
            }
        } else {
            // Discrete GPU (or UMA with full RAM / zero-copy host import)
            const size_t free_vram = query_free_vram_bytes();
            const size_t reserve_vram = is_uma_ ? (1536ULL * 1024 * 1024) : (512ULL * 1024 * 1024);
            const size_t usable_vram  = (free_vram > reserve_vram) ? (free_vram - reserve_vram) : 0u;
            int epl = (uma_zc_experts || usable_vram >= total_all_exp_bytes)
                ? kNumExperts
                : static_cast<int>(usable_vram / std::max<size_t>(1u, per_epl_bytes));
            if (const char * env_lim = std::getenv("TARKH_VK_VRAM_EXPERTS_PER_LAYER")) {
                const int v = std::atoi(env_lim);
                if (v >= 0 && v <= kNumExperts) epl = v;
            }
            vram_exp_per_layer_ = std::clamp(epl, 0, kNumExperts);
        }

        total_vram_experts_ = 0;
        total_host_experts_ = 0;

        const size_t n_slots_tot = static_cast<size_t>(n_layer_) * std::max(1, vram_exp_per_layer_);
        vram_owner_.assign(n_slots_tot, -1);
        layer_vram_slot_gu_.assign(n_slots_tot, 0);
        layer_vram_slot_dn_.assign(n_slots_tot, 0);
        layer_vram_slot_gu_map_.assign(n_slots_tot, nullptr);
        layer_vram_slot_dn_map_.assign(n_slots_tot, nullptr);
        layer_vram_slot_gu_buf_.assign(n_slots_tot, VK_NULL_HANDLE);
        layer_vram_slot_dn_buf_.assign(n_slots_tot, VK_NULL_HANDLE);
        layer_vram_slot_gu_off_.assign(n_slots_tot, 0);
        layer_vram_slot_dn_off_.assign(n_slots_tot, 0);
        slot_use_tick_.assign(n_slots_tot, 0);
        slot_pin_gen_.assign(n_slots_tot, 0);
        uma_tick_ = 0;
        uma_chunk_gen_ = 0;

        auto alloc_pool_slot = [&](SlabPool & pool, size_t nbytes, size_t align,
                                   uint64_t & out_bda, VkBuffer & out_buf, size_t & out_off, uint8_t *& out_map) -> bool {
            const size_t sz_al = ((nbytes + align - 1u) / align) * align;
            if (pool.slabs.empty() || pool.cur_off + sz_al > pool.slabs.back().sz) {
                const size_t slab_sz = std::max(kSlabBytes, sz_al);
                Buf sb;
                if (!alloc_buf(slab_sz, pool.prefer_vram, /*cached=*/is_uma_, sb)) return false;
                pool.slabs.push_back(sb);
                pool.cur_off = 0;
                pool.total_allocated += sb.sz;
            }
            Buf & dst = pool.slabs.back();
            const size_t off = pool.cur_off;
            pool.cur_off += sz_al;
            out_bda = dst.bda + off;
            out_buf = dst.buf;
            out_off = off;
            out_map = dst.map ? (static_cast<uint8_t *>(dst.map) + off) : nullptr;
            return true;
        };

        auto ptr_to_file_off = [&](const void * ptr, size_t nbytes) -> int64_t {
            if (!host_file_base_ || host_file_size_ == 0u || !ptr) return -1;
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(host_file_base_);
            const uintptr_t px = reinterpret_cast<uintptr_t>(ptr);
            if (px >= b0 && (px - b0) + nbytes <= host_file_size_) {
                return static_cast<int64_t>(px - b0);
            }
            return -1;
        };

        const bool allow_swaps = uma_quanta_pool_ || (vram_exp_per_layer_ < kNumExperts);
        std::vector<int> exp_order(kNumExperts);

        for (int l = 0; l < n_layer_; ++l) {
            const auto & ly = layers[l];
            for (int e = 0; e < kNumExperts; ++e) exp_order[e] = e;
            // On heterogeneous Zipf-Hybrid layers (S/M/L/XL), pre-place highest-bpw hot experts in VRAM/UMA first!
            // On uniform layers (v2.0 TVQ2 or All-TVQ4), order stays strictly 0..255 (100% bit-exact zero regression).
            if (layers_gpu_[l].exp_hetero) {
                std::stable_sort(exp_order.begin(), exp_order.end(), [&](int a, int b) {
                    const uint32_t ca = exp_slots_[static_cast<size_t>(l) * kNumExperts + a].gu_code;
                    const uint32_t cb = exp_slots_[static_cast<size_t>(l) * kNumExperts + b].gu_code;
                    const float ba = qc::tarkh::tvq_code_spec(static_cast<qc::tarkh::TvqCode>(ca)).bits_per_weight;
                    const float bb = qc::tarkh::tvq_code_spec(static_cast<qc::tarkh::TvqCode>(cb)).bits_per_weight;
                    return ba > bb;
                });
            }

            for (int rank = 0; rank < kNumExperts; ++rank) {
                const int e = exp_order[rank];
                const auto & wgu = ly.f_exp_gate_up[e].tvq;
                const auto & wdn = ly.f_exp_down[e].tvq;
                const size_t idx = static_cast<size_t>(l) * kNumExperts + e;
                auto & ed = exp_descs[idx];
                auto & si = exp_slots_[idx];
                const size_t gu_b = si.gu_bytes;
                const size_t dn_b = si.dn_bytes;
                const size_t slot_gu_b = allow_swaps ? layer_max_gu[l] : gu_b;
                const size_t slot_dn_b = allow_swaps ? layer_max_dn[l] : dn_b;

                si.cpu_gu_ptr  = wgu.packed;
                si.cpu_dn_ptr  = wdn.packed;
                si.file_gu_off = ptr_to_file_off(wgu.packed, gu_b);
                si.file_dn_off = ptr_to_file_off(wdn.packed, dn_b);

                if (uma_zc_experts) {
                    const uint64_t gu_z = resolve_imported_bda(wgu.packed, gu_b);
                    const uint64_t dn_z = resolve_imported_bda(wdn.packed, dn_b);
                    if (gu_z && dn_z) {
                        si.in_vram = true;
                        si.vram_gu_bda = gu_z;
                        si.vram_dn_bda = dn_z;
                        ed.gu_w = gu_z;
                        ed.dn_w = dn_z;
                        ++total_vram_experts_;
                        continue;
                    }
                }

                const bool put_vram = (rank < vram_exp_per_layer_);
                if (put_vram) {
                    uint64_t gu_v = 0, dn_v = 0;
                    VkBuffer gu_b_vk = VK_NULL_HANDLE, dn_b_vk = VK_NULL_HANDLE;
                    size_t gu_o = 0, dn_o = 0;
                    uint8_t * gu_m = nullptr, * dn_m = nullptr;
                    if (alloc_pool_slot(exp_vram_pool_, slot_gu_b, 64, gu_v, gu_b_vk, gu_o, gu_m) &&
                        alloc_pool_slot(exp_vram_pool_, slot_dn_b, 64, dn_v, dn_b_vk, dn_o, dn_m)) {
                        if (gu_m && dn_m) {
                            // Zero-page-cache ::pread() directly into UMA slab when model_fd_ is available!
                            if (uma_quanta_pool_ && model_fd_ >= 0 && si.file_gu_off >= 0 && si.file_dn_off >= 0 &&
                                pread_exact(model_fd_, gu_m, gu_b, si.file_gu_off) &&
                                pread_exact(model_fd_, dn_m, dn_b, si.file_dn_off)) {
                                evict_file_pages(model_fd_, si.file_gu_off, gu_b);
                                evict_file_pages(model_fd_, si.file_dn_off, dn_b);
                            } else {
                                std::memcpy(gu_m, wgu.packed, gu_b);
                                std::memcpy(dn_m, wdn.packed, dn_b);
                            }
                        } else {
                            Buf dst_gu {}; dst_gu.buf = gu_b_vk;
                            Buf dst_dn {}; dst_dn.buf = dn_b_vk;
                            upload_via_stage(dst_gu, gu_o, wgu.packed, gu_b);
                            upload_via_stage(dst_dn, dn_o, wdn.packed, dn_b);
                        }
                        si.in_vram = true;
                        si.vram_slot = static_cast<uint32_t>(rank);
                        si.vram_gu_bda = gu_v;
                        si.vram_dn_bda = dn_v;
                        ed.gu_w = gu_v;
                        ed.dn_w = dn_v;
                        const size_t vidx = static_cast<size_t>(l) * vram_exp_per_layer_ + rank;
                        vram_owner_[vidx] = e;
                        layer_vram_slot_gu_[vidx] = gu_v;
                        layer_vram_slot_dn_[vidx] = dn_v;
                        layer_vram_slot_gu_map_[vidx] = gu_m;
                        layer_vram_slot_dn_map_[vidx] = dn_m;
                        layer_vram_slot_gu_buf_[vidx] = gu_b_vk;
                        layer_vram_slot_dn_buf_[vidx] = dn_b_vk;
                        layer_vram_slot_gu_off_[vidx] = gu_o;
                        layer_vram_slot_dn_off_[vidx] = dn_o;
                        ++total_vram_experts_;
                        continue;
                    }
                    if (uma_quanta_pool_) {
                        shutdown();
                        return false;
                    }
                }
                if (uma_quanta_pool_) {
                    // Cold expert in UMA VkQuantaPool: 0 MiB allocated, promoted on-demand via ::pread()!
                    si.in_vram = false;
                    ed.gu_w = 0;
                    ed.dn_w = 0;
                    continue;
                }
                // Discrete GPU Cold tier: pinned HOST_VISIBLE | HOST_COHERENT RAM accessible directly by GPU via BDA!
                // Sized to layer_max_gu/dn so arbitrary dynamic hot<->cold swaps never overflow!
                uint64_t gu_h = 0, dn_h = 0;
                VkBuffer gu_hb = VK_NULL_HANDLE, dn_hb = VK_NULL_HANDLE;
                size_t gu_ho = 0, dn_ho = 0;
                uint8_t * gu_hm = nullptr, * dn_hm = nullptr;
                if (!alloc_pool_slot(exp_host_pool_, slot_gu_b, 64, gu_h, gu_hb, gu_ho, gu_hm) ||
                    !alloc_pool_slot(exp_host_pool_, slot_dn_b, 64, dn_h, dn_hb, dn_ho, dn_hm) ||
                    !gu_hm || !dn_hm) return false;
                std::memcpy(gu_hm, wgu.packed, gu_b);
                std::memcpy(dn_hm, wdn.packed, dn_b);
                si.in_vram = false;
                si.host_gu_bda = gu_h;
                si.host_dn_bda = dn_h;
                ed.gu_w = gu_h;
                ed.dn_w = dn_h;
                ++total_host_experts_;
            }
        }

        // Store ExpDesc table in HOST_VISIBLE | HOST_COHERENT (only 640 KiB!) so dynamic VRAM/UMA promotion
        // updates ExpertDesc pointers in 2 nanoseconds with zero staging copy!
        if (!alloc_buf(exp_descs.size() * sizeof(GpuExpertDesc), is_uma_, /*cached=*/true, exp_table_buf_)) return false;
        std::memcpy(exp_table_buf_.map, exp_descs.data(), exp_descs.size() * sizeof(GpuExpertDesc));
        exp_table_host_ = std::move(exp_descs);

        // Expert hit counter buffer (40 * 256 * 4B = 40 KiB, HOST_CACHED so CPU reads in 2 us!)
        if (!alloc_buf(static_cast<size_t>(n_layer_) * kNumExperts * 4u, is_uma_, /*cached=*/true, exp_hit_buf_)) return false;
        std::memset(exp_hit_buf_.map, 0, exp_hit_buf_.sz);

        if (uma_quanta_pool_) {
            if (!alloc_buf(2048u, is_uma_, /*cached=*/true, miss_buf_)) return false;
            std::memset(miss_buf_.map, 0, miss_buf_.sz);
            // (n_layer_ + 1) res_hc checkpoints: [0..n_layer_-1] = layer input ckpt, [n_layer_] = c_end post-Attn ckpt for MoE-only resume!
            if (!alloc_buf(static_cast<size_t>(n_layer_ + 1) * kMaxB * HC_DIM_ * 4u, true, false, chunk_res_hc_buf_)) return false;
            uma_hits_before_.assign(static_cast<size_t>(n_layer_) * kNumExperts, 0u);
            start_pread_pool();
            if (!is_uma_) {
                if (!alloc_buf(std::max(global_max_gu, global_max_dn), false, false, uma_stage_buf_)) return false;
            }
        }

        // Free temporary 64 MiB upload staging buffer (zero wasted RAM!)
        free_buf(stage_);

        const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (std::getenv("TARKH_VK_UMA_DBG")) {
            std::fprintf(stderr, "[vk-decode-dbg] memTypes=%u:", mp_.memoryTypeCount);
            for (uint32_t i = 0; i < mp_.memoryTypeCount; ++i) {
                std::fprintf(stderr, " [%u]=0x%x(h%u)", i, mp_.memoryTypes[i].propertyFlags, mp_.memoryTypes[i].heapIndex);
            }
            std::fprintf(stderr, "\n");
        }
        std::fprintf(stderr,
            "[vk-decode] READY on %s (sg=%u, uma=%d, zc=%d, qpool=%d, hetero4d=%d) in %.2fs | dense=%.1f MiB | experts: %d/%d HOT (%d/L, %.1f MiB) + %d HOST (%.1f MiB) + %d PREAD | kv=%d ctx (v_q4=%d)\n",
            dev_name_.c_str(), subgroup_size_, is_uma_ ? 1 : 0, uma_zc_experts ? 1 : 0, uma_quanta_pool_ ? 1 : 0,
            any_hetero_layer ? 1 : 0, dt_s,
            static_cast<double>(dense_pool_.total_allocated) / 1048576.0,
            total_vram_experts_, n_layer_ * kNumExperts, vram_exp_per_layer_,
            static_cast<double>(exp_vram_pool_.total_allocated) / 1048576.0,
            total_host_experts_,
            static_cast<double>(exp_host_pool_.total_allocated) / 1048576.0,
            uma_quanta_pool_ ? (n_layer_ * kNumExperts - total_vram_experts_) : 0,
            max_ctx_, kv_v_q4_ ? 1 : 0);
        std::fflush(stderr);

        ready_ = true;
        state_dirty_ = true;
        if (const char * ep = std::getenv("TARKH_VK_PROF")) {
            const int pv = std::atoi(ep);
            prof_enabled_ = (pv > 0) ? pv : 1;
        } else {
            prof_enabled_ = 0;
        }
        if (prof_enabled_ >= 2) {
            std::fprintf(stderr, "[vk-mem] types=%u:", mp_.memoryTypeCount);
            for (uint32_t i = 0; i < mp_.memoryTypeCount; ++i) {
                std::fprintf(stderr, " [%u:f=0x%x,h=%u]", i, mp_.memoryTypes[i].propertyFlags, mp_.memoryTypes[i].heapIndex);
            }
            std::fprintf(stderr, " | dense_mt=%u exp_mt=%u scratch_mt=%u rb_mt=%u\n",
                dense_pool_.slabs.empty() ? 99u : dense_pool_.slabs[0].mt_idx,
                exp_vram_pool_.slabs.empty() ? 99u : exp_vram_pool_.slabs[0].mt_idx,
                scratch_buf_.mt_idx, readback_buf_.mt_idx);
        }
        return true;
    }

    // Sync CPU prefill/reset state -> GPU persistent buffers (DeltaNet FP16 + conv + PLE + GQA KV[0..pos-1])!
    // Called automatically whenever state_dirty_ == true (after reset_state() or CPU prefill).
    template <typename SsmElemT, typename KvVecT>
    void sync_state_from_cpu(int pos,
                             int ple_hist_pos,
                             const std::vector<float> & ple_conv_hist,
                             const std::vector<std::vector<SsmElemT>> & ssm_state,
                             const std::vector<std::vector<float>> & ssm_conv_state,
                             const std::vector<bool> & is_recr,
                             const std::vector<int> & full_attn_idx,
                             KvVecT & kv_caches) {
        if (!ready_) return;
        const size_t max_upload = std::max<size_t>(
            dn_state_buf_.sz,
            std::max(dn_conv_buf_.sz, static_cast<size_t>(std::max(1, pos)) * 2u * 600u));
        Buf tmp_stage;
        if (!alloc_buf(std::max<size_t>(max_upload, 4ULL * 1024 * 1024), false, false, tmp_stage)) return;

        // 1. Pack 30L DeltaNet states as FP16
        {
            uint16_t * dst = static_cast<uint16_t *>(tmp_stage.map);
            int dn_i = 0;
            for (int l = 0; l < n_layer_; ++l) {
                if (!is_recr[l]) continue;
                const auto & S = ssm_state[l];
                uint16_t * out = dst + static_cast<size_t>(dn_i) * 32u * 128u * 128u;
                if constexpr (sizeof(SsmElemT) == 2) {
                    std::memcpy(out, S.data(), 32u * 128u * 128u * 2u);
                } else {
                    for (size_t i = 0; i < 32u * 128u * 128u; ++i) {
                        out[i] = fp32_to_fp16(static_cast<float>(S[i]));
                    }
                }
                ++dn_i;
            }
            copy_buf_sync(tmp_stage, 0, dn_state_buf_, 0, dn_state_buf_.sz);
        }

        // 2. Pack 30L DeltaNet conv states
        {
            float * dst = static_cast<float *>(tmp_stage.map);
            int dn_i = 0;
            for (int l = 0; l < n_layer_; ++l) {
                if (!is_recr[l]) continue;
                std::memcpy(dst + static_cast<size_t>(dn_i) * 8192u * 3u,
                            ssm_conv_state[l].data(), 8192u * 3u * 4u);
                ++dn_i;
            }
            copy_buf_sync(tmp_stage, 0, dn_conv_buf_, 0, dn_conv_buf_.sz);
        }

        // 3. PLE conv ring
        if (has_ple_ && !ple_conv_hist.empty()) {
            std::memcpy(tmp_stage.map, ple_conv_hist.data(), ple_hist_buf_.sz);
            copy_buf_sync(tmp_stage, 0, ple_hist_buf_, 0, ple_hist_buf_.sz);
        }
        (void)ple_hist_pos;

        // 4. Sync 10L GQA KV cache [0..pos-1] into GPU SOA (exact Q8_0 K + Q8_0/Q4_0 V!)
        if (pos > 0) {
            const int n_sync = std::min(pos, max_ctx_);
            const size_t kv_slots = static_cast<size_t>(max_ctx_) * 2u;
            const size_t kd_per_l = kv_slots * 16u;
            const size_t kq_per_l = kv_slots * 256u;
            const size_t vd_per_l = kv_slots * 16u;
            const size_t sync_slots = static_cast<size_t>(n_sync) * 2u;

            for (int l = 0; l < n_layer_; ++l) {
                const int kvi = full_attn_idx[l];
                if (kvi < 0) continue;
                auto & kv = kv_caches[kvi];
                uint8_t * base = static_cast<uint8_t *>(tmp_stage.map);
                uint16_t * kd_out = reinterpret_cast<uint16_t *>(base);
                uint8_t  * kq_out = base + sync_slots * 16u;
                uint16_t * vd_out = reinterpret_cast<uint16_t *>(kq_out + sync_slots * 256u);
                uint8_t  * vq_out = reinterpret_cast<uint8_t *>(vd_out) + sync_slots * 16u;
                const size_t vq_slot_b = kv_v_q4_ ? 128u : 256u;

                for (int s = 0; s < n_sync; ++s) {
                    for (int hk = 0; hk < 2; ++hk) {
                        const size_t sl = static_cast<size_t>(s) * 2u + hk;
                        const BlockQ8_0 * kb = kv.k_ptr(s, hk);
                        for (int b = 0; b < 8; ++b) {
                            kd_out[sl * 8u + b] = kb[b].d;
                            std::memcpy(kq_out + sl * 256u + b * 32u, kb[b].qs, 32u);
                        }
                        if (kv_v_q4_) {
                            const BlockQ4_0 * vb = kv.v4_ptr(s, hk);
                            for (int b = 0; b < 8; ++b) {
                                vd_out[sl * 8u + b] = vb[b].d;
                                std::memcpy(vq_out + sl * 128u + b * 16u, vb[b].qs, 16u);
                            }
                        } else {
                            const BlockQ8_0 * vb = kv.v_ptr(s, hk);
                            for (int b = 0; b < 8; ++b) {
                                vd_out[sl * 8u + b] = vb[b].d;
                                std::memcpy(vq_out + sl * 256u + b * 32u, vb[b].qs, 32u);
                            }
                        }
                    }
                }
                // Copy 4 contiguous SOA slices into kv_layer_bufs_[kvi] in 1 submit!
                const size_t off_kq = sync_slots * 16u;
                const size_t off_vd = off_kq + sync_slots * 256u;
                const size_t off_vq = off_vd + sync_slots * 16u;
                vkResetFences_(dev_, 1, &fence_);
                vkResetCommandBuffer_(cmd_, 0);
                VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                vkBeginCommandBuffer_(cmd_, &bi);
                VkBufferCopy r0 { 0,      0,                         sync_slots * 16u };
                VkBufferCopy r1 { off_kq, kd_per_l,                  sync_slots * 256u };
                VkBufferCopy r2 { off_vd, kd_per_l + kq_per_l,       sync_slots * 16u };
                VkBufferCopy r3 { off_vq, kd_per_l + kq_per_l + vd_per_l, sync_slots * vq_slot_b };
                vkCmdCopyBuffer_(cmd_, tmp_stage.buf, kv_layer_bufs_[kvi].buf, 1, &r0);
                vkCmdCopyBuffer_(cmd_, tmp_stage.buf, kv_layer_bufs_[kvi].buf, 1, &r1);
                vkCmdCopyBuffer_(cmd_, tmp_stage.buf, kv_layer_bufs_[kvi].buf, 1, &r2);
                vkCmdCopyBuffer_(cmd_, tmp_stage.buf, kv_layer_bufs_[kvi].buf, 1, &r3);
                vkEndCommandBuffer_(cmd_);
                VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
                vkQueueSubmit_(queue_, 1, &si, fence_);
                vkWaitForFences_(dev_, 1, &fence_, VK_TRUE, UINT64_MAX);
            }
        }

        free_buf(tmp_stage);
        state_dirty_ = false;
        pending_commit_n_acc_ = 0;
    }

    // TRUE 1-SUBMIT FULL-40-LAYER FORWARD PASS FOR B = 1..8!
    // Inputs (already looked up on CPU):
    //   - init_res_hc [B * 8192]: token embeddings broadcast across 4 HC streams
    //   - ple_emb     [B * 2048]: PLE n-gram embeddings (nullptr if !has_ple)
    // Outputs (copied back cleanly in the SAME 1-submit command buffer):
    //   - out_res_hc  [B * 8192]: final 4-stream HC residual
    //   - out_hidden  [B * 2048]: final hidden state before lm_head
    //   - out_logits  [B * V]   : full logits (only when compute_logits != false!)
    //   - out_taps    [B * n_taps * 2048]: DFlash-2 taps (only when df2_n_taps_ > 0 && out_taps != nullptr!)
    // Optional debug:
    //   - stop_after_layer >= 0: stop immediately after layer `stop_after_layer` and read back `out_res_hc`!
    struct RunParams {
        int B = 1;
        int pos0 = 0;
        int rope_pos0 = 0;
        int ple_hist_pos0 = 0;
        int moe_k = 6;
        int moe_k_min = 4;
        bool moe_eq4 = true;
        int moe_spec_budget = 14;
        bool spec_read_only = false; // true during DFlash-2/SAM spec verify (no state commit!)
        bool compute_logits = true;
        int stop_after_layer = -1;   // -1 = full 40L + head
    };

    bool run_forward(const RunParams & p,
                     const float * init_res_hc,
                     const float * ple_emb,
                     float * out_res_hc,
                     float * out_hidden,
                     float * out_logits,
                     float * out_taps = nullptr) {
        if (!ready_ || p.B <= 0 || p.B > kMaxB) return false;
        const uint32_t B = static_cast<uint32_t>(p.B);

        const bool tr = (std::getenv("TARKH_VK_TRACE") != nullptr);
        if (tr) std::fprintf(stderr, "[vk-tr] run_forward B=%u pos0=%d stop_l=%d\n", B, p.pos0, p.stop_after_layer);
        // 0. Write tiny upload payload (init_res_hc + optional ple_emb: <= 320 KiB!)
        const size_t res_bytes = static_cast<size_t>(B) * HC_DIM_ * 4u;
        const size_t ple_bytes = static_cast<size_t>(B) * H_ * 4u;
        std::memcpy(upload_buf_.map, init_res_hc, res_bytes);
        if (has_ple_ && ple_emb) {
            std::memcpy(static_cast<uint8_t *>(upload_buf_.map) + res_bytes, ple_emb, ple_bytes);
        }

        const uint64_t sb = scratch_buf_.bda;
        const uint64_t bda_res_hc   = sb + off_res_hc_;
        const uint64_t bda_xn       = sb + off_xn_;
        const uint64_t bda_lo       = sb + off_lo_;
        const uint64_t bda_gate     = sb + off_gate_;
        const uint64_t bda_inj      = sb + off_inj_;
        const uint64_t bda_cur      = sb + off_cur_;
        const uint64_t bda_bout     = sb + off_bout_;
        const uint64_t bda_a8_0     = sb + off_a8_0_;
        const uint64_t bda_sc_0     = sb + off_sc_0_;
        const uint64_t bda_a8_1     = sb + off_a8_1_;
        const uint64_t bda_sc_1     = sb + off_sc_1_;
        const uint64_t bda_a8_2     = sb + off_a8_2_;
        const uint64_t bda_sc_2     = sb + off_sc_2_;
        const uint64_t bda_qkv_raw  = sb + off_qkv_raw_;
        const uint64_t bda_qkv_conv = sb + off_qkv_conv_;
        const uint64_t bda_z_raw    = sb + off_z_raw_;
        const uint64_t bda_ba_raw   = sb + off_ba_raw_;
        const uint64_t bda_beta     = sb + off_beta_;
        const uint64_t bda_g_out    = sb + off_g_out_;
        const uint64_t bda_ssm_y    = sb + off_ssm_y_;
        const uint64_t bda_gqa_k    = sb + off_gqa_k_;
        const uint64_t bda_gqa_v    = sb + off_gqa_v_;
        const uint64_t bda_q_qd     = sb + off_q_qd_;
        const uint64_t bda_q_qq     = sb + off_q_qq_;
        const uint64_t bda_rlog     = sb + off_rlog_;
        const uint64_t bda_act_exp  = sb + off_act_exp_;
        const uint64_t bda_meta     = sb + off_meta_;
        const uint64_t bda_rw       = sb + off_rw_;
        const uint64_t bda_ind      = sb + off_ind_;
        const uint64_t bda_moe_gu   = sb + off_moe_gu_;
        const uint64_t bda_moe_a8   = sb + off_moe_a8_;
        const uint64_t bda_moe_sc   = sb + off_moe_sc_;
        const uint64_t bda_moe_dn   = sb + off_moe_dn_;
        const uint64_t bda_sh_gu    = sb + off_sh_gu_;
        const uint64_t bda_sh_a8    = sb + off_sh_a8_;
        const uint64_t bda_sh_sc    = sb + off_sh_sc_;
        const uint64_t bda_sh_out   = sb + off_sh_out_;
        const uint64_t bda_sh_g     = sb + off_sh_g_;
        const uint64_t bda_ple_emb  = sb + off_ple_emb_;
        const uint64_t bda_ple_key  = sb + off_ple_key_;
        const uint64_t bda_ple_val  = sb + off_ple_val_;
        const uint64_t bda_ple_gat  = sb + off_ple_gat_;
        const uint64_t bda_hidden   = sb + off_hidden_;
        const uint64_t bda_taps     = sb + off_taps_;
        const uint64_t bda_logits   = logits_dev_buf_.bda;

        const uint32_t upd = p.spec_read_only ? 0u : 1u;
        const int last_l = (p.stop_after_layer >= 0 && p.stop_after_layer < n_layer_)
            ? p.stop_after_layer : (n_layer_ - 1);
        const bool run_head = (p.stop_after_layer < 0);

        auto record_state_commit = [&](uint32_t na, uint32_t ple_pos) {
            if (na == 0u) return;
            if (has_ple_) {
                PcPle pc {};
                pc.p0 = ple_spec_buf_.bda;
                pc.p1 = ple_hist_buf_.bda;
                pc.B = na; pc.H = H_; pc.mode = 2u;
                pc.hist_pos = ple_pos;
                pc.kern = ple_kern_; pc.dil = ple_dil_;
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ple_);
                vkCmdPushConstants_(cmd_, pl_ple_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch_(cmd_, 32u, 1u, 1u);
            }
            {
                PcDnConv pc {};
                pc.dn_table = dn_table_bda_;
                pc.B = na; pc.mode = 2u;
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dn_conv_);
                vkCmdPushConstants_(cmd_, pl_dn_conv_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch_(cmd_, 32u, kNumDn, 1u);
            }
            {
                PcDnWy pc {};
                pc.dn_table  = dn_table_bda_;
                pc.state_buf = dn_state_buf_.bda;
                pc.B = na; pc.mode = 1u;
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dn_wy_commit_);
                vkCmdPushConstants_(cmd_, pl_dn_wy_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch_(cmd_, 32u, kNumDn, 1u);
            }
        };

        auto record_quant_a8 = [&](uint64_t x_ptr, uint64_t perm_ptr, uint64_t sign_ptr,
                                   uint32_t rot_in, uint64_t a8_ptr, uint64_t sc_ptr,
                                   uint32_t K, bool pre_silu = false, float pre_scale = 1.0f) {
            PcQuantA8 pc {
                x_ptr, perm_ptr, sign_ptr, a8_ptr, sc_ptr, B, K,
                (perm_ptr ? 2u : 0u) | (sign_ptr ? 4u : 0u) | (rot_in == 256u ? 8u : 0u) | (pre_silu ? 16u : 0u),
                pre_scale
            };
            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_a8_);
            vkCmdPushConstants_(cmd_, pl_quant_a8_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch_(cmd_, B, 1u, 1u);
        };

        auto select_tvq_pipe = [&](qc::tarkh::TvqCode code, uint32_t K, uint32_t max_b_case,
                                   VkPipelineLayout & out_pl, VkPipeline & out_p) {
            const bool is_k256 = (K == 256u);
            const bool is_k512 = (K == 512u);
            switch (code) {
                case qc::tarkh::TvqCode::TVQ2:
                    out_pl = pl_tvq2_;
                    out_p = is_k512 ? ((max_b_case == 1u) ? pipe_tvq2_k512_b1_ : ((max_b_case <= 5u) ? pipe_tvq2_k512_b5_ : pipe_tvq2_k512_b8_))
                                    : ((max_b_case == 1u) ? pipe_tvq2_b1_      : ((max_b_case <= 5u) ? pipe_tvq2_b5_      : pipe_tvq2_));
                    break;
                case qc::tarkh::TvqCode::TVQ2p5:
                    out_pl = pl_tvq2p5_;
                    out_p = is_k256 ? ((max_b_case == 1u) ? pipe_tvq2p5_k256_b1_ : ((max_b_case <= 5u) ? pipe_tvq2p5_k256_b5_ : pipe_tvq2p5_k256_b8_))
                          : is_k512 ? ((max_b_case == 1u) ? pipe_tvq2p5_k512_b1_ : ((max_b_case <= 5u) ? pipe_tvq2p5_k512_b5_ : pipe_tvq2p5_k512_b8_))
                                    : ((max_b_case == 1u) ? pipe_tvq2p5_b1_      : ((max_b_case <= 5u) ? pipe_tvq2p5_b5_      : pipe_tvq2p5_));
                    break;
                case qc::tarkh::TvqCode::TVQ3:
                    out_pl = pl_tvq3_;
                    out_p = is_k256 ? ((max_b_case == 1u) ? pipe_tvq3_k256_b1_ : ((max_b_case <= 5u) ? pipe_tvq3_k256_b5_ : pipe_tvq3_k256_b8_))
                          : is_k512 ? ((max_b_case == 1u) ? pipe_tvq3_k512_b1_ : ((max_b_case <= 5u) ? pipe_tvq3_k512_b5_ : pipe_tvq3_k512_b8_))
                                    : ((max_b_case == 1u) ? pipe_tvq3_b1_      : ((max_b_case <= 5u) ? pipe_tvq3_b5_      : pipe_tvq3_));
                    break;
                case qc::tarkh::TvqCode::TVQ4:
                    out_pl = pl_tvq4_;
                    out_p = is_k256 ? ((max_b_case == 1u) ? pipe_tvq4_k256_b1_ : ((max_b_case <= 5u) ? pipe_tvq4_k256_b5_ : pipe_tvq4_k256_b8_))
                          : is_k512 ? ((max_b_case == 1u) ? pipe_tvq4_k512_b1_ : ((max_b_case <= 5u) ? pipe_tvq4_k512_b5_ : pipe_tvq4_k512_b8_))
                                    : ((max_b_case == 1u) ? pipe_tvq4_b1_      : ((max_b_case <= 5u) ? pipe_tvq4_b5_      : pipe_tvq4_));
                    break;
                case qc::tarkh::TvqCode::STVQ2_4D:
                    out_pl = pl_stvq2_4d_;
                    out_p = is_k256 ? ((max_b_case == 1u) ? pipe_stvq2_4d_k256_b1_ : ((max_b_case <= 5u) ? pipe_stvq2_4d_k256_b5_ : pipe_stvq2_4d_k256_b8_))
                          : is_k512 ? ((max_b_case == 1u) ? pipe_stvq2_4d_k512_b1_ : ((max_b_case <= 5u) ? pipe_stvq2_4d_k512_b5_ : pipe_stvq2_4d_k512_b8_))
                                    : ((max_b_case == 1u) ? pipe_stvq2_4d_b1_      : ((max_b_case <= 5u) ? pipe_stvq2_4d_b5_      : pipe_stvq2_4d_));
                    break;
                case qc::tarkh::TvqCode::STVQ1p75_4D:
                    out_pl = pl_stvq175_4d_;
                    out_p = is_k256 ? ((max_b_case == 1u) ? pipe_stvq175_4d_k256_b1_ : ((max_b_case <= 5u) ? pipe_stvq175_4d_k256_b5_ : pipe_stvq175_4d_k256_b8_))
                          : is_k512 ? ((max_b_case == 1u) ? pipe_stvq175_4d_k512_b1_ : ((max_b_case <= 5u) ? pipe_stvq175_4d_k512_b5_ : pipe_stvq175_4d_k512_b8_))
                                    : ((max_b_case == 1u) ? pipe_stvq175_4d_b1_      : ((max_b_case <= 5u) ? pipe_stvq175_4d_b5_      : pipe_stvq175_4d_));
                    break;
                case qc::tarkh::TvqCode::TVQ1p5_4D:
                    out_pl = pl_tvq15_4d_;
                    out_p = is_k256 ? ((max_b_case == 1u) ? pipe_tvq15_4d_k256_b1_ : ((max_b_case <= 5u) ? pipe_tvq15_4d_k256_b5_ : pipe_tvq15_4d_k256_b8_))
                          : is_k512 ? ((max_b_case == 1u) ? pipe_tvq15_4d_k512_b1_ : ((max_b_case <= 5u) ? pipe_tvq15_4d_k512_b5_ : pipe_tvq15_4d_k512_b8_))
                                    : ((max_b_case == 1u) ? pipe_tvq15_4d_b1_      : ((max_b_case <= 5u) ? pipe_tvq15_4d_b5_      : pipe_tvq15_4d_));
                    break;
                default: // TVQ1p5_2D
                    out_pl = pl_tvq15_2d_;
                    out_p = is_k256 ? ((max_b_case == 1u) ? pipe_tvq15_2d_k256_b1_ : ((max_b_case <= 5u) ? pipe_tvq15_2d_k256_b5_ : pipe_tvq15_2d_k256_b8_))
                          : is_k512 ? ((max_b_case == 1u) ? pipe_tvq15_2d_k512_b1_ : ((max_b_case <= 5u) ? pipe_tvq15_2d_k512_b5_ : pipe_tvq15_2d_k512_b8_))
                                    : ((max_b_case == 1u) ? pipe_tvq15_2d_b1_      : ((max_b_case <= 5u) ? pipe_tvq15_2d_b5_      : pipe_tvq15_2d_));
                    break;
            }
        };

        auto record_tvq_dense = [&](const MatGpu & m, uint64_t a8_ptr, uint64_t sc_ptr, uint64_t y_ptr,
                                    uint32_t y_stride = 0, uint32_t y_col_off = 0) {
            const bool has_k256 = (m.K == 256u) && (m.code != qc::tarkh::TvqCode::TVQ2);
            const bool is_k512  = (m.K == 512u);
            const uint32_t gx = has_k256 ? ((m.N + 63u) / 64u)
                              : is_k512  ? ((m.N + 31u) / 32u)
                                         : ((m.N + 15u) / 16u);
            VkPipelineLayout pl = VK_NULL_HANDLE;
            VkPipeline p = VK_NULL_HANDLE;
            select_tvq_pipe(m.code, m.K, B, pl, p);
            PcTvq2 pc { m.w_bda, m.cb_bda, m.sr_bda, a8_ptr, sc_ptr, y_ptr, 0,
                        m.N, m.K, B, 0u, y_stride, y_col_off, m.unit };
            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
            vkCmdPushConstants_(cmd_, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch_(cmd_, gx, 1u, 1u);
        };

        auto record_exact = [&](const MatGpu & m, uint64_t x_ptr, uint64_t y_ptr,
                                uint32_t y_stride = 0, uint32_t y_col_off = 0,
                                uint32_t act_mode = 0, float out_scale = 1.0f,
                                uint64_t sx_ptr = 0) {
            const uint32_t emode = m.exact_is_f32 ? 1u : (sx_ptr ? 2u : 0u);
            VkPipeline p = (B == 1u) ? pipe_exact_b1_ : ((B <= 5u) ? pipe_exact_b5_ : pipe_exact_);
            PcExact pc { m.w_bda, m.cb_bda, x_ptr, sx_ptr, y_ptr,
                         m.N, m.K, B, emode,
                         y_stride, y_col_off, act_mode, out_scale };
            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
            vkCmdPushConstants_(cmd_, pl_exact_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch_(cmd_, m.N, 1u, 1u);
        };

        auto record_hc_mix = [&](uint64_t norm_bda, const MatGpu & m_down, const MatGpu * m_inj,
                                 const MatGpu & m_up, uint64_t out_cur_bda, bool do_pre_combine,
                                 bool do_pre_tap, int pre_tap_slot) {
            // Stage 1: optional hc_combine + 4-stream RMSNorm -> xn[B, 8192]
            {
                PcHc pc { bda_res_hc, norm_bda, bda_xn, bda_bout, bda_inj,
                          B, H_, 0u, do_pre_combine ? 1u : 0u, 0u, 0u, rms_eps_ };
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_hc_);
                vkCmdPushConstants_(cmd_, pl_hc_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch_(cmd_, B * 4u, 1u, 1u);
            }
            cmd_barrier();

            // Stage 2: quantize xn (rotated for TVQ m_down AND plain A8 for exact_i8 DP4A m_inj/m_down) CONCURRENTLY!
            const bool need_plain_xn = (m_down.is_exact && !m_down.exact_is_f32) ||
                                       (m_inj && m_inj->valid && m_inj->is_exact && !m_inj->exact_is_f32);
            if (!m_down.is_exact) {
                record_quant_a8(bda_xn, m_down.perm_bda, m_down.sign_bda, m_down.rot_in, bda_a8_0, bda_sc_0, m_down.K);
            }
            if (need_plain_xn) {
                record_quant_a8(bda_xn, 0, 0, 1u, bda_a8_1, bda_sc_1, HC_DIM_);
            }
            cmd_barrier();

            if (m_down.is_exact) {
                record_exact(m_down, m_down.exact_is_f32 ? bda_xn : bda_a8_1, bda_lo, 0, 0, 1u /*silu*/, 0.25f,
                             m_down.exact_is_f32 ? 0 : bda_sc_1);
            } else {
                record_tvq_dense(m_down, bda_a8_0, bda_sc_0, bda_lo);
            }
            if (m_inj && m_inj->valid) {
                record_exact(*m_inj, m_inj->exact_is_f32 ? bda_xn : bda_a8_1, bda_inj, 0, 0, 0u, 0.25f,
                             m_inj->exact_is_f32 ? 0 : bda_sc_1);
            }
            cmd_barrier();

            // Stage 3: m_up (if TVQ: fused zero-barrier silu(lo*0.25)+perm+sign+fwht+A8; if exact_i8: plain A8 -> DP4A)
            if (m_up.is_exact) {
                if (!m_up.exact_is_f32) {
                    record_quant_a8(bda_lo, 0, 0, 1u, bda_a8_0, bda_sc_0, m_up.K);
                    cmd_barrier();
                    record_exact(m_up, bda_a8_0, bda_gate, 0, 0, 0u, 1.0f, bda_sc_0);
                } else {
                    record_exact(m_up, bda_lo, bda_gate);
                }
                cmd_barrier();
            } else {
                record_quant_a8(bda_lo, m_up.perm_bda, m_up.sign_bda, m_up.rot_in, bda_a8_0, bda_sc_0, m_up.K,
                                /*pre_silu=*/true, /*pre_scale=*/0.25f);
                cmd_barrier();
                record_tvq_dense(m_up, bda_a8_0, bda_sc_0, bda_gate);
                cmd_barrier();
            }

            // Stage 4: gate_mix -> out_cur_bda (+ optional block-input DF2 tap)
            {
                PcHc pc { bda_res_hc, bda_gate, out_cur_bda, bda_taps, bda_xn,
                          B, H_, 1u, do_pre_tap ? 2u : 0u,
                          static_cast<uint32_t>(df2_n_taps_ * H_),
                          static_cast<uint32_t>(std::max(0, pre_tap_slot) * H_), rms_eps_ };
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_hc_);
                vkCmdPushConstants_(cmd_, pl_hc_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch_(cmd_, B * 8u, 1u, 1u);
            }
            cmd_barrier();
        };

        auto record_flush_comb2 = [&](int layer_done, bool & pending_comb2, uint64_t ckpt_bda = 0u) {
            if (!pending_comb2) return;
            const int lslot = (layer_done >= 0 && df2_n_taps_ > 0 && !df2_tap_block_input_) ? df2_tap_slot_[layer_done] : -1;
            PcHc pc { bda_res_hc, bda_bout, bda_taps, bda_inj, ckpt_bda,
                      B, H_, 2u, 1u | ((lslot >= 0) ? 2u : 0u) | (ckpt_bda ? 4u : 0u),
                      static_cast<uint32_t>(df2_n_taps_ * H_),
                      static_cast<uint32_t>(std::max(0, lslot) * H_), rms_eps_ };
            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_hc_);
            vkCmdPushConstants_(cmd_, pl_hc_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch_(cmd_, B * 8u, 1u, 1u);
            cmd_barrier();
            pending_comb2 = false;
        };

        // 3. Single-Layer Recorder (shared by 1-submit 40L path AND chunked UMA VkQuantaPool path!)
        //    When skip_dense==true (Mid-Layer MoE-Only Resume on c_end miss), skips 100% of PLE/Attn/HC/Router/Shared
        //    and reuses intact scratch_buf_ (bda_a8_0, bda_sc_0, bda_rlog, bda_sh_out, bda_sh_g, bda_inj)!
        const size_t ckpt_stride_all = static_cast<size_t>(kMaxB) * HC_DIM_ * 4u;
        auto record_layer = [&](int l, uint32_t eff_upd, uint64_t bda_ple_nrm, bool check_uma_miss, bool & pending_comb2,
                                bool skip_dense = false, bool save_post_attn_ckpt = false) {
            const auto & lg = layers_gpu_[l];

            if (!skip_dense) {
            // Layer-1 PLE block
            if (lg.is_ple && has_ple_) {
                if (pending_comb2) {
                    // Flush prior layer's post-MoE hc_combine BEFORE PLE reads res_hc!
                    record_flush_comb2(l - 1, pending_comb2);
                }
                const bool share_ple = (lg.ple_key.orig_perm_ptr == lg.ple_val.orig_perm_ptr &&
                                        lg.ple_key.orig_sign_ptr == lg.ple_val.orig_sign_ptr &&
                                        lg.ple_key.rot_in == lg.ple_val.rot_in);
                record_quant_a8(bda_ple_emb, lg.ple_key.perm_bda, lg.ple_key.sign_bda, lg.ple_key.rot_in, bda_a8_0, bda_sc_0, H_);
                if (!share_ple) {
                    record_quant_a8(bda_ple_emb, lg.ple_val.perm_bda, lg.ple_val.sign_bda, lg.ple_val.rot_in, bda_a8_1, bda_sc_1, H_);
                }
                cmd_barrier();
                record_tvq_dense(lg.ple_key, bda_a8_0, bda_sc_0, bda_ple_key);
                record_tvq_dense(lg.ple_val, share_ple ? bda_a8_0 : bda_a8_1, share_ple ? bda_sc_0 : bda_sc_1, bda_ple_val);
                cmd_barrier();
                {
                    PcPle pc { bda_ple_key, bda_ple_val, bda_res_hc, bda_ple_gat, bda_ple_nrm,
                               lg.ple_wk, lg.ple_wq, lg.ple_wc,
                               B, H_, 0u, static_cast<uint32_t>(p.ple_hist_pos0),
                               ple_kern_, ple_dil_, eff_upd, rms_eps_ };
                    vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ple_);
                    vkCmdPushConstants_(cmd_, pl_ple_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch_(cmd_, B * 4u, 1u, 1u);
                }
                cmd_barrier();
                {
                    PcPle pc { bda_res_hc, bda_ple_gat, bda_ple_nrm, ple_hist_buf_.bda, lg.ple_wconv,
                               0, 0, 0,
                               B, H_, 1u, static_cast<uint32_t>(p.ple_hist_pos0),
                               ple_kern_, ple_dil_, eff_upd, rms_eps_ };
                    vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ple_);
                    vkCmdPushConstants_(cmd_, pl_ple_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch_(cmd_, 32u, 1u, 1u);
                }
                cmd_barrier();
            }

            // If previous layer needs a post-MoE DF2 tap, flush combine+tap cleanly before this layer's attn HC!
            if (pending_comb2 && l > 0 && df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[l - 1] >= 0) {
                record_flush_comb2(l - 1, pending_comb2);
            }

            // Attn HC pre-mix (fuses previous layer's post-MoE hc_combine when pending_comb2!)
            const bool want_pre_tap = (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[l] >= 0);
            record_hc_mix(lg.hc_attn_norm, lg.hc_attn_down, &lg.hc_attn_inj, lg.hc_attn_up,
                          bda_cur, pending_comb2, want_pre_tap, want_pre_tap ? df2_tap_slot_[l] : -1);
            pending_comb2 = false;

            // Token Mixer: DeltaNet OR Full GQA
            if (lg.is_recr) {
                const bool share_z = (lg.dn_qkv.orig_perm_ptr == lg.dn_z.orig_perm_ptr &&
                                      lg.dn_qkv.orig_sign_ptr == lg.dn_z.orig_sign_ptr &&
                                      lg.dn_qkv.rot_in == lg.dn_z.rot_in);
                // Quantize cur (rotated for qkv/z AND plain A8 for exact_i8 DP4A b/a) CONCURRENTLY!
                record_quant_a8(bda_cur, lg.dn_qkv.perm_bda, lg.dn_qkv.sign_bda, lg.dn_qkv.rot_in, bda_a8_0, bda_sc_0, H_);
                if (!share_z) {
                    record_quant_a8(bda_cur, lg.dn_z.perm_bda, lg.dn_z.sign_bda, lg.dn_z.rot_in, bda_a8_1, bda_sc_1, H_);
                }
                const bool ba_dp4a = (!lg.dn_b.exact_is_f32 || !lg.dn_a.exact_is_f32);
                if (ba_dp4a) {
                    record_quant_a8(bda_cur, 0, 0, 1u, bda_a8_2, bda_sc_2, H_);
                }
                cmd_barrier();

                // in_proj_qkv + in_proj_z + in_proj_b + in_proj_a ALL CONCURRENTLY!
                record_tvq_dense(lg.dn_qkv, bda_a8_0, bda_sc_0, bda_qkv_raw);
                record_tvq_dense(lg.dn_z, share_z ? bda_a8_0 : bda_a8_1, share_z ? bda_sc_0 : bda_sc_1, bda_z_raw);
                record_exact(lg.dn_b, lg.dn_b.exact_is_f32 ? bda_cur : bda_a8_2, bda_ba_raw, 64u, 0u, 0u, 1.0f,
                             lg.dn_b.exact_is_f32 ? 0 : bda_sc_2);
                record_exact(lg.dn_a, lg.dn_a.exact_is_f32 ? bda_cur : bda_a8_2, bda_ba_raw, 64u, 32u, 0u, 1.0f,
                             lg.dn_a.exact_is_f32 ? 0 : bda_sc_2);
                cmd_barrier();

                // FUSED Causal Conv1D + SiLU + Per-Head L2-Norm(Q,K) + beta/g (-30 dispatches & -30 barriers!)
                {
                    PcDnConv pc { dn_table_bda_, bda_qkv_raw, bda_qkv_conv, bda_ba_raw, bda_beta, bda_g_out,
                                  static_cast<uint32_t>(lg.dn_idx), B, 0u, eff_upd, rms_eps_, 0u };
                    vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dn_conv_);
                    vkCmdPushConstants_(cmd_, pl_dn_conv_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch_(cmd_, 32u, 1u, 1u);
                }
                cmd_barrier();

                // 32-Head DeltaNet Chunk-WY FP16 State Recurrence + RMSNorm + sigmoid(z) (WG=256 Sprint-3C!)
                {
                    VkPipeline dn_p = pipe_dn_wy_;
                    if (B == 1u && eff_upd == 1u)      dn_p = pipe_dn_wy_b1_u1_;
                    else if (B == 1u && eff_upd == 0u) dn_p = pipe_dn_wy_b1_u0_;
                    else if (B == 5u && eff_upd == 0u) dn_p = pipe_dn_wy_b5_u0_;
                    else if (B == 6u && eff_upd == 0u) dn_p = pipe_dn_wy_b6_u0_;
                    PcDnWy pc { dn_table_bda_, bda_qkv_conv, bda_z_raw, bda_beta, bda_g_out,
                                dn_state_buf_.bda, bda_ssm_y,
                                static_cast<uint32_t>(lg.dn_idx), B, 0u, eff_upd, rms_eps_ };
                    vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, dn_p);
                    vkCmdPushConstants_(cmd_, pl_dn_wy_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch_(cmd_, 32u, 1u, 1u);
                }
                cmd_barrier();

                // Quantize ssm_y (4096) -> out_proj [2048, 4096] -> bda_bout
                record_quant_a8(bda_ssm_y, lg.dn_out.perm_bda, lg.dn_out.sign_bda, lg.dn_out.rot_in, bda_a8_0, bda_sc_0, lg.dn_out.K);
                cmd_barrier();
                record_tvq_dense(lg.dn_out, bda_a8_0, bda_sc_0, bda_bout);
                cmd_barrier();
            } else {
                // Full GQA Attention (10 layers)
                const bool share_k = (lg.gqa_q.orig_perm_ptr == lg.gqa_k.orig_perm_ptr &&
                                      lg.gqa_q.orig_sign_ptr == lg.gqa_k.orig_sign_ptr);
                const bool share_v = (lg.gqa_q.orig_perm_ptr == lg.gqa_v.orig_perm_ptr &&
                                      lg.gqa_q.orig_sign_ptr == lg.gqa_v.orig_sign_ptr);
                record_quant_a8(bda_cur, lg.gqa_q.perm_bda, lg.gqa_q.sign_bda, lg.gqa_q.rot_in, bda_a8_0, bda_sc_0, H_);
                if (!share_k) record_quant_a8(bda_cur, lg.gqa_k.perm_bda, lg.gqa_k.sign_bda, lg.gqa_k.rot_in, bda_a8_1, bda_sc_1, H_);
                if (!share_v) record_quant_a8(bda_cur, lg.gqa_v.perm_bda, lg.gqa_v.sign_bda, lg.gqa_v.rot_in, bda_a8_2, bda_sc_2, H_);
                cmd_barrier();

                // Q + K + V CONCURRENTLY!
                record_tvq_dense(lg.gqa_q, bda_a8_0, bda_sc_0, bda_qkv_raw);
                record_tvq_dense(lg.gqa_k, share_k ? bda_a8_0 : bda_a8_1, share_k ? bda_sc_0 : bda_sc_1, bda_gqa_k);
                record_tvq_dense(lg.gqa_v, share_v ? bda_a8_0 : bda_a8_2, share_v ? bda_sc_0 : bda_sc_2, bda_gqa_v);
                cmd_barrier();

                // Q/K RMSNorm + Partial RoPE + Q8_0 K / (Q8_0 or Q4_0) V Cache Write + Q8_0 Q Prep
                {
                    PcGqaPrep pc { gqa_table_bda_, rope_inv_bda_, bda_qkv_raw, bda_gqa_k, bda_gqa_v,
                                   bda_q_qd, bda_q_qq,
                                   static_cast<uint32_t>(lg.kv_idx), B,
                                   static_cast<uint32_t>(p.pos0), static_cast<uint32_t>(p.rope_pos0),
                                   kv_v_q4_ ? 1u : 0u, rms_eps_ };
                    vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gqa_prep_);
                    vkCmdPushConstants_(cmd_, pl_gqa_prep_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch_(cmd_, B * 18u, 1u, 1u);
                }
                cmd_barrier();

                // DP4A Flash-Decoding + sigmoid(gate) -> bda_ssm_y [B, 4096]
                {
                    PcGqaAttn pc { gqa_table_bda_, bda_qkv_raw, bda_q_qd, bda_q_qq, bda_ssm_y,
                                   static_cast<uint32_t>(lg.kv_idx), B,
                                   static_cast<uint32_t>(p.pos0), kv_v_q4_ ? 1u : 0u };
                    vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gqa_attn_);
                    vkCmdPushConstants_(cmd_, pl_gqa_attn_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch_(cmd_, B * 16u, 1u, 1u);
                }
                cmd_barrier();

                // Quantize attn_out (4096) -> o_proj [2048, 4096] -> bda_bout
                record_quant_a8(bda_ssm_y, lg.gqa_o.perm_bda, lg.gqa_o.sign_bda, lg.gqa_o.rot_in, bda_a8_0, bda_sc_0, lg.gqa_o.K);
                cmd_barrier();
                record_tvq_dense(lg.gqa_o, bda_a8_0, bda_sc_0, bda_bout);
                cmd_barrier();
            }

            // MoE HC pre-mix (fuses post-Attn hc_combine!)
            record_hc_mix(lg.hc_ffn_norm, lg.hc_ffn_down, &lg.hc_ffn_inj, lg.hc_ffn_up,
                          bda_cur, /*do_pre_combine=*/true, false, -1);

            // MoE Stage 1: Quantize cur (routed + shared + plain A8 for DP4A Router) + Shared Gate Scalar CONCURRENTLY!
            const bool share_sh_exp = (lg.has_shexp &&
                                       lg.sh_gate.orig_perm_ptr == lg.orig_exp_gu_perm &&
                                       lg.sh_gate.orig_sign_ptr == lg.orig_exp_gu_sign &&
                                       lg.sh_gate.rot_in == lg.exp_gu_rot);
            const bool share_sh_up  = (lg.has_shexp &&
                                       lg.sh_up.orig_perm_ptr == lg.sh_gate.orig_perm_ptr &&
                                       lg.sh_up.orig_sign_ptr == lg.sh_gate.orig_sign_ptr &&
                                       lg.sh_up.rot_in == lg.sh_gate.rot_in);
            record_quant_a8(bda_cur, lg.exp_gu_perm, lg.exp_gu_sign, lg.exp_gu_rot, bda_a8_0, bda_sc_0, H_);
            if (lg.has_shexp && !share_sh_exp) {
                record_quant_a8(bda_cur, lg.sh_gate.perm_bda, lg.sh_gate.sign_bda, lg.sh_gate.rot_in, bda_a8_1, bda_sc_1, H_);
            }
            if (lg.has_shexp && !share_sh_up) {
                record_quant_a8(bda_cur, lg.sh_up.perm_bda, lg.sh_up.sign_bda, lg.sh_up.rot_in, bda_a8_2, bda_sc_2, H_);
            } else if (!lg.router.exact_is_f32) {
                // Reuse a8_2 slot for plain A8 router input (0-ULP match with CPU exact_i8 router!)
                record_quant_a8(bda_cur, 0, 0, 1u, bda_a8_2, bda_sc_2, H_);
            }
            if (lg.has_shexp && lg.sh_gate_inp.valid) {
                record_exact(lg.sh_gate_inp, bda_cur, bda_sh_g, 1u, 0u, 2u /*sigmoid*/, 1.0f);
            }
            cmd_barrier();

            // MoE Stage 2: Exact DP4A Router [256, 2048] CONCURRENT with Shared Expert gate & up!
            const bool rtr_dp4a = (!lg.router.exact_is_f32 && (!lg.has_shexp || share_sh_up));
            record_exact(lg.router, rtr_dp4a ? bda_a8_2 : bda_cur, bda_rlog, 0, 0, 0u, 1.0f,
                         rtr_dp4a ? bda_sc_2 : 0);
            if (lg.has_shexp) {
                const uint64_t sh_g_a8 = share_sh_exp ? bda_a8_0 : bda_a8_1;
                const uint64_t sh_g_sc = share_sh_exp ? bda_sc_0 : bda_sc_1;
                const uint64_t sh_u_a8 = share_sh_up ? sh_g_a8 : bda_a8_2;
                const uint64_t sh_u_sc = share_sh_up ? sh_g_sc : bda_sc_2;
                record_tvq_dense(lg.sh_gate, sh_g_a8, sh_g_sc, bda_sh_gu, 1024u, 0u);
                record_tvq_dense(lg.sh_up,   sh_u_a8, sh_u_sc, bda_sh_gu, 1024u, 512u);
            }
            if (save_post_attn_ckpt) {
                // Save post-Attn res_hc (32 KiB, <0.002 ms) so if this c_end layer misses, replay skips 100% of dense work!
                cmd_barrier_compute_to_transfer();
                VkBufferCopy cpa { off_res_hc_, static_cast<VkDeviceSize>(n_layer_) * ckpt_stride_all, res_bytes };
                vkCmdCopyBuffer_(cmd_, scratch_buf_.buf, chunk_res_hc_buf_.buf, 1, &cpa);
                cmd_barrier_transfer_to_compute();
            } else {
                cmd_barrier();
            }
            } // end if (!skip_dense)

            // MoE Stage 3: Router Top-K + Eq.4 + 0-Barrier Budget-14 + Multi/Single x Tier Indirect CONCURRENT with Shared SwiGLU+A8!
            {
                const uint32_t eff_bud = (p.spec_read_only && B >= 2u && p.moe_spec_budget > 0)
                    ? static_cast<uint32_t>(p.moe_spec_budget) : 0u;
                const bool emit_bkt = (B > 1u) || lg.exp_hetero;
                const uint32_t rflags = (p.moe_eq4 ? 1u : 0u) | (norm_topk_prob_ ? 2u : 0u) |
                                        (emit_bkt ? 4u : 0u) | (check_uma_miss ? 8u : 0u) |
                                        (lg.exp_hetero ? 16u : 0u);
                const uint32_t wg_gu = (2u * MI_ + 15u) / 16u; // 64 (uniform across TVQ2 & all 4D-VQ!)
                const uint32_t wg_dn = (H_ + 31u) / 32u;       // 64 (K=512 R=2 32 rows/WG across TVQ2 & all 4D-VQ!)
                PcRouterTopk pc {
                    bda_rlog, bda_act_exp, bda_meta, bda_rw, bda_ind, exp_hit_buf_.bda,
                    (check_uma_miss || lg.exp_hetero) ? exp_table_buf_.bda : 0ull,
                    check_uma_miss ? miss_buf_.bda : 0ull,
                    B, static_cast<uint32_t>(p.moe_k), static_cast<uint32_t>(K_train_),
                    eff_bud, rflags, static_cast<uint32_t>(std::max(3, p.moe_k_min)),
                    wg_gu | (wg_dn << 16u), static_cast<uint32_t>(l * kNumExperts),
                    lg.exp_tier_codes_packed
                };
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_router_topk_);
                vkCmdPushConstants_(cmd_, pl_router_topk_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch_(cmd_, 1u, 1u, 1u);
            }
            if (lg.has_shexp && !skip_dense) {
                PcSwiglu pc {
                    bda_sh_gu, 0, lg.sh_down.perm_bda, lg.sh_down.sign_bda, bda_sh_a8, bda_sh_sc, B,
                    (lg.sh_down.perm_bda ? 2u : 0u) | (lg.sh_down.sign_bda ? 4u : 0u) | (lg.sh_down.rot_in == 256u ? 8u : 0u)
                };
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_swiglu_);
                vkCmdPushConstants_(cmd_, pl_swiglu_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch_(cmd_, B, 1u, 1u);
            }
            cmd_barrier_with_indirect();

            auto dispatch_moe_stage = [&](bool is_down, uint64_t a8_in, uint64_t sc_in, uint64_t y_out) {
                const uint32_t N_out = is_down ? H_ : (2u * MI_);
                const uint32_t K_in  = is_down ? MI_ : H_;
                const uint32_t mode  = is_down ? 2u : 1u;
                const uint32_t lbase = static_cast<uint32_t>(l * kNumExperts);
                if (!lg.exp_hetero) {
                    const auto code = static_cast<qc::tarkh::TvqCode>(lg.exp_tier_code[0]);
                    if (B == 1u) {
                        VkPipelineLayout pl = VK_NULL_HANDLE; VkPipeline pipe = VK_NULL_HANDLE;
                        select_tvq_pipe(code, K_in, 1u, pl, pipe);
                        PcTvq2 pc { exp_table_buf_.bda, bda_act_exp, bda_meta, a8_in, sc_in, y_out, bda_rw,
                                    N_out, K_in, lbase, mode, 0u, 0u, 1.0f };
                        vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        vkCmdPushConstants_(cmd_, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                        vkCmdDispatchIndirect_(cmd_, scratch_buf_.buf, off_ind_ + (is_down ? 16u : 0u));
                    } else {
                        // Bucket 0 (m_tok > 1): lean MAX_B=5/8; Bucket 1 (m_tok == 1, ~79% of experts!): ultra-lean MAX_B=1!
                        VkPipelineLayout pl_m = VK_NULL_HANDLE, pl_s = VK_NULL_HANDLE;
                        VkPipeline pipe_m = VK_NULL_HANDLE, pipe_s = VK_NULL_HANDLE;
                        select_tvq_pipe(code, K_in, B, pl_m, pipe_m);
                        select_tvq_pipe(code, K_in, 1u, pl_s, pipe_s);
                        PcTvq2 pc_m { exp_table_buf_.bda, bda_act_exp, bda_meta, a8_in, sc_in, y_out, bda_rw,
                                      N_out, K_in, lbase, mode, 0u, 704u, 1.0f };
                        vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_m);
                        vkCmdPushConstants_(cmd_, pl_m, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_m), &pc_m);
                        vkCmdDispatchIndirect_(cmd_, scratch_buf_.buf, off_ind_ + (is_down ? 112u : 48u));

                        PcTvq2 pc_s { exp_table_buf_.bda, bda_act_exp, bda_meta, a8_in, sc_in, y_out, bda_rw,
                                      N_out, K_in, lbase, mode, 0u, 768u, 1.0f };
                        vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_s);
                        vkCmdPushConstants_(cmd_, pl_s, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s), &pc_s);
                        vkCmdDispatchIndirect_(cmd_, scratch_buf_.buf, off_ind_ + (is_down ? 128u : 64u));
                    }
                } else {
                    // Heterogeneous Multi-Tier MoE (S/M/L/XL): ALL active tiers dispatched CONCURRENTLY (0 barrier between tiers!)
                    static constexpr uint32_t kMetaM[3]  = { 704u,  832u,  960u };
                    static constexpr uint32_t kMetaS[3]  = { 768u,  896u, 1024u };
                    static constexpr uint32_t kIndMGu[3] = {  48u,   80u,  176u };
                    static constexpr uint32_t kIndSGu[3] = {  64u,   96u,  192u };
                    static constexpr uint32_t kIndMDn[3] = { 112u,  144u,  208u };
                    static constexpr uint32_t kIndSDn[3] = { 128u,  160u,  224u };
                    for (uint32_t ti = 0u; ti < lg.exp_tier_count; ++ti) {
                        const auto code = static_cast<qc::tarkh::TvqCode>(lg.exp_tier_code[ti]);
                        if (B > 1u) {
                            VkPipelineLayout pl_m = VK_NULL_HANDLE; VkPipeline pipe_m = VK_NULL_HANDLE;
                            select_tvq_pipe(code, K_in, B, pl_m, pipe_m);
                            PcTvq2 pc_m { exp_table_buf_.bda, bda_act_exp, bda_meta, a8_in, sc_in, y_out, bda_rw,
                                          N_out, K_in, lbase, mode, 0u, kMetaM[ti], 1.0f };
                            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_m);
                            vkCmdPushConstants_(cmd_, pl_m, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_m), &pc_m);
                            vkCmdDispatchIndirect_(cmd_, scratch_buf_.buf, off_ind_ + (is_down ? kIndMDn[ti] : kIndMGu[ti]));
                        }
                        VkPipelineLayout pl_s = VK_NULL_HANDLE; VkPipeline pipe_s = VK_NULL_HANDLE;
                        select_tvq_pipe(code, K_in, 1u, pl_s, pipe_s);
                        PcTvq2 pc_s { exp_table_buf_.bda, bda_act_exp, bda_meta, a8_in, sc_in, y_out, bda_rw,
                                      N_out, K_in, lbase, mode, 0u, kMetaS[ti], 1.0f };
                        vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_s);
                        vkCmdPushConstants_(cmd_, pl_s, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_s), &pc_s);
                        vkCmdDispatchIndirect_(cmd_, scratch_buf_.buf, off_ind_ + (is_down ? kIndSDn[ti] : kIndSGu[ti]));
                    }
                }
            };

            // MoE Stage 4: INDIRECT Routed gate_up (Concurrent Multi/Single & Multi-Tier 4D-VQ!) || Shared Expert down!
            dispatch_moe_stage(/*is_down=*/false, bda_a8_0, bda_sc_0, bda_moe_gu);
            if (lg.has_shexp && !skip_dense) {
                record_tvq_dense(lg.sh_down, bda_sh_a8, bda_sh_sc, bda_sh_out);
            }
            cmd_barrier();

            // MoE Stage 5: INDIRECT Routed SwiGLU+Perm+Sign+FWHT+A8
            {
                PcSwiglu pc {
                    bda_moe_gu, bda_meta, lg.exp_dn_perm, lg.exp_dn_sign, bda_moe_a8, bda_moe_sc, 0u /*indirect*/,
                    (lg.exp_dn_perm ? 2u : 0u) | (lg.exp_dn_sign ? 4u : 0u) | (lg.exp_dn_rot == 256u ? 8u : 0u)
                };
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_swiglu_);
                vkCmdPushConstants_(cmd_, pl_swiglu_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatchIndirect_(cmd_, scratch_buf_.buf, off_ind_ + 32u);
            }
            cmd_barrier();

            // MoE Stage 6: INDIRECT Routed down_proj (Zero-loop K=512 R=2 32 rows/WG + Concurrent Multi/Single & Multi-Tier!)
            dispatch_moe_stage(/*is_down=*/true, bda_moe_a8, bda_moe_sc, bda_moe_dn);
            cmd_barrier();

            // MoE Stage 6: Deterministic Top-K Order Reduce + Shared Expert Combine -> bda_bout
            {
                PcMoeRed pc { bda_moe_dn, bda_meta, bda_sh_out, bda_sh_g, bda_bout,
                              B, H_, lg.has_shexp ? 1u : 0u };
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_moe_red_);
                vkCmdPushConstants_(cmd_, pl_moe_red_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch_(cmd_, B * 8u, 1u, 1u);
            }
            cmd_barrier();

            pending_comb2 = true;
        };

        auto record_head_and_readback = [&](size_t & rb_off_res, size_t & rb_off_hid, size_t & rb_off_tap, size_t & rb_off_log,
                                            size_t & hid_bytes, size_t & tap_bytes, size_t & log_bytes) {
            if (run_head) {
                if (has_hc_head_) {
                    record_hc_mix(hc_head_norm_bda_, hc_head_down_, nullptr, hc_head_up_,
                                  bda_hidden, /*do_pre_combine=*/false, false, -1);
                }
                if (p.compute_logits) {
                    record_quant_a8(bda_hidden, lm_head_perm_bda_, lm_head_sign_bda_, lm_head_rot_,
                                    bda_a8_0, bda_sc_0, lm_head_K_);
                    cmd_barrier();
                    // Dispatch ALL chunks of LM Head (TVQ2/2p5/3/4 or 4D-VQ) CONCURRENTLY (compile-time -DMAX_B={1,5,8}!)
                    {
                        VkPipelineLayout pl_lm = VK_NULL_HANDLE; VkPipeline p_lm = VK_NULL_HANDLE;
                        select_tvq_pipe(lm_head_code_, lm_head_K_, B, pl_lm, p_lm);
                        for (int ch = 0; ch < lm_n_chunks_; ++ch) {
                            PcTvq2 pc {
                                lm_chunk_[ch].w_bda, lm_head_cb_bda_, lm_chunk_[ch].sr_bda,
                                bda_a8_0, bda_sc_0, bda_logits, 0,
                                lm_chunk_[ch].N, lm_head_K_, B, 0u,
                                lm_head_N_, lm_chunk_[ch].row_off, lm_head_unit_
                            };
                            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p_lm);
                            vkCmdPushConstants_(cmd_, pl_lm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                            vkCmdDispatch_(cmd_, (lm_chunk_[ch].N + 15u) / 16u, 1u, 1u);
                        }
                    }
                    cmd_barrier();
                }
            }

            // Copy outputs -> HOST_CACHED readback buffer in the EXACT SAME command buffer!
            cmd_barrier_compute_to_transfer();
            hid_bytes = static_cast<size_t>(B) * H_ * 4u;
            tap_bytes = (df2_n_taps_ > 0 && out_taps) ? (static_cast<size_t>(B) * df2_n_taps_ * H_ * 4u) : 0u;
            log_bytes = (run_head && p.compute_logits && out_logits) ? (static_cast<size_t>(B) * lm_head_N_ * 4u) : 0u;

            rb_off_res = 0u;
            rb_off_hid = res_bytes;
            rb_off_tap = rb_off_hid + hid_bytes;
            rb_off_log = ((rb_off_tap + tap_bytes + 63u) / 64u) * 64u;

            if (out_res_hc) {
                VkBufferCopy c { off_res_hc_, rb_off_res, res_bytes };
                vkCmdCopyBuffer_(cmd_, scratch_buf_.buf, readback_buf_.buf, 1, &c);
            }
            if (run_head && out_hidden) {
                VkBufferCopy c { off_hidden_, rb_off_hid, hid_bytes };
                vkCmdCopyBuffer_(cmd_, scratch_buf_.buf, readback_buf_.buf, 1, &c);
            }
            if (tap_bytes > 0) {
                VkBufferCopy c { off_taps_, rb_off_tap, tap_bytes };
                vkCmdCopyBuffer_(cmd_, scratch_buf_.buf, readback_buf_.buf, 1, &c);
            }
            if (log_bytes > 0) {
                VkBufferCopy c { 0, rb_off_log, log_bytes };
                vkCmdCopyBuffer_(cmd_, logits_dev_buf_.buf, readback_buf_.buf, 1, &c);
            }
        };

        auto submit_and_wait = [&](bool profile_gpu) -> bool {
            if (vkEndCommandBuffer_(cmd_) != VK_SUCCESS) return false;
            const auto t0_sub = profile_gpu ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
            VkResult sr = vkQueueSubmit_(queue_, 1, &si, fence_);
            if (sr != VK_SUCCESS) return false;
            VkResult wr = vkWaitForFences_(dev_, 1, &fence_, VK_TRUE, 5000000000ULL);
            if (wr != VK_SUCCESS) {
                std::fprintf(stderr, "[vk-decode] ERROR: GPU fence wait rc=%d!\n", (int)wr);
                return false;
            }
            if (profile_gpu) {
                prof_gpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_sub).count();
            }
            return true;
        };

        const bool do_prof = (prof_enabled_ != 0);
        size_t rb_off_res = 0, rb_off_hid = 0, rb_off_tap = 0, rb_off_log = 0;
        size_t hid_bytes = 0, tap_bytes = 0, log_bytes = 0;

        if (!uma_quanta_pool_) {
            // =========================================================================
            // FAST PATH (RTX 3070 / >=16 GB UMA / Zero-Copy): TRUE 1-SUBMIT 40L GRAPH!
            // =========================================================================
            vkResetFences_(dev_, 1, &fence_);
            vkResetCommandBuffer_(cmd_, 0);
            VkCommandBufferBeginInfo cbi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
            if (vkBeginCommandBuffer_(cmd_, &cbi) != VK_SUCCESS) return false;

            {
                VkBufferCopy cr { 0, off_res_hc_, res_bytes };
                vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &cr);
                if (has_ple_ && ple_emb) {
                    VkBufferCopy cp { res_bytes, off_ple_emb_, ple_bytes };
                    vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &cp);
                }
            }
            if (pending_commit_n_acc_ > 0) {
                record_state_commit(static_cast<uint32_t>(pending_commit_n_acc_),
                                    static_cast<uint32_t>(pending_commit_ple_pos_));
                pending_commit_n_acc_ = 0;
            }
            cmd_barrier_transfer_to_compute();

            const uint64_t bda_ple_nrm = p.spec_read_only ? ple_spec_buf_.bda : (sb + off_ple_nrm_);
            bool pending_comb2 = false;
            for (int l = 0; l <= last_l; ++l) {
                record_layer(l, upd, bda_ple_nrm, /*check_uma_miss=*/false, pending_comb2);
            }
            record_flush_comb2(last_l, pending_comb2);
            record_head_and_readback(rb_off_res, rb_off_hid, rb_off_tap, rb_off_log, hid_bytes, tap_bytes, log_bytes);
            if (!submit_and_wait(do_prof)) return false;
        } else {
            // =========================================================================
            // 12 GB S24 ULTRA UMA PATH: ZERO-WASTED-LAYER + MID-LAYER MoE-ONLY RESUME (Sprint-5D)!
            //   - Adaptive chunk_layers with INTRA-ROUND INSTANT DOWNSHIFT:
            //       * Cold/warming (any miss in prev round): chunk=1 + 100% Mid-Layer MoE-Only Resume (0 wasted dense!)
            //       * 1 zero-miss round: chunk=4 (10 submits); >=2 consecutive zero-miss rounds: chunk=8 (5 submits!)
            //       * On ANY surprise miss mid-round: instantly downshift to chunk=1 for remaining layers!
            // =========================================================================
            bool fixed_chunk = false;
            int chunk_layers = (uma_consec_zero_rds_ >= 2u) ? 8
                             : (uma_consec_zero_rds_ >= 1u) ? 4 : 1;
            if (const char * env_cl = std::getenv("TARKH_VK_CHUNK_LAYERS")) {
                const int v = std::atoi(env_cl);
                if (v >= 1 && v <= 40) { chunk_layers = v; fixed_chunk = true; }
            }
            const uint64_t replays_start_rd = uma_chunk_replays_;
            const uint64_t chunks_start_rd  = uma_chunks_run_;
            const uint64_t promos_start_rd  = uma_misses_promoted_;
            const double   gpu_start_rd     = prof_gpu_ms_;
            const double   pread_start_rd   = prof_uma_pread_ms_;
            const uint64_t bda_ple_nrm_uma = has_ple_ ? ple_spec_buf_.bda : (sb + off_ple_nrm_);
            uint32_t * miss_map = static_cast<uint32_t *>(miss_buf_.map);
            const uint32_t * hits_map = static_cast<const uint32_t *>(exp_hit_buf_.map);
            const size_t ckpt_stride = ckpt_stride_all;

            int cur_l = 0;
            int prev_cur_l = -1;
            int layer_retries = 0;
            bool is_first_submit = true;
            bool restore_from_ckpt = false;
            bool resume_moe_only = false;

            while (cur_l <= last_l) {
                const int c_end = std::min(cur_l + chunk_layers - 1, last_l);
                const int c_len = c_end - cur_l + 1;
                if (cur_l != prev_cur_l) {
                    ++uma_chunk_gen_;
                    prev_cur_l = cur_l;
                    layer_retries = 0;
                } else {
                    if (++layer_retries >= 16) {
                        std::fprintf(stderr, "[vk-decode] ERROR: UMA VkQuantaPool layer L%d exceeded max retries!\n", cur_l);
                        return false;
                    }
                }

                std::memcpy(uma_hits_before_.data() + static_cast<size_t>(cur_l) * kNumExperts,
                            hits_map + static_cast<size_t>(cur_l) * kNumExperts,
                            static_cast<size_t>(c_len) * kNumExperts * sizeof(uint32_t));
                miss_map[0] = 0u;
                miss_map[1] = 0xFFFFFFFFu;

                vkResetFences_(dev_, 1, &fence_);
                vkResetCommandBuffer_(cmd_, 0);
                VkCommandBufferBeginInfo cbi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
                if (vkBeginCommandBuffer_(cmd_, &cbi) != VK_SUCCESS) return false;

                if (is_first_submit) {
                    VkBufferCopy cr { 0, off_res_hc_, res_bytes };
                    vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &cr);
                    // Save Layer-0 input checkpoint at slot 0 in case L0 misses inside a multi-layer chunk!
                    VkBufferCopy cs { 0, 0, res_bytes };
                    vkCmdCopyBuffer_(cmd_, upload_buf_.buf, chunk_res_hc_buf_.buf, 1, &cs);
                    if (has_ple_ && ple_emb) {
                        VkBufferCopy cp { res_bytes, off_ple_emb_, ple_bytes };
                        vkCmdCopyBuffer_(cmd_, upload_buf_.buf, scratch_buf_.buf, 1, &cp);
                    }
                    if (pending_commit_n_acc_ > 0) {
                        record_state_commit(static_cast<uint32_t>(pending_commit_n_acc_),
                                            static_cast<uint32_t>(pending_commit_ple_pos_));
                        pending_commit_n_acc_ = 0;
                    }
                    is_first_submit = false;
                } else if (resume_moe_only) {
                    // Restore exact post-Attn res_hc for cur_l (skipping 100% of PLE/Attn/HC/Router/Shared!)
                    VkBufferCopy cr { static_cast<VkDeviceSize>(n_layer_) * ckpt_stride, off_res_hc_, res_bytes };
                    vkCmdCopyBuffer_(cmd_, chunk_res_hc_buf_.buf, scratch_buf_.buf, 1, &cr);
                } else if (restore_from_ckpt) {
                    VkBufferCopy cr { static_cast<VkDeviceSize>(cur_l) * ckpt_stride, off_res_hc_, res_bytes };
                    vkCmdCopyBuffer_(cmd_, chunk_res_hc_buf_.buf, scratch_buf_.buf, 1, &cr);
                    restore_from_ckpt = false;
                }
                cmd_barrier_transfer_to_compute();

                bool pending_comb2 = false;
                const bool do_skip_first = resume_moe_only;
                resume_moe_only = false;
                for (int l = cur_l; l <= c_end; ++l) {
                    const bool skip_d = (l == cur_l) && do_skip_first;
                    const bool save_pa = (l == c_end) && !skip_d;
                    record_layer(l, /*eff_upd=*/0u, bda_ple_nrm_uma, /*check_uma_miss=*/true, pending_comb2, skip_d, save_pa);
                    // Flush post-MoE combine AND write layer (l+1)'s exact input checkpoint in 1 fused vk_hc_ops dispatch!
                    const uint64_t next_ckpt = (l + 1 < n_layer_)
                        ? (chunk_res_hc_buf_.bda + static_cast<uint64_t>(l + 1) * ckpt_stride)
                        : 0ull;
                    record_flush_comb2(l, pending_comb2, next_ckpt);
                }
                cmd_barrier_compute_to_host();

                ++uma_chunks_run_;
                if (!submit_and_wait(do_prof)) return false;

                const uint32_t m_cnt = miss_map[0];
                if (m_cnt == 0u) {
                    cur_l = c_end + 1;
                    continue;
                }

                // Cold expert miss at first_l! Layers [cur_l .. first_l - 1] are 100% DONE and NEVER replayed!
                const uint32_t first_l = miss_map[1];
                const uint32_t n_rec = std::min<uint32_t>(m_cnt, 250u);
                std::vector<int> miss_first;
                for (uint32_t i = 0; i < n_rec; ++i) {
                    const uint32_t ml = miss_map[2u + i * 2u];
                    const uint32_t me = miss_map[2u + i * 2u + 1u];
                    if (ml == first_l &&
                        ml >= static_cast<uint32_t>(cur_l) && ml <= static_cast<uint32_t>(c_end) &&
                        me < static_cast<uint32_t>(kNumExperts)) {
                        if (std::find(miss_first.begin(), miss_first.end(), static_cast<int>(me)) == miss_first.end()) {
                            miss_first.push_back(static_cast<int>(me));
                        }
                    }
                }
                if (std::getenv("TARKH_VK_UMA_DBG")) {
                    std::fprintf(stderr, "[vk-decode-dbg] chunk[%d..%d] first_l=%u moe_only=%d n_prom=%zu:",
                                 cur_l, c_end, first_l, (static_cast<int>(first_l) == c_end) ? 1 : 0, miss_first.size());
                    for (int me : miss_first) std::fprintf(stderr, " E%d", me);
                    std::fprintf(stderr, "\n");
                }
                if (miss_first.empty()) return false;
                const auto tp_m0 = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!promote_uma_misses(static_cast<int>(first_l), miss_first,
                                        uma_hits_before_.data() + static_cast<size_t>(first_l) * kNumExperts)) {
                    return false;
                }
                if (do_prof) {
                    prof_uma_pread_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_m0).count();
                }
                ++uma_chunk_replays_;
                cur_l = static_cast<int>(first_l);
                if (static_cast<int>(first_l) == c_end) {
                    resume_moe_only = true;
                    restore_from_ckpt = false;
                } else {
                    resume_moe_only = false;
                    restore_from_ckpt = true;
                }
                if (!fixed_chunk && chunk_layers > 1) chunk_layers = 1;
            }

            // Final submit: optional batched 30L+PLE commit (when !spec_read_only && full 40L) + HC Head + LM Head + Readback!
            const double gpu_before_head = prof_gpu_ms_;
            vkResetFences_(dev_, 1, &fence_);
            vkResetCommandBuffer_(cmd_, 0);
            VkCommandBufferBeginInfo cbi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
            if (vkBeginCommandBuffer_(cmd_, &cbi) != VK_SUCCESS) return false;
            if (!p.spec_read_only && run_head) {
                record_state_commit(B, static_cast<uint32_t>(p.ple_hist_pos0));
            }
            record_head_and_readback(rb_off_res, rb_off_hid, rb_off_tap, rb_off_log, hid_bytes, tap_bytes, log_bytes);
            if (!submit_and_wait(do_prof)) return false;
            const double head_ms_rd = prof_gpu_ms_ - gpu_before_head;
            prof_head_gpu_ms_ += head_ms_rd;
            last_round_uma_replays_ = uma_chunk_replays_ - replays_start_rd;
            if (last_round_uma_replays_ == 0u) ++uma_consec_zero_rds_;
            else uma_consec_zero_rds_ = 0u;
            if (prof_enabled_ >= 2) {
                std::fprintf(stderr, "[vk-rd] rd=%llu B=%u chunk=%d chunks=%llu rep=%llu prom=%llu layers=%.2fms head=%.2fms pread=%.2fms\n",
                    (unsigned long long)decode_rounds_, B, chunk_layers,
                    (unsigned long long)(uma_chunks_run_ - chunks_start_rd),
                    (unsigned long long)last_round_uma_replays_,
                    (unsigned long long)(uma_misses_promoted_ - promos_start_rd),
                    (gpu_before_head - gpu_start_rd), head_ms_rd,
                    (prof_uma_pread_ms_ - pread_start_rd));
            }
        }

        const auto tp_done = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // Fast memcpy from HOST_CACHED readback buffer
        const uint8_t * rb = static_cast<const uint8_t *>(readback_buf_.map);
        if (out_res_hc) std::memcpy(out_res_hc, rb + rb_off_res, res_bytes);
        if (run_head && out_hidden) std::memcpy(out_hidden, rb + rb_off_hid, hid_bytes);
        if (tap_bytes > 0) std::memcpy(out_taps, rb + rb_off_tap, tap_bytes);
        ++taps_gen_;
        if (df2_n_taps_ > 0 && tap_bytes > 0) {
            last_taps_cpu_ptr_ = out_taps;
            last_taps_rows_ = static_cast<int>(B);
        } else {
            last_taps_cpu_ptr_ = nullptr;
            last_taps_rows_ = 0;
        }
        if (log_bytes > 0) {
            if (lm_head_N_ == static_cast<uint32_t>(V_)) {
                std::memcpy(out_logits, rb + rb_off_log, static_cast<size_t>(B) * V_ * 4u);
            } else {
                const float * src = reinterpret_cast<const float *>(rb + rb_off_log);
                for (uint32_t t = 0; t < B; ++t) {
                    std::memcpy(out_logits + static_cast<size_t>(t) * V_,
                                src + static_cast<size_t>(t) * lm_head_N_,
                                static_cast<size_t>(V_) * 4u);
                }
            }
        }

        const auto tp_rb = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (do_prof) {
            prof_rb_ms_ += std::chrono::duration<double, std::milli>(tp_rb - tp_done).count();
        }

        ++decode_rounds_;
        // Periodic Dynamic Hot-Expert VRAM Promotion on 8 GB discrete GPU (0.6 ms 1-copy H2D + CPU memcpy!)
        if (!uma_quanta_pool_ && !is_uma_ && total_host_experts_ > 0 && vram_exp_per_layer_ > 0) {
            if (decode_rounds_ == 2 || decode_rounds_ == 8 || decode_rounds_ == 24 ||
                (decode_rounds_ > 24 && (decode_rounds_ % 32) == 0)) {
                const auto tp_p0 = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                promote_hot_experts_to_vram();
                if (do_prof) {
                    prof_promo_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_p0).count();
                }
            }
        }
        return true;
    }

    void shutdown() {
        stop_pread_pool();
        if (dev_) {
            if (vkDeviceWaitIdle_) vkDeviceWaitIdle_(dev_);
            auto hooks = shutdown_hooks_;
            shutdown_hooks_.clear();
            for (auto & h : hooks) {
                if (h.first && h.second) h.second(h.first);
            }
            if (ready_ && exp_hit_buf_.map && prof_enabled_) {
                const uint32_t * hits = static_cast<const uint32_t *>(exp_hit_buf_.map);
                uint64_t vh = 0, hh = 0;
                for (int i = 0; i < n_layer_ * kNumExperts; ++i) {
                    if (exp_slots_[i].in_vram) vh += hits[i];
                    else hh += hits[i];
                }
                const uint64_t tot = vh + hh;
                if (uma_quanta_pool_) {
                    const uint64_t tot_exp_evals = tot + uma_misses_promoted_;
                    const double uma_hit_pct = tot_exp_evals ? (100.0 * double(tot) / double(tot_exp_evals)) : 100.0;
                    std::fprintf(stderr,
                        "[vk-prof] rounds=%llu qpool_chunks=%llu replays=%llu misses_promoted=%llu uma_hit=%.1f%% | gpu=%.1fms (%.2f/rd: layers=%.2f head=%.2f) pread=%.1fms rb=%.1fms | exp_hits_tot=%llu\n",
                        (unsigned long long)decode_rounds_, (unsigned long long)uma_chunks_run_,
                        (unsigned long long)uma_chunk_replays_, (unsigned long long)uma_misses_promoted_,
                        uma_hit_pct,
                        prof_gpu_ms_, decode_rounds_ ? (prof_gpu_ms_ / double(decode_rounds_)) : 0.0,
                        decode_rounds_ ? ((prof_gpu_ms_ - prof_head_gpu_ms_) / double(decode_rounds_)) : 0.0,
                        decode_rounds_ ? (prof_head_gpu_ms_ / double(decode_rounds_)) : 0.0,
                        prof_uma_pread_ms_, prof_rb_ms_, (unsigned long long)tot);
                } else {
                    std::fprintf(stderr, "[vk-prof] rounds=%llu promos=%llu | gpu=%.1fms (%.2f/rd) rb=%.1fms promo=%.1fms | exp_hits: vram=%llu/%llu (%.1f%%) host=%llu\n",
                        (unsigned long long)decode_rounds_, (unsigned long long)promotions_done_,
                        prof_gpu_ms_, decode_rounds_ ? (prof_gpu_ms_ / double(decode_rounds_)) : 0.0,
                        prof_rb_ms_, prof_promo_ms_,
                        (unsigned long long)vh, (unsigned long long)tot,
                        tot ? (100.0 * double(vh) / double(tot)) : 100.0,
                        (unsigned long long)hh);
                }
            }
            auto free_pool = [&](SlabPool & sp) {
                for (auto & b : sp.slabs) free_buf(b);
                sp.slabs.clear();
                sp.cur_off = 0;
                sp.total_allocated = 0;
            };
            free_pool(dense_pool_);
            free_pool(exp_vram_pool_);
            free_pool(exp_host_pool_);
            for (auto & s : imported_slices_) free_buf(s.buf);
            imported_slices_.clear();
            free_buf(dn_state_buf_);
            free_buf(dn_conv_buf_);
            free_buf(dn_spec_buf_);
            free_buf(ple_hist_buf_);
            free_buf(ple_spec_buf_);
            for (auto & b : kv_layer_bufs_) free_buf(b);
            kv_layer_bufs_.clear();
            free_buf(exp_table_buf_);
            free_buf(exp_hit_buf_);
            free_buf(miss_buf_);
            free_buf(chunk_res_hc_buf_);
            free_buf(uma_stage_buf_);
            free_buf(scratch_buf_);
            free_buf(logits_dev_buf_);
            free_buf(upload_buf_);
            free_buf(readback_buf_);
            free_buf(stage_);

            auto dp = [&](VkPipeline & p, VkPipelineLayout & pl) {
                if (p && vkDestroyPipeline_) { vkDestroyPipeline_(dev_, p, nullptr); p = VK_NULL_HANDLE; }
                if (pl && vkDestroyPipelineLayout_) { vkDestroyPipelineLayout_(dev_, pl, nullptr); pl = VK_NULL_HANDLE; }
            };
            auto dpo = [&](VkPipeline & p) {
                if (p && vkDestroyPipeline_) { vkDestroyPipeline_(dev_, p, nullptr); p = VK_NULL_HANDLE; }
            };
            dpo(pipe_tvq2_b1_); dpo(pipe_tvq2_b5_); dpo(pipe_tvq2_k512_b1_); dpo(pipe_tvq2_k512_b5_); dpo(pipe_tvq2_k512_b8_);
            dpo(pipe_tvq2p5_b1_); dpo(pipe_tvq2p5_b5_);
            dpo(pipe_tvq2p5_k512_b1_); dpo(pipe_tvq2p5_k512_b5_); dpo(pipe_tvq2p5_k512_b8_);
            dpo(pipe_tvq2p5_k256_b1_); dpo(pipe_tvq2p5_k256_b5_); dpo(pipe_tvq2p5_k256_b8_);
            dpo(pipe_tvq3_b1_); dpo(pipe_tvq3_b5_);
            dpo(pipe_tvq3_k512_b1_); dpo(pipe_tvq3_k512_b5_); dpo(pipe_tvq3_k512_b8_);
            dpo(pipe_tvq3_k256_b1_); dpo(pipe_tvq3_k256_b5_); dpo(pipe_tvq3_k256_b8_);
            dpo(pipe_tvq4_b1_); dpo(pipe_tvq4_b5_);
            dpo(pipe_tvq4_k512_b1_); dpo(pipe_tvq4_k512_b5_); dpo(pipe_tvq4_k512_b8_);
            dpo(pipe_tvq4_k256_b1_); dpo(pipe_tvq4_k256_b5_); dpo(pipe_tvq4_k256_b8_);
            dpo(pipe_stvq2_4d_b1_); dpo(pipe_stvq2_4d_b5_);
            dpo(pipe_stvq2_4d_k512_b1_); dpo(pipe_stvq2_4d_k512_b5_); dpo(pipe_stvq2_4d_k512_b8_);
            dpo(pipe_stvq2_4d_k256_b1_); dpo(pipe_stvq2_4d_k256_b5_); dpo(pipe_stvq2_4d_k256_b8_);
            dpo(pipe_stvq175_4d_b1_); dpo(pipe_stvq175_4d_b5_);
            dpo(pipe_stvq175_4d_k512_b1_); dpo(pipe_stvq175_4d_k512_b5_); dpo(pipe_stvq175_4d_k512_b8_);
            dpo(pipe_stvq175_4d_k256_b1_); dpo(pipe_stvq175_4d_k256_b5_); dpo(pipe_stvq175_4d_k256_b8_);
            dpo(pipe_tvq15_4d_b1_); dpo(pipe_tvq15_4d_b5_);
            dpo(pipe_tvq15_4d_k512_b1_); dpo(pipe_tvq15_4d_k512_b5_); dpo(pipe_tvq15_4d_k512_b8_);
            dpo(pipe_tvq15_4d_k256_b1_); dpo(pipe_tvq15_4d_k256_b5_); dpo(pipe_tvq15_4d_k256_b8_);
            dpo(pipe_tvq15_2d_b1_); dpo(pipe_tvq15_2d_b5_);
            dpo(pipe_tvq15_2d_k512_b1_); dpo(pipe_tvq15_2d_k512_b5_); dpo(pipe_tvq15_2d_k512_b8_);
            dpo(pipe_tvq15_2d_k256_b1_); dpo(pipe_tvq15_2d_k256_b5_); dpo(pipe_tvq15_2d_k256_b8_);
            dpo(pipe_exact_b1_); dpo(pipe_exact_b5_);
            dpo(pipe_dn_wy_b1_u1_); dpo(pipe_dn_wy_b1_u0_); dpo(pipe_dn_wy_b5_u0_); dpo(pipe_dn_wy_b6_u0_); dpo(pipe_dn_wy_commit_);
            dp(pipe_tvq2_, pl_tvq2_); dp(pipe_tvq2p5_, pl_tvq2p5_); dp(pipe_tvq3_, pl_tvq3_); dp(pipe_tvq4_, pl_tvq4_);
            dp(pipe_stvq2_4d_, pl_stvq2_4d_); dp(pipe_stvq175_4d_, pl_stvq175_4d_); dp(pipe_tvq15_4d_, pl_tvq15_4d_); dp(pipe_tvq15_2d_, pl_tvq15_2d_);
            dp(pipe_exact_, pl_exact_); dp(pipe_quant_a8_, pl_quant_a8_); dp(pipe_hc_, pl_hc_);
            dp(pipe_ple_, pl_ple_); dp(pipe_dn_conv_, pl_dn_conv_); dp(pipe_dn_wy_, pl_dn_wy_);
            dp(pipe_gqa_prep_, pl_gqa_prep_); dp(pipe_gqa_attn_, pl_gqa_attn_);
            dp(pipe_router_topk_, pl_router_topk_); dp(pipe_swiglu_, pl_swiglu_); dp(pipe_moe_red_, pl_moe_red_);

            if (fence_ && vkDestroyFence_) { vkDestroyFence_(dev_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
            if (cpool_ && vkDestroyCommandPool_) { vkDestroyCommandPool_(dev_, cpool_, nullptr); cpool_ = VK_NULL_HANDLE; }
            auto destroyDev = reinterpret_cast<PFN_vkDestroyDevice>(gdpa_ ? gdpa_(dev_, "vkDestroyDevice") : nullptr);
            if (destroyDev) destroyDev(dev_, nullptr);
            dev_ = VK_NULL_HANDLE;
        }
        if (inst_ && gipa_) {
            auto destroyInst = reinterpret_cast<PFN_vkDestroyInstance>(gipa_(inst_, "vkDestroyInstance"));
            if (destroyInst) destroyInst(inst_, nullptr);
            inst_ = VK_NULL_HANDLE;
        }
        if (lib_) { ::dlclose(lib_); lib_ = nullptr; }
        dev_ready_ = false;
        ready_ = false;
    }

private:
    // Push-constant structs (EXACT match with shaders, all <= 128 bytes!)
    struct PcTvq2 {
        uint64_t w, cb, sr, x, sx, y, rw;
        uint32_t N, K, B, mode, y_stride, y_col_off;
        float unit;
    };
    struct PcTvq2p5 {
        uint64_t w, cb, sr, x, sx, y;
        uint32_t N, K, B, mode, y_stride, y_col_off;
        float unit;
    };
    struct PcExact {
        uint64_t w, ws, x, sx, y;
        uint32_t N, K, B, mode, y_stride, y_col_off, act_mode;
        float out_scale;
    };
    struct PcQuantA8 {
        uint64_t x, perm, sign, a8, scale;
        uint32_t B, K, flags;
        float pre_scale;
    };
    struct PcHc {
        uint64_t res, aux, out, add, inj;
        uint32_t B, H, mode, flags, tap_stride, tap_off;
        float rms_eps;
    };
    struct PcPle {
        uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
        uint32_t B, H, mode, hist_pos, kern, dil, update_state;
        float rms_eps;
    };
    struct PcDnConv {
        uint64_t dn_table, qkv_raw, qkv_conv, ba_raw, beta_out, g_out;
        uint32_t dn_idx, B, mode, update_state;
        float rms_eps;
        uint32_t reserved;
    };
    struct PcDnWy {
        uint64_t dn_table, qkv_conv, z_buf, beta_buf, g_buf, state_buf, y_buf;
        uint32_t dn_idx, B, mode, update_state;
        float rms_eps;
    };
    struct PcGqaPrep {
        uint64_t gqa_table, rope_inv, q_full, k_in, v_in, q_qd, q_qq;
        uint32_t kv_idx, B, pos0, rope_pos0, v_q4;
        float rms_eps;
    };
    struct PcGqaAttn {
        uint64_t gqa_table, q_full, q_qd, q_qq, attn_out;
        uint32_t kv_idx, B, pos0, v_q4;
    };
    struct PcRouterTopk {
        uint64_t logits, act_exp, meta, rw, ind, hit;
        uint64_t exp_table, miss;
        uint32_t B, K, K_train, budget, flags, min_ka, n_wg_x, layer_base, tier_codes;
    };
    struct PcSwiglu {
        uint64_t gu, meta, perm, sign, a8, sx;
        uint32_t count, flags;
    };
    struct PcMoeRed {
        uint64_t partials, meta, sh_out, sh_g, out;
        uint32_t B, H, has_shexp;
    };

    struct LmChunk {
        uint32_t row_off = 0;
        uint32_t N = 0;
        uint64_t w_bda = 0;
        uint64_t sr_bda = 0;
    };

    struct ImportedSlice {
        uintptr_t host_lo = 0;
        uintptr_t host_hi = 0;
        Buf buf {};
    };

    struct PreadTask {
        uint8_t * dst = nullptr;
        size_t nbytes = 0;
        int64_t file_off = -1;
        const uint8_t * cpu_src = nullptr;
        bool ok = false;
    };

    void exec_pread_task(PreadTask & t) const {
        if (model_fd_ >= 0 && t.file_off >= 0 && pread_exact(model_fd_, t.dst, t.nbytes, t.file_off)) {
            t.ok = true;
        } else if (t.cpu_src && t.dst) {
            std::memcpy(t.dst, t.cpu_src, t.nbytes);
            t.ok = true;
        }
    }

    void start_pread_pool() {
        if (!pread_workers_.empty()) return;
        pread_stop_ = false;
        pread_gen_ = 0;
        for (int w = 0; w < 3; ++w) {
            pread_workers_.emplace_back([this]() {
                uint64_t my_gen = 0;
                for (;;) {
                    std::vector<PreadTask> * cur = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(pread_mtx_);
                        pread_cv_.wait(lk, [&]() { return pread_stop_ || pread_gen_ != my_gen; });
                        if (pread_stop_) return;
                        my_gen = pread_gen_;
                        cur = pread_tasks_;
                    }
                    if (cur) {
                        for (;;) {
                            const size_t idx = pread_next_.fetch_add(1u, std::memory_order_relaxed);
                            if (idx >= cur->size()) break;
                            exec_pread_task((*cur)[idx]);
                        }
                    }
                    if (pread_rem_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                        std::lock_guard<std::mutex> lk(pread_mtx_);
                        pread_done_cv_.notify_one();
                    }
                }
            });
        }
    }

    void stop_pread_pool() {
        if (pread_workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(pread_mtx_);
            pread_stop_ = true;
            pread_tasks_ = nullptr;
        }
        pread_cv_.notify_all();
        for (auto & th : pread_workers_) {
            if (th.joinable()) th.join();
        }
        pread_workers_.clear();
    }

    void run_pread_tasks(std::vector<PreadTask> & tasks) {
        if (tasks.empty()) return;
        if (tasks.size() == 1u || pread_workers_.empty()) {
            for (auto & t : tasks) exec_pread_task(t);
            return;
        }
        pread_next_.store(0u, std::memory_order_relaxed);
        pread_rem_.store(static_cast<uint32_t>(pread_workers_.size()), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(pread_mtx_);
            pread_tasks_ = &tasks;
            ++pread_gen_;
        }
        pread_cv_.notify_all();
        // Main thread also pulls tasks -> up to QD4 concurrent UFS 4.0 preads (QD2 on 1-expert miss!)
        for (;;) {
            const size_t idx = pread_next_.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= tasks.size()) break;
            exec_pread_task(tasks[idx]);
        }
        std::unique_lock<std::mutex> lk(pread_mtx_);
        pread_done_cv_.wait(lk, [&]() { return pread_rem_.load(std::memory_order_acquire) == 0u; });
        pread_tasks_ = nullptr;
    }

    static bool pread_exact(int fd, void * dst, size_t nbytes, int64_t off) {
#if defined(__linux__)
        if (fd < 0 || off < 0 || !dst) return false;
        uint8_t * out = static_cast<uint8_t *>(dst);
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t r = ::pread(fd, out + done, nbytes - done,
                                      static_cast<off_t>(off + static_cast<int64_t>(done)));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                return false;
            }
            done += static_cast<size_t>(r);
        }
        return true;
#else
        (void)fd; (void)dst; (void)nbytes; (void)off;
        return false;
#endif
    }

    static void evict_file_pages(int fd, int64_t off, size_t nbytes) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        if (fd >= 0 && off >= 0 && nbytes > 0u) {
            (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
        }
#else
        (void)fd; (void)off; (void)nbytes;
#endif
    }

    // On-demand UMA VkQuantaPool cold-expert promotion (LFU+LRU eviction, zero-page-cache ::pread()!)
    bool promote_uma_misses(int l, const std::vector<int> & miss_eids, const uint32_t * hits_before_layer) {
        if (l < 0 || l >= n_layer_ || vram_exp_per_layer_ <= 0) return false;
        const uint32_t * hits_after = static_cast<const uint32_t *>(exp_hit_buf_.map) + static_cast<size_t>(l) * kNumExperts;
        auto * tbl = static_cast<GpuExpertDesc *>(exp_table_buf_.map);

        auto fill_slot = [&](const ExpSlotInfo & si_in, size_t vidx) -> bool {
            const size_t gu_bytes = si_in.gu_bytes;
            const size_t dn_bytes = si_in.dn_bytes;
            uint8_t * gu_m = layer_vram_slot_gu_map_[vidx];
            uint8_t * dn_m = layer_vram_slot_dn_map_[vidx];
            if (gu_m && dn_m) {
                // Direct zero-copy ::pread() into mapped GPU UMA slab (Adreno 750!)
                if (model_fd_ >= 0 && si_in.file_gu_off >= 0 && si_in.file_dn_off >= 0 &&
                    pread_exact(model_fd_, gu_m, gu_bytes, si_in.file_gu_off) &&
                    pread_exact(model_fd_, dn_m, dn_bytes, si_in.file_dn_off)) {
                    return true;
                }
                if (!si_in.cpu_gu_ptr || !si_in.cpu_dn_ptr) return false;
                std::memcpy(gu_m, si_in.cpu_gu_ptr, gu_bytes);
                std::memcpy(dn_m, si_in.cpu_dn_ptr, dn_bytes);
                return true;
            }
            // Discrete GPU test path (TARKH_VK_TEST_UMA_POOL on RTX 3070): stage -> DEVICE_LOCAL copy!
            if (!uma_stage_buf_.map) return false;
            Buf dst_gu {}; dst_gu.buf = layer_vram_slot_gu_buf_[vidx];
            Buf dst_dn {}; dst_dn.buf = layer_vram_slot_dn_buf_[vidx];
            if (model_fd_ >= 0 && si_in.file_gu_off >= 0 && pread_exact(model_fd_, uma_stage_buf_.map, gu_bytes, si_in.file_gu_off)) {
                copy_buf_sync(uma_stage_buf_, 0, dst_gu, layer_vram_slot_gu_off_[vidx], gu_bytes);
            } else if (si_in.cpu_gu_ptr) {
                std::memcpy(uma_stage_buf_.map, si_in.cpu_gu_ptr, gu_bytes);
                copy_buf_sync(uma_stage_buf_, 0, dst_gu, layer_vram_slot_gu_off_[vidx], gu_bytes);
            } else {
                return false;
            }
            if (model_fd_ >= 0 && si_in.file_dn_off >= 0 && pread_exact(model_fd_, uma_stage_buf_.map, dn_bytes, si_in.file_dn_off)) {
                copy_buf_sync(uma_stage_buf_, 0, dst_dn, layer_vram_slot_dn_off_[vidx], dn_bytes);
            } else if (si_in.cpu_dn_ptr) {
                std::memcpy(uma_stage_buf_.map, si_in.cpu_dn_ptr, dn_bytes);
                copy_buf_sync(uma_stage_buf_, 0, dst_dn, layer_vram_slot_dn_off_[vidx], dn_bytes);
            } else {
                return false;
            }
            return true;
        };

        // First pin every already-resident slot that was hit in layer `l` during this attempt
        // so subsequent replays within the same chunk can NEVER evict an active expert!
        const size_t l_slot_base = static_cast<size_t>(l) * vram_exp_per_layer_;
        for (int s = 0; s < vram_exp_per_layer_; ++s) {
            const size_t vidx = l_slot_base + s;
            const int ve = vram_owner_[vidx];
            if (ve >= 0 && hits_after[ve] != hits_before_layer[ve]) {
                slot_pin_gen_[vidx] = uma_chunk_gen_;
                slot_use_tick_[vidx] = ++uma_tick_;
            }
        }

        // Phase 1: Select all victim slots sequentially (fast ~1 us) & reserve them in this chunk!
        struct PromJob { int e_in; size_t idx_in; int best_s; size_t vidx; bool ok; };
        std::vector<PromJob> jobs;
        jobs.reserve(miss_eids.size());

        for (int e_in : miss_eids) {
            if (e_in < 0 || e_in >= kNumExperts) continue;
            const size_t idx_in = static_cast<size_t>(l) * kNumExperts + e_in;
            if (exp_slots_[idx_in].in_vram) continue;

            // Pick victim slot in layer `l`: NEVER evict pinned slots or experts active in this layer!
            int best_s = -1;
            int best_pin = 2;
            int best_act = 2;
            uint32_t best_h = UINT32_MAX;
            uint64_t best_tick = UINT64_MAX;
            for (int s = 0; s < vram_exp_per_layer_; ++s) {
                const size_t vidx = l_slot_base + s;
                const int ve = vram_owner_[vidx];
                const int is_pin = (slot_pin_gen_[vidx] == uma_chunk_gen_) ? 1 : 0;
                const int is_act = (ve >= 0 && hits_after[ve] != hits_before_layer[ve]) ? 1 : 0;
                const uint32_t h = (ve >= 0) ? hits_after[ve] : 0u;
                const uint64_t tk = slot_use_tick_[vidx];
                bool better = (best_s < 0);
                if (!better) {
                    if (is_pin != best_pin) better = (is_pin < best_pin);
                    else if (is_act != best_act) better = (is_act < best_act);
                    else if (h != best_h) better = (h < best_h);
                    else better = (tk < best_tick);
                }
                if (better) {
                    best_s = s; best_pin = is_pin; best_act = is_act; best_h = h; best_tick = tk;
                    if (is_pin == 0 && is_act == 0 && h == 0u && tk == 0u) break;
                }
            }
            if (best_s < 0) return false;
            const size_t vidx = l_slot_base + best_s;
            slot_pin_gen_[vidx] = uma_chunk_gen_;
            slot_use_tick_[vidx] = ++uma_tick_;
            jobs.push_back({ e_in, idx_in, best_s, vidx, false });
        }
        if (jobs.empty()) return true;

        // Phase 2: Persistent 4-lane QD2/QD4 UFS 4.0 ::pread() (splits gu & dn -> QD2 even on 1-expert miss, 0 thread spawn!)
        const bool direct_uma_map = (layer_vram_slot_gu_map_[jobs[0].vidx] != nullptr &&
                                     layer_vram_slot_dn_map_[jobs[0].vidx] != nullptr);
        if (direct_uma_map) {
            std::vector<PreadTask> tasks;
            tasks.reserve(jobs.size() * 2u);
            for (size_t j = 0; j < jobs.size(); ++j) {
                const auto & si_in = exp_slots_[jobs[j].idx_in];
                const size_t vidx = jobs[j].vidx;
                tasks.push_back({ layer_vram_slot_gu_map_[vidx], si_in.gu_bytes, si_in.file_gu_off, si_in.cpu_gu_ptr, false });
                tasks.push_back({ layer_vram_slot_dn_map_[vidx], si_in.dn_bytes, si_in.file_dn_off, si_in.cpu_dn_ptr, false });
            }
            run_pread_tasks(tasks);
            for (size_t j = 0; j < jobs.size(); ++j) {
                jobs[j].ok = tasks[j * 2u].ok && tasks[j * 2u + 1u].ok;
            }
        } else {
            for (auto & jb : jobs) {
                jb.ok = fill_slot(exp_slots_[jb.idx_in], jb.vidx);
            }
        }

        // Phase 3: Commit descriptor table updates & batch page-cache eviction every 64 promos (cuts 5000 syscalls -> 40!)
        for (const auto & jb : jobs) {
            if (!jb.ok) return false;
            const int ve_old = vram_owner_[jb.vidx];
            if (ve_old >= 0 && ve_old < kNumExperts) {
                const size_t idx_old = static_cast<size_t>(l) * kNumExperts + ve_old;
                exp_slots_[idx_old].in_vram = false;
                tbl[idx_old].gu_w = 0;
                tbl[idx_old].dn_w = 0;
            }
            auto & si_in = exp_slots_[jb.idx_in];
            si_in.in_vram = true;
            si_in.vram_slot = static_cast<uint32_t>(jb.best_s);
            si_in.vram_gu_bda = layer_vram_slot_gu_[jb.vidx];
            si_in.vram_dn_bda = layer_vram_slot_dn_[jb.vidx];
            tbl[jb.idx_in].gu_w = si_in.vram_gu_bda;
            tbl[jb.idx_in].dn_w = si_in.vram_dn_bda;

            vram_owner_[jb.vidx] = jb.e_in;
            ++uma_misses_promoted_;
            ++promotions_done_;
        }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        if (direct_uma_map && model_fd_ >= 0 && (uma_misses_promoted_ - uma_last_fadv_promos_) >= 64u) {
            (void)::posix_fadvise(model_fd_, 0, 0, POSIX_FADV_DONTNEED);
            uma_last_fadv_promos_ = uma_misses_promoted_;
        }
#endif
        return true;
    }

    static size_t read_linux_mem_total_bytes() {
#if defined(__linux__)
        FILE * f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0u;
        char line[256];
        size_t kb = 0u;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &v) == 1) {
                kb = static_cast<size_t>(v);
                break;
            }
        }
        std::fclose(f);
        return kb * 1024u;
#else
        return 0u;
#endif
    }

    static size_t read_linux_mem_avail_bytes() {
#if defined(__linux__)
        FILE * f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0u;
        char line[256];
        size_t kb = 0u;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
                kb = static_cast<size_t>(v);
                break;
            }
        }
        std::fclose(f);
        return kb * 1024u;
#else
        return 0u;
#endif
    }

    bool try_import_host_file_slices(const void * base_ptr, size_t total_bytes) {
#if defined(VK_EXT_external_memory_host)
        if (!has_ext_host_mem_ || !vkGetMemoryHostPointerPropertiesEXT_ || !base_ptr || total_bytes == 0u) return false;
        const size_t align = std::max<size_t>(host_mem_align_, 4096u);
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(base_ptr);
        if ((p0 & (align - 1u)) != 0u) return false;

        // Slice into <= 120 MiB aligned chunks (respects Adreno 750 maxStorageBufferRange = 128 MiB!)
        const size_t max_slice = (kSlabBytes / align) * align;
        size_t off = 0u;
        while (off < total_bytes) {
            const size_t rem = total_bytes - off;
            const size_t raw_sz = std::min(max_slice, rem);
            // Round down to align if not last; last chunk rounded down to align (trailing <4K is padding/footer)
            const size_t sz = (raw_sz / align) * align;
            if (sz == 0u) break;
            void * hp = reinterpret_cast<void *>(p0 + off);

            VkMemoryHostPointerPropertiesEXT hpp {
                VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT, nullptr, 0
            };
            if (vkGetMemoryHostPointerPropertiesEXT_(dev_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, hp, &hpp) != VK_SUCCESS ||
                hpp.memoryTypeBits == 0u) {
                for (auto & s : imported_slices_) free_buf(s.buf);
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
            Buf sb {};
            sb.sz = sz;
            if (vkCreateBuffer_(dev_, &bci, nullptr, &sb.buf) != VK_SUCCESS) {
                for (auto & s : imported_slices_) free_buf(s.buf);
                imported_slices_.clear();
                return false;
            }
            VkMemoryRequirements mr {};
            vkGetBufferMemoryRequirements_(dev_, sb.buf, &mr);
            const uint32_t valid_bits = mr.memoryTypeBits & hpp.memoryTypeBits;
            uint32_t mt = find_mem_type(valid_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            if (mt == UINT32_MAX) mt = find_mem_type(valid_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            if (mt == UINT32_MAX) {
                vkDestroyBuffer_(dev_, sb.buf, nullptr);
                for (auto & s : imported_slices_) free_buf(s.buf);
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
            if (vkAllocateMemory_(dev_, &mai, nullptr, &sb.mem) != VK_SUCCESS ||
                vkBindBufferMemory_(dev_, sb.buf, sb.mem, 0) != VK_SUCCESS) {
                free_buf(sb);
                for (auto & s : imported_slices_) free_buf(s.buf);
                imported_slices_.clear();
                return false;
            }
            VkBufferDeviceAddressInfo bdai { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sb.buf };
            sb.bda = vkGetBufferDeviceAddress_(dev_, &bdai);
            if (sb.bda == 0u) {
                free_buf(sb);
                for (auto & s : imported_slices_) free_buf(s.buf);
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

    // Promote frequently-hit HOST experts into VRAM slots by swapping with 0-hit / coldest VRAM experts!
    // Zero-D2H 1-copy design: GPU copies ONLY HOST(e_hot)->VRAM (~0.6 ms for 20 experts), then CPU memcpy
    // refreshes the freed HOST slot directly from model.tarkh CPU memory (~0.3 ms RAM-to-RAM, 0 PCIe D2H)!
    void promote_hot_experts_to_vram() {
        const uint32_t * hits = static_cast<const uint32_t *>(exp_hit_buf_.map);
        const size_t max_swaps = 20u;

        struct SwapJob { int l; int e_hot; int e_cold; uint32_t vslot; uint32_t gain; };
        std::vector<SwapJob> swaps;
        swaps.reserve(160);

        for (int l = 0; l < n_layer_; ++l) {
            struct Cand { int e; uint32_t h; uint32_t slot; };
            std::vector<Cand> hots, colds;
            hots.reserve(32);
            colds.reserve(16);
            for (int e = 0; e < kNumExperts; ++e) {
                const auto & si = exp_slots_[static_cast<size_t>(l) * kNumExperts + e];
                if (!si.in_vram) {
                    const uint32_t h = hits[l * kNumExperts + e];
                    if (h >= 1u) hots.push_back({ e, h, 0u });
                }
            }
            if (hots.empty()) continue;
            std::sort(hots.begin(), hots.end(), [](const Cand & a, const Cand & b) { return a.h > b.h; });
            if (hots.size() > 2u) hots.resize(2u);

            for (int s = 0; s < vram_exp_per_layer_; ++s) {
                const int ve = vram_owner_[static_cast<size_t>(l) * vram_exp_per_layer_ + s];
                if (ve < 0) continue;
                const uint32_t vh = hits[l * kNumExperts + ve];
                if (vh < hots[0].h) {
                    colds.push_back({ ve, vh, static_cast<uint32_t>(s) });
                    if (vh == 0u && colds.size() >= hots.size()) break;
                }
            }
            if (colds.empty()) continue;
            std::sort(colds.begin(), colds.end(), [](const Cand & a, const Cand & b) { return a.h < b.h; });

            const size_t pairs = std::min(hots.size(), colds.size());
            for (size_t k = 0; k < pairs; ++k) {
                const uint32_t min_delta = (colds[k].h == 0u) ? 1u : 2u;
                if (hots[k].h >= colds[k].h + min_delta) {
                    swaps.push_back({ l, hots[k].e, colds[k].e, colds[k].slot, hots[k].h - colds[k].h });
                }
            }
        }
        if (swaps.empty()) return;

        if (swaps.size() > max_swaps) {
            std::partial_sort(swaps.begin(), swaps.begin() + max_swaps, swaps.end(),
                              [](const SwapJob & a, const SwapJob & b) { return a.gain > b.gain; });
        }

        auto find_slab = [](const SlabPool & sp, uint64_t bda, VkBuffer & out_buf, size_t & out_off, uint8_t ** out_map = nullptr) -> bool {
            for (const auto & b : sp.slabs) {
                if (bda >= b.bda && bda < b.bda + b.sz) {
                    out_buf = b.buf;
                    out_off = static_cast<size_t>(bda - b.bda);
                    if (out_map) *out_map = b.map ? (static_cast<uint8_t *>(b.map) + out_off) : nullptr;
                    return true;
                }
            }
            return false;
        };

        const size_t n_do = std::min<size_t>(swaps.size(), max_swaps);
        vkResetFences_(dev_, 1, &fence_);
        vkResetCommandBuffer_(cmd_, 0);
        VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer_(cmd_, &bi);

        // Single Phase: Copy ONLY hot HOST -> VRAM slot (0 D2H, 0 H2H!)
        for (size_t i = 0; i < n_do; ++i) {
            const auto & sw = swaps[i];
            const auto & sc = exp_slots_[static_cast<size_t>(sw.l) * kNumExperts + sw.e_cold];
            const auto & sh = exp_slots_[static_cast<size_t>(sw.l) * kNumExperts + sw.e_hot];
            VkBuffer vbg, vbd, hbg, hbd; size_t vog, vod, hog, hod;
            if (!find_slab(exp_vram_pool_, sc.vram_gu_bda, vbg, vog) ||
                !find_slab(exp_vram_pool_, sc.vram_dn_bda, vbd, vod) ||
                !find_slab(exp_host_pool_, sh.host_gu_bda, hbg, hog) ||
                !find_slab(exp_host_pool_, sh.host_dn_bda, hbd, hod)) continue;
            VkBufferCopy cg { hog, vog, sh.gu_bytes };
            VkBufferCopy cd { hod, vod, sh.dn_bytes };
            vkCmdCopyBuffer_(cmd_, hbg, vbg, 1, &cg);
            vkCmdCopyBuffer_(cmd_, hbd, vbd, 1, &cd);
        }

        vkEndCommandBuffer_(cmd_);
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
        vkQueueSubmit_(queue_, 1, &si, fence_);
        vkWaitForFences_(dev_, 1, &fence_, VK_TRUE, UINT64_MAX);

        // Refresh freed HOST slots directly from CPU model.tarkh weights + update ExpertDesc pointers!
        auto * tbl = static_cast<GpuExpertDesc *>(exp_table_buf_.map);
        for (size_t i = 0; i < n_do; ++i) {
            const auto & sw = swaps[i];
            const size_t ic = static_cast<size_t>(sw.l) * kNumExperts + sw.e_cold;
            const size_t ih = static_cast<size_t>(sw.l) * kNumExperts + sw.e_hot;
            auto & sc = exp_slots_[ic];
            auto & sh = exp_slots_[ih];
            const uint64_t v_gu = sc.vram_gu_bda, v_dn = sc.vram_dn_bda;
            const uint64_t h_gu = sh.host_gu_bda, h_dn = sh.host_dn_bda;

            VkBuffer hbg, hbd; size_t hog, hod;
            uint8_t * h_gu_map = nullptr, * h_dn_map = nullptr;
            if (!find_slab(exp_host_pool_, h_gu, hbg, hog, &h_gu_map) ||
                !find_slab(exp_host_pool_, h_dn, hbd, hod, &h_dn_map) ||
                !h_gu_map || !h_dn_map || !sc.cpu_gu_ptr || !sc.cpu_dn_ptr) continue;
            std::memcpy(h_gu_map, sc.cpu_gu_ptr, sc.gu_bytes);
            std::memcpy(h_dn_map, sc.cpu_dn_ptr, sc.dn_bytes);

            sc.in_vram = false;
            sc.host_gu_bda = h_gu;
            sc.host_dn_bda = h_dn;
            tbl[ic].gu_w = h_gu;
            tbl[ic].dn_w = h_dn;

            sh.in_vram = true;
            sh.vram_slot = sw.vslot;
            sh.vram_gu_bda = v_gu;
            sh.vram_dn_bda = v_dn;
            tbl[ih].gu_w = v_gu;
            tbl[ih].dn_w = v_dn;

            vram_owner_[static_cast<size_t>(sw.l) * vram_exp_per_layer_ + sw.vslot] = sw.e_hot;
            ++promotions_done_;
        }
    }

    bool alloc_scratch_and_io() {
        size_t off = 0;
        auto add = [&](size_t bytes) -> size_t {
            const size_t r = off;
            off += ((bytes + 255u) / 256u) * 256u;
            return r;
        };
        const size_t MB = kMaxB;
        off_res_hc_   = add(MB * HC_DIM_ * 4u);
        off_xn_       = add(MB * HC_DIM_ * 4u);
        off_lo_       = add(MB * LR_ * 4u);
        off_gate_     = add(MB * HC_DIM_ * 4u);
        off_inj_      = add(MB * 4u * 4u);
        off_cur_      = add(MB * H_ * 4u);
        off_bout_     = add(MB * H_ * 4u);
        off_a8_0_     = add(MB * 8192u);
        off_sc_0_     = add(MB * 4u);
        off_a8_1_     = add(MB * 8192u);
        off_sc_1_     = add(MB * 4u);
        off_a8_2_     = add(MB * 8192u);
        off_sc_2_     = add(MB * 4u);
        off_qkv_raw_  = add(MB * 8192u * 4u);
        off_qkv_conv_ = add(MB * 8192u * 4u);
        off_z_raw_    = add(MB * 4096u * 4u);
        off_ba_raw_   = add(MB * 64u * 4u);
        off_beta_     = add(MB * 32u * 4u);
        off_g_out_    = add(MB * 32u * 4u);
        off_ssm_y_    = add(MB * 4096u * 4u);
        off_gqa_k_    = add(MB * 512u * 4u);
        off_gqa_v_    = add(MB * 512u * 4u);
        off_q_qd_     = add(MB * 16u * 8u * 4u);
        off_q_qq_     = add(MB * 16u * 256u);
        off_rlog_     = add(MB * 256u * 4u);
        off_act_exp_  = add(256u * 4u);
        off_meta_     = add(1280u * 4u);
        off_rw_       = add(64u * 4u);
        off_ind_      = add(64u * 4u);
        off_moe_gu_   = add(64u * 1024u * 4u);
        off_moe_a8_   = add(64u * 512u);
        off_moe_sc_   = add(64u * 4u);
        off_moe_dn_   = add(64u * 2048u * 4u);
        off_sh_gu_    = add(MB * 1024u * 4u);
        off_sh_a8_    = add(MB * 512u);
        off_sh_sc_    = add(MB * 4u);
        off_sh_out_   = add(MB * 2048u * 4u);
        off_sh_g_     = add(MB * 4u);
        off_ple_emb_  = add(MB * H_ * 4u);
        off_ple_key_  = add(MB * HC_DIM_ * 4u);
        off_ple_val_  = add(MB * H_ * 4u);
        off_ple_gat_  = add(MB * HC_DIM_ * 4u);
        off_ple_nrm_  = add(MB * HC_DIM_ * 4u);
        off_hidden_   = add(MB * H_ * 4u);
        off_taps_     = add(MB * static_cast<size_t>(kMaxTaps) * H_ * 4u);

        if (!alloc_buf(off, true, false, scratch_buf_, /*indirect=*/true)) return false;

        const size_t logits_bytes = static_cast<size_t>(kMaxB) * lm_head_N_ * 4u;
        if (!alloc_buf(logits_bytes, true, false, logits_dev_buf_)) return false;

        const size_t up_bytes = static_cast<size_t>(kMaxB) * (HC_DIM_ + H_) * 4u + 256u;
        if (!alloc_buf(up_bytes, is_uma_, /*cached=*/false, upload_buf_)) return false;

        const size_t rb_bytes = static_cast<size_t>(kMaxB) * (HC_DIM_ + H_ + static_cast<size_t>(kMaxTaps) * H_ + lm_head_N_) * 4u + 1024u;
        // CRITICAL: HOST_CACHED readback buffer for >20 GB/s CPU reads!
        if (!alloc_buf(rb_bytes, is_uma_, /*cached=*/true, readback_buf_)) return false;
        return true;
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mp_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mp_.memoryTypes[i].propertyFlags & req) == req) return i;
        }
        return UINT32_MAX;
    }

    bool alloc_buf(size_t sz, bool prefer_vram, bool prefer_cached, Buf & out, bool indirect = false) {
        out = {};
        out.sz = std::max<size_t>(64u, ((sz + 63u) / 64u) * 64u);
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (indirect) usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

        VkBufferCreateInfo bci { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, out.sz, usage, VK_SHARING_MODE_EXCLUSIVE };
        if (vkCreateBuffer_(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr {};
        vkGetBufferMemoryRequirements_(dev_, out.buf, &mr);

        uint32_t mt = UINT32_MAX;
        if (prefer_vram && is_uma_) {
            if (prefer_cached) {
                mt = find_mem_type(mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
            if (mt == UINT32_MAX) {
                mt = find_mem_type(mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
        } else if (prefer_vram) {
            mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        } else {
            if (prefer_cached) {
                mt = find_mem_type(mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
            if (mt == UINT32_MAX) {
                mt = find_mem_type(mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
        }
        if (mt == UINT32_MAX) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }

        VkMemoryAllocateFlagsInfo afi { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0 };
        VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, mt };
        if (vkAllocateMemory_(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }
        if (vkBindBufferMemory_(dev_, out.buf, out.mem, 0) != VK_SUCCESS) {
            free_buf(out);
            return false;
        }
        out.device_local = ((mp_.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0);
        out.mt_idx = mt;
        if (mp_.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            if (vkMapMemory_(dev_, out.mem, 0, out.sz, 0, &out.map) != VK_SUCCESS) {
                free_buf(out);
                return false;
            }
        }
        VkBufferDeviceAddressInfo bdai { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, out.buf };
        out.bda = vkGetBufferDeviceAddress_(dev_, &bdai);
        return out.bda != 0;
    }

    void free_buf(Buf & b) {
        if (b.buf && vkDestroyBuffer_) vkDestroyBuffer_(dev_, b.buf, nullptr);
        if (b.mem && vkFreeMemory_) vkFreeMemory_(dev_, b.mem, nullptr);
        b = {};
    }

    void copy_buf_sync(const Buf & src, size_t src_off, const Buf & dst, size_t dst_off, size_t nbytes) {
        vkResetFences_(dev_, 1, &fence_);
        vkResetCommandBuffer_(cmd_, 0);
        VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer_(cmd_, &bi);
        VkBufferCopy c { src_off, dst_off, nbytes };
        vkCmdCopyBuffer_(cmd_, src.buf, dst.buf, 1, &c);
        vkEndCommandBuffer_(cmd_);
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
        vkQueueSubmit_(queue_, 1, &si, fence_);
        vkWaitForFences_(dev_, 1, &fence_, VK_TRUE, UINT64_MAX);
    }

    void upload_via_stage(const Buf & dst, size_t dst_off, const void * src, size_t nbytes) {
        const auto * p = static_cast<const uint8_t *>(src);
        size_t done = 0;
        while (done < nbytes) {
            const size_t ch = std::min(stage_.sz, nbytes - done);
            std::memcpy(stage_.map, p + done, ch);
            copy_buf_sync(stage_, 0, dst, dst_off + done, ch);
            done += ch;
        }
    }

    bool make_pipe_with_pl(const uint32_t * spv, size_t sz, VkPipelineLayout pl, VkPipeline & pipe) {
        VkShaderModuleCreateInfo smci { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, spv };
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule_(dev_, &smci, nullptr, &sm) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo cpci {
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
            { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr },
            pl, VK_NULL_HANDLE, 0
        };
        VkResult r = vkCreateComputePipelines_(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
        vkDestroyShaderModule_(dev_, sm, nullptr);
        return r == VK_SUCCESS;
    }

    bool make_pipe(const uint32_t * spv, size_t sz, uint32_t pc_bytes, VkPipelineLayout & pl, VkPipeline & pipe) {
        VkPushConstantRange pcr { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes };
        VkPipelineLayoutCreateInfo plci { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr };
        if (vkCreatePipelineLayout_(dev_, &plci, nullptr, &pl) != VK_SUCCESS) return false;
        return make_pipe_with_pl(spv, sz, pl, pipe);
    }

    bool create_pipelines() {
        using namespace qc::vk_qwen4_spv;
        const bool w64 = (subgroup_size_ >= 64u);
        // Empirically tuned on live Adreno 750 (S24 Ultra) & RTX 3070:
        // - TVQ2 & TVQ2p5: R=1 W32 (RED8, 0-ULP on wave64!) beats R=2 W64 by +8..31% (less reg spill!)
        // - TVQ3: W64 wins at B=1 (25.6 vs 23.1 GB/s), R=1 W32 wins at B>=5 (+29% on lm_head!)
        // - TVQ4 & 4D-VQ (STVQ2_4D / STVQ1p75_4D / TVQ1p5_4D): W64 wins by +35..60%!
        return make_pipe(kSpvVkTvq2Gemv, kSpvVkTvq2GemvSize, sizeof(PcTvq2), pl_tvq2_, pipe_tvq2_) &&
               make_pipe_with_pl(kSpvVkTvq2GemvB1, kSpvVkTvq2GemvB1Size, pl_tvq2_, pipe_tvq2_b1_) &&
               make_pipe_with_pl(kSpvVkTvq2GemvB5, kSpvVkTvq2GemvB5Size, pl_tvq2_, pipe_tvq2_b5_) &&
               make_pipe_with_pl(kSpvVkTvq2GemvK512B1, kSpvVkTvq2GemvK512B1Size,         pl_tvq2_,             pipe_tvq2_k512_b1_) &&
               make_pipe_with_pl(kSpvVkTvq2GemvK512B5, kSpvVkTvq2GemvK512B5Size,         pl_tvq2_,             pipe_tvq2_k512_b5_) &&
               make_pipe_with_pl(kSpvVkTvq2GemvK512B8, kSpvVkTvq2GemvK512B8Size,         pl_tvq2_,             pipe_tvq2_k512_b8_) &&
               make_pipe(kSpvVkTvq2p5Gemv, kSpvVkTvq2p5GemvSize, sizeof(PcTvq2), pl_tvq2p5_, pipe_tvq2p5_) &&
               make_pipe_with_pl(kSpvVkTvq2p5GemvB1, kSpvVkTvq2p5GemvB1Size, pl_tvq2p5_, pipe_tvq2p5_b1_) &&
               make_pipe_with_pl(kSpvVkTvq2p5GemvB5, kSpvVkTvq2p5GemvB5Size, pl_tvq2p5_, pipe_tvq2p5_b5_) &&
               make_pipe_with_pl(kSpvVkTvq2p5GemvK512B1, kSpvVkTvq2p5GemvK512B1Size,     pl_tvq2p5_,           pipe_tvq2p5_k512_b1_) &&
               make_pipe_with_pl(kSpvVkTvq2p5GemvK512B5, kSpvVkTvq2p5GemvK512B5Size,     pl_tvq2p5_,           pipe_tvq2p5_k512_b5_) &&
               make_pipe_with_pl(kSpvVkTvq2p5GemvK512B8, kSpvVkTvq2p5GemvK512B8Size,     pl_tvq2p5_,           pipe_tvq2p5_k512_b8_) &&
               make_pipe_with_pl(kSpvVkTvq2p5GemvK256B1, kSpvVkTvq2p5GemvK256B1Size,     pl_tvq2p5_,           pipe_tvq2p5_k256_b1_) &&
               make_pipe_with_pl(kSpvVkTvq2p5GemvK256B5, kSpvVkTvq2p5GemvK256B5Size,     pl_tvq2p5_,           pipe_tvq2p5_k256_b5_) &&
               make_pipe_with_pl(kSpvVkTvq2p5GemvK256B8, kSpvVkTvq2p5GemvK256B8Size,     pl_tvq2p5_,           pipe_tvq2p5_k256_b8_) &&
               make_pipe(kSpvVkTvq3Gemv, kSpvVkTvq3GemvSize, sizeof(PcTvq2), pl_tvq3_, pipe_tvq3_) &&
               make_pipe_with_pl(w64 ? kSpvVkTvq3GemvB1W64 : kSpvVkTvq3GemvB1,
                                 w64 ? kSpvVkTvq3GemvB1W64Size : kSpvVkTvq3GemvB1Size,
                                 pl_tvq3_, pipe_tvq3_b1_) &&
               make_pipe_with_pl(kSpvVkTvq3GemvB5, kSpvVkTvq3GemvB5Size, pl_tvq3_, pipe_tvq3_b5_) &&
               make_pipe_with_pl(kSpvVkTvq3GemvK512B1,   kSpvVkTvq3GemvK512B1Size,       pl_tvq3_,             pipe_tvq3_k512_b1_) &&
               make_pipe_with_pl(kSpvVkTvq3GemvK512B5,   kSpvVkTvq3GemvK512B5Size,       pl_tvq3_,             pipe_tvq3_k512_b5_) &&
               make_pipe_with_pl(kSpvVkTvq3GemvK512B8,   kSpvVkTvq3GemvK512B8Size,       pl_tvq3_,             pipe_tvq3_k512_b8_) &&
               make_pipe_with_pl(kSpvVkTvq3GemvK256B1,   kSpvVkTvq3GemvK256B1Size,       pl_tvq3_,             pipe_tvq3_k256_b1_) &&
               make_pipe_with_pl(kSpvVkTvq3GemvK256B5,   kSpvVkTvq3GemvK256B5Size,       pl_tvq3_,             pipe_tvq3_k256_b5_) &&
               make_pipe_with_pl(kSpvVkTvq3GemvK256B8,   kSpvVkTvq3GemvK256B8Size,       pl_tvq3_,             pipe_tvq3_k256_b8_) &&
               make_pipe(w64 ? kSpvVkTvq4GemvW64 : kSpvVkTvq4Gemv,
                         w64 ? kSpvVkTvq4GemvW64Size : kSpvVkTvq4GemvSize,
                         sizeof(PcTvq2), pl_tvq4_, pipe_tvq4_) &&
               make_pipe_with_pl(w64 ? kSpvVkTvq4GemvB1W64 : kSpvVkTvq4GemvB1,
                                 w64 ? kSpvVkTvq4GemvB1W64Size : kSpvVkTvq4GemvB1Size,
                                 pl_tvq4_, pipe_tvq4_b1_) &&
               make_pipe_with_pl(w64 ? kSpvVkTvq4GemvB5W64 : kSpvVkTvq4GemvB5,
                                 w64 ? kSpvVkTvq4GemvB5W64Size : kSpvVkTvq4GemvB5Size,
                                 pl_tvq4_, pipe_tvq4_b5_) &&
               make_pipe_with_pl(kSpvVkTvq4GemvK512B1,   kSpvVkTvq4GemvK512B1Size,       pl_tvq4_,             pipe_tvq4_k512_b1_) &&
               make_pipe_with_pl(kSpvVkTvq4GemvK512B5,   kSpvVkTvq4GemvK512B5Size,       pl_tvq4_,             pipe_tvq4_k512_b5_) &&
               make_pipe_with_pl(kSpvVkTvq4GemvK512B8,   kSpvVkTvq4GemvK512B8Size,       pl_tvq4_,             pipe_tvq4_k512_b8_) &&
               make_pipe_with_pl(kSpvVkTvq4GemvK256B1,   kSpvVkTvq4GemvK256B1Size,       pl_tvq4_,             pipe_tvq4_k256_b1_) &&
               make_pipe_with_pl(kSpvVkTvq4GemvK256B5,   kSpvVkTvq4GemvK256B5Size,       pl_tvq4_,             pipe_tvq4_k256_b5_) &&
               make_pipe_with_pl(kSpvVkTvq4GemvK256B8,   kSpvVkTvq4GemvK256B8Size,       pl_tvq4_,             pipe_tvq4_k256_b8_) &&
               make_pipe(w64 ? kSpvVkStvq24dGemvW64 : kSpvVkStvq24dGemv,
                         w64 ? kSpvVkStvq24dGemvW64Size : kSpvVkStvq24dGemvSize,
                         sizeof(PcTvq2), pl_stvq2_4d_, pipe_stvq2_4d_) &&
               make_pipe_with_pl(w64 ? kSpvVkStvq24dGemvB1W64 : kSpvVkStvq24dGemvB1,
                                 w64 ? kSpvVkStvq24dGemvB1W64Size : kSpvVkStvq24dGemvB1Size,
                                 pl_stvq2_4d_, pipe_stvq2_4d_b1_) &&
               make_pipe_with_pl(w64 ? kSpvVkStvq24dGemvB5W64 : kSpvVkStvq24dGemvB5,
                                 w64 ? kSpvVkStvq24dGemvB5W64Size : kSpvVkStvq24dGemvB5Size,
                                 pl_stvq2_4d_, pipe_stvq2_4d_b5_) &&
               make_pipe_with_pl(kSpvVkStvq24dGemvK512B1, kSpvVkStvq24dGemvK512B1Size,   pl_stvq2_4d_,         pipe_stvq2_4d_k512_b1_) &&
               make_pipe_with_pl(kSpvVkStvq24dGemvK512B5, kSpvVkStvq24dGemvK512B5Size,   pl_stvq2_4d_,         pipe_stvq2_4d_k512_b5_) &&
               make_pipe_with_pl(kSpvVkStvq24dGemvK512B8, kSpvVkStvq24dGemvK512B8Size,   pl_stvq2_4d_,         pipe_stvq2_4d_k512_b8_) &&
               make_pipe_with_pl(kSpvVkStvq24dGemvK256B1, kSpvVkStvq24dGemvK256B1Size,   pl_stvq2_4d_,         pipe_stvq2_4d_k256_b1_) &&
               make_pipe_with_pl(kSpvVkStvq24dGemvK256B5, kSpvVkStvq24dGemvK256B5Size,   pl_stvq2_4d_,         pipe_stvq2_4d_k256_b5_) &&
               make_pipe_with_pl(kSpvVkStvq24dGemvK256B8, kSpvVkStvq24dGemvK256B8Size,   pl_stvq2_4d_,         pipe_stvq2_4d_k256_b8_) &&
               make_pipe(w64 ? kSpvVkStvq1754dGemvW64 : kSpvVkStvq1754dGemv,
                         w64 ? kSpvVkStvq1754dGemvW64Size : kSpvVkStvq1754dGemvSize,
                         sizeof(PcTvq2), pl_stvq175_4d_, pipe_stvq175_4d_) &&
               make_pipe_with_pl(w64 ? kSpvVkStvq1754dGemvB1W64 : kSpvVkStvq1754dGemvB1,
                                 w64 ? kSpvVkStvq1754dGemvB1W64Size : kSpvVkStvq1754dGemvB1Size,
                                 pl_stvq175_4d_, pipe_stvq175_4d_b1_) &&
               make_pipe_with_pl(w64 ? kSpvVkStvq1754dGemvB5W64 : kSpvVkStvq1754dGemvB5,
                                 w64 ? kSpvVkStvq1754dGemvB5W64Size : kSpvVkStvq1754dGemvB5Size,
                                 pl_stvq175_4d_, pipe_stvq175_4d_b5_) &&
               make_pipe_with_pl(kSpvVkStvq1754dGemvK512B1, kSpvVkStvq1754dGemvK512B1Size, pl_stvq175_4d_,     pipe_stvq175_4d_k512_b1_) &&
               make_pipe_with_pl(kSpvVkStvq1754dGemvK512B5, kSpvVkStvq1754dGemvK512B5Size, pl_stvq175_4d_,     pipe_stvq175_4d_k512_b5_) &&
               make_pipe_with_pl(kSpvVkStvq1754dGemvK512B8, kSpvVkStvq1754dGemvK512B8Size, pl_stvq175_4d_,     pipe_stvq175_4d_k512_b8_) &&
               make_pipe_with_pl(kSpvVkStvq1754dGemvK256B1, kSpvVkStvq1754dGemvK256B1Size, pl_stvq175_4d_,     pipe_stvq175_4d_k256_b1_) &&
               make_pipe_with_pl(kSpvVkStvq1754dGemvK256B5, kSpvVkStvq1754dGemvK256B5Size, pl_stvq175_4d_,     pipe_stvq175_4d_k256_b5_) &&
               make_pipe_with_pl(kSpvVkStvq1754dGemvK256B8, kSpvVkStvq1754dGemvK256B8Size, pl_stvq175_4d_,     pipe_stvq175_4d_k256_b8_) &&
               make_pipe(w64 ? kSpvVkTvq154dGemvW64 : kSpvVkTvq154dGemv,
                         w64 ? kSpvVkTvq154dGemvW64Size : kSpvVkTvq154dGemvSize,
                         sizeof(PcTvq2), pl_tvq15_4d_, pipe_tvq15_4d_) &&
               make_pipe_with_pl(w64 ? kSpvVkTvq154dGemvB1W64 : kSpvVkTvq154dGemvB1,
                                 w64 ? kSpvVkTvq154dGemvB1W64Size : kSpvVkTvq154dGemvB1Size,
                                 pl_tvq15_4d_, pipe_tvq15_4d_b1_) &&
               make_pipe_with_pl(w64 ? kSpvVkTvq154dGemvB5W64 : kSpvVkTvq154dGemvB5,
                                 w64 ? kSpvVkTvq154dGemvB5W64Size : kSpvVkTvq154dGemvB5Size,
                                 pl_tvq15_4d_, pipe_tvq15_4d_b5_) &&
               make_pipe_with_pl(kSpvVkTvq154dGemvK512B1, kSpvVkTvq154dGemvK512B1Size,   pl_tvq15_4d_,         pipe_tvq15_4d_k512_b1_) &&
               make_pipe_with_pl(kSpvVkTvq154dGemvK512B5, kSpvVkTvq154dGemvK512B5Size,   pl_tvq15_4d_,         pipe_tvq15_4d_k512_b5_) &&
               make_pipe_with_pl(kSpvVkTvq154dGemvK512B8, kSpvVkTvq154dGemvK512B8Size,   pl_tvq15_4d_,         pipe_tvq15_4d_k512_b8_) &&
               make_pipe_with_pl(kSpvVkTvq154dGemvK256B1, kSpvVkTvq154dGemvK256B1Size,   pl_tvq15_4d_,         pipe_tvq15_4d_k256_b1_) &&
               make_pipe_with_pl(kSpvVkTvq154dGemvK256B5, kSpvVkTvq154dGemvK256B5Size,   pl_tvq15_4d_,         pipe_tvq15_4d_k256_b5_) &&
               make_pipe_with_pl(kSpvVkTvq154dGemvK256B8, kSpvVkTvq154dGemvK256B8Size,   pl_tvq15_4d_,         pipe_tvq15_4d_k256_b8_) &&
               make_pipe(kSpvVkTvq152dGemv, kSpvVkTvq152dGemvSize, sizeof(PcTvq2), pl_tvq15_2d_, pipe_tvq15_2d_) &&
               make_pipe_with_pl(kSpvVkTvq152dGemvB1, kSpvVkTvq152dGemvB1Size, pl_tvq15_2d_, pipe_tvq15_2d_b1_) &&
               make_pipe_with_pl(kSpvVkTvq152dGemvB5, kSpvVkTvq152dGemvB5Size, pl_tvq15_2d_, pipe_tvq15_2d_b5_) &&
               make_pipe_with_pl(kSpvVkTvq152dGemvK512B1, kSpvVkTvq152dGemvK512B1Size,   pl_tvq15_2d_,         pipe_tvq15_2d_k512_b1_) &&
               make_pipe_with_pl(kSpvVkTvq152dGemvK512B5, kSpvVkTvq152dGemvK512B5Size,   pl_tvq15_2d_,         pipe_tvq15_2d_k512_b5_) &&
               make_pipe_with_pl(kSpvVkTvq152dGemvK512B8, kSpvVkTvq152dGemvK512B8Size,   pl_tvq15_2d_,         pipe_tvq15_2d_k512_b8_) &&
               make_pipe_with_pl(kSpvVkTvq152dGemvK256B1, kSpvVkTvq152dGemvK256B1Size,   pl_tvq15_2d_,         pipe_tvq15_2d_k256_b1_) &&
               make_pipe_with_pl(kSpvVkTvq152dGemvK256B5, kSpvVkTvq152dGemvK256B5Size,   pl_tvq15_2d_,         pipe_tvq15_2d_k256_b5_) &&
               make_pipe_with_pl(kSpvVkTvq152dGemvK256B8, kSpvVkTvq152dGemvK256B8Size,   pl_tvq15_2d_,         pipe_tvq15_2d_k256_b8_) &&
               make_pipe(kSpvVkExactGemv,              kSpvVkExactGemvSize,              sizeof(PcExact),      pl_exact_,       pipe_exact_) &&
               make_pipe_with_pl(kSpvVkExactGemvB1,    kSpvVkExactGemvB1Size,            pl_exact_,            pipe_exact_b1_) &&
               make_pipe_with_pl(kSpvVkExactGemvB5,    kSpvVkExactGemvB5Size,            pl_exact_,            pipe_exact_b5_) &&
               make_pipe(w64 ? kSpvVkQuantA8W64 : kSpvVkQuantA8,
                         w64 ? kSpvVkQuantA8W64Size : kSpvVkQuantA8Size,
                         sizeof(PcQuantA8), pl_quant_a8_, pipe_quant_a8_) &&
               make_pipe(kSpvVkHcOps,                  kSpvVkHcOpsSize,                  sizeof(PcHc),         pl_hc_,          pipe_hc_) &&
               make_pipe(kSpvVkPleOps,                 kSpvVkPleOpsSize,                 sizeof(PcPle),        pl_ple_,         pipe_ple_) &&
               make_pipe(kSpvVkDeltanetConvNorm,       kSpvVkDeltanetConvNormSize,       sizeof(PcDnConv),     pl_dn_conv_,     pipe_dn_conv_) &&
               make_pipe(kSpvVkDeltanetChunkWy,        kSpvVkDeltanetChunkWySize,        sizeof(PcDnWy),       pl_dn_wy_,       pipe_dn_wy_) &&
               make_pipe_with_pl(kSpvVkDeltanetChunkWyB1U1,   kSpvVkDeltanetChunkWyB1U1Size,   pl_dn_wy_,      pipe_dn_wy_b1_u1_) &&
               make_pipe_with_pl(kSpvVkDeltanetChunkWyB1U0,   kSpvVkDeltanetChunkWyB1U0Size,   pl_dn_wy_,      pipe_dn_wy_b1_u0_) &&
               make_pipe_with_pl(kSpvVkDeltanetChunkWyB5U0,   kSpvVkDeltanetChunkWyB5U0Size,   pl_dn_wy_,      pipe_dn_wy_b5_u0_) &&
               make_pipe_with_pl(kSpvVkDeltanetChunkWyB6U0,   kSpvVkDeltanetChunkWyB6U0Size,   pl_dn_wy_,      pipe_dn_wy_b6_u0_) &&
               make_pipe_with_pl(kSpvVkDeltanetChunkWyCommit, kSpvVkDeltanetChunkWyCommitSize, pl_dn_wy_,      pipe_dn_wy_commit_) &&
               make_pipe(kSpvVkGqaPrepKv,              kSpvVkGqaPrepKvSize,              sizeof(PcGqaPrep),    pl_gqa_prep_,    pipe_gqa_prep_) &&
               make_pipe(kSpvVkGqaAttn,                kSpvVkGqaAttnSize,                sizeof(PcGqaAttn),    pl_gqa_attn_,    pipe_gqa_attn_) &&
               make_pipe(w64 ? kSpvVkMoeRouterTopkW64 : kSpvVkMoeRouterTopk,
                         w64 ? kSpvVkMoeRouterTopkW64Size : kSpvVkMoeRouterTopkSize,
                         sizeof(PcRouterTopk), pl_router_topk_, pipe_router_topk_) &&
               make_pipe(w64 ? kSpvVkMoeSwigluA8W64 : kSpvVkMoeSwigluA8,
                         w64 ? kSpvVkMoeSwigluA8W64Size : kSpvVkMoeSwigluA8Size,
                         sizeof(PcSwiglu), pl_swiglu_, pipe_swiglu_) &&
               make_pipe(kSpvVkMoeReduce,              kSpvVkMoeReduceSize,              sizeof(PcMoeRed),     pl_moe_red_,     pipe_moe_red_);
    }

    inline void cmd_barrier() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void cmd_barrier_with_indirect() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT };
        vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void cmd_barrier_transfer_to_compute() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void cmd_barrier_compute_to_transfer() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_TRANSFER_READ_BIT };
        vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void cmd_barrier_compute_to_host() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_HOST_READ_BIT };
        vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void cmd_barrier_transfer_to_transfer() {
        VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT };
        vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void * lib_ = nullptr;
    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t qfam_ = 0;
    VkCommandPool cpool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp_{};
    PFN_vkGetInstanceProcAddr gipa_ = nullptr;
    PFN_vkGetDeviceProcAddr gdpa_ = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 getMemProps2_ = nullptr;

    PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
    PFN_vkMapMemory vkMapMemory_ = nullptr;
    PFN_vkGetBufferDeviceAddress vkGetBufferDeviceAddress_ = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule_ = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule_ = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout_ = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout_ = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines_ = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline_ = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool_ = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool_ = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers_ = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer_ = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer_ = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer_ = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline_ = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants_ = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch_ = nullptr;
    PFN_vkCmdDispatchIndirect vkCmdDispatchIndirect_ = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier_ = nullptr;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer_ = nullptr;
    PFN_vkCreateFence vkCreateFence_ = nullptr;
    PFN_vkDestroyFence vkDestroyFence_ = nullptr;
    PFN_vkResetFences vkResetFences_ = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
    PFN_vkWaitForFences vkWaitForFences_ = nullptr;
    PFN_vkDeviceWaitIdle vkDeviceWaitIdle_ = nullptr;

    VkPipelineLayout pl_tvq2_{}, pl_tvq2p5_{}, pl_tvq3_{}, pl_tvq4_{}, pl_stvq2_4d_{}, pl_stvq175_4d_{}, pl_tvq15_4d_{}, pl_tvq15_2d_{}, pl_exact_{}, pl_quant_a8_{};
    VkPipelineLayout pl_hc_{}, pl_ple_{}, pl_dn_conv_{}, pl_dn_wy_{};
    VkPipelineLayout pl_gqa_prep_{}, pl_gqa_attn_{}, pl_router_topk_{}, pl_swiglu_{}, pl_moe_red_{};
    VkPipeline pipe_tvq2_{}, pipe_tvq2_b1_{}, pipe_tvq2_b5_{}, pipe_tvq2_k512_b1_{}, pipe_tvq2_k512_b5_{}, pipe_tvq2_k512_b8_{};
    VkPipeline pipe_tvq2p5_{}, pipe_tvq2p5_b1_{}, pipe_tvq2p5_b5_{};
    VkPipeline pipe_tvq2p5_k512_b1_{}, pipe_tvq2p5_k512_b5_{}, pipe_tvq2p5_k512_b8_{};
    VkPipeline pipe_tvq2p5_k256_b1_{}, pipe_tvq2p5_k256_b5_{}, pipe_tvq2p5_k256_b8_{};
    VkPipeline pipe_tvq3_{}, pipe_tvq3_b1_{}, pipe_tvq3_b5_{};
    VkPipeline pipe_tvq3_k512_b1_{}, pipe_tvq3_k512_b5_{}, pipe_tvq3_k512_b8_{};
    VkPipeline pipe_tvq3_k256_b1_{}, pipe_tvq3_k256_b5_{}, pipe_tvq3_k256_b8_{};
    VkPipeline pipe_tvq4_{}, pipe_tvq4_b1_{}, pipe_tvq4_b5_{};
    VkPipeline pipe_tvq4_k512_b1_{}, pipe_tvq4_k512_b5_{}, pipe_tvq4_k512_b8_{};
    VkPipeline pipe_tvq4_k256_b1_{}, pipe_tvq4_k256_b5_{}, pipe_tvq4_k256_b8_{};
    VkPipeline pipe_stvq2_4d_{}, pipe_stvq2_4d_b1_{}, pipe_stvq2_4d_b5_{};
    VkPipeline pipe_stvq2_4d_k512_b1_{}, pipe_stvq2_4d_k512_b5_{}, pipe_stvq2_4d_k512_b8_{};
    VkPipeline pipe_stvq2_4d_k256_b1_{}, pipe_stvq2_4d_k256_b5_{}, pipe_stvq2_4d_k256_b8_{};
    VkPipeline pipe_stvq175_4d_{}, pipe_stvq175_4d_b1_{}, pipe_stvq175_4d_b5_{};
    VkPipeline pipe_stvq175_4d_k512_b1_{}, pipe_stvq175_4d_k512_b5_{}, pipe_stvq175_4d_k512_b8_{};
    VkPipeline pipe_stvq175_4d_k256_b1_{}, pipe_stvq175_4d_k256_b5_{}, pipe_stvq175_4d_k256_b8_{};
    VkPipeline pipe_tvq15_4d_{}, pipe_tvq15_4d_b1_{}, pipe_tvq15_4d_b5_{};
    VkPipeline pipe_tvq15_4d_k512_b1_{}, pipe_tvq15_4d_k512_b5_{}, pipe_tvq15_4d_k512_b8_{};
    VkPipeline pipe_tvq15_4d_k256_b1_{}, pipe_tvq15_4d_k256_b5_{}, pipe_tvq15_4d_k256_b8_{};
    VkPipeline pipe_tvq15_2d_{}, pipe_tvq15_2d_b1_{}, pipe_tvq15_2d_b5_{};
    VkPipeline pipe_tvq15_2d_k512_b1_{}, pipe_tvq15_2d_k512_b5_{}, pipe_tvq15_2d_k512_b8_{};
    VkPipeline pipe_tvq15_2d_k256_b1_{}, pipe_tvq15_2d_k256_b5_{}, pipe_tvq15_2d_k256_b8_{};
    VkPipeline pipe_exact_{}, pipe_exact_b1_{}, pipe_exact_b5_{};
    VkPipeline pipe_quant_a8_{}, pipe_hc_{}, pipe_ple_{}, pipe_dn_conv_{};
    VkPipeline pipe_dn_wy_{}, pipe_dn_wy_b1_u1_{}, pipe_dn_wy_b1_u0_{}, pipe_dn_wy_b5_u0_{}, pipe_dn_wy_b6_u0_{}, pipe_dn_wy_commit_{};
    VkPipeline pipe_gqa_prep_{}, pipe_gqa_attn_{}, pipe_router_topk_{}, pipe_swiglu_{}, pipe_moe_red_{};

    bool dev_ready_ = false;
    bool ready_ = false;
    bool is_uma_ = false;
    bool has_mem_budget_ = false;
    bool has_dp4a_ext_ = false;
    bool has_ext_host_mem_ = false;
    size_t host_mem_align_ = 4096u;
#if defined(VK_EXT_external_memory_host)
    PFN_vkGetMemoryHostPointerPropertiesEXT vkGetMemoryHostPointerPropertiesEXT_ = nullptr;
#endif
    std::vector<ImportedSlice> imported_slices_;
    uint32_t subgroup_size_ = 0;
    std::string dev_name_;

    int n_layer_ = 40;
    uint32_t H_ = 2048, HC_ = 4, HC_DIM_ = 8192, LR_ = 256;
    int V_ = 248320, E_ = 256, K_train_ = 8;
    uint32_t MI_ = 512, SI_ = 512;
    float rms_eps_ = 1e-6f;
    bool norm_topk_prob_ = true;
    bool has_ple_ = false;
    uint32_t ple_kern_ = 4, ple_dil_ = 3, ple_ring_len_ = 10;
    bool has_hc_head_ = true;
    int max_ctx_ = 4096;
    bool kv_v_q4_ = false;
    int df2_n_taps_ = 0;
    bool df2_tap_block_input_ = false;
    std::vector<int> df2_tap_slot_;

    SlabPool dense_pool_, exp_vram_pool_, exp_host_pool_;
    std::vector<LayerGpu> layers_gpu_;
    uint64_t rope_inv_bda_ = 0;
    uint64_t hc_head_norm_bda_ = 0;
    MatGpu hc_head_down_, hc_head_up_;
    qc::tarkh::TvqCode lm_head_code_ = qc::tarkh::TvqCode::TVQ3;
    uint32_t lm_head_K_ = 2048, lm_head_N_ = 248320, lm_head_rot_ = 256;
    float lm_head_unit_ = 1.0f;
    uint64_t lm_head_cb_bda_ = 0, lm_head_perm_bda_ = 0, lm_head_sign_bda_ = 0;
    LmChunk lm_chunk_[4];
    int lm_n_chunks_ = 2;

    uint64_t dn_table_bda_ = 0, gqa_table_bda_ = 0;
    Buf dn_state_buf_, dn_conv_buf_, dn_spec_buf_;
    Buf ple_hist_buf_, ple_spec_buf_;
    std::vector<Buf> kv_layer_bufs_;
    Buf exp_table_buf_, exp_hit_buf_;
    Buf miss_buf_, chunk_res_hc_buf_, uma_stage_buf_;
    std::vector<GpuExpertDesc> exp_table_host_;
    std::vector<ExpSlotInfo> exp_slots_;
    std::vector<int> vram_owner_;
    std::vector<uint64_t> layer_vram_slot_gu_, layer_vram_slot_dn_;
    std::vector<uint8_t *> layer_vram_slot_gu_map_, layer_vram_slot_dn_map_;
    std::vector<VkBuffer> layer_vram_slot_gu_buf_, layer_vram_slot_dn_buf_;
    std::vector<size_t> layer_vram_slot_gu_off_, layer_vram_slot_dn_off_;
    std::vector<uint64_t> slot_use_tick_, slot_pin_gen_;
    std::vector<uint32_t> uma_hits_before_;
    std::vector<std::thread> pread_workers_;
    std::mutex pread_mtx_;
    std::condition_variable pread_cv_, pread_done_cv_;
    std::vector<PreadTask> * pread_tasks_ = nullptr;
    std::atomic<size_t> pread_next_{0};
    std::atomic<uint32_t> pread_rem_{0};
    uint64_t pread_gen_ = 0;
    bool pread_stop_ = false;
    int model_fd_ = -1;
    const uint8_t * host_file_base_ = nullptr;
    size_t host_file_size_ = 0;
    bool uma_quanta_pool_ = false;
    uint64_t uma_tick_ = 0, uma_chunk_gen_ = 0;
    uint64_t uma_chunks_run_ = 0, uma_chunk_replays_ = 0, uma_misses_promoted_ = 0;
    uint64_t last_round_uma_replays_ = 999, uma_last_fadv_promos_ = 0;
    uint32_t uma_consec_zero_rds_ = 0;
    double prof_uma_pread_ms_ = 0.0;
    int vram_exp_per_layer_ = 0, total_vram_experts_ = 0, total_host_experts_ = 0;
    uint64_t decode_rounds_ = 0, promotions_done_ = 0;
    int prof_enabled_ = 0;
    double prof_gpu_ms_ = 0.0, prof_head_gpu_ms_ = 0.0, prof_rb_ms_ = 0.0, prof_promo_ms_ = 0.0;

    Buf scratch_buf_, logits_dev_buf_, upload_buf_, readback_buf_, stage_;
    size_t off_res_hc_{}, off_xn_{}, off_lo_{}, off_gate_{}, off_inj_{}, off_cur_{}, off_bout_{};
    size_t off_a8_0_{}, off_sc_0_{}, off_a8_1_{}, off_sc_1_{}, off_a8_2_{}, off_sc_2_{};
    size_t off_qkv_raw_{}, off_qkv_conv_{}, off_z_raw_{}, off_ba_raw_{}, off_beta_{}, off_g_out_{}, off_ssm_y_{};
    size_t off_gqa_k_{}, off_gqa_v_{}, off_q_qd_{}, off_q_qq_{};
    size_t off_rlog_{}, off_act_exp_{}, off_meta_{}, off_rw_{}, off_ind_{};
    size_t off_moe_gu_{}, off_moe_a8_{}, off_moe_sc_{}, off_moe_dn_{};
    size_t off_sh_gu_{}, off_sh_a8_{}, off_sh_sc_{}, off_sh_out_{}, off_sh_g_{};
    size_t off_ple_emb_{}, off_ple_key_{}, off_ple_val_{}, off_ple_gat_{}, off_ple_nrm_{};
    size_t off_hidden_{}, off_taps_{};

    bool state_dirty_ = true;
    int pending_commit_n_acc_ = 0;
    int pending_commit_ple_pos_ = 0;
    uint64_t taps_gen_ = 0;
    const float * last_taps_cpu_ptr_ = nullptr;
    int last_taps_rows_ = 0;
    std::vector<std::pair<void *, void (*)(void *)>> shutdown_hooks_;
};

#else

class Qwen4VkDecode {
public:
    static constexpr int kMaxB = 8;
    struct RunParams {
        int B = 1, pos0 = 0, rope_pos0 = 0, ple_hist_pos0 = 0, moe_k = 6, moe_k_min = 4;
        bool moe_eq4 = true; int moe_spec_budget = 14;
        bool spec_read_only = false, compute_logits = true; int stop_after_layer = -1;
    };
    bool ready() const { return false; }
    bool is_uma() const { return false; }
    bool uma_quanta_pool() const { return false; }
    std::string device_name() const { return "none"; }
    int vram_experts_per_layer() const { return 0; }
    int total_vram_experts() const { return 0; }
    int total_host_experts() const { return 0; }
    uint64_t promotions_done() const { return 0; }
    uint64_t uma_chunks_run() const { return 0; }
    uint64_t uma_chunk_replays() const { return 0; }
    uint64_t uma_misses_promoted() const { return 0; }
    void queue_spec_commit(int, int) {}
    void clear_pending_commit() {}
    void mark_state_dirty() {}
    bool state_dirty() const { return false; }
    void set_df2_taps(int, bool, const std::vector<int> &) {}
    void flush_pending_commit() {}
    template <typename... Args> bool init_weights(Args &&...) { return false; }
    template <typename... Args> void sync_state_from_cpu(Args &&...) {}
    template <typename... Args> void sync_state_to_cpu(Args &&...) {}
    bool run_forward(const RunParams &, const float *, const float *, float *, float *, float *, float * = nullptr) { return false; }
    void shutdown() {}
};

#endif // QC_HAS_VULKAN

} // namespace qc
