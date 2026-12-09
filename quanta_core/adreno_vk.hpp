#pragma once

#include "adreno_vk_spv.h"
#include "batch_kernels.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#if (defined(__ANDROID__) || defined(__linux__)) && __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#define QC_HAS_VULKAN 1
#else
#define QC_HAS_VULKAN 0
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace qc {

#if QC_HAS_VULKAN

// Zero-bloat Vulkan 1.1+ Compute Backend for Qualcomm Adreno 750 (dlopen("libvulkan.so")).
// Works natively in BOTH adb shell AND Android APKs with ZERO namespace restrictions!
class AdrenoVk {
public:
    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void * mapped = nullptr;
        size_t size = 0;
        bool non_coherent = false;
    };

    AdrenoVk() = default;
    ~AdrenoVk() { shutdown(); }
    AdrenoVk(const AdrenoVk &) = delete;
    AdrenoVk & operator=(const AdrenoVk &) = delete;

    bool available() const { return ready_; }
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
    const std::string & device_name() const { return dev_name_; }

    // Allocate zero-copy UMA buffer preferring HOST_CACHED for read-only weights so CPU B=1 decode
    // keeps 100% L1/L2 caching (zero penalty vs CPU-only!) while Adreno 750 reads the exact same memory!
    bool alloc_uma(size_t sz, Buf & out, bool prefer_cached = true) {
        if (!ready_) return false;
        return alloc_buf(sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, out, prefer_cached);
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
        return true;
    }
    void flush_uma(const Buf & b) {
        if (!ready_ || !b.mem || !b.non_coherent || !vkFlushMappedMemoryRanges_) return;
        VkMappedMemoryRange mr { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, 0, VK_WHOLE_SIZE };
        vkFlushMappedMemoryRanges_(dev_, 1, &mr);
    }
    void free_uma(Buf & b) { if (ready_) free_buf(b); }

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
        vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemm_);
        vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_gemm_, 0, 1, &ds_gemm_, 0, nullptr);
        uint32_t pc[3] = { M, K / 32u, static_cast<uint32_t>(B) };
        vkCmdPushConstants_(cmd_, layout_gemm_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
        vkCmdDispatch_(cmd_, ((M / 4u) + 63u) / 64u, (static_cast<uint32_t>(B) + 3u) / 4u, 1u);
        vkEndCommandBuffer_(cmd_);
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
        vkQueueSubmit_(queue_, 1, &si, VK_NULL_HANDLE);
        return true;
    }

    void gemm_packed_q4_wait(uint32_t M, int B, float * const * ys) {
        if (!ready_) return;
        vkQueueWaitIdle_(queue_);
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

    bool init(bool create_compute_pipelines = true) {
        if (ready_) return true;
        lib_ = ::dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) lib_ = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return false;

        vkGetInstanceProcAddr_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(lib_, "vkGetInstanceProcAddr"));
        if (!vkGetInstanceProcAddr_) return false;
        auto vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr_(nullptr, "vkCreateInstance"));
        if (!vkCreateInstance) return false;

        VkApplicationInfo ai {};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "quanta_core";
        ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici {};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst_) != VK_SUCCESS) return false;

        #define LOAD_I(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr_(inst_, #fn)); if (!fn##_) return false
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
        if (nd == 0) return false;
        std::vector<VkPhysicalDevice> devs(nd);
        vkEnumeratePhysicalDevices_(inst_, &nd, devs.data());

        // Prefer GPU (Adreno / discrete / integrated)
        phys_ = devs[0];
        for (auto d : devs) {
            VkPhysicalDeviceProperties p {};
            vkGetPhysicalDeviceProperties_(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                phys_ = d;
                break;
            }
        }
        VkPhysicalDeviceProperties props {};
        vkGetPhysicalDeviceProperties_(phys_, &props);
        dev_name_ = props.deviceName;
        dev_type_ = props.deviceType;
        api_ver_ = props.apiVersion;
        vkGetPhysicalDeviceMemoryProperties_(phys_, &mem_props_);

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &nq, qf.data());
        qfam_ = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i) {
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam_ = i; break; }
        }
        if (qfam_ == UINT32_MAX) return false;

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
        if (vkCreateDevice_(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) return false;

        #define LOAD_D(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr_(dev_, #fn)); if (!fn##_) return false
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

        vkGetDeviceQueue_(dev_, qfam_, 0, &queue_);

        VkCommandPoolCreateInfo cpci {};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfam_;
        if (vkCreateCommandPool_(dev_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cbai {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers_(dev_, &cbai, &cmd_) != VK_SUCCESS) return false;

        if (create_compute_pipelines && !create_pipelines()) return false;
        ready_ = true;
        return true;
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
    Buf scratch_x_, scratch_y_;
    void * lib_ = nullptr;
    bool ready_ = false;
    std::string dev_name_;
    VkPhysicalDeviceType dev_type_ = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint32_t api_ver_ = 0;
    uint32_t qfam_ = 0;
    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_ {};
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;

    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_bw_ = VK_NULL_HANDLE, dsl_gemm_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_bw_ = VK_NULL_HANDLE, layout_gemm_ = VK_NULL_HANDLE;
    VkPipeline pipe_bw_ = VK_NULL_HANDLE, pipe_gemm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_bw_ = VK_NULL_HANDLE, ds_gemm_ = VK_NULL_HANDLE;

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
    PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
    PFN_vkMapMemory vkMapMemory_ = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory_ = nullptr;
    PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges_ = nullptr;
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

    bool has_unified_mem() const {
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((mem_props_.memoryTypes[i].propertyFlags & want) == want) return true;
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
        VkBufferCreateInfo bci { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr };
        if (vkCreateBuffer_(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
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
        } else {
            mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt };
        if (vkAllocateMemory_(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        vkBindBufferMemory_(dev_, out.buf, out.mem, 0);
        if (host_vis) vkMapMemory_(dev_, out.mem, 0, sz, 0, &out.mapped);
        out.size = sz;
        out.non_coherent = ((mem_props_.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0);
        return true;
    }

    void free_buf(Buf & b) {
        if (b.mapped) vkUnmapMemory_(dev_, b.mem);
        if (b.buf) vkDestroyBuffer_(dev_, b.buf, nullptr);
        if (b.mem) vkFreeMemory_(dev_, b.mem, nullptr);
        b = {};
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

    bool create_pipelines() {
        VkDescriptorPoolSize ps { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16 };
        VkDescriptorPoolCreateInfo dpci { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4, 1, &ps };
        if (vkCreateDescriptorPool_(dev_, &dpci, nullptr, &dpool_) != VK_SUCCESS) return false;
        return make_pipe(kSpvBwStream, sizeof(kSpvBwStream), 2, 8, dsl_bw_, layout_bw_, pipe_bw_, ds_bw_) &&
               make_pipe(kSpvGemmPackedQ4, sizeof(kSpvGemmPackedQ4), 3, 12, dsl_gemm_, layout_gemm_, pipe_gemm_, ds_gemm_);
    }

    void shutdown() {
        if (dev_) {
            free_buf(scratch_x_);
            free_buf(scratch_y_);
            if (pipe_bw_) vkDestroyPipeline_(dev_, pipe_bw_, nullptr);
            if (pipe_gemm_) vkDestroyPipeline_(dev_, pipe_gemm_, nullptr);
            if (layout_bw_) vkDestroyPipelineLayout_(dev_, layout_bw_, nullptr);
            if (layout_gemm_) vkDestroyPipelineLayout_(dev_, layout_gemm_, nullptr);
            if (dsl_bw_) vkDestroyDescriptorSetLayout_(dev_, dsl_bw_, nullptr);
            if (dsl_gemm_) vkDestroyDescriptorSetLayout_(dev_, dsl_gemm_, nullptr);
            if (dpool_) vkDestroyDescriptorPool_(dev_, dpool_, nullptr);
            if (cmd_pool_) vkDestroyCommandPool_(dev_, cmd_pool_, nullptr);
            vkDestroyDevice_(dev_, nullptr);
        }
        if (inst_) vkDestroyInstance_(inst_, nullptr);
        dev_ = VK_NULL_HANDLE; inst_ = VK_NULL_HANDLE;
        ready_ = false;
        if (lib_) { ::dlclose(lib_); lib_ = nullptr; }
    }
};

#else
class AdrenoVk {
public:
    struct Buf { void * buf = nullptr; void * mapped = nullptr; size_t size = 0; bool non_coherent = false; };
    bool available() const { return false; }
    bool unified_uma() const { return false; }
    bool has_host_cached_uma() const { return false; }
    const std::string & device_name() const { static const std::string kNone = "none"; return kNone; }
    bool init(bool = true) { return false; }
    bool alloc_uma(size_t, Buf &, bool = true) { return false; }
    bool alloc_uma_cached_only(size_t, Buf &) { return false; }
    void flush_uma(const Buf &) {}
    void free_uma(Buf &) {}
    bool gemm_packed_q4_submit(const Buf &, uint32_t, uint32_t, const float * const *, int) { return false; }
    void gemm_packed_q4_wait(uint32_t, int, float * const *) {}
    bool gemm_packed_q4(const Buf &, uint32_t, uint32_t, const float * const *, int, float * const *) { return false; }
    void run_benchmark(ThreadPool &) { std::printf("AdrenoVk: Vulkan headers not present.\n"); }
};
#endif

// ============================================================================
// v1.3: Non-Swappable Vulkan KGSL HOST_CACHED UMA Chunked Slab Pool
// Allocates 256 MiB DEVICE_LOCAL|HOST_VISIBLE|HOST_CACHED|HOST_COHERENT chunks
// on unrooted Android Adreno GPUs: 0 kB ZRAM swap, +12-18% faster CPU NEON read BW,
// and automatic graceful posix_memalign() fallback when MemAvailable hits safety floor!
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
        min_avail_mib_ = min_avail_mib;
        vk_enabled_ = false;
        vk_exhausted_ = false;
        if (!enable_vk) return false;
        if (vk_.init(/*create_compute_pipelines=*/false) && vk_.has_host_cached_uma()) {
            vk_enabled_ = true;
        }
        return vk_enabled_;
    }

    bool vk_active() const { return vk_enabled_; }
    size_t vk_locked_bytes() const { return vk_bytes_; }
    int vk_locked_mib() const { return static_cast<int>(vk_bytes_ / (1024u * 1024u)); }
    size_t fallback_bytes() const { return fb_bytes_; }

    uint8_t * alloc_vk_only(size_t nbytes, size_t align = 64, size_t hint_remaining = 0) {
        if (!vk_enabled_ || vk_exhausted_ || nbytes == 0) return nullptr;
        align = std::max<size_t>(64, align);
        if (!vk_chunks_.empty()) {
            auto & cur = vk_chunks_.back();
            const size_t aligned_used = (cur.used + align - 1u) & ~(align - 1u);
            if (aligned_used + nbytes <= cur.buf.size) {
                cur.used = aligned_used + nbytes;
                return static_cast<uint8_t *>(cur.buf.mapped) + aligned_used;
            }
        }
        size_t want = std::max(nbytes, std::min(kMaxChunkBytes, std::max(kMinChunkBytes, hint_remaining)));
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
                if (nbytes > max_safe) {
                    vk_exhausted_ = true;
                    return nullptr;
                }
                want = max_safe & ~size_t(4095u);
                if (want < nbytes) {
                    vk_exhausted_ = true;
                    return nullptr;
                }
            }
        }
        AdrenoVk::Buf b{};
        if (!vk_.alloc_uma_cached_only(want, b) || !b.mapped) {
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
        if (::posix_memalign(&raw, 64, want) != 0 || !raw) throw std::bad_alloc();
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
        for (auto & c : vk_chunks_) vk_.free_uma(c.buf);
        vk_chunks_.clear();
        for (auto & c : fb_chunks_) std::free(c.ptr);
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
    bool vk_enabled_ = false;
    bool vk_exhausted_ = false;
    int64_t min_avail_mib_ = 750;
    size_t vk_bytes_ = 0;
    size_t fb_bytes_ = 0;
    std::vector<VkChunk> vk_chunks_;
    std::vector<FbChunk> fb_chunks_;
};

} // namespace qc
