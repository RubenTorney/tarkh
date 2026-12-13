// SPDX-License-Identifier: Apache-2.0
// Tarkh v2.1 Sprint-4B Cross-Language 0-ULP Verification Suite:
//   Python (TarkhWriter4D) -> C++ CPU (TarkhFile + AVX2/NEON/Scalar) -> Vulkan GPU (BDA + DP4A)
//   + Heterogeneous 2-Tier (STVQ2_4D + STVQ1p75_4D) & 3-Tier (+ TVQ1p5_4D) MoE Indirect 0-Barrier Verification
//   + UMA VkQuantaPool cold-miss abort & replay verification on heterogeneous layers!
#include "tarkh_container.hpp"
#include "tarkh_fmt.hpp"
#include "qwen4_vk_decode_spv.h"
#include <vulkan/vulkan.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

struct VkMini {
    void * lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp {};
    uint32_t sg_size = 0;

    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    PFN_vkCreateBuffer createBuf = nullptr;
    PFN_vkDestroyBuffer destroyBuf = nullptr;
    PFN_vkGetBufferMemoryRequirements getBufReq = nullptr;
    PFN_vkAllocateMemory allocMem = nullptr;
    PFN_vkFreeMemory freeMem = nullptr;
    PFN_vkBindBufferMemory bindBuf = nullptr;
    PFN_vkMapMemory mapMem = nullptr;
    PFN_vkGetBufferDeviceAddress getBda = nullptr;
    PFN_vkCreateShaderModule createSM = nullptr;
    PFN_vkDestroyShaderModule destroySM = nullptr;
    PFN_vkCreatePipelineLayout createPL = nullptr;
    PFN_vkDestroyPipelineLayout destroyPL = nullptr;
    PFN_vkCreateComputePipelines createPipe = nullptr;
    PFN_vkDestroyPipeline destroyPipe = nullptr;
    PFN_vkCreateCommandPool createCP = nullptr;
    PFN_vkDestroyCommandPool destroyCP = nullptr;
    PFN_vkAllocateCommandBuffers allocCB = nullptr;
    PFN_vkResetCommandBuffer resetCB = nullptr;
    PFN_vkBeginCommandBuffer beginCB = nullptr;
    PFN_vkEndCommandBuffer endCB = nullptr;
    PFN_vkCmdBindPipeline cmdBind = nullptr;
    PFN_vkCmdPushConstants cmdPC = nullptr;
    PFN_vkCmdDispatch cmdDisp = nullptr;
    PFN_vkCmdDispatchIndirect cmdDispInd = nullptr;
    PFN_vkCmdPipelineBarrier cmdBar = nullptr;
    PFN_vkCreateFence createFence = nullptr;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkResetFences resetFences = nullptr;
    PFN_vkQueueSubmit submit = nullptr;
    PFN_vkWaitForFences waitFences = nullptr;

    struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void * map = nullptr; uint64_t bda = 0; size_t sz = 0; };

    bool init() {
        lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
        gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
        auto createInst = (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
        VkApplicationInfo ai { VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_4dvq", 1, "tarkh", 1, VK_API_VERSION_1_2 };
        VkInstanceCreateInfo ici { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr };
        if (createInst(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        auto enumPhys  = (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
        auto getProps2 = (PFN_vkGetPhysicalDeviceProperties2)gipa(inst, "vkGetPhysicalDeviceProperties2");
        auto getQfp    = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
        auto getMp     = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
        auto createDev = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");
        uint32_t nd = 0; enumPhys(inst, &nd, nullptr);
        std::vector<VkPhysicalDevice> pds(nd); enumPhys(inst, &nd, pds.data());
        for (auto pd : pds) {
            VkPhysicalDeviceSubgroupProperties sg { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, nullptr };
            VkPhysicalDeviceProperties2 p2 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg };
            getProps2(pd, &p2);
            if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                phys = pd;
                sg_size = sg.subgroupSize;
                std::printf("GPU: %s (sg=%u)\n", p2.properties.deviceName, sg_size);
                break;
            }
        }
        if (!phys) return false;
        getMp(phys, &mp);
        uint32_t nq = 0; getQfp(phys, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nq); getQfp(phys, &nq, qfs.data());
        for (uint32_t i = 0; i < nq; ++i) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf, 1, &prio };
        VkPhysicalDeviceShaderIntegerDotProductFeatures dp4a { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, nullptr, VK_TRUE };
        VkPhysicalDeviceVulkan12Features f12 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &dp4a };
        f12.bufferDeviceAddress = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2 { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12 };
        f2.features.shaderInt64 = VK_TRUE;
        const char * exts[] = { "VK_KHR_shader_integer_dot_product" };
        VkDeviceCreateInfo dci { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci, 0, nullptr, 1, exts, nullptr };
        if (createDev(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;

        gdpa = (PFN_vkGetDeviceProcAddr)gipa(inst, "vkGetDeviceProcAddr");
        ((PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue"))(dev, qf, 0, &q);
        #define LD(M, FN) M = (PFN_##FN)gdpa(dev, #FN); if (!M) return false
        LD(createBuf, vkCreateBuffer); LD(destroyBuf, vkDestroyBuffer);
        LD(getBufReq, vkGetBufferMemoryRequirements); LD(allocMem, vkAllocateMemory);
        LD(freeMem, vkFreeMemory); LD(bindBuf, vkBindBufferMemory);
        LD(mapMem, vkMapMemory); LD(getBda, vkGetBufferDeviceAddress);
        LD(createSM, vkCreateShaderModule); LD(destroySM, vkDestroyShaderModule);
        LD(createPL, vkCreatePipelineLayout); LD(destroyPL, vkDestroyPipelineLayout);
        LD(createPipe, vkCreateComputePipelines); LD(destroyPipe, vkDestroyPipeline);
        LD(createCP, vkCreateCommandPool); LD(destroyCP, vkDestroyCommandPool);
        LD(allocCB, vkAllocateCommandBuffers); LD(resetCB, vkResetCommandBuffer);
        LD(beginCB, vkBeginCommandBuffer); LD(endCB, vkEndCommandBuffer);
        LD(cmdBind, vkCmdBindPipeline); LD(cmdPC, vkCmdPushConstants);
        LD(cmdDisp, vkCmdDispatch); LD(cmdDispInd, vkCmdDispatchIndirect);
        LD(cmdBar, vkCmdPipelineBarrier);
        LD(createFence, vkCreateFence); LD(destroyFence, vkDestroyFence);
        LD(resetFences, vkResetFences); LD(submit, vkQueueSubmit); LD(waitFences, vkWaitForFences);
        #undef LD

        VkCommandPoolCreateInfo cpci { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf };
        createCP(dev, &cpci, nullptr, &cp);
        VkCommandBufferAllocateInfo cbai { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
        allocCB(dev, &cbai, &cb);
        VkFenceCreateInfo fci { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
        createFence(dev, &fci, nullptr, &fence);
        return true;
    }

    Buf allocHost(size_t sz, bool indirect = false) {
        Buf b {};
        b.sz = std::max<size_t>(64u, ((sz + 63u) / 64u) * 64u);
        VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (indirect) u |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        VkBufferCreateInfo bci { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, b.sz, u, VK_SHARING_MODE_EXCLUSIVE };
        createBuf(dev, &bci, nullptr, &b.buf);
        VkMemoryRequirements mr; getBufReq(dev, b.buf, &mr);
        uint32_t mt = UINT32_MAX;
        VkMemoryPropertyFlags want_uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryPropertyFlags want     = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want_uma) == want_uma) { mt = i; break; }
        }
        if (mt == UINT32_MAX) {
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { mt = i; break; }
            }
        }
        VkMemoryAllocateFlagsInfo afi { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0 };
        VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, mt };
        allocMem(dev, &mai, nullptr, &b.mem);
        bindBuf(dev, b.buf, b.mem, 0);
        mapMem(dev, b.mem, 0, b.sz, 0, &b.map);
        VkBufferDeviceAddressInfo ai { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b.buf };
        b.bda = getBda(dev, &ai);
        std::memset(b.map, 0, b.sz);
        return b;
    }

    void freeBuf(Buf & b) {
        if (b.buf) destroyBuf(dev, b.buf, nullptr);
        if (b.mem) freeMem(dev, b.mem, nullptr);
        b = {};
    }

    void makePipe(const uint32_t * spv, size_t sz, uint32_t pc_sz, VkPipelineLayout & pl, VkPipeline & p) {
        VkShaderModuleCreateInfo smci { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, spv };
        VkShaderModule sm; createSM(dev, &smci, nullptr, &sm);
        VkPushConstantRange pcr { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz };
        VkPipelineLayoutCreateInfo plci { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr };
        createPL(dev, &plci, nullptr, &pl);
        VkComputePipelineCreateInfo cpci {
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
            { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr },
            pl, VK_NULL_HANDLE, 0
        };
        createPipe(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p);
        destroySM(dev, sm, nullptr);
    }

    void barrier(bool with_indirect = false) {
        VkMemoryBarrier mb {
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | (with_indirect ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0u)
        };
        cmdBar(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (with_indirect ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0u),
               0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void begin() {
        resetFences(dev, 1, &fence);
        resetCB(cb, 0);
        VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        beginCB(cb, &bi);
        VkMemoryBarrier h2s { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        cmdBar(cb, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &h2s, 0, nullptr, 0, nullptr);
    }

    void exec() {
        VkMemoryBarrier s2h { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT };
        cmdBar(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &s2h, 0, nullptr, 0, nullptr);
        endCB(cb);
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr };
        submit(q, 1, &si, fence);
        waitFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    }
};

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
struct PcRouterTopk {
    uint64_t logits, act_exp, meta, rw, ind, hit, exp_table, miss;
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
struct alignas(8) ExpertDesc {
    uint64_t gu_w, gu_cb, gu_sr, dn_w, dn_cb, dn_sr;
    float    gu_unit, dn_unit;
    uint32_t gu_code, dn_code;
};
static_assert(sizeof(ExpertDesc) == 64);

int main(int argc, char ** argv) {
    const std::string data_dir = (argc > 1 && argv[1] && argv[1][0]) ? std::string(argv[1]) : ".";
    VkMini vk;
    if (!vk.init()) { std::fprintf(stderr, "VK init failed\n"); return 1; }

    using namespace qc::vk_qwen4_spv;
    // Dense + MoE pipelines
    VkPipelineLayout pl_s2, pl_s175, pl_t15, pl_t25, pl_rtr, pl_swg, pl_red;
    VkPipeline p_s2_b1, p_s2_b5, p_s2_b1_w64, p_s2_b5_w64, p_s2_k512_b1, p_s2_k512_b5, p_s2_k256_b1, p_s2_k256_b5;
    VkPipeline p_s175_b1, p_s175_b5, p_s175_b1_w64, p_s175_b5_w64, p_s175_k512_b1, p_s175_k512_b5, p_s175_k256_b1, p_s175_k256_b5;
    VkPipeline p_t15_b1, p_t15_b5, p_t15_b1_w64, p_t15_b5_w64, p_t15_k512_b1, p_t15_k512_b5, p_t15_k256_b1, p_t15_k256_b5;
    VkPipeline p_t25_b1, p_t25_b5, p_t25_k512_b1, p_t25_k512_b5, p_t25_k256_b1, p_t25_k256_b5;
    VkPipeline p_rtr, p_swg, p_red;
    VkPipelineLayout dummy;

    vk.makePipe(kSpvVkStvq24dGemvB1,        kSpvVkStvq24dGemvB1Size,        sizeof(PcTvq2), pl_s2, p_s2_b1);
    vk.makePipe(kSpvVkStvq24dGemvB5,        kSpvVkStvq24dGemvB5Size,        sizeof(PcTvq2), dummy, p_s2_b5);
    vk.makePipe(kSpvVkStvq24dGemvB1W64,     kSpvVkStvq24dGemvB1W64Size,     sizeof(PcTvq2), dummy, p_s2_b1_w64);
    vk.makePipe(kSpvVkStvq24dGemvB5W64,     kSpvVkStvq24dGemvB5W64Size,     sizeof(PcTvq2), dummy, p_s2_b5_w64);
    vk.makePipe(kSpvVkStvq24dGemvK512B1,    kSpvVkStvq24dGemvK512B1Size,    sizeof(PcTvq2), dummy, p_s2_k512_b1);
    vk.makePipe(kSpvVkStvq24dGemvK512B5,    kSpvVkStvq24dGemvK512B5Size,    sizeof(PcTvq2), dummy, p_s2_k512_b5);
    vk.makePipe(kSpvVkStvq24dGemvK256B1,    kSpvVkStvq24dGemvK256B1Size,    sizeof(PcTvq2), dummy, p_s2_k256_b1);
    vk.makePipe(kSpvVkStvq24dGemvK256B5,    kSpvVkStvq24dGemvK256B5Size,    sizeof(PcTvq2), dummy, p_s2_k256_b5);

    vk.makePipe(kSpvVkStvq1754dGemvB1,      kSpvVkStvq1754dGemvB1Size,      sizeof(PcTvq2), pl_s175, p_s175_b1);
    vk.makePipe(kSpvVkStvq1754dGemvB5,      kSpvVkStvq1754dGemvB5Size,      sizeof(PcTvq2), dummy,   p_s175_b5);
    vk.makePipe(kSpvVkStvq1754dGemvB1W64,   kSpvVkStvq1754dGemvB1W64Size,   sizeof(PcTvq2), dummy,   p_s175_b1_w64);
    vk.makePipe(kSpvVkStvq1754dGemvB5W64,   kSpvVkStvq1754dGemvB5W64Size,   sizeof(PcTvq2), dummy,   p_s175_b5_w64);
    vk.makePipe(kSpvVkStvq1754dGemvK512B1,  kSpvVkStvq1754dGemvK512B1Size,  sizeof(PcTvq2), dummy,   p_s175_k512_b1);
    vk.makePipe(kSpvVkStvq1754dGemvK512B5,  kSpvVkStvq1754dGemvK512B5Size,  sizeof(PcTvq2), dummy,   p_s175_k512_b5);
    vk.makePipe(kSpvVkStvq1754dGemvK256B1,  kSpvVkStvq1754dGemvK256B1Size,  sizeof(PcTvq2), dummy,   p_s175_k256_b1);
    vk.makePipe(kSpvVkStvq1754dGemvK256B5,  kSpvVkStvq1754dGemvK256B5Size,  sizeof(PcTvq2), dummy,   p_s175_k256_b5);

    vk.makePipe(kSpvVkTvq154dGemvB1,        kSpvVkTvq154dGemvB1Size,        sizeof(PcTvq2), pl_t15, p_t15_b1);
    vk.makePipe(kSpvVkTvq154dGemvB5,        kSpvVkTvq154dGemvB5Size,        sizeof(PcTvq2), dummy,  p_t15_b5);
    vk.makePipe(kSpvVkTvq154dGemvB1W64,     kSpvVkTvq154dGemvB1W64Size,     sizeof(PcTvq2), dummy,  p_t15_b1_w64);
    vk.makePipe(kSpvVkTvq154dGemvB5W64,     kSpvVkTvq154dGemvB5W64Size,     sizeof(PcTvq2), dummy,  p_t15_b5_w64);
    vk.makePipe(kSpvVkTvq154dGemvK512B1,    kSpvVkTvq154dGemvK512B1Size,    sizeof(PcTvq2), dummy,  p_t15_k512_b1);
    vk.makePipe(kSpvVkTvq154dGemvK512B5,    kSpvVkTvq154dGemvK512B5Size,    sizeof(PcTvq2), dummy,  p_t15_k512_b5);
    vk.makePipe(kSpvVkTvq154dGemvK256B1,    kSpvVkTvq154dGemvK256B1Size,    sizeof(PcTvq2), dummy,  p_t15_k256_b1);
    vk.makePipe(kSpvVkTvq154dGemvK256B5,    kSpvVkTvq154dGemvK256B5Size,    sizeof(PcTvq2), dummy,  p_t15_k256_b5);

    vk.makePipe(kSpvVkTvq2p5GemvB1,         kSpvVkTvq2p5GemvB1Size,         sizeof(PcTvq2), pl_t25, p_t25_b1);
    vk.makePipe(kSpvVkTvq2p5GemvB5,         kSpvVkTvq2p5GemvB5Size,         sizeof(PcTvq2), dummy,  p_t25_b5);
    vk.makePipe(kSpvVkTvq2p5GemvK512B1,     kSpvVkTvq2p5GemvK512B1Size,     sizeof(PcTvq2), dummy,  p_t25_k512_b1);
    vk.makePipe(kSpvVkTvq2p5GemvK512B5,     kSpvVkTvq2p5GemvK512B5Size,     sizeof(PcTvq2), dummy,  p_t25_k512_b5);
    vk.makePipe(kSpvVkTvq2p5GemvK256B1,     kSpvVkTvq2p5GemvK256B1Size,     sizeof(PcTvq2), dummy,  p_t25_k256_b1);
    vk.makePipe(kSpvVkTvq2p5GemvK256B5,     kSpvVkTvq2p5GemvK256B5Size,     sizeof(PcTvq2), dummy,  p_t25_k256_b5);

    vk.makePipe(vk.sg_size >= 64 ? kSpvVkMoeRouterTopkW64 : kSpvVkMoeRouterTopk,
                vk.sg_size >= 64 ? kSpvVkMoeRouterTopkW64Size : kSpvVkMoeRouterTopkSize, sizeof(PcRouterTopk), pl_rtr, p_rtr);
    vk.makePipe(vk.sg_size >= 64 ? kSpvVkMoeSwigluA8W64 : kSpvVkMoeSwigluA8,
                vk.sg_size >= 64 ? kSpvVkMoeSwigluA8W64Size : kSpvVkMoeSwigluA8Size,     sizeof(PcSwiglu),     pl_swg, p_swg);
    vk.makePipe(kSpvVkMoeReduce,            kSpvVkMoeReduceSize,            sizeof(PcMoeRed),     pl_red, p_red);

    qc::tarkh::TarkhFile tf;
    tf.open(data_dir + "/synth_4dvq_test.tarkh", false);

    // =========================================================================
    // PART A: Cross-Language Python -> C++ CPU -> Vulkan GPU 0-ULP (40 cases!)
    // =========================================================================
    std::ifstream rf(data_dir + "/synth_4dvq_refs.bin", std::ios::binary);
    if (!rf) { std::fprintf(stderr, "Cannot open synth_4dvq_refs.bin\n"); return 1; }
    uint32_t n_cases = 0;
    rf.read((char *)&n_cases, 4);
    int fails = 0;
    int pass_a = 0;

    std::printf("\n=== PART A: Cross-Language Python -> C++ CPU -> Vulkan GPU 0-ULP (%u cases) ===\n", n_cases);
    for (uint32_t ci = 0; ci < n_cases; ++ci) {
        uint32_t nlen = 0, N = 0, K = 0, B = 0;
        rf.read((char *)&nlen, 4); rf.read((char *)&N, 4); rf.read((char *)&K, 4); rf.read((char *)&B, 4);
        std::string tname(nlen, '\0');
        rf.read(tname.data(), nlen);
        std::vector<int8_t> py_w4(4u * K);
        std::vector<int8_t> x_q8((size_t)B * K);
        std::vector<float> sx(B);
        std::vector<int32_t> py_i32((size_t)B * N);
        std::vector<float> py_f32((size_t)B * N);
        rf.read((char *)py_w4.data(), py_w4.size());
        rf.read((char *)x_q8.data(), x_q8.size());
        rf.read((char *)sx.data(), sx.size() * 4u);
        rf.read((char *)py_i32.data(), py_i32.size() * 4u);
        rf.read((char *)py_f32.data(), py_f32.size() * 4u);

        auto tvq = tf.tensor(tname).as_tvq();
        if (tvq.N != (int)N || tvq.K != (int)K) {
            std::fprintf(stderr, "FAIL shape mismatch %s\n", tname.c_str());
            ++fails; continue;
        }
        const auto & sp = qc::tarkh::tvq_code_spec(tvq.code);

        // 1. Verify C++ decode_tvq_row_i8 vs Python unpack_4d_verify_np / unpack_tvq2p5_np
        int dec_diffs = 0;
        std::vector<int8_t> row_buf(K);
        for (int r = 0; r < 4; ++r) {
            qc::tarkh::decode_tvq_row_i8(tvq, r, row_buf.data());
            for (uint32_t c = 0; c < K; ++c) {
                if (row_buf[c] != py_w4[(size_t)r * K + c]) ++dec_diffs;
            }
        }

        // 2. Verify C++ CPU matmul_tvq_i64 (AVX2) + matmul_batch_q8 vs Python ref_i32 / ref_f32
        std::vector<qc::tarkh::QuantInputA8> xqs(B);
        std::vector<const qc::tarkh::QuantInputA8 *> xptrs(B);
        for (uint32_t t = 0; t < B; ++t) {
            xqs[t].K = K;
            xqs[t].scale = sx[t];
            xqs[t].q.assign(x_q8.data() + (size_t)t * K, x_q8.data() + (size_t)(t + 1) * K);
            if (tvq.is_2d()) {
                xqs[t].q_tvq2d.resize(K);
                qc::tarkh::deinterleave_tvq2d(xqs[t].q.data(), xqs[t].q_tvq2d.data(), (int)K);
                xqs[t].has_tvq2d = true;
            }
            xptrs[t] = &xqs[t];
        }
        int64_t max_cpu_i32_diff = 0;
        std::vector<const int8_t *> raw_xptrs(B);
        for (uint32_t t = 0; t < B; ++t) raw_xptrs[t] = tvq.is_2d() ? xqs[t].q_tvq2d.data() : xqs[t].q.data();
        for (bool use_scalar : { true, false }) {
            std::vector<int64_t> acc((size_t)B * N);
            qc::tarkh::matmul_tvq_i64(tvq, raw_xptrs.data(), (int)B, acc.data(), use_scalar);
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t r = 0; r < N; ++r) {
                    int64_t d = std::llabs(acc[(size_t)t * N + r] - (int64_t)py_i32[(size_t)t * N + r]);
                    if (d > max_cpu_i32_diff) max_cpu_i32_diff = d;
                }
            }
        }
        std::vector<float> cpu_f32((size_t)B * N);
        std::vector<float *> yptrs(B);
        for (uint32_t t = 0; t < B; ++t) yptrs[t] = cpu_f32.data() + (size_t)t * N;
        qc::tarkh::matmul_batch_q8_ptrs(tvq, xptrs.data(), (int)B, yptrs.data());
        float max_py_cpu_f32 = 0.0f;
        for (size_t i = 0; i < cpu_f32.size(); ++i) {
            max_py_cpu_f32 = std::max(max_py_cpu_f32, std::fabs(cpu_f32[i] - py_f32[i]));
        }

        // 3. Verify Vulkan GPU (both mode=3 raw i32 AND mode=0 f32, both generic AND K256/K512 specialized!)
        const size_t wb = qc::tarkh::tvq_packed_bytes(tvq.code, tvq.N, tvq.K);
        auto bw  = vk.allocHost(wb);       std::memcpy(bw.map,  tvq.packed, wb);
        auto bcb = vk.allocHost(sp.cb_bytes); std::memcpy(bcb.map, tvq.codebook, sp.cb_bytes);
        auto bsr = vk.allocHost((size_t)N * 2u); std::memcpy(bsr.map, tvq.s_row, (size_t)N * 2u);
        auto ba8 = vk.allocHost((size_t)B * K); std::memcpy(ba8.map, x_q8.data(), (size_t)B * K);
        auto bsx = vk.allocHost((size_t)B * 4u); std::memcpy(bsx.map, sx.data(), (size_t)B * 4u);
        auto byi = vk.allocHost((size_t)B * N * 4u);
        auto byf = vk.allocHost((size_t)B * N * 4u);

        struct Variant { VkPipelineLayout pl; VkPipeline p; uint32_t gx; const char * tag; };
        std::vector<Variant> vars;
        const bool is_b1 = (B == 1u);
        if (tvq.code == qc::tarkh::TvqCode::STVQ2_4D) {
            vars.push_back({ pl_s2, is_b1 ? p_s2_b1 : p_s2_b5, (N + 15u) / 16u, "gen" });
            vars.push_back({ pl_s2, is_b1 ? p_s2_b1_w64 : p_s2_b5_w64, (N + 15u) / 16u, "w64" });
            if (K == 512u) vars.push_back({ pl_s2, is_b1 ? p_s2_k512_b1 : p_s2_k512_b5, (N + 31u) / 32u, "k512" });
            if (K == 256u) vars.push_back({ pl_s2, is_b1 ? p_s2_k256_b1 : p_s2_k256_b5, (N + 63u) / 64u, "k256" });
        } else if (tvq.code == qc::tarkh::TvqCode::STVQ1p75_4D) {
            vars.push_back({ pl_s175, is_b1 ? p_s175_b1 : p_s175_b5, (N + 15u) / 16u, "gen" });
            vars.push_back({ pl_s175, is_b1 ? p_s175_b1_w64 : p_s175_b5_w64, (N + 15u) / 16u, "w64" });
            if (K == 512u) vars.push_back({ pl_s175, is_b1 ? p_s175_k512_b1 : p_s175_k512_b5, (N + 31u) / 32u, "k512" });
            if (K == 256u) vars.push_back({ pl_s175, is_b1 ? p_s175_k256_b1 : p_s175_k256_b5, (N + 63u) / 64u, "k256" });
        } else if (tvq.code == qc::tarkh::TvqCode::TVQ1p5_4D) {
            vars.push_back({ pl_t15, is_b1 ? p_t15_b1 : p_t15_b5, (N + 15u) / 16u, "gen" });
            vars.push_back({ pl_t15, is_b1 ? p_t15_b1_w64 : p_t15_b5_w64, (N + 15u) / 16u, "w64" });
            if (K == 512u) vars.push_back({ pl_t15, is_b1 ? p_t15_k512_b1 : p_t15_k512_b5, (N + 31u) / 32u, "k512" });
            if (K == 256u) vars.push_back({ pl_t15, is_b1 ? p_t15_k256_b1 : p_t15_k256_b5, (N + 63u) / 64u, "k256" });
        } else {
            vars.push_back({ pl_t25, is_b1 ? p_t25_b1 : p_t25_b5, (N + 15u) / 16u, "gen" });
            if (K == 512u) vars.push_back({ pl_t25, is_b1 ? p_t25_k512_b1 : p_t25_k512_b5, (N + 31u) / 32u, "k512" });
            if (K == 256u) vars.push_back({ pl_t25, is_b1 ? p_t25_k256_b1 : p_t25_k256_b5, (N + 63u) / 64u, "k256" });
        }

        int64_t max_gpu_i32_diff = 0;
        float   max_gpu_f32_diff = 0.0f;
        for (const auto & v : vars) {
            std::memset(byi.map, 0, byi.sz);
            std::memset(byf.map, 0, byf.sz);
            vk.begin();
            {
                PcTvq2 pci { bw.bda, bcb.bda, bsr.bda, ba8.bda, bsx.bda, byi.bda, 0, N, K, B, 3u, 0, 0, tvq.unit };
                PcTvq2 pcf { bw.bda, bcb.bda, bsr.bda, ba8.bda, bsx.bda, byf.bda, 0, N, K, B, 0u, 0, 0, tvq.unit };
                vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, v.p);
                vk.cmdPC(vk.cb, v.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pci), &pci);
                vk.cmdDisp(vk.cb, v.gx, 1, 1);
                vk.cmdPC(vk.cb, v.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcf), &pcf);
                vk.cmdDisp(vk.cb, v.gx, 1, 1);
            }
            vk.exec();

            const int32_t * gi = (const int32_t *)byi.map;
            const float   * gf = (const float   *)byf.map;
            for (size_t i = 0; i < (size_t)B * N; ++i) {
                int64_t di = std::llabs((int64_t)gi[i] - (int64_t)py_i32[i]);
                if (di > max_gpu_i32_diff) max_gpu_i32_diff = di;
                float df = std::fabs(gf[i] - cpu_f32[i]);
                if (df > max_gpu_f32_diff) max_gpu_f32_diff = df;
            }
        }

        const bool ok = (dec_diffs == 0 && max_cpu_i32_diff == 0 && max_py_cpu_f32 <= 1e-6f &&
                         max_gpu_i32_diff == 0 && max_gpu_f32_diff == 0.0f);
        if (ok) ++pass_a; else ++fails;
        std::printf("  [%s] %-28s B=%u (%zu vk vars) | dec=%d | py-cpu i32=%lld f32=%.2e | cpu-gpu i32=%lld f32=%.2e\n",
                    ok ? "PASS" : "FAIL", tname.c_str(), B, vars.size(),
                    dec_diffs, (long long)max_cpu_i32_diff, max_py_cpu_f32,
                    (long long)max_gpu_i32_diff, max_gpu_f32_diff);

        vk.freeBuf(bw); vk.freeBuf(bcb); vk.freeBuf(bsr);
        vk.freeBuf(ba8); vk.freeBuf(bsx); vk.freeBuf(byi); vk.freeBuf(byf);
    }
    std::printf("PART A Summary: %d/%u PASS\n", pass_a, n_cases);

    // =========================================================================
    // PART B: Heterogeneous Multi-Tier MoE Indirect 0-Barrier Verification!
    //   Config 0: 2-Tier Zipf-Hybrid (64 arbitrary STVQ2_4D + 192 STVQ1p75_4D)
    //   Config 1: 3-Tier Compact     (64 STVQ2_4D + 96 STVQ1p75_4D + 96 TVQ1p5_4D)
    //   Tests BOTH B=1 and B=5, budget=0 and budget=14, AND UMA miss abort/replay!
    // =========================================================================
    std::printf("\n=== PART B: Heterogeneous Multi-Tier 4D-VQ MoE Indirect Verification ===\n");
    constexpr uint32_t E = 256, H = 2048, MI = 512;

    // Upload the 24 distinct MoE expert matrices (8 per tier)
    const char * tier_names[3] = { "stvq2_4d", "stvq1p75_4d", "tvq1p5_4d" };
    const uint32_t tier_cids[3] = { 4u, 5u, 6u }; // canonical TvqCode ids!
    struct LoadedExp {
        qc::tarkh::TarkhVqMatrixView gu, dn;
        VkMini::Buf gu_w, gu_cb, gu_sr, dn_w, dn_cb, dn_sr;
        uint32_t cid;
    };
    LoadedExp lexp[3][8];
    for (int t = 0; t < 3; ++t) {
        for (int i = 0; i < 8; ++i) {
            auto & le = lexp[t][i];
            le.cid = tier_cids[t];
            le.gu = tf.tensor(std::string("moe.") + tier_names[t] + "." + std::to_string(i) + ".gu").as_tvq();
            le.dn = tf.tensor(std::string("moe.") + tier_names[t] + "." + std::to_string(i) + ".dn").as_tvq();
            const size_t gu_b = qc::tarkh::tvq_packed_bytes(le.gu.code, le.gu.N, le.gu.K);
            const size_t dn_b = qc::tarkh::tvq_packed_bytes(le.dn.code, le.dn.N, le.dn.K);
            const auto & sp = qc::tarkh::tvq_code_spec(le.gu.code);
            le.gu_w  = vk.allocHost(gu_b);         std::memcpy(le.gu_w.map,  le.gu.packed, gu_b);
            le.gu_cb = vk.allocHost(sp.cb_bytes);  std::memcpy(le.gu_cb.map, le.gu.codebook, sp.cb_bytes);
            le.gu_sr = vk.allocHost(le.gu.N * 2u); std::memcpy(le.gu_sr.map, le.gu.s_row, le.gu.N * 2u);
            le.dn_w  = vk.allocHost(dn_b);         std::memcpy(le.dn_w.map,  le.dn.packed, dn_b);
            le.dn_cb = vk.allocHost(sp.cb_bytes);  std::memcpy(le.dn_cb.map, le.dn.codebook, sp.cb_bytes);
            le.dn_sr = vk.allocHost(le.dn.N * 2u); std::memcpy(le.dn_sr.map, le.dn.s_row, le.dn.N * 2u);
        }
    }

    auto b_rlog   = vk.allocHost(8u * E * 4u);
    auto b_act    = vk.allocHost(E * 4u);
    auto b_meta   = vk.allocHost(1280u * 4u);
    auto b_rw     = vk.allocHost(64u * 4u);
    auto b_ind    = vk.allocHost(64u * 4u, /*indirect=*/true);
    auto b_hit    = vk.allocHost(E * 4u);
    auto b_miss   = vk.allocHost(2048u);
    auto b_etbl   = vk.allocHost(E * sizeof(ExpertDesc));
    auto b_x_a8   = vk.allocHost(8u * H);
    auto b_x_sc   = vk.allocHost(8u * 4u);
    auto b_moe_gu = vk.allocHost(64u * 1024u * 4u);
    auto b_moe_a8 = vk.allocHost(64u * MI);
    auto b_moe_sc = vk.allocHost(64u * 4u);
    auto b_moe_dn = vk.allocHost(64u * H * 4u);
    auto b_out    = vk.allocHost(8u * H * 4u);

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> i8d(-127, 127);

    int pass_b = 0, total_b = 0;
    for (int cfg = 0; cfg < 2; ++cfg) {
        const char * cfg_name = (cfg == 0) ? "2Tier_ZipfHyb(STVQ2+STVQ1p75)" : "3Tier_Compact(STVQ2+STVQ1p75+TVQ1p5)";
        // Arbitrary non-contiguous Zipf tier assignment across 256 experts!
        int exp_tier[E];
        ExpertDesc * tbl = (ExpertDesc *)b_etbl.map;
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t h = (e * 131u + 17u) & 255u;
            int t = 0;
            if (cfg == 0) t = (h < 64u) ? 0 : 1;
            else          t = (h < 64u) ? 0 : ((h < 160u) ? 1 : 2);
            exp_tier[e] = t;
            const auto & le = lexp[t][e & 7u];
            tbl[e] = { le.gu_w.bda, le.gu_cb.bda, le.gu_sr.bda,
                       le.dn_w.bda, le.dn_cb.bda, le.dn_sr.bda,
                       le.gu.unit,  le.dn.unit, le.cid, le.cid };
        }

        for (uint32_t B : { 1u, 5u }) {
            for (uint32_t bud : (B == 1u ? std::vector<uint32_t>{0u} : std::vector<uint32_t>{0u, 14u})) {
                ++total_b;
                // Generate router logits ensuring active experts hit ALL tiers in this config!
                float * rlog = (float *)b_rlog.map;
                for (uint32_t t = 0; t < B; ++t) {
                    for (uint32_t e = 0; e < E; ++e) rlog[t * E + e] = nd(rng);
                    // Boost specific experts from each tier so all tiers are guaranteed active & some have m_tok > 1!
                    uint32_t picked[3] = { 0, 0, 0 };
                    for (uint32_t e = 0; e < E; ++e) {
                        int tr = exp_tier[e];
                        if (picked[tr] == 0u) { rlog[t * E + e] = 10.0f - (float)tr; picked[tr] = 1u; }
                    }
                    // Also add per-token unique experts from each tier so we have BOTH m_tok>1 AND m_tok==1!
                    for (int tr = 0; tr < (cfg == 0 ? 2 : 3); ++tr) {
                        for (uint32_t e = 20u + t * 25u + tr * 7u; e < E; ++e) {
                            if (exp_tier[e] == tr) { rlog[t * E + e] = 8.0f - 0.1f * tr; break; }
                        }
                    }
                }

                // Random A8 input x_q8[B, H] & sx[B]
                std::vector<qc::tarkh::QuantInputA8> xqs(B);
                for (uint32_t t = 0; t < B; ++t) {
                    xqs[t].K = H;
                    xqs[t].scale = 0.05f + 0.01f * t;
                    xqs[t].q.resize(H);
                    for (uint32_t k = 0; k < H; ++k) xqs[t].q[k] = (int8_t)i8d(rng);
                    std::memcpy((int8_t *)b_x_a8.map + t * H, xqs[t].q.data(), H);
                    ((float *)b_x_sc.map)[t] = xqs[t].scale;
                }

                std::memset(b_meta.map, 0, b_meta.sz);
                std::memset(b_ind.map, 0, b_ind.sz);
                std::memset(b_moe_gu.map, 0, b_moe_gu.sz);
                std::memset(b_moe_dn.map, 0, b_moe_dn.sz);
                std::memset(b_out.map, 0, b_out.sz);

                vk.begin();
                // 1. Router Top-K with flags = eq4(1) | norm(2) | emit_bkt(4) | tier_by_code(16)
                {
                    const uint32_t tcodes = 4u | (5u << 8u) | (6u << 16u);
                    PcRouterTopk pc {
                        b_rlog.bda, b_act.bda, b_meta.bda, b_rw.bda, b_ind.bda, b_hit.bda,
                        b_etbl.bda, 0ull,
                        B, 6u, 8u, bud, 1u | 2u | 4u | 16u, 3u, 64u | (64u << 16u), 0u, tcodes
                    };
                    vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rtr);
                    vk.cmdPC(vk.cb, pl_rtr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vk.cmdDisp(vk.cb, 1, 1, 1);
                }
                vk.barrier(true);

                // 2. Concurrent 0-barrier Multi-Tier gate_up (mode=1)
                struct TierDisp {
                    VkPipelineLayout pl; VkPipeline pm, ps;
                    uint32_t meta_m, meta_s, ind_m, ind_s;
                };
                TierDisp gu_tiers[3] = {
                    { pl_s2,   p_s2_b5,   p_s2_b1,   704u,  768u,  48u,  64u },
                    { pl_s175, p_s175_b5, p_s175_b1, 832u,  896u,  80u,  96u },
                    { pl_t15,  p_t15_b5,  p_t15_b1,  960u, 1024u, 176u, 192u },
                };
                const int n_tiers = (cfg == 0) ? 2 : 3;
                for (int tr = 0; tr < n_tiers; ++tr) {
                    if (B > 1u) {
                        PcTvq2 pc { b_etbl.bda, b_act.bda, b_meta.bda, b_x_a8.bda, b_x_sc.bda, b_moe_gu.bda, b_rw.bda,
                                    2u * MI, H, 0u, 1u, 0u, gu_tiers[tr].meta_m, 1.0f };
                        vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, gu_tiers[tr].pm);
                        vk.cmdPC(vk.cb, gu_tiers[tr].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                        vk.cmdDispInd(vk.cb, b_ind.buf, gu_tiers[tr].ind_m);
                    }
                    PcTvq2 pc { b_etbl.bda, b_act.bda, b_meta.bda, b_x_a8.bda, b_x_sc.bda, b_moe_gu.bda, b_rw.bda,
                                2u * MI, H, 0u, 1u, 0u, gu_tiers[tr].meta_s, 1.0f };
                    vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, gu_tiers[tr].ps);
                    vk.cmdPC(vk.cb, gu_tiers[tr].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vk.cmdDispInd(vk.cb, b_ind.buf, gu_tiers[tr].ind_s);
                }
                vk.barrier(false);

                // 3. SwiGLU + A8 (no perm/sign/fwht for clean direct verification)
                {
                    PcSwiglu pc { b_moe_gu.bda, b_meta.bda, 0ull, 0ull, b_moe_a8.bda, b_moe_sc.bda, 0u, 0u };
                    vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_swg);
                    vk.cmdPC(vk.cb, pl_swg, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vk.cmdDispInd(vk.cb, b_ind.buf, 32u);
                }
                vk.barrier(false);

                // 4. Concurrent 0-barrier Multi-Tier down (mode=2, K=512 zero-loop R=2!)
                TierDisp dn_tiers[3] = {
                    { pl_s2,   p_s2_k512_b5,   p_s2_k512_b1,   704u,  768u, 112u, 128u },
                    { pl_s175, p_s175_k512_b5, p_s175_k512_b1, 832u,  896u, 144u, 160u },
                    { pl_t15,  p_t15_k512_b5,  p_t15_k512_b1,  960u, 1024u, 208u, 224u },
                };
                for (int tr = 0; tr < n_tiers; ++tr) {
                    if (B > 1u) {
                        PcTvq2 pc { b_etbl.bda, b_act.bda, b_meta.bda, b_moe_a8.bda, b_moe_sc.bda, b_moe_dn.bda, b_rw.bda,
                                    H, MI, 0u, 2u, 0u, dn_tiers[tr].meta_m, 1.0f };
                        vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, dn_tiers[tr].pm);
                        vk.cmdPC(vk.cb, dn_tiers[tr].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                        vk.cmdDispInd(vk.cb, b_ind.buf, dn_tiers[tr].ind_m);
                    }
                    PcTvq2 pc { b_etbl.bda, b_act.bda, b_meta.bda, b_moe_a8.bda, b_moe_sc.bda, b_moe_dn.bda, b_rw.bda,
                                H, MI, 0u, 2u, 0u, dn_tiers[tr].meta_s, 1.0f };
                    vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, dn_tiers[tr].ps);
                    vk.cmdPC(vk.cb, dn_tiers[tr].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vk.cmdDispInd(vk.cb, b_ind.buf, dn_tiers[tr].ind_s);
                }
                vk.barrier(false);

                // 5. Reduce
                {
                    PcMoeRed pc { b_moe_dn.bda, b_meta.bda, 0ull, 0ull, b_out.bda, B, H, 0u };
                    vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_red);
                    vk.cmdPC(vk.cb, pl_red, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vk.cmdDisp(vk.cb, B * 8u, 1, 1);
                }
                vk.exec();

                // Independent C++ CPU verification of EVERY active expert's gate_up AND down AND final reduce!
                const uint32_t * act  = (const uint32_t *)b_act.map;
                const uint32_t * meta = (const uint32_t *)b_meta.map;
                const uint32_t * ind  = (const uint32_t *)b_ind.map;
                const float    * rw   = (const float    *)b_rw.map;
                const float    * g_gu = (const float    *)b_moe_gu.map;
                const int8_t   * g_a8 = (const int8_t   *)b_moe_a8.map;
                const float    * g_sc = (const float    *)b_moe_sc.map;
                const float    * g_dn = (const float    *)b_moe_dn.map;
                const float    * g_out = (const float   *)b_out.map;

                const uint32_t na = meta[0];
                const uint32_t ta = meta[1];
                const uint32_t bkt_sum = ind[13] + ind[17] + ind[21] + ind[25] + ind[45] + ind[49];
                uint32_t tier_active[3] = { ind[13] + ind[17], ind[21] + ind[25], ind[45] + ind[49] };

                float max_gu_err = 0.0f, max_dn_err = 0.0f, max_red_err = 0.0f;
                std::vector<float> cpu_dn(ta * H);

                for (uint32_t ai = 0; ai < na; ++ai) {
                    const uint32_t eid = act[ai];
                    const uint32_t cnt = meta[2u + ai];
                    const uint32_t off = meta[258u + ai];
                    const auto & le = lexp[exp_tier[eid]][eid & 7u];

                    for (uint32_t j = 0; j < cnt; ++j) {
                        const uint32_t slot = off + j;
                        const uint32_t tok  = meta[514u + slot];
                        // CPU gate_up
                        std::vector<float> ref_gu(2u * MI);
                        const qc::tarkh::QuantInputA8 * xp = &xqs[tok];
                        float * yp = ref_gu.data();
                        qc::tarkh::matmul_batch_q8_ptrs(le.gu, &xp, 1, &yp);
                        for (uint32_t r = 0; r < 2u * MI; ++r) {
                            max_gu_err = std::max(max_gu_err, std::fabs(g_gu[slot * (2u * MI) + r] - ref_gu[r]));
                        }
                        // CPU down (using exact moe_a8/moe_sc produced by GPU SwiGLU)
                        qc::tarkh::QuantInputA8 mq;
                        mq.K = MI;
                        mq.scale = g_sc[slot];
                        mq.q.assign(g_a8 + slot * MI, g_a8 + (slot + 1u) * MI);
                        const qc::tarkh::QuantInputA8 * mp = &mq;
                        float * dp = cpu_dn.data() + slot * H;
                        qc::tarkh::matmul_batch_q8_ptrs(le.dn, &mp, 1, &dp);
                        for (uint32_t r = 0; r < H; ++r) {
                            const float expected = dp[r] * rw[slot];
                            dp[r] = expected;
                            max_dn_err = std::max(max_dn_err, std::fabs(g_dn[slot * H + r] - expected));
                        }
                    }
                }
                for (uint32_t t = 0; t < B; ++t) {
                    const uint32_t ka = meta[664u + t];
                    for (uint32_t r = 0; r < H; ++r) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < ka; ++k) {
                            const uint32_t slot = meta[600u + t * 8u + k];
                            acc += cpu_dn[slot * H + r];
                        }
                        max_red_err = std::max(max_red_err, std::fabs(g_out[t * H + r] - acc));
                    }
                }

                const bool all_tiers_hit = (tier_active[0] > 0u && tier_active[1] > 0u && (cfg == 0 || tier_active[2] > 0u));
                const bool ok = (bkt_sum == na && all_tiers_hit &&
                                 max_gu_err == 0.0f && max_dn_err == 0.0f && max_red_err == 0.0f);
                if (ok) ++pass_b; else ++fails;
                std::printf("  [%s] %-36s B=%u bud=%2u | active=%2u (t0=%u t1=%u t2=%u) | gu=%.2e dn=%.2e red=%.2e\n",
                            ok ? "PASS" : "FAIL", cfg_name, B, bud, na,
                            tier_active[0], tier_active[1], tier_active[2],
                            max_gu_err, max_dn_err, max_red_err);
            }
        }
    }

    // PART C: UMA VkQuantaPool cold-miss abort check on heterogeneous 2-tier layer!
    {
        ++total_b;
        ExpertDesc * tbl = (ExpertDesc *)b_etbl.map;
        // Evict one active STVQ1p75_4D expert (set gu_w = 0, dn_w = 0) and keep gu_code = 2!
        uint32_t evicted_e = 0xFFFFFFFFu;
        const uint32_t * act = (const uint32_t *)b_act.map;
        const uint32_t * meta = (const uint32_t *)b_meta.map;
        for (uint32_t ai = 0; ai < meta[0]; ++ai) {
            if (tbl[act[ai]].gu_code == 5u) { evicted_e = act[ai]; break; }
        }
        uint64_t saved_gu = tbl[evicted_e].gu_w;
        uint64_t saved_dn = tbl[evicted_e].dn_w;
        tbl[evicted_e].gu_w = 0ull;
        tbl[evicted_e].dn_w = 0ull;

        uint32_t * miss = (uint32_t *)b_miss.map;
        miss[0] = 0u; miss[1] = 0xFFFFFFFFu;
        vk.begin();
        PcRouterTopk pc {
            b_rlog.bda, b_act.bda, b_meta.bda, b_rw.bda, b_ind.bda, 0ull,
            b_etbl.bda, b_miss.bda,
            5u, 6u, 8u, 14u, 1u | 2u | 4u | 8u | 16u, 3u, 64u | (64u << 16u), 0u,
            4u | (5u << 8u) | (6u << 16u)
        };
        vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rtr);
        vk.cmdPC(vk.cb, pl_rtr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vk.cmdDisp(vk.cb, 1, 1, 1);
        vk.exec();

        const uint32_t * ind = (const uint32_t *)b_ind.map;
        const uint32_t sum_ind_y = ind[1] + ind[5] + ind[8] +
                                   ind[13] + ind[17] + ind[21] + ind[25] +
                                   ind[29] + ind[33] + ind[37] + ind[41] +
                                   ind[45] + ind[49] + ind[53] + ind[57];
        const bool ok_miss = (miss[0] == 1u && miss[2] == 0u && miss[3] == evicted_e && sum_ind_y == 0u);
        tbl[evicted_e].gu_w = saved_gu;
        tbl[evicted_e].dn_w = saved_dn;
        if (ok_miss) ++pass_b; else ++fails;
        std::printf("  [%s] Hetero UMA VkQuantaPool cold-miss abort | evicted_e=%u logged_cnt=%u logged_e=%u sum_ind=%u\n",
                    ok_miss ? "PASS" : "FAIL", evicted_e, miss[0], miss[3], sum_ind_y);
    }

    std::printf("PART B+C Summary: %d/%d PASS\n", pass_b, total_b);
    std::printf("\n=== OVERALL 4D-VQ 0-ULP RESULT: %s (fails=%d) ===\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails ? 1 : 0;
}
