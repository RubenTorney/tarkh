// SPDX-License-Identifier: Apache-2.0
// Tarkh v2.1 Sprint-4D 0-ULP Verification Suite for TVQ2p5, TVQ3, and TVQ4 (L & XL Tiers):
//   - Part A: Dense TVQ2p5 / TVQ3 / TVQ4 across Qwen4 shapes [1024x2048], [2048x512], [8192x2048],
//             [256x8192], [8192x256] at B={1,5,8} (generic + K512 + K256 + 3-chunk TVQ4 LM head split)
//   - Part B: Multi-Tier MoE Indirect 0-Barrier Verification:
//               * L  Tier: 2-Tier Zipf (TVQ3 + TVQ2p5)
//               * XL Tier: 2-Tier Zipf (TVQ4 + TVQ3 — mixing 1D + 2D on same linear A8!)
//               * XL Max : Uniform All-TVQ4 (1-tier direct/2-bucket)
//               * 3-Tier : TVQ4 + TVQ3 + TVQ2p5
//   - Part C: UMA VkQuantaPool cold-miss abort check on XL (TVQ4 + TVQ3)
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
        VkApplicationInfo ai { VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_tvq34", 1, "tarkh", 1, VK_API_VERSION_1_2 };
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

struct SynthMat {
    qc::tarkh::TvqCode code;
    int N = 0, K = 0;
    float unit = 1.0f;
    std::vector<uint8_t> packed;
    std::vector<int8_t> cb;
    std::vector<uint16_t> s_row;

    qc::tarkh::TarkhVqMatrixView view() const {
        qc::tarkh::TarkhVqMatrixView v {};
        v.code = code;
        v.N = N;
        v.K = K;
        v.unit = unit;
        v.rot_in = 1;
        v.rot_out = 1;
        v.packed = packed.data();
        v.codebook = cb.data();
        v.s_row = s_row.data();
        return v;
    }
};

static SynthMat make_synth(qc::tarkh::TvqCode code, int N, int K, std::mt19937 & rng) {
    const auto & sp = qc::tarkh::tvq_code_spec(code);
    SynthMat m;
    m.code = code;
    m.N = N;
    m.K = K;
    std::uniform_real_distribution<float> ud(0.01f, 0.03f);
    std::uniform_real_distribution<float> sd(0.15f, 1.85f);
    std::uniform_int_distribution<int> cbd(-127, 127);
    std::uniform_int_distribution<int> idd(0, sp.Kc - 1);
    m.unit = ud(rng);
    m.cb.resize(sp.cb_bytes);
    for (auto & v : m.cb) v = (int8_t)cbd(rng);
    m.cb[0] = -127; m.cb[1] = 127;
    m.s_row.resize(N);
    for (int r = 0; r < N; ++r) m.s_row[r] = qc::tarkh::f32_to_f16_rne(sd(rng));
    const size_t n_idx = (size_t)N * (size_t)(K / sp.dim);
    std::vector<uint8_t> idx(n_idx);
    for (auto & v : idx) v = (uint8_t)idd(rng);
    qc::tarkh::pack_tvq_from_indices(code, N, K, idx.data(), m.packed);
    return m;
}

int main() {
    VkMini vk;
    if (!vk.init()) { std::fprintf(stderr, "VK init failed\n"); return 1; }

    using namespace qc::vk_qwen4_spv;
    VkPipelineLayout pl_t2, pl_t25, pl_t3, pl_t4, pl_t15_2d, pl_rtr, pl_swg, pl_red, dummy;
    VkPipeline p_t2_b1,  p_t2_b5,  p_t2_k512_b1, p_t2_k512_b5;
    VkPipeline p_t25_b1, p_t25_b5, p_t25_b8, p_t25_b1_w64, p_t25_b5_w64, p_t25_b8_w64, p_t25_k512_b1, p_t25_k512_b5, p_t25_k512_b8, p_t25_k256_b1, p_t25_k256_b5, p_t25_k256_b8;
    VkPipeline p_t3_b1,  p_t3_b5,  p_t3_b8,  p_t3_b1_w64,  p_t3_b5_w64,  p_t3_b8_w64,  p_t3_k512_b1,  p_t3_k512_b5,  p_t3_k512_b8,  p_t3_k256_b1,  p_t3_k256_b5,  p_t3_k256_b8;
    VkPipeline p_t4_b1,  p_t4_b5,  p_t4_b8,  p_t4_b1_w64,  p_t4_b5_w64,  p_t4_b8_w64,  p_t4_k512_b1,  p_t4_k512_b5,  p_t4_k512_b8,  p_t4_k256_b1,  p_t4_k256_b5,  p_t4_k256_b8;
    VkPipeline p_t15_2d_b1, p_t15_2d_b5, p_t15_2d_b8, p_t15_2d_b1_w64, p_t15_2d_b5_w64, p_t15_2d_b8_w64, p_t15_2d_k512_b1, p_t15_2d_k512_b5, p_t15_2d_k512_b8, p_t15_2d_k256_b1, p_t15_2d_k256_b5, p_t15_2d_k256_b8;
    VkPipeline p_rtr, p_swg, p_red;

    vk.makePipe(kSpvVkTvq2GemvB1,       kSpvVkTvq2GemvB1Size,       sizeof(PcTvq2), pl_t2,  p_t2_b1);
    vk.makePipe(kSpvVkTvq2GemvB5,       kSpvVkTvq2GemvB5Size,       sizeof(PcTvq2), dummy,  p_t2_b5);
    vk.makePipe(kSpvVkTvq2GemvK512B1,   kSpvVkTvq2GemvK512B1Size,   sizeof(PcTvq2), dummy,  p_t2_k512_b1);
    vk.makePipe(kSpvVkTvq2GemvK512B5,   kSpvVkTvq2GemvK512B5Size,   sizeof(PcTvq2), dummy,  p_t2_k512_b5);

    vk.makePipe(kSpvVkTvq2p5GemvB1,     kSpvVkTvq2p5GemvB1Size,     sizeof(PcTvq2), pl_t25, p_t25_b1);
    vk.makePipe(kSpvVkTvq2p5GemvB5,     kSpvVkTvq2p5GemvB5Size,     sizeof(PcTvq2), dummy,  p_t25_b5);
    vk.makePipe(kSpvVkTvq2p5Gemv,       kSpvVkTvq2p5GemvSize,       sizeof(PcTvq2), dummy,  p_t25_b8);
    vk.makePipe(kSpvVkTvq2p5GemvB1W64,  kSpvVkTvq2p5GemvB1W64Size,  sizeof(PcTvq2), dummy,  p_t25_b1_w64);
    vk.makePipe(kSpvVkTvq2p5GemvB5W64,  kSpvVkTvq2p5GemvB5W64Size,  sizeof(PcTvq2), dummy,  p_t25_b5_w64);
    vk.makePipe(kSpvVkTvq2p5GemvW64,    kSpvVkTvq2p5GemvW64Size,    sizeof(PcTvq2), dummy,  p_t25_b8_w64);
    vk.makePipe(kSpvVkTvq2p5GemvK512B1, kSpvVkTvq2p5GemvK512B1Size, sizeof(PcTvq2), dummy,  p_t25_k512_b1);
    vk.makePipe(kSpvVkTvq2p5GemvK512B5, kSpvVkTvq2p5GemvK512B5Size, sizeof(PcTvq2), dummy,  p_t25_k512_b5);
    vk.makePipe(kSpvVkTvq2p5GemvK512B8, kSpvVkTvq2p5GemvK512B8Size, sizeof(PcTvq2), dummy,  p_t25_k512_b8);
    vk.makePipe(kSpvVkTvq2p5GemvK256B1, kSpvVkTvq2p5GemvK256B1Size, sizeof(PcTvq2), dummy,  p_t25_k256_b1);
    vk.makePipe(kSpvVkTvq2p5GemvK256B5, kSpvVkTvq2p5GemvK256B5Size, sizeof(PcTvq2), dummy,  p_t25_k256_b5);
    vk.makePipe(kSpvVkTvq2p5GemvK256B8, kSpvVkTvq2p5GemvK256B8Size, sizeof(PcTvq2), dummy,  p_t25_k256_b8);

    vk.makePipe(kSpvVkTvq3GemvB1,       kSpvVkTvq3GemvB1Size,       sizeof(PcTvq2), pl_t3,  p_t3_b1);
    vk.makePipe(kSpvVkTvq3GemvB5,       kSpvVkTvq3GemvB5Size,       sizeof(PcTvq2), dummy,  p_t3_b5);
    vk.makePipe(kSpvVkTvq3Gemv,         kSpvVkTvq3GemvSize,         sizeof(PcTvq2), dummy,  p_t3_b8);
    vk.makePipe(kSpvVkTvq3GemvB1W64,    kSpvVkTvq3GemvB1W64Size,    sizeof(PcTvq2), dummy,  p_t3_b1_w64);
    vk.makePipe(kSpvVkTvq3GemvB5W64,    kSpvVkTvq3GemvB5W64Size,    sizeof(PcTvq2), dummy,  p_t3_b5_w64);
    vk.makePipe(kSpvVkTvq3GemvW64,      kSpvVkTvq3GemvW64Size,      sizeof(PcTvq2), dummy,  p_t3_b8_w64);
    vk.makePipe(kSpvVkTvq3GemvK512B1,   kSpvVkTvq3GemvK512B1Size,   sizeof(PcTvq2), dummy,  p_t3_k512_b1);
    vk.makePipe(kSpvVkTvq3GemvK512B5,   kSpvVkTvq3GemvK512B5Size,   sizeof(PcTvq2), dummy,  p_t3_k512_b5);
    vk.makePipe(kSpvVkTvq3GemvK512B8,   kSpvVkTvq3GemvK512B8Size,   sizeof(PcTvq2), dummy,  p_t3_k512_b8);
    vk.makePipe(kSpvVkTvq3GemvK256B1,   kSpvVkTvq3GemvK256B1Size,   sizeof(PcTvq2), dummy,  p_t3_k256_b1);
    vk.makePipe(kSpvVkTvq3GemvK256B5,   kSpvVkTvq3GemvK256B5Size,   sizeof(PcTvq2), dummy,  p_t3_k256_b5);
    vk.makePipe(kSpvVkTvq3GemvK256B8,   kSpvVkTvq3GemvK256B8Size,   sizeof(PcTvq2), dummy,  p_t3_k256_b8);

    vk.makePipe(kSpvVkTvq4GemvB1,       kSpvVkTvq4GemvB1Size,       sizeof(PcTvq2), pl_t4,  p_t4_b1);
    vk.makePipe(kSpvVkTvq4GemvB5,       kSpvVkTvq4GemvB5Size,       sizeof(PcTvq2), dummy,  p_t4_b5);
    vk.makePipe(kSpvVkTvq4Gemv,         kSpvVkTvq4GemvSize,         sizeof(PcTvq2), dummy,  p_t4_b8);
    vk.makePipe(kSpvVkTvq4GemvB1W64,    kSpvVkTvq4GemvB1W64Size,    sizeof(PcTvq2), dummy,  p_t4_b1_w64);
    vk.makePipe(kSpvVkTvq4GemvB5W64,    kSpvVkTvq4GemvB5W64Size,    sizeof(PcTvq2), dummy,  p_t4_b5_w64);
    vk.makePipe(kSpvVkTvq4GemvW64,      kSpvVkTvq4GemvW64Size,      sizeof(PcTvq2), dummy,  p_t4_b8_w64);
    vk.makePipe(kSpvVkTvq4GemvK512B1,   kSpvVkTvq4GemvK512B1Size,   sizeof(PcTvq2), dummy,  p_t4_k512_b1);
    vk.makePipe(kSpvVkTvq4GemvK512B5,   kSpvVkTvq4GemvK512B5Size,   sizeof(PcTvq2), dummy,  p_t4_k512_b5);
    vk.makePipe(kSpvVkTvq4GemvK512B8,   kSpvVkTvq4GemvK512B8Size,   sizeof(PcTvq2), dummy,  p_t4_k512_b8);
    vk.makePipe(kSpvVkTvq4GemvK256B1,   kSpvVkTvq4GemvK256B1Size,   sizeof(PcTvq2), dummy,  p_t4_k256_b1);
    vk.makePipe(kSpvVkTvq4GemvK256B5,   kSpvVkTvq4GemvK256B5Size,   sizeof(PcTvq2), dummy,  p_t4_k256_b5);
    vk.makePipe(kSpvVkTvq4GemvK256B8,   kSpvVkTvq4GemvK256B8Size,   sizeof(PcTvq2), dummy,  p_t4_k256_b8);

    vk.makePipe(kSpvVkTvq152dGemvB1,     kSpvVkTvq152dGemvB1Size,     sizeof(PcTvq2), pl_t15_2d, p_t15_2d_b1);
    vk.makePipe(kSpvVkTvq152dGemvB5,     kSpvVkTvq152dGemvB5Size,     sizeof(PcTvq2), dummy,     p_t15_2d_b5);
    vk.makePipe(kSpvVkTvq152dGemv,       kSpvVkTvq152dGemvSize,       sizeof(PcTvq2), dummy,     p_t15_2d_b8);
    vk.makePipe(kSpvVkTvq152dGemvB1W64,  kSpvVkTvq152dGemvB1W64Size,  sizeof(PcTvq2), dummy,     p_t15_2d_b1_w64);
    vk.makePipe(kSpvVkTvq152dGemvB5W64,  kSpvVkTvq152dGemvB5W64Size,  sizeof(PcTvq2), dummy,     p_t15_2d_b5_w64);
    vk.makePipe(kSpvVkTvq152dGemvW64,    kSpvVkTvq152dGemvW64Size,    sizeof(PcTvq2), dummy,     p_t15_2d_b8_w64);
    vk.makePipe(kSpvVkTvq152dGemvK512B1, kSpvVkTvq152dGemvK512B1Size, sizeof(PcTvq2), dummy,     p_t15_2d_k512_b1);
    vk.makePipe(kSpvVkTvq152dGemvK512B5, kSpvVkTvq152dGemvK512B5Size, sizeof(PcTvq2), dummy,     p_t15_2d_k512_b5);
    vk.makePipe(kSpvVkTvq152dGemvK512B8, kSpvVkTvq152dGemvK512B8Size, sizeof(PcTvq2), dummy,     p_t15_2d_k512_b8);
    vk.makePipe(kSpvVkTvq152dGemvK256B1, kSpvVkTvq152dGemvK256B1Size, sizeof(PcTvq2), dummy,     p_t15_2d_k256_b1);
    vk.makePipe(kSpvVkTvq152dGemvK256B5, kSpvVkTvq152dGemvK256B5Size, sizeof(PcTvq2), dummy,     p_t15_2d_k256_b5);
    vk.makePipe(kSpvVkTvq152dGemvK256B8, kSpvVkTvq152dGemvK256B8Size, sizeof(PcTvq2), dummy,     p_t15_2d_k256_b8);

    vk.makePipe(vk.sg_size >= 64 ? kSpvVkMoeRouterTopkW64 : kSpvVkMoeRouterTopk,
                vk.sg_size >= 64 ? kSpvVkMoeRouterTopkW64Size : kSpvVkMoeRouterTopkSize, sizeof(PcRouterTopk), pl_rtr, p_rtr);
    vk.makePipe(vk.sg_size >= 64 ? kSpvVkMoeSwigluA8W64 : kSpvVkMoeSwigluA8,
                vk.sg_size >= 64 ? kSpvVkMoeSwigluA8W64Size : kSpvVkMoeSwigluA8Size,     sizeof(PcSwiglu),     pl_swg, p_swg);
    vk.makePipe(kSpvVkMoeReduce,        kSpvVkMoeReduceSize,        sizeof(PcMoeRed),     pl_red, p_red);

    std::mt19937 rng(20260413);
    std::uniform_int_distribution<int> i8d(-127, 127);
    std::uniform_real_distribution<float> sxd(0.01f, 0.25f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    int fails = 0;

    // =========================================================================
    // PART A: Dense TVQ2p5 / TVQ3 / TVQ4 0-ULP across ALL Qwen4 shapes & B={1,5,8}
    // =========================================================================
    struct Shape { uint32_t N, K; };
    const Shape shapes[] = {
        {1024, 2048}, {2048, 512}, {8192, 2048}, {256, 8192}, {8192, 256}, {1028, 256}
    };
    const qc::tarkh::TvqCode codes[] = {
        qc::tarkh::TvqCode::TVQ2p5, qc::tarkh::TvqCode::TVQ3, qc::tarkh::TvqCode::TVQ4, qc::tarkh::TvqCode::TVQ1p5_2D
    };
    int pass_a = 0, total_a = 0;
    std::printf("\n=== PART A: Dense TVQ2p5 / TVQ3 / TVQ4 / TVQ1p5_2D 0-ULP (CPU vs Vulkan GPU) ===\n");
    for (auto code : codes) {
        const auto & sp = qc::tarkh::tvq_code_spec(code);
        for (auto sh : shapes) {
            SynthMat sm = make_synth(code, (int)sh.N, (int)sh.K, rng);
            auto tvq = sm.view();
            auto bw  = vk.allocHost(sm.packed.size());  std::memcpy(bw.map,  sm.packed.data(), sm.packed.size());
            auto bcb = vk.allocHost(sm.cb.size());      std::memcpy(bcb.map, sm.cb.data(),     sm.cb.size());
            auto bsr = vk.allocHost(sm.s_row.size()*2); std::memcpy(bsr.map, sm.s_row.data(),  sm.s_row.size()*2);

            for (uint32_t B : { 1u, 5u, 8u }) {
                ++total_a;
                std::vector<qc::tarkh::QuantInputA8> xqs(B);
                std::vector<const qc::tarkh::QuantInputA8 *> xptrs(B);
                std::vector<const int8_t *> raw_xptrs(B);
                std::vector<int8_t> x_lin((size_t)B * sh.K);
                std::vector<float> sx(B);
                for (uint32_t t = 0; t < B; ++t) {
                    xqs[t].K = sh.K;
                    xqs[t].scale = sxd(rng);
                    sx[t] = xqs[t].scale;
                    xqs[t].q.resize(sh.K);
                    for (uint32_t k = 0; k < sh.K; ++k) {
                        int8_t v = (int8_t)i8d(rng);
                        xqs[t].q[k] = v;
                        x_lin[(size_t)t * sh.K + k] = v;
                    }
                    if (tvq.is_2d()) {
                        xqs[t].q_tvq2d.resize(sh.K);
                        qc::tarkh::deinterleave_tvq2d(xqs[t].q.data(), xqs[t].q_tvq2d.data(), (int)sh.K);
                        xqs[t].has_tvq2d = true;
                        raw_xptrs[t] = xqs[t].q_tvq2d.data();
                    } else {
                        raw_xptrs[t] = xqs[t].q.data();
                    }
                    xptrs[t] = &xqs[t];
                }

                // CPU scalar & SIMD i64 + f32
                std::vector<int64_t> cpu_i64_s((size_t)B * sh.N), cpu_i64_v((size_t)B * sh.N);
                qc::tarkh::matmul_tvq_i64(tvq, raw_xptrs.data(), (int)B, cpu_i64_s.data(), true);
                qc::tarkh::matmul_tvq_i64(tvq, raw_xptrs.data(), (int)B, cpu_i64_v.data(), false);
                int64_t cpu_sv_diff = 0;
                for (size_t i = 0; i < cpu_i64_s.size(); ++i) cpu_sv_diff = std::max<int64_t>(cpu_sv_diff, (int64_t)std::llabs((long long)(cpu_i64_s[i] - cpu_i64_v[i])));

                std::vector<float> cpu_f32((size_t)B * sh.N);
                std::vector<float *> yptrs(B);
                for (uint32_t t = 0; t < B; ++t) yptrs[t] = cpu_f32.data() + (size_t)t * sh.N;
                qc::tarkh::matmul_batch_q8_ptrs(tvq, xptrs.data(), (int)B, yptrs.data());

                auto ba8 = vk.allocHost(x_lin.size()); std::memcpy(ba8.map, x_lin.data(), x_lin.size());
                auto bsx = vk.allocHost(B * 4u);       std::memcpy(bsx.map, sx.data(), B * 4u);
                auto byi = vk.allocHost((size_t)B * sh.N * 4u);
                auto byf = vk.allocHost((size_t)B * sh.N * 4u);

                struct Var { VkPipelineLayout pl; VkPipeline p; uint32_t gx; };
                std::vector<Var> vars;
                auto pick = [&](VkPipelineLayout pl, VkPipeline b1, VkPipeline b5, VkPipeline b8,
                                VkPipeline w1, VkPipeline w5, VkPipeline w8,
                                VkPipeline k5_1, VkPipeline k5_5, VkPipeline k5_8,
                                VkPipeline k2_1, VkPipeline k2_5, VkPipeline k2_8) {
                    vars.push_back({ pl, B == 1u ? b1 : (B <= 5u ? b5 : b8), (sh.N + 15u) / 16u });
                    if (vk.sg_size >= 64u) vars.push_back({ pl, B == 1u ? w1 : (B <= 5u ? w5 : w8), (sh.N + 15u) / 16u });
                    if (sh.K == 512u) vars.push_back({ pl, B == 1u ? k5_1 : (B <= 5u ? k5_5 : k5_8), (sh.N + 31u) / 32u });
                    if (sh.K == 256u) vars.push_back({ pl, B == 1u ? k2_1 : (B <= 5u ? k2_5 : k2_8), (sh.N + 63u) / 64u });
                };
                if (code == qc::tarkh::TvqCode::TVQ2p5)
                    pick(pl_t25, p_t25_b1, p_t25_b5, p_t25_b8, p_t25_b1_w64, p_t25_b5_w64, p_t25_b8_w64, p_t25_k512_b1, p_t25_k512_b5, p_t25_k512_b8, p_t25_k256_b1, p_t25_k256_b5, p_t25_k256_b8);
                else if (code == qc::tarkh::TvqCode::TVQ3)
                    pick(pl_t3,  p_t3_b1,  p_t3_b5,  p_t3_b8,  p_t3_b1_w64,  p_t3_b5_w64,  p_t3_b8_w64,  p_t3_k512_b1,  p_t3_k512_b5,  p_t3_k512_b8,  p_t3_k256_b1,  p_t3_k256_b5,  p_t3_k256_b8);
                else if (code == qc::tarkh::TvqCode::TVQ1p5_2D)
                    pick(pl_t15_2d, p_t15_2d_b1, p_t15_2d_b5, p_t15_2d_b8, p_t15_2d_b1_w64, p_t15_2d_b5_w64, p_t15_2d_b8_w64, p_t15_2d_k512_b1, p_t15_2d_k512_b5, p_t15_2d_k512_b8, p_t15_2d_k256_b1, p_t15_2d_k256_b5, p_t15_2d_k256_b8);
                else
                    pick(pl_t4,  p_t4_b1,  p_t4_b5,  p_t4_b8,  p_t4_b1_w64,  p_t4_b5_w64,  p_t4_b8_w64,  p_t4_k512_b1,  p_t4_k512_b5,  p_t4_k512_b8,  p_t4_k256_b1,  p_t4_k256_b5,  p_t4_k256_b8);

                int64_t max_i32_diff = 0;
                float   max_f32_diff = 0.0f;
                for (const auto & v : vars) {
                    std::memset(byi.map, 0, byi.sz);
                    std::memset(byf.map, 0, byf.sz);
                    vk.begin();
                    PcTvq2 pci { bw.bda, bcb.bda, bsr.bda, ba8.bda, bsx.bda, byi.bda, 0, sh.N, sh.K, B, 3u, 0, 0, tvq.unit };
                    PcTvq2 pcf { bw.bda, bcb.bda, bsr.bda, ba8.bda, bsx.bda, byf.bda, 0, sh.N, sh.K, B, 0u, 0, 0, tvq.unit };
                    vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, v.p);
                    vk.cmdPC(vk.cb, v.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pci), &pci);
                    vk.cmdDisp(vk.cb, v.gx, 1, 1);
                    vk.cmdPC(vk.cb, v.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcf), &pcf);
                    vk.cmdDisp(vk.cb, v.gx, 1, 1);
                    vk.exec();

                    const int32_t * gi = (const int32_t *)byi.map;
                    const float   * gf = (const float   *)byf.map;
                    for (size_t i = 0; i < (size_t)B * sh.N; ++i) {
                        max_i32_diff = std::max<int64_t>(max_i32_diff, (int64_t)std::llabs((long long)((int64_t)gi[i] - cpu_i64_s[i])));
                        max_f32_diff = std::max(max_f32_diff, std::fabs(gf[i] - cpu_f32[i]));
                    }
                }
                const bool ok = (cpu_sv_diff == 0 && max_i32_diff == 0 && max_f32_diff == 0.0f);
                if (ok) ++pass_a; else ++fails;
                std::printf("  [%s] %-7s %4ux%-4u B=%u (%zu vk vars) | cpu_sv=%lld | gpu i32=%lld f32=%.2e\n",
                            ok ? "PASS" : "FAIL", sp.name, sh.N, sh.K, B, vars.size(),
                            (long long)cpu_sv_diff, (long long)max_i32_diff, max_f32_diff);

                vk.freeBuf(ba8); vk.freeBuf(bsx); vk.freeBuf(byi); vk.freeBuf(byf);
            }
            vk.freeBuf(bw); vk.freeBuf(bcb); vk.freeBuf(bsr);
        }
    }

    // Extra Part A check: 3-chunk TVQ4 LM Head split (y_stride=N, y_col_off=row_off, B=5)
    {
        ++total_a;
        const uint32_t N = 4800, K = 2048, B = 5;
        SynthMat sm = make_synth(qc::tarkh::TvqCode::TVQ4, N, K, rng);
        auto tvq = sm.view();
        std::vector<qc::tarkh::QuantInputA8> xqs(B);
        std::vector<const qc::tarkh::QuantInputA8 *> xptrs(B);
        std::vector<int8_t> x_lin((size_t)B * K);
        std::vector<float> sx(B), cpu_f32((size_t)B * N);
        std::vector<float *> yptrs(B);
        for (uint32_t t = 0; t < B; ++t) {
            xqs[t].K = K; xqs[t].scale = sxd(rng); sx[t] = xqs[t].scale; xqs[t].q.resize(K);
            for (uint32_t k = 0; k < K; ++k) { xqs[t].q[k] = (int8_t)i8d(rng); x_lin[(size_t)t*K+k] = xqs[t].q[k]; }
            xptrs[t] = &xqs[t]; yptrs[t] = cpu_f32.data() + (size_t)t * N;
        }
        qc::tarkh::matmul_batch_q8_ptrs(tvq, xptrs.data(), (int)B, yptrs.data());

        const size_t strip_b = qc::tarkh::tvq_strip_bytes(tvq.code, K);
        auto bcb = vk.allocHost(sm.cb.size()); std::memcpy(bcb.map, sm.cb.data(), sm.cb.size());
        auto ba8 = vk.allocHost(x_lin.size()); std::memcpy(ba8.map, x_lin.data(), x_lin.size());
        auto bsx = vk.allocHost(B * 4u);       std::memcpy(bsx.map, sx.data(), B * 4u);
        auto by  = vk.allocHost((size_t)B * N * 4u);

        VkMini::Buf cw[3], csr[3];
        uint32_t roff[3] = { 0, 1600, 3200 }, rcnt[3] = { 1600, 1600, 1600 };
        vk.begin();
        for (int ch = 0; ch < 3; ++ch) {
            cw[ch]  = vk.allocHost((size_t)(rcnt[ch] / 4u) * strip_b);
            csr[ch] = vk.allocHost((size_t)rcnt[ch] * 2u);
            std::memcpy(cw[ch].map,  sm.packed.data() + (size_t)(roff[ch] / 4u) * strip_b, cw[ch].sz);
            std::memcpy(csr[ch].map, sm.s_row.data() + roff[ch], (size_t)rcnt[ch] * 2u);
            PcTvq2 pc { cw[ch].bda, bcb.bda, csr[ch].bda, ba8.bda, bsx.bda, by.bda, 0,
                        rcnt[ch], K, B, 0u, N, roff[ch], tvq.unit };
            vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_t4_b5);
            vk.cmdPC(vk.cb, pl_t4, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk.cmdDisp(vk.cb, (rcnt[ch] + 15u) / 16u, 1, 1);
        }
        vk.exec();
        float me = 0.0f;
        const float * gf = (const float *)by.map;
        for (size_t i = 0; i < (size_t)B * N; ++i) me = std::max(me, std::fabs(gf[i] - cpu_f32[i]));
        const bool ok = (me == 0.0f);
        if (ok) ++pass_a; else ++fails;
        std::printf("  [%s] tvq4    3-chunk LM-Head split %ux%u B=%u | max_err=%.2e\n", ok ? "PASS" : "FAIL", N, K, B, me);
        for (int ch = 0; ch < 3; ++ch) { vk.freeBuf(cw[ch]); vk.freeBuf(csr[ch]); }
        vk.freeBuf(bcb); vk.freeBuf(ba8); vk.freeBuf(bsx); vk.freeBuf(by);
    }
    std::printf("PART A Summary: %d/%d PASS\n", pass_a, total_a);

    // =========================================================================
    // PART B: Multi-Tier MoE Indirect 0-Barrier Verification (L, XL, All-TVQ4, 3-Tier!)
    // =========================================================================
    std::printf("\n=== PART B: Multi-Tier L/XL MoE Indirect 0-Barrier Verification ===\n");
    constexpr uint32_t E = 256, H = 2048, MI = 512;

    // Generate 8 distinct expert pairs per code: slot 0=TVQ4(3), 1=TVQ3(2), 2=TVQ2p5(1), 3=TVQ2(0), 4=TVQ1p5_2D(7)
    const qc::tarkh::TvqCode pool_codes[5] = {
        qc::tarkh::TvqCode::TVQ4, qc::tarkh::TvqCode::TVQ3, qc::tarkh::TvqCode::TVQ2p5,
        qc::tarkh::TvqCode::TVQ2, qc::tarkh::TvqCode::TVQ1p5_2D
    };
    struct LoadedExp {
        SynthMat gu, dn;
        VkMini::Buf gu_w, gu_cb, gu_sr, dn_w, dn_cb, dn_sr;
        uint32_t cid;
    };
    LoadedExp lexp[5][8];
    for (int p = 0; p < 5; ++p) {
        for (int i = 0; i < 8; ++i) {
            auto & le = lexp[p][i];
            le.cid = static_cast<uint32_t>(pool_codes[p]);
            le.gu = make_synth(pool_codes[p], 2 * MI, H, rng);
            le.dn = make_synth(pool_codes[p], H, MI, rng);
            le.gu_w  = vk.allocHost(le.gu.packed.size());  std::memcpy(le.gu_w.map,  le.gu.packed.data(), le.gu.packed.size());
            le.gu_cb = vk.allocHost(le.gu.cb.size());      std::memcpy(le.gu_cb.map, le.gu.cb.data(),     le.gu.cb.size());
            le.gu_sr = vk.allocHost(le.gu.s_row.size()*2); std::memcpy(le.gu_sr.map, le.gu.s_row.data(),  le.gu.s_row.size()*2);
            le.dn_w  = vk.allocHost(le.dn.packed.size());  std::memcpy(le.dn_w.map,  le.dn.packed.data(), le.dn.packed.size());
            le.dn_cb = vk.allocHost(le.dn.cb.size());      std::memcpy(le.dn_cb.map, le.dn.cb.data(),     le.dn.cb.size());
            le.dn_sr = vk.allocHost(le.dn.s_row.size()*2); std::memcpy(le.dn_sr.map, le.dn.s_row.data(),  le.dn.s_row.size()*2);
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

    auto get_pipe = [&](uint32_t cid, bool is_down, uint32_t mb, VkPipelineLayout & pl, VkPipeline & p) {
        if (cid == 0u) {
            pl = pl_t2;
            p = is_down ? (mb == 1u ? p_t2_k512_b1 : p_t2_k512_b5) : (mb == 1u ? p_t2_b1 : p_t2_b5);
        } else if (cid == 1u) {
            pl = pl_t25;
            p = is_down ? (mb == 1u ? p_t25_k512_b1 : p_t25_k512_b5) : (mb == 1u ? p_t25_b1 : p_t25_b5);
        } else if (cid == 2u) {
            pl = pl_t3;
            p = is_down ? (mb == 1u ? p_t3_k512_b1 : p_t3_k512_b5) : (mb == 1u ? p_t3_b1 : p_t3_b5);
        } else if (cid == 7u) {
            pl = pl_t15_2d;
            p = is_down ? (mb == 1u ? p_t15_2d_k512_b1 : p_t15_2d_k512_b5) : (mb == 1u ? p_t15_2d_b1 : p_t15_2d_b5);
        } else {
            pl = pl_t4;
            p = is_down ? (mb == 1u ? p_t4_k512_b1 : p_t4_k512_b5) : (mb == 1u ? p_t4_b1 : p_t4_b5);
        }
    };

    struct MoeCfg {
        const char * name;
        int n_tiers;
        int pool_idx[3]; // index into lexp[0=TVQ4, 1=TVQ3, 2=TVQ2p5, 3=TVQ2, 4=TVQ1p5_2D]
    };
    const MoeCfg cfgs[] = {
        { "L_2Tier_Zipf(TVQ3+TVQ2p5)",        2, { 1, 2, -1 } },
        { "XL_2Tier_Zipf(TVQ4+TVQ3)",         2, { 0, 1, -1 } },
        { "XL_Uniform(All-TVQ4)",             1, { 0, -1, -1 } },
        { "3Tier_Hyb(TVQ4+TVQ3+TVQ2p5)",      3, { 0, 1, 2 } },
        { "M2D_2Tier_Zipf(TVQ2+TVQ1p5_2D)",   2, { 3, 4, -1 } },
        { "M2D_3Tier(TVQ2p5+TVQ2+TVQ1p5_2D)", 3, { 2, 3, 4 } },
    };

    int pass_b = 0, total_b = 0;
    for (int ci = 0; ci < 6; ++ci) {
        const auto & cfg = cfgs[ci];
        int exp_tier[E];
        ExpertDesc * tbl = (ExpertDesc *)b_etbl.map;
        uint32_t tcodes_arr[3] = { 0xFFu, 0xFFu, 0xFFu };
        for (int ti = 0; ti < cfg.n_tiers; ++ti) tcodes_arr[ti] = static_cast<uint32_t>(pool_codes[cfg.pool_idx[ti]]);
        const uint32_t tcodes_packed = (tcodes_arr[0] & 0xFFu) | ((tcodes_arr[1] & 0xFFu) << 8u) | ((tcodes_arr[2] & 0xFFu) << 16u);
        const bool hetero = (cfg.n_tiers > 1);

        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t h = (e * 131u + 17u) & 255u;
            int ti = 0;
            if (cfg.n_tiers == 2) ti = (h < 64u) ? 0 : 1;
            else if (cfg.n_tiers == 3) ti = (h < 64u) ? 0 : ((h < 160u) ? 1 : 2);
            exp_tier[e] = ti;
            const auto & le = lexp[cfg.pool_idx[ti]][e & 7u];
            tbl[e] = { le.gu_w.bda, le.gu_cb.bda, le.gu_sr.bda,
                       le.dn_w.bda, le.dn_cb.bda, le.dn_sr.bda,
                       le.gu.unit,  le.dn.unit, le.cid, le.cid };
        }

        for (uint32_t B : { 1u, 5u }) {
            for (uint32_t bud : (B == 1u ? std::vector<uint32_t>{0u} : std::vector<uint32_t>{0u, 14u})) {
                ++total_b;
                float * rlog = (float *)b_rlog.map;
                for (uint32_t t = 0; t < B; ++t) {
                    for (uint32_t e = 0; e < E; ++e) rlog[t * E + e] = nd(rng);
                    uint32_t picked[3] = { 0, 0, 0 };
                    for (uint32_t e = 0; e < E; ++e) {
                        int tr = exp_tier[e];
                        if (picked[tr] == 0u) { rlog[t * E + e] = 10.0f - (float)tr; picked[tr] = 1u; }
                    }
                    for (int tr = 0; tr < cfg.n_tiers; ++tr) {
                        for (uint32_t e = 20u + t * 25u + tr * 7u; e < E; ++e) {
                            if (exp_tier[e] == tr) { rlog[t * E + e] = 8.0f - 0.1f * tr; break; }
                        }
                    }
                }

                // Prepare linear A8 input + also build q_tvq2d for CPU 2D codes (TVQ3/TVQ2p5)
                std::vector<qc::tarkh::QuantInputA8> xqs(B);
                for (uint32_t t = 0; t < B; ++t) {
                    xqs[t].K = H;
                    xqs[t].scale = 0.05f + 0.01f * t;
                    xqs[t].q.resize(H);
                    for (uint32_t k = 0; k < H; ++k) xqs[t].q[k] = (int8_t)i8d(rng);
                    xqs[t].q_tvq2d.resize(H);
                    qc::tarkh::deinterleave_tvq2d(xqs[t].q.data(), xqs[t].q_tvq2d.data(), (int)H);
                    xqs[t].has_tvq2d = true;
                    std::memcpy((int8_t *)b_x_a8.map + t * H, xqs[t].q.data(), H);
                    ((float *)b_x_sc.map)[t] = xqs[t].scale;
                }

                std::memset(b_meta.map, 0, b_meta.sz);
                std::memset(b_ind.map, 0, b_ind.sz);
                std::memset(b_moe_gu.map, 0, b_moe_gu.sz);
                std::memset(b_moe_dn.map, 0, b_moe_dn.sz);
                std::memset(b_out.map, 0, b_out.sz);

                vk.begin();
                const bool emit_bkt = (B > 1u) || hetero;
                const uint32_t rflags = 1u | 2u | (emit_bkt ? 4u : 0u) | (hetero ? 16u : 0u);
                {
                    PcRouterTopk pc {
                        b_rlog.bda, b_act.bda, b_meta.bda, b_rw.bda, b_ind.bda, b_hit.bda,
                        hetero ? b_etbl.bda : 0ull, 0ull,
                        B, 6u, 8u, bud, rflags, 3u, 64u | (64u << 16u), 0u, tcodes_packed
                    };
                    vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rtr);
                    vk.cmdPC(vk.cb, pl_rtr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vk.cmdDisp(vk.cb, 1, 1, 1);
                }
                vk.barrier(true);

                auto dispatch_stage = [&](bool is_down, uint64_t a8, uint64_t sc, uint64_t y_out) {
                    const uint32_t N_o = is_down ? H : (2u * MI);
                    const uint32_t K_i = is_down ? MI : H;
                    const uint32_t md  = is_down ? 2u : 1u;
                    if (!hetero) {
                        const uint32_t cid = tcodes_arr[0];
                        if (B == 1u) {
                            VkPipelineLayout pl; VkPipeline p;
                            get_pipe(cid, is_down, 1u, pl, p);
                            PcTvq2 pc { b_etbl.bda, b_act.bda, b_meta.bda, a8, sc, y_out, b_rw.bda, N_o, K_i, 0u, md, 0u, 0u, 1.0f };
                            vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
                            vk.cmdPC(vk.cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                            vk.cmdDispInd(vk.cb, b_ind.buf, is_down ? 16u : 0u);
                        } else {
                            VkPipelineLayout plm, pls; VkPipeline pm, ps;
                            get_pipe(cid, is_down, B, plm, pm);
                            get_pipe(cid, is_down, 1u, pls, ps);
                            PcTvq2 pcm { b_etbl.bda, b_act.bda, b_meta.bda, a8, sc, y_out, b_rw.bda, N_o, K_i, 0u, md, 0u, 704u, 1.0f };
                            vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pm);
                            vk.cmdPC(vk.cb, plm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcm), &pcm);
                            vk.cmdDispInd(vk.cb, b_ind.buf, is_down ? 112u : 48u);
                            PcTvq2 pcs { b_etbl.bda, b_act.bda, b_meta.bda, a8, sc, y_out, b_rw.bda, N_o, K_i, 0u, md, 0u, 768u, 1.0f };
                            vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, ps);
                            vk.cmdPC(vk.cb, pls, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcs), &pcs);
                            vk.cmdDispInd(vk.cb, b_ind.buf, is_down ? 128u : 64u);
                        }
                    } else {
                        static constexpr uint32_t kMetaM[3]  = { 704u,  832u,  960u };
                        static constexpr uint32_t kMetaS[3]  = { 768u,  896u, 1024u };
                        static constexpr uint32_t kIndMGu[3] = {  48u,   80u,  176u };
                        static constexpr uint32_t kIndSGu[3] = {  64u,   96u,  192u };
                        static constexpr uint32_t kIndMDn[3] = { 112u,  144u,  208u };
                        static constexpr uint32_t kIndSDn[3] = { 128u,  160u,  224u };
                        for (int ti = 0; ti < cfg.n_tiers; ++ti) {
                            const uint32_t cid = tcodes_arr[ti];
                            if (B > 1u) {
                                VkPipelineLayout plm; VkPipeline pm;
                                get_pipe(cid, is_down, B, plm, pm);
                                PcTvq2 pcm { b_etbl.bda, b_act.bda, b_meta.bda, a8, sc, y_out, b_rw.bda, N_o, K_i, 0u, md, 0u, kMetaM[ti], 1.0f };
                                vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pm);
                                vk.cmdPC(vk.cb, plm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcm), &pcm);
                                vk.cmdDispInd(vk.cb, b_ind.buf, is_down ? kIndMDn[ti] : kIndMGu[ti]);
                            }
                            VkPipelineLayout pls; VkPipeline ps;
                            get_pipe(cid, is_down, 1u, pls, ps);
                            PcTvq2 pcs { b_etbl.bda, b_act.bda, b_meta.bda, a8, sc, y_out, b_rw.bda, N_o, K_i, 0u, md, 0u, kMetaS[ti], 1.0f };
                            vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, ps);
                            vk.cmdPC(vk.cb, pls, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcs), &pcs);
                            vk.cmdDispInd(vk.cb, b_ind.buf, is_down ? kIndSDn[ti] : kIndSGu[ti]);
                        }
                    }
                };

                dispatch_stage(false, b_x_a8.bda, b_x_sc.bda, b_moe_gu.bda);
                vk.barrier(false);
                {
                    PcSwiglu pc { b_moe_gu.bda, b_meta.bda, 0ull, 0ull, b_moe_a8.bda, b_moe_sc.bda, 0u, 0u };
                    vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_swg);
                    vk.cmdPC(vk.cb, pl_swg, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vk.cmdDispInd(vk.cb, b_ind.buf, 32u);
                }
                vk.barrier(false);
                dispatch_stage(true, b_moe_a8.bda, b_moe_sc.bda, b_moe_dn.bda);
                vk.barrier(false);
                {
                    PcMoeRed pc { b_moe_dn.bda, b_meta.bda, 0ull, 0ull, b_out.bda, B, H, 0u };
                    vk.cmdBind(vk.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_red);
                    vk.cmdPC(vk.cb, pl_red, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vk.cmdDisp(vk.cb, B * 8u, 1, 1);
                }
                vk.exec();

                // Independent C++ CPU verification!
                const uint32_t * act  = (const uint32_t *)b_act.map;
                const uint32_t * meta = (const uint32_t *)b_meta.map;
                const uint32_t * ind  = (const uint32_t *)b_ind.map;
                const float    * rw   = (const float    *)b_rw.map;
                const float    * g_gu = (const float    *)b_moe_gu.map;
                const int8_t   * g_a8 = (const int8_t   *)b_moe_a8.map;
                const float    * g_sc = (const float    *)b_moe_sc.map;
                const float    * g_dn = (const float    *)b_moe_dn.map;
                const float    * g_out = (const float   *)b_out.map;

                const uint32_t na = meta[0], ta = meta[1];
                uint32_t t_act[3] = {
                    emit_bkt ? (ind[13] + ind[17]) : na,
                    emit_bkt ? (ind[21] + ind[25]) : 0u,
                    emit_bkt ? (ind[45] + ind[49]) : 0u
                };
                const uint32_t bkt_sum = t_act[0] + t_act[1] + t_act[2];

                float max_gu_err = 0.0f, max_dn_err = 0.0f, max_red_err = 0.0f;
                std::vector<float> cpu_dn(ta * H);
                for (uint32_t ai = 0; ai < na; ++ai) {
                    const uint32_t eid = act[ai];
                    const uint32_t cnt = meta[2u + ai];
                    const uint32_t off = meta[258u + ai];
                    const auto & le = lexp[cfg.pool_idx[exp_tier[eid]]][eid & 7u];
                    auto vgu = le.gu.view();
                    auto vdn = le.dn.view();
                    for (uint32_t j = 0; j < cnt; ++j) {
                        const uint32_t slot = off + j;
                        const uint32_t tok  = meta[514u + slot];
                        std::vector<float> ref_gu(2u * MI);
                        const qc::tarkh::QuantInputA8 * xp = &xqs[tok];
                        float * yp = ref_gu.data();
                        qc::tarkh::matmul_batch_q8_ptrs(vgu, &xp, 1, &yp);
                        for (uint32_t r = 0; r < 2u * MI; ++r)
                            max_gu_err = std::max(max_gu_err, std::fabs(g_gu[slot * (2u * MI) + r] - ref_gu[r]));

                        qc::tarkh::QuantInputA8 mq;
                        mq.K = MI; mq.scale = g_sc[slot];
                        mq.q.assign(g_a8 + slot * MI, g_a8 + (slot + 1u) * MI);
                        if (vdn.is_2d()) {
                            mq.q_tvq2d.resize(MI);
                            qc::tarkh::deinterleave_tvq2d(mq.q.data(), mq.q_tvq2d.data(), (int)MI);
                            mq.has_tvq2d = true;
                        }
                        const qc::tarkh::QuantInputA8 * mp = &mq;
                        float * dp = cpu_dn.data() + slot * H;
                        qc::tarkh::matmul_batch_q8_ptrs(vdn, &mp, 1, &dp);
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
                        for (uint32_t k = 0; k < ka; ++k) acc += cpu_dn[meta[600u + t * 8u + k] * H + r];
                        max_red_err = std::max(max_red_err, std::fabs(g_out[t * H + r] - acc));
                    }
                }

                bool all_tiers = (t_act[0] > 0u);
                if (cfg.n_tiers >= 2) all_tiers = all_tiers && (t_act[1] > 0u);
                if (cfg.n_tiers >= 3) all_tiers = all_tiers && (t_act[2] > 0u);
                const bool ok = (bkt_sum == na && all_tiers && max_gu_err == 0.0f && max_dn_err == 0.0f && max_red_err == 0.0f);
                if (ok) ++pass_b; else ++fails;
                std::printf("  [%s] %-30s B=%u bud=%2u | active=%2u (t0=%u t1=%u t2=%u) | gu=%.2e dn=%.2e red=%.2e\n",
                            ok ? "PASS" : "FAIL", cfg.name, B, bud, na, t_act[0], t_act[1], t_act[2],
                            max_gu_err, max_dn_err, max_red_err);
            }
        }
    }

    // PART C: UMA VkQuantaPool cold-miss abort check on 3-Tier (TVQ4 + TVQ3 + TVQ2p5)
    {
        ++total_b;
        ExpertDesc * tbl = (ExpertDesc *)b_etbl.map;
        const uint32_t * act = (const uint32_t *)b_act.map;
        const uint32_t * meta = (const uint32_t *)b_meta.map;
        uint32_t evicted_e = act[0];
        uint64_t saved_gu = tbl[evicted_e].gu_w, saved_dn = tbl[evicted_e].dn_w;
        tbl[evicted_e].gu_w = 0ull; tbl[evicted_e].dn_w = 0ull;

        uint32_t * miss = (uint32_t *)b_miss.map;
        miss[0] = 0u; miss[1] = 0xFFFFFFFFu;
        vk.begin();
        PcRouterTopk pc {
            b_rlog.bda, b_act.bda, b_meta.bda, b_rw.bda, b_ind.bda, 0ull,
            b_etbl.bda, b_miss.bda,
            5u, 6u, 8u, 14u, 1u | 2u | 4u | 8u | 16u, 3u, 64u | (64u << 16u), 0u,
            1u | (0u << 8u) | (7u << 16u)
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
        tbl[evicted_e].gu_w = saved_gu; tbl[evicted_e].dn_w = saved_dn;
        if (ok_miss) ++pass_b; else ++fails;
        std::printf("  [%s] XL/L UMA VkQuantaPool cold-miss abort | evicted_e=%u logged_cnt=%u logged_e=%u sum_ind=%u\n",
                    ok_miss ? "PASS" : "FAIL", evicted_e, miss[0], miss[3], sum_ind_y);
    }

    std::printf("PART B+C Summary: %d/%d PASS\n", pass_b, total_b);
    std::printf("\n=== OVERALL TVQ2p5/TVQ3/TVQ4 0-ULP RESULT: %s (fails=%d) ===\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails ? 1 : 0;
}
