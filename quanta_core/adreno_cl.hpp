// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#include "batch_kernels.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include <string>
#include <thread>
#include <vector>

namespace qc {

// Minimal zero-dependency runtime OpenCL 3.0 loader for Qualcomm Adreno 750
// (no compile-time OpenCL headers or SDK required!).
class AdrenoCL {
public:
    using cl_int = int32_t;
    using cl_uint = uint32_t;
    using cl_ulong = uint64_t;
    using cl_bitfield = uint64_t;
    using cl_platform_id = void *;
    using cl_device_id = void *;
    using cl_context = void *;
    using cl_command_queue = void *;
    using cl_mem = void *;
    using cl_program = void *;
    using cl_kernel = void *;
    using cl_event = void *;

    static constexpr cl_bitfield CL_DEVICE_TYPE_GPU = (1ULL << 2);
    static constexpr cl_uint CL_DEVICE_NAME = 0x102B;
    static constexpr cl_uint CL_DEVICE_VERSION = 0x102F;
    static constexpr cl_uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
    static constexpr cl_uint CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C;
    static constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
    static constexpr cl_uint CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
    static constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183;
    static constexpr cl_bitfield CL_MEM_READ_WRITE = (1ULL << 0);
    static constexpr cl_bitfield CL_MEM_WRITE_ONLY = (1ULL << 1);
    static constexpr cl_bitfield CL_MEM_READ_ONLY  = (1ULL << 2);
    static constexpr cl_bitfield CL_MEM_USE_HOST_PTR = (1ULL << 3);
    static constexpr cl_bitfield CL_MEM_ALLOC_HOST_PTR = (1ULL << 4);
    static constexpr cl_bitfield CL_MEM_COPY_HOST_PTR = (1ULL << 5);

    AdrenoCL() = default;
    ~AdrenoCL() { shutdown(); }
    AdrenoCL(const AdrenoCL &) = delete;
    AdrenoCL & operator=(const AdrenoCL &) = delete;

    bool available() const { return ready_; }
    const std::string & device_name() const { return dev_name_; }
    const std::string & cl_version() const { return cl_ver_; }
    uint32_t compute_units() const { return cu_count_; }
    uint32_t max_clock_mhz() const { return max_clk_; }

    bool init() {
        if (ready_) return true;
        static const char * kLibs[] = {
            "/vendor/lib64/libOpenCL.so",
            "libOpenCL.so",
            "/system/vendor/lib64/libOpenCL.so",
            "libOpenCL.so.1",
            nullptr
        };
        for (int i = 0; kLibs[i]; ++i) {
            lib_ = ::dlopen(kLibs[i], RTLD_NOW | RTLD_LOCAL);
            if (lib_) break;
        }
        if (!lib_) return false;

        #define LOAD_CL(fn) fn##_ = reinterpret_cast<decltype(fn##_)>(::dlsym(lib_, #fn)); if (!fn##_) return false
        LOAD_CL(clGetPlatformIDs);
        LOAD_CL(clGetDeviceIDs);
        LOAD_CL(clGetDeviceInfo);
        LOAD_CL(clCreateContext);
        LOAD_CL(clCreateCommandQueue);
        LOAD_CL(clCreateBuffer);
        LOAD_CL(clEnqueueWriteBuffer);
        LOAD_CL(clEnqueueReadBuffer);
        LOAD_CL(clCreateProgramWithSource);
        LOAD_CL(clBuildProgram);
        LOAD_CL(clGetProgramBuildInfo);
        LOAD_CL(clCreateKernel);
        LOAD_CL(clSetKernelArg);
        LOAD_CL(clEnqueueNDRangeKernel);
        LOAD_CL(clFinish);
        LOAD_CL(clReleaseMemObject);
        LOAD_CL(clReleaseKernel);
        LOAD_CL(clReleaseProgram);
        LOAD_CL(clReleaseCommandQueue);
        LOAD_CL(clReleaseContext);
        #undef LOAD_CL

        cl_uint np = 0;
        if (clGetPlatformIDs_(0, nullptr, &np) != 0 || np == 0) return false;
        std::vector<cl_platform_id> plats(np);
        clGetPlatformIDs_(np, plats.data(), nullptr);

        for (auto p : plats) {
            cl_uint nd = 0;
            if (clGetDeviceIDs_(p, CL_DEVICE_TYPE_GPU, 1, &dev_, &nd) == 0 && nd > 0) {
                plat_ = p;
                break;
            }
        }
        if (!dev_) return false;

        char buf[256] = {};
        clGetDeviceInfo_(dev_, CL_DEVICE_NAME, sizeof(buf) - 1, buf, nullptr);
        dev_name_ = buf;
        std::memset(buf, 0, sizeof(buf));
        clGetDeviceInfo_(dev_, CL_DEVICE_VERSION, sizeof(buf) - 1, buf, nullptr);
        cl_ver_ = buf;
        clGetDeviceInfo_(dev_, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu_count_), &cu_count_, nullptr);
        clGetDeviceInfo_(dev_, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(max_clk_), &max_clk_, nullptr);
        clGetDeviceInfo_(dev_, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_mem_), &global_mem_, nullptr);

        cl_int err = 0;
        ctx_ = clCreateContext_(nullptr, 1, &dev_, nullptr, nullptr, &err);
        if (!ctx_ || err != 0) return false;
        queue_ = clCreateCommandQueue_(ctx_, dev_, 0, &err);
        if (!queue_ || err != 0) return false;

        if (!build_kernels()) return false;
        ready_ = true;
        return true;
    }

    // Run comprehensive Adreno 750 vs CPU vs Dual-Channel CPU+GPU hardware benchmark!
    void run_benchmark(ThreadPool & pool) {
        if (!init()) {
            std::printf("AdrenoCL: OpenCL GPU not available on this host.\n");
            return;
        }
        std::printf("=== Adreno 750 OpenCL Probe ===\n");
        std::printf("Device: %s | %s | CUs=%u | MaxClk=%u MHz | GlobalMem=%.2f GiB\n",
                    dev_name_.c_str(), cl_ver_.c_str(), cu_count_, max_clk_,
                    global_mem_ / 1073741824.0);

        using Clock = std::chrono::steady_clock;

        // 1) Pure GPU DRAM Read Bandwidth (256 MiB uint4 coalesced stream, 16 iters)
        constexpr size_t kBytes = 256ULL * 1024 * 1024;
        constexpr size_t kVecs = kBytes / 16; // uint4 = 16 bytes
        void * host_buf = nullptr;
        if (qc::qc_aligned_alloc(&host_buf, 4096, kBytes) != 0) return;
        std::memset(host_buf, 0x33, kBytes);

        cl_int err = 0;
        cl_mem d_in = clCreateBuffer_(ctx_, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, kBytes, host_buf, &err);
        const size_t n_wg = 1024;
        const size_t lws = 128;
        const size_t gws = n_wg * lws;
        cl_mem d_out = clCreateBuffer_(ctx_, CL_MEM_WRITE_ONLY, n_wg * 4, nullptr, &err);
        const uint32_t n_vecs_u32 = static_cast<uint32_t>(kVecs);

        clSetKernelArg_(k_bw_, 0, sizeof(cl_mem), &d_in);
        clSetKernelArg_(k_bw_, 1, sizeof(cl_mem), &d_out);
        clSetKernelArg_(k_bw_, 2, sizeof(uint32_t), &n_vecs_u32);

        // Warmup
        clEnqueueNDRangeKernel_(queue_, k_bw_, 1, nullptr, &gws, &lws, 0, nullptr, nullptr);
        clFinish_(queue_);

        constexpr int kIters = 10;
        auto t0 = Clock::now();
        for (int it = 0; it < kIters; ++it) {
            clEnqueueNDRangeKernel_(queue_, k_bw_, 1, nullptr, &gws, &lws, 0, nullptr, nullptr);
        }
        clFinish_(queue_);
        double dt_gpu = std::chrono::duration<double>(Clock::now() - t0).count();
        double gpu_gbs = (double(kBytes) * kIters / 1e9) / dt_gpu;
        std::printf("1) Adreno 750 standalone DRAM read (256 MiB): %.2f GB/s (%.2f ms/pass)\n",
                    gpu_gbs, (dt_gpu * 1000.0) / kIters);

        // 2) Dual-Channel Simultaneous CPU (6 fast cores) + Adreno 750 DRAM read!
        // GPU reads first half (128 MiB), CPU 6 cores read second half (128 MiB) simultaneously!
        const uint32_t half_vecs = static_cast<uint32_t>(kVecs / 2);
        clSetKernelArg_(k_bw_, 2, sizeof(uint32_t), &half_vecs);
        const uint8_t * cpu_half = static_cast<const uint8_t *>(host_buf) + kBytes / 2;
        volatile uint64_t cpu_sink = 0;

        pool.begin_active();
        auto t1 = Clock::now();
        for (int it = 0; it < kIters; ++it) {
            clEnqueueNDRangeKernel_(queue_, k_bw_, 1, nullptr, &gws, &lws, 0, nullptr, nullptr);
            // Simultaneously stream 128 MiB on 6 fast CPU cores!
            const int n_chunks = 64;
            const size_t chunk_sz = (kBytes / 2) / n_chunks;
            pool.parallel_steal(n_chunks, 1, [&](int c0, int c1) {
                uint64_t s = 0;
                for (int c = c0; c < c1; ++c) {
                    const uint64_t * p = reinterpret_cast<const uint64_t *>(cpu_half + static_cast<size_t>(c) * chunk_sz);
                    const size_t cnt = chunk_sz / 8;
                    for (size_t j = 0; j < cnt; j += 8) s += p[j] + p[j + 4];
                }
                cpu_sink ^= s;
            });
            clFinish_(queue_);
        }
        double dt_dual = std::chrono::duration<double>(Clock::now() - t1).count();
        pool.end_active();
        double dual_gbs = (double(kBytes) * kIters / 1e9) / dt_dual;
        std::printf("2) Dual-Channel CPU(6c)+Adreno 750 simultaneous DRAM read (256 MiB): %.2f GB/s (%.2f ms/pass)\n",
                    dual_gbs, (dt_dual * 1000.0) / kIters);

        clReleaseMemObject_(d_in);
        clReleaseMemObject_(d_out);
        qc::qc_aligned_free(host_buf);

        // 3) Adreno 750 Q4_0 x FP32 Batched GEMM (M=3072, K=2304, B=1,4,8,16,32,64) vs CPU PackedQ4_0!
        constexpr int M = 3072, K = 2304, NB = K / 32;
        const size_t w_bytes = static_cast<size_t>(M) * NB * sizeof(BlockQ4_0);
        void * w_host = nullptr;
        if (qc::qc_aligned_alloc(&w_host, 4096, w_bytes) != 0) return;
        auto * wb = static_cast<BlockQ4_0 *>(w_host);
        for (size_t i = 0; i < static_cast<size_t>(M) * NB; ++i) {
            wb[i].d = fp32_to_fp16(0.05f);
            for (int j = 0; j < 16; ++j) wb[i].qs[j] = static_cast<uint8_t>((i + j) & 0xFF);
        }
        cl_mem d_w = clCreateBuffer_(ctx_, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, w_bytes, w_host, &err);

        // Also pack CPU reference matrix for direct apples-to-apples comparison!
        TensorInfo ti; ti.ne[0] = K; ti.ne[1] = M; ti.type = TensorType::Q4_0; ti.data = static_cast<const uint8_t *>(w_host);
        PackedQ4_0 pcpu; pcpu.allocate(M, K, 32);
        for (int g = 0; g < M / 4; ++g) pcpu.pack_row_group(ti, g * 4);

        const int bs_list[] = {1, 4, 8, 16, 32, 64};
        std::printf("3) Q4_0 GEMM [M=3072, K=2304] (3.80 MiB weights): Adreno 750 OpenCL vs CPU NEON\n");
        for (int B : bs_list) {
            std::vector<float> x_f32(static_cast<size_t>(B) * K, 0.25f);
            std::vector<float> y_gpu(static_cast<size_t>(B) * M, 0.0f);
            cl_mem d_x = clCreateBuffer_(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, x_f32.size() * 4, x_f32.data(), &err);
            cl_mem d_y = clCreateBuffer_(ctx_, CL_MEM_WRITE_ONLY, y_gpu.size() * 4, nullptr, &err);

            const uint32_t m_u = M, nb_u = NB, b_u = B;
            clSetKernelArg_(k_gemm_q4_, 0, sizeof(cl_mem), &d_w);
            clSetKernelArg_(k_gemm_q4_, 1, sizeof(cl_mem), &d_x);
            clSetKernelArg_(k_gemm_q4_, 2, sizeof(cl_mem), &d_y);
            clSetKernelArg_(k_gemm_q4_, 3, sizeof(uint32_t), &m_u);
            clSetKernelArg_(k_gemm_q4_, 4, sizeof(uint32_t), &nb_u);
            clSetKernelArg_(k_gemm_q4_, 5, sizeof(uint32_t), &b_u);

            size_t g2[2] = { static_cast<size_t>(M), static_cast<size_t>((B + 3) / 4) };
            size_t l2[2] = { 64, 1 };
            clEnqueueNDRangeKernel_(queue_, k_gemm_q4_, 2, nullptr, g2, l2, 0, nullptr, nullptr);
            clFinish_(queue_);

            const int reps = B <= 8 ? 40 : 15;
            auto tg0 = Clock::now();
            for (int r = 0; r < reps; ++r) {
                clEnqueueNDRangeKernel_(queue_, k_gemm_q4_, 2, nullptr, g2, l2, 0, nullptr, nullptr);
            }
            clFinish_(queue_);
            double gpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - tg0).count() / reps;

            // CPU NEON batched comparison
            std::vector<std::vector<BlockQ8_0>> xq8(B, std::vector<BlockQ8_0>(NB));
            std::vector<std::vector<float>> ycpu(B, std::vector<float>(M));
            std::vector<const BlockQ8_0 *> xp(B);
            std::vector<float *> yp(B);
            for (int b = 0; b < B; ++b) {
                quantize_q8_0(x_f32.data() + static_cast<size_t>(b) * K, xq8[b].data(), K);
                xp[b] = xq8[b].data();
                yp[b] = ycpu[b].data();
            }
            pool.begin_active();
            auto tc0 = Clock::now();
            for (int r = 0; r < reps; ++r) {
                pool.parallel_steal(M, 128, [&](int r0, int r1) {
                    matvec_packed_q4_0_batch(pcpu, r0, r1, xp.data(), B, yp.data());
                });
            }
            double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count() / reps;
            pool.end_active();

            const double gflops = (2.0 * M * K * B) / 1e9;
            std::printf("   B=%2d | Adreno750: %6.3f ms (%5.1f GF/s) | CPU NEON: %6.3f ms (%5.1f GF/s) | speedup=%.2fx\n",
                        B, gpu_ms, gflops / (gpu_ms * 1e-3), cpu_ms, gflops / (cpu_ms * 1e-3), cpu_ms / gpu_ms);

            clReleaseMemObject_(d_x);
            clReleaseMemObject_(d_y);
        }
        clReleaseMemObject_(d_w);
        qc::qc_aligned_free(w_host);
        std::fflush(stdout);
    }

private:
    void * lib_ = nullptr;
    cl_platform_id plat_ = nullptr;
    cl_device_id dev_ = nullptr;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program prog_ = nullptr;
    cl_kernel k_bw_ = nullptr;
    cl_kernel k_gemm_q4_ = nullptr;
    bool ready_ = false;
    std::string dev_name_, cl_ver_;
    uint32_t cu_count_ = 0, max_clk_ = 0;
    uint64_t global_mem_ = 0;

    cl_int (*clGetPlatformIDs_)(cl_uint, cl_platform_id *, cl_uint *) = nullptr;
    cl_int (*clGetDeviceIDs_)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *) = nullptr;
    cl_int (*clGetDeviceInfo_)(cl_device_id, cl_uint, size_t, void *, size_t *) = nullptr;
    cl_context (*clCreateContext_)(const void *, cl_uint, const cl_device_id *, void *, void *, cl_int *) = nullptr;
    cl_command_queue (*clCreateCommandQueue_)(cl_context, cl_device_id, cl_bitfield, cl_int *) = nullptr;
    cl_mem (*clCreateBuffer_)(cl_context, cl_bitfield, size_t, void *, cl_int *) = nullptr;
    cl_int (*clEnqueueWriteBuffer_)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (*clEnqueueReadBuffer_)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_program (*clCreateProgramWithSource_)(cl_context, cl_uint, const char **, const size_t *, cl_int *) = nullptr;
    cl_int (*clBuildProgram_)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *) = nullptr;
    cl_int (*clGetProgramBuildInfo_)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *) = nullptr;
    cl_kernel (*clCreateKernel_)(cl_program, const char *, cl_int *) = nullptr;
    cl_int (*clSetKernelArg_)(cl_kernel, cl_uint, size_t, const void *) = nullptr;
    cl_int (*clEnqueueNDRangeKernel_)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (*clFinish_)(cl_command_queue) = nullptr;
    cl_int (*clReleaseMemObject_)(cl_mem) = nullptr;
    cl_int (*clReleaseKernel_)(cl_kernel) = nullptr;
    cl_int (*clReleaseProgram_)(cl_program) = nullptr;
    cl_int (*clReleaseCommandQueue_)(cl_command_queue) = nullptr;
    cl_int (*clReleaseContext_)(cl_context) = nullptr;

    bool build_kernels() {
        static const char * kSrc = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void bw_stream(__global const uint4 * restrict in,
                        __global uint * restrict out,
                        const uint n_vecs) {
    uint gid = get_global_id(0);
    uint stride = get_global_size(0);
    uint4 acc = (uint4)(0);
    for (uint i = gid; i < n_vecs; i += stride) {
        acc ^= in[i];
    }
    if (get_local_id(0) == 0) {
        out[get_group_id(0)] = acc.x ^ acc.y ^ acc.z ^ acc.w;
    }
}

// 4-token-per-thread vectorized Q4_0 x FP32 GEMM (4x fewer weight reads + uchar4/float4 loads!)
__kernel void gemm_q4_0(__global const uchar * restrict w,
                        __global const float * restrict x,
                        __global float * restrict y,
                        const uint M, const uint NB, const uint B) {
    uint row = get_global_id(0);
    uint tb  = get_global_id(1) * 4u;
    if (row >= M || tb >= B) return;

    const uint K = NB * 32u;
    __global const uchar * wp = w + (ulong)row * (ulong)(NB * 18u);
    uint t0 = tb;
    uint t1 = min(tb + 1u, B - 1u);
    uint t2 = min(tb + 2u, B - 1u);
    uint t3 = min(tb + 3u, B - 1u);

    __global const float * x0 = x + (ulong)t0 * (ulong)K;
    __global const float * x1 = x + (ulong)t1 * (ulong)K;
    __global const float * x2 = x + (ulong)t2 * (ulong)K;
    __global const float * x3 = x + (ulong)t3 * (ulong)K;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = 0; ib < NB; ++ib) {
        __global const uchar * bp = wp + ib * 18u;
        float d = (float)as_half((ushort)(bp[0] | ((ushort)bp[1] << 8)));
        uint off = ib * 32u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll 4
        for (uint g = 0; g < 16u; g += 4u) {
            uchar4 q = vload4(0, bp + 2u + g);
            float4 ql = convert_float4(convert_int4(q & (uchar4)(0x0Fu)) - (int4)(8));
            float4 qh = convert_float4(convert_int4(q >> (uchar4)(4u))   - (int4)(8));
            a0 += dot(ql, vload4(0, x0 + off + g)) + dot(qh, vload4(0, x0 + off + g + 16u));
            a1 += dot(ql, vload4(0, x1 + off + g)) + dot(qh, vload4(0, x1 + off + g + 16u));
            a2 += dot(ql, vload4(0, x2 + off + g)) + dot(qh, vload4(0, x2 + off + g + 16u));
            a3 += dot(ql, vload4(0, x3 + off + g)) + dot(qh, vload4(0, x3 + off + g + 16u));
        }
        s0 = fma(a0, d, s0);
        s1 = fma(a1, d, s1);
        s2 = fma(a2, d, s2);
        s3 = fma(a3, d, s3);
    }
    y[(ulong)t0 * (ulong)M + row] = s0;
    if (tb + 1u < B) y[(ulong)t1 * (ulong)M + row] = s1;
    if (tb + 2u < B) y[(ulong)t2 * (ulong)M + row] = s2;
    if (tb + 3u < B) y[(ulong)t3 * (ulong)M + row] = s3;
}
)CL";
        cl_int err = 0;
        const size_t len = std::strlen(kSrc);
        prog_ = clCreateProgramWithSource_(ctx_, 1, &kSrc, &len, &err);
        if (!prog_ || err != 0) return false;
        err = clBuildProgram_(prog_, 1, &dev_, "-cl-fast-relaxed-math -cl-mad-enable", nullptr, nullptr);
        if (err != 0) {
            char log[2048] = {};
            clGetProgramBuildInfo_(prog_, dev_, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, nullptr);
            std::fprintf(stderr, "AdrenoCL build error: %s\n", log);
            return false;
        }
        k_bw_ = clCreateKernel_(prog_, "bw_stream", &err);
        k_gemm_q4_ = clCreateKernel_(prog_, "gemm_q4_0", &err);
        return k_bw_ && k_gemm_q4_;
    }

    void shutdown() {
        if (k_bw_) clReleaseKernel_(k_bw_);
        if (k_gemm_q4_) clReleaseKernel_(k_gemm_q4_);
        if (prog_) clReleaseProgram_(prog_);
        if (queue_) clReleaseCommandQueue_(queue_);
        if (ctx_) clReleaseContext_(ctx_);
        k_bw_ = k_gemm_q4_ = nullptr;
        prog_ = nullptr; queue_ = nullptr; ctx_ = nullptr;
        ready_ = false;
        if (lib_) { ::dlclose(lib_); lib_ = nullptr; }
    }
};

} // namespace qc
