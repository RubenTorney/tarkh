#pragma once

#include "adreno_vk.hpp"
#include "pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace qc {

struct CalibrationReport {
    int total_cpus = 1;
    int fast_cpus = 1;
    int best_threads = 1;
    double peak_cpu_gbs = 0.0;
    std::string gpu_name = "none";
    bool gpu_vulkan = false;
    bool gpu_uma = false;
    double gpu_b32_speedup = 0.0;
    bool recommend_gpu_prefill = false;
    uint64_t mem_total_mib = 0;
    uint64_t mem_avail_mib = 0;
    int recommend_ctx = 8192;
    int recommend_kv_hot = 4096;
};

inline void read_meminfo_mib(uint64_t & total_mib, uint64_t & avail_mib) {
    total_mib = 0;
    avail_mib = 0;
#if defined(__APPLE__)
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, nullptr, 0) == 0) {
        total_mib = mem / (1024ULL * 1024ULL);
        avail_mib = (total_mib * 55) / 100; // conservative iOS Jetsam headroom estimate
    }
#else
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        uint64_t kb = 0;
        if (line.rfind("MemTotal:", 0) == 0 && std::sscanf(line.c_str(), "MemTotal: %llu kB", reinterpret_cast<unsigned long long *>(&kb)) == 1) {
            total_mib = kb / 1024;
        } else if (line.rfind("MemAvailable:", 0) == 0 && std::sscanf(line.c_str(), "MemAvailable: %llu kB", reinterpret_cast<unsigned long long *>(&kb)) == 1) {
            avail_mib = kb / 1024;
        }
    }
#endif
}

inline CalibrationReport run_device_calibration(bool json_out = false) {
    CalibrationReport rep;
    rep.total_cpus = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    auto fast = detect_fast_cpus(0);
    rep.fast_cpus = static_cast<int>(fast.size());
    read_meminfo_mib(rep.mem_total_mib, rep.mem_avail_mib);

    // 1) Sweep CPU thread counts on a real 21.2 MiB PackedQ4_0 matvec (M=16384, K=2304)
    //    exceeding mobile L3 cache, with zero shared writes, to find the true optimal core cluster!
    constexpr int kCalM = 16384;
    constexpr int kCalK = 2304;
    const size_t kBytes = PackedQ4_0::required_bytes(kCalM, kCalK, 32);
    void * buf = nullptr;
    if (posix_memalign(&buf, 64, kBytes) == 0 && buf) {
        std::memset(buf, 0x3C, kBytes);
        PackedQ4_0 pcal;
        pcal.attach_external(buf, kCalM, kCalK, 32);
        std::vector<float> xf(kCalK, 0.1f);
        std::vector<BlockQ8_0> xq(kCalK / 32);
        quantize_q8_0(xf.data(), xq.data(), kCalK);
        std::vector<float> yf(kCalM, 0.0f);

        std::vector<int> candidates;
        for (int t : {2, 4, rep.fast_cpus, rep.total_cpus}) {
            if (t >= 1 && t <= rep.total_cpus && std::find(candidates.begin(), candidates.end(), t) == candidates.end()) {
                candidates.push_back(t);
            }
        }
        std::sort(candidates.begin(), candidates.end());

        for (int t : candidates) {
            ThreadPool pool(t);
            pool.begin_active();
            auto sweep = [&]() {
                pool.parallel_steal(kCalM, 128, [&](int r0, int r1) {
                    matvec_packed_q4_0(pcal, r0, r1, xq.data(), yf.data());
                });
            };
            sweep(); // warmup DVFS + TLB + worker wakeup
            sweep();
            constexpr int kReps = 7;
            std::vector<double> times_s(kReps);
            for (int r = 0; r < kReps; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                sweep();
                times_s[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            pool.end_active();
            std::sort(times_s.begin(), times_s.end());
            double dt = times_s[kReps / 2]; // median immune to OS preemption spikes
            double gbs = (double(kBytes) / 1e9) / std::max(1e-6, dt);
            if (!json_out) {
                std::printf("  [cal] threads=%d -> %.2f GB/s (PackedQ4_0 median)\n", t, gbs);
            }
            if (gbs > rep.peak_cpu_gbs) {
                rep.peak_cpu_gbs = gbs;
                rep.best_threads = t;
            }
        }
        std::free(buf);
    } else {
        rep.best_threads = rep.fast_cpus;
    }

    // 2) Probe Vulkan GPU (Adreno / Mali / Xclipse / PowerVR) + B=32 Q4_0 GEMM speedup vs CPU!
    AdrenoVk vk;
    if (vk.init()) {
        rep.gpu_vulkan = true;
        rep.gpu_uma = vk.unified_uma();
        rep.gpu_name = vk.device_name();
        if (rep.gpu_uma) {
            constexpr uint32_t M = 2304, K = 2304, B = 32;
            const size_t wb = PackedQ4_0::required_bytes(M, K, 32);
            AdrenoVk::Buf w_uma;
            if (vk.alloc_uma(wb, w_uma) && w_uma.mapped) {
                std::memset(w_uma.mapped, 0x3C, wb);
                PackedQ4_0 pcpu;
                pcpu.attach_external(w_uma.mapped, M, K, 32);
                std::vector<std::vector<float>> xf(B, std::vector<float>(K, 0.1f));
                std::vector<std::vector<float>> yf(B, std::vector<float>(M, 0.0f));
                std::vector<std::vector<BlockQ8_0>> xq(B, std::vector<BlockQ8_0>(K / 32));
                std::vector<const float *> xfp(B);
                std::vector<const BlockQ8_0 *> xqp(B);
                std::vector<float *> yfp(B);
                for (uint32_t b = 0; b < B; ++b) {
                    quantize_q8_0(xf[b].data(), xq[b].data(), K);
                    xfp[b] = xf[b].data(); xqp[b] = xq[b].data(); yfp[b] = yf[b].data();
                }
                // Warmup + time GPU
                vk.gemm_packed_q4(w_uma, M, K, xfp.data(), B, yfp.data());
                auto tg0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 5; ++r) vk.gemm_packed_q4(w_uma, M, K, xfp.data(), B, yfp.data());
                double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count() / 5.0;

                ThreadPool pool(rep.best_threads);
                pool.begin_active();
                auto tc0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 5; ++r) {
                    pool.parallel_steal(M, 128, [&](int r0, int r1) {
                        matvec_packed_q4_0_batch(pcpu, r0, r1, xqp.data(), B, yfp.data());
                    });
                }
                double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count() / 5.0;
                pool.end_active();

                rep.gpu_b32_speedup = cpu_ms / std::max(0.01, gpu_ms);
                rep.recommend_gpu_prefill = (rep.gpu_b32_speedup >= 1.15);
                vk.free_uma(w_uma);
            }
        }
    }

    // 3) Recommend safe context & KV hot-RAM budget based on MemAvailable
    if (rep.mem_avail_mib >= 7000) {
        rep.recommend_ctx = 32768;
        rep.recommend_kv_hot = 16384;
    } else if (rep.mem_avail_mib >= 4500) {
        rep.recommend_ctx = 16384;
        rep.recommend_kv_hot = 8192;
    } else {
        rep.recommend_ctx = 8192;
        rep.recommend_kv_hot = 4096;
    }

    if (json_out) {
        std::printf(
            "{\"total_cpus\":%d,\"fast_cpus\":%d,\"best_threads\":%d,\"peak_cpu_gbs\":%.2f,"
            "\"gpu_name\":\"%s\",\"gpu_vulkan\":%s,\"gpu_uma\":%s,\"gpu_b32_speedup\":%.2f,"
            "\"recommend_gpu_prefill\":%s,\"mem_total_mib\":%llu,\"mem_avail_mib\":%llu,"
            "\"recommend_ctx\":%d,\"recommend_kv_hot\":%d}\n",
            rep.total_cpus, rep.fast_cpus, rep.best_threads, rep.peak_cpu_gbs,
            rep.gpu_name.c_str(), rep.gpu_vulkan ? "true" : "false", rep.gpu_uma ? "true" : "false",
            rep.gpu_b32_speedup, rep.recommend_gpu_prefill ? "true" : "false",
            static_cast<unsigned long long>(rep.mem_total_mib),
            static_cast<unsigned long long>(rep.mem_avail_mib),
            rep.recommend_ctx, rep.recommend_kv_hot
        );
    } else {
        std::printf(
            "=== Quanta Auto-Calibration ===\n"
            "CPU: %d total / %d fast cores | optimal threads=%d (%.2f GB/s DRAM)\n"
            "GPU: %s | vulkan=%d uma=%d | B=32 GEMM speedup=%.2fx | recommend_gpu_prefill=%d\n"
            "RAM: %llu MiB total / %llu MiB avail | recommend ctx=%d (hot KV=%d, spill->128k)\n",
            rep.total_cpus, rep.fast_cpus, rep.best_threads, rep.peak_cpu_gbs,
            rep.gpu_name.c_str(), rep.gpu_vulkan ? 1 : 0, rep.gpu_uma ? 1 : 0,
            rep.gpu_b32_speedup, rep.recommend_gpu_prefill ? 1 : 0,
            static_cast<unsigned long long>(rep.mem_total_mib),
            static_cast<unsigned long long>(rep.mem_avail_mib),
            rep.recommend_ctx, rep.recommend_kv_hot
        );
    }
    std::fflush(stdout);
    return rep;
}

} // namespace qc
