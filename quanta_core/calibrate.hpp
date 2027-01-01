// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#include "adreno_vk.hpp"
#include "pool.hpp"
#include "tarkh_telemetry.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace qc {

struct CalibrationReport {
    int total_cpus = 1;
    int physical_cores = 1;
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
    // Tarkh hardware telemetry & 3-point Efficiency Knee sweep
    std::string soc_name;
    std::string isa;
    double temp_c = -1.0;
    double power_w = -1.0;
    int efficiency_knee_threads = 1;
    int efficiency_knee_duty_pct = 100;
    std::vector<EfficiencyPoint> efficiency_curve;
    std::string recommend_power_mode = "max";
    // Hardware Doctor recommendations (auto compute mode + RAM-matched v2.1 model tier)
    std::string recommend_compute_mode = "cpu";
    std::string recommend_model_tier = "M";
    std::string recommend_primary_model = "Qwen4-35B-A3B-Tarkh-v2-M.tarkh";
    std::string recommend_fast_model = "MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh";
    std::string doctor_verdict;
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
    const auto topo = detect_cpu_topology();
    rep.total_cpus = topo.logical_threads;
    auto fast = detect_fast_cpus(0);
    rep.fast_cpus = std::max(1, static_cast<int>(fast.size()));
#if defined(__x86_64__) || defined(__i386__)
    rep.physical_cores = std::max(rep.fast_cpus, topo.physical_cores);
#else
    rep.physical_cores = topo.physical_cores;
#endif
    rep.soc_name = read_soc_name();
    rep.isa = active_isa();
    read_meminfo_mib(rep.mem_total_mib, rep.mem_avail_mib);

    // 1) Sweep CPU thread counts on a real 21.2 MiB PackedQ4_0 matvec (M=16384, K=2304)
    //    exceeding mobile L3 cache, with zero shared writes, to find the true optimal core cluster!
    constexpr int kCalM = 16384;
    constexpr int kCalK = 2304;
    const size_t kBytes = PackedQ4_0::required_bytes(kCalM, kCalK, 32);
    void * buf = nullptr;
    std::map<int, double> measured_gbs;
    std::map<int, double> measured_w;
    if (qc::qc_aligned_alloc(&buf, 64, kBytes) == 0 && buf) {
        std::memset(buf, 0x3C, kBytes);
        PackedQ4_0 pcal;
        pcal.attach_external(buf, kCalM, kCalK, 32);
        std::vector<float> xf(kCalK, 0.1f);
        std::vector<BlockQ8_0> xq(kCalK / 32);
        quantize_q8_0(xf.data(), xq.data(), kCalK);
        std::vector<float> yf(kCalM, 0.0f);

        auto probe_threads = [&](int t, int reps, bool log_line) -> double {
            auto it = measured_gbs.find(t);
            if (it != measured_gbs.end()) return it->second;
            ThreadPool pool(t);
            pool.begin_active();
            auto sweep = [&]() {
                pool.parallel_steal(kCalM, 128, [&](int r0, int r1) {
                    matvec_packed_q4_0(pcal, r0, r1, xq.data(), yf.data());
                });
            };
            sweep(); // warmup DVFS + TLB + worker wakeup
            sweep();
            EnergySampler es;
            es.start();
            std::vector<double> times_s(static_cast<size_t>(reps));
            for (int r = 0; r < reps; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                sweep();
                times_s[static_cast<size_t>(r)] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            const double avg_w = es.stop_avg_watts();
            pool.end_active();
            std::sort(times_s.begin(), times_s.end());
            const double dt = times_s[static_cast<size_t>(reps / 2)]; // median immune to OS preemption spikes
            const double gbs = (static_cast<double>(kBytes) / 1e9) / std::max(1e-6, dt);
            measured_gbs[t] = gbs;
            if (avg_w > 0.05) measured_w[t] = avg_w;
            if (log_line && !json_out) {
                if (avg_w > 0.05) {
                    std::printf("  [cal] threads=%d -> %.2f GB/s (%.2f W, PackedQ4_0 median)\n", t, gbs, avg_w);
                } else {
                    std::printf("  [cal] threads=%d -> %.2f GB/s (PackedQ4_0 median)\n", t, gbs);
                }
            }
            return gbs;
        };

        std::vector<int> candidates;
#if defined(__x86_64__) || defined(__i386__)
        // On x86_64, cap sweep to physical cores so Hyper-Threading / SMT siblings never pollute best_threads.
        const int max_cal_t = std::max(1, std::min(rep.total_cpus, rep.physical_cores));
        for (int t : {2, 4, rep.fast_cpus, max_cal_t}) {
            if (t >= 1 && t <= max_cal_t && std::find(candidates.begin(), candidates.end(), t) == candidates.end()) {
                candidates.push_back(t);
            }
        }
#else
        for (int t : {2, 4, rep.fast_cpus, rep.total_cpus}) {
            if (t >= 1 && t <= rep.total_cpus && std::find(candidates.begin(), candidates.end(), t) == candidates.end()) {
                candidates.push_back(t);
            }
        }
#endif
        std::sort(candidates.begin(), candidates.end());

        for (int t : candidates) {
            const double gbs = probe_threads(t, 7, true);
            if (gbs > rep.peak_cpu_gbs) {
                rep.peak_cpu_gbs = gbs;
                rep.best_threads = t;
            }
        }

        // 1b) Fast 3-point Efficiency Knee Sweep (100%, 85%, 70% threads/duty bandwidth probe)
        const int base_t = std::max(1, rep.best_threads);
        const int knee_specs[3][2] = {
            { base_t, 100 },
            { std::max(1, (base_t * 85 + 50) / 100), 85 },
            { std::max(1, (base_t * 70 + 50) / 100), 70 }
        };
        std::vector<EfficiencyPoint> knee_pts;
        knee_pts.reserve(3);
        for (int i = 0; i < 3; ++i) {
            const int pt_t = knee_specs[i][0];
            const int pt_duty = knee_specs[i][1];
            const double raw_gbs = probe_threads(pt_t, 5, false);
            EfficiencyPoint ep;
            ep.threads = pt_t;
            ep.duty_pct = pt_duty;
            ep.gbs = raw_gbs * (static_cast<double>(pt_duty) / 100.0);
            ep.est_rel_power = estimate_relative_power(pt_t, base_t, pt_duty);
            knee_pts.push_back(ep);
        }

        rep.temp_c = read_cpu_temp_c();
        if (auto itw = measured_w.find(base_t); itw != measured_w.end() && itw->second > 0.1) {
            rep.power_w = itw->second;
        } else {
            rep.power_w = read_live_power_w(/*allow_short_wait=*/true);
        }
        auto knee = select_efficiency_knee(std::move(knee_pts), rep.temp_c, rep.power_w);
        rep.efficiency_knee_threads = knee.knee_threads;
        rep.efficiency_knee_duty_pct = knee.knee_duty_pct;
        rep.efficiency_curve = std::move(knee.curve);
        rep.recommend_power_mode = std::move(knee.recommend_power_mode);

        qc::qc_aligned_free(buf);
    } else {
        rep.best_threads = rep.fast_cpus;
        rep.temp_c = read_cpu_temp_c();
        rep.power_w = read_live_power_w(/*allow_short_wait=*/true);
        rep.efficiency_knee_threads = rep.best_threads;
        rep.efficiency_knee_duty_pct = 100;
#if defined(__x86_64__) || defined(__i386__)
        rep.recommend_power_mode = (rep.temp_c >= 88.0) ? "eco" : ((rep.temp_c >= 78.0) ? "sweetspot" : "max");
#else
        rep.recommend_power_mode = (rep.temp_c >= 65.0) ? "eco" : "max";
#endif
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

    // 4) Hardware Doctor verdict: CPU vs Hybrid Vulkan + RAM-matched Tarkh v2.1 model tier
    rep.recommend_compute_mode = rep.recommend_gpu_prefill ? "hybrid" : "cpu";
    const uint64_t total_gib_approx = (rep.mem_total_mib + 512ULL) / 1024ULL;
    if (rep.mem_total_mib >= 20000ULL && rep.mem_avail_mib >= 14500ULL) {
        rep.recommend_model_tier = "XL";
        rep.recommend_primary_model = "Qwen4-35B-A3B-Tarkh-v2-XL.tarkh";
        rep.recommend_fast_model = "MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh";
    } else if (rep.mem_total_mib >= 14500ULL && rep.mem_avail_mib >= 10500ULL) {
        rep.recommend_model_tier = "L";
        rep.recommend_primary_model = "Qwen4-35B-A3B-Tarkh-v2-L.tarkh";
        rep.recommend_fast_model = "MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh";
    } else if (rep.mem_total_mib >= 10000ULL) {
        rep.recommend_model_tier = "M";
        rep.recommend_primary_model = "Qwen4-35B-A3B-Tarkh-v2-M.tarkh";
        rep.recommend_fast_model = "MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh";
    } else if (rep.mem_total_mib >= 7000ULL) {
        rep.recommend_model_tier = "S";
        rep.recommend_primary_model = "MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh";
        rep.recommend_fast_model = "Inkling-2-Mini-Tarkh-v2-S.tarkh";
    } else {
        rep.recommend_model_tier = "Compact";
        rep.recommend_primary_model = "Inkling-2-Mini-Tarkh-v2-S.tarkh";
        rep.recommend_fast_model = "Inkling-2-Mini-Tarkh-v2-S.tarkh";
    }
    {
        std::ostringstream vs;
        vs << (rep.recommend_compute_mode == "hybrid" ? "Hybrid Vulkan prefill + CPU decode" : "Pure CPU (optimal for this silicon)")
           << " · " << rep.best_threads << " threads (" << rep.isa << ", "
           << static_cast<int>(rep.peak_cpu_gbs + 0.5) << " GB/s)"
           << " · " << total_gib_approx << " GiB RAM -> " << rep.recommend_primary_model
           << " (fast alternative: " << rep.recommend_fast_model << ")";
        rep.doctor_verdict = vs.str();
    }

    if (json_out) {
        const std::string gpu_esc = telemetry_json_escape(rep.gpu_name);
        const std::string soc_esc = telemetry_json_escape(rep.soc_name);
        const std::string isa_esc = telemetry_json_escape(rep.isa);
        const std::string pm_esc  = telemetry_json_escape(rep.recommend_power_mode);
        const std::string cm_esc  = telemetry_json_escape(rep.recommend_compute_mode);
        const std::string mt_esc  = telemetry_json_escape(rep.recommend_model_tier);
        const std::string pr_esc  = telemetry_json_escape(rep.recommend_primary_model);
        const std::string fa_esc  = telemetry_json_escape(rep.recommend_fast_model);
        const std::string dv_esc  = telemetry_json_escape(rep.doctor_verdict);
        std::printf(
            "{\"total_cpus\":%d,\"physical_cores\":%d,\"fast_cpus\":%d,\"best_threads\":%d,\"peak_cpu_gbs\":%.2f,"
            "\"gpu_name\":\"%s\",\"gpu_vulkan\":%s,\"gpu_uma\":%s,\"gpu_b32_speedup\":%.2f,"
            "\"recommend_gpu_prefill\":%s,\"mem_total_mib\":%llu,\"mem_avail_mib\":%llu,"
            "\"recommend_ctx\":%d,\"recommend_kv_hot\":%d,"
            "\"soc_name\":\"%s\",\"isa\":\"%s\",\"temp_c\":%.2f,\"power_w\":%.2f,"
            "\"efficiency_knee_threads\":%d,\"efficiency_knee_duty_pct\":%d,"
            "\"recommend_power_mode\":\"%s\",\"recommend_spec\":\"auto\","
            "\"recommend_compute_mode\":\"%s\",\"recommend_model_tier\":\"%s\","
            "\"recommend_primary_model\":\"%s\",\"recommend_fast_model\":\"%s\","
            "\"doctor_verdict\":\"%s\",\"efficiency_curve\":[",
            rep.total_cpus, rep.physical_cores, rep.fast_cpus, rep.best_threads, rep.peak_cpu_gbs,
            gpu_esc.c_str(), rep.gpu_vulkan ? "true" : "false", rep.gpu_uma ? "true" : "false",
            rep.gpu_b32_speedup, rep.recommend_gpu_prefill ? "true" : "false",
            static_cast<unsigned long long>(rep.mem_total_mib),
            static_cast<unsigned long long>(rep.mem_avail_mib),
            rep.recommend_ctx, rep.recommend_kv_hot,
            soc_esc.c_str(), isa_esc.c_str(), rep.temp_c, rep.power_w,
            rep.efficiency_knee_threads, rep.efficiency_knee_duty_pct,
            pm_esc.c_str(), cm_esc.c_str(), mt_esc.c_str(), pr_esc.c_str(), fa_esc.c_str(), dv_esc.c_str()
        );
        for (size_t i = 0; i < rep.efficiency_curve.size(); ++i) {
            const auto & ep = rep.efficiency_curve[i];
            std::printf(
                "%s{\"threads\":%d,\"duty_pct\":%d,\"gbs\":%.2f,\"est_rel_power\":%.3f,\"gbs_per_w\":%.3f}",
                i ? "," : "", ep.threads, ep.duty_pct, ep.gbs, ep.est_rel_power, ep.gbs_per_w
            );
        }
        std::printf("]}\n");
    } else {
        std::printf(
            "=== Tarkh Hardware Doctor & Auto-Calibration ===\n"
            "SoC / CPU : %s | ISA: %s | temp=%.1f C | power=%.2f W\n"
            "Threads   : %d physical / %d logical -> optimal -t %d (%.2f GB/s real RAM bandwidth)\n"
            "GPU       : %s | vulkan=%s uma=%s | B=32 speedup=%.2fx -> compute-mode=%s\n"
            "RAM       : %llu MiB total / %llu MiB free -> ctx=%d (hot KV=%d, spill->128K)\n"
            "Power     : knee=%dT @ %d%% duty -> recommended profile: %s\n"
            "Best Fit  : [Tier %s] Primary: %s | Fast: %s\n"
            "Verdict   : %s\n",
            rep.soc_name.c_str(), rep.isa.c_str(), rep.temp_c, rep.power_w,
            rep.physical_cores, rep.total_cpus, rep.best_threads, rep.peak_cpu_gbs,
            rep.gpu_name.c_str(), rep.gpu_vulkan ? "yes" : "no", rep.gpu_uma ? "yes" : "no",
            rep.gpu_b32_speedup, rep.recommend_compute_mode.c_str(),
            static_cast<unsigned long long>(rep.mem_total_mib),
            static_cast<unsigned long long>(rep.mem_avail_mib),
            rep.recommend_ctx, rep.recommend_kv_hot,
            rep.efficiency_knee_threads, rep.efficiency_knee_duty_pct,
            rep.recommend_power_mode.c_str(),
            rep.recommend_model_tier.c_str(), rep.recommend_primary_model.c_str(), rep.recommend_fast_model.c_str(),
            rep.doctor_verdict.c_str()
        );
        for (const auto & ep : rep.efficiency_curve) {
            std::printf("  [knee] %dT @ %d%% duty -> %.2f GB/s | rel_p=%.3f | eff=%.3f GB/s/%s\n",
                        ep.threads, ep.duty_pct, ep.gbs, ep.est_rel_power, ep.gbs_per_w,
                        (rep.power_w > 0.1) ? "W" : "relW");
        }
    }
    std::fflush(stdout);
    return rep;
}

} // namespace qc
