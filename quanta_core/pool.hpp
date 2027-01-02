// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#if defined(__APPLE__)
#include <pthread.h>
#include <sys/sysctl.h>
#elif !defined(_WIN32)
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__ANDROID__)
#include <dlfcn.h>
#endif
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace qc {

enum class CpuTopologyClass : uint8_t {
    Symmetric  = 0,
    BigLittle  = 1,
    AllBigCore = 2,
};

inline const char * cpu_topology_class_name(CpuTopologyClass c) noexcept {
    switch (c) {
        case CpuTopologyClass::Symmetric:  return "symmetric";
        case CpuTopologyClass::BigLittle:  return "big_little";
        case CpuTopologyClass::AllBigCore: return "all_big_core";
    }
    return "symmetric";
}

inline bool is_arm64_little_part(uint32_t part) noexcept {
    // ARM & Qualcomm Kryo in-order LITTLE efficiency cores
    // (Cortex-A35/A53/A55/A510/A520/A520AE + Kryo Silver).
    // Out-of-order Big/Prime cores (A76/A78/A710/A715/A720 0xd81/A725 0xd87/
    // X1..X4 0xd82/X925 0xd85/Qualcomm Oryon 0x001,0x002) return false!
    switch (part) {
        case 0xd03u: // Cortex-A53
        case 0xd04u: // Cortex-A35
        case 0xd05u: // Cortex-A55 (e.g. Dimensity 7300 4x A55 @ 2.0 GHz)
        case 0xd46u: // Cortex-A510
        case 0xd80u: // Cortex-A520 (SD8G3 / Exynos 2400 / Tensor G4 & G5)
        case 0xd88u: // Cortex-A520AE
        case 0x803u: // Kryo 385 Silver (A55)
        case 0x805u: // Kryo 485 Silver (A55)
        case 0x516u: // Kryo 260 Silver
            return true;
        default:
            return false;
    }
}

struct CpuProbeEntry {
    int      cpu      = 0;
    long     freq     = 0;
    int      pkg      = 0;
    int      core     = -1;
    uint32_t cpu_part = 0;
    bool     has_topo = false;
};

struct MobileThreadRecommendation {
    CpuTopologyClass topology_class = CpuTopologyClass::Symmetric;
    int              total_cores    = 1;
    int              fast_cores     = 1;
    int              little_cores   = 0;
    int              decode_threads = 1;
    int              prefill_threads = 1;
};

// Pure, platform-testable classifier for ARM64 & heterogeneous mobile SoCs:
//  - Separates out-of-order Big/Prime cores from in-order LITTLE cores via CPU part IDs.
//  - NEVER drops lower-clocked Big clusters on All-Big-Core SoCs (Dimensity 8400/9300/9400,
//    Snapdragon 8 Elite 2+6, Snapdragon 8s Gen 4 1+7)!
//  - On Android All-Big-Core (>= 8 Big cores, 0 LITTLE), recommends decode=6 / prefill=7
//    so LPDDR5X stays saturated while 1-2 Big cores remain free for Android OS / UI / Vulkan / UFS,
//    eliminating 8-on-8 spin-barrier preemption convoys!
inline MobileThreadRecommendation classify_arm64_cpu_entries(
    std::vector<CpuProbeEntry> cpus,
    bool is_android,
    std::vector<CpuProbeEntry> * out_fast_cluster = nullptr)
{
    MobileThreadRecommendation rec{};
    if (cpus.empty()) return rec;
    rec.total_cores = static_cast<int>(cpus.size());

    std::sort(cpus.begin(), cpus.end(), [&](const CpuProbeEntry & a, const CpuProbeEntry & b) {
        const bool a_lit = is_arm64_little_part(a.cpu_part);
        const bool b_lit = is_arm64_little_part(b.cpu_part);
        if (a_lit != b_lit) return !a_lit;
        return a.freq != b.freq ? a.freq > b.freq : a.cpu < b.cpu;
    });

    int n_little = 0;
    int n_big = 0;
    long max_f = 0, min_f = 0;
    for (const auto & c : cpus) {
        if (c.freq > 0) {
            if (max_f == 0 || c.freq > max_f) max_f = c.freq;
            if (min_f == 0 || c.freq < min_f) min_f = c.freq;
        }
        if (c.cpu_part == 0u) continue;
        if (is_arm64_little_part(c.cpu_part)) ++n_little;
        else ++n_big;
    }

    std::vector<CpuProbeEntry> fast_cluster;
    fast_cluster.reserve(cpus.size());
    const bool has_arm_parts = (n_big + n_little) >= 2;
    const bool freq_asymmetric = (max_f > 0 && min_f > 0 && min_f * 100 < max_f * 92);

    if (has_arm_parts && n_big >= 2 && (n_little >= 1 || n_big >= 4 || n_big * 2 >= rec.total_cores)) {
        // Strategy 1 (ARM64 microarchitecture-aware):
        //   - Big.LITTLE (n_little >= 1): keep all Big/Mid/Prime cores, exclude in-order LITTLE.
        //   - All-Big-Core (n_little == 0): keep ALL Big cores (even if 1 core is parked/offline
        //     under OEM hotplug: NEVER fall into frequency-ratio Strategy 2, which would drop
        //     4x A725 on Dimensity 8400 or 6x Oryon-M on Snapdragon 8 Elite!).
        for (const auto & c : cpus) {
            if (!is_arm64_little_part(c.cpu_part)) fast_cluster.push_back(c);
        }
        if (n_little >= 1) {
            rec.topology_class = CpuTopologyClass::BigLittle;
        } else {
            rec.topology_class = (freq_asymmetric && rec.total_cores >= 6)
                ? CpuTopologyClass::AllBigCore
                : CpuTopologyClass::Symmetric;
        }
        rec.little_cores = n_little;
    } else {
        // Strategy 2 (Frequency-cluster fallback for x86 hybrid P+E or unknown MIDR silicon):
        if (freq_asymmetric) {
            for (const auto & c : cpus) {
                if (c.freq > min_f) fast_cluster.push_back(c);
            }
        }
        if (fast_cluster.size() < 2) {
            fast_cluster = cpus;
            rec.topology_class = CpuTopologyClass::Symmetric;
            rec.little_cores = 0;
        } else {
            rec.topology_class = CpuTopologyClass::BigLittle;
            rec.little_cores = rec.total_cores - static_cast<int>(fast_cluster.size());
        }
    }

    rec.fast_cores = std::max(1, static_cast<int>(fast_cluster.size()));
    if (is_android && rec.little_cores == 0 && rec.fast_cores >= 8) {
        // All-Big-Core flagship mobile SoCs (Dimensity 8400/9300/9400, Snapdragon 8 Elite, 8s Gen 4):
        //   - Decode (memory-BW bound, tight spin barriers): 6 fast cores saturate LPDDR5X while
        //     leaving 2 Big cores free for Android OS / UI / UFS pread() / audio.
        //   - Prefill & Vision ViT (compute bound): 7 fast cores (+50%..+200% GOPS vs old 4T/2T)
        //     while leaving 1 Big core free for Vulkan submit & OS interrupts.
        rec.decode_threads  = std::min(6, rec.fast_cores - 2);
        rec.prefill_threads = std::max(rec.decode_threads, rec.fast_cores - 1);
    } else if (is_android && rec.little_cores == 0 && rec.fast_cores >= 6) {
        rec.decode_threads  = rec.fast_cores - 1;
        rec.prefill_threads = rec.fast_cores - 1;
    } else {
        rec.decode_threads  = rec.fast_cores;
        rec.prefill_threads = rec.fast_cores;
    }

    if (out_fast_cluster) {
        *out_fast_cluster = std::move(fast_cluster);
    }
    return rec;
}

inline std::vector<int> detect_fast_cpus(int requested = 0) {
#if defined(__APPLE__)
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) != 0 || pcores <= 0) {
        if (sysctlbyname("hw.physicalcpu", &pcores, &sz, nullptr, 0) != 0 || pcores <= 0) {
            pcores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        }
    }
    int n = (requested > 0) ? requested : pcores;
    n = std::max(1, std::min(n, std::max(1, static_cast<int>(std::thread::hardware_concurrency()))));
    std::vector<int> out;
    out.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out.push_back(i);
    return out;
#elif defined(_WIN32)
    // Prefer 1 thread per physical core (avoids SMT/Hyper-Threading L1/L2 thrashing on x86_64 Windows).
    const int hw_conc = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    int phys_cores = 0;
    DWORD buf_len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buf_len);
    if (buf_len > 0) {
        std::vector<uint8_t> buf(buf_len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &buf_len)) {
            DWORD off = 0;
            while (off < buf_len) {
                auto * info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (info->Relationship == RelationProcessorCore) ++phys_cores;
                if (info->Size == 0) break;
                off += info->Size;
            }
        }
    }
    if (phys_cores <= 0) phys_cores = std::max(1, hw_conc / 2);
    int n = (requested > 0) ? std::min(requested, hw_conc) : std::min(phys_cores, hw_conc);
    n = std::max(1, n);
    std::vector<int> out;
    out.reserve(static_cast<size_t>(n));
    // Stride across physical cores when SMT=2 and using <= phys_cores
    const int stride = (hw_conc >= phys_cores * 2 && n <= phys_cores) ? 2 : 1;
    for (int i = 0; i < n; ++i) out.push_back((i * stride) % hw_conc);
    return out;
#else
    const int hw_conc = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int scan_max = std::min(256, std::max(64, hw_conc * 2));
    // Parse /proc/cpuinfo (world-readable on all Android OEMs) for per-CPU ARM64 CPU part IDs.
    std::vector<uint32_t> part_by_cpu(static_cast<size_t>(scan_max), 0u);
    {
        std::ifstream fci("/proc/cpuinfo");
        std::string line;
        int cur_cpu = -1;
        while (std::getline(fci, line)) {
            if (line.rfind("processor", 0) == 0) {
                const size_t col = line.find(':');
                if (col != std::string::npos) {
                    cur_cpu = std::atoi(line.c_str() + col + 1);
                }
            } else if (line.rfind("CPU part", 0) == 0 && cur_cpu >= 0 && cur_cpu < scan_max) {
                const size_t col = line.find(':');
                if (col != std::string::npos) {
                    const unsigned long p = std::strtoul(line.c_str() + col + 1, nullptr, 0);
                    if (p > 0ul) part_by_cpu[static_cast<size_t>(cur_cpu)] = static_cast<uint32_t>(p);
                }
            }
        }
    }
    std::vector<CpuProbeEntry> cpus;
    cpus.reserve(static_cast<size_t>(hw_conc));
    for (int i = 0; i < scan_max; ++i) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i);
        {
            std::ifstream fon(base + "/online");
            int on = 1;
            if (fon >> on && on == 0) continue;
        }
        long freq = 0;
        bool have_freq = false;
#if defined(__ANDROID__)
        {
            // Prefer live thermal/policy ceiling (scaling_max_freq) on Android so throttled prime cores
            // (e.g. SM8750 cpu6/7 clamped to 1.0-1.9 GHz while cpu0..5 run at 2.4-2.7 GHz) are never
            // pinned ahead of faster performance cores.
            std::ifstream fs(base + "/cpufreq/scaling_max_freq");
            if (fs >> freq && freq > 0) have_freq = true;
        }
#endif
        if (!have_freq) {
            std::ifstream ff(base + "/cpufreq/cpuinfo_max_freq");
            if (ff >> freq && freq > 0) have_freq = true;
        }
        int pkg = 0, core = -1;
        bool have_topo = false;
        {
            std::ifstream fc(base + "/topology/core_id");
            if (fc >> core && core >= 0) {
                have_topo = true;
                std::ifstream fp(base + "/topology/physical_package_id");
                int p = 0;
                if (fp >> p && p >= 0) pkg = p;
            }
        }
        const uint32_t cpart = part_by_cpu[static_cast<size_t>(i)];
        if (have_freq || have_topo || cpart != 0u) {
            cpus.push_back({ i, freq, pkg, core, cpart, have_topo });
        }
    }
    if (cpus.empty()) {
        int n = hw_conc;
        if (requested > 0) n = std::min(n, requested);
        std::vector<int> out;
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) out.push_back(i);
        return out;
    }
    std::vector<CpuProbeEntry> fast_cluster;
    const bool is_android_host =
#if defined(__ANDROID__)
        true;
#else
        false;
#endif
    (void)classify_arm64_cpu_entries(cpus, is_android_host, &fast_cluster);
    std::sort(cpus.begin(), cpus.end(), [&](const CpuProbeEntry & a, const CpuProbeEntry & b) {
        const bool a_lit = is_arm64_little_part(a.cpu_part);
        const bool b_lit = is_arm64_little_part(b.cpu_part);
        if (a_lit != b_lit) return !a_lit;
        return a.freq != b.freq ? a.freq > b.freq : a.cpu < b.cpu;
    });

#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
    // Tarkh v2.0.1: x86_64 Physical-Core SMT Auto-Deduplication.
    // Pick 1 logical CPU per unique (physical_package_id, core_id) to eliminate AVX2/VNNI port contention
    // across Hyper-Threading / SMT siblings. Explicit `-t N > fast_phys` can still opt into E-cores & SMT.
    auto seen_pair = [](const std::vector<std::pair<int, int>> & seen, int pkg, int core) -> bool {
        for (const auto & kv : seen) {
            if (kv.first == pkg && kv.second == core) return true;
        }
        return false;
    };
    std::vector<std::pair<int, int>> seen_cores;
    seen_cores.reserve(cpus.size());
    std::vector<int> fast_phys;
    std::vector<int> fast_smt;
    fast_phys.reserve(fast_cluster.size());
    for (const auto & c : fast_cluster) {
        if (!c.has_topo || !seen_pair(seen_cores, c.pkg, c.core)) {
            if (c.has_topo) seen_cores.emplace_back(c.pkg, c.core);
            fast_phys.push_back(c.cpu);
        } else {
            fast_smt.push_back(c.cpu);
        }
    }
    if (requested <= 0) {
        return fast_phys;
    }
    if (requested <= static_cast<int>(fast_phys.size())) {
        fast_phys.resize(static_cast<size_t>(requested));
        return fast_phys;
    }
    // User explicitly requested more threads than physical fast cores:
    // add remaining physical cores (e.g. Intel E-cores) first, then fast SMT siblings, then any remaining CPUs.
    std::vector<int> out = fast_phys;
    out.reserve(static_cast<size_t>(std::min<int>(requested, static_cast<int>(cpus.size()))));
    auto in_vec = [](const std::vector<int> & v, int cpu) -> bool {
        return std::find(v.begin(), v.end(), cpu) != v.end();
    };
    for (const auto & c : cpus) {
        if (static_cast<int>(out.size()) >= requested) break;
        if (in_vec(out, c.cpu)) continue;
        if (!c.has_topo || !seen_pair(seen_cores, c.pkg, c.core)) {
            if (c.has_topo) seen_cores.emplace_back(c.pkg, c.core);
            out.push_back(c.cpu);
        }
    }
    for (int cpu : fast_smt) {
        if (static_cast<int>(out.size()) >= requested) break;
        if (!in_vec(out, cpu)) out.push_back(cpu);
    }
    for (const auto & c : cpus) {
        if (static_cast<int>(out.size()) >= requested) break;
        if (!in_vec(out, c.cpu)) out.push_back(c.cpu);
    }
    return out;
#else
    std::vector<int> fast;
    fast.reserve(fast_cluster.size());
    for (const auto & c : fast_cluster) fast.push_back(c.cpu);
    if (requested > 0 && requested < static_cast<int>(fast.size())) {
        fast.resize(static_cast<size_t>(requested));
    } else if (requested > static_cast<int>(fast.size())) {
        // User explicitly asked for more cores than fast cluster.
        fast.clear();
        for (size_t i = 0; i < cpus.size() && static_cast<int>(i) < requested; ++i) {
            fast.push_back(cpus[i].cpu);
        }
    }
    return fast;
#endif
#endif
}

struct CpuTopologySummary {
    int              physical_cores              = 1;
    int              logical_threads             = 1;
    int              fast_physical_cores         = 1;
    int              little_cores                = 0;
    CpuTopologyClass topology_class              = CpuTopologyClass::Symmetric;
    int              recommended_decode_threads  = 1;
    int              recommended_prefill_threads = 1;
};

inline CpuTopologySummary detect_cpu_topology() {
    CpuTopologySummary s;
    s.logical_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#if defined(__APPLE__)
    int pcores = 0, pfast = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.physicalcpu", &pcores, &sz, nullptr, 0) != 0 || pcores <= 0) pcores = s.logical_threads;
    sz = sizeof(pfast);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pfast, &sz, nullptr, 0) != 0 || pfast <= 0) pfast = pcores;
    s.physical_cores = pcores;
    s.fast_physical_cores = pfast;
    s.little_cores = std::max(0, pcores - pfast);
    s.topology_class = (s.little_cores > 0) ? CpuTopologyClass::BigLittle : CpuTopologyClass::Symmetric;
    s.recommended_decode_threads = pfast;
    s.recommended_prefill_threads = pfast;
#elif defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
    std::vector<std::pair<int, int>> seen;
    const int scan_max = std::min(256, std::max(64, s.logical_threads * 2));
    for (int i = 0; i < scan_max; ++i) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i);
        {
            std::ifstream fon(base + "/online");
            int on = 1;
            if (fon >> on && on == 0) continue;
        }
        int core = -1, pkg = 0;
        std::ifstream fc(base + "/topology/core_id");
        if (fc >> core && core >= 0) {
            std::ifstream fp(base + "/topology/physical_package_id");
            int p = 0;
            if (fp >> p && p >= 0) pkg = p;
            bool dup = false;
            for (const auto & kv : seen) {
                if (kv.first == pkg && kv.second == core) { dup = true; break; }
            }
            if (!dup) seen.emplace_back(pkg, core);
        }
    }
    s.physical_cores = seen.empty() ? s.logical_threads : static_cast<int>(seen.size());
    s.fast_physical_cores = std::max(1, static_cast<int>(detect_fast_cpus(0).size()));
    s.little_cores = std::max(0, s.physical_cores - s.fast_physical_cores);
    s.topology_class = (s.little_cores > 0) ? CpuTopologyClass::BigLittle : CpuTopologyClass::Symmetric;
    s.recommended_decode_threads = s.fast_physical_cores;
    s.recommended_prefill_threads = s.fast_physical_cores;
#elif defined(__linux__) || defined(__ANDROID__)
    // ARM64 Linux/Android: classify exact microarchitecture (Big.LITTLE vs All-Big-Core vs Symmetric)
    const int scan_max = std::min(256, std::max(64, s.logical_threads * 2));
    std::vector<uint32_t> part_by_cpu(static_cast<size_t>(scan_max), 0u);
    {
        std::ifstream fci("/proc/cpuinfo");
        std::string line;
        int cur_cpu = -1;
        while (std::getline(fci, line)) {
            if (line.rfind("processor", 0) == 0) {
                const size_t col = line.find(':');
                if (col != std::string::npos) cur_cpu = std::atoi(line.c_str() + col + 1);
            } else if (line.rfind("CPU part", 0) == 0 && cur_cpu >= 0 && cur_cpu < scan_max) {
                const size_t col = line.find(':');
                if (col != std::string::npos) {
                    const unsigned long p = std::strtoul(line.c_str() + col + 1, nullptr, 0);
                    if (p > 0ul) part_by_cpu[static_cast<size_t>(cur_cpu)] = static_cast<uint32_t>(p);
                }
            }
        }
    }
    std::vector<CpuProbeEntry> cpus;
    cpus.reserve(static_cast<size_t>(s.logical_threads));
    for (int i = 0; i < scan_max; ++i) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i);
        {
            std::ifstream fon(base + "/online");
            int on = 1;
            if (fon >> on && on == 0) continue;
        }
        long freq = 0;
        {
            std::ifstream ff(base + "/cpufreq/cpuinfo_max_freq");
            if (!(ff >> freq) || freq <= 0) {
                std::ifstream fs(base + "/cpufreq/scaling_max_freq");
                (void)(fs >> freq);
            }
        }
        const uint32_t cpart = part_by_cpu[static_cast<size_t>(i)];
        if (freq > 0 || cpart != 0u) {
            cpus.push_back({ i, freq, 0, -1, cpart, false });
        }
    }
    const bool is_android_host =
#if defined(__ANDROID__)
        true;
#else
        false;
#endif
    if (!cpus.empty()) {
        const auto rec = classify_arm64_cpu_entries(std::move(cpus), is_android_host);
        s.physical_cores = rec.total_cores;
        s.fast_physical_cores = rec.fast_cores;
        s.little_cores = rec.little_cores;
        s.topology_class = rec.topology_class;
        s.recommended_decode_threads = rec.decode_threads;
        s.recommended_prefill_threads = rec.prefill_threads;
    } else {
        s.physical_cores = s.logical_threads;
        s.fast_physical_cores = std::max(1, static_cast<int>(detect_fast_cpus(0).size()));
        s.recommended_decode_threads = s.fast_physical_cores;
        s.recommended_prefill_threads = s.fast_physical_cores;
    }
#else
    s.physical_cores = s.logical_threads;
    s.fast_physical_cores = std::max(1, static_cast<int>(detect_fast_cpus(0).size()));
    s.recommended_decode_threads = s.fast_physical_cores;
    s.recommended_prefill_threads = s.fast_physical_cores;
#endif
    return s;
}

inline bool detect_arm64_4core_sbc() {
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    if (const char * ev = std::getenv("QUANTA_SBC_ADAPT_THREADS")) {
        if (ev[0] == '0') return false;
        if (ev[0] == '1') return true;
    }
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw != 4) return false;
    if (static_cast<int>(detect_fast_cpus(0).size()) != 4) return false;
    // Exclude ARMv8.6+ servers/laptops with i8mm (target BCM2712 Cortex-A76 & similar 4-core SBCs).
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.find("Features") != std::string::npos) {
            if (line.find("i8mm") != std::string::npos) return false;
            break;
        }
    }
    return true;
#else
    return false;
#endif
}

inline int32_t current_tid() {
#if defined(__ANDROID__) || defined(__linux__)
    return static_cast<int32_t>(syscall(SYS_gettid));
#elif defined(_WIN32)
    return static_cast<int32_t>(GetCurrentThreadId());
#else
    return 0;
#endif
}

inline void boost_current_thread_priority() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(_WIN32)
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#elif defined(__ANDROID__) || defined(__linux__)
    // Request highest user-space priority allowed by RLIMIT_NICE (clamped safely by kernel).
    if (setpriority(PRIO_PROCESS, 0, -10) != 0) {
        (void)setpriority(PRIO_PROCESS, 0, -4);
    }
#endif
}

#if defined(__APPLE__) || defined(_WIN32)
inline bool pin_current_thread(int cpu) {
#if defined(__APPLE__)
    (void)cpu;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    return true;
#else
    boost_current_thread_priority();
    if (cpu >= 0 && cpu < static_cast<int>(sizeof(DWORD_PTR) * 8)) {
        (void)SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1ULL) << cpu);
    }
    return true;
#endif
}
#else
inline bool pin_current_thread(int cpu, const cpu_set_t * fallback_mask = nullptr) {
    boost_current_thread_priority();
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (sched_setaffinity(0, sizeof(set), &set) == 0) {
            return true;
        }
    }
    // Critical Android/Samsung fix: Qualcomm core_ctl & Samsung GOS dynamically park/isolate big cores
    // (causing sched_setaffinity({cpu}) to fail with EINVAL). NEVER leave a worker stuck on an inherited
    // single-CPU mask (which stacks 2 spinning threads on 1 core -> 16ms scheduler quantum stalls!).
    if (fallback_mask) {
        (void)sched_setaffinity(0, sizeof(*fallback_mask), fallback_mask);
    }
    return false;
}
#endif

#if defined(__ANDROID__)
// Dynamic Android Dynamic Performance Framework (ADPF) hint session (API 33+, zero NDK link dep).
// Registers all ThreadPool TIDs with PowerHAL so schedutil/DVFS raises uclamp.min, CPU clocks,
// and LPDDR5X bus frequency during active inference bursts without requiring root.
class AdpfHintSession {
public:
    void init(const std::vector<int32_t> & tids, int64_t target_ns = 10000000LL) {
        if (tids.empty()) return;
        lib_ = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return;
        auto fn_get_mgr = reinterpret_cast<void * (*)()>(dlsym(lib_, "APerformanceHint_getManager"));
        auto fn_create  = reinterpret_cast<void * (*)(void *, const int32_t *, size_t, int64_t)>(
            dlsym(lib_, "APerformanceHint_createSession"));
        fn_report_ = reinterpret_cast<int (*)(void *, int64_t)>(
            dlsym(lib_, "APerformanceHint_reportActualWorkDuration"));
        fn_close_  = reinterpret_cast<void (*)(void *)>(
            dlsym(lib_, "APerformanceHint_closeSession"));
        auto fn_eff = reinterpret_cast<int (*)(void *, bool)>(
            dlsym(lib_, "APerformanceHint_setPreferPowerEfficiency"));
        if (!fn_get_mgr || !fn_create || !fn_report_ || !fn_close_) return;
        void * mgr = fn_get_mgr();
        if (!mgr) return;
        target_ns_ = target_ns;
        session_ = fn_create(mgr, tids.data(), tids.size(), target_ns_);
        if (session_ && fn_eff) {
            fn_eff(session_, false); // Explicitly prefer max throughput over efficiency cores (API 35+)
        }
        if (session_) {
            std::fprintf(stderr, "[adpf] active for %zu threads (target=%.1fms)\n",
                         tids.size(), target_ns_ * 1e-6);
        }
    }

    void report_work_ns(int64_t actual_ns) {
        if (!session_ || !fn_report_ || actual_ns <= 0) return;
        // Clamp to at least 1.5x target during active inference bursts so PowerHAL keeps clocks peaked.
        const int64_t reported = std::max(actual_ns, target_ns_ + target_ns_ / 2);
        fn_report_(session_, reported);
    }

    bool active() const { return session_ != nullptr; }

    ~AdpfHintSession() {
        if (session_ && fn_close_) fn_close_(session_);
        if (lib_) dlclose(lib_);
    }

private:
    void * lib_ = nullptr;
    void * session_ = nullptr;
    int (*fn_report_)(void *, int64_t) = nullptr;
    void (*fn_close_)(void *) = nullptr;
    int64_t target_ns_ = 10000000LL;
};
#endif

inline void cpu_relax() {
#if defined(__aarch64__)
    // Wave 15: ISB gives a real ~12-18 cycle pipeline pause on Cortex-X4/A720 (vs 1-cycle no-op yield),
    // reducing L3 coherency bus pressure and thermal draw during active spin-barriers.
    asm volatile("isb" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Ultra-low-latency spin-wait threadpool with dynamic lock-free work stealing.
// Workers spin during an active token (begin_active..end_active) for <0.3us barriers,
// and sleep cleanly on a condvar between tokens (0% idle CPU).
class ThreadPool {
public:
    using TaskFn = void (*)(void * ctx, int tid, int n_threads);

    explicit ThreadPool(int n_threads = 0) {
#if !defined(__APPLE__) && !defined(_WIN32)
        CPU_ZERO(&orig_mask_);
        if (sched_getaffinity(0, sizeof(orig_mask_), &orig_mask_) == 0) {
            has_orig_mask_ = true;
            // Ensure orig_mask_ isn't already narrowed to 1 core from a prior ThreadPool in the same process.
            int cnt = 0;
            for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &orig_mask_)) ++cnt;
            if (cnt <= 1) {
                CPU_ZERO(&orig_mask_);
                for (int c = 0; c < 64; ++c) CPU_SET(c, &orig_mask_);
                (void)sched_setaffinity(0, sizeof(orig_mask_), &orig_mask_);
                (void)sched_getaffinity(0, sizeof(orig_mask_), &orig_mask_);
            }
        }
#endif
        cpus_ = detect_fast_cpus(n_threads);
        max_threads_ = static_cast<int>(cpus_.size());
        user_thread_cap_ = max_threads_;
        requested_threads_ = max_threads_;
        n_threads_ = max_threads_;
        sbc_adapt_decode_ = (max_threads_ == 4) && detect_arm64_4core_sbc();
        if (sbc_adapt_decode_) {
            std::fprintf(stderr, "[pool] ARM64 4-core SBC adaptive threading active: 4T prefill / 3T decode (QUANTA_SBC_ADAPT_THREADS=0 to disable)\n");
        }
        eff_cpus_ = cpus_;
        active_threads_.store(n_threads_, std::memory_order_relaxed);
        tids_.assign(static_cast<size_t>(n_threads_), 0);
        tids_[0] = current_tid();
#if !defined(__APPLE__) && !defined(_WIN32)
        // Build a fast-cores-only fallback mask (excluding slow A520 little cores!) so even if Qualcomm
        // core_ctl or Samsung GOS temporarily parks 1 core and single-CPU pinning fails with EINVAL,
        // worker threads stay strictly on big/prime performance cores instead of falling back to 0-7.
        CPU_ZERO(&fast_mask_);
        for (int c : cpus_) {
            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &fast_mask_);
        }
        has_fast_mask_ = !cpus_.empty();
        eff_mask_ = fast_mask_;
        has_eff_mask_ = has_fast_mask_;
#endif
        // IMPORTANT: Spawn workers BEFORE pinning main thread so workers never inherit a 1-CPU mask!
        workers_.reserve(static_cast<size_t>(n_threads_ - 1));
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back(&ThreadPool::worker_loop, this, t, cpus_[t]);
        }
#if !defined(__APPLE__) && !defined(_WIN32)
        pin_current_thread(cpus_[0], has_fast_mask_ ? &fast_mask_ : (has_orig_mask_ ? &orig_mask_ : nullptr));
#else
        pin_current_thread(cpus_[0]);
#endif
#if defined(__ANDROID__)
        // Wait cleanly (up to 50 ms) for all worker threads to publish their kernel TIDs before registering
        // with ADPF — a bare yield loop can finish in <1 ms under load and leave half the pool unboosted!
        for (int wait_it = 0; wait_it < 250; ++wait_it) {
            if (tids_ready_.load(std::memory_order_acquire) >= n_threads_ - 1) break;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        std::vector<int32_t> valid_tids;
        for (int32_t tid : tids_) if (tid > 0) valid_tids.push_back(tid);
        adpf_.init(valid_tids, 1000000LL);
#endif
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            active_.store(true, std::memory_order_release);
        }
        job_word_.store(pack_job(++next_gen_, 0), std::memory_order_seq_cst);
        cv_.notify_all();
        for (auto & w : workers_) if (w.joinable()) w.join();
    }

    int n_threads() const { return n_threads_; }
    int max_threads() const { return max_threads_; }
    const std::vector<int> & cpus() const { return cpus_; }

    // Probe the kernel's LIVE cpuset mask cleanly via sched_setaffinity(all) -> sched_getaffinity():
    // Unlike /proc/self/status (which reflects our own 1-CPU pin!) and /dev/cpuset (which SELinux
    // may hide from untrusted_app), setting an all-CPUs mask lets the Linux kernel intersect it with
    // task_cs(p)->effective_cpus and return the exact live allowed CPUs (<1 us, zero file I/O!).
    static std::vector<int> read_cpuset_allowed_cpus() {
        std::vector<int> out;
#if defined(__ANDROID__) || defined(__linux__)
        cpu_set_t all_set;
        CPU_ZERO(&all_set);
        for (int c = 0; c < 64 && c < CPU_SETSIZE; ++c) CPU_SET(c, &all_set);
        (void)sched_setaffinity(0, sizeof(all_set), &all_set);
        cpu_set_t live_set;
        CPU_ZERO(&live_set);
        if (sched_getaffinity(0, sizeof(live_set), &live_set) == 0) {
            for (int c = 0; c < 64 && c < CPU_SETSIZE; ++c) {
                if (CPU_ISSET(c, &live_set)) out.push_back(c);
            }
        }
#endif
        return out;
    }

    // Dynamically adjust active worker count (1..max_threads_) between turns/requests.
    // Updates `user_thread_cap_` so subsequent `adapt_for_batch()` calls respect PowerGovernor
    // thermal thread-shedding and `/power eco` caps, while still obeying live Android cpuset/core_ctl.
    // Inactive workers stay cleanly asleep on condvar (0% CPU). Must not be called during run().
    void set_active_threads(int n) {
        const int clamped = std::max(1, std::min(max_threads_, n));
        std::lock_guard<std::mutex> lk(mu_);
        const int prev = n_threads_;
        user_thread_cap_ = clamped;
        requested_threads_ = clamped;
        const int eff = effective_clamped_threads_locked(clamped);
        n_threads_ = eff;
        active_threads_.store(eff, std::memory_order_release);
        if (eff > prev || active_.load(std::memory_order_relaxed)) {
            cv_.notify_all();
        }
    }

    // Configure distinct decode vs prefill/ViT active thread counts (e.g. All-Big-Core Android:
    // 6T decode to avoid OS preemption convoys + 7T prefill/ViT for peak compute!).
    // Call after pool construction with pool capacity >= max(decode_t, prefill_t).
    void set_adaptive_batch_threads(int decode_t, int prefill_t) {
        const int d = std::max(1, std::min(max_threads_, decode_t));
        const int p = std::max(d, std::min(max_threads_, prefill_t));
        std::lock_guard<std::mutex> lk(mu_);
        batch_decode_threads_  = d;
        batch_prefill_threads_ = p;
        // Explicit adaptive pair takes ownership over Pi 5 4T/3T heuristic so `--threads 3 --threads-batch 4`
        // cannot be hijacked by `sbc_adapt_decode_`.
        sbc_adapt_decode_ = false;
        const int prev = n_threads_;
        const int capped_req = std::min(d, user_thread_cap_);
        requested_threads_ = capped_req;
        const int eff = effective_clamped_threads_locked(capped_req);
        n_threads_ = eff;
        active_threads_.store(eff, std::memory_order_release);
        if (eff > prev || active_.load(std::memory_order_relaxed)) {
            cv_.notify_all();
        }
    }

    int batch_decode_threads() const { return batch_decode_threads_ > 0 ? batch_decode_threads_ : n_threads_; }
    int batch_prefill_threads() const { return batch_prefill_threads_ > 0 ? batch_prefill_threads_ : n_threads_; }

    // Universal phase-aware thread scaling:
    //  1) Raspberry Pi 5 / 4-core ARM64 SBC (`sbc_adapt_decode_`): 4T prefill/spec (B >= 2), 3T B=1 decode.
    //  2) Asymmetric / All-Big-Core mobile (`batch_prefill_threads_ > batch_decode_threads_`):
    //     ramps up to `batch_prefill_threads_` for compute-bound prefill & ViT (`batch_size >= 16`)
    //     and drops cleanly to `batch_decode_threads_` for decode/verify (`batch_size < 16`) so
    //     Android OS / UI / UFS I/O always keep unpinned Big headroom (0 spin-barrier stalls!),
    //     while ALWAYS honoring `user_thread_cap_` (PowerGovernor / `/power eco`), Android cpuset
    //     (`eff_cpus_.size()`), and Qualcomm `core_ctl_cap_`.
    void adapt_for_batch(int batch_size) {
        if (sbc_adapt_decode_) {
            const int target = (batch_size >= 2) ? 4 : 3;
            if (user_thread_cap_ >= 4 && requested_threads_ == 4 && n_threads_ == target) return;
            std::lock_guard<std::mutex> lk(mu_);
            if (!sbc_adapt_decode_ || user_thread_cap_ < 4 || requested_threads_ != 4) return;
            const int eff = effective_clamped_threads_locked(target);
            if (n_threads_ == eff) return;
            const int prev = n_threads_;
            n_threads_ = eff;
            active_threads_.store(eff, std::memory_order_release);
            if (eff > prev) {
                cv_.notify_all();
            }
            return;
        }
        if (batch_prefill_threads_ > batch_decode_threads_ && batch_decode_threads_ >= 1) {
            std::lock_guard<std::mutex> lk(mu_);
            if (batch_prefill_threads_ <= batch_decode_threads_ || batch_decode_threads_ < 1) return;
            const int phase_req = (batch_size >= 16) ? batch_prefill_threads_ : batch_decode_threads_;
            const int capped_req = std::max(1, std::min({phase_req, user_thread_cap_, max_threads_}));
            const int eff = effective_clamped_threads_locked(capped_req);
            if (n_threads_ == eff && requested_threads_ == capped_req) return;
            const int prev = n_threads_;
            requested_threads_ = capped_req;
            n_threads_ = eff;
            active_threads_.store(eff, std::memory_order_release);
            if (eff > prev) {
                cv_.notify_all();
            }
        }
    }

    // Adapt active worker count + per-thread affinity to the live Linux/Android cpuset.
    // Prevents CFS spin-barrier livelock when Samsung OneUI/Android moves a backgrounded
    // app into /foreground (2-6) or /moderate (0-1,5-6), and immediately restores full
    // speed when returning to /top-app (0-7).
    void sync_cpuset_topology(bool sample_core_ctl = false) {
#if defined(__ANDROID__)
        const int req = std::max(1, std::min({max_threads_, user_thread_cap_, requested_threads_}));
        auto allowed = read_cpuset_allowed_cpus();
        if (allowed.empty()) return;
        // SELinux-proof live active-core detector: Qualcomm core_ctl (and OEM thermal daemons)
        // often hard-pause prime cores (e.g. SM8750 cpu6/7) while keeping online=1 & cpuset=0-7
        // and blocking untrusted_app from reading core_ctl/max_cpus. Observing actual sched_getcpu()
        // across active workers detects paused cores with zero sysfs reads and prevents catastrophic
        // 8-on-6 spin-barrier preemption convoys (5 tok/s -> 22+ tok/s!).
        const int64_t now_cc_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        if (core_ctl_cap_ > 0 && now_cc_ns >= core_ctl_clamp_until_ns_) {
            core_ctl_cap_ = 0;
            core_ctl_live_mask_ = 0;
            obs_low_windows_ = 0;
        }
        if (sample_core_ctl) {
            const int64_t win_ns = (core_ctl_backoff_ > 0) ? 150000000LL : 250000000LL;
            if (obs_window_start_ns_ == 0) {
                obs_window_start_ns_ = now_cc_ns;
                obs_run_calls_ = 0;
            } else if ((now_cc_ns - obs_window_start_ns_) >= win_ns) {
                const uint64_t mask = observed_cpu_mask_.exchange(0, std::memory_order_relaxed);
                const uint32_t runs = obs_run_calls_;
                obs_run_calls_ = 0;
                obs_window_start_ns_ = now_cc_ns;
                // Require at least 16 saturated run() barriers in the window so brief
                // load/idle intervals never falsely trigger a core_ctl thread clamp.
                if (runs >= 16u) {
                    const int obs_cnt = __builtin_popcountll(mask);
                    const int min_clamp = (max_threads_ >= 8) ? 6 : std::max(2, max_threads_ - 2);
                    const int need_wins = (core_ctl_backoff_ > 0) ? 1 : 2;
                    if (obs_cnt >= 2 && obs_cnt < n_threads_) {
                        if (++obs_low_windows_ >= need_wins) {
                            core_ctl_cap_ = std::max(min_clamp, obs_cnt);
                            core_ctl_live_mask_ = (obs_cnt >= min_clamp) ? mask : 0;
                            // Exponential backoff (30s -> 120s -> 300s) avoids re-triggering 8-on-6 convoy every 2 turns
                            // while still recovering automatically when user unplugs charger or phone cools!
                            const int64_t hold_s = (core_ctl_backoff_ == 0) ? 30LL : ((core_ctl_backoff_ == 1) ? 120LL : 300LL);
                            core_ctl_clamp_until_ns_ = now_cc_ns + hold_s * 1000000000LL;
                            if (core_ctl_backoff_ < 2) ++core_ctl_backoff_;
                            obs_low_windows_ = 0;
                        }
                    } else {
                        obs_low_windows_ = 0;
                        if (core_ctl_cap_ == 0 && obs_cnt >= n_threads_) {
                            core_ctl_backoff_ = 0;
                        }
                    }
                }
            }
        }
        if (core_ctl_cap_ > 0) {
            if (core_ctl_live_mask_ != 0) {
                std::vector<int> live;
                live.reserve(allowed.size());
                for (int c : allowed) {
                    if (c >= 0 && c < 64 && (core_ctl_live_mask_ & (1ULL << c))) {
                        live.push_back(c);
                    }
                }
                if (static_cast<int>(live.size()) >= core_ctl_cap_) allowed = std::move(live);
            }
        }
        std::vector<int> active_cpus;
        active_cpus.reserve(static_cast<size_t>(req));
        // 1) Prefer fast performance cores (cpus_ is already sorted fastest-first!)
        for (int c : cpus_) {
            if (std::find(allowed.begin(), allowed.end(), c) != allowed.end()) {
                active_cpus.push_back(c);
            }
        }
        // 2) If OEM cpuset restricted us to <=2 fast cores (e.g. /moderate 0-1,5-6),
        //    also allow remaining cores in the cpuset instead of stacking threads on 2 cores.
        if (static_cast<int>(active_cpus.size()) < req && active_cpus.size() <= 2) {
            for (int c : allowed) {
                if (std::find(active_cpus.begin(), active_cpus.end(), c) == active_cpus.end()) {
                    active_cpus.push_back(c);
                }
            }
        }
        int eff = std::max(1, std::min(req, static_cast<int>(active_cpus.size())));
        if (core_ctl_cap_ > 0 && eff > core_ctl_cap_) eff = core_ctl_cap_;
        cpu_set_t new_mask;
        CPU_ZERO(&new_mask);
        for (int i = 0; i < eff; ++i) CPU_SET(active_cpus[static_cast<size_t>(i)], &new_mask);
        bool changed = (eff != n_threads_) || (active_cpus != eff_cpus_);
        if (changed) {
            std::lock_guard<std::mutex> lk(mu_);
            eff_cpus_ = std::move(active_cpus);
            eff_mask_ = new_mask;
            has_eff_mask_ = true;
            n_threads_ = eff;
            active_threads_.store(eff, std::memory_order_release);
            repin_epoch_.fetch_add(1, std::memory_order_release);
            if (active_.load(std::memory_order_relaxed)) {
                cv_.notify_all();
            }
        }
        // Re-pin main thread immediately after probing all_set above so thread 0 never drifts onto LITTLE cores.
        if (active_.load(std::memory_order_relaxed)) {
            const int pin_cpu = !eff_cpus_.empty() ? eff_cpus_[0] : cpus_[0];
            const cpu_set_t * fb = has_eff_mask_ ? &eff_mask_ : (has_fast_mask_ ? &fast_mask_ : (has_orig_mask_ ? &orig_mask_ : nullptr));
            pin_current_thread(pin_cpu, fb);
            main_pinned_ = true;
            main_pinned_tid_ = current_tid();
        } else {
            main_pinned_ = false;
        }
#else
        (void)sample_core_ctl;
#endif
    }

    // Inter-step power-pacing sleep: immediately drops workers into C-state condvar sleep
    // (skipping spin grace) for `sleep_us` microseconds, then restores active spin state.
    void pause_for_pacing(int64_t sleep_us) {
        if (sleep_us <= 0) return;
        const bool was_active = (sleep_us >= 250) && active_.exchange(false, std::memory_order_acq_rel);
        if (was_active) {
            pacing_sleep_.store(true, std::memory_order_release);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
        if (was_active) {
            std::lock_guard<std::mutex> lk(mu_);
            pacing_sleep_.store(false, std::memory_order_release);
            active_.store(true, std::memory_order_release);
            cv_.notify_all();
        }
    }

    void begin_active() {
        if (++active_depth_ > 1) return;
#if defined(__ANDROID__)
        // Reset core_ctl observation window at the start of every active burst so idle
        // gaps between turns or during weight loading never cause false thread clamping.
        observed_cpu_mask_.store(0, std::memory_order_relaxed);
        obs_window_start_ns_ = 0;
        obs_low_windows_ = 0;
        obs_run_calls_ = 0;
#endif
        sync_cpuset_topology(/*sample_core_ctl=*/false);
        const bool was_idle = !active_.load(std::memory_order_relaxed);
        const int32_t cur_tid = current_tid();
        if (was_idle || !main_pinned_ || main_pinned_tid_ != cur_tid) {
#if !defined(__APPLE__) && !defined(_WIN32)
            const int pin_cpu = !eff_cpus_.empty() ? eff_cpus_[0] : cpus_[0];
            const cpu_set_t * fb = has_eff_mask_ ? &eff_mask_ : (has_fast_mask_ ? &fast_mask_ : (has_orig_mask_ ? &orig_mask_ : nullptr));
            pin_current_thread(pin_cpu, fb);
#else
            pin_current_thread(cpus_[0]);
#endif
            main_pinned_ = true;
            main_pinned_tid_ = cur_tid;
        }
#if defined(__ANDROID__)
        active_start_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
        if (was_idle) {
            std::lock_guard<std::mutex> lk(mu_);
            active_.store(true, std::memory_order_release);
            cv_.notify_all();
        }
    }

    void end_active() {
        if (active_depth_ > 0 && --active_depth_ > 0) return;
        active_.store(false, std::memory_order_release);
#if defined(__ANDROID__)
        if (adpf_.active() && active_start_ns_ > 0) {
            const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            const int64_t dt_ns = now_ns - active_start_ns_;
            // Report periodically (at most every ~12ms) to keep PowerHAL boost pinned without binder spam.
            if (dt_ns > 0 && (now_ns - last_adpf_report_ns_) >= 12000000LL) {
                // Report >target work duration during active decode bursts so PowerHAL keeps
                // uclamp.min and LPDDR5X bus frequency boosted instead of down-clocking cores.
                adpf_.report_work_ns(std::max<int64_t>(dt_ns, 2000000LL));
                last_adpf_report_ns_ = now_ns;
            }
        }
#endif
    }

    // Run fn(ctx, tid, n_threads) across all threads with a single spin-barrier.
    void run(TaskFn fn, void * ctx) {
#if defined(__ANDROID__)
        // Periodically check live active-core topology during long decode turns
        // (begin_active() is held for the entire turn, so checking every 64 barriers catches
        // core_ctl hard-paused clusters within ~0.5s mid-turn with ~0 ns amortized overhead).
        ++obs_run_calls_;
        if ((++run_topo_tick_ & 63u) == 0u) {
            sync_cpuset_topology(/*sample_core_ctl=*/true);
        }
#endif
        const int nth = n_threads_;
        if (nth <= 1) {
            fn(ctx, 0, 1);
            return;
        }
        cur_fn_ = fn;
        cur_ctx_ = ctx;
        done_count_.store(0, std::memory_order_relaxed);
        const uint64_t g = ++next_gen_;
        job_word_.store(pack_job(g, nth), std::memory_order_seq_cst);

        // Dekker wake-check: zero mutex overhead on the steady-state hot spin path, while
        // guaranteeing no lost wakeups when active thread count expands or run() runs without begin_active().
        const uint64_t need_mask = (nth < 64) ? (((1ULL << nth) - 1ULL) & ~1ULL) : ~1ULL;
        if ((sleeping_mask_.load(std::memory_order_seq_cst) & need_mask) != 0ULL ||
            (nth > 64 && sleeping_high_.load(std::memory_order_seq_cst) > 0)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        fn(ctx, 0, nth);
#if defined(__ANDROID__)
        {
            const int cur_c = ::sched_getcpu();
            if (cur_c >= 0 && cur_c < 64) {
                observed_cpu_mask_.fetch_or(1ULL << cur_c, std::memory_order_relaxed);
            }
        }
#endif

        const int expected = nth - 1;
        int wait_spins = 0;
        constexpr int kMaxWaitSpins = 4096;
        while (done_count_.load(std::memory_order_acquire) < expected) {
            if (++wait_spins < kMaxWaitSpins) {
                cpu_relax();
            } else if ((wait_spins & 15) == 0) {
                // Fast-enough yield prevents barrier preemption convoys when core_ctl/OEM scheduler
                // transiently pauses a core, while still avoiding tight sched_yield() syscall storms.
                std::this_thread::yield();
            } else {
                cpu_relax();
            }
        }
        // Clear active_nth to 0 BEFORE returning so any sleeping/newly-woken worker with a stale
        // `seen < g` can never execute a completed generation or dereference a popped stack context.
        job_word_.store(pack_job(g, 0), std::memory_order_release);
    }

    // Hybrid static-first (67% zero-atomic contiguous slices) + tail work-stealing (33%).
    // Preserves end - start <= grain on every callback invocation.
    template <typename Fn>
    void parallel_steal(int total, int grain, Fn && fn) {
        if (total <= 0) return;
        if (n_threads_ == 1 || total <= grain) {
            fn(0, total);
            return;
        }
        using FnDecay = std::remove_reference_t<Fn>;
        const int n_chunks = (total + grain - 1) / grain;
        if (n_chunks <= n_threads_) {
            struct StaticCtx {
                int total;
                int grain;
                FnDecay * fn;
            };
            StaticCtx sctx{total, grain, &fn};
            run([](void * p, int tid, int /*nth*/) {
                auto * c = static_cast<StaticCtx *>(p);
                int start = tid * c->grain;
                if (start < c->total) {
                    (*c->fn)(start, std::min(start + c->grain, c->total));
                }
            }, &sctx);
            return;
        }
#if defined(__ANDROID__) || (defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
        // Mobile big.LITTLE (Cortex-X4/A720 DVFS, Apple P/E): 20% static + 80% dynamic steal eliminates straggler tail stalls.
        const int static_per_t = n_chunks / (5 * n_threads_);
#else
        // Homogeneous SMP (Raspberry Pi 5 4x A76, Linux/Desktop): 50% static + 50% steal avoids L3 atomic fetch_add contention.
        const int static_per_t = n_chunks / (2 * n_threads_);
#endif
        const int static_total = static_per_t * n_threads_ * grain;
        struct StealCtx {
            std::atomic<int> next;
            int total;
            int grain;
            int static_per_t;
            FnDecay * fn;
        };
        StealCtx sctx{static_total, total, grain, static_per_t, &fn};
        run([](void * p, int tid, int /*nth*/) {
            auto * c = static_cast<StealCtx *>(p);
            const int g = c->grain;
            const int tot = c->total;
            const int s0 = tid * c->static_per_t * g;
            const int s1 = std::min(s0 + c->static_per_t * g, tot);
            for (int pos = s0; pos < s1; pos += g) {
                (*c->fn)(pos, std::min(pos + g, tot));
            }
            while (true) {
                int start = c->next.fetch_add(g, std::memory_order_relaxed);
                if (start >= tot) break;
                (*c->fn)(start, std::min(start + g, tot));
            }
        }, &sctx);
    }

    // Wave 15: Pure dynamic LPT work-stealing (grain=1, 0 static skew!) for variable-cost tasks
    // such as sorted MoE experts (heaviest nb_tok DESC first, or hot-first / cold-last I/O!).
    template <typename Fn>
    void parallel_dynamic(int total, Fn && fn) {
        if (total <= 0) return;
        if (n_threads_ == 1 || total == 1) {
            fn(0, total);
            return;
        }
        using FnDecay = std::remove_reference_t<Fn>;
        struct DynCtx {
            std::atomic<int> next;
            int total;
            FnDecay * fn;
        };
        DynCtx dctx{0, total, &fn};
        run([](void * p, int /*tid*/, int /*nth*/) {
            auto * c = static_cast<DynCtx *>(p);
            const int tot = c->total;
            while (true) {
                const int idx = c->next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= tot) break;
                (*c->fn)(idx, idx + 1);
            }
        }, &dctx);
    }

private:
    static constexpr uint64_t pack_job(uint64_t gen, int nth) noexcept {
        return (gen << 16) | (static_cast<uint64_t>(nth) & 0xFFFFu);
    }

    int effective_clamped_threads_locked(int req) const noexcept {
        int eff = std::max(1, std::min({max_threads_, user_thread_cap_, req}));
#if !defined(__APPLE__) && !defined(_WIN32)
        if (has_eff_mask_ && !eff_cpus_.empty()) {
            eff = std::min(eff, static_cast<int>(eff_cpus_.size()));
        }
#endif
#if defined(__ANDROID__)
        if (core_ctl_cap_ > 0 && eff > core_ctl_cap_) {
            eff = core_ctl_cap_;
        }
#endif
        return std::max(1, eff);
    }

    std::vector<int> cpus_;
    std::vector<int> eff_cpus_;
    int max_threads_ = 1;
    int user_thread_cap_ = 1;
    int requested_threads_ = 1;
    int n_threads_ = 1;
    int batch_decode_threads_ = 0;
    int batch_prefill_threads_ = 0;
    bool sbc_adapt_decode_ = false;
    uint64_t next_gen_ = 0;
    std::vector<std::thread> workers_;
    std::vector<int32_t> tids_;
    std::atomic<int> tids_ready_{0};
    std::atomic<uint64_t> repin_epoch_{0};
    bool main_pinned_ = false;
    int32_t main_pinned_tid_ = 0;
    int active_depth_ = 0;
#if !defined(__APPLE__) && !defined(_WIN32)
    cpu_set_t orig_mask_{};
    bool has_orig_mask_ = false;
    cpu_set_t fast_mask_{};
    bool has_fast_mask_ = false;
    cpu_set_t eff_mask_{};
    bool has_eff_mask_ = false;
#endif
#if defined(__ANDROID__)
    AdpfHintSession adpf_;
    int64_t active_start_ns_ = 0;
    int64_t last_adpf_report_ns_ = 0;
    std::atomic<uint64_t> observed_cpu_mask_{0};
    int64_t obs_window_start_ns_ = 0;
    int obs_low_windows_ = 0;
    uint32_t obs_run_calls_ = 0;
    int core_ctl_cap_ = 0;
    int core_ctl_backoff_ = 0;
    uint64_t core_ctl_live_mask_ = 0;
    int64_t core_ctl_clamp_until_ns_ = 0;
    uint32_t run_topo_tick_ = 0;
#endif

    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> active_{false};
    std::atomic<bool> pacing_sleep_{false};
    std::atomic<int> active_threads_{1};
    std::atomic<uint64_t> sleeping_mask_{0};
    std::atomic<int> sleeping_high_{0};

    // Single atomic job descriptor packing (gen << 16) | active_nth (0 when idle between run() calls).
    alignas(64) std::atomic<uint64_t> job_word_{0};
    alignas(64) TaskFn cur_fn_ = nullptr;
    void * cur_ctx_ = nullptr;
    alignas(64) std::atomic<int> done_count_{0};

    void worker_loop(int tid, int cpu) {
#if !defined(__APPLE__) && !defined(_WIN32)
        pin_current_thread(cpu, has_fast_mask_ ? &fast_mask_ : (has_orig_mask_ ? &orig_mask_ : nullptr));
#else
        pin_current_thread(cpu);
#endif
        if (tid >= 0 && tid < static_cast<int>(tids_.size())) {
            tids_[static_cast<size_t>(tid)] = current_tid();
            tids_ready_.fetch_add(1, std::memory_order_release);
        }
        uint64_t seen = 0;
        uint64_t seen_repin = 0;
        // Post-active spin grace (~150-300 us) keeps workers hot across back-to-back
        // token decode / EAGLE-3 draft / verify calls (zero futex wake jitter!),
        // then sleeps cleanly on condvar (0% idle CPU between requests).
        constexpr int kIdleSpinGrace = 4000;
        int idle_spins = 0;
        int active_spins = 0;
        auto repin_self = [&]() {
#if !defined(__APPLE__) && !defined(_WIN32)
            int target_cpu = cpu;
            const cpu_set_t * fb = has_fast_mask_ ? &fast_mask_ : (has_orig_mask_ ? &orig_mask_ : nullptr);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (tid >= 0 && tid < static_cast<int>(eff_cpus_.size())) {
                    target_cpu = eff_cpus_[static_cast<size_t>(tid)];
                }
                if (has_eff_mask_) fb = &eff_mask_;
            }
            pin_current_thread(target_cpu, fb);
#else
            pin_current_thread(cpu);
#endif
        };
        while (!stop_.load(std::memory_order_acquire)) {
            uint64_t ep = repin_epoch_.load(std::memory_order_acquire);
            if (ep != seen_repin) {
                seen_repin = ep;
                repin_self();
            }
            const uint64_t w = job_word_.load(std::memory_order_acquire);
            const uint64_t cur = w >> 16;
            const int cur_nth = static_cast<int>(w & 0xFFFFu);
            if (cur != seen) {
                seen = cur;
                idle_spins = 0;
                active_spins = 0;
                if (stop_.load(std::memory_order_acquire)) break;
                if (tid < cur_nth) {
#if defined(__ANDROID__)
                    {
                        const int cur_c = ::sched_getcpu();
                        if (cur_c >= 0 && cur_c < 64) {
                            observed_cpu_mask_.fetch_or(1ULL << cur_c, std::memory_order_relaxed);
                        }
                    }
#endif
                    cur_fn_(cur_ctx_, tid, cur_nth);
                    done_count_.fetch_add(1, std::memory_order_release);
                }
                continue;
            }
            if (tid < active_threads_.load(std::memory_order_acquire)) {
                if (active_.load(std::memory_order_acquire)) {
                    idle_spins = 0;
                    if (++active_spins < 16384) {
                        cpu_relax();
                    } else if (active_spins < 262144) {
                        if ((active_spins & 255) == 0) {
                            // Throttled yield prevents kernel sched_yield() syscall storms & runqueue contention!
                            std::this_thread::yield();
                        } else {
                            cpu_relax();
                        }
                    } else {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                    continue;
                }
                if (!pacing_sleep_.load(std::memory_order_relaxed) && idle_spins < kIdleSpinGrace) {
                    ++idle_spins;
                    cpu_relax();
                    continue;
                }
            }
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (tid < 64) sleeping_mask_.fetch_or(1ULL << tid, std::memory_order_seq_cst);
                else          sleeping_high_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&] {
                    if (stop_.load(std::memory_order_acquire)) return true;
                    const uint64_t ww = job_word_.load(std::memory_order_seq_cst);
                    const uint64_t cg = ww >> 16;
                    const int cnth = static_cast<int>(ww & 0xFFFFu);
                    if (cg != seen && tid < cnth) return true;
                    if (tid >= active_threads_.load(std::memory_order_acquire)) return false;
                    return active_.load(std::memory_order_acquire);
                });
                if (tid < 64) sleeping_mask_.fetch_and(~(1ULL << tid), std::memory_order_release);
                else          sleeping_high_.fetch_sub(1, std::memory_order_release);
                if (stop_.load(std::memory_order_acquire)) break;
                idle_spins = 0;
                active_spins = 0;
                seen_repin = repin_epoch_.load(std::memory_order_acquire);
            }
            // Re-pin on wakeup (Android OneUI can reset cpuset while idle!)
            repin_self();
        }
    }
};

} // namespace qc
