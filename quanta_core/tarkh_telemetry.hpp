// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

// ============================================================================
// Tarkh Hardware Telemetry, Efficiency Knee & Power/Thermal Micro-Pacing Governor
// Zero-dependency POSIX / Linux / Android / macOS C++20 header
// ============================================================================

#include "pool.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <dirent.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(__ANDROID__)
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include <sys/system_properties.h>
#endif

namespace qc {

// ============================================================================
// Compile-Time Active ISA Identification
// ============================================================================

inline const char * active_isa() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return "arm64-i8mm";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "arm64-dotprod";
#else
    return "arm64-neon";
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX512VNNI__)
    return "x86_64-avx512vnni";
#elif defined(__AVX2__)
#if (defined(__clang__) && __clang_major__ >= 15) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 12)
    static const char * rt_isa = []() noexcept -> const char * {
        bool has_512vnni = false, has_avxvnni = false;
        qc::x86_detect_vnni_caps(has_512vnni, has_avxvnni);
        if (has_512vnni) return "x86_64-avx512vnni";
        if (has_avxvnni) return "x86_64-avxvnni";
        return "x86_64-avx2";
    }();
    return rt_isa;
#else
    return "x86_64-avx2";
#endif
#elif defined(__AVX512F__)
    return "x86_64-avx512";
#else
    return "x86_64-sse";
#endif
#else
    return "generic";
#endif
}

inline const char * short_isa() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return "i8mm";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "dotprod";
#else
    return "neon";
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX512VNNI__)
    return "avx512vnni";
#elif defined(__AVX2__)
#if (defined(__clang__) && __clang_major__ >= 15) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 12)
    static const char * rt_short = []() noexcept -> const char * {
        bool has_512vnni = false, has_avxvnni = false;
        qc::x86_detect_vnni_caps(has_512vnni, has_avxvnni);
        if (has_512vnni) return "avx512vnni";
        if (has_avxvnni) return "avxvnni";
        return "avx2";
    }();
    return rt_short;
#else
    return "avx2";
#endif
#elif defined(__AVX512F__)
    return "avx512";
#else
    return "sse";
#endif
#else
    return "generic";
#endif
}

// ============================================================================
// Pure String / Sensor Parsing Helpers (Deterministic & Unit-Testable)
// ============================================================================

inline std::string telemetry_trim(std::string s) {
    while (!s.empty() && (s.back() == '\0' || std::isspace(static_cast<unsigned char>(s.back())))) {
        s.pop_back();
    }
    size_t i = 0;
    while (i < s.size() && (s[i] == '\0' || std::isspace(static_cast<unsigned char>(s[i])))) {
        ++i;
    }
    if (i > 0) s.erase(0, i);
    // Replace any embedded NUL bytes (common in /proc/device-tree/model)
    for (char & c : s) {
        if (c == '\0') c = ' ';
    }
    return s;
}

inline std::string telemetry_lower(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline std::string telemetry_json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline void parse_meminfo_text(const std::string & text,
                               uint64_t & mem_total_mib,
                               uint64_t & mem_avail_mib,
                               uint64_t & swap_total_mib,
                               uint64_t & swap_used_mib) {
    mem_total_mib = 0;
    mem_avail_mib = 0;
    swap_total_mib = 0;
    swap_used_mib = 0;
    uint64_t mem_free_mib = 0;
    uint64_t swap_free_mib = 0;
    bool has_avail = false;

    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        unsigned long long kb = 0;
        if (line.rfind("MemTotal:", 0) == 0 &&
            std::sscanf(line.c_str(), "MemTotal: %llu", &kb) == 1) {
            mem_total_mib = static_cast<uint64_t>(kb / 1024ULL);
        } else if (line.rfind("MemAvailable:", 0) == 0 &&
                   std::sscanf(line.c_str(), "MemAvailable: %llu", &kb) == 1) {
            mem_avail_mib = static_cast<uint64_t>(kb / 1024ULL);
            has_avail = true;
        } else if (line.rfind("MemFree:", 0) == 0 &&
                   std::sscanf(line.c_str(), "MemFree: %llu", &kb) == 1) {
            mem_free_mib = static_cast<uint64_t>(kb / 1024ULL);
        } else if (line.rfind("SwapTotal:", 0) == 0 &&
                   std::sscanf(line.c_str(), "SwapTotal: %llu", &kb) == 1) {
            swap_total_mib = static_cast<uint64_t>(kb / 1024ULL);
        } else if (line.rfind("SwapFree:", 0) == 0 &&
                   std::sscanf(line.c_str(), "SwapFree: %llu", &kb) == 1) {
            swap_free_mib = static_cast<uint64_t>(kb / 1024ULL);
        }
    }
    if (!has_avail) mem_avail_mib = mem_free_mib;
    swap_used_mib = (swap_total_mib >= swap_free_mib) ? (swap_total_mib - swap_free_mib) : 0;
}

inline double parse_proc_status_rss_mib(const std::string & text) {
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str(), "VmRSS: %llu", &kb) == 1) {
                return static_cast<double>(kb) / 1024.0;
            }
        }
    }
    return 0.0;
}

// Normalize Linux thermal sysfs raw reading into Celsius.
// Standard Linux thermal_zone/hwmon reports millidegrees (e.g. 54200 -> 54.2 C).
// Some Qualcomm/Android zones report decidegrees (e.g. 542 -> 54.2 C) or whole degrees.
inline double normalize_temp_c(long raw) noexcept {
    if (raw <= 0 || raw > 200000L) return -1.0;
    double c = 0.0;
    if (raw >= 2000L) {
        c = static_cast<double>(raw) / 1000.0;
    } else if (raw >= 200L) {
        c = static_cast<double>(raw) / 10.0;
    } else {
        c = static_cast<double>(raw);
    }
    if (c < 5.0 || c > 125.0) return -1.0;
    return c;
}

inline bool is_cpu_thermal_zone_type(const std::string & type_raw) {
    const std::string t = telemetry_lower(type_raw);
    static constexpr const char * kCpuTags[] = {
        "cpu", "soc", "tsens", "x86_pkg", "pkg_temp", "coretemp",
        "k10temp", "zenpower", "big", "prime", "cluster", "ap_", "ap-",
        "a76", "a78", "a710", "a720", "x1", "x2", "x3", "x4", "oryon",
        "bcm", "brcm", "mtktscpu", "exynos", "acpitz", "tctl", "tdie"
    };
    for (const char * tag : kCpuTags) {
        if (t.find(tag) != std::string::npos) return true;
    }
    return false;
}

inline bool is_ignored_thermal_zone_type(const std::string & type_raw) {
    const std::string t = telemetry_lower(type_raw);
    static constexpr const char * kIgnoreTags[] = {
        "batt", "chg", "charger", "usb", "wifi", "wlan", "iwlwifi",
        "nvme", "r8169", "skin", "quiet", "flash", "camera", "modem", "pa_"
    };
    for (const char * tag : kIgnoreTags) {
        if (t.find(tag) != std::string::npos) return true;
    }
    return false;
}

// Compute battery power in Watts from raw voltage_now and current_now sysfs values.
// Handles both micro-units (uV/uA, standard Qualcomm/Linux) and milli-units (mV/mA, some OEM kernels).
inline double compute_battery_power_w(double voltage_raw, double current_raw) noexcept {
    const double v_abs = std::fabs(voltage_raw);
    const double i_abs = std::fabs(current_raw);
    if (v_abs <= 0.0 || i_abs <= 0.0) return -1.0;

    double volts = v_abs;
    if (v_abs > 100000.0) volts = v_abs * 1e-6;       // uV -> V (e.g. 4100000 -> 4.1V)
    else if (v_abs > 100.0) volts = v_abs * 1e-3;     // mV -> V (e.g. 4100 -> 4.1V)
    if (volts < 2.0 || volts > 30.0) return -1.0;

    // Try microamps first (standard Linux power_supply ABI)
    double w_ua = volts * (i_abs * 1e-6);
    if (w_ua >= 0.05 && w_ua <= 150.0) return w_ua;

    // Fallback: some mobile kernels expose current_now in milliamps
    double w_ma = volts * (i_abs * 1e-3);
    if (w_ma >= 0.05 && w_ma <= 150.0) return w_ma;

    return -1.0;
}

// Compute RAPL average power in Watts from two energy_uj counter readings with wraparound handling.
inline double compute_rapl_power_w(uint64_t e0_uj, uint64_t e1_uj,
                                   uint64_t max_range_uj, double dt_s) noexcept {
    if (dt_s <= 1e-4) return -1.0;
    uint64_t delta_uj = 0;
    if (e1_uj >= e0_uj) {
        delta_uj = e1_uj - e0_uj;
    } else if (max_range_uj > e0_uj) {
        delta_uj = (max_range_uj - e0_uj) + e1_uj;
    } else {
        return -1.0;
    }
    const double watts = (static_cast<double>(delta_uj) * 1e-6) / dt_s;
    if (watts < 0.01 || watts > 1000.0) return -1.0;
    return watts;
}

// ============================================================================
// Live OS / Sysfs Hardware Readers
// ============================================================================

inline std::string read_first_line_file(const std::string & path) {
    std::ifstream f(path, std::ios::in | std::ios::binary);
    if (!f) return "";
    std::string s;
    std::getline(f, s);
    return telemetry_trim(std::move(s));
}

inline bool read_long_file(const std::string & path, long & out) {
    std::ifstream f(path);
    if (!f) return false;
    long v = 0;
    if (!(f >> v)) return false;
    out = v;
    return true;
}

inline bool read_u64_file(const std::string & path, uint64_t & out) {
    std::ifstream f(path);
    if (!f) return false;
    unsigned long long v = 0;
    if (!(f >> v)) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline std::string read_soc_name() {
#if defined(__APPLE__)
    char buf[256] = {};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
        return telemetry_trim(std::string(buf));
    }
    sz = sizeof(buf) - 1;
    if (sysctlbyname("hw.model", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
        return telemetry_trim(std::string(buf));
    }
    return "Apple Silicon";
#elif defined(_WIN32)
    return qc::win_cpu_brand();
#else
#if defined(__ANDROID__)
    {
        char prop[PROP_VALUE_MAX] = {};
        if (__system_property_get("ro.soc.model", prop) > 0 && prop[0] != '\0') {
            std::string soc = telemetry_trim(prop);
            char mfr[PROP_VALUE_MAX] = {};
            if (__system_property_get("ro.soc.manufacturer", mfr) > 0 && mfr[0] != '\0') {
                std::string m = telemetry_trim(mfr);
                if (telemetry_lower(soc).find(telemetry_lower(m)) == std::string::npos) {
                    return m + " " + soc;
                }
            }
            return soc;
        }
        if (__system_property_get("ro.hardware.chipname", prop) > 0 && prop[0] != '\0') {
            return telemetry_trim(prop);
        }
    }
#endif
    // Device-tree model (Raspberry Pi 5, ARM SBCs, mobile Linux)
    {
        std::string dt = read_first_line_file("/proc/device-tree/model");
        if (dt.empty()) dt = read_first_line_file("/sys/firmware/devicetree/base/model");
        if (!dt.empty()) return dt;
    }
    // SoC bus machine / soc_id (Qualcomm / ARM SoCs)
    {
        std::string mach = read_first_line_file("/sys/devices/soc0/machine");
        if (!mach.empty()) return mach;
    }
    // /proc/cpuinfo (x86_64 "model name", ARM "Hardware" / "Model")
    {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        std::string fallback_hw;
        while (std::getline(f, line)) {
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string key = telemetry_trim(line.substr(0, colon));
            std::string val = telemetry_trim(line.substr(colon + 1));
            if (val.empty()) continue;
            if (key == "model name" || key == "Model") return val;
            if (key == "Hardware" && fallback_hw.empty()) fallback_hw = val;
        }
        if (!fallback_hw.empty()) return fallback_hw;
    }
    return active_isa();
#endif
}

inline bool is_generic_dmi_placeholder(const std::string & raw) {
    const std::string s = telemetry_lower(telemetry_trim(raw));
    if (s.size() <= 1) return true;
    static constexpr const char * kGeneric[] = {
        "to be filled", "default string", "system product name", "system manufacturer",
        "system version", "base board", "not specified", "not available",
        "not applicable", "unknown", "none", "n/a", "o.e.m.", "oem",
        "invalid", "chassis", "000000", "123456", "empty"
    };
    for (const char * g : kGeneric) {
        if (s == g || s.find(g) != std::string::npos) return true;
    }
    return false;
}

// Strictly anonymous hardware device model (NEVER hostname, serial number, or UUID).
inline std::string read_device_model() {
#if defined(__ANDROID__)
    char mfr[PROP_VALUE_MAX] = {};
    char mdl[PROP_VALUE_MAX] = {};
    const bool has_mfr = (__system_property_get("ro.product.manufacturer", mfr) > 0 && mfr[0] != '\0');
    const bool has_mdl = (__system_property_get("ro.product.model", mdl) > 0 && mdl[0] != '\0');
    std::string m = has_mfr ? telemetry_trim(mfr) : "";
    std::string p = has_mdl ? telemetry_trim(mdl) : "";
    if (!m.empty() && !p.empty()) {
        if (telemetry_lower(p).rfind(telemetry_lower(m), 0) == 0) return p;
        return m + " " + p;
    }
    if (!p.empty()) return p;
    return "";
#elif defined(__APPLE__)
    char buf[256] = {};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("hw.machine", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
        return telemetry_trim(std::string(buf));
    }
    sz = sizeof(buf) - 1;
    if (sysctlbyname("hw.model", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
        return telemetry_trim(std::string(buf));
    }
    return "";
#elif defined(__linux__)
    {
        std::string dt = read_first_line_file("/proc/device-tree/model");
        if (dt.empty()) dt = read_first_line_file("/sys/firmware/devicetree/base/model");
        if (!dt.empty() && !is_generic_dmi_placeholder(dt)) return dt;
    }
    {
        auto read_dmi = [](const char * field) -> std::string {
            std::string v = read_first_line_file(std::string("/sys/class/dmi/id/") + field);
            return is_generic_dmi_placeholder(v) ? "" : v;
        };
        std::string vendor = read_dmi("sys_vendor");
        if (vendor.empty()) vendor = read_dmi("board_vendor");
        std::string product = read_dmi("product_name");
        if (product.empty()) product = read_dmi("board_name");
        if (!vendor.empty() && !product.empty()) {
            if (telemetry_lower(product).rfind(telemetry_lower(vendor), 0) == 0) return product;
            return vendor + " " + product;
        }
        if (!product.empty()) return product;
    }
    return "";
#else
    return "";
#endif
}

inline std::string clean_numeric_os_release(const std::string & raw) {
    const std::string s = telemetry_trim(raw);
    const size_t dash = s.find('-');
    const std::string head = (dash == std::string::npos) ? s : s.substr(0, dash);
    std::string out;
    int parts = 0;
    size_t i = 0;
    while (i < head.size() && parts < 2) {
        size_t j = head.find('.', i);
        std::string seg = (j == std::string::npos) ? head.substr(i) : head.substr(i, j - i);
        if (seg.empty()) break;
        bool all_digits = true;
        for (unsigned char ch : seg) {
            if (!std::isdigit(ch)) { all_digits = false; break; }
        }
        if (!all_digits) break;
        if (!out.empty()) out.push_back('.');
        out += seg;
        ++parts;
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

// Strictly anonymous OS/kernel version string (e.g. "Linux 6.18 arm64", NEVER hostname/username).
inline std::string read_os_version() {
#if defined(__aarch64__) || defined(_M_ARM64)
    const char * arch = "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    const char * arch = "x86_64";
#elif defined(__arm__)
    const char * arch = "arm32";
#elif defined(__riscv)
    const char * arch = "riscv64";
#else
    const char * arch = "unknown";
#endif
#if defined(__ANDROID__)
    char rel[PROP_VALUE_MAX] = {};
    if (__system_property_get("ro.build.version.release", rel) > 0 && rel[0] != '\0') {
        return std::string("Android ") + telemetry_trim(rel) + " " + arch;
    }
    return std::string("Android ") + arch;
#elif defined(__APPLE__)
    char buf[128] = {};
    size_t sz = sizeof(buf) - 1;
    std::string ver;
    if (sysctlbyname("kern.osproductversion", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
        ver = clean_numeric_os_release(buf);
    }
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    const char * os_lbl = "iOS";
#else
    const char * os_lbl = "macOS";
#endif
    return ver.empty() ? (std::string(os_lbl) + " " + arch) : (std::string(os_lbl) + " " + ver + " " + arch);
#elif defined(__linux__)
    const std::string rel = clean_numeric_os_release(read_first_line_file("/proc/sys/kernel/osrelease"));
    return rel.empty() ? (std::string("Linux ") + arch) : (std::string("Linux ") + rel + " " + arch);
#elif defined(_WIN32)
    return std::string("Windows ") + arch;
#else
    return std::string("unknown ") + arch;
#endif
}

// Fast zero-subprocess GPU name reader (NVIDIA procfs Model line only — NEVER UUID — or Pi VideoCore).
inline std::string read_gpu_name_fast() {
#if defined(__linux__) && !defined(__ANDROID__)
    if (DIR * d = ::opendir("/proc/driver/nvidia/gpus")) {
        struct dirent * ent = nullptr;
        while ((ent = ::readdir(d)) != nullptr) {
            if (ent->d_name[0] == '.') continue;
            std::ifstream f(std::string("/proc/driver/nvidia/gpus/") + ent->d_name + "/information");
            std::string line;
            while (std::getline(f, line)) {
                auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                if (telemetry_lower(telemetry_trim(line.substr(0, colon))) == "model") {
                    std::string mdl = telemetry_trim(line.substr(colon + 1));
                    if (!mdl.empty()) {
                        ::closedir(d);
                        return mdl;
                    }
                }
            }
        }
        ::closedir(d);
    }
    const std::string dt = telemetry_lower(read_first_line_file("/proc/device-tree/model"));
    if (dt.find("raspberry pi 5") != std::string::npos) return "Broadcom VideoCore VII (V3D 7.1)";
    if (dt.find("raspberry pi 4") != std::string::npos) return "Broadcom VideoCore VI (V3D 4.2)";
#endif
    return "";
}

// Per-core live CPU frequency (scaling_cur_freq) and thermal/policy ceiling (scaling_max_freq) in MHz.
inline void read_per_core_freqs_and_caps(std::vector<int> & cur_mhz,
                                         std::vector<int> & cap_mhz) {
    cur_mhz.clear();
    cap_mhz.clear();
#if defined(__APPLE__)
    uint64_t hz_cur = 0, hz_max = 0;
    size_t sz = sizeof(hz_cur);
    if (sysctlbyname("hw.cpufrequency", &hz_cur, &sz, nullptr, 0) == 0 && hz_cur > 0) {
        cur_mhz.push_back(static_cast<int>(hz_cur / 1000000ULL));
    }
    sz = sizeof(hz_max);
    if (sysctlbyname("hw.cpufrequency_max", &hz_max, &sz, nullptr, 0) == 0 && hz_max > 0) {
        cap_mhz.push_back(static_cast<int>(hz_max / 1000000ULL));
    }
#elif defined(__linux__)
    for (int i = 0; i < 128; ++i) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/";
        long fcur = 0, fcap = 0, fhw = 0;
        const bool has_cur = (read_long_file(base + "scaling_cur_freq", fcur) && fcur > 0) ||
                             (read_long_file(base + "cpuinfo_cur_freq", fcur) && fcur > 0);
        const bool has_cap = (read_long_file(base + "scaling_max_freq", fcap) && fcap > 0);
        const bool has_hw  = (read_long_file(base + "cpuinfo_max_freq", fhw) && fhw > 0);
        if (!has_cur && !has_cap && !has_hw) {
            if (i > 0) break;
            continue;
        }
        cur_mhz.push_back(has_cur ? static_cast<int>(fcur / 1000L) : 0);
        cap_mhz.push_back(has_cap ? static_cast<int>(fcap / 1000L)
                                  : (has_hw ? static_cast<int>(fhw / 1000L) : 0));
    }
#endif
}

struct BatteryTelemetry {
    int pct = -1;          // 0..100, or -1 if no battery (AC desktop / Raspberry Pi)
    int is_charging = -1;  // 1=charging, 0=not charging, -1=unknown/no battery
    double temp_c = -1.0;  // Celsius, or -1.0 if unavailable
    double watts = -1.0;   // Watts, or -1.0 if unavailable
};

inline BatteryTelemetry read_battery_telemetry() {
    BatteryTelemetry bt;
#if defined(__linux__)
    if (DIR * d = ::opendir("/sys/class/power_supply")) {
        struct dirent * ent = nullptr;
        while ((ent = ::readdir(d)) != nullptr) {
            const std::string name(ent->d_name);
            const std::string low = telemetry_lower(name);
            if (!(name.rfind("BAT", 0) == 0 || low == "battery")) continue;
            const std::string dir = "/sys/class/power_supply/" + name;
            long cap = -1;
            if (bt.pct < 0 && read_long_file(dir + "/capacity", cap) && cap >= 0 && cap <= 100) {
                bt.pct = static_cast<int>(cap);
            }
            if (bt.is_charging < 0) {
                const std::string st = telemetry_lower(read_first_line_file(dir + "/status"));
                if (st == "charging") bt.is_charging = 1;
                else if (st == "discharging" || st == "not charging" || st == "full") bt.is_charging = 0;
            }
            long traw = 0;
            if (bt.temp_c < 0.0 && read_long_file(dir + "/temp", traw) && traw > 0) {
                double tc = (traw > 2000L) ? (traw / 1000.0)
                          : (traw > 150L ? (traw / 10.0) : static_cast<double>(traw));
                if (tc >= 0.0 && tc <= 90.0) bt.temp_c = tc;
            }
            if (bt.watts < 0.0) {
                long p_uw = 0;
                if (read_long_file(dir + "/power_now", p_uw) && p_uw != 0) {
                    const double w = std::fabs(static_cast<double>(p_uw)) * 1e-6;
                    if (w >= 0.05 && w <= 250.0) bt.watts = w;
                } else {
                    long v_raw = 0, i_raw = 0;
                    if (read_long_file(dir + "/voltage_now", v_raw) &&
                        read_long_file(dir + "/current_now", i_raw)) {
                        const double w = compute_battery_power_w(static_cast<double>(v_raw),
                                                                 static_cast<double>(i_raw));
                        if (w > 0.0) bt.watts = w;
                    }
                }
            }
            if (bt.pct >= 0) break;
        }
        ::closedir(d);
    }
#endif
    return bt;
}

inline double thermal_throttle_threshold_c() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    // Intel/AMD x86 desktop & laptop CPUs run up to TJmax = 100 C (normal load 70-88 C).
    return 95.0;
#else
    // ARM64 mobile SoCs & SBCs (Raspberry Pi 5 throttles at 80 C).
    return 80.0;
#endif
}

inline bool read_thermal_throttled(double temp_peak_c,
                                   const std::vector<int> & caps_start = {},
                                   const std::vector<int> & caps_end = {},
                                   bool allow_vcgencmd = false) {
    if (std::isfinite(temp_peak_c) && temp_peak_c >= thermal_throttle_threshold_c()) return true;
    // Detect active scaling_max_freq clamping (>8% cap drop across run)
    if (!caps_start.empty() && caps_start.size() == caps_end.size()) {
        for (size_t i = 0; i < caps_start.size(); ++i) {
            if (caps_start[i] > 500 && caps_end[i] > 0 &&
                caps_end[i] < static_cast<int>(caps_start[i] * 0.92)) {
                return true;
            }
        }
    }
#if defined(__linux__) && !defined(__ANDROID__)
    if (allow_vcgencmd) {
        std::ifstream chk("/usr/bin/vcgencmd");
        if (chk.good()) {
            FILE * fp = ::popen("/usr/bin/vcgencmd get_throttled 2>/dev/null", "r");
            if (fp) {
                char buf[128] = {};
                const bool got = (std::fgets(buf, sizeof(buf), fp) != nullptr);
                ::pclose(fp);
                if (got) {
                    const char * eq = std::strchr(buf, '=');
                    if (eq) {
                        unsigned long long mask = std::strtoull(eq + 1, nullptr, 0);
                        if ((mask & 0x0eULL) != 0ULL) return true;
                    }
                }
            }
        }
    }
#else
    (void)allow_vcgencmd;
#endif
    return false;
}

inline void read_cpu_freqs_mhz(double & max_mhz, double & cur_mhz,
                               std::vector<double> * per_core_max_mhz = nullptr) {
    max_mhz = 0.0;
    cur_mhz = 0.0;
    if (per_core_max_mhz) per_core_max_mhz->clear();
#if defined(__APPLE__)
    uint64_t hz = 0;
    size_t sz = sizeof(hz);
    if (sysctlbyname("hw.cpufrequency_max", &hz, &sz, nullptr, 0) == 0 && hz > 0) {
        max_mhz = static_cast<double>(hz) / 1e6;
    }
    sz = sizeof(hz);
    if (sysctlbyname("hw.cpufrequency", &hz, &sz, nullptr, 0) == 0 && hz > 0) {
        cur_mhz = static_cast<double>(hz) / 1e6;
    }
#elif defined(_WIN32)
    // CPU frequency sensors not read via sysfs on Windows
#else
    for (int i = 0; i < 128; ++i) {
        long fmax = 0;
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/";
        if (!read_long_file(base + "cpuinfo_max_freq", fmax) || fmax <= 0) {
            if (i > 0) break;
            continue;
        }
        const double mhz = static_cast<double>(fmax) / 1000.0;
        if (mhz > max_mhz) max_mhz = mhz;
        if (per_core_max_mhz) per_core_max_mhz->push_back(mhz);
        long fcur = 0;
        if (read_long_file(base + "scaling_cur_freq", fcur) && fcur > 0) {
            const double cmhz = static_cast<double>(fcur) / 1000.0;
            if (cmhz > cur_mhz) cur_mhz = cmhz;
        }
    }
#endif
}

inline double read_process_rss_mib() {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info {};
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &cnt) == KERN_SUCCESS) {
        return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(_WIN32)
    return qc::win_read_process_rss_mib();
#else
    std::ifstream f("/proc/self/status");
    if (!f) return 0.0;
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_proc_status_rss_mib(ss.str());
#endif
}

inline void read_memory_telemetry(uint64_t & mem_total_mib,
                                  uint64_t & mem_avail_mib,
                                  uint64_t & swap_total_mib,
                                  uint64_t & swap_used_mib,
                                  double & rss_mib) {
    mem_total_mib = 0;
    mem_avail_mib = 0;
    swap_total_mib = 0;
    swap_used_mib = 0;
    rss_mib = read_process_rss_mib();
#if defined(__APPLE__)
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, nullptr, 0) == 0) {
        mem_total_mib = mem / (1024ULL * 1024ULL);
#if TARGET_OS_IPHONE
        mem_avail_mib = static_cast<uint64_t>(os_proc_available_memory()) / (1024ULL * 1024ULL);
#else
        vm_size_t pg_sz = 4096;
        host_page_size(mach_host_self(), &pg_sz);
        vm_statistics64_data_t vm_stat {};
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&vm_stat), &cnt) == KERN_SUCCESS) {
            const uint64_t avail_b = (static_cast<uint64_t>(vm_stat.free_count) +
                                      static_cast<uint64_t>(vm_stat.inactive_count) +
                                      static_cast<uint64_t>(vm_stat.purgeable_count)) *
                                     static_cast<uint64_t>(pg_sz);
            mem_avail_mib = avail_b / (1024ULL * 1024ULL);
        } else {
            mem_avail_mib = (mem_total_mib * 55ULL) / 100ULL;
        }
#endif
    }
#elif defined(_WIN32)
    uint64_t tot_b = 0, avail_b = 0;
    if (qc::win_read_mem_bytes(tot_b, avail_b)) {
        mem_total_mib = tot_b / (1024ULL * 1024ULL);
        mem_avail_mib = avail_b / (1024ULL * 1024ULL);
    }
#else
    std::ifstream f("/proc/meminfo");
    if (f) {
        std::ostringstream ss;
        ss << f.rdbuf();
        parse_meminfo_text(ss.str(), mem_total_mib, mem_avail_mib, swap_total_mib, swap_used_mib);
    }
#endif
}

inline double read_cpu_temp_c() {
#if defined(__APPLE__) || defined(_WIN32)
    return -1.0;
#else
    double best_cpu = -1.0;
    double best_fallback = -1.0;

    // 1) Scan /sys/class/thermal/thermal_zone0..63 (Android, Raspberry Pi 5, Intel/ARM Linux)
    for (int z = 0; z < 64; ++z) {
        const std::string zdir = "/sys/class/thermal/thermal_zone" + std::to_string(z);
        long raw = 0;
        if (!read_long_file(zdir + "/temp", raw)) continue;
        const double c = normalize_temp_c(raw);
        if (c < 0.0) continue;
        const std::string ztype = read_first_line_file(zdir + "/type");
        if (is_cpu_thermal_zone_type(ztype)) {
            if (c > best_cpu) best_cpu = c;
        } else if (!is_ignored_thermal_zone_type(ztype)) {
            if (c > best_fallback) best_fallback = c;
        }
    }
    if (best_cpu > 0.0) return best_cpu;

    // 2) Scan /sys/class/hwmon/hwmon0..31 for CPU sensors (AMD k10temp, Intel coretemp, zenpower, Pi 5 cpu_thermal)
    for (int h = 0; h < 32; ++h) {
        const std::string hdir = "/sys/class/hwmon/hwmon" + std::to_string(h);
        const std::string name = read_first_line_file(hdir + "/name");
        if (name.empty()) continue;
        if (!is_cpu_thermal_zone_type(name)) continue;
        for (int ti = 1; ti <= 8; ++ti) {
            long raw = 0;
            if (!read_long_file(hdir + "/temp" + std::to_string(ti) + "_input", raw)) continue;
            const double c = normalize_temp_c(raw);
            if (c > best_cpu) best_cpu = c;
        }
    }
    if (best_cpu > 0.0) return best_cpu;
    return best_fallback;
#endif
}

inline bool read_rapl_energy_uj(uint64_t & energy_uj, uint64_t & max_range_uj) {
#if defined(__APPLE__) || defined(_WIN32)
    (void)energy_uj; (void)max_range_uj;
    return false;
#else
    if (!read_u64_file("/sys/class/powercap/intel-rapl:0/energy_uj", energy_uj)) {
        return false;
    }
    max_range_uj = 0;
    (void)read_u64_file("/sys/class/powercap/intel-rapl:0/max_energy_range_uj", max_range_uj);
    return true;
#endif
}

inline double read_battery_power_w() {
#if defined(__APPLE__) || defined(_WIN32)
    return -1.0;
#else
    static constexpr const char * kSupplies[] = {
        "/sys/class/power_supply/battery",
        "/sys/class/power_supply/BAT0",
        "/sys/class/power_supply/BAT1"
    };
    for (const char * dir : kSupplies) {
        const std::string base(dir);
        long p_uw = 0;
        if (read_long_file(base + "/power_now", p_uw) && p_uw != 0) {
            const double w = std::fabs(static_cast<double>(p_uw)) * 1e-6;
            if (w >= 0.05 && w <= 250.0) return w;
        }
        long v_raw = 0, i_raw = 0;
        if (read_long_file(base + "/voltage_now", v_raw) &&
            read_long_file(base + "/current_now", i_raw)) {
            const double w = compute_battery_power_w(static_cast<double>(v_raw),
                                                     static_cast<double>(i_raw));
            if (w > 0.0) return w;
        }
    }
    return -1.0;
#endif
}

inline double read_hwmon_power_w() {
#if defined(__APPLE__) || defined(_WIN32)
    return -1.0;
#else
    for (int h = 0; h < 32; ++h) {
        const std::string hdir = "/sys/class/hwmon/hwmon" + std::to_string(h);
        const std::string name = telemetry_lower(read_first_line_file(hdir + "/name"));
        if (name.empty()) continue;
        // Skip unrelated peripheral NIC/NVMe/WiFi sensors
        if (is_ignored_thermal_zone_type(name)) continue;

        // Direct power sensor in microwatts (e.g. fam15h_power, ina231, rpi_pmic)
        long p_uw = 0;
        if (read_long_file(hdir + "/power1_input", p_uw) ||
            read_long_file(hdir + "/power1_average", p_uw)) {
            const double w = static_cast<double>(p_uw) * 1e-6;
            if (w >= 0.1 && w <= 500.0) return w;
        }

        // Raspberry Pi 5 PMIC / INA rail summation (curr*_input in mA * in*_input in mV -> uW)
        if (name.find("rpi") != std::string::npos ||
            name.find("pmic") != std::string::npos ||
            name.find("ina") != std::string::npos) {
            double total_w = 0.0;
            int rails = 0;
            for (int r = 1; r <= 16; ++r) {
                long mv = 0, ma = 0;
                if (read_long_file(hdir + "/in" + std::to_string(r) + "_input", mv) &&
                    read_long_file(hdir + "/curr" + std::to_string(r) + "_input", ma)) {
                    if (mv > 0 && ma > 0) {
                        total_w += (static_cast<double>(mv) * static_cast<double>(ma)) * 1e-6;
                        ++rails;
                    }
                }
            }
            if (rails > 0 && total_w >= 0.1 && total_w <= 150.0) return total_w;
        }
    }
    return -1.0;
#endif
}

// Thread-safe best-effort instantaneous power draw in Watts.
// Order: Battery (Android/laptop) -> hwmon/PMIC (Pi 5/SBC) -> Intel/AMD RAPL delta.
// When `allow_short_wait == false`, never sleeps (safe for <1ms HTTP /health).
inline double read_live_power_w(bool allow_short_wait = false) {
    const double batt_w = read_battery_power_w();
    if (batt_w > 0.0) return batt_w;

    const double hw_w = read_hwmon_power_w();
    if (hw_w > 0.0) return hw_w;

    uint64_t e_now = 0, max_r = 0;
    if (!read_rapl_energy_uj(e_now, max_r)) return -1.0;

    using Clock = std::chrono::steady_clock;
    struct RaplCache {
        std::mutex mu;
        bool has_prev = false;
        uint64_t prev_e = 0;
        Clock::time_point prev_t {};
        double last_w = -1.0;
    };
    static RaplCache cache;

    const auto t_now = Clock::now();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        if (cache.has_prev) {
            const double dt = std::chrono::duration<double>(t_now - cache.prev_t).count();
            if (dt >= 0.025) {
                const double w = compute_rapl_power_w(cache.prev_e, e_now, max_r, dt);
                cache.prev_e = e_now;
                cache.prev_t = t_now;
                if (w > 0.0) cache.last_w = w;
                return cache.last_w;
            }
            if (cache.last_w > 0.0 || !allow_short_wait) {
                return cache.last_w;
            }
        } else {
            cache.has_prev = true;
            cache.prev_e = e_now;
            cache.prev_t = t_now;
            if (!allow_short_wait) return -1.0;
        }
    }

    // Short 40ms window only when explicitly allowed (e.g. --calibrate-json or CLI /temp)
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    uint64_t e1 = 0, max_r1 = 0;
    const auto t1 = Clock::now();
    if (!read_rapl_energy_uj(e1, max_r1)) return -1.0;
    const double dt = std::chrono::duration<double>(t1 - t_now).count();
    const double w = compute_rapl_power_w(e_now, e1, max_r1 ? max_r1 : max_r, dt);
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        cache.has_prev = true;
        cache.prev_e = e1;
        cache.prev_t = t1;
        if (w > 0.0) cache.last_w = w;
        return cache.last_w;
    }
}

// Interval energy/power sampler for exact per-turn or per-sweep average Watts (zero sleep!).
class EnergySampler {
public:
    using Clock = std::chrono::steady_clock;

    void start() {
        t0_ = Clock::now();
        has_rapl_ = read_rapl_energy_uj(e0_uj_, max_range_uj_);
        start_w_ = has_rapl_ ? -1.0 : read_live_power_w(false);
    }

    double stop_avg_watts() const {
        const double dt = std::chrono::duration<double>(Clock::now() - t0_).count();
        if (has_rapl_ && dt >= 0.005) {
            uint64_t e1 = 0, mr1 = 0;
            if (read_rapl_energy_uj(e1, mr1)) {
                const double w = compute_rapl_power_w(e0_uj_, e1, mr1 ? mr1 : max_range_uj_, dt);
                if (w > 0.0) return w;
            }
        }
        const double end_w = read_live_power_w(false);
        if (start_w_ > 0.0 && end_w > 0.0) return 0.5 * (start_w_ + end_w);
        if (end_w > 0.0) return end_w;
        return start_w_;
    }

private:
    Clock::time_point t0_ {};
    bool has_rapl_ = false;
    uint64_t e0_uj_ = 0;
    uint64_t max_range_uj_ = 0;
    double start_w_ = -1.0;
};

struct HardwareTelemetry {
    std::string soc_name;
    std::string isa;
    std::string isa_short;
    int total_cpus = 1;
    int fast_cpus = 1;
    double max_freq_mhz = 0.0;
    double cur_freq_mhz = 0.0;
    uint64_t mem_total_mib = 0;
    uint64_t mem_avail_mib = 0;
    uint64_t swap_total_mib = 0;
    uint64_t swap_used_mib = 0;
    double rss_mib = 0.0;
    double temp_c = -1.0;
    double power_w = -1.0;
};

inline HardwareTelemetry read_hardware_telemetry(bool allow_power_wait = false) {
    HardwareTelemetry t;
    t.soc_name = read_soc_name();
    t.isa = active_isa();
    t.isa_short = short_isa();
    t.total_cpus = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    t.fast_cpus = std::max(1, static_cast<int>(detect_fast_cpus(0).size()));
    read_cpu_freqs_mhz(t.max_freq_mhz, t.cur_freq_mhz);
    read_memory_telemetry(t.mem_total_mib, t.mem_avail_mib,
                          t.swap_total_mib, t.swap_used_mib, t.rss_mib);
    t.temp_c = read_cpu_temp_c();
    t.power_w = read_live_power_w(allow_power_wait);
    return t;
}

// ============================================================================
// First-Principles Power Mode Mapping & Efficiency Knee Model
// ============================================================================

struct PowerModeConfig {
    std::string mode = "max";
    int threads = 1;
    int duty_pct = 100;
};

inline std::string normalize_power_mode(const std::string & raw) {
    const std::string m = telemetry_lower(telemetry_trim(raw));
    if (m == "eco" || m == "low" || m == "cool") return "eco";
    if (m == "sweetspot" || m == "sweet" || m == "balanced" || m == "auto" || m == "knee") return "sweetspot";
    return "max";
}

// Maps --power-mode eco|sweetspot|max to default (threads, duty_pct):
//   eco       -> 60% threads + 75% duty
//   sweetspot -> 85% threads (efficiency knee default) + 85% duty
//   max       -> 100% threads + 100% duty
inline PowerModeConfig resolve_power_mode(const std::string & mode_raw, int base_threads) {
    const int bt = std::max(1, base_threads);
    const std::string mode = normalize_power_mode(mode_raw);
    PowerModeConfig cfg;
    cfg.mode = mode;
    if (mode == "eco") {
        cfg.threads = std::max(1, (bt * 60 + 50) / 100);
        cfg.duty_pct = 75;
    } else if (mode == "sweetspot") {
        cfg.threads = (bt <= 4) ? bt : std::max(1, (bt * 85 + 50) / 100);
        cfg.duty_pct = 85;
    } else {
        cfg.threads = bt;
        cfg.duty_pct = 100;
    }
    return cfg;
}

struct EfficiencyPoint {
    int threads = 1;
    int duty_pct = 100;
    double gbs = 0.0;
    double est_rel_power = 1.0;
    double gbs_per_w = 0.0;
};

struct EfficiencyKneeResult {
    int knee_threads = 1;
    int knee_duty_pct = 100;
    std::string recommend_power_mode = "max";
    std::vector<EfficiencyPoint> curve;
};

// First-principles DVFS CMOS dynamic + uncore/DRAM static relative power model:
//   P_rel(t, d) = 0.80 * (t/T)^1.35 * (d/100)^1.25 + 0.20 * (0.5 + 0.5 * (d/100))
// Exact 1.000 at (T, 100%). Captures super-linear voltage/frequency knee under multi-core boost
// and C-state idle savings during inter-step off-duty pacing.
inline double estimate_relative_power(int threads, int max_threads, int duty_pct) noexcept {
    const double tf = std::clamp(static_cast<double>(std::max(1, threads)) /
                                 static_cast<double>(std::max(1, max_threads)), 0.1, 1.0);
    const double df = std::clamp(static_cast<double>(duty_pct) / 100.0, 0.30, 1.0);
    const double dyn = 0.80 * std::pow(tf, 1.35) * std::pow(df, 1.25);
    const double sta = 0.20 * (0.50 + 0.50 * df);
    return std::max(0.10, dyn + sta);
}

// Selects the optimal Efficiency Knee point from a measured bandwidth sweep.
// If `measured_peak_w > 0.1`, computes true GB/s/W using `measured_peak_w * est_rel_power`;
// otherwise uses normalized GB/s per relative power unit (`gbs / est_rel_power`).
inline EfficiencyKneeResult select_efficiency_knee(std::vector<EfficiencyPoint> points,
                                                   double temp_c,
                                                   double measured_peak_w = -1.0) {
    EfficiencyKneeResult res;
    if (points.empty()) return res;

    int max_t = 1;
    double peak_gbs = 0.0;
    for (const auto & p : points) {
        if (p.threads > max_t) max_t = p.threads;
        if (p.gbs > peak_gbs) peak_gbs = p.gbs;
    }

    const double base_w = (measured_peak_w > 0.1) ? measured_peak_w : 1.0;
    for (auto & p : points) {
        if (p.est_rel_power <= 0.0) {
            p.est_rel_power = estimate_relative_power(p.threads, max_t, p.duty_pct);
        }
        const double eff_w = std::max(0.05, base_w * p.est_rel_power);
        p.gbs_per_w = p.gbs / eff_w;
    }

    // Best efficiency point keeping at least 60% of peak memory bandwidth
    size_t best_idx = 0;
    double best_eff = -1.0;
    for (size_t i = 0; i < points.size(); ++i) {
        if (peak_gbs > 0.0 && points[i].gbs < 0.60 * peak_gbs) continue;
        if (points[i].gbs_per_w > best_eff) {
            best_eff = points[i].gbs_per_w;
            best_idx = i;
        }
    }

    // Compare against the highest-duty (100%) baseline point
    double max_eff = points.front().gbs_per_w;
    for (const auto & p : points) {
        if (p.duty_pct >= 100 && p.threads == max_t) {
            max_eff = p.gbs_per_w;
            break;
        }
    }

    const auto & knee = points[best_idx];
    res.knee_threads = knee.threads;
    res.knee_duty_pct = knee.duty_pct;
    res.curve = std::move(points);

    const double gain = (max_eff > 1e-9) ? (knee.gbs_per_w / max_eff) : 1.0;
#if defined(__x86_64__) || defined(__i386__)
    if (temp_c >= 88.0) {
        res.recommend_power_mode = "eco";
    } else if (temp_c >= 78.0) {
        res.recommend_power_mode = "sweetspot";
    } else if (knee.duty_pct < 100 && gain >= 1.06) {
        res.recommend_power_mode = "sweetspot";
    } else {
        res.recommend_power_mode = "max";
    }
#else
    if (temp_c >= 65.0) {
        res.recommend_power_mode = "eco";
    } else if (knee.duty_pct <= 75 && gain >= 1.15) {
        res.recommend_power_mode = "eco";
    } else if (knee.duty_pct < 100 && gain >= 1.06) {
        res.recommend_power_mode = "sweetspot";
    } else if (temp_c >= 52.0) {
        res.recommend_power_mode = "sweetspot";
    } else {
        res.recommend_power_mode = "max";
    }
#endif
    return res;
}

inline double read_board_skin_temp_c() {
#if defined(__linux__)
    static std::string cached_path;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        int best_prio = 99;
        if (DIR * d = ::opendir("/sys/class/thermal")) {
            struct dirent * ent = nullptr;
            while ((ent = ::readdir(d)) != nullptr) {
                if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
                const std::string base = std::string("/sys/class/thermal/") + ent->d_name;
                const std::string t = telemetry_lower(read_first_line_file(base + "/type"));
                if (t.empty()) continue;
                int prio = 99;
                if (t.find("xo-therm") != std::string::npos || t == "xo_therm") prio = 1;
                else if (t.find("quiet-therm") != std::string::npos || t.find("quiet_therm") != std::string::npos) prio = 2;
                else if (t.find("skin") != std::string::npos || t.find("virtual-thermal") != std::string::npos) prio = 3;
                else if (t.find("board") != std::string::npos || t.find("chassis") != std::string::npos) prio = 4;
                if (prio < best_prio) {
                    long raw = 0;
                    if (read_long_file(base + "/temp", raw) && raw > 0) {
                        const double c = (raw > 1000L) ? (raw / 1000.0) : static_cast<double>(raw);
                        if (c >= 15.0 && c <= 80.0) {
                            best_prio = prio;
                            cached_path = base + "/temp";
                        }
                    }
                }
            }
            ::closedir(d);
        }
    });
    if (cached_path.empty()) return -1.0;
    long raw = 0;
    if (!read_long_file(cached_path, raw) || raw <= 0) return -1.0;
    const double c = (raw > 1000L) ? (raw / 1000.0) : static_cast<double>(raw);
    return (c >= 15.0 && c <= 85.0) ? c : -1.0;
#else
    return -1.0;
#endif
}

inline double read_battery_temp_fast_c() {
#if defined(__linux__)
    static std::string cached_path;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        if (DIR * d = ::opendir("/sys/class/power_supply")) {
            struct dirent * ent = nullptr;
            while ((ent = ::readdir(d)) != nullptr) {
                const std::string name(ent->d_name);
                const std::string low = telemetry_lower(name);
                if (!(name.rfind("BAT", 0) == 0 || low == "battery")) continue;
                const std::string p = "/sys/class/power_supply/" + name + "/temp";
                long raw = 0;
                if (read_long_file(p, raw) && raw > 0) {
                    cached_path = p;
                    break;
                }
            }
            ::closedir(d);
        }
        if (cached_path.empty()) {
            if (DIR * d = ::opendir("/sys/class/thermal")) {
                struct dirent * ent = nullptr;
                while ((ent = ::readdir(d)) != nullptr) {
                    if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
                    const std::string base = std::string("/sys/class/thermal/") + ent->d_name;
                    const std::string t = telemetry_lower(read_first_line_file(base + "/type"));
                    if (t == "battery" || t == "batt_therm" || t == "batt-therm") {
                        long raw = 0;
                        if (read_long_file(base + "/temp", raw) && raw > 0) {
                            cached_path = base + "/temp";
                            break;
                        }
                    }
                }
                ::closedir(d);
            }
        }
    });
    if (cached_path.empty()) return -1.0;
    long raw = 0;
    if (!read_long_file(cached_path, raw) || raw <= 0) return -1.0;
    const double c = (raw > 2000L) ? (raw / 1000.0)
                   : (raw > 150L ? (raw / 10.0) : static_cast<double>(raw));
    return (c >= 0.0 && c <= 90.0) ? c : -1.0;
#else
    return -1.0;
#endif
}

inline double read_prime_freq_ratio() {
#if defined(__linux__)
    static std::string cached_cap_path;
    static long cached_hw_max_khz = 0;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        long best_hw = 0;
        std::string best_path;
        for (int i = 0; i < 64; ++i) {
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/";
            long fhw = 0, fcap = 0;
            if (!read_long_file(base + "cpuinfo_max_freq", fhw) || fhw <= 0) {
                if (i > 0) break;
                continue;
            }
            if (!read_long_file(base + "scaling_max_freq", fcap) || fcap <= 0) continue;
            if (fhw >= best_hw) {
                best_hw = fhw;
                best_path = base + "scaling_max_freq";
            }
        }
        cached_hw_max_khz = best_hw;
        cached_cap_path = std::move(best_path);
    });
    if (cached_cap_path.empty() || cached_hw_max_khz <= 0) return -1.0;
    long cur_cap = 0;
    if (!read_long_file(cached_cap_path, cur_cap) || cur_cap <= 0) return -1.0;
    return std::clamp(static_cast<double>(cur_cap) / static_cast<double>(cached_hw_max_khz), 0.20, 1.0);
#else
    return -1.0;
#endif
}

// ============================================================================
// Laptop Hardware Detection, CPU EPP Telemetry & Zero-Root Frequency/Turbo Guard
// ============================================================================

inline bool detect_is_laptop() noexcept {
    // Allow explicit override for testing or power users: QUANTA_LAPTOP_GUARD=1|0
    const char * env = std::getenv("QUANTA_LAPTOP_GUARD");
    if (env && env[0] != '\0') {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
            return false;
        }
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) {
            return true;
        }
    }
#if defined(__ANDROID__)
    return false;
#elif defined(__linux__)
    static bool cached = false;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        // 1) Presence of a laptop battery in /sys/class/power_supply/BAT*
        if (DIR * d = ::opendir("/sys/class/power_supply")) {
            struct dirent * ent = nullptr;
            while ((ent = ::readdir(d)) != nullptr) {
                if (std::strncmp(ent->d_name, "BAT", 3) == 0) {
                    cached = true;
                    break;
                }
            }
            ::closedir(d);
        }
        if (cached) return;
        // 2) Fallback: SMBIOS / DMI chassis type (8=Portable, 9=Laptop, 10=Notebook, 11=Hand Held,
        //    14=Sub Notebook, 30=Tablet, 31=Convertible, 32=Detachable)
        long chassis = 0;
        if (read_long_file("/sys/class/dmi/id/chassis_type", chassis)) {
            if (chassis == 8 || chassis == 9 || chassis == 10 || chassis == 11 ||
                chassis == 14 || chassis == 30 || chassis == 31 || chassis == 32) {
                cached = true;
            }
        }
    });
    return cached;
#elif defined(__APPLE__) && !TARGET_OS_IPHONE
    static bool cached = false;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        char buf[128] = {};
        size_t sz = sizeof(buf) - 1;
        if (::sysctlbyname("hw.model", buf, &sz, nullptr, 0) == 0) {
            const std::string low = telemetry_lower(buf);
            cached = (low.find("macbook") != std::string::npos);
        }
    });
    return cached;
#else
    return false;
#endif
}

inline bool detect_is_tarkhos_thermd() noexcept {
#if defined(__linux__) && !defined(__ANDROID__) && defined(__aarch64__)
    return !read_first_line_file("/run/tarkhos/thermal_status.json").empty();
#else
    return false;
#endif
}

inline bool detect_is_sbc_arm64() noexcept {
    const char * env = std::getenv("QUANTA_SBC_GUARD");
    if (env && env[0] != '\0') {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) return false;
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) return true;
    }
#if defined(__linux__) && !defined(__ANDROID__) && defined(__aarch64__)
    static bool cached = false;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        const std::string dt = telemetry_lower(read_first_line_file("/proc/device-tree/model"));
        if (dt.find("raspberry pi") != std::string::npos ||
            dt.find("orange pi") != std::string::npos ||
            dt.find("rock") != std::string::npos ||
            dt.find("jetson") != std::string::npos ||
            dt.find("radxa") != std::string::npos ||
            dt.find("banana pi") != std::string::npos) {
            cached = true;
        }
    });
    return cached;
#else
    return false;
#endif
}

inline std::string read_cpu_epp() {
#if defined(__linux__) && !defined(__ANDROID__)
    std::string epp = read_first_line_file("/sys/devices/system/cpu/cpufreq/policy0/energy_performance_preference");
    if (!epp.empty()) return epp;
    return read_first_line_file("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference");
#else
    return "";
#endif
}

// Zero-root RAII Laptop Frequency / EPP / Power-Profile Guard (Linux x86_64/ARM64):
// Curbs wasteful PL2 Turbo spikes (e.g. 4.4 GHz at 30W on a 15W ultrabook during memory-bound decode)
// via:
//   1) Writable intel_pstate/max_perf_pct (optional udev rule -> exact hardware frequency ceiling), OR
//   2) Writable cpufreq energy_performance_preference (balance_power / power), OR
//   3) Zero-root `powerprofilesctl` (Omarchy / Arch / Fedora / Ubuntu DBus power-profiles-daemon).
// Always restores the exact original OS setting cleanly on restore() / destruction.
class LaptopFreqGuard {
public:
    LaptopFreqGuard() = default;
    ~LaptopFreqGuard() { restore(); }
    LaptopFreqGuard(const LaptopFreqGuard &) = delete;
    LaptopFreqGuard & operator=(const LaptopFreqGuard &) = delete;

    bool engaged() const noexcept { return engaged_; }
    const std::string & active_backend() const noexcept { return backend_; }

    // Engage once when laptop enters sustained decode heat (or immediately in Eco mode).
    // target_eco=true -> aggressive cool/silent ("power" / "power-saver" / 68% max_perf_pct);
    // target_eco=false -> balanced bandwidth-knee ("balance_power" / "balanced" / 78% max_perf_pct).
    void engage(bool target_eco) {
        if (engaged_ && engaged_eco_ == target_eco) return;
        const char * env_off = std::getenv("QUANTA_LAPTOP_FREQ_GUARD");
        if (env_off && (std::strcmp(env_off, "0") == 0 || std::strcmp(env_off, "off") == 0)) return;
#if defined(__linux__) && !defined(__ANDROID__)
        // 1) Optional sysfs intel_pstate/max_perf_pct (if writable via udev rule)
        constexpr const char * kMaxPerf = "/sys/devices/system/cpu/intel_pstate/max_perf_pct";
        if (::access(kMaxPerf, W_OK) == 0) {
            if (!engaged_) saved_val_ = read_first_line_file(kMaxPerf);
            const char * want = target_eco ? "68" : "78";
            if (!saved_val_.empty() && write_text_file_quiet(kMaxPerf, want)) {
                engaged_ = true;
                engaged_eco_ = target_eco;
                backend_ = "intel_pstate";
                return;
            }
        }
        // 2) Optional sysfs cpufreq EPP (policy0..N)
        constexpr const char * kEpp0 = "/sys/devices/system/cpu/cpufreq/policy0/energy_performance_preference";
        if (::access(kEpp0, W_OK) == 0) {
            if (!engaged_) saved_val_ = read_first_line_file(kEpp0);
            const char * want = target_eco ? "power" : "balance_power";
            if (!saved_val_.empty() && write_all_epp(want)) {
                engaged_ = true;
                engaged_eco_ = target_eco;
                backend_ = "cpufreq_epp";
                return;
            }
        }
        // 3) Zero-root Linux DBus power-profiles-daemon (`powerprofilesctl`)
        if (has_powerprofilesctl()) {
            if (!engaged_) saved_val_ = run_cmd_first_line("powerprofilesctl get 2>/dev/null");
            const std::string orig = telemetry_lower(saved_val_);
            const std::string want = target_eco ? "power-saver" : "balanced";
            // Only switch if it genuinely steps down power (never upgrade power-saver -> balanced!)
            const bool should_switch =
                (want == "power-saver" && (orig == "performance" || orig == "balanced")) ||
                (want == "balanced" && orig == "performance");
            if (should_switch) {
                const std::string cmd = "powerprofilesctl set " + want + " >/dev/null 2>&1";
                if (std::system(cmd.c_str()) == 0) {
                    engaged_ = true;
                    engaged_eco_ = target_eco;
                    backend_ = "powerprofilesctl";
                }
            }
        }
#else
        (void)target_eco;
#endif
    }

    void restore() noexcept {
        if (!engaged_) return;
#if defined(__linux__) && !defined(__ANDROID__)
        try {
            if (backend_ == "intel_pstate" && !saved_val_.empty()) {
                write_text_file_quiet("/sys/devices/system/cpu/intel_pstate/max_perf_pct", saved_val_.c_str());
            } else if (backend_ == "cpufreq_epp" && !saved_val_.empty()) {
                write_all_epp(saved_val_.c_str());
            } else if (backend_ == "powerprofilesctl" && !saved_val_.empty()) {
                const std::string safe = telemetry_lower(saved_val_);
                if (safe == "performance" || safe == "balanced" || safe == "power-saver") {
                    const std::string cmd = "powerprofilesctl set " + safe + " >/dev/null 2>&1";
                    const int rc = std::system(cmd.c_str());
                    (void)rc;
                }
            }
        } catch (...) {}
#endif
        engaged_ = false;
        engaged_eco_ = false;
        backend_.clear();
        saved_val_.clear();
    }

private:
#if defined(__linux__) && !defined(__ANDROID__)
    static bool has_powerprofilesctl() noexcept {
        static bool cached = false;
        static std::once_flag once;
        std::call_once(once, []() {
            cached = (::access("/usr/bin/powerprofilesctl", X_OK) == 0) ||
                     (::access("/usr/local/bin/powerprofilesctl", X_OK) == 0);
        });
        return cached;
    }

    static bool write_text_file_quiet(const char * path, const char * val) {
        std::ofstream f(path);
        if (!f) return false;
        f << val << "\n";
        return f.good();
    }

    static bool write_all_epp(const char * val) {
        bool any = false;
        for (int i = 0; i < 64; ++i) {
            const std::string p = "/sys/devices/system/cpu/cpufreq/policy" + std::to_string(i) +
                                  "/energy_performance_preference";
            if (::access(p.c_str(), W_OK) != 0) {
                if (i > 0) break;
                continue;
            }
            if (write_text_file_quiet(p.c_str(), val)) any = true;
        }
        return any;
    }

    static std::string run_cmd_first_line(const char * cmd) {
        FILE * fp = ::popen(cmd, "r");
        if (!fp) return "";
        char buf[128] = {};
        std::string out;
        if (std::fgets(buf, sizeof(buf), fp)) out = buf;
        ::pclose(fp);
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
        return out;
    }
#endif

    bool engaged_ = false;
    bool engaged_eco_ = false;
    std::string backend_;
    std::string saved_val_;
};

// ============================================================================
// First-Principles Inter-Step Micro-Pacing & Thermal Throttle Governor
// Zero overhead when cool (100% full speed, 0 ms sleep!); smooth C-state
// breathers activate ONLY during active OEM clock clamping, chassis/battery heat,
// or sustained laptop thermal load (with automatic thread-knee + EPP guard).
// ============================================================================

class PowerGovernor {
public:
    using Clock = std::chrono::steady_clock;

    PowerGovernor(int duty_pct = 100, float thermal_cap_c = 0.0f, ThreadPool * pool = nullptr,
                  int adaptive_mode = -1, const std::string & power_mode = "")
        : pool_(pool) {
        const int mode = (adaptive_mode >= 0) ? adaptive_mode : default_adaptive_mode(power_mode);
        configure(duty_pct, thermal_cap_c, mode);
        if (pool_) orig_pool_threads_ = pool_->n_threads();
    }

    ~PowerGovernor() {
        print_summary_if_active();
        restore_resources();
    }

    PowerGovernor(const PowerGovernor &) = delete;
    PowerGovernor & operator=(const PowerGovernor &) = delete;

    // adaptive_mode values:
    //   0 = off
    //   1 = mobile sweetspot/eco (3-signal prime-freq + skin + battery)
    //   2 = mobile max (unthrottled until battery >= 41.0 C)
    //   3 = laptop eco (soft 70 C / 68 C batt, aggressive cool & quiet + EPP guard)
    //   4 = laptop sweetspot (soft 80 C / 76 C batt, knee-aware breathers + 1-core shed + EPP)
    //   5 = laptop max (100% burst through Intel/AMD PL2 up to 96 C soft / 99 C hard safety ceiling)
    //   6 = ARM64 SBC / Raspberry Pi 5 eco (soft 68 C, hard 74 C, quiet PWM fan)
    //   7 = ARM64 SBC / Raspberry Pi 5 balanced (soft 75.5 C, hard 79.0 C, stays under 80 C firmware cliff)
    //   8 = ARM64 SBC / Raspberry Pi 5 max (100% burst until 77.5 C safety ceiling to prevent 80 C 2.4->1.5 GHz drop!)
    static int default_adaptive_mode(const std::string & power_mode = "") noexcept {
        const char * env_off = std::getenv("QUANTA_THERMAL_ADAPTIVE");
        if (env_off && (std::strcmp(env_off, "0") == 0 || std::strcmp(env_off, "off") == 0)) return 0;

        std::string pm = telemetry_lower(power_mode);
        if (pm.empty()) {
            const char * prof = std::getenv("QUANTA_POWER_PROFILE");
            if (prof) pm = telemetry_lower(prof);
        }
#if defined(__ANDROID__)
        if (pm == "max") return 2; // Max: 100% unthrottled until emergency battery >= 41.0 C
        return 1; // SweetSpot / Eco: full burst when cool, C-state micro-breathers only on heat/OEM clamp
#else
        if (detect_is_laptop()) {
            if (pm == "eco") return 3;
            if (pm == "max") return 5;
            return 4; // Laptop SweetSpot / Balanced default (zero-opt-in!)
        }
        if (detect_is_sbc_arm64()) {
            if (pm == "eco") return 6;
            if (pm == "max" || detect_is_tarkhos_thermd()) return 8;
            return 7; // Raspberry Pi 5 / ARM64 SBC Auto-Cooling default (zero-opt-in!)
        }
        if (env_off && (std::strcmp(env_off, "1") == 0 || std::strcmp(env_off, "on") == 0)) return 1;
        return 0;
#endif
    }

    void configure(int duty_pct, float thermal_cap_c, int adaptive_mode = 0) noexcept {
        duty_pct_ = std::clamp(duty_pct, 30, 100);
        thermal_cap_c_ = (thermal_cap_c > 0.0f) ? thermal_cap_c : 0.0f;
        adaptive_mode_ = std::clamp(adaptive_mode, 0, 8);
        enabled_ = (duty_pct_ < 100) || (thermal_cap_c_ > 0.0f) || (adaptive_mode_ > 0);
        last_effective_duty_pct_ = duty_pct_;
    }

    void set_pool(ThreadPool * pool) noexcept {
        pool_ = pool;
        if (pool_) orig_pool_threads_ = pool_->n_threads();
    }

    bool enabled() const noexcept { return enabled_; }
    bool is_laptop_mode() const noexcept { return adaptive_mode_ >= 3 && adaptive_mode_ <= 5; }
    bool is_sbc_mode() const noexcept { return adaptive_mode_ >= 6 && adaptive_mode_ <= 8; }
    bool freq_guard_engaged() const noexcept { return freq_guard_.engaged(); }
    bool threads_shed() const noexcept { return threads_shed_; }
    int duty_pct() const noexcept { return duty_pct_; }
    float thermal_cap_c() const noexcept { return thermal_cap_c_; }
    int adaptive_mode() const noexcept { return adaptive_mode_; }
    int last_effective_duty_pct() const noexcept { return last_effective_duty_pct_; }
    double last_temp_c() const noexcept { return last_temp_c_; }
    double last_skin_temp_c() const noexcept { return last_skin_temp_c_; }
    double last_batt_temp_c() const noexcept { return last_batt_temp_c_; }
    double last_prime_ratio() const noexcept { return last_prime_ratio_; }
    int64_t total_sleep_us() const noexcept { return total_sleep_us_; }
    int thermal_throttle_events() const noexcept { return thermal_throttle_events_; }
    int thread_shed_events() const noexcept { return thread_shed_events_; }
    double max_temp_c() const noexcept { return max_temp_c_; }

    void print_summary_if_active() const noexcept {
        if (!enabled_) return;
        if (total_sleep_us_ <= 0 && thread_shed_events_ <= 0 && !(adaptive_mode_ >= 6 && max_temp_c_ > 0.0)) return;
        std::fprintf(stderr,
                     "[tarkh-power] mode=%d max_temp=%.1fC last_temp=%.1fC sleep=%.1fms throttle=%d shed=%d\n",
                     adaptive_mode_, max_temp_c_, last_temp_c_,
                     static_cast<double>(total_sleep_us_) / 1000.0,
                     thermal_throttle_events_, thread_shed_events_);
        std::fflush(stderr);
    }

    // Pure math: exact inter-step sleep duration in microseconds for a target duty cycle.
    //   duty = compute / (compute + sleep)  =>  sleep = compute * (100 - duty) / duty
    static int64_t compute_sleep_us(int64_t compute_us, int effective_duty_pct,
                                    int64_t max_sleep_us = 250000) noexcept {
        const int d = std::clamp(effective_duty_pct, 30, 100);
        if (d >= 100 || compute_us <= 0) return 0;
        const int64_t sleep_us = (compute_us * static_cast<int64_t>(100 - d)) / static_cast<int64_t>(d);
        return std::clamp<int64_t>(sleep_us, 0, max_sleep_us);
    }

    // Pure math: proportional thermal throttle guard when junction temp exceeds thermal_cap_c.
    // Reduces duty cycle smoothly by 8% per degree C above ceiling down to a safe 30% floor.
    static int compute_thermal_duty_pct(int base_duty_pct, double current_temp_c,
                                        float thermal_cap_c) noexcept {
        const int base = std::clamp(base_duty_pct, 30, 100);
        if (thermal_cap_c <= 0.0f || current_temp_c <= 0.0 ||
            current_temp_c <= static_cast<double>(thermal_cap_c)) {
            return base;
        }
        const double excess = current_temp_c - static_cast<double>(thermal_cap_c);
        const int drop = std::max(5, static_cast<int>(std::lround(excess * 8.0)));
        return std::clamp(base - drop, 30, base);
    }

    // Android NDK Thermal API fallback (`libandroid.so`: AThermal_acquireManager /
    // AThermal_getCurrentThermalStatus / AThermal_getThermalHeadroom, API 30+, zero root,
    // works even when OEM SELinux policies block /sys/class/thermal & /sys/class/power_supply!).
    struct AndroidThermalReading {
        int   status   = -1;    // 0=NONE, 1=LIGHT, 2=MODERATE, 3=SEVERE, 4=CRITICAL, 5=EMERGENCY, 6=SHUTDOWN
        float headroom = -1.0f; // [0.0..1.0+] where >= 1.0 indicates imminent OS throttling
    };

    static AndroidThermalReading read_android_thermal_api() noexcept {
        AndroidThermalReading out{};
#if defined(__ANDROID__)
        struct Api {
            using AcquireFn = void * (*)();
            using StatusFn  = int (*)(void *);
            using HeadroomFn = float (*)(void *, int);
            void * mgr = nullptr;
            StatusFn status_fn = nullptr;
            HeadroomFn headroom_fn = nullptr;
            Api() noexcept {
                void * lib = ::dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
                if (!lib) return;
                auto acq = reinterpret_cast<AcquireFn>(::dlsym(lib, "AThermal_acquireManager"));
                status_fn = reinterpret_cast<StatusFn>(::dlsym(lib, "AThermal_getCurrentThermalStatus"));
                headroom_fn = reinterpret_cast<HeadroomFn>(::dlsym(lib, "AThermal_getThermalHeadroom"));
                if (acq && status_fn) {
                    mgr = acq();
                }
            }
        };
        static Api api;
        if (api.mgr && api.status_fn) {
            const int st = api.status_fn(api.mgr);
            if (st >= 0 && st <= 6) out.status = st;
            if (api.headroom_fn) {
                const float hr = api.headroom_fn(api.mgr, 0);
                if (std::isfinite(hr) && hr >= 0.0f && hr <= 4.0f) out.headroom = hr;
            }
        }
#endif
        return out;
    }

    // Pure math: universal 4-signal adaptive smartphone thermal governor (100% vendor-agnostic).
    // Stays at 100% (0 ms sleep!) while cool; inserts smooth C-state breathers ONLY when
    // OEM prime-core clock throttling (<82%), board/skin heat (>=40.5 C), battery heat (>=38.0 C),
    // or Android NDK Thermal API (status >= LIGHT / headroom >= 0.85) triggers.
    static int compute_adaptive_mobile_duty_pct(int base_duty_pct,
                                                int adaptive_mode,
                                                double prime_freq_ratio,
                                                double skin_temp_c,
                                                double batt_temp_c,
                                                int android_thermal_status = -1,
                                                float android_thermal_headroom = -1.0f) noexcept {
        const int base = std::clamp(base_duty_pct, 30, 100);
        if (adaptive_mode <= 0 || adaptive_mode > 2) return base;
        int eff = base;
        if (batt_temp_c >= 41.0) {
            const double ex = batt_temp_c - 41.0;
            eff = std::min(eff, std::clamp(75 - static_cast<int>(std::lround(ex * 8.0)), 50, 75));
        }
        // Emergency OS Thermal API backstop (works even in Max profile when sysfs is SELinux-blocked!)
        if (android_thermal_status >= 4) { // CRITICAL / EMERGENCY / SHUTDOWN
            eff = std::min(eff, 52);
        } else if (android_thermal_status == 3) { // SEVERE
            eff = std::min(eff, (adaptive_mode >= 2) ? 74 : 64);
        }
        if (adaptive_mode >= 2) return eff; // Max profile: full speed until emergency battery >= 41.0 C or SEVERE+

        if (prime_freq_ratio > 0.0 && prime_freq_ratio < 0.82) {
            const int p_duty = (prime_freq_ratio < 0.68) ? 78 : 88;
            eff = std::min(eff, p_duty);
        }
        if (skin_temp_c >= 40.5) {
            const double ex = skin_temp_c - 40.5;
            const int s_duty = std::clamp(95 - static_cast<int>(std::lround(ex * 5.0)), 70, 95);
            eff = std::min(eff, s_duty);
        }
        if (batt_temp_c >= 38.0) {
            const double ex = batt_temp_c - 38.0;
            const int b_duty = std::clamp(92 - static_cast<int>(std::lround(ex * 8.0)), 60, 92);
            eff = std::min(eff, b_duty);
        }
        // Universal Android Thermal API fallback (Pixel / MediaTek / Xiaomi / Nothing / Exynos)
        if (android_thermal_status == 2) { // MODERATE
            eff = std::min(eff, 80);
        } else if (android_thermal_status == 1) { // LIGHT
            eff = std::min(eff, 92);
        }
        if (android_thermal_headroom >= 0.88f) {
            const float ex = android_thermal_headroom - 0.88f;
            const int h_duty = std::clamp(90 - static_cast<int>(std::lround(ex * 120.0f)), 65, 90);
            eff = std::min(eff, h_duty);
        }
        return std::clamp(eff, 30, base);
    }

    // Pure math: Laptop Adaptive Bandwidth-Knee Thermal Governor (laptop_mode: 3=eco, 4=sweetspot, 5=max).
    // Full burst speed when cool (0 ms sleep on short prompts/prefill); smoothly curbs PL2 Turbo heat
    // during sustained memory-bound decode so fans stay quiet (~72-80 C instead of 97-98 C!).
    static int compute_adaptive_laptop_duty_pct(int base_duty_pct,
                                                int adaptive_mode,
                                                double cpu_temp_c,
                                                double batt_watts,
                                                bool on_battery) noexcept {
        const int base = std::clamp(base_duty_pct, 30, 100);
        if (adaptive_mode < 3 || adaptive_mode > 5) return base;

        double soft_c = 80.0;
        double hard_c = 88.0;
        double slope  = 5.0;
        int    floor_d = 55;
        if (adaptive_mode == 3) { // Laptop Eco
            soft_c  = on_battery ? 68.0 : 70.0;
            hard_c  = 80.0;
            slope   = 6.0;
            floor_d = 40;
        } else if (adaptive_mode == 4) { // Laptop SweetSpot / Balanced
            soft_c  = on_battery ? 76.0 : 80.0;
            hard_c  = 88.0;
            slope   = 5.0;
            floor_d = 50;
        } else { // Laptop Max (full burst through normal Intel/AMD 15s PL2 spikes; safety ceiling at 96 C)
            soft_c  = 96.0;
            hard_c  = 99.0;
            slope   = 6.0;
            floor_d = 65;
        }

        int eff = base;
        if (cpu_temp_c > soft_c) {
            const double ex = cpu_temp_c - soft_c;
            const int drop = std::max(4, static_cast<int>(std::lround(ex * slope)));
            eff = std::min(eff, std::clamp(base - drop, floor_d, base));
            if (cpu_temp_c >= hard_c) {
                eff = std::min(eff, std::max(floor_d, (adaptive_mode == 3) ? 45 : 55));
            }
        }
        // On battery in Eco/SweetSpot, gently cap extreme discharge spikes (>20W) to preserve battery & quiet fans
        if (on_battery && batt_watts > 20.0 && adaptive_mode <= 4) {
            const int w_drop = std::min(15, static_cast<int>(std::lround((batt_watts - 20.0) * 1.0)));
            eff = std::min(eff, std::clamp(base - w_drop, floor_d, base));
        }
        return std::clamp(eff, 30, base);
    }

    // Pure math: ARM64 SBC / Raspberry Pi 5 Auto-Cooling Governor (sbc_mode: 6=eco, 7=balanced, 8=max).
    // Prevents slamming into Raspberry Pi 5's 80.0 C firmware throttle cliff (2.4 -> 1.5 GHz, -38% drop!)
    // by staying 100% unthrottled (0 ms sleep) below soft_c and inserting smooth C-state breathers as die
    // approaches 78 C so the active PWM fan holds BCM2712 steady at 2.40 GHz continuously!
    static int compute_adaptive_sbc_duty_pct(int base_duty_pct,
                                             int adaptive_mode,
                                             double cpu_temp_c) noexcept {
        const int base = std::clamp(base_duty_pct, 30, 100);
        if (adaptive_mode < 6 || adaptive_mode > 8 || cpu_temp_c <= 0.0) return base;

        double soft_c = 75.5;
        double hard_c = 79.0;
        double slope  = 8.0;
        int    floor_d = 60;
        if (adaptive_mode == 6) { // SBC Eco (quiet fan)
            soft_c  = 68.0;
            hard_c  = 74.0;
            slope   = 7.0;
            floor_d = 45;
        } else if (adaptive_mode == 8) { // SBC Max (or TarkhOS thermd-coordinated safety backstop)
            const bool has_thermd = detect_is_tarkhos_thermd();
            soft_c  = has_thermd ? 79.3 : 77.5;
            hard_c  = has_thermd ? 80.5 : 79.5;
            slope   = 10.0;
            floor_d = 60;
        }
        int eff = base;
        if (cpu_temp_c > soft_c) {
            const double ex = cpu_temp_c - soft_c;
            const int drop = std::max(4, static_cast<int>(std::lround(ex * slope)));
            eff = std::min(eff, std::clamp(base - drop, floor_d, base));
            if (cpu_temp_c >= hard_c) {
                eff = std::min(eff, std::max(floor_d, (adaptive_mode == 6) ? 45 : 60));
            }
        }
        return std::clamp(eff, 30, base);
    }

    // Fast path: literally ONE predicted-not-taken branch when disabled!
    inline void begin_step() noexcept {
        if (__builtin_expect(!enabled_, 1)) return;
        step_t0_ = Clock::now();
        step_active_ = true;
    }

    inline void end_step() {
        if (__builtin_expect(!enabled_, 1)) return;
        end_step_slow();
    }

    inline void cancel_step() noexcept {
        step_active_ = false;
    }

    // Prefill-chunk thermal pacing hook (zero overhead when disabled or cool!):
    // Invoked between multi-chunk prefill blocks (typically 1-4s each on Pi 5) so
    // sustained 4K-32K prefills never slam BCM2712 into the 80 C firmware throttle cliff.
    void pace_prefill_chunk(int64_t chunk_us) {
        if (__builtin_expect(!enabled_ || chunk_us <= 0, 1)) return;
        const bool is_laptop = (adaptive_mode_ >= 3 && adaptive_mode_ <= 5);
        const bool is_sbc    = (adaptive_mode_ >= 6 && adaptive_mode_ <= 8);
        if (!is_sbc && !is_laptop && thermal_cap_c_ <= 0.0f && duty_pct_ >= 100) return;

        last_temp_c_ = read_cpu_temp_c();
        if (last_temp_c_ > max_temp_c_) max_temp_c_ = last_temp_c_;
        last_temp_poll_ = Clock::now();
        has_temp_poll_ = true;
        steps_since_temp_ = 0;

        int eff_duty = duty_pct_;
        if (thermal_cap_c_ > 0.0f) {
            const int th_duty = compute_thermal_duty_pct(duty_pct_, last_temp_c_, thermal_cap_c_);
            if (th_duty < eff_duty) { eff_duty = th_duty; ++thermal_throttle_events_; }
        }
        if (is_sbc) {
            const int sbc_duty = compute_adaptive_sbc_duty_pct(duty_pct_, adaptive_mode_, last_temp_c_);
            if (sbc_duty < eff_duty) { eff_duty = sbc_duty; ++thermal_throttle_events_; }
            const double soft_c = (adaptive_mode_ == 6) ? 68.0 : ((adaptive_mode_ == 7) ? 75.5 : 77.5);
            if (eff_duty <= 65 && pool_ && orig_pool_threads_ >= 4) {
                if (++hot_polls_ >= 2 && !threads_shed_) {
                    pool_->set_active_threads(std::max(3, orig_pool_threads_ - 1));
                    threads_shed_ = true;
                    ++thread_shed_events_;
                }
            } else if (last_temp_c_ > 0.0 && last_temp_c_ <= soft_c) {
                hot_polls_ = 0;
                if (threads_shed_ && pool_ && orig_pool_threads_ > 0) {
                    pool_->set_active_threads(orig_pool_threads_);
                    threads_shed_ = false;
                }
            }
        } else if (is_laptop) {
            const int lap_duty = compute_adaptive_laptop_duty_pct(duty_pct_, adaptive_mode_, last_temp_c_, 0.0, false);
            if (lap_duty < eff_duty) { eff_duty = lap_duty; ++thermal_throttle_events_; }
        }
        last_effective_duty_pct_ = eff_duty;

        const int64_t sleep_us = compute_sleep_us(chunk_us, eff_duty, /*max_sleep_us=*/1500000);
        if (sleep_us > 0) {
            total_sleep_us_ += sleep_us;
            if (pool_) {
                pool_->pause_for_pacing(sleep_us);
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            }
        }
    }

    static void prefill_pace_cb(void * ctx, int64_t chunk_us) {
        if (ctx) static_cast<PowerGovernor *>(ctx)->pace_prefill_chunk(chunk_us);
    }

    void restore_resources() noexcept {
        if (threads_shed_ && pool_ && orig_pool_threads_ > 0) {
            pool_->set_active_threads(orig_pool_threads_);
            threads_shed_ = false;
        }
        freq_guard_.restore();
    }

private:
    void end_step_slow() {
        if (!step_active_) return;
        step_active_ = false;
        const auto now = Clock::now();
        const int64_t dt_us = std::chrono::duration_cast<std::chrono::microseconds>(now - step_t0_).count();

        int eff_duty = duty_pct_;
        const bool need_poll = (!has_temp_poll_) ||
                               ((++steps_since_temp_) >= 8) ||
                               (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_temp_poll_).count() >= 500);
        const bool is_laptop = (adaptive_mode_ >= 3 && adaptive_mode_ <= 5);
        const bool is_sbc    = (adaptive_mode_ >= 6 && adaptive_mode_ <= 8);
        if (thermal_cap_c_ > 0.0f || is_laptop || is_sbc) {
            if (need_poll) {
                last_temp_c_ = read_cpu_temp_c();
                if (last_temp_c_ > max_temp_c_) max_temp_c_ = last_temp_c_;
            }
        }
        if (thermal_cap_c_ > 0.0f) {
            const int th_duty = compute_thermal_duty_pct(duty_pct_, last_temp_c_, thermal_cap_c_);
            if (th_duty < eff_duty) {
                eff_duty = th_duty;
                ++thermal_throttle_events_;
            }
        }
        if (adaptive_mode_ >= 1 && adaptive_mode_ <= 2) {
            if (need_poll) {
                last_batt_temp_c_ = read_battery_temp_fast_c();
                if (adaptive_mode_ == 1) {
                    last_skin_temp_c_ = read_board_skin_temp_c();
                    last_prime_ratio_ = read_prime_freq_ratio();
                }
                const auto ath = read_android_thermal_api();
                last_android_thermal_status_ = ath.status;
                last_android_thermal_headroom_ = ath.headroom;
            }
            const int ad_duty = compute_adaptive_mobile_duty_pct(
                duty_pct_, adaptive_mode_, last_prime_ratio_, last_skin_temp_c_, last_batt_temp_c_,
                last_android_thermal_status_, last_android_thermal_headroom_);
            if (ad_duty < eff_duty) {
                eff_duty = ad_duty;
                ++thermal_throttle_events_;
            }
        } else if (is_laptop) {
            if (need_poll) {
                const BatteryTelemetry bt = read_battery_telemetry();
                last_on_battery_ = (bt.pct >= 0 && bt.is_charging == 0);
                last_batt_watts_ = bt.watts;
                if (bt.temp_c > 0.0) last_batt_temp_c_ = bt.temp_c;
            }
            const int lap_duty = compute_adaptive_laptop_duty_pct(
                duty_pct_, adaptive_mode_, last_temp_c_, last_batt_watts_, last_on_battery_);
            if (lap_duty < eff_duty) {
                eff_duty = lap_duty;
                ++thermal_throttle_events_;
            }
            if (need_poll) {
                // Level 2/3 zero-root frequency / EPP guard on laptop Eco or thermal knee
                if (adaptive_mode_ == 3 || eff_duty < duty_pct_) {
                    freq_guard_.engage(adaptive_mode_ == 3);
                }
                // Level 1 dynamic thread-knee shedding: drop 1 core when sustained heat persists in Eco/Balanced,
                // keeping memory bus saturated while 1 core parks cleanly in C6!
                // Never shed cores in Laptop Max (mode 5) so brief Intel/AMD PL2 bursts run unthrottled.
                const double soft_c = (adaptive_mode_ == 3) ? 70.0 : ((adaptive_mode_ == 4) ? 80.0 : 96.0);
                if (adaptive_mode_ != 5 && eff_duty <= 78 && pool_ && orig_pool_threads_ >= 4) {
                    if (++hot_polls_ >= 2 && !threads_shed_) {
                        pool_->set_active_threads(std::max(2, orig_pool_threads_ - 1));
                        threads_shed_ = true;
                        ++thread_shed_events_;
                    }
                } else if (last_temp_c_ > 0.0 && last_temp_c_ <= soft_c - 6.0) {
                    hot_polls_ = 0;
                    if (threads_shed_ && pool_ && orig_pool_threads_ > 0) {
                        pool_->set_active_threads(orig_pool_threads_);
                        threads_shed_ = false;
                    }
                }
            }
        } else if (is_sbc) {
            const int sbc_duty = compute_adaptive_sbc_duty_pct(duty_pct_, adaptive_mode_, last_temp_c_);
            if (sbc_duty < eff_duty) {
                eff_duty = sbc_duty;
                ++thermal_throttle_events_;
            }
            if (need_poll) {
                // On 4-core Pi 5, keep all 4 cores active for crisp decode below emergency heat;
                // shed 4 -> 3 cores ONLY under sustained >=78.5 C emergency (eff_duty <= 65),
                // and restore 4/4 cores promptly as soon as die cools back to <= soft_c.
                const double soft_c = (adaptive_mode_ == 6) ? 68.0 : ((adaptive_mode_ == 7) ? 75.5 : 77.5);
                if (eff_duty <= 65 && pool_ && orig_pool_threads_ >= 4) {
                    if (++hot_polls_ >= 2 && !threads_shed_) {
                        pool_->set_active_threads(std::max(3, orig_pool_threads_ - 1));
                        threads_shed_ = true;
                        ++thread_shed_events_;
                    }
                } else if (last_temp_c_ > 0.0 && last_temp_c_ <= soft_c) {
                    hot_polls_ = 0;
                    if (threads_shed_ && pool_ && orig_pool_threads_ > 0) {
                        pool_->set_active_threads(orig_pool_threads_);
                        threads_shed_ = false;
                    }
                }
            }
        }
        if (need_poll && (thermal_cap_c_ > 0.0f || adaptive_mode_ > 0)) {
            last_temp_poll_ = now;
            has_temp_poll_ = true;
            steps_since_temp_ = 0;
        }
        last_effective_duty_pct_ = eff_duty;

        const int64_t sleep_us = compute_sleep_us(dt_us, eff_duty);
        if (sleep_us > 0) {
            total_sleep_us_ += sleep_us;
            if (pool_) {
                pool_->pause_for_pacing(sleep_us);
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            }
        }
    }

    ThreadPool * pool_ = nullptr;
    int orig_pool_threads_ = 0;
    bool threads_shed_ = false;
    int hot_polls_ = 0;
    int duty_pct_ = 100;
    float thermal_cap_c_ = 0.0f;
    int adaptive_mode_ = 0;
    bool enabled_ = false;
    bool step_active_ = false;
    Clock::time_point step_t0_ {};
    bool has_temp_poll_ = false;
    Clock::time_point last_temp_poll_ {};
    int steps_since_temp_ = 0;
    double last_temp_c_ = -1.0;
    double last_skin_temp_c_ = -1.0;
    double last_batt_temp_c_ = -1.0;
    double last_prime_ratio_ = -1.0;
    int last_android_thermal_status_ = -1;
    float last_android_thermal_headroom_ = -1.0f;
    double last_batt_watts_ = -1.0;
    bool last_on_battery_ = false;
    int last_effective_duty_pct_ = 100;
    int64_t total_sleep_us_ = 0;
    int thermal_throttle_events_ = 0;
    int thread_shed_events_ = 0;
    double max_temp_c_ = -1.0;
    LaptopFreqGuard freq_guard_;
};

struct ScopedPowerPace {
    PowerGovernor & gov;
    explicit ScopedPowerPace(PowerGovernor & g) noexcept : gov(g) { gov.begin_step(); }
    ~ScopedPowerPace() { gov.end_step(); }
};

// ============================================================================
// Anti-Crash Per-Model Exact KV Memory Model & Hard RAM Context Ceiling
// ============================================================================

struct KvRamBudgetInput {
    uint64_t total_ram_bytes = 0;
    uint64_t active_weights_bytes = 0;
    uint64_t workspace_bytes = 256ULL * 1024ULL * 1024ULL;
    uint64_t kv_bytes_per_token = 0;
    int model_max_ctx = 131072;
    int min_ctx = 2048;
    bool is_android = false;
    // Live MemAvailable for file-backed mmap MoE models where cold tail experts are OS-evictable:
    // when > 0, allows KV RAM up to max(total-based budget, max(128 MiB, 35% of live MemAvailable)).
    uint64_t evictable_mmap_avail_bytes = 0;
};

// Estimate non-evictable resident weight RAM for file-backed .tarkh MoE architectures
// (dense backbone + attention/DeltaNet + hot Zipf working set ~= 45% of mmap file size).
inline uint64_t estimate_tarkh_moe_resident_weights(uint64_t weights_bytes) noexcept {
    return std::min<uint64_t>(weights_bytes, (weights_bytes * 45ULL) / 100ULL);
}

// Honors env TARKH_CTX_GUARD=0 (or false/off/no) to disable automatic --ctx clamping for benchmarking/testing.
inline bool tarkh_ctx_guard_enabled() noexcept {
    const char * env = std::getenv("TARKH_CTX_GUARD");
    if (!env || env[0] == '\0') return true;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0 ||
        std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0 ||
        std::strcmp(env, "no") == 0 || std::strcmp(env, "NO") == 0) {
        return false;
    }
    return true;
}

struct KvRamBudgetResult {
    uint64_t os_reserve_bytes = 0;
    uint64_t avail_kv_ram_bytes = 0;
    uint64_t kv_bytes_per_token = 0;
    int max_safe_ram_ctx = 2048;
    double kv_ram_mb_at_max = 0.0;
};

struct KvTelemetryInfo {
    int max_safe_ram_ctx = 0;
    uint64_t kv_bytes_per_tok = 0;
    double kv_ram_mb = 0.0;
    bool kv_spill_enabled = false;
    std::string kv_spill_dir;
    int kv_hot_tokens = 0;
};

// Exact per-token KV cache footprint across full-attention layers.
// BlockQ8_0 = 34 B / 32 elems; BlockQ4_0 = 18 B / 32 elems; FP16 = 2 B / elem.
inline uint64_t compute_kv_bytes_per_token(int n_full_attn_layers,
                                           int n_head_kv,
                                           int head_dim,
                                           bool kv_k8v4,
                                           bool is_fp16 = false,
                                           int qsa_extra_bytes_per_layer = 0) noexcept {
    if (n_full_attn_layers <= 0 || n_head_kv <= 0 || head_dim <= 0) return 0;
    const uint64_t L = static_cast<uint64_t>(n_full_attn_layers);
    const uint64_t Hkv = static_cast<uint64_t>(n_head_kv);
    const uint64_t D = static_cast<uint64_t>(head_dim);
    uint64_t base = 0;
    if (is_fp16) {
        // K + V in FP16 (2 bytes per element each)
        base = L * 2ULL * Hkv * D * 2ULL;
    } else {
        const uint64_t n_blk = std::max<uint64_t>(1ULL, D / 32ULL);
        const uint64_t k_blk_bytes = 34ULL; // sizeof(BlockQ8_0)
        const uint64_t v_blk_bytes = kv_k8v4 ? 18ULL : 34ULL; // BlockQ4_0 vs BlockQ8_0
        base = L * Hkv * n_blk * (k_blk_bytes + v_blk_bytes);
    }
    const uint64_t extra = (qsa_extra_bytes_per_layer > 0)
        ? (L * static_cast<uint64_t>(qsa_extra_bytes_per_layer))
        : 0ULL;
    return base + extra;
}

// Fixed-size sliding-window KV footprint for hybrid SWA architectures (e.g. Inkling-2-Mini).
// PagedKvStore allocates SWA layers in Q8_0 K + Q8_0 V (68 B per 32 elems) capped at n_swa tokens.
inline uint64_t compute_inkling_fixed_swa_kv_bytes(int n_swa_layers,
                                                   int n_swa,
                                                   int n_head_kv,
                                                   int head_dim) noexcept {
    if (n_swa_layers <= 0 || n_swa <= 0 || n_head_kv <= 0 || head_dim <= 0) return 0;
    const uint64_t n_blk = std::max<uint64_t>(1ULL, static_cast<uint64_t>(head_dim) / 32ULL);
    return static_cast<uint64_t>(n_swa_layers) * static_cast<uint64_t>(n_swa) *
           static_cast<uint64_t>(n_head_kv) * n_blk * 68ULL;
}

// Floor token count to a clean 1024-token boundary (exact multiple of PagedKvStore 512-tok pages
// and includes all power-of-2 context sizes >= 1024 without wasting up to 49% of safe RAM).
inline int floor_pow2_or_1024(uint64_t raw_tokens) noexcept {
    if (raw_tokens < 1024ULL) return 0;
    const uint64_t floored = (raw_tokens / 1024ULL) * 1024ULL;
    constexpr uint64_t kMaxInt = static_cast<uint64_t>(std::numeric_limits<int>::max());
    return static_cast<int>(std::min<uint64_t>(floored, kMaxInt));
}

// Deterministic anti-crash RAM ceiling calculator:
//   Android:       os_reserve = max(2.2 GiB, 25% of total RAM)  [LMKD guard]
//   Linux/Desktop: os_reserve = max(1.5 GiB, 15% of total RAM)
//   avail_kv_ram = max(128 MiB, total_ram - os_reserve - active_weights - workspace)
//   max_safe_ram_ctx = clamp(floor_pow2_or_1024(avail_kv_ram / kv_bytes_per_token), min_ctx, model_max_ctx)
inline KvRamBudgetResult compute_max_safe_ram_ctx(const KvRamBudgetInput & in) noexcept {
    KvRamBudgetResult out;
    out.kv_bytes_per_token = in.kv_bytes_per_token;

    const int model_max = std::max(512, in.model_max_ctx);
    const int floor_min = std::min(std::max(512, in.min_ctx), model_max);

    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kMinKvRam = 128ULL * kMiB;
    constexpr uint64_t kAndroidReserveMin = (22ULL * 1024ULL * kMiB) / 10ULL; // 2.2 GiB
    constexpr uint64_t kDesktopReserveMin = 1536ULL * kMiB;                   // 1.5 GiB

    if (in.is_android) {
        out.os_reserve_bytes = std::max<uint64_t>(kAndroidReserveMin, (in.total_ram_bytes * 25ULL) / 100ULL);
    } else {
        out.os_reserve_bytes = std::max<uint64_t>(kDesktopReserveMin, (in.total_ram_bytes * 15ULL) / 100ULL);
    }

    const uint64_t non_kv = out.os_reserve_bytes + in.active_weights_bytes + in.workspace_bytes;
    if (in.total_ram_bytes > non_kv + kMinKvRam) {
        out.avail_kv_ram_bytes = in.total_ram_bytes - non_kv;
    } else {
        out.avail_kv_ram_bytes = kMinKvRam;
    }
    if (in.evictable_mmap_avail_bytes > 0) {
        const uint64_t live_kv_budget = std::max<uint64_t>(kMinKvRam, (in.evictable_mmap_avail_bytes * 35ULL) / 100ULL);
        out.avail_kv_ram_bytes = std::max<uint64_t>(out.avail_kv_ram_bytes, live_kv_budget);
    }

    if (in.kv_bytes_per_token == 0) {
        out.max_safe_ram_ctx = model_max;
        out.kv_ram_mb_at_max = 0.0;
        return out;
    }

    const uint64_t raw_tokens = out.avail_kv_ram_bytes / in.kv_bytes_per_token;
    const int aligned = floor_pow2_or_1024(raw_tokens);
    out.max_safe_ram_ctx = std::clamp(aligned, floor_min, model_max);
    out.kv_ram_mb_at_max =
        (static_cast<double>(out.max_safe_ram_ctx) * static_cast<double>(in.kv_bytes_per_token)) /
        static_cast<double>(kMiB);
    return out;
}

} // namespace qc
