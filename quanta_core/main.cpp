// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#include "win_compat.hpp"
#include "adreno_cl.hpp"
#include "adreno_vk.hpp"
#include "bpe.hpp"
#include "calibrate.hpp"
#include "tarkh_qwen3.hpp"
#include "http_server.hpp"
#include "inkling2.hpp"
#include "minicpm5.hpp"
#include "minicpm5_dspark.hpp"
#include "nanbeige.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_eagle3.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4_vision.hpp"
#include "qwen4exp.hpp"
#include "kv_disk_cache.hpp"
#include "prompt_lookup.hpp"
#include "sam_drafter.hpp"
#include "tarkh_cli.hpp"
#include "tarkh_device_profile.hpp"
#include "tarkh_steer_extract.hpp"
#include "tarkh_telemetry.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <sstream>
#include <string>
#if !defined(_WIN32)
#include <sys/resource.h>
#endif
#include <sys/stat.h>
#if defined(__linux__) && (defined(__aarch64__) || defined(__x86_64__))
#include <ucontext.h>
#endif
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <vector>

static long read_majflt() {
    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_majflt;
}

static bool has_tarkh_magic(const std::string & path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    char magic[8] = {};
    const ssize_t rd = ::pread(fd, magic, 8, 0);
    ::close(fd);
    return rd >= 8 && (std::memcmp(magic, "TARKH001", 8) == 0 ||
                       std::memcmp(magic, "TARKH002", 8) == 0);
}

static std::string resolve_tarkh_model_path(const std::string & path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return "";
    if (S_ISREG(st.st_mode)) {
        return has_tarkh_magic(path) ? path : "";
    }
    if (S_ISDIR(st.st_mode)) {
        const std::string pref_tarkh = path + "/model.tarkh";
        if (has_tarkh_magic(pref_tarkh)) return pref_tarkh;
        DIR * dp = ::opendir(path.c_str());
        if (!dp) return "";
        std::string found_tarkh;
        while (struct dirent * ent = ::readdir(dp)) {
            const std::string name = ent->d_name;
            if (found_tarkh.empty() && name.size() > 6 && name.substr(name.size() - 6) == ".tarkh") {
                const std::string cand = path + "/" + name;
                if (has_tarkh_magic(cand)) found_tarkh = cand;
            }
        }
        ::closedir(dp);
        return found_tarkh;
    }
    return "";
}

static std::string infer_tarkh_quant_label(const qc::tarkh::TarkhFile & f) {
    std::map<std::string, uint64_t> bytes_by_code;
    for (const auto & [name, rec] : f.tensors()) {
        (void)name;
        if (rec.code_str.empty()) continue;
        uint64_t sz = 0;
        for (const auto & [pname, span] : rec.parts) {
            (void)pname;
            sz += static_cast<uint64_t>(span.nbytes);
        }
        bytes_by_code[rec.code_str] += sz;
    }
    std::string prefix = (f.version() >= 2) ? "TARKH v2" : "TARKH v1";
    if (bytes_by_code.empty()) return prefix;
    std::string dom;
    uint64_t best = 0;
    for (const auto & [c, b] : bytes_by_code) {
        if (b > best) { best = b; dom = c; }
    }
    for (char & ch : dom) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    return prefix + " (" + dom + ")";
}

static std::string bench_report_basename(const std::string & path) {
    const size_t pos = path.find_last_of("/\\");
    const std::string base = (pos == std::string::npos) ? path : path.substr(pos + 1);
    if ((base == "model.tarkh" || base == "model.gguf") && pos != std::string::npos && pos > 0) {
        const size_t p2 = path.find_last_of("/\\", pos - 1);
        const std::string parent = (p2 == std::string::npos) ? path.substr(0, pos) : path.substr(p2 + 1, pos - p2 - 1);
        if (!parent.empty() && parent != "." && parent != "..") return parent + "/" + base;
    }
    return base;
}

static const char * bench_report_os() noexcept {
#if defined(__ANDROID__)
    return "android";
#elif defined(__APPLE__)
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    return "ios";
#else
    return "macos";
#endif
#elif defined(__linux__)
    return "linux";
#elif defined(_WIN32)
    return "windows";
#else
    return "unknown";
#endif
}

static const char * bench_report_arch() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__arm__)
    return "arm32";
#elif defined(__riscv)
    return "riscv64";
#else
    return "unknown";
#endif
}

struct BenchThermalProbe {
    bool enabled = false;
    double temp_start_c = -1.0;
    double temp_peak_c = -1.0;
    double temp_end_c = -1.0;
    std::vector<int> freqs_start_mhz;
    std::vector<int> freqs_end_mhz;
    std::vector<int> caps_start_mhz;
    std::vector<int> caps_end_mhz;

    void begin(bool on) {
        enabled = on;
        if (!enabled) return;
        temp_start_c = qc::read_cpu_temp_c();
        temp_peak_c = temp_start_c;
        temp_end_c = temp_start_c;
        qc::read_per_core_freqs_and_caps(freqs_start_mhz, caps_start_mhz);
        freqs_end_mhz = freqs_start_mhz;
        caps_end_mhz = caps_start_mhz;
    }

    void sample() {
        if (!enabled) return;
        const double tc = qc::read_cpu_temp_c();
        if (tc > 0.0 && std::isfinite(tc)) {
            if (temp_start_c <= 0.0) temp_start_c = tc;
            if (tc > temp_peak_c) temp_peak_c = tc;
            temp_end_c = tc;
        }
    }

    void finish() {
        if (!enabled) return;
        sample();
        qc::read_per_core_freqs_and_caps(freqs_end_mhz, caps_end_mhz);
        if (freqs_start_mhz.empty()) freqs_start_mhz = freqs_end_mhz;
        if (caps_start_mhz.empty()) caps_start_mhz = caps_end_mhz;
    }
};

struct TarkhBenchReportV2 {
    std::string gpu_name = "none";
    std::string model_path;
    std::string format = "GGUF";
    std::string compute_mode = "cpu";
    std::string power_mode = "max";
    int threads = 0;
    int ctx = 0;
    int prompt_tokens = 0;
    int decode_tokens = 0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string spec_mode = "none";
    double spec_acc_pct = 0.0;
    double spec_mean_len = -1.0;
    long majflt_decode = 0;
    int kv_used = 0;
    double kv_ram_mib = -1.0;
    double kv_spill_mib = 0.0;
    bool kv_spill_enabled = false;
    double kv_prefix_cache_hit_pct = -1.0;
    bool mflash_enabled = false;
    double mflash_hit_pct = -1.0;
    double expert_pool_mib = -1.0;
    double temp_start_c = -1.0;
    double temp_peak_c = -1.0;
    double temp_end_c = -1.0;
    std::vector<int> cpu_freqs_start_mhz;
    std::vector<int> cpu_freqs_end_mhz;
    std::vector<int> cpu_max_cap_start_mhz;
    std::vector<int> cpu_max_cap_end_mhz;
    bool has_device_profile = false;
    qc::TarkhDeviceProfile dev_profile;

    void apply_device_profile(const qc::TarkhDeviceProfile & p) {
        has_device_profile = true;
        dev_profile = p;
        if ((gpu_name.empty() || gpu_name == "none") && !p.gpu_name.empty()) {
            gpu_name = p.gpu_name;
        }
    }

    void apply_thermal(const BenchThermalProbe & p) {
        temp_start_c = p.temp_start_c;
        temp_peak_c = p.temp_peak_c;
        temp_end_c = p.temp_end_c;
        cpu_freqs_start_mhz = p.freqs_start_mhz;
        cpu_freqs_end_mhz = p.freqs_end_mhz;
        cpu_max_cap_start_mhz = p.caps_start_mhz;
        cpu_max_cap_end_mhz = p.caps_end_mhz;
    }
};

template <typename EngineT>
static void fill_engine_cache_metrics(TarkhBenchReportV2 & rep, const EngineT & eng) {
    if constexpr (requires { eng.pos(); }) {
        rep.kv_used = eng.pos();
    }
    if constexpr (requires { eng.kv_ram_bytes(); }) {
        rep.kv_ram_mib = static_cast<double>(eng.kv_ram_bytes()) / 1048576.0;
    }
    if constexpr (requires { eng.kv_spill_bytes(); }) {
        rep.kv_spill_mib = static_cast<double>(eng.kv_spill_bytes()) / 1048576.0;
    }
    if constexpr (requires { eng.paged_kv_enabled(); }) {
        if (eng.paged_kv_enabled()) rep.kv_spill_enabled = true;
    }
    if constexpr (requires { eng.mflash_kv_enabled(); }) {
        rep.mflash_enabled = eng.mflash_kv_enabled();
        if (rep.mflash_enabled) rep.kv_spill_enabled = true;
    }
    if constexpr (requires { eng.mflash_kv_enabled(); eng.mflash_kv_store().stats(); }) {
        if (eng.mflash_kv_enabled()) {
            const auto st = eng.mflash_kv_store().stats();
            const uint64_t tot = st.hits + st.misses;
            if (tot > 0) {
                rep.mflash_hit_pct = 100.0 * static_cast<double>(st.hits) / static_cast<double>(tot);
            }
        }
    }
    if constexpr (requires { eng.quanta_pool_active(); eng.quanta_pool().pool_bytes(); }) {
        if (eng.quanta_pool_active()) {
            rep.expert_pool_mib = static_cast<double>(eng.quanta_pool().pool_bytes()) / 1048576.0;
        }
    }
    if constexpr (requires { eng.device_profile(); }) {
        rep.apply_device_profile(eng.device_profile());
    }
}

template <typename EngT>
static void bench_wait_for_preload(EngT & eng, bool bench_report, const char * tag, int max_wait_ms = 15000) {
    if (!bench_report) return;
    const bool was_active = eng.preload_in_progress();
    const auto tw0 = std::chrono::steady_clock::now();
    const bool done = eng.wait_for_preload(max_wait_ms);
    if (was_active) {
        const double wait_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tw0).count();
        std::fprintf(stderr,
            "[%s] --bench-report waited %.0f ms for background preload (%s)\n",
            tag, wait_ms, done ? "ready" : "timeout-bounded");
        std::fflush(stderr);
    }
}

static void print_json_int_array(const std::vector<int> & arr) {
    std::printf("[");
    for (size_t i = 0; i < arr.size(); ++i) {
        if (i > 0) std::printf(", ");
        std::printf("%d", arr[i]);
    }
    std::printf("]");
}

static void print_json_opt_f(double v, int decimals) {
    if (v >= 0.0 && std::isfinite(v)) {
        std::printf("%.*f", decimals, v);
    } else {
        std::printf("null");
    }
}

static void emit_tarkh_bench_report_v2(const TarkhBenchReportV2 & rep) {
    qc::TarkhDeviceProfile dp;
    if (rep.has_device_profile) {
        dp = rep.dev_profile;
    } else {
        dp = qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/false);
        dp.silicon_profile = qc::default_cpu_silicon_profile();
        dp.vk_decode_active = (rep.compute_mode == "vk-decode");
        dp.vk_canary_pass = false;
        if (!dp.vk_decode_active && dp.vk_fallback_reason == "none") {
            dp.vk_fallback_reason = "model_uses_cpu_or_hybrid_vk";
        }
    }
    std::string gpu = rep.gpu_name;
    if (gpu.empty() || gpu == "none") {
        if (!dp.gpu_name.empty() && dp.gpu_name != "none") {
            gpu = dp.gpu_name;
        } else {
            const std::string fast_gpu = qc::read_gpu_name_fast();
            gpu = fast_gpu.empty() ? "none" : fast_gpu;
        }
    }
    uint64_t ram_total_mib = 0, ram_avail_mib = 0, swap_tot_mib = 0, swap_used_mib = 0;
    double rss_mib = 0.0;
    qc::read_memory_telemetry(ram_total_mib, ram_avail_mib, swap_tot_mib, swap_used_mib, rss_mib);
    const std::string cpu_model = qc::read_soc_name();
    const std::string device_model = qc::read_device_model();
    const std::string device_display = device_model.empty() ? cpu_model : device_model;
    const std::string os_version = qc::read_os_version();
    const std::string model_base = bench_report_basename(rep.model_path);
    const unsigned int cpu_cores = std::thread::hardware_concurrency();
    const qc::BatteryTelemetry batt = qc::read_battery_telemetry();

    const double pp_tps = std::isfinite(rep.prefill_tps) ? rep.prefill_tps : 0.0;
    const double tg_tps = std::isfinite(rep.decode_tps) ? rep.decode_tps : 0.0;
    const double ttft   = std::isfinite(rep.ttft_ms) ? rep.ttft_ms : 0.0;
    const double pp_ms  = (rep.prefill_ms > 0.0 && std::isfinite(rep.prefill_ms)) ? rep.prefill_ms : ttft;
    const double tg_ms  = (rep.decode_ms > 0.0 && std::isfinite(rep.decode_ms))
        ? rep.decode_ms
        : ((tg_tps > 0.0 && rep.decode_tokens > 0) ? (1000.0 * rep.decode_tokens / tg_tps) : 0.0);
    const double ms_per_tok = (tg_tps > 0.0) ? (1000.0 / tg_tps) : -1.0;
    const double acc    = std::isfinite(rep.spec_acc_pct) ? rep.spec_acc_pct : 0.0;

    const double ts = (rep.temp_start_c > 0.0 && std::isfinite(rep.temp_start_c)) ? rep.temp_start_c : -1.0;
    const double te = (rep.temp_end_c > 0.0 && std::isfinite(rep.temp_end_c)) ? rep.temp_end_c : -1.0;
    double tp = (rep.temp_peak_c > 0.0 && std::isfinite(rep.temp_peak_c)) ? rep.temp_peak_c : -1.0;
    if (ts > tp) tp = ts;
    if (te > tp) tp = te;
    const bool has_delta = (ts > 0.0 && te > 0.0);
    const double temp_delta = has_delta ? (te - ts) : 0.0;
    const bool throttled = qc::read_thermal_throttled(
        tp, rep.cpu_max_cap_start_mhz, rep.cpu_max_cap_end_mhz, /*allow_vcgencmd=*/true);

    std::printf("\n=== TARKH_BENCH_REPORT_V2_JSON ===\n");
    std::printf("{\n");
    std::printf("  \"schema_version\": \"tarkh-bench-report-v2\",\n");
    std::printf("  \"engine_version\": \"2.5.4\",\n");
    std::printf("  \"client\": \"quanta_core-cli-2.5.4\",\n");
    std::printf("  \"os\": \"%s\",\n", bench_report_os());
    std::printf("  \"os_version\": \"%s\",\n", qc::telemetry_json_escape(os_version).c_str());
    std::printf("  \"arch\": \"%s\",\n", bench_report_arch());
    std::printf("  \"device\": \"%s\",\n", qc::telemetry_json_escape(device_display).c_str());
    if (!device_model.empty()) {
        std::printf("  \"device_model\": \"%s\",\n", qc::telemetry_json_escape(device_model).c_str());
    } else {
        std::printf("  \"device_model\": null,\n");
    }
    std::printf("  \"cpu_model\": \"%s\",\n", qc::telemetry_json_escape(cpu_model).c_str());
    std::printf("  \"silicon_profile\": \"%s\",\n", dp.silicon_profile_str());
    std::printf("  \"cpu_isa\": \"%s\",\n", qc::telemetry_json_escape(dp.cpu_isa).c_str());
    std::printf("  \"physical_cores\": %d,\n", dp.physical_cores);
    std::printf("  \"logical_threads\": %d,\n", dp.logical_threads);
    std::printf("  \"gpu_vendor_id\": \"%s\",\n", dp.gpu_vendor_hex().c_str());
    std::printf("  \"gpu_name\": \"%s\",\n", qc::telemetry_json_escape(gpu).c_str());
    std::printf("  \"gpu_driver_ver\": \"%s\",\n", qc::telemetry_json_escape(dp.gpu_driver_ver_str).c_str());
    std::printf("  \"subgroup_size\": %u,\n", dp.subgroup_size);
    std::printf("  \"dp4a_hw\": %s,\n", dp.dp4a_hw ? "true" : "false");
    std::printf("  \"is_uma\": %s,\n", dp.is_uma ? "true" : "false");
    std::printf("  \"vk_decode_active\": %s,\n", dp.vk_decode_active ? "true" : "false");
    std::printf("  \"vk_canary_pass\": %s,\n", dp.vk_canary_pass ? "true" : "false");
    std::printf("  \"vk_fallback_reason\": \"%s\",\n", qc::telemetry_json_escape(dp.vk_fallback_reason).c_str());
    std::printf("  \"isa\": \"%s\",\n", qc::short_isa());
    std::printf("  \"ram_total_mib\": %llu,\n", static_cast<unsigned long long>(ram_total_mib));
    std::printf("  \"ram_avail_mib\": %llu,\n", static_cast<unsigned long long>(ram_avail_mib));
    std::printf("  \"swap_used_mib\": %llu,\n", static_cast<unsigned long long>(swap_used_mib));
    std::printf("  \"model_basename\": \"%s\",\n", qc::telemetry_json_escape(model_base).c_str());
    std::printf("  \"format\": \"%s\",\n", qc::telemetry_json_escape(rep.format).c_str());
    std::printf("  \"compute_mode\": \"%s\",\n", qc::telemetry_json_escape(rep.compute_mode).c_str());
    std::printf("  \"threads\": %d,\n", rep.threads);
    std::printf("  \"ctx\": %d,\n", rep.ctx);
    std::printf("  \"prompt_tokens\": %d,\n", rep.prompt_tokens);
    std::printf("  \"decode_tokens\": %d,\n", rep.decode_tokens);
    std::printf("  \"prefill_tps\": %.2f,\n", pp_tps);
    std::printf("  \"decode_tps\": %.2f,\n", tg_tps);
    std::printf("  \"ttft_ms\": %.2f,\n", ttft);
    std::printf("  \"spec_mode\": \"%s\",\n", qc::telemetry_json_escape(rep.spec_mode).c_str());
    std::printf("  \"spec_acc_pct\": %.1f,\n", acc);
    std::printf("  \"spec_mean_len\": "); print_json_opt_f(rep.spec_mean_len, 2); std::printf(",\n");
    std::printf("  \"kv_ram_mib\": "); print_json_opt_f(rep.kv_ram_mib, 1); std::printf(",\n");
    std::printf("  \"kv_spill_mib\": %.1f,\n", std::max(0.0, rep.kv_spill_mib));
    std::printf("  \"mflash_enabled\": %s,\n", rep.mflash_enabled ? "true" : "false");
    std::printf("  \"majflt_decode\": %ld,\n", rep.majflt_decode);
    std::printf("  \"temp_start_c\": "); print_json_opt_f(ts, 1); std::printf(",\n");
    std::printf("  \"temp_peak_c\": "); print_json_opt_f(tp, 1); std::printf(",\n");
    std::printf("  \"temp_end_c\": "); print_json_opt_f(te, 1); std::printf(",\n");
    if (has_delta) std::printf("  \"temp_delta_c\": %.1f,\n", temp_delta);
    else std::printf("  \"temp_delta_c\": null,\n");
    std::printf("  \"thermal_throttled\": %s,\n", throttled ? "true" : "false");

    // Structured v2 sections (parity with Tarkh Desktop & Tarkh Mobile)
    std::printf("  \"device_profile\": {\n");
    std::printf("    \"os\": \"%s\",\n", bench_report_os());
    std::printf("    \"os_version\": \"%s\",\n", qc::telemetry_json_escape(os_version).c_str());
    std::printf("    \"arch\": \"%s\",\n", bench_report_arch());
    if (!device_model.empty()) {
        std::printf("    \"device_model\": \"%s\",\n", qc::telemetry_json_escape(device_model).c_str());
    } else {
        std::printf("    \"device_model\": null,\n");
    }
    std::printf("    \"soc_name\": \"%s\",\n", qc::telemetry_json_escape(cpu_model).c_str());
    std::printf("    \"silicon_profile\": \"%s\",\n", dp.silicon_profile_str());
    std::printf("    \"cpu_isa\": \"%s\",\n", qc::telemetry_json_escape(dp.cpu_isa).c_str());
    std::printf("    \"physical_cores\": %d,\n", dp.physical_cores);
    std::printf("    \"logical_threads\": %d,\n", dp.logical_threads);
    std::printf("    \"gpu_vendor_id\": \"%s\",\n", dp.gpu_vendor_hex().c_str());
    std::printf("    \"gpu_name\": \"%s\",\n", qc::telemetry_json_escape(gpu).c_str());
    std::printf("    \"gpu_driver_ver\": \"%s\",\n", qc::telemetry_json_escape(dp.gpu_driver_ver_str).c_str());
    std::printf("    \"subgroup_size\": %u,\n", dp.subgroup_size);
    std::printf("    \"dp4a_hw\": %s,\n", dp.dp4a_hw ? "true" : "false");
    std::printf("    \"is_uma\": %s,\n", dp.is_uma ? "true" : "false");
    std::printf("    \"vk_decode_active\": %s,\n", dp.vk_decode_active ? "true" : "false");
    std::printf("    \"vk_canary_pass\": %s,\n", dp.vk_canary_pass ? "true" : "false");
    std::printf("    \"vk_fallback_reason\": \"%s\",\n", qc::telemetry_json_escape(dp.vk_fallback_reason).c_str());
    std::printf("    \"isa\": \"%s\",\n", qc::short_isa());
    std::printf("    \"cpu_cores\": %u,\n", cpu_cores);
    std::printf("    \"ram_total_mib\": %llu,\n", static_cast<unsigned long long>(ram_total_mib));
    std::printf("    \"ram_avail_mib\": %llu,\n", static_cast<unsigned long long>(ram_avail_mib));
    std::printf("    \"swap_used_mib\": %llu\n", static_cast<unsigned long long>(swap_used_mib));
    std::printf("  },\n");

    std::printf("  \"runtime_config\": {\n");
    std::printf("    \"model_basename\": \"%s\",\n", qc::telemetry_json_escape(model_base).c_str());
    std::printf("    \"format\": \"%s\",\n", qc::telemetry_json_escape(rep.format).c_str());
    std::printf("    \"compute_mode\": \"%s\",\n", qc::telemetry_json_escape(rep.compute_mode).c_str());
    std::printf("    \"power_mode\": \"%s\",\n", qc::telemetry_json_escape(rep.power_mode).c_str());
    std::printf("    \"threads\": %d,\n", rep.threads);
    std::printf("    \"ctx_max\": %d,\n", rep.ctx);
    std::printf("    \"kv_spill_enabled\": %s,\n", rep.kv_spill_enabled ? "true" : "false");
    std::printf("    \"mflash_enabled\": %s\n", rep.mflash_enabled ? "true" : "false");
    std::printf("  },\n");

    std::printf("  \"performance\": {\n");
    std::printf("    \"prompt_tokens\": %d,\n", rep.prompt_tokens);
    std::printf("    \"decode_tokens\": %d,\n", rep.decode_tokens);
    std::printf("    \"prefill_tps\": %.2f,\n", pp_tps);
    std::printf("    \"decode_tps\": %.2f,\n", tg_tps);
    std::printf("    \"ttft_ms\": %.2f,\n", ttft);
    std::printf("    \"spec_mode\": \"%s\",\n", qc::telemetry_json_escape(rep.spec_mode).c_str());
    std::printf("    \"spec_acc_pct\": %.1f,\n", acc);
    std::printf("    \"spec_mean_len\": "); print_json_opt_f(rep.spec_mean_len, 2); std::printf(",\n");
    std::printf("    \"kv_used\": %d,\n", rep.kv_used);
    std::printf("    \"kv_ram_mib\": "); print_json_opt_f(rep.kv_ram_mib, 1); std::printf(",\n");
    std::printf("    \"kv_spill_mib\": %.1f,\n", std::max(0.0, rep.kv_spill_mib));
    std::printf("    \"mflash_hit_pct\": "); print_json_opt_f(rep.mflash_hit_pct, 1); std::printf(",\n");
    std::printf("    \"majflt_decode\": %ld\n", rep.majflt_decode);
    std::printf("  },\n");

    std::printf("  \"timings\": {\n");
    std::printf("    \"ttft_ms\": %.2f,\n", ttft);
    std::printf("    \"prefill_ms\": %.1f,\n", pp_ms);
    std::printf("    \"decode_ms\": %.1f,\n", tg_ms);
    std::printf("    \"ms_per_tok\": "); print_json_opt_f(ms_per_tok, 2); std::printf(",\n");
    std::printf("    \"prefill_tps\": %.2f,\n", pp_tps);
    std::printf("    \"decode_tps\": %.2f,\n", tg_tps);
    std::printf("    \"spec_mode\": \"%s\",\n", qc::telemetry_json_escape(rep.spec_mode).c_str());
    std::printf("    \"spec_acc_pct\": %.1f,\n", acc);
    std::printf("    \"spec_mean_len\": "); print_json_opt_f(rep.spec_mean_len, 2); std::printf("\n");
    std::printf("  },\n");

    std::printf("  \"cache_profile\": {\n");
    std::printf("    \"kv_used_tokens\": %d,\n", rep.kv_used);
    std::printf("    \"kv_max_tokens\": %d,\n", rep.ctx);
    std::printf("    \"kv_ram_mib\": "); print_json_opt_f(rep.kv_ram_mib, 1); std::printf(",\n");
    std::printf("    \"kv_spill_mib\": %.1f,\n", std::max(0.0, rep.kv_spill_mib));
    std::printf("    \"kv_prefix_cache_hit_pct\": "); print_json_opt_f(rep.kv_prefix_cache_hit_pct, 1); std::printf(",\n");
    std::printf("    \"mflash_enabled\": %s,\n", rep.mflash_enabled ? "true" : "false");
    std::printf("    \"mflash_hit_pct\": "); print_json_opt_f(rep.mflash_hit_pct, 1); std::printf(",\n");
    std::printf("    \"expert_pool_mib\": "); print_json_opt_f(rep.expert_pool_mib, 1); std::printf(",\n");
    std::printf("    \"swap_used_mib\": %llu,\n", static_cast<unsigned long long>(swap_used_mib));
    std::printf("    \"majflt_decode\": %ld\n", rep.majflt_decode);
    std::printf("  },\n");

    std::printf("  \"thermal_profile\": {\n");
    std::printf("    \"temp_start_c\": "); print_json_opt_f(ts, 1); std::printf(",\n");
    std::printf("    \"temp_peak_c\": "); print_json_opt_f(tp, 1); std::printf(",\n");
    std::printf("    \"temp_end_c\": "); print_json_opt_f(te, 1); std::printf(",\n");
    if (has_delta) std::printf("    \"temp_delta_c\": %.1f,\n", temp_delta);
    else std::printf("    \"temp_delta_c\": null,\n");
    std::printf("    \"thermal_throttled\": %s,\n", throttled ? "true" : "false");
    std::printf("    \"cpu_freqs_start_mhz\": "); print_json_int_array(rep.cpu_freqs_start_mhz); std::printf(",\n");
    std::printf("    \"cpu_freqs_end_mhz\": "); print_json_int_array(rep.cpu_freqs_end_mhz); std::printf("\n");
    std::printf("  },\n");

    std::printf("  \"cpu_freqs\": {\n");
    std::printf("    \"cpu_freqs_start_mhz\": "); print_json_int_array(rep.cpu_freqs_start_mhz); std::printf(",\n");
    std::printf("    \"cpu_freqs_end_mhz\": "); print_json_int_array(rep.cpu_freqs_end_mhz); std::printf(",\n");
    std::printf("    \"cpu_max_cap_start_mhz\": "); print_json_int_array(rep.cpu_max_cap_start_mhz); std::printf(",\n");
    std::printf("    \"cpu_max_cap_end_mhz\": "); print_json_int_array(rep.cpu_max_cap_end_mhz); std::printf("\n");
    std::printf("  },\n");

    std::printf("  \"battery_profile\": {\n");
    if (batt.pct >= 0) std::printf("    \"battery_pct\": %d,\n", batt.pct);
    else std::printf("    \"battery_pct\": null,\n");
    if (batt.is_charging >= 0) std::printf("    \"is_charging\": %s,\n", batt.is_charging ? "true" : "false");
    else std::printf("    \"is_charging\": null,\n");
    std::printf("    \"battery_temp_c\": "); print_json_opt_f(batt.temp_c, 1); std::printf(",\n");
    std::printf("    \"battery_watts\": "); print_json_opt_f(batt.watts, 2); std::printf("\n");
    std::printf("  }\n");

    std::printf("}\n");
    std::printf("=== END_TARKH_BENCH_REPORT ===\n");
    std::fflush(stdout);
}

static inline const char * default_cli_prompt(bool bench_report) noexcept {
    return bench_report
        ? "Explain in four concise sentences how sparse Mixture-of-Experts models reduce memory bandwidth during token generation."
        : "Hello";
}

static inline const char * format_kv_sparse_tag(bool kv_binkv, bool kv_binkv_q4, int kv_sparse_k, const char * fallback_name) {
    if (kv_binkv_q4) return "BinKV-Q4";
    if (kv_binkv)    return "BinKV";
    if (kv_sparse_k > 0) return fallback_name;
    return "dense";
}

static inline const char * format_kv_binkv_suffix(bool kv_binkv, bool kv_binkv_q4) {
    if (kv_binkv_q4) return " [BinKV-Q4]";
    if (kv_binkv)    return " [BinKV]";
    return "";
}

static inline size_t resolve_cli_prefill_chunk(bool is_tarkh, bool is_qwen4, bool is_minicpm5,
                                               bool is_inkling2, uint64_t mem_avail_mib) {
    const int env_ch = qc::read_tarkh_prefill_chunk_env(64, is_inkling2 ? 128 : 1024);
    if (env_ch > 0) return static_cast<size_t>(env_ch);
    if (is_inkling2) return 128u;
    if (is_qwen4 && is_tarkh) {
        return (mem_avail_mib > 0 && mem_avail_mib < 1200u) ? 256u : 512u;
    }
    if (mem_avail_mib > 0 && mem_avail_mib < 1400u) return 128u;
    if (is_minicpm5 && is_tarkh && (mem_avail_mib == 0 || mem_avail_mib >= 2000u)) return 512u;
    return 256u;
}

static inline bool read_tarkh_spec_guard_enabled() {
    const char * s = std::getenv("TARKH_SPEC_GUARD");
    if (!s || s[0] == '\0') return true;
    return !(std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "off") == 0);
}

// Zero-Decode-Regression Speculative Circuit-Breaker (v2.1):
// Never counts cold rounds (background preload-qwen4, UMA expert-promotion replay, or early
// post-load major-page-fault bursts) toward tripping or B=1 probing. Requires at least 8 warm
// post-preload rounds before deciding, and supports bounded B=1 cooldown re-enabling.
struct SpecGuard {
    bool enabled = true;
    bool tripped = false;
    int spec_rounds = 0;
    int spec_tokens = 0;
    double spec_ms = 0.0;
    double b1_est_ms = 0.0;
    bool b1_probed = false;
    int tripped_b1_steps = 0;
    int reprobes = 0;

    void reset(bool en) {
        enabled = en;
        tripped = false;
        spec_rounds = 0;
        spec_tokens = 0;
        spec_ms = 0.0;
        b1_est_ms = 0.0;
        b1_probed = false;
        tripped_b1_steps = 0;
        reprobes = 0;
    }

    bool want_b1_probe(bool cold_round = false) const {
        if (!enabled || tripped || b1_probed || cold_round) return false;
        if (spec_rounds == 7) {
            const double mean_len = static_cast<double>(spec_tokens) / static_cast<double>(std::max(1, spec_rounds - 1));
            return mean_len < 2.5;
        }
        return false;
    }

    void observe_b1(double step_ms, bool cold_round = false) {
        if (cold_round || step_ms <= 0.0) return;
        if (tripped) {
            ++tripped_b1_steps;
            if (tripped_b1_steps >= 32 && reprobes < 2) {
                tripped = false;
                spec_rounds = 0;
                spec_tokens = 0;
                spec_ms = 0.0;
                tripped_b1_steps = 0;
                ++reprobes;
            }
            return;
        }
        if (!b1_probed) {
            b1_est_ms = step_ms;
            b1_probed = true;
        } else {
            b1_est_ms = 0.5 * b1_est_ms + 0.5 * step_ms;
        }
    }

    bool observe_spec_round(int committed_tokens, double round_ms, bool cold_round = false) {
        // Ignore cold background preload, UMA VkQuantaPool promotion replay, or early majflt-burst
        // rounds so UFS/RAM warmup NEVER pollutes spec timing or false-trips SpecGuard!
        if (cold_round) return false;
        ++spec_rounds;
        // Skip warm round 1 spike right after load/preload, then require >= 8 warm rounds (spec_rounds >= 9).
        if (spec_rounds > 1) {
            spec_tokens += std::max(1, committed_tokens);
            spec_ms += std::max(0.0, round_ms);
        }
        if (!enabled || tripped || spec_rounds < 9) return false;
        const int warm_rounds = spec_rounds - 1;
        const double mean_len = static_cast<double>(spec_tokens) / static_cast<double>(std::max(1, warm_rounds));
        const double spec_ms_per_tok = spec_ms / static_cast<double>(std::max(1, spec_tokens));
        const bool low_acc = (mean_len < 1.25);
        const bool slow_vs_b1 = (b1_probed && b1_est_ms > 0.0 && spec_ms_per_tok > 1.25 * b1_est_ms);
        if (low_acc || slow_vs_b1) {
            tripped = true;
            tripped_b1_steps = 0;
            std::fprintf(stderr,
                "\n[spec-guard] auto-fallback to B=1 (zero decode regression: spec=%.1f ms/tok > b1=%.1f ms/tok, mean_len=%.2f)\n",
                spec_ms_per_tok, b1_probed ? b1_est_ms : 0.0, mean_len);
            std::fflush(stderr);
            return true;
        }
        return false;
    }
};

// Zero-Opt-In Native Auto-Drafter Discovery (Tarkh v2.1):
// Scans model_dir/, model_dir/drafters/, and model_dir/../drafters/ for a matching
// EAGLE-3 / DFlash-2 (.pack) or MTP (.gguf) drafter whenever no explicit drafter or
// --no-spec was provided. Works identically across CLI, --server, and --bench-report.
static bool auto_discover_drafter(const std::string & model_path,
                                  const std::string & model_type_hint,
                                  std::string & dflash2_path,
                                  std::string & eagle3_path,
                                  std::string & draft_model_path,
                                  std::string * dspark_out = nullptr) {
    if (!dflash2_path.empty() || !eagle3_path.empty() || !draft_model_path.empty() ||
        (dspark_out && !dspark_out->empty())) {
        return false;
    }
    const std::string hint = qc::telemetry_lower(model_type_hint);
    const size_t slash = model_path.find_last_of("/\\");
    const std::string base = qc::telemetry_lower(
        (slash == std::string::npos) ? model_path : model_path.substr(slash + 1));
    const std::string dir = (slash == std::string::npos)
        ? "."
        : (slash == 0 ? "/" : model_path.substr(0, slash));

    std::string family;
    if (hint.find("minicpmo") != std::string::npos || hint.find("minicpm_o") != std::string::npos ||
        base.find("minicpm-o") != std::string::npos || base.find("minicpm_o") != std::string::npos ||
        base.find("minicpmo") != std::string::npos) {
        family = "minicpmo";
    } else if (hint.find("minicpm5") != std::string::npos || base.find("minicpm5") != std::string::npos) {
        family = "minicpm5";
    } else if (hint.find("qwen4") != std::string::npos || base.find("qwen4") != std::string::npos) {
        family = "qwen4";
    } else if (hint.find("inkling") != std::string::npos || base.find("inkling") != std::string::npos) {
        family = "inkling";
    } else if (hint.find("nanbeige") != std::string::npos || base.find("nanbeige") != std::string::npos) {
        family = "nanbeige";
    } else {
        return false;
    }

    auto has_suffix = [](const std::string & s, const char * suf) -> bool {
        const size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    };
    auto match_tokens = [&](const std::string & low_name,
                            const char * tok1,
                            const char * tok2,
                            const char * ext) -> bool {
        if (!has_suffix(low_name, ext)) return false;
        const size_t p1 = low_name.find(tok1);
        if (p1 == std::string::npos) return false;
        if (tok2 && tok2[0] != '\0') {
            if (low_name.find(tok2, p1 + std::strlen(tok1)) == std::string::npos) return false;
        }
        return true;
    };

    const std::vector<std::string> search_dirs = {
        dir,
        dir + "/drafters",
        dir + "/../drafters"
    };

    auto scan_first = [&](const char * tok1, const char * tok2, const char * ext) -> std::string {
        for (const auto & sd : search_dirs) {
            DIR * dp = ::opendir(sd.c_str());
            if (!dp) continue;
            std::vector<std::string> matches;
            while (struct dirent * ent = ::readdir(dp)) {
                const std::string name = ent->d_name;
                if (name.empty() || name[0] == '.') continue;
                const std::string low = qc::telemetry_lower(name);
                if (has_suffix(low, ".part") || has_suffix(low, ".tmp")) continue;
                if (!match_tokens(low, tok1, tok2, ext)) continue;
                const std::string full = sd + "/" + name;
                struct stat st {};
                if (::stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
                    ::access(full.c_str(), R_OK) == 0) {
                    matches.push_back(full);
                }
            }
            ::closedir(dp);
            if (!matches.empty()) {
                auto rank_pack = [](const std::string & p) -> int {
                    const std::string lm = qc::telemetry_lower(p);
                    if (lm.find("prexon-v9") != std::string::npos ||
                        lm.find("tarkh-sel") != std::string::npos ||
                        lm.find("tarkh-v2.6") != std::string::npos) return 55;
                    if (lm.find("hot16k") != std::string::npos) return 50;
                    if (lm.find("d2t12k") != std::string::npos) return 45;
                    if (lm.find("tarkh-v2.5.pack") != std::string::npos ||
                        lm.find("tarkh_v2.5.pack") != std::string::npos) return 40;
                    if (lm.find("tarkh-v2.5") != std::string::npos ||
                        lm.find("tarkh_v2.5") != std::string::npos) return 35;
                    if (lm.find("tarkh-v2.1.pack") != std::string::npos ||
                        lm.find("tarkh_v2.1.pack") != std::string::npos) return 30;
                    if (lm.find("tarkh-v2.pack") != std::string::npos ||
                        lm.find("tarkh_v2.pack") != std::string::npos) return 20;
                    return 10;
                };
                std::sort(matches.begin(), matches.end(), [&](const std::string & a, const std::string & b) {
                    const int ra = rank_pack(a), rb = rank_pack(b);
                    if (ra != rb) return ra > rb;
                    return a < b;
                });
                return matches.front();
            }
        }
        return {};
    };

    std::string chosen;
    if (family == "minicpmo") {
        if (dspark_out) {
            chosen = scan_first("minicpm-o", "dspark", ".dspk");
            if (chosen.empty()) chosen = scan_first("minicpm_o", "dspark", ".dspk");
            if (chosen.empty()) chosen = scan_first("minicpmo", "dspark", ".dspk");
        }
        if (!chosen.empty() && dspark_out) {
            *dspark_out = chosen;
        } else {
            chosen = scan_first("minicpm-o", "dflash2", ".pack");
            if (chosen.empty()) chosen = scan_first("minicpm_o", "dflash2", ".pack");
            if (chosen.empty()) chosen = scan_first("minicpmo", "dflash2", ".pack");
            if (!chosen.empty()) dflash2_path = chosen;
        }
    } else if (family == "minicpm5") {
        if (dspark_out) {
            chosen = scan_first("minicpm5", "dspark", ".dspk");
            if (chosen.empty()) chosen = scan_first("minicpm5", "dspark", ".pack");
            if (chosen.empty()) chosen = scan_first("minicpm5", "dspark", ".gguf");
        }
        if (!chosen.empty() && dspark_out) {
            *dspark_out = chosen;
        } else {
            chosen = scan_first("minicpm5", "eagle3", ".pack");
            if (!chosen.empty()) {
                eagle3_path = chosen;
            } else {
                chosen = scan_first("minicpm5", "dflash2", ".pack");
                if (!chosen.empty()) dflash2_path = chosen;
            }
        }
    } else if (family == "qwen4") {
        chosen = scan_first("qwen4", "dflash2", ".pack");
        if (!chosen.empty()) {
            dflash2_path = chosen;
        } else {
            chosen = scan_first("qwen4", "eagle3", ".pack");
            if (!chosen.empty()) {
                eagle3_path = chosen;
            } else {
                chosen = scan_first("mtp", "qwen4", ".gguf");
                if (chosen.empty()) chosen = scan_first("qwen4", "mtp", ".gguf");
                if (!chosen.empty()) draft_model_path = chosen;
            }
        }
    } else if (family == "inkling") {
        chosen = scan_first("inkling", "dflash2", ".pack");
        if (!chosen.empty()) {
            dflash2_path = chosen;
        } else {
            chosen = scan_first("inkling", "eagle3", ".pack");
            if (!chosen.empty()) eagle3_path = chosen;
        }
    } else if (family == "nanbeige") {
        chosen = scan_first("nanbeige", "dflash2", ".pack");
        if (!chosen.empty()) {
            dflash2_path = chosen;
        } else {
            chosen = scan_first("nanbeige", "eagle3", ".pack");
            if (!chosen.empty()) eagle3_path = chosen;
        }
    }

    if (!chosen.empty()) {
        std::fprintf(stderr, "[tarkh-auto] attached drafter %s (pass --no-spec to disable)\n", chosen.c_str());
        std::fflush(stderr);
        return true;
    }
    return false;
}

#if !defined(_WIN32)
namespace {

static void crash_append_str(char * buf, size_t & pos, size_t cap, const char * s) noexcept {
    while (s && *s && pos + 1 < cap) buf[pos++] = *s++;
}

static void crash_append_dec(char * buf, size_t & pos, size_t cap, int64_t v) noexcept {
    char tmp[32];
    int n = 0;
    uint64_t u = (v < 0) ? (static_cast<uint64_t>(-(v + 1)) + 1ULL) : static_cast<uint64_t>(v);
    if (v < 0 && pos + 1 < cap) buf[pos++] = '-';
    do {
        tmp[n++] = static_cast<char>('0' + (u % 10ULL));
        u /= 10ULL;
    } while (u > 0 && n < 31);
    while (n > 0 && pos + 1 < cap) buf[pos++] = tmp[--n];
}

static void crash_append_hex(char * buf, size_t & pos, size_t cap, uint64_t v) noexcept {
    static constexpr char kHex[] = "0123456789abcdef";
    crash_append_str(buf, pos, cap, "0x");
    bool started = false;
    for (int sh = 60; sh >= 0; sh -= 4) {
        const unsigned d = static_cast<unsigned>((v >> sh) & 0xFULL);
        if (d != 0u || started || sh == 0) {
            started = true;
            if (pos + 1 < cap) buf[pos++] = kHex[d];
        }
    }
}

static void tarkh_crash_signal_handler(int sig, siginfo_t * info, void * uctx) noexcept {
    char buf[256];
    size_t pos = 0;
    const char * sname = "UNKNOWN";
    switch (sig) {
        case SIGSEGV: sname = "SIGSEGV"; break;
        case SIGBUS:  sname = "SIGBUS";  break;
        case SIGABRT: sname = "SIGABRT"; break;
        case SIGFPE:  sname = "SIGFPE";  break;
        default: break;
    }
    crash_append_str(buf, pos, sizeof(buf), "[tarkh-crash] fatal signal=");
    crash_append_dec(buf, pos, sizeof(buf), sig);
    crash_append_str(buf, pos, sizeof(buf), " (");
    crash_append_str(buf, pos, sizeof(buf), sname);
    crash_append_str(buf, pos, sizeof(buf), ") code=");
    crash_append_dec(buf, pos, sizeof(buf), info ? static_cast<int64_t>(info->si_code) : 0LL);
    crash_append_str(buf, pos, sizeof(buf), " addr=");
    crash_append_hex(buf, pos, sizeof(buf), info ? reinterpret_cast<uintptr_t>(info->si_addr) : 0ULL);
#if defined(__linux__) && defined(__aarch64__)
    if (uctx) {
        const auto * uc = static_cast<const ucontext_t *>(uctx);
        crash_append_str(buf, pos, sizeof(buf), " pc=");
        crash_append_hex(buf, pos, sizeof(buf), static_cast<uint64_t>(uc->uc_mcontext.pc));
    }
#elif defined(__linux__) && defined(__x86_64__)
    if (uctx) {
        const auto * uc = static_cast<const ucontext_t *>(uctx);
        crash_append_str(buf, pos, sizeof(buf), " pc=");
        crash_append_hex(buf, pos, sizeof(buf), static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]));
    }
#else
    (void)uctx;
#endif
    crash_append_str(buf, pos, sizeof(buf), "\n");
    const ssize_t wr_rc = ::write(STDERR_FILENO, buf, pos);
    (void)wr_rc;
    ::raise(sig);
}

static void install_crash_handlers() noexcept {
    struct sigaction sa {};
    sa.sa_sigaction = tarkh_crash_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    ::sigaction(SIGSEGV, &sa, nullptr);
    ::sigaction(SIGBUS,  &sa, nullptr);
    ::sigaction(SIGABRT, &sa, nullptr);
    ::sigaction(SIGFPE,  &sa, nullptr);
}

} // namespace
#endif

int main(int argc, char ** argv) {
#if !defined(_WIN32)
    install_crash_handlers();
#endif
    std::string model_path;
    std::string host = "127.0.0.1";
    std::string api_key_arg;
    std::string alias = "quanta-local";
    std::string slot_save_path;
    std::string kv_cache_dir;
    std::string draft_model_path;
    std::string dflash2_path;
    std::string eagle3_path;
    std::string selfspec_lora_path;
    bool selfspec_loop1 = false;
    float selfspec_tau = 3.0f;
    int selfspec_draft_k = 0;
    std::string draft_tap = "block-input";
    bool draft_tap_set = false;
    std::string hot_head_path;
    std::string prefetch_pred_path;
    std::string dspark_path;
    std::string dspark_pack_out;
    std::string mmproj_path;
    std::vector<std::string> image_paths;
    int64_t image_max_pixels = 0;
    bool dspark_q4 = false;
    bool dspark_q4_set = false;
    float dspark_pmin = 0.35f;
    bool dspark_pmin_set = false;
    int dspark_k = 7;
    bool dspark_k_set = false;
    bool test_dspark_parity = false;
    std::string prompt_text;
    int expert_cache_mib = -1; // -1 = auto (0 if RAM fits whole GGUF, else auto-sized LRU slab cache!)
    int prefetch_k = 16;
    int prefetch_horizon = 0;  // 0 = auto (2 if predictor filename has 2L, else 1)
    int io_threads = 2;
    int kv_sparse_k = 0;
    bool kv_sparse_k_explicit = false;
    bool repack_q4_inplace = false;
    bool unpack_q4_inplace = false;
    int port = 0;
    int threads = 0;
    bool threads_set = false;
    int threads_batch = 0;
    bool threads_batch_set = false;
    int decode_steps = 32;
    bool decode_steps_set = false;
    int repeats = 2;
    bool repeats_set = false;
    int spec_k = 4;
    bool spec_k_set = false;
    bool no_spec = false;
    bool spec_auto_attached = false;
    bool spec_adaptive = false;
    float spec_min_p = 0.50f;
    bool spec_min_p_set = false;
    bool moe_k_min_set = false;
    bool moe_hot_pin_set = false;
    float draft_conf = 0.35f;
    bool draft_conf_set = false;
#if defined(__ANDROID__)
    int df2_vocab = 32768;
#else
    int df2_vocab = 131072;
#endif
    bool df2_vocab_set = false;
    bool test_batch_parity = false;
    bool test_tree_parity = false;
    bool spec_oracle_sweep = false;
    bool loop_spec = false;
    bool df2_q4_head = false;
    bool cli_think = false;
    bool spec_tree = false;
    bool spec_sam = true;
    int tree_max_nodes = 12;
    bool tree_max_nodes_explicit = false;
    float tree_branch_thresh = 0.14f;
    bool bench_adreno = false;
    bool bench_report = false;
    bool run_calibrate = false;
    bool calibrate_json = false;
    bool ctx_probe_warm = false;
    bool lock_ram = false;
    int prefill_bench = 0;
    int bench_kv_pos = 0;
    int spec_bench = 0;
    int spec_ctx = 0;
    std::vector<int> ctx_probes;
    bool prefault = true;
    bool server_mode = false;
    bool cli_mode = false;
    bool show_help = false;
    bool power_mode_set = false;
    bool cpu_duty_set = false;
    bool kv_hot_tokens_set = false;
    bool lookup_max_t_set = false;
    bool verify_tarkh = false;
    std::string steer_path;
    bool steer_enable = false;
    float steer_strength = 1.0f;
    bool steer_strength_set = false;
    std::string extract_steer_out;
    std::string extract_steer_report;
    double extract_target_kl = 0.08;
    std::string dump_logits_path;
    std::string compare_logits_path;
    std::string kl_report_path;
    bool log_progress = false;
    int log_progress_ms = 1000;
    qc::EngineOptions opts;
    opts.vk_decode_auto = true; // Tarkh v2.1 Sprint-5A: Zero-Opt-In Law #3 (probe + 2 ms 0-ULP GPU canary!)
    std::vector<int32_t> prompt_ids;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { show_help = true; }
        else if ((a == "--model" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key_arg = argv[++i];
        else if (a == "--port" && i + 1 < argc) { port = std::atoi(argv[++i]); server_mode = true; }
        else if (a == "--alias" && i + 1 < argc) alias = argv[++i];
        else if (a == "--server" || a == "--serve") server_mode = true;
        else if (a == "--cli" || a == "--chat") cli_mode = true;
        else if (a == "--power-mode" && i + 1 < argc) { opts.power_mode = qc::normalize_power_mode(argv[++i]); power_mode_set = true; }
        else if (a == "--compute-mode" && i + 1 < argc) {
            opts.compute_mode = qc::normalize_compute_mode(argv[++i]);
            if (opts.compute_mode == "cpu") { opts.vk_decode_auto = false; opts.vk_decode_disable = true; }
        }
        else if (a == "--vk-fp32") { opts.vk_fp32 = true; }
        else if (a == "--vk-decode") { opts.vk_decode = true; opts.vk_decode_auto = false; opts.vk_decode_disable = false; }
        else if (a == "--no-vk-decode") { opts.vk_decode = false; opts.vk_decode_auto = false; opts.vk_decode_disable = true; }
        else if (a == "--bench-report") { bench_report = true; }
        else if (a == "--log-progress" || a == "--live-stats") { log_progress = true; }
        else if (a == "--log-progress-ms" && i + 1 < argc) {
            log_progress = true;
            log_progress_ms = qc::clamp_live_progress_ms(std::atoi(argv[++i]));
        }
        else if (a == "--cpu-duty-pct" && i + 1 < argc) { opts.cpu_duty_pct = std::clamp(std::atoi(argv[++i]), 30, 100); cpu_duty_set = true; }
        else if (a == "--thermal-cap-c" && i + 1 < argc) { opts.thermal_cap_c = std::max(0.0f, static_cast<float>(std::atof(argv[++i]))); }
        else if ((a == "--mmproj" || a == "-mm") && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_paths.push_back(argv[++i]);
        else if (a == "--image-max-pixels" && i + 1 < argc) image_max_pixels = std::atoll(argv[++i]);
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) { threads = std::atoi(argv[++i]); threads_set = true; }
        else if ((a == "--threads-batch" || a == "-tb") && i + 1 < argc) { threads_batch = std::atoi(argv[++i]); threads_batch_set = true; }
        else if ((a == "--ctx" || a == "--ctx-size" || a == "-c") && i + 1 < argc) opts.max_ctx = std::atoi(argv[++i]);
        else if ((a == "--decode" || a == "-n" || a == "--n-predict") && i + 1 < argc) { decode_steps = std::atoi(argv[++i]); decode_steps_set = true; }
        else if (a == "--k" && i + 1 < argc) opts.override_k = std::atoi(argv[++i]);
        else if (a == "--repeats" && i + 1 < argc) { repeats = std::atoi(argv[++i]); repeats_set = true; }
        else if (a == "--no-prefault") prefault = false;
        else if (a == "--no-pack-dense") opts.pack_dense = false;
        else if (a == "--pack-core-only") opts.pack_core_only = true;
        else if (a == "--no-pack-head") opts.pack_lm_head = false;
        else if (a == "--no-contig-dn") opts.contig_moe_down = false;
        else if (a == "--adreno-prefill") opts.use_adreno_prefill = true;
        else if (a == "--slot-save-path" && i + 1 < argc) slot_save_path = argv[++i];
        else if (a == "--kv-cache-dir" && i + 1 < argc) kv_cache_dir = argv[++i];
        else if (a == "--kv-spill-dir" && i + 1 < argc) opts.kv_spill_dir = argv[++i];
        else if ((a == "--kv-ram-hot" || a == "--kv-hot-tokens") && i + 1 < argc) {
            opts.kv_ram_hot_tokens = std::atoi(argv[++i]);
            kv_hot_tokens_set = true;
        }
        else if (a == "--verify") verify_tarkh = true;
        else if (a == "--verify-tarkh") verify_tarkh = true;
        else if (a == "--steer" && i + 1 < argc) steer_path = argv[++i];
        else if (a == "--uncensored") steer_enable = true;
        else if (a == "--steer-strength" && i + 1 < argc) {
            steer_strength = static_cast<float>(std::atof(argv[++i]));
            steer_strength_set = true;
            if (steer_strength > 0.0f) steer_enable = true;
        }
        else if (a == "--extract-steer" && i + 1 < argc) extract_steer_out = argv[++i];
        else if (a == "--extract-steer-report" && i + 1 < argc) extract_steer_report = argv[++i];
        else if (a == "--extract-target-kl" && i + 1 < argc) extract_target_kl = std::atof(argv[++i]);
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--compare-logits" && i + 1 < argc) compare_logits_path = argv[++i];
        else if (a == "--kl-report" && i + 1 < argc) kl_report_path = argv[++i];
        else if (a == "--kv-cold-q4") opts.kv_cold_q4 = true;
        else if (a == "--kv-k8v4") opts.kv_k8v4 = true;
        else if (a == "--kv-k4v4") { opts.kv_k4v4 = true; opts.kv_k8v4 = true; }
        else if (a == "--kv-sparse-k" && i + 1 < argc) { kv_sparse_k = std::atoi(argv[++i]); opts.kv_sparse_k = std::max(0, kv_sparse_k); kv_sparse_k_explicit = true; }
        else if (a == "--kv-binkv") { opts.kv_binkv = true; }
        else if (a == "--kv-binkv-q4") { opts.kv_binkv = true; opts.kv_binkv_q4 = true; }
        else if (a == "--kv-binkv-adaptive") { opts.kv_binkv = true; opts.kv_binkv_q4 = true; opts.kv_binkv_adaptive = true; }
        else if (a == "--kv-mflash") { opts.kv_mflash = true; opts.kv_mflash_disable = false; }
        else if (a == "--kv-mflash-prerope") { opts.kv_mflash = true; opts.kv_mflash_disable = false; opts.kv_mflash_prerope = true; }
        else if (a == "--no-kv-mflash") { opts.kv_mflash = false; opts.kv_mflash_disable = true; }
        else if (a == "--kv-mflash-hot-blocks" && i + 1 < argc) {
            opts.kv_mflash_hot_blocks = std::max(8, std::atoi(argv[++i]));
        }
        else if (a == "--ple-cache-mib" && i + 1 < argc) opts.ple_cache_mib = std::atoi(argv[++i]);
        else if (a == "--ple-file" && i + 1 < argc) opts.ple_file = argv[++i];
        else if (a == "--embd-cache-mib" && i + 1 < argc) opts.embd_cache_mib = std::atoi(argv[++i]);
        else if (a == "--expert-cache-mib" && i + 1 < argc) expert_cache_mib = std::atoi(argv[++i]);
        else if (a == "--ram-reserve-mib" && i + 1 < argc) opts.ram_reserve_mib = std::atoi(argv[++i]);
        else if (a == "--prefetch-pred" && i + 1 < argc) prefetch_pred_path = argv[++i];
        else if (a == "--prefetch-k" && i + 1 < argc) prefetch_k = std::atoi(argv[++i]);
        else if (a == "--prefetch-horizon" && i + 1 < argc) prefetch_horizon = std::atoi(argv[++i]);
        else if (a == "--io-threads" && i + 1 < argc) io_threads = std::atoi(argv[++i]);
        else if (a == "--dspark" && i + 1 < argc) dspark_path = argv[++i];
        else if (a == "--dspark-pack-out" && i + 1 < argc) dspark_pack_out = argv[++i];
        else if (a == "--dspark-q4") { dspark_q4 = true; dspark_q4_set = true; }
        else if (a == "--dspark-q8") { dspark_q4 = false; dspark_q4_set = true; }
        else if (a == "--dspark-pmin" && i + 1 < argc) { dspark_pmin = static_cast<float>(std::atof(argv[++i])); dspark_pmin_set = true; }
        else if (a == "--dspark-k" && i + 1 < argc) { dspark_k = std::atoi(argv[++i]); dspark_k_set = true; }
        else if (a == "--test-dspark-parity") test_dspark_parity = true;
        else if ((a == "--prompt" || a == "-p") && i + 1 < argc) prompt_text = argv[++i];
        else if ((a == "--prompt-file" || a == "-f") && i + 1 < argc) {
            std::ifstream pf(argv[++i], std::ios::binary);
            if (!pf) { std::fprintf(stderr, "ERROR: cannot open prompt file: %s\n", argv[i]); return 1; }
            std::ostringstream pss; pss << pf.rdbuf();
            prompt_text = pss.str();
        }
        else if (a == "--codec" && i + 1 < argc) opts.codec_spec = argv[++i];
        else if (a == "--spec-tree") spec_tree = true;
        else if (a == "--spec-sam") spec_sam = true;
        else if (a == "--no-spec-sam") spec_sam = false;
        else if (a == "--tree-max-nodes" && i + 1 < argc) { tree_max_nodes = std::atoi(argv[++i]); tree_max_nodes_explicit = true; }
        else if (a == "--tree-branch-thresh" && i + 1 < argc) tree_branch_thresh = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--test-tree-parity") test_tree_parity = true;
        else if (a == "--lookup-max-t" && i + 1 < argc) { opts.lookup_max_t = std::atoi(argv[++i]); lookup_max_t_set = true; }
        else if (a == "--attn-quest" && i + 1 < argc) opts.attn_quest_budget = std::atoi(argv[++i]);
        else if (a == "--moe-thresh" && i + 1 < argc) opts.moe_drop_thresh = std::atof(argv[++i]);
        else if (a == "--moe-top-p" && i + 1 < argc) opts.moe_top_p = static_cast<float>(std::atof(argv[++i]));
        else if ((a == "--moe-k-min" || a == "--moe-min-k") && i + 1 < argc) { opts.moe_k_min = std::atoi(argv[++i]); moe_k_min_set = true; }
        else if (a == "--moe-eq4") opts.moe_eq4 = true;
        else if (a == "--no-moe-eq4") opts.moe_eq4 = false;
        else if (a == "--moe-layer-k" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            int idx = 0;
            while (std::getline(ss, tok, ',') && idx < 3) {
                if (!tok.empty()) opts.moe_layer_k[idx] = std::atoi(tok.c_str());
                ++idx;
            }
        }
        else if (a == "--moe-hot-bias" && i + 1 < argc) opts.moe_hot_bias = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--moe-hot-pin" && i + 1 < argc) { opts.moe_hot_pin = std::atoi(argv[++i]); moe_hot_pin_set = true; }
        else if (a == "--moe-spec-budget" && i + 1 < argc) opts.moe_spec_budget = std::atoi(argv[++i]);
        else if (a == "--moe-coprune" && i + 1 < argc) opts.moe_coprune_k = std::atoi(argv[++i]);
        else if (a == "--no-tmac") opts.use_tmac = false;
        else if (a == "--profile-detail") opts.profile_detail = true;
        else if (a == "--vk-lock") opts.vk_lock = true;
        else if (a == "--no-vk-lock") opts.vk_lock = false;
        else if (a == "--loop-k-decay") opts.loop_k_decay = true;
        else if (a == "--loop-prefill-passes" && i + 1 < argc) opts.loop_prefill_passes = std::atoi(argv[++i]);
        else if (a == "--loop-k-sched" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            int idx = 0;
            while (std::getline(ss, tok, ',') && idx < 5) {
                if (!tok.empty()) opts.loop_k_sched[idx] = std::atoi(tok.c_str());
                ++idx;
            }
        }
        else if (a == "--mtp-k" && i + 1 < argc) opts.mtp_k = std::atoi(argv[++i]);
        else if (a == "--mtp-draft-vocab" && i + 1 < argc) opts.mtp_draft_vocab = std::atoi(argv[++i]);
        else if (a == "--mtp-hot-vocab" && i + 1 < argc) opts.mtp_hot_vocab_path = argv[++i];
        else if (a == "--ctx-probe-warm") ctx_probe_warm = true;
        else if (a == "--draft-model" && i + 1 < argc) draft_model_path = argv[++i];
        else if (a == "--dflash2" && i + 1 < argc) dflash2_path = argv[++i];
        else if (a == "--eagle3" && i + 1 < argc) eagle3_path = argv[++i];
        else if (a == "--selfspec-lora" && i + 1 < argc) selfspec_lora_path = argv[++i];
        else if (a == "--selfspec-loop1") selfspec_loop1 = true;
        else if (a == "--selfspec-tau" && i + 1 < argc) selfspec_tau = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--selfspec-draft-k" && i + 1 < argc) selfspec_draft_k = std::atoi(argv[++i]);
        else if (a == "--draft-tap" && i + 1 < argc) { draft_tap = argv[++i]; draft_tap_set = true; }
        else if (a == "--draft-conf" && i + 1 < argc) { draft_conf = std::atof(argv[++i]); draft_conf_set = true; }
        else if (a == "--df2-vocab" && i + 1 < argc) { df2_vocab = std::atoi(argv[++i]); df2_vocab_set = true; }
        else if (a == "--df2-q4-head") df2_q4_head = true;
        else if (a == "--hot-head" && i + 1 < argc) hot_head_path = argv[++i];
        else if (a == "--hot-head-tau" && i + 1 < argc) { opts.hot_head_tau = std::atof(argv[++i]); }
        else if (a == "--mlock") lock_ram = true;
        else if (a == "--spec-k" && i + 1 < argc) { spec_k = std::atoi(argv[++i]); spec_k_set = true; }
        else if (a == "--spec-adaptive") spec_adaptive = true;
        else if (a == "--prefill-drop-cold") opts.prefill_drop_cold = true;
        else if (a == "--spec-min-p" && i + 1 < argc) { spec_min_p = std::atof(argv[++i]); spec_min_p_set = true; }
        else if (a == "--no-spec") { no_spec = true; spec_k = 0; spec_k_set = true; }
        else if (a == "--spec-oracle-sweep") spec_oracle_sweep = true;
        else if (a == "--test-batch-parity") test_batch_parity = true;
        else if (a == "--loop-spec") loop_spec = true;
        else if (a == "--think") cli_think = true;
        else if (a == "--repack-q4-inplace") repack_q4_inplace = true;
        else if (a == "--unpack-q4-inplace") unpack_q4_inplace = true;
        else if (a == "--bench-adreno") bench_adreno = true;
        else if (a == "--calibrate" || a == "--doctor" || a == "doctor") run_calibrate = true;
        else if (a == "--calibrate-json" || a == "--doctor-json") { run_calibrate = true; calibrate_json = true; }
        else if (a == "--ctx-probe" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) ctx_probes.push_back(std::atoi(tok.c_str()));
            }
        }
        else if (a == "--prefill-bench" && i + 1 < argc) prefill_bench = std::atoi(argv[++i]);
        else if (a == "--bench-kv-pos" && i + 1 < argc) bench_kv_pos = std::atoi(argv[++i]);
        else if (a == "--spec-bench" && i + 1 < argc) spec_bench = std::atoi(argv[++i]);
        else if (a == "--spec-ctx" && i + 1 < argc) spec_ctx = std::atoi(argv[++i]);
        else if (a == "--prompt-ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) prompt_ids.push_back(std::atoi(tok.c_str()));
            }
        }
        // Gracefully accept llama-server compatibility flags with values
        else if ((a == "--parallel" || a == "--poll" ||
                  a == "--n-gpu-layers" || a == "--fit" || a == "--reasoning-format" ||
                  a == "--timeout" || a == "--cache-ram" || a == "--ctx-checkpoints" ||
                  a == "-b" || a == "-ub" ||
                  a == "--cpu-mask" || a == "--cpu-strict" || a == "--cpu-mask-batch" ||
                  a == "--cpu-strict-batch" || a == "--flash-attn" ||
                  a == "--cache-type-k" || a == "--cache-type-v") && i + 1 < argc) {
            ++i;
        }
    }

    if (run_calibrate) {
        qc::run_device_calibration(calibrate_json);
        return 0;
    }

    if (bench_adreno) {
        qc::ThreadPool pool(threads);
        qc::AdrenoVk vk;
        vk.run_benchmark(pool);
        qc::AdrenoCL cl;
        if (cl.init()) cl.run_benchmark(pool);
        return 0;
    }

    auto resolve_server_api_key = [&]() -> std::string {
        std::string key = api_key_arg;
        if (key.empty()) {
            const char * ek = std::getenv("LLAMA_API_KEY");
            if (ek) key = ek;
        }
        if (host == "0.0.0.0" && key.empty()) {
            std::fprintf(stderr,
                "[quanta_core][warn] --host 0.0.0.0 enabled without --api-key or LLAMA_API_KEY! "
                "Prefer --api-key <TOKEN> or tarkh-desktop --lan-share for authenticated LAN access.\n");
            std::fflush(stderr);
        }
        return key;
    };

    if (show_help || model_path.empty()) {
        FILE * out = show_help ? stdout : stderr;
        std::fprintf(out,
            "Usage: quanta_core --model <path.tarkh|path.gguf|model_dir> [options]\n"
            "\n"
            "Modes:\n"
            "  --cli, --chat                   Interactive terminal chat with live Swiss-monochrome HUD\n"
            "  --server, --serve, --port P     OpenAI-compatible HTTP/SSE server (default port 8080)\n"
            "  --host ADDR                     Bind host (default 127.0.0.1; use 0.0.0.0 for LAN with --api-key)\n"
            "  --api-key TOKEN                 Require Authorization: Bearer TOKEN on HTTP API (or LLAMA_API_KEY env)\n"
            "  --decode N, -n N                Tokens to generate in benchmark mode (or max/turn in --cli)\n"
            "\n"
            "Speculative Decoding (auto-attaches matching .pack/MTP drafter next to model):\n"
            "  --dflash2 <path.pack>           DFLASH-2 parallel block-diffusion drafter\n"
            "  --eagle3 <path.pack|.bin>       EAGLE-3 speculative drafter (tree/chain)\n"
            "  --draft-model <path.gguf>       Native MTP drafter (Qwen4) or EAGLE-3 (Inkling2)\n"
            "  --dspark <path.gguf|auto|off>   DSpark drafter (MiniCPM5 GGUF)\n"
            "  --no-spec                       Disable automatic & explicit speculative decoding\n"
            "  --spec-k N                      Max draft tokens per round\n"
            "  --spec-adaptive                 Auto-shrink spec_k / fall back to B=1 on low-acceptance >=2K ctx\n"
            "  --draft-conf F                  DFLASH-2 confidence threshold (default 0.35)\n"
            "  --spec-tree                     Enable speculative tree verification\n"
            "  --tree-max-nodes N              Max tree nodes (default 12)\n"
            "  --tree-branch-thresh F          Tree branch probability threshold (default 0.14)\n"
            "\n"
            "Runtime, Context & Power:\n"
            "  --threads N, -t N               Worker threads (default: all fast cores)\n"
            "  --ctx N, -c N                   Context length (default 4096)\n"
            "  --kv-k8v4                       Quantize KV cache to K8V4\n"
            "  --kv-k4v4                       Quantize KV cache to native K4V4 (Q4_0 K + Q4_0 V, -47%% K BW, 12 KiB/blk)\n"
            "  --kv-sparse-k N                 Sink(32)+Recent(256)+Quest/QSA/BinKV Top-K tokens (e.g. 256; 0=dense)\n"
            "  --kv-binkv                      TARKH-BinKV v2 (Q8xK1: INT8 rotated Q x 1-bit FWHT H-BCQ1 K) exact sparse KV (default K=256)\n"
            "  --kv-binkv-q4                   TARKH-BinKV v2.1 (Q4xK1: 4-bit symmetric rotated Q x 1-bit RHT-FWHT H-BCQ1 K) exact sparse KV (default K=256)\n"
            "  --kv-binkv-adaptive             Entropy-guided layer-adaptive BinKV-Q4 budget (-31%% attended KV, lower RevKL)\n"
            "  --moe-coprune K                 Opt-in LuckySpec CoPrune Eq.4 verify pruning (e.g. 6 -> -21%% unique experts, 100%% root)\n"
            "  --kv-mflash                     Enable TARKH-MFlashKV-Edge (16-tok 4K-aligned cold KV + Exact-LRU hot RAM pool; env QUANTA_MFLASH_KV=0|1)\n"
            "  --kv-mflash-prerope             Enable MFlashKV-Edge v3 Pre-RoPE bounded-frame keys (auto >256K; env QUANTA_MFLASH_PREROPE=0|1)\n"
            "  --no-kv-mflash                  Disable automatic TARKH-MFlashKV-Edge\n"
            "  --kv-mflash-hot-blocks N        Exact-LRU hot blocks/layer for MFlashKV-Edge (default 512 = 8,192 tok/L; env QUANTA_MFLASH_HOT_BLOCKS)\n"
            "  --prefill-drop-cold             MADV_DONTNEED cold MoE/PLE pages after prefill chunks\n"
            "  --kv-spill-dir <dir>            Enable SSD/UFS paged KV offload\n"
            "  --kv-cache-dir <dir>            Enable persistent disk KV prefix cache (.kvcache; env QUANTA_KV_CACHE_DIR)\n"
            "  --think                         Enable <think> reasoning mode\n"
            "  --power-mode eco|sweetspot|max  Power/thread/duty profile\n"
            "  --compute-mode cpu|hybrid|auto  Phase-split compute (default: auto; GPU prefill on UMA + CPU decode)\n"
            "  --vk-fp32                       Force Vulkan 1.1 FP32 prefill shaders (A/B test vs FP16)\n"
            "  --vk-decode / --no-vk-decode    Auto-enabled on capable Vulkan 1.2 GPUs after 2ms 0-ULP canary (or TARKH_NO_VK=1)\n"
            "  --bench-report                  Emit privacy-safe tarkh-bench-report-v2 JSON after benchmark run\n"
            "  --log-progress, --live-stats    Emit live periodic tok/s progress on stderr during HTTP generation\n"
            "  --log-progress-ms N             Live progress interval in ms (default 1000, clamped 200..30000; implies --log-progress)\n"
            "  --cpu-duty-pct 30..100          Inter-step CPU duty cycle\n"
            "  --thermal-cap-c C               Thermal ceiling in Celsius\n"
            "  --doctor, --calibrate [--json]  2s hardware audit: RAM GB/s, Vulkan/CPU mode & best v2.1 model tier\n");
        return show_help ? 0 : 1;
    }

    if (opts.kv_binkv && opts.kv_sparse_k <= 0) {
        opts.kv_sparse_k = 256;
        kv_sparse_k = 256;
    }
    if (kv_cache_dir.empty()) {
        kv_cache_dir = qc::kv_disk_env_dir();
    }
    if (opts.kv_spill_dir.empty()) {
        if (const char * sp_env = std::getenv("QUANTA_KV_SPILL_DIR"); sp_env && sp_env[0] != '\0') {
            opts.kv_spill_dir = sp_env;
        }
    }

    if (repack_q4_inplace || unpack_q4_inplace) {
        {
            int mfd = ::open(model_path.c_str(), O_RDONLY);
            char magic[8] = {};
            if (mfd >= 0) {
                const ssize_t rd = ::pread(mfd, magic, 8, 0);
                if (rd >= 4 && std::memcmp(magic, "DF2P", 4) == 0) {
                    ::close(mfd);
                    return qc::Qwen4Dflash2Drafter::repack_inplace(model_path, unpack_q4_inplace);
                }
                if (rd == 8 && std::memcmp(magic, "QE3Q4001", 8) == 0) {
                    ::close(mfd);
                    return qc::Qwen4Eagle3Drafter::repack_inplace(model_path, unpack_q4_inplace);
                }
                ::close(mfd);
            }
        }
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        struct Job { size_t foff; int rows; int cols; size_t row_bytes; };
        std::vector<Job> jobs;
        bool already_packed = false;
        size_t orig_size = 0;
        {
            qc::GgufFile g;
            g.open(model_path);
            already_packed = g.has_prepacked_q4_4r();
            orig_size = g.file_size();
            for (const auto & [name, t] : g.tensors()) {
                if (!qc::GgufFile::is_prepack_q4_4r_target(name, t)) continue;
                jobs.push_back({g.tensor_file_offset(t), static_cast<int>(t.ne[1]), static_cast<int>(t.ne[0]), t.row_bytes()});
            }
        }
        if (repack_q4_inplace && already_packed) {
            std::printf("quanta_core: %s is ALREADY pre-packed TileQ4_0_4r (%zu tensors).\n", model_path.c_str(), jobs.size());
            return 0;
        }
        if (unpack_q4_inplace && !already_packed) {
            std::printf("quanta_core: %s is NOT pre-packed (standard GGUF).\n", model_path.c_str());
            return 0;
        }
        int fd = ::open(model_path.c_str(), O_RDWR);
        if (fd < 0) { std::perror("open O_RDWR"); return 1; }
        std::vector<uint8_t> buf;
        std::vector<qc::TileQ4_0_4r> tmp_p;
        std::vector<uint8_t> tmp_u;
        size_t total_bytes = 0;
        for (const auto & j : jobs) {
            const size_t gbytes = 4 * j.row_bytes;
            buf.resize(gbytes);
            for (int r = 0; r < j.rows; r += 4) {
                const off_t off = static_cast<off_t>(j.foff + static_cast<size_t>(r) * j.row_bytes);
                if (::pread(fd, buf.data(), gbytes, off) != static_cast<ssize_t>(gbytes)) {
                    std::fprintf(stderr, "repack pread failed at off=%lld\n", (long long) off);
                    ::close(fd); return 1;
                }
                if (repack_q4_inplace) qc::PackedQ4_0::pack_4rows_inplace(buf.data(), j.cols, tmp_p);
                else                   qc::PackedQ4_0::unpack_4rows_inplace(buf.data(), j.cols, tmp_u);
                if (::pwrite(fd, buf.data(), gbytes, off) != static_cast<ssize_t>(gbytes)) {
                    std::fprintf(stderr, "repack pwrite failed at off=%lld\n", (long long) off);
                    ::close(fd); return 1;
                }
            }
            total_bytes += static_cast<size_t>(j.rows) * j.row_bytes;
        }
        if (repack_q4_inplace) {
            qc::GgufFile::PrepackFooter ft {};
            std::memcpy(ft.magic, "Q4PACK4R", 8);
            ft.version = 1;
            ft.n_tensors = static_cast<uint32_t>(jobs.size());
            ft.orig_size = static_cast<uint64_t>(orig_size);
            ft.magic_tail = 0x51345041434B3452ull;
            if (::pwrite(fd, &ft, sizeof(ft), static_cast<off_t>(orig_size)) != static_cast<ssize_t>(sizeof(ft))) {
                std::perror("pwrite footer"); ::close(fd); return 1;
            }
        } else {
            const off_t new_sz = static_cast<off_t>(orig_size - sizeof(qc::GgufFile::PrepackFooter));
            if (::ftruncate(fd, new_sz) != 0) { std::perror("ftruncate"); ::close(fd); return 1; }
        }
        ::fsync(fd);
        ::close(fd);
        double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("quanta_core: %s %zu dense Q4_0 tensors (%.2f MiB) in-place in %.2fs (0 extra RAM, +32B footer)\n",
                    repack_q4_inplace ? "PRE-PACKED TileQ4_0_4r" : "UNPACKED back to standard GGUF",
                    jobs.size(), total_bytes / 1048576.0, dt);
        return 0;
    }

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    // First-principles Power Mode & Hardware Topology resolution shared by .tarkh & .gguf.
    // Explicit -t / --threads and --threads-batch / --cpu-duty-pct ALWAYS take precedence!
    const qc::CpuTopologySummary host_topo = qc::detect_cpu_topology();
    const int default_fast_cpus = std::max(1, host_topo.fast_physical_cores);
    int active_threads_req = threads_set ? threads : host_topo.recommended_decode_threads;
    int active_prefill_req = threads_batch_set
        ? std::max(active_threads_req > 0 ? active_threads_req : 1, threads_batch)
        : (threads_set ? active_threads_req : host_topo.recommended_prefill_threads);
    if (power_mode_set) {
        const int base_t = (threads_set && threads > 0) ? threads : host_topo.recommended_decode_threads;
        const auto pm = qc::resolve_power_mode(opts.power_mode, base_t);
        opts.power_mode = pm.mode;
        if (!cpu_duty_set) opts.cpu_duty_pct = pm.duty_pct;
        if (!threads_set) {
            active_threads_req = pm.threads;
            if (!threads_batch_set) {
                active_prefill_req = (pm.mode == "eco")
                    ? pm.threads
                    : std::max(pm.threads, host_topo.recommended_prefill_threads);
            }
        }
    }
    // Allocate full worker capacity for adaptive prefill/decode scaling (and live `/power` in --cli).
    const int pool_init_threads = (cli_mode && !threads_set)
        ? std::max(default_fast_cpus, active_prefill_req)
        : std::max(active_threads_req, active_prefill_req);
    auto apply_cli_pool_threads = [&](qc::ThreadPool & p) {
        if (active_threads_req > 0 && active_prefill_req > active_threads_req) {
            p.set_adaptive_batch_threads(active_threads_req, active_prefill_req);
            std::fprintf(stderr,
                "[pool] adaptive %s threading active: %dT prefill / %dT decode (fast=%dP, little=%d)\n",
                qc::cpu_topology_class_name(host_topo.topology_class),
                p.batch_prefill_threads(), p.batch_decode_threads(),
                host_topo.fast_physical_cores, host_topo.little_cores);
        } else if (cli_mode && !threads_set && active_threads_req > 0 && active_threads_req < p.max_threads()) {
            p.set_active_threads(active_threads_req);
        }
    };

    qc::TarkhSteerRuntime steer_rt;
    auto setup_steer_for = [&](auto & target_eng, const std::string & mpath, int hidden_size) {
        std::string sp = steer_path;
        bool explicit_sp = !sp.empty();
        if (sp.empty()) sp = qc::TarkhSteerRuntime::discover_sidecar(mpath);
        if (sp.empty()) return;
        try {
            steer_rt.load(sp, hidden_size, /*verify_sha256=*/true);
            if (steer_strength_set) steer_rt.set_strength(steer_strength);
            steer_rt.set_enabled(steer_enable);
            target_eng.set_steer(&steer_rt);
            const auto si = steer_rt.info();
            std::fprintf(stderr,
                "[tarkh-steer] loaded %s (%s, %d/%d layers, H=%d, state=%s, strength=%.2f)\n",
                si.path.c_str(), si.name.c_str(), si.layers_steered, si.num_layers, si.hidden_size,
                si.enabled ? "ON (opt-in)" : "OFF (standby)", static_cast<double>(si.strength));
        } catch (const std::exception & ex) {
            if (explicit_sp) throw;
            std::fprintf(stderr, "[tarkh-steer] WARNING: ignoring sidecar %s: %s\n", sp.c_str(), ex.what());
        }
    };

    // Auto-detect native .tarkh ("TARKH001") model file or folder containing *.tarkh
    const std::string tarkh_path = resolve_tarkh_model_path(model_path);
    if (!tarkh_path.empty()) {
        try {
            const std::string fdir = qc::tarkh::dir_of_path(tarkh_path);
            const std::string cfg_path = fdir + "/config.json";
            qc::tarkh::DenseConfig fcfg{};
            std::string raw_model_type;
            uint64_t tarkh_file_bytes = 0;
            std::string tarkh_quant_label = "TARKH v1";
            std::string tarkh_format_str = "TARKH001";
            {
                qc::tarkh::TarkhFile probe_hdr(tarkh_path, /*verify_hashes=*/false);
                tarkh_file_bytes = static_cast<uint64_t>(probe_hdr.file_size());
                tarkh_quant_label = infer_tarkh_quant_label(probe_hdr);
                tarkh_format_str = (probe_hdr.version() >= 2) ? "TARKH002" : "TARKH001";
                auto extract_mt = [](std::string_view cfg_txt) -> std::string {
                    const qc::tarkh::JsonValue j = qc::tarkh::JsonParser(cfg_txt).parse();
                    if (const auto * v = j.find("model_type"); v && v->is_string() && !v->sval.empty()) return v->sval;
                    if (const auto * tc = j.find("text_config"); tc && tc->is_object()) {
                        if (const auto * v = tc->find("model_type"); v && v->is_string() && !v->sval.empty()) return v->sval;
                    }
                    return {};
                };
                if (probe_hdr.has_embedded_file("config.json")) {
                    const std::string_view cfg_sv = probe_hdr.embedded_file("config.json");
                    fcfg = qc::tarkh::parse_dense_config_str(cfg_sv);
                    raw_model_type = extract_mt(cfg_sv);
                } else if (qc::tarkh::file_exists(cfg_path)) {
                    const std::string cfg_txt = qc::tarkh::read_text_file(cfg_path);
                    fcfg = qc::tarkh::parse_dense_config_str(cfg_txt);
                    raw_model_type = extract_mt(cfg_txt);
                }
                if (raw_model_type.empty() && !probe_hdr.model_type().empty()) {
                    raw_model_type = probe_hdr.model_type();
                }
                if (raw_model_type.empty()) {
                    const qc::tarkh::JsonValue * jm = probe_hdr.meta_json().find("model");
                    const qc::tarkh::JsonValue * jc = (jm && jm->is_object()) ? jm->find("config") : nullptr;
                    const qc::tarkh::JsonValue * jmt = (jc && jc->is_object()) ? jc->find("model_type") : nullptr;
                    if (jmt && jmt->is_string()) raw_model_type = jmt->sval;
                }
                if (raw_model_type.empty()) {
                    std::fprintf(stderr, "[tarkh] FATAL: missing config.json / model_type next to or embedded in %s\n", tarkh_path.c_str());
                    return 1;
                }
            }
            const std::string mt = qc::telemetry_lower(raw_model_type);
            const bool is_inkling2_tarkh = (mt.find("inkling2") != std::string::npos);
            const bool is_qwen4_tarkh    = (mt.find("qwen4") != std::string::npos ||
                                            mt.find("qwen3_5_moe") != std::string::npos ||
                                            mt.find("minicpmo") != std::string::npos ||
                                            mt.find("minicpm_o") != std::string::npos);
            const bool is_nanbeige_tarkh = (mt.find("nanbeige") != std::string::npos);
            const bool is_minicpm5_tarkh = (mt.find("minicpm5") != std::string::npos);
            const bool is_dense_tarkh =
                (!is_qwen4_tarkh && !is_nanbeige_tarkh && !is_minicpm5_tarkh &&
                 (mt == "qwen3" || mt == "qwen2" || mt == "llama" ||
                  mt.find("qwen3") != std::string::npos ||
                  mt.find("qwen2") != std::string::npos ||
                  mt.find("llama") != std::string::npos));
            if (!is_dense_tarkh && !is_inkling2_tarkh && !is_qwen4_tarkh && !is_nanbeige_tarkh && !is_minicpm5_tarkh) {
                std::fprintf(stderr, "[tarkh] FATAL: unsupported model_type '%s' (supported: qwen4/minicpm5/inkling2/nanbeige/qwen3/qwen2/llama)\n",
                             raw_model_type.c_str());
                return 1;
            }

            if (!no_spec && spec_k != 0 && dflash2_path.empty() && eagle3_path.empty() && draft_model_path.empty() && dspark_path.empty()) {
                if (auto_discover_drafter(tarkh_path, mt, dflash2_path, eagle3_path, draft_model_path, &dspark_path)) {
                    spec_auto_attached = true;
                    // Law #3 Qwen4 / MiniCPM-o 5.5 DSpark & DFlash-2 defaults:
                    // - MiniCPM-o 5.5 DSpark: k=3, pmin=0.55 (1 single hot_lm_head pass + -40% MoE verify BW -> +13-17% vs k=5!)
                    // - Qwen4 (HC=4) DFlash-2: spec_k=7; MiniCPM-o DFlash-2: spec_k=4, draft_conf=0.35.
                    if (is_qwen4_tarkh && !dspark_path.empty()) {
                        if (!dspark_k_set && !spec_k_set) { spec_k = 3; dspark_k = 3; }
                        if (!dspark_pmin_set && !draft_conf_set) { draft_conf = 0.55f; dspark_pmin = 0.55f; draft_conf_set = true; }
                    } else if (is_qwen4_tarkh && !dflash2_path.empty()) {
                        const bool is_o55_mt = (mt.find("minicpmo") != std::string::npos ||
                                                mt.find("minicpm_o") != std::string::npos ||
                                                mt.find("minicpm-o") != std::string::npos);
                        if (!spec_k_set) { spec_k = is_o55_mt ? 4 : 7; }
                        if (!draft_conf_set) { draft_conf = 0.35f; draft_conf_set = true; }
                    }
                    // Law #3 MiniCPM5 DSpark defaults: k=4 (optimal SMMLA 4x4 latency + 41+ t/s 4-EN sweep), pmin=0.40
                    if (is_minicpm5_tarkh && !dspark_path.empty()) {
                        if (!dspark_k_set && !spec_k_set) { dspark_k = 4; dspark_k_set = true; }
                        if (!dspark_pmin_set && !draft_conf_set) { dspark_pmin = 0.40f; dspark_pmin_set = true; }
                    }
                }
            }

            auto make_tarkh_cli_cfg = [&](const std::string & arch, int max_ctx_val, bool k8v4_val,
                                         const qc::KvTelemetryInfo & kv_tel_val) -> qc::TarkhCliConfig {
                qc::TarkhCliConfig cc;
                cc.model_path = tarkh_path;
                cc.arch_name = arch;
                cc.quant_label = tarkh_quant_label;
                cc.model_bytes = tarkh_file_bytes;
                cc.max_ctx = max_ctx_val;
                cc.max_tokens = decode_steps_set ? std::max(1, decode_steps) : 1024;
                cc.kv_k8v4 = k8v4_val;
                cc.cli_think = cli_think;
                cc.spec_k = spec_k;
                cc.spec_min_p = spec_min_p;
                cc.draft_conf = draft_conf;
                cc.spec_tree = spec_tree;
                cc.tree_max_nodes = tree_max_nodes;
                cc.tree_branch_thresh = tree_branch_thresh;
                cc.lookup_max_t = opts.lookup_max_t;
                cc.dspark_k = dspark_k;
                cc.dspark_pmin = dspark_pmin;
                cc.power_mode = opts.power_mode;
                cc.cpu_duty_pct = opts.cpu_duty_pct;
                cc.thermal_cap_c = opts.thermal_cap_c;
                cc.kv_tel = kv_tel_val;
                return cc;
            };

            if (is_qwen4_tarkh) {
                // Parse optional --lora <path.gguf> without modifying arg parsing outside this block
                std::string tarkh_lora_path;
                for (int ai = 1; ai + 1 < argc; ++ai) {
                    if (std::strcmp(argv[ai], "--lora") == 0) {
                        tarkh_lora_path = argv[++ai];
                    }
                }

                // Anti-crash RAM ceiling guard for Qwen4 TARKH KV cache (supports 256K, --kv-k8v4, --kv-binkv-q4, --kv-spill-dir!)
                // Auto-enable BinKV-Q4 at ctx >= 16K unless explicitly disabled via QUANTA_AUTO_BINKV=0.
                const char * auto_bk_env = std::getenv("QUANTA_AUTO_BINKV");
                const bool auto_bk_ok = !(auto_bk_env && auto_bk_env[0] == '0');
                if (auto_bk_ok && !kv_sparse_k_explicit && opts.max_ctx >= 16384 && !opts.kv_binkv && opts.kv_sparse_k <= 0) {
                    opts.kv_binkv = true;
                    opts.kv_binkv_q4 = true;
                    opts.kv_sparse_k = 256;
                }
                bool spill_requested = !opts.kv_spill_dir.empty();
                const auto qprobe = qc::Qwen4ExpEngine::probe_tarkh_kv_metadata(tarkh_path);
                uint64_t mem_tot_mib = 0, mem_avail_mib = 0, swap_tot_mib = 0, swap_used_mib = 0;
                double rss_mib = 0.0;
                qc::read_memory_telemetry(mem_tot_mib, mem_avail_mib, swap_tot_mib, swap_used_mib, rss_mib);
                const int mf_env = qc::read_mflash_kv_env();
                bool mf_auto = false;
#if defined(__ANDROID__) || defined(__linux__) || defined(__APPLE__)
                // Auto-enable MFlashKV-Edge on <=17 GiB hosts (8/12/16 GB phones & Raspberry Pi 5 16 GB);
                // keep 32+ GB workstations in Full-RAM.
                mf_auto = (opts.max_ctx >= 32768) && opts.kv_binkv_q4 &&
                          (mem_tot_mib > 0 && mem_tot_mib <= 17408ULL);
#endif
                const bool mf_explicit_on = (mf_env == 1) || (!opts.kv_mflash_disable && opts.kv_mflash && mf_env != 0);
                const bool mf_want = (mf_env != 0) && !opts.kv_mflash_disable &&
                    (mf_explicit_on || mf_auto);
                if (mf_want) opts.kv_mflash = true;
                bool paged_spill_requested = spill_requested && !mf_want;
                constexpr uint64_t kMiB = 1024ULL * 1024ULL;
                int safe_ram_ctx = opts.max_ctx;
                uint64_t est_kv_bpt = 0ULL;
                if (mem_tot_mib > 0) {
                    qc::KvRamBudgetInput kin;
                    kin.total_ram_bytes = mem_tot_mib * kMiB;
                    kin.active_weights_bytes = qc::estimate_tarkh_moe_resident_weights(qprobe.active_weights_bytes);
                    kin.evictable_mmap_avail_bytes = mem_avail_mib * kMiB;
                    kin.workspace_bytes = 384ULL * kMiB;
                    const int binkv_per_head = (qprobe.head_dim <= 128) ? 20 : 36;
                    const int qsa_extra = opts.kv_binkv
                        ? (qprobe.n_head_kv * binkv_per_head)
                        : ((opts.kv_sparse_k > 0) ? (4 * 34 + 34) : 0);
                    if (mf_want) {
                        const int env_hb = qc::read_mflash_hot_blocks_env();
                        const int eff_hb = (env_hb >= 8)
                            ? env_hb
                            : ((opts.kv_mflash_hot_blocks >= 8) ? opts.kv_mflash_hot_blocks : qc::MFlashKvStore::kDefaultHotBlocks);
                        const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(
                            qprobe.n_head_kv, qprobe.head_dim, opts.kv_k8v4);
                        const uint64_t mf_fixed_ram = static_cast<uint64_t>(qprobe.n_full) *
                                                      static_cast<uint64_t>(eff_hb) *
                                                      static_cast<uint64_t>(blk_stride);
                        kin.workspace_bytes += mf_fixed_ram;
                        kin.kv_bytes_per_token = std::max<uint64_t>(
                            64ULL, static_cast<uint64_t>(qprobe.n_full) * static_cast<uint64_t>(qsa_extra));
                    } else {
                        kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                            qprobe.n_full, qprobe.n_head_kv, qprobe.head_dim,
                            opts.kv_k8v4 && !paged_spill_requested, /*is_fp16=*/false, qsa_extra);
                    }
                    est_kv_bpt = kin.kv_bytes_per_token;
                    kin.model_max_ctx = std::max(qprobe.model_max_ctx, 262144);
#if defined(__ANDROID__)
                    kin.is_android = true;
#else
                    kin.is_android = false;
#endif
                    const auto kbud = qc::compute_max_safe_ram_ctx(kin);
                    safe_ram_ctx = kbud.max_safe_ram_ctx;
                    // Adaptive RAM->UFS PagedKV guard: if RAM is tight at 64K-256K and MFlashKV is not active
                    // and a writable --kv-cache-dir is configured, engage PagedKV spill instead of clamping max_ctx!
                    if (!paged_spill_requested && !mf_want && opts.max_ctx > kbud.max_safe_ram_ctx &&
                        opts.max_ctx >= 65536 && !kv_cache_dir.empty()) {
                        opts.kv_spill_dir = kv_cache_dir + "/spill";
                        paged_spill_requested = true;
                        std::fprintf(stderr,
                            "[tarkh-kv] Adaptive RAM->UFS PagedKV auto-enabled at ctx=%d > max_safe_ram_ctx=%d (spill=%s)\n",
                            opts.max_ctx, kbud.max_safe_ram_ctx, opts.kv_spill_dir.c_str());
                    }
                    if (!paged_spill_requested) {
                        if (opts.max_ctx > kbud.max_safe_ram_ctx) {
                            if (qc::tarkh_ctx_guard_enabled()) {
                                std::fprintf(stderr,
                                    "[tarkh-guard] WARNING: requested --ctx %d exceeds max_safe_ram_ctx=%d "
                                    "(arch=qwen4_tarkh, RAM=%llu MiB, MemAvail=%llu MiB, est_res_weights=%.0f MiB, kv=%.1f KiB/tok); "
                                    "clamping ctx to %d to prevent OOM/LMKD crash. Pass --kv-spill-dir <dir> for SSD/UFS offload.\n",
                                    opts.max_ctx, kbud.max_safe_ram_ctx,
                                    static_cast<unsigned long long>(mem_tot_mib),
                                    static_cast<unsigned long long>(mem_avail_mib),
                                    static_cast<double>(kin.active_weights_bytes) / static_cast<double>(kMiB),
                                    static_cast<double>(kin.kv_bytes_per_token) / 1024.0,
                                    kbud.max_safe_ram_ctx);
                                opts.max_ctx = kbud.max_safe_ram_ctx;
                            } else {
                                std::fprintf(stderr,
                                    "[tarkh-guard] bypassed via TARKH_CTX_GUARD=0: keeping --ctx %d (arch=qwen4_tarkh, max_safe_ram_ctx=%d)\n",
                                    opts.max_ctx, kbud.max_safe_ram_ctx);
                            }
                        }
                        opts.kv_ram_hot_tokens = opts.max_ctx;
                    } else {
                        // Recompute hot-page ceiling using PagedKV Q8_0 K+V footprint so hot RAM pages never OOM
                        kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                            qprobe.n_full, qprobe.n_head_kv, qprobe.head_dim,
                            /*kv_k8v4=*/false, /*is_fp16=*/false, qsa_extra);
                        const auto pbud = qc::compute_max_safe_ram_ctx(kin);
                        const int hot_ceiling = std::max(512, std::min(opts.max_ctx, pbud.max_safe_ram_ctx));
                        int eff_hot = kv_hot_tokens_set
                            ? std::clamp(opts.kv_ram_hot_tokens, 512, hot_ceiling)
                            : hot_ceiling;
                        eff_hot = std::max(512, (eff_hot / 512) * 512);
                        opts.kv_ram_hot_tokens = eff_hot;
                        std::fprintf(stderr,
                            "[tarkh-kv] SSD/UFS KV offload enabled: dir=%s ctx=%d kv_hot_tokens=%d "
                            "(max_safe_ram_ctx=%d, kv=%.1f KiB/tok, cold_q4=%d)\n",
                            opts.kv_spill_dir.c_str(), opts.max_ctx, opts.kv_ram_hot_tokens,
                            pbud.max_safe_ram_ctx, static_cast<double>(kin.kv_bytes_per_token) / 1024.0,
                            opts.kv_cold_q4 ? 1 : 0);
                    }
                }

                qc::ThreadPool pool(pool_init_threads);
                apply_cli_pool_threads(pool);
                qc::Qwen4ExpEngine eng(tarkh_path, pool, opts, verify_tarkh);

                if (!tarkh_lora_path.empty()) {
                    const size_t n_lora = eng.load_dense_lora_q8(tarkh_lora_path);
                    std::fprintf(stderr, "[%s] loaded DenseLoRA Q8_0 sidecar %s (%zu pairs, %.2f MiB)\n",
                                 eng.log_tag(), tarkh_lora_path.c_str(), n_lora, eng.dense_lora_bytes() / 1048576.0);
                }

                // Multilingual Frequency-Ranked HotVocabHead (`--hot-head` or reuse `--mtp-hot-vocab`)
                const std::string q4_hot_path = !hot_head_path.empty() ? hot_head_path : opts.mtp_hot_vocab_path;
                if (!q4_hot_path.empty() && opts.hot_head_tau > 0.0f) {
                    std::vector<int32_t> sl;
                    if (qc::tarkh::load_hot_vocab_bin(q4_hot_path, sl, 32768) ||
                        qc::Eagle3Drafter::load_shortlist_only(q4_hot_path, sl)) {
                        if (eng.set_hot_head_tarkh(sl, opts.hot_head_tau, 16384, 32768)) {
                            std::fprintf(stderr, "[%s] packed HotVocabHead (%d hot rows from %s, tau=%.2f)\n",
                                         eng.log_tag(), eng.hot_head_tarkh_size(), q4_hot_path.c_str(), opts.hot_head_tau);
                        }
                    }
                }

                // Drop-in EAGLE-3 Tree Drafter (--eagle3), DSpark Drafter (--dspark), DFLASH-2 Block-Diffusion Drafter (--dflash2), OR Native MTP Drafter (--draft-model)!
                qc::Qwen4Eagle3Drafter e3;
                qc::Qwen4Dflash2Drafter df2;
                qc::MiniCpm5DsparkDrafter q4_dspark;
                qc::GgufFile mtp_aux;
                qc::Qwen4MtpDrafter mtp;
                if (!dspark_path.empty() && dspark_path != "off" && spec_k > 0) {
                    // Law #3 Pareto default for MiniCPM-o 5.5 DSpark-Q4: k=3, pmin=0.55
                    // (1 single hot_lm_head pass + -40% MoE verify BW vs k=5; aligned with server/Desktop/Android/iOS).
                    spec_k = dspark_k_set ? dspark_k : (spec_k_set ? spec_k : 3);
                    draft_conf = dspark_pmin_set ? dspark_pmin : (draft_conf_set ? draft_conf : 0.55f);
                    const auto tds0 = Clock::now();
                    if (q4_dspark.load(dspark_path, eng, pool, /*use_q4=*/true)) {
                        const double ds_s = std::chrono::duration<double>(Clock::now() - tds0).count();
                        std::fprintf(stderr,
                            "[%s] loaded DSpark drafter %s in %.2fs (L=%d, B=%d, spec_k=%d, pmin=%.2f, hot_v=%d, mem=%.1f MiB)\n",
                            eng.log_tag(), dspark_path.c_str(), ds_s, q4_dspark.num_layers(), q4_dspark.block_size(),
                            spec_k, draft_conf, q4_dspark.hot_vocab_size(), q4_dspark.model_mem_mib());
                    } else {
                        std::fprintf(stderr, "[%s] WARN: failed to load DSpark drafter %s\n", eng.log_tag(), dspark_path.c_str());
                    }
                } else if (!eagle3_path.empty() && spec_k > 0) {
                    if (!spec_k_set) spec_k = 5;
                    const auto te0 = Clock::now();
                    if (e3.load(eagle3_path, eng.tok_embd_tensor(), eng.output_tensor(), pool, eng.max_ctx(),
                                [&eng](int32_t tid, float * dst) { eng.read_tok_embd(tid, dst); })) {
                        eng.set_df2_taps(e3.tap_layers(), /*block_input=*/false);
                        const double e3_s = std::chrono::duration<double>(Clock::now() - te0).count();
                        std::fprintf(stderr,
                            "[%s] loaded EAGLE-3 drafter %s in %.2fs (S=%d, taps=%d, tree=%d, spec_k=%d, prepack=%d)\n",
                            eng.log_tag(), eagle3_path.c_str(), e3_s, e3.shortlist_size(), e3.n_taps(),
                            tree_max_nodes, spec_k, e3.prepacked() ? 1 : 0);
                        // Keep 0-ULP exact_lm_head_batch (tau=0) by default (Law #1: heuristic tau=7.0 flipped a greedy token
                        // on Qwen4 v2.0 JSON and regressed speed on compact TVQ3 lm_head). Pack HotVocabHead only on explicit --hot-head-tau > 0.
                        if (opts.hot_head_tau > 0.0f && q4_hot_path.empty() && !eng.vk_decode_active()) {
                            if (eng.set_hot_head_tarkh(e3.shortlist(), opts.hot_head_tau, 16384, 32768)) {
                                std::fprintf(stderr, "[%s] packed Hot-%d TARKH lm_head from EAGLE-3 shortlist (tau=%.2f)\n",
                                             eng.log_tag(), eng.hot_head_tarkh_size(), opts.hot_head_tau);
                            }
                        }
                    } else {
                        std::fprintf(stderr, "[%s] WARN: failed to load EAGLE-3 drafter %s\n", eng.log_tag(), eagle3_path.c_str());
                    }
                } else if (!dflash2_path.empty() && spec_k > 0) {
                    // Tarkh-Spec v3.2 Law #3 default: Qwen4 (HC=4) spec_k=7 (Hazard-K*(0..7)), MiniCPM-o 5.5 (HC=1, 3L) spec_k=4.
                    if (!spec_k_set) spec_k = (eng.config().hc_count > 1 ? 7 : 4);
                    if (!draft_conf_set) draft_conf = 0.35f;
                    const auto td0 = Clock::now();
                    const int q4_df2_v = df2_vocab_set ? df2_vocab : 0;
                    const bool force_full_df2 = (df2_vocab_set && df2_vocab == 0);
                    auto q4_head_fn = [&eng](int32_t tid, float * dst) { eng.decode_lm_head_row_tarkh(tid, dst); };
                    if (force_full_df2) eng.ensure_tarkh_mtp_tensors(false, true);
                    if (df2.load(dflash2_path, eng.tok_embd_tensor(), eng.output_tensor(), pool, q4_df2_v,
                                 [&eng](int32_t tid, float * dst) { eng.read_tok_embd(tid, dst); },
                                 q4_head_fn, force_full_df2)) {
                        // Law #3 automatic tap alignment: Qwen4 (HC=4) uses block-input (post-HC-mix cur_),
                        // while standard residual HC=1 models (MiniCPM-o 5.5 / Qwen3.5-MoE) have no HC mixer
                        // so cur_ is post-input_layernorm; default them to raw residual output (`!blk_in`).
                        const bool blk_in = draft_tap_set
                            ? (draft_tap == "block-input" || draft_tap == "block_input" || draft_tap == "block")
                            : (eng.config().hc_count > 1);
                        eng.set_df2_taps(df2.tap_layers(), blk_in);
                        int hot_packed = df2.packed_draft_vocab();
                        if (!q4_hot_path.empty() && !force_full_df2 && (!df2.has_embedded_shortlist() || df2_vocab_set)) {
                            std::vector<int32_t> sl;
                            if (qc::tarkh::load_hot_vocab_bin(q4_hot_path, sl, 32768) ||
                                qc::Eagle3Drafter::load_shortlist_only(q4_hot_path, sl)) {
                                hot_packed = df2.load_hot_vocab_ids(sl, q4_df2_v);
                                eng.set_exact_probe_ids(sl);
                            } else {
                                hot_packed = df2.load_hot_vocab(q4_hot_path, q4_df2_v);
                            }
                        } else if (df2.has_embedded_shortlist()) {
                            eng.set_exact_probe_ids(df2.embedded_shortlist());
                            // Keep 0-ULP exact_lm_head_batch (tau=0) by default (Law #1: heuristic tau=7.0 flipped a greedy token
                            // on Qwen4 v2.0 JSON and regressed speed on compact TVQ3 lm_head). Pack HotVocabHead only on explicit --hot-head-tau > 0.
                            if (opts.hot_head_tau > 0.0f && q4_hot_path.empty() && !eng.vk_decode_active()) {
                                if (eng.set_hot_head_tarkh(df2.embedded_shortlist(), opts.hot_head_tau, 16384, 32768)) {
                                    std::fprintf(stderr, "[%s] packed Hot-%d TARKH lm_head from DFlash2 shortlist (tau=%.2f)\n",
                                                 eng.log_tag(), eng.hot_head_tarkh_size(), opts.hot_head_tau);
                                }
                            }
                        }
                        if (df2.packed_draft_vocab() > 0) {
                            df2.detach_output_w();
                            eng.release_tarkh_mtp_out();
                        }
                        if (eng.vk_decode_active()) {
                            df2.attach_vk_decode(&eng.vk_decode());
                        }
                        const double df2_s = std::chrono::duration<double>(Clock::now() - td0).count();
                        const bool ms16_auto = (!spec_k_set && df2.block_size() >= 16);
                        std::fprintf(stderr,
                            "[%s] loaded DFlash2 drafter %s in %.2fs (L=%d, B=%d, spec_k=%d%s, conf=%.2f, hot_v=%d, emb_sl=%d, vk=%d)\n",
                            eng.log_tag(), dflash2_path.c_str(), df2_s, df2.num_layers(), df2.block_size(), spec_k,
                            ms16_auto ? "->auto-ms16[7..15]" : "", draft_conf, hot_packed,
                            df2.has_embedded_shortlist() ? static_cast<int>(df2.embedded_shortlist().size()) : 0,
                            df2.vk_active() ? 1 : 0);
                    } else {
                        eng.release_tarkh_mtp_out();
                        std::fprintf(stderr, "[%s] WARN: failed to load DFlash2 drafter %s\n", eng.log_tag(), dflash2_path.c_str());
                    }
                } else if (!draft_model_path.empty() && spec_k > 0) {
                    if (!spec_min_p_set) spec_min_p = 0.35f;
                    const auto tm0 = Clock::now();
                    mtp_aux.open(draft_model_path);
                    const uint64_t want_h = static_cast<uint64_t>(eng.config().n_embd);
                    const uint64_t want_v = static_cast<uint64_t>(eng.config().n_vocab);
                    const qc::TensorInfo * emb_t = mtp_aux.find("token_embd.weight");
                    const qc::TensorInfo * out_t = mtp_aux.find("output.weight");
                    const bool emb_ok = (emb_t != nullptr && emb_t->ne[0] == want_h && emb_t->ne[1] >= want_v);
                    const bool out_ok = (out_t != nullptr && out_t->ne[0] == want_h && out_t->ne[1] == want_v);
                    if (!emb_ok || !out_ok) {
                        eng.ensure_tarkh_mtp_tensors(!emb_ok, !out_ok);
                        if (!emb_ok) emb_t = eng.tok_embd_tensor();
                        if (!out_ok) out_t = eng.output_tensor();
                    }
                    if (!emb_t || !out_t) {
                        std::fprintf(stderr, "[tarkh-qwen4] WARN: unable to bind tok_embd/output for MTP drafter %s; disabling MTP.\n",
                                     draft_model_path.c_str());
                    } else {
                        mtp.load(draft_model_path, emb_t, out_t, pool, eng.max_ctx(),
                                 eng.config().rms_eps, eng.config().rope_theta, eng.config().n_rot,
                                 opts.mtp_draft_vocab, opts.mtp_k, opts.mtp_hot_vocab_path);
                        const double mtp_s = std::chrono::duration<double>(Clock::now() - tm0).count();
                        std::fprintf(stderr,
                            "[tarkh-qwen4] loaded native MTP drafter %s in %.2fs (spec_k=%d, min_p=%.2f, mtp_k=%d, hot_v=%d, packed=%zu, synth_eo=%d/%d)\n",
                            draft_model_path.c_str(), mtp_s, spec_k, spec_min_p, mtp.expert_used_count(),
                            mtp.hot_vocab_size(), mtp.packed_count(), emb_ok ? 0 : 1, out_ok ? 0 : 1);
                    }
                }

                qc::Qwen4Vision srv_vision;
                // Law #3 auto-discovery for native vision mmproj next to model.tarkh
                if (mmproj_path.empty()) {
                    const auto slash = tarkh_path.find_last_of("/\\");
                    const std::string mdir = (slash == std::string::npos) ? "." : tarkh_path.substr(0, slash);
                    const bool is_o55_mt = (mt.find("minicpmo") != std::string::npos ||
                                            mt.find("minicpm_o") != std::string::npos ||
                                            mt.find("minicpm-o") != std::string::npos);
                    if (DIR * d = ::opendir(mdir.c_str())) {
                        std::string best_v;
                        int best_score = -1;
                        while (struct dirent * ent = ::readdir(d)) {
                            const std::string raw_fn = ent->d_name;
                            const std::string fn = qc::telemetry_lower(raw_fn);
                            if (fn.size() < 6 || fn.substr(fn.size() - 5) != ".gguf") continue;
                            if (is_o55_mt) {
                                if (fn.find("minicpm") == std::string::npos) continue;
                                if (fn.find("vision") == std::string::npos && fn.find("mmproj") == std::string::npos) continue;
                                int sc = (fn.find("pad32") != std::string::npos && fn.find("q8") != std::string::npos) ? 45 :
                                         ((fn.find("q8") != std::string::npos) ? 30 :
                                         ((fn.find("q4") != std::string::npos || fn.find("q5") != std::string::npos || fn.find("q6") != std::string::npos) ? 20 : 10));
                                if (sc > best_score) { best_score = sc; best_v = mdir + "/" + raw_fn; }
                            } else {
                                if (fn.find("mmproj") == std::string::npos && fn.find("vision") == std::string::npos) continue;
                                if (fn.find("minicpm") != std::string::npos) continue;
                                if (fn.find("qwen4") == std::string::npos && fn.find("qwen3") == std::string::npos) continue;
                                int sc = (fn.find("q8") != std::string::npos) ? 30 : 10;
                                if (sc > best_score) { best_score = sc; best_v = mdir + "/" + raw_fn; }
                            }
                        }
                        ::closedir(d);
                        if (!best_v.empty()) {
                            mmproj_path = best_v;
                            std::fprintf(stderr, "[%s] auto-discovered native vision mmproj: %s\n", eng.log_tag(), mmproj_path.c_str());
                        }
                    }
                }
                if (!mmproj_path.empty()) {
                    const bool is_o55_mt = (mt.find("minicpmo") != std::string::npos ||
                                            mt.find("minicpm_o") != std::string::npos ||
                                            mt.find("minicpm-o") != std::string::npos);
                    if (server_mode) {
                        // Tarkh v2.5: Lazy-load + 60s RAM-safe warm TTL (universal ARM64 NEON FP16 + i8mm/dotprod)
                        srv_vision.configure_lazy(mmproj_path, image_max_pixels);
                        if (srv_vision.is_minicpmo5() != is_o55_mt) {
                            std::fprintf(stderr,
                                "[%s] WARNING: rejecting incompatible vision mmproj '%s' (proj=%s) for model_type='%s'!\n",
                                eng.log_tag(), mmproj_path.c_str(), srv_vision.config().projector_type.c_str(), mt.c_str());
                            srv_vision.clear_lazy();
                        } else {
                            std::fprintf(stderr,
                                "[%s] armed lazy native vision mmproj %s (proj=%s, warm_ttl=60s)\n",
                                eng.log_tag(), mmproj_path.c_str(), srv_vision.config().projector_type.c_str());
                        }
                    } else {
                        auto tv0 = Clock::now();
                        srv_vision.load(mmproj_path, image_max_pixels);
                        if (srv_vision.is_minicpmo5() != is_o55_mt ||
                            srv_vision.config().projection_dim != eng.config().n_embd) {
                            std::fprintf(stderr,
                                "[%s] WARNING: rejecting incompatible vision mmproj '%s' (proj=%s, out=%d) for model_type='%s' (n_embd=%d)!\n",
                                eng.log_tag(), mmproj_path.c_str(), srv_vision.config().projector_type.c_str(),
                                srv_vision.config().projection_dim, mt.c_str(), eng.config().n_embd);
                            srv_vision.clear_lazy();
                        } else {
                            double tv_s = std::chrono::duration<double>(Clock::now() - tv0).count();
                            std::fprintf(stderr,
                                "[%s] loaded native vision mmproj %s in %.2fs (proj=%s, L=%d, H=%d, patch=%d, merge=%d, out=%d, max_px=%lld)\n",
                                eng.log_tag(), mmproj_path.c_str(), tv_s, srv_vision.config().projector_type.c_str(),
                                srv_vision.config().n_layer, srv_vision.config().n_embd,
                                srv_vision.config().patch_size, srv_vision.config().spatial_merge_size,
                                srv_vision.config().projection_dim, static_cast<long long>(srv_vision.config().max_pixels));
                        }
                    }
                }

                const auto q4_load_done_tp = Clock::now();
                std::fprintf(stderr,
                    "[%s] ready: ctx=%d | compute=%s | k8v4=%d k4v4=%d kv_sparse=%s(%d%s) paged=%d mflash=%d | kv_ram=%.1f MiB | moe_spec_budget=%d coprune=%d | lora=%d | e3=%d df2=%d dspark=%d mtp=%d | vision=%d | lookup=%d\n",
                    eng.log_tag(), eng.max_ctx(), eng.compute_mode_summary().c_str(), eng.kv_k8v4_enabled() ? 1 : 0,
                    opts.kv_k4v4 ? 1 : 0,
                    format_kv_sparse_tag(eng.kv_binkv_enabled(), eng.kv_binkv_q4_enabled(), eng.kv_sparse_k(), "QSA"),
                    eng.kv_sparse_k(), opts.kv_binkv_adaptive ? ",adap" : "",
                    eng.paged_kv_enabled() ? 1 : 0, eng.mflash_kv_enabled() ? 1 : 0, eng.kv_ram_bytes() / 1048576.0,
                    opts.moe_spec_budget, opts.moe_coprune_k, eng.dense_lora_count(), e3.loaded() ? 1 : 0, df2.loaded() ? 1 : 0, q4_dspark.loaded() ? 1 : 0, mtp.loaded() ? 1 : 0, srv_vision.loaded() ? 1 : 0, opts.lookup_max_t);

                qc::KvTelemetryInfo kv_tel;
                kv_tel.max_safe_ram_ctx = safe_ram_ctx;
                kv_tel.kv_bytes_per_tok = (est_kv_bpt > 0ULL)
                    ? est_kv_bpt
                    : ((eng.max_ctx() > 0) ? (eng.kv_ram_bytes() / static_cast<uint64_t>(eng.max_ctx())) : 0ULL);
                kv_tel.kv_ram_mb = eng.kv_ram_bytes() / 1048576.0;
                kv_tel.kv_spill_enabled = eng.paged_kv_enabled() || eng.mflash_kv_enabled();
                kv_tel.kv_spill_dir = eng.mflash_kv_enabled() ? eng.mflash_kv_store().active_spill_dir() : opts.kv_spill_dir;
                kv_tel.kv_hot_tokens = eng.mflash_kv_enabled() ? eng.mflash_kv_store().hot_tokens() : opts.kv_ram_hot_tokens;
                setup_steer_for(eng, tarkh_path, eng.config().n_embd);
                if (!extract_steer_out.empty()) {
                    return qc::run_native_steer_extract(
                        eng, eng.tokenizer(), "qwen4_moe",
                        eng.config().n_layer, eng.config().n_embd, eng.config().n_vocab,
                        extract_steer_out, extract_steer_report, extract_target_kl);
                }
                if (!dump_logits_path.empty() || !compare_logits_path.empty()) {
                    return qc::run_native_kl_audit(
                        eng, eng.tokenizer(), eng.config().n_vocab,
                        dump_logits_path, compare_logits_path, kl_report_path);
                }

                if (cli_mode) {
                    if (!eng.has_tokenizer()) {
                        std::fprintf(stderr, "[tarkh-qwen4] FATAL: --cli requires an embedded or sidecar tokenizer\n");
                        return 1;
                    }
                    auto cc = make_tarkh_cli_cfg("qwen4exp", eng.max_ctx(), eng.kv_k8v4_enabled(), kv_tel);
                    if (q4_dspark.loaded()) {
                        cc.dspark_k = dspark_k_set ? dspark_k : (spec_k_set ? spec_k : 3);
                        cc.dspark_pmin = dspark_pmin_set ? dspark_pmin : (draft_conf_set ? draft_conf : 0.55f);
                    }
                    return qc::run_tarkh_cli<qc::Qwen4ExpEngine>(
                        eng, eng.tokenizer(), pool, cc, nullptr,
                        mtp.loaded() ? &mtp : nullptr,
                        df2.loaded() ? &df2 : nullptr,
                        e3.loaded() ? &e3 : nullptr,
                        q4_dspark.loaded() ? &q4_dspark : nullptr);
                }

                if (server_mode) {
                    if (port <= 0) port = 8080;
                    const std::string srv_key = resolve_server_api_key();
                    const int eff_srv_spec_k = q4_dspark.loaded()
                        ? (dspark_k_set ? dspark_k : (spec_k_set ? spec_k : 3))
                        : spec_k;
                    const float eff_srv_draft_conf = q4_dspark.loaded()
                        ? (dspark_pmin_set ? dspark_pmin : (draft_conf_set ? draft_conf : 0.55f))
                        : draft_conf;
                    qc::QuantaHttpServer<qc::Qwen4ExpEngine> server(
                        eng, eng.tokenizer(), alias, eng.max_ctx(), srv_key,
                        slot_save_path, nullptr, &pool, eff_srv_spec_k, spec_min_p,
                        mtp.loaded() ? &mtp : nullptr, opts.lookup_max_t,
                        df2.loaded() ? &df2 : nullptr, eff_srv_draft_conf, spec_tree, tree_max_nodes, tree_branch_thresh,
                        e3.loaded() ? &e3 : nullptr, q4_dspark.loaded() ? &q4_dspark : nullptr, 3.0f,
                        srv_vision.loaded() ? &srv_vision : nullptr,
                        opts.cpu_duty_pct, opts.thermal_cap_c, opts.power_mode, kv_tel, kv_cache_dir);
                    server.set_spec_auto(spec_auto_attached);
                    server.set_steer_runtime(&steer_rt);
                    server.set_live_progress(log_progress, log_progress_ms);
                    return server.run(host, port);
                }

                std::vector<int32_t> ids;
                std::vector<qc::Qwen4EncodedImage> cli_enc;
                std::vector<qc::Qwen4ExpEngine::ImageSpan> cli_mm_spans;
                if (!image_paths.empty()) {
                    if (!srv_vision.loaded()) {
                        std::fprintf(stderr, "[tarkh-qwen4] FATAL: --image specified without --mmproj <path.gguf>\n");
                        return 1;
                    }
                    if (!eng.has_tokenizer()) {
                        std::fprintf(stderr, "[tarkh-qwen4] FATAL: --image requires embedded or sidecar tokenizer\n");
                        return 1;
                    }
                    cli_enc.reserve(image_paths.size());
                    for (size_t k = 0; k < image_paths.size(); ++k) {
                        auto enc = srv_vision.encode_file(image_paths[k], pool);
                        std::fprintf(stderr, "[tarkh-qwen4-vision] image %zu/%zu %s: %dx%d -> %dx%d (grid %dx%d = %d tok) encoded in %.1f ms\n",
                                     k + 1, image_paths.size(), image_paths[k].c_str(),
                                     enc.orig_w, enc.orig_h, enc.resized_w, enc.resized_h,
                                     enc.grid_h, enc.grid_w, enc.n_tokens(), enc.encode_ms);
                        cli_enc.push_back(std::move(enc));
                    }
                    const bool is_cpmo5_v = srv_vision.is_minicpmo5();
                    int32_t id_image_pad = is_cpmo5_v ? eng.tokenizer().find_token("<unk>") : eng.tokenizer().find_token("<|image_pad|>");
                    if (id_image_pad < 0) id_image_pad = eng.tokenizer().find_token("<|image_pad|>");
                    if (id_image_pad < 0) id_image_pad = eng.config().ple_image_token_id;
                    auto append_toks = [&](const std::string & s) {
                        auto t = eng.tokenizer().encode(s, true);
                        ids.insert(ids.end(), t.begin(), t.end());
                    };
                    append_toks("<|im_start|>user\n");
                    for (size_t k = 0; k < cli_enc.size(); ++k) {
                        const auto & enc = cli_enc[k];
                        if (is_cpmo5_v) {
                            append_toks("<image_id>" + std::to_string(k) + "</image_id><image>");
                        } else {
                            append_toks("<|vision_start|>");
                        }
                        qc::Qwen4ExpEngine::ImageSpan sp;
                        sp.start_idx = static_cast<int>(ids.size());
                        sp.grid_t = enc.grid_t;
                        sp.grid_h = enc.grid_h;
                        sp.grid_w = enc.grid_w;
                        sp.embd = enc.embeddings.data();
                        cli_mm_spans.push_back(sp);
                        ids.insert(ids.end(), static_cast<size_t>(enc.n_tokens()), id_image_pad);
                        append_toks(is_cpmo5_v ? "</image>\n" : "<|vision_end|>");
                    }
                    const std::string user_q = prompt_text.empty() ? "Describe this image." : prompt_text;
                    append_toks(user_q + "<|im_end|>\n<|im_start|>assistant\n");
                    append_toks(cli_think ? "<think>\n" : "<think>\n\n</think>\n\n");
                } else if (!prompt_ids.empty()) {
                    ids = prompt_ids;
                } else {
                    std::string full_prompt = prompt_text.empty() ? default_cli_prompt(bench_report) : prompt_text;
                    if (eng.has_tokenizer() && full_prompt.find("<|im_start|>") == std::string::npos) {
                        full_prompt = "<|im_start|>user\n" + full_prompt + "<|im_end|>\n<|im_start|>assistant\n";
                        full_prompt += cli_think ? "<think>\n" : "<think>\n\n</think>\n\n";
                    }
                    ids = eng.has_tokenizer() ? eng.tokenizer().encode(full_prompt, true) : std::vector<int32_t>{1};
                }
                if (ids.empty()) ids.push_back(1);
                const int P = static_cast<int>(ids.size());
                if (P >= eng.max_ctx()) {
                    std::fprintf(stderr, "[tarkh-qwen4] FATAL: prompt length (%d) >= max_ctx (%d)\n", P, eng.max_ctx());
                    return 1;
                }

                const int V = eng.config().n_vocab;
                auto argmax_v = [V](const std::vector<float> & lg) -> int32_t {
                    int32_t best = 0;
                    float bv = lg[0];
                    for (int i = 1; i < V; ++i) {
                        if (lg[static_cast<size_t>(i)] > bv) { bv = lg[static_cast<size_t>(i)]; best = i; }
                    }
                    return best;
                };
                const bool stop_on_eos = eng.has_tokenizer() && prompt_ids.empty();
                auto is_eos_tok = [&](int32_t tok) -> bool {
                    return stop_on_eos && (tok == eng.tokenizer().eos_id() || tok == 248044 || tok == 248046);
                };

                const int max_gen = decode_steps_set ? std::max(1, decode_steps) : 128;

                // Expérience O1 (Oracle parfait): measure exact T_verify(B) + commit_ms + B/T_verify(B) silicon ceiling!
                if (spec_oracle_sweep) {
                    const int ref_len = std::max(130, max_gen + 2);
                    std::fprintf(stderr, "\n=== [oracle-O1] Generating %d-token B=1 greedy reference (P=%d) ===\n", ref_len, P);
                    std::fflush(stderr);
                    eng.reset();
                    eng.reset_profile();
                    const auto tp0 = Clock::now();
                    eng.step_batch(ids.data(), P, P - 1, false);
                    const double pp_o_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                    std::vector<int32_t> ref_toks;
                    ref_toks.reserve(static_cast<size_t>(ref_len));
                    int32_t cur = argmax_v(eng.logits());
                    ref_toks.push_back(cur);
                    eng.begin_active();
                    const auto tb0 = Clock::now();
                    for (int s = 1; s < ref_len; ++s) {
                        eng.forward_token(cur, true);
                        cur = argmax_v(eng.logits());
                        ref_toks.push_back(cur);
                    }
                    const double b1_ms = std::chrono::duration<double, std::milli>(Clock::now() - tb0).count();
                    eng.end_active();
                    std::fprintf(stderr, "[oracle-O1] ref ready: pp=%.2f tok/s (%.1f ms) | B=1 AR=%.2f tok/s (%.1f ms/tok)\n",
                                 P / std::max(1e-6, pp_o_ms * 1e-3), pp_o_ms,
                                 (ref_len - 1) / std::max(1e-6, b1_ms * 1e-3),
                                 b1_ms / std::max(1, ref_len - 1));
                    std::fprintf(stderr, "[oracle-O1] B  | rds | ver_ms  com_ms  tot_ms | oracle_tps | exact_match | uniq_e | hc    dn_p  dn_s  fa_p  fa_a  moe   head\n");
                    std::fflush(stderr);
                    const int bs_list[] = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64};
                    for (int B : bs_list) {
                        if (P + ref_len + 4 >= eng.max_ctx()) break;
                        const int max_rds = (B <= 16) ? 6 : ((B <= 32) ? 4 : 2);
                        const int avail_rds = (ref_len - 1) / B;
                        const int rds = std::min(max_rds, avail_rds);
                        if (rds <= 0) continue;
                        eng.reset();
                        eng.step_batch(ids.data(), P, P - 1, false);
                        eng.reset_profile();
                        eng.begin_active();
                        double ver_s = 0.0, com_s = 0.0;
                        int matched = 0, total_chk = 0;
                        int off = 0;
                        for (int rd = 0; rd < rds; ++rd) {
                            if (B == 1) {
                                const auto t0 = Clock::now();
                                eng.forward_token(ref_toks[static_cast<size_t>(off)], true);
                                ver_s += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                                if (argmax_v(eng.logits()) == ref_toks[static_cast<size_t>(off + 1)]) ++matched;
                                ++total_chk;
                                ++off;
                            } else {
                                const auto t0 = Clock::now();
                                eng.begin_spec_verify(B);
                                eng.step_batch(ref_toks.data() + off, B, 0, false);
                                const auto t1 = Clock::now();
                                for (int j = 0; j < B; ++j) {
                                    if (argmax_v(eng.batch_logits()[static_cast<size_t>(j)]) == ref_toks[static_cast<size_t>(off + j + 1)]) ++matched;
                                    ++total_chk;
                                }
                                const auto t2 = Clock::now();
                                eng.commit_spec_verify(B);
                                const auto t3 = Clock::now();
                                ver_s += std::chrono::duration<double, std::milli>(t1 - t0).count();
                                com_s += std::chrono::duration<double, std::milli>(t3 - t2).count();
                                off += B;
                            }
                        }
                        eng.end_active();
                        const double ver_rd = ver_s / rds;
                        const double com_rd = com_s / rds;
                        const double tot_rd = ver_rd + com_rd;
                        const double otps = static_cast<double>(B) / std::max(1e-6, tot_rd * 1e-3);
                        const auto & pr = eng.profile();
                        const double inv_r = (pr.b_rounds > 0) ? (1.0 / pr.b_rounds) : 0.0;
                        const double ue = static_cast<double>(pr.b_unique_exps) / std::max(1, pr.b_rounds * eng.config().n_layer);
                        std::fprintf(stderr,
                            "[oracle-O1] %2d | %3d | %6.1f  %6.1f  %6.1f | %10.2f | %4d/%-4d   | %6.1f | %5.1f %5.1f %5.1f %5.1f %5.1f %5.1f %5.1f\n",
                            B, rds, ver_rd, com_rd, tot_rd, otps, matched, total_chk, ue,
                            pr.b_hc_ms * inv_r, pr.b_dn_proj_ms * inv_r, pr.b_dn_state_ms * inv_r,
                            pr.b_fa_proj_ms * inv_r, pr.b_fa_attn_ms * inv_r, pr.b_moe_routed_ms * inv_r, pr.b_head_ms * inv_r);
                        std::fflush(stderr);
                    }
                    return 0;
                }

                const int n_reps = repeats_set ? std::max(1, repeats) : 1;
                const bool has_neural_q4 = (spec_k > 0) && (e3.loaded() || df2.loaded() || q4_dspark.loaded() || mtp.loaded());
                const bool sam_on_q4 = spec_sam && (opts.lookup_max_t != 0);
                const bool pl_on_q4 = !sam_on_q4 && qc::prompt_lookup_enabled(has_neural_q4, spec_k, opts.lookup_max_t, lookup_max_t_set);
                const bool use_spec = has_neural_q4 || pl_on_q4 || sam_on_q4;
                qc::PromptLookup pl_q4;
                qc::SamDrafter sam_q4;
                const int32_t q4_eos_tok = eng.has_tokenizer() ? eng.tokenizer().eos_id() : -1;
                auto is_q4_pl_structured = [&](int32_t tok_id, const std::vector<int32_t> & h) -> bool {
                    if (!eng.has_tokenizer()) return false;
                    if (qc::prompt_lookup_is_structured_piece(eng.tokenizer().decode_piece(tok_id))) return true;
                    if (!h.empty() && qc::prompt_lookup_is_structured_piece(eng.tokenizer().decode_piece(h.back()))) return true;
                    return false;
                };

                bench_wait_for_preload(eng, bench_report, "tarkh-qwen4");
                for (int r = 0; r < n_reps; ++r) {
                    eng.reset();
                    eng.reset_profile();
                    pl_q4.reset();
                    sam_q4.reset();
                    if (e3.loaded()) e3.reset();
                    if (df2.loaded()) df2.reset();
                    if (q4_dspark.loaded()) { q4_dspark.reset(); q4_dspark.reset_stats(); }
                    if (mtp.loaded()) mtp.reset();
                    if (bench_kv_pos > 0) {
                        if (!eng.seed_kv_bench_pos(bench_kv_pos)) {
                            std::fprintf(stderr, "[tarkh-qwen4] FATAL: --bench-kv-pos %d invalid for ctx=%d\n",
                                         bench_kv_pos, eng.max_ctx());
                            return 1;
                        }
                        std::fprintf(stderr, "[tarkh-qwen4] seeded KV+BinKV to pos=%d (kv_ram=%.1f MiB) for steady-state long-ctx benchmark\n",
                                     bench_kv_pos, eng.kv_ram_bytes() / 1048576.0);
                    }

                    BenchThermalProbe therm;
                    therm.begin(bench_report);
                    const long flt0 = read_majflt();
                    const auto p0 = Clock::now();
                    size_t disk_restored_n = 0;
                    bool disk_exact_logits = false;
                    if (!kv_cache_dir.empty() && bench_kv_pos == 0 && ids.size() >= qc::kv_disk_min_tokens()) {
                        std::vector<int32_t> restored_ids;
                        const auto dres = eng.restore_kv_disk_cache(
                            kv_cache_dir, ids, qc::kv_disk_min_tokens(), 0, restored_ids, 0ULL);
                        if (dres.ok) {
                            disk_restored_n = dres.restored_tokens;
                            disk_exact_logits = dres.exact_logits_restored;
                        }
                    }
                    qc::PowerGovernor gov(opts.cpu_duty_pct, opts.thermal_cap_c, &pool, -1, opts.power_mode);
                    if (gov.enabled()) eng.set_prefill_pace(&qc::PowerGovernor::prefill_pace_cb, &gov);
                    const int pp_eval_n = P - static_cast<int>(disk_restored_n);
                    if (pp_eval_n > 0) {
                        const int32_t * pp_ptr = ids.data() + disk_restored_n;
                        if (!cli_mm_spans.empty() && disk_restored_n == 0) {
                            eng.step_batch_mm(pp_ptr, pp_eval_n, cli_mm_spans, pp_eval_n - 1, mtp.loaded());
                        } else {
                            eng.step_batch(pp_ptr, pp_eval_n, pp_eval_n - 1, mtp.loaded());
                        }
                        if (e3.loaded()) {
                            e3.commit_accepted(eng.batch_taps().data(), pp_ptr, pp_eval_n);
                        } else if (df2.loaded()) {
                            df2.update_context(eng.batch_taps().data(), pp_eval_n, static_cast<int>(disk_restored_n));
                            df2.sync_context_vocab(ids.data(), P);
                        } else if (q4_dspark.loaded()) {
                            q4_dspark.inject_prefill_chunk(eng.batch_taps().data(), pp_eval_n,
                                                           static_cast<int>(disk_restored_n), P);
                        }
                    } else if (!disk_exact_logits && P > 0) {
                        // Safety fallback if a checkpoint lacked logits
                        eng.reset();
                        eng.prefill(ids, mtp.loaded());
                        disk_restored_n = 0;
                    }
                    eng.set_prefill_pace(nullptr, nullptr);
                    if (r == 0 && !kv_cache_dir.empty() && bench_kv_pos == 0 &&
                        ids.size() >= qc::kv_disk_min_tokens() && disk_restored_n < ids.size()) {
                        const auto sres = eng.save_kv_disk_cache(kv_cache_dir, ids, 0ULL);
                        if (sres.ok) {
                            std::fprintf(stderr, "[kv-disk] saved %zu tokens in %.1f ms (%.1f MiB)\n",
                                         sres.saved_tokens, sres.elapsed_ms,
                                         static_cast<double>(sres.file_bytes) / 1048576.0);
                            std::fflush(stderr);
                        }
                    }
                    const auto p1 = Clock::now();
                    therm.sample();
                    const long flt1 = read_majflt();
                    const double pp_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();

                    int32_t next = argmax_v(eng.logits());
                    int n_gen = 0;
                    int total_drafted = 0, total_accepted = 0, verify_steps = 0, plain_steps = 0, suffix_rds = 0;
                    double draft_ms = 0.0, ctx_ms = 0.0, verify_ms = 0.0, peak_rd_tps = 0.0;

                    auto emit_tok = [&](int32_t tok) {
                        ++n_gen;
                        if (r == 0 && eng.has_tokenizer()) {
                            const std::string & piece = eng.tokenizer().decode_piece(tok);
                            std::fwrite(piece.data(), 1, piece.size(), stdout);
                            std::fflush(stdout);
                        }
                    };

                    const auto g0 = Clock::now();

                    if (!is_eos_tok(next)) {
                        emit_tok(next);
                        if (use_spec && n_gen < max_gen && eng.pos() < eng.max_ctx()) {
                            std::vector<int32_t> hist = ids;
                            std::vector<float> cur_h;
                            if (mtp.loaded()) {
                                mtp.register_prompt_tokens(ids.data(), P);
                                if (disk_restored_n == 0 && P > 1 && static_cast<int>(eng.batch_res_hc().size()) >= P) {
                                    std::vector<const float *> phs(static_cast<size_t>(P - 1));
                                    for (int i = 0; i + 1 < P; ++i) phs[static_cast<size_t>(i)] = eng.batch_res_hc()[static_cast<size_t>(i)].data();
                                    mtp.step_batch_sync(ids.data() + 1, phs.data(), P - 1, 0);
                                    cur_h = eng.batch_res_hc()[static_cast<size_t>(P - 1)];
                                } else {
                                    cur_h = eng.last_res_hc();
                                }
                            }
                            eng.begin_active();
                            qc::SpecTree tree {};
                            qc::AdaptiveSpecCtrl adapt {};
                            adapt.reset(spec_adaptive, spec_k);
                            qc::MultiScaleDraftCtrl ms_ctrl {};
                            ms_ctrl.reset(!spec_k_set && df2.loaded() && df2.block_size() > 8,
                                          df2.block_size(), 15, !qc::detect_arm64_4core_sbc());
                            SpecGuard df2_guard {};
                            df2_guard.reset(df2.loaded() && read_tarkh_spec_guard_enabled());
                            while (n_gen < max_gen && eng.pos() < eng.max_ctx()) {
                                qc::ScopedPowerPace pace(gov);
                                const int base_pos = eng.pos();
                                const int rem = max_gen - n_gen;
                                const int ctx_left = eng.max_ctx() - base_pos;
                                if (ctx_left <= 0) break;

                                int32_t cand[65];
                                cand[0] = next;
                                int n_draft = 0;
                                bool used_suffix = false;
                                bool used_tree = false;
                                bool used_df2 = false;
                                bool used_sam_tree = false;
                                bool used_sam_graft = false;
                                bool mtp_pos_synced = false;
                                double rd_draft_ms = 0.0;
                                const int eff_k = adapt.effective_k(base_pos);
                                const uint64_t uma_rep_before = eng.vk_decode_active() ? eng.vk_decode().uma_chunk_replays() : 0ull;
                                const long rd_flt_before = read_majflt();
                                const bool preload_busy_pre = eng.preload_in_progress();
                                const bool df2_probe_b1 = df2.loaded() && !df2_guard.tripped && df2_guard.want_b1_probe(preload_busy_pre);
                                static const bool caddtree_env_on = []() {
                                    const char * e = std::getenv("TARKH_CADDTREE");
                                    return !(e && e[0] == '0');
                                }();
                                static const bool sam_tree_env_on = []() {
                                    const char * e = std::getenv("TARKH_SAM_TREE");
                                    return !(e && e[0] == '0');
                                }();
                                const bool use_df2_tree = (spec_tree || caddtree_env_on) && !eng.vk_decode_active() && ctx_left > 3;

                                const int vk_max_draft = eng.vk_decode_active() ? (qc::Qwen4VkDecode::kMaxB - 1) : 63;
                                int32_t sam_hint_buf[16];
                                int sam_hint_n = 0, sam_hint_mlen = 0;
                                if (!df2_probe_b1 && sam_on_q4 && rem > 1 && ctx_left > 1) {
                                    const int max_lookup = std::min({
                                        vk_max_draft,
                                        qc::SamDrafter::kMaxMatchCap,
                                        opts.lookup_max_t > 0 ? opts.lookup_max_t : qc::SamDrafter::kDefaultMaxDraft,
                                        rem - 1, ctx_left - 1});
                                    int mlen = 0;
                                    const int s_n = sam_q4.propose(
                                        hist, next, max_lookup, cand + 1, &mlen,
                                        is_q4_pl_structured(next, hist), has_neural_q4,
                                        248000, q4_eos_tok, 248046);
                                    if (s_n > 0) {
                                        n_draft = s_n;
                                        used_suffix = true;
                                        ++suffix_rds;
                                        // Tarkh-Spec v4: Zero-cost Dual-Occurrence SAM Tree (uses node.prev_pos)
                                        if (sam_tree_env_on && use_df2_tree && s_n >= 2 && s_n + 2 < qc::SpecTree::kMaxNodes) {
                                            int div_pos = -1;
                                            int32_t alt_buf[4];
                                            const int alt_cap = std::min({4, qc::SpecTree::kMaxNodes - 1 - s_n, rem - 1, ctx_left - 3 - s_n});
                                            const int alt_n = (alt_cap > 0)
                                                ? sam_q4.propose_alt_branch(hist, next, cand + 1, s_n, alt_cap, div_pos, alt_buf, 248000, q4_eos_tok, 248046)
                                                : 0;
                                            if (alt_n > 0 && div_pos >= 0 && div_pos < s_n) {
                                                tree.n_nodes = 0;
                                                tree.tokens[tree.n_nodes] = next;
                                                tree.parents[tree.n_nodes++] = -1;
                                                for (int j = 0; j < s_n; ++j) {
                                                    tree.tokens[tree.n_nodes] = cand[1 + j];
                                                    tree.parents[tree.n_nodes] = j;
                                                    ++tree.n_nodes;
                                                }
                                                int par = div_pos; // parent of cand[1 + div_pos] is node `div_pos`
                                                for (int j = 0; j < alt_n && tree.n_nodes < qc::SpecTree::kMaxNodes; ++j) {
                                                    const int id = tree.n_nodes++;
                                                    tree.tokens[id] = alt_buf[j];
                                                    tree.parents[id] = par;
                                                    par = id;
                                                }
                                                n_draft = tree.n_nodes - 1;
                                                used_tree = true;
                                                used_sam_tree = true;
                                            }
                                        }
                                    } else if (sam_tree_env_on && use_df2_tree && df2.loaded() && !df2_guard.tripped) {
                                        const int h_cap = std::min({10, rem - 1, ctx_left - 3});
                                        if (h_cap >= 2) {
                                            sam_hint_n = sam_q4.peek_hint(hist, next, h_cap, sam_hint_buf, &sam_hint_mlen,
                                                                          248000, q4_eos_tok, 248046);
                                        }
                                    }
                                } else if (!df2_probe_b1 && pl_on_q4 && rem > 1 && ctx_left > 1) {
                                    const int max_lookup = std::min({
                                        vk_max_draft,
                                        qc::PromptLookup::kDefaultMaxDraft,
                                        opts.lookup_max_t > 0 ? opts.lookup_max_t : qc::PromptLookup::kDefaultMaxDraft,
                                        rem - 1, ctx_left - 1});
                                    int mlen = 0;
                                    const int s_n = pl_q4.propose(
                                        hist, next, max_lookup, cand + 1, &mlen,
                                        is_q4_pl_structured(next, hist), has_neural_q4,
                                        248000, q4_eos_tok, 248046);
                                    if (s_n > 0) {
                                        n_draft = s_n;
                                        used_suffix = true;
                                        ++suffix_rds;
                                    }
                                }
                                if (n_draft == 0 && eff_k > 0 && e3.loaded() && rem > 1 && ctx_left > 3) {
                                    const int k_try = std::min({eff_k, rem - 1, 5});
                                    const int t_cap = (eff_k < spec_k) ? std::min(tree_max_nodes, eff_k + 2) : tree_max_nodes;
                                    const int max_n = std::min({t_cap, ctx_left - 3, qc::SpecTree::kMaxNodes});
                                    const auto tdr0 = Clock::now();
                                    n_draft = e3.draft_tree(next, k_try, tree, max_n, tree_branch_thresh, 0.10f);
                                    draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                                    if (n_draft > 0) used_tree = true;
                                } else if (n_draft == 0 && eff_k > 0 && df2.loaded() && !df2_guard.tripped && !df2_probe_b1 && rem > 1 && ctx_left > 1) {
                                    const int k_want = ms_ctrl.active
                                        ? ((adapt.enabled && eff_k < spec_k) ? std::min(eff_k, ms_ctrl.current_k(eff_k)) : ms_ctrl.current_k(eff_k))
                                        : eff_k;
                                    const int max_d = std::min({k_want, df2.block_size() - 1, rem - 1, ctx_left - 1, 15});
                                    const auto tdr0 = Clock::now();
                                    if (use_df2_tree) {
                                        // Allow up to 12 nodes on B=8 packs (keeps full 7-tok spine + rescue branches)
                                        // and 16 nodes on MS-16 packs; linear chains auto-bypass SpecTree with 0 overhead!
                                        const int tile_cap = (max_d <= 7) ? 12 : 16;
                                        const int base_cap = tree_max_nodes_explicit ? tree_max_nodes : tile_cap;
                                        const int max_n = std::min({base_cap, ctx_left - 3, qc::SpecTree::kMaxNodes});
                                        n_draft = df2.draft_tree(next, base_pos, max_d, tree, draft_conf, tree_branch_thresh, max_n,
                                                                 sam_hint_n >= 2 ? sam_hint_buf : nullptr,
                                                                 sam_hint_n, sam_hint_mlen, &used_sam_graft);
                                        if (n_draft > 0) {
                                            bool has_br = false;
                                            for (int ti = 1; ti < tree.n_nodes; ++ti) {
                                                if (tree.parents[ti] != ti - 1) { has_br = true; break; }
                                            }
                                            if (!has_br) {
                                                // Pure linear chain: copy directly to cand[] & bypass SpecTree path (0.00 ms overhead!)
                                                for (int ti = 1; ti < tree.n_nodes; ++ti) cand[ti] = tree.tokens[ti];
                                                used_tree = false;
                                            } else {
                                                used_tree = true;
                                            }
                                        }
                                    } else {
                                        n_draft = df2.draft(next, base_pos, max_d, cand + 1, nullptr, draft_conf);
                                    }
                                    rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                                    draft_ms += rd_draft_ms;
                                    used_df2 = (n_draft > 0);
                                    if (n_draft == 0 && ms_ctrl.active) ms_ctrl.observe_zero_skip();
                                } else if (n_draft == 0 && eff_k > 0 && q4_dspark.loaded() && rem > 1 && ctx_left > 1) {
                                    const int max_d = std::min({q4_dspark.block_size(), eff_k, rem - 1, ctx_left - 1, vk_max_draft});
                                    if (max_d > 0) {
                                        std::vector<int32_t> dspark_drafts;
                                        const auto tdr0 = Clock::now();
                                        q4_dspark.draft(next, base_pos, eng, max_d, draft_conf, dspark_drafts);
                                        rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                                        draft_ms += rd_draft_ms;
                                        n_draft = static_cast<int>(dspark_drafts.size());
                                        for (int k = 0; k < n_draft; ++k) cand[1 + k] = dspark_drafts[static_cast<size_t>(k)];
                                    }
                                } else if (n_draft == 0 && eff_k > 0 && mtp.loaded() && base_pos > 0 && ctx_left > 1) {
                                    const int k_try = std::min({64, eff_k, std::max(1, rem - 1), ctx_left - 1});
                                    const float * h_in = cur_h.data();
                                    int32_t tok_in = next;
                                    const auto tdr0 = Clock::now();
                                    float prefix_p = 1.0f;
                                    for (int k = 0; k < k_try; ++k) {
                                        float conf = 1.0f;
                                        const int32_t d = mtp.step(tok_in, h_in, base_pos - 1 + k, true, &conf);
                                        if (k == 0) mtp_pos_synced = true;
                                        prefix_p *= conf;
                                        if (k == 0 && conf < spec_min_p * 0.40f) break;
                                        if (k >= 1 && (conf < spec_min_p || prefix_p < spec_min_p * 0.55f)) break;
                                        cand[1 + n_draft] = d;
                                        ++n_draft;
                                        tok_in = d;
                                        h_in = mtp.last_res_hc().data();
                                    }
                                    draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                                }

                                if (n_draft == 0) {
                                    if (mtp.loaded() && base_pos > 0) {
                                        if (mtp_pos_synced) {
                                            mtp.truncate_kv(base_pos);
                                        } else {
                                            mtp.truncate_kv(base_pos - 1);
                                            mtp.step(next, cur_h.data(), base_pos - 1, false);
                                        }
                                    }
                                    const auto tb1_0 = Clock::now();
                                    eng.forward_token(next, true);
                                    const double tb1_ms = std::chrono::duration<double, std::milli>(Clock::now() - tb1_0).count();
                                    const bool uma_cold_b1 = eng.vk_decode_active() && (eng.vk_decode().uma_chunk_replays() > uma_rep_before);
                                    const double since_load_b1 = std::chrono::duration<double>(Clock::now() - q4_load_done_tp).count();
                                    const bool cold_b1 = preload_busy_pre || eng.preload_in_progress() || uma_cold_b1 ||
                                                         (since_load_b1 < 10.0 && (read_majflt() - rd_flt_before) >= 32);
                                    if (df2.loaded()) {
                                        df2_guard.observe_b1(tb1_ms, cold_b1);
                                        df2.observe_verify_cost(0, false, rd_draft_ms, tb1_ms, cold_b1);
                                    }
                                    if (e3.loaded()) {
                                        const auto tc0 = Clock::now();
                                        e3.commit_accepted(eng.last_tap().data(), &next, 1);
                                        ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    } else if (df2.loaded() && (!df2_guard.tripped || df2_guard.reprobes < 2)) {
                                        const auto tc0 = Clock::now();
                                        df2.update_context(eng.last_tap().data(), 1, base_pos);
                                        df2.sync_context_vocab(&next, 1);
                                        ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    } else if (q4_dspark.loaded()) {
                                        const auto tc0 = Clock::now();
                                        q4_dspark.inject(eng.last_tap().data(), 1, base_pos);
                                        ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    }
                                    ++plain_steps;
                                    hist.push_back(next);
                                    if (sam_on_q4) sam_q4.note_neural_round();
                                    else pl_q4.note_neural_round();
                                    if (mtp.loaded()) cur_h = eng.last_res_hc();
                                    next = argmax_v(eng.logits());
                                    if (is_eos_tok(next)) break;
                                    emit_tok(next);
                                    continue;
                                }

                                if (used_tree) {
                                    const int B = tree.n_nodes;
                                    total_drafted += n_draft;
                                    const auto tv0 = Clock::now();
                                    eng.begin_spec_verify_tree(B, tree.parents);
                                    eng.step_batch_tarkh(tree.tokens, B, true);
                                    const double rd_tver_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                                    verify_ms += rd_tver_ms;
                                    hist.push_back(next);
                                    ++verify_steps;

                                    int acc_nodes[qc::SpecTree::kMaxNodes];
                                    int n_acc_path = 0;
                                    acc_nodes[n_acc_path++] = 0;
                                    int cur = 0;
                                    int32_t bonus = -1;
                                    bool hit_eos = false;
                                    while (true) {
                                        const int32_t pred = argmax_v(eng.batch_logits()[static_cast<size_t>(cur)]);
                                        int matched = -1;
                                        for (int ch = cur + 1; ch < B; ++ch) {
                                            if (tree.parents[ch] == cur && tree.tokens[ch] == pred) { matched = ch; break; }
                                        }
                                        if (matched >= 0) {
                                            acc_nodes[n_acc_path++] = matched;
                                            ++total_accepted;
                                            hist.push_back(pred);
                                            cur = matched;
                                            if (is_eos_tok(pred)) { hit_eos = true; break; }
                                            if (n_gen < max_gen) emit_tok(pred);
                                            if (n_gen >= max_gen) { hit_eos = true; break; }
                                        } else {
                                            bonus = pred;
                                            break;
                                        }
                                    }
                                    if (!hit_eos && n_gen < max_gen && bonus >= 0) {
                                        if (is_eos_tok(bonus)) hit_eos = true;
                                        else emit_tok(bonus);
                                    }
                                    const auto tcv0 = Clock::now();
                                    eng.commit_spec_verify_path(acc_nodes, n_acc_path);
                                    const double rd_tcv_ms = std::chrono::duration<double, std::milli>(Clock::now() - tcv0).count();
                                    verify_ms += rd_tcv_ms;
                                    double rd_tctx_ms = 0.0;
                                    if (e3.loaded()) {
                                        const auto tc0 = Clock::now();
                                        const size_t tdim = static_cast<size_t>(eng.df2_n_taps()) * eng.config().n_embd;
                                        std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                        int32_t gtoks[qc::SpecTree::kMaxNodes];
                                        for (int k = 0; k < n_acc_path; ++k) {
                                            gtoks[k] = tree.tokens[acc_nodes[k]];
                                            std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                        eng.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                        tdim * sizeof(float));
                                        }
                                        e3.commit_accepted(gtaps.data(), gtoks, n_acc_path);
                                        rd_tctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                        ctx_ms += rd_tctx_ms;
                                    } else if (df2.loaded() && (!df2_guard.tripped || df2_guard.reprobes < 2)) {
                                        const auto tc0 = Clock::now();
                                        const size_t tdim = static_cast<size_t>(eng.df2_n_taps()) * eng.config().n_embd;
                                        std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                        int32_t gtoks[qc::SpecTree::kMaxNodes];
                                        for (int k = 0; k < n_acc_path; ++k) {
                                            gtoks[k] = tree.tokens[acc_nodes[k]];
                                            std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                        eng.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                        tdim * sizeof(float));
                                        }
                                        df2.update_context(gtaps.data(), n_acc_path, base_pos);
                                        df2.sync_context_vocab(gtoks, n_acc_path);
                                        rd_tctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                        ctx_ms += rd_tctx_ms;
                                    } else if (q4_dspark.loaded()) {
                                        const auto tc0 = Clock::now();
                                        const size_t tdim = static_cast<size_t>(eng.df2_n_taps()) * eng.config().n_embd;
                                        std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                        for (int k = 0; k < n_acc_path; ++k) {
                                            std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                        eng.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                        tdim * sizeof(float));
                                        }
                                        q4_dspark.inject(gtaps.data(), n_acc_path, base_pos);
                                        rd_tctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                        ctx_ms += rd_tctx_ms;
                                    }
                                    const long rd_flt_delta = read_majflt() - rd_flt_before;
                                    const bool cold_t = preload_busy_pre || eng.preload_in_progress() ||
                                                        (std::chrono::duration<double>(Clock::now() - q4_load_done_tp).count() < 10.0 &&
                                                         rd_flt_delta >= 32);
                                    bool tree_had_br = false;
                                    for (int ti = 1; ti < B; ++ti) {
                                        if (tree.parents[ti] != ti - 1) { tree_had_br = true; break; }
                                    }
                                    if (df2.loaded()) {
                                        df2.observe_verify_cost(n_draft, tree_had_br, rd_draft_ms, rd_tver_ms + rd_tcv_ms,
                                                                cold_t || rd_flt_delta >= 4);
                                    }
                                    if (used_df2) {
                                        const double rd_tot = rd_draft_ms + rd_tver_ms + rd_tcv_ms + rd_tctx_ms;
                                        if (n_acc_path >= 3 && rd_tot > 0.1) {
                                            const double rtps = static_cast<double>(n_acc_path) / (rd_tot * 1e-3);
                                            if (rtps > peak_rd_tps) peak_rd_tps = rtps;
                                        }
                                        df2_guard.observe_spec_round(n_acc_path, rd_tot, cold_t);
                                        ms_ctrl.observe_neural(n_draft, n_acc_path - 1);
                                    } else if (used_sam_tree) {
                                        ms_ctrl.observe_suffix(n_acc_path - 1);
                                    }
                                    if (sam_on_q4) {
                                        if (used_sam_tree) sam_q4.note_result(n_draft, n_acc_path - 1);
                                        else sam_q4.note_neural_round();
                                    } else {
                                        pl_q4.note_neural_round();
                                    }
                                    if (!used_sam_tree) adapt.observe_round(n_acc_path);
                                    if (hit_eos || n_gen >= max_gen) break;
                                    next = (bonus >= 0) ? bonus : argmax_v(eng.batch_logits()[static_cast<size_t>(cur)]);
                                    continue;
                                }

                                const int B = 1 + n_draft;
                                total_drafted += n_draft;
                                const auto tv0 = Clock::now();
                                eng.begin_spec_verify(B);
                                eng.eval_batch(cand, B, true);
                                double rd_ver_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                                verify_ms += rd_ver_ms;
                                hist.push_back(next);
                                ++verify_steps;

                                int n_acc = 0;
                                int32_t bonus = -1;
                                bool hit_eos = false;
                                for (int j = 0; j < n_draft; ++j) {
                                    const int32_t pred = argmax_v(eng.batch_logits()[static_cast<size_t>(j)]);
                                    if (pred == cand[j + 1]) {
                                        ++n_acc;
                                        ++total_accepted;
                                        hist.push_back(pred);
                                        if (is_eos_tok(pred)) { hit_eos = true; break; }
                                        if (n_gen < max_gen) emit_tok(pred);
                                        if (n_gen >= max_gen) break;
                                    } else {
                                        bonus = pred;
                                        break;
                                    }
                                }
                                if (!hit_eos && n_gen < max_gen) {
                                    if (bonus < 0) bonus = argmax_v(eng.batch_logits()[static_cast<size_t>(n_draft)]);
                                    if (is_eos_tok(bonus)) {
                                        hit_eos = true;
                                    } else {
                                        emit_tok(bonus);
                                    }
                                }

                                const auto tcv0 = Clock::now();
                                eng.commit_spec_verify(1 + n_acc);
                                const double rd_cv_ms = std::chrono::duration<double, std::milli>(Clock::now() - tcv0).count();
                                verify_ms += rd_cv_ms;
                                rd_ver_ms += rd_cv_ms;
                                double rd_ctx_ms = 0.0;
                                if (e3.loaded()) {
                                    const auto tc0 = Clock::now();
                                    e3.commit_accepted(eng.batch_taps().data(), cand, 1 + n_acc);
                                    rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    ctx_ms += rd_ctx_ms;
                                } else if (df2.loaded() && (!df2_guard.tripped || df2_guard.reprobes < 2)) {
                                    const auto tc0 = Clock::now();
                                    df2.update_context(eng.batch_taps().data(), 1 + n_acc, base_pos);
                                    df2.sync_context_vocab(cand, 1 + n_acc);
                                    rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    ctx_ms += rd_ctx_ms;
                                } else if (q4_dspark.loaded()) {
                                    const auto tc0 = Clock::now();
                                    if (!used_suffix) q4_dspark.record_accepted(n_acc);
                                    q4_dspark.inject(eng.batch_taps().data(), 1 + n_acc, base_pos);
                                    rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    ctx_ms += rd_ctx_ms;
                                }
                                if (sam_on_q4) {
                                    if (used_suffix) sam_q4.note_result(n_draft, n_acc);
                                    else sam_q4.note_neural_round();
                                } else {
                                    if (used_suffix) pl_q4.note_result(n_draft, n_acc);
                                    else pl_q4.note_neural_round();
                                }
                                if (!used_suffix) adapt.observe_round(1 + n_acc);
                                if (used_df2) ms_ctrl.observe_neural(n_draft, n_acc);
                                else if (used_suffix) ms_ctrl.observe_suffix(n_acc);
                                const bool uma_cold_rd = eng.vk_decode_active() && (eng.vk_decode().uma_chunk_replays() > uma_rep_before);
                                const double since_load_rd = std::chrono::duration<double>(Clock::now() - q4_load_done_tp).count();
                                const bool cold_spec_rd = preload_busy_pre || eng.preload_in_progress() || uma_cold_rd ||
                                                          (since_load_rd < 10.0 && (read_majflt() - rd_flt_before) >= 32);
                                const double rd_tot_lin = rd_draft_ms + rd_ver_ms + rd_ctx_ms;
                                if ((1 + n_acc) >= 3 && rd_tot_lin > 0.1) {
                                    const double rtps = static_cast<double>(1 + n_acc) / (rd_tot_lin * 1e-3);
                                    if (rtps > peak_rd_tps) peak_rd_tps = rtps;
                                }
                                if (used_df2) df2_guard.observe_spec_round(1 + n_acc, rd_tot_lin, cold_spec_rd);
                                if (df2.loaded()) df2.observe_verify_cost(n_draft, false, rd_draft_ms, rd_ver_ms,
                                                                          cold_spec_rd || (read_majflt() - rd_flt_before) >= 4);

                                if (hit_eos || n_gen >= max_gen) break;

                                if (mtp.loaded() && base_pos > 0) {
                                    const auto tc0 = Clock::now();
                                    if (used_suffix) {
                                        mtp.truncate_kv(base_pos - 1);
                                        int32_t sync_toks[65];
                                        const float * sync_hs[65];
                                        sync_toks[0] = cand[0];
                                        sync_hs[0] = cur_h.data();
                                        for (int j = 0; j < n_acc; ++j) {
                                            sync_toks[1 + j] = cand[j + 1];
                                            sync_hs[1 + j] = eng.batch_res_hc()[static_cast<size_t>(j)].data();
                                        }
                                        mtp.step_batch_sync(sync_toks, sync_hs, 1 + n_acc, base_pos - 1);
                                    } else {
                                        mtp.truncate_kv(base_pos);
                                        if (n_acc > 0) {
                                            const float * sync_hs[65];
                                            for (int j = 0; j < n_acc; ++j) sync_hs[j] = eng.batch_res_hc()[static_cast<size_t>(j)].data();
                                            mtp.step_batch_sync(cand + 1, sync_hs, n_acc, base_pos);
                                        }
                                    }
                                    ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    cur_h = eng.batch_res_hc()[static_cast<size_t>(n_acc)];
                                }
                                next = bonus;
                            }
                            eng.end_active();
                            if (spec_adaptive) {
                                std::fprintf(stderr, " [adapt ema=%.2f shr=%d b1=%d]", adapt.ema_mean_len, adapt.shrink_steps, adapt.b1_steps);
                            }
                            if (ms_ctrl.active) {
                                std::fprintf(stderr, " [ms-scale min=%d max=%d +%d/-%d]",
                                             qc::MultiScaleDraftCtrl::kTiers[ms_ctrl.min_tier_reached],
                                             qc::MultiScaleDraftCtrl::kTiers[ms_ctrl.max_tier_reached],
                                             ms_ctrl.hops_up, ms_ctrl.hops_down);
                            }
                        } else {
                            while (n_gen < max_gen && eng.pos() < eng.max_ctx()) {
                                qc::ScopedPowerPace pace(gov);
                                eng.forward_token(next, true);
                                next = argmax_v(eng.logits());
                                if (is_eos_tok(next)) break;
                                emit_tok(next);
                            }
                        }
                    }

                    const auto g1 = Clock::now();
                    const long flt2 = read_majflt();
                    const double tg_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
                    const double pp_tps = ids.size() / std::max(1e-6, pp_ms * 1e-3);
                    const int gen_steps = std::max(0, n_gen - 1);
                    const double tg_tps = (gen_steps > 0) ? (gen_steps / std::max(1e-6, tg_ms * 1e-3)) : 0.0;
                    if (verify_steps > 0) {
                        const char * suf_lbl = sam_on_q4 ? "SAM" : "SUF";
                        std::string tag_s = e3.loaded() ? (suffix_rds > 0 ? std::string("E3+") + suf_lbl : std::string("E3"))
                                          : (df2.loaded() ? (suffix_rds > 0 ? std::string("DF2+") + suf_lbl : std::string("DF2"))
                                          : (q4_dspark.loaded() ? (suffix_rds > 0 ? std::string("DSPARK+") + suf_lbl : std::string("DSPARK"))
                                          : (mtp.loaded() ? (suffix_rds > 0 ? std::string("MTP+") + suf_lbl : std::string("MTP")) : std::string(suf_lbl))));
                        const char * tag = tag_s.c_str();
                        std::fprintf(stderr,
                            "\n[tarkh-qwen4+%s] run %d/%d: pp=%.2f tok/s (%zu tok, %.1f ms, majflt=%ld) | tg=%.2f tok/s (peak=%.2f, %d tok, %.1f ms, majflt=%ld) | acc=%d/%d (%.1f%%) | mean_len=%.2f | suf=%d (draft=%.1fms ctx=%.1fms ver=%.1fms/rd) | kv=%.1f MiB%s\n",
                            tag, r + 1, n_reps, pp_tps, ids.size(), pp_ms, flt1 - flt0,
                            tg_tps, peak_rd_tps, n_gen, tg_ms, flt2 - flt1,
                            total_accepted, total_drafted, 100.0 * total_accepted / std::max(1, total_drafted),
                            static_cast<double>(std::max(1, gen_steps)) / std::max(1, verify_steps + plain_steps),
                            suffix_rds,
                            draft_ms / std::max(1, verify_steps),
                            ctx_ms / std::max(1, verify_steps),
                            verify_ms / std::max(1, verify_steps),
                            eng.kv_ram_bytes() / 1048576.0,
                            format_kv_binkv_suffix(eng.kv_binkv_enabled(), eng.kv_binkv_q4_enabled()));
                        if (q4_dspark.loaded() && q4_dspark.stats().steps > 0) {
                            const auto & ds = q4_dspark.stats();
                            std::fprintf(stderr,
                                "[tarkh-qwen4-dspark] steps=%d drafted=%d accepted=%d | draft=%.1fms/st lmhead=%.1fms/st inject=%.1fms/st hot_v=%d\n",
                                ds.steps, ds.total_drafted, ds.total_accepted,
                                ds.draft_ms / ds.steps, ds.lmhead_ms / ds.steps, ds.inject_ms / ds.steps,
                                q4_dspark.hot_vocab_size());
                        }
                        std::fflush(stderr);
                        if (sam_on_q4) sam_q4.log_summary(stderr);
                        else pl_q4.log_summary(stderr);
                        if (df2.loaded()) df2.log_spec3_summary(stderr);
                        const auto & pr = eng.profile();
                        if (opts.profile_detail && pr.b_rounds > 0) {
                            const double inv_r = 1.0 / pr.b_rounds;
                            const double sum_b = pr.b_ple_ms + pr.b_hc_ms + pr.b_dn_proj_ms + pr.b_dn_state_ms +
                                                 pr.b_fa_proj_ms + pr.b_fa_attn_ms + pr.b_moe_router_ms +
                                                 pr.b_moe_routed_ms + pr.b_moe_shexp_ms + pr.b_head_ms;
                            std::fprintf(stderr,
                                "  [profile-detail] rounds=%d | sum=%.1fms/rd | uniq_exps=%.1f/layer (avg_tok/exp=%.2f)\n"
                                "    ple=%.1fms  hc=%.1fms  dn_proj=%.1fms  dn_state=%.1fms  fa_proj=%.1fms  fa_attn=%.1fms\n"
                                "    moe_rtr=%.1fms  moe_exp=%.1fms  moe_sh=%.1fms  lm_head=%.1fms  (hot=%lld cold=%lld)\n",
                                pr.b_rounds, sum_b * inv_r,
                                static_cast<double>(pr.b_unique_exps) / std::max(1, pr.b_rounds * eng.config().n_layer),
                                static_cast<double>(pr.b_tot_exp_toks) / std::max<int64_t>(1, pr.b_unique_exps),
                                pr.b_ple_ms * inv_r, pr.b_hc_ms * inv_r, pr.b_dn_proj_ms * inv_r, pr.b_dn_state_ms * inv_r,
                                pr.b_fa_proj_ms * inv_r, pr.b_fa_attn_ms * inv_r, pr.b_moe_router_ms * inv_r,
                                pr.b_moe_routed_ms * inv_r, pr.b_moe_shexp_ms * inv_r, pr.b_head_ms * inv_r,
                                static_cast<long long>(eng.hot_head_hits()),
                                static_cast<long long>(eng.hot_head_fallbacks()));
                        }
                    } else {
                        std::fprintf(stderr,
                            "\n[tarkh-qwen4] run %d/%d: pp=%.2f tok/s (%zu tok, %.1f ms, majflt=%ld) | tg=%.2f tok/s (%d tok, %.1f ms, majflt=%ld) | kv=%.1f MiB%s\n",
                            r + 1, n_reps, pp_tps, ids.size(), pp_ms, flt1 - flt0,
                            tg_tps, n_gen, tg_ms, flt2 - flt1, eng.kv_ram_bytes() / 1048576.0,
                            format_kv_binkv_suffix(eng.kv_binkv_enabled(), eng.kv_binkv_q4_enabled()));
                        std::fflush(stderr);
                    }
                    if (eng.mflash_kv_enabled()) {
                        eng.mflash_kv_store().print_summary(/*force=*/true);
                    }
                    if (bench_report && r + 1 == n_reps) {
                        therm.finish();
                        TarkhBenchReportV2 rep;
                        rep.gpu_name = eng.gpu_device_name();
                        rep.model_path = tarkh_path;
                        rep.format = tarkh_format_str;
                        rep.compute_mode = eng.active_compute_mode_name();
                        rep.power_mode = opts.power_mode;
                        rep.threads = pool.n_threads();
                        rep.ctx = eng.max_ctx();
                        rep.prompt_tokens = static_cast<int>(ids.size());
                        rep.decode_tokens = n_gen;
                        rep.prefill_tps = pp_tps;
                        rep.decode_tps = tg_tps;
                        rep.ttft_ms = pp_ms;
                        rep.prefill_ms = pp_ms;
                        rep.decode_ms = tg_ms;
                        rep.spec_mode = (verify_steps > 0)
                            ? (e3.loaded() ? (suffix_rds > 0 ? "EAGLE-3+SUFFIX" : "EAGLE-3")
                              : (df2.loaded() ? (suffix_rds > 0 ? "DFLASH-2+SUFFIX" : "DFLASH-2")
                              : (q4_dspark.loaded() ? (suffix_rds > 0 ? "DSPARK+SUFFIX" : "DSPARK")
                              : (mtp.loaded() ? (suffix_rds > 0 ? "MTP+SUFFIX" : "MTP") : "SUFFIX"))))
                            : "none";
                        rep.spec_acc_pct = (total_drafted > 0) ? (100.0 * total_accepted / total_drafted) : 0.0;
                        if (verify_steps > 0) {
                            rep.spec_mean_len = static_cast<double>(std::max(1, gen_steps)) / std::max(1, verify_steps + plain_steps);
                        }
                        if (!ids.empty() && disk_restored_n > 0) {
                            rep.kv_prefix_cache_hit_pct = std::min(100.0, 100.0 * static_cast<double>(disk_restored_n) / static_cast<double>(ids.size()));
                        }
                        rep.majflt_decode = flt2 - flt1;
                        fill_engine_cache_metrics(rep, eng);
                        rep.apply_thermal(therm);
                        emit_tarkh_bench_report_v2(rep);
                    }
                }
                return 0;
            }

            if (is_nanbeige_tarkh) {
                const char * auto_bk_env = std::getenv("QUANTA_AUTO_BINKV");
                const bool auto_bk_ok = !(auto_bk_env && auto_bk_env[0] == '0');
                if (auto_bk_ok && !kv_sparse_k_explicit && opts.max_ctx >= 16384 && !opts.kv_binkv && opts.kv_sparse_k <= 0) {
                    opts.kv_binkv = true;
                    opts.kv_binkv_q4 = true;
                    opts.kv_sparse_k = 256;
                }
                const bool spill_requested = !opts.kv_spill_dir.empty();
                const auto nprobe = qc::NanbeigeEngine::probe_tarkh_kv_metadata(tarkh_path);
                uint64_t mem_tot_mib = 0, mem_avail_mib = 0, swap_tot_mib = 0, swap_used_mib = 0;
                double rss_mib = 0.0;
                qc::read_memory_telemetry(mem_tot_mib, mem_avail_mib, swap_tot_mib, swap_used_mib, rss_mib);
                const int mf_env = qc::read_mflash_kv_env();
                // <=17 GiB covers 8/12/16 GB mobile devices & Raspberry Pi 5 16 GB; 32+ GB stays Full-RAM.
                const bool mf_auto = (opts.max_ctx >= 32768) && opts.kv_binkv_q4 &&
                                     (mem_tot_mib > 0 && mem_tot_mib <= 17408ULL);
                const bool mf_explicit_on = (mf_env == 1) || (!opts.kv_mflash_disable && opts.kv_mflash && mf_env != 0);
                const bool mf_want = (mf_env != 0) && !opts.kv_mflash_disable &&
                                     (mf_explicit_on || mf_auto);
                if (mf_want) opts.kv_mflash = true;
                const bool paged_spill_requested = spill_requested && !mf_want;
                constexpr uint64_t kMiB = 1024ULL * 1024ULL;
                int safe_ram_ctx = opts.max_ctx;
                uint64_t est_kv_bpt = 0ULL;
                if (mem_tot_mib > 0) {
                    qc::KvRamBudgetInput kin;
                    kin.total_ram_bytes = mem_tot_mib * kMiB;
                    kin.active_weights_bytes = nprobe.active_weights_bytes;
                    kin.workspace_bytes = 320ULL * kMiB;
                    const int bk_extra = opts.kv_binkv
                        ? (nprobe.n_head_kv * ((nprobe.head_dim <= 128) ? 20 : 36))
                        : 0;
                    if (mf_want) {
                        const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(
                            nprobe.n_head_kv, nprobe.head_dim, opts.kv_k8v4);
                        const size_t denom = std::max<size_t>(1u, static_cast<size_t>(nprobe.n_full) * blk_stride);
                        int auto_hb = static_cast<int>((96ULL * kMiB + denom / 2u) / denom);
                        auto_hb = std::max(32, std::min(512, ((auto_hb + 7) / 8) * 8));
                        const int env_hb = qc::read_mflash_hot_blocks_env();
                        const int eff_hb = (env_hb >= 8)
                            ? env_hb
                            : ((opts.kv_mflash_hot_blocks >= 8 &&
                                opts.kv_mflash_hot_blocks != qc::MFlashKvStore::kDefaultHotBlocks)
                                   ? opts.kv_mflash_hot_blocks
                                   : auto_hb);
                        kin.workspace_bytes += static_cast<uint64_t>(nprobe.n_full) *
                                               static_cast<uint64_t>(eff_hb) *
                                               static_cast<uint64_t>(blk_stride);
                        kin.kv_bytes_per_token = std::max<uint64_t>(
                            64ULL, static_cast<uint64_t>(nprobe.n_full) * static_cast<uint64_t>(bk_extra));
                    } else {
                        kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                            nprobe.n_full, nprobe.n_head_kv, nprobe.head_dim,
                            opts.kv_k8v4 && !paged_spill_requested, /*is_fp16=*/false, bk_extra);
                    }
                    est_kv_bpt = kin.kv_bytes_per_token;
                    kin.model_max_ctx = std::max(nprobe.model_max_ctx, 262144);
#if defined(__ANDROID__)
                    kin.is_android = true;
#else
                    kin.is_android = false;
#endif
                    const auto kbud = qc::compute_max_safe_ram_ctx(kin);
                    safe_ram_ctx = kbud.max_safe_ram_ctx;
                    if (!paged_spill_requested) {
                        if (opts.max_ctx > kbud.max_safe_ram_ctx) {
                            if (qc::tarkh_ctx_guard_enabled()) {
                                std::fprintf(stderr,
                                    "[tarkh-guard] WARNING: requested --ctx %d exceeds max_safe_ram_ctx=%d "
                                    "(arch=nanbeige_tarkh, RAM=%llu MiB, weights=%.0f MiB, kv=%.1f KiB/tok); clamping to %d.\n",
                                    opts.max_ctx, kbud.max_safe_ram_ctx,
                                    static_cast<unsigned long long>(mem_tot_mib),
                                    static_cast<double>(kin.active_weights_bytes) / static_cast<double>(kMiB),
                                    static_cast<double>(kin.kv_bytes_per_token) / 1024.0,
                                    kbud.max_safe_ram_ctx);
                                opts.max_ctx = kbud.max_safe_ram_ctx;
                            } else {
                                std::fprintf(stderr,
                                    "[tarkh-guard] bypassed via TARKH_CTX_GUARD=0: keeping --ctx %d (arch=nanbeige_tarkh, max_safe_ram_ctx=%d)\n",
                                    opts.max_ctx, kbud.max_safe_ram_ctx);
                            }
                        }
                        opts.kv_ram_hot_tokens = opts.max_ctx;
                    } else {
                        const int hot_ceiling = std::max(512, std::min(opts.max_ctx, kbud.max_safe_ram_ctx));
                        int eff_hot = kv_hot_tokens_set
                            ? std::clamp(opts.kv_ram_hot_tokens, 512, hot_ceiling)
                            : hot_ceiling;
                        opts.kv_ram_hot_tokens = std::max(512, (eff_hot / 512) * 512);
                    }
                }
                qc::ThreadPool pool(pool_init_threads);
                apply_cli_pool_threads(pool);
                qc::NanbeigeEngine nb(tarkh_path, pool, opts, verify_tarkh);

                // Wire frequency-ranked Hot-Vocab Cascade onto target TARKH lm_head when --hot-head + --hot-head-tau > 0
                if (!hot_head_path.empty() && opts.hot_head_tau > 0.0f) {
                    std::vector<int32_t> sl;
                    if (qc::tarkh::load_hot_vocab_bin(hot_head_path, sl, 32768) ||
                        qc::Eagle3Drafter::load_shortlist_only(hot_head_path, sl)) {
                        if (nb.set_hot_head_tarkh(sl, opts.hot_head_tau, 16384, 32768)) {
                            std::fprintf(stderr, "[tarkh-nanbeige] packed Hot-Vocab target lm_head (%d rows, tau=%.2f)\n",
                                         nb.hot_head_tarkh_size(), opts.hot_head_tau);
                        }
                    }
                }

                qc::Qwen4Eagle3Drafter nb_e3;
                if (!eagle3_path.empty() && spec_k > 0) {
                    if (!spec_k_set) spec_k = 4;
                    if (nb_e3.load(eagle3_path, nb.tok_embd_tensor(), nb.output_tensor(), pool, opts.max_ctx,
                                   [&nb](int32_t tid, float * dst) { nb.read_tok_embd(tid, dst); })) {
                        nb.set_df2_taps(nb_e3.tap_layers(), false);
                        std::fprintf(stderr,
                            "[tarkh-nanbeige] loaded EAGLE-3 drafter %s (S=%d, taps=%d, spec_k=%d, prepack=%d)\n",
                            eagle3_path.c_str(), nb_e3.shortlist_size(), nb_e3.n_taps(),
                            spec_k, nb_e3.prepacked() ? 1 : 0);
                        if (opts.hot_head_tau > 0.0f && hot_head_path.empty()) {
                            if (nb.set_hot_head_tarkh(nb_e3.shortlist(), opts.hot_head_tau, 16384, 32768)) {
                                std::fprintf(stderr, "[tarkh-nanbeige] packed Hot-%d TARKH lm_head from EAGLE-3 shortlist (tau=%.2f)\n",
                                             nb.hot_head_tarkh_size(), opts.hot_head_tau);
                            }
                        }
                    } else {
                        std::fprintf(stderr, "[tarkh-nanbeige] WARNING: failed to load EAGLE-3 drafter %s\n", eagle3_path.c_str());
                    }
                }

                qc::Qwen4Dflash2Drafter nb_df2;
                if (!nb_e3.loaded() && !dflash2_path.empty() && spec_k > 0) {
                    if (!spec_k_set) spec_k = 7;
                    nb.ensure_tarkh_drafter_tensors(true, true);
                    const int nb_df2_vocab = df2_vocab_set ? df2_vocab : 0;
                    const bool force_full_df2 = (df2_vocab_set && df2_vocab == 0);
                    if (nb_df2.load(dflash2_path, nb.tok_embd_tensor(), nb.output_tensor(), pool, nb_df2_vocab,
                                    [&nb](int32_t tid, float * dst) { nb.read_tok_embd(tid, dst); },
                                    {}, force_full_df2)) {
                        const bool blk_in = (draft_tap == "block-input" || draft_tap == "block_input" || draft_tap == "block");
                        nb.set_df2_taps(nb_df2.tap_layers(), blk_in);
                        int hot_packed = nb_df2.packed_draft_vocab();
                        if (!hot_head_path.empty() && !force_full_df2 && (!nb_df2.has_embedded_shortlist() || df2_vocab_set)) {
                            std::vector<int32_t> sl;
                            if (qc::Eagle3Drafter::load_shortlist_only(hot_head_path, sl) ||
                                qc::tarkh::load_hot_vocab_bin(hot_head_path, sl, 32768)) {
                                hot_packed = nb_df2.load_hot_vocab_ids(sl, nb_df2_vocab);
                                nb.set_exact_probe_ids(sl);
                            } else {
                                hot_packed = nb_df2.load_hot_vocab(hot_head_path, nb_df2_vocab);
                            }
                        } else if (nb_df2.has_embedded_shortlist()) {
                            nb.set_exact_probe_ids(nb_df2.embedded_shortlist());
                        }
                        if (nb_df2.packed_draft_vocab() > 0) {
                            nb_df2.detach_output_w();
                            nb.release_tarkh_mtp_out();
                        }
                        std::fprintf(stderr, "[tarkh-nanbeige] loaded DFlash2 drafter %s (B=%d, spec_k=%d, conf=%.2f, hot_v=%d, emb_sl=%d)\n",
                                     dflash2_path.c_str(), nb_df2.block_size(), spec_k, draft_conf, hot_packed,
                                     nb_df2.has_embedded_shortlist() ? static_cast<int>(nb_df2.embedded_shortlist().size()) : 0);
                    } else {
                        nb.release_tarkh_mtp_out();
                        std::fprintf(stderr, "[tarkh-nanbeige] WARN: failed to load DFlash2 drafter %s\n", dflash2_path.c_str());
                    }
                }

                std::fprintf(stderr,
                    "[tarkh-nanbeige] ready: ctx=%d | compute=%s | k8v4=%d kv_sparse=%s(%d) paged=%d mflash=%d | kv_ram=%.1f MiB | e3=%d dflash2=%d\n",
                    nb.config().max_ctx, nb.compute_mode_summary().c_str(), opts.kv_k8v4 ? 1 : 0,
                    format_kv_sparse_tag(opts.kv_binkv, opts.kv_binkv_q4, opts.kv_sparse_k, "MSA2"),
                    opts.kv_sparse_k,
                    nb.paged_kv_enabled() ? 1 : 0, nb.mflash_kv_enabled() ? 1 : 0,
                    nb.kv_ram_bytes() / 1048576.0, nb_e3.loaded() ? 1 : 0, nb_df2.loaded() ? 1 : 0);

                qc::KvTelemetryInfo kv_tel;
                kv_tel.max_safe_ram_ctx = safe_ram_ctx;
                kv_tel.kv_bytes_per_tok = (est_kv_bpt > 0ULL)
                    ? est_kv_bpt
                    : ((nb.config().max_ctx > 0) ? (nb.kv_ram_bytes() / static_cast<uint64_t>(nb.config().max_ctx)) : 0ULL);
                kv_tel.kv_ram_mb = nb.kv_ram_bytes() / 1048576.0;
                kv_tel.kv_spill_enabled = nb.paged_kv_enabled() || nb.mflash_kv_enabled();
                kv_tel.kv_spill_dir = nb.mflash_kv_enabled() ? nb.mflash_kv_store().active_spill_dir() : opts.kv_spill_dir;
                kv_tel.kv_hot_tokens = nb.mflash_kv_enabled() ? nb.mflash_kv_store().hot_tokens() : opts.kv_ram_hot_tokens;
                setup_steer_for(nb, tarkh_path, nb.config().n_embd);

                if (cli_mode) {
                    if (!nb.has_tokenizer()) {
                        std::fprintf(stderr, "[tarkh-nanbeige] FATAL: --cli requires an embedded or sidecar tokenizer\n");
                        return 1;
                    }
                    auto cc = make_tarkh_cli_cfg("nanbeige", nb.config().max_ctx, opts.kv_k8v4, kv_tel);
                    return qc::run_tarkh_cli<qc::NanbeigeEngine>(
                        nb, nb.tokenizer(), pool, cc, nullptr, nullptr,
                        nb_df2.loaded() ? &nb_df2 : nullptr,
                        nb_e3.loaded() ? &nb_e3 : nullptr);
                }

                if (server_mode) {
                    if (port <= 0) port = 8080;
                    const std::string srv_key = resolve_server_api_key();
                    qc::QuantaHttpServer<qc::NanbeigeEngine> srv(
                        nb, nb.tokenizer(), alias, nb.config().max_ctx, srv_key,
                        slot_save_path, nullptr, &pool, spec_k, spec_min_p, nullptr, opts.lookup_max_t,
                        nb_df2.loaded() ? &nb_df2 : nullptr, draft_conf, false,
                        12, 0.14f, nb_e3.loaded() ? &nb_e3 : nullptr, nullptr, 3.0f, nullptr,
                        opts.cpu_duty_pct, opts.thermal_cap_c, opts.power_mode, kv_tel);
                    srv.set_spec_auto(spec_auto_attached);
                    srv.set_steer_runtime(&steer_rt);
                    srv.set_live_progress(log_progress, log_progress_ms);
                    return srv.run(host, port);
                }

                std::vector<int32_t> ids;
                if (!prompt_ids.empty()) {
                    ids = prompt_ids;
                } else {
                    std::string full_prompt = prompt_text.empty() ? default_cli_prompt(bench_report) : prompt_text;
                    if (nb.has_tokenizer() && full_prompt.find("<|im_start|>") == std::string::npos) {
                        full_prompt = "<|im_start|>user\n" + full_prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
                    }
                    ids = nb.has_tokenizer() ? nb.tokenizer().encode(full_prompt, true) : std::vector<int32_t>{1};
                }
                if (ids.empty()) ids.push_back(1);
                const int max_gen = decode_steps_set ? std::max(1, decode_steps) : 128;

                const int n_reps = repeats_set ? std::max(1, repeats) : 1;
                const int V = nb.config().n_vocab;
                auto argmax_v = [V](const std::vector<float> & lg) -> int32_t {
                    int32_t best = 0; float bv = lg[0];
                    for (int i = 1; i < V; ++i) if (lg[static_cast<size_t>(i)] > bv) { bv = lg[static_cast<size_t>(i)]; best = i; }
                    return best;
                };
                bench_wait_for_preload(nb, bench_report, "tarkh-nanbeige");
                for (int r = 0; r < n_reps; ++r) {
                    nb.reset_state();
                    nb.reset_profile();
                    if (nb_e3.loaded()) nb_e3.reset();
                    if (nb_df2.loaded()) nb_df2.reset();
                    if (bench_kv_pos > 0) {
                        if (bench_kv_pos >= nb.max_ctx()) {
                            std::fprintf(stderr, "[tarkh-nanbeige] FATAL: --bench-kv-pos %d invalid for ctx=%d\n",
                                         bench_kv_pos, nb.max_ctx());
                            return 1;
                        }
                        nb.seed_kv_bench_pos(bench_kv_pos);
                        std::fprintf(stderr, "[tarkh-nanbeige] seeded KV+BinKV to pos=%d (kv_ram=%.1f MiB) for steady-state long-ctx benchmark\n",
                                     bench_kv_pos, nb.kv_ram_bytes() / 1048576.0);
                    }
                    BenchThermalProbe therm;
                    therm.begin(bench_report);
                    const long flt0 = read_majflt();
                    const auto p0 = Clock::now();
                    nb.prefill(ids);
                    const auto p1 = Clock::now();
                    therm.sample();
                    const long flt1 = read_majflt();
                    const double pp_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();
                    if (nb_e3.loaded() && !ids.empty()) {
                        nb_e3.prefill_context(nb.batch_taps().data(), ids.data(), static_cast<int>(ids.size()));
                    } else if (nb_df2.loaded() && !ids.empty()) {
                        nb_df2.update_context(nb.batch_taps().data(), static_cast<int>(ids.size()), 0);
                    }
                    int32_t next = argmax_v(nb.logits());
                    int n_gen = 0, total_drafted = 0, total_accepted = 0, verify_steps = 0, plain_steps = 0;
                    double draft_ms = 0.0, verify_ms = 0.0;
                    qc::PowerGovernor gov(opts.cpu_duty_pct, opts.thermal_cap_c, &pool, -1, opts.power_mode);
                    const auto g0 = Clock::now();
                    auto emit = [&](int32_t tok) {
                        ++n_gen;
                        if (r == 0 && nb.has_tokenizer()) {
                            const std::string & pc = nb.tokenizer().decode_piece(tok);
                            std::fwrite(pc.data(), 1, pc.size(), stdout);
                            std::fflush(stdout);
                        }
                    };
                    auto is_eos = [&](int32_t t) {
                        return nb.has_tokenizer() && prompt_ids.empty() &&
                               (t == nb.tokenizer().eos_id() || t == 166101);
                    };
                    if (!is_eos(next)) {
                        emit(next);
                        qc::AdaptiveSpecCtrl nb_adapt {};
                        nb_adapt.reset(spec_adaptive, spec_k);
                        if (nb_e3.loaded() && spec_k > 0) {
                            qc::SpecTree tree {};
                            while (n_gen < max_gen && nb.pos() + 3 < nb.config().max_ctx) {
                                qc::ScopedPowerPace pace(gov);
                                const int rem = max_gen - n_gen;
                                const int base_pos = nb.pos();
                                const int eff_k = nb_adapt.effective_k(base_pos);
                                int n_d = 0;
                                if (eff_k > 0) {
                                    const int k_try = std::min({eff_k, rem, 5, nb.config().max_ctx - 3 - base_pos});
                                    const int t_cap = (eff_k < spec_k) ? std::min(tree_max_nodes, eff_k + 2) : tree_max_nodes;
                                    const int max_n = spec_tree
                                        ? std::min({t_cap, nb.config().max_ctx - 3 - base_pos, qc::SpecTree::kMaxNodes})
                                        : (k_try + 1);
                                    const float b_th = spec_tree ? tree_branch_thresh : 1.05f;
                                    const auto td0 = Clock::now();
                                    n_d = nb_e3.draft_tree(next, k_try, tree, max_n, b_th, 0.08f);
                                    draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                                }
                                if (n_d <= 0) {
                                    nb.step(next, true);
                                    nb_e3.commit_accepted(nb.last_tap().data(), &next, 1);
                                    ++plain_steps;
                                    next = argmax_v(nb.logits());
                                    if (is_eos(next)) break;
                                    emit(next);
                                    continue;
                                }
                                const int B = tree.n_nodes;
                                total_drafted += n_d;
                                ++verify_steps;
                                const auto tv0 = Clock::now();
                                if (spec_tree) nb.begin_spec_verify_tree(B, tree.parents);
                                nb.step_batch(tree.tokens, B, 0);
                                verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                                int acc_nodes[qc::SpecTree::kMaxNodes];
                                int n_acc_path = 0;
                                acc_nodes[n_acc_path++] = 0;
                                int cur = 0;
                                int32_t bonus = -1;
                                bool hit_eos = false;
                                while (true) {
                                    const int32_t pred = argmax_v(nb.batch_logits()[static_cast<size_t>(cur)]);
                                    int matched = -1;
                                    for (int ch = cur + 1; ch < B; ++ch) {
                                        if (tree.parents[ch] == cur && tree.tokens[ch] == pred) { matched = ch; break; }
                                    }
                                    if (matched >= 0) {
                                        acc_nodes[n_acc_path++] = matched;
                                        ++total_accepted;
                                        cur = matched;
                                        if (is_eos(pred)) { hit_eos = true; break; }
                                        if (n_gen < max_gen) emit(pred);
                                        if (n_gen >= max_gen) { hit_eos = true; break; }
                                    } else {
                                        bonus = pred;
                                        break;
                                    }
                                }
                                if (!hit_eos && n_gen < max_gen && bonus >= 0) {
                                    if (is_eos(bonus)) hit_eos = true;
                                    else emit(bonus);
                                }
                                if (spec_tree) {
                                    nb.commit_spec_verify_path(acc_nodes, n_acc_path);
                                    const size_t tdim = static_cast<size_t>(nb_e3.n_taps()) * nb.config().n_embd;
                                    std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                    int32_t gtoks[qc::SpecTree::kMaxNodes];
                                    for (int k = 0; k < n_acc_path; ++k) {
                                        gtoks[k] = tree.tokens[acc_nodes[k]];
                                        std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                    nb.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                    tdim * sizeof(float));
                                    }
                                    nb_e3.commit_accepted(gtaps.data(), gtoks, n_acc_path);
                                } else {
                                    nb.truncate_kv(base_pos + n_acc_path);
                                    nb_e3.commit_accepted(nb.batch_taps().data(), tree.tokens, n_acc_path);
                                }
                                nb_adapt.observe_round(n_acc_path);
                                next = bonus;
                                if (hit_eos) break;
                            }
                        } else if (loop_spec && !nb_df2.loaded() && nb.config().num_loops >= 2) {
                            const int K_d = std::max(1, std::min(6, spec_k > 0 ? spec_k : 4));
                            const int H = nb.config().n_embd;
                            std::vector<float> h0_buf(static_cast<size_t>(K_d + 1) * H);
                            std::vector<int32_t> draft_toks(static_cast<size_t>(K_d + 1));
                            while (n_gen < max_gen && nb.pos() + K_d + 2 < nb.config().max_ctx) {
                                qc::ScopedPowerPace pace(gov);
                                const int start_p = nb.pos();
                                draft_toks[0] = next;
                                const auto td0 = Clock::now();
                                for (int k = 0; k < K_d; ++k) {
                                    draft_toks[k + 1] = nb.step_loop0_only(
                                        draft_toks[k], start_p + k,
                                        h0_buf.data() + static_cast<size_t>(k) * H, true);
                                }
                                nb.step_loop0_only(draft_toks[K_d], start_p + K_d,
                                                   h0_buf.data() + static_cast<size_t>(K_d) * H, false);
                                draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                                const auto tv0 = Clock::now();
                                nb.verify_from_loop1_batch(h0_buf.data(), K_d + 1);
                                verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                                total_drafted += K_d;
                                ++verify_steps;
                                int n_acc = 0;
                                int32_t bonus = -1;
                                bool hit_eos = false;
                                for (int j = 0; j < K_d; ++j) {
                                    const int32_t pred = argmax_v(nb.batch_logits()[static_cast<size_t>(j)]);
                                    if (pred == draft_toks[j + 1]) {
                                        ++n_acc; ++total_accepted;
                                        if (is_eos(pred)) { hit_eos = true; break; }
                                        if (n_gen < max_gen) emit(pred);
                                        if (n_gen >= max_gen) break;
                                    } else { bonus = pred; break; }
                                }
                                if (!hit_eos && n_gen < max_gen) {
                                    if (bonus < 0) bonus = argmax_v(nb.batch_logits()[static_cast<size_t>(K_d)]);
                                    if (is_eos(bonus)) hit_eos = true;
                                    else emit(bonus);
                                }
                                nb.truncate_kv(start_p + 1 + n_acc);
                                next = bonus;
                                if (hit_eos) break;
                            }
                        } else {
                        SpecGuard nb_guard {};
                        nb_guard.reset(nb_df2.loaded() && spec_k > 0 && read_tarkh_spec_guard_enabled());
                        while (n_gen < max_gen && nb.pos() < nb.config().max_ctx) {
                            qc::ScopedPowerPace pace(gov);
                            const int eff_k = (nb_df2.loaded() && !nb_guard.tripped && spec_k > 0) ? nb_adapt.effective_k(nb.pos()) : 0;
                            const bool nb_probe_b1 = nb_df2.loaded() && !nb_guard.tripped && nb_guard.want_b1_probe();
                            if (nb_df2.loaded() && !nb_guard.tripped && !nb_probe_b1 && eff_k > 0 && nb.pos() + 1 < nb.config().max_ctx) {
                                const int rem = max_gen - n_gen;
                                const int max_d = std::min({eff_k, nb_df2.block_size() - 1, rem, nb.config().max_ctx - nb.pos() - 1});
                                int32_t cand[16];
                                cand[0] = next;
                                const int base_pos = nb.pos();
                                const auto td0 = Clock::now();
                                const int n_d = nb_df2.draft(next, base_pos, max_d, cand + 1, nullptr, draft_conf);
                                const double rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                                draft_ms += rd_draft_ms;
                                if (n_d > 0) {
                                    const int B = 1 + n_d;
                                    total_drafted += n_d;
                                    ++verify_steps;
                                    const auto tv0 = Clock::now();
                                    nb.step_batch(cand, B, 0);
                                    const double rd_ver_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                                    verify_ms += rd_ver_ms;
                                    int n_acc = 0;
                                    int32_t bonus = -1;
                                    bool hit_eos = false;
                                    for (int j = 0; j < n_d; ++j) {
                                        const int32_t pred = argmax_v(nb.batch_logits()[static_cast<size_t>(j)]);
                                        if (pred == cand[j + 1]) {
                                            ++n_acc; ++total_accepted;
                                            if (is_eos(pred)) { hit_eos = true; break; }
                                            if (n_gen < max_gen) emit(pred);
                                            if (n_gen >= max_gen) break;
                                        } else { bonus = pred; break; }
                                    }
                                    if (!hit_eos && n_gen < max_gen) {
                                        if (bonus < 0) bonus = argmax_v(nb.batch_logits()[static_cast<size_t>(n_d)]);
                                        if (is_eos(bonus)) hit_eos = true;
                                        else emit(bonus);
                                    }
                                    nb.truncate_kv(base_pos + 1 + n_acc);
                                    const auto tc0 = Clock::now();
                                    nb_df2.update_context(nb.batch_taps().data(), 1 + n_acc, base_pos);
                                    const double rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    nb_adapt.observe_round(1 + n_acc);
                                    nb_guard.observe_spec_round(1 + n_acc, rd_draft_ms + rd_ver_ms + rd_ctx_ms);
                                    next = bonus;
                                    if (hit_eos) break;
                                    continue;
                                }
                            }
                            const int cur_p = nb.pos();
                            const auto tb1_0 = Clock::now();
                            nb.step(next, true);
                            const double tb1_ms = std::chrono::duration<double, std::milli>(Clock::now() - tb1_0).count();
                            if (nb_df2.loaded() && !nb_guard.tripped) {
                                nb_guard.observe_b1(tb1_ms);
                                nb_df2.update_context(nb.last_tap().data(), 1, cur_p);
                            }
                            ++plain_steps;
                            next = argmax_v(nb.logits());
                            if (is_eos(next)) break;
                            emit(next);
                        }
                        }
                        if (spec_adaptive) {
                            std::fprintf(stderr, " [adapt ema=%.2f shr=%d b1=%d]", nb_adapt.ema_mean_len, nb_adapt.shrink_steps, nb_adapt.b1_steps);
                        }
                    }
                    const auto g1 = Clock::now();
                    const long flt2 = read_majflt();
                    const double tg_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
                    const double pp_tps = ids.size() / std::max(1e-6, pp_ms * 1e-3);
                    const int gen_steps = std::max(0, n_gen - 1);
                    const double tg_tps = (gen_steps > 0) ? (gen_steps / std::max(1e-6, tg_ms * 1e-3)) : 0.0;
                    if (verify_steps > 0) {
                        const char * tag = nb_e3.loaded() ? "E3" : (nb_df2.loaded() ? "DF2" : "LOOPSPEC");
                        std::fprintf(stderr,
                            "\n[tarkh-nanbeige+%s] run %d/%d: pp=%.2f tok/s (%zu tok, %.1f ms, majflt=%ld) | tg=%.2f tok/s (%d tok, %.1f ms, majflt=%ld) | acc=%d/%d (%.1f%%) mean_len=%.2f (draft=%.1fms ver=%.1fms/rd) | kv=%.1f MiB%s\n",
                            tag, r + 1, n_reps, pp_tps, ids.size(), pp_ms, flt1 - flt0,
                            tg_tps, n_gen, tg_ms, flt2 - flt1,
                            total_accepted, total_drafted, 100.0 * total_accepted / std::max(1, total_drafted),
                            static_cast<double>(std::max(1, gen_steps)) / std::max(1, verify_steps + plain_steps),
                            draft_ms / std::max(1, verify_steps), verify_ms / std::max(1, verify_steps),
                            nb.kv_ram_bytes() / 1048576.0,
                            format_kv_binkv_suffix(opts.kv_binkv, opts.kv_binkv_q4));
                        std::fflush(stderr);
                    } else {
                        std::fprintf(stderr,
                            "\n[tarkh-nanbeige] run %d/%d: pp=%.2f tok/s (%zu tok, %.1f ms, majflt=%ld) | tg=%.2f tok/s (%d tok, %.1f ms, majflt=%ld) | kv=%.1f MiB%s\n",
                            r + 1, n_reps, pp_tps, ids.size(), pp_ms, flt1 - flt0,
                            tg_tps, n_gen, tg_ms, flt2 - flt1, nb.kv_ram_bytes() / 1048576.0,
                            format_kv_binkv_suffix(opts.kv_binkv, opts.kv_binkv_q4));
                        std::fflush(stderr);
                    }
                    if (opts.profile_detail) {
                        const auto & pr = nb.profile();
                        const double inv = 1.0 / std::max(1, pr.steps);
                        std::fprintf(stderr,
                            "  [profile-detail] calls=%d | attn_proj=%.1fms attn_kv=%.1fms ffn=%.1fms lm_head=%.1fms norm=%.1fms (total=%.1fms)\n",
                            pr.steps, pr.attn_proj_ms * inv, pr.attn_kv_ms * inv, pr.ffn_ms * inv, pr.lm_head_ms * inv, pr.norm_ms * inv,
                            (pr.attn_proj_ms + pr.attn_kv_ms + pr.ffn_ms + pr.lm_head_ms + pr.norm_ms) * inv);
                    }
                    if (bench_report && r + 1 == n_reps) {
                        therm.finish();
                        TarkhBenchReportV2 rep;
                        rep.gpu_name = nb.gpu_device_name();
                        rep.model_path = tarkh_path;
                        rep.format = tarkh_format_str;
                        rep.compute_mode = nb.active_compute_mode_name();
                        rep.power_mode = opts.power_mode;
                        rep.threads = pool.n_threads();
                        rep.ctx = nb.config().max_ctx;
                        rep.prompt_tokens = static_cast<int>(ids.size());
                        rep.decode_tokens = n_gen;
                        rep.prefill_tps = pp_tps;
                        rep.decode_tps = tg_tps;
                        rep.ttft_ms = pp_ms;
                        rep.prefill_ms = pp_ms;
                        rep.decode_ms = tg_ms;
                        rep.spec_mode = (verify_steps > 0)
                            ? (nb_e3.loaded() ? "EAGLE-3" : (nb_df2.loaded() ? "DFLASH-2" : "LOOPSPEC"))
                            : "none";
                        rep.spec_acc_pct = (total_drafted > 0) ? (100.0 * total_accepted / total_drafted) : 0.0;
                        if (verify_steps > 0) {
                            rep.spec_mean_len = static_cast<double>(std::max(1, gen_steps)) / std::max(1, verify_steps + plain_steps);
                        }
                        rep.majflt_decode = flt2 - flt1;
                        fill_engine_cache_metrics(rep, nb);
                        rep.apply_thermal(therm);
                        emit_tarkh_bench_report_v2(rep);
                    }
                }
                return 0;
            }

            if (is_minicpm5_tarkh) {
                const char * auto_bk_env = std::getenv("QUANTA_AUTO_BINKV");
                const bool auto_bk_ok = !(auto_bk_env && auto_bk_env[0] == '0');
                if (auto_bk_ok && !kv_sparse_k_explicit && opts.max_ctx >= 16384 && !opts.kv_binkv && opts.kv_sparse_k <= 0) {
                    opts.kv_binkv = true;
                    opts.kv_binkv_q4 = true;
                    opts.kv_sparse_k = 256;
                }
                bool spill_requested = !opts.kv_spill_dir.empty();
                const auto mprobe = qc::MiniCpm5Engine::probe_tarkh_kv_metadata(tarkh_path);
                qc::MiniCpm5Options mopts;
                mopts.max_ctx = opts.max_ctx;
                mopts.kv_k8v4 = opts.kv_k8v4;
                mopts.kv_k4v4 = opts.kv_k4v4;
                mopts.kv_spill_dir = opts.kv_spill_dir;
                mopts.kv_ram_hot_tokens = opts.kv_ram_hot_tokens;
                mopts.kv_cold_q4 = opts.kv_cold_q4;
                mopts.kv_sparse_k = opts.kv_sparse_k;
                mopts.kv_binkv = opts.kv_binkv;
                mopts.kv_binkv_q4 = opts.kv_binkv_q4;
                mopts.kv_binkv_adaptive = opts.kv_binkv_adaptive;
                mopts.kv_mflash = opts.kv_mflash;
                mopts.kv_mflash_disable = opts.kv_mflash_disable;
                mopts.kv_mflash_hot_blocks = opts.kv_mflash_hot_blocks;
                mopts.prefill_drop_cold = opts.prefill_drop_cold;
                mopts.expert_cache_mib = opts.expert_cache_mib;
                mopts.ram_reserve_mib = opts.ram_reserve_mib;
                mopts.hot_head_tau = opts.hot_head_tau;
                mopts.moe_top_p = opts.moe_top_p;
                mopts.moe_k_min = opts.moe_k_min;
                mopts.moe_spec_budget = opts.moe_spec_budget;
                mopts.moe_coprune_k = opts.moe_coprune_k;
                mopts.profile = opts.profile_detail;
                mopts.compute_mode = opts.compute_mode;
                mopts.vk_fp32 = opts.vk_fp32;
                uint64_t mem_tot_mib = 0, mem_avail_mib = 0, swap_tot_mib = 0, swap_used_mib = 0;
                double rss_mib = 0.0;
                qc::read_memory_telemetry(mem_tot_mib, mem_avail_mib, swap_tot_mib, swap_used_mib, rss_mib);
                const int mf_env = qc::read_mflash_kv_env();
                // <=17 GiB covers 8/12/16 GB mobile devices & Raspberry Pi 5 16 GB; 32+ GB stays Full-RAM.
                const bool mf_auto = (mopts.max_ctx >= 32768) && mopts.kv_binkv_q4 &&
                                     (mem_tot_mib > 0 && mem_tot_mib <= 17408ULL);
                const bool mf_explicit_on = (mf_env == 1) || (!mopts.kv_mflash_disable && mopts.kv_mflash && mf_env != 0);
                const bool mf_want = (mf_env != 0) && !mopts.kv_mflash_disable &&
                                     (mf_explicit_on || mf_auto);
                if (mf_want) mopts.kv_mflash = true;
                bool paged_spill_requested = spill_requested && !mf_want;
                constexpr uint64_t kMiB = 1024ULL * 1024ULL;
                int safe_ram_ctx = mopts.max_ctx;
                uint64_t est_kv_bpt = 0ULL;
                if (mem_tot_mib > 0) {
                    qc::KvRamBudgetInput kin;
                    kin.total_ram_bytes = mem_tot_mib * kMiB;
                    kin.active_weights_bytes = qc::estimate_tarkh_moe_resident_weights(mprobe.active_weights_bytes);
                    kin.evictable_mmap_avail_bytes = mem_avail_mib * kMiB;
                    kin.workspace_bytes = 320ULL * kMiB;
                    const int bk_extra = mopts.kv_binkv
                        ? (mprobe.n_head_kv * ((mprobe.head_dim <= 128) ? 20 : 36))
                        : 0;
                    if (mf_want) {
                        const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(
                            mprobe.n_head_kv, mprobe.head_dim, mopts.kv_k8v4);
                        int auto_hb = qc::MFlashKvStore::kDefaultHotBlocks;
                        if (blk_stride > 0u && mprobe.n_full > 0) {
                            const size_t raw_hb = (112ULL * kMiB) / (static_cast<size_t>(mprobe.n_full) * blk_stride);
                            auto_hb = std::clamp(static_cast<int>((raw_hb / 64u) * 64u), 256, qc::MFlashKvStore::kDefaultHotBlocks);
                        }
                        const int env_hb = qc::read_mflash_hot_blocks_env();
                        const int eff_hb = (env_hb >= 8)
                            ? env_hb
                            : ((mopts.kv_mflash_hot_blocks >= 8) ? mopts.kv_mflash_hot_blocks : auto_hb);
                        kin.workspace_bytes += static_cast<uint64_t>(mprobe.n_full) *
                                               static_cast<uint64_t>(eff_hb) *
                                               static_cast<uint64_t>(blk_stride);
                        kin.kv_bytes_per_token = std::max<uint64_t>(
                            64ULL, static_cast<uint64_t>(mprobe.n_full) * static_cast<uint64_t>(bk_extra));
                    } else {
                        kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                            mprobe.n_full, mprobe.n_head_kv, mprobe.head_dim,
                            mopts.kv_k8v4 && !paged_spill_requested, /*is_fp16=*/!mopts.kv_k8v4 && !paged_spill_requested, bk_extra);
                    }
                    est_kv_bpt = kin.kv_bytes_per_token;
                    kin.model_max_ctx = std::max(mprobe.model_max_ctx, 262144);
#if defined(__ANDROID__)
                    kin.is_android = true;
#else
                    kin.is_android = false;
#endif
                    const auto kbud = qc::compute_max_safe_ram_ctx(kin);
                    safe_ram_ctx = kbud.max_safe_ram_ctx;
                    if (!paged_spill_requested && !mf_want && mopts.max_ctx > kbud.max_safe_ram_ctx &&
                        mopts.max_ctx >= 65536 && !kv_cache_dir.empty()) {
                        mopts.kv_spill_dir = kv_cache_dir + "/spill";
                        paged_spill_requested = true;
                        std::fprintf(stderr,
                            "[tarkh-kv] Adaptive RAM->UFS PagedKV auto-enabled for MiniCPM5 at ctx=%d > max_safe_ram_ctx=%d (spill=%s)\n",
                            mopts.max_ctx, kbud.max_safe_ram_ctx, mopts.kv_spill_dir.c_str());
                    }
                    if (!paged_spill_requested) {
                        if (mopts.max_ctx > kbud.max_safe_ram_ctx) {
                            if (qc::tarkh_ctx_guard_enabled()) {
                                std::fprintf(stderr,
                                    "[tarkh-guard] WARNING: requested --ctx %d exceeds max_safe_ram_ctx=%d "
                                    "(arch=minicpm5_tarkh, RAM=%llu MiB, MemAvail=%llu MiB, est_res_weights=%.0f MiB, kv=%.1f KiB/tok); clamping to %d.\n",
                                    mopts.max_ctx, kbud.max_safe_ram_ctx,
                                    static_cast<unsigned long long>(mem_tot_mib),
                                    static_cast<unsigned long long>(mem_avail_mib),
                                    static_cast<double>(kin.active_weights_bytes) / static_cast<double>(kMiB),
                                    static_cast<double>(kin.kv_bytes_per_token) / 1024.0,
                                    kbud.max_safe_ram_ctx);
                                mopts.max_ctx = kbud.max_safe_ram_ctx;
                            } else {
                                std::fprintf(stderr,
                                    "[tarkh-guard] bypassed via TARKH_CTX_GUARD=0: keeping --ctx %d (arch=minicpm5_tarkh, max_safe_ram_ctx=%d)\n",
                                    mopts.max_ctx, kbud.max_safe_ram_ctx);
                            }
                        }
                        mopts.kv_ram_hot_tokens = mopts.max_ctx;
                    } else {
                        kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                            mprobe.n_full, mprobe.n_head_kv, mprobe.head_dim,
                            /*kv_k8v4=*/false, /*is_fp16=*/false, bk_extra);
                        const auto pbud = qc::compute_max_safe_ram_ctx(kin);
                        const int hot_ceiling = std::max(512, std::min(mopts.max_ctx, pbud.max_safe_ram_ctx));
                        int eff_hot = kv_hot_tokens_set
                            ? std::clamp(mopts.kv_ram_hot_tokens, 512, hot_ceiling)
                            : hot_ceiling;
                        mopts.kv_ram_hot_tokens = std::max(512, (eff_hot / 512) * 512);
                    }
                }
                qc::ThreadPool pool(pool_init_threads);
                apply_cli_pool_threads(pool);
                qc::MiniCpm5Engine cpm(tarkh_path, pool, mopts, verify_tarkh);

                const bool is_lowend_sbc =
#if defined(__ANDROID__)
                    false;
#else
                    qc::detect_arm64_4core_sbc() ||
                    (qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/false).silicon_profile ==
                     qc::TarkhSiliconProfile::CPU_ARM64_LOWEND_SBC);
#endif
                if (!tree_max_nodes_explicit) {
                    const auto & prof = qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/false);
                    if (is_lowend_sbc) {
                        // Dynamic marginal-utility tree budget (cap=7, min_cum_p=0.25, depth_sl=2048):
                        // deep 5-6 tok bursts when confident, early-stop to B=1..2 when uncertain!
                        tree_max_nodes = 7;
                        if (!spec_k_set) spec_k = 6;
                    } else if (prof.cpu_isa == "arm64_i8mm") {
                        // B=4 (2 exact SMMLA pairs) optimal on MiniCPM5 160E top-16 (+63% over B=8 -> 46+ tok/s EN code,
                        // with Eagle3AdaptiveCtrl instant B=1 zero-regression backoff on prose).
                        tree_max_nodes = 4;
                        if (!spec_k_set) spec_k = 3;
                    } else {
                        // x86_64 / Apple Silicon / ARMv8.2 non-i8mm: cap Tree-5 k=4 on MiniCPM5 160E top-16
                        // (avoids global Tree-12 expert fan-out explosion!).
                        tree_max_nodes = 5;
                        if (!spec_k_set) spec_k = 4;
                    }
                }

                qc::Qwen4Eagle3Drafter cpm_e3;
                if (!eagle3_path.empty() && spec_k > 0) {
                    if (!spec_k_set && !is_lowend_sbc) {
                        const auto & prof = qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/false);
                        spec_k = (prof.cpu_isa == "arm64_i8mm") ? 3 : 4;
                    }
                    if (cpm_e3.load(eagle3_path, cpm.tok_embd_tensor(), cpm.lm_head_tensor(), pool, mopts.max_ctx,
                                    [&cpm](int32_t tid, float * dst) { cpm.read_tok_embd_pub(tid, dst); })) {
                        cpm.set_dspark_taps(cpm_e3.tap_layers());
                        cpm.set_exact_probe_ids(cpm_e3.shortlist());
                        std::fprintf(stderr,
                            "[tarkh-minicpm5] loaded EAGLE-3 drafter %s (S=%d, taps=%d, tree=%d, spec_k=%d, prepack=%d)\n",
                            eagle3_path.c_str(), cpm_e3.shortlist_size(), cpm_e3.n_taps(),
                            tree_max_nodes, spec_k, cpm_e3.prepacked() ? 1 : 0);
                        if (mopts.hot_head_tau > 0.0f && hot_head_path.empty()) {
                            if (cpm.set_hot_head_tarkh(cpm_e3.shortlist(), mopts.hot_head_tau)) {
                                std::fprintf(stderr, "[tarkh-minicpm5] packed Hot-%d TARKH lm_head from EAGLE-3 shortlist (tau=%.2f)\n",
                                             cpm.hot_head_tarkh_size(), mopts.hot_head_tau);
                            }
                        }
                    } else {
                        std::fprintf(stderr, "[tarkh-minicpm5] WARN: failed to load EAGLE-3 drafter %s\n", eagle3_path.c_str());
                    }
                }
                if (!hot_head_path.empty() && (dspark_path.empty() || dspark_path == "off" || dspark_path == "none" || mopts.hot_head_tau > 0.0f)) {
                    std::vector<int32_t> sl;
                    if (qc::tarkh::load_hot_vocab_bin(hot_head_path, sl, 32768) ||
                        qc::Eagle3Drafter::load_shortlist_only(hot_head_path, sl)) {
                        if (mopts.hot_head_tau <= 0.0f) mopts.hot_head_tau = 4.5f;
                        if (cpm.set_hot_head_tarkh(sl, mopts.hot_head_tau)) {
                            std::fprintf(stderr, "[tarkh-minicpm5] packed Hot-%d TARKH lm_head from %s (tau=%.2f)\n",
                                         cpm.hot_head_tarkh_size(), hot_head_path.c_str(), mopts.hot_head_tau);
                        }
                    }
                }

                qc::Qwen4Dflash2Drafter cpm_df2;
                if (!cpm_e3.loaded() && !dflash2_path.empty() && spec_k > 0) {
                    if (!spec_k_set) spec_k = 7;
                    const int cpm_df2_vocab = df2_vocab_set ? df2_vocab : 0;
                    const bool force_full_df2 = (df2_vocab_set && df2_vocab == 0);
                    if (cpm_df2.load(dflash2_path, nullptr, nullptr, pool, cpm_df2_vocab,
                                     [&cpm](int32_t tid, float * dst) { cpm.read_tok_embd_pub(tid, dst); },
                                     [&cpm](int32_t row, float * dst) { cpm.decode_lm_head_row_tarkh(row, dst); },
                                     force_full_df2)) {
                        cpm.set_dspark_taps(cpm_df2.tap_layers());
                        int hot_packed = cpm_df2.packed_draft_vocab();
                        if (!hot_head_path.empty() && !force_full_df2 && (!cpm_df2.has_embedded_shortlist() || df2_vocab_set)) {
                            std::vector<int32_t> sl;
                            if (qc::Eagle3Drafter::load_shortlist_only(hot_head_path, sl) ||
                                qc::tarkh::load_hot_vocab_bin(hot_head_path, sl, 32768)) {
                                hot_packed = cpm_df2.load_hot_vocab_ids(sl, cpm_df2_vocab);
                                cpm.set_exact_probe_ids(sl);
                            } else {
                                hot_packed = cpm_df2.load_hot_vocab(hot_head_path, cpm_df2_vocab);
                            }
                        } else if (cpm_df2.has_embedded_shortlist()) {
                            cpm.set_exact_probe_ids(cpm_df2.embedded_shortlist());
                        }
                        if (hot_packed <= 0 && !cpm_df2.has_packed_draft_head()) {
                            const int take = (cpm_df2_vocab > 0) ? std::min(cpm_df2_vocab, cpm.config().vocab_size) : cpm.config().vocab_size;
                            std::vector<int32_t> seq_ids(static_cast<size_t>(take));
                            for (int i = 0; i < take; ++i) seq_ids[static_cast<size_t>(i)] = i;
                            hot_packed = cpm_df2.load_hot_vocab_ids(seq_ids, take);
                        }
                        std::fprintf(stderr, "[tarkh-minicpm5] loaded DFlash2 drafter %s (B=%d, spec_k=%d, conf=%.2f, hot_v=%d, emb_sl=%d)\n",
                                     dflash2_path.c_str(), cpm_df2.block_size(), spec_k, draft_conf, hot_packed,
                                     cpm_df2.has_embedded_shortlist() ? static_cast<int>(cpm_df2.embedded_shortlist().size()) : 0);
                    } else {
                        std::fprintf(stderr, "[tarkh-minicpm5] WARN: failed to load DFlash2 drafter %s\n", dflash2_path.c_str());
                    }
                }

                qc::MiniCpm5DsparkDrafter cpm_dspark;
                if (!cpm_e3.loaded() && !cpm_df2.loaded() && !dspark_path.empty() &&
                    dspark_path != "off" && dspark_path != "none" && spec_k > 0) {
                    const bool use_q4 = dspark_q4_set ? dspark_q4 : true;
                    if (cpm_dspark.load(dspark_path, cpm, pool, use_q4)) {
                        if (!hot_head_path.empty()) {
                            std::vector<int32_t> sl;
                            if (qc::tarkh::load_hot_vocab_bin(hot_head_path, sl, 32768) ||
                                qc::Eagle3Drafter::load_shortlist_only(hot_head_path, sl)) {
                                cpm_dspark.set_hot_shortlist(sl, cpm);
                                cpm.set_exact_probe_ids(sl);
                            }
                        }
                        std::fprintf(stderr,
                            "[tarkh-minicpm5] loaded DSpark drafter %s (B=%d, mem=%.1f MiB, q4=%d, hot_v=%d, k=%d, pmin=%.2f)\n",
                            dspark_path.c_str(), cpm_dspark.block_size(), cpm_dspark.model_mem_mib(),
                            use_q4 ? 1 : 0, cpm_dspark.hot_vocab_size(),
                            dspark_k_set ? dspark_k : (spec_k_set ? spec_k : cpm_dspark.block_size()), dspark_pmin);
                        if (!dspark_pack_out.empty()) {
                            if (cpm_dspark.save_prepacked_q4(dspark_pack_out)) {
                                std::fprintf(stderr, "[tarkh-minicpm5] exported pre-packed DSPK0001 Q4 binary -> %s\n", dspark_pack_out.c_str());
                            } else {
                                std::fprintf(stderr, "[tarkh-minicpm5] WARN: failed to export DSPK0001 to %s\n", dspark_pack_out.c_str());
                            }
                        }
                    } else {
                        std::fprintf(stderr, "[tarkh-minicpm5] WARN: failed to load DSpark drafter %s\n", dspark_path.c_str());
                    }
                }

                std::fprintf(stderr,
                    "[tarkh-minicpm5] ready: ctx=%d | compute=%s | k8v4=%d kv_sparse=%s(%d) ace_p=%.2f paged=%d mflash=%d | kv_ram=%.1f MiB | e3=%d df2=%d dspark=%d\n",
                    cpm.config().max_ctx, cpm.compute_mode_summary().c_str(), mopts.kv_k8v4 ? 1 : 0,
                    format_kv_sparse_tag(cpm.kv_binkv_enabled(), cpm.kv_binkv_q4_enabled(), mopts.kv_sparse_k, "MSA2"),
                    mopts.kv_sparse_k, mopts.moe_top_p,
                    cpm.paged_kv_enabled() ? 1 : 0, cpm.mflash_kv_enabled() ? 1 : 0, cpm.kv_ram_bytes() / 1048576.0,
                    cpm_e3.loaded() ? 1 : 0, cpm_df2.loaded() ? 1 : 0, cpm_dspark.loaded() ? 1 : 0);

                qc::KvTelemetryInfo kv_tel;
                kv_tel.max_safe_ram_ctx = safe_ram_ctx;
                kv_tel.kv_bytes_per_tok = (est_kv_bpt > 0ULL)
                    ? est_kv_bpt
                    : ((cpm.config().max_ctx > 0) ? (cpm.kv_ram_bytes() / static_cast<uint64_t>(cpm.config().max_ctx)) : 0ULL);
                kv_tel.kv_ram_mb = cpm.kv_ram_bytes() / 1048576.0;
                kv_tel.kv_spill_enabled = cpm.paged_kv_enabled() || cpm.mflash_kv_enabled();
                kv_tel.kv_spill_dir = cpm.mflash_kv_enabled() ? cpm.mflash_kv_store().active_spill_dir() : mopts.kv_spill_dir;
                kv_tel.kv_hot_tokens = cpm.mflash_kv_enabled() ? cpm.mflash_kv_store().hot_tokens() : mopts.kv_ram_hot_tokens;
                setup_steer_for(cpm, tarkh_path, cpm.config().n_embd);
                if (!extract_steer_out.empty()) {
                    return qc::run_native_steer_extract(
                        cpm, cpm.tokenizer(), "minicpm5_moe",
                        cpm.config().n_layer, cpm.config().n_embd, cpm.config().vocab_size,
                        extract_steer_out, extract_steer_report, extract_target_kl);
                }
                if (!dump_logits_path.empty() || !compare_logits_path.empty()) {
                    return qc::run_native_kl_audit(
                        cpm, cpm.tokenizer(), cpm.config().vocab_size,
                        dump_logits_path, compare_logits_path, kl_report_path);
                }

                if (cli_mode) {
                    if (!cpm.has_tokenizer()) {
                        std::fprintf(stderr, "[tarkh-minicpm5] FATAL: --cli requires an embedded or sidecar tokenizer\n");
                        return 1;
                    }
                    auto cc = make_tarkh_cli_cfg("minicpm5_moe", cpm.config().max_ctx, mopts.kv_k8v4, kv_tel);
                    cc.spec_k = (cpm_e3.loaded() || cpm_df2.loaded() || cpm_dspark.loaded())
                        ? (spec_k_set ? spec_k : (cpm_df2.loaded() ? 7 : (cpm_dspark.loaded() ? std::min(dspark_k, cpm_dspark.block_size()) : spec_k)))
                        : (spec_k_set ? spec_k : 0);
                    return qc::run_tarkh_cli<qc::MiniCpm5Engine>(
                        cpm, cpm.tokenizer(), pool, cc, nullptr, nullptr,
                        cpm_df2.loaded() ? &cpm_df2 : nullptr,
                        cpm_e3.loaded() ? &cpm_e3 : nullptr,
                        cpm_dspark.loaded() ? &cpm_dspark : nullptr);
                }

                if (server_mode) {
                    if (port <= 0) port = 8080;
                    const std::string srv_key = resolve_server_api_key();
                    const int eff_k = (cpm_e3.loaded() || cpm_df2.loaded() || cpm_dspark.loaded())
                        ? (spec_k_set ? spec_k : (cpm_df2.loaded() ? 7 : (cpm_dspark.loaded() ? std::min(dspark_k, cpm_dspark.block_size()) : spec_k)))
                        : (spec_k_set ? spec_k : 0);
                    qc::QuantaHttpServer<qc::MiniCpm5Engine> server(
                        cpm, cpm.tokenizer(), alias, cpm.config().max_ctx, srv_key,
                        slot_save_path, nullptr, &pool, eff_k, spec_min_p,
                        nullptr, opts.lookup_max_t, cpm_df2.loaded() ? &cpm_df2 : nullptr,
                        cpm_dspark.loaded() ? dspark_pmin : draft_conf,
                        spec_tree || cpm_e3.loaded(), tree_max_nodes, tree_branch_thresh,
                        cpm_e3.loaded() ? &cpm_e3 : nullptr,
                        cpm_dspark.loaded() ? &cpm_dspark : nullptr, 3.0f, nullptr,
                        opts.cpu_duty_pct, opts.thermal_cap_c, opts.power_mode, kv_tel, kv_cache_dir);
                    server.set_spec_auto(spec_auto_attached);
                    server.set_steer_runtime(&steer_rt);
                    server.set_live_progress(log_progress, log_progress_ms);
                    return server.run(host, port);
                }

                std::vector<int32_t> ids;
                if (!prompt_ids.empty()) {
                    ids = prompt_ids;
                } else {
                    std::string full_prompt = prompt_text.empty() ? default_cli_prompt(bench_report) : prompt_text;
                    if (cpm.has_tokenizer() && full_prompt.find("<|im_start|>") == std::string::npos) {
                        full_prompt = "<|im_start|>user\n" + full_prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
                    }
                    ids = cpm.has_tokenizer() ? cpm.tokenizer().encode(full_prompt, true) : std::vector<int32_t>{1};
                }
                if (ids.empty()) ids.push_back(1);
                const int max_gen = decode_steps_set ? std::max(1, decode_steps) : 128;

                const int n_reps = repeats_set ? std::max(1, repeats) : 1;
                const int V = cpm.config().n_vocab;
                auto argmax_v = [V](const std::vector<float> & lg) -> int32_t {
                    int32_t best = 0; float bv = lg[0];
                    for (int i = 1; i < V; ++i) if (lg[static_cast<size_t>(i)] > bv) { bv = lg[static_cast<size_t>(i)]; best = i; }
                    return best;
                };
                auto is_eos = [&](int32_t t) {
                    return cpm.has_tokenizer() && prompt_ids.empty() &&
                           (t == cpm.tokenizer().eos_id() || t == 1 || t == 130073);
                };
                const bool has_neural_cpm = (spec_k > 0) && (cpm_e3.loaded() || cpm_df2.loaded() || cpm_dspark.loaded());
                const bool pl_on_cpm = qc::prompt_lookup_enabled(has_neural_cpm, spec_k, opts.lookup_max_t, lookup_max_t_set);
                const bool use_spec_cpm = has_neural_cpm || pl_on_cpm;
                qc::SamDrafter pl_cpm;
                const int32_t cpm_eos_tok = cpm.has_tokenizer() ? cpm.tokenizer().eos_id() : 1;
                auto is_cpm_pl_structured = [&](int32_t tok_id, const std::vector<int32_t> & h) -> bool {
                    if (!cpm.has_tokenizer()) return false;
                    if (qc::prompt_lookup_is_structured_piece(cpm.tokenizer().decode_piece(tok_id))) return true;
                    if (!h.empty() && qc::prompt_lookup_is_structured_piece(cpm.tokenizer().decode_piece(h.back()))) return true;
                    return false;
                };
                bench_wait_for_preload(cpm, bench_report, "tarkh-minicpm5");
                for (int r = 0; r < n_reps; ++r) {
                    cpm.reset_state();
                    cpm.reset_profile();
                    pl_cpm.reset();
                    if (cpm_e3.loaded()) cpm_e3.reset();
                    if (cpm_df2.loaded()) cpm_df2.reset();
                    if (cpm_dspark.loaded()) { cpm_dspark.reset(); cpm_dspark.reset_stats(); }
                    if (bench_kv_pos > 0) {
                        if (!cpm.seed_kv_bench_pos(bench_kv_pos)) {
                            std::fprintf(stderr, "[tarkh-minicpm5] FATAL: --bench-kv-pos %d invalid for ctx=%d\n",
                                         bench_kv_pos, mopts.max_ctx);
                            return 1;
                        }
                        std::fprintf(stderr, "[tarkh-minicpm5] seeded KV+BinKV to pos=%d (kv_ram=%.1f MiB) for steady-state long-ctx benchmark\n",
                                     bench_kv_pos, cpm.kv_ram_bytes() / 1048576.0);
                    }
                    BenchThermalProbe therm;
                    therm.begin(bench_report);
                    const long flt0 = read_majflt();
                    const auto p0 = Clock::now();
                    size_t cpm_disk_restored_n = 0;
                    bool cpm_disk_exact_logits = false;
                    if (!kv_cache_dir.empty() && bench_kv_pos == 0 && ids.size() >= qc::kv_disk_min_tokens()) {
                        std::vector<int32_t> restored_ids;
                        const auto dres = cpm.restore_kv_disk_cache(
                            kv_cache_dir, ids, qc::kv_disk_min_tokens(), 0, restored_ids, 0ULL);
                        if (dres.ok) {
                            cpm_disk_restored_n = dres.restored_tokens;
                            cpm_disk_exact_logits = dres.exact_logits_restored;
                            if (cpm_disk_restored_n == ids.size() && !cpm_disk_exact_logits && cpm_disk_restored_n > 0) {
                                --cpm_disk_restored_n;
                                cpm.truncate_pos(static_cast<int>(cpm_disk_restored_n));
                            }
                        }
                    }
                    uint64_t mem_tot_mib = 0, mem_avail_mib = 0;
                    qc::read_meminfo_mib(mem_tot_mib, mem_avail_mib);
                    qc::PowerGovernor gov(opts.cpu_duty_pct, opts.thermal_cap_c, &pool, -1, opts.power_mode);
                    const size_t pref_ch = resolve_cli_prefill_chunk(
                        /*is_tarkh=*/true, /*is_qwen4=*/false, /*is_minicpm5=*/true, /*is_inkling2=*/false, mem_avail_mib);
                    for (size_t i = cpm_disk_restored_n; i < ids.size(); ) {
                        const auto chunk_t0 = Clock::now();
                        const int ch = static_cast<int>(std::min<size_t>(pref_ch, ids.size() - i));
                        const bool last = (i + ch == ids.size());
                        cpm.step_batch(ids.data() + i, ch, last ? (ch - 1) : ch);
                        if (cpm_e3.loaded()) {
                            cpm_e3.commit_accepted(cpm.batch_taps().data(), ids.data() + i, ch);
                        } else if (cpm_df2.loaded()) {
                            cpm_df2.update_context(cpm.batch_taps().data(), ch, static_cast<int>(i));
                        } else if (cpm_dspark.loaded()) {
                            cpm_dspark.inject_prefill_chunk(cpm.batch_taps().data(), ch, static_cast<int>(i),
                                                            static_cast<int>(ids.size()));
                        }
                        i += ch;
                        if (!last && gov.enabled()) {
                            const int64_t ch_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                Clock::now() - chunk_t0).count();
                            gov.pace_prefill_chunk(ch_us);
                        }
                    }
                    if (r == 0 && !kv_cache_dir.empty() &&
                        ids.size() >= qc::kv_disk_min_tokens() && cpm_disk_restored_n < ids.size()) {
                        const auto sres = cpm.save_kv_disk_cache(kv_cache_dir, ids, 0ULL);
                        if (sres.ok) {
                            std::fprintf(stderr, "[kv-disk] saved %zu tokens in %.1f ms (%.1f MiB)\n",
                                         sres.saved_tokens, sres.elapsed_ms,
                                         static_cast<double>(sres.file_bytes) / 1048576.0);
                            std::fflush(stderr);
                        }
                    }
                    const auto p1 = Clock::now();
                    therm.sample();
                    const long flt1 = read_majflt();
                    const double pp_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();
                    int32_t next = argmax_v(cpm.logits());
                    int n_gen = 0, total_drafted = 0, total_accepted = 0, verify_steps = 0, plain_steps = 0, pl_rds = 0;
                    double draft_ms = 0.0, ctx_ms = 0.0, verify_ms = 0.0, peak_rd_tps = 0.0;
                    qc::AdaptiveSpecCtrl cpm_adapt {};
                    cpm_adapt.reset(spec_adaptive, spec_k);
                    const char * cpm_sa_env = std::getenv("QUANTA_SPEC_ADAPTIVE");
                    const bool cpm_e3_adapt_on = read_tarkh_spec_guard_enabled() &&
                        !(cpm_sa_env && (std::strcmp(cpm_sa_env, "0") == 0 || std::strcmp(cpm_sa_env, "off") == 0));
                    qc::Eagle3AdaptiveCtrl cpm_e3_ctrl {};
                    cpm_e3_ctrl.reset(cpm_e3_adapt_on);
                    auto emit = [&](int32_t tok) {
                        ++n_gen;
                        if (r == 0 && cpm.has_tokenizer()) {
                            const std::string & pc = cpm.tokenizer().decode_piece(tok);
                            std::fwrite(pc.data(), 1, pc.size(), stdout);
                            std::fflush(stdout);
                        }
                    };
                    const auto g0 = Clock::now();
                    if (!is_eos(next)) {
                        emit(next);
                        if (use_spec_cpm && n_gen < max_gen && cpm.pos() < cpm.config().max_ctx) {
                            std::vector<int32_t> hist = ids;
                            qc::SpecTree tree {};
                            SpecGuard cpm_guard {};
                            cpm_guard.reset((cpm_df2.loaded() || cpm_dspark.loaded()) && read_tarkh_spec_guard_enabled());
                            while (n_gen < max_gen && cpm.pos() < cpm.config().max_ctx) {
                                qc::ScopedPowerPace pace(gov);
                                const auto rd_t0 = Clock::now();
                                const int rem = max_gen - n_gen;
                                const int base_pos = cpm.pos();
                                const int ctx_left = cpm.config().max_ctx - base_pos;
                                if (ctx_left <= 0) break;
                                const int eff_k = ((cpm_df2.loaded() || cpm_dspark.loaded()) && cpm_guard.tripped) ? 0 : cpm_adapt.effective_k(base_pos);
                                const bool cpm_probe_b1 = (cpm_df2.loaded() || cpm_dspark.loaded()) && !cpm_guard.tripped && cpm_guard.want_b1_probe();
                                int cpm_e3_tree_n = 0, cpm_e3_k_star = 0;
                                const int turbo_tree_cap = is_lowend_sbc ? std::max(tree_max_nodes, 5) : std::max(tree_max_nodes, 6);
                                const bool cpm_e3_in_range = cpm_e3.loaded() && (base_pos < 4096) && (ctx_left > 3) && cpm_e3.is_synced(base_pos);
                                const bool cpm_e3_allow = cpm_e3_in_range && eff_k > 0 && rem > 1 &&
                                    cpm_e3_ctrl.select(tree_max_nodes, std::min({eff_k, rem, 6}), turbo_tree_cap, cpm_e3_tree_n, cpm_e3_k_star);
                                int32_t cand[65];
                                cand[0] = next;
                                int n_d = 0;
                                bool used_pl = false;
                                bool used_tree = false;
                                bool used_df2 = false;
                                bool used_dspark = false;
                                double rd_draft_ms = 0.0;
                                int cpm_e3_depth_used = 0;

                                // Front-runner: zero-RAM exact n-gram SAM/PromptLookup before neural drafters
                                // Capped at 7 drafts (B<=8) on MiniCPM5 160E top-16 to prevent routed-expert thrashing!
                                if (!cpm_probe_b1 && pl_on_cpm && rem > 1 && ctx_left > 1) {
                                    const int max_lookup = std::min({
                                        7,
                                        qc::SamDrafter::kDefaultMaxDraft,
                                        opts.lookup_max_t > 0 ? opts.lookup_max_t : qc::SamDrafter::kDefaultMaxDraft,
                                        rem - 1, ctx_left - 1});
                                    int mlen = 0;
                                    const int s_n = pl_cpm.propose(
                                        hist, next, max_lookup, cand + 1, &mlen,
                                        is_cpm_pl_structured(next, hist), cpm_e3_allow || cpm_df2.loaded() || cpm_dspark.loaded(),
                                        130000, cpm_eos_tok, 130073);
                                    if (s_n > 0) {
                                        n_d = s_n;
                                        used_pl = true;
                                        ++pl_rds;
                                    }
                                }
                                if (n_d == 0 && cpm_e3_allow && cpm_e3_k_star > 0 && cpm_e3_tree_n >= 2) {
                                    const int k_try = std::min({cpm_e3_k_star, rem, 6});
                                    const int max_n = std::min({cpm_e3_tree_n, ctx_left - 3, qc::SpecTree::kMaxNodes});
                                    const auto td0 = Clock::now();
                                    const float e3_min_p = is_lowend_sbc ? 0.25f : 0.12f;
                                    const int   e3_dsl   = is_lowend_sbc ? 2048  : 0;
                                    const float e3_bail  = 0.0f;
                                    n_d = cpm_e3.draft_tree(next, k_try, tree, max_n, tree_branch_thresh, e3_min_p, e3_dsl, e3_bail);
                                    draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                                    cpm_e3_depth_used = k_try;
                                    used_tree = (n_d > 0);
                                } else if (n_d == 0 && eff_k > 0 && cpm_df2.loaded() && !cpm_guard.tripped && !cpm_probe_b1 && rem > 1 && ctx_left > 2) {
                                    const int max_d = std::min({eff_k, cpm_df2.block_size() - 1, rem, ctx_left - 2, 15});
                                    const auto td0 = Clock::now();
                                    n_d = cpm_df2.draft(next, base_pos, max_d, cand + 1, nullptr, draft_conf);
                                    rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                                    draft_ms += rd_draft_ms;
                                    used_df2 = (n_d > 0);
                                } else if (n_d == 0 && eff_k > 0 && cpm_dspark.loaded() && !cpm_guard.tripped && !cpm_probe_b1 && rem > 1 && ctx_left > 2) {
                                    const int req_k = dspark_k_set ? dspark_k : (spec_k_set ? spec_k : cpm_dspark.block_size());
                                    const int max_d = std::min({req_k, cpm_dspark.block_size(), rem, ctx_left - 2});
                                    if (max_d > 0) {
                                        std::vector<int32_t> dspark_drafts;
                                        const auto td0 = Clock::now();
                                        cpm_dspark.draft(next, base_pos, cpm, max_d, dspark_pmin, dspark_drafts);
                                        rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                                        draft_ms += rd_draft_ms;
                                        n_d = static_cast<int>(dspark_drafts.size());
                                        for (int k = 0; k < n_d; ++k) cand[1 + k] = dspark_drafts[static_cast<size_t>(k)];
                                        used_dspark = (n_d > 0);
                                    }
                                }

                                if (n_d <= 0) {
                                    const auto tb1_0 = Clock::now();
                                    cpm.step(next, true);
                                    const double tb1_ms = std::chrono::duration<double, std::milli>(Clock::now() - tb1_0).count();
                                    if (cpm_e3_in_range) {
                                        const auto tc0 = Clock::now();
                                        cpm_e3.commit_accepted(cpm.last_tap().data(), &next, 1);
                                        ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    } else if (cpm_df2.loaded() && !cpm_guard.tripped) {
                                        cpm_guard.observe_b1(tb1_ms);
                                        const auto tc0 = Clock::now();
                                        cpm_df2.update_context(cpm.last_tap().data(), 1, base_pos);
                                        ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    } else if (cpm_dspark.loaded() && !cpm_guard.tripped) {
                                        const auto tc0 = Clock::now();
                                        cpm_dspark.inject(cpm.last_tap().data(), 1, base_pos);
                                        const double inj_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                        ctx_ms += inj_ms;
                                        if (rd_draft_ms > 0.0) {
                                            cpm_guard.observe_spec_round(1, rd_draft_ms + tb1_ms + inj_ms);
                                        } else {
                                            cpm_guard.observe_b1(tb1_ms);
                                        }
                                    }
                                    ++plain_steps;
                                    const double rd_s = std::chrono::duration<double>(Clock::now() - rd_t0).count();
                                    if (rd_s > 1e-6) peak_rd_tps = std::max(peak_rd_tps, 1.0 / rd_s);
                                    hist.push_back(next);
                                    pl_cpm.note_neural_round();
                                    next = argmax_v(cpm.logits());
                                    if (is_eos(next)) break;
                                    emit(next);
                                    continue;
                                }

                                if (used_tree) {
                                    const int B = tree.n_nodes;
                                    total_drafted += n_d;
                                    ++verify_steps;
                                    const auto tv0 = Clock::now();
                                    cpm.begin_spec_verify_tree(B, tree.parents);
                                    cpm.step_batch(tree.tokens, B, 0);
                                    verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                                    hist.push_back(next);
                                    int acc_nodes[qc::SpecTree::kMaxNodes];
                                    int n_acc_path = 0;
                                    acc_nodes[n_acc_path++] = 0;
                                    int cur = 0;
                                    int32_t bonus = -1;
                                    bool hit_eos = false;
                                    while (true) {
                                        const int32_t pred = argmax_v(cpm.batch_logits()[static_cast<size_t>(cur)]);
                                        int matched = -1;
                                        for (int ch = cur + 1; ch < B; ++ch) {
                                            if (tree.parents[ch] == cur && tree.tokens[ch] == pred) { matched = ch; break; }
                                        }
                                        if (matched >= 0) {
                                            acc_nodes[n_acc_path++] = matched;
                                            ++total_accepted;
                                            hist.push_back(pred);
                                            cur = matched;
                                            if (is_eos(pred)) { hit_eos = true; break; }
                                            if (n_gen < max_gen) emit(pred);
                                            if (n_gen >= max_gen) { hit_eos = true; break; }
                                        } else { bonus = pred; break; }
                                    }
                                    cpm.commit_spec_verify_path(acc_nodes, n_acc_path);
                                    const auto tc0 = Clock::now();
                                    const size_t tdim = static_cast<size_t>(cpm.df2_n_taps()) * cpm.config().n_embd;
                                    std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                    int32_t gtoks[qc::SpecTree::kMaxNodes];
                                    for (int k = 0; k < n_acc_path; ++k) {
                                        gtoks[k] = tree.tokens[acc_nodes[k]];
                                        std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                    cpm.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                    tdim * sizeof(float));
                                    }
                                    cpm_e3.commit_accepted(gtaps.data(), gtoks, n_acc_path);
                                    ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    const double rd_s = std::chrono::duration<double>(Clock::now() - rd_t0).count();
                                    if (rd_s > 1e-6) peak_rd_tps = std::max(peak_rd_tps, static_cast<double>(n_acc_path) / rd_s);
                                    pl_cpm.note_neural_round();
                                    cpm_adapt.observe_round(n_acc_path);
                                    cpm_e3_ctrl.observe(std::max(0, n_acc_path - 1), std::max(1, cpm_e3_depth_used));
                                    if (hit_eos || n_gen >= max_gen) break;
                                    if (is_eos(bonus)) break;
                                    emit(bonus);
                                    next = bonus;
                                    continue;
                                }

                                const int B = 1 + n_d;
                                total_drafted += n_d;
                                ++verify_steps;
                                const auto tv0 = Clock::now();
                                cpm.begin_spec_verify(B);
                                cpm.eval_batch(cand, B, true);
                                const double rd_ver_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                                verify_ms += rd_ver_ms;
                                hist.push_back(next);
                                int n_acc = 0;
                                int32_t bonus = -1;
                                bool hit_eos = false;
                                for (int j = 0; j < n_d; ++j) {
                                    const int32_t pred = argmax_v(cpm.batch_logits()[static_cast<size_t>(j)]);
                                    if (pred == cand[j + 1]) {
                                        ++n_acc; ++total_accepted;
                                        hist.push_back(pred);
                                        if (is_eos(pred)) { hit_eos = true; break; }
                                        if (n_gen < max_gen) emit(pred);
                                        if (n_gen >= max_gen) break;
                                    } else { bonus = pred; break; }
                                }
                                if (!hit_eos && n_gen < max_gen) {
                                    if (bonus < 0) bonus = argmax_v(cpm.batch_logits()[static_cast<size_t>(n_d)]);
                                    if (is_eos(bonus)) hit_eos = true;
                                    else emit(bonus);
                                }
                                cpm.commit_spec_verify(1 + n_acc);
                                double rd_ctx_ms = 0.0;
                                if (cpm_e3_in_range) {
                                    const auto tc0 = Clock::now();
                                    cpm_e3.commit_accepted(cpm.batch_taps().data(), cand, 1 + n_acc);
                                    rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    ctx_ms += rd_ctx_ms;
                                } else if (cpm_df2.loaded() && !cpm_guard.tripped) {
                                    const auto tc0 = Clock::now();
                                    cpm_df2.update_context(cpm.batch_taps().data(), 1 + n_acc, base_pos);
                                    rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    ctx_ms += rd_ctx_ms;
                                } else if (cpm_dspark.loaded() && !cpm_guard.tripped) {
                                    if (used_dspark) cpm_dspark.record_accepted(n_acc);
                                    const auto tc0 = Clock::now();
                                    cpm_dspark.inject(cpm.batch_taps().data(), 1 + n_acc, base_pos);
                                    rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    ctx_ms += rd_ctx_ms;
                                }
                                const double rd_s = std::chrono::duration<double>(Clock::now() - rd_t0).count();
                                if (rd_s > 1e-6) peak_rd_tps = std::max(peak_rd_tps, static_cast<double>(1 + n_acc) / rd_s);
                                if (used_pl) {
                                    pl_cpm.note_result(n_d, n_acc);
                                    cpm_e3_ctrl.observe_suffix(n_acc);
                                } else {
                                    pl_cpm.note_neural_round();
                                }
                                if (!used_pl) cpm_adapt.observe_round(1 + n_acc);
                                if (used_df2 || used_dspark) cpm_guard.observe_spec_round(1 + n_acc, rd_draft_ms + rd_ver_ms + rd_ctx_ms);
                                next = bonus;
                                if (hit_eos || n_gen >= max_gen) break;
                            }
                        } else {
                            while (n_gen < max_gen && cpm.pos() < cpm.config().max_ctx) {
                                qc::ScopedPowerPace pace(gov);
                                cpm.step(next, true);
                                next = argmax_v(cpm.logits());
                                if (is_eos(next)) break;
                                emit(next);
                            }
                        }
                        if (spec_adaptive || cpm_e3_adapt_on) {
                            std::fprintf(stderr, " [adapt ema=%.2f b1=%d]", cpm_e3.loaded() ? cpm_e3_ctrl.ema_acc : cpm_adapt.ema_mean_len, cpm_e3.loaded() ? cpm_e3_ctrl.b1_skips : cpm_adapt.b1_steps);
                        }
                    }
                    const auto g1 = Clock::now();
                    const long flt2 = read_majflt();
                    const double tg_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
                    const double pp_tps = ids.size() / std::max(1e-6, pp_ms * 1e-3);
                    const int gen_steps = std::max(0, n_gen - 1);
                    const double tg_tps = (gen_steps > 0) ? (gen_steps / std::max(1e-6, tg_ms * 1e-3)) : 0.0;
                    if (verify_steps > 0) {
                        const char * tag = cpm_e3.loaded() ? (pl_rds > 0 ? "E3+PL" : "E3")
                                         : (cpm_df2.loaded() ? (pl_rds > 0 ? "DF2+PL" : "DF2")
                                         : (cpm_dspark.loaded() ? (pl_rds > 0 ? "DSPARK+PL" : "DSPARK") : "PL"));
                        std::fprintf(stderr,
                            "\n[tarkh-minicpm5+%s] run %d/%d: pp=%.2f tok/s (%zu tok, %.1f ms, majflt=%ld) | tg=%.2f tok/s (peak=%.2f, %d tok, %.1f ms, majflt=%ld) | acc=%d/%d mean_len=%.2f | pl=%d (draft=%.1fms ctx=%.1fms ver=%.1fms/rd) | kv=%.1f MiB%s\n",
                            tag, r + 1, n_reps, pp_tps, ids.size(), pp_ms, flt1 - flt0,
                            tg_tps, peak_rd_tps, n_gen, tg_ms, flt2 - flt1, total_accepted, total_drafted,
                            static_cast<double>(std::max(1, gen_steps)) / std::max(1, verify_steps + plain_steps),
                            pl_rds,
                            draft_ms / std::max(1, verify_steps), ctx_ms / std::max(1, verify_steps),
                            verify_ms / std::max(1, verify_steps), cpm.kv_ram_bytes() / 1048576.0,
                            format_kv_binkv_suffix(cpm.kv_binkv_enabled(), cpm.kv_binkv_q4_enabled()));
                        if (cpm_dspark.loaded() && cpm_dspark.stats().steps > 0) {
                            const auto & ds = cpm_dspark.stats();
                            std::fprintf(stderr,
                                "[tarkh-minicpm5-dspark] steps=%d drafted=%d accepted=%d | draft=%.1fms/st lmhead=%.1fms/st inject=%.1fms/st hot_v=%d\n",
                                ds.steps, ds.total_drafted, ds.total_accepted,
                                ds.draft_ms / ds.steps, ds.lmhead_ms / ds.steps, ds.inject_ms / ds.steps,
                                cpm_dspark.hot_vocab_size());
                        }
                        std::fflush(stderr);
                        pl_cpm.log_summary(stderr);
                    } else {
                        std::fprintf(stderr,
                            "\n[tarkh-minicpm5] run %d/%d: pp=%.2f tok/s (%zu tok, %.1f ms, majflt=%ld) | tg=%.2f tok/s (%d tok, %.1f ms, majflt=%ld) | kv=%.1f MiB%s\n",
                            r + 1, n_reps, pp_tps, ids.size(), pp_ms, flt1 - flt0,
                            tg_tps, n_gen, tg_ms, flt2 - flt1, cpm.kv_ram_bytes() / 1048576.0,
                            format_kv_binkv_suffix(cpm.kv_binkv_enabled(), cpm.kv_binkv_q4_enabled()));
                        std::fflush(stderr);
                    }
                    if (opts.profile_detail) {
                        const auto & pr = cpm.profile();
                        const double inv = 1.0 / std::max(1, pr.tokens);
                        const int64_t hh = cpm.hot_head_hits();
                        const int64_t cf = cpm.hot_head_fallbacks();
                        std::fprintf(stderr,
                            "[tarkh-minicpm5-prof] tokens=%d | attn=%.2f ms/tok | dense=%.2f ms/tok | moe=%.2f ms/tok | head=%.2f ms/tok | sum=%.2f ms/tok | hot=%lld/%lld (%.1f%%)\n",
                            pr.tokens, pr.attn_ms * inv, pr.dense_ms * inv, pr.moe_ms * inv, pr.head_ms * inv,
                            (pr.attn_ms + pr.dense_ms + pr.moe_ms + pr.head_ms) * inv,
                            static_cast<long long>(hh), static_cast<long long>(hh + cf),
                            (hh + cf > 0) ? (100.0 * hh / static_cast<double>(hh + cf)) : 0.0);
                    }
                    if (bench_report && r + 1 == n_reps) {
                        therm.finish();
                        TarkhBenchReportV2 rep;
                        rep.gpu_name = cpm.gpu_device_name();
                        rep.model_path = tarkh_path;
                        rep.format = tarkh_format_str;
                        rep.compute_mode = cpm.active_compute_mode_name();
                        rep.power_mode = opts.power_mode;
                        rep.threads = pool.n_threads();
                        rep.ctx = cpm.config().max_ctx;
                        rep.prompt_tokens = static_cast<int>(ids.size());
                        rep.decode_tokens = n_gen;
                        rep.prefill_tps = pp_tps;
                        rep.decode_tps = tg_tps;
                        rep.ttft_ms = pp_ms;
                        rep.prefill_ms = pp_ms;
                        rep.decode_ms = tg_ms;
                        rep.spec_mode = (verify_steps > 0)
                            ? (cpm_e3.loaded() ? (pl_rds > 0 ? "EAGLE-3+PROMPT-LOOKUP" : "EAGLE-3")
                              : (cpm_df2.loaded() ? (pl_rds > 0 ? "DFLASH-2+PROMPT-LOOKUP" : "DFLASH-2")
                              : (cpm_dspark.loaded() ? (pl_rds > 0 ? "DSPARK+PROMPT-LOOKUP" : "DSPARK")
                                                     : "PROMPT-LOOKUP")))
                            : "none";
                        rep.spec_acc_pct = (total_drafted > 0) ? (100.0 * total_accepted / total_drafted) : 0.0;
                        if (verify_steps > 0) {
                            rep.spec_mean_len = static_cast<double>(std::max(1, gen_steps)) / std::max(1, verify_steps + plain_steps);
                        }
                        if (!ids.empty() && cpm_disk_restored_n > 0) {
                            rep.kv_prefix_cache_hit_pct = std::min(100.0, 100.0 * static_cast<double>(cpm_disk_restored_n) / static_cast<double>(ids.size()));
                        }
                        rep.majflt_decode = flt2 - flt1;
                        fill_engine_cache_metrics(rep, cpm);
                        rep.apply_thermal(therm);
                        emit_tarkh_bench_report_v2(rep);
                    }
                }
                return 0;
            }

            if (is_inkling2_tarkh) {
                const char * auto_bk_env = std::getenv("QUANTA_AUTO_BINKV");
                const bool auto_bk_ok = !(auto_bk_env && auto_bk_env[0] == '0');
                if (auto_bk_ok && !kv_sparse_k_explicit && opts.max_ctx >= 16384 && !opts.kv_binkv && opts.kv_sparse_k <= 0) {
                    opts.kv_binkv = true;
                    opts.kv_binkv_q4 = true;
                    opts.kv_sparse_k = 256;
                }
                const bool spill_requested = !opts.kv_spill_dir.empty();
                const auto iprobe = qc::Inkling2Engine::probe_tarkh_kv_metadata(tarkh_path);
                uint64_t mem_tot_mib = 0, mem_avail_mib = 0, swap_tot_mib = 0, swap_used_mib = 0;
                double rss_mib = 0.0;
                qc::read_memory_telemetry(mem_tot_mib, mem_avail_mib, swap_tot_mib, swap_used_mib, rss_mib);
                const int mf_env = qc::read_mflash_kv_env();
                // <=17 GiB covers 8/12/16 GB mobile devices & Raspberry Pi 5 16 GB; 32+ GB stays Full-RAM.
                const bool mf_auto = (opts.max_ctx >= 32768) && opts.kv_binkv_q4 &&
                                     !(opts.kv_cold_q4 && spill_requested) &&
                                     (mem_tot_mib > 0 && mem_tot_mib <= 17408ULL);
                const bool mf_explicit_on = (mf_env == 1) || (!opts.kv_mflash_disable && opts.kv_mflash && mf_env != 0);
                const bool mf_want = (mf_env != 0) && !opts.kv_mflash_disable &&
                                     (mf_explicit_on || mf_auto);
                if (mf_want) opts.kv_mflash = true;
                const bool paged_spill_requested = spill_requested && !mf_want;
                constexpr uint64_t kMiB = 1024ULL * 1024ULL;
                const uint64_t swa_fix = qc::compute_inkling_fixed_swa_kv_bytes(
                    iprobe.n_swa_layers, std::min(opts.max_ctx, iprobe.n_swa), iprobe.n_head_kv, iprobe.head_dim);
                int safe_ram_ctx = opts.max_ctx;
                uint64_t est_kv_bpt = 0ULL;
                if (mem_tot_mib > 0) {
                    qc::KvRamBudgetInput kin;
                    kin.total_ram_bytes = mem_tot_mib * kMiB;
                    kin.active_weights_bytes = qc::estimate_tarkh_moe_resident_weights(iprobe.active_weights_bytes);
                    kin.evictable_mmap_avail_bytes = mem_avail_mib * kMiB;
                    kin.workspace_bytes = 256ULL * kMiB + swa_fix;
                    const int bk_extra = opts.kv_binkv
                        ? (iprobe.n_head_kv * ((iprobe.head_dim <= 128) ? 20 : 36))
                        : 0;
                    if (mf_want && iprobe.n_full > 0) {
                        const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(
                            iprobe.n_head_kv, iprobe.head_dim, /*k8v4=*/false);
                        const int auto_hb_raw = (blk_stride > 0u)
                            ? static_cast<int>((96ULL * kMiB) / (static_cast<size_t>(iprobe.n_full) * blk_stride))
                            : 256;
                        const int auto_hb = std::clamp(((auto_hb_raw + 4) / 8) * 8, 64, 512);
                        const int env_hb = qc::read_mflash_hot_blocks_env();
                        const int eff_hb = (env_hb >= 8)
                            ? env_hb
                            : ((opts.kv_mflash_hot_blocks >= 8 &&
                                opts.kv_mflash_hot_blocks != qc::MFlashKvStore::kDefaultHotBlocks)
                                   ? opts.kv_mflash_hot_blocks
                                   : auto_hb);
                        kin.workspace_bytes += static_cast<uint64_t>(iprobe.n_full) *
                                               static_cast<uint64_t>(eff_hb) *
                                               static_cast<uint64_t>(blk_stride);
                        kin.kv_bytes_per_token = std::max<uint64_t>(
                            64ULL, static_cast<uint64_t>(iprobe.n_full) * static_cast<uint64_t>(bk_extra));
                    } else {
                        kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                            std::max(1, iprobe.n_full), iprobe.n_head_kv, iprobe.head_dim,
                            /*kv_k8v4=*/false, /*is_fp16=*/false, bk_extra);
                    }
                    est_kv_bpt = kin.kv_bytes_per_token;
                    kin.model_max_ctx = std::max(iprobe.model_max_ctx, 131072);
#if defined(__ANDROID__)
                    kin.is_android = true;
#else
                    kin.is_android = false;
#endif
                    const auto kbud = qc::compute_max_safe_ram_ctx(kin);
                    safe_ram_ctx = kbud.max_safe_ram_ctx;
                    if (!paged_spill_requested) {
                        if (opts.max_ctx > kbud.max_safe_ram_ctx) {
                            if (qc::tarkh_ctx_guard_enabled()) {
                                std::fprintf(stderr,
                                    "[tarkh-guard] WARNING: requested --ctx %d exceeds max_safe_ram_ctx=%d "
                                    "(arch=inkling2_tarkh, RAM=%llu MiB, MemAvail=%llu MiB, est_res_weights=%.0f MiB, kv=%.1f KiB/tok); clamping to %d.\n",
                                    opts.max_ctx, kbud.max_safe_ram_ctx,
                                    static_cast<unsigned long long>(mem_tot_mib),
                                    static_cast<unsigned long long>(mem_avail_mib),
                                    static_cast<double>(kin.active_weights_bytes) / static_cast<double>(kMiB),
                                    static_cast<double>(kin.kv_bytes_per_token) / 1024.0,
                                    kbud.max_safe_ram_ctx);
                                opts.max_ctx = kbud.max_safe_ram_ctx;
                            } else {
                                std::fprintf(stderr,
                                    "[tarkh-guard] bypassed via TARKH_CTX_GUARD=0: keeping --ctx %d (arch=inkling2_tarkh, max_safe_ram_ctx=%d)\n",
                                    opts.max_ctx, kbud.max_safe_ram_ctx);
                            }
                        }
                        opts.kv_ram_hot_tokens = opts.max_ctx;
                    } else {
                        const int hot_ceiling = std::max(512, std::min(opts.max_ctx, kbud.max_safe_ram_ctx));
                        int eff_hot = kv_hot_tokens_set
                            ? std::clamp(opts.kv_ram_hot_tokens, 512, hot_ceiling)
                            : hot_ceiling;
                        opts.kv_ram_hot_tokens = std::max(512, (eff_hot / 512) * 512);
                    }
                }
                qc::ThreadPool pool(pool_init_threads);
                apply_cli_pool_threads(pool);
                qc::Inkling2Engine eng(tarkh_path, pool, opts, verify_tarkh);
                if (!selfspec_lora_path.empty()) {
                    if (eng.load_selfspec_lora(selfspec_lora_path, selfspec_draft_k)) {
                        std::fprintf(stderr, "[tarkh-inkling2] loaded 1-pass SelfSpec LoRA %s (active=%d/%u, r=%u, tau=%.2f, draft_k=%d)\n",
                                     selfspec_lora_path.c_str(), eng.selfspec_lora().active_layers(),
                                     eng.selfspec_lora().header().n_layers, eng.selfspec_lora().header().rank,
                                     selfspec_tau, selfspec_draft_k);
                    }
                } else if (selfspec_loop1 || (std::getenv("QUANTA_INKLING_LOOP1_SPEC") && std::getenv("QUANTA_INKLING_LOOP1_SPEC")[0] == '1')) {
                    if (eng.enable_zero_lora_selfspec(selfspec_draft_k)) {
                        std::fprintf(stderr, "[tarkh-inkling2] enabled Training-Free Zero-LoRA Loop-1 Self-Spec (24L draft -> 48L lossless verify, tau=%.2f, draft_k=%d, draft_hot_head=%zu)\n",
                                     selfspec_tau, selfspec_draft_k, eng.draft_hot_head_vocab());
                    }
                }
                if (opts.loop_prefill_passes == 1 || opts.loop_prefill_passes == 2) {
                    std::fprintf(stderr, "[tarkh-inkling2] LoopFill %d-pass bulk prefill enabled (sink=64 + recent=128 at 3 passes; bulk at %d pass%s)\n",
                                 opts.loop_prefill_passes, opts.loop_prefill_passes,
                                 opts.loop_prefill_passes == 1 ? "" : "es");
                }
                qc::Eagle3Drafter eagle;
                qc::Qwen4Dflash2Drafter ink_df2;
                const std::string e3_file = !eagle3_path.empty() ? eagle3_path : draft_model_path;
                if (!dflash2_path.empty() && !eng.selfspec_loaded() && spec_k > 0) {
                    if (!spec_k_set) {
                        const auto & prof = qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/false);
                        // Pi 5 / low-end ARM64 SBC: spec_k=5 eliminates [spec-guard] fallback cleanly.
                        spec_k = (prof.silicon_profile == qc::TarkhSiliconProfile::CPU_ARM64_LOWEND_SBC) ? 5 : 7;
                    }
                    const auto td0 = Clock::now();
                    // Inkling-2 uses o200k/Tiktoken whose token IDs are NOT frequency-ordered in 0..16383:
                    // unless a frequency shortlist (--hot-head / --eagle3) is supplied, use full vocab so
                    // English/French/CJK/Code tokens above ID 16383 are never dropped by the drafter!
                    const bool has_ink_shortlist = !hot_head_path.empty() || !e3_file.empty();
                    const bool force_full_df2 = (df2_vocab_set && df2_vocab == 0);
                    const int ink_df2_v = df2_vocab_set ? df2_vocab : (has_ink_shortlist ? 16384 : 0);
                    const bool df2_raw_emb = (std::getenv("TARKH_INK_DF2_RAW_EMB") != nullptr);
                    if (ink_df2.load(
                            dflash2_path, nullptr, nullptr, pool, ink_df2_v,
                            [&eng, df2_raw_emb](int32_t tid, float * dst) {
                                if (df2_raw_emb) eng.read_tok_embd_tarkh(tid, dst);
                                else eng.read_tok_embd_normed_tarkh(tid, dst);
                            },
                            [&eng](int32_t row, float * dst) { eng.decode_lm_head_row_tarkh(row, dst); },
                            force_full_df2)) {
                        eng.set_df2_taps(ink_df2.tap_layers());
                        int hot_packed = ink_df2.packed_draft_vocab();
                        const std::string hot_src = !hot_head_path.empty() ? hot_head_path : e3_file;
                        if (!hot_src.empty() && !force_full_df2 && (!ink_df2.has_embedded_shortlist() || df2_vocab_set)) {
                            std::vector<int32_t> sl;
                            if (qc::Eagle3Drafter::load_shortlist_only(hot_src, sl) ||
                                qc::tarkh::load_hot_vocab_bin(hot_src, sl, 32768)) {
                                hot_packed = ink_df2.load_hot_vocab_ids(sl, ink_df2_v);
                                eng.set_exact_probe_ids(sl);
                            }
                        } else if (ink_df2.has_embedded_shortlist()) {
                            eng.set_exact_probe_ids(ink_df2.embedded_shortlist());
                        }
                        if (hot_packed <= 0 && !ink_df2.has_packed_draft_head()) {
                            const int take = (ink_df2_v > 0) ? std::min(ink_df2_v, eng.config().n_vocab) : eng.config().n_vocab;
                            std::vector<int32_t> seq_ids(static_cast<size_t>(take));
                            for (size_t i = 0; i < seq_ids.size(); ++i) seq_ids[i] = static_cast<int32_t>(i);
                            hot_packed = ink_df2.load_hot_vocab_ids(seq_ids, take);
                        }
                        std::fprintf(stderr,
                            "[tarkh-inkling2] loaded DFlash2 drafter %s in %.2fs (B=%d, spec_k=%d, conf=%.2f, taps=%d, hot_v=%d, emb_sl=%d, raw_emb=%d)\n",
                            dflash2_path.c_str(), std::chrono::duration<double>(Clock::now() - td0).count(),
                            ink_df2.block_size(), spec_k, draft_conf, ink_df2.n_taps(), hot_packed,
                            ink_df2.has_embedded_shortlist() ? static_cast<int>(ink_df2.embedded_shortlist().size()) : 0,
                            df2_raw_emb ? 1 : 0);
                    } else {
                        std::fprintf(stderr, "[tarkh-inkling2] WARN: failed to load DFlash2 drafter %s\n", dflash2_path.c_str());
                    }
                } else if (!e3_file.empty() && spec_k > 0) {
                    if (!spec_k_set) spec_k = 4;
                    if (!spec_min_p_set) spec_min_p = 0.45f;
                    const auto te0 = Clock::now();
                    if (eagle.load_tarkh(
                            e3_file,
                            [&eng](int32_t tid, float * dst) { eng.read_tok_embd_tarkh(tid, dst); },
                            eng.tok_norm_ptr(),
                            [&eng](int32_t row, float * dst) { eng.decode_lm_head_row_tarkh(row, dst); },
                            pool, eng.max_ctx())) {
                        std::fprintf(stderr, "[tarkh-inkling2] loaded EAGLE-3 drafter %s (S=%d, spec_k=%d, min_p=%.2f) in %.2fs\n",
                                     e3_file.c_str(), eagle.shortlist_size(), spec_k, spec_min_p,
                                     std::chrono::duration<double>(Clock::now() - te0).count());
                        if (opts.hot_head_tau > 0.0f && hot_head_path.empty()) {
                            if (eng.set_hot_head(eagle.shortlist(), opts.hot_head_tau)) {
                                std::fprintf(stderr, "[tarkh-inkling2] packed Hot-%dk TARKH lm_head from EAGLE-3 shortlist (tau=%.2f)\n",
                                             eagle.shortlist_size() / 1000, opts.hot_head_tau);
                            }
                        }
                    } else {
                        std::fprintf(stderr, "[tarkh-inkling2] WARN: failed to load EAGLE-3 drafter %s\n", e3_file.c_str());
                    }
                }
                if (!hot_head_path.empty()) {
                    std::vector<int32_t> sl;
                    if (qc::Eagle3Drafter::load_shortlist_only(hot_head_path, sl) ||
                        qc::tarkh::load_hot_vocab_bin(hot_head_path, sl, 32768)) {
                        if (eng.selfspec_loaded() && opts.hot_head_tau <= 0.0f) {
                            // LoopSpec-v2: draft-only Hot-16K head (-92% draft head BW, target verify stays 100% exact 201K!)
                            if (eng.set_draft_hot_head(sl)) {
                                std::fprintf(stderr, "[tarkh-inkling2] LoopSpec-v2 packed DRAFT-ONLY Hot-%zu lm_head from %s (target verify 100%% exact!)\n",
                                             sl.size(), hot_head_path.c_str());
                            }
                        } else {
                            if (opts.hot_head_tau <= 0.0f) opts.hot_head_tau = 4.5f;
                            if (eng.set_hot_head(sl, opts.hot_head_tau)) {
                                std::fprintf(stderr, "[tarkh-inkling2] packed Hot-%zu TARKH lm_head from %s (tau=%.2f)\n",
                                             sl.size(), hot_head_path.c_str(), opts.hot_head_tau);
                            }
                        }
                    }
                }
                qc::KvTelemetryInfo kv_tel;
                {
                    kv_tel.max_safe_ram_ctx = safe_ram_ctx;
                    kv_tel.kv_bytes_per_tok = (est_kv_bpt > 0ULL)
                        ? est_kv_bpt
                        : ((eng.max_ctx() > 0) ? (eng.kv_ram_bytes() / static_cast<uint64_t>(eng.max_ctx())) : 0ULL);
                    kv_tel.kv_spill_enabled = eng.mflash_kv_enabled() || !opts.kv_spill_dir.empty();
                    kv_tel.kv_spill_dir = eng.mflash_kv_enabled() ? eng.mflash_kv_store().active_spill_dir() : opts.kv_spill_dir;
                    kv_tel.kv_hot_tokens = eng.mflash_kv_enabled()
                        ? eng.mflash_kv_store().hot_tokens()
                        : (kv_tel.kv_spill_enabled ? opts.kv_ram_hot_tokens : eng.max_ctx());
                    kv_tel.kv_ram_mb = eng.kv_ram_bytes() / 1048576.0;
                }
                setup_steer_for(eng, tarkh_path, eng.config().n_embd);
                if (!extract_steer_out.empty()) {
                    return qc::run_native_steer_extract(
                        eng, eng.tokenizer(), "inkling2_loop",
                        eng.config().n_layer, eng.config().n_embd, eng.config().n_vocab,
                        extract_steer_out, extract_steer_report, extract_target_kl);
                }
                if (!dump_logits_path.empty() || !compare_logits_path.empty()) {
                    return qc::run_native_kl_audit(
                        eng, eng.tokenizer(), eng.config().n_vocab,
                        dump_logits_path, compare_logits_path, kl_report_path);
                }
                if (cli_mode) {
                    if (!eng.has_tokenizer()) {
                        std::fprintf(stderr, "[tarkh-inkling2] FATAL: --cli requires an embedded or sidecar tokenizer\n");
                        return 1;
                    }
                    auto cc = make_tarkh_cli_cfg("inkling2", eng.max_ctx(), opts.kv_k8v4, kv_tel);
                    return qc::run_tarkh_cli<qc::Inkling2Engine>(
                        eng, eng.tokenizer(), pool, cc,
                        eagle.loaded() ? &eagle : nullptr,
                        nullptr,
                        ink_df2.loaded() ? &ink_df2 : nullptr);
                }
                if (server_mode) {
                    if (port <= 0) port = 8080;
                    const std::string srv_key = resolve_server_api_key();
                    qc::QuantaHttpServer<qc::Inkling2Engine> server(
                        eng, eng.tokenizer(), alias, eng.max_ctx(), srv_key,
                        slot_save_path, eagle.loaded() ? &eagle : nullptr, &pool, spec_k, spec_min_p,
                        nullptr, opts.lookup_max_t, ink_df2.loaded() ? &ink_df2 : nullptr, draft_conf,
                        false, 12, 0.14f, nullptr, nullptr,
                        selfspec_tau, nullptr,
                        opts.cpu_duty_pct, opts.thermal_cap_c, opts.power_mode, kv_tel);
                    server.set_spec_auto(spec_auto_attached);
                    server.set_steer_runtime(&steer_rt);
                    server.set_live_progress(log_progress, log_progress_ms);
                    return server.run(host, port);
                }
                std::vector<int32_t> ids;
                if (!prompt_ids.empty()) {
                    ids = prompt_ids;
                } else {
                    std::string full_prompt = prompt_text.empty() ? default_cli_prompt(bench_report) : prompt_text;
                    if (eng.has_tokenizer() &&
                        full_prompt.find("<|im_start|>") == std::string::npos &&
                        full_prompt.find("<|start|>") == std::string::npos) {
                        full_prompt = "<|im_start|>user\n" + full_prompt + "<|im_end|>\n<|im_start|>assistant\n";
                    }
                    ids = eng.has_tokenizer() ? eng.tokenizer().encode(full_prompt, true) : std::vector<int32_t>{1};
                }
                if (ids.empty()) ids.push_back(1);
                const int V = eng.config().n_vocab;
                auto argmax_v = [V](const std::vector<float> & lg) -> int32_t {
                    int32_t best = 0;
                    float bv = lg[0];
                    for (int i = 1; i < V; ++i) { if (lg[static_cast<size_t>(i)] > bv) { bv = lg[static_cast<size_t>(i)]; best = i; } }
                    return best;
                };
                const int32_t id_im_end = eng.has_tokenizer() ? eng.tokenizer().find_token("<|im_end|>") : -1;
                auto is_eos = [&](int32_t t) {
                    return eng.has_tokenizer() && prompt_ids.empty() &&
                           (t == eng.tokenizer().eos_id() ||
                            (id_im_end >= 0 && t == id_im_end) ||
                            t == 200006 || t == 200002);
                };
                const int max_gen = decode_steps_set ? std::max(1, decode_steps) : 128;

                const int n_reps = repeats_set ? std::max(1, repeats) : 1;
                qc::SuffixDrafterV5 suffix;
                bench_wait_for_preload(eng, bench_report, "tarkh-inkling2");
                for (int r = 0; r < n_reps; ++r) {
                    eng.reset();
                    if (eng.selfspec_loaded()) eng.reset_draft_state();
                    eng.reset_profile();
                    suffix.reset();
                    if (eagle.loaded()) eagle.reset();
                    if (ink_df2.loaded()) ink_df2.reset();
                    if (bench_kv_pos > 0) {
                        if (!eng.seed_kv_bench_pos(bench_kv_pos)) {
                            std::fprintf(stderr, "[tarkh-inkling2] FATAL: --bench-kv-pos %d invalid for ctx=%d\n",
                                         bench_kv_pos, eng.max_ctx());
                            return 1;
                        }
                        std::fprintf(stderr, "[tarkh-inkling2] seeded KV+BinKV to pos=%d (kv_ram=%.1f MiB) for steady-state long-ctx benchmark\n",
                                     bench_kv_pos, eng.kv_ram_bytes() / 1048576.0);
                    }
                    int n_gen = 0, total_drafted = 0, total_accepted = 0, verify_steps = 0, plain_steps = 0, sam_rds = 0;
                    double draft_ms = 0.0, feed_ms = 0.0, prefill_df2_ms = 0.0, verify_ms = 0.0, peak_rd_tps = 0.0;
                    BenchThermalProbe therm;
                    therm.begin(bench_report);
                    const long flt0 = read_majflt();
                    qc::PowerGovernor gov(opts.cpu_duty_pct, opts.thermal_cap_c, &pool, -1, opts.power_mode);
                    if (gov.enabled()) eng.set_prefill_pace(&qc::PowerGovernor::prefill_pace_cb, &gov);
                    const auto p0 = Clock::now();
                    eng.prefill(ids);
                    eng.set_prefill_pace(nullptr, nullptr);
                    const auto p1 = Clock::now();
                    therm.sample();
                    const long flt1 = read_majflt();
                    const double pp_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();
                    if (ink_df2.loaded()) {
                        const auto tf0 = Clock::now();
                        ink_df2.update_context(eng.batch_taps().data(), static_cast<int>(ids.size()), 0);
                        ink_df2.sync_context_vocab(ids.data(), static_cast<int>(ids.size()));
                        prefill_df2_ms = std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                    }
                    int32_t next = argmax_v(eng.logits());
                    std::vector<float> cur_hidden = eng.last_hidden();
                    std::vector<int32_t> hist = ids;
                    std::vector<int32_t> draft_hist;
                    std::vector<int32_t> ss_pending;
                    qc::SamDrafter sam_ink;
                    const int32_t ink_eos_tok = eng.has_tokenizer() ? eng.tokenizer().eos_id() : 200002;
                    auto is_ink_pl_structured = [&](int32_t tok_id, const std::vector<int32_t> & h) -> bool {
                        if (!eng.has_tokenizer()) return false;
                        if (qc::prompt_lookup_is_structured_piece(eng.tokenizer().decode_piece(tok_id))) return true;
                        if (!h.empty() && qc::prompt_lookup_is_structured_piece(eng.tokenizer().decode_piece(h.back()))) return true;
                        return false;
                    };
                    auto emit = [&](int32_t tok) {
                        ++n_gen;
                        if (r == 0 && eng.has_tokenizer()) {
                            const std::string & piece = eng.tokenizer().decode_piece(tok);
                            std::fwrite(piece.data(), 1, piece.size(), stdout);
                            std::fflush(stdout);
                        }
                    };
                    const auto g0 = Clock::now();
                    if (!is_eos(next)) {
                        emit(next);
                        qc::AdaptiveSpecCtrl ink_adapt {};
                        ink_adapt.reset(spec_adaptive, spec_k);
                        const char * ink_sa_env = std::getenv("QUANTA_SPEC_ADAPTIVE");
                        const bool ink_df2_adapt_on = read_tarkh_spec_guard_enabled() &&
                            !(ink_sa_env && (std::strcmp(ink_sa_env, "0") == 0 || std::strcmp(ink_sa_env, "off") == 0));
                        qc::Dflash2BreakEvenCtrl ink_df2_ctrl {};
                        ink_df2_ctrl.reset(ink_df2_adapt_on, qc::detect_arm64_4core_sbc() ? 1.10f : 0.95f);
                        while (n_gen < max_gen && eng.pos() < eng.max_ctx()) {
                            qc::ScopedPowerPace pace(gov);
                            const auto rd_t0 = Clock::now();
                            const int rem = max_gen - n_gen;
                            const int ctx_left = eng.max_ctx() - eng.pos();
                            int32_t cand[25];
                            cand[0] = next;
                            int n_d = 0;
                            bool used_eagle = false;
                            bool used_df2 = false;
                            bool used_selfspec = false;
                            bool used_sam = false;
                            bool eagle_propose_called = false;
                            double rd_draft_ms = 0.0;
                            const int anchor_pos = eng.pos();
                            const int eff_k = (spec_k > 0) ? ink_adapt.effective_k(anchor_pos) : 0;
                            const bool ink_df2_allow = ink_df2.loaded() && eff_k > 0 && rem > 1 && ctx_left > 1 && ink_df2_ctrl.allow_draft();
                            // 1) Free SAM / Prompt-Lookup first (capped at 11 drafts / B<=12 on Inkling2 128E x 3 loops)
                            if (opts.lookup_max_t != 0 && spec_k > 0 && rem > 1 && ctx_left > 1) {
                                int mlen = 0;
                                const int max_lu = std::min({
                                    11,
                                    opts.lookup_max_t > 0 ? opts.lookup_max_t : qc::SamDrafter::kDefaultMaxDraft,
                                    rem - 1, ctx_left - 1});
                                const int s_n = sam_ink.propose(
                                    hist, next, max_lu, cand + 1, &mlen,
                                    is_ink_pl_structured(next, hist), ink_df2_allow, 199984,
                                    ink_eos_tok, (id_im_end >= 0) ? id_im_end : 200006);
                                if (s_n > 0) {
                                    n_d = s_n;
                                    used_sam = true;
                                    ++sam_rds;
                                }
                            }
                            if (n_d == 0 && ink_df2_allow) {
                                const int k_try = std::min({ink_df2.max_drafts(), eff_k, rem - 1, ctx_left - 1});
                                const auto td0 = Clock::now();
                                n_d = ink_df2.draft(next, anchor_pos, k_try, cand + 1, nullptr, draft_conf);
                                rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                                draft_ms += rd_draft_ms;
                                used_df2 = (n_d > 0);
                            } else if (n_d == 0 && eng.selfspec_loaded() && eff_k > 0 && rem > 1 && ctx_left > 1) {
                                const int k_try = std::min({23, eff_k, rem - 1, ctx_left - 1});
                                ss_pending.assign(hist.begin() + static_cast<ptrdiff_t>(draft_hist.size()), hist.end());
                                ss_pending.push_back(next);
                                const auto td0 = Clock::now();
                                n_d = eng.propose_selfspec(ss_pending.data(), static_cast<int>(ss_pending.size()),
                                                           k_try, selfspec_tau, cand + 1);
                                rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                                draft_ms += rd_draft_ms;
                                used_selfspec = (n_d > 0);
                            } else if (n_d == 0 && eagle.loaded() && eff_k > 0 && rem > 1 && ctx_left > 1) {
                                const int k_try = std::min({6, eff_k, rem - 1, ctx_left - 1});
                                const auto td0 = Clock::now();
                                n_d = eagle.propose(cur_hidden.data(), next, k_try, cand + 1, pool, spec_min_p);
                                draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                                eagle_propose_called = true;
                                used_eagle = (n_d > 0);
                            }
                            if (n_d > 0) {
                                const int B = 1 + n_d;
                                total_drafted += n_d;
                                ++verify_steps;
                                const auto tv0 = Clock::now();
                                eng.step_batch(cand, B, 0);
                                const double rd_ver_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                                verify_ms += rd_ver_ms;
                                hist.push_back(next);
                                int n_acc = 0;
                                int32_t bonus = -1;
                                bool hit_eos = false;
                                for (int j = 0; j < n_d; ++j) {
                                    const int32_t pred = argmax_v(eng.batch_logits()[static_cast<size_t>(j)]);
                                    if (pred == cand[j + 1]) {
                                        ++n_acc; ++total_accepted;
                                        hist.push_back(pred);
                                        if (used_eagle) {
                                            const auto tf0 = Clock::now();
                                            eagle.feed_kv(eng.batch_hidden()[static_cast<size_t>(j)].data(), pred, pool);
                                            feed_ms += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                        }
                                        if (is_eos(pred)) { hit_eos = true; break; }
                                        if (n_gen < max_gen) emit(pred);
                                        if (n_gen >= max_gen) break;
                                    } else {
                                        bonus = pred;
                                        cur_hidden = eng.batch_hidden()[static_cast<size_t>(j)];
                                        break;
                                    }
                                }
                                if (!hit_eos && n_gen < max_gen) {
                                    if (bonus < 0) {
                                        bonus = argmax_v(eng.batch_logits()[static_cast<size_t>(n_d)]);
                                        cur_hidden = eng.batch_hidden()[static_cast<size_t>(n_d)];
                                    }
                                    if (is_eos(bonus)) hit_eos = true;
                                    else emit(bonus);
                                }
                                eng.restore_batch_step(n_acc);
                                if (ink_df2.loaded()) {
                                    const auto tf0 = Clock::now();
                                    ink_df2.update_context(eng.batch_taps().data(), n_acc + 1, anchor_pos);
                                    ink_df2.sync_context_vocab(cand, n_acc + 1);
                                    feed_ms += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                }
                                const double rd_s = std::chrono::duration<double>(Clock::now() - rd_t0).count();
                                if (rd_s > 1e-6) peak_rd_tps = std::max(peak_rd_tps, static_cast<double>(1 + n_acc) / rd_s);
                                if (used_df2) {
                                    ink_adapt.observe_round(1 + n_acc);
                                    ink_df2_ctrl.observe(n_acc, n_d, spec_k);
                                    ink_df2.observe_verify_cost(n_d, false, rd_draft_ms, rd_ver_ms, false);
                                    sam_ink.note_neural_round();
                                } else if (used_sam) {
                                    sam_ink.note_result(n_d, n_acc);
                                    ink_df2_ctrl.observe_suffix(n_acc);
                                    if (ink_df2.loaded()) ink_df2.observe_verify_cost(n_d, false, 0.0, rd_ver_ms, false);
                                } else if (used_selfspec) {
                                    const int keep_d = std::min(n_acc, n_d - 1);
                                    eng.rollback_draft(keep_d);
                                    draft_hist.insert(draft_hist.end(), ss_pending.begin(), ss_pending.end());
                                    for (int k = 0; k < keep_d; ++k) draft_hist.push_back(cand[1 + k]);
                                    ink_adapt.observe_round(1 + n_acc);
                                    sam_ink.note_neural_round();
                                } else if (used_eagle) {
                                    ink_adapt.observe_round(1 + n_acc);
                                    sam_ink.note_neural_round();
                                } else {
                                    suffix.note_accept(n_acc);
                                }
                                next = bonus;
                                if (hit_eos) break;
                                continue;
                            }
                            if (eagle.loaded()) {
                                // propose() already committed KV for (cur_hidden, next) on step 0 when called, else feed_kv if skipped
                                if (!eagle_propose_called) {
                                    const auto tf0 = Clock::now();
                                    eagle.feed_kv(cur_hidden.data(), next, pool);
                                    feed_ms += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                }
                            }
                            const auto tb1_ink0 = Clock::now();
                            eng.forward_token(next, true);
                            const double tb1_ink_ms = std::chrono::duration<double, std::milli>(Clock::now() - tb1_ink0).count();
                            ++plain_steps;
                            if (ink_df2.loaded()) {
                                ink_df2.observe_verify_cost(0, false, 0.0, tb1_ink_ms, false);
                                const auto tf0 = Clock::now();
                                ink_df2.update_context(eng.last_tap().data(), 1, anchor_pos);
                                ink_df2.sync_context_vocab(&next, 1);
                                feed_ms += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            }
                            const double rd_s = std::chrono::duration<double>(Clock::now() - rd_t0).count();
                            if (rd_s > 1e-6) peak_rd_tps = std::max(peak_rd_tps, 1.0 / rd_s);
                            sam_ink.note_neural_round();
                            hist.push_back(next);
                            cur_hidden = eng.last_hidden();
                            next = argmax_v(eng.logits());
                            if (is_eos(next)) break;
                            emit(next);
                        }
                        if (spec_adaptive || ink_df2_adapt_on) {
                            std::fprintf(stderr, " [adapt ema=%.2f b1=%d sam=%d]", ink_df2.loaded() ? ink_df2_ctrl.ema_acc : ink_adapt.ema_mean_len, ink_df2.loaded() ? ink_df2_ctrl.b1_skips : ink_adapt.b1_steps, sam_rds);
                        }
                    }
                    const auto g1 = Clock::now();
                    const long flt2 = read_majflt();
                    const double tg_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
                    const double pp_tps = ids.size() / std::max(1e-6, pp_ms * 1e-3);
                    const int gen_steps = std::max(0, n_gen - 1);
                    const double tg_tps = (gen_steps > 0) ? (gen_steps / std::max(1e-6, tg_ms * 1e-3)) : 0.0;
                    const char * tag = ink_df2.loaded() ? (sam_rds > 0 ? "+DF2+SAM" : "+DF2") : (eagle.loaded() ? "+E3" : "");
                    std::fprintf(stderr,
                        "\n[tarkh-inkling2%s] run %d/%d: pp=%.2f tok/s (%zu tok, %.1f ms, df2_ctx=%.1fms, majflt=%ld) | tg=%.2f tok/s (peak=%.2f, %d tok, %.1f ms, majflt=%ld) | acc=%d/%d (%.1f%%) mean_len=%.2f (draft=%.1fms feed=%.1fms ver=%.1fms/rd) | kv=%.1f MiB%s\n",
                        tag, r + 1, n_reps, pp_tps, ids.size(), pp_ms, prefill_df2_ms, flt1 - flt0,
                        tg_tps, peak_rd_tps, n_gen, tg_ms, flt2 - flt1, total_accepted, total_drafted,
                        100.0 * total_accepted / std::max(1, total_drafted),
                        static_cast<double>(std::max(1, gen_steps)) / std::max(1, verify_steps + plain_steps),
                        draft_ms / std::max(1, verify_steps), feed_ms / std::max(1, verify_steps),
                        verify_ms / std::max(1, verify_steps), eng.kv_ram_bytes() / 1048576.0,
                        format_kv_binkv_suffix(eng.kv_binkv_enabled(), eng.kv_binkv_q4_enabled()));
                    std::fflush(stderr);
                    if (ink_df2.loaded()) ink_df2.log_spec3_summary(stderr);
                    if (opts.profile_detail) {
                        const auto & pr = eng.profile();
                        const double inv = 1.0 / std::max(1, pr.tokens);
                        std::fprintf(stderr,
                            "  [profile-detail] toks=%d | attn_proj=%.1fms attn_core=%.1fms moe=%.1fms ctrl=%.1fms rtr=%.1fms lm_head=%.1fms other=%.1fms (avg_k=%.2f)\n",
                            pr.tokens, pr.attn_proj_ms * inv, pr.attn_core_ms * inv,
                            (pr.moe_gate_up_ms + pr.moe_down_ms) * inv, pr.ctrl_ms * inv, pr.router_ms * inv,
                            pr.lm_head_ms * inv, pr.other_ms * inv,
                            static_cast<double>(pr.experts_used) / std::max<int64_t>(1, pr.experts_total) * eng.config().n_expert_used);
                    }
                    if (bench_report && r + 1 == n_reps) {
                        therm.finish();
                        TarkhBenchReportV2 rep;
                        rep.gpu_name = eng.gpu_device_name();
                        rep.model_path = tarkh_path;
                        rep.format = tarkh_format_str;
                        rep.compute_mode = eng.active_compute_mode_name();
                        rep.power_mode = opts.power_mode;
                        rep.threads = pool.n_threads();
                        rep.ctx = eng.max_ctx();
                        rep.prompt_tokens = static_cast<int>(ids.size());
                        rep.decode_tokens = n_gen;
                        rep.prefill_tps = pp_tps;
                        rep.decode_tps = tg_tps;
                        rep.ttft_ms = pp_ms;
                        rep.prefill_ms = pp_ms;
                        rep.decode_ms = tg_ms;
                        rep.spec_mode = (verify_steps > 0)
                            ? (ink_df2.loaded() ? "DFLASH-2" : (eagle.loaded() ? "EAGLE-3" : "SUFFIX"))
                            : "none";
                        rep.spec_acc_pct = (total_drafted > 0) ? (100.0 * total_accepted / total_drafted) : 0.0;
                        if (verify_steps > 0) {
                            rep.spec_mean_len = static_cast<double>(std::max(1, gen_steps)) / std::max(1, verify_steps + plain_steps);
                        }
                        rep.majflt_decode = flt2 - flt1;
                        fill_engine_cache_metrics(rep, eng);
                        rep.apply_thermal(therm);
                        emit_tarkh_bench_report_v2(rep);
                    }
                }
                return 0;
            }

            // Anti-crash RAM ceiling guard for .tarkh FP16 KV cache
            struct stat fst {};
            const uint64_t tarkh_bytes = (::stat(tarkh_path.c_str(), &fst) == 0) ? static_cast<uint64_t>(fst.st_size) : 0ULL;
            uint64_t mem_tot_mib = 0, mem_avail_mib = 0, swap_tot_mib = 0, swap_used_mib = 0;
            double rss_mib = 0.0;
            qc::read_memory_telemetry(mem_tot_mib, mem_avail_mib, swap_tot_mib, swap_used_mib, rss_mib);
            int eff_ctx = std::max(512, opts.max_ctx);
            if (mem_tot_mib > 0) {
                qc::KvRamBudgetInput kin;
                kin.total_ram_bytes = mem_tot_mib * 1024ULL * 1024ULL;
                kin.active_weights_bytes = tarkh_bytes;
                kin.workspace_bytes = 256ULL * 1024ULL * 1024ULL;
                kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                    fcfg.num_hidden_layers, fcfg.num_key_value_heads, fcfg.head_dim,
                    /*kv_k8v4=*/false, /*is_fp16=*/true);
                kin.model_max_ctx = std::max(2048, fcfg.max_position_embeddings);
#if defined(__ANDROID__)
                kin.is_android = true;
#else
                kin.is_android = false;
#endif
                const auto kbud = qc::compute_max_safe_ram_ctx(kin);
                if (eff_ctx > kbud.max_safe_ram_ctx) {
                    if (qc::tarkh_ctx_guard_enabled()) {
                        std::fprintf(stderr,
                            "[tarkh-guard] WARNING: requested --ctx %d exceeds max_safe_ram_ctx=%d (RAM=%llu MiB, kv=%.1f KiB/tok); clamping ctx to %d to prevent OOM.\n",
                            eff_ctx, kbud.max_safe_ram_ctx, static_cast<unsigned long long>(mem_tot_mib),
                            kin.kv_bytes_per_token / 1024.0, kbud.max_safe_ram_ctx);
                        eff_ctx = kbud.max_safe_ram_ctx;
                    } else {
                        std::fprintf(stderr,
                            "[tarkh-guard] bypassed via TARKH_CTX_GUARD=0: keeping --ctx %d (arch=tarkh_dense, max_safe_ram_ctx=%d)\n",
                            eff_ctx, kbud.max_safe_ram_ctx);
                    }
                }
            }

            qc::tarkh::TarkhDenseEngine eng;
            eng.load(tarkh_path, eff_ctx, threads, verify_tarkh);
            setup_steer_for(eng, tarkh_path, eng.config().hidden_size);
            if (!extract_steer_out.empty()) {
                return qc::run_native_steer_extract(
                    eng, eng.tokenizer(), eng.config().model_type,
                    eng.config().num_hidden_layers, eng.config().hidden_size, eng.config().vocab_size,
                    extract_steer_out, extract_steer_report, extract_target_kl);
            }
            if (!dump_logits_path.empty() || !compare_logits_path.empty()) {
                return qc::run_native_kl_audit(
                    eng, eng.tokenizer(), eng.config().vocab_size,
                    dump_logits_path, compare_logits_path, kl_report_path);
            }

            if (server_mode) {
                if (port <= 0) port = 8080;
                const std::string srv_key = resolve_server_api_key();
                if (alias.empty()) {
                    const size_t sl = tarkh_path.find_last_of("/\\");
                    alias = (sl == std::string::npos) ? tarkh_path : tarkh_path.substr(sl + 1);
                }
                qc::KvTelemetryInfo kv_tel{};
                kv_tel.max_safe_ram_ctx = eff_ctx;
                kv_tel.kv_bytes_per_tok = static_cast<double>(qc::compute_kv_bytes_per_token(
                    eng.config().num_hidden_layers, eng.config().num_key_value_heads, eng.config().head_dim,
                    /*kv_k8v4=*/false, /*is_fp16=*/true));
                kv_tel.kv_hot_tokens = eff_ctx;
                std::printf("quanta_core server loaded %s (tarkh-dense %s, %.1f MiB) | threads=%d | ctx=%d | steer=%s\n",
                            tarkh_path.c_str(), eng.config().model_type.c_str(),
                            eng.file.file_size() / 1048576.0,
                            eng.thread_pool() ? eng.thread_pool()->n_threads() : 1,
                            eng.max_ctx(),
                            steer_rt.loaded() ? (steer_rt.enabled() ? "ON" : "standby") : "none");
                std::fflush(stdout);
                qc::QuantaHttpServer<qc::tarkh::TarkhDenseEngine> server(
                    eng, eng.tokenizer(), alias, eng.max_ctx(), srv_key,
                    slot_save_path, nullptr, eng.thread_pool(), 0, spec_min_p,
                    nullptr, opts.lookup_max_t, nullptr, draft_conf, false,
                    12, 0.14f, nullptr, nullptr, 3.0f, nullptr,
                    opts.cpu_duty_pct, opts.thermal_cap_c, opts.power_mode, kv_tel);
                server.set_spec_auto(false);
                server.set_steer_runtime(&steer_rt);
                server.set_live_progress(log_progress, log_progress_ms);
                return server.run(host, port);
            }

            std::string full_prompt = prompt_text.empty() ? default_cli_prompt(bench_report) : prompt_text;
            const int32_t eot_tok = eng.tok.find_token("<|eot_id|>");
            const bool is_llama3_cli = (eng.tok.find_token("<|start_header_id|>") >= 0 &&
                                        eng.tok.find_token("<|end_header_id|>") >= 0 &&
                                        eot_tok >= 0);
            if (full_prompt.find("<|im_start|>") == std::string::npos &&
                full_prompt.find("<|begin_of_text|>") == std::string::npos &&
                full_prompt.find("<|start_header_id|>") == std::string::npos) {
                if (mt.find("qwen") != std::string::npos || eng.tok.find_token("<|im_start|>") >= 0) {
                    full_prompt = "<|im_start|>user\n" + full_prompt + "<|im_end|>\n<|im_start|>assistant\n";
                    if (eng.tok.find_token("<think>") >= 0) {
                        full_prompt += cli_think ? "<think>\n" : "<think>\n\n</think>\n\n";
                    }
                } else if (is_llama3_cli) {
                    const std::string pfx = (eng.tok.find_token("<|begin_of_text|>") >= 0) ? "<|begin_of_text|>" : "";
                    full_prompt = pfx + "<|start_header_id|>user<|end_header_id|>\n\n" + full_prompt +
                                  "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
                }
            }

            const std::vector<int32_t> ids = eng.tok.encode(full_prompt, true);
            BenchThermalProbe therm;
            therm.begin(bench_report);
            const long flt0 = read_majflt();
            const auto p0 = Clock::now();
            eng.prefill(ids);
            const auto p1 = Clock::now();
            therm.sample();
            const long flt1 = read_majflt();
            (void)flt0;
            const double pp_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();

            const int max_gen = decode_steps_set ? std::max(1, decode_steps) : 128;
            int32_t next = eng.sample_greedy();
            int n_gen = 0;
            const auto g0 = Clock::now();
            for (int step = 0; step < max_gen; ++step) {
                if (next == eng.cfg.eos_token_id || next == 151645 || next == 151643 ||
                    (eot_tok >= 0 && next == eot_tok)) break;
                ++n_gen;
                const std::string & piece = eng.tok.decode_piece(next);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                if (step + 1 < max_gen && eng.pos() < eng.max_ctx()) {
                    eng.forward_token(next, true);
                    next = eng.sample_greedy();
                } else {
                    break;
                }
            }
            const auto g1 = Clock::now();
            const long flt2 = read_majflt();
            const double tg_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
            const double pp_tps = ids.size() / std::max(1e-6, pp_ms * 1e-3);
            const double tg_tps = (n_gen > 1) ? ((n_gen - 1) / std::max(1e-6, tg_ms * 1e-3)) : 0.0;
            std::fprintf(stderr, "\n[tarkh] DONE: pp=%zu tok in %.1f ms (%.2f tok/s) | tg=%d tok in %.1f ms (%.2f tok/s)\n",
                         ids.size(), pp_ms, pp_tps, n_gen, tg_ms, tg_tps);
            if (bench_report) {
                therm.finish();
                TarkhBenchReportV2 rep;
                rep.model_path = tarkh_path;
                rep.format = tarkh_format_str;
                rep.compute_mode = "cpu";
                rep.power_mode = opts.power_mode;
                rep.threads = (threads > 0) ? threads : active_threads_req;
                rep.ctx = eff_ctx;
                rep.prompt_tokens = static_cast<int>(ids.size());
                rep.decode_tokens = n_gen;
                rep.prefill_tps = pp_tps;
                rep.decode_tps = tg_tps;
                rep.ttft_ms = pp_ms;
                rep.prefill_ms = pp_ms;
                rep.decode_ms = tg_ms;
                rep.spec_mode = "none";
                rep.spec_acc_pct = 0.0;
                rep.majflt_decode = flt2 - flt1;
                fill_engine_cache_metrics(rep, eng);
                rep.apply_thermal(therm);
                emit_tarkh_bench_report_v2(rep);
            }
            return 0;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[tarkh] FATAL: %s\n", e.what());
            return 1;
        }
    }

    qc::GgufFile gguf;
    gguf.open(model_path);
    const std::string arch_name = gguf.get_str("general.architecture");
    if (!no_spec && spec_k != 0 && dflash2_path.empty() && eagle3_path.empty() && draft_model_path.empty()) {
        if (auto_discover_drafter(model_path, arch_name, dflash2_path, eagle3_path, draft_model_path)) {
            spec_auto_attached = true;
            if (arch_name == "qwen4exp" && !dflash2_path.empty()) {
                if (!spec_k_set) { spec_k = 5; spec_k_set = true; }
                if (!draft_conf_set) { draft_conf = 0.35f; draft_conf_set = true; }
            }
        }
    }
    // Auto-size MiniCPM5 LRU expert cache when model > 70% of currently available RAM (prevents 8-12 GB phone thrashing!)
    if (arch_name == "minicpm5_moe" && expert_cache_mib < 0 && opts.ram_reserve_mib <= 0) {
        size_t avail_mib = 0;
#if defined(__linux__) || defined(__ANDROID__)
        std::ifstream mi("/proc/meminfo");
        std::string key;
        size_t kb = 0;
        std::string unit;
        while (mi >> key >> kb >> unit) {
            if (key == "MemAvailable:") { avail_mib = kb / 1024u; break; }
        }
#elif defined(_WIN32)
        uint64_t tot_b = 0, av_b = 0;
        if (qc::win_read_mem_bytes(tot_b, av_b)) {
            avail_mib = static_cast<size_t>(av_b / (1024ULL * 1024ULL));
        }
#endif
        const size_t file_mib = gguf.file_size() / (1024u * 1024u);
        if (avail_mib > 0 && file_mib * 10u > avail_mib * 7u) {
            const size_t target = (avail_mib > 1800u) ? ((avail_mib * 55u) / 100u - 800u) : 1024u;
            expert_cache_mib = static_cast<int>(std::max<size_t>(1024u, std::min<size_t>(4096u, target)));
        } else {
            expert_cache_mib = 0;
        }
    }
    if (arch_name == "qwen4exp") {
        opts.io_threads = io_threads;
        if (expert_cache_mib > 0) opts.expert_cache_mib = expert_cache_mib;
    }
    const bool using_ram_reserve = (opts.ram_reserve_mib > 0) ||
                                   (arch_name == "minicpm5_moe" && expert_cache_mib > 0) ||
                                   (arch_name == "qwen4exp" && expert_cache_mib > 0);
    if (!using_ram_reserve) {
        gguf.advise_inkling_memory(prefault, lock_ram);
    }

    // When Two-Stage Hot-64K or Wave 10 multi-script `--codec` lm_head is active, skip packing the full ~272 MiB output.weight into RssAnon!
    const bool codec_sliced = (qc::BpeTokenizer::parse_codec_mask(opts.codec_spec) != qc::BpeTokenizer::kScriptFull);
    if ((opts.hot_head_tau > 0.0f || codec_sliced) &&
        (!draft_model_path.empty() || !hot_head_path.empty() || arch_name == "qwen4exp")) {
        opts.pack_lm_head = false;
    }

    // Anti-Crash Per-Model Exact KV Memory Model & Hard RAM Context Ceiling
    qc::KvTelemetryInfo kv_tel {};
    {
        uint64_t mem_tot_mib = 0, mem_avail_mib = 0, swap_tot_mib = 0, swap_used_mib = 0;
        double rss_mib = 0.0;
        qc::read_memory_telemetry(mem_tot_mib, mem_avail_mib, swap_tot_mib, swap_used_mib, rss_mib);
        constexpr uint64_t kMiB = 1024ULL * 1024ULL;
        const bool spill_supported = true;
        const bool raw_spill_requested = !opts.kv_spill_dir.empty();
        const int mf_env = qc::read_mflash_kv_env();
        // <=17 GiB covers 8/12/16 GB mobile devices & Raspberry Pi 5 16 GB; 32+ GB stays Full-RAM.
        const bool mf_auto = (opts.max_ctx >= 32768) && opts.kv_binkv_q4 &&
                             (mem_tot_mib > 0 && mem_tot_mib <= 17408ULL);
        const bool mf_explicit_on = (mf_env == 1) || (!opts.kv_mflash_disable && opts.kv_mflash && mf_env != 0);
        const bool mf_want = (mf_env != 0) && !opts.kv_mflash_disable &&
                             (mf_explicit_on || mf_auto);
        if (mf_want) opts.kv_mflash = true;
        const bool spill_requested = raw_spill_requested && !mf_want;

        qc::KvRamBudgetInput kin;
        kin.total_ram_bytes = mem_tot_mib * kMiB;
        kin.active_weights_bytes = gguf.file_size();
        kin.workspace_bytes = 256ULL * kMiB;
        kin.model_max_ctx = 131072;
#if defined(__ANDROID__)
        kin.is_android = true;
#else
        kin.is_android = false;
#endif

        if (arch_name == "qwen4exp") {
            const int n_layer = static_cast<int>(gguf.get_u32("qwen4exp.block_count", 40));
            const int full_iv = std::max(1, static_cast<int>(gguf.get_u32("qwen4exp.full_attention_interval", 4)));
            const int n_full = std::max(1, n_layer / full_iv);
            const int n_hkv = static_cast<int>(gguf.get_u32("qwen4exp.attention.head_count_kv", 2));
            const int d_head = static_cast<int>(gguf.get_u32("qwen4exp.attention.key_length", 256));
            const int bk_extra = opts.kv_binkv ? (n_hkv * ((d_head <= 128) ? 20 : 36)) : 0;
            const int qsa_extra = opts.kv_binkv ? bk_extra : ((opts.kv_sparse_k > 0) ? (4 * 34 + 34) : 0);
            if (mf_want) {
                const int env_hb = qc::read_mflash_hot_blocks_env();
                const int eff_hb = (env_hb >= 8) ? env_hb : ((opts.kv_mflash_hot_blocks >= 8) ? opts.kv_mflash_hot_blocks : qc::MFlashKvStore::kDefaultHotBlocks);
                const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(n_hkv, d_head, opts.kv_k8v4);
                kin.workspace_bytes = 384ULL * kMiB + static_cast<uint64_t>(n_full) * static_cast<uint64_t>(eff_hb) * static_cast<uint64_t>(blk_stride);
                kin.kv_bytes_per_token = std::max<uint64_t>(64ULL, static_cast<uint64_t>(n_full) * static_cast<uint64_t>(qsa_extra));
            } else {
                // Hot RAM uses Q8V8 in PagedKvStore when spilling, or K8V4/Q8V8 when resident
                kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                    n_full, n_hkv, d_head, opts.kv_k8v4 && !spill_requested, /*is_fp16=*/false, qsa_extra);
                kin.workspace_bytes = 384ULL * kMiB;
            }
            uint64_t active_w = gguf.file_size();
            if (const auto * ple = gguf.find("per_layer_token_embd.weight")) {
                const uint64_t pb = ple->total_bytes();
                if (active_w > pb) active_w -= pb;
            }
            if (opts.embd_cache_mib > 0) {
                if (const auto * te = gguf.find("token_embd.weight")) {
                    const uint64_t eb = te->total_bytes();
                    if (active_w > eb) active_w -= eb;
                }
            }
            if (opts.ram_reserve_mib > 0) {
                active_w = std::min<uint64_t>(active_w, static_cast<uint64_t>(opts.ram_reserve_mib) * kMiB);
            } else if (opts.expert_cache_mib > 0) {
                active_w = std::min<uint64_t>(active_w, (1536ULL + static_cast<uint64_t>(opts.expert_cache_mib)) * kMiB);
            }
            kin.active_weights_bytes = active_w;
            kin.model_max_ctx = std::clamp(static_cast<int>(gguf.get_u32("qwen4exp.context_length", 131072)), 4096, 262144);
        } else if (arch_name == "nanbeige") {
            const int n_phys = static_cast<int>(gguf.get_u32("nanbeige.block_count", 22));
            const int n_loops = std::max(1, static_cast<int>(gguf.get_u32("nanbeige.num_loops", 1)));
            const int n_full = n_phys * n_loops;
            const int n_hkv = static_cast<int>(gguf.get_u32("nanbeige.attention.head_count_kv", 8));
            const int d_head = static_cast<int>(gguf.get_u32("nanbeige.attention.key_length", 128));
            const int bk_extra = opts.kv_binkv ? (n_hkv * ((d_head <= 128) ? 20 : 36)) : 0;
            if (mf_want) {
                const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(n_hkv, d_head, opts.kv_k8v4);
                const size_t denom = std::max<size_t>(1u, static_cast<size_t>(n_full) * blk_stride);
                int auto_hb = std::max(32, std::min(512, ((static_cast<int>((96ULL * kMiB + denom / 2u) / denom) + 7) / 8) * 8));
                const int env_hb = qc::read_mflash_hot_blocks_env();
                const int eff_hb = (env_hb >= 8) ? env_hb : ((opts.kv_mflash_hot_blocks >= 8 && opts.kv_mflash_hot_blocks != qc::MFlashKvStore::kDefaultHotBlocks) ? opts.kv_mflash_hot_blocks : auto_hb);
                kin.workspace_bytes = 320ULL * kMiB + static_cast<uint64_t>(n_full) * static_cast<uint64_t>(eff_hb) * static_cast<uint64_t>(blk_stride);
                kin.kv_bytes_per_token = std::max<uint64_t>(64ULL, static_cast<uint64_t>(n_full) * static_cast<uint64_t>(bk_extra));
            } else {
                kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                    n_full, n_hkv, d_head, opts.kv_k8v4 && !spill_requested, /*is_fp16=*/false, bk_extra);
                kin.workspace_bytes = 320ULL * kMiB;
            }
            kin.active_weights_bytes = gguf.file_size();
            kin.model_max_ctx = std::clamp(static_cast<int>(gguf.get_u32("nanbeige.context_length", 131072)), 4096, 262144);
        } else if (arch_name == "minicpm5_moe") {
            const int n_full = static_cast<int>(gguf.get_u32("minicpm5_moe.block_count", 28));
            const int n_hkv = static_cast<int>(gguf.get_u32("minicpm5_moe.attention.head_count_kv", 2));
            const int d_head = static_cast<int>(gguf.get_u32("minicpm5_moe.attention.key_length", 128));
            const int bk_extra = opts.kv_binkv ? (n_hkv * ((d_head <= 128) ? 20 : 36)) : 0;
            if (mf_want) {
                const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(n_hkv, d_head, opts.kv_k8v4);
                int auto_hb = qc::MFlashKvStore::kDefaultHotBlocks;
                if (blk_stride > 0u && n_full > 0) {
                    const size_t raw_hb = (112ULL * kMiB) / (static_cast<size_t>(n_full) * blk_stride);
                    auto_hb = std::clamp(static_cast<int>((raw_hb / 64u) * 64u), 256, qc::MFlashKvStore::kDefaultHotBlocks);
                }
                const int env_hb = qc::read_mflash_hot_blocks_env();
                const int eff_hb = (env_hb >= 8) ? env_hb : ((opts.kv_mflash_hot_blocks >= 8) ? opts.kv_mflash_hot_blocks : auto_hb);
                kin.workspace_bytes = 320ULL * kMiB + static_cast<uint64_t>(n_full) * static_cast<uint64_t>(eff_hb) * static_cast<uint64_t>(blk_stride);
                kin.kv_bytes_per_token = std::max<uint64_t>(64ULL, static_cast<uint64_t>(n_full) * static_cast<uint64_t>(bk_extra));
            } else {
                kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                    n_full, n_hkv, d_head, opts.kv_k8v4 && !spill_requested, /*is_fp16=*/!opts.kv_k8v4 && !spill_requested, bk_extra);
                kin.workspace_bytes = 320ULL * kMiB;
            }
            uint64_t active_w = gguf.file_size();
            if (opts.ram_reserve_mib > 0) {
                active_w = std::min<uint64_t>(active_w, static_cast<uint64_t>(opts.ram_reserve_mib) * kMiB);
            } else if (expert_cache_mib > 0) {
                active_w = std::min<uint64_t>(active_w, (1152ULL + static_cast<uint64_t>(expert_cache_mib)) * kMiB);
            }
            kin.active_weights_bytes = active_w;
            kin.model_max_ctx = std::clamp(static_cast<int>(gguf.get_u32("minicpm5_moe.context_length", 131072)), 4096, 262144);
        } else {
            // Inkling-2-Mini (hybrid global + SWA layers in PagedKvStore Q8_0 / MFlashKV)
            const int n_layer = static_cast<int>(gguf.get_u32("inkling2.block_count", 48));
            const int n_swa = static_cast<int>(gguf.get_u32("inkling2.attention.sliding_window", 1024));
            int n_hkv = 8;
            if (const auto * hk = gguf.get_kv("inkling2.attention.head_count_kv"); hk && !hk->arr_i.empty()) {
                n_hkv = static_cast<int>(hk->arr_i[0]);
            }
            const int d_head = static_cast<int>(gguf.get_u32("inkling2.attention.key_length", 128));
            int n_global = 0;
            int n_swa_layers = 0;
            if (const auto * swa = gguf.get_kv("inkling2.attention.sliding_window_pattern"); swa && !swa->arr_b.empty()) {
                for (bool b : swa->arr_b) {
                    if (b) ++n_swa_layers;
                    else ++n_global;
                }
            } else {
                n_global = std::max(1, n_layer / 6);
                n_swa_layers = std::max(0, n_layer - n_global);
            }
            const int bk_extra = opts.kv_binkv ? (n_hkv * ((d_head <= 128) ? 20 : 36)) : 0;
            const uint64_t swa_fixed = qc::compute_inkling_fixed_swa_kv_bytes(n_swa_layers, n_swa, n_hkv, d_head);
            if (mf_want && n_global > 0) {
                const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(n_hkv, d_head, /*k8v4=*/false);
                const int auto_hb_raw = (blk_stride > 0u) ? static_cast<int>((96ULL * kMiB) / (static_cast<size_t>(n_global) * blk_stride)) : 256;
                const int auto_hb = std::clamp(((auto_hb_raw + 4) / 8) * 8, 64, 512);
                const int env_hb = qc::read_mflash_hot_blocks_env();
                const int eff_hb = (env_hb >= 8) ? env_hb : ((opts.kv_mflash_hot_blocks >= 8 && opts.kv_mflash_hot_blocks != qc::MFlashKvStore::kDefaultHotBlocks) ? opts.kv_mflash_hot_blocks : auto_hb);
                kin.workspace_bytes = 256ULL * kMiB + swa_fixed + static_cast<uint64_t>(n_global) * static_cast<uint64_t>(eff_hb) * static_cast<uint64_t>(blk_stride);
                kin.kv_bytes_per_token = std::max<uint64_t>(64ULL, static_cast<uint64_t>(n_global) * static_cast<uint64_t>(bk_extra));
            } else {
                kin.kv_bytes_per_token = qc::compute_kv_bytes_per_token(
                    std::max(1, n_global), n_hkv, d_head, /*kv_k8v4=*/false, /*is_fp16=*/false, bk_extra);
                kin.workspace_bytes = 256ULL * kMiB + swa_fixed;
            }
            kin.active_weights_bytes = gguf.file_size();
            kin.model_max_ctx = std::clamp(static_cast<int>(gguf.get_u32("inkling2.context_length", 131072)), 4096, 262144);
        }

        int max_safe_ctx = opts.max_ctx;
        if (mem_tot_mib > 0) {
            const auto kbud = qc::compute_max_safe_ram_ctx(kin);
            max_safe_ctx = kbud.max_safe_ram_ctx;
            if (!spill_requested || !spill_supported) {
                if (opts.max_ctx > max_safe_ctx) {
                    if (qc::tarkh_ctx_guard_enabled()) {
                        std::fprintf(stderr,
                            "[tarkh-guard] WARNING: requested --ctx %d exceeds max_safe_ram_ctx=%d "
                            "(arch=%s, RAM=%llu MiB, weights=%.0f MiB, kv=%.1f KiB/tok); "
                            "clamping ctx to %d to prevent OOM/LMKD crash.%s\n",
                            opts.max_ctx, max_safe_ctx,
                            arch_name.empty() ? "inkling2" : arch_name.c_str(),
                            static_cast<unsigned long long>(mem_tot_mib),
                            static_cast<double>(kin.active_weights_bytes) / static_cast<double>(kMiB),
                            static_cast<double>(kin.kv_bytes_per_token) / 1024.0,
                            max_safe_ctx,
                            spill_supported
                                ? " Pass --kv-spill-dir <dir> to explicitly enable SSD/UFS KV offload."
                                : "");
                        opts.max_ctx = max_safe_ctx;
                    } else {
                        std::fprintf(stderr,
                            "[tarkh-guard] bypassed via TARKH_CTX_GUARD=0: keeping --ctx %d (arch=%s, max_safe_ram_ctx=%d)\n",
                            opts.max_ctx, arch_name.empty() ? "inkling2" : arch_name.c_str(), max_safe_ctx);
                    }
                }
                opts.kv_ram_hot_tokens = opts.max_ctx;
            } else {
                const int hot_ceiling = std::max(512, std::min(opts.max_ctx, max_safe_ctx));
                int eff_hot = kv_hot_tokens_set
                    ? std::clamp(opts.kv_ram_hot_tokens, 512, hot_ceiling)
                    : hot_ceiling;
                eff_hot = std::max(512, (eff_hot / 512) * 512);
                opts.kv_ram_hot_tokens = eff_hot;
                std::fprintf(stderr,
                    "[tarkh-kv] SSD/UFS KV offload enabled: dir=%s ctx=%d kv_hot_tokens=%d "
                    "(max_safe_ram_ctx=%d, kv=%.1f KiB/tok, cold_q4=%d)\n",
                    opts.kv_spill_dir.c_str(), opts.max_ctx, opts.kv_ram_hot_tokens,
                    max_safe_ctx, static_cast<double>(kin.kv_bytes_per_token) / 1024.0,
                    opts.kv_cold_q4 ? 1 : 0);
            }
        } else if (spill_requested && spill_supported && !kv_hot_tokens_set) {
            opts.kv_ram_hot_tokens = std::min(opts.max_ctx, 8192);
        }

        kv_tel.max_safe_ram_ctx = max_safe_ctx;
        kv_tel.kv_bytes_per_tok = kin.kv_bytes_per_token;
        kv_tel.kv_spill_enabled = mf_want || (spill_requested && spill_supported);
        kv_tel.kv_spill_dir = kv_tel.kv_spill_enabled ? opts.kv_spill_dir : "";
        kv_tel.kv_hot_tokens = (spill_requested && spill_supported) ? opts.kv_ram_hot_tokens : opts.max_ctx;
        kv_tel.kv_ram_mb = (static_cast<double>(kv_tel.kv_hot_tokens) * static_cast<double>(kin.kv_bytes_per_token)) /
                           static_cast<double>(kMiB);
    }

    qc::ThreadPool pool(pool_init_threads);
    apply_cli_pool_threads(pool);

    auto make_cli_cfg = [&](const std::string & arch, int max_ctx_val, bool k8v4_val) -> qc::TarkhCliConfig {
        qc::TarkhCliConfig cc;
        cc.model_path = model_path;
        cc.arch_name = arch.empty() ? "inkling2" : arch;
        cc.quant_label = qc::infer_model_quant_label(gguf);
        cc.model_bytes = gguf.file_size();
        cc.max_ctx = max_ctx_val;
        cc.max_tokens = decode_steps_set ? std::max(1, decode_steps) : 1024;
        cc.kv_k8v4 = k8v4_val;
        cc.cli_think = cli_think;
        cc.spec_k = spec_k;
        cc.spec_min_p = spec_min_p;
        cc.draft_conf = draft_conf;
        cc.spec_tree = spec_tree;
        cc.tree_max_nodes = tree_max_nodes;
        cc.tree_branch_thresh = tree_branch_thresh;
        cc.lookup_max_t = opts.lookup_max_t;
        cc.dspark_k = dspark_k;
        cc.dspark_pmin = dspark_pmin;
        cc.power_mode = opts.power_mode;
        cc.cpu_duty_pct = opts.cpu_duty_pct;
        cc.thermal_cap_c = opts.thermal_cap_c;
        cc.kv_tel = kv_tel;
        return cc;
    };

    // Auto-dispatch MiniCPM5-15B-A2.5B (`minicpm5_moe`) -> dedicated 4-row NEON SDOT/SMMLA + LRU Slab Cache + Async Flash Prefetch engine!
    if (arch_name == "minicpm5_moe") {
        qc::MiniCpm5Options mopts;
        mopts.max_ctx = opts.max_ctx;
        mopts.ram_reserve_mib = opts.ram_reserve_mib;
        mopts.expert_cache_mib = std::max(0, expert_cache_mib);
        mopts.prefetch_k = prefetch_k;
        mopts.io_threads = io_threads;
        mopts.embd_cache_mib = opts.embd_cache_mib;
        mopts.prefetch_pred_path = prefetch_pred_path;
        mopts.codec_spec = opts.codec_spec;
        mopts.use_tmac = opts.use_tmac;
        mopts.vk_lock = opts.vk_lock;
        mopts.moe_spec_budget = opts.moe_spec_budget;
        mopts.moe_top_p = opts.moe_top_p;
        if (moe_k_min_set) mopts.moe_k_min = opts.moe_k_min;
        for (int b = 0; b < 3; ++b) mopts.moe_layer_k[b] = opts.moe_layer_k[b];
        mopts.moe_hot_bias = opts.moe_hot_bias;
        if (moe_hot_pin_set) mopts.moe_hot_pin = opts.moe_hot_pin;
        mopts.hot_head_tau = opts.hot_head_tau;
        mopts.kv_k8v4 = opts.kv_k8v4;
        mopts.kv_spill_dir = opts.kv_spill_dir;
        mopts.kv_ram_hot_tokens = opts.kv_ram_hot_tokens;
        mopts.kv_cold_q4 = opts.kv_cold_q4;
        mopts.kv_sparse_k = std::max(0, kv_sparse_k);
        mopts.kv_binkv = opts.kv_binkv;
        mopts.kv_binkv_q4 = opts.kv_binkv_q4;
        mopts.kv_mflash = opts.kv_mflash;
        mopts.kv_mflash_disable = opts.kv_mflash_disable;
        mopts.kv_mflash_hot_blocks = opts.kv_mflash_hot_blocks;
        // Auto-detect companion 2L or 1L expert_prefetch_predictor.safetensors next to the GGUF if not explicitly provided!
        if (mopts.prefetch_pred_path.empty() && (mopts.expert_cache_mib > 0 || mopts.ram_reserve_mib > 0)) {
            const size_t slash = model_path.find_last_of("/\\");
            const std::string dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
            const std::string cand2l = dir + "/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8.safetensors";
            const std::string cand1l = dir + "/MiniCPM5-15B-A2_5B-expert_prefetch_predictor.safetensors";
            if (::access(cand2l.c_str(), R_OK) == 0) mopts.prefetch_pred_path = cand2l;
            else if (::access(cand1l.c_str(), R_OK) == 0) mopts.prefetch_pred_path = cand1l;
        }
        if (prefetch_horizon > 0) {
            mopts.prefetch_horizon = prefetch_horizon;
        } else if (mopts.prefetch_pred_path.find("2L") != std::string::npos ||
                   mopts.prefetch_pred_path.find("2l") != std::string::npos) {
            mopts.prefetch_horizon = 2;
        } else {
            mopts.prefetch_horizon = 1;
        }

        qc::MiniCpm5Engine cpm(gguf, pool, mopts);
        qc::BpeTokenizer tok;
        tok.load(gguf);
        cpm.configure_codec(tok);

        if (!tree_max_nodes_explicit) {
            const auto & prof = qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/false);
            if (prof.silicon_profile == qc::TarkhSiliconProfile::CPU_ARM64_LOWEND_SBC) {
                tree_max_nodes = 5;
            } else if (prof.cpu_isa == "arm64_i8mm") {
                tree_max_nodes = 8;
            }
        }

        // Optional Tarkh EAGLE-3 64 MiB Tree Drafter (takes priority over DSpark when provided!)
        qc::Qwen4Eagle3Drafter cpm_e3;
        if (eagle3_path == "auto") {
            const size_t slash = model_path.find_last_of("/\\");
            const std::string dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
            const std::string cand = dir + "/MiniCPM5-15B-A2.5B-Tarkh-EAGLE3-ML8.pack";
            if (::access(cand.c_str(), R_OK) == 0) eagle3_path = cand;
            else eagle3_path.clear();
        }
        if (!eagle3_path.empty() && spec_k > 0) {
            if (!spec_k_set) spec_k = 4;
            if (cpm_e3.load(eagle3_path, cpm.tok_embd_tensor(), cpm.lm_head_tensor(), pool, mopts.max_ctx,
                            [&cpm](int32_t tid, float * dst) { cpm.read_tok_embd_pub(tid, dst); })) {
                cpm.set_dspark_taps(cpm_e3.tap_layers());
                std::printf("quanta_core [minicpm5_moe] loaded EAGLE-3 drafter %s (S=%d, taps=%d, tree=%d, prepack=%d)\n",
                            eagle3_path.c_str(), cpm_e3.shortlist_size(), cpm_e3.n_taps(), tree_max_nodes, cpm_e3.prepacked() ? 1 : 0);
            } else {
                std::fprintf(stderr, "warning: failed to load EAGLE-3 drafter %s\n", eagle3_path.c_str());
            }
        }

        // Optional DSpark speculative drafter (auto-detect companion *-DSpark.gguf in server mode or `--dspark auto` when EAGLE-3 is off)
        qc::MiniCpm5DsparkDrafter dspark;
        if (!cpm_e3.loaded() && spec_k > 0) {
            if (dspark_path == "auto" || (dspark_path.empty() && server_mode)) {
                const size_t slash = model_path.find_last_of("/\\");
                const std::string dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
                const std::string cand = dir + "/MiniCPM5-15B-A2.5B-DSpark.gguf";
                if (::access(cand.c_str(), R_OK) == 0) dspark_path = cand;
                else dspark_path.clear();
            } else if (dspark_path == "off" || dspark_path == "none") {
                dspark_path.clear();
            }
            if (!dspark_path.empty()) {
                const bool use_q4 = dspark_q4_set ? dspark_q4 : (cpm.expert_cache_mib() > 0);
                if (!dspark.load(dspark_path, cpm, pool, use_q4)) {
                    std::fprintf(stderr, "warning: failed to load DSpark drafter %s; continuing without DSpark\n", dspark_path.c_str());
                } else if (!dspark_k_set && cpm.expert_cache_mib() > 0) {
                    // Keep verify batch B=1+k within per-layer LRU slab budget so we never thrash flash cache!
                    const int slots_per_layer = cpm.expert_cache_slots() / std::max(1, cpm.config().n_layer - cpm.config().n_dense_lead);
                    dspark_k = (slots_per_layer >= 72) ? 5 : (slots_per_layer >= 40 ? 3 : 2);
                }
            }
        }
        const double load_s = std::chrono::duration<double>(Clock::now() - t0).count();

        if (test_tree_parity) {
            std::vector<int32_t> prefix = {tok.bos_id(), 785, 3974};
            const int B = 10;
            int32_t ttok[B] = {13876, 916, 42, 279, 3177, 11, 321, 998, 561, 314};
            int tpar[B]     = {   -1,   0,  1,   2,    3,  0,   5,   6,   1,   8};
            std::vector<int32_t> ref_top(B, -1);
            std::vector<std::vector<float>> ref_logits(B);
            for (int node = 0; node < B; ++node) {
                std::vector<int> path;
                for (int c = node; c >= 0; c = tpar[c]) path.push_back(c);
                std::reverse(path.begin(), path.end());
                cpm.reset_state();
                for (int32_t id : prefix) cpm.step(id, false);
                for (size_t k = 0; k < path.size(); ++k) cpm.step(ttok[path[k]], k + 1 == path.size());
                ref_logits[node] = cpm.logits();
                ref_top[node] = cpm.argmax_logit();
            }
            std::vector<int32_t> post_seq = {5617, 539, 279, 6565};
            std::vector<int32_t> ref_post_top(post_seq.size(), -1);
            cpm.reset_state();
            for (int32_t id : prefix) cpm.step(id, false);
            for (int nd : {0, 5, 6, 7}) cpm.step(ttok[nd], false);
            for (size_t k = 0; k < post_seq.size(); ++k) {
                cpm.step(post_seq[k], true);
                ref_post_top[k] = cpm.argmax_logit();
            }
            cpm.reset_state();
            cpm.step_batch(prefix.data(), static_cast<int>(prefix.size()), static_cast<int>(prefix.size()));
            cpm.begin_spec_verify_tree(B, tpar);
            cpm.step_batch(ttok, B, 0);
            bool ok = true;
            for (int node = 0; node < B; ++node) {
                int gtop = qc::MiniCpm5Engine::argmax_vec(cpm.batch_logits()[node]);
                float top_diff = std::fabs(cpm.batch_logits()[node][ref_top[node]] - ref_logits[node][ref_top[node]]);
                if (gtop != ref_top[node]) ok = false;
                std::printf("  [minicpm5-tree %d p=%d] ref_top=%d got_top=%d top_logit_diff=%.5f %s\n",
                            node, tpar[node], ref_top[node], gtop, top_diff, (gtop == ref_top[node]) ? "OK" : "MISMATCH");
            }
            const int acc_path[4] = {0, 5, 6, 7};
            cpm.commit_spec_verify_path(acc_path, 4);
            for (size_t k = 0; k < post_seq.size(); ++k) {
                cpm.step(post_seq[k], true);
                int gtop = cpm.argmax_logit();
                if (gtop != ref_post_top[k]) ok = false;
                std::printf("  [minicpm5-post +%zu] ref_top=%d got_top=%d %s\n",
                            k + 1, ref_post_top[k], gtop, (gtop == ref_post_top[k]) ? "OK" : "MISMATCH");
            }
            std::printf("MINICPM5 TREE VERIFY + COMPACT COMMIT PARITY: %s\n", ok ? "PASS (14/14 exact!)" : "FAIL");
            return ok ? 0 : 1;
        }
        setup_steer_for(cpm, model_path, cpm.config().n_embd);

        if (test_batch_parity) {
            std::vector<int32_t> seq = {tok.bos_id(), 785, 3974, 13876, 916, 42};
            for (auto & id : seq) if (id >= cpm.config().vocab_size || id < 0) id = 10;
            std::vector<std::vector<float>> ref_logits(seq.size());
            cpm.reset_state();
            for (size_t i = 0; i < seq.size(); ++i) {
                cpm.step(seq[i], true);
                ref_logits[i] = cpm.logits();
            }
            cpm.reset_state();
            cpm.step_batch(seq.data(), static_cast<int>(seq.size()), 0);
            float max_diff = 0.0f;
            bool top_ok = true;
            for (size_t i = 0; i < seq.size(); ++i) {
                int r_top = qc::MiniCpm5Engine::argmax_vec(ref_logits[i]);
                int g_top = qc::MiniCpm5Engine::argmax_vec(cpm.batch_logits()[i]);
                float md = 0.0f;
                for (size_t j = 0; j < ref_logits[i].size(); ++j) {
                    md = std::max(md, std::fabs(ref_logits[i][j] - cpm.batch_logits()[i][j]));
                }
                max_diff = std::max(max_diff, md);
                if (r_top != g_top) top_ok = false;
                std::printf("  [minicpm5] pos %zu: ref_top=%d got_top=%d max_abs_diff=%.6f\n", i, r_top, g_top, md);
            }
            std::printf("MINICPM5 BATCH PARITY: %s (max_abs_diff=%.6f)\n", (top_ok && max_diff < 5e-2f) ? "PASS" : "FAIL", max_diff);
            return (top_ok && max_diff < 5e-2f) ? 0 : 1;
        }

        if (prefill_bench > 0) {
            std::vector<int32_t> ids(static_cast<size_t>(prefill_bench));
            for (int i = 0; i < prefill_bench; ++i) ids[i] = (i == 0) ? tok.bos_id() : (100 + (i * 131) % 20000);
            for (int r = 0; r < repeats; ++r) {
                cpm.reset_state();
                const long f0 = read_majflt();
                auto p0 = Clock::now();
                for (int i = 0; i < prefill_bench; ) {
                    int ch = std::min(64, prefill_bench - i);
                    cpm.step_batch(ids.data() + i, ch, (i + ch == prefill_bench) ? (ch - 1) : ch);
                    i += ch;
                }
                const double dt = std::chrono::duration<double>(Clock::now() - p0).count();
                const long f1 = read_majflt();
                std::printf("[minicpm5] prefill_bench run %d: %d tok in %.2fs = %.2f tok/s (majflt=%ld)\n",
                            r + 1, prefill_bench, dt, prefill_bench / dt, f1 - f0);
            }
            return 0;
        }

        if (cli_mode) {
            auto cc = make_cli_cfg("minicpm5_moe", mopts.max_ctx, mopts.kv_k8v4);
            cc.spec_k = cpm_e3.loaded() ? (spec_k_set ? spec_k : 4)
                      : (dspark.loaded() ? (spec_k_set ? spec_k : std::min(dspark_k, dspark.block_size()))
                                         : (spec_k_set ? spec_k : 0));
            return qc::run_tarkh_cli<qc::MiniCpm5Engine>(
                cpm, tok, pool, cc, nullptr, nullptr, nullptr,
                cpm_e3.loaded() ? &cpm_e3 : nullptr,
                dspark.loaded() ? &dspark : nullptr);
        }

        std::printf("quanta_core [minicpm5_moe] loaded %s (%.2f GiB) in %.2fs | threads=%d | L=%d E=%d K=%d | vq16=%d gemq=%d ace_p=%.2f | ctx=%d kv=%s msa2_k=%d | pin=%dM lru=%dM (%d slots) vk_lock=%dM | pred=%d (h=%d, k=%d, io=%d) | e3=%d | dspark=%s | embd=%dM | codec=%s\n",
                    model_path.c_str(), gguf.file_size() / 1073741824.0, load_s,
                    pool.n_threads(), cpm.config().n_layer, cpm.config().n_expert, cpm.config().n_expert_used,
                    cpm.config().q2_vq16 ? 1 : 0, cpm.config().gemq_mixed ? 1 : 0, mopts.moe_top_p,
                    cpm.config().max_ctx, mopts.kv_k8v4 ? "k8v4" : "fp16", mopts.kv_sparse_k,
                    cpm.dense_pinned_mib(), cpm.expert_cache_mib(), cpm.expert_cache_slots(), cpm.vk_locked_mib(),
                    cpm.prefetch_predictor_loaded() ? 1 : 0, mopts.prefetch_horizon, mopts.prefetch_k, mopts.io_threads,
                    cpm_e3.loaded() ? 1 : 0,
                    dspark.loaded() ? (std::to_string(static_cast<int>(dspark.model_mem_mib())) + "M").c_str() : "off",
                    cpm.embd_lazy_enabled() ? mopts.embd_cache_mib : 0,
                    cpm.codec_active() ? mopts.codec_spec.c_str() : "full");
        std::fflush(stdout);

        if (server_mode) {
            if (port <= 0) port = 8080;
            const std::string srv_key = resolve_server_api_key();
            const int eff_k = cpm_e3.loaded() ? (spec_k_set ? spec_k : 4)
                            : (dspark.loaded() ? (spec_k_set ? spec_k : std::min(dspark_k, dspark.block_size()))
                                               : (spec_k_set ? spec_k : 0));
            qc::QuantaHttpServer<qc::MiniCpm5Engine> server(cpm, tok, alias, mopts.max_ctx, srv_key,
                                                            slot_save_path, nullptr, &pool, eff_k, spec_min_p,
                                                            nullptr, opts.lookup_max_t, nullptr, dspark_pmin,
                                                            false, tree_max_nodes, tree_branch_thresh,
                                                            cpm_e3.loaded() ? &cpm_e3 : nullptr,
                                                            dspark.loaded() ? &dspark : nullptr,
                                                            3.0f, nullptr,
                                                            opts.cpu_duty_pct, opts.thermal_cap_c, opts.power_mode, kv_tel);
            server.set_spec_auto(spec_auto_attached);
            server.set_steer_runtime(&steer_rt);
            server.set_live_progress(log_progress, log_progress_ms);
            return server.run(host, port);
        }

        if (prompt_ids.empty()) {
            const std::string pstr = prompt_text.empty()
                ? "<|im_start|>user\nWrite a fast Python quicksort in 10 lines.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                : ("<|im_start|>user\n" + prompt_text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
            prompt_ids = tok.encode(pstr, true);
            if (tok.add_bos_token() && (prompt_ids.empty() || prompt_ids[0] != tok.bos_id())) {
                prompt_ids.insert(prompt_ids.begin(), tok.bos_id());
            }
        }

        struct E3RunStats {
            int drafted = 0, accepted = 0, rounds = 0;
            double draft_ms = 0.0, ctx_ms = 0.0, verify_ms = 0.0;
        };
        auto run_minicpm5_decode = [&](bool use_spec_drafter, std::vector<int32_t> & gen_out,
                                       double & pp_s_out, double & tg_s_out,
                                       long & pf_flt, long & tg_flt, int & tgt_steps_out, E3RunStats & e3s) {
            e3s = {};
            cpm.reset_state();
            cpm.reset_profile();
            if (dspark.loaded()) { dspark.reset(); dspark.reset_stats(); }
            if (cpm_e3.loaded()) cpm_e3.reset();
            const long f0 = read_majflt();
            auto p0 = Clock::now();
            const int env_ch_gguf = qc::read_tarkh_prefill_chunk_env(64, 1024);
            const size_t gguf_ch = (env_ch_gguf > 0) ? static_cast<size_t>(env_ch_gguf) : 32u;
            for (size_t i = 0; i < prompt_ids.size(); ) {
                const int ch = static_cast<int>(std::min<size_t>(gguf_ch, prompt_ids.size() - i));
                const bool last = (i + ch == prompt_ids.size());
                cpm.step_batch(prompt_ids.data() + i, ch, last ? (ch - 1) : ch);
                if (use_spec_drafter && cpm_e3.loaded()) {
                    cpm_e3.commit_accepted(cpm.batch_taps().data(), prompt_ids.data() + i, ch);
                } else if (use_spec_drafter && dspark.loaded()) {
                    dspark.inject(cpm.batch_taps().data(), ch, static_cast<int>(i));
                }
                i += ch;
            }
            pp_s_out = std::chrono::duration<double>(Clock::now() - p0).count();
            const long f1 = read_majflt();
            pf_flt = f1 - f0;

            gen_out.clear();
            gen_out.reserve(static_cast<size_t>(decode_steps));
            int32_t nxt = cpm.argmax_logit();
            const int32_t im_end = tok.find_token("<|im_end|>");
            tgt_steps_out = 0;
            qc::PowerGovernor gov(opts.cpu_duty_pct, opts.thermal_cap_c, &pool, -1, opts.power_mode);
            auto g0 = Clock::now();
            if (use_spec_drafter && cpm_e3.loaded()) {
                qc::SpecTree tree {};
                while (static_cast<int>(gen_out.size()) < decode_steps) {
                    gen_out.push_back(nxt);
                    if (nxt == tok.eos_id() || (im_end >= 0 && nxt == im_end)) break;
                    const int rem = decode_steps - static_cast<int>(gen_out.size());
                    if (rem <= 0) break;
                    qc::ScopedPowerPace pace(gov);
                    const int base_pos = cpm.pos();
                    const int k_try = std::min({spec_k, rem, 5});
                    const int max_n = std::min({tree_max_nodes, mopts.max_ctx - 3 - base_pos, qc::SpecTree::kMaxNodes});
                    auto tdr0 = Clock::now();
                    const int n_draft = cpm_e3.draft_tree(nxt, k_try, tree, max_n, tree_branch_thresh, 0.12f);
                    e3s.draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                    if (n_draft <= 0) {
                        cpm.step(nxt, true);
                        ++tgt_steps_out;
                        auto tc0 = Clock::now();
                        cpm_e3.commit_accepted(cpm.last_tap().data(), &nxt, 1);
                        e3s.ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        nxt = cpm.argmax_logit();
                        continue;
                    }
                    const int B = tree.n_nodes;
                    e3s.drafted += n_draft;
                    e3s.rounds += 1;
                    auto tv0 = Clock::now();
                    cpm.begin_spec_verify_tree(B, tree.parents);
                    cpm.step_batch(tree.tokens, B, 0);
                    ++tgt_steps_out;
                    e3s.verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();

                    int acc_nodes[qc::SpecTree::kMaxNodes];
                    int n_acc_path = 0;
                    acc_nodes[n_acc_path++] = 0;
                    int cur = 0;
                    int32_t bonus = -1;
                    bool stop = false;
                    while (true) {
                        const int32_t pred = qc::MiniCpm5Engine::argmax_vec(cpm.batch_logits()[cur]);
                        int matched = -1;
                        for (int ch = cur + 1; ch < B; ++ch) {
                            if (tree.parents[ch] == cur && tree.tokens[ch] == pred) { matched = ch; break; }
                        }
                        if (matched >= 0) {
                            acc_nodes[n_acc_path++] = matched;
                            e3s.accepted += 1;
                            gen_out.push_back(pred);
                            cur = matched;
                            if (pred == tok.eos_id() || (im_end >= 0 && pred == im_end) ||
                                static_cast<int>(gen_out.size()) >= decode_steps) {
                                stop = true;
                                break;
                            }
                        } else {
                            bonus = pred;
                            break;
                        }
                    }
                    cpm.commit_spec_verify_path(acc_nodes, n_acc_path);
                    auto tc0 = Clock::now();
                    const size_t tdim = static_cast<size_t>(cpm.df2_n_taps()) * cpm.config().n_embd;
                    std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                    int32_t gtoks[qc::SpecTree::kMaxNodes];
                    for (int k = 0; k < n_acc_path; ++k) {
                        gtoks[k] = tree.tokens[acc_nodes[k]];
                        std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                    cpm.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                    tdim * sizeof(float));
                    }
                    cpm_e3.commit_accepted(gtaps.data(), gtoks, n_acc_path);
                    e3s.ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                    if (stop) break;
                    nxt = (bonus >= 0) ? bonus : qc::MiniCpm5Engine::argmax_vec(cpm.batch_logits()[cur]);
                }
            } else if (use_spec_drafter && dspark.loaded()) {
                std::vector<int32_t> drafts;
                std::vector<int32_t> verify(static_cast<size_t>(dspark.block_size() + 1));
                while (static_cast<int>(gen_out.size()) < decode_steps) {
                    gen_out.push_back(nxt);
                    if (nxt == tok.eos_id() || (im_end >= 0 && nxt == im_end)) break;
                    const int rem = decode_steps - static_cast<int>(gen_out.size());
                    if (rem <= 0) break;
                    qc::ScopedPowerPace pace(gov);
                    const int base_pos = cpm.pos();
                    const int max_d = std::min({dspark_k, dspark.block_size(), rem});
                    dspark.draft(nxt, base_pos, cpm, max_d, dspark_pmin, drafts);
                    if (drafts.empty()) {
                        cpm.step(nxt, true);
                        ++tgt_steps_out;
                        dspark.inject(cpm.last_tap().data(), 1, base_pos);
                        nxt = cpm.argmax_logit();
                        continue;
                    }
                    const int nd = static_cast<int>(drafts.size());
                    const int B = 1 + nd;
                    verify[0] = nxt;
                    for (int k = 0; k < nd; ++k) verify[1 + k] = drafts[k];
                    cpm.begin_spec_verify(B);
                    // Skip eager LM heads inside step_batch; compute adaptively in B<=4 SMMLA/AVX2 chunks with early-stop!
                    cpm.step_batch(verify.data(), B, B);
                    ++tgt_steps_out;
                    int n_acc = 0;
                    int32_t bonus = -1;
                    bool stop = false;
                    static thread_local std::vector<float> v_logits[4];
                    for (int c0 = 0; c0 < B && bonus < 0 && !stop; c0 += 4) {
                        const int cn = std::min(4, B - c0);
                        const float * h_ptrs[4];
                        float * o_ptrs[4];
                        for (int j = 0; j < cn; ++j) {
                            v_logits[j].resize(static_cast<size_t>(cpm.config().vocab_size));
                            h_ptrs[j] = cpm.batch_hidden()[c0 + j].data();
                            o_ptrs[j] = v_logits[j].data();
                        }
                        cpm.compute_lm_head_batch_pub(h_ptrs, cn, o_ptrs);
                        for (int j = 0; j < cn; ++j) {
                            const int pos_j = c0 + j;
                            const int32_t ttok = qc::MiniCpm5Engine::argmax_vec(v_logits[j]);
                            if (pos_j == nd) {
                                bonus = ttok;
                                break;
                            }
                            if (ttok == drafts[pos_j]) {
                                ++n_acc;
                                gen_out.push_back(drafts[pos_j]);
                                if (drafts[pos_j] == tok.eos_id() || (im_end >= 0 && drafts[pos_j] == im_end) ||
                                    static_cast<int>(gen_out.size()) >= decode_steps) {
                                    stop = true;
                                    break;
                                }
                            } else {
                                bonus = ttok;
                                break;
                            }
                        }
                    }
                    cpm.commit_spec_verify(1 + n_acc);
                    dspark.record_accepted(n_acc);
                    dspark.inject(cpm.batch_taps().data(), 1 + n_acc, base_pos);
                    if (stop) break;
                    nxt = bonus;
                }
            } else {
                for (int s = 0; s < decode_steps; ++s) {
                    gen_out.push_back(nxt);
                    if (nxt == tok.eos_id() || (im_end >= 0 && nxt == im_end)) break;
                    if (s + 1 < decode_steps) {
                        qc::ScopedPowerPace pace(gov);
                        cpm.step(nxt, true);
                        ++tgt_steps_out;
                        nxt = cpm.argmax_logit();
                    }
                }
            }
            tg_s_out = std::chrono::duration<double>(Clock::now() - g0).count();
            tg_flt = read_majflt() - f1;
        };

        if (test_dspark_parity) {
            if (!dspark.loaded() && !cpm_e3.loaded()) {
                std::fprintf(stderr, "error: --test-dspark-parity requires --dspark or --eagle3 <path>\n");
                return 1;
            }
            std::vector<int32_t> ref_gen, sp_gen;
            double r_pp = 0, r_tg = 0, s_pp = 0, s_tg = 0;
            long r_pf = 0, r_tf = 0, s_pf = 0, s_tf = 0;
            int r_steps = 0, s_steps = 0;
            E3RunStats r_e3, s_e3;
            run_minicpm5_decode(false, ref_gen, r_pp, r_tg, r_pf, r_tf, r_steps, r_e3);
            run_minicpm5_decode(true,  sp_gen,  s_pp, s_tg, s_pf, s_tf, s_steps, s_e3);
            const bool exact = (ref_gen == sp_gen);
            const double base_tps = ref_gen.size() / std::max(r_tg, 1e-6);
            const double sp_tps = sp_gen.size() / std::max(s_tg, 1e-6);
            if (cpm_e3.loaded()) {
                const double mean_tau = s_steps > 0 ? (static_cast<double>(sp_gen.size()) / s_steps) : 1.0;
                const double acc_pct = s_e3.drafted > 0 ? (100.0 * s_e3.accepted / s_e3.drafted) : 0.0;
                std::printf("MINICPM5 EAGLE3 PARITY: %s (%zu/%zu exact tokens) | base=%.2f t/s -> e3=%.2f t/s (%.2fx) | tau=%.2f tok/step (accept=%.1f%%, %d/%d, draft=%.1fms/rd, ctx=%.1fms/rd, ver=%.1fms/rd)\n",
                            exact ? "PASS" : "FAIL", ref_gen.size(), sp_gen.size(),
                            base_tps, sp_tps, sp_tps / std::max(base_tps, 1e-6),
                            mean_tau, acc_pct, s_e3.accepted, s_e3.drafted,
                            s_e3.rounds ? s_e3.draft_ms / s_e3.rounds : 0.0,
                            s_e3.rounds ? s_e3.ctx_ms / s_e3.rounds : 0.0,
                            s_e3.rounds ? s_e3.verify_ms / s_e3.rounds : 0.0);
            } else {
                const auto & ds = dspark.stats();
                const double mean_tau = ds.steps > 0 ? (1.0 + static_cast<double>(ds.total_accepted) / ds.steps) : 1.0;
                const double acc_pct = ds.total_drafted > 0 ? (100.0 * ds.total_accepted / ds.total_drafted) : 0.0;
                std::printf("MINICPM5 DSPARK PARITY: %s (%zu/%zu exact tokens) | base=%.2f t/s -> dspark=%.2f t/s (%.2fx) | tau=%.2f tok/step (accept=%.1f%%, %d/%d, draft=%.1fms/step, lmhead=%.1fms/step, inj=%.1fms/step)\n",
                            exact ? "PASS" : "FAIL", ref_gen.size(), sp_gen.size(),
                            base_tps, sp_tps, sp_tps / std::max(base_tps, 1e-6),
                            mean_tau, acc_pct, ds.total_accepted, ds.total_drafted,
                            ds.steps ? ds.draft_ms / ds.steps : 0.0,
                            ds.steps ? ds.lmhead_ms / ds.steps : 0.0,
                            ds.steps ? ds.inject_ms / ds.steps : 0.0);
            }
            if (!exact) {
                for (size_t i = 0; i < std::min(ref_gen.size(), sp_gen.size()); ++i) {
                    if (ref_gen[i] != sp_gen[i]) {
                        std::printf("  first mismatch at tok %zu: ref=%d sp=%d\n", i, ref_gen[i], sp_gen[i]);
                        break;
                    }
                }
            }
            std::printf("[minicpm5+spec] output: %s\n", tok.decode(sp_gen).c_str());
            return exact ? 0 : 1;
        }

        for (int r = 0; r < repeats; ++r) {
            BenchThermalProbe therm;
            therm.begin(bench_report);
            std::vector<int32_t> gen;
            double pp_s = 0, tg_s = 0;
            long pf_flt = 0, tg_flt = 0;
            int tgt_steps = 0;
            E3RunStats e3s;
            run_minicpm5_decode(cpm_e3.loaded() || dspark.loaded(), gen, pp_s, tg_s, pf_flt, tg_flt, tgt_steps, e3s);
            const auto & pr = cpm.profile();
            const double d_tok = std::max(1, pr.tokens);
            const auto & cs = cpm.cache_stats();
            const double hit_pct = cs.total_reqs ? (100.0 * static_cast<double>(cs.cache_hits + cs.prefetch_hits) / static_cast<double>(cs.total_reqs)) : 100.0;
            const double pf_pct  = cs.total_reqs ? (100.0 * static_cast<double>(cs.prefetch_hits) / static_cast<double>(cs.total_reqs)) : 0.0;
            std::printf("[minicpm5] run %d: pp=%.2f t/s (%zu tok, majflt=%ld) | tg=%.2f t/s (%zu tok, majflt=%ld)",
                        r + 1, prompt_ids.size() / std::max(pp_s, 1e-6), prompt_ids.size(), pf_flt,
                        gen.size() / std::max(tg_s, 1e-6), gen.size(), tg_flt);
            if (cpm_e3.loaded()) {
                const double mean_tau = tgt_steps > 0 ? (static_cast<double>(gen.size()) / tgt_steps) : 1.0;
                const double acc_pct = e3s.drafted > 0 ? (100.0 * e3s.accepted / e3s.drafted) : 0.0;
                std::printf(" | e3 tau=%.2f (acc=%.1f%% %d/%d, steps=%d, draft=%.1fms/rd, ctx=%.1fms/rd, ver=%.1fms/rd)",
                            mean_tau, acc_pct, e3s.accepted, e3s.drafted, tgt_steps,
                            e3s.rounds ? e3s.draft_ms / e3s.rounds : 0.0,
                            e3s.rounds ? e3s.ctx_ms / e3s.rounds : 0.0,
                            e3s.rounds ? e3s.verify_ms / e3s.rounds : 0.0);
            } else if (dspark.loaded()) {
                const auto & ds = dspark.stats();
                const double mean_tau = ds.steps > 0 ? (1.0 + static_cast<double>(ds.total_accepted) / ds.steps) : 1.0;
                const double acc_pct = ds.total_drafted > 0 ? (100.0 * ds.total_accepted / ds.total_drafted) : 0.0;
                std::printf(" | dspark tau=%.2f (acc=%.1f%% %d/%d, steps=%d, draft=%.1fms/step, lmh=%.1fms/step, inj=%.1fms/step)",
                            mean_tau, acc_pct, ds.total_accepted, ds.total_drafted, tgt_steps,
                            ds.steps ? ds.draft_ms / ds.steps : 0.0,
                            ds.steps ? ds.lmhead_ms / ds.steps : 0.0,
                            ds.steps ? ds.inject_ms / ds.steps : 0.0);
            } else {
                std::printf(" | attn=%.1fms moe=%.1fms head=%.1fms pred=%.1fms",
                            pr.attn_ms / d_tok, pr.moe_ms / d_tok, pr.head_ms / d_tok, pr.pred_ms / d_tok);
            }
            if (cpm.expert_cache_mib() > 0) {
                const double denom = std::max<double>(1.0, static_cast<double>(gen.size()));
                std::printf(" | lru=%.1f%% (pf=%.1f%%, miss=%llu, io=%.1fms/tok, rd=%.0fMB)",
                            hit_pct, pf_pct, static_cast<unsigned long long>(cs.cold_misses),
                            cs.io_wait_ms / denom, cs.bytes_read / 1048576.0);
            }
            std::printf("\n");
            if (r + 1 == repeats) {
                std::printf("[minicpm5] output: %s\n", tok.decode(gen).c_str());
                if (bench_report) {
                    therm.finish();
                    TarkhBenchReportV2 rep;
                    rep.model_path = model_path;
                    rep.format = "GGUF";
                    rep.compute_mode = "cpu";
                    rep.power_mode = opts.power_mode;
                    rep.threads = pool.n_threads();
                    rep.ctx = cpm.config().max_ctx;
                    rep.prompt_tokens = static_cast<int>(prompt_ids.size());
                    rep.decode_tokens = static_cast<int>(gen.size());
                    rep.prefill_tps = prompt_ids.size() / std::max(pp_s, 1e-6);
                    rep.decode_tps = gen.size() / std::max(tg_s, 1e-6);
                    rep.ttft_ms = pp_s * 1000.0;
                    rep.prefill_ms = pp_s * 1000.0;
                    rep.decode_ms = tg_s * 1000.0;
                    rep.spec_mode = cpm_e3.loaded() ? "EAGLE-3" : (dspark.loaded() ? "DSPARK" : "none");
                    if (cpm_e3.loaded()) {
                        rep.spec_acc_pct = e3s.drafted > 0 ? (100.0 * e3s.accepted / e3s.drafted) : 0.0;
                        if (tgt_steps > 0) rep.spec_mean_len = static_cast<double>(gen.size()) / tgt_steps;
                    } else if (dspark.loaded()) {
                        const auto & ds = dspark.stats();
                        rep.spec_acc_pct = ds.total_drafted > 0 ? (100.0 * ds.total_accepted / ds.total_drafted) : 0.0;
                        if (ds.steps > 0) rep.spec_mean_len = 1.0 + static_cast<double>(ds.total_accepted) / ds.steps;
                    }
                    rep.majflt_decode = tg_flt;
                    fill_engine_cache_metrics(rep, cpm);
                    rep.apply_thermal(therm);
                    emit_tarkh_bench_report_v2(rep);
                }
            }
        }
        return 0;
    }

    // Auto-dispatch Nanbeige4.3-3B (`nanbeige`) -> dedicated Looped Transformer + TileQ4_K_4r + 6x GQA FlashAttention engine!
    if (arch_name == "nanbeige") {
        qc::NanbeigeEngine nb(gguf, pool, opts);
        qc::BpeTokenizer tok;
        tok.load(gguf);
        if (codec_sliced || opts.hot_head_tau > 0.0f) nb.init_script_codec(tok, opts.codec_spec);

        if (test_batch_parity) {
            std::vector<int32_t> test_ids = tok.encode(
                "<|im_start|>user\nWrite a Python function to compute Fibonacci.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
            const int N = static_cast<int>(test_ids.size());
            std::vector<std::vector<float>> ref_lg(static_cast<size_t>(N));
            nb.reset_state();
            for (int i = 0; i < N; ++i) {
                nb.step(test_ids[static_cast<size_t>(i)], true);
                ref_lg[static_cast<size_t>(i)] = nb.logits();
            }
            nb.reset_state();
            nb.step_batch(test_ids.data(), N, 0);
            float max_diff_all = 0.0f;
            int top_match = 0;
            for (int i = 0; i < N; ++i) {
                int r_top = static_cast<int>(std::max_element(ref_lg[i].begin(), ref_lg[i].end()) - ref_lg[i].begin());
                int g_top = static_cast<int>(std::max_element(nb.batch_logits()[i].begin(), nb.batch_logits()[i].end()) - nb.batch_logits()[i].begin());
                if (r_top == g_top) ++top_match;
                float md = 0.0f;
                for (size_t j = 0; j < ref_lg[i].size(); ++j) {
                    md = std::max(md, std::fabs(ref_lg[i][j] - nb.batch_logits()[i][j]));
                }
                max_diff_all = std::max(max_diff_all, md);
            }
            std::printf("[nanbeige-parity] %d/%d top-1 match | max_abs_diff=%.6f\n", top_match, N, max_diff_all);
            return (top_match == N && max_diff_all < 1e-2f) ? 0 : 1;
        }
        setup_steer_for(nb, model_path, nb.config().n_embd);

        const double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("quanta_core [nanbeige] loaded %s (%.2f GiB) in %.2fs | threads=%d | L=%dx%d=%d H=%d FF=%d head=%d/%d | skip_loop_norm=%d | ctx=%d k8v4=%d | pack_q4k=%d pack_q6k=%d pack_q40=%d | codec=%s\n",
                    model_path.c_str(), gguf.file_size() / (1024.0 * 1024.0 * 1024.0), load_s,
                    pool.n_threads(), nb.config().n_layer_phys, nb.config().num_loops, nb.config().n_layer,
                    nb.config().n_embd, nb.config().n_ff, nb.config().n_head, nb.config().n_head_kv,
                    nb.config().skip_loop_final_norm ? 1 : 0, nb.config().max_ctx, opts.kv_k8v4 ? 1 : 0,
                    nb.packed_q4k_count(), nb.packed_q6k_count(), nb.packed_q40_count(), opts.codec_spec.c_str());
        std::fflush(stdout);

        qc::Qwen4Dflash2Drafter nb_df2;
        if (!dflash2_path.empty() && spec_k > 0) {
            if (!spec_k_set) spec_k = 5;
            auto td0 = Clock::now();
            const int nb_df2_vocab = df2_vocab_set ? df2_vocab : 0;
            if (nb_df2.load(dflash2_path, nb.tok_embd_tensor(), nb.output_tensor(), pool, nb_df2_vocab,
                            [&nb](int32_t tid, float * dst) { nb.read_tok_embd(tid, dst); })) {
                const bool blk_in = (draft_tap == "block-input" || draft_tap == "block_input" || draft_tap == "block");
                nb.set_df2_taps(nb_df2.tap_layers(), blk_in);
                if (!df2_q4_head && nb.codec_out_q6k()) {
                    nb_df2.set_shared_q6k_head(nb.codec_out_q6k(), nb.codec_out_ids_ptr(), nb.codec_active_n());
                }
                if (nb.codec_active_ptr()) {
                    nb_df2.set_codec_mask(nb.codec_active_ptr(), nb.codec_active_len(), df2_q4_head);
                }
                double td_s = std::chrono::duration<double>(Clock::now() - td0).count();
                std::printf("quanta_core [nanbeige] loaded DFlash2 drafter %s in %.2fs (B=%d, spec_k=%d, conf=%.2f, tap=%s, vocab=%d, head=%s, prepack=%d)\n",
                            dflash2_path.c_str(), td_s, nb_df2.block_size(), spec_k, draft_conf,
                            blk_in ? "block-input" : "output", nb_df2.draft_vocab(),
                            df2_q4_head ? "q4_0-t2" : (nb.codec_out_q6k() ? "shared-q6k-t1" : "raw"),
                            nb_df2.prepacked() ? 1 : 0);
                std::fflush(stdout);
            }
        }

        if (server_mode) {
            if (port <= 0) port = 8080;
            const std::string srv_key = resolve_server_api_key();
            qc::QuantaHttpServer<qc::NanbeigeEngine> srv(
                nb, tok, alias, nb.config().max_ctx, srv_key, slot_save_path, nullptr, &pool,
                spec_k, spec_min_p, nullptr, opts.lookup_max_t,
                nb_df2.loaded() ? &nb_df2 : nullptr, draft_conf, false,
                12, 0.14f, nullptr, nullptr, 3.0f, nullptr,
                opts.cpu_duty_pct, opts.thermal_cap_c, opts.power_mode, kv_tel);
            srv.set_spec_auto(spec_auto_attached);
            srv.set_steer_runtime(&steer_rt);
            srv.set_live_progress(log_progress, log_progress_ms);
            return srv.run(host, port);
        }
        if (cli_mode) {
            auto cc = make_cli_cfg("nanbeige", nb.config().max_ctx, opts.kv_k8v4);
            return qc::run_tarkh_cli<qc::NanbeigeEngine>(
                nb, tok, pool, cc, nullptr, nullptr,
                nb_df2.loaded() ? &nb_df2 : nullptr);
        }

        if (prompt_ids.empty()) {
            std::string full_prompt;
            if (!prompt_text.empty()) {
                if (prompt_text.find("<|im_start|>") != std::string::npos) {
                    full_prompt = prompt_text;
                } else {
                    full_prompt = "<|im_start|>user\n" + prompt_text + "<|im_end|>\n<|im_start|>assistant\n";
                    full_prompt += cli_think ? "<think>\n" : "<think>\n\n</think>\n\n";
                }
            } else {
                full_prompt = "<|im_start|>user\nWrite a concise Python function implementing binary search.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            }
            prompt_ids = tok.encode(full_prompt, true);
        }

        const int32_t eos_id = tok.eos_id();
        const int32_t im_end_id = tok.find_token("<|im_end|>");
        for (int r = 0; r < repeats; ++r) {
            nb.reset_state();
            nb.reset_profile();
            BenchThermalProbe therm;
            therm.begin(bench_report);
            const long f0 = read_majflt();
            auto tp0 = Clock::now();
            nb.step_batch(prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                          static_cast<int>(prompt_ids.size()) - 1);
            auto tp1 = Clock::now();
            therm.sample();
            const long f1 = read_majflt();
            const double pp_s = std::chrono::duration<double>(tp1 - tp0).count();
            if (nb_df2.loaded()) {
                nb_df2.reset();
                nb_df2.update_context(nb.batch_taps().data(), static_cast<int>(prompt_ids.size()), 0);
            }

            nb.reset_profile();
            std::vector<int32_t> gen;
            gen.reserve(static_cast<size_t>(decode_steps));
            int32_t next_id = static_cast<int32_t>(std::max_element(nb.logits().begin(), nb.logits().end()) - nb.logits().begin());
            auto tg0 = Clock::now();

            int l0_drafted = 0, l0_accepted = 0, l0_rounds = 0;
            double df2_draft_ms = 0.0, df2_ctx_ms = 0.0, df2_ver_ms = 0.0;
            qc::PowerGovernor gov(opts.cpu_duty_pct, opts.thermal_cap_c, &pool, -1, opts.power_mode);
            if (nb_df2.loaded()) {
                nb.begin_active();
                int32_t cand[16];
                float df2_ema_acc = static_cast<float>(std::max(1, spec_k));
                SpecGuard nb_gguf_guard {};
                nb_gguf_guard.reset(read_tarkh_spec_guard_enabled());
                while (static_cast<int>(gen.size()) < decode_steps && nb.pos() + nb_df2.block_size() + 2 < nb.config().max_ctx) {
                    if (next_id == eos_id || (im_end_id >= 0 && next_id == im_end_id)) break;
                    gen.push_back(next_id);
                    if (static_cast<int>(gen.size()) >= decode_steps) break;
                    qc::ScopedPowerPace pace(gov);

                    const int base_pos = nb.pos();
                    const int rem = decode_steps - static_cast<int>(gen.size());
                    const int eff_k = (draft_conf > 0.0f && spec_k > 2)
                        ? std::clamp(static_cast<int>(std::ceil(df2_ema_acc)) + 1, 2, spec_k)
                        : spec_k;
                    const int k_try = std::min({nb_df2.max_drafts(), eff_k, std::max(1, rem)});
                    cand[0] = next_id;
                    int n_draft = 0;
                    double rd_draft_ms = 0.0;
                    const bool probe_b1 = !nb_gguf_guard.tripped && nb_gguf_guard.want_b1_probe();
                    if (!nb_gguf_guard.tripped && !probe_b1) {
                        auto tdr0 = Clock::now();
                        n_draft = nb_df2.draft(next_id, base_pos, k_try, cand + 1, nullptr, draft_conf);
                        rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                        df2_draft_ms += rd_draft_ms;
                    }
                    if (n_draft <= 0) {
                        auto tv0 = Clock::now();
                        nb.step(next_id, true);
                        const double tb1_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                        df2_ver_ms += tb1_ms;
                        if (!nb_gguf_guard.tripped) {
                            nb_gguf_guard.observe_b1(tb1_ms);
                            auto tc0 = Clock::now();
                            nb_df2.update_context(nb.batch_taps().data(), 1, base_pos);
                            df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        }
                        ++l0_rounds;
                        next_id = static_cast<int32_t>(std::max_element(nb.logits().begin(), nb.logits().end()) - nb.logits().begin());
                        continue;
                    }
                    const int B = 1 + n_draft;
                    l0_drafted += n_draft;
                    ++l0_rounds;
                    auto tv0 = Clock::now();
                    nb.step_batch(cand, B, 0);
                    const double rd_ver_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                    df2_ver_ms += rd_ver_ms;

                    int n_acc = 0;
                    int32_t bonus = -1;
                    bool stopped = false;
                    for (int k = 0; k < n_draft; ++k) {
                        const auto & lg = nb.batch_logits()[static_cast<size_t>(k)];
                        const int32_t tgt = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
                        if (tgt == cand[k + 1]) {
                            ++n_acc;
                            ++l0_accepted;
                            if (tgt == eos_id || (im_end_id >= 0 && tgt == im_end_id)) {
                                stopped = true;
                                break;
                            }
                            gen.push_back(tgt);
                            if (static_cast<int>(gen.size()) >= decode_steps) {
                                stopped = true;
                                break;
                            }
                        } else {
                            bonus = tgt;
                            break;
                        }
                    }
                    nb.restore_batch_step(n_acc);
                    df2_ema_acc = 0.70f * df2_ema_acc + 0.30f * static_cast<float>(n_acc);
                    if (n_acc == n_draft && n_draft < spec_k) {
                        df2_ema_acc = std::max(df2_ema_acc, static_cast<float>(n_draft) + 1.0f);
                    }
                    if (stopped) break;
                    auto tc0 = Clock::now();
                    nb_df2.update_context(nb.batch_taps().data(), 1 + n_acc, base_pos);
                    const double rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                    df2_ctx_ms += rd_ctx_ms;
                    nb_gguf_guard.observe_spec_round(1 + n_acc, rd_draft_ms + rd_ver_ms + rd_ctx_ms);
                    if (bonus >= 0) {
                        next_id = bonus;
                    } else {
                        const auto & lg = nb.batch_logits()[static_cast<size_t>(n_draft)];
                        next_id = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
                    }
                }
                nb.end_active();
            } else if (loop_spec && nb.config().num_loops >= 2) {
                const int K_d = std::max(1, std::min(6, spec_k));
                const int H = nb.config().n_embd;
                std::vector<float> h0_buf(static_cast<size_t>(K_d + 1) * H);
                std::vector<int32_t> draft_toks(static_cast<size_t>(K_d + 1));
                while (static_cast<int>(gen.size()) < decode_steps && nb.pos() + K_d + 2 < nb.config().max_ctx) {
                    if (next_id == eos_id || (im_end_id >= 0 && next_id == im_end_id)) break;
                    gen.push_back(next_id);
                    if (static_cast<int>(gen.size()) >= decode_steps) break;
                    qc::ScopedPowerPace pace(gov);

                    const int start_p = nb.pos();
                    draft_toks[0] = next_id;
                    for (int k = 0; k < K_d; ++k) {
                        draft_toks[k + 1] = nb.step_loop0_only(draft_toks[k], start_p + k,
                                                               h0_buf.data() + static_cast<size_t>(k) * H, true);
                    }
                    nb.step_loop0_only(draft_toks[K_d], start_p + K_d,
                                       h0_buf.data() + static_cast<size_t>(K_d) * H, false);
                    nb.verify_from_loop1_batch(h0_buf.data(), K_d + 1);
                    l0_drafted += K_d;
                    ++l0_rounds;

                    int32_t bonus = -1;
                    bool stopped = false;
                    for (int k = 0; k < K_d; ++k) {
                        const auto & lg = nb.batch_logits()[static_cast<size_t>(k)];
                        const int32_t tgt = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
                        if (tgt == draft_toks[k + 1]) {
                            ++l0_accepted;
                            if (tgt == eos_id || (im_end_id >= 0 && tgt == im_end_id)) {
                                nb.restore_batch_step(k);
                                stopped = true;
                                break;
                            }
                            gen.push_back(tgt);
                            if (static_cast<int>(gen.size()) >= decode_steps) {
                                nb.restore_batch_step(k + 1);
                                stopped = true;
                                break;
                            }
                        } else {
                            nb.restore_batch_step(k);
                            bonus = tgt;
                            break;
                        }
                    }
                    if (stopped) break;
                    if (bonus >= 0) {
                        next_id = bonus;
                    } else {
                        const auto & lg = nb.batch_logits()[static_cast<size_t>(K_d)];
                        next_id = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
                    }
                }
            } else {
                for (int s = 0; s < decode_steps; ++s) {
                    if (next_id == eos_id || (im_end_id >= 0 && next_id == im_end_id)) break;
                    gen.push_back(next_id);
                    if (s + 1 == decode_steps || nb.pos() >= nb.config().max_ctx - 1) break;
                    qc::ScopedPowerPace pace(gov);
                    nb.step(next_id, true);
                    next_id = static_cast<int32_t>(std::max_element(nb.logits().begin(), nb.logits().end()) - nb.logits().begin());
                }
            }
            auto tg1 = Clock::now();
            const long f2 = read_majflt();
            const double tg_s = std::max(1e-6, std::chrono::duration<double>(tg1 - tg0).count());
            if (r == 0) {
                std::printf("[nanbeige] output: %s\n", tok.decode(gen).c_str());
            }
            std::printf("[nanbeige%s] run %d: pp=%.2f t/s (%zu tok, majflt=%ld) | tg=%.2f t/s (%zu tok, majflt=%ld)",
                        nb_df2.loaded() ? "+DFlash2" : (loop_spec ? "+LoopSpec" : ""),
                        r + 1, prompt_ids.size() / std::max(1e-6, pp_s), prompt_ids.size(), f1 - f0,
                        gen.size() / tg_s, gen.size(), f2 - f1);
            if ((nb_df2.loaded() || loop_spec) && l0_rounds > 0) {
                std::printf(" | acc=%d/%d (%.1f%%) mean_len=%.2f",
                            l0_accepted, l0_drafted, 100.0 * l0_accepted / std::max(1, l0_drafted),
                            static_cast<double>(gen.size()) / l0_rounds);
                if (nb_df2.loaded()) {
                    std::printf(" | draft=%.1fms ctx=%.1fms ver=%.1fms/rd",
                                df2_draft_ms / l0_rounds, df2_ctx_ms / l0_rounds, df2_ver_ms / l0_rounds);
                }
            }
            if (opts.profile_detail && nb.profile().steps > 0) {
                const auto & pr = nb.profile();
                const double inv = 1.0 / pr.steps;
                std::printf("\n  [profile-detail] steps=%d | attn_proj=%.1fms attn_kv=%.1fms ffn=%.1fms lm_head=%.1fms norm=%.1fms (sum=%.1fms/step)",
                            pr.steps, pr.attn_proj_ms * inv, pr.attn_kv_ms * inv, pr.ffn_ms * inv,
                            pr.lm_head_ms * inv, pr.norm_ms * inv,
                            (pr.attn_proj_ms + pr.attn_kv_ms + pr.ffn_ms + pr.lm_head_ms + pr.norm_ms) * inv);
            }
            std::printf("\n");
            if (bench_report && r + 1 == repeats) {
                therm.finish();
                TarkhBenchReportV2 rep;
                rep.model_path = model_path;
                rep.format = "GGUF";
                rep.compute_mode = "cpu";
                rep.power_mode = opts.power_mode;
                rep.threads = pool.n_threads();
                rep.ctx = nb.config().max_ctx;
                rep.prompt_tokens = static_cast<int>(prompt_ids.size());
                rep.decode_tokens = static_cast<int>(gen.size());
                rep.prefill_tps = prompt_ids.size() / std::max(1e-6, pp_s);
                rep.decode_tps = gen.size() / tg_s;
                rep.ttft_ms = pp_s * 1000.0;
                rep.prefill_ms = pp_s * 1000.0;
                rep.decode_ms = tg_s * 1000.0;
                rep.spec_mode = (l0_rounds > 0) ? (nb_df2.loaded() ? "DFLASH-2" : (loop_spec ? "LOOPSPEC" : "none")) : "none";
                rep.spec_acc_pct = (l0_drafted > 0) ? (100.0 * l0_accepted / l0_drafted) : 0.0;
                if (l0_rounds > 0) {
                    rep.spec_mean_len = 1.0 + static_cast<double>(l0_accepted) / static_cast<double>(l0_rounds);
                }
                rep.majflt_decode = f2 - f1;
                fill_engine_cache_metrics(rep, nb);
                rep.apply_thermal(therm);
                emit_tarkh_bench_report_v2(rep);
            }
        }
        return 0;
    }

    // Auto-dispatch Qwen4Exp (Qwen4-35B-A3B / Qwen3.8-Flash-Next) -> dedicated Zero-LUT NEON/i8mm + pread PLE engine!
    if (arch_name == "qwen4exp") {
        qc::Qwen4ExpEngine q4(gguf, pool, opts);
        if (test_tree_parity) {
            // Wave 10: Exhaustive 10-node branching tree parity + non-contiguous KV/DeltaNet/PLE commit parity test!
            // Prefix [785, 3974, 13876], then 10-node tree:
            //   0 (root=39185, p=-1)
            //   ├── 1 (34208, p=0) ── 2 (916, p=1) ── 3 (279, p=2) ── 4 (3177, p=3)
            //   │                  └── 8 (561, p=1) ── 9 (314, p=8)
            //   └── 5 (11, p=0) ── 6 (321, p=5) ── 7 (998, p=6)
            std::vector<int32_t> prefix = {785, 3974, 13876};
            const int B = 10;
            int32_t ttok[B] = {39185, 34208, 916, 279, 3177, 11, 321, 998, 561, 314};
            int tpar[B]     = {   -1,     0,   1,   2,    3,  0,   5,   6,   1,   8};
            // Ground truth: run independent B=1 rollouts along every root-to-node path!
            std::vector<int32_t> ref_top(B, -1);
            std::vector<std::vector<float>> ref_logits(B);
            for (int node = 0; node < B; ++node) {
                std::vector<int> path;
                for (int c = node; c >= 0; c = tpar[c]) path.push_back(c);
                std::reverse(path.begin(), path.end());
                q4.reset_state();
                for (int32_t id : prefix) q4.step(id, false);
                for (size_t k = 0; k < path.size(); ++k) {
                    q4.step(ttok[path[k]], k + 1 == path.size());
                }
                ref_logits[node] = q4.logits();
                ref_top[node] = q4.argmax_logit();
            }
            // Also ground-truth 4 post-commit tokens after accepting NON-CONTIGUOUS branch {0, 5, 6, 7}!
            std::vector<int32_t> post_seq = {5617, 539, 279, 6565};
            std::vector<int32_t> ref_post_top(post_seq.size(), -1);
            q4.reset_state();
            for (int32_t id : prefix) q4.step(id, false);
            for (int nd : {0, 5, 6, 7}) q4.step(ttok[nd], false);
            for (size_t k = 0; k < post_seq.size(); ++k) {
                q4.step(post_seq[k], true);
                ref_post_top[k] = q4.argmax_logit();
            }
            // Now run ONE read-only tree verify pass + commit_spec_verify_path({0,5,6,7}) + 4 follow-up steps!
            q4.reset_state();
            q4.step_batch(prefix.data(), static_cast<int>(prefix.size()), -1);
            q4.begin_spec_verify_tree(B, tpar);
            q4.step_batch(ttok, B, 0);
            bool ok = true;
            for (int node = 0; node < B; ++node) {
                int gtop = q4.argmax_vec(q4.batch_logits()[node]);
                float top_diff = std::fabs(q4.batch_logits()[node][ref_top[node]] - ref_logits[node][ref_top[node]]);
                if (gtop != ref_top[node]) ok = false;
                std::printf("  [tree-node %d p=%d] ref_top=%d got_top=%d top_logit_diff=%.5f %s\n",
                            node, tpar[node], ref_top[node], gtop, top_diff, (gtop == ref_top[node]) ? "OK" : "MISMATCH");
            }
            const int acc_path[4] = {0, 5, 6, 7};
            q4.commit_spec_verify_path(acc_path, 4);
            for (size_t k = 0; k < post_seq.size(); ++k) {
                q4.step(post_seq[k], true);
                int gtop = q4.argmax_logit();
                if (gtop != ref_post_top[k]) ok = false;
                std::printf("  [post-commit +%zu] ref_top=%d got_top=%d %s\n",
                            k + 1, ref_post_top[k], gtop, (gtop == ref_post_top[k]) ? "OK" : "MISMATCH");
            }
            std::printf("QWEN4EXP TREE VERIFY + COMPACT COMMIT PARITY: %s\n", ok ? "PASS (14/14 exact!)" : "FAIL");
            return ok ? 0 : 1;
        }
        if (test_batch_parity) {
            std::vector<int32_t> seq = {785, 3974, 13876, 39185, 34208, 916};
            std::vector<std::vector<float>> ref_logits(seq.size());
            q4.reset_state();
            for (size_t i = 0; i < seq.size(); ++i) {
                q4.step(seq[i], true);
                ref_logits[i] = q4.logits();
            }
            q4.reset_state();
            q4.step_batch(seq.data(), static_cast<int>(seq.size()), 0);
            float max_diff = 0.0f;
            bool all_top1 = true;
            for (size_t i = 0; i < seq.size(); ++i) {
                const auto & got = q4.batch_logits()[i];
                int r_top = q4.argmax_vec(ref_logits[i]);
                int g_top = q4.argmax_vec(got);
                if (r_top != g_top) all_top1 = false;
                float md = 0.0f;
                for (size_t v = 0; v < got.size(); ++v) md = std::max(md, std::fabs(got[v] - ref_logits[i][v]));
                max_diff = std::max(max_diff, md);
                std::printf("  [qwen4exp] pos %zu: ref_top=%d got_top=%d max_abs_diff=%.6f\n", i, r_top, g_top, md);
            }
            std::printf("QWEN4EXP BATCH PARITY %s (max_diff=%.6f)\n", (all_top1 && max_diff < 2e-2f) ? "PASS" : "FAIL", max_diff);
            return all_top1 ? 0 : 1;
        }
        setup_steer_for(q4, model_path, q4.config().n_embd);
        if (prefill_bench > 0) {
            std::vector<int32_t> p(static_cast<size_t>(prefill_bench));
            for (int i = 0; i < prefill_bench; ++i) p[i] = 100 + (i * 137) % 10000;
            for (int r = 0; r < repeats; ++r) {
                q4.reset_state();
                long flt0 = read_majflt();
                auto tp0 = Clock::now();
                q4.step_batch(p.data(), prefill_bench, prefill_bench - 1);
                auto tp1 = Clock::now();
                long flt1 = read_majflt();
                double dt = std::chrono::duration<double>(tp1 - tp0).count();
                std::printf("[qwen4exp] prefill_bench run %d: %d tok in %.2fs = %.2f tok/s (majflt=%ld)\n",
                            r + 1, prefill_bench, dt, prefill_bench / std::max(1e-6, dt), flt1 - flt0);
                std::fflush(stdout);
            }
            return 0;
        }
        if (server_mode) {
            if (port <= 0) port = 8080;
            qc::BpeTokenizer tok;
            tok.load(gguf);
            if (codec_sliced) {
                q4.init_script_codec(tok, opts.codec_spec);
                const auto & ls = q4.latin_stats();
                std::printf("quanta_core [qwen4exp] --codec %s active: %d/%d tok (%.1f%%), cold groups %d/%d (%.1f%%), evicted %.1f MiB unused script pages\n",
                            opts.codec_spec.c_str(), ls.kept_tokens, ls.total_tokens, 100.0 * ls.kept_tokens / std::max(1, ls.total_tokens),
                            ls.kept_cold_groups, ls.total_cold_groups, 100.0 * ls.kept_cold_groups / std::max(1, ls.total_cold_groups),
                            ls.evicted_bytes / 1048576.0);
            }
            if (dflash2_path.empty() && draft_model_path.size() >= 5 &&
                draft_model_path.substr(draft_model_path.size() - 5) == ".pack") {
                dflash2_path = draft_model_path;
                draft_model_path.clear();
            }
            qc::Qwen4Dflash2Drafter srv_df2;
            qc::Qwen4Eagle3Drafter srv_e3;
            qc::Qwen4MtpDrafter srv_mtp;
            qc::Qwen4Vision srv_vision;
            if (!mmproj_path.empty()) {
                auto tv0 = Clock::now();
                srv_vision.load(mmproj_path, image_max_pixels);
                double tv_s = std::chrono::duration<double>(Clock::now() - tv0).count();
                std::printf("quanta_core [qwen4exp] server loaded vision mmproj %s in %.2fs (L=%d, H=%d, patch=%d, merge=%d, proj=%d, max_px=%lld)\n",
                            mmproj_path.c_str(), tv_s,
                            srv_vision.config().n_layer, srv_vision.config().n_embd,
                            srv_vision.config().patch_size, srv_vision.config().spatial_merge_size,
                            srv_vision.config().projection_dim, static_cast<long long>(srv_vision.config().max_pixels));
            }
            if (!eagle3_path.empty() && spec_k > 0) {
                if (!spec_k_set) spec_k = 5;
                if (srv_e3.load(eagle3_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, opts.max_ctx,
                                [&q4](int32_t tid, float * dst) { q4.read_tok_embd(tid, dst); })) {
                    q4.set_df2_taps(srv_e3.tap_layers(), /*block_input=*/false);
                    std::printf("quanta_core [qwen4exp] server loaded EAGLE-3 drafter %s (S=%d, taps=%d, tree=%d, prepack=%d)\n",
                                eagle3_path.c_str(), srv_e3.shortlist_size(), srv_e3.n_taps(), tree_max_nodes, srv_e3.prepacked() ? 1 : 0);
                }
            } else if (!dflash2_path.empty() && spec_k > 0) {
                if (!spec_k_set) spec_k = 7;
                if (srv_df2.load(dflash2_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, df2_vocab,
                                 [&q4](int32_t tid, float * dst) { q4.read_tok_embd(tid, dst); })) {
                    const bool blk_in = (draft_tap == "block-input" || draft_tap == "block_input" || draft_tap == "block");
                    q4.set_df2_taps(srv_df2.tap_layers(), blk_in);
                    std::printf("quanta_core [qwen4exp] server loaded DFlash2 drafter %s (B=%d, spec_k=%d, conf=%.2f, tree=%d/%d, tap=%s, vocab=%d, prepack=%d)\n",
                                dflash2_path.c_str(), srv_df2.block_size(), spec_k, draft_conf, spec_tree ? 1 : 0, tree_max_nodes, blk_in ? "block-input" : "output", srv_df2.draft_vocab(), srv_df2.prepacked() ? 1 : 0);
                }
            } else if (!draft_model_path.empty() && spec_k > 0) {
                if (!spec_min_p_set) spec_min_p = 0.35f;
                srv_mtp.load(draft_model_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, opts.max_ctx,
                             q4.config().rms_eps, q4.config().rope_theta, q4.config().n_rot,
                             opts.mtp_draft_vocab, opts.mtp_k, opts.mtp_hot_vocab_path);
                std::printf("quanta_core [qwen4exp] server loaded native MTP drafter %s (spec_k=%d, min_p=%.2f, q2_sym=%d, vq16=%d, had=%d, k=%d, hot_v=%d, packed=%zu)\n",
                            draft_model_path.c_str(), spec_k, spec_min_p, srv_mtp.q2_sym() ? 1 : 0,
                            srv_mtp.q2_vq16() ? 1 : 0, srv_mtp.has_hadamard() ? 1 : 0, srv_mtp.expert_used_count(),
                            srv_mtp.hot_vocab_size(), srv_mtp.packed_count());
            }
            auto t1 = Clock::now();
            double load_s = std::chrono::duration<double>(t1 - t0).count();
            std::printf("quanta_core [qwen4exp] server loaded %s (%.2f GiB) in %.2fs | threads=%d | E=%d K=%d | ctx=%d | pin=%dM lru=%dM (%d slots) vk_lock=%dM | PLE=%d (%dM) | embd=%dM | codec=%s | had=%u | k8v4=%d | E3=%d | DF2=%d (tree=%d) | MTP=%d | lookup=%d\n",
                        model_path.c_str(), gguf.file_size() / 1073741824.0, load_s,
                        pool.n_threads(), q4.config().n_expert, q4.config().n_expert_used, opts.max_ctx,
                        q4.dense_pinned_mib(), q4.expert_cache_mib(), q4.expert_cache_slots(), q4.vk_locked_mib(),
                        q4.config().has_ple ? 1 : 0, opts.ple_cache_mib, q4.embd_cache_enabled() ? opts.embd_cache_mib : 0,
                        q4.latin_active() ? opts.codec_spec.c_str() : "full", q4.config().hadamard_moe_mask, opts.kv_k8v4 ? 1 : 0,
                        srv_e3.loaded() ? 1 : 0, srv_df2.loaded() ? 1 : 0, spec_tree ? 1 : 0, srv_mtp.loaded() ? 1 : 0, opts.lookup_max_t);
            std::fflush(stdout);
            const std::string srv_key = resolve_server_api_key();
            qc::QuantaHttpServer<qc::Qwen4ExpEngine> server(q4, tok, alias, opts.max_ctx, srv_key,
                                                            slot_save_path, nullptr, &pool,
                                                            spec_k, spec_min_p,
                                                            srv_mtp.loaded() ? &srv_mtp : nullptr,
                                                            opts.lookup_max_t,
                                                            srv_df2.loaded() ? &srv_df2 : nullptr,
                                                            draft_conf, spec_tree, tree_max_nodes, tree_branch_thresh,
                                                            srv_e3.loaded() ? &srv_e3 : nullptr,
                                                            nullptr, 3.0f,
                                                            srv_vision.loaded() ? &srv_vision : nullptr,
                                                            opts.cpu_duty_pct, opts.thermal_cap_c, opts.power_mode, kv_tel);
            server.set_spec_auto(spec_auto_attached);
            server.set_steer_runtime(&steer_rt);
            server.set_live_progress(log_progress, log_progress_ms);
            return server.run(host, port);
        }
        qc::BpeTokenizer cli_tok;
        bool cli_tok_loaded = false;
        auto ensure_cli_tok = [&]() {
            if (!cli_tok_loaded) {
                cli_tok.load(gguf);
                cli_tok_loaded = true;
            }
        };
        if (codec_sliced) {
            ensure_cli_tok();
            q4.init_script_codec(cli_tok, opts.codec_spec);
            const auto & ls = q4.latin_stats();
            std::printf("quanta_core [qwen4exp] --codec %s active: %d/%d tok (%.1f%%), cold groups %d/%d (%.1f%%), evicted %.1f MiB unused script pages\n",
                        opts.codec_spec.c_str(), ls.kept_tokens, ls.total_tokens, 100.0 * ls.kept_tokens / std::max(1, ls.total_tokens),
                        ls.kept_cold_groups, ls.total_cold_groups, 100.0 * ls.kept_cold_groups / std::max(1, ls.total_cold_groups),
                        ls.evicted_bytes / 1048576.0);
        }
        auto t1 = Clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();
        qc::Qwen4Vision cli_vision;
        std::vector<qc::Qwen4EncodedImage> cli_enc;
        std::vector<qc::Qwen4ExpEngine::ImageSpan> cli_mm_spans;
        if (!mmproj_path.empty()) {
            auto tv0 = Clock::now();
            cli_vision.load(mmproj_path, image_max_pixels);
            double tv_s = std::chrono::duration<double>(Clock::now() - tv0).count();
            std::printf("quanta_core [qwen4exp] loaded vision mmproj %s in %.2fs (L=%d, H=%d, patch=%d, merge=%d, proj=%d, max_px=%lld)\n",
                        mmproj_path.c_str(), tv_s,
                        cli_vision.config().n_layer, cli_vision.config().n_embd,
                        cli_vision.config().patch_size, cli_vision.config().spatial_merge_size,
                        cli_vision.config().projection_dim, static_cast<long long>(cli_vision.config().max_pixels));
        }
        if (!image_paths.empty()) {
            if (!cli_vision.loaded()) {
                std::fprintf(stderr, "ERROR: --image specified without --mmproj <path.gguf>\n");
                return 1;
            }
            if (!repeats_set) repeats = 1;
            ensure_cli_tok();
            cli_enc.reserve(image_paths.size());
            for (size_t k = 0; k < image_paths.size(); ++k) {
                auto enc = cli_vision.encode_file(image_paths[k], pool);
                std::printf("quanta_core [qwen4-vision] image %zu/%zu %s: %dx%d -> %dx%d (grid %dx%d = %d tok) encoded in %.1f ms\n",
                            k + 1, image_paths.size(), image_paths[k].c_str(),
                            enc.orig_w, enc.orig_h, enc.resized_w, enc.resized_h,
                            enc.grid_h, enc.grid_w, enc.n_tokens(), enc.encode_ms);
                std::fflush(stdout);
                cli_enc.push_back(std::move(enc));
            }
            int32_t id_image_pad = cli_tok.find_token("<|image_pad|>");
            if (id_image_pad < 0) id_image_pad = q4.config().ple_image_token_id;
            prompt_ids.clear();
            auto append_toks = [&](const std::string & s) {
                auto ids = cli_tok.encode(s, true);
                prompt_ids.insert(prompt_ids.end(), ids.begin(), ids.end());
            };
            append_toks("<|im_start|>user\n");
            for (const auto & enc : cli_enc) {
                append_toks("<|vision_start|>");
                qc::Qwen4ExpEngine::ImageSpan sp;
                sp.start_idx = static_cast<int>(prompt_ids.size());
                sp.grid_t = enc.grid_t;
                sp.grid_h = enc.grid_h;
                sp.grid_w = enc.grid_w;
                sp.embd = enc.embeddings.data();
                cli_mm_spans.push_back(sp);
                prompt_ids.insert(prompt_ids.end(), static_cast<size_t>(enc.n_tokens()), id_image_pad);
                append_toks("<|vision_end|>");
            }
            const std::string uq = prompt_text.empty() ? "Describe this image concisely." : prompt_text;
            append_toks(uq + "<|im_end|>\n<|im_start|>assistant\n<think></think>");
        } else if (prompt_ids.empty()) {
            if (!prompt_text.empty()) {
                ensure_cli_tok();
                const std::string pstr = "<|im_start|>user\n" + prompt_text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
                prompt_ids = cli_tok.encode(pstr, true);
            } else {
                prompt_ids = {785, 3974, 13876};
            }
        }
        if (dflash2_path.empty() && draft_model_path.size() >= 5 &&
            draft_model_path.substr(draft_model_path.size() - 5) == ".pack") {
            dflash2_path = draft_model_path;
            draft_model_path.clear();
        }
        qc::Qwen4Dflash2Drafter df2;
        qc::Qwen4Eagle3Drafter e3;
        qc::Qwen4MtpDrafter mtp;
        if (!eagle3_path.empty() && spec_k > 0) {
            if (!spec_k_set) spec_k = 5;
            auto te_load0 = Clock::now();
            if (e3.load(eagle3_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, opts.max_ctx,
                        [&q4](int32_t tid, float * dst) { q4.read_tok_embd(tid, dst); })) {
                q4.set_df2_taps(e3.tap_layers(), /*block_input=*/false);
                double e3_s = std::chrono::duration<double>(Clock::now() - te_load0).count();
                std::printf("quanta_core [qwen4exp] loaded EAGLE-3 drafter %s in %.2fs (S=%d, taps=%d, tree=%d, prepack=%d)\n",
                            eagle3_path.c_str(), e3_s, e3.shortlist_size(), e3.n_taps(), tree_max_nodes, e3.prepacked() ? 1 : 0);
            }
        } else if (!dflash2_path.empty() && spec_k > 0) {
            if (!spec_k_set) spec_k = 7;
            auto td_load0 = Clock::now();
            if (df2.load(dflash2_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, df2_vocab,
                         [&q4](int32_t tid, float * dst) { q4.read_tok_embd(tid, dst); })) {
                const bool blk_in = (draft_tap == "block-input" || draft_tap == "block_input" || draft_tap == "block");
                q4.set_df2_taps(df2.tap_layers(), blk_in);
                double df2_s = std::chrono::duration<double>(Clock::now() - td_load0).count();
                std::printf("quanta_core [qwen4exp] loaded DFlash2 drafter %s in %.2fs (B=%d, spec_k=%d, conf=%.2f, tap=%s, vocab=%d, prepack=%d)\n",
                            dflash2_path.c_str(), df2_s, df2.block_size(), spec_k, draft_conf,
                            blk_in ? "block-input" : "output", df2.draft_vocab(), df2.prepacked() ? 1 : 0);
            }
        } else if (!draft_model_path.empty() && spec_k > 0) {
            if (!spec_min_p_set) spec_min_p = 0.35f;
            auto tm0 = Clock::now();
            mtp.load(draft_model_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, opts.max_ctx,
                     q4.config().rms_eps, q4.config().rope_theta, q4.config().n_rot,
                     opts.mtp_draft_vocab, opts.mtp_k, opts.mtp_hot_vocab_path);
            double mtp_s = std::chrono::duration<double>(Clock::now() - tm0).count();
            std::printf("quanta_core [qwen4exp] loaded native MTP drafter %s in %.2fs (spec_k=%d, min_p=%.2f, q2_sym=%d, vq16=%d, had=%d, k=%d, hot_v=%d, packed=%zu)\n",
                        draft_model_path.c_str(), mtp_s, spec_k, spec_min_p, mtp.q2_sym() ? 1 : 0,
                        mtp.q2_vq16() ? 1 : 0, mtp.has_hadamard() ? 1 : 0, mtp.expert_used_count(),
                        mtp.hot_vocab_size(), mtp.packed_count());
        }
        if (cli_mode) {
            ensure_cli_tok();
            auto cc = make_cli_cfg("qwen4exp", opts.max_ctx, opts.kv_k8v4);
            return qc::run_tarkh_cli<qc::Qwen4ExpEngine>(
                q4, cli_tok, pool, cc, nullptr,
                mtp.loaded() ? &mtp : nullptr,
                df2.loaded() ? &df2 : nullptr,
                e3.loaded() ? &e3 : nullptr);
        }
        std::printf("quanta_core [qwen4exp] loaded %s (%.2f GiB) in %.2fs | threads=%d | L=%d E=%d K=%d | vq16=%d gemq=%d | ctx=%d | pin=%dM lru=%dM (%d slots) vk_lock=%dM | PLE=%d (%dM) | embd=%dM | codec=%s | had=%u | k8v4=%d qsa_k=%d | lookup=%d | E3=%d | DF2=%d | prepack=%d pack_q4=%d | adreno=%d\n",
                    model_path.c_str(), gguf.file_size() / 1073741824.0, load_s, pool.n_threads(),
                    q4.config().n_layer, q4.config().n_expert, q4.config().n_expert_used,
                    q4.config().q2_vq16 ? 1 : 0, q4.config().gemq_mixed ? 1 : 0, opts.max_ctx,
                    q4.dense_pinned_mib(), q4.expert_cache_mib(), q4.expert_cache_slots(), q4.vk_locked_mib(),
                    q4.config().has_ple ? 1 : 0, opts.ple_cache_mib, q4.embd_cache_enabled() ? opts.embd_cache_mib : 0,
                    q4.latin_active() ? opts.codec_spec.c_str() : "full", q4.config().hadamard_moe_mask,
                    opts.kv_k8v4 ? 1 : 0, opts.kv_sparse_k, opts.lookup_max_t,
                    e3.loaded() ? 1 : 0, df2.loaded() ? 1 : 0, q4.prepacked_q4() ? 1 : 0, q4.packed_q4_count(), q4.adreno_active() ? 1 : 0);
        std::fflush(stdout);
        qc::SuffixDrafterV5 suffix;
        for (int r = 0; r < repeats; ++r) {
            q4.reset_state();
            q4.reset_profile();
            suffix.reset();
            if (df2.loaded()) df2.reset();
            if (e3.loaded()) e3.reset();
            BenchThermalProbe therm;
            therm.begin(bench_report);
            if (mtp.loaded()) mtp.reset();
            long flt0 = read_majflt();
            auto tp0 = Clock::now();
            const int P = static_cast<int>(prompt_ids.size());
            if (!cli_mm_spans.empty()) {
                q4.step_batch_mm(prompt_ids.data(), P, cli_mm_spans, P - 1, mtp.loaded());
            } else {
                q4.step_batch(prompt_ids.data(), P, P - 1, mtp.loaded());
            }
            if (df2.loaded()) {
                df2.update_context(q4.batch_taps().data(), P, 0);
            }
            if (e3.loaded()) {
                e3.commit_accepted(q4.batch_taps().data(), prompt_ids.data(), P);
            }
            auto tp1 = Clock::now();
            therm.sample();
            long flt1 = read_majflt();
            double pp_s = std::chrono::duration<double>(tp1 - tp0).count();
            int32_t next_id = q4.argmax_logit();
            std::vector<int32_t> gen_ids;
            gen_ids.push_back(next_id);
            q4.reset_profile();
            qc::PowerGovernor gov(opts.cpu_duty_pct, opts.thermal_cap_c, &pool, -1, opts.power_mode);
            auto td0 = Clock::now();
            int total_drafted = 0, total_accepted = 0, verify_steps = 0, plain_steps = 0, suffix_rds = 0, df2_rds = 0;
            double df2_draft_ms = 0.0, df2_ctx_ms = 0.0, verify_ms = 0.0;
            const bool use_spec = cli_mm_spans.empty() && (spec_k > 0) && (e3.loaded() || df2.loaded() || mtp.loaded() || opts.lookup_max_t > 0);
            if (use_spec) {
                std::vector<int32_t> hist = prompt_ids;
                std::vector<float> cur_h;
                if (mtp.loaded()) {
                    mtp.register_prompt_tokens(prompt_ids.data(), P);
                    if (P > 1) {
                        std::vector<const float *> phs(static_cast<size_t>(P - 1));
                        for (int i = 0; i + 1 < P; ++i) phs[i] = q4.batch_res_hc()[i].data();
                        mtp.step_batch_sync(prompt_ids.data() + 1, phs.data(), P - 1, 0);
                    }
                    cur_h = q4.batch_res_hc()[P - 1];
                }
                q4.begin_active();
                SpecGuard q4_df2_guard {};
                q4_df2_guard.reset(df2.loaded() && read_tarkh_spec_guard_enabled());
                while (static_cast<int>(gen_ids.size()) < decode_steps) {
                    qc::ScopedPowerPace pace(gov);
                    const int base_pos = q4.pos();
                    const int rem = decode_steps - static_cast<int>(gen_ids.size());
                    int32_t cand[65];
                    cand[0] = next_id;
                    int n_draft = 0;
                    bool used_suffix = false;
                    bool used_tree = false;
                    bool used_df2 = false;
                    bool mtp_pos_synced = false;
                    double rd_draft_ms = 0.0;
                    qc::SpecTree tree {};
                    const uint64_t uma_rep_before = q4.vk_decode_active() ? q4.vk_decode().uma_chunk_replays() : 0ull;
                    const bool df2_probe_b1 = df2.loaded() && !q4_df2_guard.tripped && q4_df2_guard.want_b1_probe();

                    if (!df2_probe_b1 && opts.lookup_max_t > 0 && rem > 1) {
                        const int max_lookup = std::min({63, opts.lookup_max_t, rem - 1});
                        int mlen = 0;
                        const int s_n = suffix.propose(hist, next_id, max_lookup, cand + 1, &mlen, /*min_mlen=*/3);
                        if (s_n > 0 && (!(e3.loaded() || (df2.loaded() && !q4_df2_guard.tripped) || mtp.loaded()) || (mlen >= 4 && s_n >= 4))) {
                            n_draft = s_n;
                            used_suffix = true;
                            ++suffix_rds;
                        }
                    }
                    if (n_draft == 0 && e3.loaded() && rem > 1) {
                        const int k_try = std::min({spec_k, rem - 1, 5});
                        const int max_n = std::min({tree_max_nodes, opts.max_ctx - 3 - base_pos, qc::SpecTree::kMaxNodes});
                        auto tdr0 = Clock::now();
                        n_draft = e3.draft_tree(next_id, k_try, tree, max_n, tree_branch_thresh, 0.10f);
                        df2_draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                        if (n_draft > 0) { used_tree = true; ++df2_rds; }
                    } else if (n_draft == 0 && df2.loaded() && !q4_df2_guard.tripped && !df2_probe_b1 && spec_tree && rem > 1) {
                        const int k_try = std::min({df2.max_drafts(), spec_k, rem - 1});
                        const int max_n = std::min({tree_max_nodes, opts.max_ctx - 3 - base_pos, qc::SpecTree::kMaxNodes});
                        auto tdr0 = Clock::now();
                        n_draft = df2.draft_tree(next_id, base_pos, k_try, tree, draft_conf, tree_branch_thresh, max_n);
                        rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                        df2_draft_ms += rd_draft_ms;
                        if (n_draft > 0) {
                            bool has_br = false;
                            for (int ti = 1; ti < tree.n_nodes; ++ti) {
                                if (tree.parents[ti] != ti - 1) { has_br = true; break; }
                            }
                            if (!has_br) {
                                for (int ti = 1; ti < tree.n_nodes; ++ti) cand[ti] = tree.tokens[ti];
                                used_tree = false;
                            } else {
                                used_tree = true;
                            }
                            used_df2 = true;
                            ++df2_rds;
                        }
                    } else if (n_draft == 0 && df2.loaded() && !q4_df2_guard.tripped && !df2_probe_b1 && rem > 1) {
                        const int k_try = std::min({df2.max_drafts(), spec_k, rem - 1});
                        auto tdr0 = Clock::now();
                        n_draft = df2.draft(next_id, base_pos, k_try, cand + 1, nullptr, draft_conf);
                        rd_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                        df2_draft_ms += rd_draft_ms;
                        if (n_draft > 0) { used_df2 = true; ++df2_rds; }
                    } else if (n_draft == 0 && mtp.loaded() && base_pos > 0) {
                        const int k_try = std::min({64, spec_k, std::max(1, rem - 1)});
                        const float * h_in = cur_h.data();
                        int32_t tok_in = next_id;
                        auto tdr0 = Clock::now();
                        float prefix_p = 1.0f;
                        for (int k = 0; k < k_try; ++k) {
                            float conf = 1.0f;
                            int32_t d = mtp.step(tok_in, h_in, base_pos - 1 + k, true, &conf);
                            if (k == 0) mtp_pos_synced = true;
                            prefix_p *= conf;
                            if (k == 0 && conf < spec_min_p * 0.40f) break;
                            if (k >= 1 && (conf < spec_min_p || prefix_p < spec_min_p * 0.55f)) break;
                            cand[1 + n_draft] = d;
                            ++n_draft;
                            tok_in = d;
                            h_in = mtp.last_res_hc().data();
                        }
                        df2_draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                    }

                    if (n_draft == 0) {
                        if (mtp.loaded() && base_pos > 0) {
                            if (mtp_pos_synced) {
                                mtp.truncate_kv(base_pos);
                            } else {
                                mtp.truncate_kv(base_pos - 1);
                                mtp.step(next_id, cur_h.data(), base_pos - 1, false);
                            }
                        }
                        auto tb1_0 = Clock::now();
                        q4.step(next_id, true);
                        const double tb1_ms = std::chrono::duration<double, std::milli>(Clock::now() - tb1_0).count();
                        const bool uma_cold_b1 = q4.vk_decode_active() && (q4.vk_decode().uma_chunk_replays() > uma_rep_before);
                        if (df2.loaded() && !q4_df2_guard.tripped) {
                            if (!uma_cold_b1) q4_df2_guard.observe_b1(tb1_ms);
                            auto tc0 = Clock::now();
                            df2.update_context(q4.last_tap().data(), 1, base_pos);
                            df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        }
                        if (e3.loaded()) {
                            auto tc0 = Clock::now();
                            e3.commit_accepted(q4.last_tap().data(), &next_id, 1);
                            df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        }
                        plain_steps += 1;
                        hist.push_back(next_id);
                        if (mtp.loaded()) cur_h = q4.last_res_hc();
                        next_id = q4.argmax_logit();
                        gen_ids.push_back(next_id);
                        continue;
                    }

                    if (used_tree) {
                        const int B = tree.n_nodes;
                        total_drafted += n_draft;
                        auto tv0 = Clock::now();
                        q4.begin_spec_verify_tree(B, tree.parents);
                        q4.step_batch(tree.tokens, B, 0);
                        double rd_ver_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                        verify_ms += rd_ver_ms;
                        hist.push_back(next_id);
                        verify_steps += 1;

                        int acc_nodes[qc::SpecTree::kMaxNodes];
                        int n_acc_path = 0;
                        acc_nodes[n_acc_path++] = 0;
                        int cur = 0;
                        int32_t bonus = -1;
                        while (true) {
                            const int32_t pred = q4.argmax_vec(q4.batch_logits()[cur]);
                            int matched = -1;
                            for (int ch = cur + 1; ch < B; ++ch) {
                                if (tree.parents[ch] == cur && tree.tokens[ch] == pred) { matched = ch; break; }
                            }
                            if (matched >= 0) {
                                acc_nodes[n_acc_path++] = matched;
                                total_accepted += 1;
                                hist.push_back(pred);
                                if (static_cast<int>(gen_ids.size()) < decode_steps) gen_ids.push_back(pred);
                                cur = matched;
                                if (static_cast<int>(gen_ids.size()) >= decode_steps) break;
                            } else {
                                bonus = pred;
                                break;
                            }
                        }
                        if (bonus >= 0 && static_cast<int>(gen_ids.size()) < decode_steps) gen_ids.push_back(bonus);
                        auto tc_v = Clock::now();
                        q4.commit_spec_verify_path(acc_nodes, n_acc_path);
                        const double rd_cv_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc_v).count();
                        verify_ms += rd_cv_ms;
                        rd_ver_ms += rd_cv_ms;
                        double rd_ctx_ms = 0.0;
                        if ((df2.loaded() && !q4_df2_guard.tripped) || e3.loaded()) {
                            auto tc0 = Clock::now();
                            const size_t tdim = static_cast<size_t>(q4.df2_n_taps()) * q4.config().n_embd;
                            std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                            int32_t gtoks[qc::SpecTree::kMaxNodes];
                            for (int k = 0; k < n_acc_path; ++k) {
                                gtoks[k] = tree.tokens[acc_nodes[k]];
                                std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                            q4.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                            tdim * sizeof(float));
                            }
                            if (df2.loaded() && !q4_df2_guard.tripped) df2.update_context(gtaps.data(), n_acc_path, base_pos);
                            if (e3.loaded())  e3.commit_accepted(gtaps.data(), gtoks, n_acc_path);
                            rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                            df2_ctx_ms += rd_ctx_ms;
                        }
                        const bool uma_cold_tr = q4.vk_decode_active() && (q4.vk_decode().uma_chunk_replays() > uma_rep_before);
                        if (used_df2) q4_df2_guard.observe_spec_round(n_acc_path, rd_draft_ms + rd_ver_ms + rd_ctx_ms, uma_cold_tr);
                        suffix.note_accept(0);
                        next_id = (bonus >= 0) ? bonus : q4.argmax_vec(q4.batch_logits()[cur]);
                        continue;
                    }

                    const int B = 1 + n_draft;
                    total_drafted += n_draft;
                    auto tv0 = Clock::now();
                    q4.begin_spec_verify(B);
                    q4.step_batch(cand, B, 0);
                    double rd_ver_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                    verify_ms += rd_ver_ms;
                    hist.push_back(next_id);
                    verify_steps += 1;

                    int n_acc = 0;
                    int32_t bonus = -1;
                    for (int j = 0; j < n_draft; ++j) {
                        int32_t pred = q4.argmax_vec(q4.batch_logits()[j]);
                        if (pred == cand[j + 1]) {
                            n_acc += 1;
                            total_accepted += 1;
                            hist.push_back(pred);
                            if (static_cast<int>(gen_ids.size()) < decode_steps) gen_ids.push_back(pred);
                        } else {
                            bonus = pred;
                            break;
                        }
                    }
                    if (bonus < 0) {
                        bonus = q4.argmax_vec(q4.batch_logits()[n_draft]);
                    }
                    if (static_cast<int>(gen_ids.size()) < decode_steps) gen_ids.push_back(bonus);
                    auto tc_v = Clock::now();
                    q4.commit_spec_verify(1 + n_acc);
                    const double rd_cv_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc_v).count();
                    verify_ms += rd_cv_ms;
                    rd_ver_ms += rd_cv_ms;
                    double rd_ctx_ms = 0.0;
                    if (df2.loaded() && !q4_df2_guard.tripped) {
                        auto tc0 = Clock::now();
                        df2.update_context(q4.batch_taps().data(), 1 + n_acc, base_pos);
                        rd_ctx_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        df2_ctx_ms += rd_ctx_ms;
                    }
                    const bool uma_cold_rd = q4.vk_decode_active() && (q4.vk_decode().uma_chunk_replays() > uma_rep_before);
                    if (used_df2) q4_df2_guard.observe_spec_round(1 + n_acc, rd_draft_ms + rd_ver_ms + rd_ctx_ms, uma_cold_rd);
                    if (e3.loaded()) {
                        auto tc0 = Clock::now();
                        e3.commit_accepted(q4.batch_taps().data(), cand, 1 + n_acc);
                        df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                    }
                    suffix.note_accept(used_suffix ? n_acc : 0);
                    if (mtp.loaded() && base_pos > 0) {
                        auto tc0 = Clock::now();
                        if (used_suffix) {
                            mtp.truncate_kv(base_pos - 1);
                            int32_t sync_toks[65];
                            const float * sync_hs[65];
                            sync_toks[0] = cand[0];
                            sync_hs[0] = cur_h.data();
                            for (int j = 0; j < n_acc; ++j) {
                                sync_toks[1 + j] = cand[j + 1];
                                sync_hs[1 + j] = q4.batch_res_hc()[j].data();
                            }
                            mtp.step_batch_sync(sync_toks, sync_hs, 1 + n_acc, base_pos - 1);
                        } else {
                            mtp.truncate_kv(base_pos);
                            if (n_acc > 0) {
                                const float * sync_hs[65];
                                for (int j = 0; j < n_acc; ++j) sync_hs[j] = q4.batch_res_hc()[j].data();
                                mtp.step_batch_sync(cand + 1, sync_hs, n_acc, base_pos);
                            }
                        }
                        df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        cur_h = q4.batch_res_hc()[n_acc];
                    }
                    next_id = bonus;
                }
                q4.end_active();
            } else {
                const int32_t cli_im_end = cli_tok_loaded ? cli_tok.find_token("<|im_end|>") : -1;
                const int32_t cli_eos = cli_tok_loaded ? cli_tok.eos_id() : -1;
                for (int s = 1; s < decode_steps; ++s) {
                    if (!cli_mm_spans.empty() && (next_id == cli_im_end || next_id == cli_eos)) break;
                    qc::ScopedPowerPace pace(gov);
                    q4.step(next_id, true);
                    next_id = q4.argmax_logit();
                    if (!cli_mm_spans.empty() && (next_id == cli_im_end || next_id == cli_eos)) break;
                    gen_ids.push_back(next_id);
                }
            }
            auto td1 = Clock::now();
            long flt2 = read_majflt();
            double tg_s = std::chrono::duration<double>(td1 - td0).count();
            if (r == 0) {
                if (cli_tok_loaded) {
                    std::printf("[qwen4exp] output: %s\n", cli_tok.decode(gen_ids).c_str());
                } else {
                    std::printf("[qwen4exp] gen_ids:");
                    for (auto id : gen_ids) std::printf(" %d", id);
                    std::printf("\n");
                }
            }
            const int gen_steps = std::max(1, static_cast<int>(gen_ids.size()) - 1);
            const auto & pr = q4.profile();
            const double inv_n = pr.tokens > 0 ? (1.0 / pr.tokens) : 1.0;
            if (verify_steps > 0) {
                const char * tag = e3.loaded() ? (suffix_rds > 0 ? "E3+SUF" : "E3")
                                 : (df2.loaded() ? (suffix_rds > 0 ? "DF2+SUF" : "DF2")
                                 : (mtp.loaded() ? (suffix_rds > 0 ? "MTP+SUF" : "MTP") : "SUF"));
                std::printf("[qwen4exp+%s] run %d: pp=%.2f t/s (%zu tok, majflt=%ld) | tg=%.2f t/s (%d tok, majflt=%ld) | acc=%d/%d (%.1f%%) | mean_len=%.2f | suf=%d df2=%d (draft=%.1fms ctx=%.1fms ver=%.1fms/rd)",
                            tag, r + 1, prompt_ids.size() / std::max(1e-6, pp_s), prompt_ids.size(), flt1 - flt0,
                            gen_steps / std::max(1e-6, tg_s), gen_steps, flt2 - flt1,
                            total_accepted, total_drafted, 100.0 * total_accepted / std::max(1, total_drafted),
                            static_cast<double>(gen_steps) / std::max(1, verify_steps + plain_steps),
                            suffix_rds, df2_rds,
                            df2_rds > 0 ? df2_draft_ms / df2_rds : (verify_steps > 0 ? df2_draft_ms / verify_steps : 0.0),
                            verify_steps > 0 ? df2_ctx_ms / verify_steps : 0.0,
                            verify_steps > 0 ? verify_ms / verify_steps : 0.0);
                if (opts.profile_detail && pr.b_rounds > 0) {
                    const double inv_r = 1.0 / pr.b_rounds;
                    const double sum_b = pr.b_ple_ms + pr.b_hc_ms + pr.b_dn_proj_ms + pr.b_dn_state_ms +
                                         pr.b_fa_proj_ms + pr.b_fa_attn_ms + pr.b_moe_router_ms +
                                         pr.b_moe_routed_ms + pr.b_moe_shexp_ms + pr.b_head_ms;
                    std::printf("\n  [profile-detail] rounds=%d | sum=%.1fms/rd | uniq_exps=%.1f/layer (avg_tok/exp=%.2f)\n"
                                "    ple=%.1fms  hc=%.1fms  dn_proj=%.1fms  dn_state=%.1fms  fa_proj=%.1fms  fa_attn=%.1fms\n"
                                "    moe_rtr=%.1fms  moe_exp=%.1fms  moe_sh=%.1fms  lm_head=%.1fms  (hot=%lld cold=%lld)",
                                pr.b_rounds, sum_b * inv_r,
                                static_cast<double>(pr.b_unique_exps) / std::max(1, pr.b_rounds * q4.config().n_layer),
                                static_cast<double>(pr.b_tot_exp_toks) / std::max<int64_t>(1, pr.b_unique_exps),
                                pr.b_ple_ms * inv_r, pr.b_hc_ms * inv_r, pr.b_dn_proj_ms * inv_r, pr.b_dn_state_ms * inv_r,
                                pr.b_fa_proj_ms * inv_r, pr.b_fa_attn_ms * inv_r, pr.b_moe_router_ms * inv_r,
                                pr.b_moe_routed_ms * inv_r, pr.b_moe_shexp_ms * inv_r, pr.b_head_ms * inv_r,
                                static_cast<long long>(pr.lm_head_hot_hits), static_cast<long long>(pr.lm_head_cold_fallbacks));
                }
            } else {
                std::printf("[qwen4exp] run %d: pp=%.2f t/s (%zu tok, majflt=%ld) | tg=%.2f t/s (%d tok, majflt=%ld) | attn=%.1fms moe=%.1fms ctrl=%.1fms head=%.1fms",
                            r + 1, prompt_ids.size() / std::max(1e-6, pp_s), prompt_ids.size(), flt1 - flt0,
                            gen_steps / std::max(1e-6, tg_s), gen_steps, flt2 - flt1,
                            pr.attn_core_ms * inv_n, pr.moe_gate_up_ms * inv_n, pr.ctrl_ms * inv_n, pr.lm_head_ms * inv_n);
            }
            if (q4.expert_cache_enabled()) {
                const auto & cs = q4.expert_cache_stats();
                const double hit_pct = cs.total_reqs ? (100.0 * static_cast<double>(cs.cache_hits + cs.prefetch_hits) / static_cast<double>(cs.total_reqs)) : 100.0;
                const double pf_pct  = cs.total_reqs ? (100.0 * static_cast<double>(cs.prefetch_hits) / static_cast<double>(cs.total_reqs)) : 0.0;
                std::printf(" | lru=%.1f%% (pf=%.1f%%, miss=%llu, io=%.1fms/tok, rd=%.0fMB)",
                            hit_pct, pf_pct, static_cast<unsigned long long>(cs.cold_misses),
                            cs.io_wait_ms / std::max(1, gen_steps), cs.bytes_read / 1048576.0);
            }
            std::printf("\n");
            std::fflush(stdout);
            if (bench_report && r + 1 == repeats) {
                therm.finish();
                TarkhBenchReportV2 rep;
                rep.model_path = model_path;
                rep.format = "GGUF";
                rep.compute_mode = q4.adreno_active() ? "hybrid" : "cpu";
                rep.power_mode = opts.power_mode;
                rep.threads = pool.n_threads();
                rep.ctx = opts.max_ctx;
                rep.prompt_tokens = static_cast<int>(prompt_ids.size());
                rep.decode_tokens = gen_steps;
                rep.prefill_tps = prompt_ids.size() / std::max(1e-6, pp_s);
                rep.decode_tps = gen_steps / std::max(1e-6, tg_s);
                rep.ttft_ms = pp_s * 1000.0;
                rep.prefill_ms = pp_s * 1000.0;
                rep.decode_ms = tg_s * 1000.0;
                rep.spec_mode = (verify_steps > 0)
                    ? (e3.loaded() ? "EAGLE-3" : (df2.loaded() ? "DFLASH-2" : (mtp.loaded() ? "MTP" : "SUFFIX")))
                    : "none";
                rep.spec_acc_pct = (total_drafted > 0) ? (100.0 * total_accepted / total_drafted) : 0.0;
                if (verify_steps > 0) {
                    rep.spec_mean_len = static_cast<double>(std::max(1, gen_steps)) / std::max(1, verify_steps + plain_steps);
                }
                rep.majflt_decode = flt2 - flt1;
                fill_engine_cache_metrics(rep, q4);
                rep.apply_thermal(therm);
                emit_tarkh_bench_report_v2(rep);
            }
        }
        return 0;
    }

    qc::Inkling2Engine engine(gguf, pool, opts);

    if (!selfspec_lora_path.empty()) {
        if (engine.load_selfspec_lora(selfspec_lora_path, selfspec_draft_k)) {
            std::printf("quanta_core loaded Inkling-2 SelfSpec 1-pass LoRA %s (%.2f MiB, r=%u, scale=%.1f, tau=%.2f, draft_k=%d)\n",
                        selfspec_lora_path.c_str(), engine.selfspec_lora().bytes() / 1048576.0,
                        engine.selfspec_lora().header().rank, engine.selfspec_lora().header().scale,
                        selfspec_tau, selfspec_draft_k);
        } else {
            std::fprintf(stderr, "WARN: failed to load selfspec LoRA %s\n", selfspec_lora_path.c_str());
        }
    }

    qc::Eagle3Drafter eagle;
    if (!draft_model_path.empty()) {
        if (eagle.load(draft_model_path, gguf, pool, opts.max_ctx)) {
            std::printf("quanta_core loaded EAGLE-3 draft head %s (shortlist=%d)\n",
                        draft_model_path.c_str(), eagle.shortlist_size());
            if (opts.hot_head_tau > 0.0f && hot_head_path.empty()) {
                if (engine.set_hot_head(eagle.shortlist())) {
                    std::printf("quanta_core enabled Two-Stage Hot-%d lm_head (tau=%.2f)\n",
                                eagle.shortlist_size(), opts.hot_head_tau);
                }
            }
        } else {
            std::fprintf(stderr, "WARN: failed to load draft model %s, falling back to Prompt Lookup\n",
                         draft_model_path.c_str());
        }
    }
    if (!hot_head_path.empty()) {
        std::vector<int32_t> sl;
        if (qc::Eagle3Drafter::load_shortlist_only(hot_head_path, sl)) {
            if (opts.hot_head_tau <= 0.0f) opts.hot_head_tau = 0.5f;
            if (engine.set_hot_head(sl, opts.hot_head_tau)) {
                std::printf("quanta_core enabled Two-Stage Hot-%zu lm_head from %s (tau=%.2f)\n",
                            sl.size(), hot_head_path.c_str(), opts.hot_head_tau);
            }
        } else {
            std::fprintf(stderr, "WARN: failed to load hot-head shortlist from %s\n", hot_head_path.c_str());
        }
    }

    if (test_batch_parity) {
        std::vector<int32_t> seq = {200028, 200000, 200004, 1500, 2500, 3500};
        std::vector<std::vector<float>> ref_logits(seq.size());
        engine.reset_state();
        for (size_t i = 0; i < seq.size(); ++i) {
            engine.step(seq[i], true);
            ref_logits[i] = engine.logits();
        }
        engine.reset_state();
        engine.step_batch(seq.data(), static_cast<int>(seq.size()), 0);
        float max_diff = 0.0f;
        bool all_top1 = true;
        for (size_t i = 0; i < seq.size(); ++i) {
            const auto & got = engine.batch_logits()[i];
            int r_top = engine.argmax_vec(ref_logits[i]);
            int g_top = engine.argmax_vec(got);
            if (r_top != g_top) all_top1 = false;
            float md = 0.0f;
            for (size_t v = 0; v < got.size(); ++v) md = std::max(md, std::fabs(got[v] - ref_logits[i][v]));
            max_diff = std::max(max_diff, md);
            std::printf("  pos %zu: ref_top=%d got_top=%d max_abs_diff=%.6f\n", i, r_top, g_top, md);
        }
        std::printf("BATCH PARITY %s (max_diff=%.6f)\n", (all_top1 && max_diff < 1e-3f) ? "PASS" : "FAIL", max_diff);
        return (all_top1 && max_diff < 1e-3f) ? 0 : 1;
    }

    if (!ctx_probes.empty()) {
        std::printf("CTX_PROBE_CSV: ctx,mode,prefill_tps,decode_tps,total_ms,attn_ms,moe_ms,k_avg,kv_ram_mib,kv_spill_mib,mem_avail_mib,majflt\n");
        std::fflush(stdout);
        std::vector<int32_t> chunk(64);
        for (int i = 0; i < 64; ++i) chunk[i] = 100 + (i * 137) % 10000;
        std::string mode_str = opts.use_adreno_prefill ? "hybrid" : "cpu";
        if (opts.kv_cold_q4) mode_str += "+q4kv";
        if (opts.attn_quest_budget > 0) mode_str += "+quest" + std::to_string(opts.attn_quest_budget);
        if (opts.moe_drop_thresh > 0.0f) mode_str += "+moedrop";
        if (opts.loop_k_decay) mode_str += "+kdecay";
        for (int target_ctx : ctx_probes) {
            if (target_ctx > opts.max_ctx || target_ctx < 128) continue;
            const int seed_pos = target_ctx - 80;
            engine.seed_synthetic_context(seed_pos);

            double pp_tps = 0.0;
            int32_t tok = 200028;
            if (!ctx_probe_warm) {
                auto tp0 = Clock::now();
                engine.step_batch(chunk.data(), 64, 63);
                auto tp1 = Clock::now();
                double pp_s = std::chrono::duration<double>(tp1 - tp0).count();
                pp_tps = 64.0 / std::max(1e-6, pp_s);
                tok = engine.argmax_logit();
                for (int w = 0; w < 2; ++w) {
                    engine.step(tok, true);
                    tok = engine.argmax_logit();
                }
            } else {
                // Warm-RAM decode probe at depth target_ctx: run clean prompt + warmup steps so working set is RAM-resident!
                const int32_t warm_p[3] = {200028, 200000, 200004};
                for (int i = 0; i < 3; ++i) engine.step(warm_p[i], i == 2);
                tok = engine.argmax_logit();
                for (int w = 0; w < 24; ++w) {
                    engine.step(tok, true);
                    tok = engine.argmax_logit();
                }
            }
            engine.reset_profile();
            long flt0 = read_majflt();
            auto td0 = Clock::now();
            const int kDec = ctx_probe_warm ? 20 : 10;
            for (int s = 0; s < kDec; ++s) {
                engine.step(tok, true);
                tok = engine.argmax_logit();
            }
            auto td1 = Clock::now();
            long flt1 = read_majflt();
            double tg_s = std::chrono::duration<double>(td1 - td0).count();
            double tg_tps = kDec / std::max(1e-6, tg_s);
            double total_ms = (tg_s * 1000.0) / kDec;
            const auto & pr = engine.profile();
            const double inv_n = 1.0 / std::max(1, pr.tokens);
            double attn_ms = pr.attn_core_ms * inv_n;
            double moe_ms = (pr.moe_gate_up_ms + pr.moe_down_ms) * inv_n;
            double k_avg = pr.experts_total > 0 ? (double(pr.experts_used) / (pr.tokens * engine.config().n_layer)) : engine.config().n_expert_used;
            double kv_ram = engine.kv_store().ram_bytes() / 1048576.0;
            double kv_spill = engine.kv_store().spill_bytes() / 1048576.0;
            uint64_t mem_tot = 0, mem_avail = 0;
            qc::read_meminfo_mib(mem_tot, mem_avail);
            std::printf("CTX_PROBE_ROW: %d,%s,%.2f,%.2f,%.1f,%.1f,%.1f,%.2f,%.1f,%.1f,%llu,%ld\n",
                        target_ctx, mode_str.c_str(), pp_tps, tg_tps, total_ms, attn_ms, moe_ms, k_avg,
                        kv_ram, kv_spill, static_cast<unsigned long long>(mem_avail), flt1 - flt0);
            std::fflush(stdout);
        }
        return 0;
    }

    if (prefill_bench > 0) {
        std::vector<int32_t> p(static_cast<size_t>(prefill_bench));
        for (int i = 0; i < prefill_bench; ++i) p[i] = 100 + (i * 137) % 10000;
        for (int r = 0; r < repeats; ++r) {
            engine.reset_state();
            long flt0 = read_majflt();
            auto tp0 = Clock::now();
            engine.step_batch(p.data(), prefill_bench, prefill_bench - 1);
            auto tp1 = Clock::now();
            long flt1 = read_majflt();
            double dt = std::chrono::duration<double>(tp1 - tp0).count();
            std::printf("prefill_bench run %d: %d tok in %.2fs = %.2f tok/s (majflt=%ld, kv_ram=%.1fMiB, kv_spill=%.1fMiB)\n",
                        r + 1, prefill_bench, dt, prefill_bench / dt, flt1 - flt0,
                        engine.kv_store().ram_bytes() / 1048576.0,
                        engine.kv_store().spill_bytes() / 1048576.0);
            std::fflush(stdout);
        }
        return 0;
    }

    if (spec_bench > 0) {
        if (prompt_ids.empty()) prompt_ids = {200028, 200000, 200004};
        if (spec_ctx > 128 && spec_ctx <= opts.max_ctx) {
            engine.seed_synthetic_context(spec_ctx - 80);
            eagle.reset();
        } else {
            engine.reset_state();
            eagle.reset();
        }
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            engine.step(prompt_ids[i], i + 1 == prompt_ids.size());
        }
        int32_t next_id = engine.argmax_logit();
        std::vector<float> cur_hidden = engine.last_hidden();
        // Warmup 16 tokens so weights stay RAM-resident
        for (int w = 0; w < 16; ++w) {
            if (eagle.loaded()) eagle.feed_kv(cur_hidden.data(), next_id, pool);
            engine.step(next_id, true);
            cur_hidden = engine.last_hidden();
            next_id = engine.argmax_logit();
        }
        int predicted = 0, drafted_tot = 0, accepted_tot = 0, n_verify = 0, n_single = 0;
        double draft_ms = 0.0, verify_ms = 0.0, feed_ms = 0.0;
        long flt0 = read_majflt();
        auto t_start = Clock::now();
        while (predicted < spec_bench && engine.pos() < opts.max_ctx - 4) {
            ++predicted;
            if (predicted >= spec_bench) break;
            int32_t draft[6];
            int max_d = std::min(spec_k, spec_bench - predicted);
            int n_draft = 0;
            if (max_d > 0 && spec_k > 0 && eagle.loaded()) {
                auto td0 = Clock::now();
                n_draft = eagle.propose(cur_hidden.data(), next_id, max_d, draft, pool, spec_min_p);
                draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
            }
            if (n_draft <= 0) {
                ++n_single;
                auto tv0 = Clock::now();
                engine.step(next_id, true);
                verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                cur_hidden = engine.last_hidden();
                next_id = engine.argmax_logit();
                continue;
            }
            int32_t verify[7];
            verify[0] = next_id;
            for (int j = 0; j < n_draft; ++j) verify[j + 1] = draft[j];
            ++n_verify;
            drafted_tot += n_draft;
            auto tv0 = Clock::now();
            engine.step_batch(verify, n_draft + 1, 0);
            verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
            int32_t bonus = -1;
            for (int j = 0; j < n_draft; ++j) {
                int32_t target_tok = engine.argmax_vec(engine.batch_logits()[j]);
                if (target_tok == draft[j]) {
                    ++accepted_tot;
                    ++predicted;
                    if (eagle.loaded()) {
                        auto tf0 = Clock::now();
                        eagle.feed_kv(engine.batch_hidden()[j].data(), draft[j], pool);
                        feed_ms += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                    }
                    if (predicted >= spec_bench) { engine.restore_batch_step(j + 1); bonus = -2; break; }
                } else {
                    engine.restore_batch_step(j);
                    cur_hidden = engine.batch_hidden()[j];
                    bonus = target_tok;
                    break;
                }
            }
            if (bonus == -2) break;
            if (bonus >= 0) next_id = bonus;
            else {
                cur_hidden = engine.batch_hidden()[n_draft];
                next_id = engine.argmax_vec(engine.batch_logits()[n_draft]);
            }
        }
        double total_s = std::chrono::duration<double>(Clock::now() - t_start).count();
        long flt1 = read_majflt();
        std::printf("SPEC_BENCH: ctx=%d | tok=%d in %.2fs = %.2f tok/s | spec=%d/%d (%.1f%%) | n_verify=%d n_single=%d | draft=%.1fms verify=%.1fms feed=%.1fms (%.1fms/step) | majflt=%ld\n",
                    spec_ctx > 0 ? spec_ctx : engine.pos(), predicted, total_s, predicted / std::max(1e-6, total_s),
                    accepted_tot, drafted_tot, drafted_tot > 0 ? 100.0 * accepted_tot / drafted_tot : 0.0,
                    n_verify, n_single, draft_ms, verify_ms, feed_ms,
                    (draft_ms + verify_ms + feed_ms) / std::max(1, n_verify + n_single), flt1 - flt0);
        return 0;
    }
    setup_steer_for(engine, model_path, engine.config().n_embd);

    if (server_mode) {
        if (port <= 0) port = 8080;
        qc::BpeTokenizer tok;
        tok.load(gguf);
        auto t1 = Clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();
        std::printf("quanta_core server loaded %s (%.2f GiB) in %.2fs | threads=%d | K=%d | ctx=%d | spec_k=%d | lookup=%d | selfspec=%d (tau=%.2f, dk=%d) | eagle=%d\n",
                    model_path.c_str(), gguf.file_size() / 1073741824.0, load_s,
                    pool.n_threads(), engine.config().n_expert_used, opts.max_ctx, spec_k, opts.lookup_max_t,
                    engine.selfspec_loaded() ? 1 : 0, selfspec_tau, selfspec_draft_k, eagle.loaded() ? 1 : 0);
        std::fflush(stdout);
        const std::string srv_key = resolve_server_api_key();
        qc::QuantaHttpServer server(engine, tok, alias, opts.max_ctx, srv_key,
                                    slot_save_path, eagle.loaded() ? &eagle : nullptr, &pool, spec_k, spec_min_p,
                                    nullptr, opts.lookup_max_t, nullptr, draft_conf, false, 12, 0.14f, nullptr, nullptr,
                                    selfspec_tau, nullptr,
                                    opts.cpu_duty_pct, opts.thermal_cap_c, opts.power_mode, kv_tel);
        server.set_spec_auto(spec_auto_attached);
        server.set_steer_runtime(&steer_rt);
        server.set_live_progress(log_progress, log_progress_ms);
        return server.run(host, port);
    }

    if (cli_mode) {
        qc::BpeTokenizer tok;
        tok.load(gguf);
        auto cc = make_cli_cfg(arch_name, opts.max_ctx, opts.kv_k8v4);
        return qc::run_tarkh_cli<qc::Inkling2Engine>(
            engine, tok, pool, cc, eagle.loaded() ? &eagle : nullptr);
    }

    auto t1 = Clock::now();
    double load_s = std::chrono::duration<double>(t1 - t0).count();

    qc::BpeTokenizer ink_tok;
    bool ink_tok_loaded = false;
    if (prompt_ids.empty()) {
        if (!prompt_text.empty()) {
            ink_tok.load(gguf);
            ink_tok_loaded = true;
            prompt_ids = ink_tok.encode(prompt_text, true);
        } else {
            prompt_ids = {200028, 200000, 200004};
        }
    }

    std::printf("quanta_core v1.4 loaded %s (%.2f GiB) in %.2fs | threads=%d cpus=[",
                model_path.c_str(), gguf.file_size() / 1073741824.0, load_s, pool.n_threads());
    for (size_t i = 0; i < pool.cpus().size(); ++i) {
        std::printf("%s%d", i ? "," : "", pool.cpus()[i]);
    }
    std::printf("] | K=%d | vq16=%d had=%u | ctx=%d | pack=%d/%d | contig_dn=%d\n",
                engine.config().n_expert_used, engine.config().q2_vq16 ? 1 : 0, engine.config().had_moe_mask,
                opts.max_ctx, opts.pack_dense ? 1 : 0, opts.pack_lm_head ? 1 : 0, opts.contig_moe_down ? 1 : 0);

    const auto * tok_kv = gguf.get_kv("tokenizer.ggml.tokens");
    auto tok_str = [&](int32_t id) -> std::string {
        if (tok_kv && id >= 0 && static_cast<size_t>(id) < tok_kv->arr_s.size()) {
            return tok_kv->arr_s[id];
        }
        return std::to_string(id);
    };

    for (int r = 0; r < repeats; ++r) {
        engine.reset_state();
        engine.reset_profile();
        BenchThermalProbe therm;
        therm.begin(bench_report);
        long flt0 = read_majflt();
        auto tp0 = Clock::now();
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            engine.step(prompt_ids[i], i + 1 == prompt_ids.size());
        }
        auto tp1 = Clock::now();
        therm.sample();
        long flt1 = read_majflt();
        double pp_s = std::chrono::duration<double>(tp1 - tp0).count();

        std::vector<int32_t> out_ids;
        std::vector<float> out_top1;
        int32_t next_id = engine.argmax_logit();
        out_ids.push_back(next_id);
        out_top1.push_back(engine.logits()[next_id]);

        engine.reset_profile();
        qc::PowerGovernor gov(opts.cpu_duty_pct, opts.thermal_cap_c, &pool, -1, opts.power_mode);
        auto td0 = Clock::now();
        for (int s = 1; s < decode_steps; ++s) {
            qc::ScopedPowerPace pace(gov);
            engine.step(next_id, true);
            next_id = engine.argmax_logit();
            out_ids.push_back(next_id);
            out_top1.push_back(engine.logits()[next_id]);
        }
        auto td1 = Clock::now();
        long flt2 = read_majflt();
        double tg_s = std::chrono::duration<double>(td1 - td0).count();
        const int gen_steps = std::max(1, decode_steps - 1);
        const auto & pr = engine.profile();
        const double inv_n = pr.tokens > 0 ? (1.0 / pr.tokens) : 1.0;

        std::printf(
            "run %d: pp=%.2f t/s (%zu tok, %.2fs, majflt=%ld) | tg=%.2f t/s (%d tok, %.2fs, majflt=%ld)\n",
            r + 1,
            prompt_ids.size() / pp_s, prompt_ids.size(), pp_s, flt1 - flt0,
            gen_steps / tg_s, gen_steps, tg_s, flt2 - flt1
        );
        double k_avg = pr.experts_total > 0 ? (double(pr.experts_used) / (std::max(1, pr.tokens) * engine.config().n_layer)) : engine.config().n_expert_used;
        const int64_t hot_tot = pr.lm_head_hot_hits + pr.lm_head_cold_fallbacks;
        const double hot_pct = hot_tot > 0 ? (100.0 * pr.lm_head_hot_hits / hot_tot) : 0.0;
        std::printf(
            "  ms/tok breakdown: total=%.1f | attn_proj=%.1f | attn=%.1f | moe_gu=%.1f (q2=%.1f iq=%.1f) | moe_dn=%.1f | lm_head=%.1f (hot_skip=%.0f%%) | other=%.1f (ctrl=%.1f rtr=%.1f) | K_avg=%.2f\n",
            (tg_s * 1000.0) / gen_steps,
            pr.attn_proj_ms * inv_n, pr.attn_core_ms * inv_n,
            pr.moe_gate_up_ms * inv_n, pr.moe_gu_q2_ms * inv_n, pr.moe_gu_iq_ms * inv_n,
            pr.moe_down_ms * inv_n, pr.lm_head_ms * inv_n, hot_pct,
            pr.other_ms * inv_n, pr.ctrl_ms * inv_n, pr.router_ms * inv_n, k_avg
        );
        std::printf("  first 10 ids: ");
        for (size_t i = 0; i < out_ids.size() && i < 10; ++i) {
            std::printf("%d(%.2f) ", out_ids[i], out_top1[i]);
        }
        std::printf("\n  text: ");
        if (ink_tok_loaded) {
            std::printf("%s", ink_tok.decode(out_ids).c_str());
        } else {
            for (int32_t id : out_ids) std::printf("%s", tok_str(id).c_str());
        }
        std::printf("\n");
        std::fflush(stdout);
        if (bench_report && r + 1 == repeats) {
            therm.finish();
            TarkhBenchReportV2 rep;
            rep.model_path = model_path;
            rep.format = "GGUF";
            rep.compute_mode = engine.adreno_prefill_active() ? "hybrid" : "cpu";
            rep.power_mode = opts.power_mode;
            rep.threads = pool.n_threads();
            rep.ctx = opts.max_ctx;
            rep.prompt_tokens = static_cast<int>(prompt_ids.size());
            rep.decode_tokens = gen_steps;
            rep.prefill_tps = prompt_ids.size() / std::max(1e-6, pp_s);
            rep.decode_tps = gen_steps / std::max(1e-6, tg_s);
            rep.ttft_ms = pp_s * 1000.0;
            rep.prefill_ms = pp_s * 1000.0;
            rep.decode_ms = tg_s * 1000.0;
            rep.spec_mode = "none";
            rep.spec_acc_pct = 0.0;
            rep.majflt_decode = flt2 - flt1;
            fill_engine_cache_metrics(rep, engine);
            rep.apply_thermal(therm);
            emit_tarkh_bench_report_v2(rep);
        }
    }
    return 0;
}
