// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

// ============================================================================
// Tarkh Interactive CLI & Swiss-Monochrome Live Telemetry HUD (`--cli` / `--chat`)
// Supports Qwen4Exp, MiniCPM5, Nanbeige, and Inkling2 with full speculative
// decoding, live token streaming, inter-step power pacing, and slash commands.
// ============================================================================

#include "bpe.hpp"
#include "gguf.hpp"
#include "inkling2.hpp"
#include "minicpm5.hpp"
#include "minicpm5_dspark.hpp"
#include "nanbeige.hpp"
#include "pool.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_eagle3.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4exp.hpp"
#include "speculate.hpp"
#include "tarkh_telemetry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <vector>

namespace qc {

struct TurnHudStats {
    double pp_tps = 0.0;
    int pp_tokens = 0;
    double tg_tps = 0.0;
    int tg_tokens = 0;
    int kv_used = 0;
    int kv_max = 0;
    bool kv_k8v4 = false;
    int spec_accepted = 0;
    int spec_drafted = 0;
    double spec_tau = 1.0; // tokens generated per target verify/step
    int threads = 1;
    int duty_pct = 100;
    std::string isa_short;
    double temp_c = -1.0;
    double power_w = -1.0;
    double rss_mib = 0.0;
};

// Formats the compact Swiss-monochrome per-turn Telemetry HUD line.
// Example:
//   [pp: 18.4 t/s (96 tok) · tg: 9.2 t/s (240 tok) · kv: 336/4096 (K8V4) · spec: 64.2% (3.8x) · 4T i8mm · 61.2°C · 3.8W · 2.42 t/s/W · rss: 2.4 GiB]
inline std::string format_hud_line(const TurnHudStats & s, bool use_ansi) {
    const char * dim   = use_ansi ? "\033[90m"   : "";
    const char * hi    = use_ansi ? "\033[1;97m" : "";
    const char * norm  = use_ansi ? "\033[37m"   : "";
    const char * rst   = use_ansi ? "\033[0m"    : "";

    char buf[256];
    std::string out;
    out.reserve(256);

    out += dim;
    out += "[";
    out += rst;

    std::snprintf(buf, sizeof(buf), "pp: %.1f t/s (%d tok)", s.pp_tps, s.pp_tokens);
    out += norm; out += buf; out += rst;

    out += dim; out += " \xC2\xB7 "; out += rst;
    std::snprintf(buf, sizeof(buf), "tg: %.1f t/s (%d tok)", s.tg_tps, s.tg_tokens);
    out += hi; out += buf; out += rst;

    out += dim; out += " \xC2\xB7 "; out += rst;
    std::snprintf(buf, sizeof(buf), "kv: %d/%d (%s)", s.kv_used, s.kv_max, s.kv_k8v4 ? "K8V4" : "FP16");
    out += norm; out += buf; out += rst;

    if (s.spec_drafted > 0) {
        const double acc_pct = 100.0 * static_cast<double>(s.spec_accepted) / static_cast<double>(s.spec_drafted);
        out += dim; out += " \xC2\xB7 "; out += rst;
        std::snprintf(buf, sizeof(buf), "spec: %.1f%% (%.1fx)", acc_pct, std::max(1.0, s.spec_tau));
        out += norm; out += buf; out += rst;
    }

    out += dim; out += " \xC2\xB7 "; out += rst;
    const std::string isa_lbl = s.isa_short.empty() ? std::string(short_isa()) : s.isa_short;
    if (s.duty_pct < 100) {
        std::snprintf(buf, sizeof(buf), "%dT@%d%% %s", s.threads, s.duty_pct, isa_lbl.c_str());
    } else {
        std::snprintf(buf, sizeof(buf), "%dT %s", s.threads, isa_lbl.c_str());
    }
    out += norm; out += buf; out += rst;

    if (s.temp_c > 0.0) {
        out += dim; out += " \xC2\xB7 "; out += rst;
        std::snprintf(buf, sizeof(buf), "%.1f\xC2\xB0" "C", s.temp_c);
        out += norm; out += buf; out += rst;
    }

    if (s.power_w > 0.05) {
        const double tps_per_w = s.tg_tps / s.power_w;
        out += dim; out += " \xC2\xB7 "; out += rst;
        std::snprintf(buf, sizeof(buf), "%.1fW", s.power_w);
        out += norm; out += buf; out += rst;

        out += dim; out += " \xC2\xB7 "; out += rst;
        std::snprintf(buf, sizeof(buf), "%.2f t/s/W", tps_per_w);
        out += hi; out += buf; out += rst;
    }

    out += dim; out += " \xC2\xB7 "; out += rst;
    if (s.rss_mib >= 1024.0) {
        std::snprintf(buf, sizeof(buf), "rss: %.1f GiB", s.rss_mib / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "rss: %.0f MiB", s.rss_mib);
    }
    out += norm; out += buf; out += rst;

    out += dim; out += "]"; out += rst;
    return out;
}

inline const char * tensor_type_short_name(TensorType t) noexcept {
    switch (t) {
        case TensorType::F32:     return "F32";
        case TensorType::F16:     return "F16";
        case TensorType::BF16:    return "BF16";
        case TensorType::Q4_0:    return "Q4_0";
        case TensorType::Q4_1:    return "Q4_1";
        case TensorType::Q5_0:    return "Q5_0";
        case TensorType::Q5_1:    return "Q5_1";
        case TensorType::Q8_0:    return "Q8_0";
        case TensorType::Q2_K:    return "Q2_K";
        case TensorType::Q3_K:    return "Q3_K";
        case TensorType::Q4_K:    return "Q4_K";
        case TensorType::Q5_K:    return "Q5_K";
        case TensorType::Q6_K:    return "Q6_K";
        case TensorType::Q8_K:    return "Q8_K";
        case TensorType::IQ2_XXS: return "IQ2_XXS";
        case TensorType::IQ2_XS:  return "IQ2_XS";
        case TensorType::IQ3_XXS: return "IQ3_XXS";
        case TensorType::IQ1_S:   return "IQ1_S";
        case TensorType::IQ4_NL:  return "IQ4_NL";
        case TensorType::IQ3_S:   return "IQ3_S";
        case TensorType::IQ2_S:   return "IQ2_S";
        case TensorType::IQ4_XS:  return "IQ4_XS";
        case TensorType::IQ1_M:   return "IQ1_M";
        case TensorType::MXFP4:   return "MXFP4";
        case TensorType::NVFP4:   return "NVFP4";
        case TensorType::Q1_0:    return "Q1_0";
        case TensorType::Q2_0:    return "Q2_0";
        case TensorType::IQ1_XS:  return "IQ1_XS";
        case TensorType::IQ1_XXS: return "IQ1_XXS";
        default:                  return "MIXED";
    }
}

inline std::string infer_model_quant_label(const GgufFile & gguf) {
    std::map<uint32_t, uint64_t> bytes_by_type;
    for (const auto & kv : gguf.tensors()) {
        const auto & ti = kv.second;
        if (ti.n_dims < 2) continue;
        bytes_by_type[static_cast<uint32_t>(ti.type)] += ti.total_bytes();
    }
    if (bytes_by_type.empty()) return "GGUF";
    uint32_t dom = static_cast<uint32_t>(TensorType::Q4_0);
    uint64_t best_b = 0;
    for (const auto & [t, b] : bytes_by_type) {
        if (b > best_b) { best_b = b; dom = t; }
    }
    std::string label = tensor_type_short_name(static_cast<TensorType>(dom));
    if (gguf.get_u32("tarkh.q2_vq16", 0) != 0 || gguf.get_u32("quanta.q2_vq16", 0) != 0) {
        label += "-VQ16";
    }
    if (gguf.has_prepacked_q4_4r()) {
        label += " (prepacked)";
    }
    return label;
}

inline std::string cli_basename(const std::string & path) {
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

inline std::string cli_model_display_name(const std::string & path) {
    std::string p = path;
    while (p.size() > 1 && (p.back() == '/' || p.back() == '\\')) p.pop_back();
    const size_t pos = p.find_last_of("/\\");
    if (pos == std::string::npos) return p;
    const std::string base = p.substr(pos + 1);
    if (base == "model.tarkh" && pos > 0) {
        const size_t prev = p.find_last_of("/\\", pos - 1);
        const std::string parent = (prev == std::string::npos) ? p.substr(0, pos) : p.substr(prev + 1, pos - prev - 1);
        if (!parent.empty()) return parent + "/" + base;
    }
    return base;
}

inline int32_t cli_argmax(const std::vector<float> & v) {
    if (v.empty()) return 0;
    int32_t best = 0;
    float bv = v[0];
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

struct TarkhCliConfig {
    std::string model_path;
    std::string arch_name;
    std::string quant_label;
    std::string drafter_label = "off";
    uint64_t model_bytes = 0;
    int max_ctx = 4096;
    int max_tokens = 1024;
    bool kv_k8v4 = false;
    bool cli_think = false;
    int spec_k = 4;
    float spec_min_p = 0.50f;
    float draft_conf = 0.35f;
    bool spec_tree = false;
    int tree_max_nodes = 12;
    float tree_branch_thresh = 0.14f;
    int lookup_max_t = 32;
    int dspark_k = 7;
    float dspark_pmin = 0.35f;
    std::string power_mode = "max";
    int cpu_duty_pct = 100;
    float thermal_cap_c = 0.0f;
    KvTelemetryInfo kv_tel {};
};

template <typename EngineT>
inline int run_tarkh_cli(EngineT & engine,
                         const BpeTokenizer & tok,
                         ThreadPool & pool,
                         const TarkhCliConfig & cfg,
                         Eagle3Drafter * ink_eagle = nullptr,
                         Qwen4MtpDrafter * q4_mtp = nullptr,
                         Qwen4Dflash2Drafter * q4_df2 = nullptr,
                         Qwen4Eagle3Drafter * q4_e3 = nullptr,
                         MiniCpm5DsparkDrafter * cpm_dspark = nullptr) {
    using Clock = std::chrono::steady_clock;

    const char * no_color = std::getenv("NO_COLOR");
    const bool use_ansi = (::isatty(STDOUT_FILENO) != 0) && (!no_color || no_color[0] == '\0');
    const char * bold = use_ansi ? "\033[1;97m" : "";
    const char * dim  = use_ansi ? "\033[90m"   : "";
    const char * norm = use_ansi ? "\033[37m"   : "";
    const char * rst  = use_ansi ? "\033[0m"    : "";

    std::string cur_power_mode = normalize_power_mode(cfg.power_mode);
    int cur_duty_pct = std::clamp(cfg.cpu_duty_pct, 30, 100);
    float cur_thermal_cap_c = (cfg.thermal_cap_c > 0.0f) ? cfg.thermal_cap_c : 0.0f;

    // Detect hardware snapshot (with 40ms RAPL sample if needed so startup banner shows live W)
    const HardwareTelemetry hw0 = read_hardware_telemetry(/*allow_power_wait=*/true);

    // Determine effective drafter label
    std::string drafter_lbl = cfg.drafter_label;
    if (drafter_lbl.empty() || drafter_lbl == "off") {
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            if (q4_e3 && q4_e3->loaded()) drafter_lbl = "EAGLE-3 (tree)";
            else if (q4_df2 && q4_df2->loaded()) drafter_lbl = cfg.spec_tree ? "DFlash2 (tree)" : "DFlash2";
            else if (q4_mtp && q4_mtp->loaded()) drafter_lbl = "MTP";
            else if (cfg.lookup_max_t > 0 && cfg.spec_k > 0) drafter_lbl = "Suffix-v5";
            else drafter_lbl = "off";
        } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
            if (q4_e3 && q4_e3->loaded()) drafter_lbl = "EAGLE-3 (tree)";
            else if (q4_df2 && q4_df2->loaded()) drafter_lbl = "DFlash2";
            else if (cpm_dspark && cpm_dspark->loaded()) drafter_lbl = "DSpark";
            else drafter_lbl = "off";
        } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine>) {
            if (q4_e3 && q4_e3->loaded()) drafter_lbl = cfg.spec_tree ? "EAGLE-3 (tree)" : "EAGLE-3";
            else if (q4_df2 && q4_df2->loaded()) drafter_lbl = "DFlash2";
            else drafter_lbl = "off";
        } else {
            if (q4_df2 && q4_df2->loaded()) drafter_lbl = "DFlash2";
            else if (ink_eagle && ink_eagle->loaded()) drafter_lbl = "EAGLE-3";
            else if (cfg.lookup_max_t > 0 && cfg.spec_k > 0) drafter_lbl = "Suffix-v5";
            else drafter_lbl = "off";
        }
    }

    // Swiss-monochrome startup header
    const std::string model_short = cli_model_display_name(cfg.model_path);
    const double model_gib = static_cast<double>(cfg.model_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double ram_avail_gib = static_cast<double>(hw0.mem_avail_mib) / 1024.0;
    const double ram_tot_gib = static_cast<double>(hw0.mem_total_mib) / 1024.0;
    const std::string rule = "────────────────────────────────────────────────────────────────────────";

    std::printf("\n%s%s%s\n", dim, rule.c_str(), rst);
    std::printf("%s  TARKH%s %s· quanta_core interactive edge runtime%s\n", bold, rst, dim, rst);
    std::printf("%s%s%s\n", dim, rule.c_str(), rst);
    std::printf("  %sChip%s      %s%s%s  %s[%s]%s\n", dim, rst, bold, hw0.soc_name.c_str(), rst, norm, hw0.isa.c_str(), rst);
    std::printf("  %sThreads%s   %s%dT%s %s(max %dT · %d fast / %d total cores)%s\n",
                dim, rst, bold, pool.n_threads(), rst, dim, pool.max_threads(), hw0.fast_cpus, hw0.total_cpus, rst);
    std::printf("  %sRAM%s       %s%.1f / %.1f GiB avail%s  %s· rss %.1f GiB%s\n",
                dim, rst, norm, ram_avail_gib, ram_tot_gib, rst, dim, hw0.rss_mib / 1024.0, rst);
    std::printf("  %sModel%s     %s%s%s  %s(%.2f GiB · %s · ctx %d)%s\n",
                dim, rst, bold, model_short.c_str(), rst, dim, model_gib, cfg.arch_name.c_str(), cfg.max_ctx, rst);
    std::printf("  %sQuant%s     %s%s%s  %s· KV %s",
                dim, rst, norm, cfg.quant_label.c_str(), rst, dim, cfg.kv_k8v4 ? "K8V4" : "FP16");
    if (cfg.kv_tel.kv_ram_mb > 0.05) {
        std::printf(" (%.1f MiB", cfg.kv_tel.kv_ram_mb);
        if (cfg.kv_tel.kv_spill_enabled) {
            std::printf(", spill %d hot", cfg.kv_tel.kv_hot_tokens);
        } else if (cfg.kv_tel.max_safe_ram_ctx > 0) {
            std::printf(", safe max %d", cfg.kv_tel.max_safe_ram_ctx);
        }
        std::printf(")");
    }
    std::printf(" · Drafter %s%s\n", drafter_lbl.c_str(), rst);
    std::printf("  %sPower%s     %s%s%s %s(duty %d%%", dim, rst, bold, cur_power_mode.c_str(), rst, dim, cur_duty_pct);
    if (cur_thermal_cap_c > 0.0f) std::printf(", cap %.0f\xC2\xB0" "C", cur_thermal_cap_c);
    std::printf(")");
    if (hw0.temp_c > 0.0) std::printf(" · %.1f\xC2\xB0" "C", hw0.temp_c);
    if (hw0.power_w > 0.05) std::printf(" · %.1fW", hw0.power_w);
    std::printf("%s\n", rst);
    std::printf("%s%s%s\n", dim, rule.c_str(), rst);
    std::printf("  %s/stats · /clear · /power eco|sweetspot|max · /duty <30-100> · /temp · /quit%s\n", dim, rst);
    std::fflush(stdout);

    // Chat template detection (exact parity with QuantaHttpServer)
    const bool is_chatml = (tok.find_token("<|im_start|>") >= 0 &&
                            tok.find_token("<|im_end|>") >= 0 &&
                            tok.find_token("<|message_user|>") < 0);
    const int32_t eos_id = tok.eos_id();
    const int32_t im_end_id = tok.find_token("<|im_end|>");
    const int32_t eot_id = tok.find_token("<|endoftext|>");
    const int32_t eos_s_id = tok.find_token("</s>");
    const int32_t end_msg_id = tok.find_token("<|end_message|>");
    const int32_t end_samp_id = tok.find_token("<|content_model_end_sampling|>");

    auto is_stop_token = [&](int32_t id) -> bool {
        if (id == eos_id) return true;
        if (is_chatml && ((im_end_id >= 0 && id == im_end_id) ||
                          (eot_id >= 0 && id == eot_id) ||
                          (eos_s_id >= 0 && id == eos_s_id))) return true;
        if (!is_chatml && ((end_msg_id >= 0 && id == end_msg_id) ||
                           (end_samp_id >= 0 && id == end_samp_id) ||
                           (eot_id >= 0 && id == eot_id))) return true;
        return false;
    };

    SuffixDrafterV5 suffix;
    std::vector<int32_t> hist_ids;
    std::vector<float> cur_mtp_hc;
    std::vector<float> cur_ink_hidden;
    bool has_prev_turn = false;
    bool prev_ended_with_stop = false;

    // Session cumulative stats
    int total_turns = 0;
    int64_t sess_pp_tok = 0, sess_tg_tok = 0;
    double sess_pp_s = 0.0, sess_tg_s = 0.0;
    int64_t sess_spec_acc = 0, sess_spec_draft = 0, sess_tgt_steps = 0;

    auto reset_conversation = [&]() {
        engine.reset_state();
        hist_ids.clear();
        cur_mtp_hc.clear();
        cur_ink_hidden.clear();
        suffix.reset();
        has_prev_turn = false;
        prev_ended_with_stop = false;
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            if (q4_df2 && q4_df2->loaded()) q4_df2->reset();
            if (q4_e3 && q4_e3->loaded()) q4_e3->reset();
            if (q4_mtp && q4_mtp->loaded()) q4_mtp->reset();
        } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
            if (q4_e3 && q4_e3->loaded()) q4_e3->reset();
            if (q4_df2 && q4_df2->loaded()) q4_df2->reset();
            if (cpm_dspark && cpm_dspark->loaded()) { cpm_dspark->reset(); cpm_dspark->reset_stats(); }
        } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine>) {
            if (q4_e3 && q4_e3->loaded()) q4_e3->reset();
            if (q4_df2 && q4_df2->loaded()) q4_df2->reset();
        } else {
            if (q4_df2 && q4_df2->loaded()) q4_df2->reset();
            if (ink_eagle && ink_eagle->loaded()) ink_eagle->reset();
        }
    };

    reset_conversation();

    std::string line;
    while (true) {
        std::printf("\n%s> %s", bold, rst);
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) {
            std::printf("\n");
            break;
        }
        const std::string trimmed = telemetry_trim(line);
        if (trimmed.empty()) continue;

        // Handle built-in slash commands
        if (trimmed[0] == '/') {
            std::istringstream iss(trimmed);
            std::string cmd, arg;
            iss >> cmd >> arg;
            cmd = telemetry_lower(cmd);

            if (cmd == "/quit" || cmd == "/exit" || cmd == "/q") {
                std::printf("%s[tarkh] session ended (%d turns, %lld generated tokens)%s\n",
                            dim, total_turns, static_cast<long long>(sess_tg_tok), rst);
                break;
            }
            if (cmd == "/clear" || cmd == "/reset") {
                reset_conversation();
                std::printf("%s[tarkh] KV cache cleared (0/%d)%s\n", dim, cfg.max_ctx, rst);
                continue;
            }
            if (cmd == "/power") {
                if (arg.empty()) {
                    std::printf("%s[tarkh] power mode: %s (threads=%d/%d, duty=%d%%, cap=%.0f\xC2\xB0" "C)%s\n",
                                norm, cur_power_mode.c_str(), pool.n_threads(), pool.max_threads(),
                                cur_duty_pct, cur_thermal_cap_c, rst);
                } else {
                    const std::string m = telemetry_lower(arg);
                    if (m != "eco" && m != "sweetspot" && m != "max") {
                        std::printf("%s[tarkh] usage: /power eco|sweetspot|max%s\n", dim, rst);
                        continue;
                    }
                    const auto pm = resolve_power_mode(m, pool.max_threads());
                    cur_power_mode = pm.mode;
                    cur_duty_pct = pm.duty_pct;
                    pool.set_active_threads(pm.threads);
                    std::printf("%s[tarkh] power mode -> %s%s%s (threads=%d/%d, duty=%d%%)%s\n",
                                dim, bold, cur_power_mode.c_str(), dim,
                                pool.n_threads(), pool.max_threads(), cur_duty_pct, rst);
                }
                continue;
            }
            if (cmd == "/duty") {
                if (arg.empty()) {
                    std::printf("%s[tarkh] cpu duty: %d%% (use /duty <30-100>)%s\n", norm, cur_duty_pct, rst);
                    continue;
                }
                int val = std::atoi(arg.c_str());
                if (val < 30 || val > 100) {
                    val = std::clamp(val, 30, 100);
                    std::printf("%s[tarkh] clamped cpu duty to valid range [30..100] -> %d%%%s\n", dim, val, rst);
                }
                cur_duty_pct = val;
                std::printf("%s[tarkh] cpu duty -> %s%d%%%s %s(%s)%s\n",
                            dim, bold, cur_duty_pct, rst, dim,
                            (cur_duty_pct < 100) ? "inter-step micro-pacing active" : "zero-overhead max", rst);
                continue;
            }
            if (cmd == "/temp") {
                const auto hw = read_hardware_telemetry(/*allow_power_wait=*/true);
                std::printf("%s[tarkh] temp: ", norm);
                if (hw.temp_c > 0.0) std::printf("%.1f\xC2\xB0" "C", hw.temp_c);
                else std::printf("n/a");
                if (cur_thermal_cap_c > 0.0f) std::printf(" (cap %.1f\xC2\xB0" "C)", cur_thermal_cap_c);
                std::printf(" · power: ");
                if (hw.power_w > 0.05) std::printf("%.2fW", hw.power_w);
                else std::printf("n/a");
                std::printf(" · rss: %.2f GiB · ram avail: %.2f/%.2f GiB · swap: %llu MiB%s\n",
                            hw.rss_mib / 1024.0,
                            hw.mem_avail_mib / 1024.0, hw.mem_total_mib / 1024.0,
                            static_cast<unsigned long long>(hw.swap_used_mib), rst);
                continue;
            }
            if (cmd == "/stats") {
                const auto hw = read_hardware_telemetry(/*allow_power_wait=*/false);
                const double avg_pp = (sess_pp_s > 1e-6) ? (static_cast<double>(sess_pp_tok) / sess_pp_s) : 0.0;
                const double avg_tg = (sess_tg_s > 1e-6) ? (static_cast<double>(sess_tg_tok) / sess_tg_s) : 0.0;
                const double acc_pct = (sess_spec_draft > 0) ? (100.0 * static_cast<double>(sess_spec_acc) / static_cast<double>(sess_spec_draft)) : 0.0;
                const double mean_tau = (sess_tgt_steps > 0) ? (static_cast<double>(sess_tg_tok) / static_cast<double>(sess_tgt_steps)) : 1.0;
                std::printf("%s[tarkh stats]%s turns=%d · pp=%.1f t/s (%lld tok) · tg=%.1f t/s (%lld tok)\n",
                            bold, rst, total_turns, avg_pp, static_cast<long long>(sess_pp_tok),
                            avg_tg, static_cast<long long>(sess_tg_tok));
                std::printf("  kv=%d/%d (%s",
                            engine.pos(), cfg.max_ctx, cfg.kv_k8v4 ? "K8V4" : "FP16");
                if (cfg.kv_tel.kv_ram_mb > 0.05) {
                    std::printf(", %.1f MiB", cfg.kv_tel.kv_ram_mb);
                    if (cfg.kv_tel.kv_spill_enabled) std::printf(" spill");
                }
                std::printf(") · spec=%.1f%% (%lld/%lld, %.2fx) · %dT@%d%% %s · mode=%s\n",
                            acc_pct, static_cast<long long>(sess_spec_acc), static_cast<long long>(sess_spec_draft),
                            mean_tau, pool.n_threads(), cur_duty_pct, hw.isa_short.c_str(), cur_power_mode.c_str());
                std::printf("  temp=%s · power=%s · rss=%.2f GiB · avail=%.2f GiB\n",
                            hw.temp_c > 0.0 ? (std::to_string(static_cast<int>(std::lround(hw.temp_c * 10.0)) / 10) + "." +
                                               std::to_string(std::abs(static_cast<int>(std::lround(hw.temp_c * 10.0)) % 10)) + "\xC2\xB0" "C").c_str() : "n/a",
                            hw.power_w > 0.05 ? (std::to_string(static_cast<int>(std::lround(hw.power_w * 10.0)) / 10) + "." +
                                                 std::to_string(std::abs(static_cast<int>(std::lround(hw.power_w * 10.0)) % 10)) + "W").c_str() : "n/a",
                            hw.rss_mib / 1024.0, hw.mem_avail_mib / 1024.0);
                continue;
            }
            if (cmd == "/help") {
                std::printf("%s  /stats                     Show cumulative session & hardware stats\n"
                            "  /clear                     Reset KV cache and start a fresh conversation\n"
                            "  /power eco|sweetspot|max   Switch live threads + duty-cycle power profile\n"
                            "  /duty <30-100>             Set inter-step CPU duty cycle (100 = zero overhead)\n"
                            "  /temp                      Read live SoC temp, power draw, RAM & swap\n"
                            "  /quit                      Exit interactive CLI%s\n", norm, rst);
                continue;
            }
            std::printf("%s[tarkh] unknown command '%s' (try /help)%s\n", dim, cmd.c_str(), rst);
            continue;
        }

        // Format incremental chat turn
        auto build_turn_str = [&](bool first_turn) -> std::string {
            std::string p;
            if (is_chatml) {
                if (!first_turn) {
                    if (!prev_ended_with_stop) p += "<|im_end|>";
                    p += "\n";
                }
                p += "<|im_start|>user\n" + trimmed + "<|im_end|>\n<|im_start|>assistant\n";
                p += cfg.cli_think ? "<think>\n" : "<think>\n\n</think>\n\n";
            } else {
                if (first_turn) {
                    p += "<|message_system|><|content_text|>Thinking effort level: ";
                    p += cfg.cli_think ? "0.7" : "0";
                    p += "<|end_message|>";
                } else {
                    if (!prev_ended_with_stop) p += "<|end_message|>";
                    p += "<|content_model_end_sampling|>";
                }
                p += "<|message_user|><|content_text|>" + trimmed + "<|end_message|><|message_model|><|content_text|>";
            }
            return p;
        };

        std::string turn_prompt = build_turn_str(!has_prev_turn);
        std::vector<int32_t> turn_ids = tok.encode(turn_prompt, true);
        if (!has_prev_turn && tok.add_bos_token() && (turn_ids.empty() || turn_ids[0] != tok.bos_id())) {
            turn_ids.insert(turn_ids.begin(), tok.bos_id());
        }
        // Auto-reset KV if context would overflow
        if (engine.pos() + static_cast<int>(turn_ids.size()) + 32 >= cfg.max_ctx) {
            std::printf("%s[tarkh] KV near limit (%d/%d) — resetting context for this turn%s\n",
                        dim, engine.pos(), cfg.max_ctx, rst);
            reset_conversation();
            turn_prompt = build_turn_str(true);
            turn_ids = tok.encode(turn_prompt, true);
            if (tok.add_bos_token() && (turn_ids.empty() || turn_ids[0] != tok.bos_id())) {
                turn_ids.insert(turn_ids.begin(), tok.bos_id());
            }
        }
        if (turn_ids.empty() || static_cast<int>(turn_ids.size()) >= cfg.max_ctx - 8) {
            std::printf("%s[tarkh] prompt exceeds context limit (%d)%s\n", dim, cfg.max_ctx, rst);
            continue;
        }

        // Prefill turn tokens
        const int P = static_cast<int>(turn_ids.size());
        const int prefill_base = engine.pos();
        auto tp0 = Clock::now();
        for (int i = 0; i < P; ) {
            const int ch = std::min(64, P - i);
            const bool last = (i + ch == P);
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                const bool need_hc = (q4_mtp && q4_mtp->loaded());
                engine.step_batch(turn_ids.data() + i, ch, last ? (ch - 1) : ch, need_hc);
                if (q4_df2 && q4_df2->loaded()) {
                    q4_df2->update_context(engine.batch_taps().data(), ch, prefill_base + i);
                }
                if (cpm_dspark && cpm_dspark->loaded()) {
                    cpm_dspark->inject_prefill_chunk(engine.batch_taps().data(), ch, prefill_base + i, prefill_base + P);
                }
                if (q4_e3 && q4_e3->loaded()) {
                    q4_e3->commit_accepted(engine.batch_taps().data(), turn_ids.data() + i, ch);
                }
                if (need_hc) {
                    q4_mtp->register_prompt_tokens(turn_ids.data() + i, ch);
                    if (!cur_mtp_hc.empty() && (prefill_base + i) > 0) {
                        const float * prev_h = cur_mtp_hc.data();
                        q4_mtp->step_batch_sync(turn_ids.data() + i, &prev_h, 1, prefill_base + i - 1);
                    }
                    if (ch > 1) {
                        std::vector<const float *> phs(static_cast<size_t>(ch - 1));
                        for (int k = 0; k + 1 < ch; ++k) phs[static_cast<size_t>(k)] = engine.batch_res_hc()[static_cast<size_t>(k)].data();
                        q4_mtp->step_batch_sync(turn_ids.data() + i + 1, phs.data(), ch - 1, prefill_base + i);
                    }
                    cur_mtp_hc = engine.batch_res_hc()[static_cast<size_t>(ch - 1)];
                }
            } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                engine.step_batch(turn_ids.data() + i, ch, last ? (ch - 1) : ch);
                if (q4_e3 && q4_e3->loaded()) {
                    q4_e3->commit_accepted(engine.batch_taps().data(), turn_ids.data() + i, ch);
                } else if (q4_df2 && q4_df2->loaded()) {
                    q4_df2->update_context(engine.batch_taps().data(), ch, prefill_base + i);
                } else if (cpm_dspark && cpm_dspark->loaded()) {
                    cpm_dspark->inject(engine.batch_taps().data(), ch, prefill_base + i);
                }
            } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine>) {
                engine.step_batch(turn_ids.data() + i, ch, last ? (ch - 1) : ch);
                if (q4_e3 && q4_e3->loaded()) {
                    q4_e3->commit_accepted(engine.batch_taps().data(), turn_ids.data() + i, ch);
                } else if (q4_df2 && q4_df2->loaded()) {
                    q4_df2->update_context(engine.batch_taps().data(), ch, prefill_base + i);
                }
            } else {
                engine.step_batch(turn_ids.data() + i, ch, last ? (ch - 1) : ch);
                if (q4_df2 && q4_df2->loaded()) {
                    q4_df2->update_context(engine.batch_taps().data(), ch, prefill_base + i);
                }
                const auto & ch_h = (ch == 1) ? engine.batch_hidden() : engine.chunk_hidden();
                if (ink_eagle && ink_eagle->loaded()) {
                    if (!cur_ink_hidden.empty()) {
                        ink_eagle->feed_kv(cur_ink_hidden.data(), turn_ids[static_cast<size_t>(i)], pool);
                    }
                    if (ch_h.size() >= static_cast<size_t>(ch)) {
                        for (int k = 0; k + 1 < ch; ++k) {
                            ink_eagle->feed_kv(ch_h[static_cast<size_t>(k)].data(), turn_ids[static_cast<size_t>(i + k + 1)], pool);
                        }
                    }
                }
                if (ch_h.size() >= static_cast<size_t>(ch)) {
                    cur_ink_hidden = ch_h[static_cast<size_t>(ch - 1)];
                } else {
                    cur_ink_hidden = engine.last_hidden();
                }
            }
            i += ch;
        }
        const double pp_s = std::max(1e-6, std::chrono::duration<double>(Clock::now() - tp0).count());
        hist_ids.insert(hist_ids.end(), turn_ids.begin(), turn_ids.end());

        // Live streaming decode with speculative decoding + inter-step power governor
        int32_t next_id = cli_argmax(engine.logits());
        int turn_gen = 0;
        int turn_drafted = 0;
        int turn_accepted = 0;
        int turn_tgt_steps = 0;
        prev_ended_with_stop = false;

        auto emit_token = [&](int32_t id) -> bool {
            if (is_stop_token(id)) {
                prev_ended_with_stop = true;
                return false;
            }
            const std::string & piece = tok.decode_piece(id);
            if (!piece.empty()) {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
            ++turn_gen;
            return (turn_gen < cfg.max_tokens);
        };

        PowerGovernor gov(cur_duty_pct, cur_thermal_cap_c, &pool, -1, cur_power_mode);
        EnergySampler turn_energy;
        turn_energy.start();
        auto tg0 = Clock::now();

        pool.begin_active();
        while (turn_gen < cfg.max_tokens && engine.pos() < cfg.max_ctx - 2) {
            if (!emit_token(next_id)) {
                // Feed stop token into KV so multi-turn prefix stays contiguous
                if (prev_ended_with_stop && engine.pos() < cfg.max_ctx - 2) {
                    const int s_pos = engine.pos();
                    engine.step(next_id, false);
                    hist_ids.push_back(next_id);
                    if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                        if (q4_df2 && q4_df2->loaded()) q4_df2->update_context(engine.last_tap().data(), 1, s_pos);
                        if (cpm_dspark && cpm_dspark->loaded()) cpm_dspark->inject(engine.last_tap().data(), 1, s_pos);
                        if (q4_e3 && q4_e3->loaded()) q4_e3->commit_accepted(engine.last_tap().data(), &next_id, 1);
                    } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                        if (q4_e3 && q4_e3->loaded()) q4_e3->commit_accepted(engine.last_tap().data(), &next_id, 1);
                        else if (q4_df2 && q4_df2->loaded()) q4_df2->update_context(engine.last_tap().data(), 1, s_pos);
                        else if (cpm_dspark && cpm_dspark->loaded()) cpm_dspark->inject(engine.last_tap().data(), 1, s_pos);
                    } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine>) {
                        if (q4_e3 && q4_e3->loaded()) q4_e3->commit_accepted(engine.last_tap().data(), &next_id, 1);
                        else if (q4_df2 && q4_df2->loaded()) q4_df2->update_context(engine.last_tap().data(), 1, s_pos);
                    } else {
                        if (q4_df2 && q4_df2->loaded()) q4_df2->update_context(engine.last_tap().data(), 1, s_pos);
                        if (ink_eagle && ink_eagle->loaded() && !cur_ink_hidden.empty()) {
                            ink_eagle->feed_kv(cur_ink_hidden.data(), next_id, pool);
                        }
                        cur_ink_hidden = engine.last_hidden();
                    }
                }
                break;
            }
            if (turn_gen >= cfg.max_tokens || engine.pos() >= cfg.max_ctx - 2) break;

            struct CliPaceGuard {
                PowerGovernor & g;
                explicit CliPaceGuard(PowerGovernor & gov_ref) : g(gov_ref) { g.begin_step(); }
                ~CliPaceGuard() { g.end_step(); }
            };
            CliPaceGuard pace(gov);

            const int base_pos = engine.pos();
            const int rem = std::min(cfg.max_tokens - turn_gen, cfg.max_ctx - 3 - base_pos);

            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                const bool has_e3  = (q4_e3 && q4_e3->loaded());
                const bool has_df2 = (q4_df2 && q4_df2->loaded());
                const bool has_ds  = (!has_e3 && !has_df2 && cpm_dspark && cpm_dspark->loaded());
                const bool has_mtp = (q4_mtp && q4_mtp->loaded());
                int32_t cand[65];
                cand[0] = next_id;
                int n_draft = 0;
                bool used_suffix = false;
                bool used_tree = false;
                bool mtp_synced = false;
                SpecTree tree {};

                if (cfg.spec_k > 0 && rem > 0) {
                    if (cfg.lookup_max_t > 0) {
                        const int max_l = std::min({63, cfg.lookup_max_t, rem});
                        int mlen = 0;
                        const int min_s = (has_e3 || has_df2 || has_ds || has_mtp) ? 3 : 4;
                        const int sn = suffix.propose(hist_ids, next_id, max_l, cand + 1, &mlen, min_s);
                        if (sn > 0 && (!(has_e3 || has_df2 || has_ds || has_mtp) || (mlen >= 4 && sn >= 4))) {
                            n_draft = sn;
                            used_suffix = true;
                        }
                    }
                    if (n_draft == 0 && has_e3 && base_pos + cfg.tree_max_nodes < cfg.max_ctx - 2) {
                        const int k_try = std::min({cfg.spec_k, rem, 5});
                        const int max_n = std::min({cfg.tree_max_nodes, cfg.max_ctx - 3 - base_pos, SpecTree::kMaxNodes});
                        n_draft = q4_e3->draft_tree(next_id, k_try, tree, max_n, cfg.tree_branch_thresh, 0.10f);
                        used_tree = (n_draft > 0);
                    } else if (n_draft == 0 && has_df2 && cfg.spec_tree && rem >= 2 && base_pos + cfg.tree_max_nodes < cfg.max_ctx - 2) {
                        const int k_try = std::min({q4_df2->max_drafts(), cfg.spec_k, rem});
                        const int max_n = std::min({cfg.tree_max_nodes, cfg.max_ctx - 3 - base_pos, SpecTree::kMaxNodes});
                        n_draft = q4_df2->draft_tree(next_id, base_pos, k_try, tree, cfg.draft_conf, cfg.tree_branch_thresh, max_n);
                        used_tree = (n_draft > 0);
                    } else if (n_draft == 0 && has_df2) {
                        const int k_try = std::min({q4_df2->max_drafts(), cfg.spec_k, rem});
                        n_draft = q4_df2->draft(next_id, base_pos, k_try, cand + 1, nullptr, cfg.draft_conf);
                    } else if (n_draft == 0 && has_ds) {
                        std::vector<int32_t> drafts;
                        const int max_d = std::min({cfg.dspark_k, cpm_dspark->block_size(), rem});
                        cpm_dspark->draft(next_id, base_pos, engine, max_d, cfg.dspark_pmin, drafts);
                        n_draft = static_cast<int>(drafts.size());
                        for (int k = 0; k < n_draft; ++k) cand[1 + k] = drafts[static_cast<size_t>(k)];
                    } else if (n_draft == 0 && has_mtp && base_pos > 0 && !cur_mtp_hc.empty()) {
                        const int k_try = std::min({64, cfg.spec_k, rem});
                        const float * h_in = cur_mtp_hc.data();
                        int32_t tok_in = next_id;
                        for (int k = 0; k < k_try; ++k) {
                            float conf = 1.0f;
                            int32_t d = q4_mtp->step(tok_in, h_in, base_pos - 1 + k, true, &conf);
                            if (k == 0) mtp_synced = true;
                            if (k == 0 && conf < cfg.spec_min_p * 0.40f) break;
                            if (k >= 1 && conf < cfg.spec_min_p) break;
                            cand[1 + n_draft] = d;
                            ++n_draft;
                            tok_in = d;
                            h_in = q4_mtp->last_res_hc().data();
                        }
                    }
                }

                if (n_draft <= 0) {
                    if (has_mtp && base_pos > 0 && !cur_mtp_hc.empty()) {
                        if (mtp_synced) q4_mtp->truncate_kv(base_pos);
                        else {
                            q4_mtp->truncate_kv(base_pos - 1);
                            q4_mtp->step(next_id, cur_mtp_hc.data(), base_pos - 1, false);
                        }
                    }
                    engine.step(next_id, true);
                    ++turn_tgt_steps;
                    hist_ids.push_back(next_id);
                    if (has_df2) q4_df2->update_context(engine.last_tap().data(), 1, base_pos);
                    if (has_ds)  cpm_dspark->inject(engine.last_tap().data(), 1, base_pos);
                    if (has_e3)  q4_e3->commit_accepted(engine.last_tap().data(), &next_id, 1);
                    if (has_mtp) cur_mtp_hc = engine.last_res_hc();
                    next_id = cli_argmax(engine.logits());
                    continue;
                }

                if (used_tree) {
                    const int B = tree.n_nodes;
                    turn_drafted += n_draft;
                    engine.begin_spec_verify_tree(B, tree.parents);
                    engine.step_batch(tree.tokens, B, 0);
                    ++turn_tgt_steps;
                    hist_ids.push_back(next_id);

                    int acc_nodes[SpecTree::kMaxNodes];
                    int n_acc_path = 0;
                    acc_nodes[n_acc_path++] = 0;
                    int cur = 0;
                    int32_t bonus = -1;
                    bool stopped = false;
                    while (true) {
                        const int32_t pred = cli_argmax(engine.batch_logits()[static_cast<size_t>(cur)]);
                        int matched = -1;
                        for (int ch = cur + 1; ch < B; ++ch) {
                            if (tree.parents[ch] == cur && tree.tokens[ch] == pred) { matched = ch; break; }
                        }
                        if (matched >= 0) {
                            acc_nodes[n_acc_path++] = matched;
                            ++turn_accepted;
                            hist_ids.push_back(pred);
                            cur = matched;
                            if (!emit_token(pred)) { stopped = true; break; }
                        } else {
                            bonus = pred;
                            break;
                        }
                    }
                    engine.commit_spec_verify_path(acc_nodes, n_acc_path);
                    if (has_df2 || has_ds || has_e3) {
                        const size_t tdim = static_cast<size_t>(engine.df2_n_taps()) * engine.config().n_embd;
                        std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                        int32_t gtoks[SpecTree::kMaxNodes];
                        for (int k = 0; k < n_acc_path; ++k) {
                            gtoks[k] = tree.tokens[acc_nodes[k]];
                            std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                        engine.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                        tdim * sizeof(float));
                        }
                        if (has_df2) q4_df2->update_context(gtaps.data(), n_acc_path, base_pos);
                        if (has_ds)  cpm_dspark->inject(gtaps.data(), n_acc_path, base_pos);
                        if (has_e3)  q4_e3->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                    }
                    if (stopped) break;
                    next_id = (bonus >= 0) ? bonus : cli_argmax(engine.batch_logits()[static_cast<size_t>(cur)]);
                    continue;
                }

                const int B = 1 + n_draft;
                turn_drafted += n_draft;
                engine.begin_spec_verify(B);
                engine.step_batch(cand, B, 0, has_mtp);
                ++turn_tgt_steps;
                hist_ids.push_back(next_id);

                int n_acc = 0;
                int32_t bonus = -1;
                bool stopped = false;
                for (int j = 0; j < n_draft; ++j) {
                    const int32_t pred = cli_argmax(engine.batch_logits()[static_cast<size_t>(j)]);
                    if (pred == cand[j + 1]) {
                        ++n_acc;
                        ++turn_accepted;
                        hist_ids.push_back(pred);
                        if (!emit_token(pred)) { stopped = true; break; }
                    } else {
                        bonus = pred;
                        break;
                    }
                }
                engine.commit_spec_verify(1 + n_acc);
                if (has_df2) q4_df2->update_context(engine.batch_taps().data(), 1 + n_acc, base_pos);
                if (has_ds) {
                    if (!used_suffix) cpm_dspark->record_accepted(n_acc);
                    cpm_dspark->inject(engine.batch_taps().data(), 1 + n_acc, base_pos);
                }
                if (has_e3)  q4_e3->commit_accepted(engine.batch_taps().data(), cand, 1 + n_acc);
                if (used_suffix) suffix.note_accept(n_acc);
                if (has_mtp && base_pos > 0) {
                    if (used_suffix && !cur_mtp_hc.empty()) {
                        q4_mtp->truncate_kv(base_pos - 1);
                        int32_t stoks[65];
                        const float * shs[65];
                        stoks[0] = cand[0]; shs[0] = cur_mtp_hc.data();
                        for (int j = 0; j < n_acc; ++j) {
                            stoks[1 + j] = cand[j + 1];
                            shs[1 + j] = engine.batch_res_hc()[static_cast<size_t>(j)].data();
                        }
                        q4_mtp->step_batch_sync(stoks, shs, 1 + n_acc, base_pos - 1);
                    } else {
                        q4_mtp->truncate_kv(base_pos);
                        if (n_acc > 0) {
                            const float * shs[65];
                            for (int j = 0; j < n_acc; ++j) shs[j] = engine.batch_res_hc()[static_cast<size_t>(j)].data();
                            q4_mtp->step_batch_sync(cand + 1, shs, n_acc, base_pos);
                        }
                    }
                    cur_mtp_hc = engine.batch_res_hc()[static_cast<size_t>(n_acc)];
                }
                if (stopped) break;
                next_id = (bonus >= 0) ? bonus : cli_argmax(engine.batch_logits()[static_cast<size_t>(n_draft)]);
            } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                const bool has_e3  = (q4_e3 && q4_e3->loaded());
                const bool has_df2 = (!has_e3 && q4_df2 && q4_df2->loaded());
                const bool has_ds  = (!has_e3 && !has_df2 && cpm_dspark && cpm_dspark->loaded());
                static thread_local Eagle3AdaptiveCtrl cli_cpm_e3_ctrl;
                if (turn_gen == 1) cli_cpm_e3_ctrl.reset(true);
                int cli_e3_tree = 0, cli_e3_k = 0;
                const bool cli_e3_allow = has_e3 && cfg.spec_k > 0 && rem > 0 &&
                    base_pos < 4096 && base_pos + std::max(cfg.tree_max_nodes, 6) < cfg.max_ctx - 2 &&
                    q4_e3->is_synced(base_pos) &&
                    cli_cpm_e3_ctrl.select(cfg.tree_max_nodes, std::min({cfg.spec_k, rem, 5}), std::max(cfg.tree_max_nodes, 6), cli_e3_tree, cli_e3_k);
                if (cli_e3_allow && cli_e3_k > 0 && cli_e3_tree >= 2) {
                    SpecTree tree {};
                    const int k_try = std::min({cli_e3_k, rem, 5});
                    const int max_n = std::min({cli_e3_tree, cfg.max_ctx - 3 - base_pos, SpecTree::kMaxNodes});
                    const int n_draft = q4_e3->draft_tree(next_id, k_try, tree, max_n, cfg.tree_branch_thresh, 0.12f);
                    if (n_draft > 0) {
                        const int B = tree.n_nodes;
                        turn_drafted += n_draft;
                        engine.begin_spec_verify_tree(B, tree.parents);
                        engine.step_batch(tree.tokens, B, 0);
                        ++turn_tgt_steps;
                        hist_ids.push_back(next_id);

                        int acc_nodes[SpecTree::kMaxNodes];
                        int n_acc_path = 0;
                        acc_nodes[n_acc_path++] = 0;
                        int cur = 0;
                        int32_t bonus = -1;
                        bool stopped = false;
                        while (true) {
                            const int32_t pred = cli_argmax(engine.batch_logits()[static_cast<size_t>(cur)]);
                            int matched = -1;
                            for (int ch = cur + 1; ch < B; ++ch) {
                                if (tree.parents[ch] == cur && tree.tokens[ch] == pred) { matched = ch; break; }
                            }
                            if (matched >= 0) {
                                acc_nodes[n_acc_path++] = matched;
                                ++turn_accepted;
                                hist_ids.push_back(pred);
                                cur = matched;
                                if (!emit_token(pred)) { stopped = true; break; }
                            } else {
                                bonus = pred;
                                break;
                            }
                        }
                        engine.commit_spec_verify_path(acc_nodes, n_acc_path);
                        const size_t tdim = static_cast<size_t>(engine.df2_n_taps()) * engine.config().n_embd;
                        std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                        int32_t gtoks[SpecTree::kMaxNodes];
                        for (int k = 0; k < n_acc_path; ++k) {
                            gtoks[k] = tree.tokens[acc_nodes[k]];
                            std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                        engine.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                        tdim * sizeof(float));
                        }
                        q4_e3->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                        cli_cpm_e3_ctrl.observe(std::max(0, n_acc_path - 1), k_try);
                        if (stopped) break;
                        next_id = (bonus >= 0) ? bonus : cli_argmax(engine.batch_logits()[static_cast<size_t>(cur)]);
                        continue;
                    }
                } else if (has_df2 && cfg.spec_k > 0 && rem > 0) {
                    int32_t cand[65];
                    cand[0] = next_id;
                    const int k_try = std::min({q4_df2->max_drafts(), cfg.spec_k, rem, 64});
                    const int n_draft = q4_df2->draft(next_id, base_pos, k_try, cand + 1, nullptr, cfg.draft_conf);
                    if (n_draft > 0) {
                        const int B = 1 + n_draft;
                        turn_drafted += n_draft;
                        engine.begin_spec_verify(B);
                        engine.step_batch(cand, B, 0);
                        ++turn_tgt_steps;
                        hist_ids.push_back(next_id);

                        int n_acc = 0;
                        int32_t bonus = -1;
                        bool stopped = false;
                        for (int j = 0; j < n_draft; ++j) {
                            const int32_t pred = cli_argmax(engine.batch_logits()[static_cast<size_t>(j)]);
                            if (pred == cand[j + 1]) {
                                ++n_acc;
                                ++turn_accepted;
                                hist_ids.push_back(pred);
                                if (!emit_token(pred)) { stopped = true; break; }
                            } else {
                                bonus = pred;
                                break;
                            }
                        }
                        engine.commit_spec_verify(1 + n_acc);
                        q4_df2->update_context(engine.batch_taps().data(), 1 + n_acc, base_pos);
                        if (stopped) break;
                        next_id = (bonus >= 0) ? bonus : cli_argmax(engine.batch_logits()[static_cast<size_t>(n_draft)]);
                        continue;
                    }
                } else if (has_ds && cfg.spec_k > 0 && rem > 0) {
                    std::vector<int32_t> drafts;
                    const int max_d = std::min({cfg.dspark_k, cpm_dspark->block_size(), rem});
                    cpm_dspark->draft(next_id, base_pos, engine, max_d, cfg.dspark_pmin, drafts);
                    if (!drafts.empty()) {
                        const int nd = static_cast<int>(drafts.size());
                        const int B = 1 + nd;
                        std::vector<int32_t> verify(static_cast<size_t>(B));
                        verify[0] = next_id;
                        for (int k = 0; k < nd; ++k) verify[static_cast<size_t>(1 + k)] = drafts[static_cast<size_t>(k)];
                        turn_drafted += nd;
                        engine.begin_spec_verify(B);
                        engine.step_batch(verify.data(), B, 0);
                        ++turn_tgt_steps;
                        hist_ids.push_back(next_id);

                        int n_acc = 0;
                        int32_t bonus = -1;
                        bool stopped = false;
                        for (int j = 0; j < nd; ++j) {
                            const int32_t pred = cli_argmax(engine.batch_logits()[static_cast<size_t>(j)]);
                            if (pred == drafts[static_cast<size_t>(j)]) {
                                ++n_acc;
                                ++turn_accepted;
                                hist_ids.push_back(pred);
                                if (!emit_token(pred)) { stopped = true; break; }
                            } else {
                                bonus = pred;
                                break;
                            }
                        }
                        engine.commit_spec_verify(1 + n_acc);
                        cpm_dspark->record_accepted(n_acc);
                        cpm_dspark->inject(engine.batch_taps().data(), 1 + n_acc, base_pos);
                        if (stopped) break;
                        next_id = (bonus >= 0) ? bonus : cli_argmax(engine.batch_logits()[static_cast<size_t>(nd)]);
                        continue;
                    }
                }
                engine.step(next_id, true);
                ++turn_tgt_steps;
                hist_ids.push_back(next_id);
                if (has_e3) q4_e3->commit_accepted(engine.last_tap().data(), &next_id, 1);
                else if (has_df2) q4_df2->update_context(engine.last_tap().data(), 1, base_pos);
                else if (has_ds) cpm_dspark->inject(engine.last_tap().data(), 1, base_pos);
                next_id = cli_argmax(engine.logits());
            } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine>) {
                const bool has_e3  = (q4_e3 && q4_e3->loaded());
                const bool has_df2 = (!has_e3 && q4_df2 && q4_df2->loaded());
                if (has_e3 && cfg.spec_k > 0 && rem > 0 && base_pos + 3 < cfg.max_ctx) {
                    SpecTree tree {};
                    const int k_try = std::min({cfg.spec_k, rem, 5, cfg.max_ctx - 3 - base_pos});
                    const int max_n = cfg.spec_tree
                        ? std::min({cfg.tree_max_nodes, cfg.max_ctx - 3 - base_pos, SpecTree::kMaxNodes})
                        : (k_try + 1);
                    const float b_th = cfg.spec_tree ? cfg.tree_branch_thresh : 1.05f;
                    const int n_draft = q4_e3->draft_tree(next_id, k_try, tree, max_n, b_th, 0.08f);
                    if (n_draft > 0) {
                        const int B = tree.n_nodes;
                        turn_drafted += n_draft;
                        if (cfg.spec_tree) engine.begin_spec_verify_tree(B, tree.parents);
                        engine.step_batch(tree.tokens, B, 0);
                        ++turn_tgt_steps;
                        hist_ids.push_back(next_id);

                        int acc_nodes[SpecTree::kMaxNodes];
                        int n_acc_path = 0;
                        acc_nodes[n_acc_path++] = 0;
                        int cur = 0;
                        int32_t bonus = -1;
                        bool stopped = false;
                        while (true) {
                            const int32_t pred = cli_argmax(engine.batch_logits()[static_cast<size_t>(cur)]);
                            int matched = -1;
                            for (int ch = cur + 1; ch < B; ++ch) {
                                if (tree.parents[ch] == cur && tree.tokens[ch] == pred) { matched = ch; break; }
                            }
                            if (matched >= 0) {
                                acc_nodes[n_acc_path++] = matched;
                                ++turn_accepted;
                                hist_ids.push_back(pred);
                                cur = matched;
                                if (!emit_token(pred)) { stopped = true; break; }
                            } else {
                                bonus = pred;
                                break;
                            }
                        }
                        if (cfg.spec_tree) {
                            engine.commit_spec_verify_path(acc_nodes, n_acc_path);
                            const size_t tdim = static_cast<size_t>(q4_e3->n_taps()) * engine.config().n_embd;
                            std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                            int32_t gtoks[SpecTree::kMaxNodes];
                            for (int k = 0; k < n_acc_path; ++k) {
                                gtoks[k] = tree.tokens[acc_nodes[k]];
                                std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                            engine.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                            tdim * sizeof(float));
                            }
                            q4_e3->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                        } else {
                            engine.truncate_kv(base_pos + n_acc_path);
                            q4_e3->commit_accepted(engine.batch_taps().data(), tree.tokens, n_acc_path);
                        }
                        if (stopped) break;
                        next_id = (bonus >= 0) ? bonus : cli_argmax(engine.batch_logits()[static_cast<size_t>(cur)]);
                        continue;
                    }
                } else if (has_df2 && cfg.spec_k > 0 && rem > 0) {
                    int32_t cand[65];
                    cand[0] = next_id;
                    const int k_try = std::min({q4_df2->max_drafts(), cfg.spec_k, rem, 64});
                    const int n_draft = q4_df2->draft(next_id, base_pos, k_try, cand + 1, nullptr, cfg.draft_conf);
                    if (n_draft > 0) {
                        const int B = 1 + n_draft;
                        turn_drafted += n_draft;
                        engine.step_batch(cand, B, 0);
                        ++turn_tgt_steps;
                        hist_ids.push_back(next_id);

                        int n_acc = 0;
                        int32_t bonus = -1;
                        bool stopped = false;
                        for (int j = 0; j < n_draft; ++j) {
                            const int32_t pred = cli_argmax(engine.batch_logits()[static_cast<size_t>(j)]);
                            if (pred == cand[j + 1]) {
                                ++n_acc;
                                ++turn_accepted;
                                hist_ids.push_back(pred);
                                if (!emit_token(pred)) { stopped = true; break; }
                            } else {
                                bonus = pred;
                                break;
                            }
                        }
                        engine.restore_batch_step(n_acc);
                        q4_df2->update_context(engine.batch_taps().data(), 1 + n_acc, base_pos);
                        if (stopped) break;
                        next_id = (bonus >= 0) ? bonus : cli_argmax(engine.batch_logits()[static_cast<size_t>(n_draft)]);
                        continue;
                    }
                }
                engine.step(next_id, true);
                ++turn_tgt_steps;
                hist_ids.push_back(next_id);
                if (has_e3) q4_e3->commit_accepted(engine.last_tap().data(), &next_id, 1);
                else if (has_df2) q4_df2->update_context(engine.last_tap().data(), 1, base_pos);
                next_id = cli_argmax(engine.logits());
            } else {
                // Inkling2Engine (DFlash2 or EAGLE-3 or Suffix-v5 or plain decode)
                const bool has_df2 = (q4_df2 && q4_df2->loaded());
                const bool has_eagle = (!has_df2 && ink_eagle && ink_eagle->loaded() && !cur_ink_hidden.empty());
                int32_t draft[24];
                int n_draft = 0;
                bool used_eagle = false;
                bool eagle_step0_committed = false;
                bool used_lookup = false;
                if (cfg.spec_k > 0 && rem > 0) {
                    if (has_df2) {
                        const int k_try = std::min({q4_df2->max_drafts(), cfg.spec_k, rem, 23});
                        n_draft = q4_df2->draft(next_id, base_pos, k_try, draft, nullptr, cfg.draft_conf);
                    } else if (has_eagle) {
                        const int k_try = std::min({6, cfg.spec_k, rem});
                        n_draft = ink_eagle->propose(cur_ink_hidden.data(), next_id, k_try, draft, pool, cfg.spec_min_p);
                        eagle_step0_committed = true;
                        used_eagle = (n_draft > 0);
                    } else if (cfg.lookup_max_t > 0) {
                        const int max_l = std::min({23, cfg.lookup_max_t, rem});
                        int mlen = 0;
                        n_draft = suffix.propose(hist_ids, next_id, max_l, draft, &mlen, 4);
                        used_lookup = (n_draft > 0);
                    }
                }
                if (n_draft > 0) {
                    int32_t verify[25];
                    verify[0] = next_id;
                    for (int j = 0; j < n_draft; ++j) verify[1 + j] = draft[j];
                    turn_drafted += n_draft;
                    engine.step_batch(verify, 1 + n_draft, 0);
                    ++turn_tgt_steps;
                    hist_ids.push_back(next_id);

                    int n_acc = 0;
                    int32_t bonus = -1;
                    bool stopped = false;
                    for (int j = 0; j < n_draft; ++j) {
                        const int32_t pred = cli_argmax(engine.batch_logits()[static_cast<size_t>(j)]);
                        if (pred == draft[j]) {
                            ++n_acc;
                            ++turn_accepted;
                            hist_ids.push_back(pred);
                            if (used_eagle) {
                                ink_eagle->feed_kv(engine.batch_hidden()[static_cast<size_t>(j)].data(), draft[j], pool);
                            }
                            if (!emit_token(pred)) {
                                stopped = true;
                                break;
                            }
                        } else {
                            cur_ink_hidden = engine.batch_hidden()[static_cast<size_t>(j)];
                            bonus = pred;
                            break;
                        }
                    }
                    engine.restore_batch_step(n_acc);
                    if (has_df2) {
                        q4_df2->update_context(engine.batch_taps().data(), n_acc + 1, base_pos);
                    }
                    if (used_lookup) suffix.note_accept(n_acc);
                    if (stopped) break;
                    if (bonus >= 0) {
                        next_id = bonus;
                    } else {
                        cur_ink_hidden = engine.batch_hidden()[static_cast<size_t>(n_draft)];
                        next_id = cli_argmax(engine.batch_logits()[static_cast<size_t>(n_draft)]);
                    }
                    continue;
                }
                if (has_eagle && !eagle_step0_committed) {
                    ink_eagle->feed_kv(cur_ink_hidden.data(), next_id, pool);
                }
                engine.step(next_id, true);
                ++turn_tgt_steps;
                hist_ids.push_back(next_id);
                if (has_df2) q4_df2->update_context(engine.last_tap().data(), 1, base_pos);
                cur_ink_hidden = engine.last_hidden();
                next_id = cli_argmax(engine.logits());
            }
        }
        pool.end_active();

        const double tg_s = std::max(1e-6, std::chrono::duration<double>(Clock::now() - tg0).count());
        const double turn_w = turn_energy.stop_avg_watts();
        has_prev_turn = true;

        // Update session totals
        ++total_turns;
        sess_pp_tok += P;
        sess_pp_s += pp_s;
        sess_tg_tok += turn_gen;
        sess_tg_s += tg_s;
        sess_spec_acc += turn_accepted;
        sess_spec_draft += turn_drafted;
        sess_tgt_steps += std::max(1, turn_tgt_steps);

        // Emit razor-sharp per-turn Telemetry HUD line
        TurnHudStats hud;
        hud.pp_tps = static_cast<double>(P) / pp_s;
        hud.pp_tokens = P;
        hud.tg_tps = static_cast<double>(turn_gen) / tg_s;
        hud.tg_tokens = turn_gen;
        hud.kv_used = engine.pos();
        hud.kv_max = cfg.max_ctx;
        hud.kv_k8v4 = cfg.kv_k8v4;
        hud.spec_accepted = turn_accepted;
        hud.spec_drafted = turn_drafted;
        hud.spec_tau = (turn_tgt_steps > 0) ? (static_cast<double>(turn_gen) / static_cast<double>(turn_tgt_steps)) : 1.0;
        hud.threads = pool.n_threads();
        hud.duty_pct = gov.last_effective_duty_pct();
        hud.isa_short = short_isa();
        hud.temp_c = read_cpu_temp_c();
        hud.power_w = (turn_w > 0.05) ? turn_w : read_live_power_w(false);
        hud.rss_mib = read_process_rss_mib();

        const std::string hud_line = format_hud_line(hud, use_ansi);
        std::printf("\n%s\n", hud_line.c_str());
        std::fflush(stdout);
    }

    return 0;
}

} // namespace qc
