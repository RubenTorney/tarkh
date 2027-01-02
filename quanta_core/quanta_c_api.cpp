// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#include "quanta_c_api.hpp"

#include "bpe.hpp"
#include "tarkh_container.hpp"
#include "gguf.hpp"
#include "http_server.hpp"
#include "inkling2.hpp"
#include "minicpm5.hpp"
#include "minicpm5_dspark.hpp"
#include "nanbeige.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_eagle3.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4exp.hpp"
#include "tarkh_steer.hpp"
#include "tarkh_telemetry.hpp"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <exception>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

// Verify 64-bit C-ABI struct layout matches Dart FFI `_QuantaEmbeddedConfigC` 1:1.
#if INTPTR_MAX == INT64_MAX
static_assert(offsetof(QuantaEmbeddedConfig, ple_path) == 80, "QuantaEmbeddedConfig ABI drift: ple_path");
static_assert(offsetof(QuantaEmbeddedConfig, hot_head_path) == 88, "QuantaEmbeddedConfig ABI drift: hot_head_path");
static_assert(offsetof(QuantaEmbeddedConfig, df2_vocab) == 96, "QuantaEmbeddedConfig ABI drift: df2_vocab");
static_assert(offsetof(QuantaEmbeddedConfig, moe_spec_budget) == 100, "QuantaEmbeddedConfig ABI drift: moe_spec_budget");
static_assert(offsetof(QuantaEmbeddedConfig, draft_conf) == 104, "QuantaEmbeddedConfig ABI drift: draft_conf");
static_assert(offsetof(QuantaEmbeddedConfig, kv_sparse_k) == 108, "QuantaEmbeddedConfig ABI drift: kv_sparse_k");
static_assert(sizeof(QuantaEmbeddedConfig) == 112, "QuantaEmbeddedConfig ABI drift: sizeof");
#endif

namespace {

struct EmbeddedRuntime {
    std::mutex lifecycle_mu;
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    std::atomic<bool> running{false};
    std::atomic<bool> stop_requested{false};
    std::atomic<int> bound_port{0};
    std::function<void()> stop_fn;
    std::string last_error;
    bool ready = false;
    bool failed = false;
};

EmbeddedRuntime & rt() {
    static EmbeddedRuntime inst;
    return inst;
}

static void stop_embedded_locked(EmbeddedRuntime & r) {
    r.stop_requested.store(true, std::memory_order_release);
    std::function<void()> fn;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        fn = r.stop_fn;
    }
    if (fn) fn();
    if (r.worker.joinable()) r.worker.join();
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.stop_fn = nullptr;
        r.ready = false;
    }
    r.running.store(false, std::memory_order_release);
    r.bound_port.store(0, std::memory_order_release);
}

static bool has_file_magic(const std::string & path, const char * magic, size_t len) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    char buf[16] = {};
    const ssize_t n = ::pread(fd, buf, len, 0);
    ::close(fd);
    return n == static_cast<ssize_t>(len) && std::memcmp(buf, magic, len) == 0;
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
        std::string found_tarkh_ple;
        while (struct dirent * ent = ::readdir(dp)) {
            const std::string name = ent->d_name;
            const std::string low = qc::telemetry_lower(name);
            if (low.size() > 6 && low.substr(low.size() - 6) == ".tarkh") {
                const std::string cand = path + "/" + name;
                if (has_tarkh_magic(cand)) {
                    if (low.find("ple") == std::string::npos) {
                        if (found_tarkh.empty()) found_tarkh = cand;
                    } else if (found_tarkh_ple.empty()) {
                        found_tarkh_ple = cand;
                    }
                }
            }
        }
        ::closedir(dp);
        if (!found_tarkh.empty()) return found_tarkh;
        return found_tarkh_ple;
    }
    return "";
}

static bool load_hot_vocab_shortlist(const std::string & path, std::vector<int32_t> & sl, int max_n = 32768) {
    sl.clear();
    if (path.empty()) return false;
    bool ok = qc::Qwen4Eagle3Drafter::load_shortlist_only(path, sl) ||
              qc::Eagle3Drafter::load_shortlist_only(path, sl) ||
              qc::tarkh::load_hot_vocab_bin(path, sl, max_n);
    if (ok && max_n > 0 && static_cast<int>(sl.size()) > max_n) {
        sl.resize(static_cast<size_t>(max_n));
    }
    return ok && !sl.empty();
}

static int attach_df2_hot_vocab(qc::Qwen4Dflash2Drafter & df2, const std::string & hot_path, int df2_vocab) {
    if (hot_path.empty() || !df2.loaded()) return 0;
    std::vector<int32_t> sl;
    if (load_hot_vocab_shortlist(hot_path, sl, df2_vocab > 0 ? df2_vocab : 32768)) {
        return df2.load_hot_vocab_ids(sl, df2_vocab);
    }
    return df2.load_hot_vocab(hot_path, df2_vocab);
}

// Strict iOS Jetsam anti-crash RAM guard + cross-platform max_safe_ram_ctx capper.
// On TARGET_OS_IPHONE:
//   - Refuses load with a clear human-readable error if model_file_bytes > 82% of os_proc_available_memory()
//     instead of letting iOS Jetsam SIGKILL the app.
//   - Safely caps max_ctx inside remaining Jetsam RAM headroom using exact KV bytes/token.
// Returns the safe max_ctx (> 0) on success, or -1 on Jetsam guard rejection (with err_out populated).
static int check_jetsam_and_cap_ctx(const char * arch_label,
                                    uint64_t model_file_bytes,
                                    uint64_t active_weights_bytes,
                                    uint64_t workspace_bytes,
                                    uint64_t kv_bytes_per_tok,
                                    int model_max_ctx,
                                    int requested_ctx,
                                    std::string & err_out) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const int clamped_req = std::max(512, std::min(requested_ctx, std::max(512, model_max_ctx)));

#if defined(__APPLE__) && TARGET_OS_IPHONE
    const uint64_t avail_bytes = static_cast<uint64_t>(os_proc_available_memory());
    if (avail_bytes > 0) {
        const uint64_t hard_limit = (avail_bytes * 82ULL) / 100ULL;
        if (model_file_bytes > hard_limit) {
            char msg[512];
            std::snprintf(
                msg, sizeof(msg),
                "iOS Jetsam memory guard: %s model requires %.2f GiB, exceeding 82%% of available app RAM "
                "(%.2f GiB free, safe limit %.2f GiB). Close background apps or select a smaller model/quantization.",
                arch_label,
                static_cast<double>(model_file_bytes) / kGiB,
                static_cast<double>(avail_bytes) / kGiB,
                static_cast<double>(hard_limit) / kGiB);
            err_out = msg;
            return -1;
        }
        const uint64_t ios_headroom = std::max<uint64_t>(512ULL * kMiB, (avail_bytes * 15ULL) / 100ULL);
        const uint64_t eff_weights = (active_weights_bytes > 0) ? active_weights_bytes : model_file_bytes;
        const uint64_t non_kv = ios_headroom + eff_weights + workspace_bytes;
        const uint64_t avail_kv = (avail_bytes > non_kv + 64ULL * kMiB) ? (avail_bytes - non_kv) : (64ULL * kMiB);
        int safe_ctx = std::max(512, model_max_ctx);
        if (kv_bytes_per_tok > 0) {
            const uint64_t raw_tokens = avail_kv / kv_bytes_per_tok;
            const uint64_t floored = (raw_tokens >= 1024ULL) ? ((raw_tokens / 1024ULL) * 1024ULL) : 512ULL;
            safe_ctx = std::clamp(
                static_cast<int>(std::min<uint64_t>(floored, static_cast<uint64_t>(INT_MAX))),
                512, std::max(512, model_max_ctx));
        }
        if (clamped_req > safe_ctx) {
            std::fprintf(stderr,
                "[tarkh-ios-jetsam] clamping ctx %d -> %d (arch=%s, avail=%.2f GiB, weights=%.2f GiB, kv=%.1f KiB/tok)\n",
                clamped_req, safe_ctx, arch_label,
                static_cast<double>(avail_bytes) / kGiB,
                static_cast<double>(eff_weights) / kGiB,
                static_cast<double>(kv_bytes_per_tok) / 1024.0);
        }
        return std::min(clamped_req, safe_ctx);
    }
#else
    (void)model_file_bytes;
    (void)kGiB;
    (void)err_out;
#endif

    uint64_t mem_tot_mib = 0, mem_avail_mib = 0, swap_tot_mib = 0, swap_used_mib = 0;
    double rss_mib = 0.0;
    qc::read_memory_telemetry(mem_tot_mib, mem_avail_mib, swap_tot_mib, swap_used_mib, rss_mib);
    if (mem_tot_mib > 0 && kv_bytes_per_tok > 0) {
        const uint64_t raw_weights = (active_weights_bytes > 0) ? active_weights_bytes : model_file_bytes;
        const bool is_tarkh_moe = arch_label &&
            (std::strcmp(arch_label, "qwen4_tarkh") == 0 ||
             std::strcmp(arch_label, "minicpm5_tarkh") == 0 ||
             std::strcmp(arch_label, "inkling2_tarkh") == 0);
        qc::KvRamBudgetInput kin;
        kin.total_ram_bytes = mem_tot_mib * kMiB;
        kin.active_weights_bytes = is_tarkh_moe ? qc::estimate_tarkh_moe_resident_weights(raw_weights) : raw_weights;
        kin.evictable_mmap_avail_bytes = is_tarkh_moe ? (mem_avail_mib * kMiB) : 0ULL;
        kin.workspace_bytes = workspace_bytes;
        kin.kv_bytes_per_token = kv_bytes_per_tok;
        kin.model_max_ctx = std::max(512, model_max_ctx);
        kin.min_ctx = 512;
#if defined(__ANDROID__)
        kin.is_android = true;
#else
        kin.is_android = false;
#endif
        const auto kbud = qc::compute_max_safe_ram_ctx(kin);
        if (clamped_req > kbud.max_safe_ram_ctx) {
            if (qc::tarkh_ctx_guard_enabled()) {
                std::fprintf(stderr,
                    "[tarkh-guard] clamping ctx %d -> %d (arch=%s, RAM=%llu MiB, MemAvail=%llu MiB, weights=%.0f MiB, kv=%.1f KiB/tok)\n",
                    clamped_req, kbud.max_safe_ram_ctx, arch_label,
                    static_cast<unsigned long long>(mem_tot_mib),
                    static_cast<unsigned long long>(mem_avail_mib),
                    static_cast<double>(kin.active_weights_bytes) / static_cast<double>(kMiB),
                    static_cast<double>(kv_bytes_per_tok) / 1024.0);
                return kbud.max_safe_ram_ctx;
            }
            std::fprintf(stderr,
                "[tarkh-guard] bypassed via TARKH_CTX_GUARD=0: keeping ctx=%d (arch=%s, max_safe_ram_ctx=%d)\n",
                clamped_req, arch_label, kbud.max_safe_ram_ctx);
        }
        return clamped_req;
    }
    (void)arch_label;
    return clamped_req;
}

template <typename ServerT>
static void run_embedded_server(ServerT & srv, int req_port, const char * label, EmbeddedRuntime & st) {
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.stop_requested.load(std::memory_order_acquire)) {
            if (!st.ready) {
                st.last_error = std::string("quanta_core ") + label + " server start cancelled";
                st.failed = true;
                st.ready = true;
                st.cv.notify_all();
            }
            return;
        }
        st.stop_fn = [&srv]() { srv.stop(); };
    }
    const int rc = srv.run("127.0.0.1", req_port, [&](int p) {
        std::lock_guard<std::mutex> lk(st.mu);
        st.bound_port.store(p, std::memory_order_release);
        st.running.store(true, std::memory_order_release);
        st.ready = true;
        st.cv.notify_all();
    });
    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.stop_fn = nullptr;
        st.running.store(false, std::memory_order_release);
        st.bound_port.store(0, std::memory_order_release);
        if (!st.ready) {
            st.last_error = std::string("quanta_core ") + label + " server failed to bind (rc=" + std::to_string(rc) + ")";
            st.failed = true;
            st.ready = true;
            st.cv.notify_all();
        }
    }
}

static std::string probe_tarkh_model_type(const std::string & tarkh_path) {
    const std::string fdir = qc::qwen4_tarkh_detail::dir_of_path(tarkh_path);
    const std::string cfg_path = fdir + "/config.json";
    qc::tarkh::TarkhFile probe_hdr(tarkh_path, /*verify_hashes=*/false);
    auto extract_mt = [](std::string_view cfg_txt) -> std::string {
        const qc::tarkh::JsonValue j = qc::tarkh::JsonParser(cfg_txt).parse();
        if (const auto * v = j.find("model_type"); v && v->is_string() && !v->sval.empty()) return v->sval;
        if (const auto * tc = j.find("text_config"); tc && tc->is_object()) {
            if (const auto * v = tc->find("model_type"); v && v->is_string() && !v->sval.empty()) return v->sval;
        }
        return {};
    };
    std::string raw_mt;
    if (probe_hdr.has_embedded_file("config.json")) {
        raw_mt = extract_mt(probe_hdr.embedded_file("config.json"));
    } else if (qc::qwen4_tarkh_detail::file_exists(cfg_path)) {
        raw_mt = extract_mt(qc::qwen4_tarkh_detail::read_text_file(cfg_path));
    }
    if (raw_mt.empty() && !probe_hdr.model_type().empty()) {
        raw_mt = probe_hdr.model_type();
    }
    if (raw_mt.empty()) {
        const qc::tarkh::JsonValue * jm = probe_hdr.meta_json().find("model");
        const qc::tarkh::JsonValue * jc = (jm && jm->is_object()) ? jm->find("config") : nullptr;
        const qc::tarkh::JsonValue * jmt = (jc && jc->is_object()) ? jc->find("model_type") : nullptr;
        if (jmt && jmt->is_string()) raw_mt = jmt->sval;
    }
    return raw_mt;
}

} // namespace

extern "C" {

QUANTA_API int32_t quanta_start_server_embedded(const QuantaEmbeddedConfig * cfg) {
    auto & r = rt();
    if (!cfg || !cfg->model_path || cfg->model_path[0] == '\0') {
        std::lock_guard<std::mutex> lk(r.mu);
        r.last_error = "quanta_start_server_embedded: model_path is required";
        return -1;
    }

    std::lock_guard<std::mutex> life_lk(r.lifecycle_mu);
    stop_embedded_locked(r);

    const std::string model_path = cfg->model_path;
    const std::string draft_path = (cfg->draft_path && cfg->draft_path[0]) ? cfg->draft_path : "";
    const std::string codec_spec = (cfg->codec_spec && cfg->codec_spec[0]) ? cfg->codec_spec : "full";
    const std::string alias = (cfg->alias && cfg->alias[0]) ? cfg->alias : "tarkh-local";
    const std::string api_key = (cfg->api_key && cfg->api_key[0]) ? cfg->api_key : "";
    const std::string ple_path = (cfg->ple_path && cfg->ple_path[0]) ? cfg->ple_path : "";
    const std::string hot_head_path = (cfg->hot_head_path && cfg->hot_head_path[0]) ? cfg->hot_head_path : "";
    const int req_port = std::max(0, static_cast<int>(cfg->port));
    const int threads = std::max(0, static_cast<int>(cfg->threads));
    const int cfg_df2_vocab = static_cast<int>(cfg->df2_vocab);
    const int cfg_moe_spec_budget = static_cast<int>(cfg->moe_spec_budget);
    const float cfg_draft_conf = cfg->draft_conf;
    const int cfg_kv_sparse_k = static_cast<int>(cfg->kv_sparse_k);
    const float raw_hot_head_tau = cfg->hot_head_tau;
    const int cfg_spec_k = static_cast<int>(cfg->spec_k);
    const int cfg_spec_tree = static_cast<int>(cfg->spec_tree);

    qc::EngineOptions opts;
    opts.max_ctx = (cfg->max_ctx > 0) ? cfg->max_ctx : 2048;
    opts.ple_cache_mib = (cfg->ple_cache_mib >= 0) ? cfg->ple_cache_mib : 16;
    opts.embd_cache_mib = (cfg->embd_cache_mib >= 0) ? cfg->embd_cache_mib : 4;
    opts.kv_k8v4 = (cfg->kv_k8v4 != 0);
    opts.hot_head_tau = (raw_hot_head_tau >= 0.0f) ? raw_hot_head_tau : 2.5f;
    opts.codec_spec = codec_spec;
    opts.ple_file = ple_path;
    opts.kv_sparse_k = (cfg_kv_sparse_k > 0) ? cfg_kv_sparse_k : 0;
    const bool codec_sliced = (qc::BpeTokenizer::parse_codec_mask(opts.codec_spec) != qc::BpeTokenizer::kScriptFull);
    if (opts.hot_head_tau > 0.0f || codec_sliced) opts.pack_lm_head = false;
    const int spec_k = (cfg_spec_k >= 0) ? cfg_spec_k : 5;
    const bool spec_tree = (cfg_spec_tree > 0);
    const float eff_draft_conf = (cfg_draft_conf > 0.0f) ? cfg_draft_conf : 0.35f;

    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.ready = false;
        r.failed = false;
        r.last_error.clear();
        r.stop_requested.store(false, std::memory_order_release);
        r.bound_port.store(0, std::memory_order_release);
    }

    r.worker = std::thread([=]() mutable {
        auto & st = rt();
        auto signal_fail = [&](const std::string & msg) {
            std::lock_guard<std::mutex> lk(st.mu);
            st.last_error = msg;
            st.failed = true;
            st.ready = true;
            st.running.store(false, std::memory_order_release);
            st.cv.notify_all();
        };
        try {
            constexpr uint64_t kMiB = 1024ULL * 1024ULL;

            // ================================================================
            // Path A: Native TARKH-VQ v1 (.tarkh) Flagship Stack
            // ================================================================
            const std::string tarkh_path = resolve_tarkh_model_path(model_path);
            if (!tarkh_path.empty()) {
                const std::string raw_mt = probe_tarkh_model_type(tarkh_path);
                if (raw_mt.empty()) {
                    signal_fail("TARKH: missing config.json / model_type in " + tarkh_path);
                    return;
                }
                const std::string mt = qc::telemetry_lower(raw_mt);
                const bool is_qwen4    = (mt.find("qwen4") != std::string::npos ||
                                          mt.find("qwen3_5_moe") != std::string::npos ||
                                          mt.find("minicpmo") != std::string::npos ||
                                          mt.find("minicpm_o") != std::string::npos);
                const bool is_minicpm5 = (mt.find("minicpm5") != std::string::npos);
                const bool is_inkling2 = (mt.find("inkling2") != std::string::npos);
                const bool is_nanbeige = (mt.find("nanbeige") != std::string::npos);

                qc::TarkhSteerRuntime steer_rt;
                auto attach_embedded_steer = [&](auto & target_eng, auto & target_srv, int hidden_size) {
                    const std::string sp = qc::TarkhSteerRuntime::discover_sidecar(tarkh_path);
                    if (sp.empty()) return;
                    try {
                        steer_rt.load(sp, hidden_size, /*verify_sha256=*/true);
                        steer_rt.set_enabled(false);
                        target_eng.set_steer(&steer_rt);
                        target_srv.set_steer_runtime(&steer_rt);
                    } catch (const std::exception & ex) {
                        std::fprintf(stderr, "[tarkh-steer] WARNING: ignoring embedded sidecar %s: %s\n", sp.c_str(), ex.what());
                    }
                };

                if (is_qwen4) {
                    const auto qprobe = qc::Qwen4ExpEngine::probe_tarkh_kv_metadata(tarkh_path);
                    const bool want_binkv = (opts.max_ctx >= 16384 && cfg_kv_sparse_k >= 0);
                    const int binkv_per_head = (qprobe.head_dim <= 128) ? 20 : 36;
                    const int qsa_extra = want_binkv
                        ? (qprobe.n_head_kv * binkv_per_head)
                        : ((opts.kv_sparse_k > 0) ? (4 * 34 + 34) : 0);
                    const int mf_env = qc::read_mflash_kv_env();
                    const uint64_t host_tot_mib = qc::read_quanta_pool_mem_info().total_bytes >> 20;
                    bool mf_auto = false;
#if defined(__ANDROID__) || defined(__linux__) || defined(__APPLE__)
                    // <=17 GiB covers 8/12/16 GB mobile devices & Raspberry Pi 5 16 GB; 32+ GB stays Full-RAM.
                    mf_auto = want_binkv && (opts.max_ctx >= 32768) &&
                              (host_tot_mib > 0 && host_tot_mib <= 17408ULL);
#endif
                    const bool mf_want = (mf_env != 0) && (mf_env == 1 || opts.kv_mflash || mf_auto);
                    uint64_t kv_ws_bytes = 384ULL * kMiB;
                    uint64_t kv_bpt = 0;
                    if (mf_want) {
                        const int env_hb = qc::read_mflash_hot_blocks_env();
                        const int eff_hb = (env_hb >= 8)
                            ? env_hb
                            : ((opts.kv_mflash_hot_blocks >= 8) ? opts.kv_mflash_hot_blocks : qc::MFlashKvStore::kDefaultHotBlocks);
                        const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(
                            qprobe.n_head_kv, qprobe.head_dim, opts.kv_k8v4);
                        kv_ws_bytes += static_cast<uint64_t>(qprobe.n_full) *
                                       static_cast<uint64_t>(eff_hb) *
                                       static_cast<uint64_t>(blk_stride);
                        kv_bpt = std::max<uint64_t>(
                            64ULL, static_cast<uint64_t>(qprobe.n_full) * static_cast<uint64_t>(qsa_extra));
                    } else {
                        kv_bpt = qc::compute_kv_bytes_per_token(
                            qprobe.n_full, qprobe.n_head_kv, qprobe.head_dim,
                            opts.kv_k8v4, /*is_fp16=*/false, qsa_extra);
                    }
                    std::string jerr;
                    const int safe_ctx = check_jetsam_and_cap_ctx(
                        "qwen4_tarkh", qprobe.file_bytes, qprobe.active_weights_bytes,
                        kv_ws_bytes, kv_bpt, qprobe.model_max_ctx, opts.max_ctx, jerr);
                    if (safe_ctx < 0) { signal_fail(jerr); return; }
                    if (st.stop_requested.load(std::memory_order_acquire)) { signal_fail("server start cancelled"); return; }
                    opts.max_ctx = safe_ctx;
                    opts.kv_ram_hot_tokens = safe_ctx;
                    opts.ple_file = ple_path;
                    // Auto-enable native K4V4 + O(1) Adaptive TARKH-BinKV Q4xK1 on Qwen4 & MiniCPM-o 5.5
                    // (matching Android EngineProcess.kt, Desktop tarkh_desktop, and Raspberry Pi 5).
                    if (opts.kv_k8v4) {
                        opts.kv_k4v4 = true;
                    }
                    if (opts.max_ctx >= 16384 && cfg_kv_sparse_k >= 0) {
                        opts.kv_binkv_q4 = true;
                        opts.kv_binkv = true;
                        opts.kv_binkv_adaptive = true;
                        if (opts.kv_sparse_k <= 0) opts.kv_sparse_k = 256;
                    }
                    opts.kv_mflash_disable = (mf_env == 0);
                    opts.kv_mflash = (mf_env != 0) &&
                        (mf_env == 1 || (mf_auto && opts.max_ctx >= 32768 && opts.kv_binkv_q4));
                    const bool is_o55_mt = (mt.find("minicpmo") != std::string::npos ||
                                            mt.find("minicpm_o") != std::string::npos ||
                                            mt.find("minicpm-o") != std::string::npos);
                    // Tarkh v2.5 alignment (Android/iOS/Desktop/Pi5):
                    // Qwen4 uses EMNLP Eq.4; compact MiniCPM-o 5.5 tiers (v2-XS/S/M, <11.5 GiB) use K=6 renorm
                    // (-25% MoE BW + lower KL on compact TVQ), while HQ v2-L (13.93 GiB) & v2-XL (22.66 GiB)
                    // preserve full native K=8 routing for audited HQ quality.
                    if (is_o55_mt) {
                        opts.moe_eq4 = false;
                        const std::string base_low = qc::telemetry_lower(
                            tarkh_path.find_last_of("/\\") == std::string::npos
                                ? tarkh_path
                                : tarkh_path.substr(tarkh_path.find_last_of("/\\") + 1));
                        const bool is_o55_hq = (qprobe.file_bytes >= 12348030976ULL) ||
                            base_low.find("-v2-l.") != std::string::npos ||
                            base_low.find("_v2_l.") != std::string::npos ||
                            base_low.find("-v2-xl.") != std::string::npos ||
                            base_low.find("_v2_xl.") != std::string::npos ||
                            base_low.find("-l.tarkh") != std::string::npos ||
                            base_low.find("-xl.tarkh") != std::string::npos;
                        if (!is_o55_hq) {
                            opts.moe_layer_k[0] = opts.moe_layer_k[1] = opts.moe_layer_k[2] = 6;
                        }
                    } else {
                        opts.moe_eq4 = true;
                    }
                    opts.moe_spec_budget = (cfg_moe_spec_budget > 0) ? cfg_moe_spec_budget : -1;
                    opts.hot_head_tau = (raw_hot_head_tau > 0.0f) ? raw_hot_head_tau : 0.0f;
                    opts.vk_decode_auto = (opts.compute_mode != "cpu") && !qc::env_tarkh_no_vk();
                    opts.vk_decode_disable = (opts.compute_mode == "cpu") || qc::env_tarkh_no_vk();

                    qc::ThreadPool pool(threads);
                    qc::Qwen4ExpEngine eng(tarkh_path, pool, opts, /*verify_hashes=*/false);
                    if (st.stop_requested.load(std::memory_order_acquire)) { signal_fail("server start cancelled"); return; }

                    if (!hot_head_path.empty() && opts.hot_head_tau > 0.0f) {
                        std::vector<int32_t> sl;
                        if (load_hot_vocab_shortlist(hot_head_path, sl, 32768)) {
                            eng.set_hot_head_tarkh(sl, opts.hot_head_tau, 16384, 32768);
                        }
                    }

                    qc::Qwen4Eagle3Drafter e3;
                    qc::Qwen4Dflash2Drafter df2;
                    qc::MiniCpm5DsparkDrafter q4_dspark;
                    qc::GgufFile mtp_aux;
                    qc::Qwen4MtpDrafter mtp;
                    if (!draft_path.empty() && spec_k > 0) {
                        auto emb_fn = [&eng](int32_t tid, float * dst) { eng.read_tok_embd(tid, dst); };
                        if (has_file_magic(draft_path, "DSPK0001", 8)) {
                            q4_dspark.load(draft_path, eng, pool, /*use_q4=*/true);
                        } else if (has_file_magic(draft_path, "QE3Q4001", 8)) {
                            if (e3.load(draft_path, eng.tok_embd_tensor(), eng.output_tensor(), pool, eng.max_ctx(), emb_fn)) {
                                eng.set_df2_taps(e3.tap_layers(), /*block_input=*/false);
                                if (opts.hot_head_tau > 0.0f && hot_head_path.empty() && !eng.vk_decode_active()) {
                                    eng.set_hot_head_tarkh(e3.shortlist(), opts.hot_head_tau, 16384, 32768);
                                }
                            }
                        } else if (has_file_magic(draft_path, "DF2P", 4)) {
                            const bool force_full = (cfg_df2_vocab < 0);
                            const int q4_df2_v = (cfg_df2_vocab > 0) ? cfg_df2_vocab : 0;
                            auto q4_head_fn = [&eng](int32_t tid, float * dst) { eng.decode_lm_head_row_tarkh(tid, dst); };
                            if (force_full) eng.ensure_tarkh_mtp_tensors(false, true);
                            if (df2.load(draft_path, eng.tok_embd_tensor(), eng.output_tensor(), pool, q4_df2_v, emb_fn, q4_head_fn, force_full)) {
                                eng.set_df2_taps(df2.tap_layers(), /*block_input=*/(eng.config().hc_count > 1));
                                if (!hot_head_path.empty() && !force_full) {
                                    attach_df2_hot_vocab(df2, hot_head_path, q4_df2_v > 0 ? q4_df2_v : 8192);
                                } else if (df2.has_embedded_shortlist()) {
                                    eng.set_exact_probe_ids(df2.embedded_shortlist());
                                    if (opts.hot_head_tau > 0.0f && hot_head_path.empty() && !eng.vk_decode_active()) {
                                        eng.set_hot_head_tarkh(df2.embedded_shortlist(), opts.hot_head_tau, 16384, 32768);
                                    }
                                }
                                if (df2.packed_draft_vocab() > 0) {
                                    df2.detach_output_w();
                                    eng.release_tarkh_mtp_out();
                                }
                                if (eng.vk_decode_active()) {
                                    df2.attach_vk_decode(&eng.vk_decode());
                                }
                            } else {
                                eng.release_tarkh_mtp_out();
                            }
                        } else if (has_file_magic(draft_path, "GGUF", 4)) {
                            mtp_aux.open(draft_path);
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
                            if (emb_t && out_t) {
                                mtp.load(draft_path, emb_t, out_t, pool, eng.max_ctx(),
                                         eng.config().rms_eps, eng.config().rope_theta, eng.config().n_rot,
                                         opts.mtp_draft_vocab, opts.mtp_k, hot_head_path);
                            }
                        }
                    }

                    qc::KvTelemetryInfo kv_tel;
                    kv_tel.max_safe_ram_ctx = eng.max_ctx();
                    kv_tel.kv_bytes_per_tok = kv_bpt;
                    kv_tel.kv_ram_mb = eng.kv_ram_bytes() / 1048576.0;
                    kv_tel.kv_spill_enabled = eng.paged_kv_enabled() || eng.mflash_kv_enabled();
                    kv_tel.kv_spill_dir = eng.mflash_kv_enabled() ? eng.mflash_kv_store().active_spill_dir() : "";
                    kv_tel.kv_hot_tokens = eng.mflash_kv_enabled() ? eng.mflash_kv_store().hot_tokens() : eng.max_ctx();

                    qc::Qwen4Vision srv_vision;
                    {
                        const bool is_o55_mt = (mt.find("minicpmo") != std::string::npos ||
                                                mt.find("minicpm_o") != std::string::npos ||
                                                mt.find("minicpm-o") != std::string::npos);
                        const auto slash = tarkh_path.find_last_of("/\\");
                        const std::string mdir = (slash == std::string::npos) ? "." : tarkh_path.substr(0, slash);
                        std::vector<std::string> scan_dirs = { mdir };
                        const auto pslash = mdir.find_last_of("/\\");
                        if (pslash != std::string::npos && pslash > 0) {
                            scan_dirs.push_back(mdir.substr(0, pslash));
                        }
                        std::string found_vis;
                        int best_sc = -1;
                        for (size_t di = 0; di < scan_dirs.size(); ++di) {
                            const std::string & sdir = scan_dirs[di];
                            const int dir_bonus = (di == 0) ? 10 : 0;
                            if (DIR * d = ::opendir(sdir.c_str())) {
                                while (struct dirent * ent = ::readdir(d)) {
                                    std::string fn = qc::telemetry_lower(ent->d_name);
                                    if (fn.size() < 6 || fn.substr(fn.size() - 5) != ".gguf") continue;
                                    if (is_o55_mt) {
                                        if (fn.find("minicpm") == std::string::npos) continue;
                                        if (fn.find("vision") == std::string::npos && fn.find("mmproj") == std::string::npos) continue;
                                        int sc = dir_bonus + ((fn.find("pad32") != std::string::npos) ? 45
                                                : ((fn.find("q8") != std::string::npos) ? 30 : 15));
                                        if (sc > best_sc) { best_sc = sc; found_vis = sdir + "/" + ent->d_name; }
                                    } else {
                                        if (fn.find("mmproj") == std::string::npos && fn.find("vision") == std::string::npos) continue;
                                        if (fn.find("minicpm") != std::string::npos) continue;
                                        if (fn.find("qwen4") == std::string::npos && fn.find("qwen3") == std::string::npos) continue;
                                        int sc = dir_bonus + ((fn.find("q8") != std::string::npos) ? 30 : 15);
                                        if (sc > best_sc) { best_sc = sc; found_vis = sdir + "/" + ent->d_name; }
                                    }
                                }
                                ::closedir(d);
                            }
                        }
                        if (!found_vis.empty()) {
                            try {
                                srv_vision.configure_lazy(found_vis, 0);
                                if (srv_vision.is_minicpmo5() != is_o55_mt) {
                                    srv_vision.clear_lazy();
                                }
                            } catch (...) {}
                        }
                    }

                    // Tarkh-Spec v3.2 Law #3 default: Official DSpark spec_k=3 pmin=0.55 (1 single hot_lm_head pass
                    // + -40% MoE verify BW -> +13-17% vs k=5); Qwen4 (HC=4) spec_k=7; MiniCPM-o DFlash2 spec_k=4.
                    const int eff_q4_k = (cfg_spec_k >= 0) ? spec_k
                                       : (q4_dspark.loaded() ? 3
                                          : (df2.loaded() ? (eng.config().hc_count > 1 ? 7 : 4) : spec_k));
                    const float eff_q4_conf = (cfg_draft_conf > 0.0f) ? cfg_draft_conf
                                            : (q4_dspark.loaded() ? 0.55f
                                               : (df2.loaded() ? 0.35f : eff_draft_conf));
                    qc::QuantaHttpServer<qc::Qwen4ExpEngine> srv(
                        eng, eng.tokenizer(), alias, eng.max_ctx(), api_key, "", nullptr, &pool,
                        eff_q4_k, 0.35f,
                        mtp.loaded() ? &mtp : nullptr,
                        opts.lookup_max_t,
                        df2.loaded() ? &df2 : nullptr,
                        eff_q4_conf, spec_tree, 4, 0.14f,
                        e3.loaded() ? &e3 : nullptr,
                        q4_dspark.loaded() ? &q4_dspark : nullptr, 3.0f,
                        srv_vision.loaded() ? &srv_vision : nullptr,
                        100, 0.0f, "max", kv_tel);
                    attach_embedded_steer(eng, srv, eng.config().n_embd);
                    run_embedded_server(srv, req_port, "Qwen4Exp (.tarkh)", st);
                    return;
                }

                if (is_minicpm5) {
                    const auto mprobe = qc::MiniCpm5Engine::probe_tarkh_kv_metadata(tarkh_path);
                    qc::MiniCpm5Options mopts;
                    mopts.max_ctx = opts.max_ctx;
                    // MiniCPM5 has NKV=2 (GQA-16) with NO QK-Norm: keep exact FP16 KV at <=16K
                    // (and MFlashKV-Q8 at >=32K), matching Android EngineProcess.kt & Desktop.
                    mopts.kv_k8v4 = false;
                    mopts.kv_k4v4 = false;
                    // Strictly 100% EXACT 0-drop routing on MiniCPM5 top-16 MoE — NEVER moe_spec_budget=20!
                    mopts.moe_spec_budget = 0;
                    mopts.hot_head_tau = (raw_hot_head_tau > 0.0f) ? raw_hot_head_tau : 0.0f;

                    const bool want_binkv = (mopts.max_ctx >= 8192 && cfg_kv_sparse_k >= 0);
                    const int bk_extra = want_binkv ? (mprobe.n_head_kv * ((mprobe.head_dim <= 128) ? 20 : 36)) : 0;
                    const int mf_env = qc::read_mflash_kv_env();
                    const uint64_t host_tot_mib = qc::read_quanta_pool_mem_info().total_bytes >> 20;
                    // <=17 GiB covers 8/12/16 GB mobile devices & Raspberry Pi 5 16 GB; 32+ GB stays Full-RAM.
                    const bool mf_auto = want_binkv && (mopts.max_ctx >= 32768) &&
                                         (host_tot_mib > 0 && host_tot_mib <= 17408ULL);
                    const bool mf_want = (mf_env != 0) && (mf_env == 1 || mf_auto);
                    uint64_t kv_ws_bytes = 320ULL * kMiB;
                    uint64_t kv_bpt = 0;
                    if (mf_want) {
                        const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(
                            mprobe.n_head_kv, mprobe.head_dim, mopts.kv_k8v4);
                        int auto_hb = qc::MFlashKvStore::kDefaultHotBlocks;
                        if (blk_stride > 0u && mprobe.n_full > 0) {
                            const size_t raw_hb = (112ULL * kMiB) / (static_cast<size_t>(mprobe.n_full) * blk_stride);
                            auto_hb = std::clamp(static_cast<int>((raw_hb / 64u) * 64u), 256, qc::MFlashKvStore::kDefaultHotBlocks);
                        }
                        const int env_hb = qc::read_mflash_hot_blocks_env();
                        const int eff_hb = (env_hb >= 8) ? env_hb : auto_hb;
                        kv_ws_bytes += static_cast<uint64_t>(mprobe.n_full) *
                                       static_cast<uint64_t>(eff_hb) *
                                       static_cast<uint64_t>(blk_stride);
                        kv_bpt = std::max<uint64_t>(
                            64ULL, static_cast<uint64_t>(mprobe.n_full) * static_cast<uint64_t>(bk_extra));
                    } else {
                        kv_bpt = qc::compute_kv_bytes_per_token(
                            mprobe.n_full, mprobe.n_head_kv, mprobe.head_dim,
                            mopts.kv_k8v4, /*is_fp16=*/!mopts.kv_k8v4, bk_extra);
                    }
                    std::string jerr;
                    const int safe_ctx = check_jetsam_and_cap_ctx(
                        "minicpm5_tarkh", mprobe.file_bytes, mprobe.active_weights_bytes,
                        kv_ws_bytes, kv_bpt, mprobe.model_max_ctx, mopts.max_ctx, jerr);
                    if (safe_ctx < 0) { signal_fail(jerr); return; }
                    if (st.stop_requested.load(std::memory_order_acquire)) { signal_fail("server start cancelled"); return; }
                    mopts.max_ctx = safe_ctx;
                    mopts.kv_ram_hot_tokens = safe_ctx;
                    if (mopts.max_ctx >= 8192 && cfg_kv_sparse_k >= 0) {
                        mopts.kv_binkv_q4 = true;
                        mopts.kv_binkv = true;
                        mopts.kv_binkv_adaptive = true;
                        mopts.kv_sparse_k = (cfg_kv_sparse_k > 0) ? cfg_kv_sparse_k : 256;
                    } else {
                        mopts.kv_sparse_k = (cfg_kv_sparse_k > 0) ? cfg_kv_sparse_k
                                          : ((cfg_kv_sparse_k == 0 && mopts.max_ctx >= 8192) ? 64 : 0);
                    }
                    mopts.kv_mflash_disable = (mf_env == 0);
                    mopts.kv_mflash = (mf_env != 0) &&
                        (mf_env == 1 || (mf_auto && mopts.max_ctx >= 32768 && mopts.kv_binkv_q4));

                    qc::ThreadPool pool(threads);
                    qc::MiniCpm5Engine cpm(tarkh_path, pool, mopts, /*verify_hashes=*/false);
                    if (st.stop_requested.load(std::memory_order_acquire)) { signal_fail("server start cancelled"); return; }

                    qc::Qwen4Eagle3Drafter cpm_e3;
                    qc::Qwen4Dflash2Drafter cpm_df2;
                    qc::MiniCpm5DsparkDrafter cpm_dspark;
                    if (!draft_path.empty() && spec_k > 0) {
                        auto emb_fn = [&cpm](int32_t tid, float * dst) { cpm.read_tok_embd_pub(tid, dst); };
                        if (has_file_magic(draft_path, "DSPK0001", 8) || has_file_magic(draft_path, "GGUF", 4)) {
                            cpm_dspark.load(draft_path, cpm, pool, /*use_q4=*/true);
                        } else if (has_file_magic(draft_path, "QE3Q4001", 8)) {
                            if (cpm_e3.load(draft_path, cpm.tok_embd_tensor(), cpm.lm_head_tensor(), pool, cpm.config().max_ctx, emb_fn)) {
                                cpm.set_dspark_taps(cpm_e3.tap_layers());
                                if (mopts.hot_head_tau > 0.0f && hot_head_path.empty()) {
                                    cpm.set_hot_head_tarkh(cpm_e3.shortlist(), mopts.hot_head_tau);
                                }
                            }
                        } else if (has_file_magic(draft_path, "DF2P", 4)) {
                            const bool force_full = (cfg_df2_vocab < 0);
                            const int cpm_df2_v = (cfg_df2_vocab > 0) ? cfg_df2_vocab : 0;
                            auto head_fn = [&cpm](int32_t row, float * dst) { cpm.decode_lm_head_row_tarkh(row, dst); };
                            if (cpm_df2.load(draft_path, nullptr, nullptr, pool, cpm_df2_v, emb_fn, head_fn, force_full)) {
                                cpm.set_dspark_taps(cpm_df2.tap_layers());
                                if (!hot_head_path.empty() && !force_full) {
                                    attach_df2_hot_vocab(cpm_df2, hot_head_path, cpm_df2_v > 0 ? cpm_df2_v : 12288);
                                } else if (cpm_df2.has_embedded_shortlist()) {
                                    cpm.set_exact_probe_ids(cpm_df2.embedded_shortlist());
                                }
                                if (!cpm_df2.has_packed_draft_head()) {
                                    const int take = (cpm_df2_v > 0) ? std::min(cpm_df2_v, cpm.config().vocab_size)
                                                                     : (force_full ? cpm.config().vocab_size : std::min(12288, cpm.config().vocab_size));
                                    std::vector<int32_t> seq_ids(static_cast<size_t>(take));
                                    for (int i = 0; i < take; ++i) seq_ids[static_cast<size_t>(i)] = i;
                                    cpm_df2.load_hot_vocab_ids(seq_ids, take);
                                }
                            }
                        }
                    }
                    if (!hot_head_path.empty() && mopts.hot_head_tau > 0.0f) {
                        std::vector<int32_t> sl;
                        if (load_hot_vocab_shortlist(hot_head_path, sl, 32768)) {
                            cpm.set_hot_head_tarkh(sl, mopts.hot_head_tau);
                        }
                    }

                    qc::KvTelemetryInfo kv_tel;
                    kv_tel.max_safe_ram_ctx = cpm.config().max_ctx;
                    kv_tel.kv_bytes_per_tok = kv_bpt;
                    kv_tel.kv_ram_mb = cpm.kv_ram_bytes() / 1048576.0;
                    kv_tel.kv_spill_enabled = cpm.paged_kv_enabled() || cpm.mflash_kv_enabled();
                    kv_tel.kv_spill_dir = cpm.mflash_kv_enabled() ? cpm.mflash_kv_store().active_spill_dir() : "";
                    kv_tel.kv_hot_tokens = cpm.mflash_kv_enabled() ? cpm.mflash_kv_store().hot_tokens() : cpm.config().max_ctx;

                    // EAGLE-3 uses tree_max_nodes=4 / spec_k=3 on arm64_i8mm (2 exact SMMLA pairs -> 46+ tok/s, with
                    // automatic Eagle3AdaptiveCtrl B=6 turbo-burst & B=1 zero-regression guard) and 5/4 on SDOT/SBC.
                    const auto & cpm_prof = qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/false);
                    const bool cpm_i8mm = (cpm_prof.cpu_isa == "arm64_i8mm");
                    const int eff_k = cpm_dspark.loaded()
                        ? std::min(spec_k > 0 ? spec_k : 4, cpm_dspark.block_size())
                        : (cpm_e3.loaded() ? std::min(spec_k, cpm_i8mm ? 3 : 4) : spec_k);
                    const bool cpm_spec_tree = (cfg_spec_tree > 0) ? true
                                             : ((cfg_spec_tree < 0) ? false : cpm_e3.loaded());
                    const int cpm_tree_nodes = cpm_i8mm ? 4 : 5;
                    const float cpm_draft_conf = cpm_dspark.loaded()
                        ? (eff_draft_conf > 0.0f ? eff_draft_conf : 0.40f)
                        : eff_draft_conf;
                    qc::QuantaHttpServer<qc::MiniCpm5Engine> srv(
                        cpm, cpm.tokenizer(), alias, cpm.config().max_ctx, api_key, "", nullptr, &pool,
                        eff_k, 0.50f, nullptr, opts.lookup_max_t,
                        cpm_df2.loaded() ? &cpm_df2 : nullptr, cpm_draft_conf,
                        cpm_spec_tree, cpm_tree_nodes, 0.14f,
                        cpm_e3.loaded() ? &cpm_e3 : nullptr,
                        cpm_dspark.loaded() ? &cpm_dspark : nullptr, 3.0f, nullptr,
                        100, 0.0f, "max", kv_tel);
                    attach_embedded_steer(cpm, srv, cpm.config().n_embd);
                    run_embedded_server(srv, req_port, "MiniCPM5 (.tarkh)", st);
                    return;
                }

                if (is_inkling2) {
                    const auto iprobe = qc::Inkling2Engine::probe_tarkh_kv_metadata(tarkh_path);
                    const uint64_t swa_fixed = qc::compute_inkling_fixed_swa_kv_bytes(
                        iprobe.n_swa_layers, iprobe.n_swa, iprobe.n_head_kv, iprobe.head_dim);
                    const bool want_binkv = (opts.max_ctx >= 16384 && cfg_kv_sparse_k >= 0);
                    const int bk_extra = want_binkv ? (iprobe.n_head_kv * ((iprobe.head_dim <= 128) ? 20 : 36)) : 0;
                    const int mf_env = qc::read_mflash_kv_env();
                    const uint64_t host_tot_mib = qc::read_quanta_pool_mem_info().total_bytes >> 20;
                    // <=17 GiB covers 8/12/16 GB mobile devices & Raspberry Pi 5 16 GB; 32+ GB stays Full-RAM.
                    const bool mf_auto = want_binkv && (opts.max_ctx >= 32768) &&
                                         (host_tot_mib > 0 && host_tot_mib <= 17408ULL);
                    const bool mf_want = (mf_env != 0) && (mf_env == 1 || mf_auto);
                    uint64_t kv_ws_bytes = 256ULL * kMiB + swa_fixed;
                    uint64_t kv_bpt = 0;
                    if (mf_want && iprobe.n_full > 0) {
                        const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(
                            iprobe.n_head_kv, iprobe.head_dim, /*k8v4=*/false);
                        const int auto_hb_raw = (blk_stride > 0u)
                            ? static_cast<int>((96ULL * kMiB) / (static_cast<size_t>(iprobe.n_full) * blk_stride))
                            : 256;
                        const int auto_hb = std::clamp(((auto_hb_raw + 4) / 8) * 8, 64, 512);
                        const int env_hb = qc::read_mflash_hot_blocks_env();
                        const int eff_hb = (env_hb >= 8) ? env_hb : auto_hb;
                        kv_ws_bytes += static_cast<uint64_t>(iprobe.n_full) *
                                       static_cast<uint64_t>(eff_hb) *
                                       static_cast<uint64_t>(blk_stride);
                        kv_bpt = std::max<uint64_t>(
                            64ULL, static_cast<uint64_t>(iprobe.n_full) * static_cast<uint64_t>(bk_extra));
                    } else {
                        kv_bpt = qc::compute_kv_bytes_per_token(
                            iprobe.n_full, iprobe.n_head_kv, iprobe.head_dim,
                            /*kv_k8v4=*/false, /*is_fp16=*/false, bk_extra);
                    }
                    std::string jerr;
                    const int safe_ctx = check_jetsam_and_cap_ctx(
                        "inkling2_tarkh", iprobe.file_bytes, iprobe.active_weights_bytes,
                        kv_ws_bytes, kv_bpt, iprobe.model_max_ctx, opts.max_ctx, jerr);
                    if (safe_ctx < 0) { signal_fail(jerr); return; }
                    if (st.stop_requested.load(std::memory_order_acquire)) { signal_fail("server start cancelled"); return; }
                    opts.max_ctx = safe_ctx;
                    if (opts.max_ctx >= 16384 && cfg_kv_sparse_k >= 0) {
                        opts.kv_binkv_q4 = true;
                        opts.kv_binkv = true;
                        if (opts.kv_sparse_k <= 0) opts.kv_sparse_k = 256;
                    }
                    opts.kv_mflash_disable = (mf_env == 0);
                    opts.kv_mflash = (mf_env != 0) &&
                        (mf_env == 1 || (mf_auto && opts.max_ctx >= 32768 && opts.kv_binkv_q4));
                    // Inkling-2-Mini .tarkh: EXACT K=8 routing — NEVER loop_k_sched!
                    std::memset(opts.loop_k_sched, 0, sizeof(opts.loop_k_sched));
                    opts.override_k = 0;
                    opts.moe_spec_budget = (cfg_moe_spec_budget > 0) ? cfg_moe_spec_budget
                                         : (cfg_moe_spec_budget < 0 ? 0 : 14);
                    opts.hot_head_tau = (raw_hot_head_tau > 0.0f) ? raw_hot_head_tau : 0.0f;

                    qc::ThreadPool pool(threads);
                    qc::Inkling2Engine eng(tarkh_path, pool, opts, /*verify_hashes=*/false);
                    if (st.stop_requested.load(std::memory_order_acquire)) { signal_fail("server start cancelled"); return; }

                    qc::Qwen4Dflash2Drafter ink_df2;
                    qc::Eagle3Drafter eagle;
                    if (!draft_path.empty() && spec_k > 0) {
                        auto head_fn = [&eng](int32_t row, float * dst) { eng.decode_lm_head_row_tarkh(row, dst); };
                        if (has_file_magic(draft_path, "DF2P", 4)) {
                            const bool force_full = (cfg_df2_vocab < 0);
                            const int ink_df2_v = (cfg_df2_vocab > 0) ? cfg_df2_vocab : 0;
                            auto emb_fn = [&eng](int32_t tid, float * dst) { eng.read_tok_embd_normed_tarkh(tid, dst); };
                            if (ink_df2.load(draft_path, nullptr, nullptr, pool, ink_df2_v, emb_fn, head_fn, force_full)) {
                                eng.set_df2_taps(ink_df2.tap_layers());
                                int hot_packed = ink_df2.packed_draft_vocab();
                                if (!hot_head_path.empty() && !force_full) {
                                    hot_packed = attach_df2_hot_vocab(ink_df2, hot_head_path, ink_df2_v > 0 ? ink_df2_v : 12288);
                                } else if (ink_df2.has_embedded_shortlist()) {
                                    eng.set_exact_probe_ids(ink_df2.embedded_shortlist());
                                }
                                if (hot_packed <= 0 && !ink_df2.has_packed_draft_head()) {
                                    const int take = (ink_df2_v > 0) ? std::min(ink_df2_v, eng.config().n_vocab) : eng.config().n_vocab;
                                    std::vector<int32_t> seq_ids(static_cast<size_t>(take));
                                    for (int i = 0; i < take; ++i) seq_ids[static_cast<size_t>(i)] = i;
                                    ink_df2.load_hot_vocab_ids(seq_ids, take);
                                }
                            }
                        } else if (has_file_magic(draft_path, "QE3M0001", 8)) {
                            auto raw_emb_fn = [&eng](int32_t tid, float * dst) { eng.read_tok_embd_tarkh(tid, dst); };
                            if (eagle.load_tarkh(draft_path, raw_emb_fn, eng.tok_norm_ptr(), head_fn, pool, eng.max_ctx())) {
                                if (opts.hot_head_tau > 0.0f && hot_head_path.empty()) {
                                    eng.set_hot_head(eagle.shortlist(), opts.hot_head_tau);
                                }
                            }
                        }
                    }
                    if (!hot_head_path.empty() && opts.hot_head_tau > 0.0f) {
                        std::vector<int32_t> sl;
                        if (load_hot_vocab_shortlist(hot_head_path, sl, 32768)) {
                            eng.set_hot_head(sl, opts.hot_head_tau);
                        }
                    }

                    qc::KvTelemetryInfo kv_tel;
                    kv_tel.max_safe_ram_ctx = eng.max_ctx();
                    kv_tel.kv_bytes_per_tok = kv_bpt;
                    kv_tel.kv_ram_mb = eng.kv_ram_bytes() / 1048576.0;
                    kv_tel.kv_spill_enabled = eng.mflash_kv_enabled();
                    kv_tel.kv_spill_dir = eng.mflash_kv_enabled() ? eng.mflash_kv_store().active_spill_dir() : "";
                    kv_tel.kv_hot_tokens = eng.mflash_kv_enabled() ? eng.mflash_kv_store().hot_tokens() : eng.max_ctx();

                    const int eff_ink_k = (cfg_spec_k >= 0) ? spec_k
                                        : (ink_df2.loaded() ? (qc::detect_arm64_4core_sbc() ? 5 : 7) : spec_k);
                    qc::QuantaHttpServer<qc::Inkling2Engine> srv(
                        eng, eng.tokenizer(), alias, eng.max_ctx(), api_key, "",
                        eagle.loaded() ? &eagle : nullptr, &pool,
                        eff_ink_k, 0.45f, nullptr, opts.lookup_max_t,
                        ink_df2.loaded() ? &ink_df2 : nullptr, eff_draft_conf,
                        false, 12, 0.14f, nullptr, nullptr, 3.0f, nullptr,
                        100, 0.0f, "max", kv_tel);
                    attach_embedded_steer(eng, srv, eng.config().n_embd);
                    run_embedded_server(srv, req_port, "Inkling2 (.tarkh)", st);
                    return;
                }

                if (is_nanbeige) {
                    const auto nprobe = qc::NanbeigeEngine::probe_tarkh_kv_metadata(tarkh_path);
                    const bool want_binkv = (opts.max_ctx >= 16384 && cfg_kv_sparse_k >= 0);
                    const int bk_extra = want_binkv ? (nprobe.n_head_kv * ((nprobe.head_dim <= 128) ? 20 : 36)) : 0;
                    const int mf_env = qc::read_mflash_kv_env();
                    const uint64_t host_tot_mib = qc::read_quanta_pool_mem_info().total_bytes >> 20;
                    // <=17 GiB covers 8/12/16 GB mobile devices & Raspberry Pi 5 16 GB; 32+ GB stays Full-RAM.
                    const bool mf_auto = want_binkv && (opts.max_ctx >= 32768) &&
                                         (host_tot_mib > 0 && host_tot_mib <= 17408ULL);
                    const bool mf_want = (mf_env != 0) && (mf_env == 1 || mf_auto);
                    uint64_t kv_ws_bytes = 320ULL * kMiB;
                    uint64_t kv_bpt = 0;
                    if (mf_want) {
                        const size_t blk_stride = qc::MFlashKvStore::compute_block_stride_bytes(
                            nprobe.n_head_kv, nprobe.head_dim, opts.kv_k8v4);
                        const size_t denom = std::max<size_t>(1u, static_cast<size_t>(nprobe.n_full) * blk_stride);
                        int auto_hb = static_cast<int>((96ULL * kMiB + denom / 2u) / denom);
                        auto_hb = std::max(32, std::min(512, ((auto_hb + 7) / 8) * 8));
                        const int env_hb = qc::read_mflash_hot_blocks_env();
                        const int eff_hb = (env_hb >= 8) ? env_hb : auto_hb;
                        kv_ws_bytes += static_cast<uint64_t>(nprobe.n_full) *
                                       static_cast<uint64_t>(eff_hb) *
                                       static_cast<uint64_t>(blk_stride);
                        kv_bpt = std::max<uint64_t>(
                            64ULL, static_cast<uint64_t>(nprobe.n_full) * static_cast<uint64_t>(bk_extra));
                    } else {
                        kv_bpt = qc::compute_kv_bytes_per_token(
                            nprobe.n_full, nprobe.n_head_kv, nprobe.head_dim,
                            opts.kv_k8v4, /*is_fp16=*/false, bk_extra);
                    }
                    std::string jerr;
                    const int safe_ctx = check_jetsam_and_cap_ctx(
                        "nanbeige_tarkh", nprobe.file_bytes, nprobe.active_weights_bytes,
                        kv_ws_bytes, kv_bpt, nprobe.model_max_ctx, opts.max_ctx, jerr);
                    if (safe_ctx < 0) { signal_fail(jerr); return; }
                    if (st.stop_requested.load(std::memory_order_acquire)) { signal_fail("server start cancelled"); return; }
                    opts.max_ctx = safe_ctx;
                    opts.kv_ram_hot_tokens = safe_ctx;
                    if (opts.max_ctx >= 16384 && cfg_kv_sparse_k >= 0) {
                        opts.kv_binkv_q4 = true;
                        opts.kv_binkv = true;
                        if (opts.kv_sparse_k <= 0) opts.kv_sparse_k = 256;
                    }
                    opts.kv_mflash_disable = (mf_env == 0);
                    opts.kv_mflash = (mf_env != 0) &&
                        (mf_env == 1 || (mf_auto && opts.max_ctx >= 32768 && opts.kv_binkv_q4));
                    opts.hot_head_tau = (raw_hot_head_tau > 0.0f) ? raw_hot_head_tau : 0.0f;

                    qc::ThreadPool pool(threads);
                    qc::NanbeigeEngine nb(tarkh_path, pool, opts, /*verify_hashes=*/false);
                    if (st.stop_requested.load(std::memory_order_acquire)) { signal_fail("server start cancelled"); return; }

                    if (!hot_head_path.empty() && opts.hot_head_tau > 0.0f) {
                        std::vector<int32_t> sl;
                        if (load_hot_vocab_shortlist(hot_head_path, sl, 32768)) {
                            nb.set_hot_head_tarkh(sl, opts.hot_head_tau, 16384, 32768);
                        }
                    }

                    qc::Qwen4Dflash2Drafter nb_df2;
                    if (!draft_path.empty() && spec_k > 0 && has_file_magic(draft_path, "DF2P", 4)) {
                        nb.ensure_tarkh_drafter_tensors(true, true);
                        const bool force_full = (cfg_df2_vocab < 0);
                        const int nb_df2_v = (cfg_df2_vocab > 0) ? cfg_df2_vocab : 0;
                        auto emb_fn = [&nb](int32_t tid, float * dst) { nb.read_tok_embd(tid, dst); };
                        if (nb_df2.load(draft_path, nb.tok_embd_tensor(), nb.output_tensor(), pool, nb_df2_v, emb_fn, {}, force_full)) {
                            // Nanbeige DFLASH-2 MUST use output tap (blk_in = false)!
                            nb.set_df2_taps(nb_df2.tap_layers(), /*block_input=*/false);
                            if (!hot_head_path.empty() && !force_full) {
                                attach_df2_hot_vocab(nb_df2, hot_head_path, nb_df2_v > 0 ? nb_df2_v : 8192);
                            } else if (nb_df2.has_embedded_shortlist()) {
                                nb.set_exact_probe_ids(nb_df2.embedded_shortlist());
                            }
                            if (nb_df2.packed_draft_vocab() > 0) {
                                nb_df2.detach_output_w();
                                nb.release_tarkh_mtp_out();
                            }
                        } else {
                            nb.release_tarkh_mtp_out();
                        }
                    }

                    qc::KvTelemetryInfo kv_tel;
                    kv_tel.max_safe_ram_ctx = nb.config().max_ctx;
                    kv_tel.kv_bytes_per_tok = kv_bpt;
                    kv_tel.kv_ram_mb = nb.kv_ram_bytes() / 1048576.0;
                    kv_tel.kv_spill_enabled = nb.paged_kv_enabled() || nb.mflash_kv_enabled();
                    kv_tel.kv_spill_dir = nb.mflash_kv_enabled() ? nb.mflash_kv_store().active_spill_dir() : "";
                    kv_tel.kv_hot_tokens = nb.mflash_kv_enabled() ? nb.mflash_kv_store().hot_tokens() : nb.config().max_ctx;

                    qc::QuantaHttpServer<qc::NanbeigeEngine> srv(
                        nb, nb.tokenizer(), alias, nb.config().max_ctx, api_key, "", nullptr, &pool,
                        spec_k, 0.50f, nullptr, opts.lookup_max_t,
                        nb_df2.loaded() ? &nb_df2 : nullptr, eff_draft_conf, false,
                        12, 0.14f, nullptr, nullptr, 3.0f, nullptr,
                        100, 0.0f, "max", kv_tel);
                    attach_embedded_steer(nb, srv, nb.config().n_embd);
                    run_embedded_server(srv, req_port, "Nanbeige (.tarkh)", st);
                    return;
                }

                signal_fail("TARKH: unsupported model_type '" + raw_mt +
                            "' (supported: qwen4, minicpm5, inkling2, nanbeige)");
                return;
            }

            // ================================================================
            // Path B: Legacy GGUF Model Fallback (with iOS Jetsam RAM Guard)
            // ================================================================
            qc::GgufFile gguf;
            gguf.open(model_path);
            const std::string arch = gguf.get_str("general.architecture");

#if defined(__APPLE__) && TARGET_OS_IPHONE
            {
                const uint64_t avail_bytes = static_cast<uint64_t>(os_proc_available_memory());
                const uint64_t file_bytes = static_cast<uint64_t>(gguf.file_size());
                if (avail_bytes > 0 && file_bytes > (avail_bytes * 82ULL) / 100ULL && arch != "minicpm5_moe") {
                    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
                    char msg[512];
                    std::snprintf(
                        msg, sizeof(msg),
                        "iOS Jetsam memory guard: GGUF model (%s, %.2f GiB) exceeds 82%% of available app RAM "
                        "(%.2f GiB free, safe limit %.2f GiB). Close background apps or use a smaller model.",
                        arch.empty() ? "unknown" : arch.c_str(),
                        static_cast<double>(file_bytes) / kGiB,
                        static_cast<double>(avail_bytes) / kGiB,
                        static_cast<double>((avail_bytes * 82ULL) / 100ULL) / kGiB);
                    signal_fail(msg);
                    return;
                }
            }
#endif

            int cpm_lru_mib = 0;
            if (arch == "minicpm5_moe") {
                size_t avail_mib = 0;
#if defined(__APPLE__) && TARGET_OS_IPHONE
                avail_mib = static_cast<size_t>(os_proc_available_memory() / (1024u * 1024u));
#elif defined(__APPLE__)
                uint64_t mem_b = 0;
                size_t sz = sizeof(mem_b);
                if (sysctlbyname("hw.memsize", &mem_b, &sz, nullptr, 0) == 0) {
                    avail_mib = static_cast<size_t>((mem_b * 70u / 100u) / (1024u * 1024u));
                }
#endif
                const size_t file_mib = gguf.file_size() / (1024u * 1024u);
                if (avail_mib > 0 && file_mib * 10u > avail_mib * 7u) {
                    const size_t target = (avail_mib > 1600u) ? ((avail_mib * 55u) / 100u - 700u) : 1024u;
                    cpm_lru_mib = static_cast<int>(std::max<size_t>(1024u, std::min<size_t>(4096u, target)));
                }
            }
            if (!(arch == "minicpm5_moe" && cpm_lru_mib > 0)) {
                gguf.advise_inkling_memory(/*prefault_dense=*/true, /*lock_ram=*/false);
            }
            qc::ThreadPool pool(threads);
            qc::BpeTokenizer tok;
            tok.load(gguf);

            if (arch == "minicpm5_moe") {
                qc::MiniCpm5Options mopts;
                mopts.max_ctx = opts.max_ctx;
                mopts.expert_cache_mib = cpm_lru_mib;
                mopts.prefetch_k = 16;
                mopts.io_threads = 2;
                mopts.embd_cache_mib = opts.embd_cache_mib;
                mopts.codec_spec = opts.codec_spec;
                mopts.hot_head_tau = opts.hot_head_tau;
                mopts.moe_spec_budget = 0;
                mopts.kv_k8v4 = opts.kv_k8v4;
                mopts.kv_sparse_k = (cfg_kv_sparse_k > 0) ? cfg_kv_sparse_k
                                  : ((cfg_kv_sparse_k == 0 && mopts.max_ctx >= 8192) ? 64 : 0);
                if (mopts.expert_cache_mib > 0) {
                    const size_t slash = model_path.find_last_of('/');
                    const std::string dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
                    const std::string cand = dir + "/MiniCPM5-15B-A2_5B-expert_prefetch_predictor.safetensors";
                    if (::access(cand.c_str(), R_OK) == 0) mopts.prefetch_pred_path = cand;
                }
                qc::MiniCpm5Engine cpm(gguf, pool, mopts);
                cpm.configure_codec(tok);
                qc::MiniCpm5DsparkDrafter dspark;
                if (spec_k > 0) {
                    std::string dsp = draft_path;
                    if (dsp.empty()) {
                        const size_t slash = model_path.find_last_of('/');
                        const std::string dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
                        const std::string cand = dir + "/MiniCPM5-15B-A2.5B-DSpark.gguf";
                        if (::access(cand.c_str(), R_OK) == 0) dsp = cand;
                    }
                    if (!dsp.empty()) {
                        dspark.load(dsp, cpm, pool, /*use_q4=*/ (cpm_lru_mib > 0));
                    }
                }
                const int eff_k = dspark.loaded() ? std::min(spec_k, dspark.block_size()) : spec_k;
                qc::QuantaHttpServer<qc::MiniCpm5Engine> srv(
                    cpm, tok, alias, mopts.max_ctx, api_key, "", nullptr, &pool,
                    eff_k, 0.50f, nullptr, opts.lookup_max_t, nullptr, eff_draft_conf,
                    false, 5, 0.14f, nullptr, dspark.loaded() ? &dspark : nullptr);
                run_embedded_server(srv, req_port, "MiniCPM5", st);
            } else if (arch == "qwen4exp") {
                if (cfg_moe_spec_budget > 0) opts.moe_spec_budget = cfg_moe_spec_budget;
                qc::Qwen4ExpEngine q4(gguf, pool, opts);
                if (codec_sliced) q4.init_script_codec(tok, opts.codec_spec);

                qc::Qwen4Eagle3Drafter e3;
                qc::Qwen4Dflash2Drafter df2;
                qc::Qwen4MtpDrafter mtp;
                if (!draft_path.empty() && spec_k > 0) {
                    auto emb_fn = [&q4](int32_t tid, float * dst) { q4.read_tok_embd(tid, dst); };
                    if (has_file_magic(draft_path, "QE3Q4001", 8)) {
                        if (e3.load(draft_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, opts.max_ctx, emb_fn)) {
                            q4.set_df2_taps(e3.tap_layers(), false);
                        }
                    } else if (has_file_magic(draft_path, "DF2P", 4)) {
                        const int v = (cfg_df2_vocab > 0) ? cfg_df2_vocab : 32768;
                        if (df2.load(draft_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, v, emb_fn)) {
                            q4.set_df2_taps(df2.tap_layers(), q4.config().hc_count > 1);
                            attach_df2_hot_vocab(df2, hot_head_path, v);
                        }
                    } else {
                        mtp.load(draft_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, opts.max_ctx,
                                 q4.config().rms_eps, q4.config().rope_theta, q4.config().n_rot, 16384);
                    }
                }

                qc::QuantaHttpServer<qc::Qwen4ExpEngine> srv(
                    q4, tok, alias, opts.max_ctx, api_key, "", nullptr, &pool,
                    spec_k, 0.50f,
                    mtp.loaded() ? &mtp : nullptr,
                    opts.lookup_max_t,
                    df2.loaded() ? &df2 : nullptr,
                    eff_draft_conf, spec_tree, 4, 0.14f,
                    e3.loaded() ? &e3 : nullptr);
                run_embedded_server(srv, req_port, "Qwen4Exp", st);
            } else if (arch == "nanbeige") {
                qc::NanbeigeEngine nb(gguf, pool, opts);
                if (codec_sliced) nb.init_script_codec(tok, opts.codec_spec);
                qc::Qwen4Dflash2Drafter nb_df2;
                if (!draft_path.empty() && spec_k > 0 && has_file_magic(draft_path, "DF2P", 4)) {
                    auto emb_fn = [&nb](int32_t tid, float * dst) { nb.read_tok_embd(tid, dst); };
                    const int v = (cfg_df2_vocab > 0) ? cfg_df2_vocab : 0;
                    if (nb_df2.load(draft_path, nb.tok_embd_tensor(), nb.output_tensor(), pool, v, emb_fn)) {
                        nb.set_df2_taps(nb_df2.tap_layers(), false);
                        if (nb.codec_out_q6k()) {
                            nb_df2.set_shared_q6k_head(nb.codec_out_q6k(), nb.codec_out_ids_ptr(), nb.codec_active_n());
                        }
                        if (nb.codec_active_ptr()) nb_df2.set_codec_mask(nb.codec_active_ptr(), nb.codec_active_len(), false);
                    }
                }
                const float nb_conf = (cfg_draft_conf > 0.0f) ? cfg_draft_conf : 0.20f;
                qc::QuantaHttpServer<qc::NanbeigeEngine> srv(
                    nb, tok, alias, opts.max_ctx, api_key, "", nullptr, &pool,
                    spec_k, 0.50f, nullptr, opts.lookup_max_t,
                    nb_df2.loaded() ? &nb_df2 : nullptr, nb_conf, false);
                run_embedded_server(srv, req_port, "Nanbeige", st);
            } else {
                qc::Inkling2Engine eng(gguf, pool, opts);
                if (!hot_head_path.empty() && opts.hot_head_tau > 0.0f) {
                    std::vector<int32_t> sl;
                    if (load_hot_vocab_shortlist(hot_head_path, sl, 32768)) {
                        eng.set_hot_head(sl, opts.hot_head_tau);
                    }
                }
                qc::QuantaHttpServer<qc::Inkling2Engine> srv(
                    eng, tok, alias, opts.max_ctx, api_key, "", nullptr, &pool,
                    spec_k, 0.50f, nullptr, opts.lookup_max_t);
                run_embedded_server(srv, req_port, "Inkling2", st);
            }
        } catch (const std::exception & ex) {
            signal_fail(ex.what());
        } catch (...) {
            signal_fail("unknown exception in quanta_start_server_embedded");
        }
    });

    std::unique_lock<std::mutex> lk(r.mu);
    r.cv.wait(lk, [&]() { return r.ready; });
    if (r.failed) {
        lk.unlock();
        if (r.worker.joinable()) r.worker.join();
        return -1;
    }
    return static_cast<int32_t>(r.bound_port.load(std::memory_order_acquire));
}

QUANTA_API void quanta_stop_server_embedded(void) {
    auto & r = rt();
    r.stop_requested.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> life_lk(r.lifecycle_mu);
    stop_embedded_locked(r);
}

QUANTA_API int32_t quanta_server_is_running(void) {
    return rt().running.load(std::memory_order_acquire) ? 1 : 0;
}

QUANTA_API int32_t quanta_server_port(void) {
    return static_cast<int32_t>(rt().bound_port.load(std::memory_order_acquire));
}

QUANTA_API const char * quanta_last_error(void) {
    static thread_local std::string tls_err;
    auto & r = rt();
    {
        std::lock_guard<std::mutex> lk(r.mu);
        tls_err = r.last_error;
    }
    return tls_err.c_str();
}

QUANTA_API const char * quanta_engine_version(void) {
    return "quanta_core/tarkh-v2.5.3-apple";
}

} // extern "C"
