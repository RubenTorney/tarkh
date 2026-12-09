#include "quanta_c_api.hpp"

#include "bpe.hpp"
#include "gguf.hpp"
#include "http_server.hpp"
#include "inkling2.hpp"
#include "minicpm5.hpp"
#include "nanbeige.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_eagle3.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4exp.hpp"
#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#include <sys/sysctl.h>
#endif

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace {

struct EmbeddedRuntime {
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    std::atomic<bool> running{false};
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

static bool has_file_magic(const std::string & path, const char * magic, size_t len) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    char buf[16] = {};
    const ssize_t n = ::pread(fd, buf, len, 0);
    ::close(fd);
    return n == static_cast<ssize_t>(len) && std::memcmp(buf, magic, len) == 0;
}

} // namespace

extern "C" {

QUANTA_API int32_t quanta_start_server_embedded(const QuantaEmbeddedConfig * cfg) {
    if (!cfg || !cfg->model_path || cfg->model_path[0] == '\0') {
        auto & r = rt();
        std::lock_guard<std::mutex> lk(r.mu);
        r.last_error = "quanta_start_server_embedded: model_path is required";
        return -1;
    }

    quanta_stop_server_embedded();

    const std::string model_path = cfg->model_path;
    const std::string draft_path = (cfg->draft_path && cfg->draft_path[0]) ? cfg->draft_path : "";
    const std::string codec_spec = (cfg->codec_spec && cfg->codec_spec[0]) ? cfg->codec_spec : "full";
    const std::string alias = (cfg->alias && cfg->alias[0]) ? cfg->alias : "tarkh-local";
    const std::string api_key = (cfg->api_key && cfg->api_key[0]) ? cfg->api_key : "";
    const int req_port = std::max(0, static_cast<int>(cfg->port));
    const int threads = std::max(0, static_cast<int>(cfg->threads));

    qc::EngineOptions opts;
    opts.max_ctx = (cfg->max_ctx > 0) ? cfg->max_ctx : 2048;
    opts.ple_cache_mib = (cfg->ple_cache_mib >= 0) ? cfg->ple_cache_mib : 16;
    opts.embd_cache_mib = (cfg->embd_cache_mib >= 0) ? cfg->embd_cache_mib : 4;
    opts.kv_k8v4 = (cfg->kv_k8v4 != 0);
    opts.hot_head_tau = (cfg->hot_head_tau >= 0.0f) ? cfg->hot_head_tau : 2.5f;
    opts.codec_spec = codec_spec;
    const bool codec_sliced = (qc::BpeTokenizer::parse_codec_mask(opts.codec_spec) != qc::BpeTokenizer::kScriptFull);
    if (opts.hot_head_tau > 0.0f || codec_sliced) opts.pack_lm_head = false;
    const int spec_k = (cfg->spec_k >= 0) ? cfg->spec_k : 5;
    const bool spec_tree = (cfg->spec_tree != 0);

    auto & r = rt();
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.ready = false;
        r.failed = false;
        r.last_error.clear();
        r.bound_port.store(0, std::memory_order_release);
    }

    r.worker = std::thread([=]() {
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
            qc::GgufFile gguf;
            gguf.open(model_path);
            const std::string arch = gguf.get_str("general.architecture");
            int cpm_lru_mib = 0;
            if (arch == "minicpm5_moe") {
                size_t avail_mib = 0;
#if defined(__APPLE__) && TARGET_OS_IPHONE
                avail_mib = static_cast<size_t>(os_proc_available_memory() / (1024u * 1024u));
#elif defined(__APPLE__)
                uint64_t mem_b = 0;
                size_t sz = sizeof(mem_b);
                if (sysctlbyname("hw.memsize", &mem_b, &sz, nullptr, 0) == 0) avail_mib = static_cast<size_t>((mem_b * 70u / 100u) / (1024u * 1024u));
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
                    eff_k, 0.50f, nullptr, opts.lookup_max_t, nullptr, 0.35f,
                    false, 12, 0.14f, nullptr, dspark.loaded() ? &dspark : nullptr);
                {
                    std::lock_guard<std::mutex> lk(st.mu);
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
                        st.last_error = "quanta_core MiniCPM5 server failed to bind (rc=" + std::to_string(rc) + ")";
                        st.failed = true;
                        st.ready = true;
                        st.cv.notify_all();
                    }
                }
            } else if (arch == "qwen4exp") {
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
                        if (df2.load(draft_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, 32768, emb_fn)) {
                            q4.set_df2_taps(df2.tap_layers(), true);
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
                    0.35f, spec_tree, 4, 0.14f,
                    e3.loaded() ? &e3 : nullptr);

                {
                    std::lock_guard<std::mutex> lk(st.mu);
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
                        st.last_error = "quanta_core Qwen4Exp server failed to bind (rc=" + std::to_string(rc) + ")";
                        st.failed = true;
                        st.ready = true;
                        st.cv.notify_all();
                    }
                }
            } else if (arch == "nanbeige") {
                qc::NanbeigeEngine nb(gguf, pool, opts);
                if (codec_sliced) nb.init_script_codec(tok, opts.codec_spec);
                qc::Qwen4Dflash2Drafter nb_df2;
                if (!draft_path.empty() && spec_k > 0 && has_file_magic(draft_path, "DF2P", 4)) {
                    auto emb_fn = [&nb](int32_t tid, float * dst) { nb.read_tok_embd(tid, dst); };
                    if (nb_df2.load(draft_path, nb.tok_embd_tensor(), nb.output_tensor(), pool, 0, emb_fn)) {
                        nb.set_df2_taps(nb_df2.tap_layers(), false);
                        if (nb.codec_out_q6k()) {
                            nb_df2.set_shared_q6k_head(nb.codec_out_q6k(), nb.codec_out_ids_ptr(), nb.codec_active_n());
                        }
                        if (nb.codec_active_ptr()) nb_df2.set_codec_mask(nb.codec_active_ptr(), nb.codec_active_len(), false);
                    }
                }
                qc::QuantaHttpServer<qc::NanbeigeEngine> srv(
                    nb, tok, alias, opts.max_ctx, api_key, "", nullptr, &pool,
                    spec_k, 0.50f, nullptr, opts.lookup_max_t,
                    nb_df2.loaded() ? &nb_df2 : nullptr, 0.20f, false);
                {
                    std::lock_guard<std::mutex> lk(st.mu);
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
                        st.last_error = "quanta_core Nanbeige server failed to bind (rc=" + std::to_string(rc) + ")";
                        st.failed = true;
                        st.ready = true;
                        st.cv.notify_all();
                    }
                }
            } else {
                qc::Inkling2Engine eng(gguf, pool, opts);
                qc::QuantaHttpServer<qc::Inkling2Engine> srv(
                    eng, tok, alias, opts.max_ctx, api_key, "", nullptr, &pool,
                    spec_k, 0.50f, nullptr, opts.lookup_max_t);
                {
                    std::lock_guard<std::mutex> lk(st.mu);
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
                        st.last_error = "quanta_core Inkling2 server failed to bind (rc=" + std::to_string(rc) + ")";
                        st.failed = true;
                        st.ready = true;
                        st.cv.notify_all();
                    }
                }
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
    std::function<void()> fn;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        fn = r.stop_fn;
    }
    if (fn) fn();
    if (r.worker.joinable()) r.worker.join();
    r.running.store(false, std::memory_order_release);
    r.bound_port.store(0, std::memory_order_release);
}

QUANTA_API int32_t quanta_server_is_running(void) {
    return rt().running.load(std::memory_order_acquire) ? 1 : 0;
}

QUANTA_API int32_t quanta_server_port(void) {
    return static_cast<int32_t>(rt().bound_port.load(std::memory_order_acquire));
}

QUANTA_API const char * quanta_last_error(void) {
    auto & r = rt();
    std::lock_guard<std::mutex> lk(r.mu);
    return r.last_error.c_str();
}

QUANTA_API const char * quanta_engine_version(void) {
    return "quanta_core/wave10-apple-capi";
}

} // extern "C"
