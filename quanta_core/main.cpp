#include "adreno_cl.hpp"
#include "adreno_vk.hpp"
#include "bpe.hpp"
#include "calibrate.hpp"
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

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

static long read_majflt() {
    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_majflt;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string host = "127.0.0.1";
    std::string alias = "quanta-local";
    std::string slot_save_path;
    std::string draft_model_path;
    std::string dflash2_path;
    std::string eagle3_path;
    std::string selfspec_lora_path;
    float selfspec_tau = 3.0f;
    int selfspec_draft_k = 0;
    std::string draft_tap = "block-input";
    std::string hot_head_path;
    std::string prefetch_pred_path;
    std::string dspark_path;
    std::string mmproj_path;
    std::vector<std::string> image_paths;
    int64_t image_max_pixels = 0;
    bool dspark_q4 = false;
    bool dspark_q4_set = false;
    float dspark_pmin = 0.35f;
    int dspark_k = 7;
    bool dspark_k_set = false;
    bool test_dspark_parity = false;
    std::string prompt_text;
    int expert_cache_mib = -1; // -1 = auto (0 if RAM fits whole GGUF, else auto-sized LRU slab cache!)
    int prefetch_k = 16;
    int prefetch_horizon = 0;  // 0 = auto (2 if predictor filename has 2L, else 1)
    int io_threads = 2;
    int kv_sparse_k = 0;
    bool repack_q4_inplace = false;
    bool unpack_q4_inplace = false;
    int port = 0;
    int threads = 0;
    int decode_steps = 32;
    int repeats = 2;
    bool repeats_set = false;
    int spec_k = 4;
    bool spec_k_set = false;
    float spec_min_p = 0.50f;
    bool spec_min_p_set = false;
    bool moe_k_min_set = false;
    float draft_conf = 0.35f;
#if defined(__ANDROID__)
    int df2_vocab = 32768;
#else
    int df2_vocab = 131072;
#endif
    bool df2_vocab_set = false;
    bool test_batch_parity = false;
    bool test_tree_parity = false;
    bool loop_spec = false;
    bool df2_q4_head = false;
    bool cli_think = false;
    bool spec_tree = false;
    int tree_max_nodes = 12;
    float tree_branch_thresh = 0.14f;
    bool bench_adreno = false;
    bool run_calibrate = false;
    bool calibrate_json = false;
    bool ctx_probe_warm = false;
    bool lock_ram = false;
    int prefill_bench = 0;
    int spec_bench = 0;
    int spec_ctx = 0;
    std::vector<int> ctx_probes;
    bool prefault = true;
    bool server_mode = false;
    qc::EngineOptions opts;
    std::vector<int32_t> prompt_ids;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) { port = std::atoi(argv[++i]); server_mode = true; }
        else if (a == "--alias" && i + 1 < argc) alias = argv[++i];
        else if (a == "--server" || a == "--serve") server_mode = true;
        else if ((a == "--mmproj" || a == "-mm") && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_paths.push_back(argv[++i]);
        else if (a == "--image-max-pixels" && i + 1 < argc) image_max_pixels = std::atoll(argv[++i]);
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if ((a == "--ctx" || a == "--ctx-size" || a == "-c") && i + 1 < argc) opts.max_ctx = std::atoi(argv[++i]);
        else if ((a == "--decode" || a == "-n" || a == "--n-predict") && i + 1 < argc) decode_steps = std::atoi(argv[++i]);
        else if (a == "--k" && i + 1 < argc) opts.override_k = std::atoi(argv[++i]);
        else if (a == "--repeats" && i + 1 < argc) { repeats = std::atoi(argv[++i]); repeats_set = true; }
        else if (a == "--no-prefault") prefault = false;
        else if (a == "--no-pack-dense") opts.pack_dense = false;
        else if (a == "--pack-core-only") opts.pack_core_only = true;
        else if (a == "--no-pack-head") opts.pack_lm_head = false;
        else if (a == "--no-contig-dn") opts.contig_moe_down = false;
        else if (a == "--adreno-prefill") opts.use_adreno_prefill = true;
        else if (a == "--slot-save-path" && i + 1 < argc) slot_save_path = argv[++i];
        else if (a == "--kv-spill-dir" && i + 1 < argc) opts.kv_spill_dir = argv[++i];
        else if (a == "--kv-ram-hot" && i + 1 < argc) opts.kv_ram_hot_tokens = std::atoi(argv[++i]);
        else if (a == "--kv-cold-q4") opts.kv_cold_q4 = true;
        else if (a == "--kv-k8v4") opts.kv_k8v4 = true;
        else if (a == "--kv-sparse-k" && i + 1 < argc) { kv_sparse_k = std::atoi(argv[++i]); opts.kv_sparse_k = std::max(0, kv_sparse_k); }
        else if (a == "--ple-cache-mib" && i + 1 < argc) opts.ple_cache_mib = std::atoi(argv[++i]);
        else if (a == "--embd-cache-mib" && i + 1 < argc) opts.embd_cache_mib = std::atoi(argv[++i]);
        else if (a == "--expert-cache-mib" && i + 1 < argc) expert_cache_mib = std::atoi(argv[++i]);
        else if (a == "--ram-reserve-mib" && i + 1 < argc) opts.ram_reserve_mib = std::atoi(argv[++i]);
        else if (a == "--prefetch-pred" && i + 1 < argc) prefetch_pred_path = argv[++i];
        else if (a == "--prefetch-k" && i + 1 < argc) prefetch_k = std::atoi(argv[++i]);
        else if (a == "--prefetch-horizon" && i + 1 < argc) prefetch_horizon = std::atoi(argv[++i]);
        else if (a == "--io-threads" && i + 1 < argc) io_threads = std::atoi(argv[++i]);
        else if (a == "--dspark" && i + 1 < argc) dspark_path = argv[++i];
        else if (a == "--dspark-q4") { dspark_q4 = true; dspark_q4_set = true; }
        else if (a == "--dspark-q8") { dspark_q4 = false; dspark_q4_set = true; }
        else if (a == "--dspark-pmin" && i + 1 < argc) dspark_pmin = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--dspark-k" && i + 1 < argc) { dspark_k = std::atoi(argv[++i]); dspark_k_set = true; }
        else if (a == "--test-dspark-parity") test_dspark_parity = true;
        else if ((a == "--prompt" || a == "-p") && i + 1 < argc) prompt_text = argv[++i];
        else if (a == "--codec" && i + 1 < argc) opts.codec_spec = argv[++i];
        else if (a == "--spec-tree") spec_tree = true;
        else if (a == "--tree-max-nodes" && i + 1 < argc) tree_max_nodes = std::atoi(argv[++i]);
        else if (a == "--tree-branch-thresh" && i + 1 < argc) tree_branch_thresh = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--test-tree-parity") test_tree_parity = true;
        else if (a == "--lookup-max-t" && i + 1 < argc) opts.lookup_max_t = std::atoi(argv[++i]);
        else if (a == "--attn-quest" && i + 1 < argc) opts.attn_quest_budget = std::atoi(argv[++i]);
        else if (a == "--moe-thresh" && i + 1 < argc) opts.moe_drop_thresh = std::atof(argv[++i]);
        else if (a == "--moe-top-p" && i + 1 < argc) opts.moe_top_p = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--moe-k-min" && i + 1 < argc) { opts.moe_k_min = std::atoi(argv[++i]); moe_k_min_set = true; }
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
        else if (a == "--moe-spec-budget" && i + 1 < argc) opts.moe_spec_budget = std::atoi(argv[++i]);
        else if (a == "--no-tmac") opts.use_tmac = false;
        else if (a == "--profile-detail") opts.profile_detail = true;
        else if (a == "--vk-lock") opts.vk_lock = true;
        else if (a == "--no-vk-lock") opts.vk_lock = false;
        else if (a == "--loop-k-decay") opts.loop_k_decay = true;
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
        else if (a == "--selfspec-tau" && i + 1 < argc) selfspec_tau = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--selfspec-draft-k" && i + 1 < argc) selfspec_draft_k = std::atoi(argv[++i]);
        else if (a == "--draft-tap" && i + 1 < argc) draft_tap = argv[++i];
        else if (a == "--draft-conf" && i + 1 < argc) draft_conf = std::atof(argv[++i]);
        else if (a == "--df2-vocab" && i + 1 < argc) { df2_vocab = std::atoi(argv[++i]); df2_vocab_set = true; }
        else if (a == "--df2-q4-head") df2_q4_head = true;
        else if (a == "--hot-head" && i + 1 < argc) hot_head_path = argv[++i];
        else if (a == "--hot-head-tau" && i + 1 < argc) opts.hot_head_tau = std::atof(argv[++i]);
        else if (a == "--mlock") lock_ram = true;
        else if (a == "--spec-k" && i + 1 < argc) { spec_k = std::atoi(argv[++i]); spec_k_set = true; }
        else if (a == "--spec-min-p" && i + 1 < argc) { spec_min_p = std::atof(argv[++i]); spec_min_p_set = true; }
        else if (a == "--no-spec") { spec_k = 0; spec_k_set = true; }
        else if (a == "--test-batch-parity") test_batch_parity = true;
        else if (a == "--loop-spec") loop_spec = true;
        else if (a == "--think") cli_think = true;
        else if (a == "--repack-q4-inplace") repack_q4_inplace = true;
        else if (a == "--unpack-q4-inplace") unpack_q4_inplace = true;
        else if (a == "--bench-adreno") bench_adreno = true;
        else if (a == "--calibrate") run_calibrate = true;
        else if (a == "--calibrate-json") { run_calibrate = true; calibrate_json = true; }
        else if (a == "--ctx-probe" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) ctx_probes.push_back(std::atoi(tok.c_str()));
            }
        }
        else if (a == "--prefill-bench" && i + 1 < argc) prefill_bench = std::atoi(argv[++i]);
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
        else if ((a == "--parallel" || a == "--threads-batch" || a == "--poll" ||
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

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: quanta_core --model <path.gguf> [--port P | --decode N] [--threads N] [--ctx N]\n");
        return 1;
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
    qc::GgufFile gguf;
    gguf.open(model_path);
    const std::string arch_name = gguf.get_str("general.architecture");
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

    qc::ThreadPool pool(threads);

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
        mopts.hot_head_tau = opts.hot_head_tau;
        mopts.kv_k8v4 = opts.kv_k8v4;
        mopts.kv_sparse_k = std::max(0, kv_sparse_k);
        // Auto-detect companion 2L or 1L expert_prefetch_predictor.safetensors next to the GGUF if not explicitly provided!
        if (mopts.prefetch_pred_path.empty() && (mopts.expert_cache_mib > 0 || mopts.ram_reserve_mib > 0)) {
            const size_t slash = model_path.find_last_of('/');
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

        // Optional Tarkh EAGLE-3 64 MiB Tree Drafter (takes priority over DSpark when provided!)
        qc::Qwen4Eagle3Drafter cpm_e3;
        if (eagle3_path == "auto") {
            const size_t slash = model_path.find_last_of('/');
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
                const size_t slash = model_path.find_last_of('/');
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
            const char * env_key = std::getenv("LLAMA_API_KEY");
            const int eff_k = cpm_e3.loaded() ? (spec_k_set ? spec_k : 4)
                            : (dspark.loaded() ? (spec_k_set ? spec_k : std::min(dspark_k, dspark.block_size()))
                                               : (spec_k_set ? spec_k : 0));
            qc::QuantaHttpServer<qc::MiniCpm5Engine> server(cpm, tok, alias, mopts.max_ctx, env_key ? env_key : "",
                                                            slot_save_path, nullptr, &pool, eff_k, spec_min_p,
                                                            nullptr, opts.lookup_max_t, nullptr, dspark_pmin,
                                                            false, tree_max_nodes, tree_branch_thresh,
                                                            cpm_e3.loaded() ? &cpm_e3 : nullptr,
                                                            dspark.loaded() ? &dspark : nullptr);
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
            for (size_t i = 0; i < prompt_ids.size(); ) {
                const int ch = static_cast<int>(std::min<size_t>(32, prompt_ids.size() - i));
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
            auto g0 = Clock::now();
            if (use_spec_drafter && cpm_e3.loaded()) {
                qc::SpecTree tree {};
                while (static_cast<int>(gen_out.size()) < decode_steps) {
                    gen_out.push_back(nxt);
                    if (nxt == tok.eos_id() || (im_end >= 0 && nxt == im_end)) break;
                    const int rem = decode_steps - static_cast<int>(gen_out.size());
                    if (rem <= 0) break;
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
            }
        }
        return 0;
    }

    // Auto-dispatch Nanbeige4.3-3B (`nanbeige`) -> dedicated Looped Transformer + TileQ4_K_4r + 6x GQA FlashAttention engine!
    if (arch_name == "nanbeige") {
        qc::NanbeigeEngine nb(gguf, pool, opts);
        qc::BpeTokenizer tok;
        tok.load(gguf);
        if (codec_sliced) nb.init_script_codec(tok, opts.codec_spec);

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
            const char * env_key = std::getenv("LLAMA_API_KEY");
            qc::QuantaHttpServer<qc::NanbeigeEngine> srv(
                nb, tok, alias, nb.config().max_ctx, env_key ? env_key : "", slot_save_path, nullptr, &pool,
                spec_k, spec_min_p, nullptr, opts.lookup_max_t,
                nb_df2.loaded() ? &nb_df2 : nullptr, draft_conf, false);
            return srv.run(host, port);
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
            const long f0 = read_majflt();
            auto tp0 = Clock::now();
            nb.step_batch(prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                          static_cast<int>(prompt_ids.size()) - 1);
            auto tp1 = Clock::now();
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
            if (nb_df2.loaded()) {
                nb.begin_active();
                int32_t cand[16];
                float df2_ema_acc = static_cast<float>(std::max(1, spec_k));
                while (static_cast<int>(gen.size()) < decode_steps && nb.pos() + nb_df2.block_size() + 2 < nb.config().max_ctx) {
                    if (next_id == eos_id || (im_end_id >= 0 && next_id == im_end_id)) break;
                    gen.push_back(next_id);
                    if (static_cast<int>(gen.size()) >= decode_steps) break;

                    const int base_pos = nb.pos();
                    const int rem = decode_steps - static_cast<int>(gen.size());
                    const int eff_k = (draft_conf > 0.0f && spec_k > 2)
                        ? std::clamp(static_cast<int>(std::ceil(df2_ema_acc)) + 1, 2, spec_k)
                        : spec_k;
                    const int k_try = std::min({nb_df2.max_drafts(), eff_k, std::max(1, rem)});
                    cand[0] = next_id;
                    auto tdr0 = Clock::now();
                    const int n_draft = nb_df2.draft(next_id, base_pos, k_try, cand + 1, nullptr, draft_conf);
                    df2_draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                    if (n_draft <= 0) {
                        auto tv0 = Clock::now();
                        nb.step(next_id, true);
                        df2_ver_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                        auto tc0 = Clock::now();
                        nb_df2.update_context(nb.batch_taps().data(), 1, base_pos);
                        df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        ++l0_rounds;
                        next_id = static_cast<int32_t>(std::max_element(nb.logits().begin(), nb.logits().end()) - nb.logits().begin());
                        continue;
                    }
                    const int B = 1 + n_draft;
                    l0_drafted += n_draft;
                    ++l0_rounds;
                    auto tv0 = Clock::now();
                    nb.step_batch(cand, B, 0);
                    df2_ver_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();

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
                    df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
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
            const char * env_key = std::getenv("LLAMA_API_KEY");
            qc::QuantaHttpServer<qc::Qwen4ExpEngine> server(q4, tok, alias, opts.max_ctx, env_key ? env_key : "",
                                                            slot_save_path, nullptr, &pool,
                                                            spec_k, spec_min_p,
                                                            srv_mtp.loaded() ? &srv_mtp : nullptr,
                                                            opts.lookup_max_t,
                                                            srv_df2.loaded() ? &srv_df2 : nullptr,
                                                            draft_conf, spec_tree, tree_max_nodes, tree_branch_thresh,
                                                            srv_e3.loaded() ? &srv_e3 : nullptr,
                                                            nullptr, 3.0f,
                                                            srv_vision.loaded() ? &srv_vision : nullptr);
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
            long flt1 = read_majflt();
            double pp_s = std::chrono::duration<double>(tp1 - tp0).count();
            int32_t next_id = q4.argmax_logit();
            std::vector<int32_t> gen_ids;
            gen_ids.push_back(next_id);
            q4.reset_profile();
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
                while (static_cast<int>(gen_ids.size()) < decode_steps) {
                    const int base_pos = q4.pos();
                    const int rem = decode_steps - static_cast<int>(gen_ids.size());
                    int32_t cand[65];
                    cand[0] = next_id;
                    int n_draft = 0;
                    bool used_suffix = false;
                    bool used_tree = false;
                    bool mtp_pos_synced = false;
                    qc::SpecTree tree {};

                    if (opts.lookup_max_t > 0 && rem > 1) {
                        const int max_lookup = std::min({63, opts.lookup_max_t, rem - 1});
                        int mlen = 0;
                        const int s_n = suffix.propose(hist, next_id, max_lookup, cand + 1, &mlen, /*min_mlen=*/3);
                        if (s_n > 0 && (!(e3.loaded() || df2.loaded() || mtp.loaded()) || (mlen >= 4 && s_n >= 4))) {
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
                    } else if (n_draft == 0 && df2.loaded() && spec_tree && rem > 1) {
                        const int k_try = std::min({df2.max_drafts(), spec_k, rem - 1});
                        const int max_n = std::min({tree_max_nodes, opts.max_ctx - 3 - base_pos, qc::SpecTree::kMaxNodes});
                        auto tdr0 = Clock::now();
                        n_draft = df2.draft_tree(next_id, base_pos, k_try, tree, draft_conf, tree_branch_thresh, max_n);
                        df2_draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                        if (n_draft > 0) { used_tree = true; ++df2_rds; }
                    } else if (n_draft == 0 && df2.loaded() && rem > 1) {
                        const int k_try = std::min({df2.max_drafts(), spec_k, rem - 1});
                        auto tdr0 = Clock::now();
                        n_draft = df2.draft(next_id, base_pos, k_try, cand + 1, nullptr, draft_conf);
                        df2_draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                        if (n_draft > 0) ++df2_rds;
                    } else if (n_draft == 0 && mtp.loaded() && base_pos > 0) {
                        const int k_try = std::min({64, spec_k, std::max(1, rem - 1)});
                        const float * h_in = cur_h.data();
                        int32_t tok_in = next_id;
                        auto tdr0 = Clock::now();
                        for (int k = 0; k < k_try; ++k) {
                            float conf = 1.0f;
                            int32_t d = mtp.step(tok_in, h_in, base_pos - 1 + k, true, &conf);
                            if (k == 0) mtp_pos_synced = true;
                            if (k == 0 && conf < spec_min_p * 0.40f) break;
                            if (k >= 1 && conf < spec_min_p) break;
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
                        q4.step(next_id, true);
                        if (df2.loaded()) {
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
                        verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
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
                        verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc_v).count();
                        if (df2.loaded() || e3.loaded()) {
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
                            if (df2.loaded()) df2.update_context(gtaps.data(), n_acc_path, base_pos);
                            if (e3.loaded())  e3.commit_accepted(gtaps.data(), gtoks, n_acc_path);
                            df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        }
                        suffix.note_accept(0);
                        next_id = (bonus >= 0) ? bonus : q4.argmax_vec(q4.batch_logits()[cur]);
                        continue;
                    }

                    const int B = 1 + n_draft;
                    total_drafted += n_draft;
                    auto tv0 = Clock::now();
                    q4.begin_spec_verify(B);
                    q4.step_batch(cand, B, 0);
                    verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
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
                    verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc_v).count();
                    if (df2.loaded()) {
                        auto tc0 = Clock::now();
                        df2.update_context(q4.batch_taps().data(), 1 + n_acc, base_pos);
                        df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                    }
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
        const char * env_key = std::getenv("LLAMA_API_KEY");
        qc::QuantaHttpServer server(engine, tok, alias, opts.max_ctx, env_key ? env_key : "",
                                    slot_save_path, eagle.loaded() ? &eagle : nullptr, &pool, spec_k, spec_min_p,
                                    nullptr, opts.lookup_max_t, nullptr, draft_conf, false, 12, 0.14f, nullptr, nullptr,
                                    selfspec_tau);
        return server.run(host, port);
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
        long flt0 = read_majflt();
        auto tp0 = Clock::now();
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            engine.step(prompt_ids[i], i + 1 == prompt_ids.size());
        }
        auto tp1 = Clock::now();
        long flt1 = read_majflt();
        double pp_s = std::chrono::duration<double>(tp1 - tp0).count();

        std::vector<int32_t> out_ids;
        std::vector<float> out_top1;
        int32_t next_id = engine.argmax_logit();
        out_ids.push_back(next_id);
        out_top1.push_back(engine.logits()[next_id]);

        engine.reset_profile();
        auto td0 = Clock::now();
        for (int s = 1; s < decode_steps; ++s) {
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
    }
    return 0;
}
