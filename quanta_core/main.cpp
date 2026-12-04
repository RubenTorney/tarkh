#include "adreno_cl.hpp"
#include "adreno_vk.hpp"
#include "bpe.hpp"
#include "calibrate.hpp"
#include "http_server.hpp"
#include "inkling2.hpp"
#include "qwen4_mtp.hpp"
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
    std::string hot_head_path;
    int port = 0;
    int threads = 0;
    int decode_steps = 32;
    int repeats = 2;
    int spec_k = 4;
    float spec_min_p = 0.50f;
    bool test_batch_parity = false;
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
        else if (a == "--server") server_mode = true;
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if ((a == "--ctx" || a == "--ctx-size" || a == "-c") && i + 1 < argc) opts.max_ctx = std::atoi(argv[++i]);
        else if (a == "--decode" && i + 1 < argc) decode_steps = std::atoi(argv[++i]);
        else if (a == "--k" && i + 1 < argc) opts.override_k = std::atoi(argv[++i]);
        else if (a == "--repeats" && i + 1 < argc) repeats = std::atoi(argv[++i]);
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
        else if (a == "--attn-quest" && i + 1 < argc) opts.attn_quest_budget = std::atoi(argv[++i]);
        else if (a == "--moe-thresh" && i + 1 < argc) opts.moe_drop_thresh = std::atof(argv[++i]);
        else if (a == "--moe-k-min" && i + 1 < argc) opts.moe_k_min = std::atoi(argv[++i]);
        else if (a == "--loop-k-decay") opts.loop_k_decay = true;
        else if (a == "--ctx-probe-warm") ctx_probe_warm = true;
        else if (a == "--draft-model" && i + 1 < argc) draft_model_path = argv[++i];
        else if (a == "--hot-head" && i + 1 < argc) hot_head_path = argv[++i];
        else if (a == "--hot-head-tau" && i + 1 < argc) opts.hot_head_tau = std::atof(argv[++i]);
        else if (a == "--mlock") lock_ram = true;
        else if (a == "--spec-k" && i + 1 < argc) spec_k = std::atoi(argv[++i]);
        else if (a == "--spec-min-p" && i + 1 < argc) spec_min_p = std::atof(argv[++i]);
        else if (a == "--no-spec") spec_k = 0;
        else if (a == "--test-batch-parity") test_batch_parity = true;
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
        // When Two-Stage Hot-16k lm_head is active, the cold 201k head is skipped 65-85% of the time:
    // skip packing the 248 MiB full output.weight in RAM -> NET -228 MiB RAM saved on mobile!
    if (opts.hot_head_tau > 0.0f && (!draft_model_path.empty() || !hot_head_path.empty())) {
        opts.pack_lm_head = false;
    }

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

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    qc::GgufFile gguf;
    gguf.open(model_path);
    gguf.advise_inkling_memory(prefault, lock_ram);

    // When Two-Stage Hot-16k lm_head is active, the cold 201k head is skipped 65-85% of the time:
    // skip packing the 248 MiB full output.weight in RAM -> NET -228 MiB RAM saved on mobile!
    if (opts.hot_head_tau > 0.0f && (!draft_model_path.empty() || !hot_head_path.empty())) {
        opts.pack_lm_head = false;
    }

    qc::ThreadPool pool(threads);

    // Auto-dispatch Qwen4Exp (Qwen4-35B-A3B / Qwen3.8-Flash-Next) -> dedicated Zero-LUT NEON/i8mm + pread PLE engine!
    if (gguf.get_str("general.architecture") == "qwen4exp") {
        qc::Qwen4ExpEngine q4(gguf, pool, opts);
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
            qc::Qwen4MtpDrafter srv_mtp;
            if (!draft_model_path.empty() && spec_k > 0) {
                srv_mtp.load(draft_model_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, opts.max_ctx,
                             q4.config().rms_eps, q4.config().rope_theta, q4.config().n_rot, 16384);
                std::printf("quanta_core [qwen4exp] server loaded native MTP drafter %s (spec_k=%d, min_p=%.2f)\n",
                            draft_model_path.c_str(), spec_k, spec_min_p);
            }
            auto t1 = Clock::now();
            double load_s = std::chrono::duration<double>(t1 - t0).count();
            std::printf("quanta_core [qwen4exp] server loaded %s (%.2f GiB) in %.2fs | threads=%d | E=%d K=%d | ctx=%d | PLE=%d | MTP=%d\n",
                        model_path.c_str(), gguf.file_size() / 1073741824.0, load_s,
                        pool.n_threads(), q4.config().n_expert, q4.config().n_expert_used, opts.max_ctx,
                        q4.config().has_ple ? 1 : 0, srv_mtp.loaded() ? 1 : 0);
            std::fflush(stdout);
            const char * env_key = std::getenv("LLAMA_API_KEY");
            qc::QuantaHttpServer<qc::Qwen4ExpEngine> server(q4, tok, alias, opts.max_ctx, env_key ? env_key : "",
                                                            slot_save_path, nullptr, &pool,
                                                            srv_mtp.loaded() ? spec_k : 0, spec_min_p,
                                                            srv_mtp.loaded() ? &srv_mtp : nullptr);
            return server.run(host, port);
        }
        auto t1 = Clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();
        if (prompt_ids.empty()) prompt_ids = {785, 3974, 13876};
        qc::Qwen4MtpDrafter mtp;
        if (!draft_model_path.empty() && spec_k > 0) {
            auto tm0 = Clock::now();
            mtp.load(draft_model_path, q4.tok_embd_tensor(), q4.output_tensor(), pool, opts.max_ctx,
                     q4.config().rms_eps, q4.config().rope_theta, q4.config().n_rot, 16384);
            double mtp_s = std::chrono::duration<double>(Clock::now() - tm0).count();
            std::printf("quanta_core [qwen4exp] loaded native MTP drafter %s in %.2fs (spec_k=%d, min_p=%.2f, draft_vocab=16384)\n",
                        draft_model_path.c_str(), mtp_s, spec_k, spec_min_p);
        }
        std::printf("quanta_core [qwen4exp] loaded %s (%.2f GiB) in %.2fs | threads=%d | L=%d E=%d K=%d | ctx=%d | PLE=%d | pack_q4=%d | adreno=%d\n",
                    model_path.c_str(), gguf.file_size() / 1073741824.0, load_s, pool.n_threads(),
                    q4.config().n_layer, q4.config().n_expert, q4.config().n_expert_used, opts.max_ctx,
                    q4.config().has_ple ? 1 : 0, q4.packed_q4_count(), q4.adreno_active() ? 1 : 0);
        std::fflush(stdout);
        for (int r = 0; r < repeats; ++r) {
            q4.reset_state();
            q4.reset_profile();
            if (mtp.loaded()) mtp.reset();
            long flt0 = read_majflt();
            auto tp0 = Clock::now();
            q4.step_batch(prompt_ids.data(), static_cast<int>(prompt_ids.size()), mtp.loaded() ? 0 : static_cast<int>(prompt_ids.size()) - 1);
            auto tp1 = Clock::now();
            long flt1 = read_majflt();
            double pp_s = std::chrono::duration<double>(tp1 - tp0).count();
            int32_t next_id = q4.argmax_logit();
            std::vector<int32_t> gen_ids;
            gen_ids.push_back(next_id);
            q4.reset_profile();
            auto td0 = Clock::now();
            int total_drafted = 0, total_accepted = 0, verify_steps = 0;
            if (mtp.loaded() && spec_k > 0) {
                // Sync MTP KV cache on prompt positions 0..P-2
                const int P = static_cast<int>(prompt_ids.size());
                for (int i = 0; i + 1 < P; ++i) {
                    mtp.step(prompt_ids[i + 1], q4.batch_res_hc()[i].data(), i, false);
                }
                std::vector<float> cur_h = q4.batch_res_hc()[P - 1];
                while (static_cast<int>(gen_ids.size()) < decode_steps) {
                    const int base_pos = q4.pos();
                    const int rem = decode_steps - static_cast<int>(gen_ids.size());
                    const int k_try = std::min(spec_k, std::max(1, rem - 1));
                    std::vector<int32_t> cand;
                    cand.reserve(1 + k_try);
                    cand.push_back(next_id);
                    const float * h_in = cur_h.data();
                    int32_t tok_in = next_id;
                    for (int k = 0; k < k_try; ++k) {
                        float conf = 1.0f;
                        int32_t d = mtp.step(tok_in, h_in, base_pos - 1 + k, true, &conf);
                        cand.push_back(d);
                        total_drafted += 1;
                        if (k + 1 < k_try && conf < spec_min_p) break;
                        tok_in = d;
                        h_in = mtp.last_res_hc().data();
                    }
                    const int B = static_cast<int>(cand.size());
                    const int n_draft = B - 1;
                    q4.begin_spec_verify(B);
                    q4.step_batch(cand.data(), B, 0);
                    verify_steps += 1;

                    int n_acc = 0;
                    int32_t bonus = -1;
                    for (int j = 0; j < n_draft; ++j) {
                        int32_t pred = q4.argmax_vec(q4.batch_logits()[j]);
                        if (pred == cand[j + 1]) {
                            n_acc += 1;
                            total_accepted += 1;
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
                    q4.commit_spec_verify(1 + n_acc);
                    // Sync MTP KV for accepted draft steps
                    mtp.truncate_kv(base_pos);
                    for (int j = 0; j < n_acc; ++j) {
                        mtp.step(cand[j + 1], q4.batch_res_hc()[j].data(), base_pos + j, false);
                    }
                    cur_h = q4.batch_res_hc()[n_acc];
                    next_id = bonus;
                }
            } else {
                for (int s = 1; s < decode_steps; ++s) {
                    q4.step(next_id, true);
                    next_id = q4.argmax_logit();
                    gen_ids.push_back(next_id);
                }
            }
            auto td1 = Clock::now();
            long flt2 = read_majflt();
            double tg_s = std::chrono::duration<double>(td1 - td0).count();
            if (r == 0) {
                std::printf("[qwen4exp] gen_ids:");
                for (auto id : gen_ids) std::printf(" %d", id);
                std::printf("\n");
            }
            const int gen_steps = std::max(1, static_cast<int>(gen_ids.size()) - 1);
            const auto & pr = q4.profile();
            const double inv_n = pr.tokens > 0 ? (1.0 / pr.tokens) : 1.0;
            if (mtp.loaded() && verify_steps > 0) {
                std::printf("[qwen4exp+MTP] run %d: pp=%.2f t/s (%zu tok, majflt=%ld) | tg=%.2f t/s (%d tok, majflt=%ld) | acc=%d/%d (%.1f%%) | mean_len=%.2f\n",
                            r + 1, prompt_ids.size() / std::max(1e-6, pp_s), prompt_ids.size(), flt1 - flt0,
                            gen_steps / std::max(1e-6, tg_s), gen_steps, flt2 - flt1,
                            total_accepted, total_drafted, 100.0 * total_accepted / std::max(1, total_drafted),
                            static_cast<double>(gen_steps) / verify_steps);
            } else {
                std::printf("[qwen4exp] run %d: pp=%.2f t/s (%zu tok, majflt=%ld) | tg=%.2f t/s (%d tok, majflt=%ld) | attn=%.1fms moe=%.1fms ctrl=%.1fms head=%.1fms\n",
                            r + 1, prompt_ids.size() / std::max(1e-6, pp_s), prompt_ids.size(), flt1 - flt0,
                            gen_steps / std::max(1e-6, tg_s), gen_steps, flt2 - flt1,
                            pr.attn_core_ms * inv_n, pr.moe_gate_up_ms * inv_n, pr.ctrl_ms * inv_n, pr.lm_head_ms * inv_n);
            }
            std::fflush(stdout);
            continue;
            std::printf("[qwen4exp] run %d: pp=%.2f t/s (%zu tok, majflt=%ld) | tg=%.2f t/s (%d tok, majflt=%ld) | attn=%.1fms moe=%.1fms ctrl=%.1fms head=%.1fms\n",
                        r + 1, prompt_ids.size() / std::max(1e-6, pp_s), prompt_ids.size(), flt1 - flt0,
                        gen_steps / std::max(1e-6, tg_s), gen_steps, flt2 - flt1,
                        pr.attn_core_ms * inv_n, pr.moe_gate_up_ms * inv_n, pr.ctrl_ms * inv_n, pr.lm_head_ms * inv_n);
            std::fflush(stdout);
        }
        return 0;
    }

    qc::Inkling2Engine engine(gguf, pool, opts);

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
            bool step0_committed = false;
            if (max_d > 0 && spec_k > 0 && eagle.loaded()) {
                auto td0 = Clock::now();
                n_draft = eagle.propose(cur_hidden.data(), next_id, max_d, draft, pool, spec_min_p);
                draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
                step0_committed = true;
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
        std::printf("quanta_core server loaded %s (%.2f GiB) in %.2fs | threads=%d | K=%d | ctx=%d | spec_k=%d | eagle=%d\n",
                    model_path.c_str(), gguf.file_size() / 1073741824.0, load_s,
                    pool.n_threads(), engine.config().n_expert_used, opts.max_ctx, spec_k, eagle.loaded() ? 1 : 0);
        std::fflush(stdout);
        const char * env_key = std::getenv("LLAMA_API_KEY");
        qc::QuantaHttpServer server(engine, tok, alias, opts.max_ctx, env_key ? env_key : "",
                                    slot_save_path, eagle.loaded() ? &eagle : nullptr, &pool, spec_k, spec_min_p);
        return server.run(host, port);
    }

    auto t1 = Clock::now();
    double load_s = std::chrono::duration<double>(t1 - t0).count();

    if (prompt_ids.empty()) {
        prompt_ids = {200028, 200000, 200004};
    }

    std::printf("quanta_core v3 loaded %s (%.2f GiB) in %.2fs | threads=%d cpus=[",
                model_path.c_str(), gguf.file_size() / 1073741824.0, load_s, pool.n_threads());
    for (size_t i = 0; i < pool.cpus().size(); ++i) {
        std::printf("%s%d", i ? "," : "", pool.cpus()[i]);
    }
    std::printf("] | K=%d | ctx=%d | pack=%d/%d | contig_dn=%d\n",
                engine.config().n_expert_used, opts.max_ctx,
                opts.pack_dense ? 1 : 0, opts.pack_lm_head ? 1 : 0, opts.contig_moe_down ? 1 : 0);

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
        for (int32_t id : out_ids) std::printf("%s", tok_str(id).c_str());
        std::printf("\n");
        std::fflush(stdout);
    }
    return 0;
}
