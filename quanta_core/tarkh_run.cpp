// SPDX-License-Identifier: Apache-2.0
// Tarkh (quanta_core) — Native End-to-End .tarkh Inference Runner (ARM64 DOTPROD/i8mm & x86_64 AVX2)
#include "tarkh_qwen3.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt = "Write a concise Python function to compute Fibonacci numbers and explain its complexity.";
    int max_tokens = 128;
    int max_ctx = 4096;
    int n_threads = 0;
    bool verify_hashes = false;
    bool no_think = true;
    bool raw_prompt = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "-n" || a == "--max-tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else if (a == "--verify") verify_hashes = true;
        else if (a == "--think") no_think = false;
        else if (a == "--raw") raw_prompt = true;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <model.tarkh|dir> [-p prompt] [-n max_tokens] [-t threads] [--verify] [--think] [--raw]\n", argv[0]);
        return 1;
    }

    try {
        qc::tarkh::TarkhDenseEngine eng;
        eng.load(model_path, max_ctx, n_threads, verify_hashes);

        std::string full_prompt = prompt;
        if (!raw_prompt) {
            full_prompt = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
            if (no_think) full_prompt += "<think>\n\n</think>\n\n";
        }
        std::vector<int32_t> ids = eng.tok.encode(full_prompt, true);
        std::fprintf(stderr, "[tarkh] prompt_tokens=%zu | first_5_ids=", ids.size());
        for (size_t i = 0; i < std::min<size_t>(5, ids.size()); ++i) {
            std::fprintf(stderr, "%d%s", ids[i], (i + 1 < std::min<size_t>(5, ids.size())) ? "," : "\n");
        }

        const auto p0 = std::chrono::steady_clock::now();
        eng.prefill(ids);
        const auto p1 = std::chrono::steady_clock::now();
        const double pp_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();

        int32_t next = eng.sample_greedy();
        std::vector<int32_t> gen_ids;
        gen_ids.reserve(static_cast<size_t>(max_tokens));

        const auto g0 = std::chrono::steady_clock::now();
        for (int step = 0; step < max_tokens; ++step) {
            if (next == eng.cfg.eos_token_id || next == 151645 || next == 151643) break;
            gen_ids.push_back(next);
            const std::string & piece = eng.tok.decode_piece(next);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            if (step + 1 < max_tokens) {
                eng.forward_token(next, true);
                next = eng.sample_greedy();
            }
        }
        const auto g1 = std::chrono::steady_clock::now();
        const double tg_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
        const int n_gen = static_cast<int>(gen_ids.size());
        const double pp_tps = ids.size() / (pp_ms * 1e-3);
        const double tg_tps = (n_gen > 1) ? ((n_gen - 1) / (tg_ms * 1e-3)) : 0.0;

        std::fprintf(stderr, "\n[tarkh] DONE: pp=%zu tok in %.1f ms (%.2f tok/s) | tg=%d tok in %.1f ms (%.2f tok/s)\n",
                     ids.size(), pp_ms, pp_tps, n_gen, tg_ms, tg_tps);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[tarkh] FATAL: %s\n", e.what());
        return 1;
    }
}
