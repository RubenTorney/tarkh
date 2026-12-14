// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#include "http_server.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

qc::Json parse_json_or_die(const std::string & text) {
    qc::Json j;
    qc::JsonParser p(text);
    if (!p.parse(j) || j.type != qc::Json::Object) {
        std::fprintf(stderr, "FATAL: failed to parse test JSON: %s\n", text.c_str());
        std::exit(2);
    }
    return j;
}

} // namespace

int main() {
    // 1. Greedy temperature=0 MUST ignore default min_p and default repeat_penalty (0-ULP bit-exact!)
    {
        const std::vector<float> logits = { 10.0f, 9.8f, 1.0f, -2.0f };
        const std::vector<int32_t> recent = { 0, 0, 0, 0 }; // token 0 heavily repeated
        const std::map<int32_t, float> no_bias;

        qc::SamplingParams sp; // defaults: min_p=0.05, repeat_penalty=1.05, repeat_penalty_explicit=false
        sp.temperature = 0.0f;
        std::mt19937_64 rng(42);
        const int32_t tok = qc::sample_logits(
            logits.data(), static_cast<int>(logits.size()), sp, no_bias,
            recent.data(), static_cast<int>(recent.size()), 0, rng);
        check(tok == 0, "greedy temp=0 default struct must ignore default repeat_penalty and pick argmax token 0");
        check(!sp.has_penalties(true), "has_penalties(greedy=true) must be false when repeat_penalty is not explicit");

        // Also check JSON parse with temperature=0 and no explicit repeat_penalty
        const auto req = parse_json_or_die(R"json({"temperature": 0})json");
        const auto sp_json = qc::parse_sampling_params_json(req, 0.7f);
        check(std::fabs(sp_json.temperature) <= 1e-6f, "JSON temp=0 parsed");
        check(std::fabs(sp_json.repeat_penalty - 1.0f) <= 1e-5f, "JSON temp=0 defaults repeat_penalty to 1.0");
        check(!sp_json.repeat_penalty_explicit, "JSON temp=0 repeat_penalty_explicit must be false");
        check(!sp_json.has_penalties(true), "JSON temp=0 has_penalties(true) must be false");
        const int32_t tok_json = qc::sample_logits(
            logits.data(), static_cast<int>(logits.size()), sp_json, no_bias,
            recent.data(), static_cast<int>(recent.size()), 0, rng);
        check(tok_json == 0, "JSON temp=0 must remain 100% greedy argmax");

        // Explicit repeat_penalty on temp=0 MUST be honored
        const auto req_exp = parse_json_or_die(R"json({"temperature": 0, "repeat_penalty": 1.1})json");
        const auto sp_exp = qc::parse_sampling_params_json(req_exp, 0.7f);
        check(sp_exp.repeat_penalty_explicit, "explicit repeat_penalty flag must be set");
        check(sp_exp.has_penalties(true), "explicit repeat_penalty on greedy must activate penalties");
        // Token 0 logit: 10.0 / 1.1 = 9.09 < 9.8 -> must pick token 1
        const int32_t tok_exp = qc::sample_logits(
            logits.data(), static_cast<int>(logits.size()), sp_exp, no_bias,
            recent.data(), static_cast<int>(recent.size()), 0, rng);
        check(tok_exp == 1, "explicit repeat_penalty=1.1 on temp=0 must suppress repeated token 0 in favor of token 1");
    }

    // 2. min_p=0.05 prunes rare low-probability garbage tokens cleanly while keeping Top-1 and strong peers
    {
        // At temp=1.0:
        //   tok 0: logit 10.0 -> exp(0)    = 1.000 (p_max)
        //   tok 1: logit  9.0 -> exp(-1)   = 0.368 >= 0.05 * 1.0 (kept)
        //   tok 2..63: logit 5.0 -> exp(-5) = 0.00674 < 0.05 * 1.0 (pruned by min_p=0.05!)
        // Without min_p (62 garbage tokens * 0.00674 = 0.418 mass!), garbage tokens get sampled ~23% of the time!
        std::vector<float> logits(64, 5.0f);
        logits[0] = 10.0f;
        logits[1] = 9.0f;
        const std::map<int32_t, float> no_bias;

        qc::SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 64;
        sp.top_p = 1.0f;
        sp.min_p = 0.05f;
        sp.repeat_penalty = 1.0f;

        std::mt19937_64 rng(12345);
        int garbage_hits = 0;
        int tok0_hits = 0;
        int tok1_hits = 0;
        for (int i = 0; i < 2000; ++i) {
            const int32_t t = qc::sample_logits(
                logits.data(), static_cast<int>(logits.size()), sp, no_bias, nullptr, 0, 0, rng);
            if (t == 0) ++tok0_hits;
            else if (t == 1) ++tok1_hits;
            else ++garbage_hits;
        }
        check(garbage_hits == 0, "min_p=0.05 must prune 100% of low-prob garbage tokens (0/2000)");
        check(tok0_hits > 1000 && tok1_hits > 300, "min_p=0.05 must keep valid high-prob tokens 0 and 1");

        // Disabling min_p=0.0 restores tail sampling
        sp.min_p = 0.0f;
        int tail_hits = 0;
        for (int i = 0; i < 2000; ++i) {
            const int32_t t = qc::sample_logits(
                logits.data(), static_cast<int>(logits.size()), sp, no_bias, nullptr, 0, 0, rng);
            if (t >= 2) ++tail_hits;
        }
        check(tail_hits > 200, "min_p=0.0 disables filtering and allows tail tokens");

        // Extreme min_p=0.99 must ALWAYS preserve Top-1
        sp.min_p = 0.99f;
        int non_top1 = 0;
        for (int i = 0; i < 200; ++i) {
            const int32_t t = qc::sample_logits(
                logits.data(), static_cast<int>(logits.size()), sp, no_bias, nullptr, 0, 0, rng);
            if (t != 0) ++non_top1;
        }
        check(non_top1 == 0, "min_p=0.99 must always preserve Top-1 token");
    }

    // 3. Default repeat_penalty=1.05 suppresses verbatim loops under non-greedy sampling
    {
        const auto req = parse_json_or_die(R"json({"temperature": 0.7})json");
        const auto sp = qc::parse_sampling_params_json(req, 0.7f);
        check(std::fabs(sp.min_p - 0.05f) <= 1e-5f, "JSON default min_p is 0.05");
        check(std::fabs(sp.repeat_penalty - 1.05f) <= 1e-5f, "JSON non-greedy default repeat_penalty is 1.05");
        check(sp.has_penalties(false), "JSON non-greedy has_penalties(false) is true");

        // Token 0 slightly ahead (10.2 vs 10.0), but token 0 is in recent history -> 10.2 / 1.05 = 9.714 < 10.0!
        const std::vector<float> logits = { 10.2f, 10.0f, -5.0f, -5.0f };
        const std::vector<int32_t> recent = { 0 };
        const std::map<int32_t, float> no_bias;
        std::mt19937_64 rng(777);
        int tok0_pen = 0, tok1_pen = 0;
        for (int i = 0; i < 1000; ++i) {
            const int32_t t = qc::sample_logits(
                logits.data(), static_cast<int>(logits.size()), sp, no_bias,
                recent.data(), static_cast<int>(recent.size()), 0, rng);
            if (t == 0) ++tok0_pen;
            else if (t == 1) ++tok1_pen;
        }
        check(tok1_pen > tok0_pen, "repeat_penalty=1.05 must tilt sampling away from repeated token 0 toward fresh token 1");

        // Explicit repeat_penalty=1.0 disables penalty
        const auto req_off = parse_json_or_die(R"json({"temperature": 0.7, "repeat_penalty": 1.0, "min_p": 0.0})json");
        const auto sp_off = qc::parse_sampling_params_json(req_off, 0.7f);
        check(std::fabs(sp_off.repeat_penalty - 1.0f) <= 1e-5f, "explicit repeat_penalty=1.0 parsed");
        check(std::fabs(sp_off.min_p) <= 1e-6f, "explicit min_p=0.0 parsed");
        check(!sp_off.has_penalties(false), "explicit repeat_penalty=1.0 disables penalties");
    }

    std::printf("test_sampling_minp: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
