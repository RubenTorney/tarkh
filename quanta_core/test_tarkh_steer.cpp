// SPDX-License-Identifier: Apache-2.0
// Unit tests for qc::TarkhSteerRuntime (TSTEER01 binary container, SHA-256 integrity,
// exact Rank-1 refusal orthogonalization, 0-ULP opt-in OFF parity, and HC multi-stream parity).
#include "tarkh_steer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

static void write_test_steer(const std::string & path, int H, int L,
                             const std::vector<int> & layers,
                             const std::vector<float> & weights,
                             const std::vector<float> & dirs,
                             const std::string & kind = "abliteration_projection",
                             bool corrupt_sha = false) {
    const size_t n = layers.size();
    const size_t w_bytes = n * sizeof(float);
    const size_t dirs_off = (w_bytes + 63u) & ~size_t(63u);
    const size_t d_bytes = n * static_cast<size_t>(H) * sizeof(float);
    std::vector<uint8_t> payload(dirs_off + d_bytes, 0);
    std::memcpy(payload.data(), weights.data(), w_bytes);
    std::memcpy(payload.data() + dirs_off, dirs.data(), d_bytes);

    qc::tarkh::Sha256 sha;
    sha.update(payload.data(), payload.size());
    std::string hex = sha.final_hex();
    if (corrupt_sha) hex[0] = (hex[0] == '0') ? '1' : '0';

    std::string larr = "[";
    for (size_t i = 0; i < layers.size(); ++i) {
        if (i) larr += ",";
        larr += std::to_string(layers[i]);
    }
    larr += "]";

    std::string hdr = "{\"format\":\"TSTEER01\",\"name\":\"test_refusal\",\"kind\":\"" + kind +
                      "\",\"method\":\"heretic_optuna\",\"model_type\":\"qwen3\",\"hidden_size\":" +
                      std::to_string(H) + ",\"num_layers\":" + std::to_string(L) +
                      ",\"layer_indices\":" + larr + ",\"default_strength\":1.0,\"payload_sha256\":\"" +
                      hex + "\"}";
    while (((16u + hdr.size()) & 63u) != 0) hdr.push_back(' ');

    std::ofstream ofs(path, std::ios::binary);
    ofs.write("TSTEER01", 8);
    uint64_t hlen = hdr.size();
    ofs.write(reinterpret_cast<const char *>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    ofs.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

int main() {
    std::printf("=== test_tarkh_steer (TSTEER01 format + Rank-1 orthogonalization + 0-ULP OFF) ===\n");
    const int H = 64;
    const int L = 8;
    std::vector<int> layers = {2, 5};
    std::vector<float> weights = {1.0f, 0.5f};
    std::vector<float> dirs(2 * H, 0.0f);
    for (int i = 0; i < H; ++i) {
        dirs[i] = std::sin(static_cast<float>(i + 1) * 0.31f);
        dirs[H + i] = std::cos(static_cast<float>(i + 1) * 0.17f);
    }

    const std::string p_ok = "/tmp/test_tarkh_steer_ok.steer";
    const std::string p_bad = "/tmp/test_tarkh_steer_bad.steer";
    write_test_steer(p_ok, H, L, layers, weights, dirs, "abliteration_projection", false);
    write_test_steer(p_bad, H, L, layers, weights, dirs, "abliteration_projection", true);

    // 1. Corrupt SHA-256 must fail closed
    {
        qc::TarkhSteerRuntime bad;
        bool threw = false;
        try { bad.load(p_bad, H, true); } catch (...) { threw = true; }
        CHECK(threw, "Corrupt SHA-256 payload must throw");
        std::printf("  [OK] 1. Corrupt SHA-256 rejected cleanly\n");
    }

    // 2. Load valid steer: strictly OFF by default (0-ULP no-op)
    qc::TarkhSteerRuntime steer;
    CHECK(steer.load(p_ok, H, true), "Valid steer file must load");
    CHECK(steer.loaded(), "steer.loaded() true");
    CHECK(!steer.enabled(), "steer must default to disabled (opt-in)");
    CHECK(!steer.active(), "steer must default to inactive");

    std::vector<float> x0(H);
    for (int i = 0; i < H; ++i) x0[i] = static_cast<float>((i % 7) - 3) * 0.45f + 0.8f * dirs[i];
    std::vector<float> x_off = x0;
    steer.apply_layer_inplace(2, x_off.data(), H);
    for (int i = 0; i < H; ++i) {
        CHECK(std::memcmp(&x_off[i], &x0[i], sizeof(float)) == 0, "OFF mode must be 0-ULP identical");
    }
    std::printf("  [OK] 2. Default OFF mode is 0-ULP identical to stock\n");

    // 3. Enabled at strength=1.0 -> exact Rank-1 orthogonality at layer 2 (weight=1.0)
    steer.set_enabled(true);
    steer.set_strength(1.0f);
    CHECK(steer.active(), "steer active when enabled");
    std::vector<float> x_on = x0;
    steer.apply_layer_inplace(2, x_on.data(), H);

    // Compute unit r2 and check dot(x_on, r2) ~ 0
    double n2 = 0.0;
    for (int i = 0; i < H; ++i) n2 += static_cast<double>(dirs[i]) * static_cast<double>(dirs[i]);
    double dot_before = 0.0, dot_after = 0.0;
    for (int i = 0; i < H; ++i) {
        const double r = dirs[i] / std::sqrt(n2);
        dot_before += x0[i] * r;
        dot_after += x_on[i] * r;
    }
    CHECK(std::fabs(dot_before) > 0.5, "Non-trivial initial projection");
    CHECK(std::fabs(dot_after) < 1e-5, "Post-projection dot product must be ~0");

    // Unsteered layer (layer 3) must remain 0-ULP untouched even when enabled
    std::vector<float> x_unsteered = x0;
    steer.apply_layer_inplace(3, x_unsteered.data(), H);
    for (int i = 0; i < H; ++i) {
        CHECK(std::memcmp(&x_unsteered[i], &x0[i], sizeof(float)) == 0, "Unsteered layer must be untouched");
    }
    std::printf("  [OK] 3. Exact Rank-1 orthogonality (dot %.4f -> %.2e) & unsteered layers untouched\n",
                dot_before, dot_after);

    // 4. Batch + Hyper-Connection HC=4 parity (B=1 vs B=4 exact 0-ULP)
    constexpr int HC = 4;
    std::vector<float> hc_single(HC * H);
    for (int i = 0; i < HC * H; ++i) hc_single[i] = std::sin(static_cast<float>(i) * 0.13f);
    std::vector<float> hc_batch(2 * HC * H);
    std::memcpy(hc_batch.data(), hc_single.data(), HC * H * sizeof(float));
    std::memcpy(hc_batch.data() + HC * H, hc_single.data(), HC * H * sizeof(float));

    steer.apply_hc_layer_inplace(2, hc_single.data(), HC, H);
    steer.apply_hc_layer_batch_inplace(2, hc_batch.data(), 2, HC, H);
    for (int i = 0; i < HC * H; ++i) {
        CHECK(std::memcmp(&hc_single[i], &hc_batch[i], sizeof(float)) == 0, "HC batch[0] parity");
        CHECK(std::memcmp(&hc_single[i], &hc_batch[HC * H + i], sizeof(float)) == 0, "HC batch[1] parity");
    }
    std::printf("  [OK] 4. Batch & Hyper-Connection HC=4 exact 0-ULP parity\n");

    std::remove(p_ok.c_str());
    std::remove(p_bad.c_str());
    std::printf("ALL TSTEER01 TESTS PASSED!\n");
    return 0;
}
