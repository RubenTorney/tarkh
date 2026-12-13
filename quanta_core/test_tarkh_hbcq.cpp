// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// TARKH002 Pure-Binary H-BCQ Conformance, 0-ULP SIMD Parity & Container Verification Suite.
//   Test 1: 0-ULP exact parity (Scalar vs AVX2/NEON TBL vs independent spec FP64 reference)
//           across hbcq1, hbcq2, hbcq3, hbcq4, hbcq1p5, hbcq2p5 + Hadamard-128 + decode_hbcq_row_orig_f32 + L2 norm
//   Test 2: Full TARKH002 container round-trip (mmap + TarkhFile::open + SHA-256 tamper & fault rejection + TARKH001 compat)
//   Test 3: Batched matmul_batch (B=1, 4, 8), row-slicing [r0, r1), ThreadPool 1T vs 4T 0-ULP parity,
//           and ExactLmHeadIndex / HotVocabHead H-BCQ4 parity

#include "tarkh_container.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace qc::tarkh;

namespace {

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

uint16_t f32_to_f16_ref(float f) {
    uint32_t x = f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

const char * active_hbcq_isa() {
#if defined(__AVX2__)
    return "x86_64 AVX2 (vpshufb)";
#elif defined(__aarch64__)
    return "ARM64 NEON (vqtbl1q)";
#else
    return "Scalar";
#endif
}

struct OwnedHbcqMatrix {
    HbcqCode code = HbcqCode::Unknown;
    int N = 0;
    int K = 0;
    int rot_in = 128;
    std::vector<uint8_t> data;
    std::vector<uint8_t> row_kbits;
    std::vector<uint64_t> row_off;

    HbcqMatrixView view() const {
        HbcqMatrixView v{};
        v.code = code;
        v.N = N;
        v.K = K;
        v.group_size = 128;
        v.rot_in = rot_in;
        v.rot_out = 1;
        v.data = data.data();
        v.data_nbytes = data.size();
        v.row_kbits = row_kbits.empty() ? nullptr : row_kbits.data();
        v.row_off   = row_off.empty()   ? nullptr : row_off.data();
        return v;
    }
};

OwnedHbcqMatrix make_random_hbcq(HbcqCode code, int N, int K, int rot_in, uint32_t seed) {
    OwnedHbcqMatrix m;
    m.code = code;
    m.N = N;
    m.K = K;
    m.rot_in = rot_in;
    const int n_g = K / 128;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d_mu(-127, 127);
    std::uniform_int_distribution<int> d_aq(0, 255);
    std::uniform_int_distribution<int> d_byte(0, 255);
    std::uniform_real_distribution<float> d_smu(1e-4f, 5e-3f);
    std::uniform_real_distribution<float> d_sa(5e-4f, 1.5e-2f);

    const bool mixed = hbcq_is_mixed(code);
    if (mixed) {
        m.row_kbits.resize(static_cast<size_t>(N));
        m.row_off.resize(static_cast<size_t>(N));
    }

    std::vector<int> ks(static_cast<size_t>(N));
    size_t total_bytes = 0;
    for (int r = 0; r < N; ++r) {
        int kr = 1;
        if (!mixed) {
            kr = hbcq_uniform_k(code);
        } else if (code == HbcqCode::HBCQ1p5) {
            // Mix 1-bit and 2-bit rows (plus occasional 3-bit row to test full 1..4 mixed packing)
            kr = (r % 5 == 0) ? 2 : ((r % 7 == 0) ? 3 : 1);
        } else { // HBCQ2p5
            kr = (r % 3 == 0) ? 3 : ((r % 11 == 0) ? 4 : ((r % 5 == 0) ? 1 : 2));
        }
        ks[static_cast<size_t>(r)] = kr;
        if (mixed) {
            m.row_kbits[static_cast<size_t>(r)] = static_cast<uint8_t>(kr);
            m.row_off[static_cast<size_t>(r)]   = static_cast<uint64_t>(total_bytes);
        }
        total_bytes += hbcq_row_bytes(kr, K);
    }

    m.data.resize(total_bytes, 0);
    size_t off = 0;
    for (int r = 0; r < N; ++r) {
        const int kr = ks[static_cast<size_t>(r)];
        uint8_t * rp = m.data.data() + off;
        const uint16_t smu_h = f32_to_f16_ref(d_smu(rng));
        std::memcpy(rp, &smu_h, 2);
        for (int b = 0; b < kr; ++b) {
            const uint16_t sa_h = f32_to_f16_ref(d_sa(rng) * std::pow(0.5f, static_cast<float>(b)));
            std::memcpy(rp + 2 + 2 * b, &sa_h, 2);
        }
        uint8_t * gp = rp + 2 * (1 + kr);
        for (int g = 0; g < n_g; ++g) {
            gp[0] = static_cast<uint8_t>(static_cast<int8_t>(d_mu(rng)));
            for (int b = 0; b < kr; ++b) {
                gp[1 + b] = static_cast<uint8_t>(d_aq(rng));
            }
            uint8_t * bits = gp + 1 + kr;
            for (int b = 0; b < kr * 16; ++b) {
                bits[b] = static_cast<uint8_t>(d_byte(rng));
            }
            gp += 1 + 17 * kr;
        }
        off += hbcq_row_bytes(kr, K);
    }
    return m;
}

// Completely independent TARKH002 spec FP64 reference directly from /tmp/TARKH002_SPEC.md!
// Computes exact rotated row weights w_rot[K] and exact A8 dot product against xq[K] & sx.
void spec_ref_row_and_dot(const OwnedHbcqMatrix & m, int row,
                          const int8_t * xq, float sx,
                          std::vector<double> & w_rot_out,
                          float & y_exact_out,
                          double & l2_norm_out) {
    const int K = m.K;
    const int n_g = K / 128;
    const int k = m.row_kbits.empty() ? hbcq_uniform_k(m.code) : static_cast<int>(m.row_kbits[static_cast<size_t>(row)]);
    const uint64_t off = m.row_off.empty()
        ? static_cast<uint64_t>(row) * static_cast<uint64_t>(hbcq_row_bytes(k, K))
        : m.row_off[static_cast<size_t>(row)];
    const uint8_t * rp = m.data.data() + off;

    uint16_t h16 = 0;
    std::memcpy(&h16, rp, 2);
    const double s_mu = static_cast<double>(f16_to_f32(h16));
    double s_a[4] = {};
    for (int b = 0; b < k; ++b) {
        std::memcpy(&h16, rp + 2 + 2 * b, 2);
        s_a[b] = static_cast<double>(f16_to_f32(h16));
    }

    w_rot_out.assign(static_cast<size_t>(K), 0.0);
    int64_t acc_mu = 0;
    int64_t acc_a[4] = { 0, 0, 0, 0 };
    const uint8_t * gp = rp + 2 * (1 + k);
    for (int g = 0; g < n_g; ++g, gp += (1 + 17 * k)) {
        const int32_t mu_q = static_cast<int32_t>(static_cast<int8_t>(gp[0]));
        int64_t sum_xg = 0;
        for (int j = 0; j < 128; ++j) {
            sum_xg += static_cast<int64_t>(xq[g * 128 + j]);
            w_rot_out[static_cast<size_t>(g * 128 + j)] = static_cast<double>(mu_q) * s_mu;
        }
        acc_mu += static_cast<int64_t>(mu_q) * sum_xg;

        const uint8_t * bits = gp + 1 + k;
        for (int b = 0; b < k; ++b) {
            const uint8_t aq = gp[1 + b];
            const double alpha = static_cast<double>(aq) * s_a[b];
            int64_t dot_b = 0;
            for (int j = 0; j < 128; ++j) {
                const int bit = (bits[b * 16 + (j >> 3)] >> (j & 7)) & 1;
                const int sgn = bit ? +1 : -1;
                dot_b += static_cast<int64_t>(sgn) * static_cast<int64_t>(xq[g * 128 + j]);
                w_rot_out[static_cast<size_t>(g * 128 + j)] += alpha * static_cast<double>(sgn);
            }
            acc_a[b] += static_cast<int64_t>(aq) * dot_b;
        }
    }

    double acc = s_mu * static_cast<double>(acc_mu);
    for (int b = 0; b < k; ++b) {
        acc += s_a[b] * static_cast<double>(acc_a[b]);
    }
    y_exact_out = static_cast<float>(acc * static_cast<double>(sx));

    double sq = 0.0;
    for (int j = 0; j < K; ++j) sq += w_rot_out[static_cast<size_t>(j)] * w_rot_out[static_cast<size_t>(j)];
    l2_norm_out = std::sqrt(sq);
}

// ============================================================================
// TEST 1: 0-ULP Exact Parity (Scalar vs AVX2/NEON TBL vs Spec FP64 Reference)
// ============================================================================

bool run_test1_zero_ulp_parity() {
    std::printf("=== TEST 1: 0-ULP Parity (Scalar vs %s vs Spec FP64) ===\n", active_hbcq_isa());

    const HbcqCode all_codes[] = {
        HbcqCode::HBCQ1, HbcqCode::HBCQ2, HbcqCode::HBCQ3, HbcqCode::HBCQ4,
        HbcqCode::HBCQ1p5, HbcqCode::HBCQ2p5
    };
    const std::pair<int, int> shapes[] = {
        { 1, 128 },
        { 3, 256 },
        { 7, 384 },   // odd n_g=3 -> odd row_bytes for k=2 (tests unaligned row starts!)
        { 16, 512 },
        { 17, 384 },
        { 33, 640 },  // odd n_g=5, non-mult-16 N
        { 64, 2048 }  // full Qwen4 hidden_size=2048
    };

    std::mt19937 rng(20260405u);
    std::normal_distribution<float> nd(0.0f, 1.25f);

    int total_cases = 0;
    double worst_decode_err = 0.0;
    double worst_l2_err = 0.0;
    double worst_a8_rel_err = 0.0;

    for (HbcqCode code : all_codes) {
        for (const auto & [N, K] : shapes) {
            const int rot_in = (K >= 256 && (total_cases & 1) == 0) ? 128 : 1;
            OwnedHbcqMatrix mat = make_random_hbcq(code, N, K, rot_in, 1000u + static_cast<uint32_t>(total_cases));
            HbcqMatrixView W = mat.view();

            std::vector<float> x(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) x[static_cast<size_t>(j)] = nd(rng);

            QuantInputA8 xq;
            quantize_a8_hbcq(x.data(), K, rot_in, nullptr, nullptr, false, xq);
            if (!xq.has_hbcq || xq.K != K) {
                std::printf("  FAIL: quantize_a8_hbcq did not build LUT\n");
                return false;
            }
            HbcqActLut lut;
            build_hbcq_lut(x.data(), K, rot_in, nullptr, nullptr, false, lut);

            std::vector<float> y_scalar(static_cast<size_t>(N), 0.0f);
            std::vector<float> y_simd(static_cast<size_t>(N), 0.0f);
            std::vector<float> y_q8(static_cast<size_t>(N), 0.0f);
            std::vector<float> y_f32(static_cast<size_t>(N), 0.0f);

            matvec_lut_scalar(W, lut, y_scalar.data());
            matvec_lut(W, lut, y_simd.data(), nullptr);
            matvec_q8(W, xq, y_q8.data(), nullptr);
            matvec(W, x.data(), y_f32.data(), nullptr);

            // Also test fallback matvec_q8 when xq.has_hbcq == false
            QuantInputA8 xq_nolut = xq;
            xq_nolut.has_hbcq = false;
            xq_nolut.hbcq_lo.clear();
            xq_nolut.hbcq_hi.clear();
            xq_nolut.hbcq_sum_xg.clear();
            std::vector<float> y_q8_nolut(static_cast<size_t>(N), 0.0f);
            matvec_q8(W, xq_nolut, y_q8_nolut.data(), nullptr);

            std::vector<double> w_rot;
            std::vector<float> dec_orig(static_cast<size_t>(K));
            double sum_sq_err = 0.0, sum_sq_norm = 0.0;
            double x_l2_sq = 0.0;
            for (int j = 0; j < K; ++j) x_l2_sq += static_cast<double>(x[static_cast<size_t>(j)]) * static_cast<double>(x[static_cast<size_t>(j)]);

            for (int r = 0; r < N; ++r) {
                float y_spec = 0.0f;
                double l2_spec = 0.0;
                spec_ref_row_and_dot(mat, r, xq.q.data(), xq.scale, w_rot, y_spec, l2_spec);

                const float y_er = exact_row_dot_lut(W, r, lut.view());
                const uint32_t b_spec   = f32_bits(y_spec);
                const uint32_t b_scalar = f32_bits(y_scalar[static_cast<size_t>(r)]);
                const uint32_t b_simd   = f32_bits(y_simd[static_cast<size_t>(r)]);
                const uint32_t b_q8     = f32_bits(y_q8[static_cast<size_t>(r)]);
                const uint32_t b_f32    = f32_bits(y_f32[static_cast<size_t>(r)]);
                const uint32_t b_nolut  = f32_bits(y_q8_nolut[static_cast<size_t>(r)]);
                const uint32_t b_er     = f32_bits(y_er);

                if (b_spec != b_scalar || b_spec != b_simd || b_spec != b_q8 ||
                    b_spec != b_f32 || b_spec != b_nolut || b_spec != b_er) {
                    std::printf("  FAIL [%s N=%d K=%d rot=%d row=%d]: 0-ULP mismatch! "
                                "spec=%.8g scalar=%.8g simd=%.8g q8=%.8g f32=%.8g nolut=%.8g er=%.8g\n",
                                hbcq_code_name(code), N, K, rot_in, r,
                                y_spec, y_scalar[r], y_simd[r], y_q8[r], y_f32[r], y_q8_nolut[r], y_er);
                    return false;
                }

                // Check decode_hbcq_row_orig_f32 against independent W_rot * H_rot_in
                decode_hbcq_row_orig_f32(W, r, dec_orig.data());
                std::vector<float> ref_orig(static_cast<size_t>(K));
                for (int j = 0; j < K; ++j) ref_orig[static_cast<size_t>(j)] = static_cast<float>(w_rot[static_cast<size_t>(j)]);
                if (rot_in > 1) fwht_f32_inplace(ref_orig.data(), static_cast<size_t>(K), rot_in);

                double max_row_diff = 0.0;
                double dot_fp64 = 0.0;
                for (int j = 0; j < K; ++j) {
                    const double d = std::fabs(static_cast<double>(dec_orig[static_cast<size_t>(j)]) -
                                               static_cast<double>(ref_orig[static_cast<size_t>(j)]));
                    if (d > max_row_diff) max_row_diff = d;
                    dot_fp64 += static_cast<double>(ref_orig[static_cast<size_t>(j)]) * static_cast<double>(x[static_cast<size_t>(j)]);
                }
                if (max_row_diff > worst_decode_err) worst_decode_err = max_row_diff;
                if (max_row_diff > 1e-5) {
                    std::printf("  FAIL [%s row=%d]: decode_hbcq_row_orig_f32 diff=%.3e\n",
                                hbcq_code_name(code), r, max_row_diff);
                    return false;
                }
                const double e_a8 = static_cast<double>(y_simd[static_cast<size_t>(r)]) - dot_fp64;
                sum_sq_err += e_a8 * e_a8;
                sum_sq_norm += (l2_spec * l2_spec) * (x_l2_sq / static_cast<double>(K));

                // Check exact popcount L2 norm identity
                const double l2_got = static_cast<double>(hbcq_row_l2_norm(W, r));
                const double l2_rel = std::fabs(l2_got - l2_spec) / std::max(l2_spec, 1e-12);
                if (l2_rel > worst_l2_err) worst_l2_err = l2_rel;
                if (l2_rel > 1e-5) {
                    std::printf("  FAIL [%s row=%d]: hbcq_row_l2_norm rel_err=%.3e (got=%.8g ref=%.8g)\n",
                                hbcq_code_name(code), r, l2_rel, l2_got, l2_spec);
                    return false;
                }
            }

            const double rel_a8 = std::sqrt(sum_sq_err / std::max(sum_sq_norm, 1e-12));
            if (rel_a8 > worst_a8_rel_err) worst_a8_rel_err = rel_a8;
            if (rel_a8 > 0.05) {
                std::printf("  FAIL [%s N=%d K=%d]: A8 matvec vs FP64 W_orig*x norm_rel_err=%.4f (>5%%)\n",
                            hbcq_code_name(code), N, K, rel_a8);
                return false;
            }
            ++total_cases;
        }
    }

    std::printf("  PASS: %d/%d code×shape matrices 0-ULP bit-exact (max decode err=%.2e, max L2 rel=%.2e, max A8 rel=%.4f)\n",
                total_cases, total_cases, worst_decode_err, worst_l2_err, worst_a8_rel_err);
    return true;
}

// ============================================================================
// TEST 2: Full TARKH002 Container Round-Trip, SHA-256 & Strict Validation
// ============================================================================

struct ContainerBuilder {
    std::string magic = "TARKH002";
    int version = 2;
    std::vector<uint8_t> payload;
    std::map<std::string, std::pair<uint64_t, uint64_t>> files;
    std::map<std::string, std::string> tensor_json;
    std::map<std::string, std::string> tensor_sha;

    std::pair<uint64_t, uint64_t> append_span(const void * ptr, size_t nbytes) {
        const size_t aligned = (payload.size() + 63u) & ~size_t(63u);
        payload.resize(aligned, 0);
        const uint64_t off = static_cast<uint64_t>(aligned);
        if (nbytes > 0) {
            payload.resize(aligned + nbytes);
            std::memcpy(payload.data() + aligned, ptr, nbytes);
        }
        return { off, static_cast<uint64_t>(nbytes) };
    }

    void add_file(const std::string & name, const std::string & content) {
        files[name] = append_span(content.data(), content.size());
    }

    void add_hbcq(const std::string & name, const OwnedHbcqMatrix & m,
                  uint64_t override_data_nbytes = UINT64_MAX,
                  int override_group_size = 128,
                  int override_rot_out = 1,
                  bool force_row_meta = false) {
        auto [d_off, d_nb] = append_span(m.data.data(), m.data.size());
        const uint64_t rec_d_nb = (override_data_nbytes == UINT64_MAX) ? d_nb : override_data_nbytes;

        std::map<std::string, std::pair<uint64_t, uint64_t>> spans;
        spans["data"] = { d_off, rec_d_nb };

        std::ostringstream js;
        js << "{\"kind\":\"hbcq\",\"code\":\"" << hbcq_code_name(m.code) << "\","
           << "\"shape\":[" << m.N << "," << m.K << "],"
           << "\"group_size\":" << override_group_size << ","
           << "\"rot_in\":" << m.rot_in << ","
           << "\"rot_out\":" << override_rot_out << ","
           << "\"data\":{\"offset\":" << d_off << ",\"nbytes\":" << rec_d_nb << "}";

        if (hbcq_is_mixed(m.code) || force_row_meta) {
            std::vector<uint8_t> kb = m.row_kbits;
            std::vector<uint64_t> ro = m.row_off;
            if (kb.empty()) kb.assign(static_cast<size_t>(m.N), 2);
            if (ro.empty()) ro.assign(static_cast<size_t>(m.N), 0);
            auto [k_off, k_nb] = append_span(kb.data(), kb.size());
            auto [o_off, o_nb] = append_span(ro.data(), ro.size() * 8u);
            spans["row_kbits"] = { k_off, k_nb };
            spans["row_off"]   = { o_off, o_nb };
            js << ",\"row_kbits\":{\"offset\":" << k_off << ",\"nbytes\":" << k_nb << "}"
               << ",\"row_off\":{\"offset\":" << o_off << ",\"nbytes\":" << o_nb << "}";
        }
        js << "}";
        tensor_json[name] = js.str();

        // Hash spans in sorted key order ("data", "row_kbits", "row_off")
        Sha256 ht;
        for (const auto & [pn, sp] : spans) {
            (void)pn;
            if (sp.first + sp.second <= payload.size()) {
                ht.update(payload.data() + sp.first, static_cast<size_t>(sp.second));
            }
        }
        tensor_sha[name] = ht.final_hex();
    }

    void add_exact_f32(const std::string & name, const std::vector<float> & vals) {
        auto [off, nb] = append_span(vals.data(), vals.size() * sizeof(float));
        std::ostringstream js;
        js << "{\"kind\":\"exact\",\"dtype\":\"F32\",\"shape\":[" << vals.size() << "],"
           << "\"data\":{\"offset\":" << off << ",\"nbytes\":" << nb << "}}";
        tensor_json[name] = js.str();
        Sha256 ht;
        ht.update(payload.data() + off, static_cast<size_t>(nb));
        tensor_sha[name] = ht.final_hex();
    }

    std::vector<uint8_t> build_bytes() const {
        std::ostringstream ts_ss;
        ts_ss << "{";
        bool first = true;
        for (const auto & [k, h] : tensor_sha) {
            if (!first) ts_ss << ",";
            first = false;
            ts_ss << "\"" << k << "\":\"" << h << "\"";
        }
        ts_ss << "}";
        const std::string ts_str = ts_ss.str();

        std::ostringstream t_ss;
        t_ss << "{";
        first = true;
        for (const auto & [k, j] : tensor_json) {
            if (!first) t_ss << ",";
            first = false;
            t_ss << "\"" << k << "\":" << j;
        }
        t_ss << "}";
        const std::string t_str = t_ss.str();

        Sha256 hw;
        hw.update("{\"tensor_sha256\":");
        hw.update(ts_str.data(), ts_str.size());
        hw.update(",\"tensors\":");
        hw.update(t_str.data(), t_str.size());
        hw.update("}");
        const std::string weights_sha = hw.final_hex();

        std::ostringstream f_ss;
        f_ss << "{";
        first = true;
        for (const auto & [fn, sp] : files) {
            if (!first) f_ss << ",";
            first = false;
            f_ss << "\"" << fn << "\":{\"offset\":" << sp.first << ",\"nbytes\":" << sp.second << "}";
        }
        f_ss << "}";

        const std::string zeros64(64, '0');
        auto make_hdr = [&](const std::string & sig_hex) {
            std::ostringstream h;
            h << "{\"format\":\"tarkh\",\"version\":" << version
              << ",\"model_type\":\"test_hbcq\""
              << ",\"meta\":{\"snapshot\":\"test-snap\","
              << "\"weights_sha256\":\"" << weights_sha << "\","
              << "\"signature\":\"" << sig_hex << "\","
              << "\"tensor_sha256\":" << ts_str << "}";
            if (!files.empty()) {
                h << ",\"files\":" << f_ss.str();
            }
            h << ",\"tensors\":" << t_str << "}";
            return h.str();
        };

        std::string hdr0 = make_hdr(zeros64);
        Sha256 hs;
        hs.update(hdr0.data(), hdr0.size());
        const std::string sig_hex = hs.final_hex();
        std::string hdr = make_hdr(sig_hex);
        const size_t pad_rem = (16u + hdr.size()) & 63u;
        const size_t pad_spaces = pad_rem ? (64u - pad_rem) : 0u;
        hdr.append(pad_spaces, ' ');

        const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
        const size_t pay_off = 16u + static_cast<size_t>(hdr_len);

        std::vector<uint8_t> out(pay_off + payload.size(), 0);
        std::memcpy(out.data(), magic.data(), 8);
        std::memcpy(out.data() + 8, &hdr_len, 8);
        std::memcpy(out.data() + 16, hdr.data(), hdr.size());
        if (!payload.empty()) {
            std::memcpy(out.data() + pay_off, payload.data(), payload.size());
        }
        return out;
    }

    void write_to(const std::string & path) const {
        auto bytes = build_bytes();
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
};

bool expect_open_fails(const std::string & path, bool verify_hashes, const char * label) {
    try {
        TarkhFile f;
        f.open(path, verify_hashes);
        std::printf("  FAIL: expected rejection for '%s' but TarkhFile::open succeeded\n", label);
        return false;
    } catch (const std::exception &) {
        return true;
    }
}

bool run_test2_container_roundtrip() {
    std::printf("=== TEST 2: TARKH002 Container Round-Trip, SHA-256 & Validation ===\n");
    const std::string tmp_base = "/tmp/test_tarkh_hbcq_" + std::to_string(::getpid());
    const std::string path_v2 = tmp_base + "_v2.tarkh";
    const std::string path_v1 = tmp_base + "_v1.tarkh";
    const std::string path_bad = tmp_base + "_bad.tarkh";

    auto cleanup = [&]() {
        ::unlink(path_v2.c_str());
        ::unlink(path_v1.c_str());
        ::unlink(path_bad.c_str());
    };

    OwnedHbcqMatrix m1   = make_random_hbcq(HbcqCode::HBCQ1,   17, 256, 128, 101);
    OwnedHbcqMatrix m2   = make_random_hbcq(HbcqCode::HBCQ2,   19, 384, 128, 102);
    OwnedHbcqMatrix m3   = make_random_hbcq(HbcqCode::HBCQ3,   16, 256, 128, 103);
    OwnedHbcqMatrix m4   = make_random_hbcq(HbcqCode::HBCQ4,   32, 512, 128, 104);
    OwnedHbcqMatrix m1p5 = make_random_hbcq(HbcqCode::HBCQ1p5, 25, 384, 128, 105);
    OwnedHbcqMatrix m2p5 = make_random_hbcq(HbcqCode::HBCQ2p5, 27, 512, 128, 106);
    std::vector<float> norm_w(256, 1.25f);

    ContainerBuilder b;
    b.add_file("config.json", "{\"model_type\":\"test_hbcq\",\"hidden_size\":256}");
    b.add_hbcq("w_hbcq1", m1);
    b.add_hbcq("w_hbcq2", m2);
    b.add_hbcq("w_hbcq3", m3);
    b.add_hbcq("w_hbcq4", m4);
    b.add_hbcq("w_hbcq1p5", m1p5);
    b.add_hbcq("w_hbcq2p5", m2p5);
    b.add_exact_f32("model.norm.weight", norm_w);
    b.write_to(path_v2);

    // 2.1 Open valid TARKH002 container with verify_hashes=true
    {
        TarkhFile f;
        f.open(path_v2, /*verify_hashes=*/true);
        if (f.version() != 2 || !f.has_embedded_file("config.json")) {
            std::printf("  FAIL: version=%d or missing embedded config.json\n", f.version());
            cleanup();
            return false;
        }
        auto check_mat = [&](const char * name, const OwnedHbcqMatrix & ref) -> bool {
            const TensorRecord & rec = f.tensor(name);
            if (rec.kind != StorageKind::TarkhBCQ) {
                std::printf("  FAIL: '%s' kind != TarkhBCQ\n", name);
                return false;
            }
            HbcqMatrixView W = rec.as_hbcq();
            if (W.code != ref.code || W.N != ref.N || W.K != ref.K || W.rot_in != ref.rot_in) {
                std::printf("  FAIL: '%s' metadata mismatch\n", name);
                return false;
            }
            std::vector<float> x(static_cast<size_t>(ref.K));
            for (int j = 0; j < ref.K; ++j) x[static_cast<size_t>(j)] = std::sin(0.13f * static_cast<float>(j + 1));
            std::vector<float> y_file(static_cast<size_t>(ref.N));
            std::vector<float> y_mem(static_cast<size_t>(ref.N));
            matvec(W, x.data(), y_file.data(), nullptr);
            matvec(ref.view(), x.data(), y_mem.data(), nullptr);
            for (int r = 0; r < ref.N; ++r) {
                if (f32_bits(y_file[static_cast<size_t>(r)]) != f32_bits(y_mem[static_cast<size_t>(r)])) {
                    std::printf("  FAIL: '%s' mmap matvec != in-memory matvec at row %d\n", name, r);
                    return false;
                }
            }
            // Verify decode_rotated_f32 and decode_orig_f32 on TarkhFile
            std::vector<float> dec_rot = f.decode_rotated_f32(name);
            std::vector<float> dec_ori = f.decode_orig_f32(name);
            if (dec_rot.size() != static_cast<size_t>(ref.N) * static_cast<size_t>(ref.K) ||
                dec_ori.size() != dec_rot.size()) {
                std::printf("  FAIL: '%s' decode size mismatch\n", name);
                return false;
            }
            std::vector<float> row0_ori(static_cast<size_t>(ref.K));
            decode_hbcq_row_orig_f32(W, 0, row0_ori.data());
            for (int j = 0; j < ref.K; ++j) {
                if (std::fabs(row0_ori[static_cast<size_t>(j)] - dec_ori[static_cast<size_t>(j)]) > 1e-5f) {
                    std::printf("  FAIL: '%s' decode_orig_f32 != decode_hbcq_row_orig_f32\n", name);
                    return false;
                }
            }
            return true;
        };
        if (!check_mat("w_hbcq1", m1) || !check_mat("w_hbcq2", m2) || !check_mat("w_hbcq3", m3) ||
            !check_mat("w_hbcq4", m4) || !check_mat("w_hbcq1p5", m1p5) || !check_mat("w_hbcq2p5", m2p5)) {
            cleanup();
            return false;
        }
    }

    // 2.2 Tamper rejection (flip 1 bit in payload -> verify_hashes=true MUST reject!)
    {
        std::vector<uint8_t> bytes = b.build_bytes();
        bytes[bytes.size() - 17] ^= 0x01u;
        std::ofstream ofs(path_bad, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ofs.close();
        if (!expect_open_fails(path_bad, true, "tampered payload byte")) {
            cleanup();
            return false;
        }
    }

    // 2.3 Bad magic rejection
    {
        ContainerBuilder bad;
        bad.magic = "BADMAGIC";
        bad.add_hbcq("w", m1);
        bad.write_to(path_bad);
        if (!expect_open_fails(path_bad, false, "bad magic")) { cleanup(); return false; }
    }

    // 2.4 Wrong uniform data.nbytes
    {
        ContainerBuilder bad;
        bad.add_hbcq("w", m2, /*override_data_nbytes=*/m2.data.size() - 1);
        bad.write_to(path_bad);
        if (!expect_open_fails(path_bad, false, "wrong uniform data.nbytes")) { cleanup(); return false; }
    }

    // 2.5 Invalid group_size / rot_out / forbidden row_kbits on uniform code
    {
        ContainerBuilder bad;
        bad.add_hbcq("w", m2, UINT64_MAX, /*group_size=*/64);
        bad.write_to(path_bad);
        if (!expect_open_fails(path_bad, false, "group_size != 128")) { cleanup(); return false; }
    }
    {
        ContainerBuilder bad;
        bad.add_hbcq("w", m2, UINT64_MAX, 128, /*rot_out=*/16);
        bad.write_to(path_bad);
        if (!expect_open_fails(path_bad, false, "rot_out != 1")) { cleanup(); return false; }
    }
    {
        ContainerBuilder bad;
        bad.add_hbcq("w", m2, UINT64_MAX, 128, 1, /*force_row_meta=*/true);
        bad.write_to(path_bad);
        if (!expect_open_fails(path_bad, false, "row_kbits on uniform code")) { cleanup(); return false; }
    }

    // 2.6 Mixed code: invalid row_kbits (0 and 5) and out-of-bounds row_off
    {
        OwnedHbcqMatrix bad_m = m1p5;
        bad_m.row_kbits[3] = 0;
        ContainerBuilder bad;
        bad.add_hbcq("w", bad_m);
        bad.write_to(path_bad);
        if (!expect_open_fails(path_bad, false, "row_kbits == 0")) { cleanup(); return false; }
    }
    {
        OwnedHbcqMatrix bad_m = m1p5;
        bad_m.row_kbits[3] = 5;
        ContainerBuilder bad;
        bad.add_hbcq("w", bad_m);
        bad.write_to(path_bad);
        if (!expect_open_fails(path_bad, false, "row_kbits == 5")) { cleanup(); return false; }
    }
    {
        OwnedHbcqMatrix bad_m = m1p5;
        bad_m.row_off[bad_m.N - 1] = bad_m.data.size() - 4;
        ContainerBuilder bad;
        bad.add_hbcq("w", bad_m);
        bad.write_to(path_bad);
        if (!expect_open_fails(path_bad, false, "row_off past data EOF")) { cleanup(); return false; }
    }

    // 2.7 Non-finite fp16 scale rejection when verify_hashes=true
    {
        OwnedHbcqMatrix bad_m = m2;
        bad_m.data[0] = 0x00u;
        bad_m.data[1] = 0x7Cu; // +Inf in fp16
        ContainerBuilder bad;
        bad.add_hbcq("w", bad_m);
        bad.write_to(path_bad);
        if (!expect_open_fails(path_bad, true, "non-finite fp16 scale")) { cleanup(); return false; }
    }

    // 2.8 Backward compatibility with TARKH001 magic + version 1
    {
        ContainerBuilder v1;
        v1.magic = "TARKH001";
        v1.version = 1;
        v1.add_exact_f32("model.norm.weight", norm_w);
        v1.write_to(path_v1);
        TarkhFile f;
        f.open(path_v1, true);
        if (f.version() != 1) {
            std::printf("  FAIL: TARKH001 version=%d (expected 1)\n", f.version());
            cleanup();
            return false;
        }
    }

    cleanup();
    std::printf("  PASS: TARKH002 mmap round-trip (6 codes), SHA-256 tamper & 9 fault checks + TARKH001 compat\n");
    return true;
}

// ============================================================================
// TEST 3: Batched matmul_batch (B=1,4,8), Slicing, 1T vs 4T, ExactLmHeadIndex
// ============================================================================

struct MiniLmHeadAdapter {
    StorageKind kind = StorageKind::TarkhBCQ;
    HbcqMatrixView hbcq{};
    PackedMatrixView packed{};
    Plain8MatrixView plain8{};
    TarkhVqMatrixView tvq{};
    Int8RowView int8row{};
    int N = 0;
    int K = 0;
    int rot_in = 128;
    const uint32_t * sign_in_bits = nullptr;
    void matmul_batch_f32(const float * const * xs, int B, float * const * ys, qc::ThreadPool * pool) const {
        matmul_batch(hbcq, xs, B, ys, pool);
    }
};

bool run_test3_batch_threads_and_lmhead() {
    std::printf("=== TEST 3: Batched matmul_batch (B=1,4,8), Slicing, 1T vs 4T & ExactLmHeadIndex ===\n");

    qc::ThreadPool pool1(1);
    qc::ThreadPool pool4(4);
    struct ActiveGuard {
        qc::ThreadPool & p;
        explicit ActiveGuard(qc::ThreadPool & pool) : p(pool) { p.begin_active(); }
        ~ActiveGuard() { p.end_active(); }
    } g1(pool1), g4(pool4);
    std::mt19937 rng(7777u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const HbcqCode batch_codes[] = {
        HbcqCode::HBCQ2, HbcqCode::HBCQ4, HbcqCode::HBCQ1p5, HbcqCode::HBCQ2p5
    };
    const int Bs[] = { 1, 4, 8 };

    for (HbcqCode code : batch_codes) {
        const int N = 131; // non-multiple of 16
        const int K = 512;
        OwnedHbcqMatrix mat = make_random_hbcq(code, N, K, 128, 500u + static_cast<uint32_t>(code));
        HbcqMatrixView W = mat.view();

        for (int B : Bs) {
            std::vector<std::vector<float>> xs_store(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(K)));
            std::vector<const float *> xs(static_cast<size_t>(B));
            std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
            std::vector<const QuantInputA8 *> xq_ptrs(static_cast<size_t>(B));

            std::vector<std::vector<float>> y_ref(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(N)));
            std::vector<std::vector<float>> y_1t(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(N)));
            std::vector<std::vector<float>> y_4t(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(N)));
            std::vector<std::vector<float>> y_ptrs(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(N)));
            std::vector<float *> p_1t(static_cast<size_t>(B)), p_4t(static_cast<size_t>(B)), p_ptrs(static_cast<size_t>(B));

            for (int b = 0; b < B; ++b) {
                for (int j = 0; j < K; ++j) xs_store[static_cast<size_t>(b)][static_cast<size_t>(j)] = nd(rng);
                xs[static_cast<size_t>(b)] = xs_store[static_cast<size_t>(b)].data();
                quantize_a8_hbcq(xs[static_cast<size_t>(b)], K, 128, nullptr, nullptr, false, xqs[static_cast<size_t>(b)]);
                xq_ptrs[static_cast<size_t>(b)] = &xqs[static_cast<size_t>(b)];
                matvec(W, xs[static_cast<size_t>(b)], y_ref[static_cast<size_t>(b)].data(), nullptr);
                p_1t[static_cast<size_t>(b)]   = y_1t[static_cast<size_t>(b)].data();
                p_4t[static_cast<size_t>(b)]   = y_4t[static_cast<size_t>(b)].data();
                p_ptrs[static_cast<size_t>(b)] = y_ptrs[static_cast<size_t>(b)].data();
            }

            matmul_batch(W, xs.data(), B, p_1t.data(), &pool1);
            matmul_batch(W, xs.data(), B, p_4t.data(), &pool4);
            matmul_batch_q8_ptrs(W, xq_ptrs.data(), B, p_ptrs.data(), &pool4);

            for (int b = 0; b < B; ++b) {
                for (int r = 0; r < N; ++r) {
                    const uint32_t br = f32_bits(y_ref[static_cast<size_t>(b)][static_cast<size_t>(r)]);
                    if (f32_bits(y_1t[static_cast<size_t>(b)][static_cast<size_t>(r)]) != br ||
                        f32_bits(y_4t[static_cast<size_t>(b)][static_cast<size_t>(r)]) != br ||
                        f32_bits(y_ptrs[static_cast<size_t>(b)][static_cast<size_t>(r)]) != br) {
                        std::printf("  FAIL [%s B=%d b=%d r=%d]: batch / 4T parity mismatch!\n",
                                    hbcq_code_name(code), B, b, r);
                        return false;
                    }
                }
            }

            // Arbitrary row-slice [r0, r1) check
            const int r0 = 17, r1 = 99;
            std::vector<std::vector<float>> y_slice(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(N), -999.0f));
            std::vector<float *> p_slice(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) p_slice[static_cast<size_t>(b)] = y_slice[static_cast<size_t>(b)].data();
            matmul_batch_q8(W, xqs.data(), B, p_slice.data(), &pool4, r0, r1);
            for (int b = 0; b < B; ++b) {
                for (int r = 0; r < N; ++r) {
                    const float got = y_slice[static_cast<size_t>(b)][static_cast<size_t>(r)];
                    if (r >= r0 && r < r1) {
                        if (f32_bits(got) != f32_bits(y_ref[static_cast<size_t>(b)][static_cast<size_t>(r)])) {
                            std::printf("  FAIL [%s B=%d slice r=%d]: slice != full!\n", hbcq_code_name(code), B, r);
                            return false;
                        }
                    } else if (got != -999.0f) {
                        std::printf("  FAIL [%s B=%d slice r=%d]: wrote outside [r0, r1)!\n", hbcq_code_name(code), B, r);
                        return false;
                    }
                }
            }
        }
    }

    // ExactLmHeadIndex + exact_lm_head_batch (B=1 bound-pruned and B=4 spec-pruned) on H-BCQ4 LM Head
    // V=16384 exercises the real use_b1_bound & use_spec_prune bound-pruned code paths!
    {
        const int V = 16384;
        const int K = 128;
        OwnedHbcqMatrix lm = make_random_hbcq(HbcqCode::HBCQ4, V, K, 128, 9090u);
        MiniLmHeadAdapter head;
        head.kind = StorageKind::TarkhBCQ;
        head.hbcq = lm.view();
        head.N = V;
        head.K = K;

        ExactLmHeadIndex idx;
        idx.build(head, &pool4);
        if (!idx.valid() || idx.N != V) {
            std::printf("  FAIL: ExactLmHeadIndex::build failed on H-BCQ4 LM Head\n");
            return false;
        }

        // B=1 exact greedy bound-pruned vs full matvec
        {
            std::vector<float> x(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) x[static_cast<size_t>(j)] = nd(rng) * 3.0f;
            const float * x_ptrs[1] = { x.data() };
            std::vector<float> y_full(static_cast<size_t>(V)), y_exact(static_cast<size_t>(V), -1e30f);
            float * y_full_p[1] = { y_full.data() };
            float * y_exact_p[1] = { y_exact.data() };
            matmul_batch(head.hbcq, x_ptrs, 1, y_full_p, &pool4);

            std::vector<int32_t> probes = { 0, 17, 128, 511, 1023 };
            int64_t pruned = 0, skipped = 0;
            exact_lm_head_batch(head, &idx, x_ptrs, 1, y_exact_p, V, V, V, &pool4,
                                /*greedy_exact=*/true, nullptr, nullptr,
                                probes.data(), static_cast<int>(probes.size()),
                                0.0f, &pruned, &skipped);

            int best_full = 0, best_exact = 0;
            for (int r = 1; r < V; ++r) {
                if (y_full[static_cast<size_t>(r)] > y_full[static_cast<size_t>(best_full)]) best_full = r;
                if (y_exact[static_cast<size_t>(r)] > y_exact[static_cast<size_t>(best_exact)]) best_exact = r;
            }
            if (best_full != best_exact ||
                f32_bits(y_full[static_cast<size_t>(best_full)]) != f32_bits(y_exact[static_cast<size_t>(best_exact)])) {
                std::printf("  FAIL: ExactLmHeadIndex B=1 argmax mismatch (got %d=%.8g vs ref %d=%.8g)\n",
                            best_exact, y_exact[static_cast<size_t>(best_exact)],
                            best_full, y_full[static_cast<size_t>(best_full)]);
                return false;
            }
        }

        // B=4 exact spec-pruned vs full matmul_batch
        {
            const int B = 4;
            std::vector<std::vector<float>> xs_s(B, std::vector<float>(static_cast<size_t>(K)));
            const float * x_ptrs[B];
            std::vector<std::vector<float>> yf(B, std::vector<float>(static_cast<size_t>(V)));
            std::vector<std::vector<float>> ye(B, std::vector<float>(static_cast<size_t>(V)));
            float * yfp[B], * yep[B];
            for (int b = 0; b < B; ++b) {
                for (int j = 0; j < K; ++j) xs_s[static_cast<size_t>(b)][static_cast<size_t>(j)] = nd(rng);
                x_ptrs[b] = xs_s[static_cast<size_t>(b)].data();
                yfp[b] = yf[static_cast<size_t>(b)].data();
                yep[b] = ye[static_cast<size_t>(b)].data();
            }
            matmul_batch(head.hbcq, x_ptrs, B, yfp, &pool4);
            int ref_best[B];
            for (int b = 0; b < B; ++b) {
                int bf = 0;
                for (int r = 1; r < V; ++r) {
                    if (yf[static_cast<size_t>(b)][static_cast<size_t>(r)] > yf[static_cast<size_t>(b)][static_cast<size_t>(bf)]) bf = r;
                }
                ref_best[b] = bf;
            }
            // Chain: b=0 -> accepts ref_best[0] (b=1 reachable) -> accepts ref_best[1] (b=2 reachable) -> rejects wrong draft (b=3 pruned!)
            int32_t tree_toks[B] = { 0, ref_best[0], ref_best[1], (ref_best[2] + 1) % V };
            uint64_t dead_mask = 0;
            exact_lm_head_batch(head, &idx, x_ptrs, B, yep, V, V, V, &pool4,
                                /*greedy_exact=*/true, tree_toks, nullptr, nullptr, 0,
                                0.0f, nullptr, nullptr, 0, 0, &dead_mask);
            for (int b = 0; b < 3; ++b) { // reachable nodes b=0, 1, 2 MUST be 0-ULP argmax-exact
                int be = 0;
                for (int r = 1; r < V; ++r) {
                    if (ye[static_cast<size_t>(b)][static_cast<size_t>(r)] > ye[static_cast<size_t>(b)][static_cast<size_t>(be)]) be = r;
                }
                if (ref_best[b] != be || f32_bits(yf[static_cast<size_t>(b)][static_cast<size_t>(ref_best[b])]) !=
                                         f32_bits(ye[static_cast<size_t>(b)][static_cast<size_t>(be)])) {
                    std::printf("  FAIL: ExactLmHeadIndex B=4 reachable token %d argmax mismatch!\n", b);
                    return false;
                }
            }
        }

        // HotVocabHead build + indexed cascade on H-BCQ4
        {
            std::vector<int32_t> shortlist = { 3, 17, 64, 129, 500, 999 };
            HotVocabHead hot;
            if (!build_hot_vocab_head(head, shortlist, V, V, hot, 16, 64) ||
                hot.kind != StorageKind::TarkhBCQ || !hot.valid()) {
                std::printf("  FAIL: build_hot_vocab_head failed on H-BCQ4\n");
                return false;
            }
            std::vector<float> x(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) x[static_cast<size_t>(j)] = nd(rng);
            const float * x_ptrs[1] = { x.data() };
            std::vector<float> y_full(static_cast<size_t>(V)), y_hot(static_cast<size_t>(V), -1e30f);
            float * yfp[1] = { y_full.data() };
            float * yhp[1] = { y_hot.data() };
            matmul_batch(head.hbcq, x_ptrs, 1, yfp, &pool4);
            hot_head_indexed_cascade_batch(head, hot, x_ptrs, 1, yhp, V, /*tau=*/0.01f, V, V, &pool4);
            for (int32_t tid : shortlist) {
                if (f32_bits(y_hot[static_cast<size_t>(tid)]) != f32_bits(y_full[static_cast<size_t>(tid)])) {
                    std::printf("  FAIL: HotVocabHead H-BCQ4 mismatch at tid=%d!\n", tid);
                    return false;
                }
            }
        }
    }

    std::printf("  PASS: matmul_batch (B=1,4,8), row-slicing, 1T vs 4T & ExactLmHeadIndex/HotVocabHead 0-ULP exact\n");
    return true;
}

} // namespace

int main() {
    bool ok = true;
    ok = run_test1_zero_ulp_parity() && ok;
    ok = run_test2_container_roundtrip() && ok;
    ok = run_test3_batch_threads_and_lmhead() && ok;
    if (ok) {
        std::printf("\nALL TARKH002 H-BCQ TESTS PASSED!\n");
        return 0;
    }
    std::printf("\nTARKH002 H-BCQ TESTS FAILED!\n");
    return 1;
}
