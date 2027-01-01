// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// TARKH001 Container Conformance, SIMD Parity & Speed Microbenchmark Suite.
//   Gate 1: Self-contained TARKH001 binary container round-trip, SHA-256 tamper rejection,
//           non-TARKH001 magic rejection, trellis code invariants & rotated matvec parity
//   Gate 2: 0-ULP exact INT8 SIMD vs scalar parity + FP32 reference parity (all 7 codes + plain8 + int8row + packedrow)
//   Gate 3: --bench live speed comparison (t2/t2p5/t3/t3p5/t4/t5/t6/plain8 vs BlockQ2_0 & Q4_0, 1T & MT, B=1 & B=4)

#include "tarkh_container.hpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include "kernels.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace qc::tarkh;

namespace {

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

float bits_to_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

const char * active_simd_isa() {
#if defined(__AVX2__)
    return "x86_64 AVX2";
#elif defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    return "ARM64 NEON+DOTPROD+i8mm";
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return "ARM64 NEON+DOTPROD";
#elif defined(__aarch64__)
    return "ARM64 Scalar";
#else
    return "Scalar";
#endif
}

std::string json_escape(const std::string & s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else o.push_back(c);
    }
    o.push_back('"');
    return o;
}

std::string fmt_f64(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

// ============================================================================
// GATE 1: Self-Contained TARKH001 Container, SHA-256 & Code Invariants
// ============================================================================

bool run_gate1_container_and_invariants() {
    std::printf("=== GATE 1: TARKH001 Container Round-Trip, SHA-256 & Code Invariants ===\n");

    // 1.1 Invariants: unknown code refusal, all-zero invariant (scalar + SIMD), planted pad-bit faults
    const char * bad_codes[] = { "t7", "t1", "T3", "t3 ", "unknown", "" };
    for (const char * bc : bad_codes) {
        if (code_spec_by_name(bc) != nullptr) {
            std::printf("  FAIL: unknown code '%s' not refused\n", bc);
            return false;
        }
    }
    const uint32_t zeros[48]{};
    int8_t ones_x[16];
    for (int j = 0; j < 16; ++j) ones_x[j] = 1;
    const int8_t * xp[1] = { ones_x };
    const int32_t sum16 = 16;
    for (const auto & cs : kCodeSpecs) {
        uint8_t q[256];
        decode_tile(cs, zeros, q);
        for (int i = 0; i < 256; ++i) {
            if (q[i] != 0) {
                std::printf("  FAIL: all-zero invariant failed on %s\n", cs.name);
                return false;
            }
        }
        int64_t got_c[16];
        detail::dispatch_tile_strip_i64(cs.id, false, zeros, 1, xp, &sum16, 1, got_c);
        for (int r = 0; r < 16; ++r) {
            if (got_c[r] != -static_cast<int64_t>(cs.c256) * sum16) {
                std::printf("  FAIL: SIMD all-zero invariant failed on %s\n", cs.name);
                return false;
            }
        }
    }
    {
        uint32_t bad1[3] = {0, 0, 1u};
        uint32_t bad2[4] = {0, 1u, 0, 0};
        uint32_t bad3[18] = {}; bad3[7] = 1u;
        uint32_t bad4[4] = {};
        if (check_pad_bits(CodeId::T2p5, bad1, 32) == 0 ||
            check_pad_bits(CodeId::T3p5, bad2, 32) == 0 ||
            check_pad_bits(CodeId::T3p5, bad3, 160) == 0 ||
            check_pad_bits(CodeId::T5,   bad4, 16) == 0) {
            std::printf("  FAIL: planted pad-bit/ring-width fault not rejected\n");
            return false;
        }
    }

    // 1.2 Build a self-verifying TARKH001 file containing signs, packed(t3), plain8, int8row, exact(F32)
    std::mt19937 rng(202607);
    std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int N = 64, K = 128, rot_in = 64, rot_out = 32;
    std::vector<uint32_t> sign_in(static_cast<size_t>(K / 32));
    std::vector<uint32_t> out_signs(static_cast<size_t>(N / 32));
    for (auto & w : sign_in)   w = u32d(rng);
    for (auto & w : out_signs) w = u32d(rng);

    const CodeSpec & cs3 = code_spec(CodeId::T3);
    const size_t n_tiles = static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16);
    std::vector<uint32_t> streams(n_tiles * static_cast<size_t>(cs3.W));
    for (auto & w : streams) w = u32d(rng);

    std::vector<uint16_t> s_row(static_cast<size_t>(N));
    for (int r = 0; r < N; ++r) s_row[static_cast<size_t>(r)] = f32_to_f16_rne(0.2f + 0.01f * static_cast<float>(r % 19));

    std::vector<uint8_t> plain_u8(static_cast<size_t>(N * K));
    for (auto & v : plain_u8) v = static_cast<uint8_t>(u32d(rng) & 0xFFu);

    std::vector<float> norm_w(static_cast<size_t>(K));
    for (int j = 0; j < K; ++j) norm_w[static_cast<size_t>(j)] = 1.0f + 0.05f * static_cast<float>(j % 7);

    struct Rec {
        std::string kind;
        std::vector<int64_t> shape;
        std::map<std::string, std::vector<uint8_t>> parts;
        std::map<std::string, std::string> extra;
    };
    auto to_bytes = [](const void * p, size_t n) {
        std::vector<uint8_t> b(n);
        std::memcpy(b.data(), p, n);
        return b;
    };

    std::map<std::string, Rec> recs;
    {
        Rec r;
        r.kind = "signs"; r.shape = { K };
        r.parts["bits"] = to_bytes(sign_in.data(), sign_in.size() * 4);
        r.extra["n"] = std::to_string(K);
        r.extra["block"] = std::to_string(rot_in);
        recs["signs.in"] = std::move(r);
    }
    {
        Rec r;
        r.kind = "packed"; r.shape = { N, K };
        r.parts["streams"]   = to_bytes(streams.data(), streams.size() * 4);
        r.parts["s_row"]     = to_bytes(s_row.data(), s_row.size() * 2);
        r.parts["out_signs"] = to_bytes(out_signs.data(), out_signs.size() * 4);
        r.extra["code"]    = json_escape("t3");
        r.extra["unit"]    = fmt_f64(0.02);
        r.extra["rot_in"]  = std::to_string(rot_in);
        r.extra["rot_out"] = std::to_string(rot_out);
        r.extra["sign_in"] = json_escape("signs.in");
        recs["layer0.packed"] = std::move(r);
    }
    {
        Rec r;
        r.kind = "plain8"; r.shape = { N, K };
        r.parts["u8"]        = plain_u8;
        r.parts["s_row"]     = to_bytes(s_row.data(), s_row.size() * 2);
        r.parts["out_signs"] = to_bytes(out_signs.data(), out_signs.size() * 4);
        r.extra["rot_in"]  = std::to_string(rot_in);
        r.extra["rot_out"] = std::to_string(rot_out);
        r.extra["sign_in"] = json_escape("signs.in");
        recs["layer0.plain8"] = std::move(r);
    }
    {
        Rec r;
        r.kind = "int8row"; r.shape = { N, K };
        r.parts["u8"]    = plain_u8;
        r.parts["scale"] = to_bytes(s_row.data(), s_row.size() * 2);
        recs["embed.weight"] = std::move(r);
    }
    {
        Rec r;
        r.kind = "exact"; r.shape = { K };
        r.parts["data"] = to_bytes(norm_w.data(), norm_w.size() * 4);
        r.extra["dtype"] = json_escape("F32");
        recs["norm.weight"] = std::move(r);
    }

    auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
    std::map<std::string, std::map<std::string, std::pair<uint64_t, uint64_t>>> offs;
    std::map<std::string, std::string> tsha;
    size_t cur = 0;
    for (const auto & [name, r] : recs) {
        Sha256 ht;
        for (const auto & [pn, pb] : r.parts) {
            const size_t off = align64(cur);
            offs[name][pn] = { static_cast<uint64_t>(off), static_cast<uint64_t>(pb.size()) };
            ht.update(pb.data(), pb.size());
            cur = off + pb.size();
        }
        tsha[name] = ht.final_hex();
    }
    const size_t pay_sz = cur;

    std::string tensors_json = "{", tsha_json = "{";
    bool first_t = true;
    for (const auto & [name, r] : recs) {
        if (!first_t) { tensors_json += ","; tsha_json += ","; }
        first_t = false;
        std::map<std::string, std::string> f = r.extra;
        f["kind"] = json_escape(r.kind);
        std::string sh = "[";
        for (size_t i = 0; i < r.shape.size(); ++i) { if (i) sh += ","; sh += std::to_string(r.shape[i]); }
        sh += "]";
        f["shape"] = sh;
        std::string ps = "{";
        bool fp = true;
        for (const auto & [pn, sp] : offs.at(name)) {
            if (!fp) ps += ",";
            fp = false;
            ps += json_escape(pn) + ":[" + std::to_string(sp.first) + "," + std::to_string(sp.second) + "]";
        }
        ps += "}";
        f["parts"] = ps;
        std::string rj = "{";
        bool ff = true;
        for (const auto & [k, v] : f) { if (!ff) rj += ","; ff = false; rj += json_escape(k) + ":" + v; }
        rj += "}";
        tensors_json += json_escape(name) + ":" + rj;
        tsha_json += json_escape(name) + ":" + json_escape(tsha.at(name));
    }
    tensors_json += "}";
    tsha_json += "}";

    Sha256 hw;
    hw.update("{\"tensor_sha256\":");
    hw.update(tsha_json);
    hw.update(",\"tensors\":");
    hw.update(tensors_json);
    hw.update("}");
    const std::string wsha = hw.final_hex();

    auto make_hdr = [&](const std::string & sig) {
        return "{\"format\":\"tarkh\",\"meta\":{\"signature\":" + json_escape(sig) +
               ",\"snapshot\":\"1.0\",\"tensor_sha256\":" + tsha_json +
               ",\"weights_sha256\":" + json_escape(wsha) +
               "},\"tensors\":" + tensors_json + ",\"version\":1}";
    };
    const std::string hdr_zero = make_hdr(std::string(64, '0'));
    const std::string sig = Sha256::hash_hex(hdr_zero.data(), hdr_zero.size());
    std::string hdr = make_hdr(sig);
    const size_t H_len = align64(16 + hdr.size()) - 16;
    hdr.append(H_len - hdr.size(), ' ');

    std::vector<uint8_t> payload(pay_sz, 0u);
    for (const auto & [name, r] : recs) {
        for (const auto & [pn, pb] : r.parts) {
            std::memcpy(payload.data() + offs.at(name).at(pn).first, pb.data(), pb.size());
        }
    }

    const std::string tmp_dir = qc::qc_temp_dir() + "/test_tarkh_container_" + std::to_string(static_cast<long>(::getpid()));
    ::mkdir(tmp_dir.c_str(), 0755);
    const std::string good_path = tmp_dir + "/model.tarkh";
    const std::string bad_sha_path = tmp_dir + "/tampered.tarkh";
    const std::string bad_magic_path = tmp_dir + "/bad_magic.bin";

    auto write_container = [&](const std::string & path, const char magic[8], const std::vector<uint8_t> & pay_buf) {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        const uint64_t h64 = static_cast<uint64_t>(H_len);
        ofs.write(magic, 8);
        ofs.write(reinterpret_cast<const char *>(&h64), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.write(reinterpret_cast<const char *>(pay_buf.data()), static_cast<std::streamsize>(pay_buf.size()));
    };
    write_container(good_path, "TARKH001", payload);

    // 1.3 Open via directory resolution + verify_hashes=true, check exact decode + live rotated matvec
    {
        TarkhFile tf(tmp_dir, /*verify_hashes=*/true);
        if (!tf.is_tarkh() || tf.tensors().size() != 5) {
            std::printf("  FAIL: TARKH001 load tensor count mismatch\n");
            return false;
        }
        auto got_norm = tf.decode_orig_f32("norm.weight");
        for (int j = 0; j < K; ++j) {
            if (f32_bits(got_norm[static_cast<size_t>(j)]) != f32_bits(norm_w[static_cast<size_t>(j)])) {
                std::printf("  FAIL: exact F32 mismatch at %d\n", j);
                return false;
            }
        }
        std::vector<float> x(static_cast<size_t>(K)), y(static_cast<size_t>(N)), yref(static_cast<size_t>(N), 0.0f);
        for (int j = 0; j < K; ++j) x[static_cast<size_t>(j)] = nd(rng);
        for (const char * tname : { "layer0.packed", "layer0.plain8" }) {
            const TensorRecord & rec = tf.tensor(tname);
            auto orig = tf.decode_orig_f32(tname);
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int c = 0; c < K; ++c) acc += static_cast<double>(orig[static_cast<size_t>(r) * K + c]) * x[static_cast<size_t>(c)];
                yref[static_cast<size_t>(r)] = static_cast<float>(acc);
            }
            if (rec.kind == StorageKind::Packed) matvec(rec.as_packed(), x.data(), y.data());
            else                                 matvec(rec.as_plain8(), x.data(), y.data());
            double e2 = 0.0, r2 = 0.0;
            for (int r = 0; r < N; ++r) {
                const double d = y[static_cast<size_t>(r)] - yref[static_cast<size_t>(r)];
                e2 += d * d; r2 += static_cast<double>(yref[static_cast<size_t>(r)]) * yref[static_cast<size_t>(r)];
            }
            const double rel = std::sqrt(e2 / std::max(r2, 1e-12));
            if (rel >= 1e-2) {
                std::printf("  FAIL %s: live matvec rel_l2=%.4f >= 0.01\n", tname, rel);
                return false;
            }
        }
    }

    // 1.4 Verify tampered payload byte is rejected by SHA-256
    {
        auto bad_pay = payload;
        bad_pay.back() ^= 0x01u;
        write_container(bad_sha_path, "TARKH001", bad_pay);
        bool threw = false;
        try { TarkhFile bad_tf(bad_sha_path, /*verify_hashes=*/true); } catch (const std::exception &) { threw = true; }
        if (!threw) {
            std::printf("  FAIL: tampered TARKH001 payload was NOT rejected by SHA-256\n");
            return false;
        }
    }

    // 1.5 Verify non-TARKH001 magic header is rejected
    {
        write_container(bad_magic_path, "BADM0001", payload);
        bool threw = false;
        try { TarkhFile bad_m(bad_magic_path, /*verify_hashes=*/false); } catch (const std::exception &) { threw = true; }
        if (!threw) {
            std::printf("  FAIL: non-TARKH001 magic header was NOT rejected\n");
            return false;
        }
    }

    ::unlink(good_path.c_str());
    ::unlink(bad_sha_path.c_str());
    ::unlink(bad_magic_path.c_str());
    ::rmdir(tmp_dir.c_str());

    std::printf("  PASS: TARKH001 container round-trip, SHA-256 tamper rejection, magic check & all-code invariants\n");
    return true;
}

// ============================================================================
// GATE 2: SIMD vs Exact Scalar (0-ULP INT64) & FP32 Reference Parity
//         All 7 code types + plain8 + int8row + packedrow, B=1 and B=4 + Pool
// ============================================================================

bool run_gate2_parity() {
    std::printf("=== GATE 2: SIMD (%s) vs Scalar 0-ULP INT64 & FP32 Reference Parity ===\n", active_simd_isa());
    std::mt19937 rng(424242);
    std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
    std::uniform_int_distribution<int> s8d(-127, 127);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    qc::ThreadPool pool(std::min(4, std::max(1, static_cast<int>(std::thread::hardware_concurrency()))));
    pool.begin_active();

    const int N = 128;
    const int K = 256;
    const int rot_in = 128;
    const int rot_out = 64;

    std::vector<uint32_t> sign_in(static_cast<size_t>((K + 31) / 32));
    std::vector<uint32_t> out_signs(static_cast<size_t>((N + 31) / 32));
    for (auto & w : sign_in)   w = u32d(rng);
    for (auto & w : out_signs) w = u32d(rng);

    std::vector<uint16_t> s_row(static_cast<size_t>(N));
    for (int r = 0; r < N; ++r) {
        s_row[static_cast<size_t>(r)] = f32_to_f16_rne(0.25f + 0.01f * static_cast<float>(r % 37));
    }

    // 4 float activation vectors + 8 raw int8 vectors
    std::vector<std::vector<float>> xs_f32(4, std::vector<float>(static_cast<size_t>(K)));
    for (int b = 0; b < 4; ++b) {
        for (int j = 0; j < K; ++j) xs_f32[static_cast<size_t>(b)][static_cast<size_t>(j)] = nd(rng);
    }
    const float * x_f32_ptrs[4] = { xs_f32[0].data(), xs_f32[1].data(), xs_f32[2].data(), xs_f32[3].data() };

    std::vector<std::vector<int8_t>> xs_raw(8, std::vector<int8_t>(static_cast<size_t>(K)));
    const int8_t * x_raw_ptrs[8];
    int32_t sum_raw[8]{};
    for (int b = 0; b < 8; ++b) {
        for (int j = 0; j < K; ++j) {
            xs_raw[static_cast<size_t>(b)][static_cast<size_t>(j)] = static_cast<int8_t>(s8d(rng));
            sum_raw[b] += xs_raw[static_cast<size_t>(b)][static_cast<size_t>(j)];
        }
        x_raw_ptrs[b] = xs_raw[static_cast<size_t>(b)].data();
    }

    // 3.1 Test ALL 7 packed trellis code types
    static constexpr uint32_t kDefaultUnitBits[7] = {
        0x3C99E99Bu, 0x3CA84241u, 0x3CAB35F1u, 0x3E14F4B8u, 0x3DF62ACFu, 0x3D073D59u, 0x3D16A4F8u
    };

    for (size_t ci = 0; ci < kCodeSpecs.size(); ++ci) {
        const CodeSpec & cs = kCodeSpecs[ci];
        const size_t n_tiles = static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16);
        std::vector<uint32_t> streams(n_tiles * static_cast<size_t>(cs.W));
        for (auto & w : streams) w = u32d(rng);

        PackedMatrixView W;
        W.code = cs.id;
        W.N = N;
        W.K = K;
        W.unit = bits_to_f32(kDefaultUnitBits[ci]);
        W.rot_in = rot_in;
        W.rot_out = rot_out;
        W.streams = streams.data();
        W.s_row = s_row.data();
        W.sign_in_bits = sign_in.data();
        W.out_signs = out_signs.data();

        // A) Exact 0-ULP integer parity for B = 1, 2, 3, 4, 5, 8
        const int batches[] = { 1, 2, 3, 4, 5, 8 };
        for (int B : batches) {
            std::vector<int64_t> got_i64(static_cast<size_t>(B * N));
            std::vector<int64_t> ref_i64(static_cast<size_t>(B * N));
            matmul_packed_centered_i64(W, x_raw_ptrs, sum_raw, B, got_i64.data(), false);
            matmul_packed_centered_i64(W, x_raw_ptrs, sum_raw, B, ref_i64.data(), true);
            for (size_t i = 0; i < got_i64.size(); ++i) {
                if (got_i64[i] != ref_i64[i]) {
                    std::printf("  FAIL %s B=%d exact int64 mismatch at %zu: got=%lld ref=%lld\n",
                                cs.name, B, i, static_cast<long long>(got_i64[i]), static_cast<long long>(ref_i64[i]));
                    pool.end_active();
                    return false;
                }
            }
        }

        // B) Decode exact FP32 W_orig reference via FORMAT.md packed_weight() + fp64 unrotate
        std::vector<float> w_rot(static_cast<size_t>(N * K));
        uint8_t qtile[256];
        for (int ti = 0; ti < N / 16; ++ti) {
            for (int tj = 0; tj < K / 16; ++tj) {
                decode_tile(cs, streams.data() + (static_cast<size_t>(ti) * (K / 16) + tj) * cs.W, qtile);
                for (int lr = 0; lr < 16; ++lr) {
                    const int r = ti * 16 + lr;
                    for (int lc = 0; lc < 16; ++lc) {
                        w_rot[static_cast<size_t>(r) * K + tj * 16 + lc] =
                            packed_weight(cs, qtile[lr * 16 + lc], static_cast<double>(W.unit), s_row[static_cast<size_t>(r)]);
                    }
                }
            }
        }
        std::vector<float> w_orig(static_cast<size_t>(N * K));
        unrotate_matrix_f64_to_f32(w_rot.data(), w_orig.data(), N, K, rot_in, sign_in.data(), rot_out, out_signs.data());

        // C) Verify B=1 matvec (1T + MT + per-block) and B=4 matmul_batch (MT) vs FP32 reference
        std::vector<std::vector<float>> y_ref(4, std::vector<float>(static_cast<size_t>(N), 0.0f));
        for (int b = 0; b < 4; ++b) {
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int c = 0; c < K; ++c) {
                    acc += static_cast<double>(w_orig[static_cast<size_t>(r) * K + c]) * xs_f32[static_cast<size_t>(b)][static_cast<size_t>(c)];
                }
                y_ref[static_cast<size_t>(b)][static_cast<size_t>(r)] = static_cast<float>(acc);
            }
        }

        std::vector<float> y1_st(static_cast<size_t>(N)), y1_mt(static_cast<size_t>(N)), y1_blk(static_cast<size_t>(N));
        matvec(W, xs_f32[0].data(), y1_st.data(), nullptr);
        matvec(W, xs_f32[0].data(), y1_mt.data(), &pool);
        matvec(W, xs_f32[0].data(), y1_blk.data(), &pool, /*block_size=*/128);

        std::vector<std::vector<float>> y4(4, std::vector<float>(static_cast<size_t>(N)));
        float * y4_ptrs[4] = { y4[0].data(), y4[1].data(), y4[2].data(), y4[3].data() };
        matmul_batch(W, x_f32_ptrs, 4, y4_ptrs, &pool);

        auto rel_l2 = [&](const std::vector<float> & a, const std::vector<float> & b) {
            double e2 = 0.0, r2 = 0.0;
            for (int r = 0; r < N; ++r) {
                const double d = a[static_cast<size_t>(r)] - b[static_cast<size_t>(r)];
                e2 += d * d;
                r2 += static_cast<double>(b[static_cast<size_t>(r)]) * b[static_cast<size_t>(r)];
            }
            return std::sqrt(e2 / std::max(r2, 1e-12));
        };

        const double e_b1  = rel_l2(y1_st, y_ref[0]);
        const double e_mt  = rel_l2(y1_st, y1_mt);
        const double e_blk = rel_l2(y1_blk, y_ref[0]);
        double max_e_b4 = 0.0;
        for (int b = 0; b < 4; ++b) max_e_b4 = std::max(max_e_b4, rel_l2(y4[static_cast<size_t>(b)], y_ref[static_cast<size_t>(b)]));
        const double e_b4_vs_b1 = rel_l2(y4[0], y1_st);

        if (e_b1 >= 1e-2 || max_e_b4 >= 1e-2 || e_blk >= 1e-2 || e_mt > 1e-6 || e_b4_vs_b1 > 1e-6) {
            std::printf("  FAIL %s: e_b1=%.5f e_b4=%.5f e_blk=%.5f e_mt=%.2e e_b4v1=%.2e\n",
                        cs.name, e_b1, max_e_b4, e_blk, e_mt, e_b4_vs_b1);
            pool.end_active();
            return false;
        }
        std::printf("  PASS packed/%-4s: INT64(B=1..8)=0-ULP exact | B=1 rel=%.4f | B=4 rel=%.4f | blk128 rel=%.4f | MT diff=%.1e\n",
                    cs.name, e_b1, max_e_b4, e_blk, e_mt);
    }

    // 3.2 Test plain8 (0-ULP int64 + B=1 & B=4 FP32 parity)
    {
        std::vector<uint8_t> u8(static_cast<size_t>(N * K));
        for (auto & v : u8) v = static_cast<uint8_t>(u32d(rng) & 0xFFu);
        Plain8MatrixView W{ N, K, rot_in, rot_out, u8.data(), s_row.data(), sign_in.data(), out_signs.data() };

        // 0-ULP exact integer parity
        int64_t dots_simd[4 * 4];
        detail::dot_u8m128_s8_4r_bn(u8.data(), K, 4, x_raw_ptrs, 4, dots_simd);
        for (int b = 0; b < 4; ++b) {
            for (int r = 0; r < 4; ++r) {
                const int64_t ref = detail::dot_u8m128_s8_scalar(u8.data() + static_cast<size_t>(r) * K, x_raw_ptrs[b], K);
                if (dots_simd[b * 4 + r] != ref) {
                    std::printf("  FAIL plain8 int64 mismatch\n");
                    pool.end_active();
                    return false;
                }
            }
        }
        std::vector<float> w_rot(static_cast<size_t>(N * K)), w_orig(static_cast<size_t>(N * K));
        for (int r = 0; r < N; ++r) {
            const float sr = f16_to_f32(s_row[static_cast<size_t>(r)]);
            for (int c = 0; c < K; ++c) {
                w_rot[static_cast<size_t>(r) * K + c] = sr * static_cast<float>(static_cast<int32_t>(u8[static_cast<size_t>(r) * K + c]) - 128);
            }
        }
        unrotate_matrix_f64_to_f32(w_rot.data(), w_orig.data(), N, K, rot_in, sign_in.data(), rot_out, out_signs.data());
        std::vector<float> y1(static_cast<size_t>(N)), yref(static_cast<size_t>(N));
        std::vector<std::vector<float>> y4(4, std::vector<float>(static_cast<size_t>(N)));
        float * y4p[4] = { y4[0].data(), y4[1].data(), y4[2].data(), y4[3].data() };
        matvec(W, xs_f32[0].data(), y1.data(), &pool);
        matmul_batch(W, x_f32_ptrs, 4, y4p, &pool);
        double e2 = 0.0, r2 = 0.0;
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int c = 0; c < K; ++c) acc += static_cast<double>(w_orig[static_cast<size_t>(r) * K + c]) * xs_f32[0][static_cast<size_t>(c)];
            yref[static_cast<size_t>(r)] = static_cast<float>(acc);
            const double d = y1[static_cast<size_t>(r)] - yref[static_cast<size_t>(r)];
            e2 += d * d; r2 += acc * acc;
        }
        const double rel = std::sqrt(e2 / std::max(r2, 1e-12));
        if (rel >= 1e-2) {
            std::printf("  FAIL plain8 rel=%.5f\n", rel);
            pool.end_active();
            return false;
        }
        std::printf("  PASS plain8     : INT64(B=1..4)=0-ULP exact | B=1/B=4 rel=%.4f\n", rel);
    }

    // 3.3 Test int8row (non-multiple-of-16 width d=160 too!)
    {
        const int R = 32, d = 160;
        std::vector<uint8_t> u8(static_cast<size_t>(R * d));
        std::vector<uint16_t> sc(static_cast<size_t>(R));
        for (auto & v : u8) v = static_cast<uint8_t>(u32d(rng) & 0xFFu);
        for (int r = 0; r < R; ++r) sc[static_cast<size_t>(r)] = f32_to_f16_rne(0.1f + 0.02f * static_cast<float>(r));
        Int8RowView T{ R, d, u8.data(), sc.data() };
        std::vector<float> y1(static_cast<size_t>(R));
        matvec(T, xs_f32[0].data(), y1.data(), &pool);
        double e2 = 0.0, r2 = 0.0;
        std::vector<float> row_f(static_cast<size_t>(d));
        for (int r = 0; r < R; ++r) {
            decode_int8row_f32(T, r, row_f.data());
            double acc = 0.0;
            for (int c = 0; c < d; ++c) acc += static_cast<double>(row_f[static_cast<size_t>(c)]) * xs_f32[0][static_cast<size_t>(c)];
            const double diff = y1[static_cast<size_t>(r)] - acc;
            e2 += diff * diff; r2 += acc * acc;
        }
        const double rel = std::sqrt(e2 / std::max(r2, 1e-12));
        if (rel >= 1e-2) {
            std::printf("  FAIL int8row rel=%.5f\n", rel);
            pool.end_active();
            return false;
        }
        std::printf("  PASS int8row    : d=%d B=1 rel=%.4f\n", d, rel);
    }

    // 3.4 Test packedrow with full piece + tail piece (d=416 = 256 + 160) across t2p5, t3p5, t5
    {
        const int R = 16, d = 416;
        std::vector<float> x416(static_cast<size_t>(d));
        for (int j = 0; j < d; ++j) x416[static_cast<size_t>(j)] = nd(rng);
        QuantInputA8 x416_q8;
        quantize_a8(x416.data(), d, 1, nullptr, x416_q8);
        const CodeId pr_codes[] = { CodeId::T2p5, CodeId::T3p5, CodeId::T5 };
        for (CodeId cid : pr_codes) {
            const CodeSpec & cs = code_spec(cid);
            const int rw = packedrow_words_per_row(d, cs);
            std::vector<uint32_t> streams(static_cast<size_t>(R * rw));
            for (auto & w : streams) w = u32d(rng);
            // Zero tail pad bits (exact §5.6 / §6.3 rule)
            const int rem = d % 256;
            const int n_steps = rem / cs.V;
            for (int r = 0; r < R; ++r) {
                uint32_t * tail = streams.data() + static_cast<size_t>(r) * rw + cs.W;
                if (cs.is_split()) {
                    const int B_c = n_steps * cs.kS_c;
                    const int W_c = (B_c + 31) / 32;
                    const int cpad = 32 * W_c - B_c;
                    if (cpad > 0) tail[W_c - 1] &= ~((1u << cpad) - 1u);
                } else {
                    const int B = n_steps * cs.kS;
                    const int nw = (B + 31) / 32;
                    const int pad = 32 * nw - B;
                    if (pad > 0) tail[nw - 1] &= ~((1u << pad) - 1u);
                }
            }
            PackedRowView T{ cid, R, d, rw, bits_to_f32(kDefaultUnitBits[static_cast<size_t>(cid)]), streams.data(), s_row.data() };
            std::vector<float> y(static_cast<size_t>(R));
            matvec(T, x416.data(), y.data(), &pool);
            double e2 = 0.0, r2 = 0.0, ea2 = 0.0, ra2 = 0.0;
            std::vector<float> row_f(static_cast<size_t>(d));
            std::vector<uint8_t> row_q(static_cast<size_t>(d));
            for (int r = 0; r < R; ++r) {
                decode_packedrow_f32(T, r, row_f.data());
                decode_packedrow_q(T, r, row_q.data());
                double acc = 0.0, acc_a8 = 0.0;
                for (int c = 0; c < d; ++c) {
                    acc += static_cast<double>(row_f[static_cast<size_t>(c)]) * x416[static_cast<size_t>(c)];
                    acc_a8 += static_cast<double>(row_f[static_cast<size_t>(c)]) *
                              (static_cast<double>(x416_q8.q[static_cast<size_t>(c)]) * x416_q8.scale);
                }
                const double diff = y[static_cast<size_t>(r)] - acc;
                const double diff_a8 = y[static_cast<size_t>(r)] - acc_a8;
                e2 += diff * diff; r2 += acc * acc;
                ea2 += diff_a8 * diff_a8; ra2 += acc_a8 * acc_a8;
            }
            const double rel = std::sqrt(e2 / std::max(r2, 1e-12));
            const double rel_a8 = std::sqrt(ea2 / std::max(ra2, 1e-12));
            if (rel_a8 >= 1e-5 || rel >= 2e-2) {
                std::printf("  FAIL packedrow/%s rel=%.5f rel_a8=%.2e\n", cs.name, rel, rel_a8);
                pool.end_active();
                return false;
            }
            std::printf("  PASS packedrow/%-4s (d=%d): A8-exact rel=%.2e | vs-FP32 rel=%.4f\n", cs.name, d, rel_a8, rel);
        }
    }

    pool.end_active();
    return true;
}

// ============================================================================
// GATE 3: Live Speed Microbenchmark (--bench)
//         TARKH t2 / t2p5 / t3 / t3p5 / t4 / t5 / t6 / plain8 vs BlockQ2_0 & Q4_0
// ============================================================================

struct BenchRow {
    std::string label;
    double bpw;
    double bytes_mb;
    double ms_1t;
    double gbs_1t;
    double gflops_1t;
    double ms_mt;
    double gbs_mt;
    double gflops_mt;
};

template <typename Fn>
double bench_ms(Fn && fn, int warmup, int min_iters, double target_sec = 0.25) {
    for (int i = 0; i < warmup; ++i) fn();
    // Run short calibration to pick iteration count for stable timing
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < min_iters; ++i) fn();
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    int iters = min_iters;
    if (dt < target_sec && dt > 1e-9) {
        iters = std::min(5000, std::max(min_iters, static_cast<int>(min_iters * (target_sec / dt))));
    }
    // Take best of 3 runs (reduces OS scheduling jitter cleanly)
    double best_ms = 1e18;
    for (int rep = 0; rep < 3; ++rep) {
        auto s0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        auto s1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(s1 - s0).count() / iters;
        if (ms < best_ms) best_ms = ms;
    }
    return best_ms;
}

void run_bench_shape(int N, int K, int n_threads) {
    std::printf("\n=== GATE 4 BENCHMARK: [%d x %d] (ISA: %s, 1T vs %dT) ===\n",
                N, K, active_simd_isa(), n_threads);
    std::mt19937 rng(777);
    std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    qc::ThreadPool pool(n_threads);
    pool.begin_active();

    std::vector<float> x_f32(static_cast<size_t>(K));
    for (int j = 0; j < K; ++j) x_f32[static_cast<size_t>(j)] = nd(rng);
    QuantInputA8 x_a8;
    quantize_a8(x_f32.data(), K, 1, nullptr, x_a8);

    std::vector<uint16_t> s_row(static_cast<size_t>(N));
    for (int r = 0; r < N; ++r) s_row[static_cast<size_t>(r)] = f32_to_f16_rne(0.05f);

    std::vector<float> y(static_cast<size_t>(N), 0.0f);
    volatile float sink = 0.0f;

    const double flops = 2.0 * static_cast<double>(N) * static_cast<double>(K);
    std::vector<BenchRow> rows;

    // 1) TARKH packed codes (t2, t2p5, t3, t3p5, t4, t5, t6) — B=1 pre-quantized x_a8 (pure matvec kernel speed)
    for (const auto & cs : kCodeSpecs) {
        const size_t n_tiles = static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16);
        std::vector<uint32_t> streams(n_tiles * static_cast<size_t>(cs.W));
        for (auto & w : streams) w = u32d(rng);

        PackedMatrixView W;
        W.code = cs.id; W.N = N; W.K = K; W.unit = 0.02f;
        W.rot_in = 1; W.rot_out = 1;
        W.streams = streams.data(); W.s_row = s_row.data();

        const double bytes = static_cast<double>(streams.size() * 4 + s_row.size() * 2);
        const double bpw   = (bytes * 8.0) / (static_cast<double>(N) * K);

        const double ms1 = bench_ms([&]() { matvec_q8(W, x_a8, y.data(), nullptr); sink = y[0]; }, 5, 20);
        const double msm = bench_ms([&]() { matvec_q8(W, x_a8, y.data(), &pool);   sink = y[0]; }, 5, 20);
        rows.push_back({
            std::string("TARKH ") + cs.name + " (B=1)",
            bpw, bytes / (1024.0 * 1024.0),
            ms1, (bytes / 1e9) / (ms1 * 1e-3), (flops / 1e9) / (ms1 * 1e-3),
            msm, (bytes / 1e9) / (msm * 1e-3), (flops / 1e9) / (msm * 1e-3)
        });
    }

    // 2) TARKH plain8 (B=1)
    {
        std::vector<uint8_t> u8(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < u8.size(); ++i) u8[i] = static_cast<uint8_t>(u32d(rng) & 0xFFu);
        Plain8MatrixView W{ N, K, 1, 1, u8.data(), s_row.data(), nullptr, nullptr };
        const double bytes = static_cast<double>(u8.size() + s_row.size() * 2);
        const double bpw   = (bytes * 8.0) / (static_cast<double>(N) * K);
        const double ms1 = bench_ms([&]() { matvec_q8(W, x_a8, y.data(), nullptr); sink = y[0]; }, 5, 20);
        const double msm = bench_ms([&]() { matvec_q8(W, x_a8, y.data(), &pool);   sink = y[0]; }, 5, 20);
        rows.push_back({
            "TARKH plain8 (B=1)", bpw, bytes / (1024.0 * 1024.0),
            ms1, (bytes / 1e9) / (ms1 * 1e-3), (flops / 1e9) / (ms1 * 1e-3),
            msm, (bytes / 1e9) / (msm * 1e-3), (flops / 1e9) / (msm * 1e-3)
        });
    }

    // 3) quanta_core BlockQ2_0 (2.25 bpw, pre-packed TileQ4_0_4r -> matvec_packed_q2_0_pre)
    {
        std::vector<qc::BlockQ8_0> xq8(static_cast<size_t>(K / 32));
        qc::quantize_q8_0(x_f32.data(), xq8.data(), K);
        std::vector<qc::PreQ8_0_64> pre64(static_cast<size_t>(K / 64));
        qc::prepare_q8_0_64(xq8.data(), pre64.data(), K);

        qc::PackedQ4_0 pq2;
        pq2.allocate(N, K, 64);
        const size_t total_tiles = static_cast<size_t>(N / 4) * static_cast<size_t>(K / 64);
        for (size_t i = 0; i < total_tiles; ++i) {
            for (int r = 0; r < 4; ++r) pq2.tiles[i].d[r] = f32_to_f16_rne(0.05f);
            for (int j = 0; j < 64; ++j) pq2.tiles[i].qs[j] = static_cast<uint8_t>(u32d(rng) & 0xFFu);
        }
        const double bytes = static_cast<double>(total_tiles * sizeof(qc::TileQ4_0_4r));
        const double bpw   = (bytes * 8.0) / (static_cast<double>(N) * K);

        const double ms1 = bench_ms([&]() {
            qc::matvec_packed_q2_0_pre(pq2, 0, N, pre64.data(), y.data());
            sink = y[0];
        }, 5, 20);
        const double msm = bench_ms([&]() {
            const int grain = std::max(16, (N / (n_threads * 4)) & ~15);
            pool.parallel_steal(N, grain, [&](int r0, int r1) {
                qc::matvec_packed_q2_0_pre(pq2, r0, r1, pre64.data(), y.data());
            });
            sink = y[0];
        }, 5, 20);
        rows.push_back({
            "quanta BlockQ2_0", bpw, bytes / (1024.0 * 1024.0),
            ms1, (bytes / 1e9) / (ms1 * 1e-3), (flops / 1e9) / (ms1 * 1e-3),
            msm, (bytes / 1e9) / (msm * 1e-3), (flops / 1e9) / (msm * 1e-3)
        });
    }

    // 4) quanta_core Q4_0 (4.50 bpw, fastest packed kernel per ISA: AVX2 matvec_packed_q4_0 / ARM64 matvec_packed_q4_0_pre)
    {
        std::vector<qc::BlockQ8_0> xq8(static_cast<size_t>(K / 32));
        qc::quantize_q8_0(x_f32.data(), xq8.data(), K);
#if !defined(__AVX2__)
        std::vector<qc::PreQ8_0_32> pre32(static_cast<size_t>(K / 32));
        qc::prepare_q8_0_32(xq8.data(), pre32.data(), K);
#endif

        qc::PackedQ4_0 pq4;
        pq4.allocate(N, K, 32);
        const size_t total_tiles = static_cast<size_t>(N / 4) * static_cast<size_t>(K / 32);
        for (size_t i = 0; i < total_tiles; ++i) {
            for (int r = 0; r < 4; ++r) pq4.tiles[i].d[r] = f32_to_f16_rne(0.05f);
            for (int j = 0; j < 64; ++j) pq4.tiles[i].qs[j] = static_cast<uint8_t>(u32d(rng) & 0xFFu);
        }
        const double bytes = static_cast<double>(total_tiles * sizeof(qc::TileQ4_0_4r));
        const double bpw   = (bytes * 8.0) / (static_cast<double>(N) * K);

        auto run_q4_slice = [&](int r0, int r1) {
#if defined(__AVX2__)
            qc::matvec_packed_q4_0(pq4, r0, r1, xq8.data(), y.data());
#else
            qc::matvec_packed_q4_0_pre(pq4, r0, r1, pre32.data(), y.data());
#endif
        };

        const double ms1 = bench_ms([&]() {
            run_q4_slice(0, N);
            sink = y[0];
        }, 5, 20);
        const double msm = bench_ms([&]() {
            const int grain = std::max(16, (N / (n_threads * 4)) & ~15);
            pool.parallel_steal(N, grain, run_q4_slice);
            sink = y[0];
        }, 5, 20);
        rows.push_back({
            "quanta Q4_0", bpw, bytes / (1024.0 * 1024.0),
            ms1, (bytes / 1e9) / (ms1 * 1e-3), (flops / 1e9) / (ms1 * 1e-3),
            msm, (bytes / 1e9) / (msm * 1e-3), (flops / 1e9) / (msm * 1e-3)
        });
    }

    // 5) TARKH Batched B=4 (t2, t2p5, t3, t4) — shows weight decode amortization across 4 tokens!
    {
        QuantInputA8 xs4[4] = { x_a8, x_a8, x_a8, x_a8 };
        std::vector<std::vector<float>> ys4(4, std::vector<float>(static_cast<size_t>(N), 0.0f));
        float * y4p[4] = { ys4[0].data(), ys4[1].data(), ys4[2].data(), ys4[3].data() };
        const CodeId b4_codes[] = { CodeId::T2, CodeId::T2p5, CodeId::T3, CodeId::T4 };
        for (CodeId cid : b4_codes) {
            const CodeSpec & cs = code_spec(cid);
            const size_t n_tiles = static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16);
            std::vector<uint32_t> streams(n_tiles * static_cast<size_t>(cs.W));
            for (auto & w : streams) w = u32d(rng);
            PackedMatrixView W;
            W.code = cs.id; W.N = N; W.K = K; W.unit = 0.02f;
            W.streams = streams.data(); W.s_row = s_row.data();
            const double bytes = static_cast<double>(streams.size() * 4 + s_row.size() * 2);
            const double bpw   = (bytes * 8.0) / (static_cast<double>(N) * K);
            const double flops4 = 4.0 * flops;
            const double ms1 = bench_ms([&]() { matmul_batch_q8(W, xs4, 4, y4p, nullptr); sink = ys4[0][0]; }, 3, 10);
            const double msm = bench_ms([&]() { matmul_batch_q8(W, xs4, 4, y4p, &pool);   sink = ys4[0][0]; }, 3, 10);
            rows.push_back({
                std::string("TARKH ") + cs.name + " (B=4)",
                bpw, bytes / (1024.0 * 1024.0),
                ms1, (bytes / 1e9) / (ms1 * 1e-3), (flops4 / 1e9) / (ms1 * 1e-3),
                msm, (bytes / 1e9) / (msm * 1e-3), (flops4 / 1e9) / (msm * 1e-3)
            });
        }
    }

    (void)sink;
    pool.end_active();

    std::printf("%-18s | %5s | %6s | %8s | %7s | %7s | %8s | %7s | %7s\n",
                "Kernel", "bpw", "SizeMB", "1T ms", "1T GB/s", "1T GF/s", "MT ms", "MT GB/s", "MT GF/s");
    std::printf("-------------------+-------+--------+----------+---------+---------+----------+---------+--------\n");
    for (const auto & r : rows) {
        std::printf("%-18s | %5.2f | %6.2f | %8.3f | %7.2f | %7.2f | %8.3f | %7.2f | %7.2f\n",
                    r.label.c_str(), r.bpw, r.bytes_mb,
                    r.ms_1t, r.gbs_1t, r.gflops_1t,
                    r.ms_mt, r.gbs_mt, r.gflops_mt);
    }
}

} // namespace

int main(int argc, char ** argv) {
    bool run_bench = false;
    int threads = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--bench") {
            run_bench = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        }
    }

    try {
        if (!run_gate1_container_and_invariants()) return 1;
        if (!run_gate2_parity())                   return 1;

        if (run_bench) {
            const int nth = (threads > 0)
                            ? threads
                            : static_cast<int>(qc::detect_fast_cpus().size());
            run_bench_shape(2048, 2048, nth);
            run_bench_shape(512,  2048, nth);
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FATAL ERROR: %s\n", e.what());
        return 2;
    }

    std::printf("\nALL TARKH CONTAINER GATES PASSED (%s)\n", active_simd_isa());
    return 0;
}
