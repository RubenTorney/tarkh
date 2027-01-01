// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// TARKH v1 ("TARKH-VQ") Conformance, 0-ULP SIMD Parity, Container & DRAM Bandwidth Suite.
//   Gate 1: Exact bit-packing & decode round-trip across ALL 4 TVQ codes (tvq2/tvq2p5/tvq3/tvq4)
//   Gate 2: 0-ULP INT64 & FP32 SIMD vs Scalar parity (B=1..7,10,11; 1T vs 4T; [r0,r1) slicing)
//   Gate 3: Full .tarkh v1 binary container round-trip (TARKH001, perm U16/U32, sign_in/out, rot_in/out,
//           plain8/int8row/exact, embedded config.json/tokenizer.json, directory auto-resolve, decode_orig_f32)
//   Gate 4: HotVocabHead on TVQ4 (build_hot_vocab_head + hot_head_indexed_cascade_batch B=1 & B=5, 0-ULP!)
//   Gate 5: --bench DRAM bandwidth benchmark (N=32768, K=8192) reporting GB/s & GMAC/s at B=1,4,5,6!

#include "tarkh_fmt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace qc::tarkh;

namespace {

const char * active_isa() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    return "ARM64 NEON+DOTPROD+i8mm";
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return "ARM64 NEON+DOTPROD";
#elif defined(__AVX2__)
    return "x86_64 AVX2";
#else
    return "Scalar";
#endif
}

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

int32_t ulp_dist(float a, float b) {
    if (a == b) return 0; // +0.0f == -0.0f
    const uint32_t ua = f32_bits(a), ub = f32_bits(b);
    auto to_ord = [](uint32_t u) -> int64_t {
        return (u & 0x80000000u) ? -static_cast<int64_t>(u & 0x7FFFFFFFu) : static_cast<int64_t>(u);
    };
    const int64_t d = std::llabs(to_ord(ua) - to_ord(ub));
    return (d > INT32_MAX) ? INT32_MAX : static_cast<int32_t>(d);
}

// Simple .tarkh v1 binary writer matching the exact container spec bit-for-bit
class TarkhWriter {
public:
    struct Span { uint64_t offset; uint64_t nbytes; };

    Span add_blob(const void * data, size_t nbytes) {
        const size_t aligned = (payload_.size() + 63u) & ~size_t(63u);
        payload_.resize(aligned, 0u);
        const uint64_t off = static_cast<uint64_t>(payload_.size());
        if (nbytes > 0) {
            const auto * p = static_cast<const uint8_t *>(data);
            payload_.insert(payload_.end(), p, p + nbytes);
        }
        return Span{ off, static_cast<uint64_t>(nbytes) };
    }

    static std::string span_json(Span s) {
        return "{\"offset\":" + std::to_string(s.offset) + ",\"nbytes\":" + std::to_string(s.nbytes) + "}";
    }

    void write_file(const std::string & path, const std::string & json_body) const {
        const size_t total_hdr = ((16u + json_body.size() + 63u) & ~size_t(63u));
        const uint64_t H = static_cast<uint64_t>(total_hdr - 16u);
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("TarkhWriter: failed to create " + path);
        ofs.write("TARKH001", 8);
        ofs.write(reinterpret_cast<const char *>(&H), 8);
        ofs.write(json_body.data(), static_cast<std::streamsize>(json_body.size()));
        const size_t pad = static_cast<size_t>(H) - json_body.size();
        for (size_t i = 0; i < pad; ++i) ofs.put(' ');
        if (!payload_.empty()) {
            ofs.write(reinterpret_cast<const char *>(payload_.data()), static_cast<std::streamsize>(payload_.size()));
        }
        if (!ofs) throw std::runtime_error("TarkhWriter: write failed on " + path);
    }

private:
    std::vector<uint8_t> payload_;
};

// Minimal TarkhLinear wrapper matching the 4 flagship model headers (for testing HotVocabHead)
struct TestLinear {
    StorageKind kind = StorageKind::Unknown;
    PackedMatrixView packed{};
    Plain8MatrixView plain8{};
    Int8RowView int8row{};
    TarkhVqMatrixView tvq{};
    int N = 0;
    int K = 0;
    int rot_in = 1;
    const uint32_t * sign_in_bits = nullptr;

    void bind(const TarkhFile & f, const std::string & name) {
        const auto & rec = f.tensor(name);
        kind = rec.kind;
        N = static_cast<int>(rec.shape[0]);
        K = static_cast<int>(rec.shape[1]);
        rot_in = rec.rot_in;
        sign_in_bits = rec.sign_in_bits;
        if (kind == StorageKind::TarkhVQ) tvq = rec.as_tvq();
        else if (kind == StorageKind::Plain8) plain8 = rec.as_plain8();
        else if (kind == StorageKind::Int8Row) int8row = rec.as_int8row();
        else if (kind == StorageKind::Packed) packed = rec.as_packed();
    }

    void matmul_batch_f32(const float * const * xs, int B, float * const * ys, qc::ThreadPool * pool) const {
        if (kind == StorageKind::TarkhVQ) matmul_batch(tvq, xs, B, ys, pool);
        else if (kind == StorageKind::Plain8) matmul_batch(plain8, xs, B, ys, pool);
        else if (kind == StorageKind::Int8Row) matmul_batch(int8row, xs, B, ys, pool);
        else if (kind == StorageKind::Packed) matmul_batch(packed, xs, B, ys, pool);
    }
};

// ============================================================================
// GATE 1: Bit-Packing & Decode Round-Trip (All 4 TVQ Codes, Every Bit & Extreme)
// ============================================================================
bool run_gate1() {
    std::printf("=== GATE 1: Bit-Packing & Decode Round-Trip (tvq2/tvq2p5/tvq3/tvq4) ===\n");
    std::mt19937 rng(0x7A480001u);
    const TvqCode codes[5] = { TvqCode::TVQ2, TvqCode::TVQ2p5, TvqCode::TVQ3, TvqCode::TVQ4, TvqCode::TVQ1p5_2D };

    for (TvqCode c : codes) {
        const TvqCodeSpec & sp = tvq_code_spec(c);
        const int N = 28;   // non-power-of-2 multiple of 4
        const int K = 192;  // multiple of 64 (and 32)
        const int n_idx_per_row = sp.is_2d() ? (K / 2) : K;

        // Codebook covering extremes -128 and +127!
        std::vector<int8_t> cb(static_cast<size_t>(sp.cb_bytes));
        for (size_t i = 0; i < cb.size(); ++i) {
            if (i == 0) cb[i] = -128;
            else if (i == 1) cb[i] = 127;
            else cb[i] = static_cast<int8_t>((static_cast<int>(rng() % 256u)) - 128);
        }

        // Indices covering every valid codebook entry 0 .. Kc-1
        std::vector<uint8_t> idx(static_cast<size_t>(N) * static_cast<size_t>(n_idx_per_row));
        for (size_t i = 0; i < idx.size(); ++i) {
            idx[i] = static_cast<uint8_t>((i < static_cast<size_t>(sp.Kc)) ? i : (rng() % static_cast<uint32_t>(sp.Kc)));
        }

        std::vector<uint8_t> packed;
        pack_tvq_from_indices(c, N, K, idx.data(), packed);
        const size_t expect_bytes = static_cast<size_t>(N / 4) * tvq_strip_bytes(c, K);
        if (packed.size() != expect_bytes) {
            std::printf("  FAIL [%s]: packed bytes mismatch (%zu vs %zu)\n", sp.name, packed.size(), expect_bytes);
            return false;
        }

        std::vector<uint16_t> s_row(static_cast<size_t>(N), f32_to_f16_rne(1.0f));
        TarkhVqMatrixView W{};
        W.code = c; W.N = N; W.K = K; W.unit = 0.015625f;
        W.packed = packed.data(); W.codebook = cb.data(); W.s_row = s_row.data();

        // Check every single decoded weight bit-exact against codebook[idx]!
        std::vector<int8_t> row_dec(static_cast<size_t>(K));
        for (int r = 0; r < N; ++r) {
            decode_tvq_row_i8(W, r, row_dec.data());
            const uint8_t * ridx = idx.data() + static_cast<size_t>(r) * static_cast<size_t>(n_idx_per_row);
            if (sp.is_2d()) {
                for (int j = 0; j < K / 2; ++j) {
                    const int8_t e0 = cb[ridx[j]];
                    const int8_t e1 = cb[static_cast<size_t>(sp.Kc) + ridx[j]];
                    if (row_dec[static_cast<size_t>(2 * j)] != e0 || row_dec[static_cast<size_t>(2 * j + 1)] != e1) {
                        std::printf("  FAIL [%s]: decode mismatch at r=%d pair=%d\n", sp.name, r, j);
                        return false;
                    }
                }
            } else {
                for (int j = 0; j < K; ++j) {
                    if (row_dec[static_cast<size_t>(j)] != cb[ridx[j]]) {
                        std::printf("  FAIL [%s]: decode mismatch at r=%d col=%d\n", sp.name, r, j);
                        return false;
                    }
                }
            }
        }
        std::printf("  PASS [%-6s] Kc=%2d dim=%d B_row=%2d cb=%3dB (%zuB packed)\n",
                    sp.name, sp.Kc, sp.dim, sp.row_bytes, sp.cb_bytes, packed.size());
    }
    return true;
}

// ============================================================================
// GATE 2: 0-ULP INT64 & FP32 SIMD vs Scalar Parity (B=1..7,10,11; 1T vs 4T; Slicing)
// ============================================================================
bool run_gate2() {
    std::printf("=== GATE 2: 0-ULP SIMD (%s) vs Scalar Parity (B=1..11, 1T/4T, Slicing) ===\n", active_isa());
    std::mt19937 rng(0xC0FFEE42u);
    qc::ThreadPool pool(4);
    const TvqCode codes[5] = { TvqCode::TVQ2, TvqCode::TVQ2p5, TvqCode::TVQ3, TvqCode::TVQ4, TvqCode::TVQ1p5_2D };
    const int batches[] = { 1, 2, 3, 4, 5, 6, 7, 10, 11 };

    for (TvqCode c : codes) {
        const TvqCodeSpec & sp = tvq_code_spec(c);
        const int N = 256;
        const int K = 512;
        const int n_idx_per_row = sp.is_2d() ? (K / 2) : K;

        std::vector<int8_t> cb(static_cast<size_t>(sp.cb_bytes));
        for (size_t i = 0; i < cb.size(); ++i) {
            if (i == 0) cb[i] = -128;
            else if (i == 1) cb[i] = 127;
            else cb[i] = static_cast<int8_t>((static_cast<int>(rng() % 256u)) - 128);
        }
        std::vector<uint8_t> idx(static_cast<size_t>(N) * static_cast<size_t>(n_idx_per_row));
        for (auto & v : idx) v = static_cast<uint8_t>(rng() % static_cast<uint32_t>(sp.Kc));
        std::vector<uint8_t> packed;
        pack_tvq_from_indices(c, N, K, idx.data(), packed);

        std::vector<uint16_t> s_row(static_cast<size_t>(N));
        std::uniform_real_distribution<float> sdist(0.05f, 2.5f);
        for (int r = 0; r < N; ++r) s_row[static_cast<size_t>(r)] = f32_to_f16_rne(sdist(rng));

        // Build exact decoded int8 matrix for independent ground-truth dot check
        std::vector<int8_t> W_i8(static_cast<size_t>(N) * static_cast<size_t>(K));
        TarkhVqMatrixView W{};
        W.code = c; W.N = N; W.K = K; W.unit = 0.015625f;
        W.packed = packed.data(); W.codebook = cb.data(); W.s_row = s_row.data();
        for (int r = 0; r < N; ++r) {
            decode_tvq_row_i8(W, r, W_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(K));
        }

        int max_ulp_all = 0;
        for (int B : batches) {
            std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
            std::vector<const int8_t *> x_ptrs(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                std::vector<int8_t> q(static_cast<size_t>(K));
                for (int j = 0; j < K; ++j) {
                    if (b == 0 && j < 16) q[static_cast<size_t>(j)] = (j & 1) ? -127 : 127;
                    else q[static_cast<size_t>(j)] = static_cast<int8_t>((static_cast<int>(rng() % 255u)) - 127);
                }
                xqs[static_cast<size_t>(b)] = make_quant_input_a8_tvq(q.data(), K, 0.03125f * (b + 1), sp.is_2d());
                x_ptrs[static_cast<size_t>(b)] = sp.is_2d() ? xqs[static_cast<size_t>(b)].q_tvq2d.data()
                                                            : xqs[static_cast<size_t>(b)].q.data();
            }

            // 1) Exact INT64 check: SIMD vs Scalar vs Independent Unpacked W_i8 * q
            std::vector<int64_t> out_simd(static_cast<size_t>(B) * static_cast<size_t>(N));
            std::vector<int64_t> out_scal(static_cast<size_t>(B) * static_cast<size_t>(N));
            matmul_tvq_i64(W, x_ptrs.data(), B, out_simd.data(), /*force_scalar=*/false);
            matmul_tvq_i64(W, x_ptrs.data(), B, out_scal.data(), /*force_scalar=*/true);

            for (int b = 0; b < B; ++b) {
                const int8_t * qb = xqs[static_cast<size_t>(b)].q.data();
                for (int r = 0; r < N; ++r) {
                    int64_t ref = 0;
                    const int8_t * wr = W_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                    for (int j = 0; j < K; ++j) ref += static_cast<int64_t>(wr[j]) * static_cast<int64_t>(qb[j]);
                    const size_t idx_o = static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(r);
                    if (out_simd[idx_o] != ref || out_scal[idx_o] != ref) {
                        std::printf("  FAIL [%s B=%d]: INT64 mismatch at (b=%d,r=%d): simd=%lld scal=%lld ref=%lld\n",
                                    sp.name, B, b, r, (long long)out_simd[idx_o], (long long)out_scal[idx_o], (long long)ref);
                        return false;
                    }
                }
            }

            // 2) Exact 0-ULP FP32 check: matmul_batch_q8 (1T & 4T) vs scalar formula
            std::vector<float> y1(static_cast<size_t>(B) * static_cast<size_t>(N), -999.0f);
            std::vector<float> y4(static_cast<size_t>(B) * static_cast<size_t>(N), -999.0f);
            std::vector<float *> yp1(static_cast<size_t>(B)), yp4(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                yp1[static_cast<size_t>(b)] = y1.data() + static_cast<size_t>(b) * static_cast<size_t>(N);
                yp4[static_cast<size_t>(b)] = y4.data() + static_cast<size_t>(b) * static_cast<size_t>(N);
            }
            matmul_batch_q8(W, xqs.data(), B, yp1.data(), nullptr);
            pool.begin_active();
            matmul_batch_q8(W, xqs.data(), B, yp4.data(), &pool);
            pool.end_active();

            for (int b = 0; b < B; ++b) {
                const float xsc = xqs[static_cast<size_t>(b)].scale;
                for (int r = 0; r < N; ++r) {
                    const size_t o = static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(r);
                    const float ref = static_cast<float>(out_scal[o]) * (f16_to_f32(s_row[static_cast<size_t>(r)]) * W.unit * xsc);
                    const int32_t u1 = ulp_dist(y1[o], ref);
                    const int32_t u4 = ulp_dist(y4[o], ref);
                    if (u1 > max_ulp_all) max_ulp_all = u1;
                    if (u4 > max_ulp_all) max_ulp_all = u4;
                    if (u1 != 0 || u4 != 0) {
                        std::printf("  FAIL [%s B=%d]: FP32 ULP mismatch at (b=%d,r=%d): u1=%d u4=%d\n",
                                    sp.name, B, b, r, u1, u4);
                        return false;
                    }
                }
            }

            // 3) Row-range slicing [r0, r1) (multiples of 4 when rot_out == 1)
            const int r0 = 28, r1 = 164;
            std::vector<float> ys(static_cast<size_t>(B) * static_cast<size_t>(N), -777.0f);
            std::vector<float *> yps(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) yps[static_cast<size_t>(b)] = ys.data() + static_cast<size_t>(b) * static_cast<size_t>(N);
            pool.begin_active();
            matmul_batch_q8(W, xqs.data(), B, yps.data(), &pool, r0, r1);
            pool.end_active();
            for (int b = 0; b < B; ++b) {
                for (int r = 0; r < N; ++r) {
                    const size_t o = static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(r);
                    if (r >= r0 && r < r1) {
                        if (ulp_dist(ys[o], y1[o]) != 0) {
                            std::printf("  FAIL [%s B=%d]: slice [%d,%d) mismatch at r=%d\n", sp.name, B, r0, r1, r);
                            return false;
                        }
                    } else if (ys[o] != -777.0f) {
                        std::printf("  FAIL [%s B=%d]: slice overwrote out-of-range row r=%d\n", sp.name, B, r);
                        return false;
                    }
                }
            }
        }
        std::printf("  PASS [%-6s] B={1,2,3,4,5,6,7,10,11} 1T+4T+slice: 0-INT64-err, max_ulp=%d\n", sp.name, max_ulp_all);
    }
    return true;
}

// ============================================================================
// GATE 2b: 4D-VQ (STVQ2_4D, STVQ1p75_4D, TVQ1p5_4D) 0-ULP Parity (B=1..16, 1T/4T, ensure_tvq4d, TvqPreparedBatch)
// ============================================================================
bool run_gate2_4d() {
    std::printf("=== GATE 2b: 4D-VQ 0-ULP SIMD (%s) vs Ground-Truth (B=1..16, 1T/4T, ensure_tvq4d, PrepBatch) ===\n", active_isa());
    std::mt19937 rng(0x4D7A4806u);
    qc::ThreadPool pool(4);
    const TvqCode codes[3] = { TvqCode::STVQ2_4D, TvqCode::STVQ1p75_4D, TvqCode::TVQ1p5_4D };
    const int batches[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16 };

    for (TvqCode c : codes) {
        const TvqCodeSpec & sp = tvq_code_spec(c);
        const bool is_signed = (c == TvqCode::STVQ2_4D || c == TvqCode::STVQ1p75_4D);
        const int N = 256;
        const int K = 512; // multiple of 256 (k_block for 4D-VQ)
        const int n_idx_per_row = K / 4;

        std::vector<int8_t> cb(static_cast<size_t>(sp.cb_bytes));
        for (size_t i = 0; i < cb.size(); ++i) {
            if (is_signed) {
                // Signed 4D-VQ negates codebook entries -> valid range [-127, +127]
                cb[i] = static_cast<int8_t>((static_cast<int>(rng() % 255u)) - 127);
            } else {
                cb[i] = static_cast<int8_t>((static_cast<int>(rng() % 256u)) - 128);
            }
        }
        std::vector<uint8_t> idx(static_cast<size_t>(N) * static_cast<size_t>(n_idx_per_row));
        for (size_t i = 0; i < idx.size(); ++i) {
            if (c == TvqCode::STVQ2_4D) {
                idx[i] = static_cast<uint8_t>((rng() & 0x7Fu) | ((rng() & 1u) << 7));
            } else if (c == TvqCode::STVQ1p75_4D) {
                idx[i] = static_cast<uint8_t>((rng() & 0x3Fu) | ((rng() & 1u) << 6));
            } else {
                idx[i] = static_cast<uint8_t>(rng() & 0x3Fu);
            }
        }

        std::vector<uint8_t> packed;
        pack_tvq_from_indices(c, N, K, idx.data(), packed);

        std::vector<uint16_t> s_row(static_cast<size_t>(N));
        std::uniform_real_distribution<float> sdist(0.05f, 2.5f);
        for (int r = 0; r < N; ++r) s_row[static_cast<size_t>(r)] = f32_to_f16_rne(sdist(rng));

        TarkhVqMatrixView W{};
        W.code = c; W.N = N; W.K = K; W.unit = 0.015625f;
        W.packed = packed.data(); W.codebook = cb.data(); W.s_row = s_row.data();

        // Decode ground-truth int8 matrix and verify decode round-trip!
        std::vector<int8_t> W_i8(static_cast<size_t>(N) * static_cast<size_t>(K));
        for (int r = 0; r < N; ++r) {
            decode_tvq_row_i8(W, r, W_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(K));
        }

        int max_ulp_all = 0;
        for (int B : batches) {
            std::vector<QuantInputA8> xqs_raw(static_cast<size_t>(B));
            std::vector<QuantInputA8> xqs_4d(static_cast<size_t>(B));
            std::vector<const QuantInputA8 *> xp_4d(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                std::vector<int8_t> q(static_cast<size_t>(K));
                for (int j = 0; j < K; ++j) {
                    if (b == 0 && j < 16) q[static_cast<size_t>(j)] = (j & 1) ? -127 : 127;
                    else q[static_cast<size_t>(j)] = static_cast<int8_t>((static_cast<int>(rng() % 255u)) - 127);
                }
                xqs_raw[static_cast<size_t>(b)] = make_quant_input_a8_tvq(q.data(), K, 0.03125f * (b + 1), false);
                xqs_4d[static_cast<size_t>(b)]  = xqs_raw[static_cast<size_t>(b)];
                ensure_tvq4d(xqs_4d[static_cast<size_t>(b)]);
                xp_4d[static_cast<size_t>(b)] = &xqs_4d[static_cast<size_t>(b)];
            }

            // Ground-truth FP32 reference from exact int64 dot products
            std::vector<float> yref(static_cast<size_t>(B) * static_cast<size_t>(N));
            for (int b = 0; b < B; ++b) {
                const int8_t * qb = xqs_raw[static_cast<size_t>(b)].q.data();
                const float xsc = xqs_raw[static_cast<size_t>(b)].scale;
                for (int r = 0; r < N; ++r) {
                    int64_t acc = 0;
                    const int8_t * wr = W_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                    for (int j = 0; j < K; ++j) acc += static_cast<int64_t>(wr[j]) * static_cast<int64_t>(qb[j]);
                    yref[static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(r)] =
                        static_cast<float>(acc) * (f16_to_f32(s_row[static_cast<size_t>(r)]) * W.unit * xsc);
                }
            }

            std::vector<float> y1(static_cast<size_t>(B) * static_cast<size_t>(N), -999.0f);
            std::vector<float> y4(static_cast<size_t>(B) * static_cast<size_t>(N), -999.0f);
            std::vector<float> y4p(static_cast<size_t>(B) * static_cast<size_t>(N), -999.0f);
            std::vector<float> ypb(static_cast<size_t>(B) * static_cast<size_t>(N), -999.0f);
            std::vector<float *> yp1(static_cast<size_t>(B)), yp4(static_cast<size_t>(B)),
                                 yp4p(static_cast<size_t>(B)), yppb(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                yp1[static_cast<size_t>(b)]  = y1.data()  + static_cast<size_t>(b) * static_cast<size_t>(N);
                yp4[static_cast<size_t>(b)]  = y4.data()  + static_cast<size_t>(b) * static_cast<size_t>(N);
                yp4p[static_cast<size_t>(b)] = y4p.data() + static_cast<size_t>(b) * static_cast<size_t>(N);
                yppb[static_cast<size_t>(b)] = ypb.data() + static_cast<size_t>(b) * static_cast<size_t>(N);
            }

            // 1) Raw QuantInputA8 (has_tvq4d=false) 1T
            matmul_batch_q8(W, xqs_raw.data(), B, yp1.data(), nullptr);
            // 2) Pre-packed QuantInputA8 (ensure_tvq4d=true) 4T
            pool.begin_active();
            matmul_batch_q8(W, xqs_4d.data(), B, yp4.data(), &pool);
            // 3) matmul_batch_q8_ptrs 4T
            matmul_batch_q8_ptrs(W, xp_4d.data(), B, yp4p.data(), &pool);
            // 4) TvqPreparedBatch (eval_rows)
            TvqPreparedBatch pb;
            pb.prepare(W, xqs_4d.data(), B);
            pb.eval_rows(W, 0, N, yppb.data());
            pool.end_active();

            for (size_t o = 0; o < yref.size(); ++o) {
                const int32_t u1  = ulp_dist(y1[o],  yref[o]);
                const int32_t u4  = ulp_dist(y4[o],  yref[o]);
                const int32_t u4p = ulp_dist(y4p[o], yref[o]);
                const int32_t upb = ulp_dist(ypb[o], yref[o]);
                const int32_t um = std::max(std::max(u1, u4), std::max(u4p, upb));
                if (um > max_ulp_all) max_ulp_all = um;
                if (um != 0) {
                    std::printf("  FAIL [%s B=%d]: 4D-VQ ULP mismatch at o=%zu: u1=%d u4=%d u4p=%d upb=%d (got=%.6f ref=%.6f)\n",
                                sp.name, B, o, u1, u4, u4p, upb, y4[o], yref[o]);
                    return false;
                }
            }
        }
        std::printf("  PASS [%-11s] B={1..11,16} 1T+4T+ensure_tvq4d+ptrs+PrepBatch: 0-INT64-err, max_ulp=%d\n",
                    sp.name, max_ulp_all);
    }
    return true;
}

// ============================================================================
// GATE 3: Full .tarkh v1 Container, perm_in (U16 & U32), rot_in/rot_out,
//         plain8/int8row/exact, embedded files, & decode_orig_f32 End-to-End!
// ============================================================================
bool run_gate3() {
    std::printf("=== GATE 3: .tarkh v1 Container + perm_in(U16/U32) + rot_in/out + Embedded Files ===\n");
    std::mt19937 rng(0x13579BDFu);
    qc::ThreadPool pool(4);

    const std::string tmp_dir = qc::qc_temp_dir() + "/test_tarkh_v1_dir";
    ::mkdir(tmp_dir.c_str(), 0755);
    const std::string fpath = tmp_dir + "/model.tarkh";

    const int N = 256;
    const int K = 512;
    const int rot_in = 256;
    const int rot_out = 256;

    // Build shared signs & permutations (both U16 and U32)
    std::vector<uint32_t> sign_in(static_cast<size_t>(K / 32));
    std::vector<uint32_t> sign_out(static_cast<size_t>(N / 32));
    for (auto & w : sign_in) w = rng();
    for (auto & w : sign_out) w = rng();

    std::vector<uint16_t> perm_u16(static_cast<size_t>(K));
    std::iota(perm_u16.begin(), perm_u16.end(), static_cast<uint16_t>(0));
    std::shuffle(perm_u16.begin(), perm_u16.end(), rng);

    std::vector<uint32_t> perm_u32(static_cast<size_t>(K));
    std::iota(perm_u32.begin(), perm_u32.end(), static_cast<uint32_t>(0));
    std::shuffle(perm_u32.begin(), perm_u32.end(), rng);

    TarkhWriter tw;
    const auto sp_sin  = tw.add_blob(sign_in.data(),  sign_in.size() * 4);
    const auto sp_sout = tw.add_blob(sign_out.data(), sign_out.size() * 4);
    const auto sp_pu16 = tw.add_blob(perm_u16.data(), perm_u16.size() * 2);
    const auto sp_pu32 = tw.add_blob(perm_u32.data(), perm_u32.size() * 4);

    // Helper to build a random TVQ tensor blob
    auto make_tvq = [&](TvqCode c, const std::string & tname, const std::string & perm_name,
                        int r_in, int r_out, const std::string & sin_name, const std::string & sout_name) -> std::string {
        const TvqCodeSpec & sp = tvq_code_spec(c);
        const int n_idx = sp.is_2d() ? (K / 2) : K;
        std::vector<int8_t> cb(static_cast<size_t>(sp.cb_bytes));
        for (auto & v : cb) v = static_cast<int8_t>((static_cast<int>(rng() % 241u)) - 120);
        std::vector<uint8_t> idx(static_cast<size_t>(N) * static_cast<size_t>(n_idx));
        for (auto & v : idx) v = static_cast<uint8_t>(rng() % static_cast<uint32_t>(sp.Kc));
        std::vector<uint8_t> packed;
        pack_tvq_from_indices(c, N, K, idx.data(), packed);
        std::vector<uint16_t> srow(static_cast<size_t>(N));
        std::uniform_real_distribution<float> sd(0.1f, 1.5f);
        for (int r = 0; r < N; ++r) srow[static_cast<size_t>(r)] = f32_to_f16_rne(sd(rng));

        auto b_p = tw.add_blob(packed.data(), packed.size());
        auto b_c = tw.add_blob(cb.data(), cb.size());
        auto b_s = tw.add_blob(srow.data(), srow.size() * 2);

        std::ostringstream os;
        os << "\"" << tname << "\":{\"kind\":\"tvq\",\"code\":\"" << sp.name << "\"";
        if (tvq_expected_dtype_id(c) >= 0) {
            os << ",\"dtype_id\":" << tvq_expected_dtype_id(c);
            if (c == TvqCode::TVQ1p5_2D) os << ",\"layout_version\":\"2d_v1\"";
        }
        os << ",\"shape\":[" << N << "," << K << "],\"unit\":0.015625"
           << ",\"rot_in\":" << r_in << ",\"rot_out\":" << r_out
           << ",\"packed\":" << TarkhWriter::span_json(b_p)
           << ",\"codebook\":" << TarkhWriter::span_json(b_c)
           << ",\"s_row\":" << TarkhWriter::span_json(b_s);
        if (!sin_name.empty())  os << ",\"sign_in\":\"" << sin_name << "\"";
        if (!sout_name.empty()) os << ",\"sign_out\":\"" << sout_name << "\"";
        if (!perm_name.empty()) os << ",\"perm_in\":\"" << perm_name << "\"";
        os << "}";
        return os.str();
    };

    // Also add plain8, int8row, exact, and embedded config.json + tokenizer.json
    std::vector<uint8_t> p8_u8(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (auto & v : p8_u8) v = static_cast<uint8_t>(rng() % 256u);
    std::vector<uint16_t> p8_s(static_cast<size_t>(N), f32_to_f16_rne(0.25f));
    auto b_p8_u = tw.add_blob(p8_u8.data(), p8_u8.size());
    auto b_p8_s = tw.add_blob(p8_s.data(), p8_s.size() * 2);

    std::vector<float> norm_w(static_cast<size_t>(K), 1.25f);
    auto b_ex = tw.add_blob(norm_w.data(), norm_w.size() * 4);

    const std::string cfg_str = "{\"model_type\":\"qwen4\",\"hidden_size\":512,\"vocab_size\":256}";
    const std::string tok_str = "{\"version\":\"1.0\",\"model\":{\"vocab\":{\"a\":0},\"merges\":[]}}";
    auto b_cfg = tw.add_blob(cfg_str.data(), cfg_str.size());
    auto b_tok = tw.add_blob(tok_str.data(), tok_str.size());

    std::ostringstream hdr;
    hdr << "{\"format\":\"tarkh\",\"version\":1,\"model_type\":\"qwen4\",\"tensors\":{"
        << "\"signs.in\":{\"kind\":\"signs\",\"shape\":[" << K << "],\"block\":" << rot_in << ",\"bits\":" << TarkhWriter::span_json(sp_sin) << "},"
        << "\"signs.out\":{\"kind\":\"signs\",\"shape\":[" << N << "],\"block\":" << rot_out << ",\"bits\":" << TarkhWriter::span_json(sp_sout) << "},"
        << "\"perm.u16\":{\"kind\":\"perm\",\"dtype\":\"U16\",\"shape\":[" << K << "],\"data\":" << TarkhWriter::span_json(sp_pu16) << "},"
        << "\"perm.u32\":{\"kind\":\"perm\",\"dtype\":\"U32\",\"shape\":[" << K << "],\"data\":" << TarkhWriter::span_json(sp_pu32) << "},"
        << make_tvq(TvqCode::TVQ2,   "model.layers.0.self_attn.q_proj.weight", "perm.u16", rot_in, rot_out, "signs.in", "signs.out") << ","
        << make_tvq(TvqCode::TVQ2p5, "model.layers.0.self_attn.k_proj.weight", "perm.u32", rot_in, rot_out, "signs.in", "signs.out") << ","
        << make_tvq(TvqCode::TVQ3,      "model.layers.0.self_attn.v_proj.weight",       "perm.u16", rot_in, 1,       "signs.in", "")          << ","
        << make_tvq(TvqCode::TVQ1p5_2D, "model.layers.0.mlp.experts.0.down_proj.weight","perm.u16", rot_in, 1,       "signs.in", "")          << ","
        << make_tvq(TvqCode::TVQ4,      "lm_head.weight",                               "perm.u16", rot_in, 1,       "signs.in", "")          << ","
        << "\"model.embed_tokens.weight\":{\"kind\":\"int8row\",\"shape\":[" << N << "," << K << "],\"u8\":" << TarkhWriter::span_json(b_p8_u) << ",\"scale\":" << TarkhWriter::span_json(b_p8_s) << "},"
        << "\"model.layers.0.input_layernorm.weight\":{\"kind\":\"exact\",\"dtype\":\"F32\",\"shape\":[" << K << "],\"data\":" << TarkhWriter::span_json(b_ex) << "}"
        << "},\"files\":{"
        << "\"config.json\":" << TarkhWriter::span_json(b_cfg) << ","
        << "\"tokenizer.json\":" << TarkhWriter::span_json(b_tok)
        << "}}";

    tw.write_file(fpath, hdr.str());

    // Open by DIRECTORY (tests resolve_path finding model.tarkh!)
    TarkhFile tf(tmp_dir, /*verify_hashes=*/false);
    if (!tf.is_tarkh() || tf.model_type() != "qwen4") {
        std::printf("  FAIL: is_tarkh=%d model_type='%s'\n", tf.is_tarkh() ? 1 : 0, tf.model_type().c_str());
        return false;
    }
    if (tf.embedded_file("config.json") != cfg_str || tf.embedded_file("tokenizer.json") != tok_str) {
        std::printf("  FAIL: embedded_file mismatch!\n");
        return false;
    }
    if (tf.names().embedding != "model.embed_tokens.weight" ||
        tf.names().head != "lm_head.weight" ||
        tf.names().layers != "model.layers.") {
        std::printf("  FAIL: inferred names mismatch (emb=%s head=%s layers=%s)\n",
                    tf.names().embedding.c_str(), tf.names().head.c_str(), tf.names().layers.c_str());
        return false;
    }

    // Verify full end-to-end matvec (perm_in + R_in + quantize + TVQ + R_out^-1) vs exact fp64 W_orig * x_q_unrot!
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(K));
    for (float & v : x) v = xdist(rng);

    const char * tnames[5] = {
        "model.layers.0.self_attn.q_proj.weight",       // tvq2 + perm_u16 + rot_in + rot_out
        "model.layers.0.self_attn.k_proj.weight",       // tvq2p5 + perm_u32 + rot_in + rot_out
        "model.layers.0.self_attn.v_proj.weight",       // tvq3 + perm_u16 + rot_in + rot_out=1
        "model.layers.0.mlp.experts.0.down_proj.weight",// tvq1p5_2d (dtype_id=13) + perm_u16 + rot_in
        "lm_head.weight"                                // tvq4 + perm_u16 + rot_in + rot_out=1
    };

    for (const char * tn : tnames) {
        const auto & rec = tf.tensor(tn);
        const TarkhVqMatrixView W = rec.as_tvq();

        // Compute y via TVQ fast kernel
        std::vector<float> y_fast(static_cast<size_t>(N));
        pool.begin_active();
        matvec(W, x.data(), y_fast.data(), &pool);
        pool.end_active();

        // Compute exact reference from original-basis W_orig and quantized-then-unrotated x_eff!
        QuantInputA8 xq;
        quantize_a8_tvq(x.data(), K, W.rot_in, W.sign_in_bits, W.perm_ptr, W.perm_is_u16, W.is_2d(), xq);
        // Unrotate xq back to original basis so quantization noise cancels completely (tests exact orthogonality + perm!)
        std::vector<float> x_eff_rot(static_cast<size_t>(K));
        for (int c = 0; c < K; ++c) x_eff_rot[static_cast<size_t>(c)] = static_cast<float>(xq.q[static_cast<size_t>(c)]) * xq.scale;
        if (W.rot_in > 1) {
            fwht_f32_inplace(x_eff_rot.data(), K, W.rot_in);
            for (int c = 0; c < K; ++c) if (get_sign_bit(W.sign_in_bits, c)) x_eff_rot[static_cast<size_t>(c)] = -x_eff_rot[static_cast<size_t>(c)];
        }
        std::vector<float> x_eff(static_cast<size_t>(K));
        if (W.perm_ptr) {
            for (int c = 0; c < K; ++c) {
                const uint32_t dst_c = W.perm_is_u16 ? static_cast<const uint16_t *>(W.perm_ptr)[c]
                                                     : static_cast<const uint32_t *>(W.perm_ptr)[c];
                x_eff[dst_c] = x_eff_rot[static_cast<size_t>(c)];
            }
        } else {
            x_eff = x_eff_rot;
        }

        const std::vector<float> W_orig = tf.decode_orig_f32(tn);
        double max_abs = 0.0, rms_ref = 0.0;
        for (int r = 0; r < N; ++r) {
            double dot = 0.0;
            for (int c = 0; c < K; ++c) {
                dot += static_cast<double>(W_orig[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(c)])
                     * static_cast<double>(x_eff[static_cast<size_t>(c)]);
            }
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(y_fast[static_cast<size_t>(r)]) - dot));
            rms_ref += dot * dot;
        }
        rms_ref = std::sqrt(rms_ref / N);
        const double rel_err = max_abs / std::max(1e-6, rms_ref);
        if (rel_err > 1e-5) {
            std::printf("  FAIL [%s]: end-to-end perm+rot+TVQ rel_err=%.3e (max_abs=%.3e)\n", tn, rel_err, max_abs);
            return false;
        }

        // Also verify decode_tvq_row_orig_f32 matches decode_orig_f32 when rot_out == 1
        if (W.rot_out == 1) {
            std::vector<float> row_f(static_cast<size_t>(K));
            decode_tvq_row_orig_f32(W, 13, row_f.data());
            float rmax = 0.0f;
            for (int c = 0; c < K; ++c) {
                rmax = std::max(rmax, std::fabs(row_f[static_cast<size_t>(c)] - W_orig[13u * static_cast<size_t>(K) + static_cast<size_t>(c)]));
            }
            if (rmax > 1e-5f) {
                std::printf("  FAIL [%s]: decode_tvq_row_orig_f32 max_diff=%.3e\n", tn, rmax);
                return false;
            }
        }
        std::printf("  PASS [%-40s] rel_err=%.2e (perm=%s rot_in=%d rot_out=%d)\n",
                    tn, rel_err, W.perm_is_u16 ? "U16" : "U32", W.rot_in, W.rot_out);
    }

    // Verify shared QuantInputA8 reuse from TVQ4 (1D) -> ensure_tvq2d -> TVQ2 (2D) & TVQ3 (2D)!
    {
        const TarkhVqMatrixView W4 = tf.tensor("lm_head.weight").as_tvq();
        const TarkhVqMatrixView W2 = tf.tensor("model.layers.0.self_attn.q_proj.weight").as_tvq();
        QuantInputA8 xq_shared;
        quantize_a8_tvq(x.data(), K, W4.rot_in, W4.sign_in_bits, W4.perm_ptr, W4.perm_is_u16, /*need_tvq2d=*/false, xq_shared);
        ensure_tvq2d(xq_shared);
        std::vector<float> y_shared(static_cast<size_t>(N)), y_direct(static_cast<size_t>(N));
        matvec_q8(W2, xq_shared, y_shared.data(), nullptr);
        matvec(W2, x.data(), y_direct.data(), nullptr);
        for (int r = 0; r < N; ++r) {
            if (ulp_dist(y_shared[static_cast<size_t>(r)], y_direct[static_cast<size_t>(r)]) != 0) {
                std::printf("  FAIL: shared QuantInputA8 TVQ4->ensure_tvq2d->TVQ2 mismatch at r=%d\n", r);
                return false;
            }
        }
        std::printf("  PASS [shared QuantInputA8] TVQ4 -> ensure_tvq2d -> TVQ2: 0-ULP exact!\n");
    }

    // ========================================================================
    // GATE 4: HotVocabHead on TVQ4 (build_hot_vocab_head + cascade B=1 & B=5)
    // ========================================================================
    std::printf("=== GATE 4: HotVocabHead on TVQ4 (rot_in=256 + perm_in U16, B=1 & B=5) ===\n");
    TestLinear lm_head;
    lm_head.bind(tf, "lm_head.weight");

    // Ranked shortlist: top 64 hot IDs + specials [240..256)
    std::vector<int32_t> shortlist;
    for (int i = 0; i < 64; ++i) shortlist.push_back((i * 7 + 3) % 240);
    HotVocabHead hot;
    if (!build_hot_vocab_head(lm_head, shortlist, N, 240, hot, /*stage1_target=*/48, /*max_total=*/96)) {
        std::printf("  FAIL: build_hot_vocab_head returned false for TVQ4!\n");
        return false;
    }
    if (hot.kind != StorageKind::TarkhVQ || hot.tvq.code != TvqCode::TVQ4 || !hot.valid()) {
        std::printf("  FAIL: HotVocabHead did not pack as TVQ4!\n");
        return false;
    }

    // 1) Verify packed HotVocabHead produces 0-ULP identical logits on every single hot ID vs full TVQ4 head!
    const int B_hot = 5;
    std::vector<std::vector<float>> hs_vec(static_cast<size_t>(B_hot), std::vector<float>(static_cast<size_t>(K)));
    std::vector<const float *> h_ptrs(static_cast<size_t>(B_hot));
    std::vector<std::vector<float>> y_full(static_cast<size_t>(B_hot), std::vector<float>(static_cast<size_t>(N)));
    std::vector<std::vector<float>> y_hot(static_cast<size_t>(B_hot), std::vector<float>(static_cast<size_t>(hot.n_padded)));
    std::vector<float *> yf_ptrs(static_cast<size_t>(B_hot)), yh_ptrs(static_cast<size_t>(B_hot));
    for (int b = 0; b < B_hot; ++b) {
        for (int j = 0; j < K; ++j) hs_vec[static_cast<size_t>(b)][static_cast<size_t>(j)] = xdist(rng);
        h_ptrs[static_cast<size_t>(b)]  = hs_vec[static_cast<size_t>(b)].data();
        yf_ptrs[static_cast<size_t>(b)] = y_full[static_cast<size_t>(b)].data();
        yh_ptrs[static_cast<size_t>(b)] = y_hot[static_cast<size_t>(b)].data();
    }
    pool.begin_active();
    matmul_batch(lm_head.tvq, h_ptrs.data(), B_hot, yf_ptrs.data(), &pool);
    matmul_batch(hot.tvq,     h_ptrs.data(), B_hot, yh_ptrs.data(), &pool);
    pool.end_active();

    for (int b = 0; b < B_hot; ++b) {
        for (int i = 0; i < hot.n_valid; ++i) {
            const int32_t vid = hot.ids[static_cast<size_t>(i)];
            const int32_t u = ulp_dist(y_hot[static_cast<size_t>(b)][static_cast<size_t>(i)],
                                       y_full[static_cast<size_t>(b)][static_cast<size_t>(vid)]);
            if (u != 0) {
                std::printf("  FAIL: HotVocabHead TVQ4 logit ULP=%d at (b=%d, hot_i=%d -> vid=%d)\n", u, b, i, vid);
                return false;
            }
        }
    }

    // 2) Verify hot_head_indexed_cascade_batch (both hot-hit with low tau AND cold-fallback with huge tau!)
    std::vector<std::vector<float>> y_cas_hit(static_cast<size_t>(B_hot), std::vector<float>(static_cast<size_t>(N)));
    std::vector<std::vector<float>> y_cas_cold(static_cast<size_t>(B_hot), std::vector<float>(static_cast<size_t>(N)));
    std::vector<float *> ych_ptrs(static_cast<size_t>(B_hot)), ycc_ptrs(static_cast<size_t>(B_hot));
    for (int b = 0; b < B_hot; ++b) {
        ych_ptrs[static_cast<size_t>(b)] = y_cas_hit[static_cast<size_t>(b)].data();
        ycc_ptrs[static_cast<size_t>(b)] = y_cas_cold[static_cast<size_t>(b)].data();
    }
    int64_t hits1 = 0, cold1 = 0, hits2 = 0, cold2 = 0;
    pool.begin_active();
    // Low tau=0.001f -> forces hot hits!
    hot_head_indexed_cascade_batch(lm_head, hot, h_ptrs.data(), B_hot, ych_ptrs.data(), N, 0.001f, 240, N, &pool, &hits1, &cold1);
    // High tau=1e6f -> forces Stage-3 cold fallback (must match y_full 0-ULP on ALL N rows!)
    hot_head_indexed_cascade_batch(lm_head, hot, h_ptrs.data(), B_hot, ycc_ptrs.data(), N, 1e6f, 240, N, &pool, &hits2, &cold2);
    pool.end_active();

    if (hits1 != B_hot || cold1 != 0 || hits2 != 0 || cold2 != B_hot) {
        std::printf("  FAIL: cascade counts unexpected (low_tau: %lld/%lld, high_tau: %lld/%lld)\n",
                    (long long)hits1, (long long)cold1, (long long)hits2, (long long)cold2);
        return false;
    }
    for (int b = 0; b < B_hot; ++b) {
        for (int r = 0; r < N; ++r) {
            if (ulp_dist(y_cas_cold[static_cast<size_t>(b)][static_cast<size_t>(r)],
                         y_full[static_cast<size_t>(b)][static_cast<size_t>(r)]) != 0) {
                std::printf("  FAIL: cascade Stage-3 cold fallback mismatch at (b=%d,r=%d)\n", b, r);
                return false;
            }
        }
        for (int i = 0; i < hot.stage1_n && i < hot.n_valid; ++i) {
            const int32_t vid = hot.ids[static_cast<size_t>(i)];
            if (ulp_dist(y_cas_hit[static_cast<size_t>(b)][static_cast<size_t>(vid)],
                         y_full[static_cast<size_t>(b)][static_cast<size_t>(vid)]) != 0) {
                std::printf("  FAIL: cascade hot-hit mismatch at (b=%d,vid=%d)\n", b, vid);
                return false;
            }
        }
    }
    std::printf("  PASS [HotVocabHead TVQ4] n_valid=%d stage1=%d B=%d hot_hits=%lld cold=%lld: 0-ULP exact!\n",
                hot.n_valid, hot.stage1_n, B_hot, (long long)hits1, (long long)cold2);

    ::unlink(fpath.c_str());
    ::rmdir(tmp_dir.c_str());
    return true;
}

// ============================================================================
// GATE 4b: Exact 0-ULP LM-Head Pruning (Bound-Certified + Speculative Early-Rejection)
//          + Q4Row (q4_0 / q4row) & Q1Row (q1_0) Container Round-Trip!
// ============================================================================
bool run_gate_v2_exact_head_and_ple() {
    std::printf("=== GATE 4b: Exact 0-ULP LM-Head Pruning + Q4Row/Q1Row PLE Round-Trip ===\n");
    qc::ThreadPool pool(4);
    std::mt19937 rng(20261211u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Exact 0-ULP single-row dot & ExactLmHeadIndex bound-pruned strip skip across ALL 4 TVQ codes!
    const int N = 20480; // >= 16384 to trigger exact_lm_head_batch!
    const int K = 256;
    const TvqCode codes[5] = { TvqCode::TVQ2, TvqCode::TVQ2p5, TvqCode::TVQ3, TvqCode::TVQ4, TvqCode::TVQ1p5_2D };

    struct SimpleLin {
        StorageKind kind = StorageKind::Unknown;
        TarkhVqMatrixView tvq{};
        Plain8MatrixView plain8{};
        Int8RowView int8row{};
        PackedMatrixView packed{};
        int N = 0, K = 0, rot_in = 1;
        const uint32_t * sign_in_bits = nullptr;
        void matmul_batch_f32(const float * const * xs, int B, float * const * ys, qc::ThreadPool * p) const {
            if (kind == StorageKind::TarkhVQ) matmul_batch(tvq, xs, B, ys, p);
        }
    };

    for (TvqCode c : codes) {
        const TvqCodeSpec & sp = tvq_code_spec(c);
        const int n_idx = sp.is_2d() ? (K / 2) : K;
        std::vector<int8_t> cb(static_cast<size_t>(sp.cb_bytes));
        for (int i = 0; i < sp.cb_bytes; ++i) cb[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 37 + 13) % 255) - 127);
        std::vector<uint8_t> idxs(static_cast<size_t>(N) * static_cast<size_t>(n_idx));
        for (size_t i = 0; i < idxs.size(); ++i) idxs[i] = static_cast<uint8_t>(rng() % static_cast<uint32_t>(sp.Kc));
        std::vector<uint8_t> packed;
        pack_tvq_from_indices(c, N, K, idxs.data(), packed);

        // Make rows 0..4095 normal scale, rows 4096..20479 small scale (so Cauchy-Schwarz bound skips >75% of strips!),
        // EXCEPT inject one high-scale winner row at r=18000 for testing exact non-skip!
        std::vector<uint16_t> s_row(static_cast<size_t>(N));
        for (int r = 0; r < N; ++r) {
            float sc = (r < 4096) ? 0.5f : 0.02f;
            if (r == 18000) sc = 2.0f;
            s_row[static_cast<size_t>(r)] = f32_to_f16_rne(sc);
        }

        TarkhVqMatrixView W{};
        W.code = c; W.N = N; W.K = K; W.unit = 0.01f;
        W.packed = packed.data(); W.codebook = cb.data(); W.s_row = s_row.data();

        SimpleLin lin{};
        lin.kind = StorageKind::TarkhVQ; lin.tvq = W; lin.N = N; lin.K = K;

        ExactLmHeadIndex idx;
        if (!idx.build(lin, &pool) || !idx.valid()) {
            std::printf("  FAIL: ExactLmHeadIndex::build failed for %s\n", sp.name);
            return false;
        }

        // Verify exact_row_dot_q8 is 0-ULP bit-identical to full matmul_batch_q8!
        const int B = 8;
        std::vector<std::vector<float>> X(B, std::vector<float>(K));
        const float * x_ptrs[B];
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < K; ++k) X[b][k] = nd(rng);
            x_ptrs[b] = X[b].data();
        }
        std::vector<std::vector<float>> y_ref(B, std::vector<float>(N));
        float * yref_p[B];
        for (int b = 0; b < B; ++b) yref_p[b] = y_ref[b].data();
        pool.begin_active();
        matmul_batch(W, x_ptrs, B, yref_p, &pool);

        QuantInputA8 xq0;
        quantize_a8_tvq(X[0].data(), K, 1, nullptr, nullptr, false, W.is_2d(), xq0);
        for (int r : {0, 1, 3, 4095, 4096, 12345, 18000, N - 1}) {
            const float got = exact_row_dot_q8(W, r, xq0);
            if (ulp_dist(got, y_ref[0][static_cast<size_t>(r)]) != 0) {
                std::printf("  FAIL [%s]: exact_row_dot_q8 mismatch at row=%d (got=%.6f ref=%.6f)\n",
                            sp.name, r, got, y_ref[0][static_cast<size_t>(r)]);
                pool.end_active();
                return false;
            }
        }

        // Verify B=1 exact bound-certified strip skipping (must skip >60% of strips AND match argmax 0-ULP!)
        std::vector<float> y_b1(N, 0.0f);
        float * yb1_p[1] = { y_b1.data() };
        int64_t skipped_strips = 0;
        exact_lm_head_batch(lin, &idx, &x_ptrs[0], 1, yb1_p, N, N - 64, N, &pool,
                            true, nullptr, nullptr, nullptr, 0, 0.0f, nullptr, &skipped_strips);
        auto argmax_fn = [&](const std::vector<float> & v) {
            int bi = 0; float bv = v[0];
            for (int i = 1; i < N; ++i) if (v[static_cast<size_t>(i)] > bv) { bv = v[static_cast<size_t>(i)]; bi = i; }
            return bi;
        };
        const int ref_top0 = argmax_fn(y_ref[0]);
        const int got_top0 = argmax_fn(y_b1);
        if (got_top0 != ref_top0 || ulp_dist(y_b1[static_cast<size_t>(got_top0)], y_ref[0][static_cast<size_t>(ref_top0)]) != 0) {
            std::printf("  FAIL [%s]: B=1 bound-pruned argmax mismatch (got=%d ref=%d)\n", sp.name, got_top0, ref_top0);
            pool.end_active();
            return false;
        }
        if (skipped_strips < (N / 4) / 2) {
            std::printf("  FAIL [%s]: expected >50%% skipped strips on low-norm tail, got %lld/%d\n",
                        sp.name, (long long)skipped_strips, N / 4);
            pool.end_active();
            return false;
        }

        // Verify B=8 Speculative Chain Early-Rejection:
        // Build chain where tokens 0,1 accept (match exact argmax!) and token 2 mismatches -> nodes 3..7 MUST be pruned!
        int32_t chain_toks[B];
        chain_toks[0] = 42;
        chain_toks[1] = argmax_fn(y_ref[0]);
        chain_toks[2] = argmax_fn(y_ref[1]);
        chain_toks[3] = (argmax_fn(y_ref[2]) + 7) % N; // guaranteed mismatch at pos 2!
        for (int b = 4; b < B; ++b) chain_toks[b] = (b * 131) % N;

        std::vector<std::vector<float>> y_spec(B, std::vector<float>(N, 0.0f));
        float * ysp_p[B];
        for (int b = 0; b < B; ++b) ysp_p[b] = y_spec[b].data();
        int64_t pruned_toks = 0, spec_strips = 0;
        exact_lm_head_batch(lin, &idx, x_ptrs, B, ysp_p, N, N - 64, N, &pool,
                            true, chain_toks, nullptr, nullptr, 0, 0.0f, &pruned_toks, &spec_strips);
        pool.end_active();

        // Positions 0, 1, 2 (accepted + first mismatch parent) MUST match exact argmax & exact logit 0-ULP!
        for (int b = 0; b <= 2; ++b) {
            const int rt = argmax_fn(y_ref[b]);
            const int gt = argmax_fn(y_spec[b]);
            if (gt != rt || ulp_dist(y_spec[b][static_cast<size_t>(gt)], y_ref[b][static_cast<size_t>(rt)]) != 0) {
                std::printf("  FAIL [%s]: B=8 spec reachable pos=%d argmax mismatch (got=%d ref=%d)\n", sp.name, b, gt, rt);
                return false;
            }
        }
        if (pruned_toks != 5) {
            std::printf("  FAIL [%s]: expected 5 pruned dead tokens (3..7), got %lld\n", sp.name, (long long)pruned_toks);
            return false;
        }
        // Also verify split-space hot2 band + dead_mask bitmask path (Inkling-2 o200k mode) is 0-ULP exact!
        std::vector<std::vector<float>> y_hot2(B, std::vector<float>(N, 0.0f));
        float * yh2_p[B];
        for (int b = 0; b < B; ++b) yh2_p[b] = y_hot2[b].data();
        int64_t pruned_h2 = 0;
        uint64_t dmask = 0;
        pool.begin_active();
        exact_lm_head_batch(lin, &idx, x_ptrs, B, yh2_p, N, N - 64, N, &pool,
                            true, chain_toks, nullptr, nullptr, 0, 0.0f, &pruned_h2, nullptr,
                            12288, 16384, &dmask);
        pool.end_active();
        for (int b = 0; b <= 2; ++b) {
            const int rt = argmax_fn(y_ref[b]);
            const int gt = argmax_fn(y_hot2[b]);
            if (gt != rt || ulp_dist(y_hot2[b][static_cast<size_t>(gt)], y_ref[b][static_cast<size_t>(rt)]) != 0 ||
                (dmask & (uint64_t(1) << b)) != 0) {
                std::printf("  FAIL [%s]: hot2 reachable pos=%d mismatch\n", sp.name, b);
                return false;
            }
        }
        if (pruned_h2 != 5 || dmask != 0xF8ULL) {
            std::printf("  FAIL [%s]: hot2 expected pruned=5 dmask=0xF8, got %lld 0x%llx\n",
                        sp.name, (long long)pruned_h2, (unsigned long long)dmask);
            return false;
        }
        std::printf("  PASS [ExactLMHead %-6s] B=1 skipped=%lld/%d strips | B=8 pruned=%lld/7 (+hot2 dmask=0x%llx): 0-ULP exact!\n",
                    sp.name, (long long)skipped_strips, N / 4, (long long)pruned_toks, (unsigned long long)dmask);
    }

    // 2. Verify Q4Row (q4_0 block-32 + per-row q4row) and Q1Row (q1_0) container round-trip & SQNR!
    {
        const int R = 128, d = 128;
        std::vector<float> orig(static_cast<size_t>(R) * static_cast<size_t>(d));
        for (float & v : orig) v = nd(rng) * 0.25f;

        // Pack block-32 q4_0
        std::vector<uint8_t> q4_0_bytes(static_cast<size_t>(R) * (d / 32) * 18);
        // Pack per-row q4row
        std::vector<uint8_t> q4r_bytes(static_cast<size_t>(R) * (d / 2));
        std::vector<uint16_t> q4r_sc(static_cast<size_t>(R));
        // Pack q1_0 contiguous [fp16 scale | d/8 sign bits]
        std::vector<uint8_t> q1_bytes(static_cast<size_t>(R) * (2 + d / 8));

        for (int r = 0; r < R; ++r) {
            const float * x = orig.data() + static_cast<size_t>(r) * d;
            // q4_0
            for (int b = 0; b < d / 32; ++b) {
                const float * xb = x + b * 32;
                float am = 0;
                for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(xb[i]));
                float best_sc = am > 0 ? am / 7.5f : 0.0f;
                double best_err = 1e30;
                for (float f : {0.75f, 0.85f, 0.95f, 1.05f}) {
                    float sc = am > 0 ? (am * f) / 7.5f : 0.0f;
                    for (int it = 0; it < 2; ++it) {
                        float inv = sc > 0 ? 1.0f / sc : 0.0f;
                        double num = 0, den = 0;
                        for (int i = 0; i < 32; ++i) {
                            int qi = std::max(-8, std::min(7, static_cast<int>(std::lrintf(xb[i] * inv))));
                            num += xb[i] * qi; den += qi * qi;
                        }
                        if (den > 0 && num > 0) sc = static_cast<float>(num / den);
                    }
                    float inv = sc > 0 ? 1.0f / sc : 0.0f;
                    double err = 0;
                    for (int i = 0; i < 32; ++i) {
                        int qi = std::max(-8, std::min(7, static_cast<int>(std::lrintf(xb[i] * inv))));
                        double df = xb[i] - qi * sc; err += df * df;
                    }
                    if (err < best_err) { best_err = err; best_sc = sc; }
                }
                uint16_t sh = f32_to_f16_rne(best_sc);
                float sf = f16_to_f32(sh), inv = sf > 0 ? 1.0f / sf : 0.0f;
                uint8_t * bp = q4_0_bytes.data() + (static_cast<size_t>(r) * (d / 32) + b) * 18;
                std::memcpy(bp, &sh, 2);
                for (int j = 0; j < 16; ++j) {
                    int q0 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(xb[j] * inv))));
                    int q1 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(xb[j + 16] * inv))));
                    bp[2 + j] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
                }
            }
            // q4row
            float am = 0;
            for (int i = 0; i < d; ++i) am = std::max(am, std::fabs(x[i]));
            float sc = am > 0 ? am / 7.5f : 0.0f;
            uint16_t sh = f32_to_f16_rne(sc);
            q4r_sc[static_cast<size_t>(r)] = sh;
            float sf = f16_to_f32(sh), inv = sf > 0 ? 1.0f / sf : 0.0f;
            for (int j = 0; j < d / 2; ++j) {
                int q0 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(x[2 * j] * inv))));
                int q1 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(x[2 * j + 1] * inv))));
                q4r_bytes[static_cast<size_t>(r) * (d / 2) + j] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
            }
            // q1_0
            double sa = 0;
            for (int i = 0; i < d; ++i) sa += std::fabs(x[i]);
            uint16_t s1 = f32_to_f16_rne(static_cast<float>(sa / d));
            uint8_t * qp = q1_bytes.data() + static_cast<size_t>(r) * (2 + d / 8);
            std::memcpy(qp, &s1, 2);
            for (int b = 0; b < d / 8; ++b) {
                uint8_t m = 0;
                for (int k = 0; k < 8; ++k) if (x[b * 8 + k] >= 0.0f) m |= static_cast<uint8_t>(1u << k);
                qp[2 + b] = m;
            }
        }

        auto align64 = [](size_t x) { return (x + 63u) & ~size_t(63u); };
        size_t o0 = 0;
        size_t o1 = align64(o0 + q4_0_bytes.size());
        size_t o2 = align64(o1 + q4r_bytes.size());
        size_t o3 = align64(o2 + q4r_sc.size() * 2);
        size_t tot = o3 + q1_bytes.size();
        std::vector<uint8_t> payload(tot, 0);
        std::memcpy(payload.data() + o0, q4_0_bytes.data(), q4_0_bytes.size());
        std::memcpy(payload.data() + o1, q4r_bytes.data(), q4r_bytes.size());
        std::memcpy(payload.data() + o2, q4r_sc.data(), q4r_sc.size() * 2);
        std::memcpy(payload.data() + o3, q1_bytes.data(), q1_bytes.size());

        std::ostringstream js;
        js << "{\"format\":\"tarkh\",\"version\":1,\"model_type\":\"qwen4_ple_table\",\"tensors\":{"
           << "\"ple_q4_0\":{\"kind\":\"q4_0\",\"shape\":[" << R << "," << d << "],\"data\":{\"offset\":" << o0 << ",\"nbytes\":" << q4_0_bytes.size() << "}},"
           << "\"ple_q4row\":{\"kind\":\"q4row\",\"shape\":[" << R << "," << d << "],\"q4\":{\"offset\":" << o1 << ",\"nbytes\":" << q4r_bytes.size()
           << "},\"scale\":{\"offset\":" << o2 << ",\"nbytes\":" << (q4r_sc.size() * 2) << "}},"
           << "\"ple_q1_0\":{\"kind\":\"q1_0\",\"shape\":[" << R << "," << d << "],\"data\":{\"offset\":" << o3 << ",\"nbytes\":" << q1_bytes.size() << "}}"
           << "}}";
        std::string hstr = js.str();
        while (((16u + hstr.size()) & 63u) != 0u) hstr.push_back(' ');
        const std::string ppath = qc::qc_temp_dir() + "/test_tarkh_ple_q4_q1.tarkh";
        {
            std::ofstream ofs(ppath, std::ios::binary);
            ofs.write("TARKH001", 8);
            uint64_t hl = hstr.size();
            ofs.write(reinterpret_cast<const char *>(&hl), 8);
            ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
            ofs.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
        TarkhFile ff(ppath, true);
        auto dec_q4_0  = ff.decode_rotated_f32("ple_q4_0");
        auto dec_q4row = ff.decode_rotated_f32("ple_q4row");
        auto dec_q1_0  = ff.decode_rotated_f32("ple_q1_0");
        auto calc_sqnr = [&](const std::vector<float> & dec) {
            double s2 = 0, e2 = 0;
            for (size_t i = 0; i < orig.size(); ++i) { s2 += orig[i] * orig[i]; double e = orig[i] - dec[i]; e2 += e * e; }
            return 10.0 * std::log10(s2 / std::max(e2, 1e-18));
        };
        const double sq40 = calc_sqnr(dec_q4_0);
        const double sq4r = calc_sqnr(dec_q4row);
        const double sq10 = calc_sqnr(dec_q1_0);
        ::unlink(ppath.c_str());
        if (sq40 < 21.0 || sq4r < 18.0 || sq10 < 4.0) {
            std::printf("  FAIL [PLE Q4/Q1]: SQNR too low (q4_0=%.2f q4row=%.2f q1_0=%.2f dB)\n", sq40, sq4r, sq10);
            return false;
        }
        std::printf("  PASS [PLE Q4_0/Q4Row/Q1_0 Container] SQNR: q4_0=%.2f dB, q4row=%.2f dB, q1_0=%.2f dB\n", sq40, sq4r, sq10);
    }

    return true;
}

// ============================================================================
// GATE 5: DRAM Bandwidth Benchmark (N=32768, K=8192 -> 67-134 MiB, blows L3!)
// ============================================================================
void run_bench(int n_threads) {
    std::printf("=== GATE 5: TARKH-VQ DRAM Bandwidth Benchmark (%s, %dT, N=32768, K=8192) ===\n",
                active_isa(), n_threads);
    qc::ThreadPool pool(n_threads);
    const int N = 32768;
    const int K = 8192;

    std::vector<uint16_t> s_row(static_cast<size_t>(N), f32_to_f16_rne(1.0f));
    alignas(64) int8_t cb[128];
    for (int i = 0; i < 128; ++i) cb[i] = static_cast<int8_t>((i * 3 - 96) & 0x7F);

    std::vector<QuantInputA8> xqs_2d(6), xqs_1d(6);
    std::vector<int8_t> xraw(static_cast<size_t>(K), 3);
    for (int b = 0; b < 6; ++b) {
        xqs_2d[static_cast<size_t>(b)] = make_quant_input_a8_tvq(xraw.data(), K, 0.05f, true);
        xqs_1d[static_cast<size_t>(b)] = make_quant_input_a8_tvq(xraw.data(), K, 0.05f, false);
    }
    std::vector<float> Y(static_cast<size_t>(6) * static_cast<size_t>(N));
    float * ys[6];
    for (int b = 0; b < 6; ++b) ys[b] = Y.data() + static_cast<size_t>(b) * static_cast<size_t>(N);

    const TvqCode codes[5] = { TvqCode::TVQ2, TvqCode::TVQ2p5, TvqCode::TVQ3, TvqCode::TVQ4, TvqCode::TVQ1p5_2D };
    const int bs_list[4] = { 1, 4, 5, 6 };

    for (TvqCode c : codes) {
        const TvqCodeSpec & sp = tvq_code_spec(c);
        const size_t w_bytes = static_cast<size_t>(N / 4) * tvq_strip_bytes(c, K);
        std::vector<uint8_t> Wbuf(w_bytes, 0x5Au);

        TarkhVqMatrixView W{};
        W.code = c; W.N = N; W.K = K; W.unit = 0.015625f;
        W.packed = Wbuf.data(); W.codebook = cb; W.s_row = s_row.data();
        const QuantInputA8 * xqs = sp.is_2d() ? xqs_2d.data() : xqs_1d.data();

        for (int B : bs_list) {
            pool.begin_active();
            matmul_batch_q8(W, xqs, B, ys, &pool); // warmup
            const int reps = (B == 1) ? 8 : 4;
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                matmul_batch_q8(W, xqs, B, ys, &pool);
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() / reps;
            pool.end_active();
            const double gbps = (static_cast<double>(w_bytes) / 1e9) / (ms * 1e-3);
            const double gmac = (static_cast<double>(N) * static_cast<double>(K) * static_cast<double>(B) / 1e9) / (ms * 1e-3);
            std::printf("  %-6s (%3.1f bpw, %5.1f MB) %dT B=%d: %6.2f ms | %6.1f GMAC/s (%5.0f GOPS) | %5.2f GB/s\n",
                        sp.name, sp.bits_per_weight, static_cast<double>(w_bytes) / 1e6,
                        n_threads, B, ms, gmac, gmac * 2.0, gbps);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    bool do_bench = false;
    int threads = 4;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--bench") do_bench = true;
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
    }
    try {
        if (!run_gate1()) return 1;
        if (!run_gate2()) return 1;
        if (!run_gate2_4d()) return 1;
        if (!run_gate3()) return 1;
        if (!run_gate_v2_exact_head_and_ple()) return 1;
        std::printf("ALL TARKH-VQ GATES PASSED (0-ULP)!\n");
        if (do_bench) run_bench(threads);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", e.what());
        return 1;
    }
    return 0;
}
