// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif
#include "adreno_vk.hpp"
#include "batch_kernels.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "bpe.hpp"
#include "tarkh_binkv.hpp"
#include "tarkh_container.hpp"
#include "gguf.hpp"
#include "inkling2.hpp"
#include "kernels.hpp"
#include "kv_store.hpp"
#include "mflash_kv.hpp"
#include "pool.hpp"
#include "tarkh_steer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qc {

namespace nanbeige_tarkh_detail {

struct TarkhLinear {
    qc::tarkh::StorageKind kind = qc::tarkh::StorageKind::Unknown;
    qc::tarkh::PackedMatrixView packed{};
    qc::tarkh::Plain8MatrixView plain8{};
    qc::tarkh::Int8RowView int8row{};
    qc::tarkh::PackedRowView packedrow{};
    qc::tarkh::TarkhVqMatrixView tvq{};
    qc::tarkh::HbcqMatrixView hbcq{};
    std::vector<float> exact_f32;
    std::vector<int8_t> exact_i8;
    std::vector<float> exact_i8_scale;
    int N = 0;
    int K = 0;
    int rot_in = 1;
    const uint32_t * sign_in_bits = nullptr;
    const void * perm_in_ptr = nullptr;
    bool perm_in_is_u16 = false;
    qc::AdrenoVk * vk_prefill = nullptr;

    bool valid() const { return kind != qc::tarkh::StorageKind::Unknown; }
    void advise_cold_evict(size_t min_bytes = 32ULL << 20) const {
        qc::tarkh::advise_cold_evict_linear(*this, min_bytes);
    }
    bool can_vk_prefill(int B) const {
        if (!vk_prefill || !vk_prefill->tarkh_ready() || N < 512) return false;
        if (static_cast<size_t>(N) * static_cast<size_t>(K) < 1048576u) return false;
        if (kind == qc::tarkh::StorageKind::Plain8) {
            return B >= 48 && plain8.rot_out <= 1 && (K & 31) == 0 && plain8.u8 != nullptr && plain8.s_row != nullptr;
        }
        if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            const int kb = hbcq.uniform_k();
            return B >= 32 && !hbcq.is_mixed() && kb >= 1 && kb <= 4 && hbcq.group_size == 128 &&
                   hbcq.rot_out <= 1 && (K & 127) == 0 && hbcq.data != nullptr;
        }
        if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            if (!vk_prefill->tarkh_tvq_active() || B < 32 || (N & 3) != 0) return false;
            if (!tvq.packed || !tvq.codebook || !tvq.s_row || tvq.code == qc::tarkh::TvqCode::Unknown) return false;
            if (tvq.rot_out > 64 || (tvq.rot_out > 1 && (N % std::max(64, tvq.rot_out)) != 0)) return false;
            const int kb = (tvq.code == qc::tarkh::TvqCode::TVQ4) ? 32 : 64;
            return (K % kb) == 0;
        }
        return false;
    }

    bool try_vk_prefill_q8(const qc::tarkh::QuantInputA8 * xqs, int B, float * const * ys,
                           ThreadPool * pool = nullptr) const {
        if (!can_vk_prefill(B) || !xqs || !ys) return false;
        const int8_t * stack_xq[256];
        float stack_sx[256];
        std::vector<const int8_t *> heap_xq;
        std::vector<float> heap_sx;
        const int8_t ** xqp = stack_xq;
        float * sxp = stack_sx;
        if (B > 256) {
            heap_xq.resize(static_cast<size_t>(B));
            heap_sx.resize(static_cast<size_t>(B));
            xqp = heap_xq.data();
            sxp = heap_sx.data();
        }
        for (int b = 0; b < B; ++b) {
            xqp[b] = xqs[b].q.data();
            sxp[b] = xqs[b].scale;
        }
        if (kind == qc::tarkh::StorageKind::Plain8 && vk_prefill->tarkh_dp4a_active()) {
            return vk_prefill->gemm_tarkh_plain8_a8_hybrid(
                plain8.u8, plain8.s_row,
                static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                xqp, sxp, static_cast<uint32_t>(B), ys, pool,
                [&](int r0, int r1) {
                    qc::tarkh::matmul_batch_q8(plain8, xqs, B, ys, pool, r0, r1);
                });
        }
        if (kind == qc::tarkh::StorageKind::TarkhBCQ && vk_prefill->tarkh_a8_ready()) {
            const uint32_t kb = static_cast<uint32_t>(hbcq.uniform_k());
            return vk_prefill->gemm_tarkh_hbcq_a8_hybrid(
                hbcq.data, kb,
                static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                xqp, sxp, static_cast<uint32_t>(B), ys, pool,
                [&](int r0, int r1) {
                    qc::tarkh::matmul_batch_q8(hbcq, xqs, B, ys, pool, r0, r1);
                });
        }
        if (kind == qc::tarkh::StorageKind::TarkhVQ && vk_prefill->tarkh_tvq_active()) {
            return vk_prefill->gemm_tarkh_tvq_a8_split_n(
                tvq, xqp, sxp, static_cast<uint32_t>(B), ys, pool,
                [&](int r0, int r1) {
                    qc::tarkh::matmul_batch_q8(tvq, xqs, B, ys, pool, r0, r1);
                });
        }
        return false;
    }

    bool try_vk_prefill(const float * const * xs, int B, float * const * ys,
                        ThreadPool * pool = nullptr) const {
        if (!can_vk_prefill(B) || !xs || !ys) return false;
        if (kind == qc::tarkh::StorageKind::Plain8) {
            if (plain8.rot_in <= 1 && !plain8.sign_in_bits) {
                return vk_prefill->gemm_tarkh_plain8(
                    plain8.u8, plain8.s_row,
                    static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                    xs, static_cast<uint32_t>(B), ys, pool);
            }
            thread_local std::vector<float> tl_xrot;
            const size_t need = static_cast<size_t>(B) * static_cast<size_t>(K);
            if (tl_xrot.size() < need) tl_xrot.resize(need);
            for (int b = 0; b < B; ++b) {
                qc::tarkh::rotate_in_f32(xs[b], tl_xrot.data() + static_cast<size_t>(b) * static_cast<size_t>(K),
                                         K, plain8.rot_in, plain8.sign_in_bits);
            }
            return vk_prefill->gemm_tarkh_plain8(
                plain8.u8, plain8.s_row,
                static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                tl_xrot.data(), static_cast<uint32_t>(B), ys, pool);
        }
        if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            const uint32_t kb = static_cast<uint32_t>(hbcq.uniform_k());
            if (hbcq.rot_in <= 1 && !hbcq.sign_in_bits && !hbcq.perm_ptr) {
                return vk_prefill->gemm_tarkh_hbcq(
                    hbcq.data, kb,
                    static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                    xs, static_cast<uint32_t>(B), ys, pool);
            }
            thread_local std::vector<float> tl_xrot;
            const size_t need = static_cast<size_t>(B) * static_cast<size_t>(K);
            if (tl_xrot.size() < need) tl_xrot.resize(need);
            for (int b = 0; b < B; ++b) {
                qc::tarkh::prepare_x_rot_f32(
                    xs[b], tl_xrot.data() + static_cast<size_t>(b) * static_cast<size_t>(K),
                    K, hbcq.rot_in, hbcq.sign_in_bits, hbcq.perm_ptr, hbcq.perm_is_u16);
            }
            return vk_prefill->gemm_tarkh_hbcq(
                hbcq.data, kb,
                static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                tl_xrot.data(), static_cast<uint32_t>(B), ys, pool);
        }
        return false;
    }
    bool uses_a8() const {
        return kind == qc::tarkh::StorageKind::Packed ||
               kind == qc::tarkh::StorageKind::Plain8 ||
               kind == qc::tarkh::StorageKind::TarkhVQ ||
               kind == qc::tarkh::StorageKind::TarkhBCQ;
    }
    bool needs_tvq2d() const {
        return kind == qc::tarkh::StorageKind::TarkhVQ && tvq.is_2d();
    }
    bool needs_hbcq() const {
        return kind == qc::tarkh::StorageKind::TarkhBCQ;
    }
    bool shares_input_rot(const TarkhLinear & other) const {
        return uses_a8() && other.uses_a8() &&
               K == other.K && rot_in == other.rot_in &&
               sign_in_bits == other.sign_in_bits && perm_in_ptr == other.perm_in_ptr;
    }

    void reset() {
        kind = qc::tarkh::StorageKind::Unknown;
        packed = {};
        plain8 = {};
        int8row = {};
        packedrow = {};
        tvq = {};
        hbcq = {};
        exact_f32.clear();
        exact_i8.clear();
        exact_i8_scale.clear();
        N = 0;
        K = 0;
        rot_in = 1;
        sign_in_bits = nullptr;
        perm_in_ptr = nullptr;
        perm_in_is_u16 = false;
        vk_prefill = nullptr;
    }

    void bind(const qc::tarkh::TarkhFile & file, const std::string & name,
              int expect_N = -1, int expect_K = -1, bool allow_exact_i8 = true) {
        const qc::tarkh::TensorRecord & rec = file.tensor(name);
        if (rec.shape.size() == 2) {
            N = static_cast<int>(rec.shape[0]);
            K = static_cast<int>(rec.shape[1]);
        } else if (rec.shape.size() == 1 && expect_N == 1) {
            N = 1;
            K = static_cast<int>(rec.shape[0]);
        } else {
            throw std::runtime_error("Nanbeige TARKH: expected 2D matrix for '" + name + "'");
        }
        kind = rec.kind;
        if (expect_N >= 0 && N != expect_N) {
            throw std::runtime_error("Nanbeige TARKH: shape[0] mismatch for '" + name +
                                     "' (got " + std::to_string(N) + ", expected " + std::to_string(expect_N) + ")");
        }
        if (expect_K >= 0 && K != expect_K) {
            throw std::runtime_error("Nanbeige TARKH: shape[1] mismatch for '" + name +
                                     "' (got " + std::to_string(K) + ", expected " + std::to_string(expect_K) + ")");
        }
        rot_in = rec.rot_in;
        sign_in_bits = rec.sign_in_bits;
        perm_in_ptr = rec.perm_in_ptr;
        perm_in_is_u16 = rec.perm_in_is_u16;
        exact_f32.clear();
        exact_i8.clear();
        exact_i8_scale.clear();
        if (kind == qc::tarkh::StorageKind::Packed) {
            packed = rec.as_packed();
        } else if (kind == qc::tarkh::StorageKind::Plain8) {
            plain8 = rec.as_plain8();
        } else if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            tvq = rec.as_tvq();
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            hbcq = rec.as_hbcq();
        } else if (kind == qc::tarkh::StorageKind::Int8Row) {
            int8row = rec.as_int8row();
        } else if (kind == qc::tarkh::StorageKind::PackedRow) {
            packedrow = rec.as_packedrow();
        } else if (kind == qc::tarkh::StorageKind::Exact) {
            exact_f32 = file.decode_rotated_f32(name);
            if (allow_exact_i8 && N >= 16 && N <= 1024 && K >= 512 && (K % 16 == 0) && K <= 8192) {
                exact_i8.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
                exact_i8_scale.resize(static_cast<size_t>(N));
                for (int r = 0; r < N; ++r) {
                    const float * w = exact_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                    float amax = 0.0f;
                    for (int c = 0; c < K; ++c) {
                        const float av = std::fabs(w[c]);
                        if (av > amax) amax = av;
                    }
                    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    exact_i8_scale[static_cast<size_t>(r)] = sc;
                    int8_t * dst = exact_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                    for (int c = 0; c < K; ++c) {
                        int q = static_cast<int>(std::lrintf(w[c] * inv));
                        if (q > 127) q = 127;
                        else if (q < -127) q = -127;
                        dst[c] = static_cast<int8_t>(q);
                    }
                }
                exact_f32.clear();
                exact_f32.shrink_to_fit();
            }
        } else {
            throw std::runtime_error("Nanbeige TARKH: unsupported storage kind for '" + name + "'");
        }
    }

    void matvec_preq(const qc::tarkh::QuantInputA8 & xq, const float * x_raw, float * y,
                     ThreadPool * pool) const {
        if (kind == qc::tarkh::StorageKind::Packed) {
            qc::tarkh::matvec_q8(packed, xq, y, pool);
        } else if (kind == qc::tarkh::StorageKind::Plain8) {
            qc::tarkh::matvec_q8(plain8, xq, y, pool);
        } else if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            qc::tarkh::matvec_q8(tvq, xq, y, pool);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            qc::tarkh::matvec_q8(hbcq, xq, y, pool);
        } else if (kind == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::matvec(int8row, x_raw, y, pool);
        } else if (kind == qc::tarkh::StorageKind::PackedRow) {
            qc::tarkh::matvec(packedrow, x_raw, y, pool);
        } else {
            matvec_exact(x_raw, y, pool);
        }
    }

    void matvec_f32(const float * x, float * y, ThreadPool * pool) const {
        if (kind == qc::tarkh::StorageKind::Packed) {
            qc::tarkh::matvec(packed, x, y, pool);
        } else if (kind == qc::tarkh::StorageKind::Plain8) {
            qc::tarkh::matvec(plain8, x, y, pool);
        } else if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            qc::tarkh::matvec(tvq, x, y, pool);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            qc::tarkh::matvec(hbcq, x, y, pool);
        } else if (kind == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::matvec(int8row, x, y, pool);
        } else if (kind == qc::tarkh::StorageKind::PackedRow) {
            qc::tarkh::matvec(packedrow, x, y, pool);
        } else {
            matvec_exact(x, y, pool);
        }
    }

    void matmul_batch_preq(const qc::tarkh::QuantInputA8 * xqs, const float * const * xs_raw, int B,
                           float * const * ys, ThreadPool * pool) const {
        if (B >= 32 && vk_prefill) {
            if (vk_prefill->tarkh_a8_ready() || vk_prefill->tarkh_tvq_active()) {
                if (try_vk_prefill_q8(xqs, B, ys, pool)) return;
            } else if (try_vk_prefill(xs_raw, B, ys, pool)) {
                return;
            }
        }
        if (kind == qc::tarkh::StorageKind::Packed) {
            qc::tarkh::matmul_batch_q8(packed, xqs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::Plain8) {
            qc::tarkh::matmul_batch_q8(plain8, xqs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            qc::tarkh::matmul_batch_q8(tvq, xqs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            qc::tarkh::matmul_batch_q8(hbcq, xqs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::matmul_batch(int8row, xs_raw, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::PackedRow) {
            qc::tarkh::matmul_batch(packedrow, xs_raw, B, ys, pool);
        } else {
            matmul_batch_exact(xs_raw, B, ys, pool);
        }
    }

    void matmul_batch_f32(const float * const * xs, int B, float * const * ys,
                          ThreadPool * pool) const {
        if (B >= 16 && try_vk_prefill(xs, B, ys, pool)) return;
        if (kind == qc::tarkh::StorageKind::Packed) {
            qc::tarkh::matmul_batch(packed, xs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::Plain8) {
            qc::tarkh::matmul_batch(plain8, xs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            qc::tarkh::matmul_batch(tvq, xs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            qc::tarkh::matmul_batch(hbcq, xs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::matmul_batch(int8row, xs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::PackedRow) {
            qc::tarkh::matmul_batch(packedrow, xs, B, ys, pool);
        } else {
            matmul_batch_exact(xs, B, ys, pool);
        }
    }

private:
    static inline float quantize_row_i8(const float * x, int K, int8_t * q) {
        float amax = 0.0f;
        for (int c = 0; c < K; ++c) {
            const float av = std::fabs(x[c]);
            if (av > amax) amax = av;
        }
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int c = 0; c < K; ++c) {
            int v = static_cast<int>(std::lrintf(x[c] * inv));
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            q[c] = static_cast<int8_t>(v);
        }
        return sc;
    }

    void matvec_exact(const float * x, float * y, ThreadPool * pool) const {
        if (!exact_i8.empty()) {
            alignas(64) int8_t xq[8192];
            const float xsc = quantize_row_i8(x, K, xq);
            auto work = [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const int8_t * w = exact_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
                    int c = 0;
                    for (; c + 31 < K; c += 32) {
                        acc0 = vdotq_s32(acc0, vld1q_s8(w + c),      vld1q_s8(xq + c));
                        acc1 = vdotq_s32(acc1, vld1q_s8(w + c + 16), vld1q_s8(xq + c + 16));
                    }
                    for (; c < K; c += 16) acc0 = vdotq_s32(acc0, vld1q_s8(w + c), vld1q_s8(xq + c));
                    const int32_t s = vaddvq_s32(vaddq_s32(acc0, acc1));
#else
                    int32_t s = 0;
                    for (int c = 0; c < K; ++c) s += static_cast<int32_t>(w[c]) * static_cast<int32_t>(xq[c]);
#endif
                    y[r] = static_cast<float>(s) * (exact_i8_scale[static_cast<size_t>(r)] * xsc);
                }
            };
            if (pool && pool->n_threads() > 1 && N >= 16 && static_cast<int64_t>(N) * K >= 16384) {
                pool->parallel_steal(N, std::max(4, N / (pool->n_threads() * 4)), work);
            } else {
                work(0, N);
            }
            return;
        }
        auto work = [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float * w = exact_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                y[r] = dot_f32_1r(K, w, x);
            }
        };
        if (pool && pool->n_threads() > 1 && N >= 32 && static_cast<int64_t>(N) * K >= 16384) {
            pool->parallel_steal(N, std::max(8, N / (pool->n_threads() * 4)), work);
        } else {
            work(0, N);
        }
    }

    void matmul_batch_exact(const float * const * xs, int B, float * const * ys,
                            ThreadPool * pool) const {
        if (!exact_i8.empty() && B > 0) {
            std::vector<int8_t> xq_all(static_cast<size_t>(B) * static_cast<size_t>(K));
            std::vector<float> xsc_all(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                xsc_all[static_cast<size_t>(b)] = quantize_row_i8(xs[b], K, xq_all.data() + static_cast<size_t>(b) * static_cast<size_t>(K));
            }
            auto work = [&](int r0, int r1) {
                for (int b0 = 0; b0 < B; b0 += 8) {
                    const int nb = std::min(8, B - b0);
                    const int8_t * xp[8];
                    float xsc[8];
                    for (int b = 0; b < nb; ++b) {
                        xp[b] = xq_all.data() + static_cast<size_t>(b0 + b) * static_cast<size_t>(K);
                        xsc[b] = xsc_all[static_cast<size_t>(b0 + b)];
                    }
                    for (int r = r0; r < r1; ++r) {
                        const int8_t * w = exact_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                        const float wsc = exact_i8_scale[static_cast<size_t>(r)];
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                        int32x4_t acc[8];
                        for (int b = 0; b < nb; ++b) acc[b] = vdupq_n_s32(0);
                        for (int c = 0; c < K; c += 16) {
                            const int8x16_t vw = vld1q_s8(w + c);
                            for (int b = 0; b < nb; ++b) {
                                acc[b] = vdotq_s32(acc[b], vw, vld1q_s8(xp[b] + c));
                            }
                        }
                        for (int b = 0; b < nb; ++b) {
                            ys[b0 + b][r] = static_cast<float>(vaddvq_s32(acc[b])) * (wsc * xsc[b]);
                        }
#else
                        int32_t acc[8] = {};
                        for (int c = 0; c < K; ++c) {
                            const int32_t wv = static_cast<int32_t>(w[c]);
                            for (int b = 0; b < nb; ++b) acc[b] += wv * static_cast<int32_t>(xp[b][c]);
                        }
                        for (int b = 0; b < nb; ++b) {
                            ys[b0 + b][r] = static_cast<float>(acc[b]) * (wsc * xsc[b]);
                        }
#endif
                    }
                }
            };
            if (pool && pool->n_threads() > 1 && N >= 16 && static_cast<int64_t>(N) * K * B >= 16384) {
                pool->parallel_steal(N, std::max(4, N / (pool->n_threads() * 4)), work);
            } else {
                work(0, N);
            }
            return;
        }
        auto work = [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float * w = exact_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                for (int b = 0; b < B; ++b) {
                    ys[b][r] = dot_f32_1r(K, w, xs[b]);
                }
            }
        };
        if (pool && pool->n_threads() > 1 && N >= 32 && static_cast<int64_t>(N) * K * B >= 16384) {
            pool->parallel_steal(N, std::max(8, N / (pool->n_threads() * 4)), work);
        } else {
            work(0, N);
        }
    }
};

// Zero-copy mmap table view for embed_tokens (0 MB heap copy).
struct TarkhTable {
    qc::tarkh::StorageKind kind = qc::tarkh::StorageKind::Unknown;
    int rows = 0;
    int dim = 0;
    qc::tarkh::Int8RowView i8{};
    qc::tarkh::PackedRowView pr{};
    qc::tarkh::TarkhVqMatrixView tvq{};
    qc::tarkh::HbcqMatrixView hbcq{};
    qc::tarkh::ExactDtype exact_dt = qc::tarkh::ExactDtype::Unknown;
    const uint8_t * exact_data = nullptr;
    size_t exact_row_bytes = 0;
    const uint8_t * raw_ptr = nullptr;
    size_t raw_bytes = 0;

    bool valid() const { return kind != qc::tarkh::StorageKind::Unknown && rows > 0 && dim > 0; }
    void reset() { *this = TarkhTable{}; }

    void bind(const qc::tarkh::TarkhFile & file, const std::string & name) {
        const qc::tarkh::TensorRecord & rec = file.tensor(name);
        if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0) {
            throw std::runtime_error("Nanbeige TARKH: expected 2D table for '" + name + "'");
        }
        kind = rec.kind;
        rows = static_cast<int>(rec.shape[0]);
        dim  = static_cast<int>(rec.shape[1]);
        if (kind == qc::tarkh::StorageKind::Int8Row) {
            i8 = rec.as_int8row();
            raw_ptr = i8.u8;
            raw_bytes = static_cast<size_t>(rows) * static_cast<size_t>(dim);
        } else if (kind == qc::tarkh::StorageKind::PackedRow) {
            pr = rec.as_packedrow();
            raw_ptr = reinterpret_cast<const uint8_t *>(pr.streams);
            raw_bytes = static_cast<size_t>(rows) * static_cast<size_t>(pr.row_stride_words) * 4u;
        } else if (kind == qc::tarkh::StorageKind::TarkhVQ && rec.rot_out <= 1) {
            tvq = rec.as_tvq();
            raw_ptr = tvq.packed;
            raw_bytes = static_cast<size_t>(rows / 4) * qc::tarkh::tvq_strip_bytes(tvq.code, dim);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ && rec.rot_out <= 1) {
            hbcq = rec.as_hbcq();
            raw_ptr = hbcq.data;
            raw_bytes = hbcq.total_bytes();
        } else if (kind == qc::tarkh::StorageKind::Exact) {
            exact_dt = rec.dtype;
            exact_data = rec.exact_data;
            exact_row_bytes = static_cast<size_t>(dim) * qc::tarkh::exact_dtype_item_size(exact_dt);
            raw_ptr = exact_data;
            raw_bytes = static_cast<size_t>(rows) * exact_row_bytes;
        } else {
            throw std::runtime_error("Nanbeige TARKH: unsupported table storage kind for '" + name + "'");
        }
    }

    void madvise_random(size_t min_bytes = 64ULL << 20) const {
        if (!raw_ptr || raw_bytes < min_bytes) return;
        const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        if (ps == 0) return;
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(raw_ptr) & ~(ps - 1);
        const uintptr_t a1 = (reinterpret_cast<uintptr_t>(raw_ptr) + raw_bytes) & ~(ps - 1);
        if (a1 > a0) {
            ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_RANDOM);
        }
    }

    void decode_row(int row, float * dst) const {
        if (row < 0 || row >= rows) {
            std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(float));
            return;
        }
        if (kind == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::decode_int8row_f32(i8, row, dst);
        } else if (kind == qc::tarkh::StorageKind::PackedRow) {
            qc::tarkh::decode_packedrow_f32(pr, row, dst);
        } else if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            qc::tarkh::decode_tvq_row_orig_f32(tvq, row, dst);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            qc::tarkh::decode_hbcq_row_orig_f32(hbcq, row, dst);
        } else {
            qc::tarkh::exact_to_f32(exact_dt, exact_data + static_cast<size_t>(row) * exact_row_bytes,
                                   static_cast<size_t>(dim), dst);
        }
    }
};

inline std::string read_text_file(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Nanbeige TARKH: failed to read file: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

inline std::string dir_of_path(const std::string & path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return path;
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? std::string(".") : path.substr(0, pos);
}

inline bool file_exists(const std::string & path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline void load_hf_tokenizer_json_str(std::string_view text, BpeTokenizer & tok,
                                       const std::string & pre_type = "nanbeige") {
    const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(text).parse();
    const qc::tarkh::JsonValue * jmodel = root.find("model");
    if (!jmodel || !jmodel->is_object()) {
        throw std::runtime_error("Nanbeige TARKH tokenizer.json: missing model");
    }
    const qc::tarkh::JsonValue * jvocab = jmodel->find("vocab");
    if (!jvocab || !jvocab->is_object()) {
        throw std::runtime_error("Nanbeige TARKH tokenizer.json: missing model.vocab");
    }

    int max_id = -1;
    for (const auto & kv : jvocab->obj) {
        if (kv.second.is_int() && static_cast<int>(kv.second.ival) > max_id) {
            max_id = static_cast<int>(kv.second.ival);
        }
    }
    const qc::tarkh::JsonValue * jadded = root.find("added_tokens");
    if (jadded && jadded->is_array()) {
        for (const auto & item : jadded->arr) {
            const qc::tarkh::JsonValue * jid = item.find("id");
            if (jid && jid->is_int() && static_cast<int>(jid->ival) > max_id) {
                max_id = static_cast<int>(jid->ival);
            }
        }
    }
    if (max_id < 0) throw std::runtime_error("Nanbeige TARKH tokenizer.json: empty vocab");

    std::vector<std::string> tokens(static_cast<size_t>(max_id + 1));
    for (const auto & kv : jvocab->obj) {
        if (kv.second.is_int() && kv.second.ival >= 0) {
            tokens[static_cast<size_t>(kv.second.ival)] = kv.first;
        }
    }
    std::vector<int32_t> special_ids;
    if (jadded && jadded->is_array()) {
        for (const auto & item : jadded->arr) {
            const qc::tarkh::JsonValue * jid = item.find("id");
            const qc::tarkh::JsonValue * jcnt = item.find("content");
            if (jid && jid->is_int() && jid->ival >= 0 && jcnt && jcnt->is_string()) {
                tokens[static_cast<size_t>(jid->ival)] = jcnt->sval;
                special_ids.push_back(static_cast<int32_t>(jid->ival));
            }
        }
    }

    std::vector<std::string> merges;
    if (const qc::tarkh::JsonValue * jmerges = jmodel->find("merges"); jmerges && jmerges->is_array()) {
        merges.reserve(jmerges->arr.size());
        for (const auto & m : jmerges->arr) {
            if (m.is_string()) {
                merges.push_back(m.sval);
            } else if (m.is_array() && m.arr.size() == 2 && m.arr[0].is_string() && m.arr[1].is_string()) {
                merges.push_back(m.arr[0].sval + " " + m.arr[1].sval);
            }
        }
    }
    tok.load_from_memory(tokens, merges, pre_type, special_ids);
}

inline void load_hf_tokenizer_json(const std::string & tok_path, BpeTokenizer & tok,
                                   const std::string & pre_type = "nanbeige") {
    load_hf_tokenizer_json_str(read_text_file(tok_path), tok, pre_type);
}

} // namespace nanbeige_tarkh_detail

struct NanbeigeConfig {
    int n_vocab = 166144;
    int n_embd = 3072;
    int n_ff = 10752;
    int n_layer_phys = 22;
    int num_loops = 2;
    int n_layer = 44; // logical layers = n_layer_phys * num_loops
    bool skip_loop_final_norm = false;
    int n_head = 48;
    int n_head_kv = 8;
    int head_dim = 128;
    int n_rot = 128;
    float rope_theta = 120000000.0f;
    float rms_eps = 1e-5f;
    int max_ctx = 4096;
};

struct NanbeigeProfile {
    double attn_proj_ms = 0.0;
    double attn_kv_ms = 0.0;
    double ffn_ms = 0.0;
    double lm_head_ms = 0.0;
    double norm_ms = 0.0;
    int steps = 0;

    void reset() {
        attn_proj_ms = attn_kv_ms = ffn_ms = lm_head_ms = norm_ms = 0.0;
        steps = 0;
    }
};

// ============================================================================
// Tarkh QuantaCore Native Nanbeige4.3-3B Looped Transformer Engine (GGUF & TARKH v1)
// Exact NanbeigeForCausalLM execution:
//   - Physical weight sharing across `num_loops` (e.g. 22 physical -> 44 logical!)
//   - Independent Q8_0 / K8V4 / PagedKvStore KV caches per virtual layer (0..43)
//   - Inter-loop RMSNorm (`model.norm` / `output_norm`) when `skip_loop_final_norm == false`
//   - Exact RoPE (theta=120M, double-prec trig; split-half for TARKH, interleaved for GGUF)
//   - Native zero-copy mmap TARKH v1 (`t2..t6`, `plain8`, `int8row`, `packedrow`, `exact`)
//   - Fused QKV + Fused Gate/Up + 6x GQA Online FlashAttention
//   - Contiguous 4-row TileQ4_K_4r & TileQ4_0_4r packing for GGUF (0 extra RAM!)
//   - Optional Loop-0 Early-Exit Self-Speculative Drafting + Loop-1 Batched Verify & DFlash2 taps
// ============================================================================
class NanbeigeEngine {
public:
    NanbeigeEngine(const GgufFile & gguf, ThreadPool & pool, const EngineOptions & opts = {})
        : gguf_(&gguf), pool_(&pool), opts_(opts) {
        qc::read_host_meminfo_mib(mem_total_at_load_mib_, mem_avail_at_load_mib_);
        load_config();
        load_tensors();
        init_rope();
        init_kv_and_scratch();
        if (opts_.pack_dense) pack_weights();
    }

    NanbeigeEngine(const std::string & tarkh_path, ThreadPool & pool,
                   const EngineOptions & opts = {}, bool verify_hashes = false) {
        load_tarkh(tarkh_path, opts, &pool, verify_hashes);
    }

    ~NanbeigeEngine() {
        if (use_mflash_kv_) kv_mflash_.print_summary(/*force=*/false);
    }

    void load_tarkh(const std::string & model_path, const EngineOptions & opts,
                   ThreadPool * external_pool = nullptr, bool verify_hashes = false,
                   int n_threads = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        if (use_mflash_kv_) kv_mflash_.print_summary(/*force=*/false);
        use_mflash_kv_ = false;
        mflash_decode_steps_ = 0;
        gguf_ = nullptr;
        tarkh_mode_ = true;
        opts_ = opts;
        cfg_ = {};
        prof_ = {};
        pos_ = 0;
        batch_start_pos_ = 0;
        tok_embd_ = nullptr;
        output_norm_ = nullptr;
        output_ = nullptr;
        output_norm_f32_.clear();
        phys_layers_.clear();
        packed_q4k_.clear();
        packed_q40_.clear();
        packed_q6k_.clear();
        kv_caches_.clear();
        use_paged_kv_ = false;
        kv_cap_ = 0;
        ba_.cap_B = 0;
        codec_enabled_ = false;
        codec_active_.clear();
        codec_active_groups_.clear();
        codec_out_packed_.clear();
        codec_out_ids_.clear();
        codec_active_n_ = 0;
        codec_hot16_n_ = 0;
        codec_hot_n_ = 0;
        tarkh_tok_loaded_ = false;
        tarkh_embed_.reset();
        tarkh_lm_head_.reset();
        tarkh_logits_pad_.clear();
        tarkh_drafter_embd_q4_.clear();
        tarkh_drafter_out_q4_.clear();
        tarkh_drafter_embd_info_ = {};
        tarkh_drafter_out_info_ = {};

        if (external_pool != nullptr) {
            owned_pool_.reset();
            pool_ = external_pool;
        } else {
            owned_pool_ = std::make_unique<ThreadPool>(n_threads);
            pool_ = owned_pool_.get();
        }

        tarkh_file_.open(model_path, verify_hashes);
        qc::read_host_meminfo_mib(mem_total_at_load_mib_, mem_avail_at_load_mib_);
        const std::string dir = nanbeige_tarkh_detail::dir_of_path(model_path);
        model_dir_ = dir;
        load_tarkh_config(dir);

        const std::string tok_path = dir + "/tokenizer.json";
        if (tarkh_file_.has_embedded_file("tokenizer.json")) {
            nanbeige_tarkh_detail::load_hf_tokenizer_json_str(tarkh_file_.embedded_file("tokenizer.json"), tarkh_tok_, "nanbeige");
            tarkh_tok_loaded_ = true;
        } else if (nanbeige_tarkh_detail::file_exists(tok_path)) {
            nanbeige_tarkh_detail::load_hf_tokenizer_json(tok_path, tarkh_tok_, "nanbeige");
            tarkh_tok_loaded_ = true;
        }

        init_vk_tarkh_prefill();
        load_tarkh_weights();
        init_rope();
        init_kv_and_scratch();
        tarkh_file_.start_budget_preload(192ULL << 20, "nanbeige");

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const std::string cmode_s = compute_mode_summary();
        std::fprintf(stderr,
            "[tarkh-nanbeige] loaded %s (%dx%d=%dL, H=%d, FF=%d, Q=%d/%d D=%d, skip_loop_norm=%d, V=%d, %.1f MiB, %d threads, verify=%s, compute=%s) in %.1f ms\n",
            tarkh_file_.path().c_str(), cfg_.n_layer_phys, cfg_.num_loops, cfg_.n_layer,
            cfg_.n_embd, cfg_.n_ff, cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim,
            cfg_.skip_loop_final_norm ? 1 : 0, cfg_.n_vocab,
            tarkh_file_.file_size() / (1024.0 * 1024.0), pool_->n_threads(),
            verify_hashes ? "sha256" : "off", cmode_s.c_str(), ms);
    }

    bool vk_prefill_active() const { return vk_tarkh_active_; }
    bool vk_prefill_fp16() const { return vk_tarkh_active_ && vk_.tarkh_fp16_active(); }
    std::string active_compute_mode_name() const { return vk_tarkh_active_ ? "hybrid" : "cpu"; }
    std::string gpu_device_name() const { return vk_gpu_name_.empty() ? "none" : vk_gpu_name_; }
    std::string compute_mode_summary() const {
        if (vk_tarkh_active_) {
            const char * kind = vk_.tarkh_tvq_active()
                ? "DP4A+TVQ+SplitN"
                : (vk_.tarkh_dp4a_active()
                    ? "DP4A+SplitN"
                    : (vk_.tarkh_a8_ready() ? "A8-FP32+SplitN" : (vk_.tarkh_fp16_active() ? "FP16" : "FP32")));
            return std::string("hybrid(Vulkan ") + kind + ": " + vk_.device_name() + ")";
        }
        return "cpu";
    }

    void load_tarkh(const std::string & model_path, int max_ctx = 4096,
                   int n_threads = 0, bool verify_hashes = false) {
        EngineOptions opts;
        opts.max_ctx = max_ctx;
        load_tarkh(model_path, opts, nullptr, verify_hashes, n_threads);
    }

    struct TarkhKvProbe {
        int n_layer_phys = 22;
        int num_loops = 2;
        int n_layer = 44;         // virtual layers = n_layer_phys * num_loops
        int n_full = 44;          // all virtual layers are full attention
        int n_head_kv = 8;
        int head_dim = 128;
        int model_max_ctx = 131072;
        uint64_t file_bytes = 0;
        uint64_t active_weights_bytes = 0;
    };

    static TarkhKvProbe probe_tarkh_kv_metadata(const std::string & tarkh_path) {
        TarkhKvProbe out;
        auto parse_cfg_text = [&](std::string_view text) {
            const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(text).parse();
            const qc::tarkh::JsonValue * jtc = root.find("text_config");
            const qc::tarkh::JsonValue & tc = (jtc && jtc->is_object()) ? *jtc : root;
            auto get_i = [&](const char * k, int def) -> int {
                if (const auto * v = tc.find(k); v && v->is_int()) return static_cast<int>(v->ival);
                if (const auto * v = root.find(k); v && v->is_int()) return static_cast<int>(v->ival);
                return def;
            };
            out.n_layer_phys = get_i("num_hidden_layers", 22);
            int n_loops = std::max(1, get_i("num_loops", 1));
            if (const auto * jlw = tc.find("loop_loss_weights"); jlw && jlw->is_array() && !jlw->arr.empty()) {
                n_loops = static_cast<int>(jlw->arr.size()) + 1;
            }
            out.num_loops = n_loops;
            out.n_layer = out.n_layer_phys * out.num_loops;
            out.n_full = out.n_layer;
            const int nh = get_i("num_attention_heads", 48);
            const int hsz = get_i("hidden_size", 3072);
            out.n_head_kv = get_i("num_key_value_heads", 8);
            out.head_dim = get_i("head_dim", hsz / std::max(1, nh));
            out.model_max_ctx = std::clamp(get_i("max_position_embeddings", 524288), 4096, 524288);
        };
        bool got_cfg = false;
        try {
            qc::tarkh::TarkhFile hdr;
            hdr.open(tarkh_path, /*verify_hashes=*/false);
            if (hdr.has_embedded_file("config.json")) {
                parse_cfg_text(hdr.embedded_file("config.json"));
                got_cfg = true;
            }
            out.file_bytes = static_cast<uint64_t>(hdr.file_size());
            uint64_t lazy_bytes = 0;
            for (const auto & kv : hdr.tensors()) {
                const auto & rec = kv.second;
                if (rec.role == "table" || rec.role == "embedding") {
                    for (const auto & p : rec.parts) lazy_bytes += p.second.nbytes;
                }
            }
            out.active_weights_bytes = (out.file_bytes > lazy_bytes) ? (out.file_bytes - lazy_bytes) : out.file_bytes;
        } catch (...) {
            struct stat st{};
            if (::stat(tarkh_path.c_str(), &st) == 0) {
                out.file_bytes = static_cast<uint64_t>(st.st_size);
                out.active_weights_bytes = out.file_bytes;
            }
        }
        if (!got_cfg) {
            const std::string dir = nanbeige_tarkh_detail::dir_of_path(tarkh_path);
            const std::string cfg_path = dir + "/config.json";
            if (nanbeige_tarkh_detail::file_exists(cfg_path)) {
                parse_cfg_text(nanbeige_tarkh_detail::read_text_file(cfg_path));
            }
        }
        return out;
    }

    // Lazily synthesize Q4_0 TensorInfo views of TARKH embed_tokens / lm_head so DFlash2
    // drafters work drop-in with TARKH Nanbeige checkpoints.
    void ensure_tarkh_drafter_tensors(bool need_embd = true, bool need_output = true) {
        if (!tarkh_mode_) return;
        const int H = cfg_.n_embd;
        const int V = cfg_.n_vocab;
        if (H <= 0 || V <= 0 || (H & 31) != 0) return;
        const size_t nb = static_cast<size_t>(H / 32);

        if (need_embd && tarkh_drafter_embd_q4_.empty() && tarkh_embed_.valid()) {
            tarkh_drafter_embd_q4_.resize(static_cast<size_t>(V) * nb);
            auto work = [&](int r0, int r1) {
                std::vector<float> frow(static_cast<size_t>(H));
                for (int r = r0; r < r1; ++r) {
                    tarkh_embed_.decode_row(r, frow.data());
                    quantize_q4_0(frow.data(), tarkh_drafter_embd_q4_.data() + static_cast<size_t>(r) * nb, H);
                }
            };
            if (pool_ && pool_->n_threads() > 1 && V >= 256) {
                pool_->begin_active();
                pool_->parallel_steal(V, 64, work);
                pool_->end_active();
            } else {
                work(0, V);
            }
            tarkh_drafter_embd_info_.name = "token_embd.weight";
            tarkh_drafter_embd_info_.n_dims = 2;
            tarkh_drafter_embd_info_.ne[0] = static_cast<uint64_t>(H);
            tarkh_drafter_embd_info_.ne[1] = static_cast<uint64_t>(V);
            tarkh_drafter_embd_info_.ne[2] = 1;
            tarkh_drafter_embd_info_.ne[3] = 1;
            tarkh_drafter_embd_info_.type = TensorType::Q4_0;
            tarkh_drafter_embd_info_.offset = 0;
            tarkh_drafter_embd_info_.data = reinterpret_cast<const uint8_t *>(tarkh_drafter_embd_q4_.data());
        }

        if (need_output && tarkh_drafter_out_q4_.empty() && tarkh_lm_head_.valid()) {
            tarkh_drafter_out_q4_.resize(static_cast<size_t>(V) * nb);
            const auto & W = tarkh_lm_head_;
            if (W.kind == qc::tarkh::StorageKind::Plain8 && W.plain8.rot_out <= 1) {
                const auto & pv = W.plain8;
                auto work = [&](int r0, int r1) {
                    std::vector<float> frow(static_cast<size_t>(H));
                    for (int r = r0; r < r1; ++r) {
                        const float sr = qc::tarkh::f16_to_f32(pv.s_row[r]);
                        const uint8_t * u8r = pv.u8 + static_cast<size_t>(r) * static_cast<size_t>(H);
                        for (int c = 0; c < H; ++c) {
                            frow[static_cast<size_t>(c)] = static_cast<float>(static_cast<int>(u8r[c]) - 128) * sr;
                        }
                        if (pv.rot_in > 1) {
                            qc::tarkh::fwht_f32_inplace(frow.data(), static_cast<size_t>(H), pv.rot_in);
                            for (int c = 0; c < H; ++c) {
                                if (qc::tarkh::get_sign_bit(pv.sign_in_bits, c)) frow[static_cast<size_t>(c)] = -frow[static_cast<size_t>(c)];
                            }
                        }
                        quantize_q4_0(frow.data(), tarkh_drafter_out_q4_.data() + static_cast<size_t>(r) * nb, H);
                    }
                };
                if (pool_ && pool_->n_threads() > 1 && V >= 256) {
                    pool_->begin_active();
                    pool_->parallel_steal(V, 64, work);
                    pool_->end_active();
                } else {
                    work(0, V);
                }
            } else if (W.kind == qc::tarkh::StorageKind::TarkhVQ && W.tvq.rot_out <= 1) {
                auto work = [&](int r0, int r1) {
                    std::vector<float> frow(static_cast<size_t>(H));
                    for (int r = r0; r < r1; ++r) {
                        qc::tarkh::decode_tvq_row_orig_f32(W.tvq, r, frow.data());
                        quantize_q4_0(frow.data(), tarkh_drafter_out_q4_.data() + static_cast<size_t>(r) * nb, H);
                    }
                };
                if (pool_ && pool_->n_threads() > 1 && V >= 256) {
                    pool_->begin_active();
                    pool_->parallel_steal(V, 64, work);
                    pool_->end_active();
                } else {
                    work(0, V);
                }
            } else if (W.kind == qc::tarkh::StorageKind::TarkhBCQ && W.hbcq.rot_out <= 1) {
                auto work = [&](int r0, int r1) {
                    std::vector<float> frow(static_cast<size_t>(H));
                    for (int r = r0; r < r1; ++r) {
                        qc::tarkh::decode_hbcq_row_orig_f32(W.hbcq, r, frow.data());
                        quantize_q4_0(frow.data(), tarkh_drafter_out_q4_.data() + static_cast<size_t>(r) * nb, H);
                    }
                };
                if (pool_ && pool_->n_threads() > 1 && V >= 256) {
                    pool_->begin_active();
                    pool_->parallel_steal(V, 64, work);
                    pool_->end_active();
                } else {
                    work(0, V);
                }
            } else if (W.kind == qc::tarkh::StorageKind::Packed && W.packed.rot_out <= 1) {
                const auto & pv = W.packed;
                const qc::tarkh::CodeSpec & cs = qc::tarkh::code_spec(pv.code);
                const int n_tiles_k = H / 16;
                const int n_strips = (V + 15) / 16;
                const float centre = static_cast<float>(cs.centre());
                const float unit = static_cast<float>(pv.unit);
                auto work = [&](int s0, int s1) {
                    std::vector<float> rows16(static_cast<size_t>(16) * static_cast<size_t>(H));
                    uint8_t qtile[256];
                    for (int ti = s0; ti < s1; ++ti) {
                        const int r_base = ti * 16;
                        const int r_cnt = std::min(16, V - r_base);
                        const uint32_t * strip_tiles = pv.streams +
                            static_cast<size_t>(ti) * static_cast<size_t>(n_tiles_k) * static_cast<size_t>(cs.W);
                        for (int tj = 0; tj < n_tiles_k; ++tj) {
                            qc::tarkh::decode_tile(cs, strip_tiles + static_cast<size_t>(tj) * static_cast<size_t>(cs.W), qtile);
                            for (int lr = 0; lr < r_cnt; ++lr) {
                                const float sc = unit * qc::tarkh::f16_to_f32(pv.s_row[r_base + lr]);
                                float * dst = rows16.data() + static_cast<size_t>(lr) * static_cast<size_t>(H) + static_cast<size_t>(tj * 16);
                                const uint8_t * qr = qtile + lr * 16;
                                for (int c = 0; c < 16; ++c) {
                                    dst[c] = (static_cast<float>(qr[c]) - centre) * sc;
                                }
                            }
                        }
                        for (int lr = 0; lr < r_cnt; ++lr) {
                            float * frow = rows16.data() + static_cast<size_t>(lr) * static_cast<size_t>(H);
                            if (pv.rot_in > 1) {
                                qc::tarkh::fwht_f32_inplace(frow, static_cast<size_t>(H), pv.rot_in);
                                for (int c = 0; c < H; ++c) {
                                    if (qc::tarkh::get_sign_bit(pv.sign_in_bits, c)) frow[c] = -frow[c];
                                }
                            }
                            quantize_q4_0(frow, tarkh_drafter_out_q4_.data() + static_cast<size_t>(r_base + lr) * nb, H);
                        }
                    }
                };
                if (pool_ && pool_->n_threads() > 1 && n_strips >= 16) {
                    pool_->begin_active();
                    pool_->parallel_steal(n_strips, 4, work);
                    pool_->end_active();
                } else {
                    work(0, n_strips);
                }
            } else if (W.kind == qc::tarkh::StorageKind::Int8Row || W.kind == qc::tarkh::StorageKind::PackedRow ||
                       W.kind == qc::tarkh::StorageKind::Exact) {
                auto work = [&](int r0, int r1) {
                    std::vector<float> frow(static_cast<size_t>(H));
                    for (int r = r0; r < r1; ++r) {
                        if (W.kind == qc::tarkh::StorageKind::Int8Row) {
                            qc::tarkh::decode_int8row_f32(W.int8row, r, frow.data());
                        } else if (W.kind == qc::tarkh::StorageKind::PackedRow) {
                            qc::tarkh::decode_packedrow_f32(W.packedrow, r, frow.data());
                        } else if (!W.exact_i8.empty()) {
                            const int8_t * wr = W.exact_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
                            const float sc = W.exact_i8_scale[static_cast<size_t>(r)];
                            for (int c = 0; c < H; ++c) frow[static_cast<size_t>(c)] = static_cast<float>(wr[c]) * sc;
                        } else {
                            std::memcpy(frow.data(), W.exact_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(H),
                                        static_cast<size_t>(H) * sizeof(float));
                        }
                        quantize_q4_0(frow.data(), tarkh_drafter_out_q4_.data() + static_cast<size_t>(r) * nb, H);
                    }
                };
                if (pool_ && pool_->n_threads() > 1 && V >= 256) {
                    pool_->begin_active();
                    pool_->parallel_steal(V, 64, work);
                    pool_->end_active();
                } else {
                    work(0, V);
                }
            }
            tarkh_drafter_out_info_.name = "output.weight";
            tarkh_drafter_out_info_.n_dims = 2;
            tarkh_drafter_out_info_.ne[0] = static_cast<uint64_t>(H);
            tarkh_drafter_out_info_.ne[1] = static_cast<uint64_t>(V);
            tarkh_drafter_out_info_.ne[2] = 1;
            tarkh_drafter_out_info_.ne[3] = 1;
            tarkh_drafter_out_info_.type = TensorType::Q4_0;
            tarkh_drafter_out_info_.offset = 0;
            tarkh_drafter_out_info_.data = reinterpret_cast<const uint8_t *>(tarkh_drafter_out_q4_.data());
        }
    }

    // Tarkh v2.1: Reclaim the 287 MiB synthesized Q4_0 lm_head buffer once DFlash-2 has packed its
    // contiguous shortlist sub-head (p_draft_head_). Zero dangling pointers when paired with df2.detach_output_w().
    void release_tarkh_mtp_out() {
        std::vector<BlockQ4_0>().swap(tarkh_drafter_out_q4_);
        tarkh_drafter_out_info_ = {};
    }

    bool tarkh_mode() const { return tarkh_mode_; }
    bool preload_in_progress() const { return tarkh_mode_ && tarkh_file_.preload_in_progress(); }
    bool wait_for_preload(int max_wait_ms = 15000) {
        return !tarkh_mode_ || tarkh_file_.wait_for_preload(max_wait_ms);
    }
    const qc::tarkh::TarkhFile & tarkh_file() const { return tarkh_file_; }
    const BpeTokenizer & tokenizer() const { return tarkh_tok_; }
    BpeTokenizer & tokenizer() { return tarkh_tok_; }
    bool has_tokenizer() const { return tarkh_tok_loaded_; }
    int max_ctx() const { return cfg_.max_ctx; }
    int kv_cap_ctx() const { return kv_cap_; }
    int n_full_attn_layers() const { return cfg_.n_layer; }
    bool kv_k8v4_enabled() const { return opts_.kv_k8v4; }
    bool kv_binkv_enabled() const { return opts_.kv_binkv; }
    bool kv_binkv_q4_enabled() const { return opts_.kv_binkv_q4; }
    void reset() { reset_state(); }
    void forward_token(int32_t token_id, bool compute_logits = true) { step(token_id, compute_logits); }
    void prefill(const std::vector<int32_t> & ids) {
        if (ids.empty()) return;
        const int n = static_cast<int>(ids.size());
        step_batch(ids.data(), n, n - 1);
    }

    const NanbeigeConfig & config() const { return cfg_; }
    int pos() const { return pos_; }
    const std::vector<float> & logits() const { return logits_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<std::vector<float>> & chunk_hidden() const { return chunk_hidden_; }
    const std::vector<float> & batch_taps() const { return batch_taps_; }
    const TensorInfo * tok_embd_tensor() const {
        if (tarkh_mode_) return tarkh_drafter_embd_q4_.empty() ? nullptr : &tarkh_drafter_embd_info_;
        return tok_embd_;
    }
    const TensorInfo * output_tensor() const {
        if (tarkh_mode_) return tarkh_drafter_out_q4_.empty() ? nullptr : &tarkh_drafter_out_info_;
        return output_;
    }
    int packed_q4k_count() const { return static_cast<int>(packed_q4k_.size()); }
    int packed_q40_count() const { return static_cast<int>(packed_q40_.size()); }
    int packed_q6k_count() const { return static_cast<int>(packed_q6k_.size()); }
    int vk_locked_mib() const { return vk_slab_pool_.vk_locked_mib(); }
    bool paged_kv_enabled() const { return use_paged_kv_; }
    bool mflash_kv_enabled() const { return use_mflash_kv_; }
    const PagedKvStore & kv_store() const { return kv_paged_; }
    const MFlashKvStore & mflash_kv_store() const { return kv_mflash_; }
    size_t kv_ram_bytes() const noexcept {
        const size_t store_b = use_paged_kv_ ? kv_paged_.ram_bytes()
                                             : (use_mflash_kv_ ? kv_mflash_.ram_bytes() : 0u);
        return store_b + live_kv_other_ram_bytes_.load(std::memory_order_relaxed);
    }
    size_t kv_spill_bytes() const noexcept {
        if (use_paged_kv_) return kv_paged_.spill_bytes();
        if (use_mflash_kv_) return kv_mflash_.spill_bytes();
        return 0;
    }
    const NanbeigeProfile & profile() const { return prof_; }
    void reset_profile() { prof_.reset(); }

    void set_df2_taps(const std::vector<int> & tap_layers, bool block_input = false) {
        df2_tap_slot_.assign(static_cast<size_t>(cfg_.n_layer), -1);
        df2_tap_block_input_ = block_input;
        df2_n_taps_ = static_cast<int>(tap_layers.size());
        for (int i = 0; i < df2_n_taps_; ++i) {
            const int l = tap_layers[static_cast<size_t>(i)];
            if (l >= 0 && l < cfg_.n_layer) df2_tap_slot_[static_cast<size_t>(l)] = i;
        }
    }
    int df2_n_taps() const { return df2_n_taps_; }
    const std::vector<float> & last_tap() const { return batch_taps_; }
    const uint8_t * codec_active_ptr() const { return codec_enabled_ ? codec_active_.data() : nullptr; }
    int codec_active_len() const { return codec_enabled_ ? static_cast<int>(codec_active_.size()) : 0; }
    const PackedQ6_K * codec_out_q6k() const { return codec_out_q6k_.valid() ? &codec_out_q6k_ : nullptr; }
    const int32_t * codec_out_ids_ptr() const { return codec_out_ids_.empty() ? nullptr : codec_out_ids_.data(); }
    int codec_active_n() const { return codec_active_n_; }
    int codec_hot_n() const { return codec_hot_n_; }
    void begin_active() { pool_->begin_active(); }
    void end_active() { pool_->end_active(); }

    void reset_state() {
        pos_ = 0;
        batch_start_pos_ = 0;
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
        spec_tree_base_pos_ = -1;
        if (use_paged_kv_) kv_paged_.reset(true);
        if (use_mflash_kv_) {
            kv_mflash_.print_summary(/*force=*/false);
            kv_mflash_.reset(/*release_disk=*/true);
            mflash_decode_steps_ = 0;
        }
    }

    void truncate_kv(int new_pos) {
        pos_ = std::max(0, std::min(new_pos, cfg_.max_ctx));
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
        spec_tree_base_pos_ = -1;
        if (use_mflash_kv_) kv_mflash_.truncate(pos_);
    }

    // Tarkh-Turbo v16.9: Exact Tree-Structured Speculative Verification for Looped Dense Nanbeige4.3-3B!
    void begin_spec_verify_tree(int B, const int * parents) {
        spec_tree_base_pos_ = pos_;
        spec_tree_mode_ = (!use_paged_kv_ && B >= 2 && B <= 64);
        spec_tree_B_ = spec_tree_mode_ ? B : 0;
        for (int i = 0; i < spec_tree_B_; ++i) {
            const int p = parents ? parents[i] : (i - 1);
            spec_tree_parent_[i] = p;
            if (p < 0 || p >= i) {
                spec_tree_depth_[i] = 0;
                spec_tree_anc_mask_[i] = (1ULL << i);
            } else {
                spec_tree_depth_[i] = spec_tree_depth_[p] + 1;
                spec_tree_anc_mask_[i] = spec_tree_anc_mask_[p] | (1ULL << i);
            }
        }
    }

    void commit_spec_verify_path(const int * acc_nodes, int n_acc) {
        if (spec_tree_base_pos_ < 0) {
            spec_tree_mode_ = false;
            spec_tree_B_ = 0;
            return;
        }
        const int base = spec_tree_base_pos_;
        const int n_keep = std::max(0, std::min(n_acc, cfg_.max_ctx - base));
        if (spec_tree_mode_ && !use_paged_kv_ && acc_nodes && n_keep > 0) {
            for (int kv_idx = 0; kv_idx < static_cast<int>(kv_caches_.size()); ++kv_idx) {
                auto & kv = kv_caches_[static_cast<size_t>(kv_idx)];
                const size_t row_blk = static_cast<size_t>(kv.n_kv) * static_cast<size_t>(kv.n_blk);
                for (int k = 0; k < n_keep; ++k) {
                    const int src_i = acc_nodes[k];
                    if (src_i != k) {
                        const int src_p = base + src_i;
                        const int dst_p = base + k;
                        if (use_mflash_kv_) {
                            kv_mflash_.copy_slot(kv_idx, dst_p, src_p);
                        } else {
                            std::memcpy(kv.k_ptr(dst_p, 0), kv.k_ptr(src_p, 0), row_blk * sizeof(BlockQ8_0));
                            if (kv.v_q4) std::memcpy(kv.v4_ptr(dst_p, 0), kv.v4_ptr(src_p, 0), row_blk * sizeof(BlockQ4_0));
                            else         std::memcpy(kv.v_ptr(dst_p, 0), kv.v_ptr(src_p, 0), row_blk * sizeof(BlockQ8_0));
                        }
                        if (kv.binkv.enabled()) kv.binkv.copy_slot(dst_p, src_p);
                    }
                }
                if (!use_mflash_kv_ && kv.use_msa2) {
                    int wp = base;
                    while ((wp & 15) != 15) ++wp;
                    for (; wp < base + n_keep; wp += 16) kv.update_k_idx_window(wp);
                }
            }
        }
        pos_ = base + n_keep;
        if (use_mflash_kv_) kv_mflash_.truncate(pos_);
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
        spec_tree_base_pos_ = -1;
    }

    void truncate_pos(int new_pos) {
        truncate_kv(new_pos);
    }

    void restore_batch_step(int step_idx) {
        const int target = batch_start_pos_ + step_idx + 1;
        truncate_kv(target);
    }

    uint64_t model_signature() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(tarkh_mode_ ? static_cast<uint64_t>(tarkh_file_.file_size())
                        : static_cast<uint64_t>(gguf_ ? gguf_->file_size() : 0));
        mix(static_cast<uint64_t>(cfg_.n_layer));
        mix(static_cast<uint64_t>(cfg_.n_embd));
        mix(static_cast<uint64_t>(cfg_.n_head_kv));
        mix(static_cast<uint64_t>(cfg_.n_vocab));
        return h;
    }

    // Persist exact KV cache + BinKV + logits + last_hidden + token history in token-major format.
    // 100% cross-interoperable between Full-RAM KvLayer and MFlashKvStore (0-ULP bit-exact!).
    bool save_slot(const std::string & path, const std::vector<int32_t> & cached_ids) const {
        if (use_paged_kv_ || pos_ <= 0 || cached_ids.size() != static_cast<size_t>(pos_)) return false;
        struct FileCloser {
            FILE * fp = nullptr;
            ~FileCloser() { if (fp) std::fclose(fp); }
            int close() {
                if (!fp) return 0;
                FILE * f = fp;
                fp = nullptr;
                return std::fclose(f);
            }
        } fc{std::fopen(path.c_str(), "wb")};
        FILE * fp = fc.fp;
        if (!fp) return false;
        NbSlotHeader hdr{};
        std::memcpy(hdr.magic, "NBKV0001", 8);
        hdr.version = 1u;
        hdr.n_layer = static_cast<uint32_t>(cfg_.n_layer);
        hdr.n_embd = static_cast<uint32_t>(cfg_.n_embd);
        hdr.n_head_kv = static_cast<uint32_t>(cfg_.n_head_kv);
        hdr.head_dim = static_cast<uint32_t>(cfg_.head_dim);
        hdr.n_vocab = static_cast<uint32_t>(cfg_.n_vocab);
        hdr.pos = static_cast<uint32_t>(pos_);
        hdr.n_cached_ids = static_cast<uint32_t>(cached_ids.size());
        hdr.k8v4 = opts_.kv_k8v4 ? 1u : 0u;
        hdr.model_sig = model_signature();

        bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
        if (ok && !cached_ids.empty()) {
            ok = (std::fwrite(cached_ids.data(), sizeof(int32_t), cached_ids.size(), fp) == cached_ids.size());
        }
        if (ok) {
            if (use_mflash_kv_) {
                ok = kv_mflash_.save_active_token_major(fp, pos_);
            } else {
                const size_t n_tok_blks = static_cast<size_t>(pos_) * static_cast<size_t>(cfg_.n_head_kv) *
                                          static_cast<size_t>(cfg_.head_dim / 32);
                for (const auto & kv : kv_caches_) {
                    if (!ok) break;
                    ok = (std::fwrite(kv.k_q8.data(), sizeof(BlockQ8_0), n_tok_blks, fp) == n_tok_blks);
                    if (ok) {
                        if (kv.v_q4) ok = (std::fwrite(kv.v_q4_buf.data(), sizeof(BlockQ4_0), n_tok_blks, fp) == n_tok_blks);
                        else         ok = (std::fwrite(kv.v_q8.data(), sizeof(BlockQ8_0), n_tok_blks, fp) == n_tok_blks);
                    }
                }
            }
        }
        if (ok) {
            const uint8_t has_bk = (!kv_caches_.empty() && kv_caches_[0].binkv.enabled()) ? 1u : 0u;
            ok = (std::fwrite(&has_bk, 1, 1, fp) == 1);
            if (ok && has_bk) {
                for (const auto & kv : kv_caches_) {
                    const auto & bk = kv.binkv;
                    for (int hk = 0; ok && hk < bk.n_kv; ++hk) {
                        const size_t nw_tot = static_cast<size_t>(pos_) * static_cast<size_t>(bk.n_words);
                        ok = (std::fwrite(bk.bits[static_cast<size_t>(hk)].data(), sizeof(uint64_t), nw_tot, fp) == nw_tot) &&
                             (std::fwrite(bk.meta[static_cast<size_t>(hk)].data(), sizeof(BinKvMeta), static_cast<size_t>(pos_), fp) == static_cast<size_t>(pos_));
                    }
                }
            }
            if (ok) {
                ok = (std::fwrite(logits_.data(), sizeof(float), static_cast<size_t>(cfg_.n_vocab), fp) == static_cast<size_t>(cfg_.n_vocab)) &&
                     (std::fwrite(last_hidden_.data(), sizeof(float), static_cast<size_t>(cfg_.n_embd), fp) == static_cast<size_t>(cfg_.n_embd));
            }
        }
        if (fc.close() != 0) ok = false;
        return ok;
    }

    // Restore exact KV cache + BinKV + logits + last_hidden + token history from local flash.
    // 100% cross-interoperable between Full-RAM KvLayer and MFlashKvStore (0-ULP bit-exact!).
    bool restore_slot(const std::string & path, std::vector<int32_t> & cached_ids) {
        if (use_paged_kv_) return false;
        struct FileCloser {
            FILE * fp = nullptr;
            ~FileCloser() { if (fp) std::fclose(fp); }
            void close() {
                if (fp) {
                    std::fclose(fp);
                    fp = nullptr;
                }
            }
        } fc{std::fopen(path.c_str(), "rb")};
        FILE * fp = fc.fp;
        if (!fp) return false;
        NbSlotHeader hdr{};
        bool ok = (std::fread(&hdr, sizeof(hdr), 1, fp) == 1);
        if (!ok || std::memcmp(hdr.magic, "NBKV0001", 8) != 0 || hdr.version != 1u ||
            static_cast<int>(hdr.n_layer) != cfg_.n_layer ||
            static_cast<int>(hdr.n_embd) != cfg_.n_embd ||
            static_cast<int>(hdr.n_head_kv) != cfg_.n_head_kv ||
            static_cast<int>(hdr.head_dim) != cfg_.head_dim ||
            static_cast<int>(hdr.n_vocab) != cfg_.n_vocab ||
            hdr.k8v4 != (opts_.kv_k8v4 ? 1u : 0u) ||
            hdr.model_sig != model_signature() ||
            static_cast<int>(hdr.pos) <= 0 || static_cast<int>(hdr.pos) > cfg_.max_ctx ||
            hdr.n_cached_ids != hdr.pos) {
            return false;
        }
        const int rpos = static_cast<int>(hdr.pos);
        reset_state();
        ensure_kv_capacity(rpos);
        cached_ids.resize(hdr.n_cached_ids);
        if (!cached_ids.empty()) {
            ok = (std::fread(cached_ids.data(), sizeof(int32_t), cached_ids.size(), fp) == cached_ids.size());
        }
        if (ok) {
            if (use_mflash_kv_) {
                ok = kv_mflash_.restore_active_token_major(fp, rpos);
            } else {
                const size_t n_tok_blks = static_cast<size_t>(rpos) * static_cast<size_t>(cfg_.n_head_kv) *
                                          static_cast<size_t>(cfg_.head_dim / 32);
                for (auto & kv : kv_caches_) {
                    if (!ok) break;
                    ok = (std::fread(kv.k_q8.data(), sizeof(BlockQ8_0), n_tok_blks, fp) == n_tok_blks);
                    if (ok) {
                        if (kv.v_q4) ok = (std::fread(kv.v_q4_buf.data(), sizeof(BlockQ4_0), n_tok_blks, fp) == n_tok_blks);
                        else         ok = (std::fread(kv.v_q8.data(), sizeof(BlockQ8_0), n_tok_blks, fp) == n_tok_blks);
                    }
                    if (ok && kv.use_msa2) {
                        for (int wp = KvLayer::kMsa2Blk - 1; wp < rpos; wp += KvLayer::kMsa2Blk) {
                            kv.update_k_idx_window(wp);
                        }
                    }
                }
            }
        }
        bool restored_bk = false;
        if (ok) {
            uint8_t has_bk = 0u;
            ok = (std::fread(&has_bk, 1, 1, fp) == 1);
            if (ok && has_bk) {
                const int bnw = binkv_n_words(cfg_.head_dim);
                const size_t nw_tot = static_cast<size_t>(rpos) * static_cast<size_t>(bnw);
                if (!kv_caches_.empty() && kv_caches_[0].binkv.enabled()) {
                    for (auto & kv : kv_caches_) {
                        auto & bk = kv.binkv;
                        for (int hk = 0; ok && hk < bk.n_kv; ++hk) {
                            ok = (std::fread(bk.bits[static_cast<size_t>(hk)].data(), sizeof(uint64_t), nw_tot, fp) == nw_tot) &&
                                 (std::fread(bk.meta[static_cast<size_t>(hk)].data(), sizeof(BinKvMeta), static_cast<size_t>(rpos), fp) == static_cast<size_t>(rpos));
                        }
                    }
                    restored_bk = ok;
                } else {
                    const off_t skip = static_cast<off_t>(cfg_.n_layer) * static_cast<off_t>(cfg_.n_head_kv) *
                                       static_cast<off_t>(nw_tot * sizeof(uint64_t) + static_cast<size_t>(rpos) * sizeof(BinKvMeta));
                    ok = (::fseeko(fp, skip, SEEK_CUR) == 0);
                }
            }
            if (ok) {
                ok = (std::fread(logits_.data(), sizeof(float), static_cast<size_t>(cfg_.n_vocab), fp) == static_cast<size_t>(cfg_.n_vocab)) &&
                     (std::fread(last_hidden_.data(), sizeof(float), static_cast<size_t>(cfg_.n_embd), fp) == static_cast<size_t>(cfg_.n_embd));
            }
        }
        fc.close();
        if (!ok) {
            reset_state();
            cached_ids.clear();
            return false;
        }
        pos_ = rpos;
        if (!restored_bk && !kv_caches_.empty() && kv_caches_[0].binkv.enabled()) {
            rebuild_binkv_from_kv(rpos);
        }
        return true;
    }

    // Fast synthetic KV seeder for 0.5K..256K memory/latency benchmarking (populates KV + BinKV cleanly).
    void seed_kv_bench_pos(int n_seed) {
        if (n_seed <= 0) return;
        const int target = std::min(n_seed, cfg_.max_ctx);
        reset_state();
        ensure_kv_capacity(target);
        const int Hkv = cfg_.n_head_kv;
        const int dh  = cfg_.head_dim;
        const int L   = cfg_.n_layer;
        const size_t bph = static_cast<size_t>(dh / 32);
        std::vector<float> fk(static_cast<size_t>(dh)), fv(static_cast<size_t>(dh));
        for (int d = 0; d < dh; ++d) {
            fk[static_cast<size_t>(d)] = std::sin(0.13f * static_cast<float>(d + 1));
            fv[static_cast<size_t>(d)] = std::cos(0.17f * static_cast<float>(d + 1));
        }
        std::vector<BlockQ8_0> q8k(bph), q8v(bph);
        std::vector<BlockQ4_0> q4v(bph);
        quantize_q8_0(fk.data(), q8k.data(), dh);
        quantize_q8_0(fv.data(), q8v.data(), dh);
        quantize_q4_0(fv.data(), q4v.data(), dh);
        uint64_t bk_bits[4] = {};
        BinKvMeta bk_meta{};
        binkv_encode_key(fk.data(), dh, bk_bits, &bk_meta);

        if (use_mflash_kv_) {
            for (int il = 0; il < L; ++il) {
                auto & kv = kv_caches_[static_cast<size_t>(il)];
                const bool has_bk = kv.binkv.enabled();
                const int bnw = kv.binkv.n_words;
                for (int t = 0; t < target; ++t) {
                    const int32_t s = kv_mflash_.prepare_write_token(il, t);
                    const int off = t & MFlashKvStore::kBlockMask;
                    for (int hk = 0; hk < Hkv; ++hk) {
                        std::memcpy(kv_mflash_.k_ptr_in_slot(il, s, off, hk), q8k.data(), bph * sizeof(BlockQ8_0));
                        if (kv_mflash_.k8v4()) {
                            std::memcpy(kv_mflash_.v4_ptr_in_slot(il, s, off, hk), q4v.data(), bph * sizeof(BlockQ4_0));
                        } else {
                            std::memcpy(kv_mflash_.v8_ptr_in_slot(il, s, off, hk), q8v.data(), bph * sizeof(BlockQ8_0));
                        }
                        if (has_bk) {
                            std::memcpy(kv.binkv.bits[static_cast<size_t>(hk)].data() + static_cast<size_t>(t) * static_cast<size_t>(bnw),
                                        bk_bits, static_cast<size_t>(bnw) * sizeof(uint64_t));
                            kv.binkv.meta[static_cast<size_t>(hk)][static_cast<size_t>(t)] = bk_meta;
                        }
                    }
                }
            }
        } else if (use_paged_kv_) {
            for (int il = 0; il < L; ++il) {
                const bool has_bk = (il < static_cast<int>(binkv_paged_.size()) && binkv_paged_[static_cast<size_t>(il)].enabled());
                const int bnw = has_bk ? binkv_paged_[static_cast<size_t>(il)].n_words : 0;
                for (int t = 0; t < target; ++t) {
                    kv_paged_.ensure_slot(il, t);
                    for (int hk = 0; hk < Hkv; ++hk) {
                        kv_paged_.write_kv(il, t, hk, fk.data(), fv.data());
                        if (has_bk) {
                            auto & bk = binkv_paged_[static_cast<size_t>(il)];
                            std::memcpy(bk.bits[static_cast<size_t>(hk)].data() + static_cast<size_t>(t) * static_cast<size_t>(bnw),
                                        bk_bits, static_cast<size_t>(bnw) * sizeof(uint64_t));
                            bk.meta[static_cast<size_t>(hk)][static_cast<size_t>(t)] = bk_meta;
                        }
                    }
                }
            }
        } else {
            for (int il = 0; il < L; ++il) {
                auto & kv = kv_caches_[static_cast<size_t>(il)];
                const bool has_bk = kv.binkv.enabled();
                const int bnw = kv.binkv.n_words;
                for (int t = 0; t < target; ++t) {
                    for (int hk = 0; hk < Hkv; ++hk) {
                        std::memcpy(kv.k_ptr(t, hk), q8k.data(), bph * sizeof(BlockQ8_0));
                        if (kv.v_q4) std::memcpy(kv.v4_ptr(t, hk), q4v.data(), bph * sizeof(BlockQ4_0));
                        else         std::memcpy(kv.v_ptr(t, hk), q8v.data(), bph * sizeof(BlockQ8_0));
                        if (has_bk) {
                            std::memcpy(kv.binkv.bits[static_cast<size_t>(hk)].data() + static_cast<size_t>(t) * static_cast<size_t>(bnw),
                                        bk_bits, static_cast<size_t>(bnw) * sizeof(uint64_t));
                            kv.binkv.meta[static_cast<size_t>(hk)][static_cast<size_t>(t)] = bk_meta;
                        }
                    }
                }
            }
        }
        pos_ = target;
    }

    bool set_hot_head_tarkh(const std::vector<int32_t> & shortlist, float tau = -1.0f,
                           int stage1_n = 16384, int max_total = 32768) {
        if (tau > 0.0f) opts_.hot_head_tau = tau;
        if (!tarkh_mode_ || shortlist.empty()) return false;
        const int sp_lo = (cfg_.n_vocab == 166144) ? 166100 : std::max(0, cfg_.n_vocab - 64);
        const bool ok = qc::tarkh::build_hot_vocab_head(tarkh_lm_head_, shortlist, cfg_.n_vocab, sp_lo,
                                                        tarkh_hot_head_, stage1_n, max_total);
        if (ok) tarkh_lm_head_.advise_cold_evict();
        return ok;
    }
    int hot_head_tarkh_size() const { return tarkh_hot_head_.n_valid; }
    int64_t hot_head_hits() const { return tarkh_hot_hits_; }
    int64_t hot_head_fallbacks() const { return tarkh_cold_fallbacks_; }
    void set_exact_spec_greedy(bool g) { exact_spec_greedy_ = g; }
    void set_exact_probe_ids(const std::vector<int32_t> & ids) { exact_probe_ids_ = ids; }
    int64_t exact_head_pruned_tokens() const { return tarkh_exact_pruned_tokens_; }
    int64_t exact_head_skipped_strips() const { return tarkh_exact_skipped_strips_; }

    void init_script_codec(const BpeTokenizer & tok, const std::string & spec) {
        if (tarkh_mode_) return;
        const uint32_t mask = BpeTokenizer::parse_codec_mask(spec);
        const bool want_3stage = (opts_.hot_head_tau > 0.0f && output_ && output_->type == TensorType::Q6_K);
        if ((mask == BpeTokenizer::kScriptFull && !want_3stage) || !output_) return;
        const int V = cfg_.n_vocab;
        int n_act = 0;
        if (mask == BpeTokenizer::kScriptFull) {
            codec_active_.assign(static_cast<size_t>(V), 1);
            n_act = V;
        } else {
            codec_active_.assign(static_cast<size_t>(V), 0);
            for (int id = 0; id < V; ++id) {
                if (tok.is_special_id(id) || BpeTokenizer::is_script_codec_piece(tok.decode_piece(id), mask)) {
                    codec_active_[static_cast<size_t>(id)] = 1;
                    ++n_act;
                }
            }
        }
        const int n_grp = (V + 3) / 4;
        codec_active_groups_.clear();
        codec_active_groups_.reserve(static_cast<size_t>(n_grp));
        for (int g = 0; g < n_grp; ++g) {
            const int r0 = g * 4;
            bool any = false;
            for (int j = 0; j < 4 && r0 + j < V; ++j) {
                if (codec_active_[static_cast<size_t>(r0 + j)]) { any = true; break; }
            }
            if (any) codec_active_groups_.push_back(g);
        }
        codec_enabled_ = (static_cast<int>(codec_active_groups_.size()) < n_grp) ||
                         (opts_.hot_head_tau > 0.0f && output_ && output_->type == TensorType::Q6_K);
        if (codec_enabled_) {
            // Compact ONLY active codec rows into one contiguous buffer (0-ULP exact, drops dead rows when sliced!).
            // Tarkh v7.0: 3-Stage Lossless Lazy lm_head Partition inside ONE TileQ6_K_4r buffer (0 extra RAM!):
            //   Stage 1 [0 .. codec_hot16_n_):         Hot-16K + ASCII + specials (~34 MiB, handles ~85%+ of tokens!)
            //   Stage 2 [codec_hot16_n_ .. codec_hot_n_): Warm-64K (only when Stage 1 margin < tau)
            //   Stage 3 [codec_hot_n_ .. codec_active_n_): Cold-Tail (only when Stage 2 margin < tau)
            if (opts_.pack_dense && !find_q4k(output_) && !find_q40(output_) && !find_q6k(output_)) {
                codec_out_ids_.clear();
                codec_out_ids_.reserve(static_cast<size_t>(n_act) + 4);
                auto is_hot16_nb_id = [&](int id) -> bool {
                    return (id < 16384) || (id >= 152340 && id < 152560) || (id >= V - 64);
                };
                auto is_warm64_nb_id = [&](int id) -> bool {
                    return !is_hot16_nb_id(id) && (id < 65536);
                };
                for (int id = 0; id < V; ++id) {
                    if (codec_active_[static_cast<size_t>(id)] && is_hot16_nb_id(id)) codec_out_ids_.push_back(id);
                }
                const int raw_hot16_n = static_cast<int>(codec_out_ids_.size());
                for (int id = 0; id < V; ++id) {
                    if (codec_active_[static_cast<size_t>(id)] && is_warm64_nb_id(id)) codec_out_ids_.push_back(id);
                }
                const int raw_hot64_n = static_cast<int>(codec_out_ids_.size());
                for (int id = 0; id < V; ++id) {
                    if (codec_active_[static_cast<size_t>(id)] && !is_hot16_nb_id(id) && !is_warm64_nb_id(id)) codec_out_ids_.push_back(id);
                }
                codec_active_n_ = static_cast<int>(codec_out_ids_.size());
                codec_hot16_n_  = std::min(codec_active_n_, (raw_hot16_n + 3) & ~3);
                codec_hot_n_    = std::min(codec_active_n_, std::max(codec_hot16_n_, (raw_hot64_n + 3) & ~3));
                const int k = cfg_.n_embd;
                if (output_->type == TensorType::Q6_K && codec_active_n_ >= 4 && (k & 255) == 0) {
                    const size_t q6_bytes = PackedQ6_K::required_bytes(codec_active_n_, k);
                    void * vkp = (opts_.vk_lock && vk_slab_pool_.vk_active())
                                 ? vk_slab_pool_.alloc_vk_only(q6_bytes, 64, q6_bytes) : nullptr;
                    if (vkp) codec_out_q6k_.attach_external(vkp, codec_active_n_, k);
                    else     codec_out_q6k_.allocate(codec_active_n_, k);
                    const int ng_p = (codec_active_n_ + 3) / 4;
                    pool_->begin_active();
                    pool_->parallel_steal(ng_p, 32, [&](int g0, int g1) {
                        for (int g = g0; g < g1; ++g) {
                            codec_out_q6k_.pack_row_group_ids(*output_, g * 4, codec_out_ids_.data(), codec_active_n_);
                        }
                    });
                    pool_->end_active();
                    if (output_ != tok_embd_) gguf_->drop_tensor_page_cache(*output_);
                } else {
                    const size_t rs = output_->row_bytes();
                    codec_out_packed_.resize(static_cast<size_t>(codec_active_n_) * rs);
                    pool_->begin_active();
                    pool_->parallel_steal(codec_active_n_, 256, [&](int i0, int i1) {
                        for (int i = i0; i < i1; ++i) {
                            const int tid = codec_out_ids_[static_cast<size_t>(i)];
                            std::memcpy(codec_out_packed_.data() + static_cast<size_t>(i) * rs,
                                        output_->data + static_cast<size_t>(tid) * rs, rs);
                        }
                    });
                    pool_->end_active();
                    if (output_ != tok_embd_) gguf_->drop_tensor_page_cache(*output_);
                }
            }
            const double comp_mib = codec_out_q6k_.valid()
                ? (PackedQ6_K::required_bytes(codec_active_n_, cfg_.n_embd) / 1048576.0)
                : (codec_out_packed_.size() / 1048576.0);
            std::printf("quanta_core [nanbeige] --codec %s active: %d/%d tok (%.1f%%), compacted=%.1f MiB (%s)\n",
                        spec.c_str(), n_act, V, 100.0 * n_act / V, comp_mib,
                        codec_out_q6k_.valid() ? "TileQ6_K_4r" : "raw");
        }
    }

    void read_tok_embd(int32_t tok, float * dst) const {
        const int tid = std::max(0, std::min(static_cast<int>(tok), cfg_.n_vocab - 1));
        if (tarkh_mode_) {
            tarkh_embed_.decode_row(tid, dst);
        } else {
            dequant_row(*tok_embd_, tid, dst);
        }
    }

    void set_steer(const TarkhSteerRuntime * s) noexcept { steer_ = s; }
    const TarkhSteerRuntime * steer() const noexcept { return steer_; }

    // Single-token decode step (zero malloc once KV capacity reached, fused QKV + fused Gate/Up + 6x GQA FlashAttention!)
    void step(int32_t token_id, bool compute_logits = true) {
        if (pos_ >= cfg_.max_ctx) throw std::runtime_error("NanbeigeEngine: max_ctx exceeded");
        ensure_kv_capacity(pos_ + 1);
        using PClk = std::chrono::steady_clock;
        const bool pdet = opts_.profile_detail;
        auto pms = [](PClk::time_point t0) {
            return std::chrono::duration<double, std::milli>(PClk::now() - t0).count();
        };

        const int H = cfg_.n_embd;
        const int L = cfg_.n_layer;
        const int LP = cfg_.n_layer_phys;
        const int p = pos_;

        pool_->begin_active();
        read_tok_embd(token_id, h_.data());

        if (df2_n_taps_ > 0) batch_taps_.resize(static_cast<size_t>(df2_n_taps_) * H);

        float ct_1[128], st_1[128];
        compute_rope_sincos(p, ct_1, st_1);

        for (int il = 0; il < L; ++il) {
            if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                std::memcpy(batch_taps_.data() + static_cast<size_t>(df2_tap_slot_[static_cast<size_t>(il)]) * H,
                            h_.data(), static_cast<size_t>(H) * sizeof(float));
            }
            const auto & ly = phys_layers_[static_cast<size_t>(il % LP)];
            run_layer_step(il, ly, p, h_.data(), ct_1, st_1);
            if (steer_ && steer_->active()) {
                steer_->apply_layer_inplace(il, h_.data(), H);
            }

            if (cfg_.num_loops > 1 && ((il + 1) % LP) == 0 && (il + 1) < L && !cfg_.skip_loop_final_norm) {
                auto tn0 = pdet ? PClk::now() : PClk::time_point{};
                rmsnorm_1d(h_.data(), output_norm_f32_.data(), h_.data(), H, cfg_.rms_eps);
                if (pdet) prof_.norm_ms += pms(tn0);
            }
            if (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                std::memcpy(batch_taps_.data() + static_cast<size_t>(df2_tap_slot_[static_cast<size_t>(il)]) * H,
                            h_.data(), static_cast<size_t>(H) * sizeof(float));
            }
        }

        auto tn1 = pdet ? PClk::now() : PClk::time_point{};
        rmsnorm_1d(h_.data(), output_norm_f32_.data(), last_hidden_.data(), H, cfg_.rms_eps);
        if (pdet) prof_.norm_ms += pms(tn1);

        pos_ = p + 1;

        if (compute_logits) {
            auto tl0 = pdet ? PClk::now() : PClk::time_point{};
            compute_lm_head(last_hidden_.data(), logits_.data());
            if (pdet) prof_.lm_head_ms += pms(tl0);
        }
        if (pdet) prof_.steps += 1;
        pool_->end_active();
        if (use_mflash_kv_ && ((++mflash_decode_steps_ & 127) == 0)) {
            kv_mflash_.print_summary(/*force=*/false);
        }
    }

    // Batched forward pass for B tokens (chunked prefill + speculative verification!)
    void step_batch(const int32_t * tokens, int n_tokens, int logits_from = 0) {
        if (n_tokens <= 0) return;
        if (pos_ + n_tokens > cfg_.max_ctx) throw std::runtime_error("NanbeigeEngine: max_ctx exceeded in step_batch");
        ensure_kv_capacity(pos_ + n_tokens);
        batch_start_pos_ = pos_;
        if (n_tokens == 1) {
            step(tokens[0], logits_from <= 0);
            batch_hidden_.resize(1);
            batch_hidden_[0] = last_hidden_;
            chunk_hidden_.resize(1);
            chunk_hidden_[0] = last_hidden_;
            batch_logits_.resize(1);
            if (logits_from <= 0) batch_logits_[0] = logits_;
            else batch_logits_[0].clear();
            return;
        }

        using PClk = std::chrono::steady_clock;
        const bool pdet = opts_.profile_detail;
        auto pms = [](PClk::time_point t0) {
            return std::chrono::duration<double, std::milli>(PClk::now() - t0).count();
        };

        const int H = cfg_.n_embd;
        const int L = cfg_.n_layer;
        const int LP = cfg_.n_layer_phys;
        const int max_chunk = vk_tarkh_active_ ? 128 : 64;

        batch_hidden_.resize(static_cast<size_t>(n_tokens));
        chunk_hidden_.resize(static_cast<size_t>(n_tokens));
        batch_logits_.resize(static_cast<size_t>(n_tokens));
        if (df2_n_taps_ > 0) batch_taps_.resize(static_cast<size_t>(n_tokens) * df2_n_taps_ * H);

        pool_->begin_active();
        for (int b0 = 0; b0 < n_tokens; b0 += max_chunk) {
            const int B = std::min(max_chunk, n_tokens - b0);
            ensure_batch_scratch(B);
            const int p0 = pos_;

            for (int t = 0; t < B; ++t) {
                read_tok_embd(tokens[b0 + t], ba_.h_b.data() + static_cast<size_t>(t) * H);
                const int rope_p = (spec_tree_mode_ && b0 == 0 && t < spec_tree_B_) ? (p0 + spec_tree_depth_[t]) : (p0 + t);
                compute_rope_sincos(rope_p, ba_.rope_ct.data() + static_cast<size_t>(t) * 128,
                                    ba_.rope_st.data() + static_cast<size_t>(t) * 128);
            }

            for (int il = 0; il < L; ++il) {
                if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                    const int sl = df2_tap_slot_[static_cast<size_t>(il)];
                    const size_t stride = static_cast<size_t>(df2_n_taps_) * H;
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(batch_taps_.data() + static_cast<size_t>(b0 + t) * stride + static_cast<size_t>(sl) * H,
                                    ba_.h_b.data() + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                    }
                }
                const auto & ly = phys_layers_[static_cast<size_t>(il % LP)];
                run_layer_batch(il, ly, p0, B, ba_.h_b.data(), (b0 + B == n_tokens));
                if (steer_ && steer_->active()) {
                    steer_->apply_layer_batch_inplace(il, ba_.h_b.data(), B, H, H);
                }

                if (cfg_.num_loops > 1 && ((il + 1) % LP) == 0 && (il + 1) < L && !cfg_.skip_loop_final_norm) {
                    auto tn0 = pdet ? PClk::now() : PClk::time_point{};
                    norm_batch(B, ba_.h_b.data(), output_norm_f32_.data(), ba_.h_b.data());
                    if (pdet) prof_.norm_ms += pms(tn0);
                }
                if (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                    const int sl = df2_tap_slot_[static_cast<size_t>(il)];
                    const size_t stride = static_cast<size_t>(df2_n_taps_) * H;
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(batch_taps_.data() + static_cast<size_t>(b0 + t) * stride + static_cast<size_t>(sl) * H,
                                    ba_.h_b.data() + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                    }
                }
            }

            auto tn1 = pdet ? PClk::now() : PClk::time_point{};
            norm_batch(B, ba_.h_b.data(), output_norm_f32_.data(), ba_.xn_b.data());
            if (pdet) prof_.norm_ms += pms(tn1);

            pos_ = p0 + B;

            std::vector<int> logit_idx;
            logit_idx.reserve(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                const int gpos = b0 + t;
                const float * ht = ba_.xn_b.data() + static_cast<size_t>(t) * H;
                chunk_hidden_[static_cast<size_t>(gpos)].assign(ht, ht + H);
                batch_hidden_[static_cast<size_t>(gpos)].assign(ht, ht + H);
                if (gpos == n_tokens - 1 && H > 0 && static_cast<size_t>(H) <= last_hidden_.size()) {
                    std::memcpy(last_hidden_.data(), ht, static_cast<size_t>(H) * sizeof(float));
                }
                if (gpos >= logits_from) logit_idx.push_back(t);
            }

            if (!logit_idx.empty()) {
                auto tl0 = pdet ? PClk::now() : PClk::time_point{};
                const int nl = static_cast<int>(logit_idx.size());
                if (nl == 1) {
                    const int t = logit_idx[0];
                    const int gpos = b0 + t;
                    compute_lm_head(ba_.xn_b.data() + static_cast<size_t>(t) * H, logits_.data());
                    batch_logits_[static_cast<size_t>(gpos)] = logits_;
                } else {
                    std::vector<const float *> h_ptrs(static_cast<size_t>(nl));
                    std::vector<float *> y_ptrs(static_cast<size_t>(nl));
                    for (int k = 0; k < nl; ++k) {
                        const int t = logit_idx[static_cast<size_t>(k)];
                        const int gpos = b0 + t;
                        batch_logits_[static_cast<size_t>(gpos)].resize(static_cast<size_t>(cfg_.n_vocab));
                        h_ptrs[static_cast<size_t>(k)] = ba_.xn_b.data() + static_cast<size_t>(t) * H;
                        y_ptrs[static_cast<size_t>(k)] = batch_logits_[static_cast<size_t>(gpos)].data();
                    }
                    const int32_t * l_toks = (logits_from == 0 && b0 == 0 && nl == n_tokens && n_tokens >= 2) ? tokens : nullptr;
                    const int * l_pars = (l_toks && spec_tree_mode_ && n_tokens == spec_tree_B_) ? spec_tree_parent_ : nullptr;
                    compute_lm_head_batch(h_ptrs.data(), nl, y_ptrs.data(), l_toks, l_pars);
                    if (b0 + logit_idx.back() == n_tokens - 1) {
                        logits_ = batch_logits_[static_cast<size_t>(n_tokens - 1)];
                    }
                }
                if (pdet) prof_.lm_head_ms += pms(tl0);
            }
            if (pdet) prof_.steps += 1;
        }
        pool_->end_active();
        if (vk_tarkh_active_ && !spec_tree_mode_ && n_tokens >= 32 && logits_from < n_tokens) {
            vk_.release_prefill_stage();
        }
    }

    // Loop-0 Early-Exit Self-Speculation Probe:
    // Runs ONLY Loop 0 (physical layers 0..21 + output_norm) at pos_ -> writes Loop-0 KV cache,
    // outputs Loop-0 hidden state `out_h0` AND optionally Loop-0 argmax draft token!
    int32_t step_loop0_only(int32_t token_id, int p, float * out_h0, bool predict_draft = true) {
        if (p >= cfg_.max_ctx) throw std::runtime_error("NanbeigeEngine: max_ctx exceeded in step_loop0_only");
        ensure_kv_capacity(p + 1);
        const int H = cfg_.n_embd;
        const int LP = cfg_.n_layer_phys;
        pool_->begin_active();
        read_tok_embd(token_id, h_.data());
        float ct_1[128], st_1[128];
        compute_rope_sincos(p, ct_1, st_1);
        for (int il = 0; il < LP; ++il) {
            run_layer_step(il, phys_layers_[static_cast<size_t>(il)], p, h_.data(), ct_1, st_1);
        }
        if (!cfg_.skip_loop_final_norm) {
            rmsnorm_1d(h_.data(), output_norm_f32_.data(), out_h0, H, cfg_.rms_eps);
        } else {
            std::memcpy(out_h0, h_.data(), static_cast<size_t>(H) * sizeof(float));
        }
        int32_t pred = -1;
        if (predict_draft) {
            const float * h_lm = out_h0;
            if (cfg_.skip_loop_final_norm) {
                rmsnorm_1d(out_h0, output_norm_f32_.data(), last_hidden_.data(), H, cfg_.rms_eps);
                h_lm = last_hidden_.data();
            }
            compute_lm_head(h_lm, logits_.data());
            pred = static_cast<int32_t>(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
        }
        pool_->end_active();
        return pred;
    }

    // Verify B tokens whose Loop-0 hidden states `h0_batch[B * H]` and Loop-0 KV slots `[pos_..pos_+B-1]`
    // are ALREADY populated! Runs ONLY Loop 1..num_loops-1 in batched mode (2x cheaper verify, 0-ULP exact!).
    void verify_from_loop1_batch(const float * h0_batch, int B) {
        if (B <= 0 || cfg_.num_loops < 2) return;
        if (pos_ + B > cfg_.max_ctx) throw std::runtime_error("NanbeigeEngine: max_ctx exceeded in verify_from_loop1_batch");
        ensure_kv_capacity(pos_ + B);
        const int H = cfg_.n_embd;
        const int L = cfg_.n_layer;
        const int LP = cfg_.n_layer_phys;
        batch_start_pos_ = pos_;
        ensure_batch_scratch(B);
        batch_hidden_.resize(static_cast<size_t>(B));
        batch_logits_.resize(static_cast<size_t>(B));

        pool_->begin_active();
        std::memcpy(ba_.h_b.data(), h0_batch, static_cast<size_t>(B) * H * sizeof(float));
        for (int t = 0; t < B; ++t) {
            compute_rope_sincos(pos_ + t, ba_.rope_ct.data() + static_cast<size_t>(t) * 128,
                                ba_.rope_st.data() + static_cast<size_t>(t) * 128);
        }
        for (int il = LP; il < L; ++il) {
            const auto & ly = phys_layers_[static_cast<size_t>(il % LP)];
            run_layer_batch(il, ly, pos_, B, ba_.h_b.data());
            if (((il + 1) % LP) == 0 && (il + 1) < L && !cfg_.skip_loop_final_norm) {
                norm_batch(B, ba_.h_b.data(), output_norm_f32_.data(), ba_.h_b.data());
            }
        }
        norm_batch(B, ba_.h_b.data(), output_norm_f32_.data(), ba_.xn_b.data());
        pos_ += B;
        std::vector<const float *> h_ptrs(static_cast<size_t>(B));
        std::vector<float *> y_ptrs(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            const float * ht = ba_.xn_b.data() + static_cast<size_t>(t) * H;
            batch_hidden_[static_cast<size_t>(t)].assign(ht, ht + H);
            batch_logits_[static_cast<size_t>(t)].resize(static_cast<size_t>(cfg_.n_vocab));
            h_ptrs[static_cast<size_t>(t)] = ht;
            y_ptrs[static_cast<size_t>(t)] = batch_logits_[static_cast<size_t>(t)].data();
        }
        if (H > 0 && static_cast<size_t>(H) <= last_hidden_.size()) {
            std::memcpy(last_hidden_.data(), ba_.xn_b.data() + static_cast<size_t>(B - 1) * H, static_cast<size_t>(H) * sizeof(float));
        }
        compute_lm_head_batch(h_ptrs.data(), B, y_ptrs.data());
        logits_ = batch_logits_[static_cast<size_t>(B - 1)];
        pool_->end_active();
    }

private:
    struct NbSlotHeader {
        char     magic[8];
        uint32_t version;
        uint32_t n_layer;
        uint32_t n_embd;
        uint32_t n_head_kv;
        uint32_t head_dim;
        uint32_t n_vocab;
        uint32_t pos;
        uint32_t n_cached_ids;
        uint32_t k8v4;
        uint64_t model_sig;
    };

    struct PhysLayer {
        const TensorInfo * attn_norm = nullptr;
        const TensorInfo * wq = nullptr;
        const TensorInfo * wk = nullptr;
        const TensorInfo * wv = nullptr;
        const TensorInfo * wo = nullptr;
        const TensorInfo * ffn_norm = nullptr;
        const TensorInfo * wgate = nullptr;
        const TensorInfo * wup = nullptr;
        const TensorInfo * wdown = nullptr;
        std::vector<float> attn_norm_f32;
        std::vector<float> ffn_norm_f32;
        nanbeige_tarkh_detail::TarkhLinear f_wq, f_wk, f_wv, f_wo;
        nanbeige_tarkh_detail::TarkhLinear f_wgate, f_wup, f_wdown;
    };

    struct KvLayer {
        static constexpr int kMsa2Blk = 16;
        static constexpr int kMsa2Comp = 4;
        static constexpr int kMsa2SinkBlk = 2;
        static constexpr int kMsa2LocalBlk = 16;

        int max_ctx = 0;
        int cap_ctx = 0;
        int n_kv = 0;
        int head_dim = 0;
        int n_blk = 0;
        bool v_q4 = false;
        bool use_msa2 = false;
        bool sparse_only = false;
        std::vector<BlockQ8_0> k_q8;
        std::vector<BlockQ8_0> v_q8;
        std::vector<BlockQ4_0> v_q4_buf;
        std::vector<QuestLandmark> k_quest;
        BinKvIndex binkv;

        void init(int max_c, int init_c, int nkv, int dh, bool use_k8v4, bool sparse_idx = false, bool use_binkv = false) {
            max_ctx = max_c;
            cap_ctx = 0;
            n_kv = nkv;
            head_dim = dh;
            n_blk = dh / 32;
            v_q4 = use_k8v4;
            use_msa2 = (!use_binkv) && sparse_idx && (dh == 128);
            sparse_only = false;
            k_q8.clear();
            v_q8.clear();
            v_q4_buf.clear();
            k_quest.clear();
            if (use_binkv) binkv.init(max_c, init_c, nkv, dh);
            else           binkv.clear();
            grow(std::max(1, std::min(max_c, init_c)));
        }

        // MFlashKV-Edge sparse-only mode: zero K/V RAM buffers (managed by MFlashKvStore),
        // keeping only the lazy-growing 1-bit BinKV index in RAM!
        void init_sparse_only(int max_c, int init_c, int nkv, int dh, bool use_k8v4, bool use_binkv) {
            max_ctx = max_c;
            cap_ctx = 0;
            n_kv = nkv;
            head_dim = dh;
            n_blk = dh / 32;
            v_q4 = use_k8v4;
            use_msa2 = false;
            sparse_only = true;
            std::vector<BlockQ8_0>().swap(k_q8);
            std::vector<BlockQ8_0>().swap(v_q8);
            std::vector<BlockQ4_0>().swap(v_q4_buf);
            std::vector<QuestLandmark>().swap(k_quest);
            const int c0 = std::max(1, std::min(max_c, init_c));
            if (use_binkv) binkv.init(max_c, c0, nkv, dh);
            else           binkv.clear();
            cap_ctx = c0;
        }

        void grow(int target_ctx) {
            const int clamped = std::min(max_ctx, target_ctx);
            if (clamped <= cap_ctx) return;
            if (!sparse_only) {
                const size_t n_elem = static_cast<size_t>(clamped) * n_kv * n_blk;
                k_q8.reserve(n_elem);
                k_q8.resize(n_elem);
                if (v_q4) {
                    v_q4_buf.reserve(n_elem);
                    v_q4_buf.resize(n_elem);
                } else {
                    v_q8.reserve(n_elem);
                    v_q8.resize(n_elem);
                }
                if (use_msa2) {
                    const size_t n_qblks = static_cast<size_t>((clamped + kMsa2Blk - 1) / kMsa2Blk + 1);
                    k_quest.reserve(n_qblks * static_cast<size_t>(n_kv));
                    k_quest.resize(n_qblks * static_cast<size_t>(n_kv));
                }
            }
            if (binkv.n_words > 0) {
                binkv.grow(clamped);
            }
            cap_ctx = clamped;
        }

        BlockQ8_0 * k_ptr(int p, int hk) { return k_q8.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        const BlockQ8_0 * k_ptr(int p, int hk) const { return k_q8.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        BlockQ8_0 * v_ptr(int p, int hk) { return v_q8.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        const BlockQ8_0 * v_ptr(int p, int hk) const { return v_q8.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        BlockQ4_0 * v4_ptr(int p, int hk) { return v_q4_buf.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        const BlockQ4_0 * v4_ptr(int p, int hk) const { return v_q4_buf.data() + (static_cast<size_t>(p) * n_kv + hk) * n_blk; }
        QuestLandmark & quest_lm(int blk, int hk) { return k_quest[static_cast<size_t>(blk) * n_kv + hk]; }
        const QuestLandmark & quest_lm(int blk, int hk) const { return k_quest[static_cast<size_t>(blk) * n_kv + hk]; }

        // Exact 16-token Quest Min/Max Bounding-Box Landmark (ZERO post-RoPE AvgPool cancellation, 2.06x less RAM!)
        void update_k_idx_window(int kv_pos) {
            if (!use_msa2 || kv_pos < kMsa2Blk - 1 || (kv_pos & (kMsa2Blk - 1)) != (kMsa2Blk - 1) || head_dim != 128) return;
            const int blk = kv_pos >> 4;
            const int t0 = blk << 4;
            alignas(64) float mn[128], mx[128];
            for (int hk = 0; hk < n_kv; ++hk) {
                for (int i = 0; i < 128; ++i) { mn[i] = 1e30f; mx[i] = -1e30f; }
                for (int dt = 0; dt < kMsa2Blk; ++dt) {
                    const BlockQ8_0 * row = k_ptr(t0 + dt, hk);
                    for (int b = 0; b < 4; ++b) {
                        const float d = fp16_to_fp32(row[b].d);
                        float * dst_mn = mn + b * 32;
                        float * dst_mx = mx + b * 32;
                        const int8_t * qs = row[b].qs;
                        for (int j = 0; j < 32; ++j) {
                            const float v = static_cast<float>(qs[j]) * d;
                            if (v < dst_mn[j]) dst_mn[j] = v;
                            if (v > dst_mx[j]) dst_mx[j] = v;
                        }
                    }
                }
                quest_landmark_from_minmax(mn, mx, quest_lm(blk, hk));
            }
        }
    };

    struct BatchArena {
        int cap_B = 0;
        std::vector<float> h_b, xn_b, q_b, k_b, v_b, aout_b, out_b, g_b, u_b;
        std::vector<float> rope_ct, rope_st;
        std::vector<BlockQ8_0> q8;
        std::vector<BlockQ8_K> q8k;
        std::vector<PreQ8_0_32> pre32;
        std::vector<const float *> xf_ptrs;
        std::vector<const BlockQ8_0 *> q8_ptrs;
        std::vector<const BlockQ8_K *> q8k_ptrs;
        std::vector<const PreQ8_0_32 *> pre32_ptrs;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        std::vector<PreQ8_0_32_Pair> pre32_pairs;
        std::vector<const PreQ8_0_32_Pair *> pre32_pair_ptrs;
        std::vector<BlockQ8_K_Pair> q8k_pairs;
        std::vector<const BlockQ8_K_Pair *> q8k_pair_ptrs;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        std::vector<PreQ8_0_32> pre32_blk;
        bool pre32_blk_ready = false;
#endif
        std::vector<float *> y_ptrs, y2_ptrs, y3_ptrs;
    };

    static inline bool needs_q8k(TensorType t) {
        return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K;
    }

    static void load_norm_f32(const TensorInfo * t, std::vector<float> & dst) {
        const int n = static_cast<int>(t->ne[0]);
        dst.resize(static_cast<size_t>(n));
        if (t->type == TensorType::F32) {
            std::memcpy(dst.data(), t->data, static_cast<size_t>(n) * sizeof(float));
        } else {
            dequant_row(*t, 0, dst.data());
        }
    }

    void load_config() {
        cfg_.n_embd = static_cast<int>(gguf_->get_u32("nanbeige.embedding_length", 3072));
        cfg_.n_ff = static_cast<int>(gguf_->get_u32("nanbeige.feed_forward_length", 10752));
        cfg_.n_layer_phys = static_cast<int>(gguf_->get_u32("nanbeige.block_count", 22));
        cfg_.num_loops = std::max(1, static_cast<int>(gguf_->get_u32("nanbeige.num_loops", 1)));
        cfg_.n_layer = cfg_.n_layer_phys * cfg_.num_loops;
        cfg_.skip_loop_final_norm = gguf_->get_bool("nanbeige.skip_loop_final_norm", false);
        cfg_.n_head = static_cast<int>(gguf_->get_u32("nanbeige.attention.head_count", 48));
        cfg_.n_head_kv = static_cast<int>(gguf_->get_u32("nanbeige.attention.head_count_kv", 8));
        cfg_.head_dim = static_cast<int>(gguf_->get_u32("nanbeige.attention.key_length", cfg_.n_embd / cfg_.n_head));
        cfg_.n_rot = static_cast<int>(gguf_->get_u32("nanbeige.rope.dimension_count", cfg_.head_dim));
        cfg_.rope_theta = gguf_->get_f32("nanbeige.rope.freq_base", 120000000.0f);
        cfg_.rms_eps = gguf_->get_f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5f);
        cfg_.max_ctx = (opts_.max_ctx > 0) ? opts_.max_ctx : 4096;
    }

    void load_tensors() {
        tok_embd_ = &gguf_->require("token_embd.weight");
        output_norm_ = &gguf_->require("output_norm.weight");
        output_ = gguf_->find("output.weight");
        if (!output_) output_ = tok_embd_;
        cfg_.n_vocab = static_cast<int>(output_->ne[1]);
        load_norm_f32(output_norm_, output_norm_f32_);

        phys_layers_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        for (int i = 0; i < cfg_.n_layer_phys; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            auto & ly = phys_layers_[static_cast<size_t>(i)];
            ly.attn_norm = &gguf_->require(p + "attn_norm.weight");
            ly.wq        = &gguf_->require(p + "attn_q.weight");
            ly.wk        = &gguf_->require(p + "attn_k.weight");
            ly.wv        = &gguf_->require(p + "attn_v.weight");
            ly.wo        = &gguf_->require(p + "attn_output.weight");
            ly.ffn_norm  = &gguf_->require(p + "ffn_norm.weight");
            ly.wgate     = &gguf_->require(p + "ffn_gate.weight");
            ly.wup       = &gguf_->require(p + "ffn_up.weight");
            ly.wdown     = &gguf_->require(p + "ffn_down.weight");
            load_norm_f32(ly.attn_norm, ly.attn_norm_f32);
            load_norm_f32(ly.ffn_norm, ly.ffn_norm_f32);
        }
    }

    void load_tarkh_config(const std::string & dir) {
        const std::string cfg_path = dir + "/config.json";
        qc::tarkh::JsonValue parsed_root;
        const qc::tarkh::JsonValue * root_ptr = nullptr;
        if (tarkh_file_.has_embedded_file("config.json")) {
            parsed_root = qc::tarkh::JsonParser(tarkh_file_.embedded_file("config.json")).parse();
            root_ptr = &parsed_root;
        } else if (nanbeige_tarkh_detail::file_exists(cfg_path)) {
            const std::string text = nanbeige_tarkh_detail::read_text_file(cfg_path);
            parsed_root = qc::tarkh::JsonParser(text).parse();
            root_ptr = &parsed_root;
        } else {
            const qc::tarkh::JsonValue * jmod = tarkh_file_.meta_json().find("model");
            const qc::tarkh::JsonValue * jcfg = jmod ? jmod->find("config") : nullptr;
            if (!jcfg || !jcfg->is_object()) {
                throw std::runtime_error("Nanbeige TARKH: missing config.json next to model.tarkh (" + cfg_path + ")");
            }
            root_ptr = jcfg;
        }
        const qc::tarkh::JsonValue & root = *root_ptr;
        const qc::tarkh::JsonValue * jtc = root.find("text_config");
        const qc::tarkh::JsonValue & tc = (jtc && jtc->is_object()) ? *jtc : root;

        auto get_i = [&](const char * k, int def) -> int {
            if (const auto * v = tc.find(k); v && v->is_int()) return static_cast<int>(v->ival);
            if (const auto * v = root.find(k); v && v->is_int()) return static_cast<int>(v->ival);
            return def;
        };
        auto get_f = [&](const char * k, float def) -> float {
            if (const auto * v = tc.find(k); v && v->is_number()) return static_cast<float>(v->as_double());
            if (const auto * v = root.find(k); v && v->is_number()) return static_cast<float>(v->as_double());
            return def;
        };
        auto get_b = [&](const char * k, bool def) -> bool {
            if (const auto * v = tc.find(k); v && v->is_bool()) return v->bval;
            if (const auto * v = root.find(k); v && v->is_bool()) return v->bval;
            return def;
        };

        cfg_.n_embd = get_i("hidden_size", 3072);
        cfg_.n_ff = get_i("intermediate_size", 10752);
        cfg_.n_layer_phys = get_i("num_hidden_layers", 22);
        int n_loops = std::max(1, get_i("num_loops", 1));
        if (const auto * jlw = tc.find("loop_loss_weights"); jlw && jlw->is_array() && !jlw->arr.empty()) {
            n_loops = static_cast<int>(jlw->arr.size()) + 1;
        }
        cfg_.num_loops = n_loops;
        cfg_.n_layer = cfg_.n_layer_phys * cfg_.num_loops;
        cfg_.skip_loop_final_norm = get_b("skip_loop_final_norm", false);
        cfg_.n_head = get_i("num_attention_heads", 48);
        cfg_.n_head_kv = get_i("num_key_value_heads", cfg_.n_head);
        cfg_.head_dim = get_i("head_dim", cfg_.n_embd / std::max(1, cfg_.n_head));
        cfg_.n_rot = cfg_.head_dim;
        cfg_.rope_theta = get_f("rope_theta", 120000000.0f);
        cfg_.rms_eps = get_f("rms_norm_eps", 1e-5f);
        cfg_.n_vocab = get_i("vocab_size", 166144);
        const int model_max_pos = std::max(1, get_i("max_position_embeddings", 524288));
        cfg_.max_ctx = (opts_.max_ctx > 0) ? std::min(opts_.max_ctx, model_max_pos) : std::min(4096, model_max_pos);
    }

    void load_tarkh_weights() {
        const auto & nms = tarkh_file_.names();
        const std::string layers_pfx = !nms.layers.empty() ? nms.layers : std::string("model.layers.");
        const std::string emb_name = !nms.embedding.empty() ? nms.embedding : std::string("model.embed_tokens.weight");
        const std::string head_name = !nms.head.empty() ? nms.head : std::string("lm_head.weight");

        std::string model_pfx = "model.";
        if (layers_pfx.size() >= 7 && layers_pfx.substr(layers_pfx.size() - 7) == "layers.") {
            model_pfx = layers_pfx.substr(0, layers_pfx.size() - 7);
        }
        const std::string norm_name = model_pfx + "norm.weight";

        tarkh_embed_.bind(tarkh_file_, emb_name);
        tarkh_embed_.madvise_random();
        if (tarkh_embed_.dim != cfg_.n_embd) {
            throw std::runtime_error("Nanbeige TARKH: embed_tokens dim mismatch");
        }

        if (tarkh_file_.has_tensor(head_name)) {
            tarkh_lm_head_.bind(tarkh_file_, head_name, -1, cfg_.n_embd, /*allow_exact_i8=*/false);
        } else {
            tarkh_lm_head_.bind(tarkh_file_, emb_name, -1, cfg_.n_embd, /*allow_exact_i8=*/false);
        }
        if (cfg_.n_vocab <= 0 || cfg_.n_vocab > tarkh_lm_head_.N) {
            cfg_.n_vocab = tarkh_lm_head_.N;
        }
        tarkh_exact_head_idx_.build(tarkh_lm_head_, pool_);

        output_norm_f32_ = tarkh_file_.decode_rotated_f32(norm_name);
        if (static_cast<int>(output_norm_f32_.size()) != cfg_.n_embd) {
            throw std::runtime_error("Nanbeige TARKH: model.norm.weight size mismatch");
        }

        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        phys_layers_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        for (int i = 0; i < cfg_.n_layer_phys; ++i) {
            const std::string p = layers_pfx + std::to_string(i) + ".";
            auto & ly = phys_layers_[static_cast<size_t>(i)];
            ly.attn_norm_f32 = tarkh_file_.decode_rotated_f32(p + "input_layernorm.weight");
            ly.ffn_norm_f32  = tarkh_file_.decode_rotated_f32(p + "post_attention_layernorm.weight");
            if (static_cast<int>(ly.attn_norm_f32.size()) != cfg_.n_embd ||
                static_cast<int>(ly.ffn_norm_f32.size()) != cfg_.n_embd) {
                throw std::runtime_error("Nanbeige TARKH: layernorm size mismatch at layer " + std::to_string(i));
            }
            ly.f_wq.bind(tarkh_file_, p + "self_attn.q_proj.weight", q_dim, cfg_.n_embd);
            ly.f_wk.bind(tarkh_file_, p + "self_attn.k_proj.weight", kv_dim, cfg_.n_embd);
            ly.f_wv.bind(tarkh_file_, p + "self_attn.v_proj.weight", kv_dim, cfg_.n_embd);
            ly.f_wo.bind(tarkh_file_, p + "self_attn.o_proj.weight", cfg_.n_embd, q_dim);
            ly.f_wgate.bind(tarkh_file_, p + "mlp.gate_proj.weight", cfg_.n_ff, cfg_.n_embd);
            ly.f_wup.bind(tarkh_file_, p + "mlp.up_proj.weight", cfg_.n_ff, cfg_.n_embd);
            ly.f_wdown.bind(tarkh_file_, p + "mlp.down_proj.weight", cfg_.n_embd, cfg_.n_ff);
        }
        attach_tarkh_vk_prefill(vk_tarkh_active_ ? &vk_ : nullptr);
    }

    void init_vk_tarkh_prefill() {
        vk_tarkh_active_ = false;
        vk_gpu_name_.clear();
        const std::string mode = normalize_compute_mode(opts_.compute_mode);
        if (mode == "cpu" || AdrenoVk::env_vk_disabled()) {
            if (vk_.available()) vk_.shutdown();
            return;
        }
        if (vk_.init(/*create_compute_pipelines=*/true, opts_.vk_fp32)) {
            vk_gpu_name_ = vk_.device_name();
            if (vk_.tarkh_ready() && (mode == "hybrid" || vk_.has_mobile_uma_prefill())) {
                vk_tarkh_active_ = true;
            } else {
                vk_.shutdown();
            }
        }
    }

    void attach_tarkh_vk_prefill(AdrenoVk * vk_ptr) {
        tarkh_lm_head_.vk_prefill = vk_ptr;
        for (auto & ly : phys_layers_) {
            ly.f_wq.vk_prefill = vk_ptr;
            ly.f_wk.vk_prefill = vk_ptr;
            ly.f_wv.vk_prefill = vk_ptr;
            ly.f_wo.vk_prefill = vk_ptr;
            ly.f_wgate.vk_prefill = vk_ptr;
            ly.f_wup.vk_prefill = vk_ptr;
            ly.f_wdown.vk_prefill = vk_ptr;
        }
    }

    const qc::tarkh::QuantInputA8 * tarkh_get_a8(const nanbeige_tarkh_detail::TarkhLinear & W,
                                               const float * x, int & n_cached) {
        if (!W.uses_a8()) return nullptr;
        const bool need_2d = W.needs_tvq2d();
        const bool need_hbcq = W.needs_hbcq();
        for (int i = 0; i < n_cached; ++i) {
            auto & s = tarkh_a8_cache_[i];
            if (s.K == W.K && s.rot_in == W.rot_in &&
                s.sign_in_bits == W.sign_in_bits && s.perm_in_ptr == W.perm_in_ptr) {
                if (need_2d) qc::tarkh::ensure_tvq2d(s.xq);
                if (need_hbcq) qc::tarkh::ensure_hbcq_lut(s.xq);
                return &s.xq;
            }
        }
        const int slot = (n_cached < 4) ? n_cached++ : 3;
        auto & s = tarkh_a8_cache_[slot];
        s.K = W.K;
        s.rot_in = W.rot_in;
        s.sign_in_bits = W.sign_in_bits;
        s.perm_in_ptr = W.perm_in_ptr;
        qc::tarkh::quantize_a8_tvq(x, W.K, W.rot_in, W.sign_in_bits, W.perm_in_ptr, W.perm_in_is_u16, need_2d, s.xq, need_hbcq);
        return &s.xq;
    }

    void tarkh_proj_1(const nanbeige_tarkh_detail::TarkhLinear & W, const float * x, float * y,
                     int & n_cached) {
        if (const qc::tarkh::QuantInputA8 * xq = tarkh_get_a8(W, x, n_cached)) {
            W.matvec_preq(*xq, x, y, pool_);
        } else {
            W.matvec_f32(x, y, pool_);
        }
    }

    const qc::tarkh::QuantInputA8 * tarkh_get_a8_batch(const nanbeige_tarkh_detail::TarkhLinear & W,
                                                     int B, const float * X, int x_stride, int & n_cached) {
        if (!W.uses_a8()) return nullptr;
        const bool need_2d = W.needs_tvq2d();
        const bool need_hbcq = W.needs_hbcq();
        for (int i = 0; i < n_cached; ++i) {
            auto & s = tarkh_a8_batch_cache_[i];
            if (s.B == B && s.K == W.K && s.rot_in == W.rot_in &&
                s.sign_in_bits == W.sign_in_bits && s.perm_in_ptr == W.perm_in_ptr) {
                if (need_2d) {
                    for (int t = 0; t < B; ++t) qc::tarkh::ensure_tvq2d(s.xqs[static_cast<size_t>(t)]);
                }
                if (need_hbcq) {
                    for (int t = 0; t < B; ++t) qc::tarkh::ensure_hbcq_lut(s.xqs[static_cast<size_t>(t)]);
                }
                return s.xqs.data();
            }
        }
        const int slot = (n_cached < 4) ? n_cached++ : 3;
        auto & s = tarkh_a8_batch_cache_[slot];
        s.K = W.K;
        s.rot_in = W.rot_in;
        s.sign_in_bits = W.sign_in_bits;
        s.perm_in_ptr = W.perm_in_ptr;
        s.B = B;
        if (static_cast<int>(s.xqs.size()) < B) s.xqs.resize(static_cast<size_t>(B));
        auto do_q = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                qc::tarkh::quantize_a8_tvq(X + static_cast<size_t>(t) * static_cast<size_t>(x_stride),
                                          W.K, W.rot_in, W.sign_in_bits,
                                          W.perm_in_ptr, W.perm_in_is_u16, need_2d,
                                          s.xqs[static_cast<size_t>(t)], need_hbcq);
            }
        };
        if (pool_ && pool_->n_threads() > 1 && B >= 2) {
            pool_->parallel_steal(B, 1, do_q);
        } else {
            do_q(0, B);
        }
        return s.xqs.data();
    }

    void tarkh_proj_batch(const nanbeige_tarkh_detail::TarkhLinear & W, int B,
                         const float * X, int x_stride, float * Y, int y_stride, int & n_cached) {
        if (static_cast<int>(tarkh_xs_tmp_.size()) < B) tarkh_xs_tmp_.resize(static_cast<size_t>(B));
        if (static_cast<int>(tarkh_ys_tmp_.size()) < B) tarkh_ys_tmp_.resize(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            tarkh_xs_tmp_[static_cast<size_t>(t)] = X + static_cast<size_t>(t) * static_cast<size_t>(x_stride);
            tarkh_ys_tmp_[static_cast<size_t>(t)] = Y + static_cast<size_t>(t) * static_cast<size_t>(y_stride);
        }
        if (const qc::tarkh::QuantInputA8 * xqs = tarkh_get_a8_batch(W, B, X, x_stride, n_cached)) {
            W.matmul_batch_preq(xqs, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), pool_);
        } else {
            W.matmul_batch_f32(tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), pool_);
        }
    }

    void init_rope() {
        const int half = cfg_.n_rot / 2;
        rope_inv_freq_.resize(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i) {
            rope_inv_freq_[static_cast<size_t>(i)] =
                1.0 / std::pow(static_cast<double>(cfg_.rope_theta), (2.0 * i) / static_cast<double>(cfg_.n_rot));
        }
    }

    void ensure_kv_capacity(int needed_pos) {
        if (needed_pos <= kv_cap_) return;
        int target = std::max(1, kv_cap_);
        while (target < needed_pos && target < cfg_.max_ctx) {
            const int doubled = (target <= cfg_.max_ctx / 2) ? (target * 2) : cfg_.max_ctx;
            target = std::min(cfg_.max_ctx, std::max(doubled, target + 2048));
        }
        target = std::min(cfg_.max_ctx, std::max(target, needed_pos));
        if (target <= kv_cap_) return;
        const size_t before_bytes = kv_ram_bytes();
        if (use_paged_kv_) {
            for (auto & bk : binkv_paged_) {
                if (bk.n_words > 0) bk.grow(target);
            }
        } else {
            for (auto & kv : kv_caches_) kv.grow(target);
        }
        const int prev_cap = kv_cap_;
        kv_cap_ = target;
        publish_kv_ram_bytes();
        const size_t after_bytes = kv_ram_bytes();
        std::fprintf(stderr, "[kv-grow] nanbeige KV %d -> %d / %d tok (%s, +%.1f MiB, total=%.1f MiB)\n",
                     prev_cap, kv_cap_, cfg_.max_ctx,
                     use_mflash_kv_ ? "MFlash-BinKV" : (use_paged_kv_ ? "Paged-BinKV" : "FullRAM"),
                     static_cast<double>(after_bytes > before_bytes ? (after_bytes - before_bytes) : 0u) / 1048576.0,
                     static_cast<double>(after_bytes) / 1048576.0);
        std::fflush(stderr);
    }

    bool init_mflash_kv_if_enabled() {
        use_mflash_kv_ = false;
        mflash_blk_select_ = read_mflash_blk_select_env();
        mflash_decode_steps_ = 0;

        const int env_mf = read_mflash_kv_env();
        const bool explicit_off = (env_mf == 0) || opts_.kv_mflash_disable;
        const bool explicit_on  = (env_mf == 1) || opts_.kv_mflash;
        if (explicit_off) return false;

        if (!explicit_on) {
            const uint64_t total_ram_mib = (mem_total_at_load_mib_ > 0)
                ? static_cast<uint64_t>(mem_total_at_load_mib_)
                : (qc::read_quanta_pool_mem_info().total_bytes >> 20);
            // <=17 GiB covers all 8/12/16 GB mobile devices & Raspberry Pi 5 16 GB; 32+ GB stays Full-RAM.
            const bool low_ram = (total_ram_mib > 0 && total_ram_mib <= 17408ULL);
            const bool auto_on = low_ram && opts_.kv_binkv_q4 && cfg_.max_ctx >= 32768;
            if (!auto_on) return false;
        }

        // Lean hot pool targeting ~96 MiB across all 44 logical full-attention layers
        // (K8V4: 80 blks/L = 96.3 MiB, 1,280 hot tok/L; Q8_0: 64 blks/L = 99.0 MiB, 1,024 hot tok/L -> 0 disk I/O at 0.5K!).
        const size_t blk_stride = MFlashKvStore::compute_block_stride_bytes(cfg_.n_head_kv, cfg_.head_dim, opts_.kv_k8v4);
        const size_t target_bytes = 96u * 1024u * 1024u;
        const size_t denom = std::max<size_t>(1u, static_cast<size_t>(cfg_.n_layer) * blk_stride);
        int auto_hb = static_cast<int>((target_bytes + denom / 2u) / denom);
        auto_hb = std::max(32, std::min(512, ((auto_hb + 7) / 8) * 8));
        int hot_blks = auto_hb;
        if (opts_.kv_mflash_hot_blocks > 0 && opts_.kv_mflash_hot_blocks != MFlashKvStore::kDefaultHotBlocks) {
            hot_blks = opts_.kv_mflash_hot_blocks;
        }
        const int env_hb = read_mflash_hot_blocks_env();
        if (env_hb > 0) hot_blks = env_hb;

        kv_mflash_.init(cfg_.n_layer, cfg_.max_ctx, cfg_.n_head_kv, cfg_.head_dim, opts_.kv_k8v4,
                        hot_blks, opts_.kv_spill_dir, model_dir_);
        use_mflash_kv_ = true;
        kv_mflash_.print_startup_banner(mflash_blk_select_);

        mflash_step_sel_.resize(static_cast<size_t>(cfg_.n_head_kv));
        mflash_step_sel_ok_.assign(static_cast<size_t>(cfg_.n_head_kv), 0u);
        mflash_batch_sel_.resize(static_cast<size_t>(cfg_.n_head_kv));
        mflash_batch_sel_ok_.assign(static_cast<size_t>(cfg_.n_head_kv), 0u);
        mflash_blk_seen_.assign(static_cast<size_t>(kv_mflash_.blocks_per_layer_cap()), 0u);
        mflash_blk_seen_epoch_ = 0u;
        mflash_req_blks_.reserve(static_cast<size_t>(kv_mflash_.hot_blocks()));
        return true;
    }

    void rebuild_binkv_from_kv(int n_tokens) {
        if (n_tokens <= 0 || kv_caches_.empty() || !kv_caches_[0].binkv.enabled()) return;
        const int dh = cfg_.head_dim;
        const int Hkv = cfg_.n_head_kv;
        const int nb_d = dh / 32;
        std::vector<float> kf(static_cast<size_t>(dh));
        auto deq_q8 = [&](const BlockQ8_0 * src, float * dst) {
            for (int b = 0; b < nb_d; ++b) {
                const float d = fp16_to_fp32(src[b].d);
                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = static_cast<float>(src[b].qs[j]) * d;
            }
        };
        if (use_mflash_kv_) {
            const int n_blks = (n_tokens + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
            const int step_blks = std::max(1, kv_mflash_.hot_blocks());
            for (int il = 0; il < cfg_.n_layer; ++il) {
                auto & bk = kv_caches_[static_cast<size_t>(il)].binkv;
                for (int b0 = 0; b0 < n_blks; b0 += step_blks) {
                    const int b1 = std::min(n_blks, b0 + step_blks);
                    kv_mflash_.prefetch_block_range(il, b0, b1, pool_);
                    const int t0 = b0 << MFlashKvStore::kBlockShift;
                    const int t1 = std::min(n_tokens, b1 << MFlashKvStore::kBlockShift);
                    for (int t = t0; t < t1; ++t) {
                        for (int hk = 0; hk < Hkv; ++hk) {
                            deq_q8(kv_mflash_.k_ptr_resident(il, t, hk), kf.data());
                            bk.encode_and_store(t, hk, kf.data());
                        }
                    }
                }
            }
        } else {
            for (int il = 0; il < cfg_.n_layer; ++il) {
                auto & kv = kv_caches_[static_cast<size_t>(il)];
                for (int t = 0; t < n_tokens; ++t) {
                    for (int hk = 0; hk < Hkv; ++hk) {
                        deq_q8(kv.k_ptr(t, hk), kf.data());
                        kv.binkv.encode_and_store(t, hk, kf.data());
                    }
                }
            }
        }
    }

    void init_kv_and_scratch() {
        if (opts_.kv_binkv_q4) opts_.kv_binkv = true;
        if (opts_.kv_binkv && opts_.kv_sparse_k <= 0) opts_.kv_sparse_k = 256;
        // TARKH-MFlashKV-Edge v2 takes priority when auto-enabled or explicitly enabled!
        const bool mflash_on = init_mflash_kv_if_enabled();
        use_paged_kv_ = (!mflash_on) && !opts_.kv_spill_dir.empty();
        if (mflash_on) {
            // Lazy 8K -> 16K -> ... -> max_ctx BinKV index; full K/V lives in MFlashKvStore!
            kv_cap_ = std::max(1, std::min(cfg_.max_ctx, 8192));
            binkv_paged_.clear();
            kv_caches_.resize(static_cast<size_t>(cfg_.n_layer));
            for (int l = 0; l < cfg_.n_layer; ++l) {
                kv_caches_[static_cast<size_t>(l)].init_sparse_only(
                    cfg_.max_ctx, kv_cap_, cfg_.n_head_kv, cfg_.head_dim, opts_.kv_k8v4, opts_.kv_binkv);
            }
        } else if (use_paged_kv_) {
            kv_caches_.clear();
            kv_cap_ = std::max(1, std::min(cfg_.max_ctx, 8192));
            std::vector<bool> is_swa(static_cast<size_t>(cfg_.n_layer), false);
            const int hot_toks = std::max(
                PagedKvStore::kPageSize,
                opts_.kv_ram_hot_tokens > 0
                    ? std::min(cfg_.max_ctx, opts_.kv_ram_hot_tokens)
                    : std::min(cfg_.max_ctx, 8192));
            kv_paged_.init(cfg_.n_layer, is_swa, cfg_.max_ctx, 0,
                           cfg_.n_head_kv, cfg_.head_dim, opts_.kv_spill_dir,
                           hot_toks, opts_.kv_cold_q4, /*enable_quest=*/false);
            if (opts_.kv_binkv) {
                binkv_paged_.resize(static_cast<size_t>(cfg_.n_layer));
                for (int l = 0; l < cfg_.n_layer; ++l) {
                    binkv_paged_[static_cast<size_t>(l)].init(cfg_.max_ctx, kv_cap_, cfg_.n_head_kv, cfg_.head_dim);
                }
            } else {
                binkv_paged_.clear();
            }
        } else {
            // Grow-on-demand KV cache: Nanbeige4.3-3B has 44 logical full-attention layers (~71.5 KiB/tok K8V4).
            // Starting at min(max_ctx, 2048) uses ~157 MiB instead of 9.8 GiB at 128K ctx, preventing mobile OOM!
            kv_cap_ = std::max(1, std::min(cfg_.max_ctx, 2048));
            binkv_paged_.clear();
            kv_caches_.resize(static_cast<size_t>(cfg_.n_layer));
            for (int l = 0; l < cfg_.n_layer; ++l) {
                kv_caches_[static_cast<size_t>(l)].init(cfg_.max_ctx, kv_cap_, cfg_.n_head_kv, cfg_.head_dim,
                                                        opts_.kv_k8v4, opts_.kv_sparse_k > 0 && l >= 2, opts_.kv_binkv);
            }
        }
        publish_kv_ram_bytes();
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        const int max_k = std::max({H, FF, q_dim});

        h_.resize(static_cast<size_t>(H));
        xn_.resize(static_cast<size_t>(H));
        q_.resize(static_cast<size_t>(q_dim));
        k_.resize(static_cast<size_t>(kv_dim));
        v_.resize(static_cast<size_t>(kv_dim));
        aout_.resize(static_cast<size_t>(q_dim));
        tmp_h_.resize(static_cast<size_t>(H));
        fg_.resize(static_cast<size_t>(FF));
        fu_.resize(static_cast<size_t>(FF));
        last_hidden_.resize(static_cast<size_t>(H));
        logits_.resize(static_cast<size_t>(cfg_.n_vocab));

        if (!tarkh_mode_) {
            x_q8_.resize(static_cast<size_t>(max_k / 32 + 4));
            x_q8k_.resize(static_cast<size_t>(max_k / 256 + 4));
            x_pre32_.resize(static_cast<size_t>(max_k / 32 + 4));
        }
    }

    void ensure_batch_scratch(int B) {
        if (ba_.cap_B >= B) return;
        const int cap = std::max(B, 8);
        ba_.cap_B = cap;
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        const int max_k = std::max({H, FF, q_dim});

        ba_.h_b.resize(static_cast<size_t>(cap) * H);
        ba_.xn_b.resize(static_cast<size_t>(cap) * H);
        ba_.q_b.resize(static_cast<size_t>(cap) * q_dim);
        ba_.k_b.resize(static_cast<size_t>(cap) * kv_dim);
        ba_.v_b.resize(static_cast<size_t>(cap) * kv_dim);
        ba_.aout_b.resize(static_cast<size_t>(cap) * q_dim);
        ba_.out_b.resize(static_cast<size_t>(cap) * H);
        ba_.g_b.resize(static_cast<size_t>(cap) * FF);
        ba_.u_b.resize(static_cast<size_t>(cap) * FF);
        ba_.rope_ct.resize(static_cast<size_t>(cap) * 128);
        ba_.rope_st.resize(static_cast<size_t>(cap) * 128);
        if (!tarkh_mode_) {
            ba_.q8.resize(static_cast<size_t>(cap) * (max_k / 32 + 4));
            ba_.q8k.resize(static_cast<size_t>(cap) * (max_k / 256 + 4));
            ba_.pre32.resize(static_cast<size_t>(cap) * (max_k / 32 + 4));
            ba_.xf_ptrs.resize(static_cast<size_t>(cap));
            ba_.q8_ptrs.resize(static_cast<size_t>(cap));
            ba_.q8k_ptrs.resize(static_cast<size_t>(cap));
            ba_.pre32_ptrs.resize(static_cast<size_t>(cap));
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            const int np_cap = (cap + 1) / 2;
            ba_.pre32_pairs.resize(static_cast<size_t>(np_cap) * (max_k / 32 + 4));
            ba_.pre32_pair_ptrs.resize(static_cast<size_t>(np_cap));
            ba_.q8k_pairs.resize(static_cast<size_t>(np_cap) * (max_k / 256 + 4));
            ba_.q8k_pair_ptrs.resize(static_cast<size_t>(np_cap));
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            ba_.pre32_blk.resize(static_cast<size_t>(8) * (max_k / 32 + 4));
            ba_.pre32_blk_ready = false;
#endif
            ba_.y_ptrs.resize(static_cast<size_t>(cap));
            ba_.y2_ptrs.resize(static_cast<size_t>(cap));
            ba_.y3_ptrs.resize(static_cast<size_t>(cap));
        }
    }

    void pack_weights() {
        std::vector<const TensorInfo *> q4k_list, q40_list, q6k_list;
        auto consider = [&](const TensorInfo * t) {
            if (!t) return;
            const int rows = static_cast<int>(t->ne[1]);
            const int cols = static_cast<int>(t->ne[0]);
            if (t->type == TensorType::Q4_K && rows >= 4 && (cols & 255) == 0) {
                q4k_list.push_back(t);
            } else if (t->type == TensorType::Q4_0 && rows >= 4 && (cols & 31) == 0) {
                q40_list.push_back(t);
            } else if (t->type == TensorType::Q6_K && rows >= 4 && (cols & 255) == 0) {
                q6k_list.push_back(t);
            }
        };
        for (const auto & ly : phys_layers_) {
            consider(ly.wq); consider(ly.wk); consider(ly.wv); consider(ly.wo);
            consider(ly.wgate); consider(ly.wup); consider(ly.wdown);
        }
        const bool codec_sliced = (BpeTokenizer::parse_codec_mask(opts_.codec_spec) != BpeTokenizer::kScriptFull);
        const bool defer_head_to_codec = codec_sliced || (opts_.hot_head_tau > 0.0f && output_ && output_->type == TensorType::Q6_K);
        if (opts_.pack_lm_head && !defer_head_to_codec) consider(output_);
        if (opts_.vk_lock) vk_slab_pool_.init(true);
        auto try_vk_alloc = [&](size_t bytes) -> void * {
            if (!opts_.vk_lock || !vk_slab_pool_.vk_active()) return nullptr;
            return vk_slab_pool_.alloc_vk_only(bytes, 64, bytes);
        };

        pool_->begin_active();
        for (const TensorInfo * t : q4k_list) {
            const int rows = static_cast<int>(t->ne[1]), cols = static_cast<int>(t->ne[0]);
            PackedQ4_K pk;
            if (void * vkp = try_vk_alloc(PackedQ4_K::required_bytes(rows, cols))) pk.attach_external(vkp, rows, cols);
            else pk.allocate(rows, cols);
            const int ng = (rows + 3) / 4;
            pool_->parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) pk.pack_row_group(*t, g * 4);
            });
            gguf_->drop_tensor_page_cache(*t);
            packed_q4k_.emplace(t, std::move(pk));
        }
        for (const TensorInfo * t : q40_list) {
            const int rows = static_cast<int>(t->ne[1]), cols = static_cast<int>(t->ne[0]);
            PackedQ4_0 pk;
            if (void * vkp = try_vk_alloc(PackedQ4_0::required_bytes(rows, cols, 32))) pk.attach_external(vkp, rows, cols, 32);
            else pk.allocate(rows, cols, 32);
            const int ng = (rows + 3) / 4;
            pool_->parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) pk.pack_row_group(*t, g * 4);
            });
            gguf_->drop_tensor_page_cache(*t);
            packed_q40_.emplace(t, std::move(pk));
        }
        for (const TensorInfo * t : q6k_list) {
            const int rows = static_cast<int>(t->ne[1]), cols = static_cast<int>(t->ne[0]);
            PackedQ6_K pk;
            if (void * vkp = try_vk_alloc(PackedQ6_K::required_bytes(rows, cols))) pk.attach_external(vkp, rows, cols);
            else pk.allocate(rows, cols);
            const int ng = (rows + 3) / 4;
            pool_->parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) pk.pack_row_group(*t, g * 4);
            });
            gguf_->drop_tensor_page_cache(*t);
            packed_q6k_.emplace(t, std::move(pk));
        }
        pool_->end_active();
    }

    const PackedQ4_K * find_q4k(const TensorInfo * t) const {
        auto it = packed_q4k_.find(t);
        return (it == packed_q4k_.end()) ? nullptr : &it->second;
    }
    const PackedQ4_0 * find_q40(const TensorInfo * t) const {
        auto it = packed_q40_.find(t);
        return (it == packed_q40_.end()) ? nullptr : &it->second;
    }
    const PackedQ6_K * find_q6k(const TensorInfo * t) const {
        auto it = packed_q6k_.find(t);
        return (it == packed_q6k_.end()) ? nullptr : &it->second;
    }

    static inline float silu_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return x;
        return x / (1.0f + std::exp(-x));
    }

#if defined(__aarch64__)
    static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
        const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        const float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
        float32x4_t p = vdupq_n_f32(1.3888889e-3f);
        p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
        return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
    }
    static inline float32x4_t neon_silu_f32x4(float32x4_t x) {
        const float32x4_t en = neon_exp_f32x4(vnegq_f32(x));
        return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), en));
    }
#endif

    static inline void rmsnorm_1d(const float * x, const float * w, float * out, int n, float eps) {
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            const float32x4_t a0 = vld1q_f32(x + i +  0), a1 = vld1q_f32(x + i +  4);
            const float32x4_t a2 = vld1q_f32(x + i +  8), a3 = vld1q_f32(x + i + 12);
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        const float32x4_t vinv = vdupq_n_f32(inv);
        i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(out + i +  0, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  0), vinv), vld1q_f32(w + i +  0)));
            vst1q_f32(out + i +  4, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  4), vinv), vld1q_f32(w + i +  4)));
            vst1q_f32(out + i +  8, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  8), vinv), vld1q_f32(w + i +  8)));
            vst1q_f32(out + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
        }
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#else
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
    }

    static inline void add_inplace(float * dst, const float * src, int n) {
#if defined(__aarch64__)
        int i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(dst + i +  0, vaddq_f32(vld1q_f32(dst + i +  0), vld1q_f32(src + i +  0)));
            vst1q_f32(dst + i +  4, vaddq_f32(vld1q_f32(dst + i +  4), vld1q_f32(src + i +  4)));
            vst1q_f32(dst + i +  8, vaddq_f32(vld1q_f32(dst + i +  8), vld1q_f32(src + i +  8)));
            vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
        }
        for (; i < n; ++i) dst[i] += src[i];
#else
        for (int i = 0; i < n; ++i) dst[i] += src[i];
#endif
    }

    // Interleaved RoPE (pairs (2i, 2i+1), double-prec angles for 120M theta) for GGUF weights.
    void apply_rope_norm_head(float * head, const float * ct, const float * st) const {
        const int half = cfg_.n_rot / 2;
        for (int i = 0; i < half; ++i) {
            const float x0 = head[2 * i + 0];
            const float x1 = head[2 * i + 1];
            const float c = ct[i], s = st[i];
            head[2 * i + 0] = x0 * c - x1 * s;
            head[2 * i + 1] = x0 * s + x1 * c;
        }
    }

    // Split-half RoPE (pairs (i, i + n_rot/2), matching HF Nanbeige rotate_half) for TARKH weights.
    void apply_rope_neox_head(float * head, const float * ct, const float * st) const {
        const int half = cfg_.n_rot / 2;
        for (int i = 0; i < half; ++i) {
            const float x0 = head[i];
            const float x1 = head[i + half];
            const float c = ct[i], s = st[i];
            head[i]        = x0 * c - x1 * s;
            head[i + half] = x1 * c + x0 * s;
        }
    }

    inline void apply_rope_head(float * head, const float * ct, const float * st) const {
        if (tarkh_mode_) apply_rope_neox_head(head, ct, st);
        else            apply_rope_norm_head(head, ct, st);
    }

    void compute_rope_sincos(int pos, float * ct, float * st) const {
        const int half = cfg_.n_rot / 2;
        const double pd = static_cast<double>(pos);
        for (int i = 0; i < half; ++i) {
            const double ang = pd * rope_inv_freq_[static_cast<size_t>(i)];
            ct[i] = static_cast<float>(std::cos(ang));
            st[i] = static_cast<float>(std::sin(ang));
        }
    }

    void prep_x_1(const float * x, int k, bool want_q8k, bool want_q8, bool want_pre32) {
        if (want_q8k) quantize_q8_K(x, x_q8k_.data(), k);
        if (want_q8) {
            quantize_q8_0(x, x_q8_.data(), k);
            if (want_pre32) prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), k);
        } else if (want_pre32) {
            quantize_pre32_direct(x, x_pre32_.data(), k);
        }
    }

    inline void mv_sub_1(const TensorInfo & w, const PackedQ4_K * pk4k, const PackedQ4_0 * pk40,
                         const PackedQ6_K * pk6k, int r0, int r1, const float * xf, float * dst) const {
        if (pk4k) {
            matvec_packed_q4_K(*pk4k, r0, r1, x_q8k_.data(), dst);
        } else if (pk6k) {
            matvec_packed_q6_K(*pk6k, r0, r1, x_q8k_.data(), dst);
        } else if (pk40) {
            matvec_packed_q4_0_pre(*pk40, r0, r1, x_pre32_.data(), dst);
        } else {
            matvec_rows(w.type, w.data, w.row_bytes(), static_cast<int>(w.ne[0]),
                        r0, r1, xf, x_q8_.data(), x_q8k_.data(), dst);
        }
    }

    void matvec_1_parallel(const TensorInfo & w, const float * x, float * dst) {
        const int k = static_cast<int>(w.ne[0]), m = static_cast<int>(w.ne[1]);
        const PackedQ4_K * pk4k = (w.type == TensorType::Q4_K) ? find_q4k(&w) : nullptr;
        const PackedQ4_0 * pk40 = (w.type == TensorType::Q4_0) ? find_q40(&w) : nullptr;
        const PackedQ6_K * pk6k = (w.type == TensorType::Q6_K) ? find_q6k(&w) : nullptr;
        const bool is_f32 = (w.type == TensorType::F32);
        const bool is_q8k = needs_q8k(w.type);
        prep_x_1(x, k, is_q8k, !is_f32 && !is_q8k && !pk40, pk40 != nullptr);
        const int grain = (m >= 2048) ? 64 : ((m >= 512) ? 32 : 16);
        pool_->parallel_steal(m, grain, [&](int r0, int r1) {
            mv_sub_1(w, pk4k, pk40, pk6k, r0, r1, x, dst);
        });
    }

    void matvec_pair_1_fused(const TensorInfo & w1, const TensorInfo & w2, const float * x, float * y1, float * y2) {
        const int k = static_cast<int>(w1.ne[0]);
        const int m1 = static_cast<int>(w1.ne[1]), m2 = static_cast<int>(w2.ne[1]);
        const PackedQ4_K * pk1k = (w1.type == TensorType::Q4_K) ? find_q4k(&w1) : nullptr;
        const PackedQ4_K * pk2k = (w2.type == TensorType::Q4_K) ? find_q4k(&w2) : nullptr;
        const PackedQ4_0 * pk10 = (w1.type == TensorType::Q4_0) ? find_q40(&w1) : nullptr;
        const PackedQ4_0 * pk20 = (w2.type == TensorType::Q4_0) ? find_q40(&w2) : nullptr;
        const PackedQ6_K * pk16 = (w1.type == TensorType::Q6_K) ? find_q6k(&w1) : nullptr;
        const PackedQ6_K * pk26 = (w2.type == TensorType::Q6_K) ? find_q6k(&w2) : nullptr;
        const bool wq8k = needs_q8k(w1.type) || needs_q8k(w2.type);
        const bool wq8  = (!needs_q8k(w1.type) && w1.type != TensorType::F32 && !pk10) ||
                          (!needs_q8k(w2.type) && w2.type != TensorType::F32 && !pk20);
        prep_x_1(x, k, wq8k, wq8, pk10 != nullptr || pk20 != nullptr);
        pool_->parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
            if (r0 < m1) mv_sub_1(w1, pk1k, pk10, pk16, r0, std::min(r1, m1), x, y1);
            if (r1 > m1) mv_sub_1(w2, pk2k, pk20, pk26, std::max(0, r0 - m1), r1 - m1, x, y2);
        });
    }

    void matvec_qkv_1_fused(const TensorInfo & wq, const TensorInfo & wk, const TensorInfo & wv,
                            const float * x, float * yq, float * yk, float * yv) {
        const int k = static_cast<int>(wq.ne[0]);
        const int mq = static_cast<int>(wq.ne[1]), mk = static_cast<int>(wk.ne[1]), mv = static_cast<int>(wv.ne[1]);
        const PackedQ4_K * pqk = (wq.type == TensorType::Q4_K) ? find_q4k(&wq) : nullptr;
        const PackedQ4_K * pkk = (wk.type == TensorType::Q4_K) ? find_q4k(&wk) : nullptr;
        const PackedQ4_K * pvk = (wv.type == TensorType::Q4_K) ? find_q4k(&wv) : nullptr;
        const PackedQ4_0 * pq0 = (wq.type == TensorType::Q4_0) ? find_q40(&wq) : nullptr;
        const PackedQ4_0 * pk0 = (wk.type == TensorType::Q4_0) ? find_q40(&wk) : nullptr;
        const PackedQ4_0 * pv0 = (wv.type == TensorType::Q4_0) ? find_q40(&wv) : nullptr;
        const PackedQ6_K * pq6 = (wq.type == TensorType::Q6_K) ? find_q6k(&wq) : nullptr;
        const PackedQ6_K * pk6 = (wk.type == TensorType::Q6_K) ? find_q6k(&wk) : nullptr;
        const PackedQ6_K * pv6 = (wv.type == TensorType::Q6_K) ? find_q6k(&wv) : nullptr;
        const bool wq8k = needs_q8k(wq.type) || needs_q8k(wk.type) || needs_q8k(wv.type);
        const bool wq8  = (!needs_q8k(wq.type) && wq.type != TensorType::F32 && !pq0) ||
                          (!needs_q8k(wk.type) && wk.type != TensorType::F32 && !pk0) ||
                          (!needs_q8k(wv.type) && wv.type != TensorType::F32 && !pv0);
        prep_x_1(x, k, wq8k, wq8, pq0 != nullptr || pk0 != nullptr || pv0 != nullptr);
        pool_->parallel_steal(mq + mk + mv, 64, [&](int r0, int r1) {
            if (r0 < mq) mv_sub_1(wq, pqk, pq0, pq6, r0, std::min(r1, mq), x, yq);
            if (r1 > mq && r0 < mq + mk) mv_sub_1(wk, pkk, pk0, pk6, std::max(0, r0 - mq), std::min(r1 - mq, mk), x, yk);
            if (r1 > mq + mk) mv_sub_1(wv, pvk, pv0, pv6, std::max(0, r0 - mq - mk), r1 - mq - mk, x, yv);
        });
    }

    inline void quant_one_tok(int t, const float * xt, int k, bool want_q8k, bool want_q8, bool want_pre32) {
        const int nb32 = k / 32;
        const int nbk = k / 256;
        ba_.xf_ptrs[t] = xt;
        ba_.q8_ptrs[t] = nullptr;
        ba_.q8k_ptrs[t] = nullptr;
        ba_.pre32_ptrs[t] = nullptr;
        if (want_q8k) {
            BlockQ8_K * qp = ba_.q8k.data() + static_cast<size_t>(t) * nbk;
            quantize_q8_K(xt, qp, k);
            ba_.q8k_ptrs[t] = qp;
        }
        if (want_q8) {
            BlockQ8_0 * qp = ba_.q8.data() + static_cast<size_t>(t) * nb32;
            quantize_q8_0(xt, qp, k);
            ba_.q8_ptrs[t] = qp;
            if (want_pre32) {
                PreQ8_0_32 * pp = ba_.pre32.data() + static_cast<size_t>(t) * nb32;
                prepare_q8_0_32(qp, pp, k);
                ba_.pre32_ptrs[t] = pp;
            }
        } else if (want_pre32) {
            PreQ8_0_32 * pp = ba_.pre32.data() + static_cast<size_t>(t) * nb32;
            quantize_pre32_direct(xt, pp, k);
            ba_.pre32_ptrs[t] = pp;
        }
    }

    inline void pack_pair_k(int kp, int B, int cols, bool want_q8k, bool want_pre32) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        if (B < 2) return;
        const int p0 = 2 * kp;
        const int p1 = (p0 + 1 < B) ? (p0 + 1) : p0;
        if (want_pre32) {
            const int nb32 = cols / 32;
            PreQ8_0_32_Pair * dst = ba_.pre32_pairs.data() + static_cast<size_t>(kp) * nb32;
            pack_pre32_pair_i8mm(nb32, ba_.pre32_ptrs[p0], ba_.pre32_ptrs[p1], dst);
            ba_.pre32_pair_ptrs[kp] = dst;
        }
        if (want_q8k) {
            const int nbk = cols / 256;
            BlockQ8_K_Pair * dst = ba_.q8k_pairs.data() + static_cast<size_t>(kp) * nbk;
            pack_q8k_pair_i8mm(nbk, ba_.q8k_ptrs[p0], ba_.q8k_ptrs[p1], dst);
            ba_.q8k_pair_ptrs[kp] = dst;
        }
#else
        (void)kp; (void)B; (void)cols; (void)want_q8k; (void)want_pre32;
#endif
    }

    inline void finalize_pre32_blk(int B, int cols, bool want_pre32) {
#if defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
        if (want_pre32 && B >= 2 && B <= 8) {
            pack_pre32_blk_dotprod(cols / 32, ba_.pre32_ptrs.data(), B, ba_.pre32_blk.data());
            ba_.pre32_blk_ready = true;
        } else {
            ba_.pre32_blk_ready = false;
        }
#else
        (void)B; (void)cols; (void)want_pre32;
#endif
    }

    void prep_x_batch(int B, const float * X, int x_stride, int k, bool want_q8k, bool want_q8, bool want_pre32) {
        const int np = (B + 1) / 2;
        auto do_pairs = [&](int k0, int k1) {
            for (int kp = k0; kp < k1; ++kp) {
                const int t0 = 2 * kp;
                quant_one_tok(t0, X + static_cast<size_t>(t0) * x_stride, k, want_q8k, want_q8, want_pre32);
                if (t0 + 1 < B) {
                    quant_one_tok(t0 + 1, X + static_cast<size_t>(t0 + 1) * x_stride, k, want_q8k, want_q8, want_pre32);
                }
                pack_pair_k(kp, B, k, want_q8k, want_pre32);
            }
        };
        if (np >= 2) pool_->parallel_steal(np, 1, do_pairs);
        else do_pairs(0, np);
        finalize_pre32_blk(B, k, want_pre32);
    }

    inline void mv_sub_batch(const TensorInfo & w, const PackedQ4_K * pk4k, const PackedQ4_0 * pk40,
                             const PackedQ6_K * pk6k, int B, int r0, int r1, float * const * y_ptrs) const {
        if (pk4k) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            matvec_packed_q4_K_batch_pairs(*pk4k, r0, r1, ba_.q8k_ptrs.data(), ba_.q8k_pair_ptrs.data(), B, y_ptrs);
#else
            matvec_packed_q4_K_batch(*pk4k, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
#endif
        } else if (pk6k) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            matvec_packed_q6_K_batch_pairs(*pk6k, r0, r1, ba_.q8k_ptrs.data(), ba_.q8k_pair_ptrs.data(), B, y_ptrs);
#else
            matvec_packed_q6_K_batch(*pk6k, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
#endif
        } else if (pk40) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            matvec_packed_q4_0_pre_batch_pairs(*pk40, r0, r1, ba_.pre32_ptrs.data(), ba_.pre32_pair_ptrs.data(), B, y_ptrs);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            matvec_packed_q4_0_pre_batch_blk(*pk40, r0, r1, ba_.pre32_ptrs.data(),
                                             ba_.pre32_blk_ready ? ba_.pre32_blk.data() : nullptr, B, y_ptrs);
#else
            matvec_packed_q4_0_pre_batch(*pk40, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
#endif
        } else {
            const bool is_f32 = (w.type == TensorType::F32);
            const bool is_q8k = needs_q8k(w.type);
            matvec_rows_batch(w.type, w.data, w.row_bytes(), static_cast<int>(w.ne[0]),
                              r0, r1,
                              is_f32 ? ba_.xf_ptrs.data() : nullptr,
                              (!is_f32 && !is_q8k) ? ba_.q8_ptrs.data() : nullptr,
                              is_q8k ? ba_.q8k_ptrs.data() : nullptr,
                              B, y_ptrs);
        }
    }

    void matvec_batch_parallel(const TensorInfo & w, int B, const float * X, int x_stride, float * Y, int y_stride, bool x_prepped = false) {
        const int k = static_cast<int>(w.ne[0]), m = static_cast<int>(w.ne[1]);
        const PackedQ4_K * pk4k = (w.type == TensorType::Q4_K) ? find_q4k(&w) : nullptr;
        const PackedQ4_0 * pk40 = (w.type == TensorType::Q4_0) ? find_q40(&w) : nullptr;
        const PackedQ6_K * pk6k = (w.type == TensorType::Q6_K) ? find_q6k(&w) : nullptr;
        const bool is_f32 = (w.type == TensorType::F32);
        const bool is_q8k = needs_q8k(w.type);
        if (!x_prepped) prep_x_batch(B, X, x_stride, k, is_q8k, !is_f32 && !is_q8k && !pk40, pk40 != nullptr);
        for (int t = 0; t < B; ++t) ba_.y_ptrs[t] = Y + static_cast<size_t>(t) * y_stride;
        const int grain = (m >= 2048) ? 64 : ((m >= 512) ? 32 : 16);
        pool_->parallel_steal(m, grain, [&](int r0, int r1) {
            mv_sub_batch(w, pk4k, pk40, pk6k, B, r0, r1, ba_.y_ptrs.data());
        });
    }

    void matvec_pair_batch_fused(const TensorInfo & w1, const TensorInfo & w2, int B,
                                 const float * X, int x_stride, float * Y1, int y1_stride, float * Y2, int y2_stride, bool x_prepped = false) {
        const int k = static_cast<int>(w1.ne[0]);
        const int m1 = static_cast<int>(w1.ne[1]), m2 = static_cast<int>(w2.ne[1]);
        const PackedQ4_K * pk1k = (w1.type == TensorType::Q4_K) ? find_q4k(&w1) : nullptr;
        const PackedQ4_K * pk2k = (w2.type == TensorType::Q4_K) ? find_q4k(&w2) : nullptr;
        const PackedQ4_0 * pk10 = (w1.type == TensorType::Q4_0) ? find_q40(&w1) : nullptr;
        const PackedQ4_0 * pk20 = (w2.type == TensorType::Q4_0) ? find_q40(&w2) : nullptr;
        const PackedQ6_K * pk16 = (w1.type == TensorType::Q6_K) ? find_q6k(&w1) : nullptr;
        const PackedQ6_K * pk26 = (w2.type == TensorType::Q6_K) ? find_q6k(&w2) : nullptr;
        const bool wq8k = needs_q8k(w1.type) || needs_q8k(w2.type);
        const bool wq8  = (!needs_q8k(w1.type) && w1.type != TensorType::F32 && !pk10) ||
                          (!needs_q8k(w2.type) && w2.type != TensorType::F32 && !pk20);
        if (!x_prepped) prep_x_batch(B, X, x_stride, k, wq8k, wq8, pk10 != nullptr || pk20 != nullptr);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Y1 + static_cast<size_t>(t) * y1_stride;
            ba_.y2_ptrs[t] = Y2 + static_cast<size_t>(t) * y2_stride;
        }
        pool_->parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
            if (r0 < m1) mv_sub_batch(w1, pk1k, pk10, pk16, B, r0, std::min(r1, m1), ba_.y_ptrs.data());
            if (r1 > m1) mv_sub_batch(w2, pk2k, pk20, pk26, B, std::max(0, r0 - m1), r1 - m1, ba_.y2_ptrs.data());
        });
    }

    void matvec_qkv_batch_fused(const TensorInfo & wq, const TensorInfo & wk, const TensorInfo & wv, int B,
                                const float * X, int x_stride,
                                float * Yq, int yq_stride, float * Yk, int yk_stride, float * Yv, int yv_stride, bool x_prepped = false) {
        const int k = static_cast<int>(wq.ne[0]);
        const int mq = static_cast<int>(wq.ne[1]), mk = static_cast<int>(wk.ne[1]), mv = static_cast<int>(wv.ne[1]);
        const PackedQ4_K * pqk = (wq.type == TensorType::Q4_K) ? find_q4k(&wq) : nullptr;
        const PackedQ4_K * pkk = (wk.type == TensorType::Q4_K) ? find_q4k(&wk) : nullptr;
        const PackedQ4_K * pvk = (wv.type == TensorType::Q4_K) ? find_q4k(&wv) : nullptr;
        const PackedQ4_0 * pq0 = (wq.type == TensorType::Q4_0) ? find_q40(&wq) : nullptr;
        const PackedQ4_0 * pk0 = (wk.type == TensorType::Q4_0) ? find_q40(&wk) : nullptr;
        const PackedQ4_0 * pv0 = (wv.type == TensorType::Q4_0) ? find_q40(&wv) : nullptr;
        const PackedQ6_K * pq6 = (wq.type == TensorType::Q6_K) ? find_q6k(&wq) : nullptr;
        const PackedQ6_K * pk6 = (wk.type == TensorType::Q6_K) ? find_q6k(&wk) : nullptr;
        const PackedQ6_K * pv6 = (wv.type == TensorType::Q6_K) ? find_q6k(&wv) : nullptr;
        const bool wq8k = needs_q8k(wq.type) || needs_q8k(wk.type) || needs_q8k(wv.type);
        const bool wq8  = (!needs_q8k(wq.type) && wq.type != TensorType::F32 && !pq0) ||
                          (!needs_q8k(wk.type) && wk.type != TensorType::F32 && !pk0) ||
                          (!needs_q8k(wv.type) && wv.type != TensorType::F32 && !pv0);
        if (!x_prepped) prep_x_batch(B, X, x_stride, k, wq8k, wq8, pq0 != nullptr || pk0 != nullptr || pv0 != nullptr);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Yq + static_cast<size_t>(t) * yq_stride;
            ba_.y2_ptrs[t] = Yk + static_cast<size_t>(t) * yk_stride;
            ba_.y3_ptrs[t] = Yv + static_cast<size_t>(t) * yv_stride;
        }
        pool_->parallel_steal(mq + mk + mv, 64, [&](int r0, int r1) {
            if (r0 < mq) mv_sub_batch(wq, pqk, pq0, pq6, B, r0, std::min(r1, mq), ba_.y_ptrs.data());
            if (r1 > mq && r0 < mq + mk) mv_sub_batch(wk, pkk, pk0, pk6, B, std::max(0, r0 - mq), std::min(r1 - mq, mk), ba_.y2_ptrs.data());
            if (r1 > mq + mk) mv_sub_batch(wv, pvk, pv0, pv6, B, std::max(0, r0 - mq - mk), r1 - mq - mk, ba_.y3_ptrs.data());
        });
    }

    void norm_batch(int B, const float * src, const float * w, float * dst) {
        const int H = cfg_.n_embd;
        auto do_n = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                rmsnorm_1d(src + static_cast<size_t>(t) * H, w, dst + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
            }
        };
        if (B >= 4) pool_->parallel_steal(B, 1, do_n);
        else do_n(0, B);
    }

    // Online GQA Attention over KV cache for 1 token at position `pos` (shared KV scan across all gqa=6 Q heads!)
    void run_gqa_attn_1(KvLayer & kv, int pos, const float * q_all, float * aout) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.head_dim;
        const int gqa = nh / nkv;
        const int seq_len = pos + 1;
        const int nb_d = dh / 32;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

        pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
            alignas(64) BlockQ8_0 qq[8][8];
            float dq[8][8];
            alignas(64) float acc[8][256];
            float m[8], se[8];
            for (int hk = hk0; hk < hk1; ++hk) {
                const int hbase = hk * gqa;
                for (int g = 0; g < gqa; ++g) {
                    const float * qh = q_all + static_cast<size_t>(hbase + g) * dh;
                    quantize_q8_0(qh, qq[g], dh);
                    for (int b = 0; b < nb_d; ++b) dq[g][b] = fp16_to_fp32(qq[g][b].d) * scale;
                    std::memset(acc[g], 0, static_cast<size_t>(dh) * sizeof(float));
                    m[g] = -1e30f;
                    se[g] = 0.0f;
                }
                auto attend_t = [&](int t) {
                    const BlockQ8_0 * kp = kv.k_ptr(t, hk);
                    float sc[8];
                    if (gqa == 6) {
                        dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        float d0 = 0.0f, d1 = 0.0f;
                        dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[4], qq[5], qq[4], qq[5],
                                            dq[4], dq[5], dq[4], dq[5], sc[4], sc[5], d0, d1);
                    } else if (gqa == 4) {
                        dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                    } else {
                        for (int g = 0; g < gqa; ++g) sc[g] = dot_q8_0_q8_0_1r(dh, kp, qq[g]) * scale;
                    }
                    float w[8];
                    bool any_w = false;
                    for (int g = 0; g < gqa; ++g) {
                        if (sc[g] > m[g]) {
                            const float rs = fast_exp_neg(m[g] - sc[g]);
                            se[g] = std::fmaf(se[g], rs, 1.0f);
                            scale_f32_inplace(acc[g], dh, rs);
                            m[g] = sc[g];
                            w[g] = 1.0f;
                            any_w = true;
                        } else if (sc[g] > m[g] - 16.0f) {
                            w[g] = fast_exp_neg(sc[g] - m[g]);
                            se[g] += w[g];
                            any_w = true;
                        } else {
                            w[g] = 0.0f;
                        }
                    }
                    if (!any_w) return;
                    if (!kv.v_q4) {
                        const BlockQ8_0 * vp = kv.v_ptr(t, hk);
                        if (gqa == 6) {
                            accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                            if (w[4] > 0.0f) accum_q8_0_v(acc[4], vp, dh, w[4]);
                            if (w[5] > 0.0f) accum_q8_0_v(acc[5], vp, dh, w[5]);
                        } else if (gqa == 4) {
                            accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                        } else {
                            for (int g = 0; g < gqa; ++g) if (w[g] > 0.0f) accum_q8_0_v(acc[g], vp, dh, w[g]);
                        }
                    } else {
                        const BlockQ4_0 * vp4 = kv.v4_ptr(t, hk);
                        alignas(64) float vf[256];
                        dequant_q4_0_blocks(vp4, vf, dh);
                        int ag[8];
                        float aw[8];
                        int na = 0;
                        for (int g = 0; g < gqa; ++g) {
                            if (w[g] > 0.0f) { ag[na] = g; aw[na] = w[g]; ++na; }
                        }
                        int k = 0;
                        for (; k + 3 < na; k += 4) {
                            axpy_f32_4q(acc[ag[k + 0]], acc[ag[k + 1]], acc[ag[k + 2]], acc[ag[k + 3]],
                                        vf, dh, aw[k + 0], aw[k + 1], aw[k + 2], aw[k + 3]);
                        }
                        for (; k < na; ++k) axpy_f32_inplace(acc[ag[k]], vf, dh, aw[k]);
                    }
                };
                const int n_blocks = seq_len / KvLayer::kMsa2Blk;
                const int k_req_blks = (opts_.kv_sparse_k > 0) ? std::max(1, (opts_.kv_sparse_k + KvLayer::kMsa2Blk - 1) / KvLayer::kMsa2Blk) : 0;
                const int min_blocks = KvLayer::kMsa2SinkBlk + KvLayer::kMsa2LocalBlk + k_req_blks;
                if (kv.binkv.enabled() && opts_.kv_sparse_k > 0 &&
                    seq_len > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k) {
                    static thread_local std::vector<int> tl_binkv_sel;
                    static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                    if (static_cast<int>(tl_q_bk.size()) < gqa) tl_q_bk.resize(static_cast<size_t>(gqa));
                    const int bnw = kv.binkv.n_words;
                    for (int g = 0; g < gqa; ++g) {
                        binkv_encode_query_q8(q_all + static_cast<size_t>(hbase + g) * dh, dh, tl_q_bk[static_cast<size_t>(g)], opts_.kv_binkv_q4);
                    }
                    if (binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                       tl_q_bk.data(), gqa, dh, bnw, seq_len, opts_.kv_sparse_k, tl_binkv_sel)) {
                        for (int t : tl_binkv_sel) attend_t(t);
                    } else {
                        for (int t = 0; t < seq_len; ++t) attend_t(t);
                    }
                } else if (opts_.kv_sparse_k > 0 && kv.use_msa2 && n_blocks > min_blocks) {
                    const int mid_start = KvLayer::kMsa2SinkBlk;
                    const int mid_end = n_blocks - KvLayer::kMsa2LocalBlk;
                    const int n_mid = mid_end - mid_start;
                    const int k_keep = std::min(k_req_blks, n_mid);
                    QuestQueryPre1 qpre[8];
                    for (int g = 0; g < gqa; ++g) {
                        prepare_quest_query_1q(q_all + static_cast<size_t>(hbase + g) * dh, qpre[g]);
                    }
                    static thread_local std::vector<uint32_t> tl_packed;
                    static thread_local std::vector<int> tl_sel;
                    static thread_local std::vector<float> tl_scores;
                    float rmax[8];
                    for (int g = 0; g < gqa; ++g) rmax[g] = -1e30f;
                    tl_scores.resize(static_cast<size_t>(n_mid) * static_cast<size_t>(gqa));
                    auto eval_blk = [&](int blk, float * dst_row) {
                        const QuestLandmark & lm = kv.quest_lm(blk, hk);
                        int g = 0;
                        for (; g + 3 < gqa; g += 4) {
                            float u0, u1, u2, u3;
                            quest_block_ub_4q_sdot_vec(lm, qpre[g], qpre[g + 1], qpre[g + 2], qpre[g + 3], u0, u1, u2, u3);
                            u0 *= scale; u1 *= scale; u2 *= scale; u3 *= scale;
                            if (dst_row) { dst_row[g] = u0; dst_row[g + 1] = u1; dst_row[g + 2] = u2; dst_row[g + 3] = u3; }
                            if (u0 > rmax[g])     rmax[g]     = u0;
                            if (u1 > rmax[g + 1]) rmax[g + 1] = u1;
                            if (u2 > rmax[g + 2]) rmax[g + 2] = u2;
                            if (u3 > rmax[g + 3]) rmax[g + 3] = u3;
                        }
                        for (; g < gqa; ++g) {
                            const float u = quest_block_ub_1q_sdot(lm, qpre[g]) * scale;
                            if (dst_row) dst_row[g] = u;
                            if (u > rmax[g]) rmax[g] = u;
                        }
                    };
                    for (int blk = 0; blk < mid_start; ++blk) eval_blk(blk, nullptr);
                    for (int blk = mid_end; blk < n_blocks; ++blk) eval_blk(blk, nullptr);
                    for (int idx = 0; idx < n_mid; ++idx) {
                        eval_blk(mid_start + idx, tl_scores.data() + static_cast<size_t>(idx) * gqa);
                    }
                    tl_packed.resize(static_cast<size_t>(n_mid));
                    for (int idx = 0; idx < n_mid; ++idx) {
                        const float * row = tl_scores.data() + static_cast<size_t>(idx) * gqa;
                        float best = -65000.0f;
                        for (int g = 0; g < gqa; ++g) {
                            const float rel = row[g] - rmax[g];
                            if (rel > best) best = rel;
                        }
                        tl_packed[static_cast<size_t>(idx)] = pack_msa2_score_id(best, static_cast<uint16_t>(mid_start + idx));
                    }
                    std::nth_element(tl_packed.begin(), tl_packed.begin() + k_keep, tl_packed.end(), std::greater<uint32_t>());
                    tl_sel.resize(static_cast<size_t>(k_keep));
                    for (int i = 0; i < k_keep; ++i) tl_sel[static_cast<size_t>(i)] = static_cast<int>(tl_packed[static_cast<size_t>(i)] & 0xFFFFu);
                    std::sort(tl_sel.begin(), tl_sel.end());
                    for (int t = 0; t < KvLayer::kMsa2SinkBlk * KvLayer::kMsa2Blk; ++t) attend_t(t);
                    for (int blk : tl_sel) {
                        const int t0 = blk * KvLayer::kMsa2Blk;
                        for (int dt = 0; dt < KvLayer::kMsa2Blk; ++dt) attend_t(t0 + dt);
                    }
                    for (int t = mid_end * KvLayer::kMsa2Blk; t < seq_len; ++t) attend_t(t);
                } else {
                    for (int t = 0; t < seq_len; ++t) attend_t(t);
                }
                for (int g = 0; g < gqa; ++g) {
                    const float inv_e = 1.0f / std::max(se[g], 1e-12f);
                    float * oh = aout + static_cast<size_t>(hbase + g) * dh;
                    for (int i = 0; i < dh; ++i) oh[i] = acc[g][i] * inv_e;
                }
            }
        });
    }

    // Opt-in SSD/UFS paged GQA Attention for 1 token (active ONLY when --kv-spill-dir is passed!)
    void run_gqa_attn_1_paged(int kv_idx, int pos, const float * q_all, float * aout) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.head_dim;
        const int gqa = nh / nkv;
        const int seq_len = pos + 1;
        const int nb_d = dh / 32;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

        pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
            alignas(64) BlockQ8_0 qq[8][8];
            float dq[8][8];
            alignas(64) float acc[8][256];
            float m[8], se[8];
            for (int hk = hk0; hk < hk1; ++hk) {
                const int hbase = hk * gqa;
                for (int g = 0; g < gqa; ++g) {
                    const float * qh = q_all + static_cast<size_t>(hbase + g) * dh;
                    quantize_q8_0(qh, qq[g], dh);
                    for (int b = 0; b < nb_d; ++b) dq[g][b] = fp16_to_fp32(qq[g][b].d) * scale;
                    std::memset(acc[g], 0, static_cast<size_t>(dh) * sizeof(float));
                    m[g] = -1e30f;
                    se[g] = 0.0f;
                }
                const bool use_bk_p = (kv_idx < static_cast<int>(binkv_paged_.size()) &&
                                       binkv_paged_[static_cast<size_t>(kv_idx)].enabled() &&
                                       opts_.kv_sparse_k > 0 &&
                                       seq_len > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k);
                if (use_bk_p) {
                    static thread_local std::vector<int> tl_sel_p;
                    static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                    if (static_cast<int>(tl_q_bk.size()) < gqa) tl_q_bk.resize(static_cast<size_t>(gqa));
                    const auto & bk = binkv_paged_[static_cast<size_t>(kv_idx)];
                    const int bnw = bk.n_words;
                    for (int g = 0; g < gqa; ++g) {
                        binkv_encode_query_q8(q_all + static_cast<size_t>(hbase + g) * dh, dh, tl_q_bk[static_cast<size_t>(g)], opts_.kv_binkv_q4);
                    }
                    if (binkv_select_topk_tokens_group(bk.head_bits(hk), bk.head_meta(hk),
                                                       tl_q_bk.data(), gqa, dh, bnw, seq_len, opts_.kv_sparse_k, tl_sel_p)) {
                        for (int t : tl_sel_p) {
                            const int pg = t >> PagedKvStore::kPageShift;
                            const bool is_q4 = kv_paged_.is_page_q4(kv_idx, pg);
                            float sc[8];
                            if (!is_q4) {
                                const BlockQ8_0 * kp = kv_paged_.k_ptr(kv_idx, t, hk);
                                if (gqa == 6) {
                                    dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                                        dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                                    float d0 = 0.0f, d1 = 0.0f;
                                    dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[4], qq[5], qq[4], qq[5],
                                                        dq[4], dq[5], dq[4], dq[5], sc[4], sc[5], d0, d1);
                                } else if (gqa == 4) {
                                    dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                                        dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                                } else {
                                    for (int g = 0; g < gqa; ++g) sc[g] = dot_q8_0_q8_0_1r(dh, kp, qq[g]) * scale;
                                }
                            } else {
                                const BlockQ4_0 * kp4 = kv_paged_.k_ptr_q4(kv_idx, t, hk);
                                for (int g = 0; g < gqa; ++g) sc[g] = dot_q4_0_q8_0_1r(dh, kp4, qq[g]) * scale;
                            }
                            float w[8];
                            bool any_w = false;
                            for (int g = 0; g < gqa; ++g) {
                                if (sc[g] > m[g]) {
                                    const float rs = fast_exp_neg(m[g] - sc[g]);
                                    se[g] = std::fmaf(se[g], rs, 1.0f);
                                    scale_f32_inplace(acc[g], dh, rs);
                                    m[g] = sc[g]; w[g] = 1.0f; any_w = true;
                                } else if (sc[g] > m[g] - 16.0f) {
                                    w[g] = fast_exp_neg(sc[g] - m[g]);
                                    se[g] += w[g]; any_w = true;
                                } else {
                                    w[g] = 0.0f;
                                }
                            }
                            if (!any_w) continue;
                            if (!is_q4) {
                                const BlockQ8_0 * vp = kv_paged_.v_ptr(kv_idx, t, hk);
                                if (gqa == 6) {
                                    accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                                    if (w[4] > 0.0f) accum_q8_0_v(acc[4], vp, dh, w[4]);
                                    if (w[5] > 0.0f) accum_q8_0_v(acc[5], vp, dh, w[5]);
                                } else if (gqa == 4) {
                                    accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                                } else {
                                    for (int g = 0; g < gqa; ++g) if (w[g] > 0.0f) accum_q8_0_v(acc[g], vp, dh, w[g]);
                                }
                            } else {
                                alignas(64) float vf[256];
                                dequant_q4_0_blocks(kv_paged_.v_ptr_q4(kv_idx, t, hk), vf, dh);
                                for (int g = 0; g < gqa; ++g) if (w[g] > 0.0f) axpy_f32_inplace(acc[g], vf, dh, w[g]);
                            }
                        }
                        for (int g = 0; g < gqa; ++g) {
                            const float inv_e = 1.0f / std::max(se[g], 1e-12f);
                            float * oh = aout + static_cast<size_t>(hbase + g) * dh;
                            for (int i = 0; i < dh; ++i) oh[i] = acc[g][i] * inv_e;
                        }
                        continue;
                    }
                }
                for (int t0 = 0; t0 < seq_len; ) {
                    const int pg = t0 >> PagedKvStore::kPageShift;
                    const int off = t0 & PagedKvStore::kPageMask;
                    const int chunk = std::min(seq_len - t0, PagedKvStore::kPageSize - off);
                    const bool is_q4 = kv_paged_.is_page_q4(kv_idx, pg);
                    if (!is_q4) {
                        const BlockQ8_0 * kp = kv_paged_.k_page_head(kv_idx, pg, hk) + static_cast<size_t>(off) * nb_d;
                        const BlockQ8_0 * vp = kv_paged_.v_page_head(kv_idx, pg, hk) + static_cast<size_t>(off) * nb_d;
                        for (int dt = 0; dt < chunk; ++dt, kp += nb_d, vp += nb_d) {
                            float sc[8];
                            if (gqa == 6) {
                                dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                                    dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                                float d0 = 0.0f, d1 = 0.0f;
                                dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[4], qq[5], qq[4], qq[5],
                                                    dq[4], dq[5], dq[4], dq[5], sc[4], sc[5], d0, d1);
                            } else if (gqa == 4) {
                                dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                                    dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                            } else {
                                for (int g = 0; g < gqa; ++g) sc[g] = dot_q8_0_q8_0_1r(dh, kp, qq[g]) * scale;
                            }
                            float w[8];
                            bool any_w = false;
                            for (int g = 0; g < gqa; ++g) {
                                if (sc[g] > m[g]) {
                                    const float rs = fast_exp_neg(m[g] - sc[g]);
                                    se[g] = std::fmaf(se[g], rs, 1.0f);
                                    scale_f32_inplace(acc[g], dh, rs);
                                    m[g] = sc[g];
                                    w[g] = 1.0f;
                                    any_w = true;
                                } else if (sc[g] > m[g] - 16.0f) {
                                    w[g] = fast_exp_neg(sc[g] - m[g]);
                                    se[g] += w[g];
                                    any_w = true;
                                } else {
                                    w[g] = 0.0f;
                                }
                            }
                            if (!any_w) continue;
                            if (gqa == 6) {
                                accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                                if (w[4] > 0.0f) accum_q8_0_v(acc[4], vp, dh, w[4]);
                                if (w[5] > 0.0f) accum_q8_0_v(acc[5], vp, dh, w[5]);
                            } else if (gqa == 4) {
                                accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                            } else {
                                for (int g = 0; g < gqa; ++g) if (w[g] > 0.0f) accum_q8_0_v(acc[g], vp, dh, w[g]);
                            }
                        }
                    } else {
                        const BlockQ4_0 * kp4 = kv_paged_.k_page_head_q4(kv_idx, pg, hk) + static_cast<size_t>(off) * nb_d;
                        const BlockQ4_0 * vp4 = kv_paged_.v_page_head_q4(kv_idx, pg, hk) + static_cast<size_t>(off) * nb_d;
                        for (int dt = 0; dt < chunk; ++dt, kp4 += nb_d, vp4 += nb_d) {
                            float sc[8];
                            for (int g = 0; g < gqa; ++g) sc[g] = dot_q4_0_q8_0_1r(dh, kp4, qq[g]) * scale;
                            float w[8];
                            bool any_w = false;
                            for (int g = 0; g < gqa; ++g) {
                                if (sc[g] > m[g]) {
                                    const float rs = fast_exp_neg(m[g] - sc[g]);
                                    se[g] = std::fmaf(se[g], rs, 1.0f);
                                    scale_f32_inplace(acc[g], dh, rs);
                                    m[g] = sc[g];
                                    w[g] = 1.0f;
                                    any_w = true;
                                } else if (sc[g] > m[g] - 16.0f) {
                                    w[g] = fast_exp_neg(sc[g] - m[g]);
                                    se[g] += w[g];
                                    any_w = true;
                                } else {
                                    w[g] = 0.0f;
                                }
                            }
                            if (!any_w) continue;
                            alignas(64) float vf[256];
                            dequant_q4_0_blocks(vp4, vf, dh);
                            int ag[8];
                            float aw[8];
                            int na = 0;
                            for (int g = 0; g < gqa; ++g) {
                                if (w[g] > 0.0f) { ag[na] = g; aw[na] = w[g]; ++na; }
                            }
                            int k = 0;
                            for (; k + 3 < na; k += 4) {
                                axpy_f32_4q(acc[ag[k + 0]], acc[ag[k + 1]], acc[ag[k + 2]], acc[ag[k + 3]],
                                            vf, dh, aw[k + 0], aw[k + 1], aw[k + 2], aw[k + 3]);
                            }
                            for (; k < na; ++k) axpy_f32_inplace(acc[ag[k]], vf, dh, aw[k]);
                        }
                    }
                    t0 += chunk;
                }
                for (int g = 0; g < gqa; ++g) {
                    const float inv_e = 1.0f / std::max(se[g], 1e-12f);
                    float * oh = aout + static_cast<size_t>(hbase + g) * dh;
                    for (int i = 0; i < dh; ++i) oh[i] = acc[g][i] * inv_e;
                }
            }
        });
    }

    // ------------------------------------------------------------------------
    // TARKH-MFlashKV-Edge v2 Attention Helpers (16-Token 4K-Aligned Cold KV Store)
    // 0-ULP bit-exact parity with Full-RAM K8V4 and Q8_0 KV caches!
    // ------------------------------------------------------------------------
    uint32_t mflash_next_seen_epoch() noexcept {
        ++mflash_blk_seen_epoch_;
        if (mflash_blk_seen_epoch_ == 0u) {
            std::fill(mflash_blk_seen_.begin(), mflash_blk_seen_.end(), 0u);
            mflash_blk_seen_epoch_ = 1u;
        }
        return mflash_blk_seen_epoch_;
    }

    void mflash_add_tok_blocks(const int * toks, int n_toks, uint32_t ep, std::vector<int> & out_blks) {
        const int cap = static_cast<int>(mflash_blk_seen_.size());
        int prev_b = -1;
        for (int i = 0; i < n_toks; ++i) {
            const int b = toks[i] >> MFlashKvStore::kBlockShift;
            if (b == prev_b || b < 0 || b >= cap) continue;
            prev_b = b;
            if (mflash_blk_seen_[static_cast<size_t>(b)] != ep) {
                mflash_blk_seen_[static_cast<size_t>(b)] = ep;
                out_blks.push_back(b);
            }
        }
    }

    void mflash_add_block_range(int b_beg, int b_end, uint32_t ep, std::vector<int> & out_blks) {
        const int cap = static_cast<int>(mflash_blk_seen_.size());
        const int lo = std::max(0, b_beg);
        const int hi = std::min(cap, b_end);
        for (int b = lo; b < hi; ++b) {
            if (mflash_blk_seen_[static_cast<size_t>(b)] != ep) {
                mflash_blk_seen_[static_cast<size_t>(b)] = ep;
                out_blks.push_back(b);
            }
        }
    }

    // Partition an ascending token list into consecutive sub-slices each touching <= max_blks unique
    // 16-token blocks, prefetching each slice once before invoking fn(slice_ptr, slice_len).
    // Preserves strict ascending token order -> 0-ULP bit-exact online FlashAttention!
    template <typename Fn>
    void mflash_for_each_token_slice(int kv_idx, const std::vector<int> & toks, int max_blks, Fn && fn) {
        const int n = static_cast<int>(toks.size());
        if (n <= 0) return;
        const int lim = std::max(1, max_blks);
        int i = 0;
        while (i < n) {
            const uint32_t ep = mflash_next_seen_epoch();
            mflash_req_blks_.clear();
            int j = i;
            int prev_b = -1;
            while (j < n) {
                const int b = toks[static_cast<size_t>(j)] >> MFlashKvStore::kBlockShift;
                if (b != prev_b) {
                    if (mflash_blk_seen_[static_cast<size_t>(b)] != ep) {
                        if (static_cast<int>(mflash_req_blks_.size()) >= lim) break;
                        mflash_blk_seen_[static_cast<size_t>(b)] = ep;
                        mflash_req_blks_.push_back(b);
                    }
                    prev_b = b;
                }
                ++j;
            }
            kv_mflash_.prefetch_blocks(kv_idx, mflash_req_blks_.data(),
                                       static_cast<int>(mflash_req_blks_.size()), pool_);
            fn(toks.data() + i, j - i);
            i = j;
        }
    }

    // MFlashKV single-token GQA Attention (0-ULP bit-exact with Full-RAM run_gqa_attn_1!).
    void run_gqa_attn_1_mflash(int kv_idx, KvLayer & kv, int pos, const float * q_all, float * aout) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.head_dim;
        const int gqa = nh / nkv;
        const int seq_len = pos + 1;
        const int nb_d = dh / 32;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int hot_blks = std::max(1, kv_mflash_.hot_blocks());
        const bool v_q4 = kv_mflash_.k8v4();

        // Stage 1: BinKV selection across all KV heads in parallel (pure RAM, 1-bit index).
        const int binkv_min_seq = mflash_blk_select_
            ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
            : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
        const bool can_binkv = (kv.binkv.enabled() && opts_.kv_sparse_k > 0 &&
                                seq_len >= binkv_min_seq);
        if (can_binkv) {
            const int bnw = kv.binkv.n_words;
            pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
                static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                if (static_cast<int>(tl_q_bk.size()) < gqa) tl_q_bk.resize(static_cast<size_t>(gqa));
                for (int hk = hk0; hk < hk1; ++hk) {
                    const int hbase = hk * gqa;
                    for (int g = 0; g < gqa; ++g) {
                        binkv_encode_query_q8(q_all + static_cast<size_t>(hbase + g) * dh, dh,
                                              tl_q_bk[static_cast<size_t>(g)], opts_.kv_binkv_q4);
                    }
                    bool ok = false;
                    if (mflash_blk_select_) {
                        ok = binkv_select_topk_blocks16_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                              tl_q_bk.data(), gqa, dh, bnw, seq_len,
                                                              opts_.kv_sparse_k, mflash_step_sel_[static_cast<size_t>(hk)]);
                    } else {
                        ok = binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                            tl_q_bk.data(), gqa, dh, bnw, seq_len,
                                                            opts_.kv_sparse_k, mflash_step_sel_[static_cast<size_t>(hk)]);
                    }
                    mflash_step_sel_ok_[static_cast<size_t>(hk)] = ok ? 1u : 0u;
                }
            });
        } else {
            std::fill(mflash_step_sel_ok_.begin(), mflash_step_sel_ok_.end(), 0u);
        }

        // Exact per-token inner loop matching run_gqa_attn_1 (0-ULP bit-exact!).
        auto attend_token_hk = [&](int hk, int t, const BlockQ8_0 (&qq)[8][8], const float (&dq)[8][8],
                                   float (&acc)[8][256], float (&m)[8], float (&se)[8]) {
            const BlockQ8_0 * kp = kv_mflash_.k_ptr_resident(kv_idx, t, hk);
            float sc[8];
            if (gqa == 6) {
                dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                    dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                float d0 = 0.0f, d1 = 0.0f;
                dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[4], qq[5], qq[4], qq[5],
                                    dq[4], dq[5], dq[4], dq[5], sc[4], sc[5], d0, d1);
            } else if (gqa == 4) {
                dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[0], qq[1], qq[2], qq[3],
                                    dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
            } else {
                for (int g = 0; g < gqa; ++g) sc[g] = dot_q8_0_q8_0_1r(dh, kp, qq[g]) * scale;
            }
            float w[8];
            bool any_w = false;
            for (int g = 0; g < gqa; ++g) {
                if (sc[g] > m[g]) {
                    const float rs = fast_exp_neg(m[g] - sc[g]);
                    se[g] = std::fmaf(se[g], rs, 1.0f);
                    scale_f32_inplace(acc[g], dh, rs);
                    m[g] = sc[g];
                    w[g] = 1.0f;
                    any_w = true;
                } else if (sc[g] > m[g] - 16.0f) {
                    w[g] = fast_exp_neg(sc[g] - m[g]);
                    se[g] += w[g];
                    any_w = true;
                } else {
                    w[g] = 0.0f;
                }
            }
            if (!any_w) return;
            if (!v_q4) {
                const BlockQ8_0 * vp = kv_mflash_.v8_ptr_resident(kv_idx, t, hk);
                if (gqa == 6) {
                    accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                    if (w[4] > 0.0f) accum_q8_0_v(acc[4], vp, dh, w[4]);
                    if (w[5] > 0.0f) accum_q8_0_v(acc[5], vp, dh, w[5]);
                } else if (gqa == 4) {
                    accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], vp, w[0], w[1], w[2], w[3]);
                } else {
                    for (int g = 0; g < gqa; ++g) if (w[g] > 0.0f) accum_q8_0_v(acc[g], vp, dh, w[g]);
                }
            } else {
                const BlockQ4_0 * vp4 = kv_mflash_.v4_ptr_resident(kv_idx, t, hk);
                alignas(64) float vf[256];
                dequant_q4_0_blocks(vp4, vf, dh);
                int ag[8];
                float aw[8];
                int na = 0;
                for (int g = 0; g < gqa; ++g) {
                    if (w[g] > 0.0f) { ag[na] = g; aw[na] = w[g]; ++na; }
                }
                int k = 0;
                for (; k + 3 < na; k += 4) {
                    axpy_f32_4q(acc[ag[k + 0]], acc[ag[k + 1]], acc[ag[k + 2]], acc[ag[k + 3]],
                                vf, dh, aw[k + 0], aw[k + 1], aw[k + 2], aw[k + 3]);
                }
                for (; k < na; ++k) axpy_f32_inplace(acc[ag[k]], vf, dh, aw[k]);
            }
        };

        auto init_q_state = [&](int hk, BlockQ8_0 (&qq)[8][8], float (&dq)[8][8],
                                float (&acc)[8][256], float (&m)[8], float (&se)[8]) {
            const int hbase = hk * gqa;
            for (int g = 0; g < gqa; ++g) {
                const float * qh = q_all + static_cast<size_t>(hbase + g) * dh;
                quantize_q8_0(qh, qq[g], dh);
                for (int b = 0; b < nb_d; ++b) dq[g][b] = fp16_to_fp32(qq[g][b].d) * scale;
                std::memset(acc[g], 0, static_cast<size_t>(dh) * sizeof(float));
                m[g] = -1e30f;
                se[g] = 0.0f;
            }
        };

        auto finalize_hk = [&](int hk, const float (&acc)[8][256], const float (&se)[8]) {
            const int hbase = hk * gqa;
            for (int g = 0; g < gqa; ++g) {
                const float inv_e = 1.0f / std::max(se[g], 1e-12f);
                float * oh = aout + static_cast<size_t>(hbase + g) * dh;
                for (int i = 0; i < dh; ++i) oh[i] = acc[g][i] * inv_e;
            }
        };

        bool all_sparse = can_binkv;
        if (all_sparse) {
            for (int hk = 0; hk < nkv; ++hk) {
                if (!mflash_step_sel_ok_[static_cast<size_t>(hk)]) { all_sparse = false; break; }
            }
        }

        if (all_sparse) {
            // Greedy KV-head packing: pack as many heads into one hot_blks prefetch batch as fit,
            // and fall back to sliced per-head streaming if any single head touches > hot_blks!
            int hk_cur = 0;
            while (hk_cur < nkv) {
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                int hk_end = hk_cur;
                while (hk_end < nkv) {
                    const size_t prev_sz = mflash_req_blks_.size();
                    const auto & sel = mflash_step_sel_[static_cast<size_t>(hk_end)];
                    mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
                    if (static_cast<int>(mflash_req_blks_.size()) > hot_blks) {
                        if (hk_end > hk_cur) {
                            mflash_req_blks_.resize(prev_sz);
                            break;
                        }
                        // Single head touches > hot_blks unique blocks (e.g. token-level mode with small hot_blks):
                        // stream in consecutive <= hot_blks token slices (0-ULP bit-exact!).
                        alignas(64) BlockQ8_0 qq[8][8];
                        float dq[8][8];
                        alignas(64) float acc[8][256];
                        float m[8], se[8];
                        init_q_state(hk_cur, qq, dq, acc, m, se);
                        mflash_for_each_token_slice(kv_idx, sel, hot_blks, [&](const int * sl, int n_sl) {
                            for (int i = 0; i < n_sl; ++i) attend_token_hk(hk_cur, sl[i], qq, dq, acc, m, se);
                        });
                        finalize_hk(hk_cur, acc, se);
                        hk_cur = hk_end + 1;
                        hk_end = hk_cur;
                        mflash_req_blks_.clear();
                        break;
                    }
                    ++hk_end;
                }
                if (hk_end > hk_cur) {
                    kv_mflash_.prefetch_blocks(kv_idx, mflash_req_blks_.data(),
                                               static_cast<int>(mflash_req_blks_.size()), pool_);
                    const int n_batch = hk_end - hk_cur;
                    auto run_batch = [&](int i0, int i1) {
                        alignas(64) BlockQ8_0 qq[8][8];
                        float dq[8][8];
                        alignas(64) float acc[8][256];
                        float m[8], se[8];
                        for (int i = i0; i < i1; ++i) {
                            const int hk = hk_cur + i;
                            init_q_state(hk, qq, dq, acc, m, se);
                            for (int t : mflash_step_sel_[static_cast<size_t>(hk)]) {
                                attend_token_hk(hk, t, qq, dq, acc, m, se);
                            }
                            finalize_hk(hk, acc, se);
                        }
                    };
                    if (n_batch >= 2 && pool_->n_threads() > 1) pool_->parallel_steal(n_batch, 1, run_batch);
                    else run_batch(0, n_batch);
                    hk_cur = hk_end;
                }
            }
            return;
        }

        // Dense path (short context <= sink+local+sparse_k or !binkv): outer-block tiling over hot_blks!
        const int n_total_blks = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
        if (n_total_blks <= hot_blks) {
            kv_mflash_.prefetch_block_range(kv_idx, 0, n_total_blks, pool_);
            pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
                alignas(64) BlockQ8_0 qq[8][8];
                float dq[8][8];
                alignas(64) float acc[8][256];
                float m[8], se[8];
                for (int hk = hk0; hk < hk1; ++hk) {
                    init_q_state(hk, qq, dq, acc, m, se);
                    if (mflash_step_sel_ok_[static_cast<size_t>(hk)]) {
                        for (int t : mflash_step_sel_[static_cast<size_t>(hk)]) attend_token_hk(hk, t, qq, dq, acc, m, se);
                    } else {
                        for (int t = 0; t < seq_len; ++t) attend_token_hk(hk, t, qq, dq, acc, m, se);
                    }
                    finalize_hk(hk, acc, se);
                }
            });
            return;
        }

        // Multi-tile dense path (seq_len > hot_tokens without BinKV): keep per-head accumulators across tiles.
        struct DenseHeadState {
            alignas(64) BlockQ8_0 qq[8][8];
            float dq[8][8];
            alignas(64) float acc[8][256];
            float m[8];
            float se[8];
        };
        std::vector<DenseHeadState> states(static_cast<size_t>(nkv));
        for (int hk = 0; hk < nkv; ++hk) {
            auto & st = states[static_cast<size_t>(hk)];
            init_q_state(hk, st.qq, st.dq, st.acc, st.m, st.se);
        }
        for (int blk0 = 0; blk0 < n_total_blks; blk0 += hot_blks) {
            const int blk1 = std::min(n_total_blks, blk0 + hot_blks);
            kv_mflash_.prefetch_block_range(kv_idx, blk0, blk1, pool_);
            const int t_lo = blk0 << MFlashKvStore::kBlockShift;
            const int t_hi = std::min(seq_len, blk1 << MFlashKvStore::kBlockShift);
            pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
                for (int hk = hk0; hk < hk1; ++hk) {
                    auto & st = states[static_cast<size_t>(hk)];
                    if (mflash_step_sel_ok_[static_cast<size_t>(hk)]) {
                        const auto & sel = mflash_step_sel_[static_cast<size_t>(hk)];
                        auto it = std::lower_bound(sel.begin(), sel.end(), t_lo);
                        for (; it != sel.end() && *it < t_hi; ++it) {
                            attend_token_hk(hk, *it, st.qq, st.dq, st.acc, st.m, st.se);
                        }
                    } else {
                        for (int t = t_lo; t < t_hi; ++t) {
                            attend_token_hk(hk, t, st.qq, st.dq, st.acc, st.m, st.se);
                        }
                    }
                }
            });
        }
        for (int hk = 0; hk < nkv; ++hk) {
            const auto & st = states[static_cast<size_t>(hk)];
            finalize_hk(hk, st.acc, st.se);
        }
    }

    // MFlashKV batched GQA Attention (prefill + speculative verify + tree verify, 0-ULP bit-exact!).
    void run_gqa_attn_batch_mflash(int kv_idx, KvLayer & kv, int p0, int B, bool exact_last_tok) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.head_dim;
        const int q_dim = nh * dh;
        const int kv_dim = nkv * dh;
        const int gqa = nh / nkv;
        const int nb_d = dh / 32;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        constexpr int kMaxM = 64;
        const int max_bt = std::max(1, kMaxM / std::max(1, gqa));
        const int hot_blks = std::max(1, kv_mflash_.hot_blocks());
        const bool v_q4 = kv_mflash_.k8v4();

        // Step 0: Apply RoPE + encode BinKV in parallel, then write K/V slots sequentially into MFlashKvStore!
        auto rope_and_bk = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                const int pos = p0 + t;
                const float * ct = ba_.rope_ct.data() + static_cast<size_t>(t) * 128;
                const float * st = ba_.rope_st.data() + static_cast<size_t>(t) * 128;
                float * qt = ba_.q_b.data() + static_cast<size_t>(t) * q_dim;
                float * kt = ba_.k_b.data() + static_cast<size_t>(t) * kv_dim;
                for (int hd = 0; hd < nh; ++hd) apply_rope_head(qt + static_cast<size_t>(hd) * dh, ct, st);
                for (int hk = 0; hk < nkv; ++hk) {
                    float * kh = kt + static_cast<size_t>(hk) * dh;
                    apply_rope_head(kh, ct, st);
                    if (kv.binkv.enabled()) kv.binkv.encode_and_store(pos, hk, kh);
                }
            }
        };
        if (B >= 4) pool_->parallel_steal(B, 1, rope_and_bk);
        else rope_and_bk(0, B);

        for (int t = 0; t < B; ++t) {
            const int pos = p0 + t;
            const int32_t ram_slot = kv_mflash_.prepare_write_token(kv_idx, pos);
            const float * kt = ba_.k_b.data() + static_cast<size_t>(t) * kv_dim;
            const float * vt = ba_.v_b.data() + static_cast<size_t>(t) * kv_dim;
            for (int hk = 0; hk < nkv; ++hk) {
                kv_mflash_.write_kv_in_slot(kv_idx, ram_slot, pos, hk,
                                            kt + static_cast<size_t>(hk) * dh,
                                            vt + static_cast<size_t>(hk) * dh);
            }
        }

        // Exact inner-loop kernel matching Full-RAM run_layer_batch (0-ULP bit-exact!).
        auto attend_s_lim_mf = [&](int hk, int b0, int s, int idx_lo, int idx_hi,
                                   const BlockQ8_0 (&qq)[kMaxM][8], const float (&dq)[kMaxM][8],
                                   float * acc, float (&m)[kMaxM], float (&se)[kMaxM]) {
            if (idx_lo >= idx_hi) return;
            const BlockQ8_0 * kp = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
            float sc[kMaxM];
            int idx = idx_lo;
            for (; idx + 3 < idx_hi; idx += 4) {
                dot_q8_0_q8_0_nb_4q(nb_d, kp,
                                    qq[idx + 0], qq[idx + 1], qq[idx + 2], qq[idx + 3],
                                    dq[idx + 0], dq[idx + 1], dq[idx + 2], dq[idx + 3],
                                    sc[idx + 0], sc[idx + 1], sc[idx + 2], sc[idx + 3]);
            }
            if (idx < idx_hi) {
                const int rem = idx_hi - idx;
                const int i0 = idx;
                const int i1 = (rem > 1) ? idx + 1 : i0;
                const int i2 = (rem > 2) ? idx + 2 : i0;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[i0], qq[i1], qq[i2], qq[i0],
                                    dq[i0], dq[i1], dq[i2], dq[i0], t0, t1, t2, t3);
                sc[i0] = t0;
                if (rem > 1) sc[i1] = t1;
                if (rem > 2) sc[i2] = t2;
            }
            int act_idx[kMaxM];
            float act_w[kMaxM];
            int n_act = 0;
            const bool tree_s = (spec_tree_mode_ && s >= p0 && (s - p0) < spec_tree_B_);
            const uint64_t s_bit = tree_s ? (1ULL << (s - p0)) : 0ULL;
            for (int i = idx_lo; i < idx_hi; ++i) {
                if (tree_s) {
                    const int tb = b0 + (i / gqa);
                    if (tb < spec_tree_B_ && !(spec_tree_anc_mask_[tb] & s_bit)) continue;
                }
                float wi = 0.0f;
                if (sc[i] > m[i]) {
                    const float rs = fast_exp_neg(m[i] - sc[i]);
                    se[i] = std::fmaf(se[i], rs, 1.0f);
                    scale_f32_inplace(acc + static_cast<size_t>(i) * dh, dh, rs);
                    m[i] = sc[i];
                    wi = 1.0f;
                } else if (sc[i] > m[i] - 16.0f) {
                    wi = fast_exp_neg(sc[i] - m[i]);
                    se[i] += wi;
                }
                if (wi > 0.0f) {
                    act_idx[n_act] = i;
                    act_w[n_act] = wi;
                    ++n_act;
                }
            }
            if (n_act == 0) return;
            if (!v_q4) {
                const BlockQ8_0 * vp = kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                int k = 0;
                for (; k + 3 < n_act; k += 4) {
                    accum_q8_0_v_4q(nb_d,
                                    acc + static_cast<size_t>(act_idx[k + 0]) * dh,
                                    acc + static_cast<size_t>(act_idx[k + 1]) * dh,
                                    acc + static_cast<size_t>(act_idx[k + 2]) * dh,
                                    acc + static_cast<size_t>(act_idx[k + 3]) * dh,
                                    vp, act_w[k + 0], act_w[k + 1], act_w[k + 2], act_w[k + 3]);
                }
                for (; k < n_act; ++k) {
                    accum_q8_0_v(acc + static_cast<size_t>(act_idx[k]) * dh, vp, dh, act_w[k]);
                }
            } else {
                alignas(64) float vf[256];
                dequant_q4_0_blocks(kv_mflash_.v4_ptr_resident(kv_idx, s, hk), vf, dh);
                int k = 0;
                for (; k + 3 < n_act; k += 4) {
                    axpy_f32_4q(acc + static_cast<size_t>(act_idx[k + 0]) * dh,
                                acc + static_cast<size_t>(act_idx[k + 1]) * dh,
                                acc + static_cast<size_t>(act_idx[k + 2]) * dh,
                                acc + static_cast<size_t>(act_idx[k + 3]) * dh,
                                vf, dh, act_w[k + 0], act_w[k + 1], act_w[k + 2], act_w[k + 3]);
                }
                for (; k < n_act; ++k) {
                    axpy_f32_inplace(acc + static_cast<size_t>(act_idx[k]) * dh, vf, dh, act_w[k]);
                }
            }
        };

        auto init_tile_q = [&](int hk, int b0, int BT, BlockQ8_0 (&qq)[kMaxM][8], float (&dq)[kMaxM][8],
                               float * acc, float (&m)[kMaxM], float (&se)[kMaxM]) {
            const int hbase = hk * gqa;
            const int M = BT * gqa;
            for (int b = 0; b < BT; ++b) {
                const float * qt = ba_.q_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                for (int g = 0; g < gqa; ++g) {
                    const int idx = b * gqa + g;
                    quantize_q8_0(qt + static_cast<size_t>(hbase + g) * dh, qq[idx], dh);
                    for (int blk = 0; blk < nb_d; ++blk) dq[idx][blk] = fp16_to_fp32(qq[idx][blk].d) * scale;
                    m[idx] = -1e30f;
                    se[idx] = 0.0f;
                }
            }
            std::memset(acc, 0, static_cast<size_t>(M) * dh * sizeof(float));
        };

        auto store_tile_out = [&](int hk, int b0, int BT, const float * acc, const float (&se)[kMaxM]) {
            const int hbase = hk * gqa;
            for (int b = 0; b < BT; ++b) {
                float * ot = ba_.aout_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                for (int g = 0; g < gqa; ++g) {
                    const int idx = b * gqa + g;
                    const float inv_e = 1.0f / std::max(se[idx], 1e-12f);
                    const float * src = acc + static_cast<size_t>(idx) * dh;
                    float * oh = ot + static_cast<size_t>(hbase + g) * dh;
                    for (int i = 0; i < dh; ++i) oh[i] = src[i] * inv_e;
                }
            }
        };

        // Helper: run one tile (b0, BT) across all nkv heads given per-head token lists in mflash_batch_sel_[hk]
        // (mflash_batch_sel_ok_[hk] == 1) or dense [0..max_s) fallback (mflash_batch_sel_ok_[hk] == 0).
        auto run_tile_with_head_lists = [&](int b0, int BT, int max_s) {
            if (BT <= 0) return;
            const int M = BT * gqa;
            // 1) Process sparse heads via greedy packing + sliced fallback
            std::vector<int> sparse_hks, dense_hks;
            sparse_hks.reserve(static_cast<size_t>(nkv));
            dense_hks.reserve(static_cast<size_t>(nkv));
            for (int hk = 0; hk < nkv; ++hk) {
                if (mflash_batch_sel_ok_[static_cast<size_t>(hk)]) sparse_hks.push_back(hk);
                else dense_hks.push_back(hk);
            }
            const int ns = static_cast<int>(sparse_hks.size());
            int si = 0;
            while (si < ns) {
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                int sj = si;
                while (sj < ns) {
                    const int hk = sparse_hks[static_cast<size_t>(sj)];
                    const size_t prev_sz = mflash_req_blks_.size();
                    const auto & sel = mflash_batch_sel_[static_cast<size_t>(hk)];
                    mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
                    if (static_cast<int>(mflash_req_blks_.size()) > hot_blks) {
                        if (sj > si) {
                            mflash_req_blks_.resize(prev_sz);
                            break;
                        }
                        // Single head touches > hot_blks unique blocks: slice cleanly!
                        alignas(64) BlockQ8_0 qq[kMaxM][8];
                        float dq[kMaxM][8], m[kMaxM], se[kMaxM];
                        static thread_local std::vector<float> acc_buf;
                        if (acc_buf.size() < static_cast<size_t>(kMaxM) * dh) acc_buf.resize(static_cast<size_t>(kMaxM) * dh);
                        init_tile_q(hk, b0, BT, qq, dq, acc_buf.data(), m, se);
                        mflash_for_each_token_slice(kv_idx, sel, hot_blks, [&](const int * sl, int n_sl) {
                            for (int k = 0; k < n_sl; ++k) {
                                const int s = sl[k];
                                const int b_first = std::max(0, s - (p0 + b0));
                                attend_s_lim_mf(hk, b0, s, b_first * gqa, M, qq, dq, acc_buf.data(), m, se);
                            }
                        });
                        store_tile_out(hk, b0, BT, acc_buf.data(), se);
                        si = sj + 1;
                        sj = si;
                        mflash_req_blks_.clear();
                        break;
                    }
                    ++sj;
                }
                if (sj > si) {
                    kv_mflash_.prefetch_blocks(kv_idx, mflash_req_blks_.data(),
                                               static_cast<int>(mflash_req_blks_.size()), pool_);
                    const int nb = sj - si;
                    auto run_b = [&](int i0, int i1) {
                        alignas(64) BlockQ8_0 qq[kMaxM][8];
                        float dq[kMaxM][8], m[kMaxM], se[kMaxM];
                        static thread_local std::vector<float> acc_buf;
                        if (acc_buf.size() < static_cast<size_t>(kMaxM) * dh) acc_buf.resize(static_cast<size_t>(kMaxM) * dh);
                        for (int i = i0; i < i1; ++i) {
                            const int hk = sparse_hks[static_cast<size_t>(si + i)];
                            init_tile_q(hk, b0, BT, qq, dq, acc_buf.data(), m, se);
                            for (int s : mflash_batch_sel_[static_cast<size_t>(hk)]) {
                                const int b_first = std::max(0, s - (p0 + b0));
                                attend_s_lim_mf(hk, b0, s, b_first * gqa, M, qq, dq, acc_buf.data(), m, se);
                            }
                            store_tile_out(hk, b0, BT, acc_buf.data(), se);
                        }
                    };
                    if (nb >= 2 && pool_->n_threads() > 1) pool_->parallel_steal(nb, 1, run_b);
                    else run_b(0, nb);
                    si = sj;
                }
            }
            // 2) Process any dense heads via outer-block tiling over [0..max_s)
            if (!dense_hks.empty()) {
                const int nd = static_cast<int>(dense_hks.size());
                const int n_blks = (max_s + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                if (n_blks <= hot_blks) {
                    kv_mflash_.prefetch_block_range(kv_idx, 0, n_blks, pool_);
                    auto run_d = [&](int i0, int i1) {
                        alignas(64) BlockQ8_0 qq[kMaxM][8];
                        float dq[kMaxM][8], m[kMaxM], se[kMaxM];
                        static thread_local std::vector<float> acc_buf;
                        if (acc_buf.size() < static_cast<size_t>(kMaxM) * dh) acc_buf.resize(static_cast<size_t>(kMaxM) * dh);
                        for (int i = i0; i < i1; ++i) {
                            const int hk = dense_hks[static_cast<size_t>(i)];
                            init_tile_q(hk, b0, BT, qq, dq, acc_buf.data(), m, se);
                            for (int s = 0; s < max_s; ++s) {
                                const int b_first = std::max(0, s - (p0 + b0));
                                attend_s_lim_mf(hk, b0, s, b_first * gqa, M, qq, dq, acc_buf.data(), m, se);
                            }
                            store_tile_out(hk, b0, BT, acc_buf.data(), se);
                        }
                    };
                    if (nd >= 2 && pool_->n_threads() > 1) pool_->parallel_steal(nd, 1, run_d);
                    else run_d(0, nd);
                } else {
                    struct DenseTileState {
                        alignas(64) BlockQ8_0 qq[kMaxM][8];
                        float dq[kMaxM][8], m[kMaxM], se[kMaxM];
                        std::vector<float> acc;
                    };
                    std::vector<DenseTileState> st_v(static_cast<size_t>(nd));
                    for (int i = 0; i < nd; ++i) {
                        st_v[static_cast<size_t>(i)].acc.resize(static_cast<size_t>(M) * dh);
                        init_tile_q(dense_hks[static_cast<size_t>(i)], b0, BT,
                                    st_v[static_cast<size_t>(i)].qq, st_v[static_cast<size_t>(i)].dq,
                                    st_v[static_cast<size_t>(i)].acc.data(),
                                    st_v[static_cast<size_t>(i)].m, st_v[static_cast<size_t>(i)].se);
                    }
                    for (int blk0 = 0; blk0 < n_blks; blk0 += hot_blks) {
                        const int blk1 = std::min(n_blks, blk0 + hot_blks);
                        kv_mflash_.prefetch_block_range(kv_idx, blk0, blk1, pool_);
                        const int s_lo = blk0 << MFlashKvStore::kBlockShift;
                        const int s_hi = std::min(max_s, blk1 << MFlashKvStore::kBlockShift);
                        auto run_dt = [&](int i0, int i1) {
                            for (int i = i0; i < i1; ++i) {
                                const int hk = dense_hks[static_cast<size_t>(i)];
                                auto & st = st_v[static_cast<size_t>(i)];
                                for (int s = s_lo; s < s_hi; ++s) {
                                    const int b_first = std::max(0, s - (p0 + b0));
                                    attend_s_lim_mf(hk, b0, s, b_first * gqa, M, st.qq, st.dq, st.acc.data(), st.m, st.se);
                                }
                            }
                        };
                        if (nd >= 2 && pool_->n_threads() > 1) pool_->parallel_steal(nd, 1, run_dt);
                        else run_dt(0, nd);
                    }
                    for (int i = 0; i < nd; ++i) {
                        store_tile_out(dense_hks[static_cast<size_t>(i)], b0, BT,
                                       st_v[static_cast<size_t>(i)].acc.data(), st_v[static_cast<size_t>(i)].se);
                    }
                }
            }
        };

        const int binkv_min_seq = mflash_blk_select_
            ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
            : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
        const bool use_binkv_prefill = (kv.binkv.enabled() && opts_.kv_sparse_k > 0 && !spec_tree_mode_ && B >= 16 &&
                                        (p0 + B) >= binkv_min_seq);
        const int bt_step = use_binkv_prefill
            ? ((max_bt >= 8) ? 8 : ((max_bt >= 4) ? 4 : ((max_bt >= 2) ? 2 : 1)))
            : std::min(max_bt, 8);
        const int n_btiles = (B + bt_step - 1) / bt_step;

        if (use_binkv_prefill) {
            const int n_bk_blocks = (B + kBinKvPrefillBlk - 1) / kBinKvPrefillBlk;
            const int n_slots = n_bk_blocks * nkv;
            if (static_cast<int>(b_binkv_sel_.size()) < n_slots) b_binkv_sel_.resize(static_cast<size_t>(n_slots));
            b_binkv_active_.assign(static_cast<size_t>(n_slots), 0u);
            const int bnw = kv.binkv.n_words;
            auto run_bk_sel = [&](int task0, int task1) {
                for (int task = task0; task < task1; ++task) {
                    const int blk_i = task / nkv;
                    const int hk    = task % nkv;
                    const int t0    = blk_i * kBinKvPrefillBlk;
                    const int t1    = std::min(B, t0 + kBinKvPrefillBlk);
                    const int nb_b  = t1 - t0;
                    const int bk_len_block = p0 + t0;
                    const int h_kv_base = hk * gqa;
                    auto q_ptr = [&](int dt, int g) -> const float * {
                        return ba_.q_b.data() + static_cast<size_t>(t0 + dt) * q_dim + static_cast<size_t>(h_kv_base + g) * dh;
                    };
                    if (binkv_select_block_prefill(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk), q_ptr,
                                                   nb_b, gqa, dh, bnw, bk_len_block,
                                                   opts_.kv_sparse_k, opts_.kv_binkv_q4,
                                                   b_binkv_sel_[static_cast<size_t>(task)],
                                                   kBinKvSink, kBinKvLocal, static_cast<ThreadPool *>(nullptr),
                                                   mflash_blk_select_)) {
                        b_binkv_active_[static_cast<size_t>(task)] = 1u;
                    }
                }
            };
            if (n_slots >= 2) pool_->parallel_steal(n_slots, 1, run_bk_sel);
            else run_bk_sel(0, n_slots);

            for (int bt_idx = 0; bt_idx < n_btiles; ++bt_idx) {
                const int b0 = bt_idx * bt_step;
                const int BT = std::min(bt_step, B - b0);
                const int blk_i = b0 / kBinKvPrefillBlk;
                const int t0_blk = blk_i * kBinKvPrefillBlk;
                const bool do_exact_last = (exact_last_tok && (b0 + BT == B) &&
                                            (p0 + B) >= binkv_min_seq);
                const int BT_shared = do_exact_last ? (BT - 1) : BT;
                if (BT_shared > 0) {
                    const int max_s_sh = p0 + b0 + BT_shared;
                    for (int hk = 0; hk < nkv; ++hk) {
                        const int bk_slot = blk_i * nkv + hk;
                        if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                            auto & dst = mflash_batch_sel_[static_cast<size_t>(hk)];
                            dst = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                            for (int s = p0 + t0_blk; s < max_s_sh; ++s) dst.push_back(s);
                            mflash_batch_sel_ok_[static_cast<size_t>(hk)] = 1u;
                        } else {
                            mflash_batch_sel_ok_[static_cast<size_t>(hk)] = 0u;
                        }
                    }
                    run_tile_with_head_lists(b0, BT_shared, max_s_sh);
                }
                if (do_exact_last) {
                    const float * q_last = ba_.q_b.data() + static_cast<size_t>(B - 1) * q_dim;
                    pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
                        static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                        if (static_cast<int>(tl_q_bk.size()) < gqa) tl_q_bk.resize(static_cast<size_t>(gqa));
                        for (int hk = hk0; hk < hk1; ++hk) {
                            const int hbase = hk * gqa;
                            for (int g = 0; g < gqa; ++g) {
                                binkv_encode_query_q8(q_last + static_cast<size_t>(hbase + g) * dh, dh,
                                                      tl_q_bk[static_cast<size_t>(g)], opts_.kv_binkv_q4);
                            }
                            bool ok = false;
                            if (mflash_blk_select_) {
                                ok = binkv_select_topk_blocks16_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                      tl_q_bk.data(), gqa, dh, bnw, p0 + B,
                                                                      opts_.kv_sparse_k, mflash_batch_sel_[static_cast<size_t>(hk)]);
                            } else {
                                ok = binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                    tl_q_bk.data(), gqa, dh, bnw, p0 + B,
                                                                    opts_.kv_sparse_k, mflash_batch_sel_[static_cast<size_t>(hk)]);
                            }
                            mflash_batch_sel_ok_[static_cast<size_t>(hk)] = ok ? 1u : 0u;
                        }
                    });
                    run_tile_with_head_lists(B - 1, 1, p0 + B);
                }
            }
            return;
        }

        // Non-prefill-block path: short context or speculative verify (B < 16) or dense long context!
        const int n_total_blks = (p0 + B + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
        const bool any_verify_binkv = (kv.binkv.enabled() && opts_.kv_sparse_k > 0 && B < 16 &&
                                       (p0 + B - 1) >= binkv_min_seq);
        if (!any_verify_binkv && n_total_blks <= hot_blks) {
            // Fast path: 100% resident in RAM (0 disk I/O), single parallel_steal over (n_btiles * nkv)!
            kv_mflash_.prefetch_block_range(kv_idx, 0, n_total_blks, pool_);
            pool_->parallel_steal(n_btiles * nkv, 1, [&](int task0, int task1) {
                alignas(64) BlockQ8_0 qq[kMaxM][8];
                float dq[kMaxM][8], m[kMaxM], se[kMaxM];
                static thread_local std::vector<float> acc_buf;
                if (acc_buf.size() < static_cast<size_t>(kMaxM) * dh) acc_buf.resize(static_cast<size_t>(kMaxM) * dh);
                for (int task = task0; task < task1; ++task) {
                    const int bt_idx = task / nkv;
                    const int hk     = task % nkv;
                    const int b0     = bt_idx * bt_step;
                    const int BT     = std::min(bt_step, B - b0);
                    const int M      = BT * gqa;
                    const int max_s  = p0 + b0 + BT;
                    init_tile_q(hk, b0, BT, qq, dq, acc_buf.data(), m, se);
                    for (int s = 0; s < max_s; ++s) {
                        const int b_first = std::max(0, s - (p0 + b0));
                        attend_s_lim_mf(hk, b0, s, b_first * gqa, M, qq, dq, acc_buf.data(), m, se);
                    }
                    store_tile_out(hk, b0, BT, acc_buf.data(), se);
                }
            });
            return;
        }

        // General tile loop: handles B < 16 BinKV verify union AND dense multi-tile (> hot_blks)!
        const int bnw = kv.binkv.n_words;
        for (int bt_idx = 0; bt_idx < n_btiles; ++bt_idx) {
            const int b0 = bt_idx * bt_step;
            const int BT = std::min(bt_step, B - b0);
            const int past_base = p0 + b0;
            const int max_s = p0 + b0 + BT;
            if (kv.binkv.enabled() && opts_.kv_sparse_k > 0 && B < 16 &&
                past_base >= binkv_min_seq) {
                if (mflash_blk_select_) {
                    // Shared-query Block-16 BinKV across the small BT-token speculative verify burst:
                    // averages the BT adjacent verify queries per Q-head and scans once per KVH in parallel!
                    pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
                        static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                        static thread_local std::vector<float> tl_q_mean;
                        if (static_cast<int>(tl_q_bk.size()) < gqa) tl_q_bk.resize(static_cast<size_t>(gqa));
                        if (static_cast<int>(tl_q_mean.size()) < dh) tl_q_mean.resize(static_cast<size_t>(dh));
                        const float inv_bt = 1.0f / static_cast<float>(std::max(1, BT));
                        for (int hk = hk0; hk < hk1; ++hk) {
                            const int hbase = hk * gqa;
                            auto & u = mflash_batch_sel_[static_cast<size_t>(hk)];
                            u.clear();
                            for (int g = 0; g < gqa; ++g) {
                                std::memset(tl_q_mean.data(), 0, static_cast<size_t>(dh) * sizeof(float));
                                const size_t q_off = static_cast<size_t>(hbase + g) * static_cast<size_t>(dh);
                                for (int b = 0; b < BT; ++b) {
                                    const float * qt = ba_.q_b.data() + static_cast<size_t>(b0 + b) * q_dim + q_off;
                                    for (int d = 0; d < dh; ++d) tl_q_mean[static_cast<size_t>(d)] += qt[d];
                                }
                                for (int d = 0; d < dh; ++d) tl_q_mean[static_cast<size_t>(d)] *= inv_bt;
                                binkv_encode_query_q8(tl_q_mean.data(), dh, tl_q_bk[static_cast<size_t>(g)], opts_.kv_binkv_q4);
                            }
                            const bool ok = binkv_select_topk_blocks16_group(
                                kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                tl_q_bk.data(), gqa, dh, bnw, past_base, opts_.kv_sparse_k, u);
                            if (ok) {
                                for (int s = past_base; s < max_s; ++s) u.push_back(s);
                                mflash_batch_sel_ok_[static_cast<size_t>(hk)] = 1u;
                            } else {
                                mflash_batch_sel_ok_[static_cast<size_t>(hk)] = 0u;
                            }
                        }
                    });
                } else {
                    pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
                        static thread_local std::vector<int> tl_one;
                        static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                        if (static_cast<int>(tl_q_bk.size()) < gqa) tl_q_bk.resize(static_cast<size_t>(gqa));
                        for (int hk = hk0; hk < hk1; ++hk) {
                            const int hbase = hk * gqa;
                            auto & u = mflash_batch_sel_[static_cast<size_t>(hk)];
                            u.clear();
                            for (int b = 0; b < BT; ++b) {
                                const float * qt = ba_.q_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                                for (int g = 0; g < gqa; ++g) {
                                    binkv_encode_query_q8(qt + static_cast<size_t>(hbase + g) * dh, dh,
                                                          tl_q_bk[static_cast<size_t>(g)], opts_.kv_binkv_q4);
                                }
                                const bool ok = binkv_select_topk_tokens_group(
                                    kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                    tl_q_bk.data(), gqa, dh, bnw, past_base, opts_.kv_sparse_k, tl_one);
                                if (ok) u.insert(u.end(), tl_one.begin(), tl_one.end());
                            }
                            if (!u.empty()) {
                                std::sort(u.begin(), u.end());
                                u.erase(std::unique(u.begin(), u.end()), u.end());
                                for (int s = past_base; s < max_s; ++s) u.push_back(s);
                                mflash_batch_sel_ok_[static_cast<size_t>(hk)] = 1u;
                            } else {
                                mflash_batch_sel_ok_[static_cast<size_t>(hk)] = 0u;
                            }
                        }
                    });
                }
            } else {
                std::fill(mflash_batch_sel_ok_.begin(), mflash_batch_sel_ok_.end(), 0u);
            }
            run_tile_with_head_lists(b0, BT, max_s);
        }
    }

    static inline void scale_f32_inplace(float * dst, int n, float s) {
#if defined(__aarch64__)
        const float32x4_t vs = vdupq_n_f32(s);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(dst + i +  0, vmulq_f32(vld1q_f32(dst + i +  0), vs));
            vst1q_f32(dst + i +  4, vmulq_f32(vld1q_f32(dst + i +  4), vs));
            vst1q_f32(dst + i +  8, vmulq_f32(vld1q_f32(dst + i +  8), vs));
            vst1q_f32(dst + i + 12, vmulq_f32(vld1q_f32(dst + i + 12), vs));
        }
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
        for (; i < n; ++i) dst[i] *= s;
#else
        for (int i = 0; i < n; ++i) dst[i] *= s;
#endif
    }

    static inline void axpy_f32_inplace(float * dst, const float * src, int n, float w) {
#if defined(__aarch64__)
        const float32x4_t vw = vdupq_n_f32(w);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(dst + i +  0, vfmaq_f32(vld1q_f32(dst + i +  0), vld1q_f32(src + i +  0), vw));
            vst1q_f32(dst + i +  4, vfmaq_f32(vld1q_f32(dst + i +  4), vld1q_f32(src + i +  4), vw));
            vst1q_f32(dst + i +  8, vfmaq_f32(vld1q_f32(dst + i +  8), vld1q_f32(src + i +  8), vw));
            vst1q_f32(dst + i + 12, vfmaq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12), vw));
        }
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vw));
        for (; i < n; ++i) dst[i] += src[i] * w;
#else
        for (int i = 0; i < n; ++i) dst[i] += src[i] * w;
#endif
    }

    // 4-head shared-src AXPY: reads src ONCE for 4 query heads (-75% vf loads, 0-ULP bit-exact!)
    static inline void axpy_f32_4q(float * __restrict d0, float * __restrict d1,
                                   float * __restrict d2, float * __restrict d3,
                                   const float * __restrict src, int n,
                                   float w0, float w1, float w2, float w3) {
#if defined(__aarch64__)
        const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1);
        const float32x4_t vw2 = vdupq_n_f32(w2), vw3 = vdupq_n_f32(w3);
        int i = 0;
        for (; i + 7 < n; i += 8) {
            const float32x4_t s0 = vld1q_f32(src + i + 0);
            const float32x4_t s1 = vld1q_f32(src + i + 4);
            vst1q_f32(d0 + i + 0, vfmaq_f32(vld1q_f32(d0 + i + 0), s0, vw0));
            vst1q_f32(d1 + i + 0, vfmaq_f32(vld1q_f32(d1 + i + 0), s0, vw1));
            vst1q_f32(d2 + i + 0, vfmaq_f32(vld1q_f32(d2 + i + 0), s0, vw2));
            vst1q_f32(d3 + i + 0, vfmaq_f32(vld1q_f32(d3 + i + 0), s0, vw3));
            vst1q_f32(d0 + i + 4, vfmaq_f32(vld1q_f32(d0 + i + 4), s1, vw0));
            vst1q_f32(d1 + i + 4, vfmaq_f32(vld1q_f32(d1 + i + 4), s1, vw1));
            vst1q_f32(d2 + i + 4, vfmaq_f32(vld1q_f32(d2 + i + 4), s1, vw2));
            vst1q_f32(d3 + i + 4, vfmaq_f32(vld1q_f32(d3 + i + 4), s1, vw3));
        }
        for (; i + 3 < n; i += 4) {
            const float32x4_t s0 = vld1q_f32(src + i);
            vst1q_f32(d0 + i, vfmaq_f32(vld1q_f32(d0 + i), s0, vw0));
            vst1q_f32(d1 + i, vfmaq_f32(vld1q_f32(d1 + i), s0, vw1));
            vst1q_f32(d2 + i, vfmaq_f32(vld1q_f32(d2 + i), s0, vw2));
            vst1q_f32(d3 + i, vfmaq_f32(vld1q_f32(d3 + i), s0, vw3));
        }
        for (; i < n; ++i) {
            const float s = src[i];
            d0[i] += s * w0; d1[i] += s * w1; d2[i] += s * w2; d3[i] += s * w3;
        }
#else
        axpy_f32_inplace(d0, src, n, w0);
        axpy_f32_inplace(d1, src, n, w1);
        axpy_f32_inplace(d2, src, n, w2);
        axpy_f32_inplace(d3, src, n, w3);
#endif
    }

    static inline void dequant_q4_0_blocks(const BlockQ4_0 * b, float * dst, int n) {
        const int nb = n / 32;
#if defined(__aarch64__)
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const int8x16_t  v8  = vdupq_n_s8(8);
        for (int i = 0; i < nb; ++i) {
            const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(b[i].d));
            const uint8x16_t raw = vld1q_u8(b[i].qs);
            const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4b)), v8);
            const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
            const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo)), lo1 = vmovl_s8(vget_high_s8(lo));
            const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi)), hi1 = vmovl_s8(vget_high_s8(hi));
            float * out = dst + i * 32;
            vst1q_f32(out +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vd));
            vst1q_f32(out +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vd));
            vst1q_f32(out +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vd));
            vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vd));
            vst1q_f32(out + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vd));
            vst1q_f32(out + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vd));
            vst1q_f32(out + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vd));
            vst1q_f32(out + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vd));
        }
#else
        for (int i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = b[i].qs[j];
                dst[i * 32 + j +  0] = (static_cast<int>(q & 0x0Fu) - 8) * d;
                dst[i * 32 + j + 16] = (static_cast<int>(q >> 4) - 8) * d;
            }
        }
#endif
    }

    void run_layer_step(int kv_idx, const PhysLayer & ly, int pos, float * h,
                        const float * ct, const float * st) {
        using PClk = std::chrono::steady_clock;
        const bool pdet = opts_.profile_detail;
        auto pms = [](PClk::time_point t0) {
            return std::chrono::duration<double, std::milli>(PClk::now() - t0).count();
        };

        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.head_dim;

        auto t0 = pdet ? PClk::now() : PClk::time_point{};
        rmsnorm_1d(h, ly.attn_norm_f32.data(), xn_.data(), H, cfg_.rms_eps);
        if (pdet) prof_.norm_ms += pms(t0);

        auto t1 = pdet ? PClk::now() : PClk::time_point{};
        if (tarkh_mode_) {
            int n_a8 = 0;
            tarkh_proj_1(ly.f_wq, xn_.data(), q_.data(), n_a8);
            tarkh_proj_1(ly.f_wk, xn_.data(), k_.data(), n_a8);
            tarkh_proj_1(ly.f_wv, xn_.data(), v_.data(), n_a8);
        } else {
            matvec_qkv_1_fused(*ly.wq, *ly.wk, *ly.wv, xn_.data(), q_.data(), k_.data(), v_.data());
        }
        if (pdet) prof_.attn_proj_ms += pms(t1);

        auto t2 = pdet ? PClk::now() : PClk::time_point{};
        for (int hd = 0; hd < nh; ++hd) apply_rope_head(q_.data() + static_cast<size_t>(hd) * dh, ct, st);
        if (use_mflash_kv_) {
            auto & kv = kv_caches_[static_cast<size_t>(kv_idx)];
            const int32_t ram_slot = kv_mflash_.prepare_write_token(kv_idx, pos);
            for (int hk = 0; hk < nkv; ++hk) {
                float * kh = k_.data() + static_cast<size_t>(hk) * dh;
                apply_rope_head(kh, ct, st);
                const float * vh = v_.data() + static_cast<size_t>(hk) * dh;
                kv_mflash_.write_kv_in_slot(kv_idx, ram_slot, pos, hk, kh, vh);
                if (kv.binkv.enabled()) kv.binkv.encode_and_store(pos, hk, kh);
            }
            run_gqa_attn_1_mflash(kv_idx, kv, pos, q_.data(), aout_.data());
        } else if (!use_paged_kv_) {
            auto & kv = kv_caches_[static_cast<size_t>(kv_idx)];
            for (int hk = 0; hk < nkv; ++hk) {
                float * kh = k_.data() + static_cast<size_t>(hk) * dh;
                apply_rope_head(kh, ct, st);
                quantize_q8_0(kh, kv.k_ptr(pos, hk), dh);
                const float * vh = v_.data() + static_cast<size_t>(hk) * dh;
                if (kv.v_q4) quantize_q4_0(vh, kv.v4_ptr(pos, hk), dh);
                else         quantize_q8_0(vh, kv.v_ptr(pos, hk), dh);
                if (kv.binkv.enabled()) kv.binkv.encode_and_store(pos, hk, kh);
            }
            if (kv.use_msa2 && (pos & 15) == 15) kv.update_k_idx_window(pos);
            run_gqa_attn_1(kv, pos, q_.data(), aout_.data());
        } else {
            kv_paged_.ensure_slot(kv_idx, pos);
            const bool has_bk_p = (kv_idx < static_cast<int>(binkv_paged_.size()) && binkv_paged_[static_cast<size_t>(kv_idx)].enabled());
            for (int hk = 0; hk < nkv; ++hk) {
                float * kh = k_.data() + static_cast<size_t>(hk) * dh;
                apply_rope_head(kh, ct, st);
                const float * vh = v_.data() + static_cast<size_t>(hk) * dh;
                kv_paged_.write_kv(kv_idx, pos, hk, kh, vh);
                if (has_bk_p) binkv_paged_[static_cast<size_t>(kv_idx)].encode_and_store(pos, hk, kh);
            }
            run_gqa_attn_1_paged(kv_idx, pos, q_.data(), aout_.data());
        }
        if (pdet) prof_.attn_kv_ms += pms(t2);

        auto t3 = pdet ? PClk::now() : PClk::time_point{};
        if (tarkh_mode_) {
            int n_a8_o = 0;
            tarkh_proj_1(ly.f_wo, aout_.data(), tmp_h_.data(), n_a8_o);
        } else {
            matvec_1_parallel(*ly.wo, aout_.data(), tmp_h_.data());
        }
        if (pdet) prof_.attn_proj_ms += pms(t3);

        auto t4 = pdet ? PClk::now() : PClk::time_point{};
        add_inplace(h, tmp_h_.data(), H);
        rmsnorm_1d(h, ly.ffn_norm_f32.data(), xn_.data(), H, cfg_.rms_eps);
        if (pdet) prof_.norm_ms += pms(t4);

        auto t5 = pdet ? PClk::now() : PClk::time_point{};
        if (tarkh_mode_) {
            int n_a8_m = 0;
            tarkh_proj_1(ly.f_wgate, xn_.data(), fg_.data(), n_a8_m);
            tarkh_proj_1(ly.f_wup, xn_.data(), fu_.data(), n_a8_m);
        } else {
            matvec_pair_1_fused(*ly.wgate, *ly.wup, xn_.data(), fg_.data(), fu_.data());
        }
#if defined(__aarch64__)
        int i = 0;
        for (; i + 3 < FF; i += 4) {
            vst1q_f32(fg_.data() + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(fg_.data() + i)), vld1q_f32(fu_.data() + i)));
        }
        for (; i < FF; ++i) fg_[i] = silu_f(fg_[i]) * fu_[i];
#else
        for (int i = 0; i < FF; ++i) fg_[i] = silu_f(fg_[i]) * fu_[i];
#endif
        if (tarkh_mode_) {
            int n_a8_d = 0;
            tarkh_proj_1(ly.f_wdown, fg_.data(), tmp_h_.data(), n_a8_d);
        } else {
            matvec_1_parallel(*ly.wdown, fg_.data(), tmp_h_.data());
        }
        if (pdet) prof_.ffn_ms += pms(t5);

        auto t6 = pdet ? PClk::now() : PClk::time_point{};
        add_inplace(h, tmp_h_.data(), H);
        if (pdet) prof_.norm_ms += pms(t6);
    }

    void run_layer_batch(int kv_idx, const PhysLayer & ly, int p0, int B, float * h_b, bool exact_last_tok = true) {
        using PClk = std::chrono::steady_clock;
        const bool pdet = opts_.profile_detail;
        auto pms = [](PClk::time_point t0) {
            return std::chrono::duration<double, std::milli>(PClk::now() - t0).count();
        };

        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.head_dim;
        const int q_dim = nh * dh;
        const int kv_dim = nkv * dh;

        auto t0 = pdet ? PClk::now() : PClk::time_point{};
        if (tarkh_mode_) {
            norm_batch(B, h_b, ly.attn_norm_f32.data(), ba_.xn_b.data());
        } else {
            const bool pq0 = (ly.wq->type == TensorType::Q4_0 && find_q40(ly.wq) != nullptr);
            const bool pk0 = (ly.wk->type == TensorType::Q4_0 && find_q40(ly.wk) != nullptr);
            const bool pv0 = (ly.wv->type == TensorType::Q4_0 && find_q40(ly.wv) != nullptr);
            const bool wq8k = needs_q8k(ly.wq->type) || needs_q8k(ly.wk->type) || needs_q8k(ly.wv->type);
            const bool wq8  = (!needs_q8k(ly.wq->type) && ly.wq->type != TensorType::F32 && !pq0) ||
                              (!needs_q8k(ly.wk->type) && ly.wk->type != TensorType::F32 && !pk0) ||
                              (!needs_q8k(ly.wv->type) && ly.wv->type != TensorType::F32 && !pv0);
            const bool wpre = pq0 || pk0 || pv0;
            const int np = (B + 1) / 2;
            auto do_nq = [&](int k0, int k1) {
                for (int kp = k0; kp < k1; ++kp) {
                    const int t0_k = 2 * kp;
                    const int t1_k = std::min(B, t0_k + 2);
                    for (int t = t0_k; t < t1_k; ++t) {
                        float * xnt = ba_.xn_b.data() + static_cast<size_t>(t) * H;
                        rmsnorm_1d(h_b + static_cast<size_t>(t) * H, ly.attn_norm_f32.data(), xnt, H, cfg_.rms_eps);
                        quant_one_tok(t, xnt, H, wq8k, wq8, wpre);
                    }
                    pack_pair_k(kp, B, H, wq8k, wpre);
                }
            };
            if (np >= 2) pool_->parallel_steal(np, 1, do_nq);
            else do_nq(0, np);
            finalize_pre32_blk(B, H, wpre);
        }
        if (pdet) prof_.norm_ms += pms(t0);

        auto t1 = pdet ? PClk::now() : PClk::time_point{};
        if (tarkh_mode_) {
            int n_a8 = 0;
            // Tarkh-Turbo v16.6: Single-barrier Fused Q+K+V TVQ projection (-88 barriers/rd across 44 logical layers!)
            const bool can_fuse_qkv = pool_ && pool_->n_threads() > 1 && B <= 64 &&
                ly.f_wq.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wk.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wv.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wq.rot_in == ly.f_wk.rot_in && ly.f_wq.rot_in == ly.f_wv.rot_in &&
                ly.f_wq.sign_in_bits == ly.f_wk.sign_in_bits && ly.f_wq.sign_in_bits == ly.f_wv.sign_in_bits &&
                ly.f_wq.perm_in_ptr == ly.f_wk.perm_in_ptr && ly.f_wq.perm_in_ptr == ly.f_wv.perm_in_ptr;
            if (can_fuse_qkv) {
                if (const qc::tarkh::QuantInputA8 * xqs = tarkh_get_a8_batch(ly.f_wq, B, ba_.xn_b.data(), H, n_a8)) {
                    float * yqp[64];
                    float * ykp[64];
                    float * yvp[64];
                    for (int t = 0; t < B; ++t) {
                        yqp[t] = ba_.q_b.data() + static_cast<size_t>(t) * q_dim;
                        ykp[t] = ba_.k_b.data() + static_cast<size_t>(t) * kv_dim;
                        yvp[t] = ba_.v_b.data() + static_cast<size_t>(t) * kv_dim;
                    }
                    const int nq = ly.f_wq.N, nk = ly.f_wk.N, nv = ly.f_wv.N;
                    pool_->parallel_steal(nq + nk + nv, 64, [&](int r0, int r1) {
                        if (r0 < nq) {
                            qc::tarkh::matmul_batch_q8(ly.f_wq.tvq, xqs, B, yqp, nullptr, r0, std::min(r1, nq));
                        }
                        if (r1 > nq && r0 < nq + nk) {
                            qc::tarkh::matmul_batch_q8(ly.f_wk.tvq, xqs, B, ykp, nullptr, std::max(0, r0 - nq), std::min(nk, r1 - nq));
                        }
                        if (r1 > nq + nk) {
                            qc::tarkh::matmul_batch_q8(ly.f_wv.tvq, xqs, B, yvp, nullptr, std::max(0, r0 - nq - nk), std::min(nv, r1 - nq - nk));
                        }
                    });
                } else {
                    tarkh_proj_batch(ly.f_wq, B, ba_.xn_b.data(), H, ba_.q_b.data(), q_dim, n_a8);
                    tarkh_proj_batch(ly.f_wk, B, ba_.xn_b.data(), H, ba_.k_b.data(), kv_dim, n_a8);
                    tarkh_proj_batch(ly.f_wv, B, ba_.xn_b.data(), H, ba_.v_b.data(), kv_dim, n_a8);
                }
            } else {
                tarkh_proj_batch(ly.f_wq, B, ba_.xn_b.data(), H, ba_.q_b.data(), q_dim, n_a8);
                tarkh_proj_batch(ly.f_wk, B, ba_.xn_b.data(), H, ba_.k_b.data(), kv_dim, n_a8);
                tarkh_proj_batch(ly.f_wv, B, ba_.xn_b.data(), H, ba_.v_b.data(), kv_dim, n_a8);
            }
        } else {
            matvec_qkv_batch_fused(*ly.wq, *ly.wk, *ly.wv, B, ba_.xn_b.data(), H,
                                   ba_.q_b.data(), q_dim, ba_.k_b.data(), kv_dim, ba_.v_b.data(), kv_dim, /*x_prepped=*/true);
        }
        if (pdet) prof_.attn_proj_ms += pms(t1);

        auto t2 = pdet ? PClk::now() : PClk::time_point{};
        const int gqa = nh / nkv;
        const int nb_d = dh / 32;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        constexpr int kMaxM = 64;
        const int max_bt = std::max(1, kMaxM / std::max(1, gqa));
        if (use_mflash_kv_) {
            run_gqa_attn_batch_mflash(kv_idx, kv_caches_[static_cast<size_t>(kv_idx)], p0, B, exact_last_tok);
        } else if (!use_paged_kv_) {
            auto & kv = kv_caches_[static_cast<size_t>(kv_idx)];
            auto prep_kv = [&](int t0_i, int t1_i) {
                for (int t = t0_i; t < t1_i; ++t) {
                    const int pos = p0 + t;
                    const float * ct = ba_.rope_ct.data() + static_cast<size_t>(t) * 128;
                    const float * st = ba_.rope_st.data() + static_cast<size_t>(t) * 128;
                    float * qt = ba_.q_b.data() + static_cast<size_t>(t) * q_dim;
                    float * kt = ba_.k_b.data() + static_cast<size_t>(t) * kv_dim;
                    const float * vt = ba_.v_b.data() + static_cast<size_t>(t) * kv_dim;
                    for (int hd = 0; hd < nh; ++hd) apply_rope_head(qt + static_cast<size_t>(hd) * dh, ct, st);
                    for (int hk = 0; hk < nkv; ++hk) {
                        float * kh = kt + static_cast<size_t>(hk) * dh;
                        apply_rope_head(kh, ct, st);
                        quantize_q8_0(kh, kv.k_ptr(pos, hk), dh);
                        if (kv.v_q4) quantize_q4_0(vt + static_cast<size_t>(hk) * dh, kv.v4_ptr(pos, hk), dh);
                        else         quantize_q8_0(vt + static_cast<size_t>(hk) * dh, kv.v_ptr(pos, hk), dh);
                        if (kv.binkv.enabled()) kv.binkv.encode_and_store(pos, hk, kh);
                    }
                }
            };
            if (B >= 4) pool_->parallel_steal(B, 1, prep_kv);
            else prep_kv(0, B);
            if (kv.use_msa2 && !spec_tree_mode_) {
                int wp = p0;
                while ((wp & 15) != 15) ++wp;
                for (; wp < p0 + B; wp += 16) kv.update_k_idx_window(wp);
            }

            // Upgrade #4: Block-16 KV-Head-Shared TARKH-BinKV Prefill Selection for B >= 16!
            const bool use_binkv_prefill = (kv.binkv.enabled() && opts_.kv_sparse_k > 0 && !spec_tree_mode_ && B >= 16 &&
                                            (p0 + B) > (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k));
            if (use_binkv_prefill) {
                const int n_bk_blocks = (B + kBinKvPrefillBlk - 1) / kBinKvPrefillBlk;
                const int n_slots = n_bk_blocks * nkv;
                if (static_cast<int>(b_binkv_sel_.size()) < n_slots) {
                    b_binkv_sel_.resize(static_cast<size_t>(n_slots));
                }
                b_binkv_active_.assign(static_cast<size_t>(n_slots), 0u);
                const int bnw = kv.binkv.n_words;
                auto run_bk_sel = [&](int task0, int task1) {
                    for (int task = task0; task < task1; ++task) {
                        const int blk_i = task / nkv;
                        const int hk    = task % nkv;
                        const int t0    = blk_i * kBinKvPrefillBlk;
                        const int t1    = std::min(B, t0 + kBinKvPrefillBlk);
                        const int nb_b  = t1 - t0;
                        const int bk_len_block = p0 + t0;
                        const int h_kv_base = hk * gqa;
                        auto q_ptr = [&](int dt, int g) -> const float * {
                            return ba_.q_b.data() + static_cast<size_t>(t0 + dt) * q_dim + static_cast<size_t>(h_kv_base + g) * dh;
                        };
                        if (binkv_select_block_prefill(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk), q_ptr,
                                                       nb_b, gqa, dh, bnw, bk_len_block,
                                                       opts_.kv_sparse_k, opts_.kv_binkv_q4,
                                                       b_binkv_sel_[static_cast<size_t>(task)])) {
                            b_binkv_active_[static_cast<size_t>(task)] = 1u;
                        }
                    }
                };
                if (n_slots >= 2) pool_->parallel_steal(n_slots, 1, run_bk_sel);
                else run_bk_sel(0, n_slots);
            }

            // Upgrade 3 + 4: Tiled-8Q (kBR = min(max_bt, 8)) 2D (n_btiles x nkv) Shared-KV Batched FlashAttention!
            // Reads & dequants each KV slot ONCE across up to 8*gqa (=48) Q-heads while saturating 100% of CPU cores!
            // When use_binkv_prefill is active, snap bt_step to a divisor of kBinKvPrefillBlk (8/4/2/1) so each tile stays in 1 Block-16!
            const int bt_step = use_binkv_prefill
                ? ((max_bt >= 8) ? 8 : ((max_bt >= 4) ? 4 : ((max_bt >= 2) ? 2 : 1)))
                : std::min(max_bt, 8);
            const int n_btiles = (B + bt_step - 1) / bt_step;
            pool_->parallel_steal(n_btiles * nkv, 1, [&](int task0, int task1) {
                alignas(64) BlockQ8_0 qq[kMaxM][8];
                float dq[kMaxM][8];
                float m[kMaxM], se[kMaxM], sc[kMaxM];
                int act_idx[kMaxM];
                float act_w[kMaxM];
                alignas(64) float vf[256];
                static thread_local std::vector<float> acc_buf;
                if (acc_buf.size() < static_cast<size_t>(kMaxM) * dh) acc_buf.resize(static_cast<size_t>(kMaxM) * dh);
                float * acc = acc_buf.data();

                for (int task = task0; task < task1; ++task) {
                    const int bt_idx = task / nkv;
                    const int hk     = task % nkv;
                    const int hbase  = hk * gqa;
                    const int b0     = bt_idx * bt_step;
                    {
                        const int BT = std::min(bt_step, B - b0);
                        const int M = BT * gqa;
                        for (int b = 0; b < BT; ++b) {
                            const float * qt = ba_.q_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                            for (int g = 0; g < gqa; ++g) {
                                const int idx = b * gqa + g;
                                quantize_q8_0(qt + static_cast<size_t>(hbase + g) * dh, qq[idx], dh);
                                for (int blk = 0; blk < nb_d; ++blk) dq[idx][blk] = fp16_to_fp32(qq[idx][blk].d) * scale;
                                m[idx] = -1e30f;
                                se[idx] = 0.0f;
                            }
                        }
                        std::memset(acc, 0, static_cast<size_t>(M) * dh * sizeof(float));

                        const int max_s = p0 + b0 + BT;
                        auto attend_s_lim = [&](int s, int idx_lo, int idx_hi) {
                            if (idx_lo >= idx_hi) return;
                            const BlockQ8_0 * kp = kv.k_ptr(s, hk);

                            int idx = idx_lo;
                            for (; idx + 3 < idx_hi; idx += 4) {
                                dot_q8_0_q8_0_nb_4q(nb_d, kp,
                                                    qq[idx + 0], qq[idx + 1], qq[idx + 2], qq[idx + 3],
                                                    dq[idx + 0], dq[idx + 1], dq[idx + 2], dq[idx + 3],
                                                    sc[idx + 0], sc[idx + 1], sc[idx + 2], sc[idx + 3]);
                            }
                            if (idx < idx_hi) {
                                const int rem = idx_hi - idx;
                                const int i0 = idx;
                                const int i1 = (rem > 1) ? idx + 1 : i0;
                                const int i2 = (rem > 2) ? idx + 2 : i0;
                                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                                dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[i0], qq[i1], qq[i2], qq[i0],
                                                    dq[i0], dq[i1], dq[i2], dq[i0], t0, t1, t2, t3);
                                sc[i0] = t0;
                                if (rem > 1) sc[i1] = t1;
                                if (rem > 2) sc[i2] = t2;
                            }

                            int n_act = 0;
                            const bool tree_s = (spec_tree_mode_ && s >= p0 && (s - p0) < spec_tree_B_);
                            const uint64_t s_bit = tree_s ? (1ULL << (s - p0)) : 0ULL;
                            for (int i = idx_lo; i < idx_hi; ++i) {
                                if (tree_s) {
                                    const int tb = b0 + (i / gqa);
                                    if (tb < spec_tree_B_ && !(spec_tree_anc_mask_[tb] & s_bit)) continue;
                                }
                                float wi = 0.0f;
                                if (sc[i] > m[i]) {
                                    const float rs = fast_exp_neg(m[i] - sc[i]);
                                    se[i] = std::fmaf(se[i], rs, 1.0f);
                                    scale_f32_inplace(acc + static_cast<size_t>(i) * dh, dh, rs);
                                    m[i] = sc[i];
                                    wi = 1.0f;
                                } else if (sc[i] > m[i] - 16.0f) {
                                    wi = fast_exp_neg(sc[i] - m[i]);
                                    se[i] += wi;
                                }
                                if (wi > 0.0f) {
                                    act_idx[n_act] = i;
                                    act_w[n_act] = wi;
                                    ++n_act;
                                }
                            }
                            if (n_act == 0) return;

                            if (!kv.v_q4) {
                                const BlockQ8_0 * vp = kv.v_ptr(s, hk);
                                int k = 0;
                                for (; k + 3 < n_act; k += 4) {
                                    accum_q8_0_v_4q(nb_d,
                                                    acc + static_cast<size_t>(act_idx[k + 0]) * dh,
                                                    acc + static_cast<size_t>(act_idx[k + 1]) * dh,
                                                    acc + static_cast<size_t>(act_idx[k + 2]) * dh,
                                                    acc + static_cast<size_t>(act_idx[k + 3]) * dh,
                                                    vp, act_w[k + 0], act_w[k + 1], act_w[k + 2], act_w[k + 3]);
                                }
                                for (; k < n_act; ++k) {
                                    accum_q8_0_v(acc + static_cast<size_t>(act_idx[k]) * dh, vp, dh, act_w[k]);
                                }
                            } else {
                                dequant_q4_0_blocks(kv.v4_ptr(s, hk), vf, dh);
                                int k = 0;
                                for (; k + 3 < n_act; k += 4) {
                                    axpy_f32_4q(acc + static_cast<size_t>(act_idx[k + 0]) * dh,
                                                acc + static_cast<size_t>(act_idx[k + 1]) * dh,
                                                acc + static_cast<size_t>(act_idx[k + 2]) * dh,
                                                acc + static_cast<size_t>(act_idx[k + 3]) * dh,
                                                vf, dh, act_w[k + 0], act_w[k + 1], act_w[k + 2], act_w[k + 3]);
                                }
                                for (; k < n_act; ++k) {
                                    axpy_f32_inplace(acc + static_cast<size_t>(act_idx[k]) * dh, vf, dh, act_w[k]);
                                }
                            }
                        };
                        auto attend_s = [&](int s) {
                            const int b_first = std::max(0, s - (p0 + b0));
                            attend_s_lim(s, b_first * gqa, M);
                        };
                        const int past_base = p0 + b0;
                        const int n_blocks = past_base / KvLayer::kMsa2Blk;
                        const int k_req_blks = (opts_.kv_sparse_k > 0) ? std::max(1, (opts_.kv_sparse_k + KvLayer::kMsa2Blk - 1) / KvLayer::kMsa2Blk) : 0;
                        const int min_blocks = KvLayer::kMsa2SinkBlk + KvLayer::kMsa2LocalBlk + k_req_blks;
                        if (use_binkv_prefill) {
                            const int blk_i = b0 / kBinKvPrefillBlk;
                            const int t0_blk = blk_i * kBinKvPrefillBlk;
                            const int bk_slot = blk_i * nkv + hk;
                            const bool do_exact_last = (exact_last_tok && (b0 + BT == B) &&
                                                        (p0 + B) > (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k));
                            const int BT_shared = do_exact_last ? (BT - 1) : BT;
                            const int M_shared = BT_shared * gqa;
                            if (BT_shared > 0) {
                                const int max_s_sh = p0 + b0 + BT_shared;
                                if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                    for (int s : b_binkv_sel_[static_cast<size_t>(bk_slot)]) {
                                        attend_s_lim(s, 0, M_shared);
                                    }
                                    for (int s = p0 + t0_blk; s < max_s_sh; ++s) {
                                        const int b_first = std::max(0, s - (p0 + b0));
                                        attend_s_lim(s, b_first * gqa, M_shared);
                                    }
                                } else {
                                    for (int s = 0; s < max_s_sh; ++s) {
                                        const int b_first = std::max(0, s - (p0 + b0));
                                        attend_s_lim(s, b_first * gqa, M_shared);
                                    }
                                }
                            }
                            if (do_exact_last) {
                                static thread_local std::vector<int> tl_bk_last;
                                static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                                if (static_cast<int>(tl_q_bk.size()) < gqa) tl_q_bk.resize(static_cast<size_t>(gqa));
                                const float * q_last = ba_.q_b.data() + static_cast<size_t>(B - 1) * q_dim;
                                for (int g = 0; g < gqa; ++g) {
                                    binkv_encode_query_q8(q_last + static_cast<size_t>(hbase + g) * dh, dh,
                                                          tl_q_bk[static_cast<size_t>(g)], opts_.kv_binkv_q4);
                                }
                                const int lo_last = (BT - 1) * gqa;
                                if (binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                   tl_q_bk.data(), gqa, dh, kv.binkv.n_words,
                                                                   p0 + B, opts_.kv_sparse_k, tl_bk_last)) {
                                    for (int s : tl_bk_last) attend_s_lim(s, lo_last, M);
                                } else {
                                    for (int s = 0; s < p0 + B; ++s) attend_s_lim(s, lo_last, M);
                                }
                            }
                        } else if (kv.binkv.enabled() && opts_.kv_sparse_k > 0 && B < 16 &&
                            past_base > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k) {
                            static thread_local std::vector<int> tl_bk_one;
                            static thread_local std::vector<int> tl_bk_union;
                            tl_bk_union.clear();
                            const int bnw = kv.binkv.n_words;
                            for (int b = 0; b < BT; ++b) {
                                const float * qt = ba_.q_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                                static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                                if (static_cast<int>(tl_q_bk.size()) < gqa) tl_q_bk.resize(static_cast<size_t>(gqa));
                                for (int g = 0; g < gqa; ++g) {
                                    binkv_encode_query_q8(qt + static_cast<size_t>(hbase + g) * dh, dh, tl_q_bk[static_cast<size_t>(g)], opts_.kv_binkv_q4);
                                }
                                if (binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                   tl_q_bk.data(), gqa, dh, bnw, past_base, opts_.kv_sparse_k, tl_bk_one)) {
                                    tl_bk_union.insert(tl_bk_union.end(), tl_bk_one.begin(), tl_bk_one.end());
                                }
                            }
                            if (!tl_bk_union.empty()) {
                                std::sort(tl_bk_union.begin(), tl_bk_union.end());
                                tl_bk_union.erase(std::unique(tl_bk_union.begin(), tl_bk_union.end()), tl_bk_union.end());
                                for (int s : tl_bk_union) attend_s(s);
                                for (int s = past_base; s < max_s; ++s) attend_s(s);
                            } else {
                                for (int s = 0; s < max_s; ++s) attend_s(s);
                            }
                        } else if (opts_.kv_sparse_k > 0 && kv.use_msa2 && B < 16 && n_blocks > min_blocks) {
                            const int mid_start = KvLayer::kMsa2SinkBlk;
                            const int mid_end = n_blocks - KvLayer::kMsa2LocalBlk;
                            const int n_mid = mid_end - mid_start;
                            const int k_keep = std::min(k_req_blks, n_mid);
                            static thread_local std::vector<QuestQueryPre1> tl_qpre;
                            static thread_local std::vector<float> tl_scores;
                            static thread_local std::vector<float> tl_rmax;
                            if (static_cast<int>(tl_qpre.size()) < M) tl_qpre.resize(static_cast<size_t>(M));
                            for (int b = 0; b < BT; ++b) {
                                const float * qt = ba_.q_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                                for (int g = 0; g < gqa; ++g) {
                                    prepare_quest_query_1q(qt + static_cast<size_t>(hbase + g) * dh, tl_qpre[static_cast<size_t>(b * gqa + g)]);
                                }
                            }
                            static thread_local std::vector<uint32_t> tl_packed;
                            static thread_local std::vector<int> tl_sel;
                            tl_scores.resize(static_cast<size_t>(n_mid) * static_cast<size_t>(M));
                            tl_rmax.assign(static_cast<size_t>(M), -1e30f);
                            auto eval_blk_m = [&](int blk, float * dst_row) {
                                const QuestLandmark & lm = kv.quest_lm(blk, hk);
                                int idx = 0;
                                for (; idx + 3 < M; idx += 4) {
                                    float u0, u1, u2, u3;
                                    quest_block_ub_4q_sdot_vec(lm, tl_qpre[idx], tl_qpre[idx + 1], tl_qpre[idx + 2], tl_qpre[idx + 3], u0, u1, u2, u3);
                                    u0 *= scale; u1 *= scale; u2 *= scale; u3 *= scale;
                                    if (dst_row) { dst_row[idx] = u0; dst_row[idx + 1] = u1; dst_row[idx + 2] = u2; dst_row[idx + 3] = u3; }
                                    if (u0 > tl_rmax[idx])     tl_rmax[idx]     = u0;
                                    if (u1 > tl_rmax[idx + 1]) tl_rmax[idx + 1] = u1;
                                    if (u2 > tl_rmax[idx + 2]) tl_rmax[idx + 2] = u2;
                                    if (u3 > tl_rmax[idx + 3]) tl_rmax[idx + 3] = u3;
                                }
                                for (; idx < M; ++idx) {
                                    const float u = quest_block_ub_1q_sdot(lm, tl_qpre[idx]) * scale;
                                    if (dst_row) dst_row[idx] = u;
                                    if (u > tl_rmax[idx]) tl_rmax[idx] = u;
                                }
                            };
                            for (int blk = 0; blk < mid_start; ++blk) eval_blk_m(blk, nullptr);
                            for (int blk = mid_end; blk < n_blocks; ++blk) eval_blk_m(blk, nullptr);
                            for (int bi = 0; bi < n_mid; ++bi) {
                                eval_blk_m(mid_start + bi, tl_scores.data() + static_cast<size_t>(bi) * M);
                            }
                            // Per-token union of Top-k_keep Softmax-Calibrated Quest blocks:
                            // Guarantees EVERY token in the verify tile receives 100% of its exact B=1 Top-K blocks
                            // while preserving single-pass shared KV bandwidth across all BT * gqa query heads!
                            tl_packed.resize(static_cast<size_t>(n_mid));
                            tl_sel.clear();
                            tl_sel.reserve(static_cast<size_t>(BT) * static_cast<size_t>(k_keep));
                            for (int b = 0; b < BT; ++b) {
                                const int m0 = b * gqa;
                                for (int bi = 0; bi < n_mid; ++bi) {
                                    const float * row = tl_scores.data() + static_cast<size_t>(bi) * M + m0;
                                    float best = -65000.0f;
                                    for (int g = 0; g < gqa; ++g) {
                                        const float rel = row[g] - tl_rmax[static_cast<size_t>(m0 + g)];
                                        if (rel > best) best = rel;
                                    }
                                    tl_packed[static_cast<size_t>(bi)] = pack_msa2_score_id(best, static_cast<uint16_t>(mid_start + bi));
                                }
                                std::nth_element(tl_packed.begin(), tl_packed.begin() + k_keep, tl_packed.end(), std::greater<uint32_t>());
                                for (int i = 0; i < k_keep; ++i) {
                                    tl_sel.push_back(static_cast<int>(tl_packed[static_cast<size_t>(i)] & 0xFFFFu));
                                }
                            }
                            std::sort(tl_sel.begin(), tl_sel.end());
                            tl_sel.erase(std::unique(tl_sel.begin(), tl_sel.end()), tl_sel.end());
                            for (int s = 0; s < KvLayer::kMsa2SinkBlk * KvLayer::kMsa2Blk; ++s) attend_s(s);
                            for (int blk : tl_sel) {
                                const int s0 = blk * KvLayer::kMsa2Blk;
                                for (int ds = 0; ds < KvLayer::kMsa2Blk; ++ds) attend_s(s0 + ds);
                            }
                            for (int s = mid_end * KvLayer::kMsa2Blk; s < max_s; ++s) attend_s(s);
                        } else {
                            for (int s = 0; s < max_s; ++s) attend_s(s);
                        }

                        for (int b = 0; b < BT; ++b) {
                            float * ot = ba_.aout_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                            for (int g = 0; g < gqa; ++g) {
                                const int idx = b * gqa + g;
                                const float inv_e = 1.0f / std::max(se[idx], 1e-12f);
                                const float * src = acc + static_cast<size_t>(idx) * dh;
                                float * oh = ot + static_cast<size_t>(hbase + g) * dh;
                                for (int i = 0; i < dh; ++i) oh[i] = src[i] * inv_e;
                            }
                        }
                    }
                }
            });
        } else {
            // Opt-in SSD/UFS paged KV path: ensure slots & write in token order on main thread (race-free msync/madvise)
            for (int t = 0; t < B; ++t) {
                const int pos = p0 + t;
                kv_paged_.ensure_slot(kv_idx, pos);
                const float * ct = ba_.rope_ct.data() + static_cast<size_t>(t) * 128;
                const float * st = ba_.rope_st.data() + static_cast<size_t>(t) * 128;
                float * qt = ba_.q_b.data() + static_cast<size_t>(t) * q_dim;
                float * kt = ba_.k_b.data() + static_cast<size_t>(t) * kv_dim;
                const float * vt = ba_.v_b.data() + static_cast<size_t>(t) * kv_dim;
                for (int hd = 0; hd < nh; ++hd) apply_rope_head(qt + static_cast<size_t>(hd) * dh, ct, st);
                const bool has_bk_p = (kv_idx < static_cast<int>(binkv_paged_.size()) && binkv_paged_[static_cast<size_t>(kv_idx)].enabled());
                for (int hk = 0; hk < nkv; ++hk) {
                    float * kh = kt + static_cast<size_t>(hk) * dh;
                    apply_rope_head(kh, ct, st);
                    kv_paged_.write_kv(kv_idx, pos, hk, kh, vt + static_cast<size_t>(hk) * dh);
                    if (has_bk_p) binkv_paged_[static_cast<size_t>(kv_idx)].encode_and_store(pos, hk, kh);
                }
            }
            pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
                alignas(64) BlockQ8_0 qq[kMaxM][8];
                float dq[kMaxM][8];
                float m[kMaxM], se[kMaxM], sc[kMaxM];
                int act_idx[kMaxM];
                float act_w[kMaxM];
                alignas(64) float vf[256];
                static thread_local std::vector<float> acc_buf;
                if (acc_buf.size() < static_cast<size_t>(kMaxM) * dh) acc_buf.resize(static_cast<size_t>(kMaxM) * dh);
                float * acc = acc_buf.data();

                for (int hk = hk0; hk < hk1; ++hk) {
                    const int hbase = hk * gqa;
                    for (int b0 = 0; b0 < B; b0 += max_bt) {
                        const int BT = std::min(max_bt, B - b0);
                        const int M = BT * gqa;
                        for (int b = 0; b < BT; ++b) {
                            const float * qt = ba_.q_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                            for (int g = 0; g < gqa; ++g) {
                                const int idx = b * gqa + g;
                                quantize_q8_0(qt + static_cast<size_t>(hbase + g) * dh, qq[idx], dh);
                                for (int blk = 0; blk < nb_d; ++blk) dq[idx][blk] = fp16_to_fp32(qq[idx][blk].d) * scale;
                                m[idx] = -1e30f;
                                se[idx] = 0.0f;
                            }
                        }
                        std::memset(acc, 0, static_cast<size_t>(M) * dh * sizeof(float));

                        const int max_s = p0 + b0 + BT;
                        for (int s0 = 0; s0 < max_s; ) {
                            const int pg = s0 >> PagedKvStore::kPageShift;
                            const int off = s0 & PagedKvStore::kPageMask;
                            const int chunk = std::min(max_s - s0, PagedKvStore::kPageSize - off);
                            const bool is_q4 = kv_paged_.is_page_q4(kv_idx, pg);
                            if (!is_q4) {
                                const BlockQ8_0 * kp = kv_paged_.k_page_head(kv_idx, pg, hk) + static_cast<size_t>(off) * nb_d;
                                const BlockQ8_0 * vp = kv_paged_.v_page_head(kv_idx, pg, hk) + static_cast<size_t>(off) * nb_d;
                                for (int ds = 0; ds < chunk; ++ds, kp += nb_d, vp += nb_d) {
                                    const int s = s0 + ds;
                                    const int b_first = std::max(0, s - (p0 + b0));
                                    const int idx_start = b_first * gqa;
                                    int idx = idx_start;
                                    for (; idx + 3 < M; idx += 4) {
                                        dot_q8_0_q8_0_nb_4q(nb_d, kp,
                                                            qq[idx + 0], qq[idx + 1], qq[idx + 2], qq[idx + 3],
                                                            dq[idx + 0], dq[idx + 1], dq[idx + 2], dq[idx + 3],
                                                            sc[idx + 0], sc[idx + 1], sc[idx + 2], sc[idx + 3]);
                                    }
                                    if (idx < M) {
                                        const int rem = M - idx;
                                        const int i0 = idx;
                                        const int i1 = (rem > 1) ? idx + 1 : i0;
                                        const int i2 = (rem > 2) ? idx + 2 : i0;
                                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                                        dot_q8_0_q8_0_nb_4q(nb_d, kp, qq[i0], qq[i1], qq[i2], qq[i0],
                                                            dq[i0], dq[i1], dq[i2], dq[i0], t0, t1, t2, t3);
                                        sc[i0] = t0;
                                        if (rem > 1) sc[i1] = t1;
                                        if (rem > 2) sc[i2] = t2;
                                    }
                                    int n_act = 0;
                                    for (int i = idx_start; i < M; ++i) {
                                        float wi = 0.0f;
                                        if (sc[i] > m[i]) {
                                            const float rs = fast_exp_neg(m[i] - sc[i]);
                                            se[i] = std::fmaf(se[i], rs, 1.0f);
                                            scale_f32_inplace(acc + static_cast<size_t>(i) * dh, dh, rs);
                                            m[i] = sc[i];
                                            wi = 1.0f;
                                        } else if (sc[i] > m[i] - 16.0f) {
                                            wi = fast_exp_neg(sc[i] - m[i]);
                                            se[i] += wi;
                                        }
                                        if (wi > 0.0f) { act_idx[n_act] = i; act_w[n_act] = wi; ++n_act; }
                                    }
                                    if (n_act == 0) continue;
                                    int k = 0;
                                    for (; k + 3 < n_act; k += 4) {
                                        accum_q8_0_v_4q(nb_d,
                                                        acc + static_cast<size_t>(act_idx[k + 0]) * dh,
                                                        acc + static_cast<size_t>(act_idx[k + 1]) * dh,
                                                        acc + static_cast<size_t>(act_idx[k + 2]) * dh,
                                                        acc + static_cast<size_t>(act_idx[k + 3]) * dh,
                                                        vp, act_w[k + 0], act_w[k + 1], act_w[k + 2], act_w[k + 3]);
                                    }
                                    for (; k < n_act; ++k) {
                                        accum_q8_0_v(acc + static_cast<size_t>(act_idx[k]) * dh, vp, dh, act_w[k]);
                                    }
                                }
                            } else {
                                const BlockQ4_0 * kp4 = kv_paged_.k_page_head_q4(kv_idx, pg, hk) + static_cast<size_t>(off) * nb_d;
                                const BlockQ4_0 * vp4 = kv_paged_.v_page_head_q4(kv_idx, pg, hk) + static_cast<size_t>(off) * nb_d;
                                for (int ds = 0; ds < chunk; ++ds, kp4 += nb_d, vp4 += nb_d) {
                                    const int s = s0 + ds;
                                    const int b_first = std::max(0, s - (p0 + b0));
                                    const int idx_start = b_first * gqa;
                                    for (int i = idx_start; i < M; ++i) {
                                        sc[i] = dot_q4_0_q8_0_1r(dh, kp4, qq[i]) * scale;
                                    }
                                    int n_act = 0;
                                    for (int i = idx_start; i < M; ++i) {
                                        float wi = 0.0f;
                                        if (sc[i] > m[i]) {
                                            const float rs = fast_exp_neg(m[i] - sc[i]);
                                            se[i] = std::fmaf(se[i], rs, 1.0f);
                                            scale_f32_inplace(acc + static_cast<size_t>(i) * dh, dh, rs);
                                            m[i] = sc[i];
                                            wi = 1.0f;
                                        } else if (sc[i] > m[i] - 16.0f) {
                                            wi = fast_exp_neg(sc[i] - m[i]);
                                            se[i] += wi;
                                        }
                                        if (wi > 0.0f) { act_idx[n_act] = i; act_w[n_act] = wi; ++n_act; }
                                    }
                                    if (n_act == 0) continue;
                                    dequant_q4_0_blocks(vp4, vf, dh);
                                    int k = 0;
                                    for (; k + 3 < n_act; k += 4) {
                                        axpy_f32_4q(acc + static_cast<size_t>(act_idx[k + 0]) * dh,
                                                    acc + static_cast<size_t>(act_idx[k + 1]) * dh,
                                                    acc + static_cast<size_t>(act_idx[k + 2]) * dh,
                                                    acc + static_cast<size_t>(act_idx[k + 3]) * dh,
                                                    vf, dh, act_w[k + 0], act_w[k + 1], act_w[k + 2], act_w[k + 3]);
                                    }
                                    for (; k < n_act; ++k) {
                                        axpy_f32_inplace(acc + static_cast<size_t>(act_idx[k]) * dh, vf, dh, act_w[k]);
                                    }
                                }
                            }
                            s0 += chunk;
                        }

                        for (int b = 0; b < BT; ++b) {
                            float * ot = ba_.aout_b.data() + static_cast<size_t>(b0 + b) * q_dim;
                            for (int g = 0; g < gqa; ++g) {
                                const int idx = b * gqa + g;
                                const float inv_e = 1.0f / std::max(se[idx], 1e-12f);
                                const float * src = acc + static_cast<size_t>(idx) * dh;
                                float * oh = ot + static_cast<size_t>(hbase + g) * dh;
                                for (int i = 0; i < dh; ++i) oh[i] = src[i] * inv_e;
                            }
                        }
                    }
                }
            });
        }
        if (pdet) prof_.attn_kv_ms += pms(t2);

        auto t3 = pdet ? PClk::now() : PClk::time_point{};
        if (tarkh_mode_) {
            int n_a8_o = 0;
            tarkh_proj_batch(ly.f_wo, B, ba_.aout_b.data(), q_dim, ba_.out_b.data(), H, n_a8_o);
        } else {
            matvec_batch_parallel(*ly.wo, B, ba_.aout_b.data(), q_dim, ba_.out_b.data(), H);
        }
        if (pdet) prof_.attn_proj_ms += pms(t3);

        auto t4 = pdet ? PClk::now() : PClk::time_point{};
        if (tarkh_mode_) {
            for (int t = 0; t < B; ++t) {
                add_inplace(h_b + static_cast<size_t>(t) * H, ba_.out_b.data() + static_cast<size_t>(t) * H, H);
            }
            norm_batch(B, h_b, ly.ffn_norm_f32.data(), ba_.xn_b.data());
        } else {
            const bool p10 = (ly.wgate->type == TensorType::Q4_0 && find_q40(ly.wgate) != nullptr);
            const bool p20 = (ly.wup->type == TensorType::Q4_0 && find_q40(ly.wup) != nullptr);
            const bool wq8k = needs_q8k(ly.wgate->type) || needs_q8k(ly.wup->type);
            const bool wq8  = (!needs_q8k(ly.wgate->type) && ly.wgate->type != TensorType::F32 && !p10) ||
                              (!needs_q8k(ly.wup->type) && ly.wup->type != TensorType::F32 && !p20);
            const bool wpre = p10 || p20;
            const int np = (B + 1) / 2;
            auto do_add_norm_q = [&](int k0, int k1) {
                for (int kp = k0; kp < k1; ++kp) {
                    const int t0_k = 2 * kp;
                    const int t1_k = std::min(B, t0_k + 2);
                    for (int t = t0_k; t < t1_k; ++t) {
                        float * ht = h_b + static_cast<size_t>(t) * H;
                        float * xnt = ba_.xn_b.data() + static_cast<size_t>(t) * H;
                        add_inplace(ht, ba_.out_b.data() + static_cast<size_t>(t) * H, H);
                        rmsnorm_1d(ht, ly.ffn_norm_f32.data(), xnt, H, cfg_.rms_eps);
                        quant_one_tok(t, xnt, H, wq8k, wq8, wpre);
                    }
                    pack_pair_k(kp, B, H, wq8k, wpre);
                }
            };
            if (np >= 2) pool_->parallel_steal(np, 1, do_add_norm_q);
            else do_add_norm_q(0, np);
            finalize_pre32_blk(B, H, wpre);
        }
        if (pdet) prof_.norm_ms += pms(t4);

        auto t5 = pdet ? PClk::now() : PClk::time_point{};
        if (tarkh_mode_) {
            int n_a8_m = 0;
            // Tarkh-Turbo v16.6: Single-barrier Fused Gate+Up TVQ projection + in-thread SiLU*mul (-44 barriers/rd!)
            const bool can_fuse_gu = pool_ && pool_->n_threads() > 1 && B <= 64 &&
                ly.f_wgate.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wup.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wgate.N == FF && ly.f_wup.N == FF &&
                ly.f_wgate.rot_in == ly.f_wup.rot_in &&
                ly.f_wgate.sign_in_bits == ly.f_wup.sign_in_bits &&
                ly.f_wgate.perm_in_ptr == ly.f_wup.perm_in_ptr;
            if (can_fuse_gu) {
                if (const qc::tarkh::QuantInputA8 * xqs = tarkh_get_a8_batch(ly.f_wgate, B, ba_.xn_b.data(), H, n_a8_m)) {
                    float * ygp[64];
                    float * yup[64];
                    for (int t = 0; t < B; ++t) {
                        ygp[t] = ba_.g_b.data() + static_cast<size_t>(t) * FF;
                        yup[t] = ba_.u_b.data() + static_cast<size_t>(t) * FF;
                    }
                    pool_->parallel_steal(FF, 64, [&](int r0, int r1) {
                        qc::tarkh::matmul_batch_q8(ly.f_wgate.tvq, xqs, B, ygp, nullptr, r0, r1);
                        qc::tarkh::matmul_batch_q8(ly.f_wup.tvq,   xqs, B, yup, nullptr, r0, r1);
                        for (int t = 0; t < B; ++t) {
                            float * g = ygp[t];
                            const float * u = yup[t];
#if defined(__aarch64__)
                            int i = r0;
                            for (; i + 3 < r1; i += 4) vst1q_f32(g + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
                            for (; i < r1; ++i) g[i] = silu_f(g[i]) * u[i];
#else
                            for (int i = r0; i < r1; ++i) g[i] = silu_f(g[i]) * u[i];
#endif
                        }
                    });
                } else {
                    tarkh_proj_batch(ly.f_wgate, B, ba_.xn_b.data(), H, ba_.g_b.data(), FF, n_a8_m);
                    tarkh_proj_batch(ly.f_wup,   B, ba_.xn_b.data(), H, ba_.u_b.data(), FF, n_a8_m);
                    for (int t = 0; t < B; ++t) {
                        float * g = ba_.g_b.data() + static_cast<size_t>(t) * FF;
                        const float * u = ba_.u_b.data() + static_cast<size_t>(t) * FF;
                        for (int i = 0; i < FF; ++i) g[i] = silu_f(g[i]) * u[i];
                    }
                }
            } else {
                tarkh_proj_batch(ly.f_wgate, B, ba_.xn_b.data(), H, ba_.g_b.data(), FF, n_a8_m);
                tarkh_proj_batch(ly.f_wup,   B, ba_.xn_b.data(), H, ba_.u_b.data(), FF, n_a8_m);
                auto do_silu = [&](int t0_s, int t1_s) {
                    for (int t = t0_s; t < t1_s; ++t) {
                        float * g = ba_.g_b.data() + static_cast<size_t>(t) * FF;
                        const float * u = ba_.u_b.data() + static_cast<size_t>(t) * FF;
#if defined(__aarch64__)
                        int i = 0;
                        for (; i + 3 < FF; i += 4) vst1q_f32(g + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
                        for (; i < FF; ++i) g[i] = silu_f(g[i]) * u[i];
#else
                        for (int i = 0; i < FF; ++i) g[i] = silu_f(g[i]) * u[i];
#endif
                    }
                };
                if (B >= 4 && pool_->n_threads() > 1) pool_->parallel_steal(B, 1, do_silu);
                else do_silu(0, B);
            }
            int n_a8_d = 0;
            tarkh_proj_batch(ly.f_wdown, B, ba_.g_b.data(), FF, ba_.out_b.data(), H, n_a8_d);
        } else {
            matvec_pair_batch_fused(*ly.wgate, *ly.wup, B, ba_.xn_b.data(), H, ba_.g_b.data(), FF, ba_.u_b.data(), FF, /*x_prepped=*/true);
            {
                const bool pd0 = (ly.wdown->type == TensorType::Q4_0 && find_q40(ly.wdown) != nullptr);
                const bool dq8k = needs_q8k(ly.wdown->type);
                const bool dq8  = !dq8k && ly.wdown->type != TensorType::F32 && !pd0;
                const int np = (B + 1) / 2;
                auto do_silu_q = [&](int k0, int k1) {
                    for (int kp = k0; kp < k1; ++kp) {
                        const int t0_k = 2 * kp;
                        const int t1_k = std::min(B, t0_k + 2);
                        for (int t = t0_k; t < t1_k; ++t) {
                            float * g = ba_.g_b.data() + static_cast<size_t>(t) * FF;
                            const float * u = ba_.u_b.data() + static_cast<size_t>(t) * FF;
#if defined(__aarch64__)
                            int i = 0;
                            for (; i + 3 < FF; i += 4) vst1q_f32(g + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
                            for (; i < FF; ++i) g[i] = silu_f(g[i]) * u[i];
#else
                            for (int i = 0; i < FF; ++i) g[i] = silu_f(g[i]) * u[i];
#endif
                            quant_one_tok(t, g, FF, dq8k, dq8, pd0);
                        }
                        pack_pair_k(kp, B, FF, dq8k, pd0);
                    }
                };
                if (np >= 2) pool_->parallel_steal(np, 1, do_silu_q);
                else do_silu_q(0, np);
                finalize_pre32_blk(B, FF, pd0);
            }
            matvec_batch_parallel(*ly.wdown, B, ba_.g_b.data(), FF, ba_.out_b.data(), H, /*x_prepped=*/true);
        }
        if (pdet) prof_.ffn_ms += pms(t5);

        auto t6 = pdet ? PClk::now() : PClk::time_point{};
        for (int t = 0; t < B; ++t) {
            add_inplace(h_b + static_cast<size_t>(t) * H, ba_.out_b.data() + static_cast<size_t>(t) * H, H);
        }
        if (pdet) prof_.norm_ms += pms(t6);
    }

    void compute_lm_head(const float * h, float * dst) {
        const int V = cfg_.n_vocab;
        if (tarkh_mode_) {
            const float * hp[1] = { h };
            const int N_out = tarkh_lm_head_.N;
            if (N_out == V) {
                float * yp[1] = { dst };
                if (opts_.hot_head_tau <= 0.0f) {
                    qc::tarkh::exact_lm_head_batch(
                        tarkh_lm_head_, &tarkh_exact_head_idx_, hp, 1, yp, V, 166096, V, pool_,
                        exact_spec_greedy_, nullptr, nullptr,
                        exact_probe_ids_.empty() ? nullptr : exact_probe_ids_.data(),
                        static_cast<int>(exact_probe_ids_.size()), 0.0f,
                        &tarkh_exact_pruned_tokens_, &tarkh_exact_skipped_strips_);
                } else {
                    qc::tarkh::hot_head_indexed_cascade_batch(
                        tarkh_lm_head_, tarkh_hot_head_, hp, 1, yp, V, opts_.hot_head_tau, 166096, V, pool_,
                        &tarkh_hot_hits_, &tarkh_cold_fallbacks_);
                }
            } else {
                if (static_cast<int>(tarkh_logits_pad_.size()) < N_out) {
                    tarkh_logits_pad_.resize(static_cast<size_t>(N_out));
                }
                float * yp[1] = { tarkh_logits_pad_.data() };
                if (opts_.hot_head_tau <= 0.0f) {
                    qc::tarkh::exact_lm_head_batch(
                        tarkh_lm_head_, &tarkh_exact_head_idx_, hp, 1, yp, V, 166096, V, pool_,
                        exact_spec_greedy_, nullptr, nullptr,
                        exact_probe_ids_.empty() ? nullptr : exact_probe_ids_.data(),
                        static_cast<int>(exact_probe_ids_.size()), 0.0f,
                        &tarkh_exact_pruned_tokens_, &tarkh_exact_skipped_strips_);
                } else {
                    qc::tarkh::hot_head_indexed_cascade_batch(
                        tarkh_lm_head_, tarkh_hot_head_, hp, 1, yp, V, opts_.hot_head_tau, 166096, V, pool_,
                        &tarkh_hot_hits_, &tarkh_cold_fallbacks_);
                }
                std::memcpy(dst, tarkh_logits_pad_.data(), static_cast<size_t>(V) * sizeof(float));
            }
            return;
        }
        if (!codec_enabled_) {
            matvec_1_parallel(*output_, h, dst);
            return;
        }
        std::fill(dst, dst + V, -1e9f);
        const int k = cfg_.n_embd;
        const bool is_f32 = (output_->type == TensorType::F32);
        const bool is_q8k = needs_q8k(output_->type);
        if (codec_out_q6k_.valid()) {
            prep_x_1(h, k, true, false, false);
            if (codec_tmp_1_.size() < static_cast<size_t>(codec_active_n_)) codec_tmp_1_.resize(static_cast<size_t>(codec_active_n_));
            const bool use_hot = (opts_.hot_head_tau > 0.0f && codec_hot16_n_ > 0 && codec_hot16_n_ < codec_active_n_);
            auto eval_stage = [&](int s_beg, int s_end, float & top1, float & top2) {
                if (s_end <= s_beg) return;
                const int sn = s_end - s_beg;
                pool_->parallel_steal(sn, 256, [&](int o0, int o1) {
                    matvec_packed_q6_K(codec_out_q6k_, s_beg + o0, s_beg + o1, x_q8k_.data(), codec_tmp_1_.data());
                });
                for (int i = s_beg; i < s_end; ++i) {
                    const float v = codec_tmp_1_[static_cast<size_t>(i)];
                    dst[codec_out_ids_[static_cast<size_t>(i)]] = v;
                    if (use_hot) {
                        if (v > top1) { top2 = top1; top1 = v; }
                        else if (v > top2) { top2 = v; }
                    }
                }
            };
            float top1 = -1e30f, top2 = -1e30f;
            if (!use_hot) {
                eval_stage(0, codec_active_n_, top1, top2);
            } else {
                // Stage 1: Hot-16K (~34 MiB) with stricter margin (+2.5) so unsorted BPE merges never flip tokens!
                const float tau_s1 = std::max(opts_.hot_head_tau * 1.5f, opts_.hot_head_tau + 2.5f);
                eval_stage(0, codec_hot16_n_, top1, top2);
                if ((top1 - top2) < tau_s1 && codec_hot_n_ > codec_hot16_n_) {
                    // Stage 2: Warm-64K
                    eval_stage(codec_hot16_n_, codec_hot_n_, top1, top2);
                }
                if ((top1 - top2) < opts_.hot_head_tau && codec_active_n_ > codec_hot_n_) {
                    // Stage 3: Cold-Tail (0-ULP exact!)
                    eval_stage(codec_hot_n_, codec_active_n_, top1, top2);
                }
            }
            return;
        }
        if (!codec_out_packed_.empty()) {
            prep_x_1(h, k, is_q8k, !is_f32 && !is_q8k, false);
            const size_t rs = output_->row_bytes();
            if (codec_tmp_1_.size() < static_cast<size_t>(codec_active_n_)) codec_tmp_1_.resize(static_cast<size_t>(codec_active_n_));
            pool_->parallel_steal(codec_active_n_, 256, [&](int r0, int r1) {
                matvec_rows(output_->type, codec_out_packed_.data(), rs, k, r0, r1, h, x_q8_.data(), x_q8k_.data(), codec_tmp_1_.data());
            });
            for (int i = 0; i < codec_active_n_; ++i) {
                dst[codec_out_ids_[static_cast<size_t>(i)]] = codec_tmp_1_[static_cast<size_t>(i)];
            }
            return;
        }
        const PackedQ4_K * pk4k = (output_->type == TensorType::Q4_K) ? find_q4k(output_) : nullptr;
        const PackedQ4_0 * pk40 = (output_->type == TensorType::Q4_0) ? find_q40(output_) : nullptr;
        const PackedQ6_K * pk6k = (output_->type == TensorType::Q6_K) ? find_q6k(output_) : nullptr;
        prep_x_1(h, k, is_q8k, !is_f32 && !is_q8k, pk40 != nullptr);
        const int ng = static_cast<int>(codec_active_groups_.size());
        pool_->parallel_steal(ng, 64, [&](int i0, int i1) {
            for (int idx = i0; idx < i1; ++idx) {
                const int r0 = codec_active_groups_[static_cast<size_t>(idx)] * 4;
                const int r1 = std::min(r0 + 4, V);
                mv_sub_1(*output_, pk4k, pk40, pk6k, r0, r1, h, dst);
                for (int r = r0; r < r1; ++r) {
                    if (!codec_active_[static_cast<size_t>(r)]) dst[r] = -1e9f;
                }
            }
        });
    }

    void compute_lm_head_batch(const float * const * hs, int B, float * const * ys,
                               const int32_t * tree_tokens = nullptr, const int * tree_parents = nullptr) {
        const int V = cfg_.n_vocab;
        if (tarkh_mode_) {
            const int N_out = tarkh_lm_head_.N;
            if (N_out == V) {
                if (opts_.hot_head_tau <= 0.0f) {
                    qc::tarkh::exact_lm_head_batch(
                        tarkh_lm_head_, &tarkh_exact_head_idx_, hs, B, ys, V, 166096, V, pool_,
                        exact_spec_greedy_, tree_tokens, tree_parents,
                        exact_probe_ids_.empty() ? nullptr : exact_probe_ids_.data(),
                        static_cast<int>(exact_probe_ids_.size()), 0.0f,
                        &tarkh_exact_pruned_tokens_, &tarkh_exact_skipped_strips_);
                } else {
                    qc::tarkh::hot_head_indexed_cascade_batch(
                        tarkh_lm_head_, tarkh_hot_head_, hs, B, ys, V, opts_.hot_head_tau, 166096, V, pool_,
                        &tarkh_hot_hits_, &tarkh_cold_fallbacks_, tree_tokens, tree_parents);
                }
            } else {
                const size_t need = static_cast<size_t>(B) * static_cast<size_t>(N_out);
                if (tarkh_logits_pad_.size() < need) tarkh_logits_pad_.resize(need);
                if (static_cast<int>(tarkh_ys_tmp_.size()) < B) tarkh_ys_tmp_.resize(static_cast<size_t>(B));
                for (int t = 0; t < B; ++t) {
                    tarkh_ys_tmp_[static_cast<size_t>(t)] =
                        tarkh_logits_pad_.data() + static_cast<size_t>(t) * static_cast<size_t>(N_out);
                }
                if (opts_.hot_head_tau <= 0.0f) {
                    qc::tarkh::exact_lm_head_batch(
                        tarkh_lm_head_, &tarkh_exact_head_idx_, hs, B, tarkh_ys_tmp_.data(), V, 166096, V, pool_,
                        exact_spec_greedy_, tree_tokens, tree_parents,
                        exact_probe_ids_.empty() ? nullptr : exact_probe_ids_.data(),
                        static_cast<int>(exact_probe_ids_.size()), 0.0f,
                        &tarkh_exact_pruned_tokens_, &tarkh_exact_skipped_strips_);
                } else {
                    qc::tarkh::hot_head_indexed_cascade_batch(
                        tarkh_lm_head_, tarkh_hot_head_, hs, B, tarkh_ys_tmp_.data(), V, opts_.hot_head_tau, 166096, V, pool_,
                        &tarkh_hot_hits_, &tarkh_cold_fallbacks_, tree_tokens, tree_parents);
                }
                for (int t = 0; t < B; ++t) {
                    std::memcpy(ys[t], tarkh_ys_tmp_[static_cast<size_t>(t)], static_cast<size_t>(V) * sizeof(float));
                }
            }
            return;
        }
        const int k = cfg_.n_embd;
        ensure_batch_scratch(B);
        const PackedQ4_K * pk4k = (output_->type == TensorType::Q4_K) ? find_q4k(output_) : nullptr;
        const PackedQ4_0 * pk40 = (output_->type == TensorType::Q4_0) ? find_q40(output_) : nullptr;
        const PackedQ6_K * pk6k = (output_->type == TensorType::Q6_K) ? find_q6k(output_) : nullptr;
        const bool is_f32 = (output_->type == TensorType::F32);
        const bool is_q8k = needs_q8k(output_->type);
        const bool want_q8 = !is_f32 && !is_q8k && !pk40;
        const bool want_pre = (pk40 != nullptr);
        const int np = (B + 1) / 2;
        for (int kp = 0; kp < np; ++kp) {
            const int t0_k = 2 * kp;
            const int t1_k = std::min(B, t0_k + 2);
            for (int t = t0_k; t < t1_k; ++t) {
                quant_one_tok(t, hs[t], k, is_q8k, want_q8, want_pre);
            }
            pack_pair_k(kp, B, k, is_q8k, want_pre);
        }
        finalize_pre32_blk(B, k, want_pre);
        if (!codec_enabled_) {
            pool_->parallel_steal(V, 256, [&](int r0, int r1) {
                mv_sub_batch(*output_, pk4k, pk40, pk6k, B, r0, r1, ys);
            });
            return;
        }
        if (B >= 2) {
            pool_->parallel_steal(B, 1, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) std::fill(ys[t], ys[t] + V, -1e9f);
            });
        } else {
            std::fill(ys[0], ys[0] + V, -1e9f);
        }
        if (codec_out_q6k_.valid()) {
            if (B <= 8) {
                // Zero-copy L1-hot stack buffer + parallel scatter + Tarkh v7.0 3-Stage (16K -> 64K -> Full) Lazy lm_head!
                const bool use_hot = (opts_.hot_head_tau > 0.0f && codec_hot16_n_ > 0 && codec_hot16_n_ < codec_active_n_);
                const int first_n = use_hot ? codec_hot16_n_ : codec_active_n_;
                pool_->parallel_steal(first_n, 256, [&](int r0, int r1) {
                    alignas(64) float lbuf[8][256];
                    float * lptrs[8];
                    for (int t = 0; t < B; ++t) lptrs[t] = lbuf[t];
                    for (int rr = r0; rr < r1; rr += 256) {
                        const int re = std::min(r1, rr + 256);
                        const int cnt = re - rr;
                        PackedQ6_K slice;
                        slice.tiles = codec_out_q6k_.tiles + static_cast<size_t>(rr / 4) * codec_out_q6k_.nb;
                        slice.n_rows = cnt;
                        slice.n_cols = k;
                        slice.nb = codec_out_q6k_.nb;
                        slice.external_mem = true;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                        matvec_packed_q6_K_batch_pairs(slice, 0, cnt, ba_.q8k_ptrs.data(), ba_.q8k_pair_ptrs.data(), B, lptrs);
#else
                        matvec_packed_q6_K_batch(slice, 0, cnt, ba_.q8k_ptrs.data(), B, lptrs);
#endif
                        for (int t = 0; t < B; ++t) {
                            float * dst = ys[t];
                            const float * src = lbuf[t];
                            for (int j = 0; j < cnt; ++j) dst[codec_out_ids_[static_cast<size_t>(rr + j)]] = src[j];
                        }
                    }
                });
                if (use_hot) {
                    auto run_fallback_stage = [&](int s_beg, int s_end, int check_n, float tau_req) {
                        if (s_end <= s_beg) return;
                        int cold_toks[8];
                        int B_cold = 0;
                        for (int t = 0; t < B; ++t) {
                            const float * dst = ys[t];
                            float top1 = -1e30f, top2 = -1e30f;
                            for (int i = 0; i < check_n; ++i) {
                                const float v = dst[codec_out_ids_[static_cast<size_t>(i)]];
                                if (v > top1) { top2 = top1; top1 = v; }
                                else if (v > top2) { top2 = v; }
                            }
                            if ((top1 - top2) < tau_req) cold_toks[B_cold++] = t;
                        }
                        if (B_cold <= 0) return;
                        const BlockQ8_K * cold_q8k[8];
                        for (int ct = 0; ct < B_cold; ++ct) cold_q8k[ct] = ba_.q8k_ptrs[static_cast<size_t>(cold_toks[ct])];
                        const int stage_n = s_end - s_beg;
                        pool_->parallel_steal(stage_n, 256, [&](int o0, int o1) {
                            alignas(64) float lbuf[8][256];
                            float * lptrs[8];
                            for (int ct = 0; ct < B_cold; ++ct) lptrs[ct] = lbuf[ct];
                            for (int oo = o0; oo < o1; oo += 256) {
                                const int oe = std::min(o1, oo + 256);
                                const int cnt = oe - oo;
                                const int rr = s_beg + oo;
                                PackedQ6_K slice;
                                slice.tiles = codec_out_q6k_.tiles + static_cast<size_t>(rr / 4) * codec_out_q6k_.nb;
                                slice.n_rows = cnt;
                                slice.n_cols = k;
                                slice.nb = codec_out_q6k_.nb;
                                slice.external_mem = true;
                                matvec_packed_q6_K_batch(slice, 0, cnt, cold_q8k, B_cold, lptrs);
                                for (int ct = 0; ct < B_cold; ++ct) {
                                    float * dst = ys[cold_toks[ct]];
                                    const float * src = lbuf[ct];
                                    for (int j = 0; j < cnt; ++j) dst[codec_out_ids_[static_cast<size_t>(rr + j)]] = src[j];
                                }
                            }
                        });
                    };
                    // Stage 2: Warm-64K with stricter Stage-1 margin so unsorted BPE merges never flip tokens
                    const float tau_s1 = std::max(opts_.hot_head_tau * 1.5f, opts_.hot_head_tau + 2.5f);
                    run_fallback_stage(codec_hot16_n_, codec_hot_n_, codec_hot16_n_, tau_s1);
                    // Stage 3: Cold-Tail for tokens still with margin < tau
                    run_fallback_stage(codec_hot_n_, codec_active_n_, codec_hot_n_, opts_.hot_head_tau);
                }
                return;
            }
            if (codec_tmp_b_.size() < static_cast<size_t>(B) * static_cast<size_t>(codec_active_n_)) {
                codec_tmp_b_.resize(static_cast<size_t>(B) * static_cast<size_t>(codec_active_n_));
            }
            std::vector<float *> cptrs(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) cptrs[t] = codec_tmp_b_.data() + static_cast<size_t>(t) * codec_active_n_;
            pool_->parallel_steal(codec_active_n_, 256, [&](int r0, int r1) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                matvec_packed_q6_K_batch_pairs(codec_out_q6k_, r0, r1, ba_.q8k_ptrs.data(), ba_.q8k_pair_ptrs.data(), B, cptrs.data());
#else
                matvec_packed_q6_K_batch(codec_out_q6k_, r0, r1, ba_.q8k_ptrs.data(), B, cptrs.data());
#endif
            });
            for (int t = 0; t < B; ++t) {
                const float * src = cptrs[t];
                float * dst = ys[t];
                for (int i = 0; i < codec_active_n_; ++i) dst[codec_out_ids_[static_cast<size_t>(i)]] = src[i];
            }
            return;
        }
        if (!codec_out_packed_.empty()) {
            const size_t rs = output_->row_bytes();
            if (codec_tmp_b_.size() < static_cast<size_t>(B) * static_cast<size_t>(codec_active_n_)) {
                codec_tmp_b_.resize(static_cast<size_t>(B) * static_cast<size_t>(codec_active_n_));
            }
            std::vector<float *> cptrs(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) cptrs[t] = codec_tmp_b_.data() + static_cast<size_t>(t) * codec_active_n_;
            pool_->parallel_steal(codec_active_n_, 256, [&](int r0, int r1) {
                matvec_rows_batch(output_->type, codec_out_packed_.data(), rs, k, r0, r1,
                                  is_f32 ? ba_.xf_ptrs.data() : nullptr,
                                  (!is_f32 && !is_q8k) ? ba_.q8_ptrs.data() : nullptr,
                                  is_q8k ? ba_.q8k_ptrs.data() : nullptr,
                                  B, cptrs.data());
            });
            for (int t = 0; t < B; ++t) {
                const float * src = cptrs[t];
                float * dst = ys[t];
                for (int i = 0; i < codec_active_n_; ++i) dst[codec_out_ids_[static_cast<size_t>(i)]] = src[i];
            }
            return;
        }
        const int ng = static_cast<int>(codec_active_groups_.size());
        pool_->parallel_steal(ng, 64, [&](int i0, int i1) {
            for (int idx = i0; idx < i1; ++idx) {
                const int r0 = codec_active_groups_[static_cast<size_t>(idx)] * 4;
                const int r1 = std::min(r0 + 4, V);
                mv_sub_batch(*output_, pk4k, pk40, pk6k, B, r0, r1, ys);
                for (int r = r0; r < r1; ++r) {
                    if (!codec_active_[static_cast<size_t>(r)]) {
                        for (int t = 0; t < B; ++t) ys[t][r] = -1e9f;
                    }
                }
            }
        });
    }

    const GgufFile * gguf_ = nullptr;
    ThreadPool * pool_ = nullptr;
    std::unique_ptr<ThreadPool> owned_pool_;
    EngineOptions opts_;
    NanbeigeConfig cfg_;
    NanbeigeProfile prof_;

    bool tarkh_mode_ = false;
    qc::tarkh::TarkhFile tarkh_file_;
    BpeTokenizer tarkh_tok_;
    bool tarkh_tok_loaded_ = false;
    nanbeige_tarkh_detail::TarkhTable tarkh_embed_;
    nanbeige_tarkh_detail::TarkhLinear tarkh_lm_head_;
    qc::tarkh::HotVocabHead tarkh_hot_head_;
    qc::tarkh::ExactLmHeadIndex tarkh_exact_head_idx_;
    std::vector<int32_t> exact_probe_ids_;
    bool exact_spec_greedy_ = true;
    int64_t tarkh_exact_pruned_tokens_ = 0;
    int64_t tarkh_exact_skipped_strips_ = 0;
    int64_t tarkh_hot_hits_ = 0;
    int64_t tarkh_cold_fallbacks_ = 0;
    std::vector<float> tarkh_logits_pad_;
    struct TarkhA8Slot {
        int K = 0;
        int rot_in = 1;
        const uint32_t * sign_in_bits = nullptr;
        const void * perm_in_ptr = nullptr;
        qc::tarkh::QuantInputA8 xq;
    };
    TarkhA8Slot tarkh_a8_cache_[4];
    struct TarkhA8BatchSlot {
        int B = 0;
        int K = 0;
        int rot_in = 1;
        const uint32_t * sign_in_bits = nullptr;
        const void * perm_in_ptr = nullptr;
        std::vector<qc::tarkh::QuantInputA8> xqs;
    };
    TarkhA8BatchSlot tarkh_a8_batch_cache_[4];
    std::vector<const float *> tarkh_xs_tmp_;
    std::vector<float *> tarkh_ys_tmp_;
    std::vector<BlockQ4_0> tarkh_drafter_embd_q4_;
    std::vector<BlockQ4_0> tarkh_drafter_out_q4_;
    TensorInfo tarkh_drafter_embd_info_{};
    TensorInfo tarkh_drafter_out_info_{};

    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_norm_ = nullptr;
    const TensorInfo * output_ = nullptr;
    std::vector<float> output_norm_f32_;
    std::vector<PhysLayer> phys_layers_;
    VkLockedSlabPool vk_slab_pool_; // Declared BEFORE packed maps so slabs outlive external_mem pointers!
    AdrenoVk vk_;
    bool vk_tarkh_active_ = false;
    std::string vk_gpu_name_;
    std::unordered_map<const TensorInfo *, PackedQ4_K> packed_q4k_;
    std::unordered_map<const TensorInfo *, PackedQ4_0> packed_q40_;
    std::unordered_map<const TensorInfo *, PackedQ6_K> packed_q6k_;

    std::vector<double> rope_inv_freq_;
    std::vector<KvLayer> kv_caches_;
    std::vector<BinKvIndex> binkv_paged_;
    std::vector<std::vector<int>> b_binkv_sel_;
    std::vector<uint8_t> b_binkv_active_;
    bool use_paged_kv_ = false;
    std::atomic<size_t> live_kv_other_ram_bytes_{0};
    void publish_kv_ram_bytes() noexcept {
        size_t tot = 0u;
        if (use_paged_kv_) {
            for (const auto & bk : binkv_paged_) tot += bk.ram_bytes();
        } else {
            for (const auto & kv : kv_caches_) {
                tot += kv.k_q8.size() * sizeof(BlockQ8_0) +
                       kv.v_q8.size() * sizeof(BlockQ8_0) +
                       kv.v_q4_buf.size() * sizeof(BlockQ4_0) +
                       kv.k_quest.size() * sizeof(QuestLandmark) +
                       kv.binkv.ram_bytes();
            }
        }
        live_kv_other_ram_bytes_.store(tot, std::memory_order_relaxed);
    }
    PagedKvStore kv_paged_;
    bool use_mflash_kv_ = false;
    bool mflash_blk_select_ = true;
    mutable MFlashKvStore kv_mflash_;
    std::string model_dir_;
    int64_t mem_total_at_load_mib_ = 0;
    int64_t mem_avail_at_load_mib_ = 0;
    int mflash_decode_steps_ = 0;
    std::vector<std::vector<int>> mflash_step_sel_;
    std::vector<uint8_t> mflash_step_sel_ok_;
    std::vector<std::vector<int>> mflash_batch_sel_;
    std::vector<uint8_t> mflash_batch_sel_ok_;
    std::vector<uint32_t> mflash_blk_seen_;
    uint32_t mflash_blk_seen_epoch_ = 0u;
    std::vector<int> mflash_req_blks_;
    int kv_cap_ = 0;
    int pos_ = 0;
    int batch_start_pos_ = 0;
    bool spec_tree_mode_ = false;
    int  spec_tree_B_ = 0;
    int  spec_tree_base_pos_ = -1;
    int  spec_tree_parent_[64] = {};
    int  spec_tree_depth_[64] = {};
    uint64_t spec_tree_anc_mask_[64] = {};

    std::vector<float> h_, xn_, q_, k_, v_, aout_, tmp_h_, fg_, fu_;
    std::vector<float> last_hidden_, logits_;
    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<PreQ8_0_32> x_pre32_;
    BatchArena ba_;

    std::vector<std::vector<float>> batch_logits_;
    std::vector<std::vector<float>> batch_hidden_;
    std::vector<std::vector<float>> chunk_hidden_;

    int df2_n_taps_ = 0;
    bool df2_tap_block_input_ = false;
    std::vector<int> df2_tap_slot_;
    std::vector<float> batch_taps_;

    bool codec_enabled_ = false;
    std::vector<uint8_t> codec_active_;
    std::vector<int> codec_active_groups_;
    PackedQ6_K codec_out_q6k_;
    std::vector<uint8_t> codec_out_packed_;
    std::vector<int32_t> codec_out_ids_;
    int codec_active_n_ = 0;
    int codec_hot16_n_ = 0;
    int codec_hot_n_ = 0;
    std::vector<float> codec_tmp_1_;
    std::vector<float> codec_tmp_b_;
    const TarkhSteerRuntime * steer_ = nullptr;
};

} // namespace qc
