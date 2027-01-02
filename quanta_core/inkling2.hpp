// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include "adreno_vk.hpp"
#include "batch_kernels.hpp"
#include "kernels.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include "bpe.hpp"
#include "tarkh_binkv.hpp"
#include "tarkh_container.hpp"
#include "gguf.hpp"
#include "inkling2_selfspec.hpp"
#include "kv_store.hpp"
#include "mflash_kv.hpp"
#include "pool.hpp"
#include "quanta_expert_pool.hpp"
#include "tarkh_steer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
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
#include <vector>

namespace qc {

namespace inkling2_tarkh_detail {

struct TarkhLinear {
    qc::tarkh::StorageKind kind = qc::tarkh::StorageKind::Unknown;
    qc::tarkh::PackedMatrixView packed{};
    qc::tarkh::Plain8MatrixView plain8{};
    qc::tarkh::Int8RowView int8row{};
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
        const int8_t * stack_xq[512];
        float stack_sx[512];
        std::vector<const int8_t *> heap_xq;
        std::vector<float> heap_sx;
        const int8_t ** xqp = stack_xq;
        float * sxp = stack_sx;
        if (B > 512) {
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

    void bind(const qc::tarkh::TarkhFile & file, const std::string & name,
              int expect_N = -1, int expect_K = -1, bool allow_exact_i8 = true) {
        const qc::tarkh::TensorRecord & rec = file.tensor(name);
        if (rec.shape.size() != 2) {
            throw std::runtime_error("Inkling2 TARKH: expected 2D matrix for '" + name + "'");
        }
        kind = rec.kind;
        N = static_cast<int>(rec.shape[0]);
        K = static_cast<int>(rec.shape[1]);
        if (expect_N >= 0 && N != expect_N) {
            throw std::runtime_error("Inkling2 TARKH: shape[0] mismatch for '" + name +
                                     "' (got " + std::to_string(N) + ", expected " + std::to_string(expect_N) + ")");
        }
        if (expect_K >= 0 && K != expect_K) {
            throw std::runtime_error("Inkling2 TARKH: shape[1] mismatch for '" + name +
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
        } else if (kind == qc::tarkh::StorageKind::Exact) {
            exact_f32 = file.decode_rotated_f32(name);
            // Tarkh v2.1: Pre-quantize residual Exact FP32 matrices (routers [128,2304], loop_down [64,4608],
            // sink_proj [24,2304], sconv weight_proj [32,2304]) to per-row symmetric INT8 (-48 MiB RssAnon, SDOT!).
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
            throw std::runtime_error("Inkling2 TARKH: unsupported storage kind for '" + name + "'");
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
        } else {
            matmul_batch_exact(xs_raw, B, ys, pool);
        }
    }

    void matmul_batch_preq_ptrs(const qc::tarkh::QuantInputA8 * const * xq_ptrs, const float * const * xs_raw, int B,
                                float * const * ys, ThreadPool * pool) const {
        if (B >= 16 && try_vk_prefill(xs_raw, B, ys, pool)) return;
        if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            qc::tarkh::matmul_batch_q8_ptrs(tvq, xq_ptrs, B, ys, pool);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            qc::tarkh::matmul_batch_q8_ptrs(hbcq, xq_ptrs, B, ys, pool);
        } else {
            std::vector<qc::tarkh::QuantInputA8> tmp(static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) tmp[static_cast<size_t>(i)] = *xq_ptrs[i];
            matmul_batch_preq(tmp.data(), xs_raw, B, ys, pool);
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
            if (pool && pool->n_threads() > 1 && N >= 32 && static_cast<int64_t>(N) * K * B >= 16384) {
                pool->parallel_steal(N, std::max(8, N / (pool->n_threads() * 4)), work);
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

inline std::string read_text_file(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Inkling2 TARKH: failed to read file: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

inline std::string dir_of_path(const std::string & path) {
    struct stat st{};
    if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return path;
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? std::string(".") : path.substr(0, pos);
}

inline bool file_exists(const std::string & path) {
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline void load_hf_tokenizer_json_str(std::string_view text, BpeTokenizer & tok,
                                       const std::string & pre_type = "inkling2") {
    const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(text).parse();
    const qc::tarkh::JsonValue * jmodel = root.find("model");
    if (!jmodel || !jmodel->is_object()) {
        throw std::runtime_error("Inkling2 TARKH tokenizer.json: missing model");
    }
    const qc::tarkh::JsonValue * jvocab = jmodel->find("vocab");
    if (!jvocab || !jvocab->is_object()) {
        throw std::runtime_error("Inkling2 TARKH tokenizer.json: missing model.vocab");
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
    if (max_id < 0) throw std::runtime_error("Inkling2 TARKH tokenizer.json: empty vocab");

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
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i].size() >= 4 &&
            tokens[i].rfind("<|", 0) == 0 &&
            tokens[i].compare(tokens[i].size() - 2, 2, "|>") == 0) {
            special_ids.push_back(static_cast<int32_t>(i));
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
                                   const std::string & pre_type = "inkling2") {
    load_hf_tokenizer_json_str(read_text_file(tok_path), tok, pre_type);
}

} // namespace inkling2_tarkh_detail

struct Inkling2Config {
    int n_layer = 48;
    int n_layer_phys = 24;
    int n_loop_pass = 3;
    int loop_core_start = 6;
    int loop_core_end = 18;
    int loop_gate_rank = 64;
    int n_embd = 2304;
    int n_head = 24;
    int n_head_kv = 8;
    int n_head_dim = 128;
    int n_ff_exp = 1152;
    int n_expert = 128;
    int n_expert_used = 7;
    int n_conv = 4;
    int n_rel = 16;
    int n_rel_extent = 1024;
    int n_swa = 1024;
    int n_vocab_padded = 201024;
    int n_vocab = 200058;
    int attn_res_block_size = 6;
    int log_scale_floor = 8192;
    float log_scale_alpha = 0.1f;
    float rms_eps = 1e-6f;
    float qk_clip = 22.627417f;
    float rel_clip = 8.0f;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    float expert_weights_scale = 8.0f;
    float logit_softcap = 30.0f;
    std::vector<bool> is_swa;
    std::vector<int> layer_k; // optional per-logical-layer K
    uint32_t had_moe_seed = 0; // v1.4: Hadamard-128 MoE rotation seed
    uint32_t had_moe_mask = 0; // bit 0: gate_up input, bit 1: down input
    bool q2_sym = false;       // symmetric 4-level Q2_0 codebook
    bool q2_vq16 = false;      // v1.4: antipodal 16-centroid 2D-VQ16 T-MAC codebook

    int loop_n_extra() const {
        return n_loop_pass > 1 ? (n_loop_pass - 1) * (loop_core_end - loop_core_start) : 0;
    }
    int loop_layer(int il) const {
        if (n_loop_pass < 2 || il < loop_core_start) return il;
        const int n_core = loop_core_end - loop_core_start;
        if (il < loop_core_start + n_loop_pass * n_core) {
            return loop_core_start + (il - loop_core_start) % n_core;
        }
        return il - loop_n_extra();
    }
};

struct PhysLayer {
    const TensorInfo * wq = nullptr;
    const TensorInfo * wk = nullptr;
    const TensorInfo * wv = nullptr;
    const TensorInfo * wo = nullptr;
    const TensorInfo * wgate = nullptr;
    const TensorInfo * wrel = nullptr;
    const TensorInfo * wsink = nullptr;
    const TensorInfo * wk_conv_proj = nullptr;
    const TensorInfo * wv_conv_proj = nullptr;

    // Optional 4-row-interleaved sequential packed Q4_0 / Q2_0 views (0 net extra RAM via POSIX_FADV_DONTNEED)
    PackedQ4_0 pq, pg, pk, pv, prel, po;
    bool pq_is_q2 = false, pg_is_q2 = false, pk_is_q2 = false, pv_is_q2 = false, po_is_q2 = false;
    // Optional zero-copy Vulkan UMA backing for Adreno 750 prefill (B >= 16) on the exact same memory!
    AdrenoVk::Buf vk_pq, vk_po;

    const float * attn_q_clip = nullptr;
    const float * attn_rel_bias = nullptr; // [16, extent]
    const float * attn_rel_clip = nullptr;
    const float * attn_k_conv = nullptr;
    const float * attn_v_conv = nullptr;
    const float * attn_post_conv = nullptr;
    const float * ffn_post_conv = nullptr;

    const float * attn_norm = nullptr;
    const float * attn_q_norm = nullptr;
    const float * attn_k_norm = nullptr;
    const float * attn_v_norm = nullptr;
    const float * attn_res_query = nullptr; // [n_embd, 1 or 3]
    int attn_res_q_rows = 0;

    const float * ffn_res_query = nullptr;
    const float * ffn_norm = nullptr;
    const TensorInfo * ffn_gate_inp = nullptr;
    const float * exp_probs_b = nullptr;
    const TensorInfo * ffn_gate_up_exps = nullptr;
    const TensorInfo * ffn_down_exps = nullptr;
    const float * ffn_gate_up_s = nullptr;
    const float * ffn_down_s = nullptr;
    std::vector<float> had_signs_in; // [n_embd] Hadamard-128 signs for gate_up input
    std::vector<float> had_signs_dn; // [n_ff_exp] Hadamard-128 signs for down input

    // Loop message controllers: (attn, k, v, mlp)
    const TensorInfo * loop_down[4] = {};
    const TensorInfo * loop_gain[4] = {};
    const TensorInfo * loop_forget[4] = {};

    // Native TARKH weights (populated only in TARKH mode; zero overhead on GGUF mode)
    inkling2_tarkh_detail::TarkhLinear f_wq, f_wk, f_wv, f_wo, f_wgate, f_wrel, f_wsink;
    inkling2_tarkh_detail::TarkhLinear f_wk_conv_proj, f_wv_conv_proj;
    inkling2_tarkh_detail::TarkhLinear f_router;
    inkling2_tarkh_detail::TarkhLinear f_loop_down[4], f_loop_gain[4], f_loop_forget[4];
    std::vector<inkling2_tarkh_detail::TarkhLinear> f_exp_gate_up;
    std::vector<inkling2_tarkh_detail::TarkhLinear> f_exp_down;

    // Owned FP32 buffers for decoded TARKH exact tensors (referenced by the const float* fields above)
    std::vector<float> f_attn_q_clip, f_attn_rel_bias, f_attn_rel_clip;
    std::vector<float> f_attn_k_conv, f_attn_v_conv, f_attn_post_conv, f_ffn_post_conv;
    std::vector<float> f_attn_norm, f_attn_q_norm, f_attn_k_norm, f_attn_v_norm;
    std::vector<float> f_attn_res_query, f_ffn_res_query, f_ffn_norm, f_exp_probs_b;
};

struct StepProfile {
    double attn_proj_ms = 0;
    double attn_core_ms = 0;
    double moe_gate_up_ms = 0;
    double moe_gu_q2_ms = 0;
    double moe_gu_iq_ms = 0;
    double moe_down_ms = 0;
    double lm_head_ms = 0;
    double ctrl_ms = 0;
    double router_ms = 0;
    double other_ms = 0;
    int tokens = 0;
    int64_t experts_used = 0;
    int64_t experts_total = 0;
    int64_t lm_head_hot_hits = 0;
    int64_t lm_head_cold_fallbacks = 0;
    // Detailed batch/spec-verify profiling (--profile-detail)
    double b_ple_ms = 0;
    double b_hc_ms = 0;
    double b_dn_proj_ms = 0;
    double b_dn_state_ms = 0;
    double b_fa_proj_ms = 0;
    double b_fa_attn_ms = 0;
    double b_moe_router_ms = 0;
    double b_moe_routed_ms = 0;
    double b_moe_shexp_ms = 0;
    double b_head_ms = 0;
    int b_rounds = 0;
    int64_t b_unique_exps = 0;
    int64_t b_tot_exp_toks = 0;
};

struct EngineOptions {
    int max_ctx = 2048;
    int override_k = 0;
    bool pack_dense = true;
    bool pack_core_only = false;
    bool pack_lm_head = true;
    bool contig_moe_down = true;
    bool use_adreno_prefill = false;
    std::string kv_spill_dir;
    int kv_ram_hot_tokens = 8192;
    bool kv_cold_q4 = false;        // compress cold spilled KV pages to Q4_0 (-47% spill & ~1.9x less BW!)
    int attn_quest_budget = 0;      // 0=dense exact; >0 (e.g. 4096/8192)=Quest 128-tok exact min/max sparse!
    float moe_drop_thresh = 0.0f;   // 0=off; >0 (e.g. 0.45)=drop trailing experts with p < thresh * max_p
    float moe_top_p = 0.0f;         // v1.4 ACE Top-P cumulative router mass cutoff (0=off; e.g. 0.90)
    int moe_k_min = 4;              // minimum active experts per layer when moe_drop_thresh / moe_top_p > 0
    bool moe_eq4 = true;            // EMNLP 2026 "Watch Your Norms" Eq. 4 token_alpha scaling (preserves training top-K residual norm when K != K_train or during spec pruning)
    int moe_layer_k[3] = {0, 0, 0}; // v1.4 Layer-heterogeneous max-K [early L0-29%, mid L30-59%, late L60-99%] e.g. 8,6,4
    float moe_hot_bias = 0.0f;      // v1.4 Zero-training sensitivity-weighted soft logit bias for LRU-resident hot experts (e.g. 0.25)
    int moe_hot_pin = 2;            // v7.0 Multilingual-safe Top-P pinned experts immune to moe_hot_bias (0=unpinned, default 2)
    bool loop_k_decay = false;      // Inkling 3-pass core K schedule: pass0=K-2, pass1=K-1, pass2=K
    int loop_k_sched[5] = {0, 0, 0, 0, 0}; // v1.4 Inkling asymmetric K: [pre, loop0, loop1, loop2, coda] e.g. 6,4,4,6,8
    int loop_prefill_passes = 3;    // Tarkh v2.5: Opt-in LoopFill (arXiv:2611.19649): 3=exact default; 2=2-pass bulk prefill [64..P-128); 1=1-pass bulk prefill [64..P-128)
    int mtp_k = 0;                  // v1.4 Qwen4 MTP draft MoE top-K override (0=model default, e.g. 6)
    int mtp_draft_vocab = 0;        // v1.4 Qwen4 MTP hot draft vocab cap (0=auto 16384 when hot list present; -1=full)
    std::string mtp_hot_vocab_path; // v1.4 Optional external QHV1 hot vocab .bin file for Qwen4 MTP
    float hot_head_tau = 0.0f;      // Two-Stage Hot-16k lm_head margin threshold (0=off; 1.5=99.39% exact, -146 MiB/tok)
    int ple_cache_mib = 16;         // Wave 8: direct-mapped RAM cache for Qwen4 lazy PLE flash rows (0=off)
    std::string ple_file;           // Optional external .tarkh PLE n-gram table (0 MB RAM mmap)
    bool kv_k8v4 = false;           // Wave 8: Qwen4 QSA hybrid KV cache (INT8 K exact + Q4_0 V, -38% KV RAM & BW)
    bool kv_k4v4 = false;           // Tarkh v2.5: Native Q4_0 K + Q4_0 V (12 KiB/blk MFlashKV, -47% K BW, QK-Norm validated)
    int kv_sparse_k = 0;            // P1: Sink(32)+Recent(256)+Quest/MSA2/BinKV Top-K sparse KV (0=dense; e.g. 256 tokens -> 544 total!)
    bool kv_binkv = false;          // TARKH-BinKV v2 (Q8xK1): 1-bit RHT-FWHT H-BCQ1 key exact token-level sparse attention
    bool kv_binkv_q4 = false;       // TARKH-BinKV v2.1 (Q4xK1): 4-bit symmetric rotated Q x 1-bit RHT-FWHT H-BCQ1 K
    bool kv_binkv_adaptive = false; // Tarkh v2.5: Entropy-guided layer-adaptive BinKV K budget (-31% attended KV, lower RevKL!)
    int moe_coprune_k = 0;          // Tarkh v2.5: Opt-in LuckySpec CoPrune Eq.4 verify pruning (0=off/lossless; e.g. 6 -> -21% unique experts)
    bool kv_mflash = false;         // TARKH-MFlashKV-Edge: 16-tok 4K-aligned UFS cold KV + Exact-LRU hot RAM pool
    bool kv_mflash_disable = false; // Explicitly disable auto MFlashKV-Edge (e.g. --no-kv-mflash)
    int kv_mflash_hot_blocks = 512; // Exact-LRU hot blocks/layer (512 = 8,192 tok/layer = 80 MiB on Qwen4 10L K8V4)
    bool kv_mflash_prerope = false; // MFlashKV-Edge v3 (E1): Pre-RoPE K_pre storage + read-time composed NeoX rotation
    int kv_mflash_frame_cap = 0;    // Optional bounded RoPE frame cap (0 = auto 262144 -> identity <= 256K, bounded > 256K)
    bool prefill_drop_cold = false; // P1: MADV_DONTNEED / POSIX_FADV_DONTNEED cold routed MoE experts after prefill chunks
    int lookup_max_t = 32;          // Wave 8: SuffixDrafter v5 max draft window (up to 32 tokens on code/editing)
    std::string codec_spec = "full";// Wave 10: bit-exact multi-script lm_head slicing (full|latin|cyrillic|cjk|japanese|korean|arabic|indic|code or comma-list)
    int embd_cache_mib = 4;         // Wave 10: direct-mapped RAM cache for lazy pread() token_embd.weight (-250+ MiB RssFile)
    int ram_reserve_mib = 0;        // Wave 11: explicit RssAnon RAM reservation (pins dense core + experts, kills Android kswapd eviction!)
    int expert_cache_mib = 0;       // Wave 11: explicit RssAnon LRU expert slab cache + async flash pread() (lets 256E run on 8-12 GB phones!)
    int io_threads = 2;             // Wave 11: async flash pread() worker threads for expert slab cache
    int moe_spec_budget = 0;        // Wave 12: Root-Protected MoE-Spec verify expert cap (0=exact; e.g. 18 locks Root+Top1 100%, caps deep branches)
    bool use_tmac = true;           // Wave 12: On-the-fly ARM64 T-MAC g=2 LUT repacking in RssAnon slab cache (1.7-1.8x faster Q2_0, 0 extra RAM!)
    bool profile_detail = false;    // Per-stage batch/verify profiler (--profile-detail, 0 overhead when false)
    std::string power_mode = "max"; // First-principles power profile: eco | sweetspot | max
    int cpu_duty_pct = 100;         // Inter-step micro-pacing duty cycle (30..100; 100 = zero overhead)
    float thermal_cap_c = 0.0f;     // Optional thermal throttle guard in Celsius (0 = disabled)
    std::string compute_mode = "auto"; // Tarkh v2.0.0 phase-split compute: cpu | hybrid | auto
    bool vk_fp32 = true;            // Exact Vulkan DP4A/FP32 prefill shaders (default ON; opt-in FP16 via TARKH_VK_FP16=1)
    bool vk_decode = false;         // Explicit force-on (--vk-decode): 1-Submit Full-40L Vulkan 1.2 BDA+DP4A GPU Decode
    bool vk_decode_auto = false;    // Tarkh v2.1 Sprint-5A: Zero-Opt-In Law #3 auto Vulkan decode (probe + 2ms canary)
    bool vk_decode_disable = false; // Explicit force-off (--no-vk-decode or TARKH_NO_VK=1)
#if defined(__ANDROID__)
    bool vk_lock = true;            // v1.3: Non-swappable Vulkan KGSL HOST_CACHED UMA lock (+12-18% CPU NEON BW, 0 kB ZRAM swap!)
#else
    bool vk_lock = false;
#endif
};

struct ShortConvSnapshot {
    int pos = 0;
    std::vector<std::vector<float>> conv_k, conv_v, conv_attn, conv_ffn;
};

struct SlotFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_head_kv;
    uint32_t n_head_dim;
    uint32_t n_swa;
    uint32_t n_conv;
    uint32_t pos;
    uint32_t n_cached_ids;
    uint32_t max_ctx_saved;
    uint64_t model_sig;
};

class Inkling2Engine {
public:
    Inkling2Engine() = default;

    Inkling2Engine(const GgufFile & gguf, ThreadPool & pool, const EngineOptions & opts = {})
        : gguf_(&gguf), pool_(&pool), opts_(opts), max_ctx_(opts.max_ctx) {
        load_config(opts.override_k);
        load_weights();
        alloc_state();
        if (opts_.use_adreno_prefill) {
            vk_.init();
        }
        if (opts_.pack_dense) {
            pack_dense_q4_weights();
        }
    }

    Inkling2Engine(const std::string & tarkh_path, ThreadPool & pool,
                   const EngineOptions & opts = {}, bool verify_hashes = false) {
        load_tarkh(tarkh_path, opts, &pool, verify_hashes);
    }

    ~Inkling2Engine() {
        if (use_mflash_kv_) kv_mflash_.print_summary(/*force=*/false);
        quanta_pool_.shutdown();
        if (vk_.available()) {
            for (auto & L : layers_) {
                if (L.vk_pq.buf) vk_.free_uma(L.vk_pq);
                if (L.vk_po.buf) vk_.free_uma(L.vk_po);
            }
        }
    }

    void load_tarkh(const std::string & model_path, const EngineOptions & opts,
                   ThreadPool * external_pool = nullptr, bool verify_hashes = false,
                   int n_threads = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        if (use_mflash_kv_) kv_mflash_.print_summary(/*force=*/false);
        use_mflash_kv_ = false;
        mflash_decode_steps_ = 0;
        quanta_pool_.shutdown();
        gguf_ = nullptr;
        tarkh_mode_ = true;
        opts_ = opts;
        max_ctx_ = opts.max_ctx;
        pos_ = 0;
        batch_alloc_ = false;
        draft_alloc_ = false;
        prof_ = {};
        layers_.clear();
        tarkh_tok_loaded_ = false;
        tok_embd_ = nullptr;
        output_w_ = nullptr;
        p_output_w_ = PackedQ4_0{};
        p_hot_output_w_ = PackedQ4_0{};
        hot_ids_.clear();

        if (external_pool != nullptr) {
            owned_pool_.reset();
            pool_ = external_pool;
        } else {
            owned_pool_ = std::make_unique<ThreadPool>(n_threads);
            pool_ = owned_pool_.get();
        }

        tarkh_file_.open(model_path, verify_hashes);
        tarkh_file_bytes_ = static_cast<uint64_t>(tarkh_file_.file_size());
        qc::read_host_meminfo_mib(mem_total_at_load_mib_, mem_avail_at_load_mib_);
        const qc::QuantaPoolMemInfo qpool_mem_at_load = qc::read_quanta_pool_mem_info();
        const std::string dir = inkling2_tarkh_detail::dir_of_path(model_path);
        model_dir_ = dir;
        load_tarkh_config(dir, opts_.override_k);

        const std::string tok_path = dir + "/tokenizer.json";
        if (tarkh_file_.has_embedded_file("tokenizer.json")) {
            inkling2_tarkh_detail::load_hf_tokenizer_json_str(tarkh_file_.embedded_file("tokenizer.json"), tarkh_tok_, "inkling2");
            tarkh_tok_loaded_ = true;
        } else if (inkling2_tarkh_detail::file_exists(tok_path)) {
            inkling2_tarkh_detail::load_hf_tokenizer_json(tok_path, tarkh_tok_, "inkling2");
            tarkh_tok_loaded_ = true;
        }

        init_vk_tarkh_prefill();
        load_tarkh_weights();
        alloc_state();
        uint64_t qpool_kv_working = static_cast<uint64_t>(kv_ram_bytes());
        {
            int n_full = 0;
            int n_swa_l = 0;
            for (int il = 0; il < cfg_.n_layer; ++il) {
                if (il < static_cast<int>(cfg_.is_swa.size()) && !cfg_.is_swa[static_cast<size_t>(il)]) ++n_full;
                else ++n_swa_l;
            }
            const size_t kv_bpt_1l = static_cast<size_t>(cfg_.n_head_kv) *
                                     static_cast<size_t>(cfg_.n_head_dim / 32) * 2u * sizeof(BlockQ8_0);
            const size_t swa_bytes = static_cast<size_t>(n_swa_l) *
                                     static_cast<size_t>(std::min(max_ctx_, cfg_.n_swa + kMaxBatch)) * kv_bpt_1l;
            if (use_mflash_kv_) {
                const uint64_t mf_work = static_cast<uint64_t>(kv_mflash_.max_ram_bytes()) +
                                         static_cast<uint64_t>(swa_bytes) +
                                         static_cast<uint64_t>(binkv_ram_bytes());
                qpool_kv_working = std::max<uint64_t>(qpool_kv_working, mf_work);
            } else {
                const int want_hot = (opts_.kv_ram_hot_tokens > 0) ? opts_.kv_ram_hot_tokens : max_ctx_;
                const size_t hot_toks = static_cast<size_t>(std::max(PagedKvStore::kPageSize, std::min(max_ctx_, want_hot)));
                qpool_kv_working = std::max<uint64_t>(
                    qpool_kv_working,
                    static_cast<uint64_t>(hot_toks * static_cast<size_t>(n_full) * kv_bpt_1l + swa_bytes));
            }
        }
        // Initialize Quanta Explicit Hot-Expert RAM Pool (RssAnon) + Zero-Pollution ::pread() bypass
        // when file_size > 0.78 * safe_usable_ram (zero overhead Full-RAM mmap on >=12 GB hosts).
        init_quanta_expert_pool(qpool_mem_at_load, qpool_kv_working);
        tarkh_file_.start_budget_preload(256ULL << 20, "inkling2", /*bg_experts=*/true,
                                         /*skip_experts=*/quanta_pool_.active());

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const std::string cmode_s = compute_mode_summary();
        std::fprintf(stderr,
            "[tarkh-inkling2] loaded %s (%dL phys -> %dL log, loop=%dx[%d..%d), H=%d/%d D=%d E=%d F=%d %dE top-%d V=%d/%d, %.1f MiB, %d threads, verify=%s, compute=%s) in %.1f ms\n",
            tarkh_file_.path().c_str(), cfg_.n_layer_phys, cfg_.n_layer,
            cfg_.n_loop_pass, cfg_.loop_core_start, cfg_.loop_core_end,
            cfg_.n_head, cfg_.n_head_kv, cfg_.n_head_dim, cfg_.n_embd, cfg_.n_ff_exp,
            cfg_.n_expert, cfg_.n_expert_used, cfg_.n_vocab, cfg_.n_vocab_padded,
            tarkh_file_.file_size() / (1024.0 * 1024.0), pool_->n_threads(),
            verify_hashes ? "sha256" : "off", cmode_s.c_str(), ms);
    }

    void load_tarkh(const std::string & model_path, int max_ctx = 4096,
                   int n_threads = 0, bool verify_hashes = false) {
        EngineOptions opts;
        opts.max_ctx = max_ctx;
        load_tarkh(model_path, opts, nullptr, verify_hashes, n_threads);
    }

    // Lightweight metadata probe for anti-crash max_safe_ram_ctx / iOS Jetsam guard BEFORE allocating KV cache.
    struct TarkhKvProbe {
        int n_layer_phys = 24;
        int n_layer = 48;
        int n_full = 8;
        int n_swa_layers = 40;
        int n_swa = 1024;
        int n_head_kv = 8;
        int head_dim = 96;
        int model_max_ctx = 131072;
        uint64_t file_bytes = 0;
        uint64_t active_weights_bytes = 0;
    };

    static TarkhKvProbe probe_tarkh_kv_metadata(const std::string & tarkh_path) {
        TarkhKvProbe out;
        auto parse_cfg_obj = [&](const qc::tarkh::JsonValue & root, const qc::tarkh::TarkhFile * hdr_ptr) {
            const qc::tarkh::JsonValue * tc_ptr = root.find("text_config");
            const qc::tarkh::JsonValue & tc = (tc_ptr && tc_ptr->is_object()) ? *tc_ptr : root;
            auto find_key = [&](const char * k) -> const qc::tarkh::JsonValue * {
                if (const auto * v = tc.find(k)) return v;
                if (&tc != &root) return root.find(k);
                return nullptr;
            };
            auto get_i = [&](std::initializer_list<const char *> keys, int def) -> int {
                for (const char * k : keys) {
                    if (const auto * v = find_key(k); v && v->is_int()) return static_cast<int>(v->ival);
                }
                return def;
            };
            out.n_layer_phys = get_i({"num_hidden_layers"}, 24);
            const int nh = get_i({"num_attention_heads"}, 24);
            const int hsz = get_i({"hidden_size"}, 2304);
            out.n_head_kv = get_i({"num_key_value_heads"}, 8);
            out.head_dim = get_i({"head_dim"}, hsz / std::max(1, nh));
            out.n_swa = get_i({"sliding_window_size", "sliding_window"}, 1024);
            out.model_max_ctx = std::clamp(get_i({"max_position_embeddings"}, 131072), 4096, 262144);

            int n_loop_pass = 1, core_start = 0, core_end = 0;
            if (const auto * jloop = find_key("loop_config"); jloop && jloop->is_object()) {
                auto lg = [&](const char * k, int d) -> int {
                    const auto * v = jloop->find(k);
                    return (v && v->is_int()) ? static_cast<int>(v->ival) : d;
                };
                n_loop_pass = lg("num_passes", 1);
                core_start = lg("core_start", 0);
                core_end = lg("core_end", 0);
            } else {
                const int lp = get_i({"loop_num_passes", "num_loops"}, 1);
                if (lp > 1) {
                    n_loop_pass = lp;
                    core_start = get_i({"loop_layer_index_start", "loop_core_start"}, 6);
                    core_end = get_i({"loop_layer_index_end", "loop_core_end"}, 18);
                }
            }
            const int core_len = (n_loop_pass > 1 && core_end > core_start) ? (core_end - core_start) : 0;
            const int extra = (n_loop_pass > 1) ? ((n_loop_pass - 1) * core_len) : 0;
            out.n_layer = out.n_layer_phys + extra;

            std::vector<bool> p_swa(static_cast<size_t>(std::max(1, out.n_layer_phys)), true);
            if (const auto * jlt = find_key("layer_types");
                jlt && jlt->is_array() && static_cast<int>(jlt->arr.size()) == out.n_layer_phys) {
                for (int ip = 0; ip < out.n_layer_phys; ++ip) {
                    const auto & v = jlt->arr[static_cast<size_t>(ip)];
                    p_swa[static_cast<size_t>(ip)] =
                        v.is_string() && (v.sval == "hybrid_sliding" || v.sval == "sliding_attention");
                }
            } else if (const auto * jloc = find_key("local_layer_ids"); jloc && jloc->is_array()) {
                p_swa.assign(static_cast<size_t>(out.n_layer_phys), false);
                for (const auto & v : jloc->arr) {
                    if (v.is_int() && v.ival >= 0 && v.ival < out.n_layer_phys) {
                        p_swa[static_cast<size_t>(v.ival)] = true;
                    }
                }
            } else if (hdr_ptr) {
                const std::string & lp_pfx = hdr_ptr->names().layers;
                for (int ip = 0; ip < out.n_layer_phys; ++ip) {
                    p_swa[static_cast<size_t>(ip)] =
                        hdr_ptr->has_tensor(lp_pfx + std::to_string(ip) + ".attn_norm.weight");
                }
            }
            int n_swa_l = 0, n_full_l = 0;
            for (int il = 0; il < out.n_layer; ++il) {
                int ip = il;
                if (n_loop_pass > 1 && core_len > 0 && il >= core_start) {
                    const int rel = il - core_start;
                    const int loop_total = n_loop_pass * core_len;
                    if (rel < loop_total) ip = core_start + (rel % core_len);
                    else ip = core_end + (rel - loop_total);
                }
                if (ip >= 0 && ip < out.n_layer_phys && p_swa[static_cast<size_t>(ip)]) ++n_swa_l;
                else ++n_full_l;
            }
            out.n_swa_layers = n_swa_l;
            out.n_full = std::max(1, n_full_l);
        };

        bool got_cfg = false;
        try {
            qc::tarkh::TarkhFile hdr;
            hdr.open(tarkh_path, /*verify_hashes=*/false);
            if (hdr.has_embedded_file("config.json")) {
                const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(hdr.embedded_file("config.json")).parse();
                parse_cfg_obj(root, &hdr);
                got_cfg = true;
            } else if (const auto * jm = hdr.meta_json().find("model"); jm && jm->is_object()) {
                if (const auto * jc = jm->find("config"); jc && jc->is_object()) {
                    parse_cfg_obj(*jc, &hdr);
                    got_cfg = true;
                }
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
            struct stat st {};
            if (::stat(tarkh_path.c_str(), &st) == 0) {
                out.file_bytes = static_cast<uint64_t>(st.st_size);
                out.active_weights_bytes = out.file_bytes;
            }
        }
        if (!got_cfg) {
            const std::string dir = inkling2_tarkh_detail::dir_of_path(tarkh_path);
            const std::string cfg_path = dir + "/config.json";
            if (inkling2_tarkh_detail::file_exists(cfg_path)) {
                const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(inkling2_tarkh_detail::read_text_file(cfg_path)).parse();
                parse_cfg_obj(root, nullptr);
            }
        }
        return out;
    }

    bool tarkh_mode() const { return tarkh_mode_; }
    bool preload_in_progress() const { return tarkh_mode_ && tarkh_file_.preload_in_progress(); }
    bool wait_for_preload(int max_wait_ms = 15000) {
        return !tarkh_mode_ || tarkh_file_.wait_for_preload(max_wait_ms);
    }
    bool quanta_pool_active() const { return quanta_pool_.active(); }
    const qc::QuantaExpertPool & quanta_pool() const { return quanta_pool_; }
    const qc::tarkh::TarkhFile & tarkh_file() const { return tarkh_file_; }
    const BpeTokenizer & tokenizer() const { return tarkh_tok_; }
    BpeTokenizer & tokenizer() { return tarkh_tok_; }
    bool has_tokenizer() const { return tarkh_tok_loaded_; }
    int max_ctx() const { return max_ctx_; }
    void reset() { reset_state(); }
    void forward_token(int32_t token_id, bool compute_logits = true) { step(token_id, compute_logits); }
    void prefill(const std::vector<int32_t> & ids) {
        if (ids.empty()) return;
        const int n = static_cast<int>(ids.size());
        step_batch(ids.data(), n, n - 1);
    }

    bool adreno_prefill_active() const { return (opts_.use_adreno_prefill && vk_.unified_uma()) || vk_tarkh_active_; }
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

    const Inkling2Config & config() const { return cfg_; }
    const std::vector<float> & logits() const { return logits_; }
    using PrefillCancelFn = bool (*)(void *);
    using PrefillPaceFn = void (*)(void *, int64_t);
    void set_prefill_cancel(PrefillCancelFn fn, void * ctx) noexcept {
        prefill_cancel_fn_ = fn;
        prefill_cancel_ctx_ = ctx;
        prefill_cancelled_ = false;
        prefill_state_reset_ = false;
    }
    void set_steer(const TarkhSteerRuntime * s) noexcept { steer_ = s; }
    const TarkhSteerRuntime * steer() const noexcept { return steer_; }
    void set_prefill_pace(PrefillPaceFn fn, void * ctx) noexcept {
        prefill_pace_fn_ = fn;
        prefill_pace_ctx_ = ctx;
    }
    bool prefill_cancelled() const noexcept { return prefill_cancelled_; }
    bool prefill_state_reset() const noexcept { return prefill_state_reset_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    void read_tok_embd_tarkh(int32_t tok_id, float * dst) const { tarkh_embed_row(tok_id, dst); }
    void read_tok_embd_normed_tarkh(int32_t tok_id, float * dst) const {
        std::vector<float> tmp(static_cast<size_t>(cfg_.n_embd));
        tarkh_embed_row(tok_id, tmp.data());
        rms_norm(dst, tmp.data(), tok_norm_, cfg_.n_embd, cfg_.rms_eps);
    }
    const float * tok_norm_ptr() const { return tarkh_mode_ ? tarkh_tok_norm_.data() : tok_norm_; }
    // Tarkh-Turbo v16.12: DFlash2 multi-visit tap capture (0..n_layer-1 = post-residual visit, n_layer = post-final-norm!)
    void set_df2_taps(const std::vector<int> & tap_layers) {
        df2_tap_slot_.assign(static_cast<size_t>(cfg_.n_layer) + 1u, -1);
        df2_n_taps_ = static_cast<int>(tap_layers.size());
        for (int i = 0; i < df2_n_taps_; ++i) {
            const int l = tap_layers[static_cast<size_t>(i)];
            if (l >= 0 && l <= cfg_.n_layer) df2_tap_slot_[static_cast<size_t>(l)] = i;
        }
    }
    int df2_n_taps() const { return df2_n_taps_; }
    const std::vector<float> & batch_taps() const { return df2_batch_taps_; }
    const std::vector<float> & last_tap() const { return df2_last_tap_; }
    void decode_lm_head_row_tarkh(int32_t r, float * dst) const {
        const int E = cfg_.n_embd;
        if (!tarkh_mode_ || r < 0 || r >= tarkh_lm_head_.N) {
            std::memset(dst, 0, static_cast<size_t>(E) * sizeof(float));
            return;
        }
        const auto & W = tarkh_lm_head_;
        if (W.kind == qc::tarkh::StorageKind::Plain8 && W.plain8.rot_out <= 1) {
            const auto & pv = W.plain8;
            const float sr = qc::tarkh::f16_to_f32(pv.s_row[r]);
            const uint8_t * u8r = pv.u8 + static_cast<size_t>(r) * static_cast<size_t>(E);
            for (int c = 0; c < E; ++c) dst[c] = static_cast<float>(static_cast<int>(u8r[c]) - 128) * sr;
            if (pv.rot_in > 1) {
                qc::tarkh::fwht_f32_inplace(dst, static_cast<size_t>(E), pv.rot_in);
                for (int c = 0; c < E; ++c) {
                    if (qc::tarkh::get_sign_bit(pv.sign_in_bits, c)) dst[c] = -dst[c];
                }
            }
        } else if (W.kind == qc::tarkh::StorageKind::TarkhVQ && W.tvq.rot_out <= 1) {
            qc::tarkh::decode_tvq_row_orig_f32(W.tvq, r, dst);
        } else if (W.kind == qc::tarkh::StorageKind::TarkhBCQ && W.hbcq.rot_out <= 1) {
            qc::tarkh::decode_hbcq_row_orig_f32(W.hbcq, r, dst);
        } else if (W.kind == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::decode_int8row_f32(W.int8row, r, dst);
        } else if (W.kind == qc::tarkh::StorageKind::Exact) {
            if (!W.exact_i8.empty()) {
                const int8_t * wr = W.exact_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(E);
                const float sc = W.exact_i8_scale[static_cast<size_t>(r)];
                for (int c = 0; c < E; ++c) dst[c] = static_cast<float>(wr[c]) * sc;
            } else {
                std::memcpy(dst, W.exact_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(E),
                            static_cast<size_t>(E) * sizeof(float));
            }
        } else {
            std::memset(dst, 0, static_cast<size_t>(E) * sizeof(float));
        }
    }
    const std::vector<std::vector<float>> & chunk_hidden() const { return chunk_hidden_; }
    const PagedKvStore & kv_store() const { return kv_; }
    bool mflash_kv_enabled() const { return use_mflash_kv_; }
    const MFlashKvStore & mflash_kv_store() const { return kv_mflash_; }
    int kv_cap_ctx() const { return kv_cap_ctx_; }
    int n_full_attn_layers() const { return n_full_attn_; }
    void release_tarkh_mtp_out() {}
    size_t binkv_ram_bytes() const noexcept {
        return live_binkv_ram_bytes_.load(std::memory_order_relaxed);
    }
    size_t kv_ram_bytes() const noexcept {
        return kv_.ram_bytes() + (use_mflash_kv_ ? kv_mflash_.ram_bytes() : 0u) + binkv_ram_bytes();
    }
    size_t kv_spill_bytes() const noexcept {
        return kv_.spill_bytes() + (use_mflash_kv_ ? kv_mflash_.spill_bytes() : 0u);
    }
    bool kv_binkv_enabled() const { return opts_.kv_binkv; }
    bool kv_binkv_q4_enabled() const { return opts_.kv_binkv_q4; }

    // Dynamic/Lazy Geometric KV Growth (8K -> 16K -> 32K -> 64K -> 128K -> max_ctx):
    // Grows BinKV index on demand and shrinks QuantaExpertPool RssAnon beforehand to keep total RAM flat!
    void ensure_kv_capacity(int needed_tokens, bool draft_mode = false) {
        if (draft_mode) {
            if (needed_tokens <= draft_kv_cap_ctx_) return;
            const int old_cap = draft_kv_cap_ctx_;
            int new_cap = std::max(1, old_cap);
            while (new_cap < needed_tokens && new_cap < max_ctx_) {
                new_cap = std::min(max_ctx_, new_cap * 2);
            }
            if (new_cap <= old_cap) return;
            for (auto & bk : draft_binkv_) {
                if (bk.enabled()) bk.grow(new_cap);
            }
            draft_kv_cap_ctx_ = new_cap;
            publish_binkv_ram_bytes();
            return;
        }
        if (needed_tokens <= kv_cap_ctx_) return;
        const int old_cap = kv_cap_ctx_;
        int new_cap = std::max(1, old_cap);
        while (new_cap < needed_tokens && new_cap < max_ctx_) {
            new_cap = std::min(max_ctx_, new_cap * 2);
        }
        if (new_cap <= old_cap) return;
        uint64_t delta_bytes = 0u;
        for (const auto & bk : binkv_) {
            if (bk.enabled()) {
                const size_t target = static_cast<size_t>(std::min(bk.max_ctx, new_cap));
                const size_t cur    = static_cast<size_t>(bk.cap_ctx);
                if (target > cur) {
                    delta_bytes += static_cast<uint64_t>(bk.n_kv) * static_cast<uint64_t>(target - cur) *
                                   static_cast<uint64_t>(static_cast<size_t>(bk.n_words) * sizeof(uint64_t) + sizeof(BinKvMeta));
                }
            }
        }
        if (!use_mflash_kv_ && opts_.kv_spill_dir.empty() && n_full_attn_ > 0) {
            const size_t kv_bpt = static_cast<size_t>(n_full_attn_) *
                                  static_cast<size_t>(cfg_.n_head_kv) *
                                  static_cast<size_t>(cfg_.n_head_dim / 32) * 2u * sizeof(BlockQ8_0);
            delta_bytes += static_cast<uint64_t>(new_cap - old_cap) * static_cast<uint64_t>(kv_bpt);
        }
        const size_t before_ram = kv_ram_bytes();
        if (quanta_pool_.active() && delta_bytes > 0u) {
            quanta_pool_.shrink_bytes(delta_bytes);
        }
        for (auto & bk : binkv_) {
            if (bk.enabled()) bk.grow(new_cap);
        }
        kv_cap_ctx_ = new_cap;
        publish_binkv_ram_bytes();
        const size_t after_ram = kv_ram_bytes();
        std::fprintf(stderr, "[kv-grow] inkling2 KV %d -> %d / %d tok (%s, +%.1f MiB, total=%.1f MiB)\n",
                     old_cap, new_cap, max_ctx_,
                     use_mflash_kv_ ? "MFlash-BinKV" : "FullRAM",
                     static_cast<double>(after_ram > before_ram ? (after_ram - before_ram) : 0u) / 1048576.0,
                     static_cast<double>(after_ram) / 1048576.0);
        std::fflush(stderr);
    }
    StepProfile & profile() { return prof_; }
    void reset_profile() { prof_ = {}; }

    // Draft-Only Hot-16K lm_head shortlist (~20-36 MiB, -92% draft head bandwidth!) for LoopSpec-v2:
    // Used EXCLUSIVELY inside draft_mode=true; target verify (!draft_mode) remains 100% exact full 201K!
    bool set_draft_hot_head(const std::vector<int32_t> & shortlist) {
        if (!tarkh_mode_ || shortlist.empty()) return false;
        const int sp_lo = std::max(0, cfg_.n_vocab - 74);
        return qc::tarkh::build_hot_vocab_head(tarkh_lm_head_, shortlist, cfg_.n_vocab, sp_lo, tarkh_draft_hot_head_, 16384, 24576);
    }

    // Pack a Hot-16k lm_head shortlist (~20.25 MiB for Q4_0, ~36 MiB for TARKH Plain8) for Two-Stage margin-gated logit projection.
    bool set_hot_head(const std::vector<int32_t> & shortlist, float tau = -1.0f) {
        if (tau > 0.0f) opts_.hot_head_tau = tau;
        if (shortlist.empty()) return false;
        if (tarkh_mode_) {
            const int sp_lo = std::max(0, cfg_.n_vocab - 74);
            const bool ok = qc::tarkh::build_hot_vocab_head(tarkh_lm_head_, shortlist, cfg_.n_vocab, sp_lo, tarkh_hot_head_, 16384, 32768);
            if (ok) tarkh_lm_head_.advise_cold_evict();
            return ok;
        }
        if (!output_w_ || output_w_->type != TensorType::Q4_0) return false;
        hot_ids_.clear();
        hot_ids_.reserve(shortlist.size());
        for (int32_t id : shortlist) {
            if (id >= 0 && id < cfg_.n_vocab) hot_ids_.push_back(id);
        }
        if (hot_ids_.empty()) return false;
        const int n_hot = static_cast<int>(hot_ids_.size());
        const int cols = static_cast<int>(output_w_->ne[0]);
        p_hot_output_w_.allocate(n_hot, cols, 32);
        const int n_groups = (n_hot + 3) / 4;
        pool_->begin_active();
        pool_->parallel_steal(n_groups, 16, [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g) {
                p_hot_output_w_.pack_indexed_row_group(*output_w_, g, hot_ids_.data(), n_hot);
            }
        });
        pool_->end_active();
        // Free redundant full 201k packed lm_head (~242 MiB!) & drop cold page cache so RAM stays free for MoE experts!
        p_output_w_ = PackedQ4_0{};
        if (gguf_) gguf_->drop_tensor_page_cache(*output_w_);
        hot_logits_.resize(static_cast<size_t>(n_hot));
        return true;
    }

    bool hot_head_active() const {
        return opts_.hot_head_tau > 0.0f && p_hot_output_w_.valid() && !hot_ids_.empty();
    }
    void set_exact_spec_greedy(bool g) { exact_spec_greedy_ = g; }
    void set_exact_probe_ids(const std::vector<int32_t> & ids) { exact_probe_ids_ = ids; }
    int64_t exact_head_pruned_tokens() const { return tarkh_exact_pruned_tokens_; }
    int64_t exact_head_skipped_strips() const { return tarkh_exact_skipped_strips_; }

    int32_t argmax_vec(const std::vector<float> & v) const {
        int32_t best = 0;
        float best_v = v[0];
        for (int32_t i = 1; i < cfg_.n_vocab; ++i) {
            if (v[i] > best_v) { best_v = v[i]; best = i; }
        }
        return best;
    }

    void argmax_and_margin(const std::vector<float> & v, int32_t & best_id, float & margin) const {
        int32_t best = 0;
        float top1 = v[0];
        float top2 = -1e30f;
        for (int32_t i = 1; i < cfg_.n_vocab; ++i) {
            const float x = v[i];
            if (x > top1) {
                top2 = top1;
                top1 = x;
                best = i;
            } else if (x > top2) {
                top2 = x;
            }
        }
        best_id = best;
        margin = top1 - top2;
    }

    // Load 1-pass Self-Speculative LoRA adapter (tarat122/inkling-selfspec) with zero base weight duplication!
    bool load_selfspec_lora(const std::string & path, int draft_k = 0) {
        if (!selfspec_lora_.load(path)) return false;
        if (static_cast<int>(selfspec_lora_.header().n_layers) != cfg_.n_layer_phys ||
            static_cast<int>(selfspec_lora_.header().n_embd) != cfg_.n_embd) {
            selfspec_lora_.clear();
            return false;
        }
        selfspec_zero_lora_ = false;
        selfspec_draft_k_ = draft_k;
        alloc_draft_state();
        return true;
    }

    // Tarkh v2.5: Training-Free Zero-LoRA Loop-1 Self-Speculation (arXiv:2612.25599 / WFD arXiv:2609.23033)!
    // Runs 24-layer 1-pass draft using the exact base weights (0 extra files, 0 extra weight RAM)
    // and verifies losslessly (0-ULP exact) against the full 48-layer 3-loop target!
    // Keeps exact full draft lm_head by default (PM-v25.12: o200k code tokens live in [4096..149856));
    // pair with --hot-head <freq_shortlist> (LoopSpec-v2) or opt-in TARKH_INK_DRAFT_AUTO_HOT=1.
    bool enable_zero_lora_selfspec(int draft_k = 0) {
        if (cfg_.n_loop_pass <= 1) return false;
        selfspec_zero_lora_ = true;
        selfspec_draft_k_ = draft_k;
        alloc_draft_state();
        const char * env_auto = std::getenv("TARKH_INK_DRAFT_AUTO_HOT");
        const bool want_auto_hot = (env_auto && env_auto[0] == '1');
        if (tarkh_mode_ && want_auto_hot && !tarkh_draft_hot_head_.valid() && cfg_.n_vocab >= 170000) {
            std::vector<int32_t> auto_sl;
            auto_sl.reserve(20600);
            for (int32_t id = 0; id < 4096; ++id) auto_sl.push_back(id);
            const int32_t h2_hi = std::min(cfg_.n_vocab, 166240);
            for (int32_t id = 149856; id < h2_hi; ++id) auto_sl.push_back(id);
            const int32_t sp_lo = std::max(0, cfg_.n_vocab - 74);
            for (int32_t id = sp_lo; id < cfg_.n_vocab; ++id) auto_sl.push_back(id);
            set_draft_hot_head(auto_sl);
        }
        return true;
    }

    bool draft_hot_head_valid() const { return tarkh_draft_hot_head_.valid(); }
    size_t draft_hot_head_vocab() const { return tarkh_draft_hot_head_.ids.size(); }

    bool selfspec_loaded() const { return selfspec_lora_.loaded() || selfspec_zero_lora_; }
    bool selfspec_is_zero_lora() const { return selfspec_zero_lora_ && !selfspec_lora_.loaded(); }
    const SelfSpecLora & selfspec_lora() const { return selfspec_lora_; }
    int draft_pos() const { return draft_pos_; }
    int selfspec_draft_k() const { return selfspec_draft_k_; }

    void reset_draft_state() {
        if (!draft_alloc_) return;
        draft_pos_ = 0;
        draft_steps_taken_ = 0;
        draft_kv_.reset(true);
        for (auto & v : draft_conv_k_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto & v : draft_conv_v_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto & v : draft_conv_attn_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto & v : draft_conv_ffn_) std::fill(v.begin(), v.end(), 0.0f);
    }

    void step_draft(int32_t token_id, bool compute_logits) {
        step_impl(token_id, compute_logits, /*draft_mode=*/true);
    }

    void step_draft_batch(const int32_t * tokens, int B, int logits_from) {
        step_batch_impl(tokens, B, logits_from, /*draft_mode=*/true);
    }

    // Run one full 1-pass LoRA self-speculative draft round:
    //   1) Catch up draft cache on `pending` committed tokens (batched if > 1) -> logits for d_1.
    //   2) Autoregressively draft up to `kmax` tokens, stopping early after the first token whose
    //      top1 - top2 logit margin < tau (keeping that token, matching inkling2_specdec.py!).
    //   Returns number of drafted tokens `kk` (1..kmax). Draft cache has ingested `pending + d_1..d_{kk-1}`.
    int propose_selfspec(const int32_t * pending, int n_pending, int kmax, float tau, int32_t * out_draft) {
        if (!selfspec_loaded() || n_pending <= 0 || kmax <= 0) return 0;
        if (kmax > kMaxVerifyBatch - 1) kmax = kMaxVerifyBatch - 1;
        // Catch up draft cache on pending tokens (chunked inside step_draft_batch to <= kMaxBatch)
        if (n_pending == 1) {
            step_draft(pending[0], true);
        } else {
            step_draft_batch(pending, n_pending, n_pending - 1);
        }
        int32_t d = 0;
        float margin = 0.0f;
        argmax_and_margin(logits_, d, margin);
        out_draft[0] = d;
        draft_steps_taken_ = 0;
        if (kmax == 1 || (tau > 0.0f && margin < tau)) return 1;

        const int Hkv = cfg_.n_head_kv;
        const int bph = cfg_.n_head_dim / 32;
        const size_t slot_blks = static_cast<size_t>(Hkv * bph);

        int kk = 1;
        while (kk < kmax && draft_pos_ < max_ctx_ - 2) {
            const int sidx = kk - 1;
            if (static_cast<int>(draft_snaps_.size()) <= sidx) {
                draft_snaps_.resize(static_cast<size_t>(sidx + 1));
                draft_swa_backup_.resize(static_cast<size_t>(sidx + 1));
                draft_swa_backup_[sidx].assign(static_cast<size_t>(cfg_.n_layer_phys), {});
            }
            // Snapshot exact 24-layer draft shortconv + pos + any SWA slot about to be overwritten!
            auto & snap = draft_snaps_[sidx];
            snap.pos = draft_pos_;
            snap.conv_k = draft_conv_k_;
            snap.conv_v = draft_conv_v_;
            snap.conv_attn = draft_conv_attn_;
            snap.conv_ffn = draft_conv_ffn_;
            auto & sb = draft_swa_backup_[sidx];
            for (int il = 0; il < cfg_.n_layer_phys; ++il) {
                const int cap = draft_kv_.cap(il);
                if (phys_is_swa_[il] && draft_pos_ >= cap) {
                    const int slot = draft_pos_ % cap;
                    sb[il].valid = true;
                    sb[il].slot = slot;
                    sb[il].k.resize(slot_blks);
                    sb[il].v.resize(slot_blks);
                    for (int h = 0; h < Hkv; ++h) {
                        std::memcpy(sb[il].k.data() + static_cast<size_t>(h * bph),
                                    draft_kv_.k_ptr(il, slot, h), static_cast<size_t>(bph) * sizeof(BlockQ8_0));
                        std::memcpy(sb[il].v.data() + static_cast<size_t>(h * bph),
                                    draft_kv_.v_ptr(il, slot, h), static_cast<size_t>(bph) * sizeof(BlockQ8_0));
                    }
                } else {
                    sb[il].valid = false;
                }
            }
            step_draft(out_draft[kk - 1], true);
            ++draft_steps_taken_;
            argmax_and_margin(logits_, d, margin);
            out_draft[kk++] = d;
            if (tau > 0.0f && margin < tau) break;
        }
        return kk;
    }

    // Roll back draft cache to keep only `keep_steps` (0 <= keep_steps <= draft_steps_taken_) of the
    // speculative draft tokens d_1..d_{kk-1} ingested during the most recent propose_selfspec().
    void rollback_draft(int keep_steps) {
        if (!draft_alloc_ || keep_steps >= draft_steps_taken_) return;
        if (keep_steps < 0) keep_steps = 0;
        const int Hkv = cfg_.n_head_kv;
        const int bph = cfg_.n_head_dim / 32;
        for (int sidx = draft_steps_taken_ - 1; sidx >= keep_steps; --sidx) {
            const auto & sb = draft_swa_backup_[sidx];
            for (int il = 0; il < cfg_.n_layer_phys; ++il) {
                if (!sb[il].valid) continue;
                for (int h = 0; h < Hkv; ++h) {
                    std::memcpy(draft_kv_.k_ptr(il, sb[il].slot, h),
                                sb[il].k.data() + static_cast<size_t>(h * bph), static_cast<size_t>(bph) * sizeof(BlockQ8_0));
                    std::memcpy(draft_kv_.v_ptr(il, sb[il].slot, h),
                                sb[il].v.data() + static_cast<size_t>(h * bph), static_cast<size_t>(bph) * sizeof(BlockQ8_0));
                }
            }
        }
        const auto & snap = draft_snaps_[keep_steps];
        draft_pos_ = snap.pos;
        draft_conv_k_ = snap.conv_k;
        draft_conv_v_ = snap.conv_v;
        draft_conv_attn_ = snap.conv_attn;
        draft_conv_ffn_ = snap.conv_ffn;
        draft_steps_taken_ = keep_steps;
    }

    // Batched forward pass for B tokens [0..B-1], computing logits/hidden for indices [logits_from..B-1].
    // Uses multi-token GEMM + MoE expert deduplication -> 4-8x faster prefill & speculative verify!
    // 100% bit-exact with calling step() B times!
    void step_batch(const int32_t * tokens, int B, int logits_from) {
        step_batch_impl(tokens, B, logits_from, /*draft_mode=*/false);
    }

    void reset_state() {
        if (quanta_pool_.active()) quanta_pool_.print_summary(/*force=*/false);
        if (use_mflash_kv_) {
            kv_mflash_.print_summary(/*force=*/false);
            kv_mflash_.reset(/*release_disk=*/true);
            mflash_decode_steps_ = 0;
        }
        pos_ = 0;
        kv_.reset(true);
        for (auto & v : conv_k_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto & v : conv_v_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto & v : conv_attn_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto & v : conv_ffn_) std::fill(v.begin(), v.end(), 0.0f);
        reset_draft_state();
    }

    // Fast 3.8 MiB shortconv + pos snapshot for lossless speculative decode rollback!
    void take_snapshot(ShortConvSnapshot & snap) const {
        snap.pos = pos_;
        snap.conv_k = conv_k_;
        snap.conv_v = conv_v_;
        snap.conv_attn = conv_attn_;
        snap.conv_ffn = conv_ffn_;
    }

    void restore_snapshot(const ShortConvSnapshot & snap) {
        pos_ = snap.pos;
        conv_k_ = snap.conv_k;
        conv_v_ = snap.conv_v;
        conv_attn_ = snap.conv_attn;
        conv_ffn_ = snap.conv_ffn;
        if (use_mflash_kv_) kv_mflash_.truncate(pos_);
    }

    // Restore exact shortconv + pos + any overwritten SWA KV slots to after token `m` (0 <= m < B) of the most recent step_batch(B <= kMaxVerifyBatch)!
    void restore_batch_step(int m) {
        if (m >= 0 && m < static_cast<int>(verify_snaps_.size())) {
            const int Hkv = cfg_.n_head_kv;
            const int bph = cfg_.n_head_dim / 32;
            for (int b = verify_B_ - 1; b > m; --b) {
                if (b >= static_cast<int>(verify_swa_backup_.size())) continue;
                const auto & sb = verify_swa_backup_[b];
                for (int il = 0; il < cfg_.n_layer; ++il) {
                    if (!sb[il].valid) continue;
                    for (int h = 0; h < Hkv; ++h) {
                        std::memcpy(kv_.k_ptr(il, sb[il].slot, h),
                                    sb[il].k.data() + static_cast<size_t>(h * bph), static_cast<size_t>(bph) * sizeof(BlockQ8_0));
                        std::memcpy(kv_.v_ptr(il, sb[il].slot, h),
                                    sb[il].v.data() + static_cast<size_t>(h * bph), static_cast<size_t>(bph) * sizeof(BlockQ8_0));
                    }
                }
            }
            restore_snapshot(verify_snaps_[m]);
            verify_B_ = m + 1;
        }
    }

    uint64_t model_signature() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(tarkh_mode_ ? static_cast<uint64_t>(tarkh_file_.file_size())
                       : static_cast<uint64_t>(gguf_ ? gguf_->file_size() : 0));
        mix(static_cast<uint64_t>(cfg_.n_layer));
        mix(static_cast<uint64_t>(cfg_.n_vocab));
        mix(static_cast<uint64_t>(cfg_.n_expert_used));
        return h;
    }

    // Persist exact KV cache + shortconv state + BinKV + logits + token history to local flash (UFS/NVMe).
    // 100% cross-interoperable between Full-RAM PagedKvStore and MFlashKvStore!
    bool save_slot(const std::string & path, const std::vector<int32_t> & cached_ids) const {
        if (pos_ <= 0 || cached_ids.size() != static_cast<size_t>(pos_)) return false;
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
        SlotFileHeader hdr {};
        std::memcpy(hdr.magic, "QCKV0001", 8);
        hdr.version = 3;
        hdr.n_layer = static_cast<uint32_t>(cfg_.n_layer);
        hdr.n_embd = static_cast<uint32_t>(cfg_.n_embd);
        hdr.n_head_kv = static_cast<uint32_t>(cfg_.n_head_kv);
        hdr.n_head_dim = static_cast<uint32_t>(cfg_.n_head_dim);
        hdr.n_swa = static_cast<uint32_t>(cfg_.n_swa);
        hdr.n_conv = static_cast<uint32_t>(cfg_.n_conv);
        hdr.pos = static_cast<uint32_t>(pos_);
        hdr.n_cached_ids = static_cast<uint32_t>(cached_ids.size());
        hdr.max_ctx_saved = static_cast<uint32_t>(max_ctx_);
        hdr.model_sig = model_signature();

        bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
        if (ok && !cached_ids.empty()) {
            ok = (std::fwrite(cached_ids.data(), sizeof(int32_t), cached_ids.size(), fp) == cached_ids.size());
        }
        auto write_vecs = [&](const std::vector<std::vector<float>> & vv) {
            for (const auto & v : vv) {
                if (!ok) return;
                ok = (std::fwrite(v.data(), sizeof(float), v.size(), fp) == v.size());
            }
        };
        write_vecs(conv_k_);
        write_vecs(conv_v_);
        write_vecs(conv_attn_);
        write_vecs(conv_ffn_);
        if (ok) {
            if (!use_mflash_kv_) {
                ok = kv_.save_active(fp, pos_);
            } else {
                const int Hkv = cfg_.n_head_kv;
                const size_t bph = static_cast<size_t>(cfg_.n_head_dim / 32);
                const size_t pg_toks = static_cast<size_t>(PagedKvStore::kPageSize);
                std::vector<BlockQ8_0> k_stage(static_cast<size_t>(Hkv) * pg_toks * bph);
                std::vector<BlockQ8_0> v_stage(static_cast<size_t>(Hkv) * pg_toks * bph);
                const int mf_step_blks = std::min(PagedKvStore::kPageSize >> MFlashKvStore::kBlockShift,
                                                  std::max(1, kv_mflash_.hot_blocks()));
                for (int il = 0; ok && il < cfg_.n_layer; ++il) {
                    const bool is_swa = cfg_.is_swa[static_cast<size_t>(il)];
                    const int n_save = std::min(pos_, is_swa ? kv_.cap(il) : max_ctx_);
                    int done = 0;
                    while (ok && done < n_save) {
                        const int pg = done >> PagedKvStore::kPageShift;
                        const int off = done & PagedKvStore::kPageMask;
                        const int chunk = std::min(n_save - done, PagedKvStore::kPageSize - off);
                        const size_t n_blk = static_cast<size_t>(chunk) * bph;
                        if (is_swa) {
                            const uint8_t q4_flag = kv_.is_page_q4(il, pg) ? 1u : 0u;
                            ok = (std::fwrite(&q4_flag, 1, 1, fp) == 1);
                            const size_t elem_sz = q4_flag ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
                            for (int hkv = 0; ok && hkv < Hkv; ++hkv) {
                                const uint8_t * pk = q4_flag
                                    ? reinterpret_cast<const uint8_t *>(kv_.k_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * bph)
                                    : reinterpret_cast<const uint8_t *>(kv_.k_page_head(il, pg, hkv) + static_cast<size_t>(off) * bph);
                                const uint8_t * pv = q4_flag
                                    ? reinterpret_cast<const uint8_t *>(kv_.v_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * bph)
                                    : reinterpret_cast<const uint8_t *>(kv_.v_page_head(il, pg, hkv) + static_cast<size_t>(off) * bph);
                                ok = (std::fwrite(pk, elem_sz, n_blk, fp) == n_blk) &&
                                     (std::fwrite(pv, elem_sz, n_blk, fp) == n_blk);
                            }
                        } else {
                            const int kvi = full_kv_idx_[static_cast<size_t>(il)];
                            const int b_start = done >> MFlashKvStore::kBlockShift;
                            const int b_end   = (done + chunk + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                            for (int b0 = b_start; b0 < b_end; b0 += mf_step_blks) {
                                const int b1 = std::min(b_end, b0 + mf_step_blks);
                                kv_mflash_.prefetch_block_range(kvi, b0, b1, nullptr);
                                const int t_lo = std::max(done, b0 << MFlashKvStore::kBlockShift);
                                const int t_hi = std::min(done + chunk, b1 << MFlashKvStore::kBlockShift);
                                for (int t = t_lo; t < t_hi; ++t) {
                                    const size_t rel = static_cast<size_t>(t - done);
                                    for (int hkv = 0; hkv < Hkv; ++hkv) {
                                        const size_t dst_off = (static_cast<size_t>(hkv) * static_cast<size_t>(chunk) + rel) * bph;
                                        std::memcpy(k_stage.data() + dst_off, kv_mflash_.k_ptr_resident(kvi, t, hkv), bph * sizeof(BlockQ8_0));
                                        std::memcpy(v_stage.data() + dst_off, kv_mflash_.v8_ptr_resident(kvi, t, hkv), bph * sizeof(BlockQ8_0));
                                    }
                                }
                            }
                            const uint8_t q4_flag = 0u;
                            ok = (std::fwrite(&q4_flag, 1, 1, fp) == 1);
                            for (int hkv = 0; ok && hkv < Hkv; ++hkv) {
                                const size_t h_off = static_cast<size_t>(hkv) * n_blk;
                                ok = (std::fwrite(k_stage.data() + h_off, sizeof(BlockQ8_0), n_blk, fp) == n_blk) &&
                                     (std::fwrite(v_stage.data() + h_off, sizeof(BlockQ8_0), n_blk, fp) == n_blk);
                            }
                        }
                        done += chunk;
                    }
                }
            }
        }
        if (ok) {
            const uint8_t has_bk = (!binkv_.empty() && opts_.kv_binkv) ? 1u : 0u;
            ok = (std::fwrite(&has_bk, 1, 1, fp) == 1);
            if (ok && has_bk) {
                for (int il = 0; ok && il < cfg_.n_layer; ++il) {
                    if (cfg_.is_swa[static_cast<size_t>(il)] || !binkv_[static_cast<size_t>(il)].enabled()) continue;
                    const auto & bk = binkv_[static_cast<size_t>(il)];
                    for (int hk = 0; ok && hk < bk.n_kv; ++hk) {
                        ok = (std::fwrite(bk.bits[static_cast<size_t>(hk)].data(), sizeof(uint64_t),
                                          static_cast<size_t>(pos_) * static_cast<size_t>(bk.n_words), fp) ==
                              static_cast<size_t>(pos_) * static_cast<size_t>(bk.n_words)) &&
                             (std::fwrite(bk.meta[static_cast<size_t>(hk)].data(), sizeof(BinKvMeta),
                                          static_cast<size_t>(pos_), fp) == static_cast<size_t>(pos_));
                    }
                }
            }
            if (ok) {
                ok = (std::fwrite(logits_.data(), sizeof(float), static_cast<size_t>(cfg_.n_vocab), fp) ==
                      static_cast<size_t>(cfg_.n_vocab)) &&
                     (std::fwrite(last_hidden_.data(), sizeof(float), static_cast<size_t>(cfg_.n_embd), fp) ==
                      static_cast<size_t>(cfg_.n_embd));
            }
        }
        if (fc.close() != 0) ok = false;
        return ok;
    }

    // Restore exact KV cache + shortconv state + BinKV + logits + token history from local flash.
    bool restore_slot(const std::string & path, std::vector<int32_t> & cached_ids) {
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
        SlotFileHeader hdr {};
        bool ok = (std::fread(&hdr, sizeof(hdr), 1, fp) == 1);
        if (ok) {
            ok = (std::memcmp(hdr.magic, "QCKV0001", 8) == 0 &&
                  (hdr.version == 2 || hdr.version == 3) &&
                  hdr.n_layer == static_cast<uint32_t>(cfg_.n_layer) &&
                  hdr.n_embd == static_cast<uint32_t>(cfg_.n_embd) &&
                  hdr.n_head_kv == static_cast<uint32_t>(cfg_.n_head_kv) &&
                  hdr.n_head_dim == static_cast<uint32_t>(cfg_.n_head_dim) &&
                  hdr.n_swa == static_cast<uint32_t>(cfg_.n_swa) &&
                  hdr.n_conv == static_cast<uint32_t>(cfg_.n_conv) &&
                  hdr.model_sig == model_signature() &&
                  hdr.pos > 0 &&
                  hdr.pos < static_cast<uint32_t>(max_ctx_) &&
                  hdr.n_cached_ids == hdr.pos);
        }
        std::vector<int32_t> ids;
        if (ok) {
            ids.resize(hdr.n_cached_ids);
            ok = (std::fread(ids.data(), sizeof(int32_t), ids.size(), fp) == ids.size());
        }
        auto read_vecs = [&](std::vector<std::vector<float>> & vv) {
            for (auto & v : vv) {
                if (!ok) return;
                ok = (std::fread(v.data(), sizeof(float), v.size(), fp) == v.size());
            }
        };
        const int n_tok = static_cast<int>(hdr.pos);
        bool loaded_exact_binkv = false;
        if (ok) {
            ensure_kv_capacity(n_tok);
            kv_.reset(true);
            if (use_mflash_kv_) kv_mflash_.reset(/*release_disk=*/true);
            read_vecs(conv_k_);
            read_vecs(conv_v_);
            read_vecs(conv_attn_);
            read_vecs(conv_ffn_);
            if (ok) {
                if (!use_mflash_kv_) {
                    ok = kv_.restore_active(fp, n_tok);
                } else {
                    const int Hkv = cfg_.n_head_kv;
                    const int D = cfg_.n_head_dim;
                    const size_t bph = static_cast<size_t>(D / 32);
                    const size_t pg_toks = static_cast<size_t>(PagedKvStore::kPageSize);
                    std::vector<BlockQ8_0> k_stage(static_cast<size_t>(Hkv) * pg_toks * bph);
                    std::vector<BlockQ8_0> v_stage(static_cast<size_t>(Hkv) * pg_toks * bph);
                    std::vector<BlockQ4_0> q4_tmp;
                    alignas(64) float f_tmp[256];
                    for (int il = 0; ok && il < cfg_.n_layer; ++il) {
                        const bool is_swa = cfg_.is_swa[static_cast<size_t>(il)];
                        const int n_load = std::min(n_tok, is_swa ? kv_.cap(il) : max_ctx_);
                        int done = 0;
                        while (ok && done < n_load) {
                            const int pg = done >> PagedKvStore::kPageShift;
                            const int off = done & PagedKvStore::kPageMask;
                            const int chunk = std::min(n_load - done, PagedKvStore::kPageSize - off);
                            const size_t n_blk = static_cast<size_t>(chunk) * bph;
                            uint8_t q4_flag = 0u;
                            ok = (std::fread(&q4_flag, 1, 1, fp) == 1);
                            if (!ok) break;
                            if (is_swa) {
                                kv_.ensure_slot(il, done);
                                if ((q4_flag != 0u) != kv_.is_page_q4(il, pg)) { ok = false; break; }
                                const size_t elem_sz = q4_flag ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
                                for (int hkv = 0; ok && hkv < Hkv; ++hkv) {
                                    uint8_t * pk = q4_flag
                                        ? reinterpret_cast<uint8_t *>(kv_.k_ptr_q4(il, done, hkv))
                                        : reinterpret_cast<uint8_t *>(kv_.k_ptr(il, done, hkv));
                                    uint8_t * pv = q4_flag
                                        ? reinterpret_cast<uint8_t *>(kv_.v_ptr_q4(il, done, hkv))
                                        : reinterpret_cast<uint8_t *>(kv_.v_ptr(il, done, hkv));
                                    ok = (std::fread(pk, elem_sz, n_blk, fp) == n_blk) &&
                                         (std::fread(pv, elem_sz, n_blk, fp) == n_blk);
                                }
                            } else {
                                const int kvi = full_kv_idx_[static_cast<size_t>(il)];
                                if (q4_flag == 0u) {
                                    for (int hkv = 0; ok && hkv < Hkv; ++hkv) {
                                        const size_t h_off = static_cast<size_t>(hkv) * n_blk;
                                        ok = (std::fread(k_stage.data() + h_off, sizeof(BlockQ8_0), n_blk, fp) == n_blk) &&
                                             (std::fread(v_stage.data() + h_off, sizeof(BlockQ8_0), n_blk, fp) == n_blk);
                                    }
                                } else {
                                    q4_tmp.resize(n_blk);
                                    auto q4_to_q8 = [&](const BlockQ4_0 * src, BlockQ8_0 * dst, int n_t) {
                                        for (int dt = 0; dt < n_t; ++dt) {
                                            const BlockQ4_0 * b4 = src + static_cast<size_t>(dt) * bph;
                                            for (size_t bi = 0; bi < bph; ++bi) {
                                                const float d = fp16_to_fp32(b4[bi].d);
                                                for (int j = 0; j < 16; ++j) {
                                                    const uint8_t q = b4[bi].qs[j];
                                                    f_tmp[bi * 32 + j +  0] = static_cast<float>(static_cast<int>(q & 0x0Fu) - 8) * d;
                                                    f_tmp[bi * 32 + j + 16] = static_cast<float>(static_cast<int>(q >> 4) - 8) * d;
                                                }
                                            }
                                            quantize_q8_0(f_tmp, dst + static_cast<size_t>(dt) * bph, D);
                                        }
                                    };
                                    for (int hkv = 0; ok && hkv < Hkv; ++hkv) {
                                        const size_t h_off = static_cast<size_t>(hkv) * n_blk;
                                        ok = (std::fread(q4_tmp.data(), sizeof(BlockQ4_0), n_blk, fp) == n_blk);
                                        if (ok) q4_to_q8(q4_tmp.data(), k_stage.data() + h_off, chunk);
                                        ok = ok && (std::fread(q4_tmp.data(), sizeof(BlockQ4_0), n_blk, fp) == n_blk);
                                        if (ok) q4_to_q8(q4_tmp.data(), v_stage.data() + h_off, chunk);
                                    }
                                }
                                if (ok) {
                                    for (int dt = 0; dt < chunk; ++dt) {
                                        const int t = done + dt;
                                        const int32_t mf_slot = kv_mflash_.prepare_write_token(kvi, t);
                                        const int mf_off = t & MFlashKvStore::kBlockMask;
                                        for (int hkv = 0; hkv < Hkv; ++hkv) {
                                            const size_t src_off = (static_cast<size_t>(hkv) * static_cast<size_t>(chunk) + static_cast<size_t>(dt)) * bph;
                                            std::memcpy(kv_mflash_.k_ptr_in_slot(kvi, mf_slot, mf_off, hkv),
                                                        k_stage.data() + src_off, bph * sizeof(BlockQ8_0));
                                            std::memcpy(kv_mflash_.v8_ptr_in_slot(kvi, mf_slot, mf_off, hkv),
                                                        v_stage.data() + src_off, bph * sizeof(BlockQ8_0));
                                        }
                                    }
                                }
                            }
                            done += chunk;
                        }
                    }
                }
            }
            if (ok && hdr.version == 3) {
                uint8_t has_bk = 0u;
                ok = (std::fread(&has_bk, 1, 1, fp) == 1);
                if (ok && has_bk) {
                    const int bnw = binkv_n_words(cfg_.n_head_dim);
                    const size_t n_words_h = static_cast<size_t>(n_tok) * static_cast<size_t>(bnw);
                    if (!binkv_.empty()) {
                        for (int il = 0; ok && il < cfg_.n_layer; ++il) {
                            if (cfg_.is_swa[static_cast<size_t>(il)] || !binkv_[static_cast<size_t>(il)].enabled()) continue;
                            auto & bk = binkv_[static_cast<size_t>(il)];
                            for (int hk = 0; ok && hk < bk.n_kv; ++hk) {
                                ok = (std::fread(bk.bits[static_cast<size_t>(hk)].data(), sizeof(uint64_t), n_words_h, fp) == n_words_h) &&
                                     (std::fread(bk.meta[static_cast<size_t>(hk)].data(), sizeof(BinKvMeta), static_cast<size_t>(n_tok), fp) ==
                                      static_cast<size_t>(n_tok));
                            }
                        }
                        loaded_exact_binkv = ok;
                    } else {
                        const off_t skip = static_cast<off_t>(static_cast<uint64_t>(n_full_attn_) *
                                                              static_cast<uint64_t>(cfg_.n_head_kv) *
                                                              (static_cast<uint64_t>(n_words_h) * sizeof(uint64_t) +
                                                               static_cast<uint64_t>(n_tok) * sizeof(BinKvMeta)));
                        ok = (::fseeko(fp, skip, SEEK_CUR) == 0);
                    }
                }
                if (ok) {
                    ok = (std::fread(logits_.data(), sizeof(float), static_cast<size_t>(cfg_.n_vocab), fp) ==
                          static_cast<size_t>(cfg_.n_vocab)) &&
                         (std::fread(last_hidden_.data(), sizeof(float), static_cast<size_t>(cfg_.n_embd), fp) ==
                          static_cast<size_t>(cfg_.n_embd));
                }
            }
        }
        fc.close();
        if (!ok) {
            reset_state();
            cached_ids.clear();
            return false;
        }
        pos_ = n_tok;
        if (!binkv_.empty() && !loaded_exact_binkv) rebuild_binkv_from_kv(pos_);
        cached_ids = std::move(ids);
        return true;
    }

    // Seed KV store up to `target_pos` with valid Q8_0 pages for exact long-context (2k..256k) probing.
    void seed_synthetic_context(int target_pos) {
        reset_state();
        const int clamped = std::max(0, std::min(target_pos, max_ctx_ - 1));
        ensure_kv_capacity(clamped);
        if (!use_mflash_kv_) {
            kv_.populate_synthetic(clamped);
            if (!binkv_.empty()) rebuild_binkv_from_kv(clamped);
            pos_ = clamped;
            return;
        }
        seed_kv_bench_pos(clamped);
    }

    // Benchmark helper (--bench-kv-pos N): allocates, touches, and populates real KV + BinKV
    // up to `n_seed` tokens so steady-state 0.5K/128K/256K memory & decode kernels can be measured accurately.
    bool seed_kv_bench_pos(int n_seed) {
        if (n_seed < 0 || n_seed > max_ctx_) return false;
        reset_state();
        if (n_seed == 0) return true;
        ensure_kv_capacity(n_seed);
        constexpr int kPat = 64;
        const int dh = cfg_.n_head_dim;
        const int Hkv = cfg_.n_head_kv;
        const int nb = dh / 32;
        std::vector<BlockQ8_0> pat_k(static_cast<size_t>(kPat) * nb);
        std::vector<BlockQ8_0> pat_v(static_cast<size_t>(kPat) * nb);
        std::vector<std::vector<float>> pat_k_f(static_cast<size_t>(kPat), std::vector<float>(static_cast<size_t>(dh)));
        std::vector<std::vector<float>> pat_v_f(static_cast<size_t>(kPat), std::vector<float>(static_cast<size_t>(dh)));
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        auto next_f = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const uint32_t u = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
            return (static_cast<float>(u) / 8388608.0f) - 1.0f;
        };
        for (int p = 0; p < kPat; ++p) {
            float ss = 0.0f;
            for (int d = 0; d < dh; ++d) {
                const float x = next_f();
                pat_k_f[static_cast<size_t>(p)][static_cast<size_t>(d)] = x;
                ss += x * x;
            }
            const float inv = 1.0f / std::sqrt(ss + 1e-6f);
            for (int d = 0; d < dh; ++d) pat_k_f[static_cast<size_t>(p)][static_cast<size_t>(d)] *= inv;
            quantize_q8_0(pat_k_f[static_cast<size_t>(p)].data(), pat_k.data() + static_cast<size_t>(p) * nb, dh);
            for (int d = 0; d < dh; ++d) pat_v_f[static_cast<size_t>(p)][static_cast<size_t>(d)] = next_f() * 0.25f;
            quantize_q8_0(pat_v_f[static_cast<size_t>(p)].data(), pat_v.data() + static_cast<size_t>(p) * nb, dh);
        }
        const int bnw = binkv_n_words(dh);
        std::vector<uint64_t> pat_bk_bits(static_cast<size_t>(kPat) * bnw);
        std::vector<BinKvMeta> pat_bk_meta(static_cast<size_t>(kPat));
        for (int p = 0; p < kPat; ++p) {
            binkv_encode_key(pat_k_f[static_cast<size_t>(p)].data(), dh,
                             pat_bk_bits.data() + static_cast<size_t>(p) * bnw,
                             &pat_bk_meta[static_cast<size_t>(p)]);
        }
        for (int il = 0; il < cfg_.n_layer; ++il) {
            const bool is_swa = cfg_.is_swa[static_cast<size_t>(il)];
            if (is_swa || !use_mflash_kv_) {
                const int cap = kv_.cap(il);
                const int n_fill = std::min(n_seed, cap);
                for (int pos = 0; pos < n_fill; ++pos) {
                    const int pat = (pos * 13 + 7) & (kPat - 1);
                    kv_.ensure_slot(il, pos);
                    for (int hk = 0; hk < Hkv; ++hk) {
                        const int ph = (pat + hk * 17) & (kPat - 1);
                        kv_.write_kv(il, pos, hk, pat_k_f[static_cast<size_t>(ph)].data(), pat_v_f[static_cast<size_t>(ph)].data());
                    }
                }
            } else {
                const int kvi = full_kv_idx_[static_cast<size_t>(il)];
                for (int pos = 0; pos < n_seed; ++pos) {
                    const int pat = (pos * 13 + 7) & (kPat - 1);
                    const int32_t mf_slot = kv_mflash_.prepare_write_token(kvi, pos);
                    const int mf_off = pos & MFlashKvStore::kBlockMask;
                    for (int hk = 0; hk < Hkv; ++hk) {
                        const int ph = (pat + hk * 17) & (kPat - 1);
                        std::memcpy(kv_mflash_.k_ptr_in_slot(kvi, mf_slot, mf_off, hk),
                                    pat_k.data() + static_cast<size_t>(ph) * nb,
                                    static_cast<size_t>(nb) * sizeof(BlockQ8_0));
                        std::memcpy(kv_mflash_.v8_ptr_in_slot(kvi, mf_slot, mf_off, hk),
                                    pat_v.data() + static_cast<size_t>(ph) * nb,
                                    static_cast<size_t>(nb) * sizeof(BlockQ8_0));
                    }
                }
            }
            if (!is_swa && il < static_cast<int>(binkv_.size()) && binkv_[static_cast<size_t>(il)].enabled()) {
                auto & bk = binkv_[static_cast<size_t>(il)];
                for (int pos = 0; pos < n_seed; ++pos) {
                    const int pat = (pos * 13 + 7) & (kPat - 1);
                    for (int hk = 0; hk < Hkv; ++hk) {
                        const int ph = (pat + hk * 17) & (kPat - 1);
                        std::memcpy(bk.bits[static_cast<size_t>(hk)].data() + static_cast<size_t>(pos) * bnw,
                                    pat_bk_bits.data() + static_cast<size_t>(ph) * bnw,
                                    static_cast<size_t>(bnw) * sizeof(uint64_t));
                        bk.meta[static_cast<size_t>(hk)][static_cast<size_t>(pos)] = pat_bk_meta[static_cast<size_t>(ph)];
                    }
                }
            }
        }
        if (!use_mflash_kv_) kv_.release_cold_spill_cache();
        pos_ = n_seed;
        return true;
    }

    // Run one token at current position, advance pos_, optionally compute logits.
    void step(int32_t token_id, bool compute_logits) {
        step_impl(token_id, compute_logits, /*draft_mode=*/false);
    }

    int32_t argmax_logit() const {
        int32_t best = 0;
        float best_v = logits_[0];
        for (int32_t i = 1; i < cfg_.n_vocab; ++i) {
            if (logits_[i] > best_v) { best_v = logits_[i]; best = i; }
        }
        return best;
    }

    int pos() const { return pos_; }

private:
    struct SwaSlotBackup {
        bool valid = false;
        int slot = 0;
        std::vector<BlockQ8_0> k, v;
    };

    void step_batch_impl(const int32_t * tokens, int B, int logits_from, bool draft_mode) {
        if (!draft_mode) {
            prefill_cancelled_ = false;
            prefill_state_reset_ = false;
        }
        if (B <= 0) return;
        if (B == 1) {
            const bool need = (logits_from <= 0);
            step_impl(tokens[0], need, draft_mode);
            if (!draft_mode && df2_n_taps_ > 0) {
                df2_batch_taps_ = df2_last_tap_;
            }
            if (need) {
                batch_logits_.resize(1);
                batch_logits_[0] = logits_;
                batch_hidden_.resize(1);
                batch_hidden_[0] = last_hidden_;
            } else {
                batch_logits_.clear();
                batch_hidden_.clear();
            }
            return;
        }
        const int env_prefill_ch = qc::read_tarkh_prefill_chunk_env(64, kMaxBatch);
        int max_ch = 128;
        if (env_prefill_ch > 0) {
            max_ch = env_prefill_ch;
        } else if (tarkh_mode_ && !draft_mode) {
            const int64_t avail_mib = read_linux_mem_avail_mib();
            if (avail_mib <= 0 || avail_mib >= 2000) max_ch = kMaxBatch; // 384: 3x fewer DRAM loads & m_e=24 L1-Deq GEMM!
            else if (avail_mib >= 1200) max_ch = 256;
            else max_ch = 128;
        } else {
            max_ch = 128;
        }
        const bool want_loopfill = (!draft_mode && cfg_.n_loop_pass >= 3 &&
                                    (opts_.loop_prefill_passes == 1 || opts_.loop_prefill_passes == 2) &&
                                    B >= 256 && logits_from == B - 1);
        if (B > max_ch || want_loopfill) {
            std::vector<float> all_taps;
            const size_t stride = static_cast<size_t>(df2_n_taps_) * static_cast<size_t>(cfg_.n_embd);
            if (!draft_mode && df2_n_taps_ > 0) {
                all_taps.resize(static_cast<size_t>(B) * stride);
            }
            const int lf_sink_end = want_loopfill ? 64 : 0;
            const int lf_bulk_end = want_loopfill ? (B - 128) : 0;
            int off = 0;
            while (off < B) {
                const auto pace_t0 = (!draft_mode && prefill_pace_fn_)
                    ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!draft_mode && prefill_cancel_fn_ && prefill_cancel_fn_(prefill_cancel_ctx_)) {
                    prefill_cancelled_ = true;
                    return;
                }
                int chunk = std::min(max_ch, B - off);
                int chunk_lf_passes = cfg_.n_loop_pass;
                if (want_loopfill) {
                    if (off < lf_sink_end) {
                        chunk = std::min(chunk, lf_sink_end - off);
                        chunk_lf_passes = cfg_.n_loop_pass;
                    } else if (off < lf_bulk_end) {
                        chunk = std::min(chunk, lf_bulk_end - off);
                        chunk_lf_passes = opts_.loop_prefill_passes;
                    } else {
                        chunk_lf_passes = cfg_.n_loop_pass;
                    }
                }
                int lf = std::max(0, logits_from - off);
                if (lf >= chunk) lf = chunk;
                step_batch_chunk_impl(tokens + off, chunk, lf, draft_mode, chunk_lf_passes);
                if (!draft_mode && prefill_cancelled_) return;
                if (!draft_mode && df2_n_taps_ > 0) {
                    std::memcpy(all_taps.data() + static_cast<size_t>(off) * stride,
                                df2_batch_taps_.data(), static_cast<size_t>(chunk) * stride * sizeof(float));
                }
                off += chunk;
                if (!draft_mode && prefill_pace_fn_ && off < B) {
                    const int64_t chunk_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - pace_t0).count();
                    prefill_pace_fn_(prefill_pace_ctx_, chunk_us);
                }
            }
            if (!draft_mode && df2_n_taps_ > 0) df2_batch_taps_.swap(all_taps);
            if (!draft_mode && B >= 32 && logits_from < B) {
                if (vk_tarkh_active_) vk_.release_prefill_stage();
                vk_moe_scratch_.release();
                if (quanta_pool_.active()) quanta_pool_.on_prefill_done();
                release_prefill_batch_excess();
            }
            return;
        }
        step_batch_chunk_impl(tokens, B, logits_from, draft_mode, cfg_.n_loop_pass);
        if (!draft_mode && B >= 32 && logits_from < B) {
            if (vk_tarkh_active_) vk_.release_prefill_stage();
            vk_moe_scratch_.release();
            if (quanta_pool_.active()) quanta_pool_.on_prefill_done();
            release_prefill_batch_excess();
        }
    }

    int effective_k_for_layer(int il, int ip, bool draft_mode) const {
        if (draft_mode) {
            return (selfspec_draft_k_ > 0) ? std::min(cfg_.n_expert_used, selfspec_draft_k_) : cfg_.n_expert_used;
        }
        int K = cfg_.layer_k.empty() ? cfg_.n_expert_used : cfg_.layer_k[il];
        const int n_loop_core = (cfg_.n_loop_pass > 1) ? (cfg_.loop_core_end - cfg_.loop_core_start) : 0;
        const bool has_sched = (opts_.loop_k_sched[0] > 0 || opts_.loop_k_sched[1] > 0 ||
                                opts_.loop_k_sched[2] > 0 || opts_.loop_k_sched[3] > 0 || opts_.loop_k_sched[4] > 0);
        if (has_sched) {
            int stage = 0;
            if (n_loop_core > 0 && il >= cfg_.loop_core_start) {
                const int rel = il - cfg_.loop_core_start;
                if (rel < cfg_.n_loop_pass * n_loop_core) {
                    stage = 1 + std::min(2, rel / n_loop_core);
                } else {
                    stage = 4;
                }
            }
            if (opts_.loop_k_sched[stage] > 0) {
                K = std::min(cfg_.n_expert, opts_.loop_k_sched[stage]);
            }
        } else if (opts_.loop_k_decay && n_loop_core > 0 && ip >= cfg_.loop_core_start && ip < cfg_.loop_core_end) {
            const int pass = (il - cfg_.loop_core_start) / n_loop_core;
            if (pass == 0) K = std::max(opts_.moe_k_min, K - 2);
            else if (pass == 1) K = std::max(opts_.moe_k_min, K - 1);
        }
        return std::max(1, std::min(K, 16));
    }

    void prefetch_loop0_experts(const PhysLayer & L, const int * ids, int count) const {
        if (count <= 0 || !L.ffn_gate_up_exps || !L.ffn_down_exps) return;
        const size_t gu_eb = L.ffn_gate_up_exps->slice_bytes();
        const size_t dn_eb = L.ffn_down_exps->slice_bytes();
        const int n_pf = std::min(count, 6);
        for (int k = 0; k < n_pf; ++k) {
            const int eid = ids[k];
            if (eid < 0 || eid >= cfg_.n_expert) continue;
            const uint8_t * gu_p = L.ffn_gate_up_exps->data + static_cast<size_t>(eid) * gu_eb;
            const uint8_t * dn_p = L.ffn_down_exps->data + static_cast<size_t>(eid) * dn_eb;
            prefetch_strm(gu_p);
            prefetch_strm(gu_p + 256);
            prefetch_strm(dn_p);
#if defined(__ANDROID__)
            const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            if (gguf_ && gguf_->file_size() > (4ULL << 30)) {
                const uintptr_t g0 = reinterpret_cast<uintptr_t>(gu_p) & ~(ps - 1);
                const uintptr_t g1 = (reinterpret_cast<uintptr_t>(gu_p + gu_eb) + ps - 1) & ~(ps - 1);
                ::madvise(reinterpret_cast<void *>(g0), g1 - g0, MADV_WILLNEED);
                const uintptr_t d0 = reinterpret_cast<uintptr_t>(dn_p) & ~(ps - 1);
                const uintptr_t d1 = (reinterpret_cast<uintptr_t>(dn_p + dn_eb) + ps - 1) & ~(ps - 1);
                ::madvise(reinterpret_cast<void *>(d0), d1 - d0, MADV_WILLNEED);
            }
#endif
        }
    }

    void step_impl(int32_t token_id, bool compute_logits, bool draft_mode) {
        using Clock = std::chrono::steady_clock;
        auto now = [] { return Clock::now(); };
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        pool_->adapt_for_batch(1);
        pool_->begin_active();
        const int E = cfg_.n_embd;
        const int H = cfg_.n_head;
        const int Hkv = cfg_.n_head_kv;
        const int D = cfg_.n_head_dim;
        const int G = H / Hkv; // 3 for Inkling-2-Mini
        const int F = cfg_.n_ff_exp;
        const int C = cfg_.n_conv;
        const int n_kv_dim = Hkv * D; // 1024
        const int n_q_dim  = H * D;   // 3072

        PagedKvStore & cur_kv = draft_mode ? draft_kv_ : kv_;
        int & cur_pos = draft_mode ? draft_pos_ : pos_;
        if (cur_pos >= max_ctx_) {
            pool_->end_active();
            throw std::runtime_error("Inkling2Engine::step: context length exceeded max_ctx");
        }
        ensure_kv_capacity(cur_pos + 1, draft_mode);
        auto & ck = draft_mode ? draft_conv_k_ : conv_k_;
        auto & cv = draft_mode ? draft_conv_v_ : conv_v_;
        auto & ca = draft_mode ? draft_conv_attn_ : conv_attn_;
        auto & cf = draft_mode ? draft_conv_ffn_ : conv_ffn_;
        const int n_layer_run = draft_mode ? cfg_.n_layer_phys : cfg_.n_layer;

        const float tau = 1.0f + cfg_.log_scale_alpha *
            std::log(std::max(1.0f, static_cast<float>(cur_pos + 1) / static_cast<float>(cfg_.log_scale_floor)));

        auto t0 = now();
        if (tarkh_mode_) {
            tarkh_embed_row(token_id, tmp_embd_.data());
        } else {
            dequant_row(*tok_embd_, token_id, tmp_embd_.data());
        }
        rms_norm(cur_.data(), tmp_embd_.data(), tok_norm_, E, cfg_.rms_eps);

        int n_blocks = 0;
        int prelude_n_blocks = 0;
        int bank_start = 0;
        int bank_count = 0;
        const int n_loop_core = (!draft_mode && cfg_.n_loop_pass > 1) ? (cfg_.loop_core_end - cfg_.loop_core_start) : 0;

        auto t1 = now();
        if (!draft_mode) prof_.other_ms += ms(t0, t1);

        int loop0_ids[16][16];
        int loop0_k[16] = {};

        for (int il = 0; il < n_layer_run; ++il) {
            const int ip = draft_mode ? il : cfg_.loop_layer(il);
            const PhysLayer & L = layers_[ip];
            const bool is_swa = draft_mode ? phys_is_swa_[ip] : cfg_.is_swa[il];
            int K = effective_k_for_layer(il, ip, draft_mode);
            bool has_msg = false;

            auto ta = now();
            if (n_loop_core > 0 && ip >= cfg_.loop_core_start && ip < cfg_.loop_core_end) {
                const int pass = (il - cfg_.loop_core_start) / n_loop_core;
                if (pass > 0) {
                    const int cidx = ip - cfg_.loop_core_start;
                    if (cidx >= 0 && cidx < 16 && loop0_k[cidx] > 0) {
                        prefetch_loop0_experts(L, loop0_ids[cidx], loop0_k[cidx]);
                    }
                }
                if (ip == cfg_.loop_core_start) {
                    if (pass == 0) {
                        prelude_n_blocks = n_blocks;
                        for (int b = 0; b < n_blocks; ++b) prelude_blocks_[b] = blocks_[b];
                        prelude_cur_ = cur_;
                    } else {
                        bank_start = prelude_n_blocks + 1;
                        bank_count = n_blocks - bank_start;
                        for (int b = 0; b < bank_count; ++b) bank_[b] = blocks_[bank_start + b];
                        bank_[bank_count] = cur_;
                        n_blocks = prelude_n_blocks;
                        for (int b = 0; b < n_blocks; ++b) blocks_[b] = prelude_blocks_[b];
                        cur_ = prelude_cur_;
                    }
                }
                if (pass > 0) {
                    has_msg = true;
                    const int row = 2 * (ip - cfg_.loop_core_start);
                    mix_multi(bank_.data(), bank_count + 1,
                              loop_res_query_ + static_cast<size_t>(row) * E, 2, msg_tmp_);
                    msg_[0] = msg_tmp_[0];
                    msg_[3] = msg_tmp_[1];
                    mix_multi(bank_.data(), bank_count + 1,
                              loop_kv_res_query_ + static_cast<size_t>(row) * E, 2, msg_tmp_);
                    msg_[1] = msg_tmp_[0];
                    msg_[2] = msg_tmp_[1];
                }
            }

            inp_sa_ = cur_;

            if (L.attn_res_query) {
                const float * ptrs[32];
                for (int b = 0; b < n_blocks; ++b) ptrs[b] = blocks_[b].data();
                ptrs[n_blocks] = cur_.data();
                const int nq = is_swa ? 1 : 3;
                mix_multi_ptrs(ptrs, n_blocks + 1, L.attn_res_query, nq, attn_in_);
                if (is_swa && has_msg) {
                    std::memcpy(attn_in_[1].data(), attn_in_[0].data(), static_cast<size_t>(E) * sizeof(float));
                    std::memcpy(attn_in_[2].data(), attn_in_[0].data(), static_cast<size_t>(E) * sizeof(float));
                }
            } else {
                std::memcpy(attn_in_[0].data(), cur_.data(), static_cast<size_t>(E) * sizeof(float));
                if (!is_swa || has_msg) {
                    std::memcpy(attn_in_[1].data(), cur_.data(), static_cast<size_t>(E) * sizeof(float));
                    std::memcpy(attn_in_[2].data(), cur_.data(), static_cast<size_t>(E) * sizeof(float));
                }
            }

            // PARALLEL FUSED Q/K/V loop message control (all 3 independent -> 2 barriers total!)
            if (has_msg) {
                auto tc0 = now();
                if (tarkh_mode_) apply_control_qkv_tarkh(L);
                else            apply_control_qkv(L);
                prof_.ctrl_ms += ms(tc0, now());
            }

            const bool shared_qkv_in = is_swa && !has_msg;
            if (tarkh_mode_) {
                if (shared_qkv_in) {
                    rms_norm(attn_in_[0].data(), attn_in_[0].data(), L.attn_norm, E, cfg_.rms_eps);
                } else {
                    const float * norms[3] = {
                        is_swa ? L.attn_norm : L.attn_q_norm,
                        is_swa ? L.attn_norm : L.attn_k_norm,
                        is_swa ? L.attn_norm : L.attn_v_norm,
                    };
                    for (int j = 0; j < 3; ++j) {
                        rms_norm(attn_in_[j].data(), attn_in_[j].data(), norms[j], E, cfg_.rms_eps);
                    }
                }
                auto tb = now();
                prof_.other_ms += ms(ta, tb);

                // Shared sign_in input A8 quantization cache: quantizes each unique (x, rot_in, sign_in) ONCE!
                const float * q_in = attn_in_[0].data();
                const float * k_in = shared_qkv_in ? q_in : attn_in_[1].data();
                const float * v_in = shared_qkv_in ? q_in : attn_in_[2].data();
                const float * cache_x = nullptr;
                int cache_rot = -1;
                const uint32_t * cache_sig = nullptr;
                const void * cache_perm = nullptr;
                auto run_tarkh_proj = [&](const inkling2_tarkh_detail::TarkhLinear & M,
                                         const float * x, float * y) {
                    if (M.uses_a8()) {
                        const bool need_2d = M.needs_tvq2d();
                        const bool need_hbcq = M.needs_hbcq();
                        if (cache_x != x || cache_rot != M.rot_in ||
                            cache_sig != M.sign_in_bits || cache_perm != M.perm_in_ptr) {
                            qc::tarkh::quantize_a8_tvq(x, M.K, M.rot_in, M.sign_in_bits,
                                                      M.perm_in_ptr, M.perm_in_is_u16, need_2d, tarkh_xq_cache_, need_hbcq);
                            cache_x = x;
                            cache_rot = M.rot_in;
                            cache_sig = M.sign_in_bits;
                            cache_perm = M.perm_in_ptr;
                        } else {
                            if (need_2d) qc::tarkh::ensure_tvq2d(tarkh_xq_cache_);
                            if (need_hbcq) qc::tarkh::ensure_hbcq_lut(tarkh_xq_cache_);
                        }
                        M.matvec_preq(tarkh_xq_cache_, x, y, pool_);
                    } else {
                        M.matvec_f32(x, y, pool_);
                    }
                };

                // Tarkh-Turbo v16.10: Single-barrier Fused Q+Gate+Rel+K+V TVQ projection (-192 barriers/tok across 48 layers!)
                const bool can_fuse_qkv5 = pool_ && pool_->n_threads() > 1 &&
                    L.f_wq.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wgate.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wrel.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wk.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wv.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wq.rot_in == L.f_wgate.rot_in && L.f_wq.rot_in == L.f_wrel.rot_in &&
                    L.f_wq.sign_in_bits == L.f_wgate.sign_in_bits && L.f_wq.sign_in_bits == L.f_wrel.sign_in_bits &&
                    L.f_wq.perm_in_ptr == L.f_wgate.perm_in_ptr && L.f_wq.perm_in_ptr == L.f_wrel.perm_in_ptr &&
                    (!shared_qkv_in || (
                        L.f_wq.rot_in == L.f_wk.rot_in && L.f_wq.rot_in == L.f_wv.rot_in &&
                        L.f_wq.sign_in_bits == L.f_wk.sign_in_bits && L.f_wq.sign_in_bits == L.f_wv.sign_in_bits &&
                        L.f_wq.perm_in_ptr == L.f_wk.perm_in_ptr && L.f_wq.perm_in_ptr == L.f_wv.perm_in_ptr));
                if (can_fuse_qkv5) {
                    const bool q_2d = L.f_wq.needs_tvq2d() || L.f_wgate.needs_tvq2d() || L.f_wrel.needs_tvq2d() ||
                                      (shared_qkv_in && (L.f_wk.needs_tvq2d() || L.f_wv.needs_tvq2d()));
                    qc::tarkh::QuantInputA8 xq_q, xq_k, xq_v;
                    if (shared_qkv_in) {
                        qc::tarkh::quantize_a8_tvq(q_in, L.f_wq.K, L.f_wq.rot_in, L.f_wq.sign_in_bits,
                                                  L.f_wq.perm_in_ptr, L.f_wq.perm_in_is_u16, q_2d, xq_q);
                    } else {
                        pool_->parallel_steal(3, 1, [&](int j0, int j1) {
                            for (int j = j0; j < j1; ++j) {
                                if (j == 0) qc::tarkh::quantize_a8_tvq(q_in, L.f_wq.K, L.f_wq.rot_in, L.f_wq.sign_in_bits, L.f_wq.perm_in_ptr, L.f_wq.perm_in_is_u16, q_2d, xq_q);
                                else if (j == 1) qc::tarkh::quantize_a8_tvq(k_in, L.f_wk.K, L.f_wk.rot_in, L.f_wk.sign_in_bits, L.f_wk.perm_in_ptr, L.f_wk.perm_in_is_u16, L.f_wk.needs_tvq2d(), xq_k);
                                else qc::tarkh::quantize_a8_tvq(v_in, L.f_wv.K, L.f_wv.rot_in, L.f_wv.sign_in_bits, L.f_wv.perm_in_ptr, L.f_wv.perm_in_is_u16, L.f_wv.needs_tvq2d(), xq_v);
                            }
                        });
                    }
                    const qc::tarkh::QuantInputA8 & xk_ref = shared_qkv_in ? xq_q : xq_k;
                    const qc::tarkh::QuantInputA8 & xv_ref = shared_qkv_in ? xq_q : xq_v;
                    const int n0 = L.f_wq.N;
                    const int n1 = n0 + L.f_wgate.N;
                    const int n2 = n1 + L.f_wrel.N;
                    const int n3 = n2 + L.f_wk.N;
                    const int n4 = n3 + L.f_wv.N;
                    float * yq1[1] = { q_buf_.data() };
                    float * yg1[1] = { gate_buf_.data() };
                    float * yr1[1] = { rel_buf_.data() };
                    float * yk1[1] = { k_buf_.data() };
                    float * yv1[1] = { v_buf_.data() };
                    pool_->parallel_steal(n4, 64, [&](int r0, int r1) {
                        if (r0 < n0) qc::tarkh::matmul_batch_q8(L.f_wq.tvq, &xq_q, 1, yq1, nullptr, r0, std::min(r1, n0));
                        if (r1 > n0 && r0 < n1) qc::tarkh::matmul_batch_q8(L.f_wgate.tvq, &xq_q, 1, yg1, nullptr, std::max(0, r0 - n0), std::min(L.f_wgate.N, r1 - n0));
                        if (r1 > n1 && r0 < n2) qc::tarkh::matmul_batch_q8(L.f_wrel.tvq, &xq_q, 1, yr1, nullptr, std::max(0, r0 - n1), std::min(L.f_wrel.N, r1 - n1));
                        if (r1 > n2 && r0 < n3) qc::tarkh::matmul_batch_q8(L.f_wk.tvq, &xk_ref, 1, yk1, nullptr, std::max(0, r0 - n2), std::min(L.f_wk.N, r1 - n2));
                        if (r1 > n3) qc::tarkh::matmul_batch_q8(L.f_wv.tvq, &xv_ref, 1, yv1, nullptr, std::max(0, r0 - n3), std::min(L.f_wv.N, r1 - n3));
                    });
                } else {
                    run_tarkh_proj(L.f_wq,    q_in, q_buf_.data());
                    run_tarkh_proj(L.f_wgate, q_in, gate_buf_.data());
                    run_tarkh_proj(L.f_wrel,  q_in, rel_buf_.data());
                    run_tarkh_proj(L.f_wk,    k_in, k_buf_.data());
                    run_tarkh_proj(L.f_wv,    v_in, v_buf_.data());
                }
                L.f_wsink.matvec_f32(q_in, sink_buf_.data(), nullptr);
                if (!is_swa) {
                    L.f_wk_conv_proj.matvec_f32(k_in, k_dyn_.data(), nullptr);
                    L.f_wv_conv_proj.matvec_f32(v_in, v_dyn_.data(), nullptr);
                }
                if (draft_mode && selfspec_lora_.loaded()) {
                    quantize_q8_0(q_in, x_q8_[0].data(), E);
                    const BlockQ8_0 * q8_q = x_q8_[0].data();
                    const BlockQ8_0 * q8_k = q8_q;
                    const BlockQ8_0 * q8_v = q8_q;
                    if (!shared_qkv_in) {
                        quantize_q8_0(k_in, x_q8_[1].data(), E);
                        quantize_q8_0(v_in, x_q8_[2].data(), E);
                        q8_k = x_q8_[1].data();
                        q8_v = x_q8_[2].data();
                    }
                    selfspec_lora_.add_qkv_rel_deltas(ip, q8_q, q8_k, q8_v,
                                                      q_buf_.data(), k_buf_.data(), v_buf_.data(), rel_buf_.data(), *pool_);
                }
                auto tc = now();
                if (!draft_mode) prof_.attn_proj_ms += ms(tb, tc);
            } else {
                PreQ8_0_32 pre32_q[128], pre32_k[128], pre32_v[128];
                if (shared_qkv_in) {
                    rms_norm(attn_in_[0].data(), attn_in_[0].data(), L.attn_norm, E, cfg_.rms_eps);
                    quantize_q8_0(attn_in_[0].data(), x_q8_[0].data(), E);
                    prepare_q8_0_32(x_q8_[0].data(), pre32_q, E);
                } else {
                    const float * norms[3] = {
                        is_swa ? L.attn_norm : L.attn_q_norm,
                        is_swa ? L.attn_norm : L.attn_k_norm,
                        is_swa ? L.attn_norm : L.attn_v_norm,
                    };
                    PreQ8_0_32 * pre32s[3] = { pre32_q, pre32_k, pre32_v };
                    pool_->parallel_steal(3, 1, [&](int j0, int j1) {
                        for (int j = j0; j < j1; ++j) {
                            rms_norm(attn_in_[j].data(), attn_in_[j].data(), norms[j], E, cfg_.rms_eps);
                            quantize_q8_0(attn_in_[j].data(), x_q8_[j].data(), E);
                            prepare_q8_0_32(x_q8_[j].data(), pre32s[j], E);
                        }
                    });
                }

                auto tb = now();
                prof_.other_ms += ms(ta, tb);

                // FUSED ATTENTION PROJECTIONS (1 work-stealing dispatch for Q+gate+K+V+rel using PreQ8_0_32!)
                const BlockQ8_0 * q8_q = x_q8_[0].data();
                const BlockQ8_0 * q8_k = shared_qkv_in ? x_q8_[0].data() : x_q8_[1].data();
                const BlockQ8_0 * q8_v = shared_qkv_in ? x_q8_[0].data() : x_q8_[2].data();
                const PreQ8_0_32 * p32_q = pre32_q;
                const PreQ8_0_32 * p32_k = shared_qkv_in ? pre32_q : pre32_k;
                const PreQ8_0_32 * p32_v = shared_qkv_in ? pre32_q : pre32_v;
                alignas(64) PreQ8_0_64 pre64_q[64], pre64_k[64], pre64_v[64];
                if (L.wq->type == TensorType::Q2_0 || L.wgate->type == TensorType::Q2_0) {
                    prepare_q8_0_64(q8_q, pre64_q, E);
                }
                if (!shared_qkv_in && L.wk->type == TensorType::Q2_0) prepare_q8_0_64(q8_k, pre64_k, E);
                if (!shared_qkv_in && L.wv->type == TensorType::Q2_0) prepare_q8_0_64(q8_v, pre64_v, E);
                const PreQ8_0_64 * p64_q = pre64_q;
                const PreQ8_0_64 * p64_k = shared_qkv_in ? pre64_q : pre64_k;
                const PreQ8_0_64 * p64_v = shared_qkv_in ? pre64_q : pre64_v;

                const int total_qkv_rows = n_q_dim + n_q_dim + n_kv_dim + n_kv_dim + H * cfg_.n_rel;
                pool_->parallel_steal(total_qkv_rows, 128, [&](int r0, int r1) {
                    int r = r0;
                    while (r < r1) {
                        if (r < n_q_dim) {
                            int e = std::min(r1, n_q_dim);
                            if (L.pq.valid() && L.pq_is_q2) matvec_packed_q2_0_pre(L.pq, r, e, p64_q, q_buf_.data());
                            else if (L.pq.valid()) matvec_packed_q4_0_pre(L.pq, r, e, p32_q, q_buf_.data());
                            else if (L.wq->type == TensorType::Q2_0) matvec_q2_0_pre(L.wq->data, L.wq->row_bytes(), E, r, e, p64_q, q_buf_.data());
                            else matvec_rows(L.wq->type, L.wq->data, L.wq->row_bytes(), E, r, e, nullptr, q8_q, nullptr, q_buf_.data());
                            r = e;
                        } else if (r < 2 * n_q_dim) {
                            int off = n_q_dim;
                            int e = std::min(r1, 2 * n_q_dim);
                            if (L.pg.valid() && L.pg_is_q2) matvec_packed_q2_0_pre(L.pg, r - off, e - off, p64_q, gate_buf_.data());
                            else if (L.pg.valid()) matvec_packed_q4_0_pre(L.pg, r - off, e - off, p32_q, gate_buf_.data());
                            else if (L.wgate->type == TensorType::Q2_0) matvec_q2_0_pre(L.wgate->data, L.wgate->row_bytes(), E, r - off, e - off, p64_q, gate_buf_.data());
                            else matvec_rows(L.wgate->type, L.wgate->data, L.wgate->row_bytes(), E, r - off, e - off, nullptr, q8_q, nullptr, gate_buf_.data());
                            r = e;
                        } else if (r < 2 * n_q_dim + n_kv_dim) {
                            int off = 2 * n_q_dim;
                            int e = std::min(r1, off + n_kv_dim);
                            if (L.pk.valid() && L.pk_is_q2) matvec_packed_q2_0_pre(L.pk, r - off, e - off, p64_k, k_buf_.data());
                            else if (L.pk.valid()) matvec_packed_q4_0_pre(L.pk, r - off, e - off, p32_k, k_buf_.data());
                            else if (L.wk->type == TensorType::Q2_0) matvec_q2_0_pre(L.wk->data, L.wk->row_bytes(), E, r - off, e - off, p64_k, k_buf_.data());
                            else matvec_rows(L.wk->type, L.wk->data, L.wk->row_bytes(), E, r - off, e - off, nullptr, q8_k, nullptr, k_buf_.data());
                            r = e;
                        } else if (r < 2 * n_q_dim + 2 * n_kv_dim) {
                            int off = 2 * n_q_dim + n_kv_dim;
                            int e = std::min(r1, off + n_kv_dim);
                            if (L.pv.valid() && L.pv_is_q2) matvec_packed_q2_0_pre(L.pv, r - off, e - off, p64_v, v_buf_.data());
                            else if (L.pv.valid()) matvec_packed_q4_0_pre(L.pv, r - off, e - off, p32_v, v_buf_.data());
                            else if (L.wv->type == TensorType::Q2_0) matvec_q2_0_pre(L.wv->data, L.wv->row_bytes(), E, r - off, e - off, p64_v, v_buf_.data());
                            else matvec_rows(L.wv->type, L.wv->data, L.wv->row_bytes(), E, r - off, e - off, nullptr, q8_v, nullptr, v_buf_.data());
                            r = e;
                        } else {
                            int off = 2 * n_q_dim + 2 * n_kv_dim;
                            int e = std::min(r1, total_qkv_rows);
                            if (L.prel.valid()) matvec_packed_q4_0_pre(L.prel, r - off, e - off, p32_q, rel_buf_.data());
                            else matvec_rows(L.wrel->type, L.wrel->data, L.wrel->row_bytes(), E, r - off, e - off, nullptr, q8_q, nullptr, rel_buf_.data());
                            r = e;
                        }
                    }
                });
                matvec_rows(L.wsink->type, L.wsink->data, L.wsink->row_bytes(), E, 0, H, nullptr, q8_q, nullptr, sink_buf_.data());
                if (!is_swa) {
                    matvec_rows(L.wk_conv_proj->type, L.wk_conv_proj->data, L.wk_conv_proj->row_bytes(), E, 0, C * Hkv, nullptr, q8_k, nullptr, k_dyn_.data());
                    matvec_rows(L.wv_conv_proj->type, L.wv_conv_proj->data, L.wv_conv_proj->row_bytes(), E, 0, C * Hkv, nullptr, q8_v, nullptr, v_dyn_.data());
                }

                if (draft_mode && selfspec_lora_.loaded()) {
                    selfspec_lora_.add_qkv_rel_deltas(ip, q8_q, q8_k, q8_v,
                                                      q_buf_.data(), k_buf_.data(), v_buf_.data(), rel_buf_.data(), *pool_);
                }
                auto tc = now();
                if (!draft_mode) prof_.attn_proj_ms += ms(tb, tc);
            }
            auto tc = now();

            // Short convolutions for K and V
            apply_shortconv(k_buf_.data(), L.attn_k_conv, is_swa ? nullptr : k_dyn_.data(), ck[il].data(), n_kv_dim, Hkv);
            apply_shortconv(v_buf_.data(), L.attn_v_conv, is_swa ? nullptr : v_dyn_.data(), cv[il].data(), n_kv_dim, Hkv);

            for (int h = 0; h < H; ++h) {
                clip_vec(q_buf_.data() + h * D, L.attn_q_clip + h * D, D, cfg_.qk_clip);
                clip_vec(rel_buf_.data() + h * cfg_.n_rel, L.attn_rel_clip + h * cfg_.n_rel, cfg_.n_rel, cfg_.rel_clip);
                if (!is_swa) {
                    for (int i = 0; i < D; ++i) q_buf_[h * D + i] *= tau;
                    for (int i = 0; i < cfg_.n_rel; ++i) rel_buf_[h * cfg_.n_rel + i] *= tau;
                }
            }
            for (int h = 0; h < Hkv; ++h) {
                clip_vec(k_buf_.data() + h * D, nullptr, D, cfg_.qk_clip);
                rms_norm(v_buf_.data() + h * D, v_buf_.data() + h * D, nullptr, D, cfg_.rms_eps);
            }

            // Store K, V into lazy-paged Head-Major KV cache or MFlashKvStore (global layers) + BinKV!
            const bool layer_mflash = (use_mflash_kv_ && !draft_mode && !is_swa);
            const int mf_kvi = layer_mflash ? full_kv_idx_[static_cast<size_t>(il)] : -1;
            const int cap = cur_kv.cap(il);
            auto & cur_binkv = draft_mode ? draft_binkv_ : binkv_;
            const bool has_binkv = (!is_swa && il < static_cast<int>(cur_binkv.size()) && cur_binkv[il].enabled());
            if (layer_mflash) {
                const int32_t mf_slot = kv_mflash_.prepare_write_token(mf_kvi, cur_pos);
                for (int h = 0; h < Hkv; ++h) {
                    kv_mflash_.write_kv_in_slot(mf_kvi, mf_slot, cur_pos, h, k_buf_.data() + h * D, v_buf_.data() + h * D);
                    if (has_binkv) cur_binkv[il].encode_and_store(cur_pos, h, k_buf_.data() + h * D);
                }
            } else {
                const int slot = cur_pos % cap;
                cur_kv.ensure_slot(il, slot);
                for (int h = 0; h < Hkv; ++h) {
                    cur_kv.write_kv(il, slot, h, k_buf_.data() + h * D, v_buf_.data() + h * D);
                    if (has_binkv) cur_binkv[il].encode_and_store(cur_pos, h, k_buf_.data() + h * D);
                }
            }

            // FlashAttention Turbo v9:
            //   - Head-Major contiguous pages (Q8_0 hot + optional Q4_0 cold spill) OR MFlashKvStore 4K-aligned blocks
            //   - ARM64 SDOT (vdotq_s32) Q8_0 Q x KV GQA-3x (~4-5x faster than F32!) + Far/Near + Softmax V-Skip
            //   - Optional Quest 128-token exact min/max bounding-box sparse retrieval (--attn-quest)
            //   - Balanced 6-core FlashDecoding Split-K (24 tasks = 4/core)!
            const int p_start = is_swa ? std::max(0, cur_pos - cfg_.n_swa + 1) : 0;
            const int p_end   = cur_pos + 1;
            const int p_len   = p_end - p_start;
            const int extent  = is_swa ? cfg_.n_swa : cfg_.n_rel_extent;
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

            // Pre-quantize all H query heads to Q8_0 once (~1.2 us) with inv_sqrt_d baked into scales!
            alignas(64) BlockQ8_0 q_q8_heads[32][4];
            alignas(64) float q_dq_heads[32][4];
            if (D == 128 && H <= 32) {
                for (int h = 0; h < H; ++h) {
                    quantize_q8_0(q_buf_.data() + h * D, q_q8_heads[h], 128);
                    for (int b = 0; b < 4; ++b) {
                        q_dq_heads[h][b] = fp16_to_fp32(q_q8_heads[h][b].d) * inv_sqrt_d;
                    }
                }
            }

            if (layer_mflash) {
                run_attn_step_mflash(il, mf_kvi, L, cur_pos, has_binkv, q_q8_heads, q_dq_heads);
            } else {

            auto scan_hkv_range = [&](int hkv, int p_lo, int p_hi,
                                      float m[3], float sum_e[3], float acc[3][128]) {
                const BlockQ8_0 * qq0 = q_q8_heads[hkv * 3 + 0];
                const BlockQ8_0 * qq1 = q_q8_heads[hkv * 3 + 1];
                const BlockQ8_0 * qq2 = q_q8_heads[hkv * 3 + 2];
                const float * dq0 = q_dq_heads[hkv * 3 + 0];
                const float * dq1 = q_dq_heads[hkv * 3 + 1];
                const float * dq2 = q_dq_heads[hkv * 3 + 2];
                const float * rh0 = rel_buf_.data() + (hkv * 3 + 0) * cfg_.n_rel;
                const float * rh1 = rel_buf_.data() + (hkv * 3 + 1) * cfg_.n_rel;
                const float * rh2 = rel_buf_.data() + (hkv * 3 + 2) * cfg_.n_rel;
                const int near_start = cur_pos - extent + 1;

                int p = p_lo;
                while (p < p_hi) {
                    const int s = p % cap;
                    const int pg = s >> PagedKvStore::kPageShift;
                    const int off = s & PagedKvStore::kPageMask;
                    int chunk = std::min({p_hi - p, PagedKvStore::kPageSize - off, cap - s});
                    const bool is_far = (p + chunk <= near_start);
                    if (!is_far && p < near_start) {
                        chunk = near_start - p;
                    }
                    const bool span_far = (p + chunk <= near_start);
                    const bool is_q4 = cur_kv.is_page_q4(il, pg);

                    if (is_q4) {
                        const BlockQ4_0 * kp = cur_kv.k_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        const BlockQ4_0 * vp = cur_kv.v_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                            if (t + 4 < chunk) prefetch_strm(kp + 16);
                            float s0, s1, s2;
                            dot_q4_0_q8_0_4blk_3q(kp, qq0, qq1, qq2, dq0, dq1, dq2, s0, s1, s2);
                            if (!span_far) {
                                const int dist = cur_pos - (p + t);
                                const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
#if defined(__aarch64__)
                                if (cfg_.n_rel == 16) add_rel_bias_16_3q(rb, rh0, rh1, rh2, s0, s1, s2);
                                else
#endif
                                {
                                    s0 += dot_f32_1r(cfg_.n_rel, rh0, rb);
                                    s1 += dot_f32_1r(cfg_.n_rel, rh1, rb);
                                    s2 += dot_f32_1r(cfg_.n_rel, rh2, rb);
                                }
                            }
                            if ((s0 <= m[0] - kGqaDecodeCutoff) & (s1 <= m[1] - kGqaDecodeCutoff) & (s2 <= m[2] - kGqaDecodeCutoff)) continue;
                            float w[3] = {0.0f, 0.0f, 0.0f};
                            const float sc[3] = {s0, s1, s2};
                            for (int g = 0; g < 3; ++g) {
                                if (sc[g] > m[g]) {
                                    const float rescale = fast_exp_neg(m[g] - sc[g]);
                                    sum_e[g] = sum_e[g] * rescale + 1.0f;
                                    if (rescale != 1.0f) {
                                        for (int i = 0; i < D; ++i) acc[g][i] *= rescale;
                                    }
                                    m[g] = sc[g];
                                    w[g] = 1.0f;
                                } else if (sc[g] > m[g] - kGqaDecodeCutoff) {
                                    const float wg = fast_exp_neg(sc[g] - m[g]);
                                    sum_e[g] += wg;
                                    w[g] = wg;
                                }
                            }
                            accum_q4_0_v_3q(acc[0], acc[1], acc[2], vp, w[0], w[1], w[2]);
                        }
                    } else if (span_far) {
                        const BlockQ8_0 * kp = cur_kv.k_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        const BlockQ8_0 * vp = cur_kv.v_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                            if (t + 4 < chunk) prefetch_strm(kp + 16);
                            float s0, s1, s2;
                            dot_q8_0_q8_0_4blk_3q(kp, qq0, qq1, qq2, dq0, dq1, dq2, s0, s1, s2);
                            if ((s0 <= m[0] - kGqaDecodeCutoff) & (s1 <= m[1] - kGqaDecodeCutoff) & (s2 <= m[2] - kGqaDecodeCutoff)) continue;
                            float w[3] = {0.0f, 0.0f, 0.0f};
                            const float sc[3] = {s0, s1, s2};
                            for (int g = 0; g < 3; ++g) {
                                if (sc[g] > m[g]) {
                                    const float rescale = fast_exp_neg(m[g] - sc[g]);
                                    sum_e[g] = sum_e[g] * rescale + 1.0f;
                                    if (rescale != 1.0f) {
                                        for (int i = 0; i < D; ++i) acc[g][i] *= rescale;
                                    }
                                    m[g] = sc[g];
                                    w[g] = 1.0f;
                                } else if (sc[g] > m[g] - kGqaDecodeCutoff) {
                                    const float wg = fast_exp_neg(sc[g] - m[g]);
                                    sum_e[g] += wg;
                                    w[g] = wg;
                                }
                            }
                            accum_q8_0_v_3q(acc[0], acc[1], acc[2], vp, w[0], w[1], w[2]);
                        }
                    } else {
                        const BlockQ8_0 * kp = cur_kv.k_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        const BlockQ8_0 * vp = cur_kv.v_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                            if (t + 4 < chunk) prefetch_strm(kp + 16);
                            float s0, s1, s2;
                            dot_q8_0_q8_0_4blk_3q(kp, qq0, qq1, qq2, dq0, dq1, dq2, s0, s1, s2);
                            const int dist = cur_pos - (p + t);
                            const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
#if defined(__aarch64__)
                            if (cfg_.n_rel == 16) add_rel_bias_16_3q(rb, rh0, rh1, rh2, s0, s1, s2);
                            else
#endif
                            {
                                s0 += dot_f32_1r(cfg_.n_rel, rh0, rb);
                                s1 += dot_f32_1r(cfg_.n_rel, rh1, rb);
                                s2 += dot_f32_1r(cfg_.n_rel, rh2, rb);
                            }
                            if ((s0 <= m[0] - kGqaDecodeCutoff) & (s1 <= m[1] - kGqaDecodeCutoff) & (s2 <= m[2] - kGqaDecodeCutoff)) continue;
                            float w[3] = {0.0f, 0.0f, 0.0f};
                            const float sc[3] = {s0, s1, s2};
                            for (int g = 0; g < 3; ++g) {
                                if (sc[g] > m[g]) {
                                    const float rescale = fast_exp_neg(m[g] - sc[g]);
                                    sum_e[g] = sum_e[g] * rescale + 1.0f;
                                    if (rescale != 1.0f) {
                                        for (int i = 0; i < D; ++i) acc[g][i] *= rescale;
                                    }
                                    m[g] = sc[g];
                                    w[g] = 1.0f;
                                } else if (sc[g] > m[g] - kGqaDecodeCutoff) {
                                    const float wg = fast_exp_neg(sc[g] - m[g]);
                                    sum_e[g] += wg;
                                    w[g] = wg;
                                }
                            }
                            accum_q8_0_v_3q(acc[0], acc[1], acc[2], vp, w[0], w[1], w[2]);
                        }
                    }
                    p += chunk;
                }
            };

            const bool fast_gqa3 = (G == 3 && D == 128 && H <= 32);
            const bool use_binkv = (has_binkv && opts_.kv_sparse_k > 0 &&
                                    p_len > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k);
            const bool use_quest = (!use_binkv && fast_gqa3 && !is_swa && opts_.attn_quest_budget > 0 && p_len > opts_.attn_quest_budget &&
                                    cur_kv.quest_landmarks(il, 0) != nullptr);

            if (!fast_gqa3) {
                // Exact generic Q8_0 online-softmax causal attention for arbitrary G >= 1, D % 32 == 0, or H > 32
                const int bph = D / 32;
                pool_->parallel_steal(H, 1, [&](int h0, int h1) {
                    std::vector<float> acc(static_cast<size_t>(D));
                    static thread_local std::vector<int> tl_sel;
                    for (int h = h0; h < h1; ++h) {
                        const int hkv = h / G;
                        const float * qh = q_buf_.data() + static_cast<size_t>(h) * D;
                        const float * rh = rel_buf_.data() + static_cast<size_t>(h) * cfg_.n_rel;
                        float m = sink_buf_[h];
                        float sum_e = 1.0f;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        auto attend_p = [&](int p) {
                            const int s = p % cap;
                            const BlockQ8_0 * kp = cur_kv.k_ptr(il, s, hkv);
                            const BlockQ8_0 * vp = cur_kv.v_ptr(il, s, hkv);
                            float sc = dot_q8_0_f32_1r(D, kp, qh) * inv_sqrt_d;
                            const int dist = cur_pos - p;
                            if (dist < extent) {
                                sc += dot_f32_1r(cfg_.n_rel, rh, L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel);
                            }
                            float w = 0.0f;
                            if (sc > m) {
                                const float rescale = fast_exp_neg(m - sc);
                                sum_e = sum_e * rescale + 1.0f;
                                for (int i = 0; i < D; ++i) acc[static_cast<size_t>(i)] *= rescale;
                                m = sc;
                                w = 1.0f;
                            } else if (sc > m - 14.0f) {
                                w = fast_exp_neg(sc - m);
                                sum_e += w;
                            }
                            if (w > 0.0f) {
                                for (int b = 0; b < bph; ++b) {
                                    const float dv = fp16_to_fp32(vp[b].d) * w;
                                    const int8_t * qs = vp[b].qs;
                                    float * dst = acc.data() + static_cast<size_t>(b) * 32;
                                    for (int i = 0; i < 32; ++i) dst[i] += dv * static_cast<float>(qs[i]);
                                }
                            }
                        };
                        if (use_binkv) {
                            BinKvQueryQ8 q_bk;
                            binkv_encode_query_q8(qh, D, q_bk, opts_.kv_binkv_q4);
                            const auto & bk = cur_binkv[il];
                            if (binkv_select_topk_tokens(bk.head_bits(hkv), bk.head_meta(hkv), q_bk,
                                                         bk.n_words, p_end, opts_.kv_sparse_k, tl_sel)) {
                                for (int p : tl_sel) attend_p(p);
                            } else {
                                for (int p = p_start; p < p_end; ++p) attend_p(p);
                            }
                        } else {
                            for (int p = p_start; p < p_end; ++p) attend_p(p);
                        }
                        const float inv_s = 1.0f / sum_e;
                        float * out_h = attn_out_.data() + static_cast<size_t>(h) * D;
                        const float * gate_h = gate_buf_.data() + static_cast<size_t>(h) * D;
                        for (int i = 0; i < D; ++i) {
                            out_h[i] = (acc[static_cast<size_t>(i)] * inv_s) * fast_sigmoidf(gate_h[i]);
                        }
                    }
                });
            } else if (use_binkv) {
                // TARKH-BinKV v2 (Q8 x K1) exact token-level sparse attention (Sink 32 + Top-K + Local 256)
                const auto & bk = cur_binkv[il];
                pool_->parallel_steal(Hkv, 1, [&](int k0, int k1) {
                    static thread_local std::vector<int> tl_sel;
                    alignas(64) float acc[3][128];
                    for (int hkv = k0; hkv < k1; ++hkv) {
                        BinKvQueryQ8 q_bk[3];
                        const int nw = bk.n_words;
                        for (int g = 0; g < 3; ++g) {
                            binkv_encode_query_q8(q_buf_.data() + static_cast<size_t>(hkv * 3 + g) * D, D, q_bk[g], opts_.kv_binkv_q4);
                        }
                        float m[3] = {sink_buf_[hkv * 3 + 0], sink_buf_[hkv * 3 + 1], sink_buf_[hkv * 3 + 2]};
                        float sum_e[3] = {1.0f, 1.0f, 1.0f};
                        std::memset(acc, 0, sizeof(acc));
                        if (binkv_select_topk_tokens_group(bk.head_bits(hkv), bk.head_meta(hkv), q_bk,
                                                           3, D, nw, p_end, opts_.kv_sparse_k, tl_sel)) {
                            size_t si = 0;
                            const size_t sn = tl_sel.size();
                            while (si < sn) {
                                const int lo = tl_sel[si];
                                int hi = lo + 1;
                                while (si + 1 < sn && tl_sel[si + 1] == hi) { ++si; ++hi; }
                                scan_hkv_range(hkv, lo, hi, m, sum_e, acc);
                                ++si;
                            }
                        } else {
                            scan_hkv_range(hkv, p_start, p_end, m, sum_e, acc);
                        }
                        for (int g = 0; g < 3; ++g) {
                            const int h = hkv * 3 + g;
                            const float inv_s = 1.0f / std::max(1e-30f, sum_e[g]);
                            float * out_h = attn_out_.data() + static_cast<size_t>(h) * D;
                            const float * gate_h = gate_buf_.data() + static_cast<size_t>(h) * D;
                            for (int i = 0; i < D; ++i) {
                                out_h[i] = (acc[g][i] * inv_s) * fast_sigmoidf(gate_h[i]);
                            }
                        }
                    }
                });
            } else if (use_quest) {
                // QUEST 128-token Exact Min/Max Bounding-Box Sparse Attention with 3-way Split-K (24 tasks = 4/core on 6 cores!):
                // Keeps Sink block 0 + Local window (last 1024..2048 tokens) + Top-K highest exact upper-bound historical blocks!
                const int kQSz = PagedKvStore::kQuestSize; // 128
                const int local_tokens = std::min(2048, std::max(1024, opts_.attn_quest_budget / 2));
                const int local_start = std::max(kQSz, (p_end - local_tokens) & ~(kQSz - 1));
                const int n_hist_blks = (local_start > kQSz) ? ((local_start - kQSz) / kQSz) : 0;
                const int top_k_blks = std::max(4, (opts_.attn_quest_budget - local_tokens - kQSz) / kQSz);

                // Pre-select contiguous [p_lo, p_hi) spans per KV head (tiny O(N) work in ~0.35ms!)
                struct Span { int lo, hi; };
                std::vector<std::vector<Span>> head_spans(static_cast<size_t>(Hkv));
                pool_->parallel_steal(Hkv, 1, [&](int k0, int k1) {
                    std::vector<std::pair<float, int>> scored;
                    std::vector<int> sel_blks;
                    for (int hkv = k0; hkv < k1; ++hkv) {
                        auto & sp = head_spans[static_cast<size_t>(hkv)];
                        sp.reserve(32);
                        sp.push_back({0, std::min(kQSz, p_end)});
                        if (n_hist_blks > 0) {
                            const QuestLandmark * lms = cur_kv.quest_landmarks(il, hkv);
                            const float * qf0 = q_buf_.data() + (hkv * 3 + 0) * D;
                            const float * qf1 = q_buf_.data() + (hkv * 3 + 1) * D;
                            const float * qf2 = q_buf_.data() + (hkv * 3 + 2) * D;
                            QuestQueryPre3 qp;
                            prepare_quest_query_3q(qf0, qf1, qf2, qp);
                            scored.resize(static_cast<size_t>(n_hist_blks));
                            for (int i = 0; i < n_hist_blks; ++i) {
                                const int blk = 1 + i;
                                scored[static_cast<size_t>(i)] = { quest_block_ub_3q_sdot(lms[blk], qp), blk };
                            }
                            const int keep = std::min(n_hist_blks, top_k_blks);
                            if (keep < n_hist_blks) {
                                std::nth_element(scored.begin(), scored.begin() + keep, scored.end(),
                                                 [](const auto & a, const auto & b) { return a.first > b.first; });
                            }
                            sel_blks.resize(static_cast<size_t>(keep));
                            for (int i = 0; i < keep; ++i) sel_blks[static_cast<size_t>(i)] = scored[static_cast<size_t>(i)].second;
                            std::sort(sel_blks.begin(), sel_blks.end());
                            for (int i = 0; i < keep; ++i) {
                                const int b = sel_blks[static_cast<size_t>(i)];
                                sp.push_back({b * kQSz, std::min((b + 1) * kQSz, local_start)});
                            }
                        }
                        // Split local window into 128-token spans so 3-way split distributes tokens evenly!
                        for (int p = local_start; p < p_end; p += kQSz) {
                            sp.push_back({p, std::min(p + kQSz, p_end)});
                        }
                    }
                });

                // 3-way Split-K per KV head -> 8 x 3 = 24 balanced tasks across 6 cores (ZERO idle cores!)
                constexpr int kQSplits = 3;
                struct PartialGqa {
                    float m[3];
                    float sum_e[3];
                    alignas(64) float acc[3][128];
                };
                std::vector<PartialGqa> partials(static_cast<size_t>(Hkv * kQSplits));

                pool_->parallel_steal(Hkv * kQSplits, 1, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const int hkv = t / kQSplits;
                        const int sp_id = t % kQSplits;
                        const auto & spans = head_spans[static_cast<size_t>(hkv)];
                        const int n_sp = static_cast<int>(spans.size());
                        const int i0 = (sp_id * n_sp) / kQSplits;
                        const int i1 = ((sp_id + 1) * n_sp) / kQSplits;
                        auto & pt = partials[static_cast<size_t>(t)];
                        if (sp_id == 0) {
                            pt.m[0] = sink_buf_[hkv * 3 + 0];
                            pt.m[1] = sink_buf_[hkv * 3 + 1];
                            pt.m[2] = sink_buf_[hkv * 3 + 2];
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 1.0f;
                        } else {
                            pt.m[0] = pt.m[1] = pt.m[2] = -1e30f;
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 0.0f;
                        }
                        std::memset(pt.acc, 0, sizeof(pt.acc));
                        int i = i0;
                        while (i < i1) {
                            int lo = spans[static_cast<size_t>(i)].lo;
                            int hi = spans[static_cast<size_t>(i)].hi;
                            while (i + 1 < i1 && spans[static_cast<size_t>(i + 1)].lo == hi) {
                                ++i; hi = spans[static_cast<size_t>(i)].hi;
                            }
                            scan_hkv_range(hkv, lo, hi, pt.m, pt.sum_e, pt.acc);
                            ++i;
                        }
                    }
                });

                for (int hkv = 0; hkv < Hkv; ++hkv) {
                    for (int g = 0; g < 3; ++g) {
                        float max_m = -1e30f;
                        for (int sp = 0; sp < kQSplits; ++sp) {
                            max_m = std::max(max_m, partials[static_cast<size_t>(hkv * kQSplits + sp)].m[g]);
                        }
                        alignas(64) float out_acc[128] = {};
                        float total_e = 0.0f;
                        for (int sp = 0; sp < kQSplits; ++sp) {
                            const auto & pt = partials[static_cast<size_t>(hkv * kQSplits + sp)];
                            if (pt.sum_e[g] <= 0.0f) continue;
                            const float w = fast_exp_neg(pt.m[g] - max_m);
                            total_e += pt.sum_e[g] * w;
                            for (int i = 0; i < D; ++i) out_acc[i] += pt.acc[g][i] * w;
                        }
                        const int h = hkv * 3 + g;
                        const float inv_s = 1.0f / std::max(1e-30f, total_e);
                        float * out_h = attn_out_.data() + h * D;
                        const float * gate_h = gate_buf_.data() + h * D;
                        for (int i = 0; i < D; ++i) {
                            out_h[i] = (out_acc[i] * inv_s) * fast_sigmoidf(gate_h[i]);
                        }
                    }
                }
            } else if (p_len < kGqaSplitThreshold) {
                // Very short context (< 512 tokens): 1-pass fused GQA-3x across 8 KV heads
                pool_->parallel_steal(Hkv, 1, [&](int k0, int k1) {
                    alignas(64) float acc[3][128];
                    for (int hkv = k0; hkv < k1; ++hkv) {
                        float m[3] = { sink_buf_[hkv * 3 + 0], sink_buf_[hkv * 3 + 1], sink_buf_[hkv * 3 + 2] };
                        float sum_e[3] = { 1.0f, 1.0f, 1.0f };
                        std::memset(acc, 0, sizeof(acc));
                        scan_hkv_range(hkv, p_start, p_end, m, sum_e, acc);
                        for (int g = 0; g < 3; ++g) {
                            const int h = hkv * 3 + g;
                            const float inv_s = 1.0f / sum_e[g];
                            float * out_h = attn_out_.data() + h * D;
                            const float * gate_h = gate_buf_.data() + h * D;
                            for (int i = 0; i < D; ++i) {
                                out_h[i] = (acc[g][i] * inv_s) * fast_sigmoidf(gate_h[i]);
                            }
                        }
                    }
                });
            } else {
                // Balanced FlashDecoding Split-K for SWA (512..1024 -> 3 splits = 24 tasks = 4/core on 6 cores!) & Full-Attn!
                constexpr int kMaxSplits = 9;
                const int n_splits = (p_len <= 2048) ? 3 : std::min(kMaxSplits, std::max(3, (p_len + 1023) / 1024));
                const int chunk_sz = (p_len <= 2048)
                    ? ((p_len + n_splits - 1) / n_splits)
                    : (((p_len + n_splits - 1) / n_splits + 511) & ~511);
                const int actual_splits = (p_len + chunk_sz - 1) / chunk_sz;
                struct PartialGqa {
                    float m[3];
                    float sum_e[3];
                    alignas(64) float acc[3][128];
                };
                std::vector<PartialGqa> partials(static_cast<size_t>(Hkv * actual_splits));

                pool_->parallel_steal(Hkv * actual_splits, 1, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const int hkv = t / actual_splits;
                        const int sp  = t % actual_splits;
                        const int p_lo = p_start + sp * chunk_sz;
                        const int p_hi = std::min(p_end, p_lo + chunk_sz);
                        auto & pt = partials[static_cast<size_t>(t)];
                        if (sp == 0) {
                            pt.m[0] = sink_buf_[hkv * 3 + 0];
                            pt.m[1] = sink_buf_[hkv * 3 + 1];
                            pt.m[2] = sink_buf_[hkv * 3 + 2];
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 1.0f;
                        } else {
                            pt.m[0] = pt.m[1] = pt.m[2] = -1e30f;
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 0.0f;
                        }
                        std::memset(pt.acc, 0, sizeof(pt.acc));
                        if (p_lo < p_hi) {
                            scan_hkv_range(hkv, p_lo, p_hi, pt.m, pt.sum_e, pt.acc);
                        }
                    }
                });

                // Exact online-softmax reduction across splits (< 0.02 ms)
                for (int hkv = 0; hkv < Hkv; ++hkv) {
                    for (int g = 0; g < 3; ++g) {
                        float max_m = -1e30f;
                        for (int sp = 0; sp < actual_splits; ++sp) {
                            max_m = std::max(max_m, partials[static_cast<size_t>(hkv * actual_splits + sp)].m[g]);
                        }
                        alignas(64) float out_acc[128] = {};
                        float total_e = 0.0f;
                        for (int sp = 0; sp < actual_splits; ++sp) {
                            const auto & pt = partials[static_cast<size_t>(hkv * actual_splits + sp)];
                            if (pt.sum_e[g] <= 0.0f) continue;
                            const float w = fast_exp_neg(pt.m[g] - max_m);
                            total_e += pt.sum_e[g] * w;
                            for (int i = 0; i < D; ++i) out_acc[i] += pt.acc[g][i] * w;
                        }
                        const int h = hkv * 3 + g;
                        const float inv_s = 1.0f / std::max(1e-30f, total_e);
                        float * out_h = attn_out_.data() + h * D;
                        const float * gate_h = gate_buf_.data() + h * D;
                        for (int i = 0; i < D; ++i) {
                            out_h[i] = (out_acc[i] * inv_s) * fast_sigmoidf(gate_h[i]);
                        }
                    }
                }
            }
            } // !layer_mflash

            auto td = now();
            prof_.attn_core_ms += ms(tc, td);

            // Output projection wo (3072 -> 2304)
            if (tarkh_mode_) {
                L.f_wo.matvec_f32(attn_out_.data(), cur_.data(), pool_);
                if (draft_mode && selfspec_lora_.loaded()) {
                    quantize_q8_0(attn_out_.data(), wo_q8_.data(), n_q_dim);
                    selfspec_lora_.add_delta(ip, SelfSpecLora::O, wo_q8_.data(), cur_.data(), pool_);
                }
            } else {
                quantize_q8_0(attn_out_.data(), wo_q8_.data(), n_q_dim);
                PreQ8_0_32 pre32_o[128];
                PreQ8_0_64 pre64_o[64];
                const bool wo_q2 = (L.wo->type == TensorType::Q2_0);
                if (wo_q2) prepare_q8_0_64(wo_q8_.data(), pre64_o, n_q_dim);
                else if (L.po.valid()) prepare_q8_0_32(wo_q8_.data(), pre32_o, n_q_dim);
                pool_->parallel_steal(E, 128, [&](int r0, int r1) {
                    if (L.po.valid() && L.po_is_q2) matvec_packed_q2_0_pre(L.po, r0, r1, pre64_o, cur_.data());
                    else if (L.po.valid()) matvec_packed_q4_0_pre(L.po, r0, r1, pre32_o, cur_.data());
                    else if (wo_q2) matvec_q2_0_pre(L.wo->data, L.wo->row_bytes(), n_q_dim, r0, r1, pre64_o, cur_.data());
                    else matvec_rows(L.wo->type, L.wo->data, L.wo->row_bytes(), n_q_dim, r0, r1, nullptr, wo_q8_.data(), nullptr, cur_.data());
                });
                if (draft_mode && selfspec_lora_.loaded()) {
                    selfspec_lora_.add_delta(ip, SelfSpecLora::O, wo_q8_.data(), cur_.data(), pool_);
                }
            }
            auto te = now();
            if (!draft_mode) prof_.attn_proj_ms += ms(td, te);

            apply_shortconv(cur_.data(), L.attn_post_conv, nullptr, ca[il].data(), E, 1);

            if (ip % cfg_.attn_res_block_size == 0) {
                blocks_[n_blocks++] = inp_sa_;
            } else {
                add_f32(cur_.data(), inp_sa_.data(), E);
            }
            ffn_inp_ = cur_;

            // MoE BLOCK
            {
                const float * ptrs[32];
                for (int b = 0; b < n_blocks; ++b) ptrs[b] = blocks_[b].data();
                ptrs[n_blocks] = cur_.data();
                mix_multi_ptrs(ptrs, n_blocks + 1, L.ffn_res_query, 1, msg_tmp_);
                std::memcpy(cur_.data(), msg_tmp_[0].data(), static_cast<size_t>(E) * sizeof(float));
            }

            if (has_msg) {
                auto tc0 = now();
                if (tarkh_mode_) apply_control_mlp_tarkh(cur_.data(), msg_[3].data(), L);
                else            apply_control_mlp(cur_.data(), msg_[3].data(), L);
                prof_.ctrl_ms += ms(tc0, now());
            }
            rms_norm(cur_.data(), cur_.data(), L.ffn_norm, E, cfg_.rms_eps);

            // Router matvec (2304 -> 128)
            auto tr0 = now();
            bool router_q8 = false;
            if (tarkh_mode_) {
                L.f_router.matvec_f32(cur_.data(), router_logits_.data(), pool_);
            } else {
                router_q8 = (L.ffn_gate_inp->type != TensorType::F32);
                if (router_q8) quantize_q8_0(cur_.data(), x_q8_[0].data(), E);
                pool_->parallel_steal(cfg_.n_expert, 8, [&](int r0, int r1) {
                    matvec_rows(L.ffn_gate_inp->type, L.ffn_gate_inp->data, L.ffn_gate_inp->row_bytes(),
                                E, r0, r1, cur_.data(), x_q8_[0].data(), nullptr, router_logits_.data());
                });
            }
            prof_.router_ms += ms(tr0, now());

            int top_ids[16];
            float top_w[16];
            float top_sel[16];
            float r_probs[512], r_scores[512];
            const int n_exp = cfg_.n_expert;
            for (int e = 0; e < n_exp; ++e) {
                const float p = 1.0f / (1.0f + std::exp(-router_logits_[e]));
                r_probs[e] = p;
                r_scores[e] = p + (L.exp_probs_b ? L.exp_probs_b[e] : 0.0f);
            }
            const float hb = (opts_.moe_hot_bias > 0.0f && opts_.expert_cache_mib > 0) ? opts_.moe_hot_bias : 0.0f;
            select_topk_pinned_unbiased_scores(
                r_scores, r_probs, n_exp, K, hb, opts_.moe_hot_pin,
                [&](int) { return false; }, // Inkling2 uses mmap/RAM; keeps exact unbiased top-K parity when no slab LRU
                top_ids, top_w, false);
            for (int k = 0; k < K; ++k) top_sel[k] = r_scores[top_ids[k]];
            // Dynamic confidence-based / ACE Top-P MoE expert skipping:
            int K_eff = K;
            if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && K > 1) {
                const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
                int ord[16];
                float wsum_all = 0.0f;
                for (int k = 0; k < K; ++k) { ord[k] = k; wsum_all += top_w[k]; }
                std::sort(ord, ord + K, [&](int a, int b) { return top_w[a] > top_w[b]; });
                int tmp_ids[16]; float tmp_w[16]; float tmp_sel[16];
                float cum = 0.0f;
                int kept = 0;
                const float target = opts_.moe_top_p * wsum_all;
                for (int k = 0; k < K; ++k) {
                    const int oi = ord[k];
                    tmp_ids[k] = top_ids[oi];
                    tmp_w[k]   = top_w[oi];
                    tmp_sel[k] = top_sel[oi];
                    if (kept < k_min || cum < target) {
                        cum += tmp_w[k];
                        ++kept;
                    }
                }
                for (int k = 0; k < kept; ++k) {
                    top_ids[k] = tmp_ids[k];
                    top_w[k]   = tmp_w[k];
                    top_sel[k] = tmp_sel[k];
                }
                K_eff = kept;
            } else if (opts_.moe_drop_thresh > 0.0f) {
                const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
                float max_p = 0.0f;
                for (int k = 0; k < K; ++k) max_p = std::max(max_p, top_w[k]);
                const float cutoff = opts_.moe_drop_thresh * max_p;
                int kept = k_min;
                for (int k = k_min; k < K; ++k) {
                    if (top_w[k] >= cutoff) {
                        if (k != kept) {
                            top_ids[kept] = top_ids[k];
                            top_w[kept]   = top_w[k];
                            top_sel[kept] = top_sel[k];
                        }
                        ++kept;
                    }
                }
                K_eff = kept;
            }
            // Record Loop-0 selected experts for free ~66% cross-loop prefetch in Loop 1 & Loop 2!
            if (n_loop_core > 0 && ip >= cfg_.loop_core_start && ip < cfg_.loop_core_end) {
                const int pass = (il - cfg_.loop_core_start) / n_loop_core;
                const int cidx = ip - cfg_.loop_core_start;
                if (pass == 0 && cidx >= 0 && cidx < 16) {
                    loop0_k[cidx] = K_eff;
                    for (int k = 0; k < K_eff; ++k) loop0_ids[cidx][k] = top_ids[k];
                }
            }
            prof_.experts_total += K;
            prof_.experts_used  += K_eff;
            float wsum = 0.0f;
            for (int k = 0; k < K_eff; ++k) wsum += top_w[k];
            const float w_norm = cfg_.expert_weights_scale / (wsum + 1e-20f);
            for (int k = 0; k < K_eff; ++k) top_w[k] *= w_norm;

            const float inv_beta = 1.0f / cfg_.situ_beta;
            const float inv_lb   = cfg_.situ_linear_beta > 0.0f ? (1.0f / cfg_.situ_linear_beta) : 0.0f;

            if (tarkh_mode_) {
                auto tf = now();
                prof_.other_ms += ms(te, tf);
                auto tmoe0 = now();

                // Pre-quantize shared QuantInputA8 ONCE across active routed experts' gate_up!
                int n_a8_u = 0;
                int a8_rot[16];
                const uint32_t * a8_sig[16];
                const void * a8_perm[16];
                int exp_a8_idx[32];
                if (static_cast<int>(b_tarkh_xq_moe_.size()) < std::max(16, K_eff)) b_tarkh_xq_moe_.resize(static_cast<size_t>(std::max(16, K_eff)));
                if (static_cast<int>(b_tarkh_moe_gu_.size()) < K_eff) b_tarkh_moe_gu_.resize(static_cast<size_t>(K_eff), std::vector<float>(static_cast<size_t>(2) * F));
                if (static_cast<int>(b_tarkh_moe_act_.size()) < K_eff) b_tarkh_moe_act_.resize(static_cast<size_t>(K_eff), std::vector<float>(static_cast<size_t>(F)));
                if (static_cast<int>(b_tarkh_exp_xqs_.size()) < K_eff) b_tarkh_exp_xqs_.resize(static_cast<size_t>(K_eff));
                for (int k = 0; k < K_eff; ++k) {
                    const auto & gu = L.f_exp_gate_up[static_cast<size_t>(top_ids[k])];
                    exp_a8_idx[k] = -1;
                    if (!gu.uses_a8()) continue;
                    const bool need_2d = gu.needs_tvq2d();
                    const bool need_hbcq = gu.needs_hbcq();
                    int found = -1;
                    for (int s = 0; s < n_a8_u; ++s) {
                        if (a8_rot[s] == gu.rot_in && a8_sig[s] == gu.sign_in_bits && a8_perm[s] == gu.perm_in_ptr) {
                            found = s;
                            if (need_2d) qc::tarkh::ensure_tvq2d(b_tarkh_xq_moe_[static_cast<size_t>(found)]);
                            if (need_hbcq) qc::tarkh::ensure_hbcq_lut(b_tarkh_xq_moe_[static_cast<size_t>(found)]);
                            break;
                        }
                    }
                    if (found < 0 && n_a8_u < 16) {
                        found = n_a8_u++;
                        a8_rot[found] = gu.rot_in;
                        a8_sig[found] = gu.sign_in_bits;
                        a8_perm[found] = gu.perm_in_ptr;
                        qc::tarkh::quantize_a8_tvq(cur_.data(), gu.K, gu.rot_in, gu.sign_in_bits,
                                                  gu.perm_in_ptr, gu.perm_in_is_u16, need_2d,
                                                  b_tarkh_xq_moe_[static_cast<size_t>(found)], need_hbcq);
                    }
                    exp_a8_idx[k] = found;
                }

                const bool qpool_active = quanta_pool_.active();
                if (qpool_active && K_eff > 0) {
                    quanta_pool_.plan_layer(ip, top_ids, nullptr, K_eff, /*is_prefill=*/false, qpool_plan_);
                }

                // Single Expert-Parallel dispatch (16x fewer barriers + 0 heap allocs per token!)
                std::atomic<int> qpool_io_err{0};
                auto run_one_exp = [&](int k) {
                    const int exp_id = top_ids[k];
                    inkling2_tarkh_detail::TarkhLinear qpool_gu_copy, qpool_dn_copy;
                    if (qpool_active) {
                        int err = 0;
                        const uint8_t * sbase = quanta_pool_.acquire_expert_bytes_noexcept(ip, qpool_plan_.items[static_cast<size_t>(k)], err);
                        if (err != 0 || !sbase) {
                            int expected = 0;
                            qpool_io_err.compare_exchange_strong(expected, err ? err : EIO, std::memory_order_relaxed);
                            return;
                        }
                        qpool_gu_copy = L.f_exp_gate_up[static_cast<size_t>(exp_id)];
                        qpool_dn_copy = L.f_exp_down[static_cast<size_t>(exp_id)];
                        quanta_pool_.patch_linear(ip, exp_id, 0, sbase, qpool_gu_copy.kind, qpool_gu_copy.tvq, qpool_gu_copy.hbcq);
                        quanta_pool_.patch_linear(ip, exp_id, 1, sbase, qpool_dn_copy.kind, qpool_dn_copy.tvq, qpool_dn_copy.hbcq);
                    }
                    const auto & gu = qpool_active ? qpool_gu_copy : L.f_exp_gate_up[static_cast<size_t>(exp_id)];
                    const auto & dn = qpool_active ? qpool_dn_copy : L.f_exp_down[static_cast<size_t>(exp_id)];
                    float * gu_buf  = b_tarkh_moe_gu_[static_cast<size_t>(k)].data();
                    float * act_buf = b_tarkh_moe_act_[static_cast<size_t>(k)].data();
                    float * dn_out  = moe_dn_tmp_.data() + static_cast<size_t>(k) * E;
                    if (exp_a8_idx[k] >= 0) {
                        gu.matvec_preq(b_tarkh_xq_moe_[static_cast<size_t>(exp_a8_idx[k])], cur_.data(), gu_buf, nullptr);
                    } else {
                        gu.matvec_f32(cur_.data(), gu_buf, nullptr);
                    }
                    const float * g_row = gu_buf;
                    const float * u_row = gu_buf + F;
                    for (int j = 0; j < F; ++j) {
                        act_buf[j] = situ_scalar(g_row[j], u_row[j], cfg_.situ_beta, inv_beta, cfg_.situ_linear_beta, inv_lb);
                    }
                    if (dn.uses_a8()) {
                        auto & dxq = b_tarkh_exp_xqs_[static_cast<size_t>(k)];
                        qc::tarkh::quantize_a8_tvq(act_buf, dn.K, dn.rot_in, dn.sign_in_bits,
                                                  dn.perm_in_ptr, dn.perm_in_is_u16, dn.needs_tvq2d(), dxq, dn.needs_hbcq());
                        dn.matvec_preq(dxq, act_buf, dn_out, nullptr);
                    } else {
                        dn.matvec_f32(act_buf, dn_out, nullptr);
                    }
                };
                if (qpool_active && qpool_plan_.n_cold_pread > 0 && pool_ && pool_->n_threads() > 1 && K_eff > 1) {
                    // Launch COLD ::pread() experts FIRST at t=0 so flash I/O overlaps with HOT RssAnon experts!
                    int order[32];
                    int n_ord = 0;
                    for (int k = 0; k < K_eff; ++k) {
                        if (qpool_plan_.items[static_cast<size_t>(k)].needs_pread) order[n_ord++] = k;
                    }
                    for (int k = 0; k < K_eff; ++k) {
                        if (!qpool_plan_.items[static_cast<size_t>(k)].needs_pread) order[n_ord++] = k;
                    }
                    pool_->parallel_dynamic(n_ord, [&](int a0, int a1) {
                        for (int a = a0; a < a1; ++a) run_one_exp(order[a]);
                    });
                } else if (pool_ && pool_->n_threads() > 1 && K_eff > 1) {
                    pool_->parallel_steal(K_eff, 1, [&](int k0, int k1) {
                        for (int k = k0; k < k1; ++k) run_one_exp(k);
                    });
                } else {
                    for (int k = 0; k < K_eff; ++k) run_one_exp(k);
                }
                if (const int err = qpool_io_err.load(std::memory_order_relaxed); err != 0) {
                    throw std::runtime_error("QuantaExpertPool: ::pread() failed in Inkling2 step MoE (errno=" +
                                             std::to_string(err) + ")");
                }
                if (qpool_active && K_eff > 0) {
                    quanta_pool_.commit_promotions(qpool_plan_);
                    if (il == n_layer_run - 1) {
                        quanta_pool_.on_decode_step_done();
                    }
                }
                prof_.moe_gate_up_ms += ms(tmoe0, now());
                std::memset(cur_.data(), 0, static_cast<size_t>(E) * sizeof(float));
                for (int k = 0; k < K_eff; ++k) {
                    const float w = top_w[k];
                    const float * src = moe_dn_tmp_.data() + static_cast<size_t>(k) * E;
#if defined(__aarch64__)
                    const float32x4_t vw = vdupq_n_f32(w);
                    int i = 0;
                    for (; i + 3 < E; i += 4) {
                        vst1q_f32(cur_.data() + i, vfmaq_f32(vld1q_f32(cur_.data() + i), vld1q_f32(src + i), vw));
                    }
                    for (; i < E; ++i) cur_[static_cast<size_t>(i)] += w * src[i];
#else
                    for (int i = 0; i < E; ++i) cur_[static_cast<size_t>(i)] += w * src[i];
#endif
                }
            } else {
                const bool gu_q8k = type_uses_q8k(L.ffn_gate_up_exps->type);
                const bool gu_q2  = (L.ffn_gate_up_exps->type == TensorType::Q2_0);
                const bool has_had_in = !L.had_signs_in.empty();
                const bool has_had_dn = !L.had_signs_dn.empty();
                const float * x_gu_f32 = cur_.data();
                if (has_had_in) {
                    hadamard_rotate_128(cur_.data(), L.had_signs_in.data(), moe_x_rot_.data(), E);
                    x_gu_f32 = moe_x_rot_.data();
                }
                if (gu_q8k) {
                    quantize_q8_K(x_gu_f32, x_q8k_.data(), E);
                } else {
                    if (!router_q8 || has_had_in) quantize_q8_0(x_gu_f32, x_q8_[0].data(), E);
                    if (gu_q2) prepare_q8_0_64(x_q8_[0].data(), x_pre_q8_.data(), E);
                }

                auto tf = now();
                prof_.other_ms += ms(te, tf);

                // FUSED MoE GATE_UP (128-row contiguous tiles + SIMD 2D-VQ16 / 8-row vpaddq Q2_0!) + SiTU + IN-L1 REQUANT/HADAMARD
                // F=1152 -> 9 contiguous 128-row tiles per expert (K*9 = 54 tasks -> 4x fewer 746KB DRAM jumps!)
                const int tiles_per_exp = F / 32; // 36 Q8_0 blocks per expert
                const int big_tiles_per_exp = F / 128; // 9 contiguous 128-row tiles per expert
                const size_t gu_row_bytes = L.ffn_gate_up_exps->row_bytes();
                const size_t gu_exp_bytes = L.ffn_gate_up_exps->slice_bytes();
                const TensorType gu_type = L.ffn_gate_up_exps->type;
                const TensorType dn_type = L.ffn_down_exps->type;
                const bool dn_q2 = (dn_type == TensorType::Q2_0);
                const int pre_per_exp = F / 64; // 18

                pool_->parallel_steal(K_eff * big_tiles_per_exp, 1, [&](int t0, int t1) {
                    alignas(64) float g_tmp[128];
                    alignas(64) float u_tmp[128];
                    alignas(64) float act_tmp[128];
                    for (int t = t0; t < t1; ++t) {
                        const int k = t / big_tiles_per_exp;
                        const int bt = t % big_tiles_per_exp;
                        const int j0 = bt * 128;
                        const int exp_id = top_ids[k];
                        const uint8_t * exp_base = L.ffn_gate_up_exps->data + static_cast<size_t>(exp_id) * gu_exp_bytes;
                        const float g_scale = L.ffn_gate_up_s ? L.ffn_gate_up_s[exp_id] : 1.0f;

                        if (gu_q2 && cfg_.q2_vq16) {
                            matvec_q2_0_vq16_pre(exp_base, gu_row_bytes, E, j0, j0 + 128, x_pre_q8_.data(), g_tmp - j0);
                            matvec_q2_0_vq16_pre(exp_base, gu_row_bytes, E, F + j0, F + j0 + 128, x_pre_q8_.data(), u_tmp - (F + j0));
                        } else if (gu_q2) {
                            matvec_q2_0_pre(exp_base, gu_row_bytes, E, j0, j0 + 128, x_pre_q8_.data(), g_tmp - j0, cfg_.q2_sym);
                            matvec_q2_0_pre(exp_base, gu_row_bytes, E, F + j0, F + j0 + 128, x_pre_q8_.data(), u_tmp - (F + j0), cfg_.q2_sym);
                        } else {
                            matvec_rows(gu_type, exp_base, gu_row_bytes, E, j0, j0 + 128,
                                        x_gu_f32, x_q8_[0].data(), x_q8k_.data(), g_tmp - j0);
                            matvec_rows(gu_type, exp_base, gu_row_bytes, E, F + j0, F + j0 + 128,
                                        x_gu_f32, x_q8_[0].data(), x_q8k_.data(), u_tmp - (F + j0));
                        }

                        for (int i = 0; i < 128; ++i) {
                            act_tmp[i] = situ_scalar(g_tmp[i] * g_scale, u_tmp[i] * g_scale,
                                                     cfg_.situ_beta, inv_beta, cfg_.situ_linear_beta, inv_lb);
                        }
                        if (has_had_dn) {
                            hadamard_rotate_128(act_tmp, L.had_signs_dn.data() + j0, act_tmp, 128);
                        }
                        BlockQ8_0 * dst_q8 = &moe_act_q8_[k * tiles_per_exp + bt * 4];
                        quantize_q8_0(act_tmp, dst_q8, 128);
                        // Fused in-L1 PreQ8_0_64 prep for MoE Down (eliminates serial pass between gate_up & down!)
                        if (dn_q2) {
                            prepare_q8_0_64(dst_q8, &moe_dn_pre_q8_[k * pre_per_exp + bt * 2], 128);
                        }
                    }
                });

                auto tg = now();
                double gu_dt = ms(tf, tg);
                prof_.moe_gate_up_ms += gu_dt;
                if (gu_q2) prof_.moe_gu_q2_ms += gu_dt; else prof_.moe_gu_iq_ms += gu_dt;

                // MoE DOWN: Contiguous-expert streaming (kSlices=6 -> 24 balanced tasks across 6 cores!)
                const size_t dn_row_bytes = L.ffn_down_exps->row_bytes();
                const size_t dn_exp_bytes = L.ffn_down_exps->slice_bytes();

                if (opts_.contig_moe_down) {
                    constexpr int kSlices = 6; // E=2304 / 6 = 384 contiguous rows per task -> 4x6 = 24 balanced tasks!
                    const int slice_rows = E / kSlices;
                    pool_->parallel_steal(K_eff * kSlices, 1, [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            const int k = t / kSlices;
                            const int s = t % kSlices;
                            const int r0 = s * slice_rows;
                            const int r1 = r0 + slice_rows;
                            const int exp_id = top_ids[k];
                            const uint8_t * exp_base = L.ffn_down_exps->data + static_cast<size_t>(exp_id) * dn_exp_bytes;
                            if (dn_q2 && cfg_.q2_vq16) {
                                matvec_q2_0_vq16_pre(exp_base, dn_row_bytes, F, r0, r1,
                                                     &moe_dn_pre_q8_[k * pre_per_exp],
                                                     moe_dn_tmp_.data() + static_cast<size_t>(k) * E);
                            } else if (dn_q2) {
                                matvec_q2_0_pre(exp_base, dn_row_bytes, F, r0, r1,
                                                &moe_dn_pre_q8_[k * pre_per_exp],
                                                moe_dn_tmp_.data() + static_cast<size_t>(k) * E, cfg_.q2_sym);
                            } else {
                                const BlockQ8_0 * act = &moe_act_q8_[k * tiles_per_exp];
                                matvec_rows(dn_type, exp_base, dn_row_bytes, F, r0, r1, nullptr, act, nullptr,
                                            moe_dn_tmp_.data() + static_cast<size_t>(k) * E);
                            }
                        }
                    });
                    // Fast inline NEON reduction (K_eff x 2304 floats = 63 KB in L2 -> < 2 us!)
                    std::memset(cur_.data(), 0, static_cast<size_t>(E) * sizeof(float));
                    for (int k = 0; k < K_eff; ++k) {
                        const int exp_id = top_ids[k];
                        const float w = top_w[k] * (L.ffn_down_s ? L.ffn_down_s[exp_id] : 1.0f);
                        const float * src = moe_dn_tmp_.data() + static_cast<size_t>(k) * E;
#if defined(__aarch64__)
                        const float32x4_t vw = vdupq_n_f32(w);
                        for (int i = 0; i < E; i += 4) {
                            vst1q_f32(cur_.data() + i, vfmaq_f32(vld1q_f32(cur_.data() + i), vld1q_f32(src + i), vw));
                        }
#else
                        for (int i = 0; i < E; ++i) cur_[i] += w * src[i];
#endif
                    }
                } else {
                    pool_->parallel_steal(E, 32, [&](int r0, int r1) {
                        alignas(64) float acc_r[32];
                        alignas(64) float tmp_r[32];
                        const int cnt = r1 - r0;
                        std::memset(acc_r, 0, static_cast<size_t>(cnt) * sizeof(float));
                        for (int k = 0; k < K_eff; ++k) {
                            const int exp_id = top_ids[k];
                            const float w = top_w[k] * (L.ffn_down_s ? L.ffn_down_s[exp_id] : 1.0f);
                            const uint8_t * exp_base = L.ffn_down_exps->data + static_cast<size_t>(exp_id) * dn_exp_bytes;
                            if (dn_q2 && cfg_.q2_vq16) {
                                matvec_q2_0_vq16_pre(exp_base, dn_row_bytes, F, r0, r1,
                                                     &moe_dn_pre_q8_[k * pre_per_exp], tmp_r - r0);
                            } else if (dn_q2) {
                                matvec_q2_0_pre(exp_base, dn_row_bytes, F, r0, r1,
                                                &moe_dn_pre_q8_[k * pre_per_exp], tmp_r - r0, cfg_.q2_sym);
                            } else {
                                const BlockQ8_0 * act = &moe_act_q8_[k * tiles_per_exp];
                                matvec_rows(dn_type, exp_base, dn_row_bytes, F, r0, r1, nullptr, act, nullptr, tmp_r - r0);
                            }
                            for (int i = 0; i < cnt; ++i) acc_r[i] += w * tmp_r[i];
                        }
                        std::memcpy(cur_.data() + r0, acc_r, static_cast<size_t>(cnt) * sizeof(float));
                    });
                }

                auto th = now();
                prof_.moe_down_ms += ms(tg, th);
            }
            auto th = now();

            apply_shortconv(cur_.data(), L.ffn_post_conv, nullptr, cf[il].data(), E, 1);
            add_f32(cur_.data(), ffn_inp_.data(), E);
            if (!draft_mode && steer_ && steer_->active()) {
                steer_->apply_layer_inplace(il, cur_.data(), E);
            }
            if (!draft_mode && df2_n_taps_ > 0 && il < static_cast<int>(df2_tap_slot_.size()) && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                if (df2_last_tap_.size() != static_cast<size_t>(df2_n_taps_) * static_cast<size_t>(E)) {
                    df2_last_tap_.resize(static_cast<size_t>(df2_n_taps_) * static_cast<size_t>(E));
                }
                std::memcpy(df2_last_tap_.data() + static_cast<size_t>(df2_tap_slot_[static_cast<size_t>(il)]) * static_cast<size_t>(E),
                            cur_.data(), static_cast<size_t>(E) * sizeof(float));
            }

            auto ti = now();
            if (!draft_mode) prof_.other_ms += ms(th, ti);
        }

        const bool need_final_tap = (!draft_mode && df2_n_taps_ > 0 &&
            static_cast<size_t>(cfg_.n_layer) < df2_tap_slot_.size() && df2_tap_slot_[static_cast<size_t>(cfg_.n_layer)] >= 0);
        if (compute_logits || need_final_tap) {
            auto tl0 = now();
            for (int b = 0; b < n_blocks; ++b) mix_states_[b] = blocks_[b];
            mix_states_[n_blocks] = cur_;
            mix_multi(mix_states_.data(), n_blocks + 1, output_res_query_, 1, msg_tmp_);
            rms_norm(cur_.data(), msg_tmp_[0].data(), output_norm_, E, cfg_.rms_eps);
            std::memcpy(last_hidden_.data(), cur_.data(), static_cast<size_t>(E) * sizeof(float));
            if (need_final_tap) {
                if (df2_last_tap_.size() != static_cast<size_t>(df2_n_taps_) * static_cast<size_t>(E)) {
                    df2_last_tap_.resize(static_cast<size_t>(df2_n_taps_) * static_cast<size_t>(E));
                }
                std::memcpy(df2_last_tap_.data() + static_cast<size_t>(df2_tap_slot_[static_cast<size_t>(cfg_.n_layer)]) * static_cast<size_t>(E),
                            last_hidden_.data(), static_cast<size_t>(E) * sizeof(float));
            }
            if (!compute_logits) {
                cur_pos += 1;
                pool_->end_active();
                return;
            }

            const int V = cfg_.n_vocab;
            const float cap = cfg_.logit_softcap;
            const float inv_cap = cap > 0.0f ? (1.0f / cap) : 0.0f;

            if (tarkh_mode_) {
                const float * hp[1] = { cur_.data() };
                float * yp[1] = { tarkh_logits_buf_.data() };
                if (draft_mode && tarkh_draft_hot_head_.valid()) {
                    // LoopSpec-v2: fast 16K draft-only shortlist (-92% draft lm_head traffic, 0 cold fallback!)
                    // Target verify (!draft_mode) remains 100% exact full 201K!
                    qc::tarkh::hot_head_indexed_cascade_batch(
                        tarkh_lm_head_, tarkh_draft_hot_head_, hp, 1, yp, V, 1e-6f, 199984, V, pool_,
                        nullptr, nullptr);
                } else if (opts_.hot_head_tau <= 0.0f || !tarkh_hot_head_.valid()) {
                    qc::tarkh::exact_lm_head_batch(
                        tarkh_lm_head_, &tarkh_exact_head_idx_, hp, 1, yp, V, 199984, V, pool_,
                        exact_spec_greedy_, nullptr, nullptr,
                        exact_probe_ids_.empty() ? nullptr : exact_probe_ids_.data(),
                        static_cast<int>(exact_probe_ids_.size()), cap > 0.0f ? cap * 8.0f : 0.0f,
                        &tarkh_exact_pruned_tokens_, &tarkh_exact_skipped_strips_);
                } else {
                    qc::tarkh::hot_head_indexed_cascade_batch(
                        tarkh_lm_head_, tarkh_hot_head_, hp, 1, yp, V, opts_.hot_head_tau, 199984, V, pool_,
                        &prof_.lm_head_hot_hits, &prof_.lm_head_cold_fallbacks);
                }
                if (cap > 0.0f) {
                    for (int i = 0; i < V; ++i) {
                        const float v = tarkh_logits_buf_[static_cast<size_t>(i)];
                        logits_[static_cast<size_t>(i)] = (v > -1e20f) ? (cap * fast_tanhf(v * inv_cap)) : -cap;
                    }
                } else {
                    std::memcpy(logits_.data(), tarkh_logits_buf_.data(), static_cast<size_t>(V) * sizeof(float));
                }
            } else {
                const bool head_q8k = type_uses_q8k(output_w_->type);
                if (head_q8k) quantize_q8_K(cur_.data(), x_q8k_.data(), E);
                else quantize_q8_0(cur_.data(), x_q8_[0].data(), E);

                bool used_hot_only = false;
                PreQ8_0_32 pre32_lm[128];
                if (!head_q8k && (hot_head_active() || p_output_w_.valid())) {
                    prepare_q8_0_32(x_q8_[0].data(), pre32_lm, E);
                }
                if (hot_head_active() && !head_q8k) {
                    const int n_hot = static_cast<int>(hot_ids_.size());
                    pool_->parallel_steal(n_hot, 512, [&](int r0, int r1) {
                        matvec_packed_q4_0_pre(p_hot_output_w_, r0, r1, pre32_lm, hot_logits_.data());
                    });
                    // Check margin on RAW pre-softcap logits so tanh(x/30)*30 compression (~3x near logits 25-35) does not break tau!
                    float top1 = -1e30f, top2 = -1e30f;
                    for (int i = 0; i < n_hot; ++i) {
                        const float v = hot_logits_[i];
                        if (v > top1) { top2 = top1; top1 = v; }
                        else if (v > top2) { top2 = v; }
                    }
                    if (top1 - top2 >= opts_.hot_head_tau) {
                        used_hot_only = true;
                        ++prof_.lm_head_hot_hits;
                        std::fill(logits_.begin(), logits_.end(), -1e9f);
                        if (cap > 0.0f) {
                            for (int i = 0; i < n_hot; ++i) {
                                logits_[hot_ids_[i]] = cap * fast_tanhf(hot_logits_[i] * inv_cap);
                            }
                        } else {
                            for (int i = 0; i < n_hot; ++i) {
                                logits_[hot_ids_[i]] = hot_logits_[i];
                            }
                        }
                    } else {
                        ++prof_.lm_head_cold_fallbacks;
                    }
                }

                if (!used_hot_only) {
                    pool_->parallel_steal(V, 1024, [&](int r0, int r1) {
                        if (p_output_w_.valid()) {
                            matvec_packed_q4_0_pre(p_output_w_, r0, r1, pre32_lm, logits_.data());
                        } else {
                            matvec_rows(output_w_->type, output_w_->data, output_w_->row_bytes(), E,
                                        r0, r1, cur_.data(), x_q8_[0].data(), x_q8k_.data(), logits_.data());
                        }
                        if (cap > 0.0f) {
                            for (int i = r0; i < r1; ++i) {
                                logits_[i] = cap * fast_tanhf(logits_[i] * inv_cap);
                            }
                        }
                    });
                }
            }
            auto tl1 = now();
            if (!draft_mode) prof_.lm_head_ms += ms(tl0, tl1);
        }

        ++cur_pos;
        if (!draft_mode) {
            ++prof_.tokens;
            if (use_mflash_kv_ && ((++mflash_decode_steps_ & 127) == 0)) {
                kv_mflash_.print_summary(/*force=*/false);
            }
        }
        pool_->end_active();
    }

    const GgufFile * gguf_ = nullptr;
    ThreadPool * pool_ = nullptr;
    std::unique_ptr<ThreadPool> owned_pool_;
    bool tarkh_mode_ = false;
    qc::tarkh::TarkhFile tarkh_file_;
    BpeTokenizer tarkh_tok_;
    bool tarkh_tok_loaded_ = false;
    qc::tarkh::StorageKind tarkh_emb_kind_ = qc::tarkh::StorageKind::Unknown;
    qc::tarkh::Int8RowView tarkh_emb_i8_{};
    qc::tarkh::PackedRowView tarkh_emb_pr_{};
    qc::tarkh::TarkhVqMatrixView tarkh_emb_tvq_{};
    qc::tarkh::HbcqMatrixView tarkh_emb_hbcq_{};
    std::vector<float> tarkh_emb_exact_;
    int tarkh_emb_rows_ = 0;
    inkling2_tarkh_detail::TarkhLinear tarkh_lm_head_;
    qc::tarkh::HotVocabHead tarkh_hot_head_;
    qc::tarkh::HotVocabHead tarkh_draft_hot_head_;
    qc::tarkh::ExactLmHeadIndex tarkh_exact_head_idx_;
    std::vector<int32_t> exact_probe_ids_;
    bool exact_spec_greedy_ = true;
    int64_t tarkh_exact_pruned_tokens_ = 0;
    int64_t tarkh_exact_skipped_strips_ = 0;
    std::vector<float> tarkh_tok_norm_, tarkh_output_norm_, tarkh_output_res_query_;
    std::vector<float> tarkh_loop_res_query_, tarkh_loop_kv_res_query_;
    qc::tarkh::QuantInputA8 tarkh_xq_cache_;
    std::vector<float> tarkh_moe_gu_, tarkh_moe_act_, tarkh_ctrl_g_, tarkh_ctrl_f_, tarkh_logits_buf_;
    std::vector<std::vector<float>> b_tarkh_moe_gu_, b_tarkh_moe_act_, b_tarkh_ctrl_g_, b_tarkh_ctrl_f_, b_tarkh_logits_buf_;
    std::vector<qc::tarkh::QuantInputA8> b_tarkh_xq_cache_, b_tarkh_xq_moe_, b_tarkh_exp_xqs_;
    EngineOptions opts_;
    AdrenoVk vk_;
    bool vk_tarkh_active_ = false;
    std::string vk_gpu_name_;
    struct VkMoeScratch {
        std::vector<int> cand_as, gpu_as, cpu_as, cpu_s1, cpu_s2;
        std::vector<uint8_t> is_gpu;
        std::vector<int> gpu_tok_off;
        std::vector<float> gu_buf, act_buf;
        std::vector<const qc::tarkh::QuantInputA8 *> xqp_gu, xqp_dn;
        std::vector<float *> yp_gu, yp_dn;
        std::vector<qc::tarkh::QuantInputA8> act_xqs;
        std::vector<qc::HbcqMoeJob> gu_jobs, dn_jobs, wave_jobs;
        std::vector<qc::TvqMoeJob> tvq_gu_jobs, tvq_dn_jobs, tvq_wave_jobs;
        std::vector<qc::tarkh::TarkhVqMatrixView> qpool_tvq_gu, qpool_tvq_dn;
        std::vector<qc::tarkh::HbcqMatrixView> qpool_hbcq_gu, qpool_hbcq_dn;
        std::vector<std::pair<size_t, size_t>> waves;

        void release() {
            std::vector<float>().swap(gu_buf);
            std::vector<float>().swap(act_buf);
            std::vector<qc::tarkh::QuantInputA8>().swap(act_xqs);
            std::vector<const qc::tarkh::QuantInputA8 *>().swap(xqp_gu);
            std::vector<const qc::tarkh::QuantInputA8 *>().swap(xqp_dn);
            std::vector<float *>().swap(yp_gu);
            std::vector<float *>().swap(yp_dn);
            std::vector<qc::HbcqMoeJob>().swap(gu_jobs);
            std::vector<qc::HbcqMoeJob>().swap(dn_jobs);
            std::vector<qc::HbcqMoeJob>().swap(wave_jobs);
            std::vector<qc::TvqMoeJob>().swap(tvq_gu_jobs);
            std::vector<qc::TvqMoeJob>().swap(tvq_dn_jobs);
            std::vector<qc::TvqMoeJob>().swap(tvq_wave_jobs);
            std::vector<qc::tarkh::TarkhVqMatrixView>().swap(qpool_tvq_gu);
            std::vector<qc::tarkh::TarkhVqMatrixView>().swap(qpool_tvq_dn);
            std::vector<qc::tarkh::HbcqMatrixView>().swap(qpool_hbcq_gu);
            std::vector<qc::tarkh::HbcqMatrixView>().swap(qpool_hbcq_dn);
            std::vector<std::pair<size_t, size_t>>().swap(waves);
            cand_as.clear(); gpu_as.clear(); cpu_as.clear(); cpu_s1.clear(); cpu_s2.clear();
            is_gpu.clear(); gpu_tok_off.clear();
        }
    };
    VkMoeScratch vk_moe_scratch_;
    qc::QuantaExpertPool quanta_pool_;
    qc::QuantaExpertPool::LayerPlan qpool_plan_;
    std::vector<int> qpool_act_order_, qpool_eids_, qpool_exp_counts_, qpool_exec_order_;
    uint64_t tarkh_file_bytes_ = 0;
    int64_t mem_avail_at_load_mib_ = 0;
    int64_t mem_total_at_load_mib_ = 0;
    int max_ctx_ = 2048;
    int pos_ = 0;
    const TarkhSteerRuntime * steer_ = nullptr;
    PrefillCancelFn prefill_cancel_fn_ = nullptr;
    void * prefill_cancel_ctx_ = nullptr;
    PrefillPaceFn prefill_pace_fn_ = nullptr;
    void * prefill_pace_ctx_ = nullptr;
    bool prefill_cancelled_ = false;
    bool prefill_state_reset_ = false;
    Inkling2Config cfg_;
    StepProfile prof_;

    SelfSpecLora selfspec_lora_;
    bool selfspec_zero_lora_ = false;
    int selfspec_draft_k_ = 0;
    bool draft_alloc_ = false;
    int draft_pos_ = 0;
    int draft_steps_taken_ = 0;
    std::vector<bool> phys_is_swa_;
    PagedKvStore draft_kv_;
    std::vector<BinKvIndex> draft_binkv_;
    std::vector<std::vector<float>> draft_conv_k_, draft_conv_v_, draft_conv_attn_, draft_conv_ffn_;
    std::vector<ShortConvSnapshot> draft_snaps_;
    std::vector<std::vector<SwaSlotBackup>> draft_swa_backup_;
    int verify_B_ = 0;
    std::vector<std::vector<SwaSlotBackup>> verify_swa_backup_;

    const TensorInfo * tok_embd_ = nullptr;
    const float * tok_norm_ = nullptr;
    const TensorInfo * output_w_ = nullptr;
    PackedQ4_0 p_output_w_;
    PackedQ4_0 p_hot_output_w_;
    std::vector<int32_t> hot_ids_;
    std::vector<float> hot_logits_;
    std::vector<std::vector<float>> b_hot_logits_;
    const float * output_norm_ = nullptr;
    const float * output_res_query_ = nullptr;
    const float * loop_res_query_ = nullptr;
    const float * loop_kv_res_query_ = nullptr;
    std::vector<PhysLayer> layers_;

    PagedKvStore kv_;
    int kv_cap_ctx_ = 0;
    int draft_kv_cap_ctx_ = 0;
    bool use_mflash_kv_ = false;
    bool mflash_blk_select_ = true;
    std::atomic<size_t> live_binkv_ram_bytes_{0};
    void publish_binkv_ram_bytes() noexcept {
        size_t tot = 0u;
        for (const auto & bk : binkv_) tot += bk.ram_bytes();
        for (const auto & bk : draft_binkv_) tot += bk.ram_bytes();
        live_binkv_ram_bytes_.store(tot, std::memory_order_relaxed);
    }
    mutable MFlashKvStore kv_mflash_;
    std::vector<int> full_kv_idx_;
    int n_full_attn_ = 0;
    std::string model_dir_;
    int mflash_decode_steps_ = 0;
    std::vector<std::vector<int>> mflash_step_sel_;
    std::vector<uint8_t> mflash_step_sel_ok_;
    std::vector<int> mflash_req_blks_;
    std::vector<std::vector<int>> mflash_batch_sel_;
    std::vector<uint8_t> mflash_batch_sel_ok_;
    std::vector<uint32_t> mflash_blk_seen_;
    uint32_t mflash_blk_seen_epoch_ = 0u;
    std::vector<BinKvIndex> binkv_;
    std::vector<std::vector<int>> b_binkv_sel_;
    std::vector<uint8_t> b_binkv_active_;
    std::vector<std::vector<float>> conv_k_, conv_v_, conv_attn_, conv_ffn_;

    uint32_t mflash_next_seen_epoch() noexcept {
        if (++mflash_blk_seen_epoch_ == 0u) {
            std::fill(mflash_blk_seen_.begin(), mflash_blk_seen_.end(), 0u);
            mflash_blk_seen_epoch_ = 1u;
        }
        return mflash_blk_seen_epoch_;
    }

    void mflash_add_tok_blocks(const int * toks, int n_toks, uint32_t ep, std::vector<int> & out) {
        const int cap = static_cast<int>(mflash_blk_seen_.size());
        int prev_b = -1;
        for (int i = 0; i < n_toks; ++i) {
            const int b = toks[i] >> MFlashKvStore::kBlockShift;
            if (b == prev_b || b < 0 || b >= cap) continue;
            prev_b = b;
            if (mflash_blk_seen_[static_cast<size_t>(b)] != ep) {
                mflash_blk_seen_[static_cast<size_t>(b)] = ep;
                out.push_back(b);
            }
        }
    }

    void mflash_add_block_range(int b0, int b1, uint32_t ep, std::vector<int> & out) {
        const int cap = static_cast<int>(mflash_blk_seen_.size());
        const int lo = std::max(0, b0);
        const int hi = std::min(cap, b1);
        for (int b = lo; b < hi; ++b) {
            if (mflash_blk_seen_[static_cast<size_t>(b)] != ep) {
                mflash_blk_seen_[static_cast<size_t>(b)] = ep;
                out.push_back(b);
            }
        }
    }

    template <typename Fn>
    void mflash_for_each_token_slice(int mf_kvi, const int * toks, int n_toks, int max_blks, Fn && fn) {
        const int cap = static_cast<int>(mflash_blk_seen_.size());
        int i = 0;
        while (i < n_toks) {
            const uint32_t ep = mflash_next_seen_epoch();
            mflash_req_blks_.clear();
            int j = i;
            while (j < n_toks) {
                const int b = toks[j] >> MFlashKvStore::kBlockShift;
                if (b >= 0 && b < cap && mflash_blk_seen_[static_cast<size_t>(b)] != ep) {
                    if (static_cast<int>(mflash_req_blks_.size()) >= max_blks) break;
                    mflash_blk_seen_[static_cast<size_t>(b)] = ep;
                    mflash_req_blks_.push_back(b);
                }
                ++j;
            }
            if (!mflash_req_blks_.empty()) {
                kv_mflash_.prefetch_blocks(mf_kvi, mflash_req_blks_.data(),
                                           static_cast<int>(mflash_req_blks_.size()), pool_);
            }
            fn(i, j);
            i = j;
        }
    }

    void init_mflash_kv_if_enabled() {
        use_mflash_kv_ = false;
        mflash_decode_steps_ = 0;
        full_kv_idx_.assign(static_cast<size_t>(cfg_.n_layer), -1);
        n_full_attn_ = 0;
        for (int il = 0; il < cfg_.n_layer; ++il) {
            if (!cfg_.is_swa[static_cast<size_t>(il)]) {
                full_kv_idx_[static_cast<size_t>(il)] = n_full_attn_++;
            }
        }
        if (n_full_attn_ <= 0) return;

        const int mf_env = qc::read_mflash_kv_env();
        if (mf_env == 0) return;

        bool enable = false;
        if (mf_env == 1) {
            enable = true;
        } else if (opts_.kv_mflash_disable) {
            enable = false;
        } else if (opts_.kv_mflash) {
            enable = true;
        } else {
#if defined(__ANDROID__) || defined(__linux__) || defined(__APPLE__)
            const uint64_t total_ram_mib = (mem_total_at_load_mib_ > 0)
                ? static_cast<uint64_t>(mem_total_at_load_mib_)
                : (qc::read_quanta_pool_mem_info().total_bytes >> 20);
            // Auto-enable MFlashKV-Edge on <=17 GiB hosts (8/12/16 GB phones & Raspberry Pi 5 16 GB);
            // keep 32+ GB workstations in Full-RAM.
            if (max_ctx_ >= 32768 && opts_.kv_binkv_q4 &&
                !(opts_.kv_cold_q4 && !opts_.kv_spill_dir.empty()) &&
                total_ram_mib > 0 && total_ram_mib <= 17408ULL) {
                enable = true;
            }
#endif
        }
        if (!enable) return;

        // Lean ~96 MiB target across all global layers (8L Q8_0 stride=36 KiB -> 344 blks/L = 96.8 MiB!)
        const size_t blk_stride = MFlashKvStore::compute_block_stride_bytes(cfg_.n_head_kv, cfg_.n_head_dim, /*k8v4=*/false);
        const size_t target_ram = 96ULL << 20;
        const int auto_hb_raw = (blk_stride > 0)
            ? static_cast<int>(target_ram / (static_cast<size_t>(n_full_attn_) * blk_stride))
            : 256;
        int auto_hb = std::clamp(((auto_hb_raw + 4) / 8) * 8, 64, 512);
        {
            const auto mem_now = qc::read_quanta_pool_mem_info();
#if defined(__ANDROID__)
            const bool is_mobile_os = true;
#else
            const bool is_mobile_os = mem_now.is_ios;
#endif
            auto_hb = MFlashKvStore::compute_ram_aware_hot_blocks(
                n_full_attn_, max_ctx_, blk_stride, auto_hb,
                mem_now.total_bytes, mem_now.safe_usable_bytes,
                static_cast<uint64_t>(tarkh_file_.file_size()), is_mobile_os);
        }
        const int env_hb = qc::read_mflash_hot_blocks_env();
        const int hot_blks = (env_hb >= 8)
            ? env_hb
            : ((opts_.kv_mflash_hot_blocks >= 8 && opts_.kv_mflash_hot_blocks != MFlashKvStore::kDefaultHotBlocks)
                ? opts_.kv_mflash_hot_blocks
                : auto_hb);

        kv_mflash_.init(n_full_attn_, max_ctx_, cfg_.n_head_kv, cfg_.n_head_dim,
                        /*k8v4=*/false, hot_blks, opts_.kv_spill_dir, model_dir_);
        use_mflash_kv_ = true;
        mflash_blk_select_ = qc::read_mflash_blk_select_env();
        opts_.kv_mflash = true;
        mflash_blk_seen_.assign(static_cast<size_t>(kv_mflash_.blocks_per_layer_cap()), 0u);
        mflash_blk_seen_epoch_ = 0u;
        kv_mflash_.print_startup_banner(mflash_blk_select_);
    }

    // TARKH-MFlashKV-Edge single-token decode attention for global layers (0-ULP bit-exact with Full-RAM Q8_0 + BinKV!).
    void run_attn_step_mflash(int il, int mf_kvi, const PhysLayer & L, int cur_pos, bool has_binkv,
                              const BlockQ8_0 (&q_q8_heads)[32][4], const float (&q_dq_heads)[32][4]) {
        const int H = cfg_.n_head;
        const int Hkv = cfg_.n_head_kv;
        const int D = cfg_.n_head_dim;
        const int G = H / Hkv;
        const int p_end = cur_pos + 1;
        const int p_len = p_end;
        const int extent = cfg_.n_rel_extent;
        const int near_start = cur_pos - extent + 1;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
        const int max_hot_blks = kv_mflash_.hot_blocks();
        const bool fast_gqa3 = (G == 3 && D == 128 && H <= 32);
        const int binkv_min_seq = mflash_blk_select_
            ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
            : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
        const bool use_binkv = (has_binkv && opts_.kv_sparse_k > 0 &&
                                p_len >= binkv_min_seq);

        if (!fast_gqa3) {
            const int bph = D / 32;
            auto attend_p_gen = [&](int h, int hkv, int p, float & m, float & sum_e, float * acc) {
                const float * qh = q_buf_.data() + static_cast<size_t>(h) * D;
                const float * rh = rel_buf_.data() + static_cast<size_t>(h) * cfg_.n_rel;
                const BlockQ8_0 * kp = kv_mflash_.k_ptr_resident(mf_kvi, p, hkv);
                const BlockQ8_0 * vp = kv_mflash_.v8_ptr_resident(mf_kvi, p, hkv);
                float sc = dot_q8_0_f32_1r(D, kp, qh) * inv_sqrt_d;
                const int dist = cur_pos - p;
                if (dist < extent) {
                    sc += dot_f32_1r(cfg_.n_rel, rh, L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel);
                }
                float w = 0.0f;
                if (sc > m) {
                    const float rescale = fast_exp_neg(m - sc);
                    sum_e = sum_e * rescale + 1.0f;
                    for (int i = 0; i < D; ++i) acc[i] *= rescale;
                    m = sc;
                    w = 1.0f;
                } else if (sc > m - 14.0f) {
                    w = fast_exp_neg(sc - m);
                    sum_e += w;
                }
                if (w > 0.0f) {
                    for (int b = 0; b < bph; ++b) {
                        const float dv = fp16_to_fp32(vp[b].d) * w;
                        const int8_t * qs = vp[b].qs;
                        float * dst = acc + static_cast<size_t>(b) * 32;
                        for (int i = 0; i < 32; ++i) dst[i] += dv * static_cast<float>(qs[i]);
                    }
                }
            };
            auto finalize_h = [&](int h, float sum_e, const float * acc) {
                const float inv_s = 1.0f / sum_e;
                float * out_h = attn_out_.data() + static_cast<size_t>(h) * D;
                const float * gate_h = gate_buf_.data() + static_cast<size_t>(h) * D;
                for (int i = 0; i < D; ++i) out_h[i] = (acc[i] * inv_s) * fast_sigmoidf(gate_h[i]);
            };

            if (use_binkv) {
                const auto & bk = binkv_[static_cast<size_t>(il)];
                if (static_cast<int>(mflash_step_sel_.size()) < H) mflash_step_sel_.resize(static_cast<size_t>(H));
                mflash_step_sel_ok_.assign(static_cast<size_t>(H), 0u);
                pool_->parallel_steal(H, 1, [&](int h0, int h1) {
                    for (int h = h0; h < h1; ++h) {
                        const int hkv = h / G;
                        BinKvQueryQ8 q_bk;
                        binkv_encode_query_q8(q_buf_.data() + static_cast<size_t>(h) * D, D, q_bk, opts_.kv_binkv_q4);
                        const bool ok_s = mflash_blk_select_
                            ? binkv_select_topk_blocks16(bk.head_bits(hkv), bk.head_meta(hkv), q_bk, bk.n_words, p_end, opts_.kv_sparse_k, mflash_step_sel_[static_cast<size_t>(h)])
                            : binkv_select_topk_tokens(bk.head_bits(hkv), bk.head_meta(hkv), q_bk, bk.n_words, p_end, opts_.kv_sparse_k, mflash_step_sel_[static_cast<size_t>(h)]);
                        if (ok_s) mflash_step_sel_ok_[static_cast<size_t>(h)] = 1u;
                    }
                });
                bool all_ok = true;
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                for (int h = 0; h < H; ++h) {
                    if (!mflash_step_sel_ok_[static_cast<size_t>(h)]) { all_ok = false; break; }
                    const auto & sel = mflash_step_sel_[static_cast<size_t>(h)];
                    mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
                }
                if (all_ok && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                    kv_mflash_.prefetch_blocks(mf_kvi, mflash_req_blks_.data(), static_cast<int>(mflash_req_blks_.size()), pool_);
                    pool_->parallel_steal(H, 1, [&](int h0, int h1) {
                        std::vector<float> acc(static_cast<size_t>(D));
                        for (int h = h0; h < h1; ++h) {
                            float m = sink_buf_[h], sum_e = 1.0f;
                            std::fill(acc.begin(), acc.end(), 0.0f);
                            for (int p : mflash_step_sel_[static_cast<size_t>(h)]) attend_p_gen(h, h / G, p, m, sum_e, acc.data());
                            finalize_h(h, sum_e, acc.data());
                        }
                    });
                } else {
                    std::vector<float> acc(static_cast<size_t>(D));
                    const int n_blks_seq = (p_end + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                    for (int h = 0; h < H; ++h) {
                        float m = sink_buf_[h], sum_e = 1.0f;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        if (mflash_step_sel_ok_[static_cast<size_t>(h)]) {
                            const auto & sel = mflash_step_sel_[static_cast<size_t>(h)];
                            mflash_for_each_token_slice(mf_kvi, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_p_gen(h, h / G, sel[static_cast<size_t>(i)], m, sum_e, acc.data()); });
                        } else {
                            for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                                const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                                kv_mflash_.prefetch_block_range(mf_kvi, b0, b1, pool_);
                                const int t0 = b0 << MFlashKvStore::kBlockShift;
                                const int t1 = std::min(p_end, b1 << MFlashKvStore::kBlockShift);
                                for (int p = t0; p < t1; ++p) attend_p_gen(h, h / G, p, m, sum_e, acc.data());
                            }
                        }
                        finalize_h(h, sum_e, acc.data());
                    }
                }
            } else {
                const int n_blks_seq = (p_end + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                if (n_blks_seq <= max_hot_blks) {
                    kv_mflash_.prefetch_block_range(mf_kvi, 0, n_blks_seq, pool_);
                    pool_->parallel_steal(H, 1, [&](int h0, int h1) {
                        std::vector<float> acc(static_cast<size_t>(D));
                        for (int h = h0; h < h1; ++h) {
                            float m = sink_buf_[h], sum_e = 1.0f;
                            std::fill(acc.begin(), acc.end(), 0.0f);
                            for (int p = 0; p < p_end; ++p) attend_p_gen(h, h / G, p, m, sum_e, acc.data());
                            finalize_h(h, sum_e, acc.data());
                        }
                    });
                } else {
                    std::vector<float> all_m(sink_buf_.begin(), sink_buf_.begin() + H);
                    std::vector<float> all_se(static_cast<size_t>(H), 1.0f);
                    std::vector<float> all_acc(static_cast<size_t>(H) * static_cast<size_t>(D), 0.0f);
                    for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                        const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                        kv_mflash_.prefetch_block_range(mf_kvi, b0, b1, pool_);
                        const int t0 = b0 << MFlashKvStore::kBlockShift;
                        const int t1 = std::min(p_end, b1 << MFlashKvStore::kBlockShift);
                        pool_->parallel_steal(H, 1, [&](int h0, int h1) {
                            for (int h = h0; h < h1; ++h) {
                                float * acc_p = all_acc.data() + static_cast<size_t>(h) * D;
                                for (int p = t0; p < t1; ++p) attend_p_gen(h, h / G, p, all_m[static_cast<size_t>(h)], all_se[static_cast<size_t>(h)], acc_p);
                            }
                        });
                    }
                    for (int h = 0; h < H; ++h) finalize_h(h, all_se[static_cast<size_t>(h)], all_acc.data() + static_cast<size_t>(h) * D);
                }
            }
            return;
        }

        // Fast GQA-3x (D=128, H<=32) MFlashKV path
        auto attend_gqa3 = [&](int hkv, int p, float m[3], float sum_e[3], float acc[3][128]) {
            const BlockQ8_0 * kp = kv_mflash_.k_ptr_resident(mf_kvi, p, hkv);
            const BlockQ8_0 * vp = kv_mflash_.v8_ptr_resident(mf_kvi, p, hkv);
            float s0, s1, s2;
            dot_q8_0_q8_0_4blk_3q(kp, q_q8_heads[hkv * 3 + 0], q_q8_heads[hkv * 3 + 1], q_q8_heads[hkv * 3 + 2],
                                  q_dq_heads[hkv * 3 + 0], q_dq_heads[hkv * 3 + 1], q_dq_heads[hkv * 3 + 2], s0, s1, s2);
            if (p >= near_start) {
                const int dist = cur_pos - p;
                const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
                const float * rh0 = rel_buf_.data() + (hkv * 3 + 0) * cfg_.n_rel;
                const float * rh1 = rel_buf_.data() + (hkv * 3 + 1) * cfg_.n_rel;
                const float * rh2 = rel_buf_.data() + (hkv * 3 + 2) * cfg_.n_rel;
#if defined(__aarch64__)
                if (cfg_.n_rel == 16) add_rel_bias_16_3q(rb, rh0, rh1, rh2, s0, s1, s2);
                else
#endif
                {
                    s0 += dot_f32_1r(cfg_.n_rel, rh0, rb);
                    s1 += dot_f32_1r(cfg_.n_rel, rh1, rb);
                    s2 += dot_f32_1r(cfg_.n_rel, rh2, rb);
                }
            }
            if ((s0 <= m[0] - 9.5f) & (s1 <= m[1] - 9.5f) & (s2 <= m[2] - 9.5f)) return;
            float w[3] = {0.0f, 0.0f, 0.0f};
            const float sc[3] = {s0, s1, s2};
            for (int g = 0; g < 3; ++g) {
                if (sc[g] > m[g]) {
                    const float rescale = fast_exp_neg(m[g] - sc[g]);
                    sum_e[g] = sum_e[g] * rescale + 1.0f;
                    if (rescale != 1.0f) {
                        for (int i = 0; i < 128; ++i) acc[g][i] *= rescale;
                    }
                    m[g] = sc[g];
                    w[g] = 1.0f;
                } else if (sc[g] > m[g] - 9.5f) {
                    const float wg = fast_exp_neg(sc[g] - m[g]);
                    sum_e[g] += wg;
                    w[g] = wg;
                }
            }
            accum_q8_0_v_3q(acc[0], acc[1], acc[2], vp, w[0], w[1], w[2]);
        };
        auto finalize_gqa3 = [&](int hkv, const float sum_e[3], const float acc[3][128]) {
            for (int g = 0; g < 3; ++g) {
                const int h = hkv * 3 + g;
                const float inv_s = 1.0f / std::max(1e-30f, sum_e[g]);
                float * out_h = attn_out_.data() + static_cast<size_t>(h) * 128;
                const float * gate_h = gate_buf_.data() + static_cast<size_t>(h) * 128;
                for (int i = 0; i < 128; ++i) out_h[i] = (acc[g][i] * inv_s) * fast_sigmoidf(gate_h[i]);
            }
        };

        if (use_binkv) {
            const auto & bk = binkv_[static_cast<size_t>(il)];
            const int nw = bk.n_words;
            if (static_cast<int>(mflash_step_sel_.size()) < Hkv) mflash_step_sel_.resize(static_cast<size_t>(Hkv));
            mflash_step_sel_ok_.assign(static_cast<size_t>(Hkv), 0u);
            pool_->parallel_steal(Hkv, 1, [&](int k0, int k1) {
                BinKvQueryQ8 q_bk[3];
                for (int hkv = k0; hkv < k1; ++hkv) {
                    for (int g = 0; g < 3; ++g) {
                        binkv_encode_query_q8(q_buf_.data() + static_cast<size_t>(hkv * 3 + g) * 128, 128, q_bk[g], opts_.kv_binkv_q4);
                    }
                    const bool ok_s = mflash_blk_select_
                        ? binkv_select_topk_blocks16_group(bk.head_bits(hkv), bk.head_meta(hkv), q_bk, 3, 128, nw, p_end, opts_.kv_sparse_k, mflash_step_sel_[static_cast<size_t>(hkv)])
                        : binkv_select_topk_tokens_group(bk.head_bits(hkv), bk.head_meta(hkv), q_bk, 3, 128, nw, p_end, opts_.kv_sparse_k, mflash_step_sel_[static_cast<size_t>(hkv)]);
                    if (ok_s) mflash_step_sel_ok_[static_cast<size_t>(hkv)] = 1u;
                }
            });

            bool all_ok = true;
            const uint32_t ep = mflash_next_seen_epoch();
            mflash_req_blks_.clear();
            for (int hkv = 0; hkv < Hkv; ++hkv) {
                if (!mflash_step_sel_ok_[static_cast<size_t>(hkv)]) { all_ok = false; break; }
                const auto & sel = mflash_step_sel_[static_cast<size_t>(hkv)];
                mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
            }

            if (all_ok && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                kv_mflash_.prefetch_blocks(mf_kvi, mflash_req_blks_.data(), static_cast<int>(mflash_req_blks_.size()), pool_);
                pool_->parallel_steal(Hkv, 1, [&](int k0, int k1) {
                    alignas(64) float acc[3][128];
                    for (int hkv = k0; hkv < k1; ++hkv) {
                        float m[3] = {sink_buf_[hkv * 3 + 0], sink_buf_[hkv * 3 + 1], sink_buf_[hkv * 3 + 2]};
                        float sum_e[3] = {1.0f, 1.0f, 1.0f};
                        std::memset(acc, 0, sizeof(acc));
                        for (int p : mflash_step_sel_[static_cast<size_t>(hkv)]) attend_gqa3(hkv, p, m, sum_e, acc);
                        finalize_gqa3(hkv, sum_e, acc);
                    }
                });
            } else {
                // Greedy parallel KV-head packing (zero thrashing when hot_blocks < union of all 8 heads!)
                std::vector<int> probe_blks;
                const int cap = static_cast<int>(mflash_blk_seen_.size());
                const int n_blks_seq = (p_end + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                for (int hk_beg = 0; hk_beg < Hkv; ) {
                    if (mflash_step_sel_ok_[static_cast<size_t>(hk_beg)]) {
                        const uint32_t ep_g = mflash_next_seen_epoch();
                        mflash_req_blks_.clear();
                        const auto & sel0 = mflash_step_sel_[static_cast<size_t>(hk_beg)];
                        mflash_add_tok_blocks(sel0.data(), static_cast<int>(sel0.size()), ep_g, mflash_req_blks_);
                        if (static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                            int hk_end = hk_beg + 1;
                            while (hk_end < Hkv && mflash_step_sel_ok_[static_cast<size_t>(hk_end)]) {
                                const size_t prev_sz = mflash_req_blks_.size();
                                probe_blks.clear();
                                bool ovf = false;
                                int prev_b = -1;
                                for (int t : mflash_step_sel_[static_cast<size_t>(hk_end)]) {
                                    const int b = t >> MFlashKvStore::kBlockShift;
                                    if (b == prev_b || b < 0 || b >= cap) continue;
                                    prev_b = b;
                                    if (mflash_blk_seen_[static_cast<size_t>(b)] == ep_g) continue;
                                    mflash_blk_seen_[static_cast<size_t>(b)] = ep_g;
                                    probe_blks.push_back(b);
                                    if (static_cast<int>(prev_sz + probe_blks.size()) > max_hot_blks) { ovf = true; break; }
                                }
                                if (ovf) {
                                    for (int b : probe_blks) mflash_blk_seen_[static_cast<size_t>(b)] = 0u;
                                    break;
                                }
                                mflash_req_blks_.insert(mflash_req_blks_.end(), probe_blks.begin(), probe_blks.end());
                                ++hk_end;
                            }
                            kv_mflash_.prefetch_blocks(mf_kvi, mflash_req_blks_.data(), static_cast<int>(mflash_req_blks_.size()), pool_);
                            pool_->parallel_steal(hk_end - hk_beg, 1, [&](int o0, int o1) {
                                alignas(64) float acc[3][128];
                                for (int o = o0; o < o1; ++o) {
                                    const int hkv = hk_beg + o;
                                    float m[3] = {sink_buf_[hkv * 3 + 0], sink_buf_[hkv * 3 + 1], sink_buf_[hkv * 3 + 2]};
                                    float sum_e[3] = {1.0f, 1.0f, 1.0f};
                                    std::memset(acc, 0, sizeof(acc));
                                    for (int p : mflash_step_sel_[static_cast<size_t>(hkv)]) attend_gqa3(hkv, p, m, sum_e, acc);
                                    finalize_gqa3(hkv, sum_e, acc);
                                }
                            });
                            hk_beg = hk_end;
                            continue;
                        }
                    }
                    const int hkv = hk_beg++;
                    alignas(64) float acc[3][128];
                    float m[3] = {sink_buf_[hkv * 3 + 0], sink_buf_[hkv * 3 + 1], sink_buf_[hkv * 3 + 2]};
                    float sum_e[3] = {1.0f, 1.0f, 1.0f};
                    std::memset(acc, 0, sizeof(acc));
                    if (mflash_step_sel_ok_[static_cast<size_t>(hkv)]) {
                        const auto & sel = mflash_step_sel_[static_cast<size_t>(hkv)];
                        mflash_for_each_token_slice(mf_kvi, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                            [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_gqa3(hkv, sel[static_cast<size_t>(i)], m, sum_e, acc); });
                    } else {
                        for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                            const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                            kv_mflash_.prefetch_block_range(mf_kvi, b0, b1, pool_);
                            const int t0 = b0 << MFlashKvStore::kBlockShift;
                            const int t1 = std::min(p_end, b1 << MFlashKvStore::kBlockShift);
                            for (int p = t0; p < t1; ++p) attend_gqa3(hkv, p, m, sum_e, acc);
                        }
                    }
                    finalize_gqa3(hkv, sum_e, acc);
                }
            }
        } else {
            const int n_blks_seq = (p_end + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
            if (p_len < 512 && n_blks_seq <= max_hot_blks) {
                kv_mflash_.prefetch_block_range(mf_kvi, 0, n_blks_seq, pool_);
                pool_->parallel_steal(Hkv, 1, [&](int k0, int k1) {
                    alignas(64) float acc[3][128];
                    for (int hkv = k0; hkv < k1; ++hkv) {
                        float m[3] = {sink_buf_[hkv * 3 + 0], sink_buf_[hkv * 3 + 1], sink_buf_[hkv * 3 + 2]};
                        float sum_e[3] = {1.0f, 1.0f, 1.0f};
                        std::memset(acc, 0, sizeof(acc));
                        for (int p = 0; p < p_end; ++p) attend_gqa3(hkv, p, m, sum_e, acc);
                        finalize_gqa3(hkv, sum_e, acc);
                    }
                });
            } else if (n_blks_seq <= max_hot_blks) {
                kv_mflash_.prefetch_block_range(mf_kvi, 0, n_blks_seq, pool_);
                constexpr int kMaxSplits = 9;
                const int n_splits = (p_len <= 2048) ? 3 : std::min(kMaxSplits, std::max(3, (p_len + 1023) / 1024));
                const int chunk_sz = (p_len <= 2048)
                    ? ((p_len + n_splits - 1) / n_splits)
                    : (((p_len + n_splits - 1) / n_splits + 511) & ~511);
                const int actual_splits = (p_len + chunk_sz - 1) / chunk_sz;
                struct PartialGqa { float m[3]; float sum_e[3]; alignas(64) float acc[3][128]; };
                std::vector<PartialGqa> partials(static_cast<size_t>(Hkv * actual_splits));
                pool_->parallel_steal(Hkv * actual_splits, 1, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const int hkv = t / actual_splits;
                        const int sp  = t % actual_splits;
                        const int p_lo = sp * chunk_sz;
                        const int p_hi = std::min(p_end, p_lo + chunk_sz);
                        auto & pt = partials[static_cast<size_t>(t)];
                        if (sp == 0) {
                            pt.m[0] = sink_buf_[hkv * 3 + 0]; pt.m[1] = sink_buf_[hkv * 3 + 1]; pt.m[2] = sink_buf_[hkv * 3 + 2];
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 1.0f;
                        } else {
                            pt.m[0] = pt.m[1] = pt.m[2] = -1e30f;
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 0.0f;
                        }
                        std::memset(pt.acc, 0, sizeof(pt.acc));
                        for (int p = p_lo; p < p_hi; ++p) attend_gqa3(hkv, p, pt.m, pt.sum_e, pt.acc);
                    }
                });
                for (int hkv = 0; hkv < Hkv; ++hkv) {
                    for (int g = 0; g < 3; ++g) {
                        float max_m = -1e30f;
                        for (int sp = 0; sp < actual_splits; ++sp) max_m = std::max(max_m, partials[static_cast<size_t>(hkv * actual_splits + sp)].m[g]);
                        alignas(64) float out_acc[128] = {};
                        float total_e = 0.0f;
                        for (int sp = 0; sp < actual_splits; ++sp) {
                            const auto & pt = partials[static_cast<size_t>(hkv * actual_splits + sp)];
                            if (pt.sum_e[g] <= 0.0f) continue;
                            const float w = fast_exp_neg(pt.m[g] - max_m);
                            total_e += pt.sum_e[g] * w;
                            for (int i = 0; i < 128; ++i) out_acc[i] += pt.acc[g][i] * w;
                        }
                        const int h = hkv * 3 + g;
                        const float inv_s = 1.0f / std::max(1e-30f, total_e);
                        float * out_h = attn_out_.data() + h * 128;
                        const float * gate_h = gate_buf_.data() + h * 128;
                        for (int i = 0; i < 128; ++i) out_h[i] = (out_acc[i] * inv_s) * fast_sigmoidf(gate_h[i]);
                    }
                }
            } else {
                struct HeadState { float m[3]; float sum_e[3]; alignas(64) float acc[3][128]; };
                std::vector<HeadState> st(static_cast<size_t>(Hkv));
                for (int hkv = 0; hkv < Hkv; ++hkv) {
                    st[static_cast<size_t>(hkv)].m[0] = sink_buf_[hkv * 3 + 0];
                    st[static_cast<size_t>(hkv)].m[1] = sink_buf_[hkv * 3 + 1];
                    st[static_cast<size_t>(hkv)].m[2] = sink_buf_[hkv * 3 + 2];
                    st[static_cast<size_t>(hkv)].sum_e[0] = st[static_cast<size_t>(hkv)].sum_e[1] = st[static_cast<size_t>(hkv)].sum_e[2] = 1.0f;
                    std::memset(st[static_cast<size_t>(hkv)].acc, 0, sizeof(st[static_cast<size_t>(hkv)].acc));
                }
                for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                    const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                    kv_mflash_.prefetch_block_range(mf_kvi, b0, b1, pool_);
                    const int t0 = b0 << MFlashKvStore::kBlockShift;
                    const int t1 = std::min(p_end, b1 << MFlashKvStore::kBlockShift);
                    pool_->parallel_steal(Hkv, 1, [&](int k0, int k1) {
                        for (int hkv = k0; hkv < k1; ++hkv) {
                            auto & s = st[static_cast<size_t>(hkv)];
                            for (int p = t0; p < t1; ++p) attend_gqa3(hkv, p, s.m, s.sum_e, s.acc);
                        }
                    });
                }
                for (int hkv = 0; hkv < Hkv; ++hkv) finalize_gqa3(hkv, st[static_cast<size_t>(hkv)].sum_e, st[static_cast<size_t>(hkv)].acc);
            }
        }
    }

    // TARKH-MFlashKV-Edge batched prefill / spec-verify attention for global layers (0-ULP bit-exact!).
    void run_attn_batch_mflash(int il, int mf_kvi, const PhysLayer & L, int pos0, int B, int logits_from, bool has_binkv_att) {
        const int H = cfg_.n_head;
        const int Hkv = cfg_.n_head_kv;
        const int D = cfg_.n_head_dim;
        const int G = H / Hkv;
        const int extent = cfg_.n_rel_extent;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
        const int max_hot_blks = kv_mflash_.hot_blocks();
        const int total_kv = pos0 + B;
        const int n_blks_all = (total_kv + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;

        if (G != 3 || D != 128 || H > 32) {
            const int bph_g = D / 32;
            auto attend_p_gen = [&](int b, int h, int hkv, int p, float & m, float & sum_e, float * acc) {
                const int cur_p_b = pos0 + b;
                const float * qh = b_q_[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * D;
                const float * rh = b_rel_[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * cfg_.n_rel;
                const BlockQ8_0 * kp = kv_mflash_.k_ptr_resident(mf_kvi, p, hkv);
                const BlockQ8_0 * vp = kv_mflash_.v8_ptr_resident(mf_kvi, p, hkv);
                float sc = dot_q8_0_f32_1r(D, kp, qh) * inv_sqrt_d;
                const int dist = cur_p_b - p;
                if (dist < extent) sc += dot_f32_1r(cfg_.n_rel, rh, L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel);
                float w = 0.0f;
                if (sc > m) {
                    const float rescale = fast_exp_neg(m - sc);
                    sum_e = sum_e * rescale + 1.0f;
                    for (int i = 0; i < D; ++i) acc[i] *= rescale;
                    m = sc; w = 1.0f;
                } else if (sc > m - 14.0f) {
                    w = fast_exp_neg(sc - m);
                    sum_e += w;
                }
                if (w > 0.0f) {
                    for (int kb = 0; kb < bph_g; ++kb) {
                        const float dv = fp16_to_fp32(vp[kb].d) * w;
                        const int8_t * qs = vp[kb].qs;
                        float * dst = acc + static_cast<size_t>(kb) * 32;
                        for (int i = 0; i < 32; ++i) dst[i] += dv * static_cast<float>(qs[i]);
                    }
                }
            };
            auto finalize_bh = [&](int b, int h, float sum_e, const float * acc) {
                const float inv_s = 1.0f / sum_e;
                float * out_h = b_attn_out_[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * D;
                const float * gate_h = b_gate_[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * D;
                for (int i = 0; i < D; ++i) out_h[i] = (acc[i] * inv_s) * fast_sigmoidf(gate_h[i]);
            };
            const int binkv_min_seq = mflash_blk_select_
                ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
                : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
            const bool use_bk_small = (has_binkv_att && B <= 16 && opts_.kv_sparse_k > 0 &&
                                       total_kv >= binkv_min_seq);
            if (use_bk_small) {
                const int n_tasks = B * H;
                if (static_cast<int>(mflash_batch_sel_.size()) < n_tasks) mflash_batch_sel_.resize(static_cast<size_t>(n_tasks));
                mflash_batch_sel_ok_.assign(static_cast<size_t>(n_tasks), 0u);
                const auto & bk = binkv_[static_cast<size_t>(il)];
                pool_->parallel_steal(n_tasks, 1, [&](int i0, int i1) {
                    for (int idx = i0; idx < i1; ++idx) {
                        const int b = idx / H, h = idx % H, hkv = h / G;
                        const int cur_p_b = pos0 + b;
                        if ((cur_p_b + 1) < binkv_min_seq) continue;
                        BinKvQueryQ8 q_bk;
                        binkv_encode_query_q8(b_q_[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * D, D, q_bk, opts_.kv_binkv_q4);
                        const bool ok_s = mflash_blk_select_
                            ? binkv_select_topk_blocks16(bk.head_bits(hkv), bk.head_meta(hkv), q_bk, bk.n_words, cur_p_b + 1, opts_.kv_sparse_k, mflash_batch_sel_[static_cast<size_t>(idx)])
                            : binkv_select_topk_tokens(bk.head_bits(hkv), bk.head_meta(hkv), q_bk, bk.n_words, cur_p_b + 1, opts_.kv_sparse_k, mflash_batch_sel_[static_cast<size_t>(idx)]);
                        if (ok_s) mflash_batch_sel_ok_[static_cast<size_t>(idx)] = 1u;
                    }
                });
                bool all_ok = true;
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                for (int idx = 0; idx < n_tasks; ++idx) {
                    if (!mflash_batch_sel_ok_[static_cast<size_t>(idx)]) { all_ok = false; break; }
                    const auto & sel = mflash_batch_sel_[static_cast<size_t>(idx)];
                    mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
                }
                if (all_ok && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                    kv_mflash_.prefetch_blocks(mf_kvi, mflash_req_blks_.data(), static_cast<int>(mflash_req_blks_.size()), pool_);
                    pool_->parallel_steal(n_tasks, 1, [&](int i0, int i1) {
                        std::vector<float> acc(static_cast<size_t>(D));
                        for (int idx = i0; idx < i1; ++idx) {
                            const int b = idx / H, h = idx % H;
                            float m = b_sink_[static_cast<size_t>(b)][static_cast<size_t>(h)], sum_e = 1.0f;
                            std::fill(acc.begin(), acc.end(), 0.0f);
                            for (int p : mflash_batch_sel_[static_cast<size_t>(idx)]) attend_p_gen(b, h, h / G, p, m, sum_e, acc.data());
                            finalize_bh(b, h, sum_e, acc.data());
                        }
                    });
                } else {
                    std::vector<float> acc(static_cast<size_t>(D));
                    for (int idx = 0; idx < n_tasks; ++idx) {
                        const int b = idx / H, h = idx % H;
                        const int cur_p_b = pos0 + b;
                        float m = b_sink_[static_cast<size_t>(b)][static_cast<size_t>(h)], sum_e = 1.0f;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        if (mflash_batch_sel_ok_[static_cast<size_t>(idx)]) {
                            const auto & sel = mflash_batch_sel_[static_cast<size_t>(idx)];
                            mflash_for_each_token_slice(mf_kvi, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                [&](int j0, int j1) { for (int j = j0; j < j1; ++j) attend_p_gen(b, h, h / G, sel[static_cast<size_t>(j)], m, sum_e, acc.data()); });
                        } else {
                            const int nb_b = (cur_p_b + 1 + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                            for (int b0 = 0; b0 < nb_b; b0 += max_hot_blks) {
                                const int b1 = std::min(nb_b, b0 + max_hot_blks);
                                kv_mflash_.prefetch_block_range(mf_kvi, b0, b1, pool_);
                                const int t0 = b0 << MFlashKvStore::kBlockShift;
                                const int t1 = std::min(cur_p_b + 1, b1 << MFlashKvStore::kBlockShift);
                                for (int p = t0; p < t1; ++p) attend_p_gen(b, h, h / G, p, m, sum_e, acc.data());
                            }
                        }
                        finalize_bh(b, h, sum_e, acc.data());
                    }
                }
            } else if (n_blks_all <= max_hot_blks) {
                kv_mflash_.prefetch_block_range(mf_kvi, 0, n_blks_all, pool_);
                pool_->parallel_steal(B * H, 1, [&](int i0, int i1) {
                    std::vector<float> acc(static_cast<size_t>(D));
                    for (int idx = i0; idx < i1; ++idx) {
                        const int b = idx / H, h = idx % H;
                        float m = b_sink_[static_cast<size_t>(b)][static_cast<size_t>(h)], sum_e = 1.0f;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        for (int p = 0; p <= pos0 + b; ++p) attend_p_gen(b, h, h / G, p, m, sum_e, acc.data());
                        finalize_bh(b, h, sum_e, acc.data());
                    }
                });
            } else {
                std::vector<float> all_m(static_cast<size_t>(B * H));
                std::vector<float> all_se(static_cast<size_t>(B * H), 1.0f);
                std::vector<float> all_acc(static_cast<size_t>(B * H) * static_cast<size_t>(D), 0.0f);
                for (int b = 0; b < B; ++b)
                    for (int h = 0; h < H; ++h)
                        all_m[static_cast<size_t>(b * H + h)] = b_sink_[static_cast<size_t>(b)][static_cast<size_t>(h)];
                for (int b0 = 0; b0 < n_blks_all; b0 += max_hot_blks) {
                    const int b1 = std::min(n_blks_all, b0 + max_hot_blks);
                    kv_mflash_.prefetch_block_range(mf_kvi, b0, b1, pool_);
                    const int t0 = b0 << MFlashKvStore::kBlockShift;
                    const int t1 = std::min(total_kv, b1 << MFlashKvStore::kBlockShift);
                    pool_->parallel_steal(B * H, 1, [&](int i0, int i1) {
                        for (int idx = i0; idx < i1; ++idx) {
                            const int b = idx / H, h = idx % H;
                            const int pe = std::min(t1, pos0 + b + 1);
                            float * acc_p = all_acc.data() + static_cast<size_t>(idx) * D;
                            for (int p = t0; p < pe; ++p) attend_p_gen(b, h, h / G, p, all_m[static_cast<size_t>(idx)], all_se[static_cast<size_t>(idx)], acc_p);
                        }
                    });
                }
                for (int b = 0; b < B; ++b)
                    for (int h = 0; h < H; ++h)
                        finalize_bh(b, h, all_se[static_cast<size_t>(b * H + h)], all_acc.data() + static_cast<size_t>(b * H + h) * D);
            }
            return;
        }

        // Fast GQA-3x (D=128, H<=32) MFlashKV Batched Attention!
        constexpr int kTokTile = 4;
        static_assert((kBinKvPrefillBlk % kTokTile) == 0, "kBinKvPrefillBlk must be divisible by kTokTile");
        constexpr int kTilesPerBkBlk = kBinKvPrefillBlk / kTokTile;
        const int n_btiles = (B + kTokTile - 1) / kTokTile;

        auto attend_tile_pos = [&](int hkv, int b0, int nb, int pos_p,
                                   const BlockQ8_0 (&qq)[kTokTile][3][4],
                                   const float (&qdq)[kTokTile][3][4],
                                   const float * const (&rh)[kTokTile][3],
                                   float (&m)[kTokTile][3], float (&sum_e)[kTokTile][3],
                                   float (&acc)[kTokTile][3][128]) {
            const BlockQ8_0 * kp = kv_mflash_.k_ptr_resident(mf_kvi, pos_p, hkv);
            const BlockQ8_0 * vp = kv_mflash_.v8_ptr_resident(mf_kvi, pos_p, hkv);
            for (int u = 0; u < nb; ++u) {
                const int cur_p_u = pos0 + b0 + u;
                if (pos_p > cur_p_u) continue;
                float s0, s1, s2;
                dot_q8_0_q8_0_4blk_3q(kp, qq[u][0], qq[u][1], qq[u][2], qdq[u][0], qdq[u][1], qdq[u][2], s0, s1, s2);
                const int dist = cur_p_u - pos_p;
                if (dist < extent) {
                    const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
                    s0 += dot_f32_1r(cfg_.n_rel, rh[u][0], rb);
                    s1 += dot_f32_1r(cfg_.n_rel, rh[u][1], rb);
                    s2 += dot_f32_1r(cfg_.n_rel, rh[u][2], rb);
                }
                if ((s0 <= m[u][0] - 14.0f) & (s1 <= m[u][1] - 14.0f) & (s2 <= m[u][2] - 14.0f)) continue;
                float w[3] = {0.0f, 0.0f, 0.0f};
                const float sc[3] = {s0, s1, s2};
                for (int g = 0; g < 3; ++g) {
                    if (sc[g] > m[u][g]) {
                        const float rescale = fast_exp_neg(m[u][g] - sc[g]);
                        sum_e[u][g] = sum_e[u][g] * rescale + 1.0f;
                        if (rescale != 1.0f) {
                            for (int i = 0; i < 128; ++i) acc[u][g][i] *= rescale;
                        }
                        m[u][g] = sc[g];
                        w[g] = 1.0f;
                    } else if (sc[g] > m[u][g] - 14.0f) {
                        const float wg = fast_exp_neg(sc[g] - m[u][g]);
                        sum_e[u][g] += wg;
                        w[g] = wg;
                    }
                }
                accum_q8_0_v_3q(acc[u][0], acc[u][1], acc[u][2], vp, w[0], w[1], w[2]);
            }
        };

        auto init_tile = [&](int hkv, int b0, int nb,
                             BlockQ8_0 (&qq)[kTokTile][3][4], float (&qdq)[kTokTile][3][4],
                             const float * (&rh)[kTokTile][3],
                             float (&m)[kTokTile][3], float (&sum_e)[kTokTile][3],
                             float (&acc)[kTokTile][3][128]) {
            for (int u = 0; u < nb; ++u) {
                const int b = b0 + u;
                for (int g = 0; g < 3; ++g) {
                    const int h = hkv * 3 + g;
                    quantize_q8_0(b_q_[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * 128, qq[u][g], 128);
                    for (int kb = 0; kb < 4; ++kb) qdq[u][g][kb] = fp16_to_fp32(qq[u][g][kb].d) * inv_sqrt_d;
                    rh[u][g] = b_rel_[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * cfg_.n_rel;
                    m[u][g] = b_sink_[static_cast<size_t>(b)][static_cast<size_t>(h)];
                    sum_e[u][g] = 1.0f;
                }
            }
            std::memset(acc, 0, sizeof(float) * static_cast<size_t>(nb) * 3 * 128);
        };

        auto finalize_tile = [&](int hkv, int b0, int nb,
                                 const float (&sum_e)[kTokTile][3], const float (&acc)[kTokTile][3][128]) {
            for (int u = 0; u < nb; ++u) {
                const int b = b0 + u;
                for (int g = 0; g < 3; ++g) {
                    const int h = hkv * 3 + g;
                    const float inv_s = 1.0f / sum_e[u][g];
                    float * out_h = b_attn_out_[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * 128;
                    const float * gate_h = b_gate_[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * 128;
                    for (int i = 0; i < 128; ++i) out_h[i] = (acc[u][g][i] * inv_s) * fast_sigmoidf(gate_h[i]);
                }
            }
        };

        const bool use_binkv_prefill = (has_binkv_att && opts_.kv_sparse_k > 0 && B > 16 &&
                                        total_kv > (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k));
        const bool use_batch_binkv   = (!use_binkv_prefill && has_binkv_att && B <= 16 && opts_.kv_sparse_k > 0 &&
                                        total_kv > (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k));
        const bool exact_last_tok    = (logits_from < B);

        if (use_binkv_prefill) {
            const int n_bk_blocks = (B + kBinKvPrefillBlk - 1) / kBinKvPrefillBlk;
            const int n_slots = n_bk_blocks * Hkv;
            if (static_cast<int>(b_binkv_sel_.size()) < n_slots) b_binkv_sel_.resize(static_cast<size_t>(n_slots));
            b_binkv_active_.assign(static_cast<size_t>(n_slots), 0u);
            const auto & bk = binkv_[static_cast<size_t>(il)];
            const int nw = bk.n_words;
            auto run_bk_sel = [&](int task0, int task1) {
                for (int task = task0; task < task1; ++task) {
                    const int blk_i = task / Hkv;
                    const int hkv   = task % Hkv;
                    const int t0    = blk_i * kBinKvPrefillBlk;
                    const int t1    = std::min(B, t0 + kBinKvPrefillBlk);
                    const int nb_b  = t1 - t0;
                    const int bk_len_block = pos0 + t0;
                    auto q_ptr = [&](int dt, int g) -> const float * {
                        return b_q_[static_cast<size_t>(t0 + dt)].data() + static_cast<size_t>(hkv * 3 + g) * 128;
                    };
                    if (binkv_select_block_prefill(bk.head_bits(hkv), bk.head_meta(hkv), q_ptr,
                                                   nb_b, 3, 128, nw, bk_len_block,
                                                   opts_.kv_sparse_k, opts_.kv_binkv_q4,
                                                   b_binkv_sel_[static_cast<size_t>(task)],
                                                   kBinKvSink, kBinKvLocal,
                                                   (n_slots == 1) ? pool_ : nullptr,
                                                   /*block16_align=*/mflash_blk_select_)) {
                        b_binkv_active_[static_cast<size_t>(task)] = 1u;
                    }
                }
            };
            if (n_slots >= 2) pool_->parallel_steal(n_slots, 1, run_bk_sel);
            else run_bk_sel(0, n_slots);

            // Precompute exact_last_tok merged selection for the final tile (matches Full-RAM lines 4056-4074 0-ULP!)
            const int binkv_min_seq = mflash_blk_select_
                ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
                : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
            const bool need_exact_last = (exact_last_tok && total_kv >= binkv_min_seq);
            if (need_exact_last) {
                if (static_cast<int>(mflash_step_sel_.size()) < Hkv) mflash_step_sel_.resize(static_cast<size_t>(Hkv));
                mflash_step_sel_ok_.assign(static_cast<size_t>(Hkv), 0u);
                const int last_bt = n_btiles - 1;
                const int last_b0 = last_bt * kTokTile;
                const int last_nb = B - last_b0;
                const int last_blk = last_b0 / kBinKvPrefillBlk;
                const int last_t0_blk = last_blk * kBinKvPrefillBlk;
                pool_->parallel_steal(Hkv, 1, [&](int k0, int k1) {
                    BinKvQueryQ8 q_last[3];
                    for (int hkv = k0; hkv < k1; ++hkv) {
                        for (int g = 0; g < 3; ++g) {
                            binkv_encode_query_q8(b_q_[static_cast<size_t>(B - 1)].data() + static_cast<size_t>(hkv * 3 + g) * 128, 128, q_last[g], opts_.kv_binkv_q4);
                        }
                        auto & dst = mflash_step_sel_[static_cast<size_t>(hkv)];
                        const bool ok_l = mflash_blk_select_
                            ? binkv_select_topk_blocks16_group(bk.head_bits(hkv), bk.head_meta(hkv), q_last, 3, 128, nw, total_kv, opts_.kv_sparse_k, dst)
                            : binkv_select_topk_tokens_group(bk.head_bits(hkv), bk.head_meta(hkv), q_last, 3, 128, nw, total_kv, opts_.kv_sparse_k, dst);
                        if (ok_l) {
                            const int bk_slot = last_blk * Hkv + hkv;
                            if (last_nb > 1 && b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                dst.insert(dst.end(), sel_past.begin(), sel_past.end());
                                for (int s = pos0 + last_t0_blk; s < total_kv; ++s) dst.push_back(s);
                                std::sort(dst.begin(), dst.end());
                                dst.erase(std::unique(dst.begin(), dst.end()), dst.end());
                            }
                            mflash_step_sel_ok_[static_cast<size_t>(hkv)] = 1u;
                        }
                    }
                });
            }

            // Process per Block-16 so each block's KV working set fits cleanly in hot RAM!
            std::vector<int> probe_blks;
            const int blk_cap = static_cast<int>(mflash_blk_seen_.size());
            for (int blk_i = 0; blk_i < n_bk_blocks; ++blk_i) {
                const int t0_blk = blk_i * kBinKvPrefillBlk;
                const int t1_blk = std::min(B, t0_blk + kBinKvPrefillBlk);
                const int bt_lo = blk_i * kTilesPerBkBlk;
                const int bt_hi = std::min(n_btiles, (blk_i + 1) * kTilesPerBkBlk);
                const int n_bt_blk = bt_hi - bt_lo;
                const bool has_last_tile = (need_exact_last && bt_hi == n_btiles);

                auto add_hkv_blk_reqs = [&](int hkv, uint32_t ep, std::vector<int> & out, bool & is_sparse) {
                    const int bk_slot = blk_i * Hkv + hkv;
                    is_sparse = true;
                    const bool need_shared_tiles = (!has_last_tile) || (n_bt_blk > 1);
                    if (need_shared_tiles) {
                        if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                            const auto & sel = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                            mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, out);
                            mflash_add_block_range((pos0 + t0_blk) >> MFlashKvStore::kBlockShift,
                                                   ((pos0 + t1_blk - 1) >> MFlashKvStore::kBlockShift) + 1, ep, out);
                        } else {
                            is_sparse = false;
                        }
                    }
                    if (has_last_tile) {
                        if (mflash_step_sel_ok_[static_cast<size_t>(hkv)] != 0u) {
                            const auto & sel = mflash_step_sel_[static_cast<size_t>(hkv)];
                            mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, out);
                        } else {
                            is_sparse = false;
                        }
                    }
                };

                auto run_hkv_tile_resident = [&](int hkv, int bt) {
                    const int b0 = bt * kTokTile;
                    const int nb = std::min(kTokTile, B - b0);
                    const int p_max = pos0 + b0 + nb;
                    alignas(64) BlockQ8_0 qq[kTokTile][3][4];
                    alignas(64) float qdq[kTokTile][3][4];
                    const float * rh[kTokTile][3];
                    float m[kTokTile][3], sum_e[kTokTile][3];
                    alignas(64) float acc[kTokTile][3][128];
                    init_tile(hkv, b0, nb, qq, qdq, rh, m, sum_e, acc);
                    const int bk_slot = blk_i * Hkv + hkv;
                    if (need_exact_last && (b0 + nb == B) && mflash_step_sel_ok_[static_cast<size_t>(hkv)] != 0u) {
                        for (int p : mflash_step_sel_[static_cast<size_t>(hkv)]) attend_tile_pos(hkv, b0, nb, p, qq, qdq, rh, m, sum_e, acc);
                    } else if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                        for (int p : b_binkv_sel_[static_cast<size_t>(bk_slot)]) attend_tile_pos(hkv, b0, nb, p, qq, qdq, rh, m, sum_e, acc);
                        for (int p = pos0 + t0_blk; p < p_max; ++p) attend_tile_pos(hkv, b0, nb, p, qq, qdq, rh, m, sum_e, acc);
                    } else {
                        for (int p = 0; p < p_max; ++p) attend_tile_pos(hkv, b0, nb, p, qq, qdq, rh, m, sum_e, acc);
                    }
                    finalize_tile(hkv, b0, nb, sum_e, acc);
                };

                bool all_sparse = true;
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                for (int hkv = 0; hkv < Hkv; ++hkv) {
                    bool sp = true;
                    add_hkv_blk_reqs(hkv, ep, mflash_req_blks_, sp);
                    if (!sp) { all_sparse = false; break; }
                }

                if (all_sparse && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                    kv_mflash_.prefetch_blocks(mf_kvi, mflash_req_blks_.data(), static_cast<int>(mflash_req_blks_.size()), pool_);
                    pool_->parallel_steal(Hkv * n_bt_blk, 1, [&](int i0, int i1) {
                        for (int idx = i0; idx < i1; ++idx) {
                            run_hkv_tile_resident(idx / n_bt_blk, bt_lo + (idx % n_bt_blk));
                        }
                    });
                } else {
                    for (int hk_beg = 0; hk_beg < Hkv; ) {
                        const uint32_t ep_g = mflash_next_seen_epoch();
                        mflash_req_blks_.clear();
                        bool sp0 = true;
                        add_hkv_blk_reqs(hk_beg, ep_g, mflash_req_blks_, sp0);
                        if (sp0 && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                            int hk_end = hk_beg + 1;
                            while (hk_end < Hkv) {
                                const size_t prev_sz = mflash_req_blks_.size();
                                probe_blks.clear();
                                bool sp_next = true;
                                add_hkv_blk_reqs(hk_end, ep_g, probe_blks, sp_next);
                                if (!sp_next || static_cast<int>(prev_sz + probe_blks.size()) > max_hot_blks) {
                                    for (int b : probe_blks) {
                                        if (b >= 0 && b < blk_cap) mflash_blk_seen_[static_cast<size_t>(b)] = 0u;
                                    }
                                    break;
                                }
                                mflash_req_blks_.insert(mflash_req_blks_.end(), probe_blks.begin(), probe_blks.end());
                                ++hk_end;
                            }
                            kv_mflash_.prefetch_blocks(mf_kvi, mflash_req_blks_.data(), static_cast<int>(mflash_req_blks_.size()), pool_);
                            const int n_hk = hk_end - hk_beg;
                            pool_->parallel_steal(n_hk * n_bt_blk, 1, [&](int i0, int i1) {
                                for (int idx = i0; idx < i1; ++idx) {
                                    run_hkv_tile_resident(hk_beg + (idx / n_bt_blk), bt_lo + (idx % n_bt_blk));
                                }
                            });
                            hk_beg = hk_end;
                            continue;
                        }
                        const int hkv = hk_beg++;
                        const int bk_slot = blk_i * Hkv + hkv;
                        for (int bt = bt_lo; bt < bt_hi; ++bt) {
                            const int b0 = bt * kTokTile;
                            const int nb = std::min(kTokTile, B - b0);
                            const int p_max = pos0 + b0 + nb;
                            alignas(64) BlockQ8_0 qq[kTokTile][3][4];
                            alignas(64) float qdq[kTokTile][3][4];
                            const float * rh[kTokTile][3];
                            float m[kTokTile][3], sum_e[kTokTile][3];
                            alignas(64) float acc[kTokTile][3][128];
                            init_tile(hkv, b0, nb, qq, qdq, rh, m, sum_e, acc);
                            if (need_exact_last && (b0 + nb == B) && mflash_step_sel_ok_[static_cast<size_t>(hkv)] != 0u) {
                                const auto & sel = mflash_step_sel_[static_cast<size_t>(hkv)];
                                mflash_for_each_token_slice(mf_kvi, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                    [&](int j0, int j1) { for (int j = j0; j < j1; ++j) attend_tile_pos(hkv, b0, nb, sel[static_cast<size_t>(j)], qq, qdq, rh, m, sum_e, acc); });
                            } else if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                const auto & sel = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                mflash_for_each_token_slice(mf_kvi, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                    [&](int j0, int j1) { for (int j = j0; j < j1; ++j) attend_tile_pos(hkv, b0, nb, sel[static_cast<size_t>(j)], qq, qdq, rh, m, sum_e, acc); });
                                if (pos0 + t0_blk < p_max) {
                                    const int ba = (pos0 + t0_blk) >> MFlashKvStore::kBlockShift;
                                    const int bb = ((p_max - 1) >> MFlashKvStore::kBlockShift) + 1;
                                    for (int bl0 = ba; bl0 < bb; bl0 += max_hot_blks) {
                                        const int bl1 = std::min(bb, bl0 + max_hot_blks);
                                        kv_mflash_.prefetch_block_range(mf_kvi, bl0, bl1, pool_);
                                        const int p_lo = std::max(pos0 + t0_blk, bl0 << MFlashKvStore::kBlockShift);
                                        const int p_hi = std::min(p_max, bl1 << MFlashKvStore::kBlockShift);
                                        for (int p = p_lo; p < p_hi; ++p) attend_tile_pos(hkv, b0, nb, p, qq, qdq, rh, m, sum_e, acc);
                                    }
                                }
                            } else {
                                const int nb_p = (p_max + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                                for (int bl0 = 0; bl0 < nb_p; bl0 += max_hot_blks) {
                                    const int bl1 = std::min(nb_p, bl0 + max_hot_blks);
                                    kv_mflash_.prefetch_block_range(mf_kvi, bl0, bl1, pool_);
                                    const int p_lo = bl0 << MFlashKvStore::kBlockShift;
                                    const int p_hi = std::min(p_max, bl1 << MFlashKvStore::kBlockShift);
                                    for (int p = p_lo; p < p_hi; ++p) attend_tile_pos(hkv, b0, nb, p, qq, qdq, rh, m, sum_e, acc);
                                }
                            }
                            finalize_tile(hkv, b0, nb, sum_e, acc);
                        }
                    }
                }
            }
        } else if (use_batch_binkv) {
            const int n_tasks = Hkv * n_btiles;
            if (static_cast<int>(mflash_batch_sel_.size()) < n_tasks) mflash_batch_sel_.resize(static_cast<size_t>(n_tasks));
            mflash_batch_sel_ok_.assign(static_cast<size_t>(n_tasks), 0u);
            const auto & bk = binkv_[static_cast<size_t>(il)];
            const int nw = bk.n_words;
            const int binkv_min_seq = mflash_blk_select_
                ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
                : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
            pool_->parallel_steal(n_tasks, 1, [&](int i0, int i1) {
                static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                for (int idx = i0; idx < i1; ++idx) {
                    const int hkv = idx / n_btiles;
                    const int bt  = idx % n_btiles;
                    const int b0  = bt * kTokTile;
                    const int nb  = std::min(kTokTile, B - b0);
                    const int p_max = pos0 + b0 + nb;
                    if (p_max < binkv_min_seq) continue;
                    if (static_cast<int>(tl_q_bk.size()) < nb * 3) tl_q_bk.resize(static_cast<size_t>(nb * 3));
                    for (int u = 0; u < nb; ++u) {
                        for (int g = 0; g < 3; ++g) {
                            binkv_encode_query_q8(b_q_[static_cast<size_t>(b0 + u)].data() + static_cast<size_t>(hkv * 3 + g) * 128,
                                                  128, tl_q_bk[static_cast<size_t>(u * 3 + g)], opts_.kv_binkv_q4);
                        }
                    }
                    const bool ok_s = mflash_blk_select_
                        ? binkv_select_topk_blocks16_group(bk.head_bits(hkv), bk.head_meta(hkv), tl_q_bk.data(), nb * 3, 128, nw, p_max, opts_.kv_sparse_k, mflash_batch_sel_[static_cast<size_t>(idx)])
                        : binkv_select_topk_tokens_group(bk.head_bits(hkv), bk.head_meta(hkv), tl_q_bk.data(), nb * 3, 128, nw, p_max, opts_.kv_sparse_k, mflash_batch_sel_[static_cast<size_t>(idx)]);
                    if (ok_s) mflash_batch_sel_ok_[static_cast<size_t>(idx)] = 1u;
                }
            });
            bool all_ok = true;
            const uint32_t ep = mflash_next_seen_epoch();
            mflash_req_blks_.clear();
            for (int idx = 0; idx < n_tasks; ++idx) {
                if (!mflash_batch_sel_ok_[static_cast<size_t>(idx)]) { all_ok = false; break; }
                const auto & sel = mflash_batch_sel_[static_cast<size_t>(idx)];
                mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
            }
            if (all_ok && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                kv_mflash_.prefetch_blocks(mf_kvi, mflash_req_blks_.data(), static_cast<int>(mflash_req_blks_.size()), pool_);
                pool_->parallel_steal(n_tasks, 1, [&](int i0, int i1) {
                    alignas(64) BlockQ8_0 qq[kTokTile][3][4];
                    alignas(64) float qdq[kTokTile][3][4];
                    const float * rh[kTokTile][3];
                    float m[kTokTile][3], sum_e[kTokTile][3];
                    alignas(64) float acc[kTokTile][3][128];
                    for (int idx = i0; idx < i1; ++idx) {
                        const int hkv = idx / n_btiles, bt = idx % n_btiles;
                        const int b0 = bt * kTokTile, nb = std::min(kTokTile, B - b0);
                        init_tile(hkv, b0, nb, qq, qdq, rh, m, sum_e, acc);
                        for (int p : mflash_batch_sel_[static_cast<size_t>(idx)]) attend_tile_pos(hkv, b0, nb, p, qq, qdq, rh, m, sum_e, acc);
                        finalize_tile(hkv, b0, nb, sum_e, acc);
                    }
                });
            } else {
                for (int idx = 0; idx < n_tasks; ++idx) {
                    const int hkv = idx / n_btiles, bt = idx % n_btiles;
                    const int b0 = bt * kTokTile, nb = std::min(kTokTile, B - b0);
                    const int p_max = pos0 + b0 + nb;
                    alignas(64) BlockQ8_0 qq[kTokTile][3][4];
                    alignas(64) float qdq[kTokTile][3][4];
                    const float * rh[kTokTile][3];
                    float m[kTokTile][3], sum_e[kTokTile][3];
                    alignas(64) float acc[kTokTile][3][128];
                    init_tile(hkv, b0, nb, qq, qdq, rh, m, sum_e, acc);
                    if (mflash_batch_sel_ok_[static_cast<size_t>(idx)]) {
                        const auto & sel = mflash_batch_sel_[static_cast<size_t>(idx)];
                        mflash_for_each_token_slice(mf_kvi, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                            [&](int j0, int j1) { for (int j = j0; j < j1; ++j) attend_tile_pos(hkv, b0, nb, sel[static_cast<size_t>(j)], qq, qdq, rh, m, sum_e, acc); });
                    } else {
                        const int nb_p = (p_max + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                        for (int bl0 = 0; bl0 < nb_p; bl0 += max_hot_blks) {
                            const int bl1 = std::min(nb_p, bl0 + max_hot_blks);
                            kv_mflash_.prefetch_block_range(mf_kvi, bl0, bl1, pool_);
                            const int p_lo = bl0 << MFlashKvStore::kBlockShift;
                            const int p_hi = std::min(p_max, bl1 << MFlashKvStore::kBlockShift);
                            for (int p = p_lo; p < p_hi; ++p) attend_tile_pos(hkv, b0, nb, p, qq, qdq, rh, m, sum_e, acc);
                        }
                    }
                    finalize_tile(hkv, b0, nb, sum_e, acc);
                }
            }
        } else if (n_blks_all <= max_hot_blks) {
            kv_mflash_.prefetch_block_range(mf_kvi, 0, n_blks_all, pool_);
            pool_->parallel_steal(Hkv * n_btiles, 1, [&](int i0, int i1) {
                alignas(64) BlockQ8_0 qq[kTokTile][3][4];
                alignas(64) float qdq[kTokTile][3][4];
                const float * rh[kTokTile][3];
                float m[kTokTile][3], sum_e[kTokTile][3];
                alignas(64) float acc[kTokTile][3][128];
                for (int idx = i0; idx < i1; ++idx) {
                    const int hkv = idx / n_btiles, bt = idx % n_btiles;
                    const int b0 = bt * kTokTile, nb = std::min(kTokTile, B - b0);
                    const int p_max = pos0 + b0 + nb;
                    init_tile(hkv, b0, nb, qq, qdq, rh, m, sum_e, acc);
                    for (int p = 0; p < p_max; ++p) attend_tile_pos(hkv, b0, nb, p, qq, qdq, rh, m, sum_e, acc);
                    finalize_tile(hkv, b0, nb, sum_e, acc);
                }
            });
        } else {
            // Dense prefill exceeding hot_blocks: outer KV block tiles (0-ULP bit-exact!)
            struct TileQ { alignas(64) BlockQ8_0 qq[kTokTile][3][4]; alignas(64) float qdq[kTokTile][3][4]; const float * rh[kTokTile][3]; };
            struct TileSt { float m[kTokTile][3]; float sum_e[kTokTile][3]; alignas(64) float acc[kTokTile][3][128]; };
            const int n_tasks = Hkv * n_btiles;
            std::vector<TileQ> tq(static_cast<size_t>(n_tasks));
            std::vector<TileSt> tst(static_cast<size_t>(n_tasks));
            pool_->parallel_steal(n_tasks, 1, [&](int i0, int i1) {
                for (int idx = i0; idx < i1; ++idx) {
                    const int hkv = idx / n_btiles, bt = idx % n_btiles;
                    const int b0 = bt * kTokTile, nb = std::min(kTokTile, B - b0);
                    init_tile(hkv, b0, nb, tq[static_cast<size_t>(idx)].qq, tq[static_cast<size_t>(idx)].qdq,
                              tq[static_cast<size_t>(idx)].rh, tst[static_cast<size_t>(idx)].m,
                              tst[static_cast<size_t>(idx)].sum_e, tst[static_cast<size_t>(idx)].acc);
                }
            });
            for (int bl0 = 0; bl0 < n_blks_all; bl0 += max_hot_blks) {
                const int bl1 = std::min(n_blks_all, bl0 + max_hot_blks);
                kv_mflash_.prefetch_block_range(mf_kvi, bl0, bl1, pool_);
                const int p_lo = bl0 << MFlashKvStore::kBlockShift;
                const int p_hi = std::min(total_kv, bl1 << MFlashKvStore::kBlockShift);
                pool_->parallel_steal(n_tasks, 1, [&](int i0, int i1) {
                    for (int idx = i0; idx < i1; ++idx) {
                        const int hkv = idx / n_btiles, bt = idx % n_btiles;
                        const int b0 = bt * kTokTile, nb = std::min(kTokTile, B - b0);
                        const int p_end_tile = std::min(p_hi, pos0 + b0 + nb);
                        if (p_lo >= p_end_tile) continue;
                        auto & q = tq[static_cast<size_t>(idx)];
                        auto & s = tst[static_cast<size_t>(idx)];
                        for (int p = p_lo; p < p_end_tile; ++p) attend_tile_pos(hkv, b0, nb, p, q.qq, q.qdq, q.rh, s.m, s.sum_e, s.acc);
                    }
                });
            }
            for (int idx = 0; idx < n_tasks; ++idx) {
                const int hkv = idx / n_btiles, bt = idx % n_btiles;
                const int b0 = bt * kTokTile, nb = std::min(kTokTile, B - b0);
                finalize_tile(hkv, b0, nb, tst[static_cast<size_t>(idx)].sum_e, tst[static_cast<size_t>(idx)].acc);
            }
        }
    }

    std::vector<float> tmp_embd_, cur_, last_hidden_, inp_sa_, ffn_inp_, prelude_cur_;
    std::vector<std::vector<float>> blocks_, prelude_blocks_, bank_, mix_states_;
    std::vector<std::vector<float>> msg_, msg_tmp_, attn_in_;
    std::vector<BlockQ8_0> x_q8_[3], wo_q8_, moe_act_q8_;
    std::vector<BlockQ8_0> ctrl_q8_[3], ctrl_h_q8_[3];
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<PreQ8_0_64> x_pre_q8_, moe_dn_pre_q8_;
    std::vector<float> moe_x_rot_;
    std::vector<TmacLut64> x_tmac_gu_, moe_dn_tmac_;
    std::vector<float> q_buf_, gate_buf_, k_buf_, v_buf_, rel_buf_, sink_buf_, k_dyn_, v_dyn_, attn_out_;
    std::vector<float> router_logits_, ctrl_in_[3], ctrl_h_[3], moe_dn_tmp_, logits_;

    static constexpr int kMaxBatch = 384;
    static constexpr int kMaxVerifyBatch = 24;
    static constexpr int kGqaSplitThreshold = 512;
    static constexpr float kGqaDecodeCutoff = 9.5f;
    bool batch_alloc_ = false;
    int batch_cap_ = 0;
    std::vector<ShortConvSnapshot> verify_snaps_;
    std::vector<std::vector<float>> batch_logits_, batch_hidden_, chunk_hidden_;
    std::vector<std::vector<float>> b_cur_, b_inp_sa_, b_ffn_inp_, b_prelude_cur_;
    std::vector<std::vector<std::vector<float>>> b_blocks_, b_prelude_blocks_, b_bank_, b_msg_, b_attn_in_;
    std::vector<std::vector<BlockQ8_0>> b_x_q8_[3], b_wo_q8_, b_ctrl_q8_[3], b_ctrl_h_q8_[3];
    std::vector<std::vector<PreQ8_0_32>> b_x_pre32_[3], b_wo_pre32_;
    std::vector<std::vector<BlockQ8_K>> b_x_q8k_;
    std::vector<std::vector<PreQ8_0_64>> b_x_pre_q8_, b_x_pre64_[3], b_wo_pre64_;
    std::vector<BlockQ8_0> b_moe_act_q8_;
    std::vector<PreQ8_0_64> b_moe_dn_pre_q8_;
    std::vector<std::vector<float>> b_moe_x_rot_;
    std::vector<std::vector<TmacLut64>> b_x_tmac_gu_;
    std::vector<TmacLut64> b_moe_dn_tmac_;
    std::vector<float> b_moe_dn_tmp_;
    int df2_n_taps_ = 0;
    std::vector<int> df2_tap_slot_;
    std::vector<float> df2_last_tap_, df2_batch_taps_;
    std::vector<std::vector<float>> b_q_, b_gate_, b_k_, b_v_, b_rel_, b_sink_, b_k_dyn_, b_v_dyn_, b_attn_out_;
    std::vector<std::vector<float>> b_router_, b_ctrl_in_[3], b_ctrl_h_[3];

    void ensure_batch_state(int req_B = 128) {
        const int want_cap = std::min(kMaxBatch, std::max(128, req_B));
        if (batch_alloc_ && batch_cap_ >= want_cap) return;
        batch_alloc_ = true;
        batch_cap_ = want_cap;
        const int E = cfg_.n_embd;
        const int n_kv_dim = cfg_.n_head_kv * cfg_.n_head_dim;
        const int n_q_dim  = cfg_.n_head * cfg_.n_head_dim;
        const int max_k = std::max(8, cfg_.n_expert_used);

        b_cur_.assign(want_cap, std::vector<float>(E));
        b_inp_sa_.assign(want_cap, std::vector<float>(E));
        b_ffn_inp_.assign(want_cap, std::vector<float>(E));
        b_prelude_cur_.assign(want_cap, std::vector<float>(E));
        const int max_blocks = std::max(10, cfg_.n_layer_phys / std::max(1, cfg_.attn_res_block_size) + 4);
        b_blocks_.assign(want_cap, std::vector<std::vector<float>>(static_cast<size_t>(max_blocks), std::vector<float>(E)));
        b_prelude_blocks_.assign(want_cap, std::vector<std::vector<float>>(static_cast<size_t>(max_blocks), std::vector<float>(E)));
        b_bank_.assign(want_cap, std::vector<std::vector<float>>(static_cast<size_t>(max_blocks), std::vector<float>(E)));
        b_msg_.assign(want_cap, std::vector<std::vector<float>>(4, std::vector<float>(E)));
        b_attn_in_.assign(want_cap, std::vector<std::vector<float>>(3, std::vector<float>(E)));

        auto resize_2d = [](auto & vv, size_t outer, size_t inner) {
            vv.clear();
            vv.resize(outer);
            for (auto & v : vv) v.resize(inner);
        };
        for (int j = 0; j < 3; ++j) {
            resize_2d(b_ctrl_in_[j], want_cap, static_cast<size_t>(2 * E));
            resize_2d(b_ctrl_h_[j], want_cap, static_cast<size_t>(cfg_.loop_gate_rank));
            resize_2d(b_x_q8_[j], want_cap, static_cast<size_t>(std::max(1, E / 32)));
            if (!tarkh_mode_) {
                resize_2d(b_x_pre32_[j], want_cap, static_cast<size_t>(std::max(1, E / 32)));
                resize_2d(b_ctrl_q8_[j], want_cap, static_cast<size_t>(std::max(1, (2 * E) / 32)));
                resize_2d(b_ctrl_h_q8_[j], want_cap, static_cast<size_t>(std::max(1, cfg_.loop_gate_rank / 32)));
            }
        }
        resize_2d(b_wo_q8_, want_cap, static_cast<size_t>(std::max(1, n_q_dim / 32)));
        if (!tarkh_mode_) {
            resize_2d(b_wo_pre32_, want_cap, static_cast<size_t>(std::max(1, n_q_dim / 32)));
            resize_2d(b_x_q8k_, want_cap, static_cast<size_t>(std::max(1, E / 256)));
            resize_2d(b_x_pre_q8_, want_cap, static_cast<size_t>(std::max(1, E / 64)));
            for (int j = 0; j < 3; ++j) resize_2d(b_x_pre64_[j], want_cap, static_cast<size_t>(std::max(1, E / 64)));
            resize_2d(b_wo_pre64_, want_cap, static_cast<size_t>(std::max(1, n_q_dim / 64)));
            b_moe_act_q8_.resize(static_cast<size_t>(want_cap) * max_k * std::max(1, cfg_.n_ff_exp / 32));
            b_moe_dn_pre_q8_.resize(static_cast<size_t>(want_cap) * max_k * std::max(1, cfg_.n_ff_exp / 64));
            resize_2d(b_moe_x_rot_, want_cap, static_cast<size_t>(E));
            resize_2d(b_x_tmac_gu_, want_cap, static_cast<size_t>(std::max(1, E / 64)));
            b_moe_dn_tmac_.resize(static_cast<size_t>(want_cap) * max_k * std::max(1, cfg_.n_ff_exp / 64));
        }
        b_moe_dn_tmp_.resize(static_cast<size_t>(want_cap) * max_k * E);

        b_q_.assign(want_cap, std::vector<float>(n_q_dim));
        b_gate_.assign(want_cap, std::vector<float>(n_q_dim));
        b_k_.assign(want_cap, std::vector<float>(n_kv_dim));
        b_v_.assign(want_cap, std::vector<float>(n_kv_dim));
        b_rel_.assign(want_cap, std::vector<float>(cfg_.n_head * cfg_.n_rel));
        b_sink_.assign(want_cap, std::vector<float>(cfg_.n_head));
        b_k_dyn_.assign(want_cap, std::vector<float>(cfg_.n_conv * cfg_.n_head_kv));
        b_v_dyn_.assign(want_cap, std::vector<float>(cfg_.n_conv * cfg_.n_head_kv));
        b_attn_out_.assign(want_cap, std::vector<float>(n_q_dim));
        b_router_.assign(want_cap, std::vector<float>(cfg_.n_expert));

        if (tarkh_mode_) {
            b_tarkh_moe_gu_.assign(want_cap, std::vector<float>(static_cast<size_t>(2) * cfg_.n_ff_exp));
            b_tarkh_moe_act_.assign(want_cap, std::vector<float>(static_cast<size_t>(cfg_.n_ff_exp)));
            b_tarkh_ctrl_g_.assign(want_cap, std::vector<float>(static_cast<size_t>(E)));
            b_tarkh_ctrl_f_.assign(want_cap, std::vector<float>(static_cast<size_t>(E)));
            // Lazy-allocated to n_out at lm_head time (1 slot during prefill = 0.8 MiB vs 102 MiB eager!)
            b_tarkh_logits_buf_.clear();
            b_tarkh_xq_cache_.resize(want_cap);
            b_tarkh_xq_moe_.resize(want_cap);
            b_tarkh_exp_xqs_.resize(want_cap);
        }
    }

    // Release temporary >128 prefill batch buffers immediately after prefill so decode has 0 extra RAM!
    void release_prefill_batch_excess() {
        if (!batch_alloc_ || batch_cap_ <= 128) return;
        batch_alloc_ = false;
        batch_cap_ = 0;
        b_blocks_.clear(); b_blocks_.shrink_to_fit();
        b_prelude_blocks_.clear(); b_prelude_blocks_.shrink_to_fit();
        b_bank_.clear(); b_bank_.shrink_to_fit();
        b_moe_dn_tmp_.clear(); b_moe_dn_tmp_.shrink_to_fit();
    }

    void apply_control_qkv_tarkh_batch(const PhysLayer & L, int B) {
        const int E = cfg_.n_embd;
        // Tarkh-Turbo v16.10: Parallelize the 3 independent Q/K/V loop controls in 1 single barrier (9 -> 1 barrier/layer!)
        auto run_j = [&](int j0, int j1) {
            static thread_local std::vector<float> tl_g, tl_f;
            const size_t need = static_cast<size_t>(B) * static_cast<size_t>(E);
            if (tl_g.size() < need) { tl_g.resize(need); tl_f.resize(need); }
            const float * in_ptrs[kMaxBatch];
            float * h_ptrs[kMaxBatch];
            const float * h_const[kMaxBatch];
            float * g_ptrs[kMaxBatch];
            float * f_ptrs[kMaxBatch];
            for (int b = 0; b < B; ++b) {
                g_ptrs[b] = tl_g.data() + static_cast<size_t>(b) * E;
                f_ptrs[b] = tl_f.data() + static_cast<size_t>(b) * E;
            }
            for (int j = j0; j < j1; ++j) {
                for (int b = 0; b < B; ++b) {
                    rms_norm(b_ctrl_in_[j][b].data(),     b_attn_in_[b][j].data(), nullptr, E, 1e-6f);
                    rms_norm(b_ctrl_in_[j][b].data() + E, b_msg_[b][j].data(),     nullptr, E, 1e-6f);
                    in_ptrs[b] = b_ctrl_in_[j][b].data();
                    h_ptrs[b]  = b_ctrl_h_[j][b].data();
                    h_const[b] = b_ctrl_h_[j][b].data();
                }
                L.f_loop_down[j].matmul_batch_f32(in_ptrs, B, h_ptrs, nullptr);
                L.f_loop_gain[j].matmul_batch_f32(h_const, B, g_ptrs, nullptr);
                L.f_loop_forget[j].matmul_batch_f32(h_const, B, f_ptrs, nullptr);
                for (int b = 0; b < B; ++b) {
                    float * dst = b_attn_in_[b][j].data();
                    const float * ms = b_msg_[b][j].data();
                    const float * gp = g_ptrs[b];
                    const float * fp = f_ptrs[b];
                    for (int i = 0; i < E; ++i) {
                        const float g = fast_tanhf(gp[i]);
                        const float f = fast_tanhf(fp[i]);
                        dst[i] = (1.0f - f) * dst[i] + g * ms[i];
                    }
                }
            }
        };
        if (pool_ && pool_->n_threads() > 1) pool_->parallel_steal(3, 1, run_j);
        else run_j(0, 3);
    }

    void apply_control_mlp_tarkh_batch(const PhysLayer & L, int B) {
        const int E = cfg_.n_embd;
        const float * in_ptrs[kMaxBatch];
        float * h_ptrs[kMaxBatch];
        const float * h_const[kMaxBatch];
        float * g_ptrs[kMaxBatch];
        float * f_ptrs[kMaxBatch];
        for (int b = 0; b < B; ++b) {
            rms_norm(b_ctrl_in_[0][b].data(),     b_cur_[b].data(),    nullptr, E, 1e-6f);
            rms_norm(b_ctrl_in_[0][b].data() + E, b_msg_[b][3].data(), nullptr, E, 1e-6f);
            in_ptrs[b] = b_ctrl_in_[0][b].data();
            h_ptrs[b]  = b_ctrl_h_[0][b].data();
            h_const[b] = b_ctrl_h_[0][b].data();
            g_ptrs[b]  = b_tarkh_ctrl_g_[static_cast<size_t>(b)].data();
            f_ptrs[b]  = b_tarkh_ctrl_f_[static_cast<size_t>(b)].data();
        }
        L.f_loop_down[3].matmul_batch_f32(in_ptrs, B, h_ptrs, pool_);
        L.f_loop_gain[3].matmul_batch_f32(h_const, B, g_ptrs, pool_);
        L.f_loop_forget[3].matmul_batch_f32(h_const, B, f_ptrs, pool_);
        for (int b = 0; b < B; ++b) {
            float * dst = b_cur_[b].data();
            const float * ms = b_msg_[b][3].data();
            const float * gp = g_ptrs[b];
            const float * fp = f_ptrs[b];
            for (int i = 0; i < E; ++i) {
                const float g = fast_tanhf(gp[i]);
                const float f = fast_tanhf(fp[i]);
                dst[i] = (1.0f - f) * dst[i] + g * ms[i];
            }
        }
    }

    void apply_control_qkv_batch(const PhysLayer & L, int B) {
        const int E = cfg_.n_embd;
        const int R = cfg_.loop_gate_rank;
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < 3; ++j) {
                rms_norm(b_ctrl_in_[j][b].data(),     b_attn_in_[b][j].data(), nullptr, E, 1e-6f);
                rms_norm(b_ctrl_in_[j][b].data() + E, b_msg_[b][j].data(),     nullptr, E, 1e-6f);
                quantize_q8_0(b_ctrl_in_[j][b].data(), b_ctrl_q8_[j][b].data(), 2 * E);
            }
        }
        const BlockQ8_0 * q8_ptrs[3][kMaxBatch];
        float * h_ptrs[3][kMaxBatch];
        for (int j = 0; j < 3; ++j) {
            for (int b = 0; b < B; ++b) {
                q8_ptrs[j][b] = b_ctrl_q8_[j][b].data();
                h_ptrs[j][b]  = b_ctrl_h_[j][b].data();
            }
        }
        pool_->parallel_steal(3 * R, 8, [&](int r0, int r1) {
            int r = r0;
            while (r < r1) {
                const int j = r / R;
                const int off = j * R;
                const int e = std::min(r1, off + R);
                matvec_rows_batch(L.loop_down[j]->type, L.loop_down[j]->data, L.loop_down[j]->row_bytes(),
                                  2 * E, r - off, e - off, nullptr, q8_ptrs[j], nullptr, B, h_ptrs[j]);
                r = e;
            }
        });
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < 3; ++j) quantize_q8_0(b_ctrl_h_[j][b].data(), b_ctrl_h_q8_[j][b].data(), R);
        }
        pool_->parallel_steal(3 * E, 128, [&](int r0, int r1) {
            alignas(64) float g_tmp[128];
            alignas(64) float f_tmp[128];
            int r = r0;
            while (r < r1) {
                const int j = r / E;
                const int off = j * E;
                const int e = std::min(r1, off + E);
                const int i0 = r - off;
                const int i1 = e - off;
                for (int b = 0; b < B; ++b) {
                    if (R == 64 && L.loop_gain[j]->type == TensorType::Q8_0) {
                        matvec_q8_0_k64(L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(), i0, i1, b_ctrl_h_q8_[j][b].data(), g_tmp - i0);
                    } else if (R == 64 && L.loop_gain[j]->type == TensorType::Q4_0) {
                        matvec_q4_0_k64(L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(), i0, i1, b_ctrl_h_q8_[j][b].data(), g_tmp - i0);
                    } else {
                        matvec_rows(L.loop_gain[j]->type, L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(),
                                    R, i0, i1, nullptr, b_ctrl_h_q8_[j][b].data(), nullptr, g_tmp - i0);
                    }
                    if (R == 64 && L.loop_forget[j]->type == TensorType::Q8_0) {
                        matvec_q8_0_k64(L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(), i0, i1, b_ctrl_h_q8_[j][b].data(), f_tmp - i0);
                    } else if (R == 64 && L.loop_forget[j]->type == TensorType::Q4_0) {
                        matvec_q4_0_k64(L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(), i0, i1, b_ctrl_h_q8_[j][b].data(), f_tmp - i0);
                    } else {
                        matvec_rows(L.loop_forget[j]->type, L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(),
                                    R, i0, i1, nullptr, b_ctrl_h_q8_[j][b].data(), nullptr, f_tmp - i0);
                    }
                    float * dst = b_attn_in_[b][j].data();
                    const float * ms = b_msg_[b][j].data();
                    for (int i = 0; i < i1 - i0; ++i) {
                        const float g = fast_tanhf(g_tmp[i]);
                        const float f = fast_tanhf(f_tmp[i]);
                        dst[i0 + i] = (1.0f - f) * dst[i0 + i] + g * ms[i0 + i];
                    }
                }
                r = e;
            }
        });
    }

    void apply_control_mlp_batch(const PhysLayer & L, int B) {
        const int E = cfg_.n_embd;
        const int R = cfg_.loop_gate_rank;
        const BlockQ8_0 * q8_ptrs[kMaxBatch];
        float * h_ptrs[kMaxBatch];
        for (int b = 0; b < B; ++b) {
            rms_norm(b_ctrl_in_[0][b].data(),     b_cur_[b].data(),    nullptr, E, 1e-6f);
            rms_norm(b_ctrl_in_[0][b].data() + E, b_msg_[b][3].data(), nullptr, E, 1e-6f);
            quantize_q8_0(b_ctrl_in_[0][b].data(), b_ctrl_q8_[0][b].data(), 2 * E);
            q8_ptrs[b] = b_ctrl_q8_[0][b].data();
            h_ptrs[b]  = b_ctrl_h_[0][b].data();
        }
        pool_->parallel_steal(R, 8, [&](int r0, int r1) {
            matvec_rows_batch(L.loop_down[3]->type, L.loop_down[3]->data, L.loop_down[3]->row_bytes(),
                              2 * E, r0, r1, nullptr, q8_ptrs, nullptr, B, h_ptrs);
        });
        for (int b = 0; b < B; ++b) quantize_q8_0(b_ctrl_h_[0][b].data(), b_ctrl_h_q8_[0][b].data(), R);
        pool_->parallel_steal(E, 128, [&](int r0, int r1) {
            alignas(64) float g_tmp[128];
            alignas(64) float f_tmp[128];
            for (int b = 0; b < B; ++b) {
                if (R == 64 && L.loop_gain[3]->type == TensorType::Q8_0) {
                    matvec_q8_0_k64(L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(), r0, r1, b_ctrl_h_q8_[0][b].data(), g_tmp - r0);
                } else if (R == 64 && L.loop_gain[3]->type == TensorType::Q4_0) {
                    matvec_q4_0_k64(L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(), r0, r1, b_ctrl_h_q8_[0][b].data(), g_tmp - r0);
                } else {
                    matvec_rows(L.loop_gain[3]->type, L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(),
                                R, r0, r1, nullptr, b_ctrl_h_q8_[0][b].data(), nullptr, g_tmp - r0);
                }
                if (R == 64 && L.loop_forget[3]->type == TensorType::Q8_0) {
                    matvec_q8_0_k64(L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(), r0, r1, b_ctrl_h_q8_[0][b].data(), f_tmp - r0);
                } else if (R == 64 && L.loop_forget[3]->type == TensorType::Q4_0) {
                    matvec_q4_0_k64(L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(), r0, r1, b_ctrl_h_q8_[0][b].data(), f_tmp - r0);
                } else {
                    matvec_rows(L.loop_forget[3]->type, L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(),
                                R, r0, r1, nullptr, b_ctrl_h_q8_[0][b].data(), nullptr, f_tmp - r0);
                }
                float * dst = b_cur_[b].data();
                const float * ms = b_msg_[b][3].data();
                for (int i = 0; i < r1 - r0; ++i) {
                    const float g = fast_tanhf(g_tmp[i]);
                    const float f = fast_tanhf(f_tmp[i]);
                    dst[r0 + i] = (1.0f - f) * dst[r0 + i] + g * ms[r0 + i];
                }
            }
        });
    }

    void step_batch_chunk_impl(const int32_t * tokens, int B, int logits_from, bool draft_mode, int loopfill_passes = 3) {
        ensure_batch_state(B);
        pool_->adapt_for_batch(B);
        pool_->begin_active();

        const int E = cfg_.n_embd;
        const int H = cfg_.n_head;
        const int Hkv = cfg_.n_head_kv;
        const int D = cfg_.n_head_dim;
        const int G = H / Hkv;
        const int F = cfg_.n_ff_exp;
        const int C = cfg_.n_conv;
        const int n_kv_dim = Hkv * D;
        const int n_q_dim  = H * D;
        PagedKvStore & cur_kv = draft_mode ? draft_kv_ : kv_;
        int & cur_pos = draft_mode ? draft_pos_ : pos_;
        if (cur_pos + B > max_ctx_) {
            pool_->end_active();
            throw std::runtime_error("Inkling2Engine::step_batch: context length exceeded max_ctx");
        }
        ensure_kv_capacity(cur_pos + B, draft_mode);
        auto & ck = draft_mode ? draft_conv_k_ : conv_k_;
        auto & cv = draft_mode ? draft_conv_v_ : conv_v_;
        auto & ca = draft_mode ? draft_conv_attn_ : conv_attn_;
        auto & cf = draft_mode ? draft_conv_ffn_ : conv_ffn_;
        const int n_layer_run = draft_mode ? cfg_.n_layer_phys : cfg_.n_layer;
        const int pos0 = cur_pos;
        const bool save_snaps = (!draft_mode && logits_from == 0 && B <= kMaxVerifyBatch);
        if (save_snaps) {
            verify_B_ = B;
            if (static_cast<int>(verify_snaps_.size()) < B) {
                verify_snaps_.resize(static_cast<size_t>(B));
                for (int b = 0; b < B; ++b) {
                    verify_snaps_[b].conv_k.resize(cfg_.n_layer);
                    verify_snaps_[b].conv_v.resize(cfg_.n_layer);
                    verify_snaps_[b].conv_attn.resize(cfg_.n_layer);
                    verify_snaps_[b].conv_ffn.resize(cfg_.n_layer);
                }
            }
            if (static_cast<int>(verify_swa_backup_.size()) < B) {
                verify_swa_backup_.resize(static_cast<size_t>(B));
                for (int b = 0; b < B; ++b) {
                    verify_swa_backup_[b].resize(static_cast<size_t>(cfg_.n_layer));
                }
            }
            for (int b = 0; b < B; ++b) {
                verify_snaps_[b].pos = pos0 + b + 1;
                for (int il = 0; il < cfg_.n_layer; ++il) verify_swa_backup_[b][il].valid = false;
            }
        }

        float taus[kMaxBatch];
        for (int b = 0; b < B; ++b) {
            taus[b] = 1.0f + cfg_.log_scale_alpha *
                std::log(std::max(1.0f, static_cast<float>(pos0 + b + 1) / static_cast<float>(cfg_.log_scale_floor)));
            if (tarkh_mode_) {
                tarkh_embed_row(tokens[b], tmp_embd_.data());
            } else {
                dequant_row(*tok_embd_, tokens[b], tmp_embd_.data());
            }
            rms_norm(b_cur_[b].data(), tmp_embd_.data(), tok_norm_, E, cfg_.rms_eps);
        }

        int n_blocks = 0;
        int prelude_n_blocks = 0;
        int bank_start = 0;
        int bank_count = 0;
        const int n_loop_core = (!draft_mode && cfg_.n_loop_pass > 1) ? (cfg_.loop_core_end - cfg_.loop_core_start) : 0;
        const bool is_prefill_chunk = (!draft_mode && !save_snaps && B >= 32);

        for (int il = 0; il < n_layer_run; ++il) {
            if (is_prefill_chunk && prefill_cancel_fn_ && prefill_cancel_fn_(prefill_cancel_ctx_)) {
                prefill_cancelled_ = true;
                pool_->end_active();
                if (il > 0) {
                    // ShortConv & SWA ring states were mutated in-place for layers 0..il-1:
                    // reset cleanly so zero partial recurrent state can leak into future requests.
                    reset_state();
                    prefill_state_reset_ = true;
                }
                return;
            }
            const int ip = draft_mode ? il : cfg_.loop_layer(il);
            const PhysLayer & L = layers_[ip];
            const bool is_swa = draft_mode ? phys_is_swa_[ip] : cfg_.is_swa[il];
            // Tarkh v2.5 Opt-In LoopFill (arXiv:2611.19649): on bulk prefill chunks [64..P-128),
            // skip later loop passes (Pass 2 for loopfill_passes==2 [-25%L], Pass 1+2 for loopfill_passes==1 [-50%L])
            // by copying the last executed loop pass's KV + BinKV + ShortConv states.
            if (loopfill_passes > 0 && loopfill_passes < cfg_.n_loop_pass && !draft_mode && n_loop_core > 0 &&
                il >= cfg_.loop_core_start + loopfill_passes * n_loop_core &&
                il < cfg_.loop_core_start + cfg_.n_loop_pass * n_loop_core) {
                const int src_il = cfg_.loop_core_start + (loopfill_passes - 1) * n_loop_core +
                                   ((il - cfg_.loop_core_start) % n_loop_core);
                const bool layer_mflash_lf = (use_mflash_kv_ && !is_swa);
                const int cap_lf = cur_kv.cap(il);
                const int bph_lf = D / 32;
                const bool has_bk_lf = (!is_swa && il < static_cast<int>(binkv_.size()) &&
                                        binkv_[il].enabled() && binkv_[src_il].enabled());
                if (layer_mflash_lf) {
                    const int dst_kvi = full_kv_idx_[static_cast<size_t>(il)];
                    const int src_kvi = full_kv_idx_[static_cast<size_t>(src_il)];
                    for (int b = 0; b < B; ++b) {
                        kv_mflash_.copy_token_across_layers(dst_kvi, src_kvi, pos0 + b);
                        if (has_bk_lf) binkv_[il].copy_token_from(pos0 + b, binkv_[src_il]);
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        const int slot = (pos0 + b) % cap_lf;
                        cur_kv.ensure_slot(il, slot);
                        for (int h = 0; h < Hkv; ++h) {
                            std::memcpy(cur_kv.k_ptr(il, slot, h), cur_kv.k_ptr(src_il, slot, h),
                                        static_cast<size_t>(bph_lf) * sizeof(BlockQ8_0));
                            std::memcpy(cur_kv.v_ptr(il, slot, h), cur_kv.v_ptr(src_il, slot, h),
                                        static_cast<size_t>(bph_lf) * sizeof(BlockQ8_0));
                        }
                        if (has_bk_lf) binkv_[il].copy_token_from(pos0 + b, binkv_[src_il]);
                    }
                }
                ck[il] = ck[src_il];
                cv[il] = cv[src_il];
                ca[il] = ca[src_il];
                cf[il] = cf[src_il];
                if (df2_n_taps_ > 0 && il < static_cast<int>(df2_tap_slot_.size()) && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                    const size_t stride = static_cast<size_t>(df2_n_taps_) * static_cast<size_t>(E);
                    if (df2_batch_taps_.size() < static_cast<size_t>(B) * stride) {
                        df2_batch_taps_.resize(static_cast<size_t>(B) * stride);
                    }
                    const size_t sl_off = static_cast<size_t>(df2_tap_slot_[static_cast<size_t>(il)]) * static_cast<size_t>(E);
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(df2_batch_taps_.data() + static_cast<size_t>(b) * stride + sl_off,
                                    b_cur_[b].data(), static_cast<size_t>(E) * sizeof(float));
                    }
                }
                continue;
            }
            int K = effective_k_for_layer(il, ip, draft_mode);
            bool has_msg = false;

            if (n_loop_core > 0 && ip >= cfg_.loop_core_start && ip < cfg_.loop_core_end) {
                const int pass = (il - cfg_.loop_core_start) / n_loop_core;
                if (ip == cfg_.loop_core_start) {
                    if (pass == 0) {
                        prelude_n_blocks = n_blocks;
                        for (int b = 0; b < B; ++b) {
                            for (int bi = 0; bi < n_blocks; ++bi) b_prelude_blocks_[b][bi] = b_blocks_[b][bi];
                            b_prelude_cur_[b] = b_cur_[b];
                        }
                    } else {
                        bank_start = prelude_n_blocks + 1;
                        bank_count = n_blocks - bank_start;
                        for (int b = 0; b < B; ++b) {
                            for (int bi = 0; bi < bank_count; ++bi) b_bank_[b][bi] = b_blocks_[b][bank_start + bi];
                            b_bank_[b][bank_count] = b_cur_[b];
                            for (int bi = 0; bi < prelude_n_blocks; ++bi) b_blocks_[b][bi] = b_prelude_blocks_[b][bi];
                            b_cur_[b] = b_prelude_cur_[b];
                        }
                        n_blocks = prelude_n_blocks;
                    }
                }
                if (pass > 0) {
                    has_msg = true;
                    const int row = 2 * (ip - cfg_.loop_core_start);
                    for (int b = 0; b < B; ++b) {
                        mix_multi(b_bank_[b].data(), bank_count + 1,
                                  loop_res_query_ + static_cast<size_t>(row) * E, 2, msg_tmp_);
                        b_msg_[b][0] = msg_tmp_[0];
                        b_msg_[b][3] = msg_tmp_[1];
                        mix_multi(b_bank_[b].data(), bank_count + 1,
                                  loop_kv_res_query_ + static_cast<size_t>(row) * E, 2, msg_tmp_);
                        b_msg_[b][1] = msg_tmp_[0];
                        b_msg_[b][2] = msg_tmp_[1];
                    }
                }
            }

            for (int b = 0; b < B; ++b) {
                b_inp_sa_[b] = b_cur_[b];
                if (L.attn_res_query) {
                    const float * ptrs[32];
                    for (int bi = 0; bi < n_blocks; ++bi) ptrs[bi] = b_blocks_[b][bi].data();
                    ptrs[n_blocks] = b_cur_[b].data();
                    const int nq = is_swa ? 1 : 3;
                    mix_multi_ptrs(ptrs, n_blocks + 1, L.attn_res_query, nq, b_attn_in_[b]);
                    if (is_swa && has_msg) {
                        std::memcpy(b_attn_in_[b][1].data(), b_attn_in_[b][0].data(), static_cast<size_t>(E) * sizeof(float));
                        std::memcpy(b_attn_in_[b][2].data(), b_attn_in_[b][0].data(), static_cast<size_t>(E) * sizeof(float));
                    }
                } else {
                    std::memcpy(b_attn_in_[b][0].data(), b_cur_[b].data(), static_cast<size_t>(E) * sizeof(float));
                    if (!is_swa || has_msg) {
                        std::memcpy(b_attn_in_[b][1].data(), b_cur_[b].data(), static_cast<size_t>(E) * sizeof(float));
                        std::memcpy(b_attn_in_[b][2].data(), b_cur_[b].data(), static_cast<size_t>(E) * sizeof(float));
                    }
                }
            }

            if (has_msg) {
                if (tarkh_mode_) apply_control_qkv_tarkh_batch(L, B);
                else            apply_control_qkv_batch(L, B);
            }

            const bool shared_qkv_in = is_swa && !has_msg;
            float * q_ptrs[kMaxBatch], * g_ptrs[kMaxBatch], * k_ptrs[kMaxBatch], * v_ptrs[kMaxBatch], * r_ptrs[kMaxBatch];
            float * sink_ptrs[kMaxBatch], * kdyn_ptrs[kMaxBatch], * vdyn_ptrs[kMaxBatch];
            for (int b = 0; b < B; ++b) {
                if (is_swa && has_msg) {
                    for (int j = 0; j < 3; ++j) rms_norm(b_attn_in_[b][j].data(), b_attn_in_[b][j].data(), L.attn_norm, E, cfg_.rms_eps);
                } else if (is_swa) {
                    rms_norm(b_attn_in_[b][0].data(), b_attn_in_[b][0].data(), L.attn_norm, E, cfg_.rms_eps);
                } else {
                    rms_norm(b_attn_in_[b][0].data(), b_attn_in_[b][0].data(), L.attn_q_norm, E, cfg_.rms_eps);
                    rms_norm(b_attn_in_[b][1].data(), b_attn_in_[b][1].data(), L.attn_k_norm, E, cfg_.rms_eps);
                    rms_norm(b_attn_in_[b][2].data(), b_attn_in_[b][2].data(), L.attn_v_norm, E, cfg_.rms_eps);
                }
                q_ptrs[b] = b_q_[b].data();
                g_ptrs[b] = b_gate_[b].data();
                k_ptrs[b] = b_k_[b].data();
                v_ptrs[b] = b_v_[b].data();
                r_ptrs[b] = b_rel_[b].data();
                sink_ptrs[b] = b_sink_[b].data();
                kdyn_ptrs[b] = b_k_dyn_[b].data();
                vdyn_ptrs[b] = b_v_dyn_[b].data();
            }

            if (tarkh_mode_) {
                const float * q_in[kMaxBatch], * k_in[kMaxBatch], * v_in[kMaxBatch];
                for (int b = 0; b < B; ++b) {
                    q_in[b] = b_attn_in_[b][0].data();
                    k_in[b] = shared_qkv_in ? q_in[b] : b_attn_in_[b][1].data();
                    v_in[b] = shared_qkv_in ? q_in[b] : b_attn_in_[b][2].data();
                }
                int cache_src = -1;
                int cache_rot = -1;
                const uint32_t * cache_sig = nullptr;
                const void * cache_perm = nullptr;
                auto run_tarkh_batch = [&](const inkling2_tarkh_detail::TarkhLinear & M,
                                          int src_id, const float * const * xs, float * const * ys) {
                    if (M.uses_a8()) {
                        const bool need_2d = M.needs_tvq2d();
                        const bool need_hbcq = M.needs_hbcq();
                        if (cache_src != src_id || cache_rot != M.rot_in ||
                            cache_sig != M.sign_in_bits || cache_perm != M.perm_in_ptr) {
                            for (int b = 0; b < B; ++b) {
                                qc::tarkh::quantize_a8_tvq(xs[b], M.K, M.rot_in, M.sign_in_bits,
                                                          M.perm_in_ptr, M.perm_in_is_u16, need_2d,
                                                          b_tarkh_xq_cache_[static_cast<size_t>(b)], need_hbcq);
                            }
                            cache_src = src_id;
                            cache_rot = M.rot_in;
                            cache_sig = M.sign_in_bits;
                            cache_perm = M.perm_in_ptr;
                        } else {
                            if (need_2d) {
                                for (int b = 0; b < B; ++b) {
                                    qc::tarkh::ensure_tvq2d(b_tarkh_xq_cache_[static_cast<size_t>(b)]);
                                }
                            }
                            if (need_hbcq) {
                                for (int b = 0; b < B; ++b) {
                                    qc::tarkh::ensure_hbcq_lut(b_tarkh_xq_cache_[static_cast<size_t>(b)]);
                                }
                            }
                        }
                        M.matmul_batch_preq(b_tarkh_xq_cache_.data(), xs, B, ys, pool_);
                    } else {
                        M.matmul_batch_f32(xs, B, ys, pool_);
                    }
                };
                const int k_src_id = shared_qkv_in ? 0 : 1;
                const int v_src_id = shared_qkv_in ? 0 : 2;
                // Tarkh-Turbo v16.10: Single-barrier Fused Batched Q+Gate+Rel+K+V TVQ projection (-192 barriers/rd!)
                const bool can_fuse_qkv5 = pool_ && pool_->n_threads() > 1 && B <= kMaxBatch &&
                    L.f_wq.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wgate.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wrel.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wk.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wv.kind == qc::tarkh::StorageKind::TarkhVQ &&
                    L.f_wq.rot_in == L.f_wgate.rot_in && L.f_wq.rot_in == L.f_wrel.rot_in &&
                    L.f_wq.sign_in_bits == L.f_wgate.sign_in_bits && L.f_wq.sign_in_bits == L.f_wrel.sign_in_bits &&
                    L.f_wq.perm_in_ptr == L.f_wgate.perm_in_ptr && L.f_wq.perm_in_ptr == L.f_wrel.perm_in_ptr &&
                    (!shared_qkv_in || (
                        L.f_wq.rot_in == L.f_wk.rot_in && L.f_wq.rot_in == L.f_wv.rot_in &&
                        L.f_wq.sign_in_bits == L.f_wk.sign_in_bits && L.f_wq.sign_in_bits == L.f_wv.sign_in_bits &&
                        L.f_wq.perm_in_ptr == L.f_wk.perm_in_ptr && L.f_wq.perm_in_ptr == L.f_wv.perm_in_ptr));
                if (can_fuse_qkv5) {
                    const bool q_2d = L.f_wq.needs_tvq2d() || L.f_wgate.needs_tvq2d() || L.f_wrel.needs_tvq2d() ||
                                      (shared_qkv_in && (L.f_wk.needs_tvq2d() || L.f_wv.needs_tvq2d()));
                    static thread_local std::vector<qc::tarkh::QuantInputA8> xq_k_b, xq_v_b;
                    if (!shared_qkv_in) {
                        if (static_cast<int>(xq_k_b.size()) < B) xq_k_b.resize(static_cast<size_t>(B));
                        if (static_cast<int>(xq_v_b.size()) < B) xq_v_b.resize(static_cast<size_t>(B));
                    }
                    auto * xq_k_ptr = xq_k_b.data();
                    auto * xq_v_ptr = xq_v_b.data();
                    const int n_q_tasks = shared_qkv_in ? B : (3 * B);
                    pool_->parallel_steal(n_q_tasks, 1, [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            const int grp = shared_qkv_in ? 0 : (t / B);
                            const int b   = shared_qkv_in ? t : (t % B);
                            if (grp == 0) {
                                qc::tarkh::quantize_a8_tvq(q_in[b], L.f_wq.K, L.f_wq.rot_in, L.f_wq.sign_in_bits,
                                                          L.f_wq.perm_in_ptr, L.f_wq.perm_in_is_u16, q_2d,
                                                          b_tarkh_xq_cache_[static_cast<size_t>(b)]);
                            } else if (grp == 1) {
                                qc::tarkh::quantize_a8_tvq(k_in[b], L.f_wk.K, L.f_wk.rot_in, L.f_wk.sign_in_bits,
                                                          L.f_wk.perm_in_ptr, L.f_wk.perm_in_is_u16, L.f_wk.needs_tvq2d(),
                                                          xq_k_ptr[static_cast<size_t>(b)]);
                            } else {
                                qc::tarkh::quantize_a8_tvq(v_in[b], L.f_wv.K, L.f_wv.rot_in, L.f_wv.sign_in_bits,
                                                          L.f_wv.perm_in_ptr, L.f_wv.perm_in_is_u16, L.f_wv.needs_tvq2d(),
                                                          xq_v_ptr[static_cast<size_t>(b)]);
                            }
                        }
                    });
                    const qc::tarkh::QuantInputA8 * xq_q = b_tarkh_xq_cache_.data();
                    const qc::tarkh::QuantInputA8 * xq_k = shared_qkv_in ? xq_q : xq_k_ptr;
                    const qc::tarkh::QuantInputA8 * xq_v = shared_qkv_in ? xq_q : xq_v_ptr;
                    const int n0 = L.f_wq.N;
                    const int n1 = n0 + L.f_wgate.N;
                    const int n2 = n1 + L.f_wrel.N;
                    const int n3 = n2 + L.f_wk.N;
                    const int n4 = n3 + L.f_wv.N;
                    pool_->parallel_steal(n4, 64, [&](int r0, int r1) {
                        if (r0 < n0) qc::tarkh::matmul_batch_q8(L.f_wq.tvq, xq_q, B, q_ptrs, nullptr, r0, std::min(r1, n0));
                        if (r1 > n0 && r0 < n1) qc::tarkh::matmul_batch_q8(L.f_wgate.tvq, xq_q, B, g_ptrs, nullptr, std::max(0, r0 - n0), std::min(L.f_wgate.N, r1 - n0));
                        if (r1 > n1 && r0 < n2) qc::tarkh::matmul_batch_q8(L.f_wrel.tvq, xq_q, B, r_ptrs, nullptr, std::max(0, r0 - n1), std::min(L.f_wrel.N, r1 - n1));
                        if (r1 > n2 && r0 < n3) qc::tarkh::matmul_batch_q8(L.f_wk.tvq, xq_k, B, k_ptrs, nullptr, std::max(0, r0 - n2), std::min(L.f_wk.N, r1 - n2));
                        if (r1 > n3) qc::tarkh::matmul_batch_q8(L.f_wv.tvq, xq_v, B, v_ptrs, nullptr, std::max(0, r0 - n3), std::min(L.f_wv.N, r1 - n3));
                    });
                } else {
                    run_tarkh_batch(L.f_wq,    0,        q_in, q_ptrs);
                    run_tarkh_batch(L.f_wgate, 0,        q_in, g_ptrs);
                    run_tarkh_batch(L.f_wrel,  0,        q_in, r_ptrs);
                    run_tarkh_batch(L.f_wk,    k_src_id, k_in, k_ptrs);
                    run_tarkh_batch(L.f_wv,    v_src_id, v_in, v_ptrs);
                }
                L.f_wsink.matmul_batch_f32(q_in, B, sink_ptrs, nullptr);
                if (!is_swa) {
                    L.f_wk_conv_proj.matmul_batch_f32(k_in, B, kdyn_ptrs, nullptr);
                    L.f_wv_conv_proj.matmul_batch_f32(v_in, B, vdyn_ptrs, nullptr);
                }
                if (draft_mode && selfspec_lora_.loaded()) {
                    const BlockQ8_0 * q8_q[kMaxBatch], * q8_k[kMaxBatch], * q8_v[kMaxBatch];
                    for (int b = 0; b < B; ++b) {
                        quantize_q8_0(q_in[b], b_x_q8_[0][b].data(), E);
                        q8_q[b] = b_x_q8_[0][b].data();
                        if (!shared_qkv_in) {
                            quantize_q8_0(k_in[b], b_x_q8_[1][b].data(), E);
                            quantize_q8_0(v_in[b], b_x_q8_[2][b].data(), E);
                            q8_k[b] = b_x_q8_[1][b].data();
                            q8_v[b] = b_x_q8_[2][b].data();
                        } else {
                            q8_k[b] = q8_q[b];
                            q8_v[b] = q8_q[b];
                        }
                    }
                    selfspec_lora_.add_delta_batch(ip, SelfSpecLora::Q, q8_q, B, q_ptrs, *pool_);
                    selfspec_lora_.add_delta_batch(ip, SelfSpecLora::K, q8_k, B, k_ptrs, *pool_);
                    selfspec_lora_.add_delta_batch(ip, SelfSpecLora::V, q8_v, B, v_ptrs, *pool_);
                    selfspec_lora_.add_delta_batch(ip, SelfSpecLora::REL, q8_q, B, r_ptrs, *pool_);
                }
            } else {
                const BlockQ8_0 * q8_q[kMaxBatch], * q8_k[kMaxBatch], * q8_v[kMaxBatch];
                const PreQ8_0_32 * p32_q[kMaxBatch], * p32_k[kMaxBatch], * p32_v[kMaxBatch];
                const PreQ8_0_64 * pre_q[kMaxBatch], * pre_k[kMaxBatch], * pre_v[kMaxBatch];

                const bool need_q2_q = (L.wq->type == TensorType::Q2_0 || L.wgate->type == TensorType::Q2_0);
                const bool need_q2_k = (L.wk->type == TensorType::Q2_0);
                const bool need_q2_v = (L.wv->type == TensorType::Q2_0);
                for (int b = 0; b < B; ++b) {
                    quantize_q8_0(b_attn_in_[b][0].data(), b_x_q8_[0][b].data(), E);
                    prepare_q8_0_32(b_x_q8_[0][b].data(), b_x_pre32_[0][b].data(), E);
                    if (need_q2_q) prepare_q8_0_64(b_x_q8_[0][b].data(), b_x_pre64_[0][b].data(), E);
                    if (!shared_qkv_in) {
                        quantize_q8_0(b_attn_in_[b][1].data(), b_x_q8_[1][b].data(), E);
                        prepare_q8_0_32(b_x_q8_[1][b].data(), b_x_pre32_[1][b].data(), E);
                        if (need_q2_k) prepare_q8_0_64(b_x_q8_[1][b].data(), b_x_pre64_[1][b].data(), E);
                        quantize_q8_0(b_attn_in_[b][2].data(), b_x_q8_[2][b].data(), E);
                        prepare_q8_0_32(b_x_q8_[2][b].data(), b_x_pre32_[2][b].data(), E);
                        if (need_q2_v) prepare_q8_0_64(b_x_q8_[2][b].data(), b_x_pre64_[2][b].data(), E);
                    }
                    q8_q[b] = b_x_q8_[0][b].data();
                    q8_k[b] = shared_qkv_in ? b_x_q8_[0][b].data() : b_x_q8_[1][b].data();
                    q8_v[b] = shared_qkv_in ? b_x_q8_[0][b].data() : b_x_q8_[2][b].data();
                    p32_q[b] = b_x_pre32_[0][b].data();
                    p32_k[b] = shared_qkv_in ? b_x_pre32_[0][b].data() : b_x_pre32_[1][b].data();
                    p32_v[b] = shared_qkv_in ? b_x_pre32_[0][b].data() : b_x_pre32_[2][b].data();
                    pre_q[b] = b_x_pre64_[0][b].data();
                    pre_k[b] = shared_qkv_in ? b_x_pre64_[0][b].data() : b_x_pre64_[1][b].data();
                    pre_v[b] = shared_qkv_in ? b_x_pre64_[0][b].data() : b_x_pre64_[2][b].data();
                }

                // TRUE SIMULTANEOUS HYBRID CPU // ADRENO 750 PREFILL:
                // Submit wq asynchronously to Adreno 750 Vulkan while 6 CPU cores compute wgate+wk+wv+wrel+wsink+dyn IN PARALLEL!
                bool gpu_q_pending = false;
                if (B >= 8 && vk_.unified_uma() && L.vk_pq.mapped != nullptr && !L.pq_is_q2) {
                    const float * q_in[kMaxBatch];
                    for (int b = 0; b < B; ++b) q_in[b] = b_attn_in_[b][0].data();
                    gpu_q_pending = vk_.gemm_packed_q4_submit(L.vk_pq, static_cast<uint32_t>(n_q_dim), static_cast<uint32_t>(E), q_in, B);
                }
                const int total_qkv_rows = n_q_dim + n_q_dim + n_kv_dim + n_kv_dim + H * cfg_.n_rel;
                const int qkv_start = gpu_q_pending ? n_q_dim : 0;
                pool_->parallel_steal(total_qkv_rows - qkv_start, 128, [&](int r0_rel, int r1_rel) {
                    int r = r0_rel + qkv_start;
                    const int r1 = r1_rel + qkv_start;
                    while (r < r1) {
                        if (r < n_q_dim) {
                            int e = std::min(r1, n_q_dim);
                            if (L.pq.valid() && L.pq_is_q2) matvec_packed_q2_0_pre_batch(L.pq, r, e, pre_q, B, q_ptrs);
                            else if (L.pq.valid()) matvec_packed_q4_0_pre_batch(L.pq, r, e, p32_q, B, q_ptrs);
                            else if (L.wq->type == TensorType::Q2_0) matvec_q2_0_pre_batch(L.wq->data, L.wq->row_bytes(), E, r, e, pre_q, B, q_ptrs);
                            else matvec_rows_batch(L.wq->type, L.wq->data, L.wq->row_bytes(), E, r, e, nullptr, q8_q, nullptr, B, q_ptrs);
                            r = e;
                        } else if (r < 2 * n_q_dim) {
                            int off = n_q_dim;
                            int e = std::min(r1, 2 * n_q_dim);
                            if (L.pg.valid() && L.pg_is_q2) matvec_packed_q2_0_pre_batch(L.pg, r - off, e - off, pre_q, B, g_ptrs);
                            else if (L.pg.valid()) matvec_packed_q4_0_pre_batch(L.pg, r - off, e - off, p32_q, B, g_ptrs);
                            else if (L.wgate->type == TensorType::Q2_0) matvec_q2_0_pre_batch(L.wgate->data, L.wgate->row_bytes(), E, r - off, e - off, pre_q, B, g_ptrs);
                            else matvec_rows_batch(L.wgate->type, L.wgate->data, L.wgate->row_bytes(), E, r - off, e - off, nullptr, q8_q, nullptr, B, g_ptrs);
                            r = e;
                        } else if (r < 2 * n_q_dim + n_kv_dim) {
                            int off = 2 * n_q_dim;
                            int e = std::min(r1, off + n_kv_dim);
                            if (L.pk.valid() && L.pk_is_q2) matvec_packed_q2_0_pre_batch(L.pk, r - off, e - off, pre_k, B, k_ptrs);
                            else if (L.pk.valid()) matvec_packed_q4_0_pre_batch(L.pk, r - off, e - off, p32_k, B, k_ptrs);
                            else if (L.wk->type == TensorType::Q2_0) matvec_q2_0_pre_batch(L.wk->data, L.wk->row_bytes(), E, r - off, e - off, pre_k, B, k_ptrs);
                            else matvec_rows_batch(L.wk->type, L.wk->data, L.wk->row_bytes(), E, r - off, e - off, nullptr, q8_k, nullptr, B, k_ptrs);
                            r = e;
                        } else if (r < 2 * n_q_dim + 2 * n_kv_dim) {
                            int off = 2 * n_q_dim + n_kv_dim;
                            int e = std::min(r1, off + n_kv_dim);
                            if (L.pv.valid() && L.pv_is_q2) matvec_packed_q2_0_pre_batch(L.pv, r - off, e - off, pre_v, B, v_ptrs);
                            else if (L.pv.valid()) matvec_packed_q4_0_pre_batch(L.pv, r - off, e - off, p32_v, B, v_ptrs);
                            else if (L.wv->type == TensorType::Q2_0) matvec_q2_0_pre_batch(L.wv->data, L.wv->row_bytes(), E, r - off, e - off, pre_v, B, v_ptrs);
                            else matvec_rows_batch(L.wv->type, L.wv->data, L.wv->row_bytes(), E, r - off, e - off, nullptr, q8_v, nullptr, B, v_ptrs);
                            r = e;
                        } else {
                            int off = 2 * n_q_dim + 2 * n_kv_dim;
                            int e = std::min(r1, total_qkv_rows);
                            if (L.prel.valid()) matvec_packed_q4_0_pre_batch(L.prel, r - off, e - off, p32_q, B, r_ptrs);
                            else matvec_rows_batch(L.wrel->type, L.wrel->data, L.wrel->row_bytes(), E, r - off, e - off, nullptr, q8_q, nullptr, B, r_ptrs);
                            r = e;
                        }
                    }
                });
                matvec_rows_batch(L.wsink->type, L.wsink->data, L.wsink->row_bytes(), E, 0, H, nullptr, q8_q, nullptr, B, sink_ptrs);
                if (!is_swa) {
                    matvec_rows_batch(L.wk_conv_proj->type, L.wk_conv_proj->data, L.wk_conv_proj->row_bytes(), E, 0, C * Hkv, nullptr, q8_k, nullptr, B, kdyn_ptrs);
                    matvec_rows_batch(L.wv_conv_proj->type, L.wv_conv_proj->data, L.wv_conv_proj->row_bytes(), E, 0, C * Hkv, nullptr, q8_v, nullptr, B, vdyn_ptrs);
                }
                if (gpu_q_pending) {
                    vk_.gemm_packed_q4_wait(static_cast<uint32_t>(n_q_dim), B, q_ptrs);
                }
                if (draft_mode && selfspec_lora_.loaded()) {
                    selfspec_lora_.add_delta_batch(ip, SelfSpecLora::Q, q8_q, B, q_ptrs, *pool_);
                    selfspec_lora_.add_delta_batch(ip, SelfSpecLora::K, q8_k, B, k_ptrs, *pool_);
                    selfspec_lora_.add_delta_batch(ip, SelfSpecLora::V, q8_v, B, v_ptrs, *pool_);
                    selfspec_lora_.add_delta_batch(ip, SelfSpecLora::REL, q8_q, B, r_ptrs, *pool_);
                }
            }

            // Strictly causal sequential shortconv + clip + KV write for b = 0..B-1
            const bool layer_mflash = (use_mflash_kv_ && !draft_mode && !is_swa);
            const int mf_kvi = layer_mflash ? full_kv_idx_[static_cast<size_t>(il)] : -1;
            const int cap = cur_kv.cap(il);
            const int bph = D / 32;
            const size_t slot_blks = static_cast<size_t>(Hkv * bph);
            for (int b = 0; b < B; ++b) {
                apply_shortconv(b_k_[b].data(), L.attn_k_conv, is_swa ? nullptr : b_k_dyn_[b].data(), ck[il].data(), n_kv_dim, Hkv);
                apply_shortconv(b_v_[b].data(), L.attn_v_conv, is_swa ? nullptr : b_v_dyn_[b].data(), cv[il].data(), n_kv_dim, Hkv);
                if (save_snaps) {
                    verify_snaps_[b].conv_k[il] = ck[il];
                    verify_snaps_[b].conv_v[il] = cv[il];
                }
                for (int h = 0; h < H; ++h) {
                    clip_vec(b_q_[b].data() + h * D, L.attn_q_clip + h * D, D, cfg_.qk_clip);
                    clip_vec(b_rel_[b].data() + h * cfg_.n_rel, L.attn_rel_clip + h * cfg_.n_rel, cfg_.n_rel, cfg_.rel_clip);
                    if (!is_swa) {
                        for (int i = 0; i < D; ++i) b_q_[b][h * D + i] *= taus[b];
                        for (int i = 0; i < cfg_.n_rel; ++i) b_rel_[b][h * cfg_.n_rel + i] *= taus[b];
                    }
                }
                for (int h = 0; h < Hkv; ++h) {
                    clip_vec(b_k_[b].data() + h * D, nullptr, D, cfg_.qk_clip);
                    rms_norm(b_v_[b].data() + h * D, b_v_[b].data() + h * D, nullptr, D, cfg_.rms_eps);
                }
                auto & cur_binkv = draft_mode ? draft_binkv_ : binkv_;
                const bool has_binkv = (!is_swa && il < static_cast<int>(cur_binkv.size()) && cur_binkv[il].enabled());
                if (layer_mflash) {
                    const int32_t mf_slot = kv_mflash_.prepare_write_token(mf_kvi, pos0 + b);
                    for (int h = 0; h < Hkv; ++h) {
                        kv_mflash_.write_kv_in_slot(mf_kvi, mf_slot, pos0 + b, h, b_k_[b].data() + h * D, b_v_[b].data() + h * D);
                        if (has_binkv) cur_binkv[il].encode_and_store(pos0 + b, h, b_k_[b].data() + h * D);
                    }
                } else {
                    const int slot = (pos0 + b) % cap;
                    cur_kv.ensure_slot(il, slot);
                    if (save_snaps && is_swa && (pos0 + b) >= cap) {
                        auto & sb = verify_swa_backup_[b][il];
                        sb.valid = true;
                        sb.slot = slot;
                        sb.k.resize(slot_blks);
                        sb.v.resize(slot_blks);
                        for (int h = 0; h < Hkv; ++h) {
                            std::memcpy(sb.k.data() + static_cast<size_t>(h * bph),
                                        cur_kv.k_ptr(il, slot, h), static_cast<size_t>(bph) * sizeof(BlockQ8_0));
                            std::memcpy(sb.v.data() + static_cast<size_t>(h * bph),
                                        cur_kv.v_ptr(il, slot, h), static_cast<size_t>(bph) * sizeof(BlockQ8_0));
                        }
                    }
                    for (int h = 0; h < Hkv; ++h) {
                        cur_kv.write_kv(il, slot, h, b_k_[b].data() + h * D, b_v_[b].data() + h * D);
                        if (has_binkv) cur_binkv[il].encode_and_store(pos0 + b, h, b_k_[b].data() + h * D);
                    }
                }
            }

            // FUSED CAUSAL FLASH-ATTENTION TURBO FOR PREFILL:
            // Tiles up to 4 tokens x 3 GQA query heads = 12 queries sharing ONE contiguous KV page scan (12x less KV bandwidth, zero Q quant error!)
            const int extent = is_swa ? cfg_.n_swa : cfg_.n_rel_extent;
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
            auto & cur_binkv_att = draft_mode ? draft_binkv_ : binkv_;
            const bool has_binkv_att = (!is_swa && il < static_cast<int>(cur_binkv_att.size()) && cur_binkv_att[il].enabled());

            if (layer_mflash) {
                run_attn_batch_mflash(il, mf_kvi, L, pos0, B, logits_from, has_binkv_att);
            } else if (G != 3 || D != 128 || H > 32) {
                const int bph_g = D / 32;
                pool_->parallel_steal(B * H, 1, [&](int idx0, int idx1) {
                    std::vector<float> acc(static_cast<size_t>(D));
                    static thread_local std::vector<int> tl_sel;
                    for (int idx = idx0; idx < idx1; ++idx) {
                        const int b = idx / H;
                        const int h = idx % H;
                        const int hkv = h / G;
                        const int cur_p_b = pos0 + b;
                        const int p_lo = is_swa ? std::max(0, cur_p_b - cfg_.n_swa + 1) : 0;
                        const float * qh = b_q_[b].data() + static_cast<size_t>(h) * D;
                        const float * rh = b_rel_[b].data() + static_cast<size_t>(h) * cfg_.n_rel;
                        float m = b_sink_[b][h];
                        float sum_e = 1.0f;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        auto attend_p = [&](int p) {
                            const int s = p % cap;
                            const BlockQ8_0 * kp = cur_kv.k_ptr(il, s, hkv);
                            const BlockQ8_0 * vp = cur_kv.v_ptr(il, s, hkv);
                            float sc = dot_q8_0_f32_1r(D, kp, qh) * inv_sqrt_d;
                            const int dist = cur_p_b - p;
                            if (dist < extent) {
                                sc += dot_f32_1r(cfg_.n_rel, rh, L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel);
                            }
                            float w = 0.0f;
                            if (sc > m) {
                                const float rescale = fast_exp_neg(m - sc);
                                sum_e = sum_e * rescale + 1.0f;
                                for (int i = 0; i < D; ++i) acc[static_cast<size_t>(i)] *= rescale;
                                m = sc;
                                w = 1.0f;
                            } else if (sc > m - 14.0f) {
                                w = fast_exp_neg(sc - m);
                                sum_e += w;
                            }
                            if (w > 0.0f) {
                                for (int kb = 0; kb < bph_g; ++kb) {
                                    const float dv = fp16_to_fp32(vp[kb].d) * w;
                                    const int8_t * qs = vp[kb].qs;
                                    float * dst = acc.data() + static_cast<size_t>(kb) * 32;
                                    for (int i = 0; i < 32; ++i) dst[i] += dv * static_cast<float>(qs[i]);
                                }
                            }
                        };
                        if (has_binkv_att && B <= 16 && opts_.kv_sparse_k > 0 &&
                            (cur_p_b + 1) > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k) {
                            BinKvQueryQ8 q_bk;
                            binkv_encode_query_q8(qh, D, q_bk, opts_.kv_binkv_q4);
                            const auto & bk = cur_binkv_att[il];
                            if (binkv_select_topk_tokens(bk.head_bits(hkv), bk.head_meta(hkv), q_bk,
                                                         bk.n_words, cur_p_b + 1, opts_.kv_sparse_k, tl_sel)) {
                                for (int p : tl_sel) attend_p(p);
                            } else {
                                for (int p = p_lo; p <= cur_p_b; ++p) attend_p(p);
                            }
                        } else {
                            for (int p = p_lo; p <= cur_p_b; ++p) attend_p(p);
                        }
                        const float inv_s = 1.0f / sum_e;
                        float * out_h = b_attn_out_[b].data() + static_cast<size_t>(h) * D;
                        const float * gate_h = b_gate_[b].data() + static_cast<size_t>(h) * D;
                        for (int i = 0; i < D; ++i) {
                            out_h[i] = (acc[static_cast<size_t>(i)] * inv_s) * fast_sigmoidf(gate_h[i]);
                        }
                    }
                });
            } else {
            // A draft can change the greedy token if verification accumulates scores
            // that step_impl skips, or sums the relative bias in a different order.
            // Only match dense batches entirely inside the single-pass decode range.
            const bool match_single = save_snaps && pos0 + B < kGqaSplitThreshold &&
                                      opts_.kv_sparse_k == 0 && opts_.attn_quest_budget == 0;
            const float score_cutoff = match_single ? kGqaDecodeCutoff : 14.0f;
            auto add_relative_bias = [&](const float * rb, const float * r0, const float * r1, const float * r2,
                                         float & s0, float & s1, float & s2) {
#if defined(__aarch64__)
                if (match_single && cfg_.n_rel == 16) {
                    add_rel_bias_16_3q(rb, r0, r1, r2, s0, s1, s2);
                    return;
                }
#endif
                s0 += dot_f32_1r(cfg_.n_rel, r0, rb);
                s1 += dot_f32_1r(cfg_.n_rel, r1, rb);
                s2 += dot_f32_1r(cfg_.n_rel, r2, rb);
            };
            // Upgrade #4: Block-16 KV-Head-Shared TARKH-BinKV Prefill Selection for global layers (B > 16)!
            const bool use_binkv_prefill = (has_binkv_att && !is_swa && opts_.kv_sparse_k > 0 && B > 16 &&
                                            (pos0 + B) > (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k));
            const bool exact_last_tok = (logits_from < B);
            if (use_binkv_prefill) {
                const int n_bk_blocks = (B + kBinKvPrefillBlk - 1) / kBinKvPrefillBlk;
                const int n_slots = n_bk_blocks * Hkv;
                if (static_cast<int>(b_binkv_sel_.size()) < n_slots) {
                    b_binkv_sel_.resize(static_cast<size_t>(n_slots));
                }
                b_binkv_active_.assign(static_cast<size_t>(n_slots), 0u);
                const auto & bk = cur_binkv_att[il];
                const int nw = bk.n_words;
                auto run_bk_sel = [&](int task0, int task1) {
                    for (int task = task0; task < task1; ++task) {
                        const int blk_i = task / Hkv;
                        const int hkv   = task % Hkv;
                        const int t0    = blk_i * kBinKvPrefillBlk;
                        const int t1    = std::min(B, t0 + kBinKvPrefillBlk);
                        const int nb_b  = t1 - t0;
                        const int bk_len_block = pos0 + t0;
                        auto q_ptr = [&](int dt, int g) -> const float * {
                            return b_q_[static_cast<size_t>(t0 + dt)].data() + static_cast<size_t>(hkv * 3 + g) * D;
                        };
                        if (binkv_select_block_prefill(bk.head_bits(hkv), bk.head_meta(hkv), q_ptr,
                                                       nb_b, 3, D, nw, bk_len_block,
                                                       opts_.kv_sparse_k, opts_.kv_binkv_q4,
                                                       b_binkv_sel_[static_cast<size_t>(task)])) {
                            b_binkv_active_[static_cast<size_t>(task)] = 1u;
                        }
                    }
                };
                if (n_slots >= 2) pool_->parallel_steal(n_slots, 1, run_bk_sel);
                else run_bk_sel(0, n_slots);
            }

            constexpr int kTokTile = 4;
            static_assert((kBinKvPrefillBlk % kTokTile) == 0, "kBinKvPrefillBlk must be divisible by kTokTile");
            const int n_btiles = (B + kTokTile - 1) / kTokTile;
            pool_->parallel_steal(Hkv * n_btiles, 1, [&](int idx0, int idx1) {
                alignas(64) float acc[kTokTile][3][128];
                float m[kTokTile][3];
                float sum_e[kTokTile][3];
                alignas(64) BlockQ8_0 qq[kTokTile][3][4];
                alignas(64) float qdq[kTokTile][3][4];
                struct BSpan { int lo, hi; };
                std::vector<BSpan> spans;
                std::vector<std::pair<float, int>> q_scored;
                std::vector<int> q_sel;
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int hkv = idx / n_btiles;
                    const int bt  = idx % n_btiles;
                    const int b0  = bt * kTokTile;
                    const int nb  = std::min(kTokTile, B - b0);

                    int p_min = is_swa ? std::max(0, (pos0 + b0) - cfg_.n_swa + 1) : 0;
                    const int p_max = pos0 + b0 + nb;
                    const int near_min = (pos0 + b0) - extent + 1;

                    const float * qf[kTokTile][3];
                    const float * rh[kTokTile][3];
                    int cur_p[kTokTile], ps_b[kTokTile];
                    for (int u = 0; u < nb; ++u) {
                        const int b = b0 + u;
                        cur_p[u] = pos0 + b;
                        ps_b[u] = is_swa ? std::max(0, cur_p[u] - cfg_.n_swa + 1) : 0;
                        for (int g = 0; g < 3; ++g) {
                            const int h = hkv * 3 + g;
                            qf[u][g] = b_q_[b].data() + h * D;
                            quantize_q8_0(qf[u][g], qq[u][g], 128);
                            for (int kb = 0; kb < 4; ++kb) {
                                qdq[u][g][kb] = fp16_to_fp32(qq[u][g][kb].d) * inv_sqrt_d;
                            }
                            rh[u][g] = b_rel_[b].data() + h * cfg_.n_rel;
                            m[u][g] = b_sink_[b][h];
                            sum_e[u][g] = 1.0f;
                        }
                    }
                    std::memset(acc, 0, sizeof(float) * static_cast<size_t>(nb) * 3 * 128);

                    spans.clear();
                    // Enable TARKH-BinKV or Quest sparse verify for speculative batches (B <= 16) at long context!
                    const bool use_batch_binkv = (has_binkv_att && B <= 16 && opts_.kv_sparse_k > 0 &&
                                                  p_max > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k);
                    const bool use_batch_quest = (!use_batch_binkv && !use_binkv_prefill && !is_swa && B <= 16 && opts_.attn_quest_budget > 0 &&
                                                  p_max > opts_.attn_quest_budget &&
                                                  cur_kv.quest_landmarks(il, 0) != nullptr);
                    auto append_sorted_spans = [&](const std::vector<int> & sel) {
                        size_t si = 0;
                        const size_t sn = sel.size();
                        while (si < sn) {
                            const int lo = sel[si];
                            int hi = lo + 1;
                            while (si + 1 < sn && sel[si + 1] == hi) { ++si; ++hi; }
                            spans.push_back({lo, hi});
                            ++si;
                        }
                    };
                    if (use_binkv_prefill) {
                        const int blk_i = b0 / kBinKvPrefillBlk;
                        const int t0_blk = blk_i * kBinKvPrefillBlk;
                        const int bk_slot = blk_i * Hkv + hkv;
                        if (exact_last_tok && (b0 + nb == B) && p_max > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k) {
                            const auto & bk = cur_binkv_att[il];
                            BinKvQueryQ8 q_last[3];
                            for (int g = 0; g < 3; ++g) {
                                binkv_encode_query_q8(qf[nb - 1][g], D, q_last[g], opts_.kv_binkv_q4);
                            }
                            if (binkv_select_topk_tokens_group(bk.head_bits(hkv), bk.head_meta(hkv), q_last,
                                                               3, D, bk.n_words, p_max, opts_.kv_sparse_k, q_sel)) {
                                if (nb > 1 && b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                    const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                    q_sel.insert(q_sel.end(), sel_past.begin(), sel_past.end());
                                    for (int s = pos0 + t0_blk; s < p_max; ++s) q_sel.push_back(s);
                                    std::sort(q_sel.begin(), q_sel.end());
                                    q_sel.erase(std::unique(q_sel.begin(), q_sel.end()), q_sel.end());
                                }
                                append_sorted_spans(q_sel);
                            } else {
                                spans.push_back({p_min, p_max});
                            }
                        } else if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                            append_sorted_spans(b_binkv_sel_[static_cast<size_t>(bk_slot)]);
                            if (pos0 + t0_blk < p_max) spans.push_back({pos0 + t0_blk, p_max});
                        } else {
                            spans.push_back({p_min, p_max});
                        }
                    } else if (use_batch_binkv) {
                        const auto & bk = cur_binkv_att[il];
                        const int nw = bk.n_words;
                        static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                        if (static_cast<int>(tl_q_bk.size()) < nb * 3) tl_q_bk.resize(static_cast<size_t>(nb * 3));
                        for (int u = 0; u < nb; ++u) {
                            for (int g = 0; g < 3; ++g) {
                                const int qi = u * 3 + g;
                                binkv_encode_query_q8(qf[u][g], D, tl_q_bk[static_cast<size_t>(qi)], opts_.kv_binkv_q4);
                            }
                        }
                        if (binkv_select_topk_tokens_group(bk.head_bits(hkv), bk.head_meta(hkv), tl_q_bk.data(),
                                                           nb * 3, D, nw, p_max, opts_.kv_sparse_k, q_sel)) {
                            append_sorted_spans(q_sel);
                        } else {
                            spans.push_back({p_min, p_max});
                        }
                    } else if (use_batch_quest) {
                        const int kQSz = PagedKvStore::kQuestSize;
                        const int local_tokens = std::min(2048, std::max(1024, opts_.attn_quest_budget / 2));
                        const int local_start = std::max(kQSz, (p_max - local_tokens) & ~(kQSz - 1));
                        const int n_hist_blks = (local_start > kQSz) ? ((local_start - kQSz) / kQSz) : 0;
                        const int top_k_blks = std::max(4, (opts_.attn_quest_budget - local_tokens - kQSz) / kQSz);
                        spans.push_back({0, std::min(kQSz, p_max)});
                        if (n_hist_blks > 0) {
                            const QuestLandmark * lms = cur_kv.quest_landmarks(il, hkv);
                            QuestQueryPre3 qps[kTokTile];
                            for (int u = 0; u < nb; ++u) prepare_quest_query_3q(qf[u][0], qf[u][1], qf[u][2], qps[u]);
                            q_scored.resize(static_cast<size_t>(n_hist_blks));
                            for (int i = 0; i < n_hist_blks; ++i) {
                                const int blk = 1 + i;
                                float best_ub = -1e30f;
                                for (int u = 0; u < nb; ++u) {
                                    best_ub = std::max(best_ub, quest_block_ub_3q_sdot(lms[blk], qps[u]));
                                }
                                q_scored[static_cast<size_t>(i)] = { best_ub, blk };
                            }
                            const int keep = std::min(n_hist_blks, top_k_blks);
                            if (keep < n_hist_blks) {
                                std::nth_element(q_scored.begin(), q_scored.begin() + keep, q_scored.end(),
                                                 [](const auto & a, const auto & b) { return a.first > b.first; });
                            }
                            q_sel.resize(static_cast<size_t>(keep));
                            for (int i = 0; i < keep; ++i) q_sel[static_cast<size_t>(i)] = q_scored[static_cast<size_t>(i)].second;
                            std::sort(q_sel.begin(), q_sel.end());
                            for (int i = 0; i < keep; ++i) {
                                const int b = q_sel[static_cast<size_t>(i)];
                                spans.push_back({b * kQSz, std::min((b + 1) * kQSz, local_start)});
                            }
                        }
                        if (local_start < p_max) spans.push_back({local_start, p_max});
                    } else {
                        spans.push_back({p_min, p_max});
                    }

                    for (const auto & sp_rng : spans) {
                    int p = sp_rng.lo;
                    const int p_hi_rng = sp_rng.hi;
                    while (p < p_hi_rng) {
                        const int s = p % cap;
                        const int pg = s >> PagedKvStore::kPageShift;
                        const int off = s & PagedKvStore::kPageMask;
                        int chunk = std::min({p_hi_rng - p, PagedKvStore::kPageSize - off, cap - s});
                        const bool all_valid_far = (!is_swa) && (p + chunk <= near_min) && (p + chunk <= cur_p[0] + 1);
                        if (!is_swa && !all_valid_far && p < near_min) {
                            chunk = std::min(chunk, near_min - p);
                        }
                        const bool fast_far = (!is_swa) && (p + chunk <= near_min) && (p + chunk <= cur_p[0] + 1);
                        const bool is_q4 = cur_kv.is_page_q4(il, pg);

                        if (is_q4) {
                            const BlockQ4_0 * kp = cur_kv.k_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            const BlockQ4_0 * vp = cur_kv.v_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                                if (t + 4 < chunk) prefetch_strm(kp + 16);
                                const int pos_p = p + t;
                                for (int u = 0; u < nb; ++u) {
                                    if (!fast_far && (pos_p < ps_b[u] || pos_p > cur_p[u])) continue;
                                    float s0, s1, s2;
                                    dot_q4_0_q8_0_4blk_3q(kp, qq[u][0], qq[u][1], qq[u][2], qdq[u][0], qdq[u][1], qdq[u][2], s0, s1, s2);
                                    if (!fast_far) {
                                        const int dist = cur_p[u] - pos_p;
                                        if (dist < extent) {
                                            const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
                                            add_relative_bias(rb, rh[u][0], rh[u][1], rh[u][2], s0, s1, s2);
                                        }
                                    }
                                    if ((s0 <= m[u][0] - score_cutoff) & (s1 <= m[u][1] - score_cutoff) & (s2 <= m[u][2] - score_cutoff)) continue;
                                    float w[3] = {0.0f, 0.0f, 0.0f};
                                    const float sc[3] = {s0, s1, s2};
                                    for (int g = 0; g < 3; ++g) {
                                        if (sc[g] > m[u][g]) {
                                            const float rescale = fast_exp_neg(m[u][g] - sc[g]);
                                            sum_e[u][g] = sum_e[u][g] * rescale + 1.0f;
                                            if (rescale != 1.0f) {
                                                for (int i = 0; i < D; ++i) acc[u][g][i] *= rescale;
                                            }
                                            m[u][g] = sc[g];
                                            w[g] = 1.0f;
                                        } else if (sc[g] > m[u][g] - score_cutoff) {
                                            const float wg = fast_exp_neg(sc[g] - m[u][g]);
                                            sum_e[u][g] += wg;
                                            w[g] = wg;
                                        }
                                    }
                                    accum_q4_0_v_3q(acc[u][0], acc[u][1], acc[u][2], vp, w[0], w[1], w[2]);
                                }
                            }
                        } else if (fast_far) {
                            const BlockQ8_0 * kp = cur_kv.k_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            const BlockQ8_0 * vp = cur_kv.v_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            // Unmasked FAR path: all nb tokens x 3 GQA heads share ONE K load & ONE conditional V load!
                            for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                                bool any_v = false;
                                float ws[kTokTile][3];
                                for (int u = 0; u < nb; ++u) {
                                    float s0, s1, s2;
                                    dot_q8_0_q8_0_4blk_3q(kp, qq[u][0], qq[u][1], qq[u][2], qdq[u][0], qdq[u][1], qdq[u][2], s0, s1, s2);
                                    const float sc[3] = {s0, s1, s2};
                                    for (int g = 0; g < 3; ++g) {
                                        if (sc[g] > m[u][g]) {
                                            const float rescale = fast_exp_neg(m[u][g] - sc[g]);
                                            sum_e[u][g] = sum_e[u][g] * rescale + 1.0f;
                                            if (rescale != 1.0f) {
                                                for (int i = 0; i < D; ++i) acc[u][g][i] *= rescale;
                                            }
                                            m[u][g] = sc[g];
                                            ws[u][g] = 1.0f;
                                            any_v = true;
                                        } else if (sc[g] > m[u][g] - score_cutoff) {
                                            const float wg = fast_exp_neg(sc[g] - m[u][g]);
                                            sum_e[u][g] += wg;
                                            ws[u][g] = wg;
                                            any_v = true;
                                        } else {
                                            ws[u][g] = 0.0f;
                                        }
                                    }
                                }
                                if (any_v) {
                                    for (int u = 0; u < nb; ++u) {
                                        if (ws[u][0] > 0.0f || ws[u][1] > 0.0f || ws[u][2] > 0.0f) {
                                            accum_q8_0_v_3q(acc[u][0], acc[u][1], acc[u][2], vp, ws[u][0], ws[u][1], ws[u][2]);
                                        }
                                    }
                                }
                            }
                        } else {
                            // Causal / NEAR / SWA path (Q8_0 SDOT)
                            const BlockQ8_0 * kp = cur_kv.k_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            const BlockQ8_0 * vp = cur_kv.v_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                                const int pos_p = p + t;
                                for (int u = 0; u < nb; ++u) {
                                    if (pos_p < ps_b[u] || pos_p > cur_p[u]) continue;
                                    float s0, s1, s2;
                                    dot_q8_0_q8_0_4blk_3q(kp, qq[u][0], qq[u][1], qq[u][2], qdq[u][0], qdq[u][1], qdq[u][2], s0, s1, s2);
                                    const int dist = cur_p[u] - pos_p;
                                    if (dist < extent) {
                                        const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
                                        add_relative_bias(rb, rh[u][0], rh[u][1], rh[u][2], s0, s1, s2);
                                    }
                                    if ((s0 <= m[u][0] - score_cutoff) & (s1 <= m[u][1] - score_cutoff) & (s2 <= m[u][2] - score_cutoff)) continue;
                                    float w[3] = {0.0f, 0.0f, 0.0f};
                                    const float sc[3] = {s0, s1, s2};
                                    for (int g = 0; g < 3; ++g) {
                                        if (sc[g] > m[u][g]) {
                                            const float rescale = fast_exp_neg(m[u][g] - sc[g]);
                                            sum_e[u][g] = sum_e[u][g] * rescale + 1.0f;
                                            if (rescale != 1.0f) {
                                                for (int i = 0; i < D; ++i) acc[u][g][i] *= rescale;
                                            }
                                            m[u][g] = sc[g];
                                            w[g] = 1.0f;
                                        } else if (sc[g] > m[u][g] - score_cutoff) {
                                            const float wg = fast_exp_neg(sc[g] - m[u][g]);
                                            sum_e[u][g] += wg;
                                            w[g] = wg;
                                        }
                                    }
                                    accum_q8_0_v_3q(acc[u][0], acc[u][1], acc[u][2], vp, w[0], w[1], w[2]);
                                }
                            }
                        }
                        p += chunk;
                    }
                    } // for spans

                    for (int u = 0; u < nb; ++u) {
                        const int b = b0 + u;
                        for (int g = 0; g < 3; ++g) {
                            const int h = hkv * 3 + g;
                            const float inv_s = 1.0f / sum_e[u][g];
                            float * out_h = b_attn_out_[b].data() + h * D;
                            const float * gate_h = b_gate_[b].data() + h * D;
                            for (int i = 0; i < D; ++i) out_h[i] = (acc[u][g][i] * inv_s) * fast_sigmoidf(gate_h[i]);
                        }
                    }
                }
            });
            }

            // Output projection `wo` (3072 -> 2304)
            float * cur_ptrs[kMaxBatch];
            for (int b = 0; b < B; ++b) cur_ptrs[b] = b_cur_[b].data();
            if (tarkh_mode_) {
                const float * wo_in[kMaxBatch];
                for (int b = 0; b < B; ++b) wo_in[b] = b_attn_out_[b].data();
                L.f_wo.matmul_batch_f32(wo_in, B, cur_ptrs, pool_);
                if (draft_mode && selfspec_lora_.loaded()) {
                    const BlockQ8_0 * wo_lora_ptrs[kMaxBatch];
                    for (int b = 0; b < B; ++b) {
                        quantize_q8_0(b_attn_out_[b].data(), b_wo_q8_[b].data(), n_q_dim);
                        wo_lora_ptrs[b] = b_wo_q8_[b].data();
                    }
                    selfspec_lora_.add_delta_batch(ip, SelfSpecLora::O, wo_lora_ptrs, B, cur_ptrs, *pool_);
                }
            } else if (B >= 8 && vk_.unified_uma() && L.vk_po.mapped != nullptr && L.po.valid() && !L.po_is_q2) {
                const uint32_t gpu_rows = static_cast<uint32_t>((E * 55 / 100) & ~63); // 1280 for E=2304
                const float * wo_in[kMaxBatch];
                for (int b = 0; b < B; ++b) wo_in[b] = b_attn_out_[b].data();
                const bool gpu_ok = vk_.gemm_packed_q4_submit(L.vk_po, gpu_rows, static_cast<uint32_t>(n_q_dim), wo_in, B);
                const PreQ8_0_32 * wo_p32[kMaxBatch];
                for (int b = 0; b < B; ++b) {
                    quantize_q8_0(b_attn_out_[b].data(), b_wo_q8_[b].data(), n_q_dim);
                    prepare_q8_0_32(b_wo_q8_[b].data(), b_wo_pre32_[b].data(), n_q_dim);
                    wo_p32[b] = b_wo_pre32_[b].data();
                }
                const int cpu_r0 = gpu_ok ? static_cast<int>(gpu_rows) : 0;
                pool_->parallel_steal(E - cpu_r0, 128, [&](int r0_rel, int r1_rel) {
                    matvec_packed_q4_0_pre_batch(L.po, cpu_r0 + r0_rel, cpu_r0 + r1_rel, wo_p32, B, cur_ptrs);
                });
                if (gpu_ok) {
                    vk_.gemm_packed_q4_wait(gpu_rows, B, cur_ptrs);
                }
            } else {
                const BlockQ8_0 * wo_ptrs[kMaxBatch];
                const PreQ8_0_32 * wo_p32[kMaxBatch];
                const PreQ8_0_64 * wo_p64[kMaxBatch];
                const bool wo_q2 = (L.wo->type == TensorType::Q2_0);
                for (int b = 0; b < B; ++b) {
                    quantize_q8_0(b_attn_out_[b].data(), b_wo_q8_[b].data(), n_q_dim);
                    if (wo_q2) prepare_q8_0_64(b_wo_q8_[b].data(), b_wo_pre64_[b].data(), n_q_dim);
                    else if (L.po.valid()) prepare_q8_0_32(b_wo_q8_[b].data(), b_wo_pre32_[b].data(), n_q_dim);
                    wo_ptrs[b] = b_wo_q8_[b].data();
                    wo_p32[b] = b_wo_pre32_[b].data();
                    wo_p64[b] = b_wo_pre64_[b].data();
                }
                pool_->parallel_steal(E, 128, [&](int r0, int r1) {
                    if (L.po.valid() && L.po_is_q2) matvec_packed_q2_0_pre_batch(L.po, r0, r1, wo_p64, B, cur_ptrs);
                    else if (L.po.valid()) matvec_packed_q4_0_pre_batch(L.po, r0, r1, wo_p32, B, cur_ptrs);
                    else if (wo_q2) matvec_q2_0_pre_batch(L.wo->data, L.wo->row_bytes(), n_q_dim, r0, r1, wo_p64, B, cur_ptrs);
                    else matvec_rows_batch(L.wo->type, L.wo->data, L.wo->row_bytes(), n_q_dim, r0, r1, nullptr, wo_ptrs, nullptr, B, cur_ptrs);
                });
            }

            if (!tarkh_mode_ && draft_mode && selfspec_lora_.loaded()) {
                const BlockQ8_0 * wo_lora_ptrs[kMaxBatch];
                for (int b = 0; b < B; ++b) wo_lora_ptrs[b] = b_wo_q8_[b].data();
                selfspec_lora_.add_delta_batch(ip, SelfSpecLora::O, wo_lora_ptrs, B, cur_ptrs, *pool_);
            }

            const bool push_block = (ip % cfg_.attn_res_block_size == 0);
            for (int b = 0; b < B; ++b) {
                apply_shortconv(b_cur_[b].data(), L.attn_post_conv, nullptr, ca[il].data(), E, 1);
                if (save_snaps) verify_snaps_[b].conv_attn[il] = ca[il];
                if (push_block) {
                    b_blocks_[b][n_blocks] = b_inp_sa_[b];
                } else {
                    add_f32(b_cur_[b].data(), b_inp_sa_[b].data(), E);
                }
                b_ffn_inp_[b] = b_cur_[b];
            }
            if (push_block) ++n_blocks;

            // MoE block mix + optional MLP loop control
            for (int b = 0; b < B; ++b) {
                const float * ptrs[32];
                for (int bi = 0; bi < n_blocks; ++bi) ptrs[bi] = b_blocks_[b][bi].data();
                ptrs[n_blocks] = b_cur_[b].data();
                mix_multi_ptrs(ptrs, n_blocks + 1, L.ffn_res_query, 1, msg_tmp_);
                std::memcpy(b_cur_[b].data(), msg_tmp_[0].data(), static_cast<size_t>(E) * sizeof(float));
            }
            if (has_msg) {
                if (tarkh_mode_) apply_control_mlp_tarkh_batch(L, B);
                else            apply_control_mlp_batch(L, B);
            }

            const float * cur_f32[kMaxBatch];
            const float * gu_f32[kMaxBatch];
            const BlockQ8_0 * rtr_q8[kMaxBatch];
            const BlockQ8_0 * gu_q8[kMaxBatch];
            const BlockQ8_K * gu_q8k_ptrs[kMaxBatch];
            const PreQ8_0_64 * gu_pre_ptrs[kMaxBatch];
            float * rtr_ptrs[kMaxBatch];
            if (tarkh_mode_) {
                for (int b = 0; b < B; ++b) {
                    rms_norm(b_cur_[b].data(), b_cur_[b].data(), L.ffn_norm, E, cfg_.rms_eps);
                    cur_f32[b] = b_cur_[b].data();
                    rtr_ptrs[b] = b_router_[b].data();
                }
                L.f_router.matmul_batch_f32(cur_f32, B, rtr_ptrs, pool_);
            } else {
                const bool router_q8 = (L.ffn_gate_inp->type != TensorType::F32);
                const bool gu_q8k = type_uses_q8k(L.ffn_gate_up_exps->type);
                const bool gu_q2  = (L.ffn_gate_up_exps->type == TensorType::Q2_0);
                const bool has_had_in = !L.had_signs_in.empty();

                for (int b = 0; b < B; ++b) {
                    rms_norm(b_cur_[b].data(), b_cur_[b].data(), L.ffn_norm, E, cfg_.rms_eps);
                    cur_f32[b] = b_cur_[b].data();
                    if (router_q8 || (!gu_q8k && !has_had_in)) {
                        quantize_q8_0(b_cur_[b].data(), b_x_q8_[0][b].data(), E);
                    }
                    rtr_q8[b] = b_x_q8_[0][b].data();
                    if (has_had_in) {
                        hadamard_rotate_128(b_cur_[b].data(), L.had_signs_in.data(), b_moe_x_rot_[b].data(), E);
                        gu_f32[b] = b_moe_x_rot_[b].data();
                    } else {
                        gu_f32[b] = b_cur_[b].data();
                    }
                    if (gu_q8k) {
                        quantize_q8_K(gu_f32[b], b_x_q8k_[b].data(), E);
                    } else {
                        if (has_had_in) quantize_q8_0(gu_f32[b], b_x_q8_[1][b].data(), E);
                        const BlockQ8_0 * q8_src = has_had_in ? b_x_q8_[1][b].data() : b_x_q8_[0][b].data();
                        if (gu_q2) prepare_q8_0_64(q8_src, b_x_pre_q8_[b].data(), E);
                    }
                    gu_q8[b] = has_had_in ? b_x_q8_[1][b].data() : b_x_q8_[0][b].data();
                    gu_q8k_ptrs[b] = b_x_q8k_[b].data();
                    gu_pre_ptrs[b] = b_x_pre_q8_[b].data();
                    rtr_ptrs[b] = b_router_[b].data();
                }

                pool_->parallel_steal(cfg_.n_expert, 8, [&](int r0, int r1) {
                    matvec_rows_batch(L.ffn_gate_inp->type, L.ffn_gate_inp->data, L.ffn_gate_inp->row_bytes(),
                                      E, r0, r1, cur_f32, rtr_q8, nullptr, B, rtr_ptrs);
                });
            }

            // Select Top-K experts per token AND deduplicate by expert_id across the batch!
            int top_ids[kMaxBatch][16];
            int top_k_eff[kMaxBatch];
            float top_w[kMaxBatch][16];
            struct ActiveExp {
                int exp_id;
                int count;
                int b_idx[kMaxBatch];
                int slot_idx[kMaxBatch];
            };
            std::vector<int> exp_map(static_cast<size_t>(cfg_.n_expert), -1);
            std::vector<ActiveExp> active_exps(static_cast<size_t>(cfg_.n_expert));
            int n_active_exp = 0;

            for (int b = 0; b < B; ++b) {
                float r_probs[512], r_scores[512];
                const int n_exp = cfg_.n_expert;
                for (int e = 0; e < n_exp; ++e) {
                    const float p = 1.0f / (1.0f + std::exp(-b_router_[b][e]));
                    r_probs[e] = p;
                    r_scores[e] = p + (L.exp_probs_b ? L.exp_probs_b[e] : 0.0f);
                }
                const float hb = (opts_.moe_hot_bias > 0.0f && opts_.expert_cache_mib > 0) ? opts_.moe_hot_bias : 0.0f;
                select_topk_pinned_unbiased_scores(
                    r_scores, r_probs, n_exp, K, hb, opts_.moe_hot_pin,
                    [&](int) { return false; },
                    top_ids[b], top_w[b], false);
                // Exact parity with step(): ACE Top-P / dynamic confidence expert skipping!
                int K_eff = K;
                if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && K > 1) {
                    const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
                    int ord[16];
                    float wsum_all = 0.0f;
                    for (int k = 0; k < K; ++k) { ord[k] = k; wsum_all += top_w[b][k]; }
                    std::sort(ord, ord + K, [&](int x, int y) { return top_w[b][x] > top_w[b][y]; });
                    int tmp_ids[16]; float tmp_w[16];
                    float cum = 0.0f;
                    int kept = 0;
                    const float target = opts_.moe_top_p * wsum_all;
                    for (int k = 0; k < K; ++k) {
                        const int oi = ord[k];
                        tmp_ids[k] = top_ids[b][oi];
                        tmp_w[k]   = top_w[b][oi];
                        if (kept < k_min || cum < target) {
                            cum += tmp_w[k];
                            ++kept;
                        }
                    }
                    for (int k = 0; k < kept; ++k) {
                        top_ids[b][k] = tmp_ids[k];
                        top_w[b][k]   = tmp_w[k];
                    }
                    K_eff = kept;
                } else if (opts_.moe_drop_thresh > 0.0f) {
                    const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
                    float max_p = 0.0f;
                    for (int k = 0; k < K; ++k) max_p = std::max(max_p, top_w[b][k]);
                    const float cutoff = opts_.moe_drop_thresh * max_p;
                    int kept = k_min;
                    for (int k = k_min; k < K; ++k) {
                        if (top_w[b][k] >= cutoff) {
                            if (k != kept) {
                                top_ids[b][kept] = top_ids[b][k];
                                top_w[b][kept]   = top_w[b][k];
                            }
                            ++kept;
                        }
                    }
                    K_eff = kept;
                }
                top_k_eff[b] = K_eff;
                float wsum = 0.0f;
                for (int k = 0; k < K_eff; ++k) wsum += top_w[b][k];
                const float w_norm = cfg_.expert_weights_scale / (wsum + 1e-20f);
                for (int k = 0; k < K_eff; ++k) top_w[b][k] *= w_norm;
            }

            // Root-Protected MoE-Spec Budget during speculative verify (logits_from == 0, B >= 2):
            // Locks 100% of Token 0's K_eff experts (0-ULP lossless root!), caps draft tokens 1..B-1 to budget!
            if (opts_.moe_spec_budget > 0 && logits_from == 0 && B >= 2 && B <= 16 && cfg_.n_expert <= 512) {
                uint8_t locked[512] = {}, kept[512] = {};
                float exp_mass[512] = {};
                int n_locked = 0;
                for (int k = 0; k < top_k_eff[0]; ++k) {
                    const int e = top_ids[0][k];
                    if (!locked[e]) { locked[e] = 1; kept[e] = 1; ++n_locked; }
                }
                int cand_e[512], n_cand = 0;
                for (int b = 1; b < B; ++b) {
                    for (int k = 0; k < top_k_eff[b]; ++k) {
                        const int e = top_ids[b][k];
                        if (!locked[e]) {
                            if (exp_mass[e] == 0.0f) cand_e[n_cand++] = e;
                            exp_mass[e] += top_w[b][k];
                        }
                    }
                }
                const int budget = std::max(opts_.moe_spec_budget, n_locked);
                if (n_locked + n_cand > budget) {
                    const int allow = budget - n_locked;
                    std::partial_sort(cand_e, cand_e + allow, cand_e + n_cand,
                                      [&](int a, int c) { return exp_mass[a] > exp_mass[c]; });
                    for (int i = 0; i < allow; ++i) kept[cand_e[i]] = 1;
                    const int min_ka = std::max(2, std::min(K, opts_.moe_k_min));
                    for (int b = 1; b < B; ++b) {
                        const int kb = top_k_eff[b];
                        int orig_e[16]; float orig_w[16];
                        for (int k = 0; k < kb; ++k) { orig_e[k] = top_ids[b][k]; orig_w[k] = top_w[b][k]; }
                        int new_ka = 0; float wsum = 0.0f;
                        for (int k = 0; k < kb; ++k) {
                            if (kept[orig_e[k]]) {
                                top_ids[b][new_ka] = orig_e[k];
                                top_w[b][new_ka]   = orig_w[k];
                                wsum += orig_w[k];
                                ++new_ka;
                            }
                        }
                        const int need_min = std::min(kb, min_ka);
                        if (new_ka < need_min) {
                            for (int k = 0; k < kb && new_ka < need_min; ++k) {
                                if (!kept[orig_e[k]]) {
                                    top_ids[b][new_ka] = orig_e[k];
                                    top_w[b][new_ka]   = orig_w[k];
                                    wsum += orig_w[k];
                                    ++new_ka;
                                }
                            }
                        }
                        if (wsum > 1e-12f) {
                            const float renorm = cfg_.expert_weights_scale / wsum;
                            for (int k = 0; k < new_ka; ++k) top_w[b][k] *= renorm;
                        }
                        top_k_eff[b] = new_ka;
                    }
                }
            }

            // Tarkh v2.5 Leap 4C: Opt-in LuckySpec CoPrune Eq.4 (Batch-Consensus Verify Pruning):
            // Preserves 100% of root t=0 experts (exact root!) and 100% of any expert shared by >= 2 tokens
            // in the verify batch; prunes only singleton tail experts on draft tokens b >= 1 down to k_min.
            if (opts_.moe_coprune_k > 0 && logits_from == 0 && B >= 2 && B <= 16 && cfg_.n_expert <= 512) {
                uint8_t exp_freq[512] = {};
                for (int b = 0; b < B; ++b) {
                    for (int k = 0; k < top_k_eff[b]; ++k) {
                        const int e = top_ids[b][k];
                        if (e >= 0 && e < cfg_.n_expert && exp_freq[e] < 255) ++exp_freq[e];
                    }
                }
                const int k_min = std::max(1, std::min(K, opts_.moe_coprune_k));
                for (int b = 1; b < B; ++b) {
                    const int kb = top_k_eff[b];
                    if (kb <= k_min) continue;
                    int ord[16];
                    for (int k = 0; k < kb; ++k) ord[k] = k;
                    std::sort(ord, ord + kb, [&](int a, int c) { return top_w[b][a] > top_w[b][c]; });
                    int keep_e[16];
                    float keep_w[16];
                    int new_ka = 0;
                    float wsum = 0.0f;
                    for (int r = 0; r < kb; ++r) {
                        const int oi = ord[r];
                        const int e = top_ids[b][oi];
                        if (r < k_min || exp_freq[e] >= 2) {
                            keep_e[new_ka] = e;
                            keep_w[new_ka] = top_w[b][oi];
                            wsum += keep_w[new_ka];
                            ++new_ka;
                        }
                    }
                    if (new_ka > 0 && new_ka < kb) {
                        const float renorm = (wsum > 1e-12f) ? (cfg_.expert_weights_scale / wsum) : 1.0f;
                        for (int k = 0; k < new_ka; ++k) {
                            top_ids[b][k] = keep_e[k];
                            top_w[b][k]   = keep_w[k] * renorm;
                        }
                        top_k_eff[b] = new_ka;
                    }
                }
            }

            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < top_k_eff[b]; ++k) {
                    const int eid = top_ids[b][k];
                    int idx = exp_map[eid];
                    if (idx < 0) {
                        idx = n_active_exp++;
                        exp_map[eid] = idx;
                        active_exps[idx].exp_id = eid;
                        active_exps[idx].count = 0;
                    }
                    int c = active_exps[idx].count++;
                    active_exps[idx].b_idx[c] = b;
                    active_exps[idx].slot_idx[c] = b * K + k;
                }
            }

            // DEDUPLICATED MoE GATE_UP + DOWN: read each unique active expert ONCE for all tokens that chose it!
            const float inv_beta = 1.0f / cfg_.situ_beta;
            const float inv_lb   = cfg_.situ_linear_beta > 0.0f ? (1.0f / cfg_.situ_linear_beta) : 0.0f;

            if (tarkh_mode_) {
                const bool qpool_active = quanta_pool_.active();
                const bool qpool_is_prefill = (B >= 32);
                if (qpool_active && n_active_exp > 0) {
                    qpool_act_order_.resize(static_cast<size_t>(n_active_exp));
                    for (int a = 0; a < n_active_exp; ++a) qpool_act_order_[static_cast<size_t>(a)] = a;
                    if (n_active_exp > 1 && B > 1) {
                        std::sort(qpool_act_order_.begin(), qpool_act_order_.end(), [&](int a, int b) {
                            const int na = active_exps[a].count;
                            const int nb = active_exps[b].count;
                            return (na != nb) ? (na > nb) : (active_exps[a].exp_id < active_exps[b].exp_id);
                        });
                    }
                    qpool_eids_.resize(static_cast<size_t>(n_active_exp));
                    qpool_exp_counts_.assign(static_cast<size_t>(cfg_.n_expert), 0);
                    for (int i = 0; i < n_active_exp; ++i) {
                        const ActiveExp & ae = active_exps[qpool_act_order_[static_cast<size_t>(i)]];
                        qpool_eids_[static_cast<size_t>(i)] = ae.exp_id;
                        qpool_exp_counts_[static_cast<size_t>(ae.exp_id)] = ae.count;
                    }
                    quanta_pool_.plan_layer(ip, qpool_eids_.data(), qpool_exp_counts_.data(),
                                            n_active_exp, qpool_is_prefill, qpool_plan_);
                }
                int shared_rot = -1;
                const uint32_t * shared_sig = nullptr;
                const void * shared_perm = nullptr;
                if (n_active_exp > 0) {
                    const auto & gu0 = L.f_exp_gate_up[static_cast<size_t>(active_exps[0].exp_id)];
                    if (gu0.uses_a8()) {
                        shared_rot = gu0.rot_in;
                        shared_sig = gu0.sign_in_bits;
                        shared_perm = gu0.perm_in_ptr;
                        bool any_2d = gu0.needs_tvq2d();
                        bool any_4d = (gu0.kind == qc::tarkh::StorageKind::TarkhVQ && qc::tarkh::tvq_is_4d_planar_x(gu0.tvq.code));
                        bool any_hbcq = gu0.needs_hbcq();
                        for (int a = 1; a < n_active_exp && (!any_2d || !any_4d || !any_hbcq); ++a) {
                            const auto & ga = L.f_exp_gate_up[static_cast<size_t>(active_exps[a].exp_id)];
                            if (ga.rot_in == shared_rot && ga.sign_in_bits == shared_sig &&
                                ga.perm_in_ptr == shared_perm) {
                                if (ga.needs_tvq2d()) any_2d = true;
                                if (ga.kind == qc::tarkh::StorageKind::TarkhVQ && qc::tarkh::tvq_is_4d_planar_x(ga.tvq.code)) any_4d = true;
                                if (ga.needs_hbcq()) any_hbcq = true;
                            }
                        }
                        if (B >= 2 && pool_ && pool_->n_threads() > 1) {
                            pool_->parallel_steal(B, 1, [&](int b0, int b1) {
                                for (int b = b0; b < b1; ++b) {
                                    qc::tarkh::quantize_a8_tvq(cur_f32[b], gu0.K, shared_rot, shared_sig,
                                                              gu0.perm_in_ptr, gu0.perm_in_is_u16, any_2d,
                                                              b_tarkh_xq_moe_[static_cast<size_t>(b)], any_hbcq);
                                    if (any_4d) qc::tarkh::ensure_tvq4d(b_tarkh_xq_moe_[static_cast<size_t>(b)]);
                                }
                            });
                        } else {
                            for (int b = 0; b < B; ++b) {
                                qc::tarkh::quantize_a8_tvq(cur_f32[b], gu0.K, shared_rot, shared_sig,
                                                          gu0.perm_in_ptr, gu0.perm_in_is_u16, any_2d,
                                                          b_tarkh_xq_moe_[static_cast<size_t>(b)], any_hbcq);
                                if (any_4d) qc::tarkh::ensure_tvq4d(b_tarkh_xq_moe_[static_cast<size_t>(b)]);
                            }
                        }
                    }
                }
                // Expert-Parallel batched TARKH MoE (zero per-expert heap allocs via thread_local!)
                std::atomic<int> qpool_io_err{0};
                auto run_active_one = [&](int a) {
                    static thread_local std::vector<float> gu_loc;
                    static thread_local std::vector<float> act_loc;
                    static thread_local std::vector<qc::tarkh::QuantInputA8> xqs_loc;
                    if (gu_loc.size() < static_cast<size_t>(kMaxBatch) * static_cast<size_t>(2 * F)) {
                        gu_loc.resize(static_cast<size_t>(kMaxBatch) * static_cast<size_t>(2 * F));
                        act_loc.resize(static_cast<size_t>(kMaxBatch) * static_cast<size_t>(F));
                        xqs_loc.resize(kMaxBatch);
                    }
                    const ActiveExp & ae = active_exps[a];
                    const int m = ae.count;
                    inkling2_tarkh_detail::TarkhLinear qpool_gu_copy, qpool_dn_copy;
                    if (qpool_active) {
                        const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(ae.exp_id)];
                        int err = 0;
                        const uint8_t * sbase = quanta_pool_.acquire_expert_bytes_noexcept(ip, qpool_plan_.items[static_cast<size_t>(pidx)], err);
                        if (err != 0 || !sbase) {
                            int expected = 0;
                            qpool_io_err.compare_exchange_strong(expected, err ? err : EIO, std::memory_order_relaxed);
                            return;
                        }
                        qpool_gu_copy = L.f_exp_gate_up[static_cast<size_t>(ae.exp_id)];
                        qpool_dn_copy = L.f_exp_down[static_cast<size_t>(ae.exp_id)];
                        quanta_pool_.patch_linear(ip, ae.exp_id, 0, sbase, qpool_gu_copy.kind, qpool_gu_copy.tvq, qpool_gu_copy.hbcq);
                        quanta_pool_.patch_linear(ip, ae.exp_id, 1, sbase, qpool_dn_copy.kind, qpool_dn_copy.tvq, qpool_dn_copy.hbcq);
                    }
                    const auto & gu = qpool_active ? qpool_gu_copy : L.f_exp_gate_up[static_cast<size_t>(ae.exp_id)];
                    const auto & dn = qpool_active ? qpool_dn_copy : L.f_exp_down[static_cast<size_t>(ae.exp_id)];
                    const float * xf_e[kMaxBatch];
                    float * gu_ptrs[kMaxBatch];
                    const float * act_ptrs[kMaxBatch];
                    float * dn_ptrs[kMaxBatch];
                    for (int c = 0; c < m; ++c) {
                        xf_e[c]     = cur_f32[ae.b_idx[c]];
                        gu_ptrs[c]  = gu_loc.data() + static_cast<size_t>(c) * static_cast<size_t>(2 * F);
                        act_ptrs[c] = act_loc.data() + static_cast<size_t>(c) * static_cast<size_t>(F);
                        dn_ptrs[c]  = b_moe_dn_tmp_.data() + static_cast<size_t>(ae.slot_idx[c]) * E;
                    }
                    if (gu.uses_a8() && gu.rot_in == shared_rot && gu.sign_in_bits == shared_sig && gu.perm_in_ptr == shared_perm) {
                        if (m == 1) {
                            gu.matvec_preq(b_tarkh_xq_moe_[static_cast<size_t>(ae.b_idx[0])], xf_e[0], gu_ptrs[0], nullptr);
                        } else {
                            const qc::tarkh::QuantInputA8 * xqp[kMaxBatch];
                            for (int c = 0; c < m; ++c) xqp[c] = &b_tarkh_xq_moe_[static_cast<size_t>(ae.b_idx[c])];
                            gu.matmul_batch_preq_ptrs(xqp, xf_e, m, gu_ptrs, nullptr);
                        }
                    } else {
                        gu.matmul_batch_f32(xf_e, m, gu_ptrs, nullptr);
                    }
                    for (int c = 0; c < m; ++c) {
                        const float * g_row = gu_ptrs[c];
                        const float * u_row = gu_ptrs[c] + F;
                        float * act_dst = act_loc.data() + static_cast<size_t>(c) * static_cast<size_t>(F);
                        for (int j = 0; j < F; ++j) {
                            act_dst[j] = situ_scalar(g_row[j], u_row[j], cfg_.situ_beta, inv_beta,
                                                     cfg_.situ_linear_beta, inv_lb);
                        }
                    }
                    if (dn.uses_a8()) {
                        const bool dn_2d = dn.needs_tvq2d();
                        const bool dn_hbcq = dn.needs_hbcq();
                        for (int c = 0; c < m; ++c) {
                            qc::tarkh::quantize_a8_tvq(act_ptrs[c], dn.K, dn.rot_in, dn.sign_in_bits,
                                                      dn.perm_in_ptr, dn.perm_in_is_u16, dn_2d,
                                                      xqs_loc[static_cast<size_t>(c)], dn_hbcq);
                        }
                        dn.matmul_batch_preq(xqs_loc.data(), act_ptrs, m, dn_ptrs, nullptr);
                    } else {
                        dn.matmul_batch_f32(act_ptrs, m, dn_ptrs, nullptr);
                    }
                };

                // Tarkh v2.0.5 RAM-Aware Single-Submit Batched Vulkan MoE Prefill (CPU + Adreno 750 Split-Expert Co-Execution!)
                // Supports BOTH TARKH002 (H-BCQ) AND TARKH001 (TVQ2/TVQ2p5/TVQ3/TVQ4 DP4A)!
                bool vk_moe_done = false;
                int tot_tok_slots = 0;
                for (int a = 0; a < n_active_exp; ++a) tot_tok_slots += active_exps[a].count;
                double env_mf = 0.0;
                const bool env_mf_set = qc::read_tarkh_vk_moe_frac_env(env_mf);
                const bool user_mf_override = env_mf_set || vk_.tarkh_moe_gpu_frac_overridden();
                const double override_mf = env_mf_set ? env_mf : vk_.tarkh_moe_gpu_frac();
                const double avg_me = static_cast<double>(tot_tok_slots) / static_cast<double>(std::max(1, n_active_exp));
                const bool vk_any_moe_ready = vk_.tarkh_moe_batch_ready() || vk_.tarkh_tvq_moe_batch_ready();
                const uint64_t eff_vk_model_bytes = qpool_active
                    ? (quanta_pool_.pool_bytes() + quanta_pool_.core_bytes())
                    : tarkh_file_bytes_;
                const double vk_moe_frac = (vk_tarkh_active_ && vk_any_moe_ready && B >= 64 && n_active_exp >= 2 && shared_rot >= 0)
                    ? qc::resolve_tarkh_vk_moe_gpu_frac(
                          qc::TarkhMoeArch::Inkling2_128E,
                          eff_vk_model_bytes, mem_avail_at_load_mib_, mem_total_at_load_mib_,
                          avg_me, user_mf_override, override_mf, B, kv_ram_bytes())
                    : 0.0;
                if (vk_moe_frac > 0.0) {
                    // If Quanta Pool has freshly claimed empty RssAnon slots, pre-fill them in parallel
                    // so Vulkan GPU immediately sees them as 100% RAM-resident HOT experts!
                    if (qpool_active && !qpool_plan_.free_fill_indices.empty()) {
                        quanta_pool_.prefill_free_slots(qpool_plan_, pool_);
                    }
                    VkMoeScratch & vs = vk_moe_scratch_;
                    const bool use_tvq_moe =
                        vk_.tarkh_tvq_moe_batch_ready() &&
                        L.f_exp_down[static_cast<size_t>(active_exps[0].exp_id)].kind == qc::tarkh::StorageKind::TarkhVQ;
                    const bool use_hbcq_moe = !use_tvq_moe && vk_.tarkh_moe_batch_ready();

                    vs.cand_as.clear();
                    const int min_gpu_toks = user_mf_override ? 8 : 12;
                    if (use_tvq_moe || use_hbcq_moe) {
                        for (int a = 0; a < n_active_exp; ++a) {
                            const ActiveExp & ae = active_exps[a];
                            if (ae.count < min_gpu_toks) continue;
                            if (qpool_active) {
                                // Quanta Pool: route ONLY HOT RssAnon-resident experts to Vulkan GPU (zero faults!),
                                // keeping ALL COLD experts on CPU workers for parallel zero-pollution ::pread()!
                                const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(ae.exp_id)];
                                if (pidx < 0 || !qpool_plan_.items[static_cast<size_t>(pidx)].is_hot) continue;
                            }
                            const auto & gu = L.f_exp_gate_up[static_cast<size_t>(ae.exp_id)];
                            const auto & dn = L.f_exp_down[static_cast<size_t>(ae.exp_id)];
                            if (gu.rot_in != shared_rot || gu.sign_in_bits != shared_sig || gu.perm_in_ptr != shared_perm) continue;
                            if (use_tvq_moe) {
                                if (gu.kind == qc::tarkh::StorageKind::TarkhVQ && AdrenoVk::can_tvq_moe_job(gu.tvq) &&
                                    dn.kind == qc::tarkh::StorageKind::TarkhVQ && AdrenoVk::can_tvq_moe_job(dn.tvq)) {
                                    vs.cand_as.push_back(a);
                                }
                            } else {
                                if (gu.kind == qc::tarkh::StorageKind::TarkhBCQ && AdrenoVk::can_hbcq_moe_job(gu.hbcq) &&
                                    dn.kind == qc::tarkh::StorageKind::TarkhBCQ && AdrenoVk::can_hbcq_moe_job(dn.hbcq)) {
                                    vs.cand_as.push_back(a);
                                }
                            }
                        }
                    }
                    if (!vs.cand_as.empty()) {
                        std::sort(vs.cand_as.begin(), vs.cand_as.end(), [&](int a, int b) {
                            const int na = active_exps[a].count;
                            const int nb = active_exps[b].count;
                            return (na != nb) ? (na > nb) : (active_exps[a].exp_id < active_exps[b].exp_id);
                        });
                        const int target_gpu_toks = std::max(min_gpu_toks, static_cast<int>(std::llround(static_cast<double>(tot_tok_slots) * vk_moe_frac)));
                        vs.is_gpu.assign(static_cast<size_t>(n_active_exp), 0u);
                        vs.gpu_as.clear();
                        vs.gpu_tok_off.clear();
                        int gpu_tok_sum = 0;
                        for (int a : vs.cand_as) {
                            vs.is_gpu[static_cast<size_t>(a)] = 1u;
                            vs.gpu_as.push_back(a);
                            vs.gpu_tok_off.push_back(gpu_tok_sum);
                            gpu_tok_sum += active_exps[a].count;
                            if (gpu_tok_sum >= target_gpu_toks) break;
                        }
                        vs.cpu_as.clear();
                        int cpu_tok_sum = 0;
                        for (int a = 0; a < n_active_exp; ++a) {
                            if (!vs.is_gpu[static_cast<size_t>(a)]) {
                                vs.cpu_as.push_back(a);
                                cpu_tok_sum += active_exps[a].count;
                            }
                        }
                        std::sort(vs.cpu_as.begin(), vs.cpu_as.end(), [&](int a, int b) {
                            const int na = active_exps[a].count;
                            const int nb = active_exps[b].count;
                            return (na != nb) ? (na > nb) : (active_exps[a].exp_id < active_exps[b].exp_id);
                        });

                        const int target_c1_toks = (cpu_tok_sum * 2) / 3;
                        vs.cpu_s1.clear();
                        vs.cpu_s2.clear();
                        int c1_acc = 0;
                        for (int a : vs.cpu_as) {
                            if (c1_acc < target_c1_toks) {
                                vs.cpu_s1.push_back(a);
                                c1_acc += active_exps[a].count;
                            } else {
                                vs.cpu_s2.push_back(a);
                            }
                        }

                        auto exec_cpu_slice = [&](const std::vector<int> & list, size_t beg, size_t end) {
                            const int n_c = static_cast<int>(end - beg);
                            if (n_c <= 0) return;
                            if (pool_ && pool_->n_threads() > 1 && n_c >= 2) {
                                pool_->parallel_steal(n_c, 1, [&](int k0, int k1) {
                                    for (int k = k0; k < k1; ++k) run_active_one(list[beg + static_cast<size_t>(k)]);
                                });
                            } else {
                                for (int k = 0; k < n_c; ++k) run_active_one(list[beg + static_cast<size_t>(k)]);
                            }
                        };

                        const size_t n_gtok = static_cast<size_t>(gpu_tok_sum);
                        vs.gu_buf.resize(n_gtok * static_cast<size_t>(2 * F));
                        vs.act_buf.resize(n_gtok * static_cast<size_t>(F));
                        vs.xqp_gu.resize(n_gtok);
                        vs.yp_gu.resize(n_gtok);
                        vs.act_xqs.resize(n_gtok);
                        vs.xqp_dn.resize(n_gtok);
                        vs.yp_dn.resize(n_gtok);

                        const size_t n_gpu = vs.gpu_as.size();
                        if (use_tvq_moe) {
                            vs.tvq_gu_jobs.clear();
                            vs.tvq_dn_jobs.clear();
                            vs.tvq_gu_jobs.reserve(n_gpu);
                            vs.tvq_dn_jobs.reserve(n_gpu);
                            if (qpool_active) {
                                vs.qpool_tvq_gu.resize(n_gpu);
                                vs.qpool_tvq_dn.resize(n_gpu);
                            }
                        } else {
                            vs.gu_jobs.clear();
                            vs.dn_jobs.clear();
                            vs.gu_jobs.reserve(n_gpu);
                            vs.dn_jobs.reserve(n_gpu);
                            if (qpool_active) {
                                vs.qpool_hbcq_gu.resize(n_gpu);
                                vs.qpool_hbcq_dn.resize(n_gpu);
                            }
                        }
                        for (size_t gi = 0; gi < n_gpu; ++gi) {
                            const ActiveExp & ae = active_exps[vs.gpu_as[gi]];
                            const int m = ae.count;
                            const size_t g_off = static_cast<size_t>(vs.gpu_tok_off[gi]);
                            const auto & gu = L.f_exp_gate_up[static_cast<size_t>(ae.exp_id)];
                            const uint8_t * sbase = qpool_active
                                ? qpool_plan_.items[static_cast<size_t>(qpool_plan_.eid_to_plan[static_cast<size_t>(ae.exp_id)])].ptr
                                : nullptr;
                            for (int c = 0; c < m; ++c) {
                                const size_t idx = g_off + static_cast<size_t>(c);
                                vs.xqp_gu[idx] = &b_tarkh_xq_moe_[static_cast<size_t>(ae.b_idx[c])];
                                vs.yp_gu[idx]  = vs.gu_buf.data() + idx * static_cast<size_t>(2 * F);
                                vs.yp_dn[idx]  = b_moe_dn_tmp_.data() + static_cast<size_t>(ae.slot_idx[c]) * static_cast<size_t>(E);
                            }
                            if (use_tvq_moe) {
                                const qc::tarkh::TarkhVqMatrixView * wptr = &gu.tvq;
                                if (qpool_active) {
                                    vs.qpool_tvq_gu[gi] = gu.tvq;
                                    quanta_pool_.patch_tvq(ip, ae.exp_id, 0, sbase, vs.qpool_tvq_gu[gi]);
                                    wptr = &vs.qpool_tvq_gu[gi];
                                }
                                vs.tvq_gu_jobs.push_back(qc::TvqMoeJob{ wptr, vs.xqp_gu.data() + g_off, m, vs.yp_gu.data() + g_off });
                            } else {
                                const qc::tarkh::HbcqMatrixView * wptr = &gu.hbcq;
                                if (qpool_active) {
                                    vs.qpool_hbcq_gu[gi] = gu.hbcq;
                                    quanta_pool_.patch_hbcq(ip, ae.exp_id, 0, sbase, vs.qpool_hbcq_gu[gi]);
                                    wptr = &vs.qpool_hbcq_gu[gi];
                                }
                                vs.gu_jobs.push_back(qc::HbcqMoeJob{ wptr, vs.xqp_gu.data() + g_off, m, vs.yp_gu.data() + g_off });
                            }
                        }

                        // Stage 1: Single-Submit Batched GPU gate_up || CPU cpu_s1!
                        if (use_tvq_moe) {
                            qc::partition_tvq_moe_waves(vk_, vs.tvq_gu_jobs, vs.waves);
                            const size_t n_w1 = vs.waves.size();
                            for (size_t wi = 0; wi < n_w1; ++wi) {
                                const size_t c0 = (wi * vs.cpu_s1.size()) / n_w1;
                                const size_t c1 = ((wi + 1u) * vs.cpu_s1.size()) / n_w1;
                                const auto & wjobs = (n_w1 == 1u) ? vs.tvq_gu_jobs : ([&]() -> const std::vector<qc::TvqMoeJob> & {
                                    vs.tvq_wave_jobs.assign(vs.tvq_gu_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].first),
                                                            vs.tvq_gu_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].second));
                                    return vs.tvq_wave_jobs;
                                })();
                                if (!vk_.gemm_tarkh_tvq_a8_batch_moe_hybrid(
                                        wjobs, [&]() { exec_cpu_slice(vs.cpu_s1, c0, c1); }, pool_)) {
                                    for (const auto & jb : wjobs) {
                                        qc::tarkh::matmul_batch_q8_ptrs(*jb.w, jb.xq_ptrs, jb.m, jb.y_ptrs, pool_);
                                    }
                                    exec_cpu_slice(vs.cpu_s1, c0, c1);
                                }
                            }
                        } else {
                            qc::partition_hbcq_moe_waves(vk_, vs.gu_jobs, vs.waves);
                            const size_t n_w1 = vs.waves.size();
                            for (size_t wi = 0; wi < n_w1; ++wi) {
                                const size_t c0 = (wi * vs.cpu_s1.size()) / n_w1;
                                const size_t c1 = ((wi + 1u) * vs.cpu_s1.size()) / n_w1;
                                const auto & wjobs = (n_w1 == 1u) ? vs.gu_jobs : ([&]() -> const std::vector<qc::HbcqMoeJob> & {
                                    vs.wave_jobs.assign(vs.gu_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].first),
                                                        vs.gu_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].second));
                                    return vs.wave_jobs;
                                })();
                                if (!vk_.gemm_tarkh_hbcq_a8_batch_moe_hybrid(
                                        wjobs, [&]() { exec_cpu_slice(vs.cpu_s1, c0, c1); }, pool_)) {
                                    for (const auto & jb : wjobs) {
                                        qc::tarkh::matmul_batch_q8_ptrs(*jb.w, jb.xq_ptrs, jb.m, jb.y_ptrs, pool_);
                                    }
                                    exec_cpu_slice(vs.cpu_s1, c0, c1);
                                }
                            }
                        }

                        // Parallel SiTU activation + compact A8 quantize for GPU experts
                        auto act_quant_gpu = [&](int g0, int g1) {
                            for (int gi = g0; gi < g1; ++gi) {
                                const ActiveExp & ae = active_exps[vs.gpu_as[static_cast<size_t>(gi)]];
                                const int m = ae.count;
                                const size_t g_off = static_cast<size_t>(vs.gpu_tok_off[static_cast<size_t>(gi)]);
                                const auto & dn = L.f_exp_down[static_cast<size_t>(ae.exp_id)];
                                for (int c = 0; c < m; ++c) {
                                    const size_t idx = g_off + static_cast<size_t>(c);
                                    const float * g_row = vs.gu_buf.data() + idx * static_cast<size_t>(2 * F);
                                    const float * u_row = g_row + F;
                                    float * act_dst = vs.act_buf.data() + idx * static_cast<size_t>(F);
                                    for (int j = 0; j < F; ++j) {
                                        act_dst[j] = situ_scalar(g_row[j], u_row[j], cfg_.situ_beta, inv_beta,
                                                                 cfg_.situ_linear_beta, inv_lb);
                                    }
                                    qc::tarkh::quantize_a8_tvq(act_dst, dn.K, dn.rot_in, dn.sign_in_bits,
                                                              dn.perm_in_ptr, dn.perm_in_is_u16, /*need_2d=*/false,
                                                              vs.act_xqs[idx], /*need_hbcq=*/false);
                                    vs.xqp_dn[idx] = &vs.act_xqs[idx];
                                }
                            }
                        };
                        if (pool_ && pool_->n_threads() > 1 && n_gpu >= 2u) {
                            pool_->parallel_steal(static_cast<int>(n_gpu), 1, act_quant_gpu);
                        } else {
                            act_quant_gpu(0, static_cast<int>(n_gpu));
                        }

                        for (size_t gi = 0; gi < n_gpu; ++gi) {
                            const ActiveExp & ae = active_exps[vs.gpu_as[gi]];
                            const size_t g_off = static_cast<size_t>(vs.gpu_tok_off[gi]);
                            const auto & dn = L.f_exp_down[static_cast<size_t>(ae.exp_id)];
                            const uint8_t * sbase = qpool_active
                                ? qpool_plan_.items[static_cast<size_t>(qpool_plan_.eid_to_plan[static_cast<size_t>(ae.exp_id)])].ptr
                                : nullptr;
                            if (use_tvq_moe) {
                                const qc::tarkh::TarkhVqMatrixView * wptr = &dn.tvq;
                                if (qpool_active) {
                                    vs.qpool_tvq_dn[gi] = dn.tvq;
                                    quanta_pool_.patch_tvq(ip, ae.exp_id, 1, sbase, vs.qpool_tvq_dn[gi]);
                                    wptr = &vs.qpool_tvq_dn[gi];
                                }
                                vs.tvq_dn_jobs.push_back(qc::TvqMoeJob{ wptr, vs.xqp_dn.data() + g_off, ae.count, vs.yp_dn.data() + g_off });
                            } else {
                                const qc::tarkh::HbcqMatrixView * wptr = &dn.hbcq;
                                if (qpool_active) {
                                    vs.qpool_hbcq_dn[gi] = dn.hbcq;
                                    quanta_pool_.patch_hbcq(ip, ae.exp_id, 1, sbase, vs.qpool_hbcq_dn[gi]);
                                    wptr = &vs.qpool_hbcq_dn[gi];
                                }
                                vs.dn_jobs.push_back(qc::HbcqMoeJob{ wptr, vs.xqp_dn.data() + g_off, ae.count, vs.yp_dn.data() + g_off });
                            }
                        }

                        // Stage 2: Single-Submit Batched GPU down || CPU cpu_s2!
                        if (use_tvq_moe) {
                            qc::partition_tvq_moe_waves(vk_, vs.tvq_dn_jobs, vs.waves);
                            const size_t n_w2 = vs.waves.size();
                            for (size_t wi = 0; wi < n_w2; ++wi) {
                                const size_t c0 = (wi * vs.cpu_s2.size()) / n_w2;
                                const size_t c1 = ((wi + 1u) * vs.cpu_s2.size()) / n_w2;
                                const auto & wjobs = (n_w2 == 1u) ? vs.tvq_dn_jobs : ([&]() -> const std::vector<qc::TvqMoeJob> & {
                                    vs.tvq_wave_jobs.assign(vs.tvq_dn_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].first),
                                                            vs.tvq_dn_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].second));
                                    return vs.tvq_wave_jobs;
                                })();
                                if (!vk_.gemm_tarkh_tvq_a8_batch_moe_hybrid(
                                        wjobs, [&]() { exec_cpu_slice(vs.cpu_s2, c0, c1); }, pool_)) {
                                    for (const auto & jb : wjobs) {
                                        qc::tarkh::matmul_batch_q8_ptrs(*jb.w, jb.xq_ptrs, jb.m, jb.y_ptrs, pool_);
                                    }
                                    exec_cpu_slice(vs.cpu_s2, c0, c1);
                                }
                            }
                        } else {
                            qc::partition_hbcq_moe_waves(vk_, vs.dn_jobs, vs.waves);
                            const size_t n_w2 = vs.waves.size();
                            for (size_t wi = 0; wi < n_w2; ++wi) {
                                const size_t c0 = (wi * vs.cpu_s2.size()) / n_w2;
                                const size_t c1 = ((wi + 1u) * vs.cpu_s2.size()) / n_w2;
                                const auto & wjobs = (n_w2 == 1u) ? vs.dn_jobs : ([&]() -> const std::vector<qc::HbcqMoeJob> & {
                                    vs.wave_jobs.assign(vs.dn_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].first),
                                                        vs.dn_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].second));
                                    return vs.wave_jobs;
                                })();
                                if (!vk_.gemm_tarkh_hbcq_a8_batch_moe_hybrid(
                                        wjobs, [&]() { exec_cpu_slice(vs.cpu_s2, c0, c1); }, pool_)) {
                                    for (const auto & jb : wjobs) {
                                        qc::tarkh::matmul_batch_q8_ptrs(*jb.w, jb.xq_ptrs, jb.m, jb.y_ptrs, pool_);
                                    }
                                    exec_cpu_slice(vs.cpu_s2, c0, c1);
                                }
                            }
                        }
                        vk_moe_done = true;
                    }
                }
                if (!vk_moe_done) {
                    if (qpool_active && !qpool_is_prefill && qpool_plan_.n_cold_pread > 0 &&
                        pool_ && pool_->n_threads() > 1 && n_active_exp > 1) {
                        // Speculative verify (B=2..16): launch COLD ::pread() experts FIRST across parallel threads
                        // so flash reads overlap concurrently with HOT RAM-resident experts!
                        qpool_exec_order_.clear();
                        qpool_exec_order_.reserve(static_cast<size_t>(n_active_exp));
                        for (int a : qpool_act_order_) {
                            const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(active_exps[a].exp_id)];
                            if (pidx >= 0 && qpool_plan_.items[static_cast<size_t>(pidx)].needs_pread) {
                                qpool_exec_order_.push_back(a);
                            }
                        }
                        for (int a : qpool_act_order_) {
                            const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(active_exps[a].exp_id)];
                            if (pidx < 0 || !qpool_plan_.items[static_cast<size_t>(pidx)].needs_pread) {
                                qpool_exec_order_.push_back(a);
                            }
                        }
                        const int n_ord = static_cast<int>(qpool_exec_order_.size());
                        pool_->parallel_dynamic(n_ord, [&](int a0, int a1) {
                            for (int i = a0; i < a1; ++i) run_active_one(qpool_exec_order_[static_cast<size_t>(i)]);
                        });
                    } else if (pool_ && pool_->n_threads() > 1 && n_active_exp > 1) {
                        pool_->parallel_steal(n_active_exp, 1, [&](int a0, int a1) {
                            for (int a = a0; a < a1; ++a) run_active_one(a);
                        });
                    } else {
                        for (int a = 0; a < n_active_exp; ++a) run_active_one(a);
                    }
                }
                if (const int err = qpool_io_err.load(std::memory_order_relaxed); err != 0) {
                    throw std::runtime_error("QuantaExpertPool: ::pread() failed in Inkling2 batch MoE (errno=" +
                                             std::to_string(err) + ")");
                }
                if (qpool_active && n_active_exp > 0) {
                    quanta_pool_.commit_promotions(qpool_plan_);
                    if (!qpool_is_prefill && il == n_layer_run - 1) {
                        quanta_pool_.on_decode_step_done();
                    }
                }
            } else {
                const bool gu_q2  = (L.ffn_gate_up_exps->type == TensorType::Q2_0);
                const bool has_had_dn = !L.had_signs_dn.empty();
                const int tiles_per_exp = F / 32;
                const int big_tiles_per_exp = F / 128; // 9
                const size_t gu_row_bytes = L.ffn_gate_up_exps->row_bytes();
                const size_t gu_exp_bytes = L.ffn_gate_up_exps->slice_bytes();
                const TensorType gu_type = L.ffn_gate_up_exps->type;
                const TensorType dn_type = L.ffn_down_exps->type;
                const bool dn_q2 = (dn_type == TensorType::Q2_0);
                const int pre_per_exp = F / 64;

                pool_->parallel_steal(n_active_exp * big_tiles_per_exp, 1, [&](int t0, int t1) {
                    alignas(64) static thread_local float g_tmp[kMaxBatch][128];
                    alignas(64) static thread_local float u_tmp[kMaxBatch][128];
                    alignas(64) float act_tmp[128];
                    for (int t = t0; t < t1; ++t) {
                        const ActiveExp & ae = active_exps[t / big_tiles_per_exp];
                        const int bt = t % big_tiles_per_exp;
                        const int j0 = bt * 128;
                        const int m = ae.count;
                        const uint8_t * exp_base = L.ffn_gate_up_exps->data + static_cast<size_t>(ae.exp_id) * gu_exp_bytes;
                        const float g_scale = L.ffn_gate_up_s ? L.ffn_gate_up_s[ae.exp_id] : 1.0f;

                        float * gd[kMaxBatch], * ud[kMaxBatch];
                        const PreQ8_0_64 * pr[kMaxBatch];
                        const float * xf[kMaxBatch];
                        const BlockQ8_0 * xq8[kMaxBatch];
                        const BlockQ8_K * xq8k[kMaxBatch];
                        for (int c = 0; c < m; ++c) {
                            const int bi = ae.b_idx[c];
                            gd[c] = g_tmp[c] - j0;
                            ud[c] = u_tmp[c] - (F + j0);
                            pr[c] = gu_pre_ptrs[bi];
                            xf[c] = gu_f32[bi];
                            xq8[c] = gu_q8[bi];
                            xq8k[c] = gu_q8k_ptrs[bi];
                        }
                        if (gu_q2 && cfg_.q2_vq16) {
                            matvec_q2_0_vq16_pre_batch(exp_base, gu_row_bytes, E, j0, j0 + 128, pr, m, gd);
                            matvec_q2_0_vq16_pre_batch(exp_base, gu_row_bytes, E, F + j0, F + j0 + 128, pr, m, ud);
                        } else if (gu_q2) {
                            matvec_q2_0_pre_batch(exp_base, gu_row_bytes, E, j0, j0 + 128, pr, m, gd, cfg_.q2_sym);
                            matvec_q2_0_pre_batch(exp_base, gu_row_bytes, E, F + j0, F + j0 + 128, pr, m, ud, cfg_.q2_sym);
                        } else {
                            matvec_rows_batch(gu_type, exp_base, gu_row_bytes, E, j0, j0 + 128, xf, xq8, xq8k, m, gd);
                            matvec_rows_batch(gu_type, exp_base, gu_row_bytes, E, F + j0, F + j0 + 128, xf, xq8, xq8k, m, ud);
                        }
                        for (int c = 0; c < m; ++c) {
                            for (int i = 0; i < 128; ++i) {
                                act_tmp[i] = situ_scalar(g_tmp[c][i] * g_scale, u_tmp[c][i] * g_scale,
                                                         cfg_.situ_beta, inv_beta, cfg_.situ_linear_beta, inv_lb);
                            }
                            if (has_had_dn) {
                                hadamard_rotate_128(act_tmp, L.had_signs_dn.data() + j0, act_tmp, 128);
                            }
                            BlockQ8_0 * dst_q8 = &b_moe_act_q8_[ae.slot_idx[c] * tiles_per_exp + bt * 4];
                            quantize_q8_0(act_tmp, dst_q8, 128);
                            if (dn_q2) {
                                prepare_q8_0_64(dst_q8, &b_moe_dn_pre_q8_[ae.slot_idx[c] * pre_per_exp + bt * 2], 128);
                            }
                        }
                    }
                });

                // DEDUPLICATED MoE DOWN: read each unique active expert ONCE for all tokens that chose it!
                const size_t dn_row_bytes = L.ffn_down_exps->row_bytes();
                const size_t dn_exp_bytes = L.ffn_down_exps->slice_bytes();

                constexpr int kSlices = 4;
                const int slice_rows = E / kSlices;
                pool_->parallel_steal(n_active_exp * kSlices, 1, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const ActiveExp & ae = active_exps[t / kSlices];
                        const int s = t % kSlices;
                        const int r0 = s * slice_rows;
                        const int r1 = r0 + slice_rows;
                        const int m = ae.count;
                        const uint8_t * exp_base = L.ffn_down_exps->data + static_cast<size_t>(ae.exp_id) * dn_exp_bytes;
                        float * dptrs[kMaxBatch];
                        const PreQ8_0_64 * pr[kMaxBatch];
                        const BlockQ8_0 * aq[kMaxBatch];
                        for (int c = 0; c < m; ++c) {
                            const int sl = ae.slot_idx[c];
                            dptrs[c] = b_moe_dn_tmp_.data() + static_cast<size_t>(sl) * E;
                            pr[c] = &b_moe_dn_pre_q8_[sl * pre_per_exp];
                            aq[c] = &b_moe_act_q8_[sl * tiles_per_exp];
                        }
                        if (dn_q2 && cfg_.q2_vq16) {
                            matvec_q2_0_vq16_pre_batch(exp_base, dn_row_bytes, F, r0, r1, pr, m, dptrs);
                        } else if (dn_q2) {
                            matvec_q2_0_pre_batch(exp_base, dn_row_bytes, F, r0, r1, pr, m, dptrs, cfg_.q2_sym);
                        } else {
                            matvec_rows_batch(dn_type, exp_base, dn_row_bytes, F, r0, r1, nullptr, aq, nullptr, m, dptrs);
                        }
                    }
                });
            }

            // Reduce expert outputs + causal ffn_post_conv + residual add
            for (int b = 0; b < B; ++b) {
                std::memset(b_cur_[b].data(), 0, static_cast<size_t>(E) * sizeof(float));
                for (int k = 0; k < top_k_eff[b]; ++k) {
                    const int eid = top_ids[b][k];
                    const float w = top_w[b][k] * (L.ffn_down_s ? L.ffn_down_s[eid] : 1.0f);
                    const float * src = b_moe_dn_tmp_.data() + static_cast<size_t>(b * K + k) * E;
#if defined(__aarch64__)
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (int i = 0; i < E; i += 4) {
                        vst1q_f32(b_cur_[b].data() + i, vfmaq_f32(vld1q_f32(b_cur_[b].data() + i), vld1q_f32(src + i), vw));
                    }
#else
                    for (int i = 0; i < E; ++i) b_cur_[b][i] += w * src[i];
#endif
                }
                apply_shortconv(b_cur_[b].data(), L.ffn_post_conv, nullptr, cf[il].data(), E, 1);
                if (save_snaps) verify_snaps_[b].conv_ffn[il] = cf[il];
                add_f32(b_cur_[b].data(), b_ffn_inp_[b].data(), E);
                if (!draft_mode && steer_ && steer_->active()) {
                    steer_->apply_layer_inplace(il, b_cur_[b].data(), E);
                }
            }
            if (!draft_mode && df2_n_taps_ > 0 && il < static_cast<int>(df2_tap_slot_.size()) && df2_tap_slot_[static_cast<size_t>(il)] >= 0) {
                const size_t stride = static_cast<size_t>(df2_n_taps_) * static_cast<size_t>(E);
                if (df2_batch_taps_.size() < static_cast<size_t>(B) * stride) {
                    df2_batch_taps_.resize(static_cast<size_t>(B) * stride);
                }
                const size_t sl_off = static_cast<size_t>(df2_tap_slot_[static_cast<size_t>(il)]) * static_cast<size_t>(E);
                for (int b = 0; b < B; ++b) {
                    std::memcpy(df2_batch_taps_.data() + static_cast<size_t>(b) * stride + sl_off,
                                b_cur_[b].data(), static_cast<size_t>(E) * sizeof(float));
                }
            }
        }

        // Always compute post-output_norm hidden states for all B tokens (< 0.04 ms/tok, feeds EAGLE-3 KV & DFlash2 final tap!)
        chunk_hidden_.resize(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            chunk_hidden_[b].resize(E);
            const float * ptrs[32];
            for (int bi = 0; bi < n_blocks; ++bi) ptrs[bi] = b_blocks_[b][bi].data();
            ptrs[n_blocks] = b_cur_[b].data();
            mix_multi_ptrs(ptrs, n_blocks + 1, output_res_query_, 1, msg_tmp_);
            rms_norm(chunk_hidden_[b].data(), msg_tmp_[0].data(), output_norm_, E, cfg_.rms_eps);
        }
        if (!draft_mode && df2_n_taps_ > 0 && static_cast<size_t>(cfg_.n_layer) < df2_tap_slot_.size() &&
            df2_tap_slot_[static_cast<size_t>(cfg_.n_layer)] >= 0) {
            const size_t stride = static_cast<size_t>(df2_n_taps_) * static_cast<size_t>(E);
            if (df2_batch_taps_.size() < static_cast<size_t>(B) * stride) {
                df2_batch_taps_.resize(static_cast<size_t>(B) * stride);
            }
            const size_t sl_off = static_cast<size_t>(df2_tap_slot_[static_cast<size_t>(cfg_.n_layer)]) * static_cast<size_t>(E);
            for (int b = 0; b < B; ++b) {
                std::memcpy(df2_batch_taps_.data() + static_cast<size_t>(b) * stride + sl_off,
                            chunk_hidden_[b].data(), static_cast<size_t>(E) * sizeof(float));
            }
        }

        // Batched lm_head ONLY for tokens [logits_from..B-1]
        if (logits_from < B) {
            const int n_out = B - logits_from;
            batch_logits_.resize(static_cast<size_t>(n_out));
            batch_hidden_.resize(static_cast<size_t>(n_out));
            const int V = cfg_.n_vocab;
            const float cap = cfg_.logit_softcap;
            const float inv_cap = cap > 0.0f ? (1.0f / cap) : 0.0f;

            if (tarkh_mode_) {
                const size_t pad_v = static_cast<size_t>(std::max(cfg_.n_vocab, tarkh_lm_head_.N));
                if (static_cast<int>(b_tarkh_logits_buf_.size()) < n_out) {
                    const size_t old_sz = b_tarkh_logits_buf_.size();
                    b_tarkh_logits_buf_.resize(static_cast<size_t>(n_out));
                    for (size_t j = old_sz; j < static_cast<size_t>(n_out); ++j) {
                        b_tarkh_logits_buf_[j].resize(pad_v);
                    }
                }
                const float * hf[kMaxBatch];
                float * lp_buf[kMaxBatch];
                for (int j = 0; j < n_out; ++j) {
                    const int b = logits_from + j;
                    batch_logits_[j].resize(static_cast<size_t>(V));
                    batch_hidden_[j] = chunk_hidden_[b];
                    hf[j] = batch_hidden_[j].data();
                    lp_buf[j] = b_tarkh_logits_buf_[static_cast<size_t>(j)].data();
                }
                const int32_t * l_toks = (logits_from == 0 && n_out >= 2 && n_out == B) ? tokens : nullptr;
                uint64_t dead_mask = 0;
                if (draft_mode && tarkh_draft_hot_head_.valid()) {
                    qc::tarkh::hot_head_indexed_cascade_batch(
                        tarkh_lm_head_, tarkh_draft_hot_head_, hf, n_out, lp_buf, V, 1e-6f, 199984, V, pool_,
                        nullptr, nullptr, nullptr, nullptr);
                } else if (opts_.hot_head_tau <= 0.0f || !tarkh_hot_head_.valid()) {
                    // Inkling-2 o200k vocab places all 50K space-prefixed (Ġ) words in [149859..199997],
                    // so pass [149856..166240) as hot2 band to reject dead speculative branches in 10% of rows!
                    const int h2_lo = (V >= 170000) ? 149856 : 0;
                    const int h2_hi = (V >= 170000) ? 166240 : 0;
                    qc::tarkh::exact_lm_head_batch(
                        tarkh_lm_head_, &tarkh_exact_head_idx_, hf, n_out, lp_buf, V, 199984, V, pool_,
                        exact_spec_greedy_, l_toks, nullptr,
                        exact_probe_ids_.empty() ? nullptr : exact_probe_ids_.data(),
                        static_cast<int>(exact_probe_ids_.size()), cap > 0.0f ? cap * 8.0f : 0.0f,
                        &tarkh_exact_pruned_tokens_, &tarkh_exact_skipped_strips_,
                        h2_lo, h2_hi, &dead_mask);
                } else {
                    qc::tarkh::hot_head_indexed_cascade_batch(
                        tarkh_lm_head_, tarkh_hot_head_, hf, n_out, lp_buf, V, opts_.hot_head_tau, 199984, V, pool_,
                        &prof_.lm_head_hot_hits, &prof_.lm_head_cold_fallbacks, l_toks, nullptr);
                }
                for (int j = 0; j < n_out; ++j) {
                    if (j < 64 && (dead_mask & (uint64_t(1) << static_cast<unsigned>(j)))) {
                        std::fill_n(batch_logits_[j].data(), static_cast<size_t>(V), cap > 0.0f ? -cap : -1e30f);
                        continue;
                    }
                    if (cap > 0.0f) {
                        const float * src = lp_buf[j];
                        float * dst = batch_logits_[j].data();
                        for (int i = 0; i < V; ++i) {
                            const float v = src[i];
                            // Tarkh-Turbo v16.11: skip fast_tanhf on cold -1e30 sentinel rows (25x fewer tanh calls on Hot-8K!)
                            dst[i] = (v > -1e20f) ? (cap * fast_tanhf(v * inv_cap)) : -cap;
                        }
                    } else {
                        std::memcpy(batch_logits_[j].data(), lp_buf[j], static_cast<size_t>(V) * sizeof(float));
                    }
                }
            } else {
                const bool head_q8k = type_uses_q8k(output_w_->type);
                const float * hf[kMaxBatch];
                const BlockQ8_0 * hq8[kMaxBatch];
                const BlockQ8_K * hq8k[kMaxBatch];
                float * lptrs[kMaxBatch];

                for (int j = 0; j < n_out; ++j) {
                    const int b = logits_from + j;
                    batch_logits_[j].resize(cfg_.n_vocab);
                    batch_hidden_[j] = chunk_hidden_[b];
                    if (head_q8k) quantize_q8_K(batch_hidden_[j].data(), b_x_q8k_[j].data(), E);
                    else quantize_q8_0(batch_hidden_[j].data(), b_x_q8_[0][j].data(), E);
                    hf[j] = batch_hidden_[j].data();
                    hq8[j] = b_x_q8_[0][j].data();
                    hq8k[j] = b_x_q8k_[j].data();
                    lptrs[j] = batch_logits_[j].data();
                }

                if (hot_head_active() && !head_q8k) {
                    const int n_hot = static_cast<int>(hot_ids_.size());
                    b_hot_logits_.resize(static_cast<size_t>(n_out));
                    float * hot_ptrs[kMaxBatch];
                    const PreQ8_0_32 * h_p32[kMaxBatch];
                    for (int j = 0; j < n_out; ++j) {
                        b_hot_logits_[j].resize(static_cast<size_t>(n_hot));
                        hot_ptrs[j] = b_hot_logits_[j].data();
                        prepare_q8_0_32(hq8[j], b_x_pre32_[0][j].data(), E);
                        h_p32[j] = b_x_pre32_[0][j].data();
                    }
                    pool_->parallel_steal(n_hot, 512, [&](int r0, int r1) {
                        matvec_packed_q4_0_pre_batch(p_hot_output_w_, r0, r1, h_p32, n_out, hot_ptrs);
                    });
                    const float * cold_hf[kMaxBatch];
                    const BlockQ8_0 * cold_hq8[kMaxBatch];
                    const PreQ8_0_32 * cold_hp32[kMaxBatch];
                    const BlockQ8_K * cold_hq8k[kMaxBatch];
                    float * cold_lptrs[kMaxBatch];
                    int n_cold = 0;
                    // Check margin on RAW pre-softcap logits so tanh(x/30)*30 compression does not force 201k cold fallback!
                    for (int j = 0; j < n_out; ++j) {
                        float top1 = -1e30f, top2 = -1e30f;
                        const float * hl = hot_ptrs[j];
                        for (int i = 0; i < n_hot; ++i) {
                            const float v = hl[i];
                            if (v > top1) { top2 = top1; top1 = v; }
                            else if (v > top2) { top2 = v; }
                        }
                        if (top1 - top2 >= opts_.hot_head_tau) {
                            ++prof_.lm_head_hot_hits;
                            std::fill(batch_logits_[j].begin(), batch_logits_[j].end(), -1e9f);
                            if (cap > 0.0f) {
                                for (int i = 0; i < n_hot; ++i) {
                                    batch_logits_[j][hot_ids_[i]] = cap * fast_tanhf(hl[i] * inv_cap);
                                }
                            } else {
                                for (int i = 0; i < n_hot; ++i) {
                                    batch_logits_[j][hot_ids_[i]] = hl[i];
                                }
                            }
                        } else {
                            ++prof_.lm_head_cold_fallbacks;
                            cold_hf[n_cold] = hf[j];
                            cold_hq8[n_cold] = hq8[j];
                            cold_hp32[n_cold] = h_p32[j];
                            cold_hq8k[n_cold] = hq8k[j];
                            cold_lptrs[n_cold] = lptrs[j];
                            ++n_cold;
                        }
                    }
                    if (n_cold > 0) {
                        pool_->parallel_steal(V, 1024, [&](int r0, int r1) {
                            if (p_output_w_.valid()) {
                                matvec_packed_q4_0_pre_batch(p_output_w_, r0, r1, cold_hp32, n_cold, cold_lptrs);
                            } else {
                                matvec_rows_batch(output_w_->type, output_w_->data, output_w_->row_bytes(), E,
                                                  r0, r1, cold_hf, cold_hq8, cold_hq8k, n_cold, cold_lptrs);
                            }
                            if (cap > 0.0f) {
                                for (int j = 0; j < n_cold; ++j) {
                                    for (int i = r0; i < r1; ++i) cold_lptrs[j][i] = cap * fast_tanhf(cold_lptrs[j][i] * inv_cap);
                                }
                            }
                        });
                    }
                } else {
                    const PreQ8_0_32 * h_p32_full[kMaxBatch];
                    if (p_output_w_.valid()) {
                        for (int j = 0; j < n_out; ++j) {
                            prepare_q8_0_32(hq8[j], b_x_pre32_[0][j].data(), E);
                            h_p32_full[j] = b_x_pre32_[0][j].data();
                        }
                    }
                    pool_->parallel_steal(V, 1024, [&](int r0, int r1) {
                        if (p_output_w_.valid()) {
                            matvec_packed_q4_0_pre_batch(p_output_w_, r0, r1, h_p32_full, n_out, lptrs);
                        } else {
                            matvec_rows_batch(output_w_->type, output_w_->data, output_w_->row_bytes(), E,
                                              r0, r1, hf, hq8, hq8k, n_out, lptrs);
                        }
                        if (cap > 0.0f) {
                            for (int j = 0; j < n_out; ++j) {
                                for (int i = r0; i < r1; ++i) lptrs[j][i] = cap * fast_tanhf(lptrs[j][i] * inv_cap);
                            }
                        }
                    });
                }
            }
            logits_ = batch_logits_.back();
            last_hidden_ = batch_hidden_.back();
        } else {
            batch_logits_.clear();
            batch_hidden_.clear();
        }

        cur_pos += B;
        if (!draft_mode) prof_.tokens += B;
        pool_->end_active();
    }

    BlockQ8_0 * kv_k_ptr(int il, int slot, int hkv) { return kv_.k_ptr(il, slot, hkv); }
    BlockQ8_0 * kv_v_ptr(int il, int slot, int hkv) { return kv_.v_ptr(il, slot, hkv); }

    static const float * as_f32(const TensorInfo * t) {
        return t ? reinterpret_cast<const float *>(t->data) : nullptr;
    }

    void pack_one(const TensorInfo * src, PackedQ4_0 & dst, bool * is_q2 = nullptr, AdrenoVk::Buf * vk_uma = nullptr) {
        if (!src || (src->type != TensorType::Q4_0 && src->type != TensorType::Q2_0)) return;
        const bool q2 = (src->type == TensorType::Q2_0);
        if (is_q2) *is_q2 = q2;
        const int rows = static_cast<int>(src->ne[1]);
        const int cols = static_cast<int>(src->ne[0]);
        if (!q2 && vk_uma && vk_.unified_uma()) {
            const size_t bytes = PackedQ4_0::required_bytes(rows, cols, 32);
            if (vk_.alloc_uma(bytes, *vk_uma) && vk_uma->mapped) {
                dst.attach_external(vk_uma->mapped, rows, cols, 32);
            } else {
                dst.allocate(rows, cols, 32);
            }
        } else {
            dst.allocate(rows, cols, q2 ? 64 : 32);
        }
        const int n_groups = (rows + 3) / 4;
        pool_->parallel_steal(n_groups, 16, [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g) {
                dst.pack_row_group(*src, g * 4);
            }
        });
        if (vk_uma && vk_uma->mapped) {
            vk_.flush_uma(*vk_uma);
        }
        if (gguf_) gguf_->drop_tensor_page_cache(*src);
    }

    void pack_dense_q4_weights() {
        pool_->begin_active();
        for (int i = 0; i < cfg_.n_layer_phys; ++i) {
            const bool is_core = (i >= cfg_.loop_core_start && i < cfg_.loop_core_end);
            if (opts_.pack_core_only && !is_core) continue;
            auto & L = layers_[i];
            // Back ALL physical layers Q & O with zero-copy Adreno 750 UMA when enabled (0 extra RAM via drop_tensor_page_cache!)
            pack_one(L.wq, L.pq, &L.pq_is_q2, opts_.use_adreno_prefill ? &L.vk_pq : nullptr);
            pack_one(L.wgate, L.pg, &L.pg_is_q2);
            pack_one(L.wk, L.pk, &L.pk_is_q2);
            pack_one(L.wv, L.pv, &L.pv_is_q2);
            pack_one(L.wrel, L.prel);
            pack_one(L.wo, L.po, &L.po_is_q2, opts_.use_adreno_prefill ? &L.vk_po : nullptr);
        }
        if (opts_.pack_lm_head) {
            pack_one(output_w_, p_output_w_);
        }
        pool_->end_active();
    }

    void tarkh_embed_row(int32_t token_id, float * out) const {
        if (token_id < 0 || token_id >= tarkh_emb_rows_) {
            throw std::runtime_error("Inkling2 TARKH: token_id out of range (" + std::to_string(token_id) + ")");
        }
        if (tarkh_emb_kind_ == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::decode_int8row_f32(tarkh_emb_i8_, token_id, out);
        } else if (tarkh_emb_kind_ == qc::tarkh::StorageKind::PackedRow) {
            qc::tarkh::decode_packedrow_f32(tarkh_emb_pr_, token_id, out);
        } else if (tarkh_emb_kind_ == qc::tarkh::StorageKind::TarkhVQ) {
            qc::tarkh::decode_tvq_row_orig_f32(tarkh_emb_tvq_, token_id, out);
        } else if (tarkh_emb_kind_ == qc::tarkh::StorageKind::TarkhBCQ) {
            qc::tarkh::decode_hbcq_row_orig_f32(tarkh_emb_hbcq_, token_id, out);
        } else {
            std::memcpy(out, tarkh_emb_exact_.data() + static_cast<size_t>(token_id) * static_cast<size_t>(cfg_.n_embd),
                        static_cast<size_t>(cfg_.n_embd) * sizeof(float));
        }
    }

    void load_tarkh_config(const std::string & dir, int override_k) {
        using qc::tarkh::JsonValue;
        JsonValue owned_root;
        const JsonValue * root_ptr = nullptr;
        const std::string cfg_path = dir + "/config.json";
        if (tarkh_file_.has_embedded_file("config.json")) {
            owned_root = qc::tarkh::JsonParser(tarkh_file_.embedded_file("config.json")).parse();
            root_ptr = &owned_root;
        } else if (inkling2_tarkh_detail::file_exists(cfg_path)) {
            owned_root = qc::tarkh::JsonParser(inkling2_tarkh_detail::read_text_file(cfg_path)).parse();
            root_ptr = &owned_root;
        } else if (const JsonValue * jm = tarkh_file_.meta_json().find("model");
                   jm && jm->is_object()) {
            if (const JsonValue * jc = jm->find("config"); jc && jc->is_object()) {
                root_ptr = jc;
            }
        }
        if (!root_ptr || !root_ptr->is_object()) {
            throw std::runtime_error("Inkling2 TARKH: missing config.json next to .tarkh file and no meta.model.config");
        }
        const JsonValue & root = *root_ptr;
        const JsonValue * tc_ptr = root.find("text_config");
        const JsonValue & tc = (tc_ptr && tc_ptr->is_object()) ? *tc_ptr : root;

        auto find_key = [&](const char * k) -> const JsonValue * {
            if (const JsonValue * v = tc.find(k)) return v;
            if (&tc != &root) return root.find(k);
            return nullptr;
        };
        auto get_i = [&](std::initializer_list<const char *> keys, int def) -> int {
            for (const char * k : keys) {
                if (const JsonValue * v = find_key(k); v && v->is_int()) return static_cast<int>(v->ival);
            }
            return def;
        };
        auto get_f = [&](std::initializer_list<const char *> keys, float def) -> float {
            for (const char * k : keys) {
                if (const JsonValue * v = find_key(k); v && v->is_number()) return static_cast<float>(v->as_double());
            }
            return def;
        };

        std::string model_type;
        if (const JsonValue * mt = root.find("model_type"); mt && mt->is_string()) model_type = mt->sval;
        else if (const JsonValue * mt2 = tc.find("model_type"); mt2 && mt2->is_string()) model_type = mt2->sval;
        if (!model_type.empty() &&
            model_type != "inkling2_loop" && model_type != "inkling2_loop_text" &&
            model_type != "inkling2" && model_type != "inkling2_text") {
            throw std::runtime_error("Inkling2 TARKH: unsupported model_type '" + model_type + "'");
        }

        cfg_ = Inkling2Config{};
        cfg_.n_layer_phys = get_i({"num_hidden_layers"}, 24);
        cfg_.n_embd       = get_i({"hidden_size"}, 2304);
        cfg_.n_head       = get_i({"num_attention_heads"}, 24);
        cfg_.n_head_kv    = get_i({"num_key_value_heads"}, 8);
        cfg_.n_head_dim   = get_i({"head_dim"}, cfg_.n_embd / std::max(1, cfg_.n_head));
        cfg_.n_ff_exp     = get_i({"moe_intermediate_size", "intermediate_size"}, 1152);
        cfg_.n_expert     = get_i({"n_routed_experts", "num_local_experts", "num_experts"}, 128);
        const int cfg_k   = get_i({"num_experts_per_tok"}, 8);
        cfg_.n_expert_used = override_k > 0 ? override_k : cfg_k;
        cfg_.n_conv       = get_i({"conv_kernel_size", "sconv_kernel_size", "shortconv_kernel_size"}, 4);
        cfg_.n_rel        = get_i({"d_rel", "relative_length", "rel_dim"}, 16);
        cfg_.n_rel_extent = get_i({"rel_extent", "relative_extent"}, 1024);
        cfg_.n_swa        = get_i({"sliding_window_size", "sliding_window"}, 1024);
        cfg_.n_vocab_padded = get_i({"vocab_size"}, 201024);
        cfg_.n_vocab      = get_i({"unpadded_vocab_size"}, cfg_.n_vocab_padded);
        cfg_.attn_res_block_size = get_i({"n_layers_per_attn_res_block", "attn_res_block_size"}, 6);
        cfg_.log_scale_floor     = get_i({"log_scaling_n_floor", "log_scale_floor"}, 8192);
        cfg_.log_scale_alpha     = get_f({"log_scaling_alpha", "log_scale_alpha"}, 0.1f);
        cfg_.rms_eps             = get_f({"rms_norm_eps"}, 1e-6f);
        cfg_.qk_clip             = get_f({"qk_l2_clip_threshold", "qk_clip"}, 22.627417f);
        cfg_.rel_clip            = get_f({"rel_l2_clip_threshold", "rel_clip"}, 8.0f);
        cfg_.situ_beta           = get_f({"mlp_gate_softcap", "situ_beta"}, 4.0f);
        cfg_.situ_linear_beta    = get_f({"mlp_up_softcap", "situ_linear_beta"}, 25.0f);
        cfg_.expert_weights_scale = get_f({"route_scale", "routed_scaling_factor", "expert_weights_scale"}, 8.0f);
        cfg_.logit_softcap       = get_f({"final_logit_softcapping", "logit_softcap"}, 30.0f);

        // Parse loop configuration: supports both native nested `loop_config` and flat `loop_*` attributes.
        cfg_.n_loop_pass = 1;
        cfg_.loop_core_start = 0;
        cfg_.loop_core_end = 0;
        cfg_.loop_gate_rank = 64;
        if (const JsonValue * jloop = find_key("loop_config"); jloop && jloop->is_object()) {
            auto lget_i = [&](const char * k, int def) -> int {
                const JsonValue * v = jloop->find(k);
                return (v && v->is_int()) ? static_cast<int>(v->ival) : def;
            };
            cfg_.n_loop_pass     = lget_i("num_passes", 1);
            cfg_.loop_core_start = lget_i("core_start", 0);
            cfg_.loop_core_end   = lget_i("core_end", 0);
            cfg_.loop_gate_rank  = lget_i("gate_rank", 64);
        } else {
            const int lp = get_i({"loop_num_passes", "num_loops"}, 1);
            if (lp > 1) {
                cfg_.n_loop_pass     = lp;
                cfg_.loop_core_start = get_i({"loop_layer_index_start", "loop_core_start"}, 6);
                cfg_.loop_core_end   = get_i({"loop_layer_index_end", "loop_core_end"}, 18);
                cfg_.loop_gate_rank  = get_i({"loop_gate_rank", "controller_rank", "message_gate_rank"}, 64);
            }
        }
        cfg_.n_layer = cfg_.n_layer_phys + cfg_.loop_n_extra();

        if (cfg_.n_layer_phys <= 0 || cfg_.n_embd <= 0 || cfg_.n_head <= 0 || cfg_.n_head_kv <= 0 ||
            (cfg_.n_head % cfg_.n_head_kv) != 0 || cfg_.n_head_dim <= 0 || (cfg_.n_head_dim % 32) != 0 ||
            cfg_.n_conv != 4 || cfg_.n_vocab <= 0 || cfg_.n_vocab > cfg_.n_vocab_padded) {
            throw std::runtime_error("Inkling2 TARKH: invalid model dimensions in config.json");
        }
        if (cfg_.n_loop_pass > 1) {
            if (cfg_.loop_core_start <= 0 || cfg_.loop_core_start >= cfg_.loop_core_end ||
                cfg_.loop_core_end > cfg_.n_layer_phys ||
                (cfg_.loop_core_start % cfg_.attn_res_block_size) != 0 ||
                ((cfg_.loop_core_end - cfg_.loop_core_start) % cfg_.attn_res_block_size) != 0) {
                throw std::runtime_error("Inkling2 TARKH: invalid loop range vs attn_res_block_size");
            }
        }

        // Physical per-layer SWA pattern from `layer_types`, `local_layer_ids`, or TARKH tensor inspection
        std::vector<bool> p_swa(static_cast<size_t>(cfg_.n_layer_phys), true);
        if (const JsonValue * jlt = find_key("layer_types");
            jlt && jlt->is_array() && static_cast<int>(jlt->arr.size()) == cfg_.n_layer_phys) {
            for (int ip = 0; ip < cfg_.n_layer_phys; ++ip) {
                const auto & v = jlt->arr[static_cast<size_t>(ip)];
                p_swa[static_cast<size_t>(ip)] =
                    v.is_string() && (v.sval == "hybrid_sliding" || v.sval == "sliding_attention");
            }
        } else if (const JsonValue * jloc = find_key("local_layer_ids"); jloc && jloc->is_array()) {
            p_swa.assign(static_cast<size_t>(cfg_.n_layer_phys), false);
            for (const auto & v : jloc->arr) {
                if (v.is_int() && v.ival >= 0 && v.ival < cfg_.n_layer_phys) {
                    p_swa[static_cast<size_t>(v.ival)] = true;
                }
            }
        } else {
            const std::string & lp_pfx = tarkh_file_.names().layers;
            for (int ip = 0; ip < cfg_.n_layer_phys; ++ip) {
                p_swa[static_cast<size_t>(ip)] =
                    tarkh_file_.has_tensor(lp_pfx + std::to_string(ip) + ".attn_norm.weight");
            }
        }

        cfg_.is_swa.resize(static_cast<size_t>(cfg_.n_layer));
        for (int il = 0; il < cfg_.n_layer; ++il) {
            cfg_.is_swa[static_cast<size_t>(il)] = p_swa[static_cast<size_t>(cfg_.loop_layer(il))];
        }
    }

    void load_tarkh_weights() {
        const auto & names = tarkh_file_.names();
        const std::string & layers_pfx = names.layers;   // e.g. "model.llm.layers."
        const std::string & experts_mod = names.experts; // e.g. "mlp.experts"
        std::string model_pfx = "model.llm.";
        if (layers_pfx.size() >= 7 && layers_pfx.compare(layers_pfx.size() - 7, 7, "layers.") == 0) {
            model_pfx = layers_pfx.substr(0, layers_pfx.size() - 7);
        }

        const int E = cfg_.n_embd;
        const int H = cfg_.n_head;
        const int Hkv = cfg_.n_head_kv;
        const int D = cfg_.n_head_dim;
        const int F = cfg_.n_ff_exp;
        const int C = cfg_.n_conv;
        const int n_q_dim = H * D;
        const int n_kv_dim = Hkv * D;

        auto load_exact_vec = [&](const std::string & name, size_t expect_numel) -> std::vector<float> {
            std::vector<float> v = tarkh_file_.decode_rotated_f32(name);
            if (v.size() != expect_numel) {
                throw std::runtime_error("Inkling2 TARKH: numel mismatch for '" + name +
                                         "' (got " + std::to_string(v.size()) + ", expected " +
                                         std::to_string(expect_numel) + ")");
            }
            return v;
        };

        // 1. Embedding (`int8row` / `packedrow` / `exact`) + embed_norm
        {
            const auto & emb_rec = tarkh_file_.tensor(names.embedding);
            if (emb_rec.shape.size() != 2 || static_cast<int>(emb_rec.shape[1]) != E ||
                static_cast<int>(emb_rec.shape[0]) < cfg_.n_vocab) {
                throw std::runtime_error("Inkling2 TARKH: invalid embedding shape for '" + names.embedding + "'");
            }
            tarkh_emb_kind_ = emb_rec.kind;
            tarkh_emb_rows_ = static_cast<int>(emb_rec.shape[0]);
            tarkh_emb_exact_.clear();
            if (tarkh_emb_kind_ == qc::tarkh::StorageKind::Int8Row) {
                tarkh_emb_i8_ = emb_rec.as_int8row();
            } else if (tarkh_emb_kind_ == qc::tarkh::StorageKind::PackedRow) {
                tarkh_emb_pr_ = emb_rec.as_packedrow();
            } else if (tarkh_emb_kind_ == qc::tarkh::StorageKind::TarkhVQ && emb_rec.rot_out <= 1) {
                tarkh_emb_tvq_ = emb_rec.as_tvq();
            } else if (tarkh_emb_kind_ == qc::tarkh::StorageKind::TarkhBCQ && emb_rec.rot_out <= 1) {
                tarkh_emb_hbcq_ = emb_rec.as_hbcq();
            } else if (tarkh_emb_kind_ == qc::tarkh::StorageKind::Exact) {
                tarkh_emb_exact_ = tarkh_file_.decode_rotated_f32(names.embedding);
            } else {
                throw std::runtime_error("Inkling2 TARKH: unsupported embedding kind for '" + names.embedding + "'");
            }
        }
        tarkh_tok_norm_ = load_exact_vec(model_pfx + "embed_norm.weight", static_cast<size_t>(E));
        tok_norm_ = tarkh_tok_norm_.data();

        // 2. Final norm + output attn_res query + unembed head (padded rows sliced to n_vocab at runtime)
        tarkh_output_norm_ = load_exact_vec(model_pfx + "norm.weight", static_cast<size_t>(E));
        output_norm_ = tarkh_output_norm_.data();
        tarkh_output_res_query_ = load_exact_vec(model_pfx + "attn_res.output_query", static_cast<size_t>(E));
        output_res_query_ = tarkh_output_res_query_.data();

        tarkh_lm_head_.bind(tarkh_file_, names.head, -1, E, /*allow_exact_i8=*/false);
        if (tarkh_lm_head_.N < cfg_.n_vocab) {
            throw std::runtime_error("Inkling2 TARKH: unembed rows (" + std::to_string(tarkh_lm_head_.N) +
                                     ") < n_vocab (" + std::to_string(cfg_.n_vocab) + ")");
        }
        tarkh_exact_head_idx_.build(tarkh_lm_head_, pool_);

        // 3. Cross-pass loop attention-residual queries
        if (cfg_.n_loop_pass > 1) {
            const size_t n_q = static_cast<size_t>(2) * static_cast<size_t>(cfg_.loop_core_end - cfg_.loop_core_start) * static_cast<size_t>(E);
            tarkh_loop_res_query_    = load_exact_vec(model_pfx + "middle_cycle_cross_pass_queries", n_q);
            tarkh_loop_kv_res_query_ = load_exact_vec(model_pfx + "middle_cycle_cross_pass_kv_queries", n_q);
            loop_res_query_    = tarkh_loop_res_query_.data();
            loop_kv_res_query_ = tarkh_loop_kv_res_query_.data();

            // Infer loop_gate_rank directly from the first looped controller if config didn't specify it
            const std::string c0 = layers_pfx + std::to_string(cfg_.loop_core_start) + ".controllers.attn.down_weight";
            const auto & crec = tarkh_file_.tensor(c0);
            if (crec.shape.size() == 2 && crec.shape[0] > 0) {
                cfg_.loop_gate_rank = static_cast<int>(crec.shape[0]);
            }
        } else {
            loop_res_query_ = nullptr;
            loop_kv_res_query_ = nullptr;
        }

        // 4. Physical decoder layers
        layers_.clear();
        layers_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        static const char * kMods[4] = {"attn", "k", "v", "mlp"};

        for (int ip = 0; ip < cfg_.n_layer_phys; ++ip) {
            auto & L = layers_[static_cast<size_t>(ip)];
            const std::string p = layers_pfx + std::to_string(ip) + ".";

            // Determine physical SWA status from logical schedule (find first visit of physical layer ip)
            bool is_swa = true;
            for (int il = 0; il < cfg_.n_layer; ++il) {
                if (cfg_.loop_layer(il) == ip) {
                    is_swa = cfg_.is_swa[static_cast<size_t>(il)];
                    break;
                }
            }
            const int extent = is_swa ? cfg_.n_swa : cfg_.n_rel_extent;

            // Attention packed/quantized linears (prefer quantized module names in .tarkh v1 over raw exact aliases!)
            auto bind_pref = [&](inkling2_tarkh_detail::TarkhLinear & dst,
                                 const std::string & pref, const std::string & fb,
                                 int exp_N, int exp_K) {
                if (tarkh_file_.has_tensor(pref) && tarkh_file_.tensor(pref).kind != qc::tarkh::StorageKind::Exact) {
                    dst.bind(tarkh_file_, pref, exp_N, exp_K);
                } else {
                    dst.bind(tarkh_file_, fb, exp_N, exp_K);
                }
            };
            bind_pref(L.f_wq,    p + "self_attn.q_proj.linear.weight",                  p + "attn.wq_du.weight",         n_q_dim, E);
            bind_pref(L.f_wk,    p + "self_attn.k_proj.linear.weight",                  p + "attn.wk_dv.weight",         n_kv_dim, E);
            bind_pref(L.f_wv,    p + "self_attn.v_proj.linear.weight",                  p + "attn.wv_dv.weight",         n_kv_dim, E);
            bind_pref(L.f_wo,    p + "self_attn.o_proj.linear.weight",                  p + "attn.wo_ud.weight",         E, n_q_dim);
            bind_pref(L.f_wgate, p + "self_attn.o_proj.gate_proj.weight",               p + "attn.gate_attn.weight",       n_q_dim, E);
            bind_pref(L.f_wrel,  p + "self_attn.relative_position_bias.linear.weight",  p + "attn.wr_du.weight",         H * cfg_.n_rel, E);
            L.f_wsink.bind(tarkh_file_, p + "attn.attn_sink_proj.weight", H, E);

            // L2 clip scales
            L.f_attn_q_clip = load_exact_vec(p + "attn.q_l2_clip.scale", static_cast<size_t>(n_q_dim));
            L.attn_q_clip = L.f_attn_q_clip.data();
            L.f_attn_rel_clip = load_exact_vec(p + "attn.rel_l2_clip.scale", static_cast<size_t>(H) * static_cast<size_t>(cfg_.n_rel));
            L.attn_rel_clip = L.f_attn_rel_clip.data();

            // Relative position bias: stored in checkpoint/TARKH as [n_rel, extent] -> transpose to [extent, n_rel]!
            {
                const std::string rname = p + "attn.rel_logits_proj.proj";
                const auto & rrec = tarkh_file_.tensor(rname);
                if (rrec.shape.size() != 2 || static_cast<int>(rrec.shape[0]) != cfg_.n_rel ||
                    static_cast<int>(rrec.shape[1]) != extent) {
                    throw std::runtime_error("Inkling2 TARKH: expected shape [" + std::to_string(cfg_.n_rel) + ", " +
                                             std::to_string(extent) + "] for '" + rname + "'");
                }
                std::vector<float> raw = tarkh_file_.decode_rotated_f32(rname);
                L.f_attn_rel_bias.resize(static_cast<size_t>(extent) * static_cast<size_t>(cfg_.n_rel));
                for (int r = 0; r < cfg_.n_rel; ++r) {
                    for (int d = 0; d < extent; ++d) {
                        L.f_attn_rel_bias[static_cast<size_t>(d) * static_cast<size_t>(cfg_.n_rel) + static_cast<size_t>(r)] =
                            raw[static_cast<size_t>(r) * static_cast<size_t>(extent) + static_cast<size_t>(d)];
                    }
                }
                L.attn_rel_bias = L.f_attn_rel_bias.data();
            }

            // Post-attn and post-mlp shortconvs: stored [E, 1, C] or [E, C] (already oldest-first)
            L.f_attn_post_conv = load_exact_vec(p + "attn_sconv.weight", static_cast<size_t>(E) * static_cast<size_t>(C));
            L.attn_post_conv = L.f_attn_post_conv.data();
            L.f_ffn_post_conv = load_exact_vec(p + "mlp_sconv.weight", static_cast<size_t>(E) * static_cast<size_t>(C));
            L.ffn_post_conv = L.f_ffn_post_conv.data();

            if (is_swa) {
                L.f_attn_norm = load_exact_vec(p + "attn_norm.weight", static_cast<size_t>(E));
                L.attn_norm = L.f_attn_norm.data();
                L.attn_q_norm = nullptr;
                L.attn_k_norm = nullptr;
                L.attn_v_norm = nullptr;
                // SWA k_sconv.weight / v_sconv.weight: stored [n_kv_dim, 1, C] or [n_kv_dim, C] (oldest-first)
                L.f_attn_k_conv = load_exact_vec(p + "attn.k_sconv.weight", static_cast<size_t>(n_kv_dim) * static_cast<size_t>(C));
                L.f_attn_v_conv = load_exact_vec(p + "attn.v_sconv.weight", static_cast<size_t>(n_kv_dim) * static_cast<size_t>(C));
                L.attn_k_conv = L.f_attn_k_conv.data();
                L.attn_v_conv = L.f_attn_v_conv.data();
            } else {
                L.attn_norm = nullptr;
                L.f_attn_q_norm = load_exact_vec(p + "q_input_norm.weight", static_cast<size_t>(E));
                L.f_attn_k_norm = load_exact_vec(p + "k_input_norm.weight", static_cast<size_t>(E));
                L.f_attn_v_norm = load_exact_vec(p + "v_input_norm.weight", static_cast<size_t>(E));
                L.attn_q_norm = L.f_attn_q_norm.data();
                L.attn_k_norm = L.f_attn_k_norm.data();
                L.attn_v_norm = L.f_attn_v_norm.data();

                // Global k_sconv.static_w / v_sconv.static_w: stored [C, n_kv_dim] (newest-first) -> flip(0).T to [n_kv_dim, C] (oldest-first)!
                auto load_static_sconv = [&](const std::string & sname, std::vector<float> & dst) {
                    const auto & srec = tarkh_file_.tensor(sname);
                    if (srec.shape.size() != 2 || static_cast<int>(srec.shape[0]) != C ||
                        static_cast<int>(srec.shape[1]) != n_kv_dim) {
                        throw std::runtime_error("Inkling2 TARKH: expected shape [" + std::to_string(C) + ", " +
                                                 std::to_string(n_kv_dim) + "] for '" + sname + "'");
                    }
                    std::vector<float> raw = tarkh_file_.decode_rotated_f32(sname);
                    dst.resize(static_cast<size_t>(n_kv_dim) * static_cast<size_t>(C));
                    for (int c = 0; c < n_kv_dim; ++c) {
                        for (int k = 0; k < C; ++k) {
                            dst[static_cast<size_t>(c) * static_cast<size_t>(C) + static_cast<size_t>(k)] =
                                raw[static_cast<size_t>(C - 1 - k) * static_cast<size_t>(n_kv_dim) + static_cast<size_t>(c)];
                        }
                    }
                };
                load_static_sconv(p + "attn.k_sconv.static_w", L.f_attn_k_conv);
                load_static_sconv(p + "attn.v_sconv.static_w", L.f_attn_v_conv);
                L.attn_k_conv = L.f_attn_k_conv.data();
                L.attn_v_conv = L.f_attn_v_conv.data();

                L.f_wk_conv_proj.bind(tarkh_file_, p + "attn.k_sconv.weight_proj", C * Hkv, E);
                L.f_wv_conv_proj.bind(tarkh_file_, p + "attn.v_sconv.weight_proj", C * Hkv, E);
            }

            // Attention residual queries: NOTE attn_queries.{ip - 1} feeds physical layer ip (layer 0 has none)!
            if (ip > 0) {
                const int nq = is_swa ? 1 : 3;
                L.f_attn_res_query = load_exact_vec(
                    model_pfx + "attn_res.attn_queries." + std::to_string(ip - 1),
                    static_cast<size_t>(nq) * static_cast<size_t>(E));
                L.attn_res_query = L.f_attn_res_query.data();
                L.attn_res_q_rows = nq;
            } else {
                L.attn_res_query = nullptr;
                L.attn_res_q_rows = 0;
            }
            L.f_ffn_res_query = load_exact_vec(
                model_pfx + "attn_res.mlp_queries." + std::to_string(ip), static_cast<size_t>(E));
            L.ffn_res_query = L.f_ffn_res_query.data();

            // MoE norm, router, optional router bias, and per-expert gate_up [2*F, E] + down [E, F]
            L.f_ffn_norm = load_exact_vec(p + "mlp_norm.weight", static_cast<size_t>(E));
            L.ffn_norm = L.f_ffn_norm.data();
            L.f_router.bind(tarkh_file_, p + "mlp.gate.weight", cfg_.n_expert, E);

            if (tarkh_file_.has_tensor(p + "mlp.gate.bias")) {
                L.f_exp_probs_b = load_exact_vec(p + "mlp.gate.bias", static_cast<size_t>(cfg_.n_expert));
                L.exp_probs_b = L.f_exp_probs_b.data();
            } else if (tarkh_file_.has_tensor(p + "mlp.gate.e_score_correction_bias")) {
                L.f_exp_probs_b = load_exact_vec(p + "mlp.gate.e_score_correction_bias", static_cast<size_t>(cfg_.n_expert));
                L.exp_probs_b = L.f_exp_probs_b.data();
            } else {
                L.exp_probs_b = nullptr;
            }

            L.f_exp_gate_up.resize(static_cast<size_t>(cfg_.n_expert));
            L.f_exp_down.resize(static_cast<size_t>(cfg_.n_expert));
            const std::string ep = p + experts_mod + ".";
            for (int e = 0; e < cfg_.n_expert; ++e) {
                const std::string ebase = ep + std::to_string(e) + ".";
                L.f_exp_gate_up[static_cast<size_t>(e)].bind(tarkh_file_, ebase + "gate_up", 2 * F, E);
                L.f_exp_down[static_cast<size_t>(e)].bind(tarkh_file_, ebase + "down", E, F);
            }

            // Looped core controllers: (attn, k, v, mlp) x (down_weight, gain_weight, forget_weight)
            if (cfg_.n_loop_pass > 1 && ip >= cfg_.loop_core_start && ip < cfg_.loop_core_end) {
                static const char * kMsgGates[4] = {"q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"};
                for (int m = 0; m < 4; ++m) {
                    const std::string cp = p + "controllers." + kMods[m] + ".";
                    const std::string mp = p + kMsgGates[m] + ".";
                    bind_pref(L.f_loop_down[m],   mp + "down_proj.weight",         cp + "down_weight",   cfg_.loop_gate_rank, 2 * E);
                    bind_pref(L.f_loop_gain[m],   mp + "message_gate_proj.weight", cp + "gain_weight",   E, cfg_.loop_gate_rank);
                    bind_pref(L.f_loop_forget[m], mp + "forget_gate_proj.weight",  cp + "forget_weight", E, cfg_.loop_gate_rank);
                }
            }
        }
        attach_tarkh_vk_prefill(vk_tarkh_active_ ? &vk_ : nullptr);
    }

    void init_quanta_expert_pool(const qc::QuantaPoolMemInfo & mem_snapshot, uint64_t kv_working_bytes) {
        if (!tarkh_mode_ || tarkh_file_.fd() < 0 || !tarkh_file_.file_bytes() || tarkh_file_.file_size() == 0u) {
            return;
        }
        // Index by PHYSICAL layer `ip` (`n_layer_phys`) so looped core layers share one RssAnon slot
        // across all loop passes (zero 3x duplication + instant Loop-1/Loop-2 RAM hits!).
        const int n_phys = static_cast<int>(layers_.size());
        if (n_phys <= 0) return;
        std::vector<int> layer_n_exps(static_cast<size_t>(n_phys), 0);
        for (int ip = 0; ip < n_phys; ++ip) {
            const auto & L = layers_[static_cast<size_t>(ip)];
            if (!L.f_exp_gate_up.empty() && L.f_exp_gate_up.size() == L.f_exp_down.size()) {
                layer_n_exps[static_cast<size_t>(ip)] = static_cast<int>(L.f_exp_gate_up.size());
            }
        }
        qc::QuantaPoolConfig scfg{};
        scfg.n_layer          = n_phys;
        scfg.fd               = tarkh_file_.fd();
        scfg.file_base        = tarkh_file_.file_bytes();
        scfg.file_size        = tarkh_file_.file_size();
        scfg.file_path        = tarkh_file_.path();
        scfg.core_bytes       = qc::QuantaExpertPool::estimate_tarkh_core_bytes(tarkh_file_);
        scfg.kv_working_bytes = kv_working_bytes;
        scfg.mem_snapshot     = mem_snapshot;
        scfg.tag              = "inkling2";

        auto to_mat_in = [](const inkling2_tarkh_detail::TarkhLinear & W) -> qc::QuantaMatrixInput {
            if (W.kind == qc::tarkh::StorageKind::TarkhVQ) {
                return qc::QuantaMatrixInput::from_tvq(W.tvq);
            }
            if (W.kind == qc::tarkh::StorageKind::TarkhBCQ) {
                return qc::QuantaMatrixInput::from_hbcq(W.hbcq);
            }
            return qc::QuantaMatrixInput{};
        };

        const bool ok = quanta_pool_.init(scfg, layer_n_exps, [&](int ip, int e, qc::QuantaExpertInput & out) -> bool {
            const auto & L = layers_[static_cast<size_t>(ip)];
            const size_t ei = static_cast<size_t>(e);
            if (ei >= L.f_exp_gate_up.size() || ei >= L.f_exp_down.size()) return false;
            out.fused_gu = true;
            out.mats[0]  = to_mat_in(L.f_exp_gate_up[ei]);
            out.mats[1]  = to_mat_in(L.f_exp_down[ei]);
            return out.mats[0].valid() && out.mats[1].valid();
        });
        if (ok) {
            quanta_pool_.try_preseed_from_tarkh_meta(tarkh_file_, pool_);
        }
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
        for (auto & L : layers_) {
            L.f_wq.vk_prefill = vk_ptr;
            L.f_wk.vk_prefill = vk_ptr;
            L.f_wv.vk_prefill = vk_ptr;
            L.f_wo.vk_prefill = vk_ptr;
            L.f_wgate.vk_prefill = vk_ptr;
            L.f_wrel.vk_prefill = vk_ptr;
            L.f_wsink.vk_prefill = vk_ptr;
            L.f_wk_conv_proj.vk_prefill = vk_ptr;
            L.f_wv_conv_proj.vk_prefill = vk_ptr;
            L.f_router.vk_prefill = vk_ptr;
            for (int m = 0; m < 4; ++m) {
                L.f_loop_down[m].vk_prefill = vk_ptr;
                L.f_loop_gain[m].vk_prefill = vk_ptr;
                L.f_loop_forget[m].vk_prefill = vk_ptr;
            }
            // Detach vk_prefill from tiny routed MoE experts so all CPU worker threads run lock-free!
            for (auto & e : L.f_exp_gate_up) e.vk_prefill = nullptr;
            for (auto & e : L.f_exp_down) e.vk_prefill = nullptr;
        }
    }

    void load_config(int override_k) {
        if (gguf_->get_str("general.architecture") != "inkling2") {
            throw std::runtime_error("GGUF is not inkling2 architecture");
        }
        cfg_.n_layer = static_cast<int>(gguf_->get_u32("inkling2.block_count", 48));
        cfg_.n_loop_pass = static_cast<int>(gguf_->get_u32("inkling2.num_loops", 3));
        cfg_.loop_core_start = static_cast<int>(gguf_->get_u32("inkling2.loop.core_start", 6));
        cfg_.loop_core_end = static_cast<int>(gguf_->get_u32("inkling2.loop.core_end", 18));
        cfg_.loop_gate_rank = static_cast<int>(gguf_->get_u32("inkling2.loop.gate_rank", 64));
        cfg_.n_layer_phys = cfg_.n_layer - cfg_.loop_n_extra();
        cfg_.n_embd = static_cast<int>(gguf_->get_u32("inkling2.embedding_length", 2304));
        cfg_.n_ff_exp = static_cast<int>(gguf_->get_u32("inkling2.expert_feed_forward_length", 1152));
        cfg_.n_expert = static_cast<int>(gguf_->get_u32("inkling2.expert_count", 128));
        cfg_.n_expert_used = override_k > 0 ? override_k : static_cast<int>(gguf_->get_u32("inkling2.expert_used_count", 7));
        cfg_.n_head_dim = static_cast<int>(gguf_->get_u32("inkling2.attention.key_length", 128));
        cfg_.n_conv = static_cast<int>(gguf_->get_u32("inkling2.shortconv.l_cache", 4));
        cfg_.n_rel = static_cast<int>(gguf_->get_u32("inkling2.attention.relative_length", 16));
        cfg_.n_rel_extent = static_cast<int>(gguf_->get_u32("inkling2.attention.relative_extent", 1024));
        cfg_.n_swa = static_cast<int>(gguf_->get_u32("inkling2.attention.sliding_window", 1024));
        cfg_.n_vocab_padded = static_cast<int>(gguf_->get_u32("inkling2.vocab_size", 201024));
        cfg_.n_vocab = static_cast<int>(gguf_->get_u32("inkling2.vocab_size_unpadded", 200058));
        cfg_.attn_res_block_size = static_cast<int>(gguf_->get_u32("inkling2.attn_res.block_size", 6));
        cfg_.log_scale_floor = static_cast<int>(gguf_->get_u32("inkling2.attention.log_scale_floor", 8192));
        cfg_.log_scale_alpha = gguf_->get_f32("inkling2.attention.log_scale_alpha", 0.1f);
        cfg_.rms_eps = gguf_->get_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.qk_clip = gguf_->get_f32("inkling2.attention.qk_clip", 22.627417f);
        cfg_.rel_clip = gguf_->get_f32("inkling2.attention.relative_clip", 8.0f);
        cfg_.situ_beta = gguf_->get_f32("inkling2.activation.situ_beta", 4.0f);
        cfg_.situ_linear_beta = gguf_->get_f32("inkling2.activation.situ_linear_beta", 25.0f);
        cfg_.expert_weights_scale = gguf_->get_f32("inkling2.expert_weights_scale", 8.0f);
        cfg_.logit_softcap = gguf_->get_f32("inkling2.final_logit_softcapping", 30.0f);

        if (const auto * hc = gguf_->get_kv("inkling2.attention.head_count"); hc && !hc->arr_i.empty()) {
            cfg_.n_head = static_cast<int>(hc->arr_i[0]);
        }
        if (const auto * hk = gguf_->get_kv("inkling2.attention.head_count_kv"); hk && !hk->arr_i.empty()) {
            cfg_.n_head_kv = static_cast<int>(hk->arr_i[0]);
        }
        if (const auto * swa = gguf_->get_kv("inkling2.attention.sliding_window_pattern"); swa && !swa->arr_b.empty()) {
            cfg_.is_swa = swa->arr_b;
        } else {
            cfg_.is_swa.assign(static_cast<size_t>(cfg_.n_layer), true);
        }
        cfg_.had_moe_seed = gguf_->get_u32("inkling2.hadamard.moe_seed", 0);
        cfg_.had_moe_mask = gguf_->get_u32("inkling2.hadamard.moe_mask", 0);
        cfg_.q2_sym       = gguf_->get_u32("inkling2.hadamard.q2_sym", 0) != 0;
        cfg_.q2_vq16      = gguf_->get_u32("inkling2.hadamard.q2_vq16", 0) != 0;
    }

    void load_weights() {
        tok_embd_         = &gguf_->require("token_embd.weight");
        tok_norm_         = as_f32(&gguf_->require("token_embd_norm.weight"));
        output_w_         = &gguf_->require("output.weight");
        output_norm_      = as_f32(&gguf_->require("output_norm.weight"));
        output_res_query_ = as_f32(&gguf_->require("output_res_query.weight"));
        if (cfg_.n_loop_pass > 1) {
            loop_res_query_    = as_f32(&gguf_->require("loop_res_query.weight"));
            loop_kv_res_query_ = as_f32(&gguf_->require("loop_kv_res_query.weight"));
        }

        layers_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        static const char * kMods[4] = {"attn", "k", "v", "mlp"};

        for (int i = 0; i < cfg_.n_layer_phys; ++i) {
            auto & L = layers_[i];
            std::string p = "blk." + std::to_string(i) + ".";
            L.wq = &gguf_->require(p + "attn_q.weight");
            L.wk = &gguf_->require(p + "attn_k.weight");
            L.wv = &gguf_->require(p + "attn_v.weight");
            L.wo = &gguf_->require(p + "attn_output.weight");
            L.wgate = &gguf_->require(p + "attn_gate.weight");
            L.wrel = &gguf_->require(p + "attn_rel.weight");
            L.wsink = &gguf_->require(p + "attn_sink_proj.weight");

            L.attn_q_clip = as_f32(&gguf_->require(p + "attn_q_clip.weight"));
            L.attn_rel_bias = as_f32(&gguf_->require(p + "attn_rel_bias.weight"));
            L.attn_rel_clip = as_f32(&gguf_->require(p + "attn_rel_clip.weight"));
            L.attn_k_conv = as_f32(&gguf_->require(p + "attn_k_conv.weight"));
            L.attn_v_conv = as_f32(&gguf_->require(p + "attn_v_conv.weight"));
            L.attn_post_conv = as_f32(&gguf_->require(p + "attn_post_conv.weight"));
            L.ffn_post_conv = as_f32(&gguf_->require(p + "ffn_post_conv.weight"));

            L.attn_norm = as_f32(gguf_->find(p + "attn_norm.weight"));
            L.attn_q_norm = as_f32(gguf_->find(p + "attn_q_inp_norm.weight"));
            L.attn_k_norm = as_f32(gguf_->find(p + "attn_k_inp_norm.weight"));
            L.attn_v_norm = as_f32(gguf_->find(p + "attn_v_inp_norm.weight"));
            L.wk_conv_proj = gguf_->find(p + "attn_k_conv_proj.weight");
            L.wv_conv_proj = gguf_->find(p + "attn_v_conv_proj.weight");

            if (const auto * rq = gguf_->find(p + "attn_res_query.weight")) {
                L.attn_res_query = as_f32(rq);
                L.attn_res_q_rows = static_cast<int>(rq->ne[1]);
            }
            L.ffn_res_query = as_f32(&gguf_->require(p + "ffn_res_query.weight"));
            L.ffn_norm = as_f32(&gguf_->require(p + "ffn_norm.weight"));
            L.ffn_gate_inp = &gguf_->require(p + "ffn_gate_inp.weight");
            L.exp_probs_b = as_f32(gguf_->find(p + "exp_probs_b.bias"));
            L.ffn_gate_up_exps = &gguf_->require(p + "ffn_gate_up_exps.weight");
            L.ffn_down_exps = &gguf_->require(p + "ffn_down_exps.weight");
            L.ffn_gate_up_s = as_f32(gguf_->find(p + "ffn_gate_up_exps.scale"));
            L.ffn_down_s = as_f32(gguf_->find(p + "ffn_down_exps.scale"));
            if (cfg_.had_moe_seed != 0 && (cfg_.had_moe_mask & 1u) != 0 && (cfg_.n_embd % 128) == 0) {
                L.had_signs_in.resize(static_cast<size_t>(cfg_.n_embd));
                hadamard_make_signs(cfg_.had_moe_seed, i, 0, cfg_.n_embd, L.had_signs_in.data());
            }
            if (cfg_.had_moe_seed != 0 && (cfg_.had_moe_mask & 2u) != 0 && (cfg_.n_ff_exp % 128) == 0) {
                L.had_signs_dn.resize(static_cast<size_t>(cfg_.n_ff_exp));
                hadamard_make_signs(cfg_.had_moe_seed, i, 1, cfg_.n_ff_exp, L.had_signs_dn.data());
            }

            if (cfg_.n_loop_pass > 1 && i >= cfg_.loop_core_start && i < cfg_.loop_core_end) {
                for (int m = 0; m < 4; ++m) {
                    L.loop_down[m]   = &gguf_->require(p + "loop_" + kMods[m] + "_down.weight");
                    L.loop_gain[m]   = &gguf_->require(p + "loop_" + kMods[m] + "_gain.weight");
                    L.loop_forget[m] = &gguf_->require(p + "loop_" + kMods[m] + "_forget.weight");
                }
            }
        }
    }

    void alloc_state() {
        const int E = cfg_.n_embd;
        const int n_kv_dim = cfg_.n_head_kv * cfg_.n_head_dim;
        const int n_q_dim  = cfg_.n_head * cfg_.n_head_dim;

        if (opts_.kv_binkv_q4) opts_.kv_binkv = true;
        if (opts_.kv_binkv && opts_.kv_sparse_k <= 0) opts_.kv_sparse_k = 256;
        init_mflash_kv_if_enabled();
        kv_cap_ctx_ = std::max(1, std::min(max_ctx_, 8192));
        // Ring buffer needs n_swa + kMaxBatch slots so batched prefill writes never clobber live SWA window slots!
        kv_.init(cfg_.n_layer, cfg_.is_swa, max_ctx_, cfg_.n_swa + kMaxBatch,
                 cfg_.n_head_kv, cfg_.n_head_dim, use_mflash_kv_ ? std::string() : opts_.kv_spill_dir,
                 opts_.kv_ram_hot_tokens, opts_.kv_cold_q4,
                 !use_mflash_kv_ && !opts_.kv_binkv && opts_.attn_quest_budget > 0);
        if (opts_.kv_binkv) {
            binkv_.resize(static_cast<size_t>(cfg_.n_layer));
            for (int il = 0; il < cfg_.n_layer; ++il) {
                if (!cfg_.is_swa[static_cast<size_t>(il)]) {
                    binkv_[static_cast<size_t>(il)].init(max_ctx_, kv_cap_ctx_, cfg_.n_head_kv, cfg_.n_head_dim);
                } else {
                    binkv_[static_cast<size_t>(il)].clear();
                }
            }
        } else {
            binkv_.clear();
        }
        publish_binkv_ram_bytes();
        conv_k_.resize(cfg_.n_layer);
        conv_v_.resize(cfg_.n_layer);
        conv_attn_.resize(cfg_.n_layer);
        conv_ffn_.resize(cfg_.n_layer);

        for (int il = 0; il < cfg_.n_layer; ++il) {
            conv_k_[il].assign(static_cast<size_t>(n_kv_dim) * (cfg_.n_conv - 1), 0.0f);
            conv_v_[il].assign(static_cast<size_t>(n_kv_dim) * (cfg_.n_conv - 1), 0.0f);
            conv_attn_[il].assign(static_cast<size_t>(E) * (cfg_.n_conv - 1), 0.0f);
            conv_ffn_[il].assign(static_cast<size_t>(E) * (cfg_.n_conv - 1), 0.0f);
        }

        tmp_embd_.resize(E);
        cur_.resize(E);
        last_hidden_.resize(E);
        inp_sa_.resize(E);
        ffn_inp_.resize(E);
        prelude_cur_.resize(E);

        const int max_blocks = std::max(16, cfg_.n_layer_phys / std::max(1, cfg_.attn_res_block_size) + 4);
        blocks_.assign(static_cast<size_t>(max_blocks), std::vector<float>(E));
        prelude_blocks_.assign(static_cast<size_t>(max_blocks), std::vector<float>(E));
        bank_.assign(static_cast<size_t>(max_blocks), std::vector<float>(E));
        mix_states_.assign(static_cast<size_t>(max_blocks), std::vector<float>(E));
        msg_.assign(4, std::vector<float>(E));
        msg_tmp_.assign(3, std::vector<float>(E));
        attn_in_.assign(3, std::vector<float>(E));

        for (int j = 0; j < 3; ++j) {
            x_q8_[j].resize(std::max(1, E / 32));
            ctrl_in_[j].resize(2 * E);
            ctrl_q8_[j].resize(std::max(1, (2 * E) / 32));
            ctrl_h_[j].resize(cfg_.loop_gate_rank);
            ctrl_h_q8_[j].resize(std::max(1, cfg_.loop_gate_rank / 32));
        }
        wo_q8_.resize(std::max(1, n_q_dim / 32));
        x_q8k_.resize(std::max(1, E / 256));
        x_pre_q8_.resize(std::max(1, E / 64));
        moe_dn_pre_q8_.resize(static_cast<size_t>(std::max(16, cfg_.n_expert_used)) * std::max(1, cfg_.n_ff_exp / 64));
        moe_x_rot_.resize(E);
        x_tmac_gu_.resize(std::max(1, E / 64));
        moe_dn_tmac_.resize(static_cast<size_t>(std::max(16, cfg_.n_expert_used)) * std::max(1, cfg_.n_ff_exp / 64));
        moe_act_q8_.resize(static_cast<size_t>(std::max(16, cfg_.n_expert_used)) * std::max(1, cfg_.n_ff_exp / 32));
        moe_dn_tmp_.resize(static_cast<size_t>(std::max(16, cfg_.n_expert_used)) * E);

        if (tarkh_mode_) {
            tarkh_moe_gu_.resize(static_cast<size_t>(2) * cfg_.n_ff_exp);
            tarkh_moe_act_.resize(static_cast<size_t>(cfg_.n_ff_exp));
            tarkh_ctrl_g_.resize(static_cast<size_t>(E));
            tarkh_ctrl_f_.resize(static_cast<size_t>(E));
            tarkh_logits_buf_.resize(static_cast<size_t>(std::max(cfg_.n_vocab, tarkh_lm_head_.N)));
        }

        q_buf_.resize(n_q_dim);
        gate_buf_.resize(n_q_dim);
        k_buf_.resize(n_kv_dim);
        v_buf_.resize(n_kv_dim);
        rel_buf_.resize(cfg_.n_head * cfg_.n_rel);
        sink_buf_.resize(cfg_.n_head);
        k_dyn_.resize(cfg_.n_conv * cfg_.n_head_kv);
        v_dyn_.resize(cfg_.n_conv * cfg_.n_head_kv);
        attn_out_.resize(n_q_dim);
        router_logits_.resize(cfg_.n_expert);
        logits_.resize(cfg_.n_vocab);

        phys_is_swa_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        for (int ip = 0; ip < cfg_.n_layer_phys; ++ip) {
            phys_is_swa_[ip] = (layers_[ip].attn_q_norm == nullptr);
        }
    }

    void alloc_draft_state() {
        if (draft_alloc_) {
            reset_draft_state();
            return;
        }
        draft_alloc_ = true;
        draft_pos_ = 0;
        draft_steps_taken_ = 0;
        const int E = cfg_.n_embd;
        const int n_kv_dim = cfg_.n_head_kv * cfg_.n_head_dim;
        draft_kv_cap_ctx_ = std::max(1, std::min(max_ctx_, 8192));
        draft_kv_.init(cfg_.n_layer_phys, phys_is_swa_, max_ctx_, cfg_.n_swa + kMaxBatch,
                       cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_spill_dir, opts_.kv_ram_hot_tokens,
                       opts_.kv_cold_q4, !opts_.kv_binkv && opts_.attn_quest_budget > 0);
        if (opts_.kv_binkv) {
            draft_binkv_.resize(static_cast<size_t>(cfg_.n_layer_phys));
            for (int il = 0; il < cfg_.n_layer_phys; ++il) {
                if (!phys_is_swa_[static_cast<size_t>(il)]) {
                    draft_binkv_[static_cast<size_t>(il)].init(max_ctx_, draft_kv_cap_ctx_, cfg_.n_head_kv, cfg_.n_head_dim);
                } else {
                    draft_binkv_[static_cast<size_t>(il)].clear();
                }
            }
        } else {
            draft_binkv_.clear();
        }
        publish_binkv_ram_bytes();
        draft_conv_k_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        draft_conv_v_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        draft_conv_attn_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        draft_conv_ffn_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        for (int il = 0; il < cfg_.n_layer_phys; ++il) {
            draft_conv_k_[il].assign(static_cast<size_t>(n_kv_dim) * (cfg_.n_conv - 1), 0.0f);
            draft_conv_v_[il].assign(static_cast<size_t>(n_kv_dim) * (cfg_.n_conv - 1), 0.0f);
            draft_conv_attn_[il].assign(static_cast<size_t>(E) * (cfg_.n_conv - 1), 0.0f);
            draft_conv_ffn_[il].assign(static_cast<size_t>(E) * (cfg_.n_conv - 1), 0.0f);
        }
    }

    void rebuild_binkv_from_kv(int up_to_pos) {
        if (binkv_.empty() || up_to_pos <= 0) return;
        ensure_kv_capacity(up_to_pos);
        const int D = cfg_.n_head_dim;
        const int Hkv = cfg_.n_head_kv;
        const int bph = D / 32;
        alignas(64) float tmp_k[256];
        for (int il = 0; il < cfg_.n_layer; ++il) {
            if (cfg_.is_swa[static_cast<size_t>(il)] || !binkv_[static_cast<size_t>(il)].enabled()) continue;
            if (use_mflash_kv_) {
                const int kvi = full_kv_idx_[static_cast<size_t>(il)];
                const int lim = std::min(up_to_pos, max_ctx_);
                const int n_blks = (lim + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                const int step_blks = std::max(1, kv_mflash_.hot_blocks());
                for (int b0 = 0; b0 < n_blks; b0 += step_blks) {
                    const int b1 = std::min(n_blks, b0 + step_blks);
                    kv_mflash_.prefetch_block_range(kvi, b0, b1, pool_);
                    const int p0 = b0 << MFlashKvStore::kBlockShift;
                    const int p1 = std::min(lim, b1 << MFlashKvStore::kBlockShift);
                    for (int p = p0; p < p1; ++p) {
                        for (int hk = 0; hk < Hkv; ++hk) {
                            const BlockQ8_0 * kp8 = kv_mflash_.k_ptr_resident(kvi, p, hk);
                            for (int b = 0; b < bph; ++b) {
                                const float d = fp16_to_fp32(kp8[b].d);
                                for (int j = 0; j < 32; ++j) tmp_k[b * 32 + j] = static_cast<float>(kp8[b].qs[j]) * d;
                            }
                            binkv_[static_cast<size_t>(il)].encode_and_store(p, hk, tmp_k);
                        }
                    }
                }
                continue;
            }
            const int cap = kv_.cap(il);
            const int lim = std::min(up_to_pos, cap);
            for (int p = 0; p < lim; ++p) {
                const int pg = p >> PagedKvStore::kPageShift;
                const bool is_q4 = kv_.is_page_q4(il, pg);
                for (int hk = 0; hk < Hkv; ++hk) {
                    if (is_q4) {
                        const BlockQ4_0 * kp4 = kv_.k_ptr_q4(il, p, hk);
                        for (int b = 0; b < bph; ++b) {
                            const float d = fp16_to_fp32(kp4[b].d);
                            for (int j = 0; j < 16; ++j) {
                                const uint8_t q = kp4[b].qs[j];
                                tmp_k[b * 32 + j +  0] = static_cast<float>(static_cast<int>(q & 0x0Fu) - 8) * d;
                                tmp_k[b * 32 + j + 16] = static_cast<float>(static_cast<int>(q >> 4) - 8) * d;
                            }
                        }
                    } else {
                        const BlockQ8_0 * kp8 = kv_.k_ptr(il, p, hk);
                        for (int b = 0; b < bph; ++b) {
                            const float d = fp16_to_fp32(kp8[b].d);
                            for (int j = 0; j < 32; ++j) {
                                tmp_k[b * 32 + j] = static_cast<float>(kp8[b].qs[j]) * d;
                            }
                        }
                    }
                    binkv_[static_cast<size_t>(il)].encode_and_store(p, hk, tmp_k);
                }
            }
        }
    }

    // Exact block attention residual mix (zero-copy pointers, inline NEON, 0 thread barriers!)
    void mix_multi_ptrs(const float * const * states, int n_states, const float * queries,
                        int n_queries, std::vector<std::vector<float>> & out) {
        const int E = cfg_.n_embd;
        alignas(64) static thread_local float norm_buf_small[16][2304];
        static thread_local std::vector<float> norm_buf_large;
        const bool use_large = (E > 2304 || n_states > 16);
        if (use_large && norm_buf_large.size() < static_cast<size_t>(n_states) * static_cast<size_t>(E)) {
            norm_buf_large.resize(static_cast<size_t>(n_states) * static_cast<size_t>(E));
        }
        auto norm_row = [&](int m) -> float * {
            return use_large ? (norm_buf_large.data() + static_cast<size_t>(m) * static_cast<size_t>(E)) : norm_buf_small[m];
        };
        for (int m = 0; m < n_states; ++m) {
            rms_norm(norm_row(m), states[m], nullptr, E, 1e-6f);
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(E));
        for (int q = 0; q < n_queries; ++q) {
            const float * qv = queries + static_cast<size_t>(q) * E;
            float scores[32];
            float smax = -1e30f;
            for (int m = 0; m < n_states; ++m) {
                scores[m] = dot_f32_1r(E, norm_row(m), qv) * scale;
                if (scores[m] > smax) smax = scores[m];
            }
            float ssum = 0.0f;
            for (int m = 0; m < n_states; ++m) {
                scores[m] = std::exp(scores[m] - smax);
                ssum += scores[m];
            }
            const float inv = 1.0f / ssum;
            float * dst = out[q].data();
            std::memset(dst, 0, static_cast<size_t>(E) * sizeof(float));
            for (int m = 0; m < n_states; ++m) {
                const float w = scores[m] * inv;
                const float * s = norm_row(m);
#if defined(__aarch64__)
                const float32x4_t vw = vdupq_n_f32(w);
                int i = 0;
                for (; i + 3 < E; i += 4) {
                    vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(s + i), vw));
                }
                for (; i < E; ++i) dst[i] += w * s[i];
#else
                for (int i = 0; i < E; ++i) dst[i] += w * s[i];
#endif
            }
        }
    }

    void mix_multi(std::vector<float> * states, int n_states, const float * queries,
                   int n_queries, std::vector<std::vector<float>> & out) {
        const float * ptrs[32];
        for (int m = 0; m < n_states; ++m) ptrs[m] = states[m].data();
        mix_multi_ptrs(ptrs, n_states, queries, n_queries, out);
    }

    void apply_control_qkv_tarkh(const PhysLayer & L) {
        const int E = cfg_.n_embd;
        for (int j = 0; j < 3; ++j) {
            rms_norm(ctrl_in_[j].data(),     attn_in_[j].data(), nullptr, E, 1e-6f);
            rms_norm(ctrl_in_[j].data() + E, msg_[j].data(),     nullptr, E, 1e-6f);
            L.f_loop_down[j].matvec_f32(ctrl_in_[j].data(), ctrl_h_[j].data(), pool_);
            L.f_loop_gain[j].matvec_f32(ctrl_h_[j].data(), tarkh_ctrl_g_.data(), pool_);
            L.f_loop_forget[j].matvec_f32(ctrl_h_[j].data(), tarkh_ctrl_f_.data(), pool_);
            float * dst = attn_in_[j].data();
            const float * ms = msg_[j].data();
            for (int i = 0; i < E; ++i) {
                const float g = fast_tanhf(tarkh_ctrl_g_[static_cast<size_t>(i)]);
                const float f = fast_tanhf(tarkh_ctrl_f_[static_cast<size_t>(i)]);
                dst[i] = (1.0f - f) * dst[i] + g * ms[i];
            }
        }
    }

    void apply_control_mlp_tarkh(float * cur, const float * msg, const PhysLayer & L) {
        const int E = cfg_.n_embd;
        rms_norm(ctrl_in_[0].data(),     cur, nullptr, E, 1e-6f);
        rms_norm(ctrl_in_[0].data() + E, msg, nullptr, E, 1e-6f);
        L.f_loop_down[3].matvec_f32(ctrl_in_[0].data(), ctrl_h_[0].data(), pool_);
        L.f_loop_gain[3].matvec_f32(ctrl_h_[0].data(), tarkh_ctrl_g_.data(), pool_);
        L.f_loop_forget[3].matvec_f32(ctrl_h_[0].data(), tarkh_ctrl_f_.data(), pool_);
        for (int i = 0; i < E; ++i) {
            const float g = fast_tanhf(tarkh_ctrl_g_[static_cast<size_t>(i)]);
            const float f = fast_tanhf(tarkh_ctrl_f_[static_cast<size_t>(i)]);
            cur[i] = (1.0f - f) * cur[i] + g * msg[i];
        }
    }

    // PARALLEL FUSED Q/K/V loop message control: all 3 independent controllers in 2 dispatches!
    void apply_control_qkv(const PhysLayer & L) {
        const int E = cfg_.n_embd;
        const int R = cfg_.loop_gate_rank; // 64
        for (int j = 0; j < 3; ++j) {
            rms_norm(ctrl_in_[j].data(),     attn_in_[j].data(), nullptr, E, 1e-6f);
            rms_norm(ctrl_in_[j].data() + E, msg_[j].data(),     nullptr, E, 1e-6f);
            quantize_q8_0(ctrl_in_[j].data(), ctrl_q8_[j].data(), 2 * E);
        }
        // Dispatch 1: all 3 loop_down projections (3 * 64 = 192 rows)
        pool_->parallel_steal(3 * R, 8, [&](int r0, int r1) {
            int r = r0;
            while (r < r1) {
                const int j = r / R;
                const int off = j * R;
                const int e = std::min(r1, off + R);
                matvec_rows(L.loop_down[j]->type, L.loop_down[j]->data, L.loop_down[j]->row_bytes(),
                            2 * E, r - off, e - off, nullptr, ctrl_q8_[j].data(), nullptr, ctrl_h_[j].data());
                r = e;
            }
        });
        for (int j = 0; j < 3; ++j) {
            quantize_q8_0(ctrl_h_[j].data(), ctrl_h_q8_[j].data(), R);
        }
        // Dispatch 2: all 3 loop_gain + loop_forget + fused tanh update (3 * 2304 = 6912 rows)
        pool_->parallel_steal(3 * E, 128, [&](int r0, int r1) {
            alignas(64) float g_tmp[128];
            alignas(64) float f_tmp[128];
            int r = r0;
            while (r < r1) {
                const int j = r / E;
                const int off = j * E;
                const int e = std::min(r1, off + E);
                const int i0 = r - off;
                const int i1 = e - off;
                if (R == 64 && L.loop_gain[j]->type == TensorType::Q8_0) {
                    matvec_q8_0_k64(L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(), i0, i1, ctrl_h_q8_[j].data(), g_tmp - i0);
                } else if (R == 64 && L.loop_gain[j]->type == TensorType::Q4_0) {
                    matvec_q4_0_k64(L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(), i0, i1, ctrl_h_q8_[j].data(), g_tmp - i0);
                } else {
                    matvec_rows(L.loop_gain[j]->type, L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(),
                                R, i0, i1, nullptr, ctrl_h_q8_[j].data(), nullptr, g_tmp - i0);
                }
                if (R == 64 && L.loop_forget[j]->type == TensorType::Q8_0) {
                    matvec_q8_0_k64(L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(), i0, i1, ctrl_h_q8_[j].data(), f_tmp - i0);
                } else if (R == 64 && L.loop_forget[j]->type == TensorType::Q4_0) {
                    matvec_q4_0_k64(L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(), i0, i1, ctrl_h_q8_[j].data(), f_tmp - i0);
                } else {
                    matvec_rows(L.loop_forget[j]->type, L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(),
                                R, i0, i1, nullptr, ctrl_h_q8_[j].data(), nullptr, f_tmp - i0);
                }
                float * dst = attn_in_[j].data();
                const float * ms = msg_[j].data();
                for (int i = 0; i < i1 - i0; ++i) {
                    const float g = fast_tanhf(g_tmp[i]);
                    const float f = fast_tanhf(f_tmp[i]);
                    dst[i0 + i] = (1.0f - f) * dst[i0 + i] + g * ms[i0 + i];
                }
                r = e;
            }
        });
    }

    // PARALLEL FUSED MLP loop message control
    void apply_control_mlp(float * cur, const float * msg, const PhysLayer & L) {
        const int E = cfg_.n_embd;
        const int R = cfg_.loop_gate_rank;
        rms_norm(ctrl_in_[0].data(),     cur, nullptr, E, 1e-6f);
        rms_norm(ctrl_in_[0].data() + E, msg, nullptr, E, 1e-6f);
        quantize_q8_0(ctrl_in_[0].data(), ctrl_q8_[0].data(), 2 * E);
        pool_->parallel_steal(R, 8, [&](int r0, int r1) {
            matvec_rows(L.loop_down[3]->type, L.loop_down[3]->data, L.loop_down[3]->row_bytes(),
                        2 * E, r0, r1, nullptr, ctrl_q8_[0].data(), nullptr, ctrl_h_[0].data());
        });
        quantize_q8_0(ctrl_h_[0].data(), ctrl_h_q8_[0].data(), R);
        pool_->parallel_steal(E, 128, [&](int r0, int r1) {
            alignas(64) float g_tmp[128];
            alignas(64) float f_tmp[128];
            if (R == 64 && L.loop_gain[3]->type == TensorType::Q8_0) {
                matvec_q8_0_k64(L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(), r0, r1, ctrl_h_q8_[0].data(), g_tmp - r0);
            } else if (R == 64 && L.loop_gain[3]->type == TensorType::Q4_0) {
                matvec_q4_0_k64(L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(), r0, r1, ctrl_h_q8_[0].data(), g_tmp - r0);
            } else {
                matvec_rows(L.loop_gain[3]->type, L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(),
                            R, r0, r1, nullptr, ctrl_h_q8_[0].data(), nullptr, g_tmp - r0);
            }
            if (R == 64 && L.loop_forget[3]->type == TensorType::Q8_0) {
                matvec_q8_0_k64(L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(), r0, r1, ctrl_h_q8_[0].data(), f_tmp - r0);
            } else if (R == 64 && L.loop_forget[3]->type == TensorType::Q4_0) {
                matvec_q4_0_k64(L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(), r0, r1, ctrl_h_q8_[0].data(), f_tmp - r0);
            } else {
                matvec_rows(L.loop_forget[3]->type, L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(),
                            R, r0, r1, nullptr, ctrl_h_q8_[0].data(), nullptr, f_tmp - r0);
            }
            for (int i = 0; i < r1 - r0; ++i) {
                const float g = fast_tanhf(g_tmp[i]);
                const float f = fast_tanhf(f_tmp[i]);
                cur[r0 + i] = (1.0f - f) * cur[r0 + i] + g * msg[r0 + i];
            }
        });
    }

    // Exact causal shortconv + optional dynamic per-head taps + residual & scale
    void apply_shortconv(float * cur, const float * weight, const float * dynamic,
                         float * hist, int n_channels, int n_heads) {
        const int head_dim = n_channels / n_heads;
        const float inv_norm = 1.0f / std::sqrt(static_cast<float>((dynamic ? 2 : 1) * 4 + 1));
        for (int c = 0; c < n_channels; ++c) {
            float * hc = hist + c * 3;
            const float x0 = hc[0], x1 = hc[1], x2 = hc[2], x3 = cur[c];
            const float * wc = weight + c * 4;
            float o = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
            if (dynamic) {
                const int h = c / head_dim;
                const float * th = dynamic + h * 4;
                o += x3 * th[0] + x2 * th[1] + x1 * th[2] + x0 * th[3];
            }
            hc[0] = x1;
            hc[1] = x2;
            hc[2] = x3;
            cur[c] = (x3 + o) * inv_norm;
        }
    }

    static void add_f32(float * __restrict dst, const float * __restrict src, int n) {
        int i = 0;
#if defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        }
#endif
        for (; i < n; ++i) dst[i] += src[i];
    }

    static void clip_vec(float * v, const float * scale, int n, float threshold) {
        if (scale) {
            int i = 0;
#if defined(__aarch64__)
            for (; i + 3 < n; i += 4) {
                vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vld1q_f32(scale + i)));
            }
#endif
            for (; i < n; ++i) v[i] *= scale[i];
        }
        const float norm = std::sqrt(dot_f32_1r(n, v, v)) + 1e-6f;
        const float factor = std::min(1.0f, threshold / norm);
        if (factor < 1.0f) {
            int i = 0;
#if defined(__aarch64__)
            const float32x4_t vf = vdupq_n_f32(factor);
            for (; i + 3 < n; i += 4) {
                vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vf));
            }
#endif
            for (; i < n; ++i) v[i] *= factor;
        }
    }
};

} // namespace qc
