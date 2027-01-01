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
#include "kernels.hpp"
#include "kv_disk_cache.hpp"
#include "kv_store.hpp"
#include "mflash_kv.hpp"
#include "pool.hpp"
#include "prompt_lookup.hpp"
#include "quanta_expert_pool.hpp"
#include "tarkh_steer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <thread>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <vector>

namespace qc {

namespace minicpm5_tarkh_detail {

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
              int expect_N = -1, int expect_K = -1) {
        const qc::tarkh::TensorRecord & rec = file.tensor(name);
        if (rec.shape.size() == 2) {
            N = static_cast<int>(rec.shape[0]);
            K = static_cast<int>(rec.shape[1]);
        } else if (rec.shape.size() == 1 && expect_N == 1) {
            N = 1;
            K = static_cast<int>(rec.shape[0]);
        } else {
            throw std::runtime_error("MiniCPM5 TARKH: expected 2D matrix for '" + name + "'");
        }
        kind = rec.kind;
        if (expect_N >= 0 && N != expect_N) {
            throw std::runtime_error("MiniCPM5 TARKH: shape[0] mismatch for '" + name +
                                     "' (got " + std::to_string(N) + ", expected " + std::to_string(expect_N) + ")");
        }
        if (expect_K >= 0 && K != expect_K) {
            throw std::runtime_error("MiniCPM5 TARKH: shape[1] mismatch for '" + name +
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
            // Tarkh-Turbo v16 / v2.1: Pre-quantize Exact MoE routers ([160, 2048]) and other N>=16 Exact matrices
            // to per-row symmetric INT8 for 4x lower DRAM BW (35.4 MB -> 8.85 MB) + ARM64 SDOT single-pass batching!
            const bool is_lm_head = (name.find("lm_head") != std::string::npos ||
                                     name.find("output.weight") != std::string::npos);
            if (!is_lm_head && N >= 16 && N <= 1024 && K >= 512 && (K % 16 == 0) && K <= 4096) {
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
            throw std::runtime_error("MiniCPM5 TARKH: unsupported storage kind for '" + name + "'");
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

    // Zero-copy pointer-indirected batch matmul (avoids copying QuantInputA8 vectors in deduplicated MoE!)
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
            alignas(64) int8_t xq[4096];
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
            if (pool && pool->n_threads() > 1 && N >= 32 && static_cast<int64_t>(N) * K >= 16384) {
                pool->parallel_steal(N, std::max(8, N / (pool->n_threads() * 4)), work);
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
            throw std::runtime_error("MiniCPM5 TARKH: expected 2D table for '" + name + "'");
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
            throw std::runtime_error("MiniCPM5 TARKH: unsupported table storage kind for '" + name + "'");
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
    if (!ifs) throw std::runtime_error("MiniCPM5 TARKH: failed to read file: " + path);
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
                                       const std::string & pre_type = "minicpm5") {
    const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(text).parse();
    const qc::tarkh::JsonValue * jmodel = root.find("model");
    if (!jmodel || !jmodel->is_object()) {
        throw std::runtime_error("MiniCPM5 TARKH tokenizer.json: missing model");
    }
    const qc::tarkh::JsonValue * jvocab = jmodel->find("vocab");
    if (!jvocab || !jvocab->is_object()) {
        throw std::runtime_error("MiniCPM5 TARKH tokenizer.json: missing model.vocab");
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
    if (max_id < 0) throw std::runtime_error("MiniCPM5 TARKH tokenizer.json: empty vocab");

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
                                   const std::string & pre_type = "minicpm5") {
    load_hf_tokenizer_json_str(read_text_file(tok_path), tok, pre_type);
}

} // namespace minicpm5_tarkh_detail

struct MiniCpm5Config {
    int n_layer = 28;
    int n_embd = 2048;
    int n_ff = 8192;
    int n_head = 32;
    int n_head_kv = 2;
    int head_dim = 128;
    int rot_dim = 128;
    float rope_theta = 5000000.0f;
    float rms_eps = 1e-6f;
    int n_expert = 160;
    int n_expert_used = 16;
    int n_expert_shared = 1;
    int n_ff_exp = 512;
    int n_ff_shexp = 512;
    int n_dense_lead = 1;
    bool expert_weights_norm = true;
    float expert_weights_scale = 3.66f;
    int expert_gating_func = 2; // 1=softmax, 2=sigmoid
    bool use_gated_attention = true;
    int n_group = 1;
    int topk_group = 1;
    int vocab_size = 130560;
    int n_vocab = 130560;
    int max_ctx = 4096;
    uint32_t hadamard_moe_seed = 0;
    uint32_t hadamard_moe_mask = 0; // bit 0: gate+up input (H), bit 1: down input (MI)
    bool q2_sym = false;            // Wave 12: Symmetric Q2_0 {-3,-1,+1,+3} (+1.05 dB SQNR / -21.6% MSE, 0 extra bytes!)
    bool q2_vq16 = false;           // Wave 14 (v1.4): Antipodal T-MAC 2D-VQ16 (+1.07 dB SQNR, 1.86x faster LUT, 0 extra bytes!)
    bool q2_vq256 = false;          // Tarkh v7.0: Antipodal 256-centroid 4D-VQ256 (+3.36 dB SQNR / -54% MSE vs SymQ2, 1 KB L1D LUT!)
    bool gemq_mixed = false;        // Wave 14 (v1.4): Per-expert mixed-bit GEMQ (unrotated Q4_K hot + 2D-VQ16 cold!)
};

struct MiniCpm5Options {
    int max_ctx = 4096;
    int ram_reserve_mib = 0;  // Wave 11: explicit RssAnon RAM reservation (pins dense core + remaining budget to LRU slab!)
    int expert_cache_mib = 0; // 0 = 100% mmap resident; >0 = strict fixed-RAM LRU slab cache + async flash pread!
    int prefetch_k = 16;      // top-K experts to prefetch asynchronously
    int prefetch_horizon = 1; // 1 = predict l+1 (default OpenBMB); 2 = predict l+2 (Tarkh 2L predictor, 2x UFS overlap!)
    int io_threads = 2;       // parallel async flash pread worker threads (UFS 4.0 / NVMe QD)
    int embd_cache_mib = 4;   // lazy pread() cache for 143 MiB token_embd.weight
    std::string prefetch_pred_path; // optional expert_prefetch_predictor.safetensors (1L or 2L)
    std::string codec_spec = "full"; // optional --codec multi-script lm_head slicing
    bool use_tmac = true;     // Wave 12: ARM64 T-MAC g=2 16-row vqtbl1q LUT Q2_0 MoE (1.7-1.8x faster, 0 extra RAM!)
    int moe_spec_budget = 0;  // Wave 12.2 / v2.0.5: Root-protected MoE-Spec budget during spec verify (0 = exact 0-drop default; user >= 32 optional)
    int moe_coprune_k = 0;    // Tarkh v2.5: Opt-in LuckySpec CoPrune verify pruning (0 = exact default; e.g. 12 or 10 out of top-16)
    float moe_top_p = 0.0f;   // Wave 14 (v1.4): ACE/SLaMES dynamic Top-P expert skipping on interior layers (0 = off; 0.90 = -15% B_read!)
    int moe_k_min = 6;        // Wave 14 (v1.4): Minimum active experts per token when moe_top_p > 0
    int moe_layer_k[3] = {0, 0, 0}; // v7.0 Layer-heterogeneous max-K [early, mid, late] (e.g. 16,14,12)
    float moe_hot_bias = 0.0f;      // v7.0 Multilingual-safe hot-cache router bias for LRU-resident experts
    int moe_hot_pin = 4;            // v7.0 Top-P pinned experts immune to hot bias (default 4 for K=16!)
    float hot_head_tau = 0.0f; // Wave 12.4: Two-stage Hot-32K lm_head confidence threshold (0 = disabled; 4.5 = lossless speedup!)
    bool kv_k8v4 = false;      // v1.3+: Lossless Q8_0 K + Q4_0 V KV cache (2.46x smaller KV RAM, 8/8 exact @ 16K!)
    bool kv_k4v4 = false;      // v2.5: Native Q4_0 K + Q4_0 V KV cache (-30.8% RAM KV, -47% K BW, 12 KiB MFlashKV blocks!)
    int kv_sparse_k = 0;       // P1: Sink(32)+Recent(256)+Quest/BinKV Top-K sparse KV (in tokens, e.g. 256 -> 544 total; 0=dense)
    bool kv_binkv = false;     // TARKH-BinKV v2 (Q8xK1): 1-bit RHT-FWHT H-BCQ1 key exact token-level sparse attention
    bool kv_binkv_q4 = false;  // TARKH-BinKV v2.1 (Q4xK1): 4-bit symmetric rotated Q x 1-bit RHT-FWHT H-BCQ1 K
    bool kv_binkv_adaptive = false; // v2.5: Entropy-guided layer-adaptive BinKV K budget (-26% avg attended KV + Elastic MFlashKV!)
    bool prefill_drop_cold = false; // P1 / v2.0.5: Force MADV_DONTNEED cold routed MoE experts (auto-enabled when file > 70% MemAvail; TARKH_PREFILL_DROP_COLD=0 disables)
#if defined(__ANDROID__)
    bool vk_lock = true;       // v1.3: Non-swappable Vulkan KGSL HOST_CACHED UMA lock (+12-18% CPU NEON BW, 0 kB ZRAM swap!)
#else
    bool vk_lock = false;
#endif
    bool profile = false;
    // Native TARKH / long-context opt-in PagedKvStore (0 overhead when disabled!)
    bool use_paged_kv = false;
    std::string kv_spill_dir;
    int kv_ram_hot_tokens = 8192;
    bool kv_cold_q4 = false;
    // TARKH-MFlashKV-Edge: 16-tok 4K-aligned cold KV + Exact-LRU hot RAM pool (auto on <=17 GiB RAM @ >=32K)
    bool kv_mflash = false;
    bool kv_mflash_disable = false;
    int kv_mflash_hot_blocks = 0;   // 0 = auto ~112 MiB hot arena; env QUANTA_MFLASH_HOT_BLOCKS overrides
    std::string compute_mode = "auto"; // Tarkh v2.0.0 phase-split compute: cpu | hybrid | auto
    bool vk_fp32 = true;               // Exact Vulkan DP4A/FP32 prefill shaders (default ON; opt-in FP16 via TARKH_VK_FP16=1)
};

struct MiniCpm5Layer {
    const TensorInfo * attn_norm = nullptr;
    const TensorInfo * wq = nullptr;
    const TensorInfo * wk = nullptr;
    const TensorInfo * wv = nullptr;
    const TensorInfo * wgate = nullptr; // attn_gate.weight (gated attention!)
    const TensorInfo * wo = nullptr;
    const TensorInfo * ffn_norm = nullptr;

    // Dense FFN (layer < n_dense_lead)
    const TensorInfo * ffn_gate = nullptr;
    const TensorInfo * ffn_up = nullptr;
    const TensorInfo * ffn_down = nullptr;

    // MoE FFN (layer >= n_dense_lead)
    const TensorInfo * ffn_gate_inp = nullptr;    // F32 [E, H]
    const TensorInfo * exp_probs_b = nullptr;     // F32 [E]
    const TensorInfo * ffn_gate_exps = nullptr;   // [E or n_q2, MI, H]
    const TensorInfo * ffn_up_exps = nullptr;     // [E or n_q2, MI, H]
    const TensorInfo * ffn_down_exps = nullptr;   // [E or n_q2, H, MI]
    // Wave 14 (v1.4): Optional GEMQ hot Q4_K expert tensors + I16[E] map (>=0: Q4_K idx, <0: ~idx in Q2_0)
    const TensorInfo * ffn_gate_exps_q4 = nullptr;
    const TensorInfo * ffn_up_exps_q4 = nullptr;
    const TensorInfo * ffn_down_exps_q4 = nullptr;
    const TensorInfo * exp_gemq_map = nullptr;
    const TensorInfo * ffn_gate_shexp = nullptr;  // [SI, H]
    const TensorInfo * ffn_up_shexp = nullptr;    // [SI, H]
    const TensorInfo * ffn_down_shexp = nullptr;  // [H, SI]
    // Optional built-in predictor tensors (if present in LCO GGUF)
    const TensorInfo * pred_w = nullptr;
    const TensorInfo * pred_prev_w = nullptr;
    // Optional Block-128 Randomized Hadamard signs for Q2_0 routed experts (0 overhead when empty!)
    std::vector<float> had_in_signs;
    std::vector<float> had_mid_signs;

    // Native TARKH v1 weights (zero-copy mmap views; empty/unused in GGUF mode!)
    std::vector<float> f_attn_norm;
    std::vector<float> f_ffn_norm;
    minicpm5_tarkh_detail::TarkhLinear f_wq; // [2*q_dim, H] per-head interleaved [Q, gate] or [q_dim, H]
    minicpm5_tarkh_detail::TarkhLinear f_wk; // [kv_dim, H]
    minicpm5_tarkh_detail::TarkhLinear f_wv; // [kv_dim, H]
    minicpm5_tarkh_detail::TarkhLinear f_wo; // [H, q_dim]

    bool f_is_moe = false;
    minicpm5_tarkh_detail::TarkhLinear f_dense_gate;
    minicpm5_tarkh_detail::TarkhLinear f_dense_up;
    minicpm5_tarkh_detail::TarkhLinear f_dense_down;

    minicpm5_tarkh_detail::TarkhLinear f_router; // [E, H]
    std::vector<float> f_exp_bias;             // [E] e_score_correction_bias
    std::vector<minicpm5_tarkh_detail::TarkhLinear> f_exp_gate_up; // fused split-half [E], [2*MI, H]
    std::vector<minicpm5_tarkh_detail::TarkhLinear> f_exp_gate;    // separate fallback [E], [MI, H]
    std::vector<minicpm5_tarkh_detail::TarkhLinear> f_exp_up;      // separate fallback [E], [MI, H]
    std::vector<minicpm5_tarkh_detail::TarkhLinear> f_exp_down;    // [E], [H, MI]
    bool f_has_shexp = false;
    minicpm5_tarkh_detail::TarkhLinear f_sh_gate;
    minicpm5_tarkh_detail::TarkhLinear f_sh_up;
    minicpm5_tarkh_detail::TarkhLinear f_sh_down;
};

// ============================================================================
// Explicit Fixed-Budget LRU Expert Slab Cache + Multi-Threaded Async Flash pread()
// Strictly caps VmRSS on 8 GB iPhone / 12 GB Android with ZERO OS page-cache thrashing!
// ============================================================================
class MiniCpm5ExpertSlabCache {
public:
    struct Stats {
        uint64_t total_reqs = 0;
        uint64_t cache_hits = 0;
        uint64_t prefetch_hits = 0;
        uint64_t cold_misses = 0;
        uint64_t bytes_read = 0;
        double io_wait_ms = 0.0;
    };

    MiniCpm5ExpertSlabCache() = default;
    ~MiniCpm5ExpertSlabCache() { shutdown(); }

    void init(const GgufFile & gguf, int n_layer, int n_dense_lead, int n_expert,
              const std::vector<MiniCpm5Layer> & layers,
              int budget_mib, int n_io_threads,
              bool enable_tmac = false, int mi = 0, int h = 0,
              VkLockedSlabPool * vk_pool = nullptr) {
        shutdown();
        fd_ = gguf.fd();
        n_layer_ = n_layer;
        n_dense_lead_ = n_dense_lead;
        n_expert_ = n_expert;
        n_moe_layers_ = std::max(0, n_layer - n_dense_lead);
        tmac_mi_ = mi;
        tmac_h_ = h;
        tmac_any_ = false;
        if (budget_mib <= 0 || n_moe_layers_ <= 0) {
            enabled_ = false;
            return;
        }

        // Compute per-layer exact aligned sizes and group layers into exact-stride SizePools
        // (Zero-Padding Multi-Pool LRU: prevents Q4_K layers from bloating Q2_0 slots by 2x on Hybrid4L/8L!).
        layer_info_.assign(static_cast<size_t>(n_layer), LayerFileInfo{});
        pools_.clear();
        auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
        max_gate_bytes_ = max_up_bytes_ = max_down_bytes_ = 0;
        size_t exact_total_bytes = 0;
        auto get_or_add_pool = [&](size_t stride, size_t off_up, size_t off_down) -> int {
            for (int p = 0; p < static_cast<int>(pools_.size()); ++p) {
                if (pools_[p].stride == stride && pools_[p].off_up == off_up && pools_[p].off_down == off_down) return p;
            }
            int pid = static_cast<int>(pools_.size());
            SizePool sp;
            sp.stride = stride; sp.off_up = off_up; sp.off_down = off_down;
            pools_.push_back(sp);
            return pid;
        };
        for (int l = n_dense_lead; l < n_layer; ++l) {
            const auto & ly = layers[l];
            auto & li = layer_info_[l];
            li.gate_off   = gguf.tensor_file_offset(*ly.ffn_gate_exps);
            li.up_off     = gguf.tensor_file_offset(*ly.ffn_up_exps);
            li.down_off   = gguf.tensor_file_offset(*ly.ffn_down_exps);
            li.gate_bytes = ly.ffn_gate_exps->slice_bytes();
            li.up_bytes   = ly.ffn_up_exps->slice_bytes();
            li.down_bytes = ly.ffn_down_exps->slice_bytes();
            li.off_up     = align64(li.gate_bytes);
            li.off_down   = li.off_up + align64(li.up_bytes);
            li.stride     = li.off_down + align64(li.down_bytes);
            li.base_off   = exact_total_bytes;
            li.has_gemq   = (ly.exp_gemq_map && ly.ffn_gate_exps_q4 && ly.ffn_up_exps_q4 && ly.ffn_down_exps_q4);
            li.gemq_map   = li.has_gemq ? reinterpret_cast<const int16_t *>(ly.exp_gemq_map->data) : nullptr;
            int n_q2 = n_expert_, n_q4 = 0;
            if (li.has_gemq) {
                n_q4 = static_cast<int>(ly.ffn_gate_exps_q4->ne[2]);
                n_q2 = static_cast<int>(ly.ffn_gate_exps->ne[2]);
                li.q4_gate_off   = gguf.tensor_file_offset(*ly.ffn_gate_exps_q4);
                li.q4_up_off     = gguf.tensor_file_offset(*ly.ffn_up_exps_q4);
                li.q4_down_off   = gguf.tensor_file_offset(*ly.ffn_down_exps_q4);
                li.q4_gate_bytes = ly.ffn_gate_exps_q4->slice_bytes();
                li.q4_up_bytes   = ly.ffn_up_exps_q4->slice_bytes();
                li.q4_down_bytes = ly.ffn_down_exps_q4->slice_bytes();
                li.q4_off_up     = align64(li.q4_gate_bytes);
                li.q4_off_down   = li.q4_off_up + align64(li.q4_up_bytes);
                li.q4_stride     = li.q4_off_down + align64(li.q4_down_bytes);
                li.q4_pool_id    = get_or_add_pool(li.q4_stride, li.q4_off_up, li.q4_off_down);
                pools_[li.q4_pool_id].max_useful += n_q4;
                pools_[li.q4_pool_id].exact_bytes += static_cast<size_t>(n_q4) * li.q4_stride;
                exact_total_bytes += static_cast<size_t>(n_q4) * li.q4_stride;
                max_gate_bytes_ = std::max(max_gate_bytes_, li.q4_gate_bytes);
                max_up_bytes_   = std::max(max_up_bytes_,   li.q4_up_bytes);
                max_down_bytes_ = std::max(max_down_bytes_, li.q4_down_bytes);
            }
            exact_total_bytes += static_cast<size_t>(n_q2) * li.stride;
            li.is_tmac_q2 = false;
#if defined(__aarch64__)
            if (enable_tmac && mi > 0 && h > 0 && (mi % 16) == 0 && (h % 16) == 0 &&
                (mi % 64) == 0 && (h % 64) == 0 &&
                ly.ffn_gate_exps->type == TensorType::Q2_0 &&
                ly.ffn_up_exps->type   == TensorType::Q2_0 &&
                ly.ffn_down_exps->type == TensorType::Q2_0) {
                li.is_tmac_q2 = true;
                tmac_any_ = true;
            }
#else
            (void)enable_tmac;
#endif
            li.pool_id = get_or_add_pool(li.stride, li.off_up, li.off_down);
            pools_[li.pool_id].max_useful += n_q2;
            pools_[li.pool_id].exact_bytes += static_cast<size_t>(n_q2) * li.stride;

            max_gate_bytes_ = std::max(max_gate_bytes_, li.gate_bytes);
            max_up_bytes_   = std::max(max_up_bytes_,   li.up_bytes);
            max_down_bytes_ = std::max(max_down_bytes_, li.down_bytes);
        }
        off_up_   = align64(max_gate_bytes_);
        off_down_ = off_up_ + align64(max_up_bytes_);
        slot_stride_ = off_down_ + align64(max_down_bytes_);

        const size_t budget_bytes = static_cast<size_t>(budget_mib) * 1024u * 1024u;
        const int max_useful = n_moe_layers_ * n_expert_;
        direct_exact_ = (exact_total_bytes > 0 && budget_bytes >= exact_total_bytes);
        size_t total_bytes = 0;
        if (direct_exact_) {
            // Zero-padding exact direct slab: every (layer, expert) owns its exact-size slot (0 eviction, 0 padding)!
            num_slots_ = max_useful;
            total_bytes = exact_total_bytes;
        } else {
            // Zero-padding multi-pool proportional Clock-LRU: each quant size-class gets its exact-stride pool
            // so Q2_0 layers never waste 2x RAM on Q4_K padding, maximizing residency and keeping T-MAC active!
            num_slots_ = 0;
            size_t running_off = 0;
            for (auto & sp : pools_) {
                const int min_sp = std::min(sp.max_useful, std::max(64, n_expert_ / 2));
                const double frac = (exact_total_bytes > 0)
                    ? (static_cast<double>(sp.exact_bytes) / static_cast<double>(exact_total_bytes))
                    : (1.0 / static_cast<double>(std::max<size_t>(1, pools_.size())));
                const size_t sp_budget = static_cast<size_t>(frac * static_cast<double>(budget_bytes));
                int ns = static_cast<int>(sp_budget / sp.stride);
                if (ns < min_sp) ns = min_sp;
                if (ns > sp.max_useful) ns = sp.max_useful;
                sp.slot_start = num_slots_;
                sp.num_slots = ns;
                sp.clock_hand = 0;
                sp.slab_base_off = running_off;
                num_slots_ += ns;
                running_off += static_cast<size_t>(ns) * sp.stride;
            }
            total_bytes = running_off;
            // Per-pool T-MAC gate: enable T-MAC 16-row LUT on Q2_0 layers whenever their pool is >=75% resident
            // (Zipf routing yields >95% hit rate at >=75% residency, so T-MAC's 1.75x compute win dominates!).
            tmac_any_ = false;
            for (int l = n_dense_lead; l < n_layer; ++l) {
                auto & li = layer_info_[l];
                if (li.is_tmac_q2) {
                    const auto & sp = pools_[li.pool_id];
                    if (sp.num_slots * 4 < sp.max_useful * 3) {
                        li.is_tmac_q2 = false;
                    } else {
                        tmac_any_ = true;
                    }
                }
            }
        }
        total_bytes_ = total_bytes;

        // Allocate 64B-aligned slot memory (v1.3: non-swappable Vulkan KGSL HOST_CACHED UMA chunks when vk_pool active,
        // else single demand-paged qc::qc_aligned_alloc() slab arena!).
        slab_ = nullptr;
        if (!vk_pool) {
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L || defined(__APPLE__) || defined(__ANDROID__)
            void * ptr = nullptr;
            if (qc::qc_aligned_alloc(&ptr, 64, total_bytes) != 0 || !ptr) {
                throw std::bad_alloc();
            }
            slab_ = static_cast<uint8_t *>(ptr);
#else
            slab_ = static_cast<uint8_t *>(std::malloc(total_bytes));
            if (!slab_) throw std::bad_alloc();
#endif
        }
        // Do NOT memset entire slab upfront (demand-pages only as slots fill -> instant load!)
        slots_.reset(new SlotMeta[static_cast<size_t>(num_slots_)]);
        size_t rem_bytes = total_bytes;
        if (direct_exact_) {
            size_t cur_off = 0;
            for (int l = n_dense_lead; l < n_layer; ++l) {
                const auto & li = layer_info_[l];
                const int base_s = (l - n_dense_lead) * n_expert_;
                for (int e = 0; e < n_expert_; ++e) {
                    const bool is_q4 = li.has_gemq && (li.gemq_map[e] >= 0);
                    const size_t st = is_q4 ? li.q4_stride   : li.stride;
                    const size_t ou = is_q4 ? li.q4_off_up   : li.off_up;
                    const size_t od = is_q4 ? li.q4_off_down : li.off_down;
                    auto & sm = slots_[base_s + e];
                    sm.key = -1;
                    sm.ref_bit = 0;
                    sm.pin_count = 0;
                    sm.was_prefetched = false;
                    sm.base = vk_pool ? vk_pool->alloc(st, 64, rem_bytes)
                                      : (slab_ + cur_off);
                    cur_off += st;
                    rem_bytes = (rem_bytes >= st) ? (rem_bytes - st) : 0;
                    sm.off_up = ou;
                    sm.off_down = od;
                    sm.state.store(kSlotFree, std::memory_order_relaxed);
                }
            }
        } else {
            for (const auto & sp : pools_) {
                for (int j = 0; j < sp.num_slots; ++j) {
                    auto & sm = slots_[sp.slot_start + j];
                    sm.key = -1;
                    sm.ref_bit = 0;
                    sm.pin_count = 0;
                    sm.was_prefetched = false;
                    sm.base = vk_pool ? vk_pool->alloc(sp.stride, 64, rem_bytes)
                                      : (slab_ + sp.slab_base_off + static_cast<size_t>(j) * sp.stride);
                    rem_bytes = (rem_bytes >= sp.stride) ? (rem_bytes - sp.stride) : 0;
                    sm.off_up = sp.off_up;
                    sm.off_down = sp.off_down;
                    sm.state.store(kSlotFree, std::memory_order_relaxed);
                }
            }
        }
        key_to_slot_.assign(static_cast<size_t>(n_moe_layers_ * n_expert_), -1);
        clock_hand_ = 0;
        enabled_ = true;

        // Launch dedicated async flash pread() I/O worker pool
        const int nt = std::max(1, std::min(4, n_io_threads));
        stop_.store(false, std::memory_order_relaxed);
        io_threads_.reserve(static_cast<size_t>(nt));
        for (int i = 0; i < nt; ++i) {
            io_threads_.emplace_back(&MiniCpm5ExpertSlabCache::io_worker_loop, this);
        }
    }

    void shutdown() {
        if (!io_threads_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_release);
            }
            io_cv_.notify_all();
            for (auto & t : io_threads_) if (t.joinable()) t.join();
            io_threads_.clear();
        }
        if (slab_) {
            qc::qc_aligned_free(slab_);
            slab_ = nullptr;
        }
        slots_.reset();
        key_to_slot_.clear();
        enabled_ = false;
    }

    bool enabled() const { return enabled_; }
    bool tmac_any() const { return tmac_any_; }
    bool layer_tmac_packed(int l) const {
        return enabled_ && l >= 0 && l < static_cast<int>(layer_info_.size()) && layer_info_[l].is_tmac_q2;
    }
    int num_slots() const { return num_slots_; }
    int pool_num_slots(int layer) const {
        if (!enabled_) return 0;
        if (direct_exact_) return num_slots_;
        if (layer >= 0 && layer < static_cast<int>(layer_info_.size())) {
            const int pid = layer_info_[layer].pool_id;
            if (pid >= 0 && pid < static_cast<int>(pools_.size())) return pools_[pid].num_slots;
        }
        return num_slots_;
    }
    size_t slot_stride() const { return slot_stride_; }
    size_t total_bytes() const { return total_bytes_; }
    const Stats & stats() const { return stats_; }
    void reset_stats() { stats_ = Stats{}; }

    const uint8_t * slot_gate(int slot) const {
        return slots_[slot].base;
    }
    const uint8_t * slot_up(int slot) const {
        return slots_[slot].base + slots_[slot].off_up;
    }
    const uint8_t * slot_down(int slot) const {
        return slots_[slot].base + slots_[slot].off_down;
    }

    // Non-blocking async prefetch for a batch of experts in one lock!
    void prefetch_async_batch(int layer, const int * eids, int n) {
        if (!enabled_ || layer < n_dense_lead_ || layer >= n_layer_ || n <= 0) return;
        const int base_key = (layer - n_dense_lead_) * n_expert_;
        if (direct_exact_) {
            bool any_missing = false;
            for (int i = 0; i < n; ++i) {
                if (slots_[base_key + eids[i]].state.load(std::memory_order_acquire) != kSlotReady) {
                    any_missing = true;
                    break;
                }
            }
            if (!any_missing) return;
        }
        int queued = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            // Cap queued prefetch slots in this pool to <=25% of pool capacity so demand pins (<=50%) can NEVER deadlock!
            int pf_budget = n;
            if (!direct_exact_) {
                const auto & sp = pools_[layer_info_[layer].pool_id];
                int loading = 0;
                for (int j = 0; j < sp.num_slots; ++j) {
                    if (slots_[sp.slot_start + j].state.load(std::memory_order_acquire) == kSlotLoading) ++loading;
                }
                const int max_loading = std::max(1, sp.num_slots / 4);
                pf_budget = std::max(0, std::min(n, max_loading - loading));
            }
            for (int i = 0; i < n; ++i) {
                const int eid = eids[i];
                const int key = base_key + eid;
                if (key_to_slot_[key] >= 0) {
                    slots_[key_to_slot_[key]].ref_bit = 1;
                    continue;
                }
                if (queued >= pf_budget) break;
                const int slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/true);
                if (slot < 0) break;
                io_queue_.push_back({slot, layer, eid});
                ++queued;
            }
        }
        if (queued > 0) io_cv_.notify_all();
    }

    // Non-blocking async prefetch for (layer, eid)
    void prefetch_async(int layer, int eid) {
        prefetch_async_batch(layer, &eid, 1);
    }

    // Tarkh v7.0: Lock-free best-effort residency probe for Top-P Pinned Hot-Bias routing
    bool is_resident(int layer, int eid) const {
        if (!enabled_ || layer < n_dense_lead_ || layer >= n_layer_ || eid < 0 || eid >= n_expert_) return false;
        const int key = (layer - n_dense_lead_) * n_expert_ + eid;
        if (direct_exact_) return slots_[key].state.load(std::memory_order_acquire) == kSlotReady;
        return key_to_slot_[key] >= 0;
    }

    // Acquire and pin (layer, eid) for immediate execution.
    // Returns {slot_idx, already_ready}. Caller MUST call release_pin(slot_idx) after compute!
    std::pair<int, bool> acquire_pin(int layer, int eid) {
        const int key = (layer - n_dense_lead_) * n_expert_ + eid;
        if (direct_exact_ && slots_[key].state.load(std::memory_order_acquire) == kSlotReady) {
            stats_.total_reqs += 1;
            stats_.cache_hits += 1;
            return {key, true};
        }
        int slot = -1;
        bool need_io = false;
        bool ready_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.total_reqs += 1;
            slot = key_to_slot_[key];
            if (slot >= 0) {
                auto & sm = slots_[slot];
                if (!direct_exact_) sm.pin_count += 1;
                sm.ref_bit = 1;
                const int st = sm.state.load(std::memory_order_acquire);
                ready_now = (st == kSlotReady);
                if (sm.was_prefetched) {
                    stats_.prefetch_hits += 1;
                    sm.was_prefetched = false;
                } else {
                    stats_.cache_hits += 1;
                }
            } else {
                stats_.cold_misses += 1;
                slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/false);
                if (slot < 0) {
                    throw std::runtime_error("MiniCpm5ExpertSlabCache: no free/unpinned slots");
                }
                if (!direct_exact_) slots_[slot].pin_count += 1;
                // Push to FRONT (high priority) so I/O workers fetch demand misses before speculative prefetches!
                io_queue_.push_front({slot, layer, eid});
                need_io = true;
            }
        }
        if (need_io) io_cv_.notify_one();
        return {slot, ready_now};
    }

    // Wait until a pinned slot finishes loading from flash (or load inline if still queued to avoid head-of-line delay!)
    void wait_ready(int slot) {
        auto & sm = slots_[slot];
        if (sm.state.load(std::memory_order_acquire) == kSlotReady) return;

        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        // Try to claim our own job directly from io_queue_ so CPU threads never sit idle waiting behind low-priority prefetches!
        IoJob stolen{-1, -1, -1};
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = io_queue_.begin(); it != io_queue_.end(); ++it) {
                if (it->slot == slot) {
                    stolen = *it;
                    io_queue_.erase(it);
                    break;
                }
            }
        }
        if (stolen.slot >= 0) {
            execute_pread_job(stolen);
        } else {
            // Another I/O thread is actively executing pread() for this slot right now -> brief spin/wait!
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] { return sm.state.load(std::memory_order_acquire) == kSlotReady; });
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::lock_guard<std::mutex> lk(mu_);
        stats_.io_wait_ms += ms;
    }

    void release_pin(int slot) {
        if (direct_exact_) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_[slot].pin_count > 0) slots_[slot].pin_count -= 1;
    }

    void release_pin_batch(const int * slot_ids, int n) {
        if (direct_exact_ || n <= 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i) {
            const int s = slot_ids[i];
            if (s >= 0 && slots_[s].pin_count > 0) slots_[s].pin_count -= 1;
        }
    }

private:
    static constexpr int kSlotFree    = 0;
    static constexpr int kSlotLoading = 1;
    static constexpr int kSlotReady   = 2;

    struct LayerFileInfo {
        size_t gate_off = 0, up_off = 0, down_off = 0;
        size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
        size_t base_off = 0, off_up = 0, off_down = 0, stride = 0;
        int pool_id = 0;
        bool is_tmac_q2 = false;
        // Wave 14 (v1.4) per-expert GEMQ hot Q4_K pool support
        bool has_gemq = false;
        const int16_t * gemq_map = nullptr;
        size_t q4_gate_off = 0, q4_up_off = 0, q4_down_off = 0;
        size_t q4_gate_bytes = 0, q4_up_bytes = 0, q4_down_bytes = 0;
        size_t q4_off_up = 0, q4_off_down = 0, q4_stride = 0;
        int q4_pool_id = 0;
    };
    struct SizePool {
        size_t stride = 0, off_up = 0, off_down = 0;
        size_t slab_base_off = 0;
        size_t exact_bytes = 0;
        int max_useful = 0;
        int slot_start = 0;
        int num_slots = 0;
        int clock_hand = 0;
    };
    struct SlotMeta {
        int key = -1;
        int pin_count = 0;
        uint8_t ref_bit = 0;
        bool was_prefetched = false;
        uint8_t * base = nullptr;
        size_t off_up = 0, off_down = 0;
        std::atomic<int> state{kSlotFree};
    };
    struct IoJob {
        int slot;
        int layer;
        int eid;
    };

    int alloc_slot_locked(int layer, int eid, int new_key, bool is_prefetch) {
        if (direct_exact_) {
            const int s = new_key;
            auto & sm = slots_[s];
            sm.key = new_key;
            sm.ref_bit = 1;
            sm.was_prefetched = is_prefetch;
            sm.state.store(kSlotLoading, std::memory_order_release);
            key_to_slot_[new_key] = s;
            return s;
        }
        // Per-size-class Clock-LRU scan: strictly within pools_[pid] (zero padding waste, supports GEMQ mixed layers!)
        const auto & li = layer_info_[layer];
        const bool is_q4 = li.has_gemq && (li.gemq_map[eid] >= 0);
        auto & sp = pools_[is_q4 ? li.q4_pool_id : li.pool_id];
        for (int pass = 0; pass < 2 * sp.num_slots; ++pass) {
            const int s = sp.slot_start + sp.clock_hand;
            sp.clock_hand = (sp.clock_hand + 1 < sp.num_slots) ? (sp.clock_hand + 1) : 0;
            auto & sm = slots_[s];
            const int st = sm.state.load(std::memory_order_acquire);
            if (sm.pin_count > 0 || st == kSlotLoading) continue;
            if (sm.key >= 0 && sm.ref_bit != 0) {
                sm.ref_bit = 0;
                continue;
            }
            if (sm.key >= 0) {
                key_to_slot_[sm.key] = -1;
            }
            sm.key = new_key;
            sm.ref_bit = 1;
            sm.was_prefetched = is_prefetch;
            sm.state.store(kSlotLoading, std::memory_order_release);
            key_to_slot_[new_key] = s;
            return s;
        }
        return -1;
    }

    static void pread_full(int fd, uint8_t * dst, size_t nbytes, size_t file_off) {
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t r = ::pread(fd, dst + done, nbytes - done, static_cast<off_t>(file_off + done));
            if (r <= 0) throw std::runtime_error("MiniCpm5ExpertSlabCache: pread() failed");
            done += static_cast<size_t>(r);
        }
    }

    void execute_pread_job(const IoJob & job) {
        const auto & li = layer_info_[job.layer];
        const auto & sm = slots_[job.slot];
        uint8_t * base = sm.base;
        const size_t ou = sm.off_up;
        const size_t od = sm.off_down;
        const bool is_q4 = li.has_gemq && (li.gemq_map[job.eid] >= 0);
        const int loc_e  = li.has_gemq ? (is_q4 ? static_cast<int>(li.gemq_map[job.eid]) : static_cast<int>(~li.gemq_map[job.eid])) : job.eid;
        const size_t gb  = is_q4 ? li.q4_gate_bytes : li.gate_bytes;
        const size_t ub  = is_q4 ? li.q4_up_bytes   : li.up_bytes;
        const size_t db  = is_q4 ? li.q4_down_bytes : li.down_bytes;
        const size_t goff = (is_q4 ? li.q4_gate_off : li.gate_off) + static_cast<size_t>(loc_e) * gb;
        const size_t uoff = (is_q4 ? li.q4_up_off   : li.up_off)   + static_cast<size_t>(loc_e) * ub;
        const size_t doff = (is_q4 ? li.q4_down_off : li.down_off) + static_cast<size_t>(loc_e) * db;
        pread_full(fd_, base,      gb, goff);
        pread_full(fd_, base + ou, ub, uoff);
        pread_full(fd_, base + od, db, doff);
#if defined(__aarch64__)
        if (!is_q4 && li.is_tmac_q2) {
            pack_q2_0_to_tmac16_inplace(base,      tmac_mi_, tmac_h_);
            pack_q2_0_to_tmac16_inplace(base + ou, tmac_mi_, tmac_h_);
            pack_q2_0_to_tmac16_inplace(base + od, tmac_h_,  tmac_mi_);
        }
#endif
        bytes_read_atomic_.fetch_add(gb + ub + db, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(done_mu_);
            slots_[job.slot].state.store(kSlotReady, std::memory_order_release);
        }
        done_cv_.notify_all();
        // Immediately drop freshly pread() pages from OS page cache AFTER unblocking compute so
        // gigabytes of expert streaming NEVER pollute page cache or trigger Android kswapd storms!
#if !defined(__APPLE__)
        ::posix_fadvise(fd_, static_cast<off_t>(goff), static_cast<off_t>(gb), POSIX_FADV_DONTNEED);
        ::posix_fadvise(fd_, static_cast<off_t>(uoff), static_cast<off_t>(ub), POSIX_FADV_DONTNEED);
        ::posix_fadvise(fd_, static_cast<off_t>(doff), static_cast<off_t>(db), POSIX_FADV_DONTNEED);
#endif
    }

    void io_worker_loop() {
        while (true) {
            IoJob job{-1, -1, -1};
            {
                std::unique_lock<std::mutex> lk(mu_);
                io_cv_.wait(lk, [&] { return stop_.load(std::memory_order_acquire) || !io_queue_.empty(); });
                if (stop_.load(std::memory_order_acquire) && io_queue_.empty()) return;
                job = io_queue_.front();
                io_queue_.pop_front();
            }
            execute_pread_job(job);
            stats_.bytes_read = bytes_read_atomic_.load(std::memory_order_relaxed);
        }
    }

    bool enabled_ = false;
    bool direct_exact_ = false;
    bool tmac_any_ = false;
    int tmac_mi_ = 0, tmac_h_ = 0;
    int fd_ = -1;
    int n_layer_ = 0;
    int n_dense_lead_ = 0;
    int n_expert_ = 0;
    int n_moe_layers_ = 0;
    int num_slots_ = 0;
    int clock_hand_ = 0;
    size_t max_gate_bytes_ = 0, max_up_bytes_ = 0, max_down_bytes_ = 0;
    size_t off_up_ = 0, off_down_ = 0, slot_stride_ = 0, total_bytes_ = 0;
    std::vector<LayerFileInfo> layer_info_;
    std::vector<SizePool> pools_;

    uint8_t * slab_ = nullptr;
    std::unique_ptr<SlotMeta[]> slots_;
    std::vector<int> key_to_slot_;

    std::mutex mu_;
    std::condition_variable io_cv_;
    std::deque<IoJob> io_queue_;
    std::atomic<bool> stop_{false};
    std::vector<std::thread> io_threads_;

    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::atomic<uint64_t> bytes_read_atomic_{0};
    Stats stats_;
};

// ============================================================================
// Minimal Zero-Dependency Safetensors Loader for OpenBMB Expert Prefetch Predictor
// Loads blk.{1..27}.ffn_gate_inp_pred.weight & ffn_gate_inp_pred_prev.weight (BF16 [160, 2048])!
// ============================================================================
class MiniCpm5PrefetchPredictor {
public:
    bool loaded() const { return loaded_; }

    bool load_safetensors(const std::string & path, int n_layer, int n_dense_lead, int n_expert, int n_embd) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char *>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (16u << 20)) return false;
        std::string hdr(hdr_len, '\0');
        f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!f) return false;

        const size_t data_base = 8u + static_cast<size_t>(hdr_len);
        const int nb = n_embd / 32;
        pred_w_q8_.assign(static_cast<size_t>(n_layer), {});
        pred_prev_w_q8_.assign(static_cast<size_t>(n_layer), {});
        std::vector<uint16_t> raw_bf16(static_cast<size_t>(n_expert) * static_cast<size_t>(n_embd));
        std::vector<float> row_f32(static_cast<size_t>(n_embd));

        auto parse_tensor_q8 = [&](const std::string & key, std::vector<BlockQ8_0> & out_q8) -> bool {
            const std::string needle = "\"" + key + "\"";
            const size_t pos = hdr.find(needle);
            if (pos == std::string::npos) return false;
            const size_t off_pos = hdr.find("\"data_offsets\"", pos);
            if (off_pos == std::string::npos) return false;
            const size_t lb = hdr.find('[', off_pos);
            const size_t comma = hdr.find(',', lb);
            const size_t rb = hdr.find(']', comma);
            if (lb == std::string::npos || comma == std::string::npos || rb == std::string::npos) return false;
            const size_t o0 = std::stoull(hdr.substr(lb + 1, comma - lb - 1));
            const size_t o1 = std::stoull(hdr.substr(comma + 1, rb - comma - 1));
            const size_t expected = static_cast<size_t>(n_expert) * static_cast<size_t>(n_embd) * 2u;
            if (o1 <= o0 || (o1 - o0) != expected) return false;
            f.seekg(static_cast<std::streamoff>(data_base + o0));
            f.read(reinterpret_cast<char *>(raw_bf16.data()), static_cast<std::streamsize>(expected));
            if (!f) return false;
            out_q8.resize(static_cast<size_t>(n_expert) * static_cast<size_t>(nb));
            for (int e = 0; e < n_expert; ++e) {
                const uint16_t * src = raw_bf16.data() + static_cast<size_t>(e) * n_embd;
                for (int j = 0; j < n_embd; ++j) {
                    uint32_t u = static_cast<uint32_t>(src[j]) << 16;
                    std::memcpy(&row_f32[j], &u, 4);
                }
                quantize_q8_0(row_f32.data(), out_q8.data() + static_cast<size_t>(e) * nb, n_embd);
            }
            return true;
        };

        int n_ok = 0;
        for (int l = n_dense_lead; l < n_layer; ++l) {
            const std::string k1 = "blk." + std::to_string(l) + ".ffn_gate_inp_pred.weight";
            const std::string k2 = "blk." + std::to_string(l) + ".ffn_gate_inp_pred_prev.weight";
            if (parse_tensor_q8(k1, pred_w_q8_[l])) {
                ++n_ok;
                parse_tensor_q8(k2, pred_prev_w_q8_[l]); // optional _prev
            }
        }
        // Accept both 1-layer-ahead (n_moe_layers) and 2-layer-ahead Prefetch2L (n_moe_layers - 1) predictors!
        loaded_ = (n_ok > 0 && n_ok >= (n_layer - n_dense_lead - 2));
        return loaded_;
    }

    const BlockQ8_0 * w_cur_q8(int layer) const {
        return (layer >= 0 && static_cast<size_t>(layer) < pred_w_q8_.size() && !pred_w_q8_[layer].empty())
               ? pred_w_q8_[layer].data() : nullptr;
    }
    const BlockQ8_0 * w_prev_q8(int layer) const {
        return (layer >= 0 && static_cast<size_t>(layer) < pred_prev_w_q8_.size() && !pred_prev_w_q8_[layer].empty())
               ? pred_prev_w_q8_[layer].data() : nullptr;
    }

private:
    bool loaded_ = false;
    std::vector<std::vector<BlockQ8_0>> pred_w_q8_;
    std::vector<std::vector<BlockQ8_0>> pred_prev_w_q8_;
};

// ============================================================================
// Ultra-Optimized MiniCPM5-15B-A2.5B Inference Engine (Zero Dependencies!)
//   - 4-row NEON SDOT Q4_K + Q6_K + ARMv8.6 i8mm SMMLA Batched Prefill
//   - Fused 1-Barrier Q+K+V+AttnGate & 1-Barrier 16-Expert MoE + Shared Expert
//   - Explicit Fixed-RAM LRU Expert Slab Cache + Async Flash pread() Prefetcher
//   - Official OpenBMB 30 MiB Expert Prefetch Predictor + Built-in Lookahead
// ============================================================================
class MiniCpm5Engine {
public:
    struct Profile {
        double attn_ms = 0.0;
        double moe_ms = 0.0;
        double dense_ms = 0.0;
        double head_ms = 0.0;
        double pred_ms = 0.0;
        int tokens = 0;
    };

    struct KvSlot {
        int pos = 0;
        std::vector<std::vector<uint16_t>> k_cache;
        std::vector<std::vector<uint16_t>> v_cache;
        std::vector<float> prev_fn;
        bool has_prev_fn = false;
    };

    MiniCpm5Engine() = default;

    MiniCpm5Engine(const GgufFile & gguf, ThreadPool & pool, MiniCpm5Options opts = {})
        : gguf_(&gguf), pool_(&pool), opts_(std::move(opts)) {
        load_config();
        load_tensors();
        init_state();
        init_embd_cache();
        init_expert_cache();
        init_codec_slicing();
        if (gguf_ && gguf_->fd() >= 0) {
            kv_disk_compute_model_fingerprint_fd(gguf_->fd(), model_file_size_, model_fingerprint_);
        }
    }

    MiniCpm5Engine(const std::string & tarkh_path, ThreadPool & pool,
                   MiniCpm5Options opts = {}, bool verify_hashes = false) {
        load_tarkh(tarkh_path, opts, &pool, verify_hashes);
    }

    ~MiniCpm5Engine() {
        if (use_mflash_kv_) kv_mflash_.print_summary(/*force=*/false);
        quanta_pool_.shutdown();
        cache_.shutdown();
        dense_pin_arena_.release_all();
        vk_slab_pool_.release_all();
    }

    void load_tarkh(const std::string & model_path, const MiniCpm5Options & opts,
                   ThreadPool * external_pool = nullptr, bool verify_hashes = false,
                   int n_threads = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        if (use_mflash_kv_) kv_mflash_.print_summary(/*force=*/false);
        quanta_pool_.shutdown();
        cache_.shutdown();
        dense_pin_arena_.release_all();
        vk_slab_pool_.release_all();
        gguf_ = nullptr;
        tarkh_mode_ = true;
        opts_ = opts;
        cfg_ = {};
        prof_ = {};
        pos_ = 0;
        use_mflash_kv_ = false;
        mflash_decode_steps_ = 0;
        model_dir_.clear();
        has_prev_fn_ = false;
        spec_base_pos_ = -1;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
        vk_prefill_ran_ = false;
        prefill_drop_cold_active_ = false;
        prefill_drop_cold_explicit_ = false;
        prefill_drop_cold_auto_allow_ = false;
        prefill_drop_cold_mid_ = false;
        prefill_drop_cold_auto_ = false;
        tok_embd_ = nullptr;
        out_norm_ = nullptr;
        lm_head_ = nullptr;
        layers_.clear();
        embd_lazy_enabled_ = false;
        codec_active_ = false;
        expert_cache_mib_actual_ = 0;
        b_cap_ = 0;
        tarkh_tok_loaded_ = false;
        tarkh_embed_.reset();
        tarkh_out_norm_.clear();
        tarkh_lm_head_.reset();
        tarkh_a8_cache_.clear();
        tarkh_a8_batch_cache_.clear();

        if (external_pool != nullptr) {
            owned_pool_.reset();
            pool_ = external_pool;
        } else {
            owned_pool_ = std::make_unique<ThreadPool>(n_threads);
            pool_ = owned_pool_.get();
        }

        tarkh_file_.open(model_path, verify_hashes);
        tarkh_file_bytes_ = static_cast<uint64_t>(tarkh_file_.file_size());
        kv_disk_compute_model_fingerprint(model_path, model_file_size_, model_fingerprint_);
        qc::read_host_meminfo_mib(mem_total_at_load_mib_, mem_avail_at_load_mib_);
        const qc::QuantaPoolMemInfo qpool_mem_at_load = qc::read_quanta_pool_mem_info();
        const std::string dir = minicpm5_tarkh_detail::dir_of_path(model_path);
        model_dir_ = dir;
        load_tarkh_config(dir);

        const std::string tok_path = dir + "/tokenizer.json";
        if (tarkh_file_.has_embedded_file("tokenizer.json")) {
            minicpm5_tarkh_detail::load_hf_tokenizer_json_str(tarkh_file_.embedded_file("tokenizer.json"), tarkh_tok_, "minicpm5");
            tarkh_tok_loaded_ = true;
        } else if (minicpm5_tarkh_detail::file_exists(tok_path)) {
            minicpm5_tarkh_detail::load_hf_tokenizer_json(tok_path, tarkh_tok_, "minicpm5");
            tarkh_tok_loaded_ = true;
        }

        init_vk_tarkh_prefill();
        load_tarkh_weights();
        init_state();
        size_t preload_kv_reserve = 256ULL << 20;
        uint64_t qpool_kv_working = static_cast<uint64_t>(kv_ram_bytes());
        if (use_paged_kv_) {
            const size_t hot_toks = static_cast<size_t>(std::max(PagedKvStore::kPageSize, opts_.kv_ram_hot_tokens));
            const size_t kv_bpt = static_cast<size_t>(cfg_.n_layer) *
                                  static_cast<size_t>(cfg_.n_head_kv) *
                                  static_cast<size_t>(cfg_.head_dim / 32) * 2u * sizeof(BlockQ8_0);
            preload_kv_reserve = std::max<size_t>(preload_kv_reserve, hot_toks * kv_bpt + (size_t(192) << 20));
            qpool_kv_working = std::max<uint64_t>(qpool_kv_working, static_cast<uint64_t>(hot_toks * kv_bpt));
        } else if (use_mflash_kv_) {
            const size_t mf_max = kv_mflash_.max_ram_bytes();
            const size_t bk_per_head = (cfg_.head_dim <= 128) ? 20u : 36u;
            const size_t binkv_bpt = opts_.kv_binkv
                ? (static_cast<size_t>(cfg_.n_layer) * static_cast<size_t>(cfg_.n_head_kv) * bk_per_head)
                : 0u;
            const size_t binkv_work = static_cast<size_t>(std::min(cfg_.max_ctx, 262144)) * binkv_bpt;
            qpool_kv_working = std::max<uint64_t>(qpool_kv_working, static_cast<uint64_t>(mf_max + binkv_work));
            preload_kv_reserve = std::max<size_t>(preload_kv_reserve, mf_max + binkv_work + (size_t(128) << 20));
        }
        // Initialize Quanta Explicit Hot-Expert RAM Pool (RssAnon) + Zero-Pollution ::pread() bypass
        // when file_size > 0.78 * safe_usable_ram (zero overhead Full-RAM mmap on >=12 GB hosts).
        init_quanta_expert_pool(qpool_mem_at_load, qpool_kv_working);
        tarkh_file_.start_budget_preload(preload_kv_reserve, "minicpm5", /*bg_experts=*/true,
                                         /*skip_experts=*/quanta_pool_.active());

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const std::string cmode_s = compute_mode_summary();
        std::fprintf(stderr,
            "[tarkh-minicpm5] loaded %s (%dL, dense=%d, H=%d, Q=%d/%d D=%d, %dE top-%d MI=%d SI=%d, gated=%d, V=%d, ctx=%d kv=%s, %.1f MiB, %d threads, verify=%s, compute=%s) in %.1f ms\n",
            tarkh_file_.path().c_str(), cfg_.n_layer, cfg_.n_dense_lead, cfg_.n_embd,
            cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim,
            cfg_.n_expert, cfg_.n_expert_used, cfg_.n_ff_exp, cfg_.n_ff_shexp,
            cfg_.use_gated_attention ? 1 : 0, cfg_.vocab_size, cfg_.max_ctx,
            use_paged_kv_ ? "paged" : (use_mflash_kv_ ? (kv_mflash_.k4v4() ? "mflash-k4v4" : (kv_mflash_.k8v4() ? "mflash-k8v4" : "mflash-q8")) : (opts_.kv_k4v4 ? "k4v4" : (opts_.kv_k8v4 ? "k8v4" : "fp16"))),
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
        MiniCpm5Options opts;
        opts.max_ctx = max_ctx;
        load_tarkh(model_path, opts, nullptr, verify_hashes, n_threads);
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
    bool paged_kv_enabled() const { return use_paged_kv_; }
    bool mflash_kv_enabled() const { return use_mflash_kv_; }
    bool mflash_blk_select_enabled() const { return use_mflash_kv_ && mflash_blk_select_; }
    bool kv_binkv_enabled() const { return opts_.kv_binkv; }
    bool kv_binkv_q4_enabled() const { return opts_.kv_binkv_q4; }
    bool kv_k4v4_enabled() const { return opts_.kv_k4v4; }
    bool kv_binkv_adaptive_enabled() const { return opts_.kv_binkv_adaptive; }
    int binkv_layer_k(int l) const noexcept {
        const int base_k = opts_.kv_sparse_k;
        if (!opts_.kv_binkv_adaptive || base_k <= 0 || cfg_.n_layer < 8 || l < 0 || l >= cfg_.n_layer) {
            return base_k;
        }
        int num = 1, den = 1;
        if (l < 2 || l >= cfg_.n_layer - 2) {
            num = 1; den = 2; // early/late syntactic layers: 0.50*K
        } else if (l < cfg_.n_layer / 3) {
            num = 5; den = 8; // early-mid: 0.625*K
        } else if (l < (2 * cfg_.n_layer) / 3) {
            num = 1; den = 1; // core retrieval induction layers: 1.00*K
        } else {
            num = 3; den = 4; // late-mid consolidation: 0.75*K
        }
        int k = (base_k * num + den - 1) / den;
        k = std::max(64, std::min(base_k, k));
        return ((k + 15) / 16) * 16;
    }
    const PagedKvStore & kv_store() const { return kv_paged_; }
    const MFlashKvStore & mflash_kv_store() const { return kv_mflash_; }
    void print_mflash_stats(bool force = true) const {
        if (use_mflash_kv_) kv_mflash_.print_summary(force);
    }
    size_t kv_ram_bytes() const noexcept {
        const size_t store_b = use_paged_kv_ ? kv_paged_.ram_bytes()
                                             : (use_mflash_kv_ ? kv_mflash_.ram_bytes() : 0u);
        return store_b + live_kv_other_ram_bytes_.load(std::memory_order_relaxed);
    }
    size_t kv_spill_bytes() const noexcept {
        if (use_paged_kv_) return kv_paged_.spill_bytes();
        if (use_mflash_kv_) return kv_mflash_.spill_bytes();
        return 0u;
    }
    int kv_cap_ctx() const { return kv_cap_; }

    // Dynamic/Lazy KV Cache Growth (8K -> 16K -> 32K -> 64K -> 128K -> max_ctx):
    // Automatically shrinks QuantaExpertPool RssAnon before doubling KV capacity so total RAM stays flat!
    void ensure_kv_capacity(int needed_tokens) {
        if (needed_tokens <= kv_cap_ || kv_cap_ >= cfg_.max_ctx) return;
        const int old_cap = kv_cap_;
        int new_cap = std::max(1, kv_cap_);
        while (new_cap < needed_tokens && new_cap < cfg_.max_ctx) {
            new_cap = std::min(cfg_.max_ctx, new_cap * 2);
        }
        if (new_cap <= kv_cap_) return;

        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        const size_t n_layer = static_cast<size_t>(cfg_.n_layer);
        const size_t store_bytes = use_paged_kv_ ? kv_paged_.ram_bytes()
                                                 : (use_mflash_kv_ ? kv_mflash_.ram_bytes() : 0u);
        const size_t cur_bytes = kv_ram_bytes() - store_bytes;
        size_t fut_bytes = 0u;
        if (!use_paged_kv_ && !use_mflash_kv_) {
            if (!k_q4_.empty()) {
                const size_t blks = static_cast<size_t>(new_cap) * static_cast<size_t>(kv_dim / 32);
                fut_bytes += n_layer * blks * (sizeof(BlockQ4_0) + sizeof(BlockQ4_0));
            } else if (!k_q8_.empty()) {
                const size_t blks = static_cast<size_t>(new_cap) * static_cast<size_t>(kv_dim / 32);
                fut_bytes += n_layer * blks * (sizeof(BlockQ8_0) + sizeof(BlockQ4_0));
            } else if (!k_cache_.empty()) {
                const size_t elems = static_cast<size_t>(new_cap) * static_cast<size_t>(kv_dim);
                fut_bytes += n_layer * elems * 2u * sizeof(uint16_t);
            }
            if (!k_quest_.empty()) {
                const size_t qblks = static_cast<size_t>(new_cap / kMsa2Blk + 2);
                fut_bytes += n_layer * qblks * static_cast<size_t>(cfg_.n_head_kv) * sizeof(QuestLandmark);
            }
        }
        for (const auto & bk : k_binkv_) {
            if (!bk.enabled()) continue;
            fut_bytes += static_cast<size_t>(bk.n_kv) * static_cast<size_t>(new_cap) *
                         (static_cast<size_t>(bk.n_words) * sizeof(uint64_t) + sizeof(BinKvMeta));
        }
        const uint64_t delta_bytes = (fut_bytes > cur_bytes) ? static_cast<uint64_t>(fut_bytes - cur_bytes) : 0ULL;
        if (quanta_pool_.active() && delta_bytes > 0u) {
            quanta_pool_.shrink_bytes(delta_bytes);
        }

        if (!use_paged_kv_ && !use_mflash_kv_) {
            if (!k_q4_.empty()) {
                const size_t kv_blks = static_cast<size_t>(new_cap) * static_cast<size_t>(kv_dim / 32);
                for (size_t l = 0; l < k_q4_.size(); ++l) {
                    k_q4_[l].reserve(kv_blks);
                    k_q4_[l].resize(kv_blks);
                    v_q4_[l].reserve(kv_blks);
                    v_q4_[l].resize(kv_blks);
                }
            } else if (!k_q8_.empty()) {
                const size_t kv_blks = static_cast<size_t>(new_cap) * static_cast<size_t>(kv_dim / 32);
                for (size_t l = 0; l < k_q8_.size(); ++l) {
                    k_q8_[l].reserve(kv_blks);
                    k_q8_[l].resize(kv_blks);
                    v_q4_[l].reserve(kv_blks);
                    v_q4_[l].resize(kv_blks);
                }
            } else if (!k_cache_.empty()) {
                const size_t kv_elems = static_cast<size_t>(new_cap) * static_cast<size_t>(kv_dim);
                for (size_t l = 0; l < k_cache_.size(); ++l) {
                    k_cache_[l].reserve(kv_elems);
                    k_cache_[l].resize(kv_elems, 0);
                    v_cache_[l].reserve(kv_elems);
                    v_cache_[l].resize(kv_elems, 0);
                }
            }
            if (!k_quest_.empty()) {
                const size_t qblks = static_cast<size_t>(new_cap / kMsa2Blk + 2);
                const size_t qsz = qblks * static_cast<size_t>(cfg_.n_head_kv);
                for (size_t l = 0; l < k_quest_.size(); ++l) {
                    k_quest_[l].reserve(qsz);
                    k_quest_[l].resize(qsz);
                }
                msa2_packed_.reserve(static_cast<size_t>(new_cap / kMsa2Blk + 4));
            }
        }
        for (auto & bk : k_binkv_) {
            if (bk.enabled()) bk.grow(new_cap);
        }
        kv_cap_ = new_cap;
        publish_kv_ram_bytes();
        std::fprintf(stderr, "[kv-grow] minicpm5 KV %d -> %d / %d (+%.1f MiB, total=%.1f MiB)\n",
                     old_cap, new_cap, cfg_.max_ctx,
                     static_cast<double>(delta_bytes) / 1048576.0,
                     static_cast<double>(kv_ram_bytes()) / 1048576.0);
        std::fflush(stderr);
    }

    // Benchmark helper: allocates, touches, and populates real KV + BinKV buffers up to `n_seed` tokens
    // so steady-state 64K/128K/256K decode & prefill kernels can be timed and parity-verified deterministically.
    bool seed_kv_bench_pos(int n_seed) {
        if (n_seed <= 0 || n_seed >= cfg_.max_ctx) return false;
        reset_state();
        ensure_kv_capacity(n_seed);
        constexpr int kPat = 64;
        const int HD  = cfg_.head_dim;
        const int NKV = cfg_.n_head_kv;
        const int nb  = HD / 32;
        const int kv_nb = NKV * nb;
        const int kv_dim = NKV * HD;

        std::vector<BlockQ8_0> pat_k(static_cast<size_t>(kPat) * nb);
        std::vector<BlockQ8_0> pat_v8(static_cast<size_t>(kPat) * nb);
        std::vector<BlockQ4_0> pat_v4(static_cast<size_t>(kPat) * nb);
        std::vector<uint16_t>  pat_k16(static_cast<size_t>(kPat) * HD);
        std::vector<uint16_t>  pat_v16(static_cast<size_t>(kPat) * HD);
        std::vector<std::vector<float>> pat_k_f(static_cast<size_t>(kPat), std::vector<float>(static_cast<size_t>(HD)));
        std::vector<std::vector<float>> pat_v_f(static_cast<size_t>(kPat), std::vector<float>(static_cast<size_t>(HD)));
        std::vector<BlockQ4_0> pat_k4(static_cast<size_t>(kPat) * nb);

        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        auto next_f = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const uint32_t u = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
            return (static_cast<float>(u) / 8388608.0f) - 1.0f;
        };
        for (int p = 0; p < kPat; ++p) {
            float ss = 0.0f;
            for (int d = 0; d < HD; ++d) {
                const float x = next_f();
                pat_k_f[static_cast<size_t>(p)][static_cast<size_t>(d)] = x;
                ss += x * x;
            }
            const float inv = 1.0f / std::sqrt(ss + 1e-6f);
            for (int d = 0; d < HD; ++d) {
                pat_k_f[static_cast<size_t>(p)][static_cast<size_t>(d)] *= inv;
                pat_k16[static_cast<size_t>(p) * HD + d] = fp32_to_fp16(pat_k_f[static_cast<size_t>(p)][static_cast<size_t>(d)]);
            }
            for (int d = 0; d < HD; ++d) {
                const float vx = next_f() * 0.25f;
                pat_v_f[static_cast<size_t>(p)][static_cast<size_t>(d)] = vx;
                pat_v16[static_cast<size_t>(p) * HD + d] = fp32_to_fp16(vx);
            }
            if (HD % 32 == 0) {
                quantize_q8_0(pat_k_f[static_cast<size_t>(p)].data(), pat_k.data() + static_cast<size_t>(p) * nb, HD);
                quantize_q4_0(pat_k_f[static_cast<size_t>(p)].data(), pat_k4.data() + static_cast<size_t>(p) * nb, HD);
                quantize_q8_0(pat_v_f[static_cast<size_t>(p)].data(), pat_v8.data() + static_cast<size_t>(p) * nb, HD);
                quantize_q4_0(pat_v_f[static_cast<size_t>(p)].data(), pat_v4.data() + static_cast<size_t>(p) * nb, HD);
            }
        }

        const int bnw = binkv_n_words(HD);
        std::vector<uint64_t> pat_bk_bits(static_cast<size_t>(kPat) * bnw);
        std::vector<BinKvMeta> pat_bk_meta(static_cast<size_t>(kPat));
        for (int p = 0; p < kPat; ++p) {
            binkv_encode_key(pat_k_f[static_cast<size_t>(p)].data(), HD,
                             pat_bk_bits.data() + static_cast<size_t>(p) * bnw,
                             &pat_bk_meta[static_cast<size_t>(p)]);
        }

        for (int l = 0; l < cfg_.n_layer; ++l) {
            const bool has_bk = (!k_binkv_.empty() && k_binkv_[static_cast<size_t>(l)].enabled());
            for (int pos = 0; pos < n_seed; ++pos) {
                const int pat = (pos * 13 + 7 + l * 3) & (kPat - 1);
                if (use_paged_kv_) kv_paged_.ensure_slot(l, pos);
                const int32_t mf_slot = use_mflash_kv_ ? kv_mflash_.prepare_write_token(l, pos) : -1;
                const int mf_off = pos & MFlashKvStore::kBlockMask;
                for (int hk = 0; hk < NKV; ++hk) {
                    const int ph = (pat + hk * 17) & (kPat - 1);
                    if (use_paged_kv_) {
                        kv_paged_.write_kv(l, pos, hk,
                                           pat_k_f[static_cast<size_t>(ph)].data(),
                                           pat_v_f[static_cast<size_t>(ph)].data());
                    } else if (use_mflash_kv_) {
                        if (kv_mflash_.k4v4()) {
                            std::memcpy(kv_mflash_.k4_ptr_in_slot(l, mf_slot, mf_off, hk),
                                        pat_k4.data() + static_cast<size_t>(ph) * nb,
                                        static_cast<size_t>(nb) * sizeof(BlockQ4_0));
                        } else {
                            std::memcpy(kv_mflash_.k_ptr_in_slot(l, mf_slot, mf_off, hk),
                                        pat_k.data() + static_cast<size_t>(ph) * nb,
                                        static_cast<size_t>(nb) * sizeof(BlockQ8_0));
                        }
                        if (kv_mflash_.k8v4()) {
                            std::memcpy(kv_mflash_.v4_ptr_in_slot(l, mf_slot, mf_off, hk),
                                        pat_v4.data() + static_cast<size_t>(ph) * nb,
                                        static_cast<size_t>(nb) * sizeof(BlockQ4_0));
                        } else {
                            std::memcpy(kv_mflash_.v8_ptr_in_slot(l, mf_slot, mf_off, hk),
                                        pat_v8.data() + static_cast<size_t>(ph) * nb,
                                        static_cast<size_t>(nb) * sizeof(BlockQ8_0));
                        }
                    } else if (opts_.kv_k4v4 && (HD % 32 == 0)) {
                        std::memcpy(k_q4_[static_cast<size_t>(l)].data() + static_cast<size_t>(pos) * kv_nb + static_cast<size_t>(hk) * nb,
                                    pat_k4.data() + static_cast<size_t>(ph) * nb,
                                    static_cast<size_t>(nb) * sizeof(BlockQ4_0));
                        std::memcpy(v_q4_[static_cast<size_t>(l)].data() + static_cast<size_t>(pos) * kv_nb + static_cast<size_t>(hk) * nb,
                                    pat_v4.data() + static_cast<size_t>(ph) * nb,
                                    static_cast<size_t>(nb) * sizeof(BlockQ4_0));
                    } else if (opts_.kv_k8v4 && (HD % 32 == 0)) {
                        std::memcpy(k_q8_[static_cast<size_t>(l)].data() + static_cast<size_t>(pos) * kv_nb + static_cast<size_t>(hk) * nb,
                                    pat_k.data() + static_cast<size_t>(ph) * nb,
                                    static_cast<size_t>(nb) * sizeof(BlockQ8_0));
                        std::memcpy(v_q4_[static_cast<size_t>(l)].data() + static_cast<size_t>(pos) * kv_nb + static_cast<size_t>(hk) * nb,
                                    pat_v4.data() + static_cast<size_t>(ph) * nb,
                                    static_cast<size_t>(nb) * sizeof(BlockQ4_0));
                    } else {
                        std::memcpy(k_cache_[static_cast<size_t>(l)].data() + static_cast<size_t>(pos) * kv_dim + static_cast<size_t>(hk) * HD,
                                    pat_k16.data() + static_cast<size_t>(ph) * HD,
                                    static_cast<size_t>(HD) * sizeof(uint16_t));
                        std::memcpy(v_cache_[static_cast<size_t>(l)].data() + static_cast<size_t>(pos) * kv_dim + static_cast<size_t>(hk) * HD,
                                    pat_v16.data() + static_cast<size_t>(ph) * HD,
                                    static_cast<size_t>(HD) * sizeof(uint16_t));
                    }
                    if (has_bk) {
                        auto & bk = k_binkv_[static_cast<size_t>(l)];
                        uint64_t * db = bk.bits[static_cast<size_t>(hk)].data() + static_cast<size_t>(pos) * bnw;
                        std::memcpy(db, pat_bk_bits.data() + static_cast<size_t>(ph) * bnw,
                                    static_cast<size_t>(bnw) * sizeof(uint64_t));
                        bk.meta[static_cast<size_t>(hk)][static_cast<size_t>(pos)] = pat_bk_meta[static_cast<size_t>(ph)];
                    }
                }
            }
            if (!use_paged_kv_ && !use_mflash_kv_ && opts_.kv_sparse_k > 0 && !k_quest_.empty()) {
                for (int pos = 15; pos < n_seed; pos += 16) update_k_idx_window(l, pos);
            }
        }
        if (use_paged_kv_) kv_paged_.release_cold_spill_cache();
        pos_ = n_seed;
        has_prev_fn_ = false;
        return true;
    }
    void reset() { reset_state(); }
    void forward_token(int32_t token_id, bool compute_logits = true) { step(token_id, compute_logits); }
    void prefill(const std::vector<int32_t> & ids) {
        if (ids.empty()) return;
        const int n = static_cast<int>(ids.size());
        step_batch(ids.data(), n, n - 1);
    }
    void step_batch_tarkh(const int32_t * tokens, int B, bool compute_all_logits = true) {
        if (!tokens || B <= 0) return;
        step_batch(tokens, B, compute_all_logits ? 0 : (B - 1));
    }

    // Lightweight metadata probe for anti-crash max_safe_ram_ctx guard BEFORE allocating KV cache.
    struct TarkhKvProbe {
        int n_layer = 28;
        int n_full = 28;
        int n_head_kv = 2;
        int head_dim = 128;
        int model_max_ctx = 262144;
        uint64_t file_bytes = 0;
        uint64_t active_weights_bytes = 0;
    };
    static TarkhKvProbe probe_tarkh_kv_metadata(const std::string & tarkh_path) {
        TarkhKvProbe out;
        auto parse_cfg_obj = [&](const qc::tarkh::JsonValue & root) {
            const qc::tarkh::JsonValue * jtc = root.find("text_config");
            const qc::tarkh::JsonValue & tc = (jtc && jtc->is_object()) ? *jtc : root;
            auto get_i = [&](const char * k, int def) -> int {
                if (const auto * v = tc.find(k); v && v->is_int()) return static_cast<int>(v->ival);
                if (const auto * v = root.find(k); v && v->is_int()) return static_cast<int>(v->ival);
                return def;
            };
            out.n_layer   = get_i("num_hidden_layers", 28);
            out.n_full    = out.n_layer;
            const int nh  = get_i("num_attention_heads", 32);
            const int hsz = get_i("hidden_size", 2048);
            out.n_head_kv = get_i("num_key_value_heads", 2);
            out.head_dim  = get_i("head_dim", hsz / std::max(1, nh));
            out.model_max_ctx = std::clamp(get_i("max_position_embeddings", 524288), 4096, 524288);
        };
        bool got_cfg = false;
        const std::string dir = minicpm5_tarkh_detail::dir_of_path(tarkh_path);
        const std::string cfg_path = dir + "/config.json";
        if (minicpm5_tarkh_detail::file_exists(cfg_path)) {
            const std::string text = minicpm5_tarkh_detail::read_text_file(cfg_path);
            const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(text).parse();
            parse_cfg_obj(root);
            got_cfg = true;
        }
        try {
            qc::tarkh::TarkhFile hdr;
            hdr.open(tarkh_path, /*verify_hashes=*/false);
            if (hdr.has_embedded_file("config.json")) {
                const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(hdr.embedded_file("config.json")).parse();
                parse_cfg_obj(root);
                got_cfg = true;
            }
            if (!got_cfg) {
                const auto & jm = hdr.meta_json();
                if (jm.is_object()) {
                    if (const auto * jmod = jm.find("model"); jmod && jmod->is_object()) {
                        if (const auto * jc = jmod->find("config"); jc && jc->is_object()) {
                            parse_cfg_obj(*jc);
                        }
                    }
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
        return out;
    }

    const MiniCpm5Config & config() const { return cfg_; }
    const MiniCpm5Options & options() const { return opts_; }
    const Profile & profile() const { return prof_; }
    void reset_profile() { prof_ = Profile{}; cache_.reset_stats(); tarkh_hot_hits_ = 0; tarkh_cold_fallbacks_ = 0; }
    int64_t hot_head_hits() const { return tarkh_hot_hits_; }
    int64_t hot_head_fallbacks() const { return tarkh_cold_fallbacks_; }
    const MiniCpm5ExpertSlabCache::Stats & cache_stats() const { return cache_.stats(); }
    int dense_pinned_mib() const { return dense_pin_arena_.pinned_mib(); }
    int vk_locked_mib() const { return vk_slab_pool_.vk_locked_mib(); }
    int expert_cache_slots() const { return cache_.num_slots(); }
    int expert_cache_mib() const { return expert_cache_mib_actual_; }
    bool prefetch_predictor_loaded() const { return predictor_.loaded(); }
    bool embd_lazy_enabled() const { return embd_lazy_enabled_; }
    bool codec_active() const { return codec_active_; }
    int codec_kept() const { return static_cast<int>(codec_ids_.size()); }
    const std::vector<int> & codec_ids() const { return codec_ids_; }
    const TensorInfo * lm_head_tensor() const { return lm_head_; }
    const TensorInfo * tok_embd_tensor() const { return tok_embd_; }
    void read_tok_embd_pub(int32_t tok_id, float * dst) { read_tok_embd(tok_id, dst); }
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
            } else if (!W.exact_f32.empty()) {
                std::memcpy(dst, W.exact_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(E),
                            static_cast<size_t>(E) * sizeof(float));
            } else {
                std::memset(dst, 0, static_cast<size_t>(E) * sizeof(float));
            }
        } else {
            std::memset(dst, 0, static_cast<size_t>(E) * sizeof(float));
        }
    }

    int pos() const { return pos_; }
    void set_pos(int p) { pos_ = std::max(0, std::min(p, cfg_.max_ctx)); }
    // Pure causal KV truncation for partial prefix LCP reuse & O(1) speculative rollback (invalidates prev_fn_ prefetch hint cleanly).
    void truncate_pos(int p) {
        pos_ = std::max(0, std::min(p, cfg_.max_ctx));
        has_prev_fn_ = false;
        if (use_mflash_kv_) kv_mflash_.truncate(pos_);
    }
    void truncate_kv(int new_pos) {
        pos_ = std::max(0, std::min(new_pos, pos_));
        has_prev_fn_ = false;
        if (use_mflash_kv_) kv_mflash_.truncate(pos_);
    }
    using PrefillCancelFn = bool (*)(void *);
    using PrefillPaceFn = void (*)(void *, int64_t);
    void set_prefill_cancel(PrefillCancelFn fn, void * ctx) noexcept {
        prefill_cancel_fn_ = fn;
        prefill_cancel_ctx_ = ctx;
        prefill_cancelled_ = false;
    }
    void set_steer(const TarkhSteerRuntime * s) noexcept { steer_ = s; }
    const TarkhSteerRuntime * steer() const noexcept { return steer_; }
    void set_prefill_pace(PrefillPaceFn fn, void * ctx) noexcept {
        prefill_pace_fn_ = fn;
        prefill_pace_ctx_ = ctx;
    }
    bool prefill_cancelled() const noexcept { return prefill_cancelled_; }
    const std::vector<float> & logits() const { return logits_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<std::vector<float>> & chunk_hidden() const { return batch_hidden_; }

    // DSpark / DFlash target-layer input tap capture (exact res->t_layer_inp[il] = inpL)
    void set_dspark_taps(const std::vector<int> & target_layers) {
        tap_slot_.assign(static_cast<size_t>(cfg_.n_layer), -1);
        n_taps_ = static_cast<int>(target_layers.size());
        for (int k = 0; k < n_taps_; ++k) {
            const int il = target_layers[k];
            if (il >= 0 && il < cfg_.n_layer) tap_slot_[il] = k;
        }
        capture_taps_ = (n_taps_ > 0);
        last_tap_.assign(static_cast<size_t>(n_taps_) * cfg_.n_embd, 0.0f);
    }
    int df2_n_taps() const { return n_taps_; }
    const std::vector<float> & last_tap() const { return last_tap_; }
    const std::vector<float> & batch_taps() const { return batch_taps_; }
    const std::vector<float> & last_res_hc() const { return empty_vec_; }

    // Zero-cost O(1) speculative KV rollback & Tree Verification (MiniCPM5 has pure attention KV, zero recurrent state!)
    void begin_spec_verify(int /*n_draft*/) {
        spec_base_pos_ = pos_;
        spec_recording_ = true;
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
    }
    void commit_spec_verify(int n_committed) {
        if (spec_base_pos_ >= 0) {
            pos_ = std::max(0, std::min(spec_base_pos_ + n_committed, cfg_.max_ctx));
            spec_base_pos_ = -1;
            if (use_mflash_kv_) kv_mflash_.truncate(pos_);
        }
        spec_recording_ = false;
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
    }
    void restore_batch_step(int n_committed) { commit_spec_verify(n_committed); }

    // Unified batch verification entry point (used by PromptLookup / DFlash-2 / EAGLE-3)
    void eval_batch(const int32_t * tokens, int B, bool compute_all_logits = true) {
        if (!tokens || B <= 0) return;
        step_batch(tokens, B, compute_all_logits ? 0 : (B - 1));
    }
    void begin_spec_verify_tree(int B, const int * parents) {
        spec_base_pos_ = pos_;
        spec_recording_ = true;
        spec_tree_mode_ = true;
        spec_tree_B_ = std::max(0, std::min(B, 64));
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
        if (spec_base_pos_ < 0) {
            spec_recording_ = false;
            spec_tree_mode_ = false;
            spec_tree_B_ = 0;
            return;
        }
        const int n_keep = std::max(0, std::min(n_acc, spec_tree_B_ > 0 ? spec_tree_B_ : n_acc));
        if (spec_tree_mode_ && acc_nodes && n_keep > 0) {
            const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
            const int kv_nb = kv_dim / 32;
            const size_t row_bytes = static_cast<size_t>(kv_dim) * sizeof(uint16_t);
            for (int l = 0; l < cfg_.n_layer; ++l) {
                for (int k = 0; k < n_keep; ++k) {
                    const int src_slot = spec_base_pos_ + acc_nodes[k];
                    const int dst_slot = spec_base_pos_ + k;
                    if (src_slot != dst_slot) {
                        if (use_paged_kv_) {
                            const int n_hkv = cfg_.n_head_kv;
                            const size_t bph = kv_paged_.blocks_per_head();
                            kv_paged_.ensure_slot(l, dst_slot);
                            const int spg = src_slot >> PagedKvStore::kPageShift;
                            const int dpg = dst_slot >> PagedKvStore::kPageShift;
                            const bool sq4 = kv_paged_.is_page_q4(l, spg);
                            const bool dq4 = kv_paged_.is_page_q4(l, dpg);
                            for (int hk = 0; hk < n_hkv; ++hk) {
                                if (!sq4 && !dq4) {
                                    std::memcpy(kv_paged_.k_ptr(l, dst_slot, hk), kv_paged_.k_ptr(l, src_slot, hk), bph * sizeof(BlockQ8_0));
                                    std::memcpy(kv_paged_.v_ptr(l, dst_slot, hk), kv_paged_.v_ptr(l, src_slot, hk), bph * sizeof(BlockQ8_0));
                                } else if (sq4 && dq4) {
                                    std::memcpy(kv_paged_.k_ptr_q4(l, dst_slot, hk), kv_paged_.k_ptr_q4(l, src_slot, hk), bph * sizeof(BlockQ4_0));
                                    std::memcpy(kv_paged_.v_ptr_q4(l, dst_slot, hk), kv_paged_.v_ptr_q4(l, src_slot, hk), bph * sizeof(BlockQ4_0));
                                }
                            }
                        } else if (use_mflash_kv_) {
                            kv_mflash_.copy_slot(l, dst_slot, src_slot);
                        } else if (opts_.kv_k4v4) {
                            std::memcpy(k_q4_[l].data() + static_cast<size_t>(dst_slot) * kv_nb,
                                        k_q4_[l].data() + static_cast<size_t>(src_slot) * kv_nb,
                                        static_cast<size_t>(kv_nb) * sizeof(BlockQ4_0));
                            std::memcpy(v_q4_[l].data() + static_cast<size_t>(dst_slot) * kv_nb,
                                        v_q4_[l].data() + static_cast<size_t>(src_slot) * kv_nb,
                                        static_cast<size_t>(kv_nb) * sizeof(BlockQ4_0));
                        } else if (opts_.kv_k8v4) {
                            std::memcpy(k_q8_[l].data() + static_cast<size_t>(dst_slot) * kv_nb,
                                        k_q8_[l].data() + static_cast<size_t>(src_slot) * kv_nb,
                                        static_cast<size_t>(kv_nb) * sizeof(BlockQ8_0));
                            std::memcpy(v_q4_[l].data() + static_cast<size_t>(dst_slot) * kv_nb,
                                        v_q4_[l].data() + static_cast<size_t>(src_slot) * kv_nb,
                                        static_cast<size_t>(kv_nb) * sizeof(BlockQ4_0));
                        } else {
                            std::memcpy(k_cache_[l].data() + static_cast<size_t>(dst_slot) * kv_dim,
                                        k_cache_[l].data() + static_cast<size_t>(src_slot) * kv_dim, row_bytes);
                            std::memcpy(v_cache_[l].data() + static_cast<size_t>(dst_slot) * kv_dim,
                                        v_cache_[l].data() + static_cast<size_t>(src_slot) * kv_dim, row_bytes);
                        }
                        if (!k_binkv_.empty()) {
                            k_binkv_[l].copy_slot(dst_slot, src_slot);
                        }
                    }
                    if (!use_paged_kv_ && !use_mflash_kv_ && opts_.kv_sparse_k > 0 && (dst_slot & 15) == 15) {
                        update_k_idx_window(l, dst_slot);
                    }
                }
            }
        }
        pos_ = std::max(0, std::min(spec_base_pos_ + n_keep, cfg_.max_ctx));
        if (use_mflash_kv_) kv_mflash_.truncate(pos_);
        spec_base_pos_ = -1;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
    }

    // Public batched LM head (streams Q6_K output.weight ONCE across up to 4 tokens via i8mm SMMLA, or TARKH plain8!)
    void compute_lm_head_batch_pub(const float * const * h_ptrs, int B, float * const * out_ptrs) {
        pool_->adapt_for_batch(B);
        pool_->begin_active();
        if (tarkh_mode_) compute_lm_head_batch_tarkh(h_ptrs, B, out_ptrs);
        else            compute_lm_head_batch(h_ptrs, B, out_ptrs);
        pool_->end_active();
    }

    void reset_state() {
        if (quanta_pool_.active()) quanta_pool_.print_summary(/*force=*/false);
        if (use_mflash_kv_) {
            kv_mflash_.print_summary(/*force=*/false);
            kv_mflash_.reset(/*release_disk=*/true);
            mflash_decode_steps_ = 0;
        }
        pos_ = 0;
        has_prev_fn_ = false;
        spec_base_pos_ = -1;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
        vk_prefill_ran_ = false;
        std::fill(prev_fn_.begin(), prev_fn_.end(), 0.0f);
        if (use_paged_kv_) kv_paged_.reset(true);
    }

    bool save_slot(const std::string & path, const std::vector<int32_t> & tokens) const {
        if (use_paged_kv_ || use_mflash_kv_) {
            return save_kv_disk_file(path, tokens, 0ULL, nullptr);
        }
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const char magic[8] = {'Q','C','P','M','5','K','V', opts_.kv_k4v4 ? '3' : (opts_.kv_k8v4 ? '2' : '1')};
        const int32_t n_tok = static_cast<int32_t>(tokens.size());
        const int32_t p = pos_;
        const int32_t nl = cfg_.n_layer;
        const int32_t kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        f.write(magic, 8);
        f.write(reinterpret_cast<const char *>(&n_tok), 4);
        f.write(reinterpret_cast<const char *>(&p), 4);
        f.write(reinterpret_cast<const char *>(&nl), 4);
        f.write(reinterpret_cast<const char *>(&kv_dim), 4);
        if (n_tok > 0) f.write(reinterpret_cast<const char *>(tokens.data()), static_cast<std::streamsize>(n_tok) * 4);
        if (opts_.kv_k4v4) {
            const size_t kv_blks = static_cast<size_t>(p) * static_cast<size_t>(kv_dim / 32);
            for (int l = 0; l < nl; ++l) {
                f.write(reinterpret_cast<const char *>(k_q4_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ4_0)));
                f.write(reinterpret_cast<const char *>(v_q4_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ4_0)));
            }
        } else if (opts_.kv_k8v4) {
            const size_t kv_blks = static_cast<size_t>(p) * static_cast<size_t>(kv_dim / 32);
            for (int l = 0; l < nl; ++l) {
                f.write(reinterpret_cast<const char *>(k_q8_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ8_0)));
                f.write(reinterpret_cast<const char *>(v_q4_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ4_0)));
            }
        } else {
            const size_t kv_elems = static_cast<size_t>(p) * static_cast<size_t>(kv_dim);
            for (int l = 0; l < nl; ++l) {
                f.write(reinterpret_cast<const char *>(k_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
                f.write(reinterpret_cast<const char *>(v_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
            }
        }
        return static_cast<bool>(f);
    }

    bool restore_slot(const std::string & path, std::vector<int32_t> & tokens_out) {
        if (use_paged_kv_ || use_mflash_kv_) {
            return restore_kv_disk_file(path, tokens_out, 0ULL, nullptr, nullptr);
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        int32_t n_tok = 0, p = 0, nl = 0, kv_dim = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char *>(&n_tok), 4);
        f.read(reinterpret_cast<char *>(&p), 4);
        f.read(reinterpret_cast<char *>(&nl), 4);
        f.read(reinterpret_cast<char *>(&kv_dim), 4);
        const char * expect_magic = opts_.kv_k4v4 ? "QCPM5KV3" : (opts_.kv_k8v4 ? "QCPM5KV2" : "QCPM5KV1");
        if (!f || std::memcmp(magic, expect_magic, 8) != 0 ||
            nl != cfg_.n_layer || kv_dim != cfg_.n_head_kv * cfg_.head_dim ||
            p < 0 || p > cfg_.max_ctx || n_tok < 0 || n_tok > cfg_.max_ctx) {
            return false;
        }
        std::vector<int32_t> toks(static_cast<size_t>(n_tok));
        if (n_tok > 0) f.read(reinterpret_cast<char *>(toks.data()), static_cast<std::streamsize>(n_tok) * 4);
        ensure_kv_capacity(p);
        if (opts_.kv_k4v4) {
            const size_t kv_blks = static_cast<size_t>(p) * static_cast<size_t>(kv_dim / 32);
            for (int l = 0; l < nl; ++l) {
                f.read(reinterpret_cast<char *>(k_q4_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ4_0)));
                f.read(reinterpret_cast<char *>(v_q4_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ4_0)));
            }
        } else if (opts_.kv_k8v4) {
            const size_t kv_blks = static_cast<size_t>(p) * static_cast<size_t>(kv_dim / 32);
            for (int l = 0; l < nl; ++l) {
                f.read(reinterpret_cast<char *>(k_q8_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ8_0)));
                f.read(reinterpret_cast<char *>(v_q4_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ4_0)));
            }
        } else {
            const size_t kv_elems = static_cast<size_t>(p) * static_cast<size_t>(kv_dim);
            for (int l = 0; l < nl; ++l) {
                f.read(reinterpret_cast<char *>(k_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
                f.read(reinterpret_cast<char *>(v_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
            }
        }
        if (!f) return false;
        if (!k_binkv_.empty()) {
            const int HD = cfg_.head_dim;
            const int NKV = cfg_.n_head_kv;
            const int nb_d = HD / 32;
            const int kv_nb = NKV * nb_d;
            alignas(64) float tmp_k[256];
            for (int l = 0; l < nl; ++l) {
                for (int t = 0; t < p; ++t) {
                    for (int hk = 0; hk < NKV; ++hk) {
                        if (opts_.kv_k4v4) {
                            const BlockQ4_0 * kp = k_q4_[l].data() + static_cast<size_t>(t) * kv_nb + static_cast<size_t>(hk) * nb_d;
                            for (int b = 0; b < nb_d; ++b) {
                                const float d = fp16_to_fp32(kp[b].d);
                                for (int j = 0; j < 16; ++j) {
                                    tmp_k[b * 32 + j]      = static_cast<float>(static_cast<int>(kp[b].qs[j] & 0x0Fu) - 8) * d;
                                    tmp_k[b * 32 + j + 16] = static_cast<float>(static_cast<int>(kp[b].qs[j] >> 4) - 8) * d;
                                }
                            }
                        } else if (opts_.kv_k8v4) {
                            const BlockQ8_0 * kp = k_q8_[l].data() + static_cast<size_t>(t) * kv_nb + static_cast<size_t>(hk) * nb_d;
                            for (int b = 0; b < nb_d; ++b) {
                                const float d = fp16_to_fp32(kp[b].d);
                                for (int j = 0; j < 32; ++j) tmp_k[b * 32 + j] = static_cast<float>(kp[b].qs[j]) * d;
                            }
                        } else {
                            const uint16_t * kp = k_cache_[l].data() + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(hk) * HD;
                            for (int i = 0; i < HD; ++i) tmp_k[i] = fp16_to_fp32(kp[i]);
                        }
                        k_binkv_[l].encode_and_store(t, hk, tmp_k);
                    }
                }
            }
        } else if (opts_.kv_sparse_k > 0) {
            for (int l = 0; l < nl; ++l) {
                for (int t = 15; t < p; t += 16) update_k_idx_window(l, t);
            }
        }
        pos_ = p;
        has_prev_fn_ = false;
        tokens_out = std::move(toks);
        return true;
    }

    KvDiskHeader build_kv_disk_header(uint32_t n_tokens, uint64_t media_hash = 0, bool include_logits = true) const {
        KvDiskHeader h {};
        std::memcpy(h.magic, kKvDiskMagic, 8);
        h.version           = kKvDiskVersion;
        h.arch_id           = kKvDiskArchMiniCpm5;
        h.model_file_size   = model_file_size_;
        h.model_fingerprint = model_fingerprint_;
        h.media_hash        = media_hash;
        h.max_ctx           = static_cast<uint32_t>(cfg_.max_ctx);
        h.n_tokens          = n_tokens;
        h.rope_pos          = n_tokens;
        h.ple_hist_pos      = 0u;
        h.n_layer           = static_cast<uint32_t>(cfg_.n_layer);
        h.n_full            = static_cast<uint32_t>(cfg_.n_layer);
        h.n_head_kv         = static_cast<uint32_t>(cfg_.n_head_kv);
        h.head_dim          = static_cast<uint32_t>(cfg_.head_dim);
        h.n_vocab           = static_cast<uint32_t>(cfg_.n_vocab);
        h.ssm_elem_bytes    = 0u;
        h.kv_ram_hot_tokens = use_paged_kv_
            ? static_cast<uint32_t>(std::max(PagedKvStore::kPageSize, opts_.kv_ram_hot_tokens))
            : 0u;
        uint32_t fl = 0;
        if (use_paged_kv_) {
            fl |= kKvFlagPaged;
            if (opts_.kv_cold_q4) fl |= kKvFlagColdQ4;
        } else if (use_mflash_kv_) {
            if (kv_mflash_.k8v4()) fl |= kKvFlagK8V4;
            if (kv_mflash_.k4v4()) fl |= kKvFlagK4V4;
        } else if (opts_.kv_k4v4 && (cfg_.head_dim % 32 == 0)) {
            fl |= kKvFlagK8V4 | kKvFlagK4V4;
        } else if (opts_.kv_k8v4 && (cfg_.head_dim % 32 == 0)) {
            fl |= kKvFlagK8V4;
        } else {
            fl |= kKvFlagFp16;
        }
        if (opts_.kv_binkv) fl |= kKvFlagBinKv;
        if (opts_.kv_binkv_q4) fl |= kKvFlagBinKvQ4;
        if (include_logits && static_cast<int>(logits_.size()) == cfg_.n_vocab) fl |= kKvFlagLogits;
        h.flags = fl;
        return h;
    }

    bool save_kv_disk_file(const std::string & final_path, const std::vector<int32_t> & tokens,
                           uint64_t media_hash = 0, uint64_t * out_bytes = nullptr) const {
        if (out_bytes) *out_bytes = 0;
        if (final_path.empty() || pos_ <= 0 || static_cast<int>(tokens.size()) != pos_ || spec_recording_) {
            return false;
        }
        const std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid());
        struct FileCloser {
            FILE * fp = nullptr;
            ~FileCloser() { if (fp) std::fclose(fp); }
            int close() {
                if (!fp) return 0;
                FILE * f = fp;
                fp = nullptr;
                return std::fclose(f);
            }
        } fc{std::fopen(tmp_path.c_str(), "wb")};
        FILE * fp = fc.fp;
        if (!fp) return false;
        std::vector<char> io_buf(kKvDiskIoBufBytes);
        std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

        KvDiskHeader hdr = build_kv_disk_header(static_cast<uint32_t>(pos_), media_hash, true);
        hdr.tokens_hash = kv_disk_hash_tokens(tokens.data(), tokens.size());

        auto wr = [&](const void * ptr, size_t elem_sz, size_t cnt) -> bool {
            return cnt == 0 || std::fwrite(ptr, elem_sz, cnt, fp) == cnt;
        };

        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        bool ok = wr(&hdr, sizeof(hdr), 1) && wr(tokens.data(), sizeof(int32_t), tokens.size());
        if (ok) {
            if (use_paged_kv_) {
                ok = kv_paged_.save_active(fp, pos_);
            } else if (use_mflash_kv_) {
                ok = kv_mflash_.save_active_token_major(fp, pos_);
            } else if (hdr.flags & kKvFlagK4V4) {
                const size_t kv_blks = static_cast<size_t>(pos_) * static_cast<size_t>(kv_dim / 32);
                for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                    ok = wr(k_q4_[static_cast<size_t>(l)].data(), sizeof(BlockQ4_0), kv_blks) &&
                         wr(v_q4_[static_cast<size_t>(l)].data(), sizeof(BlockQ4_0), kv_blks);
                }
            } else if (hdr.flags & kKvFlagK8V4) {
                const size_t kv_blks = static_cast<size_t>(pos_) * static_cast<size_t>(kv_dim / 32);
                for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                    ok = wr(k_q8_[static_cast<size_t>(l)].data(), sizeof(BlockQ8_0), kv_blks) &&
                         wr(v_q4_[static_cast<size_t>(l)].data(), sizeof(BlockQ4_0), kv_blks);
                }
            } else {
                const size_t kv_elems = static_cast<size_t>(pos_) * static_cast<size_t>(kv_dim);
                for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                    ok = wr(k_cache_[static_cast<size_t>(l)].data(), sizeof(uint16_t), kv_elems) &&
                         wr(v_cache_[static_cast<size_t>(l)].data(), sizeof(uint16_t), kv_elems);
                }
            }
        }
        if (ok && !k_binkv_.empty()) {
            for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                const auto & bk = k_binkv_[static_cast<size_t>(l)];
                for (int hk = 0; ok && hk < bk.n_kv; ++hk) {
                    ok = wr(bk.bits[static_cast<size_t>(hk)].data(), sizeof(uint64_t),
                            static_cast<size_t>(pos_) * static_cast<size_t>(bk.n_words)) &&
                         wr(bk.meta[static_cast<size_t>(hk)].data(), sizeof(BinKvMeta),
                            static_cast<size_t>(pos_));
                }
            }
        }
        if (ok && (hdr.flags & kKvFlagLogits)) {
            const uint32_t lh_len = static_cast<uint32_t>(last_hidden_.size());
            ok = wr(logits_.data(), sizeof(float), static_cast<size_t>(cfg_.n_vocab)) &&
                 wr(&lh_len, sizeof(lh_len), 1) && wr(last_hidden_.data(), sizeof(float), lh_len);
        }
        if (ok) ok = (std::fflush(fp) == 0 && std::ferror(fp) == 0);
        const long long end_off = ok ? static_cast<long long>(::ftello(fp)) : 0LL;
        if (fc.close() != 0) ok = false;
        if (!ok || qc::qc_rename_replace(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return false;
        }
        if (out_bytes && end_off > 0) *out_bytes = static_cast<uint64_t>(end_off);
        return true;
    }

    bool restore_kv_disk_file(const std::string & path, std::vector<int32_t> & out_tokens,
                              uint64_t expected_media_hash = 0, bool * out_exact_logits = nullptr,
                              uint64_t * out_file_bytes = nullptr) {
        if (out_exact_logits) *out_exact_logits = false;
        if (out_file_bytes) *out_file_bytes = 0;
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
        std::vector<char> io_buf(kKvDiskIoBufBytes);
        std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());
        kv_disk_advise_sequential(fp);

        struct stat st {};
        if (::fstat(::fileno(fp), &st) == 0 && st.st_size > 0 && out_file_bytes) {
            *out_file_bytes = static_cast<uint64_t>(st.st_size);
        }

        auto rd = [&](void * ptr, size_t elem_sz, size_t cnt) -> bool {
            return cnt == 0 || std::fread(ptr, elem_sz, cnt, fp) == cnt;
        };

        KvDiskHeader hdr {};
        if (!rd(&hdr, sizeof(hdr), 1)) return false;

        const KvDiskHeader expect = build_kv_disk_header(0, expected_media_hash, false);
        const uint32_t cfg_mask =
            kKvFlagK8V4 | kKvFlagK4V4 | kKvFlagBinKv | kKvFlagBinKvQ4 | kKvFlagPaged |
            kKvFlagColdQ4 | kKvFlagQsa | kKvFlagPle | kKvFlagFp16;
        if (std::memcmp(hdr.magic, kKvDiskMagic, 8) != 0 ||
            hdr.version != kKvDiskVersion ||
            hdr.arch_id != expect.arch_id ||
            hdr.model_file_size != expect.model_file_size ||
            hdr.model_fingerprint != expect.model_fingerprint ||
            hdr.media_hash != expect.media_hash ||
            hdr.n_layer != expect.n_layer ||
            hdr.n_full != expect.n_full ||
            hdr.n_head_kv != expect.n_head_kv ||
            hdr.head_dim != expect.head_dim ||
            hdr.n_vocab != expect.n_vocab ||
            hdr.ssm_elem_bytes != expect.ssm_elem_bytes ||
            (hdr.flags & cfg_mask) != (expect.flags & cfg_mask) ||
            hdr.n_tokens == 0 ||
            static_cast<int>(hdr.n_tokens) > cfg_.max_ctx) {
            return false;
        }
        if ((hdr.flags & kKvFlagPaged) && (hdr.flags & kKvFlagColdQ4) &&
            hdr.kv_ram_hot_tokens != expect.kv_ram_hot_tokens) {
            return false;
        }

        std::vector<int32_t> toks(static_cast<size_t>(hdr.n_tokens));
        if (!rd(toks.data(), sizeof(int32_t), toks.size()) ||
            kv_disk_hash_tokens(toks.data(), toks.size()) != hdr.tokens_hash) {
            return false;
        }

        const int n_tok = static_cast<int>(hdr.n_tokens);
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        ensure_kv_capacity(n_tok);
        bool ok = true;
        if (use_paged_kv_) {
            ok = kv_paged_.restore_active(fp, n_tok);
        } else if (use_mflash_kv_) {
            ok = kv_mflash_.restore_active_token_major(fp, n_tok);
        } else if (hdr.flags & kKvFlagK4V4) {
            const size_t kv_blks = static_cast<size_t>(n_tok) * static_cast<size_t>(kv_dim / 32);
            for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                ok = rd(k_q4_[static_cast<size_t>(l)].data(), sizeof(BlockQ4_0), kv_blks) &&
                     rd(v_q4_[static_cast<size_t>(l)].data(), sizeof(BlockQ4_0), kv_blks);
            }
        } else if (hdr.flags & kKvFlagK8V4) {
            const size_t kv_blks = static_cast<size_t>(n_tok) * static_cast<size_t>(kv_dim / 32);
            for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                ok = rd(k_q8_[static_cast<size_t>(l)].data(), sizeof(BlockQ8_0), kv_blks) &&
                     rd(v_q4_[static_cast<size_t>(l)].data(), sizeof(BlockQ4_0), kv_blks);
            }
        } else {
            const size_t kv_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(kv_dim);
            for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                ok = rd(k_cache_[static_cast<size_t>(l)].data(), sizeof(uint16_t), kv_elems) &&
                     rd(v_cache_[static_cast<size_t>(l)].data(), sizeof(uint16_t), kv_elems);
            }
        }
        if (ok && !k_binkv_.empty()) {
            for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                auto & bk = k_binkv_[static_cast<size_t>(l)];
                for (int hk = 0; ok && hk < bk.n_kv; ++hk) {
                    ok = rd(bk.bits[static_cast<size_t>(hk)].data(), sizeof(uint64_t),
                            static_cast<size_t>(n_tok) * static_cast<size_t>(bk.n_words)) &&
                         rd(bk.meta[static_cast<size_t>(hk)].data(), sizeof(BinKvMeta),
                            static_cast<size_t>(n_tok));
                }
            }
        }
        bool got_logits = false;
        if (ok && (hdr.flags & kKvFlagLogits)) {
            uint32_t lh_len = 0;
            ok = rd(logits_.data(), sizeof(float), static_cast<size_t>(cfg_.n_vocab)) &&
                 rd(&lh_len, sizeof(lh_len), 1) && lh_len == last_hidden_.size() &&
                 rd(last_hidden_.data(), sizeof(float), lh_len);
            if (ok) got_logits = true;
        }
        fc.close();
        if (!ok) {
            reset_state();
            return false;
        }
        if (k_binkv_.empty() && !use_paged_kv_ && !use_mflash_kv_ && opts_.kv_sparse_k > 0 && !k_quest_.empty()) {
            for (int l = 0; l < cfg_.n_layer; ++l) {
                for (int t = 15; t < n_tok; t += 16) update_k_idx_window(l, t);
            }
        }
        pos_ = n_tok;
        has_prev_fn_ = false;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        out_tokens = std::move(toks);
        if (out_exact_logits) *out_exact_logits = got_logits;
        return true;
    }

    KvDiskSaveResult save_kv_disk_cache(const std::string & dir, const std::vector<int32_t> & tokens,
                                        uint64_t media_hash = 0) const {
        KvDiskSaveResult res;
        if (dir.empty() || pos_ <= 0 || static_cast<int>(tokens.size()) != pos_ ||
            model_fingerprint_ == 0 || spec_recording_) {
            return res;
        }
        if (!kv_disk_mkdir_p(dir)) return res;
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t th = kv_disk_hash_tokens(tokens.data(), tokens.size());
        const std::string final_path = kv_disk_make_path(dir, kKvDiskArchMiniCpm5, model_fingerprint_,
                                                         static_cast<uint32_t>(pos_), th);
        uint64_t fbytes = 0;
        if (!save_kv_disk_file(final_path, tokens, media_hash, &fbytes)) return res;
        kv_disk_prune_lru(dir, kKvDiskDefaultMaxFiles, kKvDiskDefaultMaxBytes, final_path);
        res.ok = true;
        res.saved_tokens = tokens.size();
        res.file_bytes = fbytes;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res.path = final_path;
        return res;
    }

    KvDiskRestoreResult restore_kv_disk_cache(const std::string & dir,
                                              const std::vector<int32_t> & prompt_ids,
                                              size_t min_tokens,
                                              size_t min_beat_ram,
                                              std::vector<int32_t> & out_cached_tokens,
                                              uint64_t media_hash = 0) {
        KvDiskRestoreResult res;
        if (dir.empty() || model_fingerprint_ == 0 || prompt_ids.size() < min_tokens) return res;
        const KvDiskHeader expect = build_kv_disk_header(0, media_hash, false);
        KvDiskCandidate cand;
        if (!kv_disk_find_best_candidate(dir, expect, static_cast<uint32_t>(cfg_.max_ctx),
                                         prompt_ids, min_tokens, min_beat_ram,
                                         /*require_full_checkpoint_match=*/false, cand)) {
            return res;
        }
        const auto t0 = std::chrono::steady_clock::now();
        struct FileCloser {
            FILE * fp = nullptr;
            ~FileCloser() { if (fp) std::fclose(fp); }
            void close() {
                if (fp) {
                    std::fclose(fp);
                    fp = nullptr;
                }
            }
        } fc{std::fopen(cand.path.c_str(), "rb")};
        FILE * fp = fc.fp;
        if (!fp) return res;
        std::vector<char> io_buf(kKvDiskIoBufBytes);
        std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());
        kv_disk_advise_sequential(fp);

        auto rd = [&](void * ptr, size_t elem_sz, size_t cnt) -> bool {
            return cnt == 0 || std::fread(ptr, elem_sz, cnt, fp) == cnt;
        };
        auto skip_bytes = [&](size_t nb) -> bool {
            return nb == 0 || ::fseeko(fp, static_cast<off_t>(nb), SEEK_CUR) == 0;
        };

        KvDiskHeader hdr {};
        bool ok = rd(&hdr, sizeof(hdr), 1) && skip_bytes(static_cast<size_t>(hdr.n_tokens) * sizeof(int32_t));
        const int saved_n = static_cast<int>(hdr.n_tokens);
        const int keep_n = static_cast<int>(cand.matched_tokens);
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;

        if (ok) {
            ensure_kv_capacity(keep_n);
            if (use_paged_kv_) {
                ok = kv_paged_.restore_active(fp, saved_n);
            } else if (use_mflash_kv_) {
                ok = kv_mflash_.restore_active_token_major(fp, saved_n, keep_n);
            } else if (hdr.flags & kKvFlagK4V4) {
                const size_t blk_per_tok = static_cast<size_t>(kv_dim / 32);
                const size_t keep_blks = static_cast<size_t>(keep_n) * blk_per_tok;
                const size_t skip_blks = static_cast<size_t>(saved_n - keep_n) * blk_per_tok;
                for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                    ok = rd(k_q4_[static_cast<size_t>(l)].data(), sizeof(BlockQ4_0), keep_blks) &&
                         skip_bytes(skip_blks * sizeof(BlockQ4_0)) &&
                         rd(v_q4_[static_cast<size_t>(l)].data(), sizeof(BlockQ4_0), keep_blks) &&
                         skip_bytes(skip_blks * sizeof(BlockQ4_0));
                }
            } else if (hdr.flags & kKvFlagK8V4) {
                const size_t blk_per_tok = static_cast<size_t>(kv_dim / 32);
                const size_t keep_blks = static_cast<size_t>(keep_n) * blk_per_tok;
                const size_t skip_blks = static_cast<size_t>(saved_n - keep_n) * blk_per_tok;
                for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                    ok = rd(k_q8_[static_cast<size_t>(l)].data(), sizeof(BlockQ8_0), keep_blks) &&
                         skip_bytes(skip_blks * sizeof(BlockQ8_0)) &&
                         rd(v_q4_[static_cast<size_t>(l)].data(), sizeof(BlockQ4_0), keep_blks) &&
                         skip_bytes(skip_blks * sizeof(BlockQ4_0));
                }
            } else {
                const size_t keep_elems = static_cast<size_t>(keep_n) * static_cast<size_t>(kv_dim);
                const size_t skip_elems = static_cast<size_t>(saved_n - keep_n) * static_cast<size_t>(kv_dim);
                for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                    ok = rd(k_cache_[static_cast<size_t>(l)].data(), sizeof(uint16_t), keep_elems) &&
                         skip_bytes(skip_elems * sizeof(uint16_t)) &&
                         rd(v_cache_[static_cast<size_t>(l)].data(), sizeof(uint16_t), keep_elems) &&
                         skip_bytes(skip_elems * sizeof(uint16_t));
                }
            }
        }
        if (ok && !k_binkv_.empty()) {
            for (int l = 0; ok && l < cfg_.n_layer; ++l) {
                auto & bk = k_binkv_[static_cast<size_t>(l)];
                const size_t keep_w = static_cast<size_t>(keep_n) * static_cast<size_t>(bk.n_words);
                const size_t skip_w = static_cast<size_t>(saved_n - keep_n) * static_cast<size_t>(bk.n_words);
                for (int hk = 0; ok && hk < bk.n_kv; ++hk) {
                    ok = rd(bk.bits[static_cast<size_t>(hk)].data(), sizeof(uint64_t), keep_w) &&
                         skip_bytes(skip_w * sizeof(uint64_t)) &&
                         rd(bk.meta[static_cast<size_t>(hk)].data(), sizeof(BinKvMeta), static_cast<size_t>(keep_n)) &&
                         skip_bytes(static_cast<size_t>(saved_n - keep_n) * sizeof(BinKvMeta));
                }
            }
        }
        bool got_logits = false;
        if (ok && keep_n == saved_n && (hdr.flags & kKvFlagLogits)) {
            uint32_t lh_len = 0;
            ok = rd(logits_.data(), sizeof(float), static_cast<size_t>(cfg_.n_vocab)) &&
                 rd(&lh_len, sizeof(lh_len), 1) && lh_len == last_hidden_.size() &&
                 rd(last_hidden_.data(), sizeof(float), lh_len);
            if (ok) got_logits = true;
        }
        fc.close();
        if (!ok) {
            reset_state();
            return res;
        }
        if (k_binkv_.empty() && !use_paged_kv_ && !use_mflash_kv_ && opts_.kv_sparse_k > 0 && !k_quest_.empty()) {
            for (int l = 0; l < cfg_.n_layer; ++l) {
                for (int t = 15; t < keep_n; t += 16) update_k_idx_window(l, t);
            }
        }
        pos_ = keep_n;
        has_prev_fn_ = false;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        cand.saved_tokens.resize(static_cast<size_t>(keep_n));
        out_cached_tokens = std::move(cand.saved_tokens);
        kv_disk_touch(cand.path);

        res.ok = true;
        res.restored_tokens = static_cast<size_t>(keep_n);
        res.exact_logits_restored = got_logits && (static_cast<size_t>(keep_n) == prompt_ids.size());
        res.file_bytes = cand.file_bytes;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res.path = cand.path;
        std::fprintf(stderr, "[kv-disk] restored %zu tokens in %.1f ms (%.1f MiB)\n",
                     res.restored_tokens, res.elapsed_ms, static_cast<double>(res.file_bytes) / 1048576.0);
        std::fflush(stderr);
        return res;
    }

    static int32_t argmax_vec(const std::vector<float> & v) {
        int32_t best = 0;
        float bv = v.empty() ? -1e30f : v[0];
        for (size_t i = 1; i < v.size(); ++i) {
            if (v[i] > bv) { bv = v[i]; best = static_cast<int32_t>(i); }
        }
        return best;
    }
    int32_t argmax_logit() const { return argmax_vec(logits_); }

    void configure_codec(const BpeTokenizer & tok) {
        codec_mask_ = BpeTokenizer::parse_codec_mask(opts_.codec_spec);
        if (codec_mask_ == BpeTokenizer::kScriptFull || !lm_head_) {
            codec_active_ = false;
            codec_ids_.clear();
            codec_keep_mask_.clear();
            codec_4r_groups_.clear();
            return;
        }
        codec_ids_.clear();
        const int V = std::min(cfg_.vocab_size, tok.vocab_size());
        codec_ids_.reserve(static_cast<size_t>(V));
        codec_keep_mask_.assign(static_cast<size_t>(cfg_.vocab_size), 0u);
        for (int i = 0; i < V; ++i) {
            if (tok.is_special_id(i) || BpeTokenizer::is_script_codec_piece(tok.decode_piece(i), codec_mask_)) {
                codec_ids_.push_back(i);
                codec_keep_mask_[static_cast<size_t>(i)] = 1u;
            }
        }
        if (static_cast<int>(codec_ids_.size()) >= V - 64) {
            codec_active_ = false;
            codec_ids_.clear();
            codec_keep_mask_.clear();
            codec_4r_groups_.clear();
            return;
        }
        codec_4r_groups_.clear();
        codec_hot_groups_.clear();
        codec_cold_groups_.clear();
        codec_4r_groups_.reserve(static_cast<size_t>(V / 4 + 1));
        const int hot_n = std::min(cfg_.vocab_size, 32768);
        const int sp_start = std::max(hot_n, cfg_.vocab_size - 1024);
        for (int r4 = 0; r4 < cfg_.vocab_size; r4 += 4) {
            const int r1 = std::min(cfg_.vocab_size, r4 + 4);
            bool any = false;
            for (int r = r4; r < r1; ++r) {
                if (codec_keep_mask_[static_cast<size_t>(r)]) { any = true; break; }
            }
            if (any) {
                codec_4r_groups_.push_back(r4);
                if (r4 < hot_n || r4 >= sp_start) codec_hot_groups_.push_back(r4);
                else codec_cold_groups_.push_back(r4);
            }
        }
        codec_active_ = true;
    }

    // ========================================================================
    // Single-Token Ultra-Low-Latency Decode Step
    // ========================================================================
    void step(int32_t token_id, bool compute_logits = true) {
        using Clock = std::chrono::steady_clock;
        if (pos_ >= cfg_.max_ctx) {
            throw std::runtime_error("MiniCpm5Engine: context length exceeded max_ctx");
        }
        ensure_kv_capacity(pos_ + 1);
        const int H = cfg_.n_embd;
        pool_->adapt_for_batch(1);
        pool_->begin_active();

        // 1. Token embedding (lazy pread + 4 MiB cache in GGUF; zero-copy mmap TarkhTable in TARKH)
        read_tok_embd(token_id, x_.data());
        // Precompute RoPE cos/sin ONCE per token (saves 60,864 redundant sin/cos calls across 28 layers x 34 heads!)
        precompute_rope_cs(pos_, rope_cos_.data(), rope_sin_.data());

        // 2. 28 Layers (Layer 0 Dense + Layers 1..27 MoE 160E top-16 + Shared Expert)
        if (capture_taps_) {
            last_tap_.resize(static_cast<size_t>(n_taps_) * H);
            batch_taps_.resize(static_cast<size_t>(n_taps_) * H);
        }
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & ly = layers_[l];
            if (capture_taps_ && tap_slot_[l] >= 0) {
                const size_t off = static_cast<size_t>(tap_slot_[l]) * H;
                std::memcpy(last_tap_.data() + off, x_.data(), static_cast<size_t>(H) * sizeof(float));
                std::memcpy(batch_taps_.data() + off, x_.data(), static_cast<size_t>(H) * sizeof(float));
            }

            // --- Gated GQA Attention ---
            auto t0 = Clock::now();
            const float * attn_nw = tarkh_mode_ ? ly.f_attn_norm.data() : reinterpret_cast<const float *>(ly.attn_norm->data);
            rms_norm_neon(x_.data(), attn_nw, xn_.data(), H, cfg_.rms_eps);
            if (tarkh_mode_) run_attn_step_tarkh(l, ly, xn_.data(), attn_out_.data());
            else            run_attn_step(l, ly, xn_.data(), attn_out_.data());
            add_inplace_neon(x_.data(), attn_out_.data(), H);
            prof_.attn_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

            // --- Pre-FFN RMSNorm ---
            const float * ffn_nw = tarkh_mode_ ? ly.f_ffn_norm.data() : reinterpret_cast<const float *>(ly.ffn_norm->data);
            rms_norm_neon(x_.data(), ffn_nw, xn_.data(), H, cfg_.rms_eps);

            // Save ffn_norm for next token's _prev predictor term
            if (predictor_.loaded()) {
                std::memcpy(prev_fn_next_.data() + static_cast<size_t>(l) * H, xn_.data(), static_cast<size_t>(H) * sizeof(float));
            }

            const int pf_h = std::max(1, std::min(2, opts_.prefetch_horizon));
            const int next_pf_l = (!tarkh_mode_ && cache_.enabled() && l + pf_h < cfg_.n_layer && l + pf_h >= cfg_.n_dense_lead) ? (l + pf_h) : -1;

            // --- FFN (Dense on L0, MoE on L1..27) ---
            auto t1 = Clock::now();
            if (tarkh_mode_) {
                if (!ly.f_is_moe) {
                    run_dense_ffn_step_tarkh(ly, xn_.data(), ffn_out_.data());
                    prof_.dense_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
                } else {
                    run_moe_step_tarkh(l, ly, xn_.data(), ffn_out_.data());
                    prof_.moe_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
                }
            } else if (l < cfg_.n_dense_lead) {
                if (cache_.enabled() && pf_h == 2 && l + 1 < cfg_.n_layer && l + 1 >= cfg_.n_dense_lead) {
                    auto tp0 = Clock::now();
                    launch_next_layer_prefetch_st(l + 1, xn_.data(), /*force_les=*/true);
                    prof_.pred_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                }
                if (next_pf_l >= 0) {
                    auto tp0 = Clock::now();
                    launch_next_layer_prefetch_st(next_pf_l, xn_.data());
                    prof_.pred_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                }
                run_dense_ffn_step(ly, xn_.data(), ffn_out_.data());
                prof_.dense_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
            } else {
                run_moe_step(l, ly, xn_.data(), ffn_out_.data(), next_pf_l);
                prof_.moe_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
            }
            add_inplace_neon(x_.data(), ffn_out_.data(), H);
            if (steer_ && steer_->active()) {
                steer_->apply_layer_inplace(l, x_.data(), H);
            }
        }

        if (predictor_.loaded()) {
            prev_fn_.swap(prev_fn_next_);
            has_prev_fn_ = true;
        }

        // 3. Final Output Norm + LM Head
        auto th0 = Clock::now();
        const float * out_nw = tarkh_mode_ ? tarkh_out_norm_.data() : reinterpret_cast<const float *>(out_norm_->data);
        rms_norm_neon(x_.data(), out_nw, last_hidden_.data(), H, cfg_.rms_eps);
        if (compute_logits) {
            if (tarkh_mode_) compute_lm_head_tarkh(last_hidden_.data(), logits_.data());
            else            compute_lm_head(last_hidden_.data(), logits_.data());
        }
        prof_.head_ms += std::chrono::duration<double, std::milli>(Clock::now() - th0).count();
        prof_.tokens += 1;
        pos_ += 1;
        pool_->end_active();
        if (use_mflash_kv_ && ((++mflash_decode_steps_ & 127) == 0)) {
            kv_mflash_.print_summary(/*force=*/false);
        }
    }

    // ========================================================================
    // Batched Prefill (Token-Sorted Grouped MoE + TARKH matmul_batch_q8 / i8mm SMMLA!)
    // ========================================================================
    void step_batch(const int32_t * tokens, int n_tokens, int logits_from = -1) {
        if (n_tokens <= 0) return;
        if (logits_from < 0) logits_from = n_tokens - 1;
        if (n_tokens == 1) {
            step(tokens[0], logits_from == 0);
            batch_hidden_.resize(1);
            batch_hidden_[0] = last_hidden_;
            if (logits_from == 0) {
                batch_logits_.resize(1);
                batch_logits_[0] = logits_;
            } else {
                batch_logits_.clear();
            }
            return;
        }
        if (pos_ + n_tokens > cfg_.max_ctx) {
            throw std::runtime_error("MiniCpm5Engine::step_batch: exceeds max_ctx");
        }
        ensure_kv_capacity(pos_ + n_tokens);
        // v2.0.3: B=512 MoE prefill chunking (env TARKH_PREFILL_CHUNK [64, 1024], or auto 512 when RAM >= 2000 MiB)
        // doubles tokens/expert & halves MoE weight scans while bounding activation scratch cleanly!
        int max_prefill_chunk = 256;
        const int env_prefill_ch = qc::read_tarkh_prefill_chunk_env(64, 1024);
        if (env_prefill_ch > 0) {
            max_prefill_chunk = env_prefill_ch;
        } else {
            const int64_t avail_mib = read_linux_mem_avail_mib();
            if (avail_mib > 0 && avail_mib < 1400) {
                max_prefill_chunk = 128;
            } else if (tarkh_mode_ && (avail_mib <= 0 || avail_mib >= 2000)) {
                max_prefill_chunk = 512;
            } else {
                max_prefill_chunk = 256;
            }
        }
        if (!spec_tree_mode_ && n_tokens > max_prefill_chunk) {
            std::vector<float> all_taps;
            std::vector<std::vector<float>> all_hidden;
            std::vector<std::vector<float>> all_logits;
            if (capture_taps_) {
                all_taps.reserve(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_taps_) * static_cast<size_t>(cfg_.n_embd));
            }
            all_hidden.reserve(static_cast<size_t>(n_tokens));
            if (logits_from < n_tokens) {
                all_logits.reserve(static_cast<size_t>(n_tokens - logits_from));
            }
            for (int off = 0; off < n_tokens; off += max_prefill_chunk) {
                const auto pace_t0 = prefill_pace_fn_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (prefill_cancel_fn_ && prefill_cancel_fn_(prefill_cancel_ctx_)) {
                    prefill_cancelled_ = true;
                    break;
                }
                const int ch = std::min(max_prefill_chunk, n_tokens - off);
                const int sub_lf = std::max(0, std::min(ch, logits_from - off));
                step_batch(tokens + off, ch, sub_lf);
                if (prefill_cancelled_) break;
                if (capture_taps_) {
                    all_taps.insert(all_taps.end(), batch_taps_.begin(), batch_taps_.end());
                }
                for (auto & h_vec : batch_hidden_) all_hidden.push_back(std::move(h_vec));
                for (auto & l_vec : batch_logits_) all_logits.push_back(std::move(l_vec));
                if (prefill_pace_fn_ && (off + ch < n_tokens)) {
                    const int64_t chunk_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - pace_t0).count();
                    prefill_pace_fn_(prefill_pace_ctx_, chunk_us);
                }
            }
            if (prefill_cancelled_) return;
            if (capture_taps_) batch_taps_.swap(all_taps);
            batch_hidden_.swap(all_hidden);
            batch_logits_.swap(all_logits);
            return;
        }
        const int H = cfg_.n_embd;
        const int B = n_tokens;
        ensure_batch_buffers(B);
        const bool is_prefill_chunk = (!spec_tree_mode_ && !spec_recording_ && B >= 32);
        const bool is_last_prefill_chunk = is_prefill_chunk && (logits_from < B);
        if (is_prefill_chunk) {
            vk_prefill_ran_ = true;
            if (quanta_pool_.active()) {
                // Quanta Pool owns routed experts in RssAnon + zero-pollution ::pread(); skip obsolete mmap drop-cold.
                prefill_drop_cold_explicit_ = false;
                prefill_drop_cold_auto_allow_ = false;
                prefill_drop_cold_active_ = false;
                prefill_drop_cold_auto_ = false;
                prefill_drop_cold_mid_ = false;
                prefill_drop_exps_ = 0;
                prefill_drop_bytes_ = 0;
            } else {
                const int env_dc = qc::read_tarkh_prefill_drop_cold_env();
                int64_t mem_tot_mib = 0, mem_avail_mib = 0;
                qc::read_host_meminfo_mib(mem_tot_mib, mem_avail_mib);
                prefill_mem_avail_mib_ = mem_avail_mib;
                const double avail_bytes = (mem_avail_mib > 0) ? (static_cast<double>(mem_avail_mib) * 1048576.0) : 0.0;
                const bool auto_elig = tarkh_mode_ && (avail_bytes > 0.0) &&
                    (static_cast<double>(tarkh_file_bytes_) > 0.85 * avail_bytes);
                const bool low_ram_drop = (mem_avail_mib > 0) &&
                    ((mem_avail_mib < 1800) || (B >= 256 && mem_avail_mib < 2400));
                if (env_dc == 0) {
                    prefill_drop_cold_explicit_ = false;
                    prefill_drop_cold_auto_allow_ = false;
                    prefill_drop_cold_active_ = false;
                    prefill_drop_cold_auto_ = false;
                } else if (env_dc > 0 || opts_.prefill_drop_cold) {
                    prefill_drop_cold_explicit_ = true;
                    prefill_drop_cold_auto_allow_ = false;
                    prefill_drop_cold_active_ = true;
                    prefill_drop_cold_auto_ = false;
                } else {
                    prefill_drop_cold_explicit_ = false;
                    prefill_drop_cold_auto_allow_ = auto_elig;
                    prefill_drop_cold_active_ = auto_elig && low_ram_drop;
                    prefill_drop_cold_auto_ = auto_elig;
                }
                prefill_drop_cold_mid_ = prefill_drop_cold_explicit_
                    ? (mem_avail_mib > 0 && mem_avail_mib < 1200)
                    : (prefill_drop_cold_auto_allow_ && mem_avail_mib > 0 && mem_avail_mib < 1800);
                prefill_drop_exps_ = 0;
                prefill_drop_bytes_ = 0;
            }
        }
        pool_->adapt_for_batch(B);
        pool_->begin_active();

        // 1. Embeddings for all B tokens
        for (int t = 0; t < B; ++t) {
            read_tok_embd(tokens[t], bx_.data() + static_cast<size_t>(t) * H);
        }

        // 2. 28 Layers
        using PClk = std::chrono::steady_clock;
        const bool do_prof = opts_.profile && tarkh_mode_;
        if (do_prof) prof_.tokens += 1;
        if (capture_taps_) {
            batch_taps_.resize(static_cast<size_t>(B) * static_cast<size_t>(n_taps_) * H);
        }
        for (int l = 0; l < cfg_.n_layer; ++l) {
            if (is_prefill_chunk && prefill_cancel_fn_ && prefill_cancel_fn_(prefill_cancel_ctx_)) {
                prefill_cancelled_ = true;
                pool_->end_active();
                if (use_mflash_kv_) kv_mflash_.truncate(pos_);
                return;
            }
            const auto & ly = layers_[l];
            if (capture_taps_ && tap_slot_[l] >= 0) {
                const int k = tap_slot_[l];
                const size_t stride = static_cast<size_t>(n_taps_) * H;
                for (int t = 0; t < B; ++t) {
                    std::memcpy(batch_taps_.data() + static_cast<size_t>(t) * stride + static_cast<size_t>(k) * H,
                                bx_.data() + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                }
            }
            const auto ta0 = do_prof ? PClk::now() : PClk::time_point{};
            const float * attn_nw = tarkh_mode_ ? ly.f_attn_norm.data() : reinterpret_cast<const float *>(ly.attn_norm->data);
            if (B >= 8) {
                pool_->parallel_steal(B, 2, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H, attn_nw,
                                      bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
                    }
                });
            } else {
                for (int t = 0; t < B; ++t) {
                    rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H, attn_nw,
                                  bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
                }
            }
            const bool exact_last_tok = (logits_from < B);
            if (tarkh_mode_) run_attn_batch_tarkh(l, ly, B, bxn_.data(), bout_.data(), exact_last_tok);
            else            run_attn_batch(l, ly, B, bxn_.data(), bout_.data(), exact_last_tok);
            add_inplace_neon(bx_.data(), bout_.data(), B * H);
            if (do_prof) prof_.attn_ms += std::chrono::duration<double, std::milli>(PClk::now() - ta0).count();

            const auto tf0 = do_prof ? PClk::now() : PClk::time_point{};
            const float * ffn_nw = tarkh_mode_ ? ly.f_ffn_norm.data() : reinterpret_cast<const float *>(ly.ffn_norm->data);
            if (B >= 8) {
                pool_->parallel_steal(B, 2, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H, ffn_nw,
                                      bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
                    }
                });
            } else {
                for (int t = 0; t < B; ++t) {
                    rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H, ffn_nw,
                                  bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
                }
            }
            // Async next-layer expert prefetch during small verify batches (overlaps flash I/O with MoE!)
            const int pf_h = std::max(1, std::min(2, opts_.prefetch_horizon));
            if (!tarkh_mode_ && cache_.enabled() && B <= 12 && l + pf_h < cfg_.n_layer && l + pf_h >= cfg_.n_dense_lead) {
                launch_next_layer_prefetch_st(l + pf_h, bxn_.data() + static_cast<size_t>(B - 1) * H);
            }
            // Save last token's ffn_norm for first decode step's _prev predictor!
            if (predictor_.loaded()) {
                std::memcpy(prev_fn_.data() + static_cast<size_t>(l) * H,
                            bxn_.data() + static_cast<size_t>(B - 1) * H, static_cast<size_t>(H) * sizeof(float));
            }
            if (tarkh_mode_) {
                if (!ly.f_is_moe) run_dense_ffn_batch_tarkh(ly, B, bxn_.data(), bout_.data());
                else              run_moe_batch_tarkh(l, ly, B, bxn_.data(), bout_.data(), is_last_prefill_chunk);
            } else if (l < cfg_.n_dense_lead) {
                run_dense_ffn_batch(ly, B, bxn_.data(), bout_.data());
            } else {
                run_moe_batch_grouped(l, ly, B, bxn_.data(), bout_.data());
            }
            add_inplace_neon(bx_.data(), bout_.data(), B * H);
            if (steer_ && steer_->active()) {
                steer_->apply_layer_batch_inplace(l, bx_.data(), B, H, H);
            }
            if (do_prof) {
                const double fms = std::chrono::duration<double, std::milli>(PClk::now() - tf0).count();
                if (!ly.f_is_moe) prof_.dense_ms += fms;
                else              prof_.moe_ms += fms;
            }
        }
        if (predictor_.loaded()) has_prev_fn_ = true;
        if (capture_taps_) {
            const size_t stride = static_cast<size_t>(n_taps_) * H;
            last_tap_.assign(batch_taps_.data() + static_cast<size_t>(B - 1) * stride,
                             batch_taps_.data() + static_cast<size_t>(B) * stride);
        }

        // 3. Final norm + logits for [logits_from .. B-1]
        const auto th0 = do_prof ? PClk::now() : PClk::time_point{};
        const float * out_nw = tarkh_mode_ ? tarkh_out_norm_.data() : reinterpret_cast<const float *>(out_norm_->data);
        batch_hidden_.resize(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            batch_hidden_[t].resize(static_cast<size_t>(H));
            rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H, out_nw,
                          batch_hidden_[t].data(), H, cfg_.rms_eps);
        }
        last_hidden_ = batch_hidden_.back();

        batch_logits_.clear();
        if (logits_from < B) {
            const int n_out = B - logits_from;
            batch_logits_.resize(static_cast<size_t>(n_out));
            std::vector<const float *> h_ptrs(static_cast<size_t>(n_out));
            std::vector<float *> out_ptrs(static_cast<size_t>(n_out));
            for (int i = 0; i < n_out; ++i) {
                batch_logits_[i].resize(static_cast<size_t>(cfg_.vocab_size));
                h_ptrs[i] = batch_hidden_[logits_from + i].data();
                out_ptrs[i] = batch_logits_[i].data();
            }
            const int32_t * l_toks = (logits_from == 0 && n_out >= 2) ? tokens : nullptr;
            const int * l_pars = (l_toks && spec_tree_mode_ && n_out == spec_tree_B_) ? spec_tree_parent_ : nullptr;
            if (tarkh_mode_) compute_lm_head_batch_tarkh(h_ptrs.data(), n_out, out_ptrs.data(), l_toks, l_pars);
            else            compute_lm_head_batch(h_ptrs.data(), n_out, out_ptrs.data());
            logits_ = batch_logits_.back();
        }
        if (do_prof) prof_.head_ms += std::chrono::duration<double, std::milli>(PClk::now() - th0).count();
        pos_ += B;
        pool_->end_active();
        if (is_last_prefill_chunk && quanta_pool_.active()) {
            quanta_pool_.on_prefill_done();
        }
        if (is_prefill_chunk && prefill_drop_bytes_ > 0) {
            std::fprintf(stderr,
                "[prefill-drop-cold] minicpm5 %s (%s): dropped %d cold routed experts (%.1f MiB) | file=%.2f GiB, MemAvail=%lld MiB\n",
                prefill_drop_cold_auto_ ? "auto" : "enabled",
                is_last_prefill_chunk ? "final" : "low-ram-mid",
                prefill_drop_exps_, static_cast<double>(prefill_drop_bytes_) / 1048576.0,
                static_cast<double>(tarkh_file_bytes_) / 1073741824.0,
                static_cast<long long>(prefill_mem_avail_mib_));
            std::fflush(stderr);
        }
        // Release pinned Vulkan prefill staging DMA-BUF (~96 MiB) & large MoE scratch (~85 MiB)
        // back to OS page cache immediately after the final prefill chunk before B=1 decode begins!
        if (!spec_tree_mode_ && !spec_recording_ && logits_from < B && (B >= 32 || vk_prefill_ran_)) {
            if (vk_tarkh_active_) vk_.release_prefill_stage();
            vk_moe_scratch_.release();
            vk_prefill_ran_ = false;
        }
    }

    bool set_hot_head_tarkh(const std::vector<int32_t> & shortlist, float tau = -1.0f,
                           int stage1_n = 16384, int max_total = 32768) {
        if (tau > 0.0f) opts_.hot_head_tau = tau;
        if (!tarkh_mode_ || shortlist.empty()) return false;
        const int sp_lo = (cfg_.vocab_size > 256) ? (cfg_.vocab_size - 256) : 0;
        const bool ok = qc::tarkh::build_hot_vocab_head(tarkh_lm_head_, shortlist, cfg_.vocab_size, sp_lo,
                                                        tarkh_hot_head_, stage1_n, max_total);
        if (ok) tarkh_lm_head_.advise_cold_evict();
        return ok;
    }
    int hot_head_tarkh_size() const { return tarkh_hot_head_.n_valid; }
    void set_exact_spec_greedy(bool g) { exact_spec_greedy_ = g; }
    void set_exact_probe_ids(const std::vector<int32_t> & ids) { exact_probe_ids_ = ids; }
    int64_t exact_head_pruned_tokens() const { return tarkh_exact_pruned_tokens_; }
    int64_t exact_head_skipped_strips() const { return tarkh_exact_skipped_strips_; }

private:
    const GgufFile * gguf_ = nullptr;
    ThreadPool * pool_ = nullptr;
    std::unique_ptr<ThreadPool> owned_pool_;
    MiniCpm5Options opts_;
    MiniCpm5Config cfg_;

    // Native TARKH v1 state (0 overhead in GGUF mode)
    bool tarkh_mode_ = false;
    qc::tarkh::TarkhFile tarkh_file_;
    BpeTokenizer tarkh_tok_;
    bool tarkh_tok_loaded_ = false;
    minicpm5_tarkh_detail::TarkhTable tarkh_embed_;
    std::vector<float> tarkh_out_norm_;
    minicpm5_tarkh_detail::TarkhLinear tarkh_lm_head_;
    qc::tarkh::HotVocabHead tarkh_hot_head_;
    qc::tarkh::ExactLmHeadIndex tarkh_exact_head_idx_;
    std::vector<int32_t> exact_probe_ids_;
    bool exact_spec_greedy_ = true;
    int64_t tarkh_exact_pruned_tokens_ = 0;
    int64_t tarkh_exact_skipped_strips_ = 0;
    int64_t tarkh_hot_hits_ = 0;
    int64_t tarkh_cold_fallbacks_ = 0;

    struct TarkhA8Slot {
        int K = 0;
        int rot_in = 1;
        const uint32_t * sign_in_bits = nullptr;
        const void * perm_in_ptr = nullptr;
        qc::tarkh::QuantInputA8 xq;
    };
    struct TarkhA8BatchSlot {
        int B = 0;
        int K = 0;
        int rot_in = 1;
        const uint32_t * sign_in_bits = nullptr;
        const void * perm_in_ptr = nullptr;
        std::vector<qc::tarkh::QuantInputA8> xqs;
    };
    std::vector<TarkhA8Slot> tarkh_a8_cache_;
    std::vector<TarkhA8BatchSlot> tarkh_a8_batch_cache_;
    std::vector<float> tarkh_q_full_, tarkh_q_full_b_;
    std::vector<std::vector<float>> tarkh_exp_gu_;
    std::vector<qc::tarkh::QuantInputA8> tarkh_exp_a8_;
    std::vector<float> tarkh_logits_tmp_;
    std::vector<const float *> tarkh_xs_tmp_;
    std::vector<float *> tarkh_ys_tmp_;

    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * out_norm_ = nullptr;
    const TensorInfo * lm_head_ = nullptr;
    std::vector<MiniCpm5Layer> layers_;

    // KV Cache: FP16 default, OR Lossless K8V4 (Q8_0 K + Q4_0 V = 2.46x smaller KV RAM!), OR Opt-in PagedKvStore!
    // + Optional MiniMax MSA2 C=4 compressed Q8_0 index keys (`k_idx_q8_`, 29.7 MiB @ 16K!) for Exp-Free Block-Sparse Attention!
    static constexpr int kMsa2Blk = 16;
    static constexpr int kMsa2Comp = 4;
    static constexpr int kMsa2SinkBlk = 2;
    static constexpr int kMsa2LocalBlk = 16;
    bool use_paged_kv_ = false;
    std::atomic<size_t> live_kv_other_ram_bytes_{0};
    void publish_kv_ram_bytes() noexcept {
        size_t tot = 0u;
        if (!use_paged_kv_ && !use_mflash_kv_) {
            for (const auto & v : k_cache_) tot += v.size() * sizeof(uint16_t);
            for (const auto & v : v_cache_) tot += v.size() * sizeof(uint16_t);
            for (const auto & v : k_q8_)    tot += v.size() * sizeof(BlockQ8_0);
            for (const auto & v : k_q4_)    tot += v.size() * sizeof(BlockQ4_0);
            for (const auto & v : v_q4_)    tot += v.size() * sizeof(BlockQ4_0);
            for (const auto & v : k_quest_) tot += v.size() * sizeof(QuestLandmark);
        }
        for (const auto & bk : k_binkv_) tot += bk.ram_bytes();
        live_kv_other_ram_bytes_.store(tot, std::memory_order_relaxed);
    }
    PagedKvStore kv_paged_;
    bool use_mflash_kv_ = false;
    bool mflash_blk_select_ = true;
    MFlashKvStore kv_mflash_;
    std::string model_dir_;
    int mflash_decode_steps_ = 0;
    std::vector<std::vector<int>> mflash_step_sel_;
    std::vector<uint8_t> mflash_step_sel_ok_;
    std::vector<int> mflash_req_blks_;
    std::vector<std::vector<int>> mflash_batch_sel_;
    std::vector<uint8_t> mflash_batch_sel_ok_;
    std::vector<uint32_t> mflash_blk_seen_;
    uint32_t mflash_blk_seen_epoch_ = 0u;

    void init_mflash_kv_if_enabled() {
        use_mflash_kv_ = false;
        mflash_decode_steps_ = 0;
        if (use_paged_kv_ || cfg_.n_layer <= 0 || (cfg_.head_dim % 32) != 0) return;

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
            const uint64_t total_ram_mib = (mem_total_at_load_mib_ > 0)
                ? static_cast<uint64_t>(mem_total_at_load_mib_)
                : (qc::read_quanta_pool_mem_info().total_bytes >> 20);
            // Auto-enable MFlashKV-Edge on <=17 GiB hosts (8/12/16 GB phones & Raspberry Pi 5 16 GB);
            // keep 32+ GB workstations in Full-RAM.
            if (std::max(cfg_.max_ctx, opts_.max_ctx) >= 32768 && opts_.kv_binkv_q4 &&
                total_ram_mib > 0 && total_ram_mib <= 17408ULL) {
                enable = true;
            }
        }
        if (!enable) return;

        // Auto-budget hot blocks/layer to keep total hot_ram lean (~100-120 MiB across all attention layers):
        //   28L K8V4 (8 KiB/blk): 512 blks/L = 112.0 MiB (8,192 tok/L, 476 hist LRU slots/L)
        //   40L K8V4 (8 KiB/blk): 320 blks/L = 100.0 MiB (5,120 tok/L, 284 hist LRU slots/L)
        const int env_hb = qc::read_mflash_hot_blocks_env();
        const size_t blk_stride = MFlashKvStore::compute_block_stride_bytes(
            cfg_.n_head_kv, cfg_.head_dim, opts_.kv_k8v4, opts_.kv_k4v4);
        int auto_hb = MFlashKvStore::kDefaultHotBlocks;
        if (blk_stride > 0u && cfg_.n_layer > 0) {
            constexpr size_t kTargetHotArenaBytes = 112ULL << 20;
            const size_t raw_hb = kTargetHotArenaBytes / (static_cast<size_t>(cfg_.n_layer) * blk_stride);
            auto_hb = std::clamp(static_cast<int>((raw_hb / 64u) * 64u), 256, MFlashKvStore::kDefaultHotBlocks);
        }
        {
            const auto mem_now = qc::read_quanta_pool_mem_info();
#if defined(__ANDROID__)
            const bool is_mobile_os = true;
#else
            const bool is_mobile_os = mem_now.is_ios;
#endif
            auto_hb = MFlashKvStore::compute_ram_aware_hot_blocks(
                cfg_.n_layer, cfg_.max_ctx, blk_stride, auto_hb,
                mem_now.total_bytes, mem_now.safe_usable_bytes,
                static_cast<uint64_t>(tarkh_file_.file_size()), is_mobile_os);
        }
        const int hot_blks = (env_hb >= 8)
            ? env_hb
            : ((opts_.kv_mflash_hot_blocks >= 8 && opts_.kv_mflash_hot_blocks != MFlashKvStore::kDefaultHotBlocks)
                ? opts_.kv_mflash_hot_blocks
                : auto_hb);

        kv_mflash_.init(cfg_.n_layer, cfg_.max_ctx, cfg_.n_head_kv, cfg_.head_dim,
                        opts_.kv_k8v4, hot_blks, opts_.kv_spill_dir, model_dir_,
                        opts_.kv_k4v4, opts_.kv_binkv_adaptive);
        use_mflash_kv_ = true;
        mflash_blk_select_ = qc::read_mflash_blk_select_env();
        opts_.kv_mflash = true;
        mflash_blk_seen_.assign(static_cast<size_t>(kv_mflash_.blocks_per_layer_cap()), 0u);
        mflash_blk_seen_epoch_ = 0u;
        std::fprintf(stderr,
            "[mflash-kv-minicpm5] enabled: 16-tok 4K-aligned blocks (stride=%zu B, %s, blk16=%d, elastic=%d), "
            "hot_ram=%.1f MiB (%d blks/L x %dL, sink=%d, recent=%d), spill_fd=lazy-unlinked\n",
            kv_mflash_.block_stride_bytes(),
            kv_mflash_.k4v4() ? "K4V4" : (kv_mflash_.k8v4() ? "K8V4" : "Q8_0"),
            mflash_blk_select_ ? 1 : 0, kv_mflash_.elastic_enabled() ? 1 : 0,
            static_cast<double>(kv_mflash_.max_ram_bytes()) / 1048576.0,
            kv_mflash_.hot_blocks(), kv_mflash_.n_layer(),
            kv_mflash_.sink_blocks(), kv_mflash_.recent_blocks());
        std::fflush(stderr);
    }
    uint64_t model_file_size_ = 0;
    uint64_t model_fingerprint_ = 0;
    std::vector<std::vector<uint16_t>> k_cache_;
    std::vector<std::vector<uint16_t>> v_cache_;
    std::vector<std::vector<BlockQ8_0>> k_q8_;
    std::vector<std::vector<BlockQ4_0>> k_q4_;
    std::vector<std::vector<BlockQ4_0>> v_q4_;
    std::vector<std::vector<QuestLandmark>> k_quest_;
    std::vector<BinKvIndex> k_binkv_;
    std::vector<BlockQ8_0> attn_q_q8_;
    std::vector<float> attn_q_dq_;
    std::vector<uint32_t> msa2_packed_;
    std::vector<std::vector<int>> msa2_sel_kvh_;
    std::vector<float> inv_freq_;
    std::vector<float> rope_cos_, rope_sin_;
    int pos_ = 0;
    int kv_cap_ = 0;

    // Decode scratch (zero malloc during step!)
    std::vector<float> x_, xn_, attn_out_, ffn_out_, last_hidden_, logits_, empty_vec_;
    // DSpark / EAGLE-3 tap capture + speculative tree rollback state
    bool capture_taps_ = false;
    int n_taps_ = 0;
    int spec_base_pos_ = -1;
    bool spec_recording_ = false;
    bool spec_tree_mode_ = false;
    int  spec_tree_parent_[64] = {};
    int spec_tree_B_ = 0;
    int spec_tree_depth_[64] = {};
    uint64_t spec_tree_anc_mask_[64] = {};
    std::vector<int> tap_slot_;
    std::vector<float> last_tap_, batch_taps_;
    std::vector<float> q_buf_, k_buf_, v_buf_, gate_buf_, aout_buf_;
    std::vector<float> dense_g_, dense_u_;
    std::vector<float> router_logits_, router_probs_, pred_logits_, pred_tmp_;
    std::vector<float> prev_fn_, prev_fn_next_;
    bool has_prev_fn_ = false;
    const TarkhSteerRuntime * steer_ = nullptr;
    PrefillCancelFn prefill_cancel_fn_ = nullptr;
    void * prefill_cancel_ctx_ = nullptr;
    PrefillPaceFn prefill_pace_fn_ = nullptr;
    void * prefill_pace_ctx_ = nullptr;
    bool prefill_cancelled_ = false;

    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_0> pred_cur_q8_;
    std::vector<BlockQ8_0> prev_q8_;
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<float> moe_had_x_;
    std::vector<BlockQ8_0> moe_had_q8_;
    std::vector<BlockQ8_K> moe_had_q8k_;
    std::vector<PreQ8_0_64> x_pre64_;
    std::vector<TmacLut64> x_tmac64_;
    std::vector<BlockQ8_0> a_q8_;
    std::vector<BlockQ8_K> a_q8k_;
    std::vector<BlockQ8_0> d_q8_;
    std::vector<BlockQ8_K> d_q8k_;

    // Per-active-expert thread-local buffers (16 routed + 1 shared = 17 slots!)
    std::vector<std::vector<float>> exp_tg_, exp_tu_, exp_tmid_, exp_out_;
    std::vector<std::vector<BlockQ8_0>> exp_mq8_;
    std::vector<std::vector<BlockQ8_K>> exp_mq8k_;
    std::vector<std::vector<PreQ8_0_64>> exp_mpre_;
    std::vector<std::vector<TmacLut64>> exp_mtmac_;

    // Batched prefill scratch (zero malloc across calls)
    int b_cap_ = 0;
    std::vector<float> bx_, bxn_, bout_;
    std::vector<float> bq_, bk_, bv_, bgate_, baout_;
    std::vector<float> bdg_, bdu_;
    std::vector<float> brlog_, b_partial_y_;
    std::vector<float> b_had_x_;
    std::vector<float> b_sh_g_, b_sh_u_, b_sh_mid_;
    std::vector<BlockQ8_0> b_q8_, b_had_q8_, b_sh_q8_, b_attn_q_q8_;
    std::vector<float> b_attn_q_dq_;
    std::vector<std::vector<int>> b_msa2_sel_;
    std::vector<uint8_t> b_msa2_active_;
    std::vector<std::vector<int>> b_binkv_sel_;
    std::vector<uint8_t> b_binkv_active_;
    std::vector<BlockQ8_K> b_q8k_, b_had_q8k_, b_sh_q8k_;
    std::vector<PreQ8_0_64> b_pre64_;
    std::vector<TmacLut64> b_tmac64_;
    std::vector<int> b_exp_cnt_, b_exp_off_, b_bkt_tok_;
    std::vector<std::vector<float>> batch_hidden_, batch_logits_;

    // Lazy pread() token_embd cache
    bool embd_lazy_enabled_ = false;
    size_t embd_row_bytes_ = 0;
    uint32_t embd_cache_mask_ = 0;
    struct EmbdCacheEntry { int32_t tok_id = -1; std::vector<uint8_t> raw; };
    std::vector<EmbdCacheEntry> embd_cache_;
    std::vector<uint8_t> embd_raw_tmp_;

    // Explicit Fixed-Budget LRU Expert Cache + Official OpenBMB/Tarkh Prefetch Predictor + Non-Swappable Vulkan/RssAnon Pin Arena
    // Note: vk_slab_pool_ MUST be declared before dense_pin_arena_ and cache_ so it is destroyed LAST!
    VkLockedSlabPool vk_slab_pool_;
    AdrenoVk vk_;
    bool vk_tarkh_active_ = false;
    bool vk_prefill_ran_ = false;
    bool prefill_drop_cold_active_ = false;
    bool prefill_drop_cold_explicit_ = false;
    bool prefill_drop_cold_auto_allow_ = false;
    bool prefill_drop_cold_mid_ = false;
    bool prefill_drop_cold_auto_ = false;
    int64_t prefill_mem_avail_mib_ = 0;
    int prefill_drop_exps_ = 0;
    size_t prefill_drop_bytes_ = 0;
    struct VkMoeScratch {
        std::vector<int> cand_ais, gpu_ais, cpu_ais, cpu_s1, cpu_s2;
        std::vector<uint8_t> is_gpu;
        std::vector<int> gpu_tok_off;
        std::vector<float> gu_buf, mid_buf;
        std::vector<const qc::tarkh::QuantInputA8 *> xqp_g, xqp_u, xqp_dn;
        std::vector<float *> yp_gu, yp_u, yp_dn;
        std::vector<qc::tarkh::QuantInputA8> mid_xqs;
        std::vector<qc::HbcqMoeJob> gu_jobs, dn_jobs, wave_jobs;
        std::vector<qc::TvqMoeJob> tvq_gu_jobs, tvq_dn_jobs, tvq_wave_jobs;
        std::vector<qc::tarkh::TarkhVqMatrixView> qpool_tvq_gu, qpool_tvq_dn;
        std::vector<qc::tarkh::HbcqMatrixView> qpool_hbcq_gu, qpool_hbcq_dn;
        std::vector<std::pair<size_t, size_t>> waves;

        void release() {
            std::vector<float>().swap(gu_buf);
            std::vector<float>().swap(mid_buf);
            std::vector<qc::tarkh::QuantInputA8>().swap(mid_xqs);
            std::vector<const qc::tarkh::QuantInputA8 *>().swap(xqp_g);
            std::vector<const qc::tarkh::QuantInputA8 *>().swap(xqp_u);
            std::vector<const qc::tarkh::QuantInputA8 *>().swap(xqp_dn);
            std::vector<float *>().swap(yp_gu);
            std::vector<float *>().swap(yp_u);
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
            cand_ais.clear(); gpu_ais.clear(); cpu_ais.clear(); cpu_s1.clear(); cpu_s2.clear();
            is_gpu.clear(); gpu_tok_off.clear();
        }
    };
    VkMoeScratch vk_moe_scratch_;
    qc::QuantaExpertPool quanta_pool_;
    qc::QuantaExpertPool::LayerPlan qpool_plan_;
    std::vector<int> qpool_exec_order_;
    std::vector<int> qpool_exp_counts_;
    std::string vk_gpu_name_;
    uint64_t tarkh_file_bytes_ = 0;
    int64_t mem_avail_at_load_mib_ = 0;
    int64_t mem_total_at_load_mib_ = 0;
    RssAnonPinArena dense_pin_arena_;
    MiniCpm5ExpertSlabCache cache_;
    MiniCpm5PrefetchPredictor predictor_;
    int expert_cache_mib_actual_ = 0;

    // Optional --codec multi-script lm_head slicing (coalesced 4-row i8mm tiles!)
    uint32_t codec_mask_ = BpeTokenizer::kScriptFull;
    bool codec_active_ = false;
    std::vector<int32_t> codec_ids_;
    std::vector<uint8_t> codec_keep_mask_;
    std::vector<int32_t> codec_4r_groups_;
    std::vector<int32_t> codec_hot_groups_;
    std::vector<int32_t> codec_cold_groups_;

    Profile prof_;

    void load_config() {
        cfg_.n_layer              = static_cast<int>(gguf_->get_u32("minicpm5_moe.block_count", 28));
        cfg_.n_embd               = static_cast<int>(gguf_->get_u32("minicpm5_moe.embedding_length", 2048));
        cfg_.n_ff                 = static_cast<int>(gguf_->get_u32("minicpm5_moe.feed_forward_length", 8192));
        cfg_.n_head               = static_cast<int>(gguf_->get_u32("minicpm5_moe.attention.head_count", 32));
        cfg_.n_head_kv            = static_cast<int>(gguf_->get_u32("minicpm5_moe.attention.head_count_kv", 2));
        cfg_.head_dim             = static_cast<int>(gguf_->get_u32("minicpm5_moe.attention.key_length", 128));
        cfg_.rot_dim              = static_cast<int>(gguf_->get_u32("minicpm5_moe.rope.dimension_count", cfg_.head_dim));
        cfg_.rope_theta           = gguf_->get_f32("minicpm5_moe.rope.freq_base", 5000000.0f);
        cfg_.rms_eps              = gguf_->get_f32("minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.n_expert             = static_cast<int>(gguf_->get_u32("minicpm5_moe.expert_count", 160));
        cfg_.n_expert_used        = static_cast<int>(gguf_->get_u32("minicpm5_moe.expert_used_count", 16));
        cfg_.n_expert_shared      = static_cast<int>(gguf_->get_u32("minicpm5_moe.expert_shared_count", 1));
        cfg_.n_ff_exp             = static_cast<int>(gguf_->get_u32("minicpm5_moe.expert_feed_forward_length", 512));
        cfg_.n_ff_shexp           = cfg_.n_ff_exp * cfg_.n_expert_shared;
        cfg_.n_dense_lead         = static_cast<int>(gguf_->get_u32("minicpm5_moe.leading_dense_block_count", 1));
        cfg_.expert_weights_norm  = gguf_->get_bool("minicpm5_moe.expert_weights_norm", true);
        cfg_.expert_weights_scale = gguf_->get_f32("minicpm5_moe.expert_weights_scale", 3.66f);
        cfg_.expert_gating_func   = static_cast<int>(gguf_->get_u32("minicpm5_moe.expert_gating_func", 2));
        cfg_.use_gated_attention  = true;
        cfg_.max_ctx              = opts_.max_ctx;
        cfg_.hadamard_moe_seed    = gguf_->get_u32("minicpm5_moe.hadamard.moe_seed", 0u);
        cfg_.hadamard_moe_mask    = gguf_->get_u32("minicpm5_moe.hadamard.moe_mask", 0u);
        cfg_.q2_sym               = (gguf_->get_u32("minicpm5_moe.hadamard.q2_sym", 0u) != 0u);
        cfg_.q2_vq16              = (gguf_->get_u32("minicpm5_moe.hadamard.q2_vq16", gguf_->get_u32("quanta.q2_vq16", 0u)) != 0u);
        cfg_.q2_vq256             = (gguf_->get_u32("minicpm5_moe.hadamard.q2_vq256", gguf_->get_u32("quanta.q2_vq256", 0u)) != 0u);
        cfg_.gemq_mixed           = (gguf_->get_u32("minicpm5_moe.gemq_mixed", 0u) != 0u);
    }

    const TensorInfo * req_t(const std::string & name) const {
        const auto * t = gguf_->find(name);
        if (!t) throw std::runtime_error("MiniCpm5Engine: missing required tensor " + name);
        return t;
    }

    void load_tensors() {
        tok_embd_ = req_t("token_embd.weight");
        out_norm_ = req_t("output_norm.weight");
        lm_head_  = gguf_->find("output.weight");
        if (!lm_head_) lm_head_ = tok_embd_;
        cfg_.vocab_size = static_cast<int>(tok_embd_->ne[1]);
        cfg_.n_vocab = cfg_.vocab_size;

        layers_.resize(static_cast<size_t>(cfg_.n_layer));
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto & ly = layers_[l];
            ly.attn_norm = req_t(p + "attn_norm.weight");
            ly.wq        = req_t(p + "attn_q.weight");
            ly.wk        = req_t(p + "attn_k.weight");
            ly.wv        = req_t(p + "attn_v.weight");
            ly.wgate     = req_t(p + "attn_gate.weight");
            ly.wo        = req_t(p + "attn_output.weight");
            ly.ffn_norm  = req_t(p + "ffn_norm.weight");
            if (l < cfg_.n_dense_lead) {
                ly.ffn_gate = req_t(p + "ffn_gate.weight");
                ly.ffn_up   = req_t(p + "ffn_up.weight");
                ly.ffn_down = req_t(p + "ffn_down.weight");
            } else {
                ly.ffn_gate_inp  = req_t(p + "ffn_gate_inp.weight");
                ly.exp_probs_b   = gguf_->find(p + "exp_probs_b.bias");
                ly.ffn_gate_exps = req_t(p + "ffn_gate_exps.weight");
                ly.ffn_up_exps   = req_t(p + "ffn_up_exps.weight");
                ly.ffn_down_exps = req_t(p + "ffn_down_exps.weight");
                ly.ffn_gate_exps_q4 = gguf_->find(p + "ffn_gate_exps_q4.weight");
                ly.ffn_up_exps_q4   = gguf_->find(p + "ffn_up_exps_q4.weight");
                ly.ffn_down_exps_q4 = gguf_->find(p + "ffn_down_exps_q4.weight");
                ly.exp_gemq_map     = gguf_->find(p + "exp_gemq_map");
                ly.ffn_gate_shexp = gguf_->find(p + "ffn_gate_shexp.weight");
                ly.ffn_up_shexp   = gguf_->find(p + "ffn_up_shexp.weight");
                ly.ffn_down_shexp = gguf_->find(p + "ffn_down_shexp.weight");
                ly.pred_w         = gguf_->find(p + "ffn_gate_inp_pred.weight");
                ly.pred_prev_w    = gguf_->find(p + "ffn_gate_inp_pred_prev.weight");
                if ((cfg_.hadamard_moe_mask & 1u) && ly.ffn_gate_exps->type == TensorType::Q2_0) {
                    ly.had_in_signs.resize(static_cast<size_t>(cfg_.n_embd));
                    hadamard_make_signs(cfg_.hadamard_moe_seed, l, 0, cfg_.n_embd, ly.had_in_signs.data());
                }
                if ((cfg_.hadamard_moe_mask & 2u) && ly.ffn_down_exps->type == TensorType::Q2_0) {
                    ly.had_mid_signs.resize(static_cast<size_t>(cfg_.n_ff_exp));
                    hadamard_make_signs(cfg_.hadamard_moe_seed, l, 1, cfg_.n_ff_exp, ly.had_mid_signs.data());
                }
            }
        }
    }

    void init_state() {
        const int H = cfg_.n_embd;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        const int MI = std::max(1, cfg_.n_ff_exp);
        const int FF = std::max(1, cfg_.n_ff);
        const int E = std::max(1, cfg_.n_expert);
        const int K_slots = std::max(1, cfg_.n_expert_used + 1); // routed + shared

        kv_cap_ = std::max(0, std::min(cfg_.max_ctx, 8192));
        if (const char * k4e = std::getenv("QUANTA_KV_K4V4"); k4e && k4e[0] == '1') { opts_.kv_k4v4 = true; opts_.kv_k8v4 = true; }
        if (opts_.kv_k4v4) opts_.kv_k8v4 = true;
        if (const char * bae = std::getenv("QUANTA_BINKV_ADAPTIVE"); bae && bae[0] == '1') {
            opts_.kv_binkv = true; opts_.kv_binkv_q4 = true; opts_.kv_binkv_adaptive = true;
        }
        if (opts_.kv_binkv_q4) opts_.kv_binkv = true;
        if (opts_.kv_binkv && opts_.kv_sparse_k <= 0) opts_.kv_sparse_k = 256;
        // TARKH-MFlashKV-Edge takes priority over legacy PagedKV unless --no-kv-mflash or explicit use_paged_kv is set.
        // Passing --kv-spill-dir supplies MFlashKV's fast app-private spill directory instead of disabling MFlashKV!
        use_paged_kv_ = false;
        if (!opts_.use_paged_kv) {
            init_mflash_kv_if_enabled();
        }
        if (!use_mflash_kv_) {
            use_paged_kv_ = (opts_.use_paged_kv || !opts_.kv_spill_dir.empty()) &&
                            (cfg_.head_dim % 32 == 0);
        }
        if (use_paged_kv_) {
            k_cache_.clear();
            v_cache_.clear();
            k_q8_.clear();
            k_q4_.clear();
            v_q4_.clear();
            std::vector<bool> is_swa(static_cast<size_t>(cfg_.n_layer), false);
            kv_paged_.init(cfg_.n_layer, is_swa, cfg_.max_ctx, cfg_.max_ctx,
                           cfg_.n_head_kv, cfg_.head_dim,
                           opts_.kv_spill_dir, opts_.kv_ram_hot_tokens, opts_.kv_cold_q4,
                           /*enable_quest=*/false);
        } else if (use_mflash_kv_) {
            // Sparse-only RAM mode: k_q8_/k_q4_/v_q4_/k_cache_/v_cache_ stay 0 bytes;
            // MFlashKvStore owns the bounded Exact-LRU hot arena + lazy unlinked cold spill file!
            k_cache_.clear();
            v_cache_.clear();
            k_q8_.clear();
            k_q4_.clear();
            v_q4_.clear();
        } else if (opts_.kv_k4v4 && (cfg_.head_dim % 32 == 0)) {
            const size_t kv_blks = static_cast<size_t>(kv_cap_) * static_cast<size_t>(kv_dim / 32);
            k_cache_.clear();
            v_cache_.clear();
            k_q8_.clear();
            k_q4_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<BlockQ4_0>(kv_blks));
            v_q4_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<BlockQ4_0>(kv_blks));
        } else if (opts_.kv_k8v4 && (cfg_.head_dim % 32 == 0)) {
            const size_t kv_blks = static_cast<size_t>(kv_cap_) * static_cast<size_t>(kv_dim / 32);
            k_cache_.clear();
            v_cache_.clear();
            k_q4_.clear();
            k_q8_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<BlockQ8_0>(kv_blks));
            v_q4_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<BlockQ4_0>(kv_blks));
        } else {
            k_q8_.clear();
            k_q4_.clear();
            v_q4_.clear();
            k_cache_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<uint16_t>(static_cast<size_t>(kv_cap_) * kv_dim, 0));
            v_cache_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<uint16_t>(static_cast<size_t>(kv_cap_) * kv_dim, 0));
        }
        if (opts_.kv_binkv) {
            k_quest_.clear();
            msa2_sel_kvh_.clear();
            k_binkv_.resize(static_cast<size_t>(cfg_.n_layer));
            for (int l = 0; l < cfg_.n_layer; ++l) {
                k_binkv_[static_cast<size_t>(l)].init(cfg_.max_ctx, kv_cap_, cfg_.n_head_kv, cfg_.head_dim);
            }
        } else if (!use_paged_kv_ && !use_mflash_kv_ && opts_.kv_sparse_k > 0 && cfg_.head_dim == 128) {
            k_binkv_.clear();
            const size_t cap_qblks = static_cast<size_t>(kv_cap_ / kMsa2Blk + 2);
            k_quest_.assign(static_cast<size_t>(cfg_.n_layer),
                            std::vector<QuestLandmark>(cap_qblks * static_cast<size_t>(cfg_.n_head_kv)));
            msa2_packed_.reserve(static_cast<size_t>(kv_cap_ / kMsa2Blk + 4));
            msa2_sel_kvh_.assign(static_cast<size_t>(cfg_.n_head_kv), {});
            const int k_req_blks = std::max(1, (opts_.kv_sparse_k + kMsa2Blk - 1) / kMsa2Blk);
            for (auto & v : msa2_sel_kvh_) v.reserve(static_cast<size_t>(kMsa2SinkBlk + kMsa2LocalBlk + k_req_blks + 4));
        } else {
            k_binkv_.clear();
            k_quest_.clear();
            msa2_sel_kvh_.clear();
        }
        if (use_paged_kv_ || use_mflash_kv_ || opts_.kv_k8v4 || opts_.kv_sparse_k > 0) {
            const size_t q_nb_tot = static_cast<size_t>(cfg_.n_head) * static_cast<size_t>(std::max(1, cfg_.head_dim / 32));
            attn_q_q8_.resize(q_nb_tot);
            attn_q_dq_.resize(q_nb_tot);
        }
        publish_kv_ram_bytes();

        inv_freq_.resize(static_cast<size_t>(cfg_.rot_dim / 2));
        rope_cos_.resize(static_cast<size_t>(cfg_.rot_dim / 2));
        rope_sin_.resize(static_cast<size_t>(cfg_.rot_dim / 2));
        for (int i = 0; i < cfg_.rot_dim / 2; ++i) {
            inv_freq_[i] = 1.0f / std::pow(cfg_.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg_.rot_dim));
        }

        x_.assign(H, 0.0f); xn_.assign(H, 0.0f);
        attn_out_.assign(H, 0.0f); ffn_out_.assign(H, 0.0f);
        last_hidden_.assign(H, 0.0f);
        logits_.assign(cfg_.vocab_size, 0.0f);
        q_buf_.assign(q_dim, 0.0f); k_buf_.assign(kv_dim, 0.0f);
        v_buf_.assign(kv_dim, 0.0f); gate_buf_.assign(q_dim, 0.0f);
        aout_buf_.assign(q_dim, 0.0f);
        dense_g_.assign(FF, 0.0f); dense_u_.assign(FF, 0.0f);
        router_logits_.assign(E, 0.0f);
        router_probs_.assign(E, 0.0f);
        pred_logits_.assign(E, 0.0f);
        pred_tmp_.assign(E, 0.0f);
        prev_fn_.assign(static_cast<size_t>(cfg_.n_layer) * H, 0.0f);
        prev_fn_next_.assign(static_cast<size_t>(cfg_.n_layer) * H, 0.0f);

        x_q8_.resize(H / 32 + 2);
        pred_cur_q8_.resize(H / 32 + 2);
        prev_q8_.resize(H / 32 + 2);
        x_q8k_.resize(H / 256 + 2);
        moe_had_x_.resize(static_cast<size_t>(H));
        moe_had_q8_.resize(H / 32 + 2);
        moe_had_q8k_.resize(H / 256 + 2);
        x_pre64_.resize(H / 64 + 2);
        x_tmac64_.resize(H / 64 + 2);
        a_q8_.resize(q_dim / 32 + 2);
        a_q8k_.resize(q_dim / 256 + 2);
        d_q8_.resize(FF / 32 + 2);
        d_q8k_.resize(FF / 256 + 2);

        const size_t max_mi = static_cast<size_t>(std::max({1, MI, cfg_.n_ff_shexp}));
        const size_t k_slots_sz = static_cast<size_t>(K_slots);
        auto resize_2d = [&](auto & vec2d, size_t n_outer, size_t n_inner) {
            vec2d.clear();
            vec2d.resize(n_outer);
            for (auto & row : vec2d) row.resize(n_inner);
        };
        resize_2d(exp_tg_,    k_slots_sz, max_mi);
        resize_2d(exp_tu_,    k_slots_sz, max_mi);
        resize_2d(exp_tmid_,  k_slots_sz, max_mi);
        resize_2d(exp_out_,   k_slots_sz, static_cast<size_t>(H));
        if (!tarkh_mode_) {
            resize_2d(exp_mq8_,   k_slots_sz, max_mi / 32 + 2);
            resize_2d(exp_mq8k_,  k_slots_sz, max_mi / 256 + 2);
            resize_2d(exp_mpre_,  k_slots_sz, max_mi / 64 + 2);
            resize_2d(exp_mtmac_, k_slots_sz, max_mi / 64 + 2);
        }

        if (tarkh_mode_) {
            tarkh_q_full_.assign(static_cast<size_t>(cfg_.use_gated_attention ? 2 * q_dim : q_dim), 0.0f);
            resize_2d(tarkh_exp_gu_, k_slots_sz, 2 * max_mi);
            tarkh_exp_a8_.resize(k_slots_sz);
            tarkh_logits_tmp_.assign(static_cast<size_t>(std::max(cfg_.vocab_size, tarkh_lm_head_.N)), 0.0f);
        }
    }

    static void evict_tensor_pages(const GgufFile & gguf, const TensorInfo * t) {
        if (!t || !t->data) return;
        const size_t nbytes = t->total_bytes();
        if (nbytes == 0) return;
        const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(t->data);
        const uintptr_t p1 = p0 + nbytes;
        const uintptr_t a0 = (p0 + ps - 1u) & ~(ps - 1u);
        const uintptr_t a1 = p1 & ~(ps - 1u);
        if (a1 > a0) {
            ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_RANDOM);
            ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_DONTNEED);
#if !defined(__APPLE__)
            if (gguf.fd() >= 0) {
                ::posix_fadvise(gguf.fd(), static_cast<off_t>(gguf.tensor_file_offset(*t)), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
            }
#else
            (void)gguf;
#endif
        }
    }

    void init_embd_cache() {
        if (!gguf_ || !tok_embd_ || tok_embd_ == lm_head_ || opts_.embd_cache_mib <= 0 || gguf_->fd() < 0) return;
        embd_row_bytes_ = tok_embd_->row_bytes();
        const size_t target_bytes = static_cast<size_t>(opts_.embd_cache_mib) * 1024u * 1024u;
        size_t n_ent = 1;
        while (n_ent * 2 * (embd_row_bytes_ + 32) <= target_bytes && n_ent < 16384u) n_ent *= 2;
        embd_cache_.resize(n_ent);
        for (auto & e : embd_cache_) { e.tok_id = -1; e.raw.resize(embd_row_bytes_); }
        embd_cache_mask_ = static_cast<uint32_t>(n_ent - 1);
        embd_raw_tmp_.resize(embd_row_bytes_);
        evict_tensor_pages(*gguf_, tok_embd_);
        embd_lazy_enabled_ = true;
    }

    void init_expert_cache() {
        if (!gguf_) return;
        if (!opts_.prefetch_pred_path.empty()) {
            predictor_.load_safetensors(opts_.prefetch_pred_path, cfg_.n_layer, cfg_.n_dense_lead, cfg_.n_expert, cfg_.n_embd);
        }
        // Wave 11: Explicit RssAnon dense core pinning when --ram-reserve-mib > 0 (immune to Android kswapd!)
        const int64_t total_mib = read_linux_mem_total_mib();
        int reserve_mib = opts_.ram_reserve_mib;
        if (reserve_mib > 0 && total_mib > 0) {
            const int safe_cap = (total_mib < 7000)
                ? static_cast<int>(std::max<int64_t>(1024, (total_mib * 48) / 100))
                : ((total_mib >= 10000)
                    ? static_cast<int>(std::max<int64_t>(2048, (total_mib * 72) / 100))
                    : static_cast<int>(std::max<int64_t>(2048, (total_mib * 60) / 100)));
            reserve_mib = std::min(reserve_mib, safe_cap);
        }
        if (opts_.vk_lock && (opts_.expert_cache_mib > 0 || reserve_mib > 0)) {
            vk_slab_pool_.init(/*enable_vk=*/true, /*min_avail_mib=*/750);
        }
        VkLockedSlabPool * vk_ptr = vk_slab_pool_.vk_active() ? &vk_slab_pool_ : nullptr;
        if (reserve_mib > 0) {
            const size_t max_dense = static_cast<size_t>(std::min(reserve_mib, 1536)) * 1024u * 1024u;
            auto pin_one = [&](const TensorInfo * & ptr) {
                if (ptr) {
                    dense_pin_arena_.pin_tensor(*gguf_, ptr, max_dense, /*min_avail_mib=*/750,
                                                vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                                                /*ext_hint_bytes=*/128ULL * 1024 * 1024);
                }
            };
            for (int l = 0; l < cfg_.n_layer; ++l) {
                auto & ly = layers_[l];
                pin_one(ly.attn_norm); pin_one(ly.ffn_norm);
                pin_one(ly.wq); pin_one(ly.wk); pin_one(ly.wv); pin_one(ly.wgate); pin_one(ly.wo);
                if (l < cfg_.n_dense_lead) {
                    pin_one(ly.ffn_gate); pin_one(ly.ffn_up); pin_one(ly.ffn_down);
                } else {
                    pin_one(ly.ffn_gate_inp); pin_one(ly.exp_probs_b); pin_one(ly.exp_gemq_map);
                    pin_one(ly.ffn_gate_shexp); pin_one(ly.ffn_up_shexp); pin_one(ly.ffn_down_shexp);
                }
            }
            pin_one(out_norm_);
            pin_one(lm_head_);
        }
        // Evict routed expert file-cache pages FIRST so MemAvailable reflects true free RAM!
        if (gguf_->fd() >= 0 && (opts_.expert_cache_mib > 0 || reserve_mib > 0)) {
            for (int l = cfg_.n_dense_lead; l < cfg_.n_layer; ++l) {
                evict_tensor_pages(*gguf_, layers_[l].ffn_gate_exps);
                evict_tensor_pages(*gguf_, layers_[l].ffn_up_exps);
                evict_tensor_pages(*gguf_, layers_[l].ffn_down_exps);
                evict_tensor_pages(*gguf_, layers_[l].ffn_gate_exps_q4);
                evict_tensor_pages(*gguf_, layers_[l].ffn_up_exps_q4);
                evict_tensor_pages(*gguf_, layers_[l].ffn_down_exps_q4);
            }
        }
        int slab_mib = opts_.expert_cache_mib;
        if (slab_mib <= 0 && reserve_mib > 0) {
            int rem = reserve_mib - dense_pin_arena_.pinned_mib() - 256;
            const int64_t avail_now = read_linux_mem_avail_mib();
            const int64_t safe_unclamped = (total_mib >= 10000) ? ((total_mib * 52) / 100 - dense_pin_arena_.pinned_mib()) : 0;
            if (avail_now > 0 && rem > safe_unclamped) {
                const int live_cap = static_cast<int>(std::max<int64_t>(safe_unclamped, std::max<int64_t>(512, avail_now - 550)));
                rem = std::min(rem, live_cap);
            }
            if (rem >= 512) slab_mib = rem;
        }
        if (slab_mib <= 0 || gguf_->fd() < 0) return;
        cache_.init(*gguf_, cfg_.n_layer, cfg_.n_dense_lead, cfg_.n_expert,
                    layers_, slab_mib, opts_.io_threads,
                    opts_.use_tmac && !cfg_.q2_vq256, cfg_.n_ff_exp, cfg_.n_embd, vk_ptr);
        expert_cache_mib_actual_ = static_cast<int>(cache_.total_bytes() / (1024u * 1024u));
    }

    void init_codec_slicing() {
        codec_mask_ = BpeTokenizer::parse_codec_mask(opts_.codec_spec);
    }

    void read_tok_embd(int32_t tok_id, float * dst) {
        const int H = cfg_.n_embd;
        if (tok_id < 0 || tok_id >= cfg_.vocab_size) {
            std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
            return;
        }
        if (tarkh_mode_) {
            tarkh_embed_.decode_row(tok_id, dst);
            return;
        }
        if (embd_lazy_enabled_) {
            const uint32_t idx = (static_cast<uint32_t>(tok_id) * 2654435761u) & embd_cache_mask_;
            auto & ent = embd_cache_[idx];
            if (ent.tok_id != tok_id) {
                const off_t off = static_cast<off_t>(gguf_->tensor_file_offset(*tok_embd_) + static_cast<size_t>(tok_id) * embd_row_bytes_);
                if (::pread(gguf_->fd(), ent.raw.data(), embd_row_bytes_, off) == static_cast<ssize_t>(embd_row_bytes_)) {
                    ent.tok_id = tok_id;
                } else {
                    dequant_row_raw(tok_embd_->type, tok_embd_->data + static_cast<size_t>(tok_id) * embd_row_bytes_, H, dst);
                    return;
                }
            }
            dequant_row_raw(tok_embd_->type, ent.raw.data(), H, dst);
            return;
        }
        dequant_row_raw(tok_embd_->type, tok_embd_->data + static_cast<size_t>(tok_id) * tok_embd_->row_bytes(), H, dst);
    }

    static inline void add_inplace_neon(float * __restrict dst, const float * __restrict src, int n) {
        int i = 0;
#if defined(__aarch64__)
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
#elif defined(__AVX2__) && defined(__FMA__)
        for (; i + 7 < n; i += 8) _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
#endif
        for (; i < n; ++i) dst[i] += src[i];
    }

    static inline void rms_norm_neon(const float * __restrict x, const float * __restrict w, float * __restrict out, int n, float eps) {
        float ss = 0.0f;
        int i = 0;
#if defined(__aarch64__)
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; i + 3 < n; i += 4) {
            const float32x4_t v = vld1q_f32(x + i);
            acc = vfmaq_f32(acc, v, v);
        }
        ss = vaddvq_f32(acc);
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 acc = _mm256_setzero_ps();
        for (; i + 7 < n; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            acc = _mm256_fmadd_ps(v, v, acc);
        }
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        ss = _mm_cvtss_f32(lo);
#endif
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        i = 0;
#if defined(__aarch64__)
        const float32x4_t vi = vdupq_n_f32(inv);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vi), vld1q_f32(w + i)));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 vi = _mm256_set1_ps(inv);
        for (; i + 7 < n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vi), _mm256_loadu_ps(w + i)));
        }
#endif
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
    }

    static inline float dot_f32_fp16_fast(const float * __restrict q, const uint16_t * __restrict k, int n) {
        float dot = 0.0f;
        int d = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (; d + 7 < n; d += 8) {
            const float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(k + d));
            acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),     vcvt_f32_f16(vget_low_f16(kh)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(kh)));
        }
        dot = vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        __m256 acc = _mm256_setzero_ps();
        for (; d + 7 < n; d += 8) {
            const __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k + d)));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), kf, acc);
        }
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        dot = _mm_cvtss_f32(lo);
#endif
        for (; d < n; ++d) dot += q[d] * fp16_to_fp32(k[d]);
        return dot;
    }

    static inline void acc_f32_fp16_fast(float * __restrict dst, const uint16_t * __restrict v, float w, int n) {
        int d = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t vw = vdupq_n_f32(w);
        for (; d + 7 < n; d += 8) {
            const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(v + d));
            vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vcvt_f32_f16(vget_low_f16(vh)),  vw));
            vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vcvt_f32_f16(vget_high_f16(vh)), vw));
        }
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        const __m256 vw = _mm256_set1_ps(w);
        for (; d + 7 < n; d += 8) {
            const __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(v + d)));
            _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vf, vw, _mm256_loadu_ps(dst + d)));
        }
#endif
        for (; d < n; ++d) dst[d] += w * fp16_to_fp32(v[d]);
    }

    static inline float sigmoid_f(float x) {
        if (x >= 0.0f) {
            const float e = std::exp(-x);
            return 1.0f / (1.0f + e);
        } else {
            const float e = std::exp(x);
            return e / (1.0f + e);
        }
    }
    static inline float silu_f(float x) { return x * sigmoid_f(x); }

#if defined(__aarch64__)
    static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.3762626647949f)), vdupq_n_f32(-88.3762626647949f));
        const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        const float32x4_t r = vsubq_f32(vsubq_f32(x, vmulq_f32(fx, vdupq_n_f32(0.693359375f))),
                                        vmulq_f32(fx, vdupq_n_f32(-2.12194440e-4f)));
        float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
        p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
        p = vfmaq_f32(r, p, vmulq_f32(r, r));
        p = vaddq_f32(p, vdupq_n_f32(1.0f));
        const int32x4_t emm0 = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
        return vmulq_f32(p, vreinterpretq_f32_s32(emm0));
    }
    static inline float32x4_t neon_sigmoid_f32x4(float32x4_t x) {
        const float32x4_t one = vdupq_n_f32(1.0f);
        return vdivq_f32(one, vaddq_f32(one, neon_exp_f32x4(vnegq_f32(x))));
    }
    static inline float32x4_t neon_silu_f32x4(float32x4_t x) {
        return vmulq_f32(x, neon_sigmoid_f32x4(x));
    }
#endif

    static inline void silu_mul_vec(float * dst, const float * g, const float * __restrict u, int n) {
        int i = 0;
#if defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
        }
#endif
        for (; i < n; ++i) dst[i] = silu_f(g[i]) * u[i];
    }

    void precompute_rope_cs(int pos, float * __restrict cs, float * __restrict sn) const {
        const int half = cfg_.rot_dim / 2;
        const float fpos = static_cast<float>(pos);
        for (int i = 0; i < half; ++i) {
            const float ang = fpos * inv_freq_[i];
            cs[i] = std::cos(ang);
            sn[i] = std::sin(ang);
        }
    }

    // RoPE NEOX using precomputed cos/sin (ZERO redundant sin/cos across 28 layers x 34 heads + NEON 4-wide!)
    void apply_rope_neox_cs(float * vec, int n_heads, const float * __restrict cs, const float * __restrict sn) const {
        const int hd = cfg_.head_dim;
        const int half = cfg_.rot_dim / 2;
        for (int h = 0; h < n_heads; ++h) {
            float * v = vec + static_cast<size_t>(h) * hd;
            int i = 0;
#if defined(__aarch64__)
            for (; i + 3 < half; i += 4) {
                const float32x4_t vc = vld1q_f32(cs + i);
                const float32x4_t vs = vld1q_f32(sn + i);
                const float32x4_t x0 = vld1q_f32(v + i);
                const float32x4_t x1 = vld1q_f32(v + i + half);
                vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(x0, vc), x1, vs));
                vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x0, vs), x1, vc));
            }
#endif
            for (; i < half; ++i) {
                const float c = cs[i], s = sn[i];
                const float x0 = v[i], x1 = v[i + half];
                v[i]        = x0 * c - x1 * s;
                v[i + half] = x0 * s + x1 * c;
            }
        }
    }

    void apply_rope_neox(float * vec, int n_heads, int pos) const {
        float cs[128], sn[128];
        precompute_rope_cs(pos, cs, sn);
        apply_rope_neox_cs(vec, n_heads, cs, sn);
    }

    static inline bool needs_q8k(TensorType t) {
        return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K ||
               t == TensorType::Q2_K || t == TensorType::Q3_K ||
               t == TensorType::IQ2_XXS || t == TensorType::IQ2_XS ||
               t == TensorType::IQ1_S || t == TensorType::IQ1_M ||
               t == TensorType::IQ1_XS || t == TensorType::IQ1_XXS;
    }

    // Single-threaded, barrier-free next-layer expert prefetch predictor!
    // Runs as Task #0 INSIDE run_moe_step's single parallel_steal barrier -> ZERO extra barriers + 0 ms overhead!
    void launch_next_layer_prefetch_st(int tgt_l, const float * cur_fn, bool force_les = false) {
        const int H = cfg_.n_embd;
        const int E = cfg_.n_expert;
        const auto & tly = layers_[tgt_l];
        const BlockQ8_0 * wp = force_les ? nullptr : predictor_.w_cur_q8(tgt_l);
        const BlockQ8_0 * wprev = (!force_les && has_prev_fn_) ? predictor_.w_prev_q8(tgt_l) : nullptr;
        const float * pfn = prev_fn_.data() + static_cast<size_t>(tgt_l) * H;

        if (wp) {
            const size_t row_bytes = static_cast<size_t>(H / 32) * sizeof(BlockQ8_0);
            quantize_q8_0(cur_fn, pred_cur_q8_.data(), H);
            matvec_rows(TensorType::Q8_0, reinterpret_cast<const uint8_t *>(wp), row_bytes, H,
                        0, E, nullptr, pred_cur_q8_.data(), nullptr, pred_logits_.data());
            if (wprev) {
                quantize_q8_0(pfn, prev_q8_.data(), H);
                matvec_rows(TensorType::Q8_0, reinterpret_cast<const uint8_t *>(wprev), row_bytes, H,
                            0, E, nullptr, prev_q8_.data(), nullptr, pred_tmp_.data());
                for (int e = 0; e < E; ++e) pred_logits_[e] += pred_tmp_[e];
            }
        } else {
            // Built-in LES 1.0 zero-file lookahead using next layer's router weights!
            matvec_rows(tly.ffn_gate_inp->type, tly.ffn_gate_inp->data, tly.ffn_gate_inp->row_bytes(), H,
                        0, E, cur_fn, nullptr, nullptr, pred_logits_.data());
        }

        const float * bias = tly.exp_probs_b ? reinterpret_cast<const float *>(tly.exp_probs_b->data) : nullptr;
        for (int e = 0; e < E; ++e) {
            float sc = (cfg_.expert_gating_func == 2) ? sigmoid_f(pred_logits_[e]) : pred_logits_[e];
            if (bias) sc += bias[e];
            pred_logits_[e] = sc;
        }
        const int kpf = std::min(E, std::max(cfg_.n_expert_used, opts_.prefetch_k));
        int pf_eids[64];
        const int n_pf = std::min(kpf, 64);
        for (int k = 0; k < n_pf; ++k) {
            int best = 0;
            float bv = -1e30f;
            for (int e = 0; e < E; ++e) {
                if (pred_logits_[e] > bv) { bv = pred_logits_[e]; best = e; }
            }
            pred_logits_[best] = -1e30f;
            pf_eids[k] = best;
        }
        cache_.prefetch_async_batch(tgt_l, pf_eids, n_pf);
    }

    // P1: Exact 16-token Quest Min/Max Bounding-Box Landmark update (ZERO post-RoPE AvgPool cancellation, 2.06x less RAM!)
    void update_k_idx_window(int l, int kv_pos) {
        if (opts_.kv_sparse_k <= 0 || k_quest_.empty() || cfg_.head_dim != 128) return;
        if (kv_pos < kMsa2Blk - 1 || (kv_pos & (kMsa2Blk - 1)) != (kMsa2Blk - 1)) return;
        const int NKV = cfg_.n_head_kv;
        const int kv_dim = NKV * 128;
        const int kv_nb = kv_dim / 32;
        const int blk = kv_pos >> 4;
        const int t0 = blk << 4;
        alignas(64) float mn[128], mx[128];
        for (int kvh = 0; kvh < NKV; ++kvh) {
            for (int i = 0; i < 128; ++i) { mn[i] = 1e30f; mx[i] = -1e30f; }
            if (opts_.kv_k4v4) {
                const BlockQ4_0 * base = k_q4_[l].data();
                for (int dt = 0; dt < kMsa2Blk; ++dt) {
                    const BlockQ4_0 * row = base + static_cast<size_t>(t0 + dt) * kv_nb + static_cast<size_t>(kvh) * 4;
                    for (int b = 0; b < 4; ++b) {
                        const float d = fp16_to_fp32(row[b].d);
                        float * dst_mn = mn + b * 32;
                        float * dst_mx = mx + b * 32;
                        const uint8_t * qs = row[b].qs;
                        for (int j = 0; j < 16; ++j) {
                            const float v0 = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
                            const float v1 = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
                            if (v0 < dst_mn[j]) dst_mn[j] = v0;
                            if (v0 > dst_mx[j]) dst_mx[j] = v0;
                            if (v1 < dst_mn[j + 16]) dst_mn[j + 16] = v1;
                            if (v1 > dst_mx[j + 16]) dst_mx[j + 16] = v1;
                        }
                    }
                }
            } else if (opts_.kv_k8v4) {
                const BlockQ8_0 * base = k_q8_[l].data();
                for (int dt = 0; dt < kMsa2Blk; ++dt) {
                    const BlockQ8_0 * row = base + static_cast<size_t>(t0 + dt) * kv_nb + static_cast<size_t>(kvh) * 4;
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
            } else {
                const uint16_t * base = k_cache_[l].data();
                for (int dt = 0; dt < kMsa2Blk; ++dt) {
                    const uint16_t * row = base + static_cast<size_t>(t0 + dt) * kv_dim + static_cast<size_t>(kvh) * 128;
                    for (int i = 0; i < 128; ++i) {
                        const float v = fp16_to_fp32(row[i]);
                        if (v < mn[i]) mn[i] = v;
                        if (v > mx[i]) mx[i] = v;
                    }
                }
            }
            quest_landmark_from_minmax(mn, mx, k_quest_[l][static_cast<size_t>(blk) * NKV + kvh]);
        }
    }

    void quantize_q_heads_scaled(const float * q_all, BlockQ8_0 * q_q8, float * q_dq, float scale) const {
        const int NH = cfg_.n_head;
        const int HD = cfg_.head_dim;
        const int nb_d = HD / 32;
        for (int h = 0; h < NH; ++h) {
            BlockQ8_0 * dst = q_q8 + static_cast<size_t>(h) * nb_d;
            float * ddst = q_dq + static_cast<size_t>(h) * nb_d;
            quantize_q8_0(q_all + static_cast<size_t>(h) * HD, dst, HD);
            for (int b = 0; b < nb_d; ++b) ddst[b] = fp16_to_fp32(dst[b].d) * scale;
        }
    }

    // P1: Per-KV-Head Exact Quest Bounding-Box Top-K Block Selection (Sink 32 + Recent 256 + Top-K tokens)
    // Accepts 1 or more raw FP32 query vectors (q_toks[n_toks * NH * HD]) and takes MAX across all queries
    // (NEVER averages RoPE-rotated queries across batch tokens!).
    bool select_msa2_blocks_kvh(int l, int seq_len,
                                const float * q_toks, int n_toks, int kvh,
                                std::vector<uint32_t> & packed,
                                std::vector<int> & sel_blocks,
                                bool use_pool) const {
        // Quest Rule 1: keep layers 0..1 dense so early token representations never lose needle info!
        if (l < 2 || opts_.kv_sparse_k <= 0 || k_quest_.empty() || cfg_.head_dim != 128 || n_toks <= 0) return false;
        const int n_blocks = seq_len / kMsa2Blk;
        const int k_req_blks = std::max(1, (opts_.kv_sparse_k + kMsa2Blk - 1) / kMsa2Blk);
        const int min_blocks = kMsa2SinkBlk + kMsa2LocalBlk + k_req_blks;
        if (n_blocks <= min_blocks) return false;
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int gqa_ratio = NH / NKV;
        const int q_dim = NH * HD;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const int mid_start = kMsa2SinkBlk;
        const int mid_end = n_blocks - kMsa2LocalBlk;
        const int n_mid = mid_end - mid_start;
        const int k_keep = std::min(k_req_blks, n_mid);

        const int M = n_toks * gqa_ratio;
        static thread_local std::vector<QuestQueryPre1> tl_qpre;
        static thread_local std::vector<float> tl_scores;
        static thread_local std::vector<float> tl_rmax;
        if (static_cast<int>(tl_qpre.size()) < M) tl_qpre.resize(static_cast<size_t>(M));
        const int h_kv_base = kvh * gqa_ratio;
        for (int t = 0; t < n_toks; ++t) {
            const float * qt = q_toks + static_cast<size_t>(t) * q_dim;
            for (int g = 0; g < gqa_ratio; ++g) {
                prepare_quest_query_1q(qt + static_cast<size_t>(h_kv_base + g) * HD,
                                       tl_qpre[static_cast<size_t>(t * gqa_ratio + g)]);
            }
        }

        // Softmax-Calibrated GQA Quest:
        // Score every block across ALL blocks [0..n_blocks-1] per query head m, compute row_max[m],
        // and rank each middle block by max_m (UB(q_m, blk) - row_max[m])!
        // Prevents high-norm Sink/Local syntactic heads from drowning out needle-retrieval heads!
        tl_scores.resize(static_cast<size_t>(n_mid) * static_cast<size_t>(M));
        tl_rmax.assign(static_cast<size_t>(M), -1e30f);
        const QuestLandmark * lms = k_quest_[l].data();
        const QuestQueryPre1 * qp = tl_qpre.data();
        auto eval_blk_m = [&](int blk, float * dst_row, float * rmax) {
            const QuestLandmark & lm = lms[static_cast<size_t>(blk) * NKV + kvh];
            int m = 0;
            for (; m + 3 < M; m += 4) {
                float u0, u1, u2, u3;
                quest_block_ub_4q_sdot_vec(lm, qp[m], qp[m + 1], qp[m + 2], qp[m + 3], u0, u1, u2, u3);
                u0 *= scale; u1 *= scale; u2 *= scale; u3 *= scale;
                if (dst_row) { dst_row[m] = u0; dst_row[m + 1] = u1; dst_row[m + 2] = u2; dst_row[m + 3] = u3; }
                if (u0 > rmax[m])     rmax[m]     = u0;
                if (u1 > rmax[m + 1]) rmax[m + 1] = u1;
                if (u2 > rmax[m + 2]) rmax[m + 2] = u2;
                if (u3 > rmax[m + 3]) rmax[m + 3] = u3;
            }
            for (; m < M; ++m) {
                const float u = quest_block_ub_1q_sdot(lm, qp[m]) * scale;
                if (dst_row) dst_row[m] = u;
                if (u > rmax[m]) rmax[m] = u;
            }
        };
        for (int blk = 0; blk < mid_start; ++blk) eval_blk_m(blk, nullptr, tl_rmax.data());
        for (int blk = mid_end; blk < n_blocks; ++blk) eval_blk_m(blk, nullptr, tl_rmax.data());
        for (int idx = 0; idx < n_mid; ++idx) {
            eval_blk_m(mid_start + idx, tl_scores.data() + static_cast<size_t>(idx) * M, tl_rmax.data());
        }

        packed.resize(static_cast<size_t>(n_mid));
        for (int idx = 0; idx < n_mid; ++idx) {
            const float * row = tl_scores.data() + static_cast<size_t>(idx) * M;
            float best = -65000.0f;
            for (int m = 0; m < M; ++m) {
                const float rel = row[m] - tl_rmax[static_cast<size_t>(m)];
                if (rel > best) best = rel;
            }
            packed[idx] = pack_msa2_score_id(best, static_cast<uint16_t>(mid_start + idx));
        }
        (void)use_pool;

        std::nth_element(packed.begin(), packed.begin() + k_keep, packed.end(), std::greater<uint32_t>());
        sel_blocks.clear();
        sel_blocks.reserve(static_cast<size_t>(kMsa2SinkBlk + k_keep + kMsa2LocalBlk));
        for (int b = 0; b < kMsa2SinkBlk; ++b) sel_blocks.push_back(b);
        const std::ptrdiff_t top_start = static_cast<std::ptrdiff_t>(sel_blocks.size());
        for (int i = 0; i < k_keep; ++i) sel_blocks.push_back(static_cast<int>(packed[i] & 0xFFFFu));
        std::sort(sel_blocks.begin() + top_start, sel_blocks.end());
        for (int b = mid_end; b < n_blocks; ++b) sel_blocks.push_back(b);
        return true;
    }

    void finalize_attn_head_online(float * __restrict oh, const float * __restrict gh, float inv_e, int HD) const {
        if (cfg_.use_gated_attention) {
            int j = 0;
#if defined(__aarch64__)
            const float32x4_t vi = vdupq_n_f32(inv_e);
            for (; j + 3 < HD; j += 4) {
                vst1q_f32(oh + j, vmulq_f32(vmulq_f32(vld1q_f32(oh + j), vi), neon_sigmoid_f32x4(vld1q_f32(gh + j))));
            }
#endif
            for (; j < HD; ++j) oh[j] = oh[j] * inv_e * sigmoid_f(gh[j]);
        } else {
            for (int j = 0; j < HD; ++j) oh[j] *= inv_e;
        }
    }

    void finalize_attn_head_gate(float * __restrict oh, const float * __restrict gh, int HD) const {
        if (!cfg_.use_gated_attention) return;
        int j = 0;
#if defined(__aarch64__)
        for (; j + 3 < HD; j += 4) {
            vst1q_f32(oh + j, vmulq_f32(vld1q_f32(oh + j), neon_sigmoid_f32x4(vld1q_f32(gh + j))));
        }
#endif
        for (; j < HD; ++j) oh[j] *= sigmoid_f(gh[j]);
    }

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
    void mflash_for_each_token_slice(int l, const int * toks, int n_toks, int max_blks, Fn && fn) {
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
                kv_mflash_.prefetch_blocks(l, mflash_req_blks_.data(),
                                           static_cast<int>(mflash_req_blks_.size()), pool_);
            }
            fn(i, j);
            i = j;
        }
    }

    // TARKH-MFlashKV-Edge single-token decode attention (0-ULP bit-exact with Full-RAM K8V4/Q8_0 + BinKV-Q4!).
    // Stage 1: parallel BinKV selection -> Stage 2: 1 batched parallel pread() -> Stage 3: zero-branch attend!
    void run_attn_kv_core_step_mflash(int l, int seq_len, int gqa_ratio, float scale,
                                      bool can_gqa4, bool use_binkv) {
        const int NH = cfg_.n_head;
        const int HD = cfg_.head_dim;
        const int nb_d = HD / 32;
        const bool v_q4 = kv_mflash_.k8v4();
        const int max_hot_blks = kv_mflash_.hot_blocks();
        const int bk_k = binkv_layer_k(l);

        if (can_gqa4) {
            const int n_groups = NH / 4;
            if (use_binkv) {
                if (static_cast<int>(mflash_step_sel_.size()) < n_groups) mflash_step_sel_.resize(static_cast<size_t>(n_groups));
                mflash_step_sel_ok_.assign(static_cast<size_t>(n_groups), 0u);
                const auto & bk = k_binkv_[static_cast<size_t>(l)];
                const int bnw = bk.n_words;

                // Stage 1: parallel BinKV query encode + Top-K selection
                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    static thread_local BinKvQueryQ8 q_bk[4];
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        for (int q = 0; q < 4; ++q) {
                            binkv_encode_query_q8(q_buf_.data() + static_cast<size_t>(hbase + q) * HD,
                                                  HD, q_bk[q], opts_.kv_binkv_q4);
                        }
                        const bool ok_sel = mflash_blk_select_
                            ? binkv_select_topk_blocks16_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                               q_bk, 4, HD, bnw, seq_len, bk_k,
                                                               mflash_step_sel_[static_cast<size_t>(gr)])
                            : binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                             q_bk, 4, HD, bnw, seq_len, bk_k,
                                                             mflash_step_sel_[static_cast<size_t>(gr)]);
                        if (ok_sel) mflash_step_sel_ok_[static_cast<size_t>(gr)] = 1u;
                    }
                });

                // Stage 2: union all unique blocks across all groups
                bool all_ok = true;
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                for (int gr = 0; gr < n_groups; ++gr) {
                    if (!mflash_step_sel_ok_[static_cast<size_t>(gr)]) { all_ok = false; break; }
                    const auto & sel = mflash_step_sel_[static_cast<size_t>(gr)];
                    mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
                }

                auto run_group_resident = [&](int gr) {
                    const int hbase = gr * 4;
                    const int kvh = hbase / gqa_ratio;
                    const BlockQ8_0 * qq[4];
                    const float * dq[4];
                    const float * gh[4];
                    float * oh[4];
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int q = 0; q < 4; ++q) {
                        qq[q] = attn_q_q8_.data() + static_cast<size_t>(hbase + q) * nb_d;
                        dq[q] = attn_q_dq_.data() + static_cast<size_t>(hbase + q) * nb_d;
                        gh[q] = gate_buf_.data()  + static_cast<size_t>(hbase + q) * HD;
                        oh[q] = aout_buf_.data()  + static_cast<size_t>(hbase + q) * HD;
                        std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                    }
                    for (int t : mflash_step_sel_[static_cast<size_t>(gr)]) {
                        float sc[4];
                        kv_mflash_.dot_k_resident_4q(l, t, kvh, nb_d,
                                                     qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                                     sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (v_q4) accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v4_ptr_resident(l, t, kvh), w[0], w[1], w[2], w[3]);
                        else      accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v8_ptr_resident(l, t, kvh), w[0], w[1], w[2], w[3]);
                    }
                    for (int q = 0; q < 4; ++q) {
                        finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                    }
                };

                if (all_ok && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                    kv_mflash_.prefetch_blocks(l, mflash_req_blks_.data(),
                                               static_cast<int>(mflash_req_blks_.size()), pool_);
                    pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                        for (int gr = g0; gr < g1; ++gr) run_group_resident(gr);
                    });
                } else {
                    // Greedy parallel group-packing with single-group ascending slice fallback (0-ULP bit-exact!)
                    std::vector<int> probe_blks;
                    for (int gr_beg = 0; gr_beg < n_groups; ) {
                        if (mflash_step_sel_ok_[static_cast<size_t>(gr_beg)]) {
                            const uint32_t ep_g = mflash_next_seen_epoch();
                            mflash_req_blks_.clear();
                            const auto & sel0 = mflash_step_sel_[static_cast<size_t>(gr_beg)];
                            mflash_add_tok_blocks(sel0.data(), static_cast<int>(sel0.size()), ep_g, mflash_req_blks_);
                            if (static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                                int gr_end = gr_beg + 1;
                                const int cap = static_cast<int>(mflash_blk_seen_.size());
                                while (gr_end < n_groups && mflash_step_sel_ok_[static_cast<size_t>(gr_end)]) {
                                    const size_t prev_sz = mflash_req_blks_.size();
                                    probe_blks.clear();
                                    bool ovf = false;
                                    int prev_b = -1;
                                    for (int t : mflash_step_sel_[static_cast<size_t>(gr_end)]) {
                                        const int b = t >> MFlashKvStore::kBlockShift;
                                        if (b == prev_b || b < 0 || b >= cap) continue;
                                        prev_b = b;
                                        if (mflash_blk_seen_[static_cast<size_t>(b)] == ep_g) continue;
                                        mflash_blk_seen_[static_cast<size_t>(b)] = ep_g;
                                        probe_blks.push_back(b);
                                        if (static_cast<int>(prev_sz + probe_blks.size()) > max_hot_blks) {
                                            ovf = true;
                                            break;
                                        }
                                    }
                                    if (ovf) {
                                        for (int b : probe_blks) mflash_blk_seen_[static_cast<size_t>(b)] = 0u;
                                        break;
                                    }
                                    mflash_req_blks_.insert(mflash_req_blks_.end(), probe_blks.begin(), probe_blks.end());
                                    ++gr_end;
                                }
                                kv_mflash_.prefetch_blocks(l, mflash_req_blks_.data(),
                                                           static_cast<int>(mflash_req_blks_.size()), pool_);
                                pool_->parallel_steal(gr_end - gr_beg, 1, [&](int o0, int o1) {
                                    for (int o = o0; o < o1; ++o) run_group_resident(gr_beg + o);
                                });
                                gr_beg = gr_end;
                                continue;
                            }
                        }
                        const int gr = gr_beg;
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        const BlockQ8_0 * qq[4];
                        const float * dq[4];
                        const float * gh[4];
                        float * oh[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int q = 0; q < 4; ++q) {
                            qq[q] = attn_q_q8_.data() + static_cast<size_t>(hbase + q) * nb_d;
                            dq[q] = attn_q_dq_.data() + static_cast<size_t>(hbase + q) * nb_d;
                            gh[q] = gate_buf_.data()  + static_cast<size_t>(hbase + q) * HD;
                            oh[q] = aout_buf_.data()  + static_cast<size_t>(hbase + q) * HD;
                            std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                        }
                        auto attend_t = [&](int t) {
                            float sc[4];
                            kv_mflash_.dot_k_resident_4q(l, t, kvh, nb_d,
                                                         qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                                         sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (v_q4) accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v4_ptr_resident(l, t, kvh), w[0], w[1], w[2], w[3]);
                            else      accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v8_ptr_resident(l, t, kvh), w[0], w[1], w[2], w[3]);
                        };
                        if (mflash_step_sel_ok_[static_cast<size_t>(gr)]) {
                            const auto & sel = mflash_step_sel_[static_cast<size_t>(gr)];
                            mflash_for_each_token_slice(l, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_t(sel[static_cast<size_t>(i)]); });
                        } else {
                            const int n_blks_seq = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                            for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                                const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                                kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                                const int s0 = b0 << MFlashKvStore::kBlockShift;
                                const int s1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                                for (int t = s0; t < s1; ++t) attend_t(t);
                            }
                        }
                        for (int q = 0; q < 4; ++q) {
                            finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                        }
                        ++gr_beg;
                    }
                }
            } else {
                // Dense decode (seq_len <= BinKV threshold or BinKV disabled)
                const int n_blks_seq = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                if (n_blks_seq <= max_hot_blks) {
                    kv_mflash_.prefetch_block_range(l, 0, n_blks_seq, pool_);
                    pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                        for (int gr = g0; gr < g1; ++gr) {
                            const int hbase = gr * 4;
                            const int kvh = hbase / gqa_ratio;
                            const BlockQ8_0 * qq[4];
                            const float * dq[4];
                            const float * gh[4];
                            float * oh[4];
                            float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                            float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            for (int q = 0; q < 4; ++q) {
                                qq[q] = attn_q_q8_.data() + static_cast<size_t>(hbase + q) * nb_d;
                                dq[q] = attn_q_dq_.data() + static_cast<size_t>(hbase + q) * nb_d;
                                gh[q] = gate_buf_.data()  + static_cast<size_t>(hbase + q) * HD;
                                oh[q] = aout_buf_.data()  + static_cast<size_t>(hbase + q) * HD;
                                std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                            }
                            for (int t = 0; t < seq_len; ++t) {
                                float sc[4];
                                kv_mflash_.dot_k_resident_4q(l, t, kvh, nb_d,
                                                             qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                                             sc[0], sc[1], sc[2], sc[3]);
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    if (sc[q] > m[q]) {
                                        const float rs = fast_exp_neg(m[q] - sc[q]);
                                        se[q] = se[q] * rs + 1.0f;
                                        for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                        m[q] = sc[q];
                                        w[q] = 1.0f;
                                    } else if (sc[q] > m[q] - 14.0f) {
                                        w[q] = fast_exp_neg(sc[q] - m[q]);
                                        se[q] += w[q];
                                    } else {
                                        w[q] = 0.0f;
                                    }
                                }
                                if (v_q4) accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v4_ptr_resident(l, t, kvh), w[0], w[1], w[2], w[3]);
                                else      accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v8_ptr_resident(l, t, kvh), w[0], w[1], w[2], w[3]);
                            }
                            for (int q = 0; q < 4; ++q) {
                                finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                            }
                        }
                    });
                } else {
                    std::memset(aout_buf_.data(), 0, static_cast<size_t>(NH) * static_cast<size_t>(HD) * sizeof(float));
                    std::vector<float> all_m(static_cast<size_t>(NH), -1e30f);
                    std::vector<float> all_se(static_cast<size_t>(NH), 0.0f);
                    for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                        const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                        kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                        const int s0 = b0 << MFlashKvStore::kBlockShift;
                        const int s1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                        pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                            for (int gr = g0; gr < g1; ++gr) {
                                const int hbase = gr * 4;
                                const int kvh = hbase / gqa_ratio;
                                const BlockQ8_0 * qq[4];
                                const float * dq[4];
                                float * oh[4];
                                for (int q = 0; q < 4; ++q) {
                                    qq[q] = attn_q_q8_.data() + static_cast<size_t>(hbase + q) * nb_d;
                                    dq[q] = attn_q_dq_.data() + static_cast<size_t>(hbase + q) * nb_d;
                                    oh[q] = aout_buf_.data()  + static_cast<size_t>(hbase + q) * HD;
                                }
                                float * mp = all_m.data()  + hbase;
                                float * sp = all_se.data() + hbase;
                                for (int t = s0; t < s1; ++t) {
                                    float sc[4];
                                    kv_mflash_.dot_k_resident_4q(l, t, kvh, nb_d,
                                                                 qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                                                 sc[0], sc[1], sc[2], sc[3]);
                                    float w[4];
                                    for (int q = 0; q < 4; ++q) {
                                        if (sc[q] > mp[q]) {
                                            const float rs = fast_exp_neg(mp[q] - sc[q]);
                                            sp[q] = sp[q] * rs + 1.0f;
                                            for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                            mp[q] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > mp[q] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - mp[q]);
                                            sp[q] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (v_q4) accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v4_ptr_resident(l, t, kvh), w[0], w[1], w[2], w[3]);
                                    else      accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v8_ptr_resident(l, t, kvh), w[0], w[1], w[2], w[3]);
                                }
                            }
                        });
                    }
                    for (int h = 0; h < NH; ++h) {
                        finalize_attn_head_online(aout_buf_.data() + static_cast<size_t>(h) * HD,
                                                  gate_buf_.data() + static_cast<size_t>(h) * HD,
                                                  1.0f / std::max(all_se[static_cast<size_t>(h)], 1e-12f), HD);
                    }
                }
            }
        } else {
            // Non-GQA-4 general fallback
            if (use_binkv) {
                if (static_cast<int>(mflash_step_sel_.size()) < NH) mflash_step_sel_.resize(static_cast<size_t>(NH));
                mflash_step_sel_ok_.assign(static_cast<size_t>(NH), 0u);
                const auto & bk = k_binkv_[static_cast<size_t>(l)];
                pool_->parallel_steal(NH, 2, [&](int h0, int h1) {
                    static thread_local BinKvQueryQ8 qb1;
                    for (int h = h0; h < h1; ++h) {
                        const int kvh = h / gqa_ratio;
                        binkv_encode_query_q8(q_buf_.data() + static_cast<size_t>(h) * HD, HD, qb1, opts_.kv_binkv_q4);
                        const bool ok1 = mflash_blk_select_
                            ? binkv_select_topk_blocks16(bk.head_bits(kvh), bk.head_meta(kvh), qb1,
                                                         bk.n_words, seq_len, bk_k,
                                                         mflash_step_sel_[static_cast<size_t>(h)])
                            : binkv_select_topk_tokens(bk.head_bits(kvh), bk.head_meta(kvh), qb1,
                                                       bk.n_words, seq_len, bk_k,
                                                       mflash_step_sel_[static_cast<size_t>(h)]);
                        if (ok1) mflash_step_sel_ok_[static_cast<size_t>(h)] = 1u;
                    }
                });
            }
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / gqa_ratio;
                const BlockQ8_0 * qqh = attn_q_q8_.data() + static_cast<size_t>(h) * nb_d;
                const float * gh = gate_buf_.data() + static_cast<size_t>(h) * HD;
                float * oh = aout_buf_.data() + static_cast<size_t>(h) * HD;
                std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                float mv = -1e30f, sv = 0.0f;
                auto attend_1 = [&](int t) {
                    const float sc = kv_mflash_.dot_k_resident_q8_1r(l, t, kvh, HD, qqh) * scale;
                    float w = 0.0f;
                    if (sc > mv) {
                        const float rs = fast_exp_neg(mv - sc);
                        sv = sv * rs + 1.0f;
                        for (int i = 0; i < HD; ++i) oh[i] *= rs;
                        mv = sc;
                        w = 1.0f;
                    } else if (sc > mv - 14.0f) {
                        w = fast_exp_neg(sc - mv);
                        sv += w;
                    }
                    if (w > 0.0f) {
                        if (v_q4) accum_q4_0_v(oh, kv_mflash_.v4_ptr_resident(l, t, kvh), HD, w);
                        else      accum_q8_0_v(oh, kv_mflash_.v8_ptr_resident(l, t, kvh), HD, w);
                    }
                };
                if (use_binkv && mflash_step_sel_ok_[static_cast<size_t>(h)]) {
                    const auto & sel = mflash_step_sel_[static_cast<size_t>(h)];
                    mflash_for_each_token_slice(l, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                        [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_1(sel[static_cast<size_t>(i)]); });
                } else {
                    const int n_blks_seq = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                    for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                        const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                        kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                        const int s0 = b0 << MFlashKvStore::kBlockShift;
                        const int s1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                        for (int t = s0; t < s1; ++t) attend_1(t);
                    }
                }
                finalize_attn_head_online(oh, gh, 1.0f / std::max(sv, 1e-12f), HD);
            }
        }
    }

    // Shared Single-Token RoPE + KV Cache (FP16 / K8V4 / MFlashKV-Edge / PagedKvStore) + GQA + Gated Attention core
    // Consumes q_buf_, k_buf_, v_buf_, gate_buf_; produces aout_buf_.
    void run_attn_kv_core_step(int l) {
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int kv_dim = NKV * HD;
        const int nb_d = HD / 32;
        const int kv_nb = NKV * nb_d;

        // 1) RoPE NEOX (precomputed cos/sin + NEON 4-wide!) + write K, V into FP16 / K8V4 / MFlashKV / PagedKvStore
        apply_rope_neox_cs(q_buf_.data(), NH, rope_cos_.data(), rope_sin_.data());
        apply_rope_neox_cs(k_buf_.data(), NKV, rope_cos_.data(), rope_sin_.data());

        if (use_paged_kv_) {
            kv_paged_.ensure_slot(l, pos_);
            for (int hk = 0; hk < NKV; ++hk) {
                kv_paged_.write_kv(l, pos_, hk,
                                   k_buf_.data() + static_cast<size_t>(hk) * HD,
                                   v_buf_.data() + static_cast<size_t>(hk) * HD);
            }
        } else if (use_mflash_kv_) {
            const int32_t mf_slot = kv_mflash_.prepare_write_token(l, pos_);
            for (int hk = 0; hk < NKV; ++hk) {
                kv_mflash_.write_kv_in_slot(l, mf_slot, pos_, hk,
                                            k_buf_.data() + static_cast<size_t>(hk) * HD,
                                            v_buf_.data() + static_cast<size_t>(hk) * HD);
            }
        } else if (opts_.kv_k4v4 && (HD % 32 == 0)) {
            quantize_q4_0(k_buf_.data(), k_q4_[l].data() + static_cast<size_t>(pos_) * kv_nb, kv_dim);
            quantize_q4_0(v_buf_.data(), v_q4_[l].data() + static_cast<size_t>(pos_) * kv_nb, kv_dim);
        } else if (opts_.kv_k8v4 && (HD % 32 == 0)) {
            quantize_q8_0(k_buf_.data(), k_q8_[l].data() + static_cast<size_t>(pos_) * kv_nb, kv_dim);
            quantize_q4_0(v_buf_.data(), v_q4_[l].data() + static_cast<size_t>(pos_) * kv_nb, kv_dim);
        } else {
            uint16_t * k_dst = k_cache_[l].data() + static_cast<size_t>(pos_) * kv_dim;
            uint16_t * v_dst = v_cache_[l].data() + static_cast<size_t>(pos_) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) {
                k_dst[i] = fp32_to_fp16(k_buf_[i]);
                v_dst[i] = fp32_to_fp16(v_buf_[i]);
            }
        }
        if (!k_binkv_.empty()) {
            for (int hk = 0; hk < NKV; ++hk) {
                k_binkv_[l].encode_and_store(pos_, hk, k_buf_.data() + static_cast<size_t>(hk) * HD);
            }
        }
        if (!use_paged_kv_ && !use_mflash_kv_ && opts_.kv_sparse_k > 0 && !k_quest_.empty() && (pos_ & 15) == 15) {
            update_k_idx_window(l, pos_);
        }

        // 2) Attention: PagedKvStore OR MFlashKV-Edge OR K4V4/K8V4 (Dense / BinKV / Quest Sparse) OR FP16
        const int seq_len = pos_ + 1;
        const int gqa_ratio = NH / NKV;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const bool can_gqa4 = ((gqa_ratio & 3) == 0 && HD <= 256);
        const int bk_k = binkv_layer_k(l);
        const int binkv_min_seq = (use_mflash_kv_ && mflash_blk_select_)
            ? binkv_blocks16_min_seq_len(bk_k)
            : (kBinKvSink + kBinKvLocal + bk_k + 1);
        const bool use_binkv = (!k_binkv_.empty() && bk_k > 0 &&
                                seq_len >= binkv_min_seq);
        bool use_sparse = false;
        if (use_paged_kv_ || use_mflash_kv_ || (opts_.kv_k8v4 && (HD % 32 == 0)) || opts_.kv_sparse_k > 0) {
            quantize_q_heads_scaled(q_buf_.data(), attn_q_q8_.data(), attn_q_dq_.data(), scale);
            if (!use_binkv && !use_paged_kv_ && !use_mflash_kv_ && opts_.kv_sparse_k > 0 && !k_quest_.empty()) {
                bool ok_all = true;
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    if (!select_msa2_blocks_kvh(l, seq_len, q_buf_.data(), 1, kvh,
                                                msa2_packed_, msa2_sel_kvh_[static_cast<size_t>(kvh)], /*use_pool=*/true)) {
                        ok_all = false;
                        break;
                    }
                }
                use_sparse = ok_all;
            }
        }

        if (use_paged_kv_) {
            if (can_gqa4) {
                const int n_groups = NH / 4;
                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        const BlockQ8_0 * qq[4];
                        const float * dq[4];
                        const float * gh[4];
                        float * oh[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int q = 0; q < 4; ++q) {
                            qq[q] = attn_q_q8_.data() + static_cast<size_t>(hbase + q) * nb_d;
                            dq[q] = attn_q_dq_.data() + static_cast<size_t>(hbase + q) * nb_d;
                            gh[q] = gate_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            oh[q] = aout_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                        }
                        if (use_binkv) {
                            static thread_local std::vector<int> tl_sel_p;
                            const auto & bk = k_binkv_[l];
                            const int bnw = bk.n_words;
                            BinKvQueryQ8 q_bk[4];
                            for (int q = 0; q < 4; ++q) {
                                binkv_encode_query_q8(q_buf_.data() + static_cast<size_t>(hbase + q) * HD, HD, q_bk[q], opts_.kv_binkv_q4);
                            }
                            if (binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                               q_bk, 4, HD, bnw, seq_len, bk_k, tl_sel_p)) {
                                for (int t : tl_sel_p) {
                                    const int pg = t >> PagedKvStore::kPageShift;
                                    const bool is_q4 = kv_paged_.is_page_q4(l, pg);
                                    float sc[4], w[4];
                                    if (is_q4) {
                                        const BlockQ4_0 * kslot = kv_paged_.k_ptr_q4(l, t, kvh);
                                        for (int q = 0; q < 4; ++q) sc[q] = dot_q4_0_q8_0_1r(HD, kslot, qq[q]) * scale;
                                    } else {
                                        dot_q8_0_q8_0_nb_4q(nb_d, kv_paged_.k_ptr(l, t, kvh),
                                                            qq[0], qq[1], qq[2], qq[3],
                                                            dq[0], dq[1], dq[2], dq[3],
                                                            sc[0], sc[1], sc[2], sc[3]);
                                    }
                                    for (int q = 0; q < 4; ++q) {
                                        if (sc[q] > m[q]) {
                                            const float rs = fast_exp_neg(m[q] - sc[q]);
                                            se[q] = se[q] * rs + 1.0f;
                                            for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                            m[q] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > m[q] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - m[q]);
                                            se[q] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                        if (is_q4) accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_paged_.v_ptr_q4(l, t, kvh), w[0], w[1], w[2], w[3]);
                                        else       accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_paged_.v_ptr(l, t, kvh),    w[0], w[1], w[2], w[3]);
                                    }
                                }
                                for (int q = 0; q < 4; ++q) {
                                    finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                                }
                                continue;
                            }
                        }
                        for (int t_base = 0; t_base < seq_len; t_base += PagedKvStore::kPageSize) {
                            const int pg = t_base >> PagedKvStore::kPageShift;
                            const int n_in_pg = std::min(PagedKvStore::kPageSize, seq_len - t_base);
                            if (kv_paged_.is_page_q4(l, pg)) {
                                const BlockQ4_0 * kp = kv_paged_.k_page_head_q4(l, pg, kvh);
                                const BlockQ4_0 * vp = kv_paged_.v_page_head_q4(l, pg, kvh);
                                for (int off = 0; off < n_in_pg; ++off) {
                                    float sc[4], w[4];
                                    const BlockQ4_0 * kslot = kp + static_cast<size_t>(off) * nb_d;
                                    for (int q = 0; q < 4; ++q) {
                                        sc[q] = dot_q4_0_q8_0_1r(HD, kslot, qq[q]) * scale;
                                        if (sc[q] > m[q]) {
                                            const float rs = fast_exp_neg(m[q] - sc[q]);
                                            se[q] = se[q] * rs + 1.0f;
                                            for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                            m[q] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > m[q] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - m[q]);
                                            se[q] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                        accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                                        vp + static_cast<size_t>(off) * nb_d,
                                                        w[0], w[1], w[2], w[3]);
                                    }
                                }
                            } else {
                                const BlockQ8_0 * kp = kv_paged_.k_page_head(l, pg, kvh);
                                const BlockQ8_0 * vp = kv_paged_.v_page_head(l, pg, kvh);
                                for (int off = 0; off < n_in_pg; ++off) {
                                    float sc[4], w[4];
                                    dot_q8_0_q8_0_nb_4q(nb_d, kp + static_cast<size_t>(off) * nb_d,
                                                        qq[0], qq[1], qq[2], qq[3],
                                                        dq[0], dq[1], dq[2], dq[3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                    for (int q = 0; q < 4; ++q) {
                                        if (sc[q] > m[q]) {
                                            const float rs = fast_exp_neg(m[q] - sc[q]);
                                            se[q] = se[q] * rs + 1.0f;
                                            for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                            m[q] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > m[q] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - m[q]);
                                            se[q] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                        accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                                        vp + static_cast<size_t>(off) * nb_d,
                                                        w[0], w[1], w[2], w[3]);
                                    }
                                }
                            }
                        }
                        for (int q = 0; q < 4; ++q) {
                            finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                        }
                    }
                });
            } else {
                pool_->parallel_steal(NH, 2, [&](int h0, int h1) {
                    for (int h = h0; h < h1; ++h) {
                        const int kvh = h / gqa_ratio;
                        const BlockQ8_0 * qqh = attn_q_q8_.data() + static_cast<size_t>(h) * nb_d;
                        const float * gh = gate_buf_.data() + static_cast<size_t>(h) * HD;
                        float * oh = aout_buf_.data() + static_cast<size_t>(h) * HD;
                        std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                        float mv = -1e30f, sv = 0.0f;
                        for (int t_base = 0; t_base < seq_len; t_base += PagedKvStore::kPageSize) {
                            const int pg = t_base >> PagedKvStore::kPageShift;
                            const int n_in_pg = std::min(PagedKvStore::kPageSize, seq_len - t_base);
                            const bool pg_q4 = kv_paged_.is_page_q4(l, pg);
                            for (int off = 0; off < n_in_pg; ++off) {
                                const float sc = pg_q4
                                    ? (dot_q4_0_q8_0_1r(HD, kv_paged_.k_page_head_q4(l, pg, kvh) + static_cast<size_t>(off) * nb_d, qqh) * scale)
                                    : (dot_q8_0_q8_0_1r(HD, kv_paged_.k_page_head(l, pg, kvh) + static_cast<size_t>(off) * nb_d, qqh) * scale);
                                float w = 0.0f;
                                if (sc > mv) {
                                    const float rs = fast_exp_neg(mv - sc);
                                    sv = sv * rs + 1.0f;
                                    for (int i = 0; i < HD; ++i) oh[i] *= rs;
                                    mv = sc;
                                    w = 1.0f;
                                } else if (sc > mv - 14.0f) {
                                    w = fast_exp_neg(sc - mv);
                                    sv += w;
                                }
                                if (w > 0.0f) {
                                    if (pg_q4) accum_q4_0_v(oh, kv_paged_.v_page_head_q4(l, pg, kvh) + static_cast<size_t>(off) * nb_d, HD, w);
                                    else       accum_q8_0_v(oh, kv_paged_.v_page_head(l, pg, kvh) + static_cast<size_t>(off) * nb_d, HD, w);
                                }
                            }
                        }
                        finalize_attn_head_online(oh, gh, 1.0f / std::max(sv, 1e-12f), HD);
                    }
                });
            }
        } else if (use_mflash_kv_) {
            run_attn_kv_core_step_mflash(l, seq_len, gqa_ratio, scale, can_gqa4, use_binkv);
        } else if (opts_.kv_k8v4 && (HD % 32 == 0) && can_gqa4) {
            const bool k_q4 = opts_.kv_k4v4;
            const BlockQ8_0 * kq8_base = k_q4 ? nullptr : k_q8_[l].data();
            const BlockQ4_0 * kq4_base = k_q4 ? k_q4_[l].data() : nullptr;
            const BlockQ4_0 * vq4_base = v_q4_[l].data();
            const int n_groups = NH / 4;
            const int tail_start = (seq_len / kMsa2Blk) * kMsa2Blk;
            pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                for (int gr = g0; gr < g1; ++gr) {
                    const int hbase = gr * 4;
                    const int kvh = hbase / gqa_ratio;
                    const BlockQ8_0 * qq[4];
                    const float * dq[4];
                    const float * gh[4];
                    float * oh[4];
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int q = 0; q < 4; ++q) {
                        qq[q] = attn_q_q8_.data() + static_cast<size_t>(hbase + q) * nb_d;
                        dq[q] = attn_q_dq_.data() + static_cast<size_t>(hbase + q) * nb_d;
                        gh[q] = gate_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                        oh[q] = aout_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                        std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                    }
                    auto attend_tok = [&](int t) {
                        float sc[4];
                        const size_t koff = static_cast<size_t>(t) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                        if (k_q4) {
                            dot_q4_0_q8_0_nb_4q(nb_d, kq4_base + koff,
                                                qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                                sc[0], sc[1], sc[2], sc[3]);
                        } else {
                            dot_q8_0_q8_0_nb_4q(nb_d, kq8_base + koff,
                                                qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                                sc[0], sc[1], sc[2], sc[3]);
                        }
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                        vq4_base + static_cast<size_t>(t) * kv_nb + static_cast<size_t>(kvh) * nb_d,
                                        w[0], w[1], w[2], w[3]);
                    };
                    if (use_binkv) {
                        static thread_local std::vector<int> tl_sel;
                        const auto & bk = k_binkv_[l];
                        const int bnw = bk.n_words;
                        BinKvQueryQ8 q_bk[4];
                        for (int q = 0; q < 4; ++q) {
                            binkv_encode_query_q8(q_buf_.data() + static_cast<size_t>(hbase + q) * HD, HD, q_bk[q], opts_.kv_binkv_q4);
                        }
                        if (binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                           q_bk, 4, HD, bnw, seq_len, bk_k, tl_sel)) {
                            for (int t : tl_sel) attend_tok(t);
                        } else {
                            for (int t = 0; t < seq_len; ++t) attend_tok(t);
                        }
                    } else if (use_sparse) {
                        for (int blk : msa2_sel_kvh_[static_cast<size_t>(kvh)]) {
                            const int t0 = blk * kMsa2Blk;
                            for (int dt = 0; dt < kMsa2Blk; ++dt) attend_tok(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) attend_tok(t);
                    } else {
                        for (int t = 0; t < seq_len; ++t) attend_tok(t);
                    }
                    for (int q = 0; q < 4; ++q) {
                        finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                    }
                }
            });
        } else if (opts_.kv_k8v4 && (HD % 32 == 0)) {
            const bool k_q4 = opts_.kv_k4v4;
            const BlockQ8_0 * kq8_base = k_q4 ? nullptr : k_q8_[l].data();
            const BlockQ4_0 * kq4_base = k_q4 ? k_q4_[l].data() : nullptr;
            const BlockQ4_0 * vq4_base = v_q4_[l].data();
            pool_->parallel_steal(NH, 2, [&](int h0, int h1) {
                for (int h = h0; h < h1; ++h) {
                    const int kvh = h / gqa_ratio;
                    const BlockQ8_0 * qqh = attn_q_q8_.data() + static_cast<size_t>(h) * nb_d;
                    const float * gh = gate_buf_.data() + static_cast<size_t>(h) * HD;
                    float * oh = aout_buf_.data() + static_cast<size_t>(h) * HD;
                    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                    float mv = -1e30f, sv = 0.0f;
                    auto attend_1 = [&](int t) {
                        const size_t koff = static_cast<size_t>(t) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                        const float sc = (k_q4 ? dot_q4_0_q8_0_1r(HD, kq4_base + koff, qqh)
                                               : dot_q8_0_q8_0_1r(HD, kq8_base + koff, qqh)) * scale;
                        float w = 0.0f;
                        if (sc > mv) {
                            const float rs = fast_exp_neg(mv - sc);
                            sv = sv * rs + 1.0f;
                            for (int i = 0; i < HD; ++i) oh[i] *= rs;
                            mv = sc;
                            w = 1.0f;
                        } else if (sc > mv - 14.0f) {
                            w = fast_exp_neg(sc - mv);
                            sv += w;
                        }
                        if (w > 0.0f) {
                            accum_q4_0_v(oh, vq4_base + static_cast<size_t>(t) * kv_nb + static_cast<size_t>(kvh) * nb_d, HD, w);
                        }
                    };
                    if (use_binkv) {
                        static thread_local std::vector<int> tl_sel1;
                        const auto & bk = k_binkv_[l];
                        BinKvQueryQ8 qb1;
                        binkv_encode_query_q8(q_buf_.data() + static_cast<size_t>(h) * HD, HD, qb1, opts_.kv_binkv_q4);
                        if (binkv_select_topk_tokens(bk.head_bits(kvh), bk.head_meta(kvh), qb1,
                                                     bk.n_words, seq_len, bk_k, tl_sel1)) {
                            for (int t : tl_sel1) attend_1(t);
                        } else {
                            for (int t = 0; t < seq_len; ++t) attend_1(t);
                        }
                    } else {
                        for (int t = 0; t < seq_len; ++t) attend_1(t);
                    }
                    finalize_attn_head_online(oh, gh, 1.0f / std::max(sv, 1e-12f), HD);
                }
            });
        } else if (can_gqa4) {
            const uint16_t * kc = k_cache_[l].data();
            const uint16_t * vc = v_cache_[l].data();
            const int n_groups = NH / 4;
            if (use_binkv) {
                const auto & bk = k_binkv_[l];
                const int bnw = bk.n_words;
                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    static thread_local std::vector<int> tl_sel;
                    static thread_local std::vector<float> sc_buf;
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        BinKvQueryQ8 q_bk[4];
                        const float * qh[4];
                        const float * gh[4];
                        float * oh[4];
                        for (int q = 0; q < 4; ++q) {
                            qh[q] = q_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            gh[q] = gate_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            oh[q] = aout_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            binkv_encode_query_q8(qh[q], HD, q_bk[q], opts_.kv_binkv_q4);
                            std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                        }
                        const bool did_sel = binkv_select_topk_tokens_group(
                            bk.head_bits(kvh), bk.head_meta(kvh), q_bk, 4, HD, bnw, seq_len, binkv_layer_k(l), tl_sel);
                        const int n_sel = did_sel ? static_cast<int>(tl_sel.size()) : seq_len;
                        if (static_cast<int>(sc_buf.size()) < 4 * n_sel) sc_buf.resize(static_cast<size_t>(4 * n_sel));
                        float * sc[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        for (int q = 0; q < 4; ++q) sc[q] = sc_buf.data() + static_cast<size_t>(q) * n_sel;
                        for (int idx = 0; idx < n_sel; ++idx) {
                            const int t = did_sel ? tl_sel[static_cast<size_t>(idx)] : idx;
                            const uint16_t * kt = kc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float s = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][idx] = s;
                                if (s > m[q]) m[q] = s;
                            }
                        }
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int i = 0; i < n_sel; ++i) {
                                const float e = std::exp(sc[q][i] - m[q]);
                                sc[q][i] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        for (int idx = 0; idx < n_sel; ++idx) {
                            const int t = did_sel ? tl_sel[static_cast<size_t>(idx)] : idx;
                            const float w0 = sc[0][idx] * inv_l[0];
                            const float w1 = sc[1][idx] * inv_l[1];
                            const float w2 = sc[2][idx] * inv_l[2];
                            const float w3 = sc[3][idx] * inv_l[3];
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) continue;
                            const uint16_t * vt = vc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        }
                        for (int q = 0; q < 4; ++q) finalize_attn_head_gate(oh[q], gh[q], HD);
                    }
                });
            } else if (use_sparse) {
                const int tail_start = (seq_len / kMsa2Blk) * kMsa2Blk;
                const int n_sel = static_cast<int>(msa2_sel_kvh_[0].size()) * kMsa2Blk + (seq_len - tail_start);
                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    static thread_local std::vector<float> sc_buf;
                    if (static_cast<int>(sc_buf.size()) < 4 * n_sel) sc_buf.resize(static_cast<size_t>(4 * n_sel));
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        const auto & sel_kvh = msa2_sel_kvh_[static_cast<size_t>(kvh)];
                        const float * qh[4];
                        const float * gh[4];
                        float * oh[4];
                        float * sc[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        for (int q = 0; q < 4; ++q) {
                            qh[q] = q_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            gh[q] = gate_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            oh[q] = aout_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            sc[q] = sc_buf.data() + static_cast<size_t>(q) * n_sel;
                            std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                        }
                        int idx = 0;
                        auto score_tok = [&](int t) {
                            const uint16_t * kt = kc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float s = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][idx] = s;
                                if (s > m[q]) m[q] = s;
                            }
                            ++idx;
                        };
                        for (int blk : sel_kvh) {
                            const int t0 = blk * kMsa2Blk;
                            for (int dt = 0; dt < kMsa2Blk; ++dt) score_tok(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) score_tok(t);
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int i = 0; i < n_sel; ++i) {
                                const float e = std::exp(sc[q][i] - m[q]);
                                sc[q][i] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        idx = 0;
                        auto acc_tok = [&](int t) {
                            const float w0 = sc[0][idx] * inv_l[0];
                            const float w1 = sc[1][idx] * inv_l[1];
                            const float w2 = sc[2][idx] * inv_l[2];
                            const float w3 = sc[3][idx] * inv_l[3];
                            ++idx;
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) return;
                            const uint16_t * vt = vc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        };
                        for (int blk : sel_kvh) {
                            const int t0 = blk * kMsa2Blk;
                            for (int dt = 0; dt < kMsa2Blk; ++dt) acc_tok(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) acc_tok(t);
                        for (int q = 0; q < 4; ++q) finalize_attn_head_gate(oh[q], gh[q], HD);
                    }
                });
            } else {
                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    static thread_local std::vector<float> sc_buf;
                    if (static_cast<int>(sc_buf.size()) < 4 * seq_len) sc_buf.resize(static_cast<size_t>(4 * seq_len));
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        const float * qh[4];
                        const float * gh[4];
                        float * oh[4];
                        float * sc[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        for (int q = 0; q < 4; ++q) {
                            qh[q] = q_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            gh[q] = gate_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            oh[q] = aout_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            sc[q] = sc_buf.data() + static_cast<size_t>(q) * seq_len;
                            std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                        }
                        // Pass 1: Load each K vector ONCE across all 4 query heads (4x less K bandwidth!)
                        for (int t = 0; t < seq_len; ++t) {
                            const uint16_t * kt = kc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float s = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][t] = s;
                                if (s > m[q]) m[q] = s;
                            }
                        }
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int t = 0; t < seq_len; ++t) {
                                const float e = std::exp(sc[q][t] - m[q]);
                                sc[q][t] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        // Pass 2: Load each V vector ONCE across all 4 query heads (4x less V bandwidth!)
                        for (int t = 0; t < seq_len; ++t) {
                            const float w0 = sc[0][t] * inv_l[0];
                            const float w1 = sc[1][t] * inv_l[1];
                            const float w2 = sc[2][t] * inv_l[2];
                            const float w3 = sc[3][t] * inv_l[3];
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) continue;
                            const uint16_t * vt = vc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        }
                        for (int q = 0; q < 4; ++q) finalize_attn_head_gate(oh[q], gh[q], HD);
                    }
                });
            }
        } else {
            const uint16_t * kc = k_cache_[l].data();
            const uint16_t * vc = v_cache_[l].data();
            pool_->parallel_steal(NH, 2, [&](int h0, int h1) {
                static thread_local std::vector<float> scores;
                if (static_cast<int>(scores.size()) < seq_len) scores.resize(static_cast<size_t>(seq_len));
                for (int h = h0; h < h1; ++h) {
                    const int kvh = h / gqa_ratio;
                    const float * qh = q_buf_.data() + static_cast<size_t>(h) * HD;
                    float * oh = aout_buf_.data() + static_cast<size_t>(h) * HD;
                    const float * gh = gate_buf_.data() + static_cast<size_t>(h) * HD;

                    float m_val = -1e30f;
                    for (int t = 0; t < seq_len; ++t) {
                        const uint16_t * kt = kc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                        const float sc = dot_f32_fp16_fast(qh, kt, HD) * scale;
                        scores[t] = sc;
                        if (sc > m_val) m_val = sc;
                    }
                    float l_val = 0.0f;
                    for (int t = 0; t < seq_len; ++t) {
                        const float e = std::exp(scores[t] - m_val);
                        scores[t] = e;
                        l_val += e;
                    }
                    const float inv_l = 1.0f / std::max(l_val, 1e-12f);
                    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                    for (int t = 0; t < seq_len; ++t) {
                        const float w = scores[t] * inv_l;
                        if (w == 0.0f) continue;
                        const uint16_t * vt = vc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                        acc_f32_fp16_fast(oh, vt, w, HD);
                    }
                    finalize_attn_head_gate(oh, gh, HD);
                }
            });
        }
    }

    // Fused Single-Barrier Q + K + V + AttnGate -> RoPE NEOX -> GQA 32:2 (FP16 / K8V4 / PagedKvStore + optional MiniMax MSA2 Sparse) -> Gate -> Wo
    void run_attn_step(int l, const MiniCpm5Layer & ly, const float * xn, float * out) {
        const int H = cfg_.n_embd;
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int q_dim = NH * HD;
        const int kv_dim = NKV * HD;

        const bool use_q8k = needs_q8k(ly.wq->type) || needs_q8k(ly.wk->type) || needs_q8k(ly.wv->type) || needs_q8k(ly.wgate->type);
        const bool use_q8  = !needs_q8k(ly.wq->type) || !needs_q8k(ly.wk->type) || !needs_q8k(ly.wv->type) || !needs_q8k(ly.wgate->type);
        if (use_q8k) quantize_q8_K(xn, x_q8k_.data(), H);
        if (use_q8)  quantize_q8_0(xn, x_q8_.data(), H);

        // 1) FUSED 1-BARRIER Q + K + V + GATE (total = 8,704 rows!)
        const int off_k = q_dim;
        const int off_v = off_k + kv_dim;
        const int off_g = off_v + kv_dim;
        const int total_rows = off_g + q_dim;
        pool_->parallel_steal(total_rows, 64, [&](int r0, int r1) {
            auto run_seg = [&](const TensorInfo * t, int base_r, int len, float * dst) {
                const int a = std::max(r0, base_r);
                const int b = std::min(r1, base_r + len);
                if (a < b) {
                    matvec_rows(t->type, t->data, t->row_bytes(), H,
                                a - base_r, b - base_r, xn, x_q8_.data(), x_q8k_.data(), dst);
                }
            };
            run_seg(ly.wq,    0,     q_dim,  q_buf_.data());
            run_seg(ly.wk,    off_k, kv_dim, k_buf_.data());
            run_seg(ly.wv,    off_v, kv_dim, v_buf_.data());
            run_seg(ly.wgate, off_g, q_dim,  gate_buf_.data());
        });

        // 2-3) Shared RoPE + KV Cache + GQA + Gated Attention core
        run_attn_kv_core_step(l);

        // 4) Output projection Wo
        if (needs_q8k(ly.wo->type)) quantize_q8_K(aout_buf_.data(), a_q8k_.data(), q_dim);
        else quantize_q8_0(aout_buf_.data(), a_q8_.data(), q_dim);
        pool_->parallel_steal(H, 64, [&](int r0, int r1) {
            matvec_rows(ly.wo->type, ly.wo->data, ly.wo->row_bytes(), q_dim,
                        r0, r1, aout_buf_.data(), a_q8_.data(), a_q8k_.data(), out);
        });
    }

    // Layer 0 Dense SwiGLU FFN (Fused 1-barrier gate+up!)
    void run_dense_ffn_step(const MiniCpm5Layer & ly, const float * fn, float * out) {
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const bool use_q8k = needs_q8k(ly.ffn_gate->type) || needs_q8k(ly.ffn_up->type);
        const bool use_q8  = !needs_q8k(ly.ffn_gate->type) || !needs_q8k(ly.ffn_up->type);
        if (use_q8k) quantize_q8_K(fn, x_q8k_.data(), H);
        if (use_q8)  quantize_q8_0(fn, x_q8_.data(), H);

        pool_->parallel_steal(2 * FF, 64, [&](int r0, int r1) {
            if (r0 < FF) {
                matvec_rows(ly.ffn_gate->type, ly.ffn_gate->data, ly.ffn_gate->row_bytes(), H,
                            r0, std::min(r1, FF), fn, x_q8_.data(), x_q8k_.data(), dense_g_.data());
            }
            if (r1 > FF) {
                matvec_rows(ly.ffn_up->type, ly.ffn_up->data, ly.ffn_up->row_bytes(), H,
                            std::max(0, r0 - FF), r1 - FF, fn, x_q8_.data(), x_q8k_.data(), dense_u_.data());
            }
        });
        silu_mul_vec(dense_g_.data(), dense_g_.data(), dense_u_.data(), FF);

        if (needs_q8k(ly.ffn_down->type)) quantize_q8_K(dense_g_.data(), d_q8k_.data(), FF);
        else quantize_q8_0(dense_g_.data(), d_q8_.data(), FF);
        pool_->parallel_steal(H, 64, [&](int r0, int r1) {
            matvec_rows(ly.ffn_down->type, ly.ffn_down->data, ly.ffn_down->row_bytes(), FF,
                        r0, r1, dense_g_.data(), d_q8_.data(), d_q8k_.data(), out);
        });
    }

    // Fused Single-Barrier 16-Expert MoE + Shared Expert + Overlapped Next-Layer Prefetch!
    void run_moe_step(int l, const MiniCpm5Layer & ly, const float * fn, float * out, int next_pf_l = -1) {
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int SI = cfg_.n_ff_shexp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;

        // 1) Parallel F32 Router (all cores!) + Sigmoid + DeepSeek-V3 bias + unbiased top-16 + norm + 3.66 scale!
        {
            const size_t r_rs = ly.ffn_gate_inp->row_bytes();
            pool_->parallel_steal(E, 16, [&](int r0, int r1) {
                matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, r_rs, H,
                            r0, r1, fn, nullptr, nullptr, router_logits_.data());
            });
        }
        const float * bias = ly.exp_probs_b ? reinterpret_cast<const float *>(ly.exp_probs_b->data) : nullptr;
        if (cfg_.expert_gating_func == 2) {
            for (int e = 0; e < E; ++e) {
                const float p = sigmoid_f(router_logits_[e]);
                router_probs_[e] = p;
                router_logits_[e] = bias ? (p + bias[e]) : p;
            }
        } else {
            float mx = router_logits_[0];
            for (int e = 1; e < E; ++e) if (router_logits_[e] > mx) mx = router_logits_[e];
            float se = 0.0f;
            for (int e = 0; e < E; ++e) { router_probs_[e] = std::exp(router_logits_[e] - mx); se += router_probs_[e]; }
            const float inv = 1.0f / std::max(se, 1e-12f);
            for (int e = 0; e < E; ++e) {
                router_probs_[e] *= inv;
                router_logits_[e] = bias ? (router_probs_[e] + bias[e]) : router_probs_[e];
            }
        }

        int top_e[32];
        float top_w[32];
        const float hb = (opts_.moe_hot_bias > 0.0f && cache_.enabled())
            ? opts_.moe_hot_bias * ((l < (cfg_.n_layer * 3) / 10) ? 0.25f : (l < (cfg_.n_layer * 6) / 10 ? 0.75f : 1.25f))
            : 0.0f;
        select_topk_pinned_unbiased_scores(
            router_logits_.data(), router_probs_.data(), E, K, hb, opts_.moe_hot_pin,
            [&](int e) { return cache_.is_resident(l, e); },
            top_e, top_w, false);
        const int band = (l < (cfg_.n_layer * 3) / 10) ? 0 : (l < (cfg_.n_layer * 6) / 10 ? 1 : 2);
        const int k_cap = (opts_.moe_layer_k[band] > 0 && opts_.moe_layer_k[band] < K) ? opts_.moe_layer_k[band] : K;
        float wsum = 0.0f;
        for (int k = 0; k < k_cap; ++k) wsum += top_w[k];
        // Wave 14 (v1.4): ACE / SLaMES Dynamic Top-P Expert Skipping on interior layers (guard L1,2 and L26,27!)
        int ka = k_cap;
        if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && l >= 3 && l <= cfg_.n_layer - 3 && wsum > 1e-12f) {
            for (int i = 1; i < k_cap; ++i) {
                const int ke = top_e[i];
                const float kw = top_w[i];
                int j = i - 1;
                while (j >= 0 && top_w[j] < kw) { top_e[j + 1] = top_e[j]; top_w[j + 1] = top_w[j]; --j; }
                top_e[j + 1] = ke; top_w[j + 1] = kw;
            }
            const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
            const float thresh = opts_.moe_top_p * wsum;
            float csum = 0.0f;
            ka = 0;
            for (int k = 0; k < k_cap; ++k) {
                csum += top_w[k];
                ++ka;
                if (ka >= k_min && csum >= thresh) break;
            }
            wsum = csum;
        }
        if (cfg_.expert_weights_norm) {
            const float denom = std::max(wsum, 6.103515625e-5f);
            const float inv = cfg_.expert_weights_scale / denom;
            for (int k = 0; k < ka; ++k) top_w[k] *= inv;
        } else {
            for (int k = 0; k < ka; ++k) top_w[k] *= cfg_.expert_weights_scale;
        }

        // 2) Quantize `fn` ONCE for shared expert + hot Q4_K (GEMQ unrotated!) + Hadamard Q2_0 / 2D-VQ16 experts!
        const bool has_gemq = (ly.exp_gemq_map && ly.ffn_gate_exps_q4 && ly.ffn_up_exps_q4 && ly.ffn_down_exps_q4);
        const int16_t * gemq_map = has_gemq ? reinterpret_cast<const int16_t *>(ly.exp_gemq_map->data) : nullptr;
        const bool had_gu = !ly.had_in_signs.empty();
        const bool had_dn = !ly.had_mid_signs.empty();
        const bool routed_q2 = (ly.ffn_gate_exps->type == TensorType::Q2_0);
        const bool use_tmac = routed_q2 && cache_.layer_tmac_packed(l);
        const bool use_vq256 = routed_q2 && cfg_.q2_vq256 && !use_tmac;
        const bool use_vq_simd = routed_q2 && cfg_.q2_vq16 && !use_vq256 && !use_tmac;
        const bool gu_q8k = needs_q8k(ly.ffn_gate_exps->type) || needs_q8k(ly.ffn_up_exps->type) ||
                            (has_gemq && (needs_q8k(ly.ffn_gate_exps_q4->type) || needs_q8k(ly.ffn_up_exps_q4->type))) ||
                            (ly.ffn_gate_shexp && (needs_q8k(ly.ffn_gate_shexp->type) || needs_q8k(ly.ffn_up_shexp->type)));
        const bool gu_q8  = ((!use_tmac) && (!needs_q8k(ly.ffn_gate_exps->type) || !needs_q8k(ly.ffn_up_exps->type))) ||
                            (has_gemq && (!needs_q8k(ly.ffn_gate_exps_q4->type) || !needs_q8k(ly.ffn_up_exps_q4->type))) ||
                            (ly.ffn_gate_shexp && (!needs_q8k(ly.ffn_gate_shexp->type) || !needs_q8k(ly.ffn_up_shexp->type)));
        if (gu_q8k) quantize_q8_K(fn, x_q8k_.data(), H);
        if (gu_q8)  quantize_q8_0(fn, x_q8_.data(), H);
        const float * moe_xf = fn;
        const BlockQ8_0 * moe_xq8 = x_q8_.data();
        const BlockQ8_K * moe_xq8k = x_q8k_.data();
        if (had_gu) {
            hadamard_rotate_128(fn, ly.had_in_signs.data(), moe_had_x_.data(), H);
            moe_xf = moe_had_x_.data();
            if (use_tmac) {
                prepare_tmac_q2_64(moe_had_x_.data(), x_tmac64_.data(), H, cfg_.q2_sym, cfg_.q2_vq16);
            } else {
                quantize_q8_0(moe_had_x_.data(), moe_had_q8_.data(), H);
                moe_xq8 = moe_had_q8_.data();
                if (routed_q2 && !use_vq256) prepare_q8_0_64(moe_had_q8_.data(), x_pre64_.data(), H);
                if (needs_q8k(ly.ffn_gate_exps->type)) { quantize_q8_K(moe_had_x_.data(), moe_had_q8k_.data(), H); moe_xq8k = moe_had_q8k_.data(); }
            }
        } else if (use_tmac) {
            prepare_tmac_q2_64(fn, x_tmac64_.data(), H, cfg_.q2_sym, cfg_.q2_vq16);
        } else if (routed_q2 && !use_vq256) {
            prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), H);
        }

        // 3) Acquire LRU slots (and build hot-first work order so CPU runs prefetch + hot + shared while async I/O finishes cold misses!)
        const bool has_sh = (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp);
        struct WorkItem {
            int kind;    // 0=shared, 1=routed, 2=prefetch(next_pf_l)
            int k_idx;   // 0..ka-1 for routed, K for shared
            int eid;
            int slot;    // >=0 if cache enabled
            bool ready;
        };
        WorkItem work[36];
        int n_work = 0;
        if (next_pf_l >= 0) {
            work[n_work++] = {2, -1, next_pf_l, -1, true}; // Task #0: fires async l+1 flash pread() in ~0.08ms!
        }
        if (has_sh) {
            work[n_work++] = {0, K, -1, -1, true};
        }
        WorkItem cold_tmp[32];
        int n_cold = 0;
        int pinned_slots[32];
        int n_pinned = 0;
        if (cache_.enabled()) {
            for (int k = 0; k < ka; ++k) {
                auto [sl, rdy] = cache_.acquire_pin(l, top_e[k]);
                pinned_slots[n_pinned++] = sl;
                if (rdy) work[n_work++] = {1, k, top_e[k], sl, true};
                else     cold_tmp[n_cold++] = {1, k, top_e[k], sl, false};
            }
            for (int c = 0; c < n_cold; ++c) work[n_work++] = cold_tmp[c];
        } else {
            for (int k = 0; k < ka; ++k) work[n_work++] = {1, k, top_e[k], -1, true};
        }

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const size_t g4_slice = has_gemq ? ly.ffn_gate_exps_q4->slice_bytes() : 0;
        const size_t u4_slice = has_gemq ? ly.ffn_up_exps_q4->slice_bytes()   : 0;
        const size_t d4_slice = has_gemq ? ly.ffn_down_exps_q4->slice_bytes() : 0;
        const size_t g4_rs    = has_gemq ? ly.ffn_gate_exps_q4->row_bytes()   : 0;
        const size_t u4_rs    = has_gemq ? ly.ffn_up_exps_q4->row_bytes()     : 0;
        const size_t d4_rs    = has_gemq ? ly.ffn_down_exps_q4->row_bytes()   : 0;

        // 4) SINGLE-BARRIER FUSED MoE EXECUTION (100% linear contiguous streaming per expert + overlapped prefetch!)
        pool_->parallel_steal(n_work, 1, [&](int w0, int w1) {
            for (int wi = w0; wi < w1; ++wi) {
                const auto & item = work[wi];
                if (item.kind == 2) {
                    launch_next_layer_prefetch_st(item.eid, fn);
                    continue;
                }
                const int slot_buf = item.k_idx;
                float * tg   = exp_tg_[slot_buf].data();
                float * tu   = exp_tu_[slot_buf].data();
                float * tmid = exp_tmid_[slot_buf].data();
                float * tout = exp_out_[slot_buf].data();
                BlockQ8_0 * mq8  = exp_mq8_[slot_buf].data();
                BlockQ8_K * mq8k = exp_mq8k_[slot_buf].data();

                if (item.kind == 0) {
                    matvec_rows(ly.ffn_gate_shexp->type, ly.ffn_gate_shexp->data, ly.ffn_gate_shexp->row_bytes(), H,
                                0, SI, fn, x_q8_.data(), x_q8k_.data(), tg);
                    matvec_rows(ly.ffn_up_shexp->type,   ly.ffn_up_shexp->data,   ly.ffn_up_shexp->row_bytes(), H,
                                0, SI, fn, x_q8_.data(), x_q8k_.data(), tu);
                    silu_mul_vec(tmid, tg, tu, SI);
                    if (needs_q8k(ly.ffn_down_shexp->type)) quantize_q8_K(tmid, mq8k, SI);
                    else                                    quantize_q8_0(tmid, mq8,  SI);
                    matvec_rows(ly.ffn_down_shexp->type, ly.ffn_down_shexp->data, ly.ffn_down_shexp->row_bytes(), SI,
                                0, H, tmid, mq8, mq8k, tout);
                } else {
                    const bool exp_is_q4 = has_gemq && (gemq_map[item.eid] >= 0);
                    const int loc_e = has_gemq ? (exp_is_q4 ? static_cast<int>(gemq_map[item.eid]) : static_cast<int>(~gemq_map[item.eid])) : item.eid;
                    const uint8_t * gp = nullptr;
                    const uint8_t * up = nullptr;
                    const uint8_t * dp = nullptr;
                    if (item.slot >= 0) {
                        if (!item.ready) cache_.wait_ready(item.slot);
                        gp = cache_.slot_gate(item.slot);
                        up = cache_.slot_up(item.slot);
                        dp = cache_.slot_down(item.slot);
                    } else if (exp_is_q4) {
                        gp = ly.ffn_gate_exps_q4->data + static_cast<size_t>(loc_e) * g4_slice;
                        up = ly.ffn_up_exps_q4->data   + static_cast<size_t>(loc_e) * u4_slice;
                        dp = ly.ffn_down_exps_q4->data + static_cast<size_t>(loc_e) * d4_slice;
                    } else {
                        gp = ly.ffn_gate_exps->data + static_cast<size_t>(loc_e) * g_slice;
                        up = ly.ffn_up_exps->data   + static_cast<size_t>(loc_e) * u_slice;
                        dp = ly.ffn_down_exps->data + static_cast<size_t>(loc_e) * d_slice;
                    }
                    if (exp_is_q4) {
                        // GEMQ hot Q4_K expert: UNROTATED exact input, zero Hadamard overhead!
                        matvec_rows(ly.ffn_gate_exps_q4->type, gp, g4_rs, H, 0, MI, fn, x_q8_.data(), x_q8k_.data(), tg);
                        matvec_rows(ly.ffn_up_exps_q4->type,   up, u4_rs, H, 0, MI, fn, x_q8_.data(), x_q8k_.data(), tu);
                        silu_mul_vec(tmid, tg, tu, MI);
                        if (needs_q8k(ly.ffn_down_exps_q4->type)) quantize_q8_K(tmid, mq8k, MI);
                        else                                      quantize_q8_0(tmid, mq8,  MI);
                        matvec_rows(ly.ffn_down_exps_q4->type, dp, d4_rs, MI, 0, H, tmid, mq8, mq8k, tout);
                    } else {
                        if (use_tmac) {
                            matvec_tmac_q2(gp, H, 0, MI, x_tmac64_.data(), tg);
                            matvec_tmac_q2(up, H, 0, MI, x_tmac64_.data(), tu);
                        } else if (use_vq256) {
                            matvec_q2_0_vq256_4d_q8(gp, g_rs, H, 0, MI, moe_xq8, tg);
                            matvec_q2_0_vq256_4d_q8(up, u_rs, H, 0, MI, moe_xq8, tu);
                        } else if (use_vq_simd) {
                            matvec_q2_0_vq16_pre(gp, g_rs, H, 0, MI, x_pre64_.data(), tg);
                            matvec_q2_0_vq16_pre(up, u_rs, H, 0, MI, x_pre64_.data(), tu);
                        } else if (routed_q2) {
                            matvec_q2_0_pre(gp, g_rs, H, 0, MI, x_pre64_.data(), tg, cfg_.q2_sym);
                            matvec_q2_0_pre(up, u_rs, H, 0, MI, x_pre64_.data(), tu, cfg_.q2_sym);
                        } else {
                            matvec_rows(ly.ffn_gate_exps->type, gp, g_rs, H, 0, MI, moe_xf, moe_xq8, moe_xq8k, tg);
                            matvec_rows(ly.ffn_up_exps->type,   up, u_rs, H, 0, MI, moe_xf, moe_xq8, moe_xq8k, tu);
                        }
                        silu_mul_vec(tmid, tg, tu, MI);
                        if (had_dn) hadamard_rotate_128(tmid, ly.had_mid_signs.data(), tmid, MI);
                        if (use_tmac) {
                            prepare_tmac_q2_64(tmid, exp_mtmac_[slot_buf].data(), MI, cfg_.q2_sym, cfg_.q2_vq16);
                            matvec_tmac_q2(dp, MI, 0, H, exp_mtmac_[slot_buf].data(), tout);
                        } else if (use_vq256) {
                            quantize_q8_0(tmid, mq8, MI);
                            matvec_q2_0_vq256_4d_q8(dp, d_rs, MI, 0, H, mq8, tout);
                        } else if (use_vq_simd) {
                            quantize_q8_0(tmid, mq8, MI);
                            prepare_q8_0_64(mq8, exp_mpre_[slot_buf].data(), MI);
                            matvec_q2_0_vq16_pre(dp, d_rs, MI, 0, H, exp_mpre_[slot_buf].data(), tout);
                        } else if (ly.ffn_down_exps->type == TensorType::Q2_0) {
                            quantize_q8_0(tmid, mq8, MI);
                            prepare_q8_0_64(mq8, exp_mpre_[slot_buf].data(), MI);
                            matvec_q2_0_pre(dp, d_rs, MI, 0, H, exp_mpre_[slot_buf].data(), tout, cfg_.q2_sym);
                        } else {
                            if (needs_q8k(ly.ffn_down_exps->type)) quantize_q8_K(tmid, mq8k, MI);
                            else                                   quantize_q8_0(tmid, mq8,  MI);
                            matvec_rows(ly.ffn_down_exps->type, dp, d_rs, MI, 0, H, tmid, mq8, mq8k, tout);
                        }
                    }
                }
            }
        });

        cache_.release_pin_batch(pinned_slots, n_pinned);

        // 5) Deterministic SIMD FMA reduction (exact top-k order -> bit-exact batch parity!)
        if (has_sh) {
            std::memcpy(out, exp_out_[K].data(), static_cast<size_t>(H) * sizeof(float));
        } else {
            std::memset(out, 0, static_cast<size_t>(H) * sizeof(float));
        }
        for (int k = 0; k < ka; ++k) {
            const float wk = top_w[k];
            const float * src = exp_out_[k].data();
            int j = 0;
#if defined(__aarch64__)
            const float32x4_t vw = vdupq_n_f32(wk);
            for (; j + 3 < H; j += 4) vst1q_f32(out + j, vfmaq_f32(vld1q_f32(out + j), vld1q_f32(src + j), vw));
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vw = _mm256_set1_ps(wk);
            for (; j + 7 < H; j += 8) _mm256_storeu_ps(out + j, _mm256_fmadd_ps(_mm256_loadu_ps(src + j), vw, _mm256_loadu_ps(out + j)));
#endif
            for (; j < H; ++j) out[j] += src[j] * wk;
        }
    }

    // Batched Prefill helpers
    void ensure_batch_buffers(int B) {
        if (B <= b_cap_) return;
        b_cap_ = B;
        const int H = cfg_.n_embd;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        const int FF = std::max(1, cfg_.n_ff);
        const int E = std::max(1, cfg_.n_expert);
        const int K = std::max(1, cfg_.n_expert_used);
        bx_.resize(static_cast<size_t>(B) * H);
        bxn_.resize(static_cast<size_t>(B) * H);
        bout_.resize(static_cast<size_t>(B) * H);
        bq_.resize(static_cast<size_t>(B) * q_dim);
        bk_.resize(static_cast<size_t>(B) * kv_dim);
        bv_.resize(static_cast<size_t>(B) * kv_dim);
        bgate_.resize(static_cast<size_t>(B) * q_dim);
        baout_.resize(static_cast<size_t>(B) * q_dim);
        if (cfg_.n_dense_lead > 0) {
            bdg_.resize(static_cast<size_t>(B) * FF);
            bdu_.resize(static_cast<size_t>(B) * FF);
        }
        brlog_.resize(static_cast<size_t>(B) * E);
        b_partial_y_.resize(static_cast<size_t>(B) * K * H);
        b_exp_cnt_.resize(static_cast<size_t>(E));
        b_exp_off_.resize(static_cast<size_t>(E) + 1);
        b_bkt_tok_.resize(static_cast<size_t>(B) * K);
        if (!tarkh_mode_) {
            b_q8_.resize(static_cast<size_t>(B) * (std::max({H, q_dim, FF}) / 32 + 2));
            b_q8k_.resize(static_cast<size_t>(B) * (std::max({H, q_dim, FF}) / 256 + 2));
        } else {
            tarkh_q_full_b_.resize(static_cast<size_t>(B) * static_cast<size_t>(cfg_.use_gated_attention ? 2 * q_dim : q_dim));
            tarkh_xs_tmp_.resize(static_cast<size_t>(B));
            tarkh_ys_tmp_.resize(static_cast<size_t>(B));
        }
    }

    void run_proj_batch(const TensorInfo & t, int B, const float * x_b, int in_dim, float * y_b, int out_dim) {
        const bool uq8k = needs_q8k(t.type);
        const size_t s8  = static_cast<size_t>(in_dim / 32 + 2);
        const size_t s8k = static_cast<size_t>(in_dim / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        std::vector<float *> y_p(B);
        for (int i = 0; i < B; ++i) {
            xf_p[i]  = x_b + static_cast<size_t>(i) * in_dim;
            q8_p[i]  = b_q8_.data()  + static_cast<size_t>(i) * s8;
            q8k_p[i] = b_q8k_.data() + static_cast<size_t>(i) * s8k;
            y_p[i]   = y_b + static_cast<size_t>(i) * out_dim;
        }
        if (B >= 8) {
            pool_->parallel_steal(B, 2, [&](int t0, int t1) {
                for (int i = t0; i < t1; ++i) {
                    if (uq8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, in_dim);
                    else      quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  in_dim);
                }
            });
        } else {
            for (int i = 0; i < B; ++i) {
                if (uq8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, in_dim);
                else      quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  in_dim);
            }
        }
        pool_->parallel_steal(out_dim, 64, [&](int r0, int r1) {
            matvec_rows_batch(t.type, t.data, t.row_bytes(), in_dim, r0, r1,
                              xf_p.data(), q8_p.data(), q8k_p.data(), B, y_p.data());
        });
    }

    // TARKH-MFlashKV-Edge batched prefill / spec-verify attention (0-ULP bit-exact with Full-RAM K8V4/Q8_0 + BinKV-Q4!).
    void run_attn_kv_core_batch_mflash(int l, int B, bool exact_last_tok,
                                       int gqa_ratio, float scale, bool can_gqa4,
                                       bool use_binkv_prefill, bool use_binkv_spec_blk,
                                       bool use_binkv_batch) {
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int q_dim = NH * HD;
        const int nb_d = HD / 32;
        const size_t q_nb_tok = static_cast<size_t>(NH) * static_cast<size_t>(std::max(1, nb_d));
        const bool v_q4 = kv_mflash_.k8v4();
        const bool k_q4 = kv_mflash_.k4v4();
        const int max_hot_blks = kv_mflash_.hot_blocks();
        const int bk_k = binkv_layer_k(l);

        const int binkv_min_seq = mflash_blk_select_
            ? binkv_blocks16_min_seq_len(bk_k)
            : (kBinKvSink + kBinKvLocal + bk_k + 1);
        if (can_gqa4) {
            const int n_groups = NH / 4;
            if (spec_tree_mode_ && B >= 2 && B <= 8 && B <= spec_tree_B_ &&
                pos_ >= 128 && NKV <= 4 && gqa_ratio == 16 && n_groups == NKV * 4 && HD <= 128) {
                // Sub-path 1: SpecTree GQA=16 (NKV x 2 Flash-Decoding) KV Reuse
                const bool use_bk_tree = (use_binkv_batch && pos_ >= binkv_min_seq);
                std::vector<std::vector<int>> attend_s_kvh(static_cast<size_t>(NKV));
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    auto & as = attend_s_kvh[static_cast<size_t>(kvh)];
                    if (use_bk_tree) {
                        const auto & bk = k_binkv_[static_cast<size_t>(l)];
                        const int bnw = bk.n_words;
                        const int h_kv_base = kvh * 16;
                        if (mflash_blk_select_) {
                            // Fast shared-query Block-16 parallel BinKV across all B SpecTree verify nodes:
                            // averages the B adjacent tree queries per Q-head and runs 6-core striped scan once per KVH!
                            static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                            static thread_local std::vector<float> tl_q_mean;
                            if (tl_q_bk.size() < 16u) tl_q_bk.resize(16u);
                            if (static_cast<int>(tl_q_mean.size()) < HD) tl_q_mean.resize(static_cast<size_t>(HD));
                            const float inv_B = 1.0f / static_cast<float>(std::max(1, B));
                            for (int q = 0; q < 16; ++q) {
                                std::memset(tl_q_mean.data(), 0, static_cast<size_t>(HD) * sizeof(float));
                                const size_t q_off = static_cast<size_t>(h_kv_base + q) * static_cast<size_t>(HD);
                                for (int t = 0; t < B; ++t) {
                                    const float * qt = bq_.data() + static_cast<size_t>(t) * q_dim + q_off;
                                    for (int d = 0; d < HD; ++d) tl_q_mean[static_cast<size_t>(d)] += qt[d];
                                }
                                for (int d = 0; d < HD; ++d) tl_q_mean[static_cast<size_t>(d)] *= inv_B;
                                binkv_encode_query_q8(tl_q_mean.data(), HD, tl_q_bk[static_cast<size_t>(q)], opts_.kv_binkv_q4);
                            }
                            const bool ok_sel = binkv_select_topk_blocks16_group_parallel(
                                bk.head_bits(kvh), bk.head_meta(kvh),
                                tl_q_bk.data(), 16, HD, bnw, pos_, bk_k, as, pool_);
                            if (!ok_sel) {
                                as.resize(static_cast<size_t>(pos_));
                                for (int s = 0; s < pos_; ++s) as[static_cast<size_t>(s)] = s;
                            }
                        } else {
                            std::vector<int> one_sel;
                            static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                            if (tl_q_bk.size() < 16u) tl_q_bk.resize(16u);
                            for (int t = 0; t < B; ++t) {
                                const float * qt = bq_.data() + static_cast<size_t>(t) * q_dim;
                                for (int q = 0; q < 16; ++q) {
                                    binkv_encode_query_q8(qt + static_cast<size_t>(h_kv_base + q) * HD, HD,
                                                          tl_q_bk[static_cast<size_t>(q)], opts_.kv_binkv_q4);
                                }
                                const bool ok_sel = binkv_select_topk_tokens_group(
                                    bk.head_bits(kvh), bk.head_meta(kvh),
                                    tl_q_bk.data(), 16, HD, bnw, pos_, bk_k, one_sel);
                                if (ok_sel) as.insert(as.end(), one_sel.begin(), one_sel.end());
                            }
                            if (!as.empty()) {
                                std::sort(as.begin(), as.end());
                                as.erase(std::unique(as.begin(), as.end()), as.end());
                            } else {
                                as.resize(static_cast<size_t>(pos_));
                                for (int s = 0; s < pos_; ++s) as[static_cast<size_t>(s)] = s;
                            }
                        }
                    } else {
                        as.resize(static_cast<size_t>(pos_));
                        for (int s = 0; s < pos_; ++s) as[static_cast<size_t>(s)] = s;
                    }
                }
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    const auto & as = attend_s_kvh[static_cast<size_t>(kvh)];
                    mflash_add_tok_blocks(as.data(), static_cast<int>(as.size()), ep, mflash_req_blks_);
                }
                mflash_add_block_range(pos_ >> MFlashKvStore::kBlockShift,
                                       ((pos_ + B - 1) >> MFlashKvStore::kBlockShift) + 1,
                                       ep, mflash_req_blks_);

                const int n_splits = 2;
                struct PartialGqa16 {
                    alignas(64) float acc[8][16][128];
                    float m[8][16];
                    float se[8][16];
                };
                std::vector<PartialGqa16> parts(static_cast<size_t>(NKV * n_splits));
                auto run_split_tid = [&](int tid, bool already_resident) {
                    const int kvh = tid / n_splits;
                    const int sp  = tid % n_splits;
                    const auto & attend_s = attend_s_kvh[static_cast<size_t>(kvh)];
                    const int n_past = static_cast<int>(attend_s.size());
                    const int mid_p = n_past / 2;
                    const int p_beg = (sp == 0) ? 0 : mid_p;
                    const int p_end = (sp == 0) ? mid_p : n_past;
                    const int h_kv_base = kvh * 16;
                    auto & pt = parts[static_cast<size_t>(tid)];
                    const BlockQ8_0 * qq[8][16];
                    const float * dq[8][16];
                    for (int t = 0; t < B; ++t) {
                        const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t) * q_nb_tok;
                        const float * dq_tok = b_attn_q_dq_.data() + static_cast<size_t>(t) * q_nb_tok;
                        for (int q = 0; q < 16; ++q) {
                            qq[t][q] = qq_tok + static_cast<size_t>(h_kv_base + q) * nb_d;
                            dq[t][q] = dq_tok + static_cast<size_t>(h_kv_base + q) * nb_d;
                            std::memset(pt.acc[t][q], 0, static_cast<size_t>(HD) * sizeof(float));
                            pt.m[t][q] = -1e30f;
                            pt.se[t][q] = 0.0f;
                        }
                    }
                    auto attend_one = [&](int s, uint8_t tmask) {
                        const void * ks_raw  = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                        const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                        const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                        for (int t = 0; t < B; ++t) {
                            if ((tmask & static_cast<uint8_t>(1u << t)) == 0u) continue;
                            for (int g = 0; g < 4; ++g) {
                                const int qb = g * 4;
                                float sc[4];
                                if (k_q4) {
                                    dot_q4_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ4_0 *>(ks_raw),
                                                        qq[t][qb + 0], qq[t][qb + 1], qq[t][qb + 2], qq[t][qb + 3],
                                                        dq[t][qb + 0], dq[t][qb + 1], dq[t][qb + 2], dq[t][qb + 3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                } else {
                                    dot_q8_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ8_0 *>(ks_raw),
                                                        qq[t][qb + 0], qq[t][qb + 1], qq[t][qb + 2], qq[t][qb + 3],
                                                        dq[t][qb + 0], dq[t][qb + 1], dq[t][qb + 2], dq[t][qb + 3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                }
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    const int qi = qb + q;
                                    if (sc[q] > pt.m[t][qi]) {
                                        const float rs = fast_exp_neg(pt.m[t][qi] - sc[q]);
                                        pt.se[t][qi] = pt.se[t][qi] * rs + 1.0f;
                                        for (int i = 0; i < HD; ++i) pt.acc[t][qi][i] *= rs;
                                        pt.m[t][qi] = sc[q];
                                        w[q] = 1.0f;
                                    } else if (sc[q] > pt.m[t][qi] - 14.0f) {
                                        w[q] = fast_exp_neg(sc[q] - pt.m[t][qi]);
                                        pt.se[t][qi] += w[q];
                                    } else {
                                        w[q] = 0.0f;
                                    }
                                }
                                if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                    if (v_q4) accum_q4_0_v_4q(nb_d, pt.acc[t][qb + 0], pt.acc[t][qb + 1],
                                                              pt.acc[t][qb + 2], pt.acc[t][qb + 3], vs4, w[0], w[1], w[2], w[3]);
                                    else      accum_q8_0_v_4q(nb_d, pt.acc[t][qb + 0], pt.acc[t][qb + 1],
                                                              pt.acc[t][qb + 2], pt.acc[t][qb + 3], vs8, w[0], w[1], w[2], w[3]);
                                }
                            }
                        }
                    };
                    const uint8_t all_mask = static_cast<uint8_t>((1u << B) - 1u);
                    if (already_resident) {
                        for (int pi = p_beg; pi < p_end; ++pi) attend_one(attend_s[static_cast<size_t>(pi)], all_mask);
                        if (sp == 1) {
                            for (int dt = 0; dt < B; ++dt) {
                                uint8_t tm = 0u;
                                for (int t = dt; t < B; ++t) {
                                    if ((spec_tree_anc_mask_[t] & (1ULL << dt)) != 0ULL) tm |= static_cast<uint8_t>(1u << t);
                                }
                                if (tm != 0u) attend_one(pos_ + dt, tm);
                            }
                        }
                    } else {
                        if (p_end > p_beg) {
                            mflash_for_each_token_slice(l, attend_s.data() + p_beg, p_end - p_beg, max_hot_blks,
                                [&](int i0, int i1) {
                                    for (int i = i0; i < i1; ++i) attend_one(attend_s[static_cast<size_t>(p_beg + i)], all_mask);
                                });
                        }
                        if (sp == 1) {
                            kv_mflash_.prefetch_block_range(l, pos_ >> MFlashKvStore::kBlockShift,
                                                            ((pos_ + B - 1) >> MFlashKvStore::kBlockShift) + 1, pool_);
                            for (int dt = 0; dt < B; ++dt) {
                                uint8_t tm = 0u;
                                for (int t = dt; t < B; ++t) {
                                    if ((spec_tree_anc_mask_[t] & (1ULL << dt)) != 0ULL) tm |= static_cast<uint8_t>(1u << t);
                                }
                                if (tm != 0u) attend_one(pos_ + dt, tm);
                            }
                        }
                    }
                };
                if (static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                    if (!mflash_req_blks_.empty()) {
                        kv_mflash_.prefetch_blocks(l, mflash_req_blks_.data(),
                                                   static_cast<int>(mflash_req_blks_.size()), pool_);
                    }
                    pool_->parallel_steal(NKV * n_splits, 1, [&](int t0, int t1) {
                        for (int tid = t0; tid < t1; ++tid) run_split_tid(tid, true);
                    });
                } else {
                    for (int tid = 0; tid < NKV * n_splits; ++tid) run_split_tid(tid, false);
                }
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    const int h_kv_base = kvh * 16;
                    const auto & p0 = parts[static_cast<size_t>(kvh * 2 + 0)];
                    const auto & p1 = parts[static_cast<size_t>(kvh * 2 + 1)];
                    for (int t = 0; t < B; ++t) {
                        const float * g_tok = bgate_.data() + static_cast<size_t>(t) * q_dim;
                        float * out_tok = baout_.data() + static_cast<size_t>(t) * q_dim;
                        for (int q = 0; q < 16; ++q) {
                            const float m_max = std::max(p0.m[t][q], p1.m[t][q]);
                            const float s0 = (p0.se[t][q] > 0.0f) ? fast_exp_neg(p0.m[t][q] - m_max) : 0.0f;
                            const float s1 = (p1.se[t][q] > 0.0f) ? fast_exp_neg(p1.m[t][q] - m_max) : 0.0f;
                            const float inv_e = 1.0f / std::max(p0.se[t][q] * s0 + p1.se[t][q] * s1, 1e-12f);
                            float * oh = out_tok + static_cast<size_t>(h_kv_base + q) * HD;
                            const float * gh = g_tok + static_cast<size_t>(h_kv_base + q) * HD;
                            for (int i = 0; i < HD; ++i) oh[i] = p0.acc[t][q][i] * s0 + p1.acc[t][q][i] * s1;
                            finalize_attn_head_online(oh, gh, inv_e, HD);
                        }
                    }
                }
            } else if (spec_tree_mode_ && B >= 2 && B <= 8 && B <= spec_tree_B_) {
                // Sub-path 2: General SpecTree (B <= 8)
                const bool do_bk_tree = (use_binkv_batch && pos_ >= binkv_min_seq);
                if (static_cast<int>(mflash_step_sel_.size()) < n_groups) mflash_step_sel_.resize(static_cast<size_t>(n_groups));
                mflash_step_sel_ok_.assign(static_cast<size_t>(n_groups), 0u);
                if (do_bk_tree) {
                    const auto & bk = k_binkv_[static_cast<size_t>(l)];
                    const int bnw = bk.n_words;
                    pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                        static thread_local std::vector<int> tl_one;
                        static thread_local BinKvQueryQ8 q_bk[4];
                        for (int gr = g0; gr < g1; ++gr) {
                            const int hbase = gr * 4;
                            const int kvh = hbase / gqa_ratio;
                            auto & uni = mflash_step_sel_[static_cast<size_t>(gr)];
                            uni.clear();
                            for (int t = 0; t < B; ++t) {
                                const float * qt = bq_.data() + static_cast<size_t>(t) * q_dim;
                                for (int q = 0; q < 4; ++q) {
                                    binkv_encode_query_q8(qt + static_cast<size_t>(hbase + q) * HD, HD,
                                                          q_bk[q], opts_.kv_binkv_q4);
                                }
                                const bool ok_sel = mflash_blk_select_
                                    ? binkv_select_topk_blocks16_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                       q_bk, 4, HD, bnw, pos_, bk_k, tl_one)
                                    : binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                     q_bk, 4, HD, bnw, pos_, bk_k, tl_one);
                                if (ok_sel) uni.insert(uni.end(), tl_one.begin(), tl_one.end());
                            }
                            if (!uni.empty()) {
                                std::sort(uni.begin(), uni.end());
                                uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
                                mflash_step_sel_ok_[static_cast<size_t>(gr)] = 1u;
                            }
                        }
                    });
                }
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                bool fits_one = true;
                for (int gr = 0; gr < n_groups && fits_one; ++gr) {
                    if (mflash_step_sel_ok_[static_cast<size_t>(gr)]) {
                        const auto & uni = mflash_step_sel_[static_cast<size_t>(gr)];
                        mflash_add_tok_blocks(uni.data(), static_cast<int>(uni.size()), ep, mflash_req_blks_);
                    } else if (pos_ > 0) {
                        mflash_add_block_range(0, ((pos_ - 1) >> MFlashKvStore::kBlockShift) + 1, ep, mflash_req_blks_);
                    }
                    if (static_cast<int>(mflash_req_blks_.size()) > max_hot_blks) fits_one = false;
                }
                if (fits_one) {
                    mflash_add_block_range(pos_ >> MFlashKvStore::kBlockShift,
                                           ((pos_ + B - 1) >> MFlashKvStore::kBlockShift) + 1,
                                           ep, mflash_req_blks_);
                    if (static_cast<int>(mflash_req_blks_.size()) > max_hot_blks) fits_one = false;
                }
                auto run_tree_gr = [&](int gr, bool already_resident) {
                    const int hbase = gr * 4;
                    const int kvh = hbase / gqa_ratio;
                    const BlockQ8_0 * qq[8][4];
                    const float * dq[8][4];
                    const float * gh[8][4];
                    float * oh[8][4];
                    float m[8][4];
                    float se[8][4];
                    for (int t = 0; t < B; ++t) {
                        const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t) * q_nb_tok;
                        const float * dq_tok = b_attn_q_dq_.data() + static_cast<size_t>(t) * q_nb_tok;
                        const float * g_tok = bgate_.data() + static_cast<size_t>(t) * q_dim;
                        for (int q = 0; q < 4; ++q) {
                            qq[t][q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                            dq[t][q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                            gh[t][q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                            oh[t][q] = baout_.data() + static_cast<size_t>(t) * q_dim + static_cast<size_t>(hbase + q) * HD;
                            std::memset(oh[t][q], 0, static_cast<size_t>(HD) * sizeof(float));
                            m[t][q] = -1e30f;
                            se[t][q] = 0.0f;
                        }
                    }
                    auto attend_s_mask = [&](int s, uint8_t tmask) {
                        const void * ks_raw  = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                        const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                        const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                        for (int t = 0; t < B; ++t) {
                            if ((tmask & static_cast<uint8_t>(1u << t)) == 0u) continue;
                            float sc[4];
                            if (k_q4) {
                                dot_q4_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ4_0 *>(ks_raw),
                                                    qq[t][0], qq[t][1], qq[t][2], qq[t][3],
                                                    dq[t][0], dq[t][1], dq[t][2], dq[t][3],
                                                    sc[0], sc[1], sc[2], sc[3]);
                            } else {
                                dot_q8_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ8_0 *>(ks_raw),
                                                    qq[t][0], qq[t][1], qq[t][2], qq[t][3],
                                                    dq[t][0], dq[t][1], dq[t][2], dq[t][3],
                                                    sc[0], sc[1], sc[2], sc[3]);
                            }
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[t][q]) {
                                    const float rs = fast_exp_neg(m[t][q] - sc[q]);
                                    se[t][q] = se[t][q] * rs + 1.0f;
                                    for (int i = 0; i < HD; ++i) oh[t][q][i] *= rs;
                                    m[t][q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[t][q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[t][q]);
                                    se[t][q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                if (v_q4) accum_q4_0_v_4q(nb_d, oh[t][0], oh[t][1], oh[t][2], oh[t][3], vs4, w[0], w[1], w[2], w[3]);
                                else      accum_q8_0_v_4q(nb_d, oh[t][0], oh[t][1], oh[t][2], oh[t][3], vs8, w[0], w[1], w[2], w[3]);
                            }
                        }
                    };
                    const uint8_t all_mask = static_cast<uint8_t>((1u << B) - 1u);
                    if (already_resident) {
                        if (mflash_step_sel_ok_[static_cast<size_t>(gr)]) {
                            for (int s : mflash_step_sel_[static_cast<size_t>(gr)]) attend_s_mask(s, all_mask);
                        } else {
                            for (int s = 0; s < pos_; ++s) attend_s_mask(s, all_mask);
                        }
                        for (int dt = 0; dt < B; ++dt) {
                            uint8_t tm = 0u;
                            for (int t = dt; t < B; ++t) {
                                if ((spec_tree_anc_mask_[t] & (1ULL << dt)) != 0ULL) tm |= static_cast<uint8_t>(1u << t);
                            }
                            if (tm != 0u) attend_s_mask(pos_ + dt, tm);
                        }
                    } else {
                        if (mflash_step_sel_ok_[static_cast<size_t>(gr)]) {
                            const auto & uni = mflash_step_sel_[static_cast<size_t>(gr)];
                            mflash_for_each_token_slice(l, uni.data(), static_cast<int>(uni.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_s_mask(uni[static_cast<size_t>(i)], all_mask); });
                        } else {
                            const int n_blks_p = (pos_ + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                            for (int b0 = 0; b0 < n_blks_p; b0 += max_hot_blks) {
                                const int b1 = std::min(n_blks_p, b0 + max_hot_blks);
                                kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                                const int s0 = b0 << MFlashKvStore::kBlockShift;
                                const int s1 = std::min(pos_, b1 << MFlashKvStore::kBlockShift);
                                for (int s = s0; s < s1; ++s) attend_s_mask(s, all_mask);
                            }
                        }
                        kv_mflash_.prefetch_block_range(l, pos_ >> MFlashKvStore::kBlockShift,
                                                        ((pos_ + B - 1) >> MFlashKvStore::kBlockShift) + 1, pool_);
                        for (int dt = 0; dt < B; ++dt) {
                            uint8_t tm = 0u;
                            for (int t = dt; t < B; ++t) {
                                if ((spec_tree_anc_mask_[t] & (1ULL << dt)) != 0ULL) tm |= static_cast<uint8_t>(1u << t);
                            }
                            if (tm != 0u) attend_s_mask(pos_ + dt, tm);
                        }
                    }
                    for (int t = 0; t < B; ++t) {
                        for (int q = 0; q < 4; ++q) {
                            finalize_attn_head_online(oh[t][q], gh[t][q], 1.0f / std::max(se[t][q], 1e-12f), HD);
                        }
                    }
                };
                if (fits_one) {
                    if (!mflash_req_blks_.empty()) {
                        kv_mflash_.prefetch_blocks(l, mflash_req_blks_.data(),
                                                   static_cast<int>(mflash_req_blks_.size()), pool_);
                    }
                    pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                        for (int gr = g0; gr < g1; ++gr) run_tree_gr(gr, true);
                    });
                } else {
                    for (int gr = 0; gr < n_groups; ++gr) run_tree_gr(gr, false);
                }
            } else if (B >= 8 && !spec_tree_mode_ && !use_binkv_batch && !use_binkv_prefill) {
                // Sub-path 3: Tiled-8Q Dense Prefill (0-ULP bit-exact!)
                constexpr int kBR = 8;
                const int n_t_tiles = (B + kBR - 1) / kBR;
                const int total_kv = pos_ + B;
                const int n_blks_all = (total_kv + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;

                if (n_blks_all <= max_hot_blks) {
                    kv_mflash_.prefetch_block_range(l, 0, n_blks_all, pool_);
                    pool_->parallel_steal(n_t_tiles * n_groups, 1, [&](int idx0, int idx1) {
                        const BlockQ8_0 * qq[kBR][4];
                        const float * dq[kBR][4];
                        const float * gh[kBR][4];
                        float * oh[kBR][4];
                        float m[kBR][4];
                        float se[kBR][4];
                        for (int idx = idx0; idx < idx1; ++idx) {
                            const int t_tile = idx / n_groups;
                            const int gr     = idx % n_groups;
                            const int t_base = t_tile * kBR;
                            const int nb     = std::min(kBR, B - t_base);
                            const int hbase  = gr * 4;
                            const int kvh    = hbase / gqa_ratio;
                            for (int dt = 0; dt < nb; ++dt) {
                                const int t_tok = t_base + dt;
                                const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                                const float * dq_tok     = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                                const float * g_tok      = bgate_.data() + static_cast<size_t>(t_tok) * q_dim;
                                for (int q = 0; q < 4; ++q) {
                                    qq[dt][q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                    dq[dt][q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                    gh[dt][q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                                    oh[dt][q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                                    std::memset(oh[dt][q], 0, static_cast<size_t>(HD) * sizeof(float));
                                    m[dt][q]  = -1e30f;
                                    se[dt][q] = 0.0f;
                                }
                            }
                            const int past_end = pos_ + t_base + 1;
                            const int max_s    = pos_ + t_base + nb;
                            auto attend_dt = [&](int dt, const void * ks_raw, const BlockQ4_0 * vs4, const BlockQ8_0 * vs8) {
                                float sc[4];
                                if (k_q4) {
                                    dot_q4_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ4_0 *>(ks_raw),
                                                        qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                        dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                } else {
                                    dot_q8_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ8_0 *>(ks_raw),
                                                        qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                        dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                }
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    if (sc[q] > m[dt][q]) {
                                        const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                        se[dt][q] = se[dt][q] * rs + 1.0f;
                                        for (int i = 0; i < HD; ++i) oh[dt][q][i] *= rs;
                                        m[dt][q] = sc[q];
                                        w[q] = 1.0f;
                                    } else if (sc[q] > m[dt][q] - 14.0f) {
                                        w[q] = fast_exp_neg(sc[q] - m[dt][q]);
                                        se[dt][q] += w[q];
                                    } else {
                                        w[q] = 0.0f;
                                    }
                                }
                                if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                    if (v_q4) accum_q4_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs4, w[0], w[1], w[2], w[3]);
                                    else      accum_q8_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs8, w[0], w[1], w[2], w[3]);
                                }
                            };
                            for (int s = 0; s < past_end; ++s) {
                                const void * ks_raw   = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                                const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                                const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                                for (int dt = 0; dt < nb; ++dt) attend_dt(dt, ks_raw, vs4, vs8);
                            }
                            for (int s = past_end; s < max_s; ++s) {
                                const void * ks_raw   = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                                const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                                const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                                const int dt_start = s - (pos_ + t_base);
                                for (int dt = dt_start; dt < nb; ++dt) attend_dt(dt, ks_raw, vs4, vs8);
                            }
                            for (int dt = 0; dt < nb; ++dt) {
                                for (int q = 0; q < 4; ++q) {
                                    finalize_attn_head_online(oh[dt][q], gh[dt][q], 1.0f / std::max(se[dt][q], 1e-12f), HD);
                                }
                            }
                        }
                    });
                } else {
                    // Outer KV block tiles for dense prefill exceeding hot_blocks (0-ULP bit-exact!)
                    std::memset(baout_.data(), 0, static_cast<size_t>(B) * static_cast<size_t>(q_dim) * sizeof(float));
                    std::vector<float> all_m(static_cast<size_t>(B * NH), -1e30f);
                    std::vector<float> all_se(static_cast<size_t>(B * NH), 0.0f);
                    for (int b0 = 0; b0 < n_blks_all; b0 += max_hot_blks) {
                        const int b1 = std::min(n_blks_all, b0 + max_hot_blks);
                        kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                        const int s_tile_beg = b0 << MFlashKvStore::kBlockShift;
                        const int s_tile_end = std::min(total_kv, b1 << MFlashKvStore::kBlockShift);
                        pool_->parallel_steal(n_t_tiles * n_groups, 1, [&](int idx0, int idx1) {
                            for (int idx = idx0; idx < idx1; ++idx) {
                                const int t_tile = idx / n_groups;
                                const int gr     = idx % n_groups;
                                const int t_base = t_tile * kBR;
                                const int nb     = std::min(kBR, B - t_base);
                                const int hbase  = gr * 4;
                                const int kvh    = hbase / gqa_ratio;
                                const int max_s  = pos_ + t_base + nb;
                                const int s_end  = std::min(s_tile_end, max_s);
                                if (s_tile_beg >= s_end) continue;
                                for (int s = s_tile_beg; s < s_end; ++s) {
                                    const void * ks_raw   = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                                    const int dt_start = std::max(0, s - (pos_ + t_base));
                                    for (int dt = dt_start; dt < nb; ++dt) {
                                        const int t_tok = t_base + dt;
                                        const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                                        const float * dq_tok     = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                                        float * oh0 = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase) * HD;
                                        float * oh[4] = {oh0, oh0 + HD, oh0 + 2 * HD, oh0 + 3 * HD};
                                        float * mp = all_m.data()  + static_cast<size_t>(t_tok) * NH + hbase;
                                        float * sp = all_se.data() + static_cast<size_t>(t_tok) * NH + hbase;
                                        float sc[4];
                                        if (k_q4) {
                                            dot_q4_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ4_0 *>(ks_raw),
                                                                qq_tok + static_cast<size_t>(hbase + 0) * nb_d,
                                                                qq_tok + static_cast<size_t>(hbase + 1) * nb_d,
                                                                qq_tok + static_cast<size_t>(hbase + 2) * nb_d,
                                                                qq_tok + static_cast<size_t>(hbase + 3) * nb_d,
                                                                dq_tok + static_cast<size_t>(hbase + 0) * nb_d,
                                                                dq_tok + static_cast<size_t>(hbase + 1) * nb_d,
                                                                dq_tok + static_cast<size_t>(hbase + 2) * nb_d,
                                                                dq_tok + static_cast<size_t>(hbase + 3) * nb_d,
                                                                sc[0], sc[1], sc[2], sc[3]);
                                        } else {
                                            dot_q8_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ8_0 *>(ks_raw),
                                                                qq_tok + static_cast<size_t>(hbase + 0) * nb_d,
                                                                qq_tok + static_cast<size_t>(hbase + 1) * nb_d,
                                                                qq_tok + static_cast<size_t>(hbase + 2) * nb_d,
                                                                qq_tok + static_cast<size_t>(hbase + 3) * nb_d,
                                                                dq_tok + static_cast<size_t>(hbase + 0) * nb_d,
                                                                dq_tok + static_cast<size_t>(hbase + 1) * nb_d,
                                                                dq_tok + static_cast<size_t>(hbase + 2) * nb_d,
                                                                dq_tok + static_cast<size_t>(hbase + 3) * nb_d,
                                                                sc[0], sc[1], sc[2], sc[3]);
                                        }
                                        float w[4];
                                        for (int q = 0; q < 4; ++q) {
                                            if (sc[q] > mp[q]) {
                                                const float rs = fast_exp_neg(mp[q] - sc[q]);
                                                sp[q] = sp[q] * rs + 1.0f;
                                                for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                                mp[q] = sc[q];
                                                w[q] = 1.0f;
                                            } else if (sc[q] > mp[q] - 14.0f) {
                                                w[q] = fast_exp_neg(sc[q] - mp[q]);
                                                sp[q] += w[q];
                                            } else {
                                                w[q] = 0.0f;
                                            }
                                        }
                                        if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                            if (v_q4) accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], vs4, w[0], w[1], w[2], w[3]);
                                            else      accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], vs8, w[0], w[1], w[2], w[3]);
                                        }
                                    }
                                }
                            }
                        });
                    }
                    pool_->parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                        for (int idx = idx0; idx < idx1; ++idx) {
                            const int t_tok = idx / n_groups;
                            const int gr    = idx % n_groups;
                            const int hbase = gr * 4;
                            for (int q = 0; q < 4; ++q) {
                                float * oh = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                                const float * gh = bgate_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                                const float se_v = all_se[static_cast<size_t>(t_tok) * NH + hbase + q];
                                finalize_attn_head_online(oh, gh, 1.0f / std::max(se_v, 1e-12f), HD);
                            }
                        }
                    });
                }
            } else if (use_binkv_prefill) {
                // Sub-path 4: Block-16 BinKV Prefill + Tiled-8Q + Exact Last Token (0-ULP bit-exact!)
                constexpr int kBR = 8;
                static_assert((kBinKvPrefillBlk % kBR) == 0, "kBinKvPrefillBlk must be divisible by kBR");
                constexpr int kTilesPerBkBlk = kBinKvPrefillBlk / kBR;
                const int n_t_tiles   = (B + kBR - 1) / kBR;
                const int n_bk_blocks = (B + kBinKvPrefillBlk - 1) / kBinKvPrefillBlk;
                const auto & bk = k_binkv_[static_cast<size_t>(l)];
                const int bnw = bk.n_words;
                const bool need_exact_last = (!use_binkv_spec_blk && exact_last_tok &&
                                              (pos_ + B) >= binkv_min_seq);

                // Step 1: Exact per-group BinKV selection for the final prompt token (t == B - 1)
                if (need_exact_last) {
                    if (static_cast<int>(mflash_step_sel_.size()) < n_groups) mflash_step_sel_.resize(static_cast<size_t>(n_groups));
                    mflash_step_sel_ok_.assign(static_cast<size_t>(n_groups), 0u);
                    const int t_last = B - 1;
                    const int seq_len_last = pos_ + B;
                    const float * q_last = bq_.data() + static_cast<size_t>(t_last) * q_dim;
                    pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                        static thread_local BinKvQueryQ8 q_bk[4];
                        for (int gr = g0; gr < g1; ++gr) {
                            const int hbase = gr * 4;
                            const int kvh = hbase / gqa_ratio;
                            for (int q = 0; q < 4; ++q) {
                                binkv_encode_query_q8(q_last + static_cast<size_t>(hbase + q) * HD,
                                                      HD, q_bk[q], opts_.kv_binkv_q4);
                            }
                            const bool ok_last = mflash_blk_select_
                                ? binkv_select_topk_blocks16_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                   q_bk, 4, HD, bnw, seq_len_last, bk_k,
                                                                   mflash_step_sel_[static_cast<size_t>(gr)])
                                : binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                 q_bk, 4, HD, bnw, seq_len_last, bk_k,
                                                                 mflash_step_sel_[static_cast<size_t>(gr)]);
                            if (ok_last) mflash_step_sel_ok_[static_cast<size_t>(gr)] = 1u;
                        }
                    });
                }

                // Helper: collect blocks needed for shared tokens of one BinKV prefill block `blk_i`
                auto collect_bk_blk = [&](int blk_i, uint32_t ep, std::vector<int> & out) {
                    const int t0_blk = blk_i * kBinKvPrefillBlk;
                    const int t1_blk = std::min(B, t0_blk + kBinKvPrefillBlk);
                    const int t_shared_end = (need_exact_last && t1_blk == B) ? (t1_blk - 1) : t1_blk;
                    if (t_shared_end <= t0_blk) return;
                    for (int kvh = 0; kvh < NKV; ++kvh) {
                        const int bk_slot = blk_i * NKV + kvh;
                        if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                            const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                            mflash_add_tok_blocks(sel_past.data(), static_cast<int>(sel_past.size()), ep, out);
                            mflash_add_block_range((pos_ + t0_blk) >> MFlashKvStore::kBlockShift,
                                                   ((pos_ + t_shared_end - 1) >> MFlashKvStore::kBlockShift) + 1,
                                                   ep, out);
                        } else {
                            mflash_add_block_range(0, ((pos_ + t_shared_end - 1) >> MFlashKvStore::kBlockShift) + 1, ep, out);
                        }
                    }
                };

                // Step 2: Greedily pack consecutive BinKV blocks whose unique KV blocks fit in max_hot_blks
                std::vector<int> probe_blks;
                for (int blk_start = 0; blk_start < n_bk_blocks; ) {
                    const uint32_t ep = mflash_next_seen_epoch();
                    mflash_req_blks_.clear();
                    collect_bk_blk(blk_start, ep, mflash_req_blks_);

                    if (static_cast<int>(mflash_req_blks_.size()) > max_hot_blks) {
                        // Overflow fallback for single BinKV block (tiny hot_blocks or long dense prefix)
                        const int tile_beg = blk_start * kTilesPerBkBlk;
                        const int tile_end = std::min(n_t_tiles, tile_beg + kTilesPerBkBlk);
                        for (int t_tile = tile_beg; t_tile < tile_end; ++t_tile) {
                            const int t_base = t_tile * kBR;
                            const int nb = std::min(kBR, B - t_base);
                            const int nb_shared = (need_exact_last && (t_base + nb == B)) ? (nb - 1) : nb;
                            if (nb_shared <= 0) continue;
                            const int t0_blk = blk_start * kBinKvPrefillBlk;
                            const int past_end = pos_ + t_base + 1;
                            const int max_s_shared = pos_ + t_base + nb_shared;

                            for (int gr = 0; gr < n_groups; ++gr) {
                                const int hbase = gr * 4;
                                const int kvh = hbase / gqa_ratio;
                                const int bk_slot = blk_start * NKV + kvh;
                                const BlockQ8_0 * qq[kBR][4];
                                const float * dq[kBR][4];
                                const float * gh[kBR][4];
                                float * oh[kBR][4];
                                float m[kBR][4];
                                float se[kBR][4];
                                for (int dt = 0; dt < nb_shared; ++dt) {
                                    const int t_tok = t_base + dt;
                                    const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                                    const float * dq_tok     = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                                    const float * g_tok      = bgate_.data() + static_cast<size_t>(t_tok) * q_dim;
                                    for (int q = 0; q < 4; ++q) {
                                        qq[dt][q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                        dq[dt][q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                        gh[dt][q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                                        oh[dt][q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                                        std::memset(oh[dt][q], 0, static_cast<size_t>(HD) * sizeof(float));
                                        m[dt][q]  = -1e30f;
                                        se[dt][q] = 0.0f;
                                    }
                                }
                                auto attend_dt = [&](int dt, const void * ks_raw, const BlockQ4_0 * vs4, const BlockQ8_0 * vs8) {
                                    float sc[4];
                                    if (k_q4) {
                                        dot_q4_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ4_0 *>(ks_raw),
                                                            qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                            dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3],
                                                            sc[0], sc[1], sc[2], sc[3]);
                                    } else {
                                        dot_q8_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ8_0 *>(ks_raw),
                                                            qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                            dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3],
                                                            sc[0], sc[1], sc[2], sc[3]);
                                    }
                                    float w[4];
                                    for (int q = 0; q < 4; ++q) {
                                        if (sc[q] > m[dt][q]) {
                                            const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                            se[dt][q] = se[dt][q] * rs + 1.0f;
                                            for (int i = 0; i < HD; ++i) oh[dt][q][i] *= rs;
                                            m[dt][q] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > m[dt][q] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - m[dt][q]);
                                            se[dt][q] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                        if (v_q4) accum_q4_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs4, w[0], w[1], w[2], w[3]);
                                        else      accum_q8_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs8, w[0], w[1], w[2], w[3]);
                                    }
                                };
                                auto attend_s_shared = [&](int s) {
                                    const void * ks_raw   = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                                    const int dt_start = (s < past_end) ? 0 : (s - (pos_ + t_base));
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, ks_raw, vs4, vs8);
                                };
                                if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                    const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                    mflash_for_each_token_slice(l, sel_past.data(), static_cast<int>(sel_past.size()), max_hot_blks,
                                        [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_s_shared(sel_past[static_cast<size_t>(i)]); });
                                    const int blk_past_end = pos_ + t0_blk;
                                    const int b_lo = blk_past_end >> MFlashKvStore::kBlockShift;
                                    const int b_hi = (max_s_shared + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                                    for (int b0 = b_lo; b0 < b_hi; b0 += max_hot_blks) {
                                        const int b1 = std::min(b_hi, b0 + max_hot_blks);
                                        kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                                        const int s0 = std::max(blk_past_end, b0 << MFlashKvStore::kBlockShift);
                                        const int s1 = std::min(max_s_shared, b1 << MFlashKvStore::kBlockShift);
                                        for (int s = s0; s < s1; ++s) attend_s_shared(s);
                                    }
                                } else {
                                    const int b_hi = (max_s_shared + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                                    for (int b0 = 0; b0 < b_hi; b0 += max_hot_blks) {
                                        const int b1 = std::min(b_hi, b0 + max_hot_blks);
                                        kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                                        const int s0 = b0 << MFlashKvStore::kBlockShift;
                                        const int s1 = std::min(max_s_shared, b1 << MFlashKvStore::kBlockShift);
                                        for (int s = s0; s < s1; ++s) attend_s_shared(s);
                                    }
                                }
                                for (int dt = 0; dt < nb_shared; ++dt) {
                                    for (int q = 0; q < 4; ++q) {
                                        finalize_attn_head_online(oh[dt][q], gh[dt][q], 1.0f / std::max(se[dt][q], 1e-12f), HD);
                                    }
                                }
                            }
                        }
                        ++blk_start;
                        continue;
                    }

                    int blk_end = blk_start + 1;
                    while (blk_end < n_bk_blocks) {
                        const size_t prev_sz = mflash_req_blks_.size();
                        probe_blks.clear();
                        const int t0_blk = blk_end * kBinKvPrefillBlk;
                        const int t1_blk = std::min(B, t0_blk + kBinKvPrefillBlk);
                        const int t_shared_end = (need_exact_last && t1_blk == B) ? (t1_blk - 1) : t1_blk;
                        if (t_shared_end > t0_blk) {
                            bool overflow = false;
                            const int cap = static_cast<int>(mflash_blk_seen_.size());
                            auto try_add = [&](int b) {
                                if (b < 0 || b >= cap) return;
                                if (mflash_blk_seen_[static_cast<size_t>(b)] == ep) return;
                                mflash_blk_seen_[static_cast<size_t>(b)] = ep;
                                probe_blks.push_back(b);
                                if (static_cast<int>(prev_sz + probe_blks.size()) > max_hot_blks) overflow = true;
                            };
                            for (int kvh = 0; kvh < NKV && !overflow; ++kvh) {
                                const int bk_slot = blk_end * NKV + kvh;
                                if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                    const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                    int prev_b = -1;
                                    for (int s : sel_past) {
                                        const int b = s >> MFlashKvStore::kBlockShift;
                                        if (b != prev_b) { prev_b = b; try_add(b); if (overflow) break; }
                                    }
                                    if (!overflow) {
                                        const int b_lo = (pos_ + t0_blk) >> MFlashKvStore::kBlockShift;
                                        const int b_hi = ((pos_ + t_shared_end - 1) >> MFlashKvStore::kBlockShift) + 1;
                                        for (int b = b_lo; b < b_hi && !overflow; ++b) try_add(b);
                                    }
                                } else {
                                    const int b_hi = ((pos_ + t_shared_end - 1) >> MFlashKvStore::kBlockShift) + 1;
                                    for (int b = 0; b < b_hi && !overflow; ++b) try_add(b);
                                }
                            }
                            if (overflow) {
                                for (int b : probe_blks) mflash_blk_seen_[static_cast<size_t>(b)] = 0u;
                                break;
                            }
                            mflash_req_blks_.insert(mflash_req_blks_.end(), probe_blks.begin(), probe_blks.end());
                        }
                        ++blk_end;
                    }

                    if (!mflash_req_blks_.empty()) {
                        kv_mflash_.prefetch_blocks(l, mflash_req_blks_.data(),
                                                   static_cast<int>(mflash_req_blks_.size()), pool_);
                    }

                    const int tile_beg = blk_start * kTilesPerBkBlk;
                    const int tile_end = std::min(n_t_tiles, blk_end * kTilesPerBkBlk);
                    const int n_tiles_batch = tile_end - tile_beg;
                    pool_->parallel_steal(n_tiles_batch * n_groups, 1, [&](int idx0, int idx1) {
                        const BlockQ8_0 * qq[kBR][4];
                        const float * dq[kBR][4];
                        const float * gh[kBR][4];
                        float * oh[kBR][4];
                        float m[kBR][4];
                        float se[kBR][4];
                        for (int idx = idx0; idx < idx1; ++idx) {
                            const int t_tile = tile_beg + (idx / n_groups);
                            const int gr     = idx % n_groups;
                            const int t_base = t_tile * kBR;
                            const int nb     = std::min(kBR, B - t_base);
                            const int nb_shared = (need_exact_last && (t_base + nb == B)) ? (nb - 1) : nb;
                            if (nb_shared <= 0) continue;
                            const int hbase  = gr * 4;
                            const int kvh    = hbase / gqa_ratio;
                            const int blk_i  = t_base / kBinKvPrefillBlk;
                            const int t0_blk = blk_i * kBinKvPrefillBlk;
                            const int bk_slot = blk_i * NKV + kvh;
                            for (int dt = 0; dt < nb_shared; ++dt) {
                                const int t_tok = t_base + dt;
                                const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                                const float * dq_tok     = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                                const float * g_tok      = bgate_.data() + static_cast<size_t>(t_tok) * q_dim;
                                for (int q = 0; q < 4; ++q) {
                                    qq[dt][q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                    dq[dt][q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                    gh[dt][q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                                    oh[dt][q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                                    std::memset(oh[dt][q], 0, static_cast<size_t>(HD) * sizeof(float));
                                    m[dt][q]  = -1e30f;
                                    se[dt][q] = 0.0f;
                                }
                            }
                            auto attend_dt = [&](int dt, const void * ks_raw, const BlockQ4_0 * vs4, const BlockQ8_0 * vs8) {
                                float sc[4];
                                if (k_q4) {
                                    dot_q4_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ4_0 *>(ks_raw),
                                                        qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                        dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                } else {
                                    dot_q8_0_q8_0_nb_4q(nb_d, static_cast<const BlockQ8_0 *>(ks_raw),
                                                        qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                        dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                }
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    if (sc[q] > m[dt][q]) {
                                        const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                        se[dt][q] = se[dt][q] * rs + 1.0f;
                                        for (int i = 0; i < HD; ++i) oh[dt][q][i] *= rs;
                                        m[dt][q] = sc[q];
                                        w[q] = 1.0f;
                                    } else if (sc[q] > m[dt][q] - 14.0f) {
                                        w[q] = fast_exp_neg(sc[q] - m[dt][q]);
                                        se[dt][q] += w[q];
                                    } else {
                                        w[q] = 0.0f;
                                    }
                                }
                                if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                    if (v_q4) accum_q4_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs4, w[0], w[1], w[2], w[3]);
                                    else      accum_q8_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs8, w[0], w[1], w[2], w[3]);
                                }
                            };
                            const int past_end = pos_ + t_base + 1;
                            const int max_s_shared = pos_ + t_base + nb_shared;
                            if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                for (int s : sel_past) {
                                    const void * ks_raw   = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, ks_raw, vs4, vs8);
                                }
                                const int blk_past_end = pos_ + t0_blk;
                                for (int s = blk_past_end; s < past_end; ++s) {
                                    const void * ks_raw   = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, ks_raw, vs4, vs8);
                                }
                                for (int s = past_end; s < max_s_shared; ++s) {
                                    const void * ks_raw   = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                                    const int dt_start = s - (pos_ + t_base);
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, ks_raw, vs4, vs8);
                                }
                            } else {
                                for (int s = 0; s < past_end; ++s) {
                                    const void * ks_raw   = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, ks_raw, vs4, vs8);
                                }
                                for (int s = past_end; s < max_s_shared; ++s) {
                                    const void * ks_raw   = kv_mflash_.k_raw_ptr_resident(l, s, kvh);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                                    const int dt_start = s - (pos_ + t_base);
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, ks_raw, vs4, vs8);
                                }
                            }
                            for (int dt = 0; dt < nb_shared; ++dt) {
                                for (int q = 0; q < 4; ++q) {
                                    finalize_attn_head_online(oh[dt][q], gh[dt][q], 1.0f / std::max(se[dt][q], 1e-12f), HD);
                                }
                            }
                        }
                    });
                    blk_start = blk_end;
                }

                // Step 3: Exact per-token BinKV on the final answer-generating prompt token (t == B - 1)
                if (need_exact_last) {
                    const int t_last = B - 1;
                    const int seq_len_last = pos_ + B;
                    bool all_ok = true;
                    const uint32_t ep = mflash_next_seen_epoch();
                    mflash_req_blks_.clear();
                    for (int gr = 0; gr < n_groups; ++gr) {
                        if (!mflash_step_sel_ok_[static_cast<size_t>(gr)]) { all_ok = false; break; }
                        const auto & sel = mflash_step_sel_[static_cast<size_t>(gr)];
                        mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
                    }
                    auto run_last_gr = [&](int gr, bool already_resident) {
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_last) * q_nb_tok;
                        const float * dq_tok     = b_attn_q_dq_.data() + static_cast<size_t>(t_last) * q_nb_tok;
                        const float * g_tok      = bgate_.data() + static_cast<size_t>(t_last) * q_dim;
                        const BlockQ8_0 * qq[4];
                        const float * dq[4];
                        const float * gh[4];
                        float * oh[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int q = 0; q < 4; ++q) {
                            qq[q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                            dq[q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                            gh[q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                            oh[q] = baout_.data() + static_cast<size_t>(t_last) * q_dim + static_cast<size_t>(hbase + q) * HD;
                            std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                        }
                        auto attend_s = [&](int s) {
                            const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(l, s, kvh) : nullptr;
                            const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(l, s, kvh);
                            float sc[4];
                            kv_mflash_.dot_k_resident_4q(l, s, kvh, nb_d, qq[0], qq[1], qq[2], qq[3],
                                                         dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                if (v_q4) accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], vs4, w[0], w[1], w[2], w[3]);
                                else      accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], vs8, w[0], w[1], w[2], w[3]);
                            }
                        };
                        if (already_resident) {
                            for (int s : mflash_step_sel_[static_cast<size_t>(gr)]) attend_s(s);
                        } else if (mflash_step_sel_ok_[static_cast<size_t>(gr)]) {
                            const auto & sel = mflash_step_sel_[static_cast<size_t>(gr)];
                            mflash_for_each_token_slice(l, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_s(sel[static_cast<size_t>(i)]); });
                        } else {
                            const int n_blks_last = (seq_len_last + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                            for (int b0 = 0; b0 < n_blks_last; b0 += max_hot_blks) {
                                const int b1 = std::min(n_blks_last, b0 + max_hot_blks);
                                kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                                const int s0 = b0 << MFlashKvStore::kBlockShift;
                                const int s1 = std::min(seq_len_last, b1 << MFlashKvStore::kBlockShift);
                                for (int s = s0; s < s1; ++s) attend_s(s);
                            }
                        }
                        for (int q = 0; q < 4; ++q) {
                            finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                        }
                    };
                    if (all_ok && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                        kv_mflash_.prefetch_blocks(l, mflash_req_blks_.data(),
                                                   static_cast<int>(mflash_req_blks_.size()), pool_);
                        pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                            for (int gr = g0; gr < g1; ++gr) run_last_gr(gr, true);
                        });
                    } else {
                        for (int gr = 0; gr < n_groups; ++gr) run_last_gr(gr, false);
                    }
                }
            } else {
                // Sub-path 5: General GQA-4 batch (B < 8 non-tree, spec_tree B > 8, or use_binkv_batch)
                const int total_tasks = B * n_groups;
                if (static_cast<int>(mflash_batch_sel_.size()) < total_tasks) mflash_batch_sel_.resize(static_cast<size_t>(total_tasks));
                mflash_batch_sel_ok_.assign(static_cast<size_t>(total_tasks), 0u);
                if (use_binkv_batch) {
                    const auto & bk = k_binkv_[static_cast<size_t>(l)];
                    const int bnw = bk.n_words;
                    pool_->parallel_steal(total_tasks, 1, [&](int idx0, int idx1) {
                        static thread_local BinKvQueryQ8 q_bk[4];
                        for (int idx = idx0; idx < idx1; ++idx) {
                            const int t_tok = idx / n_groups;
                            const int gr    = idx % n_groups;
                            const int hbase = gr * 4;
                            const int kvh   = hbase / gqa_ratio;
                            const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                            const int bk_len = tree_m ? pos_ : (pos_ + t_tok + 1);
                            if (bk_len >= binkv_min_seq) {
                                const float * q_tok = bq_.data() + static_cast<size_t>(t_tok) * q_dim;
                                for (int q = 0; q < 4; ++q) {
                                    binkv_encode_query_q8(q_tok + static_cast<size_t>(hbase + q) * HD,
                                                          HD, q_bk[q], opts_.kv_binkv_q4);
                                }
                                const bool ok_b = mflash_blk_select_
                                    ? binkv_select_topk_blocks16_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                       q_bk, 4, HD, bnw, bk_len, bk_k,
                                                                       mflash_batch_sel_[static_cast<size_t>(idx)])
                                    : binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                     q_bk, 4, HD, bnw, bk_len, bk_k,
                                                                     mflash_batch_sel_[static_cast<size_t>(idx)]);
                                if (ok_b) mflash_batch_sel_ok_[static_cast<size_t>(idx)] = 1u;
                            }
                        }
                    });
                }

                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                bool fits_one_shot = true;
                for (int idx = 0; idx < total_tasks && fits_one_shot; ++idx) {
                    const int t_tok = idx / n_groups;
                    const int seq_len = pos_ + t_tok + 1;
                    const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                    if (mflash_batch_sel_ok_[static_cast<size_t>(idx)]) {
                        const auto & sel = mflash_batch_sel_[static_cast<size_t>(idx)];
                        mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
                        if (tree_m && seq_len > pos_) {
                            mflash_add_block_range(pos_ >> MFlashKvStore::kBlockShift,
                                                   ((seq_len - 1) >> MFlashKvStore::kBlockShift) + 1,
                                                   ep, mflash_req_blks_);
                        }
                    } else if (seq_len > 0) {
                        mflash_add_block_range(0, ((seq_len - 1) >> MFlashKvStore::kBlockShift) + 1, ep, mflash_req_blks_);
                    }
                    if (static_cast<int>(mflash_req_blks_.size()) > max_hot_blks) fits_one_shot = false;
                }

                auto run_task = [&](int idx, bool already_resident) {
                    const int t_tok = idx / n_groups;
                    const int gr    = idx % n_groups;
                    const int hbase = gr * 4;
                    const int kvh   = hbase / gqa_ratio;
                    const int seq_len = pos_ + t_tok + 1;
                    const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                    const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;
                    const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                    const float * dq_tok     = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                    const float * g_tok      = bgate_.data() + static_cast<size_t>(t_tok) * q_dim;
                    const BlockQ8_0 * qq[4];
                    const float * dq[4];
                    const float * gh[4];
                    float * oh[4];
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int q = 0; q < 4; ++q) {
                        qq[q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                        dq[q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                        gh[q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                        oh[q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                        std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                    }
                    auto attend_s = [&](int s) {
                        float sc[4];
                        kv_mflash_.dot_k_resident_4q(l, s, kvh, nb_d,
                                                     qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                                     sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                            if (v_q4) accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v4_ptr_resident(l, s, kvh), w[0], w[1], w[2], w[3]);
                            else      accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3], kv_mflash_.v8_ptr_resident(l, s, kvh), w[0], w[1], w[2], w[3]);
                        }
                    };
                    if (already_resident) {
                        if (mflash_batch_sel_ok_[static_cast<size_t>(idx)]) {
                            for (int s : mflash_batch_sel_[static_cast<size_t>(idx)]) attend_s(s);
                            if (tree_m) {
                                for (int s = pos_; s < seq_len; ++s) {
                                    if ((anc_mask & (1ULL << (s - pos_))) == 0ULL) continue;
                                    attend_s(s);
                                }
                            }
                        } else {
                            for (int s = 0; s < seq_len; ++s) {
                                if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                                attend_s(s);
                            }
                        }
                    } else {
                        if (mflash_batch_sel_ok_[static_cast<size_t>(idx)]) {
                            const auto & sel = mflash_batch_sel_[static_cast<size_t>(idx)];
                            mflash_for_each_token_slice(l, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_s(sel[static_cast<size_t>(i)]); });
                            if (tree_m && seq_len > pos_) {
                                kv_mflash_.prefetch_block_range(l, pos_ >> MFlashKvStore::kBlockShift,
                                                                ((seq_len - 1) >> MFlashKvStore::kBlockShift) + 1, pool_);
                                for (int s = pos_; s < seq_len; ++s) {
                                    if ((anc_mask & (1ULL << (s - pos_))) == 0ULL) continue;
                                    attend_s(s);
                                }
                            }
                        } else {
                            const int n_blks_s = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                            for (int b0 = 0; b0 < n_blks_s; b0 += max_hot_blks) {
                                const int b1 = std::min(n_blks_s, b0 + max_hot_blks);
                                kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                                const int s0 = b0 << MFlashKvStore::kBlockShift;
                                const int s1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                                for (int s = s0; s < s1; ++s) {
                                    if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                                    attend_s(s);
                                }
                            }
                        }
                    }
                    for (int q = 0; q < 4; ++q) {
                        finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                    }
                };

                if (fits_one_shot) {
                    if (!mflash_req_blks_.empty()) {
                        kv_mflash_.prefetch_blocks(l, mflash_req_blks_.data(),
                                                   static_cast<int>(mflash_req_blks_.size()), pool_);
                    }
                    pool_->parallel_steal(total_tasks, 1, [&](int idx0, int idx1) {
                        for (int idx = idx0; idx < idx1; ++idx) run_task(idx, true);
                    });
                } else {
                    for (int idx = 0; idx < total_tasks; ++idx) run_task(idx, false);
                }
            }
        } else {
            // Non-GQA-4 general fallback
            for (int t_tok = 0; t_tok < B; ++t_tok) {
                const int seq_len = pos_ + t_tok + 1;
                const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;
                const int n_blks_s = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                for (int h = 0; h < NH; ++h) {
                    const int kvh = h / gqa_ratio;
                    const BlockQ8_0 * qqh = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok + static_cast<size_t>(h) * nb_d;
                    const float * gh = bgate_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                    float * oh = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                    float mv = -1e30f, sv = 0.0f;
                    for (int b0 = 0; b0 < n_blks_s; b0 += max_hot_blks) {
                        const int b1 = std::min(n_blks_s, b0 + max_hot_blks);
                        kv_mflash_.prefetch_block_range(l, b0, b1, pool_);
                        const int s0 = b0 << MFlashKvStore::kBlockShift;
                        const int s1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                        for (int s = s0; s < s1; ++s) {
                            if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                            const float sc = kv_mflash_.dot_k_resident_q8_1r(l, s, kvh, HD, qqh) * scale;
                            float w = 0.0f;
                            if (sc > mv) {
                                const float rs = fast_exp_neg(mv - sc);
                                sv = sv * rs + 1.0f;
                                for (int i = 0; i < HD; ++i) oh[i] *= rs;
                                mv = sc;
                                w = 1.0f;
                            } else if (sc > mv - 14.0f) {
                                w = fast_exp_neg(sc - mv);
                                sv += w;
                            }
                            if (w > 0.0f) {
                                if (v_q4) accum_q4_0_v(oh, kv_mflash_.v4_ptr_resident(l, s, kvh), HD, w);
                                else      accum_q8_0_v(oh, kv_mflash_.v8_ptr_resident(l, s, kvh), HD, w);
                            }
                        }
                    }
                    finalize_attn_head_online(oh, gh, 1.0f / std::max(sv, 1e-12f), HD);
                }
            }
        }
    }

    // Shared Batched RoPE + KV Cache (FP16 / K8V4 / MFlashKV-Edge / PagedKvStore) + GQA + Gated Attention core
    // Consumes bq_, bk_, bv_, bgate_; produces baout_.
    void run_attn_kv_core_batch(int l, int B, bool exact_last_tok = true) {
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int q_dim = NH * HD;
        const int kv_dim = NKV * HD;
        const int nb_d = HD / 32;
        const int kv_nb = NKV * nb_d;

        auto do_rope_kv = [&](int t0, int t1) {
            float cs[128], sn[128];
            for (int t = t0; t < t1; ++t) {
                float * qt = bq_.data() + static_cast<size_t>(t) * q_dim;
                float * kt = bk_.data() + static_cast<size_t>(t) * kv_dim;
                const float * vt = bv_.data() + static_cast<size_t>(t) * kv_dim;
                const int kv_p = pos_ + t;
                const int rope_p = (spec_tree_mode_ && t < spec_tree_B_) ? (pos_ + spec_tree_depth_[t]) : kv_p;
                precompute_rope_cs(rope_p, cs, sn);
                apply_rope_neox_cs(qt, NH,  cs, sn);
                apply_rope_neox_cs(kt, NKV, cs, sn);
                if (!k_binkv_.empty()) {
                    for (int hk = 0; hk < NKV; ++hk) {
                        k_binkv_[l].encode_and_store(kv_p, hk, kt + static_cast<size_t>(hk) * HD);
                    }
                }
                if (!use_paged_kv_ && !use_mflash_kv_) {
                    if (opts_.kv_k4v4 && (HD % 32 == 0)) {
                        quantize_q4_0(kt, k_q4_[l].data() + static_cast<size_t>(kv_p) * kv_nb, kv_dim);
                        quantize_q4_0(vt, v_q4_[l].data() + static_cast<size_t>(kv_p) * kv_nb, kv_dim);
                    } else if (opts_.kv_k8v4 && (HD % 32 == 0)) {
                        quantize_q8_0(kt, k_q8_[l].data() + static_cast<size_t>(kv_p) * kv_nb, kv_dim);
                        quantize_q4_0(vt, v_q4_[l].data() + static_cast<size_t>(kv_p) * kv_nb, kv_dim);
                    } else {
                        uint16_t * kd = k_cache_[l].data() + static_cast<size_t>(kv_p) * kv_dim;
                        uint16_t * vd = v_cache_[l].data() + static_cast<size_t>(kv_p) * kv_dim;
                        for (int i = 0; i < kv_dim; ++i) { kd[i] = fp32_to_fp16(kt[i]); vd[i] = fp32_to_fp16(vt[i]); }
                    }
                }
            }
        };
        if (B >= 8) pool_->parallel_steal(B, 2, do_rope_kv);
        else do_rope_kv(0, B);

        if (use_paged_kv_) {
            // Sequential page allocation + write_kv keeps page-end msync/madvise 100% race-free
            for (int t = 0; t < B; ++t) {
                const int kv_p = pos_ + t;
                kv_paged_.ensure_slot(l, kv_p);
                const float * kt = bk_.data() + static_cast<size_t>(t) * kv_dim;
                const float * vt = bv_.data() + static_cast<size_t>(t) * kv_dim;
                for (int hk = 0; hk < NKV; ++hk) {
                    kv_paged_.write_kv(l, kv_p, hk,
                                       kt + static_cast<size_t>(hk) * HD,
                                       vt + static_cast<size_t>(hk) * HD);
                }
            }
        } else if (use_mflash_kv_) {
            // Sequential block allocation + write keeps Exact-LRU and lazy spill I/O 100% race-free
            for (int t = 0; t < B; ++t) {
                const int kv_p = pos_ + t;
                const int32_t mf_slot = kv_mflash_.prepare_write_token(l, kv_p);
                const float * kt = bk_.data() + static_cast<size_t>(t) * kv_dim;
                const float * vt = bv_.data() + static_cast<size_t>(t) * kv_dim;
                for (int hk = 0; hk < NKV; ++hk) {
                    kv_mflash_.write_kv_in_slot(l, mf_slot, kv_p, hk,
                                                kt + static_cast<size_t>(hk) * HD,
                                                vt + static_cast<size_t>(hk) * HD);
                }
            }
        }

        // Update P1 16-token Quest Min/Max bounding-box landmarks for all newly completed 16-token blocks!
        if (!use_paged_kv_ && !use_mflash_kv_ && opts_.kv_sparse_k > 0 && !k_quest_.empty() && !spec_tree_mode_) {
            int p_start = pos_;
            while ((p_start & 15) != 15) ++p_start;
            const int p_end = pos_ + B;
            const int n_wins = (p_start < p_end) ? ((p_end - 1 - p_start) / 16 + 1) : 0;
            if (n_wins >= 16) {
                pool_->parallel_steal(n_wins, 4, [&](int w0, int w1) {
                    for (int wi = w0; wi < w1; ++wi) update_k_idx_window(l, p_start + wi * 16);
                });
            } else {
                for (int wi = 0; wi < n_wins; ++wi) update_k_idx_window(l, p_start + wi * 16);
            }
        }

        // Batched Attention: PagedKvStore OR MFlashKV-Edge OR K8V4 (Dense / Tiled-8Q / BinKV-Blk16 / BinKV / Quest) OR FP16
        const int gqa_ratio = NH / NKV;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const bool can_gqa4 = ((gqa_ratio & 3) == 0 && HD <= 256);
        const int bk_k = binkv_layer_k(l);
        const bool has_binkv_sparse = (!k_binkv_.empty() && bk_k > 0);
        const bool use_binkv_spec_blk = (has_binkv_sparse && !spec_tree_mode_ && can_gqa4 &&
                                         (B >= 2 && B <= 16) && (spec_recording_ || B < 16) &&
                                         pos_ > std::max(bk_k + 300, kBinKvSink + kBinKvLocal + bk_k));
        const bool use_binkv_prefill = (has_binkv_sparse && !spec_tree_mode_ && B >= 16 && can_gqa4 &&
                                        (pos_ + B) > (kBinKvSink + kBinKvLocal + bk_k)) || use_binkv_spec_blk;
        const bool use_binkv_batch = (has_binkv_sparse && !use_binkv_prefill && (spec_tree_mode_ || B < 16));
        const bool want_batch_q8 = use_paged_kv_ || use_mflash_kv_ || (opts_.kv_k8v4 && (HD % 32 == 0)) ||
                                   (can_gqa4 && opts_.kv_sparse_k > 0);
        const size_t q_nb_tok = static_cast<size_t>(NH) * static_cast<size_t>(std::max(1, nb_d));
        if (want_batch_q8) {
            if (b_attn_q_q8_.size() < static_cast<size_t>(B) * q_nb_tok) {
                b_attn_q_q8_.resize(static_cast<size_t>(B) * q_nb_tok);
                b_attn_q_dq_.resize(static_cast<size_t>(B) * q_nb_tok);
            }
            if (static_cast<int>(b_msa2_sel_.size()) < B * NKV) b_msa2_sel_.resize(static_cast<size_t>(B * NKV));
            b_msa2_active_.assign(static_cast<size_t>(B), 0u);
            auto quant_tok = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    BlockQ8_0 * qq_t = b_attn_q_q8_.data() + static_cast<size_t>(t) * q_nb_tok;
                    float * dq_t = b_attn_q_dq_.data() + static_cast<size_t>(t) * q_nb_tok;
                    quantize_q_heads_scaled(bq_.data() + static_cast<size_t>(t) * q_dim, qq_t, dq_t, scale);
                }
            };
            if (B >= 4) pool_->parallel_steal(B, 1, quant_tok);
            else quant_tok(0, B);

            // Quest Rule 2: build 100% exact KV cache during prefill (B >= 16); apply per-token Softmax-Calibrated Quest-256 on decode/spec verify (B < 16)!
            // Selecting per token (n_toks=1) gives 100% bit-exact parity between E3-Tree / DFlash2 verify and B=1 decode!
            if (!use_paged_kv_ && !use_mflash_kv_ && can_gqa4 && !use_binkv_prefill && opts_.kv_sparse_k > 0 && !k_quest_.empty() && l >= 2 && B < 16) {
                auto sel_tok = [&](int t0, int t1) {
                    static thread_local std::vector<uint32_t> tl_packed;
                    for (int t = t0; t < t1; ++t) {
                        const int seq_len_t = spec_tree_mode_ ? pos_ : (pos_ + t + 1);
                        if (seq_len_t <= 0) continue;
                        bool active = true;
                        for (int kvh = 0; kvh < NKV; ++kvh) {
                            if (!select_msa2_blocks_kvh(l, seq_len_t,
                                                        bq_.data() + static_cast<size_t>(t) * q_dim, 1, kvh,
                                                        tl_packed, b_msa2_sel_[static_cast<size_t>(t * NKV + kvh)], /*use_pool=*/false)) {
                                active = false;
                                break;
                            }
                        }
                        if (active) b_msa2_active_[t] = 1u;
                    }
                };
                if (B >= 2) pool_->parallel_steal(B, 1, sel_tok);
                else sel_tok(0, B);
            }
        }

        // Upgrade #4: Stage 1 — Block-16 KV-Head-Shared TARKH-BinKV Prefill Selection!
        // Runs ONE scan per (block_16, kvh) across all `gqa_ratio` block-mean Q-heads (64x fewer calls on MiniCPM5!)
        // selecting strictly-past indices `< pos_ + t0` so every token in [t0..t1) is 100% causal.
        if (use_binkv_prefill) {
            const int n_bk_blocks = (B + kBinKvPrefillBlk - 1) / kBinKvPrefillBlk;
            const int n_slots = n_bk_blocks * NKV;
            if (static_cast<int>(b_binkv_sel_.size()) < n_slots) {
                b_binkv_sel_.resize(static_cast<size_t>(n_slots));
            }
            b_binkv_active_.assign(static_cast<size_t>(n_slots), 0u);
            const auto & bk = k_binkv_[l];
            const int bnw = bk.n_words;
            const bool use_inner_pool = (pool_ != nullptr && pool_->n_threads() > n_slots && pos_ >= 4096);
            auto run_bk_sel = [&](int task0, int task1, ThreadPool * inner_p) {
                for (int task = task0; task < task1; ++task) {
                    const int blk_i = task / NKV;
                    const int kvh   = task % NKV;
                    const int t0    = blk_i * kBinKvPrefillBlk;
                    const int t1    = std::min(B, t0 + kBinKvPrefillBlk);
                    const int nb_b  = t1 - t0;
                    const int bk_len_block = pos_ + t0;
                    const int h_kv_base = kvh * gqa_ratio;
                    auto q_ptr = [&](int dt, int g) -> const float * {
                        return bq_.data() + static_cast<size_t>(t0 + dt) * q_dim + static_cast<size_t>(h_kv_base + g) * HD;
                    };
                    if (binkv_select_block_prefill(bk.head_bits(kvh), bk.head_meta(kvh), q_ptr,
                                                   nb_b, gqa_ratio, HD, bnw, bk_len_block,
                                                   bk_k, opts_.kv_binkv_q4,
                                                   b_binkv_sel_[static_cast<size_t>(task)],
                                                   kBinKvSink, kBinKvLocal, inner_p,
                                                   /*block16_align=*/use_mflash_kv_ && mflash_blk_select_)) {
                        b_binkv_active_[static_cast<size_t>(task)] = 1u;
                    }
                }
            };
            if (use_inner_pool) run_bk_sel(0, n_slots, pool_);
            else if (n_slots >= 2) pool_->parallel_steal(n_slots, 1, [&](int a, int b) { run_bk_sel(a, b, nullptr); });
            else run_bk_sel(0, n_slots, nullptr);
        }

        if (use_paged_kv_) {
            if (can_gqa4) {
                const int n_groups = NH / 4;
                pool_->parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                    for (int idx = idx0; idx < idx1; ++idx) {
                        const int t_tok = idx / n_groups;
                        const int gr = idx % n_groups;
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        const int seq_len = pos_ + t_tok + 1;
                        const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                        const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;
                        const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                        const float * dq_tok = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                        const float * g_tok = bgate_.data() + static_cast<size_t>(t_tok) * q_dim;
                        float * ao_tok = baout_.data() + static_cast<size_t>(t_tok) * q_dim;

                        const BlockQ8_0 * qq[4];
                        const float * dq[4];
                        const float * gh[4];
                        float * oh[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int q = 0; q < 4; ++q) {
                            qq[q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                            dq[q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                            gh[q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                            oh[q] = ao_tok + static_cast<size_t>(hbase + q) * HD;
                            std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                        }
                        auto attend_paged_s = [&](int s) {
                            const int pg = s >> PagedKvStore::kPageShift;
                            const int off = s & PagedKvStore::kPageMask;
                            float sc[4], w[4];
                            if (kv_paged_.is_page_q4(l, pg)) {
                                const BlockQ4_0 * kslot = kv_paged_.k_page_head_q4(l, pg, kvh) + static_cast<size_t>(off) * nb_d;
                                for (int q = 0; q < 4; ++q) {
                                    sc[q] = dot_q4_0_q8_0_1r(HD, kslot, qq[q]) * scale;
                                }
                            } else {
                                dot_q8_0_q8_0_nb_4q(nb_d, kv_paged_.k_page_head(l, pg, kvh) + static_cast<size_t>(off) * nb_d,
                                                    qq[0], qq[1], qq[2], qq[3],
                                                    dq[0], dq[1], dq[2], dq[3],
                                                    sc[0], sc[1], sc[2], sc[3]);
                            }
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                if (kv_paged_.is_page_q4(l, pg)) {
                                    accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                                    kv_paged_.v_page_head_q4(l, pg, kvh) + static_cast<size_t>(off) * nb_d,
                                                    w[0], w[1], w[2], w[3]);
                                } else {
                                    accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                                    kv_paged_.v_page_head(l, pg, kvh) + static_cast<size_t>(off) * nb_d,
                                                    w[0], w[1], w[2], w[3]);
                                }
                            }
                        };
                        bool did_paged_bk = false;
                        if (use_binkv_prefill) {
                            const int bk_k = binkv_layer_k(l);
                            if (!use_binkv_spec_blk && exact_last_tok && t_tok == B - 1 && seq_len > kBinKvSink + kBinKvLocal + bk_k) {
                                static thread_local std::vector<int> tl_sel_p;
                                const auto & bk = k_binkv_[l];
                                const float * qt_bk = bq_.data() + static_cast<size_t>(t_tok) * q_dim;
                                BinKvQueryQ8 q_bk[4];
                                for (int q = 0; q < 4; ++q) {
                                    binkv_encode_query_q8(qt_bk + static_cast<size_t>(hbase + q) * HD, HD, q_bk[q], opts_.kv_binkv_q4);
                                }
                                if (binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                   q_bk, 4, HD, bk.n_words, seq_len, bk_k, tl_sel_p)) {
                                    for (int s : tl_sel_p) attend_paged_s(s);
                                    did_paged_bk = true;
                                }
                            } else {
                                const int blk_i = t_tok / kBinKvPrefillBlk;
                                const int slot = blk_i * NKV + kvh;
                                if (b_binkv_active_[static_cast<size_t>(slot)] != 0u) {
                                    for (int s : b_binkv_sel_[static_cast<size_t>(slot)]) attend_paged_s(s);
                                    const int s_intra_beg = pos_ + blk_i * kBinKvPrefillBlk;
                                    for (int s = s_intra_beg; s < seq_len; ++s) attend_paged_s(s);
                                    did_paged_bk = true;
                                }
                            }
                        }
                        if (!did_paged_bk) {
                        for (int s_base = 0; s_base < seq_len; s_base += PagedKvStore::kPageSize) {
                            const int pg = s_base >> PagedKvStore::kPageShift;
                            const int n_in_pg = std::min(PagedKvStore::kPageSize, seq_len - s_base);
                            if (kv_paged_.is_page_q4(l, pg)) {
                                const BlockQ4_0 * kp = kv_paged_.k_page_head_q4(l, pg, kvh);
                                const BlockQ4_0 * vp = kv_paged_.v_page_head_q4(l, pg, kvh);
                                for (int off = 0; off < n_in_pg; ++off) {
                                    const int s = s_base + off;
                                    if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                                    float sc[4], w[4];
                                    const BlockQ4_0 * kslot = kp + static_cast<size_t>(off) * nb_d;
                                    for (int q = 0; q < 4; ++q) {
                                        sc[q] = dot_q4_0_q8_0_1r(HD, kslot, qq[q]) * scale;
                                        if (sc[q] > m[q]) {
                                            const float rs = fast_exp_neg(m[q] - sc[q]);
                                            se[q] = se[q] * rs + 1.0f;
                                            for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                            m[q] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > m[q] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - m[q]);
                                            se[q] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                        accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                                        vp + static_cast<size_t>(off) * nb_d,
                                                        w[0], w[1], w[2], w[3]);
                                    }
                                }
                            } else {
                                const BlockQ8_0 * kp = kv_paged_.k_page_head(l, pg, kvh);
                                const BlockQ8_0 * vp = kv_paged_.v_page_head(l, pg, kvh);
                                for (int off = 0; off < n_in_pg; ++off) {
                                    const int s = s_base + off;
                                    if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                                    float sc[4], w[4];
                                    dot_q8_0_q8_0_nb_4q(nb_d, kp + static_cast<size_t>(off) * nb_d,
                                                        qq[0], qq[1], qq[2], qq[3],
                                                        dq[0], dq[1], dq[2], dq[3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                    for (int q = 0; q < 4; ++q) {
                                        if (sc[q] > m[q]) {
                                            const float rs = fast_exp_neg(m[q] - sc[q]);
                                            se[q] = se[q] * rs + 1.0f;
                                            for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                            m[q] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > m[q] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - m[q]);
                                            se[q] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                        accum_q8_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                                        vp + static_cast<size_t>(off) * nb_d,
                                                        w[0], w[1], w[2], w[3]);
                                    }
                                }
                            }
                        }
                        }
                        for (int q = 0; q < 4; ++q) {
                            finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                        }
                    }
                });
            } else {
                pool_->parallel_steal(B * NH, 2, [&](int idx0, int idx1) {
                    for (int idx = idx0; idx < idx1; ++idx) {
                        const int t_tok = idx / NH;
                        const int h = idx % NH;
                        const int kvh = h / gqa_ratio;
                        const int seq_len = pos_ + t_tok + 1;
                        const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                        const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;
                        const BlockQ8_0 * qqh = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok + static_cast<size_t>(h) * nb_d;
                        const float * gh = bgate_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                        float * oh = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                        std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                        float mv = -1e30f, sv = 0.0f;
                        for (int s_base = 0; s_base < seq_len; s_base += PagedKvStore::kPageSize) {
                            const int pg = s_base >> PagedKvStore::kPageShift;
                            const int n_in_pg = std::min(PagedKvStore::kPageSize, seq_len - s_base);
                            const bool pg_q4 = kv_paged_.is_page_q4(l, pg);
                            for (int off = 0; off < n_in_pg; ++off) {
                                const int s = s_base + off;
                                if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                                const float sc = pg_q4
                                    ? (dot_q4_0_q8_0_1r(HD, kv_paged_.k_page_head_q4(l, pg, kvh) + static_cast<size_t>(off) * nb_d, qqh) * scale)
                                    : (dot_q8_0_q8_0_1r(HD, kv_paged_.k_page_head(l, pg, kvh) + static_cast<size_t>(off) * nb_d, qqh) * scale);
                                float w = 0.0f;
                                if (sc > mv) {
                                    const float rs = fast_exp_neg(mv - sc);
                                    sv = sv * rs + 1.0f;
                                    for (int i = 0; i < HD; ++i) oh[i] *= rs;
                                    mv = sc;
                                    w = 1.0f;
                                } else if (sc > mv - 14.0f) {
                                    w = fast_exp_neg(sc - mv);
                                    sv += w;
                                }
                                if (w > 0.0f) {
                                    if (pg_q4) accum_q4_0_v(oh, kv_paged_.v_page_head_q4(l, pg, kvh) + static_cast<size_t>(off) * nb_d, HD, w);
                                    else       accum_q8_0_v(oh, kv_paged_.v_page_head(l, pg, kvh) + static_cast<size_t>(off) * nb_d, HD, w);
                                }
                            }
                        }
                        finalize_attn_head_online(oh, gh, 1.0f / std::max(sv, 1e-12f), HD);
                    }
                });
            }
        } else if (use_mflash_kv_) {
            run_attn_kv_core_batch_mflash(l, B, exact_last_tok, gqa_ratio, scale, can_gqa4,
                                          use_binkv_prefill, use_binkv_spec_blk, use_binkv_batch);
        } else if (opts_.kv_k8v4 && (HD % 32 == 0) && can_gqa4) {
            const bool k_q4 = opts_.kv_k4v4;
            const BlockQ8_0 * kq8_base = k_q4 ? nullptr : k_q8_[l].data();
            const BlockQ4_0 * kq4_base = k_q4 ? k_q4_[l].data() : nullptr;
            const BlockQ4_0 * vq4_base = v_q4_[l].data();
            auto dot_k_ram_4q = [&](size_t koff,
                                    const BlockQ8_0 * q0, const BlockQ8_0 * q1, const BlockQ8_0 * q2, const BlockQ8_0 * q3,
                                    const float * d0, const float * d1, const float * d2, const float * d3,
                                    float & s0, float & s1, float & s2, float & s3) {
                if (k_q4) dot_q4_0_q8_0_nb_4q(nb_d, kq4_base + koff, q0, q1, q2, q3, d0, d1, d2, d3, s0, s1, s2, s3);
                else      dot_q8_0_q8_0_nb_4q(nb_d, kq8_base + koff, q0, q1, q2, q3, d0, d1, d2, d3, s0, s1, s2, s3);
            };
            const int n_groups = NH / 4;
            // Tarkh-Turbo v16.6: True GQA=16 (NKV x 2 Flash-Decoding) KV Reuse during SpecTree verify!
            // When pos_ >= 128 and GQA == 16 (MiniCPM5: 32Q/2KV), dispatches NKV*2=4 tasks so EVERY K[s] and V[s]
            // is read ONCE across ALL 16 Q heads x B tree tokens (64 Q-heads per K load = 16x less KV DRAM vs v16.4!).
            if (spec_tree_mode_ && B >= 2 && B <= 8 && B <= spec_tree_B_ &&
                pos_ >= 128 && NKV <= 4 && gqa_ratio == 16 && n_groups == NKV * 4 && HD <= 128) {
                const bool use_bk_tree = (use_binkv_batch && pos_ > kBinKvSink + kBinKvLocal + bk_k);
                const bool use_sp = (!use_bk_tree && b_msa2_active_[0] != 0u);
                const int tail_start = (pos_ / kMsa2Blk) * kMsa2Blk;
                std::vector<std::vector<int>> attend_s_kvh(static_cast<size_t>(NKV));
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    auto & as = attend_s_kvh[static_cast<size_t>(kvh)];
                    if (use_bk_tree) {
                        const auto & bk = k_binkv_[l];
                        const int bnw = bk.n_words;
                        const int h_kv_base = kvh * 16;
                        std::vector<int> one_sel;
                        static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
                        if (tl_q_bk.size() < 16u) tl_q_bk.resize(16u);
                        for (int t = 0; t < B; ++t) {
                            const float * qt = bq_.data() + static_cast<size_t>(t) * q_dim;
                            for (int q = 0; q < 16; ++q) {
                                binkv_encode_query_q8(qt + static_cast<size_t>(h_kv_base + q) * HD, HD, tl_q_bk[static_cast<size_t>(q)], opts_.kv_binkv_q4);
                            }
                            if (binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                               tl_q_bk.data(), 16, HD, bnw, pos_, bk_k, one_sel)) {
                                as.insert(as.end(), one_sel.begin(), one_sel.end());
                            }
                        }
                        if (!as.empty()) {
                            std::sort(as.begin(), as.end());
                            as.erase(std::unique(as.begin(), as.end()), as.end());
                        } else {
                            as.resize(static_cast<size_t>(pos_));
                            for (int s = 0; s < pos_; ++s) as[static_cast<size_t>(s)] = s;
                        }
                    } else if (use_sp) {
                        const auto & blks = b_msa2_sel_[static_cast<size_t>(kvh)];
                        as.reserve(blks.size() * kMsa2Blk + static_cast<size_t>(pos_ - tail_start));
                        for (int blk : blks) {
                            const int s0 = blk * kMsa2Blk;
                            for (int ds = 0; ds < kMsa2Blk; ++ds) as.push_back(s0 + ds);
                        }
                        for (int s = tail_start; s < pos_; ++s) as.push_back(s);
                    } else {
                        as.resize(static_cast<size_t>(pos_));
                        for (int s = 0; s < pos_; ++s) as[static_cast<size_t>(s)] = s;
                    }
                }
                const int n_splits = 2;
                struct PartialGqa16 {
                    alignas(64) float acc[8][16][128];
                    float m[8][16];
                    float se[8][16];
                };
                std::vector<PartialGqa16> parts(static_cast<size_t>(NKV * n_splits));
                pool_->parallel_steal(NKV * n_splits, 1, [&](int t0, int t1) {
                    for (int tid = t0; tid < t1; ++tid) {
                        const int kvh = tid / n_splits;
                        const int sp  = tid % n_splits;
                        const auto & attend_s = attend_s_kvh[static_cast<size_t>(kvh)];
                        const int n_past = static_cast<int>(attend_s.size());
                        const int mid_p = n_past / 2;
                        const int p_beg = (sp == 0) ? 0 : mid_p;
                        const int p_end = (sp == 0) ? mid_p : n_past;
                        const int h_kv_base = kvh * 16;
                        auto & pt = parts[static_cast<size_t>(tid)];
                        const BlockQ8_0 * qq[8][16];
                        const float * dq[8][16];
                        for (int t = 0; t < B; ++t) {
                            const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t) * q_nb_tok;
                            const float * dq_tok = b_attn_q_dq_.data() + static_cast<size_t>(t) * q_nb_tok;
                            for (int q = 0; q < 16; ++q) {
                                qq[t][q] = qq_tok + static_cast<size_t>(h_kv_base + q) * nb_d;
                                dq[t][q] = dq_tok + static_cast<size_t>(h_kv_base + q) * nb_d;
                                std::memset(pt.acc[t][q], 0, static_cast<size_t>(HD) * sizeof(float));
                                pt.m[t][q] = -1e30f;
                                pt.se[t][q] = 0.0f;
                            }
                        }
                        auto attend_one = [&](int s, uint8_t tmask) {
                            const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                            const BlockQ4_0 * vs = vq4_base + koff;
                            for (int t = 0; t < B; ++t) {
                                if ((tmask & static_cast<uint8_t>(1u << t)) == 0u) continue;
                                for (int g = 0; g < 4; ++g) {
                                    const int qb = g * 4;
                                    float sc[4];
                                    dot_k_ram_4q(koff,
                                                 qq[t][qb + 0], qq[t][qb + 1], qq[t][qb + 2], qq[t][qb + 3],
                                                 dq[t][qb + 0], dq[t][qb + 1], dq[t][qb + 2], dq[t][qb + 3],
                                                 sc[0], sc[1], sc[2], sc[3]);
                                    float w[4];
                                    for (int q = 0; q < 4; ++q) {
                                        const int qi = qb + q;
                                        if (sc[q] > pt.m[t][qi]) {
                                            const float rs = fast_exp_neg(pt.m[t][qi] - sc[q]);
                                            pt.se[t][qi] = pt.se[t][qi] * rs + 1.0f;
                                            for (int i = 0; i < HD; ++i) pt.acc[t][qi][i] *= rs;
                                            pt.m[t][qi] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > pt.m[t][qi] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - pt.m[t][qi]);
                                            pt.se[t][qi] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                        accum_q4_0_v_4q(nb_d, pt.acc[t][qb + 0], pt.acc[t][qb + 1],
                                                        pt.acc[t][qb + 2], pt.acc[t][qb + 3], vs, w[0], w[1], w[2], w[3]);
                                    }
                                }
                            }
                        };
                        const uint8_t all_mask = static_cast<uint8_t>((1u << B) - 1u);
                        for (int pi = p_beg; pi < p_end; ++pi) attend_one(attend_s[static_cast<size_t>(pi)], all_mask);
                        if (sp == 1) {
                            for (int dt = 0; dt < B; ++dt) {
                                uint8_t tm = 0u;
                                for (int t = dt; t < B; ++t) {
                                    if ((spec_tree_anc_mask_[t] & (1ULL << dt)) != 0ULL) tm |= static_cast<uint8_t>(1u << t);
                                }
                                if (tm != 0u) attend_one(pos_ + dt, tm);
                            }
                        }
                    }
                });
                // Exact online Flash-Decoding merge across the 2 KV splits!
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    const int h_kv_base = kvh * 16;
                    const auto & p0 = parts[static_cast<size_t>(kvh * 2 + 0)];
                    const auto & p1 = parts[static_cast<size_t>(kvh * 2 + 1)];
                    for (int t = 0; t < B; ++t) {
                        const float * g_tok = bgate_.data() + static_cast<size_t>(t) * q_dim;
                        float * out_tok = baout_.data() + static_cast<size_t>(t) * q_dim;
                        for (int q = 0; q < 16; ++q) {
                            const float m_max = std::max(p0.m[t][q], p1.m[t][q]);
                            const float s0 = (p0.se[t][q] > 0.0f) ? fast_exp_neg(p0.m[t][q] - m_max) : 0.0f;
                            const float s1 = (p1.se[t][q] > 0.0f) ? fast_exp_neg(p1.m[t][q] - m_max) : 0.0f;
                            const float inv_e = 1.0f / std::max(p0.se[t][q] * s0 + p1.se[t][q] * s1, 1e-12f);
                            float * oh = out_tok + static_cast<size_t>(h_kv_base + q) * HD;
                            const float * gh = g_tok + static_cast<size_t>(h_kv_base + q) * HD;
                            for (int i = 0; i < HD; ++i) oh[i] = p0.acc[t][q][i] * s0 + p1.acc[t][q][i] * s1;
                            finalize_attn_head_online(oh, gh, inv_e, HD);
                        }
                    }
                }
            } else if (spec_tree_mode_ && B >= 2 && B <= 8 && B <= spec_tree_B_) {
                const bool any_sp = (b_msa2_active_[0] != 0u);
                const int tail_start = (pos_ / kMsa2Blk) * kMsa2Blk;
                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        const BlockQ8_0 * qq[8][4];
                        const float * dq[8][4];
                        const float * gh[8][4];
                        float * oh[8][4];
                        float m[8][4];
                        float se[8][4];
                        for (int t = 0; t < B; ++t) {
                            const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t) * q_nb_tok;
                            const float * dq_tok = b_attn_q_dq_.data() + static_cast<size_t>(t) * q_nb_tok;
                            const float * g_tok = bgate_.data() + static_cast<size_t>(t) * q_dim;
                            for (int q = 0; q < 4; ++q) {
                                qq[t][q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                dq[t][q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                gh[t][q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                                oh[t][q] = baout_.data() + static_cast<size_t>(t) * q_dim + static_cast<size_t>(hbase + q) * HD;
                                std::memset(oh[t][q], 0, static_cast<size_t>(HD) * sizeof(float));
                                m[t][q] = -1e30f;
                                se[t][q] = 0.0f;
                            }
                        }
                        auto attend_s_mask = [&](int s, uint8_t tmask) {
                            const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                            const BlockQ4_0 * vs = vq4_base + koff;
                            for (int t = 0; t < B; ++t) {
                                if ((tmask & static_cast<uint8_t>(1u << t)) == 0u) continue;
                                float sc[4];
                                dot_k_ram_4q(koff,
                                             qq[t][0], qq[t][1], qq[t][2], qq[t][3],
                                             dq[t][0], dq[t][1], dq[t][2], dq[t][3],
                                             sc[0], sc[1], sc[2], sc[3]);
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    if (sc[q] > m[t][q]) {
                                        const float rs = fast_exp_neg(m[t][q] - sc[q]);
                                        se[t][q] = se[t][q] * rs + 1.0f;
                                        for (int i = 0; i < HD; ++i) oh[t][q][i] *= rs;
                                        m[t][q] = sc[q];
                                        w[q] = 1.0f;
                                    } else if (sc[q] > m[t][q] - 14.0f) {
                                        w[q] = fast_exp_neg(sc[q] - m[t][q]);
                                        se[t][q] += w[q];
                                    } else {
                                        w[q] = 0.0f;
                                    }
                                }
                                if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                    accum_q4_0_v_4q(nb_d, oh[t][0], oh[t][1], oh[t][2], oh[t][3], vs, w[0], w[1], w[2], w[3]);
                                }
                            }
                        };
                        const uint8_t all_mask = static_cast<uint8_t>((1u << B) - 1u);
                        if (use_binkv_batch && pos_ > kBinKvSink + kBinKvLocal + bk_k) {
                            static thread_local std::vector<int> tl_one, tl_uni;
                            tl_uni.clear();
                            const auto & bk = k_binkv_[l];
                            const int bnw = bk.n_words;
                            for (int t = 0; t < B; ++t) {
                                const float * qt = bq_.data() + static_cast<size_t>(t) * q_dim;
                                BinKvQueryQ8 q_bk[4];
                                for (int q = 0; q < 4; ++q) {
                                    binkv_encode_query_q8(qt + static_cast<size_t>(hbase + q) * HD, HD, q_bk[q], opts_.kv_binkv_q4);
                                }
                                if (binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                   q_bk, 4, HD, bnw, pos_, bk_k, tl_one)) {
                                    tl_uni.insert(tl_uni.end(), tl_one.begin(), tl_one.end());
                                }
                            }
                            if (!tl_uni.empty()) {
                                std::sort(tl_uni.begin(), tl_uni.end());
                                tl_uni.erase(std::unique(tl_uni.begin(), tl_uni.end()), tl_uni.end());
                                for (int s : tl_uni) attend_s_mask(s, all_mask);
                            } else {
                                for (int s = 0; s < pos_; ++s) attend_s_mask(s, all_mask);
                            }
                        } else if (!any_sp) {
                            for (int s = 0; s < pos_; ++s) attend_s_mask(s, all_mask);
                        } else {
                            const auto & kvh_blks = b_msa2_sel_[static_cast<size_t>(kvh)];
                            for (int blk : kvh_blks) {
                                const int s0 = blk * kMsa2Blk;
                                for (int ds = 0; ds < kMsa2Blk; ++ds) attend_s_mask(s0 + ds, all_mask);
                            }
                            for (int s = tail_start; s < pos_; ++s) attend_s_mask(s, all_mask);
                        }
                        // Tree nodes [pos_ .. pos_ + B): apply exact ancestor mask!
                        for (int dt = 0; dt < B; ++dt) {
                            uint8_t tm = 0u;
                            for (int t = dt; t < B; ++t) {
                                if ((spec_tree_anc_mask_[t] & (1ULL << dt)) != 0ULL) tm |= static_cast<uint8_t>(1u << t);
                            }
                            if (tm != 0u) attend_s_mask(pos_ + dt, tm);
                        }
                        for (int t = 0; t < B; ++t) {
                            for (int q = 0; q < 4; ++q) {
                                finalize_attn_head_online(oh[t][q], gh[t][q], 1.0f / std::max(se[t][q], 1e-12f), HD);
                            }
                        }
                    }
                });
            } else if (B >= 8 && !spec_tree_mode_ && !use_binkv_batch && !use_binkv_prefill &&
                       std::all_of(b_msa2_active_.begin(), b_msa2_active_.begin() + B, [](uint8_t v) { return v == 0u; })) {
                // Upgrade 3: Tiled-8Q (kBR = 8) Exact Prefill FlashAttention (8x less KV DRAM traffic, 0-ULP bit-exact!)
                constexpr int kBR = 8;
                const int n_t_tiles = (B + kBR - 1) / kBR;
                pool_->parallel_steal(n_t_tiles * n_groups, 1, [&](int idx0, int idx1) {
                    const BlockQ8_0 * qq[kBR][4];
                    const float * dq[kBR][4];
                    const float * gh[kBR][4];
                    float * oh[kBR][4];
                    float m[kBR][4];
                    float se[kBR][4];
                    for (int idx = idx0; idx < idx1; ++idx) {
                        const int t_tile = idx / n_groups;
                        const int gr     = idx % n_groups;
                        const int t_base = t_tile * kBR;
                        const int nb     = std::min(kBR, B - t_base);
                        const int hbase  = gr * 4;
                        const int kvh    = hbase / gqa_ratio;
                        for (int dt = 0; dt < nb; ++dt) {
                            const int t_tok = t_base + dt;
                            const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                            const float * dq_tok     = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                            const float * g_tok      = bgate_.data() + static_cast<size_t>(t_tok) * q_dim;
                            for (int q = 0; q < 4; ++q) {
                                qq[dt][q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                dq[dt][q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                gh[dt][q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                                oh[dt][q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                                std::memset(oh[dt][q], 0, static_cast<size_t>(HD) * sizeof(float));
                                m[dt][q]  = -1e30f;
                                se[dt][q] = 0.0f;
                            }
                        }
                        const int past_end = pos_ + t_base + 1;
                        const int max_s    = pos_ + t_base + nb;
                        auto attend_dt = [&](int dt, size_t koff, const BlockQ4_0 * vs) {
                            float sc[4];
                            dot_k_ram_4q(koff,
                                         qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                         dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3],
                                         sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[dt][q]) {
                                    const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                    se[dt][q] = se[dt][q] * rs + 1.0f;
                                    for (int i = 0; i < HD; ++i) oh[dt][q][i] *= rs;
                                    m[dt][q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[dt][q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[dt][q]);
                                    se[dt][q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                accum_q4_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs, w[0], w[1], w[2], w[3]);
                            }
                        };
                        for (int s = 0; s < past_end; ++s) {
                            const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                            const BlockQ4_0 * vs = vq4_base + koff;
                            for (int dt = 0; dt < nb; ++dt) attend_dt(dt, koff, vs);
                        }
                        for (int s = past_end; s < max_s; ++s) {
                            const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                            const BlockQ4_0 * vs = vq4_base + koff;
                            const int dt_start = s - (pos_ + t_base);
                            for (int dt = dt_start; dt < nb; ++dt) attend_dt(dt, koff, vs);
                        }
                        for (int dt = 0; dt < nb; ++dt) {
                            for (int q = 0; q < 4; ++q) {
                                finalize_attn_head_online(oh[dt][q], gh[dt][q], 1.0f / std::max(se[dt][q], 1e-12f), HD);
                            }
                        }
                    }
                });
            } else if (use_binkv_prefill) {
                // Upgrade #4: Block-16 KV-Head-Shared TARKH-BinKV Prefill + Tiled-8Q K8V4 Attention!
                // Eliminates O(S^2) prefill attention & BinKV selection: 64x fewer BinKV scans + 8x K8V4 reuse,
                // plus 100% exact per-token BinKV on the final answer-generating prompt token (t == B - 1)!
                constexpr int kBR = 8;
                static_assert((kBinKvPrefillBlk % kBR) == 0, "kBinKvPrefillBlk must be divisible by kBR");
                const int n_t_tiles = (B + kBR - 1) / kBR;
                const auto & bk = k_binkv_[l];
                const int bnw = bk.n_words;
                pool_->parallel_steal(n_t_tiles * n_groups, 1, [&](int idx0, int idx1) {
                    const BlockQ8_0 * qq[kBR][4];
                    const float * dq[kBR][4];
                    const float * gh[kBR][4];
                    float * oh[kBR][4];
                    float m[kBR][4];
                    float se[kBR][4];
                    static thread_local std::vector<int> tl_sel_last;
                    for (int idx = idx0; idx < idx1; ++idx) {
                        const int t_tile = idx / n_groups;
                        const int gr     = idx % n_groups;
                        const int t_base = t_tile * kBR;
                        const int nb     = std::min(kBR, B - t_base);
                        const int hbase  = gr * 4;
                        const int kvh    = hbase / gqa_ratio;
                        const int blk_i  = t_base / kBinKvPrefillBlk;
                        const int t0_blk = blk_i * kBinKvPrefillBlk;
                        const int bk_slot = blk_i * NKV + kvh;
                        for (int dt = 0; dt < nb; ++dt) {
                            const int t_tok = t_base + dt;
                            const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                            const float * dq_tok     = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                            const float * g_tok      = bgate_.data() + static_cast<size_t>(t_tok) * q_dim;
                            for (int q = 0; q < 4; ++q) {
                                qq[dt][q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                dq[dt][q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                                gh[dt][q] = g_tok  + static_cast<size_t>(hbase + q) * HD;
                                oh[dt][q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                                std::memset(oh[dt][q], 0, static_cast<size_t>(HD) * sizeof(float));
                                m[dt][q]  = -1e30f;
                                se[dt][q] = 0.0f;
                            }
                        }
                        auto attend_dt = [&](int dt, size_t koff, const BlockQ4_0 * vs) {
                            float sc[4];
                            dot_k_ram_4q(koff,
                                         qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                         dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3],
                                         sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[dt][q]) {
                                    const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                    se[dt][q] = se[dt][q] * rs + 1.0f;
                                    for (int i = 0; i < HD; ++i) oh[dt][q][i] *= rs;
                                    m[dt][q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[dt][q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[dt][q]);
                                    se[dt][q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                                accum_q4_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs, w[0], w[1], w[2], w[3]);
                            }
                        };
                        const bool do_exact_last = (!use_binkv_spec_blk && exact_last_tok && (t_base + nb == B) &&
                                                    (pos_ + B) > (kBinKvSink + kBinKvLocal + bk_k));
                        const int nb_shared = do_exact_last ? (nb - 1) : nb;
                        if (nb_shared > 0) {
                            const int past_end = pos_ + t_base + 1;
                            const int max_s_shared = pos_ + t_base + nb_shared;
                            if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                for (int s : sel_past) {
                                    const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                                    const BlockQ4_0 * vs = vq4_base + koff;
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, koff, vs);
                                }
                                const int blk_past_end = pos_ + t0_blk;
                                for (int s = blk_past_end; s < past_end; ++s) {
                                    const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                                    const BlockQ4_0 * vs = vq4_base + koff;
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, koff, vs);
                                }
                                for (int s = past_end; s < max_s_shared; ++s) {
                                    const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                                    const BlockQ4_0 * vs = vq4_base + koff;
                                    const int dt_start = s - (pos_ + t_base);
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, koff, vs);
                                }
                            } else {
                                for (int s = 0; s < past_end; ++s) {
                                    const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                                    const BlockQ4_0 * vs = vq4_base + koff;
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, koff, vs);
                                }
                                for (int s = past_end; s < max_s_shared; ++s) {
                                    const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                                    const BlockQ4_0 * vs = vq4_base + koff;
                                    const int dt_start = s - (pos_ + t_base);
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, koff, vs);
                                }
                            }
                        }
                        if (do_exact_last) {
                            const int dt_last = nb - 1;
                            const int t_last = B - 1;
                            const int seq_len_last = pos_ + B;
                            const float * q_last = bq_.data() + static_cast<size_t>(t_last) * q_dim;
                            BinKvQueryQ8 q_bk[4];
                            for (int q = 0; q < 4; ++q) {
                                binkv_encode_query_q8(q_last + static_cast<size_t>(hbase + q) * HD, HD, q_bk[q], opts_.kv_binkv_q4);
                            }
                            if (binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                               q_bk, 4, HD, bnw, seq_len_last, bk_k, tl_sel_last)) {
                                for (int s : tl_sel_last) {
                                    const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                                    const BlockQ4_0 * vs = vq4_base + koff;
                                    attend_dt(dt_last, koff, vs);
                                }
                            } else {
                                for (int s = 0; s < seq_len_last; ++s) {
                                    const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                                    const BlockQ4_0 * vs = vq4_base + koff;
                                    attend_dt(dt_last, koff, vs);
                                }
                            }
                        }
                        for (int dt = 0; dt < nb; ++dt) {
                            for (int q = 0; q < 4; ++q) {
                                finalize_attn_head_online(oh[dt][q], gh[dt][q], 1.0f / std::max(se[dt][q], 1e-12f), HD);
                            }
                        }
                    }
                });
            } else {
            pool_->parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t_tok = idx / n_groups;
                    const int gr = idx % n_groups;
                    const int hbase = gr * 4;
                    const int kvh = hbase / gqa_ratio;
                    const int seq_len = pos_ + t_tok + 1;
                    const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                    const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;
                    const bool use_sp = (b_msa2_active_[t_tok] != 0u);
                    const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                    const float * dq_tok = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                    const float * g_tok = bgate_.data() + static_cast<size_t>(t_tok) * q_dim;

                    const BlockQ8_0 * qq[4];
                    const float * dq[4];
                    const float * gh[4];
                    float * oh[4];
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int q = 0; q < 4; ++q) {
                        qq[q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                        dq[q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                        gh[q] = g_tok + static_cast<size_t>(hbase + q) * HD;
                        oh[q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                        std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                    }
                    auto attend_s = [&](int s) {
                        float sc[4];
                        const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                        dot_k_ram_4q(koff,
                                     qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                     sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (w[0] + w[1] + w[2] + w[3] > 0.0f) {
                            accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                            vq4_base + koff,
                                            w[0], w[1], w[2], w[3]);
                        }
                    };
                    const int bk_len = tree_m ? pos_ : seq_len;
                    if (use_binkv_batch && bk_len > kBinKvSink + kBinKvLocal + bk_k) {
                        static thread_local std::vector<int> tl_sel;
                        const auto & bk = k_binkv_[l];
                        const int bnw = bk.n_words;
                        const float * q_tok = bq_.data() + static_cast<size_t>(t_tok) * q_dim;
                        BinKvQueryQ8 q_bk[4];
                        for (int q = 0; q < 4; ++q) {
                            binkv_encode_query_q8(q_tok + static_cast<size_t>(hbase + q) * HD, HD, q_bk[q], opts_.kv_binkv_q4);
                        }
                        if (binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                           q_bk, 4, HD, bnw, bk_len, bk_k, tl_sel)) {
                            for (int s : tl_sel) attend_s(s);
                            if (tree_m) {
                                for (int s = pos_; s < seq_len; ++s) {
                                    if ((anc_mask & (1ULL << (s - pos_))) == 0ULL) continue;
                                    attend_s(s);
                                }
                            }
                        } else {
                            for (int s = 0; s < seq_len; ++s) {
                                if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                                attend_s(s);
                            }
                        }
                    } else if (use_sp) {
                        const auto & blks = b_msa2_sel_[static_cast<size_t>(t_tok * NKV + kvh)];
                        for (int blk : blks) {
                            const int s0 = blk * kMsa2Blk;
                            for (int ds = 0; ds < kMsa2Blk; ++ds) attend_s(s0 + ds);
                        }
                        const int tail_start = tree_m ? ((pos_ / kMsa2Blk) * kMsa2Blk) : ((seq_len / kMsa2Blk) * kMsa2Blk);
                        for (int s = tail_start; s < seq_len; ++s) {
                            if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                            attend_s(s);
                        }
                    } else {
                        for (int s = 0; s < seq_len; ++s) {
                            if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                            attend_s(s);
                        }
                    }
                    for (int q = 0; q < 4; ++q) {
                        finalize_attn_head_online(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f), HD);
                    }
                }
            });
            }
        } else if (opts_.kv_k8v4 && (HD % 32 == 0)) {
            const bool k_q4 = opts_.kv_k4v4;
            const BlockQ8_0 * kq8_base = k_q4 ? nullptr : k_q8_[l].data();
            const BlockQ4_0 * kq4_base = k_q4 ? k_q4_[l].data() : nullptr;
            const BlockQ4_0 * vq4_base = v_q4_[l].data();
            pool_->parallel_steal(B * NH, 2, [&](int idx0, int idx1) {
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t_tok = idx / NH;
                    const int h = idx % NH;
                    const int kvh = h / gqa_ratio;
                    const int seq_len = pos_ + t_tok + 1;
                    const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                    const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;
                    const BlockQ8_0 * qqh = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok + static_cast<size_t>(h) * nb_d;
                    const float * gh = bgate_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                    float * oh = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                    float mv = -1e30f, sv = 0.0f;
                    for (int s = 0; s < seq_len; ++s) {
                        if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                        const size_t koff = static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d;
                        const float sc = (k_q4 ? dot_q4_0_q8_0_1r(HD, kq4_base + koff, qqh)
                                               : dot_q8_0_q8_0_1r(HD, kq8_base + koff, qqh)) * scale;
                        float w = 0.0f;
                        if (sc > mv) {
                            const float rs = fast_exp_neg(mv - sc);
                            sv = sv * rs + 1.0f;
                            for (int i = 0; i < HD; ++i) oh[i] *= rs;
                            mv = sc;
                            w = 1.0f;
                        } else if (sc > mv - 14.0f) {
                            w = fast_exp_neg(sc - mv);
                            sv += w;
                        }
                        if (w > 0.0f) {
                            accum_q4_0_v(oh, vq4_base + static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d, HD, w);
                        }
                    }
                    finalize_attn_head_online(oh, gh, 1.0f / std::max(sv, 1e-12f), HD);
                }
            });
        } else if (can_gqa4) {
            const uint16_t * kc = k_cache_[l].data();
            const uint16_t * vc = v_cache_[l].data();
            const int n_groups = NH / 4;
            pool_->parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                static thread_local std::vector<float> sc_buf;
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t_tok = idx / n_groups;
                    const int gr = idx % n_groups;
                    const int hbase = gr * 4;
                    const int kvh = hbase / gqa_ratio;
                    const int seq_len = pos_ + t_tok + 1;
                    const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                    const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;
                    const bool use_sp = (opts_.kv_sparse_k > 0 && b_msa2_active_[t_tok] != 0u);
                    const int bk_len = tree_m ? pos_ : seq_len;
                    static thread_local std::vector<int> tl_bk_fp16;
                    bool did_bk_fp16 = false;
                    if (use_binkv_prefill) {
                        const int bk_k = binkv_layer_k(l);
                        if (!use_binkv_spec_blk && exact_last_tok && t_tok == B - 1 && seq_len > kBinKvSink + kBinKvLocal + bk_k) {
                            const auto & bk = k_binkv_[l];
                            const int bnw = bk.n_words;
                            const float * qt_bk = bq_.data() + static_cast<size_t>(t_tok) * q_dim;
                            BinKvQueryQ8 q_bk[4];
                            for (int q = 0; q < 4; ++q) {
                                binkv_encode_query_q8(qt_bk + static_cast<size_t>(hbase + q) * HD, HD, q_bk[q], opts_.kv_binkv_q4);
                            }
                            did_bk_fp16 = binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                         q_bk, 4, HD, bnw, seq_len, bk_k, tl_bk_fp16);
                        } else {
                            const int blk_i = t_tok / kBinKvPrefillBlk;
                            const int bk_slot = blk_i * NKV + kvh;
                            if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                const int s_intra_beg = pos_ + blk_i * kBinKvPrefillBlk;
                                tl_bk_fp16.clear();
                                tl_bk_fp16.reserve(sel_past.size() + static_cast<size_t>(seq_len - s_intra_beg));
                                tl_bk_fp16.insert(tl_bk_fp16.end(), sel_past.begin(), sel_past.end());
                                for (int s = s_intra_beg; s < seq_len; ++s) tl_bk_fp16.push_back(s);
                                did_bk_fp16 = true;
                            }
                        }
                    } else if (use_binkv_batch && bk_len > kBinKvSink + kBinKvLocal + binkv_layer_k(l)) {
                        const auto & bk = k_binkv_[l];
                        const int bnw = bk.n_words;
                        const float * qt_bk = bq_.data() + static_cast<size_t>(t_tok) * q_dim;
                        BinKvQueryQ8 q_bk[4];
                        for (int q = 0; q < 4; ++q) {
                            binkv_encode_query_q8(qt_bk + static_cast<size_t>(hbase + q) * HD, HD, q_bk[q], opts_.kv_binkv_q4);
                        }
                        did_bk_fp16 = binkv_select_topk_tokens_group(bk.head_bits(kvh), bk.head_meta(kvh),
                                                                     q_bk, 4, HD, bnw, bk_len, binkv_layer_k(l), tl_bk_fp16);
                        if (did_bk_fp16 && tree_m) {
                            for (int s = pos_; s < seq_len; ++s) {
                                if ((anc_mask & (1ULL << (s - pos_))) != 0ULL) tl_bk_fp16.push_back(s);
                            }
                        }
                    }
                    const int tail_start = tree_m ? ((pos_ / kMsa2Blk) * kMsa2Blk) : ((seq_len / kMsa2Blk) * kMsa2Blk);
                    const int n_eval = did_bk_fp16 ? static_cast<int>(tl_bk_fp16.size())
                                     : (use_sp ? (static_cast<int>(b_msa2_sel_[static_cast<size_t>(t_tok * NKV + kvh)].size()) * kMsa2Blk + (seq_len - tail_start)) : seq_len);
                    if (static_cast<int>(sc_buf.size()) < 4 * n_eval) sc_buf.resize(static_cast<size_t>(4 * n_eval));

                    const float * q_tok = bq_.data() + static_cast<size_t>(t_tok) * q_dim;
                    const float * g_tok = bgate_.data() + static_cast<size_t>(t_tok) * q_dim;
                    const float * qh[4];
                    const float * gh[4];
                    float * oh[4];
                    float * sc[4];
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    for (int q = 0; q < 4; ++q) {
                        qh[q] = q_tok + static_cast<size_t>(hbase + q) * HD;
                        gh[q] = g_tok + static_cast<size_t>(hbase + q) * HD;
                        oh[q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                        sc[q] = sc_buf.data() + static_cast<size_t>(q) * n_eval;
                        std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                    }
                    if (did_bk_fp16) {
                        for (int pos_i = 0; pos_i < n_eval; ++pos_i) {
                            const int s = tl_bk_fp16[static_cast<size_t>(pos_i)];
                            const uint16_t * kt = kc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float sv = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][pos_i] = sv;
                                if (sv > m[q]) m[q] = sv;
                            }
                        }
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int i = 0; i < n_eval; ++i) {
                                const float e = std::exp(sc[q][i] - m[q]);
                                sc[q][i] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        for (int pos_i = 0; pos_i < n_eval; ++pos_i) {
                            const float w0 = sc[0][pos_i] * inv_l[0];
                            const float w1 = sc[1][pos_i] * inv_l[1];
                            const float w2 = sc[2][pos_i] * inv_l[2];
                            const float w3 = sc[3][pos_i] * inv_l[3];
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) continue;
                            const int s = tl_bk_fp16[static_cast<size_t>(pos_i)];
                            const uint16_t * vt = vc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        }
                    } else if (use_sp) {
                        const auto & blks = b_msa2_sel_[static_cast<size_t>(t_tok * NKV + kvh)];
                        int pos_i = 0;
                        auto score_s = [&](int s) {
                            const uint16_t * kt = kc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float sv = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][pos_i] = sv;
                                if (sv > m[q]) m[q] = sv;
                            }
                            ++pos_i;
                        };
                        for (int blk : blks) {
                            const int s0 = blk * kMsa2Blk;
                            for (int ds = 0; ds < kMsa2Blk; ++ds) score_s(s0 + ds);
                        }
                        for (int s = tail_start; s < seq_len; ++s) {
                            if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                            score_s(s);
                        }
                        const int n_scored = pos_i;
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int i = 0; i < n_scored; ++i) {
                                const float e = std::exp(sc[q][i] - m[q]);
                                sc[q][i] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        pos_i = 0;
                        auto acc_s = [&](int s) {
                            const float w0 = sc[0][pos_i] * inv_l[0];
                            const float w1 = sc[1][pos_i] * inv_l[1];
                            const float w2 = sc[2][pos_i] * inv_l[2];
                            const float w3 = sc[3][pos_i] * inv_l[3];
                            ++pos_i;
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) return;
                            const uint16_t * vt = vc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        };
                        for (int blk : blks) {
                            const int s0 = blk * kMsa2Blk;
                            for (int ds = 0; ds < kMsa2Blk; ++ds) acc_s(s0 + ds);
                        }
                        for (int s = tail_start; s < seq_len; ++s) {
                            if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                            acc_s(s);
                        }
                    } else {
                        for (int s = 0; s < seq_len; ++s) {
                            if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) {
                                sc[0][s] = sc[1][s] = sc[2][s] = sc[3][s] = -1e30f;
                                continue;
                            }
                            const uint16_t * kt = kc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float sv = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][s] = sv;
                                if (sv > m[q]) m[q] = sv;
                            }
                        }
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int s = 0; s < seq_len; ++s) {
                                if (sc[q][s] <= -1e29f) { sc[q][s] = 0.0f; continue; }
                                const float e = std::exp(sc[q][s] - m[q]);
                                sc[q][s] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        for (int s = 0; s < seq_len; ++s) {
                            const float w0 = sc[0][s] * inv_l[0];
                            const float w1 = sc[1][s] * inv_l[1];
                            const float w2 = sc[2][s] * inv_l[2];
                            const float w3 = sc[3][s] * inv_l[3];
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) continue;
                            const uint16_t * vt = vc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        }
                    }
                    for (int q = 0; q < 4; ++q) finalize_attn_head_gate(oh[q], gh[q], HD);
                }
            });
        } else {
            const uint16_t * kc = k_cache_[l].data();
            const uint16_t * vc = v_cache_[l].data();
            pool_->parallel_steal(B * NH, 2, [&](int idx0, int idx1) {
                static thread_local std::vector<float> scores;
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t_tok = idx / NH;
                    const int h = idx % NH;
                    const int kvh = h / gqa_ratio;
                    const int seq_len = pos_ + t_tok + 1;
                    if (static_cast<int>(scores.size()) < seq_len) scores.resize(static_cast<size_t>(seq_len));
                    const float * qh = bq_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                    const float * gh = bgate_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                    float * oh = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                    const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                    const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;

                    float m_val = -1e30f;
                    for (int s = 0; s < seq_len; ++s) {
                        if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) {
                            scores[s] = -1e30f;
                            continue;
                        }
                        const uint16_t * kt = kc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                        const float sc = dot_f32_fp16_fast(qh, kt, HD) * scale;
                        scores[s] = sc;
                        if (sc > m_val) m_val = sc;
                    }
                    float l_val = 0.0f;
                    for (int s = 0; s < seq_len; ++s) {
                        if (scores[s] <= -1e29f) { scores[s] = 0.0f; continue; }
                        const float e = std::exp(scores[s] - m_val);
                        scores[s] = e;
                        l_val += e;
                    }
                    const float inv_l = 1.0f / std::max(l_val, 1e-12f);
                    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                    for (int s = 0; s < seq_len; ++s) {
                        const float w = scores[s] * inv_l;
                        if (w == 0.0f) continue;
                        const uint16_t * vt = vc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                        acc_f32_fp16_fast(oh, vt, w, HD);
                    }
                    finalize_attn_head_gate(oh, gh, HD);
                }
            });
        }
    }

    void run_attn_batch(int l, const MiniCpm5Layer & ly, int B, const float * xn_b, float * out_b, bool exact_last_tok = true) {
        const int H = cfg_.n_embd;
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int q_dim = NH * HD;
        const int kv_dim = NKV * HD;

        // Quantize all B tokens ONCE (skip unused Q8_0 when weights are Q4_K/Q6_K!), run Q + K + V + Gate batched!
        const bool need_q8k = needs_q8k(ly.wq->type) || needs_q8k(ly.wk->type) ||
                              needs_q8k(ly.wv->type) || needs_q8k(ly.wgate->type);
        const bool need_q8  = !need_q8k || !needs_q8k(ly.wq->type) || !needs_q8k(ly.wk->type) ||
                              !needs_q8k(ly.wv->type) || !needs_q8k(ly.wgate->type);
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        std::vector<float *> qp(B), kp(B), vp(B), gp(B);
        for (int i = 0; i < B; ++i) {
            xf_p[i] = xn_b + static_cast<size_t>(i) * H;
            q8_p[i]  = b_q8_.data()  + static_cast<size_t>(i) * s8;
            q8k_p[i] = b_q8k_.data() + static_cast<size_t>(i) * s8k;
            qp[i] = bq_.data()    + static_cast<size_t>(i) * q_dim;
            kp[i] = bk_.data()    + static_cast<size_t>(i) * kv_dim;
            vp[i] = bv_.data()    + static_cast<size_t>(i) * kv_dim;
            gp[i] = bgate_.data() + static_cast<size_t>(i) * q_dim;
        }
        if (B >= 8) {
            pool_->parallel_steal(B, 2, [&](int t0, int t1) {
                for (int i = t0; i < t1; ++i) {
                    if (need_q8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, H);
                    if (need_q8)  quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  H);
                }
            });
        } else {
            for (int i = 0; i < B; ++i) {
                if (need_q8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, H);
                if (need_q8)  quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  H);
            }
        }
        const int off_k = q_dim, off_v = off_k + kv_dim, off_g = off_v + kv_dim, tot = off_g + q_dim;
        pool_->parallel_steal(tot, 64, [&](int r0, int r1) {
            auto seg = [&](const TensorInfo * t, int base_r, int len, float * const * dsts) {
                const int a = std::max(r0, base_r);
                const int b = std::min(r1, base_r + len);
                if (a < b) {
                    matvec_rows_batch(t->type, t->data, t->row_bytes(), H,
                                      a - base_r, b - base_r, xf_p.data(), q8_p.data(), q8k_p.data(), B, dsts);
                }
            };
            seg(ly.wq,    0,     q_dim,  qp.data());
            seg(ly.wk,    off_k, kv_dim, kp.data());
            seg(ly.wv,    off_v, kv_dim, vp.data());
            seg(ly.wgate, off_g, q_dim,  gp.data());
        });

        run_attn_kv_core_batch(l, B, exact_last_tok);
        run_proj_batch(*ly.wo, B, baout_.data(), q_dim, out_b, H);
    }

    void run_dense_ffn_batch(const MiniCpm5Layer & ly, int B, const float * fn_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        // Fused Gate + Up in 1 barrier + 1 parallel quantization pass!
        const bool uq8k = needs_q8k(ly.ffn_gate->type) || needs_q8k(ly.ffn_up->type);
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        std::vector<float *> gp(B), up(B);
        for (int i = 0; i < B; ++i) {
            xf_p[i]  = fn_b + static_cast<size_t>(i) * H;
            q8_p[i]  = b_q8_.data()  + static_cast<size_t>(i) * s8;
            q8k_p[i] = b_q8k_.data() + static_cast<size_t>(i) * s8k;
            gp[i]    = bdg_.data() + static_cast<size_t>(i) * FF;
            up[i]    = bdu_.data() + static_cast<size_t>(i) * FF;
        }
        if (B >= 8) {
            pool_->parallel_steal(B, 2, [&](int t0, int t1) {
                for (int i = t0; i < t1; ++i) {
                    if (uq8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, H);
                    else      quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  H);
                }
            });
        } else {
            for (int i = 0; i < B; ++i) {
                if (uq8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, H);
                else      quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  H);
            }
        }
        pool_->parallel_steal(2 * FF, 64, [&](int r0, int r1) {
            const int g0 = std::max(r0, 0),  g1 = std::min(r1, FF);
            const int u0 = std::max(r0, FF), u1 = std::min(r1, 2 * FF);
            if (g0 < g1) matvec_rows_batch(ly.ffn_gate->type, ly.ffn_gate->data, ly.ffn_gate->row_bytes(), H, g0, g1, xf_p.data(), q8_p.data(), q8k_p.data(), B, gp.data());
            if (u0 < u1) matvec_rows_batch(ly.ffn_up->type,   ly.ffn_up->data,   ly.ffn_up->row_bytes(),   H, u0 - FF, u1 - FF, xf_p.data(), q8_p.data(), q8k_p.data(), B, up.data());
        });
        pool_->parallel_steal(B, 1, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * gd = bdg_.data() + static_cast<size_t>(t) * FF;
                const float * ud = bdu_.data() + static_cast<size_t>(t) * FF;
                silu_mul_vec(gd, gd, ud, FF);
            }
        });
        run_proj_batch(*ly.ffn_down, B, bdg_.data(), FF, out_b, H);
    }

    // Token-Sorted Grouped MoE Prefill (Fused Shared+Routed, zero wasted quant, SMMLA/AVX2 4x4!)
    void run_moe_batch_grouped(int l, const MiniCpm5Layer & ly, int B, const float * fn_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int SI = cfg_.n_ff_shexp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        std::memset(out_b, 0, static_cast<size_t>(B) * H * sizeof(float));

        // 1) Quantize fn_b ONCE for BOTH shared expert AND all routed experts (including GEMQ hot Q4_K!)
        const bool has_gemq = (ly.exp_gemq_map && ly.ffn_gate_exps_q4 && ly.ffn_up_exps_q4 && ly.ffn_down_exps_q4);
        const int16_t * gemq_map = has_gemq ? reinterpret_cast<const int16_t *>(ly.exp_gemq_map->data) : nullptr;
        const bool need_q8k = needs_q8k(ly.ffn_gate_exps->type) || needs_q8k(ly.ffn_up_exps->type) ||
                              (has_gemq && (needs_q8k(ly.ffn_gate_exps_q4->type) || needs_q8k(ly.ffn_up_exps_q4->type))) ||
                              (ly.ffn_gate_shexp && needs_q8k(ly.ffn_gate_shexp->type));
        const bool need_q8  = !need_q8k || !needs_q8k(ly.ffn_gate_exps->type) || !needs_q8k(ly.ffn_up_exps->type) ||
                              (has_gemq && (!needs_q8k(ly.ffn_gate_exps_q4->type) || !needs_q8k(ly.ffn_up_exps_q4->type))) ||
                              (ly.ffn_gate_shexp && !needs_q8k(ly.ffn_gate_shexp->type));
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        for (int t = 0; t < B; ++t) {
            xf_p[t]  = fn_b + static_cast<size_t>(t) * H;
            q8_p[t]  = b_q8_.data()  + static_cast<size_t>(t) * s8;
            q8k_p[t] = b_q8k_.data() + static_cast<size_t>(t) * s8k;
        }
        if (B >= 8) {
            pool_->parallel_steal(B, 2, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    if (need_q8k) quantize_q8_K(xf_p[t], b_q8k_.data() + static_cast<size_t>(t) * s8k, H);
                    if (need_q8)  quantize_q8_0(xf_p[t], b_q8_.data()  + static_cast<size_t>(t) * s8,  H);
                }
            });
        } else {
            for (int t = 0; t < B; ++t) {
                if (need_q8k) quantize_q8_K(xf_p[t], b_q8k_.data() + static_cast<size_t>(t) * s8k, H);
                if (need_q8)  quantize_q8_0(xf_p[t], b_q8_.data()  + static_cast<size_t>(t) * s8,  H);
            }
        }

        // 2) Shared expert reusing ALREADY-quantized b_q8k_/b_q8_ (zero redundant quant!)
        if (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp) {
            if (b_sh_g_.size() < static_cast<size_t>(B) * SI) {
                b_sh_g_.resize(static_cast<size_t>(B) * SI);
                b_sh_u_.resize(static_cast<size_t>(B) * SI);
                b_sh_mid_.resize(static_cast<size_t>(B) * SI);
            }
            std::vector<float *> gp(B), up(B), yp(B);
            for (int t = 0; t < B; ++t) {
                gp[t] = b_sh_g_.data() + static_cast<size_t>(t) * SI;
                up[t] = b_sh_u_.data() + static_cast<size_t>(t) * SI;
                yp[t] = out_b + static_cast<size_t>(t) * H;
            }
            pool_->parallel_steal(2 * SI, 64, [&](int r0, int r1) {
                const int g0 = std::max(r0, 0),  g1 = std::min(r1, SI);
                const int u0 = std::max(r0, SI), u1 = std::min(r1, 2 * SI);
                if (g0 < g1) matvec_rows_batch(ly.ffn_gate_shexp->type, ly.ffn_gate_shexp->data, ly.ffn_gate_shexp->row_bytes(), H, g0, g1, xf_p.data(), q8_p.data(), q8k_p.data(), B, gp.data());
                if (u0 < u1) matvec_rows_batch(ly.ffn_up_shexp->type,   ly.ffn_up_shexp->data,   ly.ffn_up_shexp->row_bytes(),   H, u0 - SI, u1 - SI, xf_p.data(), q8_p.data(), q8k_p.data(), B, up.data());
            });
            const bool sd_q8k = needs_q8k(ly.ffn_down_shexp->type);
            const size_t ss8 = static_cast<size_t>(SI / 32 + 2), ss8k = static_cast<size_t>(SI / 256 + 2);
            if (b_sh_q8_.size()  < static_cast<size_t>(B) * ss8)  b_sh_q8_.resize(static_cast<size_t>(B) * ss8);
            if (b_sh_q8k_.size() < static_cast<size_t>(B) * ss8k) b_sh_q8k_.resize(static_cast<size_t>(B) * ss8k);
            std::vector<const float *> mf_p(B);
            std::vector<const BlockQ8_0 *> mq8_p(B);
            std::vector<const BlockQ8_K *> mq8k_p(B);
            for (int t = 0; t < B; ++t) {
                float * m_t = b_sh_mid_.data() + static_cast<size_t>(t) * SI;
                mf_p[t]   = m_t;
                mq8_p[t]  = b_sh_q8_.data()  + static_cast<size_t>(t) * ss8;
                mq8k_p[t] = b_sh_q8k_.data() + static_cast<size_t>(t) * ss8k;
            }
            auto do_sh_mid = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float * m_t = b_sh_mid_.data() + static_cast<size_t>(t) * SI;
                    silu_mul_vec(m_t, gp[t], up[t], SI);
                    if (sd_q8k) quantize_q8_K(m_t, b_sh_q8k_.data() + static_cast<size_t>(t) * ss8k, SI);
                    else        quantize_q8_0(m_t, b_sh_q8_.data()  + static_cast<size_t>(t) * ss8,  SI);
                }
            };
            if (B >= 8) pool_->parallel_steal(B, 2, do_sh_mid);
            else do_sh_mid(0, B);
            pool_->parallel_steal(H, 64, [&](int r0, int r1) {
                matvec_rows_batch(ly.ffn_down_shexp->type, ly.ffn_down_shexp->data, ly.ffn_down_shexp->row_bytes(), SI,
                                  r0, r1, mf_p.data(), mq8_p.data(), mq8k_p.data(), B, yp.data());
            });
        }

        // 3) Parallel 4x4 F32 Batched Router GEMM (reads router weights ONCE per 4 tokens across ALL cores -> ~30x faster!)
        std::vector<float *> rlog_p(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) rlog_p[t] = brlog_.data() + static_cast<size_t>(t) * E;
        pool_->parallel_steal(E, 16, [&](int r0, int r1) {
            matvec_rows_batch(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, ly.ffn_gate_inp->row_bytes(), H,
                              r0, r1, xf_p.data(), nullptr, nullptr, B, rlog_p.data());
        });

        const bool had_gu = !ly.had_in_signs.empty();
        const bool had_dn = !ly.had_mid_signs.empty();
        const bool routed_q2 = (ly.ffn_gate_exps->type == TensorType::Q2_0);
        const bool routed_dn_q2 = (ly.ffn_down_exps->type == TensorType::Q2_0);
        const bool use_tmac = routed_q2 && cache_.layer_tmac_packed(l);
        const bool use_vq256 = routed_q2 && cfg_.q2_vq256 && !use_tmac;
        const bool use_vq_simd = routed_q2 && cfg_.q2_vq16 && !use_vq256 && !use_tmac;
        const bool routed_gu_q8k = needs_q8k(ly.ffn_gate_exps->type);
        const size_t sp64 = static_cast<size_t>(H / 64 + 2);

        std::vector<const float *> rxf_p = xf_p;
        std::vector<const BlockQ8_0 *> rq8_p = q8_p;
        std::vector<const BlockQ8_K *> rq8k_p = q8k_p;
        std::vector<const PreQ8_0_64 *> rpre64_p(static_cast<size_t>(B), nullptr);
        std::vector<const TmacLut64 *> rtmac64_p(static_cast<size_t>(B), nullptr);
        if (had_gu) {
            if (b_had_x_.size() < static_cast<size_t>(B) * H) b_had_x_.resize(static_cast<size_t>(B) * H);
            if (use_tmac) {
                if (b_tmac64_.size() < static_cast<size_t>(B) * sp64) b_tmac64_.resize(static_cast<size_t>(B) * sp64);
            } else {
                if (b_had_q8_.size() < static_cast<size_t>(B) * s8) b_had_q8_.resize(static_cast<size_t>(B) * s8);
                if (routed_gu_q8k && b_had_q8k_.size() < static_cast<size_t>(B) * s8k) b_had_q8k_.resize(static_cast<size_t>(B) * s8k);
                if (routed_q2 && b_pre64_.size() < static_cast<size_t>(B) * sp64) b_pre64_.resize(static_cast<size_t>(B) * sp64);
            }
            for (int t = 0; t < B; ++t) {
                rxf_p[t] = b_had_x_.data() + static_cast<size_t>(t) * H;
                if (use_tmac) rtmac64_p[t] = b_tmac64_.data() + static_cast<size_t>(t) * sp64;
                else {
                    rq8_p[t] = b_had_q8_.data() + static_cast<size_t>(t) * s8;
                    if (routed_gu_q8k) rq8k_p[t] = b_had_q8k_.data() + static_cast<size_t>(t) * s8k;
                    if (routed_q2) rpre64_p[t] = b_pre64_.data() + static_cast<size_t>(t) * sp64;
                }
            }
        } else if (use_tmac) {
            if (b_tmac64_.size() < static_cast<size_t>(B) * sp64) b_tmac64_.resize(static_cast<size_t>(B) * sp64);
            for (int t = 0; t < B; ++t) rtmac64_p[t] = b_tmac64_.data() + static_cast<size_t>(t) * sp64;
        } else if (routed_q2) {
            if (b_pre64_.size() < static_cast<size_t>(B) * sp64) b_pre64_.resize(static_cast<size_t>(B) * sp64);
            for (int t = 0; t < B; ++t) rpre64_p[t] = b_pre64_.data() + static_cast<size_t>(t) * sp64;
        }

        // Fused parallel post-router (sigmoid/softmax + top-K + optional ACE Top-P) + Hadamard + Q2/2D-VQ16 input prep!
        std::vector<int> tok_eid(static_cast<size_t>(B * K));
        std::vector<int> tok_slot(static_cast<size_t>(B * K), -1);
        std::vector<float> tok_w(static_cast<size_t>(B * K));
        std::vector<int> tok_ka(static_cast<size_t>(B), K);
        const float * bias = ly.exp_probs_b ? reinterpret_cast<const float *>(ly.exp_probs_b->data) : nullptr;
        auto do_route_prep = [&](int t0, int t1) {
            std::vector<float> l_probs(static_cast<size_t>(E));
            for (int t = t0; t < t1; ++t) {
                float * rl = brlog_.data() + static_cast<size_t>(t) * E;
                if (cfg_.expert_gating_func == 2) {
                    for (int e = 0; e < E; ++e) {
                        const float p = sigmoid_f(rl[e]);
                        l_probs[e] = p;
                        rl[e] = bias ? (p + bias[e]) : p;
                    }
                } else {
                    float mx = rl[0];
                    for (int e = 1; e < E; ++e) if (rl[e] > mx) mx = rl[e];
                    float se = 0.0f;
                    for (int e = 0; e < E; ++e) { l_probs[e] = std::exp(rl[e] - mx); se += l_probs[e]; }
                    const float inv = 1.0f / std::max(se, 1e-12f);
                    for (int e = 0; e < E; ++e) {
                        l_probs[e] *= inv;
                        rl[e] = bias ? (l_probs[e] + bias[e]) : l_probs[e];
                    }
                }
                int te[32]; float tw[32];
                const float hb = (opts_.moe_hot_bias > 0.0f && cache_.enabled())
                    ? opts_.moe_hot_bias * ((l < (cfg_.n_layer * 3) / 10) ? 0.25f : (l < (cfg_.n_layer * 6) / 10 ? 0.75f : 1.25f))
                    : 0.0f;
                select_topk_pinned_unbiased_scores(
                    rl, l_probs.data(), E, K, hb, opts_.moe_hot_pin,
                    [&](int e) { return cache_.is_resident(l, e); },
                    te, tw, false);
                const int band = (l < (cfg_.n_layer * 3) / 10) ? 0 : (l < (cfg_.n_layer * 6) / 10 ? 1 : 2);
                const int k_cap = (opts_.moe_layer_k[band] > 0 && opts_.moe_layer_k[band] < K) ? opts_.moe_layer_k[band] : K;
                float ws = 0.0f;
                for (int k = 0; k < k_cap; ++k) ws += tw[k];
                int ka = k_cap;
                if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && l >= 3 && l <= cfg_.n_layer - 3 && ws > 1e-12f) {
                    for (int i = 1; i < k_cap; ++i) {
                        const int ke = te[i]; const float kw = tw[i];
                        int j = i - 1;
                        while (j >= 0 && tw[j] < kw) { te[j + 1] = te[j]; tw[j + 1] = tw[j]; --j; }
                        te[j + 1] = ke; tw[j + 1] = kw;
                    }
                    const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
                    const float thresh = opts_.moe_top_p * ws;
                    float csum = 0.0f; ka = 0;
                    for (int k = 0; k < k_cap; ++k) { csum += tw[k]; ++ka; if (ka >= k_min && csum >= thresh) break; }
                    ws = csum;
                }
                tok_ka[t] = ka;
                const float sc = cfg_.expert_weights_norm ? (cfg_.expert_weights_scale / std::max(ws, 6.103515625e-5f)) : cfg_.expert_weights_scale;
                for (int k = 0; k < ka; ++k) {
                    tok_eid[t * K + k] = te[k];
                    tok_w[t * K + k]   = tw[k] * sc;
                }
                // Fused Hadamard + T-MAC/SIMD 2D-VQ16/PreQ8_0_64 prep per token
                if (had_gu) {
                    float * dst = b_had_x_.data() + static_cast<size_t>(t) * H;
                    hadamard_rotate_128(xf_p[t], ly.had_in_signs.data(), dst, H);
                    if (use_tmac) {
                        prepare_tmac_q2_64(dst, b_tmac64_.data() + static_cast<size_t>(t) * sp64, H, cfg_.q2_sym, cfg_.q2_vq16);
                    } else {
                        quantize_q8_0(dst, b_had_q8_.data() + static_cast<size_t>(t) * s8, H);
                        if (routed_gu_q8k) quantize_q8_K(dst, b_had_q8k_.data() + static_cast<size_t>(t) * s8k, H);
                        if (routed_q2) prepare_q8_0_64(b_had_q8_.data() + static_cast<size_t>(t) * s8,
                                                       b_pre64_.data() + static_cast<size_t>(t) * sp64, H);
                    }
                } else if (use_tmac) {
                    prepare_tmac_q2_64(xf_p[t], b_tmac64_.data() + static_cast<size_t>(t) * sp64, H, cfg_.q2_sym, cfg_.q2_vq16);
                } else if (routed_q2) {
                    prepare_q8_0_64(q8_p[t], b_pre64_.data() + static_cast<size_t>(t) * sp64, H);
                }
            }
        };
        if (B >= 8) pool_->parallel_steal(B, 2, do_route_prep);
        else do_route_prep(0, B);

        // Root-Protected MoE-Spec Budget during EAGLE-3 tree OR DFlash-2 verify (B in [2, 16]):
        // Locks 100% of Root Token 0 experts (0-ULP lossless!), caps draft tokens t=1..B-1 when user opts in.
        // Default = 0 (strict exact 0-drop for MiniCPM5 top-16; pass --moe-spec-budget >=32 to cap).
        const bool is_spec_verify = (spec_tree_mode_ || spec_recording_) && B >= 2 && B <= 16;
        const int eff_moe_budget = (opts_.moe_spec_budget > 0) ? opts_.moe_spec_budget : 0;
        if (eff_moe_budget > 0 && is_spec_verify && E <= 512) {
            uint8_t locked[512] = {}, kept[512] = {};
            float exp_mass[512] = {};
            int n_locked = 0;
            // Lock ONLY Root Node 0 (16 experts) 100% lossless; draft nodes 1..B-1 share budget!
            const int lock_nodes = 1;
            for (int t = 0; t < lock_nodes; ++t) {
                for (int k = 0; k < K; ++k) {
                    const int e = tok_eid[t * K + k];
                    if (!locked[e]) { locked[e] = 1; kept[e] = 1; ++n_locked; }
                }
            }
            int cand_e[512], n_cand = 0;
            for (int t = lock_nodes; t < B; ++t) {
                for (int k = 0; k < K; ++k) {
                    const int e = tok_eid[t * K + k];
                    if (!locked[e]) {
                        if (exp_mass[e] == 0.0f) cand_e[n_cand++] = e;
                        exp_mass[e] += tok_w[t * K + k];
                    }
                }
            }
            const int budget = std::max(eff_moe_budget, n_locked);
            if (n_locked + n_cand > budget) {
                const int allow = budget - n_locked;
                if (allow > 0) {
                    std::partial_sort(cand_e, cand_e + allow, cand_e + n_cand,
                                      [&](int a, int b) {
                                          return (exp_mass[a] != exp_mass[b]) ? (exp_mass[a] > exp_mass[b]) : (a < b);
                                      });
                    for (int i = 0; i < allow; ++i) kept[cand_e[i]] = 1;
                }
                const int min_ka = std::min(K, 6);
                for (int t = lock_nodes; t < B; ++t) {
                    int orig_e[32]; float orig_w[32];
                    for (int k = 0; k < K; ++k) { orig_e[k] = tok_eid[t * K + k]; orig_w[k] = tok_w[t * K + k]; }
                    int new_ka = 0; float wsum = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        if (kept[orig_e[k]]) {
                            tok_eid[t * K + new_ka] = orig_e[k];
                            tok_w[t * K + new_ka]   = orig_w[k];
                            wsum += orig_w[k];
                            ++new_ka;
                        }
                    }
                    if (new_ka < min_ka) {
                        for (int k = 0; k < K && new_ka < min_ka; ++k) {
                            if (!kept[orig_e[k]]) {
                                tok_eid[t * K + new_ka] = orig_e[k];
                                tok_w[t * K + new_ka]   = orig_w[k];
                                wsum += orig_w[k];
                                ++new_ka;
                            }
                        }
                    }
                    if (cfg_.expert_weights_norm && wsum > 1e-12f) {
                        const float renorm = cfg_.expert_weights_scale / wsum;
                        for (int k = 0; k < new_ka; ++k) tok_w[t * K + k] *= renorm;
                    }
                    tok_ka[t] = new_ka;
                }
            }
        }

        // Zero-malloc flat counting sort into b_exp_off_ / b_bkt_tok_ (eliminates 320+ heap allocs per layer!)
        std::fill(b_exp_cnt_.begin(), b_exp_cnt_.begin() + E, 0);
        for (int t = 0; t < B; ++t) {
            const int ka = tok_ka[t];
            for (int k = 0; k < ka; ++k) b_exp_cnt_[tok_eid[t * K + k]] += 1;
        }
        std::vector<int> active;
        active.reserve(static_cast<size_t>(E));
        int running = 0;
        for (int e = 0; e < E; ++e) {
            b_exp_off_[e] = running;
            if (b_exp_cnt_[e] > 0) active.push_back(e);
            running += b_exp_cnt_[e];
            b_exp_cnt_[e] = b_exp_off_[e]; // write cursor
        }
        b_exp_off_[E] = running;
        for (int t = 0; t < B; ++t) {
            const int ka = tok_ka[t];
            for (int k = 0; k < ka; ++k) {
                const int slot = b_exp_cnt_[tok_eid[t * K + k]]++;
                b_bkt_tok_[slot] = t;
                tok_slot[t * K + k] = slot;
            }
        }

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const size_t g4_slice = has_gemq ? ly.ffn_gate_exps_q4->slice_bytes() : 0;
        const size_t u4_slice = has_gemq ? ly.ffn_up_exps_q4->slice_bytes()   : 0;
        const size_t d4_slice = has_gemq ? ly.ffn_down_exps_q4->slice_bytes() : 0;
        const size_t g4_rs    = has_gemq ? ly.ffn_gate_exps_q4->row_bytes()   : 0;
        const size_t u4_rs    = has_gemq ? ly.ffn_up_exps_q4->row_bytes()     : 0;
        const size_t d4_rs    = has_gemq ? ly.ffn_down_exps_q4->row_bytes()   : 0;

        const int n_act = static_cast<int>(active.size());
        const int grp_sz = cache_.enabled() ? std::min(n_act, std::max(16, cache_.pool_num_slots(l) / 2)) : n_act;

        for (int g0 = 0; g0 < n_act; g0 += grp_sz) {
            const int g1 = std::min(n_act, g0 + grp_sz);
            const int gn = g1 - g0;
            std::vector<int> slots(static_cast<size_t>(gn), -1);
            std::vector<int> order(static_cast<size_t>(gn));
            if (cache_.enabled()) {
                int head = 0, tail = gn - 1;
                for (int loc = 0; loc < gn; ++loc) {
                    auto [sl, rdy] = cache_.acquire_pin(l, active[g0 + loc]);
                    slots[loc] = sl;
                    // Hot-first work order so CPU runs cached experts while async I/O reads cold misses!
                    if (rdy) order[head++] = loc;
                    else     order[tail--] = loc;
                }
            } else {
                for (int loc = 0; loc < gn; ++loc) order[loc] = loc;
            }
            pool_->parallel_steal(gn, 1, [&](int a0, int a1) {
                // Zero-malloc thread-local scratch (eliminates 13,500+ contending malloc/free calls per verify step!)
                struct ExpertBatchScratch {
                    std::vector<const float *> lx, mf_p;
                    std::vector<const BlockQ8_0 *> lq8, mq8_p;
                    std::vector<const BlockQ8_K *> lq8k, mq8k_p;
                    std::vector<const PreQ8_0_64 *> lpre64, mpre64_p;
                    std::vector<const TmacLut64 *> ltmac64, mtmac64_p;
                    std::vector<float *> gp_d, up_d, yp_d;
                    std::vector<float> tg, tu, tmid;
                    std::vector<BlockQ8_0> mq8;
                    std::vector<BlockQ8_K> mq8k;
                    std::vector<PreQ8_0_64> mpre64;
                    std::vector<TmacLut64> mtmac64;
                };
                static thread_local ExpertBatchScratch tls;
                const bool d_q8k = needs_q8k(ly.ffn_down_exps->type);
                const bool d4_q8k = has_gemq ? needs_q8k(ly.ffn_down_exps_q4->type) : false;
                const size_t ms8 = static_cast<size_t>(MI / 32 + 2), ms8k = static_cast<size_t>(MI / 256 + 2);
                const size_t msp64 = static_cast<size_t>(MI / 64 + 2);
                for (int idx = a0; idx < a1; ++idx) {
                    const int loc = order[idx];
                    const int ai = g0 + loc;
                    const int eid = active[ai];
                    const bool exp_is_q4 = has_gemq && (gemq_map[eid] >= 0);
                    const int loc_e = has_gemq ? (exp_is_q4 ? static_cast<int>(gemq_map[eid]) : static_cast<int>(~gemq_map[eid])) : eid;
                    const int off = b_exp_off_[eid];
                    const int nt = b_exp_off_[eid + 1] - off;
                    const uint8_t * gp = nullptr;
                    const uint8_t * up = nullptr;
                    const uint8_t * dp = nullptr;
                    if (slots[loc] >= 0) {
                        cache_.wait_ready(slots[loc]);
                        gp = cache_.slot_gate(slots[loc]);
                        up = cache_.slot_up(slots[loc]);
                        dp = cache_.slot_down(slots[loc]);
                    } else if (exp_is_q4) {
                        gp = ly.ffn_gate_exps_q4->data + static_cast<size_t>(loc_e) * g4_slice;
                        up = ly.ffn_up_exps_q4->data   + static_cast<size_t>(loc_e) * u4_slice;
                        dp = ly.ffn_down_exps_q4->data + static_cast<size_t>(loc_e) * d4_slice;
                    } else {
                        gp = ly.ffn_gate_exps->data + static_cast<size_t>(loc_e) * g_slice;
                        up = ly.ffn_up_exps->data   + static_cast<size_t>(loc_e) * u_slice;
                        dp = ly.ffn_down_exps->data + static_cast<size_t>(loc_e) * d_slice;
                    }
                    if (static_cast<int>(tls.lx.size()) < nt) {
                        tls.lx.resize(nt); tls.lq8.resize(nt); tls.lq8k.resize(nt);
                        tls.lpre64.resize(nt); tls.mpre64_p.resize(nt);
                        tls.ltmac64.resize(nt); tls.mtmac64_p.resize(nt);
                        tls.gp_d.resize(nt); tls.up_d.resize(nt); tls.yp_d.resize(nt);
                        tls.mf_p.resize(nt); tls.mq8_p.resize(nt); tls.mq8k_p.resize(nt);
                    }
                    if (tls.tg.size() < static_cast<size_t>(nt) * MI) {
                        tls.tg.resize(static_cast<size_t>(nt) * MI);
                        tls.tu.resize(static_cast<size_t>(nt) * MI);
                        tls.tmid.resize(static_cast<size_t>(nt) * MI);
                    }
                    if (tls.mq8.size()  < static_cast<size_t>(nt) * ms8)  tls.mq8.resize(static_cast<size_t>(nt) * ms8);
                    if (tls.mq8k.size() < static_cast<size_t>(nt) * ms8k) tls.mq8k.resize(static_cast<size_t>(nt) * ms8k);
                    if (use_tmac && tls.mtmac64.size() < static_cast<size_t>(nt) * msp64) tls.mtmac64.resize(static_cast<size_t>(nt) * msp64);
                    if (!use_tmac && routed_dn_q2 && tls.mpre64.size() < static_cast<size_t>(nt) * msp64) tls.mpre64.resize(static_cast<size_t>(nt) * msp64);
                    for (int i = 0; i < nt; ++i) {
                        const int tok_i = b_bkt_tok_[off + i];
                        if (exp_is_q4) {
                            tls.lx[i]   = xf_p[tok_i];
                            tls.lq8[i]  = q8_p[tok_i];
                            tls.lq8k[i] = q8k_p[tok_i];
                        } else {
                            tls.lx[i]      = rxf_p[tok_i];
                            tls.lq8[i]     = rq8_p[tok_i];
                            tls.lq8k[i]    = rq8k_p[tok_i];
                            tls.lpre64[i]  = rpre64_p[tok_i];
                            tls.ltmac64[i] = rtmac64_p[tok_i];
                        }
                        tls.gp_d[i] = tls.tg.data() + static_cast<size_t>(i) * MI;
                        tls.up_d[i] = tls.tu.data() + static_cast<size_t>(i) * MI;
                        tls.yp_d[i] = b_partial_y_.data() + static_cast<size_t>(off + i) * H;
                    }
                    if (exp_is_q4) {
                        matvec_rows_batch(ly.ffn_gate_exps_q4->type, gp, g4_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.gp_d.data());
                        matvec_rows_batch(ly.ffn_up_exps_q4->type,   up, u4_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.up_d.data());
                        for (int i = 0; i < nt; ++i) {
                            float * m_i = tls.tmid.data() + static_cast<size_t>(i) * MI;
                            silu_mul_vec(m_i, tls.gp_d[i], tls.up_d[i], MI);
                            tls.mf_p[i] = m_i;
                            tls.mq8_p[i]  = tls.mq8.data()  + static_cast<size_t>(i) * ms8;
                            tls.mq8k_p[i] = tls.mq8k.data() + static_cast<size_t>(i) * ms8k;
                            if (d4_q8k) quantize_q8_K(m_i, tls.mq8k.data() + static_cast<size_t>(i) * ms8k, MI);
                            else        quantize_q8_0(m_i, tls.mq8.data()  + static_cast<size_t>(i) * ms8,  MI);
                        }
                        matvec_rows_batch(ly.ffn_down_exps_q4->type, dp, d4_rs, MI, 0, H, tls.mf_p.data(), tls.mq8_p.data(), tls.mq8k_p.data(), nt, tls.yp_d.data());
                    } else {
                        if (use_tmac) {
                            matvec_tmac_q2_batch(gp, H, 0, MI, tls.ltmac64.data(), nt, tls.gp_d.data());
                            matvec_tmac_q2_batch(up, H, 0, MI, tls.ltmac64.data(), nt, tls.up_d.data());
                        } else if (use_vq256) {
                            matvec_q2_0_vq256_4d_q8_batch(gp, g_rs, H, 0, MI, tls.lq8.data(), nt, tls.gp_d.data());
                            matvec_q2_0_vq256_4d_q8_batch(up, u_rs, H, 0, MI, tls.lq8.data(), nt, tls.up_d.data());
                        } else if (use_vq_simd) {
                            matvec_q2_0_vq16_pre_batch(gp, g_rs, H, 0, MI, tls.lpre64.data(), nt, tls.gp_d.data());
                            matvec_q2_0_vq16_pre_batch(up, u_rs, H, 0, MI, tls.lpre64.data(), nt, tls.up_d.data());
                        } else if (routed_q2) {
                            matvec_q2_0_pre_batch(gp, g_rs, H, 0, MI, tls.lpre64.data(), nt, tls.gp_d.data(), cfg_.q2_sym);
                            matvec_q2_0_pre_batch(up, u_rs, H, 0, MI, tls.lpre64.data(), nt, tls.up_d.data(), cfg_.q2_sym);
                        } else {
                            matvec_rows_batch(ly.ffn_gate_exps->type, gp, g_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.gp_d.data());
                            matvec_rows_batch(ly.ffn_up_exps->type,   up, u_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.up_d.data());
                        }
                        for (int i = 0; i < nt; ++i) {
                            const float * g_i = tls.gp_d[i];
                            const float * u_i = tls.up_d[i];
                            float * m_i = tls.tmid.data() + static_cast<size_t>(i) * MI;
                            silu_mul_vec(m_i, g_i, u_i, MI);
                            if (had_dn) hadamard_rotate_128(m_i, ly.had_mid_signs.data(), m_i, MI);
                            tls.mf_p[i] = m_i;
                            tls.mq8_p[i]  = tls.mq8.data()  + static_cast<size_t>(i) * ms8;
                            tls.mq8k_p[i] = tls.mq8k.data() + static_cast<size_t>(i) * ms8k;
                            if (use_tmac) {
                                prepare_tmac_q2_64(m_i, tls.mtmac64.data() + static_cast<size_t>(i) * msp64, MI, cfg_.q2_sym, cfg_.q2_vq16);
                                tls.mtmac64_p[i] = tls.mtmac64.data() + static_cast<size_t>(i) * msp64;
                            } else if (routed_dn_q2) {
                                quantize_q8_0(m_i, tls.mq8.data() + static_cast<size_t>(i) * ms8, MI);
                                if (!use_vq256) {
                                    prepare_q8_0_64(tls.mq8.data() + static_cast<size_t>(i) * ms8,
                                                    tls.mpre64.data() + static_cast<size_t>(i) * msp64, MI);
                                    tls.mpre64_p[i] = tls.mpre64.data() + static_cast<size_t>(i) * msp64;
                                }
                            } else if (d_q8k) {
                                quantize_q8_K(m_i, tls.mq8k.data() + static_cast<size_t>(i) * ms8k, MI);
                            } else {
                                quantize_q8_0(m_i, tls.mq8.data()  + static_cast<size_t>(i) * ms8,  MI);
                            }
                        }
                        if (use_tmac) {
                            matvec_tmac_q2_batch(dp, MI, 0, H, tls.mtmac64_p.data(), nt, tls.yp_d.data());
                        } else if (use_vq256) {
                            matvec_q2_0_vq256_4d_q8_batch(dp, d_rs, MI, 0, H, tls.mq8_p.data(), nt, tls.yp_d.data());
                        } else if (use_vq_simd) {
                            matvec_q2_0_vq16_pre_batch(dp, d_rs, MI, 0, H, tls.mpre64_p.data(), nt, tls.yp_d.data());
                        } else if (routed_dn_q2) {
                            matvec_q2_0_pre_batch(dp, d_rs, MI, 0, H, tls.mpre64_p.data(), nt, tls.yp_d.data(), cfg_.q2_sym);
                        } else {
                            matvec_rows_batch(ly.ffn_down_exps->type, dp, d_rs, MI, 0, H, tls.mf_p.data(), tls.mq8_p.data(), tls.mq8k_p.data(), nt, tls.yp_d.data());
                        }
                    }
                }
            });
            if (cache_.enabled()) cache_.release_pin_batch(slots.data(), static_cast<int>(slots.size()));
        }

        // Parallel accumulation into out_b in EXACT top-k order per token -> 100% bit-exact parity with run_moe_step!
        auto do_reduce = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * dst = out_b + static_cast<size_t>(t) * H;
                const int ka = tok_ka[t];
                for (int k = 0; k < ka; ++k) {
                    const int slot = tok_slot[t * K + k];
                    if (slot < 0) continue;
                    const float w = tok_w[t * K + k];
                    const float * src = b_partial_y_.data() + static_cast<size_t>(slot) * static_cast<size_t>(H);
                    int j = 0;
#if defined(__aarch64__)
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (; j + 3 < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(src + j), vw));
#elif defined(__AVX2__) && defined(__FMA__)
                    const __m256 vw = _mm256_set1_ps(w);
                    for (; j + 7 < H; j += 8) _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(_mm256_loadu_ps(src + j), vw, _mm256_loadu_ps(dst + j)));
#endif
                    for (; j < H; ++j) dst[j] += src[j] * w;
                }
            }
        };
        if (B >= 8) pool_->parallel_steal(B, 2, do_reduce);
        else do_reduce(0, B);
    }

    void compute_lm_head_batch(const float * const * h_ptrs, int B, float * const * out_ptrs) {
        if (B <= 0) return;
        if (B == 1) {
            compute_lm_head(h_ptrs[0], out_ptrs[0]);
            return;
        }
        const int H = cfg_.n_embd;
        const int V = cfg_.vocab_size;
        const bool uq8k = needs_q8k(lm_head_->type);
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<BlockQ8_0> q8_buf(static_cast<size_t>(B) * s8);
        std::vector<BlockQ8_K> q8k_buf(static_cast<size_t>(B) * s8k);
        std::vector<const BlockQ8_0 *> q8_p(static_cast<size_t>(B));
        std::vector<const BlockQ8_K *> q8k_p(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            q8_p[i]  = q8_buf.data()  + static_cast<size_t>(i) * s8;
            q8k_p[i] = q8k_buf.data() + static_cast<size_t>(i) * s8k;
            if (uq8k) quantize_q8_K(h_ptrs[i], q8k_buf.data() + static_cast<size_t>(i) * s8k, H);
            else      quantize_q8_0(h_ptrs[i], q8_buf.data()  + static_cast<size_t>(i) * s8,  H);
        }
        const size_t rs = lm_head_->row_bytes();
        auto eval_groups_b = [&](const std::vector<int32_t> & groups,
                                 const float * const * hp, const BlockQ8_0 * const * qp8,
                                 const BlockQ8_K * const * qp8k, int nb_b, float * const * op) {
            const int ng = static_cast<int>(groups.size());
            if (ng <= 0) return;
            pool_->parallel_steal(ng, 64, [&](int g0, int g1) {
                int i = g0;
                while (i < g1) {
                    const int r_start = groups[i];
                    int r_end = std::min(V, r_start + 4);
                    while (i + 1 < g1 && groups[i + 1] == r_end) {
                        ++i;
                        r_end = std::min(V, groups[i] + 4);
                    }
                    matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, r_start, r_end,
                                      hp, qp8, qp8k, nb_b, op);
                    for (int r = r_start; r < r_end; ++r) {
                        if (!codec_keep_mask_[static_cast<size_t>(r)]) {
                            for (int b = 0; b < nb_b; ++b) op[b][r] = -1e9f;
                        }
                    }
                    ++i;
                }
            });
        };

        const int hot_n = std::min(V, 32768);
        const int sp_start = std::max(hot_n, V - 1024);
        if (opts_.hot_head_tau > 0.0f && V > hot_n) {
            for (int b = 0; b < B; ++b) std::fill(out_ptrs[b], out_ptrs[b] + V, -1e9f);
            if (codec_active_) {
                eval_groups_b(codec_hot_groups_, h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
            } else {
                pool_->parallel_steal(hot_n, 256, [&](int r0, int r1) {
                    matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, r0, r1, h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
                });
                if (V > sp_start) {
                    pool_->parallel_steal(V - sp_start, 256, [&](int o0, int o1) {
                        matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, sp_start + o0, sp_start + o1, h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
                    });
                }
            }
            // Check per-token confidence margin (top1 - top2 >= tau -> skip cold 97K rows!)
            std::vector<const float *> uc_h;
            std::vector<const BlockQ8_0 *> uc_q8;
            std::vector<const BlockQ8_K *> uc_q8k;
            std::vector<float *> uc_out;
            uc_h.reserve(B); uc_q8.reserve(B); uc_q8k.reserve(B); uc_out.reserve(B);
            for (int b = 0; b < B; ++b) {
                const float * d = out_ptrs[b];
                float t1 = -1e30f, t2 = -1e30f;
                for (int r = 0; r < hot_n; ++r) {
                    const float v = d[r];
                    if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) { t2 = v; }
                }
                for (int r = sp_start; r < V; ++r) {
                    const float v = d[r];
                    if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) { t2 = v; }
                }
                if ((t1 - t2) < opts_.hot_head_tau) {
                    uc_h.push_back(h_ptrs[b]);
                    uc_q8.push_back(q8_p[b]);
                    uc_q8k.push_back(q8k_p[b]);
                    uc_out.push_back(out_ptrs[b]);
                }
            }
            const int n_uc = static_cast<int>(uc_out.size());
            if (n_uc > 0) {
                if (codec_active_) {
                    eval_groups_b(codec_cold_groups_, uc_h.data(), uc_q8.data(), uc_q8k.data(), n_uc, uc_out.data());
                } else if (sp_start > hot_n) {
                    pool_->parallel_steal(sp_start - hot_n, 512, [&](int o0, int o1) {
                        matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, hot_n + o0, hot_n + o1,
                                          uc_h.data(), uc_q8.data(), uc_q8k.data(), n_uc, uc_out.data());
                    });
                }
            }
            return;
        }
        if (codec_active_) {
            for (int b = 0; b < B; ++b) std::fill(out_ptrs[b], out_ptrs[b] + V, -1e9f);
            eval_groups_b(codec_4r_groups_, h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
            return;
        }
        pool_->parallel_steal(V, 512, [&](int r0, int r1) {
            matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, r0, r1,
                              h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
        });
    }

    void compute_lm_head(const float * h, float * out) {
        const int H = cfg_.n_embd;
        const int V = cfg_.vocab_size;
        if (needs_q8k(lm_head_->type)) quantize_q8_K(h, x_q8k_.data(), H);
        else quantize_q8_0(h, x_q8_.data(), H);
        const size_t rs = lm_head_->row_bytes();

        auto eval_groups_1 = [&](const std::vector<int32_t> & groups) {
            const int ng = static_cast<int>(groups.size());
            if (ng <= 0) return;
            pool_->parallel_steal(ng, 64, [&](int g0, int g1) {
                int i = g0;
                while (i < g1) {
                    const int r_start = groups[i];
                    int r_end = std::min(V, r_start + 4);
                    while (i + 1 < g1 && groups[i + 1] == r_end) {
                        ++i;
                        r_end = std::min(V, groups[i] + 4);
                    }
                    matvec_rows(lm_head_->type, lm_head_->data, rs, H, r_start, r_end,
                                h, x_q8_.data(), x_q8k_.data(), out);
                    for (int r = r_start; r < r_end; ++r) {
                        if (!codec_keep_mask_[static_cast<size_t>(r)]) out[r] = -1e9f;
                    }
                    ++i;
                }
            });
        };

        const int hot_n = std::min(V, 32768);
        const int sp_start = std::max(hot_n, V - 1024);
        if (opts_.hot_head_tau > 0.0f && V > hot_n) {
            std::fill(out, out + V, -1e9f);
            if (codec_active_) {
                eval_groups_1(codec_hot_groups_);
            } else {
                pool_->parallel_steal(hot_n, 256, [&](int r0, int r1) {
                    matvec_rows(lm_head_->type, lm_head_->data, rs, H, r0, r1, h, x_q8_.data(), x_q8k_.data(), out);
                });
                if (V > sp_start) {
                    pool_->parallel_steal(V - sp_start, 256, [&](int o0, int o1) {
                        matvec_rows(lm_head_->type, lm_head_->data, rs, H, sp_start + o0, sp_start + o1, h, x_q8_.data(), x_q8k_.data(), out);
                    });
                }
            }
            float t1 = -1e30f, t2 = -1e30f;
            for (int r = 0; r < hot_n; ++r) {
                const float v = out[r];
                if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) { t2 = v; }
            }
            for (int r = sp_start; r < V; ++r) {
                const float v = out[r];
                if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) { t2 = v; }
            }
            if ((t1 - t2) >= opts_.hot_head_tau) return;
            if (codec_active_) {
                eval_groups_1(codec_cold_groups_);
            } else if (sp_start > hot_n) {
                pool_->parallel_steal(sp_start - hot_n, 512, [&](int o0, int o1) {
                    matvec_rows(lm_head_->type, lm_head_->data, rs, H, hot_n + o0, hot_n + o1, h, x_q8_.data(), x_q8k_.data(), out);
                });
            }
            return;
        }
        if (codec_active_) {
            std::fill(out, out + V, -1e9f);
            eval_groups_1(codec_4r_groups_);
            return;
        }
        pool_->parallel_steal(V, 512, [&](int r0, int r1) {
            matvec_rows(lm_head_->type, lm_head_->data, rs, H, r0, r1, h, x_q8_.data(), x_q8k_.data(), out);
        });
    }

    // ========================================================================
    // Native TARKH v1 Loader + Inference Engine (Zero-Copy mmap, K8V4 + PagedKvStore)
    // ========================================================================
    void load_tarkh_config(const std::string & dir) {
        const std::string cfg_path = dir + "/config.json";
        qc::tarkh::JsonValue parsed_root;
        const qc::tarkh::JsonValue * root_ptr = nullptr;
        if (tarkh_file_.has_embedded_file("config.json")) {
            parsed_root = qc::tarkh::JsonParser(tarkh_file_.embedded_file("config.json")).parse();
            root_ptr = &parsed_root;
        } else if (minicpm5_tarkh_detail::file_exists(cfg_path)) {
            const std::string text = minicpm5_tarkh_detail::read_text_file(cfg_path);
            parsed_root = qc::tarkh::JsonParser(text).parse();
            root_ptr = &parsed_root;
        } else {
            const auto & jm = tarkh_file_.meta_json();
            if (jm.is_object()) {
                if (const auto * jmod = jm.find("model"); jmod && jmod->is_object()) {
                    if (const auto * jc = jmod->find("config"); jc && jc->is_object()) {
                        root_ptr = jc;
                    }
                }
            }
        }
        if (!root_ptr || !root_ptr->is_object()) {
            throw std::runtime_error("MiniCPM5 TARKH: missing config.json and header meta.model.config");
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
        auto get_s = [&](const char * k, const std::string & def) -> std::string {
            if (const auto * v = tc.find(k); v && v->is_string()) return v->sval;
            if (const auto * v = root.find(k); v && v->is_string()) return v->sval;
            return def;
        };

        cfg_.n_layer        = get_i("num_hidden_layers", 28);
        cfg_.n_embd         = get_i("hidden_size", 2048);
        cfg_.n_ff           = get_i("intermediate_size", 8192);
        cfg_.n_head         = get_i("num_attention_heads", 32);
        cfg_.n_head_kv      = get_i("num_key_value_heads", 2);
        cfg_.head_dim       = get_i("head_dim", cfg_.n_embd / std::max(1, cfg_.n_head));
        const float prf     = get_f("partial_rotary_factor", 1.0f);
        cfg_.rot_dim        = std::max(2, static_cast<int>(std::lround(cfg_.head_dim * prf)) & ~1);
        float rtheta        = get_f("rope_theta", -1.0f);
        if (rtheta <= 0.0f) {
            if (const auto * rp = tc.find("rope_parameters"); rp && rp->is_object()) {
                if (const auto * rt = rp->find("rope_theta"); rt && rt->is_number()) {
                    rtheta = static_cast<float>(rt->as_double());
                }
            }
        }
        if (rtheta <= 0.0f) {
            if (const auto * rp = root.find("rope_parameters"); rp && rp->is_object()) {
                if (const auto * rt = rp->find("rope_theta"); rt && rt->is_number()) {
                    rtheta = static_cast<float>(rt->as_double());
                }
            }
        }
        cfg_.rope_theta           = (rtheta > 0.0f) ? rtheta : 5000000.0f;
        cfg_.rms_eps              = get_f("rms_norm_eps", 1e-6f);
        cfg_.n_expert             = get_i("n_routed_experts", get_i("num_experts", 160));
        cfg_.n_expert_used        = get_i("num_experts_per_tok", 16);
        cfg_.n_expert_shared      = get_i("n_shared_experts", 1);
        cfg_.n_ff_exp             = get_i("moe_intermediate_size", 512);
        cfg_.n_ff_shexp           = cfg_.n_ff_exp * std::max(0, cfg_.n_expert_shared);
        cfg_.n_dense_lead         = get_i("first_k_dense_replace", 1);
        cfg_.expert_weights_norm  = get_b("norm_topk_prob", true);
        cfg_.expert_weights_scale = get_f("routed_scaling_factor", 3.66f);
        const std::string sfunc   = get_s("scoring_func", "sigmoid");
        cfg_.expert_gating_func   = (sfunc == "softmax") ? 1 : 2;
        cfg_.use_gated_attention  = get_b("use_gated_attention", true);
        cfg_.n_group              = get_i("n_group", 1);
        cfg_.topk_group           = get_i("topk_group", 1);
        cfg_.vocab_size           = get_i("vocab_size", 130560);
        cfg_.n_vocab              = cfg_.vocab_size;
        cfg_.max_ctx              = std::max(1, opts_.max_ctx);
    }

    void load_tarkh_weights() {
        std::string prefix = "model.";
        if (!tarkh_file_.has_tensor("model.embed_tokens.weight") &&
            !tarkh_file_.has_tensor("model.layers.0.input_layernorm.weight")) {
            if (tarkh_file_.has_tensor("model.language_model.embed_tokens.weight")) {
                prefix = "model.language_model.";
            } else if (tarkh_file_.has_tensor("embed_tokens.weight")) {
                prefix = "";
            }
        }

        const int H = cfg_.n_embd;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;

        tarkh_embed_.bind(tarkh_file_, prefix + "embed_tokens.weight");
        tarkh_embed_.madvise_random();
        if (tarkh_embed_.dim != H) {
            throw std::runtime_error("MiniCPM5 TARKH: embed_tokens dim mismatch");
        }
        if (cfg_.vocab_size <= 0 || cfg_.vocab_size > tarkh_embed_.rows) {
            cfg_.vocab_size = tarkh_embed_.rows;
        }
        cfg_.n_vocab = cfg_.vocab_size;

        tarkh_out_norm_ = tarkh_file_.decode_orig_f32(prefix + "norm.weight");
        if (static_cast<int>(tarkh_out_norm_.size()) != H) {
            throw std::runtime_error("MiniCPM5 TARKH: norm.weight size mismatch");
        }

        if (tarkh_file_.has_tensor("lm_head.weight")) {
            tarkh_lm_head_.bind(tarkh_file_, "lm_head.weight", -1, H);
        } else {
            tarkh_lm_head_.bind(tarkh_file_, prefix + "embed_tokens.weight", -1, H);
        }
        if (tarkh_lm_head_.N < cfg_.vocab_size) {
            throw std::runtime_error("MiniCPM5 TARKH: lm_head rows < vocab_size");
        }
        tarkh_exact_head_idx_.build(tarkh_lm_head_, pool_);

        layers_.resize(static_cast<size_t>(cfg_.n_layer));
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const std::string lp = prefix + "layers." + std::to_string(l) + ".";
            auto & ly = layers_[static_cast<size_t>(l)];

            ly.f_attn_norm = tarkh_file_.decode_orig_f32(lp + "input_layernorm.weight");
            ly.f_ffn_norm  = tarkh_file_.decode_orig_f32(lp + "post_attention_layernorm.weight");
            if (static_cast<int>(ly.f_attn_norm.size()) != H || static_cast<int>(ly.f_ffn_norm.size()) != H) {
                throw std::runtime_error("MiniCPM5 TARKH: layernorm size mismatch at layer " + std::to_string(l));
            }

            const int expect_q_n = cfg_.use_gated_attention ? (2 * q_dim) : q_dim;
            ly.f_wq.bind(tarkh_file_, lp + "self_attn.q_proj.weight", expect_q_n, H);
            ly.f_wk.bind(tarkh_file_, lp + "self_attn.k_proj.weight", kv_dim, H);
            ly.f_wv.bind(tarkh_file_, lp + "self_attn.v_proj.weight", kv_dim, H);
            ly.f_wo.bind(tarkh_file_, lp + "self_attn.o_proj.weight", H, q_dim);

            ly.f_is_moe = tarkh_file_.has_tensor(lp + "mlp.gate.weight");
            if (!ly.f_is_moe) {
                ly.f_dense_gate.bind(tarkh_file_, lp + "mlp.gate_proj.weight", cfg_.n_ff, H);
                ly.f_dense_up.bind(tarkh_file_,   lp + "mlp.up_proj.weight",   cfg_.n_ff, H);
                ly.f_dense_down.bind(tarkh_file_, lp + "mlp.down_proj.weight", H, cfg_.n_ff);
            } else {
                const int E = cfg_.n_expert;
                const int MI = cfg_.n_ff_exp;
                ly.f_router.bind(tarkh_file_, lp + "mlp.gate.weight", E, H);
                const std::string bias_name = lp + "mlp.gate.e_score_correction_bias";
                if (tarkh_file_.has_tensor(bias_name)) {
                    ly.f_exp_bias = tarkh_file_.decode_orig_f32(bias_name);
                    if (static_cast<int>(ly.f_exp_bias.size()) != E) {
                        throw std::runtime_error("MiniCPM5 TARKH: e_score_correction_bias size mismatch at layer " + std::to_string(l));
                    }
                }

                // Support BOTH fused split-half `.gate_up` + `.down` AND separate `{gate,up,down}_proj.weight` layouts!
                if (tarkh_file_.has_tensor(lp + "mlp.experts.0.gate_up")) {
                    ly.f_exp_gate_up.resize(static_cast<size_t>(E));
                    ly.f_exp_down.resize(static_cast<size_t>(E));
                    for (int e = 0; e < E; ++e) {
                        const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                        ly.f_exp_gate_up[static_cast<size_t>(e)].bind(tarkh_file_, ep + "gate_up", 2 * MI, H);
                        const std::string dn = tarkh_file_.has_tensor(ep + "down") ? (ep + "down") : (ep + "down_proj.weight");
                        ly.f_exp_down[static_cast<size_t>(e)].bind(tarkh_file_, dn, H, MI);
                    }
                } else if (tarkh_file_.has_tensor(lp + "mlp.experts.0.gate_proj.weight")) {
                    ly.f_exp_gate.resize(static_cast<size_t>(E));
                    ly.f_exp_up.resize(static_cast<size_t>(E));
                    ly.f_exp_down.resize(static_cast<size_t>(E));
                    for (int e = 0; e < E; ++e) {
                        const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                        ly.f_exp_gate[static_cast<size_t>(e)].bind(tarkh_file_, ep + "gate_proj.weight", MI, H);
                        ly.f_exp_up[static_cast<size_t>(e)].bind(tarkh_file_,   ep + "up_proj.weight",   MI, H);
                        ly.f_exp_down[static_cast<size_t>(e)].bind(tarkh_file_, ep + "down_proj.weight", H, MI);
                    }
                } else {
                    throw std::runtime_error("MiniCPM5 TARKH: missing MoE experts at layer " + std::to_string(l));
                }

                std::string sp;
                if (tarkh_file_.has_tensor(lp + "mlp.shared_experts.gate_proj.weight")) {
                    sp = lp + "mlp.shared_experts.";
                } else if (tarkh_file_.has_tensor(lp + "mlp.shared_expert.gate_proj.weight")) {
                    sp = lp + "mlp.shared_expert.";
                }
                if (!sp.empty()) {
                    ly.f_has_shexp = true;
                    ly.f_sh_gate.bind(tarkh_file_, sp + "gate_proj.weight", -1, H);
                    const int sh_mi = ly.f_sh_gate.N;
                    if (sh_mi > cfg_.n_ff_shexp) cfg_.n_ff_shexp = sh_mi;
                    ly.f_sh_up.bind(tarkh_file_,   sp + "up_proj.weight",   sh_mi, H);
                    ly.f_sh_down.bind(tarkh_file_, sp + "down_proj.weight", H, sh_mi);
                }
            }
        }
        attach_tarkh_vk_prefill(vk_tarkh_active_ ? &vk_ : nullptr);
    }

    void init_quanta_expert_pool(const qc::QuantaPoolMemInfo & mem_snapshot, uint64_t kv_working_bytes) {
        if (!tarkh_mode_ || tarkh_file_.fd() < 0 || !tarkh_file_.file_bytes() || tarkh_file_.file_size() == 0u) {
            return;
        }
        std::vector<int> layer_n_exps(static_cast<size_t>(cfg_.n_layer), 0);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & ly = layers_[static_cast<size_t>(l)];
            if (ly.f_is_moe && ly.f_router.N > 0) {
                layer_n_exps[static_cast<size_t>(l)] = ly.f_router.N;
            }
        }
        qc::QuantaPoolConfig scfg{};
        scfg.n_layer          = cfg_.n_layer;
        scfg.fd               = tarkh_file_.fd();
        scfg.file_base        = tarkh_file_.file_bytes();
        scfg.file_size        = tarkh_file_.file_size();
        scfg.file_path        = tarkh_file_.path();
        scfg.core_bytes       = qc::QuantaExpertPool::estimate_tarkh_core_bytes(tarkh_file_);
        scfg.kv_working_bytes = kv_working_bytes;
        scfg.mem_snapshot     = mem_snapshot;
        scfg.tag              = "minicpm5";

        auto to_mat_in = [](const minicpm5_tarkh_detail::TarkhLinear & W) -> qc::QuantaMatrixInput {
            if (W.kind == qc::tarkh::StorageKind::TarkhVQ) {
                return qc::QuantaMatrixInput::from_tvq(W.tvq);
            }
            if (W.kind == qc::tarkh::StorageKind::TarkhBCQ) {
                return qc::QuantaMatrixInput::from_hbcq(W.hbcq);
            }
            return qc::QuantaMatrixInput{};
        };

        const bool ok = quanta_pool_.init(scfg, layer_n_exps, [&](int l, int e, qc::QuantaExpertInput & out) -> bool {
            const auto & ly = layers_[static_cast<size_t>(l)];
            if (!ly.f_is_moe) return false;
            const size_t ei = static_cast<size_t>(e);
            if (!ly.f_exp_gate_up.empty()) {
                if (ei >= ly.f_exp_gate_up.size() || ei >= ly.f_exp_down.size()) return false;
                out.fused_gu = true;
                out.mats[0]  = to_mat_in(ly.f_exp_gate_up[ei]);
                out.mats[1]  = to_mat_in(ly.f_exp_down[ei]);
                return out.mats[0].valid() && out.mats[1].valid();
            }
            if (ei >= ly.f_exp_gate.size() || ei >= ly.f_exp_up.size() || ei >= ly.f_exp_down.size()) {
                return false;
            }
            out.fused_gu = false;
            out.mats[0]  = to_mat_in(ly.f_exp_gate[ei]);
            out.mats[1]  = to_mat_in(ly.f_exp_up[ei]);
            out.mats[2]  = to_mat_in(ly.f_exp_down[ei]);
            return out.mats[0].valid() && out.mats[1].valid() && out.mats[2].valid();
        });
        if (ok) {
            quanta_pool_.try_preseed_from_tarkh_meta(tarkh_file_, pool_);
        }
    }

    void init_vk_tarkh_prefill() {
        vk_tarkh_active_ = false;
        vk_gpu_name_.clear();
        const std::string mode = normalize_compute_mode(opts_.compute_mode);
        // Tarkh v2.2.1: With MFlashKV-Edge (10 MiB KV RAM) + TVQ DP4A+SplitN + release_prefill_stage()
        // + unlocked wq/sh_exp GPU prefill, Hybrid Vulkan boosts MiniCPM5 prefill substantially on
        // Adreno UMA SoCs with zero decode regression (0 majflt); --compute-mode cpu forces CPU-only.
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
        for (auto & ly : layers_) {
            ly.f_wq.vk_prefill = vk_ptr;
            ly.f_wk.vk_prefill = vk_ptr;
            ly.f_wv.vk_prefill = vk_ptr;
            ly.f_wo.vk_prefill = vk_ptr;
            ly.f_dense_gate.vk_prefill = vk_ptr;
            ly.f_dense_up.vk_prefill = vk_ptr;
            ly.f_dense_down.vk_prefill = vk_ptr;
            ly.f_router.vk_prefill = nullptr;
            // Detach vk_prefill from tiny routed MoE experts so all CPU worker threads run lock-free!
            for (auto & e : ly.f_exp_gate_up) e.vk_prefill = nullptr;
            for (auto & e : ly.f_exp_gate) e.vk_prefill = nullptr;
            for (auto & e : ly.f_exp_up) e.vk_prefill = nullptr;
            for (auto & e : ly.f_exp_down) e.vk_prefill = nullptr;
            ly.f_sh_gate.vk_prefill = vk_ptr;
            ly.f_sh_up.vk_prefill = vk_ptr;
            ly.f_sh_down.vk_prefill = vk_ptr;
        }
    }

    size_t tarkh_get_a8_idx(const float * x, int K, int rot_in, const uint32_t * sign_in_bits,
                           const void * perm_in_ptr = nullptr, bool perm_in_is_u16 = false,
                           bool need_tvq2d = false, bool need_hbcq = false) {
        for (size_t i = 0; i < tarkh_a8_cache_.size(); ++i) {
            auto & s = tarkh_a8_cache_[i];
            if (s.K == K && s.rot_in == rot_in && s.sign_in_bits == sign_in_bits && s.perm_in_ptr == perm_in_ptr) {
                if (need_tvq2d) qc::tarkh::ensure_tvq2d(s.xq);
                if (need_hbcq) qc::tarkh::ensure_hbcq_lut(s.xq);
                return i;
            }
        }
        tarkh_a8_cache_.emplace_back();
        auto & slot = tarkh_a8_cache_.back();
        slot.K = K;
        slot.rot_in = rot_in;
        slot.sign_in_bits = sign_in_bits;
        slot.perm_in_ptr = perm_in_ptr;
        qc::tarkh::quantize_a8_tvq(x, K, rot_in, sign_in_bits, perm_in_ptr, perm_in_is_u16, need_tvq2d, slot.xq, need_hbcq);
        return tarkh_a8_cache_.size() - 1;
    }

    void tarkh_proj_1(const minicpm5_tarkh_detail::TarkhLinear & lin, const float * x, float * y, bool reuse_cache) {
        if (lin.uses_a8() && reuse_cache) {
            const size_t idx = tarkh_get_a8_idx(x, lin.K, lin.rot_in, lin.sign_in_bits,
                                               lin.perm_in_ptr, lin.perm_in_is_u16, lin.needs_tvq2d(), lin.needs_hbcq());
            lin.matvec_preq(tarkh_a8_cache_[idx].xq, x, y, pool_);
        } else {
            lin.matvec_f32(x, y, pool_);
        }
    }

    size_t tarkh_get_a8_batch_idx(const float * const * xs, int B, int K, int rot_in, const uint32_t * sign_in_bits,
                                 const void * perm_in_ptr = nullptr, bool perm_in_is_u16 = false,
                                 bool need_tvq2d = false, bool need_hbcq = false) {
        for (size_t i = 0; i < tarkh_a8_batch_cache_.size(); ++i) {
            auto & s = tarkh_a8_batch_cache_[i];
            if (s.B == B && s.K == K && s.rot_in == rot_in && s.sign_in_bits == sign_in_bits && s.perm_in_ptr == perm_in_ptr) {
                if (need_tvq2d) {
                    for (int t = 0; t < B; ++t) qc::tarkh::ensure_tvq2d(s.xqs[static_cast<size_t>(t)]);
                }
                if (need_hbcq) {
                    for (int t = 0; t < B; ++t) qc::tarkh::ensure_hbcq_lut(s.xqs[static_cast<size_t>(t)]);
                }
                return i;
            }
        }
        tarkh_a8_batch_cache_.emplace_back();
        auto & slot = tarkh_a8_batch_cache_.back();
        slot.B = B;
        slot.K = K;
        slot.rot_in = rot_in;
        slot.sign_in_bits = sign_in_bits;
        slot.perm_in_ptr = perm_in_ptr;
        slot.xqs.resize(static_cast<size_t>(B));
        if (B >= 2 && pool_ && pool_->n_threads() > 1) {
            pool_->parallel_steal(B, 1, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    qc::tarkh::quantize_a8_tvq(xs[t], K, rot_in, sign_in_bits, perm_in_ptr, perm_in_is_u16, need_tvq2d,
                                              slot.xqs[static_cast<size_t>(t)], need_hbcq);
                }
            });
        } else {
            for (int t = 0; t < B; ++t) {
                qc::tarkh::quantize_a8_tvq(xs[t], K, rot_in, sign_in_bits, perm_in_ptr, perm_in_is_u16, need_tvq2d,
                                          slot.xqs[static_cast<size_t>(t)], need_hbcq);
            }
        }
        return tarkh_a8_batch_cache_.size() - 1;
    }

    void tarkh_proj_batch(const minicpm5_tarkh_detail::TarkhLinear & lin, const float * const * xs, int B,
                         float * const * ys, bool reuse_cache) {
        if (lin.uses_a8() && reuse_cache) {
            const size_t idx = tarkh_get_a8_batch_idx(xs, B, lin.K, lin.rot_in, lin.sign_in_bits,
                                                     lin.perm_in_ptr, lin.perm_in_is_u16, lin.needs_tvq2d(), lin.needs_hbcq());
            const auto * xqs = tarkh_a8_batch_cache_[idx].xqs.data();
            lin.matmul_batch_preq(xqs, xs, B, ys, pool_);
        } else {
            lin.matmul_batch_f32(xs, B, ys, pool_);
        }
    }

    void run_attn_step_tarkh(int l, const MiniCpm5Layer & ly, const float * xn, float * out) {
        const int NH = cfg_.n_head;
        const int HD = cfg_.head_dim;

        tarkh_a8_cache_.clear();
        const bool can_fuse_qkv =
            pool_ && pool_->n_threads() > 1 &&
            ly.f_wq.kind == qc::tarkh::StorageKind::TarkhVQ &&
            ly.f_wk.kind == qc::tarkh::StorageKind::TarkhVQ &&
            ly.f_wv.kind == qc::tarkh::StorageKind::TarkhVQ &&
            ly.f_wq.rot_in == ly.f_wk.rot_in && ly.f_wq.rot_in == ly.f_wv.rot_in &&
            ly.f_wq.sign_in_bits == ly.f_wk.sign_in_bits && ly.f_wq.sign_in_bits == ly.f_wv.sign_in_bits &&
            ly.f_wq.perm_in_ptr == ly.f_wk.perm_in_ptr && ly.f_wq.perm_in_ptr == ly.f_wv.perm_in_ptr &&
            ly.f_wq.tvq.rot_out == 1 && ly.f_wk.tvq.rot_out == 1 && ly.f_wv.tvq.rot_out == 1 &&
            (ly.f_wq.N % (2 * HD) == 0) && (ly.f_wk.N % 4 == 0) && (ly.f_wv.N % 4 == 0);
        if (can_fuse_qkv) {
            const bool need2d = ly.f_wq.needs_tvq2d() || ly.f_wk.needs_tvq2d() || ly.f_wv.needs_tvq2d();
            const size_t idx = tarkh_get_a8_idx(xn, ly.f_wq.K, ly.f_wq.rot_in, ly.f_wq.sign_in_bits,
                                                ly.f_wq.perm_in_ptr, ly.f_wq.perm_in_is_u16, need2d);
            const auto * xqp = &tarkh_a8_cache_[idx].xq;
            float * yq = cfg_.use_gated_attention ? tarkh_q_full_.data() : q_buf_.data();
            float * yk = k_buf_.data();
            float * yv = v_buf_.data();
            const int nq = ly.f_wq.N, nk = ly.f_wk.N, nv = ly.f_wv.N;
            const int grain = cfg_.use_gated_attention ? (2 * HD) : 64;
            pool_->parallel_steal(nq + nk + nv, grain, [&](int r0, int r1) {
                if (r0 < nq) {
                    const int qa = r0, qb = std::min(r1, nq);
                    qc::tarkh::matmul_batch_q8(ly.f_wq.tvq, xqp, 1, &yq, nullptr, qa, qb);
                    if (cfg_.use_gated_attention) {
                        const int h0 = qa / (2 * HD), h1 = qb / (2 * HD);
                        for (int h = h0; h < h1; ++h) {
                            const float * src = yq + static_cast<size_t>(h) * static_cast<size_t>(2 * HD);
                            std::memcpy(q_buf_.data()    + static_cast<size_t>(h) * HD, src,      static_cast<size_t>(HD) * sizeof(float));
                            std::memcpy(gate_buf_.data() + static_cast<size_t>(h) * HD, src + HD, static_cast<size_t>(HD) * sizeof(float));
                        }
                    }
                }
                if (r1 > nq && r0 < nq + nk) {
                    qc::tarkh::matmul_batch_q8(ly.f_wk.tvq, xqp, 1, &yk, nullptr, std::max(0, r0 - nq), std::min(nk, r1 - nq));
                }
                if (r1 > nq + nk) {
                    qc::tarkh::matmul_batch_q8(ly.f_wv.tvq, xqp, 1, &yv, nullptr, std::max(0, r0 - nq - nk), std::min(nv, r1 - nq - nk));
                }
            });
        } else {
            if (cfg_.use_gated_attention) {
                tarkh_proj_1(ly.f_wq, xn, tarkh_q_full_.data(), /*reuse_cache=*/true);
                for (int h = 0; h < NH; ++h) {
                    const float * src = tarkh_q_full_.data() + static_cast<size_t>(h) * static_cast<size_t>(2 * HD);
                    std::memcpy(q_buf_.data()    + static_cast<size_t>(h) * HD, src,      static_cast<size_t>(HD) * sizeof(float));
                    std::memcpy(gate_buf_.data() + static_cast<size_t>(h) * HD, src + HD, static_cast<size_t>(HD) * sizeof(float));
                }
            } else {
                tarkh_proj_1(ly.f_wq, xn, q_buf_.data(), /*reuse_cache=*/true);
            }
            tarkh_proj_1(ly.f_wk, xn, k_buf_.data(), /*reuse_cache=*/true);
            tarkh_proj_1(ly.f_wv, xn, v_buf_.data(), /*reuse_cache=*/true);
        }

        run_attn_kv_core_step(l);
        tarkh_a8_cache_.clear();
        tarkh_proj_1(ly.f_wo, aout_buf_.data(), out, /*reuse_cache=*/true);
    }

    void run_attn_batch_tarkh(int l, const MiniCpm5Layer & ly, int B, const float * xn_b, float * out_b, bool exact_last_tok = true) {
        const int H = cfg_.n_embd;
        const int NH = cfg_.n_head;
        const int HD = cfg_.head_dim;
        const int q_dim = NH * HD;
        const int kv_dim = cfg_.n_head_kv * HD;

        tarkh_a8_batch_cache_.clear();
        for (int t = 0; t < B; ++t) tarkh_xs_tmp_[static_cast<size_t>(t)] = xn_b + static_cast<size_t>(t) * H;

        // Tarkh-Turbo v16.3: Single-barrier Fused QKV + in-thread Q/Gate deinterleave for TarkhVQ!
        // Saves 56 thread barriers/rd + keeps quantized A8 input L1D-hot across Q, K, V!
        // For prefill (B >= 32) when Vulkan GPU prefill is attached, let f_wq (N=8192 gated!) use Adreno SplitN GPU!
        const bool can_fuse_qkv =
            pool_ && pool_->n_threads() > 1 &&
            !(B >= 32 && ly.f_wq.vk_prefill) &&
            ly.f_wq.kind == qc::tarkh::StorageKind::TarkhVQ &&
            ly.f_wk.kind == qc::tarkh::StorageKind::TarkhVQ &&
            ly.f_wv.kind == qc::tarkh::StorageKind::TarkhVQ &&
            ly.f_wq.rot_in == ly.f_wk.rot_in && ly.f_wq.rot_in == ly.f_wv.rot_in &&
            ly.f_wq.sign_in_bits == ly.f_wk.sign_in_bits && ly.f_wq.sign_in_bits == ly.f_wv.sign_in_bits &&
            ly.f_wq.perm_in_ptr == ly.f_wk.perm_in_ptr && ly.f_wq.perm_in_ptr == ly.f_wv.perm_in_ptr &&
            ly.f_wq.tvq.rot_out == 1 && ly.f_wk.tvq.rot_out == 1 && ly.f_wv.tvq.rot_out == 1 &&
            (ly.f_wq.N % (2 * HD) == 0) && (ly.f_wk.N % 4 == 0) && (ly.f_wv.N % 4 == 0);

        if (can_fuse_qkv) {
            const bool need2d = ly.f_wq.needs_tvq2d() || ly.f_wk.needs_tvq2d() || ly.f_wv.needs_tvq2d();
            const size_t idx = tarkh_get_a8_batch_idx(tarkh_xs_tmp_.data(), B, ly.f_wq.K, ly.f_wq.rot_in,
                                                     ly.f_wq.sign_in_bits, ly.f_wq.perm_in_ptr,
                                                     ly.f_wq.perm_in_is_u16, need2d);
            const auto * xqs = tarkh_a8_batch_cache_[idx].xqs.data();
            const int q_full_dim = cfg_.use_gated_attention ? (2 * q_dim) : q_dim;
            float * yq[64];
            float * yk[64];
            float * yv[64];
            std::vector<float *> yq_vec, yk_vec, yv_vec;
            float ** yqp = (B <= 64) ? yq : (yq_vec.resize(static_cast<size_t>(B)), yq_vec.data());
            float ** ykp = (B <= 64) ? yk : (yk_vec.resize(static_cast<size_t>(B)), yk_vec.data());
            float ** yvp = (B <= 64) ? yv : (yv_vec.resize(static_cast<size_t>(B)), yv_vec.data());
            for (int t = 0; t < B; ++t) {
                yqp[t] = cfg_.use_gated_attention
                    ? (tarkh_q_full_b_.data() + static_cast<size_t>(t) * q_full_dim)
                    : (bq_.data() + static_cast<size_t>(t) * q_dim);
                ykp[t] = bk_.data() + static_cast<size_t>(t) * kv_dim;
                yvp[t] = bv_.data() + static_cast<size_t>(t) * kv_dim;
            }
            const int nq = ly.f_wq.N;
            const int nk = ly.f_wk.N;
            const int nv = ly.f_wv.N;
            const int total_rows = nq + nk + nv;
            const int grain = cfg_.use_gated_attention ? (2 * HD) : 64;
            pool_->parallel_steal(total_rows, grain, [&](int r0, int r1) {
                // Q segment [0, nq)
                if (r0 < nq) {
                    const int qa = r0;
                    const int qb = std::min(r1, nq);
                    qc::tarkh::matmul_batch_q8(ly.f_wq.tvq, xqs, B, yqp, nullptr, qa, qb);
                    if (cfg_.use_gated_attention) {
                        const int h0 = qa / (2 * HD);
                        const int h1 = qb / (2 * HD);
                        for (int t = 0; t < B; ++t) {
                            const float * qf_t = yqp[t];
                            float * q_t = bq_.data() + static_cast<size_t>(t) * q_dim;
                            float * g_t = bgate_.data() + static_cast<size_t>(t) * q_dim;
                            for (int h = h0; h < h1; ++h) {
                                const float * src = qf_t + static_cast<size_t>(h) * static_cast<size_t>(2 * HD);
                                std::memcpy(q_t + static_cast<size_t>(h) * HD, src,      static_cast<size_t>(HD) * sizeof(float));
                                std::memcpy(g_t + static_cast<size_t>(h) * HD, src + HD, static_cast<size_t>(HD) * sizeof(float));
                            }
                        }
                    }
                }
                // K segment [nq, nq + nk)
                if (r1 > nq && r0 < nq + nk) {
                    const int ka = std::max(0, r0 - nq);
                    const int kb = std::min(nk, r1 - nq);
                    qc::tarkh::matmul_batch_q8(ly.f_wk.tvq, xqs, B, ykp, nullptr, ka, kb);
                }
                // V segment [nq + nk, nq + nk + nv)
                if (r1 > nq + nk) {
                    const int va = std::max(0, r0 - nq - nk);
                    const int vb = std::min(nv, r1 - nq - nk);
                    qc::tarkh::matmul_batch_q8(ly.f_wv.tvq, xqs, B, yvp, nullptr, va, vb);
                }
            });
        } else {
            if (cfg_.use_gated_attention) {
                const int q_full_dim = 2 * q_dim;
                for (int t = 0; t < B; ++t) tarkh_ys_tmp_[static_cast<size_t>(t)] = tarkh_q_full_b_.data() + static_cast<size_t>(t) * q_full_dim;
                tarkh_proj_batch(ly.f_wq, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), /*reuse_cache=*/true);
                auto deint_q = [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const float * qf_t = tarkh_q_full_b_.data() + static_cast<size_t>(t) * q_full_dim;
                        float * q_t = bq_.data() + static_cast<size_t>(t) * q_dim;
                        float * g_t = bgate_.data() + static_cast<size_t>(t) * q_dim;
                        for (int h = 0; h < NH; ++h) {
                            const float * src = qf_t + static_cast<size_t>(h) * static_cast<size_t>(2 * HD);
                            std::memcpy(q_t + static_cast<size_t>(h) * HD, src,      static_cast<size_t>(HD) * sizeof(float));
                            std::memcpy(g_t + static_cast<size_t>(h) * HD, src + HD, static_cast<size_t>(HD) * sizeof(float));
                        }
                    }
                };
                if (B >= 16 && pool_ && pool_->n_threads() > 1) {
                    pool_->parallel_steal(B, 4, deint_q);
                } else {
                    deint_q(0, B);
                }
            } else {
                for (int t = 0; t < B; ++t) tarkh_ys_tmp_[static_cast<size_t>(t)] = bq_.data() + static_cast<size_t>(t) * q_dim;
                tarkh_proj_batch(ly.f_wq, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), /*reuse_cache=*/true);
            }

            for (int t = 0; t < B; ++t) tarkh_ys_tmp_[static_cast<size_t>(t)] = bk_.data() + static_cast<size_t>(t) * kv_dim;
            tarkh_proj_batch(ly.f_wk, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), /*reuse_cache=*/true);

            for (int t = 0; t < B; ++t) tarkh_ys_tmp_[static_cast<size_t>(t)] = bv_.data() + static_cast<size_t>(t) * kv_dim;
            tarkh_proj_batch(ly.f_wv, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), /*reuse_cache=*/true);
        }

        run_attn_kv_core_batch(l, B, exact_last_tok);

        tarkh_a8_batch_cache_.clear();
        for (int t = 0; t < B; ++t) {
            tarkh_xs_tmp_[static_cast<size_t>(t)] = baout_.data() + static_cast<size_t>(t) * q_dim;
            tarkh_ys_tmp_[static_cast<size_t>(t)] = out_b + static_cast<size_t>(t) * H;
        }
        tarkh_proj_batch(ly.f_wo, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), /*reuse_cache=*/true);
    }

    void run_dense_ffn_step_tarkh(const MiniCpm5Layer & ly, const float * fn, float * out) {
        const int FF = cfg_.n_ff;
        tarkh_a8_cache_.clear();
        tarkh_proj_1(ly.f_dense_gate, fn, dense_g_.data(), /*reuse_cache=*/true);
        tarkh_proj_1(ly.f_dense_up,   fn, dense_u_.data(), /*reuse_cache=*/true);
        silu_mul_vec(dense_g_.data(), dense_g_.data(), dense_u_.data(), FF);
        tarkh_a8_cache_.clear();
        tarkh_proj_1(ly.f_dense_down, dense_g_.data(), out, /*reuse_cache=*/true);
    }

    void run_dense_ffn_batch_tarkh(const MiniCpm5Layer & ly, int B, const float * fn_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        tarkh_a8_batch_cache_.clear();
        for (int t = 0; t < B; ++t) {
            tarkh_xs_tmp_[static_cast<size_t>(t)] = fn_b + static_cast<size_t>(t) * H;
            tarkh_ys_tmp_[static_cast<size_t>(t)] = bdg_.data() + static_cast<size_t>(t) * FF;
        }
        tarkh_proj_batch(ly.f_dense_gate, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), /*reuse_cache=*/true);
        for (int t = 0; t < B; ++t) tarkh_ys_tmp_[static_cast<size_t>(t)] = bdu_.data() + static_cast<size_t>(t) * FF;
        tarkh_proj_batch(ly.f_dense_up, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), /*reuse_cache=*/true);

        if (B >= 4 && pool_ && pool_->n_threads() > 1) {
            pool_->parallel_steal(B, 1, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float * gd = bdg_.data() + static_cast<size_t>(t) * FF;
                    const float * ud = bdu_.data() + static_cast<size_t>(t) * FF;
                    silu_mul_vec(gd, gd, ud, FF);
                }
            });
        } else {
            for (int t = 0; t < B; ++t) {
                float * gd = bdg_.data() + static_cast<size_t>(t) * FF;
                const float * ud = bdu_.data() + static_cast<size_t>(t) * FF;
                silu_mul_vec(gd, gd, ud, FF);
            }
        }

        tarkh_a8_batch_cache_.clear();
        for (int t = 0; t < B; ++t) {
            tarkh_xs_tmp_[static_cast<size_t>(t)] = bdg_.data() + static_cast<size_t>(t) * FF;
            tarkh_ys_tmp_[static_cast<size_t>(t)] = out_b + static_cast<size_t>(t) * H;
        }
        tarkh_proj_batch(ly.f_dense_down, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), /*reuse_cache=*/true);
    }

    // Exact MiniCPM5MoeTopkRouter: sigmoid + e_score_correction_bias (+ optional group top-k) + layer-K / ACE Top-P + norm + routed_scaling_factor
    int tarkh_route_topk(int l, const MiniCpm5Layer & ly, const float * r_logits, int * top_e, float * top_w) const {
        const int E = cfg_.n_expert;
        int K_cap = cfg_.n_expert_used;
        if (opts_.moe_layer_k[0] > 0 || opts_.moe_layer_k[1] > 0 || opts_.moe_layer_k[2] > 0) {
            const int b1 = (cfg_.n_layer * 30) / 100;
            const int b2 = (cfg_.n_layer * 60) / 100;
            const int band = (l < b1) ? 0 : (l < b2 ? 1 : 2);
            if (opts_.moe_layer_k[band] > 0) K_cap = std::max(1, std::min(K_cap, opts_.moe_layer_k[band]));
        }
        const int K = K_cap;
        float scores_stack[512];
        float choice_stack[512];
        std::vector<float> scores_vec, choice_vec;
        float * scores = (E <= 512) ? scores_stack : (scores_vec.resize(static_cast<size_t>(E)), scores_vec.data());
        float * choice = (E <= 512) ? choice_stack : (choice_vec.resize(static_cast<size_t>(E)), choice_vec.data());
        const float * bias = ly.f_exp_bias.empty() ? nullptr : ly.f_exp_bias.data();

        if (cfg_.expert_gating_func == 2) {
            for (int e = 0; e < E; ++e) {
                const float p = sigmoid_f(r_logits[e]);
                scores[e] = p;
                choice[e] = bias ? (p + bias[e]) : p;
            }
        } else {
            float mx = r_logits[0];
            for (int e = 1; e < E; ++e) if (r_logits[e] > mx) mx = r_logits[e];
            float se = 0.0f;
            for (int e = 0; e < E; ++e) {
                const float ex = std::exp(r_logits[e] - mx);
                scores[e] = ex;
                se += ex;
            }
            const float inv = 1.0f / std::max(se, 1e-20f);
            for (int e = 0; e < E; ++e) {
                scores[e] *= inv;
                choice[e] = bias ? (scores[e] + bias[e]) : scores[e];
            }
        }

        if (cfg_.n_group > 1 && cfg_.topk_group > 0 && cfg_.topk_group < cfg_.n_group && (E % cfg_.n_group == 0)) {
            const int ng = cfg_.n_group;
            const int gs = E / ng;
            float gscore_stack[64];
            uint8_t gkeep_stack[64];
            std::vector<float> gscore_vec;
            std::vector<uint8_t> gkeep_vec;
            float * gscore = (ng <= 64) ? gscore_stack : (gscore_vec.resize(static_cast<size_t>(ng)), gscore_vec.data());
            uint8_t * gkeep = (ng <= 64) ? gkeep_stack : (gkeep_vec.resize(static_cast<size_t>(ng)), gkeep_vec.data());
            for (int g = 0; g < ng; ++g) { gscore[g] = 0.0f; gkeep[g] = 0u; }
            for (int g = 0; g < ng; ++g) {
                float b1 = -1e30f, b2 = -1e30f;
                for (int j = 0; j < gs; ++j) {
                    const float v = choice[g * gs + j];
                    if (v > b1) { b2 = b1; b1 = v; }
                    else if (v > b2) { b2 = v; }
                }
                gscore[g] = (gs >= 2) ? (b1 + b2) : b1;
            }
            for (int kg = 0; kg < cfg_.topk_group; ++kg) {
                int best_g = 0;
                float bv = -1e30f;
                for (int g = 0; g < ng; ++g) {
                    if (!gkeep[g] && gscore[g] > bv) {
                        bv = gscore[g];
                        best_g = g;
                    }
                }
                gkeep[best_g] = 1u;
            }
            for (int g = 0; g < ng; ++g) {
                if (!gkeep[g]) {
                    for (int j = 0; j < gs; ++j) choice[g * gs + j] = -1e30f;
                }
            }
        }

        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int best = 0;
            float bv = -1e30f;
            for (int e = 0; e < E; ++e) {
                if (choice[e] > bv) {
                    bv = choice[e];
                    best = e;
                }
            }
            choice[best] = -1e30f;
            top_e[k] = best;
            top_w[k] = scores[best];
            wsum += top_w[k];
        }
        int K_act = K;
        // Interior-layer ACE Top-P dynamic expert skipping (exact parity with GGUF path!)
        if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && K > 1 && l > 1 && l + 2 < cfg_.n_layer) {
            const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
            int ord[64];
            for (int k = 0; k < K; ++k) ord[k] = k;
            std::sort(ord, ord + K, [&](int a, int b) { return top_w[a] > top_w[b]; });
            int tmp_e[64]; float tmp_w[64];
            float cum = 0.0f;
            int kept = 0;
            const float target = opts_.moe_top_p * wsum;
            for (int k = 0; k < K; ++k) {
                const int oi = ord[k];
                tmp_e[k] = top_e[oi];
                tmp_w[k] = top_w[oi];
                if (kept < k_min || cum < target) {
                    cum += tmp_w[k];
                    ++kept;
                }
            }
            wsum = 0.0f;
            for (int k = 0; k < kept; ++k) {
                top_e[k] = tmp_e[k];
                top_w[k] = tmp_w[k];
                wsum += tmp_w[k];
            }
            K_act = kept;
        }
        const float sc = cfg_.expert_weights_norm
            ? (cfg_.expert_weights_scale / (wsum + 1e-20f))
            : cfg_.expert_weights_scale;
        for (int k = 0; k < K_act; ++k) top_w[k] *= sc;
        return K_act;
    }

    void run_moe_step_tarkh(int l, const MiniCpm5Layer & ly, const float * fn, float * out) {
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int K = cfg_.n_expert_used;
        if (K > 64) throw std::runtime_error("MiniCPM5 TARKH: num_experts_per_tok > 64 unsupported");

        // 1) Router in FP32
        ly.f_router.matvec_f32(fn, router_logits_.data(), pool_);
        int top_e[64];
        float top_w[64];
        const int K_act = tarkh_route_topk(l, ly, router_logits_.data(), top_e, top_w);

        // 2) Sequentially pre-populate shared input A8 cache (usually 1 entry shared across all K_act routed + shared!)
        tarkh_a8_cache_.clear();
        const bool fused_gu = !ly.f_exp_gate_up.empty();
        const bool qpool_active = quanta_pool_.active();
        size_t sh_g_idx = 0, sh_u_idx = 0;
        if (ly.f_has_shexp) {
            if (ly.f_sh_gate.uses_a8()) sh_g_idx = tarkh_get_a8_idx(fn, ly.f_sh_gate.K, ly.f_sh_gate.rot_in, ly.f_sh_gate.sign_in_bits, ly.f_sh_gate.perm_in_ptr, ly.f_sh_gate.perm_in_is_u16, ly.f_sh_gate.needs_tvq2d(), ly.f_sh_gate.needs_hbcq());
            if (ly.f_sh_up.uses_a8())   sh_u_idx = tarkh_get_a8_idx(fn, ly.f_sh_up.K,   ly.f_sh_up.rot_in,   ly.f_sh_up.sign_in_bits,   ly.f_sh_up.perm_in_ptr,   ly.f_sh_up.perm_in_is_u16,   ly.f_sh_up.needs_tvq2d(),   ly.f_sh_up.needs_hbcq());
        }
        size_t exp_g_idx[64] = {}, exp_u_idx[64] = {};
        for (int k = 0; k < K_act; ++k) {
            const int e = top_e[k];
            if (fused_gu) {
                const auto & gu = ly.f_exp_gate_up[static_cast<size_t>(e)];
                if (gu.uses_a8()) exp_g_idx[k] = tarkh_get_a8_idx(fn, gu.K, gu.rot_in, gu.sign_in_bits, gu.perm_in_ptr, gu.perm_in_is_u16, gu.needs_tvq2d(), gu.needs_hbcq());
            } else {
                const auto & eg = ly.f_exp_gate[static_cast<size_t>(e)];
                const auto & eu = ly.f_exp_up[static_cast<size_t>(e)];
                if (eg.uses_a8()) exp_g_idx[k] = tarkh_get_a8_idx(fn, eg.K, eg.rot_in, eg.sign_in_bits, eg.perm_in_ptr, eg.perm_in_is_u16, eg.needs_tvq2d(), eg.needs_hbcq());
                if (eu.uses_a8()) exp_u_idx[k] = tarkh_get_a8_idx(fn, eu.K, eu.rot_in, eu.sign_in_bits, eu.perm_in_ptr, eu.perm_in_is_u16, eu.needs_tvq2d(), eu.needs_hbcq());
            }
        }

        if (qpool_active) {
            quanta_pool_.plan_layer(l, top_e, nullptr, K_act, /*is_prefill=*/false, qpool_plan_);
        }

        // 3) Parallel per-expert execution (K_act routed experts evenly balanced 4x4 across cores;
        //    shared expert runs across ALL cores via pool_ instead of stranding 3 idle cores on a 17th item!)
        auto run_shexp_step = [&](ThreadPool * sh_pool) {
            if (!ly.f_has_shexp) return;
            const int SI = ly.f_sh_gate.N;
            float * tg   = exp_tg_[static_cast<size_t>(K)].data();
            float * tu   = exp_tu_[static_cast<size_t>(K)].data();
            float * tmid = exp_tmid_[static_cast<size_t>(K)].data();
            float * tout = exp_out_[static_cast<size_t>(K)].data();
            if (ly.f_sh_gate.uses_a8()) ly.f_sh_gate.matvec_preq(tarkh_a8_cache_[sh_g_idx].xq, fn, tg, sh_pool);
            else                        ly.f_sh_gate.matvec_f32(fn, tg, sh_pool);
            if (ly.f_sh_up.uses_a8())   ly.f_sh_up.matvec_preq(tarkh_a8_cache_[sh_u_idx].xq, fn, tu, sh_pool);
            else                        ly.f_sh_up.matvec_f32(fn, tu, sh_pool);
            silu_mul_vec(tmid, tg, tu, SI);
            if (ly.f_sh_down.uses_a8()) {
                auto & a8 = tarkh_exp_a8_[static_cast<size_t>(K)];
                qc::tarkh::quantize_a8_tvq(tmid, SI, ly.f_sh_down.rot_in, ly.f_sh_down.sign_in_bits,
                                          ly.f_sh_down.perm_in_ptr, ly.f_sh_down.perm_in_is_u16, ly.f_sh_down.needs_tvq2d(), a8, ly.f_sh_down.needs_hbcq());
                ly.f_sh_down.matvec_preq(a8, tmid, tout, sh_pool);
            } else {
                ly.f_sh_down.matvec_f32(tmid, tout, sh_pool);
            }
        };
        std::atomic<int> qpool_io_err{0};
        auto run_routed = [&](int k) {
            const int e = top_e[k];
            float * tmid = exp_tmid_[static_cast<size_t>(k)].data();
            float * tout = exp_out_[static_cast<size_t>(k)].data();
            minicpm5_tarkh_detail::TarkhLinear qpool_gu_copy, qpool_eg_copy, qpool_eu_copy, qpool_dn_copy;
            if (qpool_active) {
                int err = 0;
                const uint8_t * sbase = quanta_pool_.acquire_expert_bytes_noexcept(l, qpool_plan_.items[static_cast<size_t>(k)], err);
                if (err != 0 || !sbase) {
                    int expected = 0;
                    qpool_io_err.compare_exchange_strong(expected, err ? err : EIO, std::memory_order_relaxed);
                    return;
                }
                if (fused_gu) {
                    qpool_gu_copy = ly.f_exp_gate_up[static_cast<size_t>(e)];
                    quanta_pool_.patch_linear(l, e, 0, sbase, qpool_gu_copy.kind, qpool_gu_copy.tvq, qpool_gu_copy.hbcq);
                } else {
                    qpool_eg_copy = ly.f_exp_gate[static_cast<size_t>(e)];
                    qpool_eu_copy = ly.f_exp_up[static_cast<size_t>(e)];
                    quanta_pool_.patch_linear(l, e, 0, sbase, qpool_eg_copy.kind, qpool_eg_copy.tvq, qpool_eg_copy.hbcq);
                    quanta_pool_.patch_linear(l, e, 1, sbase, qpool_eu_copy.kind, qpool_eu_copy.tvq, qpool_eu_copy.hbcq);
                }
                qpool_dn_copy = ly.f_exp_down[static_cast<size_t>(e)];
                quanta_pool_.patch_linear(l, e, fused_gu ? 1 : 2, sbase, qpool_dn_copy.kind, qpool_dn_copy.tvq, qpool_dn_copy.hbcq);
            }
            if (fused_gu) {
                const auto & gu = qpool_active ? qpool_gu_copy : ly.f_exp_gate_up[static_cast<size_t>(e)];
                float * gu_buf = tarkh_exp_gu_[static_cast<size_t>(k)].data();
                if (gu.uses_a8()) gu.matvec_preq(tarkh_a8_cache_[exp_g_idx[k]].xq, fn, gu_buf, nullptr);
                else              gu.matvec_f32(fn, gu_buf, nullptr);
                silu_mul_vec(tmid, gu_buf, gu_buf + MI, MI);
            } else {
                const auto & eg = qpool_active ? qpool_eg_copy : ly.f_exp_gate[static_cast<size_t>(e)];
                const auto & eu = qpool_active ? qpool_eu_copy : ly.f_exp_up[static_cast<size_t>(e)];
                float * tg = exp_tg_[static_cast<size_t>(k)].data();
                float * tu = exp_tu_[static_cast<size_t>(k)].data();
                if (eg.uses_a8()) eg.matvec_preq(tarkh_a8_cache_[exp_g_idx[k]].xq, fn, tg, nullptr);
                else              eg.matvec_f32(fn, tg, nullptr);
                if (eu.uses_a8()) eu.matvec_preq(tarkh_a8_cache_[exp_u_idx[k]].xq, fn, tu, nullptr);
                else              eu.matvec_f32(fn, tu, nullptr);
                silu_mul_vec(tmid, tg, tu, MI);
            }
            const auto & dn = qpool_active ? qpool_dn_copy : ly.f_exp_down[static_cast<size_t>(e)];
            if (dn.uses_a8()) {
                auto & a8 = tarkh_exp_a8_[static_cast<size_t>(k)];
                qc::tarkh::quantize_a8_tvq(tmid, MI, dn.rot_in, dn.sign_in_bits, dn.perm_in_ptr, dn.perm_in_is_u16, dn.needs_tvq2d(), a8, dn.needs_hbcq());
                dn.matvec_preq(a8, tmid, tout, nullptr);
            } else {
                dn.matvec_f32(tmid, tout, nullptr);
            }
        };
        if (qpool_active && qpool_plan_.n_cold_pread > 0 && pool_ && pool_->n_threads() > 1) {
            // Overlap concurrent cold ::pread() (launched FIRST at t=0) with Shared Expert + HOT RAM experts!
            int order[65];
            int n_tasks = 0;
            for (int k = 0; k < K_act; ++k) {
                if (qpool_plan_.items[static_cast<size_t>(k)].needs_pread) order[n_tasks++] = k;
            }
            if (ly.f_has_shexp) order[n_tasks++] = -1;
            for (int k = 0; k < K_act; ++k) {
                if (!qpool_plan_.items[static_cast<size_t>(k)].needs_pread) order[n_tasks++] = k;
            }
            pool_->parallel_dynamic(n_tasks, [&](int a0, int a1) {
                for (int a = a0; a < a1; ++a) {
                    const int tag = order[a];
                    if (tag < 0) run_shexp_step(nullptr);
                    else         run_routed(tag);
                }
            });
        } else {
            if (pool_ && pool_->n_threads() > 1 && K_act >= 2) {
                pool_->parallel_steal(K_act, 1, [&](int w0, int w1) {
                    for (int wi = w0; wi < w1; ++wi) run_routed(wi);
                });
            } else {
                for (int wi = 0; wi < K_act; ++wi) run_routed(wi);
            }
            run_shexp_step(pool_);
        }
        if (const int err = qpool_io_err.load(std::memory_order_relaxed); err != 0) {
            throw std::runtime_error("QuantaExpertPool: ::pread() failed in MiniCPM5 step MoE (errno=" +
                                     std::to_string(err) + ")");
        }

        // 4) Deterministic reduction: shared expert first, then top-K in exact router order
        if (ly.f_has_shexp) {
            std::memcpy(out, exp_out_[static_cast<size_t>(K)].data(), static_cast<size_t>(H) * sizeof(float));
        } else {
            std::memset(out, 0, static_cast<size_t>(H) * sizeof(float));
        }
        for (int k = 0; k < K_act; ++k) {
            const float wk = top_w[k];
            const float * src = exp_out_[static_cast<size_t>(k)].data();
            int j = 0;
#if defined(__aarch64__)
            const float32x4_t vw = vdupq_n_f32(wk);
            for (; j + 3 < H; j += 4) vst1q_f32(out + j, vfmaq_f32(vld1q_f32(out + j), vld1q_f32(src + j), vw));
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vw = _mm256_set1_ps(wk);
            for (; j + 7 < H; j += 8) _mm256_storeu_ps(out + j, _mm256_fmadd_ps(_mm256_loadu_ps(src + j), vw, _mm256_loadu_ps(out + j)));
#endif
            for (; j < H; ++j) out[j] += src[j] * wk;
        }

        if (qpool_active) {
            quanta_pool_.commit_promotions(qpool_plan_);
            if (l == quanta_pool_.last_moe_layer()) {
                quanta_pool_.on_decode_step_done();
            }
        }
    }

    void run_moe_batch_tarkh(int l, const MiniCpm5Layer & ly, int B, const float * fn_b, float * out_b,
                             bool is_last_prefill_chunk = false) {
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        if (K > 64) throw std::runtime_error("MiniCPM5 TARKH: num_experts_per_tok > 64 unsupported");

        // 1) Batched FP32 Router
        for (int t = 0; t < B; ++t) {
            tarkh_xs_tmp_[static_cast<size_t>(t)] = fn_b + static_cast<size_t>(t) * H;
            tarkh_ys_tmp_[static_cast<size_t>(t)] = brlog_.data() + static_cast<size_t>(t) * E;
        }
        ly.f_router.matmul_batch_f32(tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), pool_);

        std::vector<int> tok_eid(static_cast<size_t>(B) * static_cast<size_t>(K));
        std::vector<int> tok_slot(static_cast<size_t>(B) * static_cast<size_t>(K), -1);
        std::vector<float> tok_w(static_cast<size_t>(B) * static_cast<size_t>(K));
        std::vector<int> tok_ka(static_cast<size_t>(B), K);
        for (int t = 0; t < B; ++t) {
            tok_ka[static_cast<size_t>(t)] = tarkh_route_topk(
                l, ly, brlog_.data() + static_cast<size_t>(t) * E,
                tok_eid.data() + static_cast<size_t>(t) * K,
                tok_w.data()   + static_cast<size_t>(t) * K);
        }

        // Root-Protected MoE-Spec Budget during EAGLE-3 tree OR DFlash-2 verify (B in [2, 16]):
        // Locks 100% of Root Token 0 experts (0-ULP lossless!), caps draft tokens t=1..B-1 when user opts in.
        // Default = 0 (strict exact 0-drop for MiniCPM5 top-16; pass --moe-spec-budget >=32 to cap).
        const bool is_spec_verify = (spec_tree_mode_ || spec_recording_) && B >= 2 && B <= 16;
        const int eff_moe_budget = (opts_.moe_spec_budget > 0) ? opts_.moe_spec_budget : 0;
        if (eff_moe_budget > 0 && is_spec_verify && E <= 512) {
            uint8_t locked[512] = {}, kept[512] = {};
            float exp_mass[512] = {};
            int n_locked = 0;
            for (int k = 0; k < tok_ka[0]; ++k) {
                const int e = tok_eid[static_cast<size_t>(k)];
                if (!locked[e]) { locked[e] = 1; kept[e] = 1; ++n_locked; }
            }
            int cand_e[512], n_cand = 0;
            for (int t = 1; t < B; ++t) {
                for (int k = 0; k < tok_ka[static_cast<size_t>(t)]; ++k) {
                    const int e = tok_eid[static_cast<size_t>(t) * K + k];
                    if (!locked[e]) {
                        if (exp_mass[e] == 0.0f) cand_e[n_cand++] = e;
                        exp_mass[e] += tok_w[static_cast<size_t>(t) * K + k];
                    }
                }
            }
            const int budget = std::max(eff_moe_budget, n_locked);
            if (n_locked + n_cand > budget) {
                const int allow = budget - n_locked;
                if (allow > 0) {
                    std::partial_sort(cand_e, cand_e + allow, cand_e + n_cand,
                                      [&](int a, int b) {
                                          return (exp_mass[a] != exp_mass[b]) ? (exp_mass[a] > exp_mass[b]) : (a < b);
                                      });
                    for (int i = 0; i < allow; ++i) kept[cand_e[i]] = 1;
                }
                const int min_ka = std::min(K, std::max(6, opts_.moe_k_min));
                for (int t = 1; t < B; ++t) {
                    const int kt = tok_ka[static_cast<size_t>(t)];
                    int orig_e[64]; float orig_w[64];
                    for (int k = 0; k < kt; ++k) {
                        orig_e[k] = tok_eid[static_cast<size_t>(t) * K + k];
                        orig_w[k] = tok_w[static_cast<size_t>(t) * K + k];
                    }
                    int new_ka = 0; float wsum = 0.0f;
                    for (int k = 0; k < kt; ++k) {
                        if (kept[orig_e[k]]) {
                            tok_eid[static_cast<size_t>(t) * K + new_ka] = orig_e[k];
                            tok_w[static_cast<size_t>(t) * K + new_ka]   = orig_w[k];
                            wsum += orig_w[k];
                            ++new_ka;
                        }
                    }
                    const int need_min = std::min(kt, min_ka);
                    if (new_ka < need_min) {
                        for (int k = 0; k < kt && new_ka < need_min; ++k) {
                            if (!kept[orig_e[k]]) {
                                tok_eid[static_cast<size_t>(t) * K + new_ka] = orig_e[k];
                                tok_w[static_cast<size_t>(t) * K + new_ka]   = orig_w[k];
                                wsum += orig_w[k];
                                ++new_ka;
                            }
                        }
                    }
                    if (cfg_.expert_weights_norm && wsum > 1e-12f) {
                        const float renorm = cfg_.expert_weights_scale / wsum;
                        for (int k = 0; k < new_ka; ++k) tok_w[static_cast<size_t>(t) * K + k] *= renorm;
                    }
                    tok_ka[static_cast<size_t>(t)] = new_ka;
                }
            }
        }

        // Tarkh v2.5: Opt-in LuckySpec CoPrune (arXiv:2610.22839) for MiniCPM5 top-16 MoE speculative verify!
        // Locks 100% of Root Token 0's experts (0-ULP lossless root!) and all consensus experts (freq >= 2),
        // pruning low-weight singleton tail experts on draft tokens t >= 1 down to k_min = opts_.moe_coprune_k.
        if (opts_.moe_coprune_k > 0 && opts_.moe_coprune_k < K && is_spec_verify && E <= 512) {
            uint8_t locked[512] = {};
            int exp_freq[512] = {};
            for (int k = 0; k < tok_ka[0]; ++k) locked[tok_eid[static_cast<size_t>(k)]] = 1;
            for (int t = 0; t < B; ++t) {
                for (int k = 0; k < tok_ka[static_cast<size_t>(t)]; ++k) {
                    exp_freq[tok_eid[static_cast<size_t>(t) * K + k]] += 1;
                }
            }
            const int k_floor = std::max(1, std::min(K, opts_.moe_coprune_k));
            for (int t = 1; t < B; ++t) {
                const int kt = tok_ka[static_cast<size_t>(t)];
                if (kt <= k_floor) continue;
                int orig_e[64];
                float orig_w[64];
                for (int k = 0; k < kt; ++k) {
                    orig_e[k] = tok_eid[static_cast<size_t>(t) * K + k];
                    orig_w[k] = tok_w[static_cast<size_t>(t) * K + k];
                }
                int new_ka = 0;
                float wsum = 0.0f;
                for (int k = 0; k < kt; ++k) {
                    if (locked[orig_e[k]] || exp_freq[orig_e[k]] >= 2) {
                        tok_eid[static_cast<size_t>(t) * K + new_ka] = orig_e[k];
                        tok_w[static_cast<size_t>(t) * K + new_ka]   = orig_w[k];
                        wsum += orig_w[k];
                        ++new_ka;
                    }
                }
                if (new_ka < k_floor) {
                    int rem_idx[64], n_rem = 0;
                    for (int k = 0; k < kt; ++k) {
                        if (!locked[orig_e[k]] && exp_freq[orig_e[k]] < 2) rem_idx[n_rem++] = k;
                    }
                    std::sort(rem_idx, rem_idx + n_rem, [&](int a, int b) {
                        return (orig_w[a] != orig_w[b]) ? (orig_w[a] > orig_w[b]) : (a < b);
                    });
                    for (int i = 0; i < n_rem && new_ka < k_floor; ++i) {
                        const int k = rem_idx[i];
                        tok_eid[static_cast<size_t>(t) * K + new_ka] = orig_e[k];
                        tok_w[static_cast<size_t>(t) * K + new_ka]   = orig_w[k];
                        wsum += orig_w[k];
                        ++new_ka;
                    }
                }
                if (cfg_.expert_weights_norm && wsum > 1e-12f && new_ka < kt) {
                    const float renorm = cfg_.expert_weights_scale / wsum;
                    for (int k = 0; k < new_ka; ++k) tok_w[static_cast<size_t>(t) * K + k] *= renorm;
                }
                tok_ka[static_cast<size_t>(t)] = new_ka;
            }
        }

        // 2) Deduplicate active experts via flat counting sort
        std::fill(b_exp_cnt_.begin(), b_exp_cnt_.begin() + E, 0);
        for (int t = 0; t < B; ++t) {
            const int kt = tok_ka[static_cast<size_t>(t)];
            for (int k = 0; k < kt; ++k) b_exp_cnt_[static_cast<size_t>(tok_eid[static_cast<size_t>(t) * K + k])] += 1;
        }
        std::vector<int> active;
        active.reserve(static_cast<size_t>(E));
        int running = 0;
        for (int e = 0; e < E; ++e) {
            b_exp_off_[static_cast<size_t>(e)] = running;
            if (b_exp_cnt_[static_cast<size_t>(e)] > 0) active.push_back(e);
            running += b_exp_cnt_[static_cast<size_t>(e)];
            b_exp_cnt_[static_cast<size_t>(e)] = b_exp_off_[static_cast<size_t>(e)];
        }
        b_exp_off_[static_cast<size_t>(E)] = running;
        for (int t = 0; t < B; ++t) {
            const int kt = tok_ka[static_cast<size_t>(t)];
            for (int k = 0; k < kt; ++k) {
                const int e = tok_eid[static_cast<size_t>(t) * K + k];
                const int slot = b_exp_cnt_[static_cast<size_t>(e)]++;
                b_bkt_tok_[static_cast<size_t>(slot)] = t;
                tok_slot[static_cast<size_t>(t) * K + k] = slot;
            }
        }

        // 3) Pre-populate batch A8 input cache sequentially across shared + all active routed experts (typically 1 shared slot!)
        tarkh_a8_batch_cache_.clear();
        const bool fused_gu = !ly.f_exp_gate_up.empty();
        const bool qpool_active = quanta_pool_.active();
        const bool qpool_is_prefill = (B >= 32);
        const int n_act = static_cast<int>(active.size());
        // Schedule heaviest multi-token experts first for optimal thread load-balance AND so cold-start
        // Quanta RssAnon slot fills claim the hottest experts in this chunk first (zero impact on determinism!).
        if (n_act > 1 && B > 1) {
            std::sort(active.begin(), active.end(), [&](int a, int b) {
                const int na = b_exp_off_[static_cast<size_t>(a + 1)] - b_exp_off_[static_cast<size_t>(a)];
                const int nb = b_exp_off_[static_cast<size_t>(b + 1)] - b_exp_off_[static_cast<size_t>(b)];
                return (na != nb) ? (na > nb) : (a < b);
            });
        }
        if (qpool_active) {
            qpool_exp_counts_.assign(static_cast<size_t>(E), 0);
            for (int eid : active) {
                qpool_exp_counts_[static_cast<size_t>(eid)] =
                    b_exp_off_[static_cast<size_t>(eid + 1)] - b_exp_off_[static_cast<size_t>(eid)];
            }
            quanta_pool_.plan_layer(l, active.data(), qpool_exp_counts_.data(),
                                    n_act, qpool_is_prefill, qpool_plan_);
        }
        size_t sh_g_idx = 0, sh_u_idx = 0;
        if (ly.f_has_shexp) {
            if (ly.f_sh_gate.uses_a8()) sh_g_idx = tarkh_get_a8_batch_idx(tarkh_xs_tmp_.data(), B, ly.f_sh_gate.K, ly.f_sh_gate.rot_in, ly.f_sh_gate.sign_in_bits, ly.f_sh_gate.perm_in_ptr, ly.f_sh_gate.perm_in_is_u16, ly.f_sh_gate.needs_tvq2d(), ly.f_sh_gate.needs_hbcq());
            if (ly.f_sh_up.uses_a8())   sh_u_idx = tarkh_get_a8_batch_idx(tarkh_xs_tmp_.data(), B, ly.f_sh_up.K,   ly.f_sh_up.rot_in,   ly.f_sh_up.sign_in_bits,   ly.f_sh_up.perm_in_ptr,   ly.f_sh_up.perm_in_is_u16,   ly.f_sh_up.needs_tvq2d(),   ly.f_sh_up.needs_hbcq());
        }
        std::vector<size_t> act_g_idx(static_cast<size_t>(n_act), 0);
        std::vector<size_t> act_u_idx(static_cast<size_t>(n_act), 0);
        for (int ai = 0; ai < n_act; ++ai) {
            const int eid = active[static_cast<size_t>(ai)];
            if (fused_gu) {
                const auto & gu = ly.f_exp_gate_up[static_cast<size_t>(eid)];
                if (gu.uses_a8()) act_g_idx[static_cast<size_t>(ai)] = tarkh_get_a8_batch_idx(tarkh_xs_tmp_.data(), B, gu.K, gu.rot_in, gu.sign_in_bits, gu.perm_in_ptr, gu.perm_in_is_u16, gu.needs_tvq2d(), gu.needs_hbcq());
            } else {
                const auto & eg = ly.f_exp_gate[static_cast<size_t>(eid)];
                const auto & eu = ly.f_exp_up[static_cast<size_t>(eid)];
                if (eg.uses_a8()) act_g_idx[static_cast<size_t>(ai)] = tarkh_get_a8_batch_idx(tarkh_xs_tmp_.data(), B, eg.K, eg.rot_in, eg.sign_in_bits, eg.perm_in_ptr, eg.perm_in_is_u16, eg.needs_tvq2d(), eg.needs_hbcq());
                if (eu.uses_a8()) act_u_idx[static_cast<size_t>(ai)] = tarkh_get_a8_batch_idx(tarkh_xs_tmp_.data(), B, eu.K, eu.rot_in, eu.sign_in_bits, eu.perm_in_ptr, eu.perm_in_is_u16, eu.needs_tvq2d(), eu.needs_hbcq());
            }
        }

        // 4) Fused Shared Expert + Deduplicated Batched Routed Experts (Tarkh-Turbo v16:
        //    for small decode/verify batches (B < 32), shared expert runs concurrently as item 0 inside
        //    the SAME parallel_steal barrier -> kills 81 barriers/rd! For prefill (B >= 32), run shared
        //    expert multi-threaded / GPU-accelerated BEFORE MoE so 1 CPU thread never straggles 10x behind!)
        const bool fuse_shexp = ly.f_has_shexp && pool_ && pool_->n_threads() > 1 && n_act >= 2 && B < 32;
        if (!ly.f_has_shexp) {
            std::memset(out_b, 0, static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(float));
        }
        auto run_shared = [&](ThreadPool * inner_pool) {
            const int SI = ly.f_sh_gate.N;
            struct ShTls {
                std::vector<float> sg, su, smid;
                std::vector<const float *> xs, mxs;
                std::vector<float *> yg, yu, yo;
                std::vector<qc::tarkh::QuantInputA8> m_xqs;
            };
            static thread_local ShTls st;
            st.sg.resize(static_cast<size_t>(B) * static_cast<size_t>(SI));
            st.su.resize(static_cast<size_t>(B) * static_cast<size_t>(SI));
            st.smid.resize(static_cast<size_t>(B) * static_cast<size_t>(SI));
            st.xs.resize(static_cast<size_t>(B));
            st.mxs.resize(static_cast<size_t>(B));
            st.yg.resize(static_cast<size_t>(B));
            st.yu.resize(static_cast<size_t>(B));
            st.yo.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                st.xs[static_cast<size_t>(t)]  = fn_b + static_cast<size_t>(t) * H;
                st.yg[static_cast<size_t>(t)]  = st.sg.data()   + static_cast<size_t>(t) * SI;
                st.yu[static_cast<size_t>(t)]  = st.su.data()   + static_cast<size_t>(t) * SI;
                st.mxs[static_cast<size_t>(t)] = st.smid.data() + static_cast<size_t>(t) * SI;
                st.yo[static_cast<size_t>(t)]  = out_b          + static_cast<size_t>(t) * H;
            }
            if (ly.f_sh_gate.uses_a8()) ly.f_sh_gate.matmul_batch_preq(tarkh_a8_batch_cache_[sh_g_idx].xqs.data(), st.xs.data(), B, st.yg.data(), inner_pool);
            else                        ly.f_sh_gate.matmul_batch_f32(st.xs.data(), B, st.yg.data(), inner_pool);
            if (ly.f_sh_up.uses_a8())   ly.f_sh_up.matmul_batch_preq(tarkh_a8_batch_cache_[sh_u_idx].xqs.data(), st.xs.data(), B, st.yu.data(), inner_pool);
            else                        ly.f_sh_up.matmul_batch_f32(st.xs.data(), B, st.yu.data(), inner_pool);
            if (ly.f_sh_down.uses_a8()) {
                st.m_xqs.resize(static_cast<size_t>(B));
                const bool need_2d = ly.f_sh_down.needs_tvq2d();
                const bool need_hbcq = ly.f_sh_down.needs_hbcq();
                // Bind explicit local pointers to main thread's TLS buffers (C++ [&] does NOT capture static thread_local!).
                float * const smid_base = st.smid.data();
                const float * const sg_base = st.sg.data();
                const float * const su_base = st.su.data();
                const float * const * const mxs_base = st.mxs.data();
                qc::tarkh::QuantInputA8 * const mxq_base = st.m_xqs.data();
                auto act_q_sh = [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        silu_mul_vec(smid_base + static_cast<size_t>(t) * SI,
                                     sg_base   + static_cast<size_t>(t) * SI,
                                     su_base   + static_cast<size_t>(t) * SI, SI);
                        qc::tarkh::quantize_a8_tvq(mxs_base[static_cast<size_t>(t)], SI, ly.f_sh_down.rot_in,
                                                  ly.f_sh_down.sign_in_bits, ly.f_sh_down.perm_in_ptr,
                                                  ly.f_sh_down.perm_in_is_u16, need_2d, mxq_base[static_cast<size_t>(t)], need_hbcq);
                    }
                };
                if (B >= 16 && inner_pool && inner_pool->n_threads() > 1) {
                    inner_pool->parallel_steal(B, 4, act_q_sh);
                } else {
                    act_q_sh(0, B);
                }
                ly.f_sh_down.matmul_batch_preq(st.m_xqs.data(), st.mxs.data(), B, st.yo.data(), inner_pool);
            } else {
                for (int t = 0; t < B; ++t) {
                    silu_mul_vec(st.smid.data() + static_cast<size_t>(t) * SI,
                                 st.sg.data()   + static_cast<size_t>(t) * SI,
                                 st.su.data()   + static_cast<size_t>(t) * SI, SI);
                }
                ly.f_sh_down.matmul_batch_f32(st.mxs.data(), B, st.yo.data(), inner_pool);
            }
        };
        if (ly.f_has_shexp && !fuse_shexp) {
            run_shared(pool_);
        }

        // 5) Deduplicated Batched Routed Experts (each unique active expert streams weights ONCE across all tokens routed to it!)
        std::atomic<int> qpool_io_err{0};
        auto run_active_one = [&](int ai, ThreadPool * inner_pool) {
            struct TarkhExpertBatchTls {
                std::vector<qc::tarkh::QuantInputA8> xqs_g, xqs_u, m_xqs;
                std::vector<const qc::tarkh::QuantInputA8 *> xqp_g, xqp_u;
                std::vector<const float *> xs, m_xs;
                std::vector<float *> ys_g, ys_u, ys_out;
                std::vector<float> gu, tg, tu, tmid;
            };
            static thread_local TarkhExpertBatchTls tls;
            {
                const int eid = active[static_cast<size_t>(ai)];
                const int off = b_exp_off_[static_cast<size_t>(eid)];
                const int nt = b_exp_off_[static_cast<size_t>(eid + 1)] - off;
                const bool full_order = (nt == B);
                tls.xs.resize(static_cast<size_t>(nt));
                tls.m_xs.resize(static_cast<size_t>(nt));
                tls.ys_out.resize(static_cast<size_t>(nt));
                tls.tmid.resize(static_cast<size_t>(nt) * static_cast<size_t>(MI));
                for (int i = 0; i < nt; ++i) {
                    const int tok_i = b_bkt_tok_[static_cast<size_t>(off + i)];
                    tls.xs[static_cast<size_t>(i)]     = fn_b + static_cast<size_t>(tok_i) * H;
                    tls.m_xs[static_cast<size_t>(i)]   = tls.tmid.data() + static_cast<size_t>(i) * MI;
                    tls.ys_out[static_cast<size_t>(i)] = b_partial_y_.data() + static_cast<size_t>(off + i) * H;
                }
                minicpm5_tarkh_detail::TarkhLinear qpool_gu_copy, qpool_eg_copy, qpool_eu_copy, qpool_dn_copy;
                if (qpool_active) {
                    const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(eid)];
                    int err = 0;
                    const uint8_t * sbase = quanta_pool_.acquire_expert_bytes_noexcept(l, qpool_plan_.items[static_cast<size_t>(pidx)], err);
                    if (err != 0 || !sbase) {
                        int expected = 0;
                        qpool_io_err.compare_exchange_strong(expected, err ? err : EIO, std::memory_order_relaxed);
                        return;
                    }
                    if (fused_gu) {
                        qpool_gu_copy = ly.f_exp_gate_up[static_cast<size_t>(eid)];
                        quanta_pool_.patch_linear(l, eid, 0, sbase, qpool_gu_copy.kind, qpool_gu_copy.tvq, qpool_gu_copy.hbcq);
                    } else {
                        qpool_eg_copy = ly.f_exp_gate[static_cast<size_t>(eid)];
                        qpool_eu_copy = ly.f_exp_up[static_cast<size_t>(eid)];
                        quanta_pool_.patch_linear(l, eid, 0, sbase, qpool_eg_copy.kind, qpool_eg_copy.tvq, qpool_eg_copy.hbcq);
                        quanta_pool_.patch_linear(l, eid, 1, sbase, qpool_eu_copy.kind, qpool_eu_copy.tvq, qpool_eu_copy.hbcq);
                    }
                    qpool_dn_copy = ly.f_exp_down[static_cast<size_t>(eid)];
                    quanta_pool_.patch_linear(l, eid, fused_gu ? 1 : 2, sbase, qpool_dn_copy.kind, qpool_dn_copy.tvq, qpool_dn_copy.hbcq);
                }
                if (fused_gu) {
                    const auto & gu = qpool_active ? qpool_gu_copy : ly.f_exp_gate_up[static_cast<size_t>(eid)];
                    tls.gu.resize(static_cast<size_t>(nt) * static_cast<size_t>(2 * MI));
                    tls.ys_g.resize(static_cast<size_t>(nt));
                    for (int i = 0; i < nt; ++i) tls.ys_g[static_cast<size_t>(i)] = tls.gu.data() + static_cast<size_t>(i) * static_cast<size_t>(2 * MI);
                    if (gu.uses_a8()) {
                        const auto & src_xqs = tarkh_a8_batch_cache_[act_g_idx[static_cast<size_t>(ai)]].xqs;
                        if (full_order) {
                            gu.matmul_batch_preq(src_xqs.data(), tls.xs.data(), nt, tls.ys_g.data(), inner_pool);
                        } else if (nt == 1) {
                            gu.matvec_preq(src_xqs[static_cast<size_t>(b_bkt_tok_[static_cast<size_t>(off)])], tls.xs[0], tls.ys_g[0], inner_pool);
                        } else {
                            if (static_cast<int>(tls.xqp_g.size()) < nt) tls.xqp_g.resize(static_cast<size_t>(nt));
                            for (int i = 0; i < nt; ++i) tls.xqp_g[static_cast<size_t>(i)] = &src_xqs[static_cast<size_t>(b_bkt_tok_[static_cast<size_t>(off + i)])];
                            gu.matmul_batch_preq_ptrs(tls.xqp_g.data(), tls.xs.data(), nt, tls.ys_g.data(), inner_pool);
                        }
                    } else {
                        gu.matmul_batch_f32(tls.xs.data(), nt, tls.ys_g.data(), inner_pool);
                    }
                    for (int i = 0; i < nt; ++i) {
                        const float * gi = tls.ys_g[static_cast<size_t>(i)];
                        silu_mul_vec(tls.tmid.data() + static_cast<size_t>(i) * MI, gi, gi + MI, MI);
                    }
                } else {
                    const auto & eg = qpool_active ? qpool_eg_copy : ly.f_exp_gate[static_cast<size_t>(eid)];
                    const auto & eu = qpool_active ? qpool_eu_copy : ly.f_exp_up[static_cast<size_t>(eid)];
                    tls.tg.resize(static_cast<size_t>(nt) * static_cast<size_t>(MI));
                    tls.tu.resize(static_cast<size_t>(nt) * static_cast<size_t>(MI));
                    tls.ys_g.resize(static_cast<size_t>(nt));
                    tls.ys_u.resize(static_cast<size_t>(nt));
                    for (int i = 0; i < nt; ++i) {
                        tls.ys_g[static_cast<size_t>(i)] = tls.tg.data() + static_cast<size_t>(i) * MI;
                        tls.ys_u[static_cast<size_t>(i)] = tls.tu.data() + static_cast<size_t>(i) * MI;
                    }
                    if (eg.uses_a8()) {
                        const auto & src_xqs = tarkh_a8_batch_cache_[act_g_idx[static_cast<size_t>(ai)]].xqs;
                        if (full_order) {
                            eg.matmul_batch_preq(src_xqs.data(), tls.xs.data(), nt, tls.ys_g.data(), inner_pool);
                        } else if (nt == 1) {
                            eg.matvec_preq(src_xqs[static_cast<size_t>(b_bkt_tok_[static_cast<size_t>(off)])], tls.xs[0], tls.ys_g[0], inner_pool);
                        } else {
                            if (static_cast<int>(tls.xqp_g.size()) < nt) tls.xqp_g.resize(static_cast<size_t>(nt));
                            for (int i = 0; i < nt; ++i) tls.xqp_g[static_cast<size_t>(i)] = &src_xqs[static_cast<size_t>(b_bkt_tok_[static_cast<size_t>(off + i)])];
                            eg.matmul_batch_preq_ptrs(tls.xqp_g.data(), tls.xs.data(), nt, tls.ys_g.data(), inner_pool);
                        }
                    } else {
                        eg.matmul_batch_f32(tls.xs.data(), nt, tls.ys_g.data(), inner_pool);
                    }
                    if (eu.uses_a8()) {
                        const bool same_rot = eg.uses_a8() && (act_u_idx[static_cast<size_t>(ai)] == act_g_idx[static_cast<size_t>(ai)]);
                        const auto & src_xqs = tarkh_a8_batch_cache_[act_u_idx[static_cast<size_t>(ai)]].xqs;
                        if (full_order) {
                            eu.matmul_batch_preq(src_xqs.data(), tls.xs.data(), nt, tls.ys_u.data(), inner_pool);
                        } else if (nt == 1) {
                            eu.matvec_preq(src_xqs[static_cast<size_t>(b_bkt_tok_[static_cast<size_t>(off)])], tls.xs[0], tls.ys_u[0], inner_pool);
                        } else if (same_rot) {
                            eu.matmul_batch_preq_ptrs(tls.xqp_g.data(), tls.xs.data(), nt, tls.ys_u.data(), inner_pool);
                        } else {
                            if (static_cast<int>(tls.xqp_u.size()) < nt) tls.xqp_u.resize(static_cast<size_t>(nt));
                            for (int i = 0; i < nt; ++i) tls.xqp_u[static_cast<size_t>(i)] = &src_xqs[static_cast<size_t>(b_bkt_tok_[static_cast<size_t>(off + i)])];
                            eu.matmul_batch_preq_ptrs(tls.xqp_u.data(), tls.xs.data(), nt, tls.ys_u.data(), inner_pool);
                        }
                    } else {
                        eu.matmul_batch_f32(tls.xs.data(), nt, tls.ys_u.data(), inner_pool);
                    }
                    for (int i = 0; i < nt; ++i) {
                        silu_mul_vec(tls.tmid.data() + static_cast<size_t>(i) * MI,
                                     tls.ys_g[static_cast<size_t>(i)], tls.ys_u[static_cast<size_t>(i)], MI);
                    }
                }
                const auto & dn = qpool_active ? qpool_dn_copy : ly.f_exp_down[static_cast<size_t>(eid)];
                if (dn.uses_a8()) {
                    tls.m_xqs.resize(static_cast<size_t>(nt));
                    const bool need_2d = dn.needs_tvq2d();
                    const bool need_hbcq = dn.needs_hbcq();
                    for (int i = 0; i < nt; ++i) {
                        qc::tarkh::quantize_a8_tvq(tls.m_xs[static_cast<size_t>(i)], MI, dn.rot_in, dn.sign_in_bits,
                                                  dn.perm_in_ptr, dn.perm_in_is_u16, need_2d,
                                                  tls.m_xqs[static_cast<size_t>(i)], need_hbcq);
                    }
                    if (nt == 1) dn.matvec_preq(tls.m_xqs[0], tls.m_xs[0], tls.ys_out[0], inner_pool);
                    else         dn.matmul_batch_preq(tls.m_xqs.data(), tls.m_xs.data(), nt, tls.ys_out.data(), inner_pool);
                } else {
                    dn.matmul_batch_f32(tls.m_xs.data(), nt, tls.ys_out.data(), inner_pool);
                }
            }
        };
        // 5b) Tarkh v2.0.5 RAM-Aware Single-Submit Batched Vulkan DP4A MoE Prefill (CPU + Adreno 750 Split-Expert Co-Execution!)
        //     Supports BOTH TARKH002 (H-BCQ) AND TARKH001 (TVQ2/TVQ2p5/TVQ3/TVQ4 DP4A)!
        bool vk_moe_done = false;
        double env_mf = 0.0;
        const bool env_mf_set = qc::read_tarkh_vk_moe_frac_env(env_mf);
        const bool user_mf_override = env_mf_set || vk_.tarkh_moe_gpu_frac_overridden();
        const double override_mf = env_mf_set ? env_mf : vk_.tarkh_moe_gpu_frac();
        const double avg_me = static_cast<double>(running) / static_cast<double>(std::max(1, n_act));
        const bool vk_any_moe_ready = vk_.tarkh_moe_batch_ready() || vk_.tarkh_tvq_moe_batch_ready();
        const uint64_t eff_vk_model_bytes = qpool_active
            ? (quanta_pool_.pool_bytes() + quanta_pool_.core_bytes())
            : tarkh_file_bytes_;
        const double vk_moe_frac = (vk_tarkh_active_ && vk_any_moe_ready && B >= 64 && n_act >= 2)
            ? qc::resolve_tarkh_vk_moe_gpu_frac(
                  qc::TarkhMoeArch::MiniCpm5_64E,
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
            const int first_eid = active[0];
            const bool use_tvq_moe =
                vk_.tarkh_tvq_moe_batch_ready() &&
                ly.f_exp_down[static_cast<size_t>(first_eid)].kind == qc::tarkh::StorageKind::TarkhVQ;
            const bool use_hbcq_moe = !use_tvq_moe && vk_.tarkh_moe_batch_ready();

            vs.cand_ais.clear();
            if (use_tvq_moe || use_hbcq_moe) {
                for (int ai = 0; ai < n_act; ++ai) {
                    const int eid = active[static_cast<size_t>(ai)];
                    const int nt = b_exp_off_[static_cast<size_t>(eid + 1)] - b_exp_off_[static_cast<size_t>(eid)];
                    if (nt < 8) continue;
                    if (qpool_active) {
                        // Quanta Pool: route ONLY HOT RssAnon-resident experts to Vulkan GPU (zero faults!),
                        // keeping ALL COLD experts on CPU workers for parallel zero-pollution ::pread()!
                        const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(eid)];
                        if (pidx < 0 || !qpool_plan_.items[static_cast<size_t>(pidx)].is_hot) continue;
                    }
                    const auto & dn = ly.f_exp_down[static_cast<size_t>(eid)];
                    if (use_tvq_moe) {
                        if (dn.kind != qc::tarkh::StorageKind::TarkhVQ || !AdrenoVk::can_tvq_moe_job(dn.tvq)) continue;
                        if (fused_gu) {
                            const auto & gu = ly.f_exp_gate_up[static_cast<size_t>(eid)];
                            if (gu.kind != qc::tarkh::StorageKind::TarkhVQ || !AdrenoVk::can_tvq_moe_job(gu.tvq)) continue;
                        } else {
                            const auto & eg = ly.f_exp_gate[static_cast<size_t>(eid)];
                            const auto & eu = ly.f_exp_up[static_cast<size_t>(eid)];
                            if (eg.kind != qc::tarkh::StorageKind::TarkhVQ || !AdrenoVk::can_tvq_moe_job(eg.tvq) ||
                                eu.kind != qc::tarkh::StorageKind::TarkhVQ || !AdrenoVk::can_tvq_moe_job(eu.tvq)) continue;
                        }
                    } else {
                        if (dn.kind != qc::tarkh::StorageKind::TarkhBCQ || !AdrenoVk::can_hbcq_moe_job(dn.hbcq)) continue;
                        if (fused_gu) {
                            const auto & gu = ly.f_exp_gate_up[static_cast<size_t>(eid)];
                            if (gu.kind != qc::tarkh::StorageKind::TarkhBCQ || !AdrenoVk::can_hbcq_moe_job(gu.hbcq)) continue;
                        } else {
                            const auto & eg = ly.f_exp_gate[static_cast<size_t>(eid)];
                            const auto & eu = ly.f_exp_up[static_cast<size_t>(eid)];
                            if (eg.kind != qc::tarkh::StorageKind::TarkhBCQ || !AdrenoVk::can_hbcq_moe_job(eg.hbcq) ||
                                eu.kind != qc::tarkh::StorageKind::TarkhBCQ || !AdrenoVk::can_hbcq_moe_job(eu.hbcq)) continue;
                        }
                    }
                    vs.cand_ais.push_back(ai);
                }
            }
            if (!vs.cand_ais.empty()) {
                // Sort heaviest experts first (deterministic tie-break on eid) for peak GPU arithmetic intensity!
                std::sort(vs.cand_ais.begin(), vs.cand_ais.end(), [&](int a, int b) {
                    const int ea = active[static_cast<size_t>(a)];
                    const int eb = active[static_cast<size_t>(b)];
                    const int na = b_exp_off_[static_cast<size_t>(ea + 1)] - b_exp_off_[static_cast<size_t>(ea)];
                    const int nb = b_exp_off_[static_cast<size_t>(eb + 1)] - b_exp_off_[static_cast<size_t>(eb)];
                    return (na != nb) ? (na > nb) : (ea < eb);
                });

                const int target_gpu_toks = std::max(12, static_cast<int>(std::llround(static_cast<double>(running) * vk_moe_frac)));
                vs.is_gpu.assign(static_cast<size_t>(n_act), 0u);
                vs.gpu_ais.clear();
                vs.gpu_tok_off.clear();
                int gpu_tok_sum = 0;
                for (int ai : vs.cand_ais) {
                    const int eid = active[static_cast<size_t>(ai)];
                    const int nt = b_exp_off_[static_cast<size_t>(eid + 1)] - b_exp_off_[static_cast<size_t>(eid)];
                    vs.is_gpu[static_cast<size_t>(ai)] = 1u;
                    vs.gpu_ais.push_back(ai);
                    vs.gpu_tok_off.push_back(gpu_tok_sum);
                    gpu_tok_sum += nt;
                    if (gpu_tok_sum >= target_gpu_toks) break;
                }
                vs.cpu_ais.clear();
                int cpu_tok_sum = 0;
                for (int ai = 0; ai < n_act; ++ai) {
                    if (!vs.is_gpu[static_cast<size_t>(ai)]) {
                        vs.cpu_ais.push_back(ai);
                        const int eid = active[static_cast<size_t>(ai)];
                        cpu_tok_sum += b_exp_off_[static_cast<size_t>(eid + 1)] - b_exp_off_[static_cast<size_t>(eid)];
                    }
                }
                std::sort(vs.cpu_ais.begin(), vs.cpu_ais.end(), [&](int a, int b) {
                    const int ea = active[static_cast<size_t>(a)];
                    const int eb = active[static_cast<size_t>(b)];
                    const int na = b_exp_off_[static_cast<size_t>(ea + 1)] - b_exp_off_[static_cast<size_t>(ea)];
                    const int nb = b_exp_off_[static_cast<size_t>(eb + 1)] - b_exp_off_[static_cast<size_t>(eb)];
                    return (na != nb) ? (na > nb) : (ea < eb);
                });

                // Split CPU experts 2:1 across Stage 1 (gate_up = 2/3 GPU FLOPs) and Stage 2 (down = 1/3 GPU FLOPs).
                const int shexp_tok_equiv = fuse_shexp ? ((B * ly.f_sh_gate.N) / std::max(1, MI)) : 0;
                const int target_c1_toks = std::max(0, ((cpu_tok_sum + shexp_tok_equiv) * 2) / 3 - shexp_tok_equiv);
                vs.cpu_s1.clear();
                vs.cpu_s2.clear();
                int c1_acc = 0;
                for (int ai : vs.cpu_ais) {
                    const int eid = active[static_cast<size_t>(ai)];
                    const int nt = b_exp_off_[static_cast<size_t>(eid + 1)] - b_exp_off_[static_cast<size_t>(eid)];
                    if (c1_acc < target_c1_toks) {
                        vs.cpu_s1.push_back(ai);
                        c1_acc += nt;
                    } else {
                        vs.cpu_s2.push_back(ai);
                    }
                }

                auto exec_cpu_slice = [&](const std::vector<int> & list, size_t beg, size_t end, bool with_shexp) {
                    const int n_c = static_cast<int>(end - beg);
                    if (with_shexp) {
                        if (n_c == 0) {
                            run_shared(pool_);
                        } else if (pool_ && pool_->n_threads() > 1) {
                            pool_->parallel_steal(n_c + 1, 1, [&](int a0, int a1) {
                                for (int k = a0; k < a1; ++k) {
                                    if (k == 0) run_shared(nullptr);
                                    else        run_active_one(list[beg + static_cast<size_t>(k - 1)], nullptr);
                                }
                            });
                        } else {
                            run_shared(pool_);
                            for (int k = 0; k < n_c; ++k) run_active_one(list[beg + static_cast<size_t>(k)], pool_);
                        }
                    } else if (n_c > 0) {
                        if (pool_ && pool_->n_threads() > 1 && n_c >= 2) {
                            pool_->parallel_steal(n_c, 1, [&](int a0, int a1) {
                                for (int k = a0; k < a1; ++k) run_active_one(list[beg + static_cast<size_t>(k)], nullptr);
                            });
                        } else {
                            for (int k = 0; k < n_c; ++k) run_active_one(list[beg + static_cast<size_t>(k)], pool_);
                        }
                    }
                };

                const size_t n_gtok = static_cast<size_t>(gpu_tok_sum);
                vs.gu_buf.resize(n_gtok * static_cast<size_t>(2 * MI));
                vs.mid_buf.resize(n_gtok * static_cast<size_t>(MI));
                vs.xqp_g.resize(n_gtok);
                if (!fused_gu) vs.xqp_u.resize(n_gtok);
                vs.yp_gu.resize(n_gtok);
                if (!fused_gu) vs.yp_u.resize(n_gtok);
                vs.mid_xqs.resize(n_gtok);
                vs.xqp_dn.resize(n_gtok);
                vs.yp_dn.resize(n_gtok);

                const size_t n_gpu = vs.gpu_ais.size();
                if (use_tvq_moe) {
                    vs.tvq_gu_jobs.clear();
                    vs.tvq_dn_jobs.clear();
                    vs.tvq_gu_jobs.reserve(fused_gu ? n_gpu : (2u * n_gpu));
                    vs.tvq_dn_jobs.reserve(n_gpu);
                    if (qpool_active) {
                        vs.qpool_tvq_gu.resize(fused_gu ? n_gpu : (2u * n_gpu));
                        vs.qpool_tvq_dn.resize(n_gpu);
                    }
                } else {
                    vs.gu_jobs.clear();
                    vs.dn_jobs.clear();
                    vs.gu_jobs.reserve(fused_gu ? n_gpu : (2u * n_gpu));
                    vs.dn_jobs.reserve(n_gpu);
                    if (qpool_active) {
                        vs.qpool_hbcq_gu.resize(fused_gu ? n_gpu : (2u * n_gpu));
                        vs.qpool_hbcq_dn.resize(n_gpu);
                    }
                }

                for (size_t gi = 0; gi < n_gpu; ++gi) {
                    const int ai = vs.gpu_ais[gi];
                    const int eid = active[static_cast<size_t>(ai)];
                    const int off = b_exp_off_[static_cast<size_t>(eid)];
                    const int nt = b_exp_off_[static_cast<size_t>(eid + 1)] - off;
                    const size_t g_off = static_cast<size_t>(vs.gpu_tok_off[gi]);
                    const uint8_t * sbase = qpool_active
                        ? qpool_plan_.items[static_cast<size_t>(qpool_plan_.eid_to_plan[static_cast<size_t>(eid)])].ptr
                        : nullptr;
                    const auto & src_xqs_g = tarkh_a8_batch_cache_[act_g_idx[static_cast<size_t>(ai)]].xqs;
                    for (int i = 0; i < nt; ++i) {
                        const int tok_i = b_bkt_tok_[static_cast<size_t>(off + i)];
                        vs.xqp_g[g_off + static_cast<size_t>(i)] = &src_xqs_g[static_cast<size_t>(tok_i)];
                        vs.yp_gu[g_off + static_cast<size_t>(i)] = vs.gu_buf.data() + (g_off + static_cast<size_t>(i)) * static_cast<size_t>(2 * MI);
                        vs.yp_dn[g_off + static_cast<size_t>(i)] = b_partial_y_.data() + static_cast<size_t>(off + i) * static_cast<size_t>(H);
                    }
                    if (fused_gu) {
                        const auto & gu = ly.f_exp_gate_up[static_cast<size_t>(eid)];
                        if (use_tvq_moe) {
                            const qc::tarkh::TarkhVqMatrixView * wptr = &gu.tvq;
                            if (qpool_active) {
                                vs.qpool_tvq_gu[gi] = gu.tvq;
                                quanta_pool_.patch_tvq(l, eid, 0, sbase, vs.qpool_tvq_gu[gi]);
                                wptr = &vs.qpool_tvq_gu[gi];
                            }
                            vs.tvq_gu_jobs.push_back(qc::TvqMoeJob{ wptr, vs.xqp_g.data() + g_off, nt, vs.yp_gu.data() + g_off });
                        } else {
                            const qc::tarkh::HbcqMatrixView * wptr = &gu.hbcq;
                            if (qpool_active) {
                                vs.qpool_hbcq_gu[gi] = gu.hbcq;
                                quanta_pool_.patch_hbcq(l, eid, 0, sbase, vs.qpool_hbcq_gu[gi]);
                                wptr = &vs.qpool_hbcq_gu[gi];
                            }
                            vs.gu_jobs.push_back(qc::HbcqMoeJob{ wptr, vs.xqp_g.data() + g_off, nt, vs.yp_gu.data() + g_off });
                        }
                    } else {
                        const auto & eg = ly.f_exp_gate[static_cast<size_t>(eid)];
                        const auto & eu = ly.f_exp_up[static_cast<size_t>(eid)];
                        const auto & src_xqs_u = tarkh_a8_batch_cache_[act_u_idx[static_cast<size_t>(ai)]].xqs;
                        for (int i = 0; i < nt; ++i) {
                            const int tok_i = b_bkt_tok_[static_cast<size_t>(off + i)];
                            vs.xqp_u[g_off + static_cast<size_t>(i)] = &src_xqs_u[static_cast<size_t>(tok_i)];
                            vs.yp_u[g_off + static_cast<size_t>(i)]  = vs.yp_gu[g_off + static_cast<size_t>(i)] + MI;
                        }
                        if (use_tvq_moe) {
                            const qc::tarkh::TarkhVqMatrixView * wg_ptr = &eg.tvq;
                            const qc::tarkh::TarkhVqMatrixView * wu_ptr = &eu.tvq;
                            if (qpool_active) {
                                vs.qpool_tvq_gu[2u * gi] = eg.tvq;
                                vs.qpool_tvq_gu[2u * gi + 1u] = eu.tvq;
                                quanta_pool_.patch_tvq(l, eid, 0, sbase, vs.qpool_tvq_gu[2u * gi]);
                                quanta_pool_.patch_tvq(l, eid, 1, sbase, vs.qpool_tvq_gu[2u * gi + 1u]);
                                wg_ptr = &vs.qpool_tvq_gu[2u * gi];
                                wu_ptr = &vs.qpool_tvq_gu[2u * gi + 1u];
                            }
                            vs.tvq_gu_jobs.push_back(qc::TvqMoeJob{ wg_ptr, vs.xqp_g.data() + g_off, nt, vs.yp_gu.data() + g_off });
                            vs.tvq_gu_jobs.push_back(qc::TvqMoeJob{ wu_ptr, vs.xqp_u.data() + g_off, nt, vs.yp_u.data() + g_off });
                        } else {
                            const qc::tarkh::HbcqMatrixView * wg_ptr = &eg.hbcq;
                            const qc::tarkh::HbcqMatrixView * wu_ptr = &eu.hbcq;
                            if (qpool_active) {
                                vs.qpool_hbcq_gu[2u * gi] = eg.hbcq;
                                vs.qpool_hbcq_gu[2u * gi + 1u] = eu.hbcq;
                                quanta_pool_.patch_hbcq(l, eid, 0, sbase, vs.qpool_hbcq_gu[2u * gi]);
                                quanta_pool_.patch_hbcq(l, eid, 1, sbase, vs.qpool_hbcq_gu[2u * gi + 1u]);
                                wg_ptr = &vs.qpool_hbcq_gu[2u * gi];
                                wu_ptr = &vs.qpool_hbcq_gu[2u * gi + 1u];
                            }
                            vs.gu_jobs.push_back(qc::HbcqMoeJob{ wg_ptr, vs.xqp_g.data() + g_off, nt, vs.yp_gu.data() + g_off });
                            vs.gu_jobs.push_back(qc::HbcqMoeJob{ wu_ptr, vs.xqp_u.data() + g_off, nt, vs.yp_u.data() + g_off });
                        }
                    }
                }

                // Stage 1: Single-Submit Batched GPU gate_up || CPU shared_expert + cpu_s1!
                if (use_tvq_moe) {
                    qc::partition_tvq_moe_waves(vk_, vs.tvq_gu_jobs, vs.waves);
                    const size_t n_w1 = vs.waves.size();
                    for (size_t wi = 0; wi < n_w1; ++wi) {
                        const size_t c0 = (wi * vs.cpu_s1.size()) / n_w1;
                        const size_t c1 = ((wi + 1u) * vs.cpu_s1.size()) / n_w1;
                        const bool with_sh = (fuse_shexp && wi == 0u);
                        const auto & wjobs = (n_w1 == 1u) ? vs.tvq_gu_jobs : ([&]() -> const std::vector<qc::TvqMoeJob> & {
                            vs.tvq_wave_jobs.assign(vs.tvq_gu_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].first),
                                                    vs.tvq_gu_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].second));
                            return vs.tvq_wave_jobs;
                        })();
                        if (!vk_.gemm_tarkh_tvq_a8_batch_moe_hybrid(
                                wjobs, [&]() { exec_cpu_slice(vs.cpu_s1, c0, c1, with_sh); }, pool_)) {
                            for (const auto & jb : wjobs) {
                                qc::tarkh::matmul_batch_q8_ptrs(*jb.w, jb.xq_ptrs, jb.m, jb.y_ptrs, pool_);
                            }
                            exec_cpu_slice(vs.cpu_s1, c0, c1, with_sh);
                        }
                    }
                } else {
                    qc::partition_hbcq_moe_waves(vk_, vs.gu_jobs, vs.waves);
                    const size_t n_w1 = vs.waves.size();
                    for (size_t wi = 0; wi < n_w1; ++wi) {
                        const size_t c0 = (wi * vs.cpu_s1.size()) / n_w1;
                        const size_t c1 = ((wi + 1u) * vs.cpu_s1.size()) / n_w1;
                        const bool with_sh = (fuse_shexp && wi == 0u);
                        const auto & wjobs = (n_w1 == 1u) ? vs.gu_jobs : ([&]() -> const std::vector<qc::HbcqMoeJob> & {
                            vs.wave_jobs.assign(vs.gu_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].first),
                                                vs.gu_jobs.begin() + static_cast<std::ptrdiff_t>(vs.waves[wi].second));
                            return vs.wave_jobs;
                        })();
                        if (!vk_.gemm_tarkh_hbcq_a8_batch_moe_hybrid(
                                wjobs, [&]() { exec_cpu_slice(vs.cpu_s1, c0, c1, with_sh); }, pool_)) {
                            for (const auto & jb : wjobs) {
                                qc::tarkh::matmul_batch_q8_ptrs(*jb.w, jb.xq_ptrs, jb.m, jb.y_ptrs, pool_);
                            }
                            exec_cpu_slice(vs.cpu_s1, c0, c1, with_sh);
                        }
                    }
                }

                // Parallel SiLU*mul + compact A8 quantize (need_2d=false & need_hbcq=false: GPU reads contiguous q + scale!)
                auto act_quant_gpu = [&](int g0, int g1) {
                    for (int gi = g0; gi < g1; ++gi) {
                        const int ai = vs.gpu_ais[static_cast<size_t>(gi)];
                        const int eid = active[static_cast<size_t>(ai)];
                        const int off = b_exp_off_[static_cast<size_t>(eid)];
                        const int nt = b_exp_off_[static_cast<size_t>(eid + 1)] - off;
                        const size_t g_off = static_cast<size_t>(vs.gpu_tok_off[static_cast<size_t>(gi)]);
                        const auto & dn = ly.f_exp_down[static_cast<size_t>(eid)];
                        for (int i = 0; i < nt; ++i) {
                            const size_t idx = g_off + static_cast<size_t>(i);
                            const float * gi_ptr = vs.gu_buf.data() + idx * static_cast<size_t>(2 * MI);
                            float * mp = vs.mid_buf.data() + idx * static_cast<size_t>(MI);
                            silu_mul_vec(mp, gi_ptr, gi_ptr + MI, MI);
                            qc::tarkh::quantize_a8_tvq(mp, MI, dn.rot_in, dn.sign_in_bits,
                                                      dn.perm_in_ptr, dn.perm_in_is_u16, /*need_2d=*/false,
                                                      vs.mid_xqs[idx], /*need_hbcq=*/false);
                            vs.xqp_dn[idx] = &vs.mid_xqs[idx];
                        }
                    }
                };
                if (pool_ && pool_->n_threads() > 1 && n_gpu >= 2u) {
                    pool_->parallel_steal(static_cast<int>(n_gpu), 1, act_quant_gpu);
                } else {
                    act_quant_gpu(0, static_cast<int>(n_gpu));
                }

                for (size_t gi = 0; gi < n_gpu; ++gi) {
                    const int ai = vs.gpu_ais[gi];
                    const int eid = active[static_cast<size_t>(ai)];
                    const int off = b_exp_off_[static_cast<size_t>(eid)];
                    const int nt = b_exp_off_[static_cast<size_t>(eid + 1)] - off;
                    const size_t g_off = static_cast<size_t>(vs.gpu_tok_off[gi]);
                    const auto & dn = ly.f_exp_down[static_cast<size_t>(eid)];
                    const uint8_t * sbase = qpool_active
                        ? qpool_plan_.items[static_cast<size_t>(qpool_plan_.eid_to_plan[static_cast<size_t>(eid)])].ptr
                        : nullptr;
                    const int dn_mat_idx = fused_gu ? 1 : 2;
                    if (use_tvq_moe) {
                        const qc::tarkh::TarkhVqMatrixView * wptr = &dn.tvq;
                        if (qpool_active) {
                            vs.qpool_tvq_dn[gi] = dn.tvq;
                            quanta_pool_.patch_tvq(l, eid, dn_mat_idx, sbase, vs.qpool_tvq_dn[gi]);
                            wptr = &vs.qpool_tvq_dn[gi];
                        }
                        vs.tvq_dn_jobs.push_back(qc::TvqMoeJob{ wptr, vs.xqp_dn.data() + g_off, nt, vs.yp_dn.data() + g_off });
                    } else {
                        const qc::tarkh::HbcqMatrixView * wptr = &dn.hbcq;
                        if (qpool_active) {
                            vs.qpool_hbcq_dn[gi] = dn.hbcq;
                            quanta_pool_.patch_hbcq(l, eid, dn_mat_idx, sbase, vs.qpool_hbcq_dn[gi]);
                            wptr = &vs.qpool_hbcq_dn[gi];
                        }
                        vs.dn_jobs.push_back(qc::HbcqMoeJob{ wptr, vs.xqp_dn.data() + g_off, nt, vs.yp_dn.data() + g_off });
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
                                wjobs, [&]() { exec_cpu_slice(vs.cpu_s2, c0, c1, false); }, pool_)) {
                            for (const auto & jb : wjobs) {
                                qc::tarkh::matmul_batch_q8_ptrs(*jb.w, jb.xq_ptrs, jb.m, jb.y_ptrs, pool_);
                            }
                            exec_cpu_slice(vs.cpu_s2, c0, c1, false);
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
                                wjobs, [&]() { exec_cpu_slice(vs.cpu_s2, c0, c1, false); }, pool_)) {
                            for (const auto & jb : wjobs) {
                                qc::tarkh::matmul_batch_q8_ptrs(*jb.w, jb.xq_ptrs, jb.m, jb.y_ptrs, pool_);
                            }
                            exec_cpu_slice(vs.cpu_s2, c0, c1, false);
                        }
                    }
                }
                vk_moe_done = true;
            }
        }
        if (!vk_moe_done) {
            if (qpool_active && !qpool_is_prefill && qpool_plan_.n_cold_pread > 0 &&
                pool_ && pool_->n_threads() > 1 && n_act >= 2) {
                // Speculative verify (B=2..16): launch COLD ::pread() experts FIRST across parallel threads
                // so flash reads overlap concurrently with Shared Expert + HOT RAM-resident experts!
                qpool_exec_order_.clear();
                qpool_exec_order_.reserve(static_cast<size_t>(n_act + (fuse_shexp ? 1 : 0)));
                for (int ai = 0; ai < n_act; ++ai) {
                    const int eid = active[static_cast<size_t>(ai)];
                    const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(eid)];
                    if (pidx >= 0 && qpool_plan_.items[static_cast<size_t>(pidx)].needs_pread) {
                        qpool_exec_order_.push_back(ai);
                    }
                }
                if (fuse_shexp) qpool_exec_order_.push_back(-1);
                for (int ai = 0; ai < n_act; ++ai) {
                    const int eid = active[static_cast<size_t>(ai)];
                    const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(eid)];
                    if (pidx < 0 || !qpool_plan_.items[static_cast<size_t>(pidx)].needs_pread) {
                        qpool_exec_order_.push_back(ai);
                    }
                }
                const int n_ord = static_cast<int>(qpool_exec_order_.size());
                pool_->parallel_dynamic(n_ord, [&](int a0, int a1) {
                    for (int idx = a0; idx < a1; ++idx) {
                        const int ai = qpool_exec_order_[static_cast<size_t>(idx)];
                        if (ai < 0) run_shared(nullptr);
                        else        run_active_one(ai, nullptr);
                    }
                });
            } else if (fuse_shexp) {
                pool_->parallel_dynamic(n_act + 1, [&](int a0, int a1) {
                    for (int ai = a0; ai < a1; ++ai) {
                        if (ai == 0) run_shared(nullptr);
                        else         run_active_one(ai - 1, nullptr);
                    }
                });
            } else if (pool_ && pool_->n_threads() > 1 && n_act >= 2) {
                pool_->parallel_dynamic(n_act, [&](int a0, int a1) {
                    for (int ai = a0; ai < a1; ++ai) run_active_one(ai, nullptr);
                });
            } else {
                for (int ai = 0; ai < n_act; ++ai) run_active_one(ai, pool_);
            }
        }
        if (const int err = qpool_io_err.load(std::memory_order_relaxed); err != 0) {
            throw std::runtime_error("QuantaExpertPool: ::pread() failed in MiniCPM5 batch MoE (errno=" +
                                     std::to_string(err) + ")");
        }

        if (qpool_active) {
            quanta_pool_.commit_promotions(qpool_plan_);
            if (!qpool_is_prefill && l == quanta_pool_.last_moe_layer()) {
                quanta_pool_.on_decode_step_done();
            }
        }

        // 6) Deterministic top-K reduction per token (exact match with run_moe_step_tarkh!)
        auto do_reduce = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * dst = out_b + static_cast<size_t>(t) * H;
                for (int k = 0; k < K; ++k) {
                    const int slot = tok_slot[static_cast<size_t>(t) * K + k];
                    if (slot < 0) continue;
                    const float w = tok_w[static_cast<size_t>(t) * K + k];
                    const float * src = b_partial_y_.data() + static_cast<size_t>(slot) * H;
                    int j = 0;
#if defined(__aarch64__)
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (; j + 3 < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(src + j), vw));
#elif defined(__AVX2__) && defined(__FMA__)
                    const __m256 vw = _mm256_set1_ps(w);
                    for (; j + 7 < H; j += 8) _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(_mm256_loadu_ps(src + j), vw, _mm256_loadu_ps(dst + j)));
#endif
                    for (; j < H; ++j) dst[j] += src[j] * w;
                }
            }
        };
        if (B >= 8 && pool_ && pool_->n_threads() > 1) pool_->parallel_steal(B, 2, do_reduce);
        else do_reduce(0, B);

        // P1 / v2.0.5 Hot-Expert RAM Protection: drop strictly interior 4K pages of cold tail routed experts
        // (bottom 50% by hit count, NEVER dropping hot Top-K experts, Attention, Dense, Shared Expert, or LM Head!)
        // ONLY when explicitly forced (--prefill-drop-cold / TARKH_PREFILL_DROP_COLD=1) OR live MemAvailable tightens
        // (< 1800 MiB, or < 2400 MiB on large B >= 256 final chunks) so short/medium prompts keep touched experts warm!
        if (!qpool_active && tarkh_mode_ && !spec_tree_mode_ && !spec_recording_ && B >= 32 &&
            (prefill_drop_cold_explicit_ || prefill_drop_cold_auto_allow_)) {
            if (!prefill_drop_cold_explicit_ && ((l & 7) == 0 || is_last_prefill_chunk)) {
                const int64_t avail_live = read_linux_mem_avail_mib();
                if (avail_live > 0) prefill_mem_avail_mib_ = avail_live;
            }
            const bool should_drop_now = prefill_drop_cold_explicit_
                ? (is_last_prefill_chunk || prefill_drop_cold_mid_)
                : (prefill_mem_avail_mib_ > 0 &&
                   ((prefill_mem_avail_mib_ < 1800) ||
                    (is_last_prefill_chunk && B >= 256 && prefill_mem_avail_mib_ < 2400)));
            if (should_drop_now) {
                const uint8_t * fbase = tarkh_file_.file_bytes();
                const size_t fsize = tarkh_file_.file_size();
                const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
                const int ffd = tarkh_file_.fd();
                (void)ffd;
                if (fbase && fsize > 0 && n_act > K) {
                    const uintptr_t fb_addr = reinterpret_cast<uintptr_t>(fbase);
                    const uintptr_t fe_addr = fb_addr + fsize;
                    auto drop_lin = [&](const minicpm5_tarkh_detail::TarkhLinear & W) {
                        const uint8_t * ptr = nullptr;
                        size_t len = 0;
                        if (W.kind == qc::tarkh::StorageKind::TarkhVQ && W.tvq.packed && W.tvq.N > 0 && W.tvq.K > 0) {
                            ptr = W.tvq.packed;
                            len = static_cast<size_t>(W.tvq.N / 4) * qc::tarkh::tvq_strip_bytes(W.tvq.code, W.tvq.K);
                        } else if (W.kind == qc::tarkh::StorageKind::TarkhBCQ && W.hbcq.data && W.hbcq.data_nbytes > 0) {
                            ptr = W.hbcq.data;
                            len = W.hbcq.total_bytes();
                        } else if (W.kind == qc::tarkh::StorageKind::Packed && W.packed.streams && W.packed.N > 0 && W.packed.K > 0) {
                            ptr = reinterpret_cast<const uint8_t *>(W.packed.streams);
                            len = static_cast<size_t>(W.packed.N / 16) * static_cast<size_t>(W.packed.K / 16) *
                                  static_cast<size_t>(qc::tarkh::code_spec(W.packed.code).W) * sizeof(uint32_t);
                        } else if (W.kind == qc::tarkh::StorageKind::Plain8 && W.plain8.u8 && W.plain8.N > 0 && W.plain8.K > 0) {
                            ptr = W.plain8.u8;
                            len = static_cast<size_t>(W.plain8.N) * static_cast<size_t>(W.plain8.K);
                        }
                        if (!ptr || len < 2 * ps) return;
                        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
                        const uintptr_t p1 = p0 + len;
                        if (p0 < fb_addr || p1 > fe_addr) return;
                        const uintptr_t a0 = (p0 + ps - 1) & ~(ps - 1);
                        const uintptr_t a1 = p1 & ~(ps - 1);
                        if (a1 > a0) {
                            const size_t clen = a1 - a0;
                            ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                            if (ffd >= 0) {
                                ::posix_fadvise(ffd, static_cast<off_t>(a0 - fb_addr), static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                            }
#endif
                            prefill_drop_bytes_ += clen;
                        }
                    };
                    std::vector<int> rank_eids = active;
                    std::sort(rank_eids.begin(), rank_eids.end(), [&](int a, int b) {
                        const int na = b_exp_off_[static_cast<size_t>(a + 1)] - b_exp_off_[static_cast<size_t>(a)];
                        const int nb = b_exp_off_[static_cast<size_t>(b + 1)] - b_exp_off_[static_cast<size_t>(b)];
                        return (na != nb) ? (na > nb) : (a < b);
                    });
                    const int n_keep = std::max(K, (n_act + 1) / 2);
                    for (int idx = n_keep; idx < n_act; ++idx) {
                        const int eid = rank_eids[static_cast<size_t>(idx)];
                        if (fused_gu) {
                            drop_lin(ly.f_exp_gate_up[static_cast<size_t>(eid)]);
                        } else {
                            drop_lin(ly.f_exp_gate[static_cast<size_t>(eid)]);
                            drop_lin(ly.f_exp_up[static_cast<size_t>(eid)]);
                        }
                        drop_lin(ly.f_exp_down[static_cast<size_t>(eid)]);
                        ++prefill_drop_exps_;
                    }
                }
            }
        }
    }

    void compute_lm_head_tarkh(const float * h, float * out) {
        const float * hp[1] = { h };
        float * yp[1] = { out };
        compute_lm_head_batch_tarkh(hp, 1, yp);
    }

    void compute_lm_head_batch_tarkh(const float * const * h_ptrs, int B, float * const * out_ptrs,
                                    const int32_t * tree_tokens = nullptr, const int * tree_parents = nullptr) {
        if (B <= 0) return;
        const int V = cfg_.vocab_size;
        if (tarkh_lm_head_.N == V) {
            if (opts_.hot_head_tau <= 0.0f) {
                qc::tarkh::exact_lm_head_batch(
                    tarkh_lm_head_, &tarkh_exact_head_idx_, h_ptrs, B, out_ptrs, V, 129984, V, pool_,
                    exact_spec_greedy_, tree_tokens, tree_parents,
                    exact_probe_ids_.empty() ? nullptr : exact_probe_ids_.data(),
                    static_cast<int>(exact_probe_ids_.size()), 0.0f,
                    &tarkh_exact_pruned_tokens_, &tarkh_exact_skipped_strips_);
            } else {
                qc::tarkh::hot_head_indexed_cascade_batch(
                    tarkh_lm_head_, tarkh_hot_head_, h_ptrs, B, out_ptrs, V, opts_.hot_head_tau, 129984, V, pool_,
                    &tarkh_hot_hits_, &tarkh_cold_fallbacks_, tree_tokens, tree_parents);
            }
        } else {
            const size_t n_pad = static_cast<size_t>(tarkh_lm_head_.N);
            if (tarkh_logits_tmp_.size() < static_cast<size_t>(B) * n_pad) {
                tarkh_logits_tmp_.resize(static_cast<size_t>(B) * n_pad);
            }
            std::vector<float *> tmp_ys(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) tmp_ys[static_cast<size_t>(b)] = tarkh_logits_tmp_.data() + static_cast<size_t>(b) * n_pad;
            if (opts_.hot_head_tau <= 0.0f) {
                qc::tarkh::exact_lm_head_batch(
                    tarkh_lm_head_, &tarkh_exact_head_idx_, h_ptrs, B, tmp_ys.data(), V, 129984, V, pool_,
                    exact_spec_greedy_, tree_tokens, tree_parents,
                    exact_probe_ids_.empty() ? nullptr : exact_probe_ids_.data(),
                    static_cast<int>(exact_probe_ids_.size()), 0.0f,
                    &tarkh_exact_pruned_tokens_, &tarkh_exact_skipped_strips_);
            } else {
                qc::tarkh::hot_head_indexed_cascade_batch(
                    tarkh_lm_head_, tarkh_hot_head_, h_ptrs, B, tmp_ys.data(), V, opts_.hot_head_tau, 129984, V, pool_,
                    &tarkh_hot_hits_, &tarkh_cold_fallbacks_, tree_tokens, tree_parents);
            }
            for (int b = 0; b < B; ++b) {
                std::memcpy(out_ptrs[b], tmp_ys[static_cast<size_t>(b)], static_cast<size_t>(V) * sizeof(float));
            }
        }
    }
};

} // namespace qc
