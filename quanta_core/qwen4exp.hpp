// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif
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
#include "kv_disk_cache.hpp"
#include "kv_store.hpp"
#include "mflash_kv.hpp"
#include "pool.hpp"
#include "prompt_lookup.hpp"
#include "quanta_expert_pool.hpp"
#include "qwen4_vk_decode.hpp"
#include "tarkh_device_profile.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace qc {

namespace qwen4_tarkh_detail {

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
            if (tvq.is_4d()) return false; // 4D-VQ uses fast SIMD CPU prefill & native Qwen4VkDecode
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
              int expect_N = -1, int expect_K = -1) {
        const qc::tarkh::TensorRecord & rec = file.tensor(name);
        if (rec.shape.size() == 2) {
            N = static_cast<int>(rec.shape[0]);
            K = static_cast<int>(rec.shape[1]);
        } else if (rec.shape.size() == 1 && expect_N == 1) {
            N = 1;
            K = static_cast<int>(rec.shape[0]);
        } else {
            throw std::runtime_error("Qwen4 TARKH: expected 2D matrix for '" + name + "'");
        }
        kind = rec.kind;
        if (expect_N >= 0 && N != expect_N) {
            throw std::runtime_error("Qwen4 TARKH: shape[0] mismatch for '" + name +
                                     "' (got " + std::to_string(N) + ", expected " + std::to_string(expect_N) + ")");
        }
        if (expect_K >= 0 && K != expect_K) {
            throw std::runtime_error("Qwen4 TARKH: shape[1] mismatch for '" + name +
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
            // Tarkh v2.1: Pre-quantize Exact MoE routers ([256, 2048]), DeltaNet in_proj_a/b ([32, 2048]),
            // HC head_mixer/down ([16, 8192]), AND HC block_inject_weight ([4, 8192], -7.87 MB/tok!)
            // to per-row symmetric INT8 (SDOT/AVX2, -51 MiB/tok DRAM traffic!).
            const bool is_lm_head = (name.find("lm_head") != std::string::npos ||
                                     name.find("output.weight") != std::string::npos);
            const bool is_hc_inject = (name.find("block_inject_weight") != std::string::npos);
            if (!is_lm_head &&
                ((N >= 128 && K <= 4096) ||
                 (N >= 16 && N <= 1024 && K >= 2048 && K <= 8192) ||
                 (is_hc_inject && N >= 4 && K >= 512 && K <= 8192)) && (K % 16 == 0)) {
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
            throw std::runtime_error("Qwen4 TARKH: unsupported storage kind for '" + name + "'");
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

    bool supports_row_range() const {
        if (kind == qc::tarkh::StorageKind::Packed) return packed.rot_out <= 16;
        if (kind == qc::tarkh::StorageKind::Plain8) return plain8.rot_out <= 16;
        if (kind == qc::tarkh::StorageKind::TarkhVQ) return tvq.rot_out <= 16;
        if (kind == qc::tarkh::StorageKind::TarkhBCQ) return hbcq.rot_out <= 1;
        return kind == qc::tarkh::StorageKind::Int8Row;
    }

    void quantize_a8_input(const float * x, qc::tarkh::QuantInputA8 & out) const {
        if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            qc::tarkh::quantize_a8_tvq(x, K, rot_in, sign_in_bits, perm_in_ptr, perm_in_is_u16, tvq.is_2d(), out);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            qc::tarkh::quantize_a8_hbcq(x, K, rot_in, sign_in_bits, perm_in_ptr, perm_in_is_u16, out);
        } else if (kind == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::quantize_a8(x, K, 1, nullptr, out);
        } else {
            qc::tarkh::quantize_a8(x, K, rot_in, sign_in_bits, out);
        }
    }

    void matmul_batch_q8_range(const qc::tarkh::QuantInputA8 * xqs, int B, float * const * ys,
                               int r0, int r1, ThreadPool * pool) const {
        if (B <= 0 || r1 <= r0) return;
        if (kind == qc::tarkh::StorageKind::Packed) {
            qc::tarkh::matmul_batch_q8(packed, xqs, B, ys, pool, r0, r1);
        } else if (kind == qc::tarkh::StorageKind::Plain8) {
            qc::tarkh::matmul_batch_q8(plain8, xqs, B, ys, pool, r0, r1);
        } else if (kind == qc::tarkh::StorageKind::TarkhVQ) {
            qc::tarkh::matmul_batch_q8(tvq, xqs, B, ys, pool, r0, r1);
        } else if (kind == qc::tarkh::StorageKind::TarkhBCQ) {
            qc::tarkh::matmul_batch_q8(hbcq, xqs, B, ys, pool, r0, r1);
        } else if (kind == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::matmul_batch_q8(int8row, xqs, B, ys, pool, r0, r1);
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

    static inline float quantize_row_i8(const float * x, int K, int8_t * q) {
        float amax = 0.0f;
#if defined(__AVX2__)
        __m256 vmax = _mm256_setzero_ps();
        const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        int c = 0;
        for (; c + 15 < K; c += 16) {
            const __m256 a0 = _mm256_and_ps(_mm256_loadu_ps(x + c),     vabs_mask);
            const __m256 a1 = _mm256_and_ps(_mm256_loadu_ps(x + c + 8), vabs_mask);
            vmax = _mm256_max_ps(vmax, _mm256_max_ps(a0, a1));
        }
        for (; c + 7 < K; c += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + c), vabs_mask));
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        amax = _mm_cvtss_f32(m128);
        for (; c < K; ++c) {
            const float av = std::fabs(x[c]);
            if (av > amax) amax = av;
        }
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256 vlo = _mm256_set1_ps(-127.0f);
        const __m256 vhi = _mm256_set1_ps(127.0f);
        c = 0;
        for (; c + 15 < K; c += 16) {
            const __m256 f0 = _mm256_min_ps(vhi, _mm256_max_ps(vlo, _mm256_mul_ps(_mm256_loadu_ps(x + c),     vinv)));
            const __m256 f1 = _mm256_min_ps(vhi, _mm256_max_ps(vlo, _mm256_mul_ps(_mm256_loadu_ps(x + c + 8), vinv)));
            const __m256i i0 = _mm256_cvtps_epi32(f0);
            const __m256i i1 = _mm256_cvtps_epi32(f1);
            const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(q + c), _mm_packs_epi16(p0, p1));
        }
        for (; c < K; ++c) {
            int v = static_cast<int>(std::lrintf(x[c] * inv));
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            q[c] = static_cast<int8_t>(v);
        }
        return sc;
#elif defined(__aarch64__)
        float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
        int c = 0;
        for (; c + 7 < K; c += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + c)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + c + 4)));
        }
        amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        for (; c < K; ++c) {
            const float av = std::fabs(x[c]);
            if (av > amax) amax = av;
        }
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const float32x4_t vinv = vdupq_n_f32(inv);
        const float32x4_t vlo = vdupq_n_f32(-127.0f);
        const float32x4_t vhi = vdupq_n_f32(127.0f);
        c = 0;
        for (; c + 15 < K; c += 16) {
            const int32x4_t i0 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(x + c +  0), vinv))));
            const int32x4_t i1 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(x + c +  4), vinv))));
            const int32x4_t i2 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(x + c +  8), vinv))));
            const int32x4_t i3 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(x + c + 12), vinv))));
            const int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            const int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(q + c, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        }
        for (; c < K; ++c) {
            int v = static_cast<int>(std::lrintf(x[c] * inv));
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            q[c] = static_cast<int8_t>(v);
        }
        return sc;
#else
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
#endif
    }

    static inline float quantize_row_i8_with_amax(const float * x, int K, float amax, int8_t * q) {
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
#if defined(__AVX2__)
        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256 vlo = _mm256_set1_ps(-127.0f);
        const __m256 vhi = _mm256_set1_ps(127.0f);
        int c = 0;
        for (; c + 15 < K; c += 16) {
            const __m256 f0 = _mm256_min_ps(vhi, _mm256_max_ps(vlo, _mm256_mul_ps(_mm256_loadu_ps(x + c),     vinv)));
            const __m256 f1 = _mm256_min_ps(vhi, _mm256_max_ps(vlo, _mm256_mul_ps(_mm256_loadu_ps(x + c + 8), vinv)));
            const __m256i i0 = _mm256_cvtps_epi32(f0);
            const __m256i i1 = _mm256_cvtps_epi32(f1);
            const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(q + c), _mm_packs_epi16(p0, p1));
        }
        for (; c < K; ++c) {
            int v = static_cast<int>(std::lrintf(x[c] * inv));
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            q[c] = static_cast<int8_t>(v);
        }
        return sc;
#elif defined(__aarch64__)
        const float32x4_t vinv = vdupq_n_f32(inv);
        const float32x4_t vlo = vdupq_n_f32(-127.0f);
        const float32x4_t vhi = vdupq_n_f32(127.0f);
        int c = 0;
        for (; c + 15 < K; c += 16) {
            const int32x4_t i0 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(x + c +  0), vinv))));
            const int32x4_t i1 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(x + c +  4), vinv))));
            const int32x4_t i2 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(x + c +  8), vinv))));
            const int32x4_t i3 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(x + c + 12), vinv))));
            const int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            const int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(q + c, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        }
        for (; c < K; ++c) {
            int v = static_cast<int>(std::lrintf(x[c] * inv));
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            q[c] = static_cast<int8_t>(v);
        }
        return sc;
#else
        for (int c = 0; c < K; ++c) {
            int v = static_cast<int>(std::lrintf(x[c] * inv));
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            q[c] = static_cast<int8_t>(v);
        }
        return sc;
#endif
    }

    static inline int32_t dot_i8_i8_exact(const int8_t * w, const int8_t * x, int K) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
        int c = 0;
        for (; c + 31 < K; c += 32) {
            acc0 = vdotq_s32(acc0, vld1q_s8(w + c),      vld1q_s8(x + c));
            acc1 = vdotq_s32(acc1, vld1q_s8(w + c + 16), vld1q_s8(x + c + 16));
        }
        for (; c + 15 < K; c += 16) acc0 = vdotq_s32(acc0, vld1q_s8(w + c), vld1q_s8(x + c));
        int32_t s = vaddvq_s32(vaddq_s32(acc0, acc1));
        for (; c < K; ++c) s += static_cast<int32_t>(w[c]) * static_cast<int32_t>(x[c]);
        return s;
#elif defined(__AVX2__)
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        int c = 0;
        for (; c + 31 < K; c += 32) {
            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + c)));
            const __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(x + c)));
            const __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + c + 16)));
            const __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(x + c + 16)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w1, x1));
        }
        for (; c + 15 < K; c += 16) {
            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + c)));
            const __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(x + c)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));
        }
        const __m256i sum = _mm256_add_epi32(acc0, acc1);
        const __m128i hi = _mm256_extracti128_si256(sum, 1);
        const __m128i lo = _mm256_castsi256_si128(sum);
        __m128i s4 = _mm_add_epi32(lo, hi);
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
        int32_t s = _mm_cvtsi128_si32(s4);
        for (; c < K; ++c) s += static_cast<int32_t>(w[c]) * static_cast<int32_t>(x[c]);
        return s;
#else
        int32_t s = 0;
        for (int c = 0; c < K; ++c) s += static_cast<int32_t>(w[c]) * static_cast<int32_t>(x[c]);
        return s;
#endif
    }

    static inline void dot_i8_i8_4rows_exact(const int8_t * w_base, const int8_t * x, int K, int32_t out[4]) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const int8_t * w0 = w_base + static_cast<size_t>(0) * K;
        const int8_t * w1 = w_base + static_cast<size_t>(1) * K;
        const int8_t * w2 = w_base + static_cast<size_t>(2) * K;
        const int8_t * w3 = w_base + static_cast<size_t>(3) * K;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
        int c = 0;
        for (; c + 31 < K; c += 32) {
            const int8x16_t x0 = vld1q_s8(x + c);
            const int8x16_t x1 = vld1q_s8(x + c + 16);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c), x0); b0 = vdotq_s32(b0, vld1q_s8(w0 + c + 16), x1);
            a1 = vdotq_s32(a1, vld1q_s8(w1 + c), x0); b1 = vdotq_s32(b1, vld1q_s8(w1 + c + 16), x1);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + c), x0); b2 = vdotq_s32(b2, vld1q_s8(w2 + c + 16), x1);
            a3 = vdotq_s32(a3, vld1q_s8(w3 + c), x0); b3 = vdotq_s32(b3, vld1q_s8(w3 + c + 16), x1);
        }
        for (; c + 15 < K; c += 16) {
            const int8x16_t x0 = vld1q_s8(x + c);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c), x0);
            a1 = vdotq_s32(a1, vld1q_s8(w1 + c), x0);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + c), x0);
            a3 = vdotq_s32(a3, vld1q_s8(w3 + c), x0);
        }
        a0 = vaddq_s32(a0, b0); a1 = vaddq_s32(a1, b1);
        a2 = vaddq_s32(a2, b2); a3 = vaddq_s32(a3, b3);
        vst1q_s32(out, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
        for (; c < K; ++c) {
            const int32_t xv = static_cast<int32_t>(x[c]);
            out[0] += static_cast<int32_t>(w0[c]) * xv;
            out[1] += static_cast<int32_t>(w1[c]) * xv;
            out[2] += static_cast<int32_t>(w2[c]) * xv;
            out[3] += static_cast<int32_t>(w3[c]) * xv;
        }
#else
        for (int r = 0; r < 4; ++r) {
            out[r] = dot_i8_i8_exact(w_base + static_cast<size_t>(r) * K, x, K);
        }
#endif
    }

private:

    void matvec_exact(const float * x, float * y, ThreadPool * pool) const {
        if (!exact_i8.empty()) {
            alignas(64) int8_t xq[16384];
            const float xsc = quantize_row_i8(x, K, xq);
            auto work = [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const int8_t * w = exact_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                    const int32_t s = dot_i8_i8_exact(w, xq, K);
                    y[r] = static_cast<float>(s) * (exact_i8_scale[static_cast<size_t>(r)] * xsc);
                }
            };
            if (pool && pool->n_threads() > 1 && N >= 16 && static_cast<int64_t>(N) * K >= 16384) {
                pool->parallel_steal(N, std::max(1, N / (pool->n_threads() * 4)), work);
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
            if (pool && pool->n_threads() > 1 && B >= 2 && K >= 4096) {
                pool->parallel_steal(B, 1, [&](int b0, int b1) {
                    for (int b = b0; b < b1; ++b) {
                        xsc_all[static_cast<size_t>(b)] = quantize_row_i8(xs[b], K, xq_all.data() + static_cast<size_t>(b) * static_cast<size_t>(K));
                    }
                });
            } else {
                for (int b = 0; b < B; ++b) {
                    xsc_all[static_cast<size_t>(b)] = quantize_row_i8(xs[b], K, xq_all.data() + static_cast<size_t>(b) * static_cast<size_t>(K));
                }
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
#elif defined(__AVX2__)
                        __m256i acc[8];
                        for (int b = 0; b < nb; ++b) acc[b] = _mm256_setzero_si256();
                        int c = 0;
                        for (; c + 15 < K; c += 16) {
                            const __m256i vw = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + c)));
                            for (int b = 0; b < nb; ++b) {
                                const __m256i vx = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(xp[b] + c)));
                                acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(vw, vx));
                            }
                        }
                        for (int b = 0; b < nb; ++b) {
                            const __m128i hi = _mm256_extracti128_si256(acc[b], 1);
                            const __m128i lo = _mm256_castsi256_si128(acc[b]);
                            __m128i s4 = _mm_add_epi32(lo, hi);
                            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
                            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
                            int32_t s = _mm_cvtsi128_si32(s4);
                            for (int r2 = c; r2 < K; ++r2) s += static_cast<int32_t>(w[r2]) * static_cast<int32_t>(xp[b][r2]);
                            ys[b0 + b][r] = static_cast<float>(s) * (wsc * xsc[b]);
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
            if (pool && pool->n_threads() > 1 && N >= 4 && static_cast<int64_t>(N) * K * B >= 16384) {
                const int grain = (N >= 32) ? std::max(8, N / (pool->n_threads() * 4)) : 1;
                pool->parallel_steal(N, grain, work);
            } else {
                work(0, N);
            }
            return;
        }
        auto work = [&](int r0, int r1) {
            if (B >= 2 && B <= 8) {
                for (int r = r0; r < r1; ++r) {
                    const float * w = exact_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
#if defined(__aarch64__)
                    float32x4_t acc[8];
                    for (int b = 0; b < B; ++b) acc[b] = vdupq_n_f32(0.0f);
                    int c = 0;
                    for (; c + 3 < K; c += 4) {
                        const float32x4_t vw = vld1q_f32(w + c);
                        for (int b = 0; b < B; ++b) {
                            acc[b] = vfmaq_f32(acc[b], vw, vld1q_f32(xs[b] + c));
                        }
                    }
                    for (int b = 0; b < B; ++b) {
                        float s = vaddvq_f32(acc[b]);
                        for (int j = c; j < K; ++j) s += w[j] * xs[b][j];
                        ys[b][r] = s;
                    }
#else
                    for (int b = 0; b < B; ++b) ys[b][r] = dot_f32_1r(K, w, xs[b]);
#endif
                }
            } else {
                for (int r = r0; r < r1; ++r) {
                    const float * w = exact_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                    for (int b = 0; b < B; ++b) {
                        ys[b][r] = dot_f32_1r(K, w, xs[b]);
                    }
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

// Zero-copy mmap / zero-page-fault pread table view for embed_tokens & PLE n-gram shards (0 MB heap copy!).
struct TarkhTableShard {
    qc::tarkh::StorageKind kind = qc::tarkh::StorageKind::Unknown;
    int rows = 0;
    int dim = 0;
    qc::tarkh::Int8RowView i8{};
    qc::tarkh::Q4RowView q4{};
    qc::tarkh::Q1RowView q1{};
    qc::tarkh::PackedRowView pr{};
    qc::tarkh::TarkhVqMatrixView tvq{};
    qc::tarkh::HbcqMatrixView hbcq{};
    qc::tarkh::ExactDtype exact_dt = qc::tarkh::ExactDtype::Unknown;
    const uint8_t * exact_data = nullptr;
    size_t exact_row_bytes = 0;
    const uint8_t * raw_ptr = nullptr;
    size_t raw_bytes = 0;
    const uint8_t * scale_ptr = nullptr;
    size_t scale_bytes = 0;
    int file_fd = -1;
    uint64_t data_file_off = 0;
    uint64_t scale_file_off = 0;
    bool use_pread = false;

    bool valid() const { return kind != qc::tarkh::StorageKind::Unknown && rows > 0 && dim > 0; }

    void reset() { *this = TarkhTableShard{}; }

    const char * kind_label() const {
        if (kind == qc::tarkh::StorageKind::TarkhVQ)  return qc::tarkh::tvq_code_spec(tvq.code).name;
        if (kind == qc::tarkh::StorageKind::TarkhBCQ) return qc::tarkh::hbcq_code_name(hbcq.code);
        if (kind == qc::tarkh::StorageKind::Q4Row)   return q4.scale ? "q4row" : "q4_0";
        if (kind == qc::tarkh::StorageKind::Q1Row)   return q1.scale ? "q1row" : "q1_0";
        if (kind == qc::tarkh::StorageKind::Int8Row) return "int8row";
        if (kind == qc::tarkh::StorageKind::PackedRow) return "packedrow";
        if (kind == qc::tarkh::StorageKind::Exact)   return "exact";
        return "unknown";
    }

    void bind(const qc::tarkh::TarkhFile & file, const std::string & name, bool enable_pread = false) {
        const qc::tarkh::TensorRecord & rec = file.tensor(name);
        if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0) {
            throw std::runtime_error("Qwen4 TARKH: expected 2D table for '" + name + "'");
        }
        reset();
        kind = rec.kind;
        rows = static_cast<int>(rec.shape[0]);
        dim  = static_cast<int>(rec.shape[1]);
        file_fd = file.fd();
        const uint8_t * fbase = file.file_bytes();
        auto ptr_to_off = [&](const void * p) -> uint64_t {
            if (!p || !fbase) return 0;
            const auto bp = reinterpret_cast<uintptr_t>(p);
            const auto bf = reinterpret_cast<uintptr_t>(fbase);
            return (bp >= bf) ? static_cast<uint64_t>(bp - bf) : 0;
        };

        if (kind == qc::tarkh::StorageKind::Int8Row) {
            i8 = rec.as_int8row();
            raw_ptr = i8.u8;
            raw_bytes = static_cast<size_t>(rows) * static_cast<size_t>(dim);
            scale_ptr = reinterpret_cast<const uint8_t *>(i8.scale);
            scale_bytes = static_cast<size_t>(rows) * 2u;
        } else if (kind == qc::tarkh::StorageKind::Q4Row) {
            q4 = rec.as_q4row();
            raw_ptr = q4.data;
            raw_bytes = static_cast<size_t>(rows) * static_cast<size_t>(q4.row_bytes);
            if (q4.scale) {
                scale_ptr = reinterpret_cast<const uint8_t *>(q4.scale);
                scale_bytes = static_cast<size_t>(rows) * 2u;
            }
        } else if (kind == qc::tarkh::StorageKind::Q1Row) {
            q1 = rec.as_q1row();
            raw_ptr = q1.data;
            raw_bytes = static_cast<size_t>(rows) * static_cast<size_t>(q1.row_bytes);
            if (q1.scale) {
                scale_ptr = reinterpret_cast<const uint8_t *>(q1.scale);
                scale_bytes = static_cast<size_t>(rows) * 2u;
            }
        } else if (kind == qc::tarkh::StorageKind::PackedRow) {
            pr = rec.as_packedrow();
            raw_ptr = reinterpret_cast<const uint8_t *>(pr.streams);
            raw_bytes = static_cast<size_t>(rows) * static_cast<size_t>(pr.row_stride_words) * 4u;
            scale_ptr = reinterpret_cast<const uint8_t *>(pr.scale);
            scale_bytes = static_cast<size_t>(rows) * 2u;
        } else if (kind == qc::tarkh::StorageKind::TarkhVQ && rec.rot_out <= 1) {
            tvq = rec.as_tvq();
            raw_ptr = tvq.packed;
            raw_bytes = static_cast<size_t>(rows / 4) * qc::tarkh::tvq_strip_bytes(tvq.code, dim);
            scale_ptr = reinterpret_cast<const uint8_t *>(tvq.s_row);
            scale_bytes = static_cast<size_t>(rows) * 2u;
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
            throw std::runtime_error("Qwen4 TARKH: unsupported table storage kind for '" + name + "'");
        }
        data_file_off = ptr_to_off(raw_ptr);
        scale_file_off = ptr_to_off(scale_ptr);
        use_pread = enable_pread && (file_fd >= 0) && (data_file_off > 0);
#if !defined(__APPLE__)
        if (use_pread) {
            // Prevent Linux 128 KB page-cache readahead from flooding Android RAM with ~1 GiB of random PLE pages!
            ::posix_fadvise(file_fd, 0, 0, POSIX_FADV_RANDOM);
        }
#endif
    }

    void madvise_random(size_t min_bytes = 64ULL << 20) const {
        const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        if (ps == 0) return;
        auto adv = [&](const uint8_t * ptr, size_t nbytes) {
            if (!ptr || nbytes < min_bytes) return;
            const uintptr_t a0 = reinterpret_cast<uintptr_t>(ptr) & ~(ps - 1);
            const uintptr_t a1 = (reinterpret_cast<uintptr_t>(ptr) + nbytes) & ~(ps - 1);
            if (a1 > a0) {
                ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_RANDOM);
            }
        };
        adv(raw_ptr, raw_bytes);
        if (scale_ptr && scale_bytes > 0) adv(scale_ptr, scale_bytes);
    }

    void decode_row(int row, float * dst) const {
        if (row < 0 || row >= rows) {
            std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(float));
            return;
        }
        if (use_pread) {
            if (kind == qc::tarkh::StorageKind::Q4Row && q4.row_bytes <= 512) {
                uint8_t buf[512];
                const off_t off = static_cast<off_t>(data_file_off + static_cast<uint64_t>(row) * static_cast<uint64_t>(q4.row_bytes));
                if (::pread(file_fd, buf, static_cast<size_t>(q4.row_bytes), off) == static_cast<ssize_t>(q4.row_bytes)) {
                    if (q4.scale) {
                        uint16_t sc_h = 0;
                        const off_t soff = static_cast<off_t>(scale_file_off + static_cast<uint64_t>(row) * 2u);
                        if (::pread(file_fd, &sc_h, 2, soff) == 2) {
                            qc::tarkh::decode_q4row_raw_f32(buf, dim, &sc_h, dst);
                            return;
                        }
                    } else {
                        qc::tarkh::decode_q4row_raw_f32(buf, dim, nullptr, dst);
                        return;
                    }
                }
            } else if (kind == qc::tarkh::StorageKind::Q1Row && q1.row_bytes <= 512) {
                uint8_t buf[512];
                const off_t off = static_cast<off_t>(data_file_off + static_cast<uint64_t>(row) * static_cast<uint64_t>(q1.row_bytes));
                if (::pread(file_fd, buf, static_cast<size_t>(q1.row_bytes), off) == static_cast<ssize_t>(q1.row_bytes)) {
                    if (q1.scale) {
                        uint16_t sc_h = 0;
                        const off_t soff = static_cast<off_t>(scale_file_off + static_cast<uint64_t>(row) * 2u);
                        if (::pread(file_fd, &sc_h, 2, soff) == 2) {
                            qc::tarkh::decode_q1row_raw_f32(buf, dim, &sc_h, dst);
                            return;
                        }
                    } else {
                        qc::tarkh::decode_q1row_raw_f32(buf, dim, nullptr, dst);
                        return;
                    }
                }
            } else if (kind == qc::tarkh::StorageKind::Int8Row && dim <= 512) {
                uint8_t buf[512];
                uint16_t sc_h = 0;
                const off_t off = static_cast<off_t>(data_file_off + static_cast<uint64_t>(row) * static_cast<uint64_t>(dim));
                const off_t soff = static_cast<off_t>(scale_file_off + static_cast<uint64_t>(row) * 2u);
                if (::pread(file_fd, buf, static_cast<size_t>(dim), off) == static_cast<ssize_t>(dim) &&
                    ::pread(file_fd, &sc_h, 2, soff) == 2) {
                    const float sc = qc::tarkh::f16_to_f32(sc_h);
                    for (int c = 0; c < dim; ++c) dst[c] = sc * static_cast<float>(static_cast<int32_t>(buf[c]) - 128);
                    return;
                }
            } else if (kind == qc::tarkh::StorageKind::TarkhVQ && tvq.rot_in <= 1 && tvq.rot_out <= 1 && !tvq.perm_ptr) {
                if (tvq.is_4d()) {
                    const size_t rb = qc::tarkh::tvq_row_bytes(tvq.code, dim);
                    if (rb <= 1024u) {
                        uint8_t rbuf[1024];
                        uint16_t sc_h = 0;
                        const off_t off = static_cast<off_t>(data_file_off + static_cast<uint64_t>(row) * static_cast<uint64_t>(rb));
                        const off_t soff = static_cast<off_t>(scale_file_off + static_cast<uint64_t>(row) * 2u);
                        if (::pread(file_fd, rbuf, rb, off) == static_cast<ssize_t>(rb) &&
                            ::pread(file_fd, &sc_h, 2, soff) == 2) {
                            qc::tarkh::TarkhVqMatrixView lv = tvq;
                            lv.N = 1;
                            lv.packed = rbuf;
                            lv.s_row = &sc_h;
                            qc::tarkh::decode_tvq_row_rotated_f32(lv, 0, dst);
                            return;
                        }
                    }
                } else {
                    const size_t sb = qc::tarkh::tvq_strip_bytes(tvq.code, dim);
                    if (sb <= 1024u) {
                        uint8_t sbuf[1024];
                        uint16_t sc_h = 0;
                        const uint64_t s = static_cast<uint64_t>(row >> 2);
                        const int lr = row & 3;
                        const off_t off = static_cast<off_t>(data_file_off + s * static_cast<uint64_t>(sb));
                        const off_t soff = static_cast<off_t>(scale_file_off + static_cast<uint64_t>(row) * 2u);
                        if (::pread(file_fd, sbuf, sb, off) == static_cast<ssize_t>(sb) &&
                            ::pread(file_fd, &sc_h, 2, soff) == 2) {
                            uint16_t sc4[4] = { sc_h, sc_h, sc_h, sc_h };
                            qc::tarkh::TarkhVqMatrixView lv = tvq;
                            lv.N = 4;
                            lv.packed = sbuf;
                            lv.s_row = sc4;
                            qc::tarkh::decode_tvq_row_rotated_f32(lv, lr, dst);
                            return;
                        }
                    }
                }
            }
        }
        if (kind == qc::tarkh::StorageKind::Int8Row) {
            qc::tarkh::decode_int8row_f32(i8, row, dst);
        } else if (kind == qc::tarkh::StorageKind::Q4Row) {
            qc::tarkh::decode_q4row_f32(q4, row, dst);
        } else if (kind == qc::tarkh::StorageKind::Q1Row) {
            qc::tarkh::decode_q1row_f32(q1, row, dst);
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

// Exact integer reader for 45-bit int64 PLE hash multipliers / offsets / vocab sizes (no float32 rounding!).
inline std::vector<uint64_t> read_exact_u64(const qc::tarkh::TarkhFile & file, const std::string & name) {
    const qc::tarkh::TensorRecord & rec = file.tensor(name);
    if (rec.kind != qc::tarkh::StorageKind::Exact) {
        throw std::runtime_error("Qwen4 TARKH: expected exact integer tensor for '" + name + "'");
    }
    const size_t n = rec.numel();
    std::vector<uint64_t> out(n);
    switch (rec.dtype) {
        case qc::tarkh::ExactDtype::I64:
            for (size_t i = 0; i < n; ++i) { int64_t v = 0; std::memcpy(&v, rec.exact_data + 8 * i, 8); out[i] = static_cast<uint64_t>(v); }
            return out;
        case qc::tarkh::ExactDtype::U64:
            for (size_t i = 0; i < n; ++i) { uint64_t v = 0; std::memcpy(&v, rec.exact_data + 8 * i, 8); out[i] = v; }
            return out;
        case qc::tarkh::ExactDtype::I32:
            for (size_t i = 0; i < n; ++i) { int32_t v = 0; std::memcpy(&v, rec.exact_data + 4 * i, 4); out[i] = static_cast<uint64_t>(static_cast<int64_t>(v)); }
            return out;
        case qc::tarkh::ExactDtype::U32:
            for (size_t i = 0; i < n; ++i) { uint32_t v = 0; std::memcpy(&v, rec.exact_data + 4 * i, 4); out[i] = static_cast<uint64_t>(v); }
            return out;
        default:
            throw std::runtime_error("Qwen4 TARKH: expected I64/U64/I32/U32 dtype for '" + name + "'");
    }
}

inline std::string read_text_file(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Qwen4 TARKH: failed to read file: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

inline std::string dir_of_path(const std::string & path) {
    struct stat st{};
    if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return path;
    size_t pos = path.find_last_of('/');
    return (pos == std::string::npos) ? std::string(".") : path.substr(0, pos);
}

inline bool file_exists(const std::string & path) {
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline void load_hf_tokenizer_json_str(std::string_view text, BpeTokenizer & tok,
                                       const std::string & pre_type = "qwen4") {
    const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(text).parse();
    const qc::tarkh::JsonValue * jmodel = root.find("model");
    if (!jmodel || !jmodel->is_object()) {
        throw std::runtime_error("Qwen4 TARKH tokenizer.json: missing model");
    }
    const qc::tarkh::JsonValue * jvocab = jmodel->find("vocab");
    if (!jvocab || !jvocab->is_object()) {
        throw std::runtime_error("Qwen4 TARKH tokenizer.json: missing model.vocab");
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
    if (max_id < 0) throw std::runtime_error("Qwen4 TARKH tokenizer.json: empty vocab");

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
                                   const std::string & pre_type = "qwen4") {
    load_hf_tokenizer_json_str(read_text_file(tok_path), tok, pre_type);
}

inline void load_tiktoken_model_str(std::string_view text,
                                    std::string_view cfg_txt,
                                    BpeTokenizer & tok,
                                    const std::string & pre_type = "qwen4") {
    // Build exact GPT-2 byte->UTF-8 unicode mapping matching BpeTokenizer::init_byte_tables()
    std::string byte_to_u8[256];
    auto cp_to_utf8 = [](uint32_t cp) -> std::string {
        std::string s;
        if (cp < 0x80u) s.push_back(static_cast<char>(cp));
        else if (cp < 0x800u) {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return s;
    };
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        byte_to_u8[b] = cp_to_utf8(direct[b] ? static_cast<uint32_t>(b) : extra++);
    }

    int8_t b64_lut[256];
    std::memset(b64_lut, -1, sizeof(b64_lut));
    for (int i = 0; i < 26; ++i) b64_lut['A' + i] = static_cast<int8_t>(i);
    for (int i = 0; i < 26; ++i) b64_lut['a' + i] = static_cast<int8_t>(26 + i);
    for (int i = 0; i < 10; ++i) b64_lut['0' + i] = static_cast<int8_t>(52 + i);
    b64_lut[static_cast<uint8_t>('+')] = 62;
    b64_lut[static_cast<uint8_t>('/')] = 63;

    auto b64_decode = [&](const char * p, size_t n) -> std::string {
        std::string out;
        out.reserve((n * 3) / 4 + 2);
        uint32_t val = 0;
        int bits = -8;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t c = static_cast<uint8_t>(p[i]);
            if (c == '=') break;
            const int8_t d = b64_lut[c];
            if (d < 0) continue;
            val = (val << 6) | static_cast<uint32_t>(d);
            bits += 6;
            if (bits >= 0) {
                out.push_back(static_cast<char>((val >> bits) & 0xFFu));
                bits -= 8;
            }
        }
        return out;
    };

    std::vector<std::string> tokens;
    tokens.reserve(250000);
    size_t pos = 0;
    const size_t N = text.size();
    while (pos < N) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string_view::npos) eol = N;
        size_t end = eol;
        while (end > pos && (text[end - 1] == '\r' || text[end - 1] == ' ' || text[end - 1] == '\t')) --end;
        if (end > pos) {
            size_t sp = text.find(' ', pos);
            if (sp != std::string_view::npos && sp < end) {
                const int rank = std::atoi(std::string(text.substr(sp + 1, end - (sp + 1))).c_str());
                if (rank >= 0) {
                    if (static_cast<size_t>(rank) >= tokens.size()) tokens.resize(static_cast<size_t>(rank) + 1);
                    const std::string raw = b64_decode(text.data() + pos, sp - pos);
                    std::string u8;
                    u8.reserve(raw.size() * 2);
                    for (unsigned char ch : raw) u8 += byte_to_u8[ch];
                    tokens[static_cast<size_t>(rank)] = std::move(u8);
                }
            }
        }
        pos = (eol < N) ? (eol + 1) : N;
    }

    std::vector<int32_t> special_ids;
    if (!cfg_txt.empty()) {
        const qc::tarkh::JsonValue root = qc::tarkh::JsonParser(cfg_txt).parse();
        const qc::tarkh::JsonValue * jadded = root.find("added_tokens_decoder");
        if (jadded && jadded->is_object()) {
            for (const auto & kv : jadded->obj) {
                const int id = std::atoi(kv.first.c_str());
                const qc::tarkh::JsonValue * jcnt = kv.second.find("content");
                if (id >= 0 && jcnt && jcnt->is_string()) {
                    if (static_cast<size_t>(id) >= tokens.size()) tokens.resize(static_cast<size_t>(id) + 1);
                    tokens[static_cast<size_t>(id)] = jcnt->sval;
                    special_ids.push_back(static_cast<int32_t>(id));
                }
            }
        }
    }
    tok.load_from_memory(tokens, /*merges=*/{}, pre_type, special_ids);
}

inline void load_tiktoken_model(const std::string & tiktoken_path,
                                const std::string & tok_cfg_path,
                                BpeTokenizer & tok,
                                const std::string & pre_type = "qwen4") {
    const std::string text = read_text_file(tiktoken_path);
    const std::string cfg_txt = file_exists(tok_cfg_path) ? read_text_file(tok_cfg_path) : std::string{};
    load_tiktoken_model_str(text, cfg_txt, tok, pre_type);
}

} // namespace qwen4_tarkh_detail

struct Qwen4ExpConfig {
    int n_layer = 40;
    int n_embd = 2048;
    int n_head = 16;
    int n_head_kv = 2;
    int n_head_dim = 256;
    int n_rot = 64;
    int n_ff_exp = 512;
    int n_ff_shexp = 512;
    int n_expert = 128;
    int n_expert_used = 8;
    int n_expert_used_train = 8; // original training top-K before any --k override (used by Eq. 4 token_alpha)
    int hc_count = 4;
    int hc_lr = 256;
    int ssm_d_state = 128;
    int ssm_n_group = 16;
    int ssm_dt_rank = 32;
    int ssm_conv_k = 4;
    int n_vocab = 248320;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    int mrope_sections[4] = {11, 11, 10, 0};

    // PLE n-gram hash table (TENSOR_READ_LAZY via direct pread -> 0 MB RAM!)
    bool has_ple = false;
    int ple_layer = -1;
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_n_heads = 16;
    int ple_head_dim = 128;
    int ple_conv_k = 4;
    int32_t ple_eos_token_id = 248044;
    int32_t ple_image_token_id = 248056;
    std::vector<uint64_t> ple_mults;
    std::vector<uint64_t> ple_offsets;
    std::vector<uint64_t> ple_vsizes;

    std::vector<bool> is_recr; // true = Gated DeltaNet linear attention, false = full attention

    // Wave 10: Optional Block-128 Randomized Hadamard (`FWHT`) MoE expert rotation (0 extra RAM, <0.04 ms/tok!)
    uint32_t hadamard_moe_seed = 0;
    uint32_t hadamard_moe_mask = 0; // bit 0: gate+up input (H), bit 1: down input (MI)
    bool q2_sym = false;            // Wave 12: Symmetric Q2_0 {-3,-1,+1,+3} (+1.05 dB SQNR / -21.6% MSE, 0 extra bytes!)
    bool q2_vq16 = false;           // v1.4: Antipodal 16-centroid 2D-VQ16 T-MAC codebook (+0.72..+1.07 dB SQNR!)
    bool q2_vq256 = false;          // v7.0: Antipodal 256-centroid 4D-VQ256 (+2.21 dB SQNR / -40% MSE vs SymQ2, 1 KB L1D LUT!)
    bool gemq_mixed = false;        // v1.4: Per-expert GEMQ mixed-bit (unrotated Q4_0/Q4_K hot + Had2DVQ16 cold)

    // Native TARKH qwen4_exp / qwen4_moe metadata (defaults match Qwen4-35B-A3B; 0 overhead in GGUF mode)
    bool norm_topk_prob = true;
    int indexer_n_heads = 4;
    int indexer_head_dim = 128;
    int indexer_kv_heads = 1;
    int indexer_compress_ratio = 4;
    int indexer_budget = 2048;
};

struct Qwen4Layer {
    bool is_recr = true;
    bool is_ple = false;

    // Hyper-connections (attn & ffn)
    const TensorInfo * hc_attn_norm = nullptr;
    const TensorInfo * hc_attn_up = nullptr;
    const TensorInfo * hc_attn_down_inject = nullptr;
    const TensorInfo * hc_attn_down = nullptr;
    const TensorInfo * hc_attn_inject = nullptr;

    const TensorInfo * hc_ffn_norm = nullptr;
    const TensorInfo * hc_ffn_up = nullptr;
    const TensorInfo * hc_ffn_down_inject = nullptr;
    const TensorInfo * hc_ffn_down = nullptr;
    const TensorInfo * hc_ffn_inject = nullptr;

    // Gated DeltaNet (linear attention)
    const TensorInfo * wqkv_z = nullptr;
    const TensorInfo * ssm_conv1d = nullptr;
    const TensorInfo * ssm_dt = nullptr;
    const TensorInfo * ssm_a = nullptr;
    const TensorInfo * ssm_beta_alpha = nullptr;
    const TensorInfo * ssm_norm = nullptr;
    const TensorInfo * ssm_out = nullptr;

    // Full Attention (QSA / GQA with interleaved Q+Gate)
    const TensorInfo * wq = nullptr;
    const TensorInfo * wk = nullptr;
    const TensorInfo * wv = nullptr;
    const TensorInfo * wo = nullptr;
    const TensorInfo * q_norm = nullptr;
    const TensorInfo * k_norm = nullptr;
    // Built-in pretrained QSA Sparse Indexer (40 F32 tensors on the 10 full-attn layers: H_I=4, d_I=128, H_kv=1!)
    const TensorInfo * idx_q_proj = nullptr;
    const TensorInfo * idx_k_proj = nullptr;
    const TensorInfo * idx_q_norm = nullptr;
    const TensorInfo * idx_k_norm = nullptr;

    // PLE projections (layer 1 only)
    const TensorInfo * ple_key = nullptr;
    const TensorInfo * ple_value = nullptr;
    const TensorInfo * ple_norm_key = nullptr;
    const TensorInfo * ple_norm_query = nullptr;
    const TensorInfo * ple_norm_conv = nullptr;
    const TensorInfo * ple_conv1d = nullptr;

    // MoE + Shared Expert
    const TensorInfo * ffn_gate_inp = nullptr;
    const TensorInfo * ffn_gate_exps = nullptr;
    const TensorInfo * ffn_up_exps = nullptr;
    const TensorInfo * ffn_down_exps = nullptr;
    // v1.4 Per-Expert GEMQ mixed-bit (optional unrotated Q4_0/Q4_K hot experts + I16[E] map!)
    const TensorInfo * ffn_gate_exps_q4 = nullptr;
    const TensorInfo * ffn_up_exps_q4 = nullptr;
    const TensorInfo * ffn_down_exps_q4 = nullptr;
    const int16_t * exp_gemq_map = nullptr; // >= 0: idx in _q4 tensor; < 0: ~m = idx in Q2_0 tensor!
    bool is_gemq_layer() const {
        return exp_gemq_map && ffn_gate_exps_q4 && ffn_up_exps_q4 && ffn_down_exps_q4;
    }
    const TensorInfo * ffn_gate_inp_shexp = nullptr;
    const TensorInfo * ffn_gate_shexp = nullptr;
    const TensorInfo * ffn_up_shexp = nullptr;
    const TensorInfo * ffn_down_shexp = nullptr;

    // Wave 10: Precomputed deterministic +/-1 signs for Block-128 Randomized Hadamard MoE (empty when disabled)
    std::vector<float> had_in_signs;  // [H] when hadamard_moe_mask & 1
    std::vector<float> had_mid_signs; // [MI] when hadamard_moe_mask & 2

    // Tarkh v7.0: Optional ~14-43 MiB Q8_0/F16 Rank-16/32 Dense Compensation LoRAs (0 overhead when absent!)
    DenseLoraPair lora_wqkv_z;
    DenseLoraPair lora_ssm_qkv;
    DenseLoraPair lora_ssm_z;
    DenseLoraPair lora_ssm_out;
    DenseLoraPair lora_wq;
    DenseLoraPair lora_wk;
    DenseLoraPair lora_wv;
    DenseLoraPair lora_wo;
    DenseLoraPair lora_sh_gate;
    DenseLoraPair lora_sh_up;
    DenseLoraPair lora_sh_down;
    DenseLoraPair lora_dense_gate;
    DenseLoraPair lora_dense_up;
    DenseLoraPair lora_dense_down;

    // Native TARKH mode weights (zero-copy mmap views; empty/unused in GGUF mode!)
    std::vector<float> f_hc_attn_norm; // pre-shifted 1.0f + w
    std::vector<float> f_hc_ffn_norm;  // pre-shifted 1.0f + w
    qwen4_tarkh_detail::TarkhLinear f_hc_attn_down, f_hc_attn_up, f_hc_attn_inject;
    qwen4_tarkh_detail::TarkhLinear f_hc_ffn_down,  f_hc_ffn_up,  f_hc_ffn_inject;

    // TARKH Gated DeltaNet
    qwen4_tarkh_detail::TarkhLinear f_in_proj_qkv, f_in_proj_z, f_in_proj_b, f_in_proj_a, f_ssm_out;
    std::vector<float> f_ssm_conv1d; // [c_dim * conv_k]
    std::vector<float> f_ssm_a;      // [nv] = -exp(A_log)
    std::vector<float> f_ssm_dt;     // [nv] = dt_bias
    std::vector<float> f_ssm_norm;   // [dv] = direct w (NOT 1 + w!)

    // TARKH Full / QSA Attention
    qwen4_tarkh_detail::TarkhLinear f_wq, f_wk, f_wv, f_wo;
    std::vector<float> f_q_norm, f_k_norm;           // pre-shifted 1.0f + w
    qwen4_tarkh_detail::TarkhLinear f_idx_qk_proj;     // optional [(idx_nh + idx_nkv)*idx_dh, H]
    std::vector<float> f_idx_q_norm, f_idx_k_norm;   // pre-shifted 1.0f + w
    bool f_has_indexer = false;

    // TARKH PLE
    qwen4_tarkh_detail::TarkhLinear f_ple_key, f_ple_value;
    std::vector<float> f_ple_norm_key, f_ple_norm_query, f_ple_norm_conv; // pre-shifted 1.0f + w
    std::vector<float> f_ple_conv1d; // [HC * H * ple_conv_k]

    // TARKH MoE + Shared Expert (+ optional dense MLP fallback)
    bool f_has_moe = true;
    bool f_has_shexp = false;
    qwen4_tarkh_detail::TarkhLinear f_router;
    std::vector<qwen4_tarkh_detail::TarkhLinear> f_exp_gate_up; // [E], each [2*MI, H] split-half
    std::vector<qwen4_tarkh_detail::TarkhLinear> f_exp_gate;    // fallback if separate gate/up
    std::vector<qwen4_tarkh_detail::TarkhLinear> f_exp_up;      // fallback if separate gate/up
    std::vector<qwen4_tarkh_detail::TarkhLinear> f_exp_down;    // [E], each [H, MI]
    qwen4_tarkh_detail::TarkhLinear f_sh_gate_inp, f_sh_gate, f_sh_up, f_sh_down;
    qwen4_tarkh_detail::TarkhLinear f_dense_gate, f_dense_up, f_dense_down;

    inline const float * ssm_a_f32() const {
        return ssm_a ? reinterpret_cast<const float *>(ssm_a->data) : f_ssm_a.data();
    }
    inline const float * ssm_dt_f32() const {
        return ssm_dt ? reinterpret_cast<const float *>(ssm_dt->data) : f_ssm_dt.data();
    }
    inline const float * idx_q_norm_f32() const {
        return idx_q_norm ? reinterpret_cast<const float *>(idx_q_norm->data)
                          : (f_idx_q_norm.empty() ? nullptr : f_idx_q_norm.data());
    }
    inline const float * idx_k_norm_f32() const {
        return idx_k_norm ? reinterpret_cast<const float *>(idx_k_norm->data)
                          : (f_idx_k_norm.empty() ? nullptr : f_idx_k_norm.data());
    }
};

// ============================================================================
// Wave 11: Explicit Fixed-Budget RssAnon LRU Expert Slab Cache + Async Flash pread()
// - Pins Qwen4 96E/128E experts in RssAnon (immune to Android kswapd page-cache eviction -> kills 9 tok/s bug!)
// - Lets 0%-pruned 256E True-BF16 ML8 (10.8 GiB) stream smoothly inside 4.0-5.5 GiB RAM on 8-12 GB phones!
// ============================================================================
class Qwen4ExpertSlabCache {
public:
    struct Stats {
        uint64_t total_reqs = 0;
        uint64_t cache_hits = 0;
        uint64_t prefetch_hits = 0;
        uint64_t cold_misses = 0;
        uint64_t bytes_read = 0;
        double io_wait_ms = 0.0;
    };

    Qwen4ExpertSlabCache() = default;
    ~Qwen4ExpertSlabCache() { shutdown(); }

    void init(const GgufFile & gguf, int n_layer, int n_expert,
              const std::vector<Qwen4Layer> & layers,
              int budget_mib, int n_io_threads,
              bool enable_tmac = false, int tmac_mi = 0, int tmac_h = 0,
              VkLockedSlabPool * vk_pool = nullptr) {
        shutdown();
        fd_ = gguf.fd();
        n_layer_ = n_layer;
        n_expert_ = n_expert;
        tmac_packed_ = false;
        tmac_mi_ = tmac_mi;
        tmac_h_ = tmac_h;
        if (budget_mib <= 0 || n_layer_ <= 0 || n_expert_ <= 0 || fd_ < 0) {
            enabled_ = false;
            return;
        }
#if defined(__aarch64__)
        if (enable_tmac && tmac_mi > 0 && tmac_h > 0 &&
            (tmac_mi & 15) == 0 && (tmac_h & 15) == 0 &&
            (tmac_mi & 63) == 0 && (tmac_h & 63) == 0) {
            bool all_q2 = true;
            for (int l = 0; l < n_layer_; ++l) {
                if (!layers[l].ffn_gate_exps || layers[l].ffn_gate_exps->type != TensorType::Q2_0 ||
                    !layers[l].ffn_up_exps   || layers[l].ffn_up_exps->type   != TensorType::Q2_0 ||
                    !layers[l].ffn_down_exps || layers[l].ffn_down_exps->type != TensorType::Q2_0) {
                    all_q2 = false;
                    break;
                }
            }
            tmac_packed_ = all_q2;
        }
#if !defined(__ARM_FEATURE_MATMUL_INT8)
        // Pi 5 / ARMv8.2+DOTPROD lossless 4-row TileQ4_0_4r packing for SymQ2 experts:
        // hits 11.72 GB/s @ B=1 & 11.69 GB/s @ B=2 (vs 9.00 GB/s unpacked), 0 extra RAM, 0-ULP exact!
        const bool is_vq16 = (gguf.get_u32("quanta.q2_vq16", 0) != 0);
        if (!tmac_packed_ && !is_vq16 && tmac_mi > 0 && tmac_h > 0 &&
            (tmac_mi & 3) == 0 && (tmac_h & 3) == 0 &&
            (tmac_mi & 63) == 0 && (tmac_h & 63) == 0) {
            bool all_q2 = true;
            for (int l = 0; l < n_layer_; ++l) {
                if (!layers[l].ffn_gate_exps || layers[l].ffn_gate_exps->type != TensorType::Q2_0 ||
                    !layers[l].ffn_up_exps   || layers[l].ffn_up_exps->type   != TensorType::Q2_0 ||
                    !layers[l].ffn_down_exps || layers[l].ffn_down_exps->type != TensorType::Q2_0) {
                    all_q2 = false;
                    break;
                }
            }
            q2_packed4r_ = all_q2;
        }
#endif
#else
        (void)enable_tmac;
#endif
        layer_info_.resize(static_cast<size_t>(n_layer_));
        pools_.clear();
        auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
        auto get_or_add_pool = [&](size_t stride, size_t off_up, size_t off_down) -> int {
            for (int p = 0; p < static_cast<int>(pools_.size()); ++p) {
                if (pools_[p].stride == stride && pools_[p].off_up == off_up && pools_[p].off_down == off_down) return p;
            }
            SizePool sp;
            sp.stride = stride; sp.off_up = off_up; sp.off_down = off_down;
            pools_.push_back(sp);
            return static_cast<int>(pools_.size()) - 1;
        };

        size_t max_g = 0, max_u = 0, max_d = 0;
        size_t exact_total_bytes = 0;
        for (int l = 0; l < n_layer_; ++l) {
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
            max_g = std::max(max_g, li.gate_bytes);
            max_u = std::max(max_u, li.up_bytes);
            max_d = std::max(max_d, li.down_bytes);
            int n_base = n_expert_;
            if (ly.is_gemq_layer()) {
                li.gemq_map      = ly.exp_gemq_map;
                li.gate_q4_off   = gguf.tensor_file_offset(*ly.ffn_gate_exps_q4);
                li.up_q4_off     = gguf.tensor_file_offset(*ly.ffn_up_exps_q4);
                li.down_q4_off   = gguf.tensor_file_offset(*ly.ffn_down_exps_q4);
                li.gate_q4_bytes = ly.ffn_gate_exps_q4->slice_bytes();
                li.up_q4_bytes   = ly.ffn_up_exps_q4->slice_bytes();
                li.down_q4_bytes = ly.ffn_down_exps_q4->slice_bytes();
                li.q4_off_up     = align64(li.gate_q4_bytes);
                li.q4_off_down   = li.q4_off_up + align64(li.up_q4_bytes);
                li.q4_stride     = li.q4_off_down + align64(li.down_q4_bytes);
                const int n_q4   = static_cast<int>(ly.ffn_gate_exps_q4->ne[2]);
                n_base           = static_cast<int>(ly.ffn_gate_exps->ne[2]);
                li.q4_pool_id    = get_or_add_pool(li.q4_stride, li.q4_off_up, li.q4_off_down);
                pools_[li.q4_pool_id].is_hot_q4 = true;
                pools_[li.q4_pool_id].max_useful += n_q4;
                pools_[li.q4_pool_id].exact_bytes += static_cast<size_t>(n_q4) * li.q4_stride;
                exact_total_bytes += static_cast<size_t>(n_q4) * li.q4_stride;
                max_g = std::max(max_g, li.gate_q4_bytes);
                max_u = std::max(max_u, li.up_q4_bytes);
                max_d = std::max(max_d, li.down_q4_bytes);
            }
            li.pool_id = get_or_add_pool(li.stride, li.off_up, li.off_down);
            pools_[li.pool_id].max_useful += n_base;
            pools_[li.pool_id].exact_bytes += static_cast<size_t>(n_base) * li.stride;
            exact_total_bytes += static_cast<size_t>(n_base) * li.stride;
        }
        off_up_      = align64(max_g);
        off_down_    = off_up_ + align64(max_u);
        slot_stride_ = off_down_ + align64(max_d);

        const size_t budget_bytes = static_cast<size_t>(budget_mib) * 1024u * 1024u;
        const int max_useful = n_layer_ * n_expert_;
        // Wave 15 (P0-3): Zero-Waste Multi-Pool Exact-Stride Slab Allocator!
        // Gives Q4_0, Q2_0/2D-VQ16, and Q1_0 each their exact-size pool proportionally (+93% more cached slots on GEMQ!).
        const bool all_resident = (exact_total_bytes > 0 && budget_bytes >= exact_total_bytes);
        num_slots_ = 0;
        size_t main_bytes = 0;
        for (auto & sp : pools_) {
            int ns = 0;
            if (all_resident) {
                ns = sp.max_useful;
            } else {
                const int min_sp = std::min(sp.max_useful, std::max(32, n_expert_ / 4));
                const double frac = (exact_total_bytes > 0)
                    ? (static_cast<double>(sp.exact_bytes) / static_cast<double>(exact_total_bytes))
                    : (1.0 / static_cast<double>(std::max<size_t>(1, pools_.size())));
                const size_t sp_budget = static_cast<size_t>(frac * static_cast<double>(budget_bytes));
                ns = static_cast<int>(sp_budget / sp.stride);
                if (ns < min_sp) ns = min_sp;
                if (ns > sp.max_useful) ns = sp.max_useful;
            }
            sp.slot_start = num_slots_;
            sp.num_slots = ns;
            sp.clock_hand = 0;
            sp.slab_base_off = main_bytes;
            num_slots_ += ns;
            main_bytes += static_cast<size_t>(ns) * sp.stride;
        }
        // Live S20 FE finding: enable T-MAC 16-row LUT repacking only when base Q2_0 pool is >=80% resident!
        if (tmac_packed_) {
            const auto & base_sp = pools_[layer_info_[0].pool_id];
            if (base_sp.num_slots * 10 < base_sp.max_useful * 8) {
                tmac_packed_ = false;
            }
        }
        // Wave 15 (P0-2/P0-3): Double-buffered 2x24=48-slot Prefill Streaming Bypass Ring (divisible by 6 & 8 cores!).
        // Zero bytes when 100% RAM-resident; streams cold prefill experts without evicting ANY warm decode experts!
        bypass_slots_ = (num_slots_ < max_useful) ? kBypassSlots : 0;
        const int total_slots = num_slots_ + bypass_slots_;
        const size_t bypass_bytes = static_cast<size_t>(bypass_slots_) * slot_stride_;
        const size_t total_bytes = main_bytes + bypass_bytes;

        slab_ = nullptr;
        if (!vk_pool) {
            void * ptr = nullptr;
            if (::posix_memalign(&ptr, 64, total_bytes) != 0 || !ptr) {
                throw std::bad_alloc();
            }
            slab_ = static_cast<uint8_t *>(ptr);
        }
        slots_.reset(new SlotMeta[static_cast<size_t>(total_slots)]);
        size_t rem_bytes = total_bytes;
        for (const auto & sp : pools_) {
            for (int i = 0; i < sp.num_slots; ++i) {
                const int s = sp.slot_start + i;
                slots_[s].key = -1;
                slots_[s].ref_bit = 0;
                slots_[s].pin_count = 0;
                slots_[s].was_prefetched = false;
                slots_[s].off_up = sp.off_up;
                slots_[s].off_down = sp.off_down;
                slots_[s].base = vk_pool ? vk_pool->alloc(sp.stride, 64, rem_bytes)
                                         : (slab_ + sp.slab_base_off + static_cast<size_t>(i) * sp.stride);
                rem_bytes = (rem_bytes >= sp.stride) ? (rem_bytes - sp.stride) : 0;
                slots_[s].state.store(kSlotFree, std::memory_order_relaxed);
            }
        }
        for (int b = 0; b < bypass_slots_; ++b) {
            const int s = num_slots_ + b;
            slots_[s].key = -1;
            slots_[s].ref_bit = 0;
            slots_[s].pin_count = 0;
            slots_[s].was_prefetched = false;
            slots_[s].off_up = off_up_;
            slots_[s].off_down = off_down_;
            slots_[s].base = vk_pool ? vk_pool->alloc(slot_stride_, 64, rem_bytes)
                                     : (slab_ + main_bytes + static_cast<size_t>(b) * slot_stride_);
            rem_bytes = (rem_bytes >= slot_stride_) ? (rem_bytes - slot_stride_) : 0;
            slots_[s].state.store(kSlotFree, std::memory_order_relaxed);
        }
        key_to_slot_.assign(static_cast<size_t>(max_useful), -1);
        bypass_hand_ = 0;
        budget_mib_actual_ = static_cast<int>(total_bytes / (1024u * 1024u));
        enabled_ = true;

        const int nt = std::max(1, std::min(4, n_io_threads));
        stop_.store(false, std::memory_order_relaxed);
        io_threads_.reserve(static_cast<size_t>(nt));
        for (int i = 0; i < nt; ++i) {
            io_threads_.emplace_back(&Qwen4ExpertSlabCache::io_worker_loop, this);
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
        if (slab_) { std::free(slab_); slab_ = nullptr; }
        slots_.reset();
        key_to_slot_.clear();
        enabled_ = false;
    }

    bool enabled() const { return enabled_; }
    bool tmac_packed() const { return tmac_packed_; }
    bool q2_packed4r() const { return q2_packed4r_; }
    bool has_bypass() const { return enabled_ && bypass_slots_ >= kBypassWave * 2; }
    static constexpr int bypass_wave_size() { return kBypassWave; }
    int num_slots() const { return num_slots_; }
    int budget_mib() const { return budget_mib_actual_; }
    bool is_resident(int layer, int eid) const {
        if (!enabled_) return true;
        const int key = layer * n_expert_ + eid;
        return key >= 0 && key < static_cast<int>(key_to_slot_.size()) && key_to_slot_[key] >= 0;
    }
    const Stats & stats() const { return stats_; }
    void reset_stats() { stats_ = Stats{}; }

    const uint8_t * slot_gate(int s) const { return slots_[s].base; }
    const uint8_t * slot_up(int s)   const { return slots_[s].base + slots_[s].off_up; }
    const uint8_t * slot_down(int s) const { return slots_[s].base + slots_[s].off_down; }

    void prefetch_async_batch(int layer, const int * eids, int n) {
        if (!enabled_ || layer < 0 || layer >= n_layer_ || n <= 0) return;
        int queued = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const int base_key = layer * n_expert_;
            for (int i = 0; i < n; ++i) {
                const int eid = eids[i];
                const int key = base_key + eid;
                if (key_to_slot_[key] >= 0) {
                    slots_[key_to_slot_[key]].ref_bit = 1;
                    continue;
                }
                const int slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/true);
                if (slot < 0) break;
                io_queue_.push_back({slot, layer, eid});
                ++queued;
            }
        }
        if (queued > 0) io_cv_.notify_all();
    }

    std::pair<int, bool> acquire_pin(int layer, int eid) {
        const int key = layer * n_expert_ + eid;
        int slot = -1;
        bool need_io = false;
        bool ready_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.total_reqs += 1;
            slot = key_to_slot_[key];
            if (slot >= 0) {
                auto & sm = slots_[slot];
                sm.pin_count += 1;
                sm.ref_bit = 1;
                ready_now = (sm.state.load(std::memory_order_acquire) == kSlotReady);
                if (sm.was_prefetched) {
                    stats_.prefetch_hits += 1;
                    sm.was_prefetched = false;
                } else {
                    stats_.cache_hits += 1;
                }
            } else {
                stats_.cold_misses += 1;
                slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/false);
                if (slot < 0) throw std::runtime_error("Qwen4ExpertSlabCache: no free/unpinned slots");
                slots_[slot].pin_count += 1;
                io_queue_.push_front({slot, layer, eid});
                need_io = true;
            }
        }
        if (need_io) io_cv_.notify_one();
        return {slot, ready_now};
    }

    // Wave 15 (P0-2/P0-3): Prefill streaming acquire — hits main Clock-LRU if resident, otherwise streams through
    // the dedicated 48-slot Bypass Ring without evicting ANY warm decode experts!
    std::pair<int, bool> acquire_pin_streaming(int layer, int eid) {
        const int key = layer * n_expert_ + eid;
        int slot = -1;
        bool need_io = false;
        bool ready_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.total_reqs += 1;
            slot = key_to_slot_[key];
            if (slot >= 0) {
                auto & sm = slots_[slot];
                sm.pin_count += 1;
                sm.ref_bit = 1;
                ready_now = (sm.state.load(std::memory_order_acquire) == kSlotReady);
                stats_.cache_hits += 1;
            } else {
                stats_.cold_misses += 1;
                slot = alloc_bypass_slot_locked();
                if (slot < 0) {
                    // Fallback to main LRU if bypass ring unexpectedly full
                    slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/false);
                    if (slot < 0) throw std::runtime_error("Qwen4ExpertSlabCache: no free/unpinned streaming slots");
                }
                slots_[slot].pin_count += 1;
                io_queue_.push_back({slot, layer, eid});
                need_io = true;
            }
        }
        if (need_io) io_cv_.notify_one();
        return {slot, ready_now};
    }

    void wait_ready(int slot) {
        auto & sm = slots_[slot];
        if (sm.state.load(std::memory_order_acquire) == kSlotReady) return;
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        IoJob stolen{-1, -1, -1};
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = io_queue_.begin(); it != io_queue_.end(); ++it) {
                if (it->slot == slot) { stolen = *it; io_queue_.erase(it); break; }
            }
        }
        if (stolen.slot >= 0) {
            execute_pread_job(stolen);
        } else {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] { return sm.state.load(std::memory_order_acquire) == kSlotReady; });
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::lock_guard<std::mutex> lk(mu_);
        stats_.io_wait_ms += ms;
    }

    void release_pin_batch(const int * slot_ids, int n) {
        if (n <= 0) return;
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
    static constexpr int kBypassWave  = 24;
    static constexpr int kBypassSlots = kBypassWave * 2;
    struct SizePool {
        size_t stride = 0, off_up = 0, off_down = 0;
        size_t exact_bytes = 0, slab_base_off = 0;
        int max_useful = 0, slot_start = 0, num_slots = 0, clock_hand = 0;
        bool is_hot_q4 = false;
    };
    struct LayerFileInfo {
        size_t gate_off = 0, up_off = 0, down_off = 0, gate_bytes = 0, up_bytes = 0, down_bytes = 0;
        size_t off_up = 0, off_down = 0, stride = 0;
        size_t gate_q4_off = 0, up_q4_off = 0, down_q4_off = 0, gate_q4_bytes = 0, up_q4_bytes = 0, down_q4_bytes = 0;
        size_t q4_off_up = 0, q4_off_down = 0, q4_stride = 0;
        int pool_id = 0, q4_pool_id = -1;
        const int16_t * gemq_map = nullptr;
    };
    struct SlotMeta {
        int key = -1; int pin_count = 0; uint8_t ref_bit = 0; bool was_prefetched = false;
        size_t off_up = 0, off_down = 0;
        uint8_t * base = nullptr; std::atomic<int> state{kSlotFree};
    };
    struct IoJob { int slot; int layer; int eid; };

    int alloc_bypass_slot_locked() {
        if (bypass_slots_ <= 0) return -1;
        for (int pass = 0; pass < bypass_slots_; ++pass) {
            const int b = bypass_hand_;
            bypass_hand_ = (bypass_hand_ + 1 < bypass_slots_) ? (bypass_hand_ + 1) : 0;
            const int s = num_slots_ + b;
            auto & sm = slots_[s];
            if (sm.pin_count > 0 || sm.state.load(std::memory_order_acquire) == kSlotLoading) continue;
            sm.key = -1;
            sm.ref_bit = 0;
            sm.was_prefetched = false;
            sm.state.store(kSlotLoading, std::memory_order_release);
            return s;
        }
        return -1;
    }

    int alloc_slot_locked(int layer, int eid, int new_key, bool is_prefetch) {
        const auto & li = layer_info_[layer];
        const bool is_q4 = (li.gemq_map && li.gemq_map[eid] >= 0);
        const int pid = (is_q4 && li.q4_pool_id >= 0) ? li.q4_pool_id : li.pool_id;
        auto & sp = pools_[pid];
        if (sp.num_slots <= 0) return -1;
        for (int pass = 0; pass < 2 * sp.num_slots; ++pass) {
            const int local_s = sp.clock_hand;
            sp.clock_hand = (sp.clock_hand + 1 < sp.num_slots) ? (sp.clock_hand + 1) : 0;
            const int s = sp.slot_start + local_s;
            auto & sm = slots_[s];
            if (sm.pin_count > 0 || sm.state.load(std::memory_order_acquire) == kSlotLoading) continue;
            if (sm.key >= 0 && sm.ref_bit != 0) { sm.ref_bit = 0; continue; }
            if (sm.key >= 0) key_to_slot_[sm.key] = -1;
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
            if (r <= 0) throw std::runtime_error("Qwen4ExpertSlabCache: pread() failed");
            done += static_cast<size_t>(r);
        }
    }

    void execute_pread_job(const IoJob & job) {
        const auto & li = layer_info_[job.layer];
        const auto & sm = slots_[job.slot];
        uint8_t * base = sm.base;
        const size_t s_off_up = sm.off_up;
        const size_t s_off_dn = sm.off_down;
        const int16_t gm = li.gemq_map ? li.gemq_map[job.eid] : static_cast<int16_t>(~job.eid);
        const bool is_q4 = (gm >= 0);
        const size_t loc = static_cast<size_t>(is_q4 ? gm : ~gm);
        const size_t gb = is_q4 ? li.gate_q4_bytes : li.gate_bytes;
        const size_t ub = is_q4 ? li.up_q4_bytes   : li.up_bytes;
        const size_t db = is_q4 ? li.down_q4_bytes : li.down_bytes;
        const size_t goff = (is_q4 ? li.gate_q4_off : li.gate_off) + loc * gb;
        const size_t uoff = (is_q4 ? li.up_q4_off   : li.up_off)   + loc * ub;
        const size_t doff = (is_q4 ? li.down_q4_off : li.down_off) + loc * db;
        pread_full(fd_, base,             gb, goff);
        pread_full(fd_, base + s_off_up,  ub, uoff);
        pread_full(fd_, base + s_off_dn,  db, doff);
#if defined(__aarch64__)
        if (tmac_packed_ && !is_q4) {
            pack_q2_0_to_tmac16_inplace(base,            tmac_mi_, tmac_h_);
            pack_q2_0_to_tmac16_inplace(base + s_off_up, tmac_mi_, tmac_h_);
            pack_q2_0_to_tmac16_inplace(base + s_off_dn, tmac_h_,  tmac_mi_);
        } else if (q2_packed4r_ && !is_q4) {
            pack_q2_0_to_4r_inplace(base,            tmac_mi_, tmac_h_);
            pack_q2_0_to_4r_inplace(base + s_off_up, tmac_mi_, tmac_h_);
            pack_q2_0_to_4r_inplace(base + s_off_dn, tmac_h_,  tmac_mi_);
        }
#endif
        bytes_read_atomic_.fetch_add(gb + ub + db, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(done_mu_);
            slots_[job.slot].state.store(kSlotReady, std::memory_order_release);
        }
        done_cv_.notify_all();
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
    bool tmac_packed_ = false;
    bool q2_packed4r_ = false;
    int tmac_mi_ = 0, tmac_h_ = 0;
    int fd_ = -1;
    int n_layer_ = 0, n_expert_ = 0, num_slots_ = 0, bypass_slots_ = 0, bypass_hand_ = 0, budget_mib_actual_ = 0;
    size_t off_up_ = 0, off_down_ = 0, slot_stride_ = 0;
    std::vector<SizePool> pools_;
    std::vector<LayerFileInfo> layer_info_;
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

class Qwen4ExpEngine {
public:
    Qwen4ExpEngine() = default;

    Qwen4ExpEngine(const GgufFile & gguf, ThreadPool & pool, const EngineOptions & opts)
        : gguf_(&gguf), pool_(&pool), opts_(opts) {
        load_config();
        load_tensors();
        init_buffers();
        if (gguf_->has_prepacked_q4_4r()) {
            attach_prepacked_q4_weights();
        } else if (opts_.pack_dense) {
            pack_dense_q4_weights();
        }
        // Wave 10: Evict huge untied token_embd.weight (~272 MiB) from OS page cache when lazy pread() cache is enabled!
        if (embd_cache_.enabled() && tok_embd_ && tok_embd_ != output_) {
            const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            const uintptr_t a0 = (reinterpret_cast<uintptr_t>(tok_embd_->data) + ps - 1) & ~(ps - 1);
            const uintptr_t a1 = (reinterpret_cast<uintptr_t>(tok_embd_->data) + tok_embd_->total_bytes()) & ~(ps - 1);
            if (a1 > a0) {
                const size_t clen = a1 - a0;
                ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
                ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                if (gguf_->fd() >= 0) {
                    const off_t foff = static_cast<off_t>(embd_file_off_ + (a0 - reinterpret_cast<uintptr_t>(tok_embd_->data)));
                    ::posix_fadvise(gguf_->fd(), foff, static_cast<off_t>(clen), POSIX_FADV_RANDOM);
                    ::posix_fadvise(gguf_->fd(), foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                }
#endif
            }
        }
        // Reclaim cold [65536..248039] tail (~200 MiB) of output.weight from OS page cache when Hot-64K head is active!
        if (opts_.hot_head_tau > 0.0f && output_ && output_ != tok_embd_ && cfg_.n_vocab > 65536) {
            const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            const size_t rs = output_->row_bytes();
            const size_t hot_off = static_cast<size_t>(65536) * rs;
            const size_t sp_off  = static_cast<size_t>(std::min(cfg_.n_vocab, 248040)) * rs;
            if (sp_off > hot_off + 2 * ps) {
                const uintptr_t a0 = (reinterpret_cast<uintptr_t>(output_->data) + hot_off + ps - 1) & ~(ps - 1);
                const uintptr_t a1 = (reinterpret_cast<uintptr_t>(output_->data) + sp_off) & ~(ps - 1);
                if (a1 > a0) {
                    const size_t clen = a1 - a0;
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                    if (gguf_->fd() >= 0) {
                        const off_t foff = static_cast<off_t>(gguf_->tensor_file_offset(*output_) + (a0 - reinterpret_cast<uintptr_t>(output_->data)));
                        ::posix_fadvise(gguf_->fd(), foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                    }
#endif
                }
            }
        }
        if (gguf_ && gguf_->fd() >= 0) {
            kv_disk_compute_model_fingerprint_fd(gguf_->fd(), model_file_size_, model_fingerprint_);
        }
        init_ram_reservation();
    }

    Qwen4ExpEngine(const std::string & tarkh_path, ThreadPool & pool,
                   const EngineOptions & opts = {}, bool verify_hashes = false) {
        load_tarkh(tarkh_path, opts, &pool, verify_hashes);
    }

    ~Qwen4ExpEngine() {
        if (use_mflash_kv_) kv_mflash_.print_summary(/*force=*/false);
        quanta_pool_.shutdown();
        exp_cache_.shutdown();
        dense_pin_arena_.release_all();
        vk_slab_pool_.release_all();
        for (auto & kv : packed_q4_) {
            if (kv.second.vk_uma.buf) vk_.free_uma(kv.second.vk_uma);
        }
    }

    void load_tarkh(const std::string & model_path, const EngineOptions & opts,
                   ThreadPool * external_pool = nullptr, bool verify_hashes = false,
                   int n_threads = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        quanta_pool_.shutdown();
        exp_cache_.shutdown();
        dense_pin_arena_.release_all();
        vk_slab_pool_.release_all();
        gguf_ = nullptr;
        tarkh_mode_ = true;
        opts_ = opts;
        cfg_ = {};
        prof_ = {};
        pos_ = 0;
        rope_pos_ = 0;
        kv_mrope_pos_.clear();
        tok_history_.clear();
        ple_hist_pos_ = 0;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        tok_embd_ = nullptr;
        output_ = nullptr;
        output_raw_ = nullptr;
        hc_head_norm_ = nullptr;
        hc_head_down_ = nullptr;
        hc_head_up_ = nullptr;
        ple_table_ = nullptr;
        layers_.clear();
        full_attn_idx_.clear();
        kv_caches_.clear();
        use_paged_kv_ = false;
        use_mflash_kv_ = false;
        mflash_decode_steps_ = 0;
        tarkh_tok_loaded_ = false;
        tarkh_embed_.reset();
        tarkh_ple_shards_.clear();
        tarkh_ple_shard_starts_.clear();
        tarkh_ple_cache_.clear();
        tarkh_hc_head_norm_.clear();
        tarkh_hc_head_down_.reset();
        tarkh_hc_head_up_.reset();
        tarkh_final_norm_.clear();
        tarkh_lm_head_.reset();
        tarkh_hot_head_.clear();
        tarkh_exact_head_idx_.clear();
        exact_probe_ids_.clear();
        tarkh_has_hc_head_ = true;
        tarkh_mtp_embd_q4_.clear();
        tarkh_mtp_out_q4_.clear();
        tarkh_mtp_embd_info_ = {};
        tarkh_mtp_out_info_ = {};
        lora_gguf_.reset();
        dense_lora_count_ = 0;
        dense_lora_bytes_ = 0;
        ba_.cap_B = 0;

        if (external_pool != nullptr) {
            owned_pool_.reset();
            pool_ = external_pool;
        } else {
            owned_pool_ = std::make_unique<ThreadPool>(n_threads);
            pool_ = owned_pool_.get();
        }

        tarkh_file_.open(model_path, verify_hashes);
        kv_disk_compute_model_fingerprint(model_path, model_file_size_, model_fingerprint_);
        tarkh_file_bytes_ = static_cast<uint64_t>(tarkh_file_.file_size());
        qc::read_host_meminfo_mib(mem_total_at_load_mib_, mem_avail_at_load_mib_);
        const qc::QuantaPoolMemInfo qpool_mem_at_load = qc::read_quanta_pool_mem_info();
        tarkh_page_size_ = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        tarkh_zipf_pin_enabled_ = qc::read_tarkh_zipf_pin_enabled();
        tarkh_zipf_pin_active_ = false;
        const std::string dir = qwen4_tarkh_detail::dir_of_path(model_path);
        model_dir_ = dir;
        load_tarkh_config(dir);

        const std::string tok_path = dir + "/tokenizer.json";
        const std::string tik_path = dir + "/tiktoken.model";
        if (tarkh_file_.has_embedded_file("tokenizer.json")) {
            qwen4_tarkh_detail::load_hf_tokenizer_json_str(tarkh_file_.embedded_file("tokenizer.json"), tarkh_tok_, "qwen4");
            tarkh_tok_loaded_ = true;
        } else if (tarkh_file_.has_embedded_file("tiktoken.model")) {
            std::string_view cfg_sv = tarkh_file_.has_embedded_file("tokenizer_config.json")
                ? tarkh_file_.embedded_file("tokenizer_config.json")
                : std::string_view{};
            qwen4_tarkh_detail::load_tiktoken_model_str(tarkh_file_.embedded_file("tiktoken.model"), cfg_sv, tarkh_tok_, "qwen4");
            tarkh_tok_loaded_ = true;
        } else if (qwen4_tarkh_detail::file_exists(tok_path)) {
            qwen4_tarkh_detail::load_hf_tokenizer_json(tok_path, tarkh_tok_, "qwen4");
            tarkh_tok_loaded_ = true;
        } else if (qwen4_tarkh_detail::file_exists(tik_path)) {
            qwen4_tarkh_detail::load_tiktoken_model(tik_path, dir + "/tokenizer_config.json", tarkh_tok_, "qwen4");
            tarkh_tok_loaded_ = true;
        }

        init_vk_tarkh_prefill();
        load_tarkh_weights();
        init_buffers();
        // Reserve KV growth (PagedKV grows lazily in 32 MiB slabs, so reserve a realistic
        // initial working window instead of locking away full 256K KV upfront!) + Vision headroom
        size_t preload_kv_reserve = 512ULL << 20;
        uint64_t qpool_kv_working = static_cast<uint64_t>(kv_ram_bytes());
        if (use_paged_kv_) {
            const size_t hot_toks = static_cast<size_t>(std::max(
                PagedKvStore::kPageSize,
                std::min(opts_.max_ctx, 32768)));
            const size_t per_blk = opts_.kv_k8v4
                ? (sizeof(BlockQ8_0) + sizeof(BlockQ4_0))
                : (2u * sizeof(BlockQ8_0));
            const size_t kv_bpt = static_cast<size_t>(kv_caches_.size()) *
                                  static_cast<size_t>(cfg_.n_head_kv) *
                                  static_cast<size_t>(cfg_.n_head_dim / 32) * per_blk;
            const size_t want_res = std::min<size_t>(768ULL << 20, hot_toks * kv_bpt + (size_t(256) << 20));
            preload_kv_reserve = std::max<size_t>(preload_kv_reserve, want_res);
            qpool_kv_working = std::max<uint64_t>(qpool_kv_working, static_cast<uint64_t>(hot_toks * kv_bpt));
        } else if (use_mflash_kv_) {
            const size_t mf_max = kv_mflash_.max_ram_bytes();
            const size_t bk_per_head = (cfg_.n_head_dim <= 128) ? 20u : 36u;
            const size_t binkv_bpt = opts_.kv_binkv
                ? (static_cast<size_t>(kv_caches_.size()) * static_cast<size_t>(cfg_.n_head_kv) * bk_per_head)
                : 0u;
            const size_t binkv_work = static_cast<size_t>(std::min(opts_.max_ctx, 262144)) * binkv_bpt;
            qpool_kv_working = std::max<uint64_t>(qpool_kv_working, static_cast<uint64_t>(mf_max + binkv_work));
            preload_kv_reserve = std::max<size_t>(preload_kv_reserve, mf_max + binkv_work + (size_t(128) << 20));
        }

        // Tarkh v2.1 Sprint-5A: Zero-Opt-In Law #3 Universal Silicon Profile Probe (<50 ms) + 2 ms GPU Canary!
        // Auto-selects Vulkan 1.2 BDA+DP4A decode when probe + 0-ULP canary pass (and neither --no-vk-decode,
        // --compute-mode cpu, nor TARKH_NO_VK=1 is active). Initialized BEFORE CPU QuantaPool so 12 GB UMA
        // phones never double-allocate a 2.9 GiB CPU expert pool. Falls back silently to CPU with ZERO crash.
        {
            const bool env_no_vk = qc::env_tarkh_no_vk();
            const bool explicit_off = opts_.vk_decode_disable || env_no_vk ||
                                      (!opts_.vk_decode && opts_.compute_mode == "cpu");
            const bool want_vk = !explicit_off && (opts_.vk_decode || opts_.vk_decode_auto);

            if (!want_vk) {
                device_profile_ = qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/false);
                device_profile_.silicon_profile = qc::default_cpu_silicon_profile();
                device_profile_.vk_decode_active = false;
                device_profile_.vk_canary_pass = false;
                if (env_no_vk) {
                    device_profile_.vk_fallback_reason = "env_tarkh_no_vk";
                } else if (opts_.vk_decode_disable || opts_.compute_mode == "cpu") {
                    device_profile_.vk_fallback_reason = "forced_cpu_cli";
                } else {
                    device_profile_.vk_fallback_reason = "vk_decode_not_requested";
                }
                if (opts_.vk_decode_disable || env_no_vk || opts_.compute_mode == "cpu") {
                    std::fprintf(stderr,
                        "[tarkh-profile] profile=%s isa=%s cores=%dP/%dT gpu=\"%s\" -> CPU (%s)\n",
                        device_profile_.silicon_profile_str(), device_profile_.cpu_isa.c_str(),
                        device_profile_.physical_cores, device_profile_.logical_threads,
                        device_profile_.gpu_name.c_str(), device_profile_.vk_fallback_reason.c_str());
                }
            } else if (use_paged_kv_ || use_mflash_kv_) {
                device_profile_ = qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/false);
                device_profile_.silicon_profile = qc::default_cpu_silicon_profile();
                device_profile_.vk_decode_active = false;
                device_profile_.vk_canary_pass = false;
                device_profile_.vk_fallback_reason = "incompatible_paged_or_mflash_kv";
                std::fprintf(stderr,
                    "[tarkh-profile] profile=%s isa=%s cores=%dP/%dT -> CPU fallback (reason=%s)\n",
                    device_profile_.silicon_profile_str(), device_profile_.cpu_isa.c_str(),
                    device_profile_.physical_cores, device_profile_.logical_threads,
                    device_profile_.vk_fallback_reason.c_str());
            } else {
                // First run fast <5 ms hardware capability probe (no GPU canary yet) so mobile UMA
                // profiles that auto-route to hybrid (CPU i8mm decode + Vulkan prefill) pay 0 ms canary tax!
                device_profile_ = qc::cached_device_profile(/*run_canary=*/false, /*force_vk=*/opts_.vk_decode);
                std::string route_reason;
                const bool auto_vk_ok = opts_.vk_decode ||
                    device_profile_.should_auto_vk_decode(tarkh_file_bytes_, &route_reason);

                if (!auto_vk_ok) {
                    device_profile_.vk_decode_active = false;
                    device_profile_.vk_canary_pass = false;
                    device_profile_.vk_fallback_reason = route_reason.empty() ? device_profile_.vk_fallback_reason : route_reason;
                    if (vk_tarkh_active_) {
                        std::fprintf(stderr,
                            "[tarkh-profile] profile=%s isa=%s cores=%dP/%dT gpu=\"%s\" (%s, sg=%u, dp4a=%d, uma=%d) -> hybrid (CPU %s decode + Vulkan prefill; reason=%s, probe=%.1fms)\n",
                            device_profile_.silicon_profile_str(), device_profile_.cpu_isa.c_str(),
                            device_profile_.physical_cores, device_profile_.logical_threads,
                            device_profile_.gpu_name.c_str(), device_profile_.gpu_vendor_hex().c_str(),
                            device_profile_.subgroup_size, device_profile_.dp4a_hw ? 1 : 0,
                            device_profile_.is_uma ? 1 : 0,
                            device_profile_.cpu_isa.c_str(), device_profile_.vk_fallback_reason.c_str(),
                            device_profile_.probe_ms);
                    } else {
                        std::fprintf(stderr,
                            "[tarkh-profile] profile=%s isa=%s cores=%dP/%dT gpu=\"%s\" (sg=%u, dp4a=%d) -> CPU fallback (reason=%s, probe=%.1fms)\n",
                            device_profile_.silicon_profile_str(), device_profile_.cpu_isa.c_str(),
                            device_profile_.physical_cores, device_profile_.logical_threads,
                            device_profile_.gpu_name.c_str(), device_profile_.subgroup_size,
                            device_profile_.dp4a_hw ? 1 : 0, device_profile_.vk_fallback_reason.c_str(),
                            device_profile_.probe_ms);
                    }
                } else {
                    device_profile_ = qc::cached_device_profile(/*run_canary=*/true, /*force_vk=*/opts_.vk_decode);
                    if (device_profile_.vk_canary_pass) {
                        init_vk_decode();
                        if (vk_decode_active_) {
                            device_profile_.vk_decode_active = true;
                            device_profile_.vk_fallback_reason = "none";
                            std::fprintf(stderr,
                                "[tarkh-profile] profile=%s isa=%s cores=%dP/%dT gpu=\"%s\" (%s, sg=%u, dp4a=%d, uma=%d) canary=PASS(%.2fms, probe=%.1fms) -> vk-decode ACTIVE\n",
                                device_profile_.silicon_profile_str(), device_profile_.cpu_isa.c_str(),
                                device_profile_.physical_cores, device_profile_.logical_threads,
                                device_profile_.gpu_name.c_str(), device_profile_.gpu_vendor_hex().c_str(),
                                device_profile_.subgroup_size, device_profile_.dp4a_hw ? 1 : 0,
                                device_profile_.is_uma ? 1 : 0,
                                device_profile_.canary_ms, device_profile_.probe_ms);
                        } else {
                            device_profile_.vk_decode_active = false;
                            device_profile_.silicon_profile = qc::default_cpu_silicon_profile();
                            device_profile_.vk_fallback_reason = "vk_init_weights_failed";
                            std::fprintf(stderr,
                                "[tarkh-profile] profile=%s isa=%s cores=%dP/%dT gpu=\"%s\" -> CPU fallback (reason=%s)\n",
                                device_profile_.silicon_profile_str(), device_profile_.cpu_isa.c_str(),
                                device_profile_.physical_cores, device_profile_.logical_threads,
                                device_profile_.gpu_name.c_str(), device_profile_.vk_fallback_reason.c_str());
                        }
                    } else {
                        device_profile_.vk_decode_active = false;
                        std::fprintf(stderr,
                            "[tarkh-profile] profile=%s isa=%s cores=%dP/%dT gpu=\"%s\" (sg=%u, dp4a=%d) -> CPU fallback (reason=%s, probe=%.1fms)\n",
                            device_profile_.silicon_profile_str(), device_profile_.cpu_isa.c_str(),
                            device_profile_.physical_cores, device_profile_.logical_threads,
                            device_profile_.gpu_name.c_str(), device_profile_.subgroup_size,
                            device_profile_.dp4a_hw ? 1 : 0, device_profile_.vk_fallback_reason.c_str(),
                            device_profile_.probe_ms);
                    }
                }
            }
        }

        if (!vk_decode_active_) {
            // Initialize Quanta Explicit Hot-Expert RAM Pool (RssAnon) + Zero-Pollution ::pread() bypass
            // when file_size > 0.78 * safe_usable_ram (zero overhead Full-RAM mmap on >=16 GB hosts).
            init_quanta_expert_pool(qpool_mem_at_load, qpool_kv_working);
        }
        if (!quanta_pool_.active() && !vk_decode_active_) {
            tarkh_zipf_pin_active_ = tarkh_zipf_pin_enabled_ &&
                (mem_avail_at_load_mib_ > 0) &&
                (tarkh_file_bytes_ > static_cast<uint64_t>(mem_avail_at_load_mib_) * 1048576ULL * 4ULL / 5ULL);
            if (tarkh_zipf_pin_active_) {
                std::fprintf(stderr,
                    "[zipf-pin] qwen4 active: file=%.2f GiB > 80%% MemAvail=%lld MiB (UFS MADV_WILLNEED + shexp overlap + cold-tail MADV_DONTNEED)\n",
                    static_cast<double>(tarkh_file_bytes_) / 1073741824.0,
                    static_cast<long long>(mem_avail_at_load_mib_));
            }
        } else {
            tarkh_zipf_pin_active_ = false;
        }
        if (!vk_decode_active_) {
            tarkh_file_.start_budget_preload(preload_kv_reserve, "qwen4", /*bg_experts=*/true,
                                             /*skip_experts=*/quanta_pool_.active());
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const std::string cmode_s = compute_mode_summary();
        std::fprintf(stderr,
            "[tarkh-qwen4] loaded %s (%dL, HC=%d, H=%d, Q=%d/%d D=%d rot=%d, SSM=%d/%d D=%d, %dE top-%d MI=%d SI=%d, PLE=%s(%d shards), V=%d, %.1f MiB, %d threads, verify=%s, compute=%s) in %.1f ms\n",
            tarkh_file_.path().c_str(), cfg_.n_layer, cfg_.hc_count, cfg_.n_embd,
            cfg_.n_head, cfg_.n_head_kv, cfg_.n_head_dim, cfg_.n_rot,
            cfg_.ssm_n_group, cfg_.ssm_dt_rank, cfg_.ssm_d_state,
            cfg_.n_expert, cfg_.n_expert_used, cfg_.n_ff_exp, cfg_.n_ff_shexp,
            cfg_.has_ple ? "on" : "off", static_cast<int>(tarkh_ple_shards_.size()),
            cfg_.n_vocab, tarkh_file_.file_size() / (1024.0 * 1024.0), pool_->n_threads(),
            verify_hashes ? "sha256" : "off", cmode_s.c_str(), ms);
    }

    bool vk_prefill_active() const { return vk_tarkh_active_; }
    bool vk_decode_active() const { return vk_decode_active_; }
    bool preload_in_progress() const { return tarkh_mode_ && tarkh_file_.preload_in_progress(); }
    qc::Qwen4VkDecode & vk_decode() { return vk_decode_; }
    const qc::TarkhDeviceProfile & device_profile() const { return device_profile_; }
    bool vk_prefill_fp16() const { return vk_tarkh_active_ && vk_.tarkh_fp16_active(); }
    std::string active_compute_mode_name() const {
        if (vk_decode_active_) return "vk-decode";
        return vk_tarkh_active_ ? "hybrid" : "cpu";
    }
    std::string gpu_device_name() const {
        if (vk_decode_active_) return vk_decode_.device_name();
        if (!vk_gpu_name_.empty()) return vk_gpu_name_;
        return device_profile_.gpu_name.empty() ? "none" : device_profile_.gpu_name;
    }
    std::string compute_mode_summary() const {
        if (vk_decode_active_) {
            return std::string("vk-decode(Vulkan 1.2 BDA+DP4A: ") + vk_decode_.device_name() + ")";
        }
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

    bool tarkh_mode() const { return tarkh_mode_; }
    bool quanta_pool_active() const { return quanta_pool_.active(); }
    const qc::QuantaExpertPool & quanta_pool() const { return quanta_pool_; }
    const qc::tarkh::TarkhFile & tarkh_file() const { return tarkh_file_; }
    const BpeTokenizer & tokenizer() const { return tarkh_tok_; }
    BpeTokenizer & tokenizer() { return tarkh_tok_; }
    bool has_tokenizer() const { return tarkh_tok_loaded_; }
    int max_ctx() const { return opts_.max_ctx; }
    int kv_cap_ctx() const { return kv_caches_.empty() ? 0 : kv_caches_[0].cap_ctx; }
    bool kv_k8v4_enabled() const { return opts_.kv_k8v4; }
    int kv_sparse_k() const { return opts_.kv_sparse_k; }
    bool kv_binkv_enabled() const { return opts_.kv_binkv; }
    bool kv_binkv_q4_enabled() const { return opts_.kv_binkv_q4; }
    int n_full_attn_layers() const { return static_cast<int>(kv_caches_.size()); }
    bool has_dense_lora() const { return dense_lora_count_ > 0; }
    int dense_lora_count() const { return dense_lora_count_; }
    size_t dense_lora_bytes() const { return dense_lora_bytes_; }
    bool set_hot_head_tarkh(const std::vector<int32_t> & shortlist, float tau = -1.0f,
                           int stage1_n = 16384, int max_total = 32768) {
        if (!tarkh_mode_ || !tarkh_lm_head_.valid()) return false;
        if (tau > 0.0f) opts_.hot_head_tau = tau;
        const int V = cfg_.n_vocab;
        const int sp_lo = (V > 248040) ? 248032 : std::max(0, V - 64);
        const bool ok = qc::tarkh::build_hot_vocab_head(tarkh_lm_head_, shortlist, V, sp_lo,
                                                        tarkh_hot_head_, stage1_n, max_total);
        // Only evict full cold lm_head pages on RAM-tight devices for large Plain8/Int8Row heads (> 300 MiB);
        // compact TVQ3 lm_head (~190 MiB) must stay warm so cold fallbacks don't thrash UFS!
        if (ok && tarkh_lm_head_.kind != qc::tarkh::StorageKind::TarkhVQ) {
            int64_t mt = 0, ma = 0;
            qc::read_host_meminfo_mib(mt, ma);
            if (ma > 0 && static_cast<double>(tarkh_file_.file_size()) > 0.70 * static_cast<double>(ma) * 1048576.0) {
                tarkh_lm_head_.advise_cold_evict();
            }
        }
        return ok;
    }
    // Benchmark helper (--bench-kv-pos N): allocates, touches, and populates real K8V4 + BinKV + QSA
    // buffers up to `n_seed` tokens so steady-state 64K/128K prefill & decode kernels can be timed
    // accurately on mobile hardware with real DRAM footprint and real full-length BinKV prescoring.
    bool seed_kv_bench_pos(int n_seed) {
        if (n_seed <= 0 || n_seed >= max_ctx()) return false;
        reset_state();
        ensure_kv_capacity(n_seed);
        constexpr int kPat = 64;
        const int dh = cfg_.n_head_dim;
        const int nb = dh / 32;
        std::vector<BlockQ8_0> pat_k(static_cast<size_t>(kPat) * nb);
        std::vector<BlockQ8_0> pat_v8(static_cast<size_t>(kPat) * nb);
        std::vector<BlockQ4_0> pat_v4(static_cast<size_t>(kPat) * nb);
        std::vector<std::vector<float>> pat_v_f(static_cast<size_t>(kPat), std::vector<float>(static_cast<size_t>(dh)));
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        auto next_f = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const uint32_t u = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
            return (static_cast<float>(u) / 8388608.0f) - 1.0f;
        };
        std::vector<std::vector<float>> pat_k_f(static_cast<size_t>(kPat), std::vector<float>(static_cast<size_t>(dh)));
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
            quantize_q8_0(pat_v_f[static_cast<size_t>(p)].data(), pat_v8.data() + static_cast<size_t>(p) * nb, dh);
            quantize_q4_0(pat_v_f[static_cast<size_t>(p)].data(), pat_v4.data() + static_cast<size_t>(p) * nb, dh);
        }
        std::vector<uint64_t> pat_bk_bits;
        std::vector<BinKvMeta> pat_bk_meta;
        const int bnw = binkv_n_words(dh);
        pat_bk_bits.resize(static_cast<size_t>(kPat) * bnw);
        pat_bk_meta.resize(static_cast<size_t>(kPat));
        for (int p = 0; p < kPat; ++p) {
            binkv_encode_key(pat_k_f[static_cast<size_t>(p)].data(), dh,
                             pat_bk_bits.data() + static_cast<size_t>(p) * bnw,
                             &pat_bk_meta[static_cast<size_t>(p)]);
        }
        for (int kvi = 0; kvi < static_cast<int>(kv_caches_.size()); ++kvi) {
            auto & kv = kv_caches_[static_cast<size_t>(kvi)];
            if (kv.max_ctx < n_seed) continue;
            for (int pos = 0; pos < n_seed; ++pos) {
                const int pat = (pos * 13 + 7) & (kPat - 1);
                if (use_paged_kv_) kv_paged_.ensure_slot(kvi, pos);
                const int32_t mf_slot = use_mflash_kv_ ? kv_mflash_.prepare_write_token(kvi, pos) : -1;
                const int mf_off = pos & MFlashKvStore::kBlockMask;
                for (int hk = 0; hk < kv.n_kv; ++hk) {
                    const int ph = (pat + hk * 17) & (kPat - 1);
                    if (use_paged_kv_) {
                        kv_paged_.write_kv(kvi, pos, hk,
                                           pat_k_f[static_cast<size_t>(ph)].data(),
                                           pat_v_f[static_cast<size_t>(ph)].data());
                    } else if (use_mflash_kv_) {
                        std::memcpy(kv_mflash_.k_ptr_in_slot(kvi, mf_slot, mf_off, hk),
                                    pat_k.data() + static_cast<size_t>(ph) * nb,
                                    static_cast<size_t>(nb) * sizeof(BlockQ8_0));
                        if (kv.v_q4) {
                            std::memcpy(kv_mflash_.v4_ptr_in_slot(kvi, mf_slot, mf_off, hk),
                                        pat_v4.data() + static_cast<size_t>(ph) * nb,
                                        static_cast<size_t>(nb) * sizeof(BlockQ4_0));
                        } else {
                            std::memcpy(kv_mflash_.v8_ptr_in_slot(kvi, mf_slot, mf_off, hk),
                                        pat_v8.data() + static_cast<size_t>(ph) * nb,
                                        static_cast<size_t>(nb) * sizeof(BlockQ8_0));
                        }
                    } else {
                        std::memcpy(kv.k_ptr(pos, hk), pat_k.data() + static_cast<size_t>(ph) * nb,
                                    static_cast<size_t>(nb) * sizeof(BlockQ8_0));
                        if (kv.v_q4) {
                            std::memcpy(kv.v4_ptr(pos, hk), pat_v4.data() + static_cast<size_t>(ph) * nb,
                                        static_cast<size_t>(nb) * sizeof(BlockQ4_0));
                        } else {
                            std::memcpy(kv.v_ptr(pos, hk), pat_v8.data() + static_cast<size_t>(ph) * nb,
                                        static_cast<size_t>(nb) * sizeof(BlockQ8_0));
                        }
                    }
                    if (kv.binkv.enabled()) {
                        uint64_t * db = kv.binkv.bits[static_cast<size_t>(hk)].data() + static_cast<size_t>(pos) * bnw;
                        std::memcpy(db, pat_bk_bits.data() + static_cast<size_t>(ph) * bnw,
                                    static_cast<size_t>(bnw) * sizeof(uint64_t));
                        kv.binkv.meta[static_cast<size_t>(hk)][static_cast<size_t>(pos)] = pat_bk_meta[static_cast<size_t>(ph)];
                    }
                }
            }
        }
        if (use_paged_kv_) kv_paged_.release_cold_spill_cache();
        pos_ = n_seed;
        rope_pos_ = n_seed;
        ple_hist_pos_ = n_seed;
        tok_history_.assign(static_cast<size_t>(n_seed), 1);
        return true;
    }
    int hot_head_tarkh_size() const { return tarkh_hot_head_.n_valid; }
    int64_t hot_head_hits() const { return tarkh_hot_hits_; }
    int64_t hot_head_fallbacks() const { return tarkh_cold_fallbacks_; }
    void set_exact_spec_greedy(bool g) { exact_spec_greedy_ = g; }
    void set_exact_probe_ids(const std::vector<int32_t> & ids) { exact_probe_ids_ = ids; }
    int64_t exact_head_pruned_tokens() const { return tarkh_exact_pruned_tokens_; }
    int64_t exact_head_skipped_strips() const { return tarkh_exact_skipped_strips_; }
    void reset() { reset_state(); }
    void forward_token(int32_t token_id, bool compute_logits = true) { step(token_id, compute_logits); }
    void prefill(const std::vector<int32_t> & ids, bool save_all_res_hc = false) {
        if (ids.empty()) return;
        const int n = static_cast<int>(ids.size());
        step_batch(ids.data(), n, n - 1, save_all_res_hc);
    }

    // Batched TARKH speculative verify / prefill entry point:
    //   - Uses qc::tarkh::matmul_batch_q8 for deduplicated active routed experts (reading each expert's weights ONCE)
    //   - Honors opts_.moe_spec_budget when spec_recording_ is active (locking Root + Top-1 100% lossless)
    //   - Populates batch_res_hc()[0..B-1] ([4*H]), last_res_hc() ([4*H]), last_hidden() ([H]),
    //     and batch_logits()[0..B-1] when compute_all_logits is true!
    void step_batch_tarkh(const int32_t * tokens, int B, bool compute_all_logits = true) {
        if (!tokens || B <= 0) return;
        step_batch(tokens, B, compute_all_logits ? 0 : (B - 1), /*save_all_res_hc=*/true);
    }

    // Unified batch verification entry point (used by PromptLookup / DFlash-2 / EAGLE-3)
    void eval_batch(const int32_t * tokens, int B, bool compute_all_logits = true) {
        step_batch_tarkh(tokens, B, compute_all_logits);
    }

    // Lightweight metadata probe for anti-crash max_safe_ram_ctx guard BEFORE allocating KV cache.
    // Parses nested text_config + subtracts MADV_RANDOM lazy PLE/embedding shards from active_weights_bytes.
    struct TarkhKvProbe {
        int n_layer = 40;
        int n_full = 10;
        int n_head_kv = 2;
        int head_dim = 256;
        int model_max_ctx = 262144;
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
            out.n_layer   = get_i("num_hidden_layers", 40);
            const int nh  = get_i("num_attention_heads", 16);
            const int hsz = get_i("hidden_size", 2048);
            out.n_head_kv = get_i("num_key_value_heads", 2);
            out.head_dim  = get_i("head_dim", hsz / std::max(1, nh));
            out.model_max_ctx = std::clamp(get_i("max_position_embeddings", 262144), 4096, 262144);
            const qc::tarkh::JsonValue * jlt = tc.find("layer_types");
            if (jlt && jlt->is_array() && static_cast<int>(jlt->arr.size()) == out.n_layer) {
                int nf = 0;
                for (int l = 0; l < out.n_layer; ++l) {
                    if (jlt->arr[static_cast<size_t>(l)].is_string()) {
                        const std::string & lt = jlt->arr[static_cast<size_t>(l)].sval;
                        if (lt != "linear_attention" && lt != "mamba" && lt != "gated_deltanet") ++nf;
                    }
                }
                out.n_full = std::max(1, nf);
            } else {
                const int iv = std::max(1, get_i("full_attention_interval", 4));
                out.n_full = std::max(1, out.n_layer / iv);
            }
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
            struct stat st {};
            if (::stat(tarkh_path.c_str(), &st) == 0) {
                out.file_bytes = static_cast<uint64_t>(st.st_size);
                out.active_weights_bytes = out.file_bytes;
            }
        }
        if (!got_cfg) {
            const std::string dir = qwen4_tarkh_detail::dir_of_path(tarkh_path);
            const std::string cfg_path = dir + "/config.json";
            if (qwen4_tarkh_detail::file_exists(cfg_path)) {
                parse_cfg_text(qwen4_tarkh_detail::read_text_file(cfg_path));
            }
        }
        return out;
    }

    // Lazily synthesize Q4_0 TensorInfo views of TARKH embed_tokens / lm_head so Qwen4MtpDrafter
    // works 100% drop-in even with stripped MTP GGUFs that omit token_embd.weight / output.weight!
    void ensure_tarkh_mtp_tensors(bool need_embd = true, bool need_output = true) {
        if (!tarkh_mode_) return;
        const int H = cfg_.n_embd;
        const int V = cfg_.n_vocab;
        if (H <= 0 || V <= 0 || (H & 31) != 0) return;
        const size_t nb = static_cast<size_t>(H / 32);

        if (need_embd && tarkh_mtp_embd_q4_.empty() && tarkh_embed_.valid()) {
            tarkh_mtp_embd_q4_.resize(static_cast<size_t>(V) * nb);
            auto work = [&](int r0, int r1) {
                std::vector<float> frow(static_cast<size_t>(H));
                for (int r = r0; r < r1; ++r) {
                    tarkh_embed_.decode_row(r, frow.data());
                    quantize_q4_0(frow.data(), tarkh_mtp_embd_q4_.data() + static_cast<size_t>(r) * nb, H);
                }
            };
            if (pool_ && pool_->n_threads() > 1 && V >= 256) {
                pool_->begin_active();
                pool_->parallel_steal(V, 64, work);
                pool_->end_active();
            } else {
                work(0, V);
            }
            tarkh_mtp_embd_info_.name = "token_embd.weight";
            tarkh_mtp_embd_info_.n_dims = 2;
            tarkh_mtp_embd_info_.ne[0] = static_cast<uint64_t>(H);
            tarkh_mtp_embd_info_.ne[1] = static_cast<uint64_t>(V);
            tarkh_mtp_embd_info_.ne[2] = 1;
            tarkh_mtp_embd_info_.ne[3] = 1;
            tarkh_mtp_embd_info_.type = TensorType::Q4_0;
            tarkh_mtp_embd_info_.offset = 0;
            tarkh_mtp_embd_info_.data = reinterpret_cast<const uint8_t *>(tarkh_mtp_embd_q4_.data());
        }

        if (need_output && tarkh_mtp_out_q4_.empty() && tarkh_lm_head_.valid()) {
            tarkh_mtp_out_q4_.resize(static_cast<size_t>(V) * nb);
            const auto & W = tarkh_lm_head_;
            if (W.kind == qc::tarkh::StorageKind::Plain8 && W.plain8.rot_out <= 1) {
                const auto & pv = W.plain8;
                auto work = [&](int r0, int r1) {
                    std::vector<float> frow(static_cast<size_t>(H));
                    for (int r = r0; r < r1; ++r) {
                        const float sr = qc::tarkh::f16_to_f32(pv.s_row[r]);
                        const uint8_t * u8r = pv.u8 + static_cast<size_t>(r) * static_cast<size_t>(H);
                        for (int c = 0; c < H; ++c) frow[static_cast<size_t>(c)] = static_cast<float>(static_cast<int>(u8r[c]) - 128) * sr;
                        if (pv.rot_in > 1) {
                            qc::tarkh::fwht_f32_inplace(frow.data(), static_cast<size_t>(H), pv.rot_in);
                            for (int c = 0; c < H; ++c) {
                                if (qc::tarkh::get_sign_bit(pv.sign_in_bits, c)) frow[static_cast<size_t>(c)] = -frow[static_cast<size_t>(c)];
                            }
                        }
                        quantize_q4_0(frow.data(), tarkh_mtp_out_q4_.data() + static_cast<size_t>(r) * nb, H);
                    }
                };
                if (pool_ && pool_->n_threads() > 1 && V >= 256) {
                    pool_->begin_active();
                    pool_->parallel_steal(V, 64, work);
                    pool_->end_active();
                } else {
                    work(0, V);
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
                        } else if (!W.exact_f32.empty()) {
                            std::memcpy(frow.data(), W.exact_f32.data() + static_cast<size_t>(r) * H,
                                        static_cast<size_t>(H) * sizeof(float));
                        } else {
                            std::fill(frow.begin(), frow.end(), 0.0f);
                        }
                        quantize_q4_0(frow.data(), tarkh_mtp_out_q4_.data() + static_cast<size_t>(r) * nb, H);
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
                        quantize_q4_0(frow.data(), tarkh_mtp_out_q4_.data() + static_cast<size_t>(r) * nb, H);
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
                        quantize_q4_0(frow.data(), tarkh_mtp_out_q4_.data() + static_cast<size_t>(r) * nb, H);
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
                const float centre = static_cast<float>(cs.centre());
                const int kt = H / 16;
                const int n_strips = (V + 15) / 16;
                auto work = [&](int s0, int s1) {
                    uint8_t q[256];
                    std::vector<float> frow(static_cast<size_t>(H));
                    for (int tr = s0; tr < s1; ++tr) {
                        const int r_base = tr * 16;
                        const int r_lim = std::min(16, V - r_base);
                        const uint32_t * strip_tiles = pv.streams + static_cast<size_t>(tr) * static_cast<size_t>(kt) * static_cast<size_t>(cs.W);
                        for (int lr = 0; lr < r_lim; ++lr) {
                            const int r = r_base + lr;
                            const float sc = pv.unit * qc::tarkh::f16_to_f32(pv.s_row[r]);
                            for (int tj = 0; tj < kt; ++tj) {
                                qc::tarkh::decode_tile(cs, strip_tiles + static_cast<size_t>(tj) * static_cast<size_t>(cs.W), q);
                                for (int lc = 0; lc < 16; ++lc) {
                                    frow[static_cast<size_t>(tj * 16 + lc)] = (static_cast<float>(q[lr * 16 + lc]) - centre) * sc;
                                }
                            }
                            if (pv.rot_in > 1) {
                                qc::tarkh::fwht_f32_inplace(frow.data(), static_cast<size_t>(H), pv.rot_in);
                                for (int c = 0; c < H; ++c) {
                                    if (qc::tarkh::get_sign_bit(pv.sign_in_bits, c)) frow[static_cast<size_t>(c)] = -frow[static_cast<size_t>(c)];
                                }
                            }
                            quantize_q4_0(frow.data(), tarkh_mtp_out_q4_.data() + static_cast<size_t>(r) * nb, H);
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
            } else {
                const std::string hname = tarkh_file_.has_tensor(tarkh_file_.names().head)
                    ? tarkh_file_.names().head : tarkh_file_.names().embedding;
                const std::vector<float> full = tarkh_file_.decode_orig_f32(hname);
                for (int r = 0; r < V; ++r) {
                    quantize_q4_0(full.data() + static_cast<size_t>(r) * H,
                                  tarkh_mtp_out_q4_.data() + static_cast<size_t>(r) * nb, H);
                }
            }
            tarkh_mtp_out_info_.name = "output.weight";
            tarkh_mtp_out_info_.n_dims = 2;
            tarkh_mtp_out_info_.ne[0] = static_cast<uint64_t>(H);
            tarkh_mtp_out_info_.ne[1] = static_cast<uint64_t>(V);
            tarkh_mtp_out_info_.ne[2] = 1;
            tarkh_mtp_out_info_.ne[3] = 1;
            tarkh_mtp_out_info_.type = TensorType::Q4_0;
            tarkh_mtp_out_info_.offset = 0;
            tarkh_mtp_out_info_.data = reinterpret_cast<const uint8_t *>(tarkh_mtp_out_q4_.data());
        }
    }

    // Tarkh v7.0 "Poids Fétiches" DenseLoRA Q8_0 Sidecar Loader (~43 MiB rank-32 -> -38% KL at <0.8% speed cost).
    // Works on top of TARKH (and GGUF) models; supports both GGUF (`blk.L.*`) and HF/TARKH (`layers.L.*`) tensor names!
    size_t load_dense_lora_q8(const std::string & lora_gguf_path) {
        auto g = std::make_unique<GgufFile>();
        g->open(lora_gguf_path);
        const std::string layers_pfx = tarkh_mode_ ? tarkh_file_.names().layers : std::string("model.language_model.layers.");

        auto probe_one = [&](const std::vector<std::string> & bases, int in_dim, int out_dim) -> DenseLoraPair {
            for (const auto & b : bases) {
                DenseLoraPair lp = find_dense_lora(*g, b, in_dim, out_dim);
                if (lp.enabled()) return lp;
                lp = find_dense_lora(*g, b + ".weight", in_dim, out_dim);
                if (lp.enabled()) return lp;
            }
            return DenseLoraPair{};
        };

        const int H  = cfg_.n_embd;
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int qkvz_dim = c_dim + v_dim;
        const int q_dim  = cfg_.n_head * cfg_.n_head_dim * 2;
        const int kv_dim = cfg_.n_head_kv * cfg_.n_head_dim;
        const int o_dim  = cfg_.n_head * cfg_.n_head_dim;
        const int SI     = cfg_.n_ff_shexp;

        int attached = 0;
        size_t bytes = 0;
        auto attach = [&](DenseLoraPair & dst, const std::vector<std::string> & bases, int in_d, int out_d) {
            DenseLoraPair lp = probe_one(bases, in_d, out_d);
            if (lp.enabled()) {
                dst = lp;
                ++attached;
                bytes += lp.a->total_bytes() + lp.b->total_bytes();
            }
        };

        for (int l = 0; l < cfg_.n_layer; ++l) {
            auto & ly = layers_[static_cast<size_t>(l)];
            const std::string ls  = std::to_string(l);
            const std::string gp  = "blk." + ls + ".";
            const std::string fp  = layers_pfx + ls + ".";
            const std::string hp1 = "model.layers." + ls + ".";
            const std::string hp2 = "layers." + ls + ".";

            if (ly.is_recr) {
                attach(ly.lora_wqkv_z,  { gp + "attn_qkv_gate" }, H, qkvz_dim);
                attach(ly.lora_ssm_qkv, { gp + "ssm_qkv", fp + "linear_attn.in_proj_qkv", hp1 + "linear_attn.in_proj_qkv", hp2 + "linear_attn.in_proj_qkv" }, H, c_dim);
                attach(ly.lora_ssm_z,   { gp + "ssm_z",   fp + "linear_attn.in_proj_z",   hp1 + "linear_attn.in_proj_z",   hp2 + "linear_attn.in_proj_z" },   H, v_dim);
                attach(ly.lora_ssm_out, { gp + "ssm_out", fp + "linear_attn.out_proj",    hp1 + "linear_attn.out_proj",    hp2 + "linear_attn.out_proj" },    v_dim, H);
            } else {
                attach(ly.lora_wq, { gp + "attn_q",      fp + "self_attn.q_proj", hp1 + "self_attn.q_proj", hp2 + "self_attn.q_proj" }, H, q_dim);
                attach(ly.lora_wk, { gp + "attn_k",      fp + "self_attn.k_proj", hp1 + "self_attn.k_proj", hp2 + "self_attn.k_proj" }, H, kv_dim);
                attach(ly.lora_wv, { gp + "attn_v",      fp + "self_attn.v_proj", hp1 + "self_attn.v_proj", hp2 + "self_attn.v_proj" }, H, kv_dim);
                attach(ly.lora_wo, { gp + "attn_output", fp + "self_attn.o_proj", hp1 + "self_attn.o_proj", hp2 + "self_attn.o_proj" }, o_dim, H);
            }
            if (!tarkh_mode_ || ly.f_has_shexp) {
                attach(ly.lora_sh_gate, { gp + "ffn_gate_shexp", fp + "mlp.shared_expert.gate_proj", hp1 + "mlp.shared_expert.gate_proj", hp2 + "mlp.shared_expert.gate_proj" }, H, SI);
                attach(ly.lora_sh_up,   { gp + "ffn_up_shexp",   fp + "mlp.shared_expert.up_proj",   hp1 + "mlp.shared_expert.up_proj",   hp2 + "mlp.shared_expert.up_proj" },   H, SI);
                attach(ly.lora_sh_down, { gp + "ffn_down_shexp", fp + "mlp.shared_expert.down_proj", hp1 + "mlp.shared_expert.down_proj", hp2 + "mlp.shared_expert.down_proj" }, SI, H);
            }
            if (tarkh_mode_ && !ly.f_has_moe && ly.f_dense_gate.valid()) {
                const int MI = ly.f_dense_gate.N;
                attach(ly.lora_dense_gate, { gp + "ffn_gate", fp + "mlp.gate_proj", hp1 + "mlp.gate_proj", hp2 + "mlp.gate_proj" }, H, MI);
                attach(ly.lora_dense_up,   { gp + "ffn_up",   fp + "mlp.up_proj",   hp1 + "mlp.up_proj",   hp2 + "mlp.up_proj" },   H, MI);
                attach(ly.lora_dense_down, { gp + "ffn_down", fp + "mlp.down_proj", hp1 + "mlp.down_proj", hp2 + "mlp.down_proj" }, MI, H);
            }
        }
        lora_gguf_ = std::move(g);
        dense_lora_count_ = attached;
        dense_lora_bytes_ = bytes;
        return static_cast<size_t>(attached);
    }

    bool adreno_active() const { return adreno_uma_count_ > 0; }
    bool prepacked_q4() const { return prepacked_q4_active_; }
    int packed_q4_count() const { return static_cast<int>(packed_q4_.size()); }
    int packed_q4k_count() const { return static_cast<int>(packed_q4k_.size()); }
    void begin_active() {
        if (tarkh_mode_) tarkh_file_.pause_preload();
        pool_->begin_active();
    }
    void end_active() {
        pool_->end_active();
        if (tarkh_mode_) tarkh_file_.resume_preload();
    }
    bool embd_cache_enabled() const { return embd_cache_.enabled(); }
    bool latin_active() const { return latin_active_; }
    int dense_pinned_mib() const { return dense_pin_arena_.pinned_mib(); }
    int vk_locked_mib() const { return vk_slab_pool_.vk_locked_mib(); }
    bool expert_cache_enabled() const { return exp_cache_.enabled(); }
    int expert_cache_slots() const { return exp_cache_.num_slots(); }
    int expert_cache_mib() const { return exp_cache_.budget_mib(); }
    const Qwen4ExpertSlabCache::Stats & expert_cache_stats() const { return exp_cache_.stats(); }

    struct LatinCodecStats {
        int kept_tokens = 0;
        int total_tokens = 0;
        int kept_groups = 0;
        int total_groups = 0;
        int kept_cold_groups = 0;
        int total_cold_groups = 0;
        size_t evicted_bytes = 0;
    };
    const LatinCodecStats & latin_stats() const { return latin_stats_; }

    // Wave 10: Lazy pread() + direct-mapped RAM cache for untied 272 MiB token_embd.weight (-250+ MiB RssFile, 100% bit-exact!)
    void read_tok_embd(int32_t token_id, float * dst) {
        if (tarkh_mode_) {
            tarkh_embed_.decode_row(token_id, dst);
            return;
        }
        if (!tok_embd_) return;
        if (token_id < 0 || static_cast<uint64_t>(token_id) >= tok_embd_->ne[1]) {
            std::memset(dst, 0, static_cast<size_t>(cfg_.n_embd) * sizeof(float));
            return;
        }
        if (!embd_cache_.enabled()) {
            dequant_row(*tok_embd_, token_id, dst);
            return;
        }
        if (const uint8_t * hit = embd_cache_.lookup(token_id)) {
            dequant_row_raw(tok_embd_->type, hit, cfg_.n_embd, dst);
            return;
        }
        const off_t off = static_cast<off_t>(embd_file_off_ + static_cast<size_t>(token_id) * embd_row_bytes_);
        if (::pread(gguf_->fd(), embd_raw_buf_.data(), embd_row_bytes_, off) == static_cast<ssize_t>(embd_row_bytes_)) {
            embd_cache_.insert(token_id, embd_raw_buf_.data());
            dequant_row_raw(tok_embd_->type, embd_raw_buf_.data(), cfg_.n_embd, dst);
        } else {
            dequant_row(*tok_embd_, token_id, dst);
        }
    }

    // Wave 10: Bit-exact Multi-Script output.weight slicing (`--codec latin|cyrillic|cjk|japanese|korean|arabic|indic|code|...`).
    // Skips 100% of unused-script 4-row groups and evicts their untouched OS pages!
    void init_script_codec(const BpeTokenizer & tok, const std::string & spec) {
        latin_active_ = false;
        latin_keep_.clear();
        latin_all_groups_.clear();
        latin_cold_groups_.clear();
        latin_stats_ = {};
        const uint32_t mask = BpeTokenizer::parse_codec_mask(spec);
        if (!output_ || cfg_.n_vocab <= 0 || mask == BpeTokenizer::kScriptFull) return;

        const int V = cfg_.n_vocab;
        const int tok_v = tok.vocab_size();
        latin_keep_.assign(static_cast<size_t>(V), 0);
        int kept_tok = 0;
        for (int id = 0; id < V; ++id) {
            bool keep = false;
            if (id >= 248040 || tok.is_special_id(id)) {
                keep = true;
            } else if (id < tok_v) {
                keep = BpeTokenizer::is_script_codec_piece(tok.decode_piece(id), mask);
            }
            if (keep) {
                latin_keep_[static_cast<size_t>(id)] = 1;
                ++kept_tok;
            }
        }

        const int hot_n = std::min(V, 65536);
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        const int n_groups = (V + 3) / 4;
        std::vector<uint8_t> group_active(static_cast<size_t>(n_groups), 0);
        latin_all_groups_.reserve(static_cast<size_t>(n_groups));
        latin_cold_groups_.reserve(static_cast<size_t>(n_groups));

        int total_cold_g = 0;
        for (int g = 0; g < n_groups; ++g) {
            const int r0 = g * 4;
            const int r1 = std::min(V, r0 + 4);
            bool any = false;
            for (int r = r0; r < r1; ++r) {
                if (latin_keep_[static_cast<size_t>(r)]) { any = true; break; }
            }
            const bool is_cold = (r0 >= hot_n && r1 <= sp_start) || (r0 >= sp_end);
            if (is_cold) ++total_cold_g;
            if (any) {
                group_active[static_cast<size_t>(g)] = 1;
                latin_all_groups_.push_back(r0);
                if (is_cold) latin_cold_groups_.push_back(r0);
            }
        }

        // Evict every page-aligned dead gap of untouched non-Latin rows in output.weight!
        size_t evicted = 0;
        if (output_->data && output_ != tok_embd_) {
            const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            const size_t rs = output_->row_bytes();
            const uintptr_t base_ptr = reinterpret_cast<uintptr_t>(output_->data);
            int g = 0;
            while (g < n_groups) {
                if (group_active[static_cast<size_t>(g)]) { ++g; continue; }
                int g0 = g;
                while (g < n_groups && !group_active[static_cast<size_t>(g)]) ++g;
                const size_t b0 = static_cast<size_t>(g0) * 4u * rs;
                const size_t b1 = std::min(static_cast<size_t>(g) * 4u, static_cast<size_t>(V)) * rs;
                const uintptr_t a0 = (base_ptr + b0 + ps - 1) & ~(ps - 1);
                const uintptr_t a1 = (base_ptr + b1) & ~(ps - 1);
                if (a1 > a0) {
                    const size_t clen = a1 - a0;
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                    if (gguf_->fd() >= 0) {
                        const off_t foff = static_cast<off_t>(gguf_->tensor_file_offset(*output_) + (a0 - base_ptr));
                        ::posix_fadvise(gguf_->fd(), foff, static_cast<off_t>(clen), POSIX_FADV_RANDOM);
                        ::posix_fadvise(gguf_->fd(), foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                    }
#endif
                    evicted += clen;
                }
            }
        }

        latin_stats_.kept_tokens = kept_tok;
        latin_stats_.total_tokens = V;
        latin_stats_.kept_groups = static_cast<int>(latin_all_groups_.size());
        latin_stats_.total_groups = n_groups;
        latin_stats_.kept_cold_groups = static_cast<int>(latin_cold_groups_.size());
        latin_stats_.total_cold_groups = total_cold_g;
        latin_stats_.evicted_bytes = evicted;
        latin_active_ = true;
        // Non-Latin scripts (Cyrillic, CJK, Japanese, Korean, Arabic, Indic) live mainly in [65536..248039]:
        // automatically disable Hot-64K early-exit so non-Latin tokens are always scored accurately!
        if ((mask & ~(BpeTokenizer::kScriptCode | BpeTokenizer::kScriptLatin)) != 0u) {
            opts_.hot_head_tau = 0.0f;
        }
    }

    const Qwen4ExpConfig & config() const { return cfg_; }
    int pos() const { return pos_; }
    int rope_pos() const { return rope_pos_; }

    // 3D Interleaved M-RoPE (IMRoPE) coordinates & multimodal image embedding span
    struct MropePos {
        int32_t t = 0;
        int32_t h = 0;
        int32_t w = 0;
    };
    struct ImageSpan {
        int start_idx = 0;            // index inside tokens[0..n_tokens-1] of first <|image_pad|>
        int grid_t = 1;
        int grid_h = 0;               // post-merge spatial rows
        int grid_w = 0;               // post-merge spatial cols
        const float * embd = nullptr; // [grid_t * grid_h * grid_w * n_embd]
        int n_tokens() const { return grid_t * grid_h * grid_w; }
    };
    // Tarkh v2.1: Reclaim the 286 MiB synthesized Q4_0 lm_head buffer once DFlash-2 has packed its
    // contiguous shortlist sub-head (p_draft_head_). Zero dangling pointers when paired with df2.detach_output_w().
    void release_tarkh_mtp_out() {
        std::vector<BlockQ4_0>().swap(tarkh_mtp_out_q4_);
        tarkh_mtp_out_info_ = {};
    }
    const TensorInfo * tok_embd_tensor() const {
        return tok_embd_ ? tok_embd_ : (tarkh_mtp_embd_info_.data ? &tarkh_mtp_embd_info_ : nullptr);
    }
    const TensorInfo * output_tensor() const {
        if (output_raw_) return output_raw_;
        if (output_) return output_;
        return tarkh_mtp_out_info_.data ? &tarkh_mtp_out_info_ : nullptr;
    }
    const std::vector<float> & logits() const { return logits_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<float> & last_res_hc() const { return res_hc_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<std::vector<float>> & batch_res_hc() const { return batch_res_hc_; }
    const std::vector<std::vector<float>> & chunk_hidden() const { return batch_hidden_; }
    const std::vector<int32_t> & tok_history() const { return tok_history_; }
    const StepProfile & profile() const { return prof_; }
    void reset_profile() { prof_ = {}; }

    // Wave 9: DFlash2 Tap Capture Hooks (output = mean(res_hc) after layer r; block-input = cur_b at layer r+1)
    void set_df2_taps(const std::vector<int> & req_layers, bool block_input = false) {
        df2_tap_slot_.assign(cfg_.n_layer, -1);
        df2_tap_block_input_ = block_input;
        df2_n_taps_ = 0;
        for (int r : req_layers) {
            const int l = block_input ? (r + 1) : r;
            if (l >= 0 && l < cfg_.n_layer) {
                df2_tap_slot_[l] = df2_n_taps_++;
            }
        }
        last_tap_.assign(static_cast<size_t>(df2_n_taps_) * cfg_.n_embd, 0.0f);
        if (vk_decode_active_) {
            vk_decode_.set_df2_taps(df2_n_taps_, df2_tap_block_input_, df2_tap_slot_);
        }
    }
    int df2_n_taps() const { return df2_n_taps_; }
    const std::vector<float> & last_tap() const { return last_tap_; }
    const std::vector<float> & batch_taps() const { return batch_taps_; } // flat [n_tokens][df2_n_taps * n_embd]

    // Wave 8: Zero-60MB-Copy Speculative Verification (0 MB snapshot memcpy + -63 MiB RAM saved!)
    // During spec_recording_, run_deltanet_batch evaluates all B tokens against thread-local 64 KB S_tmp
    // without mutating ssm_state_ or ssm_conv_state_. commit_spec_verify(n_acc) then advances both states
    // in-place ONCE for only the n_acc accepted tokens in a single parallel barrier.
    void begin_spec_verify(int B) {
        spec_recording_ = true;
        spec_tree_mode_ = false;
        spec_B_ = B;
        spec_pos_ = pos_;
        spec_rope_pos_ = rope_pos_;
        spec_tok_len_ = tok_history_.size();
        spec_ple_hist_pos_ = ple_hist_pos_;
        if (cfg_.has_ple) spec_ple_hist_ = ple_conv_hist_;
        spec_rec_conv_.resize(cfg_.n_layer);
        spec_rec_kv_.resize(cfg_.n_layer);
        spec_rec_ba_.resize(cfg_.n_layer);
    }

    // Wave 10: Exact Read-Only Hybrid Beam-Tree Speculative Verification (0 MB permanent RAM!)
    // parents[0] = -1 (anchor root); for t=1..B-1, 0 <= parents[t] < t (topological order).
    // Evaluates ALL B tree nodes across PLE, 30 GatedDeltaNet layers (ref-counted L1D S-pool),
    // and 10 Full GQA Attention layers (exact ancestor mask + depth RoPE) WITHOUT mutating committed state!
    void begin_spec_verify_tree(int B, const int * parents) {
        begin_spec_verify(B);
        if (B <= 0 || B > 64 || !parents) {
            spec_tree_mode_ = false;
            return;
        }
        spec_tree_mode_ = true;
        tree_parent_.assign(B, -1);
        tree_depth_.assign(B, 0);
        tree_child_cnt_.assign(B, 0);
        tree_anc_len_.assign(B, 0);
        tree_anc_list_.assign(static_cast<size_t>(B) * 64u, 0);
        for (int t = 0; t < B; ++t) {
            const int p = (t == 0) ? -1 : parents[t];
            tree_parent_[t] = p;
            if (p < 0) {
                tree_depth_[t] = 0;
                tree_anc_len_[t] = 1;
                tree_anc_list_[static_cast<size_t>(t) * 64u + 0] = t;
            } else {
                tree_depth_[t] = tree_depth_[p] + 1;
                tree_child_cnt_[p] += 1;
                const int plen = tree_anc_len_[p];
                std::memcpy(tree_anc_list_.data() + static_cast<size_t>(t) * 64u,
                            tree_anc_list_.data() + static_cast<size_t>(p) * 64u,
                            static_cast<size_t>(plen) * sizeof(int));
                tree_anc_list_[static_cast<size_t>(t) * 64u + plen] = t;
                tree_anc_len_[t] = plen + 1;
            }
        }
        // Compute exact peak live DeltaNet S-state slots required for ref-counted tree traversal!
        int rem[64];
        for (int t = 0; t < B; ++t) rem[t] = tree_child_cnt_[t];
        int live = 0, peak = 1;
        for (int t = 0; t < B; ++t) {
            const int p = tree_parent_[t];
            if (p < 0) {
                ++live;
            } else if (rem[p] == 1) {
                rem[p] = 0; // reuses parent slot in-place!
            } else {
                --rem[p];
                ++live;
            }
            if (live > peak) peak = live;
            if (rem[t] == 0) --live; // leaf frees immediately
        }
        tree_peak_slots_ = std::max(1, peak);
        const size_t need = static_cast<size_t>(cfg_.ssm_dt_rank) * static_cast<size_t>(tree_peak_slots_) *
                            static_cast<size_t>(cfg_.ssm_d_state) * static_cast<size_t>(cfg_.ssm_d_state);
        if (ba_.spec_s_tree_pool.size() < need) ba_.spec_s_tree_pool.resize(need);
    }

    // Commit an arbitrary root-to-node path `acc_nodes[0..n_acc-1]` (0 == acc_nodes[0] < acc_nodes[1] < ...).
    // Compacts full-attention KV slots in-place, updates PLE ring & tok_history_, and advances 30 DeltaNet states!
    void commit_spec_verify_path(const int * acc_nodes, int n_acc) {
        if (!spec_recording_) return;
        const bool was_tree = spec_tree_mode_;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        n_acc = std::max(0, std::min(n_acc, spec_B_));
        pos_ = spec_pos_ + n_acc;
        rope_pos_ = spec_rope_pos_ + n_acc;
        if (!kv_mrope_pos_.empty()) {
            if (static_cast<int>(kv_mrope_pos_.size()) < pos_) kv_mrope_pos_.resize(static_cast<size_t>(pos_));
            for (int k = 0; k < n_acc; ++k) {
                const int32_t rp = static_cast<int32_t>(spec_rope_pos_ + k);
                kv_mrope_pos_[static_cast<size_t>(spec_pos_ + k)] = {rp, rp, rp};
            }
        }
        // Tarkh v2.1 Sprint-3A: Zero-stall GPU deferred spec commit (0.00 ms CPU work!)
        if (vk_spec_verified_on_gpu_ && !was_tree) {
            vk_spec_verified_on_gpu_ = false;
            tok_history_.resize(spec_tok_len_ + static_cast<size_t>(n_acc));
            if (cfg_.has_ple) ple_hist_pos_ = spec_ple_hist_pos_ + n_acc;
            if (n_acc > 0) {
                vk_decode_.queue_spec_commit(n_acc, spec_ple_hist_pos_);
                vk_gpu_state_ahead_ = true;
                const int last_node = acc_nodes[n_acc - 1];
                if (last_node >= 0 && static_cast<size_t>(last_node) < batch_res_hc_.size() &&
                    batch_res_hc_[static_cast<size_t>(last_node)].size() == res_hc_.size()) {
                    res_hc_ = batch_res_hc_[static_cast<size_t>(last_node)];
                }
                if (last_node >= 0 && static_cast<size_t>(last_node) < batch_hidden_.size() &&
                    batch_hidden_[static_cast<size_t>(last_node)].size() == last_hidden_.size()) {
                    last_hidden_ = batch_hidden_[static_cast<size_t>(last_node)];
                }
            }
            return;
        }
        vk_spec_verified_on_gpu_ = false;
        if (was_tree) {
            tok_history_.resize(spec_tok_len_);
            for (int k = 0; k < n_acc; ++k) {
                tok_history_.push_back(spec_tree_tokens_[static_cast<size_t>(acc_nodes[k])]);
            }
            // Compact Full GQA KV cache slots: acc_nodes[k] >= k strictly increasing -> forward copy is hazard-free!
            for (int l = 0; l < cfg_.n_layer; ++l) {
                const int kvi = full_attn_idx_[l];
                if (kvi < 0) continue;
                auto & kv = kv_caches_[kvi];
                const auto & ly = layers_[l];
                const size_t k_row_bytes = static_cast<size_t>(kv.n_kv) * kv.n_blk * sizeof(BlockQ8_0);
                const size_t v_row_bytes = static_cast<size_t>(kv.n_kv) * kv.n_blk *
                                           (kv.v_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
                for (int k = 0; k < n_acc; ++k) {
                    const int src_slot = spec_pos_ + acc_nodes[k];
                    const int dst_slot = spec_pos_ + k;
                    if (src_slot != dst_slot) {
                        if (use_paged_kv_) {
                            copy_paged_kv_slot(kvi, dst_slot, src_slot);
                        } else if (use_mflash_kv_) {
                            kv_mflash_.copy_slot(kvi, dst_slot, src_slot);
                        } else {
                            std::memcpy(kv.k_ptr(dst_slot, 0), kv.k_ptr(src_slot, 0), k_row_bytes);
                            if (kv.v_q4) std::memcpy(kv.v4_ptr(dst_slot, 0), kv.v4_ptr(src_slot, 0), v_row_bytes);
                            else         std::memcpy(kv.v_ptr(dst_slot, 0),  kv.v_ptr(src_slot, 0),  v_row_bytes);
                        }
                        if (kv.sparse_idx) {
                            std::memcpy(kv.idx_raw_ptr(dst_slot), kv.idx_raw_ptr(src_slot),
                                        static_cast<size_t>(KvCacheQ8::kQsaNb) * sizeof(BlockQ8_0));
                        }
                        if (kv.binkv.enabled()) {
                            kv.binkv.copy_slot(dst_slot, src_slot);
                        }
                    }
                    if (kv.sparse_idx && ly.idx_k_norm_f32() && (dst_slot & 3) == 3) {
                        update_qsa_k_window(kv, ly, dst_slot);
                    }
                }
            }
        } else {
            tok_history_.resize(spec_tok_len_ + static_cast<size_t>(n_acc));
        }
        if (use_mflash_kv_) kv_mflash_.truncate(pos_);
        if (cfg_.has_ple) {
            ple_conv_hist_ = spec_ple_hist_;
            ple_hist_pos_ = spec_ple_hist_pos_;
            const int HC_DIM = cfg_.hc_count * cfg_.n_embd;
            const int ring_len = (cfg_.ple_conv_k - 1) * cfg_.ple_ngram_size + 1;
            for (int k = 0; k < n_acc; ++k) {
                const int node = acc_nodes[k];
                const int slot = ple_hist_pos_ % ring_len;
                std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(slot) * HC_DIM,
                            spec_rec_ple_.data() + static_cast<size_t>(node) * HC_DIM, HC_DIM * sizeof(float));
                ple_hist_pos_ += 1;
            }
        }
        if (n_acc <= 0) return;
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int kv_dim = k_dim + v_dim;
        const int K = cfg_.ssm_conv_k;
        const int H_conv = K - 1;
        int recr_layers[128];
        int n_recr = 0;
        for (int l = 0; l < cfg_.n_layer && n_recr < 128; ++l) {
            if (cfg_.is_recr[l]) recr_layers[n_recr++] = l;
        }
        const int items_per_layer = nv + 1; // [0..nv-1] DeltaNet heads, [nv] conv1d history shift
        const int total_items = n_recr * items_per_layer;
        pool_->begin_active();
        if (total_items > 0) {
            const int grain = std::max(4, total_items / (pool_->n_threads() * 8));
            pool_->parallel_steal(total_items, grain, [&](int i0, int i1) {
                const int r_v = std::max(1, nv / nk);
                const int take = std::min(n_acc, H_conv);
                const int keep = H_conv - take;
                const int k_start = n_acc - take;
                for (int idx = i0; idx < i1; ++idx) {
                    const int rl = idx / items_per_layer;
                    const int sub = idx - rl * items_per_layer;
                    const int l = recr_layers[rl];
                    if (sub == nv) {
                        // 1. Shift conv1d history directly from the last min(n_acc, K-1) accepted path nodes
                        float * cstate = ssm_conv_state_[l].data();
                        const float * raw_c = spec_rec_conv_[l].data();
                        for (int ch = 0; ch < c_dim; ++ch) {
                            float * h = cstate + ch * H_conv;
                            for (int j = 0; j < keep; ++j) h[j] = h[j + take];
                            for (int j = 0; j < take; ++j) {
                                const int node = acc_nodes[k_start + j];
                                h[keep + j] = raw_c[static_cast<size_t>(node) * c_dim + ch];
                            }
                        }
                    } else {
                        // 2. State-only DeltaNet update along accepted path nodes (0-ULP bit-exact, balanced across big.LITTLE!)
                        const int hv = sub;
                        const auto & ly = layers_[l];
                        const float * kv_b   = spec_rec_kv_[l].data();
                        const float * ba_b   = spec_rec_ba_[l].data();
                        const float * ssm_a  = ly.ssm_a_f32();
                        const float * ssm_dt = ly.ssm_dt_f32();
                        const int hk = tarkh_mode_ ? (hv / r_v) : (hv % nk);
                        SsmElem * S = ssm_state_[l].data() + static_cast<size_t>(hv) * dk * dk;
                        if (n_acc >= 2 && n_acc <= 32 && dk <= 128 && (dk & 15) == 0) {
                            const float * kp[32], * vp[32];
                            float beta_c[32], g_c[32];
                            for (int k = 0; k < n_acc; ++k) {
                                const int node = acc_nodes[k];
                                const float * kv = kv_b + static_cast<size_t>(node) * kv_dim;
                                const float * ba = ba_b + static_cast<size_t>(node) * 2 * nv;
                                kp[k] = kv + hk * dk;
                                vp[k] = kv + k_dim + hv * dk;
                                beta_c[k] = sigmoid_f(ba[hv]);
                                g_c[k] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                            }
                            deltanet_head_chunk_wy_state_only(dk, n_acc, S, kp, vp, beta_c, g_c);
                        } else {
                            for (int k = 0; k < n_acc; ++k) {
                                const int node = acc_nodes[k];
                                const float * kv = kv_b + static_cast<size_t>(node) * kv_dim;
                                const float * ba = ba_b + static_cast<size_t>(node) * 2 * nv;
                                deltanet_state_only(
                                    dk, S,
                                    kv + hk * dk, kv + k_dim + hv * dk,
                                    sigmoid_f(ba[hv]),
                                    std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])));
                            }
                        }
                    }
                }
            });
        }
        pool_->end_active();
        const int last_node = acc_nodes[n_acc - 1];
        if (last_node >= 0 && static_cast<size_t>(last_node) < batch_res_hc_.size() &&
            batch_res_hc_[static_cast<size_t>(last_node)].size() == res_hc_.size()) {
            res_hc_ = batch_res_hc_[static_cast<size_t>(last_node)];
        }
        if (last_node >= 0 && static_cast<size_t>(last_node) < batch_hidden_.size() &&
            batch_hidden_[static_cast<size_t>(last_node)].size() == last_hidden_.size()) {
            last_hidden_ = batch_hidden_[static_cast<size_t>(last_node)];
        }
    }

    void commit_spec_verify(int n_acc) {
        int lin[64];
        const int n = std::max(0, std::min(n_acc, 64));
        for (int i = 0; i < n; ++i) lin[i] = i;
        commit_spec_verify_path(lin, n);
    }

    void reset_state() {
        if (quanta_pool_.active()) quanta_pool_.print_summary(/*force=*/false);
        pos_ = 0;
        rope_pos_ = 0;
        kv_mrope_pos_.clear();
        if (use_paged_kv_) kv_paged_.reset(true);
        if (use_mflash_kv_) {
            kv_mflash_.print_summary(/*force=*/false);
            kv_mflash_.reset(/*release_disk=*/true);
            mflash_decode_steps_ = 0;
        }
        spec_recording_ = false;
        spec_tree_mode_ = false;
        vk_prefill_ran_ = false;
        vk_gpu_state_ahead_ = false;
        vk_spec_verified_on_gpu_ = false;
        vk_kv_synced_pos_ = 0;
        if (vk_decode_active_) vk_decode_.mark_state_dirty();
        std::fill(decode_layer_steps_.begin(), decode_layer_steps_.end(), 0);
        for (auto & row : decode_exp_hits_) std::fill(row.begin(), row.end(), static_cast<uint16_t>(0));
        cached_decode_mem_avail_mib_ = -1;
        cached_decode_mem_free_mib_ = -1;
        decode_mem_check_steps_ = 0;
        decode_mem_check_layer_ = -1;
        tok_history_.clear();
        for (auto & s : ssm_conv_state_) std::fill(s.begin(), s.end(), 0.0f);
        for (auto & s : ssm_state_) std::fill(s.begin(), s.end(), static_cast<SsmElem>(0.0f));
        std::fill(ple_conv_hist_.begin(), ple_conv_hist_.end(), 0.0f);
        ple_hist_pos_ = 0;
#if !defined(__APPLE__)
        // Evict one-shot buffered PLE + lazy token_embd pages from kernel page cache ONCE per new session (0 overhead during decode!)
        if (!tarkh_mode_ && gguf_ && gguf_->fd() >= 0) {
            if (cfg_.has_ple && ple_table_) {
                ::posix_fadvise(gguf_->fd(), static_cast<off_t>(ple_file_off_),
                                static_cast<off_t>(ple_table_->total_bytes()), POSIX_FADV_DONTNEED);
            }
            if (embd_cache_.enabled() && tok_embd_ && tok_embd_ != output_) {
                ::posix_fadvise(gguf_->fd(), static_cast<off_t>(embd_file_off_),
                                static_cast<off_t>(tok_embd_->total_bytes()), POSIX_FADV_DONTNEED);
            }
        }
#endif
    }

    // v1.3: Lightweight In-RAM Recurrent Prefix Checkpoint (~33 MiB on ARM64 FP16).
    // Captures DeltaNet SSM state + ShortConv state + PLE history at stable prefix boundaries
    // (e.g. end of system prompt / right before <think>) so multi-turn USB-C coding & <think>-stripped
    // follow-ups skip 100% of already-prefilled context with 0.00e+00 bit-exact output!
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    using SsmElem = __fp16;
#else
    using SsmElem = float;
#endif
    static void test_deltanet_parity(int dk, int B,
                                     SsmElem * S_ser, SsmElem * S_wy,
                                     const float * const * q_ptrs, const float * const * k_ptrs,
                                     const float * const * v_ptrs, const float * const * z_ptrs,
                                     const float * beta_c, const float * g_c,
                                     const float * ssm_nw, float scale, float rms_eps,
                                     float * const * y_ser, float * const * y_wy) {
        for (int t = 0; t < B; ++t) {
            deltanet_head_fused(dk, S_ser, q_ptrs[t], k_ptrs[t], v_ptrs[t], z_ptrs[t],
                                ssm_nw, beta_c[t], std::exp(g_c[t]), scale, rms_eps, y_ser[t]);
        }
        for (int t0 = 0; t0 < B; t0 += 32) {
            const int c = std::min(32, B - t0);
            deltanet_head_chunk_wy(dk, c, S_wy, q_ptrs + t0, k_ptrs + t0, v_ptrs + t0, z_ptrs + t0,
                                   beta_c + t0, g_c + t0, ssm_nw, scale, rms_eps, y_wy + t0);
        }
    }
    struct PrefixCheckpoint {
        int pos = 0;
        int rope_pos = 0;
        int ple_hist_pos = 0;
        uint64_t media_hash = 0;
        std::vector<int32_t> tokens;
        std::vector<int32_t> tok_history;
        std::vector<MropePos> kv_mrope_pos;
        std::vector<std::vector<float>> ssm_conv_state;
        std::vector<std::vector<SsmElem>> ssm_state;
        std::vector<float> ple_conv_hist;

        bool valid() const {
            return pos > 0 && static_cast<int>(tokens.size()) == pos && !ssm_state.empty();
        }
        void clear() {
            pos = 0;
            rope_pos = 0;
            ple_hist_pos = 0;
            media_hash = 0;
            tokens.clear();
            tok_history.clear();
            kv_mrope_pos.clear();
            ssm_conv_state.clear();
            ssm_state.clear();
            ple_conv_hist.clear();
        }
        size_t memory_bytes() const {
            size_t b = tokens.size() * sizeof(int32_t) + tok_history.size() * sizeof(int32_t) +
                       kv_mrope_pos.size() * sizeof(MropePos) + ple_conv_hist.size() * sizeof(float);
            for (const auto & v : ssm_conv_state) b += v.size() * sizeof(float);
            for (const auto & v : ssm_state) b += v.size() * sizeof(SsmElem);
            return b;
        }
    };

    void save_prefix_checkpoint(PrefixCheckpoint & ckpt, const std::vector<int32_t> & ids, uint64_t media_hash = 0) const {
        if (pos_ <= 0 || static_cast<int>(ids.size()) != pos_ || spec_recording_) return;
        if (vk_gpu_state_ahead_) const_cast<Qwen4ExpEngine *>(this)->flush_vk_decode_to_cpu();
        ckpt.pos = pos_;
        ckpt.rope_pos = rope_pos_;
        ckpt.ple_hist_pos = ple_hist_pos_;
        ckpt.media_hash = media_hash;
        ckpt.tokens = ids;
        ckpt.tok_history = tok_history_;
        ckpt.kv_mrope_pos = kv_mrope_pos_;
        ckpt.ple_conv_hist = ple_conv_hist_;
        const size_t nl = ssm_conv_state_.size();
        if (ckpt.ssm_conv_state.size() != nl) ckpt.ssm_conv_state.resize(nl);
        if (ckpt.ssm_state.size() != nl) ckpt.ssm_state.resize(nl);
        for (size_t l = 0; l < nl; ++l) {
            if (!ssm_conv_state_[l].empty()) {
                ckpt.ssm_conv_state[l].resize(ssm_conv_state_[l].size());
                std::memcpy(ckpt.ssm_conv_state[l].data(), ssm_conv_state_[l].data(),
                            ssm_conv_state_[l].size() * sizeof(float));
            } else {
                ckpt.ssm_conv_state[l].clear();
            }
            if (!ssm_state_[l].empty()) {
                ckpt.ssm_state[l].resize(ssm_state_[l].size());
                std::memcpy(ckpt.ssm_state[l].data(), ssm_state_[l].data(),
                            ssm_state_[l].size() * sizeof(SsmElem));
            } else {
                ckpt.ssm_state[l].clear();
            }
        }
    }

    void restore_prefix_checkpoint(const PrefixCheckpoint & ckpt) {
        if (!ckpt.valid()) return;
        pos_ = ckpt.pos;
        rope_pos_ = ckpt.rope_pos;
        kv_mrope_pos_ = ckpt.kv_mrope_pos;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        ple_hist_pos_ = ckpt.ple_hist_pos;
        tok_history_ = ckpt.tok_history;
        ple_conv_hist_ = ckpt.ple_conv_hist;
        const size_t nl = std::min(ssm_conv_state_.size(), ckpt.ssm_conv_state.size());
        for (size_t l = 0; l < nl; ++l) {
            if (!ckpt.ssm_conv_state[l].empty() &&
                ssm_conv_state_[l].size() == ckpt.ssm_conv_state[l].size()) {
                std::memcpy(ssm_conv_state_[l].data(), ckpt.ssm_conv_state[l].data(),
                            ckpt.ssm_conv_state[l].size() * sizeof(float));
            }
            if (!ckpt.ssm_state[l].empty() &&
                ssm_state_[l].size() == ckpt.ssm_state[l].size()) {
                std::memcpy(ssm_state_[l].data(), ckpt.ssm_state[l].data(),
                            ckpt.ssm_state[l].size() * sizeof(SsmElem));
            }
        }
        vk_gpu_state_ahead_ = false;
        vk_spec_verified_on_gpu_ = false;
        vk_kv_synced_pos_ = 0;
        if (vk_decode_active_) vk_decode_.mark_state_dirty();
    }

    // Explicit Speculative State Snapshot for full DeltaNet + PLE + KV position rollback!
    // (Use begin_spec_verify/commit_spec_verify or truncate_kv during spec_recording_ for zero-copy hot-loop rollback.)
    struct SpecSnapshot {
        int pos = 0;
        int rope_pos = 0;
        int ple_hist_pos = 0;
        std::vector<int32_t> tok_history;
        std::vector<MropePos> kv_mrope_pos;
        std::vector<std::vector<float>> ssm_conv_state;
        std::vector<std::vector<SsmElem>> ssm_state;
        std::vector<float> ple_conv_hist;
        std::vector<float> res_hc;
        std::vector<float> last_hidden;
        bool has_state = false;

        bool valid() const { return has_state; }
        void clear() {
            pos = 0; rope_pos = 0; ple_hist_pos = 0; has_state = false;
            tok_history.clear(); kv_mrope_pos.clear();
            ssm_conv_state.clear(); ssm_state.clear();
            ple_conv_hist.clear(); res_hc.clear(); last_hidden.clear();
        }
        size_t memory_bytes() const {
            size_t b = tok_history.size() * sizeof(int32_t) + kv_mrope_pos.size() * sizeof(MropePos) +
                       ple_conv_hist.size() * sizeof(float) + res_hc.size() * sizeof(float) +
                       last_hidden.size() * sizeof(float);
            for (const auto & v : ssm_conv_state) b += v.size() * sizeof(float);
            for (const auto & v : ssm_state) b += v.size() * sizeof(SsmElem);
            return b;
        }
    };

    void save_spec_state(SpecSnapshot & snap) const {
        if (vk_gpu_state_ahead_) const_cast<Qwen4ExpEngine *>(this)->flush_vk_decode_to_cpu();
        snap.pos = pos_;
        snap.rope_pos = rope_pos_;
        snap.ple_hist_pos = ple_hist_pos_;
        snap.tok_history = tok_history_;
        snap.kv_mrope_pos = kv_mrope_pos_;
        snap.ple_conv_hist = ple_conv_hist_;
        snap.res_hc = res_hc_;
        snap.last_hidden = last_hidden_;
        const size_t nl = ssm_conv_state_.size();
        if (snap.ssm_conv_state.size() != nl) snap.ssm_conv_state.resize(nl);
        if (snap.ssm_state.size() != nl) snap.ssm_state.resize(nl);
        for (size_t l = 0; l < nl; ++l) {
            snap.ssm_conv_state[l] = ssm_conv_state_[l];
            snap.ssm_state[l] = ssm_state_[l];
        }
        snap.has_state = true;
    }

    SpecSnapshot save_spec_state() const {
        SpecSnapshot snap;
        save_spec_state(snap);
        return snap;
    }

    void restore_spec_state(const SpecSnapshot & snap) {
        if (!snap.valid()) return;
        pos_ = snap.pos;
        rope_pos_ = snap.rope_pos;
        ple_hist_pos_ = snap.ple_hist_pos;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        tok_history_ = snap.tok_history;
        kv_mrope_pos_ = snap.kv_mrope_pos;
        ple_conv_hist_ = snap.ple_conv_hist;
        if (snap.res_hc.size() == res_hc_.size()) {
            std::memcpy(res_hc_.data(), snap.res_hc.data(), res_hc_.size() * sizeof(float));
        }
        if (snap.last_hidden.size() == last_hidden_.size()) {
            std::memcpy(last_hidden_.data(), snap.last_hidden.data(), last_hidden_.size() * sizeof(float));
        }
        const size_t nl = std::min(ssm_conv_state_.size(), snap.ssm_conv_state.size());
        for (size_t l = 0; l < nl; ++l) {
            if (!snap.ssm_conv_state[l].empty() &&
                ssm_conv_state_[l].size() == snap.ssm_conv_state[l].size()) {
                std::memcpy(ssm_conv_state_[l].data(), snap.ssm_conv_state[l].data(),
                            snap.ssm_conv_state[l].size() * sizeof(float));
            }
            if (!snap.ssm_state[l].empty() &&
                ssm_state_[l].size() == snap.ssm_state[l].size()) {
                std::memcpy(ssm_state_[l].data(), snap.ssm_state[l].data(),
                            snap.ssm_state[l].size() * sizeof(SsmElem));
            }
        }
        vk_gpu_state_ahead_ = false;
        vk_spec_verified_on_gpu_ = false;
        if (vk_decode_active_) vk_decode_.mark_state_dirty();
    }

    // Truncate KV cache / sequence position to `new_pos`.
    // When called during speculative verify (`spec_recording_`), commits `new_pos - spec_pos_` accepted
    // tokens in-place (zero-copy rollback of DeltaNet + PLE + KV to exact `new_pos`)!
    void truncate_kv(int new_pos) {
        if (spec_recording_) {
            const int n_acc = std::max(0, std::min(new_pos - spec_pos_, spec_B_));
            commit_spec_verify(n_acc);
            return;
        }
        if (vk_gpu_state_ahead_) flush_vk_decode_to_cpu();
        new_pos = std::max(0, std::min(new_pos, pos_));
        pos_ = new_pos;
        if (vk_kv_synced_pos_ > new_pos) vk_kv_synced_pos_ = new_pos;
        if (vk_decode_active_) vk_decode_.mark_state_dirty();
        if (!kv_mrope_pos_.empty()) {
            kv_mrope_pos_.resize(static_cast<size_t>(new_pos));
            rope_pos_ = (new_pos > 0) ? (kv_mrope_pos_.back().t + 1) : 0;
        } else {
            rope_pos_ = new_pos;
        }
        if (tok_history_.size() > static_cast<size_t>(new_pos)) {
            tok_history_.resize(static_cast<size_t>(new_pos));
        }
        if (use_mflash_kv_) kv_mflash_.truncate(pos_);
    }

    void restore_batch_step(int step_idx) {
        if (spec_recording_) commit_spec_verify(step_idx + 1);
    }

    KvDiskHeader build_kv_disk_header(uint32_t n_tokens, uint64_t media_hash = 0, bool include_logits = true) const {
        KvDiskHeader h {};
        std::memcpy(h.magic, kKvDiskMagic, 8);
        h.version           = kKvDiskVersion;
        h.arch_id           = kKvDiskArchQwen4;
        h.model_file_size   = model_file_size_;
        h.model_fingerprint = model_fingerprint_;
        h.media_hash        = media_hash;
        h.max_ctx           = static_cast<uint32_t>(opts_.max_ctx);
        h.n_tokens          = n_tokens;
        h.rope_pos          = static_cast<uint32_t>(rope_pos_);
        h.ple_hist_pos      = static_cast<uint32_t>(ple_hist_pos_);
        h.n_layer           = static_cast<uint32_t>(cfg_.n_layer);
        h.n_full            = static_cast<uint32_t>(kv_caches_.size());
        h.n_head_kv         = static_cast<uint32_t>(cfg_.n_head_kv);
        h.head_dim          = static_cast<uint32_t>(cfg_.n_head_dim);
        h.n_vocab           = static_cast<uint32_t>(cfg_.n_vocab);
        h.ssm_elem_bytes    = static_cast<uint32_t>(sizeof(SsmElem));
        h.kv_ram_hot_tokens = use_paged_kv_
            ? static_cast<uint32_t>(std::max(PagedKvStore::kPageSize,
                  opts_.kv_ram_hot_tokens > 0
                      ? std::min(opts_.max_ctx, opts_.kv_ram_hot_tokens)
                      : std::min(opts_.max_ctx, 8192)))
            : 0u;
        uint32_t fl = 0;
        if (opts_.kv_k8v4) fl |= kKvFlagK8V4;
        if (opts_.kv_binkv) fl |= kKvFlagBinKv;
        if (opts_.kv_binkv_q4) fl |= kKvFlagBinKvQ4;
        if (use_paged_kv_) fl |= kKvFlagPaged;
        if (opts_.kv_cold_q4) fl |= kKvFlagColdQ4;
        if (!kv_caches_.empty() && kv_caches_[0].sparse_idx) fl |= kKvFlagQsa;
        if (cfg_.has_ple) fl |= kKvFlagPle;
        if (!kv_mrope_pos_.empty()) fl |= kKvFlagMrope;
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
        if (vk_gpu_state_ahead_) const_cast<Qwen4ExpEngine *>(this)->flush_vk_decode_to_cpu();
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

        bool ok = wr(&hdr, sizeof(hdr), 1) && wr(tokens.data(), sizeof(int32_t), tokens.size());
        if (ok && (hdr.flags & kKvFlagMrope)) {
            const uint32_t n_mr = static_cast<uint32_t>(kv_mrope_pos_.size());
            ok = wr(&n_mr, sizeof(n_mr), 1) && wr(kv_mrope_pos_.data(), sizeof(MropePos), n_mr);
        }
        if (ok) {
            const uint32_t n_th = static_cast<uint32_t>(tok_history_.size());
            ok = wr(&n_th, sizeof(n_th), 1) && wr(tok_history_.data(), sizeof(int32_t), n_th);
        }
        if (ok && (hdr.flags & kKvFlagPle)) {
            const uint32_t n_ple = static_cast<uint32_t>(ple_conv_hist_.size());
            ok = wr(&n_ple, sizeof(n_ple), 1) && wr(ple_conv_hist_.data(), sizeof(float), n_ple);
        }
        for (int l = 0; ok && l < cfg_.n_layer; ++l) {
            const uint32_t c_len = static_cast<uint32_t>(ssm_conv_state_[static_cast<size_t>(l)].size());
            const uint32_t s_len = static_cast<uint32_t>(ssm_state_[static_cast<size_t>(l)].size());
            ok = wr(&c_len, sizeof(c_len), 1) &&
                 wr(ssm_conv_state_[static_cast<size_t>(l)].data(), sizeof(float), c_len) &&
                 wr(&s_len, sizeof(s_len), 1) &&
                 wr(ssm_state_[static_cast<size_t>(l)].data(), sizeof(SsmElem), s_len);
        }
        if (ok) {
            if (use_paged_kv_) {
                ok = kv_paged_.save_active(fp, pos_);
            } else if (use_mflash_kv_) {
                ok = kv_mflash_.save_active_token_major(fp, pos_);
            } else {
                for (const auto & kv : kv_caches_) {
                    const size_t n_blks = static_cast<size_t>(pos_) * static_cast<size_t>(kv.n_kv) * static_cast<size_t>(kv.n_blk);
                    ok = ok && wr(kv.k.data(), sizeof(BlockQ8_0), n_blks);
                    if (kv.v_q4) ok = ok && wr(kv.v4.data(), sizeof(BlockQ4_0), n_blks);
                    else         ok = ok && wr(kv.v.data(), sizeof(BlockQ8_0), n_blks);
                    if (!ok) break;
                }
            }
        }
        for (const auto & kv : kv_caches_) {
            if (!ok) break;
            if (kv.binkv.enabled()) {
                for (int hk = 0; ok && hk < kv.binkv.n_kv; ++hk) {
                    ok = wr(kv.binkv.bits[static_cast<size_t>(hk)].data(), sizeof(uint64_t),
                            static_cast<size_t>(pos_) * static_cast<size_t>(kv.binkv.n_words)) &&
                         wr(kv.binkv.meta[static_cast<size_t>(hk)].data(), sizeof(BinKvMeta),
                            static_cast<size_t>(pos_));
                }
            }
            if (ok && kv.sparse_idx) {
                const size_t n_raw = static_cast<size_t>(pos_) * KvCacheQ8::kQsaNb;
                const size_t n_win = static_cast<size_t>(pos_ / KvCacheQ8::kQsaComp) * KvCacheQ8::kQsaNb;
                ok = wr(kv.idx_k_raw.data(), sizeof(BlockQ8_0), n_raw) &&
                     wr(kv.idx_k_q8.data(), sizeof(BlockQ8_0), n_win);
            }
        }
        if (ok && (hdr.flags & kKvFlagLogits)) {
            const uint32_t rh_len = static_cast<uint32_t>(res_hc_.size());
            const uint32_t lh_len = static_cast<uint32_t>(last_hidden_.size());
            ok = wr(logits_.data(), sizeof(float), static_cast<size_t>(cfg_.n_vocab)) &&
                 wr(&rh_len, sizeof(rh_len), 1) && wr(res_hc_.data(), sizeof(float), rh_len) &&
                 wr(&lh_len, sizeof(lh_len), 1) && wr(last_hidden_.data(), sizeof(float), lh_len);
        }
        if (ok) ok = (std::fflush(fp) == 0 && std::ferror(fp) == 0);
        const long long end_off = ok ? static_cast<long long>(::ftello(fp)) : 0LL;
        if (fc.close() != 0) ok = false;
        if (!ok || ::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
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
            kKvFlagK8V4 | kKvFlagBinKv | kKvFlagBinKvQ4 | kKvFlagPaged |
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
            static_cast<int>(hdr.n_tokens) > opts_.max_ctx) {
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
        bool ok = true;
        kv_mrope_pos_.clear();
        if (hdr.flags & kKvFlagMrope) {
            uint32_t n_mr = 0;
            ok = rd(&n_mr, sizeof(n_mr), 1) && static_cast<int>(n_mr) <= opts_.max_ctx;
            if (ok) {
                kv_mrope_pos_.resize(n_mr);
                ok = rd(kv_mrope_pos_.data(), sizeof(MropePos), n_mr);
            }
        }
        if (ok) {
            uint32_t n_th = 0;
            ok = rd(&n_th, sizeof(n_th), 1) && static_cast<int>(n_th) <= opts_.max_ctx;
            if (ok) {
                tok_history_.resize(n_th);
                ok = rd(tok_history_.data(), sizeof(int32_t), n_th);
            }
        }
        if (ok && (hdr.flags & kKvFlagPle)) {
            uint32_t n_ple = 0;
            ok = rd(&n_ple, sizeof(n_ple), 1) && n_ple == ple_conv_hist_.size();
            if (ok) ok = rd(ple_conv_hist_.data(), sizeof(float), n_ple);
        }
        for (int l = 0; ok && l < cfg_.n_layer; ++l) {
            uint32_t c_len = 0, s_len = 0;
            ok = rd(&c_len, sizeof(c_len), 1) &&
                 c_len == ssm_conv_state_[static_cast<size_t>(l)].size() &&
                 rd(ssm_conv_state_[static_cast<size_t>(l)].data(), sizeof(float), c_len) &&
                 rd(&s_len, sizeof(s_len), 1) &&
                 s_len == ssm_state_[static_cast<size_t>(l)].size() &&
                 rd(ssm_state_[static_cast<size_t>(l)].data(), sizeof(SsmElem), s_len);
        }
        if (ok) {
            ensure_kv_capacity(n_tok);
            if (use_paged_kv_) {
                ok = kv_paged_.restore_active(fp, n_tok);
            } else if (use_mflash_kv_) {
                ok = kv_mflash_.restore_active_token_major(fp, n_tok);
            } else {
                for (auto & kv : kv_caches_) {
                    const size_t n_blks = static_cast<size_t>(n_tok) * static_cast<size_t>(kv.n_kv) * static_cast<size_t>(kv.n_blk);
                    ok = ok && rd(kv.k.data(), sizeof(BlockQ8_0), n_blks);
                    if (kv.v_q4) ok = ok && rd(kv.v4.data(), sizeof(BlockQ4_0), n_blks);
                    else         ok = ok && rd(kv.v.data(), sizeof(BlockQ8_0), n_blks);
                    if (!ok) break;
                }
            }
        }
        for (auto & kv : kv_caches_) {
            if (!ok) break;
            if (kv.binkv.enabled()) {
                for (int hk = 0; ok && hk < kv.binkv.n_kv; ++hk) {
                    ok = rd(kv.binkv.bits[static_cast<size_t>(hk)].data(), sizeof(uint64_t),
                            static_cast<size_t>(n_tok) * static_cast<size_t>(kv.binkv.n_words)) &&
                         rd(kv.binkv.meta[static_cast<size_t>(hk)].data(), sizeof(BinKvMeta),
                            static_cast<size_t>(n_tok));
                }
            }
            if (ok && kv.sparse_idx) {
                const size_t n_raw = static_cast<size_t>(n_tok) * KvCacheQ8::kQsaNb;
                const size_t n_win = static_cast<size_t>(n_tok / KvCacheQ8::kQsaComp) * KvCacheQ8::kQsaNb;
                ok = rd(kv.idx_k_raw.data(), sizeof(BlockQ8_0), n_raw) &&
                     rd(kv.idx_k_q8.data(), sizeof(BlockQ8_0), n_win);
            }
        }
        bool got_logits = false;
        if (ok && (hdr.flags & kKvFlagLogits)) {
            uint32_t rh_len = 0, lh_len = 0;
            ok = rd(logits_.data(), sizeof(float), static_cast<size_t>(cfg_.n_vocab)) &&
                 rd(&rh_len, sizeof(rh_len), 1) && rh_len == res_hc_.size() &&
                 rd(res_hc_.data(), sizeof(float), rh_len) &&
                 rd(&lh_len, sizeof(lh_len), 1) && lh_len == last_hidden_.size() &&
                 rd(last_hidden_.data(), sizeof(float), lh_len);
            if (ok) got_logits = true;
        }
        fc.close();
        if (!ok) {
            reset_state();
            return false;
        }
        pos_ = n_tok;
        rope_pos_ = static_cast<int>(hdr.rope_pos);
        ple_hist_pos_ = static_cast<int>(hdr.ple_hist_pos);
        spec_recording_ = false;
        spec_tree_mode_ = false;
        vk_gpu_state_ahead_ = false;
        vk_spec_verified_on_gpu_ = false;
        vk_kv_synced_pos_ = 0;
        if (vk_decode_active_) vk_decode_.mark_state_dirty();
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
        const std::string path = kv_disk_make_path(dir, kKvDiskArchQwen4, model_fingerprint_,
                                                   static_cast<uint32_t>(pos_), th);
        uint64_t fbytes = 0;
        if (!save_kv_disk_file(path, tokens, media_hash, &fbytes)) return res;
        kv_disk_prune_lru(dir, kKvDiskDefaultMaxFiles, kKvDiskDefaultMaxBytes, path);
        res.ok = true;
        res.saved_tokens = tokens.size();
        res.file_bytes = fbytes;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res.path = path;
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
        if (!kv_disk_find_best_candidate(dir, expect, static_cast<uint32_t>(opts_.max_ctx),
                                         prompt_ids, min_tokens, min_beat_ram,
                                         /*require_full_checkpoint_match=*/true, cand)) {
            return res;
        }
        const auto t0 = std::chrono::steady_clock::now();
        bool exact_lg = false;
        uint64_t fbytes = cand.file_bytes;
        std::vector<int32_t> restored_toks;
        if (!restore_kv_disk_file(cand.path, restored_toks, media_hash, &exact_lg, &fbytes)) {
            return res;
        }
        kv_disk_touch(cand.path);
        res.ok = true;
        res.restored_tokens = restored_toks.size();
        res.exact_logits_restored = exact_lg && (restored_toks.size() == prompt_ids.size());
        res.file_bytes = fbytes;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res.path = cand.path;
        out_cached_tokens = std::move(restored_toks);
        std::fprintf(stderr, "[kv-disk] restored %zu tokens in %.1f ms (%.1f MiB)\n",
                     res.restored_tokens, res.elapsed_ms, static_cast<double>(res.file_bytes) / 1048576.0);
        std::fflush(stderr);
        return res;
    }

    bool save_slot(const std::string & path, const std::vector<int32_t> & tokens) const {
        return save_kv_disk_file(path, tokens, 0ULL, nullptr);
    }
    bool restore_slot(const std::string & path, std::vector<int32_t> & tokens) {
        return restore_kv_disk_file(path, tokens, 0ULL, nullptr, nullptr);
    }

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

    // Dynamic/Lazy KV Cache Growth (8K -> 16K -> 32K -> 64K -> 128K -> max_ctx):
    // Automatically shrinks QuantaExpertPool RssAnon before doubling KV capacity so total RAM stays flat!
    void ensure_kv_capacity(int needed_tokens) {
        if (kv_caches_.empty() || needed_tokens <= kv_caches_[0].cap_ctx) return;
        const int old_cap = kv_caches_[0].cap_ctx;
        int new_cap = std::max(1, old_cap);
        while (new_cap < needed_tokens && new_cap < opts_.max_ctx) {
            new_cap = std::min(opts_.max_ctx, new_cap * 2);
        }
        if (new_cap <= old_cap) return;
        uint64_t delta_bytes = 0u;
        for (const auto & kv : kv_caches_) {
            delta_bytes += static_cast<uint64_t>(kv.delta_bytes_for(new_cap));
        }
        if (quanta_pool_.active() && delta_bytes > 0u) {
            quanta_pool_.shrink_bytes(delta_bytes);
        }
        for (auto & kv : kv_caches_) {
            kv.grow_to(new_cap);
        }
        publish_kv_ram_bytes();
        std::fprintf(stderr, "[kv-grow] qwen4 KV %d -> %d / %d (+%.1f MiB, total=%.1f MiB)\n",
                     old_cap, new_cap, opts_.max_ctx,
                     static_cast<double>(delta_bytes) / 1048576.0,
                     static_cast<double>(kv_ram_bytes()) / 1048576.0);
        std::fflush(stderr);
    }

    int32_t argmax_vec(const std::vector<float> & v) const {
        return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
    }
    int32_t argmax_logit() const { return argmax_vec(logits_); }

    // Ultra-fast single-token decode step (Zero-LUT Q2_0/Q1_0 NEON + Fused Single-Pass DeltaNet + Zero-RAM pread PLE!)
    void step(int32_t token_id, bool compute_logits = true) {
        struct PreloadPauseGuard {
            qc::tarkh::TarkhFile & f;
            bool active;
            PreloadPauseGuard(qc::tarkh::TarkhFile & file, bool en) : f(file), active(en) { if (active) f.pause_preload(); }
            ~PreloadPauseGuard() { if (active) f.resume_preload(); }
        } preload_guard(tarkh_file_, tarkh_mode_);
        if (pos_ >= opts_.max_ctx) {
            throw std::runtime_error("Qwen4ExpEngine::step: context length exceeded max_ctx");
        }
        ensure_kv_capacity(pos_ + 1);
        using Clock = std::chrono::steady_clock;
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;

        // Tarkh v2.1 Sprint-3A: 1-Submit Full-40L Vulkan 1.2 BDA+DP4A GPU Decode (B=1)
        if (can_use_vk_decode(1, /*is_spec=*/false)) {
            if (vk_decode_.state_dirty()) sync_vk_decode_from_cpu();
            read_tok_embd(token_id, buf_emb_.data());
            for (int c = 0; c < HC; ++c) {
                std::memcpy(res_hc_.data() + c * H, buf_emb_.data(), H * sizeof(float));
            }
            if (cfg_.has_ple) {
                pool_->begin_active();
                read_ple_embedding_tarkh(token_id, ple_emb_.data());
                pool_->end_active();
            }
            tok_history_.push_back(token_id);
            if (!kv_mrope_pos_.empty()) {
                if (static_cast<int>(kv_mrope_pos_.size()) <= pos_) kv_mrope_pos_.resize(static_cast<size_t>(pos_ + 1));
                const int32_t rp = static_cast<int32_t>(rope_pos_);
                kv_mrope_pos_[static_cast<size_t>(pos_)] = {rp, rp, rp};
            }
            const int base_K = (opts_.override_k > 0) ? std::min(opts_.override_k, cfg_.n_expert)
                                                      : std::min(cfg_.n_expert_used, cfg_.n_expert);
            qc::Qwen4VkDecode::RunParams rp {};
            rp.B = 1;
            rp.pos0 = pos_;
            rp.rope_pos0 = rope_pos_;
            rp.ple_hist_pos0 = ple_hist_pos_;
            rp.moe_k = base_K;
            rp.moe_eq4 = opts_.moe_eq4;
            rp.moe_spec_budget = 0;
            rp.spec_read_only = false;
            rp.compute_logits = compute_logits;
            rp.stop_after_layer = vk_debug_stop_layer_;

            if (vk_decode_.run_forward(rp, res_hc_.data(), cfg_.has_ple ? ple_emb_.data() : nullptr,
                                       res_hc_.data(), last_hidden_.data(),
                                       compute_logits ? logits_.data() : nullptr,
                                       (df2_n_taps_ > 0) ? last_tap_.data() : nullptr)) {
                prof_.tokens += 1;
                pos_ += 1;
                rope_pos_ += 1;
                if (cfg_.has_ple) ple_hist_pos_ += 1;
                vk_gpu_state_ahead_ = true;
                return;
            }
            // Fallback cleanly to CPU if GPU dispatch ever fails
            vk_decode_active_ = false;
            tok_history_.pop_back();
        }

        if (vk_gpu_state_ahead_) flush_vk_decode_to_cpu();
        pool_->begin_active();

        // 1. Token embedding (via lazy pread() + EmbdRowCache -> -250 MiB RssFile) -> broadcast across HC streams
        read_tok_embd(token_id, buf_emb_.data());
        for (int c = 0; c < HC; ++c) {
            std::memcpy(res_hc_.data() + c * H, buf_emb_.data(), H * sizeof(float));
        }

        // Precompute PLE row indices & direct pread() from flash (0 MB RAM!)
        if (cfg_.has_ple) {
            if (tarkh_mode_) read_ple_embedding_tarkh(token_id, ple_emb_.data());
            else            read_ple_embedding_pread(token_id, ple_emb_.data());
        }
        tok_history_.push_back(token_id);
        if (!kv_mrope_pos_.empty()) {
            if (static_cast<int>(kv_mrope_pos_.size()) <= pos_) {
                kv_mrope_pos_.resize(static_cast<size_t>(pos_ + 1));
            }
            const int32_t rp = static_cast<int32_t>(rope_pos_);
            kv_mrope_pos_[static_cast<size_t>(pos_)] = {rp, rp, rp};
        }

        // 2. 40 Layers (30 Gated DeltaNet + 10 Full GQA Attention)
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & ly = layers_[l];
            if (ly.is_ple && cfg_.has_ple) {
                if (tarkh_mode_) run_ple_block_tarkh(ly, ple_emb_.data(), res_hc_.data());
                else            run_ple_block(ly, ple_emb_.data(), res_hc_.data());
            }

            // Attention Hyper-Connection pre-mix
            auto t0 = Clock::now();
            float attn_inj[8];
            if (tarkh_mode_) {
                run_hc_mix_tarkh(res_hc_.data(), ly.f_hc_attn_norm.data(), ly.f_hc_attn_down,
                                &ly.f_hc_attn_inject, ly.f_hc_attn_up, cur_.data(), attn_inj);
            } else {
                run_hc_mix(res_hc_.data(), ly.hc_attn_norm, ly.hc_attn_down_inject, ly.hc_attn_down,
                           ly.hc_attn_inject, ly.hc_attn_up, cur_.data(), attn_inj);
            }
            prof_.ctrl_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                std::memcpy(last_tap_.data() + static_cast<size_t>(df2_tap_slot_[l]) * H, cur_.data(), static_cast<size_t>(H) * sizeof(float));
            }

            // Token Mixer
            auto t1 = Clock::now();
            if (ly.is_recr) {
                if (tarkh_mode_) run_deltanet_step_tarkh(l, ly, cur_.data(), block_out_.data());
                else            run_deltanet_step(l, ly, cur_.data(), block_out_.data());
            } else {
                run_full_attn_step(l, ly, cur_.data(), block_out_.data());
            }
            prof_.attn_core_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();

            // Attention Hyper-Connection combine
            hc_combine_inplace(res_hc_.data(), block_out_.data(), attn_inj);

            // MoE Hyper-Connection pre-mix
            auto t2 = Clock::now();
            float ffn_inj[8];
            if (tarkh_mode_) {
                run_hc_mix_tarkh(res_hc_.data(), ly.f_hc_ffn_norm.data(), ly.f_hc_ffn_down,
                                &ly.f_hc_ffn_inject, ly.f_hc_ffn_up, cur_.data(), ffn_inj);
            } else {
                run_hc_mix(res_hc_.data(), ly.hc_ffn_norm, ly.hc_ffn_down_inject, ly.hc_ffn_down,
                           ly.hc_ffn_inject, ly.hc_ffn_up, cur_.data(), ffn_inj);
            }
            prof_.ctrl_ms += std::chrono::duration<double, std::milli>(Clock::now() - t2).count();

            // MoE + Shared Expert (with optional RssAnon LRU Slab Cache + Async Flash Prefetch!)
            if (tarkh_mode_) {
                run_moe_step_tarkh(l, ly, cur_.data(), block_out_.data());
            } else {
                const int next_pf_l = (exp_cache_.enabled() && l + 1 < cfg_.n_layer) ? (l + 1) : -1;
                run_moe_step(l, ly, cur_.data(), block_out_.data(), next_pf_l);
            }

            // MoE Hyper-Connection combine
            hc_combine_inplace(res_hc_.data(), block_out_.data(), ffn_inj);
            if (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                float * dst = last_tap_.data() + static_cast<size_t>(df2_tap_slot_[l]) * H;
                const float inv_hc = 1.0f / static_cast<float>(HC);
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < HC; ++c) s += res_hc_[static_cast<size_t>(c) * H + i];
                    dst[i] = s * inv_hc;
                }
            }
            if (vk_debug_stop_layer_ == l) {
                pos_ += 1;
                rope_pos_ += 1;
                pool_->end_active();
                return;
            }
        }

        // 3. Final HC Head + LM Head (supports optional Two-Stage Hot-32K fast path via --hot-head-tau!)
        auto t_h = Clock::now();
        if (tarkh_mode_) {
            if (tarkh_has_hc_head_) {
                run_hc_mix_tarkh(res_hc_.data(), tarkh_hc_head_norm_.data(), tarkh_hc_head_down_,
                                nullptr, tarkh_hc_head_up_, last_hidden_.data(), nullptr);
            } else {
                rmsnorm_1d(res_hc_.data(), tarkh_final_norm_.data(), last_hidden_.data(), H, cfg_.rms_eps);
            }
            if (compute_logits) {
                compute_lm_head_tarkh(last_hidden_.data(), logits_.data());
            }
        } else {
            run_hc_mix(res_hc_.data(), hc_head_norm_, nullptr, hc_head_down_, nullptr, hc_head_up_, last_hidden_.data(), nullptr);
            if (compute_logits) {
                compute_lm_head(last_hidden_.data(), logits_.data());
            }
        }
        prof_.lm_head_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_h).count();
        prof_.tokens += 1;
        pos_ += 1;
        rope_pos_ += 1;
        pool_->end_active();
        if (use_mflash_kv_ && ((++mflash_decode_steps_ & 127) == 0)) {
            kv_mflash_.print_summary(/*force=*/false);
        }
    }

    // Ultra-Fast Batched Prefill (Token-Sorted Grouped MoE GEMM using ARMv8.6 i8mm SMMLA!)
    void step_batch(const int32_t * tokens, int n_tokens, int logits_from = -1, bool save_all_res_hc = false) {
        struct PreloadPauseGuard {
            qc::tarkh::TarkhFile & f;
            bool active;
            PreloadPauseGuard(qc::tarkh::TarkhFile & file, bool en) : f(file), active(en) { if (active) f.pause_preload(); }
            ~PreloadPauseGuard() { if (active) f.resume_preload(); }
        } preload_guard(tarkh_file_, tarkh_mode_);
        step_batch_impl(tokens, n_tokens, logits_from, save_all_res_hc, nullptr, nullptr, -1);
    }

    // Native Multimodal Batched Prefill: injects ViT embeddings at <|image_pad|> spans (broadcast across HC streams,
    // while PLE hashes <|image_pad|> identically to HF/llama.cpp) and applies exact 3D Interleaved M-RoPE (IMRoPE)!
    void step_batch_mm(const int32_t * tokens, int n_tokens, const std::vector<ImageSpan> & images,
                       int logits_from = -1, bool save_all_res_hc = false) {
        if (images.empty()) {
            step_batch(tokens, n_tokens, logits_from, save_all_res_hc);
            return;
        }
        if (n_tokens <= 0) return;

        std::vector<ImageSpan> sorted = images;
        std::sort(sorted.begin(), sorted.end(), [](const ImageSpan & a, const ImageSpan & b) {
            return a.start_idx < b.start_idx;
        });

        std::vector<const float *> emb_override(static_cast<size_t>(n_tokens), nullptr);
        std::vector<MropePos> mrope_all(static_cast<size_t>(n_tokens));
        const int H = cfg_.n_embd;
        int32_t cur_rp = static_cast<int32_t>(rope_pos_);
        size_t img_i = 0;
        for (int i = 0; i < n_tokens; ) {
            while (img_i < sorted.size() && sorted[img_i].start_idx < i) ++img_i;
            if (img_i < sorted.size() && sorted[img_i].start_idx == i) {
                const auto & sp = sorted[img_i];
                const int n_img = sp.n_tokens();
                if (n_img > 0 && sp.embd != nullptr && i + n_img <= n_tokens) {
                    const int gw = std::max(1, sp.grid_w);
                    for (int k = 0; k < n_img; ++k) {
                        const int row = k / gw;
                        const int col = k % gw;
                        emb_override[static_cast<size_t>(i + k)] = sp.embd + static_cast<size_t>(k) * H;
                        mrope_all[static_cast<size_t>(i + k)] = {cur_rp, cur_rp + row, cur_rp + col};
                    }
                    cur_rp += std::max({sp.grid_t, sp.grid_h, sp.grid_w});
                    i += n_img;
                    ++img_i;
                    continue;
                }
                ++img_i;
            }
            mrope_all[static_cast<size_t>(i)] = {cur_rp, cur_rp, cur_rp};
            cur_rp += 1;
            ++i;
        }

        // Lazily initialize kv_mrope_pos_ for any prior text tokens so QSA indexer & future steps stay exact
        if (kv_mrope_pos_.size() < static_cast<size_t>(pos_)) {
            kv_mrope_pos_.resize(static_cast<size_t>(pos_));
            for (int p = 0; p < pos_; ++p) kv_mrope_pos_[static_cast<size_t>(p)] = {p, p, p};
        }
        kv_mrope_pos_.resize(static_cast<size_t>(pos_ + n_tokens));
        for (int i = 0; i < n_tokens; ++i) {
            kv_mrope_pos_[static_cast<size_t>(pos_ + i)] = mrope_all[static_cast<size_t>(i)];
        }

        step_batch_impl(tokens, n_tokens, logits_from, save_all_res_hc,
                        emb_override.data(), mrope_all.data(), static_cast<int>(cur_rp));
    }

private:
    void step_batch_impl(const int32_t * tokens, int n_tokens, int logits_from, bool save_all_res_hc,
                         const float * const * emb_override, const MropePos * mrope_pos, int next_rope_pos) {
        if (n_tokens <= 0) return;
        if (pos_ + n_tokens > opts_.max_ctx) {
            throw std::runtime_error("Qwen4ExpEngine::step_batch: context length exceeded max_ctx");
        }
        ensure_kv_capacity(pos_ + n_tokens);
        if (logits_from < 0) logits_from = n_tokens - 1;
        if (n_tokens == 1 && !spec_recording_ && !emb_override && !mrope_pos) {
            step(tokens[0], logits_from == 0);
            if (batch_logits_.size() < 1) batch_logits_.resize(1);
            if (batch_hidden_.size() < 1) batch_hidden_.resize(1);
            if (batch_res_hc_.size() < 1) batch_res_hc_.resize(1);
            if (logits_from == 0) {
                batch_logits_[0].resize(logits_.size());
                std::memcpy(batch_logits_[0].data(), logits_.data(), logits_.size() * sizeof(float));
            }
            batch_hidden_[0].resize(last_hidden_.size());
            std::memcpy(batch_hidden_[0].data(), last_hidden_.data(), last_hidden_.size() * sizeof(float));
            batch_res_hc_[0].resize(res_hc_.size());
            std::memcpy(batch_res_hc_[0].data(), res_hc_.data(), res_hc_.size() * sizeof(float));
            if (df2_n_taps_ > 0) {
                batch_taps_.resize(last_tap_.size());
                std::memcpy(batch_taps_.data(), last_tap_.data(), last_tap_.size() * sizeof(float));
            }
            return;
        }

        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;

        // Tarkh v2.1 Sprint-3A: 1-Submit Full-40L Vulkan 1.2 BDA+DP4A GPU Decode / Spec Verify (B=1..8)!
        if (!emb_override && !mrope_pos && !spec_tree_mode_ &&
            can_use_vk_decode(n_tokens, spec_recording_)) {
            if (vk_decode_.state_dirty()) sync_vk_decode_from_cpu();
            const int B = n_tokens;
            ba_.ensure(B, cfg_, pool_->n_threads(), tarkh_mode_);
            if (batch_logits_.size() < static_cast<size_t>(B)) batch_logits_.resize(static_cast<size_t>(B));
            if (batch_hidden_.size() < static_cast<size_t>(B)) batch_hidden_.resize(static_cast<size_t>(B));
            if (batch_res_hc_.size() < static_cast<size_t>(B)) batch_res_hc_.resize(static_cast<size_t>(B));
            if (df2_n_taps_ > 0) {
                const size_t need = static_cast<size_t>(B) * static_cast<size_t>(df2_n_taps_) * H;
                if (batch_taps_.size() < need) batch_taps_.resize(need);
            }

            float * res_b = ba_.res_b.data();
            float * ple_b = ba_.ple_b.data();
            const size_t hist_base = tok_history_.size();
            for (int t = 0; t < B; ++t) {
                read_tok_embd(tokens[t], buf_emb_.data());
                for (int c = 0; c < HC; ++c) {
                    std::memcpy(res_b + static_cast<size_t>(t) * HC_DIM + c * H, buf_emb_.data(), H * sizeof(float));
                }
                tok_history_.push_back(tokens[t]);
            }
            if (!kv_mrope_pos_.empty()) {
                if (static_cast<int>(kv_mrope_pos_.size()) < pos_ + B) kv_mrope_pos_.resize(static_cast<size_t>(pos_ + B));
                for (int t = 0; t < B; ++t) {
                    const int32_t rp = static_cast<int32_t>(rope_pos_ + t);
                    kv_mrope_pos_[static_cast<size_t>(pos_ + t)] = {rp, rp, rp};
                }
            }
            if (cfg_.has_ple) {
                pool_->begin_active();
                read_ple_batch_tarkh(tokens, B, hist_base, ple_b);
                pool_->end_active();
            }

            const int base_K = (opts_.override_k > 0) ? std::min(opts_.override_k, cfg_.n_expert)
                                                      : std::min(cfg_.n_expert_used, cfg_.n_expert);
            const int eff_bud = (opts_.moe_spec_budget > 0) ? opts_.moe_spec_budget
                              : ((opts_.moe_spec_budget == 0) ? 14 : 0);
            const bool want_logits = (logits_from < B);
            if (want_logits && vk_batch_logits_flat_.size() < static_cast<size_t>(B) * cfg_.n_vocab) {
                vk_batch_logits_flat_.resize(static_cast<size_t>(B) * cfg_.n_vocab);
            }
            if (vk_batch_hid_flat_.size() < static_cast<size_t>(B) * H) {
                vk_batch_hid_flat_.resize(static_cast<size_t>(B) * H);
            }

            qc::Qwen4VkDecode::RunParams rp {};
            rp.B = B;
            rp.pos0 = pos_;
            rp.rope_pos0 = rope_pos_;
            rp.ple_hist_pos0 = ple_hist_pos_;
            rp.moe_k = base_K;
            rp.moe_k_min = std::max(3, opts_.moe_k_min);
            rp.moe_eq4 = opts_.moe_eq4;
            rp.moe_spec_budget = spec_recording_ ? eff_bud : 0;
            rp.spec_read_only = spec_recording_;
            rp.compute_logits = want_logits;
            rp.stop_after_layer = vk_debug_stop_layer_;

            if (vk_decode_.run_forward(rp, res_b, cfg_.has_ple ? ple_b : nullptr,
                                       res_b, vk_batch_hid_flat_.data(),
                                       want_logits ? vk_batch_logits_flat_.data() : nullptr,
                                       (df2_n_taps_ > 0) ? batch_taps_.data() : nullptr)) {
                for (int t = 0; t < B; ++t) {
                    if (save_all_res_hc || t >= logits_from || t == B - 1) {
                        batch_res_hc_[t].assign(res_b + static_cast<size_t>(t) * HC_DIM,
                                                res_b + static_cast<size_t>(t + 1) * HC_DIM);
                    }
                    batch_hidden_[t].assign(vk_batch_hid_flat_.data() + static_cast<size_t>(t) * H,
                                            vk_batch_hid_flat_.data() + static_cast<size_t>(t + 1) * H);
                    if (want_logits && t >= logits_from) {
                        batch_logits_[t].assign(vk_batch_logits_flat_.data() + static_cast<size_t>(t) * cfg_.n_vocab,
                                                vk_batch_logits_flat_.data() + static_cast<size_t>(t + 1) * cfg_.n_vocab);
                    }
                }
                std::memcpy(res_hc_.data(), res_b + static_cast<size_t>(B - 1) * HC_DIM, static_cast<size_t>(HC_DIM) * 4u);
                std::memcpy(last_hidden_.data(), vk_batch_hid_flat_.data() + static_cast<size_t>(B - 1) * H, static_cast<size_t>(H) * 4u);
                if (want_logits) {
                    std::memcpy(logits_.data(), vk_batch_logits_flat_.data() + static_cast<size_t>(B - 1) * cfg_.n_vocab,
                                static_cast<size_t>(cfg_.n_vocab) * 4u);
                }
                if (df2_n_taps_ > 0) {
                    std::memcpy(last_tap_.data(),
                                batch_taps_.data() + static_cast<size_t>(B - 1) * df2_n_taps_ * H,
                                static_cast<size_t>(df2_n_taps_) * H * 4u);
                }
                pos_ += B;
                rope_pos_ += B;
                if (spec_recording_) {
                    vk_spec_verified_on_gpu_ = true;
                } else {
                    if (cfg_.has_ple) ple_hist_pos_ += B;
                    vk_gpu_state_ahead_ = true;
                }
                return;
            }
            vk_decode_active_ = false;
            tok_history_.resize(hist_base);
        }

        if (vk_gpu_state_ahead_) flush_vk_decode_to_cpu();

        // During speculative verification, never split across chunks so spec_rec_* covers all n_tokens cleanly!
        // Wave 15 / v2.0.3: B=512 MoE prefill chunks in TARKH mode cut 256E UFS scans in half and double m_e (8 -> 16)!
        const int env_prefill_ch = qc::read_tarkh_prefill_chunk_env(64, 1024);
        int max_prefill_chunk = 256;
        if (env_prefill_ch > 0) {
            max_prefill_chunk = env_prefill_ch;
        } else if (tarkh_mode_) {
            const int64_t avail_mib = read_linux_mem_avail_mib();
            max_prefill_chunk = (n_tokens >= 384 && (avail_mib <= 0 || avail_mib >= 1200)) ? 512 : 256;
        } else {
            const bool tight_ram = (opts_.expert_cache_mib > 0 && opts_.expert_cache_mib < 2200);
            max_prefill_chunk = tight_ram ? 128 : ((n_tokens >= 192) ? 256 : 128);
        }
        const int CHUNK = spec_recording_ ? n_tokens : max_prefill_chunk;
        ba_.ensure(std::min(n_tokens, CHUNK), cfg_, pool_->n_threads(), tarkh_mode_);
        pool_->begin_active();

        if (batch_logits_.size() < static_cast<size_t>(n_tokens)) batch_logits_.resize(static_cast<size_t>(n_tokens));
        if (batch_hidden_.size() < static_cast<size_t>(n_tokens)) batch_hidden_.resize(static_cast<size_t>(n_tokens));
        if (batch_res_hc_.size() < static_cast<size_t>(n_tokens)) batch_res_hc_.resize(static_cast<size_t>(n_tokens));
        if (df2_n_taps_ > 0) {
            const size_t need = static_cast<size_t>(n_tokens) * static_cast<size_t>(df2_n_taps_) * H;
            if (batch_taps_.size() < need) batch_taps_.resize(need);
        }

        for (int b0 = 0; b0 < n_tokens; b0 += CHUNK) {
            const int B = std::min(CHUNK, n_tokens - b0);
            const bool is_prefill_chunk = (!spec_recording_ && !spec_tree_mode_ && B >= 32);
            const bool is_last_prefill_chunk = is_prefill_chunk && (b0 + B >= n_tokens) && (logits_from < n_tokens);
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
                    prefill_mem_free_mib_ = read_linux_mem_free_mib();
                    const double avail_bytes = (mem_avail_mib > 0) ? (static_cast<double>(mem_avail_mib) * 1048576.0) : 0.0;
                    const bool auto_elig = tarkh_mode_ && (avail_bytes > 0.0) &&
                        (static_cast<double>(tarkh_file_bytes_ + kv_ram_bytes()) > 0.85 * avail_bytes);
                    // Linux/Android kswapd intentionally keeps MemFree ~60-120 MiB while holding gigabytes
                    // in clean reclaimable page cache (MemAvailable). On 12 GB Android (~11.1 GiB MemTotal),
                    // kswapd begins blind LRU eviction around ~7.1 GiB (~64% MemTotal). Proactively evict
                    // ONLY cold-tail routed experts once VmRSS >= 60% MemTotal (or MemAvailable < 1800 MiB)
                    // so short/medium prompts run at full 60+ t/s with zero eviction AND long prompts never
                    // hit the blind kswapd LRU cliff!
                    const int64_t rss_now_mib = read_linux_self_rss_mib();
                    // Compute dynamic kswapd-safe RSS cap from MemAvailable-at-load (avoids premature
                    // 60% MemTotal eviction when 7+ GiB is free, while protecting dirty phones & 128K KV!).
                    const int64_t tot_cap_mib = (mem_tot_mib > 0) ? (mem_tot_mib * 67 / 100) : -1;
                    const int64_t rss_cap_mib = (mem_avail_at_load_mib_ > 1200)
                        ? ((tot_cap_mib > 0) ? std::min<int64_t>(mem_avail_at_load_mib_ - 350, tot_cap_mib) : (mem_avail_at_load_mib_ - 350))
                        : tot_cap_mib;
                    const bool low_ram_drop =
                        (rss_now_mib > 0 && rss_cap_mib > 0 && rss_now_mib >= rss_cap_mib) ||
                        (mem_avail_mib > 0 && ((mem_avail_mib < 1600) || (B >= 256 && mem_avail_mib < 2000)));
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
            float * res_b = ba_.res_b.data();
            float * cur_b = ba_.cur_b.data();
            float * out_b = ba_.out_b.data();
            float * ple_b = ba_.ple_b.data();
            float * inj_b = ba_.inj_b.data();

            // 1. Embeddings + Cache/Parallel-UFS PLE lookup for all B tokens (ZERO heap allocs!)
            const size_t hist_base = tok_history_.size();
            if (spec_tree_mode_) {
                spec_tree_tokens_.assign(tokens + b0, tokens + b0 + B);
            }
            for (int t = 0; t < B; ++t) {
                const int32_t tid = tokens[b0 + t];
                const float * src_e = (emb_override && emb_override[b0 + t]) ? emb_override[b0 + t] : nullptr;
                if (!src_e) {
                    read_tok_embd(tid, buf_emb_.data());
                    src_e = buf_emb_.data();
                }
                for (int c = 0; c < HC; ++c) {
                    std::memcpy(res_b + static_cast<size_t>(t) * HC_DIM + c * H, src_e, H * sizeof(float));
                }
                if (!spec_tree_mode_) tok_history_.push_back(tid);
            }
            if (!mrope_pos && !spec_tree_mode_ && !kv_mrope_pos_.empty()) {
                if (static_cast<int>(kv_mrope_pos_.size()) < pos_ + B) {
                    kv_mrope_pos_.resize(static_cast<size_t>(pos_ + B));
                }
                for (int t = 0; t < B; ++t) {
                    const int32_t rp = static_cast<int32_t>(rope_pos_ + t);
                    kv_mrope_pos_[static_cast<size_t>(pos_ + t)] = {rp, rp, rp};
                }
            }
            const bool pdet = (opts_.profile_detail && spec_recording_);
            if (pdet) prof_.b_rounds += 1;
            using PClk = std::chrono::steady_clock;
            auto pms = [](PClk::time_point t0) { return std::chrono::duration<double, std::milli>(PClk::now() - t0).count(); };
            if (cfg_.has_ple) {
                auto tp0 = pdet ? PClk::now() : PClk::time_point{};
                if (tarkh_mode_) read_ple_batch_tarkh(tokens + b0, B, hist_base, ple_b);
                else            read_ple_batch_cached(tokens + b0, B, hist_base, ple_b);
                if (pdet) prof_.b_ple_ms += pms(tp0);
            }

            // 2. Layers 0..39
            // Tarkh v2.1 L1: Defer post-MoE hc_combine_inplace (do_comb2 + optional DF2 tap) into
            // the next layer's run_hc_mix_batch_tarkh do_norm_inj_q (-39 barriers/rd & L1D-hot res_b!).
            bool pending_comb2 = false;
            float * pending_tap_dst = nullptr;
            size_t pending_tap_stride = 0;
            for (int l = 0; l < cfg_.n_layer; ++l) {
                const auto & ly = layers_[l];
                if (ly.is_ple && cfg_.has_ple) {
                    if (pending_comb2) {
                        auto do_flush = [&](int t0, int t1) {
                            const float inv_hc = 1.0f / static_cast<float>(HC);
                            for (int t = t0; t < t1; ++t) {
                                float * rt = res_b + static_cast<size_t>(t) * HC_DIM;
                                hc_combine_inplace(rt, out_b + static_cast<size_t>(t) * H, inj_b + static_cast<size_t>(t) * HC);
                                if (pending_tap_dst) {
                                    float * dst = pending_tap_dst + static_cast<size_t>(t) * pending_tap_stride;
                                    for (int i = 0; i < H; ++i) {
                                        float s = 0.0f;
                                        for (int c = 0; c < HC; ++c) s += rt[static_cast<size_t>(c) * H + i];
                                        dst[i] = s * inv_hc;
                                    }
                                }
                            }
                        };
                        if (B >= 4) pool_->parallel_steal(B, 1, do_flush);
                        else do_flush(0, B);
                        pending_comb2 = false;
                        pending_tap_dst = nullptr;
                    }
                    auto tp0 = pdet ? PClk::now() : PClk::time_point{};
                    if (tarkh_mode_) run_ple_batch_tarkh(ly, B, ple_b, res_b);
                    else            run_ple_batch(ly, B, ple_b, res_b);
                    if (pdet) prof_.b_ple_ms += pms(tp0);
                }

                // Attn HC pre-mix (Batched Q8_0/Q4_0 i8mm SMMLA, zero malloc!)
                auto th0 = pdet ? PClk::now() : PClk::time_point{};
                if (tarkh_mode_) {
                    run_hc_mix_batch_tarkh(B, res_b, ly.f_hc_attn_norm.data(), ly.f_hc_attn_down,
                                          &ly.f_hc_attn_inject, ly.f_hc_attn_up, cur_b, inj_b,
                                          pending_comb2 ? res_b : nullptr,
                                          pending_comb2 ? out_b : nullptr,
                                          pending_comb2 ? inj_b : nullptr,
                                          pending_tap_dst, pending_tap_stride);
                    pending_comb2 = false;
                    pending_tap_dst = nullptr;
                } else {
                    run_hc_mix_batch(B, res_b, ly.hc_attn_norm, ly.hc_attn_down_inject,
                                     ly.hc_attn_down, ly.hc_attn_inject, ly.hc_attn_up,
                                     cur_b, inj_b);
                }
                if (pdet) prof_.b_hc_ms += pms(th0);
                if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                    const int slot = df2_tap_slot_[l];
                    const size_t row_stride = static_cast<size_t>(df2_n_taps_) * H;
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(batch_taps_.data() + static_cast<size_t>(b0 + t) * row_stride + static_cast<size_t>(slot) * H,
                                    cur_b + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                    }
                }

                // Token mixer (Batched Fused DeltaNet & Online GQA-4 FlashAttention!)
                if (ly.is_recr) {
                    if (tarkh_mode_) run_deltanet_batch_tarkh(l, ly, B, cur_b, out_b);
                    else            run_deltanet_batch(l, ly, B, cur_b, out_b);
                } else {
                    run_full_attn_batch(l, ly, B, cur_b, out_b, mrope_pos ? (mrope_pos + b0) : nullptr, (b0 + B == n_tokens));
                }

                auto th1 = pdet ? PClk::now() : PClk::time_point{};
                // MoE HC pre-mix (in tarkh_mode_, fuse hc_combine_inplace into do_norm_inj_q -> -40 barriers/rd & L1D-hot res_b!)
                if (tarkh_mode_) {
                    run_hc_mix_batch_tarkh(B, res_b, ly.f_hc_ffn_norm.data(), ly.f_hc_ffn_down,
                                          &ly.f_hc_ffn_inject, ly.f_hc_ffn_up, cur_b, inj_b,
                                          res_b, out_b, inj_b);
                } else {
                    auto do_comb1 = [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            hc_combine_inplace(res_b + static_cast<size_t>(t) * HC_DIM, out_b + static_cast<size_t>(t) * H, inj_b + static_cast<size_t>(t) * HC);
                        }
                    };
                    if (B >= 4) pool_->parallel_steal(B, 1, do_comb1);
                    else do_comb1(0, B);
                    run_hc_mix_batch(B, res_b, ly.hc_ffn_norm, ly.hc_ffn_down_inject,
                                     ly.hc_ffn_down, ly.hc_ffn_inject, ly.hc_ffn_up,
                                     cur_b, inj_b);
                }
                if (pdet) prof_.b_hc_ms += pms(th1);

                // Token-Sorted Grouped MoE GEMM + Async Adreno 750 Shared Expert Co-Execution!
                if (tarkh_mode_) run_moe_batch_tarkh(l, ly, B, cur_b, out_b, is_last_prefill_chunk);
                else            run_moe_batch_grouped(l, ly, B, cur_b, out_b);

                const bool want_post_tap = (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[l] >= 0);
                if (tarkh_mode_ && l + 1 < cfg_.n_layer) {
                    pending_comb2 = true;
                    if (want_post_tap) {
                        const int slot = df2_tap_slot_[l];
                        pending_tap_stride = static_cast<size_t>(df2_n_taps_) * H;
                        pending_tap_dst = batch_taps_.data() + static_cast<size_t>(b0) * pending_tap_stride + static_cast<size_t>(slot) * H;
                    } else {
                        pending_tap_dst = nullptr;
                        pending_tap_stride = 0;
                    }
                } else {
                    auto th2 = pdet ? PClk::now() : PClk::time_point{};
                    auto do_comb2 = [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            hc_combine_inplace(res_b + static_cast<size_t>(t) * HC_DIM, out_b + static_cast<size_t>(t) * H, inj_b + static_cast<size_t>(t) * HC);
                        }
                    };
                    if (B >= 4) pool_->parallel_steal(B, 1, do_comb2);
                    else do_comb2(0, B);
                    if (pdet) prof_.b_hc_ms += pms(th2);

                    if (want_post_tap) {
                        const int slot = df2_tap_slot_[l];
                        const size_t row_stride = static_cast<size_t>(df2_n_taps_) * H;
                        const float inv_hc = 1.0f / static_cast<float>(HC);
                        for (int t = 0; t < B; ++t) {
                            const float * rb = res_b + static_cast<size_t>(t) * HC_DIM;
                            float * dst = batch_taps_.data() + static_cast<size_t>(b0 + t) * row_stride + static_cast<size_t>(slot) * H;
                            for (int i = 0; i < H; ++i) {
                                float s = 0.0f;
                                for (int c = 0; c < HC; ++c) s += rb[static_cast<size_t>(c) * H + i];
                                dst[i] = s * inv_hc;
                            }
                        }
                    }
                }
            }
            // P1 / v2.0.5 Hot-Expert RAM Protection: ALWAYS release prefill-only external 5.1 GB PLE
            // pages from OS page cache after each prefill chunk (B >= 32) on spilling devices so
            // pread PLE never displaces hot Qwen4 decode experts!
#if !defined(__APPLE__)
            const bool should_drop_ple = prefill_drop_cold_explicit_ || prefill_drop_cold_auto_allow_ || quanta_pool_.active();
            if (should_drop_ple && tarkh_mode_ && !spec_recording_ && !spec_tree_mode_ && B >= 32 && tarkh_ple_file_.fd() >= 0) {
                ::posix_fadvise(tarkh_ple_file_.fd(), 0, 0, POSIX_FADV_DONTNEED);
            }
#endif
            if (is_last_prefill_chunk && quanta_pool_.active()) {
                quanta_pool_.on_prefill_done();
            }
            if (is_prefill_chunk && prefill_drop_bytes_ > 0) {
                std::fprintf(stderr,
                    "[prefill-drop-cold] qwen4 %s (%s): dropped %d cold routed experts (%.1f MiB) | file=%.2f GiB, MemAvail=%lld MiB\n",
                    prefill_drop_cold_auto_ ? "auto" : "enabled",
                    is_last_prefill_chunk ? "final" : "low-ram-mid",
                    prefill_drop_exps_, static_cast<double>(prefill_drop_bytes_) / 1048576.0,
                    static_cast<double>(tarkh_file_bytes_) / 1073741824.0,
                    static_cast<long long>(prefill_mem_avail_mib_));
                std::fflush(stderr);
            }

            // 3. Final head for requested tokens (save res_hc_ for native MTP drafter + BATCHED head HC mix + BATCHED lm_head!)
            ba_.logit_gpos.clear();
            ba_.head_h_batch.clear();
            std::vector<int> head_ts;
            std::vector<int> head_gpos;
            head_ts.reserve(static_cast<size_t>(B));
            head_gpos.reserve(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                const int gpos = b0 + t;
                if (save_all_res_hc || gpos >= logits_from || gpos == n_tokens - 1) {
                    batch_res_hc_[gpos].resize(HC_DIM);
                    std::memcpy(batch_res_hc_[gpos].data(), res_b + static_cast<size_t>(t) * HC_DIM, HC_DIM * sizeof(float));
                }
                if (gpos >= logits_from || gpos == n_tokens - 1) {
                    if (gpos == n_tokens - 1) {
                        std::memcpy(res_hc_.data(), res_b + static_cast<size_t>(t) * HC_DIM, HC_DIM * sizeof(float));
                    }
                    head_ts.push_back(t);
                    head_gpos.push_back(gpos);
                }
            }
            if (!head_ts.empty()) {
                const int nh = static_cast<int>(head_ts.size());
                if (nh == 1) {
                    const int t = head_ts[0], gpos = head_gpos[0];
                    if (tarkh_mode_) {
                        if (tarkh_has_hc_head_) {
                            run_hc_mix_tarkh(res_b + static_cast<size_t>(t) * HC_DIM, tarkh_hc_head_norm_.data(),
                                            tarkh_hc_head_down_, nullptr, tarkh_hc_head_up_, last_hidden_.data(), nullptr);
                        } else {
                            rmsnorm_1d(res_b + static_cast<size_t>(t) * HC_DIM, tarkh_final_norm_.data(),
                                       last_hidden_.data(), H, cfg_.rms_eps);
                        }
                    } else {
                        run_hc_mix(res_b + static_cast<size_t>(t) * HC_DIM, hc_head_norm_, nullptr, hc_head_down_,
                                   nullptr, hc_head_up_, last_hidden_.data(), nullptr);
                    }
                    batch_hidden_[gpos].resize(last_hidden_.size());
                    std::memcpy(batch_hidden_[gpos].data(), last_hidden_.data(), last_hidden_.size() * sizeof(float));
                    if (gpos >= logits_from) {
                        ba_.logit_gpos.push_back(gpos);
                        ba_.head_h_batch.insert(ba_.head_h_batch.end(), last_hidden_.begin(), last_hidden_.end());
                    }
                } else {
                    auto thh = pdet ? PClk::now() : PClk::time_point{};
                    // Contiguous fast path when head_ts is a contiguous range [t0 .. t0+nh-1] (100% of verify rounds!)
                    const bool contig = (head_ts.back() - head_ts.front() + 1 == nh);
                    const float * src_res = nullptr;
                    std::vector<float> tmp_res;
                    if (contig) {
                        src_res = res_b + static_cast<size_t>(head_ts.front()) * HC_DIM;
                    } else {
                        tmp_res.resize(static_cast<size_t>(nh) * HC_DIM);
                        for (int k = 0; k < nh; ++k) {
                            std::memcpy(tmp_res.data() + static_cast<size_t>(k) * HC_DIM,
                                        res_b + static_cast<size_t>(head_ts[k]) * HC_DIM, HC_DIM * sizeof(float));
                        }
                        src_res = tmp_res.data();
                    }
                    if (tarkh_mode_) {
                        if (tarkh_has_hc_head_) {
                            run_hc_mix_batch_tarkh(nh, src_res, tarkh_hc_head_norm_.data(),
                                                  tarkh_hc_head_down_, nullptr, tarkh_hc_head_up_, cur_b, nullptr);
                        } else {
                            for (int k = 0; k < nh; ++k) {
                                rmsnorm_1d(src_res + static_cast<size_t>(k) * HC_DIM, tarkh_final_norm_.data(),
                                           cur_b + static_cast<size_t>(k) * H, H, cfg_.rms_eps);
                            }
                        }
                    } else {
                        run_hc_mix_batch(nh, src_res, hc_head_norm_, nullptr, hc_head_down_,
                                         nullptr, hc_head_up_, cur_b, nullptr);
                    }
                    if (pdet) prof_.b_hc_ms += pms(thh);
                    for (int k = 0; k < nh; ++k) {
                        const int gpos = head_gpos[k];
                        const float * hk = cur_b + static_cast<size_t>(k) * H;
                        batch_hidden_[gpos].assign(hk, hk + H);
                        if (gpos == n_tokens - 1) {
                            std::memcpy(last_hidden_.data(), hk, static_cast<size_t>(H) * sizeof(float));
                        }
                        if (gpos >= logits_from) {
                            ba_.logit_gpos.push_back(gpos);
                            ba_.head_h_batch.insert(ba_.head_h_batch.end(), hk, hk + H);
                        }
                    }
                }
            }
            if (!ba_.logit_gpos.empty()) {
                auto thd = pdet ? PClk::now() : PClk::time_point{};
                const int nb_l = static_cast<int>(ba_.logit_gpos.size());
                if (nb_l == 1) {
                    if (tarkh_mode_) compute_lm_head_tarkh(ba_.head_h_batch.data(), logits_.data());
                    else            compute_lm_head(ba_.head_h_batch.data(), logits_.data());
                    auto & dst = batch_logits_[ba_.logit_gpos[0]];
                    dst.resize(logits_.size());
                    std::memcpy(dst.data(), logits_.data(), logits_.size() * sizeof(float));
                } else {
                    for (int gpos : ba_.logit_gpos) batch_logits_[gpos].resize(cfg_.n_vocab);
                    ba_.y_ptrs.resize(nb_l);
                    for (int i = 0; i < nb_l; ++i) ba_.y_ptrs[i] = batch_logits_[ba_.logit_gpos[i]].data();
                    if (tarkh_mode_) {
                        compute_lm_head_batch_tarkh(nb_l, ba_.head_h_batch.data(), ba_.y_ptrs.data(),
                                                   ((spec_tree_mode_ || spec_recording_) && nb_l == B && B >= 2) ? (tokens + b0) : nullptr);
                    } else {
                        compute_lm_head_batch(nb_l, ba_.head_h_batch.data(), ba_.y_ptrs.data(),
                                              ((spec_tree_mode_ || spec_recording_) && nb_l == B && B >= 2) ? (tokens + b0) : nullptr);
                    }
                    std::memcpy(logits_.data(), batch_logits_[ba_.logit_gpos.back()].data(), logits_.size() * sizeof(float));
                }
                if (pdet) prof_.b_head_ms += pms(thd);
            }
            pos_ += B;
            if (!mrope_pos) rope_pos_ += B;
        }
        if (mrope_pos && next_rope_pos >= 0) {
            rope_pos_ = next_rope_pos;
        }
        pool_->end_active();
        // Release pinned Vulkan prefill staging DMA-BUF (~96 MiB) & large MoE scratch (~60-100 MiB)
        // back to OS page cache immediately after the final prefill chunk before B=1 decode begins!
        if (!spec_recording_ && !spec_tree_mode_ && logits_from < n_tokens && (n_tokens >= 32 || vk_prefill_ran_)) {
            if (vk_tarkh_active_) vk_.release_prefill_stage();
            vk_moe_scratch_.release();
            vk_prefill_ran_ = false;
        }
        if (vk_decode_active_) {
            vk_decode_.mark_state_dirty();
            vk_kv_synced_pos_ = pos_;
        }
    }

    const GgufFile * gguf_ = nullptr;
    ThreadPool * pool_ = nullptr;
    std::unique_ptr<ThreadPool> owned_pool_;
    bool tarkh_mode_ = false;
    qc::tarkh::TarkhFile tarkh_file_;
    qc::tarkh::TarkhFile tarkh_ple_file_;
    BpeTokenizer tarkh_tok_;
    bool tarkh_tok_loaded_ = false;
    qwen4_tarkh_detail::TarkhTableShard tarkh_embed_;
    std::vector<qwen4_tarkh_detail::TarkhTableShard> tarkh_ple_shards_;
    std::vector<uint64_t> tarkh_ple_shard_starts_;
    bool tarkh_has_hc_head_ = true;
    std::vector<float> tarkh_hc_head_norm_;
    qwen4_tarkh_detail::TarkhLinear tarkh_hc_head_down_;
    qwen4_tarkh_detail::TarkhLinear tarkh_hc_head_up_;
    std::vector<float> tarkh_final_norm_;
    qwen4_tarkh_detail::TarkhLinear tarkh_lm_head_;
    qc::tarkh::HotVocabHead tarkh_hot_head_;
    qc::tarkh::ExactLmHeadIndex tarkh_exact_head_idx_;
    std::vector<int32_t> exact_probe_ids_;
    bool exact_spec_greedy_ = true;
    int64_t tarkh_exact_pruned_tokens_ = 0;
    int64_t tarkh_exact_skipped_strips_ = 0;
    int64_t tarkh_hot_hits_ = 0;
    int64_t tarkh_cold_fallbacks_ = 0;
    std::vector<float> tarkh_logits_tmp_;
    std::vector<float> tarkh_moe_gu_tmp_;
    std::vector<float> tarkh_idx_qk_tmp_;
    struct TarkhA8Slot {
        int K = 0;
        int rot_in = -1;
        const uint32_t * sign_in_bits = nullptr;
        const void * perm_in_ptr = nullptr;
        qc::tarkh::QuantInputA8 xq;
    };
    TarkhA8Slot tarkh_a8_cache_[8];
    struct TarkhA8BatchSlot {
        int K = 0;
        int rot_in = -1;
        const uint32_t * sign_in_bits = nullptr;
        const void * perm_in_ptr = nullptr;
        int B = 0;
        std::vector<qc::tarkh::QuantInputA8> xqs;
    };
    TarkhA8BatchSlot tarkh_a8_batch_cache_[8];
    std::vector<qc::tarkh::QuantInputA8> tarkh_moe_in_q8_;
    std::vector<float> tarkh_moe_gu_b_;
    std::vector<float> tarkh_moe_mid_b_;
    std::vector<float> tarkh_idx_qk_b_;
    std::vector<const float *> tarkh_xs_tmp_;
    std::vector<float *> tarkh_ys_tmp_;
    // Lazily materialized Q4_0 TensorInfo views for stripped MTP GGUFs in TARKH mode (0 B when unused!)
    std::vector<BlockQ4_0> tarkh_mtp_embd_q4_;
    std::vector<BlockQ4_0> tarkh_mtp_out_q4_;
    TensorInfo tarkh_mtp_embd_info_{};
    TensorInfo tarkh_mtp_out_info_{};
    // Optional external DenseLoRA Q8_0 sidecar GGUF (0 B when unused!)
    std::unique_ptr<GgufFile> lora_gguf_;
    int dense_lora_count_ = 0;
    size_t dense_lora_bytes_ = 0;
    EngineOptions opts_;
    Qwen4ExpConfig cfg_;
    StepProfile prof_;
    int pos_ = 0;
    int rope_pos_ = 0;
    std::vector<MropePos> kv_mrope_pos_;

    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_ = nullptr;
    const TensorInfo * output_raw_ = nullptr;
    const TensorInfo * hc_head_norm_ = nullptr;
    const TensorInfo * hc_head_down_ = nullptr;
    const TensorInfo * hc_head_up_ = nullptr;
    const TensorInfo * ple_table_ = nullptr;
    size_t ple_file_off_ = 0;
    size_t ple_row_bytes_ = 0;
    size_t embd_file_off_ = 0;
    size_t embd_row_bytes_ = 0;
    std::vector<uint8_t> embd_raw_buf_;

    // Wave 10: Direct-Mapped RAM Row Cache for Lazy Flash token_embd.weight (-250+ MiB RssFile, 100% bit-exact!)
    struct EmbdRowCache {
        static constexpr int32_t kEmpty = -1;
        std::vector<int32_t> keys;
        std::vector<uint8_t> data;
        size_t mask = 0;
        size_t row_bytes = 0;
        void init(int mib, size_t rb) {
            row_bytes = rb;
            if (mib <= 0 || rb == 0) { keys.clear(); data.clear(); mask = 0; return; }
            const size_t budget = static_cast<size_t>(mib) * 1048576ull;
            size_t n = 256;
            while (n * 2 * (rb + sizeof(int32_t)) <= budget) n <<= 1;
            keys.assign(n, kEmpty);
            data.resize(n * rb);
            mask = n - 1;
        }
        bool enabled() const { return !keys.empty(); }
        static inline size_t slot_of(int32_t tid, size_t m) {
            uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tid));
            x ^= x >> 16; x *= 0x45d9f3bull; x ^= x >> 16;
            return static_cast<size_t>(x) & m;
        }
        const uint8_t * lookup(int32_t tid) const {
            if (keys.empty()) return nullptr;
            const size_t s = slot_of(tid, mask);
            return (keys[s] == tid) ? (data.data() + s * row_bytes) : nullptr;
        }
        void insert(int32_t tid, const uint8_t * src) {
            if (keys.empty()) return;
            const size_t s = slot_of(tid, mask);
            keys[s] = tid;
            std::memcpy(data.data() + s * row_bytes, src, row_bytes);
        }
    };
    EmbdRowCache embd_cache_;

    // Wave 10: Bit-exact Latin/Code/FR/EU/Math/Special lm_head slice (`--codec latin`)
    bool latin_active_ = false;
    std::vector<uint8_t> latin_keep_;
    std::vector<int> latin_all_groups_;
    std::vector<int> latin_cold_groups_;
    LatinCodecStats latin_stats_;

    std::vector<Qwen4Layer> layers_;
    std::vector<int> full_attn_idx_; // maps layer l -> 0..9 full-attn KV slot

    // Recurrent states (30 linear layers; SsmElem is declared public above for PrefixCheckpoint)
    std::vector<std::vector<float>> ssm_conv_state_;   // [30][conv_k-1, c_dim]
    std::vector<std::vector<SsmElem>> ssm_state_;      // [30][nv, dv, dv] transposed S[j][i]
    std::vector<float> ple_conv_hist_;                 // [ple_hist, hc_dim] ring buffer
    int ple_hist_pos_ = 0;
    std::vector<int32_t> tok_history_;
    // Wave 9: DFlash2 tap capture state (zero overhead when df2_n_taps_ == 0)
    int df2_n_taps_ = 0;
    bool df2_tap_block_input_ = false;
    std::vector<int> df2_tap_slot_;
    std::vector<float> last_tap_;
    std::vector<float> batch_taps_;

    // Wave 8 + v1.3: Hybrid KV Cache for the 10 full attention layers (Q8_0 K exact + Q8_0 or Q4_0 V via --kv-k8v4!)
    // + Optional Native Qwen4 40-Tensor QSA Compressed Index Keys (C=4, H_kv=1, d_I=128 -> only 5.3 MiB @ 16K!)
    struct KvCacheQ8 {
        static constexpr int kQsaDim = 128;
        static constexpr int kQsaNb = 4;     // 128 / 32
        static constexpr int kQsaComp = 4;   // C = 4 tokens per compressed window
        static constexpr int kQsaBlk = 16;   // B = 16 tokens per sparse block (4 windows/block)
        static constexpr int kQsaSink = 2;
        static constexpr int kQsaLocal = 16;
        int max_ctx = 0;
        int cap_ctx = 0;
        int n_kv = 0;
        int d_head = 0;
        int n_blk = 0;
        bool v_q4 = false;
        bool sparse_idx = false;
        bool sparse_only = false;
        std::vector<BlockQ8_0> k;  // [cap_ctx, n_kv, d_head/32]
        std::vector<BlockQ8_0> v;  // used when !v_q4
        std::vector<BlockQ4_0> v4; // used when v_q4 (K8V4: -38% KV RAM & bandwidth!)
        std::vector<BlockQ8_0> idx_k_raw; // [cap_ctx, 4] raw pre-norm pre-RoPE indexer keys (only if sparse_idx)
        std::vector<BlockQ8_0> idx_k_q8;  // [cap_ctx/4 + 1, 4] C=4 compressed RMSNorm+GroupStartRoPE indexer keys
        BinKvIndex binkv;                 // TARKH-BinKV 1-bit FWHT sign-key index
        void init(int ctx, int nkv, int dh, bool use_k8v4 = false, bool use_sparse_idx = false, bool use_binkv = false) {
            max_ctx = ctx; cap_ctx = std::max(0, std::min(ctx, 8192));
            n_kv = nkv; d_head = dh; n_blk = dh / 32; v_q4 = use_k8v4; sparse_idx = use_sparse_idx; sparse_only = false;
            k.resize(static_cast<size_t>(cap_ctx) * nkv * n_blk);
            if (v_q4) {
                v.clear();
                v4.resize(static_cast<size_t>(cap_ctx) * nkv * n_blk);
            } else {
                v4.clear();
                v.resize(static_cast<size_t>(cap_ctx) * nkv * n_blk);
            }
            if (sparse_idx) {
                idx_k_raw.resize(static_cast<size_t>(cap_ctx) * kQsaNb);
                idx_k_q8.resize(static_cast<size_t>(cap_ctx / kQsaComp + 1) * kQsaNb);
            } else {
                idx_k_raw.clear();
                idx_k_q8.clear();
            }
            if (use_binkv) binkv.init(max_ctx, cap_ctx, nkv, dh);
            else           binkv.clear();
        }
        void init_sparse_only(int ctx, int nkv, int dh, bool use_k8v4 = false, bool use_sparse_idx = false, bool use_binkv = false) {
            max_ctx = ctx; cap_ctx = std::max(0, std::min(ctx, 8192));
            n_kv = nkv; d_head = dh; n_blk = dh / 32; v_q4 = use_k8v4; sparse_idx = use_sparse_idx; sparse_only = true;
            k.clear();
            v.clear();
            v4.clear();
            if (sparse_idx) {
                idx_k_raw.resize(static_cast<size_t>(cap_ctx) * kQsaNb);
                idx_k_q8.resize(static_cast<size_t>(cap_ctx / kQsaComp + 1) * kQsaNb);
            } else {
                idx_k_raw.clear();
                idx_k_q8.clear();
            }
            if (use_binkv) binkv.init(max_ctx, cap_ctx, nkv, dh);
            else           binkv.clear();
        }
        size_t ram_bytes() const {
            return k.size() * sizeof(BlockQ8_0) +
                   v.size() * sizeof(BlockQ8_0) +
                   v4.size() * sizeof(BlockQ4_0) +
                   idx_k_raw.size() * sizeof(BlockQ8_0) +
                   idx_k_q8.size() * sizeof(BlockQ8_0) +
                   binkv.ram_bytes();
        }
        size_t delta_bytes_for(int new_cap) const {
            const int target = std::min(max_ctx, new_cap);
            if (target <= cap_ctx) return 0u;
            const size_t cur = ram_bytes();
            size_t fut = 0u;
            if (!sparse_only) {
                const size_t n_blks = static_cast<size_t>(target) * static_cast<size_t>(n_kv) * static_cast<size_t>(n_blk);
                fut += n_blks * sizeof(BlockQ8_0);
                fut += n_blks * (v_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
            }
            if (sparse_idx) {
                fut += static_cast<size_t>(target) * kQsaNb * sizeof(BlockQ8_0);
                fut += static_cast<size_t>(target / kQsaComp + 1) * kQsaNb * sizeof(BlockQ8_0);
            }
            if (binkv.enabled()) {
                fut += static_cast<size_t>(binkv.n_kv) * static_cast<size_t>(target) *
                       (static_cast<size_t>(binkv.n_words) * sizeof(uint64_t) + sizeof(BinKvMeta));
            }
            return (fut > cur) ? (fut - cur) : 0u;
        }
        size_t grow_to(int new_cap) {
            const int target = std::min(max_ctx, new_cap);
            if (target <= cap_ctx) return 0u;
            const size_t before = ram_bytes();
            if (!sparse_only) {
                const size_t n_blks = static_cast<size_t>(target) * static_cast<size_t>(n_kv) * static_cast<size_t>(n_blk);
                k.reserve(n_blks);
                k.resize(n_blks);
                if (v_q4) {
                    v4.reserve(n_blks);
                    v4.resize(n_blks);
                } else {
                    v.reserve(n_blks);
                    v.resize(n_blks);
                }
            }
            if (sparse_idx) {
                const size_t n_raw = static_cast<size_t>(target) * kQsaNb;
                const size_t n_win = static_cast<size_t>(target / kQsaComp + 1) * kQsaNb;
                idx_k_raw.reserve(n_raw);
                idx_k_raw.resize(n_raw);
                idx_k_q8.reserve(n_win);
                idx_k_q8.resize(n_win);
            }
            if (binkv.enabled()) {
                binkv.grow(target);
            }
            cap_ctx = target;
            const size_t after = ram_bytes();
            return (after > before) ? (after - before) : 0u;
        }
        BlockQ8_0 * k_ptr(int pos, int h) { return k.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        const BlockQ8_0 * k_ptr(int pos, int h) const { return k.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        BlockQ8_0 * v_ptr(int pos, int h) { return v.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        BlockQ4_0 * v4_ptr(int pos, int h) { return v4.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        BlockQ8_0 * idx_raw_ptr(int pos) { return idx_k_raw.data() + static_cast<size_t>(pos) * kQsaNb; }
        const BlockQ8_0 * idx_raw_ptr(int pos) const { return idx_k_raw.data() + static_cast<size_t>(pos) * kQsaNb; }
        BlockQ8_0 * idx_k_ptr(int win) { return idx_k_q8.data() + static_cast<size_t>(win) * kQsaNb; }
        const BlockQ8_0 * idx_k_ptr(int win) const { return idx_k_q8.data() + static_cast<size_t>(win) * kQsaNb; }
    };
    std::vector<KvCacheQ8> kv_caches_;
    std::atomic<size_t> live_kv_other_ram_bytes_{0};
    void publish_kv_ram_bytes() noexcept {
        size_t tot = 0u;
        for (const auto & kv : kv_caches_) {
            tot += kv.k.size() * sizeof(BlockQ8_0) +
                   kv.v.size() * sizeof(BlockQ8_0) +
                   kv.v4.size() * sizeof(BlockQ4_0) +
                   kv.idx_k_raw.size() * sizeof(BlockQ8_0) +
                   kv.idx_k_q8.size() * sizeof(BlockQ8_0) +
                   kv.binkv.ram_bytes();
        }
        live_kv_other_ram_bytes_.store(tot, std::memory_order_relaxed);
    }
    bool use_paged_kv_ = false;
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

    void init_mflash_kv_if_enabled(int n_full) {
        use_mflash_kv_ = false;
        mflash_decode_steps_ = 0;
        if (use_paged_kv_ || n_full <= 0) return;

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
            if (opts_.max_ctx >= 32768 && opts_.kv_binkv_q4 &&
                total_ram_mib > 0 && total_ram_mib <= 17408ULL) {
                enable = true;
            }
#endif
        }
        if (!enable) return;

        const int env_hb = qc::read_mflash_hot_blocks_env();
        const int hot_blks = (env_hb >= 8)
            ? env_hb
            : ((opts_.kv_mflash_hot_blocks >= 8)
                ? opts_.kv_mflash_hot_blocks
                : MFlashKvStore::kDefaultHotBlocks);
        kv_mflash_.init(n_full, opts_.max_ctx, cfg_.n_head_kv, cfg_.n_head_dim,
                        opts_.kv_k8v4, hot_blks, opts_.kv_spill_dir, model_dir_);
        use_mflash_kv_ = true;
        mflash_blk_select_ = qc::read_mflash_blk_select_env();
        opts_.kv_mflash = true;
        mflash_blk_seen_.assign(static_cast<size_t>(kv_mflash_.blocks_per_layer_cap()), 0u);
        mflash_blk_seen_epoch_ = 0u;
        kv_mflash_.print_startup_banner(mflash_blk_select_);
    }
    uint64_t model_file_size_ = 0;
    uint64_t model_fingerprint_ = 0;
    std::vector<uint32_t> qsa_packed_;
    std::vector<int> qsa_sel_blocks_;
    std::vector<std::vector<int>> b_qsa_sel_;
    std::vector<uint8_t> b_qsa_active_;
    std::vector<std::vector<int>> b_binkv_sel_;
    std::vector<uint8_t> b_binkv_active_;

    // Wave 8: Direct-Mapped RAM Row Cache for Lazy Flash PLE Table (85-95% hits -> 0 flash syscalls!)
    struct PleRowCache {
        static constexpr uint64_t kEmpty = ~0ull;
        struct Slot {
            uint64_t row = kEmpty;
            uint8_t data[72]; // holds Q2_0 (36B) or Q4_0 (72B) PLE row
        };
        std::vector<Slot> slots;
        uint64_t mask = 0;
        size_t row_bytes = 0;
        void init(int mib, size_t rb) {
            row_bytes = rb;
            if (mib <= 0 || rb == 0 || rb > sizeof(Slot::data)) {
                slots.clear(); mask = 0; return;
            }
            const size_t budget = static_cast<size_t>(mib) * 1048576ull;
            size_t n = 1024;
            while (n * 2 * sizeof(Slot) <= budget) n <<= 1;
            slots.assign(n, Slot{});
            mask = static_cast<uint64_t>(n - 1);
        }
        bool enabled() const { return !slots.empty(); }
        static inline uint64_t mix(uint64_t r) {
            r ^= r >> 33; r *= 0xff51afd7ed558ccdull; r ^= r >> 33;
            return r;
        }
        bool lookup(uint64_t row, uint8_t * dst) const {
            if (slots.empty()) return false;
            const Slot & s = slots[mix(row) & mask];
            if (s.row != row) return false;
            std::memcpy(dst, s.data, row_bytes);
            return true;
        }
        void insert(uint64_t row, const uint8_t * src) {
            if (slots.empty()) return;
            Slot & s = slots[mix(row) & mask];
            s.row = row;
            std::memcpy(s.data, src, row_bytes);
        }
    };
    PleRowCache ple_cache_;

    // Direct-mapped 0-ULP bit-exact decoded float32 row cache for native .tarkh PLE shards
    // (eliminates 80-95% of random UFS pread() syscalls in decode & speculative verify!).
    struct TarkhPleCache {
        static constexpr uint64_t kEmpty = ~0ull;
        std::vector<uint64_t> tags;
        std::vector<float> vals;
        uint64_t mask = 0;
        int dim = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
        void clear() {
            tags.clear();
            vals.clear();
            mask = 0;
            dim = 0;
            hits = 0;
            misses = 0;
        }
        void init(int mib, int d) {
            clear();
            if (mib <= 0 || d <= 0) return;
            dim = d;
            const size_t slot_bytes = sizeof(uint64_t) + static_cast<size_t>(d) * sizeof(float);
            const size_t budget = static_cast<size_t>(mib) * 1048576ull;
            size_t n = 1024;
            while (n * 2 * slot_bytes <= budget) n <<= 1;
            tags.assign(n, kEmpty);
            vals.assign(n * static_cast<size_t>(d), 0.0f);
            mask = static_cast<uint64_t>(n - 1);
        }
        bool enabled() const { return !tags.empty(); }
        static inline uint64_t mix(uint64_t r) {
            r ^= r >> 33; r *= 0xff51afd7ed558ccdull; r ^= r >> 33;
            return r;
        }
        bool lookup(uint64_t row, float * dst) {
            if (tags.empty()) return false;
            const size_t idx = static_cast<size_t>(mix(row) & mask);
            if (tags[idx] != row) {
                ++misses;
                return false;
            }
            ++hits;
            std::memcpy(dst, vals.data() + idx * static_cast<size_t>(dim), static_cast<size_t>(dim) * sizeof(float));
            return true;
        }
        void insert(uint64_t row, const float * src) {
            if (tags.empty()) return;
            const size_t idx = static_cast<size_t>(mix(row) & mask);
            tags[idx] = row;
            std::memcpy(vals.data() + idx * static_cast<size_t>(dim), src, static_cast<size_t>(dim) * sizeof(float));
        }
    };
    TarkhPleCache tarkh_ple_cache_;

    // Wave 8: Zero-Malloc Persistent Batch Arena (eliminates >400 std::vector heap allocs per verify/prefill!)
    struct BatchArena {
        int cap_B = 0;
        std::vector<float> res_b, cur_b, out_b, ple_b, inj_b;
        std::vector<float> ple_key_b, ple_val_b;
        std::vector<float> xn_b, lo_b, li_b, gate_b;
        std::vector<float> qkvz_b, ba_b, y_b;
        std::vector<float> q_b, k_b, v_b, aout_b, c_all, s_all;
        std::vector<float> sg_b, su_b, so_b, rlog_b;
        std::vector<float> head_h_batch;
        std::vector<int> logit_gpos;
        std::vector<const float *> xf_ptrs;
        std::vector<float *> y_ptrs, y2_ptrs, y3_ptrs, vk_y_ptrs;
        std::vector<BlockQ8_0> b_q8;
        std::vector<BlockQ8_K> b_q8k;
        std::vector<PreQ8_0_32> b_pre32;
        std::vector<PreQ8_0_32> b_pre32_blk; // v6.1 DOTPROD contiguous block-interleaved [nb * B]
        bool pre32_blk_ready = false;
        std::vector<PreQ8_0_64> b_pre64;
        std::vector<const BlockQ8_0 *> q8_ptrs;
        std::vector<const BlockQ8_K *> q8k_ptrs;
        std::vector<const PreQ8_0_32 *> pre32_ptrs;
        std::vector<const PreQ8_0_64 *> pre64_ptrs;
        // Flat zero-malloc MoE grouped buffers (indexed by packed slot 0..B*K-1!)
        std::vector<BlockQ8_0> all_q8;
        std::vector<BlockQ8_0> all_had_q8;
        std::vector<BlockQ8_K> all_q8k;
        std::vector<PreQ8_0_64> all_pre;
        std::vector<TmacLut64> all_tmac;
        std::vector<int> exp_counts, exp_offsets, active_exps;
        std::vector<int> top_e_all, top_k_act, tok_slot;
        std::vector<float> top_w_all;
        std::vector<const float *> r_xf;
        std::vector<float *> r_dst;
        std::vector<int> bkt_tok;
        std::vector<float> bkt_w;
        std::vector<float> moe_tg, moe_tu, moe_out;
        std::vector<PreQ8_0_64> moe_mid_pre;
        std::vector<TmacLut64> moe_mid_tmac;
        std::vector<const PreQ8_0_64 *> moe_in_ptrs, moe_mid_ptrs;
        std::vector<const TmacLut64 *> moe_in_tmac_ptrs, moe_mid_tmac_ptrs;
        std::vector<const BlockQ8_0 *> moe_in_q8_ptrs, moe_mid_q8_ptrs;
        std::vector<const BlockQ8_K *> moe_in_q8k_ptrs, moe_mid_q8k_ptrs;
        std::vector<float *> moe_g_dsts, moe_u_dsts, moe_y_dsts;
        std::vector<BlockQ8_0> moe_mq8;
        std::vector<BlockQ8_K> moe_mq8k;
        // Dynamic LM head batch buffers (no fixed [68] cap!)
        std::vector<const float *> uc_xf;
        std::vector<const BlockQ8_0 *> uc_q8;
        std::vector<const BlockQ8_K *> uc_q8k;
        std::vector<const PreQ8_0_32 *> uc_pre32;
        std::vector<float *> uc_y;
        std::vector<float> m1_arr;
        std::vector<int32_t> top1_arr;
        std::vector<uint8_t> ok_arr, reachable;
        // Thread-local 32KB (FP16) / 64KB (FP32) S_tmp scratch for Zero-60MB-Copy speculative DeltaNet
        std::vector<SsmElem> spec_s_tmp;
        std::vector<SsmElem> spec_s_tree_pool; // Wave 10: ref-counted per-head tree S-state pool (nv * peak_slots * dk*dk)
        // PLE batch miss scratch
        std::vector<uint64_t> ple_rows;
        std::vector<uint8_t> ple_raw;
        std::vector<int> ple_misses;

        void ensure(int B, const Qwen4ExpConfig & cfg, int /*n_threads*/, bool is_tarkh = false) {
            if (B <= cap_B) return;
            cap_B = B;
            const int H = cfg.n_embd;
            const int HC = cfg.hc_count;
            const int HC_DIM = HC * H;
            const int LR = cfg.hc_lr;
            const int dk = cfg.ssm_d_state;
            const int nk = cfg.ssm_n_group;
            const int nv = cfg.ssm_dt_rank;
            const int k_dim = nk * dk;
            const int v_dim = nv * dk;
            const int qkvz_dim = 2 * k_dim + 2 * v_dim;
            const int q_dim = cfg.n_head * cfg.n_head_dim * 2;
            const int kv_dim = cfg.n_head_kv * cfg.n_head_dim;
            const int o_dim = cfg.n_head * cfg.n_head_dim;
            const int ple_dim = cfg.has_ple ? std::max(H, cfg.ple_n_heads * cfg.ple_head_dim) : H;
            const int max_k = std::max({HC_DIM, q_dim, o_dim, 2 * k_dim + v_dim, ple_dim});
            const int K = std::max(1, cfg.n_expert_used);
            const int MI = std::max(1, cfg.n_ff_exp);
            const int SI = std::max(1, cfg.n_ff_shexp);
            const int BK = B * K;

            res_b.resize(static_cast<size_t>(B) * HC_DIM);
            cur_b.resize(static_cast<size_t>(B) * H);
            out_b.resize(static_cast<size_t>(B) * H);
            if (cfg.has_ple) {
                ple_b.resize(static_cast<size_t>(B) * ple_dim);
                ple_key_b.resize(static_cast<size_t>(B) * HC_DIM);
                ple_val_b.resize(static_cast<size_t>(B) * H);
                ple_rows.resize(static_cast<size_t>(B) * cfg.ple_n_heads);
                ple_misses.reserve(static_cast<size_t>(B) * cfg.ple_n_heads);
                if (!is_tarkh) {
                    ple_raw.resize(static_cast<size_t>(B) * cfg.ple_n_heads * 72u);
                }
            }
            inj_b.resize(static_cast<size_t>(B) * HC);
            xn_b.resize(static_cast<size_t>(B) * HC_DIM);
            lo_b.resize(static_cast<size_t>(B) * LR);
            li_b.resize(static_cast<size_t>(B) * (LR + HC));
            gate_b.resize(static_cast<size_t>(B) * HC_DIM);
            qkvz_b.resize(static_cast<size_t>(B) * qkvz_dim);
            ba_b.resize(static_cast<size_t>(B) * 2 * nv);
            y_b.resize(static_cast<size_t>(B) * v_dim);
            q_b.resize(static_cast<size_t>(B) * q_dim);
            k_b.resize(static_cast<size_t>(B) * kv_dim);
            v_b.resize(static_cast<size_t>(B) * kv_dim);
            aout_b.resize(static_cast<size_t>(B) * o_dim);
            c_all.resize(static_cast<size_t>(B) * (cfg.n_rot / 2));
            s_all.resize(static_cast<size_t>(B) * (cfg.n_rot / 2));
            sg_b.resize(static_cast<size_t>(B) * SI);
            su_b.resize(static_cast<size_t>(B) * SI);
            so_b.resize(static_cast<size_t>(B) * H);
            rlog_b.resize(static_cast<size_t>(B) * cfg.n_expert);
            head_h_batch.reserve(static_cast<size_t>(B) * H);
            logit_gpos.reserve(B);
            xf_ptrs.resize(B);
            y_ptrs.resize(B);
            y2_ptrs.resize(B);
            y3_ptrs.resize(B);
            vk_y_ptrs.resize(B);
            if (!is_tarkh) {
                b_q8.resize(static_cast<size_t>(B) * (max_k / 32 + 2));
                b_q8k.resize(static_cast<size_t>(B) * (max_k / 256 + 2));
                b_pre32.resize(static_cast<size_t>(B) * (max_k / 32 + 2));
                b_pre32_blk.resize(static_cast<size_t>(B) * (max_k / 32 + 2));
                b_pre64.resize(static_cast<size_t>(B) * (max_k / 64 + 2));
                q8_ptrs.resize(B);
                q8k_ptrs.resize(B);
                pre32_ptrs.resize(B);
                pre64_ptrs.resize(B);
                all_q8.resize(static_cast<size_t>(B) * std::max(1, H / 32));
                all_had_q8.resize(static_cast<size_t>(B) * std::max(1, H / 32));
                all_q8k.resize(static_cast<size_t>(B) * (H / 256 + 2));
                all_pre.resize(static_cast<size_t>(B) * std::max(1, H / 64));
                all_tmac.resize(static_cast<size_t>(B) * std::max(1, H / 64));
            }
            exp_counts.resize(std::max(1, cfg.n_expert));
            exp_offsets.resize(std::max(1, cfg.n_expert) + 1);
            active_exps.reserve(std::max(1, cfg.n_expert));
            top_e_all.resize(BK);
            top_w_all.resize(BK);
            top_k_act.resize(B);
            tok_slot.resize(BK);
            r_xf.resize(B);
            r_dst.resize(B);
            bkt_tok.resize(BK);
            bkt_w.resize(BK);
            if (!is_tarkh) {
                moe_tg.resize(static_cast<size_t>(BK) * MI);
                moe_tu.resize(static_cast<size_t>(BK) * MI);
            }
            moe_out.resize(static_cast<size_t>(BK) * H);
            if (!is_tarkh) {
                moe_mid_pre.resize(static_cast<size_t>(BK) * std::max(1, MI / 64));
                moe_mid_tmac.resize(static_cast<size_t>(BK) * std::max(1, MI / 64));
                moe_in_ptrs.resize(BK);
                moe_mid_ptrs.resize(BK);
                moe_in_tmac_ptrs.resize(BK);
                moe_mid_tmac_ptrs.resize(BK);
                moe_in_q8_ptrs.resize(BK);
                moe_mid_q8_ptrs.resize(BK);
                moe_in_q8k_ptrs.resize(BK);
                moe_mid_q8k_ptrs.resize(BK);
                moe_g_dsts.resize(BK);
                moe_u_dsts.resize(BK);
                moe_y_dsts.resize(BK);
                moe_mq8.resize(static_cast<size_t>(BK) * (MI / 32 + 2));
                moe_mq8k.resize(static_cast<size_t>(BK) * (MI / 256 + 2));
                uc_xf.resize(B);
                uc_q8.resize(B);
                uc_q8k.resize(B);
                uc_pre32.resize(B);
                uc_y.resize(B);
                m1_arr.resize(B);
                top1_arr.resize(B);
                ok_arr.resize(B);
                reachable.resize(B);
            }
            spec_s_tmp.resize(static_cast<size_t>(nv) * dk * dk); // 2 MiB total vs 60 MiB old snapshot!
        }
    };
    BatchArena ba_;

    // Pre-computed RoPE cos/sin table for n_rot/2 frequencies
    std::vector<float> rope_inv_freq_;

    // Scratch buffers (ZERO malloc/free during decode!)
    std::vector<float> buf_emb_, res_hc_, cur_, block_out_, last_hidden_, logits_, ple_emb_;
    std::vector<float> ple_key_buf_, ple_val_buf_, ple_qry_buf_, ple_gated_buf_, ple_normed_buf_;
    std::vector<float> hc_xn_, hc_lo_inj_, hc_gate_;
    std::vector<float> qkvz_buf_, ba_buf_, ssm_y_all_, attn_q_full_, attn_k_, attn_v_, attn_out_;
    std::vector<float> router_logits_, pf_logits_, exp_outs_, moe_had_x_;
    // Note: vk_slab_pool_ MUST be declared before dense_pin_arena_ and exp_cache_ so it is destroyed LAST!
    VkLockedSlabPool vk_slab_pool_;
    RssAnonPinArena dense_pin_arena_;
    Qwen4ExpertSlabCache exp_cache_;
    std::vector<BlockQ8_0> moe_had_q8_;
    std::vector<BlockQ8_K> moe_had_q8k_;
    std::vector<std::vector<float>> exp_tg_, exp_tu_, exp_tmid_;
    std::vector<std::vector<BlockQ8_0>> exp_mq8_;
    std::vector<std::vector<BlockQ8_K>> exp_mq8k_;
    std::vector<std::vector<PreQ8_0_64>> exp_mpre_;
    std::vector<std::vector<TmacLut64>> exp_mtmac_;
    std::vector<float> sh_gate_, sh_up_, sh_out_;
    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<PreQ8_0_32> x_pre32_;
    std::vector<PreQ8_0_64> x_pre64_;
    std::vector<TmacLut64> x_tmac_;
    std::vector<std::vector<float>> batch_logits_, batch_hidden_, batch_res_hc_;

    // Zero-60MB-Copy Speculative verification recording state (NO 60 MiB spec_ssm_state_ duplicate!)
    bool spec_recording_ = false;
    bool spec_tree_mode_ = false;
    int spec_B_ = 0, spec_pos_ = 0, spec_rope_pos_ = 0, spec_ple_hist_pos_ = 0, tree_peak_slots_ = 1;
    size_t spec_tok_len_ = 0;
    std::vector<int> tree_parent_, tree_depth_, tree_child_cnt_, tree_anc_len_, tree_anc_list_;
    std::vector<int32_t> spec_tree_tokens_;
    std::vector<float> spec_ple_hist_, spec_rec_ple_;
    std::vector<std::vector<float>> spec_rec_conv_, spec_rec_kv_, spec_rec_ba_;

    // Wave 7: Zero-Extra-RAM PackedQ4_0 (1-stream 65.5 GB/s CPU NEON) + Zero-Copy Adreno 750 Vulkan UMA (531 GF/s prefill!)
    struct PackedQ4Slot {
        PackedQ4_0 packed;
        AdrenoVk::Buf vk_uma;
    };
    AdrenoVk vk_;
    bool vk_tarkh_active_ = false;
    bool vk_prefill_ran_ = false;
    qc::Qwen4VkDecode vk_decode_;
    qc::TarkhDeviceProfile device_profile_;
    bool vk_decode_active_ = false;
    bool vk_gpu_state_ahead_ = false;
    bool vk_spec_verified_on_gpu_ = false;
    int vk_kv_synced_pos_ = 0;
    int vk_debug_stop_layer_ = -1;
    std::vector<float> vk_batch_logits_flat_, vk_batch_hid_flat_;

    bool can_use_vk_decode(int B, bool is_spec) const {
        (void)is_spec;
        if (!vk_decode_active_ || !tarkh_mode_) return false;
        if (B <= 0 || B > qc::Qwen4VkDecode::kMaxB) return false;
        if (use_paged_kv_ || use_mflash_kv_) return false;
        if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f) return false;
        return true;
    }

    void evict_tarkh_cpu_pages_for_vk() {
#if defined(__linux__)
        if (!vk_decode_active_) return;
        const uint8_t * base = tarkh_file_.file_bytes();
        const size_t fsz = tarkh_file_.file_size();
        if (base && fsz > 0u) {
            const size_t pg = 4096u;
            const uintptr_t p0 = (reinterpret_cast<uintptr_t>(base) + pg - 1u) & ~(pg - 1u);
            const uintptr_t p1 = (reinterpret_cast<uintptr_t>(base) + fsz) & ~(pg - 1u);
            if (p1 > p0) {
                (void)::madvise(reinterpret_cast<void *>(p0), static_cast<size_t>(p1 - p0), MADV_DONTNEED);
            }
        }
#if defined(POSIX_FADV_DONTNEED)
        if (tarkh_file_.fd() >= 0) {
            (void)::posix_fadvise(tarkh_file_.fd(), 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
#endif
    }

    void init_vk_decode() {
        vk_decode_active_ = false;
        if (!tarkh_mode_ || use_paged_kv_ || use_mflash_kv_) return;
        const bool kv_v_q4 = (!kv_caches_.empty() && kv_caches_[0].v_q4);
        if (vk_decode_.init_weights(cfg_, layers_, rope_inv_freq_,
                                    tarkh_has_hc_head_, tarkh_hc_head_norm_,
                                    tarkh_hc_head_down_, tarkh_hc_head_up_,
                                    tarkh_lm_head_, opts_.max_ctx, kv_v_q4,
                                    df2_n_taps_, df2_tap_block_input_, df2_tap_slot_,
                                    tarkh_file_.file_bytes(), tarkh_file_.file_size(),
                                    tarkh_file_.fd())) {
            vk_decode_active_ = true;
            vk_gpu_state_ahead_ = false;
            vk_spec_verified_on_gpu_ = false;
            vk_kv_synced_pos_ = 0;
            evict_tarkh_cpu_pages_for_vk();
        }
    }

    void sync_vk_decode_from_cpu() {
        if (!vk_decode_active_) return;
        vk_decode_.sync_state_from_cpu(pos_, ple_hist_pos_, ple_conv_hist_,
                                       ssm_state_, ssm_conv_state_,
                                       cfg_.is_recr, full_attn_idx_, kv_caches_);
        vk_kv_synced_pos_ = pos_;
        // Drop CPU mmap pages warmed by prefill so GPU UMA VkQuantaPool owns RAM cleanly without kswapd pressure!
        evict_tarkh_cpu_pages_for_vk();
    }

    void flush_vk_decode_to_cpu() {
        if (!vk_decode_active_ || !vk_gpu_state_ahead_) return;
        ensure_kv_capacity(pos_);
        vk_decode_.sync_state_to_cpu(vk_kv_synced_pos_, pos_, ple_conv_hist_,
                                     ssm_state_, ssm_conv_state_,
                                     cfg_.is_recr, full_attn_idx_, kv_caches_);
        vk_kv_synced_pos_ = pos_;
        vk_gpu_state_ahead_ = false;
    }

public:
    void set_vk_debug_stop_layer(int l) { vk_debug_stop_layer_ = l; }
private:
    bool prefill_drop_cold_active_ = false;
    bool prefill_drop_cold_explicit_ = false;
    bool prefill_drop_cold_auto_allow_ = false;
    bool prefill_drop_cold_mid_ = false;
    bool prefill_drop_cold_auto_ = false;
    int64_t prefill_mem_avail_mib_ = 0;
    int64_t prefill_mem_free_mib_ = -1;
    int prefill_drop_exps_ = 0;
    size_t prefill_drop_bytes_ = 0;
    struct VkMoeScratch {
        std::vector<int> gpu_eids, cpu_eids, cpu_s1, cpu_s2;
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
            gpu_eids.clear(); cpu_eids.clear(); cpu_s1.clear(); cpu_s2.clear();
            gpu_tok_off.clear();
        }
    };
    VkMoeScratch vk_moe_scratch_;
    qc::QuantaExpertPool quanta_pool_;
    qc::QuantaExpertPool::LayerPlan qpool_plan_;
    std::vector<int> qpool_exec_order_;
    std::string vk_gpu_name_;
    uint64_t tarkh_file_bytes_ = 0;
    int64_t mem_avail_at_load_mib_ = 0;
    int64_t mem_total_at_load_mib_ = 0;
    size_t tarkh_page_size_ = 4096;
    bool tarkh_zipf_pin_enabled_ = true;
    bool tarkh_zipf_pin_active_ = false;
    std::vector<int> decode_layer_steps_;
    std::vector<std::vector<uint16_t>> decode_exp_hits_;
    int64_t cached_decode_mem_avail_mib_ = -1;
    int64_t cached_decode_mem_free_mib_ = -1;
    int decode_mem_check_steps_ = 0;
    int decode_mem_check_layer_ = -1;
    std::unordered_map<const TensorInfo *, PackedQ4Slot> packed_q4_;
    std::unordered_map<const TensorInfo *, PackedQ4_K> packed_q4k_;
    const TensorInfo * output_hot_pin_ = nullptr;
    const TensorInfo * output_sp_pin_ = nullptr;
    int output_hot_pin_rows_ = 0;
    int output_sp_start_ = 0;
    int output_sp_end_ = 0;
    int adreno_uma_count_ = 0;
    bool prepacked_q4_active_ = false;

    inline const PackedQ4Slot * find_packed_q4(const TensorInfo * t) const {
        if (!t || packed_q4_.empty()) return nullptr;
        auto it = packed_q4_.find(t);
        return (it != packed_q4_.end()) ? &it->second : nullptr;
    }

    inline const PackedQ4_K * find_packed_q4k(const TensorInfo * t) const {
        if (!t || packed_q4k_.empty()) return nullptr;
        auto it = packed_q4k_.find(t);
        return (it != packed_q4k_.end()) ? &it->second : nullptr;
    }

    // Wave 9: Pre-packed TileQ4_0_4r dense weight loader!
    // - With --no-pack-dense: Zero-RAM attach_external directly to read-only GGUF mmap (0 MiB RssAnon, 0.06s load).
    // - Default (pack_dense=true): fast memcpy of ALREADY-packed tiles into RssAnon + drop_tensor_page_cache()
    //   (~0.1s vs 2.5s online packing, moving 949 MiB OUT of Android's capped ~3.15 GiB Active(file) cache!).
    void attach_prepacked_q4_weights() {
        if (opts_.pack_dense && opts_.use_adreno_prefill) {
            vk_.init();
        }
        for (const auto & [name, t] : gguf_->tensors()) {
            if (!GgufFile::is_prepack_q4_4r_target(name, t)) continue;
            const int rows = static_cast<int>(t.ne[1]);
            const int cols = static_cast<int>(t.ne[0]);
            auto & slot = packed_q4_[&t];
            // Wave 10: Pre-packed Q4PACK4R tensors are already in exact TileQ4_0_4r layout in mmap!
            // Always attach zero-copy unless Adreno Vulkan UMA explicitly requires a VkBuffer copy
            // (cuts load time 0.98s->0.18s, RssAnon 1.12 GiB->148 MiB, and boosts S24 Ultra to 31.74 tok/s!).
            if (!opts_.pack_dense || !opts_.use_adreno_prefill) {
                slot.packed.attach_external(const_cast<uint8_t *>(t.data), rows, cols, 32);
            } else {
                const size_t bytes = PackedQ4_0::required_bytes(rows, cols, 32);
                const bool try_vk = opts_.use_adreno_prefill && vk_.unified_uma() &&
                                    ((rows & 3) == 0) && (static_cast<size_t>(rows) * cols >= 2048u * 512u);
                if (try_vk && vk_.alloc_uma(bytes, slot.vk_uma, /*prefer_cached=*/true) && slot.vk_uma.mapped) {
                    slot.packed.attach_external(slot.vk_uma.mapped, rows, cols, 32);
                    ++adreno_uma_count_;
                } else {
                    slot.packed.allocate(rows, cols, 32);
                }
                std::memcpy(slot.packed.tiles, t.data, bytes);
                gguf_->drop_tensor_page_cache(t);
            }
        }
        prepacked_q4_active_ = !packed_q4_.empty();
        // If user also explicitly asked to pack lm_head (and hot_head didn't disable it), pack output.weight too
        if (opts_.pack_dense && opts_.pack_lm_head && output_ && output_->type == TensorType::Q4_0) {
            pool_->begin_active();
            pack_one_q4(output_, false);
            pool_->end_active();
        }
    }

    // Wave 11: Explicit Android/Linux RAM Reservation (`--ram-reserve-mib`) + RssAnon LRU Expert Slab Cache!
    // Moves hot dense core + routed experts from disposable RssFile mmap into protected RssAnon (posix_memalign),
    // immediately evicting duplicate mmap pages so memory is never double-counted and Android kswapd cannot
    // evict model weights as cheap page cache!
    void init_ram_reservation() {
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
            const size_t max_dense = static_cast<size_t>(std::min(reserve_mib, 2304)) * 1024u * 1024u;
            pool_->begin_active();
            auto pack_pinned_q4_inplace = [&](const TensorInfo * ptr) {
                if (!ptr) return;
                if (ptr->type == TensorType::Q4_0) {
                    if (packed_q4_.find(ptr) != packed_q4_.end()) return;
                    const int rows = static_cast<int>(ptr->ne[1]);
                    const int cols = static_cast<int>(ptr->ne[0]);
                    if (rows < 4 || (rows & 3) != 0 || (cols & 31) != 0) return;
                    uint8_t * raw = const_cast<uint8_t *>(ptr->data);
                    const size_t g_bytes = 4u * ptr->row_bytes();
                    const int n_groups = rows / 4;
                    pool_->parallel_steal(n_groups, 16, [&](int g0, int g1) {
                        std::vector<TileQ4_0_4r> tmp;
                        for (int g = g0; g < g1; ++g) {
                            PackedQ4_0::pack_4rows_inplace(raw + static_cast<size_t>(g) * g_bytes, cols, tmp);
                        }
                    });
                    PackedQ4Slot slot;
                    slot.packed.attach_external(raw, rows, cols, 32);
                    packed_q4_.emplace(ptr, std::move(slot));
                } else if (ptr->type == TensorType::Q4_K) {
                    if (packed_q4k_.find(ptr) != packed_q4k_.end()) return;
                    const int rows = static_cast<int>(ptr->ne[1]);
                    const int cols = static_cast<int>(ptr->ne[0]);
                    if (rows < 4 || (rows & 3) != 0 || (cols & 255) != 0) return;
                    uint8_t * raw = const_cast<uint8_t *>(ptr->data);
                    const size_t g_bytes = 4u * ptr->row_bytes();
                    const int n_groups = rows / 4;
                    pool_->parallel_steal(n_groups, 16, [&](int g0, int g1) {
                        std::vector<TileQ4_K_4r> tmp;
                        for (int g = g0; g < g1; ++g) {
                            PackedQ4_K::pack_4rows_inplace(raw + static_cast<size_t>(g) * g_bytes, cols, tmp);
                        }
                    });
                    PackedQ4_K pk;
                    pk.attach_external(raw, rows, cols);
                    packed_q4k_.emplace(ptr, std::move(pk));
                }
            };
            auto pin_one = [&](const TensorInfo * & ptr, bool allow_inplace_pack = true) {
                if (!ptr) return;
                const TensorInfo * old_p = ptr;
                auto it = packed_q4_.find(old_p);
                if (it != packed_q4_.end() && (!it->second.packed.external_mem || it->second.vk_uma.buf)) {
                    return; // Already RssAnon-packed or Vulkan UMA — do not duplicate!
                }
                if (!dense_pin_arena_.pin_tensor(*gguf_, ptr, max_dense, /*min_avail_mib=*/750,
                                                 vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                                                 /*ext_hint_bytes=*/128ULL * 1024 * 1024)) return;
                if (it != packed_q4_.end()) {
                    PackedQ4Slot slot = std::move(it->second);
                    packed_q4_.erase(it);
                    if (!slot.vk_uma.buf && slot.packed.external_mem) {
                        slot.packed.tiles = reinterpret_cast<TileQ4_0_4r *>(const_cast<uint8_t *>(ptr->data));
                    }
                    packed_q4_.emplace(ptr, std::move(slot));
                } else if (allow_inplace_pack) {
                    pack_pinned_q4_inplace(ptr);
                }
            };
            auto pin_router_q8 = [&](const TensorInfo * & ptr) {
                if (!ptr) return;
                const int cols = static_cast<int>(ptr->ne[0]);
                const int rows = static_cast<int>(ptr->ne[1]);
                if (ptr->type == TensorType::F32 && cols > 0 && (cols & 31) == 0 && rows > 0) {
                    TensorInfo meta = *ptr;
                    meta.type = TensorType::Q8_0;
                    const size_t q8_rs = meta.row_bytes();
                    const size_t q8_nb = static_cast<size_t>(rows) * q8_rs;
                    const TensorInfo * new_ptr = nullptr;
                    uint8_t * dst = dense_pin_arena_.alloc_pinned_tensor(
                        meta, q8_nb, new_ptr, max_dense, /*min_avail_mib=*/750,
                        vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                        /*ext_hint_bytes=*/32ULL * 1024 * 1024);
                    if (dst && new_ptr) {
                        const float * src_f = reinterpret_cast<const float *>(ptr->data);
                        for (int r = 0; r < rows; ++r) {
                            quantize_q8_0(src_f + static_cast<size_t>(r) * cols,
                                          reinterpret_cast<BlockQ8_0 *>(dst + static_cast<size_t>(r) * q8_rs), cols);
                        }
                        evict_mmap_range(*gguf_, ptr);
                        ptr = new_ptr;
                        return;
                    }
                }
                pin_one(ptr, /*allow_inplace_pack=*/false);
            };
            for (int l = 0; l < cfg_.n_layer; ++l) {
                auto & ly = layers_[l];
                pin_one(ly.hc_attn_up); pin_one(ly.hc_attn_down_inject); pin_one(ly.hc_attn_down); pin_one(ly.hc_attn_inject);
                pin_one(ly.hc_ffn_up);  pin_one(ly.hc_ffn_down_inject);  pin_one(ly.hc_ffn_down);  pin_one(ly.hc_ffn_inject);
                if (ly.is_recr) {
                    pin_one(ly.wqkv_z); pin_one(ly.ssm_beta_alpha); pin_one(ly.ssm_out);
                } else {
                    pin_one(ly.wq); pin_one(ly.wk); pin_one(ly.wv); pin_one(ly.wo);
                }
                if (ly.is_ple) { pin_one(ly.ple_key); pin_one(ly.ple_value); }
                pin_router_q8(ly.ffn_gate_inp);
                pin_one(ly.ffn_gate_shexp); pin_one(ly.ffn_up_shexp); pin_one(ly.ffn_down_shexp);
            }
            pin_one(hc_head_down_); pin_one(hc_head_up_);
            // Wave 15 (P0-3): Hot-64K + Special-tokens partial pin of output.weight (+293 MiB locked RAM freed, 0-ULP exact!)
            if (output_ && output_ != tok_embd_) {
                const int V = cfg_.n_vocab;
                if (opts_.hot_head_tau > 0.0f && V > 65536 && total_mib < 13000 && packed_q4_.find(output_) == packed_q4_.end()) {
                    const int hot_n = 65536;
                    const int sp_start = std::max(hot_n, std::min(V, 248040));
                    const int sp_end   = std::min(V, 248076);
                    output_hot_pin_ = dense_pin_arena_.pin_tensor_rows(
                        *gguf_, output_, 0, hot_n, max_dense, /*min_avail_mib=*/750,
                        vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                        /*ext_hint_bytes=*/128ULL * 1024 * 1024, /*evict_full_mmap=*/false);
                    if (output_hot_pin_) {
                        output_hot_pin_rows_ = hot_n;
                        pack_pinned_q4_inplace(output_hot_pin_);
                        if (sp_end > sp_start) {
                            output_sp_pin_ = dense_pin_arena_.pin_tensor_rows(
                                *gguf_, output_, sp_start, sp_end, max_dense, /*min_avail_mib=*/750,
                                vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                                /*ext_hint_bytes=*/4ULL * 1024 * 1024, /*evict_full_mmap=*/true);
                            if (output_sp_pin_) {
                                output_sp_start_ = sp_start;
                                output_sp_end_ = sp_end;
                            }
                        } else {
                            evict_mmap_range(*gguf_, output_);
                        }
                    } else {
                        pin_one(output_, /*allow_inplace_pack=*/true);
                    }
                } else {
                    pin_one(output_, /*allow_inplace_pack=*/true);
                }
            }
            pool_->end_active();
        } else {
            // Even without full RAM reservation, compact huge F32 MoE routers (84 MiB -> 22 MiB Q8_0:
            // net -62 MiB RAM + 4x less router DRAM + ARMv8.2 SDOT / i8mm batch GEMM!)
            const size_t max_router = 64ULL * 1024u * 1024u;
            pool_->begin_active();
            for (int l = 0; l < cfg_.n_layer; ++l) {
                const TensorInfo * & ptr = layers_[l].ffn_gate_inp;
                if (!ptr || ptr->type != TensorType::F32) continue;
                const int cols = static_cast<int>(ptr->ne[0]);
                const int rows = static_cast<int>(ptr->ne[1]);
                if (cols <= 0 || (cols & 31) != 0 || rows <= 0) continue;
                TensorInfo meta = *ptr;
                meta.type = TensorType::Q8_0;
                const size_t q8_rs = meta.row_bytes();
                const size_t q8_nb = static_cast<size_t>(rows) * q8_rs;
                const TensorInfo * new_ptr = nullptr;
                uint8_t * dst = dense_pin_arena_.alloc_pinned_tensor(
                    meta, q8_nb, new_ptr, max_router, /*min_avail_mib=*/256);
                if (dst && new_ptr) {
                    const float * src_f = reinterpret_cast<const float *>(ptr->data);
                    pool_->parallel_steal(rows, 16, [&](int r0, int r1) {
                        for (int r = r0; r < r1; ++r) {
                            quantize_q8_0(src_f + static_cast<size_t>(r) * cols,
                                          reinterpret_cast<BlockQ8_0 *>(dst + static_cast<size_t>(r) * q8_rs), cols);
                        }
                    });
                    evict_mmap_range(*gguf_, ptr);
                    ptr = new_ptr;
                }
            }
            pool_->end_active();
        }

        // Evict routed expert file-cache pages FIRST so MemAvailable reflects true free RAM!
        if (gguf_->fd() >= 0 && (opts_.expert_cache_mib > 0 || reserve_mib > 0)) {
            for (int l = 0; l < cfg_.n_layer; ++l) {
                evict_mmap_range(*gguf_, layers_[l].ffn_gate_exps);
                evict_mmap_range(*gguf_, layers_[l].ffn_up_exps);
                evict_mmap_range(*gguf_, layers_[l].ffn_down_exps);
                if (layers_[l].is_gemq_layer()) {
                    evict_mmap_range(*gguf_, layers_[l].ffn_gate_exps_q4);
                    evict_mmap_range(*gguf_, layers_[l].ffn_up_exps_q4);
                    evict_mmap_range(*gguf_, layers_[l].ffn_down_exps_q4);
                }
            }
        }
        int slab_mib = opts_.expert_cache_mib;
        if (slab_mib <= 0 && reserve_mib > 0) {
            int rem = reserve_mib - dense_pin_arena_.pinned_mib() - 256;
            // Live ZRAM-thrash guard: allow up to 52% of total RAM on >=10 GiB phones (e.g. 5.76 GiB on S24 Ultra
            // so 112E fits 100% RAM-resident with zero misses!), and clamp anything above that to MemAvailable - 600 MiB!
            const int64_t avail_now = read_linux_mem_avail_mib();
            const int64_t safe_unclamped = (total_mib >= 10000) ? ((total_mib * 52) / 100 - dense_pin_arena_.pinned_mib()) : 0;
            if (avail_now > 0 && rem > safe_unclamped) {
                const int live_cap = static_cast<int>(std::max<int64_t>(safe_unclamped, std::max<int64_t>(256, avail_now - 600)));
                rem = std::min(rem, live_cap);
            }
            if (rem >= 256) slab_mib = rem;
        }
        if (slab_mib > 0 && gguf_->fd() >= 0) {
            exp_cache_.init(*gguf_, cfg_.n_layer, cfg_.n_expert, layers_, slab_mib, opts_.io_threads,
                            opts_.use_tmac && !cfg_.q2_vq256, cfg_.n_ff_exp, cfg_.n_embd, vk_ptr);
        }
    }

    void pack_one_q4(const TensorInfo * src, bool allow_vk_uma) {
        if (!src || src->type != TensorType::Q4_0) return;
        const int rows = static_cast<int>(src->ne[1]);
        const int cols = static_cast<int>(src->ne[0]);
        if (rows < 4 || (cols & 31) != 0) return;
        auto & slot = packed_q4_[src];
        const size_t bytes = PackedQ4_0::required_bytes(rows, cols, 32);
        const bool try_vk = allow_vk_uma && opts_.use_adreno_prefill && vk_.unified_uma() &&
                            ((rows & 3) == 0) && (static_cast<size_t>(rows) * cols >= 2048u * 512u);
        if (try_vk && vk_.alloc_uma(bytes, slot.vk_uma, /*prefer_cached=*/true) && slot.vk_uma.mapped) {
            slot.packed.attach_external(slot.vk_uma.mapped, rows, cols, 32);
            ++adreno_uma_count_;
        } else {
            slot.packed.allocate(rows, cols, 32);
        }
        const int n_groups = (rows + 3) / 4;
        pool_->parallel_steal(n_groups, 16, [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g) slot.packed.pack_row_group(*src, g * 4);
        });
        if (slot.vk_uma.mapped) vk_.flush_uma(slot.vk_uma);
        gguf_->drop_tensor_page_cache(*src);
    }

    void pack_dense_q4_weights() {
        std::vector<std::pair<const TensorInfo *, bool>> list;
        auto add = [&](const TensorInfo * t, bool allow_vk) {
            if (t && t->type == TensorType::Q4_0) list.emplace_back(t, allow_vk);
        };
        for (const auto & ly : layers_) {
            add(ly.hc_attn_down_inject, true);
            add(ly.hc_attn_down,        false);
            add(ly.hc_attn_up,          true);
            add(ly.hc_ffn_down_inject,  true);
            add(ly.hc_ffn_down,         false);
            add(ly.hc_ffn_up,           true);
            if (ly.is_recr) {
                add(ly.wqkv_z,         true);
                add(ly.ssm_beta_alpha, false);
                add(ly.ssm_out,        true);
            } else {
                add(ly.wq, true);
                add(ly.wk, false);
                add(ly.wv, false);
                add(ly.wo, true);
            }
            if (ly.is_ple) {
                add(ly.ple_key,   false);
                add(ly.ple_value, false);
            }
            add(ly.ffn_gate_shexp, true);
            add(ly.ffn_up_shexp,   true);
            add(ly.ffn_down_shexp, true);
        }
        add(hc_head_down_, false);
        add(hc_head_up_,   false);
        if (opts_.pack_lm_head) add(output_, false); // CPU PackedQ4_0 (avoids huge 272 MiB single VkBuffer)
        if (list.empty()) return;

        if (opts_.use_adreno_prefill) vk_.init();
        packed_q4_.reserve(list.size() * 2);
        pool_->begin_active();
        for (const auto & item : list) pack_one_q4(item.first, item.second);
        pool_->end_active();
    }

    static inline float silu_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return x;
        return x / (1.0f + std::exp(-x));
    }
    static inline float sigmoid_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return 1.0f;
        return 1.0f / (1.0f + std::exp(-x));
    }
    static inline float softplus_f(float x) {
        if (x >  20.0f) return x;
        if (x < -80.0f) return 0.0f;
        return std::log1p(std::exp(x));
    }

    void load_config() {
        const std::string p = "qwen4exp.";
        cfg_.n_layer        = static_cast<int>(gguf_->get_u32(p + "block_count", 40));
        cfg_.n_embd         = static_cast<int>(gguf_->get_u32(p + "embedding_length", 2048));
        cfg_.n_head         = static_cast<int>(gguf_->get_u32(p + "attention.head_count", 16));
        cfg_.n_head_kv      = static_cast<int>(gguf_->get_u32(p + "attention.head_count_kv", 2));
        cfg_.n_head_dim     = static_cast<int>(gguf_->get_u32(p + "attention.key_length", 256));
        cfg_.n_rot          = static_cast<int>(gguf_->get_u32(p + "rope.dimension_count", 64));
        cfg_.n_ff_exp       = static_cast<int>(gguf_->get_u32(p + "expert_feed_forward_length", 512));
        cfg_.n_ff_shexp     = static_cast<int>(gguf_->get_u32(p + "expert_shared_feed_forward_length", 512));
        cfg_.n_expert       = static_cast<int>(gguf_->get_u32(p + "expert_count", 256));
        cfg_.n_expert_used  = static_cast<int>(gguf_->get_u32(p + "expert_used_count", 8));
        if (opts_.override_k > 0) cfg_.n_expert_used = opts_.override_k;
        cfg_.hc_count       = static_cast<int>(gguf_->get_u32(p + "hyper_connection.count",
                                               gguf_->get_u32(p + "hc_count", 4)));
        cfg_.hc_lr          = static_cast<int>(gguf_->get_u32(p + "hyper_connection.low_rank",
                                               gguf_->get_u32(p + "hc_low_rank", 256)));
        cfg_.ssm_d_state    = static_cast<int>(gguf_->get_u32(p + "ssm.state_size", 128));
        cfg_.ssm_n_group    = static_cast<int>(gguf_->get_u32(p + "ssm.group_count", 16));
        cfg_.ssm_dt_rank    = static_cast<int>(gguf_->get_u32(p + "ssm.time_step_rank", 32));
        cfg_.ssm_conv_k     = static_cast<int>(gguf_->get_u32(p + "ssm.conv_kernel", 4));
        cfg_.rms_eps        = gguf_->get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.rope_theta     = gguf_->get_f32(p + "rope.freq_base", 10000000.0f);
        if (const auto * ms = gguf_->get_kv(p + "rope.dimension_sections"); ms && ms->arr_i.size() >= 3) {
            for (int d = 0; d < 4; ++d) {
                cfg_.mrope_sections[d] = (static_cast<size_t>(d) < ms->arr_i.size())
                                         ? static_cast<int>(ms->arr_i[static_cast<size_t>(d)]) : 0;
            }
        }
        cfg_.ple_image_token_id = static_cast<int32_t>(gguf_->get_u32(p + "ple.image_token_id", 248056));
        cfg_.hadamard_moe_seed = gguf_->get_u32(p + "hadamard.moe_seed", gguf_->get_u32("quanta.had_seed", 0u));
        cfg_.hadamard_moe_mask = gguf_->get_u32(p + "hadamard.moe_mask", gguf_->get_u32("quanta.had_mask", 0u));
        cfg_.q2_sym            = (gguf_->get_u32(p + "hadamard.q2_sym", gguf_->get_u32("quanta.q2_sym", 0u)) != 0u);
        cfg_.q2_vq16           = (gguf_->get_u32(p + "hadamard.q2_vq16", gguf_->get_u32("quanta.q2_vq16", 0u)) != 0u);
        cfg_.q2_vq256          = (gguf_->get_u32(p + "hadamard.q2_vq256", gguf_->get_u32("quanta.q2_vq256", 0u)) != 0u);
        cfg_.gemq_mixed        = (gguf_->get_u32(p + "gemq_mixed", gguf_->get_u32("quanta.gemq_mixed", 0u)) != 0u);

        // Recurrent layer mask
        cfg_.is_recr.assign(cfg_.n_layer, true);
        int full_interval = static_cast<int>(gguf_->get_u32(p + "full_attention_interval", 4));
        if (const auto * rec_kv = gguf_->get_kv(p + "attention.recurrent_layers")) {
            if (rec_kv->arr_b.size() >= static_cast<size_t>(cfg_.n_layer)) {
                for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = rec_kv->arr_b[l];
            } else {
                for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = ((l + 1) % full_interval != 0);
            }
        } else {
            for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = ((l + 1) % full_interval != 0);
        }

        // PLE metadata (supports both canonical qwen4exp.ple.* and underscore fallback)
        const auto * ple_kv = gguf_->get_kv(p + "ple.layers");
        if (!ple_kv) ple_kv = gguf_->get_kv(p + "ple_layers");
        if (ple_kv && !ple_kv->arr_i.empty()) {
            cfg_.has_ple = true;
            cfg_.ple_layer = static_cast<int>(ple_kv->arr_i[0]);
            cfg_.ple_ngram_size = static_cast<int>(gguf_->get_u32(p + "ple.ngram_size",
                                                   gguf_->get_u32(p + "ple_ngram_size", 3)));
            cfg_.ple_heads_per_ngram = static_cast<int>(gguf_->get_u32(p + "ple.heads_per_ngram",
                                                        gguf_->get_u32(p + "ple_heads_per_ngram", 8)));
            cfg_.ple_n_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
            cfg_.ple_head_dim = static_cast<int>(gguf_->get_u32(p + "embedding_length_per_layer_input", 128));
            cfg_.ple_conv_k = static_cast<int>(gguf_->get_u32(p + "ple.conv_kernel",
                                               gguf_->get_u32(p + "ple_conv_kernel", 4)));
            cfg_.ple_eos_token_id = static_cast<int32_t>(gguf_->get_u32(p + "ple.eos_token_id",
                                                         gguf_->get_u32(p + "ple_eos_token_id", 248044)));
            const auto * mk = gguf_->get_kv(p + "ple.layer_multipliers");
            if (!mk) mk = gguf_->get_kv(p + "ple_layer_multipliers");
            if (mk) {
                for (auto v : mk->arr_i) cfg_.ple_mults.push_back(static_cast<uint64_t>(v));
            }
            const auto * ok = gguf_->get_kv(p + "ple.head_offsets");
            if (!ok) ok = gguf_->get_kv(p + "ple_head_offsets");
            if (ok) {
                for (auto v : ok->arr_i) cfg_.ple_offsets.push_back(static_cast<uint64_t>(v));
            }
            const auto * vk = gguf_->get_kv(p + "ple.head_vocab_sizes");
            if (!vk) vk = gguf_->get_kv(p + "ple_head_vocab_sizes");
            if (vk) {
                for (auto v : vk->arr_i) cfg_.ple_vsizes.push_back(static_cast<uint64_t>(v));
            }
            if (cfg_.ple_mults.size() < static_cast<size_t>(cfg_.ple_ngram_size) ||
                cfg_.ple_offsets.size() < static_cast<size_t>(cfg_.ple_n_heads) ||
                cfg_.ple_vsizes.size() < static_cast<size_t>(cfg_.ple_n_heads)) {
                cfg_.has_ple = false;
            }
        }
    }

    void load_tensors() {
        tok_embd_ = &gguf_->require("token_embd.weight");
        cfg_.n_vocab = static_cast<int>(tok_embd_->ne[1]);
        output_ = gguf_->find("output.weight");
        if (!output_) output_ = tok_embd_;
        output_raw_ = output_;
        embd_file_off_ = gguf_->tensor_file_offset(*tok_embd_);
        embd_row_bytes_ = tok_embd_->row_bytes();
        if (opts_.embd_cache_mib > 0 && tok_embd_ != output_ && gguf_->fd() >= 0) {
            embd_cache_.init(opts_.embd_cache_mib, embd_row_bytes_);
            embd_raw_buf_.resize(embd_row_bytes_);
        }
        hc_head_norm_ = &gguf_->require("output_hc_norm.weight");
        hc_head_down_ = &gguf_->require("output_hc_down.weight");
        hc_head_up_   = &gguf_->require("output_hc_up.weight");

        if (cfg_.has_ple) {
            ple_table_ = gguf_->find("per_layer_token_embd.weight");
            if (ple_table_) {
                ple_file_off_ = gguf_->tensor_file_offset(*ple_table_);
                ple_row_bytes_ = ple_table_->row_bytes();
                ple_cache_.init(opts_.ple_cache_mib, ple_row_bytes_);
            } else {
                cfg_.has_ple = false;
            }
        }

        layers_.resize(cfg_.n_layer);
        full_attn_idx_.assign(cfg_.n_layer, -1);
        int n_full = 0;

        for (int l = 0; l < cfg_.n_layer; ++l) {
            auto & ly = layers_[l];
            std::string p = "blk." + std::to_string(l) + ".";
            ly.is_recr = cfg_.is_recr[l];
            ly.is_ple = (cfg_.has_ple && l == cfg_.ple_layer);

            ly.hc_attn_norm        = &gguf_->require(p + "hc_attn_norm.weight");
            ly.hc_attn_up          = &gguf_->require(p + "hc_attn_up.weight");
            ly.hc_attn_down_inject = gguf_->find(p + "hc_attn_down_inject.weight");
            if (!ly.hc_attn_down_inject) {
                ly.hc_attn_down   = &gguf_->require(p + "hc_attn_down.weight");
                ly.hc_attn_inject = &gguf_->require(p + "hc_attn_inject.weight");
            }
            ly.hc_ffn_norm        = &gguf_->require(p + "hc_ffn_norm.weight");
            ly.hc_ffn_up          = &gguf_->require(p + "hc_ffn_up.weight");
            ly.hc_ffn_down_inject = gguf_->find(p + "hc_ffn_down_inject.weight");
            if (!ly.hc_ffn_down_inject) {
                ly.hc_ffn_down   = &gguf_->require(p + "hc_ffn_down.weight");
                ly.hc_ffn_inject = &gguf_->require(p + "hc_ffn_inject.weight");
            }

            if (ly.is_recr) {
                ly.wqkv_z         = &gguf_->require(p + "attn_qkv_gate.weight");
                ly.ssm_conv1d     = &gguf_->require(p + "ssm_conv1d.weight");
                ly.ssm_dt         = &gguf_->require(p + "ssm_dt.bias");
                ly.ssm_a          = &gguf_->require(p + "ssm_a");
                ly.ssm_beta_alpha = &gguf_->require(p + "ssm_beta_alpha.weight");
                ly.ssm_norm       = &gguf_->require(p + "ssm_norm.weight");
                ly.ssm_out        = &gguf_->require(p + "ssm_out.weight");
                const int v_dim = cfg_.ssm_dt_rank * cfg_.ssm_d_state;
                const int qkvz_dim = static_cast<int>(ly.wqkv_z->ne[1]);
                ly.lora_wqkv_z    = find_dense_lora(*gguf_, p + "attn_qkv_gate", cfg_.n_embd, qkvz_dim);
                ly.lora_ssm_z     = find_dense_lora(*gguf_, p + "ssm_z",         cfg_.n_embd, v_dim);
                ly.lora_ssm_out   = find_dense_lora(*gguf_, p + "ssm_out",       v_dim,       cfg_.n_embd);
            } else {
                full_attn_idx_[l] = n_full++;
                ly.wq     = &gguf_->require(p + "attn_q.weight");
                ly.wk     = &gguf_->require(p + "attn_k.weight");
                ly.wv     = &gguf_->require(p + "attn_v.weight");
                ly.wo     = &gguf_->require(p + "attn_output.weight");
                ly.q_norm = &gguf_->require(p + "attn_q_norm.weight");
                ly.k_norm = &gguf_->require(p + "attn_k_norm.weight");
                ly.idx_q_proj = gguf_->find(p + "indexer.q_proj.weight");
                ly.idx_k_proj = gguf_->find(p + "indexer.k_proj.weight");
                ly.idx_q_norm = gguf_->find(p + "indexer.q_norm.weight");
                ly.idx_k_norm = gguf_->find(p + "indexer.k_norm.weight");
                ly.lora_wq = find_dense_lora(*gguf_, p + "attn_q",      cfg_.n_embd, static_cast<int>(ly.wq->ne[1]));
                ly.lora_wk = find_dense_lora(*gguf_, p + "attn_k",      cfg_.n_embd, static_cast<int>(ly.wk->ne[1]));
                ly.lora_wv = find_dense_lora(*gguf_, p + "attn_v",      cfg_.n_embd, static_cast<int>(ly.wv->ne[1]));
                ly.lora_wo = find_dense_lora(*gguf_, p + "attn_output", static_cast<int>(ly.wo->ne[0]), cfg_.n_embd);
            }

            if (ly.is_ple) {
                ly.ple_key        = &gguf_->require(p + "ple_key.weight");
                ly.ple_value      = &gguf_->require(p + "ple_value.weight");
                ly.ple_norm_key   = &gguf_->require(p + "ple_norm_key.weight");
                ly.ple_norm_query = &gguf_->require(p + "ple_norm_query.weight");
                ly.ple_norm_conv  = &gguf_->require(p + "ple_norm_conv.weight");
                ly.ple_conv1d     = &gguf_->require(p + "ple_conv1d.weight");
            }

            ly.ffn_gate_inp       = &gguf_->require(p + "ffn_gate_inp.weight");
            ly.ffn_gate_exps      = &gguf_->require(p + "ffn_gate_exps.weight");
            ly.ffn_up_exps        = &gguf_->require(p + "ffn_up_exps.weight");
            ly.ffn_down_exps      = &gguf_->require(p + "ffn_down_exps.weight");
            ly.ffn_gate_exps_q4   = gguf_->find(p + "ffn_gate_exps_q4.weight");
            ly.ffn_up_exps_q4     = gguf_->find(p + "ffn_up_exps_q4.weight");
            ly.ffn_down_exps_q4   = gguf_->find(p + "ffn_down_exps_q4.weight");
            if (const auto * gm = gguf_->find(p + "exp_gemq_map")) {
                ly.exp_gemq_map = reinterpret_cast<const int16_t *>(gm->data);
                cfg_.gemq_mixed = true;
            }
            ly.ffn_gate_inp_shexp = gguf_->find(p + "ffn_gate_inp_shexp.weight");
            ly.ffn_gate_shexp     = gguf_->find(p + "ffn_gate_shexp.weight");
            ly.ffn_up_shexp       = gguf_->find(p + "ffn_up_shexp.weight");
            ly.ffn_down_shexp     = gguf_->find(p + "ffn_down_shexp.weight");
            if (ly.ffn_gate_shexp) ly.lora_sh_gate = find_dense_lora(*gguf_, p + "ffn_gate_shexp", cfg_.n_embd, cfg_.n_ff_shexp);
            if (ly.ffn_up_shexp)   ly.lora_sh_up   = find_dense_lora(*gguf_, p + "ffn_up_shexp",   cfg_.n_embd, cfg_.n_ff_shexp);
            if (ly.ffn_down_shexp) ly.lora_sh_down = find_dense_lora(*gguf_, p + "ffn_down_shexp", cfg_.n_ff_shexp, cfg_.n_embd);
            if (cfg_.hadamard_moe_mask & 1u) {
                ly.had_in_signs.resize(cfg_.n_embd);
                hadamard_make_signs(cfg_.hadamard_moe_seed, l, 0, cfg_.n_embd, ly.had_in_signs.data());
            }
            if (cfg_.hadamard_moe_mask & 2u) {
                ly.had_mid_signs.resize(cfg_.n_ff_exp);
                hadamard_make_signs(cfg_.hadamard_moe_seed, l, 1, cfg_.n_ff_exp, ly.had_mid_signs.data());
            }
        }
        // Sync actual expert count from tensor dims
        cfg_.n_expert = static_cast<int>(layers_[0].ffn_gate_inp->ne[1]);
        {
            const int mf_env = qc::read_mflash_kv_env();
            const bool mf_req = (mf_env == 1) || (opts_.kv_mflash && !opts_.kv_mflash_disable && mf_env != 0);
            use_paged_kv_ = !mf_req && !opts_.kv_spill_dir.empty() && n_full > 0;
        }
        if (use_paged_kv_) {
            std::vector<bool> is_swa(static_cast<size_t>(n_full), false);
            const int hot_toks = std::max(
                PagedKvStore::kPageSize,
                opts_.kv_ram_hot_tokens > 0
                    ? std::min(opts_.max_ctx, opts_.kv_ram_hot_tokens)
                    : std::min(opts_.max_ctx, 8192));
            kv_paged_.init(n_full, is_swa, opts_.max_ctx, 0,
                           cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_spill_dir,
                           hot_toks, opts_.kv_cold_q4, /*enable_quest=*/false);
        }
        if (opts_.kv_binkv_q4) opts_.kv_binkv = true;
        if (opts_.kv_binkv && opts_.kv_sparse_k <= 0) opts_.kv_sparse_k = 256;
        init_mflash_kv_if_enabled(n_full);
        kv_caches_.resize(n_full);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const int kvi = full_attn_idx_[l];
            if (kvi < 0) continue;
            const auto & ly = layers_[l];
            const bool has_qsa = (!opts_.kv_binkv && opts_.kv_sparse_k > 0 && ly.idx_q_proj && ly.idx_k_proj && ly.idx_q_norm && ly.idx_k_norm &&
                                  ly.idx_k_proj->ne[1] == KvCacheQ8::kQsaDim && ly.idx_q_proj->ne[1] == 4 * KvCacheQ8::kQsaDim);
            if (use_paged_kv_ || use_mflash_kv_) {
                kv_caches_[kvi].init_sparse_only(opts_.max_ctx, cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_k8v4, has_qsa, opts_.kv_binkv);
            } else {
                kv_caches_[kvi].init(opts_.max_ctx, cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_k8v4, has_qsa, opts_.kv_binkv);
            }
        }
        publish_kv_ram_bytes();
    }

    void init_buffers() {
        const int H = cfg_.n_embd;
        const int HC_DIM = cfg_.hc_count * H;
        const int k_dim = cfg_.ssm_n_group * cfg_.ssm_d_state;
        const int v_dim = cfg_.ssm_dt_rank * cfg_.ssm_d_state;
        const int c_dim = 2 * k_dim + v_dim;

        ssm_conv_state_.resize(cfg_.n_layer);
        ssm_state_.resize(cfg_.n_layer);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            if (cfg_.is_recr[l]) {
                ssm_conv_state_[l].assign(static_cast<size_t>(cfg_.ssm_conv_k - 1) * c_dim, 0.0f);
                ssm_state_[l].assign(static_cast<size_t>(cfg_.ssm_dt_rank) * cfg_.ssm_d_state * cfg_.ssm_d_state, static_cast<SsmElem>(0.0f));
            }
        }
        if (cfg_.has_ple) {
            const int hist = (cfg_.ple_conv_k - 1) * cfg_.ple_ngram_size;
            ple_conv_hist_.assign(static_cast<size_t>(hist + 1) * HC_DIM, 0.0f);
            ple_emb_.resize(static_cast<size_t>(std::max(H, cfg_.ple_n_heads * cfg_.ple_head_dim)));
        }

        rope_inv_freq_.resize(cfg_.n_rot / 2);
        for (int i = 0; i < cfg_.n_rot / 2; ++i) {
            rope_inv_freq_[i] = 1.0f / std::pow(cfg_.rope_theta, (2.0f * i) / cfg_.n_rot);
        }

        buf_emb_.resize(H);
        res_hc_.resize(HC_DIM);
        cur_.resize(H);
        block_out_.resize(H);
        last_hidden_.resize(H);
        logits_.resize(cfg_.n_vocab);
        ple_key_buf_.resize(HC_DIM);
        ple_val_buf_.resize(H);
        ple_qry_buf_.resize(HC_DIM);
        ple_gated_buf_.resize(HC_DIM);
        ple_normed_buf_.resize(HC_DIM);
        hc_xn_.resize(HC_DIM);
        hc_lo_inj_.resize(cfg_.hc_lr + cfg_.hc_count);
        hc_gate_.resize(HC_DIM);
        qkvz_buf_.resize(c_dim + v_dim);
        ba_buf_.resize(2 * cfg_.ssm_dt_rank);
        ssm_y_all_.resize(v_dim);
        attn_q_full_.resize(cfg_.n_head * cfg_.n_head_dim * 2);
        attn_k_.resize(cfg_.n_head_kv * cfg_.n_head_dim);
        attn_v_.resize(cfg_.n_head_kv * cfg_.n_head_dim);
        attn_out_.resize(cfg_.n_head * cfg_.n_head_dim);
        router_logits_.resize(std::max(1, cfg_.n_expert));
        pf_logits_.resize(std::max(1, cfg_.n_expert));
        moe_had_x_.resize(H);
        moe_had_q8_.resize(H / 32 + 4);
        moe_had_q8k_.resize(H / 256 + 4);
        const int K = std::max(1, cfg_.n_expert_used);
        const int MI = std::max(1, cfg_.n_ff_exp);
        exp_outs_.resize(static_cast<size_t>(K) * H);
        exp_tg_.assign(K, std::vector<float>(MI));
        exp_tu_.assign(K, std::vector<float>(MI));
        exp_tmid_.assign(K, std::vector<float>(MI));
        exp_mq8_.assign(K, std::vector<BlockQ8_0>(MI / 32 + 2));
        exp_mq8k_.assign(K, std::vector<BlockQ8_K>(MI / 256 + 2));
        exp_mpre_.assign(K, std::vector<PreQ8_0_64>(MI / 64 + 2));
        exp_mtmac_.assign(K, std::vector<TmacLut64>(MI / 64 + 2));
        sh_gate_.resize(std::max(1, cfg_.n_ff_shexp));
        sh_up_.resize(std::max(1, cfg_.n_ff_shexp));
        sh_out_.resize(H);
        if (tarkh_mode_) {
            tarkh_moe_gu_tmp_.resize(static_cast<size_t>(K) * static_cast<size_t>(2 * MI));
        }

        const int ple_dim = cfg_.has_ple ? std::max(H, cfg_.ple_n_heads * cfg_.ple_head_dim) : H;
        const int max_k = std::max({HC_DIM, c_dim, cfg_.n_head * cfg_.n_head_dim, ple_dim});
        x_q8_.resize(max_k / 32 + 4);
        x_q8k_.resize(max_k / 256 + 4);
        x_pre32_.resize(max_k / 32 + 4);
        x_pre64_.resize(max_k / 64 + 4);
        x_tmac_.resize(max_k / 64 + 4);
    }

    static inline bool needs_q8k(TensorType t) {
        return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K ||
               t == TensorType::IQ2_XXS || t == TensorType::IQ2_XS || t == TensorType::IQ1_S ||
               t == TensorType::IQ1_M;
    }

    void quantize_input(const float * x, int k, TensorType t) {
        if (t == TensorType::F32) return;
        if (needs_q8k(t)) {
            quantize_q8_K(x, x_q8k_.data(), k);
        } else {
            quantize_q8_0(x, x_q8_.data(), k);
            if (t == TensorType::Q2_0) prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), k);
            else if (t == TensorType::Q4_0 || t == TensorType::Q8_0) prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), k);
        }
    }

    void matvec_parallel(const TensorInfo & w, const float * x, float * dst) {
        const int k = static_cast<int>(w.ne[0]);
        const int m = static_cast<int>(w.ne[1]);
        const size_t rs = w.row_bytes();
        quantize_input(x, k, w.type);
        const PackedQ4Slot * pslot = (w.type == TensorType::Q4_0) ? find_packed_q4(&w) : nullptr;
        const PackedQ4_K * pkslot = (w.type == TensorType::Q4_K) ? find_packed_q4k(&w) : nullptr;
        const int grain = (m >= 65536) ? 256 : ((m >= 1024) ? 64 : 16);
        pool_->parallel_steal(m, grain, [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre(pslot->packed, r0, r1, x_pre32_.data(), dst);
            } else if (pkslot) {
                matvec_packed_q4_K(*pkslot, r0, r1, x_q8k_.data(), dst);
            } else if (w.type == TensorType::Q2_0) {
                matvec_q2_0_pre(w.data, rs, k, r0, r1, x_pre64_.data(), dst);
            } else if (w.type == TensorType::Q4_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = w.data + r * rs;
                    dot_q4_0_pre_4r(k, dst + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(k, w.data + r * rs, x_q8_.data());
            } else if (w.type == TensorType::Q8_0) {
                matvec_q8_0_pre(w.data, rs, k, r0, r1, x_pre32_.data(), dst);
            } else {
                matvec_rows(w.type, w.data, rs, k, r0, r1, x, x_q8_.data(), x_q8k_.data(), dst);
            }
        });
    }

    // Batched LM Head across B tokens (ZERO malloc via ba_ + Lazy Two-Stage Tree Walk skips dead branches!)
    void compute_lm_head_batch(int B, const float * H_in, float * const * y_ptrs, const int32_t * tree_tokens = nullptr) {
        const int V = cfg_.n_vocab;
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();
        const bool use_q8k = needs_q8k(output_->type);
        const bool use_f32 = (output_->type == TensorType::F32);
        const bool use_pre32 = (output_->type == TensorType::Q4_0 || output_->type == TensorType::Q8_0);
        batch_prepare_x(B, H_in, k, k, output_->type);
        const PackedQ4Slot * pslot = (output_->type == TensorType::Q4_0) ? find_packed_q4(output_) : nullptr;
        const PackedQ4Slot * pslot_hot = (output_hot_pin_ && output_hot_pin_->type == TensorType::Q4_0) ? find_packed_q4(output_hot_pin_) : nullptr;
        const PackedQ4_K * pkslot = (output_->type == TensorType::Q4_K) ? find_packed_q4k(output_) : nullptr;
        const PackedQ4_K * pkslot_hot = (output_hot_pin_ && output_hot_pin_->type == TensorType::Q4_K) ? find_packed_q4k(output_hot_pin_) : nullptr;
        auto run_sub = [&](int r0, int r1) {
            if (output_hot_pin_ && r0 >= 0 && r1 <= output_hot_pin_rows_) {
                if (pslot_hot) {
                    matvec_packed_q4_0_pre_batch(pslot_hot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
                } else if (pkslot_hot) {
                    matvec_packed_q4_K_batch(*pkslot_hot, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
                } else if (use_pre32) {
                    matvec_rows_pre32_batch(output_hot_pin_->type, output_hot_pin_->data, rs, k, r0, r1,
                                            ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, y_ptrs);
                } else {
                    matvec_rows_batch(output_hot_pin_->type, output_hot_pin_->data, rs, k, r0, r1,
                                      use_f32 ? ba_.xf_ptrs.data() : nullptr,
                                      (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                                      use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                                      B, y_ptrs);
                }
            } else if (output_sp_pin_ && r0 >= output_sp_start_ && r1 <= output_sp_end_) {
                std::vector<float *> sp_ys(static_cast<size_t>(B));
                for (int t = 0; t < B; ++t) sp_ys[t] = y_ptrs[t] + output_sp_start_;
                const int sr0 = r0 - output_sp_start_, sr1 = r1 - output_sp_start_;
                if (use_pre32) {
                    matvec_rows_pre32_batch(output_sp_pin_->type, output_sp_pin_->data, rs, k, sr0, sr1,
                                            ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, sp_ys.data());
                } else {
                    matvec_rows_batch(output_sp_pin_->type, output_sp_pin_->data, rs, k, sr0, sr1,
                                      use_f32 ? ba_.xf_ptrs.data() : nullptr,
                                      (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                                      use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                                      B, sp_ys.data());
                }
            } else if (pslot) {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
            } else if (pkslot) {
                matvec_packed_q4_K_batch(*pkslot, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
            } else if (use_pre32) {
                matvec_rows_pre32_batch(output_->type, output_->data, rs, k, r0, r1,
                                        ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, y_ptrs);
            } else {
                matvec_rows_batch(output_->type, output_->data, rs, k, r0, r1,
                                  use_f32 ? ba_.xf_ptrs.data() : nullptr,
                                  (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                                  use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                                  B, y_ptrs);
            }
        };
        auto run_range = [&](int start_r, int count_r) {
            if (count_r <= 0) return;
            pool_->parallel_steal(count_r, 256, [&](int o0, int o1) {
                run_sub(start_r + o0, start_r + o1);
            });
        };
        auto run_groups_coalesced = [&](const std::vector<int> & groups, auto && fn, float * const * ys, int nb_y) {
            const int ng = static_cast<int>(groups.size());
            if (ng <= 0) return;
            pool_->parallel_steal(ng, 64, [&](int g0, int g1) {
                int i = g0;
                while (i < g1) {
                    const int r_start = groups[i];
                    int r_end = std::min(V, r_start + 4);
                    ++i;
                    while (i < g1 && groups[i] == r_end) {
                        r_end = std::min(V, r_end + 4);
                        ++i;
                    }
                    fn(r_start, r_end);
                    for (int r = r_start; r < r_end; ++r) {
                        if (!latin_keep_[static_cast<size_t>(r)]) {
                            for (int t = 0; t < nb_y; ++t) ys[t][r] = -1e30f;
                        }
                    }
                }
            });
        };
        if (opts_.hot_head_tau <= 0.0f || V <= 65536) {
            if (latin_active_) {
                for (int t = 0; t < B; ++t) std::fill(y_ptrs[t], y_ptrs[t] + V, -1e30f);
                run_groups_coalesced(latin_all_groups_, run_sub, y_ptrs, B);
            } else {
                run_range(0, V);
            }
            return;
        }
        const int hot_n = 65536;
        const int hot1_n = 16384; // v6.2: 3-stage 16K -> 64K -> 248K cascade (-70% lm_head DRAM BW, identical margin guarantee!)
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        run_range(0, hot1_n);
        if (sp_end > sp_start) run_sub(sp_start, sp_end);
        if (latin_active_) {
            for (int i = 0; i < hot1_n; ++i) {
                if (!latin_keep_[static_cast<size_t>(i)]) {
                    for (int t = 0; t < B; ++t) y_ptrs[t][i] = -1e30f;
                }
            }
        }
        // Per-token selective cold fallback + Wave 12 Exact Lazy Tree Walk!
        // During EAGLE-3 tree verification, skip the 200 MB cold tail on unreachable dead branches!
        const float ** uc_xf = ba_.uc_xf.data();
        const BlockQ8_0 ** uc_q8 = ba_.uc_q8.data();
        const BlockQ8_K ** uc_q8k = ba_.uc_q8k.data();
        const PreQ8_0_32 ** uc_pre32 = ba_.uc_pre32.data();
        float ** uc_y = ba_.uc_y.data();

        float * m1_arr = ba_.m1_arr.data();
        int32_t * top1_arr = ba_.top1_arr.data();
        uint8_t * ok_arr = ba_.ok_arr.data();
        auto check_stage = [&](int lim_n, int t_idx) -> bool {
            float * d = y_ptrs[t_idx];
            float m1 = -1e30f, m2 = -1e30f;
            int32_t best_id = 0;
            for (int i = 0; i < lim_n; ++i) {
                const float v = d[i];
                if (v > m1) { m2 = m1; m1 = v; best_id = i; } else if (v > m2) m2 = v;
            }
            for (int i = sp_start; i < sp_end; ++i) {
                const float v = d[i];
                if (v > m1) { m2 = m1; m1 = v; best_id = i; } else if (v > m2) m2 = v;
            }
            bool ok = false;
            if (opts_.hot_head_tau >= 1.0f) ok = ((m1 - m2) >= opts_.hot_head_tau);
            else {
                float se = 0.0f;
                for (int i = 0; i < lim_n; ++i) se += fast_exp_neg(d[i] - m1);
                for (int i = sp_start; i < sp_end; ++i) se += fast_exp_neg(d[i] - m1);
                ok = ((1.0f / se) >= opts_.hot_head_tau);
            }
            m1_arr[t_idx] = m1;
            top1_arr[t_idx] = best_id;
            return ok;
        };

        // Stage 1 (16K): resolve confident tokens immediately; only REACHABLE uncertain tokens escalate to Stage 2 (16K..64K)!
        uint8_t * reachable = ba_.reachable.data();
        auto compute_reachable = [&](int lim_n) {
            if (tree_tokens && B >= 2 && B <= 64) {
                for (int t = 0; t < B; ++t) reachable[t] = 0;
                reachable[0] = 1;
                if (spec_tree_mode_ && static_cast<int>(tree_parent_.size()) == B) {
                    for (int t = 0; t < B; ++t) {
                        if (!reachable[t]) continue;
                        const float * d = y_ptrs[t];
                        const float m1 = m1_arr[t];
                        const int32_t top1 = top1_arr[t];
                        const bool ok = (ok_arr[t] != 0);
                        for (int c = t + 1; c < B; ++c) {
                            if (tree_parent_[c] != t) continue;
                            const int32_t ctok = tree_tokens[c];
                            const bool in_hot = (ctok >= 0 && ctok < lim_n) || (ctok >= sp_start && ctok < sp_end);
                            if (ok) {
                                if (ctok == top1 || (in_hot && d[ctok] >= m1 - 4.0f)) reachable[c] = 1;
                            } else {
                                if (!in_hot || d[ctok] >= m1 - 4.0f) reachable[c] = 1;
                            }
                        }
                    }
                } else if (!spec_tree_mode_) {
                    // Linear chain speculative verify (MTP / DFlash2): position t predicts tree_tokens[t + 1]
                    for (int t = 0; t + 1 < B; ++t) {
                        if (!reachable[t]) break;
                        const float * d = y_ptrs[t];
                        const float m1 = m1_arr[t];
                        const int32_t top1 = top1_arr[t];
                        const bool ok = (ok_arr[t] != 0);
                        const int32_t ctok = tree_tokens[t + 1];
                        const bool in_hot = (ctok >= 0 && ctok < lim_n) || (ctok >= sp_start && ctok < sp_end);
                        if (ok) {
                            if (ctok == top1 || (in_hot && d[ctok] >= m1 - 4.0f)) reachable[t + 1] = 1;
                        } else {
                            if (!in_hot || d[ctok] >= m1 - 4.0f) reachable[t + 1] = 1;
                        }
                    }
                } else {
                    for (int t = 0; t < B; ++t) reachable[t] = 1;
                }
            } else {
                for (int t = 0; t < B; ++t) reachable[t] = 1;
            }
        };

        for (int t = 0; t < B; ++t) {
            if (check_stage(hot1_n, t)) {
                ok_arr[t] = 1;
                float * d = y_ptrs[t];
                for (int i = hot1_n; i < hot_n; ++i) d[i] = -1e30f;
            } else {
                ok_arr[t] = 0;
            }
        }
        compute_reachable(hot1_n);
        int n_uc1 = 0;
        int uc1_idx[64];
        for (int t = 0; t < B; ++t) {
            if (!ok_arr[t]) {
                if (!reachable[t]) {
                    float * d = y_ptrs[t];
                    for (int i = hot1_n; i < hot_n; ++i) d[i] = -1e30f;
                } else if (n_uc1 < 64) {
                    uc1_idx[n_uc1]   = t;
                    uc_xf[n_uc1]     = ba_.xf_ptrs[t];
                    uc_q8[n_uc1]     = ba_.q8_ptrs[t];
                    uc_q8k[n_uc1]    = ba_.q8k_ptrs[t];
                    uc_pre32[n_uc1]  = ba_.pre32_ptrs[t];
                    uc_y[n_uc1]      = y_ptrs[t];
                    ++n_uc1;
                }
            }
        }
        if (n_uc1 > 0) {
            auto run_uc1 = [&](int r0, int r1) {
                if (output_hot_pin_ && r0 >= 0 && r1 <= output_hot_pin_rows_) {
                    if (pslot_hot)      matvec_packed_q4_0_pre_batch(pslot_hot->packed, r0, r1, uc_pre32, n_uc1, uc_y);
                    else if (pkslot_hot) matvec_packed_q4_K_batch(*pkslot_hot, r0, r1, uc_q8k, n_uc1, uc_y);
                    else if (use_pre32) matvec_rows_pre32_batch(output_hot_pin_->type, output_hot_pin_->data, rs, k, r0, r1, uc_pre32, uc_q8, n_uc1, uc_y);
                    else                matvec_rows_batch(output_hot_pin_->type, output_hot_pin_->data, rs, k, r0, r1,
                                                          use_f32 ? uc_xf : nullptr, (!use_f32 && !use_q8k) ? uc_q8 : nullptr, use_q8k ? uc_q8k : nullptr, n_uc1, uc_y);
                } else if (pslot)      matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, uc_pre32, n_uc1, uc_y);
                else if (pkslot)       matvec_packed_q4_K_batch(*pkslot, r0, r1, uc_q8k, n_uc1, uc_y);
                else if (use_pre32)    matvec_rows_pre32_batch(output_->type, output_->data, rs, k, r0, r1, uc_pre32, uc_q8, n_uc1, uc_y);
                else                   matvec_rows_batch(output_->type, output_->data, rs, k, r0, r1,
                                                         use_f32 ? uc_xf : nullptr, (!use_f32 && !use_q8k) ? uc_q8 : nullptr, use_q8k ? uc_q8k : nullptr, n_uc1, uc_y);
            };
            pool_->parallel_steal(hot_n - hot1_n, 256, [&](int o0, int o1) {
                run_uc1(hot1_n + o0, hot1_n + o1);
            });
            for (int j = 0; j < n_uc1; ++j) {
                const int t = uc1_idx[j];
                if (latin_active_) {
                    float * d = y_ptrs[t];
                    for (int i = hot1_n; i < hot_n; ++i) {
                        if (!latin_keep_[static_cast<size_t>(i)]) d[i] = -1e30f;
                    }
                }
                ok_arr[t] = check_stage(hot_n, t) ? 1 : 0;
            }
        }
        int n_uc = 0;
        compute_reachable(hot_n);

        for (int t = 0; t < B; ++t) {
            float * d = y_ptrs[t];
            if (ok_arr[t] || !reachable[t]) {
                for (int i = hot_n; i < sp_start; ++i) d[i] = -1e30f;
                for (int i = sp_end; i < V; ++i) d[i] = -1e30f;
            } else {
                uc_xf[n_uc]    = ba_.xf_ptrs[t];
                uc_q8[n_uc]    = ba_.q8_ptrs[t];
                uc_q8k[n_uc]   = ba_.q8k_ptrs[t];
                uc_pre32[n_uc] = ba_.pre32_ptrs[t];
                uc_y[n_uc]     = d;
                ++n_uc;
            }
        }
        if (n_uc == 0) return;
        auto run_uc = [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, uc_pre32, n_uc, uc_y);
            } else if (pkslot) {
                matvec_packed_q4_K_batch(*pkslot, r0, r1, uc_q8k, n_uc, uc_y);
            } else if (use_pre32) {
                matvec_rows_pre32_batch(output_->type, output_->data, rs, k, r0, r1, uc_pre32, uc_q8, n_uc, uc_y);
            } else {
                matvec_rows_batch(output_->type, output_->data, rs, k, r0, r1,
                                  use_f32 ? uc_xf : nullptr,
                                  (!use_f32 && !use_q8k) ? uc_q8 : nullptr,
                                  use_q8k ? uc_q8k : nullptr,
                                  n_uc, uc_y);
            }
        };
        if (latin_active_) {
            for (int t = 0; t < n_uc; ++t) {
                for (int i = hot_n; i < sp_start; ++i) uc_y[t][i] = -1e30f;
                for (int i = sp_end; i < V; ++i) uc_y[t][i] = -1e30f;
            }
            run_groups_coalesced(latin_cold_groups_, run_uc, uc_y, n_uc);
        } else {
            if (sp_start > hot_n) {
                pool_->parallel_steal(sp_start - hot_n, 256, [&](int o0, int o1) { run_uc(hot_n + o0, hot_n + o1); });
            }
            if (V > sp_end) {
                pool_->parallel_steal(V - sp_end, 256, [&](int o0, int o1) { run_uc(sp_end + o0, sp_end + o1); });
            }
        }
    }

    // Two-Stage Hot-64K + Wave 10 Latin Codec LM Head (0 extra RAM! Skips dead CJK pages + skips cold tail when confident!)
    void compute_lm_head(const float * h, float * dst) {
        const int V = cfg_.n_vocab;
        if (!latin_active_ && (opts_.hot_head_tau <= 0.0f || V <= 65536)) {
            matvec_parallel(*output_, h, dst);
            return;
        }
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();
        const int hot_n = std::min(V, 65536);
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        quantize_input(h, k, output_->type);

        const PackedQ4Slot * pslot = (output_->type == TensorType::Q4_0) ? find_packed_q4(output_) : nullptr;
        const PackedQ4Slot * pslot_hot = (output_hot_pin_ && output_hot_pin_->type == TensorType::Q4_0) ? find_packed_q4(output_hot_pin_) : nullptr;
        const PackedQ4_K * pkslot = (output_->type == TensorType::Q4_K) ? find_packed_q4k(output_) : nullptr;
        const PackedQ4_K * pkslot_hot = (output_hot_pin_ && output_hot_pin_->type == TensorType::Q4_K) ? find_packed_q4k(output_hot_pin_) : nullptr;
        auto lm_rows_from = [&](const TensorInfo * t, const PackedQ4Slot * ps, const PackedQ4_K * pk, int r0, int r1, float * out_p) {
            if (ps) {
                matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), out_p);
            } else if (pk) {
                matvec_packed_q4_K(*pk, r0, r1, x_q8k_.data(), out_p);
            } else if (t->type == TensorType::Q2_0) {
                matvec_q2_0_pre(t->data, rs, k, r0, r1, x_pre64_.data(), out_p);
            } else if (t->type == TensorType::Q4_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = t->data + r * rs;
                    dot_q4_0_pre_4r(k, out_p + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) out_p[r] = dot_q4_0_q8_0_1r(k, t->data + r * rs, x_q8_.data());
            } else {
                matvec_rows(t->type, t->data, rs, k, r0, r1, h, x_q8_.data(), x_q8k_.data(), out_p);
            }
        };
        auto lm_rows = [&](int r0, int r1) {
            if (output_hot_pin_ && r0 >= 0 && r1 <= output_hot_pin_rows_) {
                lm_rows_from(output_hot_pin_, pslot_hot, pkslot_hot, r0, r1, dst);
            } else if (output_sp_pin_ && r0 >= output_sp_start_ && r1 <= output_sp_end_) {
                lm_rows_from(output_sp_pin_, nullptr, nullptr, r0 - output_sp_start_, r1 - output_sp_start_, dst + output_sp_start_);
            } else {
                lm_rows_from(output_, pslot, pkslot, r0, r1, dst);
            }
        };
        auto lm_groups_coalesced = [&](const std::vector<int> & groups) {
            const int ng = static_cast<int>(groups.size());
            if (ng <= 0) return;
            pool_->parallel_steal(ng, 64, [&](int g0, int g1) {
                int i = g0;
                while (i < g1) {
                    const int r_start = groups[i];
                    int r_end = std::min(V, r_start + 4);
                    ++i;
                    while (i < g1 && groups[i] == r_end) {
                        r_end = std::min(V, r_end + 4);
                        ++i;
                    }
                    lm_rows(r_start, r_end);
                    for (int r = r_start; r < r_end; ++r) {
                        if (!latin_keep_[static_cast<size_t>(r)]) dst[r] = -1e30f;
                    }
                }
            });
        };

        if (opts_.hot_head_tau <= 0.0f || V <= 65536) {
            // Full Latin codec pass (hot_head_tau == 0)
            std::fill(dst, dst + V, -1e30f);
            lm_groups_coalesced(latin_all_groups_);
            return;
        }

        // Stage 1: Hot 64K BPE tokens + Qwen4 special tokens
        pool_->parallel_steal(hot_n, 256, [&](int r0, int r1) { lm_rows(r0, r1); });
        if (sp_end > sp_start) lm_rows(sp_start, sp_end);
        if (latin_active_) {
            for (int i = 0; i < hot_n; ++i) {
                if (!latin_keep_[static_cast<size_t>(i)]) dst[i] = -1e30f;
            }
        }

        // Check confidence: Top-1 vs Top-2 margin >= hot_head_tau (or softmax mass >= hot_head_tau if tau < 1.0)
        float m1 = -1e30f, m2 = -1e30f;
        auto scan_range = [&](int a, int b) {
            for (int i = a; i < b; ++i) {
                const float v = dst[i];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
        };
        scan_range(0, hot_n);
        if (sp_end > sp_start) scan_range(sp_start, sp_end);

        bool confident = false;
        if (opts_.hot_head_tau >= 1.0f) {
            confident = ((m1 - m2) >= opts_.hot_head_tau);
        } else {
            // Softmax probability check over hot set
            float sum_e = 0.0f;
            for (int i = 0; i < hot_n; ++i) sum_e += fast_exp_neg(dst[i] - m1);
            for (int i = sp_start; i < sp_end; ++i) sum_e += fast_exp_neg(dst[i] - m1);
            confident = ((1.0f / sum_e) >= opts_.hot_head_tau);
        }
        if (confident) {
            // Fill skipped cold logits with -1e30f so argmax / sampling ignores them cleanly
            for (int i = hot_n; i < sp_start; ++i) dst[i] = -1e30f;
            for (int i = sp_end; i < V; ++i) dst[i] = -1e30f;
            return;
        }

        // Stage 2: Exact fallback on remaining cold rows (skipping 100% of dead CJK gaps when --codec latin is active!)
        if (latin_active_) {
            for (int i = hot_n; i < sp_start; ++i) dst[i] = -1e30f;
            for (int i = sp_end; i < V; ++i) dst[i] = -1e30f;
            lm_groups_coalesced(latin_cold_groups_);
        } else {
            if (sp_start > hot_n) {
                pool_->parallel_steal(sp_start - hot_n, 256, [&](int o0, int o1) {
                    lm_rows(hot_n + o0, hot_n + o1);
                });
            }
            if (V > sp_end) {
                pool_->parallel_steal(V - sp_end, 256, [&](int o0, int o1) {
                    lm_rows(sp_end + o0, sp_end + o1);
                });
            }
        }
    }

    // Wave 8/9: Zero-Malloc Quantize-Once helper into persistent BatchArena `ba_` (including PreQ8_0_64 i8mm for Q2_0!)
    void batch_prepare_x(int B, const float * X, int x_stride, int k, TensorType wt) {
        const bool use_q8k = needs_q8k(wt);
        const bool use_f32 = (wt == TensorType::F32);
        const bool use_pre32 = (wt == TensorType::Q4_0 || wt == TensorType::Q8_0);
        const bool use_pre64 = (wt == TensorType::Q2_0);
        ba_.pre32_blk_ready = false;
        for (int t = 0; t < B; ++t) {
            ba_.xf_ptrs[t] = X + static_cast<size_t>(t) * x_stride;
            ba_.q8_ptrs[t] = nullptr;
            ba_.q8k_ptrs[t] = nullptr;
            ba_.pre32_ptrs[t] = nullptr;
            ba_.pre64_ptrs[t] = nullptr;
        }
        if (!use_f32 && !use_q8k) {
            const int nb = k / 32;
            const int nb64 = k / 64;
            auto do_q = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    BlockQ8_0 * qptr = ba_.b_q8.data() + static_cast<size_t>(t) * nb;
                    quantize_q8_0(ba_.xf_ptrs[t], qptr, k);
                    ba_.q8_ptrs[t] = qptr;
                    if (use_pre32) {
                        PreQ8_0_32 * pptr = ba_.b_pre32.data() + static_cast<size_t>(t) * nb;
                        prepare_q8_0_32(qptr, pptr, k);
                        ba_.pre32_ptrs[t] = pptr;
                    } else if (use_pre64) {
                        PreQ8_0_64 * p64 = ba_.b_pre64.data() + static_cast<size_t>(t) * nb64;
                        prepare_q8_0_64(qptr, p64, k);
                        ba_.pre64_ptrs[t] = p64;
                    }
                }
            };
            if (B >= 8) pool_->parallel_steal(B, 4, do_q);
            else if (B >= 4 && k >= 1024) pool_->parallel_steal(B, 1, do_q);
            else do_q(0, B);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
            ba_.pre32_blk_ready = (use_pre32 && B >= 2 && B <= 8);
            if (ba_.pre32_blk_ready) {
                pack_pre32_blk_dotprod(nb, ba_.pre32_ptrs.data(), B, ba_.b_pre32_blk.data());
            }
#endif
        } else if (use_q8k) {
            ba_.pre32_blk_ready = false;
            const int nb = k / 256;
            auto do_qk = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    BlockQ8_K * qptr = ba_.b_q8k.data() + static_cast<size_t>(t) * nb;
                    quantize_q8_K(ba_.xf_ptrs[t], qptr, k);
                    ba_.q8k_ptrs[t] = qptr;
                }
            };
            if (B >= 8) pool_->parallel_steal(B, 4, do_qk);
            else if (B >= 4 && k >= 1024) pool_->parallel_steal(B, 1, do_qk);
            else do_qk(0, B);
        }
    }

    inline void batch_dispatch_sub(const TensorInfo & w, const PackedQ4Slot * pslot, const PackedQ4_K * pkslot, int B,
                                   int r0, int r1, float * const * y_ptrs) const {
        const int k = static_cast<int>(w.ne[0]);
        const size_t rs = w.row_bytes();
        const bool use_q8k = needs_q8k(w.type);
        const bool use_f32 = (w.type == TensorType::F32);
        const bool use_pre32 = (w.type == TensorType::Q4_0 || w.type == TensorType::Q8_0);
        if (pslot) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
            if (ba_.pre32_blk_ready && B >= 2 && B <= 8) {
                matvec_packed_q4_0_pre_batch_blk(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), ba_.b_pre32_blk.data(), B, y_ptrs);
            } else {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
            }
#else
            matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
#endif
        } else if (pkslot) {
            matvec_packed_q4_K_batch(*pkslot, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
        } else if (w.type == TensorType::Q2_0) {
            matvec_q2_0_pre_batch(w.data, rs, k, r0, r1, ba_.pre64_ptrs.data(), B, y_ptrs);
        } else if (use_pre32) {
            matvec_rows_pre32_batch(w.type, w.data, rs, k, r0, r1,
                                    ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, y_ptrs);
        } else {
            matvec_rows_batch(w.type, w.data, rs, k, r0, r1,
                              use_f32 ? ba_.xf_ptrs.data() : nullptr,
                              (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                              use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                              B, y_ptrs);
        }
    }

    // Batched dense projection across B tokens (Zero-Malloc ba_ + Zero-Copy Adreno 750 Vulkan UMA -> PackedQ4_0/Q4_K -> PreQ8_0_32!)
    void matvec_batch_parallel(const TensorInfo & w, int B, const float * X, int x_stride, float * Y, int y_stride,
                               bool allow_vk = true, bool x_prepped = false) {
        if (B == 1) { matvec_parallel(w, X, Y); return; }
        const int k = static_cast<int>(w.ne[0]);
        const int m = static_cast<int>(w.ne[1]);
        const PackedQ4Slot * pslot = (w.type == TensorType::Q4_0) ? find_packed_q4(&w) : nullptr;
        const PackedQ4_K * pkslot = (w.type == TensorType::Q4_K) ? find_packed_q4k(&w) : nullptr;
        for (int t = 0; t < B; ++t) {
            ba_.xf_ptrs[t] = X + static_cast<size_t>(t) * x_stride;
            ba_.y_ptrs[t]  = Y + static_cast<size_t>(t) * y_stride;
        }
        // Adreno 750 Zero-Copy Vulkan UMA fast path: 530.9 GF/s (2.07x faster than CPU NEON for B>=8!)
        // Wave 15: Tile B > 64 into 64-token strips so CHUNK=128/256 gets full Adreno acceleration!
        if (allow_vk && pslot && pslot->vk_uma.buf && B >= 8 && (m & 3) == 0) {
            bool vk_ok = true;
            for (int v0 = 0; v0 < B; v0 += 64) {
                const int vn = std::min(64, B - v0);
                if (!vk_.gemm_packed_q4(pslot->vk_uma, static_cast<uint32_t>(m), static_cast<uint32_t>(k),
                                        ba_.xf_ptrs.data() + v0, vn, ba_.y_ptrs.data() + v0)) {
                    vk_ok = false;
                    break;
                }
            }
            if (vk_ok) return;
        }
        if (!x_prepped) batch_prepare_x(B, X, x_stride, k, w.type);
        const int grain = (m >= 1024) ? 64 : ((m >= 512) ? 32 : 16);
        pool_->parallel_steal(m, grain, [&](int r0, int r1) {
            batch_dispatch_sub(w, pslot, pkslot, B, r0, r1, ba_.y_ptrs.data());
        });
    }

    // Wave 8: Quantize-Once + Single-Barrier Fused Pair Projection (e.g. wqkv_z+beta_alpha, sh_gate+sh_up!)
    // Also supports heterogeneous (Q8_0/Q4_0 + F32) pairs like wqkv_z (Q8_0) + ssm_beta_alpha (F32)!
    void matvec_batch_pair_fused(const TensorInfo & w1, const TensorInfo & w2, int B,
                                 const float * X, int x_stride,
                                 float * Y1, int y1_stride, float * Y2, int y2_stride, bool allow_vk = true) {
        const int k = static_cast<int>(w1.ne[0]);
        const int m1 = static_cast<int>(w1.ne[1]);
        const int m2 = static_cast<int>(w2.ne[1]);
        const PackedQ4Slot * ps1 = (w1.type == TensorType::Q4_0) ? find_packed_q4(&w1) : nullptr;
        const PackedQ4Slot * ps2 = (w2.type == TensorType::Q4_0) ? find_packed_q4(&w2) : nullptr;
        const PackedQ4_K * pk1 = (w1.type == TensorType::Q4_K) ? find_packed_q4k(&w1) : nullptr;
        const PackedQ4_K * pk2 = (w2.type == TensorType::Q4_K) ? find_packed_q4k(&w2) : nullptr;
        // If Adreno Vulkan UMA handles w1 on B>=8, overlap w1 on GPU with w2 on CPU (allow_vk=false + separate vk_y_ptrs!)
        if (allow_vk && ps1 && ps1->vk_uma.buf && B >= 8 && B <= 256 && (m1 & 3) == 0) {
            for (int t = 0; t < B; ++t) {
                ba_.xf_ptrs[t]   = X + static_cast<size_t>(t) * x_stride;
                ba_.vk_y_ptrs[t] = Y1 + static_cast<size_t>(t) * y1_stride;
            }
            if (vk_.gemm_packed_q4_submit(ps1->vk_uma, static_cast<uint32_t>(m1), static_cast<uint32_t>(k),
                                          ba_.xf_ptrs.data(), B)) {
                matvec_batch_parallel(w2, B, X, x_stride, Y2, y2_stride, /*allow_vk=*/false);
                vk_.gemm_packed_q4_wait(static_cast<uint32_t>(m1), B, ba_.vk_y_ptrs.data());
                return;
            }
        }
        if (w1.type != w2.type && w2.type != TensorType::F32) {
            matvec_batch_parallel(w1, B, X, x_stride, Y1, y1_stride, allow_vk);
            matvec_batch_parallel(w2, B, X, x_stride, Y2, y2_stride, allow_vk);
            return;
        }
        batch_prepare_x(B, X, x_stride, k, w1.type);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Y1 + static_cast<size_t>(t) * y1_stride;
            ba_.y2_ptrs[t] = Y2 + static_cast<size_t>(t) * y2_stride;
        }
        pool_->parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
            if (r0 < m1) batch_dispatch_sub(w1, ps1, pk1, B, r0, std::min(r1, m1), ba_.y_ptrs.data());
            if (r1 > m1) batch_dispatch_sub(w2, ps2, pk2, B, std::max(0, r0 - m1), r1 - m1, ba_.y2_ptrs.data());
        });
    }

    // Wave 8: Quantize-Once + Single-Barrier Fused Triple Q+K+V Projection (+ Async Adreno Q overlapped with CPU K+V!)
    void matvec_batch_qkv_fused(const TensorInfo & wq, const TensorInfo & wk, const TensorInfo & wv, int B,
                                const float * X, int x_stride,
                                float * Yq, int yq_stride, float * Yk, int yk_stride, float * Yv, int yv_stride) {
        const int k = static_cast<int>(wq.ne[0]);
        const int mq = static_cast<int>(wq.ne[1]);
        const int mk = static_cast<int>(wk.ne[1]);
        const int mv = static_cast<int>(wv.ne[1]);
        const PackedQ4Slot * psq = (wq.type == TensorType::Q4_0) ? find_packed_q4(&wq) : nullptr;
        const PackedQ4Slot * psk = (wk.type == TensorType::Q4_0) ? find_packed_q4(&wk) : nullptr;
        const PackedQ4Slot * psv = (wv.type == TensorType::Q4_0) ? find_packed_q4(&wv) : nullptr;
        const PackedQ4_K * pkq = (wq.type == TensorType::Q4_K) ? find_packed_q4k(&wq) : nullptr;
        const PackedQ4_K * pkk = (wk.type == TensorType::Q4_K) ? find_packed_q4k(&wk) : nullptr;
        const PackedQ4_K * pkv = (wv.type == TensorType::Q4_K) ? find_packed_q4k(&wv) : nullptr;
        // Async Adreno 750 Vulkan overlap: run huge wq on GPU while 6 CPU cores compute wk + wv simultaneously!
        if (psq && psq->vk_uma.buf && B >= 8 && B <= 256 && (mq & 3) == 0) {
            for (int t = 0; t < B; ++t) {
                ba_.xf_ptrs[t]   = X + static_cast<size_t>(t) * x_stride;
                ba_.vk_y_ptrs[t] = Yq + static_cast<size_t>(t) * yq_stride;
            }
            if (vk_.gemm_packed_q4_submit(psq->vk_uma, static_cast<uint32_t>(mq), static_cast<uint32_t>(k),
                                          ba_.xf_ptrs.data(), B)) {
                matvec_batch_pair_fused(wk, wv, B, X, x_stride, Yk, yk_stride, Yv, yv_stride, /*allow_vk=*/false);
                vk_.gemm_packed_q4_wait(static_cast<uint32_t>(mq), B, ba_.vk_y_ptrs.data());
                return;
            }
        }
        if (wq.type != wk.type || wq.type != wv.type) {
            matvec_batch_parallel(wq, B, X, x_stride, Yq, yq_stride);
            matvec_batch_parallel(wk, B, X, x_stride, Yk, yk_stride);
            matvec_batch_parallel(wv, B, X, x_stride, Yv, yv_stride);
            return;
        }
        batch_prepare_x(B, X, x_stride, k, wq.type);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Yq + static_cast<size_t>(t) * yq_stride;
            ba_.y2_ptrs[t] = Yk + static_cast<size_t>(t) * yk_stride;
            ba_.y3_ptrs[t] = Yv + static_cast<size_t>(t) * yv_stride;
        }
        pool_->parallel_steal(mq + mk + mv, 64, [&](int r0, int r1) {
            if (r0 < mq) batch_dispatch_sub(wq, psq, pkq, B, r0, std::min(r1, mq), ba_.y_ptrs.data());
            if (r1 > mq && r0 < mq + mk) batch_dispatch_sub(wk, psk, pkk, B, std::max(0, r0 - mq), std::min(r1 - mq, mk), ba_.y2_ptrs.data());
            if (r1 > mq + mk) batch_dispatch_sub(wv, psv, pkv, B, std::max(0, r0 - mq - mk), r1 - mq - mk, ba_.y3_ptrs.data());
        });
    }

    // Fast exact ARM64 NEON exp / sigmoid / silu (relative error < 3e-7, eliminates >1M scalar libm expf/token!)
#if defined(__aarch64__)
    static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
        const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        const float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
        // Minimax degree-5 polynomial for exp(r) on [-ln2/2, ln2/2]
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

    static inline void fma_add_scaled_vec(float * __restrict dst, const float * __restrict src, float w, int n) {
        int i = 0;
#if defined(__aarch64__)
        const float32x4_t vw = vdupq_n_f32(w);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vw));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 vw = _mm256_set1_ps(w);
        for (; i + 7 < n; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vw, _mm256_loadu_ps(dst + i)));
        }
#endif
        for (; i < n; ++i) dst[i] += src[i] * w;
    }

    static inline void rmsnorm_1d(const float * x, const float * __restrict w,
                                  float * out, int n, float eps) {
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            float32x4_t a0 = vld1q_f32(x + i +  0), a1 = vld1q_f32(x + i +  4);
            float32x4_t a2 = vld1q_f32(x + i +  8), a3 = vld1q_f32(x + i + 12);
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / n + eps);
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
        const float inv = 1.0f / std::sqrt(ss / n + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
    }

    static inline float rmsnorm_1d_amax(const float * x, const float * __restrict w,
                                        float * out, int n, float eps) {
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            float32x4_t a0 = vld1q_f32(x + i +  0), a1 = vld1q_f32(x + i +  4);
            float32x4_t a2 = vld1q_f32(x + i +  8), a3 = vld1q_f32(x + i + 12);
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / n + eps);
        const float32x4_t vinv = vdupq_n_f32(inv);
        float32x4_t m0 = vdupq_n_f32(0), m1 = vdupq_n_f32(0), m2 = vdupq_n_f32(0), m3 = vdupq_n_f32(0);
        i = 0;
        for (; i + 15 < n; i += 16) {
            float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i +  0), vinv), vld1q_f32(w + i +  0));
            float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i +  4), vinv), vld1q_f32(w + i +  4));
            float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(x + i +  8), vinv), vld1q_f32(w + i +  8));
            float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12));
            vst1q_f32(out + i +  0, y0); vst1q_f32(out + i +  4, y1);
            vst1q_f32(out + i +  8, y2); vst1q_f32(out + i + 12, y3);
            m0 = vmaxq_f32(m0, vabsq_f32(y0)); m1 = vmaxq_f32(m1, vabsq_f32(y1));
            m2 = vmaxq_f32(m2, vabsq_f32(y2)); m3 = vmaxq_f32(m3, vabsq_f32(y3));
        }
        float am = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        for (; i < n; ++i) {
            const float y = x[i] * inv * w[i];
            out[i] = y;
            const float ay = std::fabs(y);
            if (ay > am) am = ay;
        }
        return am;
#else
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / n + eps);
        float am = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float y = x[i] * inv * w[i];
            out[i] = y;
            const float ay = std::fabs(y);
            if (ay > am) am = ay;
        }
        return am;
#endif
    }

    // Wave 8: Cached Direct pread() PLE lookup (16 MiB RAM cache hits -> 0 syscalls; misses read 36B/72B from UFS!)
    void read_ple_embedding_pread(int32_t token_id, float * out_emb) {
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        const int32_t eos = cfg_.ple_eos_token_id;
        int64_t ctx[8];
        ctx[0] = token_id;
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut && static_cast<int>(tok_history_.size()) >= s) {
                t = tok_history_[tok_history_.size() - s];
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        uint8_t raw_row[256]; // ple_row_bytes_ is 36B (Q2_0) or 72B (Q4_0)
        const int fd = gguf_->fd();
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg_.ple_mults[0];
            for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg_.ple_mults[j];
            const int base_h = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base_h + g;
                const uint64_t row = (mixed % cfg_.ple_vsizes[h]) + cfg_.ple_offsets[h];
                bool ok = ple_cache_.lookup(row, raw_row);
                if (!ok) {
                    const off_t off = static_cast<off_t>(ple_file_off_ + row * ple_row_bytes_);
                    const ssize_t got = ::pread(fd, raw_row, ple_row_bytes_, off);
                    ok = (got == static_cast<ssize_t>(ple_row_bytes_));
                    if (ok) ple_cache_.insert(row, raw_row);
                }
                if (ok) {
                    dequant_row_raw(ple_table_->type, raw_row, cfg_.ple_head_dim, out_emb + h * cfg_.ple_head_dim);
                } else {
                    std::memset(out_emb + h * cfg_.ple_head_dim, 0, cfg_.ple_head_dim * sizeof(float));
                }
            }
        }
    }

    // Wave 8: Parallel Batch PLE Lookup (cache hits in L2 + concurrent pread() misses across threadpool -> UFS QD=32!)
    void read_ple_batch_cached(const int32_t * tokens, int B, size_t hist_base, float * ple_b) {
        const int H = cfg_.n_embd;
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        const int nh = cfg_.ple_n_heads;
        const int hd = cfg_.ple_head_dim;
        const int32_t eos = cfg_.ple_eos_token_id;
        const size_t rb = ple_row_bytes_;

        ba_.ple_misses.clear();
        for (int t = 0; t < B; ++t) {
            int64_t ctx[8];
            ctx[0] = tokens[t];
            bool cut = false;
            if (spec_tree_mode_) {
                const int dep = tree_depth_[t];
                const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                for (int s = 1; s < n_gram; ++s) {
                    int32_t tok = -1;
                    if (!cut) {
                        if (s <= dep) {
                            tok = tokens[ancs[dep - s]];
                        } else {
                            const size_t hback = static_cast<size_t>(s - dep);
                            if (hist_base >= hback) tok = tok_history_[hist_base - hback];
                        }
                    }
                    cut = cut || tok < 0 || tok == eos;
                    ctx[s] = cut ? eos : tok;
                }
            } else {
                const size_t cur_hist_len = hist_base + static_cast<size_t>(t);
                for (int s = 1; s < n_gram; ++s) {
                    int32_t tok = -1;
                    if (!cut && cur_hist_len >= static_cast<size_t>(s)) {
                        tok = tok_history_[cur_hist_len - static_cast<size_t>(s)];
                    }
                    cut = cut || tok < 0 || tok == eos;
                    ctx[s] = cut ? eos : tok;
                }
            }
            for (int n = 2; n <= n_gram; ++n) {
                uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg_.ple_mults[0];
                for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg_.ple_mults[j];
                const int base_h = (n - 2) * per_gram;
                for (int g = 0; g < per_gram; ++g) {
                    const int h = base_h + g;
                    const int idx = t * nh + h;
                    const uint64_t row = (mixed % cfg_.ple_vsizes[h]) + cfg_.ple_offsets[h];
                    ba_.ple_rows[idx] = row;
                    uint8_t * raw_dst = ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u;
                    if (!ple_cache_.lookup(row, raw_dst)) {
                        ba_.ple_misses.push_back(idx);
                    }
                }
            }
        }
        const int n_miss = static_cast<int>(ba_.ple_misses.size());
        if (n_miss > 0) {
            const int fd = gguf_->fd();
            auto fetch_miss = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    const int idx = ba_.ple_misses[m];
                    const uint64_t row = ba_.ple_rows[idx];
                    uint8_t * raw_dst = ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u;
                    const off_t off = static_cast<off_t>(ple_file_off_ + row * rb);
                    if (::pread(fd, raw_dst, rb, off) != static_cast<ssize_t>(rb)) {
                        ba_.ple_rows[idx] = PleRowCache::kEmpty;
                    }
                }
            };
            if (n_miss >= 8) pool_->parallel_steal(n_miss, 4, fetch_miss);
            else fetch_miss(0, n_miss);
            for (int m = 0; m < n_miss; ++m) {
                const int idx = ba_.ple_misses[m];
                const uint64_t row = ba_.ple_rows[idx];
                if (row != PleRowCache::kEmpty) {
                    ple_cache_.insert(row, ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u);
                }
            }
        }
        auto do_deq = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * out_emb = ple_b + static_cast<size_t>(t) * H;
                for (int h = 0; h < nh; ++h) {
                    const int idx = t * nh + h;
                    if (ba_.ple_rows[idx] != PleRowCache::kEmpty) {
                        dequant_row_raw(ple_table_->type, ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u,
                                        hd, out_emb + h * hd);
                    } else {
                        std::memset(out_emb + h * hd, 0, static_cast<size_t>(hd) * sizeof(float));
                    }
                }
            }
        };
        if (B >= 8) pool_->parallel_steal(B, 4, do_deq);
        else do_deq(0, B);
    }

    // Exact PLE block at layer 1 (zero-malloc! signed-sqrt sigmoid gate + dilated depthwise conv1d + silu)
    void run_ple_block(const Qwen4Layer & ly, const float * emb, float * res_hc) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        auto & key = ple_key_buf_;
        auto & val = ple_val_buf_;
        auto & qry = ple_qry_buf_;
        auto & gated = ple_gated_buf_;
        auto & normed = ple_normed_buf_;
        matvec_parallel(*ly.ple_key, emb, key.data());
        matvec_parallel(*ly.ple_value, emb, val.data());

        const float * wk = reinterpret_cast<const float *>(ly.ple_norm_key->data);
        const float * wq = reinterpret_cast<const float *>(ly.ple_norm_query->data);
        const float * wc = reinterpret_cast<const float *>(ly.ple_norm_conv->data);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(key.data() + c * H, wk + c * H, key.data() + c * H, H, cfg_.rms_eps);
            rmsnorm_1d(res_hc + c * H,     wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
            float s = 0.0f;
            for (int i = 0; i < H; ++i) s += key[c * H + i] * qry[c * H + i];
            s *= inv_sqrt_h;
            const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
            for (int i = 0; i < H; ++i) gated[c * H + i] = val[i] * g;
            rmsnorm_1d(gated.data() + c * H, wc + c * H, normed.data() + c * H, H, cfg_.rms_eps);
        }

        // Dilated depthwise causal conv (kern=4, dil=3 -> ring buffer of size hist+1 = 10)
        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;
        const int cur_slot = ple_hist_pos_ % ring_len;
        std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed.data(), HC_DIM * sizeof(float));

        const float * wconv = reinterpret_cast<const float *>(ly.ple_conv1d->data);
        for (int ch = 0; ch < HC_DIM; ++ch) {
            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                const int back = (kern - 1 - k) * dil;
                if (ple_hist_pos_ >= back) {
                    const int slot = (ple_hist_pos_ - back) % ring_len;
                    acc += wconv[ch * kern + k] * ple_conv_hist_[static_cast<size_t>(slot) * HC_DIM + ch];
                }
            }
            res_hc[ch] += gated[ch] + silu_f(acc);
        }
        ple_hist_pos_ += 1;
    }

    // Batched PLE block at layer 1 (Zero-Malloc ba_ + Fused Quantize-Once ple_key + ple_value!)
    void run_ple_batch(const Qwen4Layer & ly, int B, const float * emb_b, float * res_b) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        float * key_b = ba_.ple_key_b.data();
        float * val_b = ba_.ple_val_b.data();
        matvec_batch_pair_fused(*ly.ple_key, *ly.ple_value, B, emb_b, H, key_b, HC_DIM, val_b, H);

        const float * wk = reinterpret_cast<const float *>(ly.ple_norm_key->data);
        const float * wq = reinterpret_cast<const float *>(ly.ple_norm_query->data);
        const float * wc = reinterpret_cast<const float *>(ly.ple_norm_conv->data);
        const float * wconv = reinterpret_cast<const float *>(ly.ple_conv1d->data);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;

        if (spec_recording_) spec_rec_ple_.resize(static_cast<size_t>(B) * HC_DIM);
        for (int t = 0; t < B; ++t) {
            float * key = key_b + static_cast<size_t>(t) * HC_DIM;
            const float * val = val_b + static_cast<size_t>(t) * H;
            float * res_hc = res_b + static_cast<size_t>(t) * HC_DIM;
            auto & qry = ple_qry_buf_;
            auto & gated = ple_gated_buf_;
            auto & normed = ple_normed_buf_;
            for (int c = 0; c < HC; ++c) {
                rmsnorm_1d(key + c * H,    wk + c * H, key + c * H,        H, cfg_.rms_eps);
                rmsnorm_1d(res_hc + c * H, wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
                float s = 0.0f;
                for (int i = 0; i < H; ++i) s += key[c * H + i] * qry[c * H + i];
                s *= inv_sqrt_h;
                const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
                const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
                for (int i = 0; i < H; ++i) gated[c * H + i] = val[i] * g;
                rmsnorm_1d(gated.data() + c * H, wc + c * H, normed.data() + c * H, H, cfg_.rms_eps);
            }
            if (spec_recording_) {
                std::memcpy(spec_rec_ple_.data() + static_cast<size_t>(t) * HC_DIM, normed.data(), HC_DIM * sizeof(float));
            }
            if (spec_tree_mode_) {
                const int dep = tree_depth_[t];
                const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                const float * tap_ptr[8] = {};
                for (int k = 0; k < kern; ++k) {
                    const int back = (kern - 1 - k) * dil;
                    if (back <= dep) {
                        const int anc = ancs[dep - back];
                        tap_ptr[k] = spec_rec_ple_.data() + static_cast<size_t>(anc) * HC_DIM;
                    } else {
                        const int hback = back - dep;
                        if (ple_hist_pos_ >= hback) {
                            const int slot = (ple_hist_pos_ - hback) % ring_len;
                            tap_ptr[k] = ple_conv_hist_.data() + static_cast<size_t>(slot) * HC_DIM;
                        }
                    }
                }
                for (int ch = 0; ch < HC_DIM; ++ch) {
                    float acc = 0.0f;
                    for (int k = 0; k < kern; ++k) {
                        if (tap_ptr[k]) acc += wconv[ch * kern + k] * tap_ptr[k][ch];
                    }
                    res_hc[ch] += gated[ch] + silu_f(acc);
                }
            } else {
                const int cur_slot = ple_hist_pos_ % ring_len;
                std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed.data(), HC_DIM * sizeof(float));
                for (int ch = 0; ch < HC_DIM; ++ch) {
                    float acc = 0.0f;
                    for (int k = 0; k < kern; ++k) {
                        const int back = (kern - 1 - k) * dil;
                        if (ple_hist_pos_ >= back) {
                            const int slot = (ple_hist_pos_ - back) % ring_len;
                            acc += wconv[ch * kern + k] * ple_conv_hist_[static_cast<size_t>(slot) * HC_DIM + ch];
                        }
                    }
                    res_hc[ch] += gated[ch] + silu_f(acc);
                }
                ple_hist_pos_ += 1;
            }
        }
    }

    // Fused Hyper-Connection Pre-Mix
    void run_hc_mix(const float * res_hc, const TensorInfo * w_norm, const TensorInfo * w_down_inj,
                    const TensorInfo * w_down, const TensorInfo * w_inj, const TensorInfo * w_up,
                    float * out_mixed, float * out_inj) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(res_hc + c * H, wn + c * H, hc_xn_.data() + c * H, H, cfg_.rms_eps);
        }
        if (w_down_inj) {
            matvec_parallel(*w_down_inj, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < cfg_.hc_lr; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj) {
                for (int c = 0; c < HC; ++c) out_inj[c] = hc_lo_inj_[cfg_.hc_lr + c] * inv_hc;
            }
        } else {
            matvec_parallel(*w_down, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < cfg_.hc_lr; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj && w_inj) {
                matvec_parallel(*w_inj, hc_xn_.data(), out_inj);
                for (int c = 0; c < HC; ++c) out_inj[c] *= inv_hc;
            }
        }
        matvec_parallel(*w_up, hc_lo_inj_.data(), hc_gate_.data());
#if defined(__aarch64__)
        if (HC == 4) {
            const float * x0 = hc_xn_.data() + 0 * H, * x1 = hc_xn_.data() + 1 * H;
            const float * x2 = hc_xn_.data() + 2 * H, * x3 = hc_xn_.data() + 3 * H;
            const float * g0 = hc_gate_.data() + 0 * H, * g1 = hc_gate_.data() + 1 * H;
            const float * g2 = hc_gate_.data() + 2 * H, * g3 = hc_gate_.data() + 3 * H;
            const float32x4_t v_inv = vdupq_n_f32(inv_hc);
            for (int i = 0; i < H; i += 4) {
                float32x4_t s = vmulq_f32(vld1q_f32(x0 + i), neon_sigmoid_f32x4(vld1q_f32(g0 + i)));
                s = vfmaq_f32(s, vld1q_f32(x1 + i), neon_sigmoid_f32x4(vld1q_f32(g1 + i)));
                s = vfmaq_f32(s, vld1q_f32(x2 + i), neon_sigmoid_f32x4(vld1q_f32(g2 + i)));
                s = vfmaq_f32(s, vld1q_f32(x3 + i), neon_sigmoid_f32x4(vld1q_f32(g3 + i)));
                vst1q_f32(out_mixed + i, vmulq_f32(s, v_inv));
            }
        } else {
            for (int i = 0; i < H; ++i) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += hc_xn_[c * H + i] * sigmoid_f(hc_gate_[c * H + i]);
                out_mixed[i] = s * inv_hc;
            }
        }
#else
        for (int i = 0; i < H; ++i) {
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) {
                const int idx = c * H + i;
                s += hc_xn_[idx] * sigmoid_f(hc_gate_[idx]);
            }
            out_mixed[i] = s * inv_hc;
        }
#endif
    }

    void hc_combine_inplace(float * __restrict res_hc, const float * __restrict block_out, const float * __restrict inj) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
#if defined(__aarch64__)
        if (HC == 4) {
            const float32x4_t w0 = vdupq_n_f32(2.0f * sigmoid_f(inj[0]));
            const float32x4_t w1 = vdupq_n_f32(2.0f * sigmoid_f(inj[1]));
            const float32x4_t w2 = vdupq_n_f32(2.0f * sigmoid_f(inj[2]));
            const float32x4_t w3 = vdupq_n_f32(2.0f * sigmoid_f(inj[3]));
            float * d0 = res_hc + 0 * H, * d1 = res_hc + 1 * H;
            float * d2 = res_hc + 2 * H, * d3 = res_hc + 3 * H;
            for (int i = 0; i < H; i += 4) {
                const float32x4_t b = vld1q_f32(block_out + i);
                vst1q_f32(d0 + i, vfmaq_f32(vld1q_f32(d0 + i), b, w0));
                vst1q_f32(d1 + i, vfmaq_f32(vld1q_f32(d1 + i), b, w1));
                vst1q_f32(d2 + i, vfmaq_f32(vld1q_f32(d2 + i), b, w2));
                vst1q_f32(d3 + i, vfmaq_f32(vld1q_f32(d3 + i), b, w3));
            }
            return;
        }
#endif
        for (int c = 0; c < HC; ++c) {
            const float w = 2.0f * sigmoid_f(inj[c]);
            float * dst = res_hc + c * H;
            for (int i = 0; i < H; ++i) dst[i] += block_out[i] * w;
        }
    }

    // Batched Hyper-Connection Pre-Mix (Turbo v5: Fused parallel norm+quant + Zero-RAM fused w_up+sigmoid+HC=4 sum!)
    void run_hc_mix_batch(int B, const float * res_b, const TensorInfo * w_norm, const TensorInfo * w_down_inj,
                          const TensorInfo * w_down, const TensorInfo * w_inj, const TensorInfo * w_up,
                          float * out_mixed_b, float * out_inj_b) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        const int LR = cfg_.hc_lr;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);

        float * xn_b = ba_.xn_b.data();
        const TensorInfo * w_first = w_down_inj ? w_down_inj : w_down;
        const TensorType ft = w_first ? w_first->type : TensorType::F32;
        const bool f_q8k = needs_q8k(ft);
        const bool f_pre32 = (ft == TensorType::Q4_0 || ft == TensorType::Q8_0);
        const bool f_q8 = (!f_q8k && ft != TensorType::F32 && ft != TensorType::Q2_0);
        const bool fuse_prep = (B >= 2 && w_first && (f_pre32 || f_q8k || f_q8));
        const int nb32 = HC_DIM / 32;
        const int nb256 = HC_DIM / 256;

        auto do_norm = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * xt = xn_b + static_cast<size_t>(t) * HC_DIM;
                for (int c = 0; c < HC; ++c) {
                    rmsnorm_1d(res_b + static_cast<size_t>(t) * HC_DIM + c * H, wn + c * H,
                               xt + c * H, H, cfg_.rms_eps);
                }
                if (fuse_prep) {
                    ba_.xf_ptrs[t] = xt;
                    ba_.q8_ptrs[t] = nullptr;
                    ba_.q8k_ptrs[t] = nullptr;
                    ba_.pre32_ptrs[t] = nullptr;
                    ba_.pre64_ptrs[t] = nullptr;
                    if (f_q8k) {
                        BlockQ8_K * qp = ba_.b_q8k.data() + static_cast<size_t>(t) * nb256;
                        quantize_q8_K(xt, qp, HC_DIM);
                        ba_.q8k_ptrs[t] = qp;
                    } else {
                        BlockQ8_0 * qp = ba_.b_q8.data() + static_cast<size_t>(t) * nb32;
                        quantize_q8_0(xt, qp, HC_DIM);
                        ba_.q8_ptrs[t] = qp;
                        if (f_pre32) {
                            PreQ8_0_32 * pp = ba_.b_pre32.data() + static_cast<size_t>(t) * nb32;
                            prepare_q8_0_32(qp, pp, HC_DIM);
                            ba_.pre32_ptrs[t] = pp;
                        }
                    }
                }
            }
        };
        if (B >= 2) pool_->parallel_steal(B, 1, [&](int a, int b) { do_norm(a, b); });
        else do_norm(0, B);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
        ba_.pre32_blk_ready = (fuse_prep && f_pre32 && B >= 2 && B <= 8);
        if (ba_.pre32_blk_ready) {
            pack_pre32_blk_dotprod(nb32, ba_.pre32_ptrs.data(), B, ba_.b_pre32_blk.data());
        }
#endif

        float * lo_b = ba_.lo_b.data();
        if (w_down_inj) {
            float * li_b = ba_.li_b.data();
            matvec_batch_parallel(*w_down_inj, B, xn_b, HC_DIM, li_b, LR + HC, true, fuse_prep);
            for (int t = 0; t < B; ++t) {
                const float * src = li_b + static_cast<size_t>(t) * (LR + HC);
                float * lo = lo_b + static_cast<size_t>(t) * LR;
#if defined(__aarch64__)
                const float32x4_t vi = vdupq_n_f32(inv_hc);
                int i = 0;
                for (; i + 3 < LR; i += 4) vst1q_f32(lo + i, neon_silu_f32x4(vmulq_f32(vld1q_f32(src + i), vi)));
                for (; i < LR; ++i) lo[i] = silu_f(src[i] * inv_hc);
#else
                for (int i = 0; i < LR; ++i) lo[i] = silu_f(src[i] * inv_hc);
#endif
                if (out_inj_b) {
                    for (int c = 0; c < HC; ++c) out_inj_b[t * HC + c] = src[LR + c] * inv_hc;
                }
            }
        } else {
            matvec_batch_parallel(*w_down, B, xn_b, HC_DIM, lo_b, LR, true, fuse_prep);
            const int n_lo = B * LR;
#if defined(__aarch64__)
            const float32x4_t vi = vdupq_n_f32(inv_hc);
            int i = 0;
            for (; i + 3 < n_lo; i += 4) vst1q_f32(lo_b + i, neon_silu_f32x4(vmulq_f32(vld1q_f32(lo_b + i), vi)));
            for (; i < n_lo; ++i) lo_b[i] = silu_f(lo_b[i] * inv_hc);
#else
            for (int i = 0; i < n_lo; ++i) lo_b[i] = silu_f(lo_b[i] * inv_hc);
#endif
            if (out_inj_b && w_inj) {
                const bool same_prep = (fuse_prep && w_inj->type == ft);
                matvec_batch_parallel(*w_inj, B, xn_b, HC_DIM, out_inj_b, HC, true, same_prep);
                for (int i = 0; i < B * HC; ++i) out_inj_b[i] *= inv_hc;
            }
        }

        // Turbo v5: Zero-RAM Fused w_up + sigmoid + HC=4 gated mix (eliminates 100% gate_b DRAM traffic + 1 barrier!)
        const PackedQ4Slot * ps_up = (w_up->type == TensorType::Q4_0) ? find_packed_q4(w_up) : nullptr;
        const PackedQ4_K * pk_up = (w_up->type == TensorType::Q4_K) ? find_packed_q4k(w_up) : nullptr;
        const bool vk_up = (ps_up && ps_up->vk_uma.buf && B >= 8 && (HC_DIM & 3) == 0);
        if (HC == 4 && (H & 3) == 0 && !vk_up && (ps_up || pk_up)) {
            batch_prepare_x(B, lo_b, LR, LR, w_up->type);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
            const int bstep = (B <= 5) ? B : 4;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            const int bstep = (B <= 8) ? B : 4;
#else
            const int bstep = 4;
#endif
            const int H_div4 = H / 4;
            pool_->parallel_steal(H, 64, [&](int r0, int r1) {
#if defined(__aarch64__)
                const float32x4_t v_inv = vdupq_n_f32(inv_hc);
#endif
                for (int i = r0; i < r1; i += 4) {
                    const size_t ig = static_cast<size_t>(i / 4);
                    for (int b0 = 0; b0 < B; b0 += bstep) {
                        const int bn = std::min(bstep, B - b0);
                        alignas(16) float g[8][4];
                        float * gptrs[8] = { g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7] };
#if defined(__aarch64__)
                        float32x4_t s[8];
                        for (int c = 0; c < 4; ++c) {
                            const size_t row_g = static_cast<size_t>(c) * H_div4 + ig;
                            if (ps_up) {
#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
                                if (ba_.pre32_blk_ready && b0 == 0 && bn == B) {
                                    dot_packed_q4_0_pre_4r_bn_blk(ps_up->packed.nb, bn, gptrs, 0,
                                                                  ps_up->packed.tiles + row_g * ps_up->packed.nb,
                                                                  ba_.b_pre32_blk.data());
                                } else {
                                    dot_packed_q4_0_pre_4r_bn(ps_up->packed.nb, bn, gptrs, 0,
                                                              ps_up->packed.tiles + row_g * ps_up->packed.nb,
                                                              ba_.pre32_ptrs.data() + b0);
                                }
#else
                                dot_packed_q4_0_pre_4r_bn(ps_up->packed.nb, bn, gptrs, 0,
                                                          ps_up->packed.tiles + row_g * ps_up->packed.nb,
                                                          ba_.pre32_ptrs.data() + b0);
#endif
                            } else {
                                dot_packed_q4_K_q8_K_4r_bn(pk_up->nb, bn, gptrs, 0,
                                                           pk_up->tiles + row_g * pk_up->nb,
                                                           ba_.q8k_ptrs.data() + b0);
                            }
                            for (int b = 0; b < bn; ++b) {
                                const float * xnc = xn_b + static_cast<size_t>(b0 + b) * HC_DIM + c * H + i;
                                const float32x4_t sg = neon_sigmoid_f32x4(vld1q_f32(g[b]));
                                s[b] = (c == 0) ? vmulq_f32(vld1q_f32(xnc), sg)
                                                : vfmaq_f32(s[b], vld1q_f32(xnc), sg);
                            }
                        }
                        for (int b = 0; b < bn; ++b) {
                            vst1q_f32(out_mixed_b + static_cast<size_t>(b0 + b) * H + i, vmulq_f32(s[b], v_inv));
                        }
#else
                        float s[8][4] = {};
                        for (int c = 0; c < 4; ++c) {
                            const size_t row_g = static_cast<size_t>(c) * H_div4 + ig;
                            if (ps_up) {
                                dot_packed_q4_0_pre_4r_bn(ps_up->packed.nb, bn, gptrs, 0,
                                                          ps_up->packed.tiles + row_g * ps_up->packed.nb,
                                                          ba_.pre32_ptrs.data() + b0);
                            } else {
                                dot_packed_q4_K_q8_K_4r_bn(pk_up->nb, bn, gptrs, 0,
                                                           pk_up->tiles + row_g * pk_up->nb,
                                                           ba_.q8k_ptrs.data() + b0);
                            }
                            for (int b = 0; b < bn; ++b) {
                                const float * xnc = xn_b + static_cast<size_t>(b0 + b) * HC_DIM + c * H + i;
                                for (int j = 0; j < 4; ++j) s[b][j] += xnc[j] * sigmoid_f(g[b][j]);
                            }
                        }
                        for (int b = 0; b < bn; ++b) {
                            float * om = out_mixed_b + static_cast<size_t>(b0 + b) * H + i;
                            for (int j = 0; j < 4; ++j) om[j] = s[b][j] * inv_hc;
                        }
#endif
                    }
                }
            });
            return;
        }

        float * gate_b = ba_.gate_b.data();
        matvec_batch_parallel(*w_up, B, lo_b, LR, gate_b, HC_DIM);
        auto do_mix = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const float * xn = xn_b + static_cast<size_t>(t) * HC_DIM;
                const float * gt = gate_b + static_cast<size_t>(t) * HC_DIM;
                float * om = out_mixed_b + static_cast<size_t>(t) * H;
#if defined(__aarch64__)
                if (HC == 4) {
                    const float32x4_t v_inv = vdupq_n_f32(inv_hc);
                    for (int i = 0; i < H; i += 4) {
                        float32x4_t s = vmulq_f32(vld1q_f32(xn + 0 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 0 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 1 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 1 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 2 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 2 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 3 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 3 * H + i)));
                        vst1q_f32(om + i, vmulq_f32(s, v_inv));
                    }
                    continue;
                }
#endif
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < HC; ++c) s += xn[c * H + i] * sigmoid_f(gt[c * H + i]);
                    om[i] = s * inv_hc;
                }
            }
        };
        if (B >= 2) pool_->parallel_steal(B, 1, [&](int a, int b) { do_mix(a, b); });
        else do_mix(0, B);
    }

    // Wave 9: State-Only DeltaNet rank-1 update (ARMv8.2 native FP16 state -> 32 KB/head fits 100% in L1D, 2x less BW!)
    static inline void deltanet_state_only(int dk, SsmElem * __restrict S,
                                           const float * __restrict kh, const float * __restrict vh,
                                           float beta, float decay) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            __fp16 * srow = S + j * dk;
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                const float16x8_t h01 = vld1q_f16(srow + i + 0);
                const float16x8_t h23 = vld1q_f16(srow + i + 8);
                dk0 = vfmaq_f32(dk0, vcvt_f32_f16(vget_low_f16(h01)),  vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vcvt_f32_f16(vget_high_f16(h01)), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vcvt_f32_f16(vget_low_f16(h23)),  vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vcvt_f32_f16(vget_high_f16(h23)), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            for (int i = 0; i < dk; i += 16) {
                const float16x8_t h01 = vld1q_f16(srow + i + 0);
                const float16x8_t h23 = vld1q_f16(srow + i + 8);
                const float32x4_t s0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h01)),  v_dec), v_dj, vld1q_f32(kh + i +  0));
                const float32x4_t s1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h01)), v_dec), v_dj, vld1q_f32(kh + i +  4));
                const float32x4_t s2 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h23)),  v_dec), v_dj, vld1q_f32(kh + i +  8));
                const float32x4_t s3 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h23)), v_dec), v_dj, vld1q_f32(kh + i + 12));
                vst1q_f16(srow + i + 0, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                vst1q_f16(srow + i + 8, vcombine_f16(vcvt_f16_f32(s2), vcvt_f16_f32(s3)));
            }
        }
#elif defined(__aarch64__)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                dk0 = vfmaq_f32(dk0, vld1q_f32(srow + i +  0), vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vld1q_f32(srow + i +  4), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vld1q_f32(srow + i +  8), vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vld1q_f32(srow + i + 12), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            for (int i = 0; i < dk; i += 16) {
                vst1q_f32(srow + i +  0, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0)));
                vst1q_f32(srow + i +  4, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4)));
                vst1q_f32(srow + i +  8, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8)));
                vst1q_f32(srow + i + 12, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12)));
            }
        }
#else
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float dot_k = 0.0f;
            for (int i = 0; i < dk; ++i) dot_k += srow[i] * kh[i];
            const float dj = (vh[j] - dot_k * decay) * beta;
            for (int i = 0; i < dk; ++i) srow[i] = srow[i] * decay + dj * kh[i];
        }
#endif
    }

    // Wave 15 (P1-5): Single-Load FP16-State Fused DeltaNet head step (0-ULP bit-exact! Cuts FP16 loads & converts 2x!)
    static inline void deltanet_head_fused(int dk, SsmElem * __restrict S,
                                           const float * __restrict qh, const float * __restrict kh,
                                           const float * __restrict vh, const float * __restrict zh,
                                           const float * __restrict ssm_nw,
                                           float beta, float decay, float scale, float rms_eps,
                                           float * __restrict yh) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        alignas(64) float s_buf[128];
        for (int j = 0; j < dk; ++j) {
            __fp16 * srow = S + j * dk;
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            if (dk <= 128) {
                for (int i = 0; i < dk; i += 16) {
                    const float16x8_t h01 = vld1q_f16(srow + i + 0);
                    const float16x8_t h23 = vld1q_f16(srow + i + 8);
                    const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(h01));
                    const float32x4_t f1 = vcvt_f32_f16(vget_high_f16(h01));
                    const float32x4_t f2 = vcvt_f32_f16(vget_low_f16(h23));
                    const float32x4_t f3 = vcvt_f32_f16(vget_high_f16(h23));
                    vst1q_f32(s_buf + i +  0, f0); vst1q_f32(s_buf + i +  4, f1);
                    vst1q_f32(s_buf + i +  8, f2); vst1q_f32(s_buf + i + 12, f3);
                    dk0 = vfmaq_f32(dk0, f0, vld1q_f32(kh + i +  0));
                    dk1 = vfmaq_f32(dk1, f1, vld1q_f32(kh + i +  4));
                    dk2 = vfmaq_f32(dk2, f2, vld1q_f32(kh + i +  8));
                    dk3 = vfmaq_f32(dk3, f3, vld1q_f32(kh + i + 12));
                }
                const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
                const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
                float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
                float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 16) {
                    const float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(s_buf + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0));
                    const float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(s_buf + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4));
                    const float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(s_buf + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8));
                    const float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(s_buf + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12));
                    vst1q_f16(srow + i + 0, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                    vst1q_f16(srow + i + 8, vcombine_f16(vcvt_f16_f32(s2), vcvt_f16_f32(s3)));
                    dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
                    dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
                    dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
                    dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
                }
                yh[j] = vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) * scale;
            } else {
                for (int i = 0; i < dk; i += 16) {
                    const float16x8_t h01 = vld1q_f16(srow + i + 0);
                    const float16x8_t h23 = vld1q_f16(srow + i + 8);
                    dk0 = vfmaq_f32(dk0, vcvt_f32_f16(vget_low_f16(h01)),  vld1q_f32(kh + i +  0));
                    dk1 = vfmaq_f32(dk1, vcvt_f32_f16(vget_high_f16(h01)), vld1q_f32(kh + i +  4));
                    dk2 = vfmaq_f32(dk2, vcvt_f32_f16(vget_low_f16(h23)),  vld1q_f32(kh + i +  8));
                    dk3 = vfmaq_f32(dk3, vcvt_f32_f16(vget_high_f16(h23)), vld1q_f32(kh + i + 12));
                }
                const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
                const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
                float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
                float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 16) {
                    const float16x8_t h01 = vld1q_f16(srow + i + 0);
                    const float16x8_t h23 = vld1q_f16(srow + i + 8);
                    const float32x4_t s0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h01)),  v_dec), v_dj, vld1q_f32(kh + i +  0));
                    const float32x4_t s1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h01)), v_dec), v_dj, vld1q_f32(kh + i +  4));
                    const float32x4_t s2 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h23)),  v_dec), v_dj, vld1q_f32(kh + i +  8));
                    const float32x4_t s3 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h23)), v_dec), v_dj, vld1q_f32(kh + i + 12));
                    vst1q_f16(srow + i + 0, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                    vst1q_f16(srow + i + 8, vcombine_f16(vcvt_f16_f32(s2), vcvt_f16_f32(s3)));
                    dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
                    dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
                    dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
                    dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
                }
                yh[j] = vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) * scale;
            }
        }
        float32x4_t ss0 = vdupq_n_f32(0), ss1 = vdupq_n_f32(0);
        for (int j = 0; j < dk; j += 8) {
            float32x4_t y0 = vld1q_f32(yh + j + 0), y1 = vld1q_f32(yh + j + 4);
            ss0 = vfmaq_f32(ss0, y0, y0); ss1 = vfmaq_f32(ss1, y1, y1);
        }
        const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vaddq_f32(ss0, ss1)) / dk + rms_eps));
        for (int j = 0; j < dk; j += 4) {
            float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + j), vinv), vld1q_f32(ssm_nw + j));
            vst1q_f32(yh + j, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + j))));
        }
#elif defined(__aarch64__)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            // Pass 1: READ-ONLY dot(srow, kh) -> ZERO stores, ZERO store-to-load forwarding stalls!
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                dk0 = vfmaq_f32(dk0, vld1q_f32(srow + i +  0), vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vld1q_f32(srow + i +  4), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vld1q_f32(srow + i +  8), vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vld1q_f32(srow + i + 12), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            // Pass 2: Fused decay + rank-1 update + SINGLE store + output dot_q!
            float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
            float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0));
                float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4));
                float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8));
                float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12));
                vst1q_f32(srow + i +  0, s0); vst1q_f32(srow + i +  4, s1);
                vst1q_f32(srow + i +  8, s2); vst1q_f32(srow + i + 12, s3);
                dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
                dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
                dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
                dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
            }
            yh[j] = vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) * scale;
        }
        float32x4_t ss0 = vdupq_n_f32(0), ss1 = vdupq_n_f32(0);
        for (int j = 0; j < dk; j += 8) {
            float32x4_t y0 = vld1q_f32(yh + j + 0), y1 = vld1q_f32(yh + j + 4);
            ss0 = vfmaq_f32(ss0, y0, y0); ss1 = vfmaq_f32(ss1, y1, y1);
        }
        const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vaddq_f32(ss0, ss1)) / dk + rms_eps));
        for (int j = 0; j < dk; j += 4) {
            float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + j), vinv), vld1q_f32(ssm_nw + j));
            vst1q_f32(yh + j, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + j))));
        }
#else
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float dot_k = 0.0f;
            for (int i = 0; i < dk; ++i) dot_k += srow[i] * kh[i];
            dot_k *= decay;
            const float dj = (vh[j] - dot_k) * beta;
            float dot_q = 0.0f;
            for (int i = 0; i < dk; ++i) {
                const float sv = srow[i] * decay + dj * kh[i];
                srow[i] = sv;
                dot_q += sv * qh[i];
            }
            yh[j] = dot_q * scale;
        }
        float ss = 0.0f;
        for (int j = 0; j < dk; ++j) ss += yh[j] * yh[j];
        const float inv = 1.0f / std::sqrt(ss / dk + rms_eps);
        for (int j = 0; j < dk; ++j) yh[j] = yh[j] * inv * ssm_nw[j] * sigmoid_f(zh[j]);
#endif
    }

    // Wave 15 (P1-5): Exact Chunkwise WY-Representation Gated DeltaNet Prefill (C=32 -> 32x less S traffic!)
    // Exact recurrence algebra:
    //   delta_t = beta_t * (v_t - exp(G_t) * S_start * k_t) - sum_{j<t} [beta_t * exp(G_t - G_j) * (k_j^T k_t)] * delta_j
    //   y_t     = scale * (exp(G_t) * S_start * q_t + sum_{j<=t} [exp(G_t - G_j) * (k_j^T q_t)] * delta_j)
    //   S_end   = exp(G_{C-1}) * S_start + sum_{j<C} [exp(G_{C-1} - G_j) * delta_j] * k_j^T
    static inline void deltanet_head_chunk_wy(
            int dk, int C, SsmElem * __restrict S,
            const float * const * q_ptrs, const float * const * k_ptrs,
            const float * const * v_ptrs, const float * const * z_ptrs,
            const float * beta_c, const float * g_c,
            const float * __restrict ssm_nw, float scale, float rms_eps,
            float * const * y_ptrs, bool update_state = true) {
        static constexpr int kMaxC = 32;
        static constexpr int kMaxDk = 128;
        float G[kMaxC], exp_G[kMaxC];
        float g_acc = 0.0f;
        for (int t = 0; t < C; ++t) {
            g_acc += g_c[t];
            G[t] = g_acc;
            exp_G[t] = std::exp(g_acc);
        }
        alignas(64) float U[kMaxC][kMaxDk];
        alignas(64) float Q_s[kMaxC][kMaxDk];
        alignas(64) float s_r[kMaxDk];

        // Sweep 1 (READ-ONLY): load S[r] ONCE for all C tokens -> P[t][r]=dot(S[r], k_t) & Q_s[t][r]=dot(S[r], q_t)!
        // Tarkh v2.1 Sprint-6B: Zero-s_r 4-token register-fused FP16->FP32 sweep (0-ULP bit-exact to 2-way ak0+ak1!).
        for (int r = 0; r < dk; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const __fp16 * srow = S + r * dk;
            if (r + 2 < dk) __builtin_prefetch(S + (r + 2) * dk, 0, 0);
            int t0 = 0;
            for (; t0 + 3 < C; t0 += 4) {
                const float * k0 = k_ptrs[t0 + 0], * q0 = q_ptrs[t0 + 0];
                const float * k1 = k_ptrs[t0 + 1], * q1 = q_ptrs[t0 + 1];
                const float * k2 = k_ptrs[t0 + 2], * q2 = q_ptrs[t0 + 2];
                const float * k3 = k_ptrs[t0 + 3], * q3 = q_ptrs[t0 + 3];
                float32x4_t ak00 = vdupq_n_f32(0), ak01 = vdupq_n_f32(0), aq00 = vdupq_n_f32(0), aq01 = vdupq_n_f32(0);
                float32x4_t ak10 = vdupq_n_f32(0), ak11 = vdupq_n_f32(0), aq10 = vdupq_n_f32(0), aq11 = vdupq_n_f32(0);
                float32x4_t ak20 = vdupq_n_f32(0), ak21 = vdupq_n_f32(0), aq20 = vdupq_n_f32(0), aq21 = vdupq_n_f32(0);
                float32x4_t ak30 = vdupq_n_f32(0), ak31 = vdupq_n_f32(0), aq30 = vdupq_n_f32(0), aq31 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 8) {
                    const float16x8_t h = vld1q_f16(srow + i);
                    const float32x4_t sv0 = vcvt_f32_f16(vget_low_f16(h));
                    const float32x4_t sv1 = vcvt_f32_f16(vget_high_f16(h));
                    ak00 = vfmaq_f32(ak00, sv0, vld1q_f32(k0 + i)); ak01 = vfmaq_f32(ak01, sv1, vld1q_f32(k0 + i + 4));
                    aq00 = vfmaq_f32(aq00, sv0, vld1q_f32(q0 + i)); aq01 = vfmaq_f32(aq01, sv1, vld1q_f32(q0 + i + 4));
                    ak10 = vfmaq_f32(ak10, sv0, vld1q_f32(k1 + i)); ak11 = vfmaq_f32(ak11, sv1, vld1q_f32(k1 + i + 4));
                    aq10 = vfmaq_f32(aq10, sv0, vld1q_f32(q1 + i)); aq11 = vfmaq_f32(aq11, sv1, vld1q_f32(q1 + i + 4));
                    ak20 = vfmaq_f32(ak20, sv0, vld1q_f32(k2 + i)); ak21 = vfmaq_f32(ak21, sv1, vld1q_f32(k2 + i + 4));
                    aq20 = vfmaq_f32(aq20, sv0, vld1q_f32(q2 + i)); aq21 = vfmaq_f32(aq21, sv1, vld1q_f32(q2 + i + 4));
                    ak30 = vfmaq_f32(ak30, sv0, vld1q_f32(k3 + i)); ak31 = vfmaq_f32(ak31, sv1, vld1q_f32(k3 + i + 4));
                    aq30 = vfmaq_f32(aq30, sv0, vld1q_f32(q3 + i)); aq31 = vfmaq_f32(aq31, sv1, vld1q_f32(q3 + i + 4));
                }
                U[t0 + 0][r] = vaddvq_f32(vaddq_f32(ak00, ak01)); Q_s[t0 + 0][r] = vaddvq_f32(vaddq_f32(aq00, aq01));
                U[t0 + 1][r] = vaddvq_f32(vaddq_f32(ak10, ak11)); Q_s[t0 + 1][r] = vaddvq_f32(vaddq_f32(aq10, aq11));
                U[t0 + 2][r] = vaddvq_f32(vaddq_f32(ak20, ak21)); Q_s[t0 + 2][r] = vaddvq_f32(vaddq_f32(aq20, aq21));
                U[t0 + 3][r] = vaddvq_f32(vaddq_f32(ak30, ak31)); Q_s[t0 + 3][r] = vaddvq_f32(vaddq_f32(aq30, aq31));
            }
            if (t0 + 1 < C) {
                const float * k0 = k_ptrs[t0 + 0], * q0 = q_ptrs[t0 + 0];
                const float * k1 = k_ptrs[t0 + 1], * q1 = q_ptrs[t0 + 1];
                float32x4_t ak00 = vdupq_n_f32(0), ak01 = vdupq_n_f32(0), aq00 = vdupq_n_f32(0), aq01 = vdupq_n_f32(0);
                float32x4_t ak10 = vdupq_n_f32(0), ak11 = vdupq_n_f32(0), aq10 = vdupq_n_f32(0), aq11 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 8) {
                    const float16x8_t h = vld1q_f16(srow + i);
                    const float32x4_t sv0 = vcvt_f32_f16(vget_low_f16(h));
                    const float32x4_t sv1 = vcvt_f32_f16(vget_high_f16(h));
                    ak00 = vfmaq_f32(ak00, sv0, vld1q_f32(k0 + i)); ak01 = vfmaq_f32(ak01, sv1, vld1q_f32(k0 + i + 4));
                    aq00 = vfmaq_f32(aq00, sv0, vld1q_f32(q0 + i)); aq01 = vfmaq_f32(aq01, sv1, vld1q_f32(q0 + i + 4));
                    ak10 = vfmaq_f32(ak10, sv0, vld1q_f32(k1 + i)); ak11 = vfmaq_f32(ak11, sv1, vld1q_f32(k1 + i + 4));
                    aq10 = vfmaq_f32(aq10, sv0, vld1q_f32(q1 + i)); aq11 = vfmaq_f32(aq11, sv1, vld1q_f32(q1 + i + 4));
                }
                U[t0 + 0][r] = vaddvq_f32(vaddq_f32(ak00, ak01)); Q_s[t0 + 0][r] = vaddvq_f32(vaddq_f32(aq00, aq01));
                U[t0 + 1][r] = vaddvq_f32(vaddq_f32(ak10, ak11)); Q_s[t0 + 1][r] = vaddvq_f32(vaddq_f32(aq10, aq11));
                t0 += 2;
            }
            if (t0 < C) {
                const float * kt = k_ptrs[t0], * qt = q_ptrs[t0];
                float32x4_t ak0 = vdupq_n_f32(0), ak1 = vdupq_n_f32(0), aq0 = vdupq_n_f32(0), aq1 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 8) {
                    const float16x8_t h = vld1q_f16(srow + i);
                    const float32x4_t sv0 = vcvt_f32_f16(vget_low_f16(h));
                    const float32x4_t sv1 = vcvt_f32_f16(vget_high_f16(h));
                    ak0 = vfmaq_f32(ak0, sv0, vld1q_f32(kt + i)); ak1 = vfmaq_f32(ak1, sv1, vld1q_f32(kt + i + 4));
                    aq0 = vfmaq_f32(aq0, sv0, vld1q_f32(qt + i)); aq1 = vfmaq_f32(aq1, sv1, vld1q_f32(qt + i + 4));
                }
                U[t0][r] = vaddvq_f32(vaddq_f32(ak0, ak1)); Q_s[t0][r] = vaddvq_f32(vaddq_f32(aq0, aq1));
            }
            continue;
#else
            const float * srow = S + r * dk;
            std::memcpy(s_r, srow, static_cast<size_t>(dk) * sizeof(float));
#endif
            for (int t = 0; t < C; ++t) {
                const float * kt = k_ptrs[t];
                const float * qt = q_ptrs[t];
#if defined(__aarch64__)
                float32x4_t ak0 = vdupq_n_f32(0), ak1 = vdupq_n_f32(0);
                float32x4_t aq0 = vdupq_n_f32(0), aq1 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 8) {
                    const float32x4_t sv0 = vld1q_f32(s_r + i + 0);
                    const float32x4_t sv1 = vld1q_f32(s_r + i + 4);
                    ak0 = vfmaq_f32(ak0, sv0, vld1q_f32(kt + i + 0));
                    ak1 = vfmaq_f32(ak1, sv1, vld1q_f32(kt + i + 4));
                    aq0 = vfmaq_f32(aq0, sv0, vld1q_f32(qt + i + 0));
                    aq1 = vfmaq_f32(aq1, sv1, vld1q_f32(qt + i + 4));
                }
                U[t][r]   = vaddvq_f32(vaddq_f32(ak0, ak1));
                Q_s[t][r] = vaddvq_f32(vaddq_f32(aq0, aq1));
#elif defined(__AVX2__)
                __m256 ak0 = _mm256_setzero_ps(), ak1 = _mm256_setzero_ps();
                __m256 aq0 = _mm256_setzero_ps(), aq1 = _mm256_setzero_ps();
                for (int i = 0; i < dk; i += 16) {
                    const __m256 sv0 = _mm256_load_ps(s_r + i + 0);
                    const __m256 sv1 = _mm256_load_ps(s_r + i + 8);
                    ak0 = _mm256_fmadd_ps(sv0, _mm256_loadu_ps(kt + i + 0), ak0);
                    ak1 = _mm256_fmadd_ps(sv1, _mm256_loadu_ps(kt + i + 8), ak1);
                    aq0 = _mm256_fmadd_ps(sv0, _mm256_loadu_ps(qt + i + 0), aq0);
                    aq1 = _mm256_fmadd_ps(sv1, _mm256_loadu_ps(qt + i + 8), aq1);
                }
                auto hsum256 = [](__m256 v) -> float {
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 s = _mm_add_ps(lo, hi);
                    s = _mm_hadd_ps(s, s);
                    s = _mm_hadd_ps(s, s);
                    return _mm_cvtss_f32(s);
                };
                U[t][r]   = hsum256(_mm256_add_ps(ak0, ak1));
                Q_s[t][r] = hsum256(_mm256_add_ps(aq0, aq1));
#else
                float ak = 0.0f, aq = 0.0f;
                for (int i = 0; i < dk; ++i) { ak += s_r[i] * kt[i]; aq += s_r[i] * qt[i]; }
                U[t][r]   = ak;
                Q_s[t][r] = aq;
#endif
            }
        }

        // Tiny CxC lower-triangular Gram matrices: K_gram[t][j] = dot(k_j, k_t), QK_gram[t][j] = dot(k_j, q_t)
        float K_gram[kMaxC][kMaxC];
        float QK_gram[kMaxC][kMaxC];
        for (int t = 0; t < C; ++t) {
            const float * kt = k_ptrs[t];
            const float * qt = q_ptrs[t];
            for (int j = 0; j <= t; ++j) {
                const float * kj = k_ptrs[j];
                float dk_v = 0.0f, dq_v = 0.0f;
#if defined(__aarch64__)
                float32x4_t vk0 = vdupq_n_f32(0), vq0 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 4) {
                    const float32x4_t xj = vld1q_f32(kj + i);
                    vk0 = vfmaq_f32(vk0, xj, vld1q_f32(kt + i));
                    vq0 = vfmaq_f32(vq0, xj, vld1q_f32(qt + i));
                }
                dk_v = vaddvq_f32(vk0); dq_v = vaddvq_f32(vq0);
#else
                for (int i = 0; i < dk; ++i) { dk_v += kj[i] * kt[i]; dq_v += kj[i] * qt[i]; }
#endif
                K_gram[t][j] = dk_v;
                QK_gram[t][j] = dq_v;
            }
        }

        // Exact lower-triangular forward substitution: U[t] = delta_t!
        for (int t = 0; t < C; ++t) {
            const float bt = beta_c[t];
            const float eg = exp_G[t];
            const float * vt = v_ptrs[t];
            float * ut = U[t];
            for (int r = 0; r < dk; ++r) ut[r] = bt * (vt[r] - eg * ut[r]);
            for (int j = 0; j < t; ++j) {
                const float m = bt * std::exp(G[t] - G[j]) * K_gram[t][j];
                const float * uj = U[j];
#if defined(__aarch64__)
                const float32x4_t vm = vdupq_n_f32(m);
                for (int r = 0; r < dk; r += 4) {
                    vst1q_f32(ut + r, vfmsq_f32(vld1q_f32(ut + r), vm, vld1q_f32(uj + r)));
                }
#elif defined(__AVX2__)
                const __m256 vm = _mm256_set1_ps(m);
                for (int r = 0; r < dk; r += 8) {
                    _mm256_store_ps(ut + r, _mm256_fnmadd_ps(vm, _mm256_load_ps(uj + r), _mm256_load_ps(ut + r)));
                }
#else
                for (int r = 0; r < dk; ++r) ut[r] -= m * uj[r];
#endif
            }
        }

        // Compute exact chunk outputs y_t + RMSNorm + sigmoid(z_t)
        for (int t = 0; t < C; ++t) {
            float * yh = y_ptrs[t];
            const float eg = exp_G[t];
            for (int r = 0; r < dk; ++r) yh[r] = eg * Q_s[t][r];
            for (int j = 0; j <= t; ++j) {
                const float c_tj = std::exp(G[t] - G[j]) * QK_gram[t][j];
                const float * uj = U[j];
#if defined(__aarch64__)
                const float32x4_t vc = vdupq_n_f32(c_tj);
                for (int r = 0; r < dk; r += 4) {
                    vst1q_f32(yh + r, vfmaq_f32(vld1q_f32(yh + r), vc, vld1q_f32(uj + r)));
                }
#elif defined(__AVX2__)
                const __m256 vc = _mm256_set1_ps(c_tj);
                for (int r = 0; r < dk; r += 8) {
                    _mm256_storeu_ps(yh + r, _mm256_fmadd_ps(vc, _mm256_load_ps(uj + r), _mm256_loadu_ps(yh + r)));
                }
#else
                for (int r = 0; r < dk; ++r) yh[r] += c_tj * uj[r];
#endif
            }
            const float * zh = z_ptrs[t];
            float ss = 0.0f;
            for (int r = 0; r < dk; ++r) { yh[r] *= scale; ss += yh[r] * yh[r]; }
            const float inv = 1.0f / std::sqrt(ss / dk + rms_eps);
#if defined(__aarch64__)
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (int r = 0; r < dk; r += 4) {
                float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + r), vinv), vld1q_f32(ssm_nw + r));
                vst1q_f32(yh + r, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + r))));
            }
#else
            for (int r = 0; r < dk; ++r) yh[r] = yh[r] * inv * ssm_nw[r] * sigmoid_f(zh[r]);
#endif
        }

        if (!update_state) return;

        // Sweep 2 (WRITE-BACK): pre-scale U[j] by exp(G[C-1]-G[j]) & update S_end = exp(G[C-1])*S + sum_j U[j] k_j^T!
        for (int j = 0; j < C; ++j) {
            const float wd = std::exp(G[C - 1] - G[j]);
            float * uj = U[j];
            for (int r = 0; r < dk; ++r) uj[r] *= wd;
        }
        const float g_end = exp_G[C - 1];
        for (int r = 0; r < dk; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            __fp16 * srow = S + r * dk;
            if (r + 2 < dk) __builtin_prefetch(S + (r + 2) * dk, 1, 0);
            const float32x4_t vg = vdupq_n_f32(g_end);
            for (int i = 0; i < dk; i += 8) {
                const float16x8_t h = vld1q_f16(srow + i);
                float32x4_t v0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vg);
                float32x4_t v1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vg);
                for (int j = 0; j < C; ++j) {
                    const float32x4_t vw = vdupq_n_f32(U[j][r]);
                    const float * kj = k_ptrs[j] + i;
                    v0 = vfmaq_f32(v0, vw, vld1q_f32(kj));
                    v1 = vfmaq_f32(v1, vw, vld1q_f32(kj + 4));
                }
                vst1q_f16(srow + i, vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
            }
#elif defined(__aarch64__)
            float * srow = S + r * dk;
            const float32x4_t vg = vdupq_n_f32(g_end);
            for (int i = 0; i < dk; i += 8) {
                vst1q_f32(srow + i + 0, vmulq_f32(vld1q_f32(srow + i + 0), vg));
                vst1q_f32(srow + i + 4, vmulq_f32(vld1q_f32(srow + i + 4), vg));
            }
            for (int j = 0; j < C; ++j) {
                const float32x4_t vw = vdupq_n_f32(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    vst1q_f32(srow + i + 0, vfmaq_f32(vld1q_f32(srow + i + 0), vw, vld1q_f32(kj + i + 0)));
                    vst1q_f32(srow + i + 4, vfmaq_f32(vld1q_f32(srow + i + 4), vw, vld1q_f32(kj + i + 4)));
                }
            }
#elif defined(__AVX2__)
            float * srow = S + r * dk;
            const __m256 vg = _mm256_set1_ps(g_end);
            for (int i = 0; i < dk; i += 8) _mm256_storeu_ps(srow + i, _mm256_mul_ps(_mm256_loadu_ps(srow + i), vg));
            for (int j = 0; j < C; ++j) {
                const __m256 vw = _mm256_set1_ps(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    _mm256_storeu_ps(srow + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(kj + i), _mm256_loadu_ps(srow + i)));
                }
            }
#else
            float * srow = S + r * dk;
            for (int i = 0; i < dk; ++i) srow[i] *= g_end;
            for (int j = 0; j < C; ++j) {
                const float w = U[j][r];
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; ++i) srow[i] += w * kj[i];
            }
#endif
        }
    }

    // Tarkh-Turbo v16.4: Zero-Copy Read-Only SpecTree WY-Representation Gated DeltaNet!
    // Evaluates ANY arbitrary speculative tree (B <= 32, dk <= 128) in ONE read-only pass over S_perm
    // with ZERO 61 MB state memcpy and ZERO state writes (0-ULP exact to per-path deltanet_head_fused!).
    static inline void deltanet_head_tree_wy(
            int dk, int C, const SsmElem * __restrict S,
            const float * const * q_ptrs, const float * const * k_ptrs,
            const float * const * v_ptrs, const float * const * z_ptrs,
            const float * beta_c, const float * g_c,
            const int * tree_parent, const int * tree_anc_len, const int * tree_anc_list,
            const float * __restrict ssm_nw, float scale, float rms_eps,
            float * const * y_ptrs) {
        static constexpr int kMaxC = 32;
        static constexpr int kMaxDk = 128;
        float G[kMaxC], exp_G[kMaxC];
        for (int t = 0; t < C; ++t) {
            const int p = tree_parent[t];
            G[t] = (p < 0 ? 0.0f : G[p]) + g_c[t];
            exp_G[t] = std::exp(G[t]);
        }
        alignas(64) float U[kMaxC][kMaxDk];
        alignas(64) float Q_s[kMaxC][kMaxDk];
        alignas(64) float s_r[kMaxDk];

        // Sweep 1 (READ-ONLY): load S[r] ONCE for all C tree nodes -> U[t][r]=dot(S[r], k_t) & Q_s[t][r]=dot(S[r], q_t)
        for (int r = 0; r < dk; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const __fp16 * srow = S + r * dk;
            for (int i = 0; i < dk; i += 8) {
                const float16x8_t h = vld1q_f16(srow + i);
                vst1q_f32(s_r + i + 0, vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(s_r + i + 4, vcvt_f32_f16(vget_high_f16(h)));
            }
#else
            const float * srow = S + r * dk;
            std::memcpy(s_r, srow, static_cast<size_t>(dk) * sizeof(float));
#endif
            for (int t = 0; t < C; ++t) {
                const float * kt = k_ptrs[t];
                const float * qt = q_ptrs[t];
#if defined(__aarch64__)
                float32x4_t ak0 = vdupq_n_f32(0), ak1 = vdupq_n_f32(0);
                float32x4_t aq0 = vdupq_n_f32(0), aq1 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 8) {
                    const float32x4_t sv0 = vld1q_f32(s_r + i + 0);
                    const float32x4_t sv1 = vld1q_f32(s_r + i + 4);
                    ak0 = vfmaq_f32(ak0, sv0, vld1q_f32(kt + i + 0));
                    ak1 = vfmaq_f32(ak1, sv1, vld1q_f32(kt + i + 4));
                    aq0 = vfmaq_f32(aq0, sv0, vld1q_f32(qt + i + 0));
                    aq1 = vfmaq_f32(aq1, sv1, vld1q_f32(qt + i + 4));
                }
                U[t][r]   = vaddvq_f32(vaddq_f32(ak0, ak1));
                Q_s[t][r] = vaddvq_f32(vaddq_f32(aq0, aq1));
#elif defined(__AVX2__)
                __m256 ak0 = _mm256_setzero_ps(), ak1 = _mm256_setzero_ps();
                __m256 aq0 = _mm256_setzero_ps(), aq1 = _mm256_setzero_ps();
                for (int i = 0; i < dk; i += 16) {
                    const __m256 sv0 = _mm256_load_ps(s_r + i + 0);
                    const __m256 sv1 = _mm256_load_ps(s_r + i + 8);
                    ak0 = _mm256_fmadd_ps(sv0, _mm256_loadu_ps(kt + i + 0), ak0);
                    ak1 = _mm256_fmadd_ps(sv1, _mm256_loadu_ps(kt + i + 8), ak1);
                    aq0 = _mm256_fmadd_ps(sv0, _mm256_loadu_ps(qt + i + 0), aq0);
                    aq1 = _mm256_fmadd_ps(sv1, _mm256_loadu_ps(qt + i + 8), aq1);
                }
                auto hsum256 = [](__m256 v) -> float {
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 s = _mm_add_ps(lo, hi);
                    s = _mm_hadd_ps(s, s);
                    s = _mm_hadd_ps(s, s);
                    return _mm_cvtss_f32(s);
                };
                U[t][r]   = hsum256(_mm256_add_ps(ak0, ak1));
                Q_s[t][r] = hsum256(_mm256_add_ps(aq0, aq1));
#else
                float ak = 0.0f, aq = 0.0f;
                for (int i = 0; i < dk; ++i) { ak += s_r[i] * kt[i]; aq += s_r[i] * qt[i]; }
                U[t][r]   = ak;
                Q_s[t][r] = aq;
#endif
            }
        }

        // Exact ancestor-only Gram & forward substitution: U[t] = delta_t along root->t path
        float QK_anc[kMaxC][kMaxC];
        for (int t = 0; t < C; ++t) {
            const float * kt = k_ptrs[t];
            const float * qt = q_ptrs[t];
            const float * vt = v_ptrs[t];
            const float bt = beta_c[t];
            const float eg = exp_G[t];
            float * ut = U[t];
            for (int r = 0; r < dk; ++r) ut[r] = bt * (vt[r] - eg * ut[r]);

            const int alen = tree_anc_len[t];
            const int * alist = tree_anc_list + static_cast<size_t>(t) * 64u;
            for (int ai = 0; ai < alen; ++ai) {
                const int j = alist[ai];
                const float * kj = k_ptrs[j];
                float dk_v = 0.0f, dq_v = 0.0f;
#if defined(__aarch64__)
                float32x4_t vk0 = vdupq_n_f32(0), vq0 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 4) {
                    const float32x4_t xj = vld1q_f32(kj + i);
                    vk0 = vfmaq_f32(vk0, xj, vld1q_f32(kt + i));
                    vq0 = vfmaq_f32(vq0, xj, vld1q_f32(qt + i));
                }
                dk_v = vaddvq_f32(vk0); dq_v = vaddvq_f32(vq0);
#else
                for (int i = 0; i < dk; ++i) { dk_v += kj[i] * kt[i]; dq_v += kj[i] * qt[i]; }
#endif
                QK_anc[t][ai] = dq_v;
                if (ai + 1 < alen) { // strict ancestor j < t
                    const float m = bt * std::exp(G[t] - G[j]) * dk_v;
                    const float * uj = U[j];
#if defined(__aarch64__)
                    const float32x4_t vm = vdupq_n_f32(m);
                    for (int r = 0; r < dk; r += 4) {
                        vst1q_f32(ut + r, vfmsq_f32(vld1q_f32(ut + r), vm, vld1q_f32(uj + r)));
                    }
#elif defined(__AVX2__)
                    const __m256 vm = _mm256_set1_ps(m);
                    for (int r = 0; r < dk; r += 8) {
                        _mm256_store_ps(ut + r, _mm256_fnmadd_ps(vm, _mm256_load_ps(uj + r), _mm256_load_ps(ut + r)));
                    }
#else
                    for (int r = 0; r < dk; ++r) ut[r] -= m * uj[r];
#endif
                }
            }
        }

        // Exact tree outputs y_t + RMSNorm + sigmoid(z_t)
        for (int t = 0; t < C; ++t) {
            float * yh = y_ptrs[t];
            const float eg = exp_G[t];
            for (int r = 0; r < dk; ++r) yh[r] = eg * Q_s[t][r];
            const int alen = tree_anc_len[t];
            const int * alist = tree_anc_list + static_cast<size_t>(t) * 64u;
            for (int ai = 0; ai < alen; ++ai) {
                const int j = alist[ai];
                const float c_tj = std::exp(G[t] - G[j]) * QK_anc[t][ai];
                const float * uj = U[j];
#if defined(__aarch64__)
                const float32x4_t vc = vdupq_n_f32(c_tj);
                for (int r = 0; r < dk; r += 4) {
                    vst1q_f32(yh + r, vfmaq_f32(vld1q_f32(yh + r), vc, vld1q_f32(uj + r)));
                }
#elif defined(__AVX2__)
                const __m256 vc = _mm256_set1_ps(c_tj);
                for (int r = 0; r < dk; r += 8) {
                    _mm256_storeu_ps(yh + r, _mm256_fmadd_ps(vc, _mm256_load_ps(uj + r), _mm256_loadu_ps(yh + r)));
                }
#else
                for (int r = 0; r < dk; ++r) yh[r] += c_tj * uj[r];
#endif
            }
            const float * zh = z_ptrs[t];
            float ss = 0.0f;
            for (int r = 0; r < dk; ++r) { yh[r] *= scale; ss += yh[r] * yh[r]; }
            const float inv = 1.0f / std::sqrt(ss / dk + rms_eps);
#if defined(__aarch64__)
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (int r = 0; r < dk; r += 4) {
                float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + r), vinv), vld1q_f32(ssm_nw + r));
                vst1q_f32(yh + r, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + r))));
            }
#else
            for (int r = 0; r < dk; ++r) yh[r] = yh[r] * inv * ssm_nw[r] * sigmoid_f(zh[r]);
#endif
        }
    }

    // Turbo v5: State-Only Chunkwise WY-Representation Gated DeltaNet Commit (ZERO q/z/y work! 2-sweep S update for commit_spec_verify_path!)
    static inline void deltanet_head_chunk_wy_state_only(
            int dk, int C, SsmElem * __restrict S,
            const float * const * k_ptrs, const float * const * v_ptrs,
            const float * beta_c, const float * g_c) {
        static constexpr int kMaxC = 32;
        static constexpr int kMaxDk = 128;
        float G[kMaxC], exp_G[kMaxC];
        float g_acc = 0.0f;
        for (int t = 0; t < C; ++t) {
            g_acc += g_c[t];
            G[t] = g_acc;
            exp_G[t] = std::exp(g_acc);
        }
        alignas(64) float U[kMaxC][kMaxDk];
        alignas(64) float s_r[kMaxDk];

        // Sweep 1 (READ-ONLY): load S[r] ONCE for all C tokens -> U[t][r] = dot(S[r], k_t)
        for (int r = 0; r < dk; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const __fp16 * srow = S + r * dk;
            if (r + 2 < dk) __builtin_prefetch(S + (r + 2) * dk, 0, 0);
            int t0 = 0;
            for (; t0 + 3 < C; t0 += 4) {
                const float * k0 = k_ptrs[t0 + 0], * k1 = k_ptrs[t0 + 1];
                const float * k2 = k_ptrs[t0 + 2], * k3 = k_ptrs[t0 + 3];
                float32x4_t a00 = vdupq_n_f32(0), a01 = vdupq_n_f32(0), a02 = vdupq_n_f32(0), a03 = vdupq_n_f32(0);
                float32x4_t a10 = vdupq_n_f32(0), a11 = vdupq_n_f32(0), a12 = vdupq_n_f32(0), a13 = vdupq_n_f32(0);
                float32x4_t a20 = vdupq_n_f32(0), a21 = vdupq_n_f32(0), a22 = vdupq_n_f32(0), a23 = vdupq_n_f32(0);
                float32x4_t a30 = vdupq_n_f32(0), a31 = vdupq_n_f32(0), a32 = vdupq_n_f32(0), a33 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 16) {
                    const float16x8_t h0 = vld1q_f16(srow + i);
                    const float16x8_t h1 = vld1q_f16(srow + i + 8);
                    const float32x4_t sv0 = vcvt_f32_f16(vget_low_f16(h0));
                    const float32x4_t sv1 = vcvt_f32_f16(vget_high_f16(h0));
                    const float32x4_t sv2 = vcvt_f32_f16(vget_low_f16(h1));
                    const float32x4_t sv3 = vcvt_f32_f16(vget_high_f16(h1));
                    a00 = vfmaq_f32(a00, sv0, vld1q_f32(k0 + i +  0)); a01 = vfmaq_f32(a01, sv1, vld1q_f32(k0 + i +  4));
                    a02 = vfmaq_f32(a02, sv2, vld1q_f32(k0 + i +  8)); a03 = vfmaq_f32(a03, sv3, vld1q_f32(k0 + i + 12));
                    a10 = vfmaq_f32(a10, sv0, vld1q_f32(k1 + i +  0)); a11 = vfmaq_f32(a11, sv1, vld1q_f32(k1 + i +  4));
                    a12 = vfmaq_f32(a12, sv2, vld1q_f32(k1 + i +  8)); a13 = vfmaq_f32(a13, sv3, vld1q_f32(k1 + i + 12));
                    a20 = vfmaq_f32(a20, sv0, vld1q_f32(k2 + i +  0)); a21 = vfmaq_f32(a21, sv1, vld1q_f32(k2 + i +  4));
                    a22 = vfmaq_f32(a22, sv2, vld1q_f32(k2 + i +  8)); a23 = vfmaq_f32(a23, sv3, vld1q_f32(k2 + i + 12));
                    a30 = vfmaq_f32(a30, sv0, vld1q_f32(k3 + i +  0)); a31 = vfmaq_f32(a31, sv1, vld1q_f32(k3 + i +  4));
                    a32 = vfmaq_f32(a32, sv2, vld1q_f32(k3 + i +  8)); a33 = vfmaq_f32(a33, sv3, vld1q_f32(k3 + i + 12));
                }
                U[t0 + 0][r] = vaddvq_f32(vaddq_f32(vaddq_f32(a00, a01), vaddq_f32(a02, a03)));
                U[t0 + 1][r] = vaddvq_f32(vaddq_f32(vaddq_f32(a10, a11), vaddq_f32(a12, a13)));
                U[t0 + 2][r] = vaddvq_f32(vaddq_f32(vaddq_f32(a20, a21), vaddq_f32(a22, a23)));
                U[t0 + 3][r] = vaddvq_f32(vaddq_f32(vaddq_f32(a30, a31), vaddq_f32(a32, a33)));
            }
            for (; t0 < C; ++t0) {
                const float * kt = k_ptrs[t0];
                float32x4_t ak0 = vdupq_n_f32(0), ak1 = vdupq_n_f32(0), ak2 = vdupq_n_f32(0), ak3 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 16) {
                    const float16x8_t h0 = vld1q_f16(srow + i);
                    const float16x8_t h1 = vld1q_f16(srow + i + 8);
                    ak0 = vfmaq_f32(ak0, vcvt_f32_f16(vget_low_f16(h0)),  vld1q_f32(kt + i +  0));
                    ak1 = vfmaq_f32(ak1, vcvt_f32_f16(vget_high_f16(h0)), vld1q_f32(kt + i +  4));
                    ak2 = vfmaq_f32(ak2, vcvt_f32_f16(vget_low_f16(h1)),  vld1q_f32(kt + i +  8));
                    ak3 = vfmaq_f32(ak3, vcvt_f32_f16(vget_high_f16(h1)), vld1q_f32(kt + i + 12));
                }
                U[t0][r] = vaddvq_f32(vaddq_f32(vaddq_f32(ak0, ak1), vaddq_f32(ak2, ak3)));
            }
            continue;
#else
            const float * srow = S + r * dk;
            std::memcpy(s_r, srow, static_cast<size_t>(dk) * sizeof(float));
#endif
            for (int t = 0; t < C; ++t) {
                const float * kt = k_ptrs[t];
#if defined(__aarch64__)
                float32x4_t ak0 = vdupq_n_f32(0), ak1 = vdupq_n_f32(0);
                float32x4_t ak2 = vdupq_n_f32(0), ak3 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 16) {
                    ak0 = vfmaq_f32(ak0, vld1q_f32(s_r + i +  0), vld1q_f32(kt + i +  0));
                    ak1 = vfmaq_f32(ak1, vld1q_f32(s_r + i +  4), vld1q_f32(kt + i +  4));
                    ak2 = vfmaq_f32(ak2, vld1q_f32(s_r + i +  8), vld1q_f32(kt + i +  8));
                    ak3 = vfmaq_f32(ak3, vld1q_f32(s_r + i + 12), vld1q_f32(kt + i + 12));
                }
                U[t][r] = vaddvq_f32(vaddq_f32(vaddq_f32(ak0, ak1), vaddq_f32(ak2, ak3)));
#elif defined(__AVX2__)
                __m256 ak0 = _mm256_setzero_ps(), ak1 = _mm256_setzero_ps();
                for (int i = 0; i < dk; i += 16) {
                    ak0 = _mm256_fmadd_ps(_mm256_load_ps(s_r + i + 0), _mm256_loadu_ps(kt + i + 0), ak0);
                    ak1 = _mm256_fmadd_ps(_mm256_load_ps(s_r + i + 8), _mm256_loadu_ps(kt + i + 8), ak1);
                }
                __m256 s256 = _mm256_add_ps(ak0, ak1);
                __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
                s128 = _mm_hadd_ps(s128, s128);
                s128 = _mm_hadd_ps(s128, s128);
                U[t][r] = _mm_cvtss_f32(s128);
#else
                float ak = 0.0f;
                for (int i = 0; i < dk; ++i) ak += s_r[i] * kt[i];
                U[t][r] = ak;
#endif
            }
        }

        // Tiny strictly-lower-triangular K Gram: K_gram[t][j] = dot(k_j, k_t) for j < t
        float K_gram[kMaxC][kMaxC];
        for (int t = 1; t < C; ++t) {
            const float * kt = k_ptrs[t];
            for (int j = 0; j < t; ++j) {
                const float * kj = k_ptrs[j];
                float dk_v = 0.0f;
#if defined(__aarch64__)
                float32x4_t vk0 = vdupq_n_f32(0), vk1 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 8) {
                    vk0 = vfmaq_f32(vk0, vld1q_f32(kj + i + 0), vld1q_f32(kt + i + 0));
                    vk1 = vfmaq_f32(vk1, vld1q_f32(kj + i + 4), vld1q_f32(kt + i + 4));
                }
                dk_v = vaddvq_f32(vaddq_f32(vk0, vk1));
#else
                for (int i = 0; i < dk; ++i) dk_v += kj[i] * kt[i];
#endif
                K_gram[t][j] = dk_v;
            }
        }

        // Lower-triangular forward substitution: U[t] = delta_t
        for (int t = 0; t < C; ++t) {
            const float bt = beta_c[t];
            const float eg = exp_G[t];
            const float * vt = v_ptrs[t];
            float * ut = U[t];
            for (int r = 0; r < dk; ++r) ut[r] = bt * (vt[r] - eg * ut[r]);
            for (int j = 0; j < t; ++j) {
                const float m = bt * std::exp(G[t] - G[j]) * K_gram[t][j];
                const float * uj = U[j];
#if defined(__aarch64__)
                const float32x4_t vm = vdupq_n_f32(m);
                for (int r = 0; r < dk; r += 4) {
                    vst1q_f32(ut + r, vfmsq_f32(vld1q_f32(ut + r), vm, vld1q_f32(uj + r)));
                }
#elif defined(__AVX2__)
                const __m256 vm = _mm256_set1_ps(m);
                for (int r = 0; r < dk; r += 8) {
                    _mm256_store_ps(ut + r, _mm256_fnmadd_ps(vm, _mm256_load_ps(uj + r), _mm256_load_ps(ut + r)));
                }
#else
                for (int r = 0; r < dk; ++r) ut[r] -= m * uj[r];
#endif
            }
        }

        // Sweep 2 (WRITE-BACK): S_end = exp(G[C-1])*S + sum_j [exp(G[C-1]-G[j]) * U[j]] * k_j^T
        for (int j = 0; j < C; ++j) {
            const float wd = std::exp(G[C - 1] - G[j]);
            float * uj = U[j];
            for (int r = 0; r < dk; ++r) uj[r] *= wd;
        }
        const float g_end = exp_G[C - 1];
        for (int r = 0; r < dk; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            __fp16 * srow = S + r * dk;
            if (r + 2 < dk) __builtin_prefetch(S + (r + 2) * dk, 1, 0);
            const float32x4_t vg = vdupq_n_f32(g_end);
            for (int i = 0; i < dk; i += 8) {
                const float16x8_t h = vld1q_f16(srow + i);
                float32x4_t v0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vg);
                float32x4_t v1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vg);
                for (int j = 0; j < C; ++j) {
                    const float32x4_t vw = vdupq_n_f32(U[j][r]);
                    const float * kj = k_ptrs[j] + i;
                    v0 = vfmaq_f32(v0, vw, vld1q_f32(kj));
                    v1 = vfmaq_f32(v1, vw, vld1q_f32(kj + 4));
                }
                vst1q_f16(srow + i, vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
            }
#elif defined(__aarch64__)
            float * srow = S + r * dk;
            const float32x4_t vg = vdupq_n_f32(g_end);
            for (int i = 0; i < dk; i += 8) {
                vst1q_f32(srow + i + 0, vmulq_f32(vld1q_f32(srow + i + 0), vg));
                vst1q_f32(srow + i + 4, vmulq_f32(vld1q_f32(srow + i + 4), vg));
            }
            for (int j = 0; j < C; ++j) {
                const float32x4_t vw = vdupq_n_f32(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    vst1q_f32(srow + i + 0, vfmaq_f32(vld1q_f32(srow + i + 0), vw, vld1q_f32(kj + i + 0)));
                    vst1q_f32(srow + i + 4, vfmaq_f32(vld1q_f32(srow + i + 4), vw, vld1q_f32(kj + i + 4)));
                }
            }
#elif defined(__AVX2__)
            float * srow = S + r * dk;
            const __m256 vg = _mm256_set1_ps(g_end);
            for (int i = 0; i < dk; i += 8) _mm256_storeu_ps(srow + i, _mm256_mul_ps(_mm256_loadu_ps(srow + i), vg));
            for (int j = 0; j < C; ++j) {
                const __m256 vw = _mm256_set1_ps(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    _mm256_storeu_ps(srow + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(kj + i), _mm256_loadu_ps(srow + i)));
                }
            }
#else
            float * srow = S + r * dk;
            for (int i = 0; i < dk; ++i) srow[i] *= g_end;
            for (int j = 0; j < C; ++j) {
                const float w = U[j][r];
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; ++i) srow[i] += w * kj[i];
            }
#endif
        }
    }

    // Fused Single-Pass Gated DeltaNet (Single-barrier wqkv_z+beta_alpha + NEON conv1d+silu + 1-store DeltaNet!)
    void run_deltanet_step(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        // Fused single-quantization + single-barrier wqkv_z + ssm_beta_alpha dispatch (supports F32 beta_alpha too!)
        if ((ly.wqkv_z->type == TensorType::Q4_0 || ly.wqkv_z->type == TensorType::Q8_0) &&
            (ly.ssm_beta_alpha->type == ly.wqkv_z->type || ly.ssm_beta_alpha->type == TensorType::F32)) {
            const int k_in = static_cast<int>(ly.wqkv_z->ne[0]);
            const int m1 = static_cast<int>(ly.wqkv_z->ne[1]);
            const int m2 = static_cast<int>(ly.ssm_beta_alpha->ne[1]);
            const size_t rs1 = ly.wqkv_z->row_bytes(), rs2 = ly.ssm_beta_alpha->row_bytes();
            const TensorType wt = ly.wqkv_z->type;
            const TensorType wt2 = ly.ssm_beta_alpha->type;
            quantize_input(x, k_in, wt);
            const PackedQ4Slot * ps1 = (wt == TensorType::Q4_0) ? find_packed_q4(ly.wqkv_z) : nullptr;
            const PackedQ4Slot * ps2 = (wt2 == TensorType::Q4_0) ? find_packed_q4(ly.ssm_beta_alpha) : nullptr;
            auto mv_dn = [&](const TensorInfo * t, TensorType tt, const PackedQ4Slot * ps, size_t rs, int r0, int r1, float * d) {
                if (ps) {
                    matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                    return;
                }
                if (tt == TensorType::F32) {
                    matvec_rows(TensorType::F32, t->data, rs, k_in, r0, r1, x, nullptr, nullptr, d);
                    return;
                }
                int r = r0;
                if (tt == TensorType::Q4_0) {
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = t->data + r * rs;
                        dot_q4_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                } else {
                    matvec_q8_0_pre(t->data, rs, k_in, r0, r1, x_pre32_.data(), d);
                }
            };
            pool_->parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
                if (r0 < m1) mv_dn(ly.wqkv_z, wt, ps1, rs1, r0, std::min(r1, m1), qkvz_buf_.data());
                if (r1 > m1) mv_dn(ly.ssm_beta_alpha, wt2, ps2, rs2, std::max(0, r0 - m1), r1 - m1, ba_buf_.data());
            });
        } else {
            matvec_parallel(*ly.wqkv_z, x, qkvz_buf_.data());
            matvec_parallel(*ly.ssm_beta_alpha, x, ba_buf_.data());
        }
        if (ly.lora_wqkv_z.enabled()) apply_dense_lora(ly.lora_wqkv_z, x, nullptr, cfg_.n_embd, qkvz_buf_.data(), static_cast<int>(ly.wqkv_z->ne[1]));
        if (ly.lora_ssm_z.enabled())  apply_dense_lora(ly.lora_ssm_z,  x, nullptr, cfg_.n_embd, qkvz_buf_.data() + c_dim, v_dim);

        float * cstate = ssm_conv_state_[l].data();
        const float * wconv = reinterpret_cast<const float *>(ly.ssm_conv1d->data);
        for (int ch = 0; ch < c_dim; ++ch) {
            const float cur_v = qkvz_buf_[ch];
            float * h = cstate + ch * (K - 1);
            float acc = wconv[ch * K + (K - 1)] * cur_v;
            for (int k = 0; k < K - 1; ++k) acc += wconv[ch * K + k] * h[k];
            for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
            h[K - 2] = cur_v;
            qkvz_buf_[ch] = acc;
        }
#if defined(__aarch64__)
        for (int ch = 0; ch < c_dim; ch += 4) {
            vst1q_f32(qkvz_buf_.data() + ch, neon_silu_f32x4(vld1q_f32(qkvz_buf_.data() + ch)));
        }
#else
        for (int ch = 0; ch < c_dim; ++ch) qkvz_buf_[ch] = silu_f(qkvz_buf_[ch]);
#endif

        float * q_base = qkvz_buf_.data();
        float * k_base = qkvz_buf_.data() + k_dim;
        float * v_base = qkvz_buf_.data() + 2 * k_dim;
        const float * z_base = qkvz_buf_.data() + c_dim;
        for (int h = 0; h < nk; ++h) {
            float * qh = q_base + h * dk;
            float * kh = k_base + h * dk;
            float sq = 0.0f, sk = 0.0f;
            for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
            const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
            const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
            for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
        }

        const float * ssm_a = reinterpret_cast<const float *>(ly.ssm_a->data);
        const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
        const float * ssm_nw = reinterpret_cast<const float *>(ly.ssm_norm->data);
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

        pool_->parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv % nk;
                deltanet_head_fused(
                    dk, ssm_state_[l].data() + static_cast<size_t>(hv) * dk * dk,
                    q_base + hk * dk, k_base + hk * dk, v_base + hv * dk, z_base + hv * dk,
                    ssm_nw, sigmoid_f(ba_buf_[hv]),
                    std::exp(ssm_a[hv] * softplus_f(ba_buf_[nv + hv] + ssm_dt[hv])),
                    scale, cfg_.rms_eps, ssm_y_all_.data() + hv * dk);
            }
        });

        matvec_parallel(*ly.ssm_out, ssm_y_all_.data(), out);
        if (ly.lora_ssm_out.enabled()) apply_dense_lora(ly.lora_ssm_out, ssm_y_all_.data(), nullptr, v_dim, out, cfg_.n_embd);
    }

    // Wave 8 Batched DeltaNet: Zero-Malloc ba_ + Fused Pair Projection + Zero-60MB-Copy Speculative Read-Only Mode!
    void run_deltanet_batch(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int qkvz_dim = c_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        float * qkvz_b = ba_.qkvz_b.data();
        float * ba_b   = ba_.ba_b.data();
        float * y_b    = ba_.y_b.data();

        const bool pdet = (opts_.profile_detail && spec_recording_);
        using PClk = std::chrono::steady_clock;
        auto tp0 = pdet ? PClk::now() : PClk::time_point{};
        matvec_batch_pair_fused(*ly.wqkv_z, *ly.ssm_beta_alpha, B, cur_b, H, qkvz_b, qkvz_dim, ba_b, 2 * nv);
        if (ly.lora_wqkv_z.enabled() || ly.lora_ssm_z.enabled()) {
            for (int t = 0; t < B; ++t) {
                const float * xt = cur_b + static_cast<size_t>(t) * H;
                float * qt = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                if (ly.lora_wqkv_z.enabled()) apply_dense_lora(ly.lora_wqkv_z, xt, nullptr, H, qt, qkvz_dim);
                if (ly.lora_ssm_z.enabled())  apply_dense_lora(ly.lora_ssm_z,  xt, nullptr, H, qt + c_dim, v_dim);
            }
        }
        auto tp1 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_dn_proj_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        if (spec_recording_) {
            spec_rec_conv_[l].resize(static_cast<size_t>(B) * c_dim);
            for (int t = 0; t < B; ++t) {
                std::memcpy(spec_rec_conv_[l].data() + static_cast<size_t>(t) * c_dim,
                            qkvz_b + static_cast<size_t>(t) * qkvz_dim, static_cast<size_t>(c_dim) * sizeof(float));
            }
            spec_rec_ba_[l].resize(static_cast<size_t>(B) * 2 * nv);
            std::memcpy(spec_rec_ba_[l].data(), ba_b, static_cast<size_t>(B) * 2 * nv * sizeof(float));
        }

        // Conv1d + NEON SiLU + L2-norm across B tokens (6-core parallelized across channels!)
        // In spec_recording_ mode, shift history in a local stack register so ssm_conv_state_[l] is untouched!
        float * cstate = ssm_conv_state_[l].data();
        const float * wconv = reinterpret_cast<const float *>(ly.ssm_conv1d->data);
        const bool ro_spec = spec_recording_;
        const bool ro_tree = spec_tree_mode_;
        const float * raw_conv = ro_spec ? spec_rec_conv_[l].data() : nullptr;
        const int H_conv = K - 1;
        auto do_conv = [&](int ch0, int ch1) {
            if (!ro_spec) {
                for (int t = 0; t < B; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    for (int ch = ch0; ch < ch1; ++ch) {
                        const float cur_v = qkv[ch];
                        float * h = cstate + ch * H_conv;
                        float acc = wconv[ch * K + H_conv] * cur_v;
                        for (int k = 0; k < H_conv; ++k) acc += wconv[ch * K + k] * h[k];
                        for (int k = 0; k < H_conv - 1; ++k) h[k] = h[k + 1];
                        h[H_conv - 1] = cur_v;
                        qkv[ch] = acc;
                    }
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            } else if (ro_tree) {
                // Wave 10: Read-only exact tree causal conv1d (0 extra RAM, uses spec_rec_conv_[l] + cstate!)
                for (int t = 0; t < B; ++t) {
                    const int dep = tree_depth_[t];
                    const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                    int anc_k[8];
                    int hist_k[8];
                    for (int k = 0; k < H_conv; ++k) {
                        const int back = H_conv - k;
                        if (back <= dep) {
                            anc_k[k] = ancs[dep - back];
                            hist_k[k] = -1;
                        } else {
                            anc_k[k] = -1;
                            hist_k[k] = H_conv - (back - dep);
                        }
                    }
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    const float * cur_raw = raw_conv + static_cast<size_t>(t) * c_dim;
                    for (int ch = ch0; ch < ch1; ++ch) {
                        const float * wc = wconv + ch * K;
                        float acc = wc[H_conv] * cur_raw[ch];
                        for (int k = 0; k < H_conv; ++k) {
                            const float pv = (anc_k[k] >= 0)
                                ? raw_conv[static_cast<size_t>(anc_k[k]) * c_dim + ch]
                                : cstate[ch * H_conv + hist_k[k]];
                            acc += wc[k] * pv;
                        }
                        qkv[ch] = acc;
                    }
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            } else {
                for (int ch = ch0; ch < ch1; ++ch) {
                    float h[8];
                    const float * src_h = cstate + ch * H_conv;
                    for (int k = 0; k < H_conv; ++k) h[k] = src_h[k];
                    const float * wc = wconv + ch * K;
                    for (int t = 0; t < B; ++t) {
                        float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                        const float cur_v = qkv[ch];
                        float acc = wc[H_conv] * cur_v;
                        for (int k = 0; k < H_conv; ++k) acc += wc[k] * h[k];
                        for (int k = 0; k < H_conv - 1; ++k) h[k] = h[k + 1];
                        h[H_conv - 1] = cur_v;
                        qkv[ch] = acc;
                    }
                }
                for (int t = 0; t < B; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            }
        };
        if (B >= 4) pool_->parallel_steal(c_dim, 256, [&](int a, int b) { do_conv(a, b); });
        else do_conv(0, c_dim);
        auto do_l2norm = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                for (int h = 0; h < nk; ++h) {
                    float * qh = qkv + h * dk;
                    float * kh = qkv + k_dim + h * dk;
                    float sq = 0.0f, sk = 0.0f;
                    for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                    const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
                    const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
                    for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
                }
            }
        };
        if (B >= 16) pool_->parallel_steal(B, 4, do_l2norm);
        else do_l2norm(0, B);
        if (ro_spec) {
            // Save ALREADY post-conv1d+SiLU+L2-norm (k, v) only -> zero conv1d/SiLU/L2-norm recompute on commit!
            const int kv_dim = k_dim + v_dim;
            spec_rec_kv_[l].resize(static_cast<size_t>(B) * kv_dim);
            for (int t = 0; t < B; ++t) {
                std::memcpy(spec_rec_kv_[l].data() + static_cast<size_t>(t) * kv_dim,
                            qkvz_b + static_cast<size_t>(t) * qkvz_dim + k_dim, static_cast<size_t>(kv_dim) * sizeof(float));
            }
        }

        const float * ssm_a = reinterpret_cast<const float *>(ly.ssm_a->data);
        const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
        const float * ssm_nw = reinterpret_cast<const float *>(ly.ssm_norm->data);
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

        // Parallelize across the 32 independent V-heads: each thread runs all B tokens while S stays HOT in L1D!
        // Wave 10: In spec_tree_mode_, use ref-counted per-head S-pool (reuses parent slot in-place on last child!).
        const int peak_slots = ro_tree ? tree_peak_slots_ : 1;
        pool_->parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv % nk;
                const size_t head_elems = static_cast<size_t>(dk) * dk;
                SsmElem * S_perm = ssm_state_[l].data() + static_cast<size_t>(hv) * head_elems;
                if (ro_tree) {
                    if (B >= 2 && B <= 32 && dk <= 128 && (dk & 15) == 0) {
                        const float * qp[32], * kp[32], * vp[32], * zp[32];
                        float * yp[32];
                        float beta_c[32], g_c[32];
                        for (int j = 0; j < B; ++j) {
                            const float * qkv = qkvz_b + static_cast<size_t>(j) * qkvz_dim;
                            const float * ba  = ba_b   + static_cast<size_t>(j) * 2 * nv;
                            qp[j] = qkv + hk * dk;
                            kp[j] = qkv + k_dim + hk * dk;
                            vp[j] = qkv + 2 * k_dim + hv * dk;
                            zp[j] = qkv + c_dim + hv * dk;
                            yp[j] = y_b + static_cast<size_t>(j) * v_dim + hv * dk;
                            beta_c[j] = sigmoid_f(ba[hv]);
                            g_c[j] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                        }
                        deltanet_head_tree_wy(dk, B, S_perm, qp, kp, vp, zp, beta_c, g_c,
                                              tree_parent_.data(), tree_anc_len_.data(), tree_anc_list_.data(),
                                              ssm_nw, scale, cfg_.rms_eps, yp);
                        continue;
                    }
                    SsmElem * pool_base = ba_.spec_s_tree_pool.data() + static_cast<size_t>(hv) * peak_slots * head_elems;
                    int free_st[64], n_free = peak_slots;
                    for (int s = 0; s < peak_slots; ++s) free_st[s] = peak_slots - 1 - s;
                    int node_slot[64];
                    int rem_ch[64];
                    for (int t = 0; t < B; ++t) {
                        node_slot[t] = -1;
                        rem_ch[t] = tree_child_cnt_[t];
                    }
                    for (int t = 0; t < B; ++t) {
                        const int p = tree_parent_[t];
                        int s = -1;
                        if (p < 0) {
                            s = free_st[--n_free];
                            std::memcpy(pool_base + static_cast<size_t>(s) * head_elems, S_perm, head_elems * sizeof(SsmElem));
                        } else if (rem_ch[p] == 1) {
                            s = node_slot[p];
                            node_slot[p] = -1;
                            rem_ch[p] = 0;
                        } else {
                            s = free_st[--n_free];
                            std::memcpy(pool_base + static_cast<size_t>(s) * head_elems,
                                        pool_base + static_cast<size_t>(node_slot[p]) * head_elems,
                                        head_elems * sizeof(SsmElem));
                            --rem_ch[p];
                        }
                        SsmElem * S = pool_base + static_cast<size_t>(s) * head_elems;
                        const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                        const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                        deltanet_head_fused(
                            dk, S,
                            qkv + hk * dk, qkv + k_dim + hk * dk, qkv + 2 * k_dim + hv * dk, qkv + c_dim + hv * dk,
                            ssm_nw, sigmoid_f(ba[hv]),
                            std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])),
                            scale, cfg_.rms_eps, y_b + static_cast<size_t>(t) * v_dim + hv * dk);
                        if (rem_ch[t] == 0) {
                            free_st[n_free++] = s;
                        } else {
                            node_slot[t] = s;
                        }
                    }
                    continue;
                }
                if (ro_spec && B >= 2 && B <= 32 && dk <= 128 && (dk & 15) == 0) {
                    // Read-only Chunkwise WY-DeltaNet directly on S_perm: ZERO 61 MB memcpy + ZERO S writes (12x less S traffic!)
                    const float * qp[32];
                    const float * kp[32];
                    const float * vp[32];
                    const float * zp[32];
                    float * yp[32];
                    float beta_c[32], g_c[32];
                    for (int j = 0; j < B; ++j) {
                        const float * qkv = qkvz_b + static_cast<size_t>(j) * qkvz_dim;
                        const float * ba  = ba_b   + static_cast<size_t>(j) * 2 * nv;
                        qp[j] = qkv + hk * dk;
                        kp[j] = qkv + k_dim + hk * dk;
                        vp[j] = qkv + 2 * k_dim + hv * dk;
                        zp[j] = qkv + c_dim + hv * dk;
                        yp[j] = y_b + static_cast<size_t>(j) * v_dim + hv * dk;
                        beta_c[j] = sigmoid_f(ba[hv]);
                        g_c[j] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                    }
                    deltanet_head_chunk_wy(dk, B, S_perm, qp, kp, vp, zp, beta_c, g_c,
                                           ssm_nw, scale, cfg_.rms_eps, yp, /*update_state=*/false);
                    continue;
                }
                SsmElem * S = S_perm;
                if (ro_spec) {
                    S = ba_.spec_s_tmp.data() + static_cast<size_t>(hv) * head_elems;
                    std::memcpy(S, S_perm, head_elems * sizeof(SsmElem));
                }
                if (B >= 4 && dk <= 128 && (dk & 15) == 0) {
                    // Wave 15 (P1-5): Exact Chunkwise WY-DeltaNet (C=32 -> 32x less S traffic!)
                    const float * qp[32];
                    const float * kp[32];
                    const float * vp[32];
                    const float * zp[32];
                    float * yp[32];
                    float beta_c[32], g_c[32];
                    for (int t0 = 0; t0 < B; t0 += 32) {
                        const int c = std::min(32, B - t0);
                        for (int j = 0; j < c; ++j) {
                            const int t = t0 + j;
                            const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                            const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                            qp[j] = qkv + hk * dk;
                            kp[j] = qkv + k_dim + hk * dk;
                            vp[j] = qkv + 2 * k_dim + hv * dk;
                            zp[j] = qkv + c_dim + hv * dk;
                            yp[j] = y_b + static_cast<size_t>(t) * v_dim + hv * dk;
                            beta_c[j] = sigmoid_f(ba[hv]);
                            g_c[j] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                        }
                        deltanet_head_chunk_wy(dk, c, S, qp, kp, vp, zp, beta_c, g_c,
                                               ssm_nw, scale, cfg_.rms_eps, yp);
                    }
                } else {
                    for (int t = 0; t < B; ++t) {
                        const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                        const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                        deltanet_head_fused(
                            dk, S,
                            qkv + hk * dk, qkv + k_dim + hk * dk, qkv + 2 * k_dim + hv * dk, qkv + c_dim + hv * dk,
                            ssm_nw, sigmoid_f(ba[hv]),
                            std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])),
                            scale, cfg_.rms_eps, y_b + static_cast<size_t>(t) * v_dim + hv * dk);
                    }
                }
            }
        });

        auto tp2 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_dn_state_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
        matvec_batch_parallel(*ly.ssm_out, B, y_b, v_dim, out_b, H);
        if (ly.lora_ssm_out.enabled()) {
            for (int t = 0; t < B; ++t) {
                apply_dense_lora(ly.lora_ssm_out, y_b + static_cast<size_t>(t) * v_dim, nullptr, v_dim,
                                 out_b + static_cast<size_t>(t) * H, H);
            }
        }
        if (pdet) prof_.b_dn_proj_ms += std::chrono::duration<double, std::milli>(PClk::now() - tp2).count();
    }

    // v1.3: Native Qwen4 40-Tensor QSA Sparse Indexer helpers (C=4 AvgPool -> RMSNorm -> Group-Start RoPE -> Q8_0!)
    void update_qsa_k_window(KvCacheQ8 & kv, const Qwen4Layer & ly, int kv_pos) const {
        const float * knw = ly.idx_k_norm_f32();
        if (!kv.sparse_idx || !knw || kv_pos < 3) return;
        constexpr int D = KvCacheQ8::kQsaDim; // 128
        constexpr int NB = KvCacheQ8::kQsaNb; // 4
        const int w = kv_pos >> 2;
        const int t0 = w << 2;
        float k_avg[D] = {};
        for (int dt = 0; dt < KvCacheQ8::kQsaComp; ++dt) {
            const BlockQ8_0 * row = kv.idx_raw_ptr(t0 + dt);
            for (int b = 0; b < NB; ++b) {
                const float d = fp16_to_fp32(row[b].d) * 0.25f;
                float * dst = k_avg + b * 32;
                for (int j = 0; j < 32; ++j) dst[j] += static_cast<float>(row[b].qs[j]) * d;
            }
        }
        rmsnorm_1d(k_avg, knw, k_avg, D, cfg_.rms_eps);
        // Group-start RoPE at position t0 = w * 4 (first cfg_.n_rot = 64 dims; uses 3D IMRoPE if multimodal!)
        const int half = cfg_.n_rot / 2;
        if (!kv_mrope_pos_.empty() && static_cast<size_t>(t0) < kv_mrope_pos_.size()) {
            float ct[64], st[64];
            compute_imrope_cs(kv_mrope_pos_[static_cast<size_t>(t0)], half, ct, st);
            for (int i = 0; i < half; ++i) {
                const float x0 = k_avg[i], x1 = k_avg[i + half];
                k_avg[i]        = x0 * ct[i] - x1 * st[i];
                k_avg[i + half] = x0 * st[i] + x1 * ct[i];
            }
        } else {
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(t0) * rope_inv_freq_[i];
                const float c = std::cos(ang), s = std::sin(ang);
                const float x0 = k_avg[i], x1 = k_avg[i + half];
                k_avg[i]        = x0 * c - x1 * s;
                k_avg[i + half] = x0 * s + x1 * c;
            }
        }
        quantize_q8_0(k_avg, kv.idx_k_ptr(w), D);
    }

    // Native Qwen4 QSA Block Selection (4 heads x 128 dim, ReLU+Sum across 4 heads, Max across 4 windows/block, Packed 32b Top-k!)
    bool select_qsa_blocks(const KvCacheQ8 & kv, const Qwen4Layer & ly,
                           const float * q_idx_raw_4h, int seq_len,
                           const float * c_tab, const float * s_tab,
                           std::vector<uint32_t> & packed, std::vector<int> & sel_blocks,
                           bool use_pool) const {
        const float * qnw = ly.idx_q_norm_f32();
        if (!kv.sparse_idx || !qnw || opts_.kv_sparse_k <= 0) return false;
        const int n_blocks = seq_len / KvCacheQ8::kQsaBlk;
        const int k_req_blks = std::max(1, (opts_.kv_sparse_k + KvCacheQ8::kQsaBlk - 1) / KvCacheQ8::kQsaBlk);
        const int min_blocks = KvCacheQ8::kQsaSink + KvCacheQ8::kQsaLocal + k_req_blks;
        if (n_blocks <= min_blocks) return false;

        constexpr int D = KvCacheQ8::kQsaDim; // 128
        constexpr int NB = KvCacheQ8::kQsaNb; // 4
        constexpr int n_cw = KvCacheQ8::kQsaBlk / KvCacheQ8::kQsaComp; // 4 windows per 16-tok block
        const int half = cfg_.n_rot / 2;
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));

        alignas(64) BlockQ8_0 qq[4][NB];
        float dq[4][NB];
        float q_tmp[D];
        for (int h = 0; h < 4; ++h) {
            rmsnorm_1d(q_idx_raw_4h + h * D, qnw, q_tmp, D, cfg_.rms_eps);
            for (int i = 0; i < half; ++i) {
                const float x0 = q_tmp[i], x1 = q_tmp[i + half];
                q_tmp[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                q_tmp[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
            }
            quantize_q8_0(q_tmp, qq[h], D);
            for (int b = 0; b < NB; ++b) dq[h][b] = fp16_to_fp32(qq[h][b].d) * q_scale;
        }

        const int mid_start = KvCacheQ8::kQsaSink;
        const int mid_end = n_blocks - KvCacheQ8::kQsaLocal;
        const int n_mid = mid_end - mid_start;
        const int k_keep = std::min(k_req_blks, n_mid);
        packed.resize(static_cast<size_t>(n_mid));

        auto score_range = [&](int i0, int i1) {
            for (int idx = i0; idx < i1; ++idx) {
                const int blk = mid_start + idx;
                const int w_base = blk * n_cw;
                float best = -65000.0f;
                for (int cw = 0; cw < n_cw; ++cw) {
                    float s0, s1, s2, s3;
                    dot_q8_0_q8_0_nb_4q(NB, kv.idx_k_ptr(w_base + cw),
                                        qq[0], qq[1], qq[2], qq[3],
                                        dq[0], dq[1], dq[2], dq[3],
                                        s0, s1, s2, s3);
                    const float ws = (s0 > 0.0f ? s0 : 0.0f) + (s1 > 0.0f ? s1 : 0.0f) +
                                     (s2 > 0.0f ? s2 : 0.0f) + (s3 > 0.0f ? s3 : 0.0f);
                    if (ws > best) best = ws;
                }
                packed[idx] = pack_msa2_score_id(best, static_cast<uint16_t>(blk));
            }
        };
        if (use_pool && n_mid >= 128) pool_->parallel_steal(n_mid, 32, score_range);
        else score_range(0, n_mid);

        std::nth_element(packed.begin(), packed.begin() + k_keep, packed.end(), std::greater<uint32_t>());
        sel_blocks.clear();
        sel_blocks.reserve(static_cast<size_t>(KvCacheQ8::kQsaSink + k_keep + KvCacheQ8::kQsaLocal));
        for (int b = 0; b < KvCacheQ8::kQsaSink; ++b) sel_blocks.push_back(b);
        const std::ptrdiff_t top_start = static_cast<std::ptrdiff_t>(sel_blocks.size());
        for (int i = 0; i < k_keep; ++i) sel_blocks.push_back(static_cast<int>(packed[i] & 0xFFFFu));
        std::sort(sel_blocks.begin() + top_start, sel_blocks.end());
        for (int b = mid_end; b < n_blocks; ++b) sel_blocks.push_back(b);
        return true;
    }

    void copy_paged_kv_slot(int kvi, int dst_slot, int src_slot) {
        kv_paged_.ensure_slot(kvi, dst_slot);
        const int src_pg = src_slot >> PagedKvStore::kPageShift;
        const int dst_pg = dst_slot >> PagedKvStore::kPageShift;
        const bool src_q4 = kv_paged_.is_page_q4(kvi, src_pg);
        const bool dst_q4 = kv_paged_.is_page_q4(kvi, dst_pg);
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const size_t n_blk = kv_paged_.blocks_per_head();
        if (src_q4 == dst_q4) {
            if (src_q4) {
                for (int hk = 0; hk < nkv; ++hk) {
                    std::memcpy(kv_paged_.k_ptr_q4(kvi, dst_slot, hk), kv_paged_.k_ptr_q4(kvi, src_slot, hk), n_blk * sizeof(BlockQ4_0));
                    std::memcpy(kv_paged_.v_ptr_q4(kvi, dst_slot, hk), kv_paged_.v_ptr_q4(kvi, src_slot, hk), n_blk * sizeof(BlockQ4_0));
                }
            } else {
                for (int hk = 0; hk < nkv; ++hk) {
                    std::memcpy(kv_paged_.k_ptr(kvi, dst_slot, hk), kv_paged_.k_ptr(kvi, src_slot, hk), n_blk * sizeof(BlockQ8_0));
                    std::memcpy(kv_paged_.v_ptr(kvi, dst_slot, hk), kv_paged_.v_ptr(kvi, src_slot, hk), n_blk * sizeof(BlockQ8_0));
                }
            }
        } else {
            std::vector<float> kf(static_cast<size_t>(dh)), vf(static_cast<size_t>(dh));
            auto deq_q8 = [&](const BlockQ8_0 * b, float * out_f) {
                for (size_t i = 0; i < n_blk; ++i) {
                    const float d = fp16_to_fp32(b[i].d);
                    for (int j = 0; j < 32; ++j) out_f[i * 32 + j] = static_cast<float>(b[i].qs[j]) * d;
                }
            };
            auto deq_q4 = [&](const BlockQ4_0 * b, float * out_f) {
                for (size_t i = 0; i < n_blk; ++i) {
                    const float d = fp16_to_fp32(b[i].d);
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t q = b[i].qs[j];
                        out_f[i * 32 + j]      = (static_cast<int>(q & 0x0Fu) - 8) * d;
                        out_f[i * 32 + j + 16] = (static_cast<int>(q >> 4) - 8) * d;
                    }
                }
            };
            for (int hk = 0; hk < nkv; ++hk) {
                if (src_q4) {
                    deq_q4(kv_paged_.k_ptr_q4(kvi, src_slot, hk), kf.data());
                    deq_q4(kv_paged_.v_ptr_q4(kvi, src_slot, hk), vf.data());
                } else {
                    deq_q8(kv_paged_.k_ptr(kvi, src_slot, hk), kf.data());
                    deq_q8(kv_paged_.v_ptr(kvi, src_slot, hk), vf.data());
                }
                kv_paged_.write_kv(kvi, dst_slot, hk, kf.data(), vf.data());
            }
        }
    }

    // Opt-in SSD/UFS paged attention path for run_full_attn_step (active ONLY when --kv-spill-dir is passed!)
    void run_full_attn_step_paged(int kv_idx, const float * qnw, const float * c_tab, const float * s_tab,
                                  int seq_len, bool use_qsa_sparse, bool use_binkv_sparse = false) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int half = cfg_.n_rot / 2;
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;
        const auto & kv = kv_caches_[kv_idx];

        if ((gqa & 3) == 0 && dh <= 256) {
            const int n_groups = nh / 4;
            pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                alignas(64) float acc[4][256];
                static thread_local std::vector<int> tl_sel;
                for (int gr = g0; gr < g1; ++gr) {
                    const int hbase = gr * 4;
                    const int hk = hbase / gqa;
                    const float * gh[4];
                    static thread_local BinKvQueryQ8 q_bk[4];
                    const int bnw = kv.binkv.n_words;
                    for (int q = 0; q < 4; ++q) {
                        float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                        gh[q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                            qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                        }
                        if (use_binkv_sparse) {
                            binkv_encode_query_q8(qh, dh, q_bk[q], opts_.kv_binkv_q4);
                        }
                        quantize_q8_0(qh, qq[q], dh);
                        for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                        std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                    }
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    auto attend_t = [&](int t) {
                        const int pg = t >> PagedKvStore::kPageShift;
                        float sc[4];
                        const bool is_q4 = kv_paged_.is_page_q4(kv_idx, pg);
                        if (!is_q4) {
                            dot_q8_0_q8_0_nb_4q(nb_d, kv_paged_.k_ptr(kv_idx, t, hk), qq[0], qq[1], qq[2], qq[3],
                                                dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        } else {
                            const BlockQ4_0 * kp4 = kv_paged_.k_ptr_q4(kv_idx, t, hk);
                            for (int q = 0; q < 4; ++q) sc[q] = dot_q4_0_q8_0_1r(dh, kp4, qq[q]) * scale;
                        }
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (!is_q4) accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_paged_.v_ptr(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                        else        accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_paged_.v_ptr_q4(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                    };
                    if (use_binkv_sparse &&
                        binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                       q_bk, 4, dh, bnw, seq_len, opts_.kv_sparse_k, tl_sel)) {
                        for (int t : tl_sel) attend_t(t);
                    } else if (use_qsa_sparse) {
                        const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                        for (int blk : qsa_sel_blocks_) {
                            const int t0 = blk * KvCacheQ8::kQsaBlk;
                            for (int dt = 0; dt < KvCacheQ8::kQsaBlk; ++dt) attend_t(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) attend_t(t);
                    } else {
                        for (int t = 0; t < seq_len; ++t) attend_t(t);
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        float * oh = attn_out_.data() + (hbase + q) * dh;
#if defined(__aarch64__)
                        const float32x4_t vi = vdupq_n_f32(inv_e);
                        for (int i = 0; i < dh; i += 4) {
                            vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                        }
#else
                        for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                    }
                }
            });
        } else {
            pool_->parallel_steal(nh, 2, [&](int h0, int h1) {
                std::vector<float> acc(dh);
                std::vector<BlockQ8_0> qq(static_cast<size_t>(nb_d));
                for (int h = h0; h < h1; ++h) {
                    float * qh = attn_q_full_.data() + h * (2 * dh);
                    const float * gh = qh + dh;
                    rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                        qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                    }
                    quantize_q8_0(qh, qq.data(), dh);
                    const int hk = h / gqa;
                    float m = -1e30f, se = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    auto attend_t1 = [&](int t) {
                        const int pg = t >> PagedKvStore::kPageShift;
                        const bool is_q4 = kv_paged_.is_page_q4(kv_idx, pg);
                        const float sc = is_q4
                            ? (dot_q4_0_q8_0_1r(dh, kv_paged_.k_ptr_q4(kv_idx, t, hk), qq.data()) * scale)
                            : (dot_q8_0_f32_1r(dh, kv_paged_.k_ptr(kv_idx, t, hk), qh) * scale);
                        float w = 0.0f;
                        if (sc > m) {
                            const float rs = fast_exp_neg(m - sc);
                            se = se * rs + 1.0f;
                            for (int i = 0; i < dh; ++i) acc[i] *= rs;
                            m = sc; w = 1.0f;
                        } else if (sc > m - 14.0f) {
                            w = fast_exp_neg(sc - m);
                            se += w;
                        }
                        if (w > 0.0f) {
                            if (is_q4) accum_q4_0_v(acc.data(), kv_paged_.v_ptr_q4(kv_idx, t, hk), dh, w);
                            else       accum_q8_0_v(acc.data(), kv_paged_.v_ptr(kv_idx, t, hk),    dh, w);
                        }
                    };
                    if (use_binkv_sparse) {
                        static thread_local std::vector<int> tl_sel1;
                        static thread_local BinKvQueryQ8 qb1;
                        binkv_encode_query_q8(qh, dh, qb1, opts_.kv_binkv_q4);
                        if (binkv_select_topk_tokens(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk), qb1,
                                                     kv.binkv.n_words, seq_len, opts_.kv_sparse_k, tl_sel1)) {
                            for (int t : tl_sel1) attend_t1(t);
                        } else {
                            for (int t = 0; t < seq_len; ++t) attend_t1(t);
                        }
                    } else if (use_qsa_sparse) {
                        const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                        for (int blk : qsa_sel_blocks_) {
                            const int t0 = blk * KvCacheQ8::kQsaBlk;
                            for (int dt = 0; dt < KvCacheQ8::kQsaBlk; ++dt) attend_t1(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) attend_t1(t);
                    } else {
                        for (int t = 0; t < seq_len; ++t) attend_t1(t);
                    }
                    const float inv_e = 1.0f / std::max(se, 1e-12f);
                    float * oh = attn_out_.data() + h * dh;
                    for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
                }
            });
        }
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
    void mflash_for_each_token_slice(int kv_idx, const int * toks, int n_toks, int max_blks, Fn && fn) {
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
                kv_mflash_.prefetch_blocks(kv_idx, mflash_req_blks_.data(),
                                           static_cast<int>(mflash_req_blks_.size()), pool_);
            }
            fn(i, j);
            i = j;
        }
    }

    // TARKH-MFlashKV-Edge single-token decode path (0-ULP bit-exact with Full-RAM K8V4/Q8_0 + BinKV-Q4!).
    // Stage 1: Q-norm + RoPE + BinKV selection -> Stage 2: 1 batched parallel pread() -> Stage 3: zero-branch attend!
    void run_full_attn_step_mflash(int kv_idx, const float * qnw, const float * c_tab, const float * s_tab,
                                   int seq_len, bool use_qsa_sparse, bool use_binkv_sparse) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int half = cfg_.n_rot / 2;
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;
        const auto & kv = kv_caches_[kv_idx];
        const bool v_q4 = kv_mflash_.k8v4();
        const int max_hot_blks = kv_mflash_.hot_blocks();

        auto finalize_4q = [&](int hbase, const float acc[4][256], const float se[4], const float * const gh[4]) {
            for (int q = 0; q < 4; ++q) {
                const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                float * oh = attn_out_.data() + (hbase + q) * dh;
#if defined(__aarch64__)
                const float32x4_t vi = vdupq_n_f32(inv_e);
                for (int i = 0; i < dh; i += 4) {
                    vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                }
#else
                for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
            }
        };

        if ((gqa & 3) == 0 && dh <= 256) {
            const int n_groups = nh / 4;
            struct GroupQ {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                const float * gh[4];
            };

            if (use_binkv_sparse) {
                std::vector<GroupQ> gqs(static_cast<size_t>(n_groups));
                std::vector<BinKvQueryQ8> q_bk_all(static_cast<size_t>(nh));
                if (static_cast<int>(mflash_step_sel_.size()) < nkv) mflash_step_sel_.resize(static_cast<size_t>(nkv));
                mflash_step_sel_ok_.assign(static_cast<size_t>(nkv), 0u);
                const int bnw = kv.binkv.n_words;

                // Stage 1a: parallel Q-norm + RoPE + BinKV query encode across all Q groups
                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        auto & gq = gqs[static_cast<size_t>(gr)];
                        for (int q = 0; q < 4; ++q) {
                            float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                            gq.gh[q] = qh + dh;
                            rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                            for (int i = 0; i < half; ++i) {
                                const float x0 = qh[i], x1 = qh[i + half];
                                qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                                qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                            }
                            binkv_encode_query_q8(qh, dh, q_bk_all[static_cast<size_t>(hbase + q)], opts_.kv_binkv_q4);
                            quantize_q8_0(qh, gq.qq[q], dh);
                            for (int b = 0; b < nb_d; ++b) gq.dq[q][b] = fp16_to_fp32(gq.qq[q][b].d) * scale;
                        }
                    }
                });

                // Stage 1b (Tarkh v2.1 L1): Deduplicated BinKV scan ONCE per KV head hk across all gqa Q heads
                // (cuts 128K B=1 BinKV scan traffic in half: 189 MB -> 94 MB!)
                if (pool_ && pool_->n_threads() > 1 && nkv < pool_->n_threads()) {
                    for (int hk = 0; hk < nkv; ++hk) {
                        const BinKvQueryQ8 * q_hk = q_bk_all.data() + static_cast<size_t>(hk * gqa);
                        const bool ok_sel = mflash_blk_select_
                            ? binkv_select_topk_blocks16_group_parallel(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                        q_hk, gqa, dh, bnw, seq_len, opts_.kv_sparse_k,
                                                                        mflash_step_sel_[static_cast<size_t>(hk)], pool_)
                            : binkv_select_topk_tokens_group_parallel(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                      q_hk, gqa, dh, bnw, seq_len, opts_.kv_sparse_k,
                                                                      mflash_step_sel_[static_cast<size_t>(hk)], pool_);
                        if (ok_sel) mflash_step_sel_ok_[static_cast<size_t>(hk)] = 1u;
                    }
                } else {
                    pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
                        for (int hk = hk0; hk < hk1; ++hk) {
                            const BinKvQueryQ8 * q_hk = q_bk_all.data() + static_cast<size_t>(hk * gqa);
                            const bool ok_sel = mflash_blk_select_
                                ? binkv_select_topk_blocks16_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                   q_hk, gqa, dh, bnw, seq_len, opts_.kv_sparse_k,
                                                                   mflash_step_sel_[static_cast<size_t>(hk)])
                                : binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                 q_hk, gqa, dh, bnw, seq_len, opts_.kv_sparse_k,
                                                                 mflash_step_sel_[static_cast<size_t>(hk)]);
                            if (ok_sel) mflash_step_sel_ok_[static_cast<size_t>(hk)] = 1u;
                        }
                    });
                }

                // Stage 2: union all unique blocks across all KV heads
                bool all_ok = true;
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                for (int hk = 0; hk < nkv; ++hk) {
                    if (!mflash_step_sel_ok_[static_cast<size_t>(hk)]) { all_ok = false; break; }
                    const auto & sel = mflash_step_sel_[static_cast<size_t>(hk)];
                    mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
                }

                if (all_ok && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                    // Fast path: 1 batched parallel pread() -> zero-branch parallel attention!
                    kv_mflash_.prefetch_blocks(kv_idx, mflash_req_blks_.data(),
                                               static_cast<int>(mflash_req_blks_.size()), pool_);
                    pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                        alignas(64) float acc[4][256];
                        for (int gr = g0; gr < g1; ++gr) {
                            const int hbase = gr * 4;
                            const int hk = hbase / gqa;
                            const auto & gq = gqs[static_cast<size_t>(gr)];
                            for (int q = 0; q < 4; ++q) std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                            float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                            float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            for (int t : mflash_step_sel_[static_cast<size_t>(hk)]) {
                                float sc[4];
                                dot_q8_0_q8_0_nb_4q(nb_d, kv_mflash_.k_ptr_resident(kv_idx, t, hk),
                                                    gq.qq[0], gq.qq[1], gq.qq[2], gq.qq[3],
                                                    gq.dq[0], gq.dq[1], gq.dq[2], gq.dq[3],
                                                    sc[0], sc[1], sc[2], sc[3]);
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    if (sc[q] > m[q]) {
                                        const float rs = fast_exp_neg(m[q] - sc[q]);
                                        se[q] = se[q] * rs + 1.0f;
                                        for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                        m[q] = sc[q];
                                        w[q] = 1.0f;
                                    } else if (sc[q] > m[q] - 14.0f) {
                                        w[q] = fast_exp_neg(sc[q] - m[q]);
                                        se[q] += w[q];
                                    } else {
                                        w[q] = 0.0f;
                                    }
                                }
                                if (v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v4_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                                else      accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v8_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                            }
                            finalize_4q(hbase, acc, se, gq.gh);
                        }
                    });
                } else {
                    // Greedy parallel group-packing: pack as many consecutive groups as fit in max_hot_blks
                    // (e.g. hk=0 {gr=0,1} then hk=1 {gr=2,3} at 128K with 512 hot_blocks!), falling back to
                    // single-group slice streaming only if a single group alone exceeds max_hot_blks.
                    std::vector<int> probe_blks;
                    for (int gr_beg = 0; gr_beg < n_groups; ) {
                        const int hk_beg = (gr_beg * 4) / gqa;
                        if (mflash_step_sel_ok_[static_cast<size_t>(hk_beg)]) {
                            const uint32_t ep_g = mflash_next_seen_epoch();
                            mflash_req_blks_.clear();
                            const auto & sel0 = mflash_step_sel_[static_cast<size_t>(hk_beg)];
                            mflash_add_tok_blocks(sel0.data(), static_cast<int>(sel0.size()), ep_g, mflash_req_blks_);
                            if (static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                                int gr_end = gr_beg + 1;
                                const int cap = static_cast<int>(mflash_blk_seen_.size());
                                while (gr_end < n_groups && mflash_step_sel_ok_[static_cast<size_t>((gr_end * 4) / gqa)]) {
                                    const int hk_end = (gr_end * 4) / gqa;
                                    if (hk_end == ((gr_end - 1) * 4) / gqa) {
                                        ++gr_end;
                                        continue;
                                    }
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
                                kv_mflash_.prefetch_blocks(kv_idx, mflash_req_blks_.data(),
                                                           static_cast<int>(mflash_req_blks_.size()), pool_);
                                pool_->parallel_steal(gr_end - gr_beg, 1, [&](int o0, int o1) {
                                    alignas(64) float acc[4][256];
                                    for (int o = o0; o < o1; ++o) {
                                        const int gr = gr_beg + o;
                                        const int hbase = gr * 4;
                                        const int hk = hbase / gqa;
                                        const auto & gq = gqs[static_cast<size_t>(gr)];
                                        for (int q = 0; q < 4; ++q) std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                        for (int t : mflash_step_sel_[static_cast<size_t>(hk)]) {
                                            float sc[4];
                                            dot_q8_0_q8_0_nb_4q(nb_d, kv_mflash_.k_ptr_resident(kv_idx, t, hk),
                                                                gq.qq[0], gq.qq[1], gq.qq[2], gq.qq[3],
                                                                gq.dq[0], gq.dq[1], gq.dq[2], gq.dq[3],
                                                                sc[0], sc[1], sc[2], sc[3]);
                                            float w[4];
                                            for (int q = 0; q < 4; ++q) {
                                                if (sc[q] > m[q]) {
                                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                                    se[q] = se[q] * rs + 1.0f;
                                                    for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                                    m[q] = sc[q];
                                                    w[q] = 1.0f;
                                                } else if (sc[q] > m[q] - 14.0f) {
                                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                                    se[q] += w[q];
                                                } else {
                                                    w[q] = 0.0f;
                                                }
                                            }
                                            if (v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v4_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                                            else      accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v8_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                                        }
                                        finalize_4q(hbase, acc, se, gq.gh);
                                    }
                                });
                                gr_beg = gr_end;
                                continue;
                            }
                        }
                        // Single-group overflow / dense fallback: exact ascending slice prefetch (0-ULP bit-exact!)
                        const int gr = gr_beg;
                        const int hbase = gr * 4;
                        const int hk = hbase / gqa;
                        const auto & gq = gqs[static_cast<size_t>(gr)];
                        alignas(64) float acc[4][256];
                        for (int q = 0; q < 4; ++q) std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        auto attend_t = [&](int t) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, kv_mflash_.k_ptr_resident(kv_idx, t, hk),
                                                gq.qq[0], gq.qq[1], gq.qq[2], gq.qq[3],
                                                gq.dq[0], gq.dq[1], gq.dq[2], gq.dq[3],
                                                sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v4_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                            else      accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v8_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                        };
                        if (mflash_step_sel_ok_[static_cast<size_t>(hk)]) {
                            const auto & sel = mflash_step_sel_[static_cast<size_t>(hk)];
                            mflash_for_each_token_slice(kv_idx, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_t(sel[static_cast<size_t>(i)]); });
                        } else {
                            const int n_blks_seq = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                            for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                                const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                                kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                                const int t0 = b0 << MFlashKvStore::kBlockShift;
                                const int t1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                                for (int t = t0; t < t1; ++t) attend_t(t);
                            }
                        }
                        finalize_4q(hbase, acc, se, gq.gh);
                        ++gr_beg;
                    }
                }
            } else if (use_qsa_sparse) {
                const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                for (int blk : qsa_sel_blocks_) {
                    const int t0 = blk * KvCacheQ8::kQsaBlk;
                    mflash_add_block_range(t0 >> MFlashKvStore::kBlockShift,
                                           ((t0 + KvCacheQ8::kQsaBlk - 1) >> MFlashKvStore::kBlockShift) + 1,
                                           ep, mflash_req_blks_);
                }
                if (tail_start < seq_len) {
                    mflash_add_block_range(tail_start >> MFlashKvStore::kBlockShift,
                                           ((seq_len - 1) >> MFlashKvStore::kBlockShift) + 1,
                                           ep, mflash_req_blks_);
                }
                std::vector<GroupQ> gqs(static_cast<size_t>(n_groups));
                for (int gr = 0; gr < n_groups; ++gr) {
                    const int hbase = gr * 4;
                    auto & gq = gqs[static_cast<size_t>(gr)];
                    for (int q = 0; q < 4; ++q) {
                        float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                        gq.gh[q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                            qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                        }
                        quantize_q8_0(qh, gq.qq[q], dh);
                        for (int b = 0; b < nb_d; ++b) gq.dq[q][b] = fp16_to_fp32(gq.qq[q][b].d) * scale;
                    }
                }
                std::vector<int> qsa_toks;
                qsa_toks.reserve(qsa_sel_blocks_.size() * KvCacheQ8::kQsaBlk + static_cast<size_t>(seq_len - tail_start));
                for (int blk : qsa_sel_blocks_) {
                    const int t0 = blk * KvCacheQ8::kQsaBlk;
                    for (int dt = 0; dt < KvCacheQ8::kQsaBlk; ++dt) qsa_toks.push_back(t0 + dt);
                }
                for (int t = tail_start; t < seq_len; ++t) qsa_toks.push_back(t);

                struct GroupAcc {
                    alignas(64) float acc[4][256];
                    float m[4];
                    float se[4];
                };
                std::vector<GroupAcc> gacc(static_cast<size_t>(n_groups));
                for (int gr = 0; gr < n_groups; ++gr) {
                    for (int q = 0; q < 4; ++q) {
                        std::memset(gacc[static_cast<size_t>(gr)].acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        gacc[static_cast<size_t>(gr)].m[q]  = -1e30f;
                        gacc[static_cast<size_t>(gr)].se[q] = 0.0f;
                    }
                }
                mflash_for_each_token_slice(kv_idx, qsa_toks.data(), static_cast<int>(qsa_toks.size()), max_hot_blks,
                    [&](int i0, int i1) {
                        pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                            for (int gr = g0; gr < g1; ++gr) {
                                const int hk = (gr * 4) / gqa;
                                const auto & gq = gqs[static_cast<size_t>(gr)];
                                auto & ga = gacc[static_cast<size_t>(gr)];
                                for (int i = i0; i < i1; ++i) {
                                    const int t = qsa_toks[static_cast<size_t>(i)];
                                    float sc[4];
                                    dot_q8_0_q8_0_nb_4q(nb_d, kv_mflash_.k_ptr_resident(kv_idx, t, hk),
                                                        gq.qq[0], gq.qq[1], gq.qq[2], gq.qq[3],
                                                        gq.dq[0], gq.dq[1], gq.dq[2], gq.dq[3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                    float w[4];
                                    for (int q = 0; q < 4; ++q) {
                                        if (sc[q] > ga.m[q]) {
                                            const float rs = fast_exp_neg(ga.m[q] - sc[q]);
                                            ga.se[q] = ga.se[q] * rs + 1.0f;
                                            for (int d = 0; d < dh; ++d) ga.acc[q][d] *= rs;
                                            ga.m[q] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > ga.m[q] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - ga.m[q]);
                                            ga.se[q] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (v_q4) accum_q4_0_v_4q(nb_d, ga.acc[0], ga.acc[1], ga.acc[2], ga.acc[3], kv_mflash_.v4_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                                    else      accum_q8_0_v_4q(nb_d, ga.acc[0], ga.acc[1], ga.acc[2], ga.acc[3], kv_mflash_.v8_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                                }
                            }
                        });
                    });
                for (int gr = 0; gr < n_groups; ++gr) {
                    finalize_4q(gr * 4, gacc[static_cast<size_t>(gr)].acc, gacc[static_cast<size_t>(gr)].se, gqs[static_cast<size_t>(gr)].gh);
                }
            } else if (seq_len >= 128 && n_groups < pool_->n_threads() && n_groups <= 8) {
                // Exact 2-split Flash-Decoding (0-ULP bit-exact with Full-RAM lines 8746-8836!)
                alignas(64) BlockQ8_0 all_qq[8][4][8];
                float all_dq[8][4][8];
                const float * all_gh[8][4];
                for (int gr = 0; gr < n_groups; ++gr) {
                    const int hbase = gr * 4;
                    for (int q = 0; q < 4; ++q) {
                        float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                        all_gh[gr][q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                            qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                        }
                        quantize_q8_0(qh, all_qq[gr][q], dh);
                        for (int b = 0; b < nb_d; ++b) all_dq[gr][q][b] = fp16_to_fp32(all_qq[gr][q][b].d) * scale;
                    }
                }
                const int n_splits = 2;
                const int mid_t = seq_len / 2;
                const int n_blks_seq = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                struct PartialAttn {
                    alignas(64) float acc[4][256];
                    float m[4];
                    float se[4];
                };
                std::vector<PartialAttn> parts(static_cast<size_t>(n_groups * n_splits));
                for (auto & pt : parts) {
                    for (int q = 0; q < 4; ++q) {
                        std::memset(pt.acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        pt.m[q]  = -1e30f;
                        pt.se[q] = 0.0f;
                    }
                }
                auto update_pt = [&](PartialAttn & pt, int gr, int hk, int s_beg, int s_end) {
                    for (int t = s_beg; t < s_end; ++t) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d, kv_mflash_.k_ptr_resident(kv_idx, t, hk),
                                            all_qq[gr][0], all_qq[gr][1], all_qq[gr][2], all_qq[gr][3],
                                            all_dq[gr][0], all_dq[gr][1], all_dq[gr][2], all_dq[gr][3],
                                            sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > pt.m[q]) {
                                const float rs = fast_exp_neg(pt.m[q] - sc[q]);
                                pt.se[q] = pt.se[q] * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) pt.acc[q][i] *= rs;
                                pt.m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > pt.m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - pt.m[q]);
                                pt.se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (v_q4) accum_q4_0_v_4q(nb_d, pt.acc[0], pt.acc[1], pt.acc[2], pt.acc[3], kv_mflash_.v4_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                        else      accum_q8_0_v_4q(nb_d, pt.acc[0], pt.acc[1], pt.acc[2], pt.acc[3], kv_mflash_.v8_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                    }
                };
                if (n_blks_seq <= max_hot_blks) {
                    kv_mflash_.prefetch_block_range(kv_idx, 0, n_blks_seq, pool_);
                    pool_->parallel_steal(n_groups * n_splits, 1, [&](int t0, int t1) {
                        for (int tid = t0; tid < t1; ++tid) {
                            const int gr = tid / n_splits;
                            const int sp = tid % n_splits;
                            const int s_beg = (sp == 0) ? 0 : mid_t;
                            const int s_end = (sp == 0) ? mid_t : seq_len;
                            update_pt(parts[static_cast<size_t>(tid)], gr, (gr * 4) / gqa, s_beg, s_end);
                        }
                    });
                } else {
                    auto run_tiled_split = [&](int sp, int rb, int re) {
                        for (int s0 = rb; s0 < re; ) {
                            const int b0 = s0 >> MFlashKvStore::kBlockShift;
                            const int b1 = std::min((re + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift, b0 + max_hot_blks);
                            const int s1 = std::min(re, b1 << MFlashKvStore::kBlockShift);
                            kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                            pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                                for (int gr = g0; gr < g1; ++gr) {
                                    update_pt(parts[static_cast<size_t>(gr * 2 + sp)], gr, (gr * 4) / gqa, s0, s1);
                                }
                            });
                            s0 = s1;
                        }
                    };
                    run_tiled_split(0, 0, mid_t);
                    run_tiled_split(1, mid_t, seq_len);
                }
                for (int gr = 0; gr < n_groups; ++gr) {
                    const int hbase = gr * 4;
                    const auto & p0 = parts[static_cast<size_t>(gr * 2 + 0)];
                    const auto & p1 = parts[static_cast<size_t>(gr * 2 + 1)];
                    for (int q = 0; q < 4; ++q) {
                        const float m_max = std::max(p0.m[q], p1.m[q]);
                        const float s0 = (p0.se[q] > 0.0f) ? fast_exp_neg(p0.m[q] - m_max) : 0.0f;
                        const float s1 = (p1.se[q] > 0.0f) ? fast_exp_neg(p1.m[q] - m_max) : 0.0f;
                        const float inv_e = 1.0f / std::max(p0.se[q] * s0 + p1.se[q] * s1, 1e-12f);
                        const float c0 = s0 * inv_e;
                        const float c1 = s1 * inv_e;
                        float * oh = attn_out_.data() + (hbase + q) * dh;
                        const float * gh = all_gh[gr][q];
#if defined(__aarch64__)
                        const float32x4_t vc0 = vdupq_n_f32(c0), vc1 = vdupq_n_f32(c1);
                        for (int i = 0; i < dh; i += 4) {
                            const float32x4_t mv = vfmaq_f32(vmulq_f32(vld1q_f32(p0.acc[q] + i), vc0), vld1q_f32(p1.acc[q] + i), vc1);
                            vst1q_f32(oh + i, vmulq_f32(mv, neon_sigmoid_f32x4(vld1q_f32(gh + i))));
                        }
#else
                        for (int i = 0; i < dh; ++i) oh[i] = (p0.acc[q][i] * c0 + p1.acc[q][i] * c1) * sigmoid_f(gh[i]);
#endif
                    }
                }
            } else {
                const int n_blks_seq = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                if (n_blks_seq <= max_hot_blks) {
                    kv_mflash_.prefetch_block_range(kv_idx, 0, n_blks_seq, pool_);
                    pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                        alignas(64) BlockQ8_0 qq[4][8];
                        float dq[4][8];
                        alignas(64) float acc[4][256];
                        for (int gr = g0; gr < g1; ++gr) {
                            const int hbase = gr * 4;
                            const int hk = hbase / gqa;
                            const float * gh[4];
                            for (int q = 0; q < 4; ++q) {
                                float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                                gh[q] = qh + dh;
                                rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                                for (int i = 0; i < half; ++i) {
                                    const float x0 = qh[i], x1 = qh[i + half];
                                    qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                                    qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                                }
                                quantize_q8_0(qh, qq[q], dh);
                                for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                                std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                            }
                            float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                            float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            for (int t = 0; t < seq_len; ++t) {
                                float sc[4];
                                dot_q8_0_q8_0_nb_4q(nb_d, kv_mflash_.k_ptr_resident(kv_idx, t, hk),
                                                    qq[0], qq[1], qq[2], qq[3],
                                                    dq[0], dq[1], dq[2], dq[3],
                                                    sc[0], sc[1], sc[2], sc[3]);
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    if (sc[q] > m[q]) {
                                        const float rs = fast_exp_neg(m[q] - sc[q]);
                                        se[q] = se[q] * rs + 1.0f;
                                        for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                        m[q] = sc[q];
                                        w[q] = 1.0f;
                                    } else if (sc[q] > m[q] - 14.0f) {
                                        w[q] = fast_exp_neg(sc[q] - m[q]);
                                        se[q] += w[q];
                                    } else {
                                        w[q] = 0.0f;
                                    }
                                }
                                if (v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v4_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                                else      accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v8_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                            }
                            finalize_4q(hbase, acc, se, gh);
                        }
                    });
                } else {
                    std::vector<GroupQ> gqs(static_cast<size_t>(n_groups));
                    struct GroupAcc {
                        alignas(64) float acc[4][256];
                        float m[4];
                        float se[4];
                    };
                    std::vector<GroupAcc> gacc(static_cast<size_t>(n_groups));
                    for (int gr = 0; gr < n_groups; ++gr) {
                        const int hbase = gr * 4;
                        auto & gq = gqs[static_cast<size_t>(gr)];
                        auto & ga = gacc[static_cast<size_t>(gr)];
                        for (int q = 0; q < 4; ++q) {
                            float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                            gq.gh[q] = qh + dh;
                            rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                            for (int i = 0; i < half; ++i) {
                                const float x0 = qh[i], x1 = qh[i + half];
                                qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                                qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                            }
                            quantize_q8_0(qh, gq.qq[q], dh);
                            for (int b = 0; b < nb_d; ++b) gq.dq[q][b] = fp16_to_fp32(gq.qq[q][b].d) * scale;
                            std::memset(ga.acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                            ga.m[q]  = -1e30f;
                            ga.se[q] = 0.0f;
                        }
                    }
                    for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                        const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                        kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                        const int s0 = b0 << MFlashKvStore::kBlockShift;
                        const int s1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                        pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                            for (int gr = g0; gr < g1; ++gr) {
                                const int hk = (gr * 4) / gqa;
                                const auto & gq = gqs[static_cast<size_t>(gr)];
                                auto & ga = gacc[static_cast<size_t>(gr)];
                                for (int t = s0; t < s1; ++t) {
                                    float sc[4];
                                    dot_q8_0_q8_0_nb_4q(nb_d, kv_mflash_.k_ptr_resident(kv_idx, t, hk),
                                                        gq.qq[0], gq.qq[1], gq.qq[2], gq.qq[3],
                                                        gq.dq[0], gq.dq[1], gq.dq[2], gq.dq[3],
                                                        sc[0], sc[1], sc[2], sc[3]);
                                    float w[4];
                                    for (int q = 0; q < 4; ++q) {
                                        if (sc[q] > ga.m[q]) {
                                            const float rs = fast_exp_neg(ga.m[q] - sc[q]);
                                            ga.se[q] = ga.se[q] * rs + 1.0f;
                                            for (int i = 0; i < dh; ++i) ga.acc[q][i] *= rs;
                                            ga.m[q] = sc[q];
                                            w[q] = 1.0f;
                                        } else if (sc[q] > ga.m[q] - 14.0f) {
                                            w[q] = fast_exp_neg(sc[q] - ga.m[q]);
                                            ga.se[q] += w[q];
                                        } else {
                                            w[q] = 0.0f;
                                        }
                                    }
                                    if (v_q4) accum_q4_0_v_4q(nb_d, ga.acc[0], ga.acc[1], ga.acc[2], ga.acc[3], kv_mflash_.v4_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                                    else      accum_q8_0_v_4q(nb_d, ga.acc[0], ga.acc[1], ga.acc[2], ga.acc[3], kv_mflash_.v8_ptr_resident(kv_idx, t, hk), w[0], w[1], w[2], w[3]);
                                }
                            }
                        });
                    }
                    for (int gr = 0; gr < n_groups; ++gr) {
                        finalize_4q(gr * 4, gacc[static_cast<size_t>(gr)].acc, gacc[static_cast<size_t>(gr)].se, gqs[static_cast<size_t>(gr)].gh);
                    }
                }
            }
        } else {
            // General head-count fallback
            if (static_cast<int>(mflash_step_sel_.size()) < nh) mflash_step_sel_.resize(static_cast<size_t>(nh));
            mflash_step_sel_ok_.assign(static_cast<size_t>(nh), 0u);
            pool_->parallel_steal(nh, 2, [&](int h0, int h1) {
                static thread_local BinKvQueryQ8 qb1;
                for (int h = h0; h < h1; ++h) {
                    float * qh = attn_q_full_.data() + h * (2 * dh);
                    rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                        qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                    }
                    if (use_binkv_sparse) {
                        const int hk = h / gqa;
                        binkv_encode_query_q8(qh, dh, qb1, opts_.kv_binkv_q4);
                        const bool ok_sel1 = mflash_blk_select_
                            ? binkv_select_topk_blocks16(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk), qb1,
                                                         kv.binkv.n_words, seq_len, opts_.kv_sparse_k,
                                                         mflash_step_sel_[static_cast<size_t>(h)])
                            : binkv_select_topk_tokens(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk), qb1,
                                                       kv.binkv.n_words, seq_len, opts_.kv_sparse_k,
                                                       mflash_step_sel_[static_cast<size_t>(h)]);
                        if (ok_sel1) {
                            mflash_step_sel_ok_[static_cast<size_t>(h)] = 1u;
                        }
                    }
                }
            });
            std::vector<float> acc(static_cast<size_t>(dh));
            for (int h = 0; h < nh; ++h) {
                const float * qh = attn_q_full_.data() + h * (2 * dh);
                const float * gh = qh + dh;
                const int hk = h / gqa;
                float m = -1e30f, se = 0.0f;
                std::fill(acc.begin(), acc.end(), 0.0f);
                auto attend_t1 = [&](int t) {
                    const float sc = dot_q8_0_f32_1r(dh, kv_mflash_.k_ptr_resident(kv_idx, t, hk), qh) * scale;
                    float w = 0.0f;
                    if (sc > m) {
                        const float rs = fast_exp_neg(m - sc);
                        se = se * rs + 1.0f;
                        for (int i = 0; i < dh; ++i) acc[i] *= rs;
                        m = sc; w = 1.0f;
                    } else if (sc > m - 14.0f) {
                        w = fast_exp_neg(sc - m);
                        se += w;
                    }
                    if (w > 0.0f) {
                        if (v_q4) accum_q4_0_v(acc.data(), kv_mflash_.v4_ptr_resident(kv_idx, t, hk), dh, w);
                        else      accum_q8_0_v(acc.data(), kv_mflash_.v8_ptr_resident(kv_idx, t, hk), dh, w);
                    }
                };
                if (use_binkv_sparse && mflash_step_sel_ok_[static_cast<size_t>(h)]) {
                    const auto & sel = mflash_step_sel_[static_cast<size_t>(h)];
                    mflash_for_each_token_slice(kv_idx, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                        [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_t1(sel[static_cast<size_t>(i)]); });
                } else if (use_qsa_sparse) {
                    const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                    std::vector<int> qtoks;
                    qtoks.reserve(qsa_sel_blocks_.size() * KvCacheQ8::kQsaBlk + static_cast<size_t>(seq_len - tail_start));
                    for (int blk : qsa_sel_blocks_) {
                        const int t0 = blk * KvCacheQ8::kQsaBlk;
                        for (int dt = 0; dt < KvCacheQ8::kQsaBlk; ++dt) qtoks.push_back(t0 + dt);
                    }
                    for (int t = tail_start; t < seq_len; ++t) qtoks.push_back(t);
                    mflash_for_each_token_slice(kv_idx, qtoks.data(), static_cast<int>(qtoks.size()), max_hot_blks,
                        [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_t1(qtoks[static_cast<size_t>(i)]); });
                } else {
                    const int n_blks_seq = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                    for (int b0 = 0; b0 < n_blks_seq; b0 += max_hot_blks) {
                        const int b1 = std::min(n_blks_seq, b0 + max_hot_blks);
                        kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                        const int t0 = b0 << MFlashKvStore::kBlockShift;
                        const int t1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                        for (int t = t0; t < t1; ++t) attend_t1(t);
                    }
                }
                const float inv_e = 1.0f / std::max(se, 1e-12f);
                float * oh = attn_out_.data() + h * dh;
                for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
            }
        }
    }

    // TARKH-MFlashKV-Edge batched prefill / spec-verify path (0-ULP bit-exact with Full-RAM K8V4/Q8_0 + BinKV-Q4!).
    void run_full_attn_batch_mflash(int kv_idx, int B, float * q_b, float * aout_b,
                                    const float * c_all, const float * s_all, const float * qnw,
                                    bool is_tree, bool batch_has_qsa, bool use_binkv_prefill,
                                    bool use_binkv_spec_blk, bool use_binkv_batch, bool exact_last_tok) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int half = cfg_.n_rot / 2;
        const int q_dim = nh * dh * 2;
        const int o_dim = nh * dh;
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;
        const auto & kv = kv_caches_[kv_idx];
        const bool v_q4 = kv_mflash_.k8v4();
        const int max_hot_blks = kv_mflash_.hot_blocks();
        const bool can_gqa4 = ((gqa & 3) == 0 && dh <= 256);

        auto finalize_vec = [&](float * out_p, const float * gh, float inv_e) {
#if defined(__aarch64__)
            const float32x4_t vi = vdupq_n_f32(inv_e);
            for (int i = 0; i < dh; i += 4) {
                vst1q_f32(out_p + i, vmulq_f32(vmulq_f32(vld1q_f32(out_p + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh + i))));
            }
#else
            for (int i = 0; i < dh; ++i) out_p[i] = out_p[i] * inv_e * sigmoid_f(gh[i]);
#endif
        };

        if (can_gqa4) {
            const int n_groups = nh / 4;
            if (B >= 8 && !is_tree && !batch_has_qsa && !use_binkv_batch && !use_binkv_prefill) {
                // Sub-path A: Tiled-8Q Dense Prefill (0-ULP bit-exact!)
                constexpr int kBR = 8;
                const int n_t_tiles = (B + kBR - 1) / kBR;
                const int total_kv = pos_ + B;
                const int n_blks_all = (total_kv + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;

                if (n_blks_all <= max_hot_blks) {
                    kv_mflash_.prefetch_block_range(kv_idx, 0, n_blks_all, pool_);
                    pool_->parallel_steal(n_t_tiles * n_groups, 1, [&](int idx0, int idx1) {
                        alignas(64) BlockQ8_0 qq[kBR][4][8];
                        float dq[kBR][4][8];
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
                            const int hk     = hbase / gqa;
                            for (int dt = 0; dt < nb; ++dt) {
                                const int t = t_base + dt;
                                const float * ct = c_all + static_cast<size_t>(t) * half;
                                const float * st = s_all + static_cast<size_t>(t) * half;
                                for (int q = 0; q < 4; ++q) {
                                    float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                                    gh[dt][q] = qh + dh;
                                    rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                                    for (int i = 0; i < half; ++i) {
                                        const float x0 = qh[i], x1 = qh[i + half];
                                        qh[i]        = x0 * ct[i] - x1 * st[i];
                                        qh[i + half] = x0 * st[i] + x1 * ct[i];
                                    }
                                    quantize_q8_0(qh, qq[dt][q], dh);
                                    for (int b = 0; b < nb_d; ++b) dq[dt][q][b] = fp16_to_fp32(qq[dt][q][b].d) * scale;
                                    oh[dt][q] = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
                                    std::memset(oh[dt][q], 0, static_cast<size_t>(dh) * sizeof(float));
                                    m[dt][q]  = -1e30f;
                                    se[dt][q] = 0.0f;
                                }
                            }
                            const int past_end = pos_ + t_base + 1;
                            const int max_s    = pos_ + t_base + nb;
                            auto attend_dt = [&](int dt, const BlockQ8_0 * ks, const BlockQ4_0 * vs4, const BlockQ8_0 * vs8) {
                                float sc[4];
                                dot_q8_0_q8_0_nb_4q(nb_d, ks, qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                    dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3], sc[0], sc[1], sc[2], sc[3]);
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    if (sc[q] > m[dt][q]) {
                                        const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                        se[dt][q] = se[dt][q] * rs + 1.0f;
                                        for (int i = 0; i < dh; ++i) oh[dt][q][i] *= rs;
                                        m[dt][q] = sc[q];
                                        w[q] = 1.0f;
                                    } else if (sc[q] > m[dt][q] - 14.0f) {
                                        w[q] = fast_exp_neg(sc[q] - m[dt][q]);
                                        se[dt][q] += w[q];
                                    } else {
                                        w[q] = 0.0f;
                                    }
                                }
                                if (v_q4) accum_q4_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs4, w[0], w[1], w[2], w[3]);
                                else      accum_q8_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs8, w[0], w[1], w[2], w[3]);
                            };
                            for (int s = 0; s < past_end; ++s) {
                                const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                                const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                                const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                                for (int dt = 0; dt < nb; ++dt) attend_dt(dt, ks, vs4, vs8);
                            }
                            for (int s = past_end; s < max_s; ++s) {
                                const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                                const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                                const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                                const int dt_start = s - (pos_ + t_base);
                                for (int dt = dt_start; dt < nb; ++dt) attend_dt(dt, ks, vs4, vs8);
                            }
                            for (int dt = 0; dt < nb; ++dt) {
                                for (int q = 0; q < 4; ++q) {
                                    finalize_vec(oh[dt][q], gh[dt][q], 1.0f / std::max(se[dt][q], 1e-12f));
                                }
                            }
                        }
                    });
                } else {
                    // Dense prefill exceeding hot_blocks: outer KV block tiles (0-ULP bit-exact!)
                    struct QSlot {
                        alignas(64) BlockQ8_0 qq[4][8];
                        float dq[4][8];
                        const float * gh[4];
                    };
                    std::vector<QSlot> qslots(static_cast<size_t>(B * n_groups));
                    std::vector<float> all_m(static_cast<size_t>(B * nh), -1e30f);
                    std::vector<float> all_se(static_cast<size_t>(B * nh), 0.0f);
                    std::memset(aout_b, 0, static_cast<size_t>(B) * static_cast<size_t>(o_dim) * sizeof(float));
                    pool_->parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                        for (int idx = idx0; idx < idx1; ++idx) {
                            const int t  = idx / n_groups;
                            const int gr = idx % n_groups;
                            const int hbase = gr * 4;
                            const float * ct = c_all + static_cast<size_t>(t) * half;
                            const float * st = s_all + static_cast<size_t>(t) * half;
                            auto & qs = qslots[static_cast<size_t>(idx)];
                            for (int q = 0; q < 4; ++q) {
                                float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                                qs.gh[q] = qh + dh;
                                rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                                for (int i = 0; i < half; ++i) {
                                    const float x0 = qh[i], x1 = qh[i + half];
                                    qh[i]        = x0 * ct[i] - x1 * st[i];
                                    qh[i + half] = x0 * st[i] + x1 * ct[i];
                                }
                                quantize_q8_0(qh, qs.qq[q], dh);
                                for (int b = 0; b < nb_d; ++b) qs.dq[q][b] = fp16_to_fp32(qs.qq[q][b].d) * scale;
                            }
                        }
                    });
                    for (int b0 = 0; b0 < n_blks_all; b0 += max_hot_blks) {
                        const int b1 = std::min(n_blks_all, b0 + max_hot_blks);
                        kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                        const int s_tile_beg = b0 << MFlashKvStore::kBlockShift;
                        const int s_tile_end = std::min(total_kv, b1 << MFlashKvStore::kBlockShift);
                        pool_->parallel_steal(n_t_tiles * n_groups, 1, [&](int idx0, int idx1) {
                            for (int idx = idx0; idx < idx1; ++idx) {
                                const int t_tile = idx / n_groups;
                                const int gr     = idx % n_groups;
                                const int t_base = t_tile * kBR;
                                const int nb     = std::min(kBR, B - t_base);
                                const int hbase  = gr * 4;
                                const int hk     = hbase / gqa;
                                const int max_s  = pos_ + t_base + nb;
                                const int s_end  = std::min(s_tile_end, max_s);
                                if (s_tile_beg >= s_end) continue;
                                for (int s = s_tile_beg; s < s_end; ++s) {
                                    const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                                    const int dt_start = std::max(0, s - (pos_ + t_base));
                                    for (int dt = dt_start; dt < nb; ++dt) {
                                        const int t = t_base + dt;
                                        const auto & qs = qslots[static_cast<size_t>(t * n_groups + gr)];
                                        float * oh0 = aout_b + static_cast<size_t>(t) * o_dim + (hbase + 0) * dh;
                                        float * oh1 = oh0 + dh, * oh2 = oh1 + dh, * oh3 = oh2 + dh;
                                        float * oh[4] = {oh0, oh1, oh2, oh3};
                                        float * mp = all_m.data() + static_cast<size_t>(t) * nh + hbase;
                                        float * sp = all_se.data() + static_cast<size_t>(t) * nh + hbase;
                                        float sc[4];
                                        dot_q8_0_q8_0_nb_4q(nb_d, ks, qs.qq[0], qs.qq[1], qs.qq[2], qs.qq[3],
                                                            qs.dq[0], qs.dq[1], qs.dq[2], qs.dq[3], sc[0], sc[1], sc[2], sc[3]);
                                        float w[4];
                                        for (int q = 0; q < 4; ++q) {
                                            if (sc[q] > mp[q]) {
                                                const float rs = fast_exp_neg(mp[q] - sc[q]);
                                                sp[q] = sp[q] * rs + 1.0f;
                                                for (int i = 0; i < dh; ++i) oh[q][i] *= rs;
                                                mp[q] = sc[q];
                                                w[q] = 1.0f;
                                            } else if (sc[q] > mp[q] - 14.0f) {
                                                w[q] = fast_exp_neg(sc[q] - mp[q]);
                                                sp[q] += w[q];
                                            } else {
                                                w[q] = 0.0f;
                                            }
                                        }
                                        if (v_q4) accum_q4_0_v_4q(nb_d, oh0, oh1, oh2, oh3, vs4, w[0], w[1], w[2], w[3]);
                                        else      accum_q8_0_v_4q(nb_d, oh0, oh1, oh2, oh3, vs8, w[0], w[1], w[2], w[3]);
                                    }
                                }
                            }
                        });
                    }
                    pool_->parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                        for (int idx = idx0; idx < idx1; ++idx) {
                            const int t  = idx / n_groups;
                            const int gr = idx % n_groups;
                            const int hbase = gr * 4;
                            const auto & qs = qslots[static_cast<size_t>(idx)];
                            for (int q = 0; q < 4; ++q) {
                                float * out_p = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
                                const float se_v = all_se[static_cast<size_t>(t) * nh + hbase + q];
                                finalize_vec(out_p, qs.gh[q], 1.0f / std::max(se_v, 1e-12f));
                            }
                        }
                    });
                }
            } else if (use_binkv_prefill) {
                // Sub-path B: Block-16 BinKV Prefill + Tiled-8Q + exact last token (0-ULP bit-exact!)
                constexpr int kBR = 8;
                static_assert((kBinKvPrefillBlk % kBR) == 0, "kBinKvPrefillBlk must be divisible by kBR");
                constexpr int kTilesPerBkBlk = kBinKvPrefillBlk / kBR;
                const int n_t_tiles   = (B + kBR - 1) / kBR;
                const int n_bk_blocks = (B + kBinKvPrefillBlk - 1) / kBinKvPrefillBlk;
                const int bnw         = kv.binkv.n_words;
                const int binkv_min_seq = mflash_blk_select_
                    ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
                    : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
                const bool need_exact_last = (!use_binkv_spec_blk && exact_last_tok &&
                                              (pos_ + B) >= binkv_min_seq);

                // Step 1: If exact_last_tok applies, compute its per-group BinKV selection up front
                if (need_exact_last) {
                    if (static_cast<int>(mflash_step_sel_.size()) < n_groups) mflash_step_sel_.resize(static_cast<size_t>(n_groups));
                    mflash_step_sel_ok_.assign(static_cast<size_t>(n_groups), 0u);
                    const int t_last = B - 1;
                    const int seq_len_last = pos_ + B;
                    pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                        static thread_local BinKvQueryQ8 q_bk[4];
                        for (int gr = g0; gr < g1; ++gr) {
                            const int hbase = gr * 4;
                            const int hk = hbase / gqa;
                            for (int q = 0; q < 4; ++q) {
                                const float * qh = q_b + static_cast<size_t>(t_last) * q_dim + (hbase + q) * (2 * dh);
                                binkv_encode_query_q8(qh, dh, q_bk[q], opts_.kv_binkv_q4);
                            }
                            const bool ok_last = mflash_blk_select_
                                ? binkv_select_topk_blocks16_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                   q_bk, 4, dh, bnw, seq_len_last, opts_.kv_sparse_k,
                                                                   mflash_step_sel_[static_cast<size_t>(gr)])
                                : binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                 q_bk, 4, dh, bnw, seq_len_last, opts_.kv_sparse_k,
                                                                 mflash_step_sel_[static_cast<size_t>(gr)]);
                            if (ok_last) {
                                mflash_step_sel_ok_[static_cast<size_t>(gr)] = 1u;
                            }
                        }
                    });
                }

                // Helper: collect blocks required for one BinKV prefill block `blk_i` (shared tokens only)
                auto collect_bk_blk = [&](int blk_i, uint32_t ep, std::vector<int> & out) {
                    const int t0_blk = blk_i * kBinKvPrefillBlk;
                    const int t1_blk = std::min(B, t0_blk + kBinKvPrefillBlk);
                    const int t_shared_end = (need_exact_last && t1_blk == B) ? (t1_blk - 1) : t1_blk;
                    if (t_shared_end <= t0_blk) return;
                    for (int hk = 0; hk < nkv; ++hk) {
                        const int bk_slot = blk_i * nkv + hk;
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

                // Step 2: Greedily group consecutive BinKV blocks whose unique KV blocks fit in max_hot_blks!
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
                                const int hk = hbase / gqa;
                                const int bk_slot = blk_start * nkv + hk;
                                alignas(64) BlockQ8_0 qq[kBR][4][8];
                                float dq[kBR][4][8];
                                const float * gh[kBR][4];
                                float * oh[kBR][4];
                                float m[kBR][4];
                                float se[kBR][4];
                                for (int dt = 0; dt < nb_shared; ++dt) {
                                    const int t = t_base + dt;
                                    for (int q = 0; q < 4; ++q) {
                                        const float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                                        gh[dt][q] = qh + dh;
                                        quantize_q8_0(qh, qq[dt][q], dh);
                                        for (int b = 0; b < nb_d; ++b) dq[dt][q][b] = fp16_to_fp32(qq[dt][q][b].d) * scale;
                                        oh[dt][q] = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
                                        std::memset(oh[dt][q], 0, static_cast<size_t>(dh) * sizeof(float));
                                        m[dt][q] = -1e30f;
                                        se[dt][q] = 0.0f;
                                    }
                                }
                                auto attend_dt = [&](int dt, const BlockQ8_0 * ks, const BlockQ4_0 * vs4, const BlockQ8_0 * vs8) {
                                    float sc[4];
                                    dot_q8_0_q8_0_nb_4q(nb_d, ks, qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                        dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3], sc[0], sc[1], sc[2], sc[3]);
                                    float w[4];
                                    for (int q = 0; q < 4; ++q) {
                                        if (sc[q] > m[dt][q]) {
                                            const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                            se[dt][q] = se[dt][q] * rs + 1.0f;
                                            for (int i = 0; i < dh; ++i) oh[dt][q][i] *= rs;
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
                                    const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                                    const int dt_start = (s < past_end) ? 0 : (s - (pos_ + t_base));
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                };
                                if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                    const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                    mflash_for_each_token_slice(kv_idx, sel_past.data(), static_cast<int>(sel_past.size()), max_hot_blks,
                                        [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_s_shared(sel_past[static_cast<size_t>(i)]); });
                                    const int blk_past_end = pos_ + t0_blk;
                                    const int b_lo = blk_past_end >> MFlashKvStore::kBlockShift;
                                    const int b_hi = (max_s_shared + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                                    for (int b0 = b_lo; b0 < b_hi; b0 += max_hot_blks) {
                                        const int b1 = std::min(b_hi, b0 + max_hot_blks);
                                        kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                                        const int s0 = std::max(blk_past_end, b0 << MFlashKvStore::kBlockShift);
                                        const int s1 = std::min(max_s_shared, b1 << MFlashKvStore::kBlockShift);
                                        for (int s = s0; s < s1; ++s) attend_s_shared(s);
                                    }
                                } else {
                                    const int b_hi = (max_s_shared + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                                    for (int b0 = 0; b0 < b_hi; b0 += max_hot_blks) {
                                        const int b1 = std::min(b_hi, b0 + max_hot_blks);
                                        kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                                        const int s0 = b0 << MFlashKvStore::kBlockShift;
                                        const int s1 = std::min(max_s_shared, b1 << MFlashKvStore::kBlockShift);
                                        for (int s = s0; s < s1; ++s) attend_s_shared(s);
                                    }
                                }
                                for (int dt = 0; dt < nb_shared; ++dt) {
                                    for (int q = 0; q < 4; ++q) {
                                        finalize_vec(oh[dt][q], gh[dt][q], 1.0f / std::max(se[dt][q], 1e-12f));
                                    }
                                }
                            }
                        }
                        ++blk_start;
                        continue;
                    }

                    // Greedily pack additional consecutive BinKV blocks as long as union <= max_hot_blks
                    int blk_end = blk_start + 1;
                    while (blk_end < n_bk_blocks) {
                        const size_t prev_sz = mflash_req_blks_.size();
                        probe_blks.clear();
                        const int t0_blk = blk_end * kBinKvPrefillBlk;
                        const int t1_blk = std::min(B, t0_blk + kBinKvPrefillBlk);
                        const int t_shared_end = (need_exact_last && t1_blk == B) ? (t1_blk - 1) : t1_blk;
                        if (t_shared_end > t0_blk) {
                            // Count new blocks not yet marked with `ep`
                            bool overflow = false;
                            const int cap = static_cast<int>(mflash_blk_seen_.size());
                            auto try_add = [&](int b) {
                                if (b < 0 || b >= cap) return;
                                if (mflash_blk_seen_[static_cast<size_t>(b)] == ep) return;
                                mflash_blk_seen_[static_cast<size_t>(b)] = ep;
                                probe_blks.push_back(b);
                                if (static_cast<int>(prev_sz + probe_blks.size()) > max_hot_blks) overflow = true;
                            };
                            for (int hk = 0; hk < nkv && !overflow; ++hk) {
                                const int bk_slot = blk_end * nkv + hk;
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
                                // Unmark tentative probe_blks so `ep` remains clean
                                for (int b : probe_blks) mflash_blk_seen_[static_cast<size_t>(b)] = 0u;
                                break;
                            }
                            mflash_req_blks_.insert(mflash_req_blks_.end(), probe_blks.begin(), probe_blks.end());
                        }
                        ++blk_end;
                    }

                    // 1 batched parallel prefetch for the entire [blk_start .. blk_end) group!
                    if (!mflash_req_blks_.empty()) {
                        kv_mflash_.prefetch_blocks(kv_idx, mflash_req_blks_.data(),
                                                   static_cast<int>(mflash_req_blks_.size()), pool_);
                    }

                    const int tile_beg = blk_start * kTilesPerBkBlk;
                    const int tile_end = std::min(n_t_tiles, blk_end * kTilesPerBkBlk);
                    const int n_tiles_batch = tile_end - tile_beg;
                    pool_->parallel_steal(n_tiles_batch * n_groups, 1, [&](int idx0, int idx1) {
                        alignas(64) BlockQ8_0 qq[kBR][4][8];
                        float dq[kBR][4][8];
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
                            const int hk     = hbase / gqa;
                            const int blk_i  = t_base / kBinKvPrefillBlk;
                            const int t0_blk = blk_i * kBinKvPrefillBlk;
                            const int bk_slot = blk_i * nkv + hk;
                            for (int dt = 0; dt < nb_shared; ++dt) {
                                const int t = t_base + dt;
                                for (int q = 0; q < 4; ++q) {
                                    const float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                                    gh[dt][q] = qh + dh;
                                    quantize_q8_0(qh, qq[dt][q], dh);
                                    for (int b = 0; b < nb_d; ++b) dq[dt][q][b] = fp16_to_fp32(qq[dt][q][b].d) * scale;
                                    oh[dt][q] = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
                                    std::memset(oh[dt][q], 0, static_cast<size_t>(dh) * sizeof(float));
                                    m[dt][q]  = -1e30f;
                                    se[dt][q] = 0.0f;
                                }
                            }
                            auto attend_dt = [&](int dt, const BlockQ8_0 * ks, const BlockQ4_0 * vs4, const BlockQ8_0 * vs8) {
                                float sc[4];
                                dot_q8_0_q8_0_nb_4q(nb_d, ks, qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                    dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3], sc[0], sc[1], sc[2], sc[3]);
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    if (sc[q] > m[dt][q]) {
                                        const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                        se[dt][q] = se[dt][q] * rs + 1.0f;
                                        for (int i = 0; i < dh; ++i) oh[dt][q][i] *= rs;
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
                                    const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                                const int blk_past_end = pos_ + t0_blk;
                                for (int s = blk_past_end; s < past_end; ++s) {
                                    const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                                for (int s = past_end; s < max_s_shared; ++s) {
                                    const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                                    const int dt_start = s - (pos_ + t_base);
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                            } else {
                                for (int s = 0; s < past_end; ++s) {
                                    const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                                for (int s = past_end; s < max_s_shared; ++s) {
                                    const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                                    const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                                    const int dt_start = s - (pos_ + t_base);
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                            }
                            for (int dt = 0; dt < nb_shared; ++dt) {
                                for (int q = 0; q < 4; ++q) {
                                    finalize_vec(oh[dt][q], gh[dt][q], 1.0f / std::max(se[dt][q], 1e-12f));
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
                        const int hk = hbase / gqa;
                        alignas(64) BlockQ8_0 qq[4][8];
                        float dq[4][8];
                        const float * gh[4];
                        float * oh[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int q = 0; q < 4; ++q) {
                            const float * qh = q_b + static_cast<size_t>(t_last) * q_dim + (hbase + q) * (2 * dh);
                            gh[q] = qh + dh;
                            quantize_q8_0(qh, qq[q], dh);
                            for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                            oh[q] = aout_b + static_cast<size_t>(t_last) * o_dim + (hbase + q) * dh;
                            std::memset(oh[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        }
                        auto attend_s = [&](int s) {
                            const BlockQ8_0 * ks  = kv_mflash_.k_ptr_resident(kv_idx, s, hk);
                            const BlockQ4_0 * vs4 = v_q4 ? kv_mflash_.v4_ptr_resident(kv_idx, s, hk) : nullptr;
                            const BlockQ8_0 * vs8 = v_q4 ? nullptr : kv_mflash_.v8_ptr_resident(kv_idx, s, hk);
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, ks, qq[0], qq[1], qq[2], qq[3],
                                                dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) oh[q][i] *= rs;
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
                            mflash_for_each_token_slice(kv_idx, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_s(sel[static_cast<size_t>(i)]); });
                        } else {
                            const int n_blks_last = (seq_len_last + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                            for (int b0 = 0; b0 < n_blks_last; b0 += max_hot_blks) {
                                const int b1 = std::min(n_blks_last, b0 + max_hot_blks);
                                kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                                const int s0 = b0 << MFlashKvStore::kBlockShift;
                                const int s1 = std::min(seq_len_last, b1 << MFlashKvStore::kBlockShift);
                                for (int s = s0; s < s1; ++s) attend_s(s);
                            }
                        }
                        for (int q = 0; q < 4; ++q) finalize_vec(oh[q], gh[q], 1.0f / std::max(se[q], 1e-12f));
                    };
                    if (all_ok && static_cast<int>(mflash_req_blks_.size()) <= max_hot_blks) {
                        kv_mflash_.prefetch_blocks(kv_idx, mflash_req_blks_.data(),
                                                   static_cast<int>(mflash_req_blks_.size()), pool_);
                        pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                            for (int gr = g0; gr < g1; ++gr) run_last_gr(gr, true);
                        });
                    } else {
                        for (int gr = 0; gr < n_groups; ++gr) run_last_gr(gr, false);
                    }
                }
            } else {
                // Sub-path C: General GQA-4 batch (is_tree / use_binkv_batch / batch_has_qsa / B < 8)
                const int total_tasks = B * n_groups;
                struct TaskQ {
                    alignas(64) BlockQ8_0 qq[4][8];
                    float dq[4][8];
                    const float * gh[4];
                };
                std::vector<TaskQ> tqs(static_cast<size_t>(total_tasks));
                if (static_cast<int>(mflash_batch_sel_.size()) < total_tasks) mflash_batch_sel_.resize(static_cast<size_t>(total_tasks));
                mflash_batch_sel_ok_.assign(static_cast<size_t>(total_tasks), 0u);
                const int bnw = kv.binkv.n_words;

                // Stage 1: Q-norm + RoPE + quantize + BinKV selection
                pool_->parallel_steal(total_tasks, 1, [&](int idx0, int idx1) {
                    static thread_local BinKvQueryQ8 q_bk[4];
                    for (int idx = idx0; idx < idx1; ++idx) {
                        const int t  = idx / n_groups;
                        const int gr = idx % n_groups;
                        const int hbase = gr * 4;
                        const int hk = hbase / gqa;
                        const int p  = pos_ + t;
                        const float * ct = c_all + static_cast<size_t>(t) * half;
                        const float * st = s_all + static_cast<size_t>(t) * half;
                        const int bk_len = is_tree ? pos_ : (p + 1);
                        const int binkv_min_seq = mflash_blk_select_
                            ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
                            : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
                        const bool do_bk = use_binkv_batch && (bk_len >= binkv_min_seq);
                        auto & tq = tqs[static_cast<size_t>(idx)];
                        for (int q = 0; q < 4; ++q) {
                            float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                            tq.gh[q] = qh + dh;
                            rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                            for (int i = 0; i < half; ++i) {
                                const float x0 = qh[i], x1 = qh[i + half];
                                qh[i]        = x0 * ct[i] - x1 * st[i];
                                qh[i + half] = x0 * st[i] + x1 * ct[i];
                            }
                            if (do_bk) binkv_encode_query_q8(qh, dh, q_bk[q], opts_.kv_binkv_q4);
                            quantize_q8_0(qh, tq.qq[q], dh);
                            for (int b = 0; b < nb_d; ++b) tq.dq[q][b] = fp16_to_fp32(tq.qq[q][b].d) * scale;
                        }
                        if (do_bk) {
                            const bool ok_b = mflash_blk_select_
                                ? binkv_select_topk_blocks16_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                   q_bk, 4, dh, bnw, bk_len, opts_.kv_sparse_k,
                                                                   mflash_batch_sel_[static_cast<size_t>(idx)])
                                : binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                 q_bk, 4, dh, bnw, bk_len, opts_.kv_sparse_k,
                                                                 mflash_batch_sel_[static_cast<size_t>(idx)]);
                            if (ok_b) mflash_batch_sel_ok_[static_cast<size_t>(idx)] = 1u;
                        }
                    }
                });

                // Stage 2: union blocks across all tasks; fast path if <= max_hot_blks
                const uint32_t ep = mflash_next_seen_epoch();
                mflash_req_blks_.clear();
                bool fits_one_shot = true;
                for (int idx = 0; idx < total_tasks && fits_one_shot; ++idx) {
                    const int t = idx / n_groups;
                    const int p = pos_ + t;
                    if (mflash_batch_sel_ok_[static_cast<size_t>(idx)]) {
                        const auto & sel = mflash_batch_sel_[static_cast<size_t>(idx)];
                        mflash_add_tok_blocks(sel.data(), static_cast<int>(sel.size()), ep, mflash_req_blks_);
                    } else if (batch_has_qsa && b_qsa_active_[static_cast<size_t>(t)] != 0u) {
                        const int seq_len = is_tree ? pos_ : (p + 1);
                        const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                        for (int blk : b_qsa_sel_[static_cast<size_t>(t)]) {
                            const int s0 = blk * KvCacheQ8::kQsaBlk;
                            mflash_add_block_range(s0 >> MFlashKvStore::kBlockShift,
                                                   ((s0 + KvCacheQ8::kQsaBlk - 1) >> MFlashKvStore::kBlockShift) + 1,
                                                   ep, mflash_req_blks_);
                        }
                        if (tail_start < seq_len) {
                            mflash_add_block_range(tail_start >> MFlashKvStore::kBlockShift,
                                                   ((seq_len - 1) >> MFlashKvStore::kBlockShift) + 1,
                                                   ep, mflash_req_blks_);
                        }
                    } else {
                        const int seq_len = is_tree ? pos_ : (p + 1);
                        if (seq_len > 0) {
                            mflash_add_block_range(0, ((seq_len - 1) >> MFlashKvStore::kBlockShift) + 1, ep, mflash_req_blks_);
                        }
                    }
                    if (is_tree) {
                        const int alen = tree_anc_len_[static_cast<size_t>(t)];
                        const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                        for (int ai = 0; ai < alen; ++ai) {
                            const int s = pos_ + ancs[ai];
                            mflash_add_tok_blocks(&s, 1, ep, mflash_req_blks_);
                        }
                    }
                    if (static_cast<int>(mflash_req_blks_.size()) > max_hot_blks) fits_one_shot = false;
                }

                if (fits_one_shot) {
                    if (!mflash_req_blks_.empty()) {
                        kv_mflash_.prefetch_blocks(kv_idx, mflash_req_blks_.data(),
                                                   static_cast<int>(mflash_req_blks_.size()), pool_);
                    }
                    pool_->parallel_steal(total_tasks, 1, [&](int idx0, int idx1) {
                        alignas(64) float acc[4][256];
                        for (int idx = idx0; idx < idx1; ++idx) {
                            const int t  = idx / n_groups;
                            const int gr = idx % n_groups;
                            const int hbase = gr * 4;
                            const int hk = hbase / gqa;
                            const int p  = pos_ + t;
                            const auto & tq = tqs[static_cast<size_t>(idx)];
                            for (int q = 0; q < 4; ++q) std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                            float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                            float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            auto attend_slot = [&](int s) {
                                float sc[4];
                                dot_q8_0_q8_0_nb_4q(nb_d, kv_mflash_.k_ptr_resident(kv_idx, s, hk),
                                                    tq.qq[0], tq.qq[1], tq.qq[2], tq.qq[3],
                                                    tq.dq[0], tq.dq[1], tq.dq[2], tq.dq[3],
                                                    sc[0], sc[1], sc[2], sc[3]);
                                float w[4];
                                for (int q = 0; q < 4; ++q) {
                                    if (sc[q] > m[q]) {
                                        const float rs = fast_exp_neg(m[q] - sc[q]);
                                        se[q] = se[q] * rs + 1.0f;
                                        for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                        m[q] = sc[q];
                                        w[q] = 1.0f;
                                    } else if (sc[q] > m[q] - 14.0f) {
                                        w[q] = fast_exp_neg(sc[q] - m[q]);
                                        se[q] += w[q];
                                    } else {
                                        w[q] = 0.0f;
                                    }
                                }
                                if (v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v4_ptr_resident(kv_idx, s, hk), w[0], w[1], w[2], w[3]);
                                else      accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v8_ptr_resident(kv_idx, s, hk), w[0], w[1], w[2], w[3]);
                            };
                            if (is_tree) {
                                if (mflash_batch_sel_ok_[static_cast<size_t>(idx)]) {
                                    for (int s : mflash_batch_sel_[static_cast<size_t>(idx)]) attend_slot(s);
                                } else if (batch_has_qsa && b_qsa_active_[static_cast<size_t>(t)] != 0u) {
                                    const int tail_start = (pos_ / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                                    for (int blk : b_qsa_sel_[static_cast<size_t>(t)]) {
                                        const int s0 = blk * KvCacheQ8::kQsaBlk;
                                        for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot(s0 + ds);
                                    }
                                    for (int s = tail_start; s < pos_; ++s) attend_slot(s);
                                } else {
                                    for (int s = 0; s < pos_; ++s) attend_slot(s);
                                }
                                const int alen = tree_anc_len_[static_cast<size_t>(t)];
                                const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                                for (int ai = 0; ai < alen; ++ai) attend_slot(pos_ + ancs[ai]);
                            } else if (mflash_batch_sel_ok_[static_cast<size_t>(idx)]) {
                                for (int s : mflash_batch_sel_[static_cast<size_t>(idx)]) attend_slot(s);
                            } else if (batch_has_qsa && b_qsa_active_[static_cast<size_t>(t)] != 0u) {
                                const int seq_len = p + 1;
                                const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                                for (int blk : b_qsa_sel_[static_cast<size_t>(t)]) {
                                    const int s0 = blk * KvCacheQ8::kQsaBlk;
                                    for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot(s0 + ds);
                                }
                                for (int s = tail_start; s < seq_len; ++s) attend_slot(s);
                            } else {
                                const int seq_len = p + 1;
                                for (int s = 0; s < seq_len; ++s) attend_slot(s);
                            }
                            for (int q = 0; q < 4; ++q) {
                                float * oh = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
                                const float inv_e = 1.0f / std::max(se[q], 1e-12f);
#if defined(__aarch64__)
                                const float32x4_t vi = vdupq_n_f32(inv_e);
                                for (int i = 0; i < dh; i += 4) {
                                    vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(tq.gh[q] + i))));
                                }
#else
                                for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(tq.gh[q][i]);
#endif
                            }
                        }
                    });
                } else {
                    // Overflow fallback per task (exact ascending order!)
                    alignas(64) float acc[4][256];
                    std::vector<int> task_toks;
                    for (int idx = 0; idx < total_tasks; ++idx) {
                        const int t  = idx / n_groups;
                        const int gr = idx % n_groups;
                        const int hbase = gr * 4;
                        const int hk = hbase / gqa;
                        const int p  = pos_ + t;
                        const auto & tq = tqs[static_cast<size_t>(idx)];
                        for (int q = 0; q < 4; ++q) std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        auto attend_slot = [&](int s) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, kv_mflash_.k_ptr_resident(kv_idx, s, hk),
                                                tq.qq[0], tq.qq[1], tq.qq[2], tq.qq[3],
                                                tq.dq[0], tq.dq[1], tq.dq[2], tq.dq[3],
                                                sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v4_ptr_resident(kv_idx, s, hk), w[0], w[1], w[2], w[3]);
                            else      accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_mflash_.v8_ptr_resident(kv_idx, s, hk), w[0], w[1], w[2], w[3]);
                        };
                        const int seq_len = is_tree ? pos_ : (p + 1);
                        if (mflash_batch_sel_ok_[static_cast<size_t>(idx)]) {
                            const auto & sel = mflash_batch_sel_[static_cast<size_t>(idx)];
                            mflash_for_each_token_slice(kv_idx, sel.data(), static_cast<int>(sel.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_slot(sel[static_cast<size_t>(i)]); });
                        } else if (batch_has_qsa && b_qsa_active_[static_cast<size_t>(t)] != 0u) {
                            task_toks.clear();
                            const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                            for (int blk : b_qsa_sel_[static_cast<size_t>(t)]) {
                                const int s0 = blk * KvCacheQ8::kQsaBlk;
                                for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) task_toks.push_back(s0 + ds);
                            }
                            for (int s = tail_start; s < seq_len; ++s) task_toks.push_back(s);
                            mflash_for_each_token_slice(kv_idx, task_toks.data(), static_cast<int>(task_toks.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_slot(task_toks[static_cast<size_t>(i)]); });
                        } else {
                            const int n_blks_s = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                            for (int b0 = 0; b0 < n_blks_s; b0 += max_hot_blks) {
                                const int b1 = std::min(n_blks_s, b0 + max_hot_blks);
                                kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                                const int s0 = b0 << MFlashKvStore::kBlockShift;
                                const int s1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                                for (int s = s0; s < s1; ++s) attend_slot(s);
                            }
                        }
                        if (is_tree) {
                            const int alen = tree_anc_len_[static_cast<size_t>(t)];
                            const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                            task_toks.clear();
                            for (int ai = 0; ai < alen; ++ai) task_toks.push_back(pos_ + ancs[ai]);
                            mflash_for_each_token_slice(kv_idx, task_toks.data(), static_cast<int>(task_toks.size()), max_hot_blks,
                                [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_slot(task_toks[static_cast<size_t>(i)]); });
                        }
                        for (int q = 0; q < 4; ++q) {
                            float * oh = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
                            const float inv_e = 1.0f / std::max(se[q], 1e-12f);
#if defined(__aarch64__)
                            const float32x4_t vi = vdupq_n_f32(inv_e);
                            for (int i = 0; i < dh; i += 4) {
                                vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(tq.gh[q] + i))));
                            }
#else
                            for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(tq.gh[q][i]);
#endif
                        }
                    }
                }
            }
        } else {
            // Sub-path D: non-GQA-4 general fallback
            std::vector<float> acc(static_cast<size_t>(dh));
            std::vector<int> sel1;
            BinKvQueryQ8 qb1;
            for (int h = 0; h < nh; ++h) {
                const int hk = h / gqa;
                for (int t = 0; t < B; ++t) {
                    const int p = pos_ + t;
                    const float * ct = c_all + static_cast<size_t>(t) * half;
                    const float * st = s_all + static_cast<size_t>(t) * half;
                    float * qh = q_b + static_cast<size_t>(t) * q_dim + h * (2 * dh);
                    const float * gh = qh + dh;
                    rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i]        = x0 * ct[i] - x1 * st[i];
                        qh[i + half] = x0 * st[i] + x1 * ct[i];
                    }
                    float m = -1e30f, se = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    auto attend_slot1 = [&](int s) {
                        const float sc = dot_q8_0_f32_1r(dh, kv_mflash_.k_ptr_resident(kv_idx, s, hk), qh) * scale;
                        float w = 0.0f;
                        if (sc > m) {
                            const float rs = fast_exp_neg(m - sc);
                            se = se * rs + 1.0f;
                            for (int i = 0; i < dh; ++i) acc[i] *= rs;
                            m = sc; w = 1.0f;
                        } else if (sc > m - 14.0f) {
                            w = fast_exp_neg(sc - m);
                            se += w;
                        }
                        if (w > 0.0f) {
                            if (v_q4) accum_q4_0_v(acc.data(), kv_mflash_.v4_ptr_resident(kv_idx, s, hk), dh, w);
                            else      accum_q8_0_v(acc.data(), kv_mflash_.v8_ptr_resident(kv_idx, s, hk), dh, w);
                        }
                    };
                    const int seq_len = is_tree ? pos_ : (p + 1);
                    const int binkv_min_seq = mflash_blk_select_
                        ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
                        : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
                    bool did_bk = false;
                    if (use_binkv_batch && seq_len >= binkv_min_seq) {
                        binkv_encode_query_q8(qh, dh, qb1, opts_.kv_binkv_q4);
                        did_bk = mflash_blk_select_
                            ? binkv_select_topk_blocks16(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                         qb1, kv.binkv.n_words, seq_len, opts_.kv_sparse_k, sel1)
                            : binkv_select_topk_tokens(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                       qb1, kv.binkv.n_words, seq_len, opts_.kv_sparse_k, sel1);
                    }
                    if (did_bk) {
                        mflash_for_each_token_slice(kv_idx, sel1.data(), static_cast<int>(sel1.size()), max_hot_blks,
                            [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_slot1(sel1[static_cast<size_t>(i)]); });
                    } else if (batch_has_qsa && b_qsa_active_[static_cast<size_t>(t)] != 0u) {
                        sel1.clear();
                        const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                        for (int blk : b_qsa_sel_[static_cast<size_t>(t)]) {
                            const int s0 = blk * KvCacheQ8::kQsaBlk;
                            for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) sel1.push_back(s0 + ds);
                        }
                        for (int s = tail_start; s < seq_len; ++s) sel1.push_back(s);
                        mflash_for_each_token_slice(kv_idx, sel1.data(), static_cast<int>(sel1.size()), max_hot_blks,
                            [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_slot1(sel1[static_cast<size_t>(i)]); });
                    } else {
                        const int n_blks_s = (seq_len + MFlashKvStore::kBlockSize - 1) >> MFlashKvStore::kBlockShift;
                        for (int b0 = 0; b0 < n_blks_s; b0 += max_hot_blks) {
                            const int b1 = std::min(n_blks_s, b0 + max_hot_blks);
                            kv_mflash_.prefetch_block_range(kv_idx, b0, b1, pool_);
                            const int s0 = b0 << MFlashKvStore::kBlockShift;
                            const int s1 = std::min(seq_len, b1 << MFlashKvStore::kBlockShift);
                            for (int s = s0; s < s1; ++s) attend_slot1(s);
                        }
                    }
                    if (is_tree) {
                        const int alen = tree_anc_len_[static_cast<size_t>(t)];
                        const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                        sel1.clear();
                        for (int ai = 0; ai < alen; ++ai) sel1.push_back(pos_ + ancs[ai]);
                        mflash_for_each_token_slice(kv_idx, sel1.data(), static_cast<int>(sel1.size()), max_hot_blks,
                            [&](int i0, int i1) { for (int i = i0; i < i1; ++i) attend_slot1(sel1[static_cast<size_t>(i)]); });
                    }
                    const float inv_e = 1.0f / std::max(se, 1e-12f);
                    float * oh = aout_b + static_cast<size_t>(t) * o_dim + h * dh;
                    for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
                }
            }
        }
    }

    // Full GQA Attention (16Q / 2KV, Q8_0/K8V4 KV Cache, NeoX Partial RoPE 64/256, Sigmoid Output Gate + Native QSA Sparse!)
    void run_full_attn_step(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int nrot = cfg_.n_rot;
        const int half = nrot / 2;
        const int kv_idx = full_attn_idx_[l];
        auto & kv = kv_caches_[kv_idx];

        const float * qnw = nullptr;
        const float * knw = nullptr;
        int tarkh_a8_n = 0;
        if (tarkh_mode_) {
            // Tarkh v2.1 L1: Single-quantization + single-barrier fused Q+K+V dispatch (-20 barriers/tok!)
            const bool can_fuse_qkv = pool_ && pool_->n_threads() > 1 &&
                ly.f_wq.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wk.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wv.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wq.tvq.rot_out <= 1 && ly.f_wk.tvq.rot_out <= 1 && ly.f_wv.tvq.rot_out <= 1 &&
                (ly.f_wq.N & 3) == 0 && (ly.f_wk.N & 3) == 0 && (ly.f_wv.N & 3) == 0;
            if (can_fuse_qkv) {
                const qc::tarkh::QuantInputA8 * xq_q = tarkh_get_a8(ly.f_wq, x, tarkh_a8_n);
                const qc::tarkh::QuantInputA8 * xq_k = tarkh_get_a8(ly.f_wk, x, tarkh_a8_n);
                const qc::tarkh::QuantInputA8 * xq_v = tarkh_get_a8(ly.f_wv, x, tarkh_a8_n);
                float * yq[1] = { attn_q_full_.data() };
                float * yk[1] = { attn_k_.data() };
                float * yv[1] = { attn_v_.data() };
                const int uq = ly.f_wq.N / 4;
                const int uk = ly.f_wk.N / 4;
                const int uv = ly.f_wv.N / 4;
                const int total_u = uq + uk + uv;
                const int grain = std::max(4, total_u / (pool_->n_threads() * 8));
                pool_->parallel_steal(total_u, grain, [&](int i0, int i1) {
                    const int q0 = std::max(0, i0), q1 = std::min(uq, i1);
                    if (q1 > q0) qc::tarkh::matmul_batch_q8(ly.f_wq.tvq, xq_q, 1, yq, nullptr, q0 * 4, q1 * 4);
                    const int k0 = std::max(0, i0 - uq), k1 = std::min(uk, i1 - uq);
                    if (k1 > k0) qc::tarkh::matmul_batch_q8(ly.f_wk.tvq, xq_k, 1, yk, nullptr, k0 * 4, k1 * 4);
                    const int v0 = std::max(0, i0 - uq - uk), v1 = std::min(uv, i1 - uq - uk);
                    if (v1 > v0) qc::tarkh::matmul_batch_q8(ly.f_wv.tvq, xq_v, 1, yv, nullptr, v0 * 4, v1 * 4);
                });
            } else {
                tarkh_proj_1(ly.f_wq, x, attn_q_full_.data(), tarkh_a8_n);
                tarkh_proj_1(ly.f_wk, x, attn_k_.data(),      tarkh_a8_n);
                tarkh_proj_1(ly.f_wv, x, attn_v_.data(),      tarkh_a8_n);
            }
            qnw = ly.f_q_norm.data();
            knw = ly.f_k_norm.data();
        } else {
            // Fused single-quantization + single-barrier Q+K+V dispatch (PreQ8_0_32 for Q4_0/Q8_0!)
            const int mq = static_cast<int>(ly.wq->ne[1]);
            const int mk = static_cast<int>(ly.wk->ne[1]);
            const int mv = static_cast<int>(ly.wv->ne[1]);
            const int k_in = static_cast<int>(ly.wq->ne[0]);
            if (ly.wq->type == ly.wk->type && ly.wq->type == ly.wv->type) {
                quantize_input(x, k_in, ly.wq->type);
                const size_t rsq = ly.wq->row_bytes(), rsk = ly.wk->row_bytes(), rsv = ly.wv->row_bytes();
                const int total = mq + mk + mv;
                const PackedQ4Slot * psq = (ly.wq->type == TensorType::Q4_0) ? find_packed_q4(ly.wq) : nullptr;
                const PackedQ4Slot * psk = (ly.wk->type == TensorType::Q4_0) ? find_packed_q4(ly.wk) : nullptr;
                const PackedQ4Slot * psv = (ly.wv->type == TensorType::Q4_0) ? find_packed_q4(ly.wv) : nullptr;
                const PackedQ4_K * pkq = (ly.wq->type == TensorType::Q4_K) ? find_packed_q4k(ly.wq) : nullptr;
                const PackedQ4_K * pkk = (ly.wk->type == TensorType::Q4_K) ? find_packed_q4k(ly.wk) : nullptr;
                const PackedQ4_K * pkv = (ly.wv->type == TensorType::Q4_K) ? find_packed_q4k(ly.wv) : nullptr;
                auto mv_sub = [&](const TensorInfo * t, const PackedQ4Slot * ps, const PackedQ4_K * pk, size_t rs, int r0, int r1, float * d) {
                    if (ps) {
                        matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                        return;
                    }
                    if (pk) {
                        matvec_packed_q4_K(*pk, r0, r1, x_q8k_.data(), d);
                        return;
                    }
                    if (t->type == TensorType::Q2_0) {
                        matvec_q2_0_pre(t->data, rs, k_in, r0, r1, x_pre64_.data(), d);
                    } else if (t->type == TensorType::Q4_0) {
                        int r = r0;
                        for (; r + 3 < r1; r += 4) {
                            const uint8_t * p = t->data + r * rs;
                            dot_q4_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                        }
                        for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                    } else if (t->type == TensorType::Q8_0) {
                        matvec_q8_0_pre(t->data, rs, k_in, r0, r1, x_pre32_.data(), d);
                    } else {
                        matvec_rows(t->type, t->data, rs, k_in, r0, r1, x, x_q8_.data(), x_q8k_.data(), d);
                    }
                };
                pool_->parallel_steal(total, 64, [&](int r0, int r1) {
                    if (r0 < mq) mv_sub(ly.wq, psq, pkq, rsq, r0, std::min(r1, mq), attn_q_full_.data());
                    if (r1 > mq && r0 < mq + mk) mv_sub(ly.wk, psk, pkk, rsk, std::max(0, r0 - mq), std::min(r1 - mq, mk), attn_k_.data());
                    if (r1 > mq + mk) mv_sub(ly.wv, psv, pkv, rsv, std::max(0, r0 - mq - mk), std::min(r1 - mq - mk, mv), attn_v_.data());
                });
            } else {
                matvec_parallel(*ly.wq, x, attn_q_full_.data());
                matvec_parallel(*ly.wk, x, attn_k_.data());
                matvec_parallel(*ly.wv, x, attn_v_.data());
            }
            qnw = reinterpret_cast<const float *>(ly.q_norm->data);
            knw = reinterpret_cast<const float *>(ly.k_norm->data);
        }
        if (ly.lora_wq.enabled()) apply_dense_lora(ly.lora_wq, x, nullptr, cfg_.n_embd, attn_q_full_.data(), nh * dh * 2);
        if (ly.lora_wk.enabled()) apply_dense_lora(ly.lora_wk, x, nullptr, cfg_.n_embd, attn_k_.data(),      nkv * dh);
        if (ly.lora_wv.enabled()) apply_dense_lora(ly.lora_wv, x, nullptr, cfg_.n_embd, attn_v_.data(),      nkv * dh);

        // Precompute cos/sin for current position (rope_pos_ == pos_ for pure text -> 0-ULP identical!)
        float c_tab[64], s_tab[64];
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(rope_pos_) * rope_inv_freq_[i];
            c_tab[i] = std::cos(ang);
            s_tab[i] = std::sin(ang);
        }

        // Normalize & RoPE K, then store Q8_0 K & (Q8_0 or Q4_0 K8V4) V into KV cache (or PagedKvStore / MFlashKvStore!)
        if (use_paged_kv_) kv_paged_.ensure_slot(kv_idx, pos_);
        const int32_t mf_write_slot = use_mflash_kv_ ? kv_mflash_.prepare_write_token(kv_idx, pos_) : -1;
        for (int hk = 0; hk < nkv; ++hk) {
            float * kh = attn_k_.data() + hk * dh;
            rmsnorm_1d(kh, knw, kh, dh, cfg_.rms_eps);
            for (int i = 0; i < half; ++i) {
                const float x0 = kh[i], x1 = kh[i + half];
                kh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                kh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
            }
            if (use_paged_kv_) {
                kv_paged_.write_kv(kv_idx, pos_, hk, kh, attn_v_.data() + hk * dh);
            } else if (use_mflash_kv_) {
                kv_mflash_.write_kv_in_slot(kv_idx, mf_write_slot, pos_, hk, kh, attn_v_.data() + hk * dh);
            } else {
                quantize_q8_0(kh, kv.k_ptr(pos_, hk), dh);
                if (kv.v_q4) quantize_q4_0(attn_v_.data() + hk * dh, kv.v4_ptr(pos_, hk), dh);
                else         quantize_q8_0(attn_v_.data() + hk * dh, kv.v_ptr(pos_, hk),  dh);
            }
            if (kv.binkv.enabled()) {
                kv.binkv.encode_and_store(pos_, hk, kh);
            }
        }

        const int seq_len = pos_ + 1;
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;

        // Native Qwen4 40-Tensor QSA Indexer key update + block selection (only when --kv-sparse-k > 0!)
        bool use_qsa_sparse = false;
        if (kv.sparse_idx) {
            if (tarkh_mode_ && ly.f_has_indexer) {
                const int idx_total = ly.f_idx_qk_proj.N;
                if (static_cast<int>(tarkh_idx_qk_tmp_.size()) < idx_total) tarkh_idx_qk_tmp_.resize(static_cast<size_t>(idx_total));
                tarkh_proj_1(ly.f_idx_qk_proj, x, tarkh_idx_qk_tmp_.data(), tarkh_a8_n);
                const float * q_idx_raw_f = tarkh_idx_qk_tmp_.data();
                const float * k_idx_raw_f = tarkh_idx_qk_tmp_.data() + 4 * KvCacheQ8::kQsaDim;
                quantize_q8_0(k_idx_raw_f, kv.idx_raw_ptr(pos_), KvCacheQ8::kQsaDim);
                if ((pos_ & 3) == 3) update_qsa_k_window(kv, ly, pos_);
                const int n_blocks = seq_len / KvCacheQ8::kQsaBlk;
                const int k_req_blks = std::max(1, (opts_.kv_sparse_k + KvCacheQ8::kQsaBlk - 1) / KvCacheQ8::kQsaBlk);
                if (n_blocks > KvCacheQ8::kQsaSink + KvCacheQ8::kQsaLocal + k_req_blks) {
                    use_qsa_sparse = select_qsa_blocks(kv, ly, q_idx_raw_f, seq_len, c_tab, s_tab,
                                                       qsa_packed_, qsa_sel_blocks_, /*use_pool=*/true);
                }
            } else if (!tarkh_mode_ && ly.idx_k_proj && ly.idx_q_proj) {
                float k_idx_raw_f[KvCacheQ8::kQsaDim];
                matvec_rows(ly.idx_k_proj->type, ly.idx_k_proj->data, ly.idx_k_proj->row_bytes(), cfg_.n_embd,
                            0, KvCacheQ8::kQsaDim, x, x_q8_.data(), x_q8k_.data(), k_idx_raw_f);
                quantize_q8_0(k_idx_raw_f, kv.idx_raw_ptr(pos_), KvCacheQ8::kQsaDim);
                if ((pos_ & 3) == 3) update_qsa_k_window(kv, ly, pos_);
                const int n_blocks = seq_len / KvCacheQ8::kQsaBlk;
                const int k_req_blks = std::max(1, (opts_.kv_sparse_k + KvCacheQ8::kQsaBlk - 1) / KvCacheQ8::kQsaBlk);
                if (n_blocks > KvCacheQ8::kQsaSink + KvCacheQ8::kQsaLocal + k_req_blks) {
                    float q_idx_raw_f[4 * KvCacheQ8::kQsaDim];
                    pool_->parallel_steal(4 * KvCacheQ8::kQsaDim, 64, [&](int r0, int r1) {
                        matvec_rows(ly.idx_q_proj->type, ly.idx_q_proj->data, ly.idx_q_proj->row_bytes(), cfg_.n_embd,
                                    r0, r1, x, x_q8_.data(), x_q8k_.data(), q_idx_raw_f);
                    });
                    use_qsa_sparse = select_qsa_blocks(kv, ly, q_idx_raw_f, seq_len, c_tab, s_tab,
                                                       qsa_packed_, qsa_sel_blocks_, /*use_pool=*/true);
                }
            }
        }

        // Wave 8/12 + v1.3: Online Single-Pass Fused GQA-4x SDOT FlashAttention (+ TARKH-BinKV / Native QSA / Flash-Decoding!)
        const int binkv_min_seq = (use_mflash_kv_ && mflash_blk_select_)
            ? binkv_blocks16_min_seq_len(opts_.kv_sparse_k)
            : (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k + 1);
        const bool use_binkv_sparse = kv.binkv.enabled() && opts_.kv_sparse_k > 0 &&
                                      seq_len >= binkv_min_seq;
        if (use_paged_kv_) {
            run_full_attn_step_paged(kv_idx, qnw, c_tab, s_tab, seq_len, use_qsa_sparse, use_binkv_sparse);
        } else if (use_mflash_kv_) {
            run_full_attn_step_mflash(kv_idx, qnw, c_tab, s_tab, seq_len, use_qsa_sparse, use_binkv_sparse);
        } else if ((gqa & 3) == 0 && dh <= 256) {
            const int n_groups = nh / 4;
            if (use_binkv_sparse) {
                // Tarkh v2.1 L1: Deduplicated BinKV scan ONCE per KV head hk across all gqa Q heads
                // (cuts 128K B=1 BinKV scan traffic in half: 189 MB -> 94 MB!)
                struct DenseGroupQ {
                    alignas(64) BlockQ8_0 qq[4][8];
                    float dq[4][8];
                    const float * gh[4];
                };
                std::vector<DenseGroupQ> gqs(static_cast<size_t>(n_groups));
                std::vector<BinKvQueryQ8> q_bk_all(static_cast<size_t>(nh));
                std::vector<std::vector<int>> kv_sels(static_cast<size_t>(nkv));
                std::vector<uint8_t> kv_sel_ok(static_cast<size_t>(nkv), 0u);
                const int bnw = kv.binkv.n_words;

                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        auto & gq = gqs[static_cast<size_t>(gr)];
                        for (int q = 0; q < 4; ++q) {
                            float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                            gq.gh[q] = qh + dh;
                            rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                            for (int i = 0; i < half; ++i) {
                                const float x0 = qh[i], x1 = qh[i + half];
                                qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                                qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                            }
                            binkv_encode_query_q8(qh, dh, q_bk_all[static_cast<size_t>(hbase + q)], opts_.kv_binkv_q4);
                            quantize_q8_0(qh, gq.qq[q], dh);
                            for (int b = 0; b < nb_d; ++b) gq.dq[q][b] = fp16_to_fp32(gq.qq[q][b].d) * scale;
                        }
                    }
                });

                if (pool_ && pool_->n_threads() > 1 && nkv < pool_->n_threads()) {
                    for (int hk = 0; hk < nkv; ++hk) {
                        if (binkv_select_topk_tokens_group_parallel(
                                kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                q_bk_all.data() + static_cast<size_t>(hk * gqa), gqa, dh, bnw,
                                seq_len, opts_.kv_sparse_k, kv_sels[static_cast<size_t>(hk)], pool_)) {
                            kv_sel_ok[static_cast<size_t>(hk)] = 1u;
                        }
                    }
                } else {
                    pool_->parallel_steal(nkv, 1, [&](int hk0, int hk1) {
                        for (int hk = hk0; hk < hk1; ++hk) {
                            if (binkv_select_topk_tokens_group(
                                    kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                    q_bk_all.data() + static_cast<size_t>(hk * gqa), gqa, dh, bnw,
                                    seq_len, opts_.kv_sparse_k, kv_sels[static_cast<size_t>(hk)])) {
                                kv_sel_ok[static_cast<size_t>(hk)] = 1u;
                            }
                        }
                    });
                }

                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    alignas(64) float acc[4][256];
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int hk = hbase / gqa;
                        const auto & gq = gqs[static_cast<size_t>(gr)];
                        for (int q = 0; q < 4; ++q) std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        auto attend_t = [&](int t) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(t, hk), gq.qq[0], gq.qq[1], gq.qq[2], gq.qq[3],
                                                gq.dq[0], gq.dq[1], gq.dq[2], gq.dq[3], sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (kv.v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v4_ptr(t, hk), w[0], w[1], w[2], w[3]);
                            else         accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v_ptr(t, hk),  w[0], w[1], w[2], w[3]);
                        };
                        if (kv_sel_ok[static_cast<size_t>(hk)]) {
                            for (int t : kv_sels[static_cast<size_t>(hk)]) attend_t(t);
                        } else {
                            for (int t = 0; t < seq_len; ++t) attend_t(t);
                        }
                        for (int q = 0; q < 4; ++q) {
                            const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                            float * oh = attn_out_.data() + (hbase + q) * dh;
#if defined(__aarch64__)
                            const float32x4_t vi = vdupq_n_f32(inv_e);
                            for (int i = 0; i < dh; i += 4) {
                                vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gq.gh[q] + i))));
                            }
#else
                            for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gq.gh[q][i]);
#endif
                        }
                    }
                });
            } else if (use_qsa_sparse) {
                const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    alignas(64) BlockQ8_0 qq[4][8];
                    float dq[4][8];
                    alignas(64) float acc[4][256];
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int hk = hbase / gqa;
                        const float * gh[4];
                        for (int q = 0; q < 4; ++q) {
                            float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                            gh[q] = qh + dh;
                            rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                            for (int i = 0; i < half; ++i) {
                                const float x0 = qh[i], x1 = qh[i + half];
                                qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                                qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                            }
                            quantize_q8_0(qh, qq[q], dh);
                            for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                            std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        }
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        auto attend_t = [&](int t) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(t, hk), qq[0], qq[1], qq[2], qq[3],
                                                dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (kv.v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v4_ptr(t, hk), w[0], w[1], w[2], w[3]);
                            else         accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v_ptr(t, hk),  w[0], w[1], w[2], w[3]);
                        };
                        for (int blk : qsa_sel_blocks_) {
                            const int t0 = blk * KvCacheQ8::kQsaBlk;
                            for (int dt = 0; dt < KvCacheQ8::kQsaBlk; ++dt) attend_t(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) attend_t(t);
                        for (int q = 0; q < 4; ++q) {
                            const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                            float * oh = attn_out_.data() + (hbase + q) * dh;
#if defined(__aarch64__)
                            const float32x4_t vi = vdupq_n_f32(inv_e);
                            for (int i = 0; i < dh; i += 4) {
                                vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                            }
#else
                            for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                        }
                    }
                });
            } else if (seq_len >= 128 && n_groups < pool_->n_threads() && n_groups <= 8) {
                alignas(64) BlockQ8_0 all_qq[8][4][8];
                float all_dq[8][4][8];
                const float * all_gh[8][4];
                for (int gr = 0; gr < n_groups; ++gr) {
                    const int hbase = gr * 4;
                    for (int q = 0; q < 4; ++q) {
                        float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                        all_gh[gr][q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                            qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                        }
                        quantize_q8_0(qh, all_qq[gr][q], dh);
                        for (int b = 0; b < nb_d; ++b) all_dq[gr][q][b] = fp16_to_fp32(all_qq[gr][q][b].d) * scale;
                    }
                }
                const int n_splits = 2;
                const int mid_t = seq_len / 2;
                struct PartialAttn {
                    alignas(64) float acc[4][256];
                    float m[4];
                    float se[4];
                };
                std::vector<PartialAttn> parts(static_cast<size_t>(n_groups * n_splits));
                pool_->parallel_steal(n_groups * n_splits, 1, [&](int t0, int t1) {
                    for (int tid = t0; tid < t1; ++tid) {
                        const int gr = tid / n_splits;
                        const int sp = tid % n_splits;
                        const int s_beg = (sp == 0) ? 0 : mid_t;
                        const int s_end = (sp == 0) ? mid_t : seq_len;
                        const int hk = (gr * 4) / gqa;
                        auto & pt = parts[static_cast<size_t>(tid)];
                        for (int q = 0; q < 4; ++q) {
                            std::memset(pt.acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                            pt.m[q] = -1e30f;
                            pt.se[q] = 0.0f;
                        }
                        for (int t = s_beg; t < s_end; ++t) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(t, hk),
                                                all_qq[gr][0], all_qq[gr][1], all_qq[gr][2], all_qq[gr][3],
                                                all_dq[gr][0], all_dq[gr][1], all_dq[gr][2], all_dq[gr][3],
                                                sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > pt.m[q]) {
                                    const float rs = fast_exp_neg(pt.m[q] - sc[q]);
                                    pt.se[q] = pt.se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) pt.acc[q][i] *= rs;
                                    pt.m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > pt.m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - pt.m[q]);
                                    pt.se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (kv.v_q4) accum_q4_0_v_4q(nb_d, pt.acc[0], pt.acc[1], pt.acc[2], pt.acc[3], kv.v4_ptr(t, hk), w[0], w[1], w[2], w[3]);
                            else         accum_q8_0_v_4q(nb_d, pt.acc[0], pt.acc[1], pt.acc[2], pt.acc[3], kv.v_ptr(t, hk),  w[0], w[1], w[2], w[3]);
                        }
                    }
                });
                // Exact online Flash-Decoding log-sum-exp merge across the 2 KV splits!
                for (int gr = 0; gr < n_groups; ++gr) {
                    const int hbase = gr * 4;
                    const auto & p0 = parts[static_cast<size_t>(gr * 2 + 0)];
                    const auto & p1 = parts[static_cast<size_t>(gr * 2 + 1)];
                    for (int q = 0; q < 4; ++q) {
                        const float m_max = std::max(p0.m[q], p1.m[q]);
                        const float s0 = (p0.se[q] > 0.0f) ? fast_exp_neg(p0.m[q] - m_max) : 0.0f;
                        const float s1 = (p1.se[q] > 0.0f) ? fast_exp_neg(p1.m[q] - m_max) : 0.0f;
                        const float inv_e = 1.0f / std::max(p0.se[q] * s0 + p1.se[q] * s1, 1e-12f);
                        const float c0 = s0 * inv_e;
                        const float c1 = s1 * inv_e;
                        float * oh = attn_out_.data() + (hbase + q) * dh;
                        const float * gh = all_gh[gr][q];
#if defined(__aarch64__)
                        const float32x4_t vc0 = vdupq_n_f32(c0), vc1 = vdupq_n_f32(c1);
                        for (int i = 0; i < dh; i += 4) {
                            const float32x4_t m = vfmaq_f32(vmulq_f32(vld1q_f32(p0.acc[q] + i), vc0), vld1q_f32(p1.acc[q] + i), vc1);
                            vst1q_f32(oh + i, vmulq_f32(m, neon_sigmoid_f32x4(vld1q_f32(gh + i))));
                        }
#else
                        for (int i = 0; i < dh; ++i) oh[i] = (p0.acc[q][i] * c0 + p1.acc[q][i] * c1) * sigmoid_f(gh[i]);
#endif
                    }
                }
            } else {
            pool_->parallel_steal(n_groups, 1, [&](int g0, int g1) {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                alignas(64) float acc[4][256];
                for (int gr = g0; gr < g1; ++gr) {
                    const int hbase = gr * 4;
                    const int hk = hbase / gqa;
                    const float * gh[4];
                    for (int q = 0; q < 4; ++q) {
                        float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                        gh[q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                            qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                        }
                        quantize_q8_0(qh, qq[q], dh);
                        for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                        std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                    }
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int t = 0; t < seq_len; ++t) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(t, hk), qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (kv.v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v4_ptr(t, hk), w[0], w[1], w[2], w[3]);
                        else         accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v_ptr(t, hk),  w[0], w[1], w[2], w[3]);
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        float * oh = attn_out_.data() + (hbase + q) * dh;
#if defined(__aarch64__)
                        const float32x4_t vi = vdupq_n_f32(inv_e);
                        for (int i = 0; i < dh; i += 4) {
                            vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                        }
#else
                        for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                    }
                }
            });
            }
        } else {
            pool_->parallel_steal(nh, 2, [&](int h0, int h1) {
                std::vector<float> acc(dh);
                for (int h = h0; h < h1; ++h) {
                    float * qh = attn_q_full_.data() + h * (2 * dh);
                    const float * gh = qh + dh;
                    rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                        qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                    }
                    const int hk = h / gqa;
                    float m = -1e30f, se = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    auto attend_t1 = [&](int t) {
                        const float sc = dot_q8_0_f32_1r(dh, kv.k_ptr(t, hk), qh) * scale;
                        float w = 0.0f;
                        if (sc > m) {
                            const float rs = fast_exp_neg(m - sc);
                            se = se * rs + 1.0f;
                            for (int i = 0; i < dh; ++i) acc[i] *= rs;
                            m = sc; w = 1.0f;
                        } else if (sc > m - 14.0f) {
                            w = fast_exp_neg(sc - m);
                            se += w;
                        }
                        if (w > 0.0f) {
                            if (kv.v_q4) accum_q4_0_v(acc.data(), kv.v4_ptr(t, hk), dh, w);
                            else         accum_q8_0_v(acc.data(), kv.v_ptr(t, hk),  dh, w);
                        }
                    };
                    if (use_binkv_sparse) {
                        static thread_local std::vector<int> tl_sel1;
                        static thread_local BinKvQueryQ8 qb1;
                        binkv_encode_query_q8(qh, dh, qb1, opts_.kv_binkv_q4);
                        if (binkv_select_topk_tokens(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk), qb1,
                                                     kv.binkv.n_words, seq_len, opts_.kv_sparse_k, tl_sel1)) {
                            for (int t : tl_sel1) attend_t1(t);
                        } else {
                            for (int t = 0; t < seq_len; ++t) attend_t1(t);
                        }
                    } else if (use_qsa_sparse) {
                        const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                        for (int blk : qsa_sel_blocks_) {
                            const int t0 = blk * KvCacheQ8::kQsaBlk;
                            for (int dt = 0; dt < KvCacheQ8::kQsaBlk; ++dt) attend_t1(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) attend_t1(t);
                    } else {
                        for (int t = 0; t < seq_len; ++t) attend_t1(t);
                    }
                    const float inv_e = 1.0f / std::max(se, 1e-12f);
                    float * oh = attn_out_.data() + h * dh;
                    for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
                }
            });
        }

        if (tarkh_mode_) {
            ly.f_wo.matvec_f32(attn_out_.data(), out, pool_);
        } else {
            matvec_parallel(*ly.wo, attn_out_.data(), out);
        }
        if (ly.lora_wo.enabled()) apply_dense_lora(ly.lora_wo, attn_out_.data(), nullptr, nh * dh, out, cfg_.n_embd);
    }

    void compute_imrope_cs(const MropePos & mp, int half, float * ct, float * st) const {
        const int sec_h = 3 * cfg_.mrope_sections[1];
        const int sec_w = 3 * cfg_.mrope_sections[2];
        for (int i = 0; i < half; ++i) {
            int32_t p_dim = mp.t;
            if ((i % 3) == 1 && i < sec_h)      p_dim = mp.h;
            else if ((i % 3) == 2 && i < sec_w) p_dim = mp.w;
            const float ang = static_cast<float>(p_dim) * rope_inv_freq_[i];
            ct[i] = std::cos(ang);
            st[i] = std::sin(ang);
        }
    }

    // Wave 8 Batched Full GQA Attention: Zero-Malloc ba_ + Fused QKV + Online GQA-4x SDOT FlashAttention + K8V4 + 3D IMRoPE!
    void run_full_attn_batch(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b,
                             const MropePos * chunk_mrope = nullptr, bool exact_last_tok = true) {
        const int H = cfg_.n_embd;
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int nrot = cfg_.n_rot;
        const int half = nrot / 2;
        const int q_dim = nh * dh * 2;
        const int kv_dim = nkv * dh;
        const int o_dim = nh * dh;
        const int kv_idx = full_attn_idx_[l];
        auto & kv = kv_caches_[kv_idx];

        float * q_b    = ba_.q_b.data();
        float * k_b    = ba_.k_b.data();
        float * v_b    = ba_.v_b.data();
        float * aout_b = ba_.aout_b.data();
        float * c_all  = ba_.c_all.data();
        float * s_all  = ba_.s_all.data();

        const bool pdet = (opts_.profile_detail && spec_recording_);
        using PClk = std::chrono::steady_clock;
        auto tf0 = pdet ? PClk::now() : PClk::time_point{};
        const float * qnw = nullptr;
        const float * knw = nullptr;
        int tarkh_a8_n = 0;
        if (tarkh_mode_) {
            // Tarkh v2.1 L1: Single-quantization + single-barrier fused Q+K+V dispatch (-20 barriers/rd!)
            const bool can_fuse_qkv = pool_ && pool_->n_threads() > 1 &&
                !(B >= 32 && ly.f_wq.vk_prefill) &&
                ly.f_wq.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wk.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wv.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_wq.tvq.rot_out <= 1 && ly.f_wk.tvq.rot_out <= 1 && ly.f_wv.tvq.rot_out <= 1 &&
                (ly.f_wq.N & 3) == 0 && (ly.f_wk.N & 3) == 0 && (ly.f_wv.N & 3) == 0;
            if (can_fuse_qkv) {
                const qc::tarkh::QuantInputA8 * xqs_q = tarkh_get_a8_batch(ly.f_wq, B, cur_b, H, tarkh_a8_n);
                const qc::tarkh::QuantInputA8 * xqs_k = tarkh_get_a8_batch(ly.f_wk, B, cur_b, H, tarkh_a8_n);
                const qc::tarkh::QuantInputA8 * xqs_v = tarkh_get_a8_batch(ly.f_wv, B, cur_b, H, tarkh_a8_n);
                float * yq_stack[64], * yk_stack[64], * yv_stack[64];
                std::vector<float *> yq_heap, yk_heap, yv_heap;
                float ** yq = yq_stack, ** yk = yk_stack, ** yv = yv_stack;
                if (B > 64) {
                    yq_heap.resize(static_cast<size_t>(B));
                    yk_heap.resize(static_cast<size_t>(B));
                    yv_heap.resize(static_cast<size_t>(B));
                    yq = yq_heap.data(); yk = yk_heap.data(); yv = yv_heap.data();
                }
                for (int t = 0; t < B; ++t) {
                    yq[t] = q_b + static_cast<size_t>(t) * q_dim;
                    yk[t] = k_b + static_cast<size_t>(t) * kv_dim;
                    yv[t] = v_b + static_cast<size_t>(t) * kv_dim;
                }
                qc::tarkh::TvqPreparedBatch pq, pk, pv;
                pq.prepare(ly.f_wq.tvq, xqs_q, B);
                pk.prepare(ly.f_wk.tvq, xqs_k, B);
                pv.prepare(ly.f_wv.tvq, xqs_v, B);
                const int uq = ly.f_wq.N / 4;
                const int uk = ly.f_wk.N / 4;
                const int uv = ly.f_wv.N / 4;
                const int total_u = uq + uk + uv;
                const int grain = std::max(4, total_u / (pool_->n_threads() * 8));
                pool_->parallel_steal(total_u, grain, [&](int i0, int i1) {
                    const int q0 = std::max(0, i0), q1 = std::min(uq, i1);
                    if (q1 > q0) pq.eval_rows(ly.f_wq.tvq, q0 * 4, q1 * 4, yq);
                    const int k0 = std::max(0, i0 - uq), k1 = std::min(uk, i1 - uq);
                    if (k1 > k0) pk.eval_rows(ly.f_wk.tvq, k0 * 4, k1 * 4, yk);
                    const int v0 = std::max(0, i0 - uq - uk), v1 = std::min(uv, i1 - uq - uk);
                    if (v1 > v0) pv.eval_rows(ly.f_wv.tvq, v0 * 4, v1 * 4, yv);
                });
            } else {
                tarkh_proj_batch(ly.f_wq, B, cur_b, H, q_b, q_dim,  tarkh_a8_n);
                tarkh_proj_batch(ly.f_wk, B, cur_b, H, k_b, kv_dim, tarkh_a8_n);
                tarkh_proj_batch(ly.f_wv, B, cur_b, H, v_b, kv_dim, tarkh_a8_n);
            }
            qnw = ly.f_q_norm.data();
            knw = ly.f_k_norm.data();
        } else {
            matvec_batch_qkv_fused(*ly.wq, *ly.wk, *ly.wv, B, cur_b, H, q_b, q_dim, k_b, kv_dim, v_b, kv_dim);
            qnw = reinterpret_cast<const float *>(ly.q_norm->data);
            knw = reinterpret_cast<const float *>(ly.k_norm->data);
        }
        if (ly.lora_wq.enabled() || ly.lora_wk.enabled() || ly.lora_wv.enabled()) {
            for (int t = 0; t < B; ++t) {
                const float * xt = cur_b + static_cast<size_t>(t) * H;
                if (ly.lora_wq.enabled()) apply_dense_lora(ly.lora_wq, xt, nullptr, H, q_b + static_cast<size_t>(t) * q_dim, q_dim);
                if (ly.lora_wk.enabled()) apply_dense_lora(ly.lora_wk, xt, nullptr, H, k_b + static_cast<size_t>(t) * kv_dim, kv_dim);
                if (ly.lora_wv.enabled()) apply_dense_lora(ly.lora_wv, xt, nullptr, H, v_b + static_cast<size_t>(t) * kv_dim, kv_dim);
            }
        }
        auto tf1 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_fa_proj_ms += std::chrono::duration<double, std::milli>(tf1 - tf0).count();
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;

        // 1. Precompute cos/sin for all B positions (3D IMRoPE if multimodal, else 1D depth/linear rope_pos_) & populate KV cache at slot pos_+t
        const bool is_tree = spec_tree_mode_;
        for (int t = 0; t < B; ++t) {
            const int kv_slot = pos_ + t;
            float * ct = c_all + static_cast<size_t>(t) * half;
            float * st = s_all + static_cast<size_t>(t) * half;
            if (chunk_mrope) {
                compute_imrope_cs(chunk_mrope[t], half, ct, st);
            } else {
                const int rope_p = is_tree ? (rope_pos_ + tree_depth_[t]) : (rope_pos_ + t);
                for (int i = 0; i < half; ++i) {
                    const float ang = static_cast<float>(rope_p) * rope_inv_freq_[i];
                    ct[i] = std::cos(ang);
                    st[i] = std::sin(ang);
                }
            }
            if (use_paged_kv_) kv_paged_.ensure_slot(kv_idx, kv_slot);
            const int32_t mf_write_slot = use_mflash_kv_ ? kv_mflash_.prepare_write_token(kv_idx, kv_slot) : -1;
            for (int hk = 0; hk < nkv; ++hk) {
                float * kh = k_b + static_cast<size_t>(t) * kv_dim + hk * dh;
                rmsnorm_1d(kh, knw, kh, dh, cfg_.rms_eps);
                for (int i = 0; i < half; ++i) {
                    const float x0 = kh[i], x1 = kh[i + half];
                    kh[i]        = x0 * ct[i] - x1 * st[i];
                    kh[i + half] = x0 * st[i] + x1 * ct[i];
                }
                const float * vh = v_b + static_cast<size_t>(t) * kv_dim + hk * dh;
                if (use_paged_kv_) {
                    kv_paged_.write_kv(kv_idx, kv_slot, hk, kh, vh);
                } else if (use_mflash_kv_) {
                    kv_mflash_.write_kv_in_slot(kv_idx, mf_write_slot, kv_slot, hk, kh, vh);
                } else {
                    quantize_q8_0(kh, kv.k_ptr(kv_slot, hk), dh);
                    if (kv.v_q4) quantize_q4_0(vh, kv.v4_ptr(kv_slot, hk), dh);
                    else         quantize_q8_0(vh, kv.v_ptr(kv_slot, hk),  dh);
                }
                if (kv.binkv.enabled()) {
                    kv.binkv.encode_and_store(kv_slot, hk, kh);
                }
            }
        }

        // v1.3: Native Qwen4 40-Tensor QSA Indexer batch key update & block selection!
        bool batch_has_qsa = false;
        if (kv.sparse_idx) {
            if (tarkh_mode_ && ly.f_has_indexer) {
                const int idx_stride = ly.f_idx_qk_proj.N;
                const size_t need = static_cast<size_t>(B) * static_cast<size_t>(idx_stride);
                if (tarkh_idx_qk_b_.size() < need) tarkh_idx_qk_b_.resize(need);
                tarkh_proj_batch(ly.f_idx_qk_proj, B, cur_b, H, tarkh_idx_qk_b_.data(), idx_stride, tarkh_a8_n);
                for (int t = 0; t < B; ++t) {
                    const float * k_idx_t = tarkh_idx_qk_b_.data() + static_cast<size_t>(t) * idx_stride + 4 * KvCacheQ8::kQsaDim;
                    quantize_q8_0(k_idx_t, kv.idx_raw_ptr(pos_ + t), KvCacheQ8::kQsaDim);
                }
                if (!is_tree) {
                    int p_start = pos_;
                    while ((p_start & 3) != 3) ++p_start;
                    for (int p = p_start; p < pos_ + B; p += 4) update_qsa_k_window(kv, ly, p);
                }
                const int k_req_blks = std::max(1, (opts_.kv_sparse_k + KvCacheQ8::kQsaBlk - 1) / KvCacheQ8::kQsaBlk);
                const int max_blocks = (is_tree ? pos_ : (pos_ + B)) / KvCacheQ8::kQsaBlk;
                if (max_blocks > KvCacheQ8::kQsaSink + KvCacheQ8::kQsaLocal + k_req_blks) {
                    if (static_cast<int>(b_qsa_sel_.size()) < B) b_qsa_sel_.resize(static_cast<size_t>(B));
                    b_qsa_active_.assign(static_cast<size_t>(B), 0u);
                    pool_->parallel_steal(B, 1, [&](int t0, int t1) {
                        static thread_local std::vector<uint32_t> tl_pk;
                        for (int t = t0; t < t1; ++t) {
                            const int seq_len = is_tree ? pos_ : (pos_ + t + 1);
                            const float * q_idx_t = tarkh_idx_qk_b_.data() + static_cast<size_t>(t) * idx_stride;
                            if (select_qsa_blocks(kv, ly, q_idx_t,
                                                  seq_len, c_all + static_cast<size_t>(t) * half,
                                                  s_all + static_cast<size_t>(t) * half,
                                                  tl_pk, b_qsa_sel_[t], /*use_pool=*/false)) {
                                b_qsa_active_[t] = 1u;
                            }
                        }
                    });
                    batch_has_qsa = true;
                }
            } else if (!tarkh_mode_ && ly.idx_k_proj && ly.idx_q_proj) {
                std::vector<float> k_idx_b(static_cast<size_t>(B) * KvCacheQ8::kQsaDim);
                matvec_batch_parallel(*ly.idx_k_proj, B, cur_b, H, k_idx_b.data(), KvCacheQ8::kQsaDim);
                for (int t = 0; t < B; ++t) {
                    quantize_q8_0(k_idx_b.data() + static_cast<size_t>(t) * KvCacheQ8::kQsaDim,
                                  kv.idx_raw_ptr(pos_ + t), KvCacheQ8::kQsaDim);
                }
                if (!is_tree) {
                    int p_start = pos_;
                    while ((p_start & 3) != 3) ++p_start;
                    for (int p = p_start; p < pos_ + B; p += 4) update_qsa_k_window(kv, ly, p);
                }
                const int k_req_blks = std::max(1, (opts_.kv_sparse_k + KvCacheQ8::kQsaBlk - 1) / KvCacheQ8::kQsaBlk);
                const int max_blocks = (is_tree ? pos_ : (pos_ + B)) / KvCacheQ8::kQsaBlk;
                if (max_blocks > KvCacheQ8::kQsaSink + KvCacheQ8::kQsaLocal + k_req_blks) {
                    std::vector<float> q_idx_b(static_cast<size_t>(B) * 4 * KvCacheQ8::kQsaDim);
                    matvec_batch_parallel(*ly.idx_q_proj, B, cur_b, H, q_idx_b.data(), 4 * KvCacheQ8::kQsaDim);
                    if (static_cast<int>(b_qsa_sel_.size()) < B) b_qsa_sel_.resize(static_cast<size_t>(B));
                    b_qsa_active_.assign(static_cast<size_t>(B), 0u);
                    pool_->parallel_steal(B, 1, [&](int t0, int t1) {
                        static thread_local std::vector<uint32_t> tl_pk;
                        for (int t = t0; t < t1; ++t) {
                            const int seq_len = is_tree ? pos_ : (pos_ + t + 1);
                            if (select_qsa_blocks(kv, ly, q_idx_b.data() + static_cast<size_t>(t) * 4 * KvCacheQ8::kQsaDim,
                                                  seq_len, c_all + static_cast<size_t>(t) * half,
                                                  s_all + static_cast<size_t>(t) * half,
                                                  tl_pk, b_qsa_sel_[t], /*use_pool=*/false)) {
                                b_qsa_active_[t] = 1u;
                            }
                        }
                    });
                    batch_has_qsa = true;
                }
            }
        }

        // 2. Online Single-Pass Fused GQA-4x SDOT FlashAttention across all B causal/tree tokens (Tiled-8Q prefill / BinKV-Blk16 / BinKV / QSA!)
        const bool has_binkv_sparse = kv.binkv.enabled() && opts_.kv_sparse_k > 0;
        const bool can_gqa4 = ((gqa & 3) == 0 && dh <= 256);
        const bool use_binkv_spec_blk = has_binkv_sparse && !is_tree && can_gqa4 &&
                                        (B >= 2 && B <= 16) && (spec_recording_ || B < 16) &&
                                        (pos_ > std::max(opts_.kv_sparse_k + 300, kBinKvSink + kBinKvLocal + opts_.kv_sparse_k));
        const bool use_binkv_prefill = (has_binkv_sparse && !is_tree && B >= 16 && can_gqa4 &&
                                        (pos_ + B) > (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k)) || use_binkv_spec_blk;
        const bool use_binkv_batch = has_binkv_sparse && !use_binkv_prefill && (is_tree || B < 16);
        if (use_binkv_prefill) {
            // Pre-apply Q-norm + partial NeoX RoPE once across all B tokens before Block-16 BinKV selection
            pool_->parallel_steal(B, 2, [&](int t0_r, int t1_r) {
                for (int t = t0_r; t < t1_r; ++t) {
                    const float * ct = c_all + static_cast<size_t>(t) * half;
                    const float * st = s_all + static_cast<size_t>(t) * half;
                    float * qt_base = q_b + static_cast<size_t>(t) * q_dim;
                    for (int h = 0; h < nh; ++h) {
                        float * qh = qt_base + static_cast<size_t>(h) * (2 * dh);
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * ct[i] - x1 * st[i];
                            qh[i + half] = x0 * st[i] + x1 * ct[i];
                        }
                    }
                }
            });
            // Upgrade #4: Stage 1 — Block-16 KV-Head-Shared TARKH-BinKV Prefill Selection (32x fewer calls on Qwen4!)
            const int n_bk_blocks = (B + kBinKvPrefillBlk - 1) / kBinKvPrefillBlk;
            const int n_slots = n_bk_blocks * nkv;
            if (static_cast<int>(b_binkv_sel_.size()) < n_slots) {
                b_binkv_sel_.resize(static_cast<size_t>(n_slots));
            }
            b_binkv_active_.assign(static_cast<size_t>(n_slots), 0u);
            const int bnw = kv.binkv.n_words;
            const bool use_inner_pool = (pool_ != nullptr && pool_->n_threads() > n_slots && pos_ >= 4096);
            auto run_bk_sel = [&](int task0, int task1, ThreadPool * inner_p) {
                for (int task = task0; task < task1; ++task) {
                    const int blk_i = task / nkv;
                    const int hk    = task % nkv;
                    const int t0    = blk_i * kBinKvPrefillBlk;
                    const int t1    = std::min(B, t0 + kBinKvPrefillBlk);
                    const int nb_b  = t1 - t0;
                    const int bk_len_block = pos_ + t0;
                    const int h_kv_base = hk * gqa;
                    auto q_ptr = [&](int dt, int g) -> const float * {
                        return q_b + static_cast<size_t>(t0 + dt) * q_dim + static_cast<size_t>(h_kv_base + g) * (2 * dh);
                    };
                    if (binkv_select_block_prefill(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk), q_ptr,
                                                   nb_b, gqa, dh, bnw, bk_len_block,
                                                   opts_.kv_sparse_k, opts_.kv_binkv_q4,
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
        if (use_mflash_kv_) {
            run_full_attn_batch_mflash(kv_idx, B, q_b, aout_b, c_all, s_all, qnw,
                                       is_tree, batch_has_qsa, use_binkv_prefill,
                                       use_binkv_spec_blk, use_binkv_batch, exact_last_tok);
        } else if (use_paged_kv_) {
            if (can_gqa4) {
                const int n_groups = nh / 4;
                pool_->parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                    alignas(64) BlockQ8_0 qq[4][8];
                    float dq[4][8];
                    alignas(64) float acc[4][256];
                    static thread_local std::vector<int> tl_sel;
                    const int bnw = kv.binkv.n_words;
                    for (int idx = idx0; idx < idx1; ++idx) {
                        const int t  = idx / n_groups;
                        const int gr = idx % n_groups;
                        const int hbase = gr * 4;
                        const int hk = hbase / gqa;
                        const int p = pos_ + t;
                        const float * ct = c_all + static_cast<size_t>(t) * half;
                        const float * st = s_all + static_cast<size_t>(t) * half;
                        const float * gh[4];
                        static thread_local BinKvQueryQ8 q_bk[4];
                        const int bk_len = is_tree ? pos_ : (p + 1);
                        const bool do_bk_exact_last = use_binkv_prefill && !use_binkv_spec_blk && exact_last_tok && (t == B - 1) &&
                                                      (bk_len > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k);
                        const bool do_bk = (use_binkv_batch && (bk_len > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k)) || do_bk_exact_last;
                        for (int q = 0; q < 4; ++q) {
                            float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                            gh[q] = qh + dh;
                            if (!use_binkv_prefill) {
                                rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                                for (int i = 0; i < half; ++i) {
                                    const float x0 = qh[i], x1 = qh[i + half];
                                    qh[i]        = x0 * ct[i] - x1 * st[i];
                                    qh[i + half] = x0 * st[i] + x1 * ct[i];
                                }
                            }
                            if (do_bk) binkv_encode_query_q8(qh, dh, q_bk[q], opts_.kv_binkv_q4);
                            quantize_q8_0(qh, qq[q], dh);
                            for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                            std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        }
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        auto attend_slot = [&](int s) {
                            const int pg = s >> PagedKvStore::kPageShift;
                            const bool is_q4 = kv_paged_.is_page_q4(kv_idx, pg);
                            float sc[4];
                            if (!is_q4) {
                                dot_q8_0_q8_0_nb_4q(nb_d, kv_paged_.k_ptr(kv_idx, s, hk), qq[0], qq[1], qq[2], qq[3],
                                                    dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                            } else {
                                const BlockQ4_0 * kp4 = kv_paged_.k_ptr_q4(kv_idx, s, hk);
                                for (int q = 0; q < 4; ++q) sc[q] = dot_q4_0_q8_0_1r(dh, kp4, qq[q]) * scale;
                            }
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (!is_q4) accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_paged_.v_ptr(kv_idx, s, hk), w[0], w[1], w[2], w[3]);
                            else        accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv_paged_.v_ptr_q4(kv_idx, s, hk), w[0], w[1], w[2], w[3]);
                        };
                        if (is_tree) {
                            if (do_bk && binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                        q_bk, 4, dh, bnw, pos_, opts_.kv_sparse_k, tl_sel)) {
                                for (int s : tl_sel) attend_slot(s);
                            } else if (batch_has_qsa && b_qsa_active_[t] != 0u) {
                                const int tail_start = (pos_ / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                                for (int blk : b_qsa_sel_[t]) {
                                    const int s0 = blk * KvCacheQ8::kQsaBlk;
                                    for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot(s0 + ds);
                                }
                                for (int s = tail_start; s < pos_; ++s) attend_slot(s);
                            } else {
                                for (int s = 0; s < pos_; ++s) attend_slot(s);
                            }
                            const int alen = tree_anc_len_[t];
                            const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                            for (int ai = 0; ai < alen; ++ai) attend_slot(pos_ + ancs[ai]);
                        } else if (do_bk && binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                           q_bk, 4, dh, bnw, p + 1, opts_.kv_sparse_k, tl_sel)) {
                            for (int s : tl_sel) attend_slot(s);
                        } else if (use_binkv_prefill && b_binkv_active_[static_cast<size_t>((t / kBinKvPrefillBlk) * nkv + hk)] != 0u) {
                            const int blk_i = t / kBinKvPrefillBlk;
                            const int bk_slot = blk_i * nkv + hk;
                            for (int s : b_binkv_sel_[static_cast<size_t>(bk_slot)]) attend_slot(s);
                            const int s_intra_beg = pos_ + blk_i * kBinKvPrefillBlk;
                            for (int s = s_intra_beg; s <= p; ++s) attend_slot(s);
                        } else if (batch_has_qsa && b_qsa_active_[t] != 0u) {
                            const int seq_len = p + 1;
                            const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                            for (int blk : b_qsa_sel_[t]) {
                                const int s0 = blk * KvCacheQ8::kQsaBlk;
                                for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot(s0 + ds);
                            }
                            for (int s = tail_start; s < seq_len; ++s) attend_slot(s);
                        } else {
                            const int seq_len = p + 1;
                            for (int s = 0; s < seq_len; ++s) attend_slot(s);
                        }
                        for (int q = 0; q < 4; ++q) {
                            const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                            float * oh = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
#if defined(__aarch64__)
                            const float32x4_t vi = vdupq_n_f32(inv_e);
                            for (int i = 0; i < dh; i += 4) {
                                vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                            }
#else
                            for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                        }
                    }
                });
            } else {
                pool_->parallel_steal(nh, 2, [&](int h0, int h1) {
                    std::vector<float> acc(dh);
                    std::vector<BlockQ8_0> qq(static_cast<size_t>(nb_d));
                    for (int h = h0; h < h1; ++h) {
                        const int hk = h / gqa;
                        for (int t = 0; t < B; ++t) {
                            const int p = pos_ + t;
                            const float * ct = c_all + static_cast<size_t>(t) * half;
                            const float * st = s_all + static_cast<size_t>(t) * half;
                            float * qh = q_b + static_cast<size_t>(t) * q_dim + h * (2 * dh);
                            const float * gh = qh + dh;
                            rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                            for (int i = 0; i < half; ++i) {
                                const float x0 = qh[i], x1 = qh[i + half];
                                qh[i]        = x0 * ct[i] - x1 * st[i];
                                qh[i + half] = x0 * st[i] + x1 * ct[i];
                            }
                            quantize_q8_0(qh, qq.data(), dh);
                            float m = -1e30f, se = 0.0f;
                            std::fill(acc.begin(), acc.end(), 0.0f);
                            auto attend_slot1 = [&](int s) {
                                const int pg = s >> PagedKvStore::kPageShift;
                                const bool is_q4 = kv_paged_.is_page_q4(kv_idx, pg);
                                const float sc = is_q4
                                    ? (dot_q4_0_q8_0_1r(dh, kv_paged_.k_ptr_q4(kv_idx, s, hk), qq.data()) * scale)
                                    : (dot_q8_0_f32_1r(dh, kv_paged_.k_ptr(kv_idx, s, hk), qh) * scale);
                                float w = 0.0f;
                                if (sc > m) {
                                    const float rs = fast_exp_neg(m - sc);
                                    se = se * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) acc[i] *= rs;
                                    m = sc; w = 1.0f;
                                } else if (sc > m - 14.0f) {
                                    w = fast_exp_neg(sc - m);
                                    se += w;
                                }
                                if (w > 0.0f) {
                                    if (is_q4) accum_q4_0_v(acc.data(), kv_paged_.v_ptr_q4(kv_idx, s, hk), dh, w);
                                    else       accum_q8_0_v(acc.data(), kv_paged_.v_ptr(kv_idx, s, hk),    dh, w);
                                }
                            };
                            if (is_tree) {
                                static thread_local std::vector<int> tl_sel1;
                                static thread_local BinKvQueryQ8 qb1;
                                bool did_bk = false;
                                if (use_binkv_batch && pos_ > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k) {
                                    binkv_encode_query_q8(qh, dh, qb1, opts_.kv_binkv_q4);
                                    did_bk = binkv_select_topk_tokens(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                      qb1, kv.binkv.n_words, pos_, opts_.kv_sparse_k, tl_sel1);
                                }
                                if (did_bk) {
                                    for (int s : tl_sel1) attend_slot1(s);
                                } else if (batch_has_qsa && b_qsa_active_[t] != 0u) {
                                    const int tail_start = (pos_ / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                                    for (int blk : b_qsa_sel_[t]) {
                                        const int s0 = blk * KvCacheQ8::kQsaBlk;
                                        for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot1(s0 + ds);
                                    }
                                    for (int s = tail_start; s < pos_; ++s) attend_slot1(s);
                                } else {
                                    for (int s = 0; s < pos_; ++s) attend_slot1(s);
                                }
                                const int alen = tree_anc_len_[t];
                                const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                                for (int ai = 0; ai < alen; ++ai) attend_slot1(pos_ + ancs[ai]);
                            } else if (use_binkv_batch && (p + 1) > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k) {
                                static thread_local std::vector<int> tl_sel1;
                                static thread_local BinKvQueryQ8 qb1;
                                binkv_encode_query_q8(qh, dh, qb1, opts_.kv_binkv_q4);
                                if (binkv_select_topk_tokens(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                             qb1, kv.binkv.n_words, p + 1, opts_.kv_sparse_k, tl_sel1)) {
                                    for (int s : tl_sel1) attend_slot1(s);
                                } else {
                                    for (int s = 0; s <= p; ++s) attend_slot1(s);
                                }
                            } else if (batch_has_qsa && b_qsa_active_[t] != 0u) {
                                const int seq_len = p + 1;
                                const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                                for (int blk : b_qsa_sel_[t]) {
                                    const int s0 = blk * KvCacheQ8::kQsaBlk;
                                    for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot1(s0 + ds);
                                }
                                for (int s = tail_start; s < seq_len; ++s) attend_slot1(s);
                            } else {
                                const int seq_len = p + 1;
                                for (int s = 0; s < seq_len; ++s) attend_slot1(s);
                            }
                            const float inv_e = 1.0f / std::max(se, 1e-12f);
                            float * oh = aout_b + static_cast<size_t>(t) * o_dim + h * dh;
                            for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
                        }
                    }
                });
            }
        } else if (can_gqa4) {
            const int n_groups = nh / 4;
            if (B >= 8 && !is_tree && !batch_has_qsa && !use_binkv_batch && !use_binkv_prefill) {
                // Upgrade 3: Tiled-8Q (kBR = 8) Exact Prefill FlashAttention (8x less KV DRAM traffic, 0-ULP bit-exact!)
                constexpr int kBR = 8;
                const int n_t_tiles = (B + kBR - 1) / kBR;
                pool_->parallel_steal(n_t_tiles * n_groups, 1, [&](int idx0, int idx1) {
                    alignas(64) BlockQ8_0 qq[kBR][4][8];
                    float dq[kBR][4][8];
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
                        const int hk     = hbase / gqa;
                        for (int dt = 0; dt < nb; ++dt) {
                            const int t = t_base + dt;
                            const float * ct = c_all + static_cast<size_t>(t) * half;
                            const float * st = s_all + static_cast<size_t>(t) * half;
                            for (int q = 0; q < 4; ++q) {
                                float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                                gh[dt][q] = qh + dh;
                                rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                                for (int i = 0; i < half; ++i) {
                                    const float x0 = qh[i], x1 = qh[i + half];
                                    qh[i]        = x0 * ct[i] - x1 * st[i];
                                    qh[i + half] = x0 * st[i] + x1 * ct[i];
                                }
                                quantize_q8_0(qh, qq[dt][q], dh);
                                for (int b = 0; b < nb_d; ++b) dq[dt][q][b] = fp16_to_fp32(qq[dt][q][b].d) * scale;
                                oh[dt][q] = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
                                std::memset(oh[dt][q], 0, static_cast<size_t>(dh) * sizeof(float));
                                m[dt][q]  = -1e30f;
                                se[dt][q] = 0.0f;
                            }
                        }
                        const int past_end = pos_ + t_base + 1;
                        const int max_s    = pos_ + t_base + nb;
                        auto attend_dt = [&](int dt, const BlockQ8_0 * ks, const BlockQ4_0 * vs4, const BlockQ8_0 * vs8) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, ks, qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3], sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[dt][q]) {
                                    const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                    se[dt][q] = se[dt][q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) oh[dt][q][i] *= rs;
                                    m[dt][q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[dt][q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[dt][q]);
                                    se[dt][q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (kv.v_q4) accum_q4_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs4, w[0], w[1], w[2], w[3]);
                            else         accum_q8_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs8, w[0], w[1], w[2], w[3]);
                        };
                        for (int s = 0; s < past_end; ++s) {
                            const BlockQ8_0 * ks  = kv.k_ptr(s, hk);
                            const BlockQ4_0 * vs4 = kv.v_q4 ? kv.v4_ptr(s, hk) : nullptr;
                            const BlockQ8_0 * vs8 = kv.v_q4 ? nullptr : kv.v_ptr(s, hk);
                            for (int dt = 0; dt < nb; ++dt) attend_dt(dt, ks, vs4, vs8);
                        }
                        for (int s = past_end; s < max_s; ++s) {
                            const BlockQ8_0 * ks  = kv.k_ptr(s, hk);
                            const BlockQ4_0 * vs4 = kv.v_q4 ? kv.v4_ptr(s, hk) : nullptr;
                            const BlockQ8_0 * vs8 = kv.v_q4 ? nullptr : kv.v_ptr(s, hk);
                            const int dt_start = s - (pos_ + t_base);
                            for (int dt = dt_start; dt < nb; ++dt) attend_dt(dt, ks, vs4, vs8);
                        }
                        for (int dt = 0; dt < nb; ++dt) {
                            for (int q = 0; q < 4; ++q) {
                                const float inv_e = 1.0f / std::max(se[dt][q], 1e-12f);
                                float * out_p = oh[dt][q];
#if defined(__aarch64__)
                                const float32x4_t vi = vdupq_n_f32(inv_e);
                                for (int i = 0; i < dh; i += 4) {
                                    vst1q_f32(out_p + i, vmulq_f32(vmulq_f32(vld1q_f32(out_p + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[dt][q] + i))));
                                }
#else
                                for (int i = 0; i < dh; ++i) out_p[i] = out_p[i] * inv_e * sigmoid_f(gh[dt][q][i]);
#endif
                            }
                        }
                    }
                });
            } else if (use_binkv_prefill) {
                // Upgrade #4: Block-16 KV-Head-Shared TARKH-BinKV Prefill + Tiled-8Q Q8_0/K8V4 FlashAttention!
                // Eliminates O(S^2) full-attention prefill: 32x fewer BinKV calls + 8x KV reuse,
                // plus 100% exact per-token BinKV on the final answer-generating prompt token (t == B - 1)!
                constexpr int kBR = 8;
                static_assert((kBinKvPrefillBlk % kBR) == 0, "kBinKvPrefillBlk must be divisible by kBR");
                const int n_t_tiles = (B + kBR - 1) / kBR;
                const int bnw = kv.binkv.n_words;
                pool_->parallel_steal(n_t_tiles * n_groups, 1, [&](int idx0, int idx1) {
                    alignas(64) BlockQ8_0 qq[kBR][4][8];
                    float dq[kBR][4][8];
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
                        const int hk     = hbase / gqa;
                        const int blk_i  = t_base / kBinKvPrefillBlk;
                        const int t0_blk = blk_i * kBinKvPrefillBlk;
                        const int bk_slot = blk_i * nkv + hk;
                        for (int dt = 0; dt < nb; ++dt) {
                            const int t = t_base + dt;
                            for (int q = 0; q < 4; ++q) {
                                // Q-norm + RoPE already applied once before Stage 1!
                                const float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                                gh[dt][q] = qh + dh;
                                quantize_q8_0(qh, qq[dt][q], dh);
                                for (int b = 0; b < nb_d; ++b) dq[dt][q][b] = fp16_to_fp32(qq[dt][q][b].d) * scale;
                                oh[dt][q] = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
                                std::memset(oh[dt][q], 0, static_cast<size_t>(dh) * sizeof(float));
                                m[dt][q]  = -1e30f;
                                se[dt][q] = 0.0f;
                            }
                        }
                        auto attend_dt = [&](int dt, const BlockQ8_0 * ks, const BlockQ4_0 * vs4, const BlockQ8_0 * vs8) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, ks, qq[dt][0], qq[dt][1], qq[dt][2], qq[dt][3],
                                                dq[dt][0], dq[dt][1], dq[dt][2], dq[dt][3], sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[dt][q]) {
                                    const float rs = fast_exp_neg(m[dt][q] - sc[q]);
                                    se[dt][q] = se[dt][q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) oh[dt][q][i] *= rs;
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
                                if (kv.v_q4) accum_q4_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs4, w[0], w[1], w[2], w[3]);
                                else         accum_q8_0_v_4q(nb_d, oh[dt][0], oh[dt][1], oh[dt][2], oh[dt][3], vs8, w[0], w[1], w[2], w[3]);
                            }
                        };
                        const bool do_exact_last = (!use_binkv_spec_blk && exact_last_tok && (t_base + nb == B) &&
                                                    (pos_ + B) > (kBinKvSink + kBinKvLocal + opts_.kv_sparse_k));
                        const int nb_shared = do_exact_last ? (nb - 1) : nb;
                        if (nb_shared > 0) {
                            const int past_end = pos_ + t_base + 1;
                            const int max_s_shared = pos_ + t_base + nb_shared;
                            if (b_binkv_active_[static_cast<size_t>(bk_slot)] != 0u) {
                                const auto & sel_past = b_binkv_sel_[static_cast<size_t>(bk_slot)];
                                for (int s : sel_past) {
                                    const BlockQ8_0 * ks  = kv.k_ptr(s, hk);
                                    const BlockQ4_0 * vs4 = kv.v_q4 ? kv.v4_ptr(s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = kv.v_q4 ? nullptr : kv.v_ptr(s, hk);
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                                const int blk_past_end = pos_ + t0_blk;
                                for (int s = blk_past_end; s < past_end; ++s) {
                                    const BlockQ8_0 * ks  = kv.k_ptr(s, hk);
                                    const BlockQ4_0 * vs4 = kv.v_q4 ? kv.v4_ptr(s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = kv.v_q4 ? nullptr : kv.v_ptr(s, hk);
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                                for (int s = past_end; s < max_s_shared; ++s) {
                                    const BlockQ8_0 * ks  = kv.k_ptr(s, hk);
                                    const BlockQ4_0 * vs4 = kv.v_q4 ? kv.v4_ptr(s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = kv.v_q4 ? nullptr : kv.v_ptr(s, hk);
                                    const int dt_start = s - (pos_ + t_base);
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                            } else {
                                for (int s = 0; s < past_end; ++s) {
                                    const BlockQ8_0 * ks  = kv.k_ptr(s, hk);
                                    const BlockQ4_0 * vs4 = kv.v_q4 ? kv.v4_ptr(s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = kv.v_q4 ? nullptr : kv.v_ptr(s, hk);
                                    for (int dt = 0; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                                for (int s = past_end; s < max_s_shared; ++s) {
                                    const BlockQ8_0 * ks  = kv.k_ptr(s, hk);
                                    const BlockQ4_0 * vs4 = kv.v_q4 ? kv.v4_ptr(s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = kv.v_q4 ? nullptr : kv.v_ptr(s, hk);
                                    const int dt_start = s - (pos_ + t_base);
                                    for (int dt = dt_start; dt < nb_shared; ++dt) attend_dt(dt, ks, vs4, vs8);
                                }
                            }
                        }
                        if (do_exact_last) {
                            const int dt_last = nb - 1;
                            const int t_last = B - 1;
                            const int seq_len_last = pos_ + B;
                            BinKvQueryQ8 q_bk[4];
                            for (int q = 0; q < 4; ++q) {
                                const float * qh = q_b + static_cast<size_t>(t_last) * q_dim + (hbase + q) * (2 * dh);
                                binkv_encode_query_q8(qh, dh, q_bk[q], opts_.kv_binkv_q4);
                            }
                            if (binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                               q_bk, 4, dh, bnw, seq_len_last, opts_.kv_sparse_k, tl_sel_last)) {
                                for (int s : tl_sel_last) {
                                    const BlockQ8_0 * ks  = kv.k_ptr(s, hk);
                                    const BlockQ4_0 * vs4 = kv.v_q4 ? kv.v4_ptr(s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = kv.v_q4 ? nullptr : kv.v_ptr(s, hk);
                                    attend_dt(dt_last, ks, vs4, vs8);
                                }
                            } else {
                                for (int s = 0; s < seq_len_last; ++s) {
                                    const BlockQ8_0 * ks  = kv.k_ptr(s, hk);
                                    const BlockQ4_0 * vs4 = kv.v_q4 ? kv.v4_ptr(s, hk) : nullptr;
                                    const BlockQ8_0 * vs8 = kv.v_q4 ? nullptr : kv.v_ptr(s, hk);
                                    attend_dt(dt_last, ks, vs4, vs8);
                                }
                            }
                        }
                        for (int dt = 0; dt < nb; ++dt) {
                            for (int q = 0; q < 4; ++q) {
                                const float inv_e = 1.0f / std::max(se[dt][q], 1e-12f);
                                float * out_p = oh[dt][q];
#if defined(__aarch64__)
                                const float32x4_t vi = vdupq_n_f32(inv_e);
                                for (int i = 0; i < dh; i += 4) {
                                    vst1q_f32(out_p + i, vmulq_f32(vmulq_f32(vld1q_f32(out_p + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[dt][q] + i))));
                                }
#else
                                for (int i = 0; i < dh; ++i) out_p[i] = out_p[i] * inv_e * sigmoid_f(gh[dt][q][i]);
#endif
                            }
                        }
                    }
                });
            } else {
            pool_->parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                alignas(64) float acc[4][256];
                static thread_local std::vector<int> tl_sel;
                const int bnw = kv.binkv.n_words;
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t  = idx / n_groups;
                    const int gr = idx % n_groups;
                    const int hbase = gr * 4;
                    const int hk = hbase / gqa;
                    const int p = pos_ + t;
                    const float * ct = c_all + static_cast<size_t>(t) * half;
                    const float * st = s_all + static_cast<size_t>(t) * half;
                    const float * gh[4];
                    static thread_local BinKvQueryQ8 q_bk[4];
                    const int bk_len = is_tree ? pos_ : (p + 1);
                    const bool do_bk = use_binkv_batch && (bk_len > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k);
                    for (int q = 0; q < 4; ++q) {
                        float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                        gh[q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * ct[i] - x1 * st[i];
                            qh[i + half] = x0 * st[i] + x1 * ct[i];
                        }
                        if (do_bk) binkv_encode_query_q8(qh, dh, q_bk[q], opts_.kv_binkv_q4);
                        quantize_q8_0(qh, qq[q], dh);
                        for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                        std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                    }
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    auto attend_slot = [&](int s) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(s, hk), qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (kv.v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v4_ptr(s, hk), w[0], w[1], w[2], w[3]);
                        else         accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v_ptr(s, hk),  w[0], w[1], w[2], w[3]);
                    };
                    if (is_tree) {
                        if (do_bk && binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                    q_bk, 4, dh, bnw, pos_, opts_.kv_sparse_k, tl_sel)) {
                            for (int s : tl_sel) attend_slot(s);
                        } else if (batch_has_qsa && b_qsa_active_[t] != 0u) {
                            const int tail_start = (pos_ / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                            for (int blk : b_qsa_sel_[t]) {
                                const int s0 = blk * KvCacheQ8::kQsaBlk;
                                for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot(s0 + ds);
                            }
                            for (int s = tail_start; s < pos_; ++s) attend_slot(s);
                        } else {
                            for (int s = 0; s < pos_; ++s) attend_slot(s);
                        }
                        const int alen = tree_anc_len_[t];
                        const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                        for (int ai = 0; ai < alen; ++ai) attend_slot(pos_ + ancs[ai]);
                    } else if (do_bk && binkv_select_topk_tokens_group(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                       q_bk, 4, dh, bnw, p + 1, opts_.kv_sparse_k, tl_sel)) {
                        for (int s : tl_sel) attend_slot(s);
                    } else if (batch_has_qsa && b_qsa_active_[t] != 0u) {
                        const int seq_len = p + 1;
                        const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                        for (int blk : b_qsa_sel_[t]) {
                            const int s0 = blk * KvCacheQ8::kQsaBlk;
                            for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot(s0 + ds);
                        }
                        for (int s = tail_start; s < seq_len; ++s) attend_slot(s);
                    } else {
                        const int seq_len = p + 1;
                        for (int s = 0; s < seq_len; ++s) attend_slot(s);
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        float * oh = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
#if defined(__aarch64__)
                        const float32x4_t vi = vdupq_n_f32(inv_e);
                        for (int i = 0; i < dh; i += 4) {
                            vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                        }
#else
                        for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                    }
                }
            });
            }
        } else {
            pool_->parallel_steal(nh, 2, [&](int h0, int h1) {
                std::vector<float> acc(dh);
                for (int h = h0; h < h1; ++h) {
                    const int hk = h / gqa;
                    for (int t = 0; t < B; ++t) {
                        const int p = pos_ + t;
                        const float * ct = c_all + static_cast<size_t>(t) * half;
                        const float * st = s_all + static_cast<size_t>(t) * half;
                        float * qh = q_b + static_cast<size_t>(t) * q_dim + h * (2 * dh);
                        const float * gh = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * ct[i] - x1 * st[i];
                            qh[i + half] = x0 * st[i] + x1 * ct[i];
                        }
                        float m = -1e30f, se = 0.0f;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        auto attend_slot1 = [&](int s) {
                            const float sc = dot_q8_0_f32_1r(dh, kv.k_ptr(s, hk), qh) * scale;
                            float w = 0.0f;
                            if (sc > m) {
                                const float rs = fast_exp_neg(m - sc);
                                se = se * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[i] *= rs;
                                m = sc; w = 1.0f;
                            } else if (sc > m - 14.0f) {
                                w = fast_exp_neg(sc - m);
                                se += w;
                            }
                            if (w > 0.0f) {
                                if (kv.v_q4) accum_q4_0_v(acc.data(), kv.v4_ptr(s, hk), dh, w);
                                else         accum_q8_0_v(acc.data(), kv.v_ptr(s, hk),  dh, w);
                            }
                        };
                        if (is_tree) {
                            static thread_local std::vector<int> tl_sel1;
                            static thread_local BinKvQueryQ8 qb1;
                            bool did_bk = false;
                            if (use_binkv_batch && pos_ > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k) {
                                binkv_encode_query_q8(qh, dh, qb1, opts_.kv_binkv_q4);
                                did_bk = binkv_select_topk_tokens(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                                  qb1, kv.binkv.n_words, pos_, opts_.kv_sparse_k, tl_sel1);
                            }
                            if (did_bk) {
                                for (int s : tl_sel1) attend_slot1(s);
                            } else if (batch_has_qsa && b_qsa_active_[t] != 0u) {
                                const int tail_start = (pos_ / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                                for (int blk : b_qsa_sel_[t]) {
                                    const int s0 = blk * KvCacheQ8::kQsaBlk;
                                    for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot1(s0 + ds);
                                }
                                for (int s = tail_start; s < pos_; ++s) attend_slot1(s);
                            } else {
                                for (int s = 0; s < pos_; ++s) attend_slot1(s);
                            }
                            const int alen = tree_anc_len_[t];
                            const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                            for (int ai = 0; ai < alen; ++ai) attend_slot1(pos_ + ancs[ai]);
                        } else if (use_binkv_batch && (p + 1) > kBinKvSink + kBinKvLocal + opts_.kv_sparse_k) {
                            static thread_local std::vector<int> tl_sel1;
                            static thread_local BinKvQueryQ8 qb1;
                            binkv_encode_query_q8(qh, dh, qb1, opts_.kv_binkv_q4);
                            if (binkv_select_topk_tokens(kv.binkv.head_bits(hk), kv.binkv.head_meta(hk),
                                                         qb1, kv.binkv.n_words, p + 1, opts_.kv_sparse_k, tl_sel1)) {
                                for (int s : tl_sel1) attend_slot1(s);
                            } else {
                                for (int s = 0; s <= p; ++s) attend_slot1(s);
                            }
                        } else if (batch_has_qsa && b_qsa_active_[t] != 0u) {
                            const int seq_len = p + 1;
                            const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                            for (int blk : b_qsa_sel_[t]) {
                                const int s0 = blk * KvCacheQ8::kQsaBlk;
                                for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot1(s0 + ds);
                            }
                            for (int s = tail_start; s < seq_len; ++s) attend_slot1(s);
                        } else {
                            const int seq_len = p + 1;
                            for (int s = 0; s < seq_len; ++s) attend_slot1(s);
                        }
                        const float inv_e = 1.0f / std::max(se, 1e-12f);
                        float * oh = aout_b + static_cast<size_t>(t) * o_dim + h * dh;
                        for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
                    }
                }
            });
        }

        auto tf2 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_fa_attn_ms += std::chrono::duration<double, std::milli>(tf2 - tf1).count();
        if (tarkh_mode_) {
            int tarkh_o_a8 = 0;
            tarkh_proj_batch(ly.f_wo, B, aout_b, o_dim, out_b, H, tarkh_o_a8);
        } else {
            matvec_batch_parallel(*ly.wo, B, aout_b, o_dim, out_b, H);
        }
        if (ly.lora_wo.enabled()) {
            for (int t = 0; t < B; ++t) {
                apply_dense_lora(ly.lora_wo, aout_b + static_cast<size_t>(t) * o_dim, nullptr, o_dim,
                                 out_b + static_cast<size_t>(t) * H, H);
            }
        }
        if (pdet) prof_.b_fa_proj_ms += std::chrono::duration<double, std::milli>(PClk::now() - tf2).count();
    }

    // Built-in zero-file LES 1.0 next-layer expert lookahead (runs as Task #0 inside run_moe_step's single barrier!)
    void launch_next_layer_prefetch_st(int tgt_l, const float * x) {
        if (!exp_cache_.enabled() || tgt_l < 0 || tgt_l >= cfg_.n_layer) return;
        const auto & tly = layers_[tgt_l];
        const int H = cfg_.n_embd;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        if (tly.ffn_gate_inp->type == TensorType::Q8_0) {
            BlockQ8_0 pf_q8_buf[256];
            std::vector<BlockQ8_0> pf_q8_vec;
            BlockQ8_0 * pf_q8 = (H <= 8192) ? pf_q8_buf : (pf_q8_vec.resize(static_cast<size_t>(H / 32)), pf_q8_vec.data());
            quantize_q8_0(x, pf_q8, H);
            matvec_rows(TensorType::Q8_0, tly.ffn_gate_inp->data, tly.ffn_gate_inp->row_bytes(), H,
                        0, E, nullptr, pf_q8, nullptr, pf_logits_.data());
        } else {
            matvec_rows(tly.ffn_gate_inp->type, tly.ffn_gate_inp->data, tly.ffn_gate_inp->row_bytes(), H,
                        0, E, x, nullptr, nullptr, pf_logits_.data());
        }
        int pf_eids[16];
        const int n_pf = std::min(K, 16);
        for (int k = 0; k < n_pf; ++k) {
            int best = 0;
            float bv = -1e30f;
            for (int e = 0; e < E; ++e) {
                if (pf_logits_[e] > bv) { bv = pf_logits_[e]; best = e; }
            }
            pf_eids[k] = best;
            pf_logits_[best] = -1e30f;
        }
        exp_cache_.prefetch_async_batch(tgt_l, pf_eids, n_pf);
    }

    // Ultra-Fast Wave 12/15 MoE + Fused Shared Expert:
    //   - Parallel F32/Q8_0 Router (kills 2.5-5.5 ms/tok Core-0 bottleneck!)
    // v1.4: Layer-heterogeneous MoE active-K cap exploiting the 5.7x early-to-late sensitivity gradient (L00-L11 > L12-L23 > L24-L39).
    inline int layer_moe_k_cap(int l, int K) const {
        if (opts_.moe_layer_k[0] <= 0) return K;
        const int L = std::max(1, cfg_.n_layer);
        const int b1 = (L * 3) / 10;
        const int b2 = (L * 6) / 10;
        const int lk = (l < b1) ? opts_.moe_layer_k[0]
                     : (l < b2) ? (opts_.moe_layer_k[1] > 0 ? opts_.moe_layer_k[1] : opts_.moe_layer_k[0])
                                : (opts_.moe_layer_k[2] > 0 ? opts_.moe_layer_k[2] : opts_.moe_layer_k[0]);
        return std::max(1, std::min(K, lk));
    }

    // v1.4: Sensitivity-weighted soft logit bias for RAM-resident experts (0.25x early, 0.75x mid, 1.25x late).
    inline float layer_hot_bias(int l) const {
        if (opts_.moe_hot_bias <= 0.0f || !exp_cache_.enabled()) return 0.0f;
        const int L = std::max(1, cfg_.n_layer);
        const float w_l = (l < (L * 3) / 10) ? 0.25f : (l < (L * 6) / 10 ? 0.75f : 1.25f);
        return opts_.moe_hot_bias * w_l;
    }

    //   - 2-Phase Balanced 36-Slice Dispatch (kills 6-core 6+2 idle wave + 80 extra barriers/tok + exp_outs_ pass!)
    //   - Supports Block-128 Hadamard + Q2_0 / Q2_0_SYM / 2D-VQ16 + RssAnon Multi-Pool Slab Cache!
    void run_moe_step(int l, const Qwen4Layer & ly, const float * x, float * out, int next_pf_l = -1) {
        using Clock = std::chrono::steady_clock;
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        const bool q2_sym = cfg_.q2_sym;
        const bool q2_vq16 = cfg_.q2_vq16;
        const bool q2_vq256 = cfg_.q2_vq256;
        const bool is_gemq = ly.is_gemq_layer();

        auto tr0 = Clock::now();
        // Parallel Router (F32 or compacted Q8_0 [E, H] -> 6-core parallel instead of Core-0 bottleneck!)
        {
            const size_t r_rs = ly.ffn_gate_inp->row_bytes();
            const bool r_q8 = (ly.ffn_gate_inp->type == TensorType::Q8_0);
            if (r_q8) quantize_q8_0(x, x_q8_.data(), H);
            pool_->parallel_steal(E, 16, [&](int r0, int r1) {
                matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, r_rs, H,
                            r0, r1, r_q8 ? nullptr : x, r_q8 ? x_q8_.data() : nullptr, nullptr, router_logits_.data());
            });
        }
        // Tarkh v7.0: Multilingual-Safe Top-P Pinned + Unbiased-Weight Hot-Bias Router!
        // Compute TRUE unbiased softmax probabilities FIRST (zero exp(+hb) weight distortion!).
        float probs_stack[512];
        std::vector<float> probs_heap;
        float * r_probs = (E <= 512) ? probs_stack : (probs_heap.resize(static_cast<size_t>(E)), probs_heap.data());
        float max_l = *std::max_element(router_logits_.begin(), router_logits_.end());
        float sum_e = 0.0f;
        for (int e = 0; e < E; ++e) { r_probs[e] = fast_exp_neg(router_logits_[e] - max_l); sum_e += r_probs[e]; }
        const float inv_se = 1.0f / std::max(sum_e, 1e-12f);
        for (int e = 0; e < E; ++e) r_probs[e] *= inv_se;

        int top_e[16];
        float top_w[16];
        const float hb = layer_hot_bias(l);
        select_topk_pinned_unbiased_scores(
            router_logits_.data(), r_probs, E, K, hb, opts_.moe_hot_pin,
            [&](int e) { return exp_cache_.is_resident(l, e); },
            top_e, top_w, true);
        const int k_cap = layer_moe_k_cap(l, K);
        int K_act = k_cap;
        if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && k_cap > 1) {
            const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
            float cum = 0.0f;
            int kept = 0;
            for (int k = 0; k < k_cap; ++k) {
                if (kept < k_min || cum < opts_.moe_top_p) {
                    cum += top_w[k];
                    ++kept;
                }
            }
            K_act = kept;
        } else if (opts_.moe_drop_thresh > 0.0f) {
            const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
            while (K_act > k_min && top_w[K_act - 1] < opts_.moe_drop_thresh) --K_act;
        }
        if (K_act < K) {
            float w2 = 0.0f;
            for (int k = 0; k < K_act; ++k) w2 += top_w[k];
            const float inv2 = 1.0f / std::max(w2, 1e-12f);
            for (int k = 0; k < K_act; ++k) top_w[k] *= inv2;
        }
        prof_.router_ms += std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();

        // Quantize input x ONCE for all active experts + shared expert!
        const bool had_gu = !ly.had_in_signs.empty();
        const bool had_dn = !ly.had_mid_signs.empty();
        const bool has_shexp = (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp);
        const int SI = cfg_.n_ff_shexp;
        quantize_q8_0(x, x_q8_.data(), H);
        bool unrot_q8k_ready = false;
        if (has_shexp) {
            if (ly.ffn_gate_shexp->type == TensorType::Q4_0 || ly.ffn_gate_shexp->type == TensorType::Q8_0 ||
                ly.ffn_up_shexp->type   == TensorType::Q4_0 || ly.ffn_up_shexp->type   == TensorType::Q8_0) {
                prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), H);
            }
            if (needs_q8k(ly.ffn_gate_shexp->type) || needs_q8k(ly.ffn_up_shexp->type)) {
                quantize_q8_K(x, x_q8k_.data(), H);
                unrot_q8k_ready = true;
            }
        }
        if (is_gemq) {
            if (ly.ffn_gate_exps_q4->type == TensorType::Q4_0 || ly.ffn_gate_exps_q4->type == TensorType::Q8_0) {
                prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), H);
            }
            if (!unrot_q8k_ready && (needs_q8k(ly.ffn_gate_exps_q4->type) || needs_q8k(ly.ffn_up_exps_q4->type))) {
                quantize_q8_K(x, x_q8k_.data(), H);
                unrot_q8k_ready = true;
            }
        }
        const float * moe_xf = x;
        const BlockQ8_0 * moe_xq8 = x_q8_.data();
        const BlockQ8_K * moe_xq8k = x_q8k_.data();
        const bool use_tmac = exp_cache_.tmac_packed();
        const bool gu_q2_vq256 = !use_tmac && (ly.ffn_gate_exps->type == TensorType::Q2_0) && q2_vq256;
        const bool dn_q2_vq256 = !use_tmac && (ly.ffn_down_exps->type == TensorType::Q2_0) && q2_vq256;
        const bool gu_q2_vq16 = !use_tmac && !gu_q2_vq256 && (ly.ffn_gate_exps->type == TensorType::Q2_0) && q2_vq16;
        const bool dn_q2_vq16 = !use_tmac && !dn_q2_vq256 && (ly.ffn_down_exps->type == TensorType::Q2_0) && q2_vq16;
        if (had_gu) {
            hadamard_rotate_128(x, ly.had_in_signs.data(), moe_had_x_.data(), H);
            moe_xf = moe_had_x_.data();
            if (use_tmac) {
                prepare_tmac_q2_64(moe_had_x_.data(), x_tmac_.data(), H, q2_sym, q2_vq16);
            } else {
                quantize_q8_0(moe_had_x_.data(), moe_had_q8_.data(), H);
                moe_xq8 = moe_had_q8_.data();
                if (ly.ffn_gate_exps->type == TensorType::Q2_0 && !gu_q2_vq256) prepare_q8_0_64(moe_had_q8_.data(), x_pre64_.data(), H);
                if (needs_q8k(ly.ffn_gate_exps->type)) { quantize_q8_K(moe_had_x_.data(), moe_had_q8k_.data(), H); moe_xq8k = moe_had_q8k_.data(); }
            }
        } else {
            if (use_tmac) {
                prepare_tmac_q2_64(x, x_tmac_.data(), H, q2_sym, q2_vq16);
            } else {
                if (ly.ffn_gate_exps->type == TensorType::Q2_0 && !gu_q2_vq256) prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), H);
                if (needs_q8k(ly.ffn_gate_exps->type) && !unrot_q8k_ready) {
                    quantize_q8_K(x, x_q8k_.data(), H);
                }
            }
        }

        float sh_g = 1.0f;
        if (has_shexp && ly.ffn_gate_inp_shexp) {
            const float * wg = reinterpret_cast<const float *>(ly.ffn_gate_inp_shexp->data);
            float d = 0.0f;
            for (int i = 0; i < H; ++i) d += wg[i] * x[i];
            sh_g = sigmoid_f(d);
        }

        const bool has_sh_gu_lora = has_shexp && (ly.lora_sh_gate.enabled() || ly.lora_sh_up.enabled());
        std::vector<float> sh_g_lora_d, sh_u_lora_d;
        if (has_sh_gu_lora) {
            sh_g_lora_d.assign(static_cast<size_t>(SI), 0.0f);
            sh_u_lora_d.assign(static_cast<size_t>(SI), 0.0f);
            if (ly.lora_sh_gate.enabled()) apply_dense_lora(ly.lora_sh_gate, x, x_q8_.data(), H, sh_g_lora_d.data(), SI);
            if (ly.lora_sh_up.enabled())   apply_dense_lora(ly.lora_sh_up,   x, x_q8_.data(), H, sh_u_lora_d.data(), SI);
        }

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const size_t g4_slice = is_gemq ? ly.ffn_gate_exps_q4->slice_bytes() : 0;
        const size_t u4_slice = is_gemq ? ly.ffn_up_exps_q4->slice_bytes()   : 0;
        const size_t d4_slice = is_gemq ? ly.ffn_down_exps_q4->slice_bytes() : 0;
        const size_t g4_rs    = is_gemq ? ly.ffn_gate_exps_q4->row_bytes()   : 0;
        const size_t u4_rs    = is_gemq ? ly.ffn_up_exps_q4->row_bytes()     : 0;
        const size_t d4_rs    = is_gemq ? ly.ffn_down_exps_q4->row_bytes()   : 0;
        const TensorType g4_type = is_gemq ? ly.ffn_gate_exps_q4->type : TensorType::F32;
        const TensorType u4_type = is_gemq ? ly.ffn_up_exps_q4->type   : TensorType::F32;
        const TensorType d4_type = is_gemq ? ly.ffn_down_exps_q4->type : TensorType::F32;
        const PackedQ4Slot * psg = (has_shexp && ly.ffn_gate_shexp->type == TensorType::Q4_0) ? find_packed_q4(ly.ffn_gate_shexp) : nullptr;
        const PackedQ4Slot * psu = (has_shexp && ly.ffn_up_shexp->type   == TensorType::Q4_0) ? find_packed_q4(ly.ffn_up_shexp)   : nullptr;
        const PackedQ4Slot * psd = (has_shexp && ly.ffn_down_shexp->type == TensorType::Q4_0) ? find_packed_q4(ly.ffn_down_shexp) : nullptr;
        const PackedQ4_K * pkg = (has_shexp && ly.ffn_gate_shexp->type == TensorType::Q4_K) ? find_packed_q4k(ly.ffn_gate_shexp) : nullptr;
        const PackedQ4_K * pku = (has_shexp && ly.ffn_up_shexp->type   == TensorType::Q4_K) ? find_packed_q4k(ly.ffn_up_shexp)   : nullptr;
        const PackedQ4_K * pkd = (has_shexp && ly.ffn_down_shexp->type == TensorType::Q4_K) ? find_packed_q4k(ly.ffn_down_shexp) : nullptr;

        auto tm0 = Clock::now();
        int exp_slot[16];
        bool exp_ready[16];
        int pinned_slots[16];
        int n_pinned = 0;
        if (exp_cache_.enabled()) {
            for (int k = 0; k < K_act; ++k) {
                auto [sl, rdy] = exp_cache_.acquire_pin(l, top_e[k]);
                exp_slot[k] = sl;
                exp_ready[k] = rdy;
                pinned_slots[n_pinned++] = sl;
            }
        } else {
            for (int k = 0; k < K_act; ++k) { exp_slot[k] = -1; exp_ready[k] = true; }
        }

        // Phase 1: ONE balanced parallel_steal over ALL K_act routed experts (128-row slices) + Shared Expert + l+1 Prefetch!
        // 8 routed x 4 + 1 shared x 4 = 36 slices -> 6 slices/core on 6 cores (98% util, zero idle wave!)
        struct P1Task { int kind; int k_idx; int r0; int r1; }; // 2=prefetch, 1=shexp, 0=routed
        P1Task p1[160];
        int n_p1 = 0;
        if (next_pf_l >= 0 && exp_cache_.enabled()) {
            p1[n_p1++] = {2, next_pf_l, 0, 0};
        }
        const int slice_mi = (MI >= 256) ? 128 : 64;
        if (has_shexp) {
            const int slice_si = (SI >= 256) ? 128 : 64;
            for (int r0 = 0; r0 < SI; r0 += slice_si) {
                p1[n_p1++] = {1, -1, r0, std::min(r0 + slice_si, SI)};
            }
        }
        // Hot routed experts FIRST, cold routed experts LAST (overlaps flash pread with compute!)
        for (int pass = 0; pass < 2; ++pass) {
            const bool want_rdy = (pass == 0);
            for (int k = 0; k < K_act; ++k) {
                if (exp_ready[k] != want_rdy) continue;
                for (int r0 = 0; r0 < MI; r0 += slice_mi) {
                    p1[n_p1++] = {0, k, r0, std::min(r0 + slice_mi, MI)};
                }
            }
        }

        auto run_sh_proj = [&](const TensorInfo * t, const PackedQ4Slot * ps, const PackedQ4_K * pk, int r0, int r1, float * d) {
            if (ps) {
                matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
            } else if (pk) {
                matvec_packed_q4_K(*pk, r0, r1, x_q8k_.data(), d);
            } else if (t->type == TensorType::Q8_0) {
                matvec_q8_0_pre(t->data, t->row_bytes(), H, r0, r1, x_pre32_.data(), d);
            } else if (t->type == TensorType::Q4_0) {
                const size_t rs = t->row_bytes();
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = t->data + r * rs;
                    dot_q4_0_pre_4r(H, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(H, t->data + r * rs, x_q8_.data());
            } else {
                matvec_rows(t->type, t->data, t->row_bytes(), H, r0, r1, x, x_q8_.data(), x_q8k_.data(), d);
            }
        };

        pool_->parallel_steal(n_p1, 1, [&](int t0, int t1) {
            for (int ti = t0; ti < t1; ++ti) {
                const auto & tk = p1[ti];
                if (tk.kind == 2) {
                    launch_next_layer_prefetch_st(tk.k_idx, x);
                    continue;
                }
                if (tk.kind == 1) {
                    run_sh_proj(ly.ffn_gate_shexp, psg, pkg, tk.r0, tk.r1, sh_gate_.data());
                    run_sh_proj(ly.ffn_up_shexp,   psu, pku, tk.r0, tk.r1, sh_up_.data());
                    if (has_sh_gu_lora) {
                        for (int i = tk.r0; i < tk.r1; ++i) {
                            sh_gate_[i] += sh_g_lora_d[i];
                            sh_up_[i]   += sh_u_lora_d[i];
                        }
                    }
#if defined(__aarch64__)
                    int i = tk.r0;
                    for (; i + 3 < tk.r1; i += 4) {
                        vst1q_f32(sh_gate_.data() + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(sh_gate_.data() + i)), vld1q_f32(sh_up_.data() + i)));
                    }
                    for (; i < tk.r1; ++i) sh_gate_[i] = silu_f(sh_gate_[i]) * sh_up_[i];
#else
                    for (int i = tk.r0; i < tk.r1; ++i) sh_gate_[i] = silu_f(sh_gate_[i]) * sh_up_[i];
#endif
                    continue;
                }
                const int k = tk.k_idx;
                const int eid = top_e[k];
                const int16_t gm = is_gemq ? ly.exp_gemq_map[eid] : static_cast<int16_t>(~eid);
                const bool exp_q4 = (gm >= 0);
                const int exp_loc = exp_q4 ? static_cast<int>(gm) : static_cast<int>(~gm);
                const int sl = exp_slot[k];
                const uint8_t * gp = nullptr;
                const uint8_t * up = nullptr;
                if (sl >= 0) {
                    if (!exp_ready[k]) exp_cache_.wait_ready(sl);
                    gp = exp_cache_.slot_gate(sl);
                    up = exp_cache_.slot_up(sl);
                } else if (exp_q4) {
                    gp = ly.ffn_gate_exps_q4->data + static_cast<size_t>(exp_loc) * g4_slice;
                    up = ly.ffn_up_exps_q4->data   + static_cast<size_t>(exp_loc) * u4_slice;
                } else {
                    gp = ly.ffn_gate_exps->data + static_cast<size_t>(exp_loc) * g_slice;
                    up = ly.ffn_up_exps->data   + static_cast<size_t>(exp_loc) * u_slice;
                }
                float * tg = exp_tg_[k].data();
                float * tu = exp_tu_[k].data();
                float * tmid = exp_tmid_[k].data();
                if (exp_q4) {
                    if (g4_type == TensorType::Q4_0) {
                        int r = tk.r0;
                        for (; r + 3 < tk.r1; r += 4) {
                            const uint8_t * pg = gp + r * g4_rs;
                            const uint8_t * pu = up + r * u4_rs;
                            dot_q4_0_pre_4r(H, tg + r, pg, pg + g4_rs, pg + 2 * g4_rs, pg + 3 * g4_rs, x_pre32_.data());
                            dot_q4_0_pre_4r(H, tu + r, pu, pu + u4_rs, pu + 2 * u4_rs, pu + 3 * u4_rs, x_pre32_.data());
                        }
                        for (; r < tk.r1; ++r) {
                            tg[r] = dot_q4_0_q8_0_1r(H, gp + r * g4_rs, x_q8_.data());
                            tu[r] = dot_q4_0_q8_0_1r(H, up + r * u4_rs, x_q8_.data());
                        }
                    } else {
                        matvec_rows(g4_type, gp, g4_rs, H, tk.r0, tk.r1, x, x_q8_.data(), x_q8k_.data(), tg);
                        matvec_rows(u4_type, up, u4_rs, H, tk.r0, tk.r1, x, x_q8_.data(), x_q8k_.data(), tu);
                    }
                } else if (use_tmac) {
                    matvec_tmac_q2(gp, H, tk.r0, tk.r1, x_tmac_.data(), tg);
                    matvec_tmac_q2(up, H, tk.r0, tk.r1, x_tmac_.data(), tu);
                } else if (gu_q2_vq256) {
                    if (sl >= 0 && exp_cache_.q2_packed4r()) {
                        PackedQ4_0 gv, uv;
                        gv.attach_external(const_cast<uint8_t *>(gp), MI, H, 64);
                        uv.attach_external(const_cast<uint8_t *>(up), MI, H, 64);
                        matvec_packed_q2_0_vq256_4d_q8(gv, tk.r0, tk.r1, moe_xq8, tg);
                        matvec_packed_q2_0_vq256_4d_q8(uv, tk.r0, tk.r1, moe_xq8, tu);
                    } else {
                        matvec_q2_0_vq256_4d_q8(gp, g_rs, H, tk.r0, tk.r1, moe_xq8, tg);
                        matvec_q2_0_vq256_4d_q8(up, u_rs, H, tk.r0, tk.r1, moe_xq8, tu);
                    }
                } else if (gu_q2_vq16) {
                    matvec_q2_0_vq16_pre(gp, g_rs, H, tk.r0, tk.r1, x_pre64_.data(), tg);
                    matvec_q2_0_vq16_pre(up, u_rs, H, tk.r0, tk.r1, x_pre64_.data(), tu);
                } else if (ly.ffn_gate_exps->type == TensorType::Q2_0) {
                    if (sl >= 0 && exp_cache_.q2_packed4r()) {
                        PackedQ4_0 gv, uv;
                        gv.attach_external(const_cast<uint8_t *>(gp), MI, H, 64);
                        uv.attach_external(const_cast<uint8_t *>(up), MI, H, 64);
                        matvec_packed_q2_0_pre(gv, tk.r0, tk.r1, x_pre64_.data(), tg, q2_sym);
                        matvec_packed_q2_0_pre(uv, tk.r0, tk.r1, x_pre64_.data(), tu, q2_sym);
                    } else {
                        matvec_q2_0_pre(gp, g_rs, H, tk.r0, tk.r1, x_pre64_.data(), tg, q2_sym);
                        matvec_q2_0_pre(up, u_rs, H, tk.r0, tk.r1, x_pre64_.data(), tu, q2_sym);
                    }
                } else {
                    matvec_rows(ly.ffn_gate_exps->type, gp, g_rs, H, tk.r0, tk.r1, moe_xf, moe_xq8, moe_xq8k, tg);
                    matvec_rows(ly.ffn_up_exps->type,   up, u_rs, H, tk.r0, tk.r1, moe_xf, moe_xq8, moe_xq8k, tu);
                }
#if defined(__aarch64__)
                int i = tk.r0;
                for (; i + 3 < tk.r1; i += 4) {
                    vst1q_f32(tmid + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(tg + i)), vld1q_f32(tu + i)));
                }
                for (; i < tk.r1; ++i) tmid[i] = silu_f(tg[i]) * tu[i];
#else
                for (int i = tk.r0; i < tk.r1; ++i) tmid[i] = silu_f(tg[i]) * tu[i];
#endif
            }
        });

        // Prep Phase-2 inputs (tiny: MI=512 floats per expert + SI=512 shared -> <3 us total!)
        const uint8_t * dp_ptrs[16];
        bool exp_is_q4_arr[16];
        for (int k = 0; k < K_act; ++k) {
            const int eid = top_e[k];
            const int16_t gm = is_gemq ? ly.exp_gemq_map[eid] : static_cast<int16_t>(~eid);
            const bool exp_q4 = (gm >= 0);
            const int exp_loc = exp_q4 ? static_cast<int>(gm) : static_cast<int>(~gm);
            exp_is_q4_arr[k] = exp_q4;
            if (exp_slot[k] >= 0) dp_ptrs[k] = exp_cache_.slot_down(exp_slot[k]);
            else if (exp_q4)      dp_ptrs[k] = ly.ffn_down_exps_q4->data + static_cast<size_t>(exp_loc) * d4_slice;
            else                  dp_ptrs[k] = ly.ffn_down_exps->data    + static_cast<size_t>(exp_loc) * d_slice;
            float * tmid = exp_tmid_[k].data();
            if (exp_q4) {
                if (needs_q8k(d4_type)) quantize_q8_K(tmid, exp_mq8k_[k].data(), MI);
                else                    quantize_q8_0(tmid, exp_mq8_[k].data(), MI);
            } else {
                if (had_dn) hadamard_rotate_128(tmid, ly.had_mid_signs.data(), tmid, MI);
                if (use_tmac) {
                    prepare_tmac_q2_64(tmid, exp_mtmac_[k].data(), MI, q2_sym, q2_vq16);
                } else if (ly.ffn_down_exps->type == TensorType::Q2_0) {
                    quantize_q8_0(tmid, exp_mq8_[k].data(), MI);
                    if (!dn_q2_vq256) prepare_q8_0_64(exp_mq8_[k].data(), exp_mpre_[k].data(), MI);
                } else if (needs_q8k(ly.ffn_down_exps->type)) {
                    quantize_q8_K(tmid, exp_mq8k_[k].data(), MI);
                } else {
                    quantize_q8_0(tmid, exp_mq8_[k].data(), MI);
                }
            }
        }
        if (has_shexp) {
            quantize_input(sh_gate_.data(), SI, ly.ffn_down_shexp->type);
        }

        // Phase 2: ONE balanced parallel_steal over Output H (64-row slices = 32 tasks across 6 cores!)
        // Computes Shared down + ALL K_act Routed downs directly into out[r0..r1] (ZERO exp_outs_ reduction pass!)
        const bool dn_is_q2 = (ly.ffn_down_exps->type == TensorType::Q2_0);
        const TensorType dn_type = ly.ffn_down_exps->type;
        const size_t sh_drs = has_shexp ? ly.ffn_down_shexp->row_bytes() : 0;
        const size_t tmac_dn_grp_bytes = static_cast<size_t>(MI / 64) * sizeof(TmacTile16r);
        pool_->parallel_steal(H, 64, [&](int r0, int r1) {
            const int rn = r1 - r0;
            if (has_shexp) {
                if (psd) {
                    matvec_packed_q4_0_pre(psd->packed, r0, r1, x_pre32_.data(), sh_out_.data());
                } else if (pkd) {
                    matvec_packed_q4_K(*pkd, r0, r1, x_q8k_.data(), sh_out_.data());
                } else if (ly.ffn_down_shexp->type == TensorType::Q8_0) {
                    matvec_q8_0_pre(ly.ffn_down_shexp->data, sh_drs, SI, r0, r1, x_pre32_.data(), sh_out_.data());
                } else if (ly.ffn_down_shexp->type == TensorType::Q4_0) {
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = ly.ffn_down_shexp->data + r * sh_drs;
                        dot_q4_0_pre_4r(SI, sh_out_.data() + r, p, p + sh_drs, p + 2 * sh_drs, p + 3 * sh_drs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) sh_out_[r] = dot_q4_0_q8_0_1r(SI, ly.ffn_down_shexp->data + r * sh_drs, x_q8_.data());
                } else {
                    matvec_rows(ly.ffn_down_shexp->type, ly.ffn_down_shexp->data, sh_drs, SI,
                                r0, r1, sh_gate_.data(), x_q8_.data(), x_q8k_.data(), sh_out_.data());
                }
                for (int i = 0; i < rn; ++i) out[r0 + i] = sh_out_[r0 + i] * sh_g;
            } else {
                std::memset(out + r0, 0, static_cast<size_t>(rn) * sizeof(float));
            }
            alignas(64) float tmp[64];
            for (int k = 0; k < K_act; ++k) {
                if (exp_is_q4_arr[k]) {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0) * d4_rs;
                    matvec_rows(d4_type, dsub, d4_rs, MI, 0, rn, exp_tmid_[k].data(), exp_mq8_[k].data(), exp_mq8k_[k].data(), tmp);
                } else if (use_tmac) {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0 / 16) * tmac_dn_grp_bytes;
                    matvec_tmac_q2(dsub, MI, 0, rn, exp_mtmac_[k].data(), tmp);
                } else if (dn_q2_vq256) {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0) * d_rs;
                    if (exp_slot[k] >= 0 && exp_cache_.q2_packed4r()) {
                        PackedQ4_0 dv;
                        dv.attach_external(const_cast<uint8_t *>(dsub), rn, MI, 64);
                        matvec_packed_q2_0_vq256_4d_q8(dv, 0, rn, exp_mq8_[k].data(), tmp);
                    } else {
                        matvec_q2_0_vq256_4d_q8(dsub, d_rs, MI, 0, rn, exp_mq8_[k].data(), tmp);
                    }
                } else if (dn_q2_vq16) {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0) * d_rs;
                    matvec_q2_0_vq16_pre(dsub, d_rs, MI, 0, rn, exp_mpre_[k].data(), tmp);
                } else if (dn_is_q2) {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0) * d_rs;
                    if (exp_slot[k] >= 0 && exp_cache_.q2_packed4r()) {
                        PackedQ4_0 dv;
                        dv.attach_external(const_cast<uint8_t *>(dsub), rn, MI, 64);
                        matvec_packed_q2_0_pre(dv, 0, rn, exp_mpre_[k].data(), tmp, q2_sym);
                    } else {
                        matvec_q2_0_pre(dsub, d_rs, MI, 0, rn, exp_mpre_[k].data(), tmp, q2_sym);
                    }
                } else {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0) * d_rs;
                    matvec_rows(dn_type, dsub, d_rs, MI, 0, rn, exp_tmid_[k].data(), exp_mq8_[k].data(), exp_mq8k_[k].data(), tmp);
                }
                const float wk = top_w[k];
#if defined(__aarch64__)
                const float32x4_t vw = vdupq_n_f32(wk);
                int i = 0;
                for (; i + 3 < rn; i += 4) {
                    vst1q_f32(out + r0 + i, vfmaq_f32(vld1q_f32(out + r0 + i), vld1q_f32(tmp + i), vw));
                }
                for (; i < rn; ++i) out[r0 + i] += tmp[i] * wk;
#else
                for (int i = 0; i < rn; ++i) out[r0 + i] += tmp[i] * wk;
#endif
            }
        });
        if (n_pinned > 0) exp_cache_.release_pin_batch(pinned_slots, n_pinned);
        if (has_shexp && ly.lora_sh_down.enabled()) {
            std::vector<float> sh_d_lora(static_cast<size_t>(H), 0.0f);
            apply_dense_lora(ly.lora_sh_down, sh_gate_.data(), nullptr, SI, sh_d_lora.data(), H);
            for (int i = 0; i < H; ++i) out[i] += sh_d_lora[i] * sh_g;
        }
        prof_.moe_gate_up_ms += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
        prof_.experts_used += K_act;
        prof_.experts_total += E;
    }

    // Wave 8/9/11: Zero-Malloc Grouped MoE Prefill/Verify (Q2_0 i8mm SMMLA & Q1_0 + RssAnon LRU Slab Cache!) + Async Adreno 750 Shared-Expert Co-Execution!
    void run_moe_batch_grouped(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const auto gt = ly.ffn_gate_exps->type;
        const auto ut = ly.ffn_up_exps->type;
        const auto dt = ly.ffn_down_exps->type;
        auto is_fast_moe = [](TensorType t) { return t == TensorType::Q2_0 || t == TensorType::Q1_0; };
        if (!is_fast_moe(gt) || !is_fast_moe(ut) || !is_fast_moe(dt)) {
            for (int t = 0; t < B; ++t) run_moe_step(l, ly, cur_b + static_cast<size_t>(t) * cfg_.n_embd, out_b + static_cast<size_t>(t) * cfg_.n_embd);
            return;
        }
        const bool gu_q2 = (gt == TensorType::Q2_0);
        const bool dn_q2 = (dt == TensorType::Q2_0);

        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        std::memset(out_b, 0, static_cast<size_t>(B) * H * sizeof(float));

        // 0. Async Adreno 750 Vulkan Co-Execution: submit ffn_gate_shexp to GPU BEFORE the 6-core CPU MoE loop!
        bool vk_sh_gate_inflight = false;
        const bool has_shexp = (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp);
        const int SI = cfg_.n_ff_shexp;
        float * sg_b = ba_.sg_b.data();
        float * su_b = ba_.su_b.data();
        float * so_b = ba_.so_b.data();
        if (has_shexp && B >= 8 && B <= 256 && (SI & 3) == 0 && ly.ffn_gate_shexp->type == TensorType::Q4_0) {
            const PackedQ4Slot * psg = find_packed_q4(ly.ffn_gate_shexp);
            if (psg && psg->vk_uma.buf) {
                for (int t = 0; t < B; ++t) {
                    ba_.xf_ptrs[t]   = cur_b + static_cast<size_t>(t) * H;
                    ba_.vk_y_ptrs[t] = sg_b  + static_cast<size_t>(t) * SI;
                }
                vk_sh_gate_inflight = vk_.gemm_packed_q4_submit(psg->vk_uma, static_cast<uint32_t>(SI),
                                                                static_cast<uint32_t>(H), ba_.xf_ptrs.data(), B);
            }
        }

        const bool pdet = (opts_.profile_detail && spec_recording_);
        using PClk = std::chrono::steady_clock;
        auto tm0 = pdet ? PClk::now() : PClk::time_point{};
        // 1. Pre-quantize ALL B token inputs + Parallel F32 Router (all 6 cores!) + Root-Protected MoE-Spec!
        const bool had_gu = !ly.had_in_signs.empty();
        const bool had_dn = !ly.had_mid_signs.empty();
        const bool q2_sym = cfg_.q2_sym;
        const bool q2_vq16 = cfg_.q2_vq16;
        const bool q2_vq256 = cfg_.q2_vq256;
        const bool is_gemq = ly.is_gemq_layer();
        const bool gemq_gu_q8k = is_gemq && (needs_q8k(ly.ffn_gate_exps_q4->type) || needs_q8k(ly.ffn_up_exps_q4->type));
        const bool gemq_dn_q8k = is_gemq && needs_q8k(ly.ffn_down_exps_q4->type);
        const bool use_tmac = exp_cache_.tmac_packed();
        const bool gu_q2_vq256 = !use_tmac && gu_q2 && q2_vq256;
        const bool dn_q2_vq256 = !use_tmac && dn_q2 && q2_vq256;
        const bool gu_q2_vq16 = !use_tmac && !gu_q2_vq256 && gu_q2 && q2_vq16;
        const bool dn_q2_vq16 = !use_tmac && !dn_q2_vq256 && dn_q2 && q2_vq16;
        const int q8k_h_stride = H / 256 + 2;
        const int mq8k_stride = MI / 256 + 2;
        BlockQ8_0 * all_q8 = ba_.all_q8.data();
        BlockQ8_K * all_q8k = ba_.all_q8k.data();
        PreQ8_0_64 * all_pre = ba_.all_pre.data();
        TmacLut64 * all_tmac = ba_.all_tmac.data();
        std::fill(ba_.exp_counts.begin(), ba_.exp_counts.begin() + E, 0);
        int * top_e_all = ba_.top_e_all.data();
        float * top_w_all = ba_.top_w_all.data();
        int * top_k_act = ba_.top_k_act.data();
        {
            const size_t r_rs = ly.ffn_gate_inp->row_bytes();
            const bool r_q8 = (ly.ffn_gate_inp->type == TensorType::Q8_0);
            // Wave 13/15: Parallel Batched Router GEMM (F32 or compacted Q8_0 with PreQ8_0_32 i8mm/AVX2!)
            const float ** r_xf = ba_.r_xf.data();
            float ** r_dst = ba_.r_dst.data();
            for (int t = 0; t < B; ++t) {
                r_xf[t]  = cur_b + static_cast<size_t>(t) * H;
                r_dst[t] = ba_.rlog_b.data() + static_cast<size_t>(t) * E;
            }
            if (r_q8) {
                batch_prepare_x(B, cur_b, H, H, TensorType::Q8_0);
                pool_->parallel_steal(E, 16, [&](int r0, int r1) {
                    matvec_rows_pre32_batch(TensorType::Q8_0, ly.ffn_gate_inp->data, r_rs, H,
                                            r0, r1, ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, r_dst);
                });
            } else {
                pool_->parallel_steal(E, 16, [&](int r0, int r1) {
                    matvec_rows_batch(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, r_rs, H,
                                      r0, r1, r_xf, nullptr, nullptr, B, r_dst);
                });
            }
            pool_->parallel_steal(B, 1, [&](int t0, int t1) {
                std::vector<float> l_had;
                std::vector<BlockQ8_0> l_had_q8;
                if (had_gu) l_had.resize(static_cast<size_t>(H));
                if (is_gemq && had_gu && !use_tmac) l_had_q8.resize(static_cast<size_t>(H / 32));
                for (int t = t0; t < t1; ++t) {
                    const float * x = cur_b + static_cast<size_t>(t) * H;
                    BlockQ8_0 * q8_t = all_q8 + static_cast<size_t>(t) * (H / 32);
                    if (is_gemq) {
                        if (gemq_gu_q8k) quantize_q8_K(x, all_q8k + static_cast<size_t>(t) * q8k_h_stride, H);
                        else             quantize_q8_0(x, q8_t, H); // unrotated Q8_0 for hot Q4_0 experts!
                    }
                    const float * x_eff = x;
                    if (had_gu) {
                        hadamard_rotate_128(x, ly.had_in_signs.data(), l_had.data(), H);
                        x_eff = l_had.data();
                    }
                    if (use_tmac) {
                        prepare_tmac_q2_64(x_eff, all_tmac + static_cast<size_t>(t) * (H / 64), H, q2_sym, q2_vq16);
                    } else if (is_gemq && had_gu && !gemq_gu_q8k) {
                        BlockQ8_0 * had_q8_t = (gu_q2 && !gu_q2_vq256) ? l_had_q8.data() : (ba_.all_had_q8.data() + static_cast<size_t>(t) * (H / 32));
                        quantize_q8_0(x_eff, had_q8_t, H);
                        if (gu_q2 && !gu_q2_vq256) prepare_q8_0_64(had_q8_t, all_pre + static_cast<size_t>(t) * (H / 64), H);
                    } else {
                        if (!is_gemq || gemq_gu_q8k) quantize_q8_0(x_eff, q8_t, H);
                        if (gu_q2 && !gu_q2_vq256) prepare_q8_0_64(q8_t, all_pre + static_cast<size_t>(t) * (H / 64), H);
                    }

                    // Tarkh v7.0: Multilingual-Safe Top-P Pinned + Unbiased-Weight Hot-Bias Router!
                    float * l_rlog = ba_.rlog_b.data() + static_cast<size_t>(t) * E;
                    float probs_t[512];
                    std::vector<float> probs_t_heap;
                    float * r_probs = (E <= 512) ? probs_t : (probs_t_heap.resize(static_cast<size_t>(E)), probs_t_heap.data());
                    float mx = l_rlog[0];
                    for (int e = 1; e < E; ++e) if (l_rlog[e] > mx) mx = l_rlog[e];
                    float se = 0.0f;
                    for (int e = 0; e < E; ++e) { r_probs[e] = fast_exp_neg(l_rlog[e] - mx); se += r_probs[e]; }
                    const float inv_se = 1.0f / std::max(se, 1e-12f);
                    for (int e = 0; e < E; ++e) r_probs[e] *= inv_se;

                    int * te = top_e_all + t * K;
                    float * tw = top_w_all + t * K;
                    const float hb = layer_hot_bias(l);
                    select_topk_pinned_unbiased_scores(
                        l_rlog, r_probs, E, K, hb, opts_.moe_hot_pin,
                        [&](int e) { return exp_cache_.is_resident(l, e); },
                        te, tw, true);
                    const int k_cap = layer_moe_k_cap(l, K);
                    int ka = k_cap;
                    if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && k_cap > 1) {
                        const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
                        float cum = 0.0f;
                        int kept = 0;
                        for (int k = 0; k < k_cap; ++k) {
                            if (kept < k_min || cum < opts_.moe_top_p) {
                                cum += tw[k];
                                ++kept;
                            }
                        }
                        ka = kept;
                    } else if (opts_.moe_drop_thresh > 0.0f) {
                        const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
                        while (ka > k_min && tw[ka - 1] < opts_.moe_drop_thresh) --ka;
                    }
                    if (ka < K) {
                        float w2 = 0.0f;
                        for (int k = 0; k < ka; ++k) w2 += tw[k];
                        const float inv2 = 1.0f / std::max(w2, 1e-12f);
                        for (int k = 0; k < ka; ++k) tw[k] *= inv2;
                    }
                    top_k_act[t] = ka;
                }
            });
        }

        // Wave 12/v1.3m/v2.0.5: Cache-Aware Root-Protected S²-MoE / MoE-Spec Expert Budgeting (arXiv:2608.15018 & 2602.16052)!
        // Locks 100% of Node 0 (Root) (+ Node 1 Top-1 draft when B >= 3) -> lossless primary path!
        // Auto-default = 14 experts for Qwen4 top-8 when opts_.moe_spec_budget == 0 (<0 forces unlimited).
        const int eff_moe_budget_g = (opts_.moe_spec_budget > 0) ? opts_.moe_spec_budget
                                   : ((opts_.moe_spec_budget == 0) ? 14 : 0);
        if (eff_moe_budget_g > 0 && spec_recording_ && B >= 2 && B <= 16 && E <= 512) {
            // Only treat RAM-resident experts as free when LRU slab cache is partial (flash-streaming phones).
            // When 100% of experts fit in RAM (e.g. 16 GB Pi 5), DRAM bandwidth is the bottleneck -> cap total unique experts on draft nodes!
            const bool cache_aware = exp_cache_.enabled() && (exp_cache_.num_slots() < cfg_.n_layer * cfg_.n_expert);
            uint8_t locked[512] = {};
            uint8_t kept[512] = {};
            float exp_mass[512] = {};
            int n_locked = 0;
            int n_cold_locked = 0;
            const int lock_nodes = (B >= 3) ? 2 : 1;
            for (int t = 0; t < lock_nodes; ++t) {
                const int * te = top_e_all + t * K;
                for (int k = 0; k < top_k_act[t]; ++k) {
                    const int e = te[k];
                    if (!locked[e]) {
                        locked[e] = 1;
                        kept[e] = 1;
                        ++n_locked;
                        if (cache_aware && !exp_cache_.is_resident(l, e)) ++n_cold_locked;
                    }
                }
            }
            int n_cand = 0;
            int cand_e[512];
            for (int t = lock_nodes; t < B; ++t) {
                const int * te = top_e_all + t * K;
                const float * tw = top_w_all + t * K;
                for (int k = 0; k < top_k_act[t]; ++k) {
                    const int e = te[k];
                    if (locked[e]) continue;
                    if (cache_aware && exp_cache_.is_resident(l, e)) {
                        kept[e] = 1; // RAM-resident expert is FREE -> never drop!
                        continue;
                    }
                    if (exp_mass[e] == 0.0f) cand_e[n_cand++] = e;
                    exp_mass[e] += tw[k];
                }
            }
            const int base_cnt = cache_aware ? n_cold_locked : n_locked;
            const int budget = std::max(eff_moe_budget_g, base_cnt);
            if (base_cnt + n_cand > budget) {
                const int allow = budget - base_cnt;
                if (allow > 0) {
                    std::partial_sort(cand_e, cand_e + allow, cand_e + n_cand,
                                      [&](int a, int b) { return exp_mass[a] > exp_mass[b]; });
                    for (int i = 0; i < allow; ++i) kept[cand_e[i]] = 1;
                }
                for (int t = lock_nodes; t < B; ++t) {
                    int * te = top_e_all + t * K;
                    float * tw = top_w_all + t * K;
                    const int orig_ka = top_k_act[t];
                    const int min_ka = std::min(orig_ka, cache_aware ? 6 : std::max(3, opts_.moe_k_min));
                    int orig_e[16];
                    float orig_w[16];
                    for (int k = 0; k < orig_ka; ++k) { orig_e[k] = te[k]; orig_w[k] = tw[k]; }
                    int new_ka = 0;
                    float wsum = 0.0f;
                    for (int k = 0; k < orig_ka; ++k) {
                        if (kept[orig_e[k]]) {
                            te[new_ka] = orig_e[k];
                            tw[new_ka] = orig_w[k];
                            wsum += orig_w[k];
                            ++new_ka;
                        }
                    }
                    // Safety floor: never starve deep speculative nodes below 6/8 experts (prevents KV/SSM corruption!)
                    if (new_ka < min_ka) {
                        for (int k = 0; k < orig_ka && new_ka < min_ka; ++k) {
                            if (!kept[orig_e[k]]) {
                                te[new_ka] = orig_e[k];
                                tw[new_ka] = orig_w[k];
                                wsum += orig_w[k];
                                ++new_ka;
                            }
                        }
                    }
                    const float inv_w = 1.0f / std::max(wsum, 1e-12f);
                    for (int k = 0; k < new_ka; ++k) tw[k] *= inv_w;
                    top_k_act[t] = new_ka;
                }
            }
        }
        for (int t = 0; t < B; ++t) {
            const int * te = top_e_all + t * K;
            for (int k = 0; k < top_k_act[t]; ++k) ba_.exp_counts[te[k]] += 1;
        }

        // Prefix-sum counting sort into flat ba_.bkt_tok / ba_.bkt_w (0 heap allocations!)
        ba_.active_exps.clear();
        int running = 0;
        for (int e = 0; e < E; ++e) {
            ba_.exp_offsets[e] = running;
            if (ba_.exp_counts[e] > 0) ba_.active_exps.push_back(e);
            running += ba_.exp_counts[e];
            ba_.exp_counts[e] = ba_.exp_offsets[e]; // reuse as write cursor
        }
        ba_.exp_offsets[E] = running;
        int * tok_slot = ba_.tok_slot.data();
        for (int t = 0; t < B; ++t) {
            const int * te = top_e_all + t * K;
            const float * tw = top_w_all + t * K;
            const int ka = top_k_act[t];
            for (int k = 0; k < ka; ++k) {
                const int pos = ba_.exp_counts[te[k]]++;
                ba_.bkt_tok[pos] = t;
                ba_.bkt_w[pos] = tw[k];
                tok_slot[t * K + k] = pos;
            }
        }

        // 2. Execute Grouped i8mm SMMLA GEMM across active experts (with Double-Buffered Bypass Ring for prefill!)
        auto tm1 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) {
            prof_.b_moe_router_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            prof_.b_unique_exps += static_cast<int64_t>(ba_.active_exps.size());
            prof_.b_tot_exp_toks += static_cast<int64_t>(running);
        }
        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const size_t g4_slice = is_gemq ? ly.ffn_gate_exps_q4->slice_bytes() : 0;
        const size_t u4_slice = is_gemq ? ly.ffn_up_exps_q4->slice_bytes()   : 0;
        const size_t d4_slice = is_gemq ? ly.ffn_down_exps_q4->slice_bytes() : 0;
        const size_t g4_rs    = is_gemq ? ly.ffn_gate_exps_q4->row_bytes()   : 0;
        const size_t u4_rs    = is_gemq ? ly.ffn_up_exps_q4->row_bytes()     : 0;
        const size_t d4_rs    = is_gemq ? ly.ffn_down_exps_q4->row_bytes()   : 0;
        const TensorType g4_type = is_gemq ? ly.ffn_gate_exps_q4->type : TensorType::F32;
        const TensorType u4_type = is_gemq ? ly.ffn_up_exps_q4->type   : TensorType::F32;
        const TensorType d4_type = is_gemq ? ly.ffn_down_exps_q4->type : TensorType::F32;
        const int mq8_stride = MI / 32 + 2;
        const int n_act = static_cast<int>(ba_.active_exps.size());
        const int grp_sz = exp_cache_.enabled() ? std::min({n_act, 256, std::max(16, exp_cache_.num_slots() / 2)}) : std::min(n_act, 256);
        if (exp_cache_.enabled() && B <= 12 && l + 1 < cfg_.n_layer) {
            launch_next_layer_prefetch_st(l + 1, cur_b + static_cast<size_t>(B - 1) * H);
            if (spec_recording_ && B >= 2) {
                launch_next_layer_prefetch_st(l + 1, cur_b);
            }
        }

        auto exec_one_expert = [&](int eid, int cache_slot) {
            const int off = ba_.exp_offsets[eid];
            const int nb_tok = ba_.exp_offsets[eid + 1] - off;
            const int16_t gm = is_gemq ? ly.exp_gemq_map[eid] : static_cast<int16_t>(~eid);
            const bool exp_q4 = (gm >= 0);
            const int exp_loc = exp_q4 ? static_cast<int>(gm) : static_cast<int>(~gm);

            const uint8_t * gp = nullptr;
            const uint8_t * up = nullptr;
            const uint8_t * dp = nullptr;
            if (cache_slot >= 0) {
                exp_cache_.wait_ready(cache_slot);
                gp = exp_cache_.slot_gate(cache_slot);
                up = exp_cache_.slot_up(cache_slot);
                dp = exp_cache_.slot_down(cache_slot);
            } else if (exp_q4) {
                gp = ly.ffn_gate_exps_q4->data + static_cast<size_t>(exp_loc) * g4_slice;
                up = ly.ffn_up_exps_q4->data   + static_cast<size_t>(exp_loc) * u4_slice;
                dp = ly.ffn_down_exps_q4->data + static_cast<size_t>(exp_loc) * d4_slice;
            } else {
                gp = ly.ffn_gate_exps->data + static_cast<size_t>(exp_loc) * g_slice;
                up = ly.ffn_up_exps->data   + static_cast<size_t>(exp_loc) * u_slice;
                dp = ly.ffn_down_exps->data + static_cast<size_t>(exp_loc) * d_slice;
            }

            const PreQ8_0_64 ** in_ptrs  = ba_.moe_in_ptrs.data()  + off;
            const PreQ8_0_64 ** mid_ptrs = ba_.moe_mid_ptrs.data() + off;
            const TmacLut64 ** in_tmac   = ba_.moe_in_tmac_ptrs.data()  + off;
            const TmacLut64 ** mid_tmac  = ba_.moe_mid_tmac_ptrs.data() + off;
            const BlockQ8_0 ** in_q8     = ba_.moe_in_q8_ptrs.data()  + off;
            const BlockQ8_0 ** mid_q8    = ba_.moe_mid_q8_ptrs.data() + off;
            const BlockQ8_K ** in_q8k    = ba_.moe_in_q8k_ptrs.data()  + off;
            const BlockQ8_K ** mid_q8k   = ba_.moe_mid_q8k_ptrs.data() + off;
            float ** g_dsts = ba_.moe_g_dsts.data() + off;
            float ** u_dsts = ba_.moe_u_dsts.data() + off;
            float ** y_dsts = ba_.moe_y_dsts.data() + off;

            const bool use_had_q8_base = (!exp_q4 && is_gemq && had_gu && !gemq_gu_q8k && (!gu_q2 || gu_q2_vq256));
            const BlockQ8_0 * base_q8_arr = use_had_q8_base ? ba_.all_had_q8.data() : all_q8;
            for (int i = 0; i < nb_tok; ++i) {
                const int slot = off + i;
                const int bt = ba_.bkt_tok[slot];
                in_ptrs[i]  = all_pre  + static_cast<size_t>(bt) * (H / 64);
                in_tmac[i]  = all_tmac + static_cast<size_t>(bt) * (H / 64);
                in_q8[i]    = base_q8_arr + static_cast<size_t>(bt) * (H / 32);
                in_q8k[i]   = all_q8k  + static_cast<size_t>(bt) * q8k_h_stride;
                g_dsts[i]   = ba_.moe_tg.data()  + static_cast<size_t>(slot) * MI;
                u_dsts[i]   = ba_.moe_tu.data()  + static_cast<size_t>(slot) * MI;
                y_dsts[i]   = ba_.moe_out.data() + static_cast<size_t>(slot) * H;
                mid_ptrs[i] = ba_.moe_mid_pre.data()  + static_cast<size_t>(slot) * (MI / 64);
                mid_tmac[i] = ba_.moe_mid_tmac.data() + static_cast<size_t>(slot) * (MI / 64);
                mid_q8[i]   = ba_.moe_mq8.data()  + static_cast<size_t>(slot) * mq8_stride;
                mid_q8k[i]  = ba_.moe_mq8k.data() + static_cast<size_t>(slot) * mq8k_stride;
            }

            const bool cache_q2_p4 = (cache_slot >= 0 && exp_cache_.q2_packed4r());
            if (exp_q4) {
                matvec_rows_batch(g4_type, gp, g4_rs, H, 0, MI, nullptr, gemq_gu_q8k ? nullptr : in_q8, gemq_gu_q8k ? in_q8k : nullptr, nb_tok, g_dsts);
                matvec_rows_batch(u4_type, up, u4_rs, H, 0, MI, nullptr, gemq_gu_q8k ? nullptr : in_q8, gemq_gu_q8k ? in_q8k : nullptr, nb_tok, u_dsts);
            } else if (use_tmac) {
                matvec_tmac_q2_batch(gp, H, 0, MI, in_tmac, nb_tok, g_dsts);
                matvec_tmac_q2_batch(up, H, 0, MI, in_tmac, nb_tok, u_dsts);
            } else if (gu_q2_vq256) {
                if (cache_q2_p4) {
                    PackedQ4_0 gv, uv;
                    gv.attach_external(const_cast<uint8_t *>(gp), MI, H, 64);
                    uv.attach_external(const_cast<uint8_t *>(up), MI, H, 64);
                    matvec_packed_q2_0_vq256_4d_q8_batch(gv, 0, MI, in_q8, nb_tok, g_dsts);
                    matvec_packed_q2_0_vq256_4d_q8_batch(uv, 0, MI, in_q8, nb_tok, u_dsts);
                } else {
                    matvec_q2_0_vq256_4d_q8_batch(gp, g_rs, H, 0, MI, in_q8, nb_tok, g_dsts);
                    matvec_q2_0_vq256_4d_q8_batch(up, u_rs, H, 0, MI, in_q8, nb_tok, u_dsts);
                }
            } else if (gu_q2_vq16) {
                matvec_q2_0_vq16_pre_batch(gp, g_rs, H, 0, MI, in_ptrs, nb_tok, g_dsts);
                matvec_q2_0_vq16_pre_batch(up, u_rs, H, 0, MI, in_ptrs, nb_tok, u_dsts);
            } else if (gu_q2) {
                if (cache_q2_p4) {
                    PackedQ4_0 gv, uv;
                    gv.attach_external(const_cast<uint8_t *>(gp), MI, H, 64);
                    uv.attach_external(const_cast<uint8_t *>(up), MI, H, 64);
                    matvec_packed_q2_0_pre_batch(gv, 0, MI, in_ptrs, nb_tok, g_dsts, q2_sym);
                    matvec_packed_q2_0_pre_batch(uv, 0, MI, in_ptrs, nb_tok, u_dsts, q2_sym);
                } else {
                    matvec_q2_0_pre_batch(gp, g_rs, H, 0, MI, in_ptrs, nb_tok, g_dsts, q2_sym);
                    matvec_q2_0_pre_batch(up, u_rs, H, 0, MI, in_ptrs, nb_tok, u_dsts, q2_sym);
                }
            } else {
                matvec_rows_batch(gt, gp, g_rs, H, 0, MI, nullptr, in_q8, nullptr, nb_tok, g_dsts);
                matvec_rows_batch(ut, up, u_rs, H, 0, MI, nullptr, in_q8, nullptr, nb_tok, u_dsts);
            }
            for (int i = 0; i < nb_tok; ++i) {
                float * tg = g_dsts[i];
                const float * tu = u_dsts[i];
#if defined(__aarch64__)
                for (int m = 0; m < MI; m += 4) {
                    vst1q_f32(tg + m, vmulq_f32(neon_silu_f32x4(vld1q_f32(tg + m)), vld1q_f32(tu + m)));
                }
#else
                for (int m = 0; m < MI; ++m) tg[m] = silu_f(tg[m]) * tu[m];
#endif
                if (exp_q4) {
                    if (gemq_dn_q8k) {
                        quantize_q8_K(tg, ba_.moe_mq8k.data() + static_cast<size_t>(off + i) * mq8k_stride, MI);
                    } else {
                        quantize_q8_0(tg, ba_.moe_mq8.data() + static_cast<size_t>(off + i) * mq8_stride, MI);
                    }
                } else {
                    if (had_dn) hadamard_rotate_128(tg, ly.had_mid_signs.data(), tg, MI);
                    if (use_tmac) {
                        prepare_tmac_q2_64(tg, ba_.moe_mid_tmac.data() + static_cast<size_t>(off + i) * (MI / 64), MI, q2_sym, q2_vq16);
                    } else {
                        BlockQ8_0 * mq8 = ba_.moe_mq8.data() + static_cast<size_t>(off + i) * mq8_stride;
                        quantize_q8_0(tg, mq8, MI);
                        if (dn_q2 && !dn_q2_vq256) prepare_q8_0_64(mq8, ba_.moe_mid_pre.data() + static_cast<size_t>(off + i) * (MI / 64), MI);
                    }
                }
            }
            if (exp_q4) {
                matvec_rows_batch(d4_type, dp, d4_rs, MI, 0, H, nullptr, gemq_dn_q8k ? nullptr : mid_q8, gemq_dn_q8k ? mid_q8k : nullptr, nb_tok, y_dsts);
            } else if (use_tmac) {
                matvec_tmac_q2_batch(dp, MI, 0, H, mid_tmac, nb_tok, y_dsts);
            } else if (dn_q2_vq256) {
                if (cache_q2_p4) {
                    PackedQ4_0 dv;
                    dv.attach_external(const_cast<uint8_t *>(dp), H, MI, 64);
                    matvec_packed_q2_0_vq256_4d_q8_batch(dv, 0, H, mid_q8, nb_tok, y_dsts);
                } else {
                    matvec_q2_0_vq256_4d_q8_batch(dp, d_rs, MI, 0, H, mid_q8, nb_tok, y_dsts);
                }
            } else if (dn_q2_vq16) {
                matvec_q2_0_vq16_pre_batch(dp, d_rs, MI, 0, H, mid_ptrs, nb_tok, y_dsts);
            } else if (dn_q2) {
                if (cache_q2_p4) {
                    PackedQ4_0 dv;
                    dv.attach_external(const_cast<uint8_t *>(dp), H, MI, 64);
                    matvec_packed_q2_0_pre_batch(dv, 0, H, mid_ptrs, nb_tok, y_dsts, q2_sym);
                } else {
                    matvec_q2_0_pre_batch(dp, d_rs, MI, 0, H, mid_ptrs, nb_tok, y_dsts, q2_sym);
                }
            } else {
                matvec_rows_batch(dt, dp, d_rs, MI, 0, H, nullptr, mid_q8, nullptr, nb_tok, y_dsts);
            }
        };

        const bool use_bypass = exp_cache_.has_bypass() && B >= 32;
        if (use_bypass) {
            // Wave 15 (P0-2): Zero-Eviction Prefill Streaming!
            // 1) Run ALL RAM-resident experts FIRST (sorted by nb_tok DESC for zero straggler tail)
            // 2) Stream cold misses in sequential eid order via double-buffered 2x12 Bypass Ring!
            int hot_eids[512], cold_eids[512];
            int n_hot = 0, n_cold = 0;
            for (int ai = 0; ai < n_act; ++ai) {
                const int eid = ba_.active_exps[ai];
                if (exp_cache_.is_resident(l, eid)) hot_eids[n_hot++] = eid;
                else                                cold_eids[n_cold++] = eid; // already eid-ascending!
            }
            if (n_hot > 0) {
                std::sort(hot_eids, hot_eids + n_hot, [&](int a, int b) {
                    const int na = ba_.exp_offsets[a + 1] - ba_.exp_offsets[a];
                    const int nb_ = ba_.exp_offsets[b + 1] - ba_.exp_offsets[b];
                    return na > nb_;
                });
                for (int g0 = 0; g0 < n_hot; g0 += grp_sz) {
                    const int gn = std::min(grp_sz, n_hot - g0);
                    int slots[256];
                    for (int loc = 0; loc < gn; ++loc) {
                        slots[loc] = exp_cache_.acquire_pin_streaming(l, hot_eids[g0 + loc]).first;
                    }
                    pool_->parallel_dynamic(gn, [&](int a0, int a1) {
                        for (int loc = a0; loc < a1; ++loc) exec_one_expert(hot_eids[g0 + loc], slots[loc]);
                    });
                    exp_cache_.release_pin_batch(slots, gn);
                }
            }
            if (n_cold > 0) {
                constexpr int kWave = Qwen4ExpertSlabCache::bypass_wave_size();
                int cur_slots[kWave], nxt_slots[kWave];
                int cur_n = std::min(kWave, n_cold);
                for (int i = 0; i < cur_n; ++i) {
                    cur_slots[i] = exp_cache_.acquire_pin_streaming(l, cold_eids[i]).first;
                }
                for (int c0 = 0; c0 < n_cold; c0 += kWave) {
                    const int cn = std::min(kWave, n_cold - c0);
                    const int n0 = c0 + kWave;
                    const int nn = (n0 < n_cold) ? std::min(kWave, n_cold - n0) : 0;
                    // Overlap next wave's UFS pread() with current wave's 6-core SMMLA GEMM!
                    for (int i = 0; i < nn; ++i) {
                        nxt_slots[i] = exp_cache_.acquire_pin_streaming(l, cold_eids[n0 + i]).first;
                    }
                    pool_->parallel_dynamic(cn, [&](int a0, int a1) {
                        for (int i = a0; i < a1; ++i) exec_one_expert(cold_eids[c0 + i], cur_slots[i]);
                    });
                    exp_cache_.release_pin_batch(cur_slots, cn);
                    for (int i = 0; i < nn; ++i) cur_slots[i] = nxt_slots[i];
                }
            }
        } else {
            for (int g0 = 0; g0 < n_act; g0 += grp_sz) {
                const int g1 = std::min(n_act, g0 + grp_sz);
                const int gn = g1 - g0;
                int slots[256];
                int order[256];
                uint8_t is_rdy[256];
                if (exp_cache_.enabled()) {
                    for (int loc = 0; loc < gn; ++loc) {
                        auto [sl, rdy] = exp_cache_.acquire_pin(l, ba_.active_exps[g0 + loc]);
                        slots[loc] = sl;
                        is_rdy[loc] = rdy ? 1 : 0;
                        order[loc] = loc;
                    }
                } else {
                    for (int loc = 0; loc < gn; ++loc) {
                        slots[loc] = -1;
                        is_rdy[loc] = 1;
                        order[loc] = loc;
                    }
                }
                // Sort order[]: RAM-ready FIRST, then heaviest (nb_tok DESC) FIRST -> exact LPT scheduling via parallel_dynamic!
                std::sort(order, order + gn, [&](int la, int lb) {
                    if (is_rdy[la] != is_rdy[lb]) return is_rdy[la] > is_rdy[lb];
                    const int ea = ba_.active_exps[g0 + la];
                    const int eb = ba_.active_exps[g0 + lb];
                    const int na = ba_.exp_offsets[ea + 1] - ba_.exp_offsets[ea];
                    const int nb_ = ba_.exp_offsets[eb + 1] - ba_.exp_offsets[eb];
                    return na > nb_;
                });
                pool_->parallel_dynamic(gn, [&](int a0, int a1) {
                    for (int idx = a0; idx < a1; ++idx) {
                        const int loc = order[idx];
                        exec_one_expert(ba_.active_exps[g0 + loc], slots[loc]);
                    }
                });
                if (exp_cache_.enabled()) exp_cache_.release_pin_batch(slots, gn);
            }
        }

        // Sum in exact top-k order per token -> 100% cache-local writes + bit-exact parity with run_moe_step!
        auto do_moe_sum = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * dst = out_b + static_cast<size_t>(t) * H;
                const int ka = top_k_act[t];
                for (int k = 0; k < ka; ++k) {
                    const int slot = tok_slot[t * K + k];
                    const float w = ba_.bkt_w[slot];
                    const float * src = ba_.moe_out.data() + static_cast<size_t>(slot) * H;
#if defined(__aarch64__)
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (int j = 0; j < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(src + j), vw));
#else
                    for (int j = 0; j < H; ++j) dst[j] += src[j] * w;
#endif
                }
            }
        };
        if (B >= 16) pool_->parallel_steal(B, 4, do_moe_sum);
        else if (B >= 4) pool_->parallel_steal(B, 1, do_moe_sum);
        else do_moe_sum(0, B);

        // 3. Batched Shared Expert across all B tokens (fused Quantize-Once + Async Adreno overlap!)
        auto tm2 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_moe_routed_ms += std::chrono::duration<double, std::milli>(tm2 - tm1).count();
        if (has_shexp) {
            if (vk_sh_gate_inflight) {
                vk_.gemm_packed_q4_wait(static_cast<uint32_t>(SI), B, ba_.vk_y_ptrs.data());
                matvec_batch_parallel(*ly.ffn_up_shexp, B, cur_b, H, su_b, SI);
            } else {
                matvec_batch_pair_fused(*ly.ffn_gate_shexp, *ly.ffn_up_shexp, B, cur_b, H, sg_b, SI, su_b, SI);
            }
            if (ly.lora_sh_gate.enabled() || ly.lora_sh_up.enabled()) {
                for (int t = 0; t < B; ++t) {
                    const float * xt = cur_b + static_cast<size_t>(t) * H;
                    if (ly.lora_sh_gate.enabled()) apply_dense_lora(ly.lora_sh_gate, xt, nullptr, H, sg_b + static_cast<size_t>(t) * SI, SI);
                    if (ly.lora_sh_up.enabled())   apply_dense_lora(ly.lora_sh_up,   xt, nullptr, H, su_b + static_cast<size_t>(t) * SI, SI);
                }
            }
            const int n_sh = B * SI;
#if defined(__aarch64__)
            int i = 0;
            for (; i + 3 < n_sh; i += 4) vst1q_f32(sg_b + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(sg_b + i)), vld1q_f32(su_b + i)));
            for (; i < n_sh; ++i) sg_b[i] = silu_f(sg_b[i]) * su_b[i];
#else
            for (int i = 0; i < n_sh; ++i) sg_b[i] = silu_f(sg_b[i]) * su_b[i];
#endif
            matvec_batch_parallel(*ly.ffn_down_shexp, B, sg_b, SI, so_b, H);
            if (ly.lora_sh_down.enabled()) {
                for (int t = 0; t < B; ++t) {
                    apply_dense_lora(ly.lora_sh_down, sg_b + static_cast<size_t>(t) * SI, nullptr, SI,
                                     so_b + static_cast<size_t>(t) * H, H);
                }
            }
            for (int t = 0; t < B; ++t) {
                float sh_g = 1.0f;
                if (ly.ffn_gate_inp_shexp) {
                    const float * wg = reinterpret_cast<const float *>(ly.ffn_gate_inp_shexp->data);
                    const float * x = cur_b + static_cast<size_t>(t) * H;
                    float d = 0.0f;
                    for (int j = 0; j < H; ++j) d += wg[j] * x[j];
                    sh_g = sigmoid_f(d);
                }
                const float * so = so_b + static_cast<size_t>(t) * H;
                float * dst = out_b + static_cast<size_t>(t) * H;
#if defined(__aarch64__)
                const float32x4_t vg = vdupq_n_f32(sh_g);
                for (int j = 0; j < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(so + j), vg));
#else
                for (int j = 0; j < H; ++j) dst[j] += so[j] * sh_g;
#endif
            }
        }
        if (pdet) prof_.b_moe_shexp_ms += std::chrono::duration<double, std::milli>(PClk::now() - tm2).count();
    }

    // ========================================================================
    // Native TARKH v1 Loader & Runtime for Qwen4-35B-A3B (`qwen4_exp` / `qwen4_moe`)
    // - Zero-copy mmap routed experts (0 extra heap copy!) & on-demand PLE shards (0 MB RAM!)
    // - Exact RMSNorm centering: 1.0f + w on Qwen4ExpTextRMSNorm, direct w on linear_attn.norm!
    // - Exact HF Gated DeltaNet V-head grouping: hk = hv / (nv / nk) (zero weight permutation!)
    // - Shared QuantInputA8 caching across projections sharing (x, rot_in, sign_in_bits)!
    // ========================================================================

    static inline uint64_t ple_mod_i64(int64_t mixed, int64_t mod) {
        int64_t r = mixed % mod;
        if (r < 0) r += mod;
        return static_cast<uint64_t>(r);
    }

    void load_tarkh_config(const std::string & dir) {
        qc::tarkh::JsonValue parsed_root;
        const qc::tarkh::JsonValue * root_ptr = nullptr;
        const std::string cfg_path = dir + "/config.json";
        if (tarkh_file_.has_embedded_file("config.json")) {
            parsed_root = qc::tarkh::JsonParser(tarkh_file_.embedded_file("config.json")).parse();
            root_ptr = &parsed_root;
        } else if (qwen4_tarkh_detail::file_exists(cfg_path)) {
            parsed_root = qc::tarkh::JsonParser(qwen4_tarkh_detail::read_text_file(cfg_path)).parse();
            root_ptr = &parsed_root;
        } else if (const qc::tarkh::JsonValue * jm = tarkh_file_.meta_json().find("model"); jm && jm->is_object()) {
            if (const qc::tarkh::JsonValue * jc = jm->find("config"); jc && jc->is_object()) {
                root_ptr = jc;
            }
        }
        if (!root_ptr || !root_ptr->is_object()) {
            throw std::runtime_error("Qwen4 TARKH: missing config.json (neither embedded nor in " + dir + ")");
        }
        const qc::tarkh::JsonValue & root = *root_ptr;

        const qc::tarkh::JsonValue * jtc = root.find("text_config");
        const qc::tarkh::JsonValue & tc = (jtc && jtc->is_object()) ? *jtc : root;

        auto get_str = [&](const char * k, const std::string & def) -> std::string {
            if (const auto * v = tc.find(k); v && v->is_string()) return v->sval;
            if (const auto * v = root.find(k); v && v->is_string()) return v->sval;
            return def;
        };
        auto get_int = [&](const char * k, int def) -> int {
            if (const auto * v = tc.find(k); v && v->is_int()) return static_cast<int>(v->ival);
            if (const auto * v = root.find(k); v && v->is_int()) return static_cast<int>(v->ival);
            return def;
        };
        auto get_int_any = [&](std::initializer_list<const char *> keys, int def) -> int {
            for (const char * k : keys) {
                if (const auto * v = tc.find(k); v && v->is_int()) return static_cast<int>(v->ival);
                if (const auto * v = root.find(k); v && v->is_int()) return static_cast<int>(v->ival);
            }
            return def;
        };
        auto get_bool = [&](const char * k, bool def) -> bool {
            if (const auto * v = tc.find(k); v && v->is_bool()) return v->bval;
            if (const auto * v = root.find(k); v && v->is_bool()) return v->bval;
            return def;
        };
        auto get_float = [&](const char * k, float def) -> float {
            if (const auto * v = tc.find(k); v && v->is_number()) return static_cast<float>(v->as_double());
            if (const auto * v = root.find(k); v && v->is_number()) return static_cast<float>(v->as_double());
            return def;
        };

        const std::string mt = get_str("model_type", "");
        if (!mt.empty() && mt != "qwen4" && mt != "qwen4_exp" && mt != "qwen4_exp_text" &&
            mt != "qwen4_moe" && mt != "qwen4_moe_text") {
            throw std::runtime_error("Qwen4 TARKH: unexpected model_type '" + mt + "'");
        }

        cfg_.n_layer       = get_int("num_hidden_layers", 40);
        cfg_.n_embd        = get_int("hidden_size", 2048);
        cfg_.n_head        = get_int("num_attention_heads", 16);
        cfg_.n_head_kv     = get_int("num_key_value_heads", 2);
        cfg_.n_head_dim    = get_int("head_dim", cfg_.n_embd / std::max(1, cfg_.n_head));
        cfg_.n_ff_exp      = get_int("moe_intermediate_size", 512);
        cfg_.n_ff_shexp    = get_int("shared_expert_intermediate_size", get_int("intermediate_size", cfg_.n_ff_exp));
        cfg_.n_expert      = get_int("num_experts", 256);
        cfg_.n_expert_used = get_int("num_experts_per_tok", 8);
        cfg_.n_expert_used_train = cfg_.n_expert_used;
        if (opts_.override_k > 0) cfg_.n_expert_used = opts_.override_k;
        cfg_.norm_topk_prob = get_bool("norm_topk_prob", true);
        cfg_.hc_count      = get_int("hyper_connection_count", 4);
        cfg_.hc_lr         = get_int("hyper_connection_low_rank", 256);
        cfg_.ssm_d_state   = get_int("linear_key_head_dim", 128);
        cfg_.ssm_n_group   = get_int("linear_num_key_heads", 16);
        cfg_.ssm_dt_rank   = get_int("linear_num_value_heads", 32);
        cfg_.ssm_conv_k    = get_int("linear_conv_kernel_dim", 4);
        cfg_.n_vocab       = get_int("vocab_size", 248320);
        cfg_.rms_eps       = get_float("rms_norm_eps", 1e-6f);

        // EOS token ID may be an int or an array of ints
        auto parse_eos = [&](const qc::tarkh::JsonValue & obj, int32_t & out) -> bool {
            const auto * v = obj.find("eos_token_id");
            if (!v) return false;
            if (v->is_int()) { out = static_cast<int32_t>(v->ival); return true; }
            if (v->is_array() && !v->arr.empty() && v->arr[0].is_int()) {
                out = static_cast<int32_t>(v->arr[0].ival);
                return true;
            }
            return false;
        };
        if (!parse_eos(tc, cfg_.ple_eos_token_id)) {
            parse_eos(root, cfg_.ple_eos_token_id);
        }
        cfg_.ple_image_token_id = static_cast<int32_t>(get_int("image_token_id", 248056));

        // RoPE parameters (nested under rope_parameters / rope_scaling or flat)
        const qc::tarkh::JsonValue * jrope = tc.find("rope_parameters");
        if (!jrope || !jrope->is_object()) jrope = tc.find("rope_scaling");
        if (!jrope || !jrope->is_object()) jrope = root.find("rope_parameters");
        if (!jrope || !jrope->is_object()) jrope = root.find("rope_scaling");
        auto get_rope_float = [&](const char * k, float def) -> float {
            if (jrope && jrope->is_object()) {
                if (const auto * v = jrope->find(k); v && v->is_number()) return static_cast<float>(v->as_double());
            }
            return get_float(k, def);
        };
        cfg_.rope_theta = get_rope_float("rope_theta", 10000000.0f);
        const float prf = get_rope_float("partial_rotary_factor", 0.25f);
        cfg_.n_rot = static_cast<int>(std::lround(static_cast<double>(cfg_.n_head_dim) * static_cast<double>(prf)));
        cfg_.n_rot = std::max(2, std::min(cfg_.n_head_dim, cfg_.n_rot & ~1));

        const qc::tarkh::JsonValue * jmrope = (jrope && jrope->is_object()) ? jrope->find("mrope_section") : nullptr;
        if (!jmrope) jmrope = tc.find("mrope_section");
        if (jmrope && jmrope->is_array()) {
            for (size_t i = 0; i < std::min<size_t>(4, jmrope->arr.size()); ++i) {
                if (jmrope->arr[i].is_int()) cfg_.mrope_sections[i] = static_cast<int>(jmrope->arr[i].ival);
            }
        }

        // QSA sparse indexer config
        cfg_.indexer_n_heads        = get_int_any({"indexer_num_heads", "index_n_heads"}, 4);
        cfg_.indexer_head_dim       = get_int_any({"indexer_head_dim", "index_head_dim"}, 128);
        cfg_.indexer_kv_heads       = get_int_any({"indexer_num_key_value_heads", "indexer_kv_heads", "index_kv_heads"}, 1);
        cfg_.indexer_compress_ratio = get_int_any({"indexer_compress_ratio", "compress_ratio"}, 4);
        cfg_.indexer_budget         = get_int_any({"indexer_budget", "index_topk", "token_budget"}, 2048);

        // Layer types (linear_attention vs full_attention / indexed_attention)
        cfg_.is_recr.assign(static_cast<size_t>(cfg_.n_layer), true);
        const qc::tarkh::JsonValue * jlt = tc.find("layer_types");
        if (jlt && jlt->is_array() && static_cast<int>(jlt->arr.size()) == cfg_.n_layer) {
            for (int l = 0; l < cfg_.n_layer; ++l) {
                if (jlt->arr[static_cast<size_t>(l)].is_string()) {
                    const std::string & lt = jlt->arr[static_cast<size_t>(l)].sval;
                    cfg_.is_recr[static_cast<size_t>(l)] =
                        (lt == "linear_attention" || lt == "mamba" || lt == "gated_deltanet");
                }
            }
        } else {
            const int interval = std::max(1, get_int("full_attention_interval", 4));
            for (int l = 0; l < cfg_.n_layer; ++l) {
                cfg_.is_recr[static_cast<size_t>(l)] = (((l + 1) % interval) != 0);
            }
        }

        // PLE config (ple_layer_ids is 1-based in HF qwen4_exp, e.g. [2] -> layer 1; also auto-detected from tensors!)
        cfg_.has_ple = false;
        cfg_.ple_layer = -1;
        cfg_.ple_ngram_size      = get_int_any({"ngram_size", "ple_max_ngram_size", "ple_ngram_size"}, 3);
        cfg_.ple_heads_per_ngram = get_int_any({"heads_per_ngram", "ple_n_heads_per_ngram", "ple_heads_per_ngram"}, 8);
        cfg_.ple_head_dim        = get_int("ple_head_dim", 128);
        cfg_.ple_conv_k          = get_int_any({"ple_conv_kernel_size", "ple_conv_k"}, 4);
        cfg_.ple_n_heads         = std::max(0, cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
        if (const auto * jple = tc.find("ple_layer_ids"); jple && jple->is_array() && !jple->arr.empty() && jple->arr[0].is_int()) {
            const int lid = static_cast<int>(jple->arr[0].ival) - 1;
            if (lid >= 0 && lid < cfg_.n_layer) cfg_.ple_layer = lid;
        }
    }

    void load_tarkh_weights() {
        const auto & names = tarkh_file_.names();
        const std::string & layers_pfx = names.layers;
        const std::string & experts_mod = names.experts;

        std::string model_pfx;
        const std::string kLayersSuffix = "layers.";
        if (layers_pfx.size() >= kLayersSuffix.size() &&
            layers_pfx.compare(layers_pfx.size() - kLayersSuffix.size(), kLayersSuffix.size(), kLayersSuffix) == 0) {
            model_pfx = layers_pfx.substr(0, layers_pfx.size() - kLayersSuffix.size());
        } else {
            const size_t pos_emb = names.embedding.rfind("embed_tokens.weight");
            if (pos_emb != std::string::npos) model_pfx = names.embedding.substr(0, pos_emb);
        }

        auto load_norm_f32 = [&](const std::string & name, bool shift_plus_one, int expect_n = -1) -> std::vector<float> {
            std::vector<float> v = tarkh_file_.decode_orig_f32(name);
            if (expect_n >= 0 && static_cast<int>(v.size()) != expect_n) {
                throw std::runtime_error("Qwen4 TARKH: norm size mismatch for '" + name +
                                         "' (got " + std::to_string(v.size()) + ", expected " + std::to_string(expect_n) + ")");
            }
            if (shift_plus_one) {
                for (float & x : v) x += 1.0f;
            }
            return v;
        };

        const int H  = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;

        // 1. Embedding table (zero-copy mmap int8row / packedrow / exact)
        tarkh_embed_.bind(tarkh_file_, names.embedding);
        tarkh_embed_.madvise_random();
        if (tarkh_embed_.dim != H) {
            throw std::runtime_error("Qwen4 TARKH: embed_tokens dim mismatch (" +
                                     std::to_string(tarkh_embed_.dim) + " vs " + std::to_string(H) + ")");
        }

        // 2. Final Hyper-Connection Mixer (zero-centered hc_norm -> 1.0f + w) or plain final norm fallback
        const std::string hcm_norm = model_pfx + "hyper_connection_mixer.hc_norm.weight";
        if (tarkh_file_.has_tensor(hcm_norm)) {
            tarkh_has_hc_head_ = true;
            tarkh_hc_head_norm_ = load_norm_f32(hcm_norm, /*shift_plus_one=*/true, HC_DIM);
            tarkh_hc_head_down_.bind(tarkh_file_, model_pfx + "hyper_connection_mixer.input_mix_weight_down.weight", cfg_.hc_lr, HC_DIM);
            tarkh_hc_head_up_.bind(tarkh_file_,   model_pfx + "hyper_connection_mixer.input_mix_weight_up.weight",   HC_DIM, cfg_.hc_lr);
        } else if (HC == 1 && tarkh_file_.has_tensor(model_pfx + "norm.weight")) {
            tarkh_has_hc_head_ = false;
            tarkh_final_norm_ = load_norm_f32(model_pfx + "norm.weight", /*shift_plus_one=*/true, H);
        } else {
            throw std::runtime_error("Qwen4 TARKH: missing final mixer '" + hcm_norm + "'");
        }

        // 3. LM Head (plain8 / packed / exact; fallback to tied embedding)
        if (tarkh_file_.has_tensor(names.head)) {
            tarkh_lm_head_.bind(tarkh_file_, names.head, -1, H);
        } else {
            tarkh_lm_head_.bind(tarkh_file_, names.embedding, -1, H);
        }
        if (cfg_.n_vocab <= 0) cfg_.n_vocab = tarkh_lm_head_.N;
        if (tarkh_lm_head_.N < cfg_.n_vocab) {
            throw std::runtime_error("Qwen4 TARKH: lm_head rows (" + std::to_string(tarkh_lm_head_.N) +
                                     ") < vocab_size (" + std::to_string(cfg_.n_vocab) + ")");
        }
        tarkh_exact_head_idx_.build(tarkh_lm_head_, pool_);

        // 4. Per-layer weights
        layers_.clear();
        layers_.resize(static_cast<size_t>(cfg_.n_layer));
        full_attn_idx_.assign(static_cast<size_t>(cfg_.n_layer), -1);
        int n_full = 0;

        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;

        for (int l = 0; l < cfg_.n_layer; ++l) {
            auto & ly = layers_[static_cast<size_t>(l)];
            const std::string p = layers_pfx + std::to_string(l) + ".";

            // Hyper-Connections (zero-centered hc_norm -> 1.0f + w)
            ly.f_hc_attn_norm = load_norm_f32(p + "attn_hyper_connection.hc_norm.weight", /*shift_plus_one=*/true, HC_DIM);
            ly.f_hc_attn_down.bind(tarkh_file_,   p + "attn_hyper_connection.input_mix_weight_down.weight", cfg_.hc_lr, HC_DIM);
            ly.f_hc_attn_up.bind(tarkh_file_,     p + "attn_hyper_connection.input_mix_weight_up.weight",   HC_DIM, cfg_.hc_lr);
            ly.f_hc_attn_inject.bind(tarkh_file_, p + "attn_hyper_connection.block_inject_weight.weight",   HC, HC_DIM);

            ly.f_hc_ffn_norm = load_norm_f32(p + "mlp_hyper_connection.hc_norm.weight", /*shift_plus_one=*/true, HC_DIM);
            ly.f_hc_ffn_down.bind(tarkh_file_,   p + "mlp_hyper_connection.input_mix_weight_down.weight", cfg_.hc_lr, HC_DIM);
            ly.f_hc_ffn_up.bind(tarkh_file_,     p + "mlp_hyper_connection.input_mix_weight_up.weight",   HC_DIM, cfg_.hc_lr);
            ly.f_hc_ffn_inject.bind(tarkh_file_, p + "mlp_hyper_connection.block_inject_weight.weight",   HC, HC_DIM);

            // PLE N-gram block (zero-copy mmap shards -> 0 MB RAM! Supports embedded OR external --ple-file)
            if (tarkh_file_.has_tensor(p + "ple.key_proj.weight")) {
                const std::string ple_base = p + "ple.ple_embedding.";
                const qc::tarkh::TarkhFile * ple_src = nullptr;
                if (tarkh_file_.has_tensor(ple_base + "layer_multipliers")) {
                    ple_src = &tarkh_file_;
                } else {
                    const std::string mdir = qwen4_tarkh_detail::dir_of_path(tarkh_file_.path());
                    std::vector<std::string> cands;
                    if (!opts_.ple_file.empty()) cands.push_back(opts_.ple_file);
                    cands.push_back(mdir + "/qwen4_ple_q4.tarkh");
                    cands.push_back(mdir + "/qwen4_ple.tarkh");
                    cands.push_back(mdir + "/../qwen4_ple_q4.tarkh");
                    cands.push_back(mdir + "/../qwen4_ple.tarkh");
                    cands.push_back(mdir + "/../qwen4_ple_int8.tarkh");
                    for (const auto & cand : cands) {
                        if (cand.empty() || !qwen4_tarkh_detail::file_exists(cand)) continue;
                        try {
                            tarkh_ple_file_.open(cand, false);
                            if (tarkh_ple_file_.has_tensor(ple_base + "layer_multipliers")) {
                                tarkh_ple_file_.advise_random();
                                ple_src = &tarkh_ple_file_;
                                std::fprintf(stderr, "[tarkh-qwen4] attached external PLE table: %s (%.1f MiB, pread=on)\n",
                                             cand.c_str(), tarkh_ple_file_.file_size() / 1048576.0);
                                break;
                            }
                        } catch (...) {}
                    }
                }
                if (ple_src != nullptr) {
                    ly.is_ple = true;
                    cfg_.has_ple = true;
                    cfg_.ple_layer = l;

                    cfg_.ple_mults   = qwen4_tarkh_detail::read_exact_u64(*ple_src, ple_base + "layer_multipliers");
                    cfg_.ple_offsets = qwen4_tarkh_detail::read_exact_u64(*ple_src, ple_base + "ngram_heads_offsets");
                    cfg_.ple_vsizes  = qwen4_tarkh_detail::read_exact_u64(*ple_src, ple_base + "ngram_heads_vocab_sizes");
                    cfg_.ple_n_heads = static_cast<int>(cfg_.ple_offsets.size());
                    if (static_cast<int>(cfg_.ple_mults.size()) > 1) {
                        cfg_.ple_ngram_size = static_cast<int>(cfg_.ple_mults.size());
                    }
                    if (cfg_.ple_ngram_size > 1 && cfg_.ple_n_heads > 0) {
                        cfg_.ple_heads_per_ngram = cfg_.ple_n_heads / (cfg_.ple_ngram_size - 1);
                    }
                    if (cfg_.ple_offsets.size() != cfg_.ple_vsizes.size() || cfg_.ple_n_heads <= 0) {
                        throw std::runtime_error("Qwen4 TARKH: invalid PLE hash metadata on layer " + std::to_string(l));
                    }

                    tarkh_ple_shards_.clear();
                    tarkh_ple_shard_starts_.clear();
                    tarkh_ple_shard_starts_.push_back(0u);
                    uint64_t total_ple_rows = 0;
                    const bool ext_ple = (ple_src == &tarkh_ple_file_);
                    for (int si = 0; ; ++si) {
                        const std::string sname = ple_base + "ngram_embedding.shard_" + std::to_string(si) + ".weight";
                        if (!ple_src->has_tensor(sname)) break;
                        qwen4_tarkh_detail::TarkhTableShard sh;
                        sh.bind(*ple_src, sname, /*enable_pread=*/ext_ple);
                        sh.madvise_random(/*min_bytes=*/0);
                        if (!tarkh_ple_shards_.empty() && sh.dim != tarkh_ple_shards_[0].dim) {
                            throw std::runtime_error("Qwen4 TARKH: PLE shard dim mismatch on '" + sname + "'");
                        }
                        total_ple_rows += static_cast<uint64_t>(sh.rows);
                        tarkh_ple_shards_.push_back(std::move(sh));
                        tarkh_ple_shard_starts_.push_back(total_ple_rows);
                    }
                    if (tarkh_ple_shards_.empty()) {
                        throw std::runtime_error("Qwen4 TARKH: missing PLE shards under '" + ple_base + "ngram_embedding.shard_0.weight'");
                    }
                    std::fprintf(stderr, "[tarkh-qwen4] PLE format=%s (%zu shards, %llu rows x %d)\n",
                                 tarkh_ple_shards_[0].kind_label(), tarkh_ple_shards_.size(),
                                 static_cast<unsigned long long>(total_ple_rows), tarkh_ple_shards_[0].dim);
                    cfg_.ple_head_dim = tarkh_ple_shards_[0].dim;
                    if (opts_.ple_cache_mib > 0 && cfg_.ple_head_dim > 0) {
                        int eff_ple_mib = opts_.ple_cache_mib;
                        if (mem_avail_at_load_mib_ > 0 && mem_avail_at_load_mib_ < 2200) {
                            eff_ple_mib = std::min(eff_ple_mib, 8);
                        }
                        tarkh_ple_cache_.init(eff_ple_mib, cfg_.ple_head_dim);
                        if (tarkh_ple_cache_.enabled()) {
                            std::fprintf(stderr, "[tarkh-qwen4] PLE RAM cache enabled: %zu slots (%.1f MiB, dim=%d, parallel-pread=on)\n",
                                         tarkh_ple_cache_.tags.size(),
                                         static_cast<double>(tarkh_ple_cache_.tags.size() * (sizeof(uint64_t) + static_cast<size_t>(cfg_.ple_head_dim) * sizeof(float))) / 1048576.0,
                                         cfg_.ple_head_dim);
                        }
                    }
                    const int ple_dim = cfg_.ple_n_heads * cfg_.ple_head_dim;

                    ly.f_ple_key.bind(tarkh_file_,   p + "ple.key_proj.weight",   HC_DIM, ple_dim);
                    ly.f_ple_value.bind(tarkh_file_, p + "ple.value_proj.weight", H,      ple_dim);
                    ly.f_ple_norm_key   = load_norm_f32(p + "ple.norm_key.weight",   /*shift_plus_one=*/true, HC_DIM);
                    ly.f_ple_norm_query = load_norm_f32(p + "ple.norm_query.weight", /*shift_plus_one=*/true, HC_DIM);
                    ly.f_ple_norm_conv  = load_norm_f32(p + "ple.norm_conv.weight",  /*shift_plus_one=*/true, HC_DIM);

                    const auto & conv_rec = tarkh_file_.tensor(p + "ple.conv1d.weight");
                    if (!conv_rec.shape.empty()) cfg_.ple_conv_k = static_cast<int>(conv_rec.shape.back());
                    ly.f_ple_conv1d = tarkh_file_.decode_orig_f32(p + "ple.conv1d.weight");
                    if (static_cast<int>(ly.f_ple_conv1d.size()) != HC_DIM * cfg_.ple_conv_k) {
                        throw std::runtime_error("Qwen4 TARKH: ple.conv1d size mismatch on layer " + std::to_string(l));
                    }
                } else {
                    const char * allow_missing = std::getenv("TARKH_ALLOW_MISSING_PLE");
                    if (allow_missing && allow_missing[0] == '1') {
                        std::fprintf(stderr, "[tarkh-qwen4] warning: PLE table not present (TARKH_ALLOW_MISSING_PLE=1); running PLE=off\n");
                    } else {
                        throw std::runtime_error(
                            "MISSING_PLE_COMPANION: Missing required companion file qwen4_ple.tarkh (5.07 GB) next to " +
                            tarkh_file_.path() +
                            ". Without qwen4_ple.tarkh, Qwen4 outputs are corrupted. Download missing companion files from Tarkh Catalog (existing files are kept).");
                    }
                }
            }

            // Token mixer: auto-detect Linear Attention vs Full/QSA Attention from tensor presence
            const bool has_linear = tarkh_file_.has_tensor(p + "linear_attn.in_proj_qkv.weight");
            ly.is_recr = has_linear;
            cfg_.is_recr[static_cast<size_t>(l)] = has_linear;

            if (ly.is_recr) {
                ly.f_in_proj_qkv.bind(tarkh_file_, p + "linear_attn.in_proj_qkv.weight", c_dim, H);
                ly.f_in_proj_z.bind(tarkh_file_,   p + "linear_attn.in_proj_z.weight",   v_dim, H);
                ly.f_in_proj_b.bind(tarkh_file_,   p + "linear_attn.in_proj_b.weight",   nv,    H);
                ly.f_in_proj_a.bind(tarkh_file_,   p + "linear_attn.in_proj_a.weight",   nv,    H);
                ly.f_ssm_out.bind(tarkh_file_,     p + "linear_attn.out_proj.weight",    H, v_dim);

                ly.f_ssm_conv1d = tarkh_file_.decode_orig_f32(p + "linear_attn.conv1d.weight");
                if (static_cast<int>(ly.f_ssm_conv1d.size()) != c_dim * cfg_.ssm_conv_k) {
                    throw std::runtime_error("Qwen4 TARKH: linear_attn.conv1d size mismatch on layer " + std::to_string(l));
                }
                ly.f_ssm_a = tarkh_file_.decode_orig_f32(p + "linear_attn.A_log");
                if (static_cast<int>(ly.f_ssm_a.size()) != nv) {
                    throw std::runtime_error("Qwen4 TARKH: linear_attn.A_log size mismatch on layer " + std::to_string(l));
                }
                for (float & a : ly.f_ssm_a) a = -std::exp(a);

                ly.f_ssm_dt = tarkh_file_.decode_orig_f32(p + "linear_attn.dt_bias");
                if (static_cast<int>(ly.f_ssm_dt.size()) != nv) {
                    throw std::runtime_error("Qwen4 TARKH: linear_attn.dt_bias size mismatch on layer " + std::to_string(l));
                }
                // CRITICAL: Qwen4ExpTextRMSNormGated uses DIRECT weight w (initialized to ones, NOT 1 + w!)
                ly.f_ssm_norm = load_norm_f32(p + "linear_attn.norm.weight", /*shift_plus_one=*/false, dk);
            } else {
                full_attn_idx_[static_cast<size_t>(l)] = n_full++;
                ly.f_wq.bind(tarkh_file_, p + "self_attn.q_proj.weight", cfg_.n_head * cfg_.n_head_dim * 2, H);
                ly.f_wk.bind(tarkh_file_, p + "self_attn.k_proj.weight", cfg_.n_head_kv * cfg_.n_head_dim,  H);
                ly.f_wv.bind(tarkh_file_, p + "self_attn.v_proj.weight", cfg_.n_head_kv * cfg_.n_head_dim,  H);
                ly.f_wo.bind(tarkh_file_, p + "self_attn.o_proj.weight", H, cfg_.n_head * cfg_.n_head_dim);
                ly.f_q_norm = load_norm_f32(p + "self_attn.q_norm.weight", /*shift_plus_one=*/true, cfg_.n_head_dim);
                ly.f_k_norm = load_norm_f32(p + "self_attn.k_norm.weight", /*shift_plus_one=*/true, cfg_.n_head_dim);

                const std::string idx_qk_name = p + "self_attn.indexer.index_qk_proj.weight";
                if (tarkh_file_.has_tensor(idx_qk_name)) {
                    const int idx_total = (cfg_.indexer_n_heads + cfg_.indexer_kv_heads) * cfg_.indexer_head_dim;
                    ly.f_idx_qk_proj.bind(tarkh_file_, idx_qk_name, idx_total, H);
                    ly.f_idx_q_norm = load_norm_f32(p + "self_attn.indexer.q_layernorm.weight", /*shift_plus_one=*/true, cfg_.indexer_head_dim);
                    ly.f_idx_k_norm = load_norm_f32(p + "self_attn.indexer.k_layernorm.weight", /*shift_plus_one=*/true, cfg_.indexer_head_dim);
                    ly.f_has_indexer = true;
                }
            }

            // MoE + Shared Expert (zero-copy mmap experts; optional dense MLP fallback)
            if (tarkh_file_.has_tensor(p + "mlp.gate.weight")) {
                ly.f_has_moe = true;
                ly.f_router.bind(tarkh_file_, p + "mlp.gate.weight", -1, H);
                const int E = ly.f_router.N;
                cfg_.n_expert = E;
                const int MI = cfg_.n_ff_exp;
                const std::string epfx = p + experts_mod + ".";
                if (tarkh_file_.has_tensor(epfx + "0.gate_up")) {
                    ly.f_exp_gate_up.resize(static_cast<size_t>(E));
                    ly.f_exp_down.resize(static_cast<size_t>(E));
                    for (int e = 0; e < E; ++e) {
                        const std::string es = epfx + std::to_string(e);
                        ly.f_exp_gate_up[static_cast<size_t>(e)].bind(tarkh_file_, es + ".gate_up", 2 * MI, H);
                        ly.f_exp_down[static_cast<size_t>(e)].bind(tarkh_file_,    es + ".down",    H, MI);
                    }
                } else {
                    ly.f_exp_gate.resize(static_cast<size_t>(E));
                    ly.f_exp_up.resize(static_cast<size_t>(E));
                    ly.f_exp_down.resize(static_cast<size_t>(E));
                    for (int e = 0; e < E; ++e) {
                        const std::string es = epfx + std::to_string(e);
                        ly.f_exp_gate[static_cast<size_t>(e)].bind(tarkh_file_, es + ".gate_proj.weight", MI, H);
                        ly.f_exp_up[static_cast<size_t>(e)].bind(tarkh_file_,   es + ".up_proj.weight",   MI, H);
                        ly.f_exp_down[static_cast<size_t>(e)].bind(tarkh_file_, es + ".down_proj.weight", H, MI);
                    }
                }
                if (tarkh_file_.has_tensor(p + "mlp.shared_expert.gate_proj.weight")) {
                    ly.f_has_shexp = true;
                    ly.f_sh_gate.bind(tarkh_file_, p + "mlp.shared_expert.gate_proj.weight", cfg_.n_ff_shexp, H);
                    ly.f_sh_up.bind(tarkh_file_,   p + "mlp.shared_expert.up_proj.weight",   cfg_.n_ff_shexp, H);
                    ly.f_sh_down.bind(tarkh_file_, p + "mlp.shared_expert.down_proj.weight", H, cfg_.n_ff_shexp);
                    if (tarkh_file_.has_tensor(p + "mlp.shared_expert_gate.weight")) {
                        ly.f_sh_gate_inp.bind(tarkh_file_, p + "mlp.shared_expert_gate.weight", 1, H);
                    }
                }
            } else {
                ly.f_has_moe = false;
                ly.f_dense_gate.bind(tarkh_file_, p + "mlp.gate_proj.weight", -1, H);
                ly.f_dense_up.bind(tarkh_file_,   p + "mlp.up_proj.weight",   ly.f_dense_gate.N, H);
                ly.f_dense_down.bind(tarkh_file_, p + "mlp.down_proj.weight", H, ly.f_dense_gate.N);
            }
        }
        attach_tarkh_vk_prefill(vk_tarkh_active_ ? &vk_ : nullptr);

        // 5. KV Cache Initialization (identical to GGUF path)
        {
            const int mf_env = qc::read_mflash_kv_env();
            const bool mf_req = (mf_env == 1) || (opts_.kv_mflash && !opts_.kv_mflash_disable && mf_env != 0);
            use_paged_kv_ = !mf_req && !opts_.kv_spill_dir.empty() && n_full > 0;
        }
        if (use_paged_kv_) {
            std::vector<bool> is_swa(static_cast<size_t>(n_full), false);
            const int hot_toks = std::max(
                PagedKvStore::kPageSize,
                opts_.kv_ram_hot_tokens > 0
                    ? std::min(opts_.max_ctx, opts_.kv_ram_hot_tokens)
                    : std::min(opts_.max_ctx, 8192));
            kv_paged_.init(n_full, is_swa, opts_.max_ctx, 0,
                           cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_spill_dir,
                           hot_toks, opts_.kv_cold_q4, /*enable_quest=*/false);
        }
        if (opts_.kv_binkv_q4) opts_.kv_binkv = true;
        if (opts_.kv_binkv && opts_.kv_sparse_k <= 0) opts_.kv_sparse_k = 256;
        init_mflash_kv_if_enabled(n_full);
        kv_caches_.resize(static_cast<size_t>(n_full));
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const int kvi = full_attn_idx_[static_cast<size_t>(l)];
            if (kvi < 0) continue;
            const auto & ly = layers_[static_cast<size_t>(l)];
            const bool has_qsa = (!opts_.kv_binkv && opts_.kv_sparse_k > 0 && ly.f_has_indexer &&
                                  cfg_.indexer_n_heads == 4 && cfg_.indexer_kv_heads == 1 &&
                                  cfg_.indexer_head_dim == KvCacheQ8::kQsaDim);
            if (use_paged_kv_ || use_mflash_kv_) {
                kv_caches_[static_cast<size_t>(kvi)].init_sparse_only(opts_.max_ctx, cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_k8v4, has_qsa, opts_.kv_binkv);
            } else {
                kv_caches_[static_cast<size_t>(kvi)].init(opts_.max_ctx, cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_k8v4, has_qsa, opts_.kv_binkv);
            }
        }
        publish_kv_ram_bytes();
    }

    void init_quanta_expert_pool(const qc::QuantaPoolMemInfo & mem_snapshot, uint64_t kv_working_bytes) {
        if (!tarkh_mode_ || tarkh_file_.fd() < 0 || !tarkh_file_.file_bytes() || tarkh_file_.file_size() == 0u) {
            return;
        }
        std::vector<int> layer_n_exps(static_cast<size_t>(cfg_.n_layer), 0);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & ly = layers_[static_cast<size_t>(l)];
            if (ly.f_has_moe && ly.f_router.N > 0) {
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
        scfg.tag              = "qwen4";

        auto to_mat_in = [](const qwen4_tarkh_detail::TarkhLinear & W) -> qc::QuantaMatrixInput {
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
            if (!ly.f_has_moe) return false;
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
        if (mode == "cpu") {
            if (vk_.available()) vk_.shutdown();
            return;
        }
        if (vk_.init(/*create_compute_pipelines=*/true, opts_.vk_fp32)) {
            vk_gpu_name_ = vk_.device_name();
            if (vk_.tarkh_ready() && (mode == "hybrid" || vk_.has_host_cached_uma())) {
                vk_tarkh_active_ = true;
            } else {
                vk_.shutdown();
            }
        }
    }

    void attach_tarkh_vk_prefill(AdrenoVk * vk_ptr) {
        tarkh_hc_head_down_.vk_prefill = nullptr;
        tarkh_hc_head_up_.vk_prefill = nullptr;
        tarkh_lm_head_.vk_prefill = vk_ptr;
        for (auto & ly : layers_) {
            ly.f_hc_attn_down.vk_prefill = nullptr;
            ly.f_hc_attn_up.vk_prefill = nullptr;
            ly.f_hc_attn_inject.vk_prefill = nullptr;
            ly.f_hc_ffn_down.vk_prefill = nullptr;
            ly.f_hc_ffn_up.vk_prefill = nullptr;
            ly.f_hc_ffn_inject.vk_prefill = nullptr;
            ly.f_in_proj_qkv.vk_prefill = vk_ptr;
            ly.f_in_proj_z.vk_prefill = vk_ptr;
            ly.f_in_proj_b.vk_prefill = nullptr;
            ly.f_in_proj_a.vk_prefill = nullptr;
            ly.f_ssm_out.vk_prefill = vk_ptr;
            ly.f_wq.vk_prefill = vk_ptr;
            ly.f_wk.vk_prefill = vk_ptr;
            ly.f_wv.vk_prefill = vk_ptr;
            ly.f_wo.vk_prefill = vk_ptr;
            ly.f_idx_qk_proj.vk_prefill = vk_ptr;
            ly.f_ple_key.vk_prefill = vk_ptr;
            ly.f_ple_value.vk_prefill = vk_ptr;
            ly.f_router.vk_prefill = nullptr;
            // Detach vk_prefill from 256 tiny routed MoE experts so all 6 CPU worker threads run 100% lock-free!
            for (auto & e : ly.f_exp_gate_up) e.vk_prefill = nullptr;
            for (auto & e : ly.f_exp_gate) e.vk_prefill = nullptr;
            for (auto & e : ly.f_exp_up) e.vk_prefill = nullptr;
            for (auto & e : ly.f_exp_down) e.vk_prefill = nullptr;
            ly.f_sh_gate_inp.vk_prefill = nullptr;
            ly.f_sh_gate.vk_prefill = vk_ptr;
            ly.f_sh_up.vk_prefill = vk_ptr;
            ly.f_sh_down.vk_prefill = vk_ptr;
            ly.f_dense_gate.vk_prefill = vk_ptr;
            ly.f_dense_up.vk_prefill = vk_ptr;
            ly.f_dense_down.vk_prefill = vk_ptr;
        }
    }

    // Shared QuantInputA8 cache for single-token projections sharing (x, rot_in, sign_in_bits, perm_in)
    const qc::tarkh::QuantInputA8 * tarkh_get_a8(const qwen4_tarkh_detail::TarkhLinear & W,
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
        const int slot = (n_cached < 8) ? n_cached++ : 7;
        auto & s = tarkh_a8_cache_[slot];
        s.K = W.K;
        s.rot_in = W.rot_in;
        s.sign_in_bits = W.sign_in_bits;
        s.perm_in_ptr = W.perm_in_ptr;
        qc::tarkh::quantize_a8_tvq(x, W.K, W.rot_in, W.sign_in_bits, W.perm_in_ptr, W.perm_in_is_u16, need_2d, s.xq, need_hbcq);
        return &s.xq;
    }

    void tarkh_proj_1(const qwen4_tarkh_detail::TarkhLinear & W, const float * x, float * y,
                     int & n_cached, ThreadPool * pool_override = nullptr) {
        ThreadPool * use_pool = pool_override ? pool_override : pool_;
        if (const qc::tarkh::QuantInputA8 * xq = tarkh_get_a8(W, x, n_cached)) {
            W.matvec_preq(*xq, x, y, use_pool);
        } else {
            W.matvec_f32(x, y, use_pool);
        }
    }

    // Shared QuantInputA8 cache for batched projections sharing (X[B, x_stride], rot_in, sign_in_bits, perm_in)
    const qc::tarkh::QuantInputA8 * tarkh_get_a8_batch(const qwen4_tarkh_detail::TarkhLinear & W,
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
        const int slot = (n_cached < 8) ? n_cached++ : 7;
        auto & s = tarkh_a8_batch_cache_[slot];
        s.K = W.K;
        s.rot_in = W.rot_in;
        s.sign_in_bits = W.sign_in_bits;
        s.perm_in_ptr = W.perm_in_ptr;
        s.B = B;
        if (static_cast<int>(s.xqs.size()) < B) s.xqs.resize(static_cast<size_t>(B));
        auto do_q = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                qc::tarkh::quantize_a8_tvq(X + static_cast<size_t>(t) * x_stride, W.K, W.rot_in, W.sign_in_bits,
                                          W.perm_in_ptr, W.perm_in_is_u16, need_2d, s.xqs[static_cast<size_t>(t)], need_hbcq);
            }
        };
        if (pool_ && pool_->n_threads() > 1 && B >= 2 && static_cast<int64_t>(B) * static_cast<int64_t>(W.K) >= 8192) {
            pool_->parallel_steal(B, 1, do_q);
        } else {
            do_q(0, B);
        }
        return s.xqs.data();
    }

    void tarkh_proj_batch(const qwen4_tarkh_detail::TarkhLinear & W, int B,
                         const float * X, int x_stride, float * Y, int y_stride, int & n_cached) {
        if (static_cast<int>(tarkh_xs_tmp_.size()) < B) tarkh_xs_tmp_.resize(static_cast<size_t>(B));
        if (static_cast<int>(tarkh_ys_tmp_.size()) < B) tarkh_ys_tmp_.resize(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            tarkh_xs_tmp_[static_cast<size_t>(t)] = X + static_cast<size_t>(t) * x_stride;
            tarkh_ys_tmp_[static_cast<size_t>(t)] = Y + static_cast<size_t>(t) * y_stride;
        }
        if (const qc::tarkh::QuantInputA8 * xqs = tarkh_get_a8_batch(W, B, X, x_stride, n_cached)) {
            W.matmul_batch_preq(xqs, tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), pool_);
        } else {
            W.matmul_batch_f32(tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), pool_);
        }
    }

    // Zero-RAM on-demand mmap/pread PLE shard row decoder (O(log S) shard lookup!)
    void decode_ple_row_tarkh(uint64_t row, float * dst) const {
        const size_t ns = tarkh_ple_shards_.size();
        if (ns == 0 || row >= tarkh_ple_shard_starts_[ns]) {
            std::memset(dst, 0, static_cast<size_t>(cfg_.ple_head_dim) * sizeof(float));
            return;
        }
        auto it = std::upper_bound(tarkh_ple_shard_starts_.begin() + 1,
                                   tarkh_ple_shard_starts_.end(), row);
        const size_t s = static_cast<size_t>(it - tarkh_ple_shard_starts_.begin()) - 1u;
        const int local_row = static_cast<int>(row - tarkh_ple_shard_starts_[s]);
        tarkh_ple_shards_[s].decode_row(local_row, dst);
    }

    void read_ple_embedding_tarkh(int32_t token_id, float * out_emb) {
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        const int nh = cfg_.ple_n_heads;
        const int hd = cfg_.ple_head_dim;
        const int32_t eos = cfg_.ple_eos_token_id;
        int64_t ctx[8];
        ctx[0] = token_id;
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut && static_cast<int>(tok_history_.size()) >= s) {
                t = tok_history_[tok_history_.size() - static_cast<size_t>(s)];
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        uint64_t rows_stack[64];
        int miss_stack[64];
        std::vector<uint64_t> rows_vec;
        std::vector<int> miss_vec;
        uint64_t * rows = (nh <= 64) ? rows_stack : (rows_vec.resize(static_cast<size_t>(nh)), rows_vec.data());
        int * miss_h = (nh <= 64) ? miss_stack : (miss_vec.resize(static_cast<size_t>(nh)), miss_vec.data());
        int n_miss = 0;
        for (int n = 2; n <= n_gram; ++n) {
            int64_t mixed = static_cast<int64_t>(static_cast<uint64_t>(ctx[0]) * cfg_.ple_mults[0]);
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<int64_t>(static_cast<uint64_t>(ctx[j]) * cfg_.ple_mults[static_cast<size_t>(j)]);
            }
            const int base_h = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base_h + g;
                const uint64_t row = ple_mod_i64(mixed, static_cast<int64_t>(cfg_.ple_vsizes[static_cast<size_t>(h)])) +
                                     cfg_.ple_offsets[static_cast<size_t>(h)];
                rows[h] = row;
                if (!tarkh_ple_cache_.lookup(row, out_emb + static_cast<size_t>(h) * hd)) {
                    miss_h[n_miss++] = h;
                }
            }
        }
        if (n_miss > 0) {
            auto fetch = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    const int h = miss_h[m];
                    decode_ple_row_tarkh(rows[h], out_emb + static_cast<size_t>(h) * hd);
                }
            };
            if (pool_ && pool_->n_threads() > 1 && n_miss >= 2) {
                pool_->parallel_steal(n_miss, 1, fetch);
            } else {
                fetch(0, n_miss);
            }
            if (tarkh_ple_cache_.enabled()) {
                for (int m = 0; m < n_miss; ++m) {
                    const int h = miss_h[m];
                    tarkh_ple_cache_.insert(rows[h], out_emb + static_cast<size_t>(h) * hd);
                }
            }
        }
    }

    void read_ple_batch_tarkh(const int32_t * tokens, int B, size_t hist_base, float * ple_b) {
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        const int nh = cfg_.ple_n_heads;
        const int hd = cfg_.ple_head_dim;
        const int ple_dim = nh * hd;
        const int32_t eos = cfg_.ple_eos_token_id;
        const size_t total = static_cast<size_t>(B) * static_cast<size_t>(nh);
        if (ba_.ple_rows.size() < total) ba_.ple_rows.resize(total);
        ba_.ple_misses.clear();

        for (int t = 0; t < B; ++t) {
            int64_t ctx[8];
            ctx[0] = tokens[t];
            bool cut = false;
            if (spec_tree_mode_) {
                const int dep = tree_depth_[static_cast<size_t>(t)];
                const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                for (int s = 1; s < n_gram; ++s) {
                    int32_t tok = -1;
                    if (!cut) {
                        if (s <= dep) {
                            tok = tokens[ancs[dep - s]];
                        } else {
                            const size_t hback = static_cast<size_t>(s - dep);
                            if (hist_base >= hback) tok = tok_history_[hist_base - hback];
                        }
                    }
                    cut = cut || tok < 0 || tok == eos;
                    ctx[s] = cut ? eos : tok;
                }
            } else {
                const size_t cur_hist_len = hist_base + static_cast<size_t>(t);
                for (int s = 1; s < n_gram; ++s) {
                    int32_t tok = -1;
                    if (!cut && cur_hist_len >= static_cast<size_t>(s)) {
                        tok = tok_history_[cur_hist_len - static_cast<size_t>(s)];
                    }
                    cut = cut || tok < 0 || tok == eos;
                    ctx[s] = cut ? eos : tok;
                }
            }
            float * out_emb = ple_b + static_cast<size_t>(t) * ple_dim;
            for (int n = 2; n <= n_gram; ++n) {
                int64_t mixed = static_cast<int64_t>(static_cast<uint64_t>(ctx[0]) * cfg_.ple_mults[0]);
                for (int j = 1; j < n; ++j) {
                    mixed ^= static_cast<int64_t>(static_cast<uint64_t>(ctx[j]) * cfg_.ple_mults[static_cast<size_t>(j)]);
                }
                const int base_h = (n - 2) * per_gram;
                for (int g = 0; g < per_gram; ++g) {
                    const int h = base_h + g;
                    const int idx = t * nh + h;
                    const uint64_t row = ple_mod_i64(mixed, static_cast<int64_t>(cfg_.ple_vsizes[static_cast<size_t>(h)])) +
                                         cfg_.ple_offsets[static_cast<size_t>(h)];
                    ba_.ple_rows[static_cast<size_t>(idx)] = row;
                    if (!tarkh_ple_cache_.lookup(row, out_emb + static_cast<size_t>(h) * hd)) {
                        ba_.ple_misses.push_back(idx);
                    }
                }
            }
        }
        const int n_miss = static_cast<int>(ba_.ple_misses.size());
        if (n_miss > 0) {
            auto fetch = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    const int idx = ba_.ple_misses[static_cast<size_t>(m)];
                    decode_ple_row_tarkh(ba_.ple_rows[static_cast<size_t>(idx)],
                                         ple_b + static_cast<size_t>(idx) * hd);
                }
            };
            if (pool_ && pool_->n_threads() > 1 && n_miss >= 2) {
                const int grain = std::max(1, n_miss / (pool_->n_threads() * 4));
                pool_->parallel_steal(n_miss, grain, fetch);
            } else {
                fetch(0, n_miss);
            }
            if (tarkh_ple_cache_.enabled()) {
                for (int m = 0; m < n_miss; ++m) {
                    const int idx = ba_.ple_misses[static_cast<size_t>(m)];
                    tarkh_ple_cache_.insert(ba_.ple_rows[static_cast<size_t>(idx)],
                                            ple_b + static_cast<size_t>(idx) * hd);
                }
            }
        }
    }

    void run_ple_block_tarkh(const Qwen4Layer & ly, const float * emb, float * res_hc) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        auto & key = ple_key_buf_;
        auto & val = ple_val_buf_;
        auto & qry = ple_qry_buf_;
        auto & gated = ple_gated_buf_;
        auto & normed = ple_normed_buf_;

        int n_a8 = 0;
        tarkh_proj_1(ly.f_ple_key,   emb, key.data(), n_a8);
        tarkh_proj_1(ly.f_ple_value, emb, val.data(), n_a8);

        const float * wk = ly.f_ple_norm_key.data();
        const float * wq = ly.f_ple_norm_query.data();
        const float * wc = ly.f_ple_norm_conv.data();
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(key.data() + c * H, wk + c * H, key.data() + c * H, H, cfg_.rms_eps);
            rmsnorm_1d(res_hc + c * H,     wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
            float s = dot_f32_1r(H, key.data() + c * H, qry.data() + c * H) * inv_sqrt_h;
            const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
            for (int i = 0; i < H; ++i) gated[static_cast<size_t>(c * H + i)] = val[static_cast<size_t>(i)] * g;
            rmsnorm_1d(gated.data() + c * H, wc + c * H, normed.data() + c * H, H, cfg_.rms_eps);
        }

        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;
        const int cur_slot = ple_hist_pos_ % ring_len;
        std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed.data(),
                    static_cast<size_t>(HC_DIM) * sizeof(float));

        const float * wconv = ly.f_ple_conv1d.data();
        for (int ch = 0; ch < HC_DIM; ++ch) {
            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                const int back = (kern - 1 - k) * dil;
                if (ple_hist_pos_ >= back) {
                    const int slot = (ple_hist_pos_ - back) % ring_len;
                    acc += wconv[ch * kern + k] * ple_conv_hist_[static_cast<size_t>(slot) * HC_DIM + ch];
                }
            }
            res_hc[ch] += gated[static_cast<size_t>(ch)] + silu_f(acc);
        }
        ple_hist_pos_ += 1;
    }

    void run_ple_batch_tarkh(const Qwen4Layer & ly, int B, const float * emb_b, float * res_b) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        const int ple_dim = cfg_.ple_n_heads * cfg_.ple_head_dim;
        float * key_b = ba_.ple_key_b.data();
        float * val_b = ba_.ple_val_b.data();

        int n_a8 = 0;
        // Tarkh-Turbo v16.13: Single-barrier Fused PLE key+value projection (shared QuantInputA8!) + Parallel per-token PLE gate/RMSNorm!
        const bool can_fuse_ple = pool_ && pool_->n_threads() > 1 && B <= 64 &&
            ly.f_ple_key.kind == qc::tarkh::StorageKind::TarkhVQ &&
            ly.f_ple_value.kind == qc::tarkh::StorageKind::TarkhVQ &&
            ly.f_ple_key.shares_input_rot(ly.f_ple_value);
        if (can_fuse_ple) {
            if (const qc::tarkh::QuantInputA8 * xqs = tarkh_get_a8_batch(ly.f_ple_key, B, emb_b, ple_dim, n_a8)) {
                float * ykp[64];
                float * yvp[64];
                for (int t = 0; t < B; ++t) {
                    ykp[t] = key_b + static_cast<size_t>(t) * HC_DIM;
                    yvp[t] = val_b + static_cast<size_t>(t) * H;
                }
                qc::tarkh::TvqPreparedBatch pk, pv;
                pk.prepare(ly.f_ple_key.tvq, xqs, B);
                pv.prepare(ly.f_ple_value.tvq, xqs, B);
                const int nk = ly.f_ple_key.N, nv = ly.f_ple_value.N;
                pool_->parallel_steal(nk + nv, 64, [&](int r0, int r1) {
                    if (r0 < nk) pk.eval_rows(ly.f_ple_key.tvq, r0, std::min(r1, nk), ykp);
                    if (r1 > nk) pv.eval_rows(ly.f_ple_value.tvq, std::max(0, r0 - nk), r1 - nk, yvp);
                });
            } else {
                tarkh_proj_batch(ly.f_ple_key,   B, emb_b, ple_dim, key_b, HC_DIM, n_a8);
                tarkh_proj_batch(ly.f_ple_value, B, emb_b, ple_dim, val_b, H,      n_a8);
            }
        } else {
            tarkh_proj_batch(ly.f_ple_key,   B, emb_b, ple_dim, key_b, HC_DIM, n_a8);
            tarkh_proj_batch(ly.f_ple_value, B, emb_b, ple_dim, val_b, H,      n_a8);
        }

        const float * wk = ly.f_ple_norm_key.data();
        const float * wq = ly.f_ple_norm_query.data();
        const float * wc = ly.f_ple_norm_conv.data();
        const float * wconv = ly.f_ple_conv1d.data();
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;

        if (spec_recording_) spec_rec_ple_.resize(static_cast<size_t>(B) * HC_DIM);
        static thread_local std::vector<float> tl_gated_b, tl_normed_b;
        const size_t need_ple_b = static_cast<size_t>(B) * static_cast<size_t>(HC_DIM);
        if (tl_gated_b.size() < need_ple_b) tl_gated_b.resize(need_ple_b);
        if (tl_normed_b.size() < need_ple_b) tl_normed_b.resize(need_ple_b);
        float * gated_b_ptr = tl_gated_b.data();
        float * normed_b_ptr = tl_normed_b.data();
        auto do_ple_gate = [&](int t0, int t1) {
            static thread_local std::vector<float> qry;
            if (static_cast<int>(qry.size()) < HC_DIM) qry.resize(static_cast<size_t>(HC_DIM));
            for (int t = t0; t < t1; ++t) {
                float * key = key_b + static_cast<size_t>(t) * HC_DIM;
                const float * val = val_b + static_cast<size_t>(t) * H;
                const float * res_hc = res_b + static_cast<size_t>(t) * HC_DIM;
                float * gated = gated_b_ptr + static_cast<size_t>(t) * HC_DIM;
                float * normed = normed_b_ptr + static_cast<size_t>(t) * HC_DIM;
                for (int c = 0; c < HC; ++c) {
                    rmsnorm_1d(key + c * H,    wk + c * H, key + c * H,        H, cfg_.rms_eps);
                    rmsnorm_1d(res_hc + c * H, wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
                    float s = dot_f32_1r(H, key + c * H, qry.data() + c * H) * inv_sqrt_h;
                    const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
                    const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
                    for (int i = 0; i < H; ++i) gated[c * H + i] = val[i] * g;
                    rmsnorm_1d(gated + c * H, wc + c * H, normed + c * H, H, cfg_.rms_eps);
                }
                if (spec_recording_) {
                    std::memcpy(spec_rec_ple_.data() + static_cast<size_t>(t) * HC_DIM, normed,
                                static_cast<size_t>(HC_DIM) * sizeof(float));
                }
            }
        };
        if (pool_ && pool_->n_threads() > 1 && B >= 2) pool_->parallel_steal(B, 1, do_ple_gate);
        else do_ple_gate(0, B);

        for (int t = 0; t < B; ++t) {
            float * res_hc = res_b + static_cast<size_t>(t) * HC_DIM;
            const float * gated = gated_b_ptr + static_cast<size_t>(t) * HC_DIM;
            const float * normed = normed_b_ptr + static_cast<size_t>(t) * HC_DIM;
            if (spec_tree_mode_) {
                const int dep = tree_depth_[static_cast<size_t>(t)];
                const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                const float * tap_ptr[8] = {};
                for (int k = 0; k < kern; ++k) {
                    const int back = (kern - 1 - k) * dil;
                    if (back <= dep) {
                        const int anc = ancs[dep - back];
                        tap_ptr[k] = spec_rec_ple_.data() + static_cast<size_t>(anc) * HC_DIM;
                    } else {
                        const int hback = back - dep;
                        if (ple_hist_pos_ >= hback) {
                            const int slot = (ple_hist_pos_ - hback) % ring_len;
                            tap_ptr[k] = ple_conv_hist_.data() + static_cast<size_t>(slot) * HC_DIM;
                        }
                    }
                }
#if defined(__aarch64__)
                int ch = 0;
                for (; ch + 3 < HC_DIM; ch += 4) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (int k = 0; k < kern; ++k) {
                        if (tap_ptr[k]) {
                            a0 += wconv[(ch + 0) * kern + k] * tap_ptr[k][ch + 0];
                            a1 += wconv[(ch + 1) * kern + k] * tap_ptr[k][ch + 1];
                            a2 += wconv[(ch + 2) * kern + k] * tap_ptr[k][ch + 2];
                            a3 += wconv[(ch + 3) * kern + k] * tap_ptr[k][ch + 3];
                        }
                    }
                    const float tmp[4] = { a0, a1, a2, a3 };
                    const float32x4_t sv = neon_silu_f32x4(vld1q_f32(tmp));
                    vst1q_f32(res_hc + ch, vaddq_f32(vld1q_f32(res_hc + ch), vaddq_f32(vld1q_f32(gated + ch), sv)));
                }
                for (; ch < HC_DIM; ++ch) {
                    float acc = 0.0f;
                    for (int k = 0; k < kern; ++k) if (tap_ptr[k]) acc += wconv[ch * kern + k] * tap_ptr[k][ch];
                    res_hc[ch] += gated[ch] + silu_f(acc);
                }
#else
                for (int ch = 0; ch < HC_DIM; ++ch) {
                    float acc = 0.0f;
                    for (int k = 0; k < kern; ++k) {
                        if (tap_ptr[k]) acc += wconv[ch * kern + k] * tap_ptr[k][ch];
                    }
                    res_hc[ch] += gated[ch] + silu_f(acc);
                }
#endif
            } else {
                const int cur_slot = ple_hist_pos_ % ring_len;
                std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed,
                            static_cast<size_t>(HC_DIM) * sizeof(float));
                const float * tap_ptr[8] = {};
                for (int k = 0; k < kern; ++k) {
                    const int back = (kern - 1 - k) * dil;
                    if (ple_hist_pos_ >= back) {
                        const int slot = (ple_hist_pos_ - back) % ring_len;
                        tap_ptr[k] = ple_conv_hist_.data() + static_cast<size_t>(slot) * HC_DIM;
                    }
                }
#if defined(__aarch64__)
                int ch = 0;
                for (; ch + 3 < HC_DIM; ch += 4) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (int k = 0; k < kern; ++k) {
                        if (tap_ptr[k]) {
                            a0 += wconv[(ch + 0) * kern + k] * tap_ptr[k][ch + 0];
                            a1 += wconv[(ch + 1) * kern + k] * tap_ptr[k][ch + 1];
                            a2 += wconv[(ch + 2) * kern + k] * tap_ptr[k][ch + 2];
                            a3 += wconv[(ch + 3) * kern + k] * tap_ptr[k][ch + 3];
                        }
                    }
                    const float tmp[4] = { a0, a1, a2, a3 };
                    const float32x4_t sv = neon_silu_f32x4(vld1q_f32(tmp));
                    vst1q_f32(res_hc + ch, vaddq_f32(vld1q_f32(res_hc + ch), vaddq_f32(vld1q_f32(gated + ch), sv)));
                }
                for (; ch < HC_DIM; ++ch) {
                    float acc = 0.0f;
                    for (int k = 0; k < kern; ++k) if (tap_ptr[k]) acc += wconv[ch * kern + k] * tap_ptr[k][ch];
                    res_hc[ch] += gated[ch] + silu_f(acc);
                }
#else
                for (int ch = 0; ch < HC_DIM; ++ch) {
                    float acc = 0.0f;
                    for (int k = 0; k < kern; ++k) {
                        if (tap_ptr[k]) acc += wconv[ch * kern + k] * tap_ptr[k][ch];
                    }
                    res_hc[ch] += gated[ch] + silu_f(acc);
                }
#endif
                ple_hist_pos_ += 1;
            }
        }
    }

    void run_hc_mix_tarkh(const float * res_hc, const float * wn,
                         const qwen4_tarkh_detail::TarkhLinear & w_down,
                         const qwen4_tarkh_detail::TarkhLinear * w_inj,
                         const qwen4_tarkh_detail::TarkhLinear & w_up,
                         float * out_mixed, float * out_inj) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        const float inv_hc = 1.0f / static_cast<float>(HC);

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(res_hc + c * H, wn + c * H, hc_xn_.data() + c * H, H, cfg_.rms_eps);
        }
        int n_a8 = 0;
        const bool do_inj = (out_inj && w_inj && w_inj->valid());
        // Tarkh v2.1 L1: Fuse w_down ([16, 8192]) + w_inj ([4, 8192]) exact_i8 into ONE quantize_row_i8
        // and ONE parallel_steal barrier (-80 barriers/tok & -80 redundant quantize_row_i8 calls in B=1!).
        const bool can_fuse_down_inj_i8 = do_inj && HC_DIM <= 16384 &&
            w_down.kind == qc::tarkh::StorageKind::Exact && !w_down.exact_i8.empty() &&
            w_inj->kind == qc::tarkh::StorageKind::Exact && !w_inj->exact_i8.empty() &&
            w_down.K == HC_DIM && w_inj->K == HC_DIM;
        if (can_fuse_down_inj_i8) {
            alignas(64) int8_t xq[16384];
            const float xsc = qwen4_tarkh_detail::TarkhLinear::quantize_row_i8(hc_xn_.data(), HC_DIM, xq);
            const int nd = w_down.N;
            const int ni = w_inj->N;
            const int total_r = nd + ni;
            auto work = [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    if (r < nd) {
                        const int8_t * w = w_down.exact_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(HC_DIM);
                        const int32_t s = qwen4_tarkh_detail::TarkhLinear::dot_i8_i8_exact(w, xq, HC_DIM);
                        hc_lo_inj_[static_cast<size_t>(r)] = silu_f((static_cast<float>(s) * (w_down.exact_i8_scale[static_cast<size_t>(r)] * xsc)) * inv_hc);
                    } else {
                        const int c = r - nd;
                        const int8_t * w = w_inj->exact_i8.data() + static_cast<size_t>(c) * static_cast<size_t>(HC_DIM);
                        const int32_t s = qwen4_tarkh_detail::TarkhLinear::dot_i8_i8_exact(w, xq, HC_DIM);
                        out_inj[c] = (static_cast<float>(s) * (w_inj->exact_i8_scale[static_cast<size_t>(c)] * xsc)) * inv_hc;
                    }
                }
            };
            if (pool_ && pool_->n_threads() > 1 && total_r >= 16) {
                pool_->parallel_steal(total_r, std::max(1, total_r / (pool_->n_threads() * 4)), work);
            } else {
                work(0, total_r);
            }
        } else {
            tarkh_proj_1(w_down, hc_xn_.data(), hc_lo_inj_.data(), n_a8);
            for (int i = 0; i < cfg_.hc_lr; ++i) hc_lo_inj_[static_cast<size_t>(i)] = silu_f(hc_lo_inj_[static_cast<size_t>(i)] * inv_hc);
            if (do_inj) {
                tarkh_proj_1(*w_inj, hc_xn_.data(), out_inj, n_a8);
                for (int c = 0; c < HC; ++c) out_inj[c] *= inv_hc;
            }
        }
        int n_a8_up = 0;
        // Tarkh v2.1 L1: Port single-barrier fused HC w_up + parallel sigmoid*xn mix to B=1
        // (parallelizes 655K sigmoid_f/tok across all cores while hc_gate_ stays L1-hot!).
        const bool can_fuse_up_mix = pool_ && pool_->n_threads() > 1 && HC == 4 && (H & 3) == 0 &&
            w_up.kind == qc::tarkh::StorageKind::TarkhVQ && w_up.N == HC_DIM && w_up.tvq.rot_out <= 1;
        if (can_fuse_up_mix) {
            if (const qc::tarkh::QuantInputA8 * xq_up = tarkh_get_a8(w_up, hc_lo_inj_.data(), n_a8_up)) {
                float * yg[1] = { hc_gate_.data() };
                const float * xn = hc_xn_.data();
                const float * gt = hc_gate_.data();
                qc::tarkh::TvqPreparedBatch pup;
                pup.prepare(w_up.tvq, xq_up, 1);
                pool_->parallel_steal(H, 64, [&](int i0, int i1) {
                    for (int c = 0; c < 4; ++c) {
                        pup.eval_rows(w_up.tvq, c * H + i0, c * H + i1, yg);
                    }
#if defined(__aarch64__)
                    const float32x4_t v_inv = vdupq_n_f32(inv_hc);
                    for (int i = i0; i < i1; i += 4) {
                        float32x4_t s = vmulq_f32(vld1q_f32(xn + 0 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 0 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 1 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 1 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 2 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 2 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 3 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 3 * H + i)));
                        vst1q_f32(out_mixed + i, vmulq_f32(s, v_inv));
                    }
#else
                    for (int i = i0; i < i1; ++i) {
                        float s = xn[0 * H + i] * sigmoid_f(gt[0 * H + i])
                                + xn[1 * H + i] * sigmoid_f(gt[1 * H + i])
                                + xn[2 * H + i] * sigmoid_f(gt[2 * H + i])
                                + xn[3 * H + i] * sigmoid_f(gt[3 * H + i]);
                        out_mixed[i] = s * inv_hc;
                    }
#endif
                });
                return;
            }
        }
        tarkh_proj_1(w_up, hc_lo_inj_.data(), hc_gate_.data(), n_a8_up);
#if defined(__aarch64__)
        if (HC == 4 && (H & 3) == 0) {
            const float * x0 = hc_xn_.data() + 0 * H, * x1 = hc_xn_.data() + 1 * H;
            const float * x2 = hc_xn_.data() + 2 * H, * x3 = hc_xn_.data() + 3 * H;
            const float * g0 = hc_gate_.data() + 0 * H, * g1 = hc_gate_.data() + 1 * H;
            const float * g2 = hc_gate_.data() + 2 * H, * g3 = hc_gate_.data() + 3 * H;
            const float32x4_t v_inv = vdupq_n_f32(inv_hc);
            for (int i = 0; i < H; i += 4) {
                float32x4_t s = vmulq_f32(vld1q_f32(x0 + i), neon_sigmoid_f32x4(vld1q_f32(g0 + i)));
                s = vfmaq_f32(s, vld1q_f32(x1 + i), neon_sigmoid_f32x4(vld1q_f32(g1 + i)));
                s = vfmaq_f32(s, vld1q_f32(x2 + i), neon_sigmoid_f32x4(vld1q_f32(g2 + i)));
                s = vfmaq_f32(s, vld1q_f32(x3 + i), neon_sigmoid_f32x4(vld1q_f32(g3 + i)));
                vst1q_f32(out_mixed + i, vmulq_f32(s, v_inv));
            }
            return;
        }
#endif
        for (int i = 0; i < H; ++i) {
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) {
                const size_t idx = static_cast<size_t>(c) * H + static_cast<size_t>(i);
                s += hc_xn_[idx] * sigmoid_f(hc_gate_[idx]);
            }
            out_mixed[i] = s * inv_hc;
        }
    }

    void run_hc_mix_batch_tarkh(int B, const float * res_b, const float * wn,
                               const qwen4_tarkh_detail::TarkhLinear & w_down,
                               const qwen4_tarkh_detail::TarkhLinear * w_inj,
                               const qwen4_tarkh_detail::TarkhLinear & w_up,
                               float * out_mixed_b, float * out_inj_b,
                               float * mut_res_b = nullptr, const float * add_out_b = nullptr,
                               const float * add_inj_b = nullptr,
                               float * pre_tap_dst = nullptr, size_t pre_tap_stride = 0) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        const int LR = cfg_.hc_lr;
        const float inv_hc = 1.0f / static_cast<float>(HC);

        float * xn_b = ba_.xn_b.data();
        const bool down_a8 = w_down.uses_a8();
        const bool do_inj = (out_inj_b && w_inj && w_inj->valid());
        const bool inj_exact_i8  = (do_inj && w_inj->kind == qc::tarkh::StorageKind::Exact && !w_inj->exact_i8.empty() && HC_DIM <= 16384);
        const bool inj_exact_f32 = (do_inj && !inj_exact_i8 && w_inj->kind == qc::tarkh::StorageKind::Exact && !w_inj->exact_f32.empty());
        const bool do_pre_comb   = (mut_res_b != nullptr && add_out_b != nullptr && add_inj_b != nullptr);
        auto & a8_slot = tarkh_a8_batch_cache_[0];
        if (down_a8) {
            a8_slot.K = w_down.K;
            a8_slot.rot_in = w_down.rot_in;
            a8_slot.sign_in_bits = w_down.sign_in_bits;
            a8_slot.perm_in_ptr = w_down.perm_in_ptr;
            a8_slot.B = B;
            if (static_cast<int>(a8_slot.xqs.size()) < B) a8_slot.xqs.resize(static_cast<size_t>(B));
        }
        const bool down_need_2d = down_a8 && w_down.needs_tvq2d();
        const bool down_need_hbcq = down_a8 && w_down.needs_hbcq();
        // Tarkh-Turbo v16.14 + v2.1 L1: Fuse optional hc_combine_inplace (+ optional DF2 tap) + HC RMSNorm
        // + inline INT8/FP32 block_inject + w_down A8 rotation/quantize while res_b[t] & xn_b[t] stay 100% L1D-hot!
        auto do_norm_inj_q = [&](int t0, int t1) {
            alignas(64) int8_t xq_inj[16384];
            for (int t = t0; t < t1; ++t) {
                float * xt = xn_b + static_cast<size_t>(t) * HC_DIM;
                float amax_xt = 0.0f;
#if defined(__aarch64__)
                if (do_pre_comb && HC == 4 && (H & 15) == 0 && !pre_tap_dst) {
                    float * rt_mut = mut_res_b + static_cast<size_t>(t) * HC_DIM;
                    const float * bo = add_out_b + static_cast<size_t>(t) * H;
                    const float * a_inj = add_inj_b + static_cast<size_t>(t) * HC;
                    float32x4_t m0 = vdupq_n_f32(0), m1 = vdupq_n_f32(0), m2 = vdupq_n_f32(0), m3 = vdupq_n_f32(0);
                    for (int c = 0; c < 4; ++c) {
                        const float32x4_t wc = vdupq_n_f32(2.0f * sigmoid_f(a_inj[c]));
                        float * dc = rt_mut + c * H;
                        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
                        for (int i = 0; i < H; i += 16) {
                            float32x4_t r0 = vfmaq_f32(vld1q_f32(dc + i +  0), vld1q_f32(bo + i +  0), wc);
                            float32x4_t r1 = vfmaq_f32(vld1q_f32(dc + i +  4), vld1q_f32(bo + i +  4), wc);
                            float32x4_t r2 = vfmaq_f32(vld1q_f32(dc + i +  8), vld1q_f32(bo + i +  8), wc);
                            float32x4_t r3 = vfmaq_f32(vld1q_f32(dc + i + 12), vld1q_f32(bo + i + 12), wc);
                            vst1q_f32(dc + i +  0, r0); vst1q_f32(dc + i +  4, r1);
                            vst1q_f32(dc + i +  8, r2); vst1q_f32(dc + i + 12, r3);
                            s0 = vfmaq_f32(s0, r0, r0); s1 = vfmaq_f32(s1, r1, r1);
                            s2 = vfmaq_f32(s2, r2, r2); s3 = vfmaq_f32(s3, r3, r3);
                        }
                        const float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
                        const float inv = 1.0f / std::sqrt(ss / H + cfg_.rms_eps);
                        const float32x4_t vinv = vdupq_n_f32(inv);
                        const float * wc_n = wn + c * H;
                        float * xtc = xt + c * H;
                        for (int i = 0; i < H; i += 16) {
                            float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(dc + i +  0), vinv), vld1q_f32(wc_n + i +  0));
                            float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(dc + i +  4), vinv), vld1q_f32(wc_n + i +  4));
                            float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(dc + i +  8), vinv), vld1q_f32(wc_n + i +  8));
                            float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(dc + i + 12), vinv), vld1q_f32(wc_n + i + 12));
                            vst1q_f32(xtc + i +  0, y0); vst1q_f32(xtc + i +  4, y1);
                            vst1q_f32(xtc + i +  8, y2); vst1q_f32(xtc + i + 12, y3);
                            m0 = vmaxq_f32(m0, vabsq_f32(y0)); m1 = vmaxq_f32(m1, vabsq_f32(y1));
                            m2 = vmaxq_f32(m2, vabsq_f32(y2)); m3 = vmaxq_f32(m3, vabsq_f32(y3));
                        }
                    }
                    amax_xt = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
                } else
#endif
                {
                    if (do_pre_comb) {
                        float * rt_mut = mut_res_b + static_cast<size_t>(t) * HC_DIM;
                        hc_combine_inplace(rt_mut,
                                           add_out_b + static_cast<size_t>(t) * H,
                                           add_inj_b + static_cast<size_t>(t) * HC);
                        if (pre_tap_dst) {
                            float * dst = pre_tap_dst + static_cast<size_t>(t) * pre_tap_stride;
                            for (int i = 0; i < H; ++i) {
                                float s = 0.0f;
                                for (int c = 0; c < HC; ++c) s += rt_mut[static_cast<size_t>(c) * H + i];
                                dst[i] = s * inv_hc;
                            }
                        }
                    }
                    const float * rt = do_pre_comb ? (mut_res_b + static_cast<size_t>(t) * HC_DIM)
                                                   : (res_b + static_cast<size_t>(t) * HC_DIM);
                    if (inj_exact_i8) {
                        for (int c = 0; c < HC; ++c) {
                            const float cm = rmsnorm_1d_amax(rt + c * H, wn + c * H, xt + c * H, H, cfg_.rms_eps);
                            if (cm > amax_xt) amax_xt = cm;
                        }
                    } else {
                        for (int c = 0; c < HC; ++c) {
                            rmsnorm_1d(rt + c * H, wn + c * H, xt + c * H, H, cfg_.rms_eps);
                        }
                    }
                }
                if (inj_exact_i8) {
                    const float xsc = qwen4_tarkh_detail::TarkhLinear::quantize_row_i8_with_amax(xt, HC_DIM, amax_xt, xq_inj);
                    float * oinj = out_inj_b + static_cast<size_t>(t) * HC;
                    if (HC == 4) {
                        int32_t s4[4];
                        qwen4_tarkh_detail::TarkhLinear::dot_i8_i8_4rows_exact(w_inj->exact_i8.data(), xq_inj, HC_DIM, s4);
                        for (int c = 0; c < 4; ++c) {
                            oinj[c] = (static_cast<float>(s4[c]) * (w_inj->exact_i8_scale[static_cast<size_t>(c)] * xsc)) * inv_hc;
                        }
                    } else {
                        for (int c = 0; c < HC; ++c) {
                            const int8_t * wi = w_inj->exact_i8.data() + static_cast<size_t>(c) * static_cast<size_t>(HC_DIM);
                            const int32_t s = qwen4_tarkh_detail::TarkhLinear::dot_i8_i8_exact(wi, xq_inj, HC_DIM);
                            oinj[c] = (static_cast<float>(s) * (w_inj->exact_i8_scale[static_cast<size_t>(c)] * xsc)) * inv_hc;
                        }
                    }
                } else if (inj_exact_f32) {
                    float * oinj = out_inj_b + static_cast<size_t>(t) * HC;
                    for (int c = 0; c < HC; ++c) {
                        const float * wi = w_inj->exact_f32.data() + static_cast<size_t>(c) * static_cast<size_t>(HC_DIM);
                        oinj[c] = dot_f32_1r(HC_DIM, wi, xt) * inv_hc;
                    }
                }
                if (down_a8) {
                    qc::tarkh::quantize_a8_tvq(xt, w_down.K, w_down.rot_in, w_down.sign_in_bits,
                                              w_down.perm_in_ptr, w_down.perm_in_is_u16, down_need_2d,
                                              a8_slot.xqs[static_cast<size_t>(t)], down_need_hbcq);
                }
            }
        };
        if (B >= 2) pool_->parallel_steal(B, 1, do_norm_inj_q);
        else do_norm_inj_q(0, B);

        float * lo_b = ba_.lo_b.data();
        if (static_cast<int>(tarkh_xs_tmp_.size()) < B) tarkh_xs_tmp_.resize(static_cast<size_t>(B));
        if (static_cast<int>(tarkh_ys_tmp_.size()) < B) tarkh_ys_tmp_.resize(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            tarkh_xs_tmp_[static_cast<size_t>(t)] = xn_b + static_cast<size_t>(t) * HC_DIM;
            tarkh_ys_tmp_[static_cast<size_t>(t)] = lo_b + static_cast<size_t>(t) * LR;
        }
        if (down_a8) {
            w_down.matmul_batch_preq(a8_slot.xqs.data(), tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), pool_);
        } else {
            w_down.matmul_batch_f32(tarkh_xs_tmp_.data(), B, tarkh_ys_tmp_.data(), pool_);
        }
        const int n_lo = B * LR;
        for (int i = 0; i < n_lo; ++i) lo_b[i] = silu_f(lo_b[i] * inv_hc);
        if (do_inj && !inj_exact_i8 && !inj_exact_f32) {
            int n_a8 = down_a8 ? 1 : 0;
            tarkh_proj_batch(*w_inj, B, xn_b, HC_DIM, out_inj_b, HC, n_a8);
            for (int i = 0; i < B * HC; ++i) out_inj_b[i] *= inv_hc;
        }

        float * gate_b = ba_.gate_b.data();
        int n_a8_up = 0;
        // Tarkh-Turbo v16.15: Single-barrier Fused HC w_up + sigmoid*xn mix (grain 64 -> optimal 4-core steal balance!)
        const bool can_fuse_up_mix = pool_ && pool_->n_threads() > 1 && HC == 4 && B <= 64 && (H & 3) == 0 &&
            w_up.kind == qc::tarkh::StorageKind::TarkhVQ && w_up.N == HC_DIM;
        if (can_fuse_up_mix) {
            if (const qc::tarkh::QuantInputA8 * xqs_up = tarkh_get_a8_batch(w_up, B, lo_b, LR, n_a8_up)) {
                float * yg_ptrs[64];
                for (int t = 0; t < B; ++t) yg_ptrs[t] = gate_b + static_cast<size_t>(t) * HC_DIM;
                qc::tarkh::TvqPreparedBatch pup;
                pup.prepare(w_up.tvq, xqs_up, B);
                pool_->parallel_steal(H, 64, [&](int i0, int i1) {
                    for (int c = 0; c < 4; ++c) {
                        pup.eval_rows(w_up.tvq, c * H + i0, c * H + i1, yg_ptrs);
                    }
                    for (int t = 0; t < B; ++t) {
                        const float * xn = xn_b + static_cast<size_t>(t) * HC_DIM;
                        const float * gt = yg_ptrs[t];
                        float * om = out_mixed_b + static_cast<size_t>(t) * H;
#if defined(__aarch64__)
                        const float32x4_t v_inv = vdupq_n_f32(inv_hc);
                        for (int i = i0; i < i1; i += 4) {
                            float32x4_t s = vmulq_f32(vld1q_f32(xn + 0 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 0 * H + i)));
                            s = vfmaq_f32(s, vld1q_f32(xn + 1 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 1 * H + i)));
                            s = vfmaq_f32(s, vld1q_f32(xn + 2 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 2 * H + i)));
                            s = vfmaq_f32(s, vld1q_f32(xn + 3 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 3 * H + i)));
                            vst1q_f32(om + i, vmulq_f32(s, v_inv));
                        }
#else
                        for (int i = i0; i < i1; ++i) {
                            float s = xn[0 * H + i] * sigmoid_f(gt[0 * H + i])
                                    + xn[1 * H + i] * sigmoid_f(gt[1 * H + i])
                                    + xn[2 * H + i] * sigmoid_f(gt[2 * H + i])
                                    + xn[3 * H + i] * sigmoid_f(gt[3 * H + i]);
                            om[i] = s * inv_hc;
                        }
#endif
                    }
                });
                return;
            }
        }
        tarkh_proj_batch(w_up, B, lo_b, LR, gate_b, HC_DIM, n_a8_up);

        auto do_mix = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const float * xn = xn_b + static_cast<size_t>(t) * HC_DIM;
                const float * gt = gate_b + static_cast<size_t>(t) * HC_DIM;
                float * om = out_mixed_b + static_cast<size_t>(t) * H;
#if defined(__aarch64__)
                if (HC == 4 && (H & 3) == 0) {
                    const float32x4_t v_inv = vdupq_n_f32(inv_hc);
                    for (int i = 0; i < H; i += 4) {
                        float32x4_t s = vmulq_f32(vld1q_f32(xn + 0 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 0 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 1 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 1 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 2 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 2 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 3 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 3 * H + i)));
                        vst1q_f32(om + i, vmulq_f32(s, v_inv));
                    }
                    continue;
                }
#endif
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < HC; ++c) s += xn[c * H + i] * sigmoid_f(gt[c * H + i]);
                    om[i] = s * inv_hc;
                }
            }
        };
        if (B >= 2) pool_->parallel_steal(B, 1, do_mix);
        else do_mix(0, B);
    }

    void run_deltanet_step_tarkh(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int r_v = std::max(1, nv / nk);
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        // Tarkh v2.1 L1: Port fused qkv+z+b+a single-barrier dispatch to B=1 (-90 barriers/tok!)
        int n_a8 = 0;
        const bool can_fuse_dn = pool_ && pool_->n_threads() > 1 &&
                                 ly.f_in_proj_qkv.kind == qc::tarkh::StorageKind::TarkhVQ &&
                                 ly.f_in_proj_z.kind   == qc::tarkh::StorageKind::TarkhVQ &&
                                 ly.f_in_proj_qkv.tvq.rot_out <= 1 && ly.f_in_proj_z.tvq.rot_out <= 1 &&
                                 ly.f_in_proj_b.kind == qc::tarkh::StorageKind::Exact &&
                                 ly.f_in_proj_a.kind == qc::tarkh::StorageKind::Exact;
        if (can_fuse_dn) {
            const qc::tarkh::QuantInputA8 * xq_qkv = tarkh_get_a8(ly.f_in_proj_qkv, x, n_a8);
            const qc::tarkh::QuantInputA8 * xq_z   = tarkh_get_a8(ly.f_in_proj_z,   x, n_a8);
            float * yqkv[1] = { qkvz_buf_.data() };
            float * yz[1]   = { qkvz_buf_.data() + c_dim };
            const int u_qkv = (ly.f_in_proj_qkv.N + 3) / 4;
            const int u_z   = (ly.f_in_proj_z.N   + 3) / 4;
            const int total_u = u_qkv + u_z + 2;
            const int grain = std::max(4, total_u / (pool_->n_threads() * 8));
            pool_->parallel_steal(total_u, grain, [&](int i0, int i1) {
                const int q0 = std::max(0, i0), q1 = std::min(u_qkv, i1);
                if (q1 > q0) qc::tarkh::matmul_batch_q8(ly.f_in_proj_qkv.tvq, xq_qkv, 1, yqkv, nullptr, q0 * 4, q1 * 4);
                const int z0 = std::max(0, i0 - u_qkv), z1 = std::min(u_z, i1 - u_qkv);
                if (z1 > z0) qc::tarkh::matmul_batch_q8(ly.f_in_proj_z.tvq, xq_z, 1, yz, nullptr, z0 * 4, z1 * 4);
                if (i0 <= u_qkv + u_z && i1 > u_qkv + u_z) {
                    ly.f_in_proj_b.matvec_f32(x, ba_buf_.data(), nullptr);
                }
                if (i0 <= u_qkv + u_z + 1 && i1 > u_qkv + u_z + 1) {
                    ly.f_in_proj_a.matvec_f32(x, ba_buf_.data() + nv, nullptr);
                }
            });
        } else {
            tarkh_proj_1(ly.f_in_proj_qkv, x, qkvz_buf_.data(),         n_a8);
            tarkh_proj_1(ly.f_in_proj_z,   x, qkvz_buf_.data() + c_dim, n_a8);
            tarkh_proj_1(ly.f_in_proj_b,   x, ba_buf_.data(),           n_a8);
            tarkh_proj_1(ly.f_in_proj_a,   x, ba_buf_.data() + nv,      n_a8);
        }
        if (ly.lora_wqkv_z.enabled()) apply_dense_lora(ly.lora_wqkv_z, x, nullptr, cfg_.n_embd, qkvz_buf_.data(), c_dim + v_dim);
        if (ly.lora_ssm_qkv.enabled()) apply_dense_lora(ly.lora_ssm_qkv, x, nullptr, cfg_.n_embd, qkvz_buf_.data(), c_dim);
        if (ly.lora_ssm_z.enabled())  apply_dense_lora(ly.lora_ssm_z,  x, nullptr, cfg_.n_embd, qkvz_buf_.data() + c_dim, v_dim);

        float * cstate = ssm_conv_state_[static_cast<size_t>(l)].data();
        const float * wconv = ly.f_ssm_conv1d.data();
        for (int ch = 0; ch < c_dim; ++ch) {
            const float cur_v = qkvz_buf_[static_cast<size_t>(ch)];
            float * h = cstate + ch * (K - 1);
            float acc = wconv[ch * K + (K - 1)] * cur_v;
            for (int k = 0; k < K - 1; ++k) acc += wconv[ch * K + k] * h[k];
            for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
            h[K - 2] = cur_v;
            qkvz_buf_[static_cast<size_t>(ch)] = acc;
        }
#if defined(__aarch64__)
        int ch = 0;
        for (; ch + 3 < c_dim; ch += 4) {
            vst1q_f32(qkvz_buf_.data() + ch, neon_silu_f32x4(vld1q_f32(qkvz_buf_.data() + ch)));
        }
        for (; ch < c_dim; ++ch) qkvz_buf_[static_cast<size_t>(ch)] = silu_f(qkvz_buf_[static_cast<size_t>(ch)]);
#else
        for (int ch = 0; ch < c_dim; ++ch) qkvz_buf_[static_cast<size_t>(ch)] = silu_f(qkvz_buf_[static_cast<size_t>(ch)]);
#endif

        float * q_base = qkvz_buf_.data();
        float * k_base = qkvz_buf_.data() + k_dim;
        float * v_base = qkvz_buf_.data() + 2 * k_dim;
        const float * z_base = qkvz_buf_.data() + c_dim;
        for (int h = 0; h < nk; ++h) {
            float * qh = q_base + h * dk;
            float * kh = k_base + h * dk;
            float sq = 0.0f, sk = 0.0f;
            for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
            const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
            const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
            for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
        }

        const float * ssm_a = ly.f_ssm_a.data();
        const float * ssm_dt = ly.f_ssm_dt.data();
        const float * ssm_nw = ly.f_ssm_norm.data();
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

        // HF grouped [nk, r, dv] V-head ordering -> hk = hv / r_v (zero weight permutation!)
        pool_->parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv / r_v;
                deltanet_head_fused(
                    dk, ssm_state_[static_cast<size_t>(l)].data() + static_cast<size_t>(hv) * dk * dk,
                    q_base + hk * dk, k_base + hk * dk, v_base + hv * dk, z_base + hv * dk,
                    ssm_nw, sigmoid_f(ba_buf_[static_cast<size_t>(hv)]),
                    std::exp(ssm_a[hv] * softplus_f(ba_buf_[static_cast<size_t>(nv + hv)] + ssm_dt[hv])),
                    scale, cfg_.rms_eps, ssm_y_all_.data() + hv * dk);
            }
        });

        ly.f_ssm_out.matvec_f32(ssm_y_all_.data(), out, pool_);
        if (ly.lora_ssm_out.enabled()) apply_dense_lora(ly.lora_ssm_out, ssm_y_all_.data(), nullptr, v_dim, out, cfg_.n_embd);
    }

    void run_deltanet_batch_tarkh(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const bool pdet = (opts_.profile_detail && spec_recording_);
        using PClk = std::chrono::steady_clock;
        auto td0 = pdet ? PClk::now() : PClk::time_point{};
        const int H = cfg_.n_embd;
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int r_v = std::max(1, nv / nk);
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int qkvz_dim = c_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        float * qkvz_b = ba_.qkvz_b.data();
        float * ba_b   = ba_.ba_b.data();
        float * y_b    = ba_.y_b.data();

        // Shared QuantInputA8 across in_proj_qkv, in_proj_z, in_proj_b, in_proj_a
        // Tarkh-Turbo v16.4: Fuse in_proj_qkv + in_proj_z + in_proj_b + in_proj_a into ONE parallel_steal barrier (-90 barriers/rd!)
        int n_a8 = 0;
        const bool can_fuse_dn = pool_ && pool_->n_threads() > 1 &&
                                 ly.f_in_proj_qkv.kind == qc::tarkh::StorageKind::TarkhVQ &&
                                 ly.f_in_proj_z.kind   == qc::tarkh::StorageKind::TarkhVQ &&
                                 ly.f_in_proj_qkv.tvq.rot_out <= 1 && ly.f_in_proj_z.tvq.rot_out <= 1 &&
                                 ly.f_in_proj_b.kind == qc::tarkh::StorageKind::Exact &&
                                 ly.f_in_proj_a.kind == qc::tarkh::StorageKind::Exact;
        if (can_fuse_dn) {
            const qc::tarkh::QuantInputA8 * xqs_qkv = tarkh_get_a8_batch(ly.f_in_proj_qkv, B, cur_b, H, n_a8);
            const qc::tarkh::QuantInputA8 * xqs_z   = tarkh_get_a8_batch(ly.f_in_proj_z,   B, cur_b, H, n_a8);
            if (static_cast<int>(tarkh_xs_tmp_.size()) < B) tarkh_xs_tmp_.resize(static_cast<size_t>(B));
            float * yqkv_st[64], * yz_st[64], * yb_st[64], * ya_st[64];
            std::vector<float *> yqkv_v, yz_v, yb_v, ya_v;
            float ** yqkv = yqkv_st, ** yz = yz_st, ** yb = yb_st, ** ya = ya_st;
            if (B > 64) {
                yqkv_v.resize(static_cast<size_t>(B)); yz_v.resize(static_cast<size_t>(B));
                yb_v.resize(static_cast<size_t>(B));   ya_v.resize(static_cast<size_t>(B));
                yqkv = yqkv_v.data(); yz = yz_v.data(); yb = yb_v.data(); ya = ya_v.data();
            }
            for (int t = 0; t < B; ++t) {
                tarkh_xs_tmp_[static_cast<size_t>(t)] = cur_b  + static_cast<size_t>(t) * H;
                yqkv[t] = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                yz[t]   = qkvz_b + static_cast<size_t>(t) * qkvz_dim + c_dim;
                yb[t]   = ba_b   + static_cast<size_t>(t) * (2 * nv);
                ya[t]   = ba_b   + static_cast<size_t>(t) * (2 * nv) + nv;
            }
            qc::tarkh::TvqPreparedBatch pqkv, pz;
            pqkv.prepare(ly.f_in_proj_qkv.tvq, xqs_qkv, B);
            pz.prepare(ly.f_in_proj_z.tvq, xqs_z, B);
            const int u_qkv = (ly.f_in_proj_qkv.N + 3) / 4;
            const int u_z   = (ly.f_in_proj_z.N   + 3) / 4;
            const int total_u = u_qkv + u_z + 2; // +2 items for tiny 32-row in_proj_b & in_proj_a!
            const int grain = std::max(4, total_u / (pool_->n_threads() * 8));
            pool_->parallel_steal(total_u, grain, [&](int i0, int i1) {
                const int q0 = std::max(0, i0), q1 = std::min(u_qkv, i1);
                if (q1 > q0) pqkv.eval_rows(ly.f_in_proj_qkv.tvq, q0 * 4, q1 * 4, yqkv);
                const int z0 = std::max(0, i0 - u_qkv), z1 = std::min(u_z, i1 - u_qkv);
                if (z1 > z0) pz.eval_rows(ly.f_in_proj_z.tvq, z0 * 4, z1 * 4, yz);
                if (i0 <= u_qkv + u_z && i1 > u_qkv + u_z) {
                    ly.f_in_proj_b.matmul_batch_f32(tarkh_xs_tmp_.data(), B, yb, nullptr);
                }
                if (i0 <= u_qkv + u_z + 1 && i1 > u_qkv + u_z + 1) {
                    ly.f_in_proj_a.matmul_batch_f32(tarkh_xs_tmp_.data(), B, ya, nullptr);
                }
            });
        } else {
            tarkh_proj_batch(ly.f_in_proj_qkv, B, cur_b, H, qkvz_b,         qkvz_dim, n_a8);
            tarkh_proj_batch(ly.f_in_proj_z,   B, cur_b, H, qkvz_b + c_dim, qkvz_dim, n_a8);
            tarkh_proj_batch(ly.f_in_proj_b,   B, cur_b, H, ba_b,           2 * nv,   n_a8);
            tarkh_proj_batch(ly.f_in_proj_a,   B, cur_b, H, ba_b + nv,      2 * nv,   n_a8);
        }
        if (ly.lora_wqkv_z.enabled() || ly.lora_ssm_qkv.enabled() || ly.lora_ssm_z.enabled()) {
            for (int t = 0; t < B; ++t) {
                const float * xt = cur_b + static_cast<size_t>(t) * H;
                float * qt = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                if (ly.lora_wqkv_z.enabled()) apply_dense_lora(ly.lora_wqkv_z, xt, nullptr, H, qt, qkvz_dim);
                if (ly.lora_ssm_qkv.enabled()) apply_dense_lora(ly.lora_ssm_qkv, xt, nullptr, H, qt, c_dim);
                if (ly.lora_ssm_z.enabled())  apply_dense_lora(ly.lora_ssm_z,  xt, nullptr, H, qt + c_dim, v_dim);
            }
        }
        auto td1 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_dn_proj_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        const bool ro_spec = spec_recording_;
        const bool ro_tree = spec_tree_mode_;
        const int kv_dim = k_dim + v_dim;
        if (ro_spec) {
            spec_rec_conv_[static_cast<size_t>(l)].resize(static_cast<size_t>(B) * c_dim);
            spec_rec_ba_[static_cast<size_t>(l)].resize(static_cast<size_t>(B) * 2 * nv);
            std::memcpy(spec_rec_ba_[static_cast<size_t>(l)].data(), ba_b,
                        static_cast<size_t>(B) * 2 * nv * sizeof(float));
            spec_rec_kv_[static_cast<size_t>(l)].resize(static_cast<size_t>(B) * kv_dim);
        }

        float * cstate = ssm_conv_state_[static_cast<size_t>(l)].data();
        const float * wconv = ly.f_ssm_conv1d.data();
        float * raw_conv = ro_spec ? spec_rec_conv_[static_cast<size_t>(l)].data() : nullptr;
        float * rec_kv   = ro_spec ? spec_rec_kv_[static_cast<size_t>(l)].data()   : nullptr;
        const int H_conv = K - 1;
        const bool fuse_l2_in_conv = (dk > 0 && (256 % dk) == 0 && (k_dim & 255) == 0 && (c_dim & 255) == 0);
        auto do_conv = [&](int ch0, int ch1) {
            if (ro_spec) {
                const size_t nbytes = static_cast<size_t>(ch1 - ch0) * sizeof(float);
                for (int t = 0; t < B; ++t) {
                    std::memcpy(raw_conv + static_cast<size_t>(t) * c_dim + ch0,
                                qkvz_b + static_cast<size_t>(t) * qkvz_dim + ch0, nbytes);
                }
            }
            if (!ro_spec) {
                for (int t = 0; t < B; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    for (int ch = ch0; ch < ch1; ++ch) {
                        const float cur_v = qkv[ch];
                        float * h = cstate + ch * H_conv;
                        float acc = wconv[ch * K + H_conv] * cur_v;
                        for (int k = 0; k < H_conv; ++k) acc += wconv[ch * K + k] * h[k];
                        for (int k = 0; k < H_conv - 1; ++k) h[k] = h[k + 1];
                        h[H_conv - 1] = cur_v;
                        qkv[ch] = acc;
                    }
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            } else if (ro_tree) {
                for (int t = 0; t < B; ++t) {
                    const int dep = tree_depth_[static_cast<size_t>(t)];
                    const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                    int anc_k[8], hist_k[8];
                    for (int k = 0; k < H_conv; ++k) {
                        const int back = H_conv - k;
                        if (back <= dep) { anc_k[k] = ancs[dep - back]; hist_k[k] = -1; }
                        else             { anc_k[k] = -1; hist_k[k] = H_conv - (back - dep); }
                    }
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    const float * cur_raw = raw_conv + static_cast<size_t>(t) * c_dim;
                    for (int ch = ch0; ch < ch1; ++ch) {
                        const float * wc = wconv + ch * K;
                        float acc = wc[H_conv] * cur_raw[ch];
                        for (int k = 0; k < H_conv; ++k) {
                            const float pv = (anc_k[k] >= 0)
                                ? raw_conv[static_cast<size_t>(anc_k[k]) * c_dim + ch]
                                : cstate[ch * H_conv + hist_k[k]];
                            acc += wc[k] * pv;
                        }
                        qkv[ch] = acc;
                    }
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            } else {
#if defined(__aarch64__)
                if (K == 4) {
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) {
                        const float32x4x4_t wc = vld4q_f32(wconv + ch * 4);
                        const float32x4x3_t hs = vld3q_f32(cstate + ch * 3);
                        float32x4_t h0 = hs.val[0], h1 = hs.val[1], h2 = hs.val[2];
                        for (int t = 0; t < B; ++t) {
                            const float32x4_t cur = vld1q_f32(raw_conv + static_cast<size_t>(t) * c_dim + ch);
                            float32x4_t acc = vmulq_f32(wc.val[3], cur);
                            acc = vfmaq_f32(acc, wc.val[0], h0);
                            acc = vfmaq_f32(acc, wc.val[1], h1);
                            acc = vfmaq_f32(acc, wc.val[2], h2);
                            h0 = h1; h1 = h2; h2 = cur;
                            vst1q_f32(qkvz_b + static_cast<size_t>(t) * qkvz_dim + ch, acc);
                        }
                    }
                    for (; ch < ch1; ++ch) {
                        float h[3] = { cstate[ch * 3 + 0], cstate[ch * 3 + 1], cstate[ch * 3 + 2] };
                        const float * wc = wconv + ch * 4;
                        for (int t = 0; t < B; ++t) {
                            const float cur_v = raw_conv[static_cast<size_t>(t) * c_dim + ch];
                            const float acc = wc[3] * cur_v + wc[0] * h[0] + wc[1] * h[1] + wc[2] * h[2];
                            h[0] = h[1]; h[1] = h[2]; h[2] = cur_v;
                            qkvz_b[static_cast<size_t>(t) * qkvz_dim + ch] = acc;
                        }
                    }
                } else
#endif
                {
                    for (int ch = ch0; ch < ch1; ++ch) {
                        float h[8];
                        const float * src_h = cstate + ch * H_conv;
                        for (int k = 0; k < H_conv; ++k) h[k] = src_h[k];
                        const float * wc = wconv + ch * K;
                        for (int t = 0; t < B; ++t) {
                            float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                            const float cur_v = qkv[ch];
                            float acc = wc[H_conv] * cur_v;
                            for (int k = 0; k < H_conv; ++k) acc += wc[k] * h[k];
                            for (int k = 0; k < H_conv - 1; ++k) h[k] = h[k + 1];
                            h[H_conv - 1] = cur_v;
                            qkv[ch] = acc;
                        }
                    }
                }
                for (int t = 0; t < B; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            }
            if (fuse_l2_in_conv && ch0 < 2 * k_dim) {
                const int l2_end = std::min(ch1, 2 * k_dim);
                for (int t = 0; t < B; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    for (int base = ch0; base < l2_end; base += dk) {
                        float * vh = qkv + base;
#if defined(__aarch64__)
                        float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < dk; i += 8) {
                            const float32x4_t v0 = vld1q_f32(vh + i), v1 = vld1q_f32(vh + i + 4);
                            vs0 = vfmaq_f32(vs0, v0, v0);
                            vs1 = vfmaq_f32(vs1, v1, v1);
                        }
                        const float sq = vaddvq_f32(vaddq_f32(vs0, vs1));
                        const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(sq + cfg_.rms_eps));
                        for (int i = 0; i < dk; i += 8) {
                            vst1q_f32(vh + i,     vmulq_f32(vld1q_f32(vh + i),     vinv));
                            vst1q_f32(vh + i + 4, vmulq_f32(vld1q_f32(vh + i + 4), vinv));
                        }
#else
                        float sq = 0.0f;
                        for (int i = 0; i < dk; ++i) sq += vh[i] * vh[i];
                        const float inv = 1.0f / std::sqrt(sq + cfg_.rms_eps);
                        for (int i = 0; i < dk; ++i) vh[i] *= inv;
#endif
                    }
                }
            }
            if (ro_spec && fuse_l2_in_conv && ch1 > k_dim) {
                const int kv0 = std::max(ch0, k_dim);
                const size_t nbytes = static_cast<size_t>(ch1 - kv0) * sizeof(float);
                for (int t = 0; t < B; ++t) {
                    std::memcpy(rec_kv + static_cast<size_t>(t) * kv_dim + (kv0 - k_dim),
                                qkvz_b + static_cast<size_t>(t) * qkvz_dim + kv0, nbytes);
                }
            }
        };
        if (B >= 4) pool_->parallel_steal(c_dim, 256, do_conv);
        else do_conv(0, c_dim);

        if (!fuse_l2_in_conv) {
            auto do_l2norm = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    for (int h = 0; h < nk; ++h) {
                        float * qh = qkv + h * dk;
                        float * kh = qkv + k_dim + h * dk;
                        float sq = 0.0f, sk = 0.0f;
                        for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                        const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
                        const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
                        for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
                    }
                }
            };
            if (B >= 16) pool_->parallel_steal(B, 4, do_l2norm);
            else do_l2norm(0, B);
            if (ro_spec) {
                for (int t = 0; t < B; ++t) {
                    std::memcpy(rec_kv + static_cast<size_t>(t) * kv_dim,
                                qkvz_b + static_cast<size_t>(t) * qkvz_dim + k_dim, static_cast<size_t>(kv_dim) * sizeof(float));
                }
            }
        }

        const float * ssm_a = ly.f_ssm_a.data();
        const float * ssm_dt = ly.f_ssm_dt.data();
        const float * ssm_nw = ly.f_ssm_norm.data();
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));
        const int peak_slots = ro_tree ? tree_peak_slots_ : 1;
        // Tarkh-Turbo v16.2: When SpecTree is a linear chain (tree_parent_[t] == t - 1 for all t >= 1,
        // e.g. tree_max_nodes <= 5), dispatch directly into zero-copy deltanet_head_chunk_wy(update_state=false)!
        // Eliminates 30L x 32H x 64KB = 61 MB state memcpy + 2B redundant state DRAM passes (-25..32 ms/rd on Pi 5!)
        bool ro_tree_is_chain = ro_tree && (B >= 2 && B <= 32 && dk <= 128 && (dk & 15) == 0);
        for (int t = 1; t < B && ro_tree_is_chain; ++t) {
            if (tree_parent_[static_cast<size_t>(t)] != t - 1) ro_tree_is_chain = false;
        }

        pool_->parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv / r_v;
                const size_t head_elems = static_cast<size_t>(dk) * dk;
                SsmElem * S_perm = ssm_state_[static_cast<size_t>(l)].data() + static_cast<size_t>(hv) * head_elems;
                if (ro_tree && !ro_tree_is_chain) {
                    if (B >= 2 && B <= 32 && dk <= 128 && (dk & 15) == 0) {
                        const float * qp[32], * kp[32], * vp[32], * zp[32];
                        float * yp[32];
                        float beta_c[32], g_c[32];
                        for (int j = 0; j < B; ++j) {
                            const float * qkv = qkvz_b + static_cast<size_t>(j) * qkvz_dim;
                            const float * ba  = ba_b   + static_cast<size_t>(j) * 2 * nv;
                            qp[j] = qkv + hk * dk;
                            kp[j] = qkv + k_dim + hk * dk;
                            vp[j] = qkv + 2 * k_dim + hv * dk;
                            zp[j] = qkv + c_dim + hv * dk;
                            yp[j] = y_b + static_cast<size_t>(j) * v_dim + hv * dk;
                            beta_c[j] = sigmoid_f(ba[hv]);
                            g_c[j] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                        }
                        deltanet_head_tree_wy(dk, B, S_perm, qp, kp, vp, zp, beta_c, g_c,
                                              tree_parent_.data(), tree_anc_len_.data(), tree_anc_list_.data(),
                                              ssm_nw, scale, cfg_.rms_eps, yp);
                        continue;
                    }
                    SsmElem * pool_base = ba_.spec_s_tree_pool.data() + static_cast<size_t>(hv) * peak_slots * head_elems;
                    int free_st[64], n_free = peak_slots;
                    for (int s = 0; s < peak_slots; ++s) free_st[s] = peak_slots - 1 - s;
                    int node_slot[64], rem_ch[64];
                    for (int t = 0; t < B; ++t) { node_slot[t] = -1; rem_ch[t] = tree_child_cnt_[static_cast<size_t>(t)]; }
                    for (int t = 0; t < B; ++t) {
                        const int p = tree_parent_[static_cast<size_t>(t)];
                        int s = -1;
                        if (p < 0) {
                            s = free_st[--n_free];
                            std::memcpy(pool_base + static_cast<size_t>(s) * head_elems, S_perm, head_elems * sizeof(SsmElem));
                        } else if (rem_ch[p] == 1) {
                            s = node_slot[p]; node_slot[p] = -1; rem_ch[p] = 0;
                        } else {
                            s = free_st[--n_free];
                            std::memcpy(pool_base + static_cast<size_t>(s) * head_elems,
                                        pool_base + static_cast<size_t>(node_slot[p]) * head_elems,
                                        head_elems * sizeof(SsmElem));
                            --rem_ch[p];
                        }
                        SsmElem * S = pool_base + static_cast<size_t>(s) * head_elems;
                        const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                        const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                        deltanet_head_fused(
                            dk, S,
                            qkv + hk * dk, qkv + k_dim + hk * dk, qkv + 2 * k_dim + hv * dk, qkv + c_dim + hv * dk,
                            ssm_nw, sigmoid_f(ba[hv]),
                            std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])),
                            scale, cfg_.rms_eps, y_b + static_cast<size_t>(t) * v_dim + hv * dk);
                        if (rem_ch[t] == 0) free_st[n_free++] = s;
                        else node_slot[t] = s;
                    }
                    continue;
                }
                if (ro_spec && B >= 2 && B <= 32 && dk <= 128 && (dk & 15) == 0) {
                    const float * qp[32], * kp[32], * vp[32], * zp[32];
                    float * yp[32];
                    float beta_c[32], g_c[32];
                    for (int j = 0; j < B; ++j) {
                        const float * qkv = qkvz_b + static_cast<size_t>(j) * qkvz_dim;
                        const float * ba  = ba_b   + static_cast<size_t>(j) * 2 * nv;
                        qp[j] = qkv + hk * dk;
                        kp[j] = qkv + k_dim + hk * dk;
                        vp[j] = qkv + 2 * k_dim + hv * dk;
                        zp[j] = qkv + c_dim + hv * dk;
                        yp[j] = y_b + static_cast<size_t>(j) * v_dim + hv * dk;
                        beta_c[j] = sigmoid_f(ba[hv]);
                        g_c[j] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                    }
                    deltanet_head_chunk_wy(dk, B, S_perm, qp, kp, vp, zp, beta_c, g_c,
                                           ssm_nw, scale, cfg_.rms_eps, yp, /*update_state=*/false);
                    continue;
                }
                SsmElem * S = S_perm;
                if (ro_spec) {
                    S = ba_.spec_s_tmp.data() + static_cast<size_t>(hv) * head_elems;
                    std::memcpy(S, S_perm, head_elems * sizeof(SsmElem));
                }
                if (B >= 4 && dk <= 128 && (dk & 15) == 0) {
                    const float * qp[32], * kp[32], * vp[32], * zp[32];
                    float * yp[32];
                    float beta_c[32], g_c[32];
                    for (int t0 = 0; t0 < B; t0 += 32) {
                        const int c = std::min(32, B - t0);
                        for (int j = 0; j < c; ++j) {
                            const int t = t0 + j;
                            const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                            const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                            qp[j] = qkv + hk * dk;
                            kp[j] = qkv + k_dim + hk * dk;
                            vp[j] = qkv + 2 * k_dim + hv * dk;
                            zp[j] = qkv + c_dim + hv * dk;
                            yp[j] = y_b + static_cast<size_t>(t) * v_dim + hv * dk;
                            beta_c[j] = sigmoid_f(ba[hv]);
                            g_c[j] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                        }
                        deltanet_head_chunk_wy(dk, c, S, qp, kp, vp, zp, beta_c, g_c,
                                               ssm_nw, scale, cfg_.rms_eps, yp);
                    }
                } else {
                    for (int t = 0; t < B; ++t) {
                        const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                        const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                        deltanet_head_fused(
                            dk, S,
                            qkv + hk * dk, qkv + k_dim + hk * dk, qkv + 2 * k_dim + hv * dk, qkv + c_dim + hv * dk,
                            ssm_nw, sigmoid_f(ba[hv]),
                            std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])),
                            scale, cfg_.rms_eps, y_b + static_cast<size_t>(t) * v_dim + hv * dk);
                    }
                }
            }
        });

        auto td2 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_dn_state_ms += std::chrono::duration<double, std::milli>(td2 - td1).count();
        int n_a8_out = 0;
        tarkh_proj_batch(ly.f_ssm_out, B, y_b, v_dim, out_b, H, n_a8_out);
        if (ly.lora_ssm_out.enabled()) {
            for (int t = 0; t < B; ++t) {
                apply_dense_lora(ly.lora_ssm_out, y_b + static_cast<size_t>(t) * v_dim, nullptr, v_dim,
                                 out_b + static_cast<size_t>(t) * H, H);
            }
        }
        if (pdet) prof_.b_dn_proj_ms += std::chrono::duration<double, std::milli>(PClk::now() - td2).count();
    }

    int tarkh_route_topk(int l, const float * logits, int E, int K, int * top_e, float * top_w) const {
        float max_l = logits[0];
        for (int e = 1; e < E; ++e) {
            if (logits[e] > max_l) max_l = logits[e];
        }
        float probs_stack[1024];
        int idx_stack[1024];
        std::vector<float> probs_vec;
        std::vector<int> idx_vec;
        float * probs = (E <= 1024) ? probs_stack : (probs_vec.resize(static_cast<size_t>(E)), probs_vec.data());
        int * idx = (E <= 1024) ? idx_stack : (idx_vec.resize(static_cast<size_t>(E)), idx_vec.data());

        float sum_p = 0.0f;
        for (int e = 0; e < E; ++e) {
            probs[e] = std::exp(logits[e] - max_l);
            sum_p += probs[e];
            idx[e] = e;
        }
        const float inv_p = 1.0f / std::max(sum_p, 1e-30f);
        for (int e = 0; e < E; ++e) probs[e] *= inv_p;

        // Top-K by router logits with deterministic lowest-index tie-breaking.
        // EMNLP 2026 "Watch Your Norms" (arXiv:2612.13386) Eq. 4 (`token_alpha`):
        // when inference K != training top-K (K_train=8) or dynamic Top-p shrinks K_eff < K_train,
        // normalize by sum(top_{K_train}(p)) so w_i = p_i / sum(top_{K_train}(p)) preserves the residual norm!
        const int K_train = std::clamp(cfg_.n_expert_used_train > 0 ? cfg_.n_expert_used_train : K, 1, E);
        // Protect first 2 and last 2 layers at full K when SLaMES/ACE Top-p dynamic routing is enabled.
        const bool protect_layer = (l >= 0 && (l < 2 || l >= cfg_.n_layer - 2));
        const bool top_p_active = !protect_layer && (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f);
        const bool use_eq4 = opts_.moe_eq4 && cfg_.norm_topk_prob && (K != K_train || top_p_active);
        const int K_sort = use_eq4 ? std::max(K, K_train) : K;
        std::partial_sort(idx, idx + K_sort, idx + E, [&](int a, int b) {
            if (logits[a] != logits[b]) return logits[a] > logits[b];
            return a < b;
        });

        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            top_e[k] = idx[k];
            top_w[k] = probs[idx[k]];
            w_sum += top_w[k];
        }
        int ka = K;
        // Tarkh v2.1 L1b: Dynamic SLaMES/ACE (--moe-top-p / --moe-min-k) + Exact Eq. 4 norm preservation!
        if (top_p_active && w_sum > 0.0f) {
            const int k_min = std::clamp(opts_.moe_k_min > 0 ? opts_.moe_k_min : 1, 1, K);
            const float target = opts_.moe_top_p * w_sum;
            float cum = 0.0f;
            ka = 0;
            for (int k = 0; k < K; ++k) {
                cum += top_w[k];
                ++ka;
                if (ka >= k_min && cum >= target) break;
            }
            if (!opts_.moe_eq4) w_sum = cum;
        }
        if (cfg_.norm_topk_prob) {
            float denom = w_sum;
            if (use_eq4) {
                denom = 0.0f;
                for (int j = 0; j < K_train; ++j) denom += probs[idx[j]];
            }
            if (denom > 0.0f) {
                const float inv_w = 1.0f / denom;
                for (int k = 0; k < ka; ++k) top_w[k] *= inv_w;
            }
        }
        return ka;
    }

    void run_moe_step_tarkh(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int H = cfg_.n_embd;
        if (!ly.f_has_moe) {
            const int MI = ly.f_dense_gate.N;
            if (static_cast<int>(sh_gate_.size()) < MI) sh_gate_.resize(static_cast<size_t>(MI));
            if (static_cast<int>(sh_up_.size()) < MI)   sh_up_.resize(static_cast<size_t>(MI));
            int n_a8 = 0;
            tarkh_proj_1(ly.f_dense_gate, x, sh_gate_.data(), n_a8);
            tarkh_proj_1(ly.f_dense_up,   x, sh_up_.data(),   n_a8);
            if (ly.lora_dense_gate.enabled()) apply_dense_lora(ly.lora_dense_gate, x, nullptr, H, sh_gate_.data(), MI);
            if (ly.lora_dense_up.enabled())   apply_dense_lora(ly.lora_dense_up,   x, nullptr, H, sh_up_.data(),   MI);
            silu_mul_vec(sh_gate_.data(), sh_gate_.data(), sh_up_.data(), MI);
            ly.f_dense_down.matvec_f32(sh_gate_.data(), out, pool_);
            if (ly.lora_dense_down.enabled()) apply_dense_lora(ly.lora_dense_down, sh_gate_.data(), nullptr, MI, out, H);
            return;
        }

        const int E  = ly.f_router.N;
        const int base_K = (opts_.override_k > 0) ? std::min(opts_.override_k, E) : std::min(cfg_.n_expert_used, E);
        const int K  = std::min(layer_moe_k_cap(l, base_K), E);
        const int MI = cfg_.n_ff_exp;
        const int SI = cfg_.n_ff_shexp;

        ly.f_router.matvec_f32(x, router_logits_.data(), pool_);
        int top_e[64];
        float top_w[64];
        const int ka = tarkh_route_topk(l, router_logits_.data(), E, K, top_e, top_w);

        const bool fused_gu = !ly.f_exp_gate_up.empty();
        const bool qpool_active = quanta_pool_.active();

        // v2.0.5 Qwen4-35B Zipf-Pin Rocket Opt #1: Parallel non-blocking UFS 4.0 QD=32 MADV_WILLNEED
        // across all ka active routed experts BEFORE shared_expert compute (skipped when Quanta Pool owns experts!).
        const bool zipf_pin = !qpool_active && tarkh_zipf_pin_active_;
        const uint8_t * fbase = zipf_pin ? tarkh_file_.file_bytes() : nullptr;
        const size_t fsize = zipf_pin ? tarkh_file_.file_size() : 0u;
        const uintptr_t fb_addr = reinterpret_cast<uintptr_t>(fbase);
        const uintptr_t fe_addr = fb_addr + fsize;
        const size_t ps = tarkh_page_size_;
        auto get_lin_span = [](const qwen4_tarkh_detail::TarkhLinear & W, const uint8_t *& ptr, size_t & len) {
            ptr = nullptr;
            len = 0u;
            if (W.kind == qc::tarkh::StorageKind::TarkhBCQ && W.hbcq.data && W.hbcq.data_nbytes > 0) {
                ptr = W.hbcq.data;
                len = W.hbcq.total_bytes();
            } else if (W.kind == qc::tarkh::StorageKind::TarkhVQ && W.tvq.packed && W.tvq.N > 0 && W.tvq.K > 0) {
                ptr = W.tvq.packed;
                len = static_cast<size_t>(W.tvq.N / 4) * qc::tarkh::tvq_strip_bytes(W.tvq.code, W.tvq.K);
            } else if (W.kind == qc::tarkh::StorageKind::Packed && W.packed.streams && W.packed.N > 0 && W.packed.K > 0) {
                ptr = reinterpret_cast<const uint8_t *>(W.packed.streams);
                len = static_cast<size_t>(W.packed.N / 16) * static_cast<size_t>(W.packed.K / 16) *
                      static_cast<size_t>(qc::tarkh::code_spec(W.packed.code).W) * sizeof(uint32_t);
            } else if (W.kind == qc::tarkh::StorageKind::Plain8 && W.plain8.u8 && W.plain8.N > 0 && W.plain8.K > 0) {
                ptr = W.plain8.u8;
                len = static_cast<size_t>(W.plain8.N) * static_cast<size_t>(W.plain8.K);
            }
        };
        if (zipf_pin && fbase && fsize > 0u) {
            auto willneed_lin = [&](const qwen4_tarkh_detail::TarkhLinear & W) {
                const uint8_t * ptr = nullptr;
                size_t len = 0u;
                get_lin_span(W, ptr, len);
                if (!ptr || len == 0u) return;
                const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
                const uintptr_t p1 = p0 + len;
                if (p0 < fb_addr || p1 > fe_addr) return;
                const uintptr_t a0 = p0 & ~(ps - 1u);
                const uintptr_t a1 = std::min(fe_addr, (p1 + ps - 1u) & ~(ps - 1u));
                if (a1 > a0) {
                    ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_WILLNEED);
                }
            };
            for (int k = 0; k < ka; ++k) {
                const int e = top_e[k];
                if (fused_gu) {
                    willneed_lin(ly.f_exp_gate_up[static_cast<size_t>(e)]);
                } else {
                    willneed_lin(ly.f_exp_gate[static_cast<size_t>(e)]);
                    willneed_lin(ly.f_exp_up[static_cast<size_t>(e)]);
                }
                willneed_lin(ly.f_exp_down[static_cast<size_t>(e)]);
            }
        }

        // Pre-quantize shared QuantInputA8 ONCE across all active routed experts + shared expert!
        int n_a8 = 0;
        const qc::tarkh::QuantInputA8 * exp_a8_g[64] = {};
        const qc::tarkh::QuantInputA8 * exp_a8_u[64] = {};
        for (int k = 0; k < ka; ++k) {
            const int e = top_e[k];
            if (fused_gu) {
                exp_a8_g[k] = tarkh_get_a8(ly.f_exp_gate_up[static_cast<size_t>(e)], x, n_a8);
            } else {
                exp_a8_g[k] = tarkh_get_a8(ly.f_exp_gate[static_cast<size_t>(e)], x, n_a8);
                exp_a8_u[k] = tarkh_get_a8(ly.f_exp_up[static_cast<size_t>(e)],   x, n_a8);
            }
        }
        const qc::tarkh::QuantInputA8 * sh_a8_g = ly.f_has_shexp ? tarkh_get_a8(ly.f_sh_gate, x, n_a8) : nullptr;
        const qc::tarkh::QuantInputA8 * sh_a8_u = ly.f_has_shexp ? tarkh_get_a8(ly.f_sh_up,   x, n_a8) : nullptr;

        if (qpool_active) {
            quanta_pool_.plan_layer(l, top_e, nullptr, ka, /*is_prefill=*/false, qpool_plan_);
        }

        float sh_g = 1.0f;
        auto run_shexp_step = [&](ThreadPool * sh_pool) {
            if (!ly.f_has_shexp) return;
            // Tarkh v2.1 L1: Fuse sh_gate + sh_up (+ SiLU*mul when no LoRA) into ONE barrier (-40 barriers/tok!)
            const bool can_fuse_sh_gu = sh_pool && sh_pool->n_threads() > 1 && sh_a8_g && sh_a8_u &&
                ly.f_sh_gate.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_sh_up.kind   == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_sh_gate.tvq.rot_out <= 1 && ly.f_sh_up.tvq.rot_out <= 1 &&
                ly.f_sh_gate.N == SI && ly.f_sh_up.N == SI && (SI & 3) == 0;
            bool silu_done = false;
            if (can_fuse_sh_gu) {
                float * yg[1] = { sh_gate_.data() };
                float * yu[1] = { sh_up_.data() };
                const int u_si = SI / 4;
                const int grain = std::max(4, u_si / (sh_pool->n_threads() * 4));
                const bool fuse_silu = !ly.lora_sh_gate.enabled() && !ly.lora_sh_up.enabled();
                sh_pool->parallel_steal(u_si, grain, [&](int u0, int u1) {
                    const int r0 = u0 * 4, r1 = u1 * 4;
                    qc::tarkh::matmul_batch_q8(ly.f_sh_gate.tvq, sh_a8_g, 1, yg, nullptr, r0, r1);
                    qc::tarkh::matmul_batch_q8(ly.f_sh_up.tvq,   sh_a8_u, 1, yu, nullptr, r0, r1);
                    if (fuse_silu) silu_mul_vec(sh_gate_.data() + r0, sh_gate_.data() + r0, sh_up_.data() + r0, r1 - r0);
                });
                silu_done = fuse_silu;
            } else {
                if (sh_a8_g) ly.f_sh_gate.matvec_preq(*sh_a8_g, x, sh_gate_.data(), sh_pool);
                else         ly.f_sh_gate.matvec_f32(x, sh_gate_.data(), sh_pool);
                if (sh_a8_u) ly.f_sh_up.matvec_preq(*sh_a8_u, x, sh_up_.data(), sh_pool);
                else         ly.f_sh_up.matvec_f32(x, sh_up_.data(), sh_pool);
            }
            if (ly.lora_sh_gate.enabled()) apply_dense_lora(ly.lora_sh_gate, x, nullptr, H, sh_gate_.data(), SI);
            if (ly.lora_sh_up.enabled())   apply_dense_lora(ly.lora_sh_up,   x, nullptr, H, sh_up_.data(),   SI);
            if (!silu_done) silu_mul_vec(sh_gate_.data(), sh_gate_.data(), sh_up_.data(), SI);
            ly.f_sh_down.matvec_f32(sh_gate_.data(), sh_out_.data(), sh_pool);
            if (ly.lora_sh_down.enabled()) apply_dense_lora(ly.lora_sh_down, sh_gate_.data(), nullptr, SI, sh_out_.data(), H);
            if (ly.f_sh_gate_inp.valid()) {
                float d = 0.0f;
                ly.f_sh_gate_inp.matvec_f32(x, &d, nullptr);
                sh_g = sigmoid_f(d);
            }
        };

        std::atomic<int> qpool_io_err{0};
        auto run_one_exp = [&](int k, ThreadPool * inner_pool) {
            const int e = top_e[k];
            float * mid = exp_tmid_[static_cast<size_t>(k)].data();
            float * eo  = exp_outs_.data() + static_cast<size_t>(k) * H;
            if (qpool_active) {
                int err = 0;
                const uint8_t * sbase = quanta_pool_.acquire_expert_bytes_noexcept(l, qpool_plan_.items[static_cast<size_t>(k)], err);
                if (err != 0 || !sbase) {
                    int expected = 0;
                    qpool_io_err.compare_exchange_strong(expected, err ? err : EIO, std::memory_order_relaxed);
                    return;
                }
                if (fused_gu) {
                    float * gu = tarkh_moe_gu_tmp_.data() + static_cast<size_t>(k) * static_cast<size_t>(2 * MI);
                    qwen4_tarkh_detail::TarkhLinear Wgu = ly.f_exp_gate_up[static_cast<size_t>(e)];
                    quanta_pool_.patch_linear(l, e, 0, sbase, Wgu.kind, Wgu.tvq, Wgu.hbcq);
                    if (exp_a8_g[k]) Wgu.matvec_preq(*exp_a8_g[k], x, gu, inner_pool);
                    else             Wgu.matvec_f32(x, gu, inner_pool);
                    silu_mul_vec(mid, gu, gu + MI, MI);
                } else {
                    float * tg = exp_tg_[static_cast<size_t>(k)].data();
                    float * tu = exp_tu_[static_cast<size_t>(k)].data();
                    qwen4_tarkh_detail::TarkhLinear Wg = ly.f_exp_gate[static_cast<size_t>(e)];
                    qwen4_tarkh_detail::TarkhLinear Wu = ly.f_exp_up[static_cast<size_t>(e)];
                    quanta_pool_.patch_linear(l, e, 0, sbase, Wg.kind, Wg.tvq, Wg.hbcq);
                    quanta_pool_.patch_linear(l, e, 1, sbase, Wu.kind, Wu.tvq, Wu.hbcq);
                    if (exp_a8_g[k]) Wg.matvec_preq(*exp_a8_g[k], x, tg, inner_pool);
                    else             Wg.matvec_f32(x, tg, inner_pool);
                    if (exp_a8_u[k]) Wu.matvec_preq(*exp_a8_u[k], x, tu, inner_pool);
                    else             Wu.matvec_f32(x, tu, inner_pool);
                    silu_mul_vec(mid, tg, tu, MI);
                }
                qwen4_tarkh_detail::TarkhLinear Wdn = ly.f_exp_down[static_cast<size_t>(e)];
                quanta_pool_.patch_linear(l, e, fused_gu ? 1 : 2, sbase, Wdn.kind, Wdn.tvq, Wdn.hbcq);
                Wdn.matvec_f32(mid, eo, inner_pool);
                return;
            }
            if (fused_gu) {
                // Split-half [2*MI, H]: rows [0..MI) = gate, rows [MI..2*MI) = up!
                float * gu = tarkh_moe_gu_tmp_.data() + static_cast<size_t>(k) * static_cast<size_t>(2 * MI);
                const auto & Wgu = ly.f_exp_gate_up[static_cast<size_t>(e)];
                if (exp_a8_g[k]) Wgu.matvec_preq(*exp_a8_g[k], x, gu, inner_pool);
                else             Wgu.matvec_f32(x, gu, inner_pool);
                silu_mul_vec(mid, gu, gu + MI, MI);
            } else {
                float * tg = exp_tg_[static_cast<size_t>(k)].data();
                float * tu = exp_tu_[static_cast<size_t>(k)].data();
                const auto & Wg = ly.f_exp_gate[static_cast<size_t>(e)];
                const auto & Wu = ly.f_exp_up[static_cast<size_t>(e)];
                if (exp_a8_g[k]) Wg.matvec_preq(*exp_a8_g[k], x, tg, inner_pool);
                else             Wg.matvec_f32(x, tg, inner_pool);
                if (exp_a8_u[k]) Wu.matvec_preq(*exp_a8_u[k], x, tu, inner_pool);
                else             Wu.matvec_f32(x, tu, inner_pool);
                silu_mul_vec(mid, tg, tu, MI);
            }
            ly.f_exp_down[static_cast<size_t>(e)].matvec_f32(mid, eo, inner_pool);
        };

        const int n_t = pool_ ? pool_->n_threads() : 1;
        const int n_tot = ka + (ly.f_has_shexp ? 1 : 0);
        if (qpool_active && qpool_plan_.n_cold_pread > 0 && pool_ && n_t > 1) {
            // Overlap concurrent cold ::pread() (launched FIRST at t=0 across UFS queues)
            // with Shared Expert + HOT RAM-resident experts in one lock-free parallel_dynamic wave!
            int order[65];
            int n_tasks = 0;
            for (int k = 0; k < ka; ++k) {
                if (qpool_plan_.items[static_cast<size_t>(k)].needs_pread) order[n_tasks++] = k;
            }
            if (ly.f_has_shexp) order[n_tasks++] = -1;
            for (int k = 0; k < ka; ++k) {
                if (!qpool_plan_.items[static_cast<size_t>(k)].needs_pread) order[n_tasks++] = k;
            }
            pool_->parallel_dynamic(n_tasks, [&](int a0, int a1) {
                for (int a = a0; a < a1; ++a) {
                    const int tag = order[a];
                    if (tag < 0) run_shexp_step(nullptr);
                    else         run_one_exp(tag, nullptr);
                }
            });
        } else if (!zipf_pin && pool_ && n_t > 1 && ly.f_has_shexp && n_tot <= n_t && n_tot * 2 >= n_t) {
            // Tarkh v2.1 L1: Single-wave parallel dispatch of shared_expert + all ka routed experts
            // (e.g. 7 tasks on 8T -> 1 barrier/layer instead of 15 = -560 barriers/tok, 0 Wave-2 tail!)
            pool_->parallel_dynamic(n_tot, [&](int a0, int a1) {
                for (int a = a0; a < a1; ++a) {
                    if (a == 0) run_shexp_step(nullptr);
                    else        run_one_exp(a - 1, nullptr);
                }
            });
        } else {
            // Compute shared_expert BEFORE the ka routed experts (overlaps UFS MADV_WILLNEED when zipf_pin).
            run_shexp_step(pool_);
            if (pool_ && n_t > 1 && ka >= n_t) {
                pool_->parallel_steal(ka, 1, [&](int k0, int k1) {
                    for (int k = k0; k < k1; ++k) run_one_exp(k, nullptr);
                });
            } else {
                for (int k = 0; k < ka; ++k) run_one_exp(k, pool_);
            }
        }
        if (const int err = qpool_io_err.load(std::memory_order_relaxed); err != 0) {
            throw std::runtime_error("QuantaExpertPool: ::pread() failed in Qwen4 step MoE (errno=" +
                                     std::to_string(err) + ")");
        }

        // Accumulate in exact top-K order, then shared_expert -> 0.0f bit-exact determinism (1T == 4T, B=1 == B>1)
        std::memset(out, 0, static_cast<size_t>(H) * sizeof(float));
        for (int k = 0; k < ka; ++k) {
            const float w = top_w[k];
            const float * eo = exp_outs_.data() + static_cast<size_t>(k) * H;
            fma_add_scaled_vec(out, eo, w, H);
        }
        if (ly.f_has_shexp) {
            fma_add_scaled_vec(out, sh_out_.data(), sh_g, H);
        }

        if (qpool_active) {
            quanta_pool_.commit_promotions(qpool_plan_);
            if (l == quanta_pool_.last_moe_layer()) {
                quanta_pool_.on_decode_step_done();
            }
            return;
        }

        // v2.0.5 Qwen4-35B Zipf-Pin Rocket Opt #2: Evict strictly interior 4K pages of cold Zipf-tail experts
        // immediately after execution so cold tail reads NEVER evict hot Zipf experts from OS page cache!
        //   - TARKH002 (HBCQ): cold experts are mixed (hbcq1p5) or k=1 (while hot Top-112 are uniform hbcq2).
        //   - TARKH001 (TVQ): track lightweight per-layer hit counts; after >16 decode steps, experts with
        //     hit count <= 1 self-evict via MADV_DONTNEED while hot Zipf experts (hits >= 2) stay pinned!
        if (zipf_pin && fbase && fsize > 0u) {
            if (decode_mem_check_layer_ < 0) decode_mem_check_layer_ = l;
            if (l == decode_mem_check_layer_ && ((decode_mem_check_steps_++ & 7) == 0)) {
                cached_decode_mem_avail_mib_ = read_linux_mem_avail_mib();
                cached_decode_mem_free_mib_ = read_linux_mem_free_mib();
            }
            if (static_cast<int>(decode_layer_steps_.size()) < cfg_.n_layer) {
                decode_layer_steps_.assign(static_cast<size_t>(cfg_.n_layer), 0);
            }
            if (static_cast<int>(decode_exp_hits_.size()) < cfg_.n_layer) {
                decode_exp_hits_.resize(static_cast<size_t>(cfg_.n_layer));
            }
            auto & l_hits = decode_exp_hits_[static_cast<size_t>(l)];
            if (static_cast<int>(l_hits.size()) < E) {
                l_hits.assign(static_cast<size_t>(E), static_cast<uint16_t>(0));
            }
            const int cur_dec_step = ++decode_layer_steps_[static_cast<size_t>(l)];
            // Linux MemAvailable counts clean mmap page cache as available even during active kswapd thrashing;
            // checking MemFree < 768 MiB catches page-cache saturation BEFORE kswapd evicts hot Zipf experts!
            const bool low_ram_evict =
                (cached_decode_mem_free_mib_ > 0 && cached_decode_mem_free_mib_ < 768) ||
                (cached_decode_mem_avail_mib_ > 0 && cached_decode_mem_avail_mib_ < 1800);
            const int ffd = tarkh_file_.fd();
            (void)ffd;
            auto drop_cold_lin = [&](const qwen4_tarkh_detail::TarkhLinear & W, uint16_t exp_hits) {
                bool is_cold = false;
                if (W.kind == qc::tarkh::StorageKind::TarkhBCQ) {
                    is_cold = (W.hbcq.is_mixed() || W.hbcq.uniform_k() == 1);
                } else if (W.kind == qc::tarkh::StorageKind::TarkhVQ) {
                    is_cold = (cur_dec_step > 16 && exp_hits <= 1u);
                }
                if (!is_cold) return;
                const uint8_t * ptr = nullptr;
                size_t len = 0u;
                get_lin_span(W, ptr, len);
                if (!ptr || len < 2u * ps) return;
                const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
                const uintptr_t p1 = p0 + len;
                if (p0 < fb_addr || p1 > fe_addr) return;
                const uintptr_t a0 = (p0 + ps - 1u) & ~(ps - 1u);
                const uintptr_t a1 = p1 & ~(ps - 1u);
                if (a1 > a0) {
                    const size_t clen = a1 - a0;
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                    if (ffd >= 0) {
                        ::posix_fadvise(ffd, static_cast<off_t>(a0 - fb_addr), static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                    }
#endif
                }
            };
            for (int k = 0; k < ka; ++k) {
                const int e = top_e[k];
                if (l_hits[static_cast<size_t>(e)] < 65535u) {
                    ++l_hits[static_cast<size_t>(e)];
                }
                if (low_ram_evict) {
                    const uint16_t eh = l_hits[static_cast<size_t>(e)];
                    if (fused_gu) {
                        drop_cold_lin(ly.f_exp_gate_up[static_cast<size_t>(e)], eh);
                    } else {
                        drop_cold_lin(ly.f_exp_gate[static_cast<size_t>(e)], eh);
                        drop_cold_lin(ly.f_exp_up[static_cast<size_t>(e)], eh);
                    }
                    drop_cold_lin(ly.f_exp_down[static_cast<size_t>(e)], eh);
                }
            }
        }
    }

    void run_moe_batch_tarkh(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b,
                             bool is_last_prefill_chunk = false) {
        const bool pdet = (opts_.profile_detail && spec_recording_);
        using PClk = std::chrono::steady_clock;
        const int H = cfg_.n_embd;
        if (!ly.f_has_moe) {
            const int MI = ly.f_dense_gate.N;
            if (static_cast<int>(ba_.sg_b.size()) < B * MI) ba_.sg_b.resize(static_cast<size_t>(B) * MI);
            if (static_cast<int>(ba_.su_b.size()) < B * MI) ba_.su_b.resize(static_cast<size_t>(B) * MI);
            int n_a8 = 0;
            tarkh_proj_batch(ly.f_dense_gate, B, cur_b, H, ba_.sg_b.data(), MI, n_a8);
            tarkh_proj_batch(ly.f_dense_up,   B, cur_b, H, ba_.su_b.data(), MI, n_a8);
            if (ly.lora_dense_gate.enabled() || ly.lora_dense_up.enabled()) {
                for (int t = 0; t < B; ++t) {
                    const float * xt = cur_b + static_cast<size_t>(t) * H;
                    if (ly.lora_dense_gate.enabled()) apply_dense_lora(ly.lora_dense_gate, xt, nullptr, H, ba_.sg_b.data() + static_cast<size_t>(t) * MI, MI);
                    if (ly.lora_dense_up.enabled())   apply_dense_lora(ly.lora_dense_up,   xt, nullptr, H, ba_.su_b.data() + static_cast<size_t>(t) * MI, MI);
                }
            }
            silu_mul_vec(ba_.sg_b.data(), ba_.sg_b.data(), ba_.su_b.data(), B * MI);
            int n_a8_d = 0;
            tarkh_proj_batch(ly.f_dense_down, B, ba_.sg_b.data(), MI, out_b, H, n_a8_d);
            if (ly.lora_dense_down.enabled()) {
                for (int t = 0; t < B; ++t) {
                    apply_dense_lora(ly.lora_dense_down, ba_.sg_b.data() + static_cast<size_t>(t) * MI, nullptr, MI,
                                     out_b + static_cast<size_t>(t) * H, H);
                }
            }
            return;
        }

        const int E  = ly.f_router.N;
        const int base_K = (opts_.override_k > 0) ? std::min(opts_.override_k, E) : std::min(cfg_.n_expert_used, E);
        const int K  = std::min(layer_moe_k_cap(l, base_K), E);
        const int MI = cfg_.n_ff_exp;
        const int SI = cfg_.n_ff_shexp;
        const int BK = B * K;

        auto tm0 = pdet ? PClk::now() : PClk::time_point{};
        int n_a8_r = 0;
        tarkh_proj_batch(ly.f_router, B, cur_b, H, ba_.rlog_b.data(), E, n_a8_r);

        for (int t = 0; t < B; ++t) {
            int * te = ba_.top_e_all.data() + static_cast<size_t>(t) * K;
            float * tw = ba_.top_w_all.data() + static_cast<size_t>(t) * K;
            ba_.top_k_act[static_cast<size_t>(t)] = tarkh_route_topk(l, ba_.rlog_b.data() + static_cast<size_t>(t) * E, E, K, te, tw);
        }

        // Root-Protected MoE-Spec Expert Budgeting (`--moe-spec-budget`) for TARKH Speculative Verify!
        // Sprint-6B Law #1/Law #3 default: 0 (exact lossless verification, zero draft-node pruning ->
        // 100% Math10 parity AND faster acceptance at spec_k=5!). Pass explicit --moe-spec-budget > 0 to cap.
        const int eff_moe_budget = (opts_.moe_spec_budget > 0) ? opts_.moe_spec_budget : 0;
        if (eff_moe_budget > 0 && spec_recording_ && B >= 2 && B <= 16 && E <= 512) {
            uint8_t locked[512] = {};
            uint8_t kept[512] = {};
            float exp_mass[512] = {};
            int n_locked = 0;
            const int lock_nodes = (B >= 3) ? 2 : 1;
            for (int t = 0; t < lock_nodes; ++t) {
                const int * te = ba_.top_e_all.data() + static_cast<size_t>(t) * K;
                const int ka = ba_.top_k_act[static_cast<size_t>(t)];
                for (int k = 0; k < ka; ++k) {
                    const int e = te[k];
                    if (!locked[e]) {
                        locked[e] = 1;
                        kept[e] = 1;
                        ++n_locked;
                    }
                }
            }
            int n_cand = 0;
            int cand_e[512];
            for (int t = lock_nodes; t < B; ++t) {
                const int * te = ba_.top_e_all.data() + static_cast<size_t>(t) * K;
                const float * tw = ba_.top_w_all.data() + static_cast<size_t>(t) * K;
                const int ka = ba_.top_k_act[static_cast<size_t>(t)];
                for (int k = 0; k < ka; ++k) {
                    const int e = te[k];
                    if (locked[e]) continue;
                    if (exp_mass[e] == 0.0f) cand_e[n_cand++] = e;
                    exp_mass[e] += tw[k];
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
                for (int t = lock_nodes; t < B; ++t) {
                    int * te = ba_.top_e_all.data() + static_cast<size_t>(t) * K;
                    float * tw = ba_.top_w_all.data() + static_cast<size_t>(t) * K;
                    const int orig_ka = ba_.top_k_act[static_cast<size_t>(t)];
                    const int min_ka = std::min(orig_ka, std::max(3, opts_.moe_k_min));
                    int orig_e[64];
                    float orig_w[64];
                    for (int k = 0; k < orig_ka; ++k) { orig_e[k] = te[k]; orig_w[k] = tw[k]; }
                    int new_ka = 0;
                    float wsum = 0.0f;
                    for (int k = 0; k < orig_ka; ++k) {
                        if (kept[orig_e[k]]) {
                            te[new_ka] = orig_e[k];
                            tw[new_ka] = orig_w[k];
                            wsum += orig_w[k];
                            ++new_ka;
                        }
                    }
                    if (new_ka < min_ka) {
                        for (int k = 0; k < orig_ka && new_ka < min_ka; ++k) {
                            if (!kept[orig_e[k]]) {
                                te[new_ka] = orig_e[k];
                                tw[new_ka] = orig_w[k];
                                wsum += orig_w[k];
                                ++new_ka;
                            }
                        }
                    }
                    // Eq. 4 norm preservation: tw[k] already equals p_k / sum(top_{K_train});
                    // skipping naive renormalization prevents draft-token norm inflation & boosts spec acceptance!
                    if (!opts_.moe_eq4) {
                        const float inv_w = 1.0f / std::max(wsum, 1e-12f);
                        for (int k = 0; k < new_ka; ++k) tw[k] *= inv_w;
                    }
                    ba_.top_k_act[static_cast<size_t>(t)] = new_ka;
                }
            }
        }

        std::fill(ba_.exp_counts.begin(), ba_.exp_counts.begin() + E, 0);
        for (int t = 0; t < B; ++t) {
            const int * te = ba_.top_e_all.data() + static_cast<size_t>(t) * K;
            const int ka = ba_.top_k_act[static_cast<size_t>(t)];
            for (int k = 0; k < ka; ++k) ba_.exp_counts[static_cast<size_t>(te[k])]++;
        }

        ba_.active_exps.clear();
        int running = 0;
        for (int e = 0; e < E; ++e) {
            ba_.exp_offsets[static_cast<size_t>(e)] = running;
            const int cnt = ba_.exp_counts[static_cast<size_t>(e)];
            if (cnt > 0) {
                ba_.active_exps.push_back(e);
                running += cnt;
            }
        }
        ba_.exp_offsets[static_cast<size_t>(E)] = running;

        static thread_local std::vector<int> tl_cursor;
        tl_cursor.assign(ba_.exp_offsets.begin(), ba_.exp_offsets.begin() + E);
        for (int t = 0; t < B; ++t) {
            const int ka = ba_.top_k_act[static_cast<size_t>(t)];
            for (int k = 0; k < ka; ++k) {
                const int e = ba_.top_e_all[static_cast<size_t>(t) * K + k];
                const int slot = tl_cursor[static_cast<size_t>(e)]++;
                ba_.bkt_tok[static_cast<size_t>(slot)] = t;
                ba_.bkt_w[static_cast<size_t>(slot)] = ba_.top_w_all[static_cast<size_t>(t) * K + k];
                ba_.tok_slot[static_cast<size_t>(t) * K + k] = slot;
            }
        }
        auto tm1 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) {
            prof_.b_moe_router_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            prof_.b_unique_exps += static_cast<int64_t>(ba_.active_exps.size());
            prof_.b_tot_exp_toks += static_cast<int64_t>(running);
        }

        // Quantize cur_b[0..B-1] ONCE per unique (rot_in, sign_in_bits) across all active experts + shared expert!
        int n_a8 = 0;
        const bool fused_gu = !ly.f_exp_gate_up.empty();
        const bool qpool_active = quanta_pool_.active();
        const bool qpool_is_prefill = (B >= 32);

        // Schedule heaviest multi-token experts first for optimal thread load-balance AND so cold-start
        // Quanta RssAnon slot fills claim the hottest experts in this chunk first (zero impact on determinism!).
        const int n_act = static_cast<int>(ba_.active_exps.size());
        if (n_act > 1 && B > 1) {
            std::sort(ba_.active_exps.begin(), ba_.active_exps.end(), [&](int a, int b) {
                const int ca = ba_.exp_counts[static_cast<size_t>(a)];
                const int cb = ba_.exp_counts[static_cast<size_t>(b)];
                return (ca != cb) ? (ca > cb) : (a < b);
            });
        }

        if (qpool_active) {
            quanta_pool_.plan_layer(l, ba_.active_exps.data(), ba_.exp_counts.data(),
                                    n_act, qpool_is_prefill, qpool_plan_);
        }

        // v2.0.5 Spec-Verify UFS Readahead Overlap: for B=2..16 speculative verify when file-backed
        // Zipf-pinning is active (skipped when Quanta Pool owns routed experts!).
        const bool spec_willneed_active = !qpool_active && (spec_recording_ || spec_tree_mode_) &&
                                          B >= 2 && B <= 16 && tarkh_zipf_pin_active_;
        if (spec_willneed_active) {
            const uint8_t * fbase = tarkh_file_.file_bytes();
            const size_t fsize = tarkh_file_.file_size();
            if (fbase && fsize > 0u) {
                const uintptr_t fb_addr = reinterpret_cast<uintptr_t>(fbase);
                const uintptr_t fe_addr = fb_addr + fsize;
                const size_t ps = tarkh_page_size_;
                auto willneed_lin = [&](const qwen4_tarkh_detail::TarkhLinear & W) {
                    const uint8_t * ptr = nullptr;
                    size_t len = 0u;
                    if (W.kind == qc::tarkh::StorageKind::TarkhBCQ && W.hbcq.data && W.hbcq.data_nbytes > 0) {
                        ptr = W.hbcq.data;
                        len = W.hbcq.total_bytes();
                    } else if (W.kind == qc::tarkh::StorageKind::TarkhVQ && W.tvq.packed && W.tvq.N > 0 && W.tvq.K > 0) {
                        ptr = W.tvq.packed;
                        len = static_cast<size_t>(W.tvq.N / 4) * qc::tarkh::tvq_strip_bytes(W.tvq.code, W.tvq.K);
                    } else if (W.kind == qc::tarkh::StorageKind::Packed && W.packed.streams && W.packed.N > 0 && W.packed.K > 0) {
                        ptr = reinterpret_cast<const uint8_t *>(W.packed.streams);
                        len = static_cast<size_t>(W.packed.N / 16) * static_cast<size_t>(W.packed.K / 16) *
                              static_cast<size_t>(qc::tarkh::code_spec(W.packed.code).W) * sizeof(uint32_t);
                    } else if (W.kind == qc::tarkh::StorageKind::Plain8 && W.plain8.u8 && W.plain8.N > 0 && W.plain8.K > 0) {
                        ptr = W.plain8.u8;
                        len = static_cast<size_t>(W.plain8.N) * static_cast<size_t>(W.plain8.K);
                    }
                    if (!ptr || len == 0u) return;
                    const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
                    const uintptr_t p1 = p0 + len;
                    if (p0 < fb_addr || p1 > fe_addr) return;
                    const uintptr_t a0 = p0 & ~(ps - 1u);
                    const uintptr_t a1 = std::min(fe_addr, (p1 + ps - 1u) & ~(ps - 1u));
                    if (a1 > a0) {
                        ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_WILLNEED);
                    }
                };
                // Sprint-6B: Skip redundant MADV_WILLNEED syscalls for experts already hot in RAM (hits > 2),
                // eliminating ~1,100 serial mmap_lock/PTE-walk syscalls per speculative round while keeping 100%
                // of UFS readahead overlap for genuinely cold experts!
                const bool has_hits = (l < static_cast<int>(decode_exp_hits_.size()) &&
                                       static_cast<int>(decode_exp_hits_[static_cast<size_t>(l)].size()) >= E);
                const uint16_t * l_hits_ptr = has_hits ? decode_exp_hits_[static_cast<size_t>(l)].data() : nullptr;
                for (int eid : ba_.active_exps) {
                    if (l_hits_ptr && l_hits_ptr[static_cast<size_t>(eid)] > 2u) continue;
                    if (fused_gu) {
                        willneed_lin(ly.f_exp_gate_up[static_cast<size_t>(eid)]);
                    } else {
                        willneed_lin(ly.f_exp_gate[static_cast<size_t>(eid)]);
                        willneed_lin(ly.f_exp_up[static_cast<size_t>(eid)]);
                    }
                    willneed_lin(ly.f_exp_down[static_cast<size_t>(eid)]);
                }
            }
            // Tarkh v2.1 L1: Run hot-in-RAM experts + shared_expert first inside parallel_dynamic so
            // MADV_WILLNEED readahead completes for cold experts without breaking fuse_shexp!
            if (l < static_cast<int>(decode_exp_hits_.size()) &&
                static_cast<int>(decode_exp_hits_[static_cast<size_t>(l)].size()) >= E) {
                const auto & l_hits = decode_exp_hits_[static_cast<size_t>(l)];
                std::stable_partition(ba_.active_exps.begin(), ba_.active_exps.end(), [&](int eid) {
                    return l_hits[static_cast<size_t>(eid)] > 2u;
                });
            }
        }
        if (fused_gu) {
            const size_t need_gu = static_cast<size_t>(BK) * static_cast<size_t>(2 * MI);
            if (tarkh_moe_gu_b_.size() < need_gu) tarkh_moe_gu_b_.resize(need_gu);
        } else {
            const size_t need_sep = static_cast<size_t>(BK) * static_cast<size_t>(MI);
            if (ba_.moe_tg.size() < need_sep) ba_.moe_tg.resize(need_sep);
            if (ba_.moe_tu.size() < need_sep) ba_.moe_tu.resize(need_sep);
        }
        const size_t need_mid = static_cast<size_t>(BK) * static_cast<size_t>(MI);
        if (tarkh_moe_mid_b_.size() < need_mid) tarkh_moe_mid_b_.resize(need_mid);

        for (int eid : ba_.active_exps) {
            if (fused_gu) {
                tarkh_get_a8_batch(ly.f_exp_gate_up[static_cast<size_t>(eid)], B, cur_b, H, n_a8);
            } else {
                tarkh_get_a8_batch(ly.f_exp_gate[static_cast<size_t>(eid)], B, cur_b, H, n_a8);
                tarkh_get_a8_batch(ly.f_exp_up[static_cast<size_t>(eid)],   B, cur_b, H, n_a8);
            }
        }
        if (ly.f_has_shexp) {
            tarkh_get_a8_batch(ly.f_sh_gate, B, cur_b, H, n_a8);
            tarkh_get_a8_batch(ly.f_sh_up,   B, cur_b, H, n_a8);
        }

        auto find_batch_a8 = [&](const qwen4_tarkh_detail::TarkhLinear & W) -> const qc::tarkh::QuantInputA8 * {
            if (!W.uses_a8()) return nullptr;
            for (int i = 0; i < n_a8; ++i) {
                const auto & s = tarkh_a8_batch_cache_[i];
                if (s.B == B && s.K == W.K && s.rot_in == W.rot_in &&
                    s.sign_in_bits == W.sign_in_bits && s.perm_in_ptr == W.perm_in_ptr) {
                    return s.xqs.data();
                }
            }
            return nullptr;
        };

        [[maybe_unused]] auto copy_a8_slot = [](qc::tarkh::QuantInputA8 & dst, const qc::tarkh::QuantInputA8 & src) {
            dst.K = src.K;
            dst.scale = src.scale;
            dst.sum_a = src.sum_a;
            dst.perm_ptr = src.perm_ptr;
            dst.perm_is_u16 = src.perm_is_u16;
            dst.has_tvq2d = src.has_tvq2d;
            dst.q.resize(src.q.size());
            if (!src.q.empty()) std::memcpy(dst.q.data(), src.q.data(), src.q.size());
            if (src.has_tvq2d) {
                dst.q_tvq2d.resize(src.q_tvq2d.size());
                if (!src.q_tvq2d.empty()) std::memcpy(dst.q_tvq2d.data(), src.q_tvq2d.data(), src.q_tvq2d.size());
            }
            dst.has_hbcq = src.has_hbcq;
            if (src.has_hbcq) {
                dst.hbcq_lo = src.hbcq_lo;
                dst.hbcq_hi = src.hbcq_hi;
                dst.hbcq_sum_xg = src.hbcq_sum_xg;
            }
        };

        std::atomic<int> qpool_io_err{0};
        auto exec_expert = [&](int eid, ThreadPool * inner_pool) {
            const int off = ba_.exp_offsets[static_cast<size_t>(eid)];
            const int nb_tok = ba_.exp_offsets[static_cast<size_t>(eid + 1)] - off;

            static thread_local std::vector<const float *> tl_xs;
            static thread_local std::vector<float *> tl_ys_mid, tl_ys_out, tl_ys_gu, tl_ys_g, tl_ys_u;
            static thread_local std::vector<const float *> tl_c_mid;
            static thread_local std::vector<qc::tarkh::QuantInputA8> tl_sub_xqs, tl_mid_xqs;

            tl_xs.resize(static_cast<size_t>(nb_tok));
            tl_ys_mid.resize(static_cast<size_t>(nb_tok));
            tl_ys_out.resize(static_cast<size_t>(nb_tok));
            tl_c_mid.resize(static_cast<size_t>(nb_tok));
            for (int i = 0; i < nb_tok; ++i) {
                const int slot = off + i;
                const int bt = ba_.bkt_tok[static_cast<size_t>(slot)];
                tl_xs[static_cast<size_t>(i)]     = cur_b + static_cast<size_t>(bt) * H;
                tl_ys_mid[static_cast<size_t>(i)] = tarkh_moe_mid_b_.data() + static_cast<size_t>(slot) * MI;
                tl_ys_out[static_cast<size_t>(i)] = ba_.moe_out.data() + static_cast<size_t>(slot) * H;
                tl_c_mid[static_cast<size_t>(i)]  = tl_ys_mid[static_cast<size_t>(i)];
            }

            qwen4_tarkh_detail::TarkhLinear qpool_gu_copy, qpool_g_copy, qpool_u_copy, qpool_dn_copy;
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
                    qpool_g_copy = ly.f_exp_gate[static_cast<size_t>(eid)];
                    qpool_u_copy = ly.f_exp_up[static_cast<size_t>(eid)];
                    quanta_pool_.patch_linear(l, eid, 0, sbase, qpool_g_copy.kind, qpool_g_copy.tvq, qpool_g_copy.hbcq);
                    quanta_pool_.patch_linear(l, eid, 1, sbase, qpool_u_copy.kind, qpool_u_copy.tvq, qpool_u_copy.hbcq);
                }
                qpool_dn_copy = ly.f_exp_down[static_cast<size_t>(eid)];
                quanta_pool_.patch_linear(l, eid, fused_gu ? 1 : 2, sbase, qpool_dn_copy.kind, qpool_dn_copy.tvq, qpool_dn_copy.hbcq);
            }

            if (fused_gu) {
                const auto & Wgu = qpool_active ? qpool_gu_copy : ly.f_exp_gate_up[static_cast<size_t>(eid)];
                tl_ys_gu.resize(static_cast<size_t>(nb_tok));
                for (int i = 0; i < nb_tok; ++i) {
                    tl_ys_gu[static_cast<size_t>(i)] = tarkh_moe_gu_b_.data() + static_cast<size_t>(off + i) * static_cast<size_t>(2 * MI);
                }
                if (const qc::tarkh::QuantInputA8 * base_xqs = find_batch_a8(Wgu)) {
                    if (nb_tok == 1) {
                        const int bt = ba_.bkt_tok[static_cast<size_t>(off)];
                        Wgu.matvec_preq(base_xqs[bt], tl_xs[0], tl_ys_gu[0], inner_pool);
                    } else {
                        static thread_local std::vector<const qc::tarkh::QuantInputA8 *> tl_xqp;
                        if (static_cast<int>(tl_xqp.size()) < nb_tok) tl_xqp.resize(static_cast<size_t>(nb_tok));
                        for (int i = 0; i < nb_tok; ++i) tl_xqp[static_cast<size_t>(i)] = &base_xqs[ba_.bkt_tok[static_cast<size_t>(off + i)]];
                        Wgu.matmul_batch_preq_ptrs(tl_xqp.data(), tl_xs.data(), nb_tok, tl_ys_gu.data(), inner_pool);
                    }
                } else {
                    Wgu.matmul_batch_f32(tl_xs.data(), nb_tok, tl_ys_gu.data(), inner_pool);
                }
                for (int i = 0; i < nb_tok; ++i) {
                    const float * gate = tl_ys_gu[static_cast<size_t>(i)];
                    silu_mul_vec(tl_ys_mid[static_cast<size_t>(i)], gate, gate + MI, MI);
                }
            } else {
                const auto & Wg = qpool_active ? qpool_g_copy : ly.f_exp_gate[static_cast<size_t>(eid)];
                const auto & Wu = qpool_active ? qpool_u_copy : ly.f_exp_up[static_cast<size_t>(eid)];
                tl_ys_g.resize(static_cast<size_t>(nb_tok));
                tl_ys_u.resize(static_cast<size_t>(nb_tok));
                for (int i = 0; i < nb_tok; ++i) {
                    tl_ys_g[static_cast<size_t>(i)] = ba_.moe_tg.data() + static_cast<size_t>(off + i) * MI;
                    tl_ys_u[static_cast<size_t>(i)] = ba_.moe_tu.data() + static_cast<size_t>(off + i) * MI;
                }
                if (const qc::tarkh::QuantInputA8 * bx = find_batch_a8(Wg)) {
                    if (nb_tok == 1) {
                        Wg.matvec_preq(bx[ba_.bkt_tok[static_cast<size_t>(off)]], tl_xs[0], tl_ys_g[0], inner_pool);
                    } else {
                        static thread_local std::vector<const qc::tarkh::QuantInputA8 *> tl_xqp_g;
                        if (static_cast<int>(tl_xqp_g.size()) < nb_tok) tl_xqp_g.resize(static_cast<size_t>(nb_tok));
                        for (int i = 0; i < nb_tok; ++i) tl_xqp_g[static_cast<size_t>(i)] = &bx[ba_.bkt_tok[static_cast<size_t>(off + i)]];
                        Wg.matmul_batch_preq_ptrs(tl_xqp_g.data(), tl_xs.data(), nb_tok, tl_ys_g.data(), inner_pool);
                    }
                } else {
                    Wg.matmul_batch_f32(tl_xs.data(), nb_tok, tl_ys_g.data(), inner_pool);
                }
                if (const qc::tarkh::QuantInputA8 * bx = find_batch_a8(Wu)) {
                    if (nb_tok == 1) {
                        Wu.matvec_preq(bx[ba_.bkt_tok[static_cast<size_t>(off)]], tl_xs[0], tl_ys_u[0], inner_pool);
                    } else {
                        static thread_local std::vector<const qc::tarkh::QuantInputA8 *> tl_xqp_u;
                        if (static_cast<int>(tl_xqp_u.size()) < nb_tok) tl_xqp_u.resize(static_cast<size_t>(nb_tok));
                        for (int i = 0; i < nb_tok; ++i) tl_xqp_u[static_cast<size_t>(i)] = &bx[ba_.bkt_tok[static_cast<size_t>(off + i)]];
                        Wu.matmul_batch_preq_ptrs(tl_xqp_u.data(), tl_xs.data(), nb_tok, tl_ys_u.data(), inner_pool);
                    }
                } else {
                    Wu.matmul_batch_f32(tl_xs.data(), nb_tok, tl_ys_u.data(), inner_pool);
                }
                for (int i = 0; i < nb_tok; ++i) {
                    silu_mul_vec(tl_ys_mid[static_cast<size_t>(i)], tl_ys_g[static_cast<size_t>(i)], tl_ys_u[static_cast<size_t>(i)], MI);
                }
            }

            const auto & Wdn = qpool_active ? qpool_dn_copy : ly.f_exp_down[static_cast<size_t>(eid)];
            if (Wdn.uses_a8()) {
                if (static_cast<int>(tl_mid_xqs.size()) < nb_tok) tl_mid_xqs.resize(static_cast<size_t>(nb_tok));
                const bool need_2d = Wdn.needs_tvq2d();
                const bool need_hbcq = Wdn.needs_hbcq();
                for (int i = 0; i < nb_tok; ++i) {
                    qc::tarkh::quantize_a8_tvq(tl_c_mid[static_cast<size_t>(i)], Wdn.K, Wdn.rot_in, Wdn.sign_in_bits,
                                              Wdn.perm_in_ptr, Wdn.perm_in_is_u16, need_2d,
                                              tl_mid_xqs[static_cast<size_t>(i)], need_hbcq);
                }
                Wdn.matmul_batch_preq(tl_mid_xqs.data(), tl_c_mid.data(), nb_tok, tl_ys_out.data(), inner_pool);
            } else {
                Wdn.matmul_batch_f32(tl_c_mid.data(), nb_tok, tl_ys_out.data(), inner_pool);
            }
        };

        // Tarkh v2.1 L1: Keep shared_expert fused inside the routed-MoE parallel_dynamic wave even when
        // spec_willneed_active is true (fixes 120-barrier trap on 12 GB phones!). Hot experts + shexp run
        // first so MADV_WILLNEED readahead still overlaps cleanly; when un-fused, sh_gate + sh_up fuse in 1 barrier!
        const bool shexp_done_early = false;
        const bool fuse_shexp = ly.f_has_shexp && pool_ && pool_->n_threads() > 1 && n_act >= 2;
        auto exec_shexp = [&](ThreadPool * sh_pool = nullptr) {
            float * sg_b = ba_.sg_b.data();
            float * su_b = ba_.su_b.data();
            float * so_b = ba_.so_b.data();
            static thread_local std::vector<const float *> tl_xs, tl_cmid;
            static thread_local std::vector<float *> tl_yg, tl_yu, tl_yo;
            static thread_local std::vector<qc::tarkh::QuantInputA8> tl_sd_xqs;
            tl_xs.resize(static_cast<size_t>(B));
            tl_yg.resize(static_cast<size_t>(B));
            tl_yu.resize(static_cast<size_t>(B));
            tl_cmid.resize(static_cast<size_t>(B));
            tl_yo.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                tl_xs[static_cast<size_t>(t)]   = cur_b + static_cast<size_t>(t) * H;
                tl_yg[static_cast<size_t>(t)]   = sg_b  + static_cast<size_t>(t) * SI;
                tl_yu[static_cast<size_t>(t)]   = su_b  + static_cast<size_t>(t) * SI;
                tl_cmid[static_cast<size_t>(t)] = sg_b  + static_cast<size_t>(t) * SI;
                tl_yo[static_cast<size_t>(t)]   = so_b  + static_cast<size_t>(t) * H;
            }
            const qc::tarkh::QuantInputA8 * bx_g = find_batch_a8(ly.f_sh_gate);
            const qc::tarkh::QuantInputA8 * bx_u = find_batch_a8(ly.f_sh_up);
            const bool can_fuse_sh_gu = sh_pool && sh_pool->n_threads() > 1 && bx_g && bx_u &&
                !(B >= 32 && ly.f_sh_gate.vk_prefill) &&
                ly.f_sh_gate.kind == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_sh_up.kind   == qc::tarkh::StorageKind::TarkhVQ &&
                ly.f_sh_gate.tvq.rot_out <= 1 && ly.f_sh_up.tvq.rot_out <= 1 &&
                ly.f_sh_gate.N == SI && ly.f_sh_up.N == SI && (SI & 3) == 0;
            bool silu_done = false;
            if (can_fuse_sh_gu) {
                const int u_si = SI / 4;
                const int grain = std::max(4, u_si / (sh_pool->n_threads() * 4));
                const bool fuse_silu = !ly.lora_sh_gate.enabled() && !ly.lora_sh_up.enabled();
                sh_pool->parallel_steal(u_si, grain, [&](int u0, int u1) {
                    const int r0 = u0 * 4, r1 = u1 * 4;
                    qc::tarkh::matmul_batch_q8(ly.f_sh_gate.tvq, bx_g, B, tl_yg.data(), nullptr, r0, r1);
                    qc::tarkh::matmul_batch_q8(ly.f_sh_up.tvq,   bx_u, B, tl_yu.data(), nullptr, r0, r1);
                    if (fuse_silu) {
                        for (int t = 0; t < B; ++t) {
                            silu_mul_vec(tl_yg[static_cast<size_t>(t)] + r0,
                                         tl_yg[static_cast<size_t>(t)] + r0,
                                         tl_yu[static_cast<size_t>(t)] + r0, r1 - r0);
                        }
                    }
                });
                silu_done = fuse_silu;
            } else {
                if (bx_g) ly.f_sh_gate.matmul_batch_preq(bx_g, tl_xs.data(), B, tl_yg.data(), sh_pool);
                else      ly.f_sh_gate.matmul_batch_f32(tl_xs.data(), B, tl_yg.data(), sh_pool);
                if (bx_u) ly.f_sh_up.matmul_batch_preq(bx_u, tl_xs.data(), B, tl_yu.data(), sh_pool);
                else      ly.f_sh_up.matmul_batch_f32(tl_xs.data(), B, tl_yu.data(), sh_pool);
            }
            if (ly.lora_sh_gate.enabled() || ly.lora_sh_up.enabled()) {
                for (int t = 0; t < B; ++t) {
                    const float * xt = cur_b + static_cast<size_t>(t) * H;
                    if (ly.lora_sh_gate.enabled()) apply_dense_lora(ly.lora_sh_gate, xt, nullptr, H, sg_b + static_cast<size_t>(t) * SI, SI);
                    if (ly.lora_sh_up.enabled())   apply_dense_lora(ly.lora_sh_up,   xt, nullptr, H, su_b + static_cast<size_t>(t) * SI, SI);
                }
            }
            if (!silu_done) {
                const int n_sh = B * SI;
                silu_mul_vec(sg_b, sg_b, su_b, n_sh);
            }
            if (ly.f_sh_down.uses_a8()) {
                if (static_cast<int>(tl_sd_xqs.size()) < B) tl_sd_xqs.resize(static_cast<size_t>(B));
                const bool need_2d = ly.f_sh_down.needs_tvq2d();
                const bool need_hbcq = ly.f_sh_down.needs_hbcq();
                for (int t = 0; t < B; ++t) {
                    qc::tarkh::quantize_a8_tvq(tl_cmid[static_cast<size_t>(t)], ly.f_sh_down.K,
                                              ly.f_sh_down.rot_in, ly.f_sh_down.sign_in_bits,
                                              ly.f_sh_down.perm_in_ptr, ly.f_sh_down.perm_in_is_u16,
                                              need_2d, tl_sd_xqs[static_cast<size_t>(t)], need_hbcq);
                }
                ly.f_sh_down.matmul_batch_preq(tl_sd_xqs.data(), tl_cmid.data(), B, tl_yo.data(), sh_pool);
            } else {
                ly.f_sh_down.matmul_batch_f32(tl_cmid.data(), B, tl_yo.data(), sh_pool);
            }
            if (ly.lora_sh_down.enabled()) {
                for (int t = 0; t < B; ++t) {
                    apply_dense_lora(ly.lora_sh_down, sg_b + static_cast<size_t>(t) * SI, nullptr, SI,
                                     so_b + static_cast<size_t>(t) * H, H);
                }
            }
        };
        if (shexp_done_early) {
            exec_shexp(pool_);
        }

        // Tarkh v2.0.5 RAM-Aware Single-Submit Batched Vulkan MoE Prefill (CPU + Adreno 750 Split-Expert Co-Execution!)
        // Supports BOTH TARKH002 (H-BCQ) AND TARKH001 (TVQ2/TVQ2p5/TVQ3/TVQ4 DP4A)!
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
                  qc::TarkhMoeArch::Qwen4_256E,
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
            vs.gpu_eids.clear();
            vs.cpu_eids.clear();
            vs.gpu_tok_off.clear();

            // Determine whether active routed experts in this layer are TVQ (TARKH001) or HBCQ (TARKH002).
            const int first_eid = ba_.active_exps[0];
            const bool use_tvq_moe =
                vk_.tarkh_tvq_moe_batch_ready() &&
                ly.f_exp_down[static_cast<size_t>(first_eid)].kind == qc::tarkh::StorageKind::TarkhVQ;
            const bool use_hbcq_moe = !use_tvq_moe && vk_.tarkh_moe_batch_ready();

            const int min_gpu_toks = user_mf_override ? 8 : 12;
            const int target_gpu_toks = std::max(min_gpu_toks, static_cast<int>(std::llround(static_cast<double>(running) * vk_moe_frac)));
            int gpu_tok_sum = 0;
            int cpu_tok_sum = 0;
            // ba_.active_exps is already sorted by descending exp_counts (deterministic tie-break on eid).
            for (int eid : ba_.active_exps) {
                const int off = ba_.exp_offsets[static_cast<size_t>(eid)];
                const int nb_tok = ba_.exp_offsets[static_cast<size_t>(eid + 1)] - off;
                bool elig = (use_tvq_moe || use_hbcq_moe) && (nb_tok >= min_gpu_toks && gpu_tok_sum < target_gpu_toks);
                if (elig && qpool_active) {
                    // Quanta Pool: route ONLY HOT RssAnon-resident experts to Vulkan GPU (zero faults!),
                    // keeping ALL COLD experts on CPU workers for parallel zero-pollution ::pread()!
                    const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(eid)];
                    if (pidx < 0 || !qpool_plan_.items[static_cast<size_t>(pidx)].is_hot) {
                        elig = false;
                    }
                }
                if (elig) {
                    const auto & Wdn = ly.f_exp_down[static_cast<size_t>(eid)];
                    if (use_tvq_moe) {
                        if (Wdn.kind != qc::tarkh::StorageKind::TarkhVQ || !AdrenoVk::can_tvq_moe_job(Wdn.tvq)) {
                            elig = false;
                        } else if (fused_gu) {
                            const auto & Wgu = ly.f_exp_gate_up[static_cast<size_t>(eid)];
                            if (Wgu.kind != qc::tarkh::StorageKind::TarkhVQ || !AdrenoVk::can_tvq_moe_job(Wgu.tvq) ||
                                find_batch_a8(Wgu) == nullptr) {
                                elig = false;
                            }
                        } else {
                            const auto & Wg = ly.f_exp_gate[static_cast<size_t>(eid)];
                            const auto & Wu = ly.f_exp_up[static_cast<size_t>(eid)];
                            if (Wg.kind != qc::tarkh::StorageKind::TarkhVQ || !AdrenoVk::can_tvq_moe_job(Wg.tvq) ||
                                Wu.kind != qc::tarkh::StorageKind::TarkhVQ || !AdrenoVk::can_tvq_moe_job(Wu.tvq) ||
                                find_batch_a8(Wg) == nullptr || find_batch_a8(Wu) == nullptr) {
                                elig = false;
                            }
                        }
                    } else {
                        if (Wdn.kind != qc::tarkh::StorageKind::TarkhBCQ || !AdrenoVk::can_hbcq_moe_job(Wdn.hbcq)) {
                            elig = false;
                        } else if (fused_gu) {
                            const auto & Wgu = ly.f_exp_gate_up[static_cast<size_t>(eid)];
                            if (Wgu.kind != qc::tarkh::StorageKind::TarkhBCQ || !AdrenoVk::can_hbcq_moe_job(Wgu.hbcq) ||
                                find_batch_a8(Wgu) == nullptr) {
                                elig = false;
                            }
                        } else {
                            const auto & Wg = ly.f_exp_gate[static_cast<size_t>(eid)];
                            const auto & Wu = ly.f_exp_up[static_cast<size_t>(eid)];
                            if (Wg.kind != qc::tarkh::StorageKind::TarkhBCQ || !AdrenoVk::can_hbcq_moe_job(Wg.hbcq) ||
                                Wu.kind != qc::tarkh::StorageKind::TarkhBCQ || !AdrenoVk::can_hbcq_moe_job(Wu.hbcq) ||
                                find_batch_a8(Wg) == nullptr || find_batch_a8(Wu) == nullptr) {
                                elig = false;
                            }
                        }
                    }
                }
                if (elig) {
                    vs.gpu_eids.push_back(eid);
                    vs.gpu_tok_off.push_back(gpu_tok_sum);
                    gpu_tok_sum += nb_tok;
                } else {
                    vs.cpu_eids.push_back(eid);
                    cpu_tok_sum += nb_tok;
                }
            }

            if (!vs.gpu_eids.empty()) {
                // Split CPU experts 2:1 across Stage 1 (gate_up = 2/3 GPU FLOPs) and Stage 2 (down = 1/3 GPU FLOPs).
                const int shexp_tok_equiv = fuse_shexp ? ((B * SI) / std::max(1, MI)) : 0;
                const int target_c1_toks = std::max(0, ((cpu_tok_sum + shexp_tok_equiv) * 2) / 3 - shexp_tok_equiv);
                vs.cpu_s1.clear();
                vs.cpu_s2.clear();
                int c1_acc = 0;
                for (int eid : vs.cpu_eids) {
                    const int nb_tok = ba_.exp_offsets[static_cast<size_t>(eid + 1)] - ba_.exp_offsets[static_cast<size_t>(eid)];
                    if (c1_acc < target_c1_toks) {
                        vs.cpu_s1.push_back(eid);
                        c1_acc += nb_tok;
                    } else {
                        vs.cpu_s2.push_back(eid);
                    }
                }

                auto exec_cpu_slice = [&](const std::vector<int> & list, size_t beg, size_t end, bool with_shexp) {
                    const int n_c = static_cast<int>(end - beg);
                    if (with_shexp) {
                        if (n_c == 0) {
                            exec_shexp();
                        } else if (pool_ && pool_->n_threads() > 1) {
                            pool_->parallel_dynamic(n_c + 1, [&](int a0, int a1) {
                                for (int k = a0; k < a1; ++k) {
                                    if (k == 0) exec_shexp();
                                    else        exec_expert(list[beg + static_cast<size_t>(k - 1)], nullptr);
                                }
                            });
                        } else {
                            exec_shexp();
                            for (int k = 0; k < n_c; ++k) exec_expert(list[beg + static_cast<size_t>(k)], pool_);
                        }
                    } else if (n_c > 0) {
                        if (pool_ && pool_->n_threads() > 1 && n_c >= 2) {
                            pool_->parallel_dynamic(n_c, [&](int a0, int a1) {
                                for (int k = a0; k < a1; ++k) exec_expert(list[beg + static_cast<size_t>(k)], nullptr);
                            });
                        } else {
                            for (int k = 0; k < n_c; ++k) exec_expert(list[beg + static_cast<size_t>(k)], pool_);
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

                const size_t n_gpu = vs.gpu_eids.size();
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
                    const int eid = vs.gpu_eids[gi];
                    const int off = ba_.exp_offsets[static_cast<size_t>(eid)];
                    const int nb_tok = ba_.exp_offsets[static_cast<size_t>(eid + 1)] - off;
                    const size_t g_off = static_cast<size_t>(vs.gpu_tok_off[gi]);
                    const uint8_t * sbase = qpool_active
                        ? qpool_plan_.items[static_cast<size_t>(qpool_plan_.eid_to_plan[static_cast<size_t>(eid)])].ptr
                        : nullptr;
                    if (fused_gu) {
                        const auto & Wgu = ly.f_exp_gate_up[static_cast<size_t>(eid)];
                        const qc::tarkh::QuantInputA8 * base_xqs = find_batch_a8(Wgu);
                        for (int i = 0; i < nb_tok; ++i) {
                            const int slot = off + i;
                            const int bt = ba_.bkt_tok[static_cast<size_t>(slot)];
                            vs.xqp_g[g_off + static_cast<size_t>(i)] = &base_xqs[bt];
                            vs.yp_gu[g_off + static_cast<size_t>(i)] = vs.gu_buf.data() + (g_off + static_cast<size_t>(i)) * static_cast<size_t>(2 * MI);
                            vs.yp_dn[g_off + static_cast<size_t>(i)] = ba_.moe_out.data() + static_cast<size_t>(slot) * static_cast<size_t>(H);
                        }
                        if (use_tvq_moe) {
                            const qc::tarkh::TarkhVqMatrixView * wptr = &Wgu.tvq;
                            if (qpool_active) {
                                vs.qpool_tvq_gu[gi] = Wgu.tvq;
                                quanta_pool_.patch_tvq(l, eid, 0, sbase, vs.qpool_tvq_gu[gi]);
                                wptr = &vs.qpool_tvq_gu[gi];
                            }
                            vs.tvq_gu_jobs.push_back(qc::TvqMoeJob{ wptr, vs.xqp_g.data() + g_off, nb_tok, vs.yp_gu.data() + g_off });
                        } else {
                            const qc::tarkh::HbcqMatrixView * wptr = &Wgu.hbcq;
                            if (qpool_active) {
                                vs.qpool_hbcq_gu[gi] = Wgu.hbcq;
                                quanta_pool_.patch_hbcq(l, eid, 0, sbase, vs.qpool_hbcq_gu[gi]);
                                wptr = &vs.qpool_hbcq_gu[gi];
                            }
                            vs.gu_jobs.push_back(qc::HbcqMoeJob{ wptr, vs.xqp_g.data() + g_off, nb_tok, vs.yp_gu.data() + g_off });
                        }
                    } else {
                        const auto & Wg = ly.f_exp_gate[static_cast<size_t>(eid)];
                        const auto & Wu = ly.f_exp_up[static_cast<size_t>(eid)];
                        const qc::tarkh::QuantInputA8 * bx_g = find_batch_a8(Wg);
                        const qc::tarkh::QuantInputA8 * bx_u = find_batch_a8(Wu);
                        for (int i = 0; i < nb_tok; ++i) {
                            const int slot = off + i;
                            const int bt = ba_.bkt_tok[static_cast<size_t>(slot)];
                            vs.xqp_g[g_off + static_cast<size_t>(i)] = &bx_g[bt];
                            vs.xqp_u[g_off + static_cast<size_t>(i)] = &bx_u[bt];
                            vs.yp_gu[g_off + static_cast<size_t>(i)] = vs.gu_buf.data() + (g_off + static_cast<size_t>(i)) * static_cast<size_t>(2 * MI);
                            vs.yp_u[g_off + static_cast<size_t>(i)]  = vs.yp_gu[g_off + static_cast<size_t>(i)] + MI;
                            vs.yp_dn[g_off + static_cast<size_t>(i)] = ba_.moe_out.data() + static_cast<size_t>(slot) * static_cast<size_t>(H);
                        }
                        if (use_tvq_moe) {
                            const qc::tarkh::TarkhVqMatrixView * wg_ptr = &Wg.tvq;
                            const qc::tarkh::TarkhVqMatrixView * wu_ptr = &Wu.tvq;
                            if (qpool_active) {
                                vs.qpool_tvq_gu[2u * gi] = Wg.tvq;
                                vs.qpool_tvq_gu[2u * gi + 1u] = Wu.tvq;
                                quanta_pool_.patch_tvq(l, eid, 0, sbase, vs.qpool_tvq_gu[2u * gi]);
                                quanta_pool_.patch_tvq(l, eid, 1, sbase, vs.qpool_tvq_gu[2u * gi + 1u]);
                                wg_ptr = &vs.qpool_tvq_gu[2u * gi];
                                wu_ptr = &vs.qpool_tvq_gu[2u * gi + 1u];
                            }
                            vs.tvq_gu_jobs.push_back(qc::TvqMoeJob{ wg_ptr, vs.xqp_g.data() + g_off, nb_tok, vs.yp_gu.data() + g_off });
                            vs.tvq_gu_jobs.push_back(qc::TvqMoeJob{ wu_ptr, vs.xqp_u.data() + g_off, nb_tok, vs.yp_u.data() + g_off });
                        } else {
                            const qc::tarkh::HbcqMatrixView * wg_ptr = &Wg.hbcq;
                            const qc::tarkh::HbcqMatrixView * wu_ptr = &Wu.hbcq;
                            if (qpool_active) {
                                vs.qpool_hbcq_gu[2u * gi] = Wg.hbcq;
                                vs.qpool_hbcq_gu[2u * gi + 1u] = Wu.hbcq;
                                quanta_pool_.patch_hbcq(l, eid, 0, sbase, vs.qpool_hbcq_gu[2u * gi]);
                                quanta_pool_.patch_hbcq(l, eid, 1, sbase, vs.qpool_hbcq_gu[2u * gi + 1u]);
                                wg_ptr = &vs.qpool_hbcq_gu[2u * gi];
                                wu_ptr = &vs.qpool_hbcq_gu[2u * gi + 1u];
                            }
                            vs.gu_jobs.push_back(qc::HbcqMoeJob{ wg_ptr, vs.xqp_g.data() + g_off, nb_tok, vs.yp_gu.data() + g_off });
                            vs.gu_jobs.push_back(qc::HbcqMoeJob{ wu_ptr, vs.xqp_u.data() + g_off, nb_tok, vs.yp_u.data() + g_off });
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

                // Parallel SiLU*mul + compact A8 quantize for GPU experts (need_2d=false: GPU reads contiguous xq.q!)
                auto act_quant_gpu = [&](int g0, int g1) {
                    for (int gi = g0; gi < g1; ++gi) {
                        const int eid = vs.gpu_eids[static_cast<size_t>(gi)];
                        const int off = ba_.exp_offsets[static_cast<size_t>(eid)];
                        const int nb_tok = ba_.exp_offsets[static_cast<size_t>(eid + 1)] - off;
                        const size_t g_off = static_cast<size_t>(vs.gpu_tok_off[static_cast<size_t>(gi)]);
                        const auto & Wdn = ly.f_exp_down[static_cast<size_t>(eid)];
                        for (int i = 0; i < nb_tok; ++i) {
                            const size_t idx = g_off + static_cast<size_t>(i);
                            const float * gate = vs.gu_buf.data() + idx * static_cast<size_t>(2 * MI);
                            float * mp = vs.mid_buf.data() + idx * static_cast<size_t>(MI);
                            silu_mul_vec(mp, gate, gate + MI, MI);
                            qc::tarkh::quantize_a8_tvq(mp, Wdn.K, Wdn.rot_in, Wdn.sign_in_bits,
                                                      Wdn.perm_in_ptr, Wdn.perm_in_is_u16, /*need_2d=*/false,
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
                    const int eid = vs.gpu_eids[gi];
                    const int off = ba_.exp_offsets[static_cast<size_t>(eid)];
                    const int nb_tok = ba_.exp_offsets[static_cast<size_t>(eid + 1)] - off;
                    const size_t g_off = static_cast<size_t>(vs.gpu_tok_off[gi]);
                    const auto & Wdn = ly.f_exp_down[static_cast<size_t>(eid)];
                    const uint8_t * sbase = qpool_active
                        ? qpool_plan_.items[static_cast<size_t>(qpool_plan_.eid_to_plan[static_cast<size_t>(eid)])].ptr
                        : nullptr;
                    const int dn_mat_idx = fused_gu ? 1 : 2;
                    if (use_tvq_moe) {
                        const qc::tarkh::TarkhVqMatrixView * wptr = &Wdn.tvq;
                        if (qpool_active) {
                            vs.qpool_tvq_dn[gi] = Wdn.tvq;
                            quanta_pool_.patch_tvq(l, eid, dn_mat_idx, sbase, vs.qpool_tvq_dn[gi]);
                            wptr = &vs.qpool_tvq_dn[gi];
                        }
                        vs.tvq_dn_jobs.push_back(qc::TvqMoeJob{ wptr, vs.xqp_dn.data() + g_off, nb_tok, vs.yp_dn.data() + g_off });
                    } else {
                        const qc::tarkh::HbcqMatrixView * wptr = &Wdn.hbcq;
                        if (qpool_active) {
                            vs.qpool_hbcq_dn[gi] = Wdn.hbcq;
                            quanta_pool_.patch_hbcq(l, eid, dn_mat_idx, sbase, vs.qpool_hbcq_dn[gi]);
                            wptr = &vs.qpool_hbcq_dn[gi];
                        }
                        vs.dn_jobs.push_back(qc::HbcqMoeJob{ wptr, vs.xqp_dn.data() + g_off, nb_tok, vs.yp_dn.data() + g_off });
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
                // so UFS reads overlap concurrently with Shared Expert + HOT RAM-resident experts!
                qpool_exec_order_.clear();
                qpool_exec_order_.reserve(static_cast<size_t>(n_act + (fuse_shexp ? 1 : 0)));
                for (int eid : ba_.active_exps) {
                    const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(eid)];
                    if (pidx >= 0 && qpool_plan_.items[static_cast<size_t>(pidx)].needs_pread) {
                        qpool_exec_order_.push_back(eid);
                    }
                }
                if (fuse_shexp) qpool_exec_order_.push_back(-1);
                for (int eid : ba_.active_exps) {
                    const int pidx = qpool_plan_.eid_to_plan[static_cast<size_t>(eid)];
                    if (pidx < 0 || !qpool_plan_.items[static_cast<size_t>(pidx)].needs_pread) {
                        qpool_exec_order_.push_back(eid);
                    }
                }
                const int n_ord = static_cast<int>(qpool_exec_order_.size());
                pool_->parallel_dynamic(n_ord, [&](int a0, int a1) {
                    for (int ai = a0; ai < a1; ++ai) {
                        const int eid = qpool_exec_order_[static_cast<size_t>(ai)];
                        if (eid < 0) exec_shexp();
                        else         exec_expert(eid, nullptr);
                    }
                });
            } else if (fuse_shexp) {
                // Item 0 = shared expert (runs on 1 core while other 3 cores run heaviest routed experts!)
                pool_->parallel_dynamic(n_act + 1, [&](int a0, int a1) {
                    for (int ai = a0; ai < a1; ++ai) {
                        if (ai == 0) exec_shexp();
                        else exec_expert(ba_.active_exps[static_cast<size_t>(ai - 1)], nullptr);
                    }
                });
            } else if (pool_ && pool_->n_threads() > 1 && n_act >= pool_->n_threads()) {
                pool_->parallel_dynamic(n_act, [&](int a0, int a1) {
                    for (int ai = a0; ai < a1; ++ai) exec_expert(ba_.active_exps[static_cast<size_t>(ai)], nullptr);
                });
            } else {
                for (int ai = 0; ai < n_act; ++ai) exec_expert(ba_.active_exps[static_cast<size_t>(ai)], pool_);
            }
        }
        if (const int err = qpool_io_err.load(std::memory_order_relaxed); err != 0) {
            throw std::runtime_error("QuantaExpertPool: ::pread() failed in Qwen4 batch MoE (errno=" +
                                     std::to_string(err) + ")");
        }

        if (qpool_active) {
            quanta_pool_.commit_promotions(qpool_plan_);
            if (!qpool_is_prefill && l == quanta_pool_.last_moe_layer()) {
                quanta_pool_.on_decode_step_done();
            }
        }

        // v2.0.5 Zero-Thrash Speculative Verify (B=2..16): keep Top hot Zipf experts pinned in OS page cache
        // (skipped when Quanta Pool owns routed experts!).
        if (!qpool_active && tarkh_mode_ && tarkh_zipf_pin_active_ && (spec_recording_ || spec_tree_mode_) && B >= 2 && B <= 16) {
            const uint8_t * fbase = tarkh_file_.file_bytes();
            const size_t fsize = tarkh_file_.file_size();
            if (fbase && fsize > 0u) {
                if (decode_mem_check_layer_ < 0) decode_mem_check_layer_ = l;
                if (l == decode_mem_check_layer_ && ((decode_mem_check_steps_++ & 3) == 0)) {
                    cached_decode_mem_avail_mib_ = read_linux_mem_avail_mib();
                    cached_decode_mem_free_mib_ = read_linux_mem_free_mib();
                }
                if (static_cast<int>(decode_layer_steps_.size()) < cfg_.n_layer) {
                    decode_layer_steps_.assign(static_cast<size_t>(cfg_.n_layer), 0);
                }
                if (static_cast<int>(decode_exp_hits_.size()) < cfg_.n_layer) {
                    decode_exp_hits_.resize(static_cast<size_t>(cfg_.n_layer));
                }
                auto & l_hits = decode_exp_hits_[static_cast<size_t>(l)];
                if (static_cast<int>(l_hits.size()) < E) {
                    l_hits.assign(static_cast<size_t>(E), static_cast<uint16_t>(0));
                }
                const int cur_dec_step = ++decode_layer_steps_[static_cast<size_t>(l)];
                const int64_t dec_tot_mib = read_linux_mem_total_mib_cached();
                const int64_t dec_rss_mib = (l == decode_mem_check_layer_ && (((decode_mem_check_steps_ & 3) == 1) || cur_dec_step == 1))
                    ? read_linux_self_rss_mib() : -1;
                static thread_local int64_t s_last_dec_rss_mib = -1;
                if (dec_rss_mib > 0) s_last_dec_rss_mib = dec_rss_mib;
                const int64_t dec_tot_cap = (dec_tot_mib > 0) ? (dec_tot_mib * 67 / 100) : -1;
                const int64_t dec_rss_cap = (mem_avail_at_load_mib_ > 1200)
                    ? ((dec_tot_cap > 0) ? std::min<int64_t>(mem_avail_at_load_mib_ - 350, dec_tot_cap) : (mem_avail_at_load_mib_ - 350))
                    : dec_tot_cap;
                const bool low_ram_evict =
                    (dec_rss_cap > 0 && s_last_dec_rss_mib > 0 && s_last_dec_rss_mib >= dec_rss_cap) ||
                    (cached_decode_mem_avail_mib_ > 0 && cached_decode_mem_avail_mib_ < 1600);
                const uintptr_t fb_addr = reinterpret_cast<uintptr_t>(fbase);
                const uintptr_t fe_addr = fb_addr + fsize;
                const size_t ps = tarkh_page_size_;
                const int ffd = tarkh_file_.fd();
                (void)ffd;
                auto drop_cold_spec_lin = [&](const qwen4_tarkh_detail::TarkhLinear & W, uint16_t exp_hits) {
                    bool is_cold = false;
                    if (W.kind == qc::tarkh::StorageKind::TarkhBCQ) {
                        is_cold = (W.hbcq.is_mixed() || W.hbcq.uniform_k() == 1);
                    } else if (W.kind == qc::tarkh::StorageKind::TarkhVQ) {
                        // NEVER evict Top-64 Zipf hot STVQ2_4D experts!
                        if (W.tvq.code != qc::tarkh::TvqCode::STVQ2_4D) {
                            is_cold = (cur_dec_step > 6 && exp_hits <= 2u);
                        }
                    }
                    if (!is_cold) return;
                    const uint8_t * ptr = nullptr;
                    size_t len = 0u;
                    if (W.kind == qc::tarkh::StorageKind::TarkhVQ && W.tvq.packed && W.tvq.N > 0 && W.tvq.K > 0) {
                        ptr = W.tvq.packed;
                        len = static_cast<size_t>(W.tvq.N / 4) * qc::tarkh::tvq_strip_bytes(W.tvq.code, W.tvq.K);
                    } else if (W.kind == qc::tarkh::StorageKind::TarkhBCQ && W.hbcq.data && W.hbcq.data_nbytes > 0) {
                        ptr = W.hbcq.data;
                        len = W.hbcq.total_bytes();
                    }
                    if (!ptr || len < 2u * ps) return;
                    const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
                    const uintptr_t p1 = p0 + len;
                    if (p0 < fb_addr || p1 > fe_addr) return;
                    const uintptr_t a0 = (p0 + ps - 1u) & ~(ps - 1u);
                    const uintptr_t a1 = p1 & ~(ps - 1u);
                    if (a1 > a0) {
                        const size_t clen = a1 - a0;
                        ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                        if (ffd >= 0) {
                            ::posix_fadvise(ffd, static_cast<off_t>(a0 - fb_addr), static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                        }
#endif
                    }
                };
                for (int eid : ba_.active_exps) {
                    const uint32_t add_c = static_cast<uint32_t>(std::max(1, ba_.exp_counts[static_cast<size_t>(eid)]));
                    const uint32_t nh = std::min<uint32_t>(65535u, static_cast<uint32_t>(l_hits[static_cast<size_t>(eid)]) + add_c);
                    l_hits[static_cast<size_t>(eid)] = static_cast<uint16_t>(nh);
                    if (low_ram_evict) {
                        const uint16_t eh = l_hits[static_cast<size_t>(eid)];
                        if (fused_gu) {
                            drop_cold_spec_lin(ly.f_exp_gate_up[static_cast<size_t>(eid)], eh);
                        } else {
                            drop_cold_spec_lin(ly.f_exp_gate[static_cast<size_t>(eid)], eh);
                            drop_cold_spec_lin(ly.f_exp_up[static_cast<size_t>(eid)], eh);
                        }
                        drop_cold_spec_lin(ly.f_exp_down[static_cast<size_t>(eid)], eh);
                    }
                }
            }
        }

        // P1 / v2.0.5 Hot-Expert RAM Protection: release strictly interior 4K pages of cold tail routed experts
        // (bottom 50% by hit count, NEVER dropping hot Top-K experts, Attention, DeltaNet, Shared Expert, or LM Head!)
        // ONLY when explicitly forced (--prefill-drop-cold / TARKH_PREFILL_DROP_COLD=1) OR live MemFree/MemAvailable tightens
        // (MemFree < 768 MiB or MemAvail < 1800 MiB) so short/medium prompts keep touched experts warm!
        if (!qpool_active && tarkh_mode_ && !spec_recording_ && !spec_tree_mode_ && B >= 32 &&
            (prefill_drop_cold_explicit_ || prefill_drop_cold_auto_allow_)) {
            if (!prefill_drop_cold_explicit_ && ((l & 7) == 0 || is_last_prefill_chunk)) {
                const int64_t avail_live = read_linux_mem_avail_mib();
                if (avail_live > 0) prefill_mem_avail_mib_ = avail_live;
                const int64_t free_live = read_linux_mem_free_mib();
                if (free_live > 0) prefill_mem_free_mib_ = free_live;
            }
            const int64_t pf_tot_mib = read_linux_mem_total_mib_cached();
            const int64_t pf_rss_mib = (!prefill_drop_cold_explicit_ && ((l & 7) == 0 || is_last_prefill_chunk))
                ? read_linux_self_rss_mib() : -1;
            static thread_local int64_t s_last_pf_rss_mib = -1;
            if (pf_rss_mib > 0) s_last_pf_rss_mib = pf_rss_mib;
            const int64_t pf_tot_cap = (pf_tot_mib > 0) ? (pf_tot_mib * 67 / 100) : -1;
            const int64_t pf_rss_cap = (mem_avail_at_load_mib_ > 1200)
                ? ((pf_tot_cap > 0) ? std::min<int64_t>(mem_avail_at_load_mib_ - 350, pf_tot_cap) : (mem_avail_at_load_mib_ - 350))
                : pf_tot_cap;
            const bool should_drop_now = prefill_drop_cold_explicit_
                ? (is_last_prefill_chunk || prefill_drop_cold_mid_)
                : ((pf_rss_cap > 0 && s_last_pf_rss_mib > 0 && s_last_pf_rss_mib >= pf_rss_cap) ||
                   (prefill_mem_avail_mib_ > 0 &&
                    ((prefill_mem_avail_mib_ < 1600) ||
                     (is_last_prefill_chunk && B >= 256 && prefill_mem_avail_mib_ < 2000))));
            if (should_drop_now) {
                const uint8_t * fbase = tarkh_file_.file_bytes();
                const size_t fsize = tarkh_file_.file_size();
                const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
                const int ffd = tarkh_file_.fd();
                (void)ffd;
                if (fbase && fsize > 0 && n_act > K) {
                    const uintptr_t fb_addr = reinterpret_cast<uintptr_t>(fbase);
                    const uintptr_t fe_addr = fb_addr + fsize;
                    auto drop_lin = [&](const qwen4_tarkh_detail::TarkhLinear & W) {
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
                    // ba_.active_exps is already sorted by descending hit count (hottest first, coldest last).
                    // Protect Top-64 Zipf hot STVQ2_4D experts AND multi-hit prompt experts; only drop cold tail!
                    const bool ram_critical = (prefill_mem_avail_mib_ > 0 && prefill_mem_avail_mib_ < 1400);
                    const int n_keep = ram_critical ? std::max(K, (n_act + 1) / 2)
                                                    : std::max(K * 2, (n_act * 3) / 4);
                    for (int idx = n_keep; idx < n_act; ++idx) {
                        const int eid = ba_.active_exps[static_cast<size_t>(idx)];
                        if (!ram_critical && ba_.exp_counts[static_cast<size_t>(eid)] > 1) continue;
                        const auto & w_chk = fused_gu ? ly.f_exp_gate_up[static_cast<size_t>(eid)]
                                                      : ly.f_exp_gate[static_cast<size_t>(eid)];
                        if (!ram_critical && w_chk.kind == qc::tarkh::StorageKind::TarkhVQ &&
                            w_chk.tvq.code == qc::tarkh::TvqCode::STVQ2_4D) continue;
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

        // Accumulate in exact top-K order per token -> 0.0f bit-exact parity with run_moe_step_tarkh!
        std::memset(out_b, 0, static_cast<size_t>(B) * H * sizeof(float));
        for (int t = 0; t < B; ++t) {
            float * dst = out_b + static_cast<size_t>(t) * H;
            const int ka = ba_.top_k_act[static_cast<size_t>(t)];
            for (int k = 0; k < ka; ++k) {
                const int slot = ba_.tok_slot[static_cast<size_t>(t) * K + k];
                const float w = ba_.bkt_w[static_cast<size_t>(slot)];
                const float * src = ba_.moe_out.data() + static_cast<size_t>(slot) * H;
                fma_add_scaled_vec(dst, src, w, H);
            }
        }
        auto tm2 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_moe_routed_ms += std::chrono::duration<double, std::milli>(tm2 - tm1).count();

        if (ly.f_has_shexp) {
            float * so_b = ba_.so_b.data();
            if (!fuse_shexp && !shexp_done_early) {
                exec_shexp(pool_);
            }
            for (int t = 0; t < B; ++t) {
                float sh_g = 1.0f;
                if (ly.f_sh_gate_inp.valid()) {
                    float d = 0.0f;
                    ly.f_sh_gate_inp.matvec_f32(cur_b + static_cast<size_t>(t) * H, &d, nullptr);
                    sh_g = sigmoid_f(d);
                }
                const float * so = so_b + static_cast<size_t>(t) * H;
                float * dst = out_b + static_cast<size_t>(t) * H;
                fma_add_scaled_vec(dst, so, sh_g, H);
            }
        }
        if (pdet) prof_.b_moe_shexp_ms += std::chrono::duration<double, std::milli>(PClk::now() - tm2).count();
    }

    void compute_lm_head_tarkh(const float * hidden, float * logits_out) {
        float * ys[1] = { logits_out };
        compute_lm_head_batch_tarkh(1, hidden, ys, nullptr);
    }

    void compute_lm_head_batch_tarkh(int B, const float * H_in, float * const * y_ptrs,
                                    const int32_t * tree_tokens = nullptr) {
        const int H = cfg_.n_embd;
        const int V = cfg_.n_vocab;
        const int N_head = tarkh_lm_head_.N;
        if (B <= 0 || V <= 0) return;

        float * const * dst_ptrs = y_ptrs;
        const bool need_tmp = (N_head != V);
        if (need_tmp) {
            const size_t need = static_cast<size_t>(B) * static_cast<size_t>(N_head);
            if (tarkh_logits_tmp_.size() < need) tarkh_logits_tmp_.resize(need);
            if (static_cast<int>(tarkh_ys_tmp_.size()) < B) tarkh_ys_tmp_.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                tarkh_ys_tmp_[static_cast<size_t>(t)] = tarkh_logits_tmp_.data() + static_cast<size_t>(t) * N_head;
            }
            dst_ptrs = tarkh_ys_tmp_.data();
        }

        if (opts_.hot_head_tau > 0.0f && tarkh_hot_head_.valid()) {
            if (static_cast<int>(tarkh_xs_tmp_.size()) < B) tarkh_xs_tmp_.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) tarkh_xs_tmp_[static_cast<size_t>(t)] = H_in + static_cast<size_t>(t) * H;
            const int sp_lo = (V > 248040) ? 248032 : std::max(0, V - 64);
            const int sp_hi = (V > 248040) ? std::min(V, 248080) : V;
            const int * tp = (spec_tree_mode_ && static_cast<int>(tree_parent_.size()) == B) ? tree_parent_.data() : nullptr;
            qc::tarkh::hot_head_indexed_cascade_batch(
                tarkh_lm_head_, tarkh_hot_head_, tarkh_xs_tmp_.data(), B, dst_ptrs, V,
                opts_.hot_head_tau, sp_lo, sp_hi, pool_, &tarkh_hot_hits_, &tarkh_cold_fallbacks_,
                exact_spec_greedy_ ? tree_tokens : nullptr, tp);
            if (need_tmp) {
                for (int t = 0; t < B; ++t) std::memcpy(y_ptrs[t], dst_ptrs[t], static_cast<size_t>(V) * sizeof(float));
            }
            return;
        }

        const bool use_cascade = (opts_.hot_head_tau > 0.0f && V > 65536 && tarkh_lm_head_.supports_row_range());
        if (!use_cascade) {
            if (static_cast<int>(tarkh_xs_tmp_.size()) < B) tarkh_xs_tmp_.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) tarkh_xs_tmp_[static_cast<size_t>(t)] = H_in + static_cast<size_t>(t) * H;
            const int sp_lo = (V > 248040) ? 248032 : std::max(0, V - 64);
            const int sp_hi = (V > 248040) ? std::min(N_head, 248080) : V;
            const int * tp = (spec_tree_mode_ && static_cast<int>(tree_parent_.size()) == B) ? tree_parent_.data() : nullptr;
            qc::tarkh::exact_lm_head_batch(
                tarkh_lm_head_, &tarkh_exact_head_idx_, tarkh_xs_tmp_.data(), B, dst_ptrs, V,
                sp_lo, sp_hi, pool_, exact_spec_greedy_, tree_tokens, tp,
                exact_probe_ids_.empty() ? nullptr : exact_probe_ids_.data(),
                static_cast<int>(exact_probe_ids_.size()), 0.0f,
                &tarkh_exact_pruned_tokens_, &tarkh_exact_skipped_strips_);
            if (need_tmp) {
                for (int t = 0; t < B; ++t) std::memcpy(y_ptrs[t], dst_ptrs[t], static_cast<size_t>(V) * sizeof(float));
            }
            return;
        }

        // 3-Stage Multilingual-Safe Hot-Head Cascade (16K -> 64K -> Full 248K) + Lazy Speculative Chain Walk!
        // Quantizes all B inputs ONCE (reused across stages); any uncertain or non-Latin/CJK/Arabic/Cyrillic token
        // seamlessly escalates to 64K -> full 248K with zero quality regression.
        std::vector<qc::tarkh::QuantInputA8> xqs(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            tarkh_lm_head_.quantize_a8_input(H_in + static_cast<size_t>(t) * H, xqs[static_cast<size_t>(t)]);
        }

        const int hot1_n = 16384;
        const int hot_n  = 65536;
        // 16-row aligned special-token band covering Qwen4 <|im_end|> / control tokens [248040..248076)
        const int sp_lo = (V > 248040) ? 248032 : V;
        const int sp_hi = (V > 248040) ? std::min(N_head, 248080) : V;

        // Stage 1: [0, 16384) + special band [sp_lo, sp_hi) (~33 MB plain8 / ~16.8 MB t4 -> 1.5-2.9 ms on Pi 5!)
        tarkh_lm_head_.matmul_batch_q8_range(xqs.data(), B, dst_ptrs, 0, hot1_n, pool_);
        if (sp_hi > sp_lo) {
            tarkh_lm_head_.matmul_batch_q8_range(xqs.data(), B, dst_ptrs, sp_lo, sp_hi, pool_);
        }

        float m1_arr[64];
        int32_t top1_arr[64];
        uint8_t ok_arr[64];
        uint8_t reachable[64];
        const int B_cap = std::min(B, 64);

        auto check_stage = [&](int lim_n, int t_idx) -> bool {
            const float * d = dst_ptrs[t_idx];
            float m1 = -1e30f, m2 = -1e30f;
            int32_t best_id = 0;
            for (int i = 0; i < lim_n; ++i) {
                const float v = d[i];
                if (v > m1) { m2 = m1; m1 = v; best_id = i; } else if (v > m2) m2 = v;
            }
            const int sp_end_v = std::min(V, sp_hi);
            for (int i = sp_lo; i < sp_end_v; ++i) {
                const float v = d[i];
                if (v > m1) { m2 = m1; m1 = v; best_id = i; } else if (v > m2) m2 = v;
            }
            bool ok = false;
            if (opts_.hot_head_tau >= 1.0f) {
                ok = ((m1 - m2) >= opts_.hot_head_tau);
            } else {
                float se = 0.0f;
                for (int i = 0; i < lim_n; ++i) se += fast_exp_neg(d[i] - m1);
                for (int i = sp_lo; i < sp_end_v; ++i) se += fast_exp_neg(d[i] - m1);
                ok = ((1.0f / se) >= opts_.hot_head_tau);
            }
            if (t_idx < 64) { m1_arr[t_idx] = m1; top1_arr[t_idx] = best_id; }
            return ok;
        };

        auto compute_reachable = [&](int lim_n) {
            if (tree_tokens && B >= 2 && B <= 64) {
                for (int t = 0; t < B; ++t) reachable[t] = 0;
                reachable[0] = 1;
                if (spec_tree_mode_ && static_cast<int>(tree_parent_.size()) == B) {
                    for (int t = 0; t < B; ++t) {
                        if (!reachable[t]) continue;
                        const float * d = dst_ptrs[t];
                        const float m1 = m1_arr[t];
                        const int32_t top1 = top1_arr[t];
                        const bool ok = (ok_arr[t] != 0);
                        for (int c = t + 1; c < B; ++c) {
                            if (tree_parent_[c] != t) continue;
                            const int32_t ctok = tree_tokens[c];
                            const bool in_hot = (ctok >= 0 && ctok < lim_n) || (ctok >= sp_lo && ctok < sp_hi);
                            if (ok) { if (ctok == top1 || (in_hot && d[ctok] >= m1 - 4.0f)) reachable[c] = 1; }
                            else    { if (!in_hot || d[ctok] >= m1 - 4.0f) reachable[c] = 1; }
                        }
                    }
                } else if (!spec_tree_mode_) {
                    for (int t = 0; t + 1 < B; ++t) {
                        if (!reachable[t]) break;
                        const float * d = dst_ptrs[t];
                        const float m1 = m1_arr[t];
                        const int32_t top1 = top1_arr[t];
                        const bool ok = (ok_arr[t] != 0);
                        const int32_t ctok = tree_tokens[t + 1];
                        const bool in_hot = (ctok >= 0 && ctok < lim_n) || (ctok >= sp_lo && ctok < sp_hi);
                        if (ok) { if (ctok == top1 || (in_hot && d[ctok] >= m1 - 4.0f)) reachable[t + 1] = 1; }
                        else    { if (!in_hot || d[ctok] >= m1 - 4.0f) reachable[t + 1] = 1; }
                    }
                } else {
                    for (int t = 0; t < B; ++t) reachable[t] = 1;
                }
            } else {
                for (int t = 0; t < B_cap; ++t) reachable[t] = 1;
            }
        };

        for (int t = 0; t < B; ++t) {
            const bool ok = check_stage(hot1_n, t);
            if (t < 64) ok_arr[t] = ok ? 1 : 0;
            if (ok) {
                float * d = dst_ptrs[t];
                for (int i = hot1_n; i < hot_n; ++i) d[i] = -1e30f;
            }
        }
        compute_reachable(hot1_n);

        // Stage 2: [16384, 65536) only for reachable uncertain tokens
        std::vector<qc::tarkh::QuantInputA8> uc_xqs;
        std::vector<float *> uc_ys;
        std::vector<int> uc_idx;
        for (int t = 0; t < B; ++t) {
            const bool is_ok = (t < 64) ? (ok_arr[t] != 0) : false;
            const bool is_reach = (t < 64) ? (reachable[t] != 0) : true;
            if (!is_ok) {
                if (!is_reach) {
                    float * d = dst_ptrs[t];
                    for (int i = hot1_n; i < hot_n; ++i) d[i] = -1e30f;
                } else {
                    uc_idx.push_back(t);
                    uc_xqs.push_back(xqs[static_cast<size_t>(t)]);
                    uc_ys.push_back(dst_ptrs[t]);
                }
            }
        }
        if (!uc_idx.empty()) {
            tarkh_lm_head_.matmul_batch_q8_range(uc_xqs.data(), static_cast<int>(uc_idx.size()), uc_ys.data(),
                                                hot1_n, hot_n, pool_);
            for (int t : uc_idx) {
                const bool ok2 = check_stage(hot_n, t);
                if (t < 64) ok_arr[t] = ok2 ? 1 : 0;
            }
        }

        // Stage 3: Full cold tail [65536, sp_lo) + [sp_hi, N_head) only for still-uncertain reachable tokens
        compute_reachable(hot_n);
        uc_xqs.clear();
        uc_ys.clear();
        for (int t = 0; t < B; ++t) {
            const bool is_ok = (t < 64) ? (ok_arr[t] != 0) : false;
            const bool is_reach = (t < 64) ? (reachable[t] != 0) : true;
            if (is_ok || !is_reach) {
                float * d = dst_ptrs[t];
                for (int i = hot_n; i < sp_lo; ++i) d[i] = -1e30f;
                for (int i = sp_hi; i < V; ++i) d[i] = -1e30f;
            } else {
                uc_xqs.push_back(xqs[static_cast<size_t>(t)]);
                uc_ys.push_back(dst_ptrs[t]);
            }
        }
        if (!uc_ys.empty()) {
            if (sp_lo > hot_n) {
                tarkh_lm_head_.matmul_batch_q8_range(uc_xqs.data(), static_cast<int>(uc_ys.size()), uc_ys.data(),
                                                    hot_n, sp_lo, pool_);
            }
            if (N_head > sp_hi) {
                tarkh_lm_head_.matmul_batch_q8_range(uc_xqs.data(), static_cast<int>(uc_ys.size()), uc_ys.data(),
                                                    sp_hi, N_head, pool_);
            }
        }
        if (need_tmp) {
            for (int t = 0; t < B; ++t) std::memcpy(y_ptrs[t], dst_ptrs[t], static_cast<size_t>(V) * sizeof(float));
        }
    }
};

} // namespace qc
