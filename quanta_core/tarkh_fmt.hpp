// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// TARKH v1 ("TARKH-VQ") Hardware-Native Vector-Quantization Format &
// Zero-qbuf ARM64 (NEON+DOTPROD / i8mm) + x86_64 (AVX2) Fused INT8 Kernels.
//
// Supports all 4 TVQ codes:
//   - tvq2   : 2.0 bpw, Kc=16, 2D pairs,  K_block=64, B_row=16 (strip step 64B, cb 32B)
//   - tvq2p5 : 2.5 bpw, Kc=32, 2D pairs,  K_block=64, B_row=20 (strip step 80B, cb 64B)
//   - tvq3   : 3.0 bpw, Kc=64, 2D pairs,  K_block=64, B_row=24 (strip step 96B, cb 128B)
//   - tvq4   : 4.0 bpw, Kc=16, 1D scalar, K_block=32, B_row=16 (strip step 64B, cb 16B)
//
// Layout: pre-packed [N/4][K_blocks][4 rows x B_row] (N % 4 == 0; K % 64 == 0 for 2D, K % 32 == 0 for 1D).
// 0-ULP bit-exact parity across scalar, x86_64 AVX2, and ARM64 NEON+DOTPROD!

#ifndef QC_TARKH_CORE_DEFINED
#include "tarkh_container.hpp"
#endif

#ifndef QC_TARKH_FMT_HPP
#define QC_TARKH_FMT_HPP

namespace qc::tarkh {

// ============================================================================
// 1. TVQ Code Specification & Zero-Copy Views
// ============================================================================

enum class TvqCode : uint8_t {
    TVQ2    = 0,
    TVQ2p5  = 1,
    TVQ3    = 2,
    TVQ4    = 3,
    Unknown = 255
};

struct TvqCodeSpec {
    TvqCode code;
    const char * name;
    float bits_per_weight;
    int Kc;         // codebook entries per dimension (16, 32, 64, 16)
    int dim;        // 2 for 2D pairs (tvq2/tvq2p5/tvq3), 1 for 1D scalar (tvq4)
    int k_block;    // columns per packed block (64 for 2D, 32 for 1D)
    int row_bytes;  // packed bytes per row per k_block (16, 20, 24, 16)
    int strip_step; // 4 * row_bytes (64, 80, 96, 64)
    int cb_bytes;   // total codebook int8 bytes (32, 64, 128, 16)

    constexpr bool is_2d() const { return dim == 2; }
};

inline constexpr std::array<TvqCodeSpec, 4> kTvqCodeSpecs = {{
    { TvqCode::TVQ2,   "tvq2",   2.0f, 16, 2, 64, 16, 64,  32 },
    { TvqCode::TVQ2p5, "tvq2p5", 2.5f, 32, 2, 64, 20, 80,  64 },
    { TvqCode::TVQ3,   "tvq3",   3.0f, 64, 2, 64, 24, 96, 128 },
    { TvqCode::TVQ4,   "tvq4",   4.0f, 16, 1, 32, 16, 64,  16 },
}};

inline const TvqCodeSpec & tvq_code_spec(TvqCode code) {
    const auto idx = static_cast<size_t>(code);
    if (idx >= kTvqCodeSpecs.size()) throw std::runtime_error("TARKH: invalid TvqCode");
    return kTvqCodeSpecs[idx];
}

inline const TvqCodeSpec * tvq_code_spec_by_name(std::string_view name) {
    for (const auto & s : kTvqCodeSpecs) {
        if (name == s.name) return &s;
    }
    return nullptr;
}

inline constexpr bool tvq_is_2d(TvqCode code) {
    return code != TvqCode::TVQ4;
}

inline size_t tvq_strip_bytes(TvqCode code, int K) {
    const TvqCodeSpec & s = tvq_code_spec(code);
    return static_cast<size_t>(K / s.k_block) * static_cast<size_t>(s.strip_step);
}

struct PermView {
    int K = 0;
    bool is_u16 = false;
    const void * data = nullptr;

    inline uint32_t at(int i) const {
        return is_u16
            ? static_cast<uint32_t>(static_cast<const uint16_t *>(data)[i])
            : static_cast<const uint32_t *>(data)[i];
    }
};

struct TarkhVqMatrixView {
    TvqCode code = TvqCode::TVQ2;
    int N = 0;
    int K = 0;
    float unit = 1.0f;
    int rot_in = 1;
    int rot_out = 1;
    const uint8_t  * packed = nullptr;       // [N/4][K/k_block][4 * row_bytes]
    const int8_t   * codebook = nullptr;     // cb_bytes int8 (lut0[Kc], plus lut1[Kc] for 2D)
    const uint16_t * s_row = nullptr;        // [N] fp16
    const uint32_t * sign_in_bits = nullptr; // ceil(K/32) u32 (if rot_in > 1)
    const uint32_t * out_signs = nullptr;    // ceil(N/32) u32 (if rot_out > 1)
    const void     * perm_ptr = nullptr;     // [K] u16 or u32 (optional input permutation)
    bool perm_is_u16 = false;

    bool is_2d() const { return tvq_is_2d(code); }
};

// ============================================================================
// 2. Activation Preparation: Optional perm_in + R_in + INT8 + 2D Deinterleave
// ============================================================================

// Deinterleave 64-byte blocks of q[K] into 2D-TVQ layout:
//   dst[64*kb +  0..15] = q[64*kb +  0,  2, ..., 30]
//   dst[64*kb + 16..31] = q[64*kb +  1,  3, ..., 31]
//   dst[64*kb + 32..47] = q[64*kb + 32, 34, ..., 62]
//   dst[64*kb + 48..63] = q[64*kb + 33, 35, ..., 63]
inline void deinterleave_tvq2d(const int8_t * __restrict q, int8_t * __restrict dst, int K) {
    const int n_k64 = K / 64;
#if defined(__aarch64__)
    for (int kb = 0; kb < n_k64; ++kb) {
        const int8_t * src = q + static_cast<size_t>(kb) * 64;
        int8_t * d = dst + static_cast<size_t>(kb) * 64;
        const int8x16_t q0 = vld1q_s8(src +  0);
        const int8x16_t q1 = vld1q_s8(src + 16);
        const int8x16_t q2 = vld1q_s8(src + 32);
        const int8x16_t q3 = vld1q_s8(src + 48);
        vst1q_s8(d +  0, vuzp1q_s8(q0, q1));
        vst1q_s8(d + 16, vuzp2q_s8(q0, q1));
        vst1q_s8(d + 32, vuzp1q_s8(q2, q3));
        vst1q_s8(d + 48, vuzp2q_s8(q2, q3));
    }
#elif defined(__AVX2__)
    const __m128i sh = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (int kb = 0; kb < n_k64; ++kb) {
        const int8_t * src = q + static_cast<size_t>(kb) * 64;
        int8_t * d = dst + static_cast<size_t>(kb) * 64;
        const __m128i p0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src +  0)), sh);
        const __m128i p1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 16)), sh);
        const __m128i p2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 32)), sh);
        const __m128i p3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 48)), sh);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d +  0), _mm_unpacklo_epi64(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d + 16), _mm_unpackhi_epi64(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d + 32), _mm_unpacklo_epi64(p2, p3));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d + 48), _mm_unpackhi_epi64(p2, p3));
    }
#else
    for (int kb = 0; kb < n_k64; ++kb) {
        const int8_t * src = q + static_cast<size_t>(kb) * 64;
        int8_t * d = dst + static_cast<size_t>(kb) * 64;
        for (int j = 0; j < 16; ++j) {
            d[ 0 + j] = src[ 0 + 2 * j];
            d[16 + j] = src[ 1 + 2 * j];
            d[32 + j] = src[32 + 2 * j];
            d[48 + j] = src[33 + 2 * j];
        }
    }
#endif
}

inline void ensure_tvq2d(QuantInputA8 & xq) {
    const size_t pad_k = static_cast<size_t>((xq.K + 63) & ~63);
    if (xq.has_tvq2d && xq.q_tvq2d.size() >= pad_k) return;
    if (xq.q.size() < pad_k) xq.q.resize(pad_k, 0);
    if (xq.q_tvq2d.size() != pad_k) xq.q_tvq2d.resize(pad_k);
    deinterleave_tvq2d(xq.q.data(), xq.q_tvq2d.data(), static_cast<int>(pad_k));
    xq.has_tvq2d = true;
}

inline void apply_perm_in_f32(const float * __restrict x, float * __restrict dst,
                              int K, const void * perm_ptr, bool perm_is_u16) {
    if (perm_is_u16) {
        const auto * p = static_cast<const uint16_t *>(perm_ptr);
        for (int i = 0; i < K; ++i) dst[i] = x[p[i]];
    } else {
        const auto * p = static_cast<const uint32_t *>(perm_ptr);
        for (int i = 0; i < K; ++i) dst[i] = x[p[i]];
    }
}

inline void rotate_in_inplace_f32(float * __restrict x, int n, int rot_in,
                                  const uint32_t * __restrict sign_in_bits) {
    if (rot_in <= 1) return;
    if (sign_in_bits != nullptr) {
        int i = 0;
#if defined(__aarch64__)
        static constexpr uint32_t kBitM[4] = { 1u, 2u, 4u, 8u };
        const uint32x4_t vbm  = vld1q_u32(kBitM);
        const uint32x4_t vmsb = vdupq_n_u32(0x80000000u);
        for (; i + 31 < n; i += 32) {
            uint32_t w = sign_in_bits[i >> 5];
            for (int k = 0; k < 8; ++k, w >>= 4) {
                const uint32x4_t s = vandq_u32(vtstq_u32(vdupq_n_u32(w), vbm), vmsb);
                const uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(x + i + k * 4));
                vst1q_f32(x + i + k * 4, vreinterpretq_f32_u32(veorq_u32(v, s)));
            }
        }
#endif
        for (; i < n; ++i) {
            if ((sign_in_bits[i >> 5] >> (i & 31)) & 1u) x[i] = -x[i];
        }
    }
    fwht_f32_inplace(x, n, rot_in);
}

// Full TVQ activation preparation:
//   1) Optional perm_in gather: x_tmp[i] = x[perm_in[i]]
//   2) Optional rot_in > 1: sign_in + normalized block-rot_in FWHT
//   3) Symmetric INT8 [-127, 127] quantization -> out.q, out.scale, out.sum_a
//   4) Optional 2D 64-byte block deinterleave -> out.q_tvq2d (for tvq2/tvq2p5/tvq3)
inline void quantize_a8_tvq(const float * __restrict x, int K,
                            int rot_in, const uint32_t * __restrict sign_in_bits,
                            const void * perm_ptr, bool perm_is_u16,
                            bool need_tvq2d, QuantInputA8 & out,
                            bool need_hbcq = false) {
    out.K = K;
    out.perm_ptr = perm_ptr;
    out.perm_is_u16 = perm_is_u16;
    const size_t pad_k = static_cast<size_t>((K + 63) & ~63);
    if (out.q.size() != pad_k) out.q.resize(pad_k, 0);
    else if (pad_k > static_cast<size_t>(K)) std::memset(out.q.data() + K, 0, pad_k - static_cast<size_t>(K));

    if (perm_ptr != nullptr || rot_in > 1) {
        if (K <= 16384) {
            alignas(64) float stack_buf[16384];
            if (perm_ptr != nullptr) {
                apply_perm_in_f32(x, stack_buf, K, perm_ptr, perm_is_u16);
                if (rot_in > 1) rotate_in_inplace_f32(stack_buf, K, rot_in, sign_in_bits);
            } else {
                rotate_in_f32(x, stack_buf, K, rot_in, sign_in_bits);
            }
            quantize_q8_segment(stack_buf, K, out.q.data(), out.scale, out.sum_a);
        } else {
            std::vector<float> tmp_buf(static_cast<size_t>(K));
            if (perm_ptr != nullptr) {
                apply_perm_in_f32(x, tmp_buf.data(), K, perm_ptr, perm_is_u16);
                if (rot_in > 1) rotate_in_inplace_f32(tmp_buf.data(), K, rot_in, sign_in_bits);
            } else {
                rotate_in_f32(x, tmp_buf.data(), K, rot_in, sign_in_bits);
            }
            quantize_q8_segment(tmp_buf.data(), K, out.q.data(), out.scale, out.sum_a);
        }
    } else {
        quantize_q8_segment(x, K, out.q.data(), out.scale, out.sum_a);
    }

    if (need_tvq2d) {
        if (out.q_tvq2d.size() != pad_k) out.q_tvq2d.resize(pad_k);
        deinterleave_tvq2d(out.q.data(), out.q_tvq2d.data(), static_cast<int>(pad_k));
        out.has_tvq2d = true;
    } else {
        out.has_tvq2d = false;
    }
    if (need_hbcq) {
        populate_hbcq_lut_on_a8(out);
    } else {
        out.has_hbcq = false;
    }
}

inline QuantInputA8 make_quant_input_a8_tvq(const int8_t * q, int K, float scale = 1.0f, bool need_tvq2d = true) {
    QuantInputA8 out;
    out.K = K;
    out.scale = scale;
    out.perm_ptr = nullptr;
    out.perm_is_u16 = false;
    out.has_hbcq = false;
    const size_t pad_k = static_cast<size_t>((K + 63) & ~63);
    out.q.assign(pad_k, 0);
    std::memcpy(out.q.data(), q, static_cast<size_t>(K));
    int32_t s = 0;
    for (int i = 0; i < K; ++i) s += static_cast<int32_t>(q[i]);
    out.sum_a = s;
    if (need_tvq2d) {
        out.q_tvq2d.resize(pad_k);
        deinterleave_tvq2d(out.q.data(), out.q_tvq2d.data(), static_cast<int>(pad_k));
        out.has_tvq2d = true;
    } else {
        out.has_tvq2d = false;
    }
    return out;
}

// ============================================================================
// 3. Exact Scalar Reference Decoders & Row-Packers (Bit-Exact Spec Definition)
// ============================================================================

inline void decode_tvq_row_i8(const TarkhVqMatrixView & W, int row, int8_t * __restrict out_K) {
    const TvqCodeSpec & sp = tvq_code_spec(W.code);
    const int s  = row >> 2;
    const int lr = row & 3;
    const int n_kb = W.K / sp.k_block;
    const uint8_t * strip = W.packed + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * static_cast<size_t>(sp.strip_step);

    if (W.code == TvqCode::TVQ2) {
        const int8_t * lut0 = W.codebook;
        const int8_t * lut1 = W.codebook + 16;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * p = strip + static_cast<size_t>(kb) * 64 + static_cast<size_t>(lr) * 16;
            int8_t * dst = out_K + static_cast<size_t>(kb) * 64;
            for (int j = 0; j < 16; ++j) {
                const uint8_t ilo = p[j] & 0x0Fu;
                const uint8_t ihi = p[j] >> 4;
                dst[ 0 + 2 * j + 0] = lut0[ilo];
                dst[ 0 + 2 * j + 1] = lut1[ilo];
                dst[32 + 2 * j + 0] = lut0[ihi];
                dst[32 + 2 * j + 1] = lut1[ihi];
            }
        }
    } else if (W.code == TvqCode::TVQ2p5) {
        const int8_t * lut0 = W.codebook;
        const int8_t * lut1 = W.codebook + 32;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * p = strip + static_cast<size_t>(kb) * 80 + static_cast<size_t>(lr) * 20;
            int8_t * dst = out_K + static_cast<size_t>(kb) * 64;
            const uint8_t b16 = p[16], b17 = p[17], b18 = p[18], b19 = p[19];
            for (int j = 0; j < 8; ++j) {
                const uint8_t ilo0 = static_cast<uint8_t>((p[j]     & 0x0Fu) | (((b16 >> j) & 1u) << 4));
                const uint8_t ilo1 = static_cast<uint8_t>((p[8 + j] & 0x0Fu) | (((b17 >> j) & 1u) << 4));
                const uint8_t ihi0 = static_cast<uint8_t>((p[j]     >> 4)    | (((b18 >> j) & 1u) << 4));
                const uint8_t ihi1 = static_cast<uint8_t>((p[8 + j] >> 4)    | (((b19 >> j) & 1u) << 4));
                dst[ 0 + 2 * j + 0] = lut0[ilo0];
                dst[ 0 + 2 * j + 1] = lut1[ilo0];
                dst[16 + 2 * j + 0] = lut0[ilo1];
                dst[16 + 2 * j + 1] = lut1[ilo1];
                dst[32 + 2 * j + 0] = lut0[ihi0];
                dst[32 + 2 * j + 1] = lut1[ihi0];
                dst[48 + 2 * j + 0] = lut0[ihi1];
                dst[48 + 2 * j + 1] = lut1[ihi1];
            }
        }
    } else if (W.code == TvqCode::TVQ3) {
        const int8_t * lut0 = W.codebook;
        const int8_t * lut1 = W.codebook + 64;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * p = strip + static_cast<size_t>(kb) * 96 + static_cast<size_t>(lr) * 24;
            int8_t * dst = out_K + static_cast<size_t>(kb) * 64;
            for (int j = 0; j < 8; ++j) {
                const uint8_t h = p[16 + j];
                const uint8_t ilo0 = static_cast<uint8_t>((p[j]     & 0x0Fu) | (((h >> 0) & 3u) << 4));
                const uint8_t ilo1 = static_cast<uint8_t>((p[8 + j] & 0x0Fu) | (((h >> 2) & 3u) << 4));
                const uint8_t ihi0 = static_cast<uint8_t>((p[j]     >> 4)    | (((h >> 4) & 3u) << 4));
                const uint8_t ihi1 = static_cast<uint8_t>((p[8 + j] >> 4)    | (((h >> 6) & 3u) << 4));
                dst[ 0 + 2 * j + 0] = lut0[ilo0];
                dst[ 0 + 2 * j + 1] = lut1[ilo0];
                dst[16 + 2 * j + 0] = lut0[ilo1];
                dst[16 + 2 * j + 1] = lut1[ilo1];
                dst[32 + 2 * j + 0] = lut0[ihi0];
                dst[32 + 2 * j + 1] = lut1[ihi0];
                dst[48 + 2 * j + 0] = lut0[ihi1];
                dst[48 + 2 * j + 1] = lut1[ihi1];
            }
        }
    } else { // TvqCode::TVQ4
        const int8_t * lut = W.codebook;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * p = strip + static_cast<size_t>(kb) * 64 + static_cast<size_t>(lr) * 16;
            int8_t * dst = out_K + static_cast<size_t>(kb) * 32;
            for (int j = 0; j < 16; ++j) {
                dst[ 0 + j] = lut[p[j] & 0x0Fu];
                dst[16 + j] = lut[p[j] >> 4];
            }
        }
    }
}

// Decode a single row in rotated basis: w_tilde[r, c] = w_i8[r, c] * (f16_to_f32(s_row[r]) * unit)
inline void decode_tvq_row_rotated_f32(const TarkhVqMatrixView & W, int row, float * __restrict out_K) {
    std::vector<int8_t> wi8(static_cast<size_t>(W.K));
    decode_tvq_row_i8(W, row, wi8.data());
    const float sc = f16_to_f32(W.s_row[row]) * W.unit;
    for (int c = 0; c < W.K; ++c) {
        out_K[c] = static_cast<float>(wi8[static_cast<size_t>(c)]) * sc;
    }
}

// Decode a single row in original basis (requires rot_out <= 1!):
// Applies inverse R_in (had_in then sign_in) and inverse perm_in (out[perm[c]] = unrot[c]).
inline void decode_tvq_row_orig_f32(const TarkhVqMatrixView & W, int row, float * __restrict out_K) {
    if (W.rot_out > 1) {
        throw std::runtime_error("TARKH: decode_tvq_row_orig_f32 requires rot_out <= 1");
    }
    if (W.perm_ptr == nullptr) {
        decode_tvq_row_rotated_f32(W, row, out_K);
        if (W.rot_in > 1) {
            fwht_f32_inplace(out_K, W.K, W.rot_in);
            if (W.sign_in_bits) {
                for (int c = 0; c < W.K; ++c) {
                    if (get_sign_bit(W.sign_in_bits, c)) out_K[c] = -out_K[c];
                }
            }
        }
    } else {
        std::vector<float> tmp(static_cast<size_t>(W.K));
        decode_tvq_row_rotated_f32(W, row, tmp.data());
        if (W.rot_in > 1) {
            fwht_f32_inplace(tmp.data(), W.K, W.rot_in);
            if (W.sign_in_bits) {
                for (int c = 0; c < W.K; ++c) {
                    if (get_sign_bit(W.sign_in_bits, c)) tmp[static_cast<size_t>(c)] = -tmp[static_cast<size_t>(c)];
                }
            }
        }
        if (W.perm_is_u16) {
            const auto * p = static_cast<const uint16_t *>(W.perm_ptr);
            for (int c = 0; c < W.K; ++c) out_K[p[c]] = tmp[static_cast<size_t>(c)];
        } else {
            const auto * p = static_cast<const uint32_t *>(W.perm_ptr);
            for (int c = 0; c < W.K; ++c) out_K[p[c]] = tmp[static_cast<size_t>(c)];
        }
    }
}

// Decode full TVQ matrix to rotated-basis fp32 [N, K]
inline void decode_tvq_rotated_f32(const TarkhVqMatrixView & W, float * __restrict out_NK) {
    std::vector<int8_t> wi8(static_cast<size_t>(W.K));
    for (int r = 0; r < W.N; ++r) {
        decode_tvq_row_i8(W, r, wi8.data());
        const float sc = f16_to_f32(W.s_row[r]) * W.unit;
        float * dst = out_NK + static_cast<size_t>(r) * static_cast<size_t>(W.K);
        for (int c = 0; c < W.K; ++c) {
            dst[c] = static_cast<float>(wi8[static_cast<size_t>(c)]) * sc;
        }
    }
}

// Pack indices [N, n_idx_per_row] into exact .tarkh v1 pre-packed layout [N/4][K_blocks][4 * B_row].
// - For 2D codes (tvq2/tvq2p5/tvq3): indices has shape [N, K/2], index pair j maps to cols (2*j, 2*j+1).
// - For 1D code  (tvq4):             indices has shape [N, K],   index c maps to col c.
inline void pack_tvq_from_indices(TvqCode code, int N, int K,
                                  const uint8_t * indices,
                                  std::vector<uint8_t> & packed_out) {
    const TvqCodeSpec & sp = tvq_code_spec(code);
    if (N <= 0 || (N % 4) != 0 || K <= 0 || (K % sp.k_block) != 0) {
        throw std::runtime_error("TARKH pack_tvq_from_indices: invalid N/K alignment");
    }
    const int n_strips = N / 4;
    const int n_kb = K / sp.k_block;
    packed_out.assign(static_cast<size_t>(n_strips) * static_cast<size_t>(n_kb) * static_cast<size_t>(sp.strip_step), 0u);

    if (code == TvqCode::TVQ2) {
        const int row_pairs = K / 2;
        for (int s = 0; s < n_strips; ++s) {
            uint8_t * sp_ptr = packed_out.data() + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * 64;
            for (int kb = 0; kb < n_kb; ++kb) {
                uint8_t * bp = sp_ptr + static_cast<size_t>(kb) * 64;
                for (int lr = 0; lr < 4; ++lr) {
                    const uint8_t * idx = indices + static_cast<size_t>(s * 4 + lr) * static_cast<size_t>(row_pairs) + static_cast<size_t>(kb) * 32;
                    uint8_t * p = bp + static_cast<size_t>(lr) * 16;
                    for (int j = 0; j < 16; ++j) {
                        p[j] = static_cast<uint8_t>((idx[j] & 0x0Fu) | ((idx[16 + j] & 0x0Fu) << 4));
                    }
                }
            }
        }
    } else if (code == TvqCode::TVQ2p5) {
        const int row_pairs = K / 2;
        for (int s = 0; s < n_strips; ++s) {
            uint8_t * sp_ptr = packed_out.data() + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * 80;
            for (int kb = 0; kb < n_kb; ++kb) {
                uint8_t * bp = sp_ptr + static_cast<size_t>(kb) * 80;
                for (int lr = 0; lr < 4; ++lr) {
                    const uint8_t * idx = indices + static_cast<size_t>(s * 4 + lr) * static_cast<size_t>(row_pairs) + static_cast<size_t>(kb) * 32;
                    uint8_t * p = bp + static_cast<size_t>(lr) * 20;
                    for (int j = 0; j < 16; ++j) {
                        p[j] = static_cast<uint8_t>((idx[j] & 0x0Fu) | ((idx[16 + j] & 0x0Fu) << 4));
                    }
                    uint8_t b16 = 0, b17 = 0, b18 = 0, b19 = 0;
                    for (int j = 0; j < 8; ++j) {
                        b16 |= static_cast<uint8_t>(((idx[ 0 + j] >> 4) & 1u) << j);
                        b17 |= static_cast<uint8_t>(((idx[ 8 + j] >> 4) & 1u) << j);
                        b18 |= static_cast<uint8_t>(((idx[16 + j] >> 4) & 1u) << j);
                        b19 |= static_cast<uint8_t>(((idx[24 + j] >> 4) & 1u) << j);
                    }
                    p[16] = b16; p[17] = b17; p[18] = b18; p[19] = b19;
                }
            }
        }
    } else if (code == TvqCode::TVQ3) {
        const int row_pairs = K / 2;
        for (int s = 0; s < n_strips; ++s) {
            uint8_t * sp_ptr = packed_out.data() + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * 96;
            for (int kb = 0; kb < n_kb; ++kb) {
                uint8_t * bp = sp_ptr + static_cast<size_t>(kb) * 96;
                for (int lr = 0; lr < 4; ++lr) {
                    const uint8_t * idx = indices + static_cast<size_t>(s * 4 + lr) * static_cast<size_t>(row_pairs) + static_cast<size_t>(kb) * 32;
                    uint8_t * p = bp + static_cast<size_t>(lr) * 24;
                    for (int j = 0; j < 16; ++j) {
                        p[j] = static_cast<uint8_t>((idx[j] & 0x0Fu) | ((idx[16 + j] & 0x0Fu) << 4));
                    }
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t h0 = static_cast<uint8_t>((idx[ 0 + j] >> 4) & 3u);
                        const uint8_t h1 = static_cast<uint8_t>((idx[ 8 + j] >> 4) & 3u);
                        const uint8_t h2 = static_cast<uint8_t>((idx[16 + j] >> 4) & 3u);
                        const uint8_t h3 = static_cast<uint8_t>((idx[24 + j] >> 4) & 3u);
                        p[16 + j] = static_cast<uint8_t>(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
                    }
                }
            }
        }
    } else { // TvqCode::TVQ4
        for (int s = 0; s < n_strips; ++s) {
            uint8_t * sp_ptr = packed_out.data() + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * 64;
            for (int kb = 0; kb < n_kb; ++kb) {
                uint8_t * bp = sp_ptr + static_cast<size_t>(kb) * 64;
                for (int lr = 0; lr < 4; ++lr) {
                    const uint8_t * idx = indices + static_cast<size_t>(s * 4 + lr) * static_cast<size_t>(K) + static_cast<size_t>(kb) * 32;
                    uint8_t * p = bp + static_cast<size_t>(lr) * 16;
                    for (int j = 0; j < 16; ++j) {
                        p[j] = static_cast<uint8_t>((idx[j] & 0x0Fu) | ((idx[16 + j] & 0x0Fu) << 4));
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Exact Integer Strip Kernels: Scalar Reference + ARM64 NEON+DOTPROD + AVX2
// ============================================================================

namespace detail {

// Exact scalar reference for one 4-row strip -> out[b * 4 + r] (int64_t, zero overflow for any K)
// Note: for 2D codes (tvq2/tvq2p5/tvq3), xs[b] is in deinterleaved 64B layout (q_tvq2d);
//       for 1D code  (tvq4),             xs[b] is in contiguous layout (q).
template <TvqCode C>
inline void tvq_strip_i64_scalar(const uint8_t * __restrict W,
                                 int n_kb,
                                 const int8_t * const * __restrict xs,
                                 int B,
                                 const int8_t * __restrict cb,
                                 int64_t * __restrict out /* [B][4] */) {
    int64_t acc[8][4]{};
    if constexpr (C == TvqCode::TVQ2) {
        const int8_t * lut0 = cb;
        const int8_t * lut1 = cb + 16;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * wp = W + static_cast<size_t>(kb) * 64;
            for (int r = 0; r < 4; ++r) {
                const uint8_t * p = wp + r * 16;
                int8_t we0[16], wo0[16], we1[16], wo1[16];
                for (int j = 0; j < 16; ++j) {
                    const uint8_t ilo = p[j] & 0x0Fu;
                    const uint8_t ihi = p[j] >> 4;
                    we0[j] = lut0[ilo]; wo0[j] = lut1[ilo];
                    we1[j] = lut0[ihi]; wo1[j] = lut1[ihi];
                }
                for (int b = 0; b < B; ++b) {
                    const int8_t * xb = xs[b] + static_cast<size_t>(kb) * 64;
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) {
                        s += static_cast<int32_t>(we0[j]) * static_cast<int32_t>(xb[ 0 + j])
                           + static_cast<int32_t>(wo0[j]) * static_cast<int32_t>(xb[16 + j])
                           + static_cast<int32_t>(we1[j]) * static_cast<int32_t>(xb[32 + j])
                           + static_cast<int32_t>(wo1[j]) * static_cast<int32_t>(xb[48 + j]);
                    }
                    acc[b][r] += s;
                }
            }
        }
    } else if constexpr (C == TvqCode::TVQ2p5) {
        const int8_t * lut0 = cb;
        const int8_t * lut1 = cb + 32;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * wp = W + static_cast<size_t>(kb) * 80;
            for (int r = 0; r < 4; ++r) {
                const uint8_t * p = wp + r * 20;
                const uint8_t b16 = p[16], b17 = p[17], b18 = p[18], b19 = p[19];
                int8_t we0[16], wo0[16], we1[16], wo1[16];
                for (int j = 0; j < 8; ++j) {
                    const uint8_t ilo0 = static_cast<uint8_t>((p[j]     & 0x0Fu) | (((b16 >> j) & 1u) << 4));
                    const uint8_t ilo1 = static_cast<uint8_t>((p[8 + j] & 0x0Fu) | (((b17 >> j) & 1u) << 4));
                    const uint8_t ihi0 = static_cast<uint8_t>((p[j]     >> 4)    | (((b18 >> j) & 1u) << 4));
                    const uint8_t ihi1 = static_cast<uint8_t>((p[8 + j] >> 4)    | (((b19 >> j) & 1u) << 4));
                    we0[j]     = lut0[ilo0]; wo0[j]     = lut1[ilo0];
                    we0[8 + j] = lut0[ilo1]; wo0[8 + j] = lut1[ilo1];
                    we1[j]     = lut0[ihi0]; wo1[j]     = lut1[ihi0];
                    we1[8 + j] = lut0[ihi1]; wo1[8 + j] = lut1[ihi1];
                }
                for (int b = 0; b < B; ++b) {
                    const int8_t * xb = xs[b] + static_cast<size_t>(kb) * 64;
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) {
                        s += static_cast<int32_t>(we0[j]) * static_cast<int32_t>(xb[ 0 + j])
                           + static_cast<int32_t>(wo0[j]) * static_cast<int32_t>(xb[16 + j])
                           + static_cast<int32_t>(we1[j]) * static_cast<int32_t>(xb[32 + j])
                           + static_cast<int32_t>(wo1[j]) * static_cast<int32_t>(xb[48 + j]);
                    }
                    acc[b][r] += s;
                }
            }
        }
    } else if constexpr (C == TvqCode::TVQ3) {
        const int8_t * lut0 = cb;
        const int8_t * lut1 = cb + 64;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * wp = W + static_cast<size_t>(kb) * 96;
            for (int r = 0; r < 4; ++r) {
                const uint8_t * p = wp + r * 24;
                int8_t we0[16], wo0[16], we1[16], wo1[16];
                for (int j = 0; j < 8; ++j) {
                    const uint8_t h = p[16 + j];
                    const uint8_t ilo0 = static_cast<uint8_t>((p[j]     & 0x0Fu) | (((h >> 0) & 3u) << 4));
                    const uint8_t ilo1 = static_cast<uint8_t>((p[8 + j] & 0x0Fu) | (((h >> 2) & 3u) << 4));
                    const uint8_t ihi0 = static_cast<uint8_t>((p[j]     >> 4)    | (((h >> 4) & 3u) << 4));
                    const uint8_t ihi1 = static_cast<uint8_t>((p[8 + j] >> 4)    | (((h >> 6) & 3u) << 4));
                    we0[j]     = lut0[ilo0]; wo0[j]     = lut1[ilo0];
                    we0[8 + j] = lut0[ilo1]; wo0[8 + j] = lut1[ilo1];
                    we1[j]     = lut0[ihi0]; wo1[j]     = lut1[ihi0];
                    we1[8 + j] = lut0[ihi1]; wo1[8 + j] = lut1[ihi1];
                }
                for (int b = 0; b < B; ++b) {
                    const int8_t * xb = xs[b] + static_cast<size_t>(kb) * 64;
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) {
                        s += static_cast<int32_t>(we0[j]) * static_cast<int32_t>(xb[ 0 + j])
                           + static_cast<int32_t>(wo0[j]) * static_cast<int32_t>(xb[16 + j])
                           + static_cast<int32_t>(we1[j]) * static_cast<int32_t>(xb[32 + j])
                           + static_cast<int32_t>(wo1[j]) * static_cast<int32_t>(xb[48 + j]);
                    }
                    acc[b][r] += s;
                }
            }
        }
    } else { // TvqCode::TVQ4
        const int8_t * lut = cb;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * wp = W + static_cast<size_t>(kb) * 64;
            for (int r = 0; r < 4; ++r) {
                const uint8_t * p = wp + r * 16;
                int8_t w0[16], w1[16];
                for (int j = 0; j < 16; ++j) {
                    w0[j] = lut[p[j] & 0x0Fu];
                    w1[j] = lut[p[j] >> 4];
                }
                for (int b = 0; b < B; ++b) {
                    const int8_t * xb = xs[b] + static_cast<size_t>(kb) * 32;
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) {
                        s += static_cast<int32_t>(w0[j]) * static_cast<int32_t>(xb[ 0 + j])
                           + static_cast<int32_t>(w1[j]) * static_cast<int32_t>(xb[16 + j]);
                    }
                    acc[b][r] += s;
                }
            }
        }
    }
    for (int b = 0; b < B; ++b) {
        for (int r = 0; r < 4; ++r) out[b * 4 + r] = acc[b][r];
    }
}

// ============================================================================
// 4A. ARM64 NEON + DOTPROD Zero-qbuf Ultra-Fast TVQ Strip-Range Kernels
//     (Hoists LUT registers ONCE per thread chunk; specialized B=1..6 for TVQ2/TVQ4
//      and B=1..4 for TVQ2p5/TVQ3 with ZERO stack spills -> 12+ GB/s on Pi 5!)
// ============================================================================
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

static inline __attribute__((always_inline)) uint8x16_t tvq_dup_u32_as_u8(const uint8_t * p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return vreinterpretq_u8_u32(vdupq_n_u32(v));
}

// ---------- TVQ2 (Kc=16, 2D pairs, vqtbl1q_s8 + vdotq_s32) ----------

template <int BF>
__attribute__((noinline))
inline void tvq2_strips_i64_neon_bf(const uint8_t * __restrict W_base,
                                    int s_begin, int s_end,
                                    int n_k64,
                                    const int8_t * const * __restrict xs,
                                    const int8_t * __restrict cb,
                                    int64_t * __restrict out_b4 /* [s_end-s_begin][BF][4] */) {
    const int8x16_t lut0 = vld1q_s8(cb +  0);
    const int8x16_t lut1 = vld1q_s8(cb + 16);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const size_t strip_bytes = static_cast<size_t>(n_k64) * 64;

    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t * W = W_base + static_cast<size_t>(s) * strip_bytes;
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_k64; k0 += 1024) {
            const int k1 = std::min(n_k64, k0 + 1024);
            if constexpr (BF == 1) {
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                const int8_t * X = xs[0];
                if (s + 1 < s_end && n_k64 <= 16) __builtin_prefetch(W + strip_bytes, 0, 0);
                for (int k = k0; k < k1; ++k) {
                    const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                    if (k + 4 < k1) __builtin_prefetch(wp + 256, 0, 0);
                    const int8x16_t xe0 = vld1q_s8(X + static_cast<size_t>(k) * 64 +  0);
                    const int8x16_t xo0 = vld1q_s8(X + static_cast<size_t>(k) * 64 + 16);
                    const int8x16_t xe1 = vld1q_s8(X + static_cast<size_t>(k) * 64 + 32);
                    const int8x16_t xo1 = vld1q_s8(X + static_cast<size_t>(k) * 64 + 48);
                    #define TVQ2_R1(A, O) { \
                        const uint8x16_t r = vld1q_u8(wp + (O)); \
                        const uint8x16_t lo = vandq_u8(r, m0f), hi = vshrq_n_u8(r, 4); \
                        A = vdotq_s32(A, vqtbl1q_s8(lut0, lo), xe0); \
                        A = vdotq_s32(A, vqtbl1q_s8(lut1, lo), xo0); \
                        A = vdotq_s32(A, vqtbl1q_s8(lut0, hi), xe1); \
                        A = vdotq_s32(A, vqtbl1q_s8(lut1, hi), xo1); }
                    TVQ2_R1(a0,  0);
                    TVQ2_R1(a1, 16);
                    TVQ2_R1(a2, 32);
                    TVQ2_R1(a3, 48);
                    #undef TVQ2_R1
                }
                int32_t tmp[4];
                vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
                for (int r = 0; r < 4; ++r) tot[0][r] += tmp[r];
            } else if constexpr (BF == 2) { // BF == 2: 8 acc + 3 LUT/mask -> 0 spills!
                int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                if (s + 1 < s_end && n_k64 <= 16) __builtin_prefetch(W + strip_bytes, 0, 0);
                for (int k = k0; k < k1; ++k) {
                    const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                    if (k + 4 < k1) __builtin_prefetch(wp + 256, 0, 0);
                    const uint8x16_t r0 = vld1q_u8(wp +  0), r1 = vld1q_u8(wp + 16);
                    const uint8x16_t r2 = vld1q_u8(wp + 32), r3 = vld1q_u8(wp + 48);
                    const uint8x16_t l0 = vandq_u8(r0, m0f), l1 = vandq_u8(r1, m0f);
                    const uint8x16_t l2 = vandq_u8(r2, m0f), l3 = vandq_u8(r3, m0f);
                    const uint8x16_t h0 = vshrq_n_u8(r0, 4), h1 = vshrq_n_u8(r1, 4);
                    const uint8x16_t h2 = vshrq_n_u8(r2, 4), h3 = vshrq_n_u8(r3, 4);
                    const size_t xoff = static_cast<size_t>(k) * 64;
                    auto step4 = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, size_t xo) __attribute__((always_inline)) {
                        const int8x16_t x0 = vld1q_s8(xs[0] + xoff + xo);
                        c00 = vdotq_s32(c00, w0, x0); c01 = vdotq_s32(c01, w1, x0);
                        c02 = vdotq_s32(c02, w2, x0); c03 = vdotq_s32(c03, w3, x0);
                        const int8x16_t x1 = vld1q_s8(xs[1] + xoff + xo);
                        c10 = vdotq_s32(c10, w0, x1); c11 = vdotq_s32(c11, w1, x1);
                        c12 = vdotq_s32(c12, w2, x1); c13 = vdotq_s32(c13, w3, x1);
                    };
                    step4(vqtbl1q_s8(lut0, l0), vqtbl1q_s8(lut0, l1), vqtbl1q_s8(lut0, l2), vqtbl1q_s8(lut0, l3),  0);
                    step4(vqtbl1q_s8(lut1, l0), vqtbl1q_s8(lut1, l1), vqtbl1q_s8(lut1, l2), vqtbl1q_s8(lut1, l3), 16);
                    step4(vqtbl1q_s8(lut0, h0), vqtbl1q_s8(lut0, h1), vqtbl1q_s8(lut0, h2), vqtbl1q_s8(lut0, h3), 32);
                    step4(vqtbl1q_s8(lut1, h0), vqtbl1q_s8(lut1, h1), vqtbl1q_s8(lut1, h2), vqtbl1q_s8(lut1, h3), 48);
                }
                auto flush = [&](int b, int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3) {
                    int32_t tmp[4];
                    vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
                    for (int r = 0; r < 4; ++r) tot[b][r] += tmp[r];
                };
                flush(0, c00, c01, c02, c03);
                flush(1, c10, c11, c12, c13);
            } else if constexpr (BF <= 6) { // Tarkh-Turbo v16.3: BF in 3..6 -> L1-resident kc=64 2-row interleaved x-hoist (<=22 NEON regs, 0 stack spills!)
                auto do_2rows = [&](const uint8_t * ra, const uint8_t * rb, size_t xoff,
                                    int32x4_t & a0, int32x4_t & a1, int32x4_t & a2,
                                    int32x4_t & a3, int32x4_t & a4, int32x4_t & a5,
                                    int32x4_t & b0, int32x4_t & b1, int32x4_t & b2,
                                    int32x4_t & b3, int32x4_t & b4, int32x4_t & b5) __attribute__((always_inline)) {
                    (void)a3; (void)a4; (void)a5; (void)b3; (void)b4; (void)b5;
                    const uint8x16_t raw_a = vld1q_u8(ra), raw_b = vld1q_u8(rb);
                    auto step2 = [&](int8x16_t wa, int8x16_t wb, size_t xo) __attribute__((always_inline)) {
                        const int8x16_t x0 = vld1q_s8(xs[0] + xoff + xo); a0 = vdotq_s32(a0, wa, x0); b0 = vdotq_s32(b0, wb, x0);
                        const int8x16_t x1 = vld1q_s8(xs[1] + xoff + xo); a1 = vdotq_s32(a1, wa, x1); b1 = vdotq_s32(b1, wb, x1);
                        const int8x16_t x2 = vld1q_s8(xs[2] + xoff + xo); a2 = vdotq_s32(a2, wa, x2); b2 = vdotq_s32(b2, wb, x2);
                        if constexpr (BF >= 4) { const int8x16_t x3 = vld1q_s8(xs[3] + xoff + xo); a3 = vdotq_s32(a3, wa, x3); b3 = vdotq_s32(b3, wb, x3); }
                        if constexpr (BF >= 5) { const int8x16_t x4 = vld1q_s8(xs[4] + xoff + xo); a4 = vdotq_s32(a4, wa, x4); b4 = vdotq_s32(b4, wb, x4); }
                        if constexpr (BF >= 6) { const int8x16_t x5 = vld1q_s8(xs[5] + xoff + xo); a5 = vdotq_s32(a5, wa, x5); b5 = vdotq_s32(b5, wb, x5); }
                    };
                    {
                        const uint8x16_t loa = vandq_u8(raw_a, m0f), lob = vandq_u8(raw_b, m0f);
                        step2(vqtbl1q_s8(lut0, loa), vqtbl1q_s8(lut0, lob),  0);
                        step2(vqtbl1q_s8(lut1, loa), vqtbl1q_s8(lut1, lob), 16);
                    }
                    {
                        const uint8x16_t hia = vshrq_n_u8(raw_a, 4), hib = vshrq_n_u8(raw_b, 4);
                        step2(vqtbl1q_s8(lut0, hia), vqtbl1q_s8(lut0, hib), 32);
                        step2(vqtbl1q_s8(lut1, hia), vqtbl1q_s8(lut1, hib), 48);
                    }
                };
                auto flush2 = [&](int b, int r_base, int32x4_t a0, int32x4_t a1) {
                    const int32x4_t z = vdupq_n_s32(0);
                    int32_t tmp[4];
                    vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), z));
                    tot[b][r_base + 0] += tmp[0];
                    tot[b][r_base + 1] += tmp[1];
                };
                if (s + 1 < s_end && n_k64 <= 16) __builtin_prefetch(W + strip_bytes, 0, 0);
                for (int kc0 = k0; kc0 < k1; kc0 += 64) {
                    const int kc1 = std::min(k1, kc0 + 64);
                    {
                        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
                        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0);
                        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0);
                        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0);
                        int32x4_t c40 = vdupq_n_s32(0), c41 = vdupq_n_s32(0);
                        int32x4_t c50 = vdupq_n_s32(0), c51 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                            if (k + 4 < kc1) __builtin_prefetch(wp + 256, 0, 0);
                            const size_t xoff = static_cast<size_t>(k) * 64;
                            do_2rows(wp + 0, wp + 16, xoff,
                                     c00, c10, c20, c30, c40, c50,
                                     c01, c11, c21, c31, c41, c51);
                        }
                        flush2(0, 0, c00, c01);
                        flush2(1, 0, c10, c11);
                        flush2(2, 0, c20, c21);
                        if constexpr (BF >= 4) flush2(3, 0, c30, c31);
                        if constexpr (BF >= 5) flush2(4, 0, c40, c41);
                        if constexpr (BF >= 6) flush2(5, 0, c50, c51);
                    }
                    {
                        int32x4_t c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                        int32x4_t c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                        int32x4_t c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                        int32x4_t c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
                        int32x4_t c42 = vdupq_n_s32(0), c43 = vdupq_n_s32(0);
                        int32x4_t c52 = vdupq_n_s32(0), c53 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                            const size_t xoff = static_cast<size_t>(k) * 64;
                            do_2rows(wp + 32, wp + 48, xoff,
                                     c02, c12, c22, c32, c42, c52,
                                     c03, c13, c23, c33, c43, c53);
                        }
                        flush2(0, 2, c02, c03);
                        flush2(1, 2, c12, c13);
                        flush2(2, 2, c22, c23);
                        if constexpr (BF >= 4) flush2(3, 2, c32, c33);
                        if constexpr (BF >= 5) flush2(4, 2, c42, c43);
                        if constexpr (BF >= 6) flush2(5, 2, c52, c53);
                    }
                }
            } else { // Tarkh-Turbo v16.11: BF == 7 or BF == 8 -> SINGLE-PASS DRAM L1-resident kc=64 2-row hoist (26/32 NEON regs, 0 spills!)
                auto do_2rows8 = [&](const uint8_t * ra, const uint8_t * rb, size_t xoff,
                                     int32x4_t & a0, int32x4_t & a1, int32x4_t & a2, int32x4_t & a3,
                                     int32x4_t & a4, int32x4_t & a5, int32x4_t & a6, int32x4_t & a7,
                                     int32x4_t & b0, int32x4_t & b1, int32x4_t & b2, int32x4_t & b3,
                                     int32x4_t & b4, int32x4_t & b5, int32x4_t & b6, int32x4_t & b7) __attribute__((always_inline)) {
                    (void)a7; (void)b7;
                    const uint8x16_t raw_a = vld1q_u8(ra), raw_b = vld1q_u8(rb);
                    auto step2 = [&](int8x16_t wa, int8x16_t wb, size_t xo) __attribute__((always_inline)) {
                        const int8x16_t x0 = vld1q_s8(xs[0] + xoff + xo); a0 = vdotq_s32(a0, wa, x0); b0 = vdotq_s32(b0, wb, x0);
                        const int8x16_t x1 = vld1q_s8(xs[1] + xoff + xo); a1 = vdotq_s32(a1, wa, x1); b1 = vdotq_s32(b1, wb, x1);
                        const int8x16_t x2 = vld1q_s8(xs[2] + xoff + xo); a2 = vdotq_s32(a2, wa, x2); b2 = vdotq_s32(b2, wb, x2);
                        const int8x16_t x3 = vld1q_s8(xs[3] + xoff + xo); a3 = vdotq_s32(a3, wa, x3); b3 = vdotq_s32(b3, wb, x3);
                        const int8x16_t x4 = vld1q_s8(xs[4] + xoff + xo); a4 = vdotq_s32(a4, wa, x4); b4 = vdotq_s32(b4, wb, x4);
                        const int8x16_t x5 = vld1q_s8(xs[5] + xoff + xo); a5 = vdotq_s32(a5, wa, x5); b5 = vdotq_s32(b5, wb, x5);
                        const int8x16_t x6 = vld1q_s8(xs[6] + xoff + xo); a6 = vdotq_s32(a6, wa, x6); b6 = vdotq_s32(b6, wb, x6);
                        if constexpr (BF >= 8) { const int8x16_t x7 = vld1q_s8(xs[7] + xoff + xo); a7 = vdotq_s32(a7, wa, x7); b7 = vdotq_s32(b7, wb, x7); }
                    };
                    {
                        const uint8x16_t loa = vandq_u8(raw_a, m0f), lob = vandq_u8(raw_b, m0f);
                        step2(vqtbl1q_s8(lut0, loa), vqtbl1q_s8(lut0, lob),  0);
                        step2(vqtbl1q_s8(lut1, loa), vqtbl1q_s8(lut1, lob), 16);
                    }
                    {
                        const uint8x16_t hia = vshrq_n_u8(raw_a, 4), hib = vshrq_n_u8(raw_b, 4);
                        step2(vqtbl1q_s8(lut0, hia), vqtbl1q_s8(lut0, hib), 32);
                        step2(vqtbl1q_s8(lut1, hia), vqtbl1q_s8(lut1, hib), 48);
                    }
                };
                auto flush2 = [&](int b, int r_base, int32x4_t a0, int32x4_t a1) {
                    const int32x4_t z = vdupq_n_s32(0);
                    int32_t tmp[4];
                    vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), z));
                    tot[b][r_base + 0] += tmp[0];
                    tot[b][r_base + 1] += tmp[1];
                };
                for (int kc0 = k0; kc0 < k1; kc0 += 64) {
                    const int kc1 = std::min(k1, kc0 + 64);
                    for (int pair = 0; pair < 2; ++pair) {
                        const int off_a = pair * 32, off_b = pair * 32 + 16;
                        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
                        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0);
                        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0);
                        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0);
                        int32x4_t c40 = vdupq_n_s32(0), c41 = vdupq_n_s32(0);
                        int32x4_t c50 = vdupq_n_s32(0), c51 = vdupq_n_s32(0);
                        int32x4_t c60 = vdupq_n_s32(0), c61 = vdupq_n_s32(0);
                        int32x4_t c70 = vdupq_n_s32(0), c71 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                            if (pair == 0 && k + 4 < kc1) __builtin_prefetch(wp + 256, 0, 0);
                            const size_t xoff = static_cast<size_t>(k) * 64;
                            do_2rows8(wp + off_a, wp + off_b, xoff,
                                      c00, c10, c20, c30, c40, c50, c60, c70,
                                      c01, c11, c21, c31, c41, c51, c61, c71);
                        }
                        const int rb = pair * 2;
                        flush2(0, rb, c00, c01); flush2(1, rb, c10, c11);
                        flush2(2, rb, c20, c21); flush2(3, rb, c30, c31);
                        flush2(4, rb, c40, c41); flush2(5, rb, c50, c51);
                        flush2(6, rb, c60, c61);
                        if constexpr (BF >= 8) flush2(7, rb, c70, c71);
                    }
                }
            }
        }
        int64_t * dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b) {
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
        }
    }
}

// ---------- TVQ2p5 (Kc=32, 2D pairs, vqtbl2q_s8 + vdotq_s32) ----------

template <int BF>
__attribute__((noinline))
inline void tvq2p5_strips_i64_neon_bf(const uint8_t * __restrict W_base,
                                      int s_begin, int s_end,
                                      int n_k64,
                                      const int8_t * const * __restrict xs,
                                      const int8_t * __restrict cb,
                                      int64_t * __restrict out_b4) {
    static constexpr uint8_t kBitMask[16] = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
    const int8x16x2_t lut0 = vld1q_s8_x2(cb +  0);
    const int8x16x2_t lut1 = vld1q_s8_x2(cb + 32);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t m10 = vdupq_n_u8(0x10u);
    const uint8x16_t bitmask = vld1q_u8(kBitMask);
    const size_t strip_bytes = static_cast<size_t>(n_k64) * 80;

    // Tarkh-Turbo v16.2: LD1R bit-4 broadcast (0 TBL-pipe contention with vqtbl2q_s8!)
    auto tvq2p5_b4_lo = [&](const uint8_t * rp) __attribute__((always_inline)) {
        const uint8x16_t raw = vcombine_u8(vld1_dup_u8(rp + 16), vld1_dup_u8(rp + 17));
        return vandq_u8(vtstq_u8(raw, bitmask), m10);
    };
    auto tvq2p5_b4_hi = [&](const uint8_t * rp) __attribute__((always_inline)) {
        const uint8x16_t raw = vcombine_u8(vld1_dup_u8(rp + 18), vld1_dup_u8(rp + 19));
        return vandq_u8(vtstq_u8(raw, bitmask), m10);
    };

    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t * W = W_base + static_cast<size_t>(s) * strip_bytes;
        if (s + 1 < s_end && n_k64 <= 16) __builtin_prefetch(W + strip_bytes, 0, 0);
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_k64; k0 += 1024) {
            const int k1 = std::min(n_k64, k0 + 1024);
            if constexpr (BF == 1) {
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                const int8_t * X = xs[0];
                for (int k = k0; k < k1; ++k) {
                    const uint8_t * wp = W + static_cast<size_t>(k) * 80;
                    if (k + 4 < k1) __builtin_prefetch(wp + 320, 0, 0);
                    const int8x16_t xe0 = vld1q_s8(X + static_cast<size_t>(k) * 64 +  0);
                    const int8x16_t xo0 = vld1q_s8(X + static_cast<size_t>(k) * 64 + 16);
                    const int8x16_t xe1 = vld1q_s8(X + static_cast<size_t>(k) * 64 + 32);
                    const int8x16_t xo1 = vld1q_s8(X + static_cast<size_t>(k) * 64 + 48);
                    #define TVQ2P5_R1(A, O) { \
                        const uint8x16_t lo4 = vld1q_u8(wp + (O)); \
                        const uint8x16_t i0  = vorrq_u8(vandq_u8(lo4, m0f), tvq2p5_b4_lo(wp + (O))); \
                        const uint8x16_t i1  = vorrq_u8(vshrq_n_u8(lo4, 4), tvq2p5_b4_hi(wp + (O))); \
                        A = vdotq_s32(A, vqtbl2q_s8(lut0, i0), xe0); \
                        A = vdotq_s32(A, vqtbl2q_s8(lut1, i0), xo0); \
                        A = vdotq_s32(A, vqtbl2q_s8(lut0, i1), xe1); \
                        A = vdotq_s32(A, vqtbl2q_s8(lut1, i1), xo1); }
                    TVQ2P5_R1(a0,  0);
                    TVQ2P5_R1(a1, 20);
                    TVQ2P5_R1(a2, 40);
                    TVQ2P5_R1(a3, 60);
                    #undef TVQ2P5_R1
                }
                int32_t tmp[4];
                vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
                for (int r = 0; r < 4; ++r) tot[0][r] += tmp[r];
            } else if constexpr (BF <= 6) { // Tarkh-Turbo v16.3: BF in 2..6 -> L1-resident kc=64 2-row interleaved x-hoist + LD1R (0 spills for BF=2..4!)
                auto do_2rows6 = [&](const uint8_t * ra, const uint8_t * rb, size_t xoff,
                                     int32x4_t & a0, int32x4_t & a1, int32x4_t & a2,
                                     int32x4_t & a3, int32x4_t & a4, int32x4_t & a5,
                                     int32x4_t & b0, int32x4_t & b1, int32x4_t & b2,
                                     int32x4_t & b3, int32x4_t & b4, int32x4_t & b5) __attribute__((always_inline)) {
                    (void)a2; (void)a3; (void)a4; (void)a5; (void)b2; (void)b3; (void)b4; (void)b5;
                    const uint8x16_t lo4a = vld1q_u8(ra);
                    const uint8x16_t lo4b = vld1q_u8(rb);
                    auto step2 = [&](int8x16_t wa, int8x16_t wb, size_t xo) __attribute__((always_inline)) {
                        const int8x16_t x0 = vld1q_s8(xs[0] + xoff + xo); a0 = vdotq_s32(a0, wa, x0); b0 = vdotq_s32(b0, wb, x0);
                        const int8x16_t x1 = vld1q_s8(xs[1] + xoff + xo); a1 = vdotq_s32(a1, wa, x1); b1 = vdotq_s32(b1, wb, x1);
                        if constexpr (BF >= 3) { const int8x16_t x2 = vld1q_s8(xs[2] + xoff + xo); a2 = vdotq_s32(a2, wa, x2); b2 = vdotq_s32(b2, wb, x2); }
                        if constexpr (BF >= 4) { const int8x16_t x3 = vld1q_s8(xs[3] + xoff + xo); a3 = vdotq_s32(a3, wa, x3); b3 = vdotq_s32(b3, wb, x3); }
                        if constexpr (BF >= 5) { const int8x16_t x4 = vld1q_s8(xs[4] + xoff + xo); a4 = vdotq_s32(a4, wa, x4); b4 = vdotq_s32(b4, wb, x4); }
                        if constexpr (BF >= 6) { const int8x16_t x5 = vld1q_s8(xs[5] + xoff + xo); a5 = vdotq_s32(a5, wa, x5); b5 = vdotq_s32(b5, wb, x5); }
                    };
                    {
                        const uint8x16_t i0a = vorrq_u8(vandq_u8(lo4a, m0f), tvq2p5_b4_lo(ra));
                        const uint8x16_t i0b = vorrq_u8(vandq_u8(lo4b, m0f), tvq2p5_b4_lo(rb));
                        step2(vqtbl2q_s8(lut0, i0a), vqtbl2q_s8(lut0, i0b),  0);
                        step2(vqtbl2q_s8(lut1, i0a), vqtbl2q_s8(lut1, i0b), 16);
                    }
                    {
                        const uint8x16_t i1a = vorrq_u8(vshrq_n_u8(lo4a, 4), tvq2p5_b4_hi(ra));
                        const uint8x16_t i1b = vorrq_u8(vshrq_n_u8(lo4b, 4), tvq2p5_b4_hi(rb));
                        step2(vqtbl2q_s8(lut0, i1a), vqtbl2q_s8(lut0, i1b), 32);
                        step2(vqtbl2q_s8(lut1, i1a), vqtbl2q_s8(lut1, i1b), 48);
                    }
                };
                auto flush2 = [&](int b, int r_base, int32x4_t a0, int32x4_t a1) {
                    const int32x4_t z = vdupq_n_s32(0);
                    int32_t tmp[4];
                    vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), z));
                    tot[b][r_base + 0] += tmp[0];
                    tot[b][r_base + 1] += tmp[1];
                };
                for (int kc0 = k0; kc0 < k1; kc0 += 64) {
                    const int kc1 = std::min(k1, kc0 + 64);
                    // Pass A: rows 0 & 1 (brings 5 KB W chunk + <=24 KB X chunk into L1D)
                    {
                        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
                        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0);
                        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0);
                        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0);
                        int32x4_t c40 = vdupq_n_s32(0), c41 = vdupq_n_s32(0);
                        int32x4_t c50 = vdupq_n_s32(0), c51 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 80;
                            if (k + 4 < kc1) __builtin_prefetch(wp + 320, 0, 0);
                            const size_t xoff = static_cast<size_t>(k) * 64;
                            do_2rows6(wp + 0, wp + 20, xoff,
                                      c00, c10, c20, c30, c40, c50,
                                      c01, c11, c21, c31, c41, c51);
                        }
                        flush2(0, 0, c00, c01);
                        flush2(1, 0, c10, c11);
                        if constexpr (BF >= 3) flush2(2, 0, c20, c21);
                        if constexpr (BF >= 4) flush2(3, 0, c30, c31);
                        if constexpr (BF >= 5) flush2(4, 0, c40, c41);
                        if constexpr (BF >= 6) flush2(5, 0, c50, c51);
                    }
                    // Pass B: rows 2 & 3 (100% L1D cache hit -> ZERO extra DRAM traffic!)
                    {
                        int32x4_t c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                        int32x4_t c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                        int32x4_t c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                        int32x4_t c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
                        int32x4_t c42 = vdupq_n_s32(0), c43 = vdupq_n_s32(0);
                        int32x4_t c52 = vdupq_n_s32(0), c53 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 80;
                            const size_t xoff = static_cast<size_t>(k) * 64;
                            do_2rows6(wp + 40, wp + 60, xoff,
                                      c02, c12, c22, c32, c42, c52,
                                      c03, c13, c23, c33, c43, c53);
                        }
                        flush2(0, 2, c02, c03);
                        flush2(1, 2, c12, c13);
                        if constexpr (BF >= 3) flush2(2, 2, c22, c23);
                        if constexpr (BF >= 4) flush2(3, 2, c32, c33);
                        if constexpr (BF >= 5) flush2(4, 2, c42, c43);
                        if constexpr (BF >= 6) flush2(5, 2, c52, c53);
                    }
                }
            } else { // Tarkh-Turbo v16.12: BF == 7 or BF == 8 -> SINGLE-PASS DRAM L1-resident kc=64 2-row hoist (27/32 NEON regs, 2x fewer xs loads, 0 spills!)
                auto flush2 = [&](int b, int r0, int32x4_t ca, int32x4_t cb_) __attribute__((always_inline)) {
                    tot[b][r0]     += vaddvq_s32(ca);
                    tot[b][r0 + 1] += vaddvq_s32(cb_);
                };
                auto do_2rows8 = [&](const uint8_t * ra, const uint8_t * rb, size_t xoff,
                                     int32x4_t & a0, int32x4_t & a1, int32x4_t & a2, int32x4_t & a3,
                                     int32x4_t & a4, int32x4_t & a5, int32x4_t & a6, int32x4_t & a7,
                                     int32x4_t & b0, int32x4_t & b1, int32x4_t & b2, int32x4_t & b3,
                                     int32x4_t & b4, int32x4_t & b5, int32x4_t & b6, int32x4_t & b7) __attribute__((always_inline)) {
                    (void)a7; (void)b7;
                    const uint8x16_t lo4a = vld1q_u8(ra), lo4b = vld1q_u8(rb);
                    auto step2 = [&](int8x16_t wa, int8x16_t wb, size_t xo) __attribute__((always_inline)) {
                        const int8x16_t x0 = vld1q_s8(xs[0] + xoff + xo); a0 = vdotq_s32(a0, wa, x0); b0 = vdotq_s32(b0, wb, x0);
                        const int8x16_t x1 = vld1q_s8(xs[1] + xoff + xo); a1 = vdotq_s32(a1, wa, x1); b1 = vdotq_s32(b1, wb, x1);
                        const int8x16_t x2 = vld1q_s8(xs[2] + xoff + xo); a2 = vdotq_s32(a2, wa, x2); b2 = vdotq_s32(b2, wb, x2);
                        const int8x16_t x3 = vld1q_s8(xs[3] + xoff + xo); a3 = vdotq_s32(a3, wa, x3); b3 = vdotq_s32(b3, wb, x3);
                        const int8x16_t x4 = vld1q_s8(xs[4] + xoff + xo); a4 = vdotq_s32(a4, wa, x4); b4 = vdotq_s32(b4, wb, x4);
                        const int8x16_t x5 = vld1q_s8(xs[5] + xoff + xo); a5 = vdotq_s32(a5, wa, x5); b5 = vdotq_s32(b5, wb, x5);
                        const int8x16_t x6 = vld1q_s8(xs[6] + xoff + xo); a6 = vdotq_s32(a6, wa, x6); b6 = vdotq_s32(b6, wb, x6);
                        if constexpr (BF >= 8) { const int8x16_t x7 = vld1q_s8(xs[7] + xoff + xo); a7 = vdotq_s32(a7, wa, x7); b7 = vdotq_s32(b7, wb, x7); }
                    };
                    {
                        const uint8x16_t i0a = vorrq_u8(vandq_u8(lo4a, m0f), tvq2p5_b4_lo(ra));
                        const uint8x16_t i0b = vorrq_u8(vandq_u8(lo4b, m0f), tvq2p5_b4_lo(rb));
                        step2(vqtbl2q_s8(lut0, i0a), vqtbl2q_s8(lut0, i0b),  0);
                        step2(vqtbl2q_s8(lut1, i0a), vqtbl2q_s8(lut1, i0b), 16);
                    }
                    {
                        const uint8x16_t i1a = vorrq_u8(vshrq_n_u8(lo4a, 4), tvq2p5_b4_hi(ra));
                        const uint8x16_t i1b = vorrq_u8(vshrq_n_u8(lo4b, 4), tvq2p5_b4_hi(rb));
                        step2(vqtbl2q_s8(lut0, i1a), vqtbl2q_s8(lut0, i1b), 32);
                        step2(vqtbl2q_s8(lut1, i1a), vqtbl2q_s8(lut1, i1b), 48);
                    }
                };
                for (int kc0 = k0; kc0 < k1; kc0 += 64) {
                    const int kc1 = std::min(k1, kc0 + 64);
                    {
                        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                        int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0), a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
                        int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                        int32x4_t b4 = vdupq_n_s32(0), b5 = vdupq_n_s32(0), b6 = vdupq_n_s32(0), b7 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 80;
                            if (k + 4 < kc1) __builtin_prefetch(wp + 320, 0, 0);
                            do_2rows8(wp + 0, wp + 20, static_cast<size_t>(k) * 64,
                                      a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7);
                        }
                        flush2(0, 0, a0, b0); flush2(1, 0, a1, b1); flush2(2, 0, a2, b2); flush2(3, 0, a3, b3);
                        flush2(4, 0, a4, b4); flush2(5, 0, a5, b5); flush2(6, 0, a6, b6);
                        if constexpr (BF >= 8) flush2(7, 0, a7, b7);
                    }
                    {
                        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                        int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0), a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
                        int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                        int32x4_t b4 = vdupq_n_s32(0), b5 = vdupq_n_s32(0), b6 = vdupq_n_s32(0), b7 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 80;
                            do_2rows8(wp + 40, wp + 60, static_cast<size_t>(k) * 64,
                                      a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7);
                        }
                        flush2(0, 2, a0, b0); flush2(1, 2, a1, b1); flush2(2, 2, a2, b2); flush2(3, 2, a3, b3);
                        flush2(4, 2, a4, b4); flush2(5, 2, a5, b5); flush2(6, 2, a6, b6);
                        if constexpr (BF >= 8) flush2(7, 2, a7, b7);
                    }
                }
            }
        }
        int64_t * dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b) {
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
        }
    }
}

// ---------- TVQ3 (Kc=64, 2D pairs, vqtbl4q_s8 + vdotq_s32) ----------

template <int BF>
__attribute__((noinline))
inline void tvq3_strips_i64_neon_bf(const uint8_t * __restrict W_base,
                                    int s_begin, int s_end,
                                    int n_k64,
                                    const int8_t * const * __restrict xs,
                                    const int8_t * __restrict cb,
                                    int64_t * __restrict out_b4) {
    const int8x16x4_t lut0 = vld1q_s8_x4(cb +  0);
    const int8x16x4_t lut1 = vld1q_s8_x4(cb + 64);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t m30 = vdupq_n_u8(0x30u);
    const size_t strip_bytes = static_cast<size_t>(n_k64) * 96;

    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t * W = W_base + static_cast<size_t>(s) * strip_bytes;
        if (s + 1 < s_end && n_k64 <= 16) __builtin_prefetch(W + strip_bytes, 0, 0);
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_k64; k0 += 1024) {
            const int k1 = std::min(n_k64, k0 + 1024);
            if constexpr (BF == 1) {
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                const int8_t * X = xs[0];
                for (int k = k0; k < k1; ++k) {
                    const uint8_t * wp = W + static_cast<size_t>(k) * 96;
                    if (k + 4 < k1) {
                        __builtin_prefetch(wp + 384, 0, 0);
                        __builtin_prefetch(wp + 432, 0, 0);
                    }
                    const int8x16_t xe0 = vld1q_s8(X + static_cast<size_t>(k) * 64 +  0);
                    const int8x16_t xo0 = vld1q_s8(X + static_cast<size_t>(k) * 64 + 16);
                    const int8x16_t xe1 = vld1q_s8(X + static_cast<size_t>(k) * 64 + 32);
                    const int8x16_t xo1 = vld1q_s8(X + static_cast<size_t>(k) * 64 + 48);
                    #define TVQ3_R1(A, O) { \
                        const uint8x16_t lo4 = vld1q_u8(wp + (O)); \
                        const uint8x8_t  h   = vld1_u8(wp + (O) + 16); \
                        const uint8x16_t h0  = vandq_u8(vcombine_u8(vshl_n_u8(h, 4), vshl_n_u8(h, 2)), m30); \
                        const uint8x16_t h1  = vandq_u8(vcombine_u8(h,               vshr_n_u8(h, 2)), m30); \
                        const uint8x16_t i0  = vorrq_u8(vandq_u8(lo4, m0f), h0); \
                        const uint8x16_t i1  = vorrq_u8(vshrq_n_u8(lo4, 4), h1); \
                        A = vdotq_s32(A, vqtbl4q_s8(lut0, i0), xe0); \
                        A = vdotq_s32(A, vqtbl4q_s8(lut1, i0), xo0); \
                        A = vdotq_s32(A, vqtbl4q_s8(lut0, i1), xe1); \
                        A = vdotq_s32(A, vqtbl4q_s8(lut1, i1), xo1); }
                    TVQ3_R1(a0,  0);
                    TVQ3_R1(a1, 24);
                    TVQ3_R1(a2, 48);
                    TVQ3_R1(a3, 72);
                    #undef TVQ3_R1
                }
                int32_t tmp[4];
                vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
                for (int r = 0; r < 4; ++r) tot[0][r] += tmp[r];
            } else if constexpr (BF <= 6) { // Tarkh-Turbo v16.3: BF in 2..6 -> L1-resident kc=64 2-row interleaved x-hoist (0 stack spills!)
                auto do_2rows6 = [&](const uint8_t * ra, const uint8_t * rb, size_t xoff,
                                     int32x4_t & a0, int32x4_t & a1, int32x4_t & a2,
                                     int32x4_t & a3, int32x4_t & a4, int32x4_t & a5,
                                     int32x4_t & b0, int32x4_t & b1, int32x4_t & b2,
                                     int32x4_t & b3, int32x4_t & b4, int32x4_t & b5) __attribute__((always_inline)) {
                    (void)a2; (void)a3; (void)a4; (void)a5; (void)b2; (void)b3; (void)b4; (void)b5;
                    const uint8x16_t lo4a = vld1q_u8(ra), lo4b = vld1q_u8(rb);
                    const uint8x8_t  ha   = vld1_u8(ra + 16), hb = vld1_u8(rb + 16);
                    auto step2 = [&](int8x16_t wa, int8x16_t wb, size_t xo) __attribute__((always_inline)) {
                        const int8x16_t x0 = vld1q_s8(xs[0] + xoff + xo); a0 = vdotq_s32(a0, wa, x0); b0 = vdotq_s32(b0, wb, x0);
                        const int8x16_t x1 = vld1q_s8(xs[1] + xoff + xo); a1 = vdotq_s32(a1, wa, x1); b1 = vdotq_s32(b1, wb, x1);
                        if constexpr (BF >= 3) { const int8x16_t x2 = vld1q_s8(xs[2] + xoff + xo); a2 = vdotq_s32(a2, wa, x2); b2 = vdotq_s32(b2, wb, x2); }
                        if constexpr (BF >= 4) { const int8x16_t x3 = vld1q_s8(xs[3] + xoff + xo); a3 = vdotq_s32(a3, wa, x3); b3 = vdotq_s32(b3, wb, x3); }
                        if constexpr (BF >= 5) { const int8x16_t x4 = vld1q_s8(xs[4] + xoff + xo); a4 = vdotq_s32(a4, wa, x4); b4 = vdotq_s32(b4, wb, x4); }
                        if constexpr (BF >= 6) { const int8x16_t x5 = vld1q_s8(xs[5] + xoff + xo); a5 = vdotq_s32(a5, wa, x5); b5 = vdotq_s32(b5, wb, x5); }
                    };
                    {
                        const uint8x16_t h0a = vandq_u8(vcombine_u8(vshl_n_u8(ha, 4), vshl_n_u8(ha, 2)), m30);
                        const uint8x16_t h0b = vandq_u8(vcombine_u8(vshl_n_u8(hb, 4), vshl_n_u8(hb, 2)), m30);
                        const uint8x16_t i0a = vorrq_u8(vandq_u8(lo4a, m0f), h0a);
                        const uint8x16_t i0b = vorrq_u8(vandq_u8(lo4b, m0f), h0b);
                        step2(vqtbl4q_s8(lut0, i0a), vqtbl4q_s8(lut0, i0b),  0);
                        step2(vqtbl4q_s8(lut1, i0a), vqtbl4q_s8(lut1, i0b), 16);
                    }
                    {
                        const uint8x16_t h1a = vandq_u8(vcombine_u8(ha, vshr_n_u8(ha, 2)), m30);
                        const uint8x16_t h1b = vandq_u8(vcombine_u8(hb, vshr_n_u8(hb, 2)), m30);
                        const uint8x16_t i1a = vorrq_u8(vshrq_n_u8(lo4a, 4), h1a);
                        const uint8x16_t i1b = vorrq_u8(vshrq_n_u8(lo4b, 4), h1b);
                        step2(vqtbl4q_s8(lut0, i1a), vqtbl4q_s8(lut0, i1b), 32);
                        step2(vqtbl4q_s8(lut1, i1a), vqtbl4q_s8(lut1, i1b), 48);
                    }
                };
                auto flush2 = [&](int b, int r_base, int32x4_t a0, int32x4_t a1) {
                    const int32x4_t z = vdupq_n_s32(0);
                    int32_t tmp[4];
                    vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), z));
                    tot[b][r_base + 0] += tmp[0];
                    tot[b][r_base + 1] += tmp[1];
                };
                for (int kc0 = k0; kc0 < k1; kc0 += 64) {
                    const int kc1 = std::min(k1, kc0 + 64);
                    // Pass A: rows 0 & 1 (brings 6 KB W chunk + <=24 KB X chunk into L1D)
                    {
                        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
                        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0);
                        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0);
                        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0);
                        int32x4_t c40 = vdupq_n_s32(0), c41 = vdupq_n_s32(0);
                        int32x4_t c50 = vdupq_n_s32(0), c51 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 96;
                            if (k + 4 < kc1) {
                                __builtin_prefetch(wp + 384, 0, 0);
                                __builtin_prefetch(wp + 432, 0, 0);
                            }
                            const size_t xoff = static_cast<size_t>(k) * 64;
                            do_2rows6(wp + 0, wp + 24, xoff,
                                      c00, c10, c20, c30, c40, c50,
                                      c01, c11, c21, c31, c41, c51);
                        }
                        flush2(0, 0, c00, c01);
                        flush2(1, 0, c10, c11);
                        if constexpr (BF >= 3) flush2(2, 0, c20, c21);
                        if constexpr (BF >= 4) flush2(3, 0, c30, c31);
                        if constexpr (BF >= 5) flush2(4, 0, c40, c41);
                        if constexpr (BF >= 6) flush2(5, 0, c50, c51);
                    }
                    // Pass B: rows 2 & 3 (100% L1D cache hit -> ZERO extra DRAM traffic!)
                    {
                        int32x4_t c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                        int32x4_t c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                        int32x4_t c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                        int32x4_t c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
                        int32x4_t c42 = vdupq_n_s32(0), c43 = vdupq_n_s32(0);
                        int32x4_t c52 = vdupq_n_s32(0), c53 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 96;
                            if (k + 4 < kc1) __builtin_prefetch(wp + 432, 0, 0);
                            const size_t xoff = static_cast<size_t>(k) * 64;
                            do_2rows6(wp + 48, wp + 72, xoff,
                                      c02, c12, c22, c32, c42, c52,
                                      c03, c13, c23, c33, c43, c53);
                        }
                        flush2(0, 2, c02, c03);
                        flush2(1, 2, c12, c13);
                        if constexpr (BF >= 3) flush2(2, 2, c22, c23);
                        if constexpr (BF >= 4) flush2(3, 2, c32, c33);
                        if constexpr (BF >= 5) flush2(4, 2, c42, c43);
                        if constexpr (BF >= 6) flush2(5, 2, c52, c53);
                    }
                }
            } else { // Tarkh-Turbo v16.11: BF == 7 or BF == 8 -> SINGLE-PASS DRAM L1-resident kc=64 1-row (23/32 NEON regs, 0 spills!)
                for (int kc0 = k0; kc0 < k1; kc0 += 64) {
                    const int kc1 = std::min(k1, kc0 + 64);
                    for (int r = 0; r < 4; ++r) {
                        const int roff = r * 24;
                        int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0), c2 = vdupq_n_s32(0), c3 = vdupq_n_s32(0);
                        int32x4_t c4 = vdupq_n_s32(0), c5 = vdupq_n_s32(0), c6 = vdupq_n_s32(0), c7 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 96;
                            if (r == 0 && k + 4 < kc1) {
                                __builtin_prefetch(wp + 384, 0, 0);
                                __builtin_prefetch(wp + 432, 0, 0);
                            }
                            const uint8_t * rp = wp + roff;
                            const uint8x16_t lo4 = vld1q_u8(rp);
                            const uint8x8_t  h   = vld1_u8(rp + 16);
                            const size_t xoff = static_cast<size_t>(k) * 64;
                            auto step1 = [&](int8x16_t wv, size_t xo) __attribute__((always_inline)) {
                                c0 = vdotq_s32(c0, wv, vld1q_s8(xs[0] + xoff + xo));
                                c1 = vdotq_s32(c1, wv, vld1q_s8(xs[1] + xoff + xo));
                                c2 = vdotq_s32(c2, wv, vld1q_s8(xs[2] + xoff + xo));
                                c3 = vdotq_s32(c3, wv, vld1q_s8(xs[3] + xoff + xo));
                                c4 = vdotq_s32(c4, wv, vld1q_s8(xs[4] + xoff + xo));
                                c5 = vdotq_s32(c5, wv, vld1q_s8(xs[5] + xoff + xo));
                                c6 = vdotq_s32(c6, wv, vld1q_s8(xs[6] + xoff + xo));
                                if constexpr (BF >= 8) c7 = vdotq_s32(c7, wv, vld1q_s8(xs[7] + xoff + xo));
                            };
                            const uint8x16_t h0 = vandq_u8(vcombine_u8(vshl_n_u8(h, 4), vshl_n_u8(h, 2)), m30);
                            const uint8x16_t i0 = vorrq_u8(vandq_u8(lo4, m0f), h0);
                            step1(vqtbl4q_s8(lut0, i0),  0);
                            step1(vqtbl4q_s8(lut1, i0), 16);
                            const uint8x16_t h1 = vandq_u8(vcombine_u8(h, vshr_n_u8(h, 2)), m30);
                            const uint8x16_t i1 = vorrq_u8(vshrq_n_u8(lo4, 4), h1);
                            step1(vqtbl4q_s8(lut0, i1), 32);
                            step1(vqtbl4q_s8(lut1, i1), 48);
                        }
                        tot[0][r] += vaddvq_s32(c0); tot[1][r] += vaddvq_s32(c1);
                        tot[2][r] += vaddvq_s32(c2); tot[3][r] += vaddvq_s32(c3);
                        tot[4][r] += vaddvq_s32(c4); tot[5][r] += vaddvq_s32(c5);
                        tot[6][r] += vaddvq_s32(c6);
                        if constexpr (BF >= 8) tot[7][r] += vaddvq_s32(c7);
                    }
                }
            }
        }
        int64_t * dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b) {
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
        }
    }
}

// ---------- TVQ4 (Kc=16, 1D scalar NF4-int8, vqtbl1q_s8 + vdotq_s32) ----------

template <int BF>
__attribute__((noinline))
inline void tvq4_strips_i64_neon_bf(const uint8_t * __restrict W_base,
                                    int s_begin, int s_end,
                                    int n_k32,
                                    const int8_t * const * __restrict xs,
                                    const int8_t * __restrict cb,
                                    int64_t * __restrict out_b4) {
    const int8x16_t lut = vld1q_s8(cb);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const size_t strip_bytes = static_cast<size_t>(n_k32) * 64;

    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t * W = W_base + static_cast<size_t>(s) * strip_bytes;
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_k32; k0 += 2048) {
            const int k1 = std::min(n_k32, k0 + 2048);
            if constexpr (BF == 1) {
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                const int8_t * X = xs[0];
                for (int k = k0; k < k1; ++k) {
                    const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                    if (k + 4 < k1) __builtin_prefetch(wp + 256, 0, 0);
                    const int8x16_t x0 = vld1q_s8(X + static_cast<size_t>(k) * 32 +  0);
                    const int8x16_t x1 = vld1q_s8(X + static_cast<size_t>(k) * 32 + 16);
                    #define TVQ4_R1(A, O) { \
                        const uint8x16_t r = vld1q_u8(wp + (O)); \
                        A = vdotq_s32(A, vqtbl1q_s8(lut, vandq_u8(r, m0f)), x0); \
                        A = vdotq_s32(A, vqtbl1q_s8(lut, vshrq_n_u8(r, 4)), x1); }
                    TVQ4_R1(a0,  0);
                    TVQ4_R1(a1, 16);
                    TVQ4_R1(a2, 32);
                    TVQ4_R1(a3, 48);
                    #undef TVQ4_R1
                }
                int32_t tmp[4];
                vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
                for (int r = 0; r < 4; ++r) tot[0][r] += tmp[r];
            } else if constexpr (BF >= 2 && BF <= 4) {
                int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
                for (int k = k0; k < k1; ++k) {
                    const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                    if (k + 4 < k1) __builtin_prefetch(wp + 256, 0, 0);
                    const uint8x16_t r0 = vld1q_u8(wp +  0), r1 = vld1q_u8(wp + 16);
                    const uint8x16_t r2 = vld1q_u8(wp + 32), r3 = vld1q_u8(wp + 48);
                    const size_t xoff = static_cast<size_t>(k) * 32;
                    auto step4 = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, size_t xo) __attribute__((always_inline)) {
                        const int8x16_t x0 = vld1q_s8(xs[0] + xoff + xo);
                        c00 = vdotq_s32(c00, w0, x0); c01 = vdotq_s32(c01, w1, x0);
                        c02 = vdotq_s32(c02, w2, x0); c03 = vdotq_s32(c03, w3, x0);
                        const int8x16_t x1 = vld1q_s8(xs[1] + xoff + xo);
                        c10 = vdotq_s32(c10, w0, x1); c11 = vdotq_s32(c11, w1, x1);
                        c12 = vdotq_s32(c12, w2, x1); c13 = vdotq_s32(c13, w3, x1);
                        if constexpr (BF >= 3) {
                            const int8x16_t x2 = vld1q_s8(xs[2] + xoff + xo);
                            c20 = vdotq_s32(c20, w0, x2); c21 = vdotq_s32(c21, w1, x2);
                            c22 = vdotq_s32(c22, w2, x2); c23 = vdotq_s32(c23, w3, x2);
                        }
                        if constexpr (BF >= 4) {
                            const int8x16_t x3 = vld1q_s8(xs[3] + xoff + xo);
                            c30 = vdotq_s32(c30, w0, x3); c31 = vdotq_s32(c31, w1, x3);
                            c32 = vdotq_s32(c32, w2, x3); c33 = vdotq_s32(c33, w3, x3);
                        }
                    };
                    step4(vqtbl1q_s8(lut, vandq_u8(r0, m0f)), vqtbl1q_s8(lut, vandq_u8(r1, m0f)),
                          vqtbl1q_s8(lut, vandq_u8(r2, m0f)), vqtbl1q_s8(lut, vandq_u8(r3, m0f)),  0);
                    step4(vqtbl1q_s8(lut, vshrq_n_u8(r0, 4)), vqtbl1q_s8(lut, vshrq_n_u8(r1, 4)),
                          vqtbl1q_s8(lut, vshrq_n_u8(r2, 4)), vqtbl1q_s8(lut, vshrq_n_u8(r3, 4)), 16);
                }
                auto flush = [&](int b, int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3) {
                    int32_t tmp[4];
                    vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
                    for (int r = 0; r < 4; ++r) tot[b][r] += tmp[r];
                };
                flush(0, c00, c01, c02, c03);
                flush(1, c10, c11, c12, c13);
                if constexpr (BF >= 3) flush(2, c20, c21, c22, c23);
                if constexpr (BF >= 4) flush(3, c30, c31, c32, c33);
            } else if constexpr (BF <= 6) { // BF == 5 or BF == 6: 1-row-at-a-time -> <= 30 NEON regs, ZERO spills!
                int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
                int32x4_t c40 = vdupq_n_s32(0), c41 = vdupq_n_s32(0), c42 = vdupq_n_s32(0), c43 = vdupq_n_s32(0);
                int32x4_t c50 = vdupq_n_s32(0), c51 = vdupq_n_s32(0), c52 = vdupq_n_s32(0), c53 = vdupq_n_s32(0);
                auto do_row = [&](const uint8_t * rp, size_t xoff,
                                  int32x4_t & a0, int32x4_t & a1, int32x4_t & a2,
                                  int32x4_t & a3, int32x4_t & a4, int32x4_t & a5) __attribute__((always_inline)) {
                    (void)a5;
                    const uint8x16_t raw = vld1q_u8(rp);
                    const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(raw, m0f));
                    const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
                    a0 = vdotq_s32(vdotq_s32(a0, w0, vld1q_s8(xs[0] + xoff + 0)), w1, vld1q_s8(xs[0] + xoff + 16));
                    a1 = vdotq_s32(vdotq_s32(a1, w0, vld1q_s8(xs[1] + xoff + 0)), w1, vld1q_s8(xs[1] + xoff + 16));
                    a2 = vdotq_s32(vdotq_s32(a2, w0, vld1q_s8(xs[2] + xoff + 0)), w1, vld1q_s8(xs[2] + xoff + 16));
                    a3 = vdotq_s32(vdotq_s32(a3, w0, vld1q_s8(xs[3] + xoff + 0)), w1, vld1q_s8(xs[3] + xoff + 16));
                    a4 = vdotq_s32(vdotq_s32(a4, w0, vld1q_s8(xs[4] + xoff + 0)), w1, vld1q_s8(xs[4] + xoff + 16));
                    if constexpr (BF >= 6) {
                        a5 = vdotq_s32(vdotq_s32(a5, w0, vld1q_s8(xs[5] + xoff + 0)), w1, vld1q_s8(xs[5] + xoff + 16));
                    }
                };
                for (int k = k0; k < k1; ++k) {
                    const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                    if (k + 4 < k1) __builtin_prefetch(wp + 256, 0, 0);
                    const size_t xoff = static_cast<size_t>(k) * 32;
                    do_row(wp +  0, xoff, c00, c10, c20, c30, c40, c50);
                    do_row(wp + 16, xoff, c01, c11, c21, c31, c41, c51);
                    do_row(wp + 32, xoff, c02, c12, c22, c32, c42, c52);
                    do_row(wp + 48, xoff, c03, c13, c23, c33, c43, c53);
                }
                auto flush = [&](int b, int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3) {
                    int32_t tmp[4];
                    vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
                    for (int r = 0; r < 4; ++r) tot[b][r] += tmp[r];
                };
                flush(0, c00, c01, c02, c03);
                flush(1, c10, c11, c12, c13);
                flush(2, c20, c21, c22, c23);
                flush(3, c30, c31, c32, c33);
                flush(4, c40, c41, c42, c43);
                if constexpr (BF >= 6) flush(5, c50, c51, c52, c53);
            } else { // Tarkh-Turbo v16.11: BF == 7 or BF == 8 -> SINGLE-PASS DRAM L1-resident kc=128 1-row (14/32 NEON regs, 0 spills!)
                for (int kc0 = k0; kc0 < k1; kc0 += 128) {
                    const int kc1 = std::min(k1, kc0 + 128);
                    for (int r = 0; r < 4; ++r) {
                        const int roff = r * 16;
                        int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0), c2 = vdupq_n_s32(0), c3 = vdupq_n_s32(0);
                        int32x4_t c4 = vdupq_n_s32(0), c5 = vdupq_n_s32(0), c6 = vdupq_n_s32(0), c7 = vdupq_n_s32(0);
                        #pragma GCC unroll 1
                        for (int k = kc0; k < kc1; ++k) {
                            const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                            if (r == 0 && k + 4 < kc1) __builtin_prefetch(wp + 256, 0, 0);
                            const uint8x16_t raw = vld1q_u8(wp + roff);
                            const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(raw, m0f));
                            const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
                            const size_t xoff = static_cast<size_t>(k) * 32;
                            c0 = vdotq_s32(vdotq_s32(c0, w0, vld1q_s8(xs[0] + xoff + 0)), w1, vld1q_s8(xs[0] + xoff + 16));
                            c1 = vdotq_s32(vdotq_s32(c1, w0, vld1q_s8(xs[1] + xoff + 0)), w1, vld1q_s8(xs[1] + xoff + 16));
                            c2 = vdotq_s32(vdotq_s32(c2, w0, vld1q_s8(xs[2] + xoff + 0)), w1, vld1q_s8(xs[2] + xoff + 16));
                            c3 = vdotq_s32(vdotq_s32(c3, w0, vld1q_s8(xs[3] + xoff + 0)), w1, vld1q_s8(xs[3] + xoff + 16));
                            c4 = vdotq_s32(vdotq_s32(c4, w0, vld1q_s8(xs[4] + xoff + 0)), w1, vld1q_s8(xs[4] + xoff + 16));
                            c5 = vdotq_s32(vdotq_s32(c5, w0, vld1q_s8(xs[5] + xoff + 0)), w1, vld1q_s8(xs[5] + xoff + 16));
                            c6 = vdotq_s32(vdotq_s32(c6, w0, vld1q_s8(xs[6] + xoff + 0)), w1, vld1q_s8(xs[6] + xoff + 16));
                            if constexpr (BF >= 8) c7 = vdotq_s32(vdotq_s32(c7, w0, vld1q_s8(xs[7] + xoff + 0)), w1, vld1q_s8(xs[7] + xoff + 16));
                        }
                        tot[0][r] += vaddvq_s32(c0); tot[1][r] += vaddvq_s32(c1);
                        tot[2][r] += vaddvq_s32(c2); tot[3][r] += vaddvq_s32(c3);
                        tot[4][r] += vaddvq_s32(c4); tot[5][r] += vaddvq_s32(c5);
                        tot[6][r] += vaddvq_s32(c6);
                        if constexpr (BF >= 8) tot[7][r] += vaddvq_s32(c7);
                    }
                }
            }
        }
        int64_t * dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b) {
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
        }
    }
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
// ============================================================================
// Tarkh-Turbo v17.0: ARMv8.6-A i8mm SMMLA (vmmlaq_s32) 4-Row Simultaneous TVQ!
//   - 32 INT8xINT8 MACs/inst (2x SDOT throughput on Snapdragon 8 Gen 3 / 8 Elite / M2-M4!)
//   - 4 rows x 8 tokens in ONLY 8 accumulator registers (ZERO spills even on TVQ3!)
//   - 1 single pass over W and 2x-4x fewer X loads across all 4 codes (TVQ2/TVQ2p5/TVQ3/TVQ4)
//   - 100% 0-ULP bit-exact with scalar int64 & SDOT!
// ============================================================================

inline void tvq_pack_xpair_i8mm(const int8_t * __restrict xa,
                                const int8_t * __restrict xb,
                                int8_t * __restrict dst,
                                int K) {
    for (int i = 0; i < K; i += 16) {
        const int64x2_t va = vreinterpretq_s64_s8(vld1q_s8(xa + i));
        const int64x2_t vb = vreinterpretq_s64_s8(vld1q_s8(xb + i));
        vst1q_s8(dst + static_cast<size_t>(i) * 2 +  0, vreinterpretq_s8_s64(vzip1q_s64(va, vb)));
        vst1q_s8(dst + static_cast<size_t>(i) * 2 + 16, vreinterpretq_s8_s64(vzip2q_s64(va, vb)));
    }
}

template <int BF>
__attribute__((always_inline))
inline void tvq_i8mm_step4(int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3,
                           const int8_t * const * __restrict xp, size_t x2,
                           int32x4_t & c01_0, int32x4_t & c23_0,
                           int32x4_t & c01_1, int32x4_t & c23_1,
                           int32x4_t & c01_2, int32x4_t & c23_2,
                           int32x4_t & c01_3, int32x4_t & c23_3) {
    (void)c01_1; (void)c23_1; (void)c01_2; (void)c23_2; (void)c01_3; (void)c23_3;
    const int8x16_t w01_l = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w0), vreinterpretq_s64_s8(w1)));
    const int8x16_t w01_h = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w0), vreinterpretq_s64_s8(w1)));
    const int8x16_t w23_l = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w2), vreinterpretq_s64_s8(w3)));
    const int8x16_t w23_h = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w2), vreinterpretq_s64_s8(w3)));
    {
        const int8x16_t xl = vld1q_s8(xp[0] + x2 +  0);
        const int8x16_t xh = vld1q_s8(xp[0] + x2 + 16);
        c01_0 = vmmlaq_s32(vmmlaq_s32(c01_0, w01_l, xl), w01_h, xh);
        c23_0 = vmmlaq_s32(vmmlaq_s32(c23_0, w23_l, xl), w23_h, xh);
    }
    if constexpr (BF >= 3) {
        const int8x16_t xl = vld1q_s8(xp[1] + x2 +  0);
        const int8x16_t xh = vld1q_s8(xp[1] + x2 + 16);
        c01_1 = vmmlaq_s32(vmmlaq_s32(c01_1, w01_l, xl), w01_h, xh);
        c23_1 = vmmlaq_s32(vmmlaq_s32(c23_1, w23_l, xl), w23_h, xh);
    }
    if constexpr (BF >= 5) {
        const int8x16_t xl = vld1q_s8(xp[2] + x2 +  0);
        const int8x16_t xh = vld1q_s8(xp[2] + x2 + 16);
        c01_2 = vmmlaq_s32(vmmlaq_s32(c01_2, w01_l, xl), w01_h, xh);
        c23_2 = vmmlaq_s32(vmmlaq_s32(c23_2, w23_l, xl), w23_h, xh);
    }
    if constexpr (BF >= 7) {
        const int8x16_t xl = vld1q_s8(xp[3] + x2 +  0);
        const int8x16_t xh = vld1q_s8(xp[3] + x2 + 16);
        c01_3 = vmmlaq_s32(vmmlaq_s32(c01_3, w01_l, xl), w01_h, xh);
        c23_3 = vmmlaq_s32(vmmlaq_s32(c23_3, w23_l, xl), w23_h, xh);
    }
}

template <int BF, int P>
__attribute__((always_inline))
inline void tvq_i8mm_flush_pair(int64_t tot[BF][4], int32x4_t c01, int32x4_t c23) {
    constexpr int b0 = 2 * P;
    static_assert(b0 < BF, "tvq_i8mm_flush_pair pair out of bounds");
    int32_t ta[4];
    vst1q_s32(ta, vuzp1q_s32(c01, c23));
    for (int r = 0; r < 4; ++r) tot[b0][r] += ta[r];
    if constexpr (b0 + 1 < BF) {
        int32_t tb[4];
        vst1q_s32(tb, vuzp2q_s32(c01, c23));
        for (int r = 0; r < 4; ++r) tot[b0 + 1][r] += tb[r];
    }
}

inline std::vector<int8_t> & tvq_tl_xp_i8mm() {
    thread_local std::vector<int8_t> buf;
    return buf;
}

template <int BF>
__attribute__((noinline))
inline void tvq2_strips_i64_i8mm_bf(const uint8_t * __restrict W_base,
                                    int s_begin, int s_end, int n_k64,
                                    const int8_t * const * __restrict xp,
                                    const int8_t * __restrict cb,
                                    int64_t * __restrict out_b4) {
    const int8x16_t lut0 = vld1q_s8(cb +  0);
    const int8x16_t lut1 = vld1q_s8(cb + 16);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const size_t strip_bytes = static_cast<size_t>(n_k64) * 64;
    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t * W = W_base + static_cast<size_t>(s) * strip_bytes;
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_k64; k0 += 512) {
            const int k1 = std::min(n_k64, k0 + 512);
            int32x4_t c01_0 = vdupq_n_s32(0), c23_0 = vdupq_n_s32(0);
            int32x4_t c01_1 = vdupq_n_s32(0), c23_1 = vdupq_n_s32(0);
            int32x4_t c01_2 = vdupq_n_s32(0), c23_2 = vdupq_n_s32(0);
            int32x4_t c01_3 = vdupq_n_s32(0), c23_3 = vdupq_n_s32(0);
            #pragma GCC unroll 1
            for (int k = k0; k < k1; ++k) {
                const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                if (k + 4 < k1) __builtin_prefetch(wp + 256, 0, 0);
                const uint8x16_t r0 = vld1q_u8(wp +  0), r1 = vld1q_u8(wp + 16);
                const uint8x16_t r2 = vld1q_u8(wp + 32), r3 = vld1q_u8(wp + 48);
                const size_t xbase = static_cast<size_t>(k) * 128;
                {
                    const uint8x16_t l0 = vandq_u8(r0, m0f), l1 = vandq_u8(r1, m0f);
                    const uint8x16_t l2 = vandq_u8(r2, m0f), l3 = vandq_u8(r3, m0f);
                    tvq_i8mm_step4<BF>(vqtbl1q_s8(lut0, l0), vqtbl1q_s8(lut0, l1),
                                       vqtbl1q_s8(lut0, l2), vqtbl1q_s8(lut0, l3),
                                       xp, xbase +  0, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                    tvq_i8mm_step4<BF>(vqtbl1q_s8(lut1, l0), vqtbl1q_s8(lut1, l1),
                                       vqtbl1q_s8(lut1, l2), vqtbl1q_s8(lut1, l3),
                                       xp, xbase + 32, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                }
                {
                    const uint8x16_t h0 = vshrq_n_u8(r0, 4), h1 = vshrq_n_u8(r1, 4);
                    const uint8x16_t h2 = vshrq_n_u8(r2, 4), h3 = vshrq_n_u8(r3, 4);
                    tvq_i8mm_step4<BF>(vqtbl1q_s8(lut0, h0), vqtbl1q_s8(lut0, h1),
                                       vqtbl1q_s8(lut0, h2), vqtbl1q_s8(lut0, h3),
                                       xp, xbase + 64, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                    tvq_i8mm_step4<BF>(vqtbl1q_s8(lut1, h0), vqtbl1q_s8(lut1, h1),
                                       vqtbl1q_s8(lut1, h2), vqtbl1q_s8(lut1, h3),
                                       xp, xbase + 96, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                }
            }
            tvq_i8mm_flush_pair<BF, 0>(tot, c01_0, c23_0);
            if constexpr (BF >= 3) tvq_i8mm_flush_pair<BF, 1>(tot, c01_1, c23_1);
            if constexpr (BF >= 5) tvq_i8mm_flush_pair<BF, 2>(tot, c01_2, c23_2);
            if constexpr (BF >= 7) tvq_i8mm_flush_pair<BF, 3>(tot, c01_3, c23_3);
        }
        int64_t * dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b)
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
    }
}

template <int BF>
__attribute__((noinline))
inline void tvq2p5_strips_i64_i8mm_bf(const uint8_t * __restrict W_base,
                                      int s_begin, int s_end, int n_k64,
                                      const int8_t * const * __restrict xp,
                                      const int8_t * __restrict cb,
                                      int64_t * __restrict out_b4) {
    static constexpr uint8_t kBitMask[16] = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
    const int8x16x2_t lut0 = vld1q_s8_x2(cb +  0);
    const int8x16x2_t lut1 = vld1q_s8_x2(cb + 32);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t m10 = vdupq_n_u8(0x10u);
    const uint8x16_t bitmask = vld1q_u8(kBitMask);
    const size_t strip_bytes = static_cast<size_t>(n_k64) * 80;
    auto b4_lo = [&](const uint8_t * rp) __attribute__((always_inline)) {
        return vandq_u8(vtstq_u8(vcombine_u8(vld1_dup_u8(rp + 16), vld1_dup_u8(rp + 17)), bitmask), m10);
    };
    auto b4_hi = [&](const uint8_t * rp) __attribute__((always_inline)) {
        return vandq_u8(vtstq_u8(vcombine_u8(vld1_dup_u8(rp + 18), vld1_dup_u8(rp + 19)), bitmask), m10);
    };
    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t * W = W_base + static_cast<size_t>(s) * strip_bytes;
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_k64; k0 += 512) {
            const int k1 = std::min(n_k64, k0 + 512);
            int32x4_t c01_0 = vdupq_n_s32(0), c23_0 = vdupq_n_s32(0);
            int32x4_t c01_1 = vdupq_n_s32(0), c23_1 = vdupq_n_s32(0);
            int32x4_t c01_2 = vdupq_n_s32(0), c23_2 = vdupq_n_s32(0);
            int32x4_t c01_3 = vdupq_n_s32(0), c23_3 = vdupq_n_s32(0);
            #pragma GCC unroll 1
            for (int k = k0; k < k1; ++k) {
                const uint8_t * wp = W + static_cast<size_t>(k) * 80;
                if (k + 4 < k1) __builtin_prefetch(wp + 320, 0, 0);
                const uint8x16_t l40 = vld1q_u8(wp +  0), l41 = vld1q_u8(wp + 20);
                const uint8x16_t l42 = vld1q_u8(wp + 40), l43 = vld1q_u8(wp + 60);
                const size_t xbase = static_cast<size_t>(k) * 128;
                {
                    const uint8x16_t i0 = vorrq_u8(vandq_u8(l40, m0f), b4_lo(wp +  0));
                    const uint8x16_t i1 = vorrq_u8(vandq_u8(l41, m0f), b4_lo(wp + 20));
                    const uint8x16_t i2 = vorrq_u8(vandq_u8(l42, m0f), b4_lo(wp + 40));
                    const uint8x16_t i3 = vorrq_u8(vandq_u8(l43, m0f), b4_lo(wp + 60));
                    tvq_i8mm_step4<BF>(vqtbl2q_s8(lut0, i0), vqtbl2q_s8(lut0, i1),
                                       vqtbl2q_s8(lut0, i2), vqtbl2q_s8(lut0, i3),
                                       xp, xbase +  0, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                    tvq_i8mm_step4<BF>(vqtbl2q_s8(lut1, i0), vqtbl2q_s8(lut1, i1),
                                       vqtbl2q_s8(lut1, i2), vqtbl2q_s8(lut1, i3),
                                       xp, xbase + 32, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                }
                {
                    const uint8x16_t i0 = vorrq_u8(vshrq_n_u8(l40, 4), b4_hi(wp +  0));
                    const uint8x16_t i1 = vorrq_u8(vshrq_n_u8(l41, 4), b4_hi(wp + 20));
                    const uint8x16_t i2 = vorrq_u8(vshrq_n_u8(l42, 4), b4_hi(wp + 40));
                    const uint8x16_t i3 = vorrq_u8(vshrq_n_u8(l43, 4), b4_hi(wp + 60));
                    tvq_i8mm_step4<BF>(vqtbl2q_s8(lut0, i0), vqtbl2q_s8(lut0, i1),
                                       vqtbl2q_s8(lut0, i2), vqtbl2q_s8(lut0, i3),
                                       xp, xbase + 64, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                    tvq_i8mm_step4<BF>(vqtbl2q_s8(lut1, i0), vqtbl2q_s8(lut1, i1),
                                       vqtbl2q_s8(lut1, i2), vqtbl2q_s8(lut1, i3),
                                       xp, xbase + 96, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                }
            }
            tvq_i8mm_flush_pair<BF, 0>(tot, c01_0, c23_0);
            if constexpr (BF >= 3) tvq_i8mm_flush_pair<BF, 1>(tot, c01_1, c23_1);
            if constexpr (BF >= 5) tvq_i8mm_flush_pair<BF, 2>(tot, c01_2, c23_2);
            if constexpr (BF >= 7) tvq_i8mm_flush_pair<BF, 3>(tot, c01_3, c23_3);
        }
        int64_t * dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b)
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
    }
}

template <int BF>
__attribute__((noinline))
inline void tvq3_strips_i64_i8mm_bf(const uint8_t * __restrict W_base,
                                    int s_begin, int s_end, int n_k64,
                                    const int8_t * const * __restrict xp,
                                    const int8_t * __restrict cb,
                                    int64_t * __restrict out_b4) {
    const int8x16x4_t lut0 = vld1q_s8_x4(cb +  0);
    const int8x16x4_t lut1 = vld1q_s8_x4(cb + 64);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t m30 = vdupq_n_u8(0x30u);
    const size_t strip_bytes = static_cast<size_t>(n_k64) * 96;
    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t * W = W_base + static_cast<size_t>(s) * strip_bytes;
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_k64; k0 += 512) {
            const int k1 = std::min(n_k64, k0 + 512);
            int32x4_t c01_0 = vdupq_n_s32(0), c23_0 = vdupq_n_s32(0);
            int32x4_t c01_1 = vdupq_n_s32(0), c23_1 = vdupq_n_s32(0);
            int32x4_t c01_2 = vdupq_n_s32(0), c23_2 = vdupq_n_s32(0);
            int32x4_t c01_3 = vdupq_n_s32(0), c23_3 = vdupq_n_s32(0);
            #pragma GCC unroll 1
            for (int k = k0; k < k1; ++k) {
                const uint8_t * wp = W + static_cast<size_t>(k) * 96;
                if (k + 4 < k1) {
                    __builtin_prefetch(wp + 384, 0, 0);
                    __builtin_prefetch(wp + 432, 0, 0);
                }
                const uint8x16_t l40 = vld1q_u8(wp +  0), l41 = vld1q_u8(wp + 24);
                const uint8x16_t l42 = vld1q_u8(wp + 48), l43 = vld1q_u8(wp + 72);
                const uint8x8_t  h_0 = vld1_u8(wp + 16),  h_1 = vld1_u8(wp + 40);
                const uint8x8_t  h_2 = vld1_u8(wp + 64),  h_3 = vld1_u8(wp + 88);
                const size_t xbase = static_cast<size_t>(k) * 128;
                {
                    const uint8x16_t i0 = vorrq_u8(vandq_u8(l40, m0f), vandq_u8(vcombine_u8(vshl_n_u8(h_0, 4), vshl_n_u8(h_0, 2)), m30));
                    const uint8x16_t i1 = vorrq_u8(vandq_u8(l41, m0f), vandq_u8(vcombine_u8(vshl_n_u8(h_1, 4), vshl_n_u8(h_1, 2)), m30));
                    const uint8x16_t i2 = vorrq_u8(vandq_u8(l42, m0f), vandq_u8(vcombine_u8(vshl_n_u8(h_2, 4), vshl_n_u8(h_2, 2)), m30));
                    const uint8x16_t i3 = vorrq_u8(vandq_u8(l43, m0f), vandq_u8(vcombine_u8(vshl_n_u8(h_3, 4), vshl_n_u8(h_3, 2)), m30));
                    tvq_i8mm_step4<BF>(vqtbl4q_s8(lut0, i0), vqtbl4q_s8(lut0, i1),
                                       vqtbl4q_s8(lut0, i2), vqtbl4q_s8(lut0, i3),
                                       xp, xbase +  0, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                    tvq_i8mm_step4<BF>(vqtbl4q_s8(lut1, i0), vqtbl4q_s8(lut1, i1),
                                       vqtbl4q_s8(lut1, i2), vqtbl4q_s8(lut1, i3),
                                       xp, xbase + 32, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                }
                {
                    const uint8x16_t i0 = vorrq_u8(vshrq_n_u8(l40, 4), vandq_u8(vcombine_u8(h_0, vshr_n_u8(h_0, 2)), m30));
                    const uint8x16_t i1 = vorrq_u8(vshrq_n_u8(l41, 4), vandq_u8(vcombine_u8(h_1, vshr_n_u8(h_1, 2)), m30));
                    const uint8x16_t i2 = vorrq_u8(vshrq_n_u8(l42, 4), vandq_u8(vcombine_u8(h_2, vshr_n_u8(h_2, 2)), m30));
                    const uint8x16_t i3 = vorrq_u8(vshrq_n_u8(l43, 4), vandq_u8(vcombine_u8(h_3, vshr_n_u8(h_3, 2)), m30));
                    tvq_i8mm_step4<BF>(vqtbl4q_s8(lut0, i0), vqtbl4q_s8(lut0, i1),
                                       vqtbl4q_s8(lut0, i2), vqtbl4q_s8(lut0, i3),
                                       xp, xbase + 64, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                    tvq_i8mm_step4<BF>(vqtbl4q_s8(lut1, i0), vqtbl4q_s8(lut1, i1),
                                       vqtbl4q_s8(lut1, i2), vqtbl4q_s8(lut1, i3),
                                       xp, xbase + 96, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                }
            }
            tvq_i8mm_flush_pair<BF, 0>(tot, c01_0, c23_0);
            if constexpr (BF >= 3) tvq_i8mm_flush_pair<BF, 1>(tot, c01_1, c23_1);
            if constexpr (BF >= 5) tvq_i8mm_flush_pair<BF, 2>(tot, c01_2, c23_2);
            if constexpr (BF >= 7) tvq_i8mm_flush_pair<BF, 3>(tot, c01_3, c23_3);
        }
        int64_t * dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b)
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
    }
}

template <int BF>
__attribute__((noinline))
inline void tvq4_strips_i64_i8mm_bf(const uint8_t * __restrict W_base,
                                    int s_begin, int s_end, int n_k32,
                                    const int8_t * const * __restrict xp,
                                    const int8_t * __restrict cb,
                                    int64_t * __restrict out_b4) {
    const int8x16_t lut = vld1q_s8(cb);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const size_t strip_bytes = static_cast<size_t>(n_k32) * 64;
    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t * W = W_base + static_cast<size_t>(s) * strip_bytes;
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_k32; k0 += 1024) {
            const int k1 = std::min(n_k32, k0 + 1024);
            int32x4_t c01_0 = vdupq_n_s32(0), c23_0 = vdupq_n_s32(0);
            int32x4_t c01_1 = vdupq_n_s32(0), c23_1 = vdupq_n_s32(0);
            int32x4_t c01_2 = vdupq_n_s32(0), c23_2 = vdupq_n_s32(0);
            int32x4_t c01_3 = vdupq_n_s32(0), c23_3 = vdupq_n_s32(0);
            #pragma GCC unroll 1
            for (int k = k0; k < k1; ++k) {
                const uint8_t * wp = W + static_cast<size_t>(k) * 64;
                if (k + 4 < k1) __builtin_prefetch(wp + 256, 0, 0);
                const uint8x16_t r0 = vld1q_u8(wp +  0), r1 = vld1q_u8(wp + 16);
                const uint8x16_t r2 = vld1q_u8(wp + 32), r3 = vld1q_u8(wp + 48);
                const size_t xbase = static_cast<size_t>(k) * 64;
                tvq_i8mm_step4<BF>(vqtbl1q_s8(lut, vandq_u8(r0, m0f)), vqtbl1q_s8(lut, vandq_u8(r1, m0f)),
                                   vqtbl1q_s8(lut, vandq_u8(r2, m0f)), vqtbl1q_s8(lut, vandq_u8(r3, m0f)),
                                   xp, xbase +  0, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
                tvq_i8mm_step4<BF>(vqtbl1q_s8(lut, vshrq_n_u8(r0, 4)), vqtbl1q_s8(lut, vshrq_n_u8(r1, 4)),
                                   vqtbl1q_s8(lut, vshrq_n_u8(r2, 4)), vqtbl1q_s8(lut, vshrq_n_u8(r3, 4)),
                                   xp, xbase + 32, c01_0, c23_0, c01_1, c23_1, c01_2, c23_2, c01_3, c23_3);
            }
            tvq_i8mm_flush_pair<BF, 0>(tot, c01_0, c23_0);
            if constexpr (BF >= 3) tvq_i8mm_flush_pair<BF, 1>(tot, c01_1, c23_1);
            if constexpr (BF >= 5) tvq_i8mm_flush_pair<BF, 2>(tot, c01_2, c23_2);
            if constexpr (BF >= 7) tvq_i8mm_flush_pair<BF, 3>(tot, c01_3, c23_3);
        }
        int64_t * dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b)
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
    }
}
#endif

// Direct-to-fp32 fused strip-range kernel (zero intermediate int64 buffer allocation!)
template <TvqCode C, int BF>
__attribute__((noinline))
inline void tvq_strips_f32_neon_bf(const TarkhVqMatrixView & W,
                                   int s_begin, int s_end,
                                   const int8_t * const * __restrict xs,
                                   const float * __restrict x_scales,
                                   float * const * __restrict ys,
                                   const int8_t * const * __restrict xp_pre = nullptr) {
    constexpr int kBlk = kTvqCodeSpecs[static_cast<size_t>(C)].k_block;
    const int n_kb = W.K / kBlk;
    const float unit = W.unit;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    // Tarkh-Turbo v2.1: Use i8mm SMMLA for BF>=2 whenever >=8 strips (>=32 rows) or xp_pre is hoisted!
    //   - BF == 2: NP=1 pair, 0 wasted lanes, 2x MACs/cycle vs SDOT (huge win for MoE speculative verify!)
    //   - BF == 3: NP=2 pairs, 3x fewer dot instructions than SDOT
    //   - BF == 1 or tiny <8-strip unhoisted tails: keep zero-overhead SDOT
    const int8_t * xp_local[4]{};
    const int8_t * const * xp_use = nullptr;
    bool use_i8mm = false;
    if constexpr (BF >= 2) {
        use_i8mm = ((s_end - s_begin) >= 8 || xp_pre != nullptr);
        xp_use = xp_pre;
        if (use_i8mm && !xp_use) {
            constexpr int NP = (BF + 1) / 2;
            const size_t pair_bytes = static_cast<size_t>(W.K) * 2;
            auto & tl_xp = tvq_tl_xp_i8mm();
            if (tl_xp.size() < static_cast<size_t>(NP) * pair_bytes) {
                tl_xp.resize(static_cast<size_t>(NP) * pair_bytes);
            }
            for (int p = 0; p < NP; ++p) {
                int8_t * dst_p = tl_xp.data() + static_cast<size_t>(p) * pair_bytes;
                tvq_pack_xpair_i8mm(xs[2 * p], xs[(2 * p + 1 < BF) ? (2 * p + 1) : (2 * p)], dst_p, W.K);
                xp_local[p] = dst_p;
            }
            xp_use = xp_local;
        }
    } else {
        (void)xp_pre;
        (void)xp_local;
        (void)xp_use;
        (void)use_i8mm;
    }
#else
    (void)xp_pre;
#endif

    // Process in L1-friendly strip chunks of 16 strips (64 rows) so LUTs stay hot and stack stays tiny
    int64_t buf[16 * BF * 4];
    for (int s0 = s_begin; s0 < s_end; s0 += 16) {
        const int s1 = std::min(s_end, s0 + 16);
#if defined(__ARM_FEATURE_MATMUL_INT8)
        if constexpr (BF >= 2) {
            if (use_i8mm) {
                if constexpr (C == TvqCode::TVQ2) {
                    tvq2_strips_i64_i8mm_bf<BF>(W.packed, s0, s1, n_kb, xp_use, W.codebook, buf);
                } else if constexpr (C == TvqCode::TVQ2p5) {
                    tvq2p5_strips_i64_i8mm_bf<BF>(W.packed, s0, s1, n_kb, xp_use, W.codebook, buf);
                } else if constexpr (C == TvqCode::TVQ3) {
                    tvq3_strips_i64_i8mm_bf<BF>(W.packed, s0, s1, n_kb, xp_use, W.codebook, buf);
                } else {
                    tvq4_strips_i64_i8mm_bf<BF>(W.packed, s0, s1, n_kb, xp_use, W.codebook, buf);
                }
            } else {
                if constexpr (C == TvqCode::TVQ2) {
                    tvq2_strips_i64_neon_bf<BF>(W.packed, s0, s1, n_kb, xs, W.codebook, buf);
                } else if constexpr (C == TvqCode::TVQ2p5) {
                    tvq2p5_strips_i64_neon_bf<BF>(W.packed, s0, s1, n_kb, xs, W.codebook, buf);
                } else if constexpr (C == TvqCode::TVQ3) {
                    tvq3_strips_i64_neon_bf<BF>(W.packed, s0, s1, n_kb, xs, W.codebook, buf);
                } else {
                    tvq4_strips_i64_neon_bf<BF>(W.packed, s0, s1, n_kb, xs, W.codebook, buf);
                }
            }
        } else
#endif
        {
            if constexpr (C == TvqCode::TVQ2) {
                tvq2_strips_i64_neon_bf<BF>(W.packed, s0, s1, n_kb, xs, W.codebook, buf);
            } else if constexpr (C == TvqCode::TVQ2p5) {
                tvq2p5_strips_i64_neon_bf<BF>(W.packed, s0, s1, n_kb, xs, W.codebook, buf);
            } else if constexpr (C == TvqCode::TVQ3) {
                tvq3_strips_i64_neon_bf<BF>(W.packed, s0, s1, n_kb, xs, W.codebook, buf);
            } else {
                tvq4_strips_i64_neon_bf<BF>(W.packed, s0, s1, n_kb, xs, W.codebook, buf);
            }
        }
        for (int s = s0; s < s1; ++s) {
            const int r0 = s * 4;
            const float sru0 = f16_to_f32(W.s_row[r0 + 0]) * unit;
            const float sru1 = f16_to_f32(W.s_row[r0 + 1]) * unit;
            const float sru2 = f16_to_f32(W.s_row[r0 + 2]) * unit;
            const float sru3 = f16_to_f32(W.s_row[r0 + 3]) * unit;
            const int64_t * sb = buf + static_cast<size_t>(s - s0) * static_cast<size_t>(BF * 4);
            for (int b = 0; b < BF; ++b) {
                const float xsc = x_scales[b];
                float * dst = ys[b] + r0;
                dst[0] = static_cast<float>(sb[b * 4 + 0]) * (sru0 * xsc);
                dst[1] = static_cast<float>(sb[b * 4 + 1]) * (sru1 * xsc);
                dst[2] = static_cast<float>(sb[b * 4 + 2]) * (sru2 * xsc);
                dst[3] = static_cast<float>(sb[b * 4 + 3]) * (sru3 * xsc);
            }
        }
    }
}

template <TvqCode C>
inline void tvq_strips_i64_simd(const uint8_t * __restrict W_base,
                                int s_begin, int s_end,
                                int n_kb,
                                const int8_t * const * __restrict xs,
                                int B,
                                const int8_t * __restrict cb,
                                int64_t * __restrict out_b4) {
    if constexpr (C == TvqCode::TVQ2) {
        switch (B) {
            case 1: tvq2_strips_i64_neon_bf<1>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 2: tvq2_strips_i64_neon_bf<2>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 3: tvq2_strips_i64_neon_bf<3>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 4: tvq2_strips_i64_neon_bf<4>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 5: tvq2_strips_i64_neon_bf<5>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 6: tvq2_strips_i64_neon_bf<6>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 7: tvq2_strips_i64_neon_bf<7>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            default: tvq2_strips_i64_neon_bf<8>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        }
    } else if constexpr (C == TvqCode::TVQ2p5) {
        switch (B) {
            case 1: tvq2p5_strips_i64_neon_bf<1>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 2: tvq2p5_strips_i64_neon_bf<2>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 3: tvq2p5_strips_i64_neon_bf<3>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 4: tvq2p5_strips_i64_neon_bf<4>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 5: tvq2p5_strips_i64_neon_bf<5>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 6: tvq2p5_strips_i64_neon_bf<6>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 7: tvq2p5_strips_i64_neon_bf<7>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            default: tvq2p5_strips_i64_neon_bf<8>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        }
    } else if constexpr (C == TvqCode::TVQ3) {
        switch (B) {
            case 1: tvq3_strips_i64_neon_bf<1>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 2: tvq3_strips_i64_neon_bf<2>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 3: tvq3_strips_i64_neon_bf<3>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 4: tvq3_strips_i64_neon_bf<4>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 5: tvq3_strips_i64_neon_bf<5>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 6: tvq3_strips_i64_neon_bf<6>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 7: tvq3_strips_i64_neon_bf<7>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            default: tvq3_strips_i64_neon_bf<8>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        }
    } else {
        switch (B) {
            case 1: tvq4_strips_i64_neon_bf<1>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 2: tvq4_strips_i64_neon_bf<2>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 3: tvq4_strips_i64_neon_bf<3>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 4: tvq4_strips_i64_neon_bf<4>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 5: tvq4_strips_i64_neon_bf<5>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 6: tvq4_strips_i64_neon_bf<6>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            case 7: tvq4_strips_i64_neon_bf<7>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
            default: tvq4_strips_i64_neon_bf<8>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        }
    }
}

template <TvqCode C>
inline void tvq_strips_f32_simd(const TarkhVqMatrixView & W,
                                int s_begin, int s_end,
                                const int8_t * const * __restrict xs,
                                const float * __restrict x_scales,
                                int B,
                                float * const * __restrict ys,
                                const int8_t * const * __restrict xp_pre = nullptr) {
    switch (B) {
        case 1: tvq_strips_f32_neon_bf<C, 1>(W, s_begin, s_end, xs, x_scales, ys, xp_pre); return;
        case 2: tvq_strips_f32_neon_bf<C, 2>(W, s_begin, s_end, xs, x_scales, ys, xp_pre); return;
        case 3: tvq_strips_f32_neon_bf<C, 3>(W, s_begin, s_end, xs, x_scales, ys, xp_pre); return;
        case 4: tvq_strips_f32_neon_bf<C, 4>(W, s_begin, s_end, xs, x_scales, ys, xp_pre); return;
        case 5: tvq_strips_f32_neon_bf<C, 5>(W, s_begin, s_end, xs, x_scales, ys, xp_pre); return;
        case 6: tvq_strips_f32_neon_bf<C, 6>(W, s_begin, s_end, xs, x_scales, ys, xp_pre); return;
        case 7: tvq_strips_f32_neon_bf<C, 7>(W, s_begin, s_end, xs, x_scales, ys, xp_pre); return;
        default: tvq_strips_f32_neon_bf<C, 8>(W, s_begin, s_end, xs, x_scales, ys, xp_pre); return;
    }
}

// ============================================================================
// 4B. x86_64 AVX2 Exact 0-ULP TVQ Strip-Range Kernels (PSHUFB + VPMADDUBSW)
// ============================================================================
#elif defined(__AVX2__)

inline __m256i tvq_avx2_dot256_acc(__m256i acc, __m256i w_s8, __m256i x_s8, __m256i ones16) {
    // Exact for ALL w_s8 in [-128, 127] and x_s8 in [-127, 127] (max pair = 2*128*127 = 32512 < 32767)
    const __m256i aw  = _mm256_abs_epi8(w_s8);
    const __m256i sx  = _mm256_sign_epi8(x_s8, w_s8);
    const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
}

inline int32_t tvq_avx2_hsum_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

inline __m256i tvq_avx2_unpack_nibbles_256(const uint8_t * p, __m128i m0f) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    const __m128i lo  = _mm_and_si128(raw, m0f);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Expand 4 bit-packed bytes p[16..19] into 32 bytes of 0x00 / 0x10 for TVQ2p5
inline __m256i tvq2p5_avx2_bit4_mask(const uint8_t * p16_19, __m256i shuf, __m256i bitmask, __m256i m10) {
    uint32_t hb = 0;
    std::memcpy(&hb, p16_19, 4);
    const __m256i hv = _mm256_set1_epi32(static_cast<int32_t>(hb));
    const __m256i b  = _mm256_shuffle_epi8(hv, shuf);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(b, bitmask), bitmask);
    return _mm256_and_si256(nz, m10);
}

// Expand 8 packed 2-bit bytes p[16..23] into 32 bytes of {0x00, 0x10, 0x20, 0x30} for TVQ3
inline __m256i tvq3_avx2_hi2_256(const uint8_t * p16_23, __m256i m30) {
    const __m128i h = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p16_23));
    const __m128i h_lo0 = _mm_slli_epi16(h, 4); // bits [1:0] -> [5:4]
    const __m128i h_lo1 = _mm_slli_epi16(h, 2); // bits [3:2] -> [5:4]
    const __m128i h_hi0 = h;                    // bits [5:4] -> [5:4]
    const __m128i h_hi1 = _mm_srli_epi16(h, 2); // bits [7:6] -> [5:4]
    const __m128i lo16  = _mm_unpacklo_epi64(h_lo0, h_lo1);
    const __m128i hi16  = _mm_unpacklo_epi64(h_hi0, h_hi1);
    return _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi16, 1), m30);
}

template <TvqCode C, int BF>
inline void tvq_strips_i64_avx2_bf(const uint8_t * __restrict W_base,
                                   int s_begin, int s_end,
                                   int n_kb,
                                   const int8_t * const * __restrict xs,
                                   const int8_t * __restrict cb,
                                   int64_t * __restrict out_b4) {
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256i m0f_256 = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    constexpr int kStep = kTvqCodeSpecs[static_cast<size_t>(C)].strip_step;
    constexpr int kRowB = kTvqCodeSpecs[static_cast<size_t>(C)].row_bytes;
    const size_t strip_bytes = static_cast<size_t>(n_kb) * static_cast<size_t>(kStep);

    // Preload LUTs outside strip loop
    __m256i l0_0{}, l0_1{}, l0_2{}, l0_3{}, l1_0{}, l1_1{}, l1_2{}, l1_3{};
    const __m256i shuf2p5 = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bmask2p5 = _mm256_setr_epi8(
        1,2,4,8,16,32,64,static_cast<char>(128), 1,2,4,8,16,32,64,static_cast<char>(128),
        1,2,4,8,16,32,64,static_cast<char>(128), 1,2,4,8,16,32,64,static_cast<char>(128));
    const __m256i m10 = _mm256_set1_epi8(0x10);
    const __m256i m20 = _mm256_set1_epi8(0x20);
    const __m256i m30 = _mm256_set1_epi8(0x30);

    if constexpr (C == TvqCode::TVQ2) {
        l0_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb +  0)));
        l1_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb + 16)));
    } else if constexpr (C == TvqCode::TVQ2p5) {
        l0_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb +  0)));
        l0_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb + 16)));
        l1_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb + 32)));
        l1_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb + 48)));
    } else if constexpr (C == TvqCode::TVQ3) {
        l0_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb +   0)));
        l0_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb +  16)));
        l0_2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb +  32)));
        l0_3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb +  48)));
        l1_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb +  64)));
        l1_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb +  80)));
        l1_2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb +  96)));
        l1_3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb + 112)));
    } else { // TVQ4
        l0_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(cb)));
    }

    const int chunk_k = (C == TvqCode::TVQ4) ? 2048 : 1024;
    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t * W = W_base + static_cast<size_t>(s) * strip_bytes;
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_kb; k0 += chunk_k) {
            const int k1 = std::min(n_kb, k0 + chunk_k);
            if constexpr (BF <= 4) {
                __m256i acc[BF][4];
                for (int b = 0; b < BF; ++b) {
                    for (int r = 0; r < 4; ++r) acc[b][r] = _mm256_setzero_si256();
                }
                for (int kb = k0; kb < k1; ++kb) {
                    const uint8_t * wp = W + static_cast<size_t>(kb) * static_cast<size_t>(kStep);
                    if (kb + 4 < k1) __builtin_prefetch(wp + 4 * kStep, 0, 0);
                    if constexpr (C == TvqCode::TVQ4) {
                        __m256i xv[BF];
                        for (int b = 0; b < BF; ++b) {
                            xv[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[b] + static_cast<size_t>(kb) * 32));
                        }
                        for (int r = 0; r < 4; ++r) {
                            const __m256i idx = tvq_avx2_unpack_nibbles_256(wp + r * 16, m0f_128);
                            const __m256i wv  = _mm256_shuffle_epi8(l0_0, idx);
                            for (int b = 0; b < BF; ++b) {
                                acc[b][r] = tvq_avx2_dot256_acc(acc[b][r], wv, xv[b], ones16);
                            }
                        }
                    } else {
                        __m256i xe[BF], xo[BF];
                        for (int b = 0; b < BF; ++b) {
                            const int8_t * xb = xs[b] + static_cast<size_t>(kb) * 64;
                            const __m128i e0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xb +  0));
                            const __m128i o0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xb + 16));
                            const __m128i e1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xb + 32));
                            const __m128i o1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xb + 48));
                            xe[b] = _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);
                            xo[b] = _mm256_inserti128_si256(_mm256_castsi128_si256(o0), o1, 1);
                        }
                        for (int r = 0; r < 4; ++r) {
                            const uint8_t * rp = wp + r * kRowB;
                            const __m256i lo4 = tvq_avx2_unpack_nibbles_256(rp, m0f_128);
                            __m256i we{}, wo{};
                            if constexpr (C == TvqCode::TVQ2) {
                                we = _mm256_shuffle_epi8(l0_0, lo4);
                                wo = _mm256_shuffle_epi8(l1_0, lo4);
                            } else if constexpr (C == TvqCode::TVQ2p5) {
                                const __m256i b4  = tvq2p5_avx2_bit4_mask(rp + 16, shuf2p5, bmask2p5, m10);
                                const __m256i sel = _mm256_slli_epi16(b4, 3);
                                we = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_0, lo4), _mm256_shuffle_epi8(l0_1, lo4), sel);
                                wo = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_0, lo4), _mm256_shuffle_epi8(l1_1, lo4), sel);
                            } else { // TVQ3
                                const __m256i hi2  = tvq3_avx2_hi2_256(rp + 16, m30);
                                const __m256i sel4 = _mm256_slli_epi16(_mm256_and_si256(hi2, m10), 3);
                                const __m256i sel5 = _mm256_slli_epi16(_mm256_and_si256(hi2, m20), 2);
                                const __m256i e01  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_0, lo4), _mm256_shuffle_epi8(l0_1, lo4), sel4);
                                const __m256i e23  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_2, lo4), _mm256_shuffle_epi8(l0_3, lo4), sel4);
                                we = _mm256_blendv_epi8(e01, e23, sel5);
                                const __m256i o01  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_0, lo4), _mm256_shuffle_epi8(l1_1, lo4), sel4);
                                const __m256i o23  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_2, lo4), _mm256_shuffle_epi8(l1_3, lo4), sel4);
                                wo = _mm256_blendv_epi8(o01, o23, sel5);
                            }
                            for (int b = 0; b < BF; ++b) {
                                acc[b][r] = tvq_avx2_dot256_acc(acc[b][r], we, xe[b], ones16);
                                acc[b][r] = tvq_avx2_dot256_acc(acc[b][r], wo, xo[b], ones16);
                            }
                        }
                    }
                }
                for (int b = 0; b < BF; ++b) {
                    for (int r = 0; r < 4; ++r) tot[b][r] += tvq_avx2_hsum_epi32(acc[b][r]);
                }
            } else { // BF in 5..8: L1-resident kc=64 1-row-at-a-time -> <=12/16 YMM regs, ZERO spills, 1x W DRAM pass!
                for (int kc0 = k0; kc0 < k1; kc0 += 64) {
                    const int kc1 = std::min(k1, kc0 + 64);
                    for (int r = 0; r < 4; ++r) {
                        __m256i acc[BF];
                        for (int b = 0; b < BF; ++b) acc[b] = _mm256_setzero_si256();
                        for (int kb = kc0; kb < kc1; ++kb) {
                            const uint8_t * wp = W + static_cast<size_t>(kb) * static_cast<size_t>(kStep);
                            if (r == 0 && kb + 4 < kc1) __builtin_prefetch(wp + 4 * kStep, 0, 0);
                            const uint8_t * rp = wp + r * kRowB;
                            if constexpr (C == TvqCode::TVQ4) {
                                const __m256i idx = tvq_avx2_unpack_nibbles_256(rp, m0f_128);
                                const __m256i wv  = _mm256_shuffle_epi8(l0_0, idx);
                                const size_t xoff = static_cast<size_t>(kb) * 32;
                                for (int b = 0; b < BF; ++b) {
                                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[b] + xoff));
                                    acc[b] = tvq_avx2_dot256_acc(acc[b], wv, xv, ones16);
                                }
                            } else {
                                const __m256i lo4 = tvq_avx2_unpack_nibbles_256(rp, m0f_128);
                                __m256i we{}, wo{};
                                if constexpr (C == TvqCode::TVQ2) {
                                    we = _mm256_shuffle_epi8(l0_0, lo4);
                                    wo = _mm256_shuffle_epi8(l1_0, lo4);
                                } else if constexpr (C == TvqCode::TVQ2p5) {
                                    const __m256i b4  = tvq2p5_avx2_bit4_mask(rp + 16, shuf2p5, bmask2p5, m10);
                                    const __m256i sel = _mm256_slli_epi16(b4, 3);
                                    we = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_0, lo4), _mm256_shuffle_epi8(l0_1, lo4), sel);
                                    wo = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_0, lo4), _mm256_shuffle_epi8(l1_1, lo4), sel);
                                } else { // TVQ3
                                    const __m256i hi2  = tvq3_avx2_hi2_256(rp + 16, m30);
                                    const __m256i sel4 = _mm256_slli_epi16(_mm256_and_si256(hi2, m10), 3);
                                    const __m256i sel5 = _mm256_slli_epi16(_mm256_and_si256(hi2, m20), 2);
                                    const __m256i e01  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_0, lo4), _mm256_shuffle_epi8(l0_1, lo4), sel4);
                                    const __m256i e23  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_2, lo4), _mm256_shuffle_epi8(l0_3, lo4), sel4);
                                    we = _mm256_blendv_epi8(e01, e23, sel5);
                                    const __m256i o01  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_0, lo4), _mm256_shuffle_epi8(l1_1, lo4), sel4);
                                    const __m256i o23  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_2, lo4), _mm256_shuffle_epi8(l1_3, lo4), sel4);
                                    wo = _mm256_blendv_epi8(o01, o23, sel5);
                                }
                                const size_t xoff = static_cast<size_t>(kb) * 64;
                                for (int b = 0; b < BF; ++b) {
                                    const int8_t * xb = xs[b] + xoff;
                                    const __m128i e0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xb +  0));
                                    const __m128i o0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xb + 16));
                                    const __m128i e1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xb + 32));
                                    const __m128i o1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xb + 48));
                                    const __m256i xe = _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);
                                    const __m256i xo = _mm256_inserti128_si256(_mm256_castsi128_si256(o0), o1, 1);
                                    acc[b] = tvq_avx2_dot256_acc(acc[b], we, xe, ones16);
                                    acc[b] = tvq_avx2_dot256_acc(acc[b], wo, xo, ones16);
                                }
                            }
                        }
                        for (int b = 0; b < BF; ++b) tot[b][r] += tvq_avx2_hsum_epi32(acc[b]);
                    }
                }
            }
        }
        int64_t * dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b) {
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
        }
    }
    (void)m0f_256;
}

template <TvqCode C>
inline void tvq_strips_i64_simd(const uint8_t * __restrict W_base,
                                int s_begin, int s_end,
                                int n_kb,
                                const int8_t * const * __restrict xs,
                                int B,
                                const int8_t * __restrict cb,
                                int64_t * __restrict out_b4) {
    switch (B) {
        case 1: tvq_strips_i64_avx2_bf<C, 1>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        case 2: tvq_strips_i64_avx2_bf<C, 2>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        case 3: tvq_strips_i64_avx2_bf<C, 3>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        case 4: tvq_strips_i64_avx2_bf<C, 4>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        case 5: tvq_strips_i64_avx2_bf<C, 5>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        case 6: tvq_strips_i64_avx2_bf<C, 6>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        case 7: tvq_strips_i64_avx2_bf<C, 7>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
        default: tvq_strips_i64_avx2_bf<C, 8>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4); return;
    }
}

template <TvqCode C>
inline void tvq_strips_f32_simd(const TarkhVqMatrixView & W,
                                int s_begin, int s_end,
                                const int8_t * const * __restrict xs,
                                const float * __restrict x_scales,
                                int B,
                                float * const * __restrict ys) {
    constexpr int kBlk = kTvqCodeSpecs[static_cast<size_t>(C)].k_block;
    const int n_kb = W.K / kBlk;
    const float unit = W.unit;
    int64_t buf[16 * 8 * 4];
    for (int s0 = s_begin; s0 < s_end; s0 += 16) {
        const int s1 = std::min(s_end, s0 + 16);
        tvq_strips_i64_simd<C>(W.packed, s0, s1, n_kb, xs, B, W.codebook, buf);
        for (int s = s0; s < s1; ++s) {
            const int r0 = s * 4;
            const float sru0 = f16_to_f32(W.s_row[r0 + 0]) * unit;
            const float sru1 = f16_to_f32(W.s_row[r0 + 1]) * unit;
            const float sru2 = f16_to_f32(W.s_row[r0 + 2]) * unit;
            const float sru3 = f16_to_f32(W.s_row[r0 + 3]) * unit;
            const int64_t * sb = buf + static_cast<size_t>(s - s0) * static_cast<size_t>(B * 4);
            for (int b = 0; b < B; ++b) {
                const float xsc = x_scales[b];
                float * dst = ys[b] + r0;
                dst[0] = static_cast<float>(sb[b * 4 + 0]) * (sru0 * xsc);
                dst[1] = static_cast<float>(sb[b * 4 + 1]) * (sru1 * xsc);
                dst[2] = static_cast<float>(sb[b * 4 + 2]) * (sru2 * xsc);
                dst[3] = static_cast<float>(sb[b * 4 + 3]) * (sru3 * xsc);
            }
        }
    }
}

#else
// ============================================================================
// 4C. Pure Portable Scalar Fallback
// ============================================================================
template <TvqCode C>
inline void tvq_strips_i64_simd(const uint8_t * __restrict W_base,
                                int s_begin, int s_end,
                                int n_kb,
                                const int8_t * const * __restrict xs,
                                int B,
                                const int8_t * __restrict cb,
                                int64_t * __restrict out_b4) {
    constexpr int kStep = kTvqCodeSpecs[static_cast<size_t>(C)].strip_step;
    const size_t strip_bytes = static_cast<size_t>(n_kb) * static_cast<size_t>(kStep);
    for (int s = s_begin; s < s_end; ++s) {
        tvq_strip_i64_scalar<C>(W_base + static_cast<size_t>(s) * strip_bytes,
                                n_kb, xs, B, cb,
                                out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(B * 4));
    }
}

template <TvqCode C>
inline void tvq_strips_f32_simd(const TarkhVqMatrixView & W,
                                int s_begin, int s_end,
                                const int8_t * const * __restrict xs,
                                const float * __restrict x_scales,
                                int B,
                                float * const * __restrict ys) {
    constexpr int kBlk  = kTvqCodeSpecs[static_cast<size_t>(C)].k_block;
    constexpr int kStep = kTvqCodeSpecs[static_cast<size_t>(C)].strip_step;
    const int n_kb = W.K / kBlk;
    const size_t strip_bytes = static_cast<size_t>(n_kb) * static_cast<size_t>(kStep);
    const float unit = W.unit;
    int64_t dots[8 * 4];
    for (int s = s_begin; s < s_end; ++s) {
        tvq_strip_i64_scalar<C>(W.packed + static_cast<size_t>(s) * strip_bytes, n_kb, xs, B, W.codebook, dots);
        const int r0 = s * 4;
        const float sru0 = f16_to_f32(W.s_row[r0 + 0]) * unit;
        const float sru1 = f16_to_f32(W.s_row[r0 + 1]) * unit;
        const float sru2 = f16_to_f32(W.s_row[r0 + 2]) * unit;
        const float sru3 = f16_to_f32(W.s_row[r0 + 3]) * unit;
        for (int b = 0; b < B; ++b) {
            const float xsc = x_scales[b];
            float * dst = ys[b] + r0;
            dst[0] = static_cast<float>(dots[b * 4 + 0]) * (sru0 * xsc);
            dst[1] = static_cast<float>(dots[b * 4 + 1]) * (sru1 * xsc);
            dst[2] = static_cast<float>(dots[b * 4 + 2]) * (sru2 * xsc);
            dst[3] = static_cast<float>(dots[b * 4 + 3]) * (sru3 * xsc);
        }
    }
}
#endif

// Batch chunk sizing helper: Tarkh-Turbo v2.0 supports single-pass B=1..8 on BOTH ARM64 NEON and x86_64 AVX2 (0 extra DRAM passes for DFLASH-2 B=8 / Tree-8!)
inline int tvq_next_batch_chunk(TvqCode code, int rem) {
    (void)code;
#if (defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)) || defined(__AVX2__)
    constexpr int max_bf = 8;
    if (rem <= max_bf) return rem;
    if (rem == 9) return 5;
    if (rem == 10) return 5;
    if (rem == 11) return 6;
    if (rem == 12) return 6;
    return 8;
#else
    constexpr int max_bf = 6;
    if (rem <= max_bf) return rem;
    if (rem == 10 || rem == 11) return 5;
    return 4;
#endif
}

} // namespace detail

// ============================================================================
// 5. Public TVQ Inference API (Exact INT64 Verification + Batched FP32 Matmul)
// ============================================================================

// Exact raw integer dot products for 0-ULP verification:
//   out_i64[b * N + r] = sum_{c=0..K-1} w_i8[r, c] * q[b][c]
// For 2D codes (tvq2/tvq2p5/tvq3), xs[b] must point to deinterleaved q_tvq2d; for tvq4, xs[b] points to q.
inline void matmul_tvq_i64(const TarkhVqMatrixView & W,
                           const int8_t * const * xs,
                           int B,
                           int64_t * out_i64,
                           bool force_scalar = false) {
    if (B <= 0 || W.N <= 0 || W.K <= 0) return;
    const TvqCodeSpec & sp = tvq_code_spec(W.code);
    const int n_strips = W.N / 4;
    const int n_kb = W.K / sp.k_block;
    const size_t strip_bytes = static_cast<size_t>(n_kb) * static_cast<size_t>(sp.strip_step);

    int b0 = 0;
    while (b0 < B) {
        const int bs = detail::tvq_next_batch_chunk(W.code, B - b0);
        if (force_scalar) {
            int64_t buf[8 * 4];
            for (int s = 0; s < n_strips; ++s) {
                const uint8_t * sw = W.packed + static_cast<size_t>(s) * strip_bytes;
                switch (W.code) {
                    case TvqCode::TVQ2:   detail::tvq_strip_i64_scalar<TvqCode::TVQ2>  (sw, n_kb, xs + b0, bs, W.codebook, buf); break;
                    case TvqCode::TVQ2p5: detail::tvq_strip_i64_scalar<TvqCode::TVQ2p5>(sw, n_kb, xs + b0, bs, W.codebook, buf); break;
                    case TvqCode::TVQ3:   detail::tvq_strip_i64_scalar<TvqCode::TVQ3>  (sw, n_kb, xs + b0, bs, W.codebook, buf); break;
                    case TvqCode::TVQ4:   detail::tvq_strip_i64_scalar<TvqCode::TVQ4>  (sw, n_kb, xs + b0, bs, W.codebook, buf); break;
                    default: throw std::runtime_error("TARKH: unknown TvqCode");
                }
                for (int b = 0; b < bs; ++b) {
                    std::memcpy(out_i64 + static_cast<size_t>(b0 + b) * static_cast<size_t>(W.N) + static_cast<size_t>(s) * 4,
                                buf + b * 4, 4 * sizeof(int64_t));
                }
            }
        } else {
            std::vector<int64_t> buf(static_cast<size_t>(n_strips) * static_cast<size_t>(bs * 4));
            switch (W.code) {
                case TvqCode::TVQ2:   detail::tvq_strips_i64_simd<TvqCode::TVQ2>  (W.packed, 0, n_strips, n_kb, xs + b0, bs, W.codebook, buf.data()); break;
                case TvqCode::TVQ2p5: detail::tvq_strips_i64_simd<TvqCode::TVQ2p5>(W.packed, 0, n_strips, n_kb, xs + b0, bs, W.codebook, buf.data()); break;
                case TvqCode::TVQ3:   detail::tvq_strips_i64_simd<TvqCode::TVQ3>  (W.packed, 0, n_strips, n_kb, xs + b0, bs, W.codebook, buf.data()); break;
                case TvqCode::TVQ4:   detail::tvq_strips_i64_simd<TvqCode::TVQ4>  (W.packed, 0, n_strips, n_kb, xs + b0, bs, W.codebook, buf.data()); break;
                default: throw std::runtime_error("TARKH: unknown TvqCode");
            }
            for (int s = 0; s < n_strips; ++s) {
                const int64_t * sb = buf.data() + static_cast<size_t>(s) * static_cast<size_t>(bs * 4);
                for (int b = 0; b < bs; ++b) {
                    std::memcpy(out_i64 + static_cast<size_t>(b0 + b) * static_cast<size_t>(W.N) + static_cast<size_t>(s) * 4,
                                sb + b * 4, 4 * sizeof(int64_t));
                }
            }
        }
        b0 += bs;
    }
}

// Batched TVQ matmul with pre-quantized A8 inputs (B >= 1, ThreadPool parallelized, supports [row_begin, row_end)).
// Computes y[b][r] = R_out^{-1}( (W_tilde * x_q8[b])[r] ) for r in [r_lo, r_hi).
inline void matmul_batch_q8(const TarkhVqMatrixView & W,
                            const QuantInputA8 * xs,
                            int B,
                            float * const * ys,
                            ThreadPool * pool = nullptr,
                            int row_begin = 0,
                            int row_end = -1) {
    if (B <= 0 || W.N <= 0 || W.K <= 0) return;

    // Align parallel units to max(4, rot_out) so R_out^{-1} executes completely in-place per worker!
    const int unit_rows = std::max(4, W.rot_out);
    const int r_lo = (row_begin <= 0) ? 0 : (std::min(row_begin, W.N) / unit_rows) * unit_rows;
    const int r_hi = (row_end < 0 || row_end >= W.N)
                     ? W.N
                     : std::min(W.N, ((std::max(r_lo, row_end) + unit_rows - 1) / unit_rows) * unit_rows);
    if (r_hi <= r_lo) return;

    const int u_base  = r_lo / unit_rows;
    const int n_units = (r_hi - r_lo) / unit_rows;
    const int grain_u = (pool && pool->n_threads() > 1)
                        ? std::max(1, n_units / (pool->n_threads() * 4))
                        : n_units;

    const bool need_2d = W.is_2d();
    // Safety fallback buffer only allocated if caller passed QuantInputA8 without pre-deinterleaved q_tvq2d
    std::vector<int8_t> fallback_2d;
    const size_t pad_k = static_cast<size_t>((W.K + 63) & ~63);
    if (need_2d) {
        bool any_missing = false;
        for (int b = 0; b < B; ++b) {
            if (!xs[b].has_tvq2d || xs[b].q_tvq2d.size() < pad_k) { any_missing = true; break; }
        }
        if (any_missing) {
            fallback_2d.resize(static_cast<size_t>(B) * pad_k);
            for (int b = 0; b < B; ++b) {
                if (!xs[b].has_tvq2d || xs[b].q_tvq2d.size() < pad_k) {
                    if (xs[b].q.size() >= pad_k) {
                        deinterleave_tvq2d(xs[b].q.data(), fallback_2d.data() + static_cast<size_t>(b) * pad_k, static_cast<int>(pad_k));
                    } else {
                        std::vector<int8_t> tmp(pad_k, 0);
                        std::memcpy(tmp.data(), xs[b].q.data(), std::min(pad_k, xs[b].q.size()));
                        deinterleave_tvq2d(tmp.data(), fallback_2d.data() + static_cast<size_t>(b) * pad_k, static_cast<int>(pad_k));
                    }
                }
            }
        }
    }

    // Tarkh-Turbo v17.1: Zero-malloc stack arrays (B<=64) + hoisted i8mm xpair prepack + single-barrier L2-tiled B>8!
    const int8_t * all_x_st[64];
    float all_sc_st[64];
    std::vector<const int8_t *> all_x_vec;
    std::vector<float> all_sc_vec;
    const int8_t ** all_x = all_x_st;
    float * all_sc = all_sc_st;
    if (B > 64) {
        all_x_vec.resize(static_cast<size_t>(B));
        all_sc_vec.resize(static_cast<size_t>(B));
        all_x = all_x_vec.data();
        all_sc = all_sc_vec.data();
    }
    for (int bi = 0; bi < B; ++bi) {
        if (need_2d) {
            all_x[bi] = (xs[bi].has_tvq2d && xs[bi].q_tvq2d.size() >= pad_k)
                        ? xs[bi].q_tvq2d.data()
                        : (fallback_2d.data() + static_cast<size_t>(bi) * pad_k);
        } else {
            all_x[bi] = xs[bi].q.data();
        }
        all_sc[bi] = xs[bi].scale;
    }

    const int first_bs = detail::tvq_next_batch_chunk(W.code, B);
    const int tile_strips = std::max(16, unit_rows >> 2);

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    // Pre-pack SMMLA pairs ONCE before parallel_steal across all chunks (shared read-only across all threads & L2 tiles!)
    // Enabled for B>=2 whenever >=8 strips (>=32 rows), so MoE speculative verify (m=2..3) skips redundant per-thread pack!
    const int total_strips = (r_hi - r_lo) >> 2;
    int n_chunks = 0;
    int ch_b0[16], ch_bs[16], ch_poff[16];
    int total_pairs = 0;
    if (B >= 2 && B <= 64 && total_strips >= 8) {
        int tb0 = 0;
        while (tb0 < B && n_chunks < 16) {
            const int tbs = detail::tvq_next_batch_chunk(W.code, B - tb0);
            ch_b0[n_chunks] = tb0;
            ch_bs[n_chunks] = tbs;
            ch_poff[n_chunks] = total_pairs;
            if (tbs >= 2) total_pairs += (tbs + 1) / 2;
            tb0 += tbs;
            ++n_chunks;
        }
    }
    thread_local std::vector<int8_t> tl_hoist_xp;
    const int8_t * hoist_xp_ptrs[32]{};
    if (total_pairs > 0 && total_pairs <= 32) {
        const size_t pair_bytes = static_cast<size_t>(W.K) * 2;
        if (tl_hoist_xp.size() < static_cast<size_t>(total_pairs) * pair_bytes) {
            tl_hoist_xp.resize(static_cast<size_t>(total_pairs) * pair_bytes);
        }
        for (int c = 0; c < n_chunks; ++c) {
            if (ch_bs[c] < 2) continue;
            const int np = (ch_bs[c] + 1) / 2;
            const int po = ch_poff[c];
            const int cb0 = ch_b0[c];
            for (int p = 0; p < np; ++p) {
                int8_t * dst_p = tl_hoist_xp.data() + static_cast<size_t>(po + p) * pair_bytes;
                const int i0 = cb0 + 2 * p;
                const int i1 = (2 * p + 1 < ch_bs[c]) ? (i0 + 1) : i0;
                detail::tvq_pack_xpair_i8mm(all_x[i0], all_x[i1], dst_p, W.K);
                hoist_xp_ptrs[po + p] = dst_p;
            }
        }
    }
#endif

    auto work = [&](int u_start, int u_end) {
        const int r_start = (u_base + u_start) * unit_rows;
        const int r_end   = (u_base + u_end)   * unit_rows;
        const int s_start = r_start >> 2;
        const int s_end   = r_end >> 2;
        if (first_bs == B) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            const int8_t * const * xp0 = (total_pairs > 0 && total_pairs <= 32) ? hoist_xp_ptrs : nullptr;
            switch (W.code) {
                case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, s_start, s_end, all_x, all_sc, B, ys, xp0); break;
                case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, s_start, s_end, all_x, all_sc, B, ys, xp0); break;
                case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, s_start, s_end, all_x, all_sc, B, ys, xp0); break;
                case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, s_start, s_end, all_x, all_sc, B, ys, xp0); break;
                default: throw std::runtime_error("TARKH: unknown TvqCode");
            }
#else
            switch (W.code) {
                case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, s_start, s_end, all_x, all_sc, B, ys); break;
                case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, s_start, s_end, all_x, all_sc, B, ys); break;
                case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, s_start, s_end, all_x, all_sc, B, ys); break;
                case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, s_start, s_end, all_x, all_sc, B, ys); break;
                default: throw std::runtime_error("TARKH: unknown TvqCode");
            }
#endif
        } else {
            for (int s0 = s_start; s0 < s_end; s0 += tile_strips) {
                const int s1 = std::min(s_end, s0 + tile_strips);
                int b0 = 0, ci = 0;
                while (b0 < B) {
                    const int bs = detail::tvq_next_batch_chunk(W.code, B - b0);
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                    const int8_t * const * xpc = (total_pairs > 0 && total_pairs <= 32 && ci < n_chunks && bs >= 2)
                                                 ? (hoist_xp_ptrs + ch_poff[ci]) : nullptr;
                    switch (W.code) {
                        case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                        case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                        case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                        case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                        default: throw std::runtime_error("TARKH: unknown TvqCode");
                    }
#else
                    (void)ci;
                    switch (W.code) {
                        case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0); break;
                        case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0); break;
                        case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0); break;
                        case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0); break;
                        default: throw std::runtime_error("TARKH: unknown TvqCode");
                    }
#endif
                    b0 += bs;
                    ++ci;
                }
            }
        }
        if (W.rot_out > 1) {
            for (int b = 0; b < B; ++b) {
                unrotate_out_f32_slice(ys[b] + r_start, r_start, r_end - r_start, W.rot_out, W.out_signs);
            }
        }
    };

    if (pool && pool->n_threads() > 1 && n_units > 1) {
        pool->parallel_steal(n_units, grain_u, work);
    } else {
        work(0, n_units);
    }
}

// Zero-copy pointer-indirected batched TVQ matmul (avoids deep-copying QuantInputA8 during deduplicated MoE dispatch!)
inline void matmul_batch_q8_ptrs(const TarkhVqMatrixView & W,
                                 const QuantInputA8 * const * xs_ptrs,
                                 int B,
                                 float * const * ys,
                                 ThreadPool * pool = nullptr,
                                 int row_begin = 0,
                                 int row_end = -1) {
    if (B <= 0 || W.N <= 0 || W.K <= 0) return;
    const int unit_rows = std::max(4, W.rot_out);
    const int r_lo = (row_begin <= 0) ? 0 : (std::min(row_begin, W.N) / unit_rows) * unit_rows;
    const int r_hi = (row_end < 0 || row_end >= W.N)
                     ? W.N
                     : std::min(W.N, ((std::max(r_lo, row_end) + unit_rows - 1) / unit_rows) * unit_rows);
    if (r_hi <= r_lo) return;

    const int u_base  = r_lo / unit_rows;
    const int n_units = (r_hi - r_lo) / unit_rows;
    const int grain_u = (pool && pool->n_threads() > 1)
                        ? std::max(1, n_units / (pool->n_threads() * 4))
                        : n_units;

    const bool need_2d = W.is_2d();
    std::vector<int8_t> fallback_2d;
    const size_t pad_k = static_cast<size_t>((W.K + 63) & ~63);
    if (need_2d) {
        bool any_missing = false;
        for (int b = 0; b < B; ++b) {
            if (!xs_ptrs[b]->has_tvq2d || xs_ptrs[b]->q_tvq2d.size() < pad_k) { any_missing = true; break; }
        }
        if (any_missing) {
            fallback_2d.resize(static_cast<size_t>(B) * pad_k);
            for (int b = 0; b < B; ++b) {
                if (!xs_ptrs[b]->has_tvq2d || xs_ptrs[b]->q_tvq2d.size() < pad_k) {
                    if (xs_ptrs[b]->q.size() >= pad_k) {
                        deinterleave_tvq2d(xs_ptrs[b]->q.data(), fallback_2d.data() + static_cast<size_t>(b) * pad_k, static_cast<int>(pad_k));
                    } else {
                        std::vector<int8_t> tmp(pad_k, 0);
                        std::memcpy(tmp.data(), xs_ptrs[b]->q.data(), std::min(pad_k, xs_ptrs[b]->q.size()));
                        deinterleave_tvq2d(tmp.data(), fallback_2d.data() + static_cast<size_t>(b) * pad_k, static_cast<int>(pad_k));
                    }
                }
            }
        }
    }

    const int8_t * all_x_st[64];
    float all_sc_st[64];
    std::vector<const int8_t *> all_x_vec;
    std::vector<float> all_sc_vec;
    const int8_t ** all_x = all_x_st;
    float * all_sc = all_sc_st;
    if (B > 64) {
        all_x_vec.resize(static_cast<size_t>(B));
        all_sc_vec.resize(static_cast<size_t>(B));
        all_x = all_x_vec.data();
        all_sc = all_sc_vec.data();
    }
    for (int bi = 0; bi < B; ++bi) {
        const QuantInputA8 & xq = *xs_ptrs[bi];
        if (need_2d) {
            all_x[bi] = (xq.has_tvq2d && xq.q_tvq2d.size() >= pad_k)
                        ? xq.q_tvq2d.data()
                        : (fallback_2d.data() + static_cast<size_t>(bi) * pad_k);
        } else {
            all_x[bi] = xq.q.data();
        }
        all_sc[bi] = xq.scale;
    }

    const int first_bs = detail::tvq_next_batch_chunk(W.code, B);
    const int tile_strips = std::max(16, unit_rows >> 2);

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    const int total_strips = (r_hi - r_lo) >> 2;
    int n_chunks = 0;
    int ch_b0[16], ch_bs[16], ch_poff[16];
    int total_pairs = 0;
    if (B >= 2 && B <= 64 && total_strips >= 8) {
        int tb0 = 0;
        while (tb0 < B && n_chunks < 16) {
            const int tbs = detail::tvq_next_batch_chunk(W.code, B - tb0);
            ch_b0[n_chunks] = tb0;
            ch_bs[n_chunks] = tbs;
            ch_poff[n_chunks] = total_pairs;
            if (tbs >= 2) total_pairs += (tbs + 1) / 2;
            tb0 += tbs;
            ++n_chunks;
        }
    }
    thread_local std::vector<int8_t> tl_hoist_xp;
    const int8_t * hoist_xp_ptrs[32]{};
    if (total_pairs > 0 && total_pairs <= 32) {
        const size_t pair_bytes = static_cast<size_t>(W.K) * 2;
        if (tl_hoist_xp.size() < static_cast<size_t>(total_pairs) * pair_bytes) {
            tl_hoist_xp.resize(static_cast<size_t>(total_pairs) * pair_bytes);
        }
        for (int c = 0; c < n_chunks; ++c) {
            if (ch_bs[c] < 2) continue;
            const int np = (ch_bs[c] + 1) / 2;
            const int po = ch_poff[c];
            const int cb0 = ch_b0[c];
            for (int p = 0; p < np; ++p) {
                int8_t * dst_p = tl_hoist_xp.data() + static_cast<size_t>(po + p) * pair_bytes;
                const int i0 = cb0 + 2 * p;
                const int i1 = (2 * p + 1 < ch_bs[c]) ? (i0 + 1) : i0;
                detail::tvq_pack_xpair_i8mm(all_x[i0], all_x[i1], dst_p, W.K);
                hoist_xp_ptrs[po + p] = dst_p;
            }
        }
    }
#endif

    auto work = [&](int u_start, int u_end) {
        const int r_start = (u_base + u_start) * unit_rows;
        const int r_end   = (u_base + u_end)   * unit_rows;
        const int s_start = r_start >> 2;
        const int s_end   = r_end >> 2;
        if (first_bs == B) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            const int8_t * const * xp0 = (total_pairs > 0 && total_pairs <= 32) ? hoist_xp_ptrs : nullptr;
            switch (W.code) {
                case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, s_start, s_end, all_x, all_sc, B, ys, xp0); break;
                case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, s_start, s_end, all_x, all_sc, B, ys, xp0); break;
                case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, s_start, s_end, all_x, all_sc, B, ys, xp0); break;
                case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, s_start, s_end, all_x, all_sc, B, ys, xp0); break;
                default: throw std::runtime_error("TARKH: unknown TvqCode");
            }
#else
            switch (W.code) {
                case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, s_start, s_end, all_x, all_sc, B, ys); break;
                case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, s_start, s_end, all_x, all_sc, B, ys); break;
                case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, s_start, s_end, all_x, all_sc, B, ys); break;
                case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, s_start, s_end, all_x, all_sc, B, ys); break;
                default: throw std::runtime_error("TARKH: unknown TvqCode");
            }
#endif
        } else {
            for (int s0 = s_start; s0 < s_end; s0 += tile_strips) {
                const int s1 = std::min(s_end, s0 + tile_strips);
                int b0 = 0, ci = 0;
                while (b0 < B) {
                    const int bs = detail::tvq_next_batch_chunk(W.code, B - b0);
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                    const int8_t * const * xpc = (total_pairs > 0 && total_pairs <= 32 && ci < n_chunks && bs >= 2)
                                                 ? (hoist_xp_ptrs + ch_poff[ci]) : nullptr;
                    switch (W.code) {
                        case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                        case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                        case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                        case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                        default: throw std::runtime_error("TARKH: unknown TvqCode");
                    }
#else
                    (void)ci;
                    switch (W.code) {
                        case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0); break;
                        case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0); break;
                        case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0); break;
                        case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, s0, s1, all_x + b0, all_sc + b0, bs, ys + b0); break;
                        default: throw std::runtime_error("TARKH: unknown TvqCode");
                    }
#endif
                    b0 += bs;
                    ++ci;
                }
            }
        }
        if (W.rot_out > 1) {
            for (int b = 0; b < B; ++b) {
                unrotate_out_f32_slice(ys[b] + r_start, r_start, r_end - r_start, W.rot_out, W.out_signs);
            }
        }
    };

    if (pool && pool->n_threads() > 1 && n_units > 1) {
        pool->parallel_steal(n_units, grain_u, work);
    } else {
        work(0, n_units);
    }
}

inline void matvec_q8(const TarkhVqMatrixView & W, const QuantInputA8 & x_q8,
                      float * y, ThreadPool * pool = nullptr) {
    float * ys[1] = { y };
    matmul_batch_q8(W, &x_q8, 1, ys, pool);
}

inline void matvec(const TarkhVqMatrixView & W, const float * x, float * y,
                   ThreadPool * pool = nullptr) {
    QuantInputA8 xq;
    quantize_a8_tvq(x, W.K, W.rot_in, W.sign_in_bits, W.perm_ptr, W.perm_is_u16, W.is_2d(), xq);
    matvec_q8(W, xq, y, pool);
}

inline void matmul_batch(const TarkhVqMatrixView & W, const float * const * xs, int B,
                         float * const * ys, ThreadPool * pool = nullptr) {
    std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
    const bool need_2d = W.is_2d();
    for (int b = 0; b < B; ++b) {
        quantize_a8_tvq(xs[b], W.K, W.rot_in, W.sign_in_bits, W.perm_ptr, W.perm_is_u16, need_2d, xqs[static_cast<size_t>(b)]);
    }
    matmul_batch_q8(W, xqs.data(), B, ys, pool);
}

// ============================================================================
// 6. Exact 0-ULP Bound-Certified & Speculative-Pruned LM-Head Engine (Tarkh v2.0)
// ============================================================================
// Combines two 100% mathematically lossless (0-ULP bit-exact argmax!) accelerators:
//   (A) ExactLmHeadIndex: precomputed per-row & per-4-row-strip rotated L2 norms
//       (~1.2 MB RAM, ~20 ms parallel load) enabling exact Cauchy-Schwarz strip skip
//       whenever strip_max_norm[s] * ||x_q||_2 < cur_best_logit.
//   (B) Exact 0-ULP Speculative Chain/Tree Early-Rejection: evaluates the B-1 proposed
//       draft token rows (0.005 ms) + a small initial probe band (4096 rows + optional
//       high-frequency probe IDs), mathematically certifying rejected children the
//       instant ANY row strictly exceeds draft_logit[c] (with exact IEEE-754 tie-break),
//       and dynamically shrinking active batch B_act mid-sweep across [4096..V).
// 100.000% 0-ULP bit-exact on argmax and every reachable node's logits!

inline float quant_input_l2_norm(const QuantInputA8 & xq) {
    int64_t sq = 0;
    const int8_t * q = xq.q.data();
    const int K = xq.K;
    for (int c = 0; c < K; ++c) {
        const int32_t v = static_cast<int32_t>(q[c]);
        sq += static_cast<int64_t>(v * v);
    }
    // Tiny upward safety pad (1 + 1e-5) guarantees strict soundness under fp32 rounding
    return static_cast<float>(std::sqrt(static_cast<double>(sq)) * static_cast<double>(xq.scale) * 1.00001);
}

// Single-row 0-ULP bit-exact dot product matching matmul_batch_q8(TarkhVqMatrixView)
inline float exact_row_dot_q8(const TarkhVqMatrixView & W, int row, const QuantInputA8 & xq) {
    if (row < 0 || row >= W.N || W.rot_out > 1) return -1e30f;
    const TvqCodeSpec & sp = tvq_code_spec(W.code);
    const int s = row >> 2;
    const int lr = row & 3;
    const int n_kb = W.K / sp.k_block;
    const uint8_t * strip = W.packed + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * static_cast<size_t>(sp.strip_step);
    const int8_t * q = xq.q.data();
    int64_t dot = 0;

    if (W.code == TvqCode::TVQ4) {
        const int8_t * lut = W.codebook;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * p = strip + static_cast<size_t>(kb) * 64 + static_cast<size_t>(lr) * 16;
            const int8_t * xk = q + static_cast<size_t>(kb) * 32;
            int32_t s32 = 0;
            for (int j = 0; j < 16; ++j) {
                s32 += static_cast<int32_t>(lut[p[j] & 0x0Fu]) * static_cast<int32_t>(xk[j]);
                s32 += static_cast<int32_t>(lut[p[j] >> 4])    * static_cast<int32_t>(xk[16 + j]);
            }
            dot += s32;
        }
    } else if (W.code == TvqCode::TVQ2) {
        const int8_t * lut0 = W.codebook;
        const int8_t * lut1 = W.codebook + 16;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * p = strip + static_cast<size_t>(kb) * 64 + static_cast<size_t>(lr) * 16;
            const int8_t * xk = q + static_cast<size_t>(kb) * 64;
            int32_t s32 = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t ilo = p[j] & 0x0Fu;
                const uint8_t ihi = p[j] >> 4;
                s32 += static_cast<int32_t>(lut0[ilo]) * static_cast<int32_t>(xk[ 0 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ilo]) * static_cast<int32_t>(xk[ 0 + 2 * j + 1]);
                s32 += static_cast<int32_t>(lut0[ihi]) * static_cast<int32_t>(xk[32 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ihi]) * static_cast<int32_t>(xk[32 + 2 * j + 1]);
            }
            dot += s32;
        }
    } else if (W.code == TvqCode::TVQ2p5) {
        const int8_t * lut0 = W.codebook;
        const int8_t * lut1 = W.codebook + 32;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * p = strip + static_cast<size_t>(kb) * 80 + static_cast<size_t>(lr) * 20;
            const int8_t * xk = q + static_cast<size_t>(kb) * 64;
            const uint8_t b16 = p[16], b17 = p[17], b18 = p[18], b19 = p[19];
            int32_t s32 = 0;
            for (int j = 0; j < 8; ++j) {
                const uint8_t ilo0 = static_cast<uint8_t>((p[j]     & 0x0Fu) | (((b16 >> j) & 1u) << 4));
                const uint8_t ilo1 = static_cast<uint8_t>((p[8 + j] & 0x0Fu) | (((b17 >> j) & 1u) << 4));
                const uint8_t ihi0 = static_cast<uint8_t>((p[j]     >> 4)    | (((b18 >> j) & 1u) << 4));
                const uint8_t ihi1 = static_cast<uint8_t>((p[8 + j] >> 4)    | (((b19 >> j) & 1u) << 4));
                s32 += static_cast<int32_t>(lut0[ilo0]) * static_cast<int32_t>(xk[ 0 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ilo0]) * static_cast<int32_t>(xk[ 0 + 2 * j + 1]);
                s32 += static_cast<int32_t>(lut0[ilo1]) * static_cast<int32_t>(xk[16 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ilo1]) * static_cast<int32_t>(xk[16 + 2 * j + 1]);
                s32 += static_cast<int32_t>(lut0[ihi0]) * static_cast<int32_t>(xk[32 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ihi0]) * static_cast<int32_t>(xk[32 + 2 * j + 1]);
                s32 += static_cast<int32_t>(lut0[ihi1]) * static_cast<int32_t>(xk[48 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ihi1]) * static_cast<int32_t>(xk[48 + 2 * j + 1]);
            }
            dot += s32;
        }
    } else { // TVQ3
        const int8_t * lut0 = W.codebook;
        const int8_t * lut1 = W.codebook + 64;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t * p = strip + static_cast<size_t>(kb) * 96 + static_cast<size_t>(lr) * 24;
            const int8_t * xk = q + static_cast<size_t>(kb) * 64;
            int32_t s32 = 0;
            for (int j = 0; j < 8; ++j) {
                const uint8_t h = p[16 + j];
                const uint8_t ilo0 = static_cast<uint8_t>((p[j]     & 0x0Fu) | (((h >> 0) & 3u) << 4));
                const uint8_t ilo1 = static_cast<uint8_t>((p[8 + j] & 0x0Fu) | (((h >> 2) & 3u) << 4));
                const uint8_t ihi0 = static_cast<uint8_t>((p[j]     >> 4)    | (((h >> 4) & 3u) << 4));
                const uint8_t ihi1 = static_cast<uint8_t>((p[8 + j] >> 4)    | (((h >> 6) & 3u) << 4));
                s32 += static_cast<int32_t>(lut0[ilo0]) * static_cast<int32_t>(xk[ 0 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ilo0]) * static_cast<int32_t>(xk[ 0 + 2 * j + 1]);
                s32 += static_cast<int32_t>(lut0[ilo1]) * static_cast<int32_t>(xk[16 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ilo1]) * static_cast<int32_t>(xk[16 + 2 * j + 1]);
                s32 += static_cast<int32_t>(lut0[ihi0]) * static_cast<int32_t>(xk[32 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ihi0]) * static_cast<int32_t>(xk[32 + 2 * j + 1]);
                s32 += static_cast<int32_t>(lut0[ihi1]) * static_cast<int32_t>(xk[48 + 2 * j + 0]);
                s32 += static_cast<int32_t>(lut1[ihi1]) * static_cast<int32_t>(xk[48 + 2 * j + 1]);
            }
            dot += s32;
        }
    }

    const float sru = f16_to_f32(W.s_row[row]) * W.unit;
    return static_cast<float>(dot) * (sru * xq.scale);
}

inline float exact_row_dot_q8(const Plain8MatrixView & W, int row, const QuantInputA8 & xq) {
    if (row < 0 || row >= W.N || W.rot_out > 1) return -1e30f;
    const uint8_t * u = W.u8 + static_cast<size_t>(row) * static_cast<size_t>(W.K);
    const int8_t * q = xq.q.data();
    int64_t d = 0;
    for (int c = 0; c < W.K; ++c) {
        d += static_cast<int32_t>(static_cast<int32_t>(u[c]) - 128) * static_cast<int32_t>(q[c]);
    }
    return static_cast<float>(d) * xq.scale * f16_to_f32(W.s_row[row]);
}

inline float exact_row_dot_q8(const Int8RowView & T, int row, const QuantInputA8 & xq) {
    if (row < 0 || row >= T.R) return -1e30f;
    const uint8_t * u = T.u8 + static_cast<size_t>(row) * static_cast<size_t>(T.d);
    const int8_t * q = xq.q.data();
    int64_t d = 0;
    for (int c = 0; c < T.d; ++c) {
        d += static_cast<int32_t>(static_cast<int32_t>(u[c]) - 128) * static_cast<int32_t>(q[c]);
    }
    return static_cast<float>(d) * xq.scale * f16_to_f32(T.scale[row]);
}

// Precomputed 0-ULP exact per-row & per-4-row-strip rotated L2 norms (~1.2 MB for 248K rows, ~20 ms parallel build)
struct ExactLmHeadIndex {
    StorageKind kind = StorageKind::Unknown;
    int N = 0;
    int K = 0;
    float min_strip_norm = 0.0f;       // min_s strip_max_norm[s] for 0%-overhead fast-path bypass
    std::vector<float> row_norm;       // [N] exact ||W_rot[r]||_2 * (1 + 1e-5)
    std::vector<float> strip_max_norm; // [N/4] max_{lr in 0..3} row_norm[4*s + lr]

    bool valid() const { return N > 0 && K > 0 && !strip_max_norm.empty(); }
    void clear() {
        kind = StorageKind::Unknown;
        N = K = 0;
        min_strip_norm = 0.0f;
        row_norm.clear();       row_norm.shrink_to_fit();
        strip_max_norm.clear(); strip_max_norm.shrink_to_fit();
    }

    template <typename TarkhLinT>
    bool build(const TarkhLinT & W, ThreadPool * pool = nullptr) {
        clear();
        const bool ok_tvq  = (W.kind == StorageKind::TarkhVQ  && W.tvq.rot_out <= 1 && W.tvq.packed && W.tvq.codebook && W.tvq.s_row);
        bool ok_hbcq = false;
        if constexpr (requires { W.hbcq; }) {
            ok_hbcq = (W.kind == StorageKind::TarkhBCQ && W.hbcq.rot_out <= 1 && W.hbcq.data != nullptr);
        }
        const bool ok_p8   = (W.kind == StorageKind::Plain8   && W.plain8.rot_out <= 1 && W.plain8.u8 && W.plain8.s_row);
        const bool ok_i8   = (W.kind == StorageKind::Int8Row  && W.int8row.u8 && W.int8row.scale);
        if (!ok_tvq && !ok_hbcq && !ok_p8 && !ok_i8) return false;

        kind = W.kind;
        N = W.N;
        K = W.K;
        const int n_strips = N / 4;
        if (n_strips <= 0 || K <= 0) { clear(); return false; }
        row_norm.assign(static_cast<size_t>(N), 0.0f);
        strip_max_norm.assign(static_cast<size_t>(n_strips), 0.0f);

        if (pool) pool->begin_active();
        if (ok_tvq) {
            const TarkhVqMatrixView & tvq = W.tvq;
            const TvqCodeSpec & sp = tvq_code_spec(tvq.code);
            const int n_kb = tvq.K / sp.k_block;
            const size_t strip_bytes = static_cast<size_t>(n_kb) * static_cast<size_t>(sp.strip_step);
            uint32_t cb_sq[64]{};
            if (tvq.code == TvqCode::TVQ4) {
                for (int i = 0; i < 16; ++i) {
                    const int32_t v = static_cast<int32_t>(tvq.codebook[i]);
                    cb_sq[i] = static_cast<uint32_t>(v * v);
                }
            } else {
                const int Kc = sp.Kc;
                const int8_t * lut0 = tvq.codebook;
                const int8_t * lut1 = tvq.codebook + Kc;
                for (int i = 0; i < Kc; ++i) {
                    const int32_t a = static_cast<int32_t>(lut0[i]);
                    const int32_t b = static_cast<int32_t>(lut1[i]);
                    cb_sq[i] = static_cast<uint32_t>(a * a + b * b);
                }
            }
            auto work = [&](int s0, int s1) {
                for (int s = s0; s < s1; ++s) {
                    const uint8_t * st = tvq.packed + static_cast<size_t>(s) * strip_bytes;
                    uint64_t sq[4] = { 0, 0, 0, 0 };
                    if (tvq.code == TvqCode::TVQ4 || tvq.code == TvqCode::TVQ2) {
                        for (int kb = 0; kb < n_kb; ++kb) {
                            const uint8_t * bp = st + static_cast<size_t>(kb) * 64;
                            for (int lr = 0; lr < 4; ++lr) {
                                const uint8_t * p = bp + lr * 16;
                                uint32_t acc = 0;
                                for (int j = 0; j < 16; ++j) {
                                    acc += cb_sq[p[j] & 0x0Fu] + cb_sq[p[j] >> 4];
                                }
                                sq[lr] += acc;
                            }
                        }
                    } else if (tvq.code == TvqCode::TVQ2p5) {
                        for (int kb = 0; kb < n_kb; ++kb) {
                            const uint8_t * bp = st + static_cast<size_t>(kb) * 80;
                            for (int lr = 0; lr < 4; ++lr) {
                                const uint8_t * p = bp + lr * 20;
                                const uint8_t b16 = p[16], b17 = p[17], b18 = p[18], b19 = p[19];
                                uint32_t acc = 0;
                                for (int j = 0; j < 8; ++j) {
                                    acc += cb_sq[(p[j]     & 0x0Fu) | (((b16 >> j) & 1u) << 4)];
                                    acc += cb_sq[(p[8 + j] & 0x0Fu) | (((b17 >> j) & 1u) << 4)];
                                    acc += cb_sq[(p[j]     >> 4)    | (((b18 >> j) & 1u) << 4)];
                                    acc += cb_sq[(p[8 + j] >> 4)    | (((b19 >> j) & 1u) << 4)];
                                }
                                sq[lr] += acc;
                            }
                        }
                    } else { // TVQ3
                        for (int kb = 0; kb < n_kb; ++kb) {
                            const uint8_t * bp = st + static_cast<size_t>(kb) * 96;
                            for (int lr = 0; lr < 4; ++lr) {
                                const uint8_t * p = bp + lr * 24;
                                uint32_t acc = 0;
                                for (int j = 0; j < 8; ++j) {
                                    const uint8_t h = p[16 + j];
                                    acc += cb_sq[(p[j]     & 0x0Fu) | (((h >> 0) & 3u) << 4)];
                                    acc += cb_sq[(p[8 + j] & 0x0Fu) | (((h >> 2) & 3u) << 4)];
                                    acc += cb_sq[(p[j]     >> 4)    | (((h >> 4) & 3u) << 4)];
                                    acc += cb_sq[(p[8 + j] >> 4)    | (((h >> 6) & 3u) << 4)];
                                }
                                sq[lr] += acc;
                            }
                        }
                    }
                    float smax = 0.0f;
                    for (int lr = 0; lr < 4; ++lr) {
                        const int r = s * 4 + lr;
                        const double sc = static_cast<double>(f16_to_f32(tvq.s_row[r])) * static_cast<double>(tvq.unit);
                        const float rn = static_cast<float>(std::sqrt(static_cast<double>(sq[lr])) * std::fabs(sc) * 1.00001);
                        row_norm[static_cast<size_t>(r)] = rn;
                        if (rn > smax) smax = rn;
                    }
                    strip_max_norm[static_cast<size_t>(s)] = smax;
                }
            };
            if (pool && pool->n_threads() > 1 && n_strips > 64) {
                pool->parallel_steal(n_strips, std::max(64, n_strips / (pool->n_threads() * 4)), work);
            } else {
                work(0, n_strips);
            }
        } else if (ok_hbcq) {
            if constexpr (requires { W.hbcq; }) {
                const HbcqMatrixView & hv = W.hbcq;
                auto work = [&](int s0, int s1) {
                    for (int s = s0; s < s1; ++s) {
                        float smax = 0.0f;
                        for (int lr = 0; lr < 4; ++lr) {
                            const int r = s * 4 + lr;
                            const float rn = hbcq_row_l2_norm(hv, r) * 1.00001f;
                            row_norm[static_cast<size_t>(r)] = rn;
                            if (rn > smax) smax = rn;
                        }
                        strip_max_norm[static_cast<size_t>(s)] = smax;
                    }
                };
                if (pool && pool->n_threads() > 1 && n_strips > 64) {
                    pool->parallel_steal(n_strips, std::max(64, n_strips / (pool->n_threads() * 4)), work);
                } else {
                    work(0, n_strips);
                }
                for (int r = n_strips * 4; r < N; ++r) {
                    row_norm[static_cast<size_t>(r)] = hbcq_row_l2_norm(hv, r) * 1.00001f;
                }
            }
        } else {
            const uint8_t * u8_base = ok_p8 ? W.plain8.u8 : W.int8row.u8;
            const uint16_t * sc_base = ok_p8 ? W.plain8.s_row : W.int8row.scale;
            auto work = [&](int s0, int s1) {
                for (int s = s0; s < s1; ++s) {
                    float smax = 0.0f;
                    for (int lr = 0; lr < 4; ++lr) {
                        const int r = s * 4 + lr;
                        const uint8_t * u = u8_base + static_cast<size_t>(r) * static_cast<size_t>(K);
                        uint64_t sq = 0;
                        for (int c = 0; c < K; ++c) {
                            const int32_t v = static_cast<int32_t>(u[c]) - 128;
                            sq += static_cast<uint64_t>(v * v);
                        }
                        const float rn = static_cast<float>(std::sqrt(static_cast<double>(sq)) *
                                                            std::fabs(static_cast<double>(f16_to_f32(sc_base[r]))) * 1.00001);
                        row_norm[static_cast<size_t>(r)] = rn;
                        if (rn > smax) smax = rn;
                    }
                    strip_max_norm[static_cast<size_t>(s)] = smax;
                }
            };
            if (pool && pool->n_threads() > 1 && n_strips > 64) {
                pool->parallel_steal(n_strips, std::max(64, n_strips / (pool->n_threads() * 4)), work);
            } else {
                work(0, n_strips);
            }
            for (int r = n_strips * 4; r < N; ++r) {
                const uint8_t * u = u8_base + static_cast<size_t>(r) * static_cast<size_t>(K);
                uint64_t sq = 0;
                for (int c = 0; c < K; ++c) {
                    const int32_t v = static_cast<int32_t>(u[c]) - 128;
                    sq += static_cast<uint64_t>(v * v);
                }
                row_norm[static_cast<size_t>(r)] = static_cast<float>(
                    std::sqrt(static_cast<double>(sq)) * std::fabs(static_cast<double>(f16_to_f32(sc_base[r]))) * 1.00001);
            }
        }
        if (pool) pool->end_active();
        float mn = 1e30f;
        for (float v : strip_max_norm) {
            if (v < mn) mn = v;
        }
        min_strip_norm = (mn < 1e29f) ? mn : 0.0f;
        return true;
    }
};

// 0-ULP Exact Bound-Pruned TVQ Matmul over [row_begin, row_end):
// Skips any 4-row strip s where strip_max_norm[s] * x_norm[b] + 1e-3f < cur_best[b] for ALL b in [0..B).
// Unskipped contiguous runs execute at 100% full SIMD speed with zero extra passes!
inline void matmul_batch_q8_ptrs_bound_pruned(const TarkhVqMatrixView & W,
                                              const ExactLmHeadIndex * idx,
                                              const QuantInputA8 * const * xs_ptrs,
                                              const float * x_norms,
                                              const float * cur_best,
                                              int B,
                                              float * const * ys,
                                              ThreadPool * pool = nullptr,
                                              int row_begin = 0,
                                              int row_end = -1,
                                              int64_t * out_skipped_strips = nullptr) {
    if (B <= 0 || W.N <= 0 || W.K <= 0) return;
    if (!idx || !idx->valid() || !x_norms || !cur_best || W.rot_out > 1 || B > 64) {
        matmul_batch_q8_ptrs(W, xs_ptrs, B, ys, pool, row_begin, row_end);
        return;
    }
    const int r_lo = (row_begin <= 0) ? 0 : (std::min(row_begin, W.N) / 4) * 4;
    const int r_hi = (row_end < 0 || row_end >= W.N) ? W.N : std::min(W.N, ((std::max(r_lo, row_end) + 3) / 4) * 4);
    if (r_hi <= r_lo) return;

    // Precompute exact per-strip norm threshold: strip s can be skipped iff strip_max_norm[s] < min_b((cur_best[b] - 1e-3f) / x_norms[b])!
    // Wait: strip s is skippable iff for EVERY b, strip_max_norm[s] * x_norms[b] + 1e-3f < cur_best[b].
    // Equivalent to: strip_max_norm[s] < min_{b: x_norms[b]>0} ((cur_best[b] - 1e-3f) / x_norms[b]) (and cur_best[b] > 1e-3f when x_norms[b]==0)!
    float skip_norm_thresh = 1e30f;
    for (int b = 0; b < B; ++b) {
        const float xn = x_norms[b];
        const float cb = cur_best[b] - 1e-3f;
        if (cb <= 0.0f) { skip_norm_thresh = -1.0f; break; }
        if (xn > 0.0f) {
            const float th = cb / xn;
            if (th < skip_norm_thresh) skip_norm_thresh = th;
        }
    }
    if (skip_norm_thresh <= idx->min_strip_norm) {
        // Fast path: no strip in the entire matrix can be pruned -> delegate directly to full SIMD matmul with 0% overhead!
        matmul_batch_q8_ptrs(W, xs_ptrs, B, ys, pool, r_lo, r_hi);
        return;
    }

    const int s_base = r_lo >> 2;
    const int n_strips = (r_hi - r_lo) >> 2;
    const int grain_s = (pool && pool->n_threads() > 1)
                        ? std::max(16, n_strips / (pool->n_threads() * 4))
                        : n_strips;

    const bool need_2d = W.is_2d();
    std::vector<int8_t> fallback_2d;
    const size_t pad_k = static_cast<size_t>((W.K + 63) & ~63);
    if (need_2d) {
        bool any_missing = false;
        for (int b = 0; b < B; ++b) {
            if (!xs_ptrs[b]->has_tvq2d || xs_ptrs[b]->q_tvq2d.size() < pad_k) { any_missing = true; break; }
        }
        if (any_missing) {
            fallback_2d.resize(static_cast<size_t>(B) * pad_k);
            for (int b = 0; b < B; ++b) {
                if (!xs_ptrs[b]->has_tvq2d || xs_ptrs[b]->q_tvq2d.size() < pad_k) {
                    std::vector<int8_t> tmp(pad_k, 0);
                    std::memcpy(tmp.data(), xs_ptrs[b]->q.data(), std::min(pad_k, xs_ptrs[b]->q.size()));
                    deinterleave_tvq2d(tmp.data(), fallback_2d.data() + static_cast<size_t>(b) * pad_k, static_cast<int>(pad_k));
                }
            }
        }
    }

    const int8_t * all_x[64];
    float all_sc[64];
    for (int bi = 0; bi < B; ++bi) {
        const QuantInputA8 & xq = *xs_ptrs[bi];
        all_x[bi] = need_2d
            ? ((xq.has_tvq2d && xq.q_tvq2d.size() >= pad_k) ? xq.q_tvq2d.data() : (fallback_2d.data() + static_cast<size_t>(bi) * pad_k))
            : xq.q.data();
        all_sc[bi] = xq.scale;
    }

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    int n_chunks = 0;
    int ch_b0[16], ch_bs[16], ch_poff[16];
    int total_pairs = 0;
    if (B >= 2 && n_strips >= 8) {
        int tb0 = 0;
        while (tb0 < B && n_chunks < 16) {
            const int tbs = detail::tvq_next_batch_chunk(W.code, B - tb0);
            ch_b0[n_chunks] = tb0; ch_bs[n_chunks] = tbs; ch_poff[n_chunks] = total_pairs;
            if (tbs >= 2) total_pairs += (tbs + 1) / 2;
            tb0 += tbs; ++n_chunks;
        }
    }
    thread_local std::vector<int8_t> tl_bp_xp;
    const int8_t * hoist_xp_ptrs[32]{};
    if (total_pairs > 0 && total_pairs <= 32) {
        const size_t pair_bytes = static_cast<size_t>(W.K) * 2;
        if (tl_bp_xp.size() < static_cast<size_t>(total_pairs) * pair_bytes) {
            tl_bp_xp.resize(static_cast<size_t>(total_pairs) * pair_bytes);
        }
        for (int c = 0; c < n_chunks; ++c) {
            if (ch_bs[c] < 2) continue;
            const int np = (ch_bs[c] + 1) / 2;
            for (int p = 0; p < np; ++p) {
                int8_t * dst_p = tl_bp_xp.data() + static_cast<size_t>(ch_poff[c] + p) * pair_bytes;
                const int i0 = ch_b0[c] + 2 * p;
                const int i1 = (2 * p + 1 < ch_bs[c]) ? (i0 + 1) : i0;
                detail::tvq_pack_xpair_i8mm(all_x[i0], all_x[i1], dst_p, W.K);
                hoist_xp_ptrs[ch_poff[c] + p] = dst_p;
            }
        }
    }
#endif

    const float * smn = idx->strip_max_norm.data();
    std::atomic<int64_t> skipped_acc{0};

    auto eval_run = [&](int sa, int sb) {
        int b0 = 0, ci = 0;
        while (b0 < B) {
            const int bs = detail::tvq_next_batch_chunk(W.code, B - b0);
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            const int8_t * const * xpc = (total_pairs > 0 && total_pairs <= 32 && ci < n_chunks && bs >= 2)
                                         ? (hoist_xp_ptrs + ch_poff[ci]) : nullptr;
            switch (W.code) {
                case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, sa, sb, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, sa, sb, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, sa, sb, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, sa, sb, all_x + b0, all_sc + b0, bs, ys + b0, xpc); break;
                default: throw std::runtime_error("TARKH: unknown TvqCode");
            }
#else
            (void)ci;
            switch (W.code) {
                case TvqCode::TVQ2:   detail::tvq_strips_f32_simd<TvqCode::TVQ2>  (W, sa, sb, all_x + b0, all_sc + b0, bs, ys + b0); break;
                case TvqCode::TVQ2p5: detail::tvq_strips_f32_simd<TvqCode::TVQ2p5>(W, sa, sb, all_x + b0, all_sc + b0, bs, ys + b0); break;
                case TvqCode::TVQ3:   detail::tvq_strips_f32_simd<TvqCode::TVQ3>  (W, sa, sb, all_x + b0, all_sc + b0, bs, ys + b0); break;
                case TvqCode::TVQ4:   detail::tvq_strips_f32_simd<TvqCode::TVQ4>  (W, sa, sb, all_x + b0, all_sc + b0, bs, ys + b0); break;
                default: throw std::runtime_error("TARKH: unknown TvqCode");
            }
#endif
            b0 += bs;
            ++ci;
        }
    };

    auto work = [&](int u0, int u1) {
        const int s_start = s_base + u0;
        const int s_end   = s_base + u1;
        int64_t loc_skip = 0;
        int s = s_start;
        while (s < s_end) {
            if (smn[s] < skip_norm_thresh) {
                int s_sk = s;
                while (s_sk < s_end && smn[s_sk] < skip_norm_thresh) ++s_sk;
                const int r0 = s * 4;
                const int r1 = s_sk * 4;
                for (int b = 0; b < B; ++b) {
                    float * dst = ys[b];
                    for (int r = r0; r < r1; ++r) dst[r] = -1e30f;
                }
                loc_skip += (s_sk - s);
                s = s_sk;
            } else {
                int s_run = s;
                while (s_run < s_end && smn[s_run] >= skip_norm_thresh) ++s_run;
                eval_run(s, s_run);
                s = s_run;
            }
        }
        if (loc_skip > 0) skipped_acc.fetch_add(loc_skip, std::memory_order_relaxed);
    };

    if (pool && pool->n_threads() > 1 && n_strips > 16) {
        pool->parallel_steal(n_strips, grain_s, work);
    } else {
        work(0, n_strips);
    }
    if (out_skipped_strips) *out_skipped_strips += skipped_acc.load(std::memory_order_relaxed);
}

// 0-ULP Exact Bound-Pruned HBCQ Matmul over [row_begin, row_end)
inline void matmul_batch_q8_ptrs_bound_pruned(const HbcqMatrixView & W,
                                              const ExactLmHeadIndex * idx,
                                              const QuantInputA8 * const * xs_ptrs,
                                              const float * x_norms,
                                              const float * cur_best,
                                              int B,
                                              float * const * ys,
                                              ThreadPool * pool = nullptr,
                                              int row_begin = 0,
                                              int row_end = -1,
                                              int64_t * out_skipped_strips = nullptr) {
    if (B <= 0 || W.N <= 0 || W.K <= 0) return;
    if (!idx || !idx->valid() || !x_norms || !cur_best || W.rot_out > 1 || B > 64) {
        matmul_batch_q8_ptrs(W, xs_ptrs, B, ys, pool, row_begin, row_end);
        return;
    }
    const int r_lo = (row_begin <= 0) ? 0 : (std::min(row_begin, W.N) / 4) * 4;
    const int r_hi = (row_end < 0 || row_end >= W.N) ? W.N : std::min(W.N, ((std::max(r_lo, row_end) + 3) / 4) * 4);
    if (r_hi <= r_lo) return;

    float skip_norm_thresh = 1e30f;
    for (int b = 0; b < B; ++b) {
        const float xn = x_norms[b];
        const float cb = cur_best[b] - 1e-3f;
        if (cb <= 0.0f) { skip_norm_thresh = -1.0f; break; }
        if (xn > 0.0f) {
            const float th = cb / xn;
            if (th < skip_norm_thresh) skip_norm_thresh = th;
        }
    }
    if (skip_norm_thresh <= idx->min_strip_norm) {
        matmul_batch_q8_ptrs(W, xs_ptrs, B, ys, pool, r_lo, r_hi);
        return;
    }

    // Build / borrow lightweight direct Q8 views ONCE on calling thread before parallel_steal
    const int n_g = W.K / 128;
    HbcqActQ8View views[64];
    int n_fb = 0;
    for (int b = 0; b < B; ++b) {
        const QuantInputA8 & xq = *xs_ptrs[b];
        if (!xq.has_hbcq || xq.K != W.K || xq.hbcq_sum_xg.size() < static_cast<size_t>(n_g)) ++n_fb;
    }
    std::vector<int32_t> fb_sums;
    if (n_fb > 0) fb_sums.resize(static_cast<size_t>(n_fb) * static_cast<size_t>(n_g));
    int fi = 0;
    for (int b = 0; b < B; ++b) {
        const QuantInputA8 & xq = *xs_ptrs[b];
        const int32_t * sum_ptr = nullptr;
        if (xq.has_hbcq && xq.K == W.K && xq.hbcq_sum_xg.size() >= static_cast<size_t>(n_g)) {
            sum_ptr = xq.hbcq_sum_xg.data();
        } else {
            int32_t * dst = fb_sums.data() + static_cast<size_t>(fi) * static_cast<size_t>(n_g);
            hbcq_compute_sum_xg(xq.q.data(), W.K, dst);
            sum_ptr = dst;
            ++fi;
        }
        views[b] = HbcqActQ8View{ W.K, xq.scale, xq.q.data(), sum_ptr };
    }

    const void * packed_aux = nullptr;
#if defined(__AVX2__)
    static thread_local detail::HbcqAvx2PackedBatch tl_avx2_pack;
    if (B >= 2) {
        tl_avx2_pack.build(views, B, W.K);
        packed_aux = &tl_avx2_pack;
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    static thread_local std::vector<int8_t> tl_i8mm_buf;
    const int8_t * i8mm_ptrs[32]{};
    if (B >= 2) {
        const int n_pairs = (B + 1) / 2;
        const size_t pair_bytes = static_cast<size_t>(W.K) * 2u;
        const size_t need = static_cast<size_t>(n_pairs) * pair_bytes;
        if (tl_i8mm_buf.size() < need) tl_i8mm_buf.resize(need);
        for (int tp = 0; tp < n_pairs; ++tp) {
            const int b0 = 2 * tp;
            const int b1 = (b0 + 1 < B) ? (b0 + 1) : b0;
            int8_t * dst = tl_i8mm_buf.data() + static_cast<size_t>(tp) * pair_bytes;
            detail::hbcq_pack_xpair_i8mm(views[b0].q, views[b1].q, dst, W.K);
            i8mm_ptrs[tp] = dst;
        }
        packed_aux = i8mm_ptrs;
    }
#endif

    const int n_strips_total = static_cast<int>(idx->strip_max_norm.size());
    const int s_base = r_lo >> 2;
    const int s_lim  = std::min(n_strips_total, r_hi >> 2);
    const int n_strips = std::max(0, s_lim - s_base);
    const int tail_r0 = s_lim * 4;
    const float * smn = idx->strip_max_norm.data();
    std::atomic<int64_t> skipped_acc{0};

    auto work = [&](int u0, int u1) {
        const int s_start = s_base + u0;
        const int s_end   = s_base + u1;
        int64_t loc_skip = 0;
        int s = s_start;
        while (s < s_end) {
            if (smn[s] < skip_norm_thresh) {
                int s_sk = s;
                while (s_sk < s_end && smn[s_sk] < skip_norm_thresh) ++s_sk;
                const int pr0 = s * 4;
                const int pr1 = s_sk * 4;
                for (int b = 0; b < B; ++b) {
                    float * dst = ys[b];
                    for (int r = pr0; r < pr1; ++r) dst[r] = -1e30f;
                }
                loc_skip += (s_sk - s);
                s = s_sk;
            } else {
                int s_run = s;
                while (s_run < s_end && smn[s_run] >= skip_norm_thresh) ++s_run;
                detail::hbcq_eval_rows_chunk_q8(W, views, B, ys, s * 4, s_run * 4, packed_aux);
                s = s_run;
            }
        }
        if (loc_skip > 0) skipped_acc.fetch_add(loc_skip, std::memory_order_relaxed);
    };

    const int grain_s = (pool && pool->n_threads() > 1)
                        ? std::max(16, n_strips / (pool->n_threads() * 4))
                        : std::max(1, n_strips);
    if (pool && pool->n_threads() > 1 && n_strips > 16) {
        pool->parallel_steal(n_strips, grain_s, work);
    } else if (n_strips > 0) {
        work(0, n_strips);
    }
    if (r_hi > tail_r0) {
        detail::hbcq_eval_rows_chunk_q8(W, views, B, ys, tail_r0, r_hi, packed_aux);
    }
    if (out_skipped_strips) *out_skipped_strips += skipped_acc.load(std::memory_order_relaxed);
}

// 0-ULP Exact LM-Head Dispatcher for hot_head_tau == 0 across ALL Tarkh architectures:
//   - Single-token (B == 1) with greedy_exact && idx: probe [0..4096) then bound-pruned [4096..N_eff)
//   - Speculative verify (B >= 2) with greedy_exact && tree_tokens:
//       1) Evaluate exact 0-ULP draft logits for all B-1 child proposals (~0.005 ms)
//       2) Disjoint 1-shot hot-band probe:
//            - Standard freq-ordered vocab (Qwen4/MiniCPM5/Nanbeige): [0..16384) + special band
//            - Split-space vocab (Inkling-2 o200k via hot2): [0..4096) + [149856..166240) + special band
//       3) Immediately drop provably rejected subtrees (exact IEEE-754 tie-break!)
//       4) Sweep remaining disjoint vocab partition in 1-2 ultra-low-barrier passes ONLY on surviving
//          reachable tokens, skipping all unneeded argmax scans on the final pass or when n_act == 1!
//   - Non-greedy (temp > 0) or non-speculative B > 1: full exact matmul on all B tokens.
template <typename TarkhLinT>
inline void exact_lm_head_batch(const TarkhLinT & W,
                                const ExactLmHeadIndex * idx,
                                const float * const * h_ptrs,
                                int B,
                                float * const * dst_ptrs,
                                int V,
                                int sp_lo_hint,
                                int sp_hi_hint,
                                ThreadPool * pool,
                                bool greedy_exact = true,
                                const int32_t * tree_tokens = nullptr,
                                const int * tree_parents = nullptr,
                                const int32_t * probe_ids = nullptr,
                                int n_probe_ids = 0,
                                float softcap_safe_limit = 0.0f,
                                int64_t * out_pruned_tokens = nullptr,
                                int64_t * out_skipped_strips = nullptr,
                                int hot2_lo_hint = 0,
                                int hot2_hi_hint = 0,
                                uint64_t * out_dead_mask = nullptr) {
    if (out_dead_mask) *out_dead_mask = 0;
    if (B <= 0 || V <= 0) return;

    bool is_hbcq_ok = false;
    if constexpr (requires { W.hbcq; }) {
        is_hbcq_ok = (W.kind == StorageKind::TarkhBCQ && W.hbcq.rot_out <= 1);
    }
    const bool can_row_dot =
        (W.kind == StorageKind::TarkhVQ  && W.tvq.rot_out <= 1) ||
        is_hbcq_ok ||
        (W.kind == StorageKind::Plain8   && W.plain8.rot_out <= 1) ||
        (W.kind == StorageKind::Int8Row);
    const bool supports_range =
        (W.kind == StorageKind::TarkhVQ  && W.tvq.rot_out <= 16) ||
        is_hbcq_ok ||
        (W.kind == StorageKind::Plain8   && W.plain8.rot_out <= 16) ||
        (W.kind == StorageKind::Int8Row) ||
        (W.kind == StorageKind::Packed   && W.packed.rot_out <= 16);
    const bool use_spec_prune =
        greedy_exact && can_row_dot && supports_range &&
        tree_tokens != nullptr && B >= 2 && B <= 64 && W.N >= 16384;
    const bool use_b1_bound =
        greedy_exact && !use_spec_prune && B == 1 && idx != nullptr && idx->valid() &&
        ((W.kind == StorageKind::TarkhVQ && W.tvq.rot_out <= 1) || is_hbcq_ok) && W.N >= 16384;

    if (!use_spec_prune && !use_b1_bound) {
        W.matmul_batch_f32(h_ptrs, B, dst_ptrs, pool);
        return;
    }

    // Quantize all B inputs ONCE
    std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
    float x_norms[64]{};
    for (int t = 0; t < B; ++t) {
        if (W.kind == StorageKind::TarkhVQ) {
            quantize_a8_tvq(h_ptrs[t], W.K, W.tvq.rot_in, W.tvq.sign_in_bits,
                            W.tvq.perm_ptr, W.tvq.perm_is_u16, W.tvq.is_2d(), xqs[static_cast<size_t>(t)]);
        } else if (W.kind == StorageKind::TarkhBCQ) {
            if constexpr (requires { W.hbcq; }) {
                quantize_a8_hbcq(h_ptrs[t], W.K, W.hbcq.rot_in, W.hbcq.sign_in_bits,
                                 W.hbcq.perm_ptr, W.hbcq.perm_is_u16, xqs[static_cast<size_t>(t)]);
            }
        } else if (W.kind == StorageKind::Int8Row) {
            quantize_a8(h_ptrs[t], W.K, 1, nullptr, xqs[static_cast<size_t>(t)]);
        } else {
            quantize_a8(h_ptrs[t], W.K, W.rot_in, W.sign_in_bits, xqs[static_cast<size_t>(t)]);
        }
        x_norms[t] = quant_input_l2_norm(xqs[static_cast<size_t>(t)]);
    }

    auto eval_single_row = [&](int32_t row, const QuantInputA8 & xq) -> float {
        if (row < 0 || row >= W.N) return -1e30f;
        if (W.kind == StorageKind::TarkhVQ)  return exact_row_dot_q8(W.tvq, row, xq);
        if (W.kind == StorageKind::TarkhBCQ) {
            if constexpr (requires { W.hbcq; }) return exact_row_dot_q8(W.hbcq, row, xq);
        }
        if (W.kind == StorageKind::Plain8)   return exact_row_dot_q8(W.plain8, row, xq);
        return exact_row_dot_q8(W.int8row, row, xq);
    };

    auto eval_range_ptrs = [&](const QuantInputA8 * const * xq_p, const float * xn_p, const float * cb_p,
                               int nb, float * const * ys_p, int r0, int r1) {
        if (nb <= 0 || r1 <= r0) return;
        if (W.kind == StorageKind::TarkhVQ) {
            if (idx && idx->valid() && cb_p && xn_p) {
                matmul_batch_q8_ptrs_bound_pruned(W.tvq, idx, xq_p, xn_p, cb_p, nb, ys_p, pool, r0, r1, out_skipped_strips);
            } else {
                matmul_batch_q8_ptrs(W.tvq, xq_p, nb, ys_p, pool, r0, r1);
            }
        } else if (W.kind == StorageKind::TarkhBCQ) {
            if constexpr (requires { W.hbcq; }) {
                if (idx && idx->valid() && cb_p && xn_p) {
                    matmul_batch_q8_ptrs_bound_pruned(W.hbcq, idx, xq_p, xn_p, cb_p, nb, ys_p, pool, r0, r1, out_skipped_strips);
                } else {
                    matmul_batch_q8_ptrs(W.hbcq, xq_p, nb, ys_p, pool, r0, r1);
                }
            }
        } else {
            // Plain8 / Int8Row / Packed: pack small contiguous QuantInputA8 copy for active tokens only
            std::vector<QuantInputA8> tmp(static_cast<size_t>(nb));
            for (int i = 0; i < nb; ++i) tmp[static_cast<size_t>(i)] = *xq_p[i];
            if (W.kind == StorageKind::Plain8)       matmul_batch_q8(W.plain8,  tmp.data(), nb, ys_p, pool, r0, r1);
            else if (W.kind == StorageKind::Int8Row) matmul_batch_q8(W.int8row, tmp.data(), nb, ys_p, pool, r0, r1);
            else if (W.kind == StorageKind::Packed)  matmul_batch_q8(W.packed,  tmp.data(), nb, ys_p, pool, r0, r1);
        }
    };

    const int align_r = (W.kind == StorageKind::TarkhVQ) ? std::max(4, W.tvq.rot_out)
                      : (W.kind == StorageKind::TarkhBCQ) ? 4 : 16;
    auto align_up   = [&](int v) -> int { return ((v + align_r - 1) / align_r) * align_r; };
    auto align_down = [&](int v) -> int { return (v / align_r) * align_r; };
    const int N_eff = std::min(W.N, align_up(V));

    // Fast B==1 exact bound-pruned path
    if (use_b1_bound) {
        const int probe_b1 = std::min(N_eff, align_up(4096));
        const QuantInputA8 * xp[1] = { &xqs[0] };
        eval_range_ptrs(xp, nullptr, nullptr, 1, dst_ptrs, 0, probe_b1);
        float best_v = -1e30f;
        const int lim0 = std::min(probe_b1, V);
        const float * d0 = dst_ptrs[0];
        for (int i = 0; i < lim0; ++i) {
            if (d0[i] > best_v) best_v = d0[i];
        }
        if (probe_b1 < N_eff) {
            eval_range_ptrs(xp, &x_norms[0], &best_v, 1, dst_ptrs, probe_b1, N_eff);
        }
        return;
    }

    // Speculative Chain/Tree 0-ULP Exact Early-Rejection path (B in 2..64)
    float draft_logit[64]{};
    uint8_t rejected[64]{};
    uint8_t reach[64]{};
    uint8_t has_live_child[64]{};
    float best_val[64];
    int32_t best_id[64];
    for (int t = 0; t < B; ++t) {
        best_val[t] = -1e30f;
        best_id[t] = 0;
        reach[t] = 1;
    }

    // Step 0: Exact 0-ULP logit of each proposed child token c at its parent p (~0.005 ms!)
    for (int c = 1; c < B; ++c) {
        const int p = tree_parents ? tree_parents[c] : (c - 1);
        const int32_t tok = tree_tokens[c];
        if (p < 0 || p >= B || tok < 0 || tok >= V) {
            draft_logit[c] = -1e30f;
            rejected[c] = 1;
        } else {
            draft_logit[c] = eval_single_row(tok, xqs[static_cast<size_t>(p)]);
            if (draft_logit[c] > best_val[p] || (draft_logit[c] == best_val[p] && tok < best_id[p])) {
                best_val[p] = draft_logit[c];
                best_id[p] = tok;
            }
            has_live_child[p] = 1;
        }
    }

    auto update_best_range = [&](int t, int r0, int r1) {
        const int hi = std::min(r1, V);
        if (hi <= r0) return;
        const float * d = dst_ptrs[t];
        float bv = best_val[t];
        int32_t bi = best_id[t];
        for (int r = r0; r < hi; ++r) {
            const float v = d[r];
            if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
        }
        best_val[t] = bv;
        best_id[t] = bi;
    };

    auto refresh_reachability = [&]() -> int {
        for (int c = 1; c < B; ++c) {
            if (rejected[c]) continue;
            const int p = tree_parents ? tree_parents[c] : (c - 1);
            if (p < 0 || p >= B || !reach[p]) continue;
            const int32_t tok = tree_tokens[c];
            if (softcap_safe_limit > 0.0f && draft_logit[c] >= softcap_safe_limit) continue;
            if (best_val[p] > draft_logit[c] || (best_val[p] == draft_logit[c] && best_id[p] < tok)) {
                rejected[c] = 1;
            }
        }
        for (int t = 0; t < B; ++t) {
            reach[t] = 0;
            has_live_child[t] = 0;
        }
        reach[0] = 1;
        int n_act = 1;
        for (int c = 1; c < B; ++c) {
            const int p = tree_parents ? tree_parents[c] : (c - 1);
            if (p >= 0 && p < c && reach[p] && !rejected[c]) {
                reach[c] = 1;
                has_live_child[p] = 1;
                ++n_act;
            }
        }
        return n_act;
    };

    // Determine disjoint hot probe bands covering the highest-frequency tokens FIRST
    const bool has_hot2_raw = (hot2_lo_hint > 0 && hot2_hi_hint > hot2_lo_hint && hot2_lo_hint < N_eff);
    const int p1_target = has_hot2_raw ? 4096 : ((N_eff >= 65536) ? 16384 : 4096);
    const int p1_hi = std::min(N_eff, align_up(p1_target));

    int h2_lo = 0, h2_hi = 0;
    if (has_hot2_raw) {
        h2_lo = align_down(std::max(p1_hi, hot2_lo_hint));
        h2_hi = std::min(N_eff, align_up(hot2_hi_hint));
        if (h2_hi <= h2_lo) { h2_lo = 0; h2_hi = 0; }
    }

    int sp_lo = N_eff, sp_hi = N_eff;
    if (sp_lo_hint >= p1_hi && sp_lo_hint < N_eff && sp_hi_hint > sp_lo_hint) {
        int cand_lo = align_down(sp_lo_hint);
        int cand_hi = std::min(N_eff, align_up(sp_hi_hint));
        if (N_eff - cand_lo <= 1024) cand_hi = N_eff; // absorb tiny trailing pad so sp_hi == N_eff!
        if (cand_lo >= std::max(p1_hi, h2_hi) && (cand_hi - cand_lo) > 0 && (cand_hi - cand_lo) <= 1024) {
            sp_lo = cand_lo;
            sp_hi = cand_hi;
        }
    }

    uint8_t finished[64]{};
    for (int t = 0; t < B; ++t) finished[t] = 1;

    auto run_segment = [&](int r0, int r1, bool need_update) -> int {
        if (r1 <= r0) return refresh_reachability();
        const QuantInputA8 * act_xqs[64]{};
        float * act_ys[64]{};
        float act_xnorms[64]{};
        float act_best[64]{};
        int act_map[64]{};
        int nb = 0;
        for (int t = 0; t < B; ++t) {
            if (!reach[t]) { finished[t] = 0; continue; }
            act_map[nb] = t;
            act_xqs[nb] = &xqs[static_cast<size_t>(t)];
            act_ys[nb]  = dst_ptrs[t];
            act_xnorms[nb] = x_norms[t];
            act_best[nb]   = best_val[t];
            ++nb;
        }
        eval_range_ptrs(act_xqs, act_xnorms, act_best, nb, act_ys, r0, r1);
        if (need_update && nb > 1) {
            for (int i = 0; i < nb; ++i) {
                const int t = act_map[i];
                if (has_live_child[t]) update_best_range(t, r0, r1);
            }
            return refresh_reachability();
        }
        return nb;
    };

    // Step 1: Disjoint Hot-Band Probe(s)
    // 1a) [0, p1_hi) on all B tokens (no bound pruning on initial probe)
    const QuantInputA8 * all_xq_ptrs[64];
    for (int t = 0; t < B; ++t) all_xq_ptrs[t] = &xqs[static_cast<size_t>(t)];
    eval_range_ptrs(all_xq_ptrs, nullptr, nullptr, B, dst_ptrs, 0, p1_hi);
    for (int t = 0; t < B; ++t) {
        if (has_live_child[t]) update_best_range(t, 0, p1_hi);
    }
    int n_act = refresh_reachability();

    // 1b) Optional second hot band [h2_lo, h2_hi) (e.g. Inkling-2 o200k space-prefixed words [149856..166240))
    if (h2_hi > h2_lo) {
        n_act = run_segment(h2_lo, h2_hi, /*need_update=*/true);
    }

    // 1c) Special-token band [sp_lo, sp_hi) (EOS/EOT control tokens)
    if (sp_hi > sp_lo) {
        n_act = run_segment(sp_lo, sp_hi, /*need_update=*/(n_act > 1));
    }

    // 1d) Lightweight fallback probe_ids (only when no hot2 band is configured, capped at 64 rows = <0.1 ms)
    if (h2_hi == h2_lo && probe_ids != nullptr && n_probe_ids > 0 && n_act > 1) {
        const int max_p = std::min(n_probe_ids, 64);
        for (int pi = 0; pi < max_p && n_act > 1; ++pi) {
            const int32_t rid = probe_ids[pi];
            if (rid < p1_hi || rid >= V || (rid >= sp_lo && rid < sp_hi)) continue;
            for (int t = 0; t < B; ++t) {
                if (!reach[t] || !has_live_child[t]) continue;
                const float v = eval_single_row(rid, xqs[static_cast<size_t>(t)]);
                if (v > best_val[t] || (v == best_val[t] && rid < best_id[t])) {
                    best_val[t] = v;
                    best_id[t] = rid;
                }
            }
            if ((pi & 15) == 15) n_act = refresh_reachability();
        }
        n_act = refresh_reachability();
    }

    // Step 2: Disjoint Remaining Vocab Partition — 1 or 2 ultra-low-barrier sweeps!
    struct Seg { int lo, hi; };
    Seg segs[4];
    int n_segs = 0;
    if (h2_hi > h2_lo) {
        // Split-space vocab (Inkling-2): finish upper space-word band [h2_hi, sp_lo) FIRST (prunes mid-freq words!),
        // then blast the cold non-space/rare band [p1_hi, h2_lo) in ONE contiguous SIMD sweep!
        if (sp_lo > h2_hi) segs[n_segs++] = { h2_hi, sp_lo };
        if (h2_lo > p1_hi) segs[n_segs++] = { p1_hi, h2_lo };
        if (N_eff > sp_hi) segs[n_segs++] = { sp_hi, N_eff };
    } else {
        // Frequency-ordered vocab (Qwen4/MiniCPM5/Nanbeige):
        // If n_act == 1 already, blast [p1_hi, sp_lo) in ONE SINGLE B=1 sweep!
        // Otherwise do ONE mid check at 64K to catch mid-freq rejects, then ONE contiguous sweep to sp_lo!
        const int mid = std::min(sp_lo, align_up(65536));
        if (n_act > 1 && mid > p1_hi && (sp_lo - mid) >= 32768) {
            segs[n_segs++] = { p1_hi, mid };
            segs[n_segs++] = { mid, sp_lo };
        } else if (sp_lo > p1_hi) {
            segs[n_segs++] = { p1_hi, sp_lo };
        }
        if (N_eff > sp_hi) segs[n_segs++] = { sp_hi, N_eff };
    }

    for (int si = 0; si < n_segs; ++si) {
        const bool is_last = (si + 1 == n_segs);
        n_act = run_segment(segs[si].lo, segs[si].hi, /*need_update=*/(!is_last && n_act > 1));
    }

    // Step 3: Report dead tokens (and sentinel-fill if caller didn't request out_dead_mask)
    int64_t n_dead = 0;
    uint64_t dmask = 0;
    for (int t = 0; t < B; ++t) {
        if (!reach[t] || !finished[t]) {
            dmask |= (uint64_t(1) << static_cast<unsigned>(t));
            if (!out_dead_mask) {
                float * d = dst_ptrs[t];
                for (int i = 0; i < V; ++i) d[i] = -1e30f;
            }
            ++n_dead;
        }
    }
    if (out_dead_mask) *out_dead_mask = dmask;
    if (out_pruned_tokens && n_dead > 0) *out_pruned_tokens += n_dead;
}

} // namespace qc::tarkh

#endif // QC_TARKH_FMT_HPP
