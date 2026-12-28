// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// TARKH-BinKV v2 (Q8 x K1): INT8 Rotated Query x 1-bit FWHT H-BCQ1 Key Sparse Attention Index.
//
// Stores each KV head's centered 1-bit FWHT H-BCQ1 key representation in dense head-major
// cache-line-packed arrays:
//   - D <= 128 (e.g. D=96 zero-padded to 128, or D=128):
//       16 B sign bits + 4 B (mu_f16, a0_f16) = 20 B/tok (12.8x smaller than FP16!)
//   - D == 256:
//       32 B sign bits + 4 B (mu_f16, a0_f16) = 36 B/tok (14.2x smaller than FP16!)
//
// Key encoding:
//   k_rot = FWHT_orthonormal(pad(k_raw))
//   mu    = mean(k_rot),  k0 = k_rot - mu,  a0 = mean(|k0|),  bits = (k0 >= 0)
//   k_hat = mu + a0 * (2 * bits - 1)
//
// Query encoding (once per decode step per Q head):
//   q_rot   = FWHT_orthonormal(pad(q_raw))
//   q_scale = max(|q_rot|) / 127.0f,  q8 = round(q_rot / q_scale) in [-127, 127],  q_sum = sum(q8)
//   lut[j][m] = sum_{b=0..3} ((m & (1<<b)) ? +q8[4j+b] : -q8[4j+b])  (1 KB for D<=128, 2 KB for D=256)
//
// Exact unbiased Q8 x K1 inner-product estimate:
//   score(q, k_t) = q_scale * (mu_t * q_sum + a0_t * s_dot(q8, bits_t))
// Bit-identical across Scalar 4-bit Nibble-LUT, x86_64 AVX2, and ARM64 NEON/SDOT,
// with L1-resident exact buffered top-K selection (zero block bounding-box blur).

#pragma once

#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace qc {

static constexpr int kBinKvSink       = 32;
static constexpr int kBinKvLocal      = 256;
static constexpr int kBinKvPrefillBlk = 16;

inline constexpr int binkv_padded_dim(int head_dim) {
    return (head_dim <= 128) ? 128 : 256;
}

inline constexpr int binkv_n_words(int head_dim) {
    return (head_dim <= 128) ? 2 : 4;
}

// Per-token H-BCQ1 key metadata: centered mean mu and mean abs deviation a0 in FP16 (4 B/tok).
struct alignas(4) BinKvMeta {
    uint16_t mu_f16 = 0u;
    uint16_t a0_f16 = 0u;
};
static_assert(sizeof(BinKvMeta) == 4, "BinKvMeta must be 4 bytes");

// Pre-encoded INT8 rotated query + compact 4-bit nibble LUT (L1-resident).
struct alignas(64) BinKvQueryQ8 {
    alignas(64) int8_t  q8[256]      = {};
    alignas(64) int16_t lut[64][16]  = {};
    float q_scale = 0.0f;
    float q_sum   = 0.0f;
    int   n_bits  = 128;
    int   n_words = 2;
};

// Fast unscaled in-place radix-2/radix-4 Walsh-Hadamard transform for power-of-2 n (>= 4).
inline void fwht_unscaled_pow2(float * __restrict x, int n) {
    if (n <= 1) return;
    if (n == 2) {
        const float a = x[0], b = x[1];
        x[0] = a + b;
        x[1] = a - b;
        return;
    }

    // Fused radix-4 stage (covers len=1 and len=2 in registers)
    for (int i = 0; i < n; i += 4) {
        const float a = x[i + 0];
        const float b = x[i + 1];
        const float c = x[i + 2];
        const float d = x[i + 3];
        const float ab_p = a + b;
        const float ab_m = a - b;
        const float cd_p = c + d;
        const float cd_m = c - d;
        x[i + 0] = ab_p + cd_p;
        x[i + 1] = ab_m + cd_m;
        x[i + 2] = ab_p - cd_p;
        x[i + 3] = ab_m - cd_m;
    }

    // Remaining stages len = 4, 8, 16, ..., n/2 (all multiples of 4 floats)
    for (int len = 4; len < n; len <<= 1) {
        const int step = len << 1;
#if defined(__aarch64__)
        for (int i = 0; i < n; i += step) {
            float * __restrict p0 = x + i;
            float * __restrict p1 = x + i + len;
            for (int j = 0; j < len; j += 4) {
                const float32x4_t a = vld1q_f32(p0 + j);
                const float32x4_t b = vld1q_f32(p1 + j);
                vst1q_f32(p0 + j, vaddq_f32(a, b));
                vst1q_f32(p1 + j, vsubq_f32(a, b));
            }
        }
#elif defined(__AVX2__)
        if (len >= 8) {
            for (int i = 0; i < n; i += step) {
                float * __restrict p0 = x + i;
                float * __restrict p1 = x + i + len;
                for (int j = 0; j < len; j += 8) {
                    const __m256 a = _mm256_loadu_ps(p0 + j);
                    const __m256 b = _mm256_loadu_ps(p1 + j);
                    _mm256_storeu_ps(p0 + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(p1 + j, _mm256_sub_ps(a, b));
                }
            }
        } else {
            for (int i = 0; i < n; i += step) {
                float * __restrict p0 = x + i;
                float * __restrict p1 = x + i + len;
                const __m128 a = _mm_loadu_ps(p0);
                const __m128 b = _mm_loadu_ps(p1);
                _mm_storeu_ps(p0, _mm_add_ps(a, b));
                _mm_storeu_ps(p1, _mm_sub_ps(a, b));
            }
        }
#else
        for (int i = 0; i < n; i += step) {
            float * __restrict p0 = x + i;
            float * __restrict p1 = x + i + len;
            for (int j = 0; j < len; ++j) {
                const float a = p0[j];
                const float b = p1[j];
                p0[j] = a + b;
                p1[j] = a - b;
            }
        }
#endif
    }
}

// Orthonormal in-place Walsh-Hadamard transform (preserves L2 norm: ||FWHT(x)||_2 == ||x||_2).
inline void fwht_inplace_pow2(float * __restrict x, int n) {
    if (n <= 1) return;
    fwht_unscaled_pow2(x, n);
    float inv_sqrt_n = 1.0f;
    if (n == 128) {
        inv_sqrt_n = 0.08838834764831845f; // 1 / sqrt(128)
    } else if (n == 256) {
        inv_sqrt_n = 0.0625f;              // 1 / sqrt(256)
    } else {
        inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    }
#if defined(__aarch64__)
    const float32x4_t vs = vdupq_n_f32(inv_sqrt_n);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vs));
    }
    for (; i < n; ++i) x[i] *= inv_sqrt_n;
#elif defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(inv_sqrt_n);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    }
    for (; i < n; ++i) x[i] *= inv_sqrt_n;
#else
    for (int i = 0; i < n; ++i) x[i] *= inv_sqrt_n;
#endif
}

// Pack sign bits (x[i] >= 0.0f -> 1, else 0) into n_bits/64 uint64_t words.
// Bit ordering is 100% bit-identical across scalar, AVX2, and ARM64 NEON.
inline void binkv_pack_signs(const float * __restrict x, int n_bits, uint64_t * __restrict dst_bits) {
    const int n_words = n_bits >> 6;
#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    for (int w = 0; w < n_words; ++w) {
        const float * p = x + static_cast<size_t>(w) * 64u;
        uint64_t word = 0ULL;
        for (int b = 0; b < 8; ++b) {
            const __m256 v = _mm256_loadu_ps(p + static_cast<size_t>(b) * 8u);
            const uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v, vzero, _CMP_GE_OQ)));
            word |= static_cast<uint64_t>(m) << (b * 8);
        }
        dst_bits[w] = word;
    }
#elif defined(__aarch64__)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    static constexpr uint32_t kBitLo[4] = {1u, 2u, 4u, 8u};
    static constexpr uint32_t kBitHi[4] = {16u, 32u, 64u, 128u};
    const uint32x4_t vblo = vld1q_u32(kBitLo);
    const uint32x4_t vbhi = vld1q_u32(kBitHi);
    for (int w = 0; w < n_words; ++w) {
        const float * p = x + static_cast<size_t>(w) * 64u;
        uint64_t word = 0ULL;
        for (int b = 0; b < 8; ++b) {
            const float * q = p + static_cast<size_t>(b) * 8u;
            const uint32x4_t m0 = vandq_u32(vcgeq_f32(vld1q_f32(q + 0), vzero), vblo);
            const uint32x4_t m1 = vandq_u32(vcgeq_f32(vld1q_f32(q + 4), vzero), vbhi);
            const uint32_t bv = vaddvq_u32(vorrq_u32(m0, m1));
            word |= static_cast<uint64_t>(bv) << (b * 8);
        }
        dst_bits[w] = word;
    }
#else
    for (int w = 0; w < n_words; ++w) {
        const float * p = x + static_cast<size_t>(w) * 64u;
        uint64_t word = 0ULL;
        for (int j = 0; j < 64; ++j) {
            if (p[j] >= 0.0f) word |= (1ULL << j);
        }
        dst_bits[w] = word;
    }
#endif
}

// Deterministic balanced RHT sign-flip table (256 bits) to eliminate the FWHT[0] DC spike
// when keys/queries have non-zero channel bias (e.g., low-frequency RoPE dims).
// Since S = diag(+-1) is orthogonal, (H*S*q) . (H*S*k) == q . k exactly.
inline constexpr uint64_t kBinKvRhtSigns[4] = {
    0x9E3779B97F4A7C15ULL,
    0xBF58476D1CE4E5B9ULL,
    0x94D049BB133111EBULL,
    0xD6E8FEB86659FD93ULL
};

inline void binkv_apply_rht_signs(const float * __restrict src, int head_dim, int n_bits,
                                  float * __restrict dst) {
    for (int i = 0; i < head_dim; ++i) {
        const bool neg = ((kBinKvRhtSigns[i >> 6] >> (i & 63)) & 1ULL) != 0ULL;
        dst[i] = neg ? -src[i] : src[i];
    }
    if (head_dim < n_bits) {
        std::memset(dst + head_dim, 0, static_cast<size_t>(n_bits - head_dim) * sizeof(float));
    }
}

// Encode a single key vector k_raw[0..head_dim) into orthonormal RHT-FWHT centered 1-bit H-BCQ1:
//   bits = sign(H*S*k - mu), mu_f16 = fp16(mean(H*S*k)), a0_f16 = fp16(mean(|H*S*k - mu|)).
inline void binkv_encode_key(const float * __restrict k_raw, int head_dim,
                             uint64_t * __restrict dst_bits,
                             uint16_t * __restrict dst_mu_f16,
                             uint16_t * __restrict dst_a0_f16) {
    const int n_bits = binkv_padded_dim(head_dim);
    alignas(64) float tmp[256];
    binkv_apply_rht_signs(k_raw, head_dim, n_bits, tmp);
    fwht_inplace_pow2(tmp, n_bits);

    const float inv_n = (n_bits == 128) ? (1.0f / 128.0f) : (1.0f / 256.0f);
    float sum = 0.0f;
    for (int i = 0; i < n_bits; ++i) sum += tmp[i];
    const float mu = sum * inv_n;

    float abs_sum = 0.0f;
    for (int i = 0; i < n_bits; ++i) {
        const float k0 = tmp[i] - mu;
        tmp[i] = k0;
        abs_sum += std::fabs(k0);
    }
    const float a0 = abs_sum * inv_n;

    binkv_pack_signs(tmp, n_bits, dst_bits);
    *dst_mu_f16 = fp32_to_fp16(mu);
    *dst_a0_f16 = fp32_to_fp16(a0);
}

inline void binkv_encode_key(const float * __restrict k_raw, int head_dim,
                             uint64_t * __restrict dst_bits,
                             BinKvMeta * __restrict dst_meta) {
    binkv_encode_key(k_raw, head_dim, dst_bits, &dst_meta->mu_f16, &dst_meta->a0_f16);
}

// Encode a single query vector q_raw[0..head_dim) into INT8 (or 4-bit symmetric [-7, 7] when q4_mode=true)
// rotated query + 4-bit nibble LUT.
inline void binkv_encode_query_q8(const float * __restrict q_raw, int head_dim,
                                  BinKvQueryQ8 & dst, bool q4_mode = false) {
    const int n_bits = binkv_padded_dim(head_dim);
    dst.n_bits  = n_bits;
    dst.n_words = n_bits >> 6;

    alignas(64) float q_tmp[256];
    binkv_apply_rht_signs(q_raw, head_dim, n_bits, q_tmp);
    fwht_inplace_pow2(q_tmp, n_bits);

    float amax = 0.0f;
    for (int i = 0; i < n_bits; ++i) {
        const float av = std::fabs(q_tmp[i]);
        if (av > amax) amax = av;
    }

    const int   qmax_i  = q4_mode ? 7 : 127;
    const float qmax_f  = q4_mode ? 7.0f : 127.0f;
    const float q_scale = (amax > 0.0f) ? (amax / qmax_f) : 0.0f;
    const float inv_s   = (q_scale > 0.0f) ? (qmax_f / amax) : 0.0f;
    int32_t q_sum_i = 0;
    for (int i = 0; i < n_bits; ++i) {
        int v = static_cast<int>(std::lrintf(q_tmp[i] * inv_s));
        if (v > qmax_i) v = qmax_i;
        else if (v < -qmax_i) v = -qmax_i;
        dst.q8[i] = static_cast<int8_t>(v);
        q_sum_i += v;
    }
    dst.q_scale = q_scale;
    dst.q_sum   = static_cast<float>(q_sum_i);

    const int n_nib = n_bits >> 2;
    for (int j = 0; j < n_nib; ++j) {
        const int16_t q0 = static_cast<int16_t>(dst.q8[4 * j + 0]);
        const int16_t q1 = static_cast<int16_t>(dst.q8[4 * j + 1]);
        const int16_t q2 = static_cast<int16_t>(dst.q8[4 * j + 2]);
        const int16_t q3 = static_cast<int16_t>(dst.q8[4 * j + 3]);
        const int16_t p01 = static_cast<int16_t>(q0 + q1);
        const int16_t m01 = static_cast<int16_t>(q1 - q0);
        const int16_t p23 = static_cast<int16_t>(q2 + q3);
        const int16_t m23 = static_cast<int16_t>(q3 - q2);
        const int16_t lo[4] = { static_cast<int16_t>(-p01), static_cast<int16_t>(-m01), m01, p01 };
        const int16_t hi[4] = { static_cast<int16_t>(-p23), static_cast<int16_t>(-m23), m23, p23 };
        int16_t * L = dst.lut[j];
        L[ 0] = static_cast<int16_t>(hi[0] + lo[0]); L[ 1] = static_cast<int16_t>(hi[0] + lo[1]);
        L[ 2] = static_cast<int16_t>(hi[0] + lo[2]); L[ 3] = static_cast<int16_t>(hi[0] + lo[3]);
        L[ 4] = static_cast<int16_t>(hi[1] + lo[0]); L[ 5] = static_cast<int16_t>(hi[1] + lo[1]);
        L[ 6] = static_cast<int16_t>(hi[1] + lo[2]); L[ 7] = static_cast<int16_t>(hi[1] + lo[3]);
        L[ 8] = static_cast<int16_t>(hi[2] + lo[0]); L[ 9] = static_cast<int16_t>(hi[2] + lo[1]);
        L[10] = static_cast<int16_t>(hi[2] + lo[2]); L[11] = static_cast<int16_t>(hi[2] + lo[3]);
        L[12] = static_cast<int16_t>(hi[3] + lo[0]); L[13] = static_cast<int16_t>(hi[3] + lo[1]);
        L[14] = static_cast<int16_t>(hi[3] + lo[2]); L[15] = static_cast<int16_t>(hi[3] + lo[3]);
    }
}

namespace binkv_detail {

// Exact 4-bit nibble-LUT signed dot product for 128-bit keys (16 bytes -> 32 L1 lookups).
inline int32_t s_dot_lut_128(const uint8_t * __restrict kb, const int16_t (&lut)[64][16]) {
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < 16; i += 4) {
        const uint8_t b0 = kb[i + 0];
        const uint8_t b1 = kb[i + 1];
        const uint8_t b2 = kb[i + 2];
        const uint8_t b3 = kb[i + 3];
        s0 += lut[2 * i + 0][b0 & 0xFu] + lut[2 * i + 1][b0 >> 4];
        s1 += lut[2 * i + 2][b1 & 0xFu] + lut[2 * i + 3][b1 >> 4];
        s2 += lut[2 * i + 4][b2 & 0xFu] + lut[2 * i + 5][b2 >> 4];
        s3 += lut[2 * i + 6][b3 & 0xFu] + lut[2 * i + 7][b3 >> 4];
    }
    return (s0 + s1) + (s2 + s3);
}

// Exact 4-bit nibble-LUT signed dot product for 256-bit keys (32 bytes -> 64 L1 lookups).
inline int32_t s_dot_lut_256(const uint8_t * __restrict kb, const int16_t (&lut)[64][16]) {
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < 32; i += 4) {
        const uint8_t b0 = kb[i + 0];
        const uint8_t b1 = kb[i + 1];
        const uint8_t b2 = kb[i + 2];
        const uint8_t b3 = kb[i + 3];
        s0 += lut[2 * i + 0][b0 & 0xFu] + lut[2 * i + 1][b0 >> 4];
        s1 += lut[2 * i + 2][b1 & 0xFu] + lut[2 * i + 3][b1 >> 4];
        s2 += lut[2 * i + 4][b2 & 0xFu] + lut[2 * i + 5][b2 >> 4];
        s3 += lut[2 * i + 6][b3 & 0xFu] + lut[2 * i + 7][b3 >> 4];
    }
    return (s0 + s1) + (s2 + s3);
}

#if defined(__AVX2__)
// Expand 32 packed sign bits into 32 signed int8 lanes: bit==1 -> +1, bit==0 -> -1.
inline __m256i avx2_expand_32bits_to_sgn(uint32_t w32) {
    const __m256i kByteIdx = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i kBitMask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    const __m256i kZero = _mm256_setzero_si256();
    const __m256i kOnes = _mm256_set1_epi8(1);
    const __m256i shuf = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(w32)), kByteIdx);
    const __m256i is_zero = _mm256_cmpeq_epi8(_mm256_and_si256(shuf, kBitMask), kZero);
    return _mm256_or_si256(is_zero, kOnes);
}

inline int32_t avx2_hsum_epi16(__m256i acc16) {
    const __m256i s32 = _mm256_madd_epi16(acc16, _mm256_set1_epi16(1));
    const __m128i lo = _mm256_castsi256_si128(s32);
    const __m128i hi = _mm256_extracti128_si256(s32, 1);
    __m128i v = _mm_add_epi32(lo, hi);
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(v);
}

inline int32_t s_dot_avx2_128(const uint8_t * __restrict kb, const int8_t * __restrict q8) {
    uint32_t w0, w1, w2, w3;
    std::memcpy(&w0, kb +  0, 4);
    std::memcpy(&w1, kb +  4, 4);
    std::memcpy(&w2, kb +  8, 4);
    std::memcpy(&w3, kb + 12, 4);
    const __m256i kOnes = _mm256_set1_epi8(1);
    const __m256i p0 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0)), avx2_expand_32bits_to_sgn(w0));
    const __m256i p1 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32)), avx2_expand_32bits_to_sgn(w1));
    const __m256i p2 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 64)), avx2_expand_32bits_to_sgn(w2));
    const __m256i p3 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 96)), avx2_expand_32bits_to_sgn(w3));
    const __m256i a01 = _mm256_add_epi16(_mm256_maddubs_epi16(kOnes, p0), _mm256_maddubs_epi16(kOnes, p1));
    const __m256i a23 = _mm256_add_epi16(_mm256_maddubs_epi16(kOnes, p2), _mm256_maddubs_epi16(kOnes, p3));
    return avx2_hsum_epi16(_mm256_add_epi16(a01, a23));
}

inline int32_t s_dot_avx2_256(const uint8_t * __restrict kb, const int8_t * __restrict q8) {
    const __m256i kOnes = _mm256_set1_epi8(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (int c = 0; c < 8; c += 2) {
        uint32_t wa, wb;
        std::memcpy(&wa, kb + c * 4, 4);
        std::memcpy(&wb, kb + (c + 1) * 4, 4);
        const __m256i pa = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + c * 32)),       avx2_expand_32bits_to_sgn(wa));
        const __m256i pb = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + (c + 1) * 32)), avx2_expand_32bits_to_sgn(wb));
        acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(kOnes, pa));
        acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(kOnes, pb));
    }
    return avx2_hsum_epi16(_mm256_add_epi16(acc0, acc1));
}
#endif

#if defined(__aarch64__)
inline int32_t s_dot_neon_128(const uint8_t * __restrict kb, const int8_t * __restrict q8) {
    static constexpr uint8_t kBitMaskA[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    static constexpr uint8_t kIdx[8][16] = {
        { 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1},
        { 2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3},
        { 4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5},
        { 6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7},
        { 8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9},
        {10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11},
        {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13},
        {14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15}
    };
    const uint8x16_t kb16 = vld1q_u8(kb);
    const uint8x16_t vmask = vld1q_u8(kBitMaskA);
#if defined(__ARM_FEATURE_DOTPROD)
    const int8x16_t vp1 = vdupq_n_s8(1);
    const int8x16_t vm1 = vdupq_n_s8(-1);
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    for (int c = 0; c < 8; c += 2) {
        const uint8x16_t t0 = vtstq_u8(vqtbl1q_u8(kb16, vld1q_u8(kIdx[c + 0])), vmask);
        const uint8x16_t t1 = vtstq_u8(vqtbl1q_u8(kb16, vld1q_u8(kIdx[c + 1])), vmask);
        acc0 = vdotq_s32(acc0, vbslq_s8(t0, vp1, vm1), vld1q_s8(q8 + (c + 0) * 16));
        acc1 = vdotq_s32(acc1, vbslq_s8(t1, vp1, vm1), vld1q_s8(q8 + (c + 1) * 16));
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
#else
    int16x8_t acc0 = vdupq_n_s16(0), acc1 = vdupq_n_s16(0);
    for (int c = 0; c < 8; c += 2) {
        const uint8x16_t t0 = vtstq_u8(vqtbl1q_u8(kb16, vld1q_u8(kIdx[c + 0])), vmask);
        const uint8x16_t t1 = vtstq_u8(vqtbl1q_u8(kb16, vld1q_u8(kIdx[c + 1])), vmask);
        const int8x16_t q0 = vld1q_s8(q8 + (c + 0) * 16);
        const int8x16_t q1 = vld1q_s8(q8 + (c + 1) * 16);
        acc0 = vpadalq_s8(acc0, vbslq_s8(t0, q0, vnegq_s8(q0)));
        acc1 = vpadalq_s8(acc1, vbslq_s8(t1, q1, vnegq_s8(q1)));
    }
    return static_cast<int32_t>(vaddvq_s16(vaddq_s16(acc0, acc1)));
#endif
}

inline int32_t s_dot_neon_256(const uint8_t * __restrict kb, const int8_t * __restrict q8) {
    return s_dot_neon_128(kb, q8) + s_dot_neon_128(kb + 16, q8 + 128);
}
#endif

// Unpack 4 BinKvMeta entries -> mu[4], a0[4] in FP32.
inline void load_4_meta_f32(const BinKvMeta * __restrict m4, float mu[4], float a0[4]) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const float16x4x2_t h = vld2_f16(reinterpret_cast<const __fp16 *>(m4));
    vst1q_f32(mu, vcvt_f32_f16(h.val[0]));
    vst1q_f32(a0, vcvt_f32_f16(h.val[1]));
#elif defined(__F16C__) && defined(__AVX2__)
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(m4)); // [mu0,a00,mu1,a01,mu2,a02,mu3,a03]
    const __m256 f8 = _mm256_cvtph_ps(raw);
    const __m128 lo = _mm256_castps256_ps128(f8);
    const __m128 hi = _mm256_extractf128_ps(f8, 1);
    _mm_storeu_ps(mu, _mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0)));
    _mm_storeu_ps(a0, _mm_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1)));
#else
    for (int i = 0; i < 4; ++i) {
        mu[i] = fp16_to_fp32(m4[i].mu_f16);
        a0[i] = fp16_to_fp32(m4[i].a0_f16);
    }
#endif
}

inline int32_t s_dot_fast_128(const uint8_t * __restrict kb, const BinKvQueryQ8 & q) {
#if defined(__AVX2__)
    return s_dot_avx2_128(kb, q.q8);
#elif defined(__aarch64__)
    return s_dot_neon_128(kb, q.q8);
#else
    return s_dot_lut_128(kb, q.lut);
#endif
}

inline int32_t s_dot_fast_256(const uint8_t * __restrict kb, const BinKvQueryQ8 & q) {
#if defined(__AVX2__)
    return s_dot_avx2_256(kb, q.q8);
#elif defined(__aarch64__)
    return s_dot_neon_256(kb, q.q8);
#else
    return s_dot_lut_256(kb, q.lut);
#endif
}

// Score 4 contiguous 128-bit tokens [0..3] against 1 Q8 query (1 cache line = 64 B bits + 16 B meta).
inline void score_4tok_128(const uint64_t * __restrict k_bits_4,
                           const BinKvMeta * __restrict k_meta_4,
                           const BinKvQueryQ8 & q,
                           float out[4]) {
    const uint8_t * kp = reinterpret_cast<const uint8_t *>(k_bits_4);
    float mu[4], a0[4];
    load_4_meta_f32(k_meta_4, mu, a0);
    const float qs = q.q_scale;
    const float qsum = q.q_sum;
#if defined(__AVX2__)
    const __m256i vq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 +  0));
    const __m256i vq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 + 32));
    const __m256i vq2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 + 64));
    const __m256i vq3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 + 96));
    const __m256i kOnes = _mm256_set1_epi8(1);
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    __m256i s32[4];
    for (int t = 0; t < 4; ++t) {
        const uint8_t * kb = kp + t * 16;
        uint32_t w0, w1, w2, w3;
        std::memcpy(&w0, kb +  0, 4);
        std::memcpy(&w1, kb +  4, 4);
        std::memcpy(&w2, kb +  8, 4);
        std::memcpy(&w3, kb + 12, 4);
        const __m256i a01 = _mm256_add_epi16(
            _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq0, avx2_expand_32bits_to_sgn(w0))),
            _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq1, avx2_expand_32bits_to_sgn(w1))));
        const __m256i a23 = _mm256_add_epi16(
            _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq2, avx2_expand_32bits_to_sgn(w2))),
            _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq3, avx2_expand_32bits_to_sgn(w3))));
        s32[t] = _mm256_madd_epi16(_mm256_add_epi16(a01, a23), kOnes16);
    }
    const __m256i h01 = _mm256_hadd_epi32(s32[0], s32[1]);
    const __m256i h23 = _mm256_hadd_epi32(s32[2], s32[3]);
    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    const __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
    const __m128 vmu = _mm_loadu_ps(mu);
    const __m128 va0 = _mm_loadu_ps(a0);
    const __m128 vdot = _mm_cvtepi32_ps(d4);
    const __m128 vsum = _mm_add_ps(_mm_mul_ps(vmu, _mm_set1_ps(qsum)), _mm_mul_ps(va0, vdot));
    _mm_storeu_ps(out, _mm_mul_ps(_mm_set1_ps(qs), vsum));
#else
    const int32_t d0 = s_dot_fast_128(kp +  0, q);
    const int32_t d1 = s_dot_fast_128(kp + 16, q);
    const int32_t d2 = s_dot_fast_128(kp + 32, q);
    const int32_t d3 = s_dot_fast_128(kp + 48, q);
    out[0] = qs * (mu[0] * qsum + a0[0] * static_cast<float>(d0));
    out[1] = qs * (mu[1] * qsum + a0[1] * static_cast<float>(d1));
    out[2] = qs * (mu[2] * qsum + a0[2] * static_cast<float>(d2));
    out[3] = qs * (mu[3] * qsum + a0[3] * static_cast<float>(d3));
#endif
}

// Score 4 contiguous 256-bit tokens [0..3] against 1 Q8 query (2 cache lines = 128 B bits + 16 B meta).
inline void score_4tok_256(const uint64_t * __restrict k_bits_4,
                           const BinKvMeta * __restrict k_meta_4,
                           const BinKvQueryQ8 & q,
                           float out[4]) {
    const uint8_t * kp = reinterpret_cast<const uint8_t *>(k_bits_4);
    float mu[4], a0[4];
    load_4_meta_f32(k_meta_4, mu, a0);
    const float qs = q.q_scale;
    const float qsum = q.q_sum;
#if defined(__AVX2__)
    const __m256i vq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 +   0));
    const __m256i vq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 +  32));
    const __m256i vq2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 +  64));
    const __m256i vq3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 +  96));
    const __m256i vq4 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 + 128));
    const __m256i vq5 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 + 160));
    const __m256i vq6 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 + 192));
    const __m256i vq7 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.q8 + 224));
    const __m256i kOnes = _mm256_set1_epi8(1);
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    __m256i s32[4];
    for (int t = 0; t < 4; ++t) {
        const uint8_t * kb = kp + t * 32;
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        std::memcpy(&w0, kb +  0, 4); std::memcpy(&w1, kb +  4, 4);
        std::memcpy(&w2, kb +  8, 4); std::memcpy(&w3, kb + 12, 4);
        std::memcpy(&w4, kb + 16, 4); std::memcpy(&w5, kb + 20, 4);
        std::memcpy(&w6, kb + 24, 4); std::memcpy(&w7, kb + 28, 4);
        __m256i a01 = _mm256_add_epi16(
            _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq0, avx2_expand_32bits_to_sgn(w0))),
            _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq1, avx2_expand_32bits_to_sgn(w1))));
        __m256i a23 = _mm256_add_epi16(
            _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq2, avx2_expand_32bits_to_sgn(w2))),
            _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq3, avx2_expand_32bits_to_sgn(w3))));
        a01 = _mm256_add_epi16(a01, _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq4, avx2_expand_32bits_to_sgn(w4))));
        a23 = _mm256_add_epi16(a23, _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq5, avx2_expand_32bits_to_sgn(w5))));
        a01 = _mm256_add_epi16(a01, _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq6, avx2_expand_32bits_to_sgn(w6))));
        a23 = _mm256_add_epi16(a23, _mm256_maddubs_epi16(kOnes, _mm256_sign_epi8(vq7, avx2_expand_32bits_to_sgn(w7))));
        s32[t] = _mm256_madd_epi16(_mm256_add_epi16(a01, a23), kOnes16);
    }
    const __m256i h01 = _mm256_hadd_epi32(s32[0], s32[1]);
    const __m256i h23 = _mm256_hadd_epi32(s32[2], s32[3]);
    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    const __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
    const __m128 vmu = _mm_loadu_ps(mu);
    const __m128 va0 = _mm_loadu_ps(a0);
    const __m128 vdot = _mm_cvtepi32_ps(d4);
    const __m128 vsum = _mm_add_ps(_mm_mul_ps(vmu, _mm_set1_ps(qsum)), _mm_mul_ps(va0, vdot));
    _mm_storeu_ps(out, _mm_mul_ps(_mm_set1_ps(qs), vsum));
#else
    const int32_t d0 = s_dot_fast_256(kp +  0, q);
    const int32_t d1 = s_dot_fast_256(kp + 32, q);
    const int32_t d2 = s_dot_fast_256(kp + 64, q);
    const int32_t d3 = s_dot_fast_256(kp + 96, q);
    out[0] = qs * (mu[0] * qsum + a0[0] * static_cast<float>(d0));
    out[1] = qs * (mu[1] * qsum + a0[1] * static_cast<float>(d1));
    out[2] = qs * (mu[2] * qsum + a0[2] * static_cast<float>(d2));
    out[3] = qs * (mu[3] * qsum + a0[3] * static_cast<float>(d3));
#endif
}

// Score 1 token against `n_q` Q8 heads reusing the SAME L1-hot `kb` sign expansion!
inline void score_1tok_group_dots(const uint8_t * __restrict kb, int n_words,
                                  const BinKvQueryQ8 * __restrict qs, int n_q,
                                  int32_t * __restrict out_dots) {
#if defined(__AVX2__)
    const __m256i kOnes = _mm256_set1_epi8(1);
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const int n_chunks = (n_words == 2) ? 4 : 8;
    __m256i sgn[8];
    for (int c = 0; c < n_chunks; ++c) {
        uint32_t w;
        std::memcpy(&w, kb + c * 4, 4);
        sgn[c] = avx2_expand_32bits_to_sgn(w);
    }
    int q = 0;
    for (; q + 3 < n_q; q += 4) {
        __m256i s32[4];
        for (int k = 0; k < 4; ++k) {
            const int8_t * q8 = qs[q + k].q8;
            __m256i a0 = _mm256_setzero_si256();
            __m256i a1 = _mm256_setzero_si256();
            for (int c = 0; c < n_chunks; c += 2) {
                const __m256i p0 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + (c + 0) * 32)), sgn[c + 0]);
                const __m256i p1 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + (c + 1) * 32)), sgn[c + 1]);
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(kOnes, p0));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(kOnes, p1));
            }
            s32[k] = _mm256_madd_epi16(_mm256_add_epi16(a0, a1), kOnes16);
        }
        const __m256i h01 = _mm256_hadd_epi32(s32[0], s32[1]);
        const __m256i h23 = _mm256_hadd_epi32(s32[2], s32[3]);
        const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
        const __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out_dots + q), d4);
    }
    for (; q < n_q; ++q) {
        const int8_t * q8 = qs[q].q8;
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        for (int c = 0; c < n_chunks; c += 2) {
            const __m256i p0 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + (c + 0) * 32)), sgn[c + 0]);
            const __m256i p1 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + (c + 1) * 32)), sgn[c + 1]);
            a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(kOnes, p0));
            a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(kOnes, p1));
        }
        out_dots[q] = avx2_hsum_epi16(_mm256_add_epi16(a0, a1));
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    static constexpr uint8_t kBitMaskA[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    static constexpr uint8_t kIdx[8][16] = {
        { 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1},
        { 2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3},
        { 4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5},
        { 6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7},
        { 8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9},
        {10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11},
        {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13},
        {14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15}
    };
    const uint8x16_t vmask = vld1q_u8(kBitMaskA);
    const int8x16_t vp1 = vdupq_n_s8(1);
    const int8x16_t vm1 = vdupq_n_s8(-1);
    const int n_halves = (n_words == 2) ? 1 : 2;
    int8x16_t sgn[16];
    for (int h = 0; h < n_halves; ++h) {
        const uint8x16_t kb16 = vld1q_u8(kb + h * 16);
        for (int c = 0; c < 8; ++c) {
            const uint8x16_t t = vtstq_u8(vqtbl1q_u8(kb16, vld1q_u8(kIdx[c])), vmask);
            sgn[h * 8 + c] = vbslq_s8(t, vp1, vm1);
        }
    }
    const int n_segs = n_halves * 8;
    for (int q = 0; q < n_q; ++q) {
        const int8_t * q8 = qs[q].q8;
        int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
        for (int c = 0; c < n_segs; c += 2) {
            acc0 = vdotq_s32(acc0, sgn[c + 0], vld1q_s8(q8 + (c + 0) * 16));
            acc1 = vdotq_s32(acc1, sgn[c + 1], vld1q_s8(q8 + (c + 1) * 16));
        }
        out_dots[q] = vaddvq_s32(vaddq_s32(acc0, acc1));
    }
#else
    if (n_words == 2) {
        for (int q = 0; q < n_q; ++q) out_dots[q] = s_dot_fast_128(kb, qs[q]);
    } else {
        for (int q = 0; q < n_q; ++q) out_dots[q] = s_dot_fast_256(kb, qs[q]);
    }
#endif
}

// Exact L1-cached streaming top-K collector using 64-bit order-preserving keys
// (top 32 bits: monotonic float order, low 32 bits: unique token index up to 4B).
struct ExactTopK {
    int k = 0;
    int cap = 0;
    uint64_t thresh_key = 0ULL;
    float thresh_f = -1e30f;
    bool has_thresh = false;
    std::vector<uint64_t> buf;

    static inline uint32_t float_to_ordered_u32(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(uint32_t));
        const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return u ^ mask;
    }

    static inline float ordered_u32_to_float(uint32_t o) {
        const uint32_t mask = (o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
        const uint32_t u = o ^ mask;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    }

    static inline uint64_t pack_key(float score, int tok_id) {
        return (static_cast<uint64_t>(float_to_ordered_u32(score)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(tok_id));
    }

    void reset(int budget) {
        k = budget;
        cap = std::max(budget * 2, 64);
        thresh_key = 0ULL;
        thresh_f = -1e30f;
        has_thresh = false;
        buf.clear();
        if (static_cast<int>(buf.capacity()) < cap) {
            buf.reserve(static_cast<size_t>(cap));
        }
    }

    inline void compact() {
        if (k <= 0 || static_cast<int>(buf.size()) <= k) return;
        std::nth_element(buf.begin(), buf.begin() + (k - 1), buf.end(), std::greater<uint64_t>());
        thresh_key = buf[static_cast<size_t>(k - 1)];
        thresh_f = ordered_u32_to_float(static_cast<uint32_t>(thresh_key >> 32));
        buf.resize(static_cast<size_t>(k));
        has_thresh = true;
    }

    inline void push(float score, int tok_id) {
        if (!std::isfinite(score)) return;
        if (has_thresh && score < thresh_f) return;
        const uint64_t key = pack_key(score, tok_id);
        if (!has_thresh || key > thresh_key) {
            buf.push_back(key);
            if (static_cast<int>(buf.size()) >= cap) {
                compact();
            }
        }
    }

    inline void finish_append_sorted(std::vector<int> & dst) {
        if (k <= 0) {
            buf.clear();
            return;
        }
        if (static_cast<int>(buf.size()) > k) {
            std::nth_element(buf.begin(), buf.begin() + k, buf.end(), std::greater<uint64_t>());
            buf.resize(static_cast<size_t>(k));
        }
        const size_t start = dst.size();
        for (uint64_t key : buf) {
            dst.push_back(static_cast<int>(key & 0xFFFFFFFFu));
        }
        std::sort(dst.begin() + static_cast<std::ptrdiff_t>(start), dst.end());
    }
};

} // namespace binkv_detail

// Exact single-token TARKH-BinKV v2 (Q8 x K1) score using 4-bit nibble LUT.
inline float binkv_score_token_lut(const BinKvQueryQ8 & q,
                                   const uint64_t * __restrict k_bits,
                                   const BinKvMeta & meta, int n_words) {
    const uint8_t * kb = reinterpret_cast<const uint8_t *>(k_bits);
    const int32_t s_dot = (n_words == 2)
        ? binkv_detail::s_dot_lut_128(kb, q.lut)
        : binkv_detail::s_dot_lut_256(kb, q.lut);
    return q.q_scale * (fp16_to_fp32(meta.mu_f16) * q.q_sum +
                        fp16_to_fp32(meta.a0_f16) * static_cast<float>(s_dot));
}

// Fast SIMD/LUT single-token TARKH-BinKV v2 (Q8 x K1) score (0-ULP identical to binkv_score_token_lut).
inline float binkv_score_token(const BinKvQueryQ8 & q,
                               const uint64_t * __restrict k_bits,
                               const BinKvMeta & meta, int n_words) {
    const uint8_t * kb = reinterpret_cast<const uint8_t *>(k_bits);
    const int32_t s_dot = (n_words == 2)
        ? binkv_detail::s_dot_fast_128(kb, q)
        : binkv_detail::s_dot_fast_256(kb, q);
    return q.q_scale * (fp16_to_fp32(meta.mu_f16) * q.q_sum +
                        fp16_to_fp32(meta.a0_f16) * static_cast<float>(s_dot));
}

// Single-Q-head exact TARKH-BinKV v2 (Q8 x K1) token selection.
// Keeps [0..k_sink) + top-budget middle tokens [k_sink..seq_len-k_local) sorted ascending
// + [seq_len-k_local..seq_len). Returns false if dense scan should be used instead.
inline bool binkv_select_topk_tokens(
    const uint64_t * __restrict k_bits,
    const BinKvMeta * __restrict k_meta,
    const BinKvQueryQ8 & q,
    int n_words,
    int seq_len,
    int budget,
    std::vector<int> & out_tokens,
    int k_sink = kBinKvSink,
    int k_local = kBinKvLocal) {
    if (budget <= 0 || seq_len <= k_sink + k_local + budget) {
        return false;
    }
    const int mid_start = k_sink;
    const int mid_end   = seq_len - k_local;

    static thread_local binkv_detail::ExactTopK topk;
    topk.reset(budget);

    int t = mid_start;
    if (n_words == 2) {
        for (; t + 3 < mid_end; t += 4) {
            float sc[4];
            binkv_detail::score_4tok_128(k_bits + static_cast<size_t>(t) * 2u, k_meta + t, q, sc);
            if (!topk.has_thresh || sc[0] >= topk.thresh_f) topk.push(sc[0], t + 0);
            if (!topk.has_thresh || sc[1] >= topk.thresh_f) topk.push(sc[1], t + 1);
            if (!topk.has_thresh || sc[2] >= topk.thresh_f) topk.push(sc[2], t + 2);
            if (!topk.has_thresh || sc[3] >= topk.thresh_f) topk.push(sc[3], t + 3);
        }
        for (; t < mid_end; ++t) {
            const float sc = binkv_score_token(q, k_bits + static_cast<size_t>(t) * 2u, k_meta[t], 2);
            topk.push(sc, t);
        }
    } else {
        for (; t + 3 < mid_end; t += 4) {
            float sc[4];
            binkv_detail::score_4tok_256(k_bits + static_cast<size_t>(t) * 4u, k_meta + t, q, sc);
            if (!topk.has_thresh || sc[0] >= topk.thresh_f) topk.push(sc[0], t + 0);
            if (!topk.has_thresh || sc[1] >= topk.thresh_f) topk.push(sc[1], t + 1);
            if (!topk.has_thresh || sc[2] >= topk.thresh_f) topk.push(sc[2], t + 2);
            if (!topk.has_thresh || sc[3] >= topk.thresh_f) topk.push(sc[3], t + 3);
        }
        for (; t < mid_end; ++t) {
            const float sc = binkv_score_token(q, k_bits + static_cast<size_t>(t) * static_cast<size_t>(n_words), k_meta[t], n_words);
            topk.push(sc, t);
        }
    }

    out_tokens.clear();
    out_tokens.reserve(static_cast<size_t>(k_sink + budget + k_local));
    for (int i = 0; i < k_sink; ++i) out_tokens.push_back(i);
    topk.finish_append_sorted(out_tokens);
    for (int i = mid_end; i < seq_len; ++i) out_tokens.push_back(i);
    return true;
}

// Multi-Q-head GQA group TARKH-BinKV v2 (Q8 x K1) token selection (Softmax-Calibrated Max across n_q heads).
// Calibrates each Q-head's unbiased logit estimate (q.k / sqrt(D)) against its own sink+local peak rmax[q],
// ensuring a retrieval head is never drowned out by a high-norm sink/punctuation sibling head,
// while sharing a single L1 load + sign expansion of k_bits[t] across all n_q heads!
inline bool binkv_select_topk_tokens_group(
    const uint64_t * __restrict k_bits,
    const BinKvMeta * __restrict k_meta,
    const BinKvQueryQ8 * __restrict qs,
    int n_q,
    int head_dim,
    int n_words,
    int seq_len,
    int budget,
    std::vector<int> & out_tokens,
    int k_sink = kBinKvSink,
    int k_local = kBinKvLocal) {
    if (n_q <= 0 || budget <= 0 || seq_len <= k_sink + k_local + budget) {
        return false;
    }
    if (n_q == 1) {
        return binkv_select_topk_tokens(k_bits, k_meta, qs[0], n_words, seq_len, budget,
                                        out_tokens, k_sink, k_local);
    }

    const int mid_start = k_sink;
    const int mid_end   = seq_len - k_local;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(std::max(1, head_dim)));

    static constexpr int kStackQ = 64;
    float q_scale_stack[kStackQ];
    float q_mu_stack[kStackQ];
    float rmax_stack[kStackQ];
    int32_t dots_stack[kStackQ];
    std::vector<float> q_scale_heap, q_mu_heap, rmax_heap;
    std::vector<int32_t> dots_heap;
    float * q_scale = q_scale_stack;
    float * q_mu    = q_mu_stack;
    float * rmax    = rmax_stack;
    int32_t * dots  = dots_stack;
    if (n_q > kStackQ) {
        q_scale_heap.resize(static_cast<size_t>(n_q));
        q_mu_heap.resize(static_cast<size_t>(n_q));
        rmax_heap.resize(static_cast<size_t>(n_q));
        dots_heap.resize(static_cast<size_t>(n_q));
        q_scale = q_scale_heap.data();
        q_mu    = q_mu_heap.data();
        rmax    = rmax_heap.data();
        dots    = dots_heap.data();
    }
    for (int q = 0; q < n_q; ++q) {
        const float ls = qs[q].q_scale * inv_sqrt_d;
        q_scale[q] = ls;
        q_mu[q]    = ls * qs[q].q_sum;
        rmax[q]    = -1e30f;
    }

    const size_t k_stride_b = static_cast<size_t>(n_words) * sizeof(uint64_t);
    const uint8_t * k_bytes = reinterpret_cast<const uint8_t *>(k_bits);

    // Calibrate per-head softmax baseline rmax[q] over sinks + local tokens.
    auto update_rmax_range = [&](int t_lo, int t_hi) {
        int t = t_lo;
        for (; t + 3 < t_hi; t += 4) {
            float mu[4], a0[4];
            binkv_detail::load_4_meta_f32(k_meta + t, mu, a0);
            for (int j = 0; j < 4; ++j) {
                binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t + j) * k_stride_b, n_words, qs, n_q, dots);
                const float muj = mu[j];
                const float a0j = a0[j];
                for (int q = 0; q < n_q; ++q) {
                    const float v = muj * q_mu[q] + a0j * (q_scale[q] * static_cast<float>(dots[q]));
                    if (v > rmax[q]) rmax[q] = v;
                }
            }
        }
        for (; t < t_hi; ++t) {
            const float mut = fp16_to_fp32(k_meta[t].mu_f16);
            const float a0t = fp16_to_fp32(k_meta[t].a0_f16);
            binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t) * k_stride_b, n_words, qs, n_q, dots);
            for (int q = 0; q < n_q; ++q) {
                const float v = mut * q_mu[q] + a0t * (q_scale[q] * static_cast<float>(dots[q]));
                if (v > rmax[q]) rmax[q] = v;
            }
        }
    };
    update_rmax_range(0, mid_start);
    update_rmax_range(mid_end, seq_len);

    static thread_local binkv_detail::ExactTopK topk;
    topk.reset(budget);

    int t = mid_start;
    for (; t + 3 < mid_end; t += 4) {
        float mu[4], a0[4];
        binkv_detail::load_4_meta_f32(k_meta + t, mu, a0);
        for (int j = 0; j < 4; ++j) {
            binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t + j) * k_stride_b, n_words, qs, n_q, dots);
            const float muj = mu[j];
            const float a0j = a0[j];
            float best = -1e30f;
            for (int q = 0; q < n_q; ++q) {
                const float r = (muj * q_mu[q] + a0j * (q_scale[q] * static_cast<float>(dots[q]))) - rmax[q];
                if (r > best) best = r;
            }
            if (!topk.has_thresh || best >= topk.thresh_f) topk.push(best, t + j);
        }
    }
    for (; t < mid_end; ++t) {
        const float mut = fp16_to_fp32(k_meta[t].mu_f16);
        const float a0t = fp16_to_fp32(k_meta[t].a0_f16);
        binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t) * k_stride_b, n_words, qs, n_q, dots);
        float best = -1e30f;
        for (int q = 0; q < n_q; ++q) {
            const float r = (mut * q_mu[q] + a0t * (q_scale[q] * static_cast<float>(dots[q]))) - rmax[q];
            if (r > best) best = r;
        }
        topk.push(best, t);
    }

    out_tokens.clear();
    out_tokens.reserve(static_cast<size_t>(k_sink + budget + k_local));
    for (int i = 0; i < k_sink; ++i) out_tokens.push_back(i);
    topk.finish_append_sorted(out_tokens);
    for (int i = mid_end; i < seq_len; ++i) out_tokens.push_back(i);
    return true;
}

// Parallel stripe variant of binkv_select_topk_tokens_group (0-ULP bit-exact identical top-K!).
// Used when outer task count < pool->n_threads() (e.g. B=2..16 speculative verify on nkv=2 models
// like Qwen4-35B / MiniCPM5-15B at 16K..128K, turning 2/6-core utilization into 6/6-core!).
template <typename PoolT>
inline bool binkv_select_topk_tokens_group_parallel(
    const uint64_t * __restrict k_bits,
    const BinKvMeta * __restrict k_meta,
    const BinKvQueryQ8 * __restrict qs,
    int n_q,
    int head_dim,
    int n_words,
    int seq_len,
    int budget,
    std::vector<int> & out_tokens,
    PoolT * pool,
    int k_sink = kBinKvSink,
    int k_local = kBinKvLocal) {
    const int mid_start = k_sink;
    const int mid_end   = seq_len - k_local;
    if (!pool || pool->n_threads() <= 1 || n_q <= 1 || (mid_end - mid_start) < 4096 ||
        budget <= 0 || seq_len <= k_sink + k_local + budget) {
        return binkv_select_topk_tokens_group(k_bits, k_meta, qs, n_q, head_dim, n_words,
                                              seq_len, budget, out_tokens, k_sink, k_local);
    }

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(std::max(1, head_dim)));
    static constexpr int kStackQ = 64;
    float q_scale_stack[kStackQ], q_mu_stack[kStackQ], rmax_stack[kStackQ];
    int32_t dots_stack[kStackQ];
    std::vector<float> q_scale_heap, q_mu_heap, rmax_heap;
    std::vector<int32_t> dots_heap;
    float * q_scale = q_scale_stack;
    float * q_mu    = q_mu_stack;
    float * rmax    = rmax_stack;
    int32_t * dots  = dots_stack;
    if (n_q > kStackQ) {
        q_scale_heap.resize(static_cast<size_t>(n_q));
        q_mu_heap.resize(static_cast<size_t>(n_q));
        rmax_heap.resize(static_cast<size_t>(n_q));
        dots_heap.resize(static_cast<size_t>(n_q));
        q_scale = q_scale_heap.data();
        q_mu    = q_mu_heap.data();
        rmax    = rmax_heap.data();
        dots    = dots_heap.data();
    }
    for (int q = 0; q < n_q; ++q) {
        const float ls = qs[q].q_scale * inv_sqrt_d;
        q_scale[q] = ls;
        q_mu[q]    = ls * qs[q].q_sum;
        rmax[q]    = -1e30f;
    }

    const size_t k_stride_b = static_cast<size_t>(n_words) * sizeof(uint64_t);
    const uint8_t * k_bytes = reinterpret_cast<const uint8_t *>(k_bits);

    auto update_rmax_range = [&](int t_lo, int t_hi) {
        int t = t_lo;
        for (; t + 3 < t_hi; t += 4) {
            float mu[4], a0[4];
            binkv_detail::load_4_meta_f32(k_meta + t, mu, a0);
            for (int j = 0; j < 4; ++j) {
                binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t + j) * k_stride_b, n_words, qs, n_q, dots);
                const float muj = mu[j];
                const float a0j = a0[j];
                for (int q = 0; q < n_q; ++q) {
                    const float v = muj * q_mu[q] + a0j * (q_scale[q] * static_cast<float>(dots[q]));
                    if (v > rmax[q]) rmax[q] = v;
                }
            }
        }
        for (; t < t_hi; ++t) {
            const float mut = fp16_to_fp32(k_meta[t].mu_f16);
            const float a0t = fp16_to_fp32(k_meta[t].a0_f16);
            binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t) * k_stride_b, n_words, qs, n_q, dots);
            for (int q = 0; q < n_q; ++q) {
                const float v = mut * q_mu[q] + a0t * (q_scale[q] * static_cast<float>(dots[q]));
                if (v > rmax[q]) rmax[q] = v;
            }
        }
    };
    update_rmax_range(0, mid_start);
    update_rmax_range(mid_end, seq_len);

    const int n_stripes = std::min(16, std::max(2, pool->n_threads() * 2));
    const int mid_len = mid_end - mid_start;
    std::vector<std::vector<uint64_t>> stripe_keys(static_cast<size_t>(n_stripes));

    pool->parallel_steal(n_stripes, 1, [&](int s0, int s1) {
        static thread_local binkv_detail::ExactTopK tl_topk;
        int32_t tl_dots_stack[kStackQ];
        std::vector<int32_t> tl_dots_heap;
        int32_t * tl_dots = tl_dots_stack;
        if (n_q > kStackQ) {
            tl_dots_heap.resize(static_cast<size_t>(n_q));
            tl_dots = tl_dots_heap.data();
        }
        for (int si = s0; si < s1; ++si) {
            const int t_lo = mid_start + static_cast<int>((static_cast<int64_t>(mid_len) * si) / n_stripes);
            const int t_hi = mid_start + static_cast<int>((static_cast<int64_t>(mid_len) * (si + 1)) / n_stripes);
            tl_topk.reset(budget);
            int t = t_lo;
            for (; t + 3 < t_hi; t += 4) {
                float mu[4], a0[4];
                binkv_detail::load_4_meta_f32(k_meta + t, mu, a0);
                for (int j = 0; j < 4; ++j) {
                    binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t + j) * k_stride_b, n_words, qs, n_q, tl_dots);
                    const float muj = mu[j];
                    const float a0j = a0[j];
                    float best = -1e30f;
                    for (int q = 0; q < n_q; ++q) {
                        const float r = (muj * q_mu[q] + a0j * (q_scale[q] * static_cast<float>(tl_dots[q]))) - rmax[q];
                        if (r > best) best = r;
                    }
                    if (!tl_topk.has_thresh || best >= tl_topk.thresh_f) tl_topk.push(best, t + j);
                }
            }
            for (; t < t_hi; ++t) {
                const float mut = fp16_to_fp32(k_meta[t].mu_f16);
                const float a0t = fp16_to_fp32(k_meta[t].a0_f16);
                binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t) * k_stride_b, n_words, qs, n_q, tl_dots);
                float best = -1e30f;
                for (int q = 0; q < n_q; ++q) {
                    const float r = (mut * q_mu[q] + a0t * (q_scale[q] * static_cast<float>(tl_dots[q]))) - rmax[q];
                    if (r > best) best = r;
                }
                tl_topk.push(best, t);
            }
            if (static_cast<int>(tl_topk.buf.size()) > budget) {
                std::nth_element(tl_topk.buf.begin(), tl_topk.buf.begin() + budget, tl_topk.buf.end(), std::greater<uint64_t>());
                tl_topk.buf.resize(static_cast<size_t>(budget));
            }
            stripe_keys[static_cast<size_t>(si)] = tl_topk.buf;
        }
    });

    static thread_local std::vector<uint64_t> tl_merged;
    tl_merged.clear();
    size_t total_k = 0;
    for (const auto & sk : stripe_keys) total_k += sk.size();
    if (tl_merged.capacity() < total_k) tl_merged.reserve(total_k);
    for (const auto & sk : stripe_keys) {
        tl_merged.insert(tl_merged.end(), sk.begin(), sk.end());
    }
    if (static_cast<int>(tl_merged.size()) > budget) {
        std::nth_element(tl_merged.begin(), tl_merged.begin() + budget, tl_merged.end(), std::greater<uint64_t>());
        tl_merged.resize(static_cast<size_t>(budget));
    }

    out_tokens.clear();
    out_tokens.reserve(static_cast<size_t>(k_sink + budget + k_local));
    for (int i = 0; i < k_sink; ++i) out_tokens.push_back(i);
    const size_t start = out_tokens.size();
    for (uint64_t key : tl_merged) {
        out_tokens.push_back(static_cast<int>(key & 0xFFFFFFFFu));
    }
    std::sort(out_tokens.begin() + static_cast<std::ptrdiff_t>(start), out_tokens.end());
    for (int i = mid_end; i < seq_len; ++i) out_tokens.push_back(i);
    return true;
}

// Block-16 Aligned Single-Q-Head TARKH-BinKV (co-designed with 16-tok 4K-aligned MFlashKV-Edge).
// Max-pools token scores within each 16-token block [16*b .. 16*b+15], selects Top-B blocks
// (B = max(1, (budget + 15) / 16)) outside sink [0..sink_blks*16) and local [local_blk*16..seq_len),
// and emits all 16 tokens of each selected block in strictly ascending order.
// Minimum seq_len for which binkv_select_topk_blocks16 / _group activates (eliminates the 545..591 dead zone).
inline int binkv_blocks16_min_seq_len(int budget, int k_sink = 64, int k_local = kBinKvLocal) noexcept {
    const int sink_blks = std::max(1, (k_sink + 15) >> 4);
    const int b_budget  = std::max(1, (budget + 15) >> 4);
    return ((sink_blks + b_budget + 1) << 4) + k_local;
}

inline bool binkv_select_topk_blocks16(
    const uint64_t * __restrict k_bits,
    const BinKvMeta * __restrict k_meta,
    const BinKvQueryQ8 & q,
    int n_words,
    int seq_len,
    int budget,
    std::vector<int> & out_tokens,
    int k_sink = 64,
    int k_local = kBinKvLocal) {
    if (budget <= 0 || seq_len <= 0) return false;
    const int sink_blks       = std::max(1, (k_sink + 15) >> 4);
    const int sink_tok_end    = sink_blks << 4;
    const int local_start_blk = std::max(sink_blks, (seq_len - k_local) >> 4);
    const int local_start_tok = local_start_blk << 4;
    const int n_mid_blks      = local_start_blk - sink_blks;
    const int b_budget        = std::max(1, (budget + 15) >> 4);
    if (seq_len <= sink_tok_end || n_mid_blks <= b_budget) {
        return false;
    }

    static thread_local binkv_detail::ExactTopK topk;
    topk.reset(b_budget);

    for (int b = sink_blks; b < local_start_blk; ++b) {
        const int t0 = b << 4;
        float blk_max = -1e30f;
        if (n_words == 2) {
            for (int dt = 0; dt < 16; dt += 4) {
                float sc[4];
                binkv_detail::score_4tok_128(k_bits + static_cast<size_t>(t0 + dt) * 2u, k_meta + t0 + dt, q, sc);
                const float m01 = (sc[0] > sc[1]) ? sc[0] : sc[1];
                const float m23 = (sc[2] > sc[3]) ? sc[2] : sc[3];
                const float m4  = (m01 > m23) ? m01 : m23;
                if (m4 > blk_max) blk_max = m4;
            }
        } else {
            for (int dt = 0; dt < 16; dt += 4) {
                float sc[4];
                binkv_detail::score_4tok_256(k_bits + static_cast<size_t>(t0 + dt) * 4u, k_meta + t0 + dt, q, sc);
                const float m01 = (sc[0] > sc[1]) ? sc[0] : sc[1];
                const float m23 = (sc[2] > sc[3]) ? sc[2] : sc[3];
                const float m4  = (m01 > m23) ? m01 : m23;
                if (m4 > blk_max) blk_max = m4;
            }
        }
        if (!topk.has_thresh || blk_max >= topk.thresh_f) topk.push(blk_max, b);
    }

    static thread_local std::vector<int> tl_blks;
    tl_blks.clear();
    topk.finish_append_sorted(tl_blks);

    out_tokens.clear();
    out_tokens.reserve(static_cast<size_t>(sink_tok_end + static_cast<int>(tl_blks.size()) * 16 + (seq_len - local_start_tok)));
    for (int i = 0; i < sink_tok_end; ++i) out_tokens.push_back(i);
    for (int b : tl_blks) {
        const int t0 = b << 4;
        for (int dt = 0; dt < 16; ++dt) out_tokens.push_back(t0 + dt);
    }
    for (int i = local_start_tok; i < seq_len; ++i) out_tokens.push_back(i);
    return true;
}

// Block-16 Aligned Multi-Q-Head GQA Group TARKH-BinKV (co-designed with MFlashKV-Edge!).
// Softmax-calibrated max across n_q heads, max-pooled over each 16-token block -> touches ONLY
// B_blocks (16 for K=256) historical 16 KiB blocks instead of ~214 scattered blocks (13.4x fewer!).
inline bool binkv_select_topk_blocks16_group(
    const uint64_t * __restrict k_bits,
    const BinKvMeta * __restrict k_meta,
    const BinKvQueryQ8 * __restrict qs,
    int n_q,
    int head_dim,
    int n_words,
    int seq_len,
    int budget,
    std::vector<int> & out_tokens,
    int k_sink = 64,
    int k_local = kBinKvLocal) {
    if (n_q <= 0 || budget <= 0 || seq_len <= 0) return false;
    if (n_q == 1) {
        return binkv_select_topk_blocks16(k_bits, k_meta, qs[0], n_words, seq_len, budget,
                                          out_tokens, k_sink, k_local);
    }
    const int sink_blks       = std::max(1, (k_sink + 15) >> 4);
    const int sink_tok_end    = sink_blks << 4;
    const int local_start_blk = std::max(sink_blks, (seq_len - k_local) >> 4);
    const int local_start_tok = local_start_blk << 4;
    const int n_mid_blks      = local_start_blk - sink_blks;
    const int b_budget        = std::max(1, (budget + 15) >> 4);
    if (seq_len <= sink_tok_end || n_mid_blks <= b_budget) {
        return false;
    }

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(std::max(1, head_dim)));
    static constexpr int kStackQ = 64;
    float q_scale_stack[kStackQ], q_mu_stack[kStackQ], rmax_stack[kStackQ];
    int32_t dots_stack[kStackQ];
    std::vector<float> q_scale_heap, q_mu_heap, rmax_heap;
    std::vector<int32_t> dots_heap;
    float * q_scale = q_scale_stack;
    float * q_mu    = q_mu_stack;
    float * rmax    = rmax_stack;
    int32_t * dots  = dots_stack;
    if (n_q > kStackQ) {
        q_scale_heap.resize(static_cast<size_t>(n_q));
        q_mu_heap.resize(static_cast<size_t>(n_q));
        rmax_heap.resize(static_cast<size_t>(n_q));
        dots_heap.resize(static_cast<size_t>(n_q));
        q_scale = q_scale_heap.data();
        q_mu    = q_mu_heap.data();
        rmax    = rmax_heap.data();
        dots    = dots_heap.data();
    }
    for (int q = 0; q < n_q; ++q) {
        const float ls = qs[q].q_scale * inv_sqrt_d;
        q_scale[q] = ls;
        q_mu[q]    = ls * qs[q].q_sum;
        rmax[q]    = -1e30f;
    }

    const size_t k_stride_b = static_cast<size_t>(n_words) * sizeof(uint64_t);
    const uint8_t * k_bytes = reinterpret_cast<const uint8_t *>(k_bits);

    auto update_rmax_range = [&](int t_lo, int t_hi) {
        int t = t_lo;
        for (; t + 3 < t_hi; t += 4) {
            float mu[4], a0[4];
            binkv_detail::load_4_meta_f32(k_meta + t, mu, a0);
            for (int j = 0; j < 4; ++j) {
                binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t + j) * k_stride_b, n_words, qs, n_q, dots);
                const float muj = mu[j];
                const float a0j = a0[j];
                for (int q = 0; q < n_q; ++q) {
                    const float v = muj * q_mu[q] + a0j * (q_scale[q] * static_cast<float>(dots[q]));
                    if (v > rmax[q]) rmax[q] = v;
                }
            }
        }
        for (; t < t_hi; ++t) {
            const float mut = fp16_to_fp32(k_meta[t].mu_f16);
            const float a0t = fp16_to_fp32(k_meta[t].a0_f16);
            binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t) * k_stride_b, n_words, qs, n_q, dots);
            for (int q = 0; q < n_q; ++q) {
                const float v = mut * q_mu[q] + a0t * (q_scale[q] * static_cast<float>(dots[q]));
                if (v > rmax[q]) rmax[q] = v;
            }
        }
    };
    update_rmax_range(0, sink_tok_end);
    update_rmax_range(local_start_tok, seq_len);

    static thread_local binkv_detail::ExactTopK topk;
    topk.reset(b_budget);

    for (int b = sink_blks; b < local_start_blk; ++b) {
        const int t0 = b << 4;
        float blk_max = -1e30f;
        for (int dt = 0; dt < 16; dt += 4) {
            float mu[4], a0[4];
            binkv_detail::load_4_meta_f32(k_meta + t0 + dt, mu, a0);
            for (int j = 0; j < 4; ++j) {
                binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t0 + dt + j) * k_stride_b, n_words, qs, n_q, dots);
                const float muj = mu[j];
                const float a0j = a0[j];
                for (int q = 0; q < n_q; ++q) {
                    const float r = (muj * q_mu[q] + a0j * (q_scale[q] * static_cast<float>(dots[q]))) - rmax[q];
                    if (r > blk_max) blk_max = r;
                }
            }
        }
        if (!topk.has_thresh || blk_max >= topk.thresh_f) topk.push(blk_max, b);
    }

    static thread_local std::vector<int> tl_blks;
    tl_blks.clear();
    topk.finish_append_sorted(tl_blks);

    out_tokens.clear();
    out_tokens.reserve(static_cast<size_t>(sink_tok_end + static_cast<int>(tl_blks.size()) * 16 + (seq_len - local_start_tok)));
    for (int i = 0; i < sink_tok_end; ++i) out_tokens.push_back(i);
    for (int b : tl_blks) {
        const int t0 = b << 4;
        for (int dt = 0; dt < 16; ++dt) out_tokens.push_back(t0 + dt);
    }
    for (int i = local_start_tok; i < seq_len; ++i) out_tokens.push_back(i);
    return true;
}

// Parallel stripe variant of binkv_select_topk_blocks16_group (block-aligned stripes -> 0-ULP bit-exact!).
template <typename PoolT>
inline bool binkv_select_topk_blocks16_group_parallel(
    const uint64_t * __restrict k_bits,
    const BinKvMeta * __restrict k_meta,
    const BinKvQueryQ8 * __restrict qs,
    int n_q,
    int head_dim,
    int n_words,
    int seq_len,
    int budget,
    std::vector<int> & out_tokens,
    PoolT * pool,
    int k_sink = 64,
    int k_local = kBinKvLocal) {
    const int sink_blks       = std::max(1, (k_sink + 15) >> 4);
    const int sink_tok_end    = sink_blks << 4;
    const int local_start_blk = std::max(sink_blks, (seq_len - k_local) >> 4);
    const int local_start_tok = local_start_blk << 4;
    const int n_mid_blks      = local_start_blk - sink_blks;
    const int b_budget        = std::max(1, (budget + 15) >> 4);
    if (!pool || pool->n_threads() <= 1 || n_q <= 1 || n_mid_blks < 256 ||
        budget <= 0 || seq_len <= sink_tok_end || n_mid_blks <= b_budget) {
        return binkv_select_topk_blocks16_group(k_bits, k_meta, qs, n_q, head_dim, n_words,
                                                seq_len, budget, out_tokens, k_sink, k_local);
    }

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(std::max(1, head_dim)));
    static constexpr int kStackQ = 64;
    float q_scale_stack[kStackQ], q_mu_stack[kStackQ], rmax_stack[kStackQ];
    int32_t dots_stack[kStackQ];
    std::vector<float> q_scale_heap, q_mu_heap, rmax_heap;
    std::vector<int32_t> dots_heap;
    float * q_scale = q_scale_stack;
    float * q_mu    = q_mu_stack;
    float * rmax    = rmax_stack;
    int32_t * dots  = dots_stack;
    if (n_q > kStackQ) {
        q_scale_heap.resize(static_cast<size_t>(n_q));
        q_mu_heap.resize(static_cast<size_t>(n_q));
        rmax_heap.resize(static_cast<size_t>(n_q));
        dots_heap.resize(static_cast<size_t>(n_q));
        q_scale = q_scale_heap.data();
        q_mu    = q_mu_heap.data();
        rmax    = rmax_heap.data();
        dots    = dots_heap.data();
    }
    for (int q = 0; q < n_q; ++q) {
        const float ls = qs[q].q_scale * inv_sqrt_d;
        q_scale[q] = ls;
        q_mu[q]    = ls * qs[q].q_sum;
        rmax[q]    = -1e30f;
    }

    const size_t k_stride_b = static_cast<size_t>(n_words) * sizeof(uint64_t);
    const uint8_t * k_bytes = reinterpret_cast<const uint8_t *>(k_bits);

    auto update_rmax_range = [&](int t_lo, int t_hi) {
        int t = t_lo;
        for (; t + 3 < t_hi; t += 4) {
            float mu[4], a0[4];
            binkv_detail::load_4_meta_f32(k_meta + t, mu, a0);
            for (int j = 0; j < 4; ++j) {
                binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t + j) * k_stride_b, n_words, qs, n_q, dots);
                const float muj = mu[j];
                const float a0j = a0[j];
                for (int q = 0; q < n_q; ++q) {
                    const float v = muj * q_mu[q] + a0j * (q_scale[q] * static_cast<float>(dots[q]));
                    if (v > rmax[q]) rmax[q] = v;
                }
            }
        }
        for (; t < t_hi; ++t) {
            const float mut = fp16_to_fp32(k_meta[t].mu_f16);
            const float a0t = fp16_to_fp32(k_meta[t].a0_f16);
            binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t) * k_stride_b, n_words, qs, n_q, dots);
            for (int q = 0; q < n_q; ++q) {
                const float v = mut * q_mu[q] + a0t * (q_scale[q] * static_cast<float>(dots[q]));
                if (v > rmax[q]) rmax[q] = v;
            }
        }
    };
    update_rmax_range(0, sink_tok_end);
    update_rmax_range(local_start_tok, seq_len);

    const int n_stripes = std::min(16, std::max(2, pool->n_threads() * 2));
    std::vector<std::vector<uint64_t>> stripe_keys(static_cast<size_t>(n_stripes));

    pool->parallel_steal(n_stripes, 1, [&](int s0, int s1) {
        static thread_local binkv_detail::ExactTopK tl_topk;
        int32_t tl_dots_stack[kStackQ];
        std::vector<int32_t> tl_dots_heap;
        int32_t * tl_dots = tl_dots_stack;
        if (n_q > kStackQ) {
            tl_dots_heap.resize(static_cast<size_t>(n_q));
            tl_dots = tl_dots_heap.data();
        }
        for (int si = s0; si < s1; ++si) {
            const int b_lo = sink_blks + static_cast<int>((static_cast<int64_t>(n_mid_blks) * si) / n_stripes);
            const int b_hi = sink_blks + static_cast<int>((static_cast<int64_t>(n_mid_blks) * (si + 1)) / n_stripes);
            tl_topk.reset(b_budget);
            for (int b = b_lo; b < b_hi; ++b) {
                const int t0 = b << 4;
                float blk_max = -1e30f;
                for (int dt = 0; dt < 16; dt += 4) {
                    float mu[4], a0[4];
                    binkv_detail::load_4_meta_f32(k_meta + t0 + dt, mu, a0);
                    for (int j = 0; j < 4; ++j) {
                        binkv_detail::score_1tok_group_dots(k_bytes + static_cast<size_t>(t0 + dt + j) * k_stride_b, n_words, qs, n_q, tl_dots);
                        const float muj = mu[j];
                        const float a0j = a0[j];
                        for (int q = 0; q < n_q; ++q) {
                            const float r = (muj * q_mu[q] + a0j * (q_scale[q] * static_cast<float>(tl_dots[q]))) - rmax[q];
                            if (r > blk_max) blk_max = r;
                        }
                    }
                }
                if (!tl_topk.has_thresh || blk_max >= tl_topk.thresh_f) tl_topk.push(blk_max, b);
            }
            if (static_cast<int>(tl_topk.buf.size()) > b_budget) {
                std::nth_element(tl_topk.buf.begin(), tl_topk.buf.begin() + b_budget, tl_topk.buf.end(), std::greater<uint64_t>());
                tl_topk.buf.resize(static_cast<size_t>(b_budget));
            }
            stripe_keys[static_cast<size_t>(si)] = tl_topk.buf;
        }
    });

    static thread_local std::vector<uint64_t> tl_merged;
    tl_merged.clear();
    size_t total_k = 0;
    for (const auto & sk : stripe_keys) total_k += sk.size();
    if (tl_merged.capacity() < total_k) tl_merged.reserve(total_k);
    for (const auto & sk : stripe_keys) tl_merged.insert(tl_merged.end(), sk.begin(), sk.end());
    if (static_cast<int>(tl_merged.size()) > b_budget) {
        std::nth_element(tl_merged.begin(), tl_merged.begin() + b_budget, tl_merged.end(), std::greater<uint64_t>());
        tl_merged.resize(static_cast<size_t>(b_budget));
    }

    static thread_local std::vector<int> tl_blks;
    tl_blks.clear();
    tl_blks.reserve(tl_merged.size());
    for (uint64_t key : tl_merged) tl_blks.push_back(static_cast<int>(key & 0xFFFFFFFFu));
    std::sort(tl_blks.begin(), tl_blks.end());

    out_tokens.clear();
    out_tokens.reserve(static_cast<size_t>(sink_tok_end + static_cast<int>(tl_blks.size()) * 16 + (seq_len - local_start_tok)));
    for (int i = 0; i < sink_tok_end; ++i) out_tokens.push_back(i);
    for (int b : tl_blks) {
        const int t0 = b << 4;
        for (int dt = 0; dt < 16; ++dt) out_tokens.push_back(t0 + dt);
    }
    for (int i = local_start_tok; i < seq_len; ++i) out_tokens.push_back(i);
    return true;
}

// Upgrade #4: Block-16 KV-Head-Shared TARKH-BinKV Prefill Selection.
// Computes the block-mean query across `nb_blk` consecutive tokens for each of the `gqa_ratio`
// Q-heads belonging to a KV head (accessed via `q_ptr(dt, g)`), encodes all `gqa_ratio` rotated
// INT8/INT4 queries, and runs ONE `binkv_select_topk_tokens_group` (or `binkv_select_topk_blocks16_group`
// when `block16_align=true` for MFlashKV-Edge!) scan over strictly-past prefix `[0 .. bk_len_block)`.
// All returned indices are sorted ascending and strictly `< bk_len_block`,
// guaranteeing 100% strict causality when shared across every token in the block (each token also
// attends causal intra-block keys `[bk_len_block .. pos + t]`).
template <typename QPtrFn, typename PoolT = void>
inline bool binkv_select_block_prefill(
    const uint64_t * __restrict k_bits,
    const BinKvMeta * __restrict k_meta,
    QPtrFn && q_ptr,
    int nb_blk,
    int gqa_ratio,
    int head_dim,
    int n_words,
    int bk_len_block,
    int budget,
    bool q4_mode,
    std::vector<int> & out_tokens,
    int k_sink = kBinKvSink,
    int k_local = kBinKvLocal,
    PoolT * pool = nullptr,
    bool block16_align = false) {
    if (nb_blk <= 0 || gqa_ratio <= 0 || head_dim <= 0 || head_dim > 256 || budget <= 0 ||
        bk_len_block <= k_sink + k_local + budget) {
        return false;
    }
    static thread_local std::vector<BinKvQueryQ8> tl_q_bk;
    if (static_cast<int>(tl_q_bk.size()) < gqa_ratio) {
        tl_q_bk.resize(static_cast<size_t>(gqa_ratio));
    }
    alignas(64) float q_mean[256];
    const float inv_nb = 1.0f / static_cast<float>(nb_blk);
    for (int g = 0; g < gqa_ratio; ++g) {
        const float * q0 = q_ptr(0, g);
        std::memcpy(q_mean, q0, static_cast<size_t>(head_dim) * sizeof(float));
        for (int dt = 1; dt < nb_blk; ++dt) {
            const float * qd = q_ptr(dt, g);
            for (int i = 0; i < head_dim; ++i) q_mean[i] += qd[i];
        }
        if (nb_blk > 1) {
            for (int i = 0; i < head_dim; ++i) q_mean[i] *= inv_nb;
        }
        binkv_encode_query_q8(q_mean, head_dim, tl_q_bk[static_cast<size_t>(g)], q4_mode);
    }
    if (block16_align) {
        const int eff_sink = std::max(64, k_sink);
        if constexpr (!std::is_same_v<PoolT, void>) {
            if (pool != nullptr) {
                return binkv_select_topk_blocks16_group_parallel(
                    k_bits, k_meta, tl_q_bk.data(), gqa_ratio, head_dim, n_words,
                    bk_len_block, budget, out_tokens, pool, eff_sink, k_local);
            }
        }
        return binkv_select_topk_blocks16_group(
            k_bits, k_meta, tl_q_bk.data(), gqa_ratio, head_dim, n_words,
            bk_len_block, budget, out_tokens, eff_sink, k_local);
    }
    if constexpr (!std::is_same_v<PoolT, void>) {
        if (pool != nullptr) {
            return binkv_select_topk_tokens_group_parallel(
                k_bits, k_meta, tl_q_bk.data(), gqa_ratio, head_dim, n_words,
                bk_len_block, budget, out_tokens, pool, k_sink, k_local);
        }
    }
    return binkv_select_topk_tokens_group(
        k_bits, k_meta, tl_q_bk.data(), gqa_ratio, head_dim, n_words,
        bk_len_block, budget, out_tokens, k_sink, k_local);
}

// Per-layer head-major dense cache-line-packed BinKV v2 (Q8 x K1) index.
// Storage: 20 B/tok for D <= 128 (16 B bits + 4 B meta), 36 B/tok for D == 256 (32 B bits + 4 B meta).
struct BinKvIndex {
    int max_ctx = 0;
    int cap_ctx = 0;
    int n_kv = 0;
    int head_dim = 0;
    int n_words = 0; // 2 for head_dim <= 128, 4 for head_dim == 256
    std::vector<std::vector<uint64_t>>  bits; // [n_kv][cap_ctx * n_words]
    std::vector<std::vector<BinKvMeta>> meta; // [n_kv][cap_ctx]

    bool enabled() const { return n_words > 0 && n_kv > 0 && cap_ctx > 0; }

    void clear() {
        max_ctx = cap_ctx = n_kv = head_dim = n_words = 0;
        bits.clear();
        meta.clear();
    }

    void init(int max_c, int init_c, int nkv, int dh) {
        max_ctx = max_c;
        cap_ctx = 0;
        n_kv = nkv;
        head_dim = dh;
        n_words = binkv_n_words(dh);
        bits.assign(static_cast<size_t>(nkv), {});
        meta.assign(static_cast<size_t>(nkv), {});
        grow(std::max(1, std::min(max_c, init_c)));
    }

    void init(int ctx, int nkv, int dh) {
        init(ctx, ctx, nkv, dh);
    }

    void grow(int target_ctx) {
        const int clamped = std::min(max_ctx, target_ctx);
        if (clamped <= cap_ctx) return;
        for (int hk = 0; hk < n_kv; ++hk) {
            bits[static_cast<size_t>(hk)].resize(static_cast<size_t>(clamped) * static_cast<size_t>(n_words), 0ULL);
            meta[static_cast<size_t>(hk)].resize(static_cast<size_t>(clamped), BinKvMeta{});
        }
        cap_ctx = clamped;
    }

    inline void encode_and_store(int pos, int hk, const float * __restrict k_raw) {
        uint64_t * dst_b = bits[static_cast<size_t>(hk)].data() + static_cast<size_t>(pos) * static_cast<size_t>(n_words);
        BinKvMeta * dst_m = meta[static_cast<size_t>(hk)].data() + static_cast<size_t>(pos);
        binkv_encode_key(k_raw, head_dim, dst_b, dst_m);
    }

    inline void copy_slot(int dst_pos, int src_pos) {
        if (dst_pos == src_pos || !enabled()) return;
        const size_t wbytes = static_cast<size_t>(n_words) * sizeof(uint64_t);
        for (int hk = 0; hk < n_kv; ++hk) {
            uint64_t * b = bits[static_cast<size_t>(hk)].data();
            std::memcpy(b + static_cast<size_t>(dst_pos) * static_cast<size_t>(n_words),
                        b + static_cast<size_t>(src_pos) * static_cast<size_t>(n_words), wbytes);
            meta[static_cast<size_t>(hk)][static_cast<size_t>(dst_pos)] =
                meta[static_cast<size_t>(hk)][static_cast<size_t>(src_pos)];
        }
    }

    inline void copy_token_from(int pos, const BinKvIndex & src) {
        if (!enabled() || !src.enabled() || n_kv != src.n_kv || n_words != src.n_words) return;
        if (pos < 0 || pos >= cap_ctx || pos >= src.cap_ctx) return;
        const size_t wbytes = static_cast<size_t>(n_words) * sizeof(uint64_t);
        for (int hk = 0; hk < n_kv; ++hk) {
            std::memcpy(bits[static_cast<size_t>(hk)].data() + static_cast<size_t>(pos) * static_cast<size_t>(n_words),
                        src.bits[static_cast<size_t>(hk)].data() + static_cast<size_t>(pos) * static_cast<size_t>(n_words),
                        wbytes);
            meta[static_cast<size_t>(hk)][static_cast<size_t>(pos)] =
                src.meta[static_cast<size_t>(hk)][static_cast<size_t>(pos)];
        }
    }

    const uint64_t * head_bits(int hk) const { return bits[static_cast<size_t>(hk)].data(); }
    const BinKvMeta * head_meta(int hk) const { return meta[static_cast<size_t>(hk)].data(); }

    size_t ram_bytes() const {
        size_t tot = 0;
        for (const auto & v : bits) tot += v.size() * sizeof(uint64_t);
        for (const auto & v : meta) tot += v.size() * sizeof(BinKvMeta);
        return tot;
    }
};

} // namespace qc
