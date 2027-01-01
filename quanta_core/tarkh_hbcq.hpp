// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// TARKH002 Pure-Binary H-BCQ (`"kind": "hbcq"`, StorageKind::TarkhBCQ = 10)
// Zero-Codebook, Zero-Transpose, Register-Resident 0-ULP Exact Integer SIMD GEMV/GEMM.
//
// Supports:
//   - Uniform codes: hbcq1 (k=1), hbcq2 (k=2), hbcq3 (k=3), hbcq4 (k=4)
//   - Mixed per-row codes: hbcq1p5 (k_r in 1..4), hbcq2p5 (k_r in 1..4)
//   - Input rotation: Sylvester Hadamard-128 (rot_in=128) + per-token INT8 A8 quantization
//   - Register-resident direct `xq` execution (128B/group vs 1024B/group LUT, zero transpose!)
//     with 0-ULP BIT-EXACT integer dot-product parity across all backends:
//       1) Scalar reference     (hbcq_dot128_q8_scalar / hbcq_dot128_scalar)
//       2) x86_64 AVX2          (vpbroadcastd + vpshufb + vpand + vpminub + vpmaddubsw)
//       3) ARM64 NEON SDOT/I8MM (vqtbl1q + vtstq + vdotq_s32 / vmmlaq_s32, + portable NEON)

#ifndef QC_TARKH_CORE_DEFINED
#include "tarkh_container.hpp"
#endif

#ifndef QC_TARKH_HBCQ_HPP
#define QC_TARKH_HBCQ_HPP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace qc::tarkh {

// ============================================================================
// 1. H-BCQ Code Types, Layout Helpers & Zero-Copy Matrix View
// ============================================================================

enum class HbcqCode : uint8_t {
    HBCQ1   = 1,
    HBCQ2   = 2,
    HBCQ3   = 3,
    HBCQ4   = 4,
    HBCQ1p5 = 15,
    HBCQ2p5 = 25,
    Unknown = 255
};

inline HbcqCode hbcq_code_by_name(std::string_view name) {
    if (name == "hbcq1")   return HbcqCode::HBCQ1;
    if (name == "hbcq1p5") return HbcqCode::HBCQ1p5;
    if (name == "hbcq2")   return HbcqCode::HBCQ2;
    if (name == "hbcq2p5") return HbcqCode::HBCQ2p5;
    if (name == "hbcq3")   return HbcqCode::HBCQ3;
    if (name == "hbcq4")   return HbcqCode::HBCQ4;
    return HbcqCode::Unknown;
}

inline const char * hbcq_code_name(HbcqCode c) {
    switch (c) {
        case HbcqCode::HBCQ1:   return "hbcq1";
        case HbcqCode::HBCQ1p5: return "hbcq1p5";
        case HbcqCode::HBCQ2:   return "hbcq2";
        case HbcqCode::HBCQ2p5: return "hbcq2p5";
        case HbcqCode::HBCQ3:   return "hbcq3";
        case HbcqCode::HBCQ4:   return "hbcq4";
        default:                return "unknown";
    }
}

inline bool hbcq_is_mixed(HbcqCode c) {
    return c == HbcqCode::HBCQ1p5 || c == HbcqCode::HBCQ2p5;
}

inline int hbcq_uniform_k(HbcqCode c) {
    switch (c) {
        case HbcqCode::HBCQ1: return 1;
        case HbcqCode::HBCQ2: return 2;
        case HbcqCode::HBCQ3: return 3;
        case HbcqCode::HBCQ4: return 4;
        default:              return 0;
    }
}

inline size_t hbcq_group_bytes(int k) {
    return static_cast<size_t>(1 + 17 * k);
}

inline size_t hbcq_row_bytes(int k, int K) {
    const size_t n_g = static_cast<size_t>(K / 128);
    return static_cast<size_t>(2 * (1 + k)) + n_g * static_cast<size_t>(1 + 17 * k);
}

struct HbcqMatrixView {
    HbcqCode code = HbcqCode::Unknown;
    int N = 0;
    int K = 0;
    int group_size = 128;
    int rot_in = 128;
    int rot_out = 1;
    const uint8_t  * data = nullptr;       // packed row payloads
    uint64_t         data_nbytes = 0;      // total byte length of data span
    const uint8_t  * row_kbits = nullptr;  // [N] per-row k in {1..4} (mixed only)
    const uint64_t * row_off = nullptr;    // [N] per-row uint64 byte offset into data (mixed only)
    const uint32_t * sign_in_bits = nullptr;
    const void     * perm_ptr = nullptr;
    bool             perm_is_u16 = false;

    bool is_mixed() const { return hbcq_is_mixed(code); }
    int uniform_k() const { return hbcq_uniform_k(code); }

    int row_k(int r) const {
        return is_mixed() ? static_cast<int>(row_kbits[r]) : uniform_k();
    }

    uint64_t row_byte_offset(int r) const {
        if (is_mixed()) {
            uint64_t off = 0;
            std::memcpy(&off, reinterpret_cast<const uint8_t *>(row_off) + static_cast<size_t>(r) * 8u, 8);
            return off;
        }
        return static_cast<uint64_t>(r) * static_cast<uint64_t>(hbcq_row_bytes(uniform_k(), K));
    }

    const uint8_t * row_ptr(int r) const {
        return data + row_byte_offset(r);
    }

    size_t total_bytes() const { return static_cast<size_t>(data_nbytes); }
};

// ============================================================================
// 2. Direct INT8 Activation View (`HbcqActQ8View`) & Fast Per-Group Sum
//    Plus Backward-Compatible 4-Bit Nibble LUT (`HbcqActLut`) for Legacy/Scalar Tests
// ============================================================================

struct HbcqActQ8View {
    int K = 0;
    float scale = 0.0f;
    const int8_t  * q = nullptr;       // [K]
    const int32_t * sum_xg = nullptr;  // [K / 128]
    const uint8_t * u_lo = nullptr;    // optional ARM64 Stage-4 U(b) low byte [(K/4)*16]
    const uint8_t * u_hi = nullptr;    // optional ARM64 Stage-4 U(b) high byte [(K/4)*16]
    const int32_t * sum_abs = nullptr; // optional ARM64 per-group sum(|xg|) [K/128]
    const int32_t * mode_g = nullptr;  // optional ARM64 per-group exact mode [K/128]: 0=quad<=255, 1=nib<=255, 2=full
};

// Fast SIMD per-128-group sum of int8_t xq[K] -> dst_sum_xg[K/128] (exact for all int8_t)
inline void hbcq_compute_sum_xg(const int8_t * __restrict xq, int K,
                                int32_t * __restrict dst_sum_xg) {
    const int n_g = K / 128;
#if defined(__AVX2__)
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int g = 0; g < n_g; ++g) {
        const int8_t * xg = xq + static_cast<size_t>(g) * 128u;
        const __m256i s0 = _mm256_maddubs_epi16(ones8, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0)));
        const __m256i s1 = _mm256_maddubs_epi16(ones8, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32)));
        const __m256i s2 = _mm256_maddubs_epi16(ones8, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64)));
        const __m256i s3 = _mm256_maddubs_epi16(ones8, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96)));
        const __m256i s16 = _mm256_add_epi16(_mm256_add_epi16(s0, s1), _mm256_add_epi16(s2, s3));
        const __m256i d32 = _mm256_madd_epi16(s16, ones16);
        const __m128i lo  = _mm_add_epi32(_mm256_castsi256_si128(d32), _mm256_extracti128_si256(d32, 1));
        const __m128i s2v = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m128i s1v = _mm_add_epi32(s2v, _mm_shuffle_epi32(s2v, _MM_SHUFFLE(2, 3, 0, 1)));
        dst_sum_xg[g] = _mm_cvtsi128_si32(s1v);
    }
#elif defined(__aarch64__)
    for (int g = 0; g < n_g; ++g) {
        const int8_t * xg = xq + static_cast<size_t>(g) * 128u;
        int16x8_t s0 = vpaddlq_s8(vld1q_s8(xg +   0));
        int16x8_t s1 = vpaddlq_s8(vld1q_s8(xg +  16));
        s0 = vpadalq_s8(s0, vld1q_s8(xg +  32));
        s1 = vpadalq_s8(s1, vld1q_s8(xg +  48));
        s0 = vpadalq_s8(s0, vld1q_s8(xg +  64));
        s1 = vpadalq_s8(s1, vld1q_s8(xg +  80));
        s0 = vpadalq_s8(s0, vld1q_s8(xg +  96));
        s1 = vpadalq_s8(s1, vld1q_s8(xg + 112));
        dst_sum_xg[g] = vaddlvq_s16(vaddq_s16(s0, s1));
    }
#else
    for (int g = 0; g < n_g; ++g) {
        const int8_t * xg = xq + static_cast<size_t>(g) * 128u;
        int32_t sg = 0;
        for (int j = 0; j < 128; ++j) sg += static_cast<int32_t>(xg[j]);
        dst_sum_xg[g] = sg;
    }
#endif
}

struct HbcqActLutView {
    int K = 0;
    float scale = 0.0f;
    const uint8_t * lo = nullptr;     // [(K/4) * 16]
    const int8_t  * hi = nullptr;     // [(K/4) * 16]
    const int32_t * sum_xg = nullptr; // [K/128]
};

struct HbcqActLut {
    int K = 0;
    float scale = 0.0f;
    std::vector<uint8_t> lo;     // [(K/4) * 16]
    std::vector<int8_t>  hi;     // [(K/4) * 16]
    std::vector<int32_t> sum_xg; // [K/128]
    std::vector<int8_t>  q;      // [K] raw quantized input for direct SIMD execution

    HbcqActLutView view() const {
        return HbcqActLutView{ K, scale, lo.data(), hi.data(), sum_xg.data() };
    }

    bool valid(int expect_K) const {
        return K == expect_K && K > 0 && (K % 128) == 0 &&
               lo.size() >= static_cast<size_t>(K / 4) * 16u &&
               hi.size() >= static_cast<size_t>(K / 4) * 16u &&
               sum_xg.size() >= static_cast<size_t>(K / 128);
    }
};

inline void build_hbcq_lut_raw(const int8_t * __restrict xq, int K,
                               uint8_t * __restrict dst_lo,
                               int8_t  * __restrict dst_hi,
                               int32_t * __restrict dst_sum_xg) {
    const int n_g = K / 128;
    for (int g = 0; g < n_g; ++g) {
        int32_t sg = 0;
        const int8_t * xg = xq + static_cast<size_t>(g) * 128u;
        uint8_t * lo_g = dst_lo + static_cast<size_t>(g) * 512u;
        int8_t  * hi_g = dst_hi + static_cast<size_t>(g) * 512u;
        for (int ni = 0; ni < 32; ++ni) {
            const int32_t x0 = static_cast<int32_t>(xg[4 * ni + 0]);
            const int32_t x1 = static_cast<int32_t>(xg[4 * ni + 1]);
            const int32_t x2 = static_cast<int32_t>(xg[4 * ni + 2]);
            const int32_t x3 = static_cast<int32_t>(xg[4 * ni + 3]);
            const int32_t p3 = x0 + x1;
            const int32_t p2 = x1 - x0;
            const int32_t q3 = x2 + x3;
            const int32_t q2 = x3 - x2;
            sg += p3 + q3;
            uint8_t * dlo = lo_g + static_cast<size_t>(ni) * 16u;
            int8_t  * dhi = hi_g + static_cast<size_t>(ni) * 16u;
            const int32_t pv[4] = { -p3, -p2, p2, p3 };
            const int32_t qv[4] = { -q3, -q2, q2, q3 };
            for (int hi2 = 0; hi2 < 4; ++hi2) {
                for (int lo2 = 0; lo2 < 4; ++lo2) {
                    const int32_t v  = pv[lo2] + qv[hi2];
                    const uint8_t lv = static_cast<uint8_t>(v & 0xFF);
                    const int8_t  hv = static_cast<int8_t>((v - static_cast<int32_t>(lv)) >> 8);
                    dlo[hi2 * 4 + lo2] = lv;
                    dhi[hi2 * 4 + lo2] = hv;
                }
            }
        }
        dst_sum_xg[g] = sg;
    }
}

inline void build_hbcq_lut_from_q8(const int8_t * __restrict xq, int K, float scale, HbcqActLut & out) {
    out.K = K;
    out.scale = scale;
    const size_t lut_bytes = static_cast<size_t>(K / 4) * 16u;
    const size_t n_g = static_cast<size_t>(K / 128);
    if (out.lo.size() != lut_bytes) out.lo.resize(lut_bytes);
    if (out.hi.size() != lut_bytes) out.hi.resize(lut_bytes);
    if (out.sum_xg.size() != n_g)   out.sum_xg.resize(n_g);
    if (out.q.size() != static_cast<size_t>(K)) out.q.resize(static_cast<size_t>(K));
    std::memcpy(out.q.data(), xq, static_cast<size_t>(K));
    build_hbcq_lut_raw(xq, K, out.lo.data(), out.hi.data(), out.sum_xg.data());
}

#if defined(__aarch64__)
// Fast NEON SIMD Stage-4-ordered 0-ULP exact U(b) 4-bit Nibble-LUT builder for ARM64.
// Exact identity for every x_j in [-128, +127]:
//   U(b) = sum_{j=0..3} (b_j ? max(0, x_j) : max(0, -x_j)) in [0, |x0|+|x1|+|x2|+|x3|] <= 512.
//   dot128 = 2 * sum_{ni=0..31} U_ni(b_ni) - sum_{j=0..127} |x_j|.
// Per-group exact mode_g[g]:
//   0: max_{p=0..7}(l1(byte p) + l1(byte p+8)) <= 255 -> 4 nibbles sum in uint8x16_t, U_hi==0!
//   1: max_{ni=0..31} l1(nib ni) <= 255               -> U_hi==0 identically (U8-only TBL)!
//   2: max_{ni=0..31} l1(nib ni) > 255                -> exact U_lo[0..255] + U_hi[0..2]!
// Nibbles within each group are stored in Stage-4 transpose pair order (byte p, byte p+8)
// so the hot 16-bitplane kernel streams 64B cache lines 100% sequentially!
namespace detail {

__attribute__((always_inline))
inline void hbcq_arm64_build_nib_u8(const int8_t * __restrict x4, uint8_t * __restrict dst_lo) {
    const int16_t x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
    const uint8_t c0_0 = static_cast<uint8_t>(x0 < 0 ? -x0 : 0);
    const uint8_t c0_1 = static_cast<uint8_t>(x0 > 0 ?  x0 : 0);
    const uint8_t c1_0 = static_cast<uint8_t>(x1 < 0 ? -x1 : 0);
    const uint8_t c1_1 = static_cast<uint8_t>(x1 > 0 ?  x1 : 0);
    const uint8_t c2_0 = static_cast<uint8_t>(x2 < 0 ? -x2 : 0);
    const uint8_t c2_1 = static_cast<uint8_t>(x2 > 0 ?  x2 : 0);
    const uint8_t c3_0 = static_cast<uint8_t>(x3 < 0 ? -x3 : 0);
    const uint8_t c3_1 = static_cast<uint8_t>(x3 > 0 ?  x3 : 0);
    const uint32_t p32 = uint32_t(static_cast<uint8_t>(c0_0 + c1_0))
                       | (uint32_t(static_cast<uint8_t>(c0_1 + c1_0)) << 8)
                       | (uint32_t(static_cast<uint8_t>(c0_0 + c1_1)) << 16)
                       | (uint32_t(static_cast<uint8_t>(c0_1 + c1_1)) << 24);
    const uint8x16_t vp = vreinterpretq_u8_u32(vdupq_n_u32(p32));
    const uint32x4_t vq32 = {
        uint32_t(static_cast<uint8_t>(c2_0 + c3_0)) * 0x01010101u,
        uint32_t(static_cast<uint8_t>(c2_1 + c3_0)) * 0x01010101u,
        uint32_t(static_cast<uint8_t>(c2_0 + c3_1)) * 0x01010101u,
        uint32_t(static_cast<uint8_t>(c2_1 + c3_1)) * 0x01010101u
    };
    vst1q_u8(dst_lo, vaddq_u8(vp, vreinterpretq_u8_u32(vq32)));
}

__attribute__((always_inline))
inline void hbcq_arm64_build_nib_u16(const int8_t * __restrict x4,
                                     uint8_t * __restrict dst_lo,
                                     uint8_t * __restrict dst_hi) {
    const int16_t x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
    const uint16_t c0_0 = static_cast<uint16_t>(x0 < 0 ? -x0 : 0);
    const uint16_t c0_1 = static_cast<uint16_t>(x0 > 0 ?  x0 : 0);
    const uint16_t c1_0 = static_cast<uint16_t>(x1 < 0 ? -x1 : 0);
    const uint16_t c1_1 = static_cast<uint16_t>(x1 > 0 ?  x1 : 0);
    const uint16_t c2_0 = static_cast<uint16_t>(x2 < 0 ? -x2 : 0);
    const uint16_t c2_1 = static_cast<uint16_t>(x2 > 0 ?  x2 : 0);
    const uint16_t c3_0 = static_cast<uint16_t>(x3 < 0 ? -x3 : 0);
    const uint16_t c3_1 = static_cast<uint16_t>(x3 > 0 ?  x3 : 0);
    const uint16x4_t vp4 = {
        static_cast<uint16_t>(c0_0 + c1_0), static_cast<uint16_t>(c0_1 + c1_0),
        static_cast<uint16_t>(c0_0 + c1_1), static_cast<uint16_t>(c0_1 + c1_1)
    };
    const uint16x8_t vp8 = vcombine_u16(vp4, vp4);
    const uint16x8_t u07  = vaddq_u16(vp8, vcombine_u16(vdup_n_u16(static_cast<uint16_t>(c2_0 + c3_0)),
                                                        vdup_n_u16(static_cast<uint16_t>(c2_1 + c3_0))));
    const uint16x8_t u815 = vaddq_u16(vp8, vcombine_u16(vdup_n_u16(static_cast<uint16_t>(c2_0 + c3_1)),
                                                        vdup_n_u16(static_cast<uint16_t>(c2_1 + c3_1))));
    vst1q_u8(dst_lo, vuzp1q_u8(vreinterpretq_u8_u16(u07), vreinterpretq_u8_u16(u815)));
    vst1q_u8(dst_hi, vuzp2q_u8(vreinterpretq_u8_u16(u07), vreinterpretq_u8_u16(u815)));
}

inline void hbcq_build_arm64_u_lut(const int8_t * __restrict xq, int K,
                                   uint8_t * __restrict dst_u_lo,
                                   uint8_t * __restrict dst_u_hi,
                                   int32_t * __restrict dst_sum_xg,
                                   int32_t * __restrict dst_sum_abs,
                                   int32_t * __restrict dst_mode_g) {
    const int n_g = K / 128;
    for (int g = 0; g < n_g; ++g) {
        const int8_t * xg = xq + static_cast<size_t>(g) * 128u;
        uint8_t * lo_g = dst_u_lo + static_cast<size_t>(g) * 512u;
        uint8_t * hi_g = dst_u_hi + static_cast<size_t>(g) * 512u;

        int16x8_t sx0 = vdupq_n_s16(0), sx1 = vdupq_n_s16(0);
        uint16x8_t sa0 = vdupq_n_u16(0), sa1 = vdupq_n_u16(0);
        uint16x8_t vmax_nib = vdupq_n_u16(0);
        uint16_t byte_l1[16];

        for (int c = 0; c < 8; ++c) {
            const int8x16_t vx = vld1q_s8(xg + c * 16);
            const int16x8_t xl = vmovl_s8(vget_low_s8(vx));
            const int16x8_t xh = vmovl_high_s8(vx);
            sx0 = vaddq_s16(sx0, xl);
            sx1 = vaddq_s16(sx1, xh);
            const uint16x8_t al = vreinterpretq_u16_s16(vabsq_s16(xl));
            const uint16x8_t ah = vreinterpretq_u16_s16(vabsq_s16(xh));
            sa0 = vaddq_u16(sa0, al);
            sa1 = vaddq_u16(sa1, ah);
            const uint16x8_t p2 = vpaddq_u16(al, ah);
            const uint16x8_t p4 = vpaddq_u16(p2, p2);
            vmax_nib = vmaxq_u16(vmax_nib, p4);
            const uint16x8_t p8 = vpaddq_u16(p4, p4);
            byte_l1[2 * c + 0] = vgetq_lane_u16(p8, 0);
            byte_l1[2 * c + 1] = vgetq_lane_u16(p8, 1);
        }

        dst_sum_xg[g]  = vaddlvq_s16(vaddq_s16(sx0, sx1));
        dst_sum_abs[g] = static_cast<int32_t>(vaddlvq_u16(vaddq_u16(sa0, sa1)));
        const uint16_t max_nib  = vmaxvq_u16(vmax_nib);
        const uint16_t max_pair = vmaxvq_u16(vaddq_u16(vld1q_u16(byte_l1), vld1q_u16(byte_l1 + 8)));
        const int32_t mode = (max_pair <= 255u) ? 0 : ((max_nib <= 255u) ? 1 : 2);
        dst_mode_g[g] = mode;

        if (mode <= 1) {
            for (int p = 0; p < 8; ++p) {
                uint8_t * dst = lo_g + static_cast<size_t>(p) * 64u;
                hbcq_arm64_build_nib_u8(xg + p * 8 + 0,       dst +  0);
                hbcq_arm64_build_nib_u8(xg + p * 8 + 4,       dst + 16);
                hbcq_arm64_build_nib_u8(xg + (p + 8) * 8 + 0, dst + 32);
                hbcq_arm64_build_nib_u8(xg + (p + 8) * 8 + 4, dst + 48);
            }
        } else {
            for (int p = 0; p < 8; ++p) {
                uint8_t * dlo = lo_g + static_cast<size_t>(p) * 64u;
                uint8_t * dhi = hi_g + static_cast<size_t>(p) * 64u;
                hbcq_arm64_build_nib_u16(xg + p * 8 + 0,       dlo +  0, dhi +  0);
                hbcq_arm64_build_nib_u16(xg + p * 8 + 4,       dlo + 16, dhi + 16);
                hbcq_arm64_build_nib_u16(xg + (p + 8) * 8 + 0, dlo + 32, dhi + 32);
                hbcq_arm64_build_nib_u16(xg + (p + 8) * 8 + 4, dlo + 48, dhi + 48);
            }
        }
    }
}

struct HbcqArm64TempLut {
    int K = 0;
    std::vector<int8_t>  q_copy;
    std::vector<uint8_t> u_lo;
    std::vector<uint8_t> u_hi;
    std::vector<int32_t> meta; // [sum_xg(n_g), sum_abs(n_g), mode_g(n_g)]

    HbcqActQ8View ensure_view(const HbcqActQ8View & src) {
        if (src.u_lo != nullptr && src.u_hi != nullptr && src.sum_abs != nullptr && src.mode_g != nullptr) {
            return src;
        }
        const size_t k_sz = static_cast<size_t>(src.K);
        const size_t n_g  = static_cast<size_t>(src.K / 128);
        if (K != src.K || q_copy.size() != k_sz || std::memcmp(q_copy.data(), src.q, k_sz) != 0) {
            K = src.K;
            q_copy.resize(k_sz);
            std::memcpy(q_copy.data(), src.q, k_sz);
            const size_t lut_bytes = static_cast<size_t>(src.K / 4) * 16u;
            if (u_lo.size() != lut_bytes) u_lo.resize(lut_bytes);
            if (u_hi.size() != lut_bytes) u_hi.resize(lut_bytes);
            if (meta.size() != n_g * 3u)  meta.resize(n_g * 3u);
            hbcq_build_arm64_u_lut(src.q, src.K, u_lo.data(), u_hi.data(),
                                   meta.data(), meta.data() + n_g, meta.data() + 2u * n_g);
        }
        HbcqActQ8View out = src;
        out.sum_xg  = (src.sum_xg != nullptr) ? src.sum_xg : meta.data();
        out.u_lo    = u_lo.data();
        out.u_hi    = u_hi.data();
        out.sum_abs = meta.data() + n_g;
        out.mode_g  = meta.data() + 2u * n_g;
        return out;
    }
};

} // namespace detail
#endif // __aarch64__

// Fast activation preparation on QuantInputA8:
// - x86_64 AVX2: zero-LUT, only computes sum_xg[K/128] via SIMD
// - ARM64 NEON: builds Stage-4-ordered U(b) Nibble-LUT (<2us for K=3072!) inside QuantInputA8
//   so every downstream matvec (Q/K/V, gate/up, 8-16 MoE experts) shares it at zero rebuild cost!
inline void populate_hbcq_lut_on_a8(QuantInputA8 & xq) {
    if (xq.K <= 0 || (xq.K % 128) != 0) {
        xq.has_hbcq = false;
        return;
    }
    const size_t n_g = static_cast<size_t>(xq.K / 128);
#if defined(__aarch64__)
    const size_t lut_bytes = static_cast<size_t>(xq.K / 4) * 16u;
    if (xq.hbcq_lo.size() != lut_bytes) xq.hbcq_lo.resize(lut_bytes);
    if (xq.hbcq_hi.size() != lut_bytes) xq.hbcq_hi.resize(lut_bytes);
    if (xq.hbcq_sum_xg.size() != n_g * 3u) xq.hbcq_sum_xg.resize(n_g * 3u);
    detail::hbcq_build_arm64_u_lut(
        xq.q.data(), xq.K,
        xq.hbcq_lo.data(),
        reinterpret_cast<uint8_t *>(xq.hbcq_hi.data()),
        xq.hbcq_sum_xg.data(),
        xq.hbcq_sum_xg.data() + n_g,
        xq.hbcq_sum_xg.data() + 2u * n_g);
#else
    if (xq.hbcq_sum_xg.size() != n_g) xq.hbcq_sum_xg.resize(n_g);
    hbcq_compute_sum_xg(xq.q.data(), xq.K, xq.hbcq_sum_xg.data());
#endif
    xq.has_hbcq = true;
}

inline void ensure_hbcq_lut(QuantInputA8 & xq) {
    if (!xq.has_hbcq || xq.K <= 0 || (xq.K % 128) != 0 ||
#if defined(__aarch64__)
        xq.hbcq_sum_xg.size() < static_cast<size_t>(xq.K / 128) * 3u ||
        xq.hbcq_lo.size() < static_cast<size_t>(xq.K / 4) * 16u ||
        xq.hbcq_hi.size() < static_cast<size_t>(xq.K / 4) * 16u
#else
        xq.hbcq_sum_xg.size() < static_cast<size_t>(xq.K / 128)
#endif
    ) {
        populate_hbcq_lut_on_a8(xq);
    }
}

inline void quantize_a8_hbcq(const float * __restrict x, int K, int rot_in,
                             const uint32_t * __restrict sign_in_bits,
                             const void * __restrict perm_ptr, bool perm_is_u16,
                             QuantInputA8 & out) {
    out.K = K;
    out.perm_ptr = perm_ptr;
    out.perm_is_u16 = perm_is_u16;
    out.has_tvq2d = false;
    const size_t pad_k = static_cast<size_t>((K + 63) & ~63);
    if (out.q.size() != pad_k) out.q.resize(pad_k, 0);
    else if (pad_k > static_cast<size_t>(K)) std::memset(out.q.data() + K, 0, pad_k - static_cast<size_t>(K));

    const float * src = x;
    if (perm_ptr != nullptr || rot_in > 1) {
        if (K <= 16384) {
            alignas(64) float stack_buf[16384];
            if (perm_ptr != nullptr) {
                if (perm_is_u16) {
                    const auto * p = static_cast<const uint16_t *>(perm_ptr);
                    for (int i = 0; i < K; ++i) stack_buf[i] = x[p[i]];
                } else {
                    const auto * p = static_cast<const uint32_t *>(perm_ptr);
                    for (int i = 0; i < K; ++i) stack_buf[i] = x[p[i]];
                }
                if (rot_in > 1) {
                    if (sign_in_bits != nullptr) {
                        for (int i = 0; i < K; ++i) {
                            if (get_sign_bit(sign_in_bits, i)) stack_buf[i] = -stack_buf[i];
                        }
                    }
                    fwht_f32_inplace(stack_buf, static_cast<size_t>(K), rot_in);
                }
            } else {
                rotate_in_f32(x, stack_buf, K, rot_in, sign_in_bits);
            }
            quantize_q8_segment(stack_buf, K, out.q.data(), out.scale, out.sum_a);
        } else {
            std::vector<float> heap_buf(static_cast<size_t>(K));
            if (perm_ptr != nullptr) {
                if (perm_is_u16) {
                    const auto * p = static_cast<const uint16_t *>(perm_ptr);
                    for (int i = 0; i < K; ++i) heap_buf[static_cast<size_t>(i)] = x[p[i]];
                } else {
                    const auto * p = static_cast<const uint32_t *>(perm_ptr);
                    for (int i = 0; i < K; ++i) heap_buf[static_cast<size_t>(i)] = x[p[i]];
                }
                if (rot_in > 1) {
                    if (sign_in_bits != nullptr) {
                        for (int i = 0; i < K; ++i) {
                            if (get_sign_bit(sign_in_bits, i)) heap_buf[static_cast<size_t>(i)] = -heap_buf[static_cast<size_t>(i)];
                        }
                    }
                    fwht_f32_inplace(heap_buf.data(), static_cast<size_t>(K), rot_in);
                }
            } else {
                rotate_in_f32(x, heap_buf.data(), K, rot_in, sign_in_bits);
            }
            quantize_q8_segment(heap_buf.data(), K, out.q.data(), out.scale, out.sum_a);
        }
    } else {
        quantize_q8_segment(src, K, out.q.data(), out.scale, out.sum_a);
    }
    populate_hbcq_lut_on_a8(out);
}

inline void build_hbcq_lut(const float * __restrict x, int K, int rot_in,
                           const uint32_t * __restrict sign_in_bits,
                           const void * __restrict perm_ptr, bool perm_is_u16,
                           HbcqActLut & out) {
    if (K <= 0 || (K % 128) != 0) {
        throw std::runtime_error("TARKH HBCQ: K must be a positive multiple of 128");
    }
    QuantInputA8 tmp;
    quantize_a8_hbcq(x, K, rot_in, sign_in_bits, perm_ptr, perm_is_u16, tmp);
    build_hbcq_lut_from_q8(tmp.q.data(), K, tmp.scale, out);
}

inline void build_hbcq_lut(const HbcqMatrixView & W, const float * __restrict x, HbcqActLut & out) {
    build_hbcq_lut(x, W.K, W.rot_in, W.sign_in_bits, W.perm_ptr, W.perm_is_u16, out);
}

// ============================================================================
// 3. Exact 0-ULP Integer 128-Weight Bitplane Dot Kernels (Zero-Transpose!)
//    Exact identity: sum_{j=0..127} sgn_j * x_j == 2 * sum(bit_j * x_j) - sum(x_j)
//    (and on ARM64: -2 * sum((-bit_j) * x_j) - sum(x_j), saving BSL!)
//    100% 0-ULP exact for ALL int8_t in [-128, +127], zero overflow!
// ============================================================================

inline int32_t hbcq_dot128_scalar(const uint8_t * __restrict bp16,
                                  const uint8_t * __restrict lo_g,
                                  const int8_t  * __restrict hi_g) {
    uint32_t sum_lo = 0;
    int32_t  sum_hi = 0;
    for (int m = 0; m < 16; ++m) {
        const uint8_t byte = bp16[m];
        const uint8_t n0 = byte & 0x0Fu;
        const uint8_t n1 = byte >> 4;
        const size_t o0 = static_cast<size_t>(2 * m) * 16u;
        const size_t o1 = o0 + 16u;
        sum_lo += static_cast<uint32_t>(lo_g[o0 + n0]) + static_cast<uint32_t>(lo_g[o1 + n1]);
        sum_hi += static_cast<int32_t>(hi_g[o0 + n0])  + static_cast<int32_t>(hi_g[o1 + n1]);
    }
    return sum_hi * 256 + static_cast<int32_t>(sum_lo);
}

inline int32_t hbcq_dot128_q8_scalar(const uint8_t * __restrict bp16,
                                     const int8_t  * __restrict xq_g) {
    int32_t dot = 0;
    for (int m = 0; m < 16; ++m) {
        const uint8_t byte = bp16[m];
        const int8_t * x8 = xq_g + m * 8;
        dot += ((byte & 0x01u) ? static_cast<int32_t>(x8[0]) : -static_cast<int32_t>(x8[0]));
        dot += ((byte & 0x02u) ? static_cast<int32_t>(x8[1]) : -static_cast<int32_t>(x8[1]));
        dot += ((byte & 0x04u) ? static_cast<int32_t>(x8[2]) : -static_cast<int32_t>(x8[2]));
        dot += ((byte & 0x08u) ? static_cast<int32_t>(x8[3]) : -static_cast<int32_t>(x8[3]));
        dot += ((byte & 0x10u) ? static_cast<int32_t>(x8[4]) : -static_cast<int32_t>(x8[4]));
        dot += ((byte & 0x20u) ? static_cast<int32_t>(x8[5]) : -static_cast<int32_t>(x8[5]));
        dot += ((byte & 0x40u) ? static_cast<int32_t>(x8[6]) : -static_cast<int32_t>(x8[6]));
        dot += ((byte & 0x80u) ? static_cast<int32_t>(x8[7]) : -static_cast<int32_t>(x8[7]));
    }
    return dot;
}

#if defined(__AVX2__)
namespace detail {

__attribute__((always_inline))
inline __m256i hbcq_avx2_shuf_mask() {
    return _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3
    );
}

__attribute__((always_inline))
inline __m256i hbcq_avx2_bit_mask() {
    return _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
}

// 4-instruction unpack of 32 packed bits -> 32 unsigned {0, 1} bytes
__attribute__((always_inline))
inline __m256i hbcq_unpack32_u01_avx2(const uint8_t * __restrict bp4,
                                      __m256i shuf, __m256i bmask, __m256i ones8) {
    uint32_t w;
    std::memcpy(&w, bp4, 4);
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(w)), shuf);
    return _mm256_min_epu8(_mm256_and_si256(v, bmask), ones8);
}

// Exact 128-element sum(bit_j * x_j) accumulated into 16 int16 lanes (max |lane| <= 1024)
__attribute__((always_inline))
inline __m256i hbcq_dot128_pos_acc16_avx2(const uint8_t * __restrict bp16,
                                          __m256i x0, __m256i x1, __m256i x2, __m256i x3,
                                          __m256i shuf, __m256i bmask, __m256i ones8) {
    __m256i acc = _mm256_maddubs_epi16(hbcq_unpack32_u01_avx2(bp16 +  0, shuf, bmask, ones8), x0);
    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(hbcq_unpack32_u01_avx2(bp16 +  4, shuf, bmask, ones8), x1));
    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(hbcq_unpack32_u01_avx2(bp16 +  8, shuf, bmask, ones8), x2));
    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(hbcq_unpack32_u01_avx2(bp16 + 12, shuf, bmask, ones8), x3));
    return acc;
}

__attribute__((always_inline))
inline int32_t hbcq_hsum16_avx2(__m256i acc16, __m256i ones16) {
    const __m256i d  = _mm256_madd_epi16(acc16, ones16);
    const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
    const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s1);
}

// 4-way simultaneous horizontal sum of 4 __m256i int16x16 accumulators -> __m128i [sum0, sum1, sum2, sum3]
__attribute__((always_inline))
inline __m128i hbcq_hsum16_4x_avx2(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i ones16) {
    const __m256i d0 = _mm256_madd_epi16(a0, ones16);
    const __m256i d1 = _mm256_madd_epi16(a1, ones16);
    const __m256i d2 = _mm256_madd_epi16(a2, ones16);
    const __m256i d3 = _mm256_madd_epi16(a3, ones16);
    const __m256i t0 = _mm256_add_epi32(_mm256_unpacklo_epi32(d0, d1), _mm256_unpackhi_epi32(d0, d1));
    const __m256i t1 = _mm256_add_epi32(_mm256_unpacklo_epi32(d2, d3), _mm256_unpackhi_epi32(d2, d3));
    const __m256i u0 = _mm256_unpacklo_epi64(t0, t1);
    const __m256i u1 = _mm256_unpackhi_epi64(t0, t1);
    const __m256i s8 = _mm256_add_epi32(u0, u1);
    return _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
}

// Exact {+1, -1} 128-element dot product for single bitplane on AVX2
__attribute__((always_inline))
inline int32_t hbcq_dot128_q8_avx2(const uint8_t * __restrict bp16,
                                   __m256i x0, __m256i x1, __m256i x2, __m256i x3,
                                   int32_t sum_xg_g,
                                   __m256i shuf, __m256i bmask, __m256i ones8, __m256i ones16) {
    const __m256i acc16 = hbcq_dot128_pos_acc16_avx2(bp16, x0, x1, x2, x3, shuf, bmask, ones8);
    return 2 * hbcq_hsum16_avx2(acc16, ones16) - sum_xg_g;
}

} // namespace detail
#endif // __AVX2__

#if defined(__aarch64__)
namespace detail {

static constexpr uint8_t kArmHbcqBitMask[16] = {
    0x01u, 0x02u, 0x04u, 0x08u, 0x10u, 0x20u, 0x40u, 0x80u,
    0x01u, 0x02u, 0x04u, 0x08u, 0x10u, 0x20u, 0x40u, 0x80u
};
// Only 4 TBL index registers needed (vextq_u8 shifts upper 8 bytes -> saves 4 NEON regs & eliminates spills!)
static constexpr uint8_t kArmHbcqIdx[4][16] = {
    { 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1 },
    { 2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3 },
    { 4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5 },
    { 6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7 }
};

#if defined(__ARM_FEATURE_DOTPROD)
// 3 instructions per 16 weights (TBL + CMTST + SDOT): computes acc_neg = sum((-bit_j) * x_j)!
// Exact {+1, -1} dot = -(2 * vaddvq_s32(acc_neg) + sum_xg_g).
__attribute__((always_inline))
inline int32x4_t hbcq_dot128_neg_sdot_arm64(const uint8_t * __restrict bp16,
                                            int8x16_t x0, int8x16_t x1, int8x16_t x2, int8x16_t x3,
                                            int8x16_t x4, int8x16_t x5, int8x16_t x6, int8x16_t x7,
                                            uint8x16_t i0, uint8x16_t i1, uint8x16_t i2, uint8x16_t i3,
                                            uint8x16_t bmask) {
    const uint8x16_t bv0 = vld1q_u8(bp16);
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(bv0, i0), bmask)), x0);
    acc = vdotq_s32(acc, vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(bv0, i1), bmask)), x1);
    acc = vdotq_s32(acc, vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(bv0, i2), bmask)), x2);
    acc = vdotq_s32(acc, vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(bv0, i3), bmask)), x3);
    const uint8x16_t bv1 = vextq_u8(bv0, bv0, 8);
    acc = vdotq_s32(acc, vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(bv1, i0), bmask)), x4);
    acc = vdotq_s32(acc, vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(bv1, i1), bmask)), x5);
    acc = vdotq_s32(acc, vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(bv1, i2), bmask)), x6);
    acc = vdotq_s32(acc, vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(bv1, i3), bmask)), x7);
    return acc;
}

__attribute__((always_inline))
inline int32x4_t hbcq_reduce4_neg_to_dots_arm64(int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3,
                                                int32_t sum_xg_g) {
    const int32x4_t p01 = vpaddq_s32(a0, a1);
    const int32x4_t p23 = vpaddq_s32(a2, a3);
    const int32x4_t s4  = vpaddq_s32(p01, p23);
    return vnegq_s32(vaddq_s32(vaddq_s32(s4, s4), vdupq_n_s32(sum_xg_g)));
}
#else
// Portable ARM64 NEON (no dotprod): TBL + CMTST + AND + SADALP (zero multiplies, exact int16!)
__attribute__((always_inline))
inline int32_t hbcq_dot128_pos_neon_arm64(const uint8_t * __restrict bp16,
                                          int8x16_t x0, int8x16_t x1, int8x16_t x2, int8x16_t x3,
                                          int8x16_t x4, int8x16_t x5, int8x16_t x6, int8x16_t x7,
                                          uint8x16_t i0, uint8x16_t i1, uint8x16_t i2, uint8x16_t i3,
                                          uint8x16_t bmask) {
    const uint8x16_t bv0 = vld1q_u8(bp16);
    int16x8_t acc = vpaddlq_s8(vreinterpretq_s8_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(bv0, i0), bmask), vreinterpretq_u8_s8(x0))));
    acc = vpadalq_s8(acc, vreinterpretq_s8_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(bv0, i1), bmask), vreinterpretq_u8_s8(x1))));
    acc = vpadalq_s8(acc, vreinterpretq_s8_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(bv0, i2), bmask), vreinterpretq_u8_s8(x2))));
    acc = vpadalq_s8(acc, vreinterpretq_s8_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(bv0, i3), bmask), vreinterpretq_u8_s8(x3))));
    const uint8x16_t bv1 = vextq_u8(bv0, bv0, 8);
    acc = vpadalq_s8(acc, vreinterpretq_s8_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(bv1, i0), bmask), vreinterpretq_u8_s8(x4))));
    acc = vpadalq_s8(acc, vreinterpretq_s8_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(bv1, i1), bmask), vreinterpretq_u8_s8(x5))));
    acc = vpadalq_s8(acc, vreinterpretq_s8_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(bv1, i2), bmask), vreinterpretq_u8_s8(x6))));
    acc = vpadalq_s8(acc, vreinterpretq_s8_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(bv1, i3), bmask), vreinterpretq_u8_s8(x7))));
    return vaddlvq_s16(acc);
}
#endif // __ARM_FEATURE_DOTPROD

#if defined(__ARM_FEATURE_MATMUL_INT8)
// Pack pair of tokens (xa[K], xb[K]) into 2x8 SMMLA strips: [xa[0..7], xb[0..7]], [xa[8..15], xb[8..15]], ...
inline void hbcq_pack_xpair_i8mm(const int8_t * __restrict xa,
                                 const int8_t * __restrict xb,
                                 int8_t * __restrict dst,
                                 int K) {
    for (int i = 0; i < K; i += 16) {
        const int64x2_t va = vreinterpretq_s64_s8(vld1q_s8(xa + i));
        const int64x2_t vb = vreinterpretq_s64_s8(vld1q_s8(xb + i));
        vst1q_s8(dst + static_cast<size_t>(i) * 2u +  0, vreinterpretq_s8_s64(vzip1q_s64(va, vb)));
        vst1q_s8(dst + static_cast<size_t>(i) * 2u + 16, vreinterpretq_s8_s64(vzip2q_s64(va, vb)));
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

} // namespace detail
#endif // __aarch64__

// ============================================================================
// 4. Exact Dequantization & L2 Norm Helpers (Row / Full Matrix / Orig Basis)
// ============================================================================

inline uint16_t hbcq_read_u16(const uint8_t * p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

inline void decode_hbcq_row_rotated_f32(const HbcqMatrixView & W, int row, float * __restrict dst) {
    const int k = W.row_k(row);
    const int n_g = W.K / 128;
    const uint8_t * rp = W.row_ptr(row);
    const float s_mu = f16_to_f32(hbcq_read_u16(rp));
    float s_a[4]{};
    for (int b = 0; b < k; ++b) {
        s_a[b] = f16_to_f32(hbcq_read_u16(rp + 2 + 2 * b));
    }
    const uint8_t * gp = rp + 2 * (1 + k);
    const size_t g_step = static_cast<size_t>(1 + 17 * k);
    for (int g = 0; g < n_g; ++g, gp += g_step) {
        const float mu_val = s_mu * static_cast<float>(static_cast<int8_t>(gp[0]));
        float a_val[4]{};
        for (int b = 0; b < k; ++b) {
            a_val[b] = s_a[b] * static_cast<float>(gp[1 + b]);
        }
        const uint8_t * bits = gp + 1 + k;
        float * out_g = dst + static_cast<size_t>(g) * 128u;
        for (int j = 0; j < 128; ++j) {
            const int byte_i = j >> 3;
            const int bit_i  = j & 7;
            float w = mu_val;
            for (int b = 0; b < k; ++b) {
                const uint8_t bit = (bits[b * 16 + byte_i] >> bit_i) & 1u;
                w += bit ? a_val[b] : -a_val[b];
            }
            out_g[j] = w;
        }
    }
}

inline void decode_hbcq_row_orig_f32(const HbcqMatrixView & W, int row, float * __restrict out_K) {
    if (W.rot_out > 1) {
        throw std::runtime_error("TARKH HBCQ: decode_hbcq_row_orig_f32 requires rot_out <= 1");
    }
    if (W.perm_ptr == nullptr) {
        decode_hbcq_row_rotated_f32(W, row, out_K);
        if (W.rot_in > 1) {
            fwht_f32_inplace(out_K, W.K, W.rot_in);
            if (W.sign_in_bits != nullptr) {
                for (int c = 0; c < W.K; ++c) {
                    if (get_sign_bit(W.sign_in_bits, c)) out_K[c] = -out_K[c];
                }
            }
        }
    } else {
        std::vector<float> tmp(static_cast<size_t>(W.K));
        decode_hbcq_row_rotated_f32(W, row, tmp.data());
        if (W.rot_in > 1) {
            fwht_f32_inplace(tmp.data(), W.K, W.rot_in);
            if (W.sign_in_bits != nullptr) {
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

inline void decode_hbcq_rotated_f32(const HbcqMatrixView & W, float * __restrict out_NK) {
    for (int r = 0; r < W.N; ++r) {
        decode_hbcq_row_rotated_f32(W, r, out_NK + static_cast<size_t>(r) * static_cast<size_t>(W.K));
    }
}

// Fast exact per-row L2 norm ||W_rot[row]||_2 via 64-bit popcount identities (zero per-weight loop!)
inline float hbcq_row_l2_norm(const HbcqMatrixView & W, int row) {
    const int k = W.row_k(row);
    const int n_g = W.K / 128;
    const uint8_t * rp = W.row_ptr(row);
    const double s_mu = static_cast<double>(f16_to_f32(hbcq_read_u16(rp)));
    double s_a[4]{};
    for (int b = 0; b < k; ++b) {
        s_a[b] = static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 2 + 2 * b)));
    }
    const uint8_t * gp = rp + 2 * (1 + k);
    const size_t g_step = static_cast<size_t>(1 + 17 * k);
    double sq = 0.0;
    for (int g = 0; g < n_g; ++g, gp += g_step) {
        const double mu = s_mu * static_cast<double>(static_cast<int8_t>(gp[0]));
        double av[4]{};
        uint64_t w0[4]{}, w1[4]{};
        const uint8_t * bits = gp + 1 + k;
        double g_sq = 128.0 * mu * mu;
        for (int b = 0; b < k; ++b) {
            av[b] = s_a[b] * static_cast<double>(gp[1 + b]);
            std::memcpy(&w0[b], bits + b * 16, 8);
            std::memcpy(&w1[b], bits + b * 16 + 8, 8);
            const int pop = __builtin_popcountll(w0[b]) + __builtin_popcountll(w1[b]);
            g_sq += 128.0 * av[b] * av[b];
            g_sq += 2.0 * mu * av[b] * static_cast<double>(2 * pop - 128);
        }
        for (int b1 = 0; b1 < k; ++b1) {
            for (int b2 = b1 + 1; b2 < k; ++b2) {
                const int diff = __builtin_popcountll(w0[b1] ^ w0[b2]) + __builtin_popcountll(w1[b1] ^ w1[b2]);
                g_sq += 2.0 * av[b1] * av[b2] * static_cast<double>(128 - 2 * diff);
            }
        }
        sq += g_sq;
    }
    return static_cast<float>(std::sqrt(std::max(0.0, sq)));
}

// ============================================================================
// 5. Exact Single-Row Dot Product & Direct Register-Resident GEMV/GEMM Engine
// ============================================================================

inline float exact_row_dot_lut(const HbcqMatrixView & W, int row, const HbcqActLutView & lut) {
    const int k = W.row_k(row);
    const int n_g = W.K / 128;
    const uint8_t * rp = W.row_ptr(row);
    const float s_mu = f16_to_f32(hbcq_read_u16(rp));
    float s_a[4]{};
    for (int b = 0; b < k; ++b) {
        s_a[b] = f16_to_f32(hbcq_read_u16(rp + 2 + 2 * b));
    }
    const uint8_t * gp = rp + 2 * (1 + k);
    const size_t g_step = static_cast<size_t>(1 + 17 * k);
    int64_t acc_mu = 0;
    int64_t acc_a[4] = { 0, 0, 0, 0 };
    for (int g = 0; g < n_g; ++g, gp += g_step) {
        const int32_t mu_q = static_cast<int32_t>(static_cast<int8_t>(gp[0]));
        acc_mu += static_cast<int64_t>(mu_q) * static_cast<int64_t>(lut.sum_xg[g]);
        const uint8_t * bits = gp + 1 + k;
        const uint8_t * lo_g = lut.lo + static_cast<size_t>(g) * 512u;
        const int8_t  * hi_g = lut.hi + static_cast<size_t>(g) * 512u;
        for (int b = 0; b < k; ++b) {
            const int32_t d = hbcq_dot128_scalar(bits + b * 16, lo_g, hi_g);
            acc_a[b] += static_cast<int64_t>(gp[1 + b]) * static_cast<int64_t>(d);
        }
    }
    double acc = static_cast<double>(s_mu) * static_cast<double>(acc_mu);
    for (int b = 0; b < k; ++b) {
        acc += static_cast<double>(s_a[b]) * static_cast<double>(acc_a[b]);
    }
    return static_cast<float>(acc * static_cast<double>(lut.scale));
}

// Fast SIMD 0-ULP exact single-row dot product directly on QuantInputA8 (used by ExactLmHeadIndex!)
inline float exact_row_dot_q8(const HbcqMatrixView & W, int row, const QuantInputA8 & xq) {
    const int k = W.row_k(row);
    const int n_g = W.K / 128;
    const uint8_t * rp = W.row_ptr(row);
    const float s_mu = f16_to_f32(hbcq_read_u16(rp));
    float s_a[4]{};
    for (int b = 0; b < k; ++b) {
        s_a[b] = f16_to_f32(hbcq_read_u16(rp + 2 + 2 * b));
    }
    const int8_t * q = xq.q.data();
    const int32_t * sum_xg = (xq.has_hbcq && xq.K == W.K && xq.hbcq_sum_xg.size() >= static_cast<size_t>(n_g))
                             ? xq.hbcq_sum_xg.data() : nullptr;

    const uint8_t * gp = rp + 2 * (1 + k);
    const size_t g_step = static_cast<size_t>(1 + 17 * k);
    int64_t acc_mu = 0;
    int64_t acc_a[4] = { 0, 0, 0, 0 };

#if defined(__AVX2__)
    const __m256i shuf   = detail::hbcq_avx2_shuf_mask();
    const __m256i bmask  = detail::hbcq_avx2_bit_mask();
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int g = 0; g < n_g; ++g, gp += g_step) {
        const int8_t * xg = q + static_cast<size_t>(g) * 128u;
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32));
        const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64));
        const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96));
        int32_t sg;
        if (sum_xg) {
            sg = sum_xg[g];
        } else {
            const __m256i s16 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_maddubs_epi16(ones8, x0), _mm256_maddubs_epi16(ones8, x1)),
                _mm256_add_epi16(_mm256_maddubs_epi16(ones8, x2), _mm256_maddubs_epi16(ones8, x3)));
            sg = detail::hbcq_hsum16_avx2(s16, ones16);
        }
        acc_mu += static_cast<int64_t>(static_cast<int8_t>(gp[0])) * static_cast<int64_t>(sg);
        const uint8_t * bits = gp + 1 + k;
        if (k == 4) {
            const __m256i a0 = detail::hbcq_dot128_pos_acc16_avx2(bits +  0, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i a1 = detail::hbcq_dot128_pos_acc16_avx2(bits + 16, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i a2 = detail::hbcq_dot128_pos_acc16_avx2(bits + 32, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i a3 = detail::hbcq_dot128_pos_acc16_avx2(bits + 48, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m128i p4 = detail::hbcq_hsum16_4x_avx2(a0, a1, a2, a3, ones16);
            const __m128i d4 = _mm_sub_epi32(_mm_add_epi32(p4, p4), _mm_set1_epi32(sg));
            alignas(16) int32_t dv[4];
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dv), d4);
            acc_a[0] += static_cast<int64_t>(gp[1]) * static_cast<int64_t>(dv[0]);
            acc_a[1] += static_cast<int64_t>(gp[2]) * static_cast<int64_t>(dv[1]);
            acc_a[2] += static_cast<int64_t>(gp[3]) * static_cast<int64_t>(dv[2]);
            acc_a[3] += static_cast<int64_t>(gp[4]) * static_cast<int64_t>(dv[3]);
        } else {
            for (int b = 0; b < k; ++b) {
                const int32_t d = detail::hbcq_dot128_q8_avx2(bits + b * 16, x0, x1, x2, x3, sg, shuf, bmask, ones8, ones16);
                acc_a[b] += static_cast<int64_t>(gp[1 + b]) * static_cast<int64_t>(d);
            }
        }
    }
#elif defined(__aarch64__)
    const uint8x16_t bmask = vld1q_u8(detail::kArmHbcqBitMask);
    const uint8x16_t i0 = vld1q_u8(detail::kArmHbcqIdx[0]);
    const uint8x16_t i1 = vld1q_u8(detail::kArmHbcqIdx[1]);
    const uint8x16_t i2 = vld1q_u8(detail::kArmHbcqIdx[2]);
    const uint8x16_t i3 = vld1q_u8(detail::kArmHbcqIdx[3]);
#if defined(__ARM_FEATURE_DOTPROD)
    if (k == 4) {
        int64x2_t acc01 = vdupq_n_s64(0);
        int64x2_t acc23 = vdupq_n_s64(0);
        for (int g = 0; g < n_g; ++g, gp += g_step) {
            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const int8x16_t x0 = vld1q_s8(xg +   0), x1 = vld1q_s8(xg +  16);
            const int8x16_t x2 = vld1q_s8(xg +  32), x3 = vld1q_s8(xg +  48);
            const int8x16_t x4 = vld1q_s8(xg +  64), x5 = vld1q_s8(xg +  80);
            const int8x16_t x6 = vld1q_s8(xg +  96), x7 = vld1q_s8(xg + 112);
            int32_t sg;
            if (sum_xg) {
                sg = sum_xg[g];
            } else {
                int16x8_t s0 = vpaddlq_s8(x0), s1 = vpaddlq_s8(x1);
                s0 = vpadalq_s8(s0, x2); s1 = vpadalq_s8(s1, x3);
                s0 = vpadalq_s8(s0, x4); s1 = vpadalq_s8(s1, x5);
                s0 = vpadalq_s8(s0, x6); s1 = vpadalq_s8(s1, x7);
                sg = vaddlvq_s16(vaddq_s16(s0, s1));
            }
            acc_mu += static_cast<int64_t>(static_cast<int8_t>(gp[0])) * static_cast<int64_t>(sg);
            const uint8_t * bits = gp + 5;
            const int32x4_t a0 = detail::hbcq_dot128_neg_sdot_arm64(bits +  0, x0, x1, x2, x3, x4, x5, x6, x7, i0, i1, i2, i3, bmask);
            const int32x4_t a1 = detail::hbcq_dot128_neg_sdot_arm64(bits + 16, x0, x1, x2, x3, x4, x5, x6, x7, i0, i1, i2, i3, bmask);
            const int32x4_t a2 = detail::hbcq_dot128_neg_sdot_arm64(bits + 32, x0, x1, x2, x3, x4, x5, x6, x7, i0, i1, i2, i3, bmask);
            const int32x4_t a3 = detail::hbcq_dot128_neg_sdot_arm64(bits + 48, x0, x1, x2, x3, x4, x5, x6, x7, i0, i1, i2, i3, bmask);
            const int32x4_t d4 = detail::hbcq_reduce4_neg_to_dots_arm64(a0, a1, a2, a3, sg);
            uint32_t aqw = 0;
            std::memcpy(&aqw, gp + 1, 4);
            const int32x4_t aq4 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(aqw))))));
            acc01 = vmlal_s32(acc01, vget_low_s32(d4), vget_low_s32(aq4));
            acc23 = vmlal_high_s32(acc23, d4, aq4);
        }
        vst1q_s64(acc_a + 0, acc01);
        vst1q_s64(acc_a + 2, acc23);
    } else
#endif
    {
        for (int g = 0; g < n_g; ++g, gp += g_step) {
            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const int8x16_t x0 = vld1q_s8(xg +   0), x1 = vld1q_s8(xg +  16);
            const int8x16_t x2 = vld1q_s8(xg +  32), x3 = vld1q_s8(xg +  48);
            const int8x16_t x4 = vld1q_s8(xg +  64), x5 = vld1q_s8(xg +  80);
            const int8x16_t x6 = vld1q_s8(xg +  96), x7 = vld1q_s8(xg + 112);
            int32_t sg;
            if (sum_xg) {
                sg = sum_xg[g];
            } else {
                int16x8_t s0 = vpaddlq_s8(x0), s1 = vpaddlq_s8(x1);
                s0 = vpadalq_s8(s0, x2); s1 = vpadalq_s8(s1, x3);
                s0 = vpadalq_s8(s0, x4); s1 = vpadalq_s8(s1, x5);
                s0 = vpadalq_s8(s0, x6); s1 = vpadalq_s8(s1, x7);
                sg = vaddlvq_s16(vaddq_s16(s0, s1));
            }
            acc_mu += static_cast<int64_t>(static_cast<int8_t>(gp[0])) * static_cast<int64_t>(sg);
            const uint8_t * bits = gp + 1 + k;
#if defined(__ARM_FEATURE_DOTPROD)
            for (int b = 0; b < k; ++b) {
                const int32x4_t an = detail::hbcq_dot128_neg_sdot_arm64(bits + b * 16, x0, x1, x2, x3, x4, x5, x6, x7, i0, i1, i2, i3, bmask);
                const int32_t d = -(2 * vaddvq_s32(an) + sg);
                acc_a[b] += static_cast<int64_t>(gp[1 + b]) * static_cast<int64_t>(d);
            }
#else
            for (int b = 0; b < k; ++b) {
                const int32_t dp = detail::hbcq_dot128_pos_neon_arm64(bits + b * 16, x0, x1, x2, x3, x4, x5, x6, x7, i0, i1, i2, i3, bmask);
                const int32_t d = 2 * dp - sg;
                acc_a[b] += static_cast<int64_t>(gp[1 + b]) * static_cast<int64_t>(d);
            }
#endif
        }
    }
#else
    for (int g = 0; g < n_g; ++g, gp += g_step) {
        const int8_t * xg = q + static_cast<size_t>(g) * 128u;
        int32_t sg = 0;
        if (sum_xg) {
            sg = sum_xg[g];
        } else {
            for (int j = 0; j < 128; ++j) sg += static_cast<int32_t>(xg[j]);
        }
        acc_mu += static_cast<int64_t>(static_cast<int8_t>(gp[0])) * static_cast<int64_t>(sg);
        const uint8_t * bits = gp + 1 + k;
        for (int b = 0; b < k; ++b) {
            const int32_t d = hbcq_dot128_q8_scalar(bits + b * 16, xg);
            acc_a[b] += static_cast<int64_t>(gp[1 + b]) * static_cast<int64_t>(d);
        }
    }
#endif

    double acc = static_cast<double>(s_mu) * static_cast<double>(acc_mu);
    for (int b = 0; b < k; ++b) {
        acc += static_cast<double>(s_a[b]) * static_cast<double>(acc_a[b]);
    }
    return static_cast<float>(acc * static_cast<double>(xq.scale));
}

namespace detail {

// Legacy LUT-based chunk evaluator (kept for matvec_lut_scalar & manual HbcqActLut callers without .q)
template <bool kForceScalar>
inline void hbcq_eval_rows_chunk(const HbcqMatrixView & W,
                                 const HbcqActLutView * luts,
                                 int B,
                                 float * const * ys,
                                 int r_begin,
                                 int r_end) {
    (void)kForceScalar;
    const int n_g = W.K / 128;
    for (int r = r_begin; r < r_end; ++r) {
        const int kr = W.row_k(r);
        const uint8_t * rp = W.row_ptr(r);
        const float s_mu = f16_to_f32(hbcq_read_u16(rp));
        float s_a[4]{};
        for (int p = 0; p < kr; ++p) s_a[p] = f16_to_f32(hbcq_read_u16(rp + 2 + 2 * p));
        const uint8_t * gp0 = rp + 2 * (1 + kr);
        const size_t g_step = static_cast<size_t>(1 + 17 * kr);
        for (int b = 0; b < B; ++b) {
            int64_t acc_mu = 0;
            int64_t acc_a[4] = { 0, 0, 0, 0 };
            const uint8_t * gp = gp0;
            for (int g = 0; g < n_g; ++g, gp += g_step) {
                acc_mu += static_cast<int64_t>(static_cast<int8_t>(gp[0])) * static_cast<int64_t>(luts[b].sum_xg[g]);
                const uint8_t * bits = gp + 1 + kr;
                const uint8_t * lo_g = luts[b].lo + static_cast<size_t>(g) * 512u;
                const int8_t  * hi_g = luts[b].hi + static_cast<size_t>(g) * 512u;
                for (int p = 0; p < kr; ++p) {
                    const int32_t d = hbcq_dot128_scalar(bits + p * 16, lo_g, hi_g);
                    acc_a[p] += static_cast<int64_t>(gp[1 + p]) * static_cast<int64_t>(d);
                }
            }
            double acc = static_cast<double>(s_mu) * static_cast<double>(acc_mu);
            for (int p = 0; p < kr; ++p) acc += static_cast<double>(s_a[p]) * static_cast<double>(acc_a[p]);
            ys[b][r] = static_cast<float>(acc * static_cast<double>(luts[b].scale));
        }
    }
}

// ============================================================================
// 5A. x86_64 AVX2 Direct Register-Resident GEMV (B=1) & Batched GEMM (B>=2)
// ============================================================================
#if defined(__AVX2__)

// Helper: accumulate 4-bitplane dot vector d4 (4xint32) * aq[4] (4xuint8) into acc_a64 (__m256i 4xint64)
__attribute__((always_inline))
inline __m256i hbcq_acc4_i64_avx2(__m256i acc_a64, __m128i d4, const uint8_t * aq4_ptr) {
    uint32_t aq_u32;
    std::memcpy(&aq_u32, aq4_ptr, 4);
    const __m128i aq4   = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(aq_u32)));
    const __m256i aq64  = _mm256_cvtepi32_epi64(aq4);
    const __m256i d64   = _mm256_cvtepi32_epi64(d4);
    return _mm256_add_epi64(acc_a64, _mm256_mul_epi32(aq64, d64));
}

// B=1 Uniform k=4 (Nanbeige4.3-3B ALL layers, LM Head across all models!)
// 1-row linear contiguous DRAM stream + prefetcht0 (4 groups ahead) -> +20% on out-of-L3 DRAM!
__attribute__((noinline))
inline void hbcq_eval_b1_k4_avx2(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                 float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const size_t row_stride = hbcq_row_bytes(4, W.K);
    constexpr size_t g_step = 69; // 1 + 17*4
    const int8_t  * __restrict q      = xq.q;
    const int32_t * __restrict sum_xg = xq.sum_xg;
    const double sx = static_cast<double>(xq.scale);

    const __m256i shuf  = hbcq_avx2_shuf_mask();
    const __m256i bmask = hbcq_avx2_bit_mask();
    const __m256i ones8 = _mm256_set1_epi8(1);

    const uint8_t * rp = W.data + static_cast<size_t>(r_begin) * row_stride;
    for (int r = r_begin; r < r_end; ++r, rp += row_stride) {
        const float s_mu0 = f16_to_f32(hbcq_read_u16(rp));
        const float s_a0[4] = {
            f16_to_f32(hbcq_read_u16(rp + 2)), f16_to_f32(hbcq_read_u16(rp + 4)),
            f16_to_f32(hbcq_read_u16(rp + 6)), f16_to_f32(hbcq_read_u16(rp + 8))
        };
        const uint8_t * gp = rp + 10;
        int64_t acc_mu0 = 0;
        __m256i acc_a0 = _mm256_setzero_si256();
#if !defined(__clang__)
        #pragma GCC unroll 1
#endif
        for (int g = 0; g < n_g; ++g, gp += g_step) {
            __builtin_prefetch(gp + 4 * g_step, 0, 3);
            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96));
            const int32_t sg = sum_xg[g];
            acc_mu0 += static_cast<int64_t>(static_cast<int8_t>(gp[0])) * static_cast<int64_t>(sg);
            const uint8_t * b0 = gp + 5;
            const __m256i t0 = hbcq_dot128_pos_acc16_avx2(b0 +  0, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t1 = hbcq_dot128_pos_acc16_avx2(b0 + 16, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t2 = hbcq_dot128_pos_acc16_avx2(b0 + 32, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t3 = hbcq_dot128_pos_acc16_avx2(b0 + 48, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m128i p4 = hbcq_hsum16_4x_avx2(t0, t1, t2, t3, _mm256_set1_epi16(1));
            const __m128i d4 = _mm_sub_epi32(_mm_add_epi32(p4, p4), _mm_set1_epi32(sg));
            acc_a0 = hbcq_acc4_i64_avx2(acc_a0, d4, gp + 1);
        }
        alignas(32) int64_t a0v[4];
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(a0v), acc_a0);
        double acc0 = static_cast<double>(s_mu0) * static_cast<double>(acc_mu0);
        for (int p = 0; p < 4; ++p) acc0 += static_cast<double>(s_a0[p]) * static_cast<double>(a0v[p]);
        y[r] = static_cast<float>(acc0 * sx);
    }
}

// B=1 Uniform k=3 (MiniCPM5-15B-A2.5B MoE & Attention!)
// 2 rows at a time (only 2 clean DRAM streams + prefetcht0) sharing x0..x3!
__attribute__((noinline))
inline void hbcq_eval_b1_k3_avx2(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                 float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const size_t row_stride = hbcq_row_bytes(3, W.K);
    constexpr size_t g_step = 52; // 1 + 17*3
    const int8_t  * __restrict q      = xq.q;
    const int32_t * __restrict sum_xg = xq.sum_xg;
    const double sx = static_cast<double>(xq.scale);

    const __m256i shuf  = hbcq_avx2_shuf_mask();
    const __m256i bmask = hbcq_avx2_bit_mask();
    const __m256i ones8 = _mm256_set1_epi8(1);

    int r = r_begin;
    const uint8_t * rp0 = W.data + static_cast<size_t>(r) * row_stride;

    for (; r + 1 < r_end; r += 2, rp0 += 2 * row_stride) {
        const uint8_t * rp1 = rp0 + row_stride;
        const float s_mu0 = f16_to_f32(hbcq_read_u16(rp0));
        const float s_mu1 = f16_to_f32(hbcq_read_u16(rp1));
        const float s_a0[3] = {
            f16_to_f32(hbcq_read_u16(rp0 + 2)),
            f16_to_f32(hbcq_read_u16(rp0 + 4)),
            f16_to_f32(hbcq_read_u16(rp0 + 6))
        };
        const float s_a1[3] = {
            f16_to_f32(hbcq_read_u16(rp1 + 2)),
            f16_to_f32(hbcq_read_u16(rp1 + 4)),
            f16_to_f32(hbcq_read_u16(rp1 + 6))
        };
        const uint8_t * gp0 = rp0 + 8;
        const uint8_t * gp1 = rp1 + 8;
        int64_t acc_mu0 = 0, acc_mu1 = 0;
        int64_t acc_a0[3] = {}, acc_a1[3] = {};

#if !defined(__clang__)
        #pragma GCC unroll 1
#endif
        for (int g = 0; g < n_g; ++g, gp0 += g_step, gp1 += g_step) {
            __builtin_prefetch(gp0 + 4 * g_step, 0, 3);
            __builtin_prefetch(gp1 + 4 * g_step, 0, 3);

            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96));
            const int32_t sg = sum_xg[g];
            const __m128i vsg = _mm_set1_epi32(sg);

            acc_mu0 += static_cast<int64_t>(static_cast<int8_t>(gp0[0])) * static_cast<int64_t>(sg);
            acc_mu1 += static_cast<int64_t>(static_cast<int8_t>(gp1[0])) * static_cast<int64_t>(sg);

            const __m256i ones16 = _mm256_set1_epi16(1);
            alignas(16) int32_t dv[4];
            {
                const __m256i t0 = hbcq_dot128_pos_acc16_avx2(gp0 +  4, x0, x1, x2, x3, shuf, bmask, ones8);
                const __m256i t1 = hbcq_dot128_pos_acc16_avx2(gp0 + 20, x0, x1, x2, x3, shuf, bmask, ones8);
                const __m256i t2 = hbcq_dot128_pos_acc16_avx2(gp0 + 36, x0, x1, x2, x3, shuf, bmask, ones8);
                const __m256i t3 = hbcq_dot128_pos_acc16_avx2(gp1 +  4, x0, x1, x2, x3, shuf, bmask, ones8);
                const __m128i p4 = hbcq_hsum16_4x_avx2(t0, t1, t2, t3, ones16);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dv), _mm_sub_epi32(_mm_add_epi32(p4, p4), vsg));
                acc_a0[0] += static_cast<int64_t>(gp0[1]) * static_cast<int64_t>(dv[0]);
                acc_a0[1] += static_cast<int64_t>(gp0[2]) * static_cast<int64_t>(dv[1]);
                acc_a0[2] += static_cast<int64_t>(gp0[3]) * static_cast<int64_t>(dv[2]);
                acc_a1[0] += static_cast<int64_t>(gp1[1]) * static_cast<int64_t>(dv[3]);
            }
            {
                const __m256i t0 = hbcq_dot128_pos_acc16_avx2(gp1 + 20, x0, x1, x2, x3, shuf, bmask, ones8);
                const __m256i t1 = hbcq_dot128_pos_acc16_avx2(gp1 + 36, x0, x1, x2, x3, shuf, bmask, ones8);
                const int32_t d1 = 2 * hbcq_hsum16_avx2(t0, ones16) - sg;
                const int32_t d2 = 2 * hbcq_hsum16_avx2(t1, ones16) - sg;
                acc_a1[1] += static_cast<int64_t>(gp1[2]) * static_cast<int64_t>(d1);
                acc_a1[2] += static_cast<int64_t>(gp1[3]) * static_cast<int64_t>(d2);
            }
        }

        const double y0 = static_cast<double>(s_mu0) * static_cast<double>(acc_mu0)
                        + static_cast<double>(s_a0[0]) * static_cast<double>(acc_a0[0])
                        + static_cast<double>(s_a0[1]) * static_cast<double>(acc_a0[1])
                        + static_cast<double>(s_a0[2]) * static_cast<double>(acc_a0[2]);
        const double y1 = static_cast<double>(s_mu1) * static_cast<double>(acc_mu1)
                        + static_cast<double>(s_a1[0]) * static_cast<double>(acc_a1[0])
                        + static_cast<double>(s_a1[1]) * static_cast<double>(acc_a1[1])
                        + static_cast<double>(s_a1[2]) * static_cast<double>(acc_a1[2]);
        y[r + 0] = static_cast<float>(y0 * sx);
        y[r + 1] = static_cast<float>(y1 * sx);
    }

    if (r < r_end) {
        const float s_mu0 = f16_to_f32(hbcq_read_u16(rp0));
        const float s_a0[3] = {
            f16_to_f32(hbcq_read_u16(rp0 + 2)),
            f16_to_f32(hbcq_read_u16(rp0 + 4)),
            f16_to_f32(hbcq_read_u16(rp0 + 6))
        };
        const uint8_t * gp0 = rp0 + 8;
        int64_t acc_mu0 = 0;
        int64_t acc_a0[3] = { 0, 0, 0 };
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int g = 0; g < n_g; ++g, gp0 += g_step) {
            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96));
            const int32_t sg = sum_xg[g];
            acc_mu0 += static_cast<int64_t>(static_cast<int8_t>(gp0[0])) * static_cast<int64_t>(sg);
            const __m256i t0 = hbcq_dot128_pos_acc16_avx2(gp0 +  4, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t1 = hbcq_dot128_pos_acc16_avx2(gp0 + 20, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t2 = hbcq_dot128_pos_acc16_avx2(gp0 + 36, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m128i p4 = hbcq_hsum16_4x_avx2(t0, t1, t2, t2, ones16);
            alignas(16) int32_t dv[4];
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dv), _mm_sub_epi32(_mm_add_epi32(p4, p4), _mm_set1_epi32(sg)));
            acc_a0[0] += static_cast<int64_t>(gp0[1]) * static_cast<int64_t>(dv[0]);
            acc_a0[1] += static_cast<int64_t>(gp0[2]) * static_cast<int64_t>(dv[1]);
            acc_a0[2] += static_cast<int64_t>(gp0[3]) * static_cast<int64_t>(dv[2]);
        }
        double acc = static_cast<double>(s_mu0) * static_cast<double>(acc_mu0)
                   + static_cast<double>(s_a0[0]) * static_cast<double>(acc_a0[0])
                   + static_cast<double>(s_a0[1]) * static_cast<double>(acc_a0[1])
                   + static_cast<double>(s_a0[2]) * static_cast<double>(acc_a0[2]);
        y[r] = static_cast<float>(acc * sx);
    }
}

// B=1 Uniform k=2 (Qwen4-35B-A3B MoE experts!)
// 2 rows at a time = 4 bitplanes = 1 clean hsum16_4x + 1 acc_a __m256i reg, 2 linear DRAM streams!
__attribute__((noinline))
inline void hbcq_eval_b1_k2_avx2(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                 float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const size_t row_stride = hbcq_row_bytes(2, W.K);
    constexpr size_t g_step = 35; // 1 + 17*2
    const int8_t  * __restrict q      = xq.q;
    const int32_t * __restrict sum_xg = xq.sum_xg;
    const double sx = static_cast<double>(xq.scale);

    const __m256i shuf  = hbcq_avx2_shuf_mask();
    const __m256i bmask = hbcq_avx2_bit_mask();
    const __m256i ones8 = _mm256_set1_epi8(1);

    int r = r_begin;
    const uint8_t * rp0 = W.data + static_cast<size_t>(r) * row_stride;

    for (; r + 1 < r_end; r += 2, rp0 += 2 * row_stride) {
        const uint8_t * rp1 = rp0 + row_stride;
        const float s_mu0 = f16_to_f32(hbcq_read_u16(rp0));
        const float s_mu1 = f16_to_f32(hbcq_read_u16(rp1));
        const float sa00 = f16_to_f32(hbcq_read_u16(rp0 + 2));
        const float sa01 = f16_to_f32(hbcq_read_u16(rp0 + 4));
        const float sa10 = f16_to_f32(hbcq_read_u16(rp1 + 2));
        const float sa11 = f16_to_f32(hbcq_read_u16(rp1 + 4));
        const uint8_t * gp0 = rp0 + 6;
        const uint8_t * gp1 = rp1 + 6;
        int64_t acc_mu0 = 0, acc_mu1 = 0;
        __m256i acc_a01 = _mm256_setzero_si256();

#if !defined(__clang__)
        #pragma GCC unroll 1
#endif
        for (int g = 0; g < n_g; ++g, gp0 += g_step, gp1 += g_step) {
            __builtin_prefetch(gp0 + 6 * g_step, 0, 3);
            __builtin_prefetch(gp1 + 6 * g_step, 0, 3);

            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96));
            const int32_t sg = sum_xg[g];

            acc_mu0 += static_cast<int64_t>(static_cast<int8_t>(gp0[0])) * static_cast<int64_t>(sg);
            acc_mu1 += static_cast<int64_t>(static_cast<int8_t>(gp1[0])) * static_cast<int64_t>(sg);

            const __m256i t0 = hbcq_dot128_pos_acc16_avx2(gp0 +  3, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t1 = hbcq_dot128_pos_acc16_avx2(gp0 + 19, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t2 = hbcq_dot128_pos_acc16_avx2(gp1 +  3, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t3 = hbcq_dot128_pos_acc16_avx2(gp1 + 19, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m128i p4 = hbcq_hsum16_4x_avx2(t0, t1, t2, t3, _mm256_set1_epi16(1));
            const __m128i d4 = _mm_sub_epi32(_mm_add_epi32(p4, p4), _mm_set1_epi32(sg));
            const __m128i aq4 = _mm_setr_epi32(gp0[1], gp0[2], gp1[1], gp1[2]);
            acc_a01 = _mm256_add_epi64(acc_a01, _mm256_mul_epi32(_mm256_cvtepi32_epi64(aq4), _mm256_cvtepi32_epi64(d4)));
        }

        alignas(32) int64_t a01v[4];
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(a01v), acc_a01);
        const double y0 = static_cast<double>(s_mu0) * static_cast<double>(acc_mu0)
                        + static_cast<double>(sa00)  * static_cast<double>(a01v[0])
                        + static_cast<double>(sa01)  * static_cast<double>(a01v[1]);
        const double y1 = static_cast<double>(s_mu1) * static_cast<double>(acc_mu1)
                        + static_cast<double>(sa10)  * static_cast<double>(a01v[2])
                        + static_cast<double>(sa11)  * static_cast<double>(a01v[3]);
        y[r + 0] = static_cast<float>(y0 * sx);
        y[r + 1] = static_cast<float>(y1 * sx);
    }

    if (r < r_end) {
        const float s_mu0 = f16_to_f32(hbcq_read_u16(rp0));
        const float sa0 = f16_to_f32(hbcq_read_u16(rp0 + 2));
        const float sa1 = f16_to_f32(hbcq_read_u16(rp0 + 4));
        const uint8_t * gp0 = rp0 + 6;
        int64_t acc_mu0 = 0, acc_a0 = 0, acc_a1 = 0;
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int g = 0; g < n_g; ++g, gp0 += g_step) {
            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96));
            const int32_t sg = sum_xg[g];
            acc_mu0 += static_cast<int64_t>(static_cast<int8_t>(gp0[0])) * static_cast<int64_t>(sg);
            const int32_t d0 = hbcq_dot128_q8_avx2(gp0 +  3, x0, x1, x2, x3, sg, shuf, bmask, ones8, ones16);
            const int32_t d1 = hbcq_dot128_q8_avx2(gp0 + 19, x0, x1, x2, x3, sg, shuf, bmask, ones8, ones16);
            acc_a0 += static_cast<int64_t>(gp0[1]) * static_cast<int64_t>(d0);
            acc_a1 += static_cast<int64_t>(gp0[2]) * static_cast<int64_t>(d1);
        }
        const double acc = static_cast<double>(s_mu0) * static_cast<double>(acc_mu0)
                         + static_cast<double>(sa0) * static_cast<double>(acc_a0)
                         + static_cast<double>(sa1) * static_cast<double>(acc_a1);
        y[r] = static_cast<float>(acc * sx);
    }
}

// B=1 Uniform k=1 (4 rows at a time = 4 bitplanes = 1 hsum16_4x sharing x0..x3!)
__attribute__((noinline))
inline void hbcq_eval_b1_k1_avx2(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                 float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const size_t row_stride = hbcq_row_bytes(1, W.K);
    constexpr size_t g_step = 18; // 1 + 17*1
    const int8_t  * __restrict q      = xq.q;
    const int32_t * __restrict sum_xg = xq.sum_xg;
    const double sx = static_cast<double>(xq.scale);

    const __m256i shuf   = hbcq_avx2_shuf_mask();
    const __m256i bmask  = hbcq_avx2_bit_mask();
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    int r = r_begin;
    const uint8_t * rp0 = W.data + static_cast<size_t>(r) * row_stride;

    for (; r + 3 < r_end; r += 4, rp0 += 4 * row_stride) {
        const uint8_t * rp[4] = { rp0, rp0 + row_stride, rp0 + 2 * row_stride, rp0 + 3 * row_stride };
        float s_mu[4], s_a[4];
        const uint8_t * gp[4];
        for (int ri = 0; ri < 4; ++ri) {
            s_mu[ri] = f16_to_f32(hbcq_read_u16(rp[ri]));
            s_a[ri]  = f16_to_f32(hbcq_read_u16(rp[ri] + 2));
            gp[ri]   = rp[ri] + 4;
        }
        int64_t acc_mu[4] = { 0, 0, 0, 0 };
        __m256i acc_a = _mm256_setzero_si256();

        for (int g = 0; g < n_g; ++g) {
            __builtin_prefetch(gp[0] + 8 * g_step, 0, 3);
            __builtin_prefetch(gp[1] + 8 * g_step, 0, 3);
            __builtin_prefetch(gp[2] + 8 * g_step, 0, 3);
            __builtin_prefetch(gp[3] + 8 * g_step, 0, 3);

            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96));
            const int32_t sg = sum_xg[g];

            acc_mu[0] += static_cast<int64_t>(static_cast<int8_t>(gp[0][0])) * static_cast<int64_t>(sg);
            acc_mu[1] += static_cast<int64_t>(static_cast<int8_t>(gp[1][0])) * static_cast<int64_t>(sg);
            acc_mu[2] += static_cast<int64_t>(static_cast<int8_t>(gp[2][0])) * static_cast<int64_t>(sg);
            acc_mu[3] += static_cast<int64_t>(static_cast<int8_t>(gp[3][0])) * static_cast<int64_t>(sg);

            const __m256i t0 = hbcq_dot128_pos_acc16_avx2(gp[0] + 2, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t1 = hbcq_dot128_pos_acc16_avx2(gp[1] + 2, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t2 = hbcq_dot128_pos_acc16_avx2(gp[2] + 2, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t3 = hbcq_dot128_pos_acc16_avx2(gp[3] + 2, x0, x1, x2, x3, shuf, bmask, ones8);
            const __m128i p4 = hbcq_hsum16_4x_avx2(t0, t1, t2, t3, ones16);
            const __m128i d4 = _mm_sub_epi32(_mm_add_epi32(p4, p4), _mm_set1_epi32(sg));
            const __m128i aq4 = _mm_setr_epi32(gp[0][1], gp[1][1], gp[2][1], gp[3][1]);
            acc_a = _mm256_add_epi64(acc_a, _mm256_mul_epi32(_mm256_cvtepi32_epi64(aq4), _mm256_cvtepi32_epi64(d4)));

            gp[0] += g_step; gp[1] += g_step; gp[2] += g_step; gp[3] += g_step;
        }

        alignas(32) int64_t av[4];
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(av), acc_a);
        for (int ri = 0; ri < 4; ++ri) {
            const double acc = static_cast<double>(s_mu[ri]) * static_cast<double>(acc_mu[ri])
                             + static_cast<double>(s_a[ri])  * static_cast<double>(av[ri]);
            y[r + ri] = static_cast<float>(acc * sx);
        }
    }

    for (; r < r_end; ++r, rp0 += row_stride) {
        const float s_mu0 = f16_to_f32(hbcq_read_u16(rp0));
        const float sa0   = f16_to_f32(hbcq_read_u16(rp0 + 2));
        const uint8_t * gp0 = rp0 + 4;
        int64_t acc_mu0 = 0, acc_a0 = 0;
        for (int g = 0; g < n_g; ++g, gp0 += g_step) {
            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96));
            const int32_t sg = sum_xg[g];
            acc_mu0 += static_cast<int64_t>(static_cast<int8_t>(gp0[0])) * static_cast<int64_t>(sg);
            const int32_t d0 = hbcq_dot128_q8_avx2(gp0 + 2, x0, x1, x2, x3, sg, shuf, bmask, ones8, ones16);
            acc_a0 += static_cast<int64_t>(gp0[1]) * static_cast<int64_t>(d0);
        }
        const double acc = static_cast<double>(s_mu0) * static_cast<double>(acc_mu0)
                         + static_cast<double>(sa0)   * static_cast<double>(acc_a0);
        y[r] = static_cast<float>(acc * sx);
    }
}

// B=1 Mixed per-row codes (hbcq1p5 / hbcq2p5): packs up to 4 bitplanes sharing x0..x3
__attribute__((noinline))
inline void hbcq_eval_b1_mixed_avx2(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                    float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const int8_t  * __restrict q      = xq.q;
    const int32_t * __restrict sum_xg = xq.sum_xg;
    const double sx = static_cast<double>(xq.scale);

    const __m256i shuf   = hbcq_avx2_shuf_mask();
    const __m256i bmask  = hbcq_avx2_bit_mask();
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    int r = r_begin;
    while (r < r_end) {
        int nr = 0, nbp = 0;
        int row_k[4], row_bp0[4];
        float s_mu[4], s_a[4][4];
        const uint8_t * gp[4];
        size_t g_step[4];
        while (r + nr < r_end && nr < 4) {
            const int kr = W.row_k(r + nr);
            if (nr > 0 && nbp + kr > 4) break;
            const uint8_t * rp = W.row_ptr(r + nr);
            row_k[nr]   = kr;
            row_bp0[nr] = nbp;
            s_mu[nr]    = f16_to_f32(hbcq_read_u16(rp));
            for (int p = 0; p < kr; ++p) s_a[nr][p] = f16_to_f32(hbcq_read_u16(rp + 2 + 2 * p));
            gp[nr]     = rp + 2 * (1 + kr);
            g_step[nr] = static_cast<size_t>(1 + 17 * kr);
            nbp += kr;
            ++nr;
        }

        int64_t acc_mu[4] = { 0, 0, 0, 0 };
        int64_t acc_a[4]  = { 0, 0, 0, 0 };
        for (int g = 0; g < n_g; ++g) {
            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg +  0));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xg + 96));
            const int32_t sg = sum_xg[g];

            uint8_t aq_slot[4] = { 0, 0, 0, 0 };
            const uint8_t * bp_ptr[4];
            int slot = 0;
            for (int ri = 0; ri < nr; ++ri) {
                __builtin_prefetch(gp[ri] + 4 * g_step[ri], 0, 3);
                acc_mu[ri] += static_cast<int64_t>(static_cast<int8_t>(gp[ri][0])) * static_cast<int64_t>(sg);
                const int kr = row_k[ri];
                const uint8_t * bits = gp[ri] + 1 + kr;
                for (int p = 0; p < kr; ++p) {
                    aq_slot[slot] = gp[ri][1 + p];
                    bp_ptr[slot]  = bits + p * 16;
                    ++slot;
                }
                gp[ri] += g_step[ri];
            }
            for (int s = nbp; s < 4; ++s) bp_ptr[s] = bp_ptr[0];

            const __m256i t0 = hbcq_dot128_pos_acc16_avx2(bp_ptr[0], x0, x1, x2, x3, shuf, bmask, ones8);
            const __m256i t1 = (nbp > 1) ? hbcq_dot128_pos_acc16_avx2(bp_ptr[1], x0, x1, x2, x3, shuf, bmask, ones8) : t0;
            const __m256i t2 = (nbp > 2) ? hbcq_dot128_pos_acc16_avx2(bp_ptr[2], x0, x1, x2, x3, shuf, bmask, ones8) : t0;
            const __m256i t3 = (nbp > 3) ? hbcq_dot128_pos_acc16_avx2(bp_ptr[3], x0, x1, x2, x3, shuf, bmask, ones8) : t0;
            const __m128i p4 = hbcq_hsum16_4x_avx2(t0, t1, t2, t3, ones16);
            alignas(16) int32_t dv[4];
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dv), _mm_sub_epi32(_mm_add_epi32(p4, p4), _mm_set1_epi32(sg)));
            for (int s = 0; s < nbp; ++s) {
                acc_a[s] += static_cast<int64_t>(aq_slot[s]) * static_cast<int64_t>(dv[s]);
            }
        }

        for (int ri = 0; ri < nr; ++ri) {
            double acc = static_cast<double>(s_mu[ri]) * static_cast<double>(acc_mu[ri]);
            const int s0 = row_bp0[ri];
            const int kr = row_k[ri];
            for (int p = 0; p < kr; ++p) acc += static_cast<double>(s_a[ri][p]) * static_cast<double>(acc_a[s0 + p]);
            y[r + ri] = static_cast<float>(acc * sx);
        }
        r += nr;
    }
}

// Chunk-major contiguous packed batch context for AVX2 B >= 2:
// Eliminates 8-way L1D cache set-conflict thrashing (page-aligned vectors) and frees 7 GPRs!
// For each tile t of bs tokens:
//   q_packed layout:  [n_g][4 chunks][bs tokens][32 bytes]  (total bs * K bytes)
//   sg_packed layout: [n_g][bs tokens]                      (total bs * n_g ints)
struct HbcqAvx2PackedBatch {
    int n_tiles = 0;
    std::vector<int>     tile_b0;
    std::vector<int>     tile_bs;
    std::vector<size_t>  tile_q_off;
    std::vector<size_t>  tile_sg_off;
    std::vector<int8_t>  q_buf;
    std::vector<int32_t> sg_buf;

    void build(const HbcqActQ8View * __restrict xqs, int B, int K) {
        const int n_g = K / 128;
        n_tiles = 0;
        tile_b0.clear();
        tile_bs.clear();
        tile_q_off.clear();
        tile_sg_off.clear();

        // Tile plan:
        //   B <= 8: single tile of size B (keeps DFLASH-2 B=8 single-pass over DRAM!)
        //   B > 8:  tiles of BT=6 (443 bp_GOPS peak, zero spills!) until rem <= 8, then 1 tile of rem
        size_t q_tot = 0, sg_tot = 0;
        int b0 = 0;
        while (b0 < B) {
            const int rem = B - b0;
            const int bs = (rem <= 8) ? rem : 6;
            tile_b0.push_back(b0);
            tile_bs.push_back(bs);
            tile_q_off.push_back(q_tot);
            tile_sg_off.push_back(sg_tot);
            if (bs >= 2) {
                q_tot  += static_cast<size_t>(bs) * static_cast<size_t>(K);
                sg_tot += static_cast<size_t>(bs) * static_cast<size_t>(n_g);
            }
            b0 += bs;
            ++n_tiles;
        }
        if (q_buf.size() < q_tot)   q_buf.resize(q_tot);
        if (sg_buf.size() < sg_tot) sg_buf.resize(sg_tot);

        for (int t = 0; t < n_tiles; ++t) {
            const int bs = tile_bs[static_cast<size_t>(t)];
            if (bs < 2) continue;
            const int tb0 = tile_b0[static_cast<size_t>(t)];
            int8_t  * dst_q  = q_buf.data()  + tile_q_off[static_cast<size_t>(t)];
            int32_t * dst_sg = sg_buf.data() + tile_sg_off[static_cast<size_t>(t)];
            for (int g = 0; g < n_g; ++g) {
                const size_t goff = static_cast<size_t>(g) * 128u;
                int32_t * sg_g = dst_sg + static_cast<size_t>(g) * static_cast<size_t>(bs);
                for (int bi = 0; bi < bs; ++bi) sg_g[bi] = xqs[tb0 + bi].sum_xg[g];
                for (int c = 0; c < 4; ++c) {
                    int8_t * d = dst_q + static_cast<size_t>(g * 4 + c) * static_cast<size_t>(bs) * 32u;
                    const size_t xoff = goff + static_cast<size_t>(c) * 32u;
                    for (int bi = 0; bi < bs; ++bi) {
                        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[tb0 + bi].q + xoff));
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + static_cast<size_t>(bi) * 32u), v);
                    }
                }
            }
        }
    }
};

// Zero-spill Packed-X Batched AVX2 kernel (hits 443 bp_GOPS at BT=6, 406 bp_GOPS at BT=8!)
template <int BT>
__attribute__((noinline))
inline void hbcq_eval_bt_packed_avx2(const HbcqMatrixView & W,
                                     const int8_t * __restrict xp_base,
                                     const int32_t * __restrict sg_base,
                                     const HbcqActQ8View * __restrict xqs,
                                     float * const * __restrict ys,
                                     int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const __m256i shuf  = hbcq_avx2_shuf_mask();
    const __m256i bmask = hbcq_avx2_bit_mask();
    const __m256i ones8 = _mm256_set1_epi8(1);

    double sx[BT];
    for (int bi = 0; bi < BT; ++bi) sx[bi] = static_cast<double>(xqs[bi].scale);

    const bool uniform = !W.is_mixed();
    const int uk = uniform ? W.uniform_k() : 0;
    const size_t u_row_stride = uniform ? hbcq_row_bytes(uk, W.K) : 0;
    constexpr size_t g_xp_stride = static_cast<size_t>(4 * BT * 32);

    for (int r = r_begin; r < r_end; ++r) {
        const int kr = uniform ? uk : W.row_k(r);
        const uint8_t * rp = uniform ? (W.data + static_cast<size_t>(r) * u_row_stride) : W.row_ptr(r);
        const float s_mu = f16_to_f32(hbcq_read_u16(rp));
        float s_a[4]{};
        for (int p = 0; p < kr; ++p) s_a[p] = f16_to_f32(hbcq_read_u16(rp + 2 + 2 * p));
        const uint8_t * gp = rp + 2 * (1 + kr);
        const size_t g_step = static_cast<size_t>(1 + 17 * kr);

        int64_t acc_mu[BT]{};
        int64_t acc_a[4][BT]{};

        for (int g = 0; g < n_g; ++g, gp += g_step) {
            __builtin_prefetch(gp + 3 * g_step, 0, 3);
            const int32_t * sg = sg_base + static_cast<size_t>(g) * static_cast<size_t>(BT);
            const int64_t mu_q = static_cast<int64_t>(static_cast<int8_t>(gp[0]));
            for (int bi = 0; bi < BT; ++bi) acc_mu[bi] += mu_q * static_cast<int64_t>(sg[bi]);

            const uint8_t * bits = gp + 1 + kr;
            const int8_t * xp_g = xp_base + static_cast<size_t>(g) * g_xp_stride;

#if !defined(__clang__)
            #pragma GCC unroll 1
#endif
            for (int p = 0; p < kr; ++p) {
                const uint8_t * bp = bits + p * 16;
                __m256i acc[BT];
                {
                    const __m256i b = hbcq_unpack32_u01_avx2(bp, shuf, bmask, ones8);
                    for (int bi = 0; bi < BT; ++bi) {
                        acc[bi] = _mm256_maddubs_epi16(
                            b, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xp_g + static_cast<size_t>(bi) * 32u)));
                    }
                }
#if !defined(__clang__)
                #pragma GCC unroll 1
#endif
                for (int c = 1; c < 4; ++c) {
                    const __m256i b = hbcq_unpack32_u01_avx2(bp + c * 4, shuf, bmask, ones8);
                    const int8_t * xc = xp_g + static_cast<size_t>(c) * static_cast<size_t>(BT * 32);
                    for (int bi = 0; bi < BT; ++bi) {
                        acc[bi] = _mm256_add_epi16(
                            acc[bi],
                            _mm256_maddubs_epi16(b, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xc + static_cast<size_t>(bi) * 32u))));
                    }
                }

                const __m256i ones16 = _mm256_set1_epi16(1);
                alignas(16) int32_t dv[BT];
                if constexpr (BT >= 4) {
                    const __m128i p03 = hbcq_hsum16_4x_avx2(acc[0], acc[1], acc[2], acc[3], ones16);
                    const __m128i s03 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sg));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(dv), _mm_sub_epi32(_mm_add_epi32(p03, p03), s03));
                } else {
                    for (int bi = 0; bi < BT; ++bi) dv[bi] = 2 * hbcq_hsum16_avx2(acc[bi], ones16) - sg[bi];
                }
                if constexpr (BT == 8) {
                    const __m128i p47 = hbcq_hsum16_4x_avx2(acc[4], acc[5], acc[6], acc[7], ones16);
                    const __m128i s47 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sg + 4));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(dv + 4), _mm_sub_epi32(_mm_add_epi32(p47, p47), s47));
                } else if constexpr (BT > 4) {
                    for (int bi = 4; bi < BT; ++bi) dv[bi] = 2 * hbcq_hsum16_avx2(acc[bi], ones16) - sg[bi];
                }
                const int64_t aq = static_cast<int64_t>(gp[1 + p]);
                for (int bi = 0; bi < BT; ++bi) acc_a[p][bi] += aq * static_cast<int64_t>(dv[bi]);
            }
        }

        for (int bi = 0; bi < BT; ++bi) {
            double acc = static_cast<double>(s_mu) * static_cast<double>(acc_mu[bi]);
            for (int p = 0; p < kr; ++p) acc += static_cast<double>(s_a[p]) * static_cast<double>(acc_a[p][bi]);
            ys[bi][r] = static_cast<float>(acc * sx[bi]);
        }
    }
}

inline void hbcq_eval_b1_avx2(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                              float * __restrict y, int r_begin, int r_end) {
    if (!W.is_mixed()) {
        switch (W.uniform_k()) {
            case 4: hbcq_eval_b1_k4_avx2(W, xq, y, r_begin, r_end); return;
            case 3: hbcq_eval_b1_k3_avx2(W, xq, y, r_begin, r_end); return;
            case 2: hbcq_eval_b1_k2_avx2(W, xq, y, r_begin, r_end); return;
            case 1: hbcq_eval_b1_k1_avx2(W, xq, y, r_begin, r_end); return;
            default: break;
        }
    }
    hbcq_eval_b1_mixed_avx2(W, xq, y, r_begin, r_end);
}

inline void hbcq_eval_rows_chunk_q8_avx2(const HbcqMatrixView & W,
                                         const HbcqActQ8View * __restrict xqs,
                                         int B,
                                         float * const * __restrict ys,
                                         int r_begin, int r_end,
                                         const HbcqAvx2PackedBatch * prepacked = nullptr) {
    if (B == 1) {
        hbcq_eval_b1_avx2(W, xqs[0], ys[0], r_begin, r_end);
        return;
    }
    static thread_local HbcqAvx2PackedBatch tl_pack;
    const HbcqAvx2PackedBatch * pk = prepacked;
    if (pk == nullptr) {
        tl_pack.build(xqs, B, W.K);
        pk = &tl_pack;
    }
    // Tile rows into L1D/L2-resident blocks of 16 rows when B > 8 so weights stay hot across all BT=6 tiles!
    const int row_blk = (B > 8) ? 16 : (r_end - r_begin);
    for (int rb = r_begin; rb < r_end; rb += row_blk) {
        const int re = std::min(r_end, rb + row_blk);
        for (int t = 0; t < pk->n_tiles; ++t) {
            const int b0 = pk->tile_b0[static_cast<size_t>(t)];
            const int bs = pk->tile_bs[static_cast<size_t>(t)];
            if (bs == 1) {
                hbcq_eval_b1_avx2(W, xqs[b0], ys[b0], rb, re);
                continue;
            }
            const int8_t  * xp = pk->q_buf.data()  + pk->tile_q_off[static_cast<size_t>(t)];
            const int32_t * sg = pk->sg_buf.data() + pk->tile_sg_off[static_cast<size_t>(t)];
            switch (bs) {
                case 8: hbcq_eval_bt_packed_avx2<8>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 7: hbcq_eval_bt_packed_avx2<7>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 6: hbcq_eval_bt_packed_avx2<6>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 5: hbcq_eval_bt_packed_avx2<5>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 4: hbcq_eval_bt_packed_avx2<4>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 3: hbcq_eval_bt_packed_avx2<3>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 2: hbcq_eval_bt_packed_avx2<2>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                default: break;
            }
        }
    }
}

#endif // __AVX2__

// ============================================================================
// 5B. ARM64 NEON Stage-4-Fused 16-Bitplane U(b) Nibble-LUT GEMV (B=1)
//     & Zero-Stall Batched GEMM (I8MM / Packed-X SDOT / Portable NEON)
// ============================================================================
#if defined(__aarch64__)

__attribute__((always_inline))
inline void hbcq_arm64_trn_u8(uint8x16_t & a, uint8x16_t & b) {
    const uint8x16_t t = vtrn1q_u8(a, b);
    b = vtrn2q_u8(a, b);
    a = t;
}

__attribute__((always_inline))
inline void hbcq_arm64_trn_u16(uint8x16_t & a, uint8x16_t & b) {
    const uint16x8_t ua = vreinterpretq_u16_u8(a);
    const uint16x8_t ub = vreinterpretq_u16_u8(b);
    a = vreinterpretq_u8_u16(vtrn1q_u16(ua, ub));
    b = vreinterpretq_u8_u16(vtrn2q_u16(ua, ub));
}

__attribute__((always_inline))
inline void hbcq_arm64_trn_u32(uint8x16_t & a, uint8x16_t & b) {
    const uint32x4_t ua = vreinterpretq_u32_u8(a);
    const uint32x4_t ub = vreinterpretq_u32_u8(b);
    a = vreinterpretq_u8_u32(vtrn1q_u32(ua, ub));
    b = vreinterpretq_u8_u32(vtrn2q_u32(ua, ub));
}

// In-register Stage 1..3 of 16x16 byte transpose (zero stack array, zero spills!)
__attribute__((always_inline))
inline void hbcq_arm64_transpose_s123(
    uint8x16_t & r0,  uint8x16_t & r1,  uint8x16_t & r2,  uint8x16_t & r3,
    uint8x16_t & r4,  uint8x16_t & r5,  uint8x16_t & r6,  uint8x16_t & r7,
    uint8x16_t & r8,  uint8x16_t & r9,  uint8x16_t & r10, uint8x16_t & r11,
    uint8x16_t & r12, uint8x16_t & r13, uint8x16_t & r14, uint8x16_t & r15) {
    // Stage 1: 8-bit pairs
    hbcq_arm64_trn_u8(r0,  r1);  hbcq_arm64_trn_u8(r2,  r3);
    hbcq_arm64_trn_u8(r4,  r5);  hbcq_arm64_trn_u8(r6,  r7);
    hbcq_arm64_trn_u8(r8,  r9);  hbcq_arm64_trn_u8(r10, r11);
    hbcq_arm64_trn_u8(r12, r13); hbcq_arm64_trn_u8(r14, r15);
    // Stage 2: 16-bit pairs
    hbcq_arm64_trn_u16(r0,  r2);  hbcq_arm64_trn_u16(r1,  r3);
    hbcq_arm64_trn_u16(r4,  r6);  hbcq_arm64_trn_u16(r5,  r7);
    hbcq_arm64_trn_u16(r8,  r10); hbcq_arm64_trn_u16(r9,  r11);
    hbcq_arm64_trn_u16(r12, r14); hbcq_arm64_trn_u16(r13, r15);
    // Stage 3: 32-bit pairs
    hbcq_arm64_trn_u32(r0,  r4);  hbcq_arm64_trn_u32(r1,  r5);
    hbcq_arm64_trn_u32(r2,  r6);  hbcq_arm64_trn_u32(r3,  r7);
    hbcq_arm64_trn_u32(r8,  r12); hbcq_arm64_trn_u32(r9,  r13);
    hbcq_arm64_trn_u32(r10, r14); hbcq_arm64_trn_u32(r11, r15);
}

// Fused Stage-4 transpose + 0-ULP exact 16-bitplane dot products (int16x8_t in [-16384, +16384]).
// Zero function calls inside hot loop (no AAPCS64 v0-v31 clobbers -> zero spills in mode 0 & mode 1!).
// Uses baseline ARMv8.0-A NEON only (zero SDOT/I8MM dependency -> full speed on all ARM64 CPUs!).
__attribute__((always_inline))
inline void hbcq_arm64_lut16_stage4_dots(
    uint8x16_t c0,  uint8x16_t c1,  uint8x16_t c2,  uint8x16_t c3,
    uint8x16_t c4,  uint8x16_t c5,  uint8x16_t c6,  uint8x16_t c7,
    uint8x16_t c8,  uint8x16_t c9,  uint8x16_t c10, uint8x16_t c11,
    uint8x16_t c12, uint8x16_t c13, uint8x16_t c14, uint8x16_t c15,
    const uint8_t * __restrict lo_g,
    const uint8_t * __restrict hi_g,
    int32_t mode,
    int32_t sum_abs_g,
    uint8x16_t mask_0f,
    int16x8_t & d01,
    int16x8_t & d23) {

    uint16x8_t acc0a = vdupq_n_u16(0), acc1a = vdupq_n_u16(0);
    uint16x8_t acc0b = vdupq_n_u16(0), acc1b = vdupq_n_u16(0);

    if (__builtin_expect(mode == 1, 1)) {
        // Common fast path (max_nib_l1 <= 255): U8-only TBL, decoupled UADDW accumulators
        auto step1 = [&](uint8x16_t ca, uint8x16_t cb, const uint8_t * lp) __attribute__((always_inline)) {
            const uint8x16_t tlo = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(ca), vreinterpretq_u64_u8(cb)));
            const uint8x16_t thi = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(ca), vreinterpretq_u64_u8(cb)));
            const uint8x16_t u0 = vqtbl1q_u8(vld1q_u8(lp +  0), vandq_u8(tlo, mask_0f));
            const uint8x16_t u1 = vqtbl1q_u8(vld1q_u8(lp + 16), vshrq_n_u8(tlo, 4));
            acc0a = vaddw_u8(acc0a, vget_low_u8(u0));
            acc1a = vaddw_high_u8(acc1a, u0);
            acc0b = vaddw_u8(acc0b, vget_low_u8(u1));
            acc1b = vaddw_high_u8(acc1b, u1);
            const uint8x16_t u2 = vqtbl1q_u8(vld1q_u8(lp + 32), vandq_u8(thi, mask_0f));
            const uint8x16_t u3 = vqtbl1q_u8(vld1q_u8(lp + 48), vshrq_n_u8(thi, 4));
            acc0a = vaddw_u8(acc0a, vget_low_u8(u2));
            acc1a = vaddw_high_u8(acc1a, u2);
            acc0b = vaddw_u8(acc0b, vget_low_u8(u3));
            acc1b = vaddw_high_u8(acc1b, u3);
        };
        step1(c0, c8,  lo_g +   0); step1(c1, c9,  lo_g +  64);
        step1(c2, c10, lo_g + 128); step1(c3, c11, lo_g + 192);
        step1(c4, c12, lo_g + 256); step1(c5, c13, lo_g + 320);
        step1(c6, c14, lo_g + 384); step1(c7, c15, lo_g + 448);
    } else if (mode == 0) {
        // Ultra-fast quad path (max_pair_l1 <= 255): 4 nibbles summed in uint8 -> 1 UADDW pair per 2 bytes!
        auto step0 = [&](uint8x16_t ca, uint8x16_t cb, const uint8_t * lp,
                         uint16x8_t & a0, uint16x8_t & a1) __attribute__((always_inline)) {
            const uint8x16_t tlo = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(ca), vreinterpretq_u64_u8(cb)));
            const uint8x16_t thi = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(ca), vreinterpretq_u64_u8(cb)));
            const uint8x16_t s0 = vaddq_u8(vqtbl1q_u8(vld1q_u8(lp +  0), vandq_u8(tlo, mask_0f)),
                                           vqtbl1q_u8(vld1q_u8(lp + 16), vshrq_n_u8(tlo, 4)));
            const uint8x16_t s1 = vaddq_u8(vqtbl1q_u8(vld1q_u8(lp + 32), vandq_u8(thi, mask_0f)),
                                           vqtbl1q_u8(vld1q_u8(lp + 48), vshrq_n_u8(thi, 4)));
            const uint8x16_t s  = vaddq_u8(s0, s1);
            a0 = vaddw_u8(a0, vget_low_u8(s));
            a1 = vaddw_high_u8(a1, s);
        };
        step0(c0, c8,  lo_g +   0, acc0a, acc1a); step0(c1, c9,  lo_g +  64, acc0b, acc1b);
        step0(c2, c10, lo_g + 128, acc0a, acc1a); step0(c3, c11, lo_g + 192, acc0b, acc1b);
        step0(c4, c12, lo_g + 256, acc0a, acc1a); step0(c5, c13, lo_g + 320, acc0b, acc1b);
        step0(c6, c14, lo_g + 384, acc0a, acc1a); step0(c7, c15, lo_g + 448, acc0b, acc1b);
    } else {
        // Exact mode-2 fallback (max_nib_l1 > 255, handles all int8_t in [-128, +127])
        uint8x16_t acc_hi = vdupq_n_u8(0);
        auto step2 = [&](uint8x16_t ca, uint8x16_t cb, const uint8_t * lp, const uint8_t * hp) __attribute__((always_inline)) {
            const uint8x16_t tlo = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(ca), vreinterpretq_u64_u8(cb)));
            const uint8x16_t thi = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(ca), vreinterpretq_u64_u8(cb)));
            const uint8x16_t n0 = vandq_u8(tlo, mask_0f);
            const uint8x16_t n1 = vshrq_n_u8(tlo, 4);
            const uint8x16_t ul0 = vqtbl1q_u8(vld1q_u8(lp +  0), n0);
            const uint8x16_t ul1 = vqtbl1q_u8(vld1q_u8(lp + 16), n1);
            const uint8x16_t uh0 = vqtbl1q_u8(vld1q_u8(hp +  0), n0);
            const uint8x16_t uh1 = vqtbl1q_u8(vld1q_u8(hp + 16), n1);
            acc_hi = vaddq_u8(acc_hi, vaddq_u8(uh0, uh1));
            acc0a = vaddw_u8(acc0a, vget_low_u8(ul0));
            acc1a = vaddw_high_u8(acc1a, ul0);
            acc0b = vaddw_u8(acc0b, vget_low_u8(ul1));
            acc1b = vaddw_high_u8(acc1b, ul1);
            const uint8x16_t n2 = vandq_u8(thi, mask_0f);
            const uint8x16_t n3 = vshrq_n_u8(thi, 4);
            const uint8x16_t ul2 = vqtbl1q_u8(vld1q_u8(lp + 32), n2);
            const uint8x16_t ul3 = vqtbl1q_u8(vld1q_u8(lp + 48), n3);
            const uint8x16_t uh2 = vqtbl1q_u8(vld1q_u8(hp + 32), n2);
            const uint8x16_t uh3 = vqtbl1q_u8(vld1q_u8(hp + 48), n3);
            acc_hi = vaddq_u8(acc_hi, vaddq_u8(uh2, uh3));
            acc0a = vaddw_u8(acc0a, vget_low_u8(ul2));
            acc1a = vaddw_high_u8(acc1a, ul2);
            acc0b = vaddw_u8(acc0b, vget_low_u8(ul3));
            acc1b = vaddw_high_u8(acc1b, ul3);
        };
        step2(c0, c8,  lo_g +   0, hi_g +   0); step2(c1, c9,  lo_g +  64, hi_g +  64);
        step2(c2, c10, lo_g + 128, hi_g + 128); step2(c3, c11, lo_g + 192, hi_g + 192);
        step2(c4, c12, lo_g + 256, hi_g + 256); step2(c5, c13, lo_g + 320, hi_g + 320);
        step2(c6, c14, lo_g + 384, hi_g + 384); step2(c7, c15, lo_g + 448, hi_g + 448);
        acc0a = vaddq_u16(acc0a, vshll_n_u8(vget_low_u8(acc_hi), 8));
        acc1a = vaddq_u16(acc1a, vshll_high_n_u8(acc_hi, 8));
    }

    const uint16x8_t sum0 = vaddq_u16(acc0a, acc0b);
    const uint16x8_t sum1 = vaddq_u16(acc1a, acc1b);
    // Exact in int16x8_t (even for sum_U = 16384, sum_abs = 16384: uint16(32768 - 16384) == +16384!)
    const uint16x8_t vsabs = vdupq_n_u16(static_cast<uint16_t>(sum_abs_g));
    d01 = vreinterpretq_s16_u16(vsubq_u16(vshlq_n_u16(sum0, 1), vsabs));
    d23 = vreinterpretq_s16_u16(vsubq_u16(vshlq_n_u16(sum1, 1), vsabs));
}

__attribute__((always_inline))
inline void hbcq_arm64_smlal16_u8(uint8x16_t vaq8, int16x8_t d01, int16x8_t d23,
                                  int32x4_t & a0, int32x4_t & a1, int32x4_t & a2, int32x4_t & a3) {
    const int16x8_t aq01 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vaq8)));
    const int16x8_t aq23 = vreinterpretq_s16_u16(vmovl_high_u8(vaq8));
    a0 = vmlal_s16(a0, vget_low_s16(d01), vget_low_s16(aq01));
    a1 = vmlal_high_s16(a1, d01, aq01);
    a2 = vmlal_s16(a2, vget_low_s16(d23), vget_low_s16(aq23));
    a3 = vmlal_high_s16(a3, d23, aq23);
}

__attribute__((always_inline))
inline void hbcq_arm64_flush16_i32_to_i64(int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3,
                                          int64_t dst[16]) {
    int32_t av[16];
    vst1q_s32(av +  0, a0); vst1q_s32(av +  4, a1);
    vst1q_s32(av +  8, a2); vst1q_s32(av + 12, a3);
    for (int i = 0; i < 16; ++i) dst[i] += static_cast<int64_t>(av[i]);
}

// Exact int64-accumulated fallback for ultra-large K > 65536 (n_g > 512) — zero int32 overflow for any K!
__attribute__((noinline))
inline void hbcq_eval_b1_largek_arm64(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                      float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const int8_t  * __restrict q      = xq.q;
    const int32_t * __restrict sum_xg = xq.sum_xg;
    const double sx = static_cast<double>(xq.scale);
    for (int r = r_begin; r < r_end; ++r) {
        const int kr = W.row_k(r);
        const uint8_t * rp = W.row_ptr(r);
        const double s_mu = static_cast<double>(f16_to_f32(hbcq_read_u16(rp)));
        double s_a[4]{};
        for (int p = 0; p < kr; ++p) s_a[p] = static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 2 + 2 * p)));
        const uint8_t * gp = rp + 2 * (1 + kr);
        const size_t g_step = static_cast<size_t>(1 + 17 * kr);
        int64_t acc_mu = 0, acc_a[4] = {};
        for (int g = 0; g < n_g; ++g, gp += g_step) {
            acc_mu += static_cast<int64_t>(static_cast<int8_t>(gp[0])) * static_cast<int64_t>(sum_xg[g]);
            const uint8_t * bits = gp + 1 + kr;
            const int8_t * xg = q + static_cast<size_t>(g) * 128u;
            for (int p = 0; p < kr; ++p) {
                acc_a[p] += static_cast<int64_t>(gp[1 + p]) * static_cast<int64_t>(hbcq_dot128_q8_scalar(bits + p * 16, xg));
            }
        }
        double acc = s_mu * static_cast<double>(acc_mu);
        for (int p = 0; p < kr; ++p) acc += s_a[p] * static_cast<double>(acc_a[p]);
        y[r] = static_cast<float>(acc * sx);
    }
}

// B=1 Mixed per-row codes (hbcq1p5 / hbcq2p5) & uniform tails: greedily packs up to 16 bitplanes, zero spills!
__attribute__((noinline))
inline void hbcq_eval_b1_mixed_lut16_arm64(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                           float * __restrict y, int r_begin, int r_end) {
    alignas(16) static constexpr uint8_t kZero16[16] = {};
    const int n_g = W.K / 128;
    const uint8_t * __restrict u_lo    = xq.u_lo;
    const uint8_t * __restrict u_hi    = xq.u_hi;
    const int32_t * __restrict sum_xg  = xq.sum_xg;
    const int32_t * __restrict sum_abs = xq.sum_abs;
    const int32_t * __restrict modes   = xq.mode_g;
    const double sx = static_cast<double>(xq.scale);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    int r = r_begin;
    while (r < r_end) {
        int nr = 0, nbp = 0;
        int row_k[16], row_bp0[16];
        const uint8_t * rps[16];
        const uint8_t * mu_p[16];
        size_t mu_step[16];
        const uint8_t * bp[16];
        const uint8_t * aqp[16];
        size_t bp_step[16];

        while (r + nr < r_end && nr < 16) {
            const int kr = W.row_k(r + nr);
            if (nr > 0 && nbp + kr > 16) break;
            const uint8_t * rp = W.row_ptr(r + nr);
            const uint8_t * gp = rp + 2 * (1 + kr);
            const size_t step  = static_cast<size_t>(1 + 17 * kr);
            rps[nr]     = rp;
            row_k[nr]   = kr;
            row_bp0[nr] = nbp;
            mu_p[nr]    = gp;
            mu_step[nr] = step;
            for (int p = 0; p < kr; ++p) {
                aqp[nbp]     = gp + 1 + p;
                bp[nbp]      = gp + 1 + kr + p * 16;
                bp_step[nbp] = step;
                ++nbp;
            }
            ++nr;
        }
        for (int s = nbp; s < 16; ++s) {
            aqp[s]     = kZero16;
            bp[s]      = kZero16;
            bp_step[s] = 0;
        }

        int64_t acc_mu[16] = {};
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);

        for (int g = 0; g < n_g; ++g) {
            if (g + 3 < n_g) {
                for (int ri = 0; ri < nr; ++ri) {
                    __builtin_prefetch(mu_p[ri] + 3 * mu_step[ri], 0, 0);
                }
            }
            const int64_t sg = sum_xg[g];
            for (int ri = 0; ri < nr; ++ri) {
                acc_mu[ri] += static_cast<int64_t>(static_cast<int8_t>(*mu_p[ri])) * sg;
                mu_p[ri] += mu_step[ri];
            }

            uint8x16_t v0  = vld1q_u8(bp[0]),  v1  = vld1q_u8(bp[1]);
            uint8x16_t v2  = vld1q_u8(bp[2]),  v3  = vld1q_u8(bp[3]);
            uint8x16_t v4  = vld1q_u8(bp[4]),  v5  = vld1q_u8(bp[5]);
            uint8x16_t v6  = vld1q_u8(bp[6]),  v7  = vld1q_u8(bp[7]);
            uint8x16_t v8  = vld1q_u8(bp[8]),  v9  = vld1q_u8(bp[9]);
            uint8x16_t v10 = vld1q_u8(bp[10]), v11 = vld1q_u8(bp[11]);
            uint8x16_t v12 = vld1q_u8(bp[12]), v13 = vld1q_u8(bp[13]);
            uint8x16_t v14 = vld1q_u8(bp[14]), v15 = vld1q_u8(bp[15]);

            const uint64_t aq_lo =
                uint64_t(*aqp[0])        | (uint64_t(*aqp[1]) <<  8) |
                (uint64_t(*aqp[2]) << 16) | (uint64_t(*aqp[3]) << 24) |
                (uint64_t(*aqp[4]) << 32) | (uint64_t(*aqp[5]) << 40) |
                (uint64_t(*aqp[6]) << 48) | (uint64_t(*aqp[7]) << 56);
            const uint64_t aq_hi =
                uint64_t(*aqp[8])        | (uint64_t(*aqp[9])  <<  8) |
                (uint64_t(*aqp[10]) << 16) | (uint64_t(*aqp[11]) << 24) |
                (uint64_t(*aqp[12]) << 32) | (uint64_t(*aqp[13]) << 40) |
                (uint64_t(*aqp[14]) << 48) | (uint64_t(*aqp[15]) << 56);

            for (int s = 0; s < 16; ++s) {
                bp[s]  += bp_step[s];
                aqp[s] += bp_step[s];
            }

            hbcq_arm64_transpose_s123(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);

            int16x8_t d01, d23;
            hbcq_arm64_lut16_stage4_dots(
                v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
                u_lo + static_cast<size_t>(g) * 512u,
                u_hi + static_cast<size_t>(g) * 512u,
                modes[g], sum_abs[g], mask_0f, d01, d23);

            const uint8x16_t vaq8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(aq_lo), vcreate_u64(aq_hi)));
            hbcq_arm64_smlal16_u8(vaq8, d01, d23, a0, a1, a2, a3);
        }

        int32_t av[16];
        vst1q_s32(av +  0, a0); vst1q_s32(av +  4, a1);
        vst1q_s32(av +  8, a2); vst1q_s32(av + 12, a3);
        for (int ri = 0; ri < nr; ++ri) {
            const uint8_t * rp = rps[ri];
            double acc = static_cast<double>(f16_to_f32(hbcq_read_u16(rp))) * static_cast<double>(acc_mu[ri]);
            const int s0 = row_bp0[ri];
            const int kr = row_k[ri];
            for (int p = 0; p < kr; ++p) {
                acc += static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 2 + 2 * p)))
                     * static_cast<double>(av[s0 + p]);
            }
            y[r + ri] = static_cast<float>(acc * sx);
        }
        r += nr;
    }
}

// B=1 Uniform k=4 on ARM64: 4 rows (16 bitplanes) single flat zero-spill loop + SMLAL!
__attribute__((noinline))
inline void hbcq_eval_b1_k4_lut16_arm64(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                        float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const size_t row_stride = hbcq_row_bytes(4, W.K);
    constexpr size_t g_step = 69;
    const uint8_t * __restrict u_lo    = xq.u_lo;
    const uint8_t * __restrict u_hi    = xq.u_hi;
    const int32_t * __restrict sum_xg  = xq.sum_xg;
    const int32_t * __restrict sum_abs = xq.sum_abs;
    const int32_t * __restrict modes   = xq.mode_g;
    const double sx = static_cast<double>(xq.scale);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    int r = r_begin;
    const uint8_t * rp0 = W.data + static_cast<size_t>(r) * row_stride;

    for (; r + 3 < r_end; r += 4, rp0 += 4 * row_stride) {
        const uint8_t * rp1 = rp0 + row_stride;
        const uint8_t * rp2 = rp1 + row_stride;
        const uint8_t * rp3 = rp2 + row_stride;
        const uint8_t * gp0 = rp0 + 10, * gp1 = rp1 + 10, * gp2 = rp2 + 10, * gp3 = rp3 + 10;

        int64_t acc_mu0 = 0, acc_mu1 = 0, acc_mu2 = 0, acc_mu3 = 0;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);

        for (int g = 0; g < n_g; ++g) {
            if (g + 3 < n_g) {
                __builtin_prefetch(gp0 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp1 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp2 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp3 + 3 * g_step, 0, 0);
            }
            const int64_t sg = sum_xg[g];
            acc_mu0 += static_cast<int64_t>(static_cast<int8_t>(gp0[0])) * sg;
            acc_mu1 += static_cast<int64_t>(static_cast<int8_t>(gp1[0])) * sg;
            acc_mu2 += static_cast<int64_t>(static_cast<int8_t>(gp2[0])) * sg;
            acc_mu3 += static_cast<int64_t>(static_cast<int8_t>(gp3[0])) * sg;

            uint8x16_t v0  = vld1q_u8(gp0 +  5), v1  = vld1q_u8(gp0 + 21);
            uint8x16_t v2  = vld1q_u8(gp0 + 37), v3  = vld1q_u8(gp0 + 53);
            uint8x16_t v4  = vld1q_u8(gp1 +  5), v5  = vld1q_u8(gp1 + 21);
            uint8x16_t v6  = vld1q_u8(gp1 + 37), v7  = vld1q_u8(gp1 + 53);
            uint8x16_t v8  = vld1q_u8(gp2 +  5), v9  = vld1q_u8(gp2 + 21);
            uint8x16_t v10 = vld1q_u8(gp2 + 37), v11 = vld1q_u8(gp2 + 53);
            uint8x16_t v12 = vld1q_u8(gp3 +  5), v13 = vld1q_u8(gp3 + 21);
            uint8x16_t v14 = vld1q_u8(gp3 + 37), v15 = vld1q_u8(gp3 + 53);

            hbcq_arm64_transpose_s123(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);

            int16x8_t d01, d23;
            hbcq_arm64_lut16_stage4_dots(
                v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
                u_lo + static_cast<size_t>(g) * 512u,
                u_hi + static_cast<size_t>(g) * 512u,
                modes[g], sum_abs[g], mask_0f, d01, d23);

            uint32x4_t vaq32 = vdupq_n_u32(0);
            vaq32 = vld1q_lane_u32(reinterpret_cast<const uint32_t *>(gp0 + 1), vaq32, 0);
            vaq32 = vld1q_lane_u32(reinterpret_cast<const uint32_t *>(gp1 + 1), vaq32, 1);
            vaq32 = vld1q_lane_u32(reinterpret_cast<const uint32_t *>(gp2 + 1), vaq32, 2);
            vaq32 = vld1q_lane_u32(reinterpret_cast<const uint32_t *>(gp3 + 1), vaq32, 3);
            hbcq_arm64_smlal16_u8(vreinterpretq_u8_u32(vaq32), d01, d23, a0, a1, a2, a3);

            gp0 += g_step; gp1 += g_step; gp2 += g_step; gp3 += g_step;
        }

        const uint8_t * rps[4] = { rp0, rp1, rp2, rp3 };
        const int64_t mus[4] = { acc_mu0, acc_mu1, acc_mu2, acc_mu3 };
        int32_t av[4][4];
        vst1q_s32(av[0], a0); vst1q_s32(av[1], a1);
        vst1q_s32(av[2], a2); vst1q_s32(av[3], a3);
        for (int ri = 0; ri < 4; ++ri) {
            double acc = static_cast<double>(f16_to_f32(hbcq_read_u16(rps[ri]))) * static_cast<double>(mus[ri]);
            for (int p = 0; p < 4; ++p) {
                acc += static_cast<double>(f16_to_f32(hbcq_read_u16(rps[ri] + 2 + 2 * p)))
                     * static_cast<double>(av[ri][p]);
            }
            y[r + ri] = static_cast<float>(acc * sx);
        }
    }
    if (r < r_end) hbcq_eval_b1_mixed_lut16_arm64(W, xq, y, r, r_end);
}

// B=1 Uniform k=3 on ARM64: 5 rows (15 bitplanes = 93.75% lane util!) single flat zero-spill loop!
__attribute__((noinline))
inline void hbcq_eval_b1_k3_lut16_arm64(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                        float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const size_t row_stride = hbcq_row_bytes(3, W.K);
    constexpr size_t g_step = 52;
    const uint8_t * __restrict u_lo    = xq.u_lo;
    const uint8_t * __restrict u_hi    = xq.u_hi;
    const int32_t * __restrict sum_xg  = xq.sum_xg;
    const int32_t * __restrict sum_abs = xq.sum_abs;
    const int32_t * __restrict modes   = xq.mode_g;
    const double sx = static_cast<double>(xq.scale);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t z = vdupq_n_u8(0);

    int r = r_begin;
    const uint8_t * rp0 = W.data + static_cast<size_t>(r) * row_stride;

    for (; r + 4 < r_end; r += 5, rp0 += 5 * row_stride) {
        const uint8_t * rp1 = rp0 + row_stride;
        const uint8_t * rp2 = rp1 + row_stride;
        const uint8_t * rp3 = rp2 + row_stride;
        const uint8_t * rp4 = rp3 + row_stride;
        const uint8_t * gp0 = rp0 + 8, * gp1 = rp1 + 8, * gp2 = rp2 + 8, * gp3 = rp3 + 8, * gp4 = rp4 + 8;

        int64_t acc_mu0 = 0, acc_mu1 = 0, acc_mu2 = 0, acc_mu3 = 0, acc_mu4 = 0;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);

        for (int g = 0; g < n_g; ++g) {
            if (g + 3 < n_g) {
                __builtin_prefetch(gp0 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp1 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp2 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp3 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp4 + 3 * g_step, 0, 0);
            }
            const int64_t sg = sum_xg[g];
            acc_mu0 += static_cast<int64_t>(static_cast<int8_t>(gp0[0])) * sg;
            acc_mu1 += static_cast<int64_t>(static_cast<int8_t>(gp1[0])) * sg;
            acc_mu2 += static_cast<int64_t>(static_cast<int8_t>(gp2[0])) * sg;
            acc_mu3 += static_cast<int64_t>(static_cast<int8_t>(gp3[0])) * sg;
            acc_mu4 += static_cast<int64_t>(static_cast<int8_t>(gp4[0])) * sg;

            uint8x16_t v0  = vld1q_u8(gp0 + 4), v1  = vld1q_u8(gp0 + 20), v2  = vld1q_u8(gp0 + 36);
            uint8x16_t v3  = vld1q_u8(gp1 + 4), v4  = vld1q_u8(gp1 + 20), v5  = vld1q_u8(gp1 + 36);
            uint8x16_t v6  = vld1q_u8(gp2 + 4), v7  = vld1q_u8(gp2 + 20), v8  = vld1q_u8(gp2 + 36);
            uint8x16_t v9  = vld1q_u8(gp3 + 4), v10 = vld1q_u8(gp3 + 20), v11 = vld1q_u8(gp3 + 36);
            uint8x16_t v12 = vld1q_u8(gp4 + 4), v13 = vld1q_u8(gp4 + 20), v14 = vld1q_u8(gp4 + 36);
            uint8x16_t v15 = z;

            hbcq_arm64_transpose_s123(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);

            int16x8_t d01, d23;
            hbcq_arm64_lut16_stage4_dots(
                v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
                u_lo + static_cast<size_t>(g) * 512u,
                u_hi + static_cast<size_t>(g) * 512u,
                modes[g], sum_abs[g], mask_0f, d01, d23);

            uint32_t w0, w1, w2, w3, w4;
            std::memcpy(&w0, gp0 + 1, 4); w0 &= 0xFFFFFFu;
            std::memcpy(&w1, gp1 + 1, 4); w1 &= 0xFFFFFFu;
            std::memcpy(&w2, gp2 + 1, 4); w2 &= 0xFFFFFFu;
            std::memcpy(&w3, gp3 + 1, 4); w3 &= 0xFFFFFFu;
            std::memcpy(&w4, gp4 + 1, 4); w4 &= 0xFFFFFFu;
            const uint64_t aq_lo = uint64_t(w0) | (uint64_t(w1) << 24) | (uint64_t(w2) << 48);
            const uint64_t aq_hi = uint64_t(w2 >> 16) | (uint64_t(w3) << 8) | (uint64_t(w4) << 32);
            const uint8x16_t vaq8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(aq_lo), vcreate_u64(aq_hi)));
            hbcq_arm64_smlal16_u8(vaq8, d01, d23, a0, a1, a2, a3);

            gp0 += g_step; gp1 += g_step; gp2 += g_step; gp3 += g_step; gp4 += g_step;
        }

        const uint8_t * rps[5] = { rp0, rp1, rp2, rp3, rp4 };
        const int64_t mus[5] = { acc_mu0, acc_mu1, acc_mu2, acc_mu3, acc_mu4 };
        int32_t av[16];
        vst1q_s32(av +  0, a0); vst1q_s32(av +  4, a1);
        vst1q_s32(av +  8, a2); vst1q_s32(av + 12, a3);
        for (int ri = 0; ri < 5; ++ri) {
            const double acc = static_cast<double>(f16_to_f32(hbcq_read_u16(rps[ri]))) * static_cast<double>(mus[ri])
                             + static_cast<double>(f16_to_f32(hbcq_read_u16(rps[ri] + 2))) * static_cast<double>(av[ri * 3 + 0])
                             + static_cast<double>(f16_to_f32(hbcq_read_u16(rps[ri] + 4))) * static_cast<double>(av[ri * 3 + 1])
                             + static_cast<double>(f16_to_f32(hbcq_read_u16(rps[ri] + 6))) * static_cast<double>(av[ri * 3 + 2]);
            y[r + ri] = static_cast<float>(acc * sx);
        }
    }
    if (r < r_end) hbcq_eval_b1_mixed_lut16_arm64(W, xq, y, r, r_end);
}

// B=1 Uniform k=2 on ARM64: 8 rows (16 bitplanes) single flat zero-spill loop!
__attribute__((noinline))
inline void hbcq_eval_b1_k2_lut16_arm64(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                        float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const size_t row_stride = hbcq_row_bytes(2, W.K);
    constexpr size_t g_step = 35;
    const uint8_t * __restrict u_lo    = xq.u_lo;
    const uint8_t * __restrict u_hi    = xq.u_hi;
    const int32_t * __restrict sum_xg  = xq.sum_xg;
    const int32_t * __restrict sum_abs = xq.sum_abs;
    const int32_t * __restrict modes   = xq.mode_g;
    const double sx = static_cast<double>(xq.scale);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    int r = r_begin;
    const uint8_t * rp0 = W.data + static_cast<size_t>(r) * row_stride;

    for (; r + 7 < r_end; r += 8, rp0 += 8 * row_stride) {
        const uint8_t * gp0 = rp0 + 6;
        const uint8_t * gp1 = gp0 + row_stride, * gp2 = gp1 + row_stride, * gp3 = gp2 + row_stride;
        const uint8_t * gp4 = gp3 + row_stride, * gp5 = gp4 + row_stride, * gp6 = gp5 + row_stride, * gp7 = gp6 + row_stride;

        int64_t acc_mu[8] = {};
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);

        for (int g = 0; g < n_g; ++g) {
            if (g + 3 < n_g) {
                __builtin_prefetch(gp0 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp1 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp2 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp3 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp4 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp5 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp6 + 3 * g_step, 0, 0);
                __builtin_prefetch(gp7 + 3 * g_step, 0, 0);
            }
            const int64_t sg = sum_xg[g];
            acc_mu[0] += static_cast<int64_t>(static_cast<int8_t>(gp0[0])) * sg;
            acc_mu[1] += static_cast<int64_t>(static_cast<int8_t>(gp1[0])) * sg;
            acc_mu[2] += static_cast<int64_t>(static_cast<int8_t>(gp2[0])) * sg;
            acc_mu[3] += static_cast<int64_t>(static_cast<int8_t>(gp3[0])) * sg;
            acc_mu[4] += static_cast<int64_t>(static_cast<int8_t>(gp4[0])) * sg;
            acc_mu[5] += static_cast<int64_t>(static_cast<int8_t>(gp5[0])) * sg;
            acc_mu[6] += static_cast<int64_t>(static_cast<int8_t>(gp6[0])) * sg;
            acc_mu[7] += static_cast<int64_t>(static_cast<int8_t>(gp7[0])) * sg;

            uint8x16_t v0  = vld1q_u8(gp0 + 3), v1  = vld1q_u8(gp0 + 19);
            uint8x16_t v2  = vld1q_u8(gp1 + 3), v3  = vld1q_u8(gp1 + 19);
            uint8x16_t v4  = vld1q_u8(gp2 + 3), v5  = vld1q_u8(gp2 + 19);
            uint8x16_t v6  = vld1q_u8(gp3 + 3), v7  = vld1q_u8(gp3 + 19);
            uint8x16_t v8  = vld1q_u8(gp4 + 3), v9  = vld1q_u8(gp4 + 19);
            uint8x16_t v10 = vld1q_u8(gp5 + 3), v11 = vld1q_u8(gp5 + 19);
            uint8x16_t v12 = vld1q_u8(gp6 + 3), v13 = vld1q_u8(gp6 + 19);
            uint8x16_t v14 = vld1q_u8(gp7 + 3), v15 = vld1q_u8(gp7 + 19);

            hbcq_arm64_transpose_s123(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);

            int16x8_t d01, d23;
            hbcq_arm64_lut16_stage4_dots(
                v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
                u_lo + static_cast<size_t>(g) * 512u,
                u_hi + static_cast<size_t>(g) * 512u,
                modes[g], sum_abs[g], mask_0f, d01, d23);

            uint16_t h0, h1, h2, h3, h4, h5, h6, h7;
            std::memcpy(&h0, gp0 + 1, 2); std::memcpy(&h1, gp1 + 1, 2);
            std::memcpy(&h2, gp2 + 1, 2); std::memcpy(&h3, gp3 + 1, 2);
            std::memcpy(&h4, gp4 + 1, 2); std::memcpy(&h5, gp5 + 1, 2);
            std::memcpy(&h6, gp6 + 1, 2); std::memcpy(&h7, gp7 + 1, 2);
            const uint64_t aq_lo = uint64_t(h0) | (uint64_t(h1) << 16) | (uint64_t(h2) << 32) | (uint64_t(h3) << 48);
            const uint64_t aq_hi = uint64_t(h4) | (uint64_t(h5) << 16) | (uint64_t(h6) << 32) | (uint64_t(h7) << 48);
            const uint8x16_t vaq8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(aq_lo), vcreate_u64(aq_hi)));
            hbcq_arm64_smlal16_u8(vaq8, d01, d23, a0, a1, a2, a3);

            gp0 += g_step; gp1 += g_step; gp2 += g_step; gp3 += g_step;
            gp4 += g_step; gp5 += g_step; gp6 += g_step; gp7 += g_step;
        }

        int32_t av[16];
        vst1q_s32(av +  0, a0); vst1q_s32(av +  4, a1);
        vst1q_s32(av +  8, a2); vst1q_s32(av + 12, a3);
        for (int ri = 0; ri < 8; ++ri) {
            const uint8_t * rp = rp0 + static_cast<size_t>(ri) * row_stride;
            const double acc = static_cast<double>(f16_to_f32(hbcq_read_u16(rp))) * static_cast<double>(acc_mu[ri])
                             + static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 2))) * static_cast<double>(av[ri * 2 + 0])
                             + static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 4))) * static_cast<double>(av[ri * 2 + 1]);
            y[r + ri] = static_cast<float>(acc * sx);
        }
    }
    if (r < r_end) hbcq_eval_b1_mixed_lut16_arm64(W, xq, y, r, r_end);
}

// B=1 Uniform k=1 on ARM64: 16 rows (16 bitplanes) single flat zero-spill loop!
__attribute__((noinline))
inline void hbcq_eval_b1_k1_lut16_arm64(const HbcqMatrixView & W, const HbcqActQ8View & xq,
                                        float * __restrict y, int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const size_t row_stride = hbcq_row_bytes(1, W.K);
    constexpr size_t g_step = 18;
    const uint8_t * __restrict u_lo    = xq.u_lo;
    const uint8_t * __restrict u_hi    = xq.u_hi;
    const int32_t * __restrict sum_xg  = xq.sum_xg;
    const int32_t * __restrict sum_abs = xq.sum_abs;
    const int32_t * __restrict modes   = xq.mode_g;
    const double sx = static_cast<double>(xq.scale);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    auto ld2 = [](const uint8_t * p) __attribute__((always_inline)) -> uint64_t {
        uint16_t v; std::memcpy(&v, p, 2); return v;
    };

    int r = r_begin;
    const uint8_t * rp0 = W.data + static_cast<size_t>(r) * row_stride;

    for (; r + 15 < r_end; r += 16, rp0 += 16 * row_stride) {
        const uint8_t * gp[16];
        for (int ri = 0; ri < 16; ++ri) gp[ri] = rp0 + static_cast<size_t>(ri) * row_stride + 4;

        int32x4_t m0 = vdupq_n_s32(0), m1 = vdupq_n_s32(0), m2 = vdupq_n_s32(0), m3 = vdupq_n_s32(0);
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);

        for (int g = 0; g < n_g; ++g) {
            if ((g & 1) == 0 && g + 3 < n_g) {
                for (int ri = 0; ri < 16; ++ri) {
                    __builtin_prefetch(gp[ri] + 3 * g_step, 0, 0);
                }
            }
            const uint64_t p03 = ld2(gp[0])  | (ld2(gp[1])  << 16) | (ld2(gp[2])  << 32) | (ld2(gp[3])  << 48);
            const uint64_t p47 = ld2(gp[4])  | (ld2(gp[5])  << 16) | (ld2(gp[6])  << 32) | (ld2(gp[7])  << 48);
            const uint64_t p8b = ld2(gp[8])  | (ld2(gp[9])  << 16) | (ld2(gp[10]) << 32) | (ld2(gp[11]) << 48);
            const uint64_t pcf = ld2(gp[12]) | (ld2(gp[13]) << 16) | (ld2(gp[14]) << 32) | (ld2(gp[15]) << 48);
            const uint8x16_t vp0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(p03), vcreate_u64(p47)));
            const uint8x16_t vp1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(p8b), vcreate_u64(pcf)));
            const int8x16_t  vmu = vreinterpretq_s8_u8(vuzp1q_u8(vp0, vp1));
            const uint8x16_t vaq = vuzp2q_u8(vp0, vp1);

            const int16x8_t vsg = vdupq_n_s16(static_cast<int16_t>(sum_xg[g]));
            const int16x8_t mlo = vmovl_s8(vget_low_s8(vmu));
            const int16x8_t mhi = vmovl_high_s8(vmu);
            m0 = vmlal_s16(m0, vget_low_s16(mlo), vget_low_s16(vsg));
            m1 = vmlal_high_s16(m1, mlo, vsg);
            m2 = vmlal_s16(m2, vget_low_s16(mhi), vget_low_s16(vsg));
            m3 = vmlal_high_s16(m3, mhi, vsg);

            uint8x16_t v0  = vld1q_u8(gp[0]  + 2), v1  = vld1q_u8(gp[1]  + 2);
            uint8x16_t v2  = vld1q_u8(gp[2]  + 2), v3  = vld1q_u8(gp[3]  + 2);
            uint8x16_t v4  = vld1q_u8(gp[4]  + 2), v5  = vld1q_u8(gp[5]  + 2);
            uint8x16_t v6  = vld1q_u8(gp[6]  + 2), v7  = vld1q_u8(gp[7]  + 2);
            uint8x16_t v8  = vld1q_u8(gp[8]  + 2), v9  = vld1q_u8(gp[9]  + 2);
            uint8x16_t v10 = vld1q_u8(gp[10] + 2), v11 = vld1q_u8(gp[11] + 2);
            uint8x16_t v12 = vld1q_u8(gp[12] + 2), v13 = vld1q_u8(gp[13] + 2);
            uint8x16_t v14 = vld1q_u8(gp[14] + 2), v15 = vld1q_u8(gp[15] + 2);
            for (int ri = 0; ri < 16; ++ri) gp[ri] += g_step;

            hbcq_arm64_transpose_s123(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
            int16x8_t d01, d23;
            hbcq_arm64_lut16_stage4_dots(
                v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
                u_lo + static_cast<size_t>(g) * 512u,
                u_hi + static_cast<size_t>(g) * 512u,
                modes[g], sum_abs[g], mask_0f, d01, d23);
            hbcq_arm64_smlal16_u8(vaq, d01, d23, a0, a1, a2, a3);
        }

        int32_t muv[16], av[16];
        vst1q_s32(muv +  0, m0); vst1q_s32(muv +  4, m1);
        vst1q_s32(muv +  8, m2); vst1q_s32(muv + 12, m3);
        vst1q_s32(av  +  0, a0); vst1q_s32(av  +  4, a1);
        vst1q_s32(av  +  8, a2); vst1q_s32(av  + 12, a3);
        for (int ri = 0; ri < 16; ++ri) {
            const uint8_t * rp = rp0 + static_cast<size_t>(ri) * row_stride;
            const double acc = static_cast<double>(f16_to_f32(hbcq_read_u16(rp))) * static_cast<double>(muv[ri])
                             + static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 2))) * static_cast<double>(av[ri]);
            y[r + ri] = static_cast<float>(acc * sx);
        }
    }
    if (r < r_end) hbcq_eval_b1_mixed_lut16_arm64(W, xq, y, r, r_end);
}

inline void hbcq_eval_b1_arm64(const HbcqMatrixView & W, const HbcqActQ8View & xq_in,
                               float * __restrict y, int r_begin, int r_end) {
    if (__builtin_expect(W.K > 65536, 0)) {
        hbcq_eval_b1_largek_arm64(W, xq_in, y, r_begin, r_end);
        return;
    }
    static thread_local HbcqArm64TempLut tl_lut;
    const HbcqActQ8View xq = (xq_in.u_lo != nullptr && xq_in.u_hi != nullptr &&
                              xq_in.sum_abs != nullptr && xq_in.mode_g != nullptr)
                             ? xq_in : tl_lut.ensure_view(xq_in);
    if (!W.is_mixed()) {
        switch (W.uniform_k()) {
            case 4: hbcq_eval_b1_k4_lut16_arm64(W, xq, y, r_begin, r_end); return;
            case 3: hbcq_eval_b1_k3_lut16_arm64(W, xq, y, r_begin, r_end); return;
            case 2: hbcq_eval_b1_k2_lut16_arm64(W, xq, y, r_begin, r_end); return;
            case 1: hbcq_eval_b1_k1_lut16_arm64(W, xq, y, r_begin, r_end); return;
            default: break;
        }
    }
    hbcq_eval_b1_mixed_lut16_arm64(W, xq, y, r_begin, r_end);
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
// ARMv8.6-A I8MM (SMMLA) Zero-Stall Batched Kernels (B=2..8):
//   - Eliminates vst1q_s32(dv, ...) stack store-to-load stalls via register int32x4_t vmlaq_s32!
//   - Packs full 4-bitplane SMMLA blocks across rows (100% lane utilization on k=4/3/2/1 & mixed!)
__attribute__((always_inline))
inline int32x4_t hbcq_arm64_load_aq4_s32(const uint8_t * p) {
    uint32_t u = 0;
    std::memcpy(&u, p, 4);
    const uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u)));
    return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16)));
}

template <int NP>
__attribute__((always_inline))
inline void hbcq_i8mm_block4_arm64(uint8x16_t b0, uint8x16_t b1, uint8x16_t b2, uint8x16_t b3,
                                   int32x4_t vaq,
                                   const int8_t * const * __restrict xp,
                                   size_t xoff,
                                   const int32_t * __restrict sg,
                                   int bs,
                                   uint8x16_t i0, uint8x16_t i1, uint8x16_t i2, uint8x16_t i3,
                                   uint8x16_t bmask,
                                   int32x4_t acc_a[2 * NP]) {
    uint8x16_t z0_01 = vzip1q_u8(b0, b1);
    uint8x16_t z1_01 = vzip2q_u8(b0, b1);
    uint8x16_t z0_23 = vzip1q_u8(b2, b3);
    uint8x16_t z1_23 = vzip2q_u8(b2, b3);
    int32x4_t c01[NP];
    int32x4_t c23[NP];
    for (int tp = 0; tp < NP; ++tp) {
        c01[tp] = vdupq_n_s32(0);
        c23[tp] = vdupq_n_s32(0);
    }
    auto step4 = [&](uint8x16_t za, uint8x16_t zb, uint8x16_t idx, size_t mo) __attribute__((always_inline)) {
        const int8x16_t w01 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(za, idx), bmask));
        const int8x16_t w23 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(zb, idx), bmask));
        for (int tp = 0; tp < NP; ++tp) {
            const int8x16_t xv = vld1q_s8(xp[tp] + mo);
            c01[tp] = vmmlaq_s32(c01[tp], w01, xv);
            c23[tp] = vmmlaq_s32(c23[tp], w23, xv);
        }
    };
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (int q = 0; q < 4; ++q) {
        const size_t qo = xoff + static_cast<size_t>(q) * 64u;
        step4(z0_01, z0_23, i0, qo +  0);
        step4(z0_01, z0_23, i1, qo + 16);
        step4(z0_01, z0_23, i2, qo + 32);
        step4(z0_01, z0_23, i3, qo + 48);
        z0_01 = vextq_u8(z0_01, z1_01, 8); z1_01 = vextq_u8(z1_01, z1_01, 8);
        z0_23 = vextq_u8(z0_23, z1_23, 8); z1_23 = vextq_u8(z1_23, z1_23, 8);
    }
    for (int tp = 0; tp < NP; ++tp) {
        const int b_lo = 2 * tp;
        const int b_hi = b_lo + 1;
        const int32x4_t n_lo = vuzp1q_s32(c01[tp], c23[tp]);
        const int32x4_t d_lo = vnegq_s32(vaddq_s32(vaddq_s32(n_lo, n_lo), vdupq_n_s32(sg[b_lo])));
        acc_a[b_lo] = vmlaq_s32(acc_a[b_lo], d_lo, vaq);
        if (b_hi < bs) {
            const int32x4_t n_hi = vuzp2q_s32(c01[tp], c23[tp]);
            const int32x4_t d_hi = vnegq_s32(vaddq_s32(vaddq_s32(n_hi, n_hi), vdupq_n_s32(sg[b_hi])));
            acc_a[b_hi] = vmlaq_s32(acc_a[b_hi], d_hi, vaq);
        }
    }
}

// Specialized Uniform k=4 Zero-Stall I8MM (zero bp_ptr / row_k overhead!)
template <int NP>
__attribute__((noinline))
inline void hbcq_eval_i8mm_k4_np_arm64(const HbcqMatrixView & W,
                                       const HbcqActQ8View * __restrict xqs,
                                       const int8_t * const * __restrict xp,
                                       int bs,
                                       float * const * __restrict ys,
                                       int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const size_t row_stride = hbcq_row_bytes(4, W.K);
    constexpr size_t g_step = 69;
    const uint8x16_t bmask = vld1q_u8(kArmHbcqBitMask);
    const uint8x16_t i0 = vld1q_u8(kArmHbcqIdx[0]), i1 = vld1q_u8(kArmHbcqIdx[1]);
    const uint8x16_t i2 = vld1q_u8(kArmHbcqIdx[2]), i3 = vld1q_u8(kArmHbcqIdx[3]);

    const int32_t * sum_base[8];
    double sx[8];
    for (int bi = 0; bi < bs; ++bi) {
        sum_base[bi] = xqs[bi].sum_xg;
        sx[bi]       = static_cast<double>(xqs[bi].scale);
    }

    const uint8_t * rp = W.data + static_cast<size_t>(r_begin) * row_stride;
    for (int r = r_begin; r < r_end; ++r, rp += row_stride) {
        const uint8_t * gp = rp + 10;
        int64_t acc_mu[2 * NP]{};
        int64_t acc_a64[2 * NP][4]{};

        for (int g0 = 0; g0 < n_g; g0 += 512) {
            const int g1 = std::min(n_g, g0 + 512);
            int32x4_t acc_a[2 * NP];
            for (int bi = 0; bi < 2 * NP; ++bi) acc_a[bi] = vdupq_n_s32(0);

            for (int g = g0; g < g1; ++g, gp += g_step) {
                int32_t sg[2 * NP]{};
                const int64_t mu_q = static_cast<int64_t>(static_cast<int8_t>(gp[0]));
                for (int bi = 0; bi < bs; ++bi) {
                    sg[bi] = sum_base[bi][g];
                    acc_mu[bi] += mu_q * static_cast<int64_t>(sg[bi]);
                }
                hbcq_i8mm_block4_arm64<NP>(
                    vld1q_u8(gp + 5), vld1q_u8(gp + 21), vld1q_u8(gp + 37), vld1q_u8(gp + 53),
                    hbcq_arm64_load_aq4_s32(gp + 1), xp, static_cast<size_t>(g) * 256u,
                    sg, bs, i0, i1, i2, i3, bmask, acc_a);
            }
            for (int bi = 0; bi < bs; ++bi) {
                int32_t av[4];
                vst1q_s32(av, acc_a[bi]);
                for (int p = 0; p < 4; ++p) acc_a64[bi][p] += static_cast<int64_t>(av[p]);
            }
        }

        const double s_mu = static_cast<double>(f16_to_f32(hbcq_read_u16(rp)));
        const double s_a[4] = {
            static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 2))),
            static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 4))),
            static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 6))),
            static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 8)))
        };
        for (int bi = 0; bi < bs; ++bi) {
            const double acc = s_mu * static_cast<double>(acc_mu[bi])
                             + s_a[0] * static_cast<double>(acc_a64[bi][0])
                             + s_a[1] * static_cast<double>(acc_a64[bi][1])
                             + s_a[2] * static_cast<double>(acc_a64[bi][2])
                             + s_a[3] * static_cast<double>(acc_a64[bi][3]);
            ys[bi][r] = static_cast<float>(acc * sx[bi]);
        }
    }
}

// Generic & Uniform k=1/2/3/Mixed Zero-Stall I8MM:
// Packs greedily up to 16 bitplanes (4 full 4-bp SMMLA blocks -> 100% lane utilization even for k=3 & mixed!)
template <int NP>
__attribute__((noinline))
inline void hbcq_eval_i8mm_packed_np_arm64(const HbcqMatrixView & W,
                                           const HbcqActQ8View * __restrict xqs,
                                           const int8_t * const * __restrict xp,
                                           int bs,
                                           float * const * __restrict ys,
                                           int r_begin, int r_end) {
    alignas(16) static constexpr uint8_t kZero16[16] = {};
    const int n_g = W.K / 128;
    const uint8x16_t bmask = vld1q_u8(kArmHbcqBitMask);
    const uint8x16_t i0 = vld1q_u8(kArmHbcqIdx[0]), i1 = vld1q_u8(kArmHbcqIdx[1]);
    const uint8x16_t i2 = vld1q_u8(kArmHbcqIdx[2]), i3 = vld1q_u8(kArmHbcqIdx[3]);

    const int32_t * sum_base[8];
    double sx[8];
    for (int bi = 0; bi < bs; ++bi) {
        sum_base[bi] = xqs[bi].sum_xg;
        sx[bi]       = static_cast<double>(xqs[bi].scale);
    }

    // Target 4 bp when uniform k=2 or k=1 (1 block, minimal stack), 12 bp for k=3 (4 rows = 3 full blocks!),
    // up to 16 bp for mixed (hbcq1p5 / hbcq2p5)!
    const int max_bp = (!W.is_mixed() && (W.uniform_k() == 1 || W.uniform_k() == 2)) ? 4
                       : ((!W.is_mixed() && W.uniform_k() == 3) ? 12 : 16);

    int r = r_begin;
    while (r < r_end) {
        int nr = 0, nbp = 0;
        int row_k[16], row_bp0[16];
        const uint8_t * rps[16];
        const uint8_t * mu_p[16];
        size_t mu_step[16];
        const uint8_t * bp[16];
        const uint8_t * aqp[16];
        size_t bp_step[16];

        while (r + nr < r_end && nr < 16) {
            const int kr = W.row_k(r + nr);
            if (nr > 0 && nbp + kr > max_bp) break;
            const uint8_t * rp = W.row_ptr(r + nr);
            const uint8_t * gp = rp + 2 * (1 + kr);
            const size_t step  = static_cast<size_t>(1 + 17 * kr);
            rps[nr] = rp; row_k[nr] = kr; row_bp0[nr] = nbp;
            mu_p[nr] = gp; mu_step[nr] = step;
            for (int p = 0; p < kr; ++p) {
                aqp[nbp]     = gp + 1 + p;
                bp[nbp]      = gp + 1 + kr + p * 16;
                bp_step[nbp] = step;
                ++nbp;
            }
            ++nr;
        }
        const int n_blk = (nbp + 3) / 4;
        const int pad_bp = n_blk * 4;
        for (int s = nbp; s < pad_bp; ++s) {
            aqp[s]     = kZero16;
            bp[s]      = kZero16;
            bp_step[s] = 0;
        }

        int64_t acc_mu[2 * NP][16]{};
        int64_t acc_a64[2 * NP][16]{};

        for (int g0 = 0; g0 < n_g; g0 += 512) {
            const int g1 = std::min(n_g, g0 + 512);
            int32x4_t acc_a[4][2 * NP];
            for (int bk = 0; bk < n_blk; ++bk)
                for (int bi = 0; bi < 2 * NP; ++bi) acc_a[bk][bi] = vdupq_n_s32(0);

            for (int g = g0; g < g1; ++g) {
                int32_t sg[2 * NP]{};
                for (int bi = 0; bi < bs; ++bi) sg[bi] = sum_base[bi][g];
                for (int ri = 0; ri < nr; ++ri) {
                    const int64_t mu_q = static_cast<int64_t>(static_cast<int8_t>(*mu_p[ri]));
                    mu_p[ri] += mu_step[ri];
                    for (int bi = 0; bi < bs; ++bi) acc_mu[bi][ri] += mu_q * static_cast<int64_t>(sg[bi]);
                }
                const size_t xoff = static_cast<size_t>(g) * 256u;
                for (int bk = 0; bk < n_blk; ++bk) {
                    const int s = bk * 4;
                    const uint32_t aqw = uint32_t(*aqp[s + 0])
                                       | (uint32_t(*aqp[s + 1]) << 8)
                                       | (uint32_t(*aqp[s + 2]) << 16)
                                       | (uint32_t(*aqp[s + 3]) << 24);
                    const uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(aqw)));
                    const int32x4_t vaq  = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16)));
                    hbcq_i8mm_block4_arm64<NP>(
                        vld1q_u8(bp[s + 0]), vld1q_u8(bp[s + 1]),
                        vld1q_u8(bp[s + 2]), vld1q_u8(bp[s + 3]),
                        vaq, xp, xoff, sg, bs, i0, i1, i2, i3, bmask, acc_a[bk]);
                    bp[s + 0] += bp_step[s + 0]; aqp[s + 0] += bp_step[s + 0];
                    bp[s + 1] += bp_step[s + 1]; aqp[s + 1] += bp_step[s + 1];
                    bp[s + 2] += bp_step[s + 2]; aqp[s + 2] += bp_step[s + 2];
                    bp[s + 3] += bp_step[s + 3]; aqp[s + 3] += bp_step[s + 3];
                }
            }
            for (int bk = 0; bk < n_blk; ++bk) {
                for (int bi = 0; bi < bs; ++bi) {
                    int32_t av[4];
                    vst1q_s32(av, acc_a[bk][bi]);
                    for (int p = 0; p < 4; ++p) acc_a64[bi][bk * 4 + p] += static_cast<int64_t>(av[p]);
                }
            }
        }

        for (int bi = 0; bi < bs; ++bi) {
            float * y_out = ys[bi];
            for (int ri = 0; ri < nr; ++ri) {
                const uint8_t * rp = rps[ri];
                double acc = static_cast<double>(f16_to_f32(hbcq_read_u16(rp))) * static_cast<double>(acc_mu[bi][ri]);
                const int s0 = row_bp0[ri];
                const int kr = row_k[ri];
                for (int p = 0; p < kr; ++p) {
                    acc += static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 2 + 2 * p)))
                         * static_cast<double>(acc_a64[bi][s0 + p]);
                }
                y_out[r + ri] = static_cast<float>(acc * sx[bi]);
            }
        }
        r += nr;
    }
}

template <int NP>
inline void hbcq_eval_i8mm_np_arm64(const HbcqMatrixView & W,
                                    const HbcqActQ8View * __restrict xqs,
                                    const int8_t * const * __restrict xp,
                                    int bs,
                                    float * const * __restrict ys,
                                    int r_begin, int r_end) {
    if (!W.is_mixed() && W.uniform_k() == 4) {
        hbcq_eval_i8mm_k4_np_arm64<NP>(W, xqs, xp, bs, ys, r_begin, r_end);
        return;
    }
    hbcq_eval_i8mm_packed_np_arm64<NP>(W, xqs, xp, bs, ys, r_begin, r_end);
}
#endif // __ARM_FEATURE_MATMUL_INT8

#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
// Chunk-major contiguous packed batch context for ARM64 SDOT (e.g. Raspberry Pi 5 Cortex-A76):
// Eliminates 8-way L1D cache set aliasing and frees 7 GPRs!
struct HbcqArmSdotPackedBatch {
    int n_tiles = 0;
    std::vector<int>     tile_b0;
    std::vector<int>     tile_bs;
    std::vector<size_t>  tile_q_off;
    std::vector<size_t>  tile_sg_off;
    std::vector<int8_t>  q_buf;  // [n_g][8 chunks][bs][16B]
    std::vector<int32_t> sg_buf; // [n_g][bs]

    void build(const HbcqActQ8View * __restrict xqs, int B, int K) {
        const int n_g = K / 128;
        n_tiles = 0;
        tile_b0.clear(); tile_bs.clear(); tile_q_off.clear(); tile_sg_off.clear();
        size_t q_tot = 0, sg_tot = 0;
        int b0 = 0;
        while (b0 < B) {
            const int bs = std::min(8, B - b0);
            tile_b0.push_back(b0);
            tile_bs.push_back(bs);
            tile_q_off.push_back(q_tot);
            tile_sg_off.push_back(sg_tot);
            if (bs >= 2) {
                q_tot  += static_cast<size_t>(bs) * static_cast<size_t>(K);
                sg_tot += static_cast<size_t>(bs) * static_cast<size_t>(n_g);
            }
            b0 += bs;
            ++n_tiles;
        }
        if (q_buf.size() < q_tot)   q_buf.resize(q_tot);
        if (sg_buf.size() < sg_tot) sg_buf.resize(sg_tot);

        for (int t = 0; t < n_tiles; ++t) {
            const int bs = tile_bs[static_cast<size_t>(t)];
            if (bs < 2) continue;
            const int tb0 = tile_b0[static_cast<size_t>(t)];
            int8_t  * dst_q  = q_buf.data()  + tile_q_off[static_cast<size_t>(t)];
            int32_t * dst_sg = sg_buf.data() + tile_sg_off[static_cast<size_t>(t)];
            for (int g = 0; g < n_g; ++g) {
                const size_t goff = static_cast<size_t>(g) * 128u;
                int32_t * sg_g = dst_sg + static_cast<size_t>(g) * static_cast<size_t>(bs);
                for (int bi = 0; bi < bs; ++bi) sg_g[bi] = xqs[tb0 + bi].sum_xg[g];
                for (int c = 0; c < 8; ++c) {
                    int8_t * d = dst_q + static_cast<size_t>(g * 8 + c) * static_cast<size_t>(bs) * 16u;
                    const size_t xoff = goff + static_cast<size_t>(c) * 16u;
                    for (int bi = 0; bi < bs; ++bi) {
                        vst1q_s8(d + static_cast<size_t>(bi) * 16u, vld1q_s8(xqs[tb0 + bi].q + xoff));
                    }
                }
            }
        }
    }
};

// Zero-stall Packed-X SDOT Batched Kernel (BT=2..8) with 4-way vpaddq_s32 + vmlaq_s32!
template <int BT>
__attribute__((noinline))
inline void hbcq_eval_bt_packed_sdot_arm64(const HbcqMatrixView & W,
                                           const int8_t * __restrict xp_base,
                                           const int32_t * __restrict sg_base,
                                           const HbcqActQ8View * __restrict xqs,
                                           float * const * __restrict ys,
                                           int r_begin, int r_end) {
    const int n_g = W.K / 128;
    const uint8x16_t bmask = vld1q_u8(kArmHbcqBitMask);
    const uint8x16_t idxs[4] = {
        vld1q_u8(kArmHbcqIdx[0]), vld1q_u8(kArmHbcqIdx[1]),
        vld1q_u8(kArmHbcqIdx[2]), vld1q_u8(kArmHbcqIdx[3])
    };
    double sx[BT];
    for (int bi = 0; bi < BT; ++bi) sx[bi] = static_cast<double>(xqs[bi].scale);

    const bool uniform = !W.is_mixed();
    const int uk = uniform ? W.uniform_k() : 0;
    const size_t u_row_stride = uniform ? hbcq_row_bytes(uk, W.K) : 0;
    constexpr size_t g_xp_stride = static_cast<size_t>(8 * BT * 16);

    for (int r = r_begin; r < r_end; ++r) {
        const int kr = uniform ? uk : W.row_k(r);
        const uint8_t * rp = uniform ? (W.data + static_cast<size_t>(r) * u_row_stride) : W.row_ptr(r);
        const uint8_t * gp = rp + 2 * (1 + kr);
        const size_t g_step = static_cast<size_t>(1 + 17 * kr);

        int64_t acc_mu[BT]{};
        int64_t acc_a64[4][BT]{};

        for (int g0 = 0; g0 < n_g; g0 += 512) {
            const int g1 = std::min(n_g, g0 + 512);
            int32x4_t acc_lo[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
            int32x4_t acc_hi[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };

            for (int g = g0; g < g1; ++g, gp += g_step) {
                __builtin_prefetch(gp + 3 * g_step, 0, 0);
                const int32_t * sg = sg_base + static_cast<size_t>(g) * static_cast<size_t>(BT);
                const int64_t mu_q = static_cast<int64_t>(static_cast<int8_t>(gp[0]));
                for (int bi = 0; bi < BT; ++bi) acc_mu[bi] += mu_q * static_cast<int64_t>(sg[bi]);

                int32x4_t vsg0 = vdupq_n_s32(0), vsg1 = vdupq_n_s32(0);
                if constexpr (BT >= 4) vsg0 = vld1q_s32(sg);
                if constexpr (BT == 8) vsg1 = vld1q_s32(sg + 4);

                const uint8_t * bits = gp + 1 + kr;
                const int8_t * xp_g = xp_base + static_cast<size_t>(g) * g_xp_stride;

                for (int p = 0; p < kr; ++p) {
                    uint8x16_t bv = vld1q_u8(bits + p * 16);
                    int32x4_t acc[BT];
                    for (int bi = 0; bi < BT; ++bi) acc[bi] = vdupq_n_s32(0);
                    for (int h = 0; h < 2; ++h) {
                        for (int c = 0; c < 4; ++c) {
                            const int8x16_t m = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(bv, idxs[c]), bmask));
                            const int8_t * xc = xp_g + static_cast<size_t>((h * 4 + c) * BT * 16);
                            for (int bi = 0; bi < BT; ++bi) {
                                acc[bi] = vdotq_s32(acc[bi], m, vld1q_s8(xc + static_cast<size_t>(bi) * 16u));
                            }
                        }
                        bv = vextq_u8(bv, bv, 8);
                    }
                    const int32_t aq_i32 = static_cast<int32_t>(gp[1 + p]);
                    const int32x4_t vaq = vdupq_n_s32(aq_i32);
                    if constexpr (BT >= 4) {
                        const int32x4_t s4 = vpaddq_s32(vpaddq_s32(acc[0], acc[1]), vpaddq_s32(acc[2], acc[3]));
                        const int32x4_t d03 = vnegq_s32(vaddq_s32(vaddq_s32(s4, s4), vsg0));
                        acc_lo[p] = vmlaq_s32(acc_lo[p], vaq, d03);
                    } else {
                        for (int bi = 0; bi < BT; ++bi) {
                            const int32_t d = -(2 * vaddvq_s32(acc[bi]) + sg[bi]);
                            acc_a64[p][bi] += static_cast<int64_t>(aq_i32) * static_cast<int64_t>(d);
                        }
                    }
                    if constexpr (BT == 8) {
                        const int32x4_t s4 = vpaddq_s32(vpaddq_s32(acc[4], acc[5]), vpaddq_s32(acc[6], acc[7]));
                        const int32x4_t d47 = vnegq_s32(vaddq_s32(vaddq_s32(s4, s4), vsg1));
                        acc_hi[p] = vmlaq_s32(acc_hi[p], vaq, d47);
                    } else if constexpr (BT > 4) {
                        for (int bi = 4; bi < BT; ++bi) {
                            const int32_t d = -(2 * vaddvq_s32(acc[bi]) + sg[bi]);
                            acc_a64[p][bi] += static_cast<int64_t>(aq_i32) * static_cast<int64_t>(d);
                        }
                    }
                }
            }
            if constexpr (BT >= 4) {
                for (int p = 0; p < kr; ++p) {
                    int32_t av[4];
                    vst1q_s32(av, acc_lo[p]);
                    for (int bi = 0; bi < 4; ++bi) acc_a64[p][bi] += static_cast<int64_t>(av[bi]);
                }
            }
            if constexpr (BT == 8) {
                for (int p = 0; p < kr; ++p) {
                    int32_t av[4];
                    vst1q_s32(av, acc_hi[p]);
                    for (int bi = 0; bi < 4; ++bi) acc_a64[p][4 + bi] += static_cast<int64_t>(av[bi]);
                }
            }
        }

        const double s_mu = static_cast<double>(f16_to_f32(hbcq_read_u16(rp)));
        double s_a[4]{};
        for (int p = 0; p < kr; ++p) s_a[p] = static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 2 + 2 * p)));
        for (int bi = 0; bi < BT; ++bi) {
            double acc = s_mu * static_cast<double>(acc_mu[bi]);
            for (int p = 0; p < kr; ++p) acc += s_a[p] * static_cast<double>(acc_a64[p][bi]);
            ys[bi][r] = static_cast<float>(acc * sx[bi]);
        }
    }
}
#endif // __ARM_FEATURE_DOTPROD && !__ARM_FEATURE_MATMUL_INT8

#if !defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
// Portable ARMv8.0-A NEON Batched Kernel (no dotprod, no i8mm):
// Amortizes 16x16 transpose across B tokens using Stage-4 U(b) Nibble-LUT!
inline void hbcq_eval_bt_lut16_portable_arm64(const HbcqMatrixView & W,
                                              const HbcqActQ8View * __restrict xqs_in,
                                              int B,
                                              float * const * __restrict ys,
                                              int r_begin, int r_end) {
    static thread_local std::vector<HbcqArm64TempLut> tl_luts;
    if (tl_luts.size() < static_cast<size_t>(B)) tl_luts.resize(static_cast<size_t>(B));
    std::vector<HbcqActQ8View> xqs(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        xqs[static_cast<size_t>(b)] = (xqs_in[b].u_lo != nullptr && xqs_in[b].u_hi != nullptr &&
                                       xqs_in[b].sum_abs != nullptr && xqs_in[b].mode_g != nullptr)
                                      ? xqs_in[b] : tl_luts[static_cast<size_t>(b)].ensure_view(xqs_in[b]);
    }
    alignas(16) static constexpr uint8_t kZero16[16] = {};
    const int n_g = W.K / 128;
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int bs = std::min(8, B - b0);
        if (bs == 1) {
            hbcq_eval_b1_arm64(W, xqs[static_cast<size_t>(b0)], ys[b0], r_begin, r_end);
            continue;
        }
        int r = r_begin;
        while (r < r_end) {
            int nr = 0, nbp = 0;
            int row_k[16], row_bp0[16];
            const uint8_t * rps[16];
            const uint8_t * mu_p[16];
            size_t mu_step[16];
            const uint8_t * bp[16];
            const uint8_t * aqp[16];
            size_t bp_step[16];
            while (r + nr < r_end && nr < 16) {
                const int kr = W.row_k(r + nr);
                if (nr > 0 && nbp + kr > 16) break;
                const uint8_t * rp = W.row_ptr(r + nr);
                const uint8_t * gp = rp + 2 * (1 + kr);
                const size_t step  = static_cast<size_t>(1 + 17 * kr);
                rps[nr] = rp; row_k[nr] = kr; row_bp0[nr] = nbp;
                mu_p[nr] = gp; mu_step[nr] = step;
                for (int p = 0; p < kr; ++p) {
                    aqp[nbp] = gp + 1 + p;
                    bp[nbp]  = gp + 1 + kr + p * 16;
                    bp_step[nbp] = step;
                    ++nbp;
                }
                ++nr;
            }
            for (int s = nbp; s < 16; ++s) { aqp[s] = kZero16; bp[s] = kZero16; bp_step[s] = 0; }

            int64_t acc_mu[8][16]{};
            int64_t acc_a64[8][16]{};

            for (int g0 = 0; g0 < n_g; g0 += 512) {
                const int g1 = std::min(n_g, g0 + 512);
                int32x4_t acc_a[8][4];
                for (int bi = 0; bi < bs; ++bi)
                    for (int q = 0; q < 4; ++q) acc_a[bi][q] = vdupq_n_s32(0);

                for (int g = g0; g < g1; ++g) {
                    for (int ri = 0; ri < nr; ++ri) {
                        const int64_t mu_q = static_cast<int64_t>(static_cast<int8_t>(*mu_p[ri]));
                        mu_p[ri] += mu_step[ri];
                        for (int bi = 0; bi < bs; ++bi) {
                            acc_mu[bi][ri] += mu_q * static_cast<int64_t>(xqs[static_cast<size_t>(b0 + bi)].sum_xg[g]);
                        }
                    }
                    uint8x16_t v0  = vld1q_u8(bp[0]),  v1  = vld1q_u8(bp[1]);
                    uint8x16_t v2  = vld1q_u8(bp[2]),  v3  = vld1q_u8(bp[3]);
                    uint8x16_t v4  = vld1q_u8(bp[4]),  v5  = vld1q_u8(bp[5]);
                    uint8x16_t v6  = vld1q_u8(bp[6]),  v7  = vld1q_u8(bp[7]);
                    uint8x16_t v8  = vld1q_u8(bp[8]),  v9  = vld1q_u8(bp[9]);
                    uint8x16_t v10 = vld1q_u8(bp[10]), v11 = vld1q_u8(bp[11]);
                    uint8x16_t v12 = vld1q_u8(bp[12]), v13 = vld1q_u8(bp[13]);
                    uint8x16_t v14 = vld1q_u8(bp[14]), v15 = vld1q_u8(bp[15]);
                    const uint64_t aq_lo =
                        uint64_t(*aqp[0])        | (uint64_t(*aqp[1]) <<  8) |
                        (uint64_t(*aqp[2]) << 16) | (uint64_t(*aqp[3]) << 24) |
                        (uint64_t(*aqp[4]) << 32) | (uint64_t(*aqp[5]) << 40) |
                        (uint64_t(*aqp[6]) << 48) | (uint64_t(*aqp[7]) << 56);
                    const uint64_t aq_hi =
                        uint64_t(*aqp[8])        | (uint64_t(*aqp[9])  <<  8) |
                        (uint64_t(*aqp[10]) << 16) | (uint64_t(*aqp[11]) << 24) |
                        (uint64_t(*aqp[12]) << 32) | (uint64_t(*aqp[13]) << 40) |
                        (uint64_t(*aqp[14]) << 48) | (uint64_t(*aqp[15]) << 56);
                    for (int s = 0; s < 16; ++s) { bp[s] += bp_step[s]; aqp[s] += bp_step[s]; }
                    hbcq_arm64_transpose_s123(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
                    const uint8x16_t vaq8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(aq_lo), vcreate_u64(aq_hi)));
                    for (int bi = 0; bi < bs; ++bi) {
                        const HbcqActQ8View & xv = xqs[static_cast<size_t>(b0 + bi)];
                        int16x8_t d01, d23;
                        hbcq_arm64_lut16_stage4_dots(
                            v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
                            xv.u_lo + static_cast<size_t>(g) * 512u,
                            xv.u_hi + static_cast<size_t>(g) * 512u,
                            xv.mode_g[g], xv.sum_abs[g], mask_0f, d01, d23);
                        hbcq_arm64_smlal16_u8(vaq8, d01, d23, acc_a[bi][0], acc_a[bi][1], acc_a[bi][2], acc_a[bi][3]);
                    }
                }
                for (int bi = 0; bi < bs; ++bi) {
                    hbcq_arm64_flush16_i32_to_i64(acc_a[bi][0], acc_a[bi][1], acc_a[bi][2], acc_a[bi][3], acc_a64[bi]);
                }
            }

            for (int bi = 0; bi < bs; ++bi) {
                const double sx = static_cast<double>(xqs[static_cast<size_t>(b0 + bi)].scale);
                float * y_out = ys[b0 + bi];
                for (int ri = 0; ri < nr; ++ri) {
                    const uint8_t * rp = rps[ri];
                    double acc = static_cast<double>(f16_to_f32(hbcq_read_u16(rp))) * static_cast<double>(acc_mu[bi][ri]);
                    const int s0 = row_bp0[ri];
                    const int kr = row_k[ri];
                    for (int p = 0; p < kr; ++p) {
                        acc += static_cast<double>(f16_to_f32(hbcq_read_u16(rp + 2 + 2 * p)))
                             * static_cast<double>(acc_a64[bi][s0 + p]);
                    }
                    y_out[r + ri] = static_cast<float>(acc * sx);
                }
            }
            r += nr;
        }
    }
}
#endif // !__ARM_FEATURE_DOTPROD && !__ARM_FEATURE_MATMUL_INT8

inline void hbcq_eval_rows_chunk_q8_arm64(const HbcqMatrixView & W,
                                          const HbcqActQ8View * __restrict xqs,
                                          int B,
                                          float * const * __restrict ys,
                                          int r_begin, int r_end,
                                          const void * packed_aux = nullptr) {
    if (B == 1) {
        hbcq_eval_b1_arm64(W, xqs[0], ys[0], r_begin, r_end);
        return;
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int8_t * const * i8mm_pairs = static_cast<const int8_t * const *>(packed_aux);
    static thread_local std::vector<int8_t> tl_xp_buf;
    const int n_pairs_total = (B + 1) / 2;
    const size_t pair_bytes = static_cast<size_t>(W.K) * 2u;
    const int8_t * local_pair_ptrs_stack[32];
    std::vector<const int8_t *> local_pair_ptrs_heap;
    const int8_t * const * pair_ptrs = i8mm_pairs;
    if (pair_ptrs == nullptr) {
        const size_t need = static_cast<size_t>(n_pairs_total) * pair_bytes;
        if (tl_xp_buf.size() < need) tl_xp_buf.resize(need);
        const int8_t ** dst_ptrs = local_pair_ptrs_stack;
        if (n_pairs_total > 32) {
            local_pair_ptrs_heap.resize(static_cast<size_t>(n_pairs_total));
            dst_ptrs = local_pair_ptrs_heap.data();
        }
        for (int tp = 0; tp < n_pairs_total; ++tp) {
            const int b0 = 2 * tp;
            const int b1 = (b0 + 1 < B) ? (b0 + 1) : b0;
            int8_t * dst = tl_xp_buf.data() + static_cast<size_t>(tp) * pair_bytes;
            hbcq_pack_xpair_i8mm(xqs[b0].q, xqs[b1].q, dst, W.K);
            dst_ptrs[tp] = dst;
        }
        pair_ptrs = dst_ptrs;
    }

    const int row_blk = (B > 8) ? 8 : (r_end - r_begin);
    for (int rb = r_begin; rb < r_end; rb += row_blk) {
        const int re = std::min(r_end, rb + row_blk);
        for (int b0 = 0; b0 < B; b0 += 8) {
            const int bs = std::min(8, B - b0);
            if (bs == 1) {
                hbcq_eval_b1_arm64(W, xqs[b0], ys[b0], rb, re);
            } else {
                const int np = (bs + 1) / 2;
                const int8_t * const * xp_sub = pair_ptrs + (b0 / 2);
                switch (np) {
                    case 4: hbcq_eval_i8mm_np_arm64<4>(W, xqs + b0, xp_sub, bs, ys + b0, rb, re); break;
                    case 3: hbcq_eval_i8mm_np_arm64<3>(W, xqs + b0, xp_sub, bs, ys + b0, rb, re); break;
                    case 2: hbcq_eval_i8mm_np_arm64<2>(W, xqs + b0, xp_sub, bs, ys + b0, rb, re); break;
                    default: hbcq_eval_i8mm_np_arm64<1>(W, xqs + b0, xp_sub, bs, ys + b0, rb, re); break;
                }
            }
        }
    }
#elif defined(__ARM_FEATURE_DOTPROD)
    const HbcqArmSdotPackedBatch * pk = static_cast<const HbcqArmSdotPackedBatch *>(packed_aux);
    static thread_local HbcqArmSdotPackedBatch tl_pack;
    if (pk == nullptr) {
        tl_pack.build(xqs, B, W.K);
        pk = &tl_pack;
    }
    const int row_blk = (B > 8) ? 8 : (r_end - r_begin);
    for (int rb = r_begin; rb < r_end; rb += row_blk) {
        const int re = std::min(r_end, rb + row_blk);
        for (int t = 0; t < pk->n_tiles; ++t) {
            const int b0 = pk->tile_b0[static_cast<size_t>(t)];
            const int bs = pk->tile_bs[static_cast<size_t>(t)];
            if (bs == 1) {
                hbcq_eval_b1_arm64(W, xqs[b0], ys[b0], rb, re);
                continue;
            }
            const int8_t  * xp = pk->q_buf.data()  + pk->tile_q_off[static_cast<size_t>(t)];
            const int32_t * sg = pk->sg_buf.data() + pk->tile_sg_off[static_cast<size_t>(t)];
            switch (bs) {
                case 8: hbcq_eval_bt_packed_sdot_arm64<8>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 7: hbcq_eval_bt_packed_sdot_arm64<7>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 6: hbcq_eval_bt_packed_sdot_arm64<6>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 5: hbcq_eval_bt_packed_sdot_arm64<5>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 4: hbcq_eval_bt_packed_sdot_arm64<4>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 3: hbcq_eval_bt_packed_sdot_arm64<3>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                case 2: hbcq_eval_bt_packed_sdot_arm64<2>(W, xp, sg, xqs + b0, ys + b0, rb, re); break;
                default: break;
            }
        }
    }
#else
    (void)packed_aux;
    hbcq_eval_bt_lut16_portable_arm64(W, xqs, B, ys, r_begin, r_end);
#endif
}

#endif // __aarch64__

// ============================================================================
// 5C. Unified Direct Q8 Chunk Evaluator & ThreadPool Dispatcher
// ============================================================================

inline void hbcq_eval_rows_chunk_q8(const HbcqMatrixView & W,
                                    const HbcqActQ8View * __restrict xqs,
                                    int B,
                                    float * const * __restrict ys,
                                    int r_begin,
                                    int r_end,
                                    const void * packed_aux = nullptr) {
    if (B <= 0 || r_end <= r_begin) return;
#if defined(__AVX2__)
    hbcq_eval_rows_chunk_q8_avx2(W, xqs, B, ys, r_begin, r_end,
                                 static_cast<const HbcqAvx2PackedBatch *>(packed_aux));
#elif defined(__aarch64__)
    hbcq_eval_rows_chunk_q8_arm64(W, xqs, B, ys, r_begin, r_end, packed_aux);
#else
    (void)packed_aux;
    const int n_g = W.K / 128;
    for (int r = r_begin; r < r_end; ++r) {
        const int kr = W.row_k(r);
        const uint8_t * rp = W.row_ptr(r);
        const float s_mu = f16_to_f32(hbcq_read_u16(rp));
        float s_a[4]{};
        for (int p = 0; p < kr; ++p) s_a[p] = f16_to_f32(hbcq_read_u16(rp + 2 + 2 * p));
        const uint8_t * gp0 = rp + 2 * (1 + kr);
        const size_t g_step = static_cast<size_t>(1 + 17 * kr);
        for (int b = 0; b < B; ++b) {
            int64_t acc_mu = 0, acc_a[4] = {};
            const uint8_t * gp = gp0;
            for (int g = 0; g < n_g; ++g, gp += g_step) {
                acc_mu += static_cast<int64_t>(static_cast<int8_t>(gp[0])) * static_cast<int64_t>(xqs[b].sum_xg[g]);
                const uint8_t * bits = gp + 1 + kr;
                const int8_t * xg = xqs[b].q + static_cast<size_t>(g) * 128u;
                for (int p = 0; p < kr; ++p) {
                    acc_a[p] += static_cast<int64_t>(gp[1 + p]) * static_cast<int64_t>(hbcq_dot128_q8_scalar(bits + p * 16, xg));
                }
            }
            double acc = static_cast<double>(s_mu) * static_cast<double>(acc_mu);
            for (int p = 0; p < kr; ++p) acc += static_cast<double>(s_a[p]) * static_cast<double>(acc_a[p]);
            ys[b][r] = static_cast<float>(acc * static_cast<double>(xqs[b].scale));
        }
    }
#endif
}

inline void hbcq_dispatch_rows_q8(const HbcqMatrixView & W,
                                  const HbcqActQ8View * __restrict xqs,
                                  int B,
                                  float * const * __restrict ys,
                                  ThreadPool * pool,
                                  int row_begin,
                                  int row_end) {
    if (B <= 0 || W.N <= 0 || W.K <= 0) return;
    const int r0 = (row_begin <= 0) ? 0 : std::min(row_begin, W.N);
    const int r1 = (row_end < 0 || row_end >= W.N) ? W.N : std::max(r0, row_end);
    const int nrows = r1 - r0;
    if (nrows <= 0) return;

    const void * packed_aux = nullptr;
#if defined(__AVX2__)
    static thread_local HbcqAvx2PackedBatch tl_avx2_pack;
    if (B >= 2) {
        tl_avx2_pack.build(xqs, B, W.K);
        packed_aux = &tl_avx2_pack;
    }
#elif defined(__aarch64__)
    static thread_local HbcqArm64TempLut tl_arm_b1_lut;
    HbcqActQ8View arm_b1_view{};
    const HbcqActQ8View * xqs_eff = xqs;
    if (B == 1 && (xqs[0].u_lo == nullptr || xqs[0].u_hi == nullptr ||
                   xqs[0].sum_abs == nullptr || xqs[0].mode_g == nullptr)) {
        arm_b1_view = tl_arm_b1_lut.ensure_view(xqs[0]);
        xqs_eff = &arm_b1_view;
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    static thread_local std::vector<int8_t> tl_i8mm_buf;
    static thread_local std::vector<const int8_t *> tl_i8mm_ptrs;
    if (B >= 2) {
        const int n_pairs = (B + 1) / 2;
        const size_t pair_bytes = static_cast<size_t>(W.K) * 2u;
        const size_t need = static_cast<size_t>(n_pairs) * pair_bytes;
        if (tl_i8mm_buf.size() < need) tl_i8mm_buf.resize(need);
        if (tl_i8mm_ptrs.size() < static_cast<size_t>(n_pairs)) tl_i8mm_ptrs.resize(static_cast<size_t>(n_pairs));
        for (int tp = 0; tp < n_pairs; ++tp) {
            const int b0 = 2 * tp;
            const int b1 = (b0 + 1 < B) ? (b0 + 1) : b0;
            int8_t * dst = tl_i8mm_buf.data() + static_cast<size_t>(tp) * pair_bytes;
            hbcq_pack_xpair_i8mm(xqs[b0].q, xqs[b1].q, dst, W.K);
            tl_i8mm_ptrs[static_cast<size_t>(tp)] = dst;
        }
        packed_aux = tl_i8mm_ptrs.data();
    }
#elif defined(__ARM_FEATURE_DOTPROD)
    static thread_local HbcqArmSdotPackedBatch tl_arm_sdot_pack;
    if (B >= 2) {
        tl_arm_sdot_pack.build(xqs, B, W.K);
        packed_aux = &tl_arm_sdot_pack;
    }
#endif
#endif

    auto work = [&](int u0, int u1) {
#if defined(__aarch64__)
        hbcq_eval_rows_chunk_q8(W, xqs_eff, B, ys, r0 + u0, r0 + u1, packed_aux);
#else
        hbcq_eval_rows_chunk_q8(W, xqs, B, ys, r0 + u0, r0 + u1, packed_aux);
#endif
    };

    if (pool && pool->n_threads() > 1 && nrows >= 32 &&
        static_cast<int64_t>(nrows) * static_cast<int64_t>(W.K) * B >= 16384) {
        const int target_chunks = pool->n_threads() * 8;
        const int raw_grain = std::max(16, (nrows / target_chunks + 15) & ~15);
        const int grain = std::min(raw_grain, 64);
        pool->parallel_steal(nrows, grain, work);
    } else {
        work(0, nrows);
    }
}

template <bool kForceScalar>
inline void hbcq_dispatch_rows(const HbcqMatrixView & W,
                               const HbcqActLutView * luts,
                               int B,
                               float * const * ys,
                               ThreadPool * pool,
                               int row_begin,
                               int row_end) {
    if (B <= 0 || W.N <= 0 || W.K <= 0) return;
    const int r0 = (row_begin <= 0) ? 0 : std::min(row_begin, W.N);
    const int r1 = (row_end < 0 || row_end >= W.N) ? W.N : std::max(r0, row_end);
    const int nrows = r1 - r0;
    if (nrows <= 0) return;

    auto work = [&](int u0, int u1) {
        hbcq_eval_rows_chunk<kForceScalar>(W, luts, B, ys, r0 + u0, r0 + u1);
    };

    if (pool && pool->n_threads() > 1 && nrows >= 32 &&
        static_cast<int64_t>(nrows) * static_cast<int64_t>(W.K) * B >= 16384) {
        const int target_chunks = pool->n_threads() * 8;
        const int raw_grain = std::max(16, (nrows / target_chunks + 15) & ~15);
        const int grain = std::min(raw_grain, 64);
        pool->parallel_steal(nrows, grain, work);
    } else {
        work(0, nrows);
    }
}

} // namespace detail

// ============================================================================
// 6. Public Matvec & Batched Matmul APIs (LUT / QuantInputA8 / Raw FP32)
// ============================================================================

inline void matvec_lut_scalar(const HbcqMatrixView & W, const HbcqActLut & lut,
                              float * __restrict y, ThreadPool * pool = nullptr,
                              int row_begin = 0, int row_end = -1) {
    const HbcqActLutView v = lut.view();
    float * ys[1] = { y };
    detail::hbcq_dispatch_rows<true>(W, &v, 1, ys, pool, row_begin, row_end);
}

inline void matvec_lut(const HbcqMatrixView & W, const HbcqActLut & lut,
                       float * __restrict y, ThreadPool * pool = nullptr,
                       int row_begin = 0, int row_end = -1) {
    float * ys[1] = { y };
    if (lut.q.size() >= static_cast<size_t>(W.K) && lut.sum_xg.size() >= static_cast<size_t>(W.K / 128)) {
        const HbcqActQ8View v{ W.K, lut.scale, lut.q.data(), lut.sum_xg.data() };
        detail::hbcq_dispatch_rows_q8(W, &v, 1, ys, pool, row_begin, row_end);
        return;
    }
    const HbcqActLutView v = lut.view();
    detail::hbcq_dispatch_rows<false>(W, &v, 1, ys, pool, row_begin, row_end);
}

inline void matvec_q8(const HbcqMatrixView & W, const QuantInputA8 & xq,
                      float * __restrict y, ThreadPool * pool = nullptr,
                      int row_begin = 0, int row_end = -1) {
    const int n_g = W.K / 128;
    float * ys[1] = { y };
#if defined(__aarch64__)
    const size_t lut_bytes = static_cast<size_t>(W.K / 4) * 16u;
    if (xq.has_hbcq && xq.K == W.K &&
        xq.hbcq_sum_xg.size() >= static_cast<size_t>(n_g) * 3u &&
        xq.hbcq_lo.size() >= lut_bytes && xq.hbcq_hi.size() >= lut_bytes) {
        const HbcqActQ8View v{
            W.K, xq.scale, xq.q.data(),
            xq.hbcq_sum_xg.data(),
            xq.hbcq_lo.data(),
            reinterpret_cast<const uint8_t *>(xq.hbcq_hi.data()),
            xq.hbcq_sum_xg.data() + static_cast<size_t>(n_g),
            xq.hbcq_sum_xg.data() + static_cast<size_t>(n_g) * 2u
        };
        detail::hbcq_dispatch_rows_q8(W, &v, 1, ys, pool, row_begin, row_end);
        return;
    }
    const HbcqActQ8View v_raw{
        W.K, xq.scale, xq.q.data(),
        (xq.has_hbcq && xq.K == W.K && xq.hbcq_sum_xg.size() >= static_cast<size_t>(n_g))
            ? xq.hbcq_sum_xg.data() : nullptr
    };
    detail::hbcq_dispatch_rows_q8(W, &v_raw, 1, ys, pool, row_begin, row_end);
#else
    alignas(64) int32_t stack_sum_xg[256];
    std::vector<int32_t> heap_sum_xg;
    const int32_t * sum_ptr = nullptr;
    if (xq.has_hbcq && xq.K == W.K && xq.hbcq_sum_xg.size() >= static_cast<size_t>(n_g)) {
        sum_ptr = xq.hbcq_sum_xg.data();
    } else {
        int32_t * dst = stack_sum_xg;
        if (n_g > 256) {
            heap_sum_xg.resize(static_cast<size_t>(n_g));
            dst = heap_sum_xg.data();
        }
        hbcq_compute_sum_xg(xq.q.data(), W.K, dst);
        sum_ptr = dst;
    }
    const HbcqActQ8View v{ W.K, xq.scale, xq.q.data(), sum_ptr };
    detail::hbcq_dispatch_rows_q8(W, &v, 1, ys, pool, row_begin, row_end);
#endif
}

inline void matvec(const HbcqMatrixView & W, const float * __restrict x,
                   float * __restrict y, ThreadPool * pool = nullptr,
                   int row_begin = 0, int row_end = -1) {
    if (W.K <= 0 || (W.K % 128) != 0) {
        throw std::runtime_error("TARKH HBCQ: K must be a positive multiple of 128");
    }
    static thread_local QuantInputA8 tl_xq;
    quantize_a8_hbcq(x, W.K, W.rot_in, W.sign_in_bits, W.perm_ptr, W.perm_is_u16, tl_xq);
    matvec_q8(W, tl_xq, y, pool, row_begin, row_end);
}

inline void matmul_batch_lut(const HbcqMatrixView & W, const HbcqActLut * luts,
                             int B, float * const * ys, ThreadPool * pool = nullptr,
                             int row_begin = 0, int row_end = -1) {
    if (B <= 0) return;
    bool all_have_q = true;
    const size_t n_g = static_cast<size_t>(W.K / 128);
    for (int b = 0; b < B; ++b) {
        if (luts[b].q.size() < static_cast<size_t>(W.K) || luts[b].sum_xg.size() < n_g) {
            all_have_q = false;
            break;
        }
    }
    if (all_have_q) {
        std::vector<HbcqActQ8View> views(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            views[static_cast<size_t>(b)] = HbcqActQ8View{ W.K, luts[b].scale, luts[b].q.data(), luts[b].sum_xg.data() };
        }
        detail::hbcq_dispatch_rows_q8(W, views.data(), B, ys, pool, row_begin, row_end);
        return;
    }
    std::vector<HbcqActLutView> views(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) views[static_cast<size_t>(b)] = luts[b].view();
    detail::hbcq_dispatch_rows<false>(W, views.data(), B, ys, pool, row_begin, row_end);
}

inline void matmul_batch_q8_ptrs(const HbcqMatrixView & W,
                                 const QuantInputA8 * const * xq_ptrs,
                                 int B, float * const * ys,
                                 ThreadPool * pool = nullptr,
                                 int row_begin = 0, int row_end = -1) {
    if (B <= 0) return;
    if (B == 1) {
        matvec_q8(W, *xq_ptrs[0], ys[0], pool, row_begin, row_end);
        return;
    }
    const int n_g = W.K / 128;
    HbcqActQ8View stack_views[16];
    std::vector<HbcqActQ8View> heap_views;
    HbcqActQ8View * views = stack_views;
    if (B > 16) {
        heap_views.resize(static_cast<size_t>(B));
        views = heap_views.data();
    }
    int n_fb = 0;
    for (int b = 0; b < B; ++b) {
        const QuantInputA8 & xq = *xq_ptrs[b];
        if (!xq.has_hbcq || xq.K != W.K || xq.hbcq_sum_xg.size() < static_cast<size_t>(n_g)) ++n_fb;
    }
    std::vector<int32_t> fb_sums;
    if (n_fb > 0) fb_sums.resize(static_cast<size_t>(n_fb) * static_cast<size_t>(n_g));
    int fi = 0;
    for (int b = 0; b < B; ++b) {
        const QuantInputA8 & xq = *xq_ptrs[b];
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
#if defined(__aarch64__)
        const size_t lut_bytes = static_cast<size_t>(W.K / 4) * 16u;
        if (xq.has_hbcq && xq.K == W.K &&
            xq.hbcq_sum_xg.size() >= static_cast<size_t>(n_g) * 3u &&
            xq.hbcq_lo.size() >= lut_bytes && xq.hbcq_hi.size() >= lut_bytes) {
            views[b].u_lo    = xq.hbcq_lo.data();
            views[b].u_hi    = reinterpret_cast<const uint8_t *>(xq.hbcq_hi.data());
            views[b].sum_abs = xq.hbcq_sum_xg.data() + static_cast<size_t>(n_g);
            views[b].mode_g  = xq.hbcq_sum_xg.data() + static_cast<size_t>(n_g) * 2u;
        }
#endif
    }
    detail::hbcq_dispatch_rows_q8(W, views, B, ys, pool, row_begin, row_end);
}

inline void matmul_batch_q8(const HbcqMatrixView & W,
                            const QuantInputA8 * xqs,
                            int B, float * const * ys,
                            ThreadPool * pool = nullptr,
                            int row_begin = 0, int row_end = -1) {
    if (B <= 0) return;
    if (B == 1) {
        matvec_q8(W, xqs[0], ys[0], pool, row_begin, row_end);
        return;
    }
    const QuantInputA8 * stack_ptrs[16];
    std::vector<const QuantInputA8 *> heap_ptrs;
    const QuantInputA8 ** ptrs = stack_ptrs;
    if (B > 16) {
        heap_ptrs.resize(static_cast<size_t>(B));
        ptrs = heap_ptrs.data();
    }
    for (int b = 0; b < B; ++b) ptrs[b] = &xqs[b];
    matmul_batch_q8_ptrs(W, ptrs, B, ys, pool, row_begin, row_end);
}

inline void matmul_batch(const HbcqMatrixView & W,
                         const float * const * xs,
                         int B, float * const * ys,
                         ThreadPool * pool = nullptr,
                         int row_begin = 0, int row_end = -1) {
    if (B <= 0) return;
    if (B == 1) {
        matvec(W, xs[0], ys[0], pool, row_begin, row_end);
        return;
    }
    if (W.K <= 0 || (W.K % 128) != 0) {
        throw std::runtime_error("TARKH HBCQ: K must be a positive multiple of 128");
    }
    std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        quantize_a8_hbcq(xs[b], W.K, W.rot_in, W.sign_in_bits, W.perm_ptr, W.perm_is_u16, xqs[static_cast<size_t>(b)]);
    }
    matmul_batch_q8(W, xqs.data(), B, ys, pool, row_begin, row_end);
}

} // namespace qc::tarkh

#endif // QC_TARKH_HBCQ_HPP
