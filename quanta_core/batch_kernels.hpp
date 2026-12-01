#pragma once

#include "kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace qc {

// ============================================================================
// Multi-Token Batched NEON GEMM Kernels (4 rows x up to 4 tokens per micro-tile)
// Reads & unpacks each weight block ONCE across 4 tokens -> 4x DRAM + unpack savings!
// ============================================================================

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

// 4 rows x B (1..4) tokens PackedQ4_0 x Q8_0: unpacks TileQ4_0_4r ONCE for all B tokens!
inline void dot_packed_q4_0_q8_0_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                       const TileQ4_0_4r * __restrict t,
                                       const BlockQ8_0 * const * ys) {
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t  s8b = vdupq_n_s8(8);
    // acc[b] holds [row0, row1, row2, row3] for token b -> ONLY 4 NEON regs!
    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_strm(t + i + 6);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
        const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
        const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
        const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);

        const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), s8b);
        const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8b);
        const int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), s8b);
        const int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8b);
        const int8x16_t w2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4b)), s8b);
        const int8x16_t w2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), s8b);
        const int8x16_t w3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4b)), s8b);
        const int8x16_t w3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), s8b);

        for (int b = 0; b < B; ++b) {
            const int8x16_t yl = vld1q_s8(ys[b][i].qs);
            const int8x16_t yh = vld1q_s8(ys[b][i].qs + 16);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, yl), w0h, yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, yl), w1h, yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, yl), w2h, yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, yl), w3h, yh);
            const int32x4_t s4 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(s4), vmulq_n_f32(vd, fp16_to_fp32(ys[b][i].d)));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, acc[b]);
    }
}

// 4 rows x B (1..4) tokens Q2_0 x PreQ8_0_64: unpacks each row's 2-bit planes ONCE for all B tokens!
inline void dot_q2_0_pre_4r_bn(int n, int B, float * const * dsts, int row_off,
                               const void * vx0, const void * vx1,
                               const void * vx2, const void * vx3,
                               const PreQ8_0_64 * const * pys) {
    const BlockQ2_0 * xs[4] = {
        static_cast<const BlockQ2_0 *>(vx0), static_cast<const BlockQ2_0 *>(vx1),
        static_cast<const BlockQ2_0 *>(vx2), static_cast<const BlockQ2_0 *>(vx3)
    };
    const int nb = n / 64;
    const uint8x16_t m3 = vdupq_n_u8(3);
    float32x4_t a01[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    float32x4_t a23[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

    for (int i = 0; i < nb; ++i) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_strm(xs[0] + i + 8); prefetch_strm(xs[1] + i + 8);
            prefetch_strm(xs[2] + i + 8); prefetch_strm(xs[3] + i + 8);
        }
        const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const float32x4_t vd01 = vzip1q_f32(vd, vd);
        const float32x4_t vd23 = vzip2q_f32(vd, vd);

        int32x4_t p_row[4][4]; // [row 0..3][tok b]
        for (int r = 0; r < 4; ++r) {
            const uint8x16_t raw = vld1q_u8(xs[r][i].qs);
            const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, m3));
            const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3));
            const int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3));
            const int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 6));
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(py.y[0]));
                p = vdotq_s32(p, w1, vld1q_s8(py.y[1]));
                p = vdotq_s32(p, w2, vld1q_s8(py.y[2]));
                p_row[r][b] = vdotq_s32(p, w3, vld1q_s8(py.y[3]));
            }
        }
        for (int b = 0; b < B; ++b) {
            const int32x4_t ysp = vld1q_s32(pys[b][i].ysum_pair);
            const float32x4_t dyp = vld1q_f32(pys[b][i].dy_pair);
            const int32x4_t p01 = vsubq_s32(vpaddq_s32(p_row[0][b], p_row[1][b]), ysp);
            const int32x4_t p23 = vsubq_s32(vpaddq_s32(p_row[2][b], p_row[3][b]), ysp);
            a01[b] = vfmaq_f32(a01[b], vcvtq_f32_s32(p01), vmulq_f32(vd01, dyp));
            a23[b] = vfmaq_f32(a23[b], vcvtq_f32_s32(p23), vmulq_f32(vd23, dyp));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, vpaddq_f32(a01[b], a23[b]));
    }
}

// 4 rows x B (1..4) tokens PackedQ2_0 x PreQ8_0_64
inline void dot_packed_q2_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * __restrict t,
                                      const PreQ8_0_64 * const * pys) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    float32x4_t a01[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    float32x4_t a23[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_strm(t + i + 6);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        const float32x4_t vd01 = vzip1q_f32(vd, vd);
        const float32x4_t vd23 = vzip2q_f32(vd, vd);

        int32x4_t p_row[4][4];
        for (int r = 0; r < 4; ++r) {
            const uint8x16_t raw = vld1q_u8(t[i].qs + r * 16);
            const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, m3));
            const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3));
            const int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3));
            const int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 6));
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(py.y[0]));
                p = vdotq_s32(p, w1, vld1q_s8(py.y[1]));
                p = vdotq_s32(p, w2, vld1q_s8(py.y[2]));
                p_row[r][b] = vdotq_s32(p, w3, vld1q_s8(py.y[3]));
            }
        }
        for (int b = 0; b < B; ++b) {
            const int32x4_t ysp = vld1q_s32(pys[b][i].ysum_pair);
            const float32x4_t dyp = vld1q_f32(pys[b][i].dy_pair);
            const int32x4_t p01 = vsubq_s32(vpaddq_s32(p_row[0][b], p_row[1][b]), ysp);
            const int32x4_t p23 = vsubq_s32(vpaddq_s32(p_row[2][b], p_row[3][b]), ysp);
            a01[b] = vfmaq_f32(a01[b], vcvtq_f32_s32(p01), vmulq_f32(vd01, dyp));
            a23[b] = vfmaq_f32(a23[b], vcvtq_f32_s32(p23), vmulq_f32(vd23, dyp));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, vpaddq_f32(a01[b], a23[b]));
    }
}

#else
inline void dot_packed_q4_0_q8_0_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                       const TileQ4_0_4r * t, const BlockQ8_0 * const * ys) {
    for (int b = 0; b < B; ++b) dot_packed_q4_0_q8_0_4r(nb, dsts[b] + row_off, t, ys[b]);
}
inline void dot_q2_0_pre_4r_bn(int n, int B, float * const * dsts, int row_off,
                               const void * vx0, const void * vx1, const void * vx2, const void * vx3,
                               const PreQ8_0_64 * const * pys) {
    for (int b = 0; b < B; ++b) dot_q2_0_pre_4r(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, pys[b]);
}
inline void dot_packed_q2_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * t, const PreQ8_0_64 * const * pys) {
    for (int b = 0; b < B; ++b) dot_packed_q2_0_pre_4r(nb, dsts[b] + row_off, t, pys[b]);
}
#endif

// ============================================================================
// High-Level Multi-Token Dispatchers (process any B >= 1 in 4-token tiles)
// ============================================================================

inline void matvec_packed_q4_0_batch(const PackedQ4_0 & m, int r0, int r1,
                                     const BlockQ8_0 * const * xs, int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q4_0(m, r0, r1, xs[0], dsts[0]);
        return;
    }
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int bn = std::min(4, B - b0);
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
            dot_packed_q4_0_q8_0_4r_bn(m.nb, bn, dsts + b0, r, t, xs + b0);
        }
        if (r < r1) {
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
            dot_packed_q4_0_q8_0_4r_bn(m.nb, bn, tptrs, 0, t, xs + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

inline void matvec_packed_q2_0_pre_batch(const PackedQ4_0 & m, int r0, int r1,
                                         const PreQ8_0_64 * const * pys, int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q2_0_pre(m, r0, r1, pys[0], dsts[0]);
        return;
    }
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int bn = std::min(4, B - b0);
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
            dot_packed_q2_0_pre_4r_bn(m.nb, bn, dsts + b0, r, t, pys + b0);
        }
        if (r < r1) {
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
            dot_packed_q2_0_pre_4r_bn(m.nb, bn, tptrs, 0, t, pys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

inline void matvec_q2_0_pre_batch(const uint8_t * base, size_t row_stride, int k,
                                  int r0, int r1, const PreQ8_0_64 * const * pys, int B,
                                  float * const * dsts) {
    if (B == 1) {
        matvec_q2_0_pre(base, row_stride, k, r0, r1, pys[0], dsts[0]);
        return;
    }
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int bn = std::min(4, B - b0);
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            if (r + 7 < r1) {
                prefetch_strm(p + 4 * row_stride);
                prefetch_strm(p + 5 * row_stride);
                prefetch_strm(p + 6 * row_stride);
                prefetch_strm(p + 7 * row_stride);
            }
            dot_q2_0_pre_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0);
        }
        if (r < r1) {
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            const uint8_t * p0 = base + r * row_stride;
            const uint8_t * p1 = base + std::min(r + 1, r1 - 1) * row_stride;
            const uint8_t * p2 = base + std::min(r + 2, r1 - 1) * row_stride;
            const uint8_t * p3 = base + std::min(r + 3, r1 - 1) * row_stride;
            dot_q2_0_pre_4r_bn(k, bn, tptrs, 0, p0, p1, p2, p3, pys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

// Generic batched matvec across B tokens (reuses weight rows in L1/L2 cache!)
inline void matvec_rows_batch(TensorType type, const uint8_t * base, size_t row_stride, int k,
                              int r0, int r1, const float * const * x_f32,
                              const BlockQ8_0 * const * x_q8, const BlockQ8_K * const * x_q8k,
                              int B, float * const * dsts) {
    if (B == 1) {
        matvec_rows(type, base, row_stride, k, r0, r1,
                    x_f32 ? x_f32[0] : nullptr,
                    x_q8 ? x_q8[0] : nullptr,
                    x_q8k ? x_q8k[0] : nullptr, dsts[0]);
        return;
    }
    // Tile rows by 16 so the weight slice stays hot in L1D across all B tokens!
    for (int rr = r0; rr < r1; rr += 16) {
        const int re = std::min(rr + 16, r1);
        for (int b = 0; b < B; ++b) {
            matvec_rows(type, base, row_stride, k, rr, re,
                        x_f32 ? x_f32[b] : nullptr,
                        x_q8 ? x_q8[b] : nullptr,
                        x_q8k ? x_q8k[b] : nullptr, dsts[b]);
        }
    }
}

} // namespace qc
