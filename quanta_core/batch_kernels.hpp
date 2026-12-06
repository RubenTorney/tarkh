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

// 4 rows x B (1..4) tokens PackedQ4_0 x PreQ8_0_32: ZERO redundant sum(y)/fp16 + ARMv8.6 i8mm SMMLA for B==4!
inline void dot_packed_q4_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * __restrict t,
                                      const PreQ8_0_32 * const * pys) {
    const uint8x16_t m4b = vdupq_n_u8(0x0F);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 3) {
        const PreQ8_0_32 * py3 = (B == 4) ? pys[3] : pys[2];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };

        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_l1(t + i + 6);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));

            const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);
            const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
            const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
            const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
            const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
            const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
            const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

            const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
            const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
            const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
            const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

            const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
            const int8x16_t y2l = vld1q_s8(pys[2][i].qs), y2h = vld1q_s8(pys[2][i].qs + 16);
            const int8x16_t y3l = vld1q_s8(py3[i].qs),    y3h = vld1q_s8(py3[i].qs + 16);

            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
            const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
            const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

            int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
            c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
            c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
            c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

            int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
            c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
            c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
            c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

            int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
            c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
            c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
            c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

            int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
            c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
            c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
            c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

            const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01_01, c23_01), vdupq_n_s32(pys[0][i].sum8));
            const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01_01, c23_01), vdupq_n_s32(pys[1][i].sum8));
            const int32x4_t s_b2 = vsubq_s32(vuzp1q_s32(c01_23, c23_23), vdupq_n_s32(pys[2][i].sum8));

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, pys[0][i].dy));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, pys[1][i].dy));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(s_b2), vmulq_n_f32(vd, pys[2][i].dy));
            if (B == 4) {
                const int32x4_t s_b3 = vsubq_s32(vuzp2q_s32(c01_23, c23_23), vdupq_n_s32(py3[i].sum8));
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(s_b3), vmulq_n_f32(vd, py3[i].dy));
            }
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
        return;
    } else if (B == 2) {
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_l1(t + i + 6);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);
            const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
            const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
            const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
            const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
            const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
            const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

            const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

            int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
            c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
            c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
            c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

            int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
            c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
            c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
            c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

            const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01, c23), vdupq_n_s32(pys[0][i].sum8));
            const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01, c23), vdupq_n_s32(pys[1][i].sum8));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, pys[0][i].dy));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, pys[1][i].dy));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#endif

    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_l1(t + i + 6);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
        const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
        const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
        const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);

        const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
        const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
        const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
        const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
        const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
        const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
        const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
        const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

        for (int b = 0; b < B; ++b) {
            const int8x16_t yl = vld1q_s8(pys[b][i].qs);
            const int8x16_t yh = vld1q_s8(pys[b][i].qs + 16);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, yl), w0h, yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, yl), w1h, yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, yl), w2h, yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, yl), w3h, yh);
            const int32x4_t s4 = vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vdupq_n_s32(pys[b][i].sum8));
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(s4), vmulq_n_f32(vd, pys[b][i].dy));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, acc[b]);
    }
}

// 4 rows x B (1..4) tokens PackedQ4_0 x Q8_0: unpacks TileQ4_0_4r ONCE for all B tokens!
// Uses ARMv8.6 i8mm (SMMLA: 2x8 x 8x2 = 32 MACs/instr, 0 horizontal adds!) for B==4 + algebraic zero-offset!
inline void dot_packed_q4_0_q8_0_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                       const TileQ4_0_4r * __restrict t,
                                       const BlockQ8_0 * const * ys) {
    const uint8x16_t m4b  = vdupq_n_u8(0x0F);
    const int8x16_t  ones = vdupq_n_s8(1);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (B == 4) {
        // Store 4x4 float accumulators as [row0..3] for each token b0..3
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);

        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };

        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_l1(t + i + 6);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));

            // Unpack 4 weight rows (0..15 unsigned in int8, ZERO vsubq_s8!)
            const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);
            const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
            const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
            const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
            const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
            const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
            const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

            // Pack 2x8 weight panels for SMMLA
            const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
            const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
            const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
            const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

            // Load 4 tokens & compute 8 * sum(y) per token
            const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
            const int8x16_t y2l = vld1q_s8(ys[2][i].qs), y2h = vld1q_s8(ys[2][i].qs + 16);
            const int8x16_t y3l = vld1q_s8(ys[3][i].qs), y3h = vld1q_s8(ys[3][i].qs + 16);

            const int32_t sy0 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, y0l), ones, y0h)) << 3;
            const int32_t sy1 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, y1l), ones, y1h)) << 3;
            const int32_t sy2 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, y2l), ones, y2h)) << 3;
            const int32_t sy3 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, y3l), ones, y3h)) << 3;

            // Pack 2x8 activation panels for SMMLA
            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
            const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
            const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

            // 16 SMMLA instructions = 512 int8 MACs, ZERO horizontal vpaddq!
            int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
            c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
            c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
            c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

            int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
            c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
            c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
            c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

            int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
            c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
            c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
            c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

            int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
            c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
            c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
            c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

            // De-interleave [r0b0, r0b1, r1b0, r1b1] & [r2b0, r2b1, r3b0, r3b1] -> per-token [r0, r1, r2, r3]
            const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01_01, c23_01), vdupq_n_s32(sy0));
            const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01_01, c23_01), vdupq_n_s32(sy1));
            const int32x4_t s_b2 = vsubq_s32(vuzp1q_s32(c01_23, c23_23), vdupq_n_s32(sy2));
            const int32x4_t s_b3 = vsubq_s32(vuzp2q_s32(c01_23, c23_23), vdupq_n_s32(sy3));

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(s_b2), vmulq_n_f32(vd, fp16_to_fp32(ys[2][i].d)));
            acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(s_b3), vmulq_n_f32(vd, fp16_to_fp32(ys[3][i].d)));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        vst1q_f32(dsts[3] + row_off, acc3);
        return;
    }
#endif

    // Generic B=1..3 fallback (algebraic zero-offset SDOT!)
    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_l1(t + i + 6);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
        const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
        const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
        const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);

        const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
        const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
        const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
        const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
        const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
        const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
        const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
        const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

        for (int b = 0; b < B; ++b) {
            const int8x16_t yl = vld1q_s8(ys[b][i].qs);
            const int8x16_t yh = vld1q_s8(ys[b][i].qs + 16);
            const int32_t sy = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, yl), ones, yh)) << 3;
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, yl), w0h, yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, yl), w1h, yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, yl), w2h, yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, yl), w3h, yh);
            const int32x4_t s4 = vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vdupq_n_s32(sy));
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(s4), vmulq_n_f32(vd, fp16_to_fp32(ys[b][i].d)));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, acc[b]);
    }
}

// 4 rows x B (1..4) tokens Q2_0 x PreQ8_0_64: unpacks each row's 2-bit planes ONCE + ARMv8.6 i8mm SMMLA for B==4!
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

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 3) {
        const PreQ8_0_64 * py3 = (B == 4) ? pys[3] : pys[2];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };

        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(xs[0] + i + 8); prefetch_l1(xs[1] + i + 8);
                prefetch_l1(xs[2] + i + 8); prefetch_l1(xs[3] + i + 8);
            }
            const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));

            const uint8x16_t r0 = vld1q_u8(xs[0][i].qs);
            const uint8x16_t r1 = vld1q_u8(xs[1][i].qs);
            const uint8x16_t r2 = vld1q_u8(xs[2][i].qs);
            const uint8x16_t r3 = vld1q_u8(xs[3][i].qs);

            int32x4_t c01_01_lo = vdupq_n_s32(0), c23_01_lo = vdupq_n_s32(0);
            int32x4_t c01_23_lo = vdupq_n_s32(0), c23_23_lo = vdupq_n_s32(0);
            int32x4_t c01_01_hi = vdupq_n_s32(0), c23_01_hi = vdupq_n_s32(0);
            int32x4_t c01_23_hi = vdupq_n_s32(0), c23_23_hi = vdupq_n_s32(0);

            auto acc_plane = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                const int8x16_t y2 = vld1q_s8(pys[2][i].y[p]);
                const int8x16_t y3 = vld1q_s8(py3[i].y[p]);

                const int8x16_t a01_lo = pack2_lo(w0, w1), a23_lo = pack2_lo(w2, w3);
                const int8x16_t b01_lo = pack2_lo(y0, y1), b23_lo = pack2_lo(y2, y3);
                c01_01_lo = vmmlaq_s32(c01_01_lo, a01_lo, b01_lo);
                c23_01_lo = vmmlaq_s32(c23_01_lo, a23_lo, b01_lo);
                c01_23_lo = vmmlaq_s32(c01_23_lo, a01_lo, b23_lo);
                c23_23_lo = vmmlaq_s32(c23_23_lo, a23_lo, b23_lo);

                const int8x16_t a01_hi = pack2_hi(w0, w1), a23_hi = pack2_hi(w2, w3);
                const int8x16_t b01_hi = pack2_hi(y0, y1), b23_hi = pack2_hi(y2, y3);
                c01_01_hi = vmmlaq_s32(c01_01_hi, a01_hi, b01_hi);
                c23_01_hi = vmmlaq_s32(c23_01_hi, a23_hi, b01_hi);
                c01_23_hi = vmmlaq_s32(c01_23_hi, a01_hi, b23_hi);
                c23_23_hi = vmmlaq_s32(c23_23_hi, a23_hi, b23_hi);
            };

            acc_plane(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
            acc_plane(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_01_lo, c23_01_lo), vdupq_n_s32(pys[0][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[0][i].dy_pair[0]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_01_hi, c23_01_hi), vdupq_n_s32(pys[0][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[0][i].dy_pair[1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_01_lo, c23_01_lo), vdupq_n_s32(pys[1][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[1][i].dy_pair[0]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_01_hi, c23_01_hi), vdupq_n_s32(pys[1][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[1][i].dy_pair[1]));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_23_lo, c23_23_lo), vdupq_n_s32(pys[2][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[2][i].dy_pair[0]));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_23_hi, c23_23_hi), vdupq_n_s32(pys[2][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[2][i].dy_pair[1]));
            if (B == 4) {
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_23_lo, c23_23_lo), vdupq_n_s32(py3[i].ysum_pair[0]))), vmulq_n_f32(vd, py3[i].dy_pair[0]));
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_23_hi, c23_23_hi), vdupq_n_s32(py3[i].ysum_pair[1]))), vmulq_n_f32(vd, py3[i].dy_pair[1]));
            }
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
        return;
    } else if (B == 2) {
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(xs[0] + i + 8); prefetch_l1(xs[1] + i + 8);
                prefetch_l1(xs[2] + i + 8); prefetch_l1(xs[3] + i + 8);
            }
            const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            const uint8x16_t r0 = vld1q_u8(xs[0][i].qs);
            const uint8x16_t r1 = vld1q_u8(xs[1][i].qs);
            const uint8x16_t r2 = vld1q_u8(xs[2][i].qs);
            const uint8x16_t r3 = vld1q_u8(xs[3][i].qs);

            int32x4_t c01_lo = vdupq_n_s32(0), c23_lo = vdupq_n_s32(0);
            int32x4_t c01_hi = vdupq_n_s32(0), c23_hi = vdupq_n_s32(0);
            auto acc_plane = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                const int8x16_t b_lo = pack2_lo(y0, y1);
                const int8x16_t b_hi = pack2_hi(y0, y1);
                c01_lo = vmmlaq_s32(c01_lo, pack2_lo(w0, w1), b_lo);
                c23_lo = vmmlaq_s32(c23_lo, pack2_lo(w2, w3), b_lo);
                c01_hi = vmmlaq_s32(c01_hi, pack2_hi(w0, w1), b_hi);
                c23_hi = vmmlaq_s32(c23_hi, pack2_hi(w2, w3), b_hi);
            };
            acc_plane(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
            acc_plane(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_lo, c23_lo), vdupq_n_s32(pys[0][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[0][i].dy_pair[0]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_hi, c23_hi), vdupq_n_s32(pys[0][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[0][i].dy_pair[1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_lo, c23_lo), vdupq_n_s32(pys[1][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[1][i].dy_pair[0]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_hi, c23_hi), vdupq_n_s32(pys[1][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[1][i].dy_pair[1]));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#endif

    float32x4_t a01[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    float32x4_t a23[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

    for (int i = 0; i < nb; ++i) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_l1(xs[0] + i + 8); prefetch_l1(xs[1] + i + 8);
            prefetch_l1(xs[2] + i + 8); prefetch_l1(xs[3] + i + 8);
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

// 4 rows x B (1..4) tokens PackedQ2_0 x PreQ8_0_64 (ARMv8.6 i8mm SMMLA for B==4!)
inline void dot_packed_q2_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * __restrict t,
                                      const PreQ8_0_64 * const * pys) {
    const uint8x16_t m3 = vdupq_n_u8(3);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 3) {
        const PreQ8_0_64 * py3 = (B == 4) ? pys[3] : pys[2];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };

        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_l1(t + i + 6);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const uint8x16_t r0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t r1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t r2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t r3 = vld1q_u8(t[i].qs + 48);

            int32x4_t c01_01_lo = vdupq_n_s32(0), c23_01_lo = vdupq_n_s32(0);
            int32x4_t c01_23_lo = vdupq_n_s32(0), c23_23_lo = vdupq_n_s32(0);
            int32x4_t c01_01_hi = vdupq_n_s32(0), c23_01_hi = vdupq_n_s32(0);
            int32x4_t c01_23_hi = vdupq_n_s32(0), c23_23_hi = vdupq_n_s32(0);

            auto acc_plane = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                const int8x16_t y2 = vld1q_s8(pys[2][i].y[p]);
                const int8x16_t y3 = vld1q_s8(py3[i].y[p]);

                const int8x16_t a01_lo = pack2_lo(w0, w1), a23_lo = pack2_lo(w2, w3);
                const int8x16_t b01_lo = pack2_lo(y0, y1), b23_lo = pack2_lo(y2, y3);
                c01_01_lo = vmmlaq_s32(c01_01_lo, a01_lo, b01_lo);
                c23_01_lo = vmmlaq_s32(c23_01_lo, a23_lo, b01_lo);
                c01_23_lo = vmmlaq_s32(c01_23_lo, a01_lo, b23_lo);
                c23_23_lo = vmmlaq_s32(c23_23_lo, a23_lo, b23_lo);

                const int8x16_t a01_hi = pack2_hi(w0, w1), a23_hi = pack2_hi(w2, w3);
                const int8x16_t b01_hi = pack2_hi(y0, y1), b23_hi = pack2_hi(y2, y3);
                c01_01_hi = vmmlaq_s32(c01_01_hi, a01_hi, b01_hi);
                c23_01_hi = vmmlaq_s32(c23_01_hi, a23_hi, b01_hi);
                c01_23_hi = vmmlaq_s32(c01_23_hi, a01_hi, b23_hi);
                c23_23_hi = vmmlaq_s32(c23_23_hi, a23_hi, b23_hi);
            };

            acc_plane(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
            acc_plane(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_01_lo, c23_01_lo), vdupq_n_s32(pys[0][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[0][i].dy_pair[0]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_01_hi, c23_01_hi), vdupq_n_s32(pys[0][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[0][i].dy_pair[1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_01_lo, c23_01_lo), vdupq_n_s32(pys[1][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[1][i].dy_pair[0]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_01_hi, c23_01_hi), vdupq_n_s32(pys[1][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[1][i].dy_pair[1]));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_23_lo, c23_23_lo), vdupq_n_s32(pys[2][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[2][i].dy_pair[0]));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_23_hi, c23_23_hi), vdupq_n_s32(pys[2][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[2][i].dy_pair[1]));
            if (B == 4) {
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_23_lo, c23_23_lo), vdupq_n_s32(py3[i].ysum_pair[0]))), vmulq_n_f32(vd, py3[i].dy_pair[0]));
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_23_hi, c23_23_hi), vdupq_n_s32(py3[i].ysum_pair[1]))), vmulq_n_f32(vd, py3[i].dy_pair[1]));
            }
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
        return;
    } else if (B == 2) {
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_l1(t + i + 6);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const uint8x16_t r0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t r1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t r2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t r3 = vld1q_u8(t[i].qs + 48);

            int32x4_t c01_lo = vdupq_n_s32(0), c23_lo = vdupq_n_s32(0);
            int32x4_t c01_hi = vdupq_n_s32(0), c23_hi = vdupq_n_s32(0);
            auto acc_plane = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                const int8x16_t b_lo = pack2_lo(y0, y1);
                const int8x16_t b_hi = pack2_hi(y0, y1);
                c01_lo = vmmlaq_s32(c01_lo, pack2_lo(w0, w1), b_lo);
                c23_lo = vmmlaq_s32(c23_lo, pack2_lo(w2, w3), b_lo);
                c01_hi = vmmlaq_s32(c01_hi, pack2_hi(w0, w1), b_hi);
                c23_hi = vmmlaq_s32(c23_hi, pack2_hi(w2, w3), b_hi);
            };
            acc_plane(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
            acc_plane(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_lo, c23_lo), vdupq_n_s32(pys[0][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[0][i].dy_pair[0]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vsubq_s32(vuzp1q_s32(c01_hi, c23_hi), vdupq_n_s32(pys[0][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[0][i].dy_pair[1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_lo, c23_lo), vdupq_n_s32(pys[1][i].ysum_pair[0]))), vmulq_n_f32(vd, pys[1][i].dy_pair[0]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vsubq_s32(vuzp2q_s32(c01_hi, c23_hi), vdupq_n_s32(pys[1][i].ysum_pair[1]))), vmulq_n_f32(vd, pys[1][i].dy_pair[1]));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#endif

    float32x4_t a01[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    float32x4_t a23[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_l1(t + i + 6);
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
inline void dot_packed_q4_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * t, const PreQ8_0_32 * const * pys) {
    for (int b = 0; b < B; ++b) dot_packed_q4_0_pre_4r(nb, dsts[b] + row_off, t, pys[b]);
}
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
// High-Level Multi-Token Dispatchers (L1D-tiled: stream weights ONCE across all B!)
// ============================================================================

inline void matvec_packed_q4_0_pre_batch(const PackedQ4_0 & m, int r0, int r1,
                                         const PreQ8_0_32 * const * pys, int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q4_0_pre(m, r0, r1, pys[0], dsts[0]);
        return;
    }
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_packed_q4_0_pre_4r_bn(m.nb, bn, dsts + b0, r, t, pys + b0);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            dot_packed_q4_0_pre_4r_bn(m.nb, bn, tptrs, 0, t, pys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

inline void matvec_packed_q4_0_batch(const PackedQ4_0 & m, int r0, int r1,
                                     const BlockQ8_0 * const * xs, int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q4_0(m, r0, r1, xs[0], dsts[0]);
        return;
    }
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_packed_q4_0_q8_0_4r_bn(m.nb, bn, dsts + b0, r, t, xs + b0);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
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
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_packed_q2_0_pre_4r_bn(m.nb, bn, dsts + b0, r, t, pys + b0);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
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
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t * p = base + r * row_stride;
        if (r + 7 < r1) {
            prefetch_l1(p + 4 * row_stride);
            prefetch_l1(p + 5 * row_stride);
            prefetch_l1(p + 6 * row_stride);
            prefetch_l1(p + 7 * row_stride);
        }
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_q2_0_pre_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0);
        }
    }
    if (r < r1) {
        const uint8_t * p0 = base + r * row_stride;
        const uint8_t * p1 = base + std::min(r + 1, r1 - 1) * row_stride;
        const uint8_t * p2 = base + std::min(r + 2, r1 - 1) * row_stride;
        const uint8_t * p3 = base + std::min(r + 3, r1 - 1) * row_stride;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            dot_q2_0_pre_4r_bn(k, bn, tptrs, 0, p0, p1, p2, p3, pys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

// 4 rows x B (1..4) tokens Q8_0 x Q8_0 using ARMv8.6 i8mm SMMLA (reads each Q8_0 weight row ONCE across 4 tokens!)
inline void dot_q8_0_q8_0_4r_bn(int k, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_0 * const * ys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 3) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const BlockQ8_0 * y3 = (B == 4) ? ys[3] : ys[2];
        const int nb = k / 32;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
            }
            const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));

            const int8x16_t w0l = vld1q_s8(x0[i].qs), w0h = vld1q_s8(x0[i].qs + 16);
            const int8x16_t w1l = vld1q_s8(x1[i].qs), w1h = vld1q_s8(x1[i].qs + 16);
            const int8x16_t w2l = vld1q_s8(x2[i].qs), w2h = vld1q_s8(x2[i].qs + 16);
            const int8x16_t w3l = vld1q_s8(x3[i].qs), w3h = vld1q_s8(x3[i].qs + 16);

            const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
            const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
            const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
            const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

            const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
            const int8x16_t y2l = vld1q_s8(ys[2][i].qs), y2h = vld1q_s8(ys[2][i].qs + 16);
            const int8x16_t y3l = vld1q_s8(y3[i].qs),    y3h = vld1q_s8(y3[i].qs + 16);

            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
            const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
            const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

            int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
            c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
            c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
            c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

            int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
            c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
            c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
            c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

            int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
            c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
            c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
            c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

            int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
            c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
            c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
            c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vuzp1q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(ys[2][i].d)));
            if (B == 4) {
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vuzp2q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(y3[i].d)));
            }
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
        return;
    } else if (B == 2) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const int nb = k / 32;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
            }
            const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            const int8x16_t w0l = vld1q_s8(x0[i].qs), w0h = vld1q_s8(x0[i].qs + 16);
            const int8x16_t w1l = vld1q_s8(x1[i].qs), w1h = vld1q_s8(x1[i].qs + 16);
            const int8x16_t w2l = vld1q_s8(x2[i].qs), w2h = vld1q_s8(x2[i].qs + 16);
            const int8x16_t w3l = vld1q_s8(x3[i].qs), w3h = vld1q_s8(x3[i].qs + 16);
            const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

            int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
            c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
            c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
            c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

            int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
            c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
            c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
            c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#endif
    for (int b = 0; b < B; ++b) dot_q8_0_q8_0_4r(k, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
}

// 4 rows x B (1..4) tokens Q4_0 x Q8_0 using ARMv8.6 i8mm SMMLA (reads each Q4_0 weight row ONCE across 4 tokens!)
inline void dot_q4_0_q8_0_4r_bn(int k, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_0 * const * ys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ4_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ4_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ4_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ4_0 *>(vx3);
        const int nb = k / 32;
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const int8x16_t c8   = vdupq_n_s8(8);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        if (B >= 3) {
            const BlockQ8_0 * y3 = (B == 4) ? ys[3] : ys[2];
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                    prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));

                const uint8x16_t q0 = vld1q_u8(x0[i].qs), q1 = vld1q_u8(x1[i].qs);
                const uint8x16_t q2 = vld1q_u8(x2[i].qs), q3 = vld1q_u8(x3[i].qs);
                const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), c8);
                const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), c8);
                const int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), c8);
                const int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), c8);
                const int8x16_t w2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4b)), c8);
                const int8x16_t w2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), c8);
                const int8x16_t w3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4b)), c8);
                const int8x16_t w3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), c8);

                const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
                const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
                const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
                const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

                const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
                const int8x16_t y2l = vld1q_s8(ys[2][i].qs), y2h = vld1q_s8(ys[2][i].qs + 16);
                const int8x16_t y3l = vld1q_s8(y3[i].qs),    y3h = vld1q_s8(y3[i].qs + 16);

                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
                const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
                const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

                int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
                c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
                c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
                c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

                int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
                c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
                c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
                c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

                int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
                c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
                c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
                c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

                int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
                c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
                c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
                c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vuzp1q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(ys[2][i].d)));
                if (B == 4) {
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vuzp2q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(y3[i].d)));
                }
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            vst1q_f32(dsts[2] + row_off, acc2);
            if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
            return;
        } else {
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                    prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
                const uint8x16_t q0 = vld1q_u8(x0[i].qs), q1 = vld1q_u8(x1[i].qs);
                const uint8x16_t q2 = vld1q_u8(x2[i].qs), q3 = vld1q_u8(x3[i].qs);
                const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), c8);
                const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), c8);
                const int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), c8);
                const int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), c8);
                const int8x16_t w2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4b)), c8);
                const int8x16_t w2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), c8);
                const int8x16_t w3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4b)), c8);
                const int8x16_t w3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), c8);

                const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
                c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
                c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            return;
        }
    }
#endif
    for (int b = 0; b < B; ++b) dot_q4_0_q8_0_4r(k, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
}

// 4 rows x B (1..4) tokens Q4_0 x PreQ8_0_32 using ARMv8.6 i8mm SMMLA (ZERO vsubq_s8, ZERO fp16_to_fp32 on y!)
inline void dot_q4_0_pre_4r_bn(int k, int B, float * const * dsts, int row_off,
                               const void * vx0, const void * vx1,
                               const void * vx2, const void * vx3,
                               const PreQ8_0_32 * const * pys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ4_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ4_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ4_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ4_0 *>(vx3);
        const int nb = k / 32;
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        if (B >= 3) {
            const PreQ8_0_32 * py3 = (B == 4) ? pys[3] : pys[2];
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                    prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));

                const uint8x16_t q0 = vld1q_u8(x0[i].qs), q1 = vld1q_u8(x1[i].qs);
                const uint8x16_t q2 = vld1q_u8(x2[i].qs), q3 = vld1q_u8(x3[i].qs);
                const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
                const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
                const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
                const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
                const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
                const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

                const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
                const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
                const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
                const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

                const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
                const int8x16_t y2l = vld1q_s8(pys[2][i].qs), y2h = vld1q_s8(pys[2][i].qs + 16);
                const int8x16_t y3l = vld1q_s8(py3[i].qs),    y3h = vld1q_s8(py3[i].qs + 16);

                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
                const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
                const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

                int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
                c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
                c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
                c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

                int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
                c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
                c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
                c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

                int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
                c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
                c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
                c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

                int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
                c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
                c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
                c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

                const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01_01, c23_01), vdupq_n_s32(pys[0][i].sum8));
                const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01_01, c23_01), vdupq_n_s32(pys[1][i].sum8));
                const int32x4_t s_b2 = vsubq_s32(vuzp1q_s32(c01_23, c23_23), vdupq_n_s32(pys[2][i].sum8));

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, pys[0][i].dy));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, pys[1][i].dy));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(s_b2), vmulq_n_f32(vd, pys[2][i].dy));
                if (B == 4) {
                    const int32x4_t s_b3 = vsubq_s32(vuzp2q_s32(c01_23, c23_23), vdupq_n_s32(py3[i].sum8));
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(s_b3), vmulq_n_f32(vd, py3[i].dy));
                }
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            vst1q_f32(dsts[2] + row_off, acc2);
            if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
            return;
        } else {
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                    prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
                const uint8x16_t q0 = vld1q_u8(x0[i].qs), q1 = vld1q_u8(x1[i].qs);
                const uint8x16_t q2 = vld1q_u8(x2[i].qs), q3 = vld1q_u8(x3[i].qs);
                const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
                const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
                const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
                const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
                const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
                const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

                const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
                c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
                c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

                const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01, c23), vdupq_n_s32(pys[0][i].sum8));
                const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01, c23), vdupq_n_s32(pys[1][i].sum8));
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, pys[0][i].dy));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, pys[1][i].dy));
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            return;
        }
    }
#endif
    for (int b = 0; b < B; ++b) dot_q4_0_pre_4r(k, dsts[b] + row_off, vx0, vx1, vx2, vx3, pys[b]);
}

// 4 rows x B (1..4) tokens Q8_0 x PreQ8_0_32 using ARMv8.6 i8mm SMMLA (ZERO fp16_to_fp32 on y, 16B-aligned!)
inline void dot_q8_0_pre_4r_bn(int k, int B, float * const * dsts, int row_off,
                               const void * vx0, const void * vx1,
                               const void * vx2, const void * vx3,
                               const PreQ8_0_32 * const * pys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const int nb = k / 32;
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        if (B >= 3) {
            const PreQ8_0_32 * py3 = (B == 4) ? pys[3] : pys[2];
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                    prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
                const int8x16_t w0l = vld1q_s8(x0[i].qs), w0h = vld1q_s8(x0[i].qs + 16);
                const int8x16_t w1l = vld1q_s8(x1[i].qs), w1h = vld1q_s8(x1[i].qs + 16);
                const int8x16_t w2l = vld1q_s8(x2[i].qs), w2h = vld1q_s8(x2[i].qs + 16);
                const int8x16_t w3l = vld1q_s8(x3[i].qs), w3h = vld1q_s8(x3[i].qs + 16);

                const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
                const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
                const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
                const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

                const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
                const int8x16_t y2l = vld1q_s8(pys[2][i].qs), y2h = vld1q_s8(pys[2][i].qs + 16);
                const int8x16_t y3l = vld1q_s8(py3[i].qs),    y3h = vld1q_s8(py3[i].qs + 16);

                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
                const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
                const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

                int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
                c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
                c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
                c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

                int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
                c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
                c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
                c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

                int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
                c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
                c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
                c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

                int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
                c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
                c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
                c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01_01, c23_01)), vmulq_n_f32(vd, pys[0][i].dy));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01_01, c23_01)), vmulq_n_f32(vd, pys[1][i].dy));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vuzp1q_s32(c01_23, c23_23)), vmulq_n_f32(vd, pys[2][i].dy));
                if (B == 4) {
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vuzp2q_s32(c01_23, c23_23)), vmulq_n_f32(vd, py3[i].dy));
                }
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            vst1q_f32(dsts[2] + row_off, acc2);
            if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
            return;
        } else {
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                    prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
                const int8x16_t w0l = vld1q_s8(x0[i].qs), w0h = vld1q_s8(x0[i].qs + 16);
                const int8x16_t w1l = vld1q_s8(x1[i].qs), w1h = vld1q_s8(x1[i].qs + 16);
                const int8x16_t w2l = vld1q_s8(x2[i].qs), w2h = vld1q_s8(x2[i].qs + 16);
                const int8x16_t w3l = vld1q_s8(x3[i].qs), w3h = vld1q_s8(x3[i].qs + 16);
                const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
                c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
                c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01, c23)), vmulq_n_f32(vd, pys[0][i].dy));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01, c23)), vmulq_n_f32(vd, pys[1][i].dy));
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            return;
        }
    }
#endif
    for (int b = 0; b < B; ++b) dot_q8_0_pre_4r(k, dsts[b] + row_off, vx0, vx1, vx2, vx3, pys[b]);
}

inline void matvec_rows_pre32_batch(TensorType type, const uint8_t * base, size_t row_stride, int k,
                                    int r0, int r1, const PreQ8_0_32 * const * pys,
                                    const BlockQ8_0 * const * x_q8, int B, float * const * dsts) {
    int r = r0;
    if (type == TensorType::Q4_0) {
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q4_0_pre_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q4_0_q8_0_1r(k, p, x_q8[b]);
        }
    } else {
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q8_0_pre_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q8_0_q8_0_1r(k, p, x_q8[b]);
        }
    }
}

// Generic batched matvec across B tokens (L1D-tiled ARMv8.6 i8mm SMMLA for Q8_0 & Q4_0 + L1-tiled fallback for all others!)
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
    if (type == TensorType::Q8_0 && x_q8 != nullptr) {
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q8_0_q8_0_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8 + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q8_0_q8_0_1r(k, p, x_q8[b]);
        }
        return;
    }
    if (type == TensorType::Q4_0 && x_q8 != nullptr) {
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q4_0_q8_0_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8 + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q4_0_q8_0_1r(k, p, x_q8[b]);
        }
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
