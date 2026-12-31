// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#include "kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace qc {

// ============================================================================
// Multi-Token Batched NEON GEMM Kernels (4 rows x up to 4 tokens per micro-tile)
// Reads & unpacks each weight block ONCE across 4 tokens -> 4x DRAM + unpack savings!
// ============================================================================

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

// 4 rows x B (1..8) tokens PackedQ4_0 x PreQ8_0_32: ZERO redundant sum(y)/fp16 + ARMv8.6 i8mm SMMLA 1-pass B=2..8!
#if defined(__ARM_FEATURE_MATMUL_INT8)
struct alignas(16) PreQ8_0_32_Pair {
    int8_t bl0[16], bl1[16], bh0[16], bh1[16];
    int32_t sum8_a, sum8_b;
    float dy_a, dy_b;
};

inline void pack_pre32_pair_i8mm(int nb, const PreQ8_0_32 * __restrict pa,
                                 const PreQ8_0_32 * __restrict pb,
                                 PreQ8_0_32_Pair * __restrict out) {
    for (int i = 0; i < nb; ++i) {
        const int64x2_t yal = vreinterpretq_s64_s8(vld1q_s8(pa[i].qs));
        const int64x2_t yah = vreinterpretq_s64_s8(vld1q_s8(pa[i].qs + 16));
        const int64x2_t ybl = vreinterpretq_s64_s8(vld1q_s8(pb[i].qs));
        const int64x2_t ybh = vreinterpretq_s64_s8(vld1q_s8(pb[i].qs + 16));
        vst1q_s8(out[i].bl0, vreinterpretq_s8_s64(vtrn1q_s64(yal, ybl)));
        vst1q_s8(out[i].bl1, vreinterpretq_s8_s64(vtrn2q_s64(yal, ybl)));
        vst1q_s8(out[i].bh0, vreinterpretq_s8_s64(vtrn1q_s64(yah, ybh)));
        vst1q_s8(out[i].bh1, vreinterpretq_s8_s64(vtrn2q_s64(yah, ybh)));
        out[i].sum8_a = pa[i].sum8;
        out[i].sum8_b = pb[i].sum8;
        out[i].dy_a = pa[i].dy;
        out[i].dy_b = pb[i].dy;
    }
}

inline void dot_packed_q4_0_pre_4r_bn_i8mm_pairs(int nb, int B, float * const * dsts, int row_off,
                                                 const TileQ4_0_4r * __restrict t,
                                                 const PreQ8_0_32_Pair * const * pairs) {
    if (B <= 1) return;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto run_pairs = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        constexpr int NP = (BF + 1) / 2;
        float32x4_t acc[BF];
        for (int b = 0; b < BF; ++b) acc[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 8 < nb) prefetch_strm(t + i + 8);
            int8x16_t a00, a01, a02, a03;
            {
                const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
                const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
                const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
                const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
                const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                a00 = pack2_lo(w0l, w1l); a01 = pack2_hi(w0l, w1l);
                a02 = pack2_lo(w0h, w1h); a03 = pack2_hi(w0h, w1h);
            }
            int8x16_t a10, a11, a12, a13;
            {
                const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
                const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);
                const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
                const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
                const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
                const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));
                a10 = pack2_lo(w2l, w3l); a11 = pack2_hi(w2l, w3l);
                a12 = pack2_lo(w2h, w3h); a13 = pack2_hi(w2h, w3h);
            }
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            for (int k = 0; k < NP; ++k) {
                const PreQ8_0_32_Pair & pr = pairs[k][i];
                const int8x16_t bl0 = vld1q_s8(pr.bl0);
                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), a00, bl0);
                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), a10, bl0);
                const int8x16_t bl1 = vld1q_s8(pr.bl1);
                c01 = vmmlaq_s32(c01, a01, bl1);
                c23 = vmmlaq_s32(c23, a11, bl1);
                const int8x16_t bh0 = vld1q_s8(pr.bh0);
                c01 = vmmlaq_s32(c01, a02, bh0);
                c23 = vmmlaq_s32(c23, a12, bh0);
                const int8x16_t bh1 = vld1q_s8(pr.bh1);
                c01 = vmmlaq_s32(c01, a03, bh1);
                c23 = vmmlaq_s32(c23, a13, bh1);
                const int p0 = 2 * k;
                const int32x4_t sa = vsubq_s32(vuzp1q_s32(c01, c23), vdupq_n_s32(pr.sum8_a));
                acc[p0] = vfmaq_f32(acc[p0], vcvtq_f32_s32(sa), vmulq_n_f32(vd, pr.dy_a));
                if (p0 + 1 < BF) {
                    const int32x4_t sb = vsubq_s32(vuzp2q_s32(c01, c23), vdupq_n_s32(pr.sum8_b));
                    acc[p0 + 1] = vfmaq_f32(acc[p0 + 1], vcvtq_f32_s32(sb), vmulq_n_f32(vd, pr.dy_b));
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    };
    switch (B) {
        case 8: run_pairs(std::integral_constant<int, 8>{}); return;
        case 7: run_pairs(std::integral_constant<int, 7>{}); return;
        case 6: run_pairs(std::integral_constant<int, 6>{}); return;
        case 5: run_pairs(std::integral_constant<int, 5>{}); return;
        case 4: run_pairs(std::integral_constant<int, 4>{}); return;
        case 3: run_pairs(std::integral_constant<int, 3>{}); return;
        default: run_pairs(std::integral_constant<int, 2>{}); return;
    }
}

struct alignas(16) BlockQ8_K_Pair {
    int8_t qs[16][2][16]; // 16 sub-blocks of 16 bytes -> {pack2_lo(va, vb), pack2_hi(va, vb)}
    int16_t bsums_a[16];
    int16_t bsums_b[16];
    float d_a, d_b;
};

inline void pack_q8k_pair_i8mm(int nbk, const BlockQ8_K * __restrict pa,
                               const BlockQ8_K * __restrict pb,
                               BlockQ8_K_Pair * __restrict out) {
    for (int i = 0; i < nbk; ++i) {
        for (int s = 0; s < 16; ++s) {
            const int64x2_t va = vreinterpretq_s64_s8(vld1q_s8(pa[i].qs + s * 16));
            const int64x2_t vb = vreinterpretq_s64_s8(vld1q_s8(pb[i].qs + s * 16));
            vst1q_s8(out[i].qs[s][0], vreinterpretq_s8_s64(vtrn1q_s64(va, vb)));
            vst1q_s8(out[i].qs[s][1], vreinterpretq_s8_s64(vtrn2q_s64(va, vb)));
        }
        std::memcpy(out[i].bsums_a, pa[i].bsums, sizeof(out[i].bsums_a));
        std::memcpy(out[i].bsums_b, pb[i].bsums, sizeof(out[i].bsums_b));
        out[i].d_a = pa[i].d;
        out[i].d_b = pb[i].d;
    }
}
#else
// Block-interleaved PreQ8_0_32 stream for DOTPROD (Pi 5): converts B strided 13 KB arrays into 1 sequential L1/L2 stream!
inline void pack_pre32_blk_dotprod(int nb, const PreQ8_0_32 * const * pys, int B, PreQ8_0_32 * __restrict out) {
    for (int i = 0; i < nb; ++i) {
        PreQ8_0_32 * dst = out + static_cast<size_t>(i) * B;
        for (int b = 0; b < B; ++b) dst[b] = pys[b][i];
    }
}

inline void dot_packed_q4_0_pre_4r_bn_blk(int nb, int B, float * const * dsts, int row_off,
                                          const TileQ4_0_4r * __restrict t,
                                          const PreQ8_0_32 * __restrict ys_blk) {
    if (B == 1) {
        dot_packed_q4_0_pre_4r(nb, dsts[0] + row_off, t, ys_blk);
        return;
    }
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    auto run_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t acc[BF];
        for (int b = 0; b < BF; ++b) acc[b] = vdupq_n_f32(0);
        const PreQ8_0_32 * yp = ys_blk;
        for (int i = 0; i < nb; ++i, yp += BF) {
            if (i + 4 < nb) __builtin_prefetch(t + i + 4, 0, 3); // PM-1: pldl1keep for unaligned 72B TileQ4_0_4r!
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

            for (int b = 0; b < BF; ++b) {
                const int8x16_t yl = vld1q_s8(yp[b].qs);
                const int8x16_t yh = vld1q_s8(yp[b].qs + 16);
                const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, yl), w0h, yh);
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, yl), w1h, yh);
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, yl), w2h, yh);
                const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, yl), w3h, yh);
                const int32x4_t s4 = vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vdupq_n_s32(yp[b].sum8));
                acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(s4), vmulq_n_f32(vd, yp[b].dy));
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    };
    switch (B) {
        case 8: run_bf(std::integral_constant<int, 8>{}); return;
        case 7: run_bf(std::integral_constant<int, 7>{}); return;
        case 6: run_bf(std::integral_constant<int, 6>{}); return;
        case 5: run_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_bf(std::integral_constant<int, 3>{}); return;
        default: run_bf(std::integral_constant<int, 2>{}); return;
    }
}
#endif

// 4 rows x B (1..8) tokens PackedQ4_0 x PreQ8_0_32:
// Uses ARMv8.6 i8mm SMMLA (zero-spill split 2-row microkernel!) or DOTPROD 1-pass B=2..8!
inline void dot_packed_q4_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * __restrict t,
                                      const PreQ8_0_32 * const * pys) {
    if (B == 1) {
        dot_packed_q4_0_pre_4r(nb, dsts[0] + row_off, t, pys[0]);
        return;
    }
    const uint8x16_t m4b = vdupq_n_u8(0x0F);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto run_i8mm_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        constexpr int NP = (BF + 1) / 2;
        float32x4_t acc[BF];
        for (int b = 0; b < BF; ++b) acc[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 8 < nb) prefetch_strm(t + i + 8);
            int32x4_t c01[NP];
            {
                const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
                const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
                const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
                const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
                const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                const int8x16_t a0 = pack2_lo(w0l, w1l), a1 = pack2_hi(w0l, w1l);
                const int8x16_t a2 = pack2_lo(w0h, w1h), a3 = pack2_hi(w0h, w1h);
                for (int k = 0; k < NP; ++k) {
                    const int p0 = 2 * k;
                    const PreQ8_0_32 & pa = pys[p0][i];
                    const PreQ8_0_32 & pb = pys[(p0 + 1 < BF) ? p0 + 1 : p0][i];
                    const int8x16_t yal = vld1q_s8(pa.qs), yah = vld1q_s8(pa.qs + 16);
                    const int8x16_t ybl = vld1q_s8(pb.qs), ybh = vld1q_s8(pb.qs + 16);
                    int32x4_t c = vmmlaq_s32(vdupq_n_s32(0), a0, pack2_lo(yal, ybl));
                    c = vmmlaq_s32(c, a1, pack2_hi(yal, ybl));
                    c = vmmlaq_s32(c, a2, pack2_lo(yah, ybh));
                    c01[k] = vmmlaq_s32(c, a3, pack2_hi(yah, ybh));
                }
            }
            {
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
                const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
                const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);
                const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
                const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
                const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
                const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));
                const int8x16_t a0 = pack2_lo(w2l, w3l), a1 = pack2_hi(w2l, w3l);
                const int8x16_t a2 = pack2_lo(w2h, w3h), a3 = pack2_hi(w2h, w3h);
                for (int k = 0; k < NP; ++k) {
                    const int p0 = 2 * k;
                    const bool wr2 = (p0 + 1 < BF);
                    const PreQ8_0_32 & pa = pys[p0][i];
                    const PreQ8_0_32 & pb = pys[wr2 ? p0 + 1 : p0][i];
                    const int8x16_t yal = vld1q_s8(pa.qs), yah = vld1q_s8(pa.qs + 16);
                    const int8x16_t ybl = vld1q_s8(pb.qs), ybh = vld1q_s8(pb.qs + 16);
                    int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), a0, pack2_lo(yal, ybl));
                    c23 = vmmlaq_s32(c23, a1, pack2_hi(yal, ybl));
                    c23 = vmmlaq_s32(c23, a2, pack2_lo(yah, ybh));
                    c23 = vmmlaq_s32(c23, a3, pack2_hi(yah, ybh));
                    const int32x4_t sa = vsubq_s32(vuzp1q_s32(c01[k], c23), vdupq_n_s32(pa.sum8));
                    acc[p0] = vfmaq_f32(acc[p0], vcvtq_f32_s32(sa), vmulq_n_f32(vd, pa.dy));
                    if (wr2) {
                        const int32x4_t sb = vsubq_s32(vuzp2q_s32(c01[k], c23), vdupq_n_s32(pb.sum8));
                        acc[p0 + 1] = vfmaq_f32(acc[p0 + 1], vcvtq_f32_s32(sb), vmulq_n_f32(vd, pb.dy));
                    }
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    };
    switch (B) {
        case 8: run_i8mm_bf(std::integral_constant<int, 8>{}); return;
        case 7: run_i8mm_bf(std::integral_constant<int, 7>{}); return;
        case 6: run_i8mm_bf(std::integral_constant<int, 6>{}); return;
        case 5: run_i8mm_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_i8mm_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_i8mm_bf(std::integral_constant<int, 3>{}); return;
        default: run_i8mm_bf(std::integral_constant<int, 2>{}); return;
    }
#else
    auto run_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t acc[BF];
        for (int b = 0; b < BF; ++b) acc[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 8 < nb) prefetch_strm(t + i + 8);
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

            for (int b = 0; b < BF; ++b) {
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
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    };
    switch (B) {
        case 8: run_bf(std::integral_constant<int, 8>{}); return;
        case 7: run_bf(std::integral_constant<int, 7>{}); return;
        case 6: run_bf(std::integral_constant<int, 6>{}); return;
        case 5: run_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_bf(std::integral_constant<int, 3>{}); return;
        default: run_bf(std::integral_constant<int, 2>{}); return;
    }
#endif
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
            if (i + 8 < nb) prefetch_strm(t + i + 8);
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

// 4 rows x B (1..4) tokens Q2_0 x PreQ8_0_64: unpacks each row's 2-bit planes ONCE + ARMv8.6 i8mm SMMLA (22-reg spill-free!)
template <bool Sym = false>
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
    auto finish_smmla = [](int32x4_t u, int32_t ysum) -> int32x4_t {
        if constexpr (Sym) return vsubq_s32(vshlq_n_s32(u, 1), vdupq_n_s32(ysum * 3));
        else               return vsubq_s32(u, vdupq_n_s32(ysum));
    };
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

            // Process lo (first 32 weights) then hi (second 32 weights) reusing 4 accumulators (22 NEON regs -> 0 stack spills!)
            auto run_half = [&](bool is_hi) {
                int32x4_t c01_01 = vdupq_n_s32(0), c23_01 = vdupq_n_s32(0);
                int32x4_t c01_23 = vdupq_n_s32(0), c23_23 = vdupq_n_s32(0);
                auto acc_p = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                    const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                    const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                    const int8x16_t y2 = vld1q_s8(pys[2][i].y[p]);
                    const int8x16_t y3 = vld1q_s8(py3[i].y[p]);
                    const int8x16_t a01 = is_hi ? pack2_hi(w0, w1) : pack2_lo(w0, w1);
                    const int8x16_t a23 = is_hi ? pack2_hi(w2, w3) : pack2_lo(w2, w3);
                    const int8x16_t b01 = is_hi ? pack2_hi(y0, y1) : pack2_lo(y0, y1);
                    const int8x16_t b23 = is_hi ? pack2_hi(y2, y3) : pack2_lo(y2, y3);
                    c01_01 = vmmlaq_s32(c01_01, a01, b01);
                    c23_01 = vmmlaq_s32(c23_01, a23, b01);
                    c01_23 = vmmlaq_s32(c01_23, a01, b23);
                    c23_23 = vmmlaq_s32(c23_23, a23, b23);
                };
                acc_p(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
                acc_p(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
                acc_p(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
                acc_p(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);
                const int h = is_hi ? 1 : 0;
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_01, c23_01), pys[0][i].ysum_pair[h])), vmulq_n_f32(vd, pys[0][i].dy_pair[h]));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_01, c23_01), pys[1][i].ysum_pair[h])), vmulq_n_f32(vd, pys[1][i].dy_pair[h]));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_23, c23_23), pys[2][i].ysum_pair[h])), vmulq_n_f32(vd, pys[2][i].dy_pair[h]));
                if (B == 4) {
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_23, c23_23), py3[i].ysum_pair[h])), vmulq_n_f32(vd, py3[i].dy_pair[h]));
                }
            };
            run_half(false);
            run_half(true);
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

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_lo, c23_lo), pys[0][i].ysum_pair[0])), vmulq_n_f32(vd, pys[0][i].dy_pair[0]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_hi, c23_hi), pys[0][i].ysum_pair[1])), vmulq_n_f32(vd, pys[0][i].dy_pair[1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_lo, c23_lo), pys[1][i].ysum_pair[0])), vmulq_n_f32(vd, pys[1][i].dy_pair[0]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_hi, c23_hi), pys[1][i].ysum_pair[1])), vmulq_n_f32(vd, pys[1][i].dy_pair[1]));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#endif

    auto run_q2_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t a01[BF], a23[BF];
        for (int b = 0; b < BF; ++b) { a01[b] = vdupq_n_f32(0); a23[b] = vdupq_n_f32(0); }

        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(xs[0] + i + 8); prefetch_l1(xs[1] + i + 8);
                prefetch_l1(xs[2] + i + 8); prefetch_l1(xs[3] + i + 8);
            }
            const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            const float32x4_t vd01 = vzip1q_f32(vd, vd);
            const float32x4_t vd23 = vzip2q_f32(vd, vd);

            {
                const uint8x16_t raw0 = vld1q_u8(xs[0][i].qs);
                const int8x16_t w00 = vreinterpretq_s8_u8(vandq_u8(raw0, m3));
                const int8x16_t w01 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw0, 2), m3));
                const int8x16_t w02 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw0, 4), m3));
                const int8x16_t w03 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 6));
                const uint8x16_t raw1 = vld1q_u8(xs[1][i].qs);
                const int8x16_t w10 = vreinterpretq_s8_u8(vandq_u8(raw1, m3));
                const int8x16_t w11 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw1, 2), m3));
                const int8x16_t w12 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw1, 4), m3));
                const int8x16_t w13 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 6));
                for (int b = 0; b < BF; ++b) {
                    const PreQ8_0_64 & py = pys[b][i];
                    const int8x16_t y0 = vld1q_s8(py.y[0]);
                    int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w00, y0);
                    int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w10, y0);
                    const int8x16_t y1 = vld1q_s8(py.y[1]);
                    p0 = vdotq_s32(p0, w01, y1); p1 = vdotq_s32(p1, w11, y1);
                    const int8x16_t y2 = vld1q_s8(py.y[2]);
                    p0 = vdotq_s32(p0, w02, y2); p1 = vdotq_s32(p1, w12, y2);
                    const int8x16_t y3 = vld1q_s8(py.y[3]);
                    p0 = vdotq_s32(p0, w03, y3); p1 = vdotq_s32(p1, w13, y3);
                    const int32x4_t ysp = vld1q_s32(py.ysum_pair);
                    const int32x4_t yoff = Sym ? vaddq_s32(ysp, vshlq_n_s32(ysp, 1)) : ysp;
                    const int32x4_t s01 = vpaddq_s32(p0, p1);
                    const int32x4_t p01 = Sym ? vsubq_s32(vshlq_n_s32(s01, 1), yoff) : vsubq_s32(s01, yoff);
                    a01[b] = vfmaq_f32(a01[b], vcvtq_f32_s32(p01), vmulq_f32(vd01, vld1q_f32(py.dy_pair)));
                }
            }
            {
                const uint8x16_t raw2 = vld1q_u8(xs[2][i].qs);
                const int8x16_t w20 = vreinterpretq_s8_u8(vandq_u8(raw2, m3));
                const int8x16_t w21 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw2, 2), m3));
                const int8x16_t w22 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw2, 4), m3));
                const int8x16_t w23 = vreinterpretq_s8_u8(vshrq_n_u8(raw2, 6));
                const uint8x16_t raw3 = vld1q_u8(xs[3][i].qs);
                const int8x16_t w30 = vreinterpretq_s8_u8(vandq_u8(raw3, m3));
                const int8x16_t w31 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw3, 2), m3));
                const int8x16_t w32 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw3, 4), m3));
                const int8x16_t w33 = vreinterpretq_s8_u8(vshrq_n_u8(raw3, 6));
                for (int b = 0; b < BF; ++b) {
                    const PreQ8_0_64 & py = pys[b][i];
                    const int8x16_t y0 = vld1q_s8(py.y[0]);
                    int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), w20, y0);
                    int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), w30, y0);
                    const int8x16_t y1 = vld1q_s8(py.y[1]);
                    p2 = vdotq_s32(p2, w21, y1); p3 = vdotq_s32(p3, w31, y1);
                    const int8x16_t y2 = vld1q_s8(py.y[2]);
                    p2 = vdotq_s32(p2, w22, y2); p3 = vdotq_s32(p3, w32, y2);
                    const int8x16_t y3 = vld1q_s8(py.y[3]);
                    p2 = vdotq_s32(p2, w23, y3); p3 = vdotq_s32(p3, w33, y3);
                    const int32x4_t ysp = vld1q_s32(py.ysum_pair);
                    const int32x4_t yoff = Sym ? vaddq_s32(ysp, vshlq_n_s32(ysp, 1)) : ysp;
                    const int32x4_t s23 = vpaddq_s32(p2, p3);
                    const int32x4_t p23 = Sym ? vsubq_s32(vshlq_n_s32(s23, 1), yoff) : vsubq_s32(s23, yoff);
                    a23[b] = vfmaq_f32(a23[b], vcvtq_f32_s32(p23), vmulq_f32(vd23, vld1q_f32(py.dy_pair)));
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, vpaddq_f32(a01[b], a23[b]));
    };
    if (B == 1) { dot_q2_0_pre_4r<Sym>(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, pys[0]); return; }
    switch (B) {
        case 5: run_q2_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_q2_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_q2_bf(std::integral_constant<int, 3>{}); return;
        default: run_q2_bf(std::integral_constant<int, 2>{}); return;
    }
}

// 4 rows x B (1..4) tokens PackedQ2_0 x PreQ8_0_64 (ARMv8.6 i8mm SMMLA 22-reg spill-free!)
template <bool Sym = false>
inline void dot_packed_q2_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * __restrict t,
                                      const PreQ8_0_64 * const * pys) {
    const uint8x16_t m3 = vdupq_n_u8(3);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto finish_smmla = [](int32x4_t u, int32_t ysum) -> int32x4_t {
        if constexpr (Sym) return vsubq_s32(vshlq_n_s32(u, 1), vdupq_n_s32(ysum * 3));
        else               return vsubq_s32(u, vdupq_n_s32(ysum));
    };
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
            if (i + 8 < nb) prefetch_strm(t + i + 8);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const uint8x16_t r0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t r1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t r2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t r3 = vld1q_u8(t[i].qs + 48);

            auto run_half = [&](bool is_hi) {
                int32x4_t c01_01 = vdupq_n_s32(0), c23_01 = vdupq_n_s32(0);
                int32x4_t c01_23 = vdupq_n_s32(0), c23_23 = vdupq_n_s32(0);
                auto acc_p = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                    const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                    const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                    const int8x16_t y2 = vld1q_s8(pys[2][i].y[p]);
                    const int8x16_t y3 = vld1q_s8(py3[i].y[p]);
                    const int8x16_t a01 = is_hi ? pack2_hi(w0, w1) : pack2_lo(w0, w1);
                    const int8x16_t a23 = is_hi ? pack2_hi(w2, w3) : pack2_lo(w2, w3);
                    const int8x16_t b01 = is_hi ? pack2_hi(y0, y1) : pack2_lo(y0, y1);
                    const int8x16_t b23 = is_hi ? pack2_hi(y2, y3) : pack2_lo(y2, y3);
                    c01_01 = vmmlaq_s32(c01_01, a01, b01);
                    c23_01 = vmmlaq_s32(c23_01, a23, b01);
                    c01_23 = vmmlaq_s32(c01_23, a01, b23);
                    c23_23 = vmmlaq_s32(c23_23, a23, b23);
                };
                acc_p(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
                acc_p(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
                acc_p(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
                acc_p(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);
                const int h = is_hi ? 1 : 0;
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_01, c23_01), pys[0][i].ysum_pair[h])), vmulq_n_f32(vd, pys[0][i].dy_pair[h]));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_01, c23_01), pys[1][i].ysum_pair[h])), vmulq_n_f32(vd, pys[1][i].dy_pair[h]));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_23, c23_23), pys[2][i].ysum_pair[h])), vmulq_n_f32(vd, pys[2][i].dy_pair[h]));
                if (B == 4) {
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_23, c23_23), py3[i].ysum_pair[h])), vmulq_n_f32(vd, py3[i].dy_pair[h]));
                }
            };
            run_half(false);
            run_half(true);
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
            if (i + 8 < nb) prefetch_strm(t + i + 8);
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

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_lo, c23_lo), pys[0][i].ysum_pair[0])), vmulq_n_f32(vd, pys[0][i].dy_pair[0]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_hi, c23_hi), pys[0][i].ysum_pair[1])), vmulq_n_f32(vd, pys[0][i].dy_pair[1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_lo, c23_lo), pys[1][i].ysum_pair[0])), vmulq_n_f32(vd, pys[1][i].dy_pair[0]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_hi, c23_hi), pys[1][i].ysum_pair[1])), vmulq_n_f32(vd, pys[1][i].dy_pair[1]));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#endif

    if (B == 1) { dot_packed_q2_0_pre_4r<Sym>(nb, dsts[0] + row_off, t, pys[0]); return; }
    auto run_pq2_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t a01[BF], a23[BF];
        for (int b = 0; b < BF; ++b) { a01[b] = vdupq_n_f32(0); a23[b] = vdupq_n_f32(0); }

        for (int i = 0; i < nb; ++i) {
            if (i + 8 < nb) prefetch_strm(t + i + 8);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const float32x4_t vd01 = vzip1q_f32(vd, vd);
            const float32x4_t vd23 = vzip2q_f32(vd, vd);

            {
                const uint8x16_t raw0 = vld1q_u8(t[i].qs +  0);
                const int8x16_t w00 = vreinterpretq_s8_u8(vandq_u8(raw0, m3));
                const int8x16_t w01 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw0, 2), m3));
                const int8x16_t w02 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw0, 4), m3));
                const int8x16_t w03 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 6));
                const uint8x16_t raw1 = vld1q_u8(t[i].qs + 16);
                const int8x16_t w10 = vreinterpretq_s8_u8(vandq_u8(raw1, m3));
                const int8x16_t w11 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw1, 2), m3));
                const int8x16_t w12 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw1, 4), m3));
                const int8x16_t w13 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 6));
                for (int b = 0; b < BF; ++b) {
                    const PreQ8_0_64 & py = pys[b][i];
                    const int8x16_t y0 = vld1q_s8(py.y[0]);
                    int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w00, y0);
                    int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w10, y0);
                    const int8x16_t y1 = vld1q_s8(py.y[1]);
                    p0 = vdotq_s32(p0, w01, y1); p1 = vdotq_s32(p1, w11, y1);
                    const int8x16_t y2 = vld1q_s8(py.y[2]);
                    p0 = vdotq_s32(p0, w02, y2); p1 = vdotq_s32(p1, w12, y2);
                    const int8x16_t y3 = vld1q_s8(py.y[3]);
                    p0 = vdotq_s32(p0, w03, y3); p1 = vdotq_s32(p1, w13, y3);
                    const int32x4_t ysp = vld1q_s32(py.ysum_pair);
                    const int32x4_t yoff = Sym ? vaddq_s32(ysp, vshlq_n_s32(ysp, 1)) : ysp;
                    const int32x4_t s01 = vpaddq_s32(p0, p1);
                    const int32x4_t p01 = Sym ? vsubq_s32(vshlq_n_s32(s01, 1), yoff) : vsubq_s32(s01, yoff);
                    a01[b] = vfmaq_f32(a01[b], vcvtq_f32_s32(p01), vmulq_f32(vd01, vld1q_f32(py.dy_pair)));
                }
            }
            {
                const uint8x16_t raw2 = vld1q_u8(t[i].qs + 32);
                const int8x16_t w20 = vreinterpretq_s8_u8(vandq_u8(raw2, m3));
                const int8x16_t w21 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw2, 2), m3));
                const int8x16_t w22 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw2, 4), m3));
                const int8x16_t w23 = vreinterpretq_s8_u8(vshrq_n_u8(raw2, 6));
                const uint8x16_t raw3 = vld1q_u8(t[i].qs + 48);
                const int8x16_t w30 = vreinterpretq_s8_u8(vandq_u8(raw3, m3));
                const int8x16_t w31 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw3, 2), m3));
                const int8x16_t w32 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw3, 4), m3));
                const int8x16_t w33 = vreinterpretq_s8_u8(vshrq_n_u8(raw3, 6));
                for (int b = 0; b < BF; ++b) {
                    const PreQ8_0_64 & py = pys[b][i];
                    const int8x16_t y0 = vld1q_s8(py.y[0]);
                    int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), w20, y0);
                    int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), w30, y0);
                    const int8x16_t y1 = vld1q_s8(py.y[1]);
                    p2 = vdotq_s32(p2, w21, y1); p3 = vdotq_s32(p3, w31, y1);
                    const int8x16_t y2 = vld1q_s8(py.y[2]);
                    p2 = vdotq_s32(p2, w22, y2); p3 = vdotq_s32(p3, w32, y2);
                    const int8x16_t y3 = vld1q_s8(py.y[3]);
                    p2 = vdotq_s32(p2, w23, y3); p3 = vdotq_s32(p3, w33, y3);
                    const int32x4_t ysp = vld1q_s32(py.ysum_pair);
                    const int32x4_t yoff = Sym ? vaddq_s32(ysp, vshlq_n_s32(ysp, 1)) : ysp;
                    const int32x4_t s23 = vpaddq_s32(p2, p3);
                    const int32x4_t p23 = Sym ? vsubq_s32(vshlq_n_s32(s23, 1), yoff) : vsubq_s32(s23, yoff);
                    a23[b] = vfmaq_f32(a23[b], vcvtq_f32_s32(p23), vmulq_f32(vd23, vld1q_f32(py.dy_pair)));
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, vpaddq_f32(a01[b], a23[b]));
    };
    switch (B) {
        case 5: run_pq2_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_pq2_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_pq2_bf(std::integral_constant<int, 3>{}); return;
        default: run_pq2_bf(std::integral_constant<int, 2>{}); return;
    }
}

#else
inline void dot_packed_q4_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * t, const PreQ8_0_32 * const * pys) {
#if defined(__AVX2__) && defined(__FMA__)
    if (B == 1) {
        dot_packed_q4_0_pre_4r(nb, dsts[0] + row_off, t, pys[0]);
        return;
    }
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    auto run_avx = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        __m128 acc[BF];
        for (int b = 0; b < BF; ++b) acc[b] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                _mm_prefetch(reinterpret_cast<const char *>(t + i + 8), _MM_HINT_T0);
            }
            const __m128 vd = _mm_set_ps(fp16_to_fp32(t[i].d[3]), fp16_to_fp32(t[i].d[2]),
                                         fp16_to_fp32(t[i].d[1]), fp16_to_fp32(t[i].d[0]));
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs +  0));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + 16));
            const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + 32));
            const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + 48));
            const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m4b), _mm_and_si128(r0, m4b));
            const __m256i q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), m4b), _mm_and_si128(r1, m4b));
            const __m256i q2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r2, 4), m4b), _mm_and_si128(r2, m4b));
            const __m256i q3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r3, 4), m4b), _mm_and_si128(r3, m4b));
            for (int b = 0; b < BF; ++b) {
                const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pys[b][i].qs));
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, yv), ones16);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, yv), ones16);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, yv), ones16);
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, yv), ones16);
                const __m128i s4 = _mm_sub_epi32(avx2_hsum4_epi32(p0, p1, p2, p3), _mm_set1_epi32(pys[b][i].sum8));
                acc[b] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(vd, _mm_set1_ps(pys[b][i].dy)), acc[b]);
            }
        }
        for (int b = 0; b < BF; ++b) _mm_storeu_ps(dsts[b] + row_off, acc[b]);
    };
    switch (B) {
        case 8: run_avx(std::integral_constant<int, 8>{}); return;
        case 7: run_avx(std::integral_constant<int, 7>{}); return;
        case 6: run_avx(std::integral_constant<int, 6>{}); return;
        case 5: run_avx(std::integral_constant<int, 5>{}); return;
        case 4: run_avx(std::integral_constant<int, 4>{}); return;
        case 3: run_avx(std::integral_constant<int, 3>{}); return;
        default: run_avx(std::integral_constant<int, 2>{}); return;
    }
#else
    for (int b = 0; b < B; ++b) dot_packed_q4_0_pre_4r(nb, dsts[b] + row_off, t, pys[b]);
#endif
}
inline void dot_packed_q4_0_q8_0_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                       const TileQ4_0_4r * t, const BlockQ8_0 * const * ys) {
    for (int b = 0; b < B; ++b) dot_packed_q4_0_q8_0_4r(nb, dsts[b] + row_off, t, ys[b]);
}
template <bool Sym = false>
inline void dot_q2_0_pre_4r_bn(int n, int B, float * const * dsts, int row_off,
                               const void * vx0, const void * vx1, const void * vx2, const void * vx3,
                               const PreQ8_0_64 * const * pys) {
#if defined(__AVX2__) && defined(__FMA__)
    if (B == 1) {
        dot_q2_0_pre_4r<Sym>(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, pys[0]);
        return;
    }
    const BlockQ2_0 * xs[4] = {
        static_cast<const BlockQ2_0 *>(vx0), static_cast<const BlockQ2_0 *>(vx1),
        static_cast<const BlockQ2_0 *>(vx2), static_cast<const BlockQ2_0 *>(vx3)
    };
    const int nb = n / 64;
    const __m128i m3 = _mm_set1_epi8(3);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = 0; r < 4; ++r) {
        const BlockQ2_0 * xr = xs[r];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) _mm_prefetch(reinterpret_cast<const char *>(xr + i + 8), _MM_HINT_T0);
            const float dx = fp16_to_fp32(xr[i].d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xr[i].qs));
            const __m128i w0 = _mm_and_si128(raw, m3);
            const __m128i w1 = _mm_and_si128(_mm_srli_epi16(raw, 2), m3);
            const __m128i w2 = _mm_and_si128(_mm_srli_epi16(raw, 4), m3);
            const __m128i w3 = _mm_and_si128(_mm_srli_epi16(raw, 6), m3);
            const __m256i w01 = _mm256_set_m128i(w1, w0);
            const __m256i w23 = _mm256_set_m128i(w3, w2);
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                const __m256i p01v = _mm256_maddubs_epi16(w01, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py.y[0])));
                const __m256i p23v = _mm256_maddubs_epi16(w23, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py.y[2])));
                const __m256i s32  = _mm256_madd_epi16(_mm256_add_epi16(p01v, p23v), ones16);
                const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
                const __m128i pair = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
                const int32_t p01  = _mm_cvtsi128_si32(pair);
                const int32_t p23  = _mm_extract_epi32(pair, 2);
                if constexpr (Sym) {
                    acc[b] += static_cast<float>(2 * p01 - 3 * py.ysum_pair[0]) * (dx * py.dy_pair[0])
                            + static_cast<float>(2 * p23 - 3 * py.ysum_pair[1]) * (dx * py.dy_pair[1]);
                } else {
                    acc[b] += static_cast<float>(p01 - py.ysum_pair[0]) * (dx * py.dy_pair[0])
                            + static_cast<float>(p23 - py.ysum_pair[1]) * (dx * py.dy_pair[1]);
                }
            }
        }
        for (int b = 0; b < B; ++b) dsts[b][row_off + r] = acc[b];
    }
#else
    for (int b = 0; b < B; ++b) dot_q2_0_pre_4r<Sym>(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, pys[b]);
#endif
}
template <bool Sym = false>
inline void dot_packed_q2_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * t, const PreQ8_0_64 * const * pys) {
#if defined(__AVX2__) && defined(__FMA__)
    if (B == 1) {
        dot_packed_q2_0_pre_4r<Sym>(nb, dsts[0] + row_off, t, pys[0]);
        return;
    }
    const __m128i m3 = _mm_set1_epi8(3);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4][4] = {};
    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) _mm_prefetch(reinterpret_cast<const char *>(t + i + 6), _MM_HINT_T0);
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(t[i].d[r]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + r * 16));
            const __m128i w0 = _mm_and_si128(raw, m3);
            const __m128i w1 = _mm_and_si128(_mm_srli_epi16(raw, 2), m3);
            const __m128i w2 = _mm_and_si128(_mm_srli_epi16(raw, 4), m3);
            const __m128i w3 = _mm_and_si128(_mm_srli_epi16(raw, 6), m3);
            const __m256i w01 = _mm256_set_m128i(w1, w0);
            const __m256i w23 = _mm256_set_m128i(w3, w2);
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                const __m256i p01v = _mm256_maddubs_epi16(w01, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py.y[0])));
                const __m256i p23v = _mm256_maddubs_epi16(w23, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py.y[2])));
                const __m256i s32  = _mm256_madd_epi16(_mm256_add_epi16(p01v, p23v), ones16);
                const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
                const __m128i pair = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
                const int32_t p01  = _mm_cvtsi128_si32(pair);
                const int32_t p23  = _mm_extract_epi32(pair, 2);
                if constexpr (Sym) {
                    acc[b][r] += static_cast<float>(2 * p01 - 3 * py.ysum_pair[0]) * (dx * py.dy_pair[0])
                               + static_cast<float>(2 * p23 - 3 * py.ysum_pair[1]) * (dx * py.dy_pair[1]);
                } else {
                    acc[b][r] += static_cast<float>(p01 - py.ysum_pair[0]) * (dx * py.dy_pair[0])
                               + static_cast<float>(p23 - py.ysum_pair[1]) * (dx * py.dy_pair[1]);
                }
            }
        }
    }
    for (int b = 0; b < B; ++b)
        for (int r = 0; r < 4; ++r) dsts[b][row_off + r] = acc[b][r];
#else
    for (int b = 0; b < B; ++b) dot_packed_q2_0_pre_4r<Sym>(nb, dsts[b] + row_off, t, pys[b]);
#endif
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
    if (B > 32) {
        for (int bt0 = 0; bt0 < B; bt0 += 32) {
            matvec_packed_q4_0_pre_batch(m, r0, r1, pys + bt0, std::min(32, B - bt0), dsts + bt0);
        }
        return;
    }
    int r = r0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    // Pre-pack activation pairs ONCE per [r0, r1) row-slice (eliminates 16x redundant vtrn on y inside i8mm loop!)
    const int bstep = (B <= 8) ? B : 4;
    if (r1 - r0 >= 8) {
        static thread_local std::vector<PreQ8_0_32_Pair> tl_pairs;
        const int max_np = (bstep + 1) / 2;
        if (static_cast<int>(tl_pairs.size()) < max_np * m.nb) {
            tl_pairs.resize(static_cast<size_t>(max_np) * m.nb);
        }
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            if (bn == 1) {
                matvec_packed_q4_0_pre(m, r0, r1, pys[b0], dsts[b0]);
                continue;
            }
            const int np = (bn + 1) / 2;
            const PreQ8_0_32_Pair * pptr[4] = {};
            for (int k = 0; k < np; ++k) {
                PreQ8_0_32_Pair * dst_p = tl_pairs.data() + static_cast<size_t>(k) * m.nb;
                const int p0 = b0 + 2 * k;
                const int p1 = (2 * k + 1 < bn) ? (p0 + 1) : p0;
                pack_pre32_pair_i8mm(m.nb, pys[p0], pys[p1], dst_p);
                pptr[k] = dst_p;
            }
            int rr = r0;
            for (; rr + 3 < r1; rr += 4) {
                const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(rr / 4) * m.nb;
                dot_packed_q4_0_pre_4r_bn_i8mm_pairs(m.nb, bn, dsts + b0, rr, t, pptr);
            }
            if (rr < r1) {
                const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(rr / 4) * m.nb;
                float tmp[8][4];
                float * tptrs[8] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7] };
                dot_packed_q4_0_pre_4r_bn_i8mm_pairs(m.nb, bn, tptrs, 0, t, pptr);
                for (int b = 0; b < bn; ++b)
                    for (int j = 0; rr + j < r1; ++j) dsts[b0 + b][rr + j] = tmp[b][j];
            }
        }
        return;
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int bstep = (B <= 8) ? B : 4;
#elif defined(__AVX2__) && defined(__FMA__)
    const int bstep = (B <= 8) ? B : 8;
#else
    const int bstep = 4;
#endif
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            dot_packed_q4_0_pre_4r_bn(m.nb, bn, dsts + b0, r, t, pys + b0);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            float tmp[8][4];
            float * tptrs[8] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7] };
            dot_packed_q4_0_pre_4r_bn(m.nb, bn, tptrs, 0, t, pys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
// Zero-overhead hoisted-pair dispatcher: pair_ptrs[k] packs (pys[2*k], pys[min(2*k+1, B-1)]) ONCE before parallel_steal!
inline void matvec_packed_q4_0_pre_batch_pairs(const PackedQ4_0 & m, int r0, int r1,
                                               const PreQ8_0_32 * const * pys,
                                               const PreQ8_0_32_Pair * const * pair_ptrs,
                                               int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q4_0_pre(m, r0, r1, pys[0], dsts[0]);
        return;
    }
    if (B > 32) {
        for (int bt0 = 0; bt0 < B; bt0 += 32) {
            matvec_packed_q4_0_pre_batch_pairs(m, r0, r1, pys + bt0, pair_ptrs + (bt0 / 2),
                                               std::min(32, B - bt0), dsts + bt0);
        }
        return;
    }
    const int bstep = (B <= 8) ? B : 8;
    for (int rb = r0; rb < r1; rb += 64) {
        const int re = std::min(r1, rb + 64);
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            if (bn == 1) {
                matvec_packed_q4_0_pre(m, rb, re, pys[b0], dsts[b0]);
                continue;
            }
            const PreQ8_0_32_Pair * const * pptr = pair_ptrs + (b0 / 2);
            int rr = rb;
            for (; rr + 3 < re; rr += 4) {
                const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(rr / 4) * m.nb;
                dot_packed_q4_0_pre_4r_bn_i8mm_pairs(m.nb, bn, dsts + b0, rr, t, pptr);
            }
            if (rr < re) {
                const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(rr / 4) * m.nb;
                float tmp[8][4];
                float * tptrs[8] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7] };
                dot_packed_q4_0_pre_4r_bn_i8mm_pairs(m.nb, bn, tptrs, 0, t, pptr);
                for (int b = 0; b < bn; ++b)
                    for (int j = 0; rr + j < re; ++j) dsts[b0 + b][rr + j] = tmp[b][j];
            }
        }
    }
}
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
// Contiguous block-interleaved dispatcher for DOTPROD (Pi 5, B>=2 chunked in L1/L2-hot 64-row strips x <=8 tokens!)
inline void matvec_packed_q4_0_pre_batch_blk(const PackedQ4_0 & m, int r0, int r1,
                                             const PreQ8_0_32 * const * pys,
                                             const PreQ8_0_32 * ys_blk, int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q4_0_pre(m, r0, r1, pys[0], dsts[0]);
        return;
    }
    if (!ys_blk) {
        matvec_packed_q4_0_pre_batch(m, r0, r1, pys, B, dsts);
        return;
    }
    if (B <= 8) {
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
            dot_packed_q4_0_pre_4r_bn_blk(m.nb, B, dsts, r, t, ys_blk);
        }
        if (r < r1) {
            const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
            float tmp[8][4];
            float * tptrs[8] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7] };
            dot_packed_q4_0_pre_4r_bn_blk(m.nb, B, tptrs, 0, t, ys_blk);
            for (int b = 0; b < B; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b][r + j] = tmp[b][j];
        }
        return;
    }
    for (int rb = r0; rb < r1; rb += 64) {
        const int re = std::min(r1, rb + 64);
        for (int b0 = 0; b0 < B; b0 += 8) {
            const int bn = std::min(8, B - b0);
            if (bn == 1) {
                matvec_packed_q4_0_pre(m, rb, re, pys[b0], dsts[b0]);
                continue;
            }
            const PreQ8_0_32 * yblk = ys_blk + static_cast<size_t>(b0) * m.nb;
            int r = rb;
            for (; r + 3 < re; r += 4) {
                const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
                dot_packed_q4_0_pre_4r_bn_blk(m.nb, bn, dsts + b0, r, t, yblk);
            }
            if (r < re) {
                const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
                float tmp[8][4];
                float * tptrs[8] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7] };
                dot_packed_q4_0_pre_4r_bn_blk(m.nb, bn, tptrs, 0, t, yblk);
                for (int b = 0; b < bn; ++b)
                    for (int j = 0; r + j < re; ++j) dsts[b0 + b][r + j] = tmp[b][j];
            }
        }
    }
}
#endif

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

template <bool Sym>
inline void matvec_packed_q2_0_pre_batch_impl(const PackedQ4_0 & m, int r0, int r1,
                                              const PreQ8_0_64 * const * pys, int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q2_0_pre(m, r0, r1, pys[0], dsts[0], Sym);
        return;
    }
    int r = r0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
    const int bstep = (B == 5) ? 5 : 4;
#else
    const int bstep = 4;
#endif
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            dot_packed_q2_0_pre_4r_bn<Sym>(m.nb, bn, dsts + b0, r, t, pys + b0);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            float tmp[5][4];
            float * tptrs[5] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4] };
            dot_packed_q2_0_pre_4r_bn<Sym>(m.nb, bn, tptrs, 0, t, pys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

inline void matvec_packed_q2_0_pre_batch(const PackedQ4_0 & m, int r0, int r1,
                                         const PreQ8_0_64 * const * pys, int B, float * const * dsts,
                                         bool q2_sym = false) {
    if (q2_sym) matvec_packed_q2_0_pre_batch_impl<true>(m, r0, r1, pys, B, dsts);
    else        matvec_packed_q2_0_pre_batch_impl<false>(m, r0, r1, pys, B, dsts);
}

template <bool Sym>
inline void matvec_q2_0_pre_batch_impl(const uint8_t * base, size_t row_stride, int k,
                                       int r0, int r1, const PreQ8_0_64 * const * pys, int B,
                                       float * const * dsts) {
    if (B == 1) {
        matvec_q2_0_pre(base, row_stride, k, r0, r1, pys[0], dsts[0], Sym);
        return;
    }
    if (B > 32) {
        for (int bt0 = 0; bt0 < B; bt0 += 32) {
            matvec_q2_0_pre_batch_impl<Sym>(base, row_stride, k, r0, r1, pys + bt0, std::min(32, B - bt0), dsts + bt0);
        }
        return;
    }
    int r = r0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
    const int bstep = (B == 5) ? 5 : 4;
#else
    const int bstep = 4;
#endif
    for (; r + 3 < r1; r += 4) {
        const uint8_t * p = base + r * row_stride;
        if (r + 7 < r1) {
            prefetch_l1(p + 4 * row_stride);
            prefetch_l1(p + 5 * row_stride);
            prefetch_l1(p + 6 * row_stride);
            prefetch_l1(p + 7 * row_stride);
        }
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            dot_q2_0_pre_4r_bn<Sym>(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0);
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
            dot_q2_0_pre_4r_bn<Sym>(k, bn, tptrs, 0, p0, p1, p2, p3, pys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

inline void matvec_q2_0_pre_batch(const uint8_t * base, size_t row_stride, int k,
                                  int r0, int r1, const PreQ8_0_64 * const * pys, int B,
                                  float * const * dsts, bool q2_sym = false) {
    if (q2_sym) matvec_q2_0_pre_batch_impl<true>(base, row_stride, k, r0, r1, pys, B, dsts);
    else        matvec_q2_0_pre_batch_impl<false>(base, row_stride, k, r0, r1, pys, B, dsts);
}

// Wave 15: 4 rows x B (1..4) tokens SIMD 2D-VQ16 x PreQ8_0_64 (ARMv8.6 i8mm SMMLA / NEON SDOT / AVX2!)
inline void dot_q2_0_vq16_pre_4r_bn(int n, int B, float * const * dsts, int row_off,
                                    const void * vx0, const void * vx1,
                                    const void * vx2, const void * vx3,
                                    const PreQ8_0_64 * const * pys) {
    if (B == 1) {
        dot_q2_0_vq16_pre_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, pys[0]);
        return;
    }
    const BlockQ2_0 * xs[4] = {
        static_cast<const BlockQ2_0 *>(vx0), static_cast<const BlockQ2_0 *>(vx1),
        static_cast<const BlockQ2_0 *>(vx2), static_cast<const BlockQ2_0 *>(vx3)
    };
    const int nb = n / 64;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t cx = vld1q_s8(kVq16CxI8);
    const int8x16_t cy = vld1q_s8(kVq16CyI8);
    const float32x4_t inv_sc = vdupq_n_f32(kVq16InvI8Scale);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    if (B >= 3) {
        const PreQ8_0_64 * py3 = (B == 4) ? pys[3] : pys[2];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(xs[0] + i + 8); prefetch_l1(xs[1] + i + 8);
                prefetch_l1(xs[2] + i + 8); prefetch_l1(xs[3] + i + 8);
            }
            const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            const uint8x16_t r0 = vld1q_u8(xs[0][i].qs), r1 = vld1q_u8(xs[1][i].qs);
            const uint8x16_t r2 = vld1q_u8(xs[2][i].qs), r3 = vld1q_u8(xs[3][i].qs);
            const uint8x16_t lo0 = vandq_u8(r0, m0f), lo1 = vandq_u8(r1, m0f);
            const uint8x16_t lo2 = vandq_u8(r2, m0f), lo3 = vandq_u8(r3, m0f);
            const uint8x16_t hi0 = vshrq_n_u8(r0, 4), hi1 = vshrq_n_u8(r1, 4);
            const uint8x16_t hi2 = vshrq_n_u8(r2, 4), hi3 = vshrq_n_u8(r3, 4);

            auto run_half = [&](bool is_hi) {
                int32x4_t c01_01 = vdupq_n_s32(0), c23_01 = vdupq_n_s32(0);
                int32x4_t c01_23 = vdupq_n_s32(0), c23_23 = vdupq_n_s32(0);
                auto acc_p = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                    const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                    const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                    const int8x16_t y2 = vld1q_s8(pys[2][i].y[p]);
                    const int8x16_t y3 = vld1q_s8(py3[i].y[p]);
                    const int8x16_t a01 = is_hi ? pack2_hi(w0, w1) : pack2_lo(w0, w1);
                    const int8x16_t a23 = is_hi ? pack2_hi(w2, w3) : pack2_lo(w2, w3);
                    const int8x16_t b01 = is_hi ? pack2_hi(y0, y1) : pack2_lo(y0, y1);
                    const int8x16_t b23 = is_hi ? pack2_hi(y2, y3) : pack2_lo(y2, y3);
                    c01_01 = vmmlaq_s32(c01_01, a01, b01);
                    c23_01 = vmmlaq_s32(c23_01, a23, b01);
                    c01_23 = vmmlaq_s32(c01_23, a01, b23);
                    c23_23 = vmmlaq_s32(c23_23, a23, b23);
                };
                acc_p(vqtbl1q_s8(cx, lo0), vqtbl1q_s8(cx, lo1), vqtbl1q_s8(cx, lo2), vqtbl1q_s8(cx, lo3), 0);
                acc_p(vqtbl1q_s8(cy, lo0), vqtbl1q_s8(cy, lo1), vqtbl1q_s8(cy, lo2), vqtbl1q_s8(cy, lo3), 1);
                acc_p(vqtbl1q_s8(cx, hi0), vqtbl1q_s8(cx, hi1), vqtbl1q_s8(cx, hi2), vqtbl1q_s8(cx, hi3), 2);
                acc_p(vqtbl1q_s8(cy, hi0), vqtbl1q_s8(cy, hi1), vqtbl1q_s8(cy, hi2), vqtbl1q_s8(cy, hi3), 3);
                const int h = is_hi ? 1 : 0;
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01_01, c23_01)), vmulq_n_f32(vd, pys[0][i].dy_pair[h]));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01_01, c23_01)), vmulq_n_f32(vd, pys[1][i].dy_pair[h]));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vuzp1q_s32(c01_23, c23_23)), vmulq_n_f32(vd, pys[2][i].dy_pair[h]));
                if (B == 4) {
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vuzp2q_s32(c01_23, c23_23)), vmulq_n_f32(vd, py3[i].dy_pair[h]));
                }
            };
            run_half(false);
            run_half(true);
        }
        vst1q_f32(dsts[0] + row_off, vmulq_f32(acc0, inv_sc));
        vst1q_f32(dsts[1] + row_off, vmulq_f32(acc1, inv_sc));
        vst1q_f32(dsts[2] + row_off, vmulq_f32(acc2, inv_sc));
        if (B == 4) vst1q_f32(dsts[3] + row_off, vmulq_f32(acc3, inv_sc));
        return;
    } else if (B == 2) {
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(xs[0] + i + 8); prefetch_l1(xs[1] + i + 8);
                prefetch_l1(xs[2] + i + 8); prefetch_l1(xs[3] + i + 8);
            }
            const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            const uint8x16_t r0 = vld1q_u8(xs[0][i].qs), r1 = vld1q_u8(xs[1][i].qs);
            const uint8x16_t r2 = vld1q_u8(xs[2][i].qs), r3 = vld1q_u8(xs[3][i].qs);
            const uint8x16_t lo0 = vandq_u8(r0, m0f), lo1 = vandq_u8(r1, m0f);
            const uint8x16_t lo2 = vandq_u8(r2, m0f), lo3 = vandq_u8(r3, m0f);
            const uint8x16_t hi0 = vshrq_n_u8(r0, 4), hi1 = vshrq_n_u8(r1, 4);
            const uint8x16_t hi2 = vshrq_n_u8(r2, 4), hi3 = vshrq_n_u8(r3, 4);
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
            acc_plane(vqtbl1q_s8(cx, lo0), vqtbl1q_s8(cx, lo1), vqtbl1q_s8(cx, lo2), vqtbl1q_s8(cx, lo3), 0);
            acc_plane(vqtbl1q_s8(cy, lo0), vqtbl1q_s8(cy, lo1), vqtbl1q_s8(cy, lo2), vqtbl1q_s8(cy, lo3), 1);
            acc_plane(vqtbl1q_s8(cx, hi0), vqtbl1q_s8(cx, hi1), vqtbl1q_s8(cx, hi2), vqtbl1q_s8(cx, hi3), 2);
            acc_plane(vqtbl1q_s8(cy, hi0), vqtbl1q_s8(cy, hi1), vqtbl1q_s8(cy, hi2), vqtbl1q_s8(cy, hi3), 3);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01_lo, c23_lo)), vmulq_n_f32(vd, pys[0][i].dy_pair[0]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01_hi, c23_hi)), vmulq_n_f32(vd, pys[0][i].dy_pair[1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01_lo, c23_lo)), vmulq_n_f32(vd, pys[1][i].dy_pair[0]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01_hi, c23_hi)), vmulq_n_f32(vd, pys[1][i].dy_pair[1]));
        }
        vst1q_f32(dsts[0] + row_off, vmulq_f32(acc0, inv_sc));
        vst1q_f32(dsts[1] + row_off, vmulq_f32(acc1, inv_sc));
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
        int32x4_t p_row[4][4];
        for (int r = 0; r < 4; ++r) {
            const uint8x16_t raw = vld1q_u8(xs[r][i].qs);
            const uint8x16_t lo = vandq_u8(raw, m0f);
            const uint8x16_t hi = vshrq_n_u8(raw, 4);
            const int8x16_t w0 = vqtbl1q_s8(cx, lo);
            const int8x16_t w1 = vqtbl1q_s8(cy, lo);
            const int8x16_t w2 = vqtbl1q_s8(cx, hi);
            const int8x16_t w3 = vqtbl1q_s8(cy, hi);
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(py.y[0]));
                p = vdotq_s32(p, w1, vld1q_s8(py.y[1]));
                p = vdotq_s32(p, w2, vld1q_s8(py.y[2]));
                p_row[r][b] = vdotq_s32(p, w3, vld1q_s8(py.y[3]));
            }
        }
        for (int b = 0; b < B; ++b) {
            const float32x4_t dyp = vld1q_f32(pys[b][i].dy_pair);
            a01[b] = vfmaq_f32(a01[b], vcvtq_f32_s32(vpaddq_s32(p_row[0][b], p_row[1][b])), vmulq_f32(vd01, dyp));
            a23[b] = vfmaq_f32(a23[b], vcvtq_f32_s32(vpaddq_s32(p_row[2][b], p_row[3][b])), vmulq_f32(vd23, dyp));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, vmulq_f32(vpaddq_f32(a01[b], a23[b]), inv_sc));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128i cx = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kVq16CxI8));
    const __m128i cy = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kVq16CyI8));
    for (int r = 0; r < 4; ++r) {
        const BlockQ2_0 * xr = xs[r];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) _mm_prefetch(reinterpret_cast<const char *>(xr + i + 8), _MM_HINT_T0);
            const float dx = fp16_to_fp32(xr[i].d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xr[i].qs));
            const __m128i lo = _mm_and_si128(raw, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
            const __m256i w01 = _mm256_set_m128i(_mm_shuffle_epi8(cy, lo), _mm_shuffle_epi8(cx, lo));
            const __m256i w23 = _mm256_set_m128i(_mm_shuffle_epi8(cy, hi), _mm_shuffle_epi8(cx, hi));
            const __m256i aw01 = _mm256_abs_epi8(w01);
            const __m256i aw23 = _mm256_abs_epi8(w23);
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                const __m256i y01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py.y[0]));
                const __m256i y23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py.y[2]));
                const __m256i p01v = _mm256_madd_epi16(_mm256_maddubs_epi16(aw01, _mm256_sign_epi8(y01, w01)), ones16);
                const __m256i p23v = _mm256_madd_epi16(_mm256_maddubs_epi16(aw23, _mm256_sign_epi8(y23, w23)), ones16);
                const __m256i s32  = _mm256_add_epi32(p01v, p23v);
                const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
                const __m128i pair = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
                const int32_t p01  = _mm_cvtsi128_si32(pair);
                const int32_t p23  = _mm_extract_epi32(pair, 2);
                acc[b] += static_cast<float>(p01) * (dx * py.dy_pair[0])
                        + static_cast<float>(p23) * (dx * py.dy_pair[1]);
            }
        }
        for (int b = 0; b < B; ++b) dsts[b][row_off + r] = acc[b] * kVq16InvI8Scale;
    }
#else
    for (int b = 0; b < B; ++b) dot_q2_0_vq16_pre_4r(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, pys[b]);
#endif
}

inline void matvec_q2_0_vq16_pre_batch(const uint8_t * base, size_t row_stride, int k,
                                       int r0, int r1, const PreQ8_0_64 * const * pys, int B,
                                       float * const * dsts) {
    if (B == 1) {
        matvec_q2_0_vq16_pre(base, row_stride, k, r0, r1, pys[0], dsts[0]);
        return;
    }
    if (B > 32) {
        for (int bt0 = 0; bt0 < B; bt0 += 32) {
            matvec_q2_0_vq16_pre_batch(base, row_stride, k, r0, r1, pys + bt0, std::min(32, B - bt0), dsts + bt0);
        }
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
            dot_q2_0_vq16_pre_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0);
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
            dot_q2_0_vq16_pre_4r_bn(k, bn, tptrs, 0, p0, p1, p2, p3, pys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

// ============================================================================
// Tarkh v7.0: Batched 4-Row x B (1..4) Tokens 4D-VQ256 x BlockQ8_0
// Unpacks 4D-VQ256 1 KB LUT ONCE per row and reuses across all B tokens!
// ============================================================================
inline void dot_q2_0_vq256_4d_q8_4r_bn(int n, int B, float * const * dsts, int row_off,
                                       const void * vx0, const void * vx1,
                                       const void * vx2, const void * vx3,
                                       const BlockQ8_0 * const * ys) {
    if (B == 1) {
        dot_q2_0_vq256_4d_q8_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    const BlockQ2_0 * xs[4] = {
        static_cast<const BlockQ2_0 *>(vx0), static_cast<const BlockQ2_0 *>(vx1),
        static_cast<const BlockQ2_0 *>(vx2), static_cast<const BlockQ2_0 *>(vx3)
    };
    const int nb = n / 64;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const float32x4_t inv_sc = vdupq_n_f32(kVq256_4D_InvI8Scale);
    float32x4_t a01[4], a23[4];
    for (int b = 0; b < B; ++b) {
        a01[b] = vdupq_n_f32(0);
        a23[b] = vdupq_n_f32(0);
    }
    for (int i = 0; i < nb; ++i) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_l1(xs[0] + i + 8); prefetch_l1(xs[1] + i + 8);
            prefetch_l1(xs[2] + i + 8); prefetch_l1(xs[3] + i + 8);
        }
        const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const float32x4_t vd01 = vzip1q_f32(vd, vd);
        const float32x4_t vd23 = vzip2q_f32(vd, vd);

        int8x16_t y0_lo[4], y0_hi[4], y1_lo[4], y1_hi[4];
        float32x4_t dyp[4];
        for (int b = 0; b < B; ++b) {
            const BlockQ8_0 & yb0 = ys[b][2 * i + 0];
            const BlockQ8_0 & yb1 = ys[b][2 * i + 1];
            y0_lo[b] = vld1q_s8(yb0.qs);
            y0_hi[b] = vld1q_s8(yb0.qs + 16);
            y1_lo[b] = vld1q_s8(yb1.qs);
            y1_hi[b] = vld1q_s8(yb1.qs + 16);
            const float dy0 = fp16_to_fp32(yb0.d);
            const float dy1 = fp16_to_fp32(yb1.d);
            const float darr[4] = { dy0, dy1, dy0, dy1 };
            dyp[b] = vld1q_f32(darr);
        }

        int32x4_t p_row[4][4];
        const uint32_t * __restrict ulut = reinterpret_cast<const uint32_t *>(kVq256_4D_I8);
        for (int r = 0; r < 4; ++r) {
            const uint8_t * qs = xs[r][i].qs;
            uint64_t qlo, qhi;
            std::memcpy(&qlo, qs, 8);
            std::memcpy(&qhi, qs + 8, 8);
            const uint64_t a0 = uint64_t(ulut[qlo & 255u])         | (uint64_t(ulut[(qlo >>  8) & 255u]) << 32);
            const uint64_t a1 = uint64_t(ulut[(qlo >> 16) & 255u]) | (uint64_t(ulut[(qlo >> 24) & 255u]) << 32);
            const uint64_t a2 = uint64_t(ulut[(qlo >> 32) & 255u]) | (uint64_t(ulut[(qlo >> 40) & 255u]) << 32);
            const uint64_t a3 = uint64_t(ulut[(qlo >> 48) & 255u]) | (uint64_t(ulut[ qlo >> 56        ]) << 32);
            const uint64_t b0 = uint64_t(ulut[qhi & 255u])         | (uint64_t(ulut[(qhi >>  8) & 255u]) << 32);
            const uint64_t b1 = uint64_t(ulut[(qhi >> 16) & 255u]) | (uint64_t(ulut[(qhi >> 24) & 255u]) << 32);
            const uint64_t b2 = uint64_t(ulut[(qhi >> 32) & 255u]) | (uint64_t(ulut[(qhi >> 40) & 255u]) << 32);
            const uint64_t b3 = uint64_t(ulut[(qhi >> 48) & 255u]) | (uint64_t(ulut[ qhi >> 56        ]) << 32);
            const int8x16_t w0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
            const int8x16_t w1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
            const int8x16_t w2 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(b0), vcreate_u64(b1)));
            const int8x16_t w3 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(b2), vcreate_u64(b3)));
            for (int b = 0; b < B; ++b) {
                int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w0, y0_lo[b]);
                p0           = vdotq_s32(p0,             w1, y0_hi[b]);
                int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w2, y1_lo[b]);
                p1           = vdotq_s32(p1,             w3, y1_hi[b]);
                p_row[r][b]  = vpaddq_s32(p0, p1);
            }
        }
        for (int b = 0; b < B; ++b) {
            a01[b] = vfmaq_f32(a01[b], vcvtq_f32_s32(vpaddq_s32(p_row[0][b], p_row[1][b])), vmulq_f32(vd01, dyp[b]));
            a23[b] = vfmaq_f32(a23[b], vcvtq_f32_s32(vpaddq_s32(p_row[2][b], p_row[3][b])), vmulq_f32(vd23, dyp[b]));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, vmulq_f32(vpaddq_f32(a01[b], a23[b]), inv_sc));
    }
#else
    for (int b = 0; b < B; ++b) {
        dot_q2_0_vq256_4d_q8_4r(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
    }
#endif
}

inline void dot_packed_q2_0_vq256_4d_q8_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                              const TileQ4_0_4r * __restrict t,
                                              const BlockQ8_0 * const * ys) {
    if (B == 1) {
        dot_packed_q2_0_vq256_4d_q8_4r(nb, dsts[0] + row_off, t, ys[0]);
        return;
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const float32x4_t inv_sc = vdupq_n_f32(kVq256_4D_InvI8Scale);
    float32x4_t a01[4], a23[4];
    for (int b = 0; b < B; ++b) {
        a01[b] = vdupq_n_f32(0);
        a23[b] = vdupq_n_f32(0);
    }
    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_l1(t + i + 6);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        const float32x4_t vd01 = vzip1q_f32(vd, vd);
        const float32x4_t vd23 = vzip2q_f32(vd, vd);
        int8x16_t y0_lo[4], y0_hi[4], y1_lo[4], y1_hi[4];
        float32x4_t dyp[4];
        for (int b = 0; b < B; ++b) {
            const BlockQ8_0 & yb0 = ys[b][2 * i + 0];
            const BlockQ8_0 & yb1 = ys[b][2 * i + 1];
            y0_lo[b] = vld1q_s8(yb0.qs);
            y0_hi[b] = vld1q_s8(yb0.qs + 16);
            y1_lo[b] = vld1q_s8(yb1.qs);
            y1_hi[b] = vld1q_s8(yb1.qs + 16);
            const float dy0 = fp16_to_fp32(yb0.d);
            const float dy1 = fp16_to_fp32(yb1.d);
            const float darr[4] = { dy0, dy1, dy0, dy1 };
            dyp[b] = vld1q_f32(darr);
        }
        int32x4_t p_row[4][4];
        const uint32_t * __restrict ulut = reinterpret_cast<const uint32_t *>(kVq256_4D_I8);
        for (int r = 0; r < 4; ++r) {
            const uint8_t * qs = t[i].qs + r * 16;
            uint64_t qlo, qhi;
            std::memcpy(&qlo, qs, 8);
            std::memcpy(&qhi, qs + 8, 8);
            const uint64_t a0 = uint64_t(ulut[qlo & 255u])         | (uint64_t(ulut[(qlo >>  8) & 255u]) << 32);
            const uint64_t a1 = uint64_t(ulut[(qlo >> 16) & 255u]) | (uint64_t(ulut[(qlo >> 24) & 255u]) << 32);
            const uint64_t a2 = uint64_t(ulut[(qlo >> 32) & 255u]) | (uint64_t(ulut[(qlo >> 40) & 255u]) << 32);
            const uint64_t a3 = uint64_t(ulut[(qlo >> 48) & 255u]) | (uint64_t(ulut[ qlo >> 56        ]) << 32);
            const uint64_t b0 = uint64_t(ulut[qhi & 255u])         | (uint64_t(ulut[(qhi >>  8) & 255u]) << 32);
            const uint64_t b1 = uint64_t(ulut[(qhi >> 16) & 255u]) | (uint64_t(ulut[(qhi >> 24) & 255u]) << 32);
            const uint64_t b2 = uint64_t(ulut[(qhi >> 32) & 255u]) | (uint64_t(ulut[(qhi >> 40) & 255u]) << 32);
            const uint64_t b3 = uint64_t(ulut[(qhi >> 48) & 255u]) | (uint64_t(ulut[ qhi >> 56        ]) << 32);
            const int8x16_t w0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
            const int8x16_t w1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
            const int8x16_t w2 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(b0), vcreate_u64(b1)));
            const int8x16_t w3 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(b2), vcreate_u64(b3)));
            for (int b = 0; b < B; ++b) {
                int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w0, y0_lo[b]);
                p0           = vdotq_s32(p0,             w1, y0_hi[b]);
                int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w2, y1_lo[b]);
                p1           = vdotq_s32(p1,             w3, y1_hi[b]);
                p_row[r][b]  = vpaddq_s32(p0, p1);
            }
        }
        for (int b = 0; b < B; ++b) {
            a01[b] = vfmaq_f32(a01[b], vcvtq_f32_s32(vpaddq_s32(p_row[0][b], p_row[1][b])), vmulq_f32(vd01, dyp[b]));
            a23[b] = vfmaq_f32(a23[b], vcvtq_f32_s32(vpaddq_s32(p_row[2][b], p_row[3][b])), vmulq_f32(vd23, dyp[b]));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, vmulq_f32(vpaddq_f32(a01[b], a23[b]), inv_sc));
    }
#else
    for (int b = 0; b < B; ++b) {
        dot_packed_q2_0_vq256_4d_q8_4r(nb, dsts[b] + row_off, t, ys[b]);
    }
#endif
}

inline void matvec_q2_0_vq256_4d_q8_batch(const uint8_t * base, size_t row_stride, int k,
                                          int r0, int r1, const BlockQ8_0 * const * ys, int B,
                                          float * const * dsts) {
    if (B == 1) {
        matvec_q2_0_vq256_4d_q8(base, row_stride, k, r0, r1, ys[0], dsts[0]);
        return;
    }
    if (B > 32) {
        for (int bt0 = 0; bt0 < B; bt0 += 32) {
            matvec_q2_0_vq256_4d_q8_batch(base, row_stride, k, r0, r1, ys + bt0, std::min(32, B - bt0), dsts + bt0);
        }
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
            dot_q2_0_vq256_4d_q8_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, ys + b0);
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
            dot_q2_0_vq256_4d_q8_4r_bn(k, bn, tptrs, 0, p0, p1, p2, p3, ys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

inline void matvec_packed_q2_0_vq256_4d_q8_batch(const PackedQ4_0 & m, int r0, int r1,
                                                 const BlockQ8_0 * const * ys, int B,
                                                 float * const * dsts) {
    if (B == 1) {
        matvec_packed_q2_0_vq256_4d_q8(m, r0, r1, ys[0], dsts[0]);
        return;
    }
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_packed_q2_0_vq256_4d_q8_4r_bn(m.nb, bn, dsts + b0, r, t, ys + b0);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            dot_packed_q2_0_vq256_4d_q8_4r_bn(m.nb, bn, tptrs, 0, t, ys + b0);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

// Wave 12/13: Batched 16-Row x B (1..4) Tokens T-MAC g=2 LUT (loads weights ONCE for all B tokens,
// deferred vd0..vd3 epilogue keeps live NEON regs <= 29 -> ZERO stack spills on ARM64, 100% bit-exact!)
inline void dot_tmac_q2_16r_bn(int nb, int B, float * const * dsts, int row_off,
                               const TmacTile16r * __restrict tiles,
                               const TmacLut64 * const * luts) {
    if (B == 1) {
        dot_tmac_q2_16r(nb, dsts[0] + row_off, tiles, luts[0]);
        return;
    }
#if defined(__aarch64__)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    auto run_tmac_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t f0[BF], f1[BF], f2[BF], f3[BF];
        for (int b = 0; b < BF; ++b) {
            f0[b] = vdupq_n_f32(0); f1[b] = vdupq_n_f32(0);
            f2[b] = vdupq_n_f32(0); f3[b] = vdupq_n_f32(0);
        }
        for (int i = 0; i < nb; ++i) {
            if (i + 3 < nb) {
                prefetch_strm(tiles + i + 3);
                prefetch_strm(reinterpret_cast<const uint8_t *>(tiles + i + 3) + 128);
                prefetch_strm(reinterpret_cast<const uint8_t *>(tiles + i + 3) + 256);
            }
            const TmacTile16r & t = tiles[i];

            for (int half = 0; half < 2; ++half) {
                int16x8_t a_lo[BF], a_hi[BF];
                for (int b = 0; b < BF; ++b) { a_lo[b] = vdupq_n_s16(0); a_hi[b] = vdupq_n_s16(0); }
                const uint8_t * qs = t.qs + half * 128;
                const int lbase = half * 16;
                for (int g = 0; g < 8; ++g) {
                    const uint8x16_t raw = vld1q_u8(qs + g * 16);
                    const uint8x16_t lo = vandq_u8(raw, m0f);
                    const uint8x16_t hi = vshrq_n_u8(raw, 4);
                    for (int b = 0; b < BF; ++b) {
                        const TmacLut64 & L = luts[b][i];
                        const int8x16_t p0 = vqtbl1q_s8(vld1q_s8(L.lut[lbase + 2 * g + 0]), lo);
                        a_lo[b] = vaddw_s8(a_lo[b], vget_low_s8(p0));
                        a_hi[b] = vaddw_high_s8(a_hi[b], p0);
                        const int8x16_t p1 = vqtbl1q_s8(vld1q_s8(L.lut[lbase + 2 * g + 1]), hi);
                        a_lo[b] = vaddw_s8(a_lo[b], vget_low_s8(p1));
                        a_hi[b] = vaddw_high_s8(a_hi[b], p1);
                    }
                }
                const float32x4_t vd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d +  0)));
                for (int b = 0; b < BF; ++b) {
                    f0[b] = vfmaq_f32(f0[b], vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo[b]))), vmulq_n_f32(vd0, luts[b][i].scale[half]));
                }
                const float32x4_t vd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d +  4)));
                for (int b = 0; b < BF; ++b) {
                    f1[b] = vfmaq_f32(f1[b], vcvtq_f32_s32(vmovl_high_s16(a_lo[b])), vmulq_n_f32(vd1, luts[b][i].scale[half]));
                }
                const float32x4_t vd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d +  8)));
                for (int b = 0; b < BF; ++b) {
                    f2[b] = vfmaq_f32(f2[b], vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi[b]))), vmulq_n_f32(vd2, luts[b][i].scale[half]));
                }
                const float32x4_t vd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d + 12)));
                for (int b = 0; b < BF; ++b) {
                    f3[b] = vfmaq_f32(f3[b], vcvtq_f32_s32(vmovl_high_s16(a_hi[b])), vmulq_n_f32(vd3, luts[b][i].scale[half]));
                }
            }
        }
        for (int b = 0; b < BF; ++b) {
            vst1q_f32(dsts[b] + row_off +  0, f0[b]);
            vst1q_f32(dsts[b] + row_off +  4, f1[b]);
            vst1q_f32(dsts[b] + row_off +  8, f2[b]);
            vst1q_f32(dsts[b] + row_off + 12, f3[b]);
        }
    };
    switch (B) {
        case 4: run_tmac_bf(std::integral_constant<int, 4>{}); break;
        case 3: run_tmac_bf(std::integral_constant<int, 3>{}); break;
        default: run_tmac_bf(std::integral_constant<int, 2>{}); break;
    }
#else
    for (int b = 0; b < B; ++b) dot_tmac_q2_16r(nb, dsts[b] + row_off, tiles, luts[b]);
#endif
}

inline void matvec_tmac_q2_batch(const uint8_t * base, int k, int r0, int r1,
                                 const TmacLut64 * const * luts, int B, float * const * dsts) {
    if (B == 1) {
        matvec_tmac_q2(base, k, r0, r1, luts[0], dsts[0]);
        return;
    }
    const int nb = k / 64;
    const auto * tiles = reinterpret_cast<const TmacTile16r *>(base);
    for (int r = r0; r + 15 < r1; r += 16) {
        const TmacTile16r * tg = tiles + static_cast<size_t>(r / 16) * nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_tmac_q2_16r_bn(nb, bn, dsts + b0, r, tg, luts + b0);
        }
    }
}

// Portable batched unpacked BlockQ2_0 LUT GEMM (reads each BlockQ2_0 weight row ONCE across up to 4 tokens!)
inline void matvec_q2_0_lut_batch(const uint8_t * base, size_t row_stride, int k, int r0, int r1,
                                  const TmacLut64 * const * luts, int B, float * const * dsts) {
    if (B == 1) {
        matvec_q2_0_lut(base, row_stride, k, r0, r1, luts[0], dsts[0]);
        return;
    }
    const int nb = k / 64;
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int bn = std::min(4, B - b0);
        for (int r = r0; r < r1; ++r) {
            const auto * row = reinterpret_cast<const BlockQ2_0 *>(base + static_cast<size_t>(r) * row_stride);
            float acc[4] = {};
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(row[i].d);
                const uint8_t * qs = row[i].qs;
                for (int t = 0; t < bn; ++t) {
                    const TmacLut64 & L = luts[b0 + t][i];
                    int32_t s0 = 0, s1 = 0;
                    for (int g = 0; g < 8; ++g) {
                        const uint8_t u = qs[g];
                        s0 += L.lut[2 * g][u & 0x0F] + L.lut[2 * g + 1][u >> 4];
                    }
                    for (int g = 8; g < 16; ++g) {
                        const uint8_t u = qs[g];
                        s1 += L.lut[2 * g][u & 0x0F] + L.lut[2 * g + 1][u >> 4];
                    }
                    acc[t] += d * (static_cast<float>(s0) * L.scale[0] + static_cast<float>(s1) * L.scale[1]);
                }
            }
            for (int t = 0; t < bn; ++t) dsts[b0 + t][r] = acc[t];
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
        float32x4_t acc0a = vdupq_n_f32(0), acc1a = vdupq_n_f32(0), acc2a = vdupq_n_f32(0), acc3a = vdupq_n_f32(0);
        float32x4_t acc0b = vdupq_n_f32(0), acc1b = vdupq_n_f32(0), acc2b = vdupq_n_f32(0), acc3b = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto step_i8mm = [&](int i, float32x4_t & a0, float32x4_t & a1, float32x4_t & a2, float32x4_t & a3) {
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

            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vuzp1q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vuzp2q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(vuzp1q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(ys[2][i].d)));
            if (B == 4) {
                a3 = vfmaq_f32(a3, vcvtq_f32_s32(vuzp2q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(y3[i].d)));
            }
        };
        int i = 0;
        for (; i + 1 < nb; i += 2) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
            }
            step_i8mm(i, acc0a, acc1a, acc2a, acc3a);
            step_i8mm(i + 1, acc0b, acc1b, acc2b, acc3b);
        }
        if (i < nb) step_i8mm(i, acc0a, acc1a, acc2a, acc3a);
        vst1q_f32(dsts[0] + row_off, vaddq_f32(acc0a, acc0b));
        vst1q_f32(dsts[1] + row_off, vaddq_f32(acc1a, acc1b));
        vst1q_f32(dsts[2] + row_off, vaddq_f32(acc2a, acc2b));
        if (B == 4) vst1q_f32(dsts[3] + row_off, vaddq_f32(acc3a, acc3b));
        return;
    } else if (B == 2) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const int nb = k / 32;
        float32x4_t acc0a = vdupq_n_f32(0), acc1a = vdupq_n_f32(0);
        float32x4_t acc0b = vdupq_n_f32(0), acc1b = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto step_b2 = [&](int i, float32x4_t & a0, float32x4_t & a1) {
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

            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vuzp1q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vuzp2q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
        };
        int i = 0;
        for (; i + 1 < nb; i += 2) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
            }
            step_b2(i, acc0a, acc1a);
            step_b2(i + 1, acc0b, acc1b);
        }
        if (i < nb) step_b2(i, acc0a, acc1a);
        vst1q_f32(dsts[0] + row_off, vaddq_f32(acc0a, acc0b));
        vst1q_f32(dsts[1] + row_off, vaddq_f32(acc1a, acc1b));
        return;
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const int nb = k / 32;
        float32x4_t acc_a[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
        float32x4_t acc_b[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
        auto step_blk = [&](int i, float32x4_t acc[4]) {
            const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            const int8x16_t w0l = vld1q_s8(x0[i].qs), w0h = vld1q_s8(x0[i].qs + 16);
            const int8x16_t w1l = vld1q_s8(x1[i].qs), w1h = vld1q_s8(x1[i].qs + 16);
            const int8x16_t w2l = vld1q_s8(x2[i].qs), w2h = vld1q_s8(x2[i].qs + 16);
            const int8x16_t w3l = vld1q_s8(x3[i].qs), w3h = vld1q_s8(x3[i].qs + 16);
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
        };
        int i = 0;
        for (; i + 1 < nb; i += 2) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_l1(x0 + i + 8); prefetch_l1(x1 + i + 8);
                prefetch_l1(x2 + i + 8); prefetch_l1(x3 + i + 8);
            }
            step_blk(i, acc_a);
            step_blk(i + 1, acc_b);
        }
        if (i < nb) step_blk(i, acc_a);
        for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, vaddq_f32(acc_a[b], acc_b[b]));
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const BlockQ8_0 * xs[4] = {
        static_cast<const BlockQ8_0 *>(vx0), static_cast<const BlockQ8_0 *>(vx1),
        static_cast<const BlockQ8_0 *>(vx2), static_cast<const BlockQ8_0 *>(vx3)
    };
    const int nb = k / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4][4] = {};
    for (int i = 0; i < nb; ++i) {
        __m256i yv[4];
        float dy[4];
        for (int b = 0; b < B; ++b) {
            yv[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[b][i].qs));
            dy[b] = fp16_to_fp32(ys[b][i].d);
        }
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(xs[r][i].d);
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[r][i].qs));
            const __m256i ax = _mm256_sign_epi8(xv, xv);
            for (int b = 0; b < B; ++b) {
                const __m256i sy = _mm256_sign_epi8(yv[b], xv);
                const int32_t si = avx2_hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16));
                acc[b][r] = std::fmaf(static_cast<float>(si), dx * dy[b], acc[b][r]);
            }
        }
    }
    for (int b = 0; b < B; ++b)
        for (int r = 0; r < 4; ++r) dsts[b][row_off + r] = acc[b][r];
    return;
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
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ4_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ4_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ4_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ4_0 *>(vx3);
        const int nb = k / 32;
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const int8x16_t ones = vdupq_n_s8(1);
        float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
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
            for (int b = 0; b < B; ++b) {
                const int8x16_t yl = vld1q_s8(ys[b][i].qs);
                const int8x16_t yh = vld1q_s8(ys[b][i].qs + 16);
                const int32_t sum8 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, yl), ones, yh)) << 3;
                const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, yl), w0h, yh);
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, yl), w1h, yh);
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, yl), w2h, yh);
                const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, yl), w3h, yh);
                const int32x4_t s4 = vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vdupq_n_s32(sum8));
                acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(s4), vmulq_n_f32(vd, fp16_to_fp32(ys[b][i].d)));
            }
        }
        for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const BlockQ4_0 * xs[4] = {
        static_cast<const BlockQ4_0 *>(vx0), static_cast<const BlockQ4_0 *>(vx1),
        static_cast<const BlockQ4_0 *>(vx2), static_cast<const BlockQ4_0 *>(vx3)
    };
    const int nb = k / 32;
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones_u8 = _mm256_set1_epi8(8);
    float acc[4][4] = {};
    for (int i = 0; i < nb; ++i) {
        __m256i yv[4];
        float dy[4];
        int32_t sum8[4];
        for (int b = 0; b < B; ++b) {
            yv[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[b][i].qs));
            dy[b] = fp16_to_fp32(ys[b][i].d);
            sum8[b] = avx2_hsum_epi32(avx2_dot_u8_i8_32(ones_u8, yv[b], ones16));
        }
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(xs[r][i].d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[r][i].qs));
            const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m4b), _mm_and_si128(raw, m4b));
            for (int b = 0; b < B; ++b) {
                const int32_t si = avx2_hsum_epi32(avx2_dot_u8_i8_32(q, yv[b], ones16)) - sum8[b];
                acc[b][r] += static_cast<float>(si) * dx * dy[b];
            }
        }
    }
    for (int b = 0; b < B; ++b)
        for (int r = 0; r < 4; ++r) dsts[b][row_off + r] = acc[b][r];
    return;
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
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ4_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ4_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ4_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ4_0 *>(vx3);
        const int nb = k / 32;
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        auto run_bf = [&](auto tag) {
            constexpr int BF = decltype(tag)::value;
            float32x4_t acc[BF];
            for (int b = 0; b < BF; ++b) acc[b] = vdupq_n_f32(0);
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
                for (int b = 0; b < BF; ++b) {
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
            for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
        };
        switch (B) {
            case 5: run_bf(std::integral_constant<int, 5>{}); return;
            case 4: run_bf(std::integral_constant<int, 4>{}); return;
            case 3: run_bf(std::integral_constant<int, 3>{}); return;
            default: run_bf(std::integral_constant<int, 2>{}); return;
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ4_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ4_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ4_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ4_0 *>(vx3);
        const int nb = k / 32;
        const __m128i m4b = _mm_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        auto run_avx = [&](auto tag) {
            constexpr int BF = decltype(tag)::value;
            __m128 acc[BF];
            for (int b = 0; b < BF; ++b) acc[b] = _mm_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const __m128 vd = _mm_set_ps(fp16_to_fp32(x3[i].d), fp16_to_fp32(x2[i].d),
                                             fp16_to_fp32(x1[i].d), fp16_to_fp32(x0[i].d));
                const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x0[i].qs));
                const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x1[i].qs));
                const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x2[i].qs));
                const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x3[i].qs));
                const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m4b), _mm_and_si128(r0, m4b));
                const __m256i q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), m4b), _mm_and_si128(r1, m4b));
                const __m256i q2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r2, 4), m4b), _mm_and_si128(r2, m4b));
                const __m256i q3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r3, 4), m4b), _mm_and_si128(r3, m4b));
                for (int b = 0; b < BF; ++b) {
                    const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pys[b][i].qs));
                    const __m128i s4 = _mm_sub_epi32(
                        avx2_hsum4_epi32(avx2_dot_u8_i8_32(q0, yv, ones16), avx2_dot_u8_i8_32(q1, yv, ones16),
                                         avx2_dot_u8_i8_32(q2, yv, ones16), avx2_dot_u8_i8_32(q3, yv, ones16)),
                        _mm_set1_epi32(pys[b][i].sum8));
                    acc[b] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(vd, _mm_set1_ps(pys[b][i].dy)), acc[b]);
                }
            }
            for (int b = 0; b < BF; ++b) _mm_storeu_ps(dsts[b] + row_off, acc[b]);
        };
        switch (B) {
            case 8: run_avx(std::integral_constant<int, 8>{}); return;
            case 7: run_avx(std::integral_constant<int, 7>{}); return;
            case 6: run_avx(std::integral_constant<int, 6>{}); return;
            case 5: run_avx(std::integral_constant<int, 5>{}); return;
            case 4: run_avx(std::integral_constant<int, 4>{}); return;
            case 3: run_avx(std::integral_constant<int, 3>{}); return;
            default: run_avx(std::integral_constant<int, 2>{}); return;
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
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const int nb = k / 32;
        auto run_bf = [&](auto tag) {
            constexpr int BF = decltype(tag)::value;
            float32x4_t acc[BF];
            for (int b = 0; b < BF; ++b) acc[b] = vdupq_n_f32(0);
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
                for (int b = 0; b < BF; ++b) {
                    const int8x16_t yl = vld1q_s8(pys[b][i].qs);
                    const int8x16_t yh = vld1q_s8(pys[b][i].qs + 16);
                    const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, yl), w0h, yh);
                    const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, yl), w1h, yh);
                    const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, yl), w2h, yh);
                    const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, yl), w3h, yh);
                    const int32x4_t s4 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
                    acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(s4), vmulq_n_f32(vd, pys[b][i].dy));
                }
            }
            for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
        };
        switch (B) {
            case 5: run_bf(std::integral_constant<int, 5>{}); return;
            case 4: run_bf(std::integral_constant<int, 4>{}); return;
            case 3: run_bf(std::integral_constant<int, 3>{}); return;
            default: run_bf(std::integral_constant<int, 2>{}); return;
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const int nb = k / 32;
        const __m256i ones16 = _mm256_set1_epi16(1);
        auto run_avx = [&](auto tag) {
            constexpr int BF = decltype(tag)::value;
            __m128 acc[BF];
            for (int b = 0; b < BF; ++b) acc[b] = _mm_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const __m128 vd = _mm_set_ps(fp16_to_fp32(x3[i].d), fp16_to_fp32(x2[i].d),
                                             fp16_to_fp32(x1[i].d), fp16_to_fp32(x0[i].d));
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0[i].qs));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1[i].qs));
                const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x2[i].qs));
                const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x3[i].qs));
                const __m256i a0 = _mm256_sign_epi8(w0, w0);
                const __m256i a1 = _mm256_sign_epi8(w1, w1);
                const __m256i a2 = _mm256_sign_epi8(w2, w2);
                const __m256i a3 = _mm256_sign_epi8(w3, w3);
                for (int b = 0; b < BF; ++b) {
                    const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pys[b][i].qs));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(yv, w0)), ones16);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(yv, w1)), ones16);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(a2, _mm256_sign_epi8(yv, w2)), ones16);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(a3, _mm256_sign_epi8(yv, w3)), ones16);
                    const __m128i s4 = avx2_hsum4_epi32(p0, p1, p2, p3);
                    acc[b] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(vd, _mm_set1_ps(pys[b][i].dy)), acc[b]);
                }
            }
            for (int b = 0; b < BF; ++b) _mm_storeu_ps(dsts[b] + row_off, acc[b]);
        };
        switch (B) {
            case 8: run_avx(std::integral_constant<int, 8>{}); return;
            case 7: run_avx(std::integral_constant<int, 7>{}); return;
            case 6: run_avx(std::integral_constant<int, 6>{}); return;
            case 5: run_avx(std::integral_constant<int, 5>{}); return;
            case 4: run_avx(std::integral_constant<int, 4>{}); return;
            case 3: run_avx(std::integral_constant<int, 3>{}); return;
            default: run_avx(std::integral_constant<int, 2>{}); return;
        }
    }
#endif
    for (int b = 0; b < B; ++b) dot_q8_0_pre_4r(k, dsts[b] + row_off, vx0, vx1, vx2, vx3, pys[b]);
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
// 4 rows x B (2..8) tokens Q8_0 x PreQ8_0_32_Pair using ARMv8.6 i8mm SMMLA:
// Pre-packed activation pairs eliminate 100% of activation vtrn shuffles inside the row loop,
// and B=8 halves Q8_0 weight loads + weight shuffles across ViT/projector GEMMs (~25-35% faster)!
inline void dot_q8_0_pre_4r_bn_i8mm_pairs(int nb, int B, float * const * dsts, int row_off,
                                          const void * vx0, const void * vx1,
                                          const void * vx2, const void * vx3,
                                          const PreQ8_0_32_Pair * const * pairs) {
    if (B <= 1) return;
    const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto run_b = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        constexpr int NP = (BF + 1) / 2;
        float32x4_t acc[BF];
        for (int b = 0; b < BF; ++b) acc[b] = vdupq_n_f32(0);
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

            for (int p = 0; p < NP; ++p) {
                const PreQ8_0_32_Pair & pr = pairs[p][i];
                const int8x16_t bl0 = vld1q_s8(pr.bl0), bl1 = vld1q_s8(pr.bl1);
                const int8x16_t bh0 = vld1q_s8(pr.bh0), bh1 = vld1q_s8(pr.bh1);

                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, bl0);
                c01 = vmmlaq_s32(c01, a01_l1, bl1);
                c01 = vmmlaq_s32(c01, a01_h0, bh0);
                c01 = vmmlaq_s32(c01, a01_h1, bh1);

                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, bl0);
                c23 = vmmlaq_s32(c23, a23_l1, bl1);
                c23 = vmmlaq_s32(c23, a23_h0, bh0);
                c23 = vmmlaq_s32(c23, a23_h1, bh1);

                acc[2 * p] = vfmaq_f32(acc[2 * p], vcvtq_f32_s32(vuzp1q_s32(c01, c23)), vmulq_n_f32(vd, pr.dy_a));
                if (2 * p + 1 < BF) {
                    acc[2 * p + 1] = vfmaq_f32(acc[2 * p + 1], vcvtq_f32_s32(vuzp2q_s32(c01, c23)), vmulq_n_f32(vd, pr.dy_b));
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    };
    switch (B) {
        case 8: run_b(std::integral_constant<int, 8>{}); break;
        case 7: run_b(std::integral_constant<int, 7>{}); break;
        case 6: run_b(std::integral_constant<int, 6>{}); break;
        case 5: run_b(std::integral_constant<int, 5>{}); break;
        case 4: run_b(std::integral_constant<int, 4>{}); break;
        case 3: run_b(std::integral_constant<int, 3>{}); break;
        default: run_b(std::integral_constant<int, 2>{}); break;
    }
}
#endif

inline void matvec_rows_pre32_batch(TensorType type, const uint8_t * base, size_t row_stride, int k,
                                    int r0, int r1, const PreQ8_0_32 * const * pys,
                                    const BlockQ8_0 * const * x_q8, int B, float * const * dsts) {
    if (B > 32) {
        for (int bt0 = 0; bt0 < B; bt0 += 32) {
            matvec_rows_pre32_batch(type, base, row_stride, k, r0, r1, pys + bt0, x_q8 + bt0, std::min(32, B - bt0), dsts + bt0);
        }
        return;
    }
    int r = r0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
    const int bstep = (B >= 5) ? 5 : B;
#elif defined(__AVX2__) && defined(__FMA__)
    const int bstep = (B >= 8) ? 8 : B;
#else
    const int bstep = 4;
#endif
    if (type == TensorType::Q4_0) {
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += bstep) {
                const int bn = std::min(bstep, B - b0);
                dot_q4_0_pre_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q4_0_q8_0_1r(k, p, x_q8[b]);
        }
    } else {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        if (B >= 2 && (r1 - r0) >= 8) {
            const int nb = k / 32;
            static thread_local std::vector<PreQ8_0_32_Pair> tl_q8_pairs;
            if (static_cast<int>(tl_q8_pairs.size()) < 4 * nb) {
                tl_q8_pairs.resize(static_cast<size_t>(4) * static_cast<size_t>(nb));
            }
            for (int b0 = 0; b0 < B; b0 += 8) {
                const int bn = std::min(8, B - b0);
                if (bn == 1) {
                    int rr = r0;
                    for (; rr + 3 < r1; rr += 4) {
                        const uint8_t * p = base + rr * row_stride;
                        dot_q8_0_pre_4r(k, dsts[b0] + rr, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys[b0]);
                    }
                    for (; rr < r1; ++rr) {
                        dsts[b0][rr] = dot_q8_0_q8_0_1r(k, base + rr * row_stride, x_q8[b0]);
                    }
                    continue;
                }
                const int np = (bn + 1) / 2;
                const PreQ8_0_32_Pair * pptr[4] = {};
                for (int pi = 0; pi < np; ++pi) {
                    PreQ8_0_32_Pair * dst_p = tl_q8_pairs.data() + static_cast<size_t>(pi) * nb;
                    const int p0 = b0 + 2 * pi;
                    const int p1 = (2 * pi + 1 < bn) ? (p0 + 1) : p0;
                    pack_pre32_pair_i8mm(nb, pys[p0], pys[p1], dst_p);
                    pptr[pi] = dst_p;
                }
                int rr = r0;
                for (; rr + 3 < r1; rr += 4) {
                    const uint8_t * p = base + rr * row_stride;
                    dot_q8_0_pre_4r_bn_i8mm_pairs(nb, bn, dsts + b0, rr, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pptr);
                }
                for (; rr < r1; ++rr) {
                    const uint8_t * p = base + rr * row_stride;
                    for (int b = 0; b < bn; ++b) dsts[b0 + b][rr] = dot_q8_0_q8_0_1r(k, p, x_q8[b0 + b]);
                }
            }
            return;
        }
#endif
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += bstep) {
                const int bn = std::min(bstep, B - b0);
                dot_q8_0_pre_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q8_0_q8_0_1r(k, p, x_q8[b]);
        }
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
// Zero-overhead hoisted-pair Q8_0 dispatcher for ViT/Projector GEMMs:
// pair_ptrs[p] packs (pys[2*p], pys[min(2*p+1, B-1)]) ONCE before parallel_steal, eliminating
// 99.5% of redundant pack_pre32_pair_i8mm work across 269 work-steal chunks per layer on i8mm!
inline void matvec_rows_pre32_batch_i8mm_pairs(TensorType type, const uint8_t * base, size_t row_stride, int k,
                                               int r0, int r1, const PreQ8_0_32 * const * pys,
                                               const PreQ8_0_32_Pair * const * pair_ptrs,
                                               const BlockQ8_0 * const * x_q8, int B, float * const * dsts) {
    if (type != TensorType::Q8_0 || B < 2 || !pair_ptrs) {
        matvec_rows_pre32_batch(type, base, row_stride, k, r0, r1, pys, x_q8, B, dsts);
        return;
    }
    if (B > 32) {
        for (int bt0 = 0; bt0 < B; bt0 += 32) {
            matvec_rows_pre32_batch_i8mm_pairs(type, base, row_stride, k, r0, r1,
                                               pys + bt0, pair_ptrs + (bt0 / 2), x_q8 + bt0,
                                               std::min(32, B - bt0), dsts + bt0);
        }
        return;
    }
    const int nb = k / 32;
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int bn = std::min(8, B - b0);
        if (bn == 1) {
            int rr = r0;
            for (; rr + 3 < r1; rr += 4) {
                const uint8_t * p = base + rr * row_stride;
                dot_q8_0_pre_4r(k, dsts[b0] + rr, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys[b0]);
            }
            for (; rr < r1; ++rr) {
                dsts[b0][rr] = dot_q8_0_q8_0_1r(k, base + rr * row_stride, x_q8[b0]);
            }
            continue;
        }
        const PreQ8_0_32_Pair * const * pptr = pair_ptrs + (b0 / 2);
        int rr = r0;
        for (; rr + 3 < r1; rr += 4) {
            const uint8_t * p = base + rr * row_stride;
            dot_q8_0_pre_4r_bn_i8mm_pairs(nb, bn, dsts + b0, rr, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pptr);
        }
        for (; rr < r1; ++rr) {
            const uint8_t * p = base + rr * row_stride;
            for (int b = 0; b < bn; ++b) dsts[b0 + b][rr] = dot_q8_0_q8_0_1r(k, p, x_q8[b0 + b]);
        }
    }
}
#endif

// ============================================================================
// Multi-Token Batched Q4_K & Q6_K Kernels (4 rows x up to 4 tokens, ARMv8.6 i8mm SMMLA + NEON SDOT!)
// Reads & unpacks each superblock ONCE across 4 tokens -> 4x DRAM + unpack savings for MiniCPM5/Qwen4!
// ============================================================================
inline void dot_q4_K_q8_K_4r_bn(int n, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_K * const * ys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B == 1) {
        dot_q4_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    const BlockQ4_K * xs[4] = {
        static_cast<const BlockQ4_K *>(vx0), static_cast<const BlockQ4_K *>(vx1),
        static_cast<const BlockQ4_K *>(vx2), static_cast<const BlockQ4_K *>(vx3)
    };
    const int nb = n / 256;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    const BlockQ8_K * y3 = (B == 4) ? ys[3] : ys[B - 1];
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
            prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
        }
        const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
        const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
        const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm)));
        int32x4_t sumi[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        int32x4_t smin[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };

        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            int32_t sc1[4], m1[4], sc2[4], m2[4];
            for (int r = 0; r < 4; ++r) {
                uint8_t s1u, m1u, s2u, m2u;
                get_scale_min_k4(is + 0, xs[r][i].scales, &s1u, &m1u);
                get_scale_min_k4(is + 1, xs[r][i].scales, &s2u, &m2u);
                sc1[r] = s1u; m1[r] = m1u; sc2[r] = s2u; m2[r] = m2u;
            }
            const int32x4_t vm1 = vld1q_s32(m1), vm2 = vld1q_s32(m2);
            for (int b = 0; b < B; ++b) {
                const int32_t bs1 = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                const int32_t bs2 = ys[b][i].bsums[2 * is + 2] + ys[b][i].bsums[2 * is + 3];
                smin[b] = vmlaq_n_s32(smin[b], vm1, bs1);
                smin[b] = vmlaq_n_s32(smin[b], vm2, bs2);
            }

            // Process 1 of 2 sub-blocks at a time (keeps live NEON regs <= 24 instead of 40 -> ZERO spills!)
            auto run_half_q4k = [&](bool hi_nib, int yoff, int32x4_t vsc) {
                int8x16_t wa[4], wb[4];
                for (int r = 0; r < 4; ++r) {
                    const uint8_t * q4 = xs[r][i].qs + j * 32;
                    const uint8x16_t b0 = vld1q_u8(q4 +  0);
                    const uint8x16_t b1 = vld1q_u8(q4 + 16);
                    wa[r] = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)) : vreinterpretq_s8_u8(vandq_u8(b0, m4b));
                    wb[r] = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)) : vreinterpretq_s8_u8(vandq_u8(b1, m4b));
                }
                const int8x16_t a01_a0 = pack2_lo(wa[0], wa[1]), a01_a1 = pack2_hi(wa[0], wa[1]);
                const int8x16_t a01_b0 = pack2_lo(wb[0], wb[1]), a01_b1 = pack2_hi(wb[0], wb[1]);
                const int8x16_t a23_a0 = pack2_lo(wa[2], wa[3]), a23_a1 = pack2_hi(wa[2], wa[3]);
                const int8x16_t a23_b0 = pack2_lo(wb[2], wb[3]), a23_b1 = pack2_hi(wb[2], wb[3]);

                auto do_pair = [&](int p0, const BlockQ8_K * ya, const BlockQ8_K * yb, bool write_second) {
                    const int8_t * q8a = ya[i].qs + j * 64 + yoff;
                    const int8_t * q8b = yb[i].qs + j * 64 + yoff;
                    const int8x16_t y0a = vld1q_s8(q8a +  0), y0b = vld1q_s8(q8b +  0);
                    const int8x16_t y1a = vld1q_s8(q8a + 16), y1b = vld1q_s8(q8b + 16);
                    const int8x16_t ba0 = pack2_lo(y0a, y0b), ba1 = pack2_hi(y0a, y0b);
                    const int8x16_t bb0 = pack2_lo(y1a, y1b), bb1 = pack2_hi(y1a, y1b);
                    int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), a01_a0, ba0);
                    c01 = vmmlaq_s32(c01, a01_a1, ba1);
                    c01 = vmmlaq_s32(c01, a01_b0, bb0);
                    c01 = vmmlaq_s32(c01, a01_b1, bb1);
                    int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), a23_a0, ba0);
                    c23 = vmmlaq_s32(c23, a23_a1, ba1);
                    c23 = vmmlaq_s32(c23, a23_b0, bb0);
                    c23 = vmmlaq_s32(c23, a23_b1, bb1);
                    sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01, c23), vsc);
                    if (write_second) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01, c23), vsc);
                };
                do_pair(0, ys[0], ys[1], true);
                if (B >= 3) do_pair(2, ys[2], y3, B == 4);
            };
            run_half_q4k(false,  0, vld1q_s32(sc1));
            run_half_q4k(true,  32, vld1q_s32(sc2));
        }
        for (int b = 0; b < B; ++b) {
            const float dy = ys[b][i].d;
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, dy));
            acc[b] = vfmsq_f32(acc[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, dy));
        }
    }
    for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    return;
#else
    // Spill-free ARMv8.2+DOTPROD Q4_K x Q8_K (<=26 NEON regs live even at BF=5, zero stack spills!)
    if (B == 1) {
        dot_q4_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    auto run_q4k_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t acc_b[BF];
        for (int b = 0; b < BF; ++b) acc_b[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
                prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
            }
            const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
            const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
            int32_t sc_tbl[8][4], m_tbl[8][4];
            for (int j = 0; j < 4; ++j) {
                const int is = 2 * j;
                for (int r = 0; r < 4; ++r) {
                    uint8_t s1u, m1u, s2u, m2u;
                    get_scale_min_k4(is + 0, xs[r][i].scales, &s1u, &m1u);
                    get_scale_min_k4(is + 1, xs[r][i].scales, &s2u, &m2u);
                    sc_tbl[is + 0][r] = s1u; sc_tbl[is + 1][r] = s2u;
                    m_tbl[is + 0][r]  = m1u; m_tbl[is + 1][r]  = m2u;
                }
            }
            {
                int32x4_t sumi[BF];
                for (int b = 0; b < BF; ++b) sumi[b] = vdupq_n_s32(0);
                for (int j = 0; j < 4; ++j) {
                    const int is = 2 * j;
                    const int32x4_t vsc1 = vld1q_s32(sc_tbl[is + 0]);
                    const int8x16_t w0a = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(xs[0][i].qs + j * 32 +  0), m4b));
                    const int8x16_t w0b = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(xs[0][i].qs + j * 32 + 16), m4b));
                    const int8x16_t w1a = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(xs[1][i].qs + j * 32 +  0), m4b));
                    const int8x16_t w1b = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(xs[1][i].qs + j * 32 + 16), m4b));
                    const int8x16_t w2a = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(xs[2][i].qs + j * 32 +  0), m4b));
                    const int8x16_t w2b = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(xs[2][i].qs + j * 32 + 16), m4b));
                    const int8x16_t w3a = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(xs[3][i].qs + j * 32 +  0), m4b));
                    const int8x16_t w3b = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(xs[3][i].qs + j * 32 + 16), m4b));
                    for (int b = 0; b < BF; ++b) {
                        const int8_t * q8 = ys[b][i].qs + j * 64;
                        const int8x16_t y0 = vld1q_s8(q8 + 0), y1 = vld1q_s8(q8 + 16);
                        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0a, y0), w0b, y1);
                        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1a, y0), w1b, y1);
                        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2a, y0), w2b, y1);
                        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3a, y0), w3b, y1);
                        sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vsc1);
                    }
                    const int32x4_t vsc2 = vld1q_s32(sc_tbl[is + 1]);
                    const int8x16_t h0a = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(xs[0][i].qs + j * 32 +  0), 4));
                    const int8x16_t h0b = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(xs[0][i].qs + j * 32 + 16), 4));
                    const int8x16_t h1a = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(xs[1][i].qs + j * 32 +  0), 4));
                    const int8x16_t h1b = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(xs[1][i].qs + j * 32 + 16), 4));
                    const int8x16_t h2a = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(xs[2][i].qs + j * 32 +  0), 4));
                    const int8x16_t h2b = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(xs[2][i].qs + j * 32 + 16), 4));
                    const int8x16_t h3a = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(xs[3][i].qs + j * 32 +  0), 4));
                    const int8x16_t h3b = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(xs[3][i].qs + j * 32 + 16), 4));
                    for (int b = 0; b < BF; ++b) {
                        const int8_t * q8 = ys[b][i].qs + j * 64;
                        const int8x16_t y2 = vld1q_s8(q8 + 32), y3 = vld1q_s8(q8 + 48);
                        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), h0a, y2), h0b, y3);
                        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), h1a, y2), h1b, y3);
                        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), h2a, y2), h2b, y3);
                        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), h3a, y2), h3b, y3);
                        sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vsc2);
                    }
                }
                const float32x4_t vd_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
                for (int b = 0; b < BF; ++b) {
                    acc_b[b] = vfmaq_f32(acc_b[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
                }
            }
            {
                const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm)));
                int32x4_t smin[BF];
                for (int b = 0; b < BF; ++b) smin[b] = vdupq_n_s32(0);
                for (int is = 0; is < 8; ++is) {
                    const int32x4_t vm = vld1q_s32(m_tbl[is]);
                    for (int b = 0; b < BF; ++b) {
                        const int32_t bs = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                        smin[b] = vmlaq_n_s32(smin[b], vm, bs);
                    }
                }
                for (int b = 0; b < BF; ++b) {
                    acc_b[b] = vfmsq_f32(acc_b[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, ys[b][i].d));
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc_b[b]);
    };
    switch (B) {
        case 5: run_q4k_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_q4k_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_q4k_bf(std::integral_constant<int, 3>{}); return;
        default: run_q4k_bf(std::integral_constant<int, 2>{}); return;
    }
#endif
#elif defined(__AVX2__) && defined(__FMA__)
    if (B == 1) {
        dot_q4_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    // Zero-spill AVX2 (<=12 YMMs live): outer row x inner 4 tokens + fused vpmaddwd(vsc16) (zero vpmulld!)
    const BlockQ4_K * xs[4] = {
        static_cast<const BlockQ4_K *>(vx0), static_cast<const BlockQ4_K *>(vx1),
        static_cast<const BlockQ4_K *>(vx2), static_cast<const BlockQ4_K *>(vx3)
    };
    const int nb = n / 256;
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    for (int r = 0; r < 4; ++r) {
        const BlockQ4_K * xr = xs[r];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) _mm_prefetch(reinterpret_cast<const char *>(xr + i + 2), _MM_HINT_T0);
            const float dx  = fp16_to_fp32(xr[i].d);
            const float dmx = fp16_to_fp32(xr[i].dmin);
            __m256i sum0 = _mm256_setzero_si256();
            __m256i sum1 = _mm256_setzero_si256();
            __m256i sum2 = _mm256_setzero_si256();
            __m256i sum3 = _mm256_setzero_si256();
            int32_t sm0 = 0, sm1 = 0, sm2 = 0, sm3 = 0;
            const uint8_t * q4 = xr[i].qs;
            int is = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, xr[i].scales, &sc1, &m1);
                get_scale_min_k4(is + 1, xr[i].scales, &sc2, &m2);
                const __m256i vsc1 = _mm256_set1_epi16(sc1);
                const __m256i vsc2 = _mm256_set1_epi16(sc2);
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4 + j * 32));
                const __m256i qlo = _mm256_and_si256(raw, m4b);
                const __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4b);
                auto step_tok = [&](const BlockQ8_K & yb, __m256i & sv, int32_t & sm) {
                    const int8_t * q8 = yb.qs + j * 64;
                    sm += m1 * (yb.bsums[2 * is + 0] + yb.bsums[2 * is + 1])
                        + m2 * (yb.bsums[2 * is + 2] + yb.bsums[2 * is + 3]);
                    sv = _mm256_add_epi32(sv, _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0))), vsc1));
                    sv = _mm256_add_epi32(sv, _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32))), vsc2));
                };
                step_tok(ys[0][i], sum0, sm0);
                step_tok(ys[1][i], sum1, sm1);
                if (B >= 3) step_tok(ys[2][i], sum2, sm2);
                if (B == 4) step_tok(ys[3][i], sum3, sm3);
                is += 2;
            }
            acc[0] = std::fmaf(dx * ys[0][i].d, static_cast<float>(avx2_hsum_epi32(sum0)), acc[0]);
            acc[0] = std::fmaf(-(dmx * ys[0][i].d), static_cast<float>(sm0), acc[0]);
            acc[1] = std::fmaf(dx * ys[1][i].d, static_cast<float>(avx2_hsum_epi32(sum1)), acc[1]);
            acc[1] = std::fmaf(-(dmx * ys[1][i].d), static_cast<float>(sm1), acc[1]);
            if (B >= 3) {
                acc[2] = std::fmaf(dx * ys[2][i].d, static_cast<float>(avx2_hsum_epi32(sum2)), acc[2]);
                acc[2] = std::fmaf(-(dmx * ys[2][i].d), static_cast<float>(sm2), acc[2]);
            }
            if (B == 4) {
                acc[3] = std::fmaf(dx * ys[3][i].d, static_cast<float>(avx2_hsum_epi32(sum3)), acc[3]);
                acc[3] = std::fmaf(-(dmx * ys[3][i].d), static_cast<float>(sm3), acc[3]);
            }
        }
        for (int b = 0; b < B; ++b) dsts[b][row_off + r] = acc[b];
    }
#else
    for (int b = 0; b < B; ++b) dot_q4_K_q8_K_4r(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
#endif
}

inline void dot_q5_K_q8_K_4r_bn(int n, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_K * const * ys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B == 1) {
        dot_q5_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    const BlockQ5_K * xs[4] = {
        static_cast<const BlockQ5_K *>(vx0), static_cast<const BlockQ5_K *>(vx1),
        static_cast<const BlockQ5_K *>(vx2), static_cast<const BlockQ5_K *>(vx3)
    };
    const int nb = n / 256;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t c16 = vdupq_n_u8(16);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    float32x4_t acc8[8];
    for (int b = 0; b < B; ++b) acc8[b] = vdupq_n_f32(0);
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
            prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
        }
        const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
        const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
        const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm)));
        int32x4_t sumi[8], smin[8];
        for (int b = 0; b < B; ++b) { sumi[b] = vdupq_n_s32(0); smin[b] = vdupq_n_s32(0); }

        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            int32_t sc1[4], m1[4], sc2[4], m2[4];
            for (int r = 0; r < 4; ++r) {
                uint8_t s1u, m1u, s2u, m2u;
                get_scale_min_k4(is + 0, xs[r][i].scales, &s1u, &m1u);
                get_scale_min_k4(is + 1, xs[r][i].scales, &s2u, &m2u);
                sc1[r] = s1u; m1[r] = m1u; sc2[r] = s2u; m2[r] = m2u;
            }
            const int32x4_t vm1 = vld1q_s32(m1), vm2 = vld1q_s32(m2);
            for (int b = 0; b < B; ++b) {
                const int32_t bs1 = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                const int32_t bs2 = ys[b][i].bsums[2 * is + 2] + ys[b][i].bsums[2 * is + 3];
                smin[b] = vmlaq_n_s32(smin[b], vm1, bs1);
                smin[b] = vmlaq_n_s32(smin[b], vm2, bs2);
            }
            // Zero-spill i8mm: 1 half-subblock at a time, single pass across B=2..8!
            auto run_half = [&](bool hi_nib, uint8_t umask, int yoff, int32x4_t vsc) {
                const uint8x16_t mu = vdupq_n_u8(umask);
                int8x16_t wa[4], wb[4];
                for (int r = 0; r < 4; ++r) {
                    const uint8_t * ql = xs[r][i].qs + j * 32;
                    const uint8_t * qh = xs[r][i].qh;
                    const uint8x16_t b0 = vld1q_u8(ql + 0), b1 = vld1q_u8(ql + 16);
                    const uint8x16_t h0 = vld1q_u8(qh + 0), h1 = vld1q_u8(qh + 16);
                    wa[r] = vreinterpretq_s8_u8(vorrq_u8(hi_nib ? vshrq_n_u8(b0, 4) : vandq_u8(b0, m4b), vandq_u8(vtstq_u8(h0, mu), c16)));
                    wb[r] = vreinterpretq_s8_u8(vorrq_u8(hi_nib ? vshrq_n_u8(b1, 4) : vandq_u8(b1, m4b), vandq_u8(vtstq_u8(h1, mu), c16)));
                }
                const int8x16_t a01_a0 = pack2_lo(wa[0], wa[1]), a01_a1 = pack2_hi(wa[0], wa[1]);
                const int8x16_t a01_b0 = pack2_lo(wb[0], wb[1]), a01_b1 = pack2_hi(wb[0], wb[1]);
                const int8x16_t a23_a0 = pack2_lo(wa[2], wa[3]), a23_a1 = pack2_hi(wa[2], wa[3]);
                const int8x16_t a23_b0 = pack2_lo(wb[2], wb[3]), a23_b1 = pack2_hi(wb[2], wb[3]);
                for (int p0 = 0; p0 < B; p0 += 2) {
                    const bool wr2 = (p0 + 1 < B);
                    const int8_t * q8a = ys[p0][i].qs + j * 64 + yoff;
                    const int8_t * q8b = ys[wr2 ? p0 + 1 : p0][i].qs + j * 64 + yoff;
                    const int8x16_t y0a = vld1q_s8(q8a +  0), y0b = vld1q_s8(q8b +  0);
                    const int8x16_t y1a = vld1q_s8(q8a + 16), y1b = vld1q_s8(q8b + 16);
                    const int8x16_t ba0 = pack2_lo(y0a, y0b), ba1 = pack2_hi(y0a, y0b);
                    const int8x16_t bb0 = pack2_lo(y1a, y1b), bb1 = pack2_hi(y1a, y1b);
                    int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), a01_a0, ba0);
                    c01 = vmmlaq_s32(c01, a01_a1, ba1);
                    c01 = vmmlaq_s32(c01, a01_b0, bb0);
                    c01 = vmmlaq_s32(c01, a01_b1, bb1);
                    int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), a23_a0, ba0);
                    c23 = vmmlaq_s32(c23, a23_a1, ba1);
                    c23 = vmmlaq_s32(c23, a23_b0, bb0);
                    c23 = vmmlaq_s32(c23, a23_b1, bb1);
                    sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01, c23), vsc);
                    if (wr2) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01, c23), vsc);
                }
            };
            run_half(false, u1,  0, vld1q_s32(sc1));
            run_half(true,  u2, 32, vld1q_s32(sc2));
            u1 <<= 2; u2 <<= 2;
        }
        for (int b = 0; b < B; ++b) {
            const float dy = ys[b][i].d;
            acc8[b] = vfmaq_f32(acc8[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, dy));
            acc8[b] = vfmsq_f32(acc8[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, dy));
        }
    }
    for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc8[b]);
    return;
#else
    // Zero-spill Cortex-A76 DOTPROD Q5_K x B (2..8): splits smin + 1 half-subblock at a time -> 0 stack spills, 1 pass!
    auto run_q5k_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t acc_b[BF];
        for (int b = 0; b < BF; ++b) acc_b[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
                prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
            }
            const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
            const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
            const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm)));
            int32_t sc_tbl[8][4], m_tbl[8][4];
            for (int r = 0; r < 4; ++r) {
                for (int is = 0; is < 8; ++is) {
                    uint8_t su, mu;
                    get_scale_min_k4(is, xs[r][i].scales, &su, &mu);
                    sc_tbl[is][r] = su;
                    m_tbl[is][r]  = mu;
                }
            }
            int32x4_t sumi[BF];
            for (int b = 0; b < BF; ++b) sumi[b] = vdupq_n_s32(0);
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 4; ++j) {
                const int is = 2 * j;
                const uint8x16_t mu1 = vdupq_n_u8(u1);
                const int32x4_t vsc1 = vld1q_s32(sc_tbl[is + 0]);
                {
                    int8x16_t wa[4], wb[4];
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t * ql = xs[r][i].qs + j * 32;
                        const uint8_t * qh = xs[r][i].qh;
                        wa[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql +  0), m4b), vandq_u8(vtstq_u8(vld1q_u8(qh +  0), mu1), c16)));
                        wb[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql + 16), m4b), vandq_u8(vtstq_u8(vld1q_u8(qh + 16), mu1), c16)));
                    }
                    for (int b = 0; b < BF; ++b) {
                        const int8_t * q8 = ys[b][i].qs + j * 64;
                        const int8x16_t y0 = vld1q_s8(q8 + 0), y1 = vld1q_s8(q8 + 16);
                        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa[0], y0), wb[0], y1);
                        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa[1], y0), wb[1], y1);
                        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa[2], y0), wb[2], y1);
                        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa[3], y0), wb[3], y1);
                        sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vsc1);
                    }
                }
                const uint8x16_t mu2 = vdupq_n_u8(u2);
                const int32x4_t vsc2 = vld1q_s32(sc_tbl[is + 1]);
                {
                    int8x16_t wa[4], wb[4];
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t * ql = xs[r][i].qs + j * 32;
                        const uint8_t * qh = xs[r][i].qh;
                        wa[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql +  0), 4), vandq_u8(vtstq_u8(vld1q_u8(qh +  0), mu2), c16)));
                        wb[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql + 16), 4), vandq_u8(vtstq_u8(vld1q_u8(qh + 16), mu2), c16)));
                    }
                    for (int b = 0; b < BF; ++b) {
                        const int8_t * q8 = ys[b][i].qs + j * 64 + 32;
                        const int8x16_t y0 = vld1q_s8(q8 + 0), y1 = vld1q_s8(q8 + 16);
                        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa[0], y0), wb[0], y1);
                        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa[1], y0), wb[1], y1);
                        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa[2], y0), wb[2], y1);
                        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa[3], y0), wb[3], y1);
                        sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vsc2);
                    }
                }
                u1 <<= 2; u2 <<= 2;
            }
            for (int b = 0; b < BF; ++b) {
                acc_b[b] = vfmaq_f32(acc_b[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
            }
            {
                int32x4_t smin[BF];
                for (int b = 0; b < BF; ++b) smin[b] = vdupq_n_s32(0);
                for (int is = 0; is < 8; ++is) {
                    const int32x4_t vm = vld1q_s32(m_tbl[is]);
                    for (int b = 0; b < BF; ++b) {
                        const int32_t bs = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                        smin[b] = vmlaq_n_s32(smin[b], vm, bs);
                    }
                }
                for (int b = 0; b < BF; ++b) {
                    acc_b[b] = vfmsq_f32(acc_b[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, ys[b][i].d));
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc_b[b]);
    };
    switch (B) {
        case 8: run_q5k_bf(std::integral_constant<int, 8>{}); return;
        case 7: run_q5k_bf(std::integral_constant<int, 7>{}); return;
        case 6: run_q5k_bf(std::integral_constant<int, 6>{}); return;
        case 5: run_q5k_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_q5k_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_q5k_bf(std::integral_constant<int, 3>{}); return;
        default: run_q5k_bf(std::integral_constant<int, 2>{}); return;
    }
#endif
#else
    for (int b = 0; b < B; ++b) dot_q5_K_q8_K_4r(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
#endif
}

inline void dot_q6_K_q8_K_4r_bn(int n, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_K * const * ys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B == 1) {
        dot_q6_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    const BlockQ6_K * xs[4] = {
        static_cast<const BlockQ6_K *>(vx0), static_cast<const BlockQ6_K *>(vx1),
        static_cast<const BlockQ6_K *>(vx2), static_cast<const BlockQ6_K *>(vx3)
    };
    const int nb = n / 256;
    const uint8x16_t m4  = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0C = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const uint8x16_t mC0 = vdupq_n_u8(0xC0);
    const int8x16_t  v32 = vdupq_n_s8(32);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    float32x4_t acc8[8];
    for (int b = 0; b < B; ++b) acc8[b] = vdupq_n_f32(0);
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
            prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
        }
        const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
        const float32x4_t vd_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        int32x4_t sumi[8];
        for (int b = 0; b < B; ++b) sumi[b] = vdupq_n_s32(0);

        for (int n128 = 0; n128 < 2; ++n128) {
            for (int is = 0; is < 2; ++is) {
                int32_t sc0[4], sc2[4], sc4[4], sc6[4];
                const uint8_t * ql_p[4], * qh_p[4];
                for (int r = 0; r < 4; ++r) {
                    ql_p[r] = xs[r][i].ql + n128 * 64 + 16 * is;
                    qh_p[r] = xs[r][i].qh + n128 * 32 + 16 * is;
                    const int8_t * sc = xs[r][i].scales + n128 * 8 + is;
                    sc0[r] = sc[0]; sc2[r] = sc[2]; sc4[r] = sc[4]; sc6[r] = sc[6];
                }
                // Process 1 of 4 sub-blocks at a time across B=2..8 in ONE pass (<=22 live NEON regs, 0 spills!)
                auto smmla_sub = [&](const int8x16_t w[4], int yoff, int32x4_t vsc) {
                    const int8x16_t a01l = pack2_lo(w[0], w[1]), a01h = pack2_hi(w[0], w[1]);
                    const int8x16_t a23l = pack2_lo(w[2], w[3]), a23h = pack2_hi(w[2], w[3]);
                    for (int p0 = 0; p0 < B; p0 += 2) {
                        const bool wr2 = (p0 + 1 < B);
                        const int8x16_t va = vld1q_s8(ys[p0][i].qs + n128 * 128 + yoff + 16 * is);
                        const int8x16_t vb = vld1q_s8(ys[wr2 ? p0 + 1 : p0][i].qs + n128 * 128 + yoff + 16 * is);
                        const int8x16_t bl = pack2_lo(va, vb), bh = pack2_hi(va, vb);
                        int32x4_t c01 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a01l, bl), a01h, bh);
                        int32x4_t c23 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a23l, bl), a23h, bh);
                        sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01, c23), vsc);
                        if (wr2) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01, c23), vsc);
                    }
                };
                int8x16_t qw[4];
                for (int r = 0; r < 4; ++r) {
                    qw[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql_p[r]), m4), vshlq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), m03), 4))), v32);
                }
                smmla_sub(qw, 0, vld1q_s32(sc0));
                for (int r = 0; r < 4; ++r) {
                    qw[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql_p[r] + 32), m4), vshlq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), m0C), 2))), v32);
                }
                smmla_sub(qw, 32, vld1q_s32(sc2));
                for (int r = 0; r < 4; ++r) {
                    qw[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql_p[r]), 4), vandq_u8(vld1q_u8(qh_p[r]), m30))), v32);
                }
                smmla_sub(qw, 64, vld1q_s32(sc4));
                for (int r = 0; r < 4; ++r) {
                    qw[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql_p[r] + 32), 4), vshrq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), mC0), 2))), v32);
                }
                smmla_sub(qw, 96, vld1q_s32(sc6));
            }
        }
        for (int b = 0; b < B; ++b) {
            acc8[b] = vfmaq_f32(acc8[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
        }
    }
    for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc8[b]);
    return;
#else
    // Zero-spill Cortex-A76 DOTPROD Q6_K x B (2..8): 1 sub-block (4 regs) at a time -> 0 stack spills, 1 pass!
    auto run_q6k_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t acc_b[BF];
        for (int b = 0; b < BF; ++b) acc_b[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
                prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
            }
            const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
            const float32x4_t vd_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            int32x4_t sumi[BF];
            for (int b = 0; b < BF; ++b) sumi[b] = vdupq_n_s32(0);
            for (int n128 = 0; n128 < 2; ++n128) {
                for (int is = 0; is < 2; ++is) {
                    int32_t sc0[4], sc2[4], sc4[4], sc6[4];
                    const uint8_t * ql_p[4], * qh_p[4];
                    for (int r = 0; r < 4; ++r) {
                        ql_p[r] = xs[r][i].ql + n128 * 64 + 16 * is;
                        qh_p[r] = xs[r][i].qh + n128 * 32 + 16 * is;
                        const int8_t * sc = xs[r][i].scales + n128 * 8 + is;
                        sc0[r] = sc[0]; sc2[r] = sc[2]; sc4[r] = sc[4]; sc6[r] = sc[6];
                    }
                    auto dot_sub = [&](const int8x16_t q[4], int yoff, int32x4_t vsc) {
                        const int off = n128 * 128 + yoff + 16 * is;
                        for (int b = 0; b < BF; ++b) {
                            const int8x16_t yv = vld1q_s8(ys[b][i].qs + off);
                            const int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), q[0], yv);
                            const int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), q[1], yv);
                            const int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), q[2], yv);
                            const int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), q[3], yv);
                            sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vsc);
                        }
                    };
                    int8x16_t q[4];
                    for (int r = 0; r < 4; ++r)
                        q[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql_p[r]), m4), vshlq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), m03), 4))), v32);
                    dot_sub(q, 0, vld1q_s32(sc0));
                    for (int r = 0; r < 4; ++r)
                        q[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql_p[r] + 32), m4), vshlq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), m0C), 2))), v32);
                    dot_sub(q, 32, vld1q_s32(sc2));
                    for (int r = 0; r < 4; ++r)
                        q[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql_p[r]), 4), vandq_u8(vld1q_u8(qh_p[r]), m30))), v32);
                    dot_sub(q, 64, vld1q_s32(sc4));
                    for (int r = 0; r < 4; ++r)
                        q[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql_p[r] + 32), 4), vshrq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), mC0), 2))), v32);
                    dot_sub(q, 96, vld1q_s32(sc6));
                }
            }
            for (int b = 0; b < BF; ++b) {
                acc_b[b] = vfmaq_f32(acc_b[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc_b[b]);
    };
    switch (B) {
        case 8: run_q6k_bf(std::integral_constant<int, 8>{}); return;
        case 7: run_q6k_bf(std::integral_constant<int, 7>{}); return;
        case 6: run_q6k_bf(std::integral_constant<int, 6>{}); return;
        case 5: run_q6k_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_q6k_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_q6k_bf(std::integral_constant<int, 3>{}); return;
        default: run_q6k_bf(std::integral_constant<int, 2>{}); return;
    }
#endif
#elif defined(__AVX2__) && defined(__FMA__)
    if (B == 1) {
        dot_q6_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    // Zero-spill AVX2 (<=13 YMMs live): outer row x inner 4 tokens + fused vpmaddwd(vsc16) (zero vpmulld!)
    const BlockQ6_K * xs[4] = {
        static_cast<const BlockQ6_K *>(vx0), static_cast<const BlockQ6_K *>(vx1),
        static_cast<const BlockQ6_K *>(vx2), static_cast<const BlockQ6_K *>(vx3)
    };
    const int nb = n / 256;
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    for (int r = 0; r < 4; ++r) {
        const BlockQ6_K * xr = xs[r];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) _mm_prefetch(reinterpret_cast<const char *>(xr + i + 2), _MM_HINT_T0);
            const float dx = fp16_to_fp32(xr[i].d);
            const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(xr[i].scales)));
            int32_t sum_b[4] = {0, 0, 0, 0};
            for (int b = 0; b < B; ++b) {
                sum_b[b] = avx2_hsum_epi32(_mm256_madd_epi16(sc16, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[b][i].bsums))));
            }
            __m256i sum0 = _mm256_setzero_si256();
            __m256i sum1 = _mm256_setzero_si256();
            __m256i sum2 = _mm256_setzero_si256();
            __m256i sum3 = _mm256_setzero_si256();
            for (int n128 = 0; n128 < 2; ++n128) {
                const uint8_t * ql = xr[i].ql + n128 * 64;
                const uint8_t * qh = xr[i].qh + n128 * 32;
                const int8_t  * sc = xr[i].scales + n128 * 8;
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql +  0));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + 32));
                const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));
                auto dot_plane = [&](const __m256i & q, int yoff, int8_t s_lo, int8_t s_hi) {
                    const __m256i vsc = _mm256_set_m128i(_mm_set1_epi16(s_hi), _mm_set1_epi16(s_lo));
                    const int off = n128 * 128 + yoff;
                    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[0][i].qs + off))), vsc));
                    sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[1][i].qs + off))), vsc));
                    if (B >= 3) sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[2][i].qs + off))), vsc));
                    if (B == 4) sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[3][i].qs + off))), vsc));
                };
                dot_plane(_mm256_or_si256(_mm256_and_si256(ql0, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m03), 4)),  0, sc[0], sc[1]);
                dot_plane(_mm256_or_si256(_mm256_and_si256(ql1, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m0C), 2)), 32, sc[2], sc[3]);
                dot_plane(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4b), _mm256_and_si256(qh0, m30)), 64, sc[4], sc[5]);
                dot_plane(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4b), _mm256_and_si256(_mm256_srli_epi16(qh0, 2), m30)), 96, sc[6], sc[7]);
            }
            acc[0] = std::fmaf(dx * ys[0][i].d, static_cast<float>(avx2_hsum_epi32(sum0) - 32 * sum_b[0]), acc[0]);
            acc[1] = std::fmaf(dx * ys[1][i].d, static_cast<float>(avx2_hsum_epi32(sum1) - 32 * sum_b[1]), acc[1]);
            if (B >= 3) acc[2] = std::fmaf(dx * ys[2][i].d, static_cast<float>(avx2_hsum_epi32(sum2) - 32 * sum_b[2]), acc[2]);
            if (B == 4) acc[3] = std::fmaf(dx * ys[3][i].d, static_cast<float>(avx2_hsum_epi32(sum3) - 32 * sum_b[3]), acc[3]);
        }
        for (int b = 0; b < B; ++b) dsts[b][row_off + r] = acc[b];
    }
#else
    for (int b = 0; b < B; ++b) dot_q6_K_q8_K_4r(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
#endif
}

// Wave 13: 4-Row x B (1..4) Tokens F32 x F32 GEMM (reads each F32 weight row ONCE across 4 tokens!
// 10x-35x faster F32 MoE router prefill on both MiniCPM5 [160x2048] and Qwen4 [256x2048]!)
inline void dot_f32_f32_4r_bn(int n, int B, float * const * dsts, int row_off,
                              const float * w0, const float * w1,
                              const float * w2, const float * w3,
                              const float * const * xs) {
#if defined(__aarch64__)
    const float * ws[4] = {w0, w1, w2, w3};
    auto run_f32_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t acc[4][BF];
        for (int r = 0; r < 4; ++r)
            for (int b = 0; b < BF; ++b) acc[r][b] = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 3 < n; i += 4) {
            if ((i & 31) == 0 && i + 64 < n) {
                prefetch_l1(w0 + i + 64); prefetch_l1(w1 + i + 64);
                prefetch_l1(w2 + i + 64); prefetch_l1(w3 + i + 64);
            }
            const float32x4_t vw0 = vld1q_f32(w0 + i);
            const float32x4_t vw1 = vld1q_f32(w1 + i);
            const float32x4_t vw2 = vld1q_f32(w2 + i);
            const float32x4_t vw3 = vld1q_f32(w3 + i);
            for (int b = 0; b < BF; ++b) {
                const float32x4_t vx = vld1q_f32(xs[b] + i);
                acc[0][b] = vfmaq_f32(acc[0][b], vw0, vx);
                acc[1][b] = vfmaq_f32(acc[1][b], vw1, vx);
                acc[2][b] = vfmaq_f32(acc[2][b], vw2, vx);
                acc[3][b] = vfmaq_f32(acc[3][b], vw3, vx);
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int b = 0; b < BF; ++b) {
                float s = vaddvq_f32(acc[r][b]);
                for (int j = i; j < n; ++j) s += ws[r][j] * xs[b][j];
                dsts[b][row_off + r] = s;
            }
        }
    };
    switch (B) {
        case 5: run_f32_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_f32_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_f32_bf(std::integral_constant<int, 3>{}); return;
        case 2: run_f32_bf(std::integral_constant<int, 2>{}); return;
        default: run_f32_bf(std::integral_constant<int, 1>{}); return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    auto hsum256 = [](__m256 v) -> float {
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        return _mm_cvtss_f32(lo);
    };
    const float * ws[4] = {w0, w1, w2, w3};
    // 2 rows x up to 4 tokens per pass -> 11 YMMs live (ZERO register spills on AVX2!)
    for (int r0 = 0; r0 < 4; r0 += 2) {
        const float * wa = ws[r0];
        const float * wb = ws[r0 + 1];
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < n; i += 8) {
            if ((i & 31) == 0 && i + 64 < n) {
                _mm_prefetch(reinterpret_cast<const char *>(wa + i + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wb + i + 64), _MM_HINT_T0);
            }
            const __m256 vwa = _mm256_loadu_ps(wa + i);
            const __m256 vwb = _mm256_loadu_ps(wb + i);
            const __m256 vx0 = _mm256_loadu_ps(xs[0] + i);
            a0 = _mm256_fmadd_ps(vwa, vx0, a0);
            b0 = _mm256_fmadd_ps(vwb, vx0, b0);
            if (B >= 2) {
                const __m256 vx1 = _mm256_loadu_ps(xs[1] + i);
                a1 = _mm256_fmadd_ps(vwa, vx1, a1);
                b1 = _mm256_fmadd_ps(vwb, vx1, b1);
            }
            if (B >= 3) {
                const __m256 vx2 = _mm256_loadu_ps(xs[2] + i);
                a2 = _mm256_fmadd_ps(vwa, vx2, a2);
                b2 = _mm256_fmadd_ps(vwb, vx2, b2);
            }
            if (B == 4) {
                const __m256 vx3 = _mm256_loadu_ps(xs[3] + i);
                a3 = _mm256_fmadd_ps(vwa, vx3, a3);
                b3 = _mm256_fmadd_ps(vwb, vx3, b3);
            }
        }
        float sa[4] = {hsum256(a0), (B >= 2) ? hsum256(a1) : 0.0f, (B >= 3) ? hsum256(a2) : 0.0f, (B == 4) ? hsum256(a3) : 0.0f};
        float sb[4] = {hsum256(b0), (B >= 2) ? hsum256(b1) : 0.0f, (B >= 3) ? hsum256(b2) : 0.0f, (B == 4) ? hsum256(b3) : 0.0f};
        for (int b = 0; b < B; ++b) {
            for (int j = i; j < n; ++j) {
                sa[b] += wa[j] * xs[b][j];
                sb[b] += wb[j] * xs[b][j];
            }
            dsts[b][row_off + r0 + 0] = sa[b];
            dsts[b][row_off + r0 + 1] = sb[b];
        }
    }
#else
    const float * ws[4] = {w0, w1, w2, w3};
    for (int r = 0; r < 4; ++r) {
        for (int b = 0; b < B; ++b) {
            float s = 0.0f;
            for (int i = 0; i < n; ++i) s += ws[r][i] * xs[b][i];
            dsts[b][row_off + r] = s;
        }
    }
#endif
}

// Generic batched matvec across B tokens (L1D-tiled ARMv8.6 i8mm SMMLA for Q8_0, Q4_0, Q4_K, Q6_K + F32 4x4!)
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
    if (B > 32) {
        for (int bt0 = 0; bt0 < B; bt0 += 32) {
            const int bt = std::min(32, B - bt0);
            matvec_rows_batch(type, base, row_stride, k, r0, r1,
                              x_f32 ? x_f32 + bt0 : nullptr,
                              x_q8  ? x_q8  + bt0 : nullptr,
                              x_q8k ? x_q8k + bt0 : nullptr,
                              bt, dsts + bt0);
        }
        return;
    }
    if (type == TensorType::F32 && x_f32 != nullptr) {
        int r = r0;
#if defined(__aarch64__)
        const int bstep = (B == 5) ? 5 : 4;
#else
        const int bstep = 4;
#endif
        for (; r + 3 < r1; r += 4) {
            const float * p0 = reinterpret_cast<const float *>(base + static_cast<size_t>(r + 0) * row_stride);
            const float * p1 = reinterpret_cast<const float *>(base + static_cast<size_t>(r + 1) * row_stride);
            const float * p2 = reinterpret_cast<const float *>(base + static_cast<size_t>(r + 2) * row_stride);
            const float * p3 = reinterpret_cast<const float *>(base + static_cast<size_t>(r + 3) * row_stride);
            for (int b0 = 0; b0 < B; b0 += bstep) {
                const int bn = std::min(bstep, B - b0);
                dot_f32_f32_4r_bn(k, bn, dsts + b0, r, p0, p1, p2, p3, x_f32 + b0);
            }
        }
        for (; r < r1; ++r) {
            const float * pr = reinterpret_cast<const float *>(base + static_cast<size_t>(r) * row_stride);
            for (int b = 0; b < B; ++b) {
                float s = 0.0f;
                for (int i = 0; i < k; ++i) s += pr[i] * x_f32[b][i];
                dsts[b][r] = s;
            }
        }
        return;
    }
    if (type == TensorType::Q4_K && x_q8k != nullptr) {
        int r = r0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
        const int bstep = (B == 5) ? 5 : 4;
#else
        const int bstep = 4;
#endif
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += bstep) {
                const int bn = std::min(bstep, B - b0);
                dot_q4_K_q8_K_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8k + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q4_K_q8_K_1r(k, p, x_q8k[b]);
        }
        return;
    }
    if (type == TensorType::Q5_K && x_q8k != nullptr) {
        int r = r0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const int bstep = (B <= 8) ? B : 4;
#else
        const int bstep = 4;
#endif
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += bstep) {
                const int bn = std::min(bstep, B - b0);
                dot_q5_K_q8_K_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8k + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q5_K_q8_K_1r(k, p, x_q8k[b]);
        }
        return;
    }
    if (type == TensorType::Q6_K && x_q8k != nullptr) {
        int r = r0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const int bstep = (B <= 8) ? B : 4;
#else
        const int bstep = 4;
#endif
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += bstep) {
                const int bn = std::min(bstep, B - b0);
                dot_q6_K_q8_K_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8k + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q6_K_q8_K_1r(k, p, x_q8k[b]);
        }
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

// ============================================================================
// Batched Contiguous 4-Row TileQ4_K_4r x Q8_K GEMM (0-ULP exact, +26% on Pi 5!)
// ============================================================================
inline void dot_packed_q4_K_q8_K_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                       const TileQ4_K_4r * __restrict t,
                                       const BlockQ8_K * const * ys) {
    if (B == 1) {
        dot_packed_q4_K_q8_K_4r(nb, dsts[0] + row_off, t, ys[0]);
        return;
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    auto u8x4_s32 = [](uint32_t p4) -> int32x4_t {
        uint16x8_t v16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(p4)));
        return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v16)));
    };
#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto run_pq4_i8mm = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        constexpr int NP = (BF + 1) / 2;
        float32x4_t acc_b[BF];
        for (int b = 0; b < BF; ++b) acc_b[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const uint8_t * pf = reinterpret_cast<const uint8_t *>(t + i + 2);
                prefetch_l1(pf + 0); prefetch_l1(pf + 128); prefetch_l1(pf + 256);
                prefetch_l1(pf + 384); prefetch_l1(pf + 512);
            }
            const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].dmin)));
            uint32_t sr[12];
            std::memcpy(sr, t[i].scales, 48);
            uint32_t sc4[8], m4[8];
            for (int k = 0; k < 4; ++k) {
                sc4[k]     = sr[k]     & 0x3F3F3F3Fu;
                m4[k]      = sr[k + 4] & 0x3F3F3F3Fu;
                sc4[k + 4] = (sr[k + 8] & 0x0F0F0F0Fu) | ((sr[k]     >> 2) & 0x30303030u);
                m4[k + 4]  = ((sr[k + 8] >> 4) & 0x0F0F0F0Fu) | ((sr[k + 4] >> 2) & 0x30303030u);
            }
            {
                int32x4_t sumi[BF];
                for (int b = 0; b < BF; ++b) sumi[b] = vdupq_n_s32(0);
                for (int j = 0; j < 4; ++j) {
                    const int is = 2 * j;
                    uint8x16_t raw0[4], raw1[4];
                    for (int r = 0; r < 4; ++r) {
                        raw0[r] = vld1q_u8(t[i].qs[j][r] +  0);
                        raw1[r] = vld1q_u8(t[i].qs[j][r] + 16);
                    }
                    auto run_half = [&](bool hi_nib, int yoff, int32x4_t vsc) {
                        int32x4_t c01[NP];
                        {
                            const int8x16_t w0a = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(raw0[0], 4)) : vreinterpretq_s8_u8(vandq_u8(raw0[0], m4b));
                            const int8x16_t w0b = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(raw1[0], 4)) : vreinterpretq_s8_u8(vandq_u8(raw1[0], m4b));
                            const int8x16_t w1a = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(raw0[1], 4)) : vreinterpretq_s8_u8(vandq_u8(raw0[1], m4b));
                            const int8x16_t w1b = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(raw1[1], 4)) : vreinterpretq_s8_u8(vandq_u8(raw1[1], m4b));
                            const int8x16_t a0 = pack2_lo(w0a, w1a), a1 = pack2_hi(w0a, w1a);
                            const int8x16_t a2 = pack2_lo(w0b, w1b), a3 = pack2_hi(w0b, w1b);
                            for (int k = 0; k < NP; ++k) {
                                const int p0 = 2 * k;
                                const int8_t * q8a = ys[p0][i].qs + j * 64 + yoff;
                                const int8_t * q8b = ys[(p0 + 1 < BF) ? p0 + 1 : p0][i].qs + j * 64 + yoff;
                                const int8x16_t y0a = vld1q_s8(q8a +  0), y0b = vld1q_s8(q8b +  0);
                                const int8x16_t y1a = vld1q_s8(q8a + 16), y1b = vld1q_s8(q8b + 16);
                                int32x4_t c = vmmlaq_s32(vdupq_n_s32(0), a0, pack2_lo(y0a, y0b));
                                c = vmmlaq_s32(c, a1, pack2_hi(y0a, y0b));
                                c = vmmlaq_s32(c, a2, pack2_lo(y1a, y1b));
                                c01[k] = vmmlaq_s32(c, a3, pack2_hi(y1a, y1b));
                            }
                        }
                        {
                            const int8x16_t w2a = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(raw0[2], 4)) : vreinterpretq_s8_u8(vandq_u8(raw0[2], m4b));
                            const int8x16_t w2b = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(raw1[2], 4)) : vreinterpretq_s8_u8(vandq_u8(raw1[2], m4b));
                            const int8x16_t w3a = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(raw0[3], 4)) : vreinterpretq_s8_u8(vandq_u8(raw0[3], m4b));
                            const int8x16_t w3b = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(raw1[3], 4)) : vreinterpretq_s8_u8(vandq_u8(raw1[3], m4b));
                            const int8x16_t a0 = pack2_lo(w2a, w3a), a1 = pack2_hi(w2a, w3a);
                            const int8x16_t a2 = pack2_lo(w2b, w3b), a3 = pack2_hi(w2b, w3b);
                            for (int k = 0; k < NP; ++k) {
                                const int p0 = 2 * k;
                                const bool wr2 = (p0 + 1 < BF);
                                const int8_t * q8a = ys[p0][i].qs + j * 64 + yoff;
                                const int8_t * q8b = ys[wr2 ? p0 + 1 : p0][i].qs + j * 64 + yoff;
                                const int8x16_t y0a = vld1q_s8(q8a +  0), y0b = vld1q_s8(q8b +  0);
                                const int8x16_t y1a = vld1q_s8(q8a + 16), y1b = vld1q_s8(q8b + 16);
                                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), a0, pack2_lo(y0a, y0b));
                                c23 = vmmlaq_s32(c23, a1, pack2_hi(y0a, y0b));
                                c23 = vmmlaq_s32(c23, a2, pack2_lo(y1a, y1b));
                                c23 = vmmlaq_s32(c23, a3, pack2_hi(y1a, y1b));
                                sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01[k], c23), vsc);
                                if (wr2) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01[k], c23), vsc);
                            }
                        }
                    };
                    run_half(false,  0, u8x4_s32(sc4[is + 0]));
                    run_half(true,  32, u8x4_s32(sc4[is + 1]));
                }
                for (int b = 0; b < BF; ++b) {
                    acc_b[b] = vfmaq_f32(acc_b[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
                }
            }
            {
                int32x4_t smin[BF];
                for (int b = 0; b < BF; ++b) smin[b] = vdupq_n_s32(0);
                for (int is = 0; is < 8; ++is) {
                    const int32x4_t vm = u8x4_s32(m4[is]);
                    for (int b = 0; b < BF; ++b) {
                        const int32_t bs = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                        smin[b] = vmlaq_n_s32(smin[b], vm, bs);
                    }
                }
                for (int b = 0; b < BF; ++b) {
                    acc_b[b] = vfmsq_f32(acc_b[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, ys[b][i].d));
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc_b[b]);
    };
    switch (B) {
        case 8: run_pq4_i8mm(std::integral_constant<int, 8>{}); return;
        case 7: run_pq4_i8mm(std::integral_constant<int, 7>{}); return;
        case 6: run_pq4_i8mm(std::integral_constant<int, 6>{}); return;
        case 5: run_pq4_i8mm(std::integral_constant<int, 5>{}); return;
        case 4: run_pq4_i8mm(std::integral_constant<int, 4>{}); return;
        case 3: run_pq4_i8mm(std::integral_constant<int, 3>{}); return;
        default: run_pq4_i8mm(std::integral_constant<int, 2>{}); return;
    }
#else
    auto run_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t acc_b[BF];
        for (int b = 0; b < BF; ++b) acc_b[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const uint8_t * pf = reinterpret_cast<const uint8_t *>(t + i + 2);
                prefetch_l1(pf + 0); prefetch_l1(pf + 128); prefetch_l1(pf + 256);
                prefetch_l1(pf + 384); prefetch_l1(pf + 512);
            }
            const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].dmin)));
            uint32_t sr[12];
            std::memcpy(sr, t[i].scales, 48);
            uint32_t sc4[8], m4[8];
            for (int k = 0; k < 4; ++k) {
                sc4[k]     = sr[k]     & 0x3F3F3F3Fu;
                m4[k]      = sr[k + 4] & 0x3F3F3F3Fu;
                sc4[k + 4] = (sr[k + 8] & 0x0F0F0F0Fu) | ((sr[k]     >> 2) & 0x30303030u);
                m4[k + 4]  = ((sr[k + 8] >> 4) & 0x0F0F0F0Fu) | ((sr[k + 4] >> 2) & 0x30303030u);
            }
            {
                int32x4_t sumi[BF];
                for (int b = 0; b < BF; ++b) sumi[b] = vdupq_n_s32(0);
                for (int j = 0; j < 4; ++j) {
                    const int is = 2 * j;
                    const int32x4_t vsc1 = u8x4_s32(sc4[is + 0]);
                    {
                        const int8x16_t w0a = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(t[i].qs[j][0] +  0), m4b));
                        const int8x16_t w0b = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(t[i].qs[j][0] + 16), m4b));
                        const int8x16_t w1a = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(t[i].qs[j][1] +  0), m4b));
                        const int8x16_t w1b = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(t[i].qs[j][1] + 16), m4b));
                        const int8x16_t w2a = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(t[i].qs[j][2] +  0), m4b));
                        const int8x16_t w2b = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(t[i].qs[j][2] + 16), m4b));
                        const int8x16_t w3a = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(t[i].qs[j][3] +  0), m4b));
                        const int8x16_t w3b = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(t[i].qs[j][3] + 16), m4b));
                        for (int b = 0; b < BF; ++b) {
                            const int8_t * q8 = ys[b][i].qs + j * 64;
                            const int8x16_t y0 = vld1q_s8(q8 + 0), y1 = vld1q_s8(q8 + 16);
                            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0a, y0), w0b, y1);
                            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1a, y0), w1b, y1);
                            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2a, y0), w2b, y1);
                            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3a, y0), w3b, y1);
                            sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vsc1);
                        }
                    }
                    const int32x4_t vsc2 = u8x4_s32(sc4[is + 1]);
                    {
                        const int8x16_t w0a = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(t[i].qs[j][0] +  0), 4));
                        const int8x16_t w0b = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(t[i].qs[j][0] + 16), 4));
                        const int8x16_t w1a = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(t[i].qs[j][1] +  0), 4));
                        const int8x16_t w1b = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(t[i].qs[j][1] + 16), 4));
                        const int8x16_t w2a = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(t[i].qs[j][2] +  0), 4));
                        const int8x16_t w2b = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(t[i].qs[j][2] + 16), 4));
                        const int8x16_t w3a = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(t[i].qs[j][3] +  0), 4));
                        const int8x16_t w3b = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(t[i].qs[j][3] + 16), 4));
                        for (int b = 0; b < BF; ++b) {
                            const int8_t * q8 = ys[b][i].qs + j * 64 + 32;
                            const int8x16_t y0 = vld1q_s8(q8 + 0), y1 = vld1q_s8(q8 + 16);
                            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0a, y0), w0b, y1);
                            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1a, y0), w1b, y1);
                            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2a, y0), w2b, y1);
                            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3a, y0), w3b, y1);
                            sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vsc2);
                        }
                    }
                }
                for (int b = 0; b < BF; ++b) {
                    acc_b[b] = vfmaq_f32(acc_b[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
                }
            }
            {
                int32x4_t smin[BF];
                for (int b = 0; b < BF; ++b) smin[b] = vdupq_n_s32(0);
                for (int is = 0; is < 8; ++is) {
                    const int32x4_t vm = u8x4_s32(m4[is]);
                    for (int b = 0; b < BF; ++b) {
                        const int32_t bs = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                        smin[b] = vmlaq_n_s32(smin[b], vm, bs);
                    }
                }
                for (int b = 0; b < BF; ++b) {
                    acc_b[b] = vfmsq_f32(acc_b[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, ys[b][i].d));
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc_b[b]);
    };
    switch (B) {
        case 8: run_bf(std::integral_constant<int, 8>{}); return;
        case 7: run_bf(std::integral_constant<int, 7>{}); return;
        case 6: run_bf(std::integral_constant<int, 6>{}); return;
        case 5: run_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_bf(std::integral_constant<int, 3>{}); return;
        default: run_bf(std::integral_constant<int, 2>{}); return;
    }
#endif
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    float acc[5][4] = {};
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char * pf = reinterpret_cast<const char *>(t + i + 2);
            _mm_prefetch(pf + 0, _MM_HINT_T0); _mm_prefetch(pf + 256, _MM_HINT_T0); _mm_prefetch(pf + 512, _MM_HINT_T0);
        }
        uint32_t sr[12];
        std::memcpy(sr, t[i].scales, 48);
        uint32_t sc4[8], m4[8];
        for (int k = 0; k < 4; ++k) {
            sc4[k]     = sr[k]     & 0x3F3F3F3Fu;
            m4[k]      = sr[k + 4] & 0x3F3F3F3Fu;
            sc4[k + 4] = (sr[k + 8] & 0x0F0F0F0Fu) | ((sr[k]     >> 2) & 0x30303030u);
            m4[k + 4]  = ((sr[k + 8] >> 4) & 0x0F0F0F0Fu) | ((sr[k + 4] >> 2) & 0x30303030u);
        }
        __m256i sumi_v[5][4];
        int32_t smin[5][4] = {};
        for (int b = 0; b < B; ++b) for (int r = 0; r < 4; ++r) sumi_v[b][r] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            for (int r = 0; r < 4; ++r) {
                const uint8_t s1  = static_cast<uint8_t>((sc4[is + 0] >> (8 * r)) & 0xFFu);
                const uint8_t mm1 = static_cast<uint8_t>((m4[is + 0]  >> (8 * r)) & 0xFFu);
                const uint8_t s2  = static_cast<uint8_t>((sc4[is + 1] >> (8 * r)) & 0xFFu);
                const uint8_t mm2 = static_cast<uint8_t>((m4[is + 1]  >> (8 * r)) & 0xFFu);
                const __m256i vsc1 = _mm256_set1_epi16(s1), vsc2 = _mm256_set1_epi16(s2);
                const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(t[i].qs[j][r]));
                const __m256i blo = _mm256_and_si256(bv, m4b);
                const __m256i bhi = _mm256_and_si256(_mm256_srli_epi16(bv, 4), m4b);
                for (int b = 0; b < B; ++b) {
                    const int32_t bs1 = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                    const int32_t bs2 = ys[b][i].bsums[2 * is + 2] + ys[b][i].bsums[2 * is + 3];
                    smin[b][r] += mm1 * bs1 + mm2 * bs2;
                    const int8_t * q8 = ys[b][i].qs + j * 64;
                    const __m256i p1 = _mm256_maddubs_epi16(blo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0)));
                    const __m256i p2 = _mm256_maddubs_epi16(bhi, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32)));
                    sumi_v[b][r] = _mm256_add_epi32(sumi_v[b][r], _mm256_madd_epi16(p1, vsc1));
                    sumi_v[b][r] = _mm256_add_epi32(sumi_v[b][r], _mm256_madd_epi16(p2, vsc2));
                }
            }
        }
        float fd[4], fdm[4];
        for (int r = 0; r < 4; ++r) { fd[r] = fp16_to_fp32(t[i].d[r]); fdm[r] = fp16_to_fp32(t[i].dmin[r]); }
        for (int b = 0; b < B; ++b) {
            const float dy = ys[b][i].d;
            for (int r = 0; r < 4; ++r) {
                acc[b][r] = std::fmaf(fd[r] * dy, static_cast<float>(avx2_hsum_epi32(sumi_v[b][r])), acc[b][r]);
                acc[b][r] = std::fmaf(-(fdm[r] * dy), static_cast<float>(smin[b][r]), acc[b][r]);
            }
        }
    }
    for (int b = 0; b < B; ++b) for (int r = 0; r < 4; ++r) dsts[b][row_off + r] = acc[b][r];
#else
    for (int b = 0; b < B; ++b) dot_packed_q4_K_q8_K_4r(nb, dsts[b] + row_off, t, ys[b]);
#endif
}

inline void matvec_packed_q4_K_batch(const PackedQ4_K & m, int r0, int r1,
                                     const BlockQ8_K * const * ys, int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q4_K(m, r0, r1, ys[0], dsts[0]);
        return;
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int bstep = (B <= 8) ? B : 4;
#else
    const int bstep = 4;
#endif
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const TileQ4_K_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            dot_packed_q4_K_q8_K_4r_bn(m.nb, bn, dsts + b0, r, t, ys + b0);
        }
    }
    if (r < r1) {
        const TileQ4_K_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        float tmp[8][4];
        float * tptrs[8] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7] };
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            dot_packed_q4_K_q8_K_4r_bn(m.nb, bn, tptrs, 0, t, ys + b0);
            for (int b = 0; b < bn; ++b) {
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
            }
        }
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
inline void dot_packed_q4_K_q8_K_4r_bn_i8mm_pairs(int nb, int B, float * const * dsts, int row_off,
                                                  const TileQ4_K_4r * __restrict t,
                                                  const BlockQ8_K_Pair * const * pairs) {
    if (B <= 1) return;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    auto u8x4_s32 = [](uint32_t p4) -> int32x4_t {
        uint16x8_t v16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(p4)));
        return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v16)));
    };
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto run_pq4_pairs = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        constexpr int NP = (BF + 1) / 2;
        float32x4_t acc_b[BF];
        for (int b = 0; b < BF; ++b) acc_b[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const uint8_t * pf = reinterpret_cast<const uint8_t *>(t + i + 2);
                prefetch_l1(pf + 0); prefetch_l1(pf + 128); prefetch_l1(pf + 256);
                prefetch_l1(pf + 384); prefetch_l1(pf + 512);
            }
            const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].dmin)));
            uint32_t sr[12];
            std::memcpy(sr, t[i].scales, 48);
            uint32_t sc4[8], m4[8];
            for (int k = 0; k < 4; ++k) {
                sc4[k]     = sr[k]     & 0x3F3F3F3Fu;
                m4[k]      = sr[k + 4] & 0x3F3F3F3Fu;
                sc4[k + 4] = (sr[k + 8] & 0x0F0F0F0Fu) | ((sr[k]     >> 2) & 0x30303030u);
                m4[k + 4]  = ((sr[k + 8] >> 4) & 0x0F0F0F0Fu) | ((sr[k + 4] >> 2) & 0x30303030u);
            }
            {
                int32x4_t sumi[BF];
                for (int b = 0; b < BF; ++b) sumi[b] = vdupq_n_s32(0);
                for (int j = 0; j < 4; ++j) {
                    const int is = 2 * j;
                    auto run_half = [&](bool hi_nib, int sub0, int32x4_t vsc) {
                        int32x4_t c01[NP];
                        {
                            const uint8x16_t r0a = vld1q_u8(t[i].qs[j][0] +  0), r0b = vld1q_u8(t[i].qs[j][0] + 16);
                            const uint8x16_t r1a = vld1q_u8(t[i].qs[j][1] +  0), r1b = vld1q_u8(t[i].qs[j][1] + 16);
                            const int8x16_t w0a = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(r0a, 4)) : vreinterpretq_s8_u8(vandq_u8(r0a, m4b));
                            const int8x16_t w0b = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(r0b, 4)) : vreinterpretq_s8_u8(vandq_u8(r0b, m4b));
                            const int8x16_t w1a = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(r1a, 4)) : vreinterpretq_s8_u8(vandq_u8(r1a, m4b));
                            const int8x16_t w1b = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(r1b, 4)) : vreinterpretq_s8_u8(vandq_u8(r1b, m4b));
                            const int8x16_t a0 = pack2_lo(w0a, w1a), a1 = pack2_hi(w0a, w1a);
                            const int8x16_t a2 = pack2_lo(w0b, w1b), a3 = pack2_hi(w0b, w1b);
                            for (int k = 0; k < NP; ++k) {
                                const BlockQ8_K_Pair & pr = pairs[k][i];
                                int32x4_t c = vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(pr.qs[sub0][0]));
                                c = vmmlaq_s32(c, a1, vld1q_s8(pr.qs[sub0][1]));
                                c = vmmlaq_s32(c, a2, vld1q_s8(pr.qs[sub0 + 1][0]));
                                c01[k] = vmmlaq_s32(c, a3, vld1q_s8(pr.qs[sub0 + 1][1]));
                            }
                        }
                        {
                            const uint8x16_t r2a = vld1q_u8(t[i].qs[j][2] +  0), r2b = vld1q_u8(t[i].qs[j][2] + 16);
                            const uint8x16_t r3a = vld1q_u8(t[i].qs[j][3] +  0), r3b = vld1q_u8(t[i].qs[j][3] + 16);
                            const int8x16_t w2a = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(r2a, 4)) : vreinterpretq_s8_u8(vandq_u8(r2a, m4b));
                            const int8x16_t w2b = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(r2b, 4)) : vreinterpretq_s8_u8(vandq_u8(r2b, m4b));
                            const int8x16_t w3a = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(r3a, 4)) : vreinterpretq_s8_u8(vandq_u8(r3a, m4b));
                            const int8x16_t w3b = hi_nib ? vreinterpretq_s8_u8(vshrq_n_u8(r3b, 4)) : vreinterpretq_s8_u8(vandq_u8(r3b, m4b));
                            const int8x16_t a0 = pack2_lo(w2a, w3a), a1 = pack2_hi(w2a, w3a);
                            const int8x16_t a2 = pack2_lo(w2b, w3b), a3 = pack2_hi(w2b, w3b);
                            for (int k = 0; k < NP; ++k) {
                                const BlockQ8_K_Pair & pr = pairs[k][i];
                                const int p0 = 2 * k;
                                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), a0, vld1q_s8(pr.qs[sub0][0]));
                                c23 = vmmlaq_s32(c23, a1, vld1q_s8(pr.qs[sub0][1]));
                                c23 = vmmlaq_s32(c23, a2, vld1q_s8(pr.qs[sub0 + 1][0]));
                                c23 = vmmlaq_s32(c23, a3, vld1q_s8(pr.qs[sub0 + 1][1]));
                                sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01[k], c23), vsc);
                                if (p0 + 1 < BF) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01[k], c23), vsc);
                            }
                        }
                    };
                    run_half(false, j * 4 + 0, u8x4_s32(sc4[is + 0]));
                    run_half(true,  j * 4 + 2, u8x4_s32(sc4[is + 1]));
                }
                for (int k = 0; k < NP; ++k) {
                    const int p0 = 2 * k;
                    acc_b[p0] = vfmaq_f32(acc_b[p0], vcvtq_f32_s32(sumi[p0]), vmulq_n_f32(vd_b, pairs[k][i].d_a));
                    if (p0 + 1 < BF) {
                        acc_b[p0 + 1] = vfmaq_f32(acc_b[p0 + 1], vcvtq_f32_s32(sumi[p0 + 1]), vmulq_n_f32(vd_b, pairs[k][i].d_b));
                    }
                }
            }
            {
                int32x4_t smin[BF];
                for (int b = 0; b < BF; ++b) smin[b] = vdupq_n_s32(0);
                for (int is = 0; is < 8; ++is) {
                    const int32x4_t vm = u8x4_s32(m4[is]);
                    for (int k = 0; k < NP; ++k) {
                        const BlockQ8_K_Pair & pr = pairs[k][i];
                        const int p0 = 2 * k;
                        smin[p0] = vmlaq_n_s32(smin[p0], vm, static_cast<int32_t>(pr.bsums_a[2 * is]) + pr.bsums_a[2 * is + 1]);
                        if (p0 + 1 < BF) {
                            smin[p0 + 1] = vmlaq_n_s32(smin[p0 + 1], vm, static_cast<int32_t>(pr.bsums_b[2 * is]) + pr.bsums_b[2 * is + 1]);
                        }
                    }
                }
                for (int k = 0; k < NP; ++k) {
                    const int p0 = 2 * k;
                    acc_b[p0] = vfmsq_f32(acc_b[p0], vcvtq_f32_s32(smin[p0]), vmulq_n_f32(vdm_b, pairs[k][i].d_a));
                    if (p0 + 1 < BF) {
                        acc_b[p0 + 1] = vfmsq_f32(acc_b[p0 + 1], vcvtq_f32_s32(smin[p0 + 1]), vmulq_n_f32(vdm_b, pairs[k][i].d_b));
                    }
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc_b[b]);
    };
    switch (B) {
        case 8: run_pq4_pairs(std::integral_constant<int, 8>{}); return;
        case 7: run_pq4_pairs(std::integral_constant<int, 7>{}); return;
        case 6: run_pq4_pairs(std::integral_constant<int, 6>{}); return;
        case 5: run_pq4_pairs(std::integral_constant<int, 5>{}); return;
        case 4: run_pq4_pairs(std::integral_constant<int, 4>{}); return;
        case 3: run_pq4_pairs(std::integral_constant<int, 3>{}); return;
        default: run_pq4_pairs(std::integral_constant<int, 2>{}); return;
    }
}

inline void matvec_packed_q4_K_batch_pairs(const PackedQ4_K & m, int r0, int r1,
                                           const BlockQ8_K * const * ys,
                                           const BlockQ8_K_Pair * const * pair_ptrs,
                                           int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q4_K(m, r0, r1, ys[0], dsts[0]);
        return;
    }
    const int bstep = (B <= 8) ? B : 4;
    for (int b0 = 0; b0 < B; b0 += bstep) {
        const int bn = std::min(bstep, B - b0);
        if (bn == 1) {
            matvec_packed_q4_K(m, r0, r1, ys[b0], dsts[b0]);
            continue;
        }
        const BlockQ8_K_Pair * const * pptr = pair_ptrs + (b0 / 2);
        int rr = r0;
        for (; rr + 3 < r1; rr += 4) {
            const TileQ4_K_4r * t = m.tiles + static_cast<size_t>(rr / 4) * m.nb;
            dot_packed_q4_K_q8_K_4r_bn_i8mm_pairs(m.nb, bn, dsts + b0, rr, t, pptr);
        }
        if (rr < r1) {
            const TileQ4_K_4r * t = m.tiles + static_cast<size_t>(rr / 4) * m.nb;
            float tmp[8][4];
            float * tptrs[8] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7] };
            dot_packed_q4_K_q8_K_4r_bn_i8mm_pairs(m.nb, bn, tptrs, 0, t, pptr);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; rr + j < r1; ++j) dsts[b0 + b][rr + j] = tmp[b][j];
        }
    }
}
#endif

// ============================================================================
// Batched Contiguous 4-Row TileQ6_K_4r x Q8_K GEMM (0-ULP exact, 1-pass B=2..8!)
// ============================================================================
inline void dot_packed_q6_K_q8_K_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                       const TileQ6_K_4r * __restrict t,
                                       const BlockQ8_K * const * ys) {
    if (B == 1) {
        dot_packed_q6_K_q8_K_4r(nb, dsts[0] + row_off, t, ys[0]);
        return;
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4  = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0C = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const uint8x16_t mC0 = vdupq_n_u8(0xC0);
    auto s8x4_s32 = [](const int8_t * p4) -> int32x4_t {
        uint32_t u;
        std::memcpy(&u, p4, 4);
        const int16x8_t v16 = vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(u)));
        return vmovl_s16(vget_low_s16(v16));
    };
#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto run_pq6_i8mm = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        constexpr int NP = (BF + 1) / 2;
        float32x4_t acc_b[BF];
        for (int b = 0; b < BF; ++b) acc_b[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const uint8_t * pf = reinterpret_cast<const uint8_t *>(t + i + 2);
                prefetch_l1(pf +   0); prefetch_l1(pf + 128); prefetch_l1(pf + 256);
                prefetch_l1(pf + 384); prefetch_l1(pf + 512); prefetch_l1(pf + 640);
                prefetch_l1(pf + 768);
            }
            const float32x4_t vd_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            int32x4_t sumi[BF];
            for (int b = 0; b < BF; ++b) sumi[b] = vdupq_n_s32(0);
            for (int g = 0; g < 16; ++g) {
                const int32x4_t vsc = s8x4_s32(t[i].scales[g]);
                for (int b = 0; b < BF; ++b) {
                    sumi[b] = vmlaq_n_s32(sumi[b], vsc, static_cast<int32_t>(ys[b][i].bsums[g]));
                }
            }
            for (int b = 0; b < BF; ++b) sumi[b] = vnegq_s32(vshlq_n_s32(sumi[b], 5));

            for (int n128 = 0; n128 < 2; ++n128) {
                for (int is = 0; is < 2; ++is) {
                    const int off16 = 16 * is;
                    auto smmla_sub = [&](const int8x16_t w[4], int yoff, int32x4_t vsc) {
                        const int8x16_t a01l = pack2_lo(w[0], w[1]), a01h = pack2_hi(w[0], w[1]);
                        const int8x16_t a23l = pack2_lo(w[2], w[3]), a23h = pack2_hi(w[2], w[3]);
                        const int off = n128 * 128 + yoff + off16;
                        for (int k = 0; k < NP; ++k) {
                            const int p0 = 2 * k;
                            const bool wr2 = (p0 + 1 < BF);
                            const int8x16_t va = vld1q_s8(ys[p0][i].qs + off);
                            const int8x16_t vb = vld1q_s8(ys[wr2 ? p0 + 1 : p0][i].qs + off);
                            const int8x16_t bl = pack2_lo(va, vb), bh = pack2_hi(va, vb);
                            int32x4_t c01 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a01l, bl), a01h, bh);
                            int32x4_t c23 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a23l, bl), a23h, bh);
                            sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01, c23), vsc);
                            if (wr2) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01, c23), vsc);
                        }
                    };
                    int8x16_t qw[4];
                    for (int r = 0; r < 4; ++r)
                        qw[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(t[i].ql[n128][0][r] + off16), m4),
                                                             vshlq_n_u8(vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), m03), 4)));
                    smmla_sub(qw,  0, s8x4_s32(t[i].scales[n128 * 8 + 0 + is]));
                    for (int r = 0; r < 4; ++r)
                        qw[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(t[i].ql[n128][1][r] + off16), m4),
                                                             vshlq_n_u8(vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), m0C), 2)));
                    smmla_sub(qw, 32, s8x4_s32(t[i].scales[n128 * 8 + 2 + is]));
                    for (int r = 0; r < 4; ++r)
                        qw[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(t[i].ql[n128][0][r] + off16), 4),
                                                             vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), m30)));
                    smmla_sub(qw, 64, s8x4_s32(t[i].scales[n128 * 8 + 4 + is]));
                    for (int r = 0; r < 4; ++r)
                        qw[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(t[i].ql[n128][1][r] + off16), 4),
                                                             vshrq_n_u8(vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), mC0), 2)));
                    smmla_sub(qw, 96, s8x4_s32(t[i].scales[n128 * 8 + 6 + is]));
                }
            }
            for (int b = 0; b < BF; ++b) {
                acc_b[b] = vfmaq_f32(acc_b[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc_b[b]);
    };
    switch (B) {
        case 8: run_pq6_i8mm(std::integral_constant<int, 8>{}); return;
        case 7: run_pq6_i8mm(std::integral_constant<int, 7>{}); return;
        case 6: run_pq6_i8mm(std::integral_constant<int, 6>{}); return;
        case 5: run_pq6_i8mm(std::integral_constant<int, 5>{}); return;
        case 4: run_pq6_i8mm(std::integral_constant<int, 4>{}); return;
        case 3: run_pq6_i8mm(std::integral_constant<int, 3>{}); return;
        default: run_pq6_i8mm(std::integral_constant<int, 2>{}); return;
    }
#else
    auto run_pq6_bf = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        float32x4_t acc_b[BF];
        for (int b = 0; b < BF; ++b) acc_b[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const uint8_t * pf = reinterpret_cast<const uint8_t *>(t + i + 2);
                prefetch_l1(pf +   0); prefetch_l1(pf + 128); prefetch_l1(pf + 256);
                prefetch_l1(pf + 384); prefetch_l1(pf + 512); prefetch_l1(pf + 640);
                prefetch_l1(pf + 768);
            }
            const float32x4_t vd_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            int32x4_t sumi[BF];
            for (int b = 0; b < BF; ++b) sumi[b] = vdupq_n_s32(0);
            for (int g = 0; g < 16; ++g) {
                const int32x4_t vsc = s8x4_s32(t[i].scales[g]);
                for (int b = 0; b < BF; ++b) {
                    sumi[b] = vmlaq_n_s32(sumi[b], vsc, static_cast<int32_t>(ys[b][i].bsums[g]));
                }
            }
            for (int b = 0; b < BF; ++b) sumi[b] = vnegq_s32(vshlq_n_s32(sumi[b], 5));

            for (int n128 = 0; n128 < 2; ++n128) {
                for (int is = 0; is < 2; ++is) {
                    const int off16 = 16 * is;
                    auto dot_sub = [&](const int8x16_t q[4], int yoff, int32x4_t vsc) {
                        const int off = n128 * 128 + yoff + off16;
                        for (int b = 0; b < BF; ++b) {
                            const int8x16_t yv = vld1q_s8(ys[b][i].qs + off);
                            const int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), q[0], yv);
                            const int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), q[1], yv);
                            const int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), q[2], yv);
                            const int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), q[3], yv);
                            sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vsc);
                        }
                    };
                    int8x16_t q[4];
                    for (int r = 0; r < 4; ++r)
                        q[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(t[i].ql[n128][0][r] + off16), m4),
                                                            vshlq_n_u8(vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), m03), 4)));
                    dot_sub(q,  0, s8x4_s32(t[i].scales[n128 * 8 + 0 + is]));
                    for (int r = 0; r < 4; ++r)
                        q[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(t[i].ql[n128][1][r] + off16), m4),
                                                            vshlq_n_u8(vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), m0C), 2)));
                    dot_sub(q, 32, s8x4_s32(t[i].scales[n128 * 8 + 2 + is]));
                    for (int r = 0; r < 4; ++r)
                        q[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(t[i].ql[n128][0][r] + off16), 4),
                                                            vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), m30)));
                    dot_sub(q, 64, s8x4_s32(t[i].scales[n128 * 8 + 4 + is]));
                    for (int r = 0; r < 4; ++r)
                        q[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(t[i].ql[n128][1][r] + off16), 4),
                                                            vshrq_n_u8(vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), mC0), 2)));
                    dot_sub(q, 96, s8x4_s32(t[i].scales[n128 * 8 + 6 + is]));
                }
            }
            for (int b = 0; b < BF; ++b) {
                acc_b[b] = vfmaq_f32(acc_b[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc_b[b]);
    };
    switch (B) {
        case 8: run_pq6_bf(std::integral_constant<int, 8>{}); return;
        case 7: run_pq6_bf(std::integral_constant<int, 7>{}); return;
        case 6: run_pq6_bf(std::integral_constant<int, 6>{}); return;
        case 5: run_pq6_bf(std::integral_constant<int, 5>{}); return;
        case 4: run_pq6_bf(std::integral_constant<int, 4>{}); return;
        case 3: run_pq6_bf(std::integral_constant<int, 3>{}); return;
        default: run_pq6_bf(std::integral_constant<int, 2>{}); return;
    }
#endif
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    float acc[5][4] = {};
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char * pf = reinterpret_cast<const char *>(t + i + 2);
            _mm_prefetch(pf +   0, _MM_HINT_T0); _mm_prefetch(pf + 256, _MM_HINT_T0);
            _mm_prefetch(pf + 512, _MM_HINT_T0); _mm_prefetch(pf + 768, _MM_HINT_T0);
        }
        __m256i sumi_v[5][4];
        int32_t sum_b[5][4] = {};
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < 4; ++r) sumi_v[b][r] = _mm256_setzero_si256();
            for (int g = 0; g < 16; ++g) {
                const int32_t bs = ys[b][i].bsums[g];
                for (int r = 0; r < 4; ++r) sum_b[b][r] += static_cast<int32_t>(t[i].scales[g][r]) * bs;
            }
        }
        for (int n128 = 0; n128 < 2; ++n128) {
            const int sb = n128 * 8;
            for (int r = 0; r < 4; ++r) {
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(t[i].ql[n128][0][r]));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(t[i].ql[n128][1][r]));
                const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(t[i].qh[n128][r]));
                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m03), 4));
                const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m0C), 2));
                const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4b), _mm256_and_si256(qh0, m30));
                const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4b), _mm256_and_si256(_mm256_srli_epi16(qh0, 2), m30));
                const __m256i s01 = _mm256_set_m128i(_mm_set1_epi16(t[i].scales[sb + 1][r]), _mm_set1_epi16(t[i].scales[sb + 0][r]));
                const __m256i s23 = _mm256_set_m128i(_mm_set1_epi16(t[i].scales[sb + 3][r]), _mm_set1_epi16(t[i].scales[sb + 2][r]));
                const __m256i s45 = _mm256_set_m128i(_mm_set1_epi16(t[i].scales[sb + 5][r]), _mm_set1_epi16(t[i].scales[sb + 4][r]));
                const __m256i s67 = _mm256_set_m128i(_mm_set1_epi16(t[i].scales[sb + 7][r]), _mm_set1_epi16(t[i].scales[sb + 6][r]));
                for (int b = 0; b < B; ++b) {
                    const int8_t * q8 = ys[b][i].qs + n128 * 128;
                    sumi_v[b][r] = _mm256_add_epi32(sumi_v[b][r], _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0))), s01));
                    sumi_v[b][r] = _mm256_add_epi32(sumi_v[b][r], _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32))), s23));
                    sumi_v[b][r] = _mm256_add_epi32(sumi_v[b][r], _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 64))), s45));
                    sumi_v[b][r] = _mm256_add_epi32(sumi_v[b][r], _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 96))), s67));
                }
            }
        }
        float fd[4];
        for (int r = 0; r < 4; ++r) fd[r] = fp16_to_fp32(t[i].d[r]);
        for (int b = 0; b < B; ++b) {
            const float dy = ys[b][i].d;
            for (int r = 0; r < 4; ++r) {
                acc[b][r] = std::fmaf(fd[r] * dy, static_cast<float>(avx2_hsum_epi32(sumi_v[b][r]) - 32 * sum_b[b][r]), acc[b][r]);
            }
        }
    }
    for (int b = 0; b < B; ++b) for (int r = 0; r < 4; ++r) dsts[b][row_off + r] = acc[b][r];
#else
    for (int b = 0; b < B; ++b) dot_packed_q6_K_q8_K_4r(nb, dsts[b] + row_off, t, ys[b]);
#endif
}

inline void matvec_packed_q6_K_batch(const PackedQ6_K & m, int r0, int r1,
                                     const BlockQ8_K * const * ys, int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q6_K(m, r0, r1, ys[0], dsts[0]);
        return;
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int bstep = (B <= 8) ? B : 4;
#else
    const int bstep = 4;
#endif
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const TileQ6_K_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            dot_packed_q6_K_q8_K_4r_bn(m.nb, bn, dsts + b0, r, t, ys + b0);
        }
    }
    if (r < r1) {
        const TileQ6_K_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        float tmp[8][4];
        float * tptrs[8] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7] };
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int bn = std::min(bstep, B - b0);
            dot_packed_q6_K_q8_K_4r_bn(m.nb, bn, tptrs, 0, t, ys + b0);
            for (int b = 0; b < bn; ++b) {
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
            }
        }
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
inline void dot_packed_q6_K_q8_K_4r_bn_i8mm_pairs(int nb, int B, float * const * dsts, int row_off,
                                                  const TileQ6_K_4r * __restrict t,
                                                  const BlockQ8_K_Pair * const * pairs) {
    if (B <= 1) return;
    const uint8x16_t m4  = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0C = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const uint8x16_t mC0 = vdupq_n_u8(0xC0);
    auto s8x4_s32 = [](const int8_t * p4) -> int32x4_t {
        uint32_t u;
        std::memcpy(&u, p4, 4);
        const int16x8_t v16 = vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(u)));
        return vmovl_s16(vget_low_s16(v16));
    };
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto run_pq6_pairs = [&](auto tag) {
        constexpr int BF = decltype(tag)::value;
        constexpr int NP = (BF + 1) / 2;
        float32x4_t acc_b[BF];
        for (int b = 0; b < BF; ++b) acc_b[b] = vdupq_n_f32(0);
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const uint8_t * pf = reinterpret_cast<const uint8_t *>(t + i + 2);
                prefetch_l1(pf +   0); prefetch_l1(pf + 128); prefetch_l1(pf + 256);
                prefetch_l1(pf + 384); prefetch_l1(pf + 512); prefetch_l1(pf + 640);
                prefetch_l1(pf + 768);
            }
            const float32x4_t vd_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            int32x4_t sumi[BF];
            for (int b = 0; b < BF; ++b) sumi[b] = vdupq_n_s32(0);
            for (int g = 0; g < 16; ++g) {
                const int32x4_t vsc = s8x4_s32(t[i].scales[g]);
                for (int k = 0; k < NP; ++k) {
                    const BlockQ8_K_Pair & pr = pairs[k][i];
                    const int p0 = 2 * k;
                    sumi[p0] = vmlaq_n_s32(sumi[p0], vsc, static_cast<int32_t>(pr.bsums_a[g]));
                    if (p0 + 1 < BF) sumi[p0 + 1] = vmlaq_n_s32(sumi[p0 + 1], vsc, static_cast<int32_t>(pr.bsums_b[g]));
                }
            }
            for (int b = 0; b < BF; ++b) sumi[b] = vnegq_s32(vshlq_n_s32(sumi[b], 5));

            for (int n128 = 0; n128 < 2; ++n128) {
                for (int is = 0; is < 2; ++is) {
                    const int off16 = 16 * is;
                    auto smmla_sub = [&](const int8x16_t w[4], int sub, int32x4_t vsc) {
                        const int8x16_t a01l = pack2_lo(w[0], w[1]), a01h = pack2_hi(w[0], w[1]);
                        const int8x16_t a23l = pack2_lo(w[2], w[3]), a23h = pack2_hi(w[2], w[3]);
                        for (int k = 0; k < NP; ++k) {
                            const BlockQ8_K_Pair & pr = pairs[k][i];
                            const int p0 = 2 * k;
                            const int8x16_t bl = vld1q_s8(pr.qs[sub][0]);
                            const int8x16_t bh = vld1q_s8(pr.qs[sub][1]);
                            int32x4_t c01 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a01l, bl), a01h, bh);
                            int32x4_t c23 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a23l, bl), a23h, bh);
                            sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01, c23), vsc);
                            if (p0 + 1 < BF) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01, c23), vsc);
                        }
                    };
                    int8x16_t qw[4];
                    for (int r = 0; r < 4; ++r)
                        qw[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(t[i].ql[n128][0][r] + off16), m4),
                                                             vshlq_n_u8(vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), m03), 4)));
                    smmla_sub(qw, n128 * 8 + 0 + is, s8x4_s32(t[i].scales[n128 * 8 + 0 + is]));
                    for (int r = 0; r < 4; ++r)
                        qw[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(t[i].ql[n128][1][r] + off16), m4),
                                                             vshlq_n_u8(vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), m0C), 2)));
                    smmla_sub(qw, n128 * 8 + 2 + is, s8x4_s32(t[i].scales[n128 * 8 + 2 + is]));
                    for (int r = 0; r < 4; ++r)
                        qw[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(t[i].ql[n128][0][r] + off16), 4),
                                                             vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), m30)));
                    smmla_sub(qw, n128 * 8 + 4 + is, s8x4_s32(t[i].scales[n128 * 8 + 4 + is]));
                    for (int r = 0; r < 4; ++r)
                        qw[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(t[i].ql[n128][1][r] + off16), 4),
                                                             vshrq_n_u8(vandq_u8(vld1q_u8(t[i].qh[n128][r] + off16), mC0), 2)));
                    smmla_sub(qw, n128 * 8 + 6 + is, s8x4_s32(t[i].scales[n128 * 8 + 6 + is]));
                }
            }
            for (int k = 0; k < NP; ++k) {
                const int p0 = 2 * k;
                acc_b[p0] = vfmaq_f32(acc_b[p0], vcvtq_f32_s32(sumi[p0]), vmulq_n_f32(vd_b, pairs[k][i].d_a));
                if (p0 + 1 < BF) {
                    acc_b[p0 + 1] = vfmaq_f32(acc_b[p0 + 1], vcvtq_f32_s32(sumi[p0 + 1]), vmulq_n_f32(vd_b, pairs[k][i].d_b));
                }
            }
        }
        for (int b = 0; b < BF; ++b) vst1q_f32(dsts[b] + row_off, acc_b[b]);
    };
    switch (B) {
        case 8: run_pq6_pairs(std::integral_constant<int, 8>{}); return;
        case 7: run_pq6_pairs(std::integral_constant<int, 7>{}); return;
        case 6: run_pq6_pairs(std::integral_constant<int, 6>{}); return;
        case 5: run_pq6_pairs(std::integral_constant<int, 5>{}); return;
        case 4: run_pq6_pairs(std::integral_constant<int, 4>{}); return;
        case 3: run_pq6_pairs(std::integral_constant<int, 3>{}); return;
        default: run_pq6_pairs(std::integral_constant<int, 2>{}); return;
    }
}

inline void matvec_packed_q6_K_batch_pairs(const PackedQ6_K & m, int r0, int r1,
                                           const BlockQ8_K * const * ys,
                                           const BlockQ8_K_Pair * const * pair_ptrs,
                                           int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q6_K(m, r0, r1, ys[0], dsts[0]);
        return;
    }
    const int bstep = (B <= 8) ? B : 4;
    for (int b0 = 0; b0 < B; b0 += bstep) {
        const int bn = std::min(bstep, B - b0);
        if (bn == 1) {
            matvec_packed_q6_K(m, r0, r1, ys[b0], dsts[b0]);
            continue;
        }
        const BlockQ8_K_Pair * const * pptr = pair_ptrs + (b0 / 2);
        int rr = r0;
        for (; rr + 3 < r1; rr += 4) {
            const TileQ6_K_4r * t = m.tiles + static_cast<size_t>(rr / 4) * m.nb;
            dot_packed_q6_K_q8_K_4r_bn_i8mm_pairs(m.nb, bn, dsts + b0, rr, t, pptr);
        }
        if (rr < r1) {
            const TileQ6_K_4r * t = m.tiles + static_cast<size_t>(rr / 4) * m.nb;
            float tmp[8][4];
            float * tptrs[8] = { tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7] };
            dot_packed_q6_K_q8_K_4r_bn_i8mm_pairs(m.nb, bn, tptrs, 0, t, pptr);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; rr + j < r1; ++j) dsts[b0 + b][rr + j] = tmp[b][j];
        }
    }
}
#endif

} // namespace qc
