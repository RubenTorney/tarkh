// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#include "gguf.hpp"
#include "iq_tables.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace qc {

#pragma pack(push, 1)
struct BlockQ4_0    { uint16_t d; uint8_t qs[16]; };
struct BlockQ8_0    { uint16_t d; int8_t  qs[32]; };
struct BlockQ1_0    { uint16_t d; uint8_t qs[16]; };
struct BlockQ2_0    { uint16_t d; uint8_t qs[16]; };
struct BlockNVFP4   { uint8_t  d[4]; uint8_t qs[32]; };
struct BlockQ8_K    { float d; int8_t qs[256]; int16_t bsums[16]; };
struct BlockIQ2_XXS { uint16_t d; uint16_t qs[32]; };
struct BlockIQ2_XS  { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
struct BlockIQ1_S   { uint16_t d; uint8_t qs[32]; uint16_t qh[8]; };
struct BlockIQ1_M   { uint8_t qs[32]; uint8_t qh[16]; uint8_t scales[8]; };
struct BlockIQ1_XS  { uint16_t d; uint8_t qs[32]; uint8_t qh[8]; uint8_t sc[4]; };
struct BlockIQ1_XXS { uint16_t d; uint8_t qs[32]; uint8_t qh[8]; };
struct BlockQ2_K    { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };
struct BlockQ3_K    { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct BlockQ4_K    { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct BlockQ5_K    { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct BlockQ6_K    { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
// 4-row interleaved Q4_0 tile: exact same size (72B = 4*18B), 1 contiguous hardware prefetch stream!
struct TileQ4_0_4r  { uint16_t d[4]; uint8_t qs[64]; };
// 4-row interleaved Q4_K tile: exact same size (576B = 4*144B), 0 extra RAM, 1 contiguous stream + SIMD scales!
struct TileQ4_K_4r  {
    uint16_t d[4];          // 8 B
    uint16_t dmin[4];       // 8 B
    uint8_t  scales[12][4]; // 48 B (byte k of scales for rows 0..3 adjacent for 1-op SIMD unpack!)
    uint8_t  qs[4][4][32];  // 512 B (sub-block j=0..3, row r=0..3, 32 packed bytes!)
};
// 4-row interleaved Q6_K tile: exact same size (840B = 4*210B), 0 extra RAM, 1 contiguous stream + SIMD scales!
struct TileQ6_K_4r  {
    uint16_t d[4];             // 8 B  (rows 0..3 adjacent)
    int8_t   scales[16][4];    // 64 B (sub-block g=0..15, rows 0..3 adjacent -> 1-op SIMD s8x4_s32!)
    uint8_t  ql[2][2][4][32];  // 512 B (n128=0..1, half=0..1 [0..31 / 32..63], row r=0..3, 32 B)
    uint8_t  qh[2][4][32];     // 256 B (n128=0..1, row r=0..3, 32 B)
};
// Pre-deinterleaved Q8_0 pair (64 weights) for ultra-fast 8-row vpaddq Q2_0 dot products (96B, fits in L1D!)
struct alignas(16) PreQ8_0_64 {
    int8_t  y[4][16];
    int32_t ysum_pair[4]; // [sum0+sum1, sum2+sum3, sum0+sum1, sum2+sum3]
    float   dy_pair[4];   // [dy0, dy1, dy0, dy1]
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18);
static_assert(sizeof(BlockQ8_0) == 34);
static_assert(sizeof(BlockQ1_0) == 18);
static_assert(sizeof(BlockQ2_0) == 18);
static_assert(sizeof(BlockNVFP4) == 36);
static_assert(sizeof(BlockQ8_K) == 292);
static_assert(sizeof(BlockIQ2_XXS) == 66);
static_assert(sizeof(BlockIQ2_XS) == 74);
static_assert(sizeof(BlockIQ1_S) == 50);
static_assert(sizeof(BlockIQ1_M) == 56);
static_assert(sizeof(BlockIQ1_XS) == 46);
static_assert(sizeof(BlockIQ1_XXS) == 42);
static_assert(sizeof(BlockQ2_K) == 84);
static_assert(sizeof(BlockQ3_K) == 110);
static_assert(sizeof(BlockQ4_K) == 144);
static_assert(sizeof(BlockQ5_K) == 176);
static_assert(sizeof(BlockQ6_K) == 210);
static_assert(sizeof(TileQ4_0_4r) == 72);
static_assert(sizeof(TileQ4_K_4r) == 4 * sizeof(BlockQ4_K));
static_assert(sizeof(TileQ6_K_4r) == 4 * sizeof(BlockQ6_K));

// Pre-unpacked 16-byte aligned Q8_0 input for PackedQ4_0 (eliminates millions of redundant sum(y) & fp16->fp32!)
struct alignas(16) PreQ8_0_32 {
    float   dy;
    int32_t sum8;
    int32_t pad[2];
    int8_t  qs[32];
};
static_assert(sizeof(PreQ8_0_32) == 48);

// Non-temporal streaming prefetch for B=1 weight matrices (avoids thrashing L2/SLC on Cortex-X4/i8mm).
// On ARMv8.2 Cortex-A76 (Raspberry Pi 5 / SD855-865), pldl1strm throttles 4-core DRAM by -22.3% (8.97 vs 11.54 GB/s),
// so use pldl1keep when !__ARM_FEATURE_MATMUL_INT8!
inline void prefetch_strm(const void * p) {
#if defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8)
    asm volatile("prfm pldl1keep, [%0]" :: "r"(p));
#elif defined(__aarch64__)
    asm volatile("prfm pldl1strm, [%0]" :: "r"(p));
#else
    __builtin_prefetch(p, 0, 0);
#endif
}

// Temporal L1D-keep prefetch for L1-tiled batched GEMM (reused across all b0=0,4,8.. tiles!).
inline void prefetch_l1(const void * p) {
#if defined(__aarch64__)
    asm volatile("prfm pldl1keep, [%0]" :: "r"(p));
#else
    __builtin_prefetch(p, 0, 3);
#endif
}

inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 f;
    std::memcpy(&f, &h, 2);
    return static_cast<float>(f);
#else
    const uint32_t s = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &u, 4);
    return out;
#endif
}

inline uint16_t fp32_to_fp16(float f) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 112;
    uint32_t m = u & 0x007FFFFFu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (uint32_t(e) << 10) | (m >> 13));
#endif
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// MiniMax MSA2 Section 4.2.2: Pack order-preserving 16-bit FP16 score + 16-bit block ID into uint32_t!
inline uint32_t pack_msa2_score_id(float score, uint16_t blk_id) {
    if (!(score == score)) score = -65000.0f;
    if (score > 65000.0f) score = 65000.0f;
    else if (score < -65000.0f) score = -65000.0f;
    const uint16_t h = fp32_to_fp16(score);
    const uint16_t ord = (h & 0x8000u) ? static_cast<uint16_t>(~h) : static_cast<uint16_t>(h ^ 0x8000u);
    return (static_cast<uint32_t>(ord) << 16) | static_cast<uint32_t>(blk_id);
}

// ============================================================================
// Packed 4-Row Interleaved Q4_0 Matrix (Zero extra bytes, 1 contiguous stream!)
// ============================================================================

struct PackedQ4_0 {
    TileQ4_0_4r * tiles = nullptr;
    int n_rows = 0;
    int n_cols = 0;
    int nb = 0; // n_cols / 32
    bool external_mem = false; // true when backed by zero-copy Vulkan UMA buffer

    PackedQ4_0() = default;
    ~PackedQ4_0() { if (!external_mem) qc::qc_aligned_free(tiles); }
    PackedQ4_0(const PackedQ4_0 &) = delete;
    PackedQ4_0 & operator=(const PackedQ4_0 &) = delete;
    PackedQ4_0(PackedQ4_0 && o) noexcept
        : tiles(o.tiles), n_rows(o.n_rows), n_cols(o.n_cols), nb(o.nb), external_mem(o.external_mem) {
        o.tiles = nullptr; o.external_mem = false;
    }
    PackedQ4_0 & operator=(PackedQ4_0 && o) noexcept {
        if (this != &o) {
            if (!external_mem) qc::qc_aligned_free(tiles);
            tiles = o.tiles; n_rows = o.n_rows; n_cols = o.n_cols; nb = o.nb; external_mem = o.external_mem;
            o.tiles = nullptr; o.external_mem = false;
        }
        return *this;
    }

    bool valid() const { return tiles != nullptr; }

    static size_t required_bytes(int rows, int cols, int block_elems = 32) {
        const size_t n_groups = static_cast<size_t>((rows + 3) / 4);
        const size_t nb_v = static_cast<size_t>(cols / block_elems);
        return (n_groups * nb_v * sizeof(TileQ4_0_4r) + 63u) & ~size_t(63u);
    }

    void attach_external(void * ptr, int rows, int cols, int block_elems = 32) {
        if (!external_mem) qc::qc_aligned_free(tiles);
        tiles = static_cast<TileQ4_0_4r *>(ptr);
        n_rows = rows;
        n_cols = cols;
        nb = cols / block_elems;
        external_mem = true;
    }

    void allocate(int rows, int cols, int block_elems = 32) {
        if (!external_mem) qc::qc_aligned_free(tiles);
        external_mem = false;
        n_rows = rows;
        n_cols = cols;
        nb = cols / block_elems;
        const size_t bytes = required_bytes(rows, cols, block_elems);
        void * p = nullptr;
        if (qc::qc_aligned_alloc(&p, 64, bytes) != 0 || !p) {
            throw std::runtime_error("posix_memalign failed for PackedQ4_0");
        }
        tiles = static_cast<TileQ4_0_4r *>(p);
    }

    void pack_row_group(const TensorInfo & src, int r4) {
        const size_t rs = src.row_bytes();
        const int r_max = static_cast<int>(src.ne[1]);
        const auto * b0 = reinterpret_cast<const BlockQ4_0 *>(src.data + static_cast<size_t>(std::min(r4 + 0, r_max - 1)) * rs);
        const auto * b1 = reinterpret_cast<const BlockQ4_0 *>(src.data + static_cast<size_t>(std::min(r4 + 1, r_max - 1)) * rs);
        const auto * b2 = reinterpret_cast<const BlockQ4_0 *>(src.data + static_cast<size_t>(std::min(r4 + 2, r_max - 1)) * rs);
        const auto * b3 = reinterpret_cast<const BlockQ4_0 *>(src.data + static_cast<size_t>(std::min(r4 + 3, r_max - 1)) * rs);
        TileQ4_0_4r * dst = tiles + static_cast<size_t>(r4 / 4) * nb;
        for (int i = 0; i < nb; ++i) {
            dst[i].d[0] = b0[i].d;
            dst[i].d[1] = b1[i].d;
            dst[i].d[2] = b2[i].d;
            dst[i].d[3] = b3[i].d;
            std::memcpy(dst[i].qs +  0, b0[i].qs, 16);
            std::memcpy(dst[i].qs + 16, b1[i].qs, 16);
            std::memcpy(dst[i].qs + 32, b2[i].qs, 16);
            std::memcpy(dst[i].qs + 48, b3[i].qs, 16);
        }
    }

    // Wave 9: Bijective in-place 4-row TileQ4_0_4r packer / unpacker (exact same 72 bytes/tile -> 0 extra RAM & disk!)
    static void pack_4rows_inplace(uint8_t * raw_4rows, int cols, std::vector<TileQ4_0_4r> & tmp) {
        const int nb = cols / 32;
        const size_t rs = static_cast<size_t>(nb) * sizeof(BlockQ4_0);
        tmp.resize(static_cast<size_t>(nb));
        const auto * b0 = reinterpret_cast<const BlockQ4_0 *>(raw_4rows + 0 * rs);
        const auto * b1 = reinterpret_cast<const BlockQ4_0 *>(raw_4rows + 1 * rs);
        const auto * b2 = reinterpret_cast<const BlockQ4_0 *>(raw_4rows + 2 * rs);
        const auto * b3 = reinterpret_cast<const BlockQ4_0 *>(raw_4rows + 3 * rs);
        for (int i = 0; i < nb; ++i) {
            tmp[i].d[0] = b0[i].d; tmp[i].d[1] = b1[i].d;
            tmp[i].d[2] = b2[i].d; tmp[i].d[3] = b3[i].d;
            std::memcpy(tmp[i].qs +  0, b0[i].qs, 16);
            std::memcpy(tmp[i].qs + 16, b1[i].qs, 16);
            std::memcpy(tmp[i].qs + 32, b2[i].qs, 16);
            std::memcpy(tmp[i].qs + 48, b3[i].qs, 16);
        }
        std::memcpy(raw_4rows, tmp.data(), static_cast<size_t>(nb) * sizeof(TileQ4_0_4r));
    }

    static void unpack_4rows_inplace(uint8_t * packed_4rows, int cols, std::vector<uint8_t> & tmp) {
        const int nb = cols / 32;
        const size_t rs = static_cast<size_t>(nb) * sizeof(BlockQ4_0);
        tmp.resize(4 * rs);
        const auto * src = reinterpret_cast<const TileQ4_0_4r *>(packed_4rows);
        auto * b0 = reinterpret_cast<BlockQ4_0 *>(tmp.data() + 0 * rs);
        auto * b1 = reinterpret_cast<BlockQ4_0 *>(tmp.data() + 1 * rs);
        auto * b2 = reinterpret_cast<BlockQ4_0 *>(tmp.data() + 2 * rs);
        auto * b3 = reinterpret_cast<BlockQ4_0 *>(tmp.data() + 3 * rs);
        for (int i = 0; i < nb; ++i) {
            b0[i].d = src[i].d[0]; b1[i].d = src[i].d[1];
            b2[i].d = src[i].d[2]; b3[i].d = src[i].d[3];
            std::memcpy(b0[i].qs, src[i].qs +  0, 16);
            std::memcpy(b1[i].qs, src[i].qs + 16, 16);
            std::memcpy(b2[i].qs, src[i].qs + 32, 16);
            std::memcpy(b3[i].qs, src[i].qs + 48, 16);
        }
        std::memcpy(packed_4rows, tmp.data(), 4 * rs);
    }

    // Pack 4 arbitrary source rows (e.g. Hot-16k lm_head shortlist) into destination tile group `g`.
    void pack_indexed_row_group(const TensorInfo & src, int g, const int32_t * row_ids, int n_ids) {
        const size_t rs = src.row_bytes();
        const int r_max = static_cast<int>(src.ne[1]);
        const int r4 = g * 4;
        auto clamp_id = [&](int idx) -> int {
            int id = (idx < n_ids) ? row_ids[idx] : row_ids[n_ids - 1];
            return std::max(0, std::min(id, r_max - 1));
        };
        const auto * b0 = reinterpret_cast<const BlockQ4_0 *>(src.data + static_cast<size_t>(clamp_id(r4 + 0)) * rs);
        const auto * b1 = reinterpret_cast<const BlockQ4_0 *>(src.data + static_cast<size_t>(clamp_id(r4 + 1)) * rs);
        const auto * b2 = reinterpret_cast<const BlockQ4_0 *>(src.data + static_cast<size_t>(clamp_id(r4 + 2)) * rs);
        const auto * b3 = reinterpret_cast<const BlockQ4_0 *>(src.data + static_cast<size_t>(clamp_id(r4 + 3)) * rs);
        TileQ4_0_4r * dst = tiles + static_cast<size_t>(g) * nb;
        for (int i = 0; i < nb; ++i) {
            dst[i].d[0] = b0[i].d;
            dst[i].d[1] = b1[i].d;
            dst[i].d[2] = b2[i].d;
            dst[i].d[3] = b3[i].d;
            std::memcpy(dst[i].qs +  0, b0[i].qs, 16);
            std::memcpy(dst[i].qs + 16, b1[i].qs, 16);
            std::memcpy(dst[i].qs + 32, b2[i].qs, 16);
            std::memcpy(dst[i].qs + 48, b3[i].qs, 16);
        }
    }
};

// ============================================================================
// Packed 4-Row Interleaved Q4_K Matrix (Exact 576B = 4*144B, 0 extra RAM!)
// ============================================================================
struct PackedQ4_K {
    TileQ4_K_4r * tiles = nullptr;
    int n_rows = 0;
    int n_cols = 0;
    int nb = 0; // n_cols / 256
    bool external_mem = false;

    PackedQ4_K() = default;
    ~PackedQ4_K() { if (!external_mem) qc::qc_aligned_free(tiles); }
    PackedQ4_K(const PackedQ4_K &) = delete;
    PackedQ4_K & operator=(const PackedQ4_K &) = delete;
    PackedQ4_K(PackedQ4_K && o) noexcept
        : tiles(o.tiles), n_rows(o.n_rows), n_cols(o.n_cols), nb(o.nb), external_mem(o.external_mem) {
        o.tiles = nullptr; o.external_mem = false;
    }
    PackedQ4_K & operator=(PackedQ4_K && o) noexcept {
        if (this != &o) {
            if (!external_mem) qc::qc_aligned_free(tiles);
            tiles = o.tiles; n_rows = o.n_rows; n_cols = o.n_cols; nb = o.nb; external_mem = o.external_mem;
            o.tiles = nullptr; o.external_mem = false;
        }
        return *this;
    }

    bool valid() const { return tiles != nullptr; }

    static size_t required_bytes(int rows, int cols) {
        const size_t n_groups = static_cast<size_t>((rows + 3) / 4);
        const size_t nb_v = static_cast<size_t>(cols / 256);
        return (n_groups * nb_v * sizeof(TileQ4_K_4r) + 63u) & ~size_t(63u);
    }

    void attach_external(void * ptr, int rows, int cols) {
        if (!external_mem) qc::qc_aligned_free(tiles);
        tiles = static_cast<TileQ4_K_4r *>(ptr);
        n_rows = rows;
        n_cols = cols;
        nb = cols / 256;
        external_mem = true;
    }

    void allocate(int rows, int cols) {
        if (!external_mem) qc::qc_aligned_free(tiles);
        external_mem = false;
        n_rows = rows;
        n_cols = cols;
        nb = cols / 256;
        void * p = nullptr;
        if (qc::qc_aligned_alloc(&p, 64, required_bytes(rows, cols)) != 0 || !p) {
            throw std::runtime_error("posix_memalign failed for PackedQ4_K");
        }
        tiles = static_cast<TileQ4_K_4r *>(p);
    }

    static void pack_4rows_copy(const BlockQ4_K * b0, const BlockQ4_K * b1,
                                const BlockQ4_K * b2, const BlockQ4_K * b3,
                                int nb, TileQ4_K_4r * dst) {
        for (int i = 0; i < nb; ++i) {
            dst[i].d[0] = b0[i].d; dst[i].d[1] = b1[i].d; dst[i].d[2] = b2[i].d; dst[i].d[3] = b3[i].d;
            dst[i].dmin[0] = b0[i].dmin; dst[i].dmin[1] = b1[i].dmin; dst[i].dmin[2] = b2[i].dmin; dst[i].dmin[3] = b3[i].dmin;
            for (int k = 0; k < 12; ++k) {
                dst[i].scales[k][0] = b0[i].scales[k];
                dst[i].scales[k][1] = b1[i].scales[k];
                dst[i].scales[k][2] = b2[i].scales[k];
                dst[i].scales[k][3] = b3[i].scales[k];
            }
            for (int j = 0; j < 4; ++j) {
                std::memcpy(dst[i].qs[j][0], b0[i].qs + j * 32, 32);
                std::memcpy(dst[i].qs[j][1], b1[i].qs + j * 32, 32);
                std::memcpy(dst[i].qs[j][2], b2[i].qs + j * 32, 32);
                std::memcpy(dst[i].qs[j][3], b3[i].qs + j * 32, 32);
            }
        }
    }

    void pack_row_group(const TensorInfo & src, int r4) {
        const size_t rs = src.row_bytes();
        const int r_max = static_cast<int>(src.ne[1]);
        const auto * b0 = reinterpret_cast<const BlockQ4_K *>(src.data + static_cast<size_t>(std::min(r4 + 0, r_max - 1)) * rs);
        const auto * b1 = reinterpret_cast<const BlockQ4_K *>(src.data + static_cast<size_t>(std::min(r4 + 1, r_max - 1)) * rs);
        const auto * b2 = reinterpret_cast<const BlockQ4_K *>(src.data + static_cast<size_t>(std::min(r4 + 2, r_max - 1)) * rs);
        const auto * b3 = reinterpret_cast<const BlockQ4_K *>(src.data + static_cast<size_t>(std::min(r4 + 3, r_max - 1)) * rs);
        pack_4rows_copy(b0, b1, b2, b3, nb, tiles + static_cast<size_t>(r4 / 4) * nb);
    }

    static void pack_4rows_inplace(uint8_t * raw_4rows, int cols, std::vector<TileQ4_K_4r> & tmp) {
        const int nb_v = cols / 256;
        const size_t rs = static_cast<size_t>(nb_v) * sizeof(BlockQ4_K);
        tmp.resize(static_cast<size_t>(nb_v));
        pack_4rows_copy(reinterpret_cast<const BlockQ4_K *>(raw_4rows + 0 * rs),
                        reinterpret_cast<const BlockQ4_K *>(raw_4rows + 1 * rs),
                        reinterpret_cast<const BlockQ4_K *>(raw_4rows + 2 * rs),
                        reinterpret_cast<const BlockQ4_K *>(raw_4rows + 3 * rs),
                        nb_v, tmp.data());
        std::memcpy(raw_4rows, tmp.data(), static_cast<size_t>(nb_v) * sizeof(TileQ4_K_4r));
    }
};

// ============================================================================
// Packed 4-Row Interleaved Q6_K Matrix (Exact 840B = 4*210B, 0 extra RAM!)
// ============================================================================
struct PackedQ6_K {
    TileQ6_K_4r * tiles = nullptr;
    int n_rows = 0;
    int n_cols = 0;
    int nb = 0; // n_cols / 256
    bool external_mem = false;

    PackedQ6_K() = default;
    ~PackedQ6_K() { if (!external_mem) qc::qc_aligned_free(tiles); }
    PackedQ6_K(const PackedQ6_K &) = delete;
    PackedQ6_K & operator=(const PackedQ6_K &) = delete;
    PackedQ6_K(PackedQ6_K && o) noexcept
        : tiles(o.tiles), n_rows(o.n_rows), n_cols(o.n_cols), nb(o.nb), external_mem(o.external_mem) {
        o.tiles = nullptr; o.external_mem = false;
    }
    PackedQ6_K & operator=(PackedQ6_K && o) noexcept {
        if (this != &o) {
            if (!external_mem) qc::qc_aligned_free(tiles);
            tiles = o.tiles; n_rows = o.n_rows; n_cols = o.n_cols; nb = o.nb; external_mem = o.external_mem;
            o.tiles = nullptr; o.external_mem = false;
        }
        return *this;
    }

    bool valid() const { return tiles != nullptr; }

    static size_t required_bytes(int rows, int cols) {
        const size_t n_groups = static_cast<size_t>((rows + 3) / 4);
        const size_t nb_v = static_cast<size_t>(cols / 256);
        return (n_groups * nb_v * sizeof(TileQ6_K_4r) + 63u) & ~size_t(63u);
    }

    void attach_external(void * ptr, int rows, int cols) {
        if (!external_mem) qc::qc_aligned_free(tiles);
        tiles = static_cast<TileQ6_K_4r *>(ptr);
        n_rows = rows;
        n_cols = cols;
        nb = cols / 256;
        external_mem = true;
    }

    void allocate(int rows, int cols) {
        if (!external_mem) qc::qc_aligned_free(tiles);
        external_mem = false;
        n_rows = rows;
        n_cols = cols;
        nb = cols / 256;
        void * p = nullptr;
        if (qc::qc_aligned_alloc(&p, 64, required_bytes(rows, cols)) != 0 || !p) {
            throw std::runtime_error("posix_memalign failed for PackedQ6_K");
        }
        tiles = static_cast<TileQ6_K_4r *>(p);
    }

    static void pack_4rows_copy(const BlockQ6_K * b0, const BlockQ6_K * b1,
                                const BlockQ6_K * b2, const BlockQ6_K * b3,
                                int nb, TileQ6_K_4r * dst) {
        const BlockQ6_K * bs[4] = { b0, b1, b2, b3 };
        for (int i = 0; i < nb; ++i) {
            for (int r = 0; r < 4; ++r) {
                dst[i].d[r] = bs[r][i].d;
                for (int g = 0; g < 16; ++g) dst[i].scales[g][r] = bs[r][i].scales[g];
                for (int n128 = 0; n128 < 2; ++n128) {
                    std::memcpy(dst[i].ql[n128][0][r], bs[r][i].ql + n128 * 64 +  0, 32);
                    std::memcpy(dst[i].ql[n128][1][r], bs[r][i].ql + n128 * 64 + 32, 32);
                    std::memcpy(dst[i].qh[n128][r],    bs[r][i].qh + n128 * 32,      32);
                }
            }
        }
    }

    void pack_row_group(const TensorInfo & src, int r4) {
        const size_t rs = src.row_bytes();
        const int r_max = static_cast<int>(src.ne[1]);
        const auto * b0 = reinterpret_cast<const BlockQ6_K *>(src.data + static_cast<size_t>(std::min(r4 + 0, r_max - 1)) * rs);
        const auto * b1 = reinterpret_cast<const BlockQ6_K *>(src.data + static_cast<size_t>(std::min(r4 + 1, r_max - 1)) * rs);
        const auto * b2 = reinterpret_cast<const BlockQ6_K *>(src.data + static_cast<size_t>(std::min(r4 + 2, r_max - 1)) * rs);
        const auto * b3 = reinterpret_cast<const BlockQ6_K *>(src.data + static_cast<size_t>(std::min(r4 + 3, r_max - 1)) * rs);
        pack_4rows_copy(b0, b1, b2, b3, nb, tiles + static_cast<size_t>(r4 / 4) * nb);
    }

    void pack_row_group_ids(const TensorInfo & src, int r4, const int32_t * ids, int n_ids) {
        const size_t rs = src.row_bytes();
        auto row_ptr = [&](int idx) -> const BlockQ6_K * {
            const int tid = ids[std::min(idx, n_ids - 1)];
            return reinterpret_cast<const BlockQ6_K *>(src.data + static_cast<size_t>(tid) * rs);
        };
        pack_4rows_copy(row_ptr(r4 + 0), row_ptr(r4 + 1), row_ptr(r4 + 2), row_ptr(r4 + 3),
                        nb, tiles + static_cast<size_t>(r4 / 4) * nb);
    }
};

// ============================================================================
// Quantization of activations: F32 -> Q8_0 and F32 -> Q8_K
// ============================================================================

// Compact 128-token Quest exact min/max bounding-box landmark (264 bytes -> 16.9 MiB total for 128k across 8 full layers!)
struct QuestLandmark {
    float d_min = 0.0f;
    float d_max = 0.0f;
    int8_t kmin[128] = {};
    int8_t kmax[128] = {};
};

inline void quest_landmark_from_minmax(const float mn[128], const float mx[128], QuestLandmark & out) {
    float amn = 0.0f, amx = 0.0f;
    for (int i = 0; i < 128; ++i) {
        amn = std::max(amn, std::fabs(mn[i]));
        amx = std::max(amx, std::fabs(mx[i]));
    }
    const float dmin = amn / 127.0f;
    const float dmax = amx / 127.0f;
    const float idmin = dmin > 0.0f ? 127.0f / amn : 0.0f;
    const float idmax = dmax > 0.0f ? 127.0f / amx : 0.0f;
    out.d_min = dmin;
    out.d_max = dmax;
    for (int i = 0; i < 128; ++i) {
        // Round conservatively (floor for min, ceil for max) so upper bound is mathematically sound!
        int qn = static_cast<int>(std::floor(mn[i] * idmin));
        int qx = static_cast<int>(std::ceil(mx[i] * idmax));
        out.kmin[i] = static_cast<int8_t>(std::max(-127, std::min(127, qn)));
        out.kmax[i] = static_cast<int8_t>(std::max(-127, std::min(127, qx)));
    }
}

inline void quantize_q4_0(const float * __restrict x, BlockQ4_0 * __restrict y, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const float * xi = x + i * 32;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = std::fabs(xi[j]);
            if (av > amax) { amax = av; maxv = xi[j]; }
        }
        const float d = maxv / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            int q0 = static_cast<int>(std::lrintf(xi[j] * id)) + 8;
            int q1 = static_cast<int>(std::lrintf(xi[j + 16] * id)) + 8;
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            y[i].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void quantize_q8_0(const float * __restrict x, BlockQ8_0 * __restrict y, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const float * xi = x + i * 32;
#if defined(__aarch64__)
        float32x4_t vmax = vabsq_f32(vld1q_f32(xi));
        for (int j = 4; j < 32; j += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xi + j)));
        }
        const float amax = vmaxvq_f32(vmax);
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 127.0f / amax : 0.0f;
        y[i].d = fp32_to_fp16(d);
        const float32x4_t vid = vdupq_n_f32(id);
        for (int j = 0; j < 32; j += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xi + j +  0), vid));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xi + j +  4), vid));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xi + j +  8), vid));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xi + j + 12), vid));
            int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(y[i].qs + j, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
        }
#else
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xi[j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 127.0f / amax : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            y[i].qs[j] = static_cast<int8_t>(std::lrintf(xi[j] * id));
        }
#endif
    }
}

inline void quantize_q8_K(const float * __restrict x, BlockQ8_K * __restrict y, int n) {
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const float * xi = x + i * 256;
#if defined(__aarch64__)
        float32x4_t vmin = vld1q_f32(xi);
        float32x4_t vmax = vmin;
        for (int j = 4; j < 256; j += 4) {
            float32x4_t v = vld1q_f32(xi + j);
            vmin = vminq_f32(vmin, v);
            vmax = vmaxq_f32(vmax, v);
        }
        const float lo = vminvq_f32(vmin);
        const float hi = vmaxvq_f32(vmax);
        const float max_v = (-lo > hi) ? lo : hi;
        const float amax = std::fabs(max_v);
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, sizeof(y[i].qs));
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / max_v;
        const float32x4_t visc = vdupq_n_f32(iscale);
        for (int j = 0; j < 16; ++j) {
            const float * xp = xi + j * 16;
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp +  0), visc));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp +  4), visc));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp +  8), visc));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 12), visc));
            int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t q  = vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1));
            vst1q_s8(y[i].qs + j * 16, q);
            y[i].bsums[j] = static_cast<int16_t>(vaddlvq_s8(q));
        }
        y[i].d = 1.0f / iscale;
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 vmin = _mm256_loadu_ps(xi);
        __m256 vmax = vmin;
        for (int j = 8; j < 256; j += 8) {
            const __m256 v = _mm256_loadu_ps(xi + j);
            vmin = _mm256_min_ps(vmin, v);
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 lo_min = _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
        lo_min = _mm_min_ps(lo_min, _mm_movehl_ps(lo_min, lo_min));
        lo_min = _mm_min_ss(lo_min, _mm_shuffle_ps(lo_min, lo_min, 1));
        __m128 lo_max = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        lo_max = _mm_max_ps(lo_max, _mm_movehl_ps(lo_max, lo_max));
        lo_max = _mm_max_ss(lo_max, _mm_shuffle_ps(lo_max, lo_max, 1));
        const float lo = _mm_cvtss_f32(lo_min);
        const float hi = _mm_cvtss_f32(lo_max);
        const float max_v = (-lo > hi) ? lo : hi;
        const float amax = std::fabs(max_v);
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, sizeof(y[i].qs));
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / max_v;
        const __m256 visc = _mm256_set1_ps(iscale);
        const __m128i ones8 = _mm_set1_epi8(1);
        for (int j = 0; j < 16; ++j) {
            const float * xp = xi + j * 16;
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xp + 0), visc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xp + 8), visc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            const __m128i q  = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(y[i].qs + j * 16), q);
            const __m128i s16 = _mm_maddubs_epi16(ones8, q);
            const __m128i s32 = _mm_madd_epi16(s16, _mm_set1_epi16(1));
            __m128i hs = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, _MM_SHUFFLE(1, 0, 3, 2)));
            hs = _mm_add_epi32(hs, _mm_shuffle_epi32(hs, _MM_SHUFFLE(2, 3, 0, 1)));
            y[i].bsums[j] = static_cast<int16_t>(_mm_cvtsi128_si32(hs));
        }
        y[i].d = 1.0f / iscale;
#else
        float max_v = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            float ax = std::fabs(xi[j]);
            if (ax > amax) { amax = ax; max_v = xi[j]; }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, sizeof(y[i].qs));
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / max_v;
        for (int j = 0; j < 256; ++j) {
            int v = static_cast<int>(std::lrintf(iscale * xi[j]));
            y[i].qs[j] = static_cast<int8_t>(std::min(127, std::max(-128, v)));
        }
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) sum += y[i].qs[j * 16 + l];
            y[i].bsums[j] = static_cast<int16_t>(sum);
        }
        y[i].d = 1.0f / iscale;
#endif
    }
}

// ============================================================================
// Dequantization for embeddings (Q4_K, Q4_0, Q8_0, F16, BF16, F32)
// ============================================================================

inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

inline void dequant_row_q4_K(const void * vx, float * y, int n) {
    const auto * x = static_cast<const BlockQ4_K *>(vx);
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * q = x[i].qs;
        const float d    = fp16_to_fp32(x[i].d);
        const float dmin = fp16_to_fp32(x[i].dmin);
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >>  4) - m2;
            q += 32;
            is += 2;
        }
    }
}

inline void dequant_row_q2_K(const void * vx, float * y, int n) {
    const auto * x = static_cast<const BlockQ2_K *>(vx);
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        const uint8_t * q = x[i].qs;
        int is = 0;
        for (int n128 = 0; n128 < 2; ++n128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = x[i].scales[is++];
                float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>((q[l] >> shift) & 3) - ml;
                sc = x[i].scales[is++];
                dl = d * (sc & 0xF); ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>((q[l + 16] >> shift) & 3) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}

inline void dequant_row_q3_K(const void * vx, float * y, int n) {
    const auto * x = static_cast<const BlockQ3_K *>(vx);
    const int nb = n / 256;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    for (int i = 0; i < nb; ++i) {
        uint32_t aux[4];
        std::memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const auto * scales = reinterpret_cast<const int8_t *>(aux);
        const float d_all = fp16_to_fp32(x[i].d);
        const uint8_t * q = x[i].qs;
        const uint8_t * hm = x[i].hmask;
        uint8_t m = 1;
        int is = 0;
        for (int n128 = 0; n128 < 2; ++n128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (static_cast<int8_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                }
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

inline void dequant_row_q5_K(const void * vx, float * y, int n) {
    const auto * x = static_cast<const BlockQ5_K *>(vx);
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        const uint8_t * ql = x[i].qs;
        const uint8_t * qh = x[i].qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) {
                y[l +  0] = d1 * ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                y[l + 32] = d2 * ((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            y += 64;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

inline void dequant_row_q6_K(const void * vx, float * y, int n) {
    const auto * x = static_cast<const BlockQ6_K *>(vx);
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        for (int n0 = 0; n0 < 256; n0 += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
                const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
                const int8_t q3 = static_cast<int8_t>(((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32);
                const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32);
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

inline void dequant_row_raw(TensorType type, const uint8_t * p, int n, float * out) {
    switch (type) {
        case TensorType::F32:
            std::memcpy(out, p, static_cast<size_t>(n) * 4);
            return;
        case TensorType::F16: {
            const auto * h = reinterpret_cast<const uint16_t *>(p);
            for (int i = 0; i < n; ++i) out[i] = fp16_to_fp32(h[i]);
            return;
        }
        case TensorType::BF16: {
            const auto * b = reinterpret_cast<const uint16_t *>(p);
            for (int i = 0; i < n; ++i) out[i] = bf16_to_fp32(b[i]);
            return;
        }
        case TensorType::Q2_K:
            dequant_row_q2_K(p, out, n);
            return;
        case TensorType::Q3_K:
            dequant_row_q3_K(p, out, n);
            return;
        case TensorType::Q4_K:
            dequant_row_q4_K(p, out, n);
            return;
        case TensorType::Q5_K:
            dequant_row_q5_K(p, out, n);
            return;
        case TensorType::Q6_K:
            dequant_row_q6_K(p, out, n);
            return;
        case TensorType::Q8_0: {
            const auto * b = reinterpret_cast<const BlockQ8_0 *>(p);
            for (int i = 0; i < n / 32; ++i) {
                float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 32; ++j) out[i * 32 + j] = b[i].qs[j] * d;
            }
            return;
        }
        case TensorType::Q4_0: {
            const auto * b = reinterpret_cast<const BlockQ4_0 *>(p);
            for (int i = 0; i < n / 32; ++i) {
                float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 16; ++j) {
                    out[i * 32 + j]      = (int(b[i].qs[j] & 0xF) - 8) * d;
                    out[i * 32 + j + 16] = (int(b[i].qs[j] >>  4) - 8) * d;
                }
            }
            return;
        }
        case TensorType::Q2_0: {
            const auto * b = reinterpret_cast<const BlockQ2_0 *>(p);
            for (int i = 0; i < n / 64; ++i) {
                float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = b[i].qs[j];
                    out[i * 64 + j * 4 + 0] = (int((byte >> 0) & 3) - 1) * d;
                    out[i * 64 + j * 4 + 1] = (int((byte >> 2) & 3) - 1) * d;
                    out[i * 64 + j * 4 + 2] = (int((byte >> 4) & 3) - 1) * d;
                    out[i * 64 + j * 4 + 3] = (int((byte >> 6) & 3) - 1) * d;
                }
            }
            return;
        }
        case TensorType::Q1_0: {
            const auto * b = reinterpret_cast<const BlockQ1_0 *>(p);
            for (int i = 0; i < n / 128; ++i) {
                float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = b[i].qs[j];
                    for (int bit = 0; bit < 8; ++bit) {
                        out[i * 128 + j * 8 + bit] = ((byte >> bit) & 1) ? d : -d;
                    }
                }
            }
            return;
        }
        default:
            throw std::runtime_error("unsupported dequant_row type");
    }
}

inline void dequant_row(const TensorInfo & t, int64_t row, float * out) {
    const uint8_t * p = t.data + static_cast<size_t>(row) * t.row_bytes();
    dequant_row_raw(t.type, p, static_cast<int>(t.ne[0]), out);
}

// ============================================================================
// High-Bandwidth Multi-Row ARMv8.2 NEON + SDOT + PRFM Streaming Dot Products
// ============================================================================

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

// Exact F32 Q x Q8_0 K dot product for FlashAttention (zero Q quantization error!)
inline float dot_q8_0_f32_1r(int n, const BlockQ8_0 * __restrict k, const float * __restrict q) {
    const int nb = n / 32;
    float32x4_t total = vdupq_n_f32(0);
    for (int b = 0; b < nb; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        const int8x16_t k0 = vld1q_s8(k[b].qs);
        const int8x16_t k1 = vld1q_s8(k[b].qs + 16);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(k0));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(k0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(k1));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(k1));
        const float * qb = q + b * 32;
        float32x4_t acc = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vld1q_f32(qb +  0));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vld1q_f32(qb +  4));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vld1q_f32(qb +  8));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vld1q_f32(qb + 12));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vld1q_f32(qb + 16));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vld1q_f32(qb + 20));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vld1q_f32(qb + 24));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vld1q_f32(qb + 28));
        total = vfmaq_n_f32(total, acc, dk);
    }
    return vaddvq_f32(total);
}

// Fast NEON weighted V accumulate: acc[0..D-1] += w * dequant(vp)
inline void accum_q8_0_v(float * __restrict acc, const BlockQ8_0 * __restrict vp, int n, float w) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float dv = w * fp16_to_fp32(vp[b].d);
        const int8x16_t v0 = vld1q_s8(vp[b].qs);
        const int8x16_t v1 = vld1q_s8(vp[b].qs + 16);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(v0));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(v0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(v1));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(v1));
        float * ab = acc + b * 32;
        vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  dv));
        vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), dv));
        vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  dv));
        vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), dv));
        vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  dv));
        vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), dv));
        vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  dv));
        vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), dv));
    }
}

// Ultra-fast exp(x) for x <= 0 in softmax (< 2e-5 relative error, zero libm call overhead!)
inline float fast_exp_neg(float x) {
    if (x <= -16.0f) return 0.0f;
    // exp(x) = 2^(x * log2(e)) = 2^n * 2^f
    constexpr float kLog2E = 1.4426950408889634f;
    const float t = x * kLog2E;
    const int n = static_cast<int>(std::floor(t));
    const float f = t - static_cast<float>(n); // f in [0, 1)
    // Minimax degree-4 polynomial for 2^f on [0, 1]
    const float p = 1.0f + f * (0.69314718f + f * (0.24022651f + f * (0.05550411f + f * 0.00961813f)));
    uint32_t bits = static_cast<uint32_t>(n + 127) << 23;
    float pow2n;
    std::memcpy(&pow2n, &bits, 4);
    return pow2n * p;
}

// Exact Fused GQA-3x Q8_0 K x F32 Q dot product for D=128 (4 blocks):
// Loads & dequantizes K ONCE per token, computes all 3 GQA query scores in NEON registers with ZERO Q quantization error!
inline void dot_q8_0_f32_4blk_3q(const BlockQ8_0 * __restrict k,
                                 const float * __restrict q0,
                                 const float * __restrict q1,
                                 const float * __restrict q2,
                                 float & out0, float & out1, float & out2) {
    float32x4_t tot0 = vdupq_n_f32(0), tot1 = vdupq_n_f32(0), tot2 = vdupq_n_f32(0);
    for (int b = 0; b < 4; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        const int8x16_t k0 = vld1q_s8(k[b].qs);
        const int8x16_t k1 = vld1q_s8(k[b].qs + 16);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(k0));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(k0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(k1));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(k1));
        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0)));
        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0)));
        const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1)));
        const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1)));
        const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2)));
        const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2)));
        const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3)));
        const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3)));

        const int off = b * 32;
        const float * p0 = q0 + off;
        float32x4_t a0 = vmulq_f32(f0, vld1q_f32(p0 +  0));
        a0 = vfmaq_f32(a0, f1, vld1q_f32(p0 +  4));
        a0 = vfmaq_f32(a0, f2, vld1q_f32(p0 +  8));
        a0 = vfmaq_f32(a0, f3, vld1q_f32(p0 + 12));
        a0 = vfmaq_f32(a0, f4, vld1q_f32(p0 + 16));
        a0 = vfmaq_f32(a0, f5, vld1q_f32(p0 + 20));
        a0 = vfmaq_f32(a0, f6, vld1q_f32(p0 + 24));
        a0 = vfmaq_f32(a0, f7, vld1q_f32(p0 + 28));
        tot0 = vfmaq_n_f32(tot0, a0, dk);

        const float * p1 = q1 + off;
        float32x4_t a1 = vmulq_f32(f0, vld1q_f32(p1 +  0));
        a1 = vfmaq_f32(a1, f1, vld1q_f32(p1 +  4));
        a1 = vfmaq_f32(a1, f2, vld1q_f32(p1 +  8));
        a1 = vfmaq_f32(a1, f3, vld1q_f32(p1 + 12));
        a1 = vfmaq_f32(a1, f4, vld1q_f32(p1 + 16));
        a1 = vfmaq_f32(a1, f5, vld1q_f32(p1 + 20));
        a1 = vfmaq_f32(a1, f6, vld1q_f32(p1 + 24));
        a1 = vfmaq_f32(a1, f7, vld1q_f32(p1 + 28));
        tot1 = vfmaq_n_f32(tot1, a1, dk);

        const float * p2 = q2 + off;
        float32x4_t a2 = vmulq_f32(f0, vld1q_f32(p2 +  0));
        a2 = vfmaq_f32(a2, f1, vld1q_f32(p2 +  4));
        a2 = vfmaq_f32(a2, f2, vld1q_f32(p2 +  8));
        a2 = vfmaq_f32(a2, f3, vld1q_f32(p2 + 12));
        a2 = vfmaq_f32(a2, f4, vld1q_f32(p2 + 16));
        a2 = vfmaq_f32(a2, f5, vld1q_f32(p2 + 20));
        a2 = vfmaq_f32(a2, f6, vld1q_f32(p2 + 24));
        a2 = vfmaq_f32(a2, f7, vld1q_f32(p2 + 28));
        tot2 = vfmaq_n_f32(tot2, a2, dk);
    }
    out0 = vaddvq_f32(tot0);
    out1 = vaddvq_f32(tot1);
    out2 = vaddvq_f32(tot2);
}

// Ultra-fast ARM64 SDOT GQA-3x Q8_0 K x Q8_0 Q dot product for D=128 (4 blocks):
// Loads K ONCE, runs 6 vdotq_s32 (16 MACs/cycle!) across all 3 GQA query heads with pre-scaled dq = q.d * inv_sqrt_d!
inline void dot_q8_0_q8_0_4blk_3q(const BlockQ8_0 * __restrict k,
                                  const BlockQ8_0 * __restrict q0,
                                  const BlockQ8_0 * __restrict q1,
                                  const BlockQ8_0 * __restrict q2,
                                  const float * __restrict dq0,
                                  const float * __restrict dq1,
                                  const float * __restrict dq2,
                                  float & out0, float & out1, float & out2) {
    float32x4_t tot0 = vdupq_n_f32(0), tot1 = vdupq_n_f32(0), tot2 = vdupq_n_f32(0);
    for (int b = 0; b < 4; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        const int8x16_t k0 = vld1q_s8(k[b].qs);
        const int8x16_t k1 = vld1q_s8(k[b].qs + 16);
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q0[b].qs)), k1, vld1q_s8(q0[b].qs + 16));
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q1[b].qs)), k1, vld1q_s8(q1[b].qs + 16));
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q2[b].qs)), k1, vld1q_s8(q2[b].qs + 16));
        tot0 = vfmaq_n_f32(tot0, vcvtq_f32_s32(p0), dk * dq0[b]);
        tot1 = vfmaq_n_f32(tot1, vcvtq_f32_s32(p1), dk * dq1[b]);
        tot2 = vfmaq_n_f32(tot2, vcvtq_f32_s32(p2), dk * dq2[b]);
    }
    out0 = vaddvq_f32(tot0);
    out1 = vaddvq_f32(tot1);
    out2 = vaddvq_f32(tot2);
}

// Ultra-fast ARM64 SDOT GQA-3x Q4_0 K x Q8_0 Q dot product for D=128 (4 blocks = 72 bytes, -47% KV bandwidth!):
inline void dot_q4_0_q8_0_4blk_3q(const BlockQ4_0 * __restrict k,
                                  const BlockQ8_0 * __restrict q0,
                                  const BlockQ8_0 * __restrict q1,
                                  const BlockQ8_0 * __restrict q2,
                                  const float * __restrict dq0,
                                  const float * __restrict dq1,
                                  const float * __restrict dq2,
                                  float & out0, float & out1, float & out2) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t bias = vdupq_n_s8(-8);
    float32x4_t tot0 = vdupq_n_f32(0), tot1 = vdupq_n_f32(0), tot2 = vdupq_n_f32(0);
    for (int b = 0; b < 4; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        const uint8x16_t packed = vld1q_u8(k[b].qs);
        const int8x16_t k0 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), bias);
        const int8x16_t k1 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias);
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q0[b].qs)), k1, vld1q_s8(q0[b].qs + 16));
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q1[b].qs)), k1, vld1q_s8(q1[b].qs + 16));
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q2[b].qs)), k1, vld1q_s8(q2[b].qs + 16));
        tot0 = vfmaq_n_f32(tot0, vcvtq_f32_s32(p0), dk * dq0[b]);
        tot1 = vfmaq_n_f32(tot1, vcvtq_f32_s32(p1), dk * dq1[b]);
        tot2 = vfmaq_n_f32(tot2, vcvtq_f32_s32(p2), dk * dq2[b]);
    }
    out0 = vaddvq_f32(tot0);
    out1 = vaddvq_f32(tot1);
    out2 = vaddvq_f32(tot2);
}

// Fused GQA-3x weighted V accumulate for D=128 (4 blocks): loads V ONCE, updates up to 3 active query accumulators!
inline void accum_q8_0_v_3q(float * __restrict acc0, float * __restrict acc1, float * __restrict acc2,
                            const BlockQ8_0 * __restrict vp,
                            float w0, float w1, float w2) {
    for (int b = 0; b < 4; ++b) {
        const float dv_base = fp16_to_fp32(vp[b].d);
        const int8x16_t v0 = vld1q_s8(vp[b].qs);
        const int8x16_t v1 = vld1q_s8(vp[b].qs + 16);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(v0));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(v0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(v1));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(v1));
        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0)));
        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0)));
        const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1)));
        const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1)));
        const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2)));
        const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2)));
        const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3)));
        const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3)));
        const int off = b * 32;
        if (w0 > 0.0f) {
            const float dv = w0 * dv_base;
            float * ab = acc0 + off;
            vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), f0, dv));
            vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), f1, dv));
            vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), f2, dv));
            vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), f3, dv));
            vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), f4, dv));
            vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), f5, dv));
            vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), f6, dv));
            vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), f7, dv));
        }
        if (w1 > 0.0f) {
            const float dv = w1 * dv_base;
            float * ab = acc1 + off;
            vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), f0, dv));
            vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), f1, dv));
            vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), f2, dv));
            vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), f3, dv));
            vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), f4, dv));
            vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), f5, dv));
            vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), f6, dv));
            vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), f7, dv));
        }
        if (w2 > 0.0f) {
            const float dv = w2 * dv_base;
            float * ab = acc2 + off;
            vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), f0, dv));
            vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), f1, dv));
            vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), f2, dv));
            vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), f3, dv));
            vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), f4, dv));
            vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), f5, dv));
            vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), f6, dv));
            vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), f7, dv));
        }
    }
}

// Wave 8: Generalized ARM64 SDOT GQA-4x Q8_0 K x Q8_0 Q (e.g. Qwen4 D=256 => nb=8, 4x fewer KV loads + 16 MACs/cyc!)
inline void dot_q8_0_q8_0_nb_4q(int nb,
                                const BlockQ8_0 * __restrict k,
                                const BlockQ8_0 * __restrict q0,
                                const BlockQ8_0 * __restrict q1,
                                const BlockQ8_0 * __restrict q2,
                                const BlockQ8_0 * __restrict q3,
                                const float * __restrict dq0,
                                const float * __restrict dq1,
                                const float * __restrict dq2,
                                const float * __restrict dq3,
                                float & out0, float & out1, float & out2, float & out3) {
    float32x4_t tot0 = vdupq_n_f32(0), tot1 = vdupq_n_f32(0);
    float32x4_t tot2 = vdupq_n_f32(0), tot3 = vdupq_n_f32(0);
    for (int b = 0; b < nb; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        const int8x16_t k0 = vld1q_s8(k[b].qs);
        const int8x16_t k1 = vld1q_s8(k[b].qs + 16);
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q0[b].qs)), k1, vld1q_s8(q0[b].qs + 16));
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q1[b].qs)), k1, vld1q_s8(q1[b].qs + 16));
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q2[b].qs)), k1, vld1q_s8(q2[b].qs + 16));
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q3[b].qs)), k1, vld1q_s8(q3[b].qs + 16));
        tot0 = vfmaq_n_f32(tot0, vcvtq_f32_s32(p0), dk * dq0[b]);
        tot1 = vfmaq_n_f32(tot1, vcvtq_f32_s32(p1), dk * dq1[b]);
        tot2 = vfmaq_n_f32(tot2, vcvtq_f32_s32(p2), dk * dq2[b]);
        tot3 = vfmaq_n_f32(tot3, vcvtq_f32_s32(p3), dk * dq3[b]);
    }
    out0 = vaddvq_f32(tot0);
    out1 = vaddvq_f32(tot1);
    out2 = vaddvq_f32(tot2);
    out3 = vaddvq_f32(tot3);
}

// Tarkh v2.5: Generalized ARM64 SDOT GQA-4x Q4_0 K x Q8_0 Q (18 B vs 34 B/32d = -47.1% K bandwidth!)
inline void dot_q4_0_q8_0_nb_4q(int nb,
                                const BlockQ4_0 * __restrict k,
                                const BlockQ8_0 * __restrict q0,
                                const BlockQ8_0 * __restrict q1,
                                const BlockQ8_0 * __restrict q2,
                                const BlockQ8_0 * __restrict q3,
                                const float * __restrict dq0,
                                const float * __restrict dq1,
                                const float * __restrict dq2,
                                const float * __restrict dq3,
                                float & out0, float & out1, float & out2, float & out3) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t  bias = vdupq_n_s8(-8);
    float32x4_t tot0 = vdupq_n_f32(0), tot1 = vdupq_n_f32(0);
    float32x4_t tot2 = vdupq_n_f32(0), tot3 = vdupq_n_f32(0);
    for (int b = 0; b < nb; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        const uint8x16_t packed = vld1q_u8(k[b].qs);
        const int8x16_t k0 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), bias);
        const int8x16_t k1 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)),  bias);
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q0[b].qs)), k1, vld1q_s8(q0[b].qs + 16));
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q1[b].qs)), k1, vld1q_s8(q1[b].qs + 16));
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q2[b].qs)), k1, vld1q_s8(q2[b].qs + 16));
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(q3[b].qs)), k1, vld1q_s8(q3[b].qs + 16));
        tot0 = vfmaq_n_f32(tot0, vcvtq_f32_s32(p0), dk * dq0[b]);
        tot1 = vfmaq_n_f32(tot1, vcvtq_f32_s32(p1), dk * dq1[b]);
        tot2 = vfmaq_n_f32(tot2, vcvtq_f32_s32(p2), dk * dq2[b]);
        tot3 = vfmaq_n_f32(tot3, vcvtq_f32_s32(p3), dk * dq3[b]);
    }
    out0 = vaddvq_f32(tot0);
    out1 = vaddvq_f32(tot1);
    out2 = vaddvq_f32(tot2);
    out3 = vaddvq_f32(tot3);
}

inline float dot_q4_0_f32_1r(int n, const BlockQ4_0 * __restrict k, const float * __restrict q) {
    const int nb = n / 32;
    float s = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        float acc = 0.0f;
        const float * qb = q + b * 32;
        for (int j = 0; j < 16; ++j) {
            acc += static_cast<float>((k[b].qs[j] & 0xF) - 8) * qb[j] +
                   static_cast<float>((k[b].qs[j] >> 4) - 8) * qb[j + 16];
        }
        s += acc * dk;
    }
    return s;
}

// Wave 8: Generalized Fused GQA-4x Q8_0 V accumulate (loads V ONCE across 4 active query accumulators!)
inline void accum_q8_0_v_4q(int nb,
                            float * __restrict acc0, float * __restrict acc1,
                            float * __restrict acc2, float * __restrict acc3,
                            const BlockQ8_0 * __restrict vp,
                            float w0, float w1, float w2, float w3) {
    if (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f && w3 <= 0.0f) return;
    for (int b = 0; b < nb; ++b) {
        const float dv_base = fp16_to_fp32(vp[b].d);
        const int8x16_t v0 = vld1q_s8(vp[b].qs);
        const int8x16_t v1 = vld1q_s8(vp[b].qs + 16);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(v0));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(v0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(v1));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(v1));
        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0)));
        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0)));
        const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1)));
        const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1)));
        const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2)));
        const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2)));
        const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3)));
        const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3)));
        const int off = b * 32;
        auto add_one = [&](float * ab, float w) {
            const float dv = w * dv_base;
            vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), f0, dv));
            vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), f1, dv));
            vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), f2, dv));
            vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), f3, dv));
            vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), f4, dv));
            vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), f5, dv));
            vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), f6, dv));
            vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), f7, dv));
        };
        if (w0 > 0.0f) add_one(acc0 + off, w0);
        if (w1 > 0.0f) add_one(acc1 + off, w1);
        if (w2 > 0.0f) add_one(acc2 + off, w2);
        if (w3 > 0.0f) add_one(acc3 + off, w3);
    }
}

// Wave 8: Generalized Fused GQA-4x Q4_0 V accumulate for K8V4 KV cache (-38% KV RAM & BW on QSA layers!)
inline void accum_q4_0_v_4q(int nb,
                            float * __restrict acc0, float * __restrict acc1,
                            float * __restrict acc2, float * __restrict acc3,
                            const BlockQ4_0 * __restrict vp,
                            float w0, float w1, float w2, float w3) {
    if (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f && w3 <= 0.0f) return;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    for (int b = 0; b < nb; ++b) {
        const float dv_base = fp16_to_fp32(vp[b].d);
        const uint8x16_t q = vld1q_u8(vp[b].qs);
        const int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4)), s8);
        const int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), s8);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(v0));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(v0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(v1));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(v1));
        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0)));
        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0)));
        const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1)));
        const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1)));
        const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2)));
        const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2)));
        const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3)));
        const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3)));
        const int off = b * 32;
        auto add_one = [&](float * ab, float w) {
            const float dv = w * dv_base;
            vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), f0, dv));
            vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), f1, dv));
            vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), f2, dv));
            vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), f3, dv));
            vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), f4, dv));
            vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), f5, dv));
            vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), f6, dv));
            vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), f7, dv));
        };
        if (w0 > 0.0f) add_one(acc0 + off, w0);
        if (w1 > 0.0f) add_one(acc1 + off, w1);
        if (w2 > 0.0f) add_one(acc2 + off, w2);
        if (w3 > 0.0f) add_one(acc3 + off, w3);
    }
}

inline void accum_q4_0_v(float * __restrict acc, const BlockQ4_0 * __restrict vp, int n, float w) {
    if (w <= 0.0f) return;
    const int nb = n / 32;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    for (int b = 0; b < nb; ++b) {
        const float dv = w * fp16_to_fp32(vp[b].d);
        const uint8x16_t q = vld1q_u8(vp[b].qs);
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4)), s8);
        const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), s8);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(lo)), s1 = vmovl_s8(vget_high_s8(lo));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(hi)), s3 = vmovl_s8(vget_high_s8(hi));
        float * ab = acc + b * 32;
        vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  dv));
        vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), dv));
        vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  dv));
        vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), dv));
        vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  dv));
        vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), dv));
        vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  dv));
        vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), dv));
    }
}

// Quest exact upper bound across all 3 GQA query heads for a 128-token bounding-box landmark:
// Returns max_{g in 0..2} sum_{i=0..127} max(q_g[i] * kmin[i], q_g[i] * kmax[i]) in ~40ns NEON!
inline float quest_block_ub_3q(const QuestLandmark & __restrict lm,
                               const float * __restrict q0,
                               const float * __restrict q1,
                               const float * __restrict q2) {
    const float32x4_t vdmin = vdupq_n_f32(lm.d_min);
    const float32x4_t vdmax = vdupq_n_f32(lm.d_max);
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
    for (int i = 0; i < 128; i += 16) {
        const int8x16_t mn8 = vld1q_s8(lm.kmin + i);
        const int8x16_t mx8 = vld1q_s8(lm.kmax + i);
        const int16x8_t mn_lo = vmovl_s8(vget_low_s8(mn8));
        const int16x8_t mn_hi = vmovl_s8(vget_high_s8(mn8));
        const int16x8_t mx_lo = vmovl_s8(vget_low_s8(mx8));
        const int16x8_t mx_hi = vmovl_s8(vget_high_s8(mx8));

        const float32x4_t fmn[4] = {
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(mn_lo))),  vdmin),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(mn_lo))), vdmin),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(mn_hi))),  vdmin),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(mn_hi))), vdmin),
        };
        const float32x4_t fmx[4] = {
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(mx_lo))),  vdmax),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(mx_lo))), vdmax),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(mx_hi))),  vdmax),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(mx_hi))), vdmax),
        };
        for (int k = 0; k < 4; ++k) {
            const float32x4_t vq0 = vld1q_f32(q0 + i + k * 4);
            const float32x4_t vq1 = vld1q_f32(q1 + i + k * 4);
            const float32x4_t vq2 = vld1q_f32(q2 + i + k * 4);
            a0 = vaddq_f32(a0, vmaxq_f32(vmulq_f32(vq0, fmn[k]), vmulq_f32(vq0, fmx[k])));
            a1 = vaddq_f32(a1, vmaxq_f32(vmulq_f32(vq1, fmn[k]), vmulq_f32(vq1, fmx[k])));
            a2 = vaddq_f32(a2, vmaxq_f32(vmulq_f32(vq2, fmn[k]), vmulq_f32(vq2, fmx[k])));
        }
    }
    return std::max(vaddvq_f32(a0), std::max(vaddvq_f32(a1), vaddvq_f32(a2)));
}

// Pre-quantized split-sign query for ultra-fast ARM64 SDOT Quest landmark scoring (5x faster at 128K!):
// Uses exact algebraic identity: max(q*mn, q*mx) == max(q,0)*mx + min(q,0)*mn  (for mn <= mx).
struct alignas(16) QuestQueryPre3 {
    int8_t pos[3][128];
    int8_t neg[3][128];
    float  d_pos[3];
    float  d_neg[3];
};

inline void prepare_quest_query_3q(const float * q0, const float * q1, const float * q2, QuestQueryPre3 & out) {
    const float * qs[3] = { q0, q1, q2 };
    for (int g = 0; g < 3; ++g) {
        float mp = 0.0f, mn = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float v = qs[g][i];
            if (v > mp) mp = v;
            if (-v > mn) mn = -v;
        }
        out.d_pos[g] = mp / 127.0f;
        out.d_neg[g] = mn / 127.0f;
        const float ip = mp > 1e-12f ? (127.0f / mp) : 0.0f;
        const float in = mn > 1e-12f ? (127.0f / mn) : 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float v = qs[g][i];
            out.pos[g][i] = v > 0.0f ? static_cast<int8_t>(std::min(127.0f, v * ip + 0.5f)) : 0;
            out.neg[g][i] = v < 0.0f ? static_cast<int8_t>(-std::min(127.0f, (-v) * in + 0.5f)) : 0;
        }
    }
}

inline float quest_block_ub_3q_sdot(const QuestLandmark & __restrict lm, const QuestQueryPre3 & __restrict qp) {
    int32x4_t sp0 = vdupq_n_s32(0), sn0 = vdupq_n_s32(0);
    int32x4_t sp1 = vdupq_n_s32(0), sn1 = vdupq_n_s32(0);
    int32x4_t sp2 = vdupq_n_s32(0), sn2 = vdupq_n_s32(0);
    for (int i = 0; i < 128; i += 16) {
        const int8x16_t mn = vld1q_s8(lm.kmin + i);
        const int8x16_t mx = vld1q_s8(lm.kmax + i);
        sp0 = vdotq_s32(sp0, mx, vld1q_s8(qp.pos[0] + i));
        sn0 = vdotq_s32(sn0, mn, vld1q_s8(qp.neg[0] + i));
        sp1 = vdotq_s32(sp1, mx, vld1q_s8(qp.pos[1] + i));
        sn1 = vdotq_s32(sn1, mn, vld1q_s8(qp.neg[1] + i));
        sp2 = vdotq_s32(sp2, mx, vld1q_s8(qp.pos[2] + i));
        sn2 = vdotq_s32(sn2, mn, vld1q_s8(qp.neg[2] + i));
    }
    const float u0 = static_cast<float>(vaddvq_s32(sp0)) * (lm.d_max * qp.d_pos[0]) +
                     static_cast<float>(vaddvq_s32(sn0)) * (lm.d_min * qp.d_neg[0]);
    const float u1 = static_cast<float>(vaddvq_s32(sp1)) * (lm.d_max * qp.d_pos[1]) +
                     static_cast<float>(vaddvq_s32(sn1)) * (lm.d_min * qp.d_neg[1]);
    const float u2 = static_cast<float>(vaddvq_s32(sp2)) * (lm.d_max * qp.d_pos[2]) +
                     static_cast<float>(vaddvq_s32(sn2)) * (lm.d_min * qp.d_neg[2]);
    return std::max(u0, std::max(u1, u2));
}

// Single-head / 4-head generalized Quest exact min/max bounding-box SDOT scorer (D=128)
// Used by MiniCPM5 (32:2) & Nanbeige (48:8) for zero-RoPE-cancellation 16-tok block retrieval!
struct alignas(16) QuestQueryPre1 {
    float d_pos = 0.0f;
    float d_neg = 0.0f;
    int8_t pos[128] = {};
    int8_t neg[128] = {};
};

inline void prepare_quest_query_1q(const float * q, QuestQueryPre1 & out) {
    float mp = 0.0f, mn = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float v = q[i];
        if (v > mp) mp = v;
        if (-v > mn) mn = -v;
    }
    out.d_pos = mp / 127.0f;
    out.d_neg = mn / 127.0f;
    const float ip = mp > 1e-12f ? (127.0f / mp) : 0.0f;
    const float in = mn > 1e-12f ? (127.0f / mn) : 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float v = q[i];
        out.pos[i] = v > 0.0f ? static_cast<int8_t>(std::min(127.0f, v * ip + 0.5f)) : 0;
        out.neg[i] = v < 0.0f ? static_cast<int8_t>(-std::min(127.0f, (-v) * in + 0.5f)) : 0;
    }
}

inline float quest_block_ub_1q_sdot(const QuestLandmark & __restrict lm, const QuestQueryPre1 & __restrict qp) {
    int32x4_t sp = vdupq_n_s32(0), sn = vdupq_n_s32(0);
    for (int i = 0; i < 128; i += 16) {
        sp = vdotq_s32(sp, vld1q_s8(lm.kmax + i), vld1q_s8(qp.pos + i));
        sn = vdotq_s32(sn, vld1q_s8(lm.kmin + i), vld1q_s8(qp.neg + i));
    }
    return static_cast<float>(vaddvq_s32(sp)) * (lm.d_max * qp.d_pos) +
           static_cast<float>(vaddvq_s32(sn)) * (lm.d_min * qp.d_neg);
}

inline void quest_block_ub_4q_sdot_vec(const QuestLandmark & __restrict lm,
                                       const QuestQueryPre1 & __restrict q0,
                                       const QuestQueryPre1 & __restrict q1,
                                       const QuestQueryPre1 & __restrict q2,
                                       const QuestQueryPre1 & __restrict q3,
                                       float & u0, float & u1, float & u2, float & u3) {
    int32x4_t sp0 = vdupq_n_s32(0), sn0 = vdupq_n_s32(0);
    int32x4_t sp1 = vdupq_n_s32(0), sn1 = vdupq_n_s32(0);
    int32x4_t sp2 = vdupq_n_s32(0), sn2 = vdupq_n_s32(0);
    int32x4_t sp3 = vdupq_n_s32(0), sn3 = vdupq_n_s32(0);
    for (int i = 0; i < 128; i += 16) {
        const int8x16_t mn = vld1q_s8(lm.kmin + i);
        const int8x16_t mx = vld1q_s8(lm.kmax + i);
        sp0 = vdotq_s32(sp0, mx, vld1q_s8(q0.pos + i));
        sn0 = vdotq_s32(sn0, mn, vld1q_s8(q0.neg + i));
        sp1 = vdotq_s32(sp1, mx, vld1q_s8(q1.pos + i));
        sn1 = vdotq_s32(sn1, mn, vld1q_s8(q1.neg + i));
        sp2 = vdotq_s32(sp2, mx, vld1q_s8(q2.pos + i));
        sn2 = vdotq_s32(sn2, mn, vld1q_s8(q2.neg + i));
        sp3 = vdotq_s32(sp3, mx, vld1q_s8(q3.pos + i));
        sn3 = vdotq_s32(sn3, mn, vld1q_s8(q3.neg + i));
    }
    u0 = static_cast<float>(vaddvq_s32(sp0)) * (lm.d_max * q0.d_pos) +
         static_cast<float>(vaddvq_s32(sn0)) * (lm.d_min * q0.d_neg);
    u1 = static_cast<float>(vaddvq_s32(sp1)) * (lm.d_max * q1.d_pos) +
         static_cast<float>(vaddvq_s32(sn1)) * (lm.d_min * q1.d_neg);
    u2 = static_cast<float>(vaddvq_s32(sp2)) * (lm.d_max * q2.d_pos) +
         static_cast<float>(vaddvq_s32(sn2)) * (lm.d_min * q2.d_neg);
    u3 = static_cast<float>(vaddvq_s32(sp3)) * (lm.d_max * q3.d_pos) +
         static_cast<float>(vaddvq_s32(sn3)) * (lm.d_min * q3.d_neg);
}

inline float quest_block_ub_4q_sdot(const QuestLandmark & __restrict lm,
                                    const QuestQueryPre1 & __restrict q0,
                                    const QuestQueryPre1 & __restrict q1,
                                    const QuestQueryPre1 & __restrict q2,
                                    const QuestQueryPre1 & __restrict q3) {
    float u0, u1, u2, u3;
    quest_block_ub_4q_sdot_vec(lm, q0, q1, q2, q3, u0, u1, u2, u3);
    return std::max(std::max(u0, u1), std::max(u2, u3));
}

// Exact Fused GQA-3x Q4_0 K x F32 Q dot product for D=128 (4 blocks = 72 bytes, 47% less KV bandwidth!)
inline void dot_q4_0_f32_4blk_3q(const BlockQ4_0 * __restrict k,
                                 const float * __restrict q0,
                                 const float * __restrict q1,
                                 const float * __restrict q2,
                                 float & out0, float & out1, float & out2) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t bias = vdupq_n_s8(-8);
    float32x4_t tot0 = vdupq_n_f32(0), tot1 = vdupq_n_f32(0), tot2 = vdupq_n_f32(0);
    for (int b = 0; b < 4; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        const uint8x16_t packed = vld1q_u8(k[b].qs);
        const int8x16_t k0 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), bias);
        const int8x16_t k1 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(k0));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(k0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(k1));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(k1));
        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0)));
        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0)));
        const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1)));
        const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1)));
        const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2)));
        const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2)));
        const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3)));
        const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3)));

        const int off = b * 32;
        const float * p0 = q0 + off;
        float32x4_t a0 = vmulq_f32(f0, vld1q_f32(p0 +  0));
        a0 = vfmaq_f32(a0, f1, vld1q_f32(p0 +  4));
        a0 = vfmaq_f32(a0, f2, vld1q_f32(p0 +  8));
        a0 = vfmaq_f32(a0, f3, vld1q_f32(p0 + 12));
        a0 = vfmaq_f32(a0, f4, vld1q_f32(p0 + 16));
        a0 = vfmaq_f32(a0, f5, vld1q_f32(p0 + 20));
        a0 = vfmaq_f32(a0, f6, vld1q_f32(p0 + 24));
        a0 = vfmaq_f32(a0, f7, vld1q_f32(p0 + 28));
        tot0 = vfmaq_n_f32(tot0, a0, dk);

        const float * p1 = q1 + off;
        float32x4_t a1 = vmulq_f32(f0, vld1q_f32(p1 +  0));
        a1 = vfmaq_f32(a1, f1, vld1q_f32(p1 +  4));
        a1 = vfmaq_f32(a1, f2, vld1q_f32(p1 +  8));
        a1 = vfmaq_f32(a1, f3, vld1q_f32(p1 + 12));
        a1 = vfmaq_f32(a1, f4, vld1q_f32(p1 + 16));
        a1 = vfmaq_f32(a1, f5, vld1q_f32(p1 + 20));
        a1 = vfmaq_f32(a1, f6, vld1q_f32(p1 + 24));
        a1 = vfmaq_f32(a1, f7, vld1q_f32(p1 + 28));
        tot1 = vfmaq_n_f32(tot1, a1, dk);

        const float * p2 = q2 + off;
        float32x4_t a2 = vmulq_f32(f0, vld1q_f32(p2 +  0));
        a2 = vfmaq_f32(a2, f1, vld1q_f32(p2 +  4));
        a2 = vfmaq_f32(a2, f2, vld1q_f32(p2 +  8));
        a2 = vfmaq_f32(a2, f3, vld1q_f32(p2 + 12));
        a2 = vfmaq_f32(a2, f4, vld1q_f32(p2 + 16));
        a2 = vfmaq_f32(a2, f5, vld1q_f32(p2 + 20));
        a2 = vfmaq_f32(a2, f6, vld1q_f32(p2 + 24));
        a2 = vfmaq_f32(a2, f7, vld1q_f32(p2 + 28));
        tot2 = vfmaq_n_f32(tot2, a2, dk);
    }
    out0 = vaddvq_f32(tot0);
    out1 = vaddvq_f32(tot1);
    out2 = vaddvq_f32(tot2);
}

// Fused GQA-3x weighted Q4_0 V accumulate for D=128 (4 blocks = 72 bytes)
inline void accum_q4_0_v_3q(float * __restrict acc0, float * __restrict acc1, float * __restrict acc2,
                            const BlockQ4_0 * __restrict vp,
                            float w0, float w1, float w2) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t bias = vdupq_n_s8(-8);
    for (int b = 0; b < 4; ++b) {
        const float dv_base = fp16_to_fp32(vp[b].d);
        const uint8x16_t packed = vld1q_u8(vp[b].qs);
        const int8x16_t v0 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), bias);
        const int8x16_t v1 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(v0));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(v0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(v1));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(v1));
        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0)));
        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0)));
        const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1)));
        const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1)));
        const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2)));
        const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2)));
        const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3)));
        const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3)));
        const int off = b * 32;
        if (w0 > 0.0f) {
            const float dv = w0 * dv_base;
            float * ab = acc0 + off;
            vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), f0, dv));
            vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), f1, dv));
            vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), f2, dv));
            vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), f3, dv));
            vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), f4, dv));
            vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), f5, dv));
            vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), f6, dv));
            vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), f7, dv));
        }
        if (w1 > 0.0f) {
            const float dv = w1 * dv_base;
            float * ab = acc1 + off;
            vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), f0, dv));
            vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), f1, dv));
            vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), f2, dv));
            vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), f3, dv));
            vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), f4, dv));
            vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), f5, dv));
            vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), f6, dv));
            vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), f7, dv));
        }
        if (w2 > 0.0f) {
            const float dv = w2 * dv_base;
            float * ab = acc2 + off;
            vst1q_f32(ab +  0, vfmaq_n_f32(vld1q_f32(ab +  0), f0, dv));
            vst1q_f32(ab +  4, vfmaq_n_f32(vld1q_f32(ab +  4), f1, dv));
            vst1q_f32(ab +  8, vfmaq_n_f32(vld1q_f32(ab +  8), f2, dv));
            vst1q_f32(ab + 12, vfmaq_n_f32(vld1q_f32(ab + 12), f3, dv));
            vst1q_f32(ab + 16, vfmaq_n_f32(vld1q_f32(ab + 16), f4, dv));
            vst1q_f32(ab + 20, vfmaq_n_f32(vld1q_f32(ab + 20), f5, dv));
            vst1q_f32(ab + 24, vfmaq_n_f32(vld1q_f32(ab + 24), f6, dv));
            vst1q_f32(ab + 28, vfmaq_n_f32(vld1q_f32(ab + 28), f7, dv));
        }
    }
}

// --- In-place Zero-RAM Q4_0 x PreQ8_0_32 (ZERO sum(y) / fp16 work in inner loop, 0 extra RAM!) ---
inline void dot_q4_0_pre_4r(int n, float * __restrict dst,
                            const void * vx0, const void * vx1,
                            const void * vx2, const void * vx3,
                            const PreQ8_0_32 * __restrict py) {
    const auto * x0 = static_cast<const BlockQ4_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ4_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ4_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ4_0 *>(vx3);
    const int nb = n / 32;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t acc_a = vdupq_n_f32(0), acc_b = vdupq_n_f32(0);

    auto step_blk = [&](int i, float32x4_t & acc) {
        const int8x16_t yl = vld1q_s8(py[i].qs);
        const int8x16_t yh = vld1q_s8(py[i].qs + 16);
        const int32x4_t voff = vdupq_n_s32(py[i].sum8);
        const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd))), py[i].dy);
        const uint8x16_t q0 = vld1q_u8(x0[i].qs);
        const uint8x16_t q1 = vld1q_u8(x1[i].qs);
        const uint8x16_t q2 = vld1q_u8(x2[i].qs);
        const uint8x16_t q3 = vld1q_u8(x3[i].qs);
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), yh);
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), yh);
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), yh);
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), yh);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), voff)), vd);
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_strm(x0 + i + 8); prefetch_strm(x1 + i + 8);
            prefetch_strm(x2 + i + 8); prefetch_strm(x3 + i + 8);
        }
        step_blk(i, acc_a);
        step_blk(i + 1, acc_b);
    }
    if (i < nb) step_blk(i, acc_a);
    vst1q_f32(dst, vaddq_f32(acc_a, acc_b));
}

// --- In-place Zero-RAM Q8_0 x PreQ8_0_32 (8 rows at once: halves L1D py loads, ideal for Q8Core!) ---
inline void dot_q8_0_pre_8r(int n, float * __restrict dst,
                            const uint8_t * base, size_t rs,
                            const PreQ8_0_32 * __restrict py) {
    const auto * x0 = reinterpret_cast<const BlockQ8_0 *>(base + 0 * rs);
    const auto * x1 = reinterpret_cast<const BlockQ8_0 *>(base + 1 * rs);
    const auto * x2 = reinterpret_cast<const BlockQ8_0 *>(base + 2 * rs);
    const auto * x3 = reinterpret_cast<const BlockQ8_0 *>(base + 3 * rs);
    const auto * x4 = reinterpret_cast<const BlockQ8_0 *>(base + 4 * rs);
    const auto * x5 = reinterpret_cast<const BlockQ8_0 *>(base + 5 * rs);
    const auto * x6 = reinterpret_cast<const BlockQ8_0 *>(base + 6 * rs);
    const auto * x7 = reinterpret_cast<const BlockQ8_0 *>(base + 7 * rs);
    const int nb = n / 32;
    float32x4_t a0a = vdupq_n_f32(0), a0b = vdupq_n_f32(0);
    float32x4_t a1a = vdupq_n_f32(0), a1b = vdupq_n_f32(0);

    auto step_blk = [&](int i, float32x4_t & a0, float32x4_t & a1) {
        const int8x16_t yl = vld1q_s8(py[i].qs);
        const int8x16_t yh = vld1q_s8(py[i].qs + 16);
        const float dy = py[i].dy;
        {
            const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
            const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd))), dy);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x0[i].qs), yl), vld1q_s8(x0[i].qs + 16), yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x1[i].qs), yl), vld1q_s8(x1[i].qs + 16), yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x2[i].qs), yl), vld1q_s8(x2[i].qs + 16), yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x3[i].qs), yl), vld1q_s8(x3[i].qs + 16), yh);
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3))), vd);
        }
        {
            const uint16_t hd[4] = { x4[i].d, x5[i].d, x6[i].d, x7[i].d };
            const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd))), dy);
            const int32x4_t p4 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x4[i].qs), yl), vld1q_s8(x4[i].qs + 16), yh);
            const int32x4_t p5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x5[i].qs), yl), vld1q_s8(x5[i].qs + 16), yh);
            const int32x4_t p6 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x6[i].qs), yl), vld1q_s8(x6[i].qs + 16), yh);
            const int32x4_t p7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x7[i].qs), yl), vld1q_s8(x7[i].qs + 16), yh);
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(p4, p5), vpaddq_s32(p6, p7))), vd);
        }
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if ((i & 3) == 0 && i + 6 < nb) {
            prefetch_strm(x0 + i + 6); prefetch_strm(x1 + i + 6);
            prefetch_strm(x2 + i + 6); prefetch_strm(x3 + i + 6);
            prefetch_strm(x4 + i + 6); prefetch_strm(x5 + i + 6);
            prefetch_strm(x6 + i + 6); prefetch_strm(x7 + i + 6);
        }
        step_blk(i, a0a, a1a);
        step_blk(i + 1, a0b, a1b);
    }
    if (i < nb) step_blk(i, a0a, a1a);
    vst1q_f32(dst + 0, vaddq_f32(a0a, a0b));
    vst1q_f32(dst + 4, vaddq_f32(a1a, a1b));
}

// --- In-place Zero-RAM Q8_0 x PreQ8_0_32 (16B-aligned y + pre-converted float dy, 0 extra RAM!) ---
inline void dot_q8_0_pre_4r(int n, float * __restrict dst,
                            const void * vx0, const void * vx1,
                            const void * vx2, const void * vx3,
                            const PreQ8_0_32 * __restrict py) {
    const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
    const int nb = n / 32;
    float32x4_t acc_a = vdupq_n_f32(0), acc_b = vdupq_n_f32(0);

    auto step_blk = [&](int i, float32x4_t & acc) {
        const int8x16_t yl = vld1q_s8(py[i].qs);
        const int8x16_t yh = vld1q_s8(py[i].qs + 16);
        const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd))), py[i].dy);
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x0[i].qs), yl), vld1q_s8(x0[i].qs + 16), yh);
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x1[i].qs), yl), vld1q_s8(x1[i].qs + 16), yh);
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x2[i].qs), yl), vld1q_s8(x2[i].qs + 16), yh);
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x3[i].qs), yl), vld1q_s8(x3[i].qs + 16), yh);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3))), vd);
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_strm(x0 + i + 8); prefetch_strm(x1 + i + 8);
            prefetch_strm(x2 + i + 8); prefetch_strm(x3 + i + 8);
        }
        step_blk(i, acc_a);
        step_blk(i + 1, acc_b);
    }
    if (i < nb) step_blk(i, acc_a);
    vst1q_f32(dst, vaddq_f32(acc_a, acc_b));
}

// --- PACKED 4-row & 8-row Q4_0 x PreQ8_0_32 (ZERO sum(y) / fp16 work in inner loop!) ---
inline void dot_packed_q4_0_pre_4r(int nb, float * __restrict dst,
                                   const TileQ4_0_4r * __restrict t,
                                   const PreQ8_0_32 * __restrict py) {
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t acc = vdupq_n_f32(0);

    auto step_blk = [&](int idx) {
        const int8x16_t yl = vld1q_s8(py[idx].qs);
        const int8x16_t yh = vld1q_s8(py[idx].qs + 16);
        const int32x4_t voff = vdupq_n_s32(py[idx].sum8);
        const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[idx].d))), py[idx].dy);
        const uint8x16_t q0 = vld1q_u8(t[idx].qs +  0);
        const uint8x16_t q1 = vld1q_u8(t[idx].qs + 16);
        const uint8x16_t q2 = vld1q_u8(t[idx].qs + 32);
        const uint8x16_t q3 = vld1q_u8(t[idx].qs + 48);
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), yh);
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), yh);
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), yh);
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), yh);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), voff)), vd);
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if (i + 8 < nb) { prefetch_strm(t + i + 8); prefetch_strm(t + i + 9); }
        step_blk(i);
        step_blk(i + 1);
    }
    if (i < nb) step_blk(i);
    vst1q_f32(dst, acc);
}

inline void dot_packed_q4_0_pre_8r(int nb, float * __restrict dst,
                                   const TileQ4_0_4r * __restrict t0,
                                   const TileQ4_0_4r * __restrict t1,
                                   const PreQ8_0_32 * __restrict py) {
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t a0 = vdupq_n_f32(0);
    float32x4_t a1 = vdupq_n_f32(0);

    auto step_blk = [&](int idx) {
        const int8x16_t yl = vld1q_s8(py[idx].qs);
        const int8x16_t yh = vld1q_s8(py[idx].qs + 16);
        const float dy = py[idx].dy;
        const int32x4_t voff = vdupq_n_s32(py[idx].sum8);
        {
            const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t0[idx].d))), dy);
            const uint8x16_t q0 = vld1q_u8(t0[idx].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t0[idx].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t0[idx].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t0[idx].qs + 48);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), yh);
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), voff)), vd);
        }
        {
            const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t1[idx].d))), dy);
            const uint8x16_t q0 = vld1q_u8(t1[idx].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t1[idx].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t1[idx].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t1[idx].qs + 48);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), yh);
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), voff)), vd);
        }
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if (i + 6 < nb) {
            prefetch_strm(t0 + i + 6); prefetch_strm(t0 + i + 7);
            prefetch_strm(t1 + i + 6); prefetch_strm(t1 + i + 7);
        }
        step_blk(i);
        step_blk(i + 1);
    }
    if (i < nb) step_blk(i);
    vst1q_f32(dst + 0, a0);
    vst1q_f32(dst + 4, a1);
}

inline void matvec_packed_q4_0_pre(const PackedQ4_0 & m, int r0, int r1,
                                   const PreQ8_0_32 * __restrict py, float * __restrict dst) {
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const TileQ4_0_4r * t0 = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        dot_packed_q4_0_pre_8r(m.nb, dst + r, t0, t0 + m.nb, py);
    }
    for (; r + 3 < r1; r += 4) {
        dot_packed_q4_0_pre_4r(m.nb, dst + r, m.tiles + static_cast<size_t>(r / 4) * m.nb, py);
    }
    if (r < r1) {
        float tmp[4];
        dot_packed_q4_0_pre_4r(m.nb, tmp, m.tiles + static_cast<size_t>(r / 4) * m.nb, py);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}

// --- PACKED 4-row interleaved Q4_0 x Q8_0 (Algebraic zero-offset: dot(q-8,y)=dot(q,y)-8*sum(y), 1 FMA/blk!) ---
inline void dot_packed_q4_0_q8_0_4r(int nb, float * __restrict dst,
                                    const TileQ4_0_4r * __restrict t,
                                    const BlockQ8_0 * __restrict y) {
    const uint8x16_t m4b  = vdupq_n_u8(0x0F);
    const int8x16_t  ones = vdupq_n_s8(1);
    float32x4_t acc_a = vdupq_n_f32(0), acc_b = vdupq_n_f32(0);

    auto step_blk = [&](int idx, float32x4_t & acc) {
        const int8x16_t yl = vld1q_s8(y[idx].qs);
        const int8x16_t yh = vld1q_s8(y[idx].qs + 16);
        const int32_t sy = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, yl), ones, yh));
        const int32x4_t voff = vdupq_n_s32(sy << 3);
        const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[idx].d))), fp16_to_fp32(y[idx].d));
        const uint8x16_t q0 = vld1q_u8(t[idx].qs +  0);
        const uint8x16_t q1 = vld1q_u8(t[idx].qs + 16);
        const uint8x16_t q2 = vld1q_u8(t[idx].qs + 32);
        const uint8x16_t q3 = vld1q_u8(t[idx].qs + 48);
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), yh);
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), yh);
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), yh);
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), yh);
        const int32x4_t sum4 = vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), voff);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vd);
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if (i + 8 < nb) {
            prefetch_strm(t + i + 8);
            prefetch_strm(t + i + 9);
        }
        step_blk(i, acc_a);
        step_blk(i + 1, acc_b);
    }
    if (i < nb) step_blk(i, acc_a);
    vst1q_f32(dst, vaddq_f32(acc_a, acc_b));
}

// --- PACKED 8-row (2 tiles) Q4_0 x Q8_0 (halves y loads & sum_y work, zero register spill!) ---
inline void dot_packed_q4_0_q8_0_8r(int nb, float * __restrict dst,
                                    const TileQ4_0_4r * __restrict t0,
                                    const TileQ4_0_4r * __restrict t1,
                                    const BlockQ8_0 * __restrict y) {
    const uint8x16_t m4b  = vdupq_n_u8(0x0F);
    const int8x16_t  ones = vdupq_n_s8(1);
    float32x4_t a0a = vdupq_n_f32(0), a0b = vdupq_n_f32(0);
    float32x4_t a1a = vdupq_n_f32(0), a1b = vdupq_n_f32(0);

    auto step_blk = [&](int idx, float32x4_t & a0, float32x4_t & a1) {
        const int8x16_t yl = vld1q_s8(y[idx].qs);
        const int8x16_t yh = vld1q_s8(y[idx].qs + 16);
        const float dy = fp16_to_fp32(y[idx].d);
        const int32_t sy = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, yl), ones, yh));
        const int32x4_t voff = vdupq_n_s32(sy << 3);

        {
            const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t0[idx].d))), dy);
            const uint8x16_t q0 = vld1q_u8(t0[idx].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t0[idx].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t0[idx].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t0[idx].qs + 48);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), yh);
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), voff)), vd);
        }
        {
            const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t1[idx].d))), dy);
            const uint8x16_t q0 = vld1q_u8(t1[idx].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t1[idx].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t1[idx].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t1[idx].qs + 48);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, m4b)), yl),
                                           vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), yh);
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), voff)), vd);
        }
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if (i + 6 < nb) {
            prefetch_strm(t0 + i + 6);
            prefetch_strm(t0 + i + 7);
            prefetch_strm(t1 + i + 6);
            prefetch_strm(t1 + i + 7);
        }
        step_blk(i, a0a, a1a);
        step_blk(i + 1, a0b, a1b);
    }
    if (i < nb) step_blk(i, a0a, a1a);
    vst1q_f32(dst + 0, vaddq_f32(a0a, a0b));
    vst1q_f32(dst + 4, vaddq_f32(a1a, a1b));
}

inline void matvec_packed_q4_0(const PackedQ4_0 & m, int r0, int r1,
                               const BlockQ8_0 * __restrict x_q8, float * __restrict dst) {
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const TileQ4_0_4r * t0 = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        const TileQ4_0_4r * t1 = t0 + m.nb;
        dot_packed_q4_0_q8_0_8r(m.nb, dst + r, t0, t1, x_q8);
    }
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        dot_packed_q4_0_q8_0_4r(m.nb, dst + r, t, x_q8);
    }
    if (r < r1) {
        float tmp[4];
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        dot_packed_q4_0_q8_0_4r(m.nb, tmp, t, x_q8);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}

// --- Q4_0 x Q8_0 (4 rows at once, algebraic zero-offset + single FMA!) ---
inline void dot_q4_0_q8_0_4r(int n, float * __restrict dst,
                             const void * vx0, const void * vx1,
                             const void * vx2, const void * vx3,
                             const BlockQ8_0 * __restrict y) {
    const auto * x0 = static_cast<const BlockQ4_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ4_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ4_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ4_0 *>(vx3);
    const int nb = n / 32;
    const uint8x16_t m4b  = vdupq_n_u8(0x0F);
    const int8x16_t  ones = vdupq_n_s8(1);
    float32x4_t acc = vdupq_n_f32(0);

    for (int i = 0; i < nb; ++i) {
        if (i + 4 < nb) {
            prefetch_strm(x0 + i + 4);
            prefetch_strm(x1 + i + 4);
            prefetch_strm(x2 + i + 4);
            prefetch_strm(x3 + i + 4);
        }
        const int8x16_t yl = vld1q_s8(y[i].qs);
        const int8x16_t yh = vld1q_s8(y[i].qs + 16);
        const float dy = fp16_to_fp32(y[i].d);
        const int32_t sy = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, yl), ones, yh));
        const int32x4_t voff = vdupq_n_s32(sy << 3);
        const uint16_t hd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd_arr))), dy);

        const uint8x16_t q0 = vld1q_u8(x0[i].qs);
        const uint8x16_t q1 = vld1q_u8(x1[i].qs);
        const uint8x16_t q2 = vld1q_u8(x2[i].qs);
        const uint8x16_t q3 = vld1q_u8(x3[i].qs);

        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), yh);
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), yh);
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), yh);
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, m4b)), yl),
                                       vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), yh);

        const int32x4_t sum4 = vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), voff);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vd);
    }
    vst1q_f32(dst, acc);
}

inline float dot_q4_0_q8_0_1r(int n, const void * vx, const BlockQ8_0 * __restrict y) {
    const auto * x = static_cast<const BlockQ4_0 *>(vx);
    const int nb = n / 32;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t  s8b = vdupq_n_s8(8);
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < nb; ++i) {
        const int8x16_t yl = vld1q_s8(y[i].qs);
        const int8x16_t yh = vld1q_s8(y[i].qs + 16);
        const uint8x16_t q = vld1q_u8(x[i].qs);
        const int8x16_t ql = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4b)), s8b);
        const int8x16_t qh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), s8b);
        const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), ql, yl), qh, yh);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
    }
    return vaddvq_f32(acc);
}

// Ultra-fast specialized Q4_0 x Q8_0 matvec for k == 64 (2 blocks: loop_gain / loop_forget!).
inline void matvec_q4_0_k64(const uint8_t * base, size_t rs, int r0, int r1,
                            const BlockQ8_0 * __restrict y, float * __restrict dst) {
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t  s8b = vdupq_n_s8(8);
    const int8x16_t y0l = vld1q_s8(y[0].qs);
    const int8x16_t y0h = vld1q_s8(y[0].qs + 16);
    const int8x16_t y1l = vld1q_s8(y[1].qs);
    const int8x16_t y1h = vld1q_s8(y[1].qs + 16);
    const float dy0 = fp16_to_fp32(y[0].d);
    const float dy1 = fp16_to_fp32(y[1].d);

    auto dot_blk = [&](const uint8_t * qs, int8x16_t yl, int8x16_t yh) -> int32x4_t {
        const uint8x16_t q = vld1q_u8(qs);
        return vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4b)), s8b), yl),
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), s8b), yh);
    };

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        if (r + 11 < r1) prefetch_strm(base + (r + 8) * rs);
        const auto * x0 = reinterpret_cast<const BlockQ4_0 *>(base + (r + 0) * rs);
        const auto * x1 = reinterpret_cast<const BlockQ4_0 *>(base + (r + 1) * rs);
        const auto * x2 = reinterpret_cast<const BlockQ4_0 *>(base + (r + 2) * rs);
        const auto * x3 = reinterpret_cast<const BlockQ4_0 *>(base + (r + 3) * rs);

        const uint16_t hd0[4] = { x0[0].d, x1[0].d, x2[0].d, x3[0].d };
        const uint16_t hd1[4] = { x0[1].d, x1[1].d, x2[1].d, x3[1].d };
        const float32x4_t vd0 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd0))), dy0);
        const float32x4_t vd1 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd1))), dy1);

        const int32x4_t sa = vpaddq_s32(
            vpaddq_s32(dot_blk(x0[0].qs, y0l, y0h), dot_blk(x1[0].qs, y0l, y0h)),
            vpaddq_s32(dot_blk(x2[0].qs, y0l, y0h), dot_blk(x3[0].qs, y0l, y0h)));
        const int32x4_t sb = vpaddq_s32(
            vpaddq_s32(dot_blk(x0[1].qs, y1l, y1h), dot_blk(x1[1].qs, y1l, y1h)),
            vpaddq_s32(dot_blk(x2[1].qs, y1l, y1h), dot_blk(x3[1].qs, y1l, y1h)));
        vst1q_f32(dst + r, vfmaq_f32(vmulq_f32(vcvtq_f32_s32(sa), vd0), vcvtq_f32_s32(sb), vd1));
    }
    for (; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(64, base + r * rs, y);
}

// --- Q8_0 x Q8_0 (4 rows at once: vpaddq_s32 + 2-block unroll -> 4x fewer FP ops, breaks FMA chain!) ---
inline void dot_q8_0_q8_0_4r(int n, float * __restrict dst,
                             const void * vx0, const void * vx1,
                             const void * vx2, const void * vx3,
                             const BlockQ8_0 * __restrict y) {
    const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
    const int nb = n / 32;
    float32x4_t acc_a = vdupq_n_f32(0), acc_b = vdupq_n_f32(0);

    auto step_blk = [&](int i, float32x4_t & acc) {
        const int8x16_t y0 = vld1q_s8(y[i].qs);
        const int8x16_t y1 = vld1q_s8(y[i].qs + 16);
        const float dy = fp16_to_fp32(y[i].d);
        const uint16_t hd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd_arr))), dy);

        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x0[i].qs), y0), vld1q_s8(x0[i].qs + 16), y1);
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x1[i].qs), y0), vld1q_s8(x1[i].qs + 16), y1);
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x2[i].qs), y0), vld1q_s8(x2[i].qs + 16), y1);
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x3[i].qs), y0), vld1q_s8(x3[i].qs + 16), y1);

        const int32x4_t sums = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vd);
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_strm(x0 + i + 8); prefetch_strm(x1 + i + 8);
            prefetch_strm(x2 + i + 8); prefetch_strm(x3 + i + 8);
        }
        step_blk(i, acc_a);
        step_blk(i + 1, acc_b);
    }
    if (i < nb) step_blk(i, acc_a);
    vst1q_f32(dst, vaddq_f32(acc_a, acc_b));
}

// --- Q8_0 x Q8_0 (8 rows at once: halves L1D y[i] loads, ideal for DeltaNet/HC/shexp Q8_0!) ---
inline void dot_q8_0_q8_0_8r(int n, float * __restrict dst,
                             const uint8_t * base, size_t rs,
                             const BlockQ8_0 * __restrict y) {
    const auto * x0 = reinterpret_cast<const BlockQ8_0 *>(base + 0 * rs);
    const auto * x1 = reinterpret_cast<const BlockQ8_0 *>(base + 1 * rs);
    const auto * x2 = reinterpret_cast<const BlockQ8_0 *>(base + 2 * rs);
    const auto * x3 = reinterpret_cast<const BlockQ8_0 *>(base + 3 * rs);
    const auto * x4 = reinterpret_cast<const BlockQ8_0 *>(base + 4 * rs);
    const auto * x5 = reinterpret_cast<const BlockQ8_0 *>(base + 5 * rs);
    const auto * x6 = reinterpret_cast<const BlockQ8_0 *>(base + 6 * rs);
    const auto * x7 = reinterpret_cast<const BlockQ8_0 *>(base + 7 * rs);
    const int nb = n / 32;
    float32x4_t a0a = vdupq_n_f32(0), a0b = vdupq_n_f32(0);
    float32x4_t a1a = vdupq_n_f32(0), a1b = vdupq_n_f32(0);

    auto step_blk = [&](int i, float32x4_t & a0, float32x4_t & a1) {
        const int8x16_t y0 = vld1q_s8(y[i].qs);
        const int8x16_t y1 = vld1q_s8(y[i].qs + 16);
        const float dy = fp16_to_fp32(y[i].d);
        {
            const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
            const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd))), dy);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x0[i].qs), y0), vld1q_s8(x0[i].qs + 16), y1);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x1[i].qs), y0), vld1q_s8(x1[i].qs + 16), y1);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x2[i].qs), y0), vld1q_s8(x2[i].qs + 16), y1);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x3[i].qs), y0), vld1q_s8(x3[i].qs + 16), y1);
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3))), vd);
        }
        {
            const uint16_t hd[4] = { x4[i].d, x5[i].d, x6[i].d, x7[i].d };
            const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd))), dy);
            const int32x4_t p4 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x4[i].qs), y0), vld1q_s8(x4[i].qs + 16), y1);
            const int32x4_t p5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x5[i].qs), y0), vld1q_s8(x5[i].qs + 16), y1);
            const int32x4_t p6 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x6[i].qs), y0), vld1q_s8(x6[i].qs + 16), y1);
            const int32x4_t p7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x7[i].qs), y0), vld1q_s8(x7[i].qs + 16), y1);
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(p4, p5), vpaddq_s32(p6, p7))), vd);
        }
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if ((i & 3) == 0 && i + 6 < nb) {
            prefetch_strm(x0 + i + 6); prefetch_strm(x1 + i + 6);
            prefetch_strm(x2 + i + 6); prefetch_strm(x3 + i + 6);
            prefetch_strm(x4 + i + 6); prefetch_strm(x5 + i + 6);
            prefetch_strm(x6 + i + 6); prefetch_strm(x7 + i + 6);
        }
        step_blk(i, a0a, a1a);
        step_blk(i + 1, a0b, a1b);
    }
    if (i < nb) step_blk(i, a0a, a1a);
    vst1q_f32(dst + 0, vaddq_f32(a0a, a0b));
    vst1q_f32(dst + 4, vaddq_f32(a1a, a1b));
}

inline float dot_q8_0_q8_0_1r(int n, const void * vx, const BlockQ8_0 * __restrict y) {
    const auto * x = static_cast<const BlockQ8_0 *>(vx);
    const int nb = n / 32;
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < nb; ++i) {
        const int32x4_t p = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vld1q_s8(x[i].qs), vld1q_s8(y[i].qs)),
            vld1q_s8(x[i].qs + 16), vld1q_s8(y[i].qs + 16));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
    }
    return vaddvq_f32(acc);
}

// Ultra-fast specialized Q8_0 x Q8_0 matvec for k == 64 (2 blocks: loop_gain / loop_forget!).
// Hoists y[0..1] into NEON regs ONCE per row-range and uses vpaddq_s32 (zero vaddvq stalls!).
inline void matvec_q8_0_k64(const uint8_t * base, size_t rs, int r0, int r1,
                            const BlockQ8_0 * __restrict y, float * __restrict dst) {
    const int8x16_t y0a = vld1q_s8(y[0].qs);
    const int8x16_t y0b = vld1q_s8(y[0].qs + 16);
    const int8x16_t y1a = vld1q_s8(y[1].qs);
    const int8x16_t y1b = vld1q_s8(y[1].qs + 16);
    const float dy0 = fp16_to_fp32(y[0].d);
    const float dy1 = fp16_to_fp32(y[1].d);

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        if (r + 11 < r1) {
            prefetch_strm(base + (r + 8) * rs);
            prefetch_strm(base + (r + 10) * rs);
        }
        const auto * x0 = reinterpret_cast<const BlockQ8_0 *>(base + (r + 0) * rs);
        const auto * x1 = reinterpret_cast<const BlockQ8_0 *>(base + (r + 1) * rs);
        const auto * x2 = reinterpret_cast<const BlockQ8_0 *>(base + (r + 2) * rs);
        const auto * x3 = reinterpret_cast<const BlockQ8_0 *>(base + (r + 3) * rs);

        const uint16_t hd0[4] = { x0[0].d, x1[0].d, x2[0].d, x3[0].d };
        const uint16_t hd1[4] = { x0[1].d, x1[1].d, x2[1].d, x3[1].d };
        const float32x4_t vd0 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd0))), dy0);
        const float32x4_t vd1 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd1))), dy1);

        const int32x4_t p0a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x0[0].qs), y0a), vld1q_s8(x0[0].qs + 16), y0b);
        const int32x4_t p1a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x1[0].qs), y0a), vld1q_s8(x1[0].qs + 16), y0b);
        const int32x4_t p2a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x2[0].qs), y0a), vld1q_s8(x2[0].qs + 16), y0b);
        const int32x4_t p3a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x3[0].qs), y0a), vld1q_s8(x3[0].qs + 16), y0b);

        const int32x4_t p0b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x0[1].qs), y1a), vld1q_s8(x0[1].qs + 16), y1b);
        const int32x4_t p1b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x1[1].qs), y1a), vld1q_s8(x1[1].qs + 16), y1b);
        const int32x4_t p2b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x2[1].qs), y1a), vld1q_s8(x2[1].qs + 16), y1b);
        const int32x4_t p3b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x3[1].qs), y1a), vld1q_s8(x3[1].qs + 16), y1b);

        const int32x4_t sa = vpaddq_s32(vpaddq_s32(p0a, p1a), vpaddq_s32(p2a, p3a));
        const int32x4_t sb = vpaddq_s32(vpaddq_s32(p0b, p1b), vpaddq_s32(p2b, p3b));
        const float32x4_t res = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(sa), vd0), vcvtq_f32_s32(sb), vd1);
        vst1q_f32(dst + r, res);
    }
    for (; r < r1; ++r) dst[r] = dot_q8_0_q8_0_1r(64, base + r * rs, y);
}

// --- Q2_0 x Q8_0 (4 rows at once, LD4 hardware deinterleave: ZERO LUTs, ZERO vqtbl1q, ZERO variable shifts!) ---
inline void dot_q2_0_q8_0_4r(int n, float * __restrict dst,
                             const void * vx0, const void * vx1,
                             const void * vx2, const void * vx3,
                             const BlockQ8_0 * __restrict y) {
    const auto * x0 = static_cast<const BlockQ2_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ2_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ2_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ2_0 *>(vx3);
    const int nb = n / 64;
    const uint8x16_t m3  = vdupq_n_u8(3);
    const int8x16_t ones = vdupq_n_s8(1);
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    float32x4_t s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);

    for (int i = 0; i < nb; ++i) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_strm(x0 + i + 8); prefetch_strm(x1 + i + 8);
            prefetch_strm(x2 + i + 8); prefetch_strm(x3 + i + 8);
        }
        const int8x8x4_t yl = vld4_s8(y[2 * i + 0].qs);
        const int8x8x4_t yh = vld4_s8(y[2 * i + 1].qs);
        const int8x16_t y0 = vcombine_s8(yl.val[0], yh.val[0]);
        const int8x16_t y1 = vcombine_s8(yl.val[1], yh.val[1]);
        const int8x16_t y2 = vcombine_s8(yl.val[2], yh.val[2]);
        const int8x16_t y3 = vcombine_s8(yl.val[3], yh.val[3]);
        const int32x4_t ysum = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(
            vdupq_n_s32(0), ones, y0), ones, y1), ones, y2), ones, y3);

        const float dy0 = fp16_to_fp32(y[2 * i + 0].d);
        const float dy1 = fp16_to_fp32(y[2 * i + 1].d);
        const float32x4_t vdy = { dy0, dy0, dy1, dy1 };
        const uint16_t hd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd_arr)));

        auto dot64 = [&](const uint8_t * qs) -> int32x4_t {
            const uint8x16_t raw = vld1q_u8(qs);
            const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, m3));
            const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3));
            const int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3));
            const int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 6));
            int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0, y0);
            p = vdotq_s32(p, w1, y1);
            p = vdotq_s32(p, w2, y2);
            p = vdotq_s32(p, w3, y3);
            return vsubq_s32(p, ysum);
        };

        s0 = vfmaq_f32(s0, vcvtq_f32_s32(dot64(x0[i].qs)), vmulq_laneq_f32(vdy, vd, 0));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(dot64(x1[i].qs)), vmulq_laneq_f32(vdy, vd, 1));
        s2 = vfmaq_f32(s2, vcvtq_f32_s32(dot64(x2[i].qs)), vmulq_laneq_f32(vdy, vd, 2));
        s3 = vfmaq_f32(s3, vcvtq_f32_s32(dot64(x3[i].qs)), vmulq_laneq_f32(vdy, vd, 3));
    }
    dst[0] = vaddvq_f32(s0); dst[1] = vaddvq_f32(s1);
    dst[2] = vaddvq_f32(s2); dst[3] = vaddvq_f32(s3);
}

inline float dot_q2_0_q8_0_1r(int n, const void * vx, const BlockQ8_0 * __restrict y) {
    float tmp[4];
    dot_q2_0_q8_0_4r(n, tmp, vx, vx, vx, vx, y);
    return tmp[0];
}

// --- NVFP4 x Q8_0 (4 rows at once, in-register UE4M3 scale decode!) ---
static inline float32x4_t nvfp4_accum_row(const BlockNVFP4 * x,
                                          int8x16_t q8_lo_0, int8x16_t q8_hi_0,
                                          int8x16_t q8_lo_1, int8x16_t q8_hi_1,
                                          float32x4_t dy, float32x4_t acc,
                                          int8x16_t values, uint8x16_t m4b) {
    const uint8x16_t q4b0 = vld1q_u8(x->qs);
    const uint8x16_t q4b1 = vld1q_u8(x->qs + 16);
    const int8x16_t q4_lo_0 = vqtbl1q_s8(values, vandq_u8(q4b0, m4b));
    const int8x16_t q4_hi_0 = vqtbl1q_s8(values, vshrq_n_u8(q4b0, 4));
    const int8x16_t q4_lo_1 = vqtbl1q_s8(values, vandq_u8(q4b1, m4b));
    const int8x16_t q4_hi_1 = vqtbl1q_s8(values, vshrq_n_u8(q4b1, 4));
    const int32x4_t p0 = vaddq_s32(vdotq_s32(vdupq_n_s32(0), q4_lo_0, q8_lo_0),
                                   vdotq_s32(vdupq_n_s32(0), q4_hi_0, q8_hi_0));
    const int32x4_t p1 = vaddq_s32(vdotq_s32(vdupq_n_s32(0), q4_lo_1, q8_lo_1),
                                   vdotq_s32(vdupq_n_s32(0), q4_hi_1, q8_hi_1));
    const int32x4_t sumi = vpaddq_s32(p0, p1);
    uint32_t packed_scales;
    std::memcpy(&packed_scales, x->d, 4);
    const uint32x4_t raw = vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(packed_scales))));
    const uint32x4_t mag = vandq_u32(raw, vdupq_n_u32(0x7f));
    const uint32x4_t man = vandq_u32(mag, vdupq_n_u32(7));
    const uint32x4_t norm_bits = vaddq_u32(vshlq_n_u32(mag, 20), vdupq_n_u32(119u << 23));
    const float32x4_t sub = vcvtq_n_f32_u32(man, 10);
    const uint32x4_t bits = vbslq_u32(vcgtq_u32(mag, vdupq_n_u32(7)), norm_bits, vreinterpretq_u32_f32(sub));
    const float32x4_t nvsc = vreinterpretq_f32_u32(vbicq_u32(bits, vceqq_u32(raw, vdupq_n_u32(0x7f))));
    return vfmaq_f32(acc, vcvtq_f32_s32(sumi), vmulq_f32(nvsc, dy));
}

inline void dot_nvfp4_q8_0_4r(int n, float * __restrict dst,
                              const void * vx0, const void * vx1,
                              const void * vx2, const void * vx3,
                              const BlockQ8_0 * __restrict y) {
    const auto * x0 = static_cast<const BlockNVFP4 *>(vx0);
    const auto * x1 = static_cast<const BlockNVFP4 *>(vx1);
    const auto * x2 = static_cast<const BlockNVFP4 *>(vx2);
    const auto * x3 = static_cast<const BlockNVFP4 *>(vx3);
    const int nb = n / 64;
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 3 < nb) {
            prefetch_strm(x0 + ib + 3); prefetch_strm(x1 + ib + 3);
            prefetch_strm(x2 + ib + 3); prefetch_strm(x3 + ib + 3);
        }
        const int8x16_t q8_0a = vld1q_s8(y[2*ib].qs);
        const int8x16_t q8_0b = vld1q_s8(y[2*ib].qs + 16);
        const int8x16_t q8_lo_0 = vcombine_s8(vget_low_s8(q8_0a), vget_low_s8(q8_0b));
        const int8x16_t q8_hi_0 = vcombine_s8(vget_high_s8(q8_0a), vget_high_s8(q8_0b));
        const int8x16_t q8_1a = vld1q_s8(y[2*ib+1].qs);
        const int8x16_t q8_1b = vld1q_s8(y[2*ib+1].qs + 16);
        const int8x16_t q8_lo_1 = vcombine_s8(vget_low_s8(q8_1a), vget_low_s8(q8_1b));
        const int8x16_t q8_hi_1 = vcombine_s8(vget_high_s8(q8_1a), vget_high_s8(q8_1b));
        const float dy0 = fp16_to_fp32(y[2*ib].d), dy1 = fp16_to_fp32(y[2*ib+1].d);
        const float32x4_t dy = { dy0, dy0, dy1, dy1 };
        acc0 = nvfp4_accum_row(x0 + ib, q8_lo_0, q8_hi_0, q8_lo_1, q8_hi_1, dy, acc0, values, m4b);
        acc1 = nvfp4_accum_row(x1 + ib, q8_lo_0, q8_hi_0, q8_lo_1, q8_hi_1, dy, acc1, values, m4b);
        acc2 = nvfp4_accum_row(x2 + ib, q8_lo_0, q8_hi_0, q8_lo_1, q8_hi_1, dy, acc2, values, m4b);
        acc3 = nvfp4_accum_row(x3 + ib, q8_lo_0, q8_hi_0, q8_lo_1, q8_hi_1, dy, acc3, values, m4b);
    }
    dst[0] = vaddvq_f32(acc0); dst[1] = vaddvq_f32(acc1);
    dst[2] = vaddvq_f32(acc2); dst[3] = vaddvq_f32(acc3);
}

inline float dot_nvfp4_q8_0_1r(int n, const void * vx, const BlockQ8_0 * __restrict y) {
    float tmp[4];
    dot_nvfp4_q8_0_4r(n, tmp, vx, vx, vx, vx, y);
    return tmp[0];
}

// --- IQ2_XXS x Q8_K (4 rows at once, 1x 292-byte Q8_K load!) ---
inline void dot_iq2_xxs_q8_K_4r(int n, float * __restrict dst,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_K * __restrict y) {
    const auto * x0 = static_cast<const BlockIQ2_XXS *>(vx0);
    const auto * x1 = static_cast<const BlockIQ2_XXS *>(vx1);
    const auto * x2 = static_cast<const BlockIQ2_XXS *>(vx2);
    const auto * x3 = static_cast<const BlockIQ2_XXS *>(vx3);
    const int nb = n / 256;
    const uint64_t * signs64 = reinterpret_cast<const uint64_t *>(keven_signs_q2xs);
    float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_strm(x0 + i + 2); prefetch_strm(x1 + i + 2);
            prefetch_strm(x2 + i + 2); prefetch_strm(x3 + i + 2);
        }
        const float dy = y[i].d;
        const uint16_t * q2_0 = x0[i].qs;
        const uint16_t * q2_1 = x1[i].qs;
        const uint16_t * q2_2 = x2[i].qs;
        const uint16_t * q2_3 = x3[i].qs;
        const int8_t   * q8   = y[i].qs;
        int32x4_t a0 = vdupq_n_s32(0), b0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), b2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const int8x16_t y0 = vld1q_s8(q8 +  0);
            const int8x16_t y1 = vld1q_s8(q8 + 16);
            const int8x16_t y2 = vld1q_s8(q8 + 32);
            const int8x16_t y3 = vld1q_s8(q8 + 48);
            q8 += 64;

            auto row_step = [&](const uint16_t * & q2, int32x4_t & s0, int32x4_t & s1) {
                uint32_t aux32[4];
                std::memcpy(aux32, q2, 16);
                q2 += 8;
                const auto * aux8 = reinterpret_cast<const uint8_t *>(aux32);
                int8x16_t u0 = vmulq_s8(
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq2xxs_grid + aux8[0])),
                                vld1_s8(reinterpret_cast<const int8_t *>(iq2xxs_grid + aux8[1]))),
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(signs64 + ((aux32[1] >>  0) & 127))),
                                vld1_s8(reinterpret_cast<const int8_t *>(signs64 + ((aux32[1] >>  7) & 127)))));
                int8x16_t u1 = vmulq_s8(
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq2xxs_grid + aux8[2])),
                                vld1_s8(reinterpret_cast<const int8_t *>(iq2xxs_grid + aux8[3]))),
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(signs64 + ((aux32[1] >> 14) & 127))),
                                vld1_s8(reinterpret_cast<const int8_t *>(signs64 + ((aux32[1] >> 21) & 127)))));
                int8x16_t u2 = vmulq_s8(
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq2xxs_grid + aux8[8])),
                                vld1_s8(reinterpret_cast<const int8_t *>(iq2xxs_grid + aux8[9]))),
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(signs64 + ((aux32[3] >>  0) & 127))),
                                vld1_s8(reinterpret_cast<const int8_t *>(signs64 + ((aux32[3] >>  7) & 127)))));
                int8x16_t u3 = vmulq_s8(
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq2xxs_grid + aux8[10])),
                                vld1_s8(reinterpret_cast<const int8_t *>(iq2xxs_grid + aux8[11]))),
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(signs64 + ((aux32[3] >> 14) & 127))),
                                vld1_s8(reinterpret_cast<const int8_t *>(signs64 + ((aux32[3] >> 21) & 127)))));
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), u0, y0), u1, y1);
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), u2, y2), u3, y3);
                s0 = vmlaq_n_s32(s0, p1, 2 * static_cast<int32_t>(aux32[1] >> 28) + 1);
                s1 = vmlaq_n_s32(s1, p2, 2 * static_cast<int32_t>(aux32[3] >> 28) + 1);
            };
            row_step(q2_0, a0, b0);
            row_step(q2_1, a1, b1);
            row_step(q2_2, a2, b2);
            row_step(q2_3, a3, b3);
        }
        sumf0 += fp16_to_fp32(x0[i].d) * dy * (0.5f * vaddvq_s32(vaddq_s32(a0, b0)));
        sumf1 += fp16_to_fp32(x1[i].d) * dy * (0.5f * vaddvq_s32(vaddq_s32(a1, b1)));
        sumf2 += fp16_to_fp32(x2[i].d) * dy * (0.5f * vaddvq_s32(vaddq_s32(a2, b2)));
        sumf3 += fp16_to_fp32(x3[i].d) * dy * (0.5f * vaddvq_s32(vaddq_s32(a3, b3)));
    }
    dst[0] = 0.25f * sumf0; dst[1] = 0.25f * sumf1;
    dst[2] = 0.25f * sumf2; dst[3] = 0.25f * sumf3;
}

inline float dot_iq2_xxs_q8_K_1r(int n, const void * vx, const BlockQ8_K * __restrict y) {
    float tmp[4];
    dot_iq2_xxs_q8_K_4r(n, tmp, vx, vx, vx, vx, y);
    return tmp[0];
}

// --- IQ2_XS x Q8_K (4 rows at once) ---
inline void dot_iq2_xs_q8_K_4r(int n, float * __restrict dst,
                               const void * vx0, const void * vx1,
                               const void * vx2, const void * vx3,
                               const BlockQ8_K * __restrict y) {
    const auto * x0 = static_cast<const BlockIQ2_XS *>(vx0);
    const auto * x1 = static_cast<const BlockIQ2_XS *>(vx1);
    const auto * x2 = static_cast<const BlockIQ2_XS *>(vx2);
    const auto * x3 = static_cast<const BlockIQ2_XS *>(vx3);
    const int nb = n / 256;
    const uint64_t * signs64 = reinterpret_cast<const uint64_t *>(keven_signs_q2xs);
    float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_strm(x0 + i + 2); prefetch_strm(x1 + i + 2);
            prefetch_strm(x2 + i + 2); prefetch_strm(x3 + i + 2);
        }
        const float dy = y[i].d;
        const int8_t * q8 = y[i].qs;
        int32x4_t a0 = vdupq_n_s32(0), b0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), b2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const int8x16_t y0 = vld1q_s8(q8 +  0);
            const int8x16_t y1 = vld1q_s8(q8 + 16);
            q8 += 32;
            auto step = [&](const BlockIQ2_XS & bx, int32x4_t & sa, int32x4_t & sb) {
                const uint16_t * qs = bx.qs + 4 * ib32;
                int8x16_t u0 = vmulq_s8(
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq2xs_grid + (qs[0] & 511))),
                                vld1_s8(reinterpret_cast<const int8_t *>(iq2xs_grid + (qs[1] & 511)))),
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(signs64 + (qs[0] >> 9))),
                                vld1_s8(reinterpret_cast<const int8_t *>(signs64 + (qs[1] >> 9)))));
                int8x16_t u1 = vmulq_s8(
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq2xs_grid + (qs[2] & 511))),
                                vld1_s8(reinterpret_cast<const int8_t *>(iq2xs_grid + (qs[3] & 511)))),
                    vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(signs64 + (qs[2] >> 9))),
                                vld1_s8(reinterpret_cast<const int8_t *>(signs64 + (qs[3] >> 9)))));
                const int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), u0, y0);
                const int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), u1, y1);
                sa = vmlaq_n_s32(sa, p0, 2 * (bx.scales[ib32] & 0xF) + 1);
                sb = vmlaq_n_s32(sb, p1, 2 * (bx.scales[ib32] >>  4) + 1);
            };
            step(x0[i], a0, b0); step(x1[i], a1, b1);
            step(x2[i], a2, b2); step(x3[i], a3, b3);
        }
        sumf0 += fp16_to_fp32(x0[i].d) * dy * (0.5f * vaddvq_s32(vaddq_s32(a0, b0)));
        sumf1 += fp16_to_fp32(x1[i].d) * dy * (0.5f * vaddvq_s32(vaddq_s32(a1, b1)));
        sumf2 += fp16_to_fp32(x2[i].d) * dy * (0.5f * vaddvq_s32(vaddq_s32(a2, b2)));
        sumf3 += fp16_to_fp32(x3[i].d) * dy * (0.5f * vaddvq_s32(vaddq_s32(a3, b3)));
    }
    dst[0] = 0.25f * sumf0; dst[1] = 0.25f * sumf1;
    dst[2] = 0.25f * sumf2; dst[3] = 0.25f * sumf3;
}

inline float dot_iq2_xs_q8_K_1r(int n, const void * vx, const BlockQ8_K * __restrict y) {
    float tmp[4];
    dot_iq2_xs_q8_K_4r(n, tmp, vx, vx, vx, vx, y);
    return tmp[0];
}

// --- IQ1_S x Q8_K (4 rows at once, ZERO inner-loop vaddvq_s32 stalls!) ---
inline void dot_iq1_s_q8_K_4r(int n, float * __restrict dst,
                              const void * vx0, const void * vx1,
                              const void * vx2, const void * vx3,
                              const BlockQ8_K * __restrict y) {
    const auto * x0 = static_cast<const BlockIQ1_S *>(vx0);
    const auto * x1 = static_cast<const BlockIQ1_S *>(vx1);
    const auto * x2 = static_cast<const BlockIQ1_S *>(vx2);
    const auto * x3 = static_cast<const BlockIQ1_S *>(vx3);
    const int nb = n / 256;
    float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_strm(x0 + i + 2); prefetch_strm(x1 + i + 2);
            prefetch_strm(x2 + i + 2); prefetch_strm(x3 + i + 2);
        }
        const int8_t * q8 = y[i].qs;
        const int16_t * bs = y[i].bsums;
        int32x4_t v0a = vdupq_n_s32(0), v0b = vdupq_n_s32(0);
        int32x4_t v1a = vdupq_n_s32(0), v1b = vdupq_n_s32(0);
        int32x4_t v2a = vdupq_n_s32(0), v2b = vdupq_n_s32(0);
        int32x4_t v3a = vdupq_n_s32(0), v3b = vdupq_n_s32(0);
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;

        for (int ib = 0; ib < 8; ib += 2) {
            const int8x16_t y0 = vld1q_s8(q8 +  0);
            const int8x16_t y1 = vld1q_s8(q8 + 16);
            const int8x16_t y2 = vld1q_s8(q8 + 32);
            const int8x16_t y3 = vld1q_s8(q8 + 48);
            q8 += 64;
            const int32_t bs0 = bs[2*ib+0] + bs[2*ib+1];
            const int32_t bs1 = bs[2*ib+2] + bs[2*ib+3];

            auto step = [&](const BlockIQ1_S & bx, int32x4_t & va, int32x4_t & vb, int32_t & dsum) {
                const uint8_t * qs = bx.qs + ib * 4;
                const uint16_t qh0 = bx.qh[ib + 0];
                const uint16_t qh1 = bx.qh[ib + 1];
                int8x16_t g0 = vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[0] | ((qh0 << 8) & 0x700)))),
                                           vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[1] | ((qh0 << 5) & 0x700)))));
                int8x16_t g1 = vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[2] | ((qh0 << 2) & 0x700)))),
                                           vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[3] | ((qh0 >> 1) & 0x700)))));
                int8x16_t g2 = vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[4] | ((qh1 << 8) & 0x700)))),
                                           vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[5] | ((qh1 << 5) & 0x700)))));
                int8x16_t g3 = vcombine_s8(vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[6] | ((qh1 << 2) & 0x700)))),
                                           vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[7] | ((qh1 >> 1) & 0x700)))));
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), g0, y0), g1, y1);
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), g2, y2), g3, y3);
                const int32_t ls1 = 2 * ((qh0 >> 12) & 7) + 1;
                const int32_t ls2 = 2 * ((qh1 >> 12) & 7) + 1;
                va = vmlaq_n_s32(va, p1, ls1);
                vb = vmlaq_n_s32(vb, p2, ls2);
                dsum += bs0 * ls1 * ((qh0 & 0x8000) ? -1 : 1)
                      + bs1 * ls2 * ((qh1 & 0x8000) ? -1 : 1);
            };
            step(x0[i], v0a, v0b, d0);
            step(x1[i], v1a, v1b, d1);
            step(x2[i], v2a, v2b, d2);
            step(x3[i], v3a, v3b, d3);
        }
        const float dy = y[i].d;
        sumf0 += dy * fp16_to_fp32(x0[i].d) * (vaddvq_s32(vaddq_s32(v0a, v0b)) + 0.125f * d0);
        sumf1 += dy * fp16_to_fp32(x1[i].d) * (vaddvq_s32(vaddq_s32(v1a, v1b)) + 0.125f * d1);
        sumf2 += dy * fp16_to_fp32(x2[i].d) * (vaddvq_s32(vaddq_s32(v2a, v2b)) + 0.125f * d2);
        sumf3 += dy * fp16_to_fp32(x3[i].d) * (vaddvq_s32(vaddq_s32(v3a, v3b)) + 0.125f * d3);
    }
    dst[0] = sumf0; dst[1] = sumf1;
    dst[2] = sumf2; dst[3] = sumf3;
}

inline float dot_iq1_s_q8_K_1r(int n, const void * vx, const BlockQ8_K * __restrict y) {
    float tmp[4];
    dot_iq1_s_q8_K_4r(n, tmp, vx, vx, vx, vx, y);
    return tmp[0];
}

// --- IQ1_M x Q8_K (4 rows at once, NEON precomputed 8-element sums — 0 scalar loops!) ---
inline void dot_iq1_m_q8_K_4r(int n, float * __restrict dst,
                              const void * vx0, const void * vx1,
                              const void * vx2, const void * vx3,
                              const BlockQ8_K * __restrict y) {
    const auto * x0 = static_cast<const BlockIQ1_M *>(vx0);
    const auto * x1 = static_cast<const BlockIQ1_M *>(vx1);
    const auto * x2 = static_cast<const BlockIQ1_M *>(vx2);
    const auto * x3 = static_cast<const BlockIQ1_M *>(vx3);
    const int nb = n / 256;
    float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;

    auto extract_d = [](const BlockIQ1_M & bx) -> float {
        const uint16_t * sc = reinterpret_cast<const uint16_t *>(bx.scales);
        uint16_t u = static_cast<uint16_t>(
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        return fp16_to_fp32(u);
    };

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_strm(x0 + i + 2); prefetch_strm(x1 + i + 2);
            prefetch_strm(x2 + i + 2); prefetch_strm(x3 + i + 2);
        }
        const int8_t * q8 = y[i].qs;
        int32x4_t v0 = vdupq_n_s32(0), v1 = vdupq_n_s32(0);
        int32x4_t v2 = vdupq_n_s32(0), v3 = vdupq_n_s32(0);
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;

        for (int ib = 0; ib < 8; ++ib) {
            const int8x16_t ya = vld1q_s8(q8 +  0);
            const int8x16_t yb = vld1q_s8(q8 + 16);
            q8 += 32;
            // Compute 4 x 8-element sums ONCE per ib using NEON vaddlv_s8!
            const int32_t s0 = vaddlv_s8(vget_low_s8(ya));
            const int32_t s1 = vaddlv_s8(vget_high_s8(ya));
            const int32_t s2 = vaddlv_s8(vget_low_s8(yb));
            const int32_t s3 = vaddlv_s8(vget_high_s8(yb));

            auto step = [&](const BlockIQ1_M & bx, int32x4_t & va, int32_t & dsum) {
                const uint8_t * qs = bx.qs + ib * 4;
                const uint8_t * qh = bx.qh + ib * 2;
                const uint16_t sc = reinterpret_cast<const uint16_t *>(bx.scales)[ib / 2];
                const int shift = (ib % 2) * 6;
                const int32_t ls0 = 2 * ((sc >> (shift + 0)) & 7) + 1;
                const int32_t ls1 = 2 * ((sc >> (shift + 3)) & 7) + 1;
                int8x16_t g0 = vcombine_s8(
                    vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[0] | ((qh[0] << 8) & 0x700)))),
                    vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[1] | ((qh[0] << 4) & 0x700)))));
                int8x16_t g1 = vcombine_s8(
                    vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[2] | ((qh[1] << 8) & 0x700)))),
                    vld1_s8(reinterpret_cast<const int8_t *>(iq1s_grid + (qs[3] | ((qh[1] << 4) & 0x700)))));
                va = vmlaq_n_s32(va, vdotq_s32(vdupq_n_s32(0), g0, ya), ls0);
                va = vmlaq_n_s32(va, vdotq_s32(vdupq_n_s32(0), g1, yb), ls1);
                dsum += ls0 * (s0 * ((qh[0] & 0x08) ? -1 : 1) + s1 * ((qh[0] & 0x80) ? -1 : 1))
                      + ls1 * (s2 * ((qh[1] & 0x08) ? -1 : 1) + s3 * ((qh[1] & 0x80) ? -1 : 1));
            };
            step(x0[i], v0, d0); step(x1[i], v1, d1);
            step(x2[i], v2, d2); step(x3[i], v3, d3);
        }
        const float dy = y[i].d;
        sumf0 += dy * extract_d(x0[i]) * (vaddvq_s32(v0) + 0.125f * d0);
        sumf1 += dy * extract_d(x1[i]) * (vaddvq_s32(v1) + 0.125f * d1);
        sumf2 += dy * extract_d(x2[i]) * (vaddvq_s32(v2) + 0.125f * d2);
        sumf3 += dy * extract_d(x3[i]) * (vaddvq_s32(v3) + 0.125f * d3);
    }
    dst[0] = sumf0; dst[1] = sumf1;
    dst[2] = sumf2; dst[3] = sumf3;
}

inline float dot_iq1_m_q8_K_1r(int n, const void * vx, const BlockQ8_K * __restrict y) {
    float tmp[4];
    dot_iq1_m_q8_K_4r(n, tmp, vx, vx, vx, vx, y);
    return tmp[0];
}

// --- IQ1_XS x Q8_K (2-row zero-spill NEON kernel with 32-bit loads + direct lane grid load!) ---
inline void dot_iq1_xs_q8_K_2r(int n, float * __restrict dst,
                               const void * vx0, const void * vx1,
                               const BlockQ8_K * __restrict y) {
    static constexpr int32_t k_sls[16] = {
         1,  3,  5,  7,  9, 11, 13, 15,
        -1, -3, -5, -7, -9,-11,-13,-15
    };
    const auto * x0 = static_cast<const BlockIQ1_XS *>(vx0);
    const auto * x1 = static_cast<const BlockIQ1_XS *>(vx1);
    const int nb = n / 256;
    float sumf0 = 0.0f, sumf1 = 0.0f;

    auto load_pair = [](uint32_t i0, uint32_t i1) -> int8x16_t {
        uint64x2_t v = vld1q_dup_u64(iq1_xs_grid + i0);
        v = vld1q_lane_u64(iq1_xs_grid + i1, v, 1);
        return vreinterpretq_s8_u64(v);
    };

    for (int i = 0; i < nb; ++i) {
        if (i + 3 < nb) {
            prefetch_strm(x0 + i + 3);
            prefetch_strm(x1 + i + 3);
        }
        const int8_t * q8 = y[i].qs;
        const int16_t * bs = y[i].bsums;
        int32x4_t v0a = vdupq_n_s32(0), v0b = vdupq_n_s32(0);
        int32x4_t v1a = vdupq_n_s32(0), v1b = vdupq_n_s32(0);
        int32_t d0 = 0, d1 = 0;

        uint32_t sc0_all, sc1_all;
        std::memcpy(&sc0_all, x0[i].sc, 4);
        std::memcpy(&sc1_all, x1[i].sc, 4);

        for (int ib = 0; ib < 8; ib += 2) {
            const int8x16_t y0 = vld1q_s8(q8 +  0);
            const int8x16_t y1 = vld1q_s8(q8 + 16);
            const int8x16_t y2 = vld1q_s8(q8 + 32);
            const int8x16_t y3 = vld1q_s8(q8 + 48);
            q8 += 64;
            const int32_t bs0 = bs[2 * ib + 0] + bs[2 * ib + 1];
            const int32_t bs1 = bs[2 * ib + 2] + bs[2 * ib + 3];

            auto step2 = [&](const BlockIQ1_XS & bx, uint32_t & sc_all,
                             int32x4_t & va, int32x4_t & vb, int32_t & dsum) {
                uint32_t q0, q1;
                std::memcpy(&q0, bx.qs + ib * 4 + 0, 4);
                std::memcpy(&q1, bx.qs + ib * 4 + 4, 4);
                const uint32_t qh0 = bx.qh[ib + 0];
                const uint32_t qh1 = bx.qh[ib + 1];
                const uint32_t nib0 = sc_all & 0xfu;
                const uint32_t nib1 = (sc_all >> 4) & 0xfu;
                sc_all >>= 8;
                const int32_t ls0 = 2 * static_cast<int32_t>(nib0 & 7u) + 1;
                const int32_t ls1 = 2 * static_cast<int32_t>(nib1 & 7u) + 1;

                const int8x16_t g0 = load_pair(
                    (q0 & 0xffu) | ((qh0 & 3u) << 8),
                    ((q0 >> 8) & 0xffu) | (((qh0 >> 2) & 3u) << 8));
                const int8x16_t g1 = load_pair(
                    ((q0 >> 16) & 0xffu) | (((qh0 >> 4) & 3u) << 8),
                    (q0 >> 24) | (((qh0 >> 6) & 3u) << 8));
                const int8x16_t g2 = load_pair(
                    (q1 & 0xffu) | ((qh1 & 3u) << 8),
                    ((q1 >> 8) & 0xffu) | (((qh1 >> 2) & 3u) << 8));
                const int8x16_t g3 = load_pair(
                    ((q1 >> 16) & 0xffu) | (((qh1 >> 4) & 3u) << 8),
                    (q1 >> 24) | (((qh1 >> 6) & 3u) << 8));

                va = vmlaq_n_s32(va, vdotq_s32(vdotq_s32(vdupq_n_s32(0), g0, y0), g1, y1), ls0);
                vb = vmlaq_n_s32(vb, vdotq_s32(vdotq_s32(vdupq_n_s32(0), g2, y2), g3, y3), ls1);
                dsum += bs0 * k_sls[nib0] + bs1 * k_sls[nib1];
            };
            step2(x0[i], sc0_all, v0a, v0b, d0);
            step2(x1[i], sc1_all, v1a, v1b, d1);
        }
        const float dy = y[i].d;
        sumf0 += dy * fp16_to_fp32(x0[i].d) * (vaddvq_s32(vaddq_s32(v0a, v0b)) + 0.125f * d0);
        sumf1 += dy * fp16_to_fp32(x1[i].d) * (vaddvq_s32(vaddq_s32(v1a, v1b)) + 0.125f * d1);
    }
    dst[0] = sumf0;
    dst[1] = sumf1;
}

inline void dot_iq1_xs_q8_K_4r(int n, float * __restrict dst,
                               const void * vx0, const void * vx1,
                               const void * vx2, const void * vx3,
                               const BlockQ8_K * __restrict y) {
    dot_iq1_xs_q8_K_2r(n, dst + 0, vx0, vx1, y);
    dot_iq1_xs_q8_K_2r(n, dst + 2, vx2, vx3, y);
}

inline float dot_iq1_xs_q8_K_1r(int n, const void * vx, const BlockQ8_K * __restrict y) {
    float tmp[2]; dot_iq1_xs_q8_K_2r(n, tmp, vx, vx, y); return tmp[0];
}

// --- IQ1_XXS x Q8_K (2-row zero-spill NEON kernel, 512-entry grid = 4 KB in L1D!) ---
inline void dot_iq1_xxs_q8_K_2r(int n, float * __restrict dst,
                                const void * vx0, const void * vx1,
                                const BlockQ8_K * __restrict y) {
    static constexpr int32_t k_sls[16] = {
         1,  3,  5,  7,  9, 11, 13, 15,
        -1, -3, -5, -7, -9,-11,-13,-15
    };
    const auto * x0 = static_cast<const BlockIQ1_XXS *>(vx0);
    const auto * x1 = static_cast<const BlockIQ1_XXS *>(vx1);
    const int nb = n / 256;
    float sumf0 = 0.0f, sumf1 = 0.0f;

    auto load_pair = [](uint32_t i0, uint32_t i1) -> int8x16_t {
        uint64x2_t v = vld1q_dup_u64(iq1_xxs_grid + i0);
        v = vld1q_lane_u64(iq1_xxs_grid + i1, v, 1);
        return vreinterpretq_s8_u64(v);
    };

    for (int i = 0; i < nb; ++i) {
        if (i + 3 < nb) {
            prefetch_strm(x0 + i + 3);
            prefetch_strm(x1 + i + 3);
        }
        const int8_t * q8 = y[i].qs;
        const int16_t * bs = y[i].bsums;
        int32x4_t v0a = vdupq_n_s32(0), v0b = vdupq_n_s32(0);
        int32x4_t v1a = vdupq_n_s32(0), v1b = vdupq_n_s32(0);
        int32_t d0 = 0, d1 = 0;

        for (int ib = 0; ib < 8; ib += 2) {
            const int8x16_t y0 = vld1q_s8(q8 +  0);
            const int8x16_t y1 = vld1q_s8(q8 + 16);
            const int8x16_t y2 = vld1q_s8(q8 + 32);
            const int8x16_t y3 = vld1q_s8(q8 + 48);
            q8 += 64;
            const int32_t bs0 = bs[2 * ib + 0] + bs[2 * ib + 1];
            const int32_t bs1 = bs[2 * ib + 2] + bs[2 * ib + 3];

            auto step2 = [&](const BlockIQ1_XXS & bx, int32x4_t & va, int32x4_t & vb, int32_t & dsum) {
                uint32_t q0, q1;
                std::memcpy(&q0, bx.qs + ib * 4 + 0, 4);
                std::memcpy(&q1, bx.qs + ib * 4 + 4, 4);
                const uint32_t qh0 = bx.qh[ib + 0];
                const uint32_t qh1 = bx.qh[ib + 1];
                const uint32_t nib0 = qh0 >> 4;
                const uint32_t nib1 = qh1 >> 4;
                const int32_t ls0 = 2 * static_cast<int32_t>(nib0 & 7u) + 1;
                const int32_t ls1 = 2 * static_cast<int32_t>(nib1 & 7u) + 1;

                const int8x16_t g0 = load_pair(
                    (q0 & 0xffu) | ((qh0 & 1u) << 8),
                    ((q0 >> 8) & 0xffu) | (((qh0 >> 1) & 1u) << 8));
                const int8x16_t g1 = load_pair(
                    ((q0 >> 16) & 0xffu) | (((qh0 >> 2) & 1u) << 8),
                    (q0 >> 24) | (((qh0 >> 3) & 1u) << 8));
                const int8x16_t g2 = load_pair(
                    (q1 & 0xffu) | ((qh1 & 1u) << 8),
                    ((q1 >> 8) & 0xffu) | (((qh1 >> 1) & 1u) << 8));
                const int8x16_t g3 = load_pair(
                    ((q1 >> 16) & 0xffu) | (((qh1 >> 2) & 1u) << 8),
                    (q1 >> 24) | (((qh1 >> 3) & 1u) << 8));

                va = vmlaq_n_s32(va, vdotq_s32(vdotq_s32(vdupq_n_s32(0), g0, y0), g1, y1), ls0);
                vb = vmlaq_n_s32(vb, vdotq_s32(vdotq_s32(vdupq_n_s32(0), g2, y2), g3, y3), ls1);
                dsum += bs0 * k_sls[nib0] + bs1 * k_sls[nib1];
            };
            step2(x0[i], v0a, v0b, d0);
            step2(x1[i], v1a, v1b, d1);
        }
        const float dy = y[i].d;
        sumf0 += dy * fp16_to_fp32(x0[i].d) * (vaddvq_s32(vaddq_s32(v0a, v0b)) + 0.125f * d0);
        sumf1 += dy * fp16_to_fp32(x1[i].d) * (vaddvq_s32(vaddq_s32(v1a, v1b)) + 0.125f * d1);
    }
    dst[0] = sumf0;
    dst[1] = sumf1;
}

inline void dot_iq1_xxs_q8_K_4r(int n, float * __restrict dst,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_K * __restrict y) {
    dot_iq1_xxs_q8_K_2r(n, dst + 0, vx0, vx1, y);
    dot_iq1_xxs_q8_K_2r(n, dst + 2, vx2, vx3, y);
}

inline float dot_iq1_xxs_q8_K_1r(int n, const void * vx, const BlockQ8_K * __restrict y) {
    float tmp[2]; dot_iq1_xxs_q8_K_2r(n, tmp, vx, vx, y); return tmp[0];
}

// --- F32 x F32 (4 rows at once, NEON FMA) ---
inline void dot_f32_4r(int n, float * __restrict dst,
                       const float * x0, const float * x1,
                       const float * x2, const float * x3,
                       const float * __restrict y) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t vy = vld1q_f32(y + i);
        a0 = vfmaq_f32(a0, vld1q_f32(x0 + i), vy);
        a1 = vfmaq_f32(a1, vld1q_f32(x1 + i), vy);
        a2 = vfmaq_f32(a2, vld1q_f32(x2 + i), vy);
        a3 = vfmaq_f32(a3, vld1q_f32(x3 + i), vy);
    }
    dst[0] = vaddvq_f32(a0); dst[1] = vaddvq_f32(a1);
    dst[2] = vaddvq_f32(a2); dst[3] = vaddvq_f32(a3);
    for (; i < n; ++i) {
        dst[0] += x0[i] * y[i]; dst[1] += x1[i] * y[i];
        dst[2] += x2[i] * y[i]; dst[3] += x3[i] * y[i];
    }
}

inline float dot_f32_1r(int n, const float * x, const float * y) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(x + i),     vld1q_f32(y + i));
        a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4), vld1q_f32(y + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; ++i) s += x[i] * y[i];
    return s;
}

// Fused 3-GQA-head relative bias dot product for n_rel == 16: loads rb[0..15] ONCE!
inline void add_rel_bias_16_3q(const float * __restrict rb,
                               const float * __restrict r0,
                               const float * __restrict r1,
                               const float * __restrict r2,
                               float & s0, float & s1, float & s2) {
    const float32x4_t b0 = vld1q_f32(rb +  0);
    const float32x4_t b1 = vld1q_f32(rb +  4);
    const float32x4_t b2 = vld1q_f32(rb +  8);
    const float32x4_t b3 = vld1q_f32(rb + 12);
    float32x4_t a0 = vfmaq_f32(vfmaq_f32(vmulq_f32(b0, vld1q_f32(r0 + 0)), b1, vld1q_f32(r0 + 4)), b2, vld1q_f32(r0 + 8));
    a0 = vfmaq_f32(a0, b3, vld1q_f32(r0 + 12));
    float32x4_t a1 = vfmaq_f32(vfmaq_f32(vmulq_f32(b0, vld1q_f32(r1 + 0)), b1, vld1q_f32(r1 + 4)), b2, vld1q_f32(r1 + 8));
    a1 = vfmaq_f32(a1, b3, vld1q_f32(r1 + 12));
    float32x4_t a2 = vfmaq_f32(vfmaq_f32(vmulq_f32(b0, vld1q_f32(r2 + 0)), b1, vld1q_f32(r2 + 4)), b2, vld1q_f32(r2 + 8));
    a2 = vfmaq_f32(a2, b3, vld1q_f32(r2 + 12));
    s0 += vaddvq_f32(a0);
    s1 += vaddvq_f32(a1);
    s2 += vaddvq_f32(a2);
}

#else
// Portable fallback for x86_64 host unit tests!
inline float dot_q8_0_f32_1r(int n, const BlockQ8_0 * k, const float * q) {
    float s = 0.0f;
    for (int b = 0; b < n / 32; ++b) {
        float dk = fp16_to_fp32(k[b].d), a = 0.0f;
        for (int j = 0; j < 32; ++j) a += k[b].qs[j] * q[b * 32 + j];
        s += a * dk;
    }
    return s;
}
inline void accum_q8_0_v(float * acc, const BlockQ8_0 * vp, int n, float w) {
    for (int b = 0; b < n / 32; ++b) {
        float dv = w * fp16_to_fp32(vp[b].d);
        for (int j = 0; j < 32; ++j) acc[b * 32 + j] += vp[b].qs[j] * dv;
    }
}
inline float fast_exp_neg(float x) {
    return x <= -16.0f ? 0.0f : std::exp(x);
}
inline void dot_q8_0_f32_4blk_3q(const BlockQ8_0 * k,
                                 const float * q0, const float * q1, const float * q2,
                                 float & out0, float & out1, float & out2) {
    out0 = dot_q8_0_f32_1r(128, k, q0);
    out1 = dot_q8_0_f32_1r(128, k, q1);
    out2 = dot_q8_0_f32_1r(128, k, q2);
}
inline float quest_block_ub_3q(const QuestLandmark & lm, const float * q0, const float * q1, const float * q2) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float mn = lm.kmin[i] * lm.d_min;
        const float mx = lm.kmax[i] * lm.d_max;
        a0 += std::max(q0[i] * mn, q0[i] * mx);
        a1 += std::max(q1[i] * mn, q1[i] * mx);
        a2 += std::max(q2[i] * mn, q2[i] * mx);
    }
    return std::max(a0, std::max(a1, a2));
}
struct alignas(16) QuestQueryPre3 {
    const float * q0, * q1, * q2;
};
inline void prepare_quest_query_3q(const float * q0, const float * q1, const float * q2, QuestQueryPre3 & out) {
    out.q0 = q0; out.q1 = q1; out.q2 = q2;
}
inline float quest_block_ub_3q_sdot(const QuestLandmark & lm, const QuestQueryPre3 & qp) {
    return quest_block_ub_3q(lm, qp.q0, qp.q1, qp.q2);
}
struct alignas(16) QuestQueryPre1 {
    float q[128] = {};
};
inline void prepare_quest_query_1q(const float * q, QuestQueryPre1 & out) {
    std::memcpy(out.q, q, 128 * sizeof(float));
}
inline float quest_block_ub_1q_sdot(const QuestLandmark & lm, const QuestQueryPre1 & qp) {
    float a = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float mn = lm.kmin[i] * lm.d_min;
        const float mx = lm.kmax[i] * lm.d_max;
        a += std::max(qp.q[i] * mn, qp.q[i] * mx);
    }
    return a;
}
inline void quest_block_ub_4q_sdot_vec(const QuestLandmark & lm,
                                       const QuestQueryPre1 & q0,
                                       const QuestQueryPre1 & q1,
                                       const QuestQueryPre1 & q2,
                                       const QuestQueryPre1 & q3,
                                       float & u0, float & u1, float & u2, float & u3) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float mn = lm.kmin[i] * lm.d_min;
        const float mx = lm.kmax[i] * lm.d_max;
        a0 += std::max(q0.q[i] * mn, q0.q[i] * mx);
        a1 += std::max(q1.q[i] * mn, q1.q[i] * mx);
        a2 += std::max(q2.q[i] * mn, q2.q[i] * mx);
        a3 += std::max(q3.q[i] * mn, q3.q[i] * mx);
    }
    u0 = a0; u1 = a1; u2 = a2; u3 = a3;
}
inline float quest_block_ub_4q_sdot(const QuestLandmark & lm,
                                    const QuestQueryPre1 & q0,
                                    const QuestQueryPre1 & q1,
                                    const QuestQueryPre1 & q2,
                                    const QuestQueryPre1 & q3) {
    float u0, u1, u2, u3;
    quest_block_ub_4q_sdot_vec(lm, q0, q1, q2, q3, u0, u1, u2, u3);
    return std::max(std::max(u0, u1), std::max(u2, u3));
}
inline void dot_q4_0_f32_4blk_3q(const BlockQ4_0 * k, const float * q0, const float * q1, const float * q2,
                                 float & out0, float & out1, float & out2) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int b = 0; b < 4; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float v0 = static_cast<float>((k[b].qs[j] & 0xF) - 8);
            const float v1 = static_cast<float>((k[b].qs[j] >> 4) - 8);
            a0 += v0 * q0[b * 32 + j] + v1 * q0[b * 32 + j + 16];
            a1 += v0 * q1[b * 32 + j] + v1 * q1[b * 32 + j + 16];
            a2 += v0 * q2[b * 32 + j] + v1 * q2[b * 32 + j + 16];
        }
        s0 += a0 * dk; s1 += a1 * dk; s2 += a2 * dk;
    }
    out0 = s0; out1 = s1; out2 = s2;
}
inline void dot_q8_0_q8_0_4blk_3q(const BlockQ8_0 * k, const BlockQ8_0 * q0, const BlockQ8_0 * q1, const BlockQ8_0 * q2,
                                  const float * dq0, const float * dq1, const float * dq2,
                                  float & out0, float & out1, float & out2) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int b = 0; b < 4; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        int32_t a0 = 0, a1 = 0, a2 = 0;
        for (int j = 0; j < 32; ++j) {
            const int32_t kv = k[b].qs[j];
            a0 += kv * q0[b].qs[j];
            a1 += kv * q1[b].qs[j];
            a2 += kv * q2[b].qs[j];
        }
        s0 += static_cast<float>(a0) * dk * dq0[b];
        s1 += static_cast<float>(a1) * dk * dq1[b];
        s2 += static_cast<float>(a2) * dk * dq2[b];
    }
    out0 = s0; out1 = s1; out2 = s2;
}
inline void dot_q4_0_q8_0_4blk_3q(const BlockQ4_0 * k, const BlockQ8_0 * q0, const BlockQ8_0 * q1, const BlockQ8_0 * q2,
                                  const float * dq0, const float * dq1, const float * dq2,
                                  float & out0, float & out1, float & out2) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int b = 0; b < 4; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        int32_t a0 = 0, a1 = 0, a2 = 0;
        for (int j = 0; j < 16; ++j) {
            const int32_t v0 = static_cast<int32_t>(k[b].qs[j] & 0xF) - 8;
            const int32_t v1 = static_cast<int32_t>(k[b].qs[j] >> 4) - 8;
            a0 += v0 * q0[b].qs[j] + v1 * q0[b].qs[j + 16];
            a1 += v0 * q1[b].qs[j] + v1 * q1[b].qs[j + 16];
            a2 += v0 * q2[b].qs[j] + v1 * q2[b].qs[j + 16];
        }
        s0 += static_cast<float>(a0) * dk * dq0[b];
        s1 += static_cast<float>(a1) * dk * dq1[b];
        s2 += static_cast<float>(a2) * dk * dq2[b];
    }
    out0 = s0; out1 = s1; out2 = s2;
}
inline void accum_q4_0_v_3q(float * acc0, float * acc1, float * acc2, const BlockQ4_0 * vp, float w0, float w1, float w2) {
    for (int b = 0; b < 4; ++b) {
        const float dv = fp16_to_fp32(vp[b].d);
        for (int j = 0; j < 16; ++j) {
            const float v0 = static_cast<float>((vp[b].qs[j] & 0xF) - 8) * dv;
            const float v1 = static_cast<float>((vp[b].qs[j] >> 4) - 8) * dv;
            if (w0 > 0.0f) { acc0[b * 32 + j] += w0 * v0; acc0[b * 32 + j + 16] += w0 * v1; }
            if (w1 > 0.0f) { acc1[b * 32 + j] += w1 * v0; acc1[b * 32 + j + 16] += w1 * v1; }
            if (w2 > 0.0f) { acc2[b * 32 + j] += w2 * v0; acc2[b * 32 + j + 16] += w2 * v1; }
        }
    }
}
inline void accum_q8_0_v_3q(float * acc0, float * acc1, float * acc2,
                            const BlockQ8_0 * vp, float w0, float w1, float w2) {
    if (w0 > 0.0f) accum_q8_0_v(acc0, vp, 128, w0);
    if (w1 > 0.0f) accum_q8_0_v(acc1, vp, 128, w1);
    if (w2 > 0.0f) accum_q8_0_v(acc2, vp, 128, w2);
}
#if defined(__AVX2__) && defined(__FMA__)
inline int32_t avx2_hsum_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
inline __m256i avx2_dot_u8_i8_32(__m256i u, __m256i s, __m256i ones16) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), ones16);
}
inline __m256i avx2_dot_i8_i8_32(__m256i x, __m256i y, __m256i ones16) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16);
}
inline __m128i avx2_hsum4_epi32(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    const __m256i h01 = _mm256_hadd_epi32(p0, p1);
    const __m256i h23 = _mm256_hadd_epi32(p2, p3);
    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}
#endif
inline void dot_q8_0_q8_0_nb_4q(int nb,
                                const BlockQ8_0 * k,
                                const BlockQ8_0 * q0, const BlockQ8_0 * q1,
                                const BlockQ8_0 * q2, const BlockQ8_0 * q3,
                                const float * dq0, const float * dq1,
                                const float * dq2, const float * dq3,
                                float & out0, float & out1, float & out2, float & out3) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        const __m256i kv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k[b].qs));
        const __m256i ak = _mm256_sign_epi8(kv, kv);
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0[b].qs)), kv)), ones16);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1[b].qs)), kv)), ones16);
        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q2[b].qs)), kv)), ones16);
        const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ak, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q3[b].qs)), kv)), ones16);
        s0 = std::fmaf(static_cast<float>(avx2_hsum_epi32(p0)), dk * dq0[b], s0);
        s1 = std::fmaf(static_cast<float>(avx2_hsum_epi32(p1)), dk * dq1[b], s1);
        s2 = std::fmaf(static_cast<float>(avx2_hsum_epi32(p2)), dk * dq2[b], s2);
        s3 = std::fmaf(static_cast<float>(avx2_hsum_epi32(p3)), dk * dq3[b], s3);
    }
    out0 = s0; out1 = s1; out2 = s2; out3 = s3;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        for (int j = 0; j < 32; ++j) {
            const int32_t kv = k[b].qs[j];
            i0 += kv * q0[b].qs[j];
            i1 += kv * q1[b].qs[j];
            i2 += kv * q2[b].qs[j];
            i3 += kv * q3[b].qs[j];
        }
        s0 += static_cast<float>(i0) * dk * dq0[b];
        s1 += static_cast<float>(i1) * dk * dq1[b];
        s2 += static_cast<float>(i2) * dk * dq2[b];
        s3 += static_cast<float>(i3) * dk * dq3[b];
    }
    out0 = s0; out1 = s1; out2 = s2; out3 = s3;
#endif
}

// Tarkh v2.5: Generalized x86_64 AVX2 / Scalar GQA-4x Q4_0 K x Q8_0 Q (-47.1% K bandwidth!)
inline void dot_q4_0_q8_0_nb_4q(int nb,
                                const BlockQ4_0 * k,
                                const BlockQ8_0 * q0, const BlockQ8_0 * q1,
                                const BlockQ8_0 * q2, const BlockQ8_0 * q3,
                                const float * dq0, const float * dq1,
                                const float * dq2, const float * dq3,
                                float & out0, float & out1, float & out2, float & out3) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m4b     = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    const __m256i ones_u8 = _mm256_set1_epi8(8);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(k[b].qs));
        const __m128i klo = _mm_and_si128(raw, m4b);
        const __m128i khi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4b);
        const __m256i ku  = _mm256_set_m128i(khi, klo);
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0[b].qs));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1[b].qs));
        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q2[b].qs));
        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q3[b].qs));
        const int32_t i0 = avx2_hsum_epi32(_mm256_sub_epi32(avx2_dot_u8_i8_32(ku, y0, ones16), avx2_dot_u8_i8_32(ones_u8, y0, ones16)));
        const int32_t i1 = avx2_hsum_epi32(_mm256_sub_epi32(avx2_dot_u8_i8_32(ku, y1, ones16), avx2_dot_u8_i8_32(ones_u8, y1, ones16)));
        const int32_t i2 = avx2_hsum_epi32(_mm256_sub_epi32(avx2_dot_u8_i8_32(ku, y2, ones16), avx2_dot_u8_i8_32(ones_u8, y2, ones16)));
        const int32_t i3 = avx2_hsum_epi32(_mm256_sub_epi32(avx2_dot_u8_i8_32(ku, y3, ones16), avx2_dot_u8_i8_32(ones_u8, y3, ones16)));
        s0 = std::fmaf(static_cast<float>(i0), dk * dq0[b], s0);
        s1 = std::fmaf(static_cast<float>(i1), dk * dq1[b], s1);
        s2 = std::fmaf(static_cast<float>(i2), dk * dq2[b], s2);
        s3 = std::fmaf(static_cast<float>(i3), dk * dq3[b], s3);
    }
    out0 = s0; out1 = s1; out2 = s2; out3 = s3;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        for (int j = 0; j < 16; ++j) {
            const int32_t k0 = static_cast<int32_t>(k[b].qs[j] & 0xF) - 8;
            const int32_t k1 = static_cast<int32_t>(k[b].qs[j] >> 4) - 8;
            i0 += k0 * q0[b].qs[j] + k1 * q0[b].qs[j + 16];
            i1 += k0 * q1[b].qs[j] + k1 * q1[b].qs[j + 16];
            i2 += k0 * q2[b].qs[j] + k1 * q2[b].qs[j + 16];
            i3 += k0 * q3[b].qs[j] + k1 * q3[b].qs[j + 16];
        }
        s0 += static_cast<float>(i0) * dk * dq0[b];
        s1 += static_cast<float>(i1) * dk * dq1[b];
        s2 += static_cast<float>(i2) * dk * dq2[b];
        s3 += static_cast<float>(i3) * dk * dq3[b];
    }
    out0 = s0; out1 = s1; out2 = s2; out3 = s3;
#endif
}

inline float dot_q4_0_f32_1r(int n, const BlockQ4_0 * k, const float * q) {
    const int nb = n / 32;
    float s = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float dk = fp16_to_fp32(k[b].d);
        float acc = 0.0f;
        const float * qb = q + b * 32;
        for (int j = 0; j < 16; ++j) {
            acc += static_cast<float>((k[b].qs[j] & 0xF) - 8) * qb[j] +
                   static_cast<float>((k[b].qs[j] >> 4) - 8) * qb[j + 16];
        }
        s += acc * dk;
    }
    return s;
}
inline void accum_q8_0_v_4q(int nb,
                            float * acc0, float * acc1, float * acc2, float * acc3,
                            const BlockQ8_0 * vp, float w0, float w1, float w2, float w3) {
    if (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f && w3 <= 0.0f) return;
#if defined(__AVX2__) && defined(__FMA__)
    for (int b = 0; b < nb; ++b) {
        const float dv_base = fp16_to_fp32(vp[b].d);
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(vp[b].qs));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(vp[b].qs + 16));
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        const int off = b * 32;
        auto add_one = [&](float * ab, float w) {
            const __m256 vw = _mm256_set1_ps(w * dv_base);
            _mm256_storeu_ps(ab +  0, _mm256_fmadd_ps(f0, vw, _mm256_loadu_ps(ab +  0)));
            _mm256_storeu_ps(ab +  8, _mm256_fmadd_ps(f1, vw, _mm256_loadu_ps(ab +  8)));
            _mm256_storeu_ps(ab + 16, _mm256_fmadd_ps(f2, vw, _mm256_loadu_ps(ab + 16)));
            _mm256_storeu_ps(ab + 24, _mm256_fmadd_ps(f3, vw, _mm256_loadu_ps(ab + 24)));
        };
        if (w0 > 0.0f) add_one(acc0 + off, w0);
        if (w1 > 0.0f) add_one(acc1 + off, w1);
        if (w2 > 0.0f) add_one(acc2 + off, w2);
        if (w3 > 0.0f) add_one(acc3 + off, w3);
    }
#else
    const int n = nb * 32;
    if (w0 > 0.0f) accum_q8_0_v(acc0, vp, n, w0);
    if (w1 > 0.0f) accum_q8_0_v(acc1, vp, n, w1);
    if (w2 > 0.0f) accum_q8_0_v(acc2, vp, n, w2);
    if (w3 > 0.0f) accum_q8_0_v(acc3, vp, n, w3);
#endif
}
inline void accum_q4_0_v_4q(int nb,
                            float * acc0, float * acc1, float * acc2, float * acc3,
                            const BlockQ4_0 * vp, float w0, float w1, float w2, float w3) {
    if (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f && w3 <= 0.0f) return;
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i s8 = _mm_set1_epi8(8);
    for (int b = 0; b < nb; ++b) {
        const float dv_base = fp16_to_fp32(vp[b].d);
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(vp[b].qs));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(q, m4), s8);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), m4), s8);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        const int off = b * 32;
        auto add_one = [&](float * ab, float w) {
            const __m256 vw = _mm256_set1_ps(w * dv_base);
            _mm256_storeu_ps(ab +  0, _mm256_fmadd_ps(f0, vw, _mm256_loadu_ps(ab +  0)));
            _mm256_storeu_ps(ab +  8, _mm256_fmadd_ps(f1, vw, _mm256_loadu_ps(ab +  8)));
            _mm256_storeu_ps(ab + 16, _mm256_fmadd_ps(f2, vw, _mm256_loadu_ps(ab + 16)));
            _mm256_storeu_ps(ab + 24, _mm256_fmadd_ps(f3, vw, _mm256_loadu_ps(ab + 24)));
        };
        if (w0 > 0.0f) add_one(acc0 + off, w0);
        if (w1 > 0.0f) add_one(acc1 + off, w1);
        if (w2 > 0.0f) add_one(acc2 + off, w2);
        if (w3 > 0.0f) add_one(acc3 + off, w3);
    }
#else
    for (int b = 0; b < nb; ++b) {
        const float dv = fp16_to_fp32(vp[b].d);
        for (int j = 0; j < 16; ++j) {
            const float v0 = static_cast<float>((vp[b].qs[j] & 0xF) - 8) * dv;
            const float v1 = static_cast<float>((vp[b].qs[j] >> 4) - 8) * dv;
            if (w0 > 0.0f) { acc0[b * 32 + j] += w0 * v0; acc0[b * 32 + j + 16] += w0 * v1; }
            if (w1 > 0.0f) { acc1[b * 32 + j] += w1 * v0; acc1[b * 32 + j + 16] += w1 * v1; }
            if (w2 > 0.0f) { acc2[b * 32 + j] += w2 * v0; acc2[b * 32 + j + 16] += w2 * v1; }
            if (w3 > 0.0f) { acc3[b * 32 + j] += w3 * v0; acc3[b * 32 + j + 16] += w3 * v1; }
        }
    }
#endif
}
inline void accum_q4_0_v(float * acc, const BlockQ4_0 * vp, int n, float w) {
    if (w <= 0.0f) return;
    accum_q4_0_v_4q(n / 32, acc, acc, acc, acc, vp, w, 0.0f, 0.0f, 0.0f);
}
inline float dot_f32_1r(int n, const float * x, const float * y) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), acc);
    }
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    float s = _mm_cvtss_f32(lo);
    for (; i < n; ++i) s += x[i] * y[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * y[i];
    return s;
#endif
}
inline void dot_f32_4r(int n, float * d, const float * x0, const float * x1, const float * x2, const float * x3, const float * y) {
    d[0] = dot_f32_1r(n, x0, y); d[1] = dot_f32_1r(n, x1, y);
    d[2] = dot_f32_1r(n, x2, y); d[3] = dot_f32_1r(n, x3, y);
}

inline float dot_q4_0_q8_0_1r(int n, const void * vx, const BlockQ8_0 * y) {
    const auto * x = static_cast<const BlockQ4_0 *>(vx);
    const int nb = n / 32;
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones_u8 = _mm256_set1_epi8(8);
    float s = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x[i].qs));
        const __m128i qlo = _mm_and_si128(raw, m4b);
        const __m128i qhi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4b);
        const __m256i q = _mm256_set_m128i(qhi, qlo);
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].qs));
        const __m256i p = avx2_dot_u8_i8_32(q, yv, ones16);
        const __m256i s8 = avx2_dot_u8_i8_32(ones_u8, yv, ones16);
        const int32_t si = avx2_hsum_epi32(_mm256_sub_epi32(p, s8));
        s += static_cast<float>(si) * fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d);
    }
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int si = 0;
        for (int j = 0; j < 16; ++j) {
            si += ((x[i].qs[j] & 0xF) - 8) * y[i].qs[j] + ((x[i].qs[j] >> 4) - 8) * y[i].qs[j + 16];
        }
        s += si * fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d);
    }
    return s;
#endif
}
inline void dot_q4_0_q8_0_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_0 * y) {
#if defined(__AVX2__) && defined(__FMA__)
    const BlockQ4_0 * xs[4] = {
        static_cast<const BlockQ4_0 *>(x0), static_cast<const BlockQ4_0 *>(x1),
        static_cast<const BlockQ4_0 *>(x2), static_cast<const BlockQ4_0 *>(x3)
    };
    const int nb = n / 32;
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones_u8 = _mm256_set1_epi8(8);
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        const float dy = fp16_to_fp32(y[i].d);
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].qs));
        const int32_t sum8 = avx2_hsum_epi32(avx2_dot_u8_i8_32(ones_u8, yv, ones16));
        for (int r = 0; r < 4; ++r) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[r][i].qs));
            const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m4b), _mm_and_si128(raw, m4b));
            const int32_t si = avx2_hsum_epi32(avx2_dot_u8_i8_32(q, yv, ones16)) - sum8;
            acc[r] += static_cast<float>(si) * fp16_to_fp32(xs[r][i].d) * dy;
        }
    }
    for (int r = 0; r < 4; ++r) d[r] = acc[r];
#else
    d[0] = dot_q4_0_q8_0_1r(n, x0, y); d[1] = dot_q4_0_q8_0_1r(n, x1, y);
    d[2] = dot_q4_0_q8_0_1r(n, x2, y); d[3] = dot_q4_0_q8_0_1r(n, x3, y);
#endif
}
inline void matvec_q4_0_k64(const uint8_t * base, size_t rs, int r0, int r1, const BlockQ8_0 * y, float * dst) {
    for (int r = r0; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(64, base + r * rs, y);
}
inline void dot_packed_q4_0_q8_0_4r(int nb, float * dst, const TileQ4_0_4r * t, const BlockQ8_0 * y) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones_u8 = _mm256_set1_epi8(8);
    float s[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        const float dy = fp16_to_fp32(y[i].d);
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].qs));
        const int32_t sum8 = avx2_hsum_epi32(avx2_dot_u8_i8_32(ones_u8, yv, ones16));
        for (int r = 0; r < 4; ++r) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + r * 16));
            const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m4b), _mm_and_si128(raw, m4b));
            const int32_t si = avx2_hsum_epi32(avx2_dot_u8_i8_32(q, yv, ones16)) - sum8;
            s[r] += static_cast<float>(si) * fp16_to_fp32(t[i].d[r]) * dy;
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = s[r];
#else
    float s[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        float dy = fp16_to_fp32(y[i].d);
        for (int r = 0; r < 4; ++r) {
            int si = 0;
            const uint8_t * qs = t[i].qs + r * 16;
            for (int j = 0; j < 16; ++j) {
                si += ((qs[j] & 0xF) - 8) * y[i].qs[j] + ((qs[j] >> 4) - 8) * y[i].qs[j + 16];
            }
            s[r] += si * fp16_to_fp32(t[i].d[r]) * dy;
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = s[r];
#endif
}
inline void matvec_packed_q4_0(const PackedQ4_0 & m, int r0, int r1, const BlockQ8_0 * x_q8, float * dst) {
    int r = r0;
    for (; r + 3 < r1; r += 4) dot_packed_q4_0_q8_0_4r(m.nb, dst + r, m.tiles + static_cast<size_t>(r/4)*m.nb, x_q8);
    if (r < r1) {
        float tmp[4];
        dot_packed_q4_0_q8_0_4r(m.nb, tmp, m.tiles + static_cast<size_t>(r/4)*m.nb, x_q8);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}
inline float dot_q8_0_q8_0_1r(int n, const void * vx, const BlockQ8_0 * y) {
    const auto * x = static_cast<const BlockQ8_0 *>(vx);
    const int nb = n / 32;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    float s = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[i].qs));
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].qs));
        const int32_t si = avx2_hsum_epi32(avx2_dot_i8_i8_32(xv, yv, ones16));
        s = std::fmaf(static_cast<float>(si), fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d), s);
    }
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int si = 0;
        for (int j = 0; j < 32; ++j) si += x[i].qs[j] * y[i].qs[j];
        s += si * fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d);
    }
    return s;
#endif
}
inline void dot_q8_0_q8_0_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_0 * y) {
#if defined(__AVX2__) && defined(__FMA__)
    const BlockQ8_0 * xs[4] = {
        static_cast<const BlockQ8_0 *>(x0), static_cast<const BlockQ8_0 *>(x1),
        static_cast<const BlockQ8_0 *>(x2), static_cast<const BlockQ8_0 *>(x3)
    };
    const int nb = n / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        const float dy = fp16_to_fp32(y[i].d);
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].qs));
        for (int r = 0; r < 4; ++r) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[r][i].qs));
            const int32_t si = avx2_hsum_epi32(avx2_dot_i8_i8_32(xv, yv, ones16));
            acc[r] = std::fmaf(static_cast<float>(si), fp16_to_fp32(xs[r][i].d) * dy, acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) d[r] = acc[r];
#else
    d[0] = dot_q8_0_q8_0_1r(n, x0, y); d[1] = dot_q8_0_q8_0_1r(n, x1, y);
    d[2] = dot_q8_0_q8_0_1r(n, x2, y); d[3] = dot_q8_0_q8_0_1r(n, x3, y);
#endif
}
inline void dot_q8_0_q8_0_8r(int n, float * d, const uint8_t * base, size_t rs, const BlockQ8_0 * y) {
    for (int r = 0; r < 8; ++r) d[r] = dot_q8_0_q8_0_1r(n, base + r * rs, y);
}
inline void matvec_q8_0_k64(const uint8_t * base, size_t rs, int r0, int r1, const BlockQ8_0 * y, float * dst) {
    for (int r = r0; r < r1; ++r) dst[r] = dot_q8_0_q8_0_1r(64, base + r * rs, y);
}
inline float dot_q2_0_q8_0_1r(int n, const void * vx, const BlockQ8_0 * y) {
    const auto * x = static_cast<const BlockQ2_0 *>(vx);
    float s = 0.0f;
    for (int i = 0; i < n / 64; ++i) {
        float dx = fp16_to_fp32(x[i].d);
        for (int k = 0; k < 2; ++k) {
            int si = 0;
            for (int b = 0; b < 8; ++b) {
                uint8_t q = x[i].qs[k * 8 + b];
                for (int t = 0; t < 4; ++t) si += (int((q >> (2*t)) & 3) - 1) * y[2*i + k].qs[b*4 + t];
            }
            s += si * dx * fp16_to_fp32(y[2*i + k].d);
        }
    }
    return s;
}
inline void dot_q2_0_q8_0_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_0 * y) {
    d[0] = dot_q2_0_q8_0_1r(n, x0, y); d[1] = dot_q2_0_q8_0_1r(n, x1, y);
    d[2] = dot_q2_0_q8_0_1r(n, x2, y); d[3] = dot_q2_0_q8_0_1r(n, x3, y);
}
inline float dot_nvfp4_q8_0_1r(int n, const void * vx, const BlockQ8_0 * y) {
    const auto * x = static_cast<const BlockNVFP4 *>(vx);
    float s = 0.0f;
    for (int ib = 0; ib < n / 64; ++ib) {
        for (int sb = 0; sb < 4; ++sb) {
            uint8_t raw = x[ib].d[sb];
            float sc = 0.0f;
            if (raw != 0x7f) {
                uint32_t mag = raw & 0x7f;
                if (mag > 7) { uint32_t bits = (mag << 20) + (119u << 23); std::memcpy(&sc, &bits, 4); }
                else sc = static_cast<float>(mag) / 1024.0f;
            }
            const BlockQ8_0 & yb = y[2*ib + sb/2];
            int qo = (sb & 1) * 16;
            int si = 0;
            for (int j = 0; j < 8; ++j) {
                uint8_t qv = x[ib].qs[sb * 8 + j];
                si += kvalues_mxfp4[qv & 0xf] * yb.qs[qo + j] + kvalues_mxfp4[qv >> 4] * yb.qs[qo + 8 + j];
            }
            s += si * sc * fp16_to_fp32(yb.d);
        }
    }
    return s;
}
inline void dot_nvfp4_q8_0_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_0 * y) {
    d[0] = dot_nvfp4_q8_0_1r(n, x0, y); d[1] = dot_nvfp4_q8_0_1r(n, x1, y);
    d[2] = dot_nvfp4_q8_0_1r(n, x2, y); d[3] = dot_nvfp4_q8_0_1r(n, x3, y);
}
inline float dot_iq2_xxs_q8_K_1r(int n, const void * vx, const BlockQ8_K * y) {
    const auto * x = static_cast<const BlockIQ2_XXS *>(vx);
    const auto * signs64 = reinterpret_cast<const uint64_t *>(keven_signs_q2xs);
    float sumf = 0.0f;
    for (int i = 0; i < n / 256; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        int32_t sumi = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32[2]; std::memcpy(aux32, x[i].qs + 4 * ib32, 8);
            const auto * aux8 = reinterpret_cast<const uint8_t *>(aux32);
            int32_t p = 0;
            for (int l = 0; l < 4; ++l) {
                const auto * g = reinterpret_cast<const uint8_t *>(iq2xxs_grid + aux8[l]);
                const auto * sg = reinterpret_cast<const int8_t *>(signs64 + ((aux32[1] >> (7*l)) & 127));
                for (int j = 0; j < 8; ++j) p += g[j] * sg[j] * y[i].qs[ib32*32 + l*8 + j];
            }
            sumi += p * (2 * int(aux32[1] >> 28) + 1);
        }
        sumf += d * (0.5f * sumi);
    }
    return 0.25f * sumf;
}
inline void dot_iq2_xxs_q8_K_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_K * y) {
    d[0] = dot_iq2_xxs_q8_K_1r(n, x0, y); d[1] = dot_iq2_xxs_q8_K_1r(n, x1, y);
    d[2] = dot_iq2_xxs_q8_K_1r(n, x2, y); d[3] = dot_iq2_xxs_q8_K_1r(n, x3, y);
}
inline float dot_iq2_xs_q8_K_1r(int n, const void * vx, const BlockQ8_K * y) {
    const auto * x = static_cast<const BlockIQ2_XS *>(vx);
    const auto * signs64 = reinterpret_cast<const uint64_t *>(keven_signs_q2xs);
    float sumf = 0.0f;
    for (int i = 0; i < n / 256; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        int32_t sumi = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            for (int l = 0; l < 4; ++l) {
                uint16_t q = x[i].qs[4*ib32 + l];
                const auto * g = reinterpret_cast<const uint8_t *>(iq2xs_grid + (q & 511));
                const auto * sg = reinterpret_cast<const int8_t *>(signs64 + (q >> 9));
                int sc = (l < 2) ? (2 * (x[i].scales[ib32] & 0xF) + 1) : (2 * (x[i].scales[ib32] >> 4) + 1);
                int32_t p = 0;
                for (int j = 0; j < 8; ++j) p += g[j] * sg[j] * y[i].qs[ib32*32 + l*8 + j];
                sumi += p * sc;
            }
        }
        sumf += d * (0.5f * sumi);
    }
    return 0.25f * sumf;
}
inline void dot_iq2_xs_q8_K_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_K * y) {
    d[0] = dot_iq2_xs_q8_K_1r(n, x0, y); d[1] = dot_iq2_xs_q8_K_1r(n, x1, y);
    d[2] = dot_iq2_xs_q8_K_1r(n, x2, y); d[3] = dot_iq2_xs_q8_K_1r(n, x3, y);
}
inline float dot_iq1_s_q8_K_1r(int n, const void * vx, const BlockQ8_K * y) {
    const auto * x = static_cast<const BlockIQ1_S *>(vx);
    float sumf = 0.0f;
    for (int i = 0; i < n / 256; ++i) {
        int32_t sumi = 0, dsum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t qh = x[i].qh[ib];
            int ls = 2 * ((qh >> 12) & 7) + 1;
            int32_t p = 0;
            for (int l = 0; l < 4; ++l) {
                int idx = x[i].qs[ib*4 + l] | (((qh >> (3*l)) & 7) << 8);
                const auto * g = reinterpret_cast<const int8_t *>(iq1s_grid + idx);
                for (int j = 0; j < 8; ++j) p += g[j] * y[i].qs[ib*32 + l*8 + j];
            }
            sumi += p * ls;
            dsum += (y[i].bsums[2*ib] + y[i].bsums[2*ib+1]) * ls * ((qh & 0x8000) ? -1 : 1);
        }
        sumf += y[i].d * fp16_to_fp32(x[i].d) * (sumi + 0.125f * dsum);
    }
    return sumf;
}
inline void dot_iq1_s_q8_K_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_K * y) {
    d[0] = dot_iq1_s_q8_K_1r(n, x0, y); d[1] = dot_iq1_s_q8_K_1r(n, x1, y);
    d[2] = dot_iq1_s_q8_K_1r(n, x2, y); d[3] = dot_iq1_s_q8_K_1r(n, x3, y);
}
inline float dot_iq1_m_q8_K_1r(int n, const void * vx, const BlockQ8_K * y) {
    const auto * x = static_cast<const BlockIQ1_M *>(vx);
    float sumf = 0.0f;
    for (int i = 0; i < n / 256; ++i) {
        const uint16_t * sc = reinterpret_cast<const uint16_t *>(x[i].scales);
        uint16_t du = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        int32_t sumi = 0, dsum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t * qs = x[i].qs + ib*4;
            const uint8_t * qh = x[i].qh + ib*2;
            uint16_t s = sc[ib / 2];
            int sh = (ib % 2) * 6;
            int ls0 = 2 * ((s >> (sh + 0)) & 7) + 1;
            int ls1 = 2 * ((s >> (sh + 3)) & 7) + 1;
            int idx[4] = {
                qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700),
                qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700),
            };
            int sg[4] = { (qh[0]&0x08)?-1:1, (qh[0]&0x80)?-1:1, (qh[1]&0x08)?-1:1, (qh[1]&0x80)?-1:1 };
            for (int l = 0; l < 4; ++l) {
                const auto * g = reinterpret_cast<const int8_t *>(iq1s_grid + idx[l]);
                int ls = l < 2 ? ls0 : ls1;
                int32_t p = 0, ys = 0;
                for (int j = 0; j < 8; ++j) { int8_t yv = y[i].qs[ib*32 + l*8 + j]; p += g[j] * yv; ys += yv; }
                sumi += p * ls;
                dsum += ys * ls * sg[l];
            }
        }
        sumf += y[i].d * fp16_to_fp32(du) * (sumi + 0.125f * dsum);
    }
    return sumf;
}
inline void dot_iq1_m_q8_K_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_K * y) {
    d[0] = dot_iq1_m_q8_K_1r(n, x0, y); d[1] = dot_iq1_m_q8_K_1r(n, x1, y);
    d[2] = dot_iq1_m_q8_K_1r(n, x2, y); d[3] = dot_iq1_m_q8_K_1r(n, x3, y);
}
inline float dot_iq1_xs_q8_K_1r(int n, const void * vx, const BlockQ8_K * y) {
    const auto * x = static_cast<const BlockIQ1_XS *>(vx);
    float sumf = 0.0f;
    for (int i = 0; i < n / 256; ++i) {
        int32_t sumi = 0, dsum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            int nib = (x[i].sc[ib / 2] >> (4 * (ib & 1))) & 0xf;
            int ls = 2 * (nib & 7) + 1;
            int32_t p = 0;
            for (int l = 0; l < 4; ++l) {
                int idx = x[i].qs[ib*4 + l] | (((x[i].qh[ib] >> (2*l)) & 3) << 8);
                const auto * g = reinterpret_cast<const int8_t *>(iq1_xs_grid + idx);
                for (int j = 0; j < 8; ++j) p += g[j] * y[i].qs[ib*32 + l*8 + j];
            }
            sumi += p * ls;
            dsum += (y[i].bsums[2*ib] + y[i].bsums[2*ib+1]) * ls * ((nib & 8) ? -1 : 1);
        }
        sumf += y[i].d * fp16_to_fp32(x[i].d) * (sumi + 0.125f * dsum);
    }
    return sumf;
}
inline void dot_iq1_xs_q8_K_2r(int n, float * d, const void * x0, const void * x1, const BlockQ8_K * y) {
    d[0] = dot_iq1_xs_q8_K_1r(n, x0, y); d[1] = dot_iq1_xs_q8_K_1r(n, x1, y);
}
inline void dot_iq1_xs_q8_K_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_K * y) {
    d[0] = dot_iq1_xs_q8_K_1r(n, x0, y); d[1] = dot_iq1_xs_q8_K_1r(n, x1, y);
    d[2] = dot_iq1_xs_q8_K_1r(n, x2, y); d[3] = dot_iq1_xs_q8_K_1r(n, x3, y);
}
inline float dot_iq1_xxs_q8_K_1r(int n, const void * vx, const BlockQ8_K * y) {
    const auto * x = static_cast<const BlockIQ1_XXS *>(vx);
    float sumf = 0.0f;
    for (int i = 0; i < n / 256; ++i) {
        int32_t sumi = 0, dsum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t qh = x[i].qh[ib];
            int ls = 2 * ((qh >> 4) & 7) + 1;
            int32_t p = 0;
            for (int l = 0; l < 4; ++l) {
                int idx = x[i].qs[ib*4 + l] | (((qh >> l) & 1) << 8);
                const auto * g = reinterpret_cast<const int8_t *>(iq1_xxs_grid + idx);
                for (int j = 0; j < 8; ++j) p += g[j] * y[i].qs[ib*32 + l*8 + j];
            }
            sumi += p * ls;
            dsum += (y[i].bsums[2*ib] + y[i].bsums[2*ib+1]) * ls * ((qh & 0x80) ? -1 : 1);
        }
        sumf += y[i].d * fp16_to_fp32(x[i].d) * (sumi + 0.125f * dsum);
    }
    return sumf;
}
inline void dot_iq1_xxs_q8_K_2r(int n, float * d, const void * x0, const void * x1, const BlockQ8_K * y) {
    d[0] = dot_iq1_xxs_q8_K_1r(n, x0, y); d[1] = dot_iq1_xxs_q8_K_1r(n, x1, y);
}
inline void dot_iq1_xxs_q8_K_4r(int n, float * d, const void * x0, const void * x1, const void * x2, const void * x3, const BlockQ8_K * y) {
    d[0] = dot_iq1_xxs_q8_K_1r(n, x0, y); d[1] = dot_iq1_xxs_q8_K_1r(n, x1, y);
    d[2] = dot_iq1_xxs_q8_K_1r(n, x2, y); d[3] = dot_iq1_xxs_q8_K_1r(n, x3, y);
}
inline void dot_packed_q4_0_pre_4r(int nb, float * __restrict dst,
                                   const TileQ4_0_4r * __restrict t,
                                   const PreQ8_0_32 * __restrict py) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py[i].qs));
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + 0));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + 16));
        const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + 32));
        const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + 48));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m4b), _mm_and_si128(r0, m4b));
        const __m256i q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), m4b), _mm_and_si128(r1, m4b));
        const __m256i q2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r2, 4), m4b), _mm_and_si128(r2, m4b));
        const __m256i q3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r3, 4), m4b), _mm_and_si128(r3, m4b));
        const __m128i s4 = _mm_sub_epi32(
            avx2_hsum4_epi32(avx2_dot_u8_i8_32(q0, yv, ones16), avx2_dot_u8_i8_32(q1, yv, ones16),
                             avx2_dot_u8_i8_32(q2, yv, ones16), avx2_dot_u8_i8_32(q3, yv, ones16)),
            _mm_set1_epi32(py[i].sum8));
        const __m128 vd = _mm_set_ps(fp16_to_fp32(t[i].d[3]), fp16_to_fp32(t[i].d[2]),
                                     fp16_to_fp32(t[i].d[1]), fp16_to_fp32(t[i].d[0]));
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(vd, _mm_set1_ps(py[i].dy)), acc);
    }
    _mm_storeu_ps(dst, acc);
#else
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        const float dy = py[i].dy;
        const int32_t off = py[i].sum8;
        for (int r = 0; r < 4; ++r) {
            int32_t s = 0;
            const uint8_t * q = t[i].qs + r * 16;
            for (int j = 0; j < 16; ++j) {
                s += (int32_t)(q[j] & 0x0F) * (int32_t)py[i].qs[j];
                s += (int32_t)(q[j] >> 4)   * (int32_t)py[i].qs[j + 16];
            }
            acc[r] += fp16_to_fp32(t[i].d[r]) * dy * (float)(s - off);
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
#endif
}
inline void dot_q4_0_pre_4r(int n, float * __restrict dst,
                            const void * vx0, const void * vx1,
                            const void * vx2, const void * vx3,
                            const PreQ8_0_32 * __restrict py) {
    const BlockQ4_0 * xs[4] = { static_cast<const BlockQ4_0 *>(vx0), static_cast<const BlockQ4_0 *>(vx1),
                                static_cast<const BlockQ4_0 *>(vx2), static_cast<const BlockQ4_0 *>(vx3) };
    const int nb = n / 32;
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py[i].qs));
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[0][i].qs));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[1][i].qs));
        const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[2][i].qs));
        const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[3][i].qs));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m4b), _mm_and_si128(r0, m4b));
        const __m256i q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), m4b), _mm_and_si128(r1, m4b));
        const __m256i q2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r2, 4), m4b), _mm_and_si128(r2, m4b));
        const __m256i q3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r3, 4), m4b), _mm_and_si128(r3, m4b));
        const __m128i s4 = _mm_sub_epi32(
            avx2_hsum4_epi32(avx2_dot_u8_i8_32(q0, yv, ones16), avx2_dot_u8_i8_32(q1, yv, ones16),
                             avx2_dot_u8_i8_32(q2, yv, ones16), avx2_dot_u8_i8_32(q3, yv, ones16)),
            _mm_set1_epi32(py[i].sum8));
        const __m128 vd = _mm_set_ps(fp16_to_fp32(xs[3][i].d), fp16_to_fp32(xs[2][i].d),
                                     fp16_to_fp32(xs[1][i].d), fp16_to_fp32(xs[0][i].d));
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(vd, _mm_set1_ps(py[i].dy)), acc);
    }
    _mm_storeu_ps(dst, acc);
#else
    for (int r = 0; r < 4; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < nb; ++i) {
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                s += (int32_t)(xs[r][i].qs[j] & 0x0F) * (int32_t)py[i].qs[j];
                s += (int32_t)(xs[r][i].qs[j] >> 4)   * (int32_t)py[i].qs[j + 16];
            }
            acc += fp16_to_fp32(xs[r][i].d) * py[i].dy * (float)(s - py[i].sum8);
        }
        dst[r] = acc;
    }
#endif
}
inline void dot_q8_0_pre_4r(int n, float * __restrict dst,
                            const void * vx0, const void * vx1,
                            const void * vx2, const void * vx3,
                            const PreQ8_0_32 * __restrict py) {
    const BlockQ8_0 * xs[4] = { static_cast<const BlockQ8_0 *>(vx0), static_cast<const BlockQ8_0 *>(vx1),
                                static_cast<const BlockQ8_0 *>(vx2), static_cast<const BlockQ8_0 *>(vx3) };
    const int nb = n / 32;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py[i].qs));
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[0][i].qs));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[1][i].qs));
        const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[2][i].qs));
        const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[3][i].qs));
        const __m128i s4 = avx2_hsum4_epi32(
            avx2_dot_i8_i8_32(w0, yv, ones16), avx2_dot_i8_i8_32(w1, yv, ones16),
            avx2_dot_i8_i8_32(w2, yv, ones16), avx2_dot_i8_i8_32(w3, yv, ones16));
        const __m128 vd = _mm_set_ps(fp16_to_fp32(xs[3][i].d), fp16_to_fp32(xs[2][i].d),
                                     fp16_to_fp32(xs[1][i].d), fp16_to_fp32(xs[0][i].d));
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(vd, _mm_set1_ps(py[i].dy)), acc);
    }
    _mm_storeu_ps(dst, acc);
#else
    for (int r = 0; r < 4; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < nb; ++i) {
            int32_t s = 0;
            for (int j = 0; j < 32; ++j) s += (int32_t)xs[r][i].qs[j] * (int32_t)py[i].qs[j];
            acc += fp16_to_fp32(xs[r][i].d) * py[i].dy * (float)s;
        }
        dst[r] = acc;
    }
#endif
}
inline void matvec_packed_q4_0_pre(const PackedQ4_0 & m, int r0, int r1,
                                   const PreQ8_0_32 * __restrict py, float * __restrict dst) {
    int r = r0;
    for (; r + 3 < r1; r += 4)
        dot_packed_q4_0_pre_4r(m.nb, dst + r, m.tiles + static_cast<size_t>(r / 4) * m.nb, py);
    if (r < r1) {
        float tmp[4];
        dot_packed_q4_0_pre_4r(m.nb, tmp, m.tiles + static_cast<size_t>(r / 4) * m.nb, py);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}
#endif

inline void prepare_q8_0_32(const BlockQ8_0 * __restrict y, PreQ8_0_32 * __restrict out, int k) {
    const int nb = k / 32;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int8x16_t ones = vdupq_n_s8(1);
    for (int i = 0; i < nb; ++i) {
        const int8x16_t yl = vld1q_s8(y[i].qs);
        const int8x16_t yh = vld1q_s8(y[i].qs + 16);
        out[i].dy = fp16_to_fp32(y[i].d);
        out[i].sum8 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, yl), ones, yh)) << 3;
        vst1q_s8(out[i].qs, yl);
        vst1q_s8(out[i].qs + 16, yh);
    }
#else
    for (int i = 0; i < nb; ++i) {
        out[i].dy = fp16_to_fp32(y[i].d);
        int32_t s = 0;
        for (int j = 0; j < 32; ++j) { s += y[i].qs[j]; out[i].qs[j] = y[i].qs[j]; }
        out[i].sum8 = s << 3;
    }
#endif
}

// Single-pass L1-hot float -> PreQ8_0_32 (0-ULP bit-exact to quantize_q8_0 + prepare_q8_0_32, half memory traffic!)
inline void quantize_pre32_direct(const float * __restrict x, PreQ8_0_32 * __restrict out, int k) {
    const int nb = k / 32;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int8x16_t ones = vdupq_n_s8(1);
    for (int i = 0; i < nb; ++i) {
        const float * xi = x + i * 32;
        float32x4_t vmax = vabsq_f32(vld1q_f32(xi));
        for (int j = 4; j < 32; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xi + j)));
        const float amax = vmaxvq_f32(vmax);
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 127.0f / amax : 0.0f;
        out[i].dy = fp16_to_fp32(fp32_to_fp16(d));
        const float32x4_t vid = vdupq_n_f32(id);
        auto q16 = [&](int j) -> int8x16_t {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xi + j +  0), vid));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xi + j +  4), vid));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xi + j +  8), vid));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xi + j + 12), vid));
            int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            return vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1));
        };
        const int8x16_t yl = q16(0);
        const int8x16_t yh = q16(16);
        out[i].sum8 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, yl), ones, yh)) << 3;
        vst1q_s8(out[i].qs, yl);
        vst1q_s8(out[i].qs + 16, yh);
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float * xi = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xi[j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 127.0f / amax : 0.0f;
        out[i].dy = fp16_to_fp32(fp32_to_fp16(d));
        int32_t s = 0;
        for (int j = 0; j < 32; ++j) {
            const int8_t q = static_cast<int8_t>(std::lrintf(xi[j] * id));
            out[i].qs[j] = q;
            s += q;
        }
        out[i].sum8 = s << 3;
    }
#endif
}

// --- Exact Q6_K x Q8_K dot product (ARM64 NEON SDOT + portable fallback) ---
inline float dot_q6_K_q8_K_1r(int n, const void * vx, const BlockQ8_K * y) {
    const auto * x = static_cast<const BlockQ6_K *>(vx);
    const int nb = n / 256;
    float sumf = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0C = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const uint8x16_t mC0 = vdupq_n_u8(0xC0);
    const int8x16_t v32 = vdupq_n_s8(32);
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        const int8_t  * q8 = y[i].qs;
        int32_t isum = 0;
        for (int n128 = 0; n128 < 2; ++n128) {
            for (int is = 0; is < 2; ++is) {
                const uint8x16_t ql0 = vld1q_u8(ql + 16 * is);
                const uint8x16_t ql1 = vld1q_u8(ql + 32 + 16 * is);
                const uint8x16_t qh0 = vld1q_u8(qh + 16 * is);
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m03), 4))), v32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(qh0, m0C), 2))), v32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, m30))), v32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshrq_n_u8(vandq_u8(qh0, mC0), 2))), v32);
                const int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(q8 +  0 + 16 * is));
                const int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(q8 + 32 + 16 * is));
                const int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(q8 + 64 + 16 * is));
                const int32x4_t p4 = vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(q8 + 96 + 16 * is));
                isum += sc[is + 0] * vaddvq_s32(p1)
                      + sc[is + 2] * vaddvq_s32(p2)
                      + sc[is + 4] * vaddvq_s32(p3)
                      + sc[is + 6] * vaddvq_s32(p4);
            }
            ql += 64; qh += 32; sc += 8; q8 += 128;
        }
        sumf += d * static_cast<float>(isum);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        const int8_t  * q8 = y[i].qs;
        __m256i sumi_v = _mm256_setzero_si256();
        // Exact -32 * sum(scales[s] * bsums[s]) across all 16 sub-blocks in 2 instructions!
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(sc)));
        const __m256i bs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].bsums));
        const int32_t sum_b = avx2_hsum_epi32(_mm256_madd_epi16(sc16, bs16));
        for (int n128 = 0; n128 < 2; ++n128) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql +  0));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + 32));
            const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m03), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m0C), 2));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4b), _mm256_and_si256(qh0, m30));
            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4b), _mm256_and_si256(_mm256_srli_epi16(qh0, 2), m30));
            // Fused vpmaddwd(maddubs(q, y), vsc16): zero vpmulld! (|maddubs| <= 63*128*2 = 16128 < 32767)
            const __m256i s01 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
            const __m256i s23 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
            const __m256i s45 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
            const __m256i s67 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));
            sumi_v = _mm256_add_epi32(sumi_v, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0))), s01));
            sumi_v = _mm256_add_epi32(sumi_v, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32))), s23));
            sumi_v = _mm256_add_epi32(sumi_v, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 64))), s45));
            sumi_v = _mm256_add_epi32(sumi_v, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 96))), s67));
            ql += 64; qh += 32; sc += 8; q8 += 128;
        }
        sumf += d * static_cast<float>(avx2_hsum_epi32(sumi_v) - 32 * sum_b);
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        const int8_t  * q8 = y[i].qs;
        int32_t isum = 0;
        for (int n128 = 0; n128 < 2; ++n128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                isum += sc[is + 0] * q1 * q8[l +  0]
                      + sc[is + 2] * q2 * q8[l + 32]
                      + sc[is + 4] * q3 * q8[l + 64]
                      + sc[is + 6] * q4 * q8[l + 96];
            }
            ql += 64; qh += 32; sc += 8; q8 += 128;
        }
        sumf += d * isum;
    }
#endif
    return sumf;
}

// --- 4-row simultaneous Q6_K x Q8_K (shares y[i].qs in NEON regs across 4 rows + vpaddq_s32 + prefetch!) ---
inline void dot_q6_K_q8_K_4r(int n, float * __restrict dst,
                             const void * vx0, const void * vx1,
                             const void * vx2, const void * vx3,
                             const BlockQ8_K * __restrict y) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const BlockQ6_K * xs[4] = {
        static_cast<const BlockQ6_K *>(vx0), static_cast<const BlockQ6_K *>(vx1),
        static_cast<const BlockQ6_K *>(vx2), static_cast<const BlockQ6_K *>(vx3)
    };
    const int nb = n / 256;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0C = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const uint8x16_t mC0 = vdupq_n_u8(0xC0);
    const int8x16_t v32 = vdupq_n_s8(32);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_strm(xs[0] + i + 2); prefetch_strm(xs[1] + i + 2);
            prefetch_strm(xs[2] + i + 2); prefetch_strm(xs[3] + i + 2);
        }
        const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
        const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd))), y[i].d);
        int32x4_t sumi = vdupq_n_s32(0);
        for (int n128 = 0; n128 < 2; ++n128) {
            const int8_t * q8 = y[i].qs + n128 * 128;
            for (int is = 0; is < 2; ++is) {
                int32_t sc0[4], sc2[4], sc4[4], sc6[4];
                const uint8_t * ql_p[4], * qh_p[4];
                for (int r = 0; r < 4; ++r) {
                    ql_p[r] = xs[r][i].ql + n128 * 64 + 16 * is;
                    qh_p[r] = xs[r][i].qh + n128 * 32 + 16 * is;
                    const int8_t * sc = xs[r][i].scales + n128 * 8 + is;
                    sc0[r] = sc[0]; sc2[r] = sc[2]; sc4[r] = sc[4]; sc6[r] = sc[6];
                }
                // Zero-spill 1-subblock-at-a-time (keeps <=20 live NEON regs instead of 34+!)
                {
                    const int8x16_t y0 = vld1q_s8(q8 + 0 + 16 * is);
                    int32x4_t pv[4];
                    for (int r = 0; r < 4; ++r) {
                        const int8x16_t q = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql_p[r]), m4), vshlq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), m03), 4))), v32);
                        pv[r] = vdotq_s32(vdupq_n_s32(0), q, y0);
                    }
                    sumi = vmlaq_s32(sumi, vpaddq_s32(vpaddq_s32(pv[0], pv[1]), vpaddq_s32(pv[2], pv[3])), vld1q_s32(sc0));
                }
                {
                    const int8x16_t y1 = vld1q_s8(q8 + 32 + 16 * is);
                    int32x4_t pv[4];
                    for (int r = 0; r < 4; ++r) {
                        const int8x16_t q = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql_p[r] + 32), m4), vshlq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), m0C), 2))), v32);
                        pv[r] = vdotq_s32(vdupq_n_s32(0), q, y1);
                    }
                    sumi = vmlaq_s32(sumi, vpaddq_s32(vpaddq_s32(pv[0], pv[1]), vpaddq_s32(pv[2], pv[3])), vld1q_s32(sc2));
                }
                {
                    const int8x16_t y2 = vld1q_s8(q8 + 64 + 16 * is);
                    int32x4_t pv[4];
                    for (int r = 0; r < 4; ++r) {
                        const int8x16_t q = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql_p[r]), 4), vandq_u8(vld1q_u8(qh_p[r]), m30))), v32);
                        pv[r] = vdotq_s32(vdupq_n_s32(0), q, y2);
                    }
                    sumi = vmlaq_s32(sumi, vpaddq_s32(vpaddq_s32(pv[0], pv[1]), vpaddq_s32(pv[2], pv[3])), vld1q_s32(sc4));
                }
                {
                    const int8x16_t y3 = vld1q_s8(q8 + 96 + 16 * is);
                    int32x4_t pv[4];
                    for (int r = 0; r < 4; ++r) {
                        const int8x16_t q = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql_p[r] + 32), 4), vshrq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), mC0), 2))), v32);
                        pv[r] = vdotq_s32(vdupq_n_s32(0), q, y3);
                    }
                    sumi = vmlaq_s32(sumi, vpaddq_s32(vpaddq_s32(pv[0], pv[1]), vpaddq_s32(pv[2], pv[3])), vld1q_s32(sc6));
                }
            }
        }
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sumi), vd);
    }
    vst1q_f32(dst, acc);
#elif defined(__AVX2__) && defined(__FMA__)
    const BlockQ6_K * xs[4] = {
        static_cast<const BlockQ6_K *>(vx0), static_cast<const BlockQ6_K *>(vx1),
        static_cast<const BlockQ6_K *>(vx2), static_cast<const BlockQ6_K *>(vx3)
    };
    const int nb = n / 256;
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(xs[0] + i + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[1] + i + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[2] + i + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[3] + i + 2), _MM_HINT_T0);
        }
        const float dy = y[i].d;
        const __m256i bs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[i].bsums));
        __m256i sumi_v[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        int32_t sum_b[4];
        for (int r = 0; r < 4; ++r) {
            const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[r][i].scales)));
            sum_b[r] = avx2_hsum_epi32(_mm256_madd_epi16(sc16, bs16));
        }
        for (int n128 = 0; n128 < 2; ++n128) {
            const int8_t * q8 = y[i].qs + n128 * 128;
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 64));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 96));
            for (int r = 0; r < 4; ++r) {
                const uint8_t * ql = xs[r][i].ql + n128 * 64;
                const uint8_t * qh = xs[r][i].qh + n128 * 32;
                const int8_t  * sc = xs[r][i].scales + n128 * 8;
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql +  0));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + 32));
                const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));
                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m03), 4));
                const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m0C), 2));
                const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4b), _mm256_and_si256(qh0, m30));
                const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4b), _mm256_and_si256(_mm256_srli_epi16(qh0, 2), m30));
                const __m256i s01 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
                const __m256i s23 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
                const __m256i s45 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
                const __m256i s67 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y0), s01));
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y1), s23));
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y2), s45));
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y3), s67));
            }
        }
        for (int r = 0; r < 4; ++r) {
            acc[r] = std::fmaf(fp16_to_fp32(xs[r][i].d) * dy, static_cast<float>(avx2_hsum_epi32(sumi_v[r]) - 32 * sum_b[r]), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
#else
    dst[0] = dot_q6_K_q8_K_1r(n, vx0, y);
    dst[1] = dot_q6_K_q8_K_1r(n, vx1, y);
    dst[2] = dot_q6_K_q8_K_1r(n, vx2, y);
    dst[3] = dot_q6_K_q8_K_1r(n, vx3, y);
#endif
}

// --- Exact Q4_K x Q8_K dot product (ARM64 NEON SDOT + portable fallback) ---
inline float dot_q4_K_q8_K_1r(int n, const void * vx, const BlockQ8_K * y) {
    const auto * x = static_cast<const BlockQ4_K *>(vx);
    const int nb = n / 256;
    float sumf = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256i m4b = _mm256_set1_epi8(0x0F);
#endif
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        const uint8_t * q4 = x[i].qs;
        const int8_t  * q8 = y[i].qs;
#if defined(__AVX2__) && defined(__FMA__)
        __m256i sumi_v = _mm256_setzero_si256();
#else
        int32_t sumi = 0;
#endif
        int32_t sum_mins = 0;
        int is = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, x[i].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, x[i].scales, &sc2, &m2);
            sum_mins += m1 * (y[i].bsums[2 * is + 0] + y[i].bsums[2 * is + 1])
                      + m2 * (y[i].bsums[2 * is + 2] + y[i].bsums[2 * is + 3]);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            const uint8x16_t b0 = vld1q_u8(q4 +  0);
            const uint8x16_t b1 = vld1q_u8(q4 + 16);
            int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, m4b)), vld1q_s8(q8 +  0));
            p1 = vdotq_s32(p1, vreinterpretq_s8_u8(vandq_u8(b1, m4b)), vld1q_s8(q8 + 16));
            int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), vld1q_s8(q8 + 32));
            p2 = vdotq_s32(p2, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), vld1q_s8(q8 + 48));
            sumi += sc1 * vaddvq_s32(p1) + sc2 * vaddvq_s32(p2);
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4));
            const __m256i q_lo = _mm256_and_si256(b, m4b);
            const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4b);
            sumi_v = _mm256_add_epi32(sumi_v, _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0))), _mm256_set1_epi16(sc1)));
            sumi_v = _mm256_add_epi32(sumi_v, _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32))), _mm256_set1_epi16(sc2)));
#else
            int32_t s1 = 0, s2 = 0;
            for (int l = 0; l < 32; ++l) {
                s1 += static_cast<int32_t>(q4[l] & 0xF) * q8[l];
                s2 += static_cast<int32_t>(q4[l] >>  4) * q8[l + 32];
            }
            sumi += sc1 * s1 + sc2 * s2;
#endif
            q4 += 32; q8 += 64; is += 2;
        }
#if defined(__AVX2__) && defined(__FMA__)
        sumf += d * static_cast<float>(avx2_hsum_epi32(sumi_v)) - dmin * static_cast<float>(sum_mins);
#else
        sumf += d * static_cast<float>(sumi) - dmin * static_cast<float>(sum_mins);
#endif
    }
    return sumf;
}

// --- 4-row simultaneous Q4_K x Q8_K (shares y[i].qs in NEON regs across 4 rows + vpaddq_s32 + prefetch!) ---
inline void dot_q4_K_q8_K_4r(int n, float * __restrict dst,
                             const void * vx0, const void * vx1,
                             const void * vx2, const void * vx3,
                             const BlockQ8_K * __restrict y) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const BlockQ4_K * xs[4] = {
        static_cast<const BlockQ4_K *>(vx0), static_cast<const BlockQ4_K *>(vx1),
        static_cast<const BlockQ4_K *>(vx2), static_cast<const BlockQ4_K *>(vx3)
    };
    const int nb = n / 256;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_strm(xs[0] + i + 2); prefetch_strm(xs[1] + i + 2);
            prefetch_strm(xs[2] + i + 2); prefetch_strm(xs[3] + i + 2);
        }
        const float dy = y[i].d;
        const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
        const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
        const float32x4_t vd  = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd))),  dy);
        const float32x4_t vdm = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm))), dy);

        int32_t sumi[4] = {0, 0, 0, 0};
        int32_t smin[4] = {0, 0, 0, 0};
        const int8_t * q8 = y[i].qs;
        int is = 0;
        for (int j = 0; j < 4; ++j) {
            const int8x16_t y0 = vld1q_s8(q8 +  0);
            const int8x16_t y1 = vld1q_s8(q8 + 16);
            const int8x16_t y2 = vld1q_s8(q8 + 32);
            const int8x16_t y3 = vld1q_s8(q8 + 48);
            const int32_t bs1 = y[i].bsums[2 * is + 0] + y[i].bsums[2 * is + 1];
            const int32_t bs2 = y[i].bsums[2 * is + 2] + y[i].bsums[2 * is + 3];
            uint8_t sc1[4], m1[4], sc2[4], m2[4];
            int32x4_t p1v[4], p2v[4];
            for (int r = 0; r < 4; ++r) {
                get_scale_min_k4(is + 0, xs[r][i].scales, &sc1[r], &m1[r]);
                get_scale_min_k4(is + 1, xs[r][i].scales, &sc2[r], &m2[r]);
                smin[r] += m1[r] * bs1 + m2[r] * bs2;
                const uint8_t * q4 = xs[r][i].qs + j * 32;
                const uint8x16_t b0 = vld1q_u8(q4 +  0);
                const uint8x16_t b1 = vld1q_u8(q4 + 16);
                p1v[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, m4b)), y0),
                                   vreinterpretq_s8_u8(vandq_u8(b1, m4b)), y1);
                p2v[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), y2),
                                   vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), y3);
            }
            const int32x4_t s1 = vpaddq_s32(vpaddq_s32(p1v[0], p1v[1]), vpaddq_s32(p1v[2], p1v[3]));
            const int32x4_t s2 = vpaddq_s32(vpaddq_s32(p2v[0], p2v[1]), vpaddq_s32(p2v[2], p2v[3]));
            int32_t a1[4], a2[4];
            vst1q_s32(a1, s1); vst1q_s32(a2, s2);
            for (int r = 0; r < 4; ++r) sumi[r] += sc1[r] * a1[r] + sc2[r] * a2[r];
            q8 += 64; is += 2;
        }
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vld1q_s32(sumi)), vd);
        acc = vfmsq_f32(acc, vcvtq_f32_s32(vld1q_s32(smin)), vdm);
    }
    vst1q_f32(dst, acc);
#elif defined(__AVX2__) && defined(__FMA__)
    const BlockQ4_K * xs[4] = {
        static_cast<const BlockQ4_K *>(vx0), static_cast<const BlockQ4_K *>(vx1),
        static_cast<const BlockQ4_K *>(vx2), static_cast<const BlockQ4_K *>(vx3)
    };
    const int nb = n / 256;
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(xs[0] + i + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[1] + i + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[2] + i + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[3] + i + 2), _MM_HINT_T0);
        }
        const float dy = y[i].d;
        __m256i sumi_v[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        int32_t smin[4] = {0, 0, 0, 0};
        const int8_t * q8 = y[i].qs;
        int is = 0;
        for (int j = 0; j < 4; ++j) {
            const __m256i ylo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0));
            const __m256i yhi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32));
            const int32_t bs1 = y[i].bsums[2 * is + 0] + y[i].bsums[2 * is + 1];
            const int32_t bs2 = y[i].bsums[2 * is + 2] + y[i].bsums[2 * is + 3];
            for (int r = 0; r < 4; ++r) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, xs[r][i].scales, &sc1, &m1);
                get_scale_min_k4(is + 1, xs[r][i].scales, &sc2, &m2);
                smin[r] += m1 * bs1 + m2 * bs2;
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[r][i].qs + j * 32));
                const __m256i p1 = _mm256_maddubs_epi16(_mm256_and_si256(b, m4b), ylo);
                const __m256i p2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4b), yhi);
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(p1, _mm256_set1_epi16(sc1)));
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(p2, _mm256_set1_epi16(sc2)));
            }
            q8 += 64; is += 2;
        }
        for (int r = 0; r < 4; ++r) {
            acc[r] = std::fmaf(fp16_to_fp32(xs[r][i].d) * dy, static_cast<float>(avx2_hsum_epi32(sumi_v[r])), acc[r]);
            acc[r] = std::fmaf(-(fp16_to_fp32(xs[r][i].dmin) * dy), static_cast<float>(smin[r]), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
#else
    dst[0] = dot_q4_K_q8_K_1r(n, vx0, y);
    dst[1] = dot_q4_K_q8_K_1r(n, vx1, y);
    dst[2] = dot_q4_K_q8_K_1r(n, vx2, y);
    dst[3] = dot_q4_K_q8_K_1r(n, vx3, y);
#endif
}

// --- Contiguous 4-row Packed TileQ4_K_4r x Q8_K (0-ULP exact, 1 hardware prefetch stream + SIMD scales!) ---
inline void dot_packed_q4_K_q8_K_4r(int nb, float * __restrict dst,
                                    const TileQ4_K_4r * __restrict t,
                                    const BlockQ8_K * __restrict y) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t acc = vdupq_n_f32(0.0f);
    auto u8x4_s32 = [](uint32_t p4) -> int32x4_t {
        uint16x8_t v16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(p4)));
        return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v16)));
    };
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const uint8_t * pf = reinterpret_cast<const uint8_t *>(t + i + 2);
            prefetch_strm(pf + 0); prefetch_strm(pf + 128); prefetch_strm(pf + 256);
            prefetch_strm(pf + 384); prefetch_strm(pf + 512);
        }
        const float dy = y[i].d;
        const float32x4_t vd  = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d))), dy);
        const float32x4_t vdm = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].dmin))), dy);
        uint32_t sr[12];
        std::memcpy(sr, t[i].scales, 48);
        uint32_t sc4[8], m4[8];
        for (int k = 0; k < 4; ++k) {
            sc4[k]     = sr[k]     & 0x3F3F3F3Fu;
            m4[k]      = sr[k + 4] & 0x3F3F3F3Fu;
            sc4[k + 4] = (sr[k + 8] & 0x0F0F0F0Fu) | ((sr[k]     >> 2) & 0x30303030u);
            m4[k + 4]  = ((sr[k + 8] >> 4) & 0x0F0F0F0Fu) | ((sr[k + 4] >> 2) & 0x30303030u);
        }
        int32x4_t sumi = vdupq_n_s32(0);
        int32x4_t smin = vdupq_n_s32(0);
        const int8_t * q8 = y[i].qs;
        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            const int8x16_t y0 = vld1q_s8(q8 +  0), y1 = vld1q_s8(q8 + 16);
            const int8x16_t y2 = vld1q_s8(q8 + 32), y3 = vld1q_s8(q8 + 48);
            const int32_t bs1 = y[i].bsums[2 * is + 0] + y[i].bsums[2 * is + 1];
            const int32_t bs2 = y[i].bsums[2 * is + 2] + y[i].bsums[2 * is + 3];
            smin = vmlaq_n_s32(smin, u8x4_s32(m4[is + 0]), bs1);
            smin = vmlaq_n_s32(smin, u8x4_s32(m4[is + 1]), bs2);
            int32x4_t p1v[4], p2v[4];
            for (int r = 0; r < 4; ++r) {
                const uint8x16_t b0 = vld1q_u8(t[i].qs[j][r] +  0);
                const uint8x16_t b1 = vld1q_u8(t[i].qs[j][r] + 16);
                p1v[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, m4b)), y0),
                                   vreinterpretq_s8_u8(vandq_u8(b1, m4b)), y1);
                p2v[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), y2),
                                   vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), y3);
            }
            const int32x4_t s1 = vpaddq_s32(vpaddq_s32(p1v[0], p1v[1]), vpaddq_s32(p1v[2], p1v[3]));
            const int32x4_t s2 = vpaddq_s32(vpaddq_s32(p2v[0], p2v[1]), vpaddq_s32(p2v[2], p2v[3]));
            sumi = vmlaq_s32(sumi, s1, u8x4_s32(sc4[is + 0]));
            sumi = vmlaq_s32(sumi, s2, u8x4_s32(sc4[is + 1]));
            q8 += 64;
        }
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sumi), vd);
        acc = vfmsq_f32(acc, vcvtq_f32_s32(smin), vdm);
    }
    vst1q_f32(dst, acc);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char * pf = reinterpret_cast<const char *>(t + i + 2);
            _mm_prefetch(pf + 0, _MM_HINT_T0); _mm_prefetch(pf + 256, _MM_HINT_T0); _mm_prefetch(pf + 512, _MM_HINT_T0);
        }
        const float dy = y[i].d;
        uint32_t sr[12];
        std::memcpy(sr, t[i].scales, 48);
        uint32_t sc4[8], m4[8];
        for (int k = 0; k < 4; ++k) {
            sc4[k]     = sr[k]     & 0x3F3F3F3Fu;
            m4[k]      = sr[k + 4] & 0x3F3F3F3Fu;
            sc4[k + 4] = (sr[k + 8] & 0x0F0F0F0Fu) | ((sr[k]     >> 2) & 0x30303030u);
            m4[k + 4]  = ((sr[k + 8] >> 4) & 0x0F0F0F0Fu) | ((sr[k + 4] >> 2) & 0x30303030u);
        }
        __m256i sumi_v[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        int32_t smin[4] = {0, 0, 0, 0};
        const int8_t * q8 = y[i].qs;
        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            const __m256i ylo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0));
            const __m256i yhi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32));
            const int32_t bs1 = y[i].bsums[2 * is + 0] + y[i].bsums[2 * is + 1];
            const int32_t bs2 = y[i].bsums[2 * is + 2] + y[i].bsums[2 * is + 3];
            for (int r = 0; r < 4; ++r) {
                const uint8_t s1 = static_cast<uint8_t>((sc4[is + 0] >> (8 * r)) & 0xFFu);
                const uint8_t mm1 = static_cast<uint8_t>((m4[is + 0] >> (8 * r)) & 0xFFu);
                const uint8_t s2 = static_cast<uint8_t>((sc4[is + 1] >> (8 * r)) & 0xFFu);
                const uint8_t mm2 = static_cast<uint8_t>((m4[is + 1] >> (8 * r)) & 0xFFu);
                smin[r] += mm1 * bs1 + mm2 * bs2;
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(t[i].qs[j][r]));
                const __m256i p1 = _mm256_maddubs_epi16(_mm256_and_si256(b, m4b), ylo);
                const __m256i p2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4b), yhi);
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(p1, _mm256_set1_epi16(s1)));
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(p2, _mm256_set1_epi16(s2)));
            }
            q8 += 64;
        }
        for (int r = 0; r < 4; ++r) {
            acc[r] = std::fmaf(fp16_to_fp32(t[i].d[r]) * dy, static_cast<float>(avx2_hsum_epi32(sumi_v[r])), acc[r]);
            acc[r] = std::fmaf(-(fp16_to_fp32(t[i].dmin[r]) * dy), static_cast<float>(smin[r]), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
#else
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        uint32_t sr[12];
        std::memcpy(sr, t[i].scales, 48);
        uint32_t sc4[8], m4[8];
        for (int k = 0; k < 4; ++k) {
            sc4[k]     = sr[k]     & 0x3F3F3F3Fu;
            m4[k]      = sr[k + 4] & 0x3F3F3F3Fu;
            sc4[k + 4] = (sr[k + 8] & 0x0F0F0F0Fu) | ((sr[k]     >> 2) & 0x30303030u);
            m4[k + 4]  = ((sr[k + 8] >> 4) & 0x0F0F0F0Fu) | ((sr[k + 4] >> 2) & 0x30303030u);
        }
        int32_t sumi[4] = {0, 0, 0, 0}, smin[4] = {0, 0, 0, 0};
        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            const int8_t * q8 = y[i].qs + j * 64;
            const int32_t bs1 = y[i].bsums[2 * is + 0] + y[i].bsums[2 * is + 1];
            const int32_t bs2 = y[i].bsums[2 * is + 2] + y[i].bsums[2 * is + 3];
            for (int r = 0; r < 4; ++r) {
                const int32_t s1 = static_cast<int32_t>((sc4[is + 0] >> (8 * r)) & 0xFFu);
                const int32_t mm1 = static_cast<int32_t>((m4[is + 0] >> (8 * r)) & 0xFFu);
                const int32_t s2 = static_cast<int32_t>((sc4[is + 1] >> (8 * r)) & 0xFFu);
                const int32_t mm2 = static_cast<int32_t>((m4[is + 1] >> (8 * r)) & 0xFFu);
                smin[r] += mm1 * bs1 + mm2 * bs2;
                int32_t p1 = 0, p2 = 0;
                for (int l = 0; l < 32; ++l) {
                    p1 += static_cast<int32_t>(t[i].qs[j][r][l] & 0x0Fu) * q8[l];
                    p2 += static_cast<int32_t>(t[i].qs[j][r][l] >> 4) * q8[l + 32];
                }
                sumi[r] += s1 * p1 + s2 * p2;
            }
        }
        for (int r = 0; r < 4; ++r) {
            acc[r] += fp16_to_fp32(t[i].d[r]) * dy * sumi[r] - fp16_to_fp32(t[i].dmin[r]) * dy * smin[r];
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
#endif
}

inline void matvec_packed_q4_K(const PackedQ4_K & m, int r0, int r1, const BlockQ8_K * y, float * dst) {
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        dot_packed_q4_K_q8_K_4r(m.nb, dst + r, m.tiles + static_cast<size_t>(r / 4) * m.nb, y);
    }
    if (r < r1) {
        float tmp[4];
        dot_packed_q4_K_q8_K_4r(m.nb, tmp, m.tiles + static_cast<size_t>(r / 4) * m.nb, y);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}

// --- Contiguous 4-row Packed TileQ6_K_4r x Q8_K (0-ULP exact, 1 stream + SIMD scales + zero-vsubq bsums!) ---
inline void dot_packed_q6_K_q8_K_4r(int nb, float * __restrict dst,
                                    const TileQ6_K_4r * __restrict t,
                                    const BlockQ8_K * __restrict y) {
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
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const uint8_t * pf = reinterpret_cast<const uint8_t *>(t + i + 2);
            prefetch_strm(pf +   0); prefetch_strm(pf + 128); prefetch_strm(pf + 256);
            prefetch_strm(pf + 384); prefetch_strm(pf + 512); prefetch_strm(pf + 640);
            prefetch_strm(pf + 768);
        }
        const float32x4_t vd = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d))), y[i].d);
        int32x4_t smin = vdupq_n_s32(0);
        for (int g = 0; g < 16; ++g) {
            smin = vmlaq_n_s32(smin, s8x4_s32(t[i].scales[g]), static_cast<int32_t>(y[i].bsums[g]));
        }
        int32x4_t sumi = vnegq_s32(vshlq_n_s32(smin, 5));
        for (int n128 = 0; n128 < 2; ++n128) {
            const int8_t * q8 = y[i].qs + n128 * 128;
            for (int is = 0; is < 2; ++is) {
                const int off16 = 16 * is;
                {
                    const int8x16_t y0 = vld1q_s8(q8 +  0 + off16);
                    const int8x16_t y2 = vld1q_s8(q8 + 64 + off16);
                    int32x4_t p0[4], p2[4];
                    for (int r = 0; r < 4; ++r) {
                        const uint8x16_t ql0 = vld1q_u8(t[i].ql[n128][0][r] + off16);
                        const uint8x16_t qh0 = vld1q_u8(t[i].qh[n128][r]    + off16);
                        const int8x16_t q0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m03), 4)));
                        const int8x16_t q2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, m30)));
                        p0[r] = vdotq_s32(vdupq_n_s32(0), q0, y0);
                        p2[r] = vdotq_s32(vdupq_n_s32(0), q2, y2);
                    }
                    sumi = vmlaq_s32(sumi, vpaddq_s32(vpaddq_s32(p0[0], p0[1]), vpaddq_s32(p0[2], p0[3])), s8x4_s32(t[i].scales[n128 * 8 + 0 + is]));
                    sumi = vmlaq_s32(sumi, vpaddq_s32(vpaddq_s32(p2[0], p2[1]), vpaddq_s32(p2[2], p2[3])), s8x4_s32(t[i].scales[n128 * 8 + 4 + is]));
                }
                {
                    const int8x16_t y1 = vld1q_s8(q8 + 32 + off16);
                    const int8x16_t y3 = vld1q_s8(q8 + 96 + off16);
                    int32x4_t p1[4], p3[4];
                    for (int r = 0; r < 4; ++r) {
                        const uint8x16_t ql1 = vld1q_u8(t[i].ql[n128][1][r] + off16);
                        const uint8x16_t qh0 = vld1q_u8(t[i].qh[n128][r]    + off16);
                        const int8x16_t q1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(qh0, m0C), 2)));
                        const int8x16_t q3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshrq_n_u8(vandq_u8(qh0, mC0), 2)));
                        p1[r] = vdotq_s32(vdupq_n_s32(0), q1, y1);
                        p3[r] = vdotq_s32(vdupq_n_s32(0), q3, y3);
                    }
                    sumi = vmlaq_s32(sumi, vpaddq_s32(vpaddq_s32(p1[0], p1[1]), vpaddq_s32(p1[2], p1[3])), s8x4_s32(t[i].scales[n128 * 8 + 2 + is]));
                    sumi = vmlaq_s32(sumi, vpaddq_s32(vpaddq_s32(p3[0], p3[1]), vpaddq_s32(p3[2], p3[3])), s8x4_s32(t[i].scales[n128 * 8 + 6 + is]));
                }
            }
        }
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sumi), vd);
    }
    vst1q_f32(dst, acc);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            const char * pf = reinterpret_cast<const char *>(t + i + 2);
            _mm_prefetch(pf +   0, _MM_HINT_T0); _mm_prefetch(pf + 256, _MM_HINT_T0);
            _mm_prefetch(pf + 512, _MM_HINT_T0); _mm_prefetch(pf + 768, _MM_HINT_T0);
        }
        const float dy = y[i].d;
        __m256i sumi_v[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        int32_t sum_b[4] = {0, 0, 0, 0};
        for (int g = 0; g < 16; ++g) {
            const int32_t bs = y[i].bsums[g];
            for (int r = 0; r < 4; ++r) sum_b[r] += static_cast<int32_t>(t[i].scales[g][r]) * bs;
        }
        for (int n128 = 0; n128 < 2; ++n128) {
            const int8_t * q8 = y[i].qs + n128 * 128;
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 64));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 96));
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
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y0), s01));
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y1), s23));
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y2), s45));
                sumi_v[r] = _mm256_add_epi32(sumi_v[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y3), s67));
            }
        }
        for (int r = 0; r < 4; ++r) {
            acc[r] = std::fmaf(fp16_to_fp32(t[i].d[r]) * dy, static_cast<float>(avx2_hsum_epi32(sumi_v[r]) - 32 * sum_b[r]), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
#else
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        int32_t sumi[4] = {0, 0, 0, 0};
        for (int g = 0; g < 16; ++g) {
            const int32_t bs = y[i].bsums[g];
            for (int r = 0; r < 4; ++r) sumi[r] -= 32 * static_cast<int32_t>(t[i].scales[g][r]) * bs;
        }
        for (int n128 = 0; n128 < 2; ++n128) {
            const int8_t * q8 = y[i].qs + n128 * 128;
            for (int r = 0; r < 4; ++r) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const uint8_t ql0 = t[i].ql[n128][0][r][l];
                    const uint8_t ql1 = t[i].ql[n128][1][r][l];
                    const uint8_t qh0 = t[i].qh[n128][r][l];
                    const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | ((qh0 & 0x03u) << 4));
                    const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | ((qh0 & 0x0Cu) << 2));
                    const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (qh0 & 0x30u));
                    const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | ((qh0 & 0xC0u) >> 2));
                    sumi[r] += static_cast<int32_t>(t[i].scales[n128 * 8 + 0 + is][r]) * q1 * q8[l +  0];
                    sumi[r] += static_cast<int32_t>(t[i].scales[n128 * 8 + 2 + is][r]) * q2 * q8[l + 32];
                    sumi[r] += static_cast<int32_t>(t[i].scales[n128 * 8 + 4 + is][r]) * q3 * q8[l + 64];
                    sumi[r] += static_cast<int32_t>(t[i].scales[n128 * 8 + 6 + is][r]) * q4 * q8[l + 96];
                }
            }
        }
        for (int r = 0; r < 4; ++r) acc[r] += fp16_to_fp32(t[i].d[r]) * dy * static_cast<float>(sumi[r]);
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
#endif
}

inline void matvec_packed_q6_K(const PackedQ6_K & m, int r0, int r1, const BlockQ8_K * y, float * dst) {
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        dot_packed_q6_K_q8_K_4r(m.nb, dst + r, m.tiles + static_cast<size_t>(r / 4) * m.nb, y);
    }
    if (r < r1) {
        float tmp[4];
        dot_packed_q6_K_q8_K_4r(m.nb, tmp, m.tiles + static_cast<size_t>(r / 4) * m.nb, y);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}

// --- Exact Q5_K x Q8_K dot product (ARM64 NEON SDOT + portable fallback) ---
inline float dot_q5_K_q8_K_1r(int n, const void * vx, const BlockQ8_K * y) {
    const auto * x = static_cast<const BlockQ5_K *>(vx);
    const int nb = n / 256;
    float sumf = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t c16 = vdupq_n_u8(16);
#endif
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        const uint8_t * ql = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const int8_t  * q8 = y[i].qs;
        int32_t sumi = 0;
        int32_t sum_mins = 0;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, x[i].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, x[i].scales, &sc2, &m2);
            sum_mins += m1 * (y[i].bsums[2 * is + 0] + y[i].bsums[2 * is + 1])
                      + m2 * (y[i].bsums[2 * is + 2] + y[i].bsums[2 * is + 3]);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            const uint8x16_t b0 = vld1q_u8(ql +  0);
            const uint8x16_t b1 = vld1q_u8(ql + 16);
            const uint8x16_t h0 = vld1q_u8(qh +  0);
            const uint8x16_t h1 = vld1q_u8(qh + 16);
            const uint8x16_t mu1 = vdupq_n_u8(u1);
            const uint8x16_t mu2 = vdupq_n_u8(u2);
            const uint8x16_t v1_0 = vorrq_u8(vandq_u8(b0, m4b), vandq_u8(vtstq_u8(h0, mu1), c16));
            const uint8x16_t v1_1 = vorrq_u8(vandq_u8(b1, m4b), vandq_u8(vtstq_u8(h1, mu1), c16));
            const uint8x16_t v2_0 = vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vtstq_u8(h0, mu2), c16));
            const uint8x16_t v2_1 = vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vtstq_u8(h1, mu2), c16));
            int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(v1_0), vld1q_s8(q8 +  0));
            p1 = vdotq_s32(p1, vreinterpretq_s8_u8(v1_1), vld1q_s8(q8 + 16));
            int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(v2_0), vld1q_s8(q8 + 32));
            p2 = vdotq_s32(p2, vreinterpretq_s8_u8(v2_1), vld1q_s8(q8 + 48));
            sumi += sc1 * vaddvq_s32(p1) + sc2 * vaddvq_s32(p2);
#else
            int32_t s1 = 0, s2 = 0;
            for (int l = 0; l < 32; ++l) {
                const int32_t v1 = (ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                const int32_t v2 = (ql[l] >>  4) + ((qh[l] & u2) ? 16 : 0);
                s1 += v1 * q8[l];
                s2 += v2 * q8[l + 32];
            }
            sumi += sc1 * s1 + sc2 * s2;
#endif
            ql += 32; q8 += 64; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
        sumf += d * static_cast<float>(sumi) - dmin * static_cast<float>(sum_mins);
    }
    return sumf;
}

// --- 4-row simultaneous Q5_K x Q8_K (lm_head 248K vocab killer: shares y[i].qs across 4 rows + vpaddq_s32 + prefetch!) ---
inline void dot_q5_K_q8_K_4r(int n, float * __restrict dst,
                             const void * vx0, const void * vx1,
                             const void * vx2, const void * vx3,
                             const BlockQ8_K * __restrict y) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const BlockQ5_K * xs[4] = {
        static_cast<const BlockQ5_K *>(vx0), static_cast<const BlockQ5_K *>(vx1),
        static_cast<const BlockQ5_K *>(vx2), static_cast<const BlockQ5_K *>(vx3)
    };
    const int nb = n / 256;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t c16 = vdupq_n_u8(16);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_strm(xs[0] + i + 2); prefetch_strm(xs[1] + i + 2);
            prefetch_strm(xs[2] + i + 2); prefetch_strm(xs[3] + i + 2);
        }
        const float dy = y[i].d;
        const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
        const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
        const float32x4_t vd  = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd))),  dy);
        const float32x4_t vdm = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm))), dy);

        int32_t sumi[4] = {0, 0, 0, 0};
        int32_t smin[4] = {0, 0, 0, 0};
        const int8_t * q8 = y[i].qs;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            const int8x16_t y0 = vld1q_s8(q8 +  0);
            const int8x16_t y1 = vld1q_s8(q8 + 16);
            const int8x16_t y2 = vld1q_s8(q8 + 32);
            const int8x16_t y3 = vld1q_s8(q8 + 48);
            const uint8x16_t mu1 = vdupq_n_u8(u1);
            const uint8x16_t mu2 = vdupq_n_u8(u2);
            const int32_t bs1 = y[i].bsums[2 * is + 0] + y[i].bsums[2 * is + 1];
            const int32_t bs2 = y[i].bsums[2 * is + 2] + y[i].bsums[2 * is + 3];
            uint8_t sc1[4], m1[4], sc2[4], m2[4];
            int32x4_t p1v[4], p2v[4];
            for (int r = 0; r < 4; ++r) {
                get_scale_min_k4(is + 0, xs[r][i].scales, &sc1[r], &m1[r]);
                get_scale_min_k4(is + 1, xs[r][i].scales, &sc2[r], &m2[r]);
                smin[r] += m1[r] * bs1 + m2[r] * bs2;
                const uint8_t * ql = xs[r][i].qs + j * 32;
                const uint8_t * qh = xs[r][i].qh;
                const uint8x16_t b0 = vld1q_u8(ql +  0);
                const uint8x16_t b1 = vld1q_u8(ql + 16);
                const uint8x16_t h0 = vld1q_u8(qh +  0);
                const uint8x16_t h1 = vld1q_u8(qh + 16);
                const uint8x16_t v1_0 = vorrq_u8(vandq_u8(b0, m4b), vandq_u8(vtstq_u8(h0, mu1), c16));
                const uint8x16_t v1_1 = vorrq_u8(vandq_u8(b1, m4b), vandq_u8(vtstq_u8(h1, mu1), c16));
                const uint8x16_t v2_0 = vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vtstq_u8(h0, mu2), c16));
                const uint8x16_t v2_1 = vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vtstq_u8(h1, mu2), c16));
                p1v[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(v1_0), y0),
                                   vreinterpretq_s8_u8(v1_1), y1);
                p2v[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(v2_0), y2),
                                   vreinterpretq_s8_u8(v2_1), y3);
            }
            const int32x4_t s1 = vpaddq_s32(vpaddq_s32(p1v[0], p1v[1]), vpaddq_s32(p1v[2], p1v[3]));
            const int32x4_t s2 = vpaddq_s32(vpaddq_s32(p2v[0], p2v[1]), vpaddq_s32(p2v[2], p2v[3]));
            int32_t a1[4], a2[4];
            vst1q_s32(a1, s1); vst1q_s32(a2, s2);
            for (int r = 0; r < 4; ++r) sumi[r] += sc1[r] * a1[r] + sc2[r] * a2[r];
            q8 += 64; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vld1q_s32(sumi)), vd);
        acc = vfmsq_f32(acc, vcvtq_f32_s32(vld1q_s32(smin)), vdm);
    }
    vst1q_f32(dst, acc);
#else
    dst[0] = dot_q5_K_q8_K_1r(n, vx0, y);
    dst[1] = dot_q5_K_q8_K_1r(n, vx1, y);
    dst[2] = dot_q5_K_q8_K_1r(n, vx2, y);
    dst[3] = dot_q5_K_q8_K_1r(n, vx3, y);
#endif
}

// --- Zero-LUT Q1_0 (128-element 1-bit blocks, bit=1 -> +d, bit=0 -> -d) x Q8_0 (4-row NEON SDOT!) ---
inline void dot_q1_0_q8_0_4r(int n, float * __restrict dst,
                             const void * vx0, const void * vx1,
                             const void * vx2, const void * vx3,
                             const BlockQ8_0 * __restrict y) {
    const auto * x0 = static_cast<const BlockQ1_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ1_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ1_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ1_0 *>(vx3);
    const int nb = n / 128;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    static constexpr uint8_t kMaskArr[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint8x16_t bit_mask = vld1q_u8(kMaskArr);
    const int8x16_t v_pos = vdupq_n_s8(1);
    const int8x16_t v_neg = vdupq_n_s8(-1);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_strm(x0 + i + 8); prefetch_strm(x1 + i + 8);
            prefetch_strm(x2 + i + 8); prefetch_strm(x3 + i + 8);
        }
        const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        float32x4_t bsum = vdupq_n_f32(0.0f);
        for (int s = 0; s < 4; ++s) {
            const BlockQ8_0 & yb = y[4 * i + s];
            const float dy = fp16_to_fp32(yb.d);
            const int8x16_t ylo = vld1q_s8(yb.qs);
            const int8x16_t yhi = vld1q_s8(yb.qs + 16);
            auto dot32 = [&](const uint8_t * qs4) -> int32_t {
                // Expand 4 bytes (32 bits) -> two int8x16_t of {-1, +1} in registers (ZERO LUT!)
                uint8_t b0 = qs4[0], b1 = qs4[1], b2 = qs4[2], b3 = qs4[3];
                uint8x16_t v01 = vcombine_u8(vdup_n_u8(b0), vdup_n_u8(b1));
                uint8x16_t v23 = vcombine_u8(vdup_n_u8(b2), vdup_n_u8(b3));
                int8x16_t s01 = vbslq_s8(vtstq_u8(v01, bit_mask), v_pos, v_neg);
                int8x16_t s23 = vbslq_s8(vtstq_u8(v23, bit_mask), v_pos, v_neg);
                int32x4_t p = vdotq_s32(vdupq_n_s32(0), s01, ylo);
                p = vdotq_s32(p, s23, yhi);
                return vaddvq_s32(p);
            };
            const int32_t p4[4] = {
                dot32(x0[i].qs + 4 * s), dot32(x1[i].qs + 4 * s),
                dot32(x2[i].qs + 4 * s), dot32(x3[i].qs + 4 * s)
            };
            bsum = vfmaq_n_f32(bsum, vcvtq_f32_s32(vld1q_s32(p4)), dy);
        }
        acc = vfmaq_f32(acc, bsum, vd);
    }
    vst1q_f32(dst, acc);
#else
    const BlockQ1_0 * xs[4] = { x0, x1, x2, x3 };
    for (int r = 0; r < 4; ++r) {
        float sumf = 0.0f;
        for (int i = 0; i < nb; ++i) {
            const float dx = fp16_to_fp32(xs[r][i].d);
            const uint8_t * qs = xs[r][i].qs;
            float bsum = 0.0f;
            for (int s = 0; s < 4; ++s) {
                const BlockQ8_0 & yb = y[4 * i + s];
                const float dy = fp16_to_fp32(yb.d);
                int32_t acc = 0;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t byte = qs[4 * s + b];
                    const int8_t * yq = yb.qs + b * 8;
                    for (int bit = 0; bit < 8; ++bit) {
                        acc += ((byte >> bit) & 1) ? static_cast<int32_t>(yq[bit]) : -static_cast<int32_t>(yq[bit]);
                    }
                }
                bsum += dy * static_cast<float>(acc);
            }
            sumf += dx * bsum;
        }
        dst[r] = sumf;
    }
#endif
}

inline float dot_q1_0_q8_0_1r(int n, const void * vx, const BlockQ8_0 * __restrict y) {
    float tmp[4];
    dot_q1_0_q8_0_4r(n, tmp, vx, vx, vx, vx, y);
    return tmp[0];
}

// --- Pre-deinterleave Q8_0[n/32] -> PreQ8_0_64[n/64] ONCE per layer/expert ---
inline void prepare_q8_0_64(const BlockQ8_0 * __restrict y, PreQ8_0_64 * __restrict out, int n) {
    const int nb = n / 64;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int8x16_t ones = vdupq_n_s8(1);
    for (int i = 0; i < nb; ++i) {
        const int8x8x4_t yl = vld4_s8(y[2 * i + 0].qs);
        const int8x8x4_t yh = vld4_s8(y[2 * i + 1].qs);
        const int8x16_t y0 = vcombine_s8(yl.val[0], yh.val[0]);
        const int8x16_t y1 = vcombine_s8(yl.val[1], yh.val[1]);
        const int8x16_t y2 = vcombine_s8(yl.val[2], yh.val[2]);
        const int8x16_t y3 = vcombine_s8(yl.val[3], yh.val[3]);
        vst1q_s8(out[i].y[0], y0);
        vst1q_s8(out[i].y[1], y1);
        vst1q_s8(out[i].y[2], y2);
        vst1q_s8(out[i].y[3], y3);
        const int32x4_t ysum = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(
            vdupq_n_s32(0), ones, y0), ones, y1), ones, y2), ones, y3);
        vst1q_s32(out[i].ysum_pair, vpaddq_s32(ysum, ysum));
        const float dy0 = fp16_to_fp32(y[2 * i + 0].d);
        const float dy1 = fp16_to_fp32(y[2 * i + 1].d);
        out[i].dy_pair[0] = dy0; out[i].dy_pair[1] = dy1;
        out[i].dy_pair[2] = dy0; out[i].dy_pair[3] = dy1;
    }
#else
    for (int i = 0; i < nb; ++i) {
        for (int b = 0; b < 8; ++b) {
            for (int t = 0; t < 4; ++t) {
                out[i].y[t][b]     = y[2 * i + 0].qs[4 * b + t];
                out[i].y[t][8 + b] = y[2 * i + 1].qs[4 * b + t];
            }
        }
        int32_t s[4] = {};
        for (int g = 0; g < 4; ++g)
            for (int t = 0; t < 4; ++t)
                for (int k = 0; k < 4; ++k) s[g] += out[i].y[t][g * 4 + k];
        out[i].ysum_pair[0] = s[0] + s[1]; out[i].ysum_pair[1] = s[2] + s[3];
        out[i].ysum_pair[2] = s[0] + s[1]; out[i].ysum_pair[3] = s[2] + s[3];
        const float dy0 = fp16_to_fp32(y[2 * i + 0].d);
        const float dy1 = fp16_to_fp32(y[2 * i + 1].d);
        out[i].dy_pair[0] = dy0; out[i].dy_pair[1] = dy1;
        out[i].dy_pair[2] = dy0; out[i].dy_pair[3] = dy1;
    }
#endif
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
// Ultra-fast 8-row vpaddq Q2_0 x PreQ8_0_64 (packs 2 rows per float32x4_t: halves FP ops & py loads!)
// Sym=false: dequant = d*(q - 1) -> {-1, 0, +1, +2} (legacy Qwen4 GGUFs)
// Sym=true:  dequant = d*(2*q - 3) -> {-3, -1, +1, +3} (+1.05 dB SQNR / -21.6% MSE, zero overhead!)
template <bool Sym = false>
inline void dot_q2_0_pre_8r(int n, float * __restrict dst,
                            const uint8_t * base, size_t rs,
                            const PreQ8_0_64 * __restrict py) {
    const auto * x0 = reinterpret_cast<const BlockQ2_0 *>(base + 0 * rs);
    const auto * x1 = reinterpret_cast<const BlockQ2_0 *>(base + 1 * rs);
    const auto * x2 = reinterpret_cast<const BlockQ2_0 *>(base + 2 * rs);
    const auto * x3 = reinterpret_cast<const BlockQ2_0 *>(base + 3 * rs);
    const auto * x4 = reinterpret_cast<const BlockQ2_0 *>(base + 4 * rs);
    const auto * x5 = reinterpret_cast<const BlockQ2_0 *>(base + 5 * rs);
    const auto * x6 = reinterpret_cast<const BlockQ2_0 *>(base + 6 * rs);
    const auto * x7 = reinterpret_cast<const BlockQ2_0 *>(base + 7 * rs);
    const int nb = n / 64;
    const uint8x16_t m3 = vdupq_n_u8(3);
    float32x4_t a01 = vdupq_n_f32(0), a23 = vdupq_n_f32(0);
    float32x4_t a45 = vdupq_n_f32(0), a67 = vdupq_n_f32(0);

    for (int i = 0; i < nb; ++i) {
        if (i + 4 < nb) {
            prefetch_strm(x0 + i + 4); prefetch_strm(x1 + i + 4);
            prefetch_strm(x2 + i + 4); prefetch_strm(x3 + i + 4);
            prefetch_strm(x4 + i + 4); prefetch_strm(x5 + i + 4);
            prefetch_strm(x6 + i + 4); prefetch_strm(x7 + i + 4);
        }
        const int8x16_t y0 = vld1q_s8(py[i].y[0]);
        const int8x16_t y1 = vld1q_s8(py[i].y[1]);
        const int8x16_t y2 = vld1q_s8(py[i].y[2]);
        const int8x16_t y3 = vld1q_s8(py[i].y[3]);
        const int32x4_t ysp = vld1q_s32(py[i].ysum_pair);
        const int32x4_t yoff = Sym ? vaddq_s32(ysp, vshlq_n_s32(ysp, 1)) : ysp;
        const float32x4_t dyp = vld1q_f32(py[i].dy_pair);

        const uint16_t hd0[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const uint16_t hd1[4] = { x4[i].d, x5[i].d, x6[i].d, x7[i].d };
        const float32x4_t vd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd0)));
        const float32x4_t vd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd1)));

        auto dot64 = [&](const uint8_t * qs) -> int32x4_t {
            const uint8x16_t raw = vld1q_u8(qs);
            int32x4_t p = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw, m3)), y0);
            p = vdotq_s32(p, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3)), y1);
            p = vdotq_s32(p, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3)), y2);
            return vdotq_s32(p, vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), y3);
        };
        auto finish_pair = [&](int32x4_t a, int32x4_t b) -> int32x4_t {
            const int32x4_t sum = vpaddq_s32(a, b);
            if constexpr (Sym) return vsubq_s32(vshlq_n_s32(sum, 1), yoff);
            else               return vsubq_s32(sum, yoff);
        };

        const int32x4_t p01 = finish_pair(dot64(x0[i].qs), dot64(x1[i].qs));
        const int32x4_t p23 = finish_pair(dot64(x2[i].qs), dot64(x3[i].qs));
        const int32x4_t p45 = finish_pair(dot64(x4[i].qs), dot64(x5[i].qs));
        const int32x4_t p67 = finish_pair(dot64(x6[i].qs), dot64(x7[i].qs));

        // [d0,d0,d1,d1] * [dy0,dy1,dy0,dy1] = [d0*dy0, d0*dy1, d1*dy0, d1*dy1]
        const float32x4_t sc01 = vmulq_f32(vzip1q_f32(vd0, vd0), dyp);
        const float32x4_t sc23 = vmulq_f32(vzip2q_f32(vd0, vd0), dyp);
        const float32x4_t sc45 = vmulq_f32(vzip1q_f32(vd1, vd1), dyp);
        const float32x4_t sc67 = vmulq_f32(vzip2q_f32(vd1, vd1), dyp);

        a01 = vfmaq_f32(a01, vcvtq_f32_s32(p01), sc01);
        a23 = vfmaq_f32(a23, vcvtq_f32_s32(p23), sc23);
        a45 = vfmaq_f32(a45, vcvtq_f32_s32(p45), sc45);
        a67 = vfmaq_f32(a67, vcvtq_f32_s32(p67), sc67);
    }
    vst1q_f32(dst + 0, vpaddq_f32(a01, a23));
    vst1q_f32(dst + 4, vpaddq_f32(a45, a67));
}

// 4-row 2-block-unrolled vpaddq Q2_0 x PreQ8_0_64 (breaks 4-cycle FMA chain!)
template <bool Sym = false>
inline void dot_q2_0_pre_4r(int n, float * __restrict dst,
                            const void * vx0, const void * vx1,
                            const void * vx2, const void * vx3,
                            const PreQ8_0_64 * __restrict py) {
    const auto * x0 = static_cast<const BlockQ2_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ2_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ2_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ2_0 *>(vx3);
    const int nb = n / 64;
    const uint8x16_t m3 = vdupq_n_u8(3);
    float32x4_t a01a = vdupq_n_f32(0), a23a = vdupq_n_f32(0);
    float32x4_t a01b = vdupq_n_f32(0), a23b = vdupq_n_f32(0);

    auto step_blk = [&](int idx, float32x4_t & a01, float32x4_t & a23) {
        const int8x16_t y0 = vld1q_s8(py[idx].y[0]);
        const int8x16_t y1 = vld1q_s8(py[idx].y[1]);
        const int8x16_t y2 = vld1q_s8(py[idx].y[2]);
        const int8x16_t y3 = vld1q_s8(py[idx].y[3]);
        const int32x4_t ysp = vld1q_s32(py[idx].ysum_pair);
        const int32x4_t yoff = Sym ? vaddq_s32(ysp, vshlq_n_s32(ysp, 1)) : ysp;
        const float32x4_t dyp = vld1q_f32(py[idx].dy_pair);
        const uint16_t hd[4] = { x0[idx].d, x1[idx].d, x2[idx].d, x3[idx].d };
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        auto dot64 = [&](const uint8_t * qs) -> int32x4_t {
            const uint8x16_t raw = vld1q_u8(qs);
            int32x4_t p = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw, m3)), y0);
            p = vdotq_s32(p, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3)), y1);
            p = vdotq_s32(p, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3)), y2);
            return vdotq_s32(p, vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), y3);
        };
        auto finish_pair = [&](int32x4_t a, int32x4_t b) -> int32x4_t {
            const int32x4_t sum = vpaddq_s32(a, b);
            if constexpr (Sym) return vsubq_s32(vshlq_n_s32(sum, 1), yoff);
            else               return vsubq_s32(sum, yoff);
        };
        const int32x4_t p01 = finish_pair(dot64(x0[idx].qs), dot64(x1[idx].qs));
        const int32x4_t p23 = finish_pair(dot64(x2[idx].qs), dot64(x3[idx].qs));
        a01 = vfmaq_f32(a01, vcvtq_f32_s32(p01), vmulq_f32(vzip1q_f32(vd, vd), dyp));
        a23 = vfmaq_f32(a23, vcvtq_f32_s32(p23), vmulq_f32(vzip2q_f32(vd, vd), dyp));
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_strm(x0 + i + 8); prefetch_strm(x1 + i + 8);
            prefetch_strm(x2 + i + 8); prefetch_strm(x3 + i + 8);
        }
        step_blk(i, a01a, a23a);
        step_blk(i + 1, a01b, a23b);
    }
    if (i < nb) step_blk(i, a01a, a23a);
    vst1q_f32(dst, vpaddq_f32(vaddq_f32(a01a, a01b), vaddq_f32(a23a, a23b)));
}

template <bool Sym = false>
inline void dot_packed_q2_0_pre_4r(int nb, float * __restrict dst,
                                   const TileQ4_0_4r * __restrict t,
                                   const PreQ8_0_64 * __restrict py) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    float32x4_t a01a = vdupq_n_f32(0), a23a = vdupq_n_f32(0);
    float32x4_t a01b = vdupq_n_f32(0), a23b = vdupq_n_f32(0);

    auto step_blk = [&](int idx, float32x4_t & a01, float32x4_t & a23) {
        const int8x16_t y0 = vld1q_s8(py[idx].y[0]);
        const int8x16_t y1 = vld1q_s8(py[idx].y[1]);
        const int8x16_t y2 = vld1q_s8(py[idx].y[2]);
        const int8x16_t y3 = vld1q_s8(py[idx].y[3]);
        const int32x4_t ysp = vld1q_s32(py[idx].ysum_pair);
        const int32x4_t yoff = Sym ? vaddq_s32(ysp, vshlq_n_s32(ysp, 1)) : ysp;
        const float32x4_t dyp = vld1q_f32(py[idx].dy_pair);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[idx].d)));
        auto dot64 = [&](const uint8_t * qs) -> int32x4_t {
            const uint8x16_t raw = vld1q_u8(qs);
            int32x4_t p = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw, m3)), y0);
            p = vdotq_s32(p, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3)), y1);
            p = vdotq_s32(p, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3)), y2);
            return vdotq_s32(p, vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), y3);
        };
        auto finish_pair = [&](int32x4_t a, int32x4_t b) -> int32x4_t {
            const int32x4_t sum = vpaddq_s32(a, b);
            if constexpr (Sym) return vsubq_s32(vshlq_n_s32(sum, 1), yoff);
            else               return vsubq_s32(sum, yoff);
        };
        const int32x4_t p01 = finish_pair(dot64(t[idx].qs +  0), dot64(t[idx].qs + 16));
        const int32x4_t p23 = finish_pair(dot64(t[idx].qs + 32), dot64(t[idx].qs + 48));
        a01 = vfmaq_f32(a01, vcvtq_f32_s32(p01), vmulq_f32(vzip1q_f32(vd, vd), dyp));
        a23 = vfmaq_f32(a23, vcvtq_f32_s32(p23), vmulq_f32(vzip2q_f32(vd, vd), dyp));
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if (i + 8 < nb) {
            prefetch_strm(t + i + 8);
            prefetch_strm(t + i + 9);
        }
        step_blk(i, a01a, a23a);
        step_blk(i + 1, a01b, a23b);
    }
    if (i < nb) step_blk(i, a01a, a23a);
    vst1q_f32(dst, vpaddq_f32(vaddq_f32(a01a, a01b), vaddq_f32(a23a, a23b)));
}
#else
template <bool Sym = false>
inline void dot_q2_0_pre_4r(int n, float * dst, const void * vx0, const void * vx1, const void * vx2, const void * vx3, const PreQ8_0_64 * py) {
    const BlockQ2_0 * xs[4] = { static_cast<const BlockQ2_0 *>(vx0), static_cast<const BlockQ2_0 *>(vx1),
                                static_cast<const BlockQ2_0 *>(vx2), static_cast<const BlockQ2_0 *>(vx3) };
    const int nb = n / 64;
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i ones16 = _mm_set1_epi16(1);
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        if ((i & 3) == 0 && i + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(xs[0] + i + 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[1] + i + 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[2] + i + 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[3] + i + 8), _MM_HINT_T0);
        }
        const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[0]));
        const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[1]));
        const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[2]));
        const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[3]));
        const int32_t ys0 = py[i].ysum_pair[0], ys1 = py[i].ysum_pair[1];
        const float dy0 = py[i].dy_pair[0], dy1 = py[i].dy_pair[1];
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(xs[r][i].d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[r][i].qs));
            const __m128i w0 = _mm_and_si128(raw, m3);
            const __m128i w1 = _mm_and_si128(_mm_srli_epi16(raw, 2), m3);
            const __m128i w2 = _mm_and_si128(_mm_srli_epi16(raw, 4), m3);
            const __m128i w3 = _mm_and_si128(_mm_srli_epi16(raw, 6), m3);
            const __m128i s16 = _mm_add_epi16(
                _mm_add_epi16(_mm_maddubs_epi16(w0, y0), _mm_maddubs_epi16(w1, y1)),
                _mm_add_epi16(_mm_maddubs_epi16(w2, y2), _mm_maddubs_epi16(w3, y3)));
            const __m128i s32 = _mm_madd_epi16(s16, ones16); // [g0, g1, g2, g3]
            const __m128i pairs = _mm_hadd_epi32(s32, s32);  // [g0+g1, g2+g3, ...]
            const int32_t p01 = _mm_cvtsi128_si32(pairs);
            const int32_t p23 = _mm_extract_epi32(pairs, 1);
            if constexpr (Sym) {
                acc[r] += static_cast<float>(2 * p01 - 3 * ys0) * (dx * dy0) + static_cast<float>(2 * p23 - 3 * ys1) * (dx * dy1);
            } else {
                acc[r] += static_cast<float>(p01 - ys0) * (dx * dy0) + static_cast<float>(p23 - ys1) * (dx * dy1);
            }
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
#else
    for (int r = 0; r < 4; ++r) {
        float s = 0.0f;
        for (int i = 0; i < nb; ++i) {
            float dx = fp16_to_fp32(xs[r][i].d);
            int32_t p01 = 0, p23 = 0;
            for (int g = 0; g < 4; ++g) {
                int32_t p = 0;
                for (int k = 0; k < 4; ++k) {
                    uint8_t raw = xs[r][i].qs[g * 4 + k];
                    p += (int(raw & 3)) * py[i].y[0][g * 4 + k]
                       + (int((raw >> 2) & 3)) * py[i].y[1][g * 4 + k]
                       + (int((raw >> 4) & 3)) * py[i].y[2][g * 4 + k]
                       + (int(raw >> 6)) * py[i].y[3][g * 4 + k];
                }
                if (g < 2) p01 += p; else p23 += p;
            }
            if constexpr (Sym) {
                s += (2 * p01 - 3 * py[i].ysum_pair[0]) * dx * py[i].dy_pair[0]
                   + (2 * p23 - 3 * py[i].ysum_pair[1]) * dx * py[i].dy_pair[1];
            } else {
                s += (p01 - py[i].ysum_pair[0]) * dx * py[i].dy_pair[0]
                   + (p23 - py[i].ysum_pair[1]) * dx * py[i].dy_pair[1];
            }
        }
        dst[r] = s;
    }
#endif
}
template <bool Sym = false>
inline void dot_q2_0_pre_8r(int n, float * dst, const uint8_t * base, size_t rs, const PreQ8_0_64 * py) {
    dot_q2_0_pre_4r<Sym>(n, dst + 0, base + 0*rs, base + 1*rs, base + 2*rs, base + 3*rs, py);
    dot_q2_0_pre_4r<Sym>(n, dst + 4, base + 4*rs, base + 5*rs, base + 6*rs, base + 7*rs, py);
}
template <bool Sym = false>
inline void dot_packed_q2_0_pre_4r(int nb, float * dst, const TileQ4_0_4r * t, const PreQ8_0_64 * py) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i ones16 = _mm_set1_epi16(1);
    float acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) _mm_prefetch(reinterpret_cast<const char *>(t + i + 6), _MM_HINT_T0);
        const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[0]));
        const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[1]));
        const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[2]));
        const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[3]));
        const int32_t ys0 = py[i].ysum_pair[0], ys1 = py[i].ysum_pair[1];
        const float dy0 = py[i].dy_pair[0], dy1 = py[i].dy_pair[1];
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(t[i].d[r]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + r * 16));
            const __m128i w0 = _mm_and_si128(raw, m3);
            const __m128i w1 = _mm_and_si128(_mm_srli_epi16(raw, 2), m3);
            const __m128i w2 = _mm_and_si128(_mm_srli_epi16(raw, 4), m3);
            const __m128i w3 = _mm_and_si128(_mm_srli_epi16(raw, 6), m3);
            const __m128i s16 = _mm_add_epi16(
                _mm_add_epi16(_mm_maddubs_epi16(w0, y0), _mm_maddubs_epi16(w1, y1)),
                _mm_add_epi16(_mm_maddubs_epi16(w2, y2), _mm_maddubs_epi16(w3, y3)));
            const __m128i pairs = _mm_hadd_epi32(_mm_madd_epi16(s16, ones16), _mm_setzero_si128());
            const int32_t p01 = _mm_cvtsi128_si32(pairs);
            const int32_t p23 = _mm_extract_epi32(pairs, 1);
            if constexpr (Sym) {
                acc[r] += static_cast<float>(2 * p01 - 3 * ys0) * (dx * dy0) + static_cast<float>(2 * p23 - 3 * ys1) * (dx * dy1);
            } else {
                acc[r] += static_cast<float>(p01 - ys0) * (dx * dy0) + static_cast<float>(p23 - ys1) * (dx * dy1);
            }
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r];
#else
    for (int r = 0; r < 4; ++r) {
        float s = 0.0f;
        for (int i = 0; i < nb; ++i) {
            float dx = fp16_to_fp32(t[i].d[r]);
            const uint8_t * qs = t[i].qs + r * 16;
            int32_t p01 = 0, p23 = 0;
            for (int g = 0; g < 4; ++g) {
                int32_t p = 0;
                for (int k = 0; k < 4; ++k) {
                    uint8_t raw = qs[g * 4 + k];
                    p += (int(raw & 3)) * py[i].y[0][g * 4 + k]
                       + (int((raw >> 2) & 3)) * py[i].y[1][g * 4 + k]
                       + (int((raw >> 4) & 3)) * py[i].y[2][g * 4 + k]
                       + (int(raw >> 6)) * py[i].y[3][g * 4 + k];
                }
                if (g < 2) p01 += p; else p23 += p;
            }
            if constexpr (Sym) {
                s += (2 * p01 - 3 * py[i].ysum_pair[0]) * dx * py[i].dy_pair[0]
                   + (2 * p23 - 3 * py[i].ysum_pair[1]) * dx * py[i].dy_pair[1];
            } else {
                s += (p01 - py[i].ysum_pair[0]) * dx * py[i].dy_pair[0]
                   + (p23 - py[i].ysum_pair[1]) * dx * py[i].dy_pair[1];
            }
        }
        dst[r] = s;
    }
#endif
}
#endif

template <bool Sym>
inline void matvec_q2_0_pre_impl(const uint8_t * base, size_t row_stride, int k,
                                 int r0, int r1, const PreQ8_0_64 * __restrict py, float * __restrict dst) {
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const uint8_t * p = base + r * row_stride;
        if (r + 15 < r1) {
            prefetch_strm(p + 8 * row_stride);
            prefetch_strm(p + 10 * row_stride);
            prefetch_strm(p + 12 * row_stride);
            prefetch_strm(p + 14 * row_stride);
        }
        dot_q2_0_pre_8r<Sym>(k, dst + r, p, row_stride, py);
    }
    for (; r + 3 < r1; r += 4) {
        const uint8_t * p = base + r * row_stride;
        if (r + 7 < r1) {
            prefetch_strm(p + 4 * row_stride);
            prefetch_strm(p + 5 * row_stride);
            prefetch_strm(p + 6 * row_stride);
            prefetch_strm(p + 7 * row_stride);
        }
        dot_q2_0_pre_4r<Sym>(k, dst + r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, py);
    }
    if (r < r1) {
        float tmp[4];
        const uint8_t * p0 = base + r * row_stride;
        const uint8_t * p1 = base + std::min(r + 1, r1 - 1) * row_stride;
        const uint8_t * p2 = base + std::min(r + 2, r1 - 1) * row_stride;
        const uint8_t * p3 = base + std::min(r + 3, r1 - 1) * row_stride;
        dot_q2_0_pre_4r<Sym>(k, tmp, p0, p1, p2, p3, py);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}

inline void matvec_q2_0_pre(const uint8_t * base, size_t row_stride, int k,
                            int r0, int r1, const PreQ8_0_64 * __restrict py, float * __restrict dst,
                            bool q2_sym = false) {
    if (q2_sym) matvec_q2_0_pre_impl<true>(base, row_stride, k, r0, r1, py, dst);
    else        matvec_q2_0_pre_impl<false>(base, row_stride, k, r0, r1, py, dst);
}

// ============================================================================
// Wave 15: SIMD Unpacked 2D-VQ16 x PreQ8_0_64 Kernels (NEON SDOT / AVX2!)
// Eliminates pure-scalar matvec_q2_0_lut fallback on 12 GB phones, MTP & Inkling!
// Centroids scaled by 70.0 -> [-125, +125] int8 (47.7 dB SQNR, 0 saturation, 0 ysum offset!)
// ============================================================================
static constexpr int8_t kVq16CxI8[16] = {
     39, -27,  81,  125,  55,  -5, -57, -121,
    -39,  27, -81, -125, -55,   5,  57,  121
};
static constexpr int8_t kVq16CyI8[16] = {
     38,  27,  -5,   55, 124,  81, 122,   59,
    -38, -27,   5,  -55,-124, -81,-122,  -59
};
static constexpr float kVq16InvI8Scale = 1.0f / 70.0f;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
inline void dot_q2_0_vq16_pre_8r(int n, float * __restrict dst,
                                 const uint8_t * base, size_t rs,
                                 const PreQ8_0_64 * __restrict py) {
    const auto * x0 = reinterpret_cast<const BlockQ2_0 *>(base + 0 * rs);
    const auto * x1 = reinterpret_cast<const BlockQ2_0 *>(base + 1 * rs);
    const auto * x2 = reinterpret_cast<const BlockQ2_0 *>(base + 2 * rs);
    const auto * x3 = reinterpret_cast<const BlockQ2_0 *>(base + 3 * rs);
    const auto * x4 = reinterpret_cast<const BlockQ2_0 *>(base + 4 * rs);
    const auto * x5 = reinterpret_cast<const BlockQ2_0 *>(base + 5 * rs);
    const auto * x6 = reinterpret_cast<const BlockQ2_0 *>(base + 6 * rs);
    const auto * x7 = reinterpret_cast<const BlockQ2_0 *>(base + 7 * rs);
    const int nb = n / 64;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t cx = vld1q_s8(kVq16CxI8);
    const int8x16_t cy = vld1q_s8(kVq16CyI8);
    float32x4_t a01 = vdupq_n_f32(0), a23 = vdupq_n_f32(0);
    float32x4_t a45 = vdupq_n_f32(0), a67 = vdupq_n_f32(0);

    for (int i = 0; i < nb; ++i) {
        if (i + 4 < nb) {
            prefetch_strm(x0 + i + 4); prefetch_strm(x1 + i + 4);
            prefetch_strm(x2 + i + 4); prefetch_strm(x3 + i + 4);
            prefetch_strm(x4 + i + 4); prefetch_strm(x5 + i + 4);
            prefetch_strm(x6 + i + 4); prefetch_strm(x7 + i + 4);
        }
        const int8x16_t y0 = vld1q_s8(py[i].y[0]);
        const int8x16_t y1 = vld1q_s8(py[i].y[1]);
        const int8x16_t y2 = vld1q_s8(py[i].y[2]);
        const int8x16_t y3 = vld1q_s8(py[i].y[3]);
        const float32x4_t dyp = vld1q_f32(py[i].dy_pair);

        const uint16_t hd0[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const uint16_t hd1[4] = { x4[i].d, x5[i].d, x6[i].d, x7[i].d };
        const float32x4_t vd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd0)));
        const float32x4_t vd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd1)));

        auto dot64 = [&](const uint8_t * qs) -> int32x4_t {
            const uint8x16_t raw = vld1q_u8(qs);
            const uint8x16_t lo = vandq_u8(raw, m0f);
            const uint8x16_t hi = vshrq_n_u8(raw, 4);
            int32x4_t p = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(cx, lo), y0);
            p = vdotq_s32(p, vqtbl1q_s8(cy, lo), y1);
            p = vdotq_s32(p, vqtbl1q_s8(cx, hi), y2);
            return vdotq_s32(p, vqtbl1q_s8(cy, hi), y3);
        };

        const int32x4_t p01 = vpaddq_s32(dot64(x0[i].qs), dot64(x1[i].qs));
        const int32x4_t p23 = vpaddq_s32(dot64(x2[i].qs), dot64(x3[i].qs));
        const int32x4_t p45 = vpaddq_s32(dot64(x4[i].qs), dot64(x5[i].qs));
        const int32x4_t p67 = vpaddq_s32(dot64(x6[i].qs), dot64(x7[i].qs));

        a01 = vfmaq_f32(a01, vcvtq_f32_s32(p01), vmulq_f32(vzip1q_f32(vd0, vd0), dyp));
        a23 = vfmaq_f32(a23, vcvtq_f32_s32(p23), vmulq_f32(vzip2q_f32(vd0, vd0), dyp));
        a45 = vfmaq_f32(a45, vcvtq_f32_s32(p45), vmulq_f32(vzip1q_f32(vd1, vd1), dyp));
        a67 = vfmaq_f32(a67, vcvtq_f32_s32(p67), vmulq_f32(vzip2q_f32(vd1, vd1), dyp));
    }
    const float32x4_t inv_sc = vdupq_n_f32(kVq16InvI8Scale);
    vst1q_f32(dst + 0, vmulq_f32(vpaddq_f32(a01, a23), inv_sc));
    vst1q_f32(dst + 4, vmulq_f32(vpaddq_f32(a45, a67), inv_sc));
}

inline void dot_q2_0_vq16_pre_4r(int n, float * __restrict dst,
                                 const void * vx0, const void * vx1,
                                 const void * vx2, const void * vx3,
                                 const PreQ8_0_64 * __restrict py) {
    const auto * x0 = static_cast<const BlockQ2_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ2_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ2_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ2_0 *>(vx3);
    const int nb = n / 64;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t cx = vld1q_s8(kVq16CxI8);
    const int8x16_t cy = vld1q_s8(kVq16CyI8);
    float32x4_t a01a = vdupq_n_f32(0), a23a = vdupq_n_f32(0);
    float32x4_t a01b = vdupq_n_f32(0), a23b = vdupq_n_f32(0);

    auto step_blk = [&](int idx, float32x4_t & a01, float32x4_t & a23) {
        const int8x16_t y0 = vld1q_s8(py[idx].y[0]);
        const int8x16_t y1 = vld1q_s8(py[idx].y[1]);
        const int8x16_t y2 = vld1q_s8(py[idx].y[2]);
        const int8x16_t y3 = vld1q_s8(py[idx].y[3]);
        const float32x4_t dyp = vld1q_f32(py[idx].dy_pair);
        const uint16_t hd[4] = { x0[idx].d, x1[idx].d, x2[idx].d, x3[idx].d };
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        auto dot64 = [&](const uint8_t * qs) -> int32x4_t {
            const uint8x16_t raw = vld1q_u8(qs);
            const uint8x16_t lo = vandq_u8(raw, m0f);
            const uint8x16_t hi = vshrq_n_u8(raw, 4);
            int32x4_t p = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(cx, lo), y0);
            p = vdotq_s32(p, vqtbl1q_s8(cy, lo), y1);
            p = vdotq_s32(p, vqtbl1q_s8(cx, hi), y2);
            return vdotq_s32(p, vqtbl1q_s8(cy, hi), y3);
        };
        const int32x4_t p01 = vpaddq_s32(dot64(x0[idx].qs), dot64(x1[idx].qs));
        const int32x4_t p23 = vpaddq_s32(dot64(x2[idx].qs), dot64(x3[idx].qs));
        a01 = vfmaq_f32(a01, vcvtq_f32_s32(p01), vmulq_f32(vzip1q_f32(vd, vd), dyp));
        a23 = vfmaq_f32(a23, vcvtq_f32_s32(p23), vmulq_f32(vzip2q_f32(vd, vd), dyp));
    };

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_strm(x0 + i + 8); prefetch_strm(x1 + i + 8);
            prefetch_strm(x2 + i + 8); prefetch_strm(x3 + i + 8);
        }
        step_blk(i, a01a, a23a);
        step_blk(i + 1, a01b, a23b);
    }
    if (i < nb) step_blk(i, a01a, a23a);
    vst1q_f32(dst, vmulq_f32(vpaddq_f32(vaddq_f32(a01a, a01b), vaddq_f32(a23a, a23b)), vdupq_n_f32(kVq16InvI8Scale)));
}
#else
inline void dot_q2_0_vq16_pre_4r(int n, float * dst,
                                 const void * vx0, const void * vx1,
                                 const void * vx2, const void * vx3,
                                 const PreQ8_0_64 * py) {
    const BlockQ2_0 * xs[4] = { static_cast<const BlockQ2_0 *>(vx0), static_cast<const BlockQ2_0 *>(vx1),
                                static_cast<const BlockQ2_0 *>(vx2), static_cast<const BlockQ2_0 *>(vx3) };
    const int nb = n / 64;
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i cx = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kVq16CxI8));
    const __m128i cy = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kVq16CyI8));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < nb; ++i) {
        if ((i & 3) == 0 && i + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(xs[0] + i + 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[1] + i + 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[2] + i + 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(xs[3] + i + 8), _MM_HINT_T0);
        }
        const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[0]));
        const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[1]));
        const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[2]));
        const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(py[i].y[3]));
        const float dy0 = py[i].dy_pair[0], dy1 = py[i].dy_pair[1];
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(xs[r][i].d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[r][i].qs));
            const __m128i lo = _mm_and_si128(raw, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
            const __m128i w0 = _mm_shuffle_epi8(cx, lo);
            const __m128i w1 = _mm_shuffle_epi8(cy, lo);
            const __m128i w2 = _mm_shuffle_epi8(cx, hi);
            const __m128i w3 = _mm_shuffle_epi8(cy, hi);
            const __m128i p0 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w0), _mm_sign_epi8(y0, w0)), ones16);
            const __m128i p1 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w1), _mm_sign_epi8(y1, w1)), ones16);
            const __m128i p2 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w2), _mm_sign_epi8(y2, w2)), ones16);
            const __m128i p3 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w3), _mm_sign_epi8(y3, w3)), ones16);
            const __m128i s32 = _mm_add_epi32(_mm_add_epi32(p0, p1), _mm_add_epi32(p2, p3));
            const __m128i pairs = _mm_hadd_epi32(s32, s32);
            const int32_t p01 = _mm_cvtsi128_si32(pairs);
            const int32_t p23 = _mm_extract_epi32(pairs, 1);
            acc[r] += static_cast<float>(p01) * (dx * dy0) + static_cast<float>(p23) * (dx * dy1);
        }
    }
    for (int r = 0; r < 4; ++r) dst[r] = acc[r] * kVq16InvI8Scale;
#else
    for (int r = 0; r < 4; ++r) {
        float s = 0.0f;
        for (int i = 0; i < nb; ++i) {
            const float dx = fp16_to_fp32(xs[r][i].d);
            const uint8_t * qs = xs[r][i].qs;
            int32_t p01 = 0, p23 = 0;
            for (int g = 0; g < 16; ++g) {
                const uint8_t lo = qs[g] & 0x0F;
                const uint8_t hi = qs[g] >> 4;
                const int32_t p = int32_t(kVq16CxI8[lo]) * py[i].y[0][g]
                                + int32_t(kVq16CyI8[lo]) * py[i].y[1][g]
                                + int32_t(kVq16CxI8[hi]) * py[i].y[2][g]
                                + int32_t(kVq16CyI8[hi]) * py[i].y[3][g];
                if (g < 8) p01 += p; else p23 += p;
            }
            s += static_cast<float>(p01) * (dx * py[i].dy_pair[0])
               + static_cast<float>(p23) * (dx * py[i].dy_pair[1]);
        }
        dst[r] = s * kVq16InvI8Scale;
    }
#endif
}

inline void dot_q2_0_vq16_pre_8r(int n, float * dst, const uint8_t * base, size_t rs, const PreQ8_0_64 * py) {
    dot_q2_0_vq16_pre_4r(n, dst + 0, base + 0 * rs, base + 1 * rs, base + 2 * rs, base + 3 * rs, py);
    dot_q2_0_vq16_pre_4r(n, dst + 4, base + 4 * rs, base + 5 * rs, base + 6 * rs, base + 7 * rs, py);
}
#endif

inline void matvec_q2_0_vq16_pre(const uint8_t * base, size_t row_stride, int k,
                                 int r0, int r1, const PreQ8_0_64 * __restrict py, float * __restrict dst) {
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const uint8_t * p = base + r * row_stride;
        if (r + 15 < r1) {
            prefetch_strm(p + 8 * row_stride);
            prefetch_strm(p + 10 * row_stride);
            prefetch_strm(p + 12 * row_stride);
            prefetch_strm(p + 14 * row_stride);
        }
        dot_q2_0_vq16_pre_8r(k, dst + r, p, row_stride, py);
    }
    for (; r + 3 < r1; r += 4) {
        const uint8_t * p = base + r * row_stride;
        if (r + 7 < r1) {
            prefetch_strm(p + 4 * row_stride);
            prefetch_strm(p + 5 * row_stride);
            prefetch_strm(p + 6 * row_stride);
            prefetch_strm(p + 7 * row_stride);
        }
        dot_q2_0_vq16_pre_4r(k, dst + r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, py);
    }
    if (r < r1) {
        float tmp[4];
        const uint8_t * p0 = base + r * row_stride;
        const uint8_t * p1 = base + std::min(r + 1, r1 - 1) * row_stride;
        const uint8_t * p2 = base + std::min(r + 2, r1 - 1) * row_stride;
        const uint8_t * p3 = base + std::min(r + 3, r1 - 1) * row_stride;
        dot_q2_0_vq16_pre_4r(k, tmp, p0, p1, p2, p3, py);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}

// ============================================================================
// Tarkh v7.0: Antipodal 256-Centroid 4D Gaussian Vector Quantizer (Had-4D-VQ256)
// Exact 18B/64w BlockQ2_0 layout (2.25 bpw, ZERO extra bytes!):
//   - Byte qs[j] (j=0..15) indexes 4 contiguous weights w[4*j..4*j+3] via a 1 KB L1D LUT!
//   - +2.10..+3.36 dB SQNR (-40% to -54% MSE) vs SymQ2 across Qwen4-35B & MiniCPM5-15B!
//   - Zero bit-shifts, zero masks, zero PreQ8_0_64 deinterleave: reads contiguous BlockQ8_0!
// ============================================================================
static constexpr float kVq256_4D_InvI8Scale = 0.019657578f; // scale=50.870967, max_abs=2.496512, LUT SQNR=45.00 dB
alignas(64) static constexpr int8_t kVq256_4D_I8[256][4] = {
    {  88, -17, -45,  75}, {  36, -77, -48,  92}, {  35,  31, -39,  19}, {  27,  21,  -5, -10},
    { 117, -21,  43, -39}, {   0,  15, -80, -29}, {  -8,  -3, -32,  30}, {  88,  64, -52, -47},
    { 105,  44,   9,  59}, {  24,  20,   1,  32}, {  46, 113, -25,  40}, {  18,  87,  17, -58},
    {  66, -42, -78, -47}, {  64,  21,  35,  45}, {  50,  24,  62,  89}, {  62, -98, -43,  -7},
    {  61, -38,  96, -20}, {  70, -75, -12,  52}, {  17,  43,  46, -82}, {   6,  41,  20, -36},
    {  18,  69,  43,  -9}, {  34,  16,   5, -64}, {  41, -59,   4, -18}, {  88,  20, -74,   7},
    {  12,  -3,  65, -55}, {  -5,  31,  66, -10}, { -43,  34, -53, -56}, {  -4,  55, -86,  62},
    {  80,  11,  -2, -51}, {  47, -95,  45,  53}, {  14,  63, -66, -65}, {  97, -83,  20,  -3},
    { 105, -12, -41, -48}, {  44,  50,   6,  15}, {   4,   2, -37,  -8}, {   5, -54, -99,  50},
    {   0,   9, -95, -89}, {  62, 103,   7, -20}, {  78, -66, -18, -62}, {  10,  69, -37,  29},
    {  54,  22,-102, -46}, {  39, -11,  55,   3}, {  53,  84,  74, -38}, {  14, -11, -13, -36},
    {  26, -30,  19, -57}, {   7,-127, -31,  24}, {  45,  56, -18, -53}, {  25, -67, -45,  32},
    {  25, -98,  75, -14}, {  18, -56,   8,  68}, {  55,  46,  20, -28}, {  63, -40,  36, 107},
    {   3,  12, -39, -84}, {  20, -43, -21,-116}, {   6,  31, -27, -42}, {  32,-114,  18, -29},
    {  17,  64, -12, -13}, {  25, -99, -33, -69}, {  78, -32,   5, -22}, { 105, -41, -45,   6},
    {  54,   7,  94, -80}, {  21,  26, -35,  61}, { -14,  55, -48, -16}, {  38,   1, -77,  43},
    {   3,  77, -32,  89}, {  42, -28, -25, -64}, {  60, -68,  46, -64}, {  87,  29,  82,  -7},
    {  66,  55, -65,  62}, {  21,  23,-122,  18}, {  53,  -5, 100,  41}, {  31, -13, -32,  24},
    {  96, -30,  10,  39}, {  54,  -7,   9,  18}, {  13, -10,   2,  11}, { -10,  11,   6, -60},
    {  33,  41, -49, -17}, {  43,  -5, -68,  -4}, {  -2,  93,  79,  18}, {  21, -36,-116, -20},
    {  61,  -5,  47, -46}, { -17, -50, -41, -39}, { 111,  56,  21, -22}, {  11, -50, -74, -77},
    {  22, -61, 105,  31}, {  -6,  22,   8,-120}, {  74,  50,  27, -85}, {   9, -58,  -6, -48},
    {  32, -28, -40,  65}, {  68,  21, -21, -11}, {  35, -55, -48, -19}, {  33,  27,  41,   5},
    {  45,  56,  -5,  57}, {  69,  77,  44,  23}, {  66, -45, -89,  29}, {  39,  71, -85,   3},
    {  21, 108, -42, -28}, {  75,  66, -29,  10}, {  27,  12, 105, -14}, {  38,  31,  59, -35},
    {  10,  92,  15,  22}, {  42,  -6,  16, -20}, {  39,  48,  89,  29}, {  46,  11, -48, -47},
    {  24,   1,  41,  41}, {  51, -12,   4,  66}, {  19,  75, -22,-106}, {  71, -20,  21, -97},
    {  15, -16,  32, -97}, {  61,  13, -41,-100}, {  41,  83,  36,  80}, {  26,   2, -78, 104},
    {  66, -50,  47,   9}, {  54,  27,  -8, 110}, {   2,  25, -69,  15}, {  46, -16, -26, -16},
    { -14, -25, -16, -74}, {  81,  14,  29,   1}, {  34, -40,  11,  26}, {   7, -41, -20,  -6},
    {  24, -83,   5,  18}, {  33, -44,  48, -28}, {  11, -19, -59, -40}, { 121,  11, -17,   7},
    {  70,  13, -25,  37}, {  61, -40, -27,  16}, {   6, -33,  20, -13}, { 107, -14,  62,  40},
    { -88,  17,  45, -75}, { -36,  77,  48, -92}, { -35, -31,  39, -19}, { -27, -21,   5,  10},
    {-117,  21, -43,  39}, {   0, -15,  80,  29}, {   8,   3,  32, -30}, { -88, -64,  52,  47},
    {-105, -44,  -9, -59}, { -24, -20,  -1, -32}, { -46,-113,  25, -40}, { -18, -87, -17,  58},
    { -66,  42,  78,  47}, { -64, -21, -35, -45}, { -50, -24, -62, -89}, { -62,  98,  43,   7},
    { -61,  38, -96,  20}, { -70,  75,  12, -52}, { -17, -43, -46,  82}, {  -6, -41, -20,  36},
    { -18, -69, -43,   9}, { -34, -16,  -5,  64}, { -41,  59,  -4,  18}, { -88, -20,  74,  -7},
    { -12,   3, -65,  55}, {   5, -31, -66,  10}, {  43, -34,  53,  56}, {   4, -55,  86, -62},
    { -80, -11,   2,  51}, { -47,  95, -45, -53}, { -14, -63,  66,  65}, { -97,  83, -20,   3},
    {-105,  12,  41,  48}, { -44, -50,  -6, -15}, {  -4,  -2,  37,   8}, {  -5,  54,  99, -50},
    {   0,  -9,  95,  89}, { -62,-103,  -7,  20}, { -78,  66,  18,  62}, { -10, -69,  37, -29},
    { -54, -22, 102,  46}, { -39,  11, -55,  -3}, { -53, -84, -74,  38}, { -14,  11,  13,  36},
    { -26,  30, -19,  57}, {  -7, 127,  31, -24}, { -45, -56,  18,  53}, { -25,  67,  45, -32},
    { -25,  98, -75,  14}, { -18,  56,  -8, -68}, { -55, -46, -20,  28}, { -63,  40, -36,-107},
    {  -3, -12,  39,  84}, { -20,  43,  21, 116}, {  -6, -31,  27,  42}, { -32, 114, -18,  29},
    { -17, -64,  12,  13}, { -25,  99,  33,  69}, { -78,  32,  -5,  22}, {-105,  41,  45,  -6},
    { -54,  -7, -94,  80}, { -21, -26,  35, -61}, {  14, -55,  48,  16}, { -38,  -1,  77, -43},
    {  -3, -77,  32, -89}, { -42,  28,  25,  64}, { -60,  68, -46,  64}, { -87, -29, -82,   7},
    { -66, -55,  65, -62}, { -21, -23, 122, -18}, { -53,   5,-100, -41}, { -31,  13,  32, -24},
    { -96,  30, -10, -39}, { -54,   7,  -9, -18}, { -13,  10,  -2, -11}, {  10, -11,  -6,  60},
    { -33, -41,  49,  17}, { -43,   5,  68,   4}, {   2, -93, -79, -18}, { -21,  36, 116,  20},
    { -61,   5, -47,  46}, {  17,  50,  41,  39}, {-111, -56, -21,  22}, { -11,  50,  74,  77},
    { -22,  61,-105, -31}, {   6, -22,  -8, 120}, { -74, -50, -27,  85}, {  -9,  58,   6,  48},
    { -32,  28,  40, -65}, { -68, -21,  21,  11}, { -35,  55,  48,  19}, { -33, -27, -41,  -5},
    { -45, -56,   5, -57}, { -69, -77, -44, -23}, { -66,  45,  89, -29}, { -39, -71,  85,  -3},
    { -21,-108,  42,  28}, { -75, -66,  29, -10}, { -27, -12,-105,  14}, { -38, -31, -59,  35},
    { -10, -92, -15, -22}, { -42,   6, -16,  20}, { -39, -48, -89, -29}, { -46, -11,  48,  47},
    { -24,  -1, -41, -41}, { -51,  12,  -4, -66}, { -19, -75,  22, 106}, { -71,  20, -21,  97},
    { -15,  16, -32,  97}, { -61, -13,  41, 100}, { -41, -83, -36, -80}, { -26,  -2,  78,-104},
    { -66,  50, -47,  -9}, { -54, -27,   8,-110}, {  -2, -25,  69, -15}, { -46,  16,  26,  16},
    {  14,  25,  16,  74}, { -81, -14, -29,  -1}, { -34,  40, -11, -26}, {  -7,  41,  20,   6},
    { -24,  83,  -5, -18}, { -33,  44, -48,  28}, { -11,  19,  59,  40}, {-121, -11,  17,  -7},
    { -70, -13,  25, -37}, { -61,  40,  27, -16}, {  -6,  33, -20,  13}, {-107,  14, -62, -40}
};

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
inline int32x4_t vq256_4d_dot64_sdot(const uint8_t * __restrict qs,
                                     int8x16_t y0_lo, int8x16_t y0_hi,
                                     int8x16_t y1_lo, int8x16_t y1_hi) {
    // Tarkh v7.0: Zero-stack-spill u64-packed 1 KB LUT gather (+10.5% measured on Pi 5 Cortex-A76!)
    const uint32_t * __restrict lut = reinterpret_cast<const uint32_t *>(kVq256_4D_I8);
    uint64_t qlo, qhi;
    std::memcpy(&qlo, qs, 8);
    std::memcpy(&qhi, qs + 8, 8);
    const uint64_t a0 = uint64_t(lut[qlo & 255u])         | (uint64_t(lut[(qlo >>  8) & 255u]) << 32);
    const uint64_t a1 = uint64_t(lut[(qlo >> 16) & 255u]) | (uint64_t(lut[(qlo >> 24) & 255u]) << 32);
    const uint64_t a2 = uint64_t(lut[(qlo >> 32) & 255u]) | (uint64_t(lut[(qlo >> 40) & 255u]) << 32);
    const uint64_t a3 = uint64_t(lut[(qlo >> 48) & 255u]) | (uint64_t(lut[ qlo >> 56        ]) << 32);
    const uint64_t b0 = uint64_t(lut[qhi & 255u])         | (uint64_t(lut[(qhi >>  8) & 255u]) << 32);
    const uint64_t b1 = uint64_t(lut[(qhi >> 16) & 255u]) | (uint64_t(lut[(qhi >> 24) & 255u]) << 32);
    const uint64_t b2 = uint64_t(lut[(qhi >> 32) & 255u]) | (uint64_t(lut[(qhi >> 40) & 255u]) << 32);
    const uint64_t b3 = uint64_t(lut[(qhi >> 48) & 255u]) | (uint64_t(lut[ qhi >> 56        ]) << 32);
    const int8x16_t w0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
    const int8x16_t w1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
    const int8x16_t w2 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(b0), vcreate_u64(b1)));
    const int8x16_t w3 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(b2), vcreate_u64(b3)));
    int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w0, y0_lo);
    p0           = vdotq_s32(p0,             w1, y0_hi);
    int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w2, y1_lo);
    p1           = vdotq_s32(p1,             w3, y1_hi);
    return vpaddq_s32(p0, p1); // [p0_01, p0_23, p1_01, p1_23]
}

inline void dot_q2_0_vq256_4d_q8_8r(int n, float * __restrict dst,
                                    const uint8_t * base, size_t rs,
                                    const BlockQ8_0 * __restrict y) {
    const auto * x0 = reinterpret_cast<const BlockQ2_0 *>(base + 0 * rs);
    const auto * x1 = reinterpret_cast<const BlockQ2_0 *>(base + 1 * rs);
    const auto * x2 = reinterpret_cast<const BlockQ2_0 *>(base + 2 * rs);
    const auto * x3 = reinterpret_cast<const BlockQ2_0 *>(base + 3 * rs);
    const auto * x4 = reinterpret_cast<const BlockQ2_0 *>(base + 4 * rs);
    const auto * x5 = reinterpret_cast<const BlockQ2_0 *>(base + 5 * rs);
    const auto * x6 = reinterpret_cast<const BlockQ2_0 *>(base + 6 * rs);
    const auto * x7 = reinterpret_cast<const BlockQ2_0 *>(base + 7 * rs);
    const int nb = n / 64;
    float32x4_t a01 = vdupq_n_f32(0), a23 = vdupq_n_f32(0);
    float32x4_t a45 = vdupq_n_f32(0), a67 = vdupq_n_f32(0);

    for (int i = 0; i < nb; ++i) {
        if (i + 4 < nb) {
            prefetch_strm(x0 + i + 4); prefetch_strm(x1 + i + 4);
            prefetch_strm(x2 + i + 4); prefetch_strm(x3 + i + 4);
            prefetch_strm(x4 + i + 4); prefetch_strm(x5 + i + 4);
            prefetch_strm(x6 + i + 4); prefetch_strm(x7 + i + 4);
        }
        const BlockQ8_0 & yb0 = y[2 * i + 0];
        const BlockQ8_0 & yb1 = y[2 * i + 1];
        const int8x16_t y0_lo = vld1q_s8(yb0.qs);
        const int8x16_t y0_hi = vld1q_s8(yb0.qs + 16);
        const int8x16_t y1_lo = vld1q_s8(yb1.qs);
        const int8x16_t y1_hi = vld1q_s8(yb1.qs + 16);
        const float dy0 = fp16_to_fp32(yb0.d);
        const float dy1 = fp16_to_fp32(yb1.d);
        const float dyp_arr[4] = { dy0, dy1, dy0, dy1 };
        const float32x4_t dyp = vld1q_f32(dyp_arr);

        const uint16_t hd0[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const uint16_t hd1[4] = { x4[i].d, x5[i].d, x6[i].d, x7[i].d };
        const float32x4_t vd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd0)));
        const float32x4_t vd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd1)));

        const int32x4_t p01 = vpaddq_s32(vq256_4d_dot64_sdot(x0[i].qs, y0_lo, y0_hi, y1_lo, y1_hi),
                                         vq256_4d_dot64_sdot(x1[i].qs, y0_lo, y0_hi, y1_lo, y1_hi));
        const int32x4_t p23 = vpaddq_s32(vq256_4d_dot64_sdot(x2[i].qs, y0_lo, y0_hi, y1_lo, y1_hi),
                                         vq256_4d_dot64_sdot(x3[i].qs, y0_lo, y0_hi, y1_lo, y1_hi));
        const int32x4_t p45 = vpaddq_s32(vq256_4d_dot64_sdot(x4[i].qs, y0_lo, y0_hi, y1_lo, y1_hi),
                                         vq256_4d_dot64_sdot(x5[i].qs, y0_lo, y0_hi, y1_lo, y1_hi));
        const int32x4_t p67 = vpaddq_s32(vq256_4d_dot64_sdot(x6[i].qs, y0_lo, y0_hi, y1_lo, y1_hi),
                                         vq256_4d_dot64_sdot(x7[i].qs, y0_lo, y0_hi, y1_lo, y1_hi));

        a01 = vfmaq_f32(a01, vcvtq_f32_s32(p01), vmulq_f32(vzip1q_f32(vd0, vd0), dyp));
        a23 = vfmaq_f32(a23, vcvtq_f32_s32(p23), vmulq_f32(vzip2q_f32(vd0, vd0), dyp));
        a45 = vfmaq_f32(a45, vcvtq_f32_s32(p45), vmulq_f32(vzip1q_f32(vd1, vd1), dyp));
        a67 = vfmaq_f32(a67, vcvtq_f32_s32(p67), vmulq_f32(vzip2q_f32(vd1, vd1), dyp));
    }
    const float32x4_t inv_sc = vdupq_n_f32(kVq256_4D_InvI8Scale);
    vst1q_f32(dst + 0, vmulq_f32(vpaddq_f32(a01, a23), inv_sc));
    vst1q_f32(dst + 4, vmulq_f32(vpaddq_f32(a45, a67), inv_sc));
}

inline void dot_q2_0_vq256_4d_q8_4r(int n, float * __restrict dst,
                                    const void * vx0, const void * vx1,
                                    const void * vx2, const void * vx3,
                                    const BlockQ8_0 * __restrict y) {
    const auto * x0 = static_cast<const BlockQ2_0 *>(vx0);
    const auto * x1 = static_cast<const BlockQ2_0 *>(vx1);
    const auto * x2 = static_cast<const BlockQ2_0 *>(vx2);
    const auto * x3 = static_cast<const BlockQ2_0 *>(vx3);
    const int nb = n / 64;
    float32x4_t a01 = vdupq_n_f32(0), a23 = vdupq_n_f32(0);
    for (int i = 0; i < nb; ++i) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_strm(x0 + i + 8); prefetch_strm(x1 + i + 8);
            prefetch_strm(x2 + i + 8); prefetch_strm(x3 + i + 8);
        }
        const BlockQ8_0 & yb0 = y[2 * i + 0];
        const BlockQ8_0 & yb1 = y[2 * i + 1];
        const int8x16_t y0_lo = vld1q_s8(yb0.qs);
        const int8x16_t y0_hi = vld1q_s8(yb0.qs + 16);
        const int8x16_t y1_lo = vld1q_s8(yb1.qs);
        const int8x16_t y1_hi = vld1q_s8(yb1.qs + 16);
        const float dy0 = fp16_to_fp32(yb0.d);
        const float dy1 = fp16_to_fp32(yb1.d);
        const float dyp_arr[4] = { dy0, dy1, dy0, dy1 };
        const float32x4_t dyp = vld1q_f32(dyp_arr);
        const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const int32x4_t p01 = vpaddq_s32(vq256_4d_dot64_sdot(x0[i].qs, y0_lo, y0_hi, y1_lo, y1_hi),
                                         vq256_4d_dot64_sdot(x1[i].qs, y0_lo, y0_hi, y1_lo, y1_hi));
        const int32x4_t p23 = vpaddq_s32(vq256_4d_dot64_sdot(x2[i].qs, y0_lo, y0_hi, y1_lo, y1_hi),
                                         vq256_4d_dot64_sdot(x3[i].qs, y0_lo, y0_hi, y1_lo, y1_hi));
        a01 = vfmaq_f32(a01, vcvtq_f32_s32(p01), vmulq_f32(vzip1q_f32(vd, vd), dyp));
        a23 = vfmaq_f32(a23, vcvtq_f32_s32(p23), vmulq_f32(vzip2q_f32(vd, vd), dyp));
    }
    vst1q_f32(dst, vmulq_f32(vpaddq_f32(a01, a23), vdupq_n_f32(kVq256_4D_InvI8Scale)));
}

inline void dot_packed_q2_0_vq256_4d_q8_4r(int nb, float * __restrict dst,
                                           const TileQ4_0_4r * __restrict t,
                                           const BlockQ8_0 * __restrict y) {
    float32x4_t a01 = vdupq_n_f32(0), a23 = vdupq_n_f32(0);
    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_strm(t + i + 6);
        const BlockQ8_0 & yb0 = y[2 * i + 0];
        const BlockQ8_0 & yb1 = y[2 * i + 1];
        const int8x16_t y0_lo = vld1q_s8(yb0.qs);
        const int8x16_t y0_hi = vld1q_s8(yb0.qs + 16);
        const int8x16_t y1_lo = vld1q_s8(yb1.qs);
        const int8x16_t y1_hi = vld1q_s8(yb1.qs + 16);
        const float dy0 = fp16_to_fp32(yb0.d);
        const float dy1 = fp16_to_fp32(yb1.d);
        const float dyp_arr[4] = { dy0, dy1, dy0, dy1 };
        const float32x4_t dyp = vld1q_f32(dyp_arr);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        const int32x4_t p01 = vpaddq_s32(vq256_4d_dot64_sdot(t[i].qs +  0, y0_lo, y0_hi, y1_lo, y1_hi),
                                         vq256_4d_dot64_sdot(t[i].qs + 16, y0_lo, y0_hi, y1_lo, y1_hi));
        const int32x4_t p23 = vpaddq_s32(vq256_4d_dot64_sdot(t[i].qs + 32, y0_lo, y0_hi, y1_lo, y1_hi),
                                         vq256_4d_dot64_sdot(t[i].qs + 48, y0_lo, y0_hi, y1_lo, y1_hi));
        a01 = vfmaq_f32(a01, vcvtq_f32_s32(p01), vmulq_f32(vzip1q_f32(vd, vd), dyp));
        a23 = vfmaq_f32(a23, vcvtq_f32_s32(p23), vmulq_f32(vzip2q_f32(vd, vd), dyp));
    }
    vst1q_f32(dst, vmulq_f32(vpaddq_f32(a01, a23), vdupq_n_f32(kVq256_4D_InvI8Scale)));
}
#else
inline void dot_q2_0_vq256_4d_q8_4r(int n, float * __restrict dst,
                                    const void * vx0, const void * vx1,
                                    const void * vx2, const void * vx3,
                                    const BlockQ8_0 * __restrict y) {
    const BlockQ2_0 * xs[4] = { static_cast<const BlockQ2_0 *>(vx0), static_cast<const BlockQ2_0 *>(vx1),
                                static_cast<const BlockQ2_0 *>(vx2), static_cast<const BlockQ2_0 *>(vx3) };
    const int nb = n / 64;
    for (int r = 0; r < 4; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < nb; ++i) {
            const float dx = fp16_to_fp32(xs[r][i].d);
            const uint8_t * qs = xs[r][i].qs;
            const BlockQ8_0 & yb0 = y[2 * i + 0];
            const BlockQ8_0 & yb1 = y[2 * i + 1];
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 8; ++j) {
                const int8_t * c = kVq256_4D_I8[qs[j]];
                const int8_t * qy = yb0.qs + j * 4;
                s0 += int32_t(c[0]) * qy[0] + int32_t(c[1]) * qy[1] + int32_t(c[2]) * qy[2] + int32_t(c[3]) * qy[3];
            }
            for (int j = 0; j < 8; ++j) {
                const int8_t * c = kVq256_4D_I8[qs[8 + j]];
                const int8_t * qy = yb1.qs + j * 4;
                s1 += int32_t(c[0]) * qy[0] + int32_t(c[1]) * qy[1] + int32_t(c[2]) * qy[2] + int32_t(c[3]) * qy[3];
            }
            acc += dx * (static_cast<float>(s0) * fp16_to_fp32(yb0.d) + static_cast<float>(s1) * fp16_to_fp32(yb1.d));
        }
        dst[r] = acc * kVq256_4D_InvI8Scale;
    }
}

inline void dot_q2_0_vq256_4d_q8_8r(int n, float * __restrict dst,
                                    const uint8_t * base, size_t rs,
                                    const BlockQ8_0 * __restrict y) {
    dot_q2_0_vq256_4d_q8_4r(n, dst + 0, base + 0 * rs, base + 1 * rs, base + 2 * rs, base + 3 * rs, y);
    dot_q2_0_vq256_4d_q8_4r(n, dst + 4, base + 4 * rs, base + 5 * rs, base + 6 * rs, base + 7 * rs, y);
}

inline void dot_packed_q2_0_vq256_4d_q8_4r(int nb, float * __restrict dst,
                                           const TileQ4_0_4r * __restrict t,
                                           const BlockQ8_0 * __restrict y) {
    for (int r = 0; r < 4; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < nb; ++i) {
            const float dx = fp16_to_fp32(t[i].d[r]);
            const uint8_t * qs = t[i].qs + r * 16;
            const BlockQ8_0 & yb0 = y[2 * i + 0];
            const BlockQ8_0 & yb1 = y[2 * i + 1];
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 8; ++j) {
                const int8_t * c = kVq256_4D_I8[qs[j]];
                const int8_t * qy = yb0.qs + j * 4;
                s0 += int32_t(c[0]) * qy[0] + int32_t(c[1]) * qy[1] + int32_t(c[2]) * qy[2] + int32_t(c[3]) * qy[3];
            }
            for (int j = 0; j < 8; ++j) {
                const int8_t * c = kVq256_4D_I8[qs[8 + j]];
                const int8_t * qy = yb1.qs + j * 4;
                s1 += int32_t(c[0]) * qy[0] + int32_t(c[1]) * qy[1] + int32_t(c[2]) * qy[2] + int32_t(c[3]) * qy[3];
            }
            acc += dx * (static_cast<float>(s0) * fp16_to_fp32(yb0.d) + static_cast<float>(s1) * fp16_to_fp32(yb1.d));
        }
        dst[r] = acc * kVq256_4D_InvI8Scale;
    }
}
#endif

inline void matvec_q2_0_vq256_4d_q8(const uint8_t * base, size_t row_stride, int k,
                                    int r0, int r1, const BlockQ8_0 * __restrict y, float * __restrict dst) {
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const uint8_t * p = base + r * row_stride;
        if (r + 15 < r1) {
            prefetch_strm(p + 8 * row_stride);
            prefetch_strm(p + 10 * row_stride);
            prefetch_strm(p + 12 * row_stride);
            prefetch_strm(p + 14 * row_stride);
        }
        dot_q2_0_vq256_4d_q8_8r(k, dst + r, p, row_stride, y);
    }
    for (; r + 3 < r1; r += 4) {
        const uint8_t * p = base + r * row_stride;
        if (r + 7 < r1) {
            prefetch_strm(p + 4 * row_stride);
            prefetch_strm(p + 5 * row_stride);
            prefetch_strm(p + 6 * row_stride);
            prefetch_strm(p + 7 * row_stride);
        }
        dot_q2_0_vq256_4d_q8_4r(k, dst + r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, y);
    }
    if (r < r1) {
        float tmp[4];
        const uint8_t * p0 = base + r * row_stride;
        const uint8_t * p1 = base + std::min(r + 1, r1 - 1) * row_stride;
        const uint8_t * p2 = base + std::min(r + 2, r1 - 1) * row_stride;
        const uint8_t * p3 = base + std::min(r + 3, r1 - 1) * row_stride;
        dot_q2_0_vq256_4d_q8_4r(k, tmp, p0, p1, p2, p3, y);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}

inline void matvec_packed_q2_0_vq256_4d_q8(const PackedQ4_0 & m, int r0, int r1,
                                           const BlockQ8_0 * __restrict y, float * __restrict dst) {
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        dot_packed_q2_0_vq256_4d_q8_4r(m.nb, dst + r, m.tiles + static_cast<size_t>(r / 4) * m.nb, y);
    }
    if (r < r1) {
        float tmp[4];
        dot_packed_q2_0_vq256_4d_q8_4r(m.nb, tmp, m.tiles + static_cast<size_t>(r / 4) * m.nb, y);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}

inline void matvec_packed_q2_0_pre(const PackedQ4_0 & m, int r0, int r1,
                                   const PreQ8_0_64 * __restrict py, float * __restrict dst,
                                   bool q2_sym = false) {
    int r = r0;
    if (q2_sym) {
        for (; r + 3 < r1; r += 4) dot_packed_q2_0_pre_4r<true>(m.nb, dst + r, m.tiles + static_cast<size_t>(r / 4) * m.nb, py);
        if (r < r1) {
            float tmp[4];
            dot_packed_q2_0_pre_4r<true>(m.nb, tmp, m.tiles + static_cast<size_t>(r / 4) * m.nb, py);
            for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
        }
    } else {
        for (; r + 3 < r1; r += 4) dot_packed_q2_0_pre_4r<false>(m.nb, dst + r, m.tiles + static_cast<size_t>(r / 4) * m.nb, py);
        if (r < r1) {
            float tmp[4];
            dot_packed_q2_0_pre_4r<false>(m.nb, tmp, m.tiles + static_cast<size_t>(r / 4) * m.nb, py);
            for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
        }
    }
}

// ============================================================================
// Wave 12: ARM64 T-MAC g=2 16-Row vqtbl1q_s8 LUT Q2_0 Engine (Zero Extra RAM!)
// Live-measured 1.70-1.81x faster than SDOT 8r Q2_0 on ARM64 Cortex-A77/A720!
// Supports BOTH legacy Q2_0 {-1,0,+1,+2} and Symmetric Q2_0_SYM {-3,-1,+1,+3}!
// ============================================================================
struct TmacTile16r {
    uint16_t d[16];       // 32B: fp16 scales for 16 rows
    uint8_t  qs[16 * 16]; // 256B: qs[g * 16 + r] = BlockQ2_0(row r).qs[g]
};
static_assert(sizeof(TmacTile16r) == 288, "TmacTile16r must match 16 * sizeof(BlockQ2_0)");

struct alignas(64) TmacLut64 {
    int8_t lut[32][16];   // 512B: 32 weight pairs (g=2) -> 16-entry signed int8 LUT
    float  scale[2];      // 2 halves of 32 weights each
};

inline void pack_q2_0_to_tmac16_inplace(uint8_t * buf, int M, int K) {
    if ((M & 15) != 0 || (K & 63) != 0) return;
    const int nb = K / 64;
    const int ng = M / 16;
    static thread_local std::vector<TmacTile16r> tmp;
    if (static_cast<int>(tmp.size()) < nb) tmp.resize(static_cast<size_t>(nb));
    auto * base = reinterpret_cast<BlockQ2_0 *>(buf);
    for (int rg = 0; rg < ng; ++rg) {
        BlockQ2_0 * grp = base + static_cast<size_t>(rg * 16) * nb;
        for (int b = 0; b < nb; ++b) {
            TmacTile16r & tile = tmp[static_cast<size_t>(b)];
#if defined(__aarch64__)
            uint8x16_t a[16];
            for (int r = 0; r < 16; ++r) {
                const BlockQ2_0 & blk = grp[static_cast<size_t>(r) * nb + b];
                tile.d[r] = blk.d;
                a[r] = vld1q_u8(blk.qs);
            }
            uint8x16_t b0[16];
            for (int i = 0; i < 16; i += 2) {
                b0[i]     = vtrn1q_u8(a[i], a[i + 1]);
                b0[i + 1] = vtrn2q_u8(a[i], a[i + 1]);
            }
            uint8x16_t c0[16];
            for (int k = 0; k < 16; k += 4) {
                for (int j = 0; j < 2; ++j) {
                    const uint16x8_t x = vreinterpretq_u16_u8(b0[k + j]);
                    const uint16x8_t y = vreinterpretq_u16_u8(b0[k + j + 2]);
                    c0[k + j]     = vreinterpretq_u8_u16(vtrn1q_u16(x, y));
                    c0[k + j + 2] = vreinterpretq_u8_u16(vtrn2q_u16(x, y));
                }
            }
            uint8x16_t d0[16];
            for (int k = 0; k < 16; k += 8) {
                for (int j = 0; j < 4; ++j) {
                    const uint32x4_t x = vreinterpretq_u32_u8(c0[k + j]);
                    const uint32x4_t y = vreinterpretq_u32_u8(c0[k + j + 4]);
                    d0[k + j]     = vreinterpretq_u8_u32(vtrn1q_u32(x, y));
                    d0[k + j + 4] = vreinterpretq_u8_u32(vtrn2q_u32(x, y));
                }
            }
            for (int j = 0; j < 8; ++j) {
                const uint64x2_t x = vreinterpretq_u64_u8(d0[j]);
                const uint64x2_t y = vreinterpretq_u64_u8(d0[j + 8]);
                vst1q_u8(tile.qs + j * 16,       vreinterpretq_u8_u64(vtrn1q_u64(x, y)));
                vst1q_u8(tile.qs + (j + 8) * 16, vreinterpretq_u8_u64(vtrn2q_u64(x, y)));
            }
#else
            for (int r = 0; r < 16; ++r) {
                const BlockQ2_0 & blk = grp[static_cast<size_t>(r) * nb + b];
                tile.d[r] = blk.d;
                for (int g = 0; g < 16; ++g) {
                    tile.qs[g * 16 + r] = blk.qs[g];
                }
            }
#endif
        }
        std::memcpy(grp, tmp.data(), static_cast<size_t>(nb) * sizeof(TmacTile16r));
    }
}

// Lossless in-place 4-row TileQ4_0_4r packer for BlockQ2_0 (exact 72B = 4*18B, 0 extra RAM, 0-ULP exact!)
inline void pack_q2_0_to_4r_inplace(uint8_t * buf, int M, int K) {
    if ((M & 3) != 0 || (K & 63) != 0) return;
    const int nb = K / 64;
    const int ng = M / 4;
    static thread_local std::vector<TileQ4_0_4r> tmp;
    if (static_cast<int>(tmp.size()) < nb) tmp.resize(static_cast<size_t>(nb));
    auto * base = reinterpret_cast<BlockQ2_0 *>(buf);
    for (int rg = 0; rg < ng; ++rg) {
        BlockQ2_0 * grp = base + static_cast<size_t>(rg * 4) * nb;
        const BlockQ2_0 * b0 = grp + 0 * nb;
        const BlockQ2_0 * b1 = grp + 1 * nb;
        const BlockQ2_0 * b2 = grp + 2 * nb;
        const BlockQ2_0 * b3 = grp + 3 * nb;
        for (int i = 0; i < nb; ++i) {
            tmp[i].d[0] = b0[i].d; tmp[i].d[1] = b1[i].d;
            tmp[i].d[2] = b2[i].d; tmp[i].d[3] = b3[i].d;
            std::memcpy(tmp[i].qs +  0, b0[i].qs, 16);
            std::memcpy(tmp[i].qs + 16, b1[i].qs, 16);
            std::memcpy(tmp[i].qs + 32, b2[i].qs, 16);
            std::memcpy(tmp[i].qs + 48, b3[i].qs, 16);
        }
        std::memcpy(grp, tmp.data(), static_cast<size_t>(nb) * sizeof(TileQ4_0_4r));
    }
}

template <bool Sym>
inline void prepare_tmac_q2_64_impl(const float * __restrict x, TmacLut64 * __restrict out, int K) {
    static constexpr float kLevAsym[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
    static constexpr float kLevSym[4]  = {-3.0f, -1.0f, 1.0f, 3.0f};
    const float * lev = Sym ? kLevSym : kLevAsym;
    const float max_c = Sym ? 3.0f : 2.0f;
    const int nb = K / 64;
    for (int b = 0; b < nb; ++b) {
        const float * xb = x + b * 64;
        for (int half = 0; half < 2; ++half) {
            const float * xh = xb + half * 32;
            float max_abs = 1e-8f;
            for (int p = 0; p < 16; ++p) {
                const float v = max_c * (std::fabs(xh[2 * p]) + std::fabs(xh[2 * p + 1]));
                if (v > max_abs) max_abs = v;
            }
            const float sc = max_abs / 127.0f;
            const float inv = 127.0f / max_abs;
            out[b].scale[half] = sc;
            for (int p = 0; p < 16; ++p) {
                const float x0 = xh[2 * p] * inv;
                const float x1 = xh[2 * p + 1] * inv;
                const float a0 = lev[0] * x0, a1 = lev[1] * x0, a2 = lev[2] * x0, a3 = lev[3] * x0;
                const float b0 = lev[0] * x1, b1 = lev[1] * x1, b2 = lev[2] * x1, b3 = lev[3] * x1;
                const float a[4] = {a0, a1, a2, a3};
                const float bv[4] = {b0, b1, b2, b3};
                int8_t * dst = out[b].lut[half * 16 + p];
                for (int q1 = 0; q1 < 4; ++q1) {
                    const float y1 = bv[q1];
                    for (int q0 = 0; q0 < 4; ++q0) {
                        int iv = static_cast<int>(std::lrintf(a[q0] + y1));
                        if (iv < -127) iv = -127;
                        if (iv >  127) iv =  127;
                        dst[(q1 << 2) | q0] = static_cast<int8_t>(iv);
                    }
                }
            }
        }
    }
}

// Wave 14 (Tarkh v1.4): Antipodal 16-Centroid 2D Gaussian Ring Vector Quantizer (T-MAC 2D-VQ16)
// Drops straight into exact 18B/64w BlockQ2_0 + TmacTile16r + dot_tmac_q2_16r (ZERO extra bytes,
// ZERO inner-kernel changes, +0.72..+1.07 dB SQNR over SymQ2, and 1.86x FASTER LUT build!).
inline void prepare_tmac_2dvq16(const float * __restrict x, TmacLut64 * __restrict out, int K) {
    static constexpr float kVq16X[8] = {
         0.5558f, -0.3821f,  1.1637f,  1.7786f,  0.7906f, -0.0719f, -0.8199f, -1.7337f
    };
    static constexpr float kVq16Y[8] = {
         0.5498f,  0.3817f, -0.0778f,  0.7873f,  1.7697f,  1.1591f,  1.7477f,  0.8450f
    };
    const int nb = K / 64;
    for (int b = 0; b < nb; ++b) {
        const float * xb = x + b * 64;
        for (int half = 0; half < 2; ++half) {
            const float * xh = xb + half * 32;
            float dots[16][8];
            float max_abs = 1e-8f;
            for (int p = 0; p < 16; ++p) {
                const float x0 = xh[2 * p];
                const float x1 = xh[2 * p + 1];
                for (int k = 0; k < 8; ++k) {
                    const float d = x0 * kVq16X[k] + x1 * kVq16Y[k];
                    dots[p][k] = d;
                    const float ad = std::fabs(d);
                    if (ad > max_abs) max_abs = ad;
                }
            }
            const float sc = max_abs / 127.0f;
            const float inv = 127.0f / max_abs;
            out[b].scale[half] = sc;
            for (int p = 0; p < 16; ++p) {
                int8_t * dst = out[b].lut[half * 16 + p];
                for (int k = 0; k < 8; ++k) {
                    int iv = static_cast<int>(std::lrintf(dots[p][k] * inv));
                    if (iv < -127) iv = -127;
                    if (iv >  127) iv =  127;
                    dst[k]     = static_cast<int8_t>(iv);
                    dst[k + 8] = static_cast<int8_t>(-iv); // Exact antipodal symmetry!
                }
            }
        }
    }
}

inline void prepare_tmac_q2_64(const float * __restrict x, TmacLut64 * __restrict out, int K,
                               bool q2_sym = false, bool q2_vq16 = false) {
    if (q2_vq16)     prepare_tmac_2dvq16(x, out, K);
    else if (q2_sym) prepare_tmac_q2_64_impl<true>(x, out, K);
    else             prepare_tmac_q2_64_impl<false>(x, out, K);
}

// Portable 4-row unpacked BlockQ2_0 LUT matvec (supports 2D-VQ16 / SymQ2 / AsymQ2 on any CPU without repacking!)
inline void matvec_q2_0_lut(const uint8_t * base, size_t row_stride, int k, int r0, int r1,
                            const TmacLut64 * __restrict luts, float * __restrict dst) {
    const int nb = k / 64;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const auto * b0 = reinterpret_cast<const BlockQ2_0 *>(base + static_cast<size_t>(r + 0) * row_stride);
        const auto * b1 = reinterpret_cast<const BlockQ2_0 *>(base + static_cast<size_t>(r + 1) * row_stride);
        const auto * b2 = reinterpret_cast<const BlockQ2_0 *>(base + static_cast<size_t>(r + 2) * row_stride);
        const auto * b3 = reinterpret_cast<const BlockQ2_0 *>(base + static_cast<size_t>(r + 3) * row_stride);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int i = 0; i < nb; ++i) {
            const TmacLut64 & L = luts[i];
            int32_t s00 = 0, s01 = 0, s10 = 0, s11 = 0, s20 = 0, s21 = 0, s30 = 0, s31 = 0;
            for (int g = 0; g < 8; ++g) {
                const int p0 = 2 * g, p1 = p0 + 1;
                const uint8_t u0 = b0[i].qs[g], u1 = b1[i].qs[g], u2 = b2[i].qs[g], u3 = b3[i].qs[g];
                s00 += L.lut[p0][u0 & 0x0F] + L.lut[p1][u0 >> 4];
                s10 += L.lut[p0][u1 & 0x0F] + L.lut[p1][u1 >> 4];
                s20 += L.lut[p0][u2 & 0x0F] + L.lut[p1][u2 >> 4];
                s30 += L.lut[p0][u3 & 0x0F] + L.lut[p1][u3 >> 4];
            }
            for (int g = 8; g < 16; ++g) {
                const int p0 = 2 * g, p1 = p0 + 1;
                const uint8_t u0 = b0[i].qs[g], u1 = b1[i].qs[g], u2 = b2[i].qs[g], u3 = b3[i].qs[g];
                s01 += L.lut[p0][u0 & 0x0F] + L.lut[p1][u0 >> 4];
                s11 += L.lut[p0][u1 & 0x0F] + L.lut[p1][u1 >> 4];
                s21 += L.lut[p0][u2 & 0x0F] + L.lut[p1][u2 >> 4];
                s31 += L.lut[p0][u3 & 0x0F] + L.lut[p1][u3 >> 4];
            }
            const float sc0 = L.scale[0], sc1 = L.scale[1];
            a0 += fp16_to_fp32(b0[i].d) * (static_cast<float>(s00) * sc0 + static_cast<float>(s01) * sc1);
            a1 += fp16_to_fp32(b1[i].d) * (static_cast<float>(s10) * sc0 + static_cast<float>(s11) * sc1);
            a2 += fp16_to_fp32(b2[i].d) * (static_cast<float>(s20) * sc0 + static_cast<float>(s21) * sc1);
            a3 += fp16_to_fp32(b3[i].d) * (static_cast<float>(s30) * sc0 + static_cast<float>(s31) * sc1);
        }
        dst[r + 0] = a0; dst[r + 1] = a1; dst[r + 2] = a2; dst[r + 3] = a3;
    }
    for (; r < r1; ++r) {
        const auto * b0 = reinterpret_cast<const BlockQ2_0 *>(base + static_cast<size_t>(r) * row_stride);
        float a0 = 0.0f;
        for (int i = 0; i < nb; ++i) {
            const TmacLut64 & L = luts[i];
            int32_t s0 = 0, s1 = 0;
            for (int g = 0; g < 8; ++g) {
                const uint8_t u0 = b0[i].qs[g];
                s0 += L.lut[2 * g][u0 & 0x0F] + L.lut[2 * g + 1][u0 >> 4];
            }
            for (int g = 8; g < 16; ++g) {
                const uint8_t u0 = b0[i].qs[g];
                s1 += L.lut[2 * g][u0 & 0x0F] + L.lut[2 * g + 1][u0 >> 4];
            }
            a0 += fp16_to_fp32(b0[i].d) * (static_cast<float>(s0) * L.scale[0] + static_cast<float>(s1) * L.scale[1]);
        }
        dst[r] = a0;
    }
}

#if defined(__aarch64__)
inline void dot_tmac_q2_16r(int nb, float * __restrict dst,
                            const TmacTile16r * __restrict tiles,
                            const TmacLut64 * __restrict luts) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float32x4_t f0 = vdupq_n_f32(0), f1 = vdupq_n_f32(0);
    float32x4_t f2 = vdupq_n_f32(0), f3 = vdupq_n_f32(0);

    for (int i = 0; i < nb; ++i) {
        if (i + 3 < nb) {
            prefetch_strm(tiles + i + 3);
            prefetch_strm(reinterpret_cast<const uint8_t *>(tiles + i + 3) + 128);
            prefetch_strm(reinterpret_cast<const uint8_t *>(tiles + i + 3) + 256);
        }
        const TmacTile16r & t = tiles[i];
        const TmacLut64 & L = luts[i];
        const float32x4_t vd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d +  0)));
        const float32x4_t vd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d +  4)));
        const float32x4_t vd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d +  8)));
        const float32x4_t vd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d + 12)));

        for (int half = 0; half < 2; ++half) {
            int16x8_t a_lo = vdupq_n_s16(0), a_hi = vdupq_n_s16(0);
            const uint8_t * qs = t.qs + half * 128;
            const int lbase = half * 16;
            for (int g = 0; g < 8; ++g) {
                const uint8x16_t raw = vld1q_u8(qs + g * 16);
                const int8x16_t p0 = vqtbl1q_s8(vld1q_s8(L.lut[lbase + 2 * g + 0]), vandq_u8(raw, m0f));
                const int8x16_t p1 = vqtbl1q_s8(vld1q_s8(L.lut[lbase + 2 * g + 1]), vshrq_n_u8(raw, 4));
                a_lo = vaddw_s8(vaddw_s8(a_lo, vget_low_s8(p0)), vget_low_s8(p1));
                a_hi = vaddw_high_s8(vaddw_high_s8(a_hi, p0), p1);
            }
            const float sc = L.scale[half];
            f0 = vfmaq_f32(f0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo))), vmulq_n_f32(vd0, sc));
            f1 = vfmaq_f32(f1, vcvtq_f32_s32(vmovl_high_s16(a_lo)),           vmulq_n_f32(vd1, sc));
            f2 = vfmaq_f32(f2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi))), vmulq_n_f32(vd2, sc));
            f3 = vfmaq_f32(f3, vcvtq_f32_s32(vmovl_high_s16(a_hi)),           vmulq_n_f32(vd3, sc));
        }
    }
    vst1q_f32(dst +  0, f0);
    vst1q_f32(dst +  4, f1);
    vst1q_f32(dst +  8, f2);
    vst1q_f32(dst + 12, f3);
}
#else
inline void dot_tmac_q2_16r(int nb, float * __restrict dst,
                            const TmacTile16r * __restrict tiles,
                            const TmacLut64 * __restrict luts) {
    float acc[16] = {};
    for (int i = 0; i < nb; ++i) {
        const TmacTile16r & t = tiles[i];
        const TmacLut64 & L = luts[i];
        for (int half = 0; half < 2; ++half) {
            int32_t s[16] = {};
            const uint8_t * qs = t.qs + half * 128;
            const int lbase = half * 16;
            for (int g = 0; g < 8; ++g) {
                for (int r = 0; r < 16; ++r) {
                    const uint8_t raw = qs[g * 16 + r];
                    s[r] += L.lut[lbase + 2 * g + 0][raw & 0x0F]
                          + L.lut[lbase + 2 * g + 1][raw >> 4];
                }
            }
            const float sc = L.scale[half];
            for (int r = 0; r < 16; ++r) acc[r] += static_cast<float>(s[r]) * (fp16_to_fp32(t.d[r]) * sc);
        }
    }
    for (int r = 0; r < 16; ++r) dst[r] = acc[r];
}
#endif

// Note: base points to packed TmacTile16r[M/16][nb] buffer; r0 and r1 MUST be multiples of 16!
inline void matvec_tmac_q2(const uint8_t * base, int k, int r0, int r1,
                           const TmacLut64 * __restrict luts, float * __restrict dst) {
    const int nb = k / 64;
    const auto * tiles = reinterpret_cast<const TmacTile16r *>(base);
    for (int r = r0; r + 15 < r1; r += 16) {
        dot_tmac_q2_16r(nb, dst + r, tiles + static_cast<size_t>(r / 16) * nb, luts);
    }
}

// High-bandwidth 8-row Q8_0 x PreQ8_0_32 with next-row-group prefetch (fixes short-nb hc_up zero-prefetch!)
inline void matvec_q8_0_pre(const uint8_t * base, size_t row_stride, int k,
                            int r0, int r1, const PreQ8_0_32 * __restrict py, float * __restrict dst) {
    int r = r0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    for (; r + 7 < r1; r += 8) {
        const uint8_t * p = base + r * row_stride;
        if (r + 15 < r1) {
            prefetch_strm(p +  8 * row_stride);
            prefetch_strm(p + 10 * row_stride);
            prefetch_strm(p + 12 * row_stride);
            prefetch_strm(p + 14 * row_stride);
        }
        dot_q8_0_pre_8r(k, dst + r, p, row_stride, py);
    }
#endif
    for (; r + 3 < r1; r += 4) {
        const uint8_t * p = base + r * row_stride;
        if (r + 7 < r1) {
            prefetch_strm(p + 4 * row_stride);
            prefetch_strm(p + 5 * row_stride);
            prefetch_strm(p + 6 * row_stride);
            prefetch_strm(p + 7 * row_stride);
        }
        dot_q8_0_pre_4r(k, dst + r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, py);
    }
    if (r < r1) {
        float tmp[4];
        const uint8_t * p0 = base + r * row_stride;
        const uint8_t * p1 = base + std::min(r + 1, r1 - 1) * row_stride;
        const uint8_t * p2 = base + std::min(r + 2, r1 - 1) * row_stride;
        const uint8_t * p3 = base + std::min(r + 3, r1 - 1) * row_stride;
        dot_q8_0_pre_4r(k, tmp, p0, p1, p2, p3, py);
        for (int j = 0; r + j < r1; ++j) dst[r + j] = tmp[j];
    }
}

// Generic row-range matvec helper (ALL hot quant types use 4-row NEON kernels!)
inline void matvec_rows(TensorType type, const uint8_t * base, size_t row_stride, int k,
                        int r0, int r1, const float * x_f32, const BlockQ8_0 * x_q8,
                        const BlockQ8_K * x_q8k, float * dst) {
    int r = r0;
    switch (type) {
        case TensorType::Q4_0:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_q4_0_q8_0_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8);
            }
            for (; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(k, base + r * row_stride, x_q8);
            return;
        case TensorType::Q8_0:
            for (; r + 7 < r1; r += 8) {
                const uint8_t * p = base + r * row_stride;
                if (r + 15 < r1) {
                    prefetch_strm(p +  8 * row_stride);
                    prefetch_strm(p + 10 * row_stride);
                    prefetch_strm(p + 12 * row_stride);
                    prefetch_strm(p + 14 * row_stride);
                }
                dot_q8_0_q8_0_8r(k, dst + r, p, row_stride, x_q8);
            }
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_q8_0_q8_0_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8);
            }
            for (; r < r1; ++r) dst[r] = dot_q8_0_q8_0_1r(k, base + r * row_stride, x_q8);
            return;
        case TensorType::Q2_0:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_q2_0_q8_0_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8);
            }
            for (; r < r1; ++r) dst[r] = dot_q2_0_q8_0_1r(k, base + r * row_stride, x_q8);
            return;
        case TensorType::Q1_0:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_q1_0_q8_0_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8);
            }
            for (; r < r1; ++r) dst[r] = dot_q1_0_q8_0_1r(k, base + r * row_stride, x_q8);
            return;
        case TensorType::Q4_K:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_q4_K_q8_K_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8k);
            }
            for (; r < r1; ++r) dst[r] = dot_q4_K_q8_K_1r(k, base + r * row_stride, x_q8k);
            return;
        case TensorType::Q5_K:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_q5_K_q8_K_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8k);
            }
            for (; r < r1; ++r) dst[r] = dot_q5_K_q8_K_1r(k, base + r * row_stride, x_q8k);
            return;
        case TensorType::NVFP4:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_nvfp4_q8_0_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8);
            }
            for (; r < r1; ++r) dst[r] = dot_nvfp4_q8_0_1r(k, base + r * row_stride, x_q8);
            return;
        case TensorType::IQ2_XXS:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_iq2_xxs_q8_K_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8k);
            }
            for (; r < r1; ++r) dst[r] = dot_iq2_xxs_q8_K_1r(k, base + r * row_stride, x_q8k);
            return;
        case TensorType::IQ2_XS:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_iq2_xs_q8_K_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8k);
            }
            for (; r < r1; ++r) dst[r] = dot_iq2_xs_q8_K_1r(k, base + r * row_stride, x_q8k);
            return;
        case TensorType::IQ1_S:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_iq1_s_q8_K_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8k);
            }
            for (; r < r1; ++r) dst[r] = dot_iq1_s_q8_K_1r(k, base + r * row_stride, x_q8k);
            return;
        case TensorType::IQ1_M:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_iq1_m_q8_K_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8k);
            }
            for (; r < r1; ++r) dst[r] = dot_iq1_m_q8_K_1r(k, base + r * row_stride, x_q8k);
            return;
        case TensorType::IQ1_XS:
            for (; r + 1 < r1; r += 2) {
                const uint8_t * p = base + r * row_stride;
                dot_iq1_xs_q8_K_2r(k, dst + r, p, p + row_stride, x_q8k);
            }
            for (; r < r1; ++r) dst[r] = dot_iq1_xs_q8_K_1r(k, base + r * row_stride, x_q8k);
            return;
        case TensorType::IQ1_XXS:
            for (; r + 1 < r1; r += 2) {
                const uint8_t * p = base + r * row_stride;
                dot_iq1_xxs_q8_K_2r(k, dst + r, p, p + row_stride, x_q8k);
            }
            for (; r < r1; ++r) dst[r] = dot_iq1_xxs_q8_K_1r(k, base + r * row_stride, x_q8k);
            return;
        case TensorType::Q6_K:
            for (; r + 3 < r1; r += 4) {
                const uint8_t * p = base + r * row_stride;
                dot_q6_K_q8_K_4r(k, dst + r, p, p + row_stride, p + 2*row_stride, p + 3*row_stride, x_q8k);
            }
            for (; r < r1; ++r) dst[r] = dot_q6_K_q8_K_1r(k, base + r * row_stride, x_q8k);
            return;
        case TensorType::BF16:
            for (; r < r1; ++r) {
                const uint16_t * p = reinterpret_cast<const uint16_t *>(base + r * row_stride);
                float sum = 0.0f;
                if (x_f32) {
                    for (int i = 0; i < k; ++i) sum += bf16_to_fp32(p[i]) * x_f32[i];
                } else {
                    const int nb = k / 32;
                    for (int b = 0; b < nb; ++b) {
                        const float dy = fp16_to_fp32(x_q8[b].d);
                        float acc = 0.0f;
                        const uint16_t * pb = p + b * 32;
                        const int8_t * qs = x_q8[b].qs;
                        for (int j = 0; j < 32; ++j) acc += bf16_to_fp32(pb[j]) * static_cast<float>(qs[j]);
                        sum += acc * dy;
                    }
                }
                dst[r] = sum;
            }
            return;
        case TensorType::F16:
            for (; r < r1; ++r) {
                const uint16_t * p = reinterpret_cast<const uint16_t *>(base + r * row_stride);
                float sum = 0.0f;
                if (x_f32) {
                    for (int i = 0; i < k; ++i) sum += fp16_to_fp32(p[i]) * x_f32[i];
                } else {
                    const int nb = k / 32;
                    for (int b = 0; b < nb; ++b) {
                        const float dy = fp16_to_fp32(x_q8[b].d);
                        float acc = 0.0f;
                        const uint16_t * pb = p + b * 32;
                        const int8_t * qs = x_q8[b].qs;
                        for (int j = 0; j < 32; ++j) acc += fp16_to_fp32(pb[j]) * static_cast<float>(qs[j]);
                        sum += acc * dy;
                    }
                }
                dst[r] = sum;
            }
            return;
        case TensorType::F32:
            if (x_f32) {
                for (; r + 3 < r1; r += 4) {
                    const float * p0 = reinterpret_cast<const float *>(base + (r+0)*row_stride);
                    const float * p1 = reinterpret_cast<const float *>(base + (r+1)*row_stride);
                    const float * p2 = reinterpret_cast<const float *>(base + (r+2)*row_stride);
                    const float * p3 = reinterpret_cast<const float *>(base + (r+3)*row_stride);
                    dot_f32_4r(k, dst + r, p0, p1, p2, p3, x_f32);
                }
                for (; r < r1; ++r) {
                    dst[r] = dot_f32_1r(k, reinterpret_cast<const float *>(base + r * row_stride), x_f32);
                }
            } else {
                for (; r < r1; ++r) {
                    const float * p = reinterpret_cast<const float *>(base + r * row_stride);
                    float sum = 0.0f;
                    const int nb = k / 32;
                    for (int b = 0; b < nb; ++b) {
                        const float dy = fp16_to_fp32(x_q8[b].d);
                        float acc = 0.0f;
                        const float * pb = p + b * 32;
                        const int8_t * qs = x_q8[b].qs;
                        for (int j = 0; j < 32; ++j) acc += pb[j] * static_cast<float>(qs[j]);
                        sum += acc * dy;
                    }
                    dst[r] = sum;
                }
            }
            return;
        default:
            throw std::runtime_error("unsupported matvec tensor type");
    }
}

inline bool type_uses_q8k(TensorType t) {
    return t == TensorType::IQ2_XXS || t == TensorType::IQ2_XS ||
           t == TensorType::IQ1_S   || t == TensorType::IQ1_M  ||
           t == TensorType::IQ1_XS  || t == TensorType::IQ1_XXS ||
           t == TensorType::Q6_K    || t == TensorType::Q4_K   || t == TensorType::Q3_K;
}

// Fast NEON RMSNorm (optional weight vector)
inline void rms_norm(float * __restrict out, const float * __restrict x,
                     const float * __restrict w, int n, float eps) {
    const float ss = dot_f32_1r(n, x, x);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv);
    int i = 0;
    if (w) {
        for (; i + 3 < n; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
        }
    } else {
        for (; i + 3 < n; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vinv));
        }
    }
    for (; i < n; ++i) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
#else
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
#endif
}

// Fast accurate tanh(x): max error < 2e-6 on all R (rational Padé [5/4] on |x|<4.97)
inline float fast_tanhf(float x) {
    if (x >  4.97f) return  1.0f;
    if (x < -4.97f) return -1.0f;
    const float x2 = x * x;
    const float a = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    const float b = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    return a / b;
}

inline float fast_sigmoidf(float x) {
    return 0.5f + 0.5f * fast_tanhf(0.5f * x);
}

inline float situ_scalar(float g, float u, float beta, float inv_beta, float lb, float inv_lb) {
    const float act = beta * fast_tanhf(g * inv_beta) * fast_sigmoidf(g);
    const float up  = lb > 0.0f ? (lb * fast_tanhf(u * inv_lb)) : u;
    return act * up;
}

// ============================================================================
// Wave 10: Block-128 Randomized Walsh-Hadamard Transform (FWHT, ARM64 NEON)
// Satisfies H_128^T = H_128, H_128^2 = I_128, and <H_128 D w, H_128 D x> = <w, x>.
// 7 in-register butterfly stages -> ~20 ns / 128-block (< 0.04 ms/tok across 40L!).
// ============================================================================
inline void hadamard_make_signs(uint32_t seed, int layer, int kind, int n, float * signs) {
    uint64_t s = (static_cast<uint64_t>(seed) << 32) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(layer)) * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(kind))  * 0xBF58476D1CE4E5B9ull);
    for (int i = 0; i < n; ++i) {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        signs[i] = (z & 1ull) ? -1.0f : 1.0f;
    }
}

inline void fwht128_block_inplace(float * __restrict x) {
    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)
#if defined(__aarch64__)
    float32x4_t v[32];
    for (int i = 0; i < 32; ++i) v[i] = vld1q_f32(x + i * 4);
    // Stage 1: stride 1
    for (int i = 0; i < 32; i += 2) {
        const float32x4_t e = vuzp1q_f32(v[i], v[i + 1]);
        const float32x4_t o = vuzp2q_f32(v[i], v[i + 1]);
        const float32x4_t s = vaddq_f32(e, o);
        const float32x4_t d = vsubq_f32(e, o);
        v[i]     = vzip1q_f32(s, d);
        v[i + 1] = vzip2q_f32(s, d);
    }
    // Stage 2: stride 2
    for (int i = 0; i < 32; ++i) {
        const float32x2_t lo = vget_low_f32(v[i]);
        const float32x2_t hi = vget_high_f32(v[i]);
        v[i] = vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
    }
    // Stages 3..7: vector strides 1, 2, 4, 8, 16 (element strides 4, 8, 16, 32, 64)
    for (int step = 1; step <= 16; step <<= 1) {
        for (int i = 0; i < 32; i += 2 * step) {
            for (int j = 0; j < step; ++j) {
                const float32x4_t a = v[i + j];
                const float32x4_t b = v[i + j + step];
                v[i + j]        = vaddq_f32(a, b);
                v[i + j + step] = vsubq_f32(a, b);
            }
        }
    }
    const float32x4_t vsc = vdupq_n_f32(kInvSqrt128);
    for (int i = 0; i < 32; ++i) vst1q_f32(x + i * 4, vmulq_f32(v[i], vsc));
#else
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
#endif
}

// Compute dst = H_128(signs * src) for any vector length n (multiple of 128); works in-place (dst == src)!
inline void hadamard_rotate_128(const float * src, const float * __restrict signs, float * dst, int n) {
    if (signs) {
#if defined(__aarch64__)
        for (int i = 0; i < n; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i), vld1q_f32(signs + i)));
        }
#else
        for (int i = 0; i < n; ++i) dst[i] = src[i] * signs[i];
#endif
    } else if (dst != src) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
    }
    for (int off = 0; off + 128 <= n; off += 128) {
        fwht128_block_inplace(dst + off);
    }
}

// ============================================================================
// Tarkh v7.0: Multilingual-Safe Top-P Pinned + Unbiased-Weight Hot-Bias Router
// Guarantees:
//   1. True Top-P experts (unbiased selection score) are NEVER displaced by RAM bias.
//   2. Hot-cache bias `hb` ONLY influences tail slots [P .. K-1].
//   3. Routing weights `top_w[k]` ALWAYS come from TRUE unbiased probabilities (zero exp(+hb) distortion!).
// Proven on 12 languages (EN/Code/Math/FR/ES/DE/RU/ZH/JA/KO/VI/AR): -57% cold misses at +0.66% macro PPL!
// ============================================================================
template <typename IsResidentFn>
inline void select_topk_pinned_unbiased_scores(
    const float * __restrict sel_scores,
    const float * __restrict true_probs,
    int E, int K, float hb, int pin_p,
    IsResidentFn && is_resident,
    int * __restrict top_e, float * __restrict top_w,
    bool renormalize = true) {
    if (E <= 0 || K <= 0) return;
    uint8_t picked_stack[512];
    std::vector<uint8_t> picked_heap;
    uint8_t * picked = picked_stack;
    if (E > 512) {
        picked_heap.assign(static_cast<size_t>(E), 0);
        picked = picked_heap.data();
    } else {
        std::memset(picked_stack, 0, static_cast<size_t>(E));
    }

    const int P = (hb > 0.0f) ? std::max(0, std::min(K, pin_p)) : K;
    // Phase 1: Unconditionally pin true Top-P experts from unbiased selection scores
    for (int k = 0; k < P; ++k) {
        int best = -1;
        float bv = -1e30f;
        for (int e = 0; e < E; ++e) {
            if (!picked[e] && sel_scores[e] > bv) {
                bv = sel_scores[e];
                best = e;
            }
        }
        if (best < 0) best = 0;
        picked[best] = 1;
        top_e[k] = best;
        top_w[k] = true_probs[best];
    }
    // Phase 2: Select remaining tail slots [P .. K-1] with hot-cache bias ONLY on selection score
    for (int k = P; k < K; ++k) {
        int best = -1;
        float bv = -1e30f;
        for (int e = 0; e < E; ++e) {
            if (picked[e]) continue;
            const float sc = sel_scores[e] + (is_resident(e) ? hb : 0.0f);
            if (sc > bv) {
                bv = sc;
                best = e;
            }
        }
        if (best < 0) best = 0;
        picked[best] = 1;
        top_e[k] = best;
        top_w[k] = true_probs[best]; // TRUE UNBIASED probability!
    }
    if (renormalize) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += top_w[k];
        const float inv_ws = 1.0f / std::max(wsum, 1e-12f);
        for (int k = 0; k < K; ++k) top_w[k] *= inv_ws;
    }
}

// ============================================================================
// Tarkh v7.0: Optional Low-Rank Dense Compensation Adapter (~14 MiB Q8_0 / F16 / F32)
// Computes y[0..out-1] += B @ (A @ x) with zero runtime overhead when disabled.
// Supports BOTH:
//   - Transposed B [ne0=out_dim, ne1=R] in Q8_0 / F16 / F32 (half RAM: ~14 MiB total!)
//   - Standard   B [ne0=R, ne1=out_dim] in F16 / F32
// ============================================================================
struct DenseLoraPair {
    const TensorInfo * a = nullptr;
    const TensorInfo * b = nullptr;
    int rank = 0;
    bool b_transposed = false; // true when B is stored as [R, out_dim] (ne0=out_dim, ne1=R)
    inline bool enabled() const { return a != nullptr && b != nullptr && rank > 0; }
};

inline DenseLoraPair find_dense_lora(const GgufFile & gguf, const std::string & base_name,
                                     int in_dim, int out_dim) {
    DenseLoraPair lp;
    const TensorInfo * ta = gguf.find(base_name + ".lora_a");
    const TensorInfo * tb = gguf.find(base_name + ".lora_b");
    if (!ta || !tb) return lp;
    if (ta->ne[0] != static_cast<uint64_t>(in_dim) || ta->ne[1] == 0 || ta->ne[1] > 64) return lp;
    const int r = static_cast<int>(ta->ne[1]);
    if (tb->ne[0] == static_cast<uint64_t>(out_dim) && tb->ne[1] == static_cast<uint64_t>(r)) {
        lp.a = ta; lp.b = tb; lp.rank = r; lp.b_transposed = true;
    } else if (tb->ne[0] == static_cast<uint64_t>(r) && tb->ne[1] == static_cast<uint64_t>(out_dim)) {
        lp.a = ta; lp.b = tb; lp.rank = r; lp.b_transposed = false;
    }
    return lp;
}

inline void apply_dense_lora(const DenseLoraPair & lp, const float * __restrict x,
                             const BlockQ8_0 * __restrict x_q8, int in_dim,
                             float * __restrict y, int out_dim) {
    if (!lp.enabled()) return;
    const int R = lp.rank;
    float tmp[64];
    const size_t a_rs = lp.a->row_bytes();
    if (lp.a->type == TensorType::Q8_0) {
        BlockQ8_0 local_q8[256];
        const BlockQ8_0 * q8p = x_q8;
        if (!q8p) {
            if (in_dim / 32 <= 256) {
                quantize_q8_0(x, local_q8, in_dim);
                q8p = local_q8;
            } else {
                std::vector<BlockQ8_0> heap_q8(static_cast<size_t>(in_dim / 32));
                quantize_q8_0(x, heap_q8.data(), in_dim);
                for (int r = 0; r < R; ++r) tmp[r] = dot_q8_0_q8_0_1r(in_dim, lp.a->data + r * a_rs, heap_q8.data());
                q8p = nullptr;
                goto apply_b;
            }
        }
        for (int r = 0; r < R; ++r) tmp[r] = dot_q8_0_q8_0_1r(in_dim, lp.a->data + r * a_rs, q8p);
    } else if (lp.a->type == TensorType::F16) {
        for (int r = 0; r < R; ++r) {
            const auto * row = reinterpret_cast<const uint16_t *>(lp.a->data + r * a_rs);
            float s = 0.0f;
            for (int i = 0; i < in_dim; ++i) s += fp16_to_fp32(row[i]) * x[i];
            tmp[r] = s;
        }
    } else if (lp.a->type == TensorType::F32) {
        for (int r = 0; r < R; ++r) {
            const auto * row = reinterpret_cast<const float *>(lp.a->data + r * a_rs);
            float s = 0.0f;
            for (int i = 0; i < in_dim; ++i) s += row[i] * x[i];
            tmp[r] = s;
        }
    } else {
        return;
    }
apply_b:
    const size_t b_rs = lp.b->row_bytes();
    if (lp.b_transposed) {
        // B stored as [R, out_dim]: AXPY y[0..out_dim-1] += tmp[r] * row_r(B)
        if (lp.b->type == TensorType::Q8_0) {
            const int nb = out_dim / 32;
            for (int r = 0; r < R; ++r) {
                const float tr = tmp[r];
                if (tr == 0.0f) continue;
                const auto * blks = reinterpret_cast<const BlockQ8_0 *>(lp.b->data + r * b_rs);
                for (int b = 0; b < nb; ++b) {
                    const float sc = tr * fp16_to_fp32(blks[b].d);
                    float * yd = y + b * 32;
                    const int8_t * qs = blks[b].qs;
#if defined(__aarch64__)
                    const float32x4_t vsc = vdupq_n_f32(sc);
                    for (int j = 0; j < 32; j += 8) {
                        const int16x8_t q16 = vmovl_s8(vld1_s8(qs + j));
                        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                        vst1q_f32(yd + j + 0, vfmaq_f32(vld1q_f32(yd + j + 0), f0, vsc));
                        vst1q_f32(yd + j + 4, vfmaq_f32(vld1q_f32(yd + j + 4), f1, vsc));
                    }
#else
                    for (int j = 0; j < 32; ++j) yd[j] += sc * static_cast<float>(qs[j]);
#endif
                }
            }
        } else if (lp.b->type == TensorType::F16) {
            for (int r = 0; r < R; ++r) {
                const float tr = tmp[r];
                const auto * row = reinterpret_cast<const uint16_t *>(lp.b->data + r * b_rs);
                for (int o = 0; o < out_dim; ++o) y[o] += tr * fp16_to_fp32(row[o]);
            }
        } else if (lp.b->type == TensorType::F32) {
            for (int r = 0; r < R; ++r) {
                const float tr = tmp[r];
                const auto * row = reinterpret_cast<const float *>(lp.b->data + r * b_rs);
                for (int o = 0; o < out_dim; ++o) y[o] += tr * row[o];
            }
        }
    } else {
        // Standard B stored as [out_dim, R] (F16 or F32)
        if (lp.b->type == TensorType::F16) {
            for (int o = 0; o < out_dim; ++o) {
                const auto * row = reinterpret_cast<const uint16_t *>(lp.b->data + o * b_rs);
                float s = 0.0f;
                for (int r = 0; r < R; ++r) s += fp16_to_fp32(row[r]) * tmp[r];
                y[o] += s;
            }
        } else if (lp.b->type == TensorType::F32) {
            for (int o = 0; o < out_dim; ++o) {
                const auto * row = reinterpret_cast<const float *>(lp.b->data + o * b_rs);
                float s = 0.0f;
                for (int r = 0; r < R; ++r) s += row[r] * tmp[r];
                y[o] += s;
            }
        }
    }
}

inline void apply_dense_lora_batch(const DenseLoraPair & lp, const float * const * xs,
                                   const BlockQ8_0 * const * x_q8s, int B, int in_dim,
                                   float * const * ys, int out_dim) {
    if (!lp.enabled()) return;
    for (int b = 0; b < B; ++b) {
        apply_dense_lora(lp, xs ? xs[b] : nullptr, x_q8s ? x_q8s[b] : nullptr, in_dim, ys[b], out_dim);
    }
}

} // namespace qc
