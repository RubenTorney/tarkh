// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace qc {

// Zero-duplication 1-pass Self-Speculative LoRA adapter (tarat122/inkling-selfspec)
// Binary IKSS v1 format: 24 layers x 5 attention projections (Q, K, V, REL, O),
// rank=64, scale=alpha/r=2.0, quantized in Q8_0 (31.3 MiB) or Q4_0 (16.6 MiB).
struct SelfSpecHeader {
    char magic[4];      // "IKSS"
    uint32_t version;   // 1
    uint32_t n_layers;  // 24
    uint32_t rank;      // 64
    uint32_t n_embd;    // 2304
    uint32_t n_q_dim;   // 3072
    uint32_t n_kv_dim;  // 1024
    uint32_t n_rel_dim; // 384
    float scale;        // 2.0f
    uint32_t quant;     // 0 = Q8_0, 1 = Q4_0
};

class SelfSpecLora {
public:
    enum Mod : int { Q = 0, K = 1, V = 2, REL = 3, O = 4, COUNT = 5 };

    struct ModWeights {
        const uint8_t * a_data = nullptr; // [rank, in_dim]
        const uint8_t * b_data = nullptr; // [out_dim, rank]
        size_t a_row_bytes = 0;
        size_t b_row_bytes = 0;
        int in_dim = 0;
        int out_dim = 0;
    };

    bool load(const std::string & path) {
        clear();
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        SelfSpecHeader hdr {};
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
            std::memcmp(hdr.magic, "IKSS", 4) != 0 ||
            hdr.version != 1 ||
            hdr.n_layers == 0 || hdr.n_layers > 64 ||
            hdr.rank == 0 || (hdr.rank % 32) != 0 ||
            hdr.quant > 1) {
            std::fclose(fp);
            return false;
        }
        hdr_ = hdr;
        type_ = (hdr.quant == 0) ? TensorType::Q8_0 : TensorType::Q4_0;
        const size_t blk_bytes = (hdr.quant == 0) ? sizeof(BlockQ8_0) : sizeof(BlockQ4_0);
        const int in_dims[COUNT]  = {
            static_cast<int>(hdr.n_embd),
            static_cast<int>(hdr.n_embd),
            static_cast<int>(hdr.n_embd),
            static_cast<int>(hdr.n_embd),
            static_cast<int>(hdr.n_q_dim)
        };
        const int out_dims[COUNT] = {
            static_cast<int>(hdr.n_q_dim),
            static_cast<int>(hdr.n_kv_dim),
            static_cast<int>(hdr.n_kv_dim),
            static_cast<int>(hdr.n_rel_dim),
            static_cast<int>(hdr.n_embd)
        };

        size_t total_bytes = 0;
        for (uint32_t l = 0; l < hdr.n_layers; ++l) {
            for (int m = 0; m < COUNT; ++m) {
                if ((in_dims[m] % 32) != 0) { std::fclose(fp); return false; }
                const size_t a_rb = static_cast<size_t>(in_dims[m] / 32) * blk_bytes;
                const size_t b_rb = static_cast<size_t>(hdr.rank / 32) * blk_bytes;
                total_bytes += static_cast<size_t>(hdr.rank) * a_rb + static_cast<size_t>(out_dims[m]) * b_rb;
            }
        }

        buf_.resize(total_bytes);
        if (std::fread(buf_.data(), 1, total_bytes, fp) != total_bytes) {
            std::fclose(fp);
            clear();
            return false;
        }
        std::fclose(fp);

        layers_.resize(hdr.n_layers);
        layer_active_.assign(hdr.n_layers, 0u);
        active_layers_ = 0;
        const uint8_t * ptr = buf_.data();
        for (uint32_t l = 0; l < hdr.n_layers; ++l) {
            bool any_nz = false;
            for (int m = 0; m < COUNT; ++m) {
                auto & mw = layers_[l][m];
                mw.in_dim = in_dims[m];
                mw.out_dim = out_dims[m];
                mw.a_row_bytes = static_cast<size_t>(in_dims[m] / 32) * blk_bytes;
                mw.b_row_bytes = static_cast<size_t>(hdr.rank / 32) * blk_bytes;
                mw.a_data = ptr;
                const size_t a_bytes = static_cast<size_t>(hdr.rank) * mw.a_row_bytes;
                ptr += a_bytes;
                mw.b_data = ptr;
                const size_t b_bytes = static_cast<size_t>(out_dims[m]) * mw.b_row_bytes;
                ptr += b_bytes;
                if (!any_nz) {
                    // Check block fp16 scales (first 2 bytes of each BlockQ4_0 / BlockQ8_0) for non-zero weights
                    for (size_t off = 0; off + 2 <= a_bytes; off += blk_bytes) {
                        if ((mw.a_data[off] | (mw.a_data[off + 1] & 0x7Fu)) != 0) { any_nz = true; break; }
                    }
                }
            }
            if (any_nz) { layer_active_[l] = 1u; ++active_layers_; }
        }
        loaded_ = true;
        return true;
    }

    void clear() {
        loaded_ = false;
        active_layers_ = 0;
        buf_.clear();
        layers_.clear();
        layer_active_.clear();
    }

    bool loaded() const { return loaded_; }
    int active_layers() const { return active_layers_; }
    bool layer_is_active(int layer) const {
        return layer >= 0 && layer < static_cast<int>(layer_active_.size()) && layer_active_[static_cast<size_t>(layer)] != 0u;
    }
    const SelfSpecHeader & header() const { return hdr_; }
    TensorType type() const { return type_; }
    size_t bytes() const { return buf_.size(); }

    // Apply y += scale * (B @ (A @ x_q8)) for a single token (fast inline / parallel!).
    void add_delta(int layer, Mod mod, const BlockQ8_0 * x_q8, float * y, ThreadPool * pool = nullptr) const {
        if (!loaded_ || !layer_is_active(layer)) return;
        const auto & mw = layers_[static_cast<size_t>(layer)][mod];
        const int R = static_cast<int>(hdr_.rank);
        const float scale = hdr_.scale;

        alignas(64) float h[128];
        alignas(64) BlockQ8_0 h_q8[4];
        matvec_rows(type_, mw.a_data, mw.a_row_bytes, mw.in_dim, 0, R, nullptr, x_q8, nullptr, h);
        for (int r = 0; r < R; ++r) h[r] *= scale;
        quantize_q8_0(h, h_q8, R);

        auto apply_rows = [&](int r0, int r1) {
            alignas(64) float tmp[256];
            int r = r0;
            while (r < r1) {
                const int e = std::min(r1, r + 256);
                if (R == 64 && type_ == TensorType::Q8_0) {
                    matvec_q8_0_k64(mw.b_data, mw.b_row_bytes, r, e, h_q8, tmp - r);
                } else if (R == 64 && type_ == TensorType::Q4_0) {
                    matvec_q4_0_k64(mw.b_data, mw.b_row_bytes, r, e, h_q8, tmp - r);
                } else {
                    matvec_rows(type_, mw.b_data, mw.b_row_bytes, R, r, e, nullptr, h_q8, nullptr, tmp - r);
                }
                for (int i = 0; i < e - r; ++i) y[r + i] += tmp[i];
                r = e;
            }
        };

        if (pool && mw.out_dim >= 1024) {
            pool->parallel_steal(mw.out_dim, 256, apply_rows);
        } else {
            apply_rows(0, mw.out_dim);
        }
    }

    // Apply fused Q/K/V/REL LoRA deltas for single token in 1 parallel dispatch!
    void add_qkv_rel_deltas(int layer, const BlockQ8_0 * q8_q, const BlockQ8_0 * q8_k, const BlockQ8_0 * q8_v,
                            float * q_out, float * k_out, float * v_out, float * rel_out,
                            ThreadPool & pool) const {
        if (!loaded_ || !layer_is_active(layer)) return;
        const auto & L = layers_[static_cast<size_t>(layer)];
        const int R = static_cast<int>(hdr_.rank);
        const float scale = hdr_.scale;
        const BlockQ8_0 * ins[4] = { q8_q, q8_k, q8_v, q8_q };
        float * outs[4] = { q_out, k_out, v_out, rel_out };

        alignas(64) float h[4][128];
        alignas(64) BlockQ8_0 h_q8[4][4];
        // Step 1: 4 x 64 = 256 tiny rows for A_q, A_k, A_v, A_rel in ONE parallel dispatch
        pool.parallel_steal(4 * R, 32, [&](int r0, int r1) {
            int r = r0;
            while (r < r1) {
                const int m = r / R;
                const int off = m * R;
                const int e = std::min(r1, off + R);
                matvec_rows(type_, L[m].a_data, L[m].a_row_bytes, L[m].in_dim,
                            r - off, e - off, nullptr, ins[m], nullptr, h[m]);
                r = e;
            }
        });
        for (int m = 0; m < 4; ++m) {
            for (int r = 0; r < R; ++r) h[m][r] *= scale;
            quantize_q8_0(h[m], h_q8[m], R);
        }
        // Step 2: 3072 + 1024 + 1024 + 384 = 5504 rows for B_q, B_k, B_v, B_rel in ONE parallel dispatch
        const int d0 = L[Q].out_dim;
        const int d1 = d0 + L[K].out_dim;
        const int d2 = d1 + L[V].out_dim;
        const int d3 = d2 + L[REL].out_dim;
        pool.parallel_steal(d3, 256, [&](int r0, int r1) {
            alignas(64) float tmp[256];
            int r = r0;
            while (r < r1) {
                int m = 0, base = 0, lim = d0;
                if (r < d0)      { m = Q;   base = 0;  lim = d0; }
                else if (r < d1) { m = K;   base = d0; lim = d1; }
                else if (r < d2) { m = V;   base = d1; lim = d2; }
                else             { m = REL; base = d2; lim = d3; }
                const int e = std::min({r1, lim, r + 256});
                const int i0 = r - base, i1 = e - base;
                if (R == 64 && type_ == TensorType::Q8_0) {
                    matvec_q8_0_k64(L[m].b_data, L[m].b_row_bytes, i0, i1, h_q8[m], tmp - i0);
                } else if (R == 64 && type_ == TensorType::Q4_0) {
                    matvec_q4_0_k64(L[m].b_data, L[m].b_row_bytes, i0, i1, h_q8[m], tmp - i0);
                } else {
                    matvec_rows(type_, L[m].b_data, L[m].b_row_bytes, R, i0, i1, nullptr, h_q8[m], nullptr, tmp - i0);
                }
                float * dst = outs[m];
                for (int i = 0; i < i1 - i0; ++i) dst[i0 + i] += tmp[i];
                r = e;
            }
        });
    }

    // Batched version: y[b] += scale * (B @ (A @ x_q8[b])) for b = 0..B-1
    void add_delta_batch(int layer, Mod mod, const BlockQ8_0 * const * x_q8, int B,
                         float * const * y, ThreadPool & pool) const {
        if (!loaded_ || B <= 0 || !layer_is_active(layer)) return;
        const auto & mw = layers_[static_cast<size_t>(layer)][mod];
        const int R = static_cast<int>(hdr_.rank);
        const float scale = hdr_.scale;

        std::vector<std::vector<float>> h(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(R)));
        std::vector<float *> h_ptrs(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) h_ptrs[b] = h[b].data();

        pool.parallel_steal(R, 16, [&](int r0, int r1) {
            matvec_rows_batch(type_, mw.a_data, mw.a_row_bytes, mw.in_dim, r0, r1, nullptr, x_q8, nullptr, B, h_ptrs.data());
        });
        std::vector<std::vector<BlockQ8_0>> h_q8(static_cast<size_t>(B), std::vector<BlockQ8_0>(static_cast<size_t>(R / 32)));
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < R; ++r) h[b][r] *= scale;
            quantize_q8_0(h[b].data(), h_q8[b].data(), R);
        }

        pool.parallel_steal(mw.out_dim, 128, [&](int r0, int r1) {
            alignas(64) float tmp[128];
            int r = r0;
            while (r < r1) {
                const int e = std::min(r1, r + 128);
                for (int b = 0; b < B; ++b) {
                    if (R == 64 && type_ == TensorType::Q8_0) {
                        matvec_q8_0_k64(mw.b_data, mw.b_row_bytes, r, e, h_q8[b].data(), tmp - r);
                    } else if (R == 64 && type_ == TensorType::Q4_0) {
                        matvec_q4_0_k64(mw.b_data, mw.b_row_bytes, r, e, h_q8[b].data(), tmp - r);
                    } else {
                        matvec_rows(type_, mw.b_data, mw.b_row_bytes, R, r, e, nullptr, h_q8[b].data(), nullptr, tmp - r);
                    }
                    float * dst = y[b];
                    for (int i = 0; i < e - r; ++i) dst[r + i] += tmp[i];
                }
                r = e;
            }
        });
    }

private:
    bool loaded_ = false;
    int active_layers_ = 0;
    SelfSpecHeader hdr_ {};
    TensorType type_ = TensorType::Q8_0;
    std::vector<uint8_t> buf_;
    std::vector<std::array<ModWeights, COUNT>> layers_;
    std::vector<uint8_t> layer_active_;
};

} // namespace qc
