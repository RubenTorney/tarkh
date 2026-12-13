// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Self-contained image decoder (JPEG/PNG/BMP/GIF/TGA/etc.), zero-warning static inclusion.
#if !defined(QUANTA_STBI_INCLUDED)
#define QUANTA_STBI_INCLUDED
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#include "stb_image.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif

namespace qc {

// ============================================================================
// Base64 & Data-URI Helpers (standard + URL-safe, ignores ASCII whitespace)
// ============================================================================
inline std::vector<uint8_t> base64_decode(std::string_view input) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    out.reserve((input.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : input) {
        if (c == '=') break;
        const int8_t v = kDec[c];
        if (v < 0) continue;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

// Decodes either a "data:image/...;base64,..." URI or raw base64 payload into bytes.
inline bool decode_image_data_uri(std::string_view url, std::vector<uint8_t> & out_bytes) {
    out_bytes.clear();
    if (url.empty()) return false;
    std::string_view payload = url;
    if (url.size() >= 5 && url.substr(0, 5) == "data:") {
        const size_t comma = url.find(',');
        if (comma == std::string_view::npos) return false;
        const std::string_view meta = url.substr(0, comma);
        if (meta.find(";base64") == std::string_view::npos) return false;
        payload = url.substr(comma + 1);
    }
    out_bytes = base64_decode(payload);
    return !out_bytes.empty();
}

// ============================================================================
// Exact Qwen3-VL / Qwen4 smart_resize (matches transformers & llama.cpp mtmd)
// Returns {target_width, target_height}, both multiples of factor (= 32).
// ============================================================================
inline std::pair<int, int> qwen4_smart_resize(int width, int height, int factor,
                                              int64_t min_pixels, int64_t max_pixels) {
    if (width <= 0 || height <= 0 || factor <= 0) {
        return {std::max(1, factor), std::max(1, factor)};
    }
    const double h = static_cast<double>(height);
    const double w = static_cast<double>(width);
    int h_bar = static_cast<int>(std::nearbyint(h / factor)) * factor;
    int w_bar = static_cast<int>(std::nearbyint(w / factor)) * factor;
    if (static_cast<int64_t>(h_bar) * static_cast<int64_t>(w_bar) > max_pixels) {
        const double beta = std::sqrt((h * w) / static_cast<double>(max_pixels));
        h_bar = static_cast<int>(std::floor(h / beta / factor)) * factor;
        w_bar = static_cast<int>(std::floor(w / beta / factor)) * factor;
    } else if (static_cast<int64_t>(h_bar) * static_cast<int64_t>(w_bar) < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (h * w));
        h_bar = static_cast<int>(std::ceil(h * beta / factor)) * factor;
        w_bar = static_cast<int>(std::ceil(w * beta / factor)) * factor;
    }
    return {std::max(factor, w_bar), std::max(factor, h_bar)};
}

// ============================================================================
// Pillow-Exact Separable Bicubic RGB Resize (a = -0.5, 22-bit fixed-point)
// Matches PIL.Image.BICUBIC and llama.cpp mtmd-image.cpp pixel-for-pixel.
// ============================================================================
inline void qwen4_resize_rgb_bicubic(const uint8_t * src, int in_w, int in_h,
                                     uint8_t * dst, int out_w, int out_h) {
    if (in_w == out_w && in_h == out_h) {
        std::memcpy(dst, src, static_cast<size_t>(in_w) * static_cast<size_t>(in_h) * 3u);
        return;
    }
    constexpr int kPrecBits = 22;
    auto cubic = [](double x) -> double {
        if (x < 0.0) x = -x;
        constexpr double a = -0.5;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    };
    auto clip8 = [](int v) -> uint8_t {
        return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
    };
    auto build_table = [&](int in_sz, int out_sz,
                           std::vector<int> & bounds, std::vector<int32_t> & weights) -> int {
        const double scale = static_cast<double>(in_sz) / static_cast<double>(out_sz);
        const double fscale = std::max(1.0, scale);
        const double support = 2.0 * fscale;
        const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
        bounds.resize(static_cast<size_t>(out_sz) * 2u);
        weights.assign(static_cast<size_t>(out_sz) * static_cast<size_t>(ksize), 0);
        std::vector<double> tmp(static_cast<size_t>(ksize));
        const double fxp = static_cast<double>(1 << kPrecBits);
        for (int xx = 0; xx < out_sz; ++xx) {
            const double center = (xx + 0.5) * scale;
            const double inv_fs = 1.0 / fscale;
            int xmin = static_cast<int>(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = static_cast<int>(center + support + 0.5);
            if (xmax > in_sz) xmax = in_sz;
            const int cnt = xmax - xmin;
            double ww = 0.0;
            for (int x = 0; x < cnt; ++x) {
                const double w = cubic((x + xmin - center + 0.5) * inv_fs);
                tmp[static_cast<size_t>(x)] = w;
                ww += w;
            }
            if (ww != 0.0) {
                const double inv_ww = 1.0 / ww;
                for (int x = 0; x < cnt; ++x) {
                    const double norm_w = tmp[static_cast<size_t>(x)] * inv_ww;
                    const double r = norm_w * fxp + (norm_w < 0.0 ? -0.5 : 0.5);
                    weights[static_cast<size_t>(xx) * ksize + x] = static_cast<int32_t>(r);
                }
            }
            bounds[static_cast<size_t>(xx) * 2u + 0u] = xmin;
            bounds[static_cast<size_t>(xx) * 2u + 1u] = cnt;
        }
        return ksize;
    };

    std::vector<int> h_bounds, v_bounds;
    std::vector<int32_t> h_weights, v_weights;
    const int h_ks = build_table(in_w, out_w, h_bounds, h_weights);
    const int v_ks = build_table(in_h, out_h, v_bounds, v_weights);

    // Horizontal pass: [in_h, in_w, 3] -> [in_h, out_w, 3]
    std::vector<uint8_t> tmp(static_cast<size_t>(in_h) * static_cast<size_t>(out_w) * 3u);
    for (int y = 0; y < in_h; ++y) {
        const uint8_t * srow = src + static_cast<size_t>(y) * in_w * 3u;
        uint8_t * drow = tmp.data() + static_cast<size_t>(y) * out_w * 3u;
        for (int xx = 0; xx < out_w; ++xx) {
            const int xmin = h_bounds[static_cast<size_t>(xx) * 2u + 0u];
            const int xcnt = h_bounds[static_cast<size_t>(xx) * 2u + 1u];
            const int32_t * k = &h_weights[static_cast<size_t>(xx) * h_ks];
            const uint8_t * p = srow + static_cast<size_t>(xmin) * 3u;
            int32_t s0 = 1 << (kPrecBits - 1);
            int32_t s1 = 1 << (kPrecBits - 1);
            int32_t s2 = 1 << (kPrecBits - 1);
            for (int x = 0; x < xcnt; ++x) {
                const int32_t w = k[x];
                s0 += p[0] * w;
                s1 += p[1] * w;
                s2 += p[2] * w;
                p += 3;
            }
            drow[xx * 3 + 0] = clip8(s0 >> kPrecBits);
            drow[xx * 3 + 1] = clip8(s1 >> kPrecBits);
            drow[xx * 3 + 2] = clip8(s2 >> kPrecBits);
        }
    }

    // Vertical pass: [in_h, out_w, 3] -> [out_h, out_w, 3]
    const size_t row_stride = static_cast<size_t>(out_w) * 3u;
    for (int yy = 0; yy < out_h; ++yy) {
        const int ymin = v_bounds[static_cast<size_t>(yy) * 2u + 0u];
        const int ycnt = v_bounds[static_cast<size_t>(yy) * 2u + 1u];
        const int32_t * k = &v_weights[static_cast<size_t>(yy) * v_ks];
        uint8_t * drow = dst + static_cast<size_t>(yy) * row_stride;
        for (int x = 0; x < out_w; ++x) {
            int32_t s0 = 1 << (kPrecBits - 1);
            int32_t s1 = 1 << (kPrecBits - 1);
            int32_t s2 = 1 << (kPrecBits - 1);
            const uint8_t * p = tmp.data() + static_cast<size_t>(ymin) * row_stride + static_cast<size_t>(x) * 3u;
            for (int y = 0; y < ycnt; ++y) {
                const int32_t w = k[y];
                s0 += p[0] * w;
                s1 += p[1] * w;
                s2 += p[2] * w;
                p += row_stride;
            }
            drow[x * 3 + 0] = clip8(s0 >> kPrecBits);
            drow[x * 3 + 1] = clip8(s1 >> kPrecBits);
            drow[x * 3 + 2] = clip8(s2 >> kPrecBits);
        }
    }
}

// ============================================================================
// Bilinear Position Embedding Interpolation (align_corners = true) + 2x2 Merge Interleave
// Matches GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS in qwen3vl.cpp.
// ============================================================================
inline void qwen4_interpolate_pos_embd(const float * src_grid, int src_side, int n_embd,
                                       int dst_w, int dst_h, int merge,
                                       float * dst_interleaved) {
    const float sf_x = (dst_w > 1 && src_side > 1)
        ? static_cast<float>(dst_w - 1) / static_cast<float>(src_side - 1)
        : static_cast<float>(dst_w) / static_cast<float>(src_side);
    const float sf_y = (dst_h > 1 && src_side > 1)
        ? static_cast<float>(dst_h - 1) / static_cast<float>(src_side - 1)
        : static_cast<float>(dst_h) / static_cast<float>(src_side);
    const int pw = dst_w / merge;
    const int ph = dst_h / merge;
    int ptr = 0;
    for (int ty = 0; ty < ph; ++ty) {
        for (int tx = 0; tx < pw; ++tx) {
            for (int dy_m = 0; dy_m < merge; ++dy_m) {
                for (int dx_m = 0; dx_m < merge; ++dx_m) {
                    const int y = ty * merge + dy_m;
                    const int x = tx * merge + dx_m;
                    const float sy = static_cast<float>(y) / sf_y;
                    const float sx = static_cast<float>(x) / sf_x;
                    int y0 = static_cast<int>(std::floor(sy));
                    int x0 = static_cast<int>(std::floor(sx));
                    int y1 = std::min(src_side - 1, std::max(0, y0 + 1));
                    int x1 = std::min(src_side - 1, std::max(0, x0 + 1));
                    y0 = std::min(src_side - 1, std::max(0, y0));
                    x0 = std::min(src_side - 1, std::max(0, x0));
                    const float wy = std::min(1.0f, std::max(0.0f, sy - static_cast<float>(y0)));
                    const float wx = std::min(1.0f, std::max(0.0f, sx - static_cast<float>(x0)));
                    const float w00 = (1.0f - wx) * (1.0f - wy);
                    const float w10 = wx * (1.0f - wy);
                    const float w01 = (1.0f - wx) * wy;
                    const float w11 = wx * wy;
                    const float * p00 = src_grid + static_cast<size_t>(y0 * src_side + x0) * n_embd;
                    const float * p10 = src_grid + static_cast<size_t>(y0 * src_side + x1) * n_embd;
                    const float * p01 = src_grid + static_cast<size_t>(y1 * src_side + x0) * n_embd;
                    const float * p11 = src_grid + static_cast<size_t>(y1 * src_side + x1) * n_embd;
                    float * out = dst_interleaved + static_cast<size_t>(ptr) * n_embd;
                    for (int c = 0; c < n_embd; ++c) {
                        out[c] = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
                    }
                    ++ptr;
                }
            }
        }
    }
}

// ============================================================================
// Exact 2D Vision M-RoPE (GGML_ROPE_TYPE_VISION, theta_base = 10000)
// For d_head = 72 (half = 36, quarter = 18):
//   inv_freq[k] = theta_base^(-2*k / half) for k = 0..quarter-1
//   pairs [0..quarter-1]        rotate (v[k], v[k+half]) with angle pos_y * inv_freq[k]
//   pairs [quarter..half-1]     rotate (v[quarter+k], v[quarter+k+half]) with angle pos_x * inv_freq[k]
// ============================================================================
inline void qwen4_apply_vision_rope_2d(float * vec, int d_head, int pos_y, int pos_x,
                                       float theta_base = 10000.0f) {
    const int half = d_head / 2;
    const int quarter = d_head / 4;
    for (int k = 0; k < quarter; ++k) {
        const float inv_f = std::pow(theta_base, -2.0f * static_cast<float>(k) / static_cast<float>(half));
        const float ang_y = static_cast<float>(pos_y) * inv_f;
        const float cy = std::cos(ang_y), sy = std::sin(ang_y);
        const float y0 = vec[k], y1 = vec[k + half];
        vec[k]        = y0 * cy - y1 * sy;
        vec[k + half] = y0 * sy + y1 * cy;

        const float ang_x = static_cast<float>(pos_x) * inv_f;
        const float cx = std::cos(ang_x), sx = std::sin(ang_x);
        const float x0 = vec[quarter + k], x1 = vec[quarter + k + half];
        vec[quarter + k]        = x0 * cx - x1 * sx;
        vec[quarter + k + half] = x0 * sx + x1 * cx;
    }
}

// ============================================================================
// Qwen4 / Qwen3-VL Vision Encoder (27-layer ViT + 2D M-RoPE + 2x2 Merger)
// ============================================================================
struct Qwen4VisionConfig {
    int n_layer = 27;
    int n_embd = 1152;
    int n_head = 16;
    int d_head = 72;
    int n_ff = 4304;
    int patch_size = 16;
    int spatial_merge_size = 2;
    int projection_dim = 2048;
    int image_size = 768;
    float ln_eps = 1e-6f;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3]  = {0.5f, 0.5f, 0.5f};
    bool use_gelu = true;
    bool use_gelu_erf = false;
    int64_t min_pixels = 8LL * 32LL * 32LL;    // 8 merged tokens min
    int64_t max_pixels = 512LL * 512LL;        // 256 merged tokens (1024 patches) mobile-friendly default
    std::string projector_type = "qwen3vl_merger";
};

struct Qwen4EncodedImage {
    std::vector<float> embeddings; // [grid_t * grid_h * grid_w * projection_dim]
    int grid_t = 1;
    int grid_h = 0;
    int grid_w = 0;
    int resized_w = 0;
    int resized_h = 0;
    int orig_w = 0;
    int orig_h = 0;
    double encode_ms = 0.0;

    int n_tokens() const { return grid_t * grid_h * grid_w; }
};

class Qwen4Vision {
public:
    Qwen4Vision() = default;

    bool loaded() const { return loaded_ || !lazy_path_.empty(); }
    bool resident() const { return loaded_; }
    const Qwen4VisionConfig & config() const { return cfg_; }
    void set_max_pixels(int64_t max_px) {
        if (max_px >= cfg_.min_pixels) cfg_.max_pixels = max_px;
        if (!lazy_path_.empty() && max_px >= cfg_.min_pixels) lazy_max_pixels_ = max_px;
    }

    // Tarkh v2.1 Zero-RAM-Overhead Lazy Vision:
    // Validates the mmproj file exists (0 bytes mmap/RSS!) and defers loading the ~586 MiB ViT
    // until an actual image attachment arrives, then immediately munmap()s it after projection.
    bool configure_lazy(const std::string & mmproj_path, int64_t max_pixels_override = 0) {
        unload();
        std::ifstream test_f(mmproj_path, std::ios::binary);
        if (!test_f.good()) {
            throw std::runtime_error("Qwen4Vision: cannot open lazy mmproj file: " + mmproj_path);
        }
        lazy_path_ = mmproj_path;
        lazy_max_pixels_ = max_pixels_override;
        if (max_pixels_override > 0) cfg_.max_pixels = std::max(cfg_.min_pixels, max_pixels_override);
        return true;
    }

    // Immediately unmaps mmproj GGUF and releases all ViT weight buffers back to the OS (+586 MiB).
    void unload() const {
        loaded_ = false;
        layers_.clear();
        layers_.shrink_to_fit();
        patch_w_merged_.clear();
        patch_w_merged_.shrink_to_fit();
        patch_bias_.clear();
        patch_bias_.shrink_to_fit();
        pos_embd_owned_.clear();
        pos_embd_owned_.shrink_to_fit();
        pos_embd_ptr_ = nullptr;
        post_ln_w_.clear();
        post_ln_b_.clear();
        mm0_w_ = nullptr;
        mm0_b_.clear();
        mm2_w_ = nullptr;
        mm2_b_.clear();
        rope_inv_freq_.clear();
        gguf_.close();
    }

    bool load(const std::string & mmproj_path, int64_t max_pixels_override = 0) const {
        loaded_ = false;
        gguf_.open(mmproj_path);

        cfg_ = Qwen4VisionConfig{};
        cfg_.projector_type     = gguf_.get_str("clip.projector_type", "qwen3vl_merger");
        cfg_.n_layer            = static_cast<int>(gguf_.get_u32("clip.vision.block_count", 27));
        cfg_.n_embd             = static_cast<int>(gguf_.get_u32("clip.vision.embedding_length", 1152));
        cfg_.n_head             = static_cast<int>(gguf_.get_u32("clip.vision.attention.head_count", 16));
        cfg_.n_ff               = static_cast<int>(gguf_.get_u32("clip.vision.feed_forward_length", 4304));
        cfg_.patch_size         = static_cast<int>(gguf_.get_u32("clip.vision.patch_size", 16));
        cfg_.spatial_merge_size = static_cast<int>(gguf_.get_u32("clip.vision.spatial_merge_size", 2));
        cfg_.projection_dim     = static_cast<int>(gguf_.get_u32("clip.vision.projection_dim", 2048));
        cfg_.image_size         = static_cast<int>(gguf_.get_u32("clip.vision.image_size", 768));
        cfg_.ln_eps             = gguf_.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        cfg_.use_gelu           = gguf_.get_bool("clip.use_gelu", true);
        cfg_.use_gelu_erf       = gguf_.get_bool("clip.use_gelu_erf", false);
        cfg_.d_head             = cfg_.n_embd / std::max(1, cfg_.n_head);

        if (const auto * m = gguf_.get_kv("clip.vision.image_mean"); m && m->arr_f.size() >= 3) {
            for (int c = 0; c < 3; ++c) cfg_.image_mean[c] = m->arr_f[static_cast<size_t>(c)];
        }
        if (const auto * s = gguf_.get_kv("clip.vision.image_std"); s && s->arr_f.size() >= 3) {
            for (int c = 0; c < 3; ++c) cfg_.image_std[c] = s->arr_f[static_cast<size_t>(c)];
        }
        const int64_t factor = static_cast<int64_t>(cfg_.patch_size) * cfg_.spatial_merge_size;
        cfg_.min_pixels = 8LL * factor * factor;
        const uint32_t kv_min = gguf_.get_u32("clip.vision.image_min_pixels", 0);
        if (kv_min > 0) cfg_.min_pixels = kv_min;
        if (max_pixels_override > 0) {
            cfg_.max_pixels = std::max(cfg_.min_pixels, max_pixels_override);
        } else {
            const uint32_t kv_max = gguf_.get_u32("clip.vision.image_max_pixels", 0);
            if (kv_max > 0) cfg_.max_pixels = std::min<int64_t>(kv_max, 589824LL);
        }

        if (cfg_.spatial_merge_size != 2 || (cfg_.d_head % 4) != 0) {
            throw std::runtime_error("Qwen4Vision: unsupported spatial_merge_size or d_head");
        }

        // Load & merge patch_embd.weight + patch_embd.weight.1 once (temporal_patch_size=2 for still images)
        const TensorInfo & pw0 = gguf_.require("v.patch_embd.weight");
        const TensorInfo * pw1 = gguf_.find("v.patch_embd.weight.1");
        const size_t patch_elems = static_cast<size_t>(cfg_.n_embd) * 3u *
                                   static_cast<size_t>(cfg_.patch_size) * static_cast<size_t>(cfg_.patch_size);
        patch_w_merged_.assign(patch_elems, 0.0f);
        read_tensor_f32(pw0, patch_w_merged_.data(), patch_elems);
        if (pw1) {
            std::vector<float> tmp1(patch_elems);
            read_tensor_f32(*pw1, tmp1.data(), patch_elems);
            for (size_t i = 0; i < patch_elems; ++i) patch_w_merged_[i] += tmp1[i];
        }
        patch_bias_ = read_vec_f32(gguf_.find("v.patch_embd.bias"), cfg_.n_embd, 0.0f);

        // Learned position embeddings [n_embd, src_side^2]
        const TensorInfo & pe = gguf_.require("v.position_embd.weight");
        pos_grid_side_ = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pe.ne[1]))));
        if (static_cast<uint64_t>(pos_grid_side_) * static_cast<uint64_t>(pos_grid_side_) != pe.ne[1] ||
            static_cast<int>(pe.ne[0]) != cfg_.n_embd) {
            throw std::runtime_error("Qwen4Vision: unexpected v.position_embd.weight shape");
        }
        if (pe.type == TensorType::F32) {
            pos_embd_ptr_ = reinterpret_cast<const float *>(pe.data);
            pos_embd_owned_.clear();
        } else {
            const size_t pe_elems = static_cast<size_t>(pe.ne[0]) * static_cast<size_t>(pe.ne[1]);
            pos_embd_owned_.resize(pe_elems);
            read_tensor_f32(pe, pos_embd_owned_.data(), pe_elems);
            pos_embd_ptr_ = pos_embd_owned_.data();
        }

        // 27 ViT layers
        layers_.clear();
        layers_.resize(static_cast<size_t>(cfg_.n_layer));
        for (int il = 0; il < cfg_.n_layer; ++il) {
            auto & ly = layers_[static_cast<size_t>(il)];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            ly.ln1_w      = read_vec_f32(&gguf_.require(p + "ln1.weight"), cfg_.n_embd, 1.0f);
            ly.ln1_b      = read_vec_f32(gguf_.find(p + "ln1.bias"),       cfg_.n_embd, 0.0f);
            ly.attn_qkv_w = &gguf_.require(p + "attn_qkv.weight");
            ly.attn_qkv_b = read_vec_f32(gguf_.find(p + "attn_qkv.bias"),  3 * cfg_.n_embd, 0.0f);
            ly.attn_out_w = &gguf_.require(p + "attn_out.weight");
            ly.attn_out_b = read_vec_f32(gguf_.find(p + "attn_out.bias"),  cfg_.n_embd, 0.0f);
            ly.ln2_w      = read_vec_f32(&gguf_.require(p + "ln2.weight"), cfg_.n_embd, 1.0f);
            ly.ln2_b      = read_vec_f32(gguf_.find(p + "ln2.bias"),       cfg_.n_embd, 0.0f);
            ly.ffn_up_w   = &gguf_.require(p + "ffn_up.weight");
            ly.ffn_up_b   = read_vec_f32(gguf_.find(p + "ffn_up.bias"),    cfg_.n_ff, 0.0f);
            ly.ffn_down_w = &gguf_.require(p + "ffn_down.weight");
            ly.ffn_down_b = read_vec_f32(gguf_.find(p + "ffn_down.bias"),  cfg_.n_embd, 0.0f);
        }

        // Post-LN + 2x2 Merger MLP (mm.0 -> GELU -> mm.2)
        if (const TensorInfo * plw = gguf_.find("v.post_ln.weight")) {
            has_post_ln_ = true;
            post_ln_w_ = read_vec_f32(plw, cfg_.n_embd, 1.0f);
            post_ln_b_ = read_vec_f32(gguf_.find("v.post_ln.bias"), cfg_.n_embd, 0.0f);
        } else {
            has_post_ln_ = false;
        }
        const int merge_dim = cfg_.n_embd * cfg_.spatial_merge_size * cfg_.spatial_merge_size;
        mm0_w_ = &gguf_.require("mm.0.weight");
        mm0_b_ = read_vec_f32(gguf_.find("mm.0.bias"), static_cast<int>(mm0_w_->ne[1]), 0.0f);
        mm2_w_ = &gguf_.require("mm.2.weight");
        mm2_b_ = read_vec_f32(gguf_.find("mm.2.bias"), static_cast<int>(mm2_w_->ne[1]), 0.0f);
        if (static_cast<int>(mm0_w_->ne[0]) != merge_dim) {
            throw std::runtime_error("Qwen4Vision: unexpected mm.0.weight input dim");
        }
        cfg_.projection_dim = static_cast<int>(mm2_w_->ne[1]);

        // Precompute 2D Vision RoPE inverse frequencies (theta = 10000, dim = d_head / 2)
        const int half = cfg_.d_head / 2;
        const int quarter = cfg_.d_head / 4;
        rope_inv_freq_.resize(static_cast<size_t>(quarter));
        for (int k = 0; k < quarter; ++k) {
            rope_inv_freq_[static_cast<size_t>(k)] =
                std::pow(10000.0f, -2.0f * static_cast<float>(k) / static_cast<float>(half));
        }

        loaded_ = true;
        return true;
    }

    // Encode raw image file bytes (JPEG/PNG/BMP/GIF) -> [n_tokens, projection_dim]
    Qwen4EncodedImage encode_bytes(const uint8_t * data, size_t len, ThreadPool & pool) const {
        if (!loaded()) throw std::runtime_error("Qwen4Vision: not loaded");
        if (!data || len == 0) throw std::runtime_error("Qwen4Vision: empty image bytes");

        int orig_w = 0, orig_h = 0, comp = 0;
        unsigned char * rgb = stbi_load_from_memory(data, static_cast<int>(len), &orig_w, &orig_h, &comp, 3);
        if (!rgb) {
            const char * reason = stbi_failure_reason();
            throw std::runtime_error(std::string("Qwen4Vision: stbi decode failed: ") + (reason ? reason : "unknown"));
        }
        Qwen4EncodedImage res;
        try {
            res = encode_rgb(rgb, orig_w, orig_h, pool);
        } catch (...) {
            stbi_image_free(rgb);
            throw;
        }
        stbi_image_free(rgb);
        return res;
    }

    // Encode image file from disk -> [n_tokens, projection_dim]
    Qwen4EncodedImage encode_file(const std::string & path, ThreadPool & pool) const {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Qwen4Vision: cannot open image file: " + path);
        const std::streamsize sz = ifs.tellg();
        if (sz <= 0) throw std::runtime_error("Qwen4Vision: empty image file: " + path);
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (!ifs.read(reinterpret_cast<char *>(bytes.data()), sz)) {
            throw std::runtime_error("Qwen4Vision: failed reading image file: " + path);
        }
        return encode_bytes(bytes.data(), bytes.size(), pool);
    }

    // Encode interleaved RGB uint8 image -> [n_tokens, projection_dim]
    Qwen4EncodedImage encode_rgb(const uint8_t * rgb, int orig_w, int orig_h, ThreadPool & pool) const {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();

        struct LazyEvictGuard {
            const Qwen4Vision * self;
            bool should_unload;
            ~LazyEvictGuard() {
                if (should_unload && self) self->unload();
            }
        };
        const bool was_lazy = (!loaded_ && !lazy_path_.empty());
        LazyEvictGuard evict_guard{this, was_lazy};
        if (was_lazy) {
            load(lazy_path_, lazy_max_pixels_);
        }

        if (!loaded_) throw std::runtime_error("Qwen4Vision: not loaded");
        const int ps = cfg_.patch_size;
        const int ms = cfg_.spatial_merge_size;
        const int factor = ps * ms; // 32
        const int C = cfg_.n_embd;  // 1152
        const int nh = cfg_.n_head; // 16
        const int dh = cfg_.d_head; // 72
        const int half = dh / 2;    // 36
        const int quarter = dh / 4; // 18
        const int n_ff = cfg_.n_ff; // 4304

        const auto [rw, rh] = qwen4_smart_resize(orig_w, orig_h, factor, cfg_.min_pixels, cfg_.max_pixels);
        std::vector<uint8_t> resized(static_cast<size_t>(rw) * static_cast<size_t>(rh) * 3u);
        qwen4_resize_rgb_bicubic(rgb, orig_w, orig_h, resized.data(), rw, rh);

        const int W_p = rw / ps;
        const int H_p = rh / ps;
        const int pw  = W_p / ms;
        const int ph  = H_p / ms;
        const int n_pos = W_p * H_p;
        const int n_img_tok = pw * ph;
        const int patch_dim = 3 * ps * ps; // 768

        // 1. Extract normalized patches in exact 2x2 spatial-merge order (ty, tx, dy, dx)
        //    AND record (pos_y, pos_x) for 2D Vision M-RoPE!
        std::vector<float> patch_in(static_cast<size_t>(n_pos) * static_cast<size_t>(patch_dim));
        std::vector<int> pos_y(static_cast<size_t>(n_pos));
        std::vector<int> pos_x(static_cast<size_t>(n_pos));
        const float inv255 = 1.0f / 255.0f;
        const float inv_std[3] = {1.0f / cfg_.image_std[0], 1.0f / cfg_.image_std[1], 1.0f / cfg_.image_std[2]};
        const float mean[3]    = {cfg_.image_mean[0], cfg_.image_mean[1], cfg_.image_mean[2]};
        {
            int ptr = 0;
            for (int ty = 0; ty < ph; ++ty) {
                for (int tx = 0; tx < pw; ++tx) {
                    for (int dy = 0; dy < ms; ++dy) {
                        for (int dx = 0; dx < ms; ++dx) {
                            const int py = ty * ms + dy;
                            const int px = tx * ms + dx;
                            pos_y[static_cast<size_t>(ptr)] = py;
                            pos_x[static_cast<size_t>(ptr)] = px;
                            float * dst = patch_in.data() + static_cast<size_t>(ptr) * patch_dim;
                            const int y_base = py * ps;
                            const int x_base = px * ps;
                            for (int c = 0; c < 3; ++c) {
                                float * plane = dst + static_cast<size_t>(c) * (ps * ps);
                                for (int ky = 0; ky < ps; ++ky) {
                                    const uint8_t * srow = resized.data() +
                                        (static_cast<size_t>(y_base + ky) * rw + x_base) * 3u;
                                    for (int kx = 0; kx < ps; ++kx) {
                                        const float v = static_cast<float>(srow[kx * 3 + c]) * inv255;
                                        plane[ky * ps + kx] = (v - mean[c]) * inv_std[c];
                                    }
                                }
                            }
                            ++ptr;
                        }
                    }
                }
            }
        }

        // 2. Patch projection: x = patch_in @ patch_w_merged^T + patch_bias + interp_pos_embd
        pool.begin_active();
        std::vector<float> x(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
        {
            std::vector<const float *> x_ptrs(static_cast<size_t>(n_pos));
            std::vector<float *> y_ptrs(static_cast<size_t>(n_pos));
            for (int i = 0; i < n_pos; ++i) {
                x_ptrs[static_cast<size_t>(i)] = patch_in.data() + static_cast<size_t>(i) * patch_dim;
                y_ptrs[static_cast<size_t>(i)] = x.data() + static_cast<size_t>(i) * C;
            }
            const size_t rs = static_cast<size_t>(patch_dim) * sizeof(float);
            pool.parallel_steal(C, 16, [&](int r0, int r1) {
                matvec_rows_batch(TensorType::F32,
                                  reinterpret_cast<const uint8_t *>(patch_w_merged_.data()),
                                  rs, patch_dim, r0, r1, x_ptrs.data(), nullptr, nullptr, n_pos, y_ptrs.data());
            });
        }
        {
            std::vector<float> pos_embd(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
            qwen4_interpolate_pos_embd(pos_embd_ptr_, pos_grid_side_, C, W_p, H_p, ms, pos_embd.data());
            pool.parallel_steal(n_pos, 8, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float * xt = x.data() + static_cast<size_t>(t) * C;
                    const float * pe = pos_embd.data() + static_cast<size_t>(t) * C;
                    for (int c = 0; c < C; ++c) xt[c] += patch_bias_[static_cast<size_t>(c)] + pe[c];
                }
            });
        }

        // Precompute 2D Vision RoPE cos/sin tables [n_pos, half] once for all 27 layers
        std::vector<float> rope_cos(static_cast<size_t>(n_pos) * static_cast<size_t>(half));
        std::vector<float> rope_sin(static_cast<size_t>(n_pos) * static_cast<size_t>(half));
        for (int p = 0; p < n_pos; ++p) {
            float * ct = rope_cos.data() + static_cast<size_t>(p) * half;
            float * st = rope_sin.data() + static_cast<size_t>(p) * half;
            const float fy = static_cast<float>(pos_y[static_cast<size_t>(p)]);
            const float fx = static_cast<float>(pos_x[static_cast<size_t>(p)]);
            for (int k = 0; k < quarter; ++k) {
                const float ay = fy * rope_inv_freq_[static_cast<size_t>(k)];
                ct[k] = std::cos(ay);
                st[k] = std::sin(ay);
                const float ax = fx * rope_inv_freq_[static_cast<size_t>(k)];
                ct[quarter + k] = std::cos(ax);
                st[quarter + k] = std::sin(ax);
            }
        }

        // Reusable ViT layer scratch buffers (allocated once for the whole 27-layer forward pass)
        std::vector<float> norm_buf(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
        std::vector<float> qkv_buf(static_cast<size_t>(n_pos) * static_cast<size_t>(3 * C));
        std::vector<float> attn_ctx(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
        std::vector<float> proj_buf(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
        std::vector<float> ffn_hid(static_cast<size_t>(n_pos) * static_cast<size_t>(n_ff));
        // Head-major K & V buffers for contiguous L1-friendly attention: [nh, n_pos, dh]
        std::vector<float> k_hm(static_cast<size_t>(nh) * static_cast<size_t>(n_pos) * static_cast<size_t>(dh));
        std::vector<float> v_hm(static_cast<size_t>(nh) * static_cast<size_t>(n_pos) * static_cast<size_t>(dh));
        ScratchQuant sq;

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(dh));

        // 3. 27 ViT Transformer Blocks
        for (int il = 0; il < cfg_.n_layer; ++il) {
            const auto & ly = layers_[static_cast<size_t>(il)];

            // 3a. LayerNorm 1
            layernorm_batch(x.data(), ly.ln1_w.data(), ly.ln1_b.data(), norm_buf.data(), n_pos, C, cfg_.ln_eps, pool);

            // 3b. QKV projection [n_pos, C] -> [n_pos, 3*C]
            linear_batch(*ly.attn_qkv_w, ly.attn_qkv_b.data(), n_pos, norm_buf.data(), qkv_buf.data(), sq, pool);

            // 3c. Apply 2D Vision M-RoPE to Q & K, and transpose K, V to head-major [nh, n_pos, dh]
            pool.parallel_steal(n_pos, 8, [&](int p0, int p1) {
                for (int p = p0; p < p1; ++p) {
                    const float * ct = rope_cos.data() + static_cast<size_t>(p) * half;
                    const float * st = rope_sin.data() + static_cast<size_t>(p) * half;
                    float * q_tok = qkv_buf.data() + static_cast<size_t>(p) * (3 * C);
                    float * k_tok = q_tok + C;
                    const float * v_tok = q_tok + 2 * C;
                    for (int h = 0; h < nh; ++h) {
                        float * qh = q_tok + h * dh;
                        float * kh = k_tok + h * dh;
                        for (int i = 0; i < half; ++i) {
                            const float q0 = qh[i], q1 = qh[i + half];
                            qh[i]        = q0 * ct[i] - q1 * st[i];
                            qh[i + half] = q0 * st[i] + q1 * ct[i];
                            const float k0 = kh[i], k1 = kh[i + half];
                            kh[i]        = k0 * ct[i] - k1 * st[i];
                            kh[i + half] = k0 * st[i] + k1 * ct[i];
                        }
                        const size_t h_off = (static_cast<size_t>(h) * static_cast<size_t>(n_pos) + static_cast<size_t>(p)) * dh;
                        std::memcpy(k_hm.data() + h_off, kh, static_cast<size_t>(dh) * sizeof(float));
                        std::memcpy(v_hm.data() + h_off, v_tok + h * dh, static_cast<size_t>(dh) * sizeof(float));
                    }
                }
            });

            // 3d. Bidirectional Multi-Head Self-Attention (parallel over nh * n_pos queries, SIMD dot/axpy)
            pool.parallel_steal(nh * n_pos, 4, [&](int idx0, int idx1) {
                std::vector<float> scores(static_cast<size_t>(n_pos));
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int h = idx / n_pos;
                    const int qi = idx % n_pos;
                    const float * qh = qkv_buf.data() + static_cast<size_t>(qi) * (3 * C) + h * dh;
                    const float * k_head = k_hm.data() + static_cast<size_t>(h) * static_cast<size_t>(n_pos) * dh;
                    const float * v_head = v_hm.data() + static_cast<size_t>(h) * static_cast<size_t>(n_pos) * dh;
                    float max_s = -1e30f;
                    int ki = 0;
                    for (; ki + 3 < n_pos; ki += 4) {
                        float sc4[4];
                        dot_f32_4r(dh, sc4,
                                   k_head + static_cast<size_t>(ki + 0) * dh,
                                   k_head + static_cast<size_t>(ki + 1) * dh,
                                   k_head + static_cast<size_t>(ki + 2) * dh,
                                   k_head + static_cast<size_t>(ki + 3) * dh, qh);
                        for (int u = 0; u < 4; ++u) {
                            const float s = sc4[u] * kq_scale;
                            scores[static_cast<size_t>(ki + u)] = s;
                            if (s > max_s) max_s = s;
                        }
                    }
                    for (; ki < n_pos; ++ki) {
                        const float s = dot_f32_1r(dh, k_head + static_cast<size_t>(ki) * dh, qh) * kq_scale;
                        scores[static_cast<size_t>(ki)] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (int k = 0; k < n_pos; ++k) {
                        const float e = std::exp(scores[static_cast<size_t>(k)] - max_s);
                        scores[static_cast<size_t>(k)] = e;
                        sum_e += e;
                    }
                    const float inv_e = 1.0f / std::max(sum_e, 1e-12f);
                    float * oh = attn_ctx.data() + static_cast<size_t>(qi) * C + h * dh;
                    std::memset(oh, 0, static_cast<size_t>(dh) * sizeof(float));
                    for (int k = 0; k < n_pos; ++k) {
                        const float w = scores[static_cast<size_t>(k)] * inv_e;
                        if (w < 1e-8f) continue;
                        const float * vk = v_head + static_cast<size_t>(k) * dh;
                        for (int d = 0; d < dh; ++d) oh[d] += w * vk[d];
                    }
                }
            });

            // 3e. Attention output projection + residual 1
            linear_batch(*ly.attn_out_w, ly.attn_out_b.data(), n_pos, attn_ctx.data(), proj_buf.data(), sq, pool);
            add_inplace_batch(x.data(), proj_buf.data(), n_pos * C, pool);

            // 3f. LayerNorm 2
            layernorm_batch(x.data(), ly.ln2_w.data(), ly.ln2_b.data(), norm_buf.data(), n_pos, C, cfg_.ln_eps, pool);

            // 3g. FFN Up + GELU + FFN Down + residual 2
            linear_batch(*ly.ffn_up_w, ly.ffn_up_b.data(), n_pos, norm_buf.data(), ffn_hid.data(), sq, pool);
            apply_gelu_batch(ffn_hid.data(), n_pos * n_ff, cfg_.use_gelu_erf, pool);
            linear_batch(*ly.ffn_down_w, ly.ffn_down_b.data(), n_pos, ffn_hid.data(), proj_buf.data(), sq, pool);
            add_inplace_batch(x.data(), proj_buf.data(), n_pos * C, pool);
        }

        // 4. Post-LayerNorm on [n_pos, C] (BEFORE 2x2 spatial concat, matching qwen3vl.cpp!)
        if (has_post_ln_) {
            layernorm_batch(x.data(), post_ln_w_.data(), post_ln_b_.data(), x.data(), n_pos, C, cfg_.ln_eps, pool);
        }

        // 5. Spatial 2x2 Merger: reinterpret x [n_pos, C] as [n_img_tok, 4*C = 4608] -> mm.0 -> GELU -> mm.2
        const int mm0_out = static_cast<int>(mm0_w_->ne[1]);
        const int out_dim = cfg_.projection_dim;
        std::vector<float> mm_mid(static_cast<size_t>(n_img_tok) * static_cast<size_t>(mm0_out));
        Qwen4EncodedImage res;
        res.embeddings.resize(static_cast<size_t>(n_img_tok) * static_cast<size_t>(out_dim));
        res.grid_t = 1;
        res.grid_h = ph;
        res.grid_w = pw;
        res.resized_w = rw;
        res.resized_h = rh;
        res.orig_w = orig_w;
        res.orig_h = orig_h;

        linear_batch(*mm0_w_, mm0_b_.data(), n_img_tok, x.data(), mm_mid.data(), sq, pool);
        apply_gelu_batch(mm_mid.data(), n_img_tok * mm0_out, /*use_erf=*/false, pool);
        linear_batch(*mm2_w_, mm2_b_.data(), n_img_tok, mm_mid.data(), res.embeddings.data(), sq, pool);

        pool.end_active();
        res.encode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

private:
    struct ViTLayer {
        std::vector<float> ln1_w, ln1_b;
        const TensorInfo * attn_qkv_w = nullptr;
        std::vector<float> attn_qkv_b;
        const TensorInfo * attn_out_w = nullptr;
        std::vector<float> attn_out_b;
        std::vector<float> ln2_w, ln2_b;
        const TensorInfo * ffn_up_w = nullptr;
        std::vector<float> ffn_up_b;
        const TensorInfo * ffn_down_w = nullptr;
        std::vector<float> ffn_down_b;
    };

    struct ScratchQuant {
        std::vector<BlockQ8_0> xq8;
        std::vector<PreQ8_0_32> xpre32;
        std::vector<BlockQ8_K> xq8k;
        std::vector<const float *> x_ptrs;
        std::vector<const BlockQ8_0 *> xq8_ptrs;
        std::vector<const PreQ8_0_32 *> xpre_ptrs;
        std::vector<const BlockQ8_K *> xq8k_ptrs;
        std::vector<float *> y_ptrs;
    };

    std::string lazy_path_;
    int64_t lazy_max_pixels_ = 0;
    mutable bool loaded_ = false;
    mutable GgufFile gguf_;
    mutable Qwen4VisionConfig cfg_;
    mutable std::vector<float> patch_w_merged_;
    mutable std::vector<float> patch_bias_;
    mutable int pos_grid_side_ = 48;
    mutable const float * pos_embd_ptr_ = nullptr;
    mutable std::vector<float> pos_embd_owned_;
    mutable std::vector<ViTLayer> layers_;
    mutable bool has_post_ln_ = false;
    mutable std::vector<float> post_ln_w_, post_ln_b_;
    mutable const TensorInfo * mm0_w_ = nullptr;
    mutable std::vector<float> mm0_b_;
    mutable const TensorInfo * mm2_w_ = nullptr;
    mutable std::vector<float> mm2_b_;
    mutable std::vector<float> rope_inv_freq_;

    static void read_tensor_f32(const TensorInfo & t, float * dst, size_t n) {
        if (t.type == TensorType::F32) {
            std::memcpy(dst, t.data, n * sizeof(float));
        } else if (t.type == TensorType::F16) {
            const uint16_t * p = reinterpret_cast<const uint16_t *>(t.data);
            for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(p[i]);
        } else if (t.type == TensorType::BF16) {
            const uint16_t * p = reinterpret_cast<const uint16_t *>(t.data);
            for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(p[i]);
        } else {
            throw std::runtime_error("Qwen4Vision: unsupported float tensor type for " + t.name);
        }
    }

    static std::vector<float> read_vec_f32(const TensorInfo * t, int n, float def_val) {
        std::vector<float> out(static_cast<size_t>(n), def_val);
        if (!t) return out;
        read_tensor_f32(*t, out.data(), static_cast<size_t>(n));
        return out;
    }

    static void layernorm_batch(const float * src, const float * w, const float * b,
                                float * dst, int B, int C, float eps, ThreadPool & pool) {
        pool.parallel_steal(B, 8, [&](int t0, int t1) {
            const float inv_c = 1.0f / static_cast<float>(C);
            for (int t = t0; t < t1; ++t) {
                const float * s = src + static_cast<size_t>(t) * C;
                float * d = dst + static_cast<size_t>(t) * C;
                float mean = 0.0f;
                for (int i = 0; i < C; ++i) mean += s[i];
                mean *= inv_c;
                float var = 0.0f;
                for (int i = 0; i < C; ++i) {
                    const float df = s[i] - mean;
                    var += df * df;
                }
                const float inv_sd = 1.0f / std::sqrt(var * inv_c + eps);
                for (int i = 0; i < C; ++i) {
                    d[i] = (s[i] - mean) * inv_sd * w[i] + b[i];
                }
            }
        });
    }

    static void add_inplace_batch(float * dst, const float * src, int n, ThreadPool & pool) {
        pool.parallel_steal(n, 4096, [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) dst[i] += src[i];
        });
    }

    static void apply_gelu_batch(float * x, int n, bool use_erf, ThreadPool & pool) {
        pool.parallel_steal(n, 4096, [&](int i0, int i1) {
            if (use_erf) {
                constexpr float kInvSqrt2 = 0.70710678118654752440f;
                for (int i = i0; i < i1; ++i) {
                    const float v = x[i];
                    x[i] = 0.5f * v * (1.0f + std::erf(v * kInvSqrt2));
                }
            } else {
                // Exact PyTorch / ggml_gelu tanh approximation ("gelu_pytorch_tanh")
                constexpr float kSqrt2OverPi = 0.79788456080286535588f;
                constexpr float kCoeff = 0.044715f;
                for (int i = i0; i < i1; ++i) {
                    const float v = x[i];
                    x[i] = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * v * (1.0f + kCoeff * v * v)));
                }
            }
        });
    }

    // High-throughput batched linear Y[B, M] = X[B, K] @ W[M, K]^T + bias[M]
    // Supports Q8_0 (PreQ8_0_32 i8mm SMMLA/SDOT/AVX2), Q4_0, F16/BF16 (4-row decode + 4x4 SIMD FMA), F32, K-quants!
    static void linear_batch(const TensorInfo & W, const float * bias,
                             int B, const float * X, float * Y,
                             ScratchQuant & sq, ThreadPool & pool) {
        const int K = static_cast<int>(W.ne[0]);
        const int M = static_cast<int>(W.ne[1]);
        const size_t rs = W.row_bytes();

        sq.x_ptrs.resize(static_cast<size_t>(B));
        sq.y_ptrs.resize(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            sq.x_ptrs[static_cast<size_t>(b)] = X + static_cast<size_t>(b) * K;
            sq.y_ptrs[static_cast<size_t>(b)] = Y + static_cast<size_t>(b) * M;
        }

        if ((W.type == TensorType::Q8_0 || W.type == TensorType::Q4_0) && (K % 32 == 0)) {
            const int nb = K / 32;
            sq.xq8.resize(static_cast<size_t>(B) * static_cast<size_t>(nb));
            sq.xpre32.resize(static_cast<size_t>(B) * static_cast<size_t>(nb));
            sq.xq8_ptrs.resize(static_cast<size_t>(B));
            sq.xpre_ptrs.resize(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                sq.xq8_ptrs[static_cast<size_t>(b)]  = sq.xq8.data()    + static_cast<size_t>(b) * nb;
                sq.xpre_ptrs[static_cast<size_t>(b)] = sq.xpre32.data() + static_cast<size_t>(b) * nb;
            }
            pool.parallel_steal(B, 8, [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) {
                    BlockQ8_0 * q8 = sq.xq8.data() + static_cast<size_t>(b) * nb;
                    quantize_q8_0(sq.x_ptrs[static_cast<size_t>(b)], q8, K);
                    prepare_q8_0_32(q8, sq.xpre32.data() + static_cast<size_t>(b) * nb, K);
                }
            });
            pool.parallel_steal(M, 16, [&](int r0, int r1) {
                matvec_rows_pre32_batch(W.type, W.data, rs, K, r0, r1,
                                        sq.xpre_ptrs.data(), sq.xq8_ptrs.data(), B, sq.y_ptrs.data());
                if (bias) {
                    for (int b = 0; b < B; ++b) {
                        float * yb = sq.y_ptrs[static_cast<size_t>(b)];
                        for (int r = r0; r < r1; ++r) yb[r] += bias[r];
                    }
                }
            });
            return;
        }

        if (W.type == TensorType::F16 || W.type == TensorType::BF16) {
            // Decode each 4-row weight tile ONCE and reuse across all B tokens via 4x4 SIMD FMA!
            const bool is_f16 = (W.type == TensorType::F16);
            pool.parallel_steal(M, 16, [&](int r0, int r1) {
                std::vector<float> w4(static_cast<size_t>(4) * static_cast<size_t>(K));
                float * wp0 = w4.data() + static_cast<size_t>(0) * K;
                float * wp1 = w4.data() + static_cast<size_t>(1) * K;
                float * wp2 = w4.data() + static_cast<size_t>(2) * K;
                float * wp3 = w4.data() + static_cast<size_t>(3) * K;
                auto decode_row = [&](int r, float * dst) {
                    const uint16_t * p = reinterpret_cast<const uint16_t *>(W.data + static_cast<size_t>(r) * rs);
                    if (is_f16) {
                        for (int i = 0; i < K; ++i) dst[i] = fp16_to_fp32(p[i]);
                    } else {
                        for (int i = 0; i < K; ++i) dst[i] = bf16_to_fp32(p[i]);
                    }
                };
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    decode_row(r + 0, wp0);
                    decode_row(r + 1, wp1);
                    decode_row(r + 2, wp2);
                    decode_row(r + 3, wp3);
                    for (int b0 = 0; b0 < B; b0 += 4) {
                        const int bn = std::min(4, B - b0);
                        dot_f32_f32_4r_bn(K, bn, sq.y_ptrs.data() + b0, r, wp0, wp1, wp2, wp3, sq.x_ptrs.data() + b0);
                    }
                }
                for (; r < r1; ++r) {
                    decode_row(r, wp0);
                    for (int b = 0; b < B; ++b) {
                        sq.y_ptrs[static_cast<size_t>(b)][r] = dot_f32_1r(K, wp0, sq.x_ptrs[static_cast<size_t>(b)]);
                    }
                }
                if (bias) {
                    for (int b = 0; b < B; ++b) {
                        float * yb = sq.y_ptrs[static_cast<size_t>(b)];
                        for (int rr = r0; rr < r1; ++rr) yb[rr] += bias[rr];
                    }
                }
            });
            return;
        }

        if (W.type == TensorType::F32) {
            pool.parallel_steal(M, 16, [&](int r0, int r1) {
                matvec_rows_batch(TensorType::F32, W.data, rs, K, r0, r1,
                                  sq.x_ptrs.data(), nullptr, nullptr, B, sq.y_ptrs.data());
                if (bias) {
                    for (int b = 0; b < B; ++b) {
                        float * yb = sq.y_ptrs[static_cast<size_t>(b)];
                        for (int r = r0; r < r1; ++r) yb[r] += bias[r];
                    }
                }
            });
            return;
        }

        // Generic fallback for K-quants (Q4_K / Q5_K / Q6_K)
        const int nbk = (K + 255) / 256;
        sq.xq8k.resize(static_cast<size_t>(B) * static_cast<size_t>(nbk));
        sq.xq8k_ptrs.resize(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) sq.xq8k_ptrs[static_cast<size_t>(b)] = sq.xq8k.data() + static_cast<size_t>(b) * nbk;
        pool.parallel_steal(B, 8, [&](int b0, int b1) {
            for (int b = b0; b < b1; ++b) {
                quantize_q8_K(sq.x_ptrs[static_cast<size_t>(b)], sq.xq8k.data() + static_cast<size_t>(b) * nbk, K);
            }
        });
        pool.parallel_steal(M, 16, [&](int r0, int r1) {
            matvec_rows_batch(W.type, W.data, rs, K, r0, r1,
                              sq.x_ptrs.data(), nullptr, sq.xq8k_ptrs.data(), B, sq.y_ptrs.data());
            if (bias) {
                for (int b = 0; b < B; ++b) {
                    float * yb = sq.y_ptrs[static_cast<size_t>(b)];
                    for (int r = r0; r < r1; ++r) yb[r] += bias[r];
                }
            }
        });
    }
};

} // namespace qc
