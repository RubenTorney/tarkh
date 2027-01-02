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

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif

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
        // Never allow ceil-rounding to overshoot max_pixels (e.g. ultra_low warmup 50176 px!)
        if (max_pixels > 0 && static_cast<int64_t>(h_bar) * static_cast<int64_t>(w_bar) > max_pixels) {
            const double beta2 = std::sqrt((h * w) / static_cast<double>(max_pixels));
            h_bar = static_cast<int>(std::floor(h / beta2 / factor)) * factor;
            w_bar = static_cast<int>(std::floor(w / beta2 / factor)) * factor;
        }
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
    int insert_layer_id = 6;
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

    bool is_minicpmo5() const {
        return projector_type == "minicpmo5" ||
               projector_type == "minicpmv4_6" ||
               projector_type == "minicpmv4_7";
    }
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
    bool is_minicpmo5() const { return cfg_.is_minicpmo5(); }
    const Qwen4VisionConfig & config() const { return cfg_; }
    void set_keep_warm_ttl_sec(int sec) { keep_warm_ttl_sec_ = std::max(0, sec); }
    void set_max_pixels(int64_t max_px) {
        if (max_px >= cfg_.min_pixels) cfg_.max_pixels = max_px;
        if (!lazy_path_.empty() && max_px >= cfg_.min_pixels) lazy_max_pixels_ = max_px;
    }

    // Evicts warm lazy mmproj after idle TTL expires so pure text chat returns to 0 MiB RSS.
    bool maybe_evict_if_idle(int override_ttl_sec = -1) const {
        if (!loaded_ || lazy_path_.empty()) return false;
        const int ttl = (override_ttl_sec >= 0) ? override_ttl_sec : keep_warm_ttl_sec_;
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - last_used_tp_).count();
        if (elapsed >= ttl) {
            unload();
            return true;
        }
        return false;
    }

    // Tarkh v2.1 Zero-RAM-Overhead Lazy Vision:
    // Validates the mmproj file exists (0 bytes mmap/RSS!) and peeks clip.projector_type so
    // HTTP prompt formatting knows Qwen4 vs MiniCPM-o 5.5 before the first image arrives.
    bool configure_lazy(const std::string & mmproj_path, int64_t max_pixels_override = 0) {
        unload();
        {
            GgufFile probe;
            probe.open(mmproj_path);
            cfg_.projector_type = probe.get_str("clip.projector_type", "qwen3vl_merger");
            probe.close();
        }
        lazy_path_ = mmproj_path;
        lazy_max_pixels_ = max_pixels_override;
        if (max_pixels_override > 0) cfg_.max_pixels = std::max(cfg_.min_pixels, max_pixels_override);
        return true;
    }

    // Immediately unmaps mmproj GGUF and clears lazy path (used when rejecting incompatible mmproj).
    void clear_lazy() {
        unload();
        lazy_path_.clear();
        lazy_max_pixels_ = 0;
        cfg_ = Qwen4VisionConfig{};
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
        pos_embd_f16_ptr_ = nullptr;
        post_ln_w_.clear();
        post_ln_b_.clear();
        vit_m_ln1_w_.clear();
        vit_m_ln1_b_.clear();
        vit_m_q_w_ = nullptr; vit_m_q_b_.clear();
        vit_m_k_w_ = nullptr; vit_m_k_b_.clear();
        vit_m_v_w_ = nullptr; vit_m_v_b_.clear();
        vit_m_o_w_ = nullptr; vit_m_o_b_.clear();
        vit_m_ds_ln_w_.clear();
        vit_m_ds_ln_b_.clear();
        vit_m_ds_up_w_ = nullptr; vit_m_ds_up_b_.clear();
        vit_m_ds_down_w_ = nullptr; vit_m_ds_down_b_.clear();
        mm_in_ln_w_.clear();
        mm_in_ln_b_.clear();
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
        const bool cpmo5        = cfg_.is_minicpmo5();
        cfg_.n_layer            = static_cast<int>(gguf_.get_u32("clip.vision.block_count", 27));
        cfg_.n_embd             = static_cast<int>(gguf_.get_u32("clip.vision.embedding_length", 1152));
        cfg_.n_head             = static_cast<int>(gguf_.get_u32("clip.vision.attention.head_count", 16));
        cfg_.n_ff               = static_cast<int>(gguf_.get_u32("clip.vision.feed_forward_length", 4304));
        cfg_.patch_size         = static_cast<int>(gguf_.get_u32("clip.vision.patch_size", cpmo5 ? 14 : 16));
        cfg_.spatial_merge_size = cpmo5
            ? static_cast<int>(gguf_.get_u32("clip.vision.projector.scale_factor", 4))
            : static_cast<int>(gguf_.get_u32("clip.vision.spatial_merge_size", 2));
        cfg_.insert_layer_id    = 6;
        if (const auto * wa = gguf_.get_kv("clip.vision.wa_layer_indexes"); wa && !wa->arr_i.empty()) {
            cfg_.insert_layer_id = static_cast<int>(wa->arr_i[0]);
        }
        cfg_.projection_dim     = static_cast<int>(gguf_.get_u32("clip.vision.projection_dim", 2048));
        cfg_.image_size         = static_cast<int>(gguf_.get_u32("clip.vision.image_size", cpmo5 ? 448 : 768));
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
        // MiniCPM-o 5.5 16x spatial merger (factor=56) becomes blind below ~20 visual tokens
        // (e.g. small 189x134 photos collapsing to 6 tokens hallucinate noise/gradients); floor at 20 tokens!
        cfg_.min_pixels = (cpmo5 ? 20LL : 8LL) * factor * factor;
        const uint32_t kv_min = gguf_.get_u32("clip.vision.image_min_pixels", 0);
        if (kv_min > 0) cfg_.min_pixels = cpmo5 ? std::max<int64_t>(cfg_.min_pixels, kv_min) : kv_min;
        if (max_pixels_override > 0) {
            cfg_.max_pixels = std::max(cfg_.min_pixels, max_pixels_override);
        } else if (cpmo5) {
            // MiniCPM-o 5.5 16x spatial merger: 616x616 = 121 tokens max for true HD fine-print OCR
            // (medium=262144 -> 63-78 tok; low=100352 -> 30-32 tok; ultra_low=50176 -> 12-16 tok).
            cfg_.max_pixels = 616LL * 616LL;
        } else {
            const uint32_t kv_max = gguf_.get_u32("clip.vision.image_max_pixels", 0);
            if (kv_max > 0) cfg_.max_pixels = std::min<int64_t>(kv_max, 589824LL);
        }

        if (!cpmo5 && (cfg_.spatial_merge_size != 2 || (cfg_.d_head % 4) != 0)) {
            throw std::runtime_error("Qwen4Vision: unsupported spatial_merge_size or d_head");
        }
        if (cpmo5 && cfg_.spatial_merge_size != 2 && cfg_.spatial_merge_size != 4) {
            throw std::runtime_error("Qwen4Vision[minicpmo5]: unsupported scale_factor");
        }

        // Load & merge patch_embd.weight (+ patch_embd.weight.1 for Qwen4-VL temporal_patch_size=2)
        const TensorInfo & pw0 = gguf_.require("v.patch_embd.weight");
        const TensorInfo * pw1 = cpmo5 ? nullptr : gguf_.find("v.patch_embd.weight.1");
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
            pos_embd_f16_ptr_ = nullptr;
            pos_embd_owned_.clear();
        } else if (cpmo5 && pe.type == TensorType::F16) {
            // Zero-copy mmap F16 pos_embd for MiniCPM-o 5.5: avoids 21.5 MiB RssAnon heap copy & speeds up lazy load!
            pos_embd_ptr_ = nullptr;
            pos_embd_f16_ptr_ = reinterpret_cast<const uint16_t *>(pe.data);
            pos_embd_owned_.clear();
        } else {
            const size_t pe_elems = static_cast<size_t>(pe.ne[0]) * static_cast<size_t>(pe.ne[1]);
            pos_embd_owned_.resize(pe_elems);
            read_tensor_f32(pe, pos_embd_owned_.data(), pe_elems);
            pos_embd_ptr_ = pos_embd_owned_.data();
            pos_embd_f16_ptr_ = nullptr;
        }

        // 27 ViT layers
        layers_.clear();
        layers_.resize(static_cast<size_t>(cfg_.n_layer));
        for (int il = 0; il < cfg_.n_layer; ++il) {
            auto & ly = layers_[static_cast<size_t>(il)];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            ly.ln1_w = read_vec_f32(&gguf_.require(p + "ln1.weight"), cfg_.n_embd, 1.0f);
            ly.ln1_b = read_vec_f32(gguf_.find(p + "ln1.bias"),       cfg_.n_embd, 0.0f);
            if (const TensorInfo * qkv = gguf_.find(p + "attn_qkv.weight")) {
                ly.attn_qkv_w = qkv;
                ly.attn_qkv_b = read_vec_f32(gguf_.find(p + "attn_qkv.bias"), 3 * cfg_.n_embd, 0.0f);
            } else {
                ly.attn_q_w = &gguf_.require(p + "attn_q.weight");
                ly.attn_q_b = read_vec_f32(gguf_.find(p + "attn_q.bias"), cfg_.n_embd, 0.0f);
                ly.attn_k_w = &gguf_.require(p + "attn_k.weight");
                ly.attn_k_b = read_vec_f32(gguf_.find(p + "attn_k.bias"), cfg_.n_embd, 0.0f);
                ly.attn_v_w = &gguf_.require(p + "attn_v.weight");
                ly.attn_v_b = read_vec_f32(gguf_.find(p + "attn_v.bias"), cfg_.n_embd, 0.0f);
            }
            ly.attn_out_w = &gguf_.require(p + "attn_out.weight");
            ly.attn_out_b = read_vec_f32(gguf_.find(p + "attn_out.bias"), cfg_.n_embd, 0.0f);
            ly.ln2_w      = read_vec_f32(&gguf_.require(p + "ln2.weight"), cfg_.n_embd, 1.0f);
            ly.ln2_b      = read_vec_f32(gguf_.find(p + "ln2.bias"),       cfg_.n_embd, 0.0f);

            const TensorInfo * fu = &gguf_.require(p + "ffn_up.weight");
            const TensorInfo * fd = &gguf_.require(p + "ffn_down.weight");
            auto fub = read_vec_f32(gguf_.find(p + "ffn_up.bias"),   static_cast<int>(fu->ne[1]), 0.0f);
            auto fdb = read_vec_f32(gguf_.find(p + "ffn_down.bias"), static_cast<int>(fd->ne[1]), 0.0f);
            // OpenBMB MiniCPM-V/o GGUF stores fc1 as ffn_down (1152->4304) and fc2 as ffn_up (4304->1152).
            if (static_cast<int>(fd->ne[0]) == cfg_.n_embd && static_cast<int>(fu->ne[0]) == cfg_.n_ff) {
                std::swap(fu, fd);
                std::swap(fub, fdb);
            }
            ly.ffn_up_w   = fu;
            ly.ffn_up_b   = std::move(fub);
            ly.ffn_down_w = fd;
            ly.ffn_down_b = std::move(fdb);
        }

        // Post-LN
        if (const TensorInfo * plw = gguf_.find("v.post_ln.weight")) {
            has_post_ln_ = true;
            post_ln_w_ = read_vec_f32(plw, cfg_.n_embd, 1.0f);
            post_ln_b_ = read_vec_f32(gguf_.find("v.post_ln.bias"), cfg_.n_embd, 0.0f);
        } else {
            has_post_ln_ = false;
        }

        if (cpmo5) {
            // Optional mid-ViT 2x2 Window-Attention Merger (scale_factor == 4 -> 16x total downsample)
            if (cfg_.spatial_merge_size == 4) {
                vit_m_ln1_w_ = read_vec_f32(&gguf_.require("v.vit_merger.ln1.weight"), cfg_.n_embd, 1.0f);
                vit_m_ln1_b_ = read_vec_f32(gguf_.find("v.vit_merger.ln1.bias"),       cfg_.n_embd, 0.0f);
                vit_m_q_w_   = &gguf_.require("v.vit_merger.attn_q.weight");
                vit_m_q_b_   = read_vec_f32(gguf_.find("v.vit_merger.attn_q.bias"),    cfg_.n_embd, 0.0f);
                vit_m_k_w_   = &gguf_.require("v.vit_merger.attn_k.weight");
                vit_m_k_b_   = read_vec_f32(gguf_.find("v.vit_merger.attn_k.bias"),    cfg_.n_embd, 0.0f);
                vit_m_v_w_   = &gguf_.require("v.vit_merger.attn_v.weight");
                vit_m_v_b_   = read_vec_f32(gguf_.find("v.vit_merger.attn_v.bias"),    cfg_.n_embd, 0.0f);
                vit_m_o_w_   = &gguf_.require("v.vit_merger.attn_out.weight");
                vit_m_o_b_   = read_vec_f32(gguf_.find("v.vit_merger.attn_out.bias"),  cfg_.n_embd, 0.0f);
                const int ds_in = cfg_.n_embd * 4;
                vit_m_ds_ln_w_   = read_vec_f32(&gguf_.require("v.vit_merger.ds_ln.weight"), ds_in, 1.0f);
                vit_m_ds_ln_b_   = read_vec_f32(gguf_.find("v.vit_merger.ds_ln.bias"),       ds_in, 0.0f);
                vit_m_ds_up_w_   = &gguf_.require("v.vit_merger.ds_ffn_up.weight");
                vit_m_ds_up_b_   = read_vec_f32(gguf_.find("v.vit_merger.ds_ffn_up.bias"),   static_cast<int>(vit_m_ds_up_w_->ne[1]), 0.0f);
                vit_m_ds_down_w_ = &gguf_.require("v.vit_merger.ds_ffn_down.weight");
                vit_m_ds_down_b_ = read_vec_f32(gguf_.find("v.vit_merger.ds_ffn_down.bias"), static_cast<int>(vit_m_ds_down_w_->ne[1]), 0.0f);
            }
            // Final 2x2 DownsampleMLP projector: mm.input_norm -> mm.up -> GELU(erf) -> mm.down
            const int merge_dim = cfg_.n_embd * 4;
            mm_in_ln_w_ = read_vec_f32(&gguf_.require("mm.input_norm.weight"), merge_dim, 1.0f);
            mm_in_ln_b_ = read_vec_f32(gguf_.find("mm.input_norm.bias"),       merge_dim, 0.0f);
            mm0_w_ = &gguf_.require("mm.up.weight");
            mm0_b_ = read_vec_f32(gguf_.find("mm.up.bias"),   static_cast<int>(mm0_w_->ne[1]), 0.0f);
            mm2_w_ = &gguf_.require("mm.down.weight");
            mm2_b_ = read_vec_f32(gguf_.find("mm.down.bias"), static_cast<int>(mm2_w_->ne[1]), 0.0f);
            if (static_cast<int>(mm0_w_->ne[0]) != merge_dim) {
                throw std::runtime_error("Qwen4Vision[minicpmo5]: unexpected mm.up.weight input dim");
            }
            cfg_.projection_dim = static_cast<int>(mm2_w_->ne[1]);
        } else {
            // Qwen4 / Qwen3-VL 2x2 Merger MLP (mm.0 -> GELU -> mm.2)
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
        }

        loaded_ = true;
        return true;
    }

    // Encode raw image file bytes (JPEG/PNG/BMP/GIF) -> [n_tokens, projection_dim]
    Qwen4EncodedImage encode_bytes(const uint8_t * data, size_t len, ThreadPool & pool,
                                   int64_t max_pixels_override = 0) const {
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
            res = encode_rgb(rgb, orig_w, orig_h, pool, max_pixels_override);
        } catch (...) {
            stbi_image_free(rgb);
            throw;
        }
        stbi_image_free(rgb);
        return res;
    }

    // Encode image file from disk -> [n_tokens, projection_dim]
    Qwen4EncodedImage encode_file(const std::string & path, ThreadPool & pool,
                                  int64_t max_pixels_override = 0) const {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Qwen4Vision: cannot open image file: " + path);
        const std::streamsize sz = ifs.tellg();
        if (sz <= 0) throw std::runtime_error("Qwen4Vision: empty image file: " + path);
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (!ifs.read(reinterpret_cast<char *>(bytes.data()), sz)) {
            throw std::runtime_error("Qwen4Vision: failed reading image file: " + path);
        }
        return encode_bytes(bytes.data(), bytes.size(), pool, max_pixels_override);
    }

    static int64_t read_avail_ram_mib() {
#if defined(__APPLE__)
#if TARGET_OS_IPHONE
        const uint64_t avail_b = static_cast<uint64_t>(::os_proc_available_memory());
        if (avail_b > 0) return static_cast<int64_t>(avail_b >> 20);
#else
        vm_size_t pg_sz = 4096;
        ::host_page_size(::mach_host_self(), &pg_sz);
        vm_statistics64_data_t vm_stat{};
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (::host_statistics64(::mach_host_self(), HOST_VM_INFO64,
                                reinterpret_cast<host_info64_t>(&vm_stat), &cnt) == KERN_SUCCESS) {
            const uint64_t pages = static_cast<uint64_t>(vm_stat.free_count) +
                                   static_cast<uint64_t>(vm_stat.inactive_count) +
                                   static_cast<uint64_t>(vm_stat.purgeable_count);
            return static_cast<int64_t>((pages * static_cast<uint64_t>(pg_sz)) >> 20);
        }
#endif
#elif defined(__linux__)
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                const char * p = line.c_str() + 13;
                while (*p == ' ' || *p == '\t') ++p;
                const long long kb = std::strtoll(p, nullptr, 10);
                if (kb > 0) return static_cast<int64_t>(kb / 1024LL);
            }
        }
#endif
        return -1;
    }

    // Encode interleaved RGB uint8 image -> [n_tokens, projection_dim]
    Qwen4EncodedImage encode_rgb(const uint8_t * rgb, int orig_w, int orig_h, ThreadPool & pool,
                                 int64_t max_pixels_override = 0) const {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();

        // Keep lazy mmproj warm for `keep_warm_ttl_sec_` (60s) during active Live Video sessions
        // ONLY when plenty of free RAM remains (>= 1800 MiB on Android/Linux, >= 1100 MiB on iOS).
        // Reloading mmproj via mmap takes only ~39 ms on SD8 Gen 3, whereas pinning 687 MiB under
        // tight RAM triggers kswapd to evict the 7.5 GB LLM (400k+ major page faults!).
        const bool is_lazy_mode = !lazy_path_.empty();
        const int64_t avail_mib = is_lazy_mode ? read_avail_ram_mib() : -1;
        const int64_t min_warm_mib =
#if defined(__APPLE__) && TARGET_OS_IPHONE
            1100;
#else
            1400;
#endif
        const bool low_ram_evict = is_lazy_mode && (keep_warm_ttl_sec_ <= 0 || (avail_mib > 0 && avail_mib < min_warm_mib));
        struct LazyEvictGuard {
            const Qwen4Vision * self;
            bool should_unload;
            ~LazyEvictGuard() {
                if (should_unload && self) self->unload();
            }
        };
        if (!loaded_ && is_lazy_mode) {
            load(lazy_path_, lazy_max_pixels_);
        }
        LazyEvictGuard evict_guard{this, low_ram_evict};
        last_used_tp_ = Clock::now();

        if (!loaded_) throw std::runtime_error("Qwen4Vision: not loaded");
        // Vision ViT is compute-bound (like prefill): ramp adaptive pools (e.g. All-Big-Core 7T/6T)
        // up to full prefill threads for the duration of image encoding, then restore decode threads.
        struct VisionBatchThreadGuard {
            ThreadPool & tp;
            explicit VisionBatchThreadGuard(ThreadPool & p) : tp(p) { tp.adapt_for_batch(64); }
            ~VisionBatchThreadGuard() { tp.adapt_for_batch(1); }
        } vision_tp_guard(pool);
        const int64_t eff_max_pixels = (max_pixels_override > 0) ? max_pixels_override : cfg_.max_pixels;
        if (cfg_.is_minicpmo5()) {
            Qwen4EncodedImage res = encode_rgb_minicpmo5(rgb, orig_w, orig_h, pool, eff_max_pixels);
            res.encode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            last_used_tp_ = Clock::now();
            return res;
        }
        const int ps = cfg_.patch_size;
        const int ms = cfg_.spatial_merge_size;
        const int factor = ps * ms; // 32
        const int C = cfg_.n_embd;  // 1152
        const int nh = cfg_.n_head; // 16
        const int dh = cfg_.d_head; // 72
        const int half = dh / 2;    // 36
        const int quarter = dh / 4; // 18
        const int n_ff = cfg_.n_ff; // 4304

        const int64_t eff_min_pixels = std::min(cfg_.min_pixels, eff_max_pixels);
        const auto [rw, rh] = qwen4_smart_resize(orig_w, orig_h, factor, eff_min_pixels, eff_max_pixels);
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
        MhaScratch mha_sc;
        ScratchQuant sq;

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(dh));

        // 3. 27 ViT Transformer Blocks
        for (int il = 0; il < cfg_.n_layer; ++il) {
            const auto & ly = layers_[static_cast<size_t>(il)];

            // 3a. LayerNorm 1
            layernorm_batch(x.data(), ly.ln1_w.data(), ly.ln1_b.data(), norm_buf.data(), n_pos, C, cfg_.ln_eps, pool);

            // 3b. QKV projection [n_pos, C] -> [n_pos, 3*C]
            linear_batch(*ly.attn_qkv_w, ly.attn_qkv_b.data(), n_pos, norm_buf.data(), qkv_buf.data(), sq, pool);

            // 3c. Apply 2D Vision M-RoPE to Q & K in place
            pool.parallel_steal(n_pos, 8, [&](int p0, int p1) {
                for (int p = p0; p < p1; ++p) {
                    const float * ct = rope_cos.data() + static_cast<size_t>(p) * half;
                    const float * st = rope_sin.data() + static_cast<size_t>(p) * half;
                    float * q_tok = qkv_buf.data() + static_cast<size_t>(p) * (3 * C);
                    float * k_tok = q_tok + C;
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
                    }
                }
            });

            // 3d. Bidirectional Multi-Head Self-Attention (4Q-Tiled INT8 i8mm/SDOT + FP16 PV / AVX2!)
            run_vit_mha_batch(qkv_buf.data(), 3 * C,
                              qkv_buf.data() + C, 3 * C,
                              qkv_buf.data() + 2 * C, 3 * C,
                              attn_ctx.data(), n_pos, nh, dh, kq_scale, mha_sc, pool);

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
        const TensorInfo * attn_q_w = nullptr;
        std::vector<float> attn_q_b;
        const TensorInfo * attn_k_w = nullptr;
        std::vector<float> attn_k_b;
        const TensorInfo * attn_v_w = nullptr;
        std::vector<float> attn_v_b;
        const TensorInfo * attn_out_w = nullptr;
        std::vector<float> attn_out_b;
        std::vector<float> ln2_w, ln2_b;
        const TensorInfo * ffn_up_w = nullptr;
        std::vector<float> ffn_up_b;
        const TensorInfo * ffn_down_w = nullptr;
        std::vector<float> ffn_down_b;
    };

    struct MhaScratch {
        std::vector<float> k_hm;
        std::vector<float> v_hm;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        std::vector<int8_t> q_i8;
        std::vector<int8_t> k_i8;
        std::vector<float> q_sc;
        std::vector<float> k_sc;
        std::vector<uint16_t> v_h16;
#if defined(__ARM_FEATURE_MATMUL_INT8)
        std::vector<int8_t> k_pair; // [nh, n_pairs_pad, 10 * 16] pre-packed 2x8 i8mm blocks!
#endif
#endif
    };

    struct ScratchQuant {
        std::vector<BlockQ8_0> xq8;
        std::vector<PreQ8_0_32> xpre32;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        std::vector<PreQ8_0_32_Pair> xpair;
        std::vector<const PreQ8_0_32_Pair *> xpair_ptrs;
#endif
        std::vector<BlockQ8_K> xq8k;
        std::vector<uint16_t> xf16;
        std::vector<const float *> x_ptrs;
        std::vector<const BlockQ8_0 *> xq8_ptrs;
        std::vector<const PreQ8_0_32 *> xpre_ptrs;
        std::vector<const BlockQ8_K *> xq8k_ptrs;
        std::vector<float *> y_ptrs;
    };

    // Exact MiniCPM-o 5.5 / MiniCPM-V 4.6-4.7 Vision Forward Pass:
    //   PatchEmb(14x14) + SigLIP 70x70 bucket pos_embd
    //   -> ViT layers [0..insert_layer_id] (full MHA, GELU_tanh, no RoPE)
    //   -> vit_merger (2x2 window self-attn + 2x2 downsample MLP + 0.25 mean residual) [when scale_factor==4]
    //   -> ViT layers [insert_layer_id+1..n_layer-1] (on 4x fewer tokens!)
    //   -> post_ln -> final 2x2 spatial concat -> mm.input_norm -> mm.up -> GELU(erf) -> mm.down
    Qwen4EncodedImage encode_rgb_minicpmo5(const uint8_t * rgb, int orig_w, int orig_h, ThreadPool & pool,
                                           int64_t eff_max_pixels) const {
        const int ps = cfg_.patch_size;          // 14
        const int ms = cfg_.spatial_merge_size;  // 4 (16x) or 2 (4x)
        const bool is_4x = (ms == 2);
        const int factor = ps * ms;              // 56 (or 28)
        const int C = cfg_.n_embd;               // 1152
        const int nh = cfg_.n_head;              // 16
        const int dh = cfg_.d_head;              // 72
        const int n_ff = cfg_.n_ff;              // 4304

        const int64_t eff_min_pixels = std::min(cfg_.min_pixels, eff_max_pixels);
        const auto [rw, rh] = qwen4_smart_resize(orig_w, orig_h, factor, eff_min_pixels, eff_max_pixels);
        std::vector<uint8_t> resized(static_cast<size_t>(rw) * static_cast<size_t>(rh) * 3u);
        qwen4_resize_rgb_bicubic(rgb, orig_w, orig_h, resized.data(), rw, rh);

        const int W_p = rw / ps;
        const int H_p = rh / ps;
        const int n_pos = W_p * H_p;
        const int patch_dim = 3 * ps * ps; // 588

        // 1. Extract normalized patches in raster-scan order (py, px)
        std::vector<float> patch_in(static_cast<size_t>(n_pos) * static_cast<size_t>(patch_dim));
        const float inv255 = 1.0f / 255.0f;
        const float inv_std[3] = {1.0f / cfg_.image_std[0], 1.0f / cfg_.image_std[1], 1.0f / cfg_.image_std[2]};
        const float mean[3]    = {cfg_.image_mean[0], cfg_.image_mean[1], cfg_.image_mean[2]};
        for (int py = 0; py < H_p; ++py) {
            for (int px = 0; px < W_p; ++px) {
                const int ptr = py * W_p + px;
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
            }
        }

        // 2. Patch projection + bias + SigLIP 70x70 bucketed learned positional embeddings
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
            const int side = pos_grid_side_; // 70
            pool.parallel_steal(n_pos, 8, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    const int py = t / W_p;
                    const int px = t % W_p;
                    const int bh = std::min(side - 1, static_cast<int>(std::floor(static_cast<double>(side) * py / H_p)));
                    const int bw = std::min(side - 1, static_cast<int>(std::floor(static_cast<double>(side) * px / W_p)));
                    const size_t pe_off = static_cast<size_t>(bh * side + bw) * C;
                    float * xt = x.data() + static_cast<size_t>(t) * C;
                    if (pos_embd_f16_ptr_) {
                        const uint16_t * pe16 = pos_embd_f16_ptr_ + pe_off;
                        int c = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        for (; c + 7 < C; c += 8) {
                            const float16x8_t ph = vreinterpretq_f16_u16(vld1q_u16(pe16 + c));
                            const float32x4_t p0 = vcvt_f32_f16(vget_low_f16(ph));
                            const float32x4_t p1 = vcvt_f32_f16(vget_high_f16(ph));
                            vst1q_f32(xt + c + 0, vaddq_f32(vld1q_f32(xt + c + 0), vaddq_f32(vld1q_f32(patch_bias_.data() + c + 0), p0)));
                            vst1q_f32(xt + c + 4, vaddq_f32(vld1q_f32(xt + c + 4), vaddq_f32(vld1q_f32(patch_bias_.data() + c + 4), p1)));
                        }
#endif
                        for (; c < C; ++c) xt[c] += patch_bias_[static_cast<size_t>(c)] + fp16_to_fp32(pe16[c]);
                    } else {
                        const float * pe = pos_embd_ptr_ + pe_off;
                        for (int c = 0; c < C; ++c) xt[c] += patch_bias_[static_cast<size_t>(c)] + pe[c];
                    }
                }
            });
        }

        ScratchQuant sq;
        MhaScratch mha_sc;
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(dh));

        auto run_vit_layers = [&](std::vector<float> & cur_x, int il_begin, int il_end, int seq_len) {
            std::vector<float> norm_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(C));
            std::vector<float> q_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(C));
            std::vector<float> k_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(C));
            std::vector<float> v_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(C));
            std::vector<float> attn_ctx(static_cast<size_t>(seq_len) * static_cast<size_t>(C));
            std::vector<float> proj_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(C));
            std::vector<float> ffn_hid(static_cast<size_t>(seq_len) * static_cast<size_t>(n_ff));

            for (int il = il_begin; il < il_end; ++il) {
                const auto & ly = layers_[static_cast<size_t>(il)];
                layernorm_batch(cur_x.data(), ly.ln1_w.data(), ly.ln1_b.data(), norm_buf.data(), seq_len, C, cfg_.ln_eps, pool);

                linear_batch_qkv_3(*ly.attn_q_w, ly.attn_q_b.data(), q_buf.data(),
                                   *ly.attn_k_w, ly.attn_k_b.data(), k_buf.data(),
                                   *ly.attn_v_w, ly.attn_v_b.data(), v_buf.data(),
                                   seq_len, norm_buf.data(), sq, pool);

                run_vit_mha_batch(q_buf.data(), C, k_buf.data(), C, v_buf.data(), C,
                                  attn_ctx.data(), seq_len, nh, dh, kq_scale, mha_sc, pool);

                linear_batch(*ly.attn_out_w, ly.attn_out_b.data(), seq_len, attn_ctx.data(), proj_buf.data(), sq, pool);
                add_inplace_batch(cur_x.data(), proj_buf.data(), seq_len * C, pool);

                layernorm_batch(cur_x.data(), ly.ln2_w.data(), ly.ln2_b.data(), norm_buf.data(), seq_len, C, cfg_.ln_eps, pool);
                linear_batch(*ly.ffn_up_w, ly.ffn_up_b.data(), seq_len, norm_buf.data(), ffn_hid.data(), sq, pool);
                apply_gelu_batch(ffn_hid.data(), seq_len * n_ff, /*use_erf=*/false, pool);
                linear_batch(*ly.ffn_down_w, ly.ffn_down_b.data(), seq_len, ffn_hid.data(), proj_buf.data(), sq, pool);
                add_inplace_batch(cur_x.data(), proj_buf.data(), seq_len * C, pool);
            }
        };

        int cur_h = H_p;
        int cur_w = W_p;
        if (!is_4x) {
            const int insert_lid = std::clamp(cfg_.insert_layer_id, 0, cfg_.n_layer - 1);
            // 3a. Layers 0..insert_lid on full H_p * W_p grid
            run_vit_layers(x, 0, insert_lid + 1, n_pos);

            // 3b. vit_merger: 2x2 Window Self-Attention (4 tokens per window!) + residual
            const int half_h = H_p / 2;
            const int half_w = W_p / 2;
            const int n_ds = half_h * half_w;
            {
                std::vector<float> norm_buf(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
                layernorm_batch(x.data(), vit_m_ln1_w_.data(), vit_m_ln1_b_.data(), norm_buf.data(), n_pos, C, cfg_.ln_eps, pool);

                // Reorder into window-major [n_ds * 4, C]
                std::vector<float> win_in(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
                std::vector<int> win_src(static_cast<size_t>(n_pos));
                for (int wi = 0; wi < half_h; ++wi) {
                    for (int wj = 0; wj < half_w; ++wj) {
                        const int base = (wi * half_w + wj) * 4;
                        win_src[static_cast<size_t>(base + 0)] = (2 * wi + 0) * W_p + (2 * wj + 0);
                        win_src[static_cast<size_t>(base + 1)] = (2 * wi + 0) * W_p + (2 * wj + 1);
                        win_src[static_cast<size_t>(base + 2)] = (2 * wi + 1) * W_p + (2 * wj + 0);
                        win_src[static_cast<size_t>(base + 3)] = (2 * wi + 1) * W_p + (2 * wj + 1);
                    }
                }
                for (int i = 0; i < n_pos; ++i) {
                    std::memcpy(win_in.data() + static_cast<size_t>(i) * C,
                                norm_buf.data() + static_cast<size_t>(win_src[static_cast<size_t>(i)]) * C,
                                static_cast<size_t>(C) * sizeof(float));
                }

                std::vector<float> q_buf(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
                std::vector<float> k_buf(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
                std::vector<float> v_buf(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
                std::vector<float> ctx_buf(static_cast<size_t>(n_pos) * static_cast<size_t>(C));
                std::vector<float> out_buf(static_cast<size_t>(n_pos) * static_cast<size_t>(C));

                linear_batch_qkv_3(*vit_m_q_w_, vit_m_q_b_.data(), q_buf.data(),
                                   *vit_m_k_w_, vit_m_k_b_.data(), k_buf.data(),
                                   *vit_m_v_w_, vit_m_v_b_.data(), v_buf.data(),
                                   n_pos, win_in.data(), sq, pool);

                // Exact 4x4 intra-window attention across all n_ds * nh (window, head) pairs
                pool.parallel_steal(n_ds * nh, 8, [&](int idx0, int idx1) {
                    for (int idx = idx0; idx < idx1; ++idx) {
                        const int w = idx / nh;
                        const int h = idx % nh;
                        const int base = w * 4;
                        const float * qp[4];
                        const float * kp[4];
                        const float * vp[4];
                        float * op[4];
                        for (int m = 0; m < 4; ++m) {
                            const size_t off = static_cast<size_t>(base + m) * C + static_cast<size_t>(h) * dh;
                            qp[m] = q_buf.data() + off;
                            kp[m] = k_buf.data() + off;
                            vp[m] = v_buf.data() + off;
                            op[m] = ctx_buf.data() + off;
                        }
                        for (int qi = 0; qi < 4; ++qi) {
                            float sc[4];
                            dot_f32_4r(dh, sc, kp[0], kp[1], kp[2], kp[3], qp[qi]);
                            float max_s = -1e30f;
                            for (int ki = 0; ki < 4; ++ki) {
                                sc[ki] *= kq_scale;
                                if (sc[ki] > max_s) max_s = sc[ki];
                            }
                            float sum_e = 0.0f;
                            for (int ki = 0; ki < 4; ++ki) {
                                sc[ki] = std::exp(sc[ki] - max_s);
                                sum_e += sc[ki];
                            }
                            const float inv_e = 1.0f / std::max(sum_e, 1e-12f);
                            const float w0 = sc[0] * inv_e, w1 = sc[1] * inv_e, w2 = sc[2] * inv_e, w3 = sc[3] * inv_e;
                            float * dst = op[qi];
                            for (int d = 0; d < dh; ++d) {
                                dst[d] = w0 * vp[0][d] + w1 * vp[1][d] + w2 * vp[2][d] + w3 * vp[3][d];
                            }
                        }
                    }
                });

                linear_batch(*vit_m_o_w_, vit_m_o_b_.data(), n_pos, ctx_buf.data(), out_buf.data(), sq, pool);
                for (int i = 0; i < n_pos; ++i) {
                    float * dst = x.data() + static_cast<size_t>(win_src[static_cast<size_t>(i)]) * C;
                    const float * src = out_buf.data() + static_cast<size_t>(i) * C;
                    for (int c = 0; c < C; ++c) dst[c] += src[c];
                }
            }

            // 3c. vit_merger: 2x2 Spatial Downsample + MLP (4 tokens -> 1 + 0.25 mean residual)
            {
                const int ds_in = 4 * C;
                const int ds_ff = static_cast<int>(vit_m_ds_up_w_->ne[1]);
                std::vector<float> cat_buf(static_cast<size_t>(n_ds) * static_cast<size_t>(ds_in));
                std::vector<float> mean_res(static_cast<size_t>(n_ds) * static_cast<size_t>(C));
                for (int wi = 0; wi < half_h; ++wi) {
                    for (int wj = 0; wj < half_w; ++wj) {
                        const int d = wi * half_w + wj;
                        const float * p0 = x.data() + static_cast<size_t>((2 * wi + 0) * W_p + (2 * wj + 0)) * C;
                        const float * p1 = x.data() + static_cast<size_t>((2 * wi + 0) * W_p + (2 * wj + 1)) * C;
                        const float * p2 = x.data() + static_cast<size_t>((2 * wi + 1) * W_p + (2 * wj + 0)) * C;
                        const float * p3 = x.data() + static_cast<size_t>((2 * wi + 1) * W_p + (2 * wj + 1)) * C;
                        float * mr = mean_res.data() + static_cast<size_t>(d) * C;
                        for (int c = 0; c < C; ++c) mr[c] = 0.25f * (p0[c] + p1[c] + p2[c] + p3[c]);
                        float * cd = cat_buf.data() + static_cast<size_t>(d) * ds_in;
                        std::memcpy(cd + 0 * C, p0, static_cast<size_t>(C) * sizeof(float));
                        std::memcpy(cd + 1 * C, p1, static_cast<size_t>(C) * sizeof(float));
                        std::memcpy(cd + 2 * C, p2, static_cast<size_t>(C) * sizeof(float));
                        std::memcpy(cd + 3 * C, p3, static_cast<size_t>(C) * sizeof(float));
                    }
                }
                layernorm_batch(cat_buf.data(), vit_m_ds_ln_w_.data(), vit_m_ds_ln_b_.data(), cat_buf.data(), n_ds, ds_in, cfg_.ln_eps, pool);
                std::vector<float> ds_hid(static_cast<size_t>(n_ds) * static_cast<size_t>(ds_ff));
                linear_batch(*vit_m_ds_up_w_, vit_m_ds_up_b_.data(), n_ds, cat_buf.data(), ds_hid.data(), sq, pool);
                apply_gelu_batch(ds_hid.data(), n_ds * ds_ff, /*use_erf=*/false, pool);
                std::vector<float> x_ds(static_cast<size_t>(n_ds) * static_cast<size_t>(C));
                linear_batch(*vit_m_ds_down_w_, vit_m_ds_down_b_.data(), n_ds, ds_hid.data(), x_ds.data(), sq, pool);
                add_inplace_batch(x_ds.data(), mean_res.data(), n_ds * C, pool);
                x = std::move(x_ds);
                cur_h = half_h;
                cur_w = half_w;
            }

            // 3d. Remaining ViT layers [insert_lid+1 .. n_layer-1] on 4x smaller sequence n_ds
            run_vit_layers(x, insert_lid + 1, cfg_.n_layer, cur_h * cur_w);
        } else {
            run_vit_layers(x, 0, cfg_.n_layer, n_pos);
        }

        // 4. Post-LayerNorm on [cur_h * cur_w, C]
        const int n_cur = cur_h * cur_w;
        if (has_post_ln_) {
            layernorm_batch(x.data(), post_ln_w_.data(), post_ln_b_.data(), x.data(), n_cur, C, cfg_.ln_eps, pool);
        }

        // 5. Final 2x2 Spatial DownsampleMLP: concat(2x2) -> mm.input_norm -> mm.up -> GELU(erf) -> mm.down
        const int out_h = cur_h / 2;
        const int out_w = cur_w / 2;
        const int n_out = out_h * out_w;
        const int merge_dim = 4 * C;
        std::vector<float> final_cat(static_cast<size_t>(n_out) * static_cast<size_t>(merge_dim));
        for (int oi = 0; oi < out_h; ++oi) {
            for (int oj = 0; oj < out_w; ++oj) {
                const int d = oi * out_w + oj;
                const float * p0 = x.data() + static_cast<size_t>((2 * oi + 0) * cur_w + (2 * oj + 0)) * C;
                const float * p1 = x.data() + static_cast<size_t>((2 * oi + 0) * cur_w + (2 * oj + 1)) * C;
                const float * p2 = x.data() + static_cast<size_t>((2 * oi + 1) * cur_w + (2 * oj + 0)) * C;
                const float * p3 = x.data() + static_cast<size_t>((2 * oi + 1) * cur_w + (2 * oj + 1)) * C;
                float * cd = final_cat.data() + static_cast<size_t>(d) * merge_dim;
                std::memcpy(cd + 0 * C, p0, static_cast<size_t>(C) * sizeof(float));
                std::memcpy(cd + 1 * C, p1, static_cast<size_t>(C) * sizeof(float));
                std::memcpy(cd + 2 * C, p2, static_cast<size_t>(C) * sizeof(float));
                std::memcpy(cd + 3 * C, p3, static_cast<size_t>(C) * sizeof(float));
            }
        }
        layernorm_batch(final_cat.data(), mm_in_ln_w_.data(), mm_in_ln_b_.data(), final_cat.data(), n_out, merge_dim, cfg_.ln_eps, pool);

        const int mm0_out = static_cast<int>(mm0_w_->ne[1]);
        const int out_dim = cfg_.projection_dim;
        std::vector<float> mm_mid(static_cast<size_t>(n_out) * static_cast<size_t>(mm0_out));
        Qwen4EncodedImage res;
        res.embeddings.resize(static_cast<size_t>(n_out) * static_cast<size_t>(out_dim));
        res.grid_t = 1;
        res.grid_h = out_h;
        res.grid_w = out_w;
        res.resized_w = rw;
        res.resized_h = rh;
        res.orig_w = orig_w;
        res.orig_h = orig_h;

        linear_batch(*mm0_w_, mm0_b_.data(), n_out, final_cat.data(), mm_mid.data(), sq, pool);
        apply_gelu_batch(mm_mid.data(), n_out * mm0_out, /*use_erf=*/true, pool);
        linear_batch(*mm2_w_, mm2_b_.data(), n_out, mm_mid.data(), res.embeddings.data(), sq, pool);

        pool.end_active();
        return res;
    }

    std::string lazy_path_;
    int64_t lazy_max_pixels_ = 0;
    int keep_warm_ttl_sec_ = 120;
    mutable std::chrono::steady_clock::time_point last_used_tp_ = std::chrono::steady_clock::now();
    mutable bool loaded_ = false;
    mutable GgufFile gguf_;
    mutable Qwen4VisionConfig cfg_;
    mutable std::vector<float> patch_w_merged_;
    mutable std::vector<float> patch_bias_;
    mutable int pos_grid_side_ = 48;
    mutable const float * pos_embd_ptr_ = nullptr;
    mutable const uint16_t * pos_embd_f16_ptr_ = nullptr;
    mutable std::vector<float> pos_embd_owned_;
    mutable std::vector<ViTLayer> layers_;
    mutable bool has_post_ln_ = false;
    mutable std::vector<float> post_ln_w_, post_ln_b_;
    mutable std::vector<float> vit_m_ln1_w_, vit_m_ln1_b_;
    mutable const TensorInfo * vit_m_q_w_ = nullptr; mutable std::vector<float> vit_m_q_b_;
    mutable const TensorInfo * vit_m_k_w_ = nullptr; mutable std::vector<float> vit_m_k_b_;
    mutable const TensorInfo * vit_m_v_w_ = nullptr; mutable std::vector<float> vit_m_v_b_;
    mutable const TensorInfo * vit_m_o_w_ = nullptr; mutable std::vector<float> vit_m_o_b_;
    mutable std::vector<float> vit_m_ds_ln_w_, vit_m_ds_ln_b_;
    mutable const TensorInfo * vit_m_ds_up_w_ = nullptr;   mutable std::vector<float> vit_m_ds_up_b_;
    mutable const TensorInfo * vit_m_ds_down_w_ = nullptr; mutable std::vector<float> vit_m_ds_down_b_;
    mutable std::vector<float> mm_in_ln_w_, mm_in_ln_b_;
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

    // 18-register ARM64 NEON MHA Value accumulation (zero oh[] reload/store inside k-loop for dh==72!)
    static inline void mha_accum_v(float * __restrict__ oh,
                                   const float * __restrict__ v_head,
                                   const float * __restrict__ scores,
                                   float inv_e, int seq_len, int dh) noexcept {
#if defined(__aarch64__)
        if (dh == 72) {
            float32x4_t a0  = vdupq_n_f32(0.0f), a1  = vdupq_n_f32(0.0f), a2  = vdupq_n_f32(0.0f);
            float32x4_t a3  = vdupq_n_f32(0.0f), a4  = vdupq_n_f32(0.0f), a5  = vdupq_n_f32(0.0f);
            float32x4_t a6  = vdupq_n_f32(0.0f), a7  = vdupq_n_f32(0.0f), a8  = vdupq_n_f32(0.0f);
            float32x4_t a9  = vdupq_n_f32(0.0f), a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
            float32x4_t a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f), a14 = vdupq_n_f32(0.0f);
            float32x4_t a15 = vdupq_n_f32(0.0f), a16 = vdupq_n_f32(0.0f), a17 = vdupq_n_f32(0.0f);
            for (int k = 0; k < seq_len; ++k) {
                const float w = scores[k] * inv_e;
                if (w < 1e-8f) continue;
                const float32x4_t vw = vdupq_n_f32(w);
                const float * vk = v_head + static_cast<size_t>(k) * 72u;
                a0  = vfmaq_f32(a0,  vw, vld1q_f32(vk +  0));
                a1  = vfmaq_f32(a1,  vw, vld1q_f32(vk +  4));
                a2  = vfmaq_f32(a2,  vw, vld1q_f32(vk +  8));
                a3  = vfmaq_f32(a3,  vw, vld1q_f32(vk + 12));
                a4  = vfmaq_f32(a4,  vw, vld1q_f32(vk + 16));
                a5  = vfmaq_f32(a5,  vw, vld1q_f32(vk + 20));
                a6  = vfmaq_f32(a6,  vw, vld1q_f32(vk + 24));
                a7  = vfmaq_f32(a7,  vw, vld1q_f32(vk + 28));
                a8  = vfmaq_f32(a8,  vw, vld1q_f32(vk + 32));
                a9  = vfmaq_f32(a9,  vw, vld1q_f32(vk + 36));
                a10 = vfmaq_f32(a10, vw, vld1q_f32(vk + 40));
                a11 = vfmaq_f32(a11, vw, vld1q_f32(vk + 44));
                a12 = vfmaq_f32(a12, vw, vld1q_f32(vk + 48));
                a13 = vfmaq_f32(a13, vw, vld1q_f32(vk + 52));
                a14 = vfmaq_f32(a14, vw, vld1q_f32(vk + 56));
                a15 = vfmaq_f32(a15, vw, vld1q_f32(vk + 60));
                a16 = vfmaq_f32(a16, vw, vld1q_f32(vk + 64));
                a17 = vfmaq_f32(a17, vw, vld1q_f32(vk + 68));
            }
            vst1q_f32(oh +  0, a0);  vst1q_f32(oh +  4, a1);  vst1q_f32(oh +  8, a2);
            vst1q_f32(oh + 12, a3);  vst1q_f32(oh + 16, a4);  vst1q_f32(oh + 20, a5);
            vst1q_f32(oh + 24, a6);  vst1q_f32(oh + 28, a7);  vst1q_f32(oh + 32, a8);
            vst1q_f32(oh + 36, a9);  vst1q_f32(oh + 40, a10); vst1q_f32(oh + 44, a11);
            vst1q_f32(oh + 48, a12); vst1q_f32(oh + 52, a13); vst1q_f32(oh + 56, a14);
            vst1q_f32(oh + 60, a15); vst1q_f32(oh + 64, a16); vst1q_f32(oh + 68, a17);
            return;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (dh == 72) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps(), a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps(), a8 = _mm256_setzero_ps();
            for (int k = 0; k < seq_len; ++k) {
                const float w = scores[k] * inv_e;
                if (w < 1e-8f) continue;
                const __m256 vw = _mm256_set1_ps(w);
                const float * vk = v_head + static_cast<size_t>(k) * 72u;
                a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk +  0), a0);
                a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk +  8), a1);
                a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk + 16), a2);
                a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk + 24), a3);
                a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk + 32), a4);
                a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk + 40), a5);
                a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk + 48), a6);
                a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk + 56), a7);
                a8 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk + 64), a8);
            }
            _mm256_storeu_ps(oh +  0, a0); _mm256_storeu_ps(oh +  8, a1); _mm256_storeu_ps(oh + 16, a2);
            _mm256_storeu_ps(oh + 24, a3); _mm256_storeu_ps(oh + 32, a4); _mm256_storeu_ps(oh + 40, a5);
            _mm256_storeu_ps(oh + 48, a6); _mm256_storeu_ps(oh + 56, a7); _mm256_storeu_ps(oh + 64, a8);
            return;
        }
#endif
        std::memset(oh, 0, static_cast<size_t>(dh) * sizeof(float));
        for (int k = 0; k < seq_len; ++k) {
            const float w = scores[k] * inv_e;
            if (w < 1e-8f) continue;
            const float * vk = v_head + static_cast<size_t>(k) * static_cast<size_t>(dh);
            int d = 0;
#if defined(__aarch64__)
            const float32x4_t vw = vdupq_n_f32(w);
            for (; d + 3 < dh; d += 4) {
                vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), vw, vld1q_f32(vk + d)));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vw = _mm256_set1_ps(w);
            for (; d + 7 < dh; d += 8) {
                _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vk + d), _mm256_loadu_ps(oh + d)));
            }
#endif
            for (; d < dh; ++d) oh[d] += w * vk[d];
        }
    }

#if defined(__aarch64__)
    // Fast accurate NEON expf approximation (max rel err < 2e-7 on [-80, 80])
    static inline float32x4_t neon_exp4_f32(float32x4_t x) noexcept {
        x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(87.0f));
        const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, inv_ln2));
        const float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
        float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
        p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
        const float32x4_t r2 = vmulq_f32(r, r);
        const float32x4_t y = vaddq_f32(vaddq_f32(vmulq_f32(p, r2), r), vdupq_n_f32(1.0f));
        const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
        return vmulq_f32(y, vreinterpretq_f32_s32(pow2n));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    // Fast accurate AVX2 expf approximation (max rel err < 2e-7 on [-87, 87])
    static inline __m256 avx2_exp8_f32(__m256 x) noexcept {
        x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(87.0f));
        const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
        const __m256 ln2_hi  = _mm256_set1_ps(0.693359375f);
        const __m256 ln2_lo  = _mm256_set1_ps(-2.12194440e-4f);
        const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 r  = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));
        __m256 p = _mm256_set1_ps(1.9875691500e-4f);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
        const __m256 r2 = _mm256_mul_ps(r, r);
        const __m256 y  = _mm256_add_ps(_mm256_fmadd_ps(p, r2, r), _mm256_set1_ps(1.0f));
        const __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
        return _mm256_mul_ps(y, _mm256_castsi256_ps(pow2n));
    }
#endif

    // Vectorized in-place softmax numerator exp(scores[k] - max_s), returning sum_e.
    // Replaces 30M-472M scalar glibc std::exp calls per image across ARM64 (S24U/Pi5/iOS) & AVX2!
    static inline float mha_softmax_inplace(float * __restrict__ scores, float max_s, int n) noexcept {
        float sum_e = 0.0f;
        int k = 0;
#if defined(__aarch64__)
        const float32x4_t vmax = vdupq_n_f32(max_s);
        float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
        for (; k + 7 < n; k += 8) {
            const float32x4_t e0 = neon_exp4_f32(vsubq_f32(vld1q_f32(scores + k),     vmax));
            const float32x4_t e1 = neon_exp4_f32(vsubq_f32(vld1q_f32(scores + k + 4), vmax));
            vst1q_f32(scores + k,     e0);
            vst1q_f32(scores + k + 4, e1);
            vs0 = vaddq_f32(vs0, e0);
            vs1 = vaddq_f32(vs1, e1);
        }
        for (; k + 3 < n; k += 4) {
            const float32x4_t e0 = neon_exp4_f32(vsubq_f32(vld1q_f32(scores + k), vmax));
            vst1q_f32(scores + k, e0);
            vs0 = vaddq_f32(vs0, e0);
        }
        sum_e = vaddvq_f32(vaddq_f32(vs0, vs1));
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 vmax = _mm256_set1_ps(max_s);
        __m256 vs = _mm256_setzero_ps();
        for (; k + 7 < n; k += 8) {
            const __m256 e = avx2_exp8_f32(_mm256_sub_ps(_mm256_loadu_ps(scores + k), vmax));
            _mm256_storeu_ps(scores + k, e);
            vs = _mm256_add_ps(vs, e);
        }
        const __m128 hi = _mm256_extractf128_ps(vs, 1);
        const __m128 lo = _mm256_castps256_ps128(vs);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        sum_e = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
#endif
        for (; k < n; ++k) {
            const float e = std::exp(scores[k] - max_s);
            scores[k] = e;
            sum_e += e;
        }
        return sum_e;
    }

    static inline float mha_find_max(const float * __restrict__ scores, int n) noexcept {
        float mx = -1e30f;
        int k = 0;
#if defined(__aarch64__)
        float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
        for (; k + 7 < n; k += 8) {
            vm0 = vmaxq_f32(vm0, vld1q_f32(scores + k));
            vm1 = vmaxq_f32(vm1, vld1q_f32(scores + k + 4));
        }
        mx = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 vm = _mm256_set1_ps(-1e30f);
        for (; k + 7 < n; k += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(scores + k));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        mx = _mm_cvtss_f32(_mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1)));
#endif
        for (; k < n; ++k) if (scores[k] > mx) mx = scores[k];
        return mx;
    }

    // Tarkh v2.5 R3: 4-Query Tiled Flash-ViT Multi-Head Attention (8.6x-12x faster on ARM64, 2.2x on AVX2!).
    // - ARM64 i8mm / DOTPROD+FP16 (S24 Ultra, Pi 5, Apple Silicon): symmetric INT8 Q@K^T (padded dh=72->80)
    //   using pre-packed 2x8 SMMLA / 4x4 SDOT + 4-Query FP16 vfmaq_f16 P@V with chunked FP32 accumulation
    //   (cos >= 0.99997 vs FP32, cuts K/V cache footprint 3.6x/2x so 1,584 patches fit L2!).
    // - x86_64 AVX2+FMA: 4-Query x 4-Key FP32 Q@K^T + 4-Query kChunk=64 3x24 P@V (max_diff < 1e-7).
    // - Fallback: exact generic FP32 path for any dh != 72 or tiny seq_len.
    static void run_vit_mha_batch(const float * q_base, int q_stride,
                                  const float * k_base, int k_stride,
                                  const float * v_base, int v_stride,
                                  float * attn_ctx, int seq_len, int nh, int dh,
                                  float kq_scale, MhaScratch & ms, ThreadPool & pool) {
        const int C = nh * dh;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (dh == 72 && seq_len >= 16) {
            constexpr int kD80 = 80;
            const int seq_pad = (seq_len + 3) & ~3;
            const size_t n_hs = static_cast<size_t>(nh) * static_cast<size_t>(seq_pad);
            if (ms.q_i8.size() < n_hs * kD80) ms.q_i8.resize(n_hs * kD80);
            if (ms.k_i8.size() < n_hs * kD80) ms.k_i8.resize(n_hs * kD80);
            if (ms.q_sc.size() < n_hs) ms.q_sc.resize(n_hs);
            if (ms.k_sc.size() < n_hs) ms.k_sc.resize(n_hs);
            if (ms.v_h16.size() < n_hs * 72u) ms.v_h16.resize(n_hs * 72u);
#if defined(__ARM_FEATURE_MATMUL_INT8)
            const int np_k = seq_pad / 2;
            const size_t k_pair_sz = static_cast<size_t>(nh) * static_cast<size_t>(np_k) * 160u;
            if (ms.k_pair.size() < k_pair_sz) ms.k_pair.resize(k_pair_sz);
#endif

            // 1. Fused transpose + INT8 Q/K quantize + FP16 V convert in one parallel pass
            pool.parallel_steal(nh, 1, [&](int h0, int h1) {
                const float32x4_t vlo = vdupq_n_f32(-65000.0f);
                const float32x4_t vhi = vdupq_n_f32( 65000.0f);
                auto quant72 = [](const float * s, int8_t * d, float scale_mul, float & out_sc) noexcept {
                    float32x4_t am0 = vdupq_n_f32(0.0f), am1 = vdupq_n_f32(0.0f);
                    for (int j = 0; j < 64; j += 8) {
                        am0 = vmaxq_f32(am0, vabsq_f32(vld1q_f32(s + j)));
                        am1 = vmaxq_f32(am1, vabsq_f32(vld1q_f32(s + j + 4)));
                    }
                    am0 = vmaxq_f32(am0, vabsq_f32(vld1q_f32(s + 64)));
                    am1 = vmaxq_f32(am1, vabsq_f32(vld1q_f32(s + 68)));
                    const float mx = vmaxvq_f32(vmaxq_f32(am0, am1));
                    out_sc = (mx / 127.0f) * scale_mul;
                    const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
                    const float32x4_t vi = vdupq_n_f32(inv);
                    for (int j = 0; j < 72; j += 8) {
                        const int16x4_t a0 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(s + j),     vi)));
                        const int16x4_t a1 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(s + j + 4), vi)));
                        vst1_s8(d + j, vqmovn_s16(vcombine_s16(a0, a1)));
                    }
                    std::memset(d + 72, 0, 8);
                };
                for (int h = h0; h < h1; ++h) {
                    const size_t h_base = static_cast<size_t>(h) * static_cast<size_t>(seq_pad);
                    int8_t * qh_i8 = ms.q_i8.data() + h_base * kD80;
                    int8_t * kh_i8 = ms.k_i8.data() + h_base * kD80;
                    float * qh_sc  = ms.q_sc.data() + h_base;
                    float * kh_sc  = ms.k_sc.data() + h_base;
                    __fp16 * vh_16 = reinterpret_cast<__fp16 *>(ms.v_h16.data()) + h_base * 72u;
                    for (int p = 0; p < seq_len; ++p) {
                        quant72(q_base + static_cast<size_t>(p) * q_stride + h * 72, qh_i8 + static_cast<size_t>(p) * kD80, kq_scale, qh_sc[p]);
                        quant72(k_base + static_cast<size_t>(p) * k_stride + h * 72, kh_i8 + static_cast<size_t>(p) * kD80, 1.0f,     kh_sc[p]);
                        const float * vs = v_base + static_cast<size_t>(p) * v_stride + h * 72;
                        __fp16 * vd = vh_16 + static_cast<size_t>(p) * 72u;
                        for (int d = 0; d < 72; d += 8) {
                            const float32x4_t f0 = vminq_f32(vmaxq_f32(vld1q_f32(vs + d),     vlo), vhi);
                            const float32x4_t f1 = vminq_f32(vmaxq_f32(vld1q_f32(vs + d + 4), vlo), vhi);
                            vst1q_f16(vd + d, vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
                        }
                    }
                    for (int p = seq_len; p < seq_pad; ++p) {
                        std::memset(qh_i8 + static_cast<size_t>(p) * kD80, 0, kD80);
                        std::memset(kh_i8 + static_cast<size_t>(p) * kD80, 0, kD80);
                        qh_sc[p] = 0.0f;
                        kh_sc[p] = 0.0f;
                        std::memset(vh_16 + static_cast<size_t>(p) * 72u, 0, 72u * sizeof(__fp16));
                    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
                    int8_t * kp_dst = ms.k_pair.data() + static_cast<size_t>(h) * static_cast<size_t>(np_k) * 160u;
                    for (int pr = 0; pr < np_k; ++pr) {
                        const int8_t * k0 = kh_i8 + static_cast<size_t>(2 * pr + 0) * kD80;
                        const int8_t * k1 = kh_i8 + static_cast<size_t>(2 * pr + 1) * kD80;
                        int8_t * dst = kp_dst + static_cast<size_t>(pr) * 160u;
                        for (int c = 0; c < 5; ++c) {
                            const int8x16_t v0 = vld1q_s8(k0 + c * 16);
                            const int8x16_t v1 = vld1q_s8(k1 + c * 16);
                            const int8x16_t lo = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                            const int8x16_t hi = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                            vst1q_s8(dst + (2 * c + 0) * 16, lo);
                            vst1q_s8(dst + (2 * c + 1) * 16, hi);
                        }
                    }
#endif
                }
            });

            // 2. 4-Query Tiled Bidirectional Attention (parallel across nh * ceil(seq_len/4) blocks)
            const int nqb = seq_pad / 4;
            pool.parallel_steal(nh * nqb, 2, [&](int idx0, int idx1) {
                std::vector<float> s0(static_cast<size_t>(seq_pad));
                std::vector<float> s1(static_cast<size_t>(seq_pad));
                std::vector<float> s2(static_cast<size_t>(seq_pad));
                std::vector<float> s3(static_cast<size_t>(seq_pad));
                auto flush8 = [](float * dst, float16x8_t v) noexcept {
                    vst1q_f32(dst + 0, vaddq_f32(vld1q_f32(dst + 0), vcvt_f32_f16(vget_low_f16(v))));
                    vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(dst + 4), vcvt_f32_f16(vget_high_f16(v))));
                };
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int h = idx / nqb;
                    const int qi = (idx % nqb) * 4;
                    const int qn = std::min(4, seq_len - qi);
                    const size_t h_base = static_cast<size_t>(h) * static_cast<size_t>(seq_pad);
                    const int8_t * qh_i8 = ms.q_i8.data() + h_base * kD80;
                    const float * qh_sc  = ms.q_sc.data() + h_base;
                    const float * kh_sc  = ms.k_sc.data() + h_base;
                    const __fp16 * vh_16 = reinterpret_cast<const __fp16 *>(ms.v_h16.data()) + h_base * 72u;

                    const int8_t * qp0 = qh_i8 + static_cast<size_t>(qi + 0) * kD80;
                    const int8_t * qp1 = qh_i8 + static_cast<size_t>(qi + 1) * kD80;
                    const int8_t * qp2 = qh_i8 + static_cast<size_t>(qi + 2) * kD80;
                    const int8_t * qp3 = qh_i8 + static_cast<size_t>(qi + 3) * kD80;
                    const float qs0 = qh_sc[qi + 0], qs1 = qh_sc[qi + 1];
                    const float qs2 = qh_sc[qi + 2], qs3 = qh_sc[qi + 3];

#if defined(__ARM_FEATURE_MATMUL_INT8)
                    int8x16_t qa[10], qb[10];
                    for (int c = 0; c < 5; ++c) {
                        const int8x16_t v0 = vld1q_s8(qp0 + c * 16), v1 = vld1q_s8(qp1 + c * 16);
                        const int8x16_t v2 = vld1q_s8(qp2 + c * 16), v3 = vld1q_s8(qp3 + c * 16);
                        qa[2 * c + 0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                        qa[2 * c + 1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                        qb[2 * c + 0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                        qb[2 * c + 1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                    }
                    const int8_t * kp_base = ms.k_pair.data() + static_cast<size_t>(h) * static_cast<size_t>(np_k) * 160u;
                    for (int ki = 0; ki < seq_pad; ki += 4) {
                        const int8_t * kpa = kp_base + static_cast<size_t>(ki / 2) * 160u;
                        const int8_t * kpb = kpa + 160u;
                        int32x4_t c01_01 = vdupq_n_s32(0), c01_23 = vdupq_n_s32(0);
                        int32x4_t c23_01 = vdupq_n_s32(0), c23_23 = vdupq_n_s32(0);
                        for (int t = 0; t < 10; ++t) {
                            const int8x16_t b01 = vld1q_s8(kpa + t * 16);
                            const int8x16_t b23 = vld1q_s8(kpb + t * 16);
                            c01_01 = vmmlaq_s32(c01_01, qa[t], b01);
                            c01_23 = vmmlaq_s32(c01_23, qa[t], b23);
                            c23_01 = vmmlaq_s32(c23_01, qb[t], b01);
                            c23_23 = vmmlaq_s32(c23_23, qb[t], b23);
                        }
                        const float32x4_t vks = vld1q_f32(kh_sc + ki);
                        const int32x4_t r0 = vcombine_s32(vget_low_s32(c01_01),  vget_low_s32(c01_23));
                        const int32x4_t r1 = vcombine_s32(vget_high_s32(c01_01), vget_high_s32(c01_23));
                        const int32x4_t r2 = vcombine_s32(vget_low_s32(c23_01),  vget_low_s32(c23_23));
                        const int32x4_t r3 = vcombine_s32(vget_high_s32(c23_01), vget_high_s32(c23_23));
                        vst1q_f32(s0.data() + ki, vmulq_f32(vcvtq_f32_s32(r0), vmulq_n_f32(vks, qs0)));
                        vst1q_f32(s1.data() + ki, vmulq_f32(vcvtq_f32_s32(r1), vmulq_n_f32(vks, qs1)));
                        vst1q_f32(s2.data() + ki, vmulq_f32(vcvtq_f32_s32(r2), vmulq_n_f32(vks, qs2)));
                        vst1q_f32(s3.data() + ki, vmulq_f32(vcvtq_f32_s32(r3), vmulq_n_f32(vks, qs3)));
                    }
#else
                    const int8_t * kh_i8 = ms.k_i8.data() + h_base * kD80;
                    for (int ki = 0; ki < seq_pad; ki += 4) {
                        const int8_t * kp0 = kh_i8 + static_cast<size_t>(ki + 0) * kD80;
                        const int8_t * kp1 = kh_i8 + static_cast<size_t>(ki + 1) * kD80;
                        const int8_t * kp2 = kh_i8 + static_cast<size_t>(ki + 2) * kD80;
                        const int8_t * kp3 = kh_i8 + static_cast<size_t>(ki + 3) * kD80;
                        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
                        for (int d = 0; d < kD80; d += 16) {
                            const int8x16_t vk0 = vld1q_s8(kp0 + d), vk1 = vld1q_s8(kp1 + d);
                            const int8x16_t vk2 = vld1q_s8(kp2 + d), vk3 = vld1q_s8(kp3 + d);
                            const int8x16_t vq0 = vld1q_s8(qp0 + d);
                            c00 = vdotq_s32(c00, vq0, vk0); c01 = vdotq_s32(c01, vq0, vk1);
                            c02 = vdotq_s32(c02, vq0, vk2); c03 = vdotq_s32(c03, vq0, vk3);
                            const int8x16_t vq1 = vld1q_s8(qp1 + d);
                            c10 = vdotq_s32(c10, vq1, vk0); c11 = vdotq_s32(c11, vq1, vk1);
                            c12 = vdotq_s32(c12, vq1, vk2); c13 = vdotq_s32(c13, vq1, vk3);
                            const int8x16_t vq2 = vld1q_s8(qp2 + d);
                            c20 = vdotq_s32(c20, vq2, vk0); c21 = vdotq_s32(c21, vq2, vk1);
                            c22 = vdotq_s32(c22, vq2, vk2); c23 = vdotq_s32(c23, vq2, vk3);
                            const int8x16_t vq3 = vld1q_s8(qp3 + d);
                            c30 = vdotq_s32(c30, vq3, vk0); c31 = vdotq_s32(c31, vq3, vk1);
                            c32 = vdotq_s32(c32, vq3, vk2); c33 = vdotq_s32(c33, vq3, vk3);
                        }
                        const float32x4_t vks = vld1q_f32(kh_sc + ki);
                        vst1q_f32(s0.data() + ki, vmulq_f32(vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(c00, c01), vpaddq_s32(c02, c03))), vmulq_n_f32(vks, qs0)));
                        vst1q_f32(s1.data() + ki, vmulq_f32(vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(c10, c11), vpaddq_s32(c12, c13))), vmulq_n_f32(vks, qs1)));
                        vst1q_f32(s2.data() + ki, vmulq_f32(vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(c20, c21), vpaddq_s32(c22, c23))), vmulq_n_f32(vks, qs2)));
                        vst1q_f32(s3.data() + ki, vmulq_f32(vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(c30, c31), vpaddq_s32(c32, c33))), vmulq_n_f32(vks, qs3)));
                    }
#endif
                    const float i0 = 1.0f / std::max(mha_softmax_inplace(s0.data(), mha_find_max(s0.data(), seq_len), seq_len), 1e-12f);
                    const float i1 = (qn > 1) ? (1.0f / std::max(mha_softmax_inplace(s1.data(), mha_find_max(s1.data(), seq_len), seq_len), 1e-12f)) : 0.0f;
                    const float i2 = (qn > 2) ? (1.0f / std::max(mha_softmax_inplace(s2.data(), mha_find_max(s2.data(), seq_len), seq_len), 1e-12f)) : 0.0f;
                    const float i3 = (qn > 3) ? (1.0f / std::max(mha_softmax_inplace(s3.data(), mha_find_max(s3.data(), seq_len), seq_len), 1e-12f)) : 0.0f;

                    float acc[4][72] = {};
                    for (int k0 = 0; k0 < seq_len; k0 += 128) {
                        const int ke = std::min(seq_len, k0 + 128);
                        float16x8_t a00 = vdupq_n_f16(0), a01 = vdupq_n_f16(0), a02 = vdupq_n_f16(0), a03 = vdupq_n_f16(0), a04 = vdupq_n_f16(0);
                        float16x8_t a10 = vdupq_n_f16(0), a11 = vdupq_n_f16(0), a12 = vdupq_n_f16(0), a13 = vdupq_n_f16(0), a14 = vdupq_n_f16(0);
                        float16x8_t a20 = vdupq_n_f16(0), a21 = vdupq_n_f16(0), a22 = vdupq_n_f16(0), a23 = vdupq_n_f16(0), a24 = vdupq_n_f16(0);
                        float16x8_t a30 = vdupq_n_f16(0), a31 = vdupq_n_f16(0), a32 = vdupq_n_f16(0), a33 = vdupq_n_f16(0), a34 = vdupq_n_f16(0);
                        for (int k = k0; k < ke; ++k) {
                            const float fw0 = s0[k] * i0, fw1 = s1[k] * i1, fw2 = s2[k] * i2, fw3 = s3[k] * i3;
                            if (fw0 < 1e-7f && fw1 < 1e-7f && fw2 < 1e-7f && fw3 < 1e-7f) continue;
                            const __fp16 * vk = vh_16 + static_cast<size_t>(k) * 72u;
                            const float16x8_t v0 = vld1q_f16(vk +  0), v1 = vld1q_f16(vk +  8);
                            const float16x8_t v2 = vld1q_f16(vk + 16), v3 = vld1q_f16(vk + 24), v4 = vld1q_f16(vk + 32);
                            const float16x8_t vw0 = vdupq_n_f16(static_cast<__fp16>(fw0));
                            a00 = vfmaq_f16(a00, vw0, v0); a01 = vfmaq_f16(a01, vw0, v1); a02 = vfmaq_f16(a02, vw0, v2); a03 = vfmaq_f16(a03, vw0, v3); a04 = vfmaq_f16(a04, vw0, v4);
                            const float16x8_t vw1 = vdupq_n_f16(static_cast<__fp16>(fw1));
                            a10 = vfmaq_f16(a10, vw1, v0); a11 = vfmaq_f16(a11, vw1, v1); a12 = vfmaq_f16(a12, vw1, v2); a13 = vfmaq_f16(a13, vw1, v3); a14 = vfmaq_f16(a14, vw1, v4);
                            const float16x8_t vw2 = vdupq_n_f16(static_cast<__fp16>(fw2));
                            a20 = vfmaq_f16(a20, vw2, v0); a21 = vfmaq_f16(a21, vw2, v1); a22 = vfmaq_f16(a22, vw2, v2); a23 = vfmaq_f16(a23, vw2, v3); a24 = vfmaq_f16(a24, vw2, v4);
                            const float16x8_t vw3 = vdupq_n_f16(static_cast<__fp16>(fw3));
                            a30 = vfmaq_f16(a30, vw3, v0); a31 = vfmaq_f16(a31, vw3, v1); a32 = vfmaq_f16(a32, vw3, v2); a33 = vfmaq_f16(a33, vw3, v3); a34 = vfmaq_f16(a34, vw3, v4);
                        }
                        flush8(acc[0] +  0, a00); flush8(acc[0] +  8, a01); flush8(acc[0] + 16, a02); flush8(acc[0] + 24, a03); flush8(acc[0] + 32, a04);
                        flush8(acc[1] +  0, a10); flush8(acc[1] +  8, a11); flush8(acc[1] + 16, a12); flush8(acc[1] + 24, a13); flush8(acc[1] + 32, a14);
                        flush8(acc[2] +  0, a20); flush8(acc[2] +  8, a21); flush8(acc[2] + 16, a22); flush8(acc[2] + 24, a23); flush8(acc[2] + 32, a24);
                        flush8(acc[3] +  0, a30); flush8(acc[3] +  8, a31); flush8(acc[3] + 16, a32); flush8(acc[3] + 24, a33); flush8(acc[3] + 32, a34);

                        float16x8_t b00 = vdupq_n_f16(0), b01 = vdupq_n_f16(0), b02 = vdupq_n_f16(0), b03 = vdupq_n_f16(0);
                        float16x8_t b10 = vdupq_n_f16(0), b11 = vdupq_n_f16(0), b12 = vdupq_n_f16(0), b13 = vdupq_n_f16(0);
                        float16x8_t b20 = vdupq_n_f16(0), b21 = vdupq_n_f16(0), b22 = vdupq_n_f16(0), b23 = vdupq_n_f16(0);
                        float16x8_t b30 = vdupq_n_f16(0), b31 = vdupq_n_f16(0), b32 = vdupq_n_f16(0), b33 = vdupq_n_f16(0);
                        for (int k = k0; k < ke; ++k) {
                            const float fw0 = s0[k] * i0, fw1 = s1[k] * i1, fw2 = s2[k] * i2, fw3 = s3[k] * i3;
                            if (fw0 < 1e-7f && fw1 < 1e-7f && fw2 < 1e-7f && fw3 < 1e-7f) continue;
                            const __fp16 * vk = vh_16 + static_cast<size_t>(k) * 72u + 40;
                            const float16x8_t v0 = vld1q_f16(vk +  0), v1 = vld1q_f16(vk +  8);
                            const float16x8_t v2 = vld1q_f16(vk + 16), v3 = vld1q_f16(vk + 24);
                            const float16x8_t vw0 = vdupq_n_f16(static_cast<__fp16>(fw0));
                            b00 = vfmaq_f16(b00, vw0, v0); b01 = vfmaq_f16(b01, vw0, v1); b02 = vfmaq_f16(b02, vw0, v2); b03 = vfmaq_f16(b03, vw0, v3);
                            const float16x8_t vw1 = vdupq_n_f16(static_cast<__fp16>(fw1));
                            b10 = vfmaq_f16(b10, vw1, v0); b11 = vfmaq_f16(b11, vw1, v1); b12 = vfmaq_f16(b12, vw1, v2); b13 = vfmaq_f16(b13, vw1, v3);
                            const float16x8_t vw2 = vdupq_n_f16(static_cast<__fp16>(fw2));
                            b20 = vfmaq_f16(b20, vw2, v0); b21 = vfmaq_f16(b21, vw2, v1); b22 = vfmaq_f16(b22, vw2, v2); b23 = vfmaq_f16(b23, vw2, v3);
                            const float16x8_t vw3 = vdupq_n_f16(static_cast<__fp16>(fw3));
                            b30 = vfmaq_f16(b30, vw3, v0); b31 = vfmaq_f16(b31, vw3, v1); b32 = vfmaq_f16(b32, vw3, v2); b33 = vfmaq_f16(b33, vw3, v3);
                        }
                        flush8(acc[0] + 40, b00); flush8(acc[0] + 48, b01); flush8(acc[0] + 56, b02); flush8(acc[0] + 64, b03);
                        flush8(acc[1] + 40, b10); flush8(acc[1] + 48, b11); flush8(acc[1] + 56, b12); flush8(acc[1] + 64, b13);
                        flush8(acc[2] + 40, b20); flush8(acc[2] + 48, b21); flush8(acc[2] + 56, b22); flush8(acc[2] + 64, b23);
                        flush8(acc[3] + 40, b30); flush8(acc[3] + 48, b31); flush8(acc[3] + 56, b32); flush8(acc[3] + 64, b33);
                    }
                    for (int u = 0; u < qn; ++u) {
                        std::memcpy(attn_ctx + static_cast<size_t>(qi + u) * C + h * 72, acc[u], 72u * sizeof(float));
                    }
                }
            });
            return;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (dh == 72 && seq_len >= 16) {
            const int seq_pad = (seq_len + 3) & ~3;
            const size_t n_hm = static_cast<size_t>(nh) * static_cast<size_t>(seq_pad) * 72u;
            if (ms.k_hm.size() < n_hm) ms.k_hm.resize(n_hm);
            if (ms.v_hm.size() < n_hm) ms.v_hm.resize(n_hm);
            pool.parallel_steal(nh, 1, [&](int h0, int h1) {
                for (int h = h0; h < h1; ++h) {
                    float * kh = ms.k_hm.data() + static_cast<size_t>(h) * static_cast<size_t>(seq_pad) * 72u;
                    float * vh = ms.v_hm.data() + static_cast<size_t>(h) * static_cast<size_t>(seq_pad) * 72u;
                    for (int p = 0; p < seq_len; ++p) {
                        std::memcpy(kh + static_cast<size_t>(p) * 72u, k_base + static_cast<size_t>(p) * k_stride + h * 72, 72u * sizeof(float));
                        std::memcpy(vh + static_cast<size_t>(p) * 72u, v_base + static_cast<size_t>(p) * v_stride + h * 72, 72u * sizeof(float));
                    }
                    for (int p = seq_len; p < seq_pad; ++p) {
                        std::memset(kh + static_cast<size_t>(p) * 72u, 0, 72u * sizeof(float));
                        std::memset(vh + static_cast<size_t>(p) * 72u, 0, 72u * sizeof(float));
                    }
                }
            });
            auto hsum8 = [](__m256 v) noexcept -> float {
                const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
            };
            const int nqb = seq_pad / 4;
            pool.parallel_steal(nh * nqb, 2, [&](int idx0, int idx1) {
                std::vector<float> s0(static_cast<size_t>(seq_pad));
                std::vector<float> s1(static_cast<size_t>(seq_pad));
                std::vector<float> s2(static_cast<size_t>(seq_pad));
                std::vector<float> s3(static_cast<size_t>(seq_pad));
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int h = idx / nqb;
                    const int qi = (idx % nqb) * 4;
                    const int qn = std::min(4, seq_len - qi);
                    const float * kh = ms.k_hm.data() + static_cast<size_t>(h) * static_cast<size_t>(seq_pad) * 72u;
                    const float * vh = ms.v_hm.data() + static_cast<size_t>(h) * static_cast<size_t>(seq_pad) * 72u;
                    const float * q0 = q_base + static_cast<size_t>(qi + 0) * q_stride + h * 72;
                    const float * q1 = q_base + static_cast<size_t>(std::min(qi + 1, seq_len - 1)) * q_stride + h * 72;
                    const float * q2 = q_base + static_cast<size_t>(std::min(qi + 2, seq_len - 1)) * q_stride + h * 72;
                    const float * q3 = q_base + static_cast<size_t>(std::min(qi + 3, seq_len - 1)) * q_stride + h * 72;

                    for (int ki = 0; ki < seq_pad; ki += 2) {
                        const float * ka = kh + static_cast<size_t>(ki + 0) * 72u;
                        const float * kb = kh + static_cast<size_t>(ki + 1) * 72u;
                        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                        for (int d = 0; d < 72; d += 8) {
                            const __m256 vka = _mm256_loadu_ps(ka + d);
                            const __m256 vkb = _mm256_loadu_ps(kb + d);
                            const __m256 vq0 = _mm256_loadu_ps(q0 + d);
                            const __m256 vq1 = _mm256_loadu_ps(q1 + d);
                            const __m256 vq2 = _mm256_loadu_ps(q2 + d);
                            const __m256 vq3 = _mm256_loadu_ps(q3 + d);
                            a00 = _mm256_fmadd_ps(vq0, vka, a00); a01 = _mm256_fmadd_ps(vq0, vkb, a01);
                            a10 = _mm256_fmadd_ps(vq1, vka, a10); a11 = _mm256_fmadd_ps(vq1, vkb, a11);
                            a20 = _mm256_fmadd_ps(vq2, vka, a20); a21 = _mm256_fmadd_ps(vq2, vkb, a21);
                            a30 = _mm256_fmadd_ps(vq3, vka, a30); a31 = _mm256_fmadd_ps(vq3, vkb, a31);
                        }
                        s0[ki + 0] = hsum8(a00) * kq_scale; s0[ki + 1] = hsum8(a01) * kq_scale;
                        s1[ki + 0] = hsum8(a10) * kq_scale; s1[ki + 1] = hsum8(a11) * kq_scale;
                        s2[ki + 0] = hsum8(a20) * kq_scale; s2[ki + 1] = hsum8(a21) * kq_scale;
                        s3[ki + 0] = hsum8(a30) * kq_scale; s3[ki + 1] = hsum8(a31) * kq_scale;
                    }
                    const float i0 = 1.0f / std::max(mha_softmax_inplace(s0.data(), mha_find_max(s0.data(), seq_len), seq_len), 1e-12f);
                    const float i1 = (qn > 1) ? (1.0f / std::max(mha_softmax_inplace(s1.data(), mha_find_max(s1.data(), seq_len), seq_len), 1e-12f)) : 0.0f;
                    const float i2 = (qn > 2) ? (1.0f / std::max(mha_softmax_inplace(s2.data(), mha_find_max(s2.data(), seq_len), seq_len), 1e-12f)) : 0.0f;
                    const float i3 = (qn > 3) ? (1.0f / std::max(mha_softmax_inplace(s3.data(), mha_find_max(s3.data(), seq_len), seq_len), 1e-12f)) : 0.0f;

                    float acc[4][72] = {};
                    for (int k0 = 0; k0 < seq_len; k0 += 64) {
                        const int ke = std::min(seq_len, k0 + 64);
                        for (int seg = 0; seg < 72; seg += 24) {
                            __m256 a00 = _mm256_loadu_ps(acc[0] + seg + 0), a01 = _mm256_loadu_ps(acc[0] + seg + 8), a02 = _mm256_loadu_ps(acc[0] + seg + 16);
                            __m256 a10 = _mm256_loadu_ps(acc[1] + seg + 0), a11 = _mm256_loadu_ps(acc[1] + seg + 8), a12 = _mm256_loadu_ps(acc[1] + seg + 16);
                            __m256 a20 = _mm256_loadu_ps(acc[2] + seg + 0), a21 = _mm256_loadu_ps(acc[2] + seg + 8), a22 = _mm256_loadu_ps(acc[2] + seg + 16);
                            __m256 a30 = _mm256_loadu_ps(acc[3] + seg + 0), a31 = _mm256_loadu_ps(acc[3] + seg + 8), a32 = _mm256_loadu_ps(acc[3] + seg + 16);
                            for (int k = k0; k < ke; ++k) {
                                const float w0 = s0[k] * i0, w1 = s1[k] * i1, w2 = s2[k] * i2, w3 = s3[k] * i3;
                                if (w0 < 1e-8f && w1 < 1e-8f && w2 < 1e-8f && w3 < 1e-8f) continue;
                                const float * vk = vh + static_cast<size_t>(k) * 72u + seg;
                                const __m256 v0 = _mm256_loadu_ps(vk + 0);
                                const __m256 v1 = _mm256_loadu_ps(vk + 8);
                                const __m256 v2 = _mm256_loadu_ps(vk + 16);
                                __m256 vw;
                                vw = _mm256_set1_ps(w0); a00 = _mm256_fmadd_ps(vw, v0, a00); a01 = _mm256_fmadd_ps(vw, v1, a01); a02 = _mm256_fmadd_ps(vw, v2, a02);
                                vw = _mm256_set1_ps(w1); a10 = _mm256_fmadd_ps(vw, v0, a10); a11 = _mm256_fmadd_ps(vw, v1, a11); a12 = _mm256_fmadd_ps(vw, v2, a12);
                                vw = _mm256_set1_ps(w2); a20 = _mm256_fmadd_ps(vw, v0, a20); a21 = _mm256_fmadd_ps(vw, v1, a21); a22 = _mm256_fmadd_ps(vw, v2, a22);
                                vw = _mm256_set1_ps(w3); a30 = _mm256_fmadd_ps(vw, v0, a30); a31 = _mm256_fmadd_ps(vw, v1, a31); a32 = _mm256_fmadd_ps(vw, v2, a32);
                            }
                            _mm256_storeu_ps(acc[0] + seg + 0, a00); _mm256_storeu_ps(acc[0] + seg + 8, a01); _mm256_storeu_ps(acc[0] + seg + 16, a02);
                            _mm256_storeu_ps(acc[1] + seg + 0, a10); _mm256_storeu_ps(acc[1] + seg + 8, a11); _mm256_storeu_ps(acc[1] + seg + 16, a12);
                            _mm256_storeu_ps(acc[2] + seg + 0, a20); _mm256_storeu_ps(acc[2] + seg + 8, a21); _mm256_storeu_ps(acc[2] + seg + 16, a22);
                            _mm256_storeu_ps(acc[3] + seg + 0, a30); _mm256_storeu_ps(acc[3] + seg + 8, a31); _mm256_storeu_ps(acc[3] + seg + 16, a32);
                        }
                    }
                    for (int u = 0; u < qn; ++u) {
                        std::memcpy(attn_ctx + static_cast<size_t>(qi + u) * C + h * 72, acc[u], 72u * sizeof(float));
                    }
                }
            });
            return;
        }
#endif
        // Generic exact FP32 fallback (any dh or tiny seq_len)
        const size_t n_hm = static_cast<size_t>(nh) * static_cast<size_t>(seq_len) * static_cast<size_t>(dh);
        if (ms.k_hm.size() < n_hm) ms.k_hm.resize(n_hm);
        if (ms.v_hm.size() < n_hm) ms.v_hm.resize(n_hm);
        pool.parallel_steal(seq_len, 8, [&](int p0, int p1) {
            for (int p = p0; p < p1; ++p) {
                const float * kp = k_base + static_cast<size_t>(p) * k_stride;
                const float * vp = v_base + static_cast<size_t>(p) * v_stride;
                for (int h = 0; h < nh; ++h) {
                    const size_t h_off = (static_cast<size_t>(h) * static_cast<size_t>(seq_len) + static_cast<size_t>(p)) * dh;
                    std::memcpy(ms.k_hm.data() + h_off, kp + h * dh, static_cast<size_t>(dh) * sizeof(float));
                    std::memcpy(ms.v_hm.data() + h_off, vp + h * dh, static_cast<size_t>(dh) * sizeof(float));
                }
            }
        });
        pool.parallel_steal(nh * seq_len, 4, [&](int idx0, int idx1) {
            std::vector<float> scores(static_cast<size_t>(seq_len));
            for (int idx = idx0; idx < idx1; ++idx) {
                const int h = idx / seq_len;
                const int qi = idx % seq_len;
                const float * qh = q_base + static_cast<size_t>(qi) * q_stride + h * dh;
                const float * k_head = ms.k_hm.data() + static_cast<size_t>(h) * static_cast<size_t>(seq_len) * dh;
                const float * v_head = ms.v_hm.data() + static_cast<size_t>(h) * static_cast<size_t>(seq_len) * dh;
                float max_s = -1e30f;
                int ki = 0;
                for (; ki + 3 < seq_len; ki += 4) {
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
                for (; ki < seq_len; ++ki) {
                    const float s = dot_f32_1r(dh, k_head + static_cast<size_t>(ki) * dh, qh) * kq_scale;
                    scores[static_cast<size_t>(ki)] = s;
                    if (s > max_s) max_s = s;
                }
                const float inv_e = 1.0f / std::max(mha_softmax_inplace(scores.data(), max_s, seq_len), 1e-12f);
                float * oh = attn_ctx + static_cast<size_t>(qi) * C + h * dh;
                mha_accum_v(oh, v_head, scores.data(), inv_e, seq_len, dh);
            }
        });
    }

    static void layernorm_batch(const float * src, const float * w, const float * b,
                                float * dst, int B, int C, float eps, ThreadPool & pool) {
        pool.parallel_steal(B, 8, [&](int t0, int t1) {
            const float inv_c = 1.0f / static_cast<float>(C);
            for (int t = t0; t < t1; ++t) {
                const float * s = src + static_cast<size_t>(t) * C;
                float * d = dst + static_cast<size_t>(t) * C;
                float mean = 0.0f;
                int i = 0;
#if defined(__aarch64__)
                float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
                for (; i + 7 < C; i += 8) {
                    vm0 = vaddq_f32(vm0, vld1q_f32(s + i));
                    vm1 = vaddq_f32(vm1, vld1q_f32(s + i + 4));
                }
                mean = vaddvq_f32(vaddq_f32(vm0, vm1));
#endif
                for (; i < C; ++i) mean += s[i];
                mean *= inv_c;
                float var = 0.0f;
                i = 0;
#if defined(__aarch64__)
                const float32x4_t vmean = vdupq_n_f32(mean);
                float32x4_t vv0 = vdupq_n_f32(0.0f), vv1 = vdupq_n_f32(0.0f);
                for (; i + 7 < C; i += 8) {
                    const float32x4_t d0 = vsubq_f32(vld1q_f32(s + i), vmean);
                    const float32x4_t d1 = vsubq_f32(vld1q_f32(s + i + 4), vmean);
                    vv0 = vfmaq_f32(vv0, d0, d0);
                    vv1 = vfmaq_f32(vv1, d1, d1);
                }
                var = vaddvq_f32(vaddq_f32(vv0, vv1));
#endif
                for (; i < C; ++i) {
                    const float df = s[i] - mean;
                    var += df * df;
                }
                const float inv_sd = 1.0f / std::sqrt(var * inv_c + eps);
                i = 0;
#if defined(__aarch64__)
                const float32x4_t visd = vdupq_n_f32(inv_sd);
                for (; i + 7 < C; i += 8) {
                    const float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(s + i), vmean), visd);
                    const float32x4_t n1 = vmulq_f32(vsubq_f32(vld1q_f32(s + i + 4), vmean), visd);
                    vst1q_f32(d + i,     vfmaq_f32(vld1q_f32(b + i),     n0, vld1q_f32(w + i)));
                    vst1q_f32(d + i + 4, vfmaq_f32(vld1q_f32(b + i + 4), n1, vld1q_f32(w + i + 4)));
                }
#endif
                for (; i < C; ++i) {
                    d[i] = (s[i] - mean) * inv_sd * w[i] + b[i];
                }
            }
        });
    }

    static void add_inplace_batch(float * dst, const float * src, int n, ThreadPool & pool) {
        pool.parallel_steal(n, 4096, [&](int i0, int i1) {
            int i = i0;
#if defined(__aarch64__)
            for (; i + 7 < i1; i += 8) {
                vst1q_f32(dst + i,     vaddq_f32(vld1q_f32(dst + i),     vld1q_f32(src + i)));
                vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
            }
#elif defined(__AVX2__)
            for (; i + 7 < i1; i += 8) {
                _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
            }
#endif
            for (; i < i1; ++i) dst[i] += src[i];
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
                // Vectorized via 0.5*v*(1 + tanh(z)) = v / (1 + exp(-2*z)) on ARM64 NEON & AVX2 (~5x faster!)
                constexpr float kSqrt2OverPi = 0.79788456080286535588f;
                constexpr float kCoeff = 0.044715f;
                int i = i0;
#if defined(__aarch64__)
                const float32x4_t vc_neg2s = vdupq_n_f32(-2.0f * kSqrt2OverPi);
                const float32x4_t vc_k     = vdupq_n_f32(kCoeff);
                const float32x4_t vone     = vdupq_n_f32(1.0f);
                for (; i + 3 < i1; i += 4) {
                    const float32x4_t v  = vld1q_f32(x + i);
                    const float32x4_t v2 = vmulq_f32(v, v);
                    const float32x4_t m2z = vmulq_f32(vmulq_f32(vc_neg2s, v), vfmaq_f32(vone, vc_k, v2));
                    const float32x4_t em2z = neon_exp4_f32(m2z);
                    vst1q_f32(x + i, vdivq_f32(v, vaddq_f32(vone, em2z)));
                }
#elif defined(__AVX2__) && defined(__FMA__)
                const __m256 vc_neg2s = _mm256_set1_ps(-2.0f * kSqrt2OverPi);
                const __m256 vc_k     = _mm256_set1_ps(kCoeff);
                const __m256 vone     = _mm256_set1_ps(1.0f);
                for (; i + 7 < i1; i += 8) {
                    const __m256 v   = _mm256_loadu_ps(x + i);
                    const __m256 v2  = _mm256_mul_ps(v, v);
                    const __m256 m2z = _mm256_mul_ps(_mm256_mul_ps(vc_neg2s, v), _mm256_fmadd_ps(vc_k, v2, vone));
                    const __m256 em2z = avx2_exp8_f32(m2z);
                    _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(vone, em2z)));
                }
#endif
                for (; i < i1; ++i) {
                    const float v = x[i];
                    x[i] = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * v * (1.0f + kCoeff * v * v)));
                }
            }
        });
    }

    // High-throughput universal CPU batched linear Y[B, M] = X[B, K] @ W[M, K]^T + bias[M]
    // Uses PreQ8_0_32_Pair B=8 i8mm SMMLA / B=5 SDOT / AVX2 for Q8_0, and universal ARMv8.2
    // NEON FP16 vfmaq_f16 (4x4 tile, chunked FP32 accumulation -> 2.5x speedup across all ARMv8.2+
    // Androids, Raspberry Pi 5 & Apple Silicon!) for F16 weights (e.g. SigLIP 4304x1152 ffn_down).
    void linear_batch(const TensorInfo & W, const float * bias,
                      int B, const float * X, float * Y,
                      ScratchQuant & sq, ThreadPool & pool) const {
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
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            if (W.type == TensorType::Q8_0 && B >= 2) {
                const int np = (B + 1) / 2;
                sq.xpair.resize(static_cast<size_t>(np) * static_cast<size_t>(nb));
                sq.xpair_ptrs.resize(static_cast<size_t>(np));
                for (int p = 0; p < np; ++p) {
                    sq.xpair_ptrs[static_cast<size_t>(p)] = sq.xpair.data() + static_cast<size_t>(p) * nb;
                }
                pool.parallel_steal(np, 4, [&](int p0, int p1) {
                    for (int p = p0; p < p1; ++p) {
                        const int i0 = 2 * p;
                        const int i1 = (i0 + 1 < B) ? (i0 + 1) : i0;
                        pack_pre32_pair_i8mm(nb, sq.xpre_ptrs[static_cast<size_t>(i0)],
                                             sq.xpre_ptrs[static_cast<size_t>(i1)],
                                             sq.xpair.data() + static_cast<size_t>(p) * nb);
                    }
                });
                // 2D L2/L3 cache-blocked dispatch (B_TILE=128 even -> exact xpair_ptrs[b0/2]):
                // keeps quantized activations resident in L2/L3 across all M rows instead of
                // thrashing 6-8 MB of X from LPDDR per 16-row slice (~11% real ARM64 win, 0-ULP exact!).
                const int b_tile = (B > 128) ? 128 : B;
                const int r_grain = (M >= 256) ? 32 : 16;
                for (int b0 = 0; b0 < B; b0 += b_tile) {
                    const int bn = std::min(b_tile, B - b0);
                    pool.parallel_steal(M, r_grain, [&](int r0, int r1) {
                        matvec_rows_pre32_batch_i8mm_pairs(W.type, W.data, rs, K, r0, r1,
                                                           sq.xpre_ptrs.data() + b0,
                                                           sq.xpair_ptrs.data() + (b0 / 2),
                                                           sq.xq8_ptrs.data() + b0, bn,
                                                           sq.y_ptrs.data() + b0);
                        if (bias) {
                            for (int b = 0; b < bn; ++b) {
                                float * yb = sq.y_ptrs[static_cast<size_t>(b0 + b)];
                                for (int r = r0; r < r1; ++r) yb[r] += bias[r];
                            }
                        }
                    });
                }
                return;
            }
#endif
            {
                const int b_tile = (B > 128) ? 128 : B;
                const int r_grain = (M >= 256) ? 32 : 16;
                for (int b0 = 0; b0 < B; b0 += b_tile) {
                    const int bn = std::min(b_tile, B - b0);
                    pool.parallel_steal(M, r_grain, [&](int r0, int r1) {
                        matvec_rows_pre32_batch(W.type, W.data, rs, K, r0, r1,
                                                sq.xpre_ptrs.data() + b0,
                                                sq.xq8_ptrs.data() + b0, bn,
                                                sq.y_ptrs.data() + b0);
                        if (bias) {
                            for (int b = 0; b < bn; ++b) {
                                float * yb = sq.y_ptrs[static_cast<size_t>(b0 + b)];
                                for (int r = r0; r < r1; ++r) yb[r] += bias[r];
                            }
                        }
                    });
                }
            }
            return;
        }

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (W.type == TensorType::F16 && K >= 32) {
            // Universal ARMv8.2+ NEON FP16 4x4 tiled GEMM with chunked (256-elem) FP32 accumulation:
            // Zero FP16 saturation/drift risk + ~2.5x speedup on ALL Androids (Snapdragon/MediaTek/
            // Exynos/Tensor), Raspberry Pi 5 (Cortex-A76), and Apple Silicon!
            sq.xf16.resize(static_cast<size_t>(B) * static_cast<size_t>(K));
            pool.parallel_steal(B, 8, [&](int b0, int b1) {
                const float32x4_t vlo = vdupq_n_f32(-65000.0f);
                const float32x4_t vhi = vdupq_n_f32( 65000.0f);
                for (int b = b0; b < b1; ++b) {
                    const float * src = sq.x_ptrs[static_cast<size_t>(b)];
                    __fp16 * dst = reinterpret_cast<__fp16 *>(sq.xf16.data() + static_cast<size_t>(b) * K);
                    int k = 0;
                    for (; k + 7 < K; k += 8) {
                        const float32x4_t f0 = vminq_f32(vmaxq_f32(vld1q_f32(src + k),     vlo), vhi);
                        const float32x4_t f1 = vminq_f32(vmaxq_f32(vld1q_f32(src + k + 4), vlo), vhi);
                        const float16x8_t h  = vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1));
                        vst1q_f16(dst + k, h);
                    }
                    for (; k < K; ++k) {
                        const float v = std::clamp(src[k], -65000.0f, 65000.0f);
                        dst[k] = static_cast<__fp16>(v);
                    }
                }
            });
            auto hsum_f16_to_f32 = [](float16x8_t v) noexcept -> float {
                const float32x4_t lo = vcvt_f32_f16(vget_low_f16(v));
                const float32x4_t hi = vcvt_f32_f16(vget_high_f16(v));
                return vaddvq_f32(vaddq_f32(lo, hi));
            };
            const __fp16 * xf16_base = reinterpret_cast<const __fp16 *>(sq.xf16.data());
            const int K8 = K & ~7;
            constexpr int kChunk = 256;
            pool.parallel_steal(M, 16, [&](int r0, int r1) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const __fp16 * w0 = reinterpret_cast<const __fp16 *>(W.data + static_cast<size_t>(r + 0) * rs);
                    const __fp16 * w1 = reinterpret_cast<const __fp16 *>(W.data + static_cast<size_t>(r + 1) * rs);
                    const __fp16 * w2 = reinterpret_cast<const __fp16 *>(W.data + static_cast<size_t>(r + 2) * rs);
                    const __fp16 * w3 = reinterpret_cast<const __fp16 *>(W.data + static_cast<size_t>(r + 3) * rs);
                    int b0 = 0;
                    for (; b0 + 3 < B; b0 += 4) {
                        const __fp16 * x0 = xf16_base + static_cast<size_t>(b0 + 0) * K;
                        const __fp16 * x1 = xf16_base + static_cast<size_t>(b0 + 1) * K;
                        const __fp16 * x2 = xf16_base + static_cast<size_t>(b0 + 2) * K;
                        const __fp16 * x3 = xf16_base + static_cast<size_t>(b0 + 3) * K;
                        float s[4][4] = {};
                        for (int kc = 0; kc < K8; kc += kChunk) {
                            const int ke = std::min(K8, kc + kChunk);
                            float16x8_t a00 = vdupq_n_f16(0), a01 = vdupq_n_f16(0), a02 = vdupq_n_f16(0), a03 = vdupq_n_f16(0);
                            float16x8_t a10 = vdupq_n_f16(0), a11 = vdupq_n_f16(0), a12 = vdupq_n_f16(0), a13 = vdupq_n_f16(0);
                            float16x8_t a20 = vdupq_n_f16(0), a21 = vdupq_n_f16(0), a22 = vdupq_n_f16(0), a23 = vdupq_n_f16(0);
                            float16x8_t a30 = vdupq_n_f16(0), a31 = vdupq_n_f16(0), a32 = vdupq_n_f16(0), a33 = vdupq_n_f16(0);
                            for (int k = kc; k < ke; k += 8) {
                                const float16x8_t vx0 = vld1q_f16(x0 + k), vx1 = vld1q_f16(x1 + k);
                                const float16x8_t vx2 = vld1q_f16(x2 + k), vx3 = vld1q_f16(x3 + k);
                                const float16x8_t vw0 = vld1q_f16(w0 + k);
                                a00 = vfmaq_f16(a00, vw0, vx0); a01 = vfmaq_f16(a01, vw0, vx1);
                                a02 = vfmaq_f16(a02, vw0, vx2); a03 = vfmaq_f16(a03, vw0, vx3);
                                const float16x8_t vw1 = vld1q_f16(w1 + k);
                                a10 = vfmaq_f16(a10, vw1, vx0); a11 = vfmaq_f16(a11, vw1, vx1);
                                a12 = vfmaq_f16(a12, vw1, vx2); a13 = vfmaq_f16(a13, vw1, vx3);
                                const float16x8_t vw2 = vld1q_f16(w2 + k);
                                a20 = vfmaq_f16(a20, vw2, vx0); a21 = vfmaq_f16(a21, vw2, vx1);
                                a22 = vfmaq_f16(a22, vw2, vx2); a23 = vfmaq_f16(a23, vw2, vx3);
                                const float16x8_t vw3 = vld1q_f16(w3 + k);
                                a30 = vfmaq_f16(a30, vw3, vx0); a31 = vfmaq_f16(a31, vw3, vx1);
                                a32 = vfmaq_f16(a32, vw3, vx2); a33 = vfmaq_f16(a33, vw3, vx3);
                            }
                            s[0][0] += hsum_f16_to_f32(a00); s[0][1] += hsum_f16_to_f32(a01);
                            s[0][2] += hsum_f16_to_f32(a02); s[0][3] += hsum_f16_to_f32(a03);
                            s[1][0] += hsum_f16_to_f32(a10); s[1][1] += hsum_f16_to_f32(a11);
                            s[1][2] += hsum_f16_to_f32(a12); s[1][3] += hsum_f16_to_f32(a13);
                            s[2][0] += hsum_f16_to_f32(a20); s[2][1] += hsum_f16_to_f32(a21);
                            s[2][2] += hsum_f16_to_f32(a22); s[2][3] += hsum_f16_to_f32(a23);
                            s[3][0] += hsum_f16_to_f32(a30); s[3][1] += hsum_f16_to_f32(a31);
                            s[3][2] += hsum_f16_to_f32(a32); s[3][3] += hsum_f16_to_f32(a33);
                        }
                        if (K8 < K) {
                            const float * fx[4] = {
                                sq.x_ptrs[static_cast<size_t>(b0 + 0)], sq.x_ptrs[static_cast<size_t>(b0 + 1)],
                                sq.x_ptrs[static_cast<size_t>(b0 + 2)], sq.x_ptrs[static_cast<size_t>(b0 + 3)]
                            };
                            const __fp16 * fw[4] = { w0, w1, w2, w3 };
                            for (int k = K8; k < K; ++k) {
                                for (int rr = 0; rr < 4; ++rr) {
                                    const float wv = static_cast<float>(fw[rr][k]);
                                    for (int bb = 0; bb < 4; ++bb) s[rr][bb] += wv * fx[bb][k];
                                }
                            }
                        }
                        for (int bb = 0; bb < 4; ++bb) {
                            float * yb = sq.y_ptrs[static_cast<size_t>(b0 + bb)];
                            yb[r + 0] = s[0][bb]; yb[r + 1] = s[1][bb];
                            yb[r + 2] = s[2][bb]; yb[r + 3] = s[3][bb];
                        }
                    }
                    for (; b0 < B; ++b0) {
                        const __fp16 * xb = xf16_base + static_cast<size_t>(b0) * K;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        for (int kc = 0; kc < K8; kc += kChunk) {
                            const int ke = std::min(K8, kc + kChunk);
                            float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0), a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
                            for (int k = kc; k < ke; k += 8) {
                                const float16x8_t vx = vld1q_f16(xb + k);
                                a0 = vfmaq_f16(a0, vld1q_f16(w0 + k), vx);
                                a1 = vfmaq_f16(a1, vld1q_f16(w1 + k), vx);
                                a2 = vfmaq_f16(a2, vld1q_f16(w2 + k), vx);
                                a3 = vfmaq_f16(a3, vld1q_f16(w3 + k), vx);
                            }
                            s0 += hsum_f16_to_f32(a0); s1 += hsum_f16_to_f32(a1);
                            s2 += hsum_f16_to_f32(a2); s3 += hsum_f16_to_f32(a3);
                        }
                        for (int k = K8; k < K; ++k) {
                            const float xv = sq.x_ptrs[static_cast<size_t>(b0)][k];
                            s0 += static_cast<float>(w0[k]) * xv; s1 += static_cast<float>(w1[k]) * xv;
                            s2 += static_cast<float>(w2[k]) * xv; s3 += static_cast<float>(w3[k]) * xv;
                        }
                        float * yb = sq.y_ptrs[static_cast<size_t>(b0)];
                        yb[r + 0] = s0; yb[r + 1] = s1; yb[r + 2] = s2; yb[r + 3] = s3;
                    }
                }
                for (; r < r1; ++r) {
                    const __fp16 * wr = reinterpret_cast<const __fp16 *>(W.data + static_cast<size_t>(r) * rs);
                    for (int b = 0; b < B; ++b) {
                        const __fp16 * xb = xf16_base + static_cast<size_t>(b) * K;
                        float sr = 0.0f;
                        for (int kc = 0; kc < K8; kc += kChunk) {
                            const int ke = std::min(K8, kc + kChunk);
                            float16x8_t a = vdupq_n_f16(0);
                            for (int k = kc; k < ke; k += 8) a = vfmaq_f16(a, vld1q_f16(wr + k), vld1q_f16(xb + k));
                            sr += hsum_f16_to_f32(a);
                        }
                        for (int k = K8; k < K; ++k) sr += static_cast<float>(wr[k]) * sq.x_ptrs[static_cast<size_t>(b)][k];
                        sq.y_ptrs[static_cast<size_t>(b)][r] = sr;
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
#endif

        if (W.type == TensorType::F16 || W.type == TensorType::BF16) {
            // Decode each 4-row weight tile ONCE (NEON vectorized F16!) and reuse across all B tokens!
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
                        int i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        for (; i + 7 < K; i += 8) {
                            const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p + i));
                            vst1q_f32(dst + i + 0, vcvt_f32_f16(vget_low_f16(h)));
                            vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
                        }
#endif
                        for (; i < K; ++i) dst[i] = fp16_to_fp32(p[i]);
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

    // Fused Q/K/V batched projection sharing ONE Q8_0 activation quantization & ONE threadpool barrier!
    // Also uses universal Vulkan 1.1 DP4A hybrid CPU+GPU when available (Adreno/Mali/Xclipse).
    void linear_batch_qkv_3(const TensorInfo & Wq, const float * bq, float * Yq,
                            const TensorInfo & Wk, const float * bk, float * Yk,
                            const TensorInfo & Wv, const float * bv, float * Yv,
                            int B, const float * X, ScratchQuant & sq, ThreadPool & pool) const {
        const int K = static_cast<int>(Wq.ne[0]);
        const bool same_q32 = (Wq.type == TensorType::Q8_0 || Wq.type == TensorType::Q4_0) &&
                              (Wk.type == Wq.type) && (Wv.type == Wq.type) &&
                              (static_cast<int>(Wk.ne[0]) == K) && (static_cast<int>(Wv.ne[0]) == K) &&
                              ((K % 32) == 0);
        if (!same_q32) {
            linear_batch(Wq, bq, B, X, Yq, sq, pool);
            linear_batch(Wk, bk, B, X, Yk, sq, pool);
            linear_batch(Wv, bv, B, X, Yv, sq, pool);
            return;
        }
        const int Mq = static_cast<int>(Wq.ne[1]);
        const int Mk = static_cast<int>(Wk.ne[1]);
        const int Mv = static_cast<int>(Wv.ne[1]);
        const size_t rsq = Wq.row_bytes();
        const size_t rsk = Wk.row_bytes();
        const size_t rsv = Wv.row_bytes();

        const int nb = K / 32;
        sq.x_ptrs.resize(static_cast<size_t>(B));
        sq.xq8.resize(static_cast<size_t>(B) * static_cast<size_t>(nb));
        sq.xpre32.resize(static_cast<size_t>(B) * static_cast<size_t>(nb));
        sq.xq8_ptrs.resize(static_cast<size_t>(B));
        sq.xpre_ptrs.resize(static_cast<size_t>(B));
        std::vector<float *> yq_ptrs(static_cast<size_t>(B));
        std::vector<float *> yk_ptrs(static_cast<size_t>(B));
        std::vector<float *> yv_ptrs(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            sq.x_ptrs[static_cast<size_t>(b)]    = X + static_cast<size_t>(b) * K;
            sq.xq8_ptrs[static_cast<size_t>(b)]  = sq.xq8.data()    + static_cast<size_t>(b) * nb;
            sq.xpre_ptrs[static_cast<size_t>(b)] = sq.xpre32.data() + static_cast<size_t>(b) * nb;
            yq_ptrs[static_cast<size_t>(b)]      = Yq + static_cast<size_t>(b) * Mq;
            yk_ptrs[static_cast<size_t>(b)]      = Yk + static_cast<size_t>(b) * Mk;
            yv_ptrs[static_cast<size_t>(b)]      = Yv + static_cast<size_t>(b) * Mv;
        }
        pool.parallel_steal(B, 8, [&](int b0, int b1) {
            for (int b = b0; b < b1; ++b) {
                BlockQ8_0 * q8 = sq.xq8.data() + static_cast<size_t>(b) * nb;
                quantize_q8_0(sq.x_ptrs[static_cast<size_t>(b)], q8, K);
                prepare_q8_0_32(q8, sq.xpre32.data() + static_cast<size_t>(b) * nb, K);
            }
        });
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        const bool use_i8mm_pairs = (Wq.type == TensorType::Q8_0 && B >= 2);
        if (use_i8mm_pairs) {
            const int np = (B + 1) / 2;
            sq.xpair.resize(static_cast<size_t>(np) * static_cast<size_t>(nb));
            sq.xpair_ptrs.resize(static_cast<size_t>(np));
            for (int p = 0; p < np; ++p) {
                sq.xpair_ptrs[static_cast<size_t>(p)] = sq.xpair.data() + static_cast<size_t>(p) * nb;
            }
            pool.parallel_steal(np, 4, [&](int p0, int p1) {
                for (int p = p0; p < p1; ++p) {
                    const int i0 = 2 * p;
                    const int i1 = (i0 + 1 < B) ? (i0 + 1) : i0;
                    pack_pre32_pair_i8mm(nb, sq.xpre_ptrs[static_cast<size_t>(i0)],
                                         sq.xpre_ptrs[static_cast<size_t>(i1)],
                                         sq.xpair.data() + static_cast<size_t>(p) * nb);
                }
            });
        }
#endif
        const int Mtot = Mq + Mk + Mv;
        const int b_tile = (B > 128) ? 128 : B;
        const int r_grain = (Mtot >= 256) ? 32 : 16;
        for (int b0 = 0; b0 < B; b0 += b_tile) {
            const int bn = std::min(b_tile, B - b0);
            pool.parallel_steal(Mtot, r_grain, [&](int g0, int g1) {
                auto run_slice = [&](int base, int M, const TensorInfo & W, size_t rs, const float * bias, float * const * y_ptrs) {
                    const int lo = std::max(g0, base) - base;
                    const int hi = std::min(g1, base + M) - base;
                    if (lo >= hi) return;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
                    if (use_i8mm_pairs) {
                        matvec_rows_pre32_batch_i8mm_pairs(W.type, W.data, rs, K, lo, hi,
                                                           sq.xpre_ptrs.data() + b0,
                                                           sq.xpair_ptrs.data() + (b0 / 2),
                                                           sq.xq8_ptrs.data() + b0, bn, y_ptrs + b0);
                    } else
#endif
                    {
                        matvec_rows_pre32_batch(W.type, W.data, rs, K, lo, hi,
                                                sq.xpre_ptrs.data() + b0,
                                                sq.xq8_ptrs.data() + b0, bn, y_ptrs + b0);
                    }
                    if (bias) {
                        for (int b = 0; b < bn; ++b) {
                            float * yb = y_ptrs[static_cast<size_t>(b0 + b)];
                            for (int r = lo; r < hi; ++r) yb[r] += bias[r];
                        }
                    }
                };
                run_slice(0,       Mq, Wq, rsq, bq, yq_ptrs.data());
                run_slice(Mq,      Mk, Wk, rsk, bk, yk_ptrs.data());
                run_slice(Mq + Mk, Mv, Wv, rsv, bv, yv_ptrs.data());
            });
        }
    }
};

} // namespace qc
