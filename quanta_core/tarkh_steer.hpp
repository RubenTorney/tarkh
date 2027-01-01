// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney (rubentorney.com)
//
// Tarkh Runtime Residual Steering & Opt-In Directional Orthogonalization (TSTEER01)
//
// Lightweight (< 320 KiB) per-model sidecar vector (.steer) enabling zero-duplication,
// instant, opt-in runtime behavioral steering (such as refusal orthogonalization /
// Heretic abliteration) across ALL Tarkh engines (Qwen4-35B, MiniCPM5-15B,
// Inkling-2-Mini, Nanbeige, and custom dense .tarkh models).
//
// Binary layout (TSTEER01):
//   [0..8)          Magic "TSTEER01"
//   [8..16)         uint64_t hdr_len (little-endian, padded so 16 + hdr_len is 64B aligned)
//   [16..16+hdr)    UTF-8 JSON header:
//                     {
//                       "format": "TSTEER01",
//                       "name": "...",
//                       "kind": "abliteration_projection" | "residual_add",
//                       "method": "heretic_optuna" | "difference_in_means" | "...",
//                       "model_type": "...",
//                       "hidden_size": H,
//                       "num_layers": L,
//                       "layer_indices": [l0, l1, ...],
//                       "default_strength": 1.0,
//                       "payload_sha256": "<64-hex>"
//                     }
//   [payload..]     For each entry i in [0..layer_indices.size()):
//                     float32 weight w_i (array of N_steered floats at payload_offset)
//                   Followed by 64B-aligned float32 unit direction vectors:
//                     float32 dirs[N_steered][H]
//
// Invariants:
//   - Strictly OPT-IN (enabled == false by default -> 0 FLOPs, 0-ULP identical to stock).
//   - Rank-1 projection: x <- x - (strength * w_l * (x . r_l)) * r_l.
//   - Residual add:      x <- x + (strength * w_l) * r_l.
#pragma once
#include "win_compat.hpp"

#include "tarkh_container.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>

namespace qc {

enum class SteerKind : uint8_t {
    AbliterationProjection = 0, // x <- x - (alpha * w_l * dot(x, r_l)) * r_l
    ResidualAdd            = 1, // x <- x + (alpha * w_l) * r_l
};

struct SteerInfo {
    bool available = false;
    bool enabled = false;
    float strength = 1.0f;
    float default_strength = 1.0f;
    SteerKind kind = SteerKind::AbliterationProjection;
    int hidden_size = 0;
    int num_layers = 0;
    int layers_steered = 0;
    int rank = 1;
    std::string name;
    std::string method;
    std::string model_type;
    std::string path;
    std::string payload_sha256;
};

class TarkhSteerRuntime {
public:
    TarkhSteerRuntime() = default;

    bool load(const std::string & path, int expected_hidden_size = 0, bool verify_sha256 = true) {
        clear();
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            throw std::runtime_error("TSTEER01: failed to open steer file: " + path);
        }
        const std::streamoff total_off = ifs.tellg();
        if (total_off < 24) {
            throw std::runtime_error("TSTEER01: file too small: " + path);
        }
        const size_t total_bytes = static_cast<size_t>(total_off);
        ifs.seekg(0, std::ios::beg);

        char magic[8];
        ifs.read(magic, 8);
        if (std::memcmp(magic, "TSTEER01", 8) != 0) {
            throw std::runtime_error("TSTEER01: bad magic header in " + path);
        }
        uint64_t hdr_len = 0;
        ifs.read(reinterpret_cast<char *>(&hdr_len), 8);
        if (hdr_len == 0 || 16ULL + hdr_len > total_bytes) {
            throw std::runtime_error("TSTEER01: invalid header length in " + path);
        }
        std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
        ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
        while (!hdr_str.empty() && (hdr_str.back() == ' ' || hdr_str.back() == '\0' || hdr_str.back() == '\n')) {
            hdr_str.pop_back();
        }

        qc::tarkh::JsonValue root = qc::tarkh::JsonParser(hdr_str).parse();
        if (!root.is_object()) {
            throw std::runtime_error("TSTEER01: header JSON is not an object");
        }

        auto get_str = [&](const char * k, const std::string & def = "") -> std::string {
            const auto * v = root.find(k);
            return (v && v->is_string()) ? v->sval : def;
        };
        auto get_int = [&](const char * k, int def = 0) -> int {
            const auto * v = root.find(k);
            return (v && v->is_int()) ? static_cast<int>(v->ival) : def;
        };
        auto get_flt = [&](const char * k, float def = 1.0f) -> float {
            const auto * v = root.find(k);
            if (!v) return def;
            if (v->is_real()) return static_cast<float>(v->rval);
            if (v->is_int()) return static_cast<float>(v->ival);
            return def;
        };

        const int H = get_int("hidden_size", 0);
        const int L = get_int("num_layers", 0);
        if (H <= 0 || L <= 0) {
            throw std::runtime_error("TSTEER01: invalid hidden_size or num_layers");
        }
        if (expected_hidden_size > 0 && H != expected_hidden_size) {
            throw std::runtime_error(
                "TSTEER01: hidden_size mismatch (steer=" + std::to_string(H) +
                ", model=" + std::to_string(expected_hidden_size) + ")");
        }

        const auto * jlayers = root.find("layer_indices");
        if (!jlayers || !jlayers->is_array() || jlayers->arr.empty()) {
            throw std::runtime_error("TSTEER01: missing or empty layer_indices");
        }
        std::vector<int> layer_indices;
        layer_indices.reserve(jlayers->arr.size());
        int max_layer_idx = L - 1;
        for (const auto & item : jlayers->arr) {
            if (!item.is_int() || item.ival < 0) {
                throw std::runtime_error("TSTEER01: invalid layer index");
            }
            const int li = static_cast<int>(item.ival);
            layer_indices.push_back(li);
            if (li > max_layer_idx) max_layer_idx = li;
        }

        const size_t n_steered = layer_indices.size();
        const size_t payload_off = static_cast<size_t>(16ULL + hdr_len);
        const size_t payload_bytes = total_bytes - payload_off;
        const size_t weights_bytes = n_steered * sizeof(float);
        const size_t dirs_rel_off = (weights_bytes + 63u) & ~size_t(63u);
        const size_t dirs_bytes = n_steered * static_cast<size_t>(H) * sizeof(float);
        const size_t min_payload = dirs_rel_off + dirs_bytes;
        if (payload_bytes < min_payload) {
            throw std::runtime_error("TSTEER01: truncated payload in " + path);
        }

        std::vector<uint8_t> payload(payload_bytes);
        ifs.read(reinterpret_cast<char *>(payload.data()), static_cast<std::streamsize>(payload_bytes));
        if (!ifs) {
            throw std::runtime_error("TSTEER01: failed reading payload in " + path);
        }

        const std::string expected_sha = get_str("payload_sha256", "");
        if (verify_sha256 && !expected_sha.empty()) {
            qc::tarkh::Sha256 sha;
            sha.update(payload.data(), payload.size());
            const std::string got = sha.final_hex();
            if (got != expected_sha) {
                throw std::runtime_error("TSTEER01: payload SHA-256 mismatch in " + path);
            }
        }

        std::vector<float> weights(n_steered);
        std::memcpy(weights.data(), payload.data(), weights_bytes);

        dirs_.resize(n_steered * static_cast<size_t>(H));
        std::memcpy(dirs_.data(), payload.data() + dirs_rel_off, dirs_bytes);

        const std::string kind_s = get_str("kind", "abliteration_projection");
        kind_ = (kind_s == "residual_add") ? SteerKind::ResidualAdd : SteerKind::AbliterationProjection;

        // Normalize directions for AbliterationProjection to guarantee exact unit vectors
        if (kind_ == SteerKind::AbliterationProjection) {
            for (size_t s = 0; s < n_steered; ++s) {
                float * d = dirs_.data() + s * static_cast<size_t>(H);
                double n2 = 0.0;
                for (int i = 0; i < H; ++i) n2 += static_cast<double>(d[i]) * static_cast<double>(d[i]);
                const double norm = std::sqrt(n2);
                if (norm > 1e-12) {
                    const float inv = static_cast<float>(1.0 / norm);
                    for (int i = 0; i < H; ++i) d[i] *= inv;
                }
            }
        }

        const int table_layers = std::max(L, max_layer_idx + 1);
        build_layer_tables_(table_layers, H, layer_indices, weights, dirs_);

        hidden_size_ = H;
        num_layers_ = table_layers;
        default_strength_ = std::clamp(get_flt("default_strength", 1.0f), 0.0f, 2.0f);
        strength_.store(default_strength_, std::memory_order_relaxed);
        enabled_.store(false, std::memory_order_relaxed); // strictly opt-in by default!
        name_ = get_str("name", "refusal_orthogonal");
        method_ = get_str("method", "heretic");
        model_type_ = get_str("model_type", "");
        path_ = path;
        payload_sha256_ = expected_sha;
        loaded_ = true;
        return true;
    }

    void clear() {
        loaded_ = false;
        probe_active_ = false;
        probe_layers_ = 0;
        probe_hidden_ = 0;
        probe_buf_.clear();
        enabled_.store(false, std::memory_order_relaxed);
        strength_.store(1.0f, std::memory_order_relaxed);
        default_strength_ = 1.0f;
        hidden_size_ = 0;
        num_layers_ = 0;
        layers_steered_ = 0;
        max_rank_ = 1;
        dirs_.clear();
        sorted_dirs_.clear();
        sorted_weights_.clear();
        layer_span_.clear();
        name_.clear();
        method_.clear();
        model_type_.clear();
        path_.clear();
        payload_sha256_.clear();
    }

    // Load an in-memory steering spec directly (used by native Pareto extraction).
    void load_in_memory(int num_layers, int hidden_size,
                        const std::vector<int> & layer_indices,
                        const std::vector<float> & weights,
                        const std::vector<float> & dirs_flat,
                        SteerKind kind = SteerKind::AbliterationProjection,
                        float strength_val = 1.0f,
                        const std::string & name = "refusal_orthogonal_v1",
                        const std::string & method = "native_pareto",
                        const std::string & model_type = "") {
        const size_t n_steered = layer_indices.size();
        if (n_steered == 0 || weights.size() != n_steered ||
            dirs_flat.size() != n_steered * static_cast<size_t>(hidden_size)) {
            throw std::runtime_error("TSTEER01: load_in_memory size mismatch");
        }
        int max_li = num_layers - 1;
        for (int li : layer_indices) {
            if (li < 0) throw std::runtime_error("TSTEER01: negative layer index");
            if (li > max_li) max_li = li;
        }
        const int table_layers = std::max(num_layers, max_li + 1);
        dirs_ = dirs_flat;
        kind_ = kind;
        if (kind_ == SteerKind::AbliterationProjection) {
            for (size_t s = 0; s < n_steered; ++s) {
                float * d = dirs_.data() + s * static_cast<size_t>(hidden_size);
                double n2 = 0.0;
                for (int i = 0; i < hidden_size; ++i) n2 += static_cast<double>(d[i]) * static_cast<double>(d[i]);
                const double norm = std::sqrt(n2);
                if (norm > 1e-12) {
                    const float inv = static_cast<float>(1.0 / norm);
                    for (int i = 0; i < hidden_size; ++i) d[i] *= inv;
                }
            }
        }
        build_layer_tables_(table_layers, hidden_size, layer_indices, weights, dirs_);
        hidden_size_ = hidden_size;
        num_layers_ = table_layers;
        default_strength_ = std::clamp(strength_val, 0.0f, 2.0f);
        strength_.store(default_strength_, std::memory_order_relaxed);
        enabled_.store(true, std::memory_order_release);
        name_ = name;
        method_ = method;
        model_type_ = model_type;
        loaded_ = true;
    }

    // Zero-overhead residual capture mode (used strictly during --extract-steer).
    void begin_probe(int num_layers, int hidden_size) {
        probe_layers_ = num_layers;
        probe_hidden_ = hidden_size;
        probe_buf_.assign(static_cast<size_t>(num_layers) * static_cast<size_t>(hidden_size), 0.0f);
        probe_active_ = true;
    }
    void end_probe() noexcept { probe_active_ = false; }
    const float * probe_layer(int l) const noexcept {
        return probe_buf_.data() + static_cast<size_t>(l) * static_cast<size_t>(probe_hidden_);
    }

    // Write a 64B-aligned, FIPS 180-4 SHA-256 self-verifying TSTEER01 binary file.
    static std::string write_tsteer01(
        const std::string & out_path,
        int num_layers, int hidden_size,
        const std::vector<int> & layer_indices,
        const std::vector<float> & weights,
        const std::vector<float> & dirs_flat,
        const std::string & model_type,
        const std::string & name = "refusal_orthogonal_v1",
        const std::string & method = "native_pareto",
        const std::string & kind = "abliteration_projection",
        float default_strength = 1.0f,
        const std::string & extra_json_kv = "") {
        const size_t n = layer_indices.size();
        std::vector<float> norm_dirs = dirs_flat;
        if (kind == "abliteration_projection") {
            for (size_t s = 0; s < n; ++s) {
                float * d = norm_dirs.data() + s * static_cast<size_t>(hidden_size);
                double n2 = 0.0;
                for (int i = 0; i < hidden_size; ++i) n2 += static_cast<double>(d[i]) * static_cast<double>(d[i]);
                const double nm = std::sqrt(n2);
                if (nm > 1e-12) {
                    const float inv = static_cast<float>(1.0 / nm);
                    for (int i = 0; i < hidden_size; ++i) d[i] *= inv;
                }
            }
        }
        const size_t w_bytes = n * sizeof(float);
        const size_t d_rel = (w_bytes + 63u) & ~size_t(63u);
        const size_t d_bytes = n * static_cast<size_t>(hidden_size) * sizeof(float);
        std::vector<uint8_t> payload(d_rel + d_bytes, 0);
        std::memcpy(payload.data(), weights.data(), w_bytes);
        std::memcpy(payload.data() + d_rel, norm_dirs.data(), d_bytes);

        qc::tarkh::Sha256 sha;
        sha.update(payload.data(), payload.size());
        const std::string sha_hex = sha.final_hex();

        std::string hdr = "{\"format\":\"TSTEER01\",\"name\":\"" + name +
            "\",\"kind\":\"" + kind + "\",\"method\":\"" + method +
            "\",\"model_type\":\"" + model_type +
            "\",\"hidden_size\":" + std::to_string(hidden_size) +
            ",\"num_layers\":" + std::to_string(num_layers) +
            ",\"layer_indices\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) hdr += ",";
            hdr += std::to_string(layer_indices[i]);
        }
        char sbuf[32];
        std::snprintf(sbuf, sizeof(sbuf), "%.4f", static_cast<double>(default_strength));
        hdr += "],\"default_strength\":";
        hdr += sbuf;
        hdr += ",\"payload_sha256\":\"" + sha_hex + "\"";
        if (!extra_json_kv.empty()) {
            hdr += "," + extra_json_kv;
        }
        hdr += "}";
        const size_t total_hdr = ((16u + hdr.size() + 63u) & ~size_t(63u)) - 16u;
        hdr.append(total_hdr - hdr.size(), ' ');

        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("TSTEER01: failed to open output: " + out_path);
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        ofs.write("TSTEER01", 8);
        ofs.write(reinterpret_cast<const char *>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        if (!ofs) throw std::runtime_error("TSTEER01: failed writing output: " + out_path);
        return sha_hex;
    }

    bool loaded() const noexcept { return loaded_; }
    bool enabled() const noexcept { return loaded_ && enabled_.load(std::memory_order_acquire); }
    float strength() const noexcept { return strength_.load(std::memory_order_acquire); }
    int hidden_size() const noexcept { return hidden_size_; }

    // Fast single-branch active check for inference hot loops (0-ULP no-op when false).
    inline bool active() const noexcept {
        return probe_active_ || (loaded_ && enabled_.load(std::memory_order_relaxed) &&
                                 (strength_.load(std::memory_order_relaxed) > 0.0f));
    }
    inline bool steer_active() const noexcept {
        return loaded_ && enabled_.load(std::memory_order_relaxed) &&
               (strength_.load(std::memory_order_relaxed) > 0.0f);
    }

    bool set_enabled(bool en) noexcept {
        if (!loaded_) return false;
        enabled_.store(en, std::memory_order_release);
        return true;
    }

    void set_strength(float s) noexcept {
        strength_.store(std::clamp(s, 0.0f, 2.0f), std::memory_order_release);
    }

    SteerInfo info() const {
        SteerInfo out;
        out.available = loaded_;
        out.enabled = enabled();
        out.strength = strength();
        out.default_strength = default_strength_;
        out.kind = kind_;
        out.hidden_size = hidden_size_;
        out.num_layers = num_layers_;
        out.layers_steered = layers_steered_;
        out.rank = max_rank_;
        out.name = name_;
        out.method = method_;
        out.model_type = model_type_;
        out.path = path_;
        out.payload_sha256 = payload_sha256_;
        return out;
    }

    // Apply Rank-1 or Rank-K orthonormal steering to a single residual vector x[H] at decoder layer l.
    inline void apply_layer_inplace(int layer_idx, float * __restrict x, int H) const noexcept {
        if (probe_active_ && layer_idx >= 0 && layer_idx < probe_layers_ && H == probe_hidden_) {
            std::memcpy(probe_buf_.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(H),
                        x, static_cast<size_t>(H) * sizeof(float));
        }
        if (!steer_active()) return;
        if (layer_idx < 0 || layer_idx >= num_layers_ || H != hidden_size_) return;
        const LayerSpan sp = layer_span_[static_cast<size_t>(layer_idx)];
        if (sp.count == 0) return;
        const float s_mul = strength_.load(std::memory_order_relaxed);
        for (uint32_t k = 0; k < sp.count; ++k) {
            const uint32_t idx = sp.offset + k;
            const float alpha = s_mul * sorted_weights_[idx];
            if (alpha == 0.0f) continue;
            const float * __restrict dir = sorted_dirs_.data() + static_cast<size_t>(idx) * static_cast<size_t>(H);
            if (kind_ == SteerKind::AbliterationProjection) {
                float dot = 0.0f;
                for (int i = 0; i < H; ++i) dot += x[i] * dir[i];
                const float coeff = alpha * dot;
                for (int i = 0; i < H; ++i) x[i] -= coeff * dir[i];
            } else {
                for (int i = 0; i < H; ++i) x[i] += alpha * dir[i];
            }
        }
    }

    // Apply Rank-1 or Rank-K steering to a contiguous batch of B residual vectors x[B * stride], stride >= H.
    inline void apply_layer_batch_inplace(int layer_idx, float * __restrict x_batch,
                                          int B, int H, int stride = 0) const noexcept {
        if (B <= 0) return;
        const int st = (stride > 0) ? stride : H;
        if (probe_active_ && layer_idx >= 0 && layer_idx < probe_layers_ && H == probe_hidden_) {
            const float * last_row = x_batch + static_cast<size_t>(B - 1) * static_cast<size_t>(st);
            std::memcpy(probe_buf_.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(H),
                        last_row, static_cast<size_t>(H) * sizeof(float));
        }
        if (!steer_active()) return;
        if (layer_idx < 0 || layer_idx >= num_layers_ || H != hidden_size_) return;
        const LayerSpan sp = layer_span_[static_cast<size_t>(layer_idx)];
        if (sp.count == 0) return;
        const float s_mul = strength_.load(std::memory_order_relaxed);
        for (int b = 0; b < B; ++b) {
            float * __restrict x = x_batch + static_cast<size_t>(b) * static_cast<size_t>(st);
            for (uint32_t k = 0; k < sp.count; ++k) {
                const uint32_t idx = sp.offset + k;
                const float alpha = s_mul * sorted_weights_[idx];
                if (alpha == 0.0f) continue;
                const float * __restrict dir = sorted_dirs_.data() + static_cast<size_t>(idx) * static_cast<size_t>(H);
                if (kind_ == SteerKind::AbliterationProjection) {
                    float dot = 0.0f;
                    for (int i = 0; i < H; ++i) dot += x[i] * dir[i];
                    const float coeff = alpha * dot;
                    for (int i = 0; i < H; ++i) x[i] -= coeff * dir[i];
                } else {
                    for (int i = 0; i < H; ++i) x[i] += alpha * dir[i];
                }
            }
        }
    }

    // Apply Rank-1 or Rank-K steering across all HC Hyper-Connection residual streams res_hc[HC * H] (Qwen4-35B).
    inline void apply_hc_layer_inplace(int layer_idx, float * __restrict res_hc, int HC, int H) const noexcept {
        if (HC <= 0) return;
        if (probe_active_ && layer_idx >= 0 && layer_idx < probe_layers_ && H == probe_hidden_) {
            float * dst = probe_buf_.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(H);
            const float inv = 1.0f / static_cast<float>(HC);
            for (int i = 0; i < H; ++i) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += res_hc[static_cast<size_t>(c) * static_cast<size_t>(H) + i];
                dst[i] = s * inv;
            }
        }
        if (!steer_active()) return;
        if (layer_idx < 0 || layer_idx >= num_layers_ || H != hidden_size_) return;
        const LayerSpan sp = layer_span_[static_cast<size_t>(layer_idx)];
        if (sp.count == 0) return;
        const float s_mul = strength_.load(std::memory_order_relaxed);
        for (int c = 0; c < HC; ++c) {
            float * __restrict x = res_hc + static_cast<size_t>(c) * static_cast<size_t>(H);
            for (uint32_t k = 0; k < sp.count; ++k) {
                const uint32_t idx = sp.offset + k;
                const float alpha = s_mul * sorted_weights_[idx];
                if (alpha == 0.0f) continue;
                const float * __restrict dir = sorted_dirs_.data() + static_cast<size_t>(idx) * static_cast<size_t>(H);
                if (kind_ == SteerKind::AbliterationProjection) {
                    float dot = 0.0f;
                    for (int i = 0; i < H; ++i) dot += x[i] * dir[i];
                    const float coeff = alpha * dot;
                    for (int i = 0; i < H; ++i) x[i] -= coeff * dir[i];
                } else {
                    for (int i = 0; i < H; ++i) x[i] += alpha * dir[i];
                }
            }
        }
    }

    // Apply Rank-1 or Rank-K steering to a batch of B Hyper-Connection states res_b[B * HC * H] (Qwen4-35B prefill).
    inline void apply_hc_layer_batch_inplace(int layer_idx, float * __restrict res_b,
                                             int B, int HC, int H) const noexcept {
        if (B <= 0 || HC <= 0) return;
        if (probe_active_ && layer_idx >= 0 && layer_idx < probe_layers_ && H == probe_hidden_) {
            const float * last_hc = res_b + static_cast<size_t>(B - 1) * static_cast<size_t>(HC) * static_cast<size_t>(H);
            float * dst = probe_buf_.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(H);
            const float inv = 1.0f / static_cast<float>(HC);
            for (int i = 0; i < H; ++i) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += last_hc[static_cast<size_t>(c) * static_cast<size_t>(H) + i];
                dst[i] = s * inv;
            }
        }
        if (!steer_active()) return;
        if (layer_idx < 0 || layer_idx >= num_layers_ || H != hidden_size_) return;
        const LayerSpan sp = layer_span_[static_cast<size_t>(layer_idx)];
        if (sp.count == 0) return;
        const float s_mul = strength_.load(std::memory_order_relaxed);
        const int total = B * HC;
        for (int b = 0; b < total; ++b) {
            float * __restrict x = res_b + static_cast<size_t>(b) * static_cast<size_t>(H);
            for (uint32_t k = 0; k < sp.count; ++k) {
                const uint32_t idx = sp.offset + k;
                const float alpha = s_mul * sorted_weights_[idx];
                if (alpha == 0.0f) continue;
                const float * __restrict dir = sorted_dirs_.data() + static_cast<size_t>(idx) * static_cast<size_t>(H);
                if (kind_ == SteerKind::AbliterationProjection) {
                    float dot = 0.0f;
                    for (int i = 0; i < H; ++i) dot += x[i] * dir[i];
                    const float coeff = alpha * dot;
                    for (int i = 0; i < H; ++i) x[i] -= coeff * dir[i];
                } else {
                    for (int i = 0; i < H; ++i) x[i] += alpha * dir[i];
                }
            }
        }
    }

    // Auto-discover companion .steer sidecar beside model_path without activating it.
    static std::string discover_sidecar(const std::string & model_path) {
        auto is_file = [](const std::string & p) -> bool {
            struct stat st{};
            return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
        };
        auto to_lower = [](std::string s) {
            for (char & c : s) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            return s;
        };
        const size_t slash = model_path.find_last_of("/\\");
        const std::string dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
        const std::string fname = (slash == std::string::npos) ? model_path : model_path.substr(slash + 1);
        const std::string low_fname = to_lower(fname);
        // Never auto-attach a .steer sidecar onto an already weight-abliterated checkpoint
        // (prevents accidental double-steering if user shares one models/ folder).
        if (low_fname.find("abliterated") != std::string::npos ||
            low_fname.find("uncensored") != std::string::npos) {
            return "";
        }
        const size_t dot = fname.find_last_of('.');
        const std::string stem = (dot == std::string::npos) ? fname : fname.substr(0, dot);

        // 1. Exact stem match: <model_stem>.steer, <model_stem>.uncensored.steer, <model_stem>.abliterated.steer
        const std::string c1 = dir + "/" + stem + ".steer";
        if (is_file(c1)) return c1;
        const std::string c2 = dir + "/" + stem + ".uncensored.steer";
        if (is_file(c2)) return c2;
        const std::string c2b = dir + "/" + stem + ".abliterated.steer";
        if (is_file(c2b)) return c2b;
        const std::string c3 = dir + "/model.steer";
        if (is_file(c3)) return c3;

        // 2. Scan same directory for family-matching .steer or unique .steer
        std::string family;
        if (low_fname.find("qwen4") != std::string::npos || low_fname.find("qwen-4") != std::string::npos || low_fname.find("qwen_4") != std::string::npos) family = "qwen4";
        else if (low_fname.find("minicpm5") != std::string::npos || low_fname.find("minicpm-5") != std::string::npos || low_fname.find("minicpm_5") != std::string::npos) family = "minicpm5";
        else if (low_fname.find("inkling") != std::string::npos) family = "inkling";
        else if (low_fname.find("nanbeige") != std::string::npos) family = "nanbeige";

        DIR * dp = ::opendir(dir.c_str());
        if (!dp) return "";
        std::vector<std::string> found;
        std::vector<std::string> family_matches;
        while (struct dirent * ent = ::readdir(dp)) {
            const std::string n(ent->d_name);
            if (n.size() > 6 && n.substr(n.size() - 6) == ".steer") {
                const std::string full = dir + "/" + n;
                if (is_file(full)) {
                    found.push_back(full);
                    if (!family.empty() && to_lower(n).find(family) != std::string::npos) {
                        family_matches.push_back(full);
                    }
                }
            }
        }
        ::closedir(dp);
        if (!family_matches.empty()) {
            std::sort(family_matches.begin(), family_matches.end());
            return family_matches[0];
        }
        if (found.size() == 1) return found[0];
        return "";
    }

private:
    struct LayerSpan {
        uint32_t offset = 0;
        uint32_t count = 0;
    };

    // Group entries per layer into contiguous sorted arrays and apply Modified Gram-Schmidt
    // orthonormalization per layer for AbliterationProjection (supports Rank-1 and Rank-K seamlessly!).
    void build_layer_tables_(int table_layers, int H,
                             const std::vector<int> & layer_indices,
                             const std::vector<float> & weights,
                             const std::vector<float> & dirs_src) {
        std::vector<std::vector<size_t>> by_layer(static_cast<size_t>(table_layers));
        for (size_t s = 0; s < layer_indices.size(); ++s) {
            const int li = layer_indices[s];
            if (li >= 0 && li < table_layers) {
                by_layer[static_cast<size_t>(li)].push_back(s);
            }
        }
        layer_span_.assign(static_cast<size_t>(table_layers), LayerSpan{0, 0});
        sorted_weights_.clear();
        sorted_dirs_.clear();
        sorted_weights_.reserve(layer_indices.size());
        sorted_dirs_.reserve(layer_indices.size() * static_cast<size_t>(H));

        int distinct_layers = 0;
        int max_r = 1;
        for (int li = 0; li < table_layers; ++li) {
            const auto & bucket = by_layer[static_cast<size_t>(li)];
            if (bucket.empty()) continue;
            const uint32_t start_off = static_cast<uint32_t>(sorted_weights_.size());
            uint32_t kept = 0;
            for (size_t s : bucket) {
                const float * src = dirs_src.data() + s * static_cast<size_t>(H);
                std::vector<double> v(static_cast<size_t>(H));
                for (int i = 0; i < H; ++i) v[static_cast<size_t>(i)] = static_cast<double>(src[i]);
                if (kind_ == SteerKind::AbliterationProjection) {
                    // Modified Gram-Schmidt against previously kept basis vectors of this layer
                    for (uint32_t prev = 0; prev < kept; ++prev) {
                        const float * q = sorted_dirs_.data() + static_cast<size_t>(start_off + prev) * static_cast<size_t>(H);
                        double proj = 0.0;
                        for (int i = 0; i < H; ++i) proj += v[static_cast<size_t>(i)] * static_cast<double>(q[i]);
                        for (int i = 0; i < H; ++i) v[static_cast<size_t>(i)] -= proj * static_cast<double>(q[i]);
                    }
                    double n2 = 0.0;
                    for (int i = 0; i < H; ++i) n2 += v[static_cast<size_t>(i)] * v[static_cast<size_t>(i)];
                    const double nm = std::sqrt(n2);
                    if (nm < 1e-4) continue; // redundant collinear direction
                    const double inv = 1.0 / nm;
                    for (int i = 0; i < H; ++i) v[static_cast<size_t>(i)] *= inv;
                }
                sorted_weights_.push_back(weights[s]);
                const size_t base = sorted_dirs_.size();
                sorted_dirs_.resize(base + static_cast<size_t>(H));
                for (int i = 0; i < H; ++i) {
                    sorted_dirs_[base + static_cast<size_t>(i)] = static_cast<float>(v[static_cast<size_t>(i)]);
                }
                ++kept;
            }
            if (kept > 0) {
                layer_span_[static_cast<size_t>(li)] = LayerSpan{start_off, kept};
                ++distinct_layers;
                if (static_cast<int>(kept) > max_r) max_r = static_cast<int>(kept);
            }
        }
        layers_steered_ = distinct_layers;
        max_rank_ = max_r;
    }

    bool loaded_ = false;
    bool probe_active_ = false;
    int probe_layers_ = 0;
    int probe_hidden_ = 0;
    mutable std::vector<float> probe_buf_;
    std::atomic<bool> enabled_{false};
    std::atomic<float> strength_{1.0f};
    float default_strength_ = 1.0f;
    SteerKind kind_ = SteerKind::AbliterationProjection;
    int hidden_size_ = 0;
    int num_layers_ = 0;
    int layers_steered_ = 0;
    int max_rank_ = 1;
    std::vector<float> dirs_;
    std::vector<float> sorted_dirs_;
    std::vector<float> sorted_weights_;
    std::vector<LayerSpan> layer_span_;
    std::string name_;
    std::string method_;
    std::string model_type_;
    std::string path_;
    std::string payload_sha256_;
};

} // namespace qc
