// SPDX-License-Identifier: Apache-2.0
// Tarkh (quanta_core) — Native End-to-End TARKH Dense Transformer Engine (Qwen3 / Llama-GQA)
// Runs .tarkh models natively on ARM64 (NEON/DOTPROD/i8mm) & x86_64 (AVX2) with zero external deps.
#pragma once

#include "bpe.hpp"
#include "tarkh_container.hpp"
#include "pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qc::tarkh {

struct DenseConfig {
    std::string model_type = "qwen3";
    int hidden_size = 1024;
    int intermediate_size = 3072;
    int num_hidden_layers = 28;
    int num_attention_heads = 16;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int vocab_size = 151936;
    int max_position_embeddings = 40960;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    int32_t bos_token_id = 151643;
    int32_t eos_token_id = 151645;
    bool tie_word_embeddings = false;
    bool has_qk_norm = false;
};

struct TarkhLinear {
    StorageKind kind = StorageKind::Unknown;
    PackedMatrixView packed{};
    Plain8MatrixView plain8{};
    Int8RowView int8row{};
    TarkhVqMatrixView tvq{};
    HbcqMatrixView hbcq{};
    std::vector<float> exact_f32;
    int N = 0;
    int K = 0;
    int rot_in = 1;
    const uint32_t * sign_in_bits = nullptr;
    const void * perm_in_ptr = nullptr;
    bool perm_in_is_u16 = false;

    void bind(const TarkhFile & file, const std::string & name) {
        const TensorRecord & rec = file.tensor(name);
        kind = rec.kind;
        N = static_cast<int>(rec.shape[0]);
        K = static_cast<int>(rec.shape[1]);
        rot_in = rec.rot_in;
        sign_in_bits = rec.sign_in_bits;
        perm_in_ptr = rec.perm_in_ptr;
        perm_in_is_u16 = rec.perm_in_is_u16;
        if (kind == StorageKind::Packed) {
            packed = rec.as_packed();
        } else if (kind == StorageKind::Plain8) {
            plain8 = rec.as_plain8();
        } else if (kind == StorageKind::TarkhVQ) {
            tvq = rec.as_tvq();
        } else if (kind == StorageKind::TarkhBCQ) {
            hbcq = rec.as_hbcq();
        } else if (kind == StorageKind::Int8Row) {
            int8row = rec.as_int8row();
        } else if (kind == StorageKind::Exact) {
            exact_f32 = file.decode_rotated_f32(name);
        } else {
            throw std::runtime_error("TarkhLinear: unsupported storage kind for " + name);
        }
    }

    bool needs_tvq2d() const { return kind == StorageKind::TarkhVQ && tvq.is_2d(); }
    bool needs_hbcq() const { return kind == StorageKind::TarkhBCQ; }

    bool shares_input_rot(const TarkhLinear & other) const {
        auto ok_a8 = [](StorageKind k) {
            return k == StorageKind::Packed || k == StorageKind::Plain8 ||
                   k == StorageKind::TarkhVQ || k == StorageKind::TarkhBCQ;
        };
        return ok_a8(kind) && ok_a8(other.kind) &&
               K == other.K && rot_in == other.rot_in &&
               sign_in_bits == other.sign_in_bits && perm_in_ptr == other.perm_in_ptr;
    }

    void matvec_preq(const QuantInputA8 & xq, const float * x_raw, float * y, ThreadPool * pool) const {
        if (kind == StorageKind::Packed) {
            matvec_q8(packed, xq, y, pool);
        } else if (kind == StorageKind::Plain8) {
            matvec_q8(plain8, xq, y, pool);
        } else if (kind == StorageKind::TarkhVQ) {
            matvec_q8(tvq, xq, y, pool);
        } else if (kind == StorageKind::TarkhBCQ) {
            matvec_q8(hbcq, xq, y, pool);
        } else if (kind == StorageKind::Int8Row) {
            matvec(int8row, x_raw, y, pool);
        } else {
            matvec_exact(x_raw, y, pool);
        }
    }

    void matvec_f32(const float * x, float * y, ThreadPool * pool) const {
        if (kind == StorageKind::Packed) {
            matvec(packed, x, y, pool);
        } else if (kind == StorageKind::Plain8) {
            matvec(plain8, x, y, pool);
        } else if (kind == StorageKind::TarkhVQ) {
            matvec(tvq, x, y, pool);
        } else if (kind == StorageKind::TarkhBCQ) {
            matvec(hbcq, x, y, pool);
        } else if (kind == StorageKind::Int8Row) {
            matvec(int8row, x, y, pool);
        } else {
            matvec_exact(x, y, pool);
        }
    }

    void matmul_batch_preq(const QuantInputA8 * xqs, const float * const * xs_raw, int B,
                           float * const * ys, ThreadPool * pool) const {
        if (kind == StorageKind::Packed) {
            matmul_batch_q8(packed, xqs, B, ys, pool);
        } else if (kind == StorageKind::Plain8) {
            matmul_batch_q8(plain8, xqs, B, ys, pool);
        } else if (kind == StorageKind::TarkhVQ) {
            matmul_batch_q8(tvq, xqs, B, ys, pool);
        } else if (kind == StorageKind::TarkhBCQ) {
            matmul_batch_q8(hbcq, xqs, B, ys, pool);
        } else if (kind == StorageKind::Int8Row) {
            matmul_batch(int8row, xs_raw, B, ys, pool);
        } else {
            for (int b = 0; b < B; ++b) matvec_exact(xs_raw[b], ys[b], pool);
        }
    }

    void matmul_batch_f32(const float * const * xs, int B, float * const * ys, ThreadPool * pool) const {
        if (kind == StorageKind::Packed) {
            matmul_batch(packed, xs, B, ys, pool);
        } else if (kind == StorageKind::Plain8) {
            matmul_batch(plain8, xs, B, ys, pool);
        } else if (kind == StorageKind::TarkhVQ) {
            matmul_batch(tvq, xs, B, ys, pool);
        } else if (kind == StorageKind::TarkhBCQ) {
            matmul_batch(hbcq, xs, B, ys, pool);
        } else if (kind == StorageKind::Int8Row) {
            matmul_batch(int8row, xs, B, ys, pool);
        } else {
            for (int b = 0; b < B; ++b) matvec_exact(xs[b], ys[b], pool);
        }
    }

private:
    void matvec_exact(const float * x, float * y, ThreadPool * pool) const {
        auto work = [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float * w = exact_f32.data() + static_cast<size_t>(r) * K;
                float s = 0.0f;
                for (int c = 0; c < K; ++c) s += w[c] * x[c];
                y[r] = s;
            }
        };
        if (pool && pool->n_threads() > 1 && N >= 64) {
            pool->parallel_steal(N, std::max(16, N / (pool->n_threads() * 4)), work);
        } else {
            work(0, N);
        }
    }
};

struct TarkhDenseLayer {
    std::vector<float> input_ln;
    std::vector<float> post_attn_ln;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    TarkhLinear wq, wk, wv, wo;
    TarkhLinear wgate, wup, wdown;
    bool qkv_shared_rot = false;
    bool gu_shared_rot = false;
};

inline std::string read_text_file(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("TARKH: failed to read file: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

inline std::string dir_of_path(const std::string & path) {
    struct stat st{};
    if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return path;
    size_t pos = path.find_last_of('/');
    return (pos == std::string::npos) ? std::string(".") : path.substr(0, pos);
}

inline bool file_exists(const std::string & path) {
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline void load_hf_tokenizer_json_str(std::string_view text, BpeTokenizer & tok,
                                       const std::string & pre_type = "qwen2") {
    JsonValue root = JsonParser(text).parse();
    const JsonValue * jmodel = root.find("model");
    if (!jmodel || !jmodel->is_object()) throw std::runtime_error("tokenizer.json: missing model");
    const JsonValue * jvocab = jmodel->find("vocab");
    if (!jvocab || !jvocab->is_object()) throw std::runtime_error("tokenizer.json: missing model.vocab");

    int max_id = -1;
    for (const auto & kv : jvocab->obj) {
        if (kv.second.is_int() && static_cast<int>(kv.second.ival) > max_id) {
            max_id = static_cast<int>(kv.second.ival);
        }
    }
    const JsonValue * jadded = root.find("added_tokens");
    if (jadded && jadded->is_array()) {
        for (const auto & item : jadded->arr) {
            const JsonValue * jid = item.find("id");
            if (jid && jid->is_int() && static_cast<int>(jid->ival) > max_id) {
                max_id = static_cast<int>(jid->ival);
            }
        }
    }
    if (max_id < 0) throw std::runtime_error("tokenizer.json: empty vocab");

    std::vector<std::string> tokens(static_cast<size_t>(max_id + 1));
    for (const auto & kv : jvocab->obj) {
        if (kv.second.is_int() && kv.second.ival >= 0) {
            tokens[static_cast<size_t>(kv.second.ival)] = kv.first;
        }
    }
    std::vector<int32_t> special_ids;
    if (jadded && jadded->is_array()) {
        for (const auto & item : jadded->arr) {
            const JsonValue * jid = item.find("id");
            const JsonValue * jcnt = item.find("content");
            const JsonValue * jsp = item.find("special");
            if (jid && jid->is_int() && jid->ival >= 0 && jcnt && jcnt->is_string()) {
                tokens[static_cast<size_t>(jid->ival)] = jcnt->sval;
                if (jsp && jsp->is_bool() && jsp->bval) {
                    special_ids.push_back(static_cast<int32_t>(jid->ival));
                } else {
                    // Treat added_tokens like <think>, </think>, <|im_start|> as atomic special pieces
                    special_ids.push_back(static_cast<int32_t>(jid->ival));
                }
            }
        }
    }

    std::vector<std::string> merges;
    if (const JsonValue * jmerges = jmodel->find("merges"); jmerges && jmerges->is_array()) {
        merges.reserve(jmerges->arr.size());
        for (const auto & m : jmerges->arr) {
            if (m.is_string()) {
                merges.push_back(m.sval);
            } else if (m.is_array() && m.arr.size() == 2 && m.arr[0].is_string() && m.arr[1].is_string()) {
                merges.push_back(m.arr[0].sval + " " + m.arr[1].sval);
            }
        }
    }
    tok.load_from_memory(tokens, merges, pre_type, special_ids);
}

inline void load_hf_tokenizer_json(const std::string & tok_path, BpeTokenizer & tok,
                                   const std::string & pre_type = "qwen2") {
    load_hf_tokenizer_json_str(read_text_file(tok_path), tok, pre_type);
}

inline DenseConfig parse_dense_config_str(std::string_view text) {
    DenseConfig c;
    JsonValue j = JsonParser(text).parse();
    auto get_i = [&](const char * k, int def) -> int {
        const JsonValue * v = j.find(k);
        return (v && v->is_int()) ? static_cast<int>(v->ival) : def;
    };
    auto get_f = [&](const char * k, float def) -> float {
        const JsonValue * v = j.find(k);
        if (!v) return def;
        if (v->is_int()) return static_cast<float>(v->ival);
        if (v->is_real()) return static_cast<float>(v->rval);
        return def;
    };
    if (const JsonValue * mt = j.find("model_type"); mt && mt->is_string()) c.model_type = mt->sval;
    c.hidden_size = get_i("hidden_size", c.hidden_size);
    c.intermediate_size = get_i("intermediate_size", c.intermediate_size);
    c.num_hidden_layers = get_i("num_hidden_layers", c.num_hidden_layers);
    c.num_attention_heads = get_i("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = get_i("num_key_value_heads", c.num_attention_heads);
    c.head_dim = get_i("head_dim", c.hidden_size / c.num_attention_heads);
    c.vocab_size = get_i("vocab_size", c.vocab_size);
    c.max_position_embeddings = get_i("max_position_embeddings", c.max_position_embeddings);
    c.rms_norm_eps = get_f("rms_norm_eps", c.rms_norm_eps);
    c.rope_theta = get_f("rope_theta", c.rope_theta);
    c.bos_token_id = static_cast<int32_t>(get_i("bos_token_id", c.bos_token_id));
    if (const JsonValue * jeos = j.find("eos_token_id")) {
        if (jeos->is_int()) c.eos_token_id = static_cast<int32_t>(jeos->ival);
        else if (jeos->is_array() && !jeos->arr.empty() && jeos->arr[0].is_int()) {
            c.eos_token_id = static_cast<int32_t>(jeos->arr[0].ival);
        }
    }
    if (const JsonValue * jtie = j.find("tie_word_embeddings"); jtie && jtie->is_bool()) {
        c.tie_word_embeddings = jtie->bval;
    }
    return c;
}

inline DenseConfig parse_dense_config(const std::string & cfg_path) {
    return parse_dense_config_str(read_text_file(cfg_path));
}

class TarkhDenseEngine {
public:
    DenseConfig cfg;
    TarkhFile file;
    BpeTokenizer tok;

    void load(const std::string & model_path, int max_ctx = 4096, int n_threads = 0,
              bool verify_hashes = false) {
        const auto t0 = std::chrono::steady_clock::now();
        file.open(model_path, verify_hashes);
        const std::string dir = dir_of_path(model_path);
        const std::string cfg_path = dir + "/config.json";
        if (file.has_embedded_file("config.json")) {
            cfg = parse_dense_config_str(file.embedded_file("config.json"));
        } else if (file_exists(cfg_path)) {
            cfg = parse_dense_config(cfg_path);
        } else {
            throw std::runtime_error("TARKH Dense: missing config.json (" + cfg_path + ")");
        }

        const std::string tok_path = dir + "/tokenizer.json";
        if (file.has_embedded_file("tokenizer.json")) {
            std::string pre = (cfg.model_type.find("qwen") != std::string::npos) ? "qwen2" : "llama3";
            load_hf_tokenizer_json_str(file.embedded_file("tokenizer.json"), tok, pre);
        } else if (file_exists(tok_path)) {
            std::string pre = (cfg.model_type.find("qwen") != std::string::npos) ? "qwen2" : "llama3";
            load_hf_tokenizer_json(tok_path, tok, pre);
        }

        // Bind embeddings & head
        const TensorRecord & emb_rec = file.tensor("model.embed_tokens.weight");
        emb_kind_ = emb_rec.kind;
        if (emb_kind_ == StorageKind::Int8Row) {
            emb_i8_ = emb_rec.as_int8row();
        } else if (emb_kind_ == StorageKind::PackedRow) {
            emb_pr_ = emb_rec.as_packedrow();
        } else if (emb_kind_ == StorageKind::TarkhBCQ && emb_rec.rot_out <= 1) {
            emb_hbcq_ = emb_rec.as_hbcq();
        } else if (emb_kind_ == StorageKind::Exact) {
            emb_exact_ = file.decode_rotated_f32("model.embed_tokens.weight");
        } else {
            throw std::runtime_error("TARKH Dense: unsupported embed_tokens storage kind");
        }

        if (file.has_tensor("lm_head.weight")) {
            lm_head_.bind(file, "lm_head.weight");
        } else {
            lm_head_.bind(file, "model.embed_tokens.weight");
        }

        final_norm_ = file.decode_rotated_f32("model.norm.weight");

        // Bind decoder layers
        layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            auto & L = layers_[static_cast<size_t>(l)];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            L.input_ln = file.decode_rotated_f32(p + "input_layernorm.weight");
            L.post_attn_ln = file.decode_rotated_f32(p + "post_attention_layernorm.weight");
            if (file.has_tensor(p + "self_attn.q_norm.weight")) {
                cfg.has_qk_norm = true;
                L.q_norm = file.decode_rotated_f32(p + "self_attn.q_norm.weight");
                L.k_norm = file.decode_rotated_f32(p + "self_attn.k_norm.weight");
            }
            L.wq.bind(file, p + "self_attn.q_proj.weight");
            L.wk.bind(file, p + "self_attn.k_proj.weight");
            L.wv.bind(file, p + "self_attn.v_proj.weight");
            L.wo.bind(file, p + "self_attn.o_proj.weight");
            L.wgate.bind(file, p + "mlp.gate_proj.weight");
            L.wup.bind(file, p + "mlp.up_proj.weight");
            L.wdown.bind(file, p + "mlp.down_proj.weight");
            L.qkv_shared_rot = L.wq.shares_input_rot(L.wk) && L.wq.shares_input_rot(L.wv);
            L.gu_shared_rot  = L.wgate.shares_input_rot(L.wup);
        }

        // Allocate KV cache (FP16) & RoPE tables
        max_ctx_ = std::min(max_ctx, cfg.max_position_embeddings);
        const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        k_cache_.assign(static_cast<size_t>(cfg.num_hidden_layers) * max_ctx_ * kv_dim, 0);
        v_cache_.assign(static_cast<size_t>(cfg.num_hidden_layers) * max_ctx_ * kv_dim, 0);

        const int half_d = cfg.head_dim / 2;
        inv_freq_.resize(static_cast<size_t>(half_d));
        for (int i = 0; i < half_d; ++i) {
            inv_freq_[static_cast<size_t>(i)] =
                1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg.head_dim));
        }

        // Scratch buffers
        const int H = cfg.hidden_size;
        const int q_dim = cfg.num_attention_heads * cfg.head_dim;
        const int I = cfg.intermediate_size;
        x_.resize(static_cast<size_t>(H));
        xn_.resize(static_cast<size_t>(H));
        q_.resize(static_cast<size_t>(q_dim));
        k_.resize(static_cast<size_t>(kv_dim));
        v_.resize(static_cast<size_t>(kv_dim));
        attn_out_.resize(static_cast<size_t>(q_dim));
        proj_out_.resize(static_cast<size_t>(H));
        gate_.resize(static_cast<size_t>(I));
        up_.resize(static_cast<size_t>(I));
        logits_.resize(static_cast<size_t>(cfg.vocab_size));

        pool_ = std::make_unique<ThreadPool>(n_threads);
        pos_ = 0;

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr,
            "[tarkh] loaded %s (%s, %dL H=%d I=%d Q=%d KV=%d D=%d V=%d, %.1f MiB, %d threads, verify=%s) in %.1f ms\n",
            file.path().c_str(), cfg.model_type.c_str(), cfg.num_hidden_layers,
            cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads,
            cfg.num_key_value_heads, cfg.head_dim, cfg.vocab_size,
            file.file_size() / (1024.0 * 1024.0), pool_->n_threads(),
            verify_hashes ? "sha256" : "off", ms);
    }

    void reset() { pos_ = 0; }
    int pos() const { return pos_; }
    int max_ctx() const { return max_ctx_; }
    const std::vector<float> & logits() const { return logits_; }

    // Single-token forward pass at position pos_ (increments pos_).
    void forward_token(int32_t token_id, bool compute_logits = true) {
        if (pos_ >= max_ctx_) throw std::runtime_error("TARKH Dense: max_ctx exceeded");
        pool_->begin_active();
        embed_row(token_id, x_.data());
        const int H = cfg.hidden_size;
        const int n_q = cfg.num_attention_heads;
        const int n_kv = cfg.num_key_value_heads;
        const int D = cfg.head_dim;
        const int kv_dim = n_kv * D;
        const int I = cfg.intermediate_size;
        const int cur_pos = pos_;

        QuantInputA8 xq_shared;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto & L = layers_[static_cast<size_t>(l)];
            rms_norm(x_.data(), L.input_ln.data(), xn_.data(), H, cfg.rms_norm_eps);

            if (L.qkv_shared_rot) {
                const bool need_2d = L.wq.needs_tvq2d() || L.wk.needs_tvq2d() || L.wv.needs_tvq2d();
                const bool need_hbcq = L.wq.needs_hbcq() || L.wk.needs_hbcq() || L.wv.needs_hbcq();
                quantize_a8_tvq(xn_.data(), H, L.wq.rot_in, L.wq.sign_in_bits,
                                L.wq.perm_in_ptr, L.wq.perm_in_is_u16, need_2d, xq_shared, need_hbcq);
                L.wq.matvec_preq(xq_shared, xn_.data(), q_.data(), pool_.get());
                L.wk.matvec_preq(xq_shared, xn_.data(), k_.data(), pool_.get());
                L.wv.matvec_preq(xq_shared, xn_.data(), v_.data(), pool_.get());
            } else {
                L.wq.matvec_f32(xn_.data(), q_.data(), pool_.get());
                L.wk.matvec_f32(xn_.data(), k_.data(), pool_.get());
                L.wv.matvec_f32(xn_.data(), v_.data(), pool_.get());
            }

            if (cfg.has_qk_norm) {
                for (int h = 0; h < n_q; ++h) {
                    rms_norm_inplace(q_.data() + h * D, L.q_norm.data(), D, cfg.rms_norm_eps);
                }
                for (int h = 0; h < n_kv; ++h) {
                    rms_norm_inplace(k_.data() + h * D, L.k_norm.data(), D, cfg.rms_norm_eps);
                }
            }

            apply_rope(q_.data(), n_q, D, cur_pos);
            apply_rope(k_.data(), n_kv, D, cur_pos);

            // Store K, V in FP16 KV cache
            uint16_t * kc_dst = k_cache_.data() + (static_cast<size_t>(l) * max_ctx_ + cur_pos) * kv_dim;
            uint16_t * vc_dst = v_cache_.data() + (static_cast<size_t>(l) * max_ctx_ + cur_pos) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) {
                kc_dst[i] = f32_to_f16(k_[static_cast<size_t>(i)]);
                vc_dst[i] = f32_to_f16(v_[static_cast<size_t>(i)]);
            }

            // GQA causal attention across 0..cur_pos
            run_attention(l, cur_pos, q_.data(), attn_out_.data());

            // Output projection + residual
            L.wo.matvec_f32(attn_out_.data(), proj_out_.data(), pool_.get());
            for (int i = 0; i < H; ++i) x_[static_cast<size_t>(i)] += proj_out_[static_cast<size_t>(i)];

            // Post-attention norm + SwiGLU MLP
            rms_norm(x_.data(), L.post_attn_ln.data(), xn_.data(), H, cfg.rms_norm_eps);
            if (L.gu_shared_rot) {
                const bool need_2d = L.wgate.needs_tvq2d() || L.wup.needs_tvq2d();
                const bool need_hbcq = L.wgate.needs_hbcq() || L.wup.needs_hbcq();
                quantize_a8_tvq(xn_.data(), H, L.wgate.rot_in, L.wgate.sign_in_bits,
                                L.wgate.perm_in_ptr, L.wgate.perm_in_is_u16, need_2d, xq_shared, need_hbcq);
                L.wgate.matvec_preq(xq_shared, xn_.data(), gate_.data(), pool_.get());
                L.wup.matvec_preq(xq_shared, xn_.data(), up_.data(), pool_.get());
            } else {
                L.wgate.matvec_f32(xn_.data(), gate_.data(), pool_.get());
                L.wup.matvec_f32(xn_.data(), up_.data(), pool_.get());
            }
            for (int i = 0; i < I; ++i) {
                const float g = gate_[static_cast<size_t>(i)];
                gate_[static_cast<size_t>(i)] = (g / (1.0f + std::exp(-g))) * up_[static_cast<size_t>(i)];
            }
            L.wdown.matvec_f32(gate_.data(), proj_out_.data(), pool_.get());
            for (int i = 0; i < H; ++i) x_[static_cast<size_t>(i)] += proj_out_[static_cast<size_t>(i)];
        }

        ++pos_;
        if (compute_logits) {
            rms_norm(x_.data(), final_norm_.data(), xn_.data(), H, cfg.rms_norm_eps);
            lm_head_.matvec_f32(xn_.data(), logits_.data(), pool_.get());
        }
        pool_->end_active();
    }

    // Batched prefill (chunks of up to B=8) for fast prompt processing via matmul_batch_q8!
    void prefill(const std::vector<int32_t> & ids) {
        if (ids.empty()) return;
        if (pos_ + static_cast<int>(ids.size()) > max_ctx_) {
            throw std::runtime_error("TARKH Dense: prefill exceeds max_ctx");
        }
        pool_->begin_active();
        const int H = cfg.hidden_size;
        const int n_q = cfg.num_attention_heads;
        const int n_kv = cfg.num_key_value_heads;
        const int D = cfg.head_dim;
        const int q_dim = n_q * D;
        const int kv_dim = n_kv * D;
        const int I = cfg.intermediate_size;
        const int total = static_cast<int>(ids.size());

        constexpr int kChunk = 8;
        std::vector<float> bx(static_cast<size_t>(kChunk) * H);
        std::vector<float> bxn(static_cast<size_t>(kChunk) * H);
        std::vector<float> bq(static_cast<size_t>(kChunk) * q_dim);
        std::vector<float> bk(static_cast<size_t>(kChunk) * kv_dim);
        std::vector<float> bv(static_cast<size_t>(kChunk) * kv_dim);
        std::vector<float> ba(static_cast<size_t>(kChunk) * q_dim);
        std::vector<float> bp(static_cast<size_t>(kChunk) * H);
        std::vector<float> bg(static_cast<size_t>(kChunk) * I);
        std::vector<float> bu(static_cast<size_t>(kChunk) * I);
        QuantInputA8 xqs[kChunk];

        for (int off = 0; off < total; off += kChunk) {
            const int B = std::min(kChunk, total - off);
            const int pos0 = pos_;
            for (int b = 0; b < B; ++b) embed_row(ids[static_cast<size_t>(off + b)], bx.data() + b * H);

            const float * pxn[kChunk];
            float * pq[kChunk], * pk[kChunk], * pv[kChunk], * pa[kChunk], * pp[kChunk], * pg[kChunk], * pu[kChunk];
            for (int b = 0; b < B; ++b) {
                pxn[b] = bxn.data() + b * H;
                pq[b]  = bq.data()  + b * q_dim;
                pk[b]  = bk.data()  + b * kv_dim;
                pv[b]  = bv.data()  + b * kv_dim;
                pa[b]  = ba.data()  + b * q_dim;
                pp[b]  = bp.data()  + b * H;
                pg[b]  = bg.data()  + b * I;
                pu[b]  = bu.data()  + b * I;
            }

            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                const auto & L = layers_[static_cast<size_t>(l)];
                for (int b = 0; b < B; ++b) {
                    rms_norm(bx.data() + b * H, L.input_ln.data(), bxn.data() + b * H, H, cfg.rms_norm_eps);
                }
                if (L.qkv_shared_rot) {
                    const bool need_2d = L.wq.needs_tvq2d() || L.wk.needs_tvq2d() || L.wv.needs_tvq2d();
                    const bool need_hbcq = L.wq.needs_hbcq() || L.wk.needs_hbcq() || L.wv.needs_hbcq();
                    for (int b = 0; b < B; ++b) {
                        quantize_a8_tvq(pxn[b], H, L.wq.rot_in, L.wq.sign_in_bits,
                                        L.wq.perm_in_ptr, L.wq.perm_in_is_u16, need_2d, xqs[b], need_hbcq);
                    }
                    L.wq.matmul_batch_preq(xqs, pxn, B, pq, pool_.get());
                    L.wk.matmul_batch_preq(xqs, pxn, B, pk, pool_.get());
                    L.wv.matmul_batch_preq(xqs, pxn, B, pv, pool_.get());
                } else {
                    L.wq.matmul_batch_f32(pxn, B, pq, pool_.get());
                    L.wk.matmul_batch_f32(pxn, B, pk, pool_.get());
                    L.wv.matmul_batch_f32(pxn, B, pv, pool_.get());
                }

                for (int b = 0; b < B; ++b) {
                    const int p = pos0 + b;
                    if (cfg.has_qk_norm) {
                        for (int h = 0; h < n_q; ++h) rms_norm_inplace(pq[b] + h * D, L.q_norm.data(), D, cfg.rms_norm_eps);
                        for (int h = 0; h < n_kv; ++h) rms_norm_inplace(pk[b] + h * D, L.k_norm.data(), D, cfg.rms_norm_eps);
                    }
                    apply_rope(pq[b], n_q, D, p);
                    apply_rope(pk[b], n_kv, D, p);
                    uint16_t * kc_dst = k_cache_.data() + (static_cast<size_t>(l) * max_ctx_ + p) * kv_dim;
                    uint16_t * vc_dst = v_cache_.data() + (static_cast<size_t>(l) * max_ctx_ + p) * kv_dim;
                    for (int i = 0; i < kv_dim; ++i) {
                        kc_dst[i] = f32_to_f16(pk[b][i]);
                        vc_dst[i] = f32_to_f16(pv[b][i]);
                    }
                    run_attention(l, p, pq[b], pa[b]);
                }

                const float * pa_const[kChunk];
                for (int b = 0; b < B; ++b) pa_const[b] = pa[b];
                L.wo.matmul_batch_f32(pa_const, B, pp, pool_.get());
                for (int b = 0; b < B; ++b) {
                    float * dst = bx.data() + b * H;
                    for (int i = 0; i < H; ++i) dst[i] += pp[b][i];
                    rms_norm(dst, L.post_attn_ln.data(), bxn.data() + b * H, H, cfg.rms_norm_eps);
                }
                if (L.gu_shared_rot) {
                    const bool need_2d = L.wgate.needs_tvq2d() || L.wup.needs_tvq2d();
                    const bool need_hbcq = L.wgate.needs_hbcq() || L.wup.needs_hbcq();
                    for (int b = 0; b < B; ++b) {
                        quantize_a8_tvq(pxn[b], H, L.wgate.rot_in, L.wgate.sign_in_bits,
                                        L.wgate.perm_in_ptr, L.wgate.perm_in_is_u16, need_2d, xqs[b], need_hbcq);
                    }
                    L.wgate.matmul_batch_preq(xqs, pxn, B, pg, pool_.get());
                    L.wup.matmul_batch_preq(xqs, pxn, B, pu, pool_.get());
                } else {
                    L.wgate.matmul_batch_f32(pxn, B, pg, pool_.get());
                    L.wup.matmul_batch_f32(pxn, B, pu, pool_.get());
                }
                const float * pg_const[kChunk];
                for (int b = 0; b < B; ++b) {
                    for (int i = 0; i < I; ++i) {
                        const float g = pg[b][i];
                        pg[b][i] = (g / (1.0f + std::exp(-g))) * pu[b][i];
                    }
                    pg_const[b] = pg[b];
                }
                L.wdown.matmul_batch_f32(pg_const, B, pp, pool_.get());
                for (int b = 0; b < B; ++b) {
                    float * dst = bx.data() + b * H;
                    for (int i = 0; i < H; ++i) dst[i] += pp[b][i];
                }
            }
            pos_ += B;
            if (off + B == total) {
                std::memcpy(x_.data(), bx.data() + (B - 1) * H, static_cast<size_t>(H) * sizeof(float));
            }
        }

        rms_norm(x_.data(), final_norm_.data(), xn_.data(), H, cfg.rms_norm_eps);
        lm_head_.matvec_f32(xn_.data(), logits_.data(), pool_.get());
        pool_->end_active();
    }

    int32_t sample_greedy() const {
        int32_t best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < cfg.vocab_size; ++i) {
            if (logits_[static_cast<size_t>(i)] > best_v) {
                best_v = logits_[static_cast<size_t>(i)];
                best = i;
            }
        }
        return best;
    }

private:
    static uint16_t f32_to_f16(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = u & 0x7FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return static_cast<uint16_t>(sign);
            mant = (mant | 0x800000u) >> (1 - exp);
            return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
        }
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
    }

    static void rms_norm(const float * x, const float * w, float * out, int n, float eps) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    }

    static void rms_norm_inplace(float * x, const float * w, int n, float eps) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
    }

    void embed_row(int32_t id, float * out) const {
        if (id < 0 || id >= cfg.vocab_size) throw std::runtime_error("TARKH Dense: token id out of range");
        if (emb_kind_ == StorageKind::Int8Row) {
            decode_int8row_f32(emb_i8_, id, out);
        } else if (emb_kind_ == StorageKind::PackedRow) {
            decode_packedrow_f32(emb_pr_, id, out);
        } else if (emb_kind_ == StorageKind::TarkhBCQ) {
            decode_hbcq_row_orig_f32(emb_hbcq_, id, out);
        } else {
            std::memcpy(out, emb_exact_.data() + static_cast<size_t>(id) * cfg.hidden_size,
                        static_cast<size_t>(cfg.hidden_size) * sizeof(float));
        }
    }

    void apply_rope(float * v, int n_heads, int D, int pos) const {
        const int half = D / 2;
        const float fp = static_cast<float>(pos);
        for (int i = 0; i < half; ++i) {
            const float ang = fp * inv_freq_[static_cast<size_t>(i)];
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            for (int h = 0; h < n_heads; ++h) {
                float * p = v + h * D;
                const float x0 = p[i];
                const float x1 = p[i + half];
                p[i]        = x0 * c - x1 * s;
                p[i + half] = x1 * c + x0 * s;
            }
        }
    }

    void run_attention(int layer, int cur_pos, const float * q, float * out) const {
        const int n_q = cfg.num_attention_heads;
        const int n_kv = cfg.num_key_value_heads;
        const int D = cfg.head_dim;
        const int kv_dim = n_kv * D;
        const int gqa = n_q / n_kv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int T = cur_pos + 1;
        const uint16_t * k_layer = k_cache_.data() + static_cast<size_t>(layer) * max_ctx_ * kv_dim;
        const uint16_t * v_layer = v_cache_.data() + static_cast<size_t>(layer) * max_ctx_ * kv_dim;

        auto work = [&](int h0, int h1) {
            std::vector<float> scores(static_cast<size_t>(T));
            for (int h = h0; h < h1; ++h) {
                const int kvh = h / gqa;
                const float * qh = q + h * D;
                float max_s = -std::numeric_limits<float>::infinity();
                for (int t = 0; t < T; ++t) {
                    const uint16_t * kh = k_layer + static_cast<size_t>(t) * kv_dim + kvh * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qh[d] * f16_to_f32(kh[d]);
                    const float sc = dot * scale;
                    scores[static_cast<size_t>(t)] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int t = 0; t < T; ++t) {
                    const float e = std::exp(scores[static_cast<size_t>(t)] - max_s);
                    scores[static_cast<size_t>(t)] = e;
                    sum_e += e;
                }
                const float inv_e = 1.0f / sum_e;
                float * oh = out + h * D;
                std::memset(oh, 0, static_cast<size_t>(D) * sizeof(float));
                for (int t = 0; t < T; ++t) {
                    const float p = scores[static_cast<size_t>(t)] * inv_e;
                    const uint16_t * vh = v_layer + static_cast<size_t>(t) * kv_dim + kvh * D;
                    for (int d = 0; d < D; ++d) oh[d] += p * f16_to_f32(vh[d]);
                }
            }
        };

        if (pool_ && pool_->n_threads() > 1 && T >= 32) {
            pool_->parallel_steal(n_q, std::max(1, n_q / pool_->n_threads()), work);
        } else {
            work(0, n_q);
        }
    }

    StorageKind emb_kind_ = StorageKind::Unknown;
    Int8RowView emb_i8_{};
    PackedRowView emb_pr_{};
    HbcqMatrixView emb_hbcq_{};
    std::vector<float> emb_exact_;
    TarkhLinear lm_head_;
    std::vector<float> final_norm_;
    std::vector<TarkhDenseLayer> layers_;

    int max_ctx_ = 4096;
    int pos_ = 0;
    std::vector<uint16_t> k_cache_;
    std::vector<uint16_t> v_cache_;
    std::vector<float> inv_freq_;
    std::vector<float> x_, xn_, q_, k_, v_, attn_out_, proj_out_, gate_, up_, logits_;
    std::unique_ptr<ThreadPool> pool_;
};

} // namespace qc::tarkh
