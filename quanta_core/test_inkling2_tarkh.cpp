// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// Standalone Unit + Numerical Parity Test for Native TARKH Loading of Inkling-2-Mini (`inkling2_loop`).
//
// Builds valid self-verifying TARKH v1 synthetic `inkling2_loop` checkpoints in /tmp covering:
//   - All 7 TARKH trellis codes (t2, t2p5, t3, t3p5, t4, t5, t6) + plain8 + int8row + exact (F32/BF16/F16) + signs
//   - Looped core layers (pass 0 no-msg + pass 1 cross-pass message controllers) + plain SWA & Global layers
//   - Shared sign_in input groups across attention projections and across MoE experts' gate_up
//   - Split-half gate_up layout, static_w flip(0).T, rel_logits_proj.proj transpose, attn_queries.{ip-1} shift
//   - Unpadded vocab slicing (unembed padded N > unpadded_vocab_size) + logit softcap + log-scaling tau
//   - HF tokenizer.json loading with `pre_type = "inkling2"`
//   - Multi-token prefill + autoregressive forward_token parity vs direct FP32 reference
//   - Short dense GQA-3x verification vs sequential decode with full acceptance and rollback (--verify-only)
//   - Exact 1T vs 4T determinism + planted-fault layout checks + flat config / generic GQA fallback check

#include "inkling2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace qc::tarkh;

// ============================================================================
// 1. Minimal Spec-Compliant TARKH v1 Container Writer (for synthetic test models)
// ============================================================================

struct RawPart {
    std::string name;
    std::vector<uint8_t> bytes;
};

struct RawRecord {
    std::string name;
    std::string kind;
    int layer = -1;
    std::string role;
    std::vector<int64_t> shape;

    // Packed / PackedRow
    std::string code;
    std::string effort = "4x";
    float unit = 0.0f;
    double centre = 0.0;
    int L = 0, kS = 0, V = 0;

    // Packed / Plain8
    int rot_in = 1;
    int rot_out = 1;
    std::string sign_in; // empty -> null

    // Exact
    std::string dtype;

    // Signs
    int64_t sign_n = 0;
    int sign_block = 1;

    std::map<std::string, std::vector<uint8_t>> parts;
};

static std::string json_escape(const std::string & s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(static_cast<char>(c));
    }
    out += "\"";
    return out;
}

static std::string format_real_json(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    std::string s(buf);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

static uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

class TarkhBuilder {
public:
    std::string names_embedding = "model.llm.embed.weight";
    std::string names_experts   = "mlp.experts";
    std::string names_head      = "model.llm.unembed.weight";
    std::string names_layers    = "model.llm.layers.";

    void add_signs(const std::string & key, int layer, int n, int block, std::mt19937 & rng) {
        RawRecord r;
        r.name = key;
        r.kind = "signs";
        r.layer = layer;
        r.role = "signs";
        r.shape = { n };
        r.sign_n = n;
        r.sign_block = block;
        const int nwords = (n + 31) / 32;
        std::vector<uint32_t> words(static_cast<size_t>(nwords), 0u);
        for (int i = 0; i < n; ++i) {
            if (rng() & 1u) words[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(nwords) * 4u);
        std::memcpy(bytes.data(), words.data(), bytes.size());
        r.parts["bits"] = std::move(bytes);
        recs_[key] = std::move(r);
    }

    void add_exact(const std::string & name, int layer, const std::string & role,
                   const std::vector<int64_t> & shape, const std::vector<float> & vals,
                   const std::string & dtype = "F32") {
        RawRecord r;
        r.name = name;
        r.kind = "exact";
        r.layer = layer;
        r.role = role;
        r.shape = shape;
        r.dtype = dtype;
        std::vector<uint8_t> bytes;
        if (dtype == "F32") {
            bytes.resize(vals.size() * 4u);
            std::memcpy(bytes.data(), vals.data(), bytes.size());
        } else if (dtype == "BF16") {
            bytes.resize(vals.size() * 2u);
            for (size_t i = 0; i < vals.size(); ++i) {
                uint16_t b = f32_to_bf16_rne(vals[i]);
                std::memcpy(bytes.data() + 2 * i, &b, 2);
            }
        } else if (dtype == "F16") {
            bytes.resize(vals.size() * 2u);
            for (size_t i = 0; i < vals.size(); ++i) {
                uint16_t h = f32_to_f16_rne(vals[i]);
                std::memcpy(bytes.data() + 2 * i, &h, 2);
            }
        } else {
            throw std::runtime_error("TarkhBuilder: unsupported exact dtype " + dtype);
        }
        r.parts["data"] = std::move(bytes);
        recs_[name] = std::move(r);
    }

    void add_int8row(const std::string & name, int layer, const std::string & role,
                     int R, int d, float scale_mag, std::mt19937 & rng) {
        RawRecord r;
        r.name = name;
        r.kind = "int8row";
        r.layer = layer;
        r.role = role;
        r.shape = { R, d };
        std::vector<uint8_t> u8(static_cast<size_t>(R) * static_cast<size_t>(d));
        std::vector<uint16_t> sc(static_cast<size_t>(R));
        std::uniform_int_distribution<int> qd(64, 192);
        std::uniform_real_distribution<float> sd(0.6f * scale_mag, 1.4f * scale_mag);
        for (int row = 0; row < R; ++row) {
            sc[static_cast<size_t>(row)] = f32_to_f16_rne(sd(rng) / 64.0f);
            for (int c = 0; c < d; ++c) {
                u8[static_cast<size_t>(row) * static_cast<size_t>(d) + static_cast<size_t>(c)] =
                    static_cast<uint8_t>(qd(rng));
            }
        }
        r.parts["u8"] = std::move(u8);
        std::vector<uint8_t> scb(sc.size() * 2u);
        std::memcpy(scb.data(), sc.data(), scb.size());
        r.parts["scale"] = std::move(scb);
        recs_[name] = std::move(r);
    }

    void add_plain8(const std::string & name, int layer, const std::string & role,
                    int N, int K, int rot_in, const std::string & sign_in, int rot_out,
                    float scale_mag, std::mt19937 & rng) {
        RawRecord r;
        r.name = name;
        r.kind = "plain8";
        r.layer = layer;
        r.role = role;
        r.shape = { N, K };
        r.rot_in = rot_in;
        r.rot_out = rot_out;
        r.sign_in = (rot_in > 1) ? sign_in : "";
        std::vector<uint8_t> u8(static_cast<size_t>(N) * static_cast<size_t>(K));
        std::vector<uint16_t> srow(static_cast<size_t>(N));
        std::uniform_int_distribution<int> qd(70, 186);
        std::uniform_real_distribution<float> sd(0.7f * scale_mag, 1.3f * scale_mag);
        for (int row = 0; row < N; ++row) {
            srow[static_cast<size_t>(row)] = f32_to_f16_rne(sd(rng) / (64.0f * std::sqrt(static_cast<float>(K))));
            for (int c = 0; c < K; ++c) {
                u8[static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(c)] =
                    static_cast<uint8_t>(qd(rng));
            }
        }
        r.parts["u8"] = std::move(u8);
        std::vector<uint8_t> srb(srow.size() * 2u);
        std::memcpy(srb.data(), srow.data(), srb.size());
        r.parts["s_row"] = std::move(srb);
        if (rot_out > 1) {
            const int nw = (N + 31) / 32;
            std::vector<uint32_t> os(static_cast<size_t>(nw), 0u);
            for (int i = 0; i < N; ++i) {
                if (rng() & 1u) os[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
            }
            std::vector<uint8_t> osb(static_cast<size_t>(nw) * 4u);
            std::memcpy(osb.data(), os.data(), osb.size());
            r.parts["out_signs"] = std::move(osb);
        }
        recs_[name] = std::move(r);
    }

    void add_packed(const std::string & name, int layer, const std::string & role,
                    CodeId code, int N, int K, int rot_in, const std::string & sign_in,
                    int rot_out, float weight_std, std::mt19937 & rng) {
        const CodeSpec & cs = code_spec(code);
        RawRecord r;
        r.name = name;
        r.kind = "packed";
        r.layer = layer;
        r.role = role;
        r.shape = { N, K };
        r.code = cs.name;
        r.effort = "4x";
        r.L = cs.L;
        r.kS = cs.kS;
        r.V = cs.V;
        r.centre = cs.centre();
        // Decoded trellis symbols span ~[0, 2*centre] centered at `centre`, so std ~ centre / sqrt(3).
        // Setting unit = sqrt(3) / centre normalizes all 7 codes (t2..t6) to ~unit std so the
        // residual stream stays O(1) RMS across layers (matching real trained checkpoints).
        r.unit = static_cast<float>(std::sqrt(3.0) / std::max(1.0, cs.centre()));

        r.rot_in = rot_in;
        r.rot_out = rot_out;
        r.sign_in = (rot_in > 1) ? sign_in : "";

        const size_t n_tiles = static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16);
        std::vector<uint32_t> streams(n_tiles * static_cast<size_t>(cs.W));
        for (size_t i = 0; i < streams.size(); ++i) streams[i] = rng();
        std::vector<uint8_t> stb(streams.size() * 4u);
        std::memcpy(stb.data(), streams.data(), stb.size());
        r.parts["streams"] = std::move(stb);

        std::vector<uint16_t> srow(static_cast<size_t>(N));
        std::uniform_real_distribution<float> sd(0.75f * weight_std, 1.25f * weight_std);
        for (int row = 0; row < N; ++row) {
            srow[static_cast<size_t>(row)] = f32_to_f16_rne(sd(rng) / std::sqrt(static_cast<float>(K)));
        }
        std::vector<uint8_t> srb(srow.size() * 2u);
        std::memcpy(srb.data(), srow.data(), srb.size());
        r.parts["s_row"] = std::move(srb);

        if (rot_out > 1) {
            const int nw = (N + 31) / 32;
            std::vector<uint32_t> os(static_cast<size_t>(nw), 0u);
            for (int i = 0; i < N; ++i) {
                if (rng() & 1u) os[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
            }
            std::vector<uint8_t> osb(static_cast<size_t>(nw) * 4u);
            std::memcpy(osb.data(), os.data(), osb.size());
            r.parts["out_signs"] = std::move(osb);
        }
        recs_[name] = std::move(r);
    }

    void write(const std::string & path) const {
        auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };

        // 1. Lay out parts in code-point order of tensor name, then part name, 64B aligned
        std::map<std::string, std::map<std::string, std::pair<uint64_t, uint64_t>>> offsets;
        std::map<std::string, std::string> t_sha;
        size_t cur = 0;
        bool first = true;
        for (const auto & [name, r] : recs_) {
            Sha256 ht;
            for (const auto & [pn, pb] : r.parts) {
                const size_t off = first ? 0u : align64(cur);
                first = false;
                offsets[name][pn] = { static_cast<uint64_t>(off), static_cast<uint64_t>(pb.size()) };
                ht.update(pb.data(), pb.size());
                cur = off + pb.size();
            }
            t_sha[name] = ht.final_hex();
        }
        const size_t payload_size = cur;

        // 2. Build canonical sorted-key JSON for `tensors` and `tensor_sha256`
        auto build_tensor_json = [&](const RawRecord & r) -> std::string {
            std::map<std::string, std::string> fields;
            fields["kind"]  = json_escape(r.kind);
            fields["layer"] = std::to_string(r.layer);
            fields["role"]  = json_escape(r.role);
            {
                std::string sh = "[";
                for (size_t i = 0; i < r.shape.size(); ++i) {
                    if (i) sh += ",";
                    sh += std::to_string(r.shape[i]);
                }
                sh += "]";
                fields["shape"] = sh;
            }
            {
                std::string ps = "{";
                bool pfirst = true;
                for (const auto & [pn, span] : offsets.at(r.name)) {
                    if (!pfirst) ps += ",";
                    pfirst = false;
                    ps += json_escape(pn) + ":[" + std::to_string(span.first) + "," + std::to_string(span.second) + "]";
                }
                ps += "}";
                fields["parts"] = ps;
            }
            if (r.kind == "packed") {
                fields["L"]       = std::to_string(r.L);
                fields["V"]       = std::to_string(r.V);
                fields["centre"]  = format_real_json(r.centre);
                fields["code"]    = json_escape(r.code);
                fields["effort"]  = json_escape(r.effort);
                fields["kS"]      = std::to_string(r.kS);
                fields["rot_in"]  = std::to_string(r.rot_in);
                fields["rot_out"] = std::to_string(r.rot_out);
                fields["sign_in"] = r.sign_in.empty() ? "null" : json_escape(r.sign_in);
                fields["unit"]    = format_real_json(static_cast<double>(r.unit));
            } else if (r.kind == "plain8") {
                fields["rot_in"]  = std::to_string(r.rot_in);
                fields["rot_out"] = std::to_string(r.rot_out);
                fields["sign_in"] = r.sign_in.empty() ? "null" : json_escape(r.sign_in);
            } else if (r.kind == "exact") {
                fields["dtype"]   = json_escape(r.dtype);
            } else if (r.kind == "signs") {
                fields["block"]   = std::to_string(r.sign_block);
                fields["n"]       = std::to_string(r.sign_n);
            }
            std::string out = "{";
            bool ffirst = true;
            for (const auto & [k, v] : fields) {
                if (!ffirst) out += ",";
                ffirst = false;
                out += json_escape(k) + ":" + v;
            }
            out += "}";
            return out;
        };

        std::string tensors_json = "{";
        std::string tsha_json = "{";
        bool tfirst = true;
        for (const auto & [name, r] : recs_) {
            if (!tfirst) { tensors_json += ","; tsha_json += ","; }
            tfirst = false;
            tensors_json += json_escape(name) + ":" + build_tensor_json(r);
            tsha_json    += json_escape(name) + ":" + json_escape(t_sha.at(name));
        }
        tensors_json += "}";
        tsha_json += "}";

        // weights_sha256 = sha256({"tensor_sha256":<T>,"tensors":<R>})
        std::string weights_sha;
        {
            Sha256 hw;
            hw.update("{\"tensor_sha256\":");
            hw.update(tsha_json);
            hw.update(",\"tensors\":");
            hw.update(tensors_json);
            hw.update("}");
            weights_sha = hw.final_hex();
        }

        const std::string names_json =
            "{\"embedding\":" + json_escape(names_embedding) +
            ",\"experts\":"   + json_escape(names_experts) +
            ",\"head\":"      + json_escape(names_head) +
            ",\"layers\":"    + json_escape(names_layers) + "}";

        const std::string zeros64(64, '0');
        auto build_header_with_sig = [&](const std::string & sig) -> std::string {
            std::map<std::string, std::string> meta;
            meta["names"]          = names_json;
            meta["partial"]        = "null";
            meta["signature"]      = json_escape(sig);
            meta["snapshot"]       = "\"1.0\"";
            meta["tensor_sha256"]  = tsha_json;
            meta["weights_sha256"] = json_escape(weights_sha);
            std::string meta_json = "{";
            bool mfirst = true;
            for (const auto & [k, v] : meta) {
                if (!mfirst) meta_json += ",";
                mfirst = false;
                meta_json += json_escape(k) + ":" + v;
            }
            meta_json += "}";
            return "{\"format\":\"tarkh\",\"meta\":" + meta_json +
                   ",\"tensors\":" + tensors_json + ",\"version\":1}";
        };

        const std::string hdr_zero = build_header_with_sig(zeros64);
        const std::string sig = Sha256::hash_hex(hdr_zero.data(), hdr_zero.size());
        std::string hdr = build_header_with_sig(sig);
        const size_t H = align64(16 + hdr.size()) - 16;
        hdr.append(H - hdr.size(), ' ');

        // 3. Write container file
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("TarkhBuilder: failed to open " + path);
        const uint64_t h64 = static_cast<uint64_t>(H);
        ofs.write("TARKH001", 8);
        ofs.write(reinterpret_cast<const char *>(&h64), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));

        std::vector<uint8_t> payload(payload_size, 0u);
        for (const auto & [name, r] : recs_) {
            for (const auto & [pn, pb] : r.parts) {
                const uint64_t off = offsets.at(name).at(pn).first;
                std::memcpy(payload.data() + off, pb.data(), pb.size());
            }
        }
        ofs.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        if (!ofs) throw std::runtime_error("TarkhBuilder: write failed on " + path);
    }

private:
    std::map<std::string, RawRecord> recs_;
};

// ============================================================================
// 2. Direct FP32 Reference Forward Pass for `inkling2_loop`
//    Decodes every TARKH weight to original-basis FP32 via TarkhFile::decode_orig_f32
//    and computes the exact mathematical Inkling-2-Mini forward pass in pure FP32.
// ============================================================================

struct RefFaultFlags {
    bool bad_gate_up_interleaved = false;
    bool bad_skip_static_w_flip  = false;
    bool bad_skip_rel_transpose  = false;
};

class ReferenceInkling2 {
public:
    qc::Inkling2Config cfg;
    std::vector<bool> phys_is_swa;

    std::vector<float> embed_w; // [n_vocab_padded, E]
    std::vector<float> embed_norm;
    std::vector<float> output_w; // [n_vocab_padded, E]
    std::vector<float> output_norm;
    std::vector<float> output_res_query;
    std::vector<float> loop_res_query;
    std::vector<float> loop_kv_res_query;

    struct RefLayer {
        std::vector<float> wq, wk, wv, wo, wgate, wrel, wsink;
        std::vector<float> wk_conv_proj, wv_conv_proj;
        std::vector<float> q_clip, rel_bias, rel_clip;
        std::vector<float> k_conv, v_conv, attn_post_conv, ffn_post_conv;
        std::vector<float> attn_norm, q_norm, k_norm, v_norm;
        std::vector<float> attn_res_query, ffn_res_query, ffn_norm;
        std::vector<float> router_w, router_b;
        std::vector<std::vector<float>> exp_gu, exp_dn;
        std::vector<float> ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
    };
    std::vector<RefLayer> layers;

    // Recurrent KV & ShortConv state (pure FP32)
    int pos = 0;
    std::vector<std::vector<std::vector<float>>> k_cache, v_cache; // [n_layer][pos][n_kv_dim]
    std::vector<std::vector<float>> conv_k, conv_v, conv_attn, conv_ffn;

    void load_from_tarkh(const TarkhFile & file, const qc::Inkling2Config & c, const RefFaultFlags & faults = {}) {
        cfg = c;
        const auto & nm = file.names();
        const std::string & lp = nm.layers;
        const std::string & xm = nm.experts;
        const std::string pfx = lp.substr(0, lp.size() - 7);
        const int E = cfg.n_embd, H = cfg.n_head, Hkv = cfg.n_head_kv, D = cfg.n_head_dim;
        const int C = cfg.n_conv, n_kv_dim = Hkv * D;

        embed_w          = file.decode_orig_f32(nm.embedding);
        embed_norm       = file.decode_orig_f32(pfx + "embed_norm.weight");
        output_w         = file.decode_orig_f32(nm.head);
        output_norm      = file.decode_orig_f32(pfx + "norm.weight");
        output_res_query = file.decode_orig_f32(pfx + "attn_res.output_query");
        if (cfg.n_loop_pass > 1) {
            loop_res_query    = file.decode_orig_f32(pfx + "middle_cycle_cross_pass_queries");
            loop_kv_res_query = file.decode_orig_f32(pfx + "middle_cycle_cross_pass_kv_queries");
        }

        phys_is_swa.resize(static_cast<size_t>(cfg.n_layer_phys));
        layers.resize(static_cast<size_t>(cfg.n_layer_phys));
        static const char * kMods[4] = {"attn", "k", "v", "mlp"};

        for (int ip = 0; ip < cfg.n_layer_phys; ++ip) {
            auto & L = layers[static_cast<size_t>(ip)];
            const std::string p = lp + std::to_string(ip) + ".";
            bool is_swa = true;
            for (int il = 0; il < cfg.n_layer; ++il) {
                if (cfg.loop_layer(il) == ip) { is_swa = cfg.is_swa[static_cast<size_t>(il)]; break; }
            }
            phys_is_swa[static_cast<size_t>(ip)] = is_swa;
            const int extent = is_swa ? cfg.n_swa : cfg.n_rel_extent;

            L.wq    = file.decode_orig_f32(p + "attn.wq_du.weight");
            L.wk    = file.decode_orig_f32(p + "attn.wk_dv.weight");
            L.wv    = file.decode_orig_f32(p + "attn.wv_dv.weight");
            L.wo    = file.decode_orig_f32(p + "attn.wo_ud.weight");
            L.wgate = file.decode_orig_f32(p + "attn.gate_attn.weight");
            L.wrel  = file.decode_orig_f32(p + "attn.wr_du.weight");
            L.wsink = file.decode_orig_f32(p + "attn.attn_sink_proj.weight");
            L.q_clip   = file.decode_orig_f32(p + "attn.q_l2_clip.scale");
            L.rel_clip = file.decode_orig_f32(p + "attn.rel_l2_clip.scale");
            {
                auto raw = file.decode_orig_f32(p + "attn.rel_logits_proj.proj");
                if (faults.bad_skip_rel_transpose) {
                    L.rel_bias = raw;
                } else {
                    L.rel_bias.resize(static_cast<size_t>(extent) * static_cast<size_t>(cfg.n_rel));
                    for (int r = 0; r < cfg.n_rel; ++r) {
                        for (int d = 0; d < extent; ++d) {
                            L.rel_bias[static_cast<size_t>(d) * cfg.n_rel + r] = raw[static_cast<size_t>(r) * extent + d];
                        }
                    }
                }
            }
            L.attn_post_conv = file.decode_orig_f32(p + "attn_sconv.weight");
            L.ffn_post_conv  = file.decode_orig_f32(p + "mlp_sconv.weight");
            if (is_swa) {
                L.attn_norm = file.decode_orig_f32(p + "attn_norm.weight");
                L.k_conv    = file.decode_orig_f32(p + "attn.k_sconv.weight");
                L.v_conv    = file.decode_orig_f32(p + "attn.v_sconv.weight");
            } else {
                L.q_norm = file.decode_orig_f32(p + "q_input_norm.weight");
                L.k_norm = file.decode_orig_f32(p + "k_input_norm.weight");
                L.v_norm = file.decode_orig_f32(p + "v_input_norm.weight");
                auto load_sw = [&](const std::string & nm_s) {
                    auto raw = file.decode_orig_f32(nm_s);
                    std::vector<float> dst(static_cast<size_t>(n_kv_dim) * C);
                    for (int c = 0; c < n_kv_dim; ++c) {
                        for (int k = 0; k < C; ++k) {
                            const int src_k = faults.bad_skip_static_w_flip ? k : (C - 1 - k);
                            dst[static_cast<size_t>(c) * C + k] = raw[static_cast<size_t>(src_k) * n_kv_dim + c];
                        }
                    }
                    return dst;
                };
                L.k_conv = load_sw(p + "attn.k_sconv.static_w");
                L.v_conv = load_sw(p + "attn.v_sconv.static_w");
                L.wk_conv_proj = file.decode_orig_f32(p + "attn.k_sconv.weight_proj");
                L.wv_conv_proj = file.decode_orig_f32(p + "attn.v_sconv.weight_proj");
            }
            if (ip > 0) {
                L.attn_res_query = file.decode_orig_f32(pfx + "attn_res.attn_queries." + std::to_string(ip - 1));
            }
            L.ffn_res_query = file.decode_orig_f32(pfx + "attn_res.mlp_queries." + std::to_string(ip));
            L.ffn_norm      = file.decode_orig_f32(p + "mlp_norm.weight");
            L.router_w      = file.decode_orig_f32(p + "mlp.gate.weight");
            if (file.has_tensor(p + "mlp.gate.bias")) {
                L.router_b = file.decode_orig_f32(p + "mlp.gate.bias");
            }
            L.exp_gu.resize(static_cast<size_t>(cfg.n_expert));
            L.exp_dn.resize(static_cast<size_t>(cfg.n_expert));
            for (int e = 0; e < cfg.n_expert; ++e) {
                L.exp_gu[static_cast<size_t>(e)] = file.decode_orig_f32(p + xm + "." + std::to_string(e) + ".gate_up");
                L.exp_dn[static_cast<size_t>(e)] = file.decode_orig_f32(p + xm + "." + std::to_string(e) + ".down");
            }
            if (cfg.n_loop_pass > 1 && ip >= cfg.loop_core_start && ip < cfg.loop_core_end) {
                for (int m = 0; m < 4; ++m) {
                    const std::string cp = p + "controllers." + kMods[m] + ".";
                    L.ctrl_down[m]   = file.decode_orig_f32(cp + "down_weight");
                    L.ctrl_gain[m]   = file.decode_orig_f32(cp + "gain_weight");
                    L.ctrl_forget[m] = file.decode_orig_f32(cp + "forget_weight");
                }
            }
        }
        (void)H; (void)E;
        faults_ = faults;
        reset();
    }

    void reset() {
        pos = 0;
        const int E = cfg.n_embd;
        const int n_kv_dim = cfg.n_head_kv * cfg.n_head_dim;
        k_cache.assign(static_cast<size_t>(cfg.n_layer), {});
        v_cache.assign(static_cast<size_t>(cfg.n_layer), {});
        conv_k.assign(static_cast<size_t>(cfg.n_layer), std::vector<float>(static_cast<size_t>(n_kv_dim) * 3, 0.0f));
        conv_v.assign(static_cast<size_t>(cfg.n_layer), std::vector<float>(static_cast<size_t>(n_kv_dim) * 3, 0.0f));
        conv_attn.assign(static_cast<size_t>(cfg.n_layer), std::vector<float>(static_cast<size_t>(E) * 3, 0.0f));
        conv_ffn.assign(static_cast<size_t>(cfg.n_layer), std::vector<float>(static_cast<size_t>(E) * 3, 0.0f));
    }

    static void ref_rms(const float * x, const float * w, float * y, int n, float eps) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
    }

    static std::vector<float> ref_mv(const std::vector<float> & W, int N, int K, const float * x) {
        std::vector<float> y(static_cast<size_t>(N), 0.0f);
        for (int r = 0; r < N; ++r) {
            double s = 0.0;
            const float * wr = W.data() + static_cast<size_t>(r) * K;
            for (int c = 0; c < K; ++c) s += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
            y[static_cast<size_t>(r)] = static_cast<float>(s);
        }
        return y;
    }

    static std::vector<std::vector<float>> ref_mix(const std::vector<std::vector<float>> & states,
                                                   const float * queries, int nq, int E) {
        const int M = static_cast<int>(states.size());
        std::vector<std::vector<float>> norm(static_cast<size_t>(M), std::vector<float>(static_cast<size_t>(E)));
        for (int m = 0; m < M; ++m) ref_rms(states[static_cast<size_t>(m)].data(), nullptr, norm[static_cast<size_t>(m)].data(), E, 1e-6f);
        const float sc = 1.0f / std::sqrt(static_cast<float>(E));
        std::vector<std::vector<float>> out(static_cast<size_t>(nq), std::vector<float>(static_cast<size_t>(E), 0.0f));
        for (int q = 0; q < nq; ++q) {
            const float * qv = queries + static_cast<size_t>(q) * E;
            std::vector<float> scores(static_cast<size_t>(M));
            float smax = -1e30f;
            for (int m = 0; m < M; ++m) {
                double d = 0.0;
                for (int i = 0; i < E; ++i) d += norm[static_cast<size_t>(m)][static_cast<size_t>(i)] * qv[i];
                scores[static_cast<size_t>(m)] = static_cast<float>(d) * sc;
                if (scores[static_cast<size_t>(m)] > smax) smax = scores[static_cast<size_t>(m)];
            }
            float ssum = 0.0f;
            for (int m = 0; m < M; ++m) { scores[static_cast<size_t>(m)] = std::exp(scores[static_cast<size_t>(m)] - smax); ssum += scores[static_cast<size_t>(m)]; }
            for (int m = 0; m < M; ++m) {
                const float w = scores[static_cast<size_t>(m)] / ssum;
                for (int i = 0; i < E; ++i) out[static_cast<size_t>(q)][static_cast<size_t>(i)] += w * norm[static_cast<size_t>(m)][static_cast<size_t>(i)];
            }
        }
        return out;
    }

    static void ref_sconv(std::vector<float> & cur, const std::vector<float> & weight,
                          const float * dyn, std::vector<float> & hist, int ch, int nh) {
        const int hd = ch / nh;
        const float inv_n = 1.0f / std::sqrt(static_cast<float>((dyn ? 2 : 1) * 4 + 1));
        for (int c = 0; c < ch; ++c) {
            float * hc = hist.data() + c * 3;
            const float x0 = hc[0], x1 = hc[1], x2 = hc[2], x3 = cur[static_cast<size_t>(c)];
            const float * wc = weight.data() + c * 4;
            float o = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
            if (dyn) {
                const float * th = dyn + (c / hd) * 4;
                o += x3 * th[0] + x2 * th[1] + x1 * th[2] + x0 * th[3];
            }
            hc[0] = x1; hc[1] = x2; hc[2] = x3;
            cur[static_cast<size_t>(c)] = (x3 + o) * inv_n;
        }
    }

    static void ref_clip(float * v, const float * sc, int n, float thresh) {
        if (sc) for (int i = 0; i < n; ++i) v[i] *= sc[i];
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(v[i]) * static_cast<double>(v[i]);
        const float norm = static_cast<float>(std::sqrt(ss)) + 1e-6f;
        const float fac = std::min(1.0f, thresh / norm);
        for (int i = 0; i < n; ++i) v[i] *= fac;
    }

    std::vector<float> forward_token(int32_t tok_id) {
        const int E = cfg.n_embd, H = cfg.n_head, Hkv = cfg.n_head_kv, D = cfg.n_head_dim;
        const int G = H / Hkv, F = cfg.n_ff_exp, n_q_dim = H * D, n_kv_dim = Hkv * D;
        const float tau = 1.0f + cfg.log_scale_alpha *
            std::log(std::max(1.0f, static_cast<float>(pos + 1) / static_cast<float>(cfg.log_scale_floor)));

        std::vector<float> cur(static_cast<size_t>(E));
        ref_rms(embed_w.data() + static_cast<size_t>(tok_id) * E, embed_norm.data(), cur.data(), E, cfg.rms_eps);

        std::vector<std::vector<float>> blocks, prelude_blocks, bank;
        std::vector<float> prelude_cur;
        const int n_loop_core = (cfg.n_loop_pass > 1) ? (cfg.loop_core_end - cfg.loop_core_start) : 0;

        for (int il = 0; il < cfg.n_layer; ++il) {
            const int ip = cfg.loop_layer(il);
            const auto & L = layers[static_cast<size_t>(ip)];
            const bool is_swa = cfg.is_swa[static_cast<size_t>(il)];
            bool has_msg = false;
            std::vector<std::vector<float>> msgs(4);

            if (n_loop_core > 0 && ip >= cfg.loop_core_start && ip < cfg.loop_core_end) {
                const int pass = (il - cfg.loop_core_start) / n_loop_core;
                if (ip == cfg.loop_core_start) {
                    if (pass == 0) {
                        prelude_blocks = blocks;
                        prelude_cur = cur;
                    } else {
                        bank.clear();
                        for (size_t b = prelude_blocks.size() + 1; b < blocks.size(); ++b) bank.push_back(blocks[b]);
                        bank.push_back(cur);
                        blocks = prelude_blocks;
                        cur = prelude_cur;
                    }
                }
                if (pass > 0) {
                    has_msg = true;
                    const int row = 2 * (ip - cfg.loop_core_start);
                    auto ma = ref_mix(bank, loop_res_query.data() + static_cast<size_t>(row) * E, 2, E);
                    auto mkv = ref_mix(bank, loop_kv_res_query.data() + static_cast<size_t>(row) * E, 2, E);
                    msgs[0] = ma[0]; msgs[3] = ma[1]; msgs[1] = mkv[0]; msgs[2] = mkv[1];
                }
            }

            std::vector<float> inp_sa = cur;
            std::vector<std::vector<float>> ain(3, cur);
            if (!L.attn_res_query.empty()) {
                auto st = blocks; st.push_back(cur);
                const int nq = is_swa ? 1 : 3;
                auto mx = ref_mix(st, L.attn_res_query.data(), nq, E);
                ain[0] = mx[0];
                ain[1] = is_swa ? mx[0] : mx[1];
                ain[2] = is_swa ? mx[0] : mx[2];
            }
            if (has_msg) {
                for (int j = 0; j < 3; ++j) {
                    std::vector<float> ci(static_cast<size_t>(2 * E));
                    ref_rms(ain[static_cast<size_t>(j)].data(), nullptr, ci.data(), E, 1e-6f);
                    ref_rms(msgs[static_cast<size_t>(j)].data(), nullptr, ci.data() + E, E, 1e-6f);
                    auto ch = ref_mv(L.ctrl_down[j], cfg.loop_gate_rank, 2 * E, ci.data());
                    auto gv = ref_mv(L.ctrl_gain[j], E, cfg.loop_gate_rank, ch.data());
                    auto fv = ref_mv(L.ctrl_forget[j], E, cfg.loop_gate_rank, ch.data());
                    for (int i = 0; i < E; ++i) {
                        ain[static_cast<size_t>(j)][static_cast<size_t>(i)] =
                            (1.0f - std::tanh(fv[static_cast<size_t>(i)])) * ain[static_cast<size_t>(j)][static_cast<size_t>(i)] +
                            std::tanh(gv[static_cast<size_t>(i)]) * msgs[static_cast<size_t>(j)][static_cast<size_t>(i)];
                    }
                }
            }
            if (is_swa && !has_msg) {
                ref_rms(ain[0].data(), L.attn_norm.data(), ain[0].data(), E, cfg.rms_eps);
                ain[1] = ain[0]; ain[2] = ain[0];
            } else {
                const float * ns[3] = {
                    is_swa ? L.attn_norm.data() : L.q_norm.data(),
                    is_swa ? L.attn_norm.data() : L.k_norm.data(),
                    is_swa ? L.attn_norm.data() : L.v_norm.data(),
                };
                for (int j = 0; j < 3; ++j) ref_rms(ain[static_cast<size_t>(j)].data(), ns[j], ain[static_cast<size_t>(j)].data(), E, cfg.rms_eps);
            }

            auto q    = ref_mv(L.wq, n_q_dim, E, ain[0].data());
            auto gate = ref_mv(L.wgate, n_q_dim, E, ain[0].data());
            auto k    = ref_mv(L.wk, n_kv_dim, E, ain[1].data());
            auto v    = ref_mv(L.wv, n_kv_dim, E, ain[2].data());
            auto rel  = ref_mv(L.wrel, H * cfg.n_rel, E, ain[0].data());
            auto sink = ref_mv(L.wsink, H, E, ain[0].data());
            std::vector<float> kdyn, vdyn;
            if (!is_swa) {
                kdyn = ref_mv(L.wk_conv_proj, cfg.n_conv * Hkv, E, ain[1].data());
                vdyn = ref_mv(L.wv_conv_proj, cfg.n_conv * Hkv, E, ain[2].data());
            }
            ref_sconv(k, L.k_conv, is_swa ? nullptr : kdyn.data(), conv_k[static_cast<size_t>(il)], n_kv_dim, Hkv);
            ref_sconv(v, L.v_conv, is_swa ? nullptr : vdyn.data(), conv_v[static_cast<size_t>(il)], n_kv_dim, Hkv);
            for (int h = 0; h < H; ++h) {
                ref_clip(q.data() + h * D, L.q_clip.data() + h * D, D, cfg.qk_clip);
                ref_clip(rel.data() + h * cfg.n_rel, L.rel_clip.data() + h * cfg.n_rel, cfg.n_rel, cfg.rel_clip);
                if (!is_swa) {
                    for (int i = 0; i < D; ++i) q[static_cast<size_t>(h * D + i)] *= tau;
                    for (int i = 0; i < cfg.n_rel; ++i) rel[static_cast<size_t>(h * cfg.n_rel + i)] *= tau;
                }
            }
            for (int h = 0; h < Hkv; ++h) {
                ref_clip(k.data() + h * D, nullptr, D, cfg.qk_clip);
                ref_rms(v.data() + h * D, nullptr, v.data() + h * D, D, cfg.rms_eps);
            }
            k_cache[static_cast<size_t>(il)].push_back(k);
            v_cache[static_cast<size_t>(il)].push_back(v);

            const int p_start = is_swa ? std::max(0, pos - cfg.n_swa + 1) : 0;
            const int extent  = is_swa ? cfg.n_swa : cfg.n_rel_extent;
            const float inv_sqd = 1.0f / std::sqrt(static_cast<float>(D));
            std::vector<float> aout(static_cast<size_t>(n_q_dim), 0.0f);
            for (int h = 0; h < H; ++h) {
                const int hkv = h / G;
                const int n_k = pos - p_start + 1;
                std::vector<float> sc(static_cast<size_t>(n_k));
                float mx = sink[static_cast<size_t>(h)];
                for (int t = 0; t < n_k; ++t) {
                    const int p = p_start + t;
                    const float * kp = k_cache[static_cast<size_t>(il)][static_cast<size_t>(p)].data() + hkv * D;
                    double dot = 0.0;
                    for (int i = 0; i < D; ++i) dot += q[static_cast<size_t>(h * D + i)] * kp[i];
                    float s = static_cast<float>(dot) * inv_sqd;
                    const int dist = pos - p;
                    if (dist < extent) {
                        const float * rb = L.rel_bias.data() + static_cast<size_t>(dist) * cfg.n_rel;
                        for (int r = 0; r < cfg.n_rel; ++r) s += rel[static_cast<size_t>(h * cfg.n_rel + r)] * rb[r];
                    }
                    sc[static_cast<size_t>(t)] = s;
                    if (s > mx) mx = s;
                }
                double sum_e = std::exp(static_cast<double>(sink[static_cast<size_t>(h)] - mx));
                for (int t = 0; t < n_k; ++t) {
                    const float e = std::exp(sc[static_cast<size_t>(t)] - mx);
                    sc[static_cast<size_t>(t)] = e;
                    sum_e += e;
                }
                for (int t = 0; t < n_k; ++t) {
                    const float w = static_cast<float>(sc[static_cast<size_t>(t)] / sum_e);
                    const float * vp = v_cache[static_cast<size_t>(il)][static_cast<size_t>(p_start + t)].data() + hkv * D;
                    for (int i = 0; i < D; ++i) aout[static_cast<size_t>(h * D + i)] += w * vp[i];
                }
                for (int i = 0; i < D; ++i) {
                    const float g = gate[static_cast<size_t>(h * D + i)];
                    aout[static_cast<size_t>(h * D + i)] *= 1.0f / (1.0f + std::exp(-g));
                }
            }

            cur = ref_mv(L.wo, E, n_q_dim, aout.data());
            ref_sconv(cur, L.attn_post_conv, nullptr, conv_attn[static_cast<size_t>(il)], E, 1);
            if (ip % cfg.attn_res_block_size == 0) {
                blocks.push_back(inp_sa);
            } else {
                for (int i = 0; i < E; ++i) cur[static_cast<size_t>(i)] += inp_sa[static_cast<size_t>(i)];
            }
            std::vector<float> ffn_inp = cur;

            {
                auto st = blocks; st.push_back(cur);
                cur = ref_mix(st, L.ffn_res_query.data(), 1, E)[0];
            }
            if (has_msg) {
                std::vector<float> ci(static_cast<size_t>(2 * E));
                ref_rms(cur.data(), nullptr, ci.data(), E, 1e-6f);
                ref_rms(msgs[3].data(), nullptr, ci.data() + E, E, 1e-6f);
                auto ch = ref_mv(L.ctrl_down[3], cfg.loop_gate_rank, 2 * E, ci.data());
                auto gv = ref_mv(L.ctrl_gain[3], E, cfg.loop_gate_rank, ch.data());
                auto fv = ref_mv(L.ctrl_forget[3], E, cfg.loop_gate_rank, ch.data());
                for (int i = 0; i < E; ++i) {
                    cur[static_cast<size_t>(i)] =
                        (1.0f - std::tanh(fv[static_cast<size_t>(i)])) * cur[static_cast<size_t>(i)] +
                        std::tanh(gv[static_cast<size_t>(i)]) * msgs[3][static_cast<size_t>(i)];
                }
            }
            ref_rms(cur.data(), L.ffn_norm.data(), cur.data(), E, cfg.rms_eps);

            auto rlog = ref_mv(L.router_w, cfg.n_expert, E, cur.data());
            std::vector<float> probs(static_cast<size_t>(cfg.n_expert)), scores(static_cast<size_t>(cfg.n_expert));
            for (int e = 0; e < cfg.n_expert; ++e) {
                probs[static_cast<size_t>(e)] = 1.0f / (1.0f + std::exp(-rlog[static_cast<size_t>(e)]));
                scores[static_cast<size_t>(e)] = probs[static_cast<size_t>(e)] +
                    (L.router_b.empty() ? 0.0f : L.router_b[static_cast<size_t>(e)]);
            }
            std::vector<int> top_e;
            std::vector<float> top_w;
            std::vector<uint8_t> used(static_cast<size_t>(cfg.n_expert), 0);
            for (int k = 0; k < cfg.n_expert_used; ++k) {
                int best = -1; float bv = -1e30f;
                for (int e = 0; e < cfg.n_expert; ++e) {
                    if (!used[static_cast<size_t>(e)] && scores[static_cast<size_t>(e)] > bv) {
                        bv = scores[static_cast<size_t>(e)]; best = e;
                    }
                }
                used[static_cast<size_t>(best)] = 1;
                top_e.push_back(best);
                top_w.push_back(probs[static_cast<size_t>(best)]);
            }
            float wsum = 0.0f;
            for (float w : top_w) wsum += w;
            for (float & w : top_w) w *= cfg.expert_weights_scale / (wsum + 1e-20f);

            std::vector<float> moe_out(static_cast<size_t>(E), 0.0f);
            for (int k = 0; k < cfg.n_expert_used; ++k) {
                const int eid = top_e[static_cast<size_t>(k)];
                auto gu = ref_mv(L.exp_gu[static_cast<size_t>(eid)], 2 * F, E, cur.data());
                std::vector<float> act(static_cast<size_t>(F));
                for (int j = 0; j < F; ++j) {
                    const float g = faults_.bad_gate_up_interleaved ? gu[static_cast<size_t>(2 * j)]     : gu[static_cast<size_t>(j)];
                    const float u = faults_.bad_gate_up_interleaved ? gu[static_cast<size_t>(2 * j + 1)] : gu[static_cast<size_t>(F + j)];
                    const float gs = cfg.situ_beta * std::tanh(g / cfg.situ_beta);
                    const float us = cfg.situ_linear_beta > 0.0f
                        ? (cfg.situ_linear_beta * std::tanh(u / cfg.situ_linear_beta))
                        : u;
                    act[static_cast<size_t>(j)] = (gs / (1.0f + std::exp(-g))) * us;
                }
                auto dn = ref_mv(L.exp_dn[static_cast<size_t>(eid)], E, F, act.data());
                for (int i = 0; i < E; ++i) moe_out[static_cast<size_t>(i)] += top_w[static_cast<size_t>(k)] * dn[static_cast<size_t>(i)];
            }
            cur = std::move(moe_out);
            ref_sconv(cur, L.ffn_post_conv, nullptr, conv_ffn[static_cast<size_t>(il)], E, 1);
            for (int i = 0; i < E; ++i) cur[static_cast<size_t>(i)] += ffn_inp[static_cast<size_t>(i)];
        }

        auto st = blocks; st.push_back(cur);
        auto fin = ref_mix(st, output_res_query.data(), 1, E)[0];
        ref_rms(fin.data(), output_norm.data(), cur.data(), E, cfg.rms_eps);

        auto raw_logits = ref_mv(output_w, cfg.n_vocab, E, cur.data());
        if (cfg.logit_softcap > 0.0f) {
            for (float & v : raw_logits) v = cfg.logit_softcap * std::tanh(v / cfg.logit_softcap);
        }
        ++pos;
        return raw_logits;
    }

private:
    RefFaultFlags faults_{};
};

// ============================================================================
// 3. Synthetic Inkling-2-Mini TARKH Checkpoint Generator
// ============================================================================

struct SynthSpec {
    int n_layer_phys = 4;
    int loop_start = 1;
    int loop_end = 3;
    int loop_passes = 2;
    int loop_rank = 16;
    int block_size = 1;
    int E = 64;
    int H = 6;
    int Hkv = 2;
    int D = 128;
    int F = 64;
    int n_expert = 4;
    int n_expert_used = 2;
    int n_rel = 16;
    int n_swa = 32;
    int n_rel_extent = 32;
    int vocab_padded = 64;
    int vocab_unpadded = 53;
    int log_floor = 4;
    float log_alpha = 0.25f;
    float sink_scale = 1.5f;
    bool flat_config_schema = false; // false -> nested loop_config + layer_types; true -> flat loop_layer_index_* + local_layer_ids
    uint32_t seed = 20261210u;
};

static std::vector<float> rand_vec(size_t n, float lo, float hi, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

static void build_synthetic_inkling2_tarkh(const std::string & dir, const SynthSpec & sp) {
    ::mkdir(dir.c_str(), 0755);
    std::mt19937 rng(sp.seed);

    // Layer schedule: include both SWA and Global in both plain and looped regions
    std::vector<bool> phys_swa;
    if (sp.n_layer_phys == 4) {
        phys_swa = { true, true, false, false };
    } else if (sp.n_layer_phys == 6) {
        phys_swa = { true, false, true, false, true, false };
    } else {
        phys_swa.assign(static_cast<size_t>(sp.n_layer_phys), true);
        phys_swa.back() = false;
    }

    // 1. Write config.json
    {
        std::ofstream cf(dir + "/config.json");
        cf << "{\n  \"model_type\": \"inkling2_loop\",\n  \"text_config\": {\n";
        cf << "    \"model_type\": \"inkling2_loop_text\",\n";
        cf << "    \"num_hidden_layers\": " << sp.n_layer_phys << ",\n";
        cf << "    \"hidden_size\": " << sp.E << ",\n";
        cf << "    \"num_attention_heads\": " << sp.H << ",\n";
        cf << "    \"num_key_value_heads\": " << sp.Hkv << ",\n";
        cf << "    \"head_dim\": " << sp.D << ",\n";
        cf << "    \"intermediate_size\": " << sp.F << ",\n";
        cf << "    \"n_routed_experts\": " << sp.n_expert << ",\n";
        cf << "    \"num_experts_per_tok\": " << sp.n_expert_used << ",\n";
        cf << "    \"conv_kernel_size\": 4,\n";
        cf << "    \"d_rel\": " << sp.n_rel << ",\n";
        cf << "    \"rel_extent\": " << sp.n_rel_extent << ",\n";
        cf << "    \"sliding_window_size\": " << sp.n_swa << ",\n";
        cf << "    \"vocab_size\": " << sp.vocab_padded << ",\n";
        cf << "    \"unpadded_vocab_size\": " << sp.vocab_unpadded << ",\n";
        cf << "    \"n_layers_per_attn_res_block\": " << sp.block_size << ",\n";
        cf << "    \"log_scaling_n_floor\": " << sp.log_floor << ",\n";
        cf << "    \"log_scaling_alpha\": " << sp.log_alpha << ",\n";
        cf << "    \"rms_norm_eps\": 1e-6,\n";
        cf << "    \"qk_l2_clip_threshold\": 6.0,\n";
        cf << "    \"rel_l2_clip_threshold\": 4.0,\n";
        cf << "    \"mlp_gate_softcap\": 4.0,\n";
        cf << "    \"mlp_up_softcap\": 25.0,\n";
        cf << "    \"route_scale\": 2.0,\n";
        cf << "    \"final_logit_softcapping\": 30.0,\n";
        if (sp.flat_config_schema) {
            cf << "    \"loop_layer_index_start\": " << sp.loop_start << ",\n";
            cf << "    \"loop_layer_index_end\": " << sp.loop_end << ",\n";
            cf << "    \"loop_num_passes\": " << sp.loop_passes << ",\n";
            cf << "    \"loop_gate_rank\": " << sp.loop_rank << ",\n";
            cf << "    \"local_layer_ids\": [";
            bool first = true;
            for (int i = 0; i < sp.n_layer_phys; ++i) {
                if (phys_swa[static_cast<size_t>(i)]) { if (!first) cf << ","; first = false; cf << i; }
            }
            cf << "]\n";
        } else {
            cf << "    \"loop_config\": {\"core_start\": " << sp.loop_start
               << ", \"core_end\": " << sp.loop_end
               << ", \"num_passes\": " << sp.loop_passes
               << ", \"gate_rank\": " << sp.loop_rank << "},\n";
            cf << "    \"layer_types\": [";
            for (int i = 0; i < sp.n_layer_phys; ++i) {
                if (i) cf << ", ";
                cf << (phys_swa[static_cast<size_t>(i)] ? "\"hybrid_sliding\"" : "\"hybrid\"");
            }
            cf << "]\n";
        }
        cf << "  }\n}\n";
    }

    // 2. Write valid HF tokenizer.json exercising Inkling-2 special tokens & BPE merges
    {
        std::ofstream tf(dir + "/tokenizer.json");
        tf << "{\n"
           << "  \"model\": {\n"
           << "    \"type\": \"BPE\",\n"
           << "    \"vocab\": {\n"
           << "      \"h\": 0, \"e\": 1, \"l\": 2, \"o\": 3, \"w\": 4, \"r\": 5, \"d\": 6, \"\\u0120\": 7,\n"
           << "      \"he\": 8, \"ll\": 9, \"hello\": 10, \"\\u0120world\": 11, \"!\": 12, \"0\": 13, \"1\": 14, \"2\": 15\n"
           << "    },\n"
           << "    \"merges\": [\"h e\", \"l l\", [\"he\", \"ll\"], \"hell o\"]\n"
           << "  },\n"
           << "  \"added_tokens\": [\n"
           << "    {\"id\": 48, \"content\": \"<|message_user|>\", \"special\": true},\n"
           << "    {\"id\": 49, \"content\": \"<|content_text|>\", \"special\": true},\n"
           << "    {\"id\": 50, \"content\": \"<|end_message|>\", \"special\": true},\n"
           << "    {\"id\": 51, \"content\": \"<|message_model|>\", \"special\": true},\n"
           << "    {\"id\": 52, \"content\": \"<|content_model_end_sampling|>\", \"special\": true}\n"
           << "  ]\n"
           << "}\n";
    }

    // 3. Build model.tarkh with ALL 7 trellis codes + plain8 + int8row + exact(F32/BF16/F16) + signs
    TarkhBuilder fb;
    const int E = sp.E, H = sp.H, Hkv = sp.Hkv, D = sp.D, F = sp.F;
    const int n_q_dim = H * D, n_kv_dim = Hkv * D, C = 4;
    const int rot_in_E = E; // 64
    const int rot_in_Q = 128;
    const int rot_in_F = F; // 64
    const int rot_out  = 16;

    fb.add_int8row("model.llm.embed.weight", -1, "embedding", sp.vocab_padded, E, 0.8f, rng);
    fb.add_exact("model.llm.embed_norm.weight", -1, "norms", {E}, rand_vec(static_cast<size_t>(E), 0.7f, 1.3f, rng), "BF16");
    fb.add_exact("model.llm.norm.weight", -1, "norms", {E}, rand_vec(static_cast<size_t>(E), 0.7f, 1.3f, rng), "BF16");
    fb.add_exact("model.llm.attn_res.output_query", -1, "exact_misc", {E}, rand_vec(static_cast<size_t>(E), -0.5f, 0.5f, rng), "F32");

    fb.add_signs("HEAD.in.lm_head", -1, E, rot_in_E, rng);
    fb.add_plain8("model.llm.unembed.weight", -1, "head", sp.vocab_padded, E, rot_in_E, "HEAD.in.lm_head", 1, 1.0f, rng);

    if (sp.loop_passes > 1) {
        const int n_core = sp.loop_end - sp.loop_start;
        fb.add_exact("model.llm.middle_cycle_cross_pass_queries", -1, "exact_misc",
                     {2 * n_core, E}, rand_vec(static_cast<size_t>(2 * n_core * E), -0.5f, 0.5f, rng), "F32");
        fb.add_exact("model.llm.middle_cycle_cross_pass_kv_queries", -1, "exact_misc",
                     {2 * n_core, E}, rand_vec(static_cast<size_t>(2 * n_core * E), -0.5f, 0.5f, rng), "F32");
    }

    static const CodeId kAttnCodes[4] = { CodeId::T4, CodeId::T5, CodeId::T6, CodeId::T3p5 };
    static const CodeId kExpGuCodes[4] = { CodeId::T2, CodeId::T2p5, CodeId::T3, CodeId::T6 };
    static const CodeId kExpDnCodes[4] = { CodeId::T2p5, CodeId::T3, CodeId::T3p5, CodeId::T4 };
    static const char * kMods[4] = {"attn", "k", "v", "mlp"};

    for (int l = 0; l < sp.n_layer_phys; ++l) {
        const bool is_swa = phys_swa[static_cast<size_t>(l)];
        const int extent = is_swa ? sp.n_swa : sp.n_rel_extent;
        const std::string p = "model.llm.layers." + std::to_string(l) + ".";
        const std::string rk = "L" + std::to_string(l);

        // Shared input sign vectors:
        //   - SWA: ALL 5 attention input linears share sign_q!
        //   - Global: wq, gate_attn, wr_du share sign_q; wk has sign_k; wv has sign_v!
        const std::string sig_q = rk + ".in.self_attn.q_proj";
        const std::string sig_k = is_swa ? sig_q : (rk + ".in.self_attn.k_proj");
        const std::string sig_v = is_swa ? sig_q : (rk + ".in.self_attn.v_proj");
        const std::string sig_o = rk + ".in.self_attn.o_proj";
        fb.add_signs(sig_q, l, E, rot_in_E, rng);
        if (!is_swa) {
            fb.add_signs(sig_k, l, E, rot_in_E, rng);
            fb.add_signs(sig_v, l, E, rot_in_E, rng);
        }
        fb.add_signs(sig_o, l, n_q_dim, rot_in_Q, rng);

        const CodeId ac = kAttnCodes[l % 4];
        fb.add_packed(p + "attn.wq_du.weight",     l, "attn", ac, n_q_dim,  E, rot_in_E, sig_q, rot_out, 0.35f, rng);
        fb.add_packed(p + "attn.gate_attn.weight", l, "attn", ac, n_q_dim,  E, rot_in_E, sig_q, rot_out, 0.35f, rng);
        fb.add_packed(p + "attn.wk_dv.weight",     l, "attn", ac, n_kv_dim, E, rot_in_E, sig_k, rot_out, 0.35f, rng);
        fb.add_packed(p + "attn.wv_dv.weight",     l, "attn", ac, n_kv_dim, E, rot_in_E, sig_v, rot_out, 0.35f, rng);
        fb.add_packed(p + "attn.wr_du.weight",     l, "attn", CodeId::T6, H * sp.n_rel, E, rot_in_E, sig_q, rot_out, 0.30f, rng);
        fb.add_packed(p + "attn.wo_ud.weight",     l, "attn", ac, E, n_q_dim, rot_in_Q, sig_o, rot_out, 0.30f, rng);

        const float inv_sqE = 1.0f / std::sqrt(static_cast<float>(E));
        fb.add_exact(p + "attn.attn_sink_proj.weight", l, "linear_gate", {H, E},
                     rand_vec(static_cast<size_t>(H * E), -sp.sink_scale * inv_sqE, sp.sink_scale * inv_sqE, rng), "BF16");
        fb.add_exact(p + "attn.q_l2_clip.scale", l, "exact_misc", {H, D},
                     rand_vec(static_cast<size_t>(H * D), 0.7f, 1.3f, rng), "F32");
        fb.add_exact(p + "attn.rel_l2_clip.scale", l, "exact_misc", {H, sp.n_rel},
                     rand_vec(static_cast<size_t>(H * sp.n_rel), 0.7f, 1.3f, rng), "F32");
        // Stored in checkpoint/TARKH as [n_rel, extent] -> must be transposed to [extent, n_rel] at load!
        fb.add_exact(p + "attn.rel_logits_proj.proj", l, "exact_misc", {sp.n_rel, extent},
                     rand_vec(static_cast<size_t>(sp.n_rel * extent), -0.4f, 0.4f, rng), "F32");

        fb.add_exact(p + "attn_sconv.weight", l, "exact_misc", {E, 1, C},
                     rand_vec(static_cast<size_t>(E * C), -0.3f, 0.3f, rng), "F32");
        fb.add_exact(p + "mlp_sconv.weight", l, "exact_misc", {E, 1, C},
                     rand_vec(static_cast<size_t>(E * C), -0.3f, 0.3f, rng), "F32");

        if (is_swa) {
            fb.add_exact(p + "attn_norm.weight", l, "norms", {E},
                         rand_vec(static_cast<size_t>(E), 0.7f, 1.3f, rng), "BF16");
            fb.add_exact(p + "attn.k_sconv.weight", l, "exact_misc", {n_kv_dim, 1, C},
                         rand_vec(static_cast<size_t>(n_kv_dim * C), -0.3f, 0.3f, rng), "F32");
            fb.add_exact(p + "attn.v_sconv.weight", l, "exact_misc", {n_kv_dim, 1, C},
                         rand_vec(static_cast<size_t>(n_kv_dim * C), -0.3f, 0.3f, rng), "F32");
        } else {
            fb.add_exact(p + "q_input_norm.weight", l, "norms", {E}, rand_vec(static_cast<size_t>(E), 0.7f, 1.3f, rng), "BF16");
            fb.add_exact(p + "k_input_norm.weight", l, "norms", {E}, rand_vec(static_cast<size_t>(E), 0.7f, 1.3f, rng), "BF16");
            fb.add_exact(p + "v_input_norm.weight", l, "norms", {E}, rand_vec(static_cast<size_t>(E), 0.7f, 1.3f, rng), "BF16");
            // Stored as [C, n_kv_dim] (newest-first) -> flipped & transposed at load!
            // Use asymmetric lag weights so a missing flip is strongly detectable!
            std::vector<float> sw_k(static_cast<size_t>(C * n_kv_dim)), sw_v(static_cast<size_t>(C * n_kv_dim));
            for (int k = 0; k < C; ++k) {
                const float bias = (k == 0) ? 0.8f : -0.25f * static_cast<float>(k);
                for (int c = 0; c < n_kv_dim; ++c) {
                    sw_k[static_cast<size_t>(k * n_kv_dim + c)] = bias + 0.1f * std::sin(static_cast<float>(c + 17 * k));
                    sw_v[static_cast<size_t>(k * n_kv_dim + c)] = bias + 0.1f * std::cos(static_cast<float>(c + 13 * k));
                }
            }
            fb.add_exact(p + "attn.k_sconv.static_w", l, "exact_misc", {C, n_kv_dim}, sw_k, "F32");
            fb.add_exact(p + "attn.v_sconv.static_w", l, "exact_misc", {C, n_kv_dim}, sw_v, "F32");
            fb.add_exact(p + "attn.k_sconv.weight_proj", l, "linear_gate", {C * Hkv, E},
                         rand_vec(static_cast<size_t>(C * Hkv * E), -1.2f * inv_sqE, 1.2f * inv_sqE, rng), "F16");
            fb.add_exact(p + "attn.v_sconv.weight_proj", l, "linear_gate", {C * Hkv, E},
                         rand_vec(static_cast<size_t>(C * Hkv * E), -1.2f * inv_sqE, 1.2f * inv_sqE, rng), "F16");
        }

        // Attn-res queries: attn_queries.{l - 1} feeds physical layer l (for l >= 1)!
        if (l > 0) {
            const int nq = is_swa ? 1 : 3;
            const std::vector<int64_t> sh = is_swa ? std::vector<int64_t>{E} : std::vector<int64_t>{3, E};
            fb.add_exact("model.llm.attn_res.attn_queries." + std::to_string(l - 1), -1, "exact_misc",
                         sh, rand_vec(static_cast<size_t>(nq * E), -0.5f, 0.5f, rng), "F32");
        }
        fb.add_exact("model.llm.attn_res.mlp_queries." + std::to_string(l), -1, "exact_misc",
                     {E}, rand_vec(static_cast<size_t>(E), -0.5f, 0.5f, rng), "F32");

        // MoE norm, router, bias, and routed experts (shared gate_up sign_in!)
        fb.add_exact(p + "mlp_norm.weight", l, "norms", {E}, rand_vec(static_cast<size_t>(E), 0.7f, 1.3f, rng), "BF16");
        // Make router scores cleanly separated so 0.5% A8 quantization noise cannot flip discrete top-2 boundaries on synthetic random weights
        std::vector<float> rw = rand_vec(static_cast<size_t>(sp.n_expert * E), -0.6f * inv_sqE, 0.6f * inv_sqE, rng);
        std::vector<float> rb(static_cast<size_t>(sp.n_expert));
        for (int e = 0; e < sp.n_expert; ++e) rb[static_cast<size_t>(e)] = -1.5f + 1.0f * static_cast<float>((e + l) % sp.n_expert);
        fb.add_exact(p + "mlp.gate.weight", l, "router", {sp.n_expert, E}, rw, "F32");
        fb.add_exact(p + "mlp.gate.bias",   l, "router", {sp.n_expert}, rb, "F32");

        const std::string sig_gu = rk + ".in.mlp.experts.gate_up";
        fb.add_signs(sig_gu, l, E, rot_in_E, rng);
        for (int e = 0; e < sp.n_expert; ++e) {
            const std::string ebase = p + "mlp.experts." + std::to_string(e) + ".";
            const std::string sig_dn = rk + ".in.mlp.experts." + std::to_string(e) + ".down";
            fb.add_signs(sig_dn, l, F, rot_in_F, rng);
            fb.add_packed(ebase + "gate_up", l, "experts", kExpGuCodes[e % 4], 2 * F, E, rot_in_E, sig_gu, rot_out, 0.35f, rng);
            fb.add_packed(ebase + "down",    l, "experts", kExpDnCodes[e % 4], E, F, rot_in_F, sig_dn, rot_out, 0.10f, rng);
        }

        // Loop message controllers on looped core layers
        if (sp.loop_passes > 1 && l >= sp.loop_start && l < sp.loop_end) {
            const float inv_sq2E = 1.0f / std::sqrt(static_cast<float>(2 * E));
            const float inv_sqR  = 1.0f / std::sqrt(static_cast<float>(sp.loop_rank));
            for (int m = 0; m < 4; ++m) {
                const std::string cp = p + "controllers." + kMods[m] + ".";
                fb.add_exact(cp + "down_weight",   l, "linear_gate", {sp.loop_rank, 2 * E},
                             rand_vec(static_cast<size_t>(sp.loop_rank * 2 * E), -1.0f * inv_sq2E, 1.0f * inv_sq2E, rng), "BF16");
                fb.add_exact(cp + "gain_weight",   l, "linear_gate", {E, sp.loop_rank},
                             rand_vec(static_cast<size_t>(E * sp.loop_rank), -0.5f * inv_sqR, 0.5f * inv_sqR, rng), "BF16");
                fb.add_exact(cp + "forget_weight", l, "linear_gate", {E, sp.loop_rank},
                             rand_vec(static_cast<size_t>(E * sp.loop_rank), -0.5f * inv_sqR, 0.5f * inv_sqR, rng), "BF16");
            }
        }
    }

    fb.write(dir + "/model.tarkh");
}

static double rel_l2_error(const std::vector<float> & got, const std::vector<float> & ref) {
    if (got.size() != ref.size()) return 1e9;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return 1e9;
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-20));
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

static void cleanup_dir(const std::string & dir) {
    const std::string files[] = { "/model.tarkh", "/config.json", "/tokenizer.json" };
    for (const auto & fn : files) ::unlink((dir + fn).c_str());
    ::rmdir(dir.c_str());
}

// Exercise scores between the decode and prefill cutoffs.
// Larger sink logits give even a tiny checkpoint a wide attention score range.
static void check_short_verification(const std::string & dir) {
    SynthSpec spec;
    spec.sink_scale = 16.0f;
    build_synthetic_inkling2_tarkh(dir, spec);
    qc::Inkling2Engine engine;
    engine.load_tarkh(dir, /*max_ctx=*/64, /*n_threads=*/1, /*verify_hashes=*/true);
    constexpr int batch = 6;
    const std::vector<int32_t> tokens = {3, 10, 17, 25, 41, 7, 52, 12, 9, 18, 28, 33};
    std::vector<std::vector<float>> hidden;
    for (int32_t token : tokens) {
        engine.step(token, true);
        hidden.push_back(engine.last_hidden());
    }
    for (int keep : {batch, 1}) {
        engine.reset();
        for (int i = 0; i + batch <= static_cast<int>(tokens.size()); i += keep) {
            engine.step_batch(tokens.data() + i, batch, 0);
            // The LM head may skip later logits after a rejected draft.
            for (int j = 0; j < batch; ++j) {
                if (hidden[i + j].empty() || engine.batch_hidden().at(j) != hidden[i + j]) {
                    std::printf("  Verification FAIL: keep=%d token=%d max_abs_diff=%.8g\n",
                                keep, i + j, max_abs_diff(engine.batch_hidden().at(j), hidden[i + j]));
                    throw std::runtime_error("short dense verification diverged from decode");
                }
            }
            engine.restore_batch_step(keep - 1);
        }
    }
    std::printf("[PASS] Verification: Short dense verification matches decode before and after rollback\n");
}

} // namespace

int main(int argc, char ** argv) {
    const std::string tmp_dir_1 = "/tmp/tarkh_test_inkling2_" + std::to_string(::getpid());
    const std::string tmp_dir_2 = "/tmp/tarkh_test_inkling2_gen_" + std::to_string(::getpid());
    try {
        std::printf("=== Native TARKH Inkling-2-Mini (`inkling2_loop`) Verification Suite ===\n");

        check_short_verification(tmp_dir_1);
        cleanup_dir(tmp_dir_1);
        if (argc == 2 && std::strcmp(argv[1], "--verify-only") == 0) return 0;

        // ------------------------------------------------------------------
        // TEST SUITE A: Production GQA-3x (H=6, Hkv=2, D=128) + Looped Core
        // ------------------------------------------------------------------
        SynthSpec sp1;
        build_synthetic_inkling2_tarkh(tmp_dir_1, sp1);

        // GATE 1: Verified SHA-256 TARKH load + HF tokenizer.json (`pre_type="inkling2"`)
        qc::Inkling2Engine eng1t;
        eng1t.load_tarkh(tmp_dir_1, /*max_ctx=*/64, /*n_threads=*/1, /*verify_hashes=*/true);
        if (!eng1t.tarkh_mode() || !eng1t.has_tokenizer()) {
            throw std::runtime_error("GATE 1 FAIL: tarkh_mode or tokenizer not initialized");
        }
        if (eng1t.config().n_layer_phys != 4 || eng1t.config().n_layer != 6 ||
            eng1t.config().n_vocab != 53 || eng1t.config().n_vocab_padded != 64 ||
            eng1t.config().n_expert != 4 || eng1t.config().n_expert_used != 2) {
            throw std::runtime_error("GATE 1 FAIL: parsed config mismatch");
        }
        {
            const auto ids = eng1t.tokenizer().encode("<|message_user|><|content_text|>hello<|end_message|>", true);
            if (ids.size() != 4 || ids[0] != 48 || ids[1] != 49 || ids[2] != 10 || ids[3] != 50) {
                std::printf("  GATE 1 FAIL: unexpected tokenizer ids (len=%zu)\n", ids.size());
                return 1;
            }
            const std::string dec = eng1t.tokenizer().decode(ids);
            if (dec != "<|message_user|><|content_text|>hello<|end_message|>") {
                std::printf("  GATE 1 FAIL: unexpected decoded text: %s\n", dec.c_str());
                return 1;
            }
        }
        std::printf("[PASS] GATE 1: SHA-256 TARKH load + config parsing + HF inkling2 tokenizer\n");

        // Direct FP32 Reference Forward Pass
        ReferenceInkling2 ref;
        ref.load_from_tarkh(eng1t.tarkh_file(), eng1t.config());

        const std::vector<int32_t> seq = { 3, 10, 17, 25, 41, 7, 52, 12 }; // 8 tokens (crosses log_floor=4!)
        std::vector<std::vector<float>> ref_logits;
        for (int32_t tok : seq) ref_logits.push_back(ref.forward_token(tok));

        // GATE 2: Single-token sequential forward_token parity vs FP32 reference
        double max_seq_err = 0.0;
        std::vector<std::vector<float>> seq_logits_1t;
        for (size_t i = 0; i < seq.size(); ++i) {
            eng1t.forward_token(seq[i], true);
            if (static_cast<int>(eng1t.logits().size()) != sp1.vocab_unpadded) {
                throw std::runtime_error("GATE 2 FAIL: logits size != unpadded_vocab_size");
            }
            seq_logits_1t.push_back(eng1t.logits());
            const double err = rel_l2_error(eng1t.logits(), ref_logits[i]);
            max_seq_err = std::max(max_seq_err, err);
            if (err >= 2e-2) {
                std::printf("  GATE 2 FAIL at step %zu: rel_err=%.6f (>= 2e-2)\n", i, err);
                return 1;
            }
        }
        std::printf("[PASS] GATE 2: 8-token sequential forward_token vs FP32 ref (max_rel_err=%.6f < 0.02)\n", max_seq_err);

        // GATE 3: Batched prefill (5 tokens) + autoregressive forward_token (3 tokens) parity
        eng1t.reset();
        const std::vector<int32_t> prompt(seq.begin(), seq.begin() + 5);
        eng1t.prefill(prompt);
        const double pf_ref_err = rel_l2_error(eng1t.logits(), ref_logits[4]);
        const double pf_seq_err = rel_l2_error(eng1t.logits(), seq_logits_1t[4]);
        if (pf_ref_err >= 2e-2 || pf_seq_err >= 1e-3) {
            std::printf("  GATE 3 FAIL at prefill end: ref_err=%.6f seq_err=%.6f\n", pf_ref_err, pf_seq_err);
            return 1;
        }
        std::vector<std::vector<float>> gen_1t = { eng1t.logits() };
        double max_gen_ref_err = pf_ref_err;
        double max_gen_seq_err = pf_seq_err;
        for (size_t i = 5; i < seq.size(); ++i) {
            eng1t.forward_token(seq[i], true);
            gen_1t.push_back(eng1t.logits());
            max_gen_ref_err = std::max(max_gen_ref_err, rel_l2_error(eng1t.logits(), ref_logits[i]));
            max_gen_seq_err = std::max(max_gen_seq_err, rel_l2_error(eng1t.logits(), seq_logits_1t[i]));
        }
        if (max_gen_ref_err >= 2e-2 || max_gen_seq_err >= 1e-3) {
            std::printf("  GATE 3 FAIL in decode after prefill: ref_err=%.6f seq_err=%.6f\n", max_gen_ref_err, max_gen_seq_err);
            return 1;
        }
        std::printf("[PASS] GATE 3: 5-tok prefill + 3-tok decode parity (vs FP32=%.6f, vs seq=%.6f)\n",
                    max_gen_ref_err, max_gen_seq_err);

        // GATE 4: Exact Determinism (1T vs 4T Multi-Threaded)
        qc::Inkling2Engine eng4t;
        eng4t.load_tarkh(tmp_dir_1, /*max_ctx=*/64, /*n_threads=*/4, /*verify_hashes=*/false);
        eng4t.prefill(prompt);
        float max_mt_diff = max_abs_diff(eng4t.logits(), gen_1t[0]);
        for (size_t i = 5; i < seq.size(); ++i) {
            eng4t.forward_token(seq[i], true);
            max_mt_diff = std::max(max_mt_diff, max_abs_diff(eng4t.logits(), gen_1t[i - 4]));
        }
        if (max_mt_diff > 1e-6f) {
            std::printf("  GATE 4 FAIL: 1T vs 4T max_abs_diff=%.8f\n", max_mt_diff);
            return 1;
        }
        std::printf("[PASS] GATE 4: Exact 1T vs 4T determinism (max_abs_diff=%.8g)\n", max_mt_diff);

        // GATE 5: Planted-Fault Layout Controls (proves gate/up split-half, static_w flip, rel_proj transpose are tested!)
        {
            RefFaultFlags f_gu; f_gu.bad_gate_up_interleaved = true;
            ReferenceInkling2 r_gu; r_gu.load_from_tarkh(eng1t.tarkh_file(), eng1t.config(), f_gu);
            std::vector<float> lg;
            for (int32_t tok : seq) lg = r_gu.forward_token(tok);
            const double err_gu = rel_l2_error(seq_logits_1t.back(), lg);

            RefFaultFlags f_sw; f_sw.bad_skip_static_w_flip = true;
            ReferenceInkling2 r_sw; r_sw.load_from_tarkh(eng1t.tarkh_file(), eng1t.config(), f_sw);
            for (int32_t tok : seq) lg = r_sw.forward_token(tok);
            const double err_sw = rel_l2_error(seq_logits_1t.back(), lg);

            RefFaultFlags f_rp; f_rp.bad_skip_rel_transpose = true;
            ReferenceInkling2 r_rp; r_rp.load_from_tarkh(eng1t.tarkh_file(), eng1t.config(), f_rp);
            for (int32_t tok : seq) lg = r_rp.forward_token(tok);
            const double err_rp = rel_l2_error(seq_logits_1t.back(), lg);

            if (err_gu < 0.05 || err_sw < 0.05 || err_rp < 0.05) {
                std::printf("  GATE 5 FAIL: planted layout fault not detected (gu=%.4f sw=%.4f rp=%.4f)\n",
                            err_gu, err_sw, err_rp);
                return 1;
            }
            std::printf("[PASS] GATE 5: Planted-fault layout guards (interleaved_gu=%.3f, no_flip_sw=%.3f, no_T_rel=%.3f)\n",
                        err_gu, err_sw, err_rp);
        }

        // ------------------------------------------------------------------
        // TEST SUITE B: Generic GQA-2x (H=4, Hkv=2, D=64) + block_size=2 + Flat Config Schema
        // ------------------------------------------------------------------
        SynthSpec sp2;
        sp2.n_layer_phys = 4;
        sp2.loop_start = 2;
        sp2.loop_end = 4;
        sp2.block_size = 2;
        sp2.E = 64;
        sp2.F = 64;
        sp2.H = 4;
        sp2.Hkv = 2;
        sp2.D = 64;
        sp2.flat_config_schema = true;
        sp2.seed = 99912345u;
        build_synthetic_inkling2_tarkh(tmp_dir_2, sp2);

        qc::ThreadPool ext_pool(2);
        qc::EngineOptions opts;
        opts.max_ctx = 64;
        qc::Inkling2Engine eng_gen(tmp_dir_2 + "/model.tarkh", ext_pool, opts, /*verify_hashes=*/true);
        ReferenceInkling2 ref2;
        ref2.load_from_tarkh(eng_gen.tarkh_file(), eng_gen.config());
        std::vector<std::vector<float>> ref2_logits;
        for (int32_t tok : seq) ref2_logits.push_back(ref2.forward_token(tok));

        eng_gen.prefill(prompt);
        double max_gen2_err = rel_l2_error(eng_gen.logits(), ref2_logits[4]);
        for (size_t i = 5; i < seq.size(); ++i) {
            eng_gen.forward_token(seq[i], true);
            max_gen2_err = std::max(max_gen2_err, rel_l2_error(eng_gen.logits(), ref2_logits[i]));
        }
        if (max_gen2_err >= 2e-2) {
            std::printf("  GATE 6 FAIL: generic GQA-2x/D=64 flat-config err=%.6f\n", max_gen2_err);
            return 1;
        }
        std::printf("[PASS] GATE 6: Generic GQA-2x/D=64 + flat config schema + external ThreadPool (max_rel_err=%.6f)\n",
                    max_gen2_err);

        // GATE 7: B=256 + TARKH_PREFILL_CHUNK=512/1024 Safe Clamp (kMaxBatch=128) vs Sequential (B=1) 0-ULP Parity on 4T
        {
            qc::Inkling2Engine eng512;
            eng512.load_tarkh(tmp_dir_1, /*max_ctx=*/576, /*n_threads=*/4, /*verify_hashes=*/false);
            std::vector<int32_t> seq256(256);
            const int v_n = eng512.config().n_vocab;
            for (int i = 0; i < 256; ++i) seq256[static_cast<size_t>(i)] = static_cast<int32_t>((i * 19 + 5) % v_n);
            for (int i = 0; i < 256; ++i) eng512.forward_token(seq256[static_cast<size_t>(i)], i == 255);
            const std::vector<float> ref_256 = eng512.logits();
            ::setenv("TARKH_PREFILL_CHUNK", "512", 1);
            eng512.reset();
            eng512.prefill(seq256);
            const float b256_env512 = max_abs_diff(eng512.logits(), ref_256);
            ::setenv("TARKH_PREFILL_CHUNK", "1024", 1);
            std::vector<int32_t> seq512(512);
            for (int i = 0; i < 512; ++i) seq512[static_cast<size_t>(i)] = static_cast<int32_t>((i * 23 + 3) % v_n);
            eng512.reset();
            eng512.prefill(seq512);
            const std::vector<float> got_512 = eng512.logits();
            ::setenv("TARKH_PREFILL_CHUNK", "64", 1);
            eng512.reset();
            eng512.prefill(seq512);
            const float b512_env1024_vs_64 = max_abs_diff(got_512, eng512.logits());
            ::unsetenv("TARKH_PREFILL_CHUNK");
            if (b256_env512 != 0.0f || b512_env1024_vs_64 != 0.0f) {
                std::printf("  GATE 7 FAIL: Inkling-2 B=256(env=512) diff=%.6e B=512(1024 vs 64) diff=%.6e\n",
                            b256_env512, b512_env1024_vs_64);
                return 1;
            }
            std::printf("[PASS] GATE 7: Inkling-2 B=256 (env=512->128) vs B=1=%.2e | B=512 (env=1024 vs 64)=%.2e (0-ULP)\n",
                        b256_env512, b512_env1024_vs_64);
        }

        // GATE 8: Lazy Geometric KV Growth (8K -> 16K) + TARKH-MFlashKV-Edge v2 0-ULP Parity (Disk Spill + Block-16 + Cross-Mode .kvcache)
        {
            const std::string slot_path = tmp_dir_1 + "/cross_mode.kvcache";
            const int v_n = eng1t.config().n_vocab;
            std::vector<int32_t> p640(640);
            for (int i = 0; i < 640; ++i) p640[static_cast<size_t>(i)] = static_cast<int32_t>((i * 29 + 7) % v_n);
            std::vector<int32_t> dec8(8);
            for (int i = 0; i < 8; ++i) dec8[static_cast<size_t>(i)] = static_cast<int32_t>((i * 13 + 11) % v_n);

            // 8a. Lazy KV growth at 16K ctx: boots at 8192 and grows to 16384 on demand
            {
                ::setenv("QUANTA_MFLASH_KV", "0", 1);
                qc::ThreadPool pool_g(2);
                qc::EngineOptions og;
                og.max_ctx = 16384;
                og.kv_binkv_q4 = true;
                og.kv_sparse_k = 64;
                qc::Inkling2Engine eg(tmp_dir_1 + "/model.tarkh", pool_g, og, false);
                if (eg.kv_cap_ctx() != 8192) {
                    std::printf("  GATE 8a FAIL: expected initial kv_cap_ctx=8192, got %d\n", eg.kv_cap_ctx());
                    return 1;
                }
                const size_t ram_boot = eg.kv_ram_bytes();
                eg.seed_kv_bench_pos(9000);
                if (eg.kv_cap_ctx() != 16384 || eg.kv_ram_bytes() <= ram_boot) {
                    std::printf("  GATE 8a FAIL: expected grown kv_cap_ctx=16384, got %d\n", eg.kv_cap_ctx());
                    return 1;
                }
                ::unsetenv("QUANTA_MFLASH_KV");
            }

            // 8b. QUANTA_MFLASH_BLK_SELECT=0: Full-RAM vs MFlashKV Fresh (hot_blocks=16 forced spill) vs Cross-Mode .kvcache Restore -> 0-ULP!
            ::setenv("QUANTA_MFLASH_BLK_SELECT", "0", 1);
            ::setenv("QUANTA_MFLASH_KV", "0", 1);
            qc::ThreadPool pool4(4);
            qc::EngineOptions o_ram;
            o_ram.max_ctx = 1024;
            o_ram.kv_binkv_q4 = true;
            o_ram.kv_sparse_k = 64;
            qc::Inkling2Engine e_ram(tmp_dir_1 + "/model.tarkh", pool4, o_ram, false);
            if (e_ram.mflash_kv_enabled()) {
                std::printf("  GATE 8b FAIL: Full-RAM engine unexpectedly enabled MFlashKV\n");
                return 1;
            }
            e_ram.prefill(p640);
            if (!e_ram.save_slot(slot_path, p640)) {
                std::printf("  GATE 8b FAIL: Full-RAM save_slot failed\n");
                return 1;
            }
            std::vector<std::vector<float>> ram_lg;
            ram_lg.push_back(e_ram.logits());
            for (int32_t tok : dec8) {
                e_ram.forward_token(tok, true);
                ram_lg.push_back(e_ram.logits());
            }

            ::setenv("QUANTA_MFLASH_KV", "1", 1);
            qc::EngineOptions o_mf = o_ram;
            o_mf.kv_mflash = true;
            o_mf.kv_mflash_hot_blocks = 16; // 256 hot tok < 640 prompt -> forces real disk spill + cold pread!
            qc::Inkling2Engine e_mf(tmp_dir_1 + "/model.tarkh", pool4, o_mf, false);
            if (!e_mf.mflash_kv_enabled() || e_mf.mflash_kv_store().hot_blocks() != 16) {
                std::printf("  GATE 8b FAIL: MFlashKV not enabled with hot_blocks=16\n");
                return 1;
            }
            e_mf.prefill(p640);
            float mf_fresh_diff = max_abs_diff(e_mf.logits(), ram_lg[0]);
            for (size_t i = 0; i < dec8.size(); ++i) {
                e_mf.forward_token(dec8[i], true);
                mf_fresh_diff = std::max(mf_fresh_diff, max_abs_diff(e_mf.logits(), ram_lg[i + 1]));
            }
            const auto st_mf = e_mf.mflash_kv_store().stats();
            if (e_mf.kv_spill_bytes() == 0 || st_mf.pread_bytes == 0) {
                std::printf("  GATE 8b FAIL: expected disk spill & cold pread (spill=%zu pread=%llu)\n",
                            e_mf.kv_spill_bytes(), static_cast<unsigned long long>(st_mf.pread_bytes));
                return 1;
            }

            // Cross-mode restore: Full-RAM .kvcache -> MFlashKV (hot_blocks=16) -> 8 decode steps!
            std::vector<int32_t> restored_ids;
            if (!e_mf.restore_slot(slot_path, restored_ids) || restored_ids != p640) {
                std::printf("  GATE 8b FAIL: MFlashKV cross-mode restore_slot failed\n");
                return 1;
            }
            float mf_restore_diff = max_abs_diff(e_mf.logits(), ram_lg[0]);
            for (size_t i = 0; i < dec8.size(); ++i) {
                e_mf.forward_token(dec8[i], true);
                mf_restore_diff = std::max(mf_restore_diff, max_abs_diff(e_mf.logits(), ram_lg[i + 1]));
            }

            // 8c. QUANTA_MFLASH_BLK_SELECT=1: Pure-RAM (hot_blocks=64, 0 spill, !spill_file_open) vs Disk-Spill (hot_blocks=16) -> 0-ULP!
            ::setenv("QUANTA_MFLASH_BLK_SELECT", "1", 1);
            qc::EngineOptions o_mf_pure = o_ram;
            o_mf_pure.kv_mflash = true;
            o_mf_pure.kv_mflash_hot_blocks = 64; // 1024 hot tok >= 648 -> 0 disk I/O & 0 temp file!
            qc::Inkling2Engine e_mf_pure(tmp_dir_1 + "/model.tarkh", pool4, o_mf_pure, false);
            e_mf_pure.prefill(p640);
            std::vector<std::vector<float>> blk16_pure_lg;
            blk16_pure_lg.push_back(e_mf_pure.logits());
            for (int32_t tok : dec8) {
                e_mf_pure.forward_token(tok, true);
                blk16_pure_lg.push_back(e_mf_pure.logits());
            }
            if (e_mf_pure.kv_spill_bytes() != 0 || e_mf_pure.mflash_kv_store().spill_file_open()) {
                std::printf("  GATE 8c FAIL: Pure-RAM MFlashKV opened spill file or spilled bytes\n");
                return 1;
            }

            qc::Inkling2Engine e_mf_b16(tmp_dir_1 + "/model.tarkh", pool4, o_mf, false);
            e_mf_b16.prefill(p640);
            float blk16_spill_diff = max_abs_diff(e_mf_b16.logits(), blk16_pure_lg[0]);
            for (size_t i = 0; i < dec8.size(); ++i) {
                e_mf_b16.forward_token(dec8[i], true);
                blk16_spill_diff = std::max(blk16_spill_diff, max_abs_diff(e_mf_b16.logits(), blk16_pure_lg[i + 1]));
            }
            ::unsetenv("QUANTA_MFLASH_KV");
            ::unsetenv("QUANTA_MFLASH_BLK_SELECT");
            ::unlink(slot_path.c_str());

            if (mf_fresh_diff != 0.0f || mf_restore_diff != 0.0f || blk16_spill_diff != 0.0f || e_mf_b16.kv_spill_bytes() == 0) {
                std::printf("  GATE 8 FAIL: fresh=%.3e restore=%.3e blk16_spill=%.3e spill=%zu\n",
                            mf_fresh_diff, mf_restore_diff, blk16_spill_diff, e_mf_b16.kv_spill_bytes());
                return 1;
            }
            std::printf("[PASS] GATE 8: Lazy KV (8K->16K) + MFlashKV-Edge v2 (fresh=%.2e, restore=%.2e, blk16_spill=%.2e, 0-ULP; pure_spill_fd=0)\n",
                        mf_fresh_diff, mf_restore_diff, blk16_spill_diff);
        }

        // GATE 9: B=384 Prefill (0-ULP vs B=64) + Training-Free Zero-LoRA Loop-1 Self-Speculation 0-ULP Lossless Parity
        {
            qc::ThreadPool pool4(4);
            qc::EngineOptions o9;
            o9.max_ctx = 640;
            qc::Inkling2Engine e_ref(tmp_dir_1 + "/model.tarkh", pool4, o9, false);
            qc::Inkling2Engine e_ss(tmp_dir_1 + "/model.tarkh", pool4, o9, false);
            if (!e_ss.enable_zero_lora_selfspec(/*draft_k=*/2) || !e_ss.selfspec_loaded() || !e_ss.selfspec_is_zero_lora()) {
                std::printf("  GATE 9 FAIL: enable_zero_lora_selfspec failed\n");
                return 1;
            }
            std::vector<int32_t> p384(384);
            const int v_n = e_ref.config().n_vocab;
            for (int i = 0; i < 384; ++i) p384[static_cast<size_t>(i)] = (i * 13 + 7) % v_n;
            ::setenv("TARKH_PREFILL_CHUNK", "64", 1);
            e_ref.prefill(p384);
            ::setenv("TARKH_PREFILL_CHUNK", "384", 1);
            e_ss.prefill(p384);
            ::unsetenv("TARKH_PREFILL_CHUNK");
            const float diff_384 = max_abs_diff(e_ref.logits(), e_ss.logits());
            if (diff_384 != 0.0f) {
                std::printf("  GATE 9 FAIL: B=384 vs B=64 diff=%.3e\n", diff_384);
                return 1;
            }
            // Generate 16 greedy tokens via plain 3-loop sequential step() vs Zero-LoRA Loop-1 Self-Spec + exact verify!
            std::vector<int32_t> ref_gen;
            int32_t tok_r = e_ref.argmax_logit();
            ref_gen.push_back(tok_r);
            for (int i = 1; i < 16; ++i) {
                e_ref.forward_token(tok_r, true);
                tok_r = e_ref.argmax_logit();
                ref_gen.push_back(tok_r);
            }
            std::vector<int32_t> ss_gen;
            std::vector<int32_t> hist = p384;
            size_t draft_synced = 0;
            int32_t tok_s = e_ss.argmax_logit();
            ss_gen.push_back(tok_s);
            while (static_cast<int>(ss_gen.size()) < 16) {
                std::vector<int32_t> pend(hist.begin() + static_cast<ptrdiff_t>(draft_synced), hist.end());
                pend.push_back(tok_s);
                int32_t cand[8];
                cand[0] = tok_s;
                const int k_try = std::min(4, 16 - static_cast<int>(ss_gen.size()));
                const int n_d = e_ss.propose_selfspec(pend.data(), static_cast<int>(pend.size()), k_try, /*tau=*/0.0f, cand + 1);
                draft_synced = hist.size() + 1;
                e_ss.step_batch(cand, 1 + n_d, 0);
                int acc = 0;
                int32_t bonus = 0;
                for (int j = 0; j < n_d; ++j) {
                    const int32_t tv = e_ss.argmax_vec(e_ss.batch_logits()[static_cast<size_t>(j)]);
                    if (tv == cand[1 + j]) {
                        hist.push_back(tok_s);
                        tok_s = tv;
                        ss_gen.push_back(tok_s);
                        ++acc;
                        if (static_cast<int>(ss_gen.size()) >= 16) break;
                    } else {
                        bonus = tv;
                        break;
                    }
                }
                if (acc == n_d && static_cast<int>(ss_gen.size()) < 16) {
                    bonus = e_ss.argmax_vec(e_ss.batch_logits()[static_cast<size_t>(n_d)]);
                }
                e_ss.restore_batch_step(acc);
                e_ss.rollback_draft(acc);
                draft_synced += static_cast<size_t>(acc);
                if (static_cast<int>(ss_gen.size()) < 16) {
                    hist.push_back(tok_s);
                    tok_s = bonus;
                    ss_gen.push_back(tok_s);
                }
            }
            if (ss_gen != ref_gen) {
                std::printf("  GATE 9 FAIL: Zero-LoRA Loop-1 Self-Spec diverged from exact 3-loop target!\n");
                return 1;
            }
            std::printf("[PASS] GATE 9: Inkling-2 B=384 vs B=64=%.2e (0-ULP) + Zero-LoRA Loop-1 Self-Spec 16/16 EXACT 0-ULP parity!\n",
                        diff_384);
        }

        // GATE 10: PM-v25.10 Hot-Head Guard (hot_head_tau > 0 without loaded hot_head) + Opt-In LoopFill 2-Pass Prefill
        {
            qc::ThreadPool pool4(4);
            qc::EngineOptions o10;
            o10.max_ctx = 512;
            o10.hot_head_tau = 4.5f; // intentionally no set_hot_head(): must cleanly fall back to exact lm_head (0-ULP!)
            qc::EngineOptions o10_ref;
            o10_ref.max_ctx = 512;
            qc::Inkling2Engine e_ref(tmp_dir_1 + "/model.tarkh", pool4, o10_ref, false);
            qc::Inkling2Engine e_guard(tmp_dir_1 + "/model.tarkh", pool4, o10, false);
            std::vector<int32_t> p300(300);
            const int v_n = e_ref.config().n_vocab;
            for (int i = 0; i < 300; ++i) p300[static_cast<size_t>(i)] = (i * 17 + 3) % v_n;
            e_ref.prefill(p300);
            e_guard.prefill(p300);
            const float guard_pf_diff = max_abs_diff(e_ref.logits(), e_guard.logits());
            const int32_t t0 = e_ref.argmax_logit();
            e_ref.forward_token(t0, true);
            e_guard.forward_token(t0, true);
            const float guard_dec_diff = max_abs_diff(e_ref.logits(), e_guard.logits());
            if (guard_pf_diff != 0.0f || guard_dec_diff != 0.0f) {
                std::printf("  GATE 10 FAIL: PM-v25.10 hot_head_tau guard diff pf=%.3e dec=%.3e\n", guard_pf_diff, guard_dec_diff);
                return 1;
            }
            // LoopFill 2-pass prefill test (handles n_loop_pass==2 safely as no-op and n_loop_pass>=3 cleanly)
            qc::EngineOptions o10_lf = o10_ref;
            o10_lf.loop_prefill_passes = 2;
            qc::Inkling2Engine e_lf(tmp_dir_1 + "/model.tarkh", pool4, o10_lf, false);
            e_lf.prefill(p300);
            for (float v : e_lf.logits()) {
                if (!std::isfinite(v)) {
                    std::printf("  GATE 10 FAIL: LoopFill produced non-finite logit!\n");
                    return 1;
                }
            }
            e_lf.forward_token(e_lf.argmax_logit(), true);
            for (float v : e_lf.logits()) {
                if (!std::isfinite(v)) {
                    std::printf("  GATE 10 FAIL: LoopFill post-decode produced non-finite logit!\n");
                    return 1;
                }
            }
            std::printf("[PASS] GATE 10: PM-v25.10 Hot-Head guard (pf=%.2e dec=%.2e 0-ULP) + LoopFill 2-pass prefill finite & clean!\n",
                        guard_pf_diff, guard_dec_diff);
        }

        cleanup_dir(tmp_dir_1);
        cleanup_dir(tmp_dir_2);
        std::printf("=== ALL 10/10 GATES PASSED! ===\n");
        return 0;
    } catch (const std::exception & e) {
        cleanup_dir(tmp_dir_1);
        cleanup_dir(tmp_dir_2);
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
