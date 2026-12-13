// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// Standalone Unit + Numerical Parity Test for Native TARKH v1 Loading of Nanbeige4.3-3B (`nanbeige` / `nanbeige_loop`).
//
// Builds a compact spec-compliant TARKH v1 synthetic looped `nanbeige` checkpoint in /tmp covering:
//   - All 7 TARKH trellis codes (t2, t2p5, t3, t3p5, t4, t5, t6) + plain8 + int8row + exact (F32/BF16/F16) + signs
//   - Physical weight sharing across `num_loops = 2` (2 physical layers -> 4 virtual layers, independent KV per virtual layer)
//   - Inter-loop RMSNorm (`model.norm.weight` when `skip_loop_final_norm = false`) + final RMSNorm
//   - Decoupled Q projection width (`q_dim = 12 * 32 = 384 != H = 64`), 6:1 GQA (`12Q / 2KV`, matching 48Q / 8KV)
//   - Split-half RoPE with `rope_theta = 120000000.0` (`1.2e8`, double-precision inverse frequencies)
//   - Shared `sign_in` input groups for Q/K/V and Gate/Up + padded `plain8` `lm_head.weight` (`N = 144 > vocab_size = 128`)
//   - HF `tokenizer.json` loading + round-trip encode/decode + `probe_tarkh_kv_metadata` + DFlash2 taps & drafter tensors
//
// Verification Gates:
//   GATE 1: SHA-256 `.tarkh` v1 load (folder & file) + tamper rejection + `probe_tarkh_kv_metadata` + HF tokenizer round-trip
//   GATE 2: Sequential `forward_token` vs pure-FP32 reference (`max_rel_err < 2e-2`, `min_cos > 0.999`) with `num_loops=2`
//   GATE 3: Batched `step_batch` prefill/verify + Loop-0/Loop-1 split verify vs sequential (`max_abs_diff < 1e-4`)
//   GATE 4: 1T vs 4T bit-exact determinism (`max_abs_diff == 0.0f`) for sequential and batched paths
//   GATE 5: Planted-fault guards (skipping loop 2, wrong RoPE theta, sharing KV across loop 1 & loop 2, wrong RoPE layout)
//   GATE 6: `K8V4` KV parity + `truncate_kv` / `restore_batch_step` speculative rollback (`< 1e-4`) + `PagedKvStore` parity

#include "nanbeige.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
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
// 1. Spec-Compliant TARKH v1 Container Writer (packed, plain8, int8row, exact, signs)
// ============================================================================

struct RawRecord {
    std::string name;
    std::string kind;
    int layer = -1;
    std::string role;
    std::vector<int64_t> shape;

    // Packed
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
    std::string names_embedding = "model.embed_tokens.weight";
    std::string names_experts   = "mlp.experts";
    std::string names_head      = "lm_head.weight";
    std::string names_layers    = "model.layers.";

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

    void add_exact_f32(const std::string & name, int layer, const std::string & role,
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

        Sha256 hw;
        hw.update("{\"tensor_sha256\":");
        hw.update(tsha_json);
        hw.update(",\"tensors\":");
        hw.update(tensors_json);
        hw.update("}");
        const std::string wsha = hw.final_hex();

        const std::string names_json =
            "{\"embedding\":" + json_escape(names_embedding) +
            ",\"experts\":" + json_escape(names_experts) +
            ",\"head\":" + json_escape(names_head) +
            ",\"layers\":" + json_escape(names_layers) + "}";

        const std::string zeros64(64, '0');
        auto make_hdr = [&](const std::string & sig) -> std::string {
            const std::string meta_json =
                "{\"names\":" + names_json +
                ",\"signature\":" + json_escape(sig) +
                ",\"snapshot\":\"1.0\"" +
                ",\"tensor_sha256\":" + tsha_json +
                ",\"weights_sha256\":" + json_escape(wsha) + "}";
            return "{\"format\":\"tarkh\",\"meta\":" + meta_json +
                   ",\"tensors\":" + tensors_json + ",\"version\":1}";
        };

        const std::string hdr_zero = make_hdr(zeros64);
        Sha256 hs;
        hs.update(hdr_zero);
        const std::string sig = hs.final_hex();
        const std::string hdr_final = make_hdr(sig);

        const size_t H_len = align64(16 + hdr_final.size()) - 16;
        const size_t pad_spaces = H_len - hdr_final.size();

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("TarkhBuilder: cannot open " + path);
        ofs.write("TARKH001", 8);
        const uint64_t h64 = static_cast<uint64_t>(H_len);
        ofs.write(reinterpret_cast<const char *>(&h64), 8);
        ofs.write(hdr_final.data(), static_cast<std::streamsize>(hdr_final.size()));
        if (pad_spaces > 0) {
            std::string sp(pad_spaces, ' ');
            ofs.write(sp.data(), static_cast<std::streamsize>(sp.size()));
        }

        std::vector<uint8_t> payload(payload_size, 0u);
        for (const auto & [name, r] : recs_) {
            for (const auto & [pn, pb] : r.parts) {
                const uint64_t off = offsets.at(name).at(pn).first;
                std::memcpy(payload.data() + off, pb.data(), pb.size());
            }
        }
        if (!payload.empty()) {
            ofs.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
        ofs.close();
    }

private:
    std::map<std::string, RawRecord> recs_;
};

// ============================================================================
// 2. Synthetic Looped Nanbeige4.3-3B Model Spec & Generator
// ============================================================================

struct SynthSpec {
    int n_layer_phys = 2;
    int num_loops = 2;
    bool skip_loop_final_norm = false;
    int H = 64;
    int FF = 128;
    int n_head = 12;      // 12Q / 2KV -> gqa = 6 (matches Nanbeige4.3-3B 48Q / 8KV!)
    int n_head_kv = 2;
    int head_dim = 32;    // q_dim = 384 != H = 64 (matches Nanbeige4.3-3B 6144 != 3072!)
    float rope_theta = 120000000.0f;
    float rms_eps = 1e-5f;
    int vocab = 128;
    int vocab_padded = 144; // padded plain8 lm_head > vocab_size
    int max_pos = 32768;
};

static std::vector<float> make_norm_vec(int n, std::mt19937 & rng) {
    std::uniform_real_distribution<float> d(0.8f, 1.25f);
    std::vector<float> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = d(rng);
    return v;
}

static void write_text(const std::string & path, const std::string & content) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("cannot write " + path);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

static void write_synthetic_tokenizer(const std::string & path, int vocab_size) {
    // Minimal byte-level BPE tokenizer.json with ASCII letters, space ("Ġ"), merges, and Nanbeige special tokens.
    std::ostringstream os;
    os << "{\"version\":\"1.0\",\"added_tokens\":[";
    os << "{\"id\":124,\"content\":\"<|im_start|>\",\"special\":true},";
    os << "{\"id\":125,\"content\":\"<|im_end|>\",\"special\":true},";
    os << "{\"id\":126,\"content\":\"<think>\",\"special\":true},";
    os << "{\"id\":127,\"content\":\"</think>\",\"special\":true}";
    os << "],\"model\":{\"type\":\"BPE\",\"vocab\":{";

    // Build printable ASCII single-char tokens + GPT-2 space marker \xC4\xA0 ("Ġ") + merged words
    std::map<int, std::string> id_to_tok;
    id_to_tok[0] = "<unk>";
    id_to_tok[1] = "<s>";
    id_to_tok[2] = "</s>";
    id_to_tok[3] = "\xC4\xA0"; // GPT-2 byte-level space (U+0120)
    int next_id = 4;
    for (int c = 33; c <= 122 && next_id < 96; ++c) {
        id_to_tok[next_id++] = std::string(1, static_cast<char>(c));
    }
    // Merged tokens
    id_to_tok[96]  = "he";
    id_to_tok[97]  = "ll";
    id_to_tok[98]  = "hel";
    id_to_tok[99]  = "hello";
    id_to_tok[100] = "\xC4\xA0w";
    id_to_tok[101] = "or";
    id_to_tok[102] = "ld";
    id_to_tok[103] = "\xC4\xA0world";
    id_to_tok[104] = "Tarkh";
    for (int id = 105; id < 124; ++id) {
        id_to_tok[id] = "tok_" + std::to_string(id);
    }
    id_to_tok[124] = "<|im_start|>";
    id_to_tok[125] = "<|im_end|>";
    id_to_tok[126] = "<think>";
    id_to_tok[127] = "</think>";

    bool first = true;
    for (int id = 0; id < vocab_size; ++id) {
        if (!first) os << ",";
        first = false;
        const std::string & tok = id_to_tok.count(id) ? id_to_tok[id] : ("x_" + std::to_string(id));
        os << json_escape(tok) << ":" << id;
    }
    os << "},\"merges\":[";
    os << "\"h e\",\"l l\",\"he l\",\"hel l\",\"hell o\",";
    os << "\"\xC4\xA0 w\",\"o r\",\"l d\",\"\xC4\xA0w or\",\"\xC4\xA0wor ld\"";
    os << "]}}";
    write_text(path, os.str());
}

static void generate_synthetic_nanbeige(const std::string & dir, const SynthSpec & sp, uint32_t seed) {
    ::mkdir(dir.c_str(), 0755);
    std::mt19937 rng(seed);

    // 1. config.json
    std::ostringstream cfg;
    cfg << "{\n"
        << "  \"architectures\": [\"NanbeigeForCausalLM\"],\n"
        << "  \"model_type\": \"nanbeige\",\n"
        << "  \"hidden_size\": " << sp.H << ",\n"
        << "  \"intermediate_size\": " << sp.FF << ",\n"
        << "  \"num_hidden_layers\": " << sp.n_layer_phys << ",\n"
        << "  \"num_loops\": " << sp.num_loops << ",\n"
        << "  \"loop_loss_weights\": [],\n"
        << "  \"skip_loop_final_norm\": " << (sp.skip_loop_final_norm ? "true" : "false") << ",\n"
        << "  \"num_attention_heads\": " << sp.n_head << ",\n"
        << "  \"num_key_value_heads\": " << sp.n_head_kv << ",\n"
        << "  \"head_dim\": " << sp.head_dim << ",\n"
        << "  \"hidden_act\": \"silu\",\n"
        << "  \"max_position_embeddings\": " << sp.max_pos << ",\n"
        << "  \"rms_norm_eps\": " << format_real_json(sp.rms_eps) << ",\n"
        << "  \"rope_theta\": " << format_real_json(sp.rope_theta) << ",\n"
        << "  \"vocab_size\": " << sp.vocab << ",\n"
        << "  \"tie_word_embeddings\": false,\n"
        << "  \"use_cache\": false\n"
        << "}\n";
    write_text(dir + "/config.json", cfg.str());

    // 2. tokenizer.json
    write_synthetic_tokenizer(dir + "/tokenizer.json", sp.vocab);

    // 3. model.tarkh covering ALL 7 trellis codes (t2..t6), plain8, int8row, exact (F32/BF16/F16), shared signs
    TarkhBuilder fb;
    fb.add_int8row("model.embed_tokens.weight", -1, "embedding", sp.vocab, sp.H, 0.75f, rng);
    fb.add_exact_f32("model.norm.weight", -1, "norm", { sp.H }, make_norm_vec(sp.H, rng), "F32");
    fb.add_signs("head.in", -1, sp.H, 64, rng);
    fb.add_plain8("lm_head.weight", -1, "head", sp.vocab_padded, sp.H, 64, "head.in", 1, 1.0f, rng);

    const int q_dim = sp.n_head * sp.head_dim;
    const int kv_dim = sp.n_head_kv * sp.head_dim;

    // Exercise ALL 7 trellis codes across the 2 physical layers x 7 projections = 14 linears (each code used twice!)
    struct LayerCodePlan {
        CodeId q, k, v, o, gate, up, down;
        int rot_out_q, rot_out_k, rot_out_v, rot_out_o, rot_out_g, rot_out_u, rot_out_d;
        const char * attn_norm_dt;
        const char * ffn_norm_dt;
    };
    const LayerCodePlan plans[2] = {
        { CodeId::T2,  CodeId::T2p5, CodeId::T3, CodeId::T3p5, CodeId::T4,   CodeId::T5,   CodeId::T6,
          128, 64, 1, 64, 128, 1, 64, "BF16", "F16" },
        { CodeId::T6,  CodeId::T5,   CodeId::T4, CodeId::T3,   CodeId::T3p5, CodeId::T2p5, CodeId::T2,
          1,   64, 64, 1, 128, 128, 1, "F16", "BF16" },
    };

    for (int l = 0; l < sp.n_layer_phys; ++l) {
        const auto & pl = plans[l % 2];
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const std::string s_attn = "L" + std::to_string(l) + ".in.attn";
        const std::string s_o    = "L" + std::to_string(l) + ".in.o";
        const std::string s_mlp  = "L" + std::to_string(l) + ".in.mlp";
        const std::string s_down = "L" + std::to_string(l) + ".in.down";

        fb.add_signs(s_attn, l, sp.H,  64,  rng);
        fb.add_signs(s_o,    l, q_dim, 128, rng);
        fb.add_signs(s_mlp,  l, sp.H,  64,  rng);
        fb.add_signs(s_down, l, sp.FF, 128, rng);

        fb.add_exact_f32(p + "input_layernorm.weight",          l, "norm", { sp.H }, make_norm_vec(sp.H, rng), pl.attn_norm_dt);
        fb.add_exact_f32(p + "post_attention_layernorm.weight", l, "norm", { sp.H }, make_norm_vec(sp.H, rng), pl.ffn_norm_dt);

        // Weight scales chosen so hidden activations stay well-conditioned across 4 looped layers
        // while keeping Q/K dot products dynamic so RoPE & KV faults cause massive divergence.
        fb.add_packed(p + "self_attn.q_proj.weight", l, "attn_q",   pl.q,    q_dim,  sp.H,  64,  s_attn, pl.rot_out_q, 1.35f, rng);
        fb.add_packed(p + "self_attn.k_proj.weight", l, "attn_k",   pl.k,    kv_dim, sp.H,  64,  s_attn, pl.rot_out_k, 1.35f, rng);
        fb.add_packed(p + "self_attn.v_proj.weight", l, "attn_v",   pl.v,    kv_dim, sp.H,  64,  s_attn, pl.rot_out_v, 0.85f, rng);
        fb.add_packed(p + "self_attn.o_proj.weight", l, "attn_o",   pl.o,    sp.H,   q_dim, 128, s_o,    pl.rot_out_o, 0.65f, rng);
        fb.add_packed(p + "mlp.gate_proj.weight",    l, "mlp_gate", pl.gate, sp.FF,  sp.H,  64,  s_mlp,  pl.rot_out_g, 0.85f, rng);
        fb.add_packed(p + "mlp.up_proj.weight",      l, "mlp_up",   pl.up,   sp.FF,  sp.H,  64,  s_mlp,  pl.rot_out_u, 0.85f, rng);
        fb.add_packed(p + "mlp.down_proj.weight",    l, "mlp_down", pl.down, sp.H,   sp.FF, 128, s_down, pl.rot_out_d, 0.55f, rng);
    }

    fb.write(dir + "/model.tarkh");
}

// ============================================================================
// 3. Independent Pure-FP32 Reference Engine (with Planted-Fault Switches)
// ============================================================================

struct RefFaults {
    bool skip_loop2 = false;
    bool wrong_rope_theta = false;
    bool share_kv_across_loops = false;
    bool interleaved_rope = false;
    bool quantize_v_q4_0 = false;
};

struct RefLayer {
    std::vector<float> attn_norm, ffn_norm;
    std::vector<float> wq, wk, wv, wo, wgate, wup, wdown;
};

class RefNanbeigeFP32 {
public:
    SynthSpec sp;
    std::vector<float> embd, norm, lm_head;
    std::vector<RefLayer> layers;

    void load(const TarkhFile & f, const SynthSpec & spec) {
        sp = spec;
        embd = f.decode_orig_f32("model.embed_tokens.weight");
        norm = f.decode_orig_f32("model.norm.weight");
        lm_head = f.decode_orig_f32("lm_head.weight");
        layers.resize(static_cast<size_t>(sp.n_layer_phys));
        for (int l = 0; l < sp.n_layer_phys; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            auto & ly = layers[static_cast<size_t>(l)];
            ly.attn_norm = f.decode_orig_f32(p + "input_layernorm.weight");
            ly.ffn_norm  = f.decode_orig_f32(p + "post_attention_layernorm.weight");
            ly.wq        = f.decode_orig_f32(p + "self_attn.q_proj.weight");
            ly.wk        = f.decode_orig_f32(p + "self_attn.k_proj.weight");
            ly.wv        = f.decode_orig_f32(p + "self_attn.v_proj.weight");
            ly.wo        = f.decode_orig_f32(p + "self_attn.o_proj.weight");
            ly.wgate     = f.decode_orig_f32(p + "mlp.gate_proj.weight");
            ly.wup       = f.decode_orig_f32(p + "mlp.up_proj.weight");
            ly.wdown     = f.decode_orig_f32(p + "mlp.down_proj.weight");
        }
    }

    static void matvec(const std::vector<float> & W, const float * x, float * y, int N, int K) {
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            const float * wr = W.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
            for (int c = 0; c < K; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
            y[r] = static_cast<float>(acc);
        }
    }

    static void rmsnorm(const float * x, const std::vector<float> & w, float * y, int n, float eps) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[static_cast<size_t>(i)];
    }

    static float silu(float x) { return x / (1.0f + std::exp(-x)); }

    struct RunResult {
        std::vector<std::vector<float>> logits;
        std::vector<std::vector<float>> hiddens;
    };

    RunResult run_sequence(const std::vector<int32_t> & tokens, const RefFaults & faults = {}) const {
        const int T = static_cast<int>(tokens.size());
        const int H = sp.H;
        const int FF = sp.FF;
        const int nh = sp.n_head;
        const int nkv = sp.n_head_kv;
        const int dh = sp.head_dim;
        const int q_dim = nh * dh;
        const int kv_dim = nkv * dh;
        const int gqa = nh / nkv;
        const int eff_loops = faults.skip_loop2 ? 1 : sp.num_loops;
        const int n_virt = sp.n_layer_phys * eff_loops;
        const double theta = faults.wrong_rope_theta ? 10000.0 : static_cast<double>(sp.rope_theta);

        const int half = dh / 2;
        std::vector<double> inv_freq(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i) {
            inv_freq[static_cast<size_t>(i)] = 1.0 / std::pow(theta, (2.0 * i) / static_cast<double>(dh));
        }

        auto apply_rope = [&](float * head, int pos) {
            for (int i = 0; i < half; ++i) {
                const double ang = static_cast<double>(pos) * inv_freq[static_cast<size_t>(i)];
                const float c = static_cast<float>(std::cos(ang));
                const float s = static_cast<float>(std::sin(ang));
                if (faults.interleaved_rope) {
                    const float x0 = head[2 * i + 0], x1 = head[2 * i + 1];
                    head[2 * i + 0] = x0 * c - x1 * s;
                    head[2 * i + 1] = x0 * s + x1 * c;
                } else {
                    const float x0 = head[i], x1 = head[i + half];
                    head[i]        = x0 * c - x1 * s;
                    head[i + half] = x1 * c + x0 * s;
                }
            }
        };

        // Independent KV storage per virtual layer: [n_virt][T][kv_dim]
        std::vector<std::vector<std::vector<float>>> k_cache(
            static_cast<size_t>(n_virt), std::vector<std::vector<float>>(static_cast<size_t>(T), std::vector<float>(static_cast<size_t>(kv_dim), 0.0f)));
        std::vector<std::vector<std::vector<float>>> v_cache(
            static_cast<size_t>(n_virt), std::vector<std::vector<float>>(static_cast<size_t>(T), std::vector<float>(static_cast<size_t>(kv_dim), 0.0f)));

        RunResult out;
        out.logits.resize(static_cast<size_t>(T), std::vector<float>(static_cast<size_t>(sp.vocab)));
        out.hiddens.resize(static_cast<size_t>(T), std::vector<float>(static_cast<size_t>(H)));

        std::vector<float> h(static_cast<size_t>(H)), xn(static_cast<size_t>(H)), tmp(static_cast<size_t>(H));
        std::vector<float> q(static_cast<size_t>(q_dim)), k(static_cast<size_t>(kv_dim)), v(static_cast<size_t>(kv_dim));
        std::vector<float> aout(static_cast<size_t>(q_dim)), fg(static_cast<size_t>(FF)), fu(static_cast<size_t>(FF));

        for (int pos = 0; pos < T; ++pos) {
            const int tid = tokens[static_cast<size_t>(pos)];
            std::memcpy(h.data(), embd.data() + static_cast<size_t>(tid) * static_cast<size_t>(H),
                        static_cast<size_t>(H) * sizeof(float));

            for (int loop = 0; loop < eff_loops; ++loop) {
                for (int l = 0; l < sp.n_layer_phys; ++l) {
                    const int kv_idx = faults.share_kv_across_loops ? l : (loop * sp.n_layer_phys + l);
                    const auto & ly = layers[static_cast<size_t>(l)];

                    rmsnorm(h.data(), ly.attn_norm, xn.data(), H, sp.rms_eps);
                    matvec(ly.wq, xn.data(), q.data(), q_dim, H);
                    matvec(ly.wk, xn.data(), k.data(), kv_dim, H);
                    matvec(ly.wv, xn.data(), v.data(), kv_dim, H);

                    for (int hd = 0; hd < nh; ++hd) apply_rope(q.data() + static_cast<size_t>(hd) * dh, pos);
                    for (int hk = 0; hk < nkv; ++hk) apply_rope(k.data() + static_cast<size_t>(hk) * dh, pos);

                    k_cache[static_cast<size_t>(kv_idx)][static_cast<size_t>(pos)] = k;
                    if (faults.quantize_v_q4_0) {
                        std::vector<float> vq(static_cast<size_t>(kv_dim));
                        for (int hk = 0; hk < nkv; ++hk) {
                            const float * vh = v.data() + static_cast<size_t>(hk) * dh;
                            float * vqh = vq.data() + static_cast<size_t>(hk) * dh;
                            for (int blk = 0; blk < dh / 32; ++blk) {
                                const float * xi = vh + blk * 32;
                                float amax = 0.0f, maxv = 0.0f;
                                for (int j = 0; j < 32; ++j) {
                                    const float av = std::fabs(xi[j]);
                                    if (av > amax) { amax = av; maxv = xi[j]; }
                                }
                                const float d = qc::fp16_to_fp32(qc::fp32_to_fp16(maxv / -8.0f));
                                const float id = (maxv != 0.0f) ? (-8.0f / maxv) : 0.0f;
                                for (int j = 0; j < 32; ++j) {
                                    int q = static_cast<int>(std::lrintf(xi[j] * id)) + 8;
                                    q = std::max(0, std::min(15, q));
                                    vqh[blk * 32 + j] = static_cast<float>(q - 8) * d;
                                }
                            }
                        }
                        v_cache[static_cast<size_t>(kv_idx)][static_cast<size_t>(pos)] = std::move(vq);
                    } else {
                        v_cache[static_cast<size_t>(kv_idx)][static_cast<size_t>(pos)] = v;
                    }

                    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
                    for (int hd = 0; hd < nh; ++hd) {
                        const int hk = hd / gqa;
                        const float * qh = q.data() + static_cast<size_t>(hd) * dh;
                        std::vector<float> scores(static_cast<size_t>(pos + 1));
                        float mx = -1e30f;
                        for (int s = 0; s <= pos; ++s) {
                            const float * ks = k_cache[static_cast<size_t>(kv_idx)][static_cast<size_t>(s)].data() + static_cast<size_t>(hk) * dh;
                            double dot = 0.0;
                            for (int i = 0; i < dh; ++i) dot += static_cast<double>(qh[i]) * static_cast<double>(ks[i]);
                            scores[static_cast<size_t>(s)] = static_cast<float>(dot) * scale;
                            mx = std::max(mx, scores[static_cast<size_t>(s)]);
                        }
                        double se = 0.0;
                        for (int s = 0; s <= pos; ++s) {
                            scores[static_cast<size_t>(s)] = std::exp(scores[static_cast<size_t>(s)] - mx);
                            se += static_cast<double>(scores[static_cast<size_t>(s)]);
                        }
                        float * oh = aout.data() + static_cast<size_t>(hd) * dh;
                        std::fill(oh, oh + dh, 0.0f);
                        for (int s = 0; s <= pos; ++s) {
                            const float w = static_cast<float>(static_cast<double>(scores[static_cast<size_t>(s)]) / se);
                            const float * vs = v_cache[static_cast<size_t>(kv_idx)][static_cast<size_t>(s)].data() + static_cast<size_t>(hk) * dh;
                            for (int i = 0; i < dh; ++i) oh[i] += w * vs[i];
                        }
                    }

                    matvec(ly.wo, aout.data(), tmp.data(), H, q_dim);
                    for (int i = 0; i < H; ++i) h[static_cast<size_t>(i)] += tmp[static_cast<size_t>(i)];

                    rmsnorm(h.data(), ly.ffn_norm, xn.data(), H, sp.rms_eps);
                    matvec(ly.wgate, xn.data(), fg.data(), FF, H);
                    matvec(ly.wup,   xn.data(), fu.data(), FF, H);
                    for (int i = 0; i < FF; ++i) fg[static_cast<size_t>(i)] = silu(fg[static_cast<size_t>(i)]) * fu[static_cast<size_t>(i)];
                    matvec(ly.wdown, fg.data(), tmp.data(), H, FF);
                    for (int i = 0; i < H; ++i) h[static_cast<size_t>(i)] += tmp[static_cast<size_t>(i)];
                }
                if (loop < eff_loops - 1 && !sp.skip_loop_final_norm) {
                    rmsnorm(h.data(), norm, h.data(), H, sp.rms_eps);
                }
            }

            rmsnorm(h.data(), norm, out.hiddens[static_cast<size_t>(pos)].data(), H, sp.rms_eps);
            matvec(lm_head, out.hiddens[static_cast<size_t>(pos)].data(),
                   out.logits[static_cast<size_t>(pos)].data(), sp.vocab, H);
        }
        return out;
    }
};

// ============================================================================
// 4. Error Metrics & Temp-Dir Cleanup Helpers
// ============================================================================

struct DiffMetrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cosine = 1.0;
};

static DiffMetrics compare_vecs(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) throw std::runtime_error("compare_vecs: size mismatch");
    double max_abs = 0.0, diff2 = 0.0, na2 = 0.0, nb2 = 0.0, dot = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const double d = std::abs(va - vb);
        if (d > max_abs) max_abs = d;
        diff2 += d * d;
        na2 += va * va;
        nb2 += vb * vb;
        dot += va * vb;
    }
    DiffMetrics m;
    m.max_abs = max_abs;
    m.rel_l2 = std::sqrt(diff2) / std::max(1e-12, std::sqrt(nb2));
    m.cosine = dot / std::max(1e-12, std::sqrt(na2 * nb2));
    return m;
}

static void rm_rf(const std::string & path) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR * d = ::opendir(path.c_str());
        if (d) {
            while (struct dirent * ent = ::readdir(d)) {
                std::string name(ent->d_name);
                if (name == "." || name == "..") continue;
                rm_rf(path + "/" + name);
            }
            ::closedir(d);
        }
        ::rmdir(path.c_str());
    } else {
        ::unlink(path.c_str());
    }
}

struct TempDirGuard {
    std::string dir;
    explicit TempDirGuard(const std::string & tmpl) {
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char * res = ::mkdtemp(buf.data());
        if (!res) throw std::runtime_error("mkdtemp failed");
        dir = res;
    }
    ~TempDirGuard() { rm_rf(dir); }
};

static void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

} // namespace

int main() {
    TempDirGuard tmp("/tmp/test_nanbeige_tarkh_XXXXXX");
    const std::string model_dir = tmp.dir + "/nanbeige43_synth";
    const std::string spill_dir = tmp.dir + "/kv_spill";
    ::mkdir(spill_dir.c_str(), 0755);

    const SynthSpec sp{};
    generate_synthetic_nanbeige(model_dir, sp, /*seed=*/20260419u);

    const std::vector<int32_t> tokens = { 5, 17, 42, 99, 103, 12, 71, 8, 63, 111, 29, 88 };
    const int T = static_cast<int>(tokens.size());

    // ========================================================================
    // GATE 1: SHA-256 `.tarkh` v1 Load + Config + KV Probe + HF Tokenizer + Tamper Rejection
    // ========================================================================
    {
        qc::ThreadPool pool(4);
        qc::EngineOptions opts;
        opts.max_ctx = 256;

        // Load by folder path with SHA-256 verification enabled
        qc::NanbeigeEngine eng_dir(model_dir, pool, opts, /*verify_hashes=*/true);
        check(eng_dir.tarkh_mode(), "Gate 1: tarkh_mode() must be true");
        const auto & cfg = eng_dir.config();
        check(cfg.n_layer_phys == sp.n_layer_phys, "Gate 1: n_layer_phys mismatch");
        check(cfg.num_loops == sp.num_loops, "Gate 1: num_loops mismatch");
        check(cfg.n_layer == sp.n_layer_phys * sp.num_loops, "Gate 1: logical n_layer mismatch");
        check(cfg.skip_loop_final_norm == sp.skip_loop_final_norm, "Gate 1: skip_loop_final_norm mismatch");
        check(cfg.n_embd == sp.H, "Gate 1: hidden_size mismatch");
        check(cfg.n_ff == sp.FF, "Gate 1: intermediate_size mismatch");
        check(cfg.n_head == sp.n_head, "Gate 1: n_head mismatch");
        check(cfg.n_head_kv == sp.n_head_kv, "Gate 1: n_head_kv mismatch");
        check(cfg.head_dim == sp.head_dim, "Gate 1: head_dim mismatch");
        check(std::abs(cfg.rope_theta - sp.rope_theta) < 1.0f, "Gate 1: rope_theta mismatch");
        check(cfg.n_vocab == sp.vocab, "Gate 1: vocab_size mismatch");

        // Also verify direct file path load
        qc::NanbeigeEngine eng_file(model_dir + "/model.tarkh", pool, opts, /*verify_hashes=*/true);
        check(eng_file.tarkh_mode() && eng_file.config().n_layer == 4, "Gate 1: direct model.tarkh load failed");

        // Verify static probe_tarkh_kv_metadata
        const auto probe = qc::NanbeigeEngine::probe_tarkh_kv_metadata(model_dir);
        check(probe.n_layer_phys == 2 && probe.num_loops == 2 && probe.n_layer == 4 && probe.n_full == 4,
              "Gate 1: probe_tarkh_kv_metadata layer/loop count mismatch");
        check(probe.n_head_kv == sp.n_head_kv && probe.head_dim == sp.head_dim,
              "Gate 1: probe_tarkh_kv_metadata kv head/dim mismatch");
        check(probe.file_bytes > 0 && probe.active_weights_bytes > 0 && probe.active_weights_bytes < probe.file_bytes,
              "Gate 1: probe_tarkh_kv_metadata byte sizes invalid");

        // Verify HF tokenizer.json encode/decode round-trip
        check(eng_dir.has_tokenizer(), "Gate 1: HF tokenizer.json was not loaded");
        const std::string sample = "<|im_start|>hello world<|im_end|>";
        const auto enc = eng_dir.tokenizer().encode(sample);
        check(enc.size() >= 4 && enc.front() == 124 && enc.back() == 125,
              "Gate 1: tokenizer special token encode failed");
        const std::string dec = eng_dir.tokenizer().decode(enc);
        check(dec == sample, "Gate 1: tokenizer round-trip mismatch: got '" + dec + "'");

        // Verify tampered `.tarkh` payload is rejected by SHA-256 verification
        const std::string bad_dir = tmp.dir + "/bad_tarkh";
        ::mkdir(bad_dir.c_str(), 0755);
        write_text(bad_dir + "/config.json", qc::nanbeige_tarkh_detail::read_text_file(model_dir + "/config.json"));
        std::string raw_tarkh = qc::nanbeige_tarkh_detail::read_text_file(model_dir + "/model.tarkh");
        raw_tarkh.back() ^= static_cast<char>(0x01);
        write_text(bad_dir + "/model.tarkh", raw_tarkh);
        bool threw = false;
        try {
            qc::NanbeigeEngine eng_bad(bad_dir, pool, opts, /*verify_hashes=*/true);
            (void)eng_bad;
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "Gate 1: tampered model.tarkh was NOT rejected by SHA-256 verification");

        std::printf("[GATE 1 PASS] SHA-256 load (folder+file) + tamper-reject + probe_kv(%dx%d=%dL, %zu/%zu B) + HF tok round-trip (%zu toks)\n",
                    probe.n_layer_phys, probe.num_loops, probe.n_layer,
                    static_cast<size_t>(probe.active_weights_bytes), static_cast<size_t>(probe.file_bytes),
                    enc.size());
    }

    // Build pure-FP32 reference once from the verified TARKH file
    TarkhFile ref_file;
    ref_file.open(model_dir, /*verify_hashes=*/true);
    RefNanbeigeFP32 ref_model;
    ref_model.load(ref_file, sp);
    const auto ref_out = ref_model.run_sequence(tokens);

    // ========================================================================
    // GATE 2: Sequential vs Pure-FP32 Reference (`max_rel_err < 2e-2`, `min_cos > 0.999`)
    // ========================================================================
    std::vector<std::vector<float>> seq4_logits(static_cast<size_t>(T));
    std::vector<std::vector<float>> seq4_hidden(static_cast<size_t>(T));
    std::vector<std::vector<float>> seq4_taps(static_cast<size_t>(T));
    {
        qc::ThreadPool pool(4);
        qc::EngineOptions opts;
        opts.max_ctx = 256;
        qc::NanbeigeEngine eng(model_dir, pool, opts, /*verify_hashes=*/true);
        eng.set_df2_taps({ 0, 1, 2, 3 }, /*block_input=*/false);

        // Verify DFlash2 drafter Q4_0 tensor synthesis works drop-in on TARKH checkpoints
        eng.ensure_tarkh_drafter_tensors(true, true);
        check(eng.tok_embd_tensor() != nullptr && eng.tok_embd_tensor()->type == qc::TensorType::Q4_0 &&
              static_cast<int>(eng.tok_embd_tensor()->ne[0]) == sp.H &&
              static_cast<int>(eng.tok_embd_tensor()->ne[1]) == sp.vocab,
              "Gate 2: ensure_tarkh_drafter_tensors tok_embd failed");
        check(eng.output_tensor() != nullptr && eng.output_tensor()->type == qc::TensorType::Q4_0 &&
              static_cast<int>(eng.output_tensor()->ne[0]) == sp.H &&
              static_cast<int>(eng.output_tensor()->ne[1]) == sp.vocab,
              "Gate 2: ensure_tarkh_drafter_tensors output failed");

        double worst_rel_logits = 0.0, min_cos_logits = 1.0, worst_abs_logits = 0.0;
        double worst_rel_hidden = 0.0, min_cos_hidden = 1.0;

        for (int t = 0; t < T; ++t) {
            eng.forward_token(tokens[static_cast<size_t>(t)], /*compute_logits=*/true);
            seq4_logits[static_cast<size_t>(t)] = eng.logits();
            seq4_hidden[static_cast<size_t>(t)] = eng.last_hidden();
            seq4_taps[static_cast<size_t>(t)]   = eng.batch_taps();
            check(static_cast<int>(eng.batch_taps().size()) == 4 * sp.H, "Gate 2: df2 tap size mismatch");

            const auto ml = compare_vecs(eng.logits(), ref_out.logits[static_cast<size_t>(t)]);
            const auto mh = compare_vecs(eng.last_hidden(), ref_out.hiddens[static_cast<size_t>(t)]);
            worst_rel_logits = std::max(worst_rel_logits, ml.rel_l2);
            worst_abs_logits = std::max(worst_abs_logits, ml.max_abs);
            min_cos_logits   = std::min(min_cos_logits, ml.cosine);
            worst_rel_hidden = std::max(worst_rel_hidden, mh.rel_l2);
            min_cos_hidden   = std::min(min_cos_hidden, mh.cosine);
        }

        check(worst_rel_logits < 2e-2, "Gate 2: logits max_rel_err >= 2e-2");
        check(min_cos_logits > 0.999, "Gate 2: logits min_cos <= 0.999");
        check(worst_rel_hidden < 2e-2, "Gate 2: hidden max_rel_err >= 2e-2");
        check(min_cos_hidden > 0.999, "Gate 2: hidden min_cos <= 0.999");

        std::printf("[GATE 2 PASS] Seq vs FP32 ref (num_loops=2, t2..t6+plain8+int8row): logits max_rel=%.6f min_cos=%.6f max_abs=%.6f | hidden max_rel=%.6f min_cos=%.6f\n",
                    worst_rel_logits, min_cos_logits, worst_abs_logits, worst_rel_hidden, min_cos_hidden);
    }

    // ========================================================================
    // GATE 3: Batched Prefill/Verify (`step_batch` + Loop-0/Loop-1 split verify) vs Sequential (< 1e-4)
    // ========================================================================
    std::vector<std::vector<float>> batch4_logits(static_cast<size_t>(T));
    {
        qc::ThreadPool pool(4);
        qc::EngineOptions opts;
        opts.max_ctx = 256;
        qc::NanbeigeEngine eng(model_dir, pool, opts, /*verify_hashes=*/false);
        eng.set_df2_taps({ 0, 1, 2, 3 }, /*block_input=*/false);

        // 3a. Full batched step_batch
        eng.step_batch(tokens.data(), T, /*logits_from=*/0);
        double max_abs_full_l = 0.0, max_abs_full_h = 0.0, max_abs_taps = 0.0;
        for (int t = 0; t < T; ++t) {
            batch4_logits[static_cast<size_t>(t)] = eng.batch_logits()[static_cast<size_t>(t)];
            max_abs_full_l = std::max(max_abs_full_l, compare_vecs(eng.batch_logits()[static_cast<size_t>(t)], seq4_logits[static_cast<size_t>(t)]).max_abs);
            max_abs_full_h = std::max(max_abs_full_h, compare_vecs(eng.batch_hidden()[static_cast<size_t>(t)], seq4_hidden[static_cast<size_t>(t)]).max_abs);
            const size_t tap_stride = static_cast<size_t>(4 * sp.H);
            std::vector<float> bt(eng.batch_taps().begin() + static_cast<ptrdiff_t>(static_cast<size_t>(t) * tap_stride),
                                  eng.batch_taps().begin() + static_cast<ptrdiff_t>(static_cast<size_t>(t + 1) * tap_stride));
            max_abs_taps = std::max(max_abs_taps, compare_vecs(bt, seq4_taps[static_cast<size_t>(t)]).max_abs);
        }

        // 3b. Split prefill(8) + verify batch(3) + single decode(1)
        eng.reset();
        eng.step_batch(tokens.data(), 8, /*logits_from=*/7);
        double max_abs_split = compare_vecs(eng.logits(), seq4_logits[7]).max_abs;
        eng.step_batch(tokens.data() + 8, 3, /*logits_from=*/0);
        for (int k = 0; k < 3; ++k) {
            max_abs_split = std::max(max_abs_split, compare_vecs(eng.batch_logits()[static_cast<size_t>(k)], seq4_logits[static_cast<size_t>(8 + k)]).max_abs);
        }
        eng.forward_token(tokens[11], true);
        max_abs_split = std::max(max_abs_split, compare_vecs(eng.logits(), seq4_logits[11]).max_abs);

        // 3c. Loop-0 early-exit + verify_from_loop1_batch (prefill 8, then 4 tokens via loop0 + loop1 verify)
        eng.reset();
        eng.step_batch(tokens.data(), 8, /*logits_from=*/8);
        std::vector<float> h0_batch(static_cast<size_t>(4 * sp.H));
        for (int k = 0; k < 4; ++k) {
            (void)eng.step_loop0_only(tokens[static_cast<size_t>(8 + k)], 8 + k,
                                      h0_batch.data() + static_cast<size_t>(k * sp.H), /*predict_draft=*/true);
        }
        eng.verify_from_loop1_batch(h0_batch.data(), 4);
        double max_abs_loop1 = 0.0;
        for (int k = 0; k < 4; ++k) {
            max_abs_loop1 = std::max(max_abs_loop1, compare_vecs(eng.batch_logits()[static_cast<size_t>(k)], seq4_logits[static_cast<size_t>(8 + k)]).max_abs);
        }

        check(max_abs_full_l < 1e-4, "Gate 3: full step_batch logits diff >= 1e-4");
        check(max_abs_full_h < 1e-4, "Gate 3: full step_batch hidden diff >= 1e-4");
        check(max_abs_taps < 1e-4,   "Gate 3: full step_batch df2 taps diff >= 1e-4");
        check(max_abs_split < 1e-4,  "Gate 3: split prefill+verify+decode diff >= 1e-4");
        check(max_abs_loop1 < 1e-4,  "Gate 3: loop0+verify_from_loop1_batch diff >= 1e-4");

        std::printf("[GATE 3 PASS] Batched vs Seq: full_logits=%.3e full_hidden=%.3e df2_taps=%.3e split_verify=%.3e loop1_verify=%.3e\n",
                    max_abs_full_l, max_abs_full_h, max_abs_taps, max_abs_split, max_abs_loop1);
    }

    // ========================================================================
    // GATE 4: 1T vs 4T Bit-Exact Determinism (`max_abs_diff == 0.0f`)
    // ========================================================================
    {
        qc::ThreadPool pool1(1);
        qc::EngineOptions opts;
        opts.max_ctx = 256;
        qc::NanbeigeEngine eng1(model_dir, pool1, opts, /*verify_hashes=*/false);

        double max_diff_seq = 0.0;
        for (int t = 0; t < T; ++t) {
            eng1.forward_token(tokens[static_cast<size_t>(t)], true);
            max_diff_seq = std::max(max_diff_seq, compare_vecs(eng1.logits(), seq4_logits[static_cast<size_t>(t)]).max_abs);
        }

        eng1.reset();
        eng1.step_batch(tokens.data(), T, /*logits_from=*/0);
        double max_diff_batch = 0.0;
        for (int t = 0; t < T; ++t) {
            max_diff_batch = std::max(max_diff_batch, compare_vecs(eng1.batch_logits()[static_cast<size_t>(t)], batch4_logits[static_cast<size_t>(t)]).max_abs);
        }

        check(max_diff_seq == 0.0, "Gate 4: 1T vs 4T sequential NOT bit-exact");
        check(max_diff_batch == 0.0, "Gate 4: 1T vs 4T batched NOT bit-exact");

        std::printf("[GATE 4 PASS] 1T vs 4T determinism: seq max_abs_diff=%.1f | batch max_abs_diff=%.1f\n",
                    max_diff_seq, max_diff_batch);
    }

    // ========================================================================
    // GATE 5: Planted-Fault Guards
    // ========================================================================
    {
        auto eval_fault = [&](const RefFaults & flt) -> std::pair<double, double> {
            const auto fout = ref_model.run_sequence(tokens, flt);
            double max_rel = 0.0, min_cos = 1.0;
            for (int t = 0; t < T; ++t) {
                const auto m = compare_vecs(seq4_logits[static_cast<size_t>(t)], fout.logits[static_cast<size_t>(t)]);
                max_rel = std::max(max_rel, m.rel_l2);
                min_cos = std::min(min_cos, m.cosine);
            }
            return { max_rel, min_cos };
        };

        RefFaults f_no_loop2; f_no_loop2.skip_loop2 = true;
        const auto [rel_nl2, cos_nl2] = eval_fault(f_no_loop2);
        check(rel_nl2 > 0.15 && cos_nl2 < 0.98, "Gate 5a: skipping loop 2 did not trigger strong divergence");

        RefFaults f_theta; f_theta.wrong_rope_theta = true;
        const auto [rel_th, cos_th] = eval_fault(f_theta);
        check(rel_th > 0.05, "Gate 5b: wrong rope_theta (1e4 vs 1.2e8) did not trigger divergence");

        RefFaults f_share_kv; f_share_kv.share_kv_across_loops = true;
        const auto [rel_kv, cos_kv] = eval_fault(f_share_kv);
        check(rel_kv > 0.10 && cos_kv < 0.99, "Gate 5c: shared KV across loop 1 & loop 2 did not trigger divergence");

        RefFaults f_inter; f_inter.interleaved_rope = true;
        const auto [rel_ir, cos_ir] = eval_fault(f_inter);
        check(rel_ir > 0.05, "Gate 5d: interleaved vs split-half RoPE did not trigger divergence");

        std::printf("[GATE 5 PASS] Planted faults caught: skip_loop2(rel=%.4f,cos=%.4f) | wrong_theta(rel=%.4f,cos=%.4f) | shared_kv(rel=%.4f,cos=%.4f) | interleaved_rope(rel=%.4f,cos=%.4f)\n",
                    rel_nl2, cos_nl2, rel_th, cos_th, rel_kv, cos_kv, rel_ir, cos_ir);
    }

    // ========================================================================
    // GATE 6: `K8V4` KV Parity + `truncate_kv` Rollback (< 1e-4) + `PagedKvStore` Parity
    // ========================================================================
    {
        qc::ThreadPool pool(4);

        // 6a. K8V4 KV cache (sequential vs FP32 ref, batched vs sequential, and RAM savings vs Q8_0)
        qc::EngineOptions opts_q8;
        opts_q8.max_ctx = 256;
        opts_q8.kv_k8v4 = false;
        qc::NanbeigeEngine eng_q8(model_dir, pool, opts_q8, /*verify_hashes=*/false);

        qc::EngineOptions opts_k8v4;
        opts_k8v4.max_ctx = 256;
        opts_k8v4.kv_k8v4 = true;
        qc::NanbeigeEngine eng_k8v4(model_dir, pool, opts_k8v4, /*verify_hashes=*/false);
        check(eng_k8v4.kv_k8v4_enabled(), "Gate 6a: kv_k8v4_enabled() must be true");
        const size_t expect_k8v4_bytes =
            static_cast<size_t>(sp.n_layer_phys * sp.num_loops) *
            static_cast<size_t>(opts_k8v4.max_ctx) *
            static_cast<size_t>(sp.n_head_kv) *
            static_cast<size_t>(sp.head_dim / 32) *
            (sizeof(qc::BlockQ8_0) + sizeof(qc::BlockQ4_0));
        check(eng_k8v4.kv_ram_bytes() == expect_k8v4_bytes, "Gate 6a: K8V4 kv_ram_bytes exact formula mismatch");
        check(eng_k8v4.kv_ram_bytes() < eng_q8.kv_ram_bytes(), "Gate 6a: K8V4 must use strictly less RAM than Q8_0 KV");

        RefFaults k8v4_ref_cfg;
        k8v4_ref_cfg.quantize_v_q4_0 = true;
        const auto ref_k8v4 = ref_model.run_sequence(tokens, k8v4_ref_cfg);

        std::vector<std::vector<float>> k8v4_seq(static_cast<size_t>(T));
        double k8v4_vs_ref_rel = 0.0, k8v4_vs_ref_cos = 1.0;
        double k8v4_vs_q4ref_rel = 0.0, k8v4_vs_q4ref_cos = 1.0;
        for (int t = 0; t < T; ++t) {
            eng_k8v4.forward_token(tokens[static_cast<size_t>(t)], true);
            k8v4_seq[static_cast<size_t>(t)] = eng_k8v4.logits();
            const auto mr = compare_vecs(eng_k8v4.logits(), ref_out.logits[static_cast<size_t>(t)]);
            const auto mq4 = compare_vecs(eng_k8v4.logits(), ref_k8v4.logits[static_cast<size_t>(t)]);
            k8v4_vs_ref_rel   = std::max(k8v4_vs_ref_rel, mr.rel_l2);
            k8v4_vs_ref_cos   = std::min(k8v4_vs_ref_cos, mr.cosine);
            k8v4_vs_q4ref_rel = std::max(k8v4_vs_q4ref_rel, mq4.rel_l2);
            k8v4_vs_q4ref_cos = std::min(k8v4_vs_q4ref_cos, mq4.cosine);
        }
        eng_k8v4.reset();
        eng_k8v4.step_batch(tokens.data(), T, /*logits_from=*/0);
        double k8v4_batch_vs_seq = 0.0;
        for (int t = 0; t < T; ++t) {
            k8v4_batch_vs_seq = std::max(k8v4_batch_vs_seq, compare_vecs(eng_k8v4.batch_logits()[static_cast<size_t>(t)], k8v4_seq[static_cast<size_t>(t)]).max_abs);
        }
        check(k8v4_vs_q4ref_rel < 8e-2 && k8v4_vs_q4ref_cos > 0.997,
              "Gate 6a: K8V4 parity vs Q4_0-V FP32 ref degraded (rel=" + std::to_string(k8v4_vs_q4ref_rel) +
              ", cos=" + std::to_string(k8v4_vs_q4ref_cos) + ")");
        check(k8v4_vs_ref_cos > 0.995, "Gate 6a: K8V4 cosine vs full FP32 ref < 0.995");
        check(k8v4_batch_vs_seq < 1e-4, "Gate 6a: K8V4 batched vs sequential diff >= 1e-4");

        // 6b. `truncate_kv` + `restore_batch_step` speculative rollback parity (< 1e-4)
        eng_q8.reset();
        eng_q8.step_batch(tokens.data(), 6, /*logits_from=*/5);
        // Feed 4 bogus speculative draft tokens (pos 6..9), then roll back to pos 6
        const int32_t bogus[4] = { 123, 122, 121, 120 };
        eng_q8.step_batch(bogus, 4, /*logits_from=*/0);
        check(eng_q8.pos() == 10, "Gate 6b: expected pos=10 after speculative draft");
        eng_q8.truncate_kv(6);
        check(eng_q8.pos() == 6, "Gate 6b: expected pos=6 after truncate_kv(6)");
        // Now feed remaining real tokens [6..11]: first 3 via step_batch (simulate accept 2 -> restore_batch_step(1)), then rest
        const int32_t mixed[3] = { tokens[6], tokens[7], 119 };
        eng_q8.step_batch(mixed, 3, /*logits_from=*/0);
        eng_q8.restore_batch_step(1); // keeps tokens[6] (idx 0) and tokens[7] (idx 1) -> pos = 8
        check(eng_q8.pos() == 8, "Gate 6b: expected pos=8 after restore_batch_step(1)");
        double rollback_max_abs = 0.0;
        for (int t = 8; t < T; ++t) {
            eng_q8.forward_token(tokens[static_cast<size_t>(t)], true);
            rollback_max_abs = std::max(rollback_max_abs, compare_vecs(eng_q8.logits(), seq4_logits[static_cast<size_t>(t)]).max_abs);
        }
        check(rollback_max_abs < 1e-4, "Gate 6b: truncate_kv/restore_batch_step rollback diff >= 1e-4");

        // 6c. PagedKvStore parity (sequential + batched + rollback vs RAM Q8_0 KV)
        qc::EngineOptions opts_paged;
        opts_paged.max_ctx = 256;
        opts_paged.kv_spill_dir = spill_dir;
        opts_paged.kv_ram_hot_tokens = 256;
        qc::NanbeigeEngine eng_paged(model_dir, pool, opts_paged, /*verify_hashes=*/false);
        check(eng_paged.paged_kv_enabled(), "Gate 6c: paged_kv_enabled() must be true");

        double paged_seq_diff = 0.0;
        for (int t = 0; t < T; ++t) {
            eng_paged.forward_token(tokens[static_cast<size_t>(t)], true);
            paged_seq_diff = std::max(paged_seq_diff, compare_vecs(eng_paged.logits(), seq4_logits[static_cast<size_t>(t)]).max_abs);
        }
        eng_paged.reset();
        eng_paged.step_batch(tokens.data(), T, /*logits_from=*/0);
        double paged_batch_diff = 0.0;
        for (int t = 0; t < T; ++t) {
            paged_batch_diff = std::max(paged_batch_diff, compare_vecs(eng_paged.batch_logits()[static_cast<size_t>(t)], seq4_logits[static_cast<size_t>(t)]).max_abs);
        }
        // Rollback under PagedKvStore
        eng_paged.truncate_kv(6);
        double paged_rb_diff = 0.0;
        for (int t = 6; t < T; ++t) {
            eng_paged.forward_token(tokens[static_cast<size_t>(t)], true);
            paged_rb_diff = std::max(paged_rb_diff, compare_vecs(eng_paged.logits(), seq4_logits[static_cast<size_t>(t)]).max_abs);
        }
        check(paged_seq_diff < 1e-4,   "Gate 6c: PagedKvStore seq vs RAM diff >= 1e-4");
        check(paged_batch_diff < 1e-4, "Gate 6c: PagedKvStore batch vs RAM diff >= 1e-4");
        check(paged_rb_diff < 1e-4,    "Gate 6c: PagedKvStore rollback diff >= 1e-4");

        std::printf("[GATE 6 PASS] K8V4(q4ref_rel=%.6f,q4ref_cos=%.6f,fp32_cos=%.6f,b_vs_s=%.3e,ram=%zu<%zuB) | rollback(max_abs=%.3e) | PagedKV(seq=%.3e,batch=%.3e,rb=%.3e)\n",
                    k8v4_vs_q4ref_rel, k8v4_vs_q4ref_cos, k8v4_vs_ref_cos, k8v4_batch_vs_seq,
                    eng_k8v4.kv_ram_bytes(), eng_q8.kv_ram_bytes(),
                    rollback_max_abs, paged_seq_diff, paged_batch_diff, paged_rb_diff);
    }

    // ========================================================================
    // GATE 7: Lazy KV Growth + TARKH-MFlashKV-Edge v2 (K8V4 & Q8_0 0-ULP, Block-16,
    //         Cross-Mode .kvcache, Tree Verify) + release_tarkh_mtp_out()
    // ========================================================================
    {
        qc::ThreadPool pool(4);
        const std::string slot_path = model_dir + "/nb_cross_mode.kvcache";

        // 7a. Lazy geometric KV growth (MFlashKV starts at 8192 -> 16384; Full-RAM starts at 2048 -> 4096) + release_tarkh_mtp_out()
        {
            ::setenv("QUANTA_MFLASH_KV", "1", 1);
            qc::EngineOptions om;
            om.max_ctx = 16384;
            om.kv_k8v4 = true;
            om.kv_binkv_q4 = true;
            om.kv_sparse_k = 64;
            qc::NanbeigeEngine em(model_dir, pool, om, false);
            check(em.mflash_kv_enabled(), "Gate 7a: MFlashKV must be enabled");
            check(em.kv_cap_ctx() == 8192, "Gate 7a: MFlashKV initial kv_cap_ctx must be 8192");
            em.ensure_tarkh_drafter_tensors(true, true);
            check(em.output_tensor() != nullptr, "Gate 7a: output_tensor must be allocated");
            em.release_tarkh_mtp_out();
            check(em.output_tensor() == nullptr, "Gate 7a: release_tarkh_mtp_out() must clear output_tensor");
            check(em.tok_embd_tensor() != nullptr, "Gate 7a: tok_embd_tensor must remain alive");
            em.seed_kv_bench_pos(9000);
            check(em.kv_cap_ctx() == 16384, "Gate 7a: MFlashKV must lazily grow 8192 -> 16384");

            ::setenv("QUANTA_MFLASH_KV", "0", 1);
            qc::EngineOptions oram;
            oram.max_ctx = 16384;
            oram.kv_k8v4 = true;
            oram.kv_binkv_q4 = true;
            qc::NanbeigeEngine er(model_dir, pool, oram, false);
            check(!er.mflash_kv_enabled(), "Gate 7a: Full-RAM must disable MFlashKV");
            check(er.kv_cap_ctx() == 2048, "Gate 7a: Full-RAM initial kv_cap_ctx must be 2048");
            er.seed_kv_bench_pos(2500);
            check(er.kv_cap_ctx() == 4096, "Gate 7a: Full-RAM must lazily grow 2048 -> 4096");
            ::unsetenv("QUANTA_MFLASH_KV");
        }

        // 7b. MFlashKV 0-ULP Parity on BOTH K8V4 and Q8_0 (640-tok prefill + 8 decode + tree verify + cross-mode .kvcache)
        std::vector<int32_t> p640(640);
        for (int i = 0; i < 640; ++i) p640[static_cast<size_t>(i)] = static_cast<int32_t>((i * 31 + 5) % sp.vocab);
        std::vector<int32_t> dec8(8);
        for (int i = 0; i < 8; ++i) dec8[static_cast<size_t>(i)] = static_cast<int32_t>((i * 17 + 9) % sp.vocab);

        double worst_fresh_k8v4 = 0.0, worst_restore_k8v4 = 0.0, worst_blk16_k8v4 = 0.0, worst_tree_k8v4 = 0.0;
        double worst_fresh_q8 = 0.0;
        for (int mode = 0; mode < 2; ++mode) {
            const bool use_k8v4 = (mode == 0);
            ::setenv("QUANTA_MFLASH_BLK_SELECT", "0", 1);
            ::setenv("QUANTA_MFLASH_KV", "0", 1);
            qc::EngineOptions o_ram;
            o_ram.max_ctx = 1024;
            o_ram.kv_k8v4 = use_k8v4;
            o_ram.kv_binkv_q4 = true;
            o_ram.kv_sparse_k = 64;
            qc::NanbeigeEngine e_ram(model_dir, pool, o_ram, false);
            e_ram.prefill(p640);
            check(e_ram.save_slot(slot_path, p640), "Gate 7b: Full-RAM save_slot failed");
            std::vector<std::vector<float>> ram_lg;
            ram_lg.push_back(e_ram.logits());
            for (int32_t tok : dec8) {
                e_ram.forward_token(tok, true);
                ram_lg.push_back(e_ram.logits());
            }
            // Tree verify check on Full-RAM
            const int32_t tree_toks[4] = { 11, 22, 33, 44 };
            const int tree_pars[4] = { -1, 0, 0, 1 };
            const int acc_nodes[3] = { 0, 1, 3 };
            e_ram.begin_spec_verify_tree(4, tree_pars);
            e_ram.step_batch(tree_toks, 4, 0);
            const auto ram_tree_l = e_ram.batch_logits();
            e_ram.commit_spec_verify_path(acc_nodes, 3);
            e_ram.forward_token(55, true);
            const auto ram_after_tree = e_ram.logits();

            ::setenv("QUANTA_MFLASH_KV", "1", 1);
            qc::EngineOptions o_mf = o_ram;
            o_mf.kv_mflash = true;
            o_mf.kv_mflash_hot_blocks = 16; // 256 hot tok < 640 -> forces disk spill + cold pread!
            qc::NanbeigeEngine e_mf(model_dir, pool, o_mf, false);
            check(e_mf.mflash_kv_enabled() && e_mf.mflash_kv_store().hot_blocks() == 16,
                  "Gate 7b: MFlashKV not enabled with hot_blocks=16");
            e_mf.prefill(p640);
            double fresh_d = compare_vecs(e_mf.logits(), ram_lg[0]).max_abs;
            for (size_t i = 0; i < dec8.size(); ++i) {
                e_mf.forward_token(dec8[i], true);
                fresh_d = std::max(fresh_d, compare_vecs(e_mf.logits(), ram_lg[i + 1]).max_abs);
            }
            check(e_mf.kv_spill_bytes() > 0 && e_mf.mflash_kv_store().stats().pread_bytes > 0,
                  "Gate 7b: expected real disk spill & cold pread");

            // Tree verify on MFlashKV
            e_mf.begin_spec_verify_tree(4, tree_pars);
            e_mf.step_batch(tree_toks, 4, 0);
            double tree_d = 0.0;
            for (int k = 0; k < 4; ++k) {
                tree_d = std::max(tree_d, compare_vecs(e_mf.batch_logits()[static_cast<size_t>(k)], ram_tree_l[static_cast<size_t>(k)]).max_abs);
            }
            e_mf.commit_spec_verify_path(acc_nodes, 3);
            e_mf.forward_token(55, true);
            tree_d = std::max(tree_d, compare_vecs(e_mf.logits(), ram_after_tree).max_abs);

            if (use_k8v4) {
                worst_fresh_k8v4 = fresh_d;
                worst_tree_k8v4 = tree_d;

                // Cross-mode .kvcache restore: Full-RAM -> MFlashKV (hot_blocks=16)
                std::vector<int32_t> r_ids;
                check(e_mf.restore_slot(slot_path, r_ids) && r_ids == p640, "Gate 7b: cross-mode restore_slot failed");
                double rest_d = compare_vecs(e_mf.logits(), ram_lg[0]).max_abs;
                for (size_t i = 0; i < dec8.size(); ++i) {
                    e_mf.forward_token(dec8[i], true);
                    rest_d = std::max(rest_d, compare_vecs(e_mf.logits(), ram_lg[i + 1]).max_abs);
                }
                worst_restore_k8v4 = rest_d;

                // Block-16 ON: Pure-RAM (hot_blocks=64, 0 spill, !spill_file_open) vs Disk-Spill (hot_blocks=16)
                ::setenv("QUANTA_MFLASH_BLK_SELECT", "1", 1);
                qc::EngineOptions o_pure = o_ram;
                o_pure.kv_mflash = true;
                o_pure.kv_mflash_hot_blocks = 64;
                qc::NanbeigeEngine e_pure(model_dir, pool, o_pure, false);
                e_pure.prefill(p640);
                std::vector<std::vector<float>> pure_lg;
                pure_lg.push_back(e_pure.logits());
                for (int32_t tok : dec8) {
                    e_pure.forward_token(tok, true);
                    pure_lg.push_back(e_pure.logits());
                }
                check(e_pure.kv_spill_bytes() == 0 && !e_pure.mflash_kv_store().spill_file_open(),
                      "Gate 7b: Pure-RAM MFlashKV must not open spill file");

                qc::NanbeigeEngine e_b16(model_dir, pool, o_mf, false);
                e_b16.prefill(p640);
                double b16_d = compare_vecs(e_b16.logits(), pure_lg[0]).max_abs;
                for (size_t i = 0; i < dec8.size(); ++i) {
                    e_b16.forward_token(dec8[i], true);
                    b16_d = std::max(b16_d, compare_vecs(e_b16.logits(), pure_lg[i + 1]).max_abs);
                }
                check(e_b16.kv_spill_bytes() > 0, "Gate 7b: Block-16 disk spill engine must spill");
                worst_blk16_k8v4 = b16_d;
            } else {
                worst_fresh_q8 = fresh_d;
            }
        }
        ::unsetenv("QUANTA_MFLASH_KV");
        ::unsetenv("QUANTA_MFLASH_BLK_SELECT");
        ::unlink(slot_path.c_str());

        check(worst_fresh_k8v4 == 0.0,   "Gate 7b: K8V4 MFlashKV fresh NOT 0-ULP");
        check(worst_restore_k8v4 == 0.0, "Gate 7b: K8V4 MFlashKV cross-mode restore NOT 0-ULP");
        check(worst_blk16_k8v4 == 0.0,   "Gate 7b: K8V4 MFlashKV Block-16 spill NOT 0-ULP");
        check(worst_tree_k8v4 == 0.0,    "Gate 7b: K8V4 MFlashKV tree verify NOT 0-ULP");
        check(worst_fresh_q8 == 0.0,     "Gate 7b: Q8_0 MFlashKV fresh NOT 0-ULP");

        std::printf("[GATE 7 PASS] LazyKV(8K->16K,2K->4K) + release_tarkh_mtp_out() + MFlashKV-Edge v2(K8V4 fresh=%.2e rest=%.2e blk16=%.2e tree=%.2e | Q8_0=%.2e, 0-ULP; pure_spill_fd=0)\n",
                    worst_fresh_k8v4, worst_restore_k8v4, worst_blk16_k8v4, worst_tree_k8v4, worst_fresh_q8);
    }

    std::printf("\nALL 7 GATES PASSED — Nanbeige4.3-3B TARKH v1 native runtime verified!\n");
    return 0;
}
