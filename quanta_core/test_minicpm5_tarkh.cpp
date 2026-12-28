// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// Standalone 6-Gate Unit + Numerical Parity Test for Native TARKH v1 Loading of
// openbmb/MiniCPM5-15B-A2.5B (`minicpm5_moe`).
//
// Builds compact spec-compliant TARKH v1 synthetic `minicpm5_moe` checkpoints in /tmp covering:
//   - All 7 TARKH trellis codes (t2, t2p5, t3, t3p5, t4, t5, t6) + plain8 + int8row + exact (F32/BF16) + signs
//   - Layer 0 Dense SwiGLU (`first_k_dense_replace=1`) + Layer 1 MoE (`8E` top-2 + 1 shared expert)
//   - BOTH fused split-half `.gate_up` + `.down` AND separate `.{gate,up,down}_proj.weight` expert layouts
//   - Gated Attention (`use_gated_attention=true`: per-head interleaved `q_proj` [Q, gate] + `sigmoid(gate)`)
//   - Exact `MiniCPM5MoeTopkRouter`: sigmoid + `e_score_correction_bias` + unbiased top-K + norm + `routed_scaling_factor=3.66`
//   - Padded `plain8` `lm_head.weight` (`N=144 > vocab_size=128`) + HF `minicpm5` `tokenizer.json` round-trip
//
// Verification Gates:
//   GATE 1: SHA-256 `.tarkh` v1 load + `probe_tarkh_kv_metadata` + HF `minicpm5` tokenizer round-trip
//   GATE 2: Sequential vs pure-FP32 reference (`max_rel_err < 2e-2`, `min_cos > 0.999`) across dense L0 + MoE L1 (fused + separate)
//   GATE 3: Batched prefill & verify vs sequential (`max_abs_diff < 1e-4`)
//   GATE 4: 1T vs 4T bit-exact determinism (`max_abs_diff == 0.0`) on sequential & batched
//   GATE 5: Planted-fault guards (omitting `e_score_correction_bias`, omitting `routed_scaling_factor`, omitting gated attention sigmoid)
//   GATE 6: `K8V4` KV parity + `truncate_kv` O(1) rollback (`< 1e-4`) + `PagedKvStore` hot RAM & cold Q4 NAND spill parity

#include "minicpm5.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    std::string sign_in;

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
            throw std::runtime_error("TarkhBuilder: unsupported exact float dtype " + dtype);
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
// 2. Synthetic MiniCPM5-MoE Generator (Fused + Separate Expert Layouts)
// ============================================================================

struct SynthSpec {
    int n_layer = 2; // L0 dense + L1 MoE
    int first_k_dense_replace = 1;
    int hidden_size = 64;
    int intermediate_size = 128;
    int num_attention_heads = 8;
    int num_key_value_heads = 2;
    int head_dim = 32; // q_dim = 256, kv_dim = 64, gqa_ratio = 4
    float rope_theta = 5000000.0f;
    float rms_norm_eps = 1e-6f;
    int n_routed_experts = 8;
    int num_experts_per_tok = 2;
    int n_shared_experts = 1;
    int moe_intermediate_size = 64;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 3.66f;
    bool use_gated_attention = true;
    int vocab_size = 128;
    int lm_head_rows = 144; // padded > vocab_size!
    int max_position_embeddings = 524288;
};

static void write_text_file(const std::string & path, const std::string & content) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("cannot write " + path);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

static void write_synth_config_json(const std::string & dir, const SynthSpec & sp) {
    std::ostringstream ss;
    ss << "{\n"
       << "  \"architectures\": [\"MiniCPM5MoeForCausalLM\"],\n"
       << "  \"model_type\": \"minicpm5_moe\",\n"
       << "  \"hidden_size\": " << sp.hidden_size << ",\n"
       << "  \"intermediate_size\": " << sp.intermediate_size << ",\n"
       << "  \"num_hidden_layers\": " << sp.n_layer << ",\n"
       << "  \"num_attention_heads\": " << sp.num_attention_heads << ",\n"
       << "  \"num_key_value_heads\": " << sp.num_key_value_heads << ",\n"
       << "  \"head_dim\": " << sp.head_dim << ",\n"
       << "  \"rope_theta\": " << sp.rope_theta << ",\n"
       << "  \"rms_norm_eps\": " << sp.rms_norm_eps << ",\n"
       << "  \"first_k_dense_replace\": " << sp.first_k_dense_replace << ",\n"
       << "  \"n_routed_experts\": " << sp.n_routed_experts << ",\n"
       << "  \"num_experts_per_tok\": " << sp.num_experts_per_tok << ",\n"
       << "  \"n_shared_experts\": " << sp.n_shared_experts << ",\n"
       << "  \"moe_intermediate_size\": " << sp.moe_intermediate_size << ",\n"
       << "  \"n_group\": 1,\n"
       << "  \"topk_group\": 1,\n"
       << "  \"norm_topk_prob\": " << (sp.norm_topk_prob ? "true" : "false") << ",\n"
       << "  \"routed_scaling_factor\": " << sp.routed_scaling_factor << ",\n"
       << "  \"scoring_func\": \"sigmoid\",\n"
       << "  \"use_gated_attention\": " << (sp.use_gated_attention ? "true" : "false") << ",\n"
       << "  \"vocab_size\": " << sp.vocab_size << ",\n"
       << "  \"max_position_embeddings\": " << sp.max_position_embeddings << ",\n"
       << "  \"tie_word_embeddings\": false\n"
       << "}\n";
    write_text_file(dir + "/config.json", ss.str());
}

static void write_synth_tokenizer_json(const std::string & dir, const SynthSpec & sp) {
    // Byte-level BPE tokenizer covering printable ASCII + multi-char merges + MiniCPM5 special tokens
    std::ostringstream ss;
    ss << "{\n  \"version\": \"1.0\",\n  \"added_tokens\": [\n"
       << "    {\"id\": 120, \"content\": \"<|im_start|>\", \"special\": true},\n"
       << "    {\"id\": 121, \"content\": \"<|im_end|>\", \"special\": true},\n"
       << "    {\"id\": 122, \"content\": \"<think>\", \"special\": true},\n"
       << "    {\"id\": 123, \"content\": \"</think>\", \"special\": true},\n"
       << "    {\"id\": 124, \"content\": \"<|endoftext|>\", \"special\": true}\n"
       << "  ],\n  \"model\": {\n    \"type\": \"BPE\",\n    \"vocab\": {\n";

    std::vector<std::pair<std::string, int>> vocab;
    // Map printable ASCII 33..126 + space as Ġ (UTF-8 \xC4\xA0) + newline as Ċ (\xC4\x8A)
    vocab.push_back({ "\xC4\xA0", 0 }); // ' '
    vocab.push_back({ "\xC4\x8A", 1 }); // '\n'
    int next_id = 2;
    for (int c = 33; c <= 126 && next_id < 96; ++c) {
        std::string s(1, static_cast<char>(c));
        vocab.push_back({ s, next_id++ });
    }
    // Add common merges
    vocab.push_back({ "He", 96 });
    vocab.push_back({ "ll", 97 });
    vocab.push_back({ "lo", 98 });
    vocab.push_back({ "Hel", 99 });
    vocab.push_back({ "Hello", 100 });
    vocab.push_back({ "\xC4\xA0" "Mi", 101 });
    vocab.push_back({ "\xC4\xA0" "Mini", 102 });
    vocab.push_back({ "CP", 103 });
    vocab.push_back({ "CPM", 104 });
    vocab.push_back({ "ni", 105 });
    vocab.push_back({ "12", 106 });
    vocab.push_back({ "123", 107 });
    vocab.push_back({ "45", 108 });
    vocab.push_back({ "456", 109 });
    for (int id = 110; id < 120; ++id) {
        vocab.push_back({ "tok_" + std::to_string(id), id });
    }
    for (int id = 125; id < sp.vocab_size; ++id) {
        vocab.push_back({ "extra_" + std::to_string(id), id });
    }
    for (size_t i = 0; i < vocab.size(); ++i) {
        if (i) ss << ",\n";
        ss << "      " << json_escape(vocab[i].first) << ": " << vocab[i].second;
    }
    ss << "\n    },\n    \"merges\": [\n"
       << "      \"H e\",\n"
       << "      \"l l\",\n"
       << "      \"l o\",\n"
       << "      \"He l\",\n"
       << "      \"Hel lo\",\n"
       << "      \"\\u0120 M\",\n"
       << "      \"n i\",\n"
       << "      \"C P\",\n"
       << "      \"CP M\",\n"
       << "      \"1 2\",\n"
       << "      \"12 3\",\n"
       << "      \"4 5\",\n"
       << "      \"45 6\"\n"
       << "    ]\n  }\n}\n";
    // Replace \u0120 with actual UTF-8 Ġ so JsonParser parses cleanly
    std::string content = ss.str();
    const std::string needle = "\\u0120";
    const std::string repl = "\xC4\xA0";
    size_t pos = 0;
    while ((pos = content.find(needle, pos)) != std::string::npos) {
        content.replace(pos, needle.size(), repl);
        pos += repl.size();
    }
    write_text_file(dir + "/tokenizer.json", content);
}

static std::vector<float> make_norm_weights(int n, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(0.75f, 1.35f);
    std::vector<float> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = dist(rng);
    return v;
}

static std::vector<float> make_router_weights(int E, int H, std::mt19937 & rng) {
    // Moderate router weights so sigmoid scores sit in [0.25, 0.75] and bias genuinely shifts top-K!
    std::normal_distribution<float> dist(0.0f, 0.35f / std::sqrt(static_cast<float>(H)));
    std::vector<float> v(static_cast<size_t>(E) * static_cast<size_t>(H));
    for (float & x : v) x = dist(rng);
    return v;
}

static void build_synth_checkpoint(const std::string & dir, const std::string & tarkh_name,
                                   const SynthSpec & sp, bool fused_experts, uint32_t seed) {
    ::mkdir(dir.c_str(), 0755);
    write_synth_config_json(dir, sp);
    write_synth_tokenizer_json(dir, sp);

    std::mt19937 rng(seed);
    TarkhBuilder fb;
    const int H = sp.hidden_size;
    const int q_dim = sp.num_attention_heads * sp.head_dim;
    const int kv_dim = sp.num_key_value_heads * sp.head_dim;
    const int q_out = sp.use_gated_attention ? (2 * q_dim) : q_dim;
    const int FF = sp.intermediate_size;
    const int E = sp.n_routed_experts;
    const int MI = sp.moe_intermediate_size;
    const int SI = MI * sp.n_shared_experts;

    // Embedding (int8row), final norm (exact F32), padded lm_head (plain8 with rot_in=64)
    fb.add_int8row("model.embed_tokens.weight", -1, "embedding", sp.vocab_size, H, 0.8f, rng);
    fb.add_exact_f32("model.norm.weight", -1, "norm", { H }, make_norm_weights(H, rng), "F32");
    fb.add_signs("head.in.lm_head", -1, H, 64, rng);
    fb.add_plain8("lm_head.weight", -1, "lm_head", sp.lm_head_rows, H, 64, "head.in.lm_head", 1, 0.8f, rng);

    const CodeId exp_codes[8] = {
        CodeId::T2, CodeId::T2p5, CodeId::T3, CodeId::T3p5,
        CodeId::T4, CodeId::T5,   CodeId::T6, CodeId::T2p5
    };

    for (int l = 0; l < sp.n_layer; ++l) {
        const std::string lp = "model.layers." + std::to_string(l) + ".";
        const std::string sn_qkv = "L" + std::to_string(l) + ".in.self_attn.k_proj";
        const std::string sn_o   = "L" + std::to_string(l) + ".in.self_attn.o_proj";
        fb.add_signs(sn_qkv, l, H, 64, rng);
        fb.add_signs(sn_o,   l, q_dim, 64, rng);

        fb.add_exact_f32(lp + "input_layernorm.weight", l, "norm", { H },
                         make_norm_weights(H, rng), l == 0 ? "F32" : "BF16");
        fb.add_exact_f32(lp + "post_attention_layernorm.weight", l, "norm", { H },
                         make_norm_weights(H, rng), l == 0 ? "BF16" : "F32");

        fb.add_packed(lp + "self_attn.q_proj.weight", l, "attn_q",
                      l == 0 ? CodeId::T4 : CodeId::T5, q_out, H, 64, sn_qkv, 1, 0.9f, rng);
        fb.add_packed(lp + "self_attn.k_proj.weight", l, "attn_k",
                      l == 0 ? CodeId::T5 : CodeId::T6, kv_dim, H, 64, sn_qkv, 1, 0.9f, rng);
        fb.add_packed(lp + "self_attn.v_proj.weight", l, "attn_v",
                      l == 0 ? CodeId::T5 : CodeId::T6, kv_dim, H, 64, sn_qkv, 1, 0.9f, rng);
        fb.add_packed(lp + "self_attn.o_proj.weight", l, "attn_o",
                      CodeId::T4, H, q_dim, 64, sn_o, 1, 0.9f, rng);

        if (l < sp.first_k_dense_replace) {
            const std::string sn_gu = "L" + std::to_string(l) + ".in.mlp.gate_proj";
            const std::string sn_dn = "L" + std::to_string(l) + ".in.mlp.down_proj";
            fb.add_signs(sn_gu, l, H, 64, rng);
            fb.add_signs(sn_dn, l, FF, 64, rng);
            fb.add_packed(lp + "mlp.gate_proj.weight", l, "dense_gate", CodeId::T3p5, FF, H, 64, sn_gu, 1, 0.9f, rng);
            fb.add_packed(lp + "mlp.up_proj.weight",   l, "dense_up",   CodeId::T3,   FF, H, 64, sn_gu, 1, 0.9f, rng);
            fb.add_packed(lp + "mlp.down_proj.weight", l, "dense_down", CodeId::T3p5, H, FF, 64, sn_dn, 1, 0.9f, rng);
        } else {
            fb.add_exact_f32(lp + "mlp.gate.weight", l, "router", { E, H },
                             make_router_weights(E, H, rng), "F32");
            // Distinct non-zero e_score_correction_bias with clean top-2 margin (omitting it flips routing!)
            std::vector<float> bias = { -0.45f, +0.65f, -0.35f, +0.45f, -0.40f, +0.05f, -0.50f, +0.15f };
            bias.resize(static_cast<size_t>(E), 0.0f);
            fb.add_exact_f32(lp + "mlp.gate.e_score_correction_bias", l, "router_bias", { E }, bias, "F32");

            const std::string sn_moe_in = "L" + std::to_string(l) + ".in.mlp.experts.gate_up";
            const std::string sn_sh_dn  = "L" + std::to_string(l) + ".in.mlp.shared_experts.down_proj";
            fb.add_signs(sn_moe_in, l, H, 64, rng);
            fb.add_signs(sn_sh_dn,  l, SI, 64, rng);

            // Shared expert (shares sn_moe_in with routed experts!)
            fb.add_packed(lp + "mlp.shared_experts.gate_proj.weight", l, "shared_gate", CodeId::T4,   SI, H, 64, sn_moe_in, 1, 0.9f, rng);
            fb.add_packed(lp + "mlp.shared_experts.up_proj.weight",   l, "shared_up",   CodeId::T3p5, SI, H, 64, sn_moe_in, 1, 0.9f, rng);
            fb.add_packed(lp + "mlp.shared_experts.down_proj.weight", l, "shared_down", CodeId::T4,   H, SI, 64, sn_sh_dn,  1, 0.9f, rng);

            for (int e = 0; e < E; ++e) {
                const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                const std::string sn_ed = "L" + std::to_string(l) + ".in.mlp.experts." + std::to_string(e) + ".down";
                fb.add_signs(sn_ed, l, MI, 64, rng);
                const CodeId c_gu = exp_codes[e % 8];
                const CodeId c_dn = exp_codes[(e + 3) % 8];
                if (fused_experts) {
                    fb.add_packed(ep + "gate_up", l, "expert_gate_up", c_gu, 2 * MI, H, 64, sn_moe_in, 1, 0.9f, rng);
                    fb.add_packed(ep + "down",    l, "expert_down",    c_dn, H, MI,     64, sn_ed,     1, 0.9f, rng);
                } else {
                    fb.add_packed(ep + "gate_proj.weight", l, "expert_gate", c_gu, MI, H, 64, sn_moe_in, 1, 0.9f, rng);
                    fb.add_packed(ep + "up_proj.weight",   l, "expert_up",   c_gu, MI, H, 64, sn_moe_in, 1, 0.9f, rng);
                    fb.add_packed(ep + "down_proj.weight", l, "expert_down", c_dn, H, MI, 64, sn_ed,     1, 0.9f, rng);
                }
            }
        }
    }

    fb.write(dir + "/" + tarkh_name);
}

// ============================================================================
// 3. Pure-FP32 Independent Reference Model (with Planted-Fault Switches)
// ============================================================================

struct PlantedFaults {
    bool omit_exp_bias = false;
    bool omit_routed_scale = false;
    bool omit_gated_attn_sigmoid = false;
};

struct RefMat {
    int N = 0;
    int K = 0;
    std::vector<float> w;

    void load(const TarkhFile & f, const std::string & name) {
        const auto & rec = f.tensor(name);
        N = static_cast<int>(rec.shape[0]);
        K = static_cast<int>(rec.shape[1]);
        w = f.decode_orig_f32(name);
    }

    void matvec(const float * x, float * y) const {
        for (int r = 0; r < N; ++r) {
            double s = 0.0;
            const float * wr = w.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
            for (int c = 0; c < K; ++c) s += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
            y[r] = static_cast<float>(s);
        }
    }
};

class MiniCpm5Fp32Ref {
public:
    void load(const std::string & tarkh_path, const SynthSpec & sp) {
        sp_ = sp;
        TarkhFile f;
        f.open(tarkh_path, /*verify_hashes=*/true);
        embed_ = f.decode_orig_f32("model.embed_tokens.weight");
        out_norm_ = f.decode_orig_f32("model.norm.weight");
        lm_head_.load(f, "lm_head.weight");

        layers_.resize(static_cast<size_t>(sp_.n_layer));
        for (int l = 0; l < sp_.n_layer; ++l) {
            auto & ly = layers_[static_cast<size_t>(l)];
            const std::string lp = "model.layers." + std::to_string(l) + ".";
            ly.attn_norm = f.decode_orig_f32(lp + "input_layernorm.weight");
            ly.ffn_norm  = f.decode_orig_f32(lp + "post_attention_layernorm.weight");
            ly.wq.load(f, lp + "self_attn.q_proj.weight");
            ly.wk.load(f, lp + "self_attn.k_proj.weight");
            ly.wv.load(f, lp + "self_attn.v_proj.weight");
            ly.wo.load(f, lp + "self_attn.o_proj.weight");
            ly.is_moe = f.has_tensor(lp + "mlp.gate.weight");
            if (!ly.is_moe) {
                ly.dg.load(f, lp + "mlp.gate_proj.weight");
                ly.du.load(f, lp + "mlp.up_proj.weight");
                ly.dd.load(f, lp + "mlp.down_proj.weight");
            } else {
                ly.router.load(f, lp + "mlp.gate.weight");
                ly.bias = f.decode_orig_f32(lp + "mlp.gate.e_score_correction_bias");
                ly.sh_g.load(f, lp + "mlp.shared_experts.gate_proj.weight");
                ly.sh_u.load(f, lp + "mlp.shared_experts.up_proj.weight");
                ly.sh_d.load(f, lp + "mlp.shared_experts.down_proj.weight");
                ly.fused = f.has_tensor(lp + "mlp.experts.0.gate_up");
                const int E = sp_.n_routed_experts;
                ly.ed.resize(static_cast<size_t>(E));
                if (ly.fused) {
                    ly.egu.resize(static_cast<size_t>(E));
                    for (int e = 0; e < E; ++e) {
                        const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                        ly.egu[static_cast<size_t>(e)].load(f, ep + "gate_up");
                        ly.ed[static_cast<size_t>(e)].load(f, ep + "down");
                    }
                } else {
                    ly.eg.resize(static_cast<size_t>(E));
                    ly.eu.resize(static_cast<size_t>(E));
                    for (int e = 0; e < E; ++e) {
                        const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                        ly.eg[static_cast<size_t>(e)].load(f, ep + "gate_proj.weight");
                        ly.eu[static_cast<size_t>(e)].load(f, ep + "up_proj.weight");
                        ly.ed[static_cast<size_t>(e)].load(f, ep + "down_proj.weight");
                    }
                }
            }
        }
        reset();
    }

    void reset() {
        pos_ = 0;
        k_cache_.assign(static_cast<size_t>(sp_.n_layer), {});
        v_cache_.assign(static_cast<size_t>(sp_.n_layer), {});
    }

    std::vector<float> step(int32_t tok_id, PlantedFaults faults = {}) {
        const int H = sp_.hidden_size;
        const int NH = sp_.num_attention_heads;
        const int NKV = sp_.num_key_value_heads;
        const int HD = sp_.head_dim;
        const int q_dim = NH * HD;
        const int kv_dim = NKV * HD;
        const int gqa = NH / NKV;

        auto rmsnorm = [&](const std::vector<float> & x, const std::vector<float> & w) {
            double ss = 0.0;
            for (float v : x) ss += static_cast<double>(v) * static_cast<double>(v);
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / H + sp_.rms_norm_eps));
            std::vector<float> out(static_cast<size_t>(H));
            for (int i = 0; i < H; ++i) out[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] * inv * w[static_cast<size_t>(i)];
            return out;
        };
        auto sigf = [](float x) -> float {
            return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x))) : (std::exp(x) / (1.0f + std::exp(x)));
        };
        auto rope = [&](std::vector<float> & vec, int n_heads, int pos) {
            const int half = HD / 2;
            for (int h = 0; h < n_heads; ++h) {
                float * p = vec.data() + static_cast<size_t>(h) * HD;
                for (int i = 0; i < half; ++i) {
                    const float inv_f = 1.0f / std::pow(sp_.rope_theta, static_cast<float>(2 * i) / static_cast<float>(HD));
                    const float ang = static_cast<float>(pos) * inv_f;
                    const float c = std::cos(ang), s = std::sin(ang);
                    const float x0 = p[i], x1 = p[i + half];
                    p[i]        = x0 * c - x1 * s;
                    p[i + half] = x0 * s + x1 * c;
                }
            }
        };

        std::vector<float> x(embed_.begin() + static_cast<size_t>(tok_id) * H,
                             embed_.begin() + static_cast<size_t>(tok_id + 1) * H);

        for (int l = 0; l < sp_.n_layer; ++l) {
            const auto & ly = layers_[static_cast<size_t>(l)];
            // 1. Attention
            std::vector<float> xn = rmsnorm(x, ly.attn_norm);
            std::vector<float> q_full(static_cast<size_t>(ly.wq.N));
            std::vector<float> k(static_cast<size_t>(kv_dim)), v(static_cast<size_t>(kv_dim));
            ly.wq.matvec(xn.data(), q_full.data());
            ly.wk.matvec(xn.data(), k.data());
            ly.wv.matvec(xn.data(), v.data());

            std::vector<float> q(static_cast<size_t>(q_dim)), gate(static_cast<size_t>(q_dim), 0.0f);
            if (sp_.use_gated_attention) {
                for (int h = 0; h < NH; ++h) {
                    for (int d = 0; d < HD; ++d) {
                        q[static_cast<size_t>(h * HD + d)]    = q_full[static_cast<size_t>(h * 2 * HD + d)];
                        gate[static_cast<size_t>(h * HD + d)] = q_full[static_cast<size_t>(h * 2 * HD + HD + d)];
                    }
                }
            } else {
                q = q_full;
            }
            rope(q, NH, pos_);
            rope(k, NKV, pos_);
            k_cache_[static_cast<size_t>(l)].push_back(k);
            v_cache_[static_cast<size_t>(l)].push_back(v);

            const int T = pos_ + 1;
            const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
            std::vector<float> aout(static_cast<size_t>(q_dim), 0.0f);
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / gqa;
                std::vector<float> sc(static_cast<size_t>(T));
                float mx = -1e30f;
                for (int t = 0; t < T; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) {
                        dot += static_cast<double>(q[static_cast<size_t>(h * HD + d)]) *
                               static_cast<double>(k_cache_[static_cast<size_t>(l)][static_cast<size_t>(t)][static_cast<size_t>(kvh * HD + d)]);
                    }
                    sc[static_cast<size_t>(t)] = static_cast<float>(dot) * scale;
                    if (sc[static_cast<size_t>(t)] > mx) mx = sc[static_cast<size_t>(t)];
                }
                double se = 0.0;
                for (int t = 0; t < T; ++t) {
                    sc[static_cast<size_t>(t)] = std::exp(sc[static_cast<size_t>(t)] - mx);
                    se += sc[static_cast<size_t>(t)];
                }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < T; ++t) {
                        acc += (static_cast<double>(sc[static_cast<size_t>(t)]) / se) *
                               static_cast<double>(v_cache_[static_cast<size_t>(l)][static_cast<size_t>(t)][static_cast<size_t>(kvh * HD + d)]);
                    }
                    float val = static_cast<float>(acc);
                    if (sp_.use_gated_attention && !faults.omit_gated_attn_sigmoid) {
                        val *= sigf(gate[static_cast<size_t>(h * HD + d)]);
                    }
                    aout[static_cast<size_t>(h * HD + d)] = val;
                }
            }
            std::vector<float> attn_res(static_cast<size_t>(H));
            ly.wo.matvec(aout.data(), attn_res.data());
            for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] += attn_res[static_cast<size_t>(i)];

            // 2. FFN (Dense or MoE)
            std::vector<float> fn = rmsnorm(x, ly.ffn_norm);
            std::vector<float> ffn_res(static_cast<size_t>(H), 0.0f);
            if (!ly.is_moe) {
                const int FF = sp_.intermediate_size;
                std::vector<float> g(static_cast<size_t>(FF)), u(static_cast<size_t>(FF)), mid(static_cast<size_t>(FF));
                ly.dg.matvec(fn.data(), g.data());
                ly.du.matvec(fn.data(), u.data());
                for (int i = 0; i < FF; ++i) mid[static_cast<size_t>(i)] = (g[static_cast<size_t>(i)] * sigf(g[static_cast<size_t>(i)])) * u[static_cast<size_t>(i)];
                ly.dd.matvec(mid.data(), ffn_res.data());
            } else {
                const int E = sp_.n_routed_experts;
                const int K = sp_.num_experts_per_tok;
                const int MI = sp_.moe_intermediate_size;
                const int SI = MI * sp_.n_shared_experts;

                // Shared expert
                std::vector<float> sg(static_cast<size_t>(SI)), su(static_cast<size_t>(SI)), smid(static_cast<size_t>(SI));
                ly.sh_g.matvec(fn.data(), sg.data());
                ly.sh_u.matvec(fn.data(), su.data());
                for (int i = 0; i < SI; ++i) smid[static_cast<size_t>(i)] = (sg[static_cast<size_t>(i)] * sigf(sg[static_cast<size_t>(i)])) * su[static_cast<size_t>(i)];
                ly.sh_d.matvec(smid.data(), ffn_res.data());

                // Router
                std::vector<float> rlog(static_cast<size_t>(E)), sc(static_cast<size_t>(E)), ch(static_cast<size_t>(E));
                ly.router.matvec(fn.data(), rlog.data());
                for (int e = 0; e < E; ++e) {
                    sc[static_cast<size_t>(e)] = sigf(rlog[static_cast<size_t>(e)]);
                    ch[static_cast<size_t>(e)] = sc[static_cast<size_t>(e)] + (faults.omit_exp_bias ? 0.0f : ly.bias[static_cast<size_t>(e)]);
                }
                std::vector<int> top_e(static_cast<size_t>(K));
                std::vector<float> top_w(static_cast<size_t>(K));
                float wsum = 0.0f;
                for (int k_i = 0; k_i < K; ++k_i) {
                    int best = 0;
                    float bv = -1e30f;
                    for (int e = 0; e < E; ++e) {
                        if (ch[static_cast<size_t>(e)] > bv) { bv = ch[static_cast<size_t>(e)]; best = e; }
                    }
                    ch[static_cast<size_t>(best)] = -1e30f;
                    top_e[static_cast<size_t>(k_i)] = best;
                    top_w[static_cast<size_t>(k_i)] = sc[static_cast<size_t>(best)];
                    wsum += top_w[static_cast<size_t>(k_i)];
                }
                const float rscale = faults.omit_routed_scale ? 1.0f : sp_.routed_scaling_factor;
                const float mult = sp_.norm_topk_prob ? (rscale / (wsum + 1e-20f)) : rscale;
                for (int k_i = 0; k_i < K; ++k_i) top_w[static_cast<size_t>(k_i)] *= mult;

                for (int k_i = 0; k_i < K; ++k_i) {
                    const int e = top_e[static_cast<size_t>(k_i)];
                    std::vector<float> mid(static_cast<size_t>(MI)), eout(static_cast<size_t>(H));
                    if (ly.fused) {
                        std::vector<float> gu(static_cast<size_t>(2 * MI));
                        ly.egu[static_cast<size_t>(e)].matvec(fn.data(), gu.data());
                        for (int i = 0; i < MI; ++i) {
                            const float gv = gu[static_cast<size_t>(i)];
                            const float uv = gu[static_cast<size_t>(MI + i)];
                            mid[static_cast<size_t>(i)] = (gv * sigf(gv)) * uv;
                        }
                    } else {
                        std::vector<float> eg(static_cast<size_t>(MI)), eu(static_cast<size_t>(MI));
                        ly.eg[static_cast<size_t>(e)].matvec(fn.data(), eg.data());
                        ly.eu[static_cast<size_t>(e)].matvec(fn.data(), eu.data());
                        for (int i = 0; i < MI; ++i) {
                            mid[static_cast<size_t>(i)] = (eg[static_cast<size_t>(i)] * sigf(eg[static_cast<size_t>(i)])) * eu[static_cast<size_t>(i)];
                        }
                    }
                    ly.ed[static_cast<size_t>(e)].matvec(mid.data(), eout.data());
                    const float wk = top_w[static_cast<size_t>(k_i)];
                    for (int i = 0; i < H; ++i) ffn_res[static_cast<size_t>(i)] += eout[static_cast<size_t>(i)] * wk;
                }
            }
            for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] += ffn_res[static_cast<size_t>(i)];
        }

        std::vector<float> h = rmsnorm(x, out_norm_);
        std::vector<float> full_logits(static_cast<size_t>(lm_head_.N));
        lm_head_.matvec(h.data(), full_logits.data());
        full_logits.resize(static_cast<size_t>(sp_.vocab_size));
        pos_ += 1;
        return full_logits;
    }

private:
    struct RefLayer {
        std::vector<float> attn_norm, ffn_norm;
        RefMat wq, wk, wv, wo;
        bool is_moe = false;
        RefMat dg, du, dd;
        RefMat router;
        std::vector<float> bias;
        RefMat sh_g, sh_u, sh_d;
        bool fused = true;
        std::vector<RefMat> egu, eg, eu, ed;
    };
    SynthSpec sp_;
    std::vector<float> embed_, out_norm_;
    RefMat lm_head_;
    std::vector<RefLayer> layers_;
    std::vector<std::vector<std::vector<float>>> k_cache_, v_cache_;
    int pos_ = 0;
};

// ============================================================================
// 4. Metric Helpers
// ============================================================================

struct VecDiff {
    float max_abs = 0.0f;
    float rel_l2 = 0.0f;
    double cosine = 1.0;
};

static VecDiff compare_vecs(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) throw std::runtime_error("compare_vecs: size mismatch");
    VecDiff d;
    double num = 0.0, den_a = 0.0, den_b = 0.0, err2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float ad = std::fabs(a[i] - b[i]);
        if (ad > d.max_abs) d.max_abs = ad;
        err2 += static_cast<double>(ad) * static_cast<double>(ad);
        num += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        den_a += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        den_b += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    d.rel_l2 = static_cast<float>(std::sqrt(err2) / std::max(std::sqrt(den_b), 1e-12));
    d.cosine = num / std::max(std::sqrt(den_a * den_b), 1e-12);
    return d;
}

static void require(bool cond, const std::string & msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

} // namespace

int main() {
    const std::string base_dir = "/tmp/test_minicpm5_tarkh_" + std::to_string(::getpid());
    const std::string fused_dir = base_dir + "/fused";
    const std::string sep_dir   = base_dir + "/sep";
    const std::string spill_dir = base_dir + "/kv_spill";
    ::mkdir(base_dir.c_str(), 0755);
    ::mkdir(spill_dir.c_str(), 0755);

    const SynthSpec sp;
    const std::string fused_tarkh = fused_dir + "/model.tarkh";
    const std::string sep_tarkh   = sep_dir + "/model.tarkh";

    build_synth_checkpoint(fused_dir, "model.tarkh", sp, /*fused_experts=*/true,  /*seed=*/20260501u);
    build_synth_checkpoint(sep_dir,   "model.tarkh", sp, /*fused_experts=*/false, /*seed=*/20260502u);

    const std::vector<int32_t> prompt = { 120, 100, 102, 104, 107, 109, 122, 42 };

    // ========================================================================
    // GATE 1: SHA-256 .tarkh v1 Load + probe_tarkh_kv_metadata + HF Tokenizer
    // ========================================================================
    const auto probe = qc::MiniCpm5Engine::probe_tarkh_kv_metadata(fused_tarkh);
    require(probe.n_layer == sp.n_layer, "probe.n_layer mismatch");
    require(probe.n_full == sp.n_layer, "probe.n_full mismatch");
    require(probe.n_head_kv == sp.num_key_value_heads, "probe.n_head_kv mismatch");
    require(probe.head_dim == sp.head_dim, "probe.head_dim mismatch");
    require(probe.model_max_ctx == sp.max_position_embeddings, "probe.model_max_ctx mismatch");
    require(probe.file_bytes > 0 && probe.active_weights_bytes > 0 && probe.active_weights_bytes < probe.file_bytes,
            "probe byte accounting mismatch");

    qc::ThreadPool pool1(1);
    qc::MiniCpm5Options opts_fp16;
    opts_fp16.max_ctx = 640;
    qc::MiniCpm5Engine eng_fused(fused_tarkh, pool1, opts_fp16, /*verify_hashes=*/true);
    require(eng_fused.tarkh_mode(), "tarkh_mode must be true");
    require(eng_fused.has_tokenizer(), "HF tokenizer must be loaded");
    require(eng_fused.config().n_layer == sp.n_layer, "cfg.n_layer mismatch");
    require(eng_fused.config().n_dense_lead == sp.first_k_dense_replace, "cfg.n_dense_lead mismatch");
    require(eng_fused.config().n_expert == sp.n_routed_experts, "cfg.n_expert mismatch");
    require(eng_fused.config().n_expert_used == sp.num_experts_per_tok, "cfg.n_expert_used mismatch");
    require(eng_fused.config().use_gated_attention == true, "cfg.use_gated_attention mismatch");
    require(std::fabs(eng_fused.config().expert_weights_scale - 3.66f) < 1e-6f, "cfg.routed_scaling_factor mismatch");
    require(eng_fused.config().vocab_size == sp.vocab_size, "cfg.vocab_size mismatch");

    const std::string tok_sample = "<|im_start|>Hello MiniCPM 123456<think>";
    const auto enc_ids = eng_fused.tokenizer().encode(tok_sample);
    const std::string dec_str = eng_fused.tokenizer().decode(enc_ids);
    require(!enc_ids.empty() && enc_ids.front() == 120 && enc_ids.back() == 122,
            "HF minicpm5 tokenizer special token IDs mismatch");
    require(dec_str == tok_sample, "HF minicpm5 tokenizer round-trip mismatch: got '" + dec_str + "'");
    std::printf("[GATE 1] PASS | sha256=OK | probe=%dL/%dKVx%dD/ctx=%d | file=%lluB active=%lluB | tok_roundtrip=%zu ids OK\n",
                probe.n_layer, probe.n_head_kv, probe.head_dim, probe.model_max_ctx,
                static_cast<unsigned long long>(probe.file_bytes),
                static_cast<unsigned long long>(probe.active_weights_bytes),
                enc_ids.size());

    // ========================================================================
    // GATE 2: Sequential vs Pure-FP32 Reference (Fused AND Separate MoE Layouts)
    // ========================================================================
    MiniCpm5Fp32Ref ref_fused;
    ref_fused.load(fused_tarkh, sp);

    std::vector<std::vector<float>> seq_fused_logits;
    std::vector<std::vector<float>> ref_fused_logits;
    float g2_fused_max_rel = 0.0f;
    double g2_fused_min_cos = 1.0;
    for (int32_t tid : prompt) {
        eng_fused.forward_token(tid, true);
        auto rlog = ref_fused.step(tid);
        const VecDiff d = compare_vecs(eng_fused.logits(), rlog);
        g2_fused_max_rel = std::max(g2_fused_max_rel, d.rel_l2);
        g2_fused_min_cos = std::min(g2_fused_min_cos, d.cosine);
        seq_fused_logits.push_back(eng_fused.logits());
        ref_fused_logits.push_back(std::move(rlog));
    }
    require(g2_fused_max_rel < 2e-2f && g2_fused_min_cos > 0.999,
            "Gate 2 fused layout failed: rel=" + std::to_string(g2_fused_max_rel) +
            " cos=" + std::to_string(g2_fused_min_cos));

    // Also verify separate per-expert layout (`gate_proj.weight`/`up_proj.weight`/`down_proj.weight`)
    qc::MiniCpm5Engine eng_sep(sep_tarkh, pool1, opts_fp16, /*verify_hashes=*/true);
    MiniCpm5Fp32Ref ref_sep;
    ref_sep.load(sep_tarkh, sp);
    std::vector<std::vector<float>> seq_sep_logits;
    float g2_sep_max_rel = 0.0f;
    double g2_sep_min_cos = 1.0;
    for (int32_t tid : prompt) {
        eng_sep.forward_token(tid, true);
        auto rlog = ref_sep.step(tid);
        const VecDiff d = compare_vecs(eng_sep.logits(), rlog);
        g2_sep_max_rel = std::max(g2_sep_max_rel, d.rel_l2);
        g2_sep_min_cos = std::min(g2_sep_min_cos, d.cosine);
        seq_sep_logits.push_back(eng_sep.logits());
    }
    require(g2_sep_max_rel < 2e-2f && g2_sep_min_cos > 0.999,
            "Gate 2 separate layout failed: rel=" + std::to_string(g2_sep_max_rel) +
            " cos=" + std::to_string(g2_sep_min_cos));
    std::printf("[GATE 2] PASS | fused: max_rel=%.5f min_cos=%.6f | separate: max_rel=%.5f min_cos=%.6f\n",
                g2_fused_max_rel, g2_fused_min_cos, g2_sep_max_rel, g2_sep_min_cos);

    // ========================================================================
    // GATE 3: Batched Prefill & Verify vs Sequential (max_abs_diff < 1e-4)
    // ========================================================================
    eng_fused.reset();
    eng_fused.step_batch_tarkh(prompt.data(), static_cast<int>(prompt.size()), /*compute_all_logits=*/true);
    require(eng_fused.batch_logits().size() == prompt.size(), "batch_logits size mismatch");
    float g3_fused_max_abs = 0.0f;
    for (size_t i = 0; i < prompt.size(); ++i) {
        g3_fused_max_abs = std::max(g3_fused_max_abs, compare_vecs(eng_fused.batch_logits()[i], seq_fused_logits[i]).max_abs);
    }

    // Split prefill(5) + verify(3) test
    eng_fused.reset();
    std::vector<int32_t> p5(prompt.begin(), prompt.begin() + 5);
    eng_fused.prefill(p5);
    eng_fused.step_batch_tarkh(prompt.data() + 5, 3, /*compute_all_logits=*/true);
    float g3_split_max_abs = 0.0f;
    for (size_t i = 0; i < 3; ++i) {
        g3_split_max_abs = std::max(g3_split_max_abs, compare_vecs(eng_fused.batch_logits()[i], seq_fused_logits[5 + i]).max_abs);
    }

    // Separate layout batched parity
    eng_sep.reset();
    eng_sep.step_batch_tarkh(prompt.data(), static_cast<int>(prompt.size()), /*compute_all_logits=*/true);
    float g3_sep_max_abs = 0.0f;
    for (size_t i = 0; i < prompt.size(); ++i) {
        g3_sep_max_abs = std::max(g3_sep_max_abs, compare_vecs(eng_sep.batch_logits()[i], seq_sep_logits[i]).max_abs);
    }
    require(g3_fused_max_abs < 1e-4f && g3_split_max_abs < 1e-4f && g3_sep_max_abs < 1e-4f,
            "Gate 3 batch vs seq mismatch");
    std::printf("[GATE 3] PASS | fused_batch_max_abs=%.2e | split_prefill_verify_max_abs=%.2e | sep_batch_max_abs=%.2e\n",
                g3_fused_max_abs, g3_split_max_abs, g3_sep_max_abs);

    // ========================================================================
    // GATE 4: 1T vs 4T Bit-Exact Determinism (max_abs_diff == 0.0)
    // ========================================================================
    qc::ThreadPool pool4(4);
    qc::MiniCpm5Engine eng_4t(fused_tarkh, pool4, opts_fp16, /*verify_hashes=*/false);
    float g4_seq_max_abs = 0.0f;
    for (size_t i = 0; i < prompt.size(); ++i) {
        eng_4t.forward_token(prompt[i], true);
        g4_seq_max_abs = std::max(g4_seq_max_abs, compare_vecs(eng_4t.logits(), seq_fused_logits[i]).max_abs);
    }

    eng_fused.reset();
    eng_fused.step_batch_tarkh(prompt.data(), static_cast<int>(prompt.size()), true);
    eng_4t.reset();
    eng_4t.step_batch_tarkh(prompt.data(), static_cast<int>(prompt.size()), true);
    float g4_batch_max_abs = 0.0f;
    for (size_t i = 0; i < prompt.size(); ++i) {
        g4_batch_max_abs = std::max(g4_batch_max_abs, compare_vecs(eng_4t.batch_logits()[i], eng_fused.batch_logits()[i]).max_abs);
    }
    require(g4_seq_max_abs == 0.0f && g4_batch_max_abs == 0.0f,
            "Gate 4 1T vs 4T determinism failed");
    std::printf("[GATE 4] PASS | 1T_vs_4T_seq_max_abs=%.1f | 1T_vs_4T_batch_max_abs=%.1f\n",
                g4_seq_max_abs, g4_batch_max_abs);

    // ========================================================================
    // GATE 5: Planted-Fault Guards (bias, routed_scaling_factor, gated sigmoid)
    // ========================================================================
    auto eval_fault = [&](PlantedFaults flt) -> float {
        ref_fused.reset();
        float max_rel = 0.0f;
        for (size_t i = 0; i < prompt.size(); ++i) {
            auto bad = ref_fused.step(prompt[i], flt);
            max_rel = std::max(max_rel, compare_vecs(seq_fused_logits[i], bad).rel_l2);
        }
        return max_rel;
    };
    PlantedFaults f_no_bias;  f_no_bias.omit_exp_bias = true;
    PlantedFaults f_no_scale; f_no_scale.omit_routed_scale = true;
    PlantedFaults f_no_gate;  f_no_gate.omit_gated_attn_sigmoid = true;
    const float rel_no_bias  = eval_fault(f_no_bias);
    const float rel_no_scale = eval_fault(f_no_scale);
    const float rel_no_gate  = eval_fault(f_no_gate);
    require(rel_no_bias  > 5.0f * g2_fused_max_rel && rel_no_bias  > 0.05f, "Planted fault (omit e_score_correction_bias) did not trigger");
    require(rel_no_scale > 5.0f * g2_fused_max_rel && rel_no_scale > 0.10f, "Planted fault (omit routed_scaling_factor) did not trigger");
    require(rel_no_gate  > 5.0f * g2_fused_max_rel && rel_no_gate  > 0.10f, "Planted fault (omit gated attention sigmoid) did not trigger");
    std::printf("[GATE 5] PASS | clean_rel=%.5f | fault_no_bias=%.4f | fault_no_scale=%.4f | fault_no_gate_sigmoid=%.4f\n",
                g2_fused_max_rel, rel_no_bias, rel_no_scale, rel_no_gate);

    // ========================================================================
    // GATE 6: K8V4 Parity + truncate_kv O(1) Rollback + PagedKvStore Hot/Cold Spill
    // ========================================================================
    // 6a. K8V4 parity vs FP16 + K8V4 batch vs seq + truncate_kv rollback
    qc::MiniCpm5Options opts_k8v4 = opts_fp16;
    opts_k8v4.kv_k8v4 = true;
    qc::MiniCpm5Engine eng_k8v4(fused_tarkh, pool4, opts_k8v4, /*verify_hashes=*/false);
    std::vector<std::vector<float>> k8v4_seq_logits;
    float g6_k8v4_max_rel = 0.0f;
    double g6_k8v4_min_cos = 1.0;
    for (size_t i = 0; i < prompt.size(); ++i) {
        eng_k8v4.forward_token(prompt[i], true);
        const VecDiff d = compare_vecs(eng_k8v4.logits(), seq_fused_logits[i]);
        g6_k8v4_max_rel = std::max(g6_k8v4_max_rel, d.rel_l2);
        g6_k8v4_min_cos = std::min(g6_k8v4_min_cos, d.cosine);
        k8v4_seq_logits.push_back(eng_k8v4.logits());
    }
    require(g6_k8v4_min_cos > 0.997 && g6_k8v4_max_rel < 8e-2f,
            "Gate 6 K8V4 vs FP16 parity failed: rel=" + std::to_string(g6_k8v4_max_rel) +
            " cos=" + std::to_string(g6_k8v4_min_cos));

    // K8V4 batch vs seq
    eng_k8v4.reset();
    eng_k8v4.step_batch_tarkh(prompt.data(), static_cast<int>(prompt.size()), true);
    float g6_k8v4_batch_abs = 0.0f;
    for (size_t i = 0; i < prompt.size(); ++i) {
        g6_k8v4_batch_abs = std::max(g6_k8v4_batch_abs, compare_vecs(eng_k8v4.batch_logits()[i], k8v4_seq_logits[i]).max_abs);
    }
    require(g6_k8v4_batch_abs < 1e-4f, "Gate 6 K8V4 batch vs seq mismatch");

    // 6b. truncate_kv O(1) rollback in both FP16 and K8V4
    eng_k8v4.truncate_kv(5);
    require(eng_k8v4.pos() == 5, "truncate_kv did not update pos");
    float g6_trunc_k8v4_abs = 0.0f;
    for (size_t i = 5; i < prompt.size(); ++i) {
        eng_k8v4.forward_token(prompt[i], true);
        g6_trunc_k8v4_abs = std::max(g6_trunc_k8v4_abs, compare_vecs(eng_k8v4.logits(), k8v4_seq_logits[i]).max_abs);
    }
    eng_fused.truncate_kv(5);
    float g6_trunc_fp16_abs = 0.0f;
    for (size_t i = 5; i < prompt.size(); ++i) {
        eng_fused.forward_token(prompt[i], true);
        g6_trunc_fp16_abs = std::max(g6_trunc_fp16_abs, compare_vecs(eng_fused.logits(), seq_fused_logits[i]).max_abs);
    }
    require(g6_trunc_k8v4_abs < 1e-4f && g6_trunc_fp16_abs < 1e-4f, "Gate 6 truncate_kv rollback failed");

    // 6c. PagedKvStore Hot RAM + Cold Q4 NAND Spill Parity + truncate_kv
    qc::MiniCpm5Options opts_paged = opts_fp16;
    opts_paged.use_paged_kv = true;
    opts_paged.kv_spill_dir = spill_dir;
    opts_paged.kv_ram_hot_tokens = 512; // Page 0 (0..511) Hot RAM Q8_0, Page 1 (512..639) Cold Spill Q4_0!
    opts_paged.kv_cold_q4 = true;
    qc::MiniCpm5Engine eng_paged(fused_tarkh, pool4, opts_paged, /*verify_hashes=*/false);
    require(eng_paged.paged_kv_enabled(), "PagedKvStore must be enabled");

    std::vector<std::vector<float>> paged_seq_logits;
    float g6_paged_max_rel = 0.0f;
    double g6_paged_min_cos = 1.0;
    for (size_t i = 0; i < prompt.size(); ++i) {
        eng_paged.forward_token(prompt[i], true);
        const VecDiff d = compare_vecs(eng_paged.logits(), seq_fused_logits[i]);
        g6_paged_max_rel = std::max(g6_paged_max_rel, d.rel_l2);
        g6_paged_min_cos = std::min(g6_paged_min_cos, d.cosine);
        paged_seq_logits.push_back(eng_paged.logits());
    }
    eng_paged.reset();
    eng_paged.step_batch_tarkh(prompt.data(), static_cast<int>(prompt.size()), true);
    float g6_paged_batch_abs = 0.0f;
    for (size_t i = 0; i < prompt.size(); ++i) {
        g6_paged_batch_abs = std::max(g6_paged_batch_abs, compare_vecs(eng_paged.batch_logits()[i], paged_seq_logits[i]).max_abs);
    }
    eng_paged.truncate_kv(5);
    float g6_paged_trunc_abs = 0.0f;
    for (size_t i = 5; i < prompt.size(); ++i) {
        eng_paged.forward_token(prompt[i], true);
        g6_paged_trunc_abs = std::max(g6_paged_trunc_abs, compare_vecs(eng_paged.logits(), paged_seq_logits[i]).max_abs);
    }
    require(g6_paged_min_cos > 0.999 && g6_paged_batch_abs < 1e-4f && g6_paged_trunc_abs < 1e-4f,
            "Gate 6 PagedKvStore hot RAM parity failed");

    // Trigger Cold Q4 NAND spill (520 tokens -> Page 0 in RAM, Page 1 in cold Q4 spill file!)
    std::vector<int32_t> long_seq(520);
    for (int i = 0; i < 520; ++i) long_seq[static_cast<size_t>(i)] = static_cast<int32_t>((i * 17 + 3) % sp.vocab_size);
    eng_paged.reset();
    eng_paged.prefill(long_seq);
    const size_t ram_b = eng_paged.kv_ram_bytes();
    const size_t spill_b = eng_paged.kv_spill_bytes();
    require(ram_b > 0 && spill_b > 0, "Gate 6 PagedKvStore cold spill did not activate");
    eng_fused.reset();
    eng_fused.prefill(long_seq);
    const VecDiff d_spill = compare_vecs(eng_paged.logits(), eng_fused.logits());
    require(d_spill.cosine > 0.995, "Gate 6 PagedKvStore cold spill parity failed");

    std::printf("[GATE 6] PASS | k8v4: rel=%.5f cos=%.6f batch_abs=%.2e trunc=%.2e | fp16_trunc=%.2e | paged_hot: cos=%.6f batch_abs=%.2e trunc=%.2e | paged_cold_520: cos=%.6f ram=%zuB spill=%zuB\n",
                g6_k8v4_max_rel, g6_k8v4_min_cos, g6_k8v4_batch_abs, g6_trunc_k8v4_abs, g6_trunc_fp16_abs,
                g6_paged_min_cos, g6_paged_batch_abs, g6_paged_trunc_abs, d_spill.cosine, ram_b, spill_b);

    // ========================================================================
    // GATE 7: B=256 MoE Prefill Chunk 0-ULP Parity vs Sequential (B=1) on 4T
    // ========================================================================
    {
        std::vector<int32_t> seq256(256);
        for (int i = 0; i < 256; ++i) seq256[static_cast<size_t>(i)] = static_cast<int32_t>((i * 29 + 7) % sp.vocab_size);
        eng_4t.reset();
        for (int i = 0; i < 256; ++i) eng_4t.forward_token(seq256[static_cast<size_t>(i)], i == 255);
        const std::vector<float> ref_256 = eng_4t.logits();
        eng_4t.reset();
        eng_4t.step_batch(seq256.data(), 256, 255);
        const float b256_max_abs = compare_vecs(eng_4t.logits(), ref_256).max_abs;
        require(b256_max_abs == 0.0f, "Gate 7 B=256 vs B=1 sequential parity != 0-ULP");
        std::printf("[GATE 7] PASS | MiniCPM5 B=256 vs B=1 sequential (4T): max_abs_diff=%.2e\n", b256_max_abs);
    }

    // ========================================================================
    // GATE 8: Upgrade #3 — B=512 vs B=1 Exact 0-ULP Parity + TARKH_PREFILL_CHUNK=512 & 1024
    // ========================================================================
    {
        qc::MiniCpm5Options opts_1k = opts_fp16;
        opts_1k.max_ctx = 1088;
        opts_1k.kv_k8v4 = true;
        opts_1k.kv_binkv_q4 = true;
        qc::MiniCpm5Engine eng_1k(fused_tarkh, pool4, opts_1k, /*verify_hashes=*/false);
        require(eng_1k.kv_binkv_enabled() && eng_1k.kv_binkv_q4_enabled() && eng_1k.kv_ram_bytes() > 0,
                "Gate 8 MiniCPM5 BinKV-Q4 flags/kv_ram_bytes check failed");

        std::vector<int32_t> seq512(512);
        for (int i = 0; i < 512; ++i) seq512[static_cast<size_t>(i)] = static_cast<int32_t>((i * 31 + 11) % sp.vocab_size);
        eng_1k.reset();
        for (int i = 0; i < 512; ++i) eng_1k.forward_token(seq512[static_cast<size_t>(i)], i == 511);
        const std::vector<float> ref_512 = eng_1k.logits();

        // Auto B=512 (unset env)
        ::unsetenv("TARKH_PREFILL_CHUNK");
        eng_1k.reset();
        eng_1k.step_batch(seq512.data(), 512, 511);
        const float b512_auto_abs = compare_vecs(eng_1k.logits(), ref_512).max_abs;

        // Explicit TARKH_PREFILL_CHUNK=512
        ::setenv("TARKH_PREFILL_CHUNK", "512", 1);
        eng_1k.reset();
        eng_1k.step_batch(seq512.data(), 512, 511);
        const float b512_env_abs = compare_vecs(eng_1k.logits(), ref_512).max_abs;

        // Explicit TARKH_PREFILL_CHUNK=1024 clean execution + 0-ULP vs 2x512 (zero OOB/crash!)
        std::vector<int32_t> seq1024(1024);
        for (int i = 0; i < 1024; ++i) seq1024[static_cast<size_t>(i)] = static_cast<int32_t>((i * 37 + 5) % sp.vocab_size);
        ::setenv("TARKH_PREFILL_CHUNK", "512", 1);
        eng_1k.reset();
        eng_1k.step_batch(seq1024.data(), 1024, 1023);
        const std::vector<float> ref_1024_2x512 = eng_1k.logits();

        ::setenv("TARKH_PREFILL_CHUNK", "1024", 1);
        eng_1k.reset();
        eng_1k.step_batch(seq1024.data(), 1024, 1023);
        const float b1024_vs_2x512 = compare_vecs(eng_1k.logits(), ref_1024_2x512).max_abs;
        ::unsetenv("TARKH_PREFILL_CHUNK");

        require(b512_auto_abs < 1e-4f && b512_env_abs < 1e-4f && b1024_vs_2x512 == 0.0f,
                "Gate 8 MiniCPM5 B=512/1024 parity failed: auto=" + std::to_string(b512_auto_abs) +
                " env=" + std::to_string(b512_env_abs) + " 1024=" + std::to_string(b1024_vs_2x512));
        std::printf("[GATE 8] PASS | MiniCPM5 B=512 (4T): auto vs B=1=%.2e, env=512 vs B=1=%.2e | B=1024 vs 2x512=%.2e (0-ULP) | BinKV-Q4 kv=%zuB\n",
                    b512_auto_abs, b512_env_abs, b1024_vs_2x512, eng_1k.kv_ram_bytes());
    }

    // ========================================================================
    // GATE 9: Upgrade #4 — Block-16 KV-Head-Shared BinKV Prefill @ seq_len=2048
    //   (Causality, Zero NaN/Inf, 1T==4T 0-ULP, B=1024==2x512 0-ULP, K8V4 & FP16)
    // ========================================================================
    {
        std::vector<int32_t> seq2048(2048);
        for (int i = 0; i < 2048; ++i) seq2048[static_cast<size_t>(i)] = static_cast<int32_t>((i * 41 + 13) % sp.vocab_size);
        std::vector<int32_t> seq2048_pert = seq2048;
        for (int i = 1600; i < 2048; ++i) seq2048_pert[static_cast<size_t>(i)] = static_cast<int32_t>((seq2048[static_cast<size_t>(i)] + 17) % sp.vocab_size);

        // Dense K8V4 reference at 2048
        qc::MiniCpm5Options opts_2k_dense = opts_fp16;
        opts_2k_dense.max_ctx = 2112;
        opts_2k_dense.kv_k8v4 = true;
        opts_2k_dense.kv_binkv = false;
        opts_2k_dense.kv_sparse_k = 0;
        qc::MiniCpm5Engine eng_dense(fused_tarkh, pool4, opts_2k_dense, /*verify_hashes=*/false);
        eng_dense.reset();
        eng_dense.step_batch(seq2048.data(), 2048, 2047);
        const std::vector<float> ref_dense_2048 = eng_dense.logits();

        // K8V4 + BinKV-256 (1T & 4T)
        qc::MiniCpm5Options opts_2k_bk = opts_2k_dense;
        opts_2k_bk.kv_binkv = true;
        opts_2k_bk.kv_sparse_k = 256;
        qc::MiniCpm5Engine eng_bk_1t(fused_tarkh, pool1, opts_2k_bk, /*verify_hashes=*/false);
        qc::MiniCpm5Engine eng_bk_4t(fused_tarkh, pool4, opts_2k_bk, /*verify_hashes=*/false);

        ::setenv("TARKH_PREFILL_CHUNK", "512", 1);
        eng_bk_1t.reset();
        eng_bk_1t.step_batch(seq2048.data(), 2048, 2047);
        const std::vector<float> bk_1t_logits = eng_bk_1t.logits();

        eng_bk_4t.reset();
        eng_bk_4t.step_batch(seq2048.data(), 2048, 2047);
        const std::vector<float> bk_4t_logits = eng_bk_4t.logits();
        const std::vector<std::vector<float>> bk_4t_hid = eng_bk_4t.batch_hidden();

        // Check zero NaN/Inf across all 2048 hidden states + final logits
        for (int t = 0; t < 2048; ++t) {
            for (float v : bk_4t_hid[static_cast<size_t>(t)]) {
                require(std::isfinite(v), "Gate 9 NaN/Inf in K8V4 BinKV batch_hidden at t=" + std::to_string(t));
            }
        }
        for (float v : bk_4t_logits) require(std::isfinite(v), "Gate 9 NaN/Inf in K8V4 BinKV final logits");

        // Causality check: perturbing [1600..2048) (inside chunk [1536..2048) at block boundary 64) MUST produce 0-ULP identical hidden for [0..1600)!
        eng_bk_4t.reset();
        eng_bk_4t.step_batch(seq2048_pert.data(), 2048, 2047);
        const std::vector<std::vector<float>> bk_pert_hid = eng_bk_4t.batch_hidden();
        float causal_leak = 0.0f;
        for (int t = 0; t < 1600; ++t) {
            const float d = compare_vecs(bk_4t_hid[static_cast<size_t>(t)], bk_pert_hid[static_cast<size_t>(t)]).max_abs;
            if (d > causal_leak) causal_leak = d;
        }

        // B=1024 vs 2x512 exact 0-ULP parity at 2048 (with Block-16 sparse active from 560..2048!)
        ::setenv("TARKH_PREFILL_CHUNK", "1024", 1);
        eng_bk_4t.reset();
        eng_bk_4t.step_batch(seq2048.data(), 2048, 2047);
        const float bk_1024_vs_512 = compare_vecs(eng_bk_4t.logits(), bk_4t_logits).max_abs;
        ::unsetenv("TARKH_PREFILL_CHUNK");

        const float bk_1t_vs_4t = compare_vecs(bk_1t_logits, bk_4t_logits).max_abs;
        const double bk_vs_dense_cos = compare_vecs(bk_4t_logits, ref_dense_2048).cosine;

        // FP16 + BinKV-256 sanity & 1T==4T determinism at 2048
        qc::MiniCpm5Options opts_2k_fp16_bk = opts_2k_bk;
        opts_2k_fp16_bk.kv_k8v4 = false;
        qc::MiniCpm5Engine eng_fp16_1t(fused_tarkh, pool1, opts_2k_fp16_bk, /*verify_hashes=*/false);
        qc::MiniCpm5Engine eng_fp16_4t(fused_tarkh, pool4, opts_2k_fp16_bk, /*verify_hashes=*/false);
        eng_fp16_1t.reset(); eng_fp16_1t.step_batch(seq2048.data(), 2048, 2047);
        eng_fp16_4t.reset(); eng_fp16_4t.step_batch(seq2048.data(), 2048, 2047);
        for (float v : eng_fp16_4t.logits()) require(std::isfinite(v), "Gate 9 NaN/Inf in FP16 BinKV logits");
        const float fp16_1t_vs_4t = compare_vecs(eng_fp16_1t.logits(), eng_fp16_4t.logits()).max_abs;
        const double fp16_vs_dense_cos = compare_vecs(eng_fp16_4t.logits(), ref_dense_2048).cosine;

        require(causal_leak == 0.0f && bk_1t_vs_4t == 0.0f && bk_1024_vs_512 == 0.0f &&
                fp16_1t_vs_4t == 0.0f && bk_vs_dense_cos > 0.90f && fp16_vs_dense_cos > 0.90f,
                "Gate 9 Block-16 BinKV @ 2048 failed: causal_leak=" + std::to_string(causal_leak) +
                " 1t4t=" + std::to_string(bk_1t_vs_4t) + " 1024v512=" + std::to_string(bk_1024_vs_512) +
                " cos=" + std::to_string(bk_vs_dense_cos) + " fp16_cos=" + std::to_string(fp16_vs_dense_cos));
        std::printf("[GATE 9] PASS | Upgrade #4 Block-16 BinKV @ 2048: causal_leak=%.2e (0-ULP) | 1T==4T=%.2e | B=1024==512=%.2e | cos_vs_dense=%.5f (FP16=%.5f)\n",
                    causal_leak, bk_1t_vs_4t, bk_1024_vs_512, bk_vs_dense_cos, fp16_vs_dense_cos);
    }

    // ========================================================================
    // GATE 10: TARKH-MFlashKV-Edge (0-ULP vs Full-RAM K8V4 under heavy eviction,
    //   SpecTree verify parity, bidirectional .kvcache interop, Block-16 BinKV)
    // ========================================================================
    {
        std::vector<int32_t> seq1536(1536);
        for (int i = 0; i < 1536; ++i) seq1536[static_cast<size_t>(i)] = static_cast<int32_t>((i * 43 + 7) % sp.vocab_size);

        // Reference Full-RAM K8V4 + BinKV-Q4
        ::setenv("QUANTA_MFLASH_BLK_SELECT", "0", 1);
        ::unsetenv("QUANTA_MFLASH_KV");
        ::unsetenv("QUANTA_MFLASH_HOT_BLOCKS");

        qc::MiniCpm5Options opts_ref = opts_fp16;
        opts_ref.max_ctx = 2048;
        opts_ref.kv_k8v4 = true;
        opts_ref.kv_binkv = true;
        opts_ref.kv_binkv_q4 = true;
        opts_ref.kv_sparse_k = 256;
        opts_ref.kv_mflash_disable = true;

        qc::MiniCpm5Options opts_mf = opts_ref;
        opts_mf.kv_mflash = true;
        opts_mf.kv_mflash_disable = false;
        opts_mf.kv_mflash_hot_blocks = 16; // 256 tok/L -> forces >83% disk eviction at 1536 tokens!

        qc::MiniCpm5Engine eng_ref(fused_tarkh, pool4, opts_ref, /*verify_hashes=*/false);
        qc::MiniCpm5Engine eng_mf(fused_tarkh, pool4, opts_mf, /*verify_hashes=*/false);
        require(!eng_ref.mflash_kv_enabled() && eng_mf.mflash_kv_enabled(), "Gate 10 mflash enable check failed");

        eng_ref.step_batch(seq1536.data(), 1536, 1535);
        eng_mf.step_batch(seq1536.data(), 1536, 1535);
        const float pf_diff = compare_vecs(eng_ref.logits(), eng_mf.logits()).max_abs;

        // Decode 8 tokens + check 0-ULP parity
        float dec_diff = 0.0f;
        int32_t tok_r = eng_ref.argmax_logit();
        int32_t tok_m = eng_mf.argmax_logit();
        require(tok_r == tok_m, "Gate 10 prefill argmax mismatch");
        std::vector<int32_t> full_hist = seq1536;
        for (int s = 0; s < 8; ++s) {
            full_hist.push_back(tok_r);
            eng_ref.forward_token(tok_r, true);
            eng_mf.forward_token(tok_m, true);
            const float d = compare_vecs(eng_ref.logits(), eng_mf.logits()).max_abs;
            if (d > dec_diff) dec_diff = d;
            tok_r = eng_ref.argmax_logit();
            tok_m = eng_mf.argmax_logit();
            require(tok_r == tok_m, "Gate 10 decode argmax mismatch at step " + std::to_string(s));
        }

        // SpecTree verify parity under MFlashKV eviction + copy_slot compaction
        const int tree_B = 4;
        const int32_t tree_toks[4] = { tok_r, (tok_r + 1) % sp.vocab_size, (tok_r + 2) % sp.vocab_size, (tok_r + 3) % sp.vocab_size };
        const int tree_pars[4] = { -1, 0, 0, 1 };
        const int acc_path[3] = { 0, 1, 3 };
        eng_ref.begin_spec_verify_tree(tree_B, tree_pars);
        eng_ref.step_batch(tree_toks, tree_B, 0);
        eng_mf.begin_spec_verify_tree(tree_B, tree_pars);
        eng_mf.step_batch(tree_toks, tree_B, 0);
        float tree_diff = 0.0f;
        for (int i = 0; i < tree_B; ++i) {
            const float d = compare_vecs(eng_ref.batch_logits()[static_cast<size_t>(i)],
                                         eng_mf.batch_logits()[static_cast<size_t>(i)]).max_abs;
            if (d > tree_diff) tree_diff = d;
        }
        eng_ref.commit_spec_verify_path(acc_path, 3);
        eng_mf.commit_spec_verify_path(acc_path, 3);
        eng_ref.forward_token(tok_r, true);
        eng_mf.forward_token(tok_m, true);
        const float post_tree_diff = compare_vecs(eng_ref.logits(), eng_mf.logits()).max_abs;

        // Bidirectional .kvcache save/restore interop
        std::vector<int32_t> snap_hist = full_hist;
        snap_hist.push_back(tree_toks[0]);
        snap_hist.push_back(tree_toks[1]);
        snap_hist.push_back(tree_toks[3]);
        snap_hist.push_back(tok_r);
        const std::string kv_path_ref = base_dir + "/gate10_ref.kvcache";
        const std::string kv_path_mf  = base_dir + "/gate10_mf.kvcache";
        require(eng_ref.save_kv_disk_file(kv_path_ref, snap_hist), "Gate 10 save ref kvcache failed");
        require(eng_mf.save_kv_disk_file(kv_path_mf, snap_hist), "Gate 10 save mf kvcache failed");

        qc::MiniCpm5Engine eng_mf_from_ref(fused_tarkh, pool4, opts_mf, /*verify_hashes=*/false);
        qc::MiniCpm5Engine eng_ref_from_mf(fused_tarkh, pool4, opts_ref, /*verify_hashes=*/false);
        std::vector<int32_t> rt1, rt2;
        bool ex1 = false, ex2 = false;
        require(eng_mf_from_ref.restore_kv_disk_file(kv_path_ref, rt1, 0ULL, &ex1) && rt1 == snap_hist && ex1,
                "Gate 10 restore ref->mf failed");
        require(eng_ref_from_mf.restore_kv_disk_file(kv_path_mf, rt2, 0ULL, &ex2) && rt2 == snap_hist && ex2,
                "Gate 10 restore mf->ref failed");
        const int32_t next_tok = eng_ref.argmax_logit();
        eng_ref.forward_token(next_tok, true);
        eng_mf_from_ref.forward_token(next_tok, true);
        eng_ref_from_mf.forward_token(next_tok, true);
        const float interop_diff1 = compare_vecs(eng_ref.logits(), eng_mf_from_ref.logits()).max_abs;
        const float interop_diff2 = compare_vecs(eng_ref.logits(), eng_ref_from_mf.logits()).max_abs;
        ::unlink(kv_path_ref.c_str());
        ::unlink(kv_path_mf.c_str());

        // Block-16 BinKV selection mode (QUANTA_MFLASH_BLK_SELECT=1) finite & 1T==4T deterministic
        ::setenv("QUANTA_MFLASH_BLK_SELECT", "1", 1);
        qc::MiniCpm5Engine eng_mf_b16_1t(fused_tarkh, pool1, opts_mf, /*verify_hashes=*/false);
        qc::MiniCpm5Engine eng_mf_b16_4t(fused_tarkh, pool4, opts_mf, /*verify_hashes=*/false);
        require(eng_mf_b16_4t.mflash_blk_select_enabled(), "Gate 10 blk16 flag check failed");
        eng_mf_b16_1t.step_batch(seq1536.data(), 1536, 1535);
        eng_mf_b16_4t.step_batch(seq1536.data(), 1536, 1535);
        eng_mf_b16_1t.forward_token(eng_mf_b16_1t.argmax_logit(), true);
        eng_mf_b16_4t.forward_token(eng_mf_b16_4t.argmax_logit(), true);
        for (float v : eng_mf_b16_4t.logits()) require(std::isfinite(v), "Gate 10 blk16 NaN/Inf");
        const float b16_1t4t = compare_vecs(eng_mf_b16_1t.logits(), eng_mf_b16_4t.logits()).max_abs;
        ::unsetenv("QUANTA_MFLASH_BLK_SELECT");

        require(pf_diff == 0.0f && dec_diff == 0.0f && tree_diff == 0.0f && post_tree_diff == 0.0f &&
                interop_diff1 == 0.0f && interop_diff2 == 0.0f && b16_1t4t == 0.0f &&
                eng_mf.kv_spill_bytes() > 0u,
                "Gate 10 MFlashKV failed: pf=" + std::to_string(pf_diff) + " dec=" + std::to_string(dec_diff) +
                " tree=" + std::to_string(tree_diff) + " post_tree=" + std::to_string(post_tree_diff) +
                " interop=" + std::to_string(interop_diff1) + "/" + std::to_string(interop_diff2) +
                " b16_1t4t=" + std::to_string(b16_1t4t) + " spill=" + std::to_string(eng_mf.kv_spill_bytes()));
        std::printf("[GATE 10] PASS | TARKH-MFlashKV-Edge (hb=16 @ 1536): pf=%.2e dec=%.2e tree=%.2e post_tree=%.2e kvcache=%.2e/%.2e blk16_1T4T=%.2e (all 0-ULP!) | spill=%zuB\n",
                    pf_diff, dec_diff, tree_diff, post_tree_diff, interop_diff1, interop_diff2, b16_1t4t, eng_mf.kv_spill_bytes());

        // GATE 11: FP16 KV + BinKV-Q4 (> 544 tok) Parity Guard against double-gating regression (PM-T241.1)
        qc::MiniCpm5Options opts_fp16_bk = opts_ref;
        opts_fp16_bk.kv_k8v4 = false;
        qc::MiniCpm5Engine eng_fp16_bk(fused_tarkh, pool4, opts_fp16_bk, /*verify_hashes=*/false);
        qc::MiniCpm5Engine eng_k8v4_bk(fused_tarkh, pool4, opts_ref, /*verify_hashes=*/false);
        eng_fp16_bk.step_batch(seq1536.data(), 1536, 1535);
        eng_k8v4_bk.step_batch(seq1536.data(), 1536, 1535);
        const auto m_bk = compare_vecs(eng_fp16_bk.logits(), eng_k8v4_bk.logits());
        const int32_t tok_fp16_bk = eng_fp16_bk.argmax_logit();
        const int32_t tok_k8v4_bk = eng_k8v4_bk.argmax_logit();
        require(m_bk.cosine > 0.999 && m_bk.max_abs < 2e-1f && tok_fp16_bk == tok_k8v4_bk,
                "Gate 11 FP16+BinKV-Q4 parity failed (double-gate regression?): cos=" + std::to_string(m_bk.cosine) +
                " max_abs=" + std::to_string(m_bk.max_abs) + " tok=" + std::to_string(tok_fp16_bk) + "/" + std::to_string(tok_k8v4_bk));
        std::printf("[GATE 11] PASS | FP16+BinKV-Q4 vs K8V4+BinKV-Q4 @ 1536 tok: cos=%.6f max_abs=%.3e argmax=%d/%d\n",
                    m_bk.cosine, m_bk.max_abs, tok_fp16_bk, tok_k8v4_bk);

        // GATE 12: LuckySpec CoPrune (moe_coprune_k > 0) root token 0-ULP exactness + finite draft verification
        qc::MiniCpm5Options opts_cp = opts_ref;
        opts_cp.moe_coprune_k = 1; // synthetic top-2 -> prunes singleton tail on draft tokens while locking 100% of root t=0
        qc::MiniCpm5Engine eng_cp_ref(fused_tarkh, pool4, opts_ref, /*verify_hashes=*/false);
        qc::MiniCpm5Engine eng_cp(fused_tarkh, pool4, opts_cp, /*verify_hashes=*/false);
        std::vector<int32_t> p64(64);
        for (int i = 0; i < 64; ++i) p64[static_cast<size_t>(i)] = (i * 11 + 5) % sp.vocab_size;
        eng_cp_ref.step_batch(p64.data(), 64, 63);
        eng_cp.step_batch(p64.data(), 64, 63);
        const int32_t cp_toks[4] = { eng_cp_ref.argmax_logit(), 1, 2, 3 };
        const int cp_pars[4] = { -1, 0, 1, 2 };
        eng_cp_ref.begin_spec_verify_tree(4, cp_pars);
        eng_cp_ref.step_batch(cp_toks, 4, 0);
        eng_cp.begin_spec_verify_tree(4, cp_pars);
        eng_cp.step_batch(cp_toks, 4, 0);
        const float cp_root_diff = compare_vecs(eng_cp_ref.batch_logits()[0], eng_cp.batch_logits()[0]).max_abs;
        for (int i = 0; i < 4; ++i) {
            for (float v : eng_cp.batch_logits()[static_cast<size_t>(i)]) {
                require(std::isfinite(v), "Gate 12 CoPrune non-finite logit");
            }
        }
        require(cp_root_diff == 0.0f, "Gate 12 CoPrune root token diverged: diff=" + std::to_string(cp_root_diff));
        std::printf("[GATE 12] PASS | MiniCPM5 LuckySpec CoPrune root token=%.2e (0-ULP exact) + 4-tok verify finite\n",
                    cp_root_diff);

        // GATE 13: Native K4V4 (RAM + MFlashKV 0-ULP parity + -30% KV RAM) + Adaptive BinKV-Q4
        qc::MiniCpm5Options opts_k4_ram = opts_ref;
        opts_k4_ram.kv_k4v4 = true;
        opts_k4_ram.kv_k8v4 = true;
        opts_k4_ram.kv_binkv_adaptive = true;
        qc::MiniCpm5Options opts_k4_mf = opts_mf;
        opts_k4_mf.kv_k4v4 = true;
        opts_k4_mf.kv_k8v4 = true;
        opts_k4_mf.kv_binkv_adaptive = true;
        ::setenv("QUANTA_MFLASH_BLK_SELECT", "0", 1);
        qc::MiniCpm5Engine eng_k4_ram(fused_tarkh, pool4, opts_k4_ram, /*verify_hashes=*/false);
        qc::MiniCpm5Engine eng_k4_mf(fused_tarkh, pool4, opts_k4_mf, /*verify_hashes=*/false);
        require(eng_k4_ram.kv_k4v4_enabled() && eng_k4_ram.kv_binkv_adaptive_enabled(), "Gate 13 K4V4/adap flags not set");
        require(eng_k4_mf.mflash_kv_store().k4v4(), "Gate 13 MFlashKV K4V4 not active");
        require(eng_k4_ram.kv_ram_bytes() < eng_k8v4_bk.kv_ram_bytes(),
                "Gate 13 K4V4 RAM must be smaller than K8V4: " +
                std::to_string(eng_k4_ram.kv_ram_bytes()) + " vs " + std::to_string(eng_k8v4_bk.kv_ram_bytes()));
        eng_k4_ram.step_batch(seq1536.data(), 1536, 1535);
        eng_k4_mf.step_batch(seq1536.data(), 1536, 1535);
        const float k4_pf_diff = compare_vecs(eng_k4_ram.logits(), eng_k4_mf.logits()).max_abs;
        const auto m_k4_vs_k8 = compare_vecs(eng_k4_ram.logits(), eng_k8v4_bk.logits());
        const int32_t k4_tok = eng_k4_ram.argmax_logit();
        eng_k4_ram.forward_token(k4_tok, true);
        eng_k4_mf.forward_token(k4_tok, true);
        const float k4_dec_diff = compare_vecs(eng_k4_ram.logits(), eng_k4_mf.logits()).max_abs;
        for (float v : eng_k4_mf.logits()) require(std::isfinite(v), "Gate 13 K4V4 non-finite logit");
        ::unsetenv("QUANTA_MFLASH_BLK_SELECT");
        require(k4_pf_diff == 0.0f && k4_dec_diff == 0.0f && m_k4_vs_k8.cosine > 0.99,
                "Gate 13 K4V4 failed: pf_diff=" + std::to_string(k4_pf_diff) +
                " dec_diff=" + std::to_string(k4_dec_diff) + " cos=" + std::to_string(m_k4_vs_k8.cosine));
        std::printf("[GATE 13] PASS | MiniCPM5 K4V4+AdapBinKV: ram=%zu vs K8V4=%zu (-%.1f%%) | MFlashKV 0-ULP pf=%.2e dec=%.2e | cos=%.5f\n",
                    eng_k4_ram.kv_ram_bytes(), eng_k8v4_bk.kv_ram_bytes(),
                    100.0 * (1.0 - static_cast<double>(eng_k4_ram.kv_ram_bytes()) / std::max<size_t>(1u, eng_k8v4_bk.kv_ram_bytes())),
                    k4_pf_diff, k4_dec_diff, m_k4_vs_k8.cosine);
    }

    std::printf("ALL 13 GATES PASSED for MiniCPM5-MoE TARKH v1!\n");
    return 0;
}
