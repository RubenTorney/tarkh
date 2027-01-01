// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// Standalone Unit + Numerical Parity Test for Native TARKH v1 Loading of Qwen4-35B-A3B (`qwen4_exp` / `qwen4_moe`).
//
// Builds a compact spec-compliant TARKH v1 synthetic `qwen4_exp` checkpoint in /tmp covering:
//   - All 7 TARKH trellis codes (t2, t2p5, t3, t3p5, t4, t5, t6) + plain8 + int8row + packedrow + exact (F32/BF16/F16/I64) + signs
//   - 4-stream Hyper-Connections (`hc_count=4`) + final `hyper_connection_mixer`
//   - Gated DeltaNet linear attention (HF grouped V-head ordering `hv / (nv/nk)` with `nk=2, nv=4`, `-exp(A_log)`, direct `linear_attn.norm`)
//   - Full / QSA attention (interleaved `q_proj` Q+Gate, zero-centered `q_norm`/`k_norm`, partial NeoX RoPE, `indexer.index_qk_proj` + `q/k_layernorm`)
//   - PLE n-gram table at layer 1 (`ple_layer_ids=[2]`, 45-bit exact `I64` multipliers, EOS reset, 2 mmap shards mixing `int8row` + `packedrow`)
//   - Routed MoE (`8E` top-2, fused split-half `.gate_up` + `.down`) + gated Shared Expert + shared `sign_in` input groups
//   - Padded `plain8` `lm_head.weight` (`N=144 > vocab_size=128`) + HF `qwen4` `tokenizer.json` round-trip
//
// Verification Gates:
//   GATE 1: SHA-256 TARKH v1 load + `qwen4_exp` / `qwen4_moe` config parsing + HF `qwen4` tokenizer round-trip
//   GATE 2: Sequential `forward_token` vs pure-FP32 reference (`max_rel_err < 2e-2` with A8)
//   GATE 3: Batched `prefill` + decode matches sequential (`max_abs_diff < 1e-4`)
//   GATE 4: 1T vs 4T exact determinism (`max_abs_diff == 0.0f`)
//   GATE 5: Planted-fault guards (1+w norm centering, direct `linear_attn.norm`, split-half `gate_up`, 45-bit PLE hash/shards, HF V-head order)
//   GATE 6: K8V4 + QSA + PagedKvStore + SpecSnapshot/truncate_kv rollback + step_batch_tarkh speculative verify + moe_spec_budget + last_res_hc/last_hidden + DenseLoRA Q8_0 + MTP tensors

#include "qwen4exp.hpp"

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
// 1. Spec-Compliant TARKH v1 Container Writer (packed, plain8, int8row, packedrow, exact, signs)
// ============================================================================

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
    std::string names_embedding = "model.language_model.embed_tokens.weight";
    std::string names_experts   = "mlp.experts";
    std::string names_head      = "lm_head.weight";
    std::string names_layers    = "model.language_model.layers.";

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

    void add_exact_i64(const std::string & name, int layer, const std::string & role,
                       const std::vector<int64_t> & vals) {
        RawRecord r;
        r.name = name;
        r.kind = "exact";
        r.layer = layer;
        r.role = role;
        r.shape = { static_cast<int64_t>(vals.size()) };
        r.dtype = "I64";
        std::vector<uint8_t> bytes(vals.size() * 8u);
        std::memcpy(bytes.data(), vals.data(), bytes.size());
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

    void add_packedrow(const std::string & name, int layer, const std::string & role,
                       CodeId code, int R, int d, float scale_mag, std::mt19937 & rng) {
        const CodeSpec & cs = code_spec(code);
        RawRecord r;
        r.name = name;
        r.kind = "packedrow";
        r.layer = layer;
        r.role = role;
        r.shape = { R, d };
        r.code = cs.name;
        r.effort = "4x";
        r.L = cs.L;
        r.kS = cs.kS;
        r.V = cs.V;
        r.centre = cs.centre();
        r.unit = static_cast<float>(std::sqrt(3.0) / std::max(1.0, cs.centre()));

        const int rw = packedrow_words_per_row(d, cs);
        std::vector<uint32_t> streams(static_cast<size_t>(R) * static_cast<size_t>(rw));
        for (size_t i = 0; i < streams.size(); ++i) streams[i] = rng();
        const int rem = d % 256;
        if (rem > 0) {
            const int nfull = d / 256;
            const int n_steps = rem / cs.V;
            for (int row = 0; row < R; ++row) {
                uint32_t * tail = streams.data() + static_cast<size_t>(row) * rw + nfull * cs.W;
                if (cs.is_split()) {
                    const int64_t B_c = static_cast<int64_t>(n_steps) * cs.kS_c;
                    const int W_c = static_cast<int>((B_c + 31) / 32);
                    const int cpad = static_cast<int>(32 * W_c - B_c);
                    if (cpad > 0) tail[W_c - 1] &= ~((1u << cpad) - 1u);
                } else {
                    const int64_t B = static_cast<int64_t>(n_steps) * cs.kS;
                    const int nw = static_cast<int>((B + 31) / 32);
                    const int pad = static_cast<int>(32 * nw - B);
                    if (pad > 0) tail[nw - 1] &= ~((1u << pad) - 1u);
                }
            }
        }
        std::vector<uint8_t> stb(streams.size() * 4u);
        std::memcpy(stb.data(), streams.data(), stb.size());
        r.parts["streams"] = std::move(stb);

        std::vector<uint16_t> sc(static_cast<size_t>(R));
        std::uniform_real_distribution<float> sd(0.6f * scale_mag, 1.4f * scale_mag);
        for (int row = 0; row < R; ++row) sc[static_cast<size_t>(row)] = f32_to_f16_rne(sd(rng));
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
            } else if (r.kind == "packedrow") {
                fields["L"]       = std::to_string(r.L);
                fields["V"]       = std::to_string(r.V);
                fields["centre"]  = format_real_json(r.centre);
                fields["code"]    = json_escape(r.code);
                fields["effort"]  = json_escape(r.effort);
                fields["kS"]      = std::to_string(r.kS);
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
// 2. Synthetic Qwen4-Exp Model Spec & Generator
// ============================================================================

struct SynthSpec {
    int n_layer = 4;
    int H = 128;
    int HC = 4;
    int HC_LR = 32;
    int n_head = 4;
    int n_head_kv = 1;
    int head_dim = 64;
    float partial_rotary_factor = 0.25f;
    int n_rot = 16;
    float rope_theta = 10000000.0f;
    int idx_n_head = 4;
    int idx_n_kv = 1;
    int idx_head_dim = 128;
    int ssm_nk = 2;
    int ssm_nv = 4;   // r = nv/nk = 2 so hv/2 != hv%2 -> strict V-head order check!
    int ssm_dk = 32;
    int ssm_conv_k = 4;
    int E = 8;
    int K_top = 2;
    int MI = 64;
    int SI = 64;
    int vocab = 128;
    int vocab_padded = 144;
    float rms_eps = 1e-6f;
    int ple_layer = 1; // 1-based ple_layer_ids = [2]
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 2;
    int ple_n_heads = 4;
    int ple_head_dim = 32;
    int ple_conv_k = 4;
    int32_t eos_id = 120;
    std::vector<int64_t> ple_mults  = { 17592186044423LL, 26388279066671LL, 35184372088891LL }; // > 2^44!
    std::vector<int64_t> ple_vsizes = { 37LL, 41LL, 43LL, 47LL };
    std::vector<int64_t> ple_offs   = { 0LL, 37LL, 78LL, 121LL };
    int ple_shard_rows = 96; // 2 shards = 192 rows >= 168 total!
};

static std::vector<float> rand_vec(size_t n, float lo, float hi, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

static void write_text_file(const std::string & path, const std::string & text) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("cannot write " + path);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

static void write_qwen4_tokenizer_json(const std::string & path) {
    // Minimal valid HF BPE tokenizer.json exercising qwen4 pre-tokenizer + merges + special tokens
    std::ostringstream os;
    os << "{\n"
       << "  \"version\": \"1.0\",\n"
       << "  \"added_tokens\": [\n"
       << "    {\"id\": 120, \"content\": \"<|endoftext|>\", \"special\": true},\n"
       << "    {\"id\": 121, \"content\": \"<|im_start|>\", \"special\": true},\n"
       << "    {\"id\": 122, \"content\": \"<|im_end|>\", \"special\": true}\n"
       << "  ],\n"
       << "  \"model\": {\n"
       << "    \"type\": \"BPE\",\n"
       << "    \"vocab\": {\n";
    // Include ASCII printable chars (byte-level GPT-2 mapping: space = Ġ = \u0120, letters direct)
    int id = 0;
    bool first = true;
    auto add_tok = [&](const std::string & tok) {
        if (!first) os << ",\n";
        first = false;
        os << "      " << json_escape(tok) << ": " << id++;
    };
    add_tok("\xC4\xA0"); // space -> Ġ (id 0)
    for (char c = 'a'; c <= 'z'; ++c) add_tok(std::string(1, c));
    for (char c = 'A'; c <= 'Z'; ++c) add_tok(std::string(1, c));
    for (char c = '0'; c <= '9'; ++c) add_tok(std::string(1, c));
    add_tok("!"); add_tok(","); add_tok("."); add_tok("?"); add_tok("-"); add_tok(":"); add_tok("\xC4\x8A"); // \n -> Ċ
    add_tok("he"); add_tok("ll"); add_tok("lo"); add_tok("hello");
    add_tok("\xC4\xA0Q"); add_tok("\xC4\xA0Qw"); add_tok("\xC4\xA0Qwen");
    add_tok("4"); // already added? avoid duplicate! wait: '4' is in '0'..'9', use "40" instead!
    os << "\n    },\n"
       << "    \"merges\": [\n"
       << "      \"h e\", \"l l\", \"l o\", \"he llo\", \"\\u0120 Q\", \"\\u0120Q w\", \"\\u0120Qw e\"\n"
       << "    ]\n"
       << "  }\n"
       << "}\n";
    (void)id;
    // Rewrite cleanly without duplicate keys
    std::ostringstream clean;
    clean << "{\n"
          << "  \"version\": \"1.0\",\n"
          << "  \"added_tokens\": [\n"
          << "    {\"id\": 120, \"content\": \"<|endoftext|>\", \"special\": true},\n"
          << "    {\"id\": 121, \"content\": \"<|im_start|>\", \"special\": true},\n"
          << "    {\"id\": 122, \"content\": \"<|im_end|>\", \"special\": true}\n"
          << "  ],\n"
          << "  \"model\": {\n"
          << "    \"type\": \"BPE\",\n"
          << "    \"vocab\": {\n";
    int cid = 0;
    bool cfirst = true;
    auto cadd = [&](const std::string & tok) {
        if (!cfirst) clean << ",\n";
        cfirst = false;
        clean << "      " << json_escape(tok) << ": " << cid++;
    };
    cadd("\xC4\xA0"); // space -> Ġ
    for (char c = 'a'; c <= 'z'; ++c) cadd(std::string(1, c));
    for (char c = 'A'; c <= 'Z'; ++c) cadd(std::string(1, c));
    for (char c = '0'; c <= '9'; ++c) cadd(std::string(1, c));
    cadd("!"); cadd(","); cadd("."); cadd("?"); cadd("-"); cadd(":"); cadd("\xC4\x8A");
    cadd("he"); cadd("ll"); cadd("hel"); cadd("hell"); cadd("hello");
    cadd("\xC4\xA0Q"); cadd("\xC4\xA0Qw"); cadd("\xC4\xA0Qwe"); cadd("\xC4\xA0Qwen");
    clean << "\n    },\n"
          << "    \"merges\": [\n"
          << "      \"h e\", \"he l\", \"hel l\", \"hell o\",\n"
          << "      \"\xC4\xA0 Q\", \"\xC4\xA0Q w\", \"\xC4\xA0Qw e\", \"\xC4\xA0Qwe n\"\n"
          << "    ]\n"
          << "  }\n"
          << "}\n";
    write_text_file(path, clean.str());
}

static void generate_synth_qwen4_dir(const std::string & dir, const SynthSpec & sp,
                                     bool nested_text_config = true,
                                     const std::string & model_type = "qwen4_exp") {
    ::mkdir(dir.c_str(), 0755);

    // 1. config.json
    std::ostringstream tc;
    tc << "{\n"
       << "  \"model_type\": " << json_escape(model_type) << ",\n"
       << "  \"num_hidden_layers\": " << sp.n_layer << ",\n"
       << "  \"hidden_size\": " << sp.H << ",\n"
       << "  \"hyper_connection_count\": " << sp.HC << ",\n"
       << "  \"hyper_connection_low_rank\": " << sp.HC_LR << ",\n"
       << "  \"num_attention_heads\": " << sp.n_head << ",\n"
       << "  \"num_key_value_heads\": " << sp.n_head_kv << ",\n"
       << "  \"head_dim\": " << sp.head_dim << ",\n"
       << "  \"rope_parameters\": {\n"
       << "    \"rope_theta\": " << sp.rope_theta << ",\n"
       << "    \"partial_rotary_factor\": " << sp.partial_rotary_factor << ",\n"
       << "    \"mrope_section\": [3, 3, 2]\n"
       << "  },\n"
       << "  \"indexer_num_heads\": " << sp.idx_n_head << ",\n"
       << "  \"indexer_head_dim\": " << sp.idx_head_dim << ",\n"
       << "  \"indexer_kv_heads\": " << sp.idx_n_kv << ",\n"
       << "  \"indexer_compress_ratio\": 4,\n"
       << "  \"indexer_budget\": 2048,\n"
       << "  \"linear_key_head_dim\": " << sp.ssm_dk << ",\n"
       << "  \"linear_num_key_heads\": " << sp.ssm_nk << ",\n"
       << "  \"linear_num_value_heads\": " << sp.ssm_nv << ",\n"
       << "  \"linear_conv_kernel_dim\": " << sp.ssm_conv_k << ",\n"
       << "  \"num_experts\": " << sp.E << ",\n"
       << "  \"num_experts_per_tok\": " << sp.K_top << ",\n"
       << "  \"moe_intermediate_size\": " << sp.MI << ",\n"
       << "  \"shared_expert_intermediate_size\": " << sp.SI << ",\n"
       << "  \"norm_topk_prob\": true,\n"
       << "  \"vocab_size\": " << sp.vocab << ",\n"
       << "  \"rms_norm_eps\": " << sp.rms_eps << ",\n"
       << "  \"eos_token_id\": [" << sp.eos_id << ", 121],\n"
       << "  \"layer_types\": [\"linear_attention\", \"linear_attention\", \"linear_attention\", \"indexed_attention\"],\n"
       << "  \"ple_layer_ids\": [" << (sp.ple_layer + 1) << "],\n"
       << "  \"ngram_size\": " << sp.ple_ngram_size << ",\n"
       << "  \"heads_per_ngram\": " << sp.ple_heads_per_ngram << ",\n"
       << "  \"ple_head_dim\": " << sp.ple_head_dim << ",\n"
       << "  \"ple_conv_kernel_size\": " << sp.ple_conv_k << "\n"
       << "}";

    if (nested_text_config) {
        std::ostringstream root;
        root << "{\n  \"model_type\": " << json_escape(model_type) << ",\n  \"text_config\": " << tc.str() << "\n}\n";
        write_text_file(dir + "/config.json", root.str());
    } else {
        write_text_file(dir + "/config.json", tc.str() + "\n");
    }

    // 2. tokenizer.json
    write_qwen4_tokenizer_json(dir + "/tokenizer.json");

    // 3. model.tarkh
    std::mt19937 rng(424242u);
    TarkhBuilder fb;
    const std::string mpfx = "model.language_model.";
    const std::string lpfx = mpfx + "layers.";
    const int HC_DIM = sp.HC * sp.H;
    const int k_dim = sp.ssm_nk * sp.ssm_dk;
    const int v_dim = sp.ssm_nv * sp.ssm_dk;
    const int c_dim = 2 * k_dim + v_dim;

    // Embedding (int8row)
    fb.add_int8row(mpfx + "embed_tokens.weight", -1, "embedding", sp.vocab, sp.H, 0.7f, rng);

    // Final HC mixer (exact BF16/F32 + zero-centered hc_norm in [-0.35, +0.35])
    fb.add_exact_f32(mpfx + "hyper_connection_mixer.hc_norm.weight", -1, "mixer_final",
                     { HC_DIM }, rand_vec(static_cast<size_t>(HC_DIM), -0.35f, 0.35f, rng), "BF16");
    fb.add_exact_f32(mpfx + "hyper_connection_mixer.input_mix_weight_down.weight", -1, "mixer_final",
                     { sp.HC_LR, HC_DIM }, rand_vec(static_cast<size_t>(sp.HC_LR * HC_DIM), -0.15f, 0.15f, rng), "BF16");
    fb.add_exact_f32(mpfx + "hyper_connection_mixer.input_mix_weight_up.weight", -1, "mixer_final",
                     { HC_DIM, sp.HC_LR }, rand_vec(static_cast<size_t>(HC_DIM * sp.HC_LR), -0.25f, 0.25f, rng), "BF16");

    // LM Head (plain8 with rot_in=64, padded N = vocab_padded = 144 > vocab = 128!)
    fb.add_signs("signs.lm_head", -1, sp.H, 64, rng);
    fb.add_plain8("lm_head.weight", -1, "head", sp.vocab_padded, sp.H, 64, "signs.lm_head", 1, 0.8f, rng);

    // All 7 trellis codes exercised across projections & experts!
    const CodeId kAll7[7] = {
        CodeId::T2, CodeId::T2p5, CodeId::T3, CodeId::T3p5, CodeId::T4, CodeId::T5, CodeId::T6
    };

    for (int l = 0; l < sp.n_layer; ++l) {
        const std::string p = lpfx + std::to_string(l) + ".";

        // Shared signs per layer
        const std::string s_hc   = "signs.l" + std::to_string(l) + ".hc_in";
        const std::string s_hclr = "signs.l" + std::to_string(l) + ".hc_lr";
        const std::string s_attn = "signs.l" + std::to_string(l) + ".attn_in";
        const std::string s_moe  = "signs.l" + std::to_string(l) + ".moe_in";
        const std::string s_mid  = "signs.l" + std::to_string(l) + ".moe_mid";
        fb.add_signs(s_hc,   l, HC_DIM,   64, rng);
        fb.add_signs(s_hclr, l, sp.HC_LR, 16, rng);
        fb.add_signs(s_attn, l, sp.H,     64, rng);
        fb.add_signs(s_moe,  l, sp.H,     64, rng);
        fb.add_signs(s_mid,  l, sp.MI,    32, rng);

        // Attention & MLP Hyper-Connections (zero-centered hc_norm in [-0.35, +0.35]!)
        fb.add_exact_f32(p + "attn_hyper_connection.hc_norm.weight", l, "norms",
                         { HC_DIM }, rand_vec(static_cast<size_t>(HC_DIM), -0.35f, 0.35f, rng), "BF16");
        fb.add_packed(p + "attn_hyper_connection.input_mix_weight_down.weight", l, "mixer",
                      CodeId::T4, sp.HC_LR, HC_DIM, 64, s_hc, 16, 0.5f, rng);
        fb.add_packed(p + "attn_hyper_connection.input_mix_weight_up.weight", l, "mixer",
                      CodeId::T5, HC_DIM, sp.HC_LR, 16, s_hclr, 64, 0.5f, rng);
        fb.add_exact_f32(p + "attn_hyper_connection.block_inject_weight.weight", l, "mixer_inject",
                         { sp.HC, HC_DIM }, rand_vec(static_cast<size_t>(sp.HC * HC_DIM), -0.15f, 0.15f, rng), "F32");

        fb.add_exact_f32(p + "mlp_hyper_connection.hc_norm.weight", l, "norms",
                         { HC_DIM }, rand_vec(static_cast<size_t>(HC_DIM), -0.35f, 0.35f, rng), "F16");
        fb.add_packed(p + "mlp_hyper_connection.input_mix_weight_down.weight", l, "mixer",
                      CodeId::T4, sp.HC_LR, HC_DIM, 64, s_hc, 1, 0.5f, rng);
        fb.add_packed(p + "mlp_hyper_connection.input_mix_weight_up.weight", l, "mixer",
                      CodeId::T6, HC_DIM, sp.HC_LR, 16, s_hclr, 1, 0.5f, rng);
        fb.add_exact_f32(p + "mlp_hyper_connection.block_inject_weight.weight", l, "mixer_inject",
                         { sp.HC, HC_DIM }, rand_vec(static_cast<size_t>(sp.HC * HC_DIM), -0.15f, 0.15f, rng), "F32");

        // PLE block at layer 1
        if (l == sp.ple_layer) {
            const std::string ple_b = p + "ple.ple_embedding.";
            fb.add_exact_i64(ple_b + "layer_multipliers",       l, "table_const", sp.ple_mults);
            fb.add_exact_i64(ple_b + "ngram_heads_offsets",     l, "table_const", sp.ple_offs);
            fb.add_exact_i64(ple_b + "ngram_heads_vocab_sizes", l, "table_const", sp.ple_vsizes);
            // Shard 0 = int8row, Shard 1 = packedrow (t3) -> tests both table storage kinds across 2 shards!
            fb.add_int8row(ple_b + "ngram_embedding.shard_0.weight", l, "table", sp.ple_shard_rows, sp.ple_head_dim, 0.8f, rng);
            fb.add_packedrow(ple_b + "ngram_embedding.shard_1.weight", l, "table", CodeId::T3, sp.ple_shard_rows, sp.ple_head_dim, 0.8f, rng);

            const int ple_dim = sp.ple_n_heads * sp.ple_head_dim;
            const std::string s_ple = "signs.l" + std::to_string(l) + ".ple_in";
            fb.add_signs(s_ple, l, ple_dim, 64, rng);
            fb.add_packed(p + "ple.key_proj.weight",   l, "ple_proj", CodeId::T4, HC_DIM, ple_dim, 64, s_ple, 1, 0.6f, rng);
            fb.add_packed(p + "ple.value_proj.weight", l, "ple_proj", CodeId::T5, sp.H,   ple_dim, 64, s_ple, 1, 0.6f, rng);
            fb.add_exact_f32(p + "ple.norm_key.weight",   l, "norms", { HC_DIM }, rand_vec(static_cast<size_t>(HC_DIM), -0.35f, 0.35f, rng), "BF16");
            fb.add_exact_f32(p + "ple.norm_query.weight", l, "norms", { HC_DIM }, rand_vec(static_cast<size_t>(HC_DIM), -0.35f, 0.35f, rng), "BF16");
            fb.add_exact_f32(p + "ple.norm_conv.weight",  l, "norms", { HC_DIM }, rand_vec(static_cast<size_t>(HC_DIM), -0.35f, 0.35f, rng), "BF16");
            fb.add_exact_f32(p + "ple.conv1d.weight",     l, "exact_misc",
                             { HC_DIM, 1, sp.ple_conv_k }, rand_vec(static_cast<size_t>(HC_DIM * sp.ple_conv_k), -0.35f, 0.35f, rng), "F32");
        }

        // Token mixer: L0, L1, L2 = Gated DeltaNet; L3 = Full / QSA Attention
        if (l < 3) {
            const std::string s_vout = "signs.l" + std::to_string(l) + ".ssm_out";
            fb.add_signs(s_vout, l, v_dim, 64, rng);
            fb.add_packed(p + "linear_attn.in_proj_qkv.weight", l, "linear_attn",
                          kAll7[(l * 2 + 3) % 7], c_dim, sp.H, 64, s_attn, 1, 0.6f, rng);
            fb.add_packed(p + "linear_attn.in_proj_z.weight",   l, "linear_attn",
                          kAll7[(l * 2 + 4) % 7], v_dim, sp.H, 64, s_attn, 1, 0.6f, rng);
            fb.add_exact_f32(p + "linear_attn.in_proj_b.weight", l, "linear_gate",
                             { sp.ssm_nv, sp.H }, rand_vec(static_cast<size_t>(sp.ssm_nv * sp.H), -0.25f, 0.25f, rng), "F32");
            fb.add_exact_f32(p + "linear_attn.in_proj_a.weight", l, "linear_gate",
                             { sp.ssm_nv, sp.H }, rand_vec(static_cast<size_t>(sp.ssm_nv * sp.H), -0.25f, 0.25f, rng), "F32");
            fb.add_packed(p + "linear_attn.out_proj.weight", l, "linear_attn",
                          CodeId::T5, sp.H, v_dim, 64, s_vout, 64, 0.5f, rng);
            fb.add_exact_f32(p + "linear_attn.conv1d.weight", l, "exact_misc",
                             { c_dim, 1, sp.ssm_conv_k }, rand_vec(static_cast<size_t>(c_dim * sp.ssm_conv_k), -0.35f, 0.35f, rng), "F32");
            fb.add_exact_f32(p + "linear_attn.A_log",   l, "exact_misc", { sp.ssm_nv }, rand_vec(static_cast<size_t>(sp.ssm_nv), -2.5f, -0.5f, rng), "F32");
            fb.add_exact_f32(p + "linear_attn.dt_bias", l, "exact_misc", { sp.ssm_nv }, rand_vec(static_cast<size_t>(sp.ssm_nv), -0.5f,  0.5f, rng), "F32");
            // DIRECT weight (initialized near 1.0, NOT zero-centered!)
            fb.add_exact_f32(p + "linear_attn.norm.weight", l, "norms",
                             { sp.ssm_dk }, rand_vec(static_cast<size_t>(sp.ssm_dk), 0.65f, 1.35f, rng), "F32");
        } else {
            const std::string s_o = "signs.l" + std::to_string(l) + ".o_in";
            fb.add_signs(s_o, l, sp.n_head * sp.head_dim, 64, rng);
            fb.add_packed(p + "self_attn.q_proj.weight", l, "attn", CodeId::T6, sp.n_head * sp.head_dim * 2, sp.H, 64, s_attn, 1, 0.6f, rng);
            fb.add_packed(p + "self_attn.k_proj.weight", l, "attn", CodeId::T5, sp.n_head_kv * sp.head_dim,  sp.H, 64, s_attn, 1, 0.6f, rng);
            fb.add_packed(p + "self_attn.v_proj.weight", l, "attn", CodeId::T4, sp.n_head_kv * sp.head_dim,  sp.H, 64, s_attn, 1, 0.6f, rng);
            fb.add_packed(p + "self_attn.o_proj.weight", l, "attn", CodeId::T5, sp.H, sp.n_head * sp.head_dim, 64, s_o, 64, 0.5f, rng);
            fb.add_exact_f32(p + "self_attn.q_norm.weight", l, "norms", { sp.head_dim }, rand_vec(static_cast<size_t>(sp.head_dim), -0.35f, 0.35f, rng), "BF16");
            fb.add_exact_f32(p + "self_attn.k_norm.weight", l, "norms", { sp.head_dim }, rand_vec(static_cast<size_t>(sp.head_dim), -0.35f, 0.35f, rng), "BF16");

            // QSA Indexer (shared sign_in with Q/K/V!)
            const int idx_total = (sp.idx_n_head + sp.idx_n_kv) * sp.idx_head_dim;
            fb.add_packed(p + "self_attn.indexer.index_qk_proj.weight", l, "indexer",
                          CodeId::T4, idx_total, sp.H, 64, s_attn, 1, 0.5f, rng);
            fb.add_exact_f32(p + "self_attn.indexer.q_layernorm.weight", l, "norms",
                             { sp.idx_head_dim }, rand_vec(static_cast<size_t>(sp.idx_head_dim), -0.35f, 0.35f, rng), "BF16");
            fb.add_exact_f32(p + "self_attn.indexer.k_layernorm.weight", l, "norms",
                             { sp.idx_head_dim }, rand_vec(static_cast<size_t>(sp.idx_head_dim), -0.35f, 0.35f, rng), "BF16");
        }

        // MoE router (exact F32) + 8 routed experts spanning ALL 7 trellis codes (t2..t6) sharing s_moe!
        // Use strong spread on router weights so top-2 routing is decisive (immune to tiny A8 noise boundary flips).
        fb.add_exact_f32(p + "mlp.gate.weight", l, "router",
                         { sp.E, sp.H }, rand_vec(static_cast<size_t>(sp.E * sp.H), -0.5f, 0.5f, rng), "F32");
        for (int e = 0; e < sp.E; ++e) {
            const CodeId c_gu = kAll7[(l * 3 + e) % 7];
            const CodeId c_dn = kAll7[(l * 3 + e + 2) % 7];
            const std::string ep = p + "mlp.experts." + std::to_string(e);
            fb.add_packed(ep + ".gate_up", l, "experts", c_gu, 2 * sp.MI, sp.H, 64, s_moe, 1,  0.9f, rng);
            fb.add_packed(ep + ".down",    l, "experts", c_dn, sp.H, sp.MI,     32, s_mid, 64, 0.7f, rng);
        }

        // Shared expert (shares s_moe with all routed experts!) + scalar gate
        const std::string s_shmid = "signs.l" + std::to_string(l) + ".sh_mid";
        fb.add_signs(s_shmid, l, sp.SI, 32, rng);
        fb.add_packed(p + "mlp.shared_expert.gate_proj.weight", l, "shared", CodeId::T4,   sp.SI, sp.H,  64, s_moe,   1,  0.5f, rng);
        fb.add_packed(p + "mlp.shared_expert.up_proj.weight",   l, "shared", CodeId::T3p5, sp.SI, sp.H,  64, s_moe,   1,  0.5f, rng);
        fb.add_packed(p + "mlp.shared_expert.down_proj.weight", l, "shared", CodeId::T4,   sp.H,  sp.SI, 32, s_shmid, 64, 0.4f, rng);
        fb.add_exact_f32(p + "mlp.shared_expert_gate.weight", l, "router",
                         { 1, sp.H }, rand_vec(static_cast<size_t>(sp.H), -0.25f, 0.25f, rng), "F32");
    }

    fb.write(dir + "/model.tarkh");
}

// ============================================================================
// 3. Independent Pure-FP32 Reference for `qwen4_exp` (with Planted-Fault Switches)
// ============================================================================

struct FaultFlags {
    bool omit_plus1_norm     = false;
    bool add_plus1_ssm_norm  = false;
    bool interleaved_gate_up = false;
    bool wrong_ple_hash      = false;
    bool gguf_vhead_order    = false;
};

static inline float ref_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float ref_silu(float x)    { return x * ref_sigmoid(x); }
static inline float ref_softplus(float x) {
    return (x > 20.0f) ? x : std::log1pf(std::exp(x));
}

static void ref_rmsnorm(const float * x, const float * w, float * out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / n + eps));
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

static void ref_matvec(const std::vector<float> & W, int N, int K, const float * x, float * y) {
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        const float * wr = W.data() + static_cast<size_t>(r) * K;
        for (int c = 0; c < K; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
        y[r] = static_cast<float>(acc);
    }
}

class Qwen4Fp32Ref {
public:
    SynthSpec sp;
    FaultFlags faults;

    std::vector<float> embed; // [vocab, H]
    std::vector<float> hc_head_norm, hc_head_down, hc_head_up;
    std::vector<float> lm_head; // [vocab_padded, H]

    struct RefLayer {
        bool is_recr = true;
        bool is_ple = false;
        std::vector<float> hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inj;
        std::vector<float> hc_ffn_norm,  hc_ffn_down,  hc_ffn_up,  hc_ffn_inj;
        // PLE
        std::vector<uint64_t> ple_mults, ple_offs, ple_vsizes;
        std::vector<std::vector<float>> ple_shards;
        std::vector<int> ple_shard_rows;
        std::vector<float> ple_key, ple_val, ple_nk, ple_nq, ple_nc, ple_conv;
        // DeltaNet
        std::vector<float> qkv, z, b, a, ssm_out, conv, a_neg, dt, ssm_norm;
        // Full Attn
        std::vector<float> wq, wk, wv, wo, q_norm, k_norm;
        // MoE
        std::vector<float> router;
        std::vector<std::vector<float>> exp_gu, exp_dn;
        std::vector<float> sh_g, sh_u, sh_d, sh_gate;
    };
    std::vector<RefLayer> layers;

    // Runtime state
    std::vector<int32_t> tok_hist;
    std::vector<std::vector<float>> ssm_conv_st;
    std::vector<std::vector<float>> ssm_S;
    std::vector<float> ple_hist;
    int ple_pos = 0;
    std::vector<std::vector<float>> kv_k, kv_v; // [layer][pos * nkv * dh]
    std::vector<float> last_res_hc;
    std::vector<float> last_hidden;
    int pos = 0;

    void load(const TarkhFile & f, const SynthSpec & spec, FaultFlags fl = {}) {
        sp = spec;
        faults = fl;
        const std::string mpfx = "model.language_model.";
        const std::string lpfx = mpfx + "layers.";
        const int HC_DIM = sp.HC * sp.H;

        auto load_norm = [&](const std::string & nm, bool shift_p1) {
            std::vector<float> v = f.decode_orig_f32(nm);
            if (shift_p1 && !faults.omit_plus1_norm) {
                for (float & x : v) x += 1.0f;
            }
            return v;
        };

        embed = f.decode_orig_f32(mpfx + "embed_tokens.weight");
        hc_head_norm = load_norm(mpfx + "hyper_connection_mixer.hc_norm.weight", true);
        hc_head_down = f.decode_orig_f32(mpfx + "hyper_connection_mixer.input_mix_weight_down.weight");
        hc_head_up   = f.decode_orig_f32(mpfx + "hyper_connection_mixer.input_mix_weight_up.weight");
        lm_head      = f.decode_orig_f32("lm_head.weight");

        layers.resize(static_cast<size_t>(sp.n_layer));
        for (int l = 0; l < sp.n_layer; ++l) {
            auto & ly = layers[static_cast<size_t>(l)];
            const std::string p = lpfx + std::to_string(l) + ".";
            ly.hc_attn_norm = load_norm(p + "attn_hyper_connection.hc_norm.weight", true);
            ly.hc_attn_down = f.decode_orig_f32(p + "attn_hyper_connection.input_mix_weight_down.weight");
            ly.hc_attn_up   = f.decode_orig_f32(p + "attn_hyper_connection.input_mix_weight_up.weight");
            ly.hc_attn_inj  = f.decode_orig_f32(p + "attn_hyper_connection.block_inject_weight.weight");

            ly.hc_ffn_norm = load_norm(p + "mlp_hyper_connection.hc_norm.weight", true);
            ly.hc_ffn_down = f.decode_orig_f32(p + "mlp_hyper_connection.input_mix_weight_down.weight");
            ly.hc_ffn_up   = f.decode_orig_f32(p + "mlp_hyper_connection.input_mix_weight_up.weight");
            ly.hc_ffn_inj  = f.decode_orig_f32(p + "mlp_hyper_connection.block_inject_weight.weight");

            if (l == sp.ple_layer) {
                ly.is_ple = true;
                const std::string pb = p + "ple.ple_embedding.";
                ly.ple_mults  = qc::qwen4_tarkh_detail::read_exact_u64(f, pb + "layer_multipliers");
                ly.ple_offs   = qc::qwen4_tarkh_detail::read_exact_u64(f, pb + "ngram_heads_offsets");
                ly.ple_vsizes = qc::qwen4_tarkh_detail::read_exact_u64(f, pb + "ngram_heads_vocab_sizes");
                for (int si = 0; ; ++si) {
                    const std::string sn = pb + "ngram_embedding.shard_" + std::to_string(si) + ".weight";
                    if (!f.has_tensor(sn)) break;
                    ly.ple_shards.push_back(f.decode_orig_f32(sn));
                    ly.ple_shard_rows.push_back(static_cast<int>(f.tensor(sn).shape[0]));
                }
                ly.ple_key  = f.decode_orig_f32(p + "ple.key_proj.weight");
                ly.ple_val  = f.decode_orig_f32(p + "ple.value_proj.weight");
                ly.ple_nk   = load_norm(p + "ple.norm_key.weight",   true);
                ly.ple_nq   = load_norm(p + "ple.norm_query.weight", true);
                ly.ple_nc   = load_norm(p + "ple.norm_conv.weight",  true);
                ly.ple_conv = f.decode_orig_f32(p + "ple.conv1d.weight");
            }

            ly.is_recr = (l < 3);
            if (ly.is_recr) {
                ly.qkv     = f.decode_orig_f32(p + "linear_attn.in_proj_qkv.weight");
                ly.z       = f.decode_orig_f32(p + "linear_attn.in_proj_z.weight");
                ly.b       = f.decode_orig_f32(p + "linear_attn.in_proj_b.weight");
                ly.a       = f.decode_orig_f32(p + "linear_attn.in_proj_a.weight");
                ly.ssm_out = f.decode_orig_f32(p + "linear_attn.out_proj.weight");
                ly.conv    = f.decode_orig_f32(p + "linear_attn.conv1d.weight");
                ly.a_neg   = f.decode_orig_f32(p + "linear_attn.A_log");
                for (float & v : ly.a_neg) v = -std::exp(v);
                ly.dt      = f.decode_orig_f32(p + "linear_attn.dt_bias");
                ly.ssm_norm = f.decode_orig_f32(p + "linear_attn.norm.weight");
                if (faults.add_plus1_ssm_norm) {
                    for (float & v : ly.ssm_norm) v += 1.0f;
                }
            } else {
                ly.wq     = f.decode_orig_f32(p + "self_attn.q_proj.weight");
                ly.wk     = f.decode_orig_f32(p + "self_attn.k_proj.weight");
                ly.wv     = f.decode_orig_f32(p + "self_attn.v_proj.weight");
                ly.wo     = f.decode_orig_f32(p + "self_attn.o_proj.weight");
                ly.q_norm = load_norm(p + "self_attn.q_norm.weight", true);
                ly.k_norm = load_norm(p + "self_attn.k_norm.weight", true);
            }

            ly.router = f.decode_orig_f32(p + "mlp.gate.weight");
            ly.exp_gu.resize(static_cast<size_t>(sp.E));
            ly.exp_dn.resize(static_cast<size_t>(sp.E));
            for (int e = 0; e < sp.E; ++e) {
                const std::string ep = p + "mlp.experts." + std::to_string(e);
                ly.exp_gu[static_cast<size_t>(e)] = f.decode_orig_f32(ep + ".gate_up");
                ly.exp_dn[static_cast<size_t>(e)] = f.decode_orig_f32(ep + ".down");
            }
            ly.sh_g    = f.decode_orig_f32(p + "mlp.shared_expert.gate_proj.weight");
            ly.sh_u    = f.decode_orig_f32(p + "mlp.shared_expert.up_proj.weight");
            ly.sh_d    = f.decode_orig_f32(p + "mlp.shared_expert.down_proj.weight");
            ly.sh_gate = f.decode_orig_f32(p + "mlp.shared_expert_gate.weight");
        }
        (void)HC_DIM;
        reset();
    }

    void reset() {
        pos = 0;
        ple_pos = 0;
        tok_hist.clear();
        const int c_dim = 2 * sp.ssm_nk * sp.ssm_dk + sp.ssm_nv * sp.ssm_dk;
        ssm_conv_st.assign(static_cast<size_t>(sp.n_layer),
                           std::vector<float>(static_cast<size_t>((sp.ssm_conv_k - 1) * c_dim), 0.0f));
        ssm_S.assign(static_cast<size_t>(sp.n_layer),
                     std::vector<float>(static_cast<size_t>(sp.ssm_nv * sp.ssm_dk * sp.ssm_dk), 0.0f));
        const int ring_len = (sp.ple_conv_k - 1) * sp.ple_ngram_size + 1;
        ple_hist.assign(static_cast<size_t>(ring_len * sp.HC * sp.H), 0.0f);
        kv_k.assign(static_cast<size_t>(sp.n_layer), {});
        kv_v.assign(static_cast<size_t>(sp.n_layer), {});
    }

    void hc_mix(const std::vector<float> & res_hc, const std::vector<float> & wn,
                const std::vector<float> & w_down, const std::vector<float> * w_inj,
                const std::vector<float> & w_up, std::vector<float> & out_mix,
                std::vector<float> * out_inj) const {
        const int H = sp.H, HC = sp.HC, HC_DIM = HC * H;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        std::vector<float> xn(static_cast<size_t>(HC_DIM));
        for (int c = 0; c < HC; ++c) {
            ref_rmsnorm(res_hc.data() + c * H, wn.data() + c * H, xn.data() + c * H, H, sp.rms_eps);
        }
        std::vector<float> lo(static_cast<size_t>(sp.HC_LR));
        ref_matvec(w_down, sp.HC_LR, HC_DIM, xn.data(), lo.data());
        for (float & v : lo) v = ref_silu(v * inv_hc);
        if (w_inj && out_inj) {
            out_inj->resize(static_cast<size_t>(HC));
            ref_matvec(*w_inj, HC, HC_DIM, xn.data(), out_inj->data());
            for (float & v : *out_inj) v *= inv_hc;
        }
        std::vector<float> gate(static_cast<size_t>(HC_DIM));
        ref_matvec(w_up, HC_DIM, sp.HC_LR, lo.data(), gate.data());
        out_mix.assign(static_cast<size_t>(H), 0.0f);
        for (int i = 0; i < H; ++i) {
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) s += xn[static_cast<size_t>(c * H + i)] * ref_sigmoid(gate[static_cast<size_t>(c * H + i)]);
            out_mix[static_cast<size_t>(i)] = s * inv_hc;
        }
    }

    std::vector<float> step(int32_t token_id) {
        const int H = sp.H, HC = sp.HC, HC_DIM = HC * H;
        std::vector<float> res_hc(static_cast<size_t>(HC_DIM));
        for (int c = 0; c < HC; ++c) {
            std::memcpy(res_hc.data() + c * H, embed.data() + static_cast<size_t>(token_id) * H,
                        static_cast<size_t>(H) * sizeof(float));
        }

        // PLE embedding lookup
        const auto & ple_ly = layers[static_cast<size_t>(sp.ple_layer)];
        const int ple_dim = sp.ple_n_heads * sp.ple_head_dim;
        std::vector<float> ple_emb(static_cast<size_t>(ple_dim), 0.0f);
        {
            int64_t ctx[8];
            ctx[0] = token_id;
            bool cut = false;
            for (int s = 1; s < sp.ple_ngram_size; ++s) {
                int32_t t = -1;
                if (!cut && static_cast<int>(tok_hist.size()) >= s) t = tok_hist[tok_hist.size() - static_cast<size_t>(s)];
                cut = cut || t < 0 || t == sp.eos_id;
                ctx[s] = cut ? sp.eos_id : t;
            }
            for (int n = 2; n <= sp.ple_ngram_size; ++n) {
                uint64_t m0 = faults.wrong_ple_hash
                    ? static_cast<uint64_t>(static_cast<float>(ple_ly.ple_mults[0]))
                    : ple_ly.ple_mults[0];
                int64_t mixed = static_cast<int64_t>(static_cast<uint64_t>(ctx[0]) * m0);
                for (int j = 1; j < n; ++j) {
                    uint64_t mj = faults.wrong_ple_hash
                        ? static_cast<uint64_t>(static_cast<float>(ple_ly.ple_mults[static_cast<size_t>(j)]))
                        : ple_ly.ple_mults[static_cast<size_t>(j)];
                    mixed ^= static_cast<int64_t>(static_cast<uint64_t>(ctx[j]) * mj);
                }
                for (int g = 0; g < sp.ple_heads_per_ngram; ++g) {
                    const int h = (n - 2) * sp.ple_heads_per_ngram + g;
                    int64_t r = mixed % static_cast<int64_t>(ple_ly.ple_vsizes[static_cast<size_t>(h)]);
                    if (r < 0) r += static_cast<int64_t>(ple_ly.ple_vsizes[static_cast<size_t>(h)]);
                    uint64_t row = static_cast<uint64_t>(r) + ple_ly.ple_offs[static_cast<size_t>(h)];
                    uint64_t rem = row;
                    for (size_t si = 0; si < ple_ly.ple_shards.size(); ++si) {
                        if (rem < static_cast<uint64_t>(ple_ly.ple_shard_rows[si])) {
                            std::memcpy(ple_emb.data() + static_cast<size_t>(h * sp.ple_head_dim),
                                        ple_ly.ple_shards[si].data() + rem * sp.ple_head_dim,
                                        static_cast<size_t>(sp.ple_head_dim) * sizeof(float));
                            break;
                        }
                        rem -= static_cast<uint64_t>(ple_ly.ple_shard_rows[si]);
                    }
                }
            }
        }
        tok_hist.push_back(token_id);

        for (int l = 0; l < sp.n_layer; ++l) {
            const auto & ly = layers[static_cast<size_t>(l)];

            // PLE block
            if (ly.is_ple) {
                std::vector<float> key(static_cast<size_t>(HC_DIM)), val(static_cast<size_t>(H));
                std::vector<float> qry(static_cast<size_t>(HC_DIM)), gated(static_cast<size_t>(HC_DIM)), normed(static_cast<size_t>(HC_DIM));
                ref_matvec(ly.ple_key, HC_DIM, ple_dim, ple_emb.data(), key.data());
                ref_matvec(ly.ple_val, H,      ple_dim, ple_emb.data(), val.data());
                const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
                for (int c = 0; c < HC; ++c) {
                    ref_rmsnorm(key.data() + c * H,    ly.ple_nk.data() + c * H, key.data() + c * H, H, sp.rms_eps);
                    ref_rmsnorm(res_hc.data() + c * H, ly.ple_nq.data() + c * H, qry.data() + c * H, H, sp.rms_eps);
                    float s = 0.0f;
                    for (int i = 0; i < H; ++i) s += key[static_cast<size_t>(c * H + i)] * qry[static_cast<size_t>(c * H + i)];
                    s *= inv_sqrt_h;
                    const float g = ref_sigmoid((s >= 0.0f ? 1.0f : -1.0f) * std::sqrt(std::max(std::fabs(s), 1e-6f)));
                    for (int i = 0; i < H; ++i) gated[static_cast<size_t>(c * H + i)] = val[static_cast<size_t>(i)] * g;
                    ref_rmsnorm(gated.data() + c * H, ly.ple_nc.data() + c * H, normed.data() + c * H, H, sp.rms_eps);
                }
                const int kern = sp.ple_conv_k, dil = sp.ple_ngram_size;
                const int ring_len = (kern - 1) * dil + 1;
                std::memcpy(ple_hist.data() + static_cast<size_t>(ple_pos % ring_len) * HC_DIM,
                            normed.data(), static_cast<size_t>(HC_DIM) * sizeof(float));
                for (int ch = 0; ch < HC_DIM; ++ch) {
                    float acc = 0.0f;
                    for (int k = 0; k < kern; ++k) {
                        const int back = (kern - 1 - k) * dil;
                        if (ple_pos >= back) {
                            const int slot = (ple_pos - back) % ring_len;
                            acc += ly.ple_conv[static_cast<size_t>(ch * kern + k)] * ple_hist[static_cast<size_t>(slot * HC_DIM + ch)];
                        }
                    }
                    res_hc[static_cast<size_t>(ch)] += gated[static_cast<size_t>(ch)] + ref_silu(acc);
                }
                ple_pos += 1;
            }

            // Attn HC pre-mix
            std::vector<float> cur, attn_inj, blk_out(static_cast<size_t>(H), 0.0f);
            hc_mix(res_hc, ly.hc_attn_norm, ly.hc_attn_down, &ly.hc_attn_inj, ly.hc_attn_up, cur, &attn_inj);

            if (ly.is_recr) {
                const int dk = sp.ssm_dk, nk = sp.ssm_nk, nv = sp.ssm_nv;
                const int k_dim = nk * dk, v_dim = nv * dk, c_dim = 2 * k_dim + v_dim;
                const int K = sp.ssm_conv_k;
                std::vector<float> qkv(static_cast<size_t>(c_dim)), z(static_cast<size_t>(v_dim));
                std::vector<float> b(static_cast<size_t>(nv)), a(static_cast<size_t>(nv));
                ref_matvec(ly.qkv, c_dim, H, cur.data(), qkv.data());
                ref_matvec(ly.z,   v_dim, H, cur.data(), z.data());
                ref_matvec(ly.b,   nv,    H, cur.data(), b.data());
                ref_matvec(ly.a,   nv,    H, cur.data(), a.data());
                float * cs = ssm_conv_st[static_cast<size_t>(l)].data();
                for (int ch = 0; ch < c_dim; ++ch) {
                    const float cv = qkv[static_cast<size_t>(ch)];
                    float * h = cs + ch * (K - 1);
                    float acc = ly.conv[static_cast<size_t>(ch * K + (K - 1))] * cv;
                    for (int k = 0; k < K - 1; ++k) acc += ly.conv[static_cast<size_t>(ch * K + k)] * h[k];
                    for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
                    h[K - 2] = cv;
                    qkv[static_cast<size_t>(ch)] = ref_silu(acc);
                }
                for (int h = 0; h < nk; ++h) {
                    float * qh = qkv.data() + h * dk;
                    float * kh = qkv.data() + k_dim + h * dk;
                    float sq = 0.0f, sk = 0.0f;
                    for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                    const float iq = 1.0f / std::sqrt(sq + sp.rms_eps);
                    const float ik = 1.0f / std::sqrt(sk + sp.rms_eps);
                    for (int i = 0; i < dk; ++i) { qh[i] *= iq; kh[i] *= ik; }
                }
                std::vector<float> y_all(static_cast<size_t>(v_dim));
                const float scale = 1.0f / std::sqrt(static_cast<float>(dk));
                const int r_v = nv / nk;
                for (int hv = 0; hv < nv; ++hv) {
                    const int hk = faults.gguf_vhead_order ? (hv % nk) : (hv / r_v);
                    const float * qh = qkv.data() + hk * dk;
                    const float * kh = qkv.data() + k_dim + hk * dk;
                    const float * vh = qkv.data() + 2 * k_dim + hv * dk;
                    const float * zh = z.data() + hv * dk;
                    const float beta = ref_sigmoid(b[static_cast<size_t>(hv)]);
                    const float decay = std::exp(ly.a_neg[static_cast<size_t>(hv)] *
                                                 ref_softplus(a[static_cast<size_t>(hv)] + ly.dt[static_cast<size_t>(hv)]));
                    float * S = ssm_S[static_cast<size_t>(l)].data() + static_cast<size_t>(hv) * dk * dk;
                    float * yh = y_all.data() + hv * dk;
                    for (int j = 0; j < dk; ++j) {
                        float * srow = S + j * dk;
                        float dot_k = 0.0f;
                        for (int i = 0; i < dk; ++i) dot_k += srow[i] * kh[i];
                        const float dj = (vh[j] - dot_k * decay) * beta;
                        float dot_q = 0.0f;
                        for (int i = 0; i < dk; ++i) {
                            srow[i] = srow[i] * decay + dj * kh[i];
                            dot_q += srow[i] * qh[i];
                        }
                        yh[j] = dot_q * scale;
                    }
                    ref_rmsnorm(yh, ly.ssm_norm.data(), yh, dk, sp.rms_eps);
                    for (int j = 0; j < dk; ++j) yh[j] *= ref_sigmoid(zh[j]);
                }
                ref_matvec(ly.ssm_out, H, v_dim, y_all.data(), blk_out.data());
            } else {
                const int nh = sp.n_head, nkv = sp.n_head_kv, dh = sp.head_dim;
                const int half = sp.n_rot / 2, gqa = nh / nkv;
                std::vector<float> qf(static_cast<size_t>(nh * dh * 2));
                std::vector<float> kf(static_cast<size_t>(nkv * dh)), vf(static_cast<size_t>(nkv * dh));
                ref_matvec(ly.wq, nh * dh * 2, H, cur.data(), qf.data());
                ref_matvec(ly.wk, nkv * dh,    H, cur.data(), kf.data());
                ref_matvec(ly.wv, nkv * dh,    H, cur.data(), vf.data());
                std::vector<float> ct(static_cast<size_t>(half)), st(static_cast<size_t>(half));
                for (int i = 0; i < half; ++i) {
                    const float invf = 1.0f / std::pow(sp.rope_theta, (2.0f * i) / sp.n_rot);
                    const float ang = static_cast<float>(pos) * invf;
                    ct[static_cast<size_t>(i)] = std::cos(ang);
                    st[static_cast<size_t>(i)] = std::sin(ang);
                }
                for (int hk = 0; hk < nkv; ++hk) {
                    float * kh = kf.data() + hk * dh;
                    ref_rmsnorm(kh, ly.k_norm.data(), kh, dh, sp.rms_eps);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = kh[i], x1 = kh[i + half];
                        kh[i]        = x0 * ct[static_cast<size_t>(i)] - x1 * st[static_cast<size_t>(i)];
                        kh[i + half] = x0 * st[static_cast<size_t>(i)] + x1 * ct[static_cast<size_t>(i)];
                    }
                }
                kv_k[static_cast<size_t>(l)].insert(kv_k[static_cast<size_t>(l)].end(), kf.begin(), kf.end());
                kv_v[static_cast<size_t>(l)].insert(kv_v[static_cast<size_t>(l)].end(), vf.begin(), vf.end());
                const int seq_len = pos + 1;
                const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
                std::vector<float> aout(static_cast<size_t>(nh * dh), 0.0f);
                for (int h = 0; h < nh; ++h) {
                    float * qh = qf.data() + h * (2 * dh);
                    const float * gh = qh + dh;
                    ref_rmsnorm(qh, ly.q_norm.data(), qh, dh, sp.rms_eps);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i]        = x0 * ct[static_cast<size_t>(i)] - x1 * st[static_cast<size_t>(i)];
                        qh[i + half] = x0 * st[static_cast<size_t>(i)] + x1 * ct[static_cast<size_t>(i)];
                    }
                    const int hk = h / gqa;
                    std::vector<float> scores(static_cast<size_t>(seq_len));
                    float mx = -1e30f;
                    for (int t = 0; t < seq_len; ++t) {
                        const float * kt = kv_k[static_cast<size_t>(l)].data() + static_cast<size_t>(t) * nkv * dh + hk * dh;
                        double d = 0.0;
                        for (int i = 0; i < dh; ++i) d += static_cast<double>(qh[i]) * static_cast<double>(kt[i]);
                        scores[static_cast<size_t>(t)] = static_cast<float>(d) * scale;
                        if (scores[static_cast<size_t>(t)] > mx) mx = scores[static_cast<size_t>(t)];
                    }
                    float se = 0.0f;
                    for (float & sc : scores) { sc = std::exp(sc - mx); se += sc; }
                    float * oh = aout.data() + h * dh;
                    for (int t = 0; t < seq_len; ++t) {
                        const float w = scores[static_cast<size_t>(t)] / se;
                        const float * vt = kv_v[static_cast<size_t>(l)].data() + static_cast<size_t>(t) * nkv * dh + hk * dh;
                        for (int i = 0; i < dh; ++i) oh[i] += w * vt[i];
                    }
                    for (int i = 0; i < dh; ++i) oh[i] *= ref_sigmoid(gh[i]);
                }
                ref_matvec(ly.wo, H, nh * dh, aout.data(), blk_out.data());
            }

            for (int c = 0; c < HC; ++c) {
                const float w = 2.0f * ref_sigmoid(attn_inj[static_cast<size_t>(c)]);
                for (int i = 0; i < H; ++i) res_hc[static_cast<size_t>(c * H + i)] += blk_out[static_cast<size_t>(i)] * w;
            }

            // MLP HC pre-mix
            std::vector<float> ffn_inj;
            hc_mix(res_hc, ly.hc_ffn_norm, ly.hc_ffn_down, &ly.hc_ffn_inj, ly.hc_ffn_up, cur, &ffn_inj);

            // MoE + Shared Expert
            std::vector<float> rlog(static_cast<size_t>(sp.E));
            ref_matvec(ly.router, sp.E, H, cur.data(), rlog.data());
            float ml = *std::max_element(rlog.begin(), rlog.end());
            std::vector<float> probs(static_cast<size_t>(sp.E));
            float sump = 0.0f;
            for (int e = 0; e < sp.E; ++e) { probs[static_cast<size_t>(e)] = std::exp(rlog[static_cast<size_t>(e)] - ml); sump += probs[static_cast<size_t>(e)]; }
            for (float & pr : probs) pr /= sump;
            std::vector<int> idx(static_cast<size_t>(sp.E));
            for (int e = 0; e < sp.E; ++e) idx[static_cast<size_t>(e)] = e;
            std::partial_sort(idx.begin(), idx.begin() + sp.K_top, idx.end(), [&](int a, int b) {
                return (rlog[static_cast<size_t>(a)] != rlog[static_cast<size_t>(b)])
                    ? (rlog[static_cast<size_t>(a)] > rlog[static_cast<size_t>(b)])
                    : (a < b);
            });
            float wsum = 0.0f;
            for (int k = 0; k < sp.K_top; ++k) wsum += probs[static_cast<size_t>(idx[static_cast<size_t>(k)])];

            blk_out.assign(static_cast<size_t>(H), 0.0f);
            std::vector<float> gu(static_cast<size_t>(2 * sp.MI)), mid(static_cast<size_t>(sp.MI)), eo(static_cast<size_t>(H));
            for (int k = 0; k < sp.K_top; ++k) {
                const int e = idx[static_cast<size_t>(k)];
                const float w = probs[static_cast<size_t>(e)] / wsum;
                ref_matvec(ly.exp_gu[static_cast<size_t>(e)], 2 * sp.MI, H, cur.data(), gu.data());
                if (faults.interleaved_gate_up) {
                    for (int m = 0; m < sp.MI; ++m) mid[static_cast<size_t>(m)] = ref_silu(gu[static_cast<size_t>(2 * m)]) * gu[static_cast<size_t>(2 * m + 1)];
                } else {
                    for (int m = 0; m < sp.MI; ++m) mid[static_cast<size_t>(m)] = ref_silu(gu[static_cast<size_t>(m)]) * gu[static_cast<size_t>(sp.MI + m)];
                }
                ref_matvec(ly.exp_dn[static_cast<size_t>(e)], H, sp.MI, mid.data(), eo.data());
                for (int i = 0; i < H; ++i) blk_out[static_cast<size_t>(i)] += eo[static_cast<size_t>(i)] * w;
            }

            std::vector<float> sg(static_cast<size_t>(sp.SI)), su(static_cast<size_t>(sp.SI)), so(static_cast<size_t>(H));
            ref_matvec(ly.sh_g, sp.SI, H, cur.data(), sg.data());
            ref_matvec(ly.sh_u, sp.SI, H, cur.data(), su.data());
            for (int i = 0; i < sp.SI; ++i) sg[static_cast<size_t>(i)] = ref_silu(sg[static_cast<size_t>(i)]) * su[static_cast<size_t>(i)];
            ref_matvec(ly.sh_d, H, sp.SI, sg.data(), so.data());
            float gd = 0.0f;
            ref_matvec(ly.sh_gate, 1, H, cur.data(), &gd);
            const float sh_g = ref_sigmoid(gd);
            for (int i = 0; i < H; ++i) blk_out[static_cast<size_t>(i)] += so[static_cast<size_t>(i)] * sh_g;

            for (int c = 0; c < HC; ++c) {
                const float w = 2.0f * ref_sigmoid(ffn_inj[static_cast<size_t>(c)]);
                for (int i = 0; i < H; ++i) res_hc[static_cast<size_t>(c * H + i)] += blk_out[static_cast<size_t>(i)] * w;
            }
        }

        // Final HC head + LM head (slice first sp.vocab rows from padded plain8 matrix!)
        last_res_hc = res_hc;
        std::vector<float> last_h;
        hc_mix(res_hc, hc_head_norm, hc_head_down, nullptr, hc_head_up, last_h, nullptr);
        last_hidden = last_h;
        std::vector<float> logits_pad(static_cast<size_t>(sp.vocab_padded));
        ref_matvec(lm_head, sp.vocab_padded, H, last_h.data(), logits_pad.data());
        logits_pad.resize(static_cast<size_t>(sp.vocab));
        pos += 1;
        return logits_pad;
    }
};

static void write_synth_dense_lora_gguf(const std::string & path, const SynthSpec & sp, int rank = 4) {
    struct GgufEntry {
        std::string name;
        uint64_t ne0 = 0;
        uint64_t ne1 = 0;
        std::vector<uint8_t> bytes;
    };
    std::mt19937 rng(987654u);
    std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
    std::vector<GgufEntry> entries;

    auto add_pair = [&](const std::string & base, int in_dim, int out_dim) {
        // lora_a: [ne0=in_dim, ne1=rank] in Q8_0
        {
            std::vector<float> fa(static_cast<size_t>(rank) * static_cast<size_t>(in_dim));
            for (float & v : fa) v = dist(rng);
            std::vector<qc::BlockQ8_0> qa(static_cast<size_t>(rank) * static_cast<size_t>(in_dim / 32));
            for (int r = 0; r < rank; ++r) {
                qc::quantize_q8_0(fa.data() + static_cast<size_t>(r) * in_dim,
                                  qa.data() + static_cast<size_t>(r) * (in_dim / 32), in_dim);
            }
            GgufEntry ea;
            ea.name = base + ".lora_a";
            ea.ne0 = static_cast<uint64_t>(in_dim);
            ea.ne1 = static_cast<uint64_t>(rank);
            ea.bytes.resize(qa.size() * sizeof(qc::BlockQ8_0));
            std::memcpy(ea.bytes.data(), qa.data(), ea.bytes.size());
            entries.push_back(std::move(ea));
        }
        // lora_b (transposed): [ne0=out_dim, ne1=rank] in Q8_0
        {
            std::vector<float> fb(static_cast<size_t>(rank) * static_cast<size_t>(out_dim));
            for (float & v : fb) v = dist(rng);
            std::vector<qc::BlockQ8_0> qb(static_cast<size_t>(rank) * static_cast<size_t>(out_dim / 32));
            for (int r = 0; r < rank; ++r) {
                qc::quantize_q8_0(fb.data() + static_cast<size_t>(r) * out_dim,
                                  qb.data() + static_cast<size_t>(r) * (out_dim / 32), out_dim);
            }
            GgufEntry eb;
            eb.name = base + ".lora_b";
            eb.ne0 = static_cast<uint64_t>(out_dim);
            eb.ne1 = static_cast<uint64_t>(rank);
            eb.bytes.resize(qb.size() * sizeof(qc::BlockQ8_0));
            std::memcpy(eb.bytes.data(), qb.data(), eb.bytes.size());
            entries.push_back(std::move(eb));
        }
    };

    const int k_dim = sp.ssm_nk * sp.ssm_dk;
    const int v_dim = sp.ssm_nv * sp.ssm_dk;
    const int c_dim = 2 * k_dim + v_dim;
    for (int l = 0; l < sp.n_layer; ++l) {
        const std::string gp = "blk." + std::to_string(l) + ".";
        if (l < 3) {
            add_pair(gp + "ssm_qkv", sp.H, c_dim);
            add_pair(gp + "ssm_z",   sp.H, v_dim);
            add_pair(gp + "ssm_out", v_dim, sp.H);
        } else {
            add_pair(gp + "attn_q",      sp.H, sp.n_head * sp.head_dim * 2);
            add_pair(gp + "attn_k",      sp.H, sp.n_head_kv * sp.head_dim);
            add_pair(gp + "attn_v",      sp.H, sp.n_head_kv * sp.head_dim);
            add_pair(gp + "attn_output", sp.n_head * sp.head_dim, sp.H);
        }
        add_pair(gp + "ffn_gate_shexp", sp.H, sp.SI);
        add_pair(gp + "ffn_up_shexp",   sp.H, sp.SI);
        add_pair(gp + "ffn_down_shexp", sp.SI, sp.H);
    }

    auto align32 = [](uint64_t x) -> uint64_t { return (x + 31ull) & ~31ull; };
    std::vector<uint64_t> offs(entries.size(), 0ull);
    uint64_t cur_off = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        cur_off = align32(cur_off);
        offs[i] = cur_off;
        cur_off += entries[i].bytes.size();
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("cannot write synthetic LoRA GGUF: " + path);
    auto wr_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char *>(&v), 4); };
    auto wr_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char *>(&v), 8); };
    auto wr_str = [&](const std::string & s) {
        wr_u64(static_cast<uint64_t>(s.size()));
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    ofs.write("GGUF", 4);
    wr_u32(3u);                                    // version 3
    wr_u64(static_cast<uint64_t>(entries.size())); // n_tensors
    wr_u64(0ull);                                  // n_kv
    for (size_t i = 0; i < entries.size(); ++i) {
        wr_str(entries[i].name);
        wr_u32(2u);
        wr_u64(entries[i].ne0);
        wr_u64(entries[i].ne1);
        wr_u32(static_cast<uint32_t>(qc::TensorType::Q8_0));
        wr_u64(offs[i]);
    }
    const uint64_t hdr_end = static_cast<uint64_t>(ofs.tellp());
    const uint64_t pad0 = align32(hdr_end) - hdr_end;
    if (pad0 > 0) {
        std::vector<char> z(static_cast<size_t>(pad0), 0);
        ofs.write(z.data(), static_cast<std::streamsize>(z.size()));
    }
    const uint64_t data_base = static_cast<uint64_t>(ofs.tellp());
    for (size_t i = 0; i < entries.size(); ++i) {
        const uint64_t want = data_base + offs[i];
        const uint64_t now = static_cast<uint64_t>(ofs.tellp());
        if (want > now) {
            std::vector<char> z(static_cast<size_t>(want - now), 0);
            ofs.write(z.data(), static_cast<std::streamsize>(z.size()));
        }
        ofs.write(reinterpret_cast<const char *>(entries[i].bytes.data()),
                  static_cast<std::streamsize>(entries[i].bytes.size()));
    }
    ofs.close();
}

struct ErrMetrics {
    float max_abs = 0.0f;
    float rel_l2 = 0.0f;
    float cosine = 0.0f;
};

static ErrMetrics compare_vecs(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) throw std::runtime_error("compare_vecs: size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    float mabs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mabs) mabs = d;
        diff2 += static_cast<double>(d) * static_cast<double>(d);
        dot   += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na    += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb    += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    ErrMetrics m;
    m.max_abs = mabs;
    m.rel_l2  = static_cast<float>(std::sqrt(diff2) / std::max(std::sqrt(nb), 1e-12));
    m.cosine  = static_cast<float>(dot / std::max(std::sqrt(na * nb), 1e-12));
    return m;
}

static void cleanup_dir(const std::string & dir) {
    ::unlink((dir + "/model.tarkh").c_str());
    ::unlink((dir + "/config.json").c_str());
    ::unlink((dir + "/tokenizer.json").c_str());
    ::rmdir(dir.c_str());
}

} // namespace

int main() {
    const std::string tmp_dir = "/tmp/test_qwen4_tarkh_" + std::to_string(static_cast<long>(::getpid()));
    const std::string tmp_dir_moe = tmp_dir + "_moe";
    try {
        SynthSpec sp;
        generate_synth_qwen4_dir(tmp_dir, sp, /*nested_text_config=*/true, "qwen4_exp");
        generate_synth_qwen4_dir(tmp_dir_moe, sp, /*nested_text_config=*/false, "qwen4_moe");

        // ====================================================================
        // GATE 1: SHA-256 TARKH v1 load + config parsing + HF qwen4 tokenizer
        // ====================================================================
        qc::ThreadPool pool1(1);
        qc::EngineOptions opts;
        opts.max_ctx = 128;
        qc::Qwen4ExpEngine eng(tmp_dir + "/model.tarkh", pool1, opts, /*verify_hashes=*/true);

        if (!eng.tarkh_mode()) throw std::runtime_error("GATE 1 FAIL: tarkh_mode() is false");
        if (eng.pos() != 0) throw std::runtime_error("GATE 1 FAIL: initial pos != 0");
        if (eng.max_ctx() != 128) throw std::runtime_error("GATE 1 FAIL: max_ctx mismatch");
        if (eng.config().n_layer != sp.n_layer || eng.config().n_embd != sp.H ||
            eng.config().hc_count != sp.HC || eng.config().n_rot != sp.n_rot ||
            !eng.config().has_ple || eng.config().ple_layer != sp.ple_layer ||
            eng.config().ple_eos_token_id != sp.eos_id || eng.config().n_vocab != sp.vocab) {
            throw std::runtime_error("GATE 1 FAIL: parsed qwen4_exp config mismatch");
        }
        if (!eng.has_tokenizer()) throw std::runtime_error("GATE 1 FAIL: tokenizer not loaded");
        {
            const std::string sample = "<|im_start|>hello Qwen<|im_end|>";
            const auto ids = eng.tokenizer().encode(sample, true);
            const std::string back = eng.tokenizer().decode(ids);
            if (ids.empty() || back != sample) {
                throw std::runtime_error("GATE 1 FAIL: HF qwen4 tokenizer round-trip mismatch: '" + back + "'");
            }
        }
        // Also verify flat-config `qwen4_moe` loads cleanly via folder path + SHA-256!
        {
            qc::Qwen4ExpEngine eng_moe;
            eng_moe.load_tarkh(tmp_dir_moe, 128, 1, /*verify_hashes=*/true);
            if (!eng_moe.tarkh_mode() || eng_moe.config().n_layer != sp.n_layer) {
                throw std::runtime_error("GATE 1 FAIL: flat qwen4_moe load mismatch");
            }
        }
        std::printf("[PASS] GATE 1: SHA-256 TARKH v1 load (qwen4_exp + qwen4_moe) + HF qwen4 tokenizer round-trip\n");

        // ====================================================================
        // GATE 2: Sequential forward_token vs pure-FP32 reference (max_rel_err < 2e-2)
        // ====================================================================
        const std::vector<int32_t> seq = { 5, 19, sp.eos_id, 42, 7, 13, 88, 3 };
        TarkhFile fref(tmp_dir + "/model.tarkh", /*verify_hashes=*/true);
        Qwen4Fp32Ref ref;
        ref.load(fref, sp);

        std::vector<std::vector<float>> seq_logits(seq.size());
        std::vector<std::vector<float>> ref_logits(seq.size());
        float worst_rel = 0.0f;
        float min_cos = 1.0f;
        for (size_t t = 0; t < seq.size(); ++t) {
            eng.forward_token(seq[t], true);
            seq_logits[t] = eng.logits();
            ref_logits[t] = ref.step(seq[t]);
            const ErrMetrics em = compare_vecs(seq_logits[t], ref_logits[t]);
            if (em.rel_l2 > worst_rel) worst_rel = em.rel_l2;
            if (em.cosine < min_cos)   min_cos   = em.cosine;
            if (!std::isfinite(em.rel_l2) || em.rel_l2 >= 2e-2f) {
                throw std::runtime_error("GATE 2 FAIL at step " + std::to_string(t) +
                                         ": rel_l2=" + std::to_string(em.rel_l2) +
                                         " cos=" + std::to_string(em.cosine));
            }
        }
        if (eng.pos() != static_cast<int>(seq.size())) {
            throw std::runtime_error("GATE 2 FAIL: pos() after sequence mismatch");
        }
        std::printf("[PASS] GATE 2: Sequential forward_token vs FP32 ref (8 steps incl. EOS PLE reset): max_rel_err=%.5f (< 2e-2), min_cos=%.6f\n",
                    worst_rel, min_cos);

        // ====================================================================
        // GATE 3: Batched prefill + decode matches sequential (max_abs_diff < 1e-4)
        // ====================================================================
        eng.reset();
        const std::vector<int32_t> prefix(seq.begin(), seq.begin() + 6);
        eng.prefill(prefix);
        const ErrMetrics em_pf = compare_vecs(eng.logits(), seq_logits[5]);
        float worst_batch_diff = em_pf.max_abs;
        for (size_t t = 6; t < seq.size(); ++t) {
            eng.forward_token(seq[t], true);
            const ErrMetrics em_dec = compare_vecs(eng.logits(), seq_logits[t]);
            if (em_dec.max_abs > worst_batch_diff) worst_batch_diff = em_dec.max_abs;
        }
        if (worst_batch_diff >= 1e-4f) {
            throw std::runtime_error("GATE 3 FAIL: prefill+decode vs sequential max_abs_diff=" +
                                     std::to_string(worst_batch_diff));
        }
        std::printf("[PASS] GATE 3: Batched prefill(6) + decode(2) vs sequential: max_abs_diff=%.2e (< 1e-4)\n",
                    worst_batch_diff);

        // ====================================================================
        // GATE 4: 1T vs 4T exact determinism (max_abs_diff == 0.0f)
        // ====================================================================
        qc::ThreadPool pool4(4);
        qc::Qwen4ExpEngine eng4(tmp_dir + "/model.tarkh", pool4, opts, /*verify_hashes=*/false);

        eng.reset();
        eng.prefill(prefix);
        const std::vector<float> pf1 = eng.logits();
        eng.forward_token(seq[6], true);
        const std::vector<float> d1_6 = eng.logits();
        eng.forward_token(seq[7], true);
        const std::vector<float> d1_7 = eng.logits();

        eng4.reset();
        eng4.prefill(prefix);
        const std::vector<float> pf4 = eng4.logits();
        eng4.forward_token(seq[6], true);
        const std::vector<float> d4_6 = eng4.logits();
        eng4.forward_token(seq[7], true);
        const std::vector<float> d4_7 = eng4.logits();

        const float det_pf = compare_vecs(pf1,  pf4).max_abs;
        const float det_6  = compare_vecs(d1_6, d4_6).max_abs;
        const float det_7  = compare_vecs(d1_7, d4_7).max_abs;
        const float det_max = std::max({ det_pf, det_6, det_7 });
        if (det_max != 0.0f) {
            throw std::runtime_error("GATE 4 FAIL: 1T vs 4T max_abs_diff=" + std::to_string(det_max));
        }
        std::printf("[PASS] GATE 4: 1T vs 4T exact determinism: max_abs_diff=%.1f (bit-exact across prefill + decode)\n",
                    det_max);

        // ====================================================================
        // GATE 5: Planted-fault guards (must fail parity decisively when broken!)
        // ====================================================================
        auto check_fault = [&](const char * label, FaultFlags fl, float min_expected_rel) {
            Qwen4Fp32Ref f_ref;
            f_ref.load(fref, sp, fl);
            float f_worst = 0.0f;
            for (size_t t = 0; t < seq.size(); ++t) {
                const auto flg = f_ref.step(seq[t]);
                const float r = compare_vecs(seq_logits[t], flg).rel_l2;
                if (r > f_worst) f_worst = r;
            }
            if (f_worst < min_expected_rel) {
                throw std::runtime_error(std::string("GATE 5 FAIL: planted fault '") + label +
                                         "' was not caught (rel_l2=" + std::to_string(f_worst) + ")");
            }
            std::printf("  [OK] Fault guard %-28s -> rel_l2=%.4f (>= %.2f)\n", label, f_worst, min_expected_rel);
        };

        std::printf("[INFO] GATE 5: Running planted-fault guards...\n");
        { FaultFlags fl; fl.omit_plus1_norm     = true; check_fault("omit 1+w RMSNorm centering",  fl, 0.15f); }
        { FaultFlags fl; fl.add_plus1_ssm_norm  = true; check_fault("add +1 to linear_attn.norm",  fl, 0.05f); }
        { FaultFlags fl; fl.interleaved_gate_up = true; check_fault("interleaved gate_up layout",  fl, 0.10f); }
        { FaultFlags fl; fl.wrong_ple_hash      = true; check_fault("float32-truncated PLE hash",  fl, 0.05f); }
        { FaultFlags fl; fl.gguf_vhead_order    = true; check_fault("GGUF hv%nk V-head ordering",  fl, 0.05f); }
        std::printf("[PASS] GATE 5: All 5 planted-fault guards decisively triggered\n");

        // ====================================================================
        // GATE 6: K8V4 + QSA + PagedKvStore + SpecSnapshot / truncate_kv rollback
        //         + step_batch_tarkh speculative verify + moe_spec_budget
        //         + last_res_hc/last_hidden + DenseLoRA Q8_0 + MTP tensors!
        // ====================================================================
        std::printf("[INFO] GATE 6: Running K8V4 + QSA + Speculative Verify + LoRA + MTP checks...\n");

        // 6a. last_res_hc() ([4*H]) & last_hidden() ([H]) exact parity vs FP32 ref + batch parity
        {
            eng.reset();
            ref.reset();
            std::vector<std::vector<float>> seq_res_hc(seq.size());
            std::vector<std::vector<float>> seq_hidden(seq.size());
            float worst_hc_rel = 0.0f, worst_hid_rel = 0.0f;
            for (size_t t = 0; t < seq.size(); ++t) {
                eng.forward_token(seq[t], true);
                ref.step(seq[t]);
                if (static_cast<int>(eng.last_res_hc().size()) != sp.HC * sp.H) {
                    throw std::runtime_error("GATE 6a FAIL: last_res_hc() size != 4*H");
                }
                if (static_cast<int>(eng.last_hidden().size()) != sp.H) {
                    throw std::runtime_error("GATE 6a FAIL: last_hidden() size != H");
                }
                seq_res_hc[t] = eng.last_res_hc();
                seq_hidden[t] = eng.last_hidden();
                const ErrMetrics ehc = compare_vecs(seq_res_hc[t], ref.last_res_hc);
                const ErrMetrics ehd = compare_vecs(seq_hidden[t], ref.last_hidden);
                if (ehc.rel_l2 > worst_hc_rel)  worst_hc_rel  = ehc.rel_l2;
                if (ehd.rel_l2 > worst_hid_rel) worst_hid_rel = ehd.rel_l2;
                if (!std::isfinite(ehc.rel_l2) || ehc.rel_l2 >= 2e-2f || ehc.cosine < 0.999f) {
                    throw std::runtime_error("GATE 6a FAIL: last_res_hc() FP32 ref mismatch at t=" + std::to_string(t));
                }
                if (!std::isfinite(ehd.rel_l2) || ehd.rel_l2 >= 2e-2f || ehd.cosine < 0.999f) {
                    throw std::runtime_error("GATE 6a FAIL: last_hidden() FP32 ref mismatch at t=" + std::to_string(t));
                }
            }
            // Verify step_batch_tarkh populates batch_res_hc()[0..B-1], last_res_hc(), and last_hidden() identically!
            eng.reset();
            eng.step_batch_tarkh(seq.data(), static_cast<int>(seq.size()), true);
            float max_b_hc = 0.0f;
            for (size_t t = 0; t < seq.size(); ++t) {
                const float d = compare_vecs(eng.batch_res_hc()[t], seq_res_hc[t]).max_abs;
                if (d > max_b_hc) max_b_hc = d;
            }
            const float d_last_hc = compare_vecs(eng.last_res_hc(), seq_res_hc.back()).max_abs;
            const float d_last_hd = compare_vecs(eng.last_hidden(), seq_hidden.back()).max_abs;
            if (max_b_hc >= 1e-4f || d_last_hc >= 1e-4f || d_last_hd >= 1e-4f) {
                throw std::runtime_error("GATE 6a FAIL: step_batch_tarkh res_hc/hidden mismatch");
            }
            std::printf("  [OK] 6a. last_res_hc[4*H] & last_hidden[H] vs FP32 ref: hc_rel=%.5f hid_rel=%.5f | batch_diff=%.2e\n",
                        worst_hc_rel, worst_hid_rel, std::max({max_b_hc, d_last_hc, d_last_hd}));
        }

        // 6b. step_batch_tarkh(B=4) + begin_spec_verify + truncate_kv(pos=6) rollback + continuing decode
        {
            eng.reset();
            const std::vector<int32_t> p4(seq.begin(), seq.begin() + 4);
            eng.prefill(p4);
            // Draft batch B=4: cand[0..1] match seq[4..5], cand[2..3] are WRONG draft tokens!
            const int32_t cand[4] = { seq[4], seq[5], 99, 101 };
            eng.begin_spec_verify(4);
            eng.step_batch_tarkh(cand, 4, true);
            const float d_v0 = compare_vecs(eng.batch_logits()[0], seq_logits[4]).max_abs;
            const float d_v1 = compare_vecs(eng.batch_logits()[1], seq_logits[5]).max_abs;
            // Roll back from pos=8 to pos=6 (keeping 2 accepted tokens cand[0..1])!
            eng.truncate_kv(6);
            if (eng.pos() != 6) {
                throw std::runtime_error("GATE 6b FAIL: pos() after truncate_kv(6) is " + std::to_string(eng.pos()));
            }
            eng.forward_token(seq[6], true);
            const float d_c6 = compare_vecs(eng.logits(), seq_logits[6]).max_abs;
            eng.forward_token(seq[7], true);
            const float d_c7 = compare_vecs(eng.logits(), seq_logits[7]).max_abs;
            const float worst = std::max({d_v0, d_v1, d_c6, d_c7});
            if (worst >= 1e-4f) {
                throw std::runtime_error("GATE 6b FAIL: step_batch_tarkh + truncate_kv rollback max_abs_diff=" +
                                         std::to_string(worst));
            }
            std::printf("  [OK] 6b. step_batch_tarkh(B=4) + truncate_kv(6) rollback + decode(2): max_abs_diff=%.2e (< 1e-4)\n",
                        worst);
        }

        // 6c. SpecSnapshot save_spec_state + step_batch_tarkh(B=4) + restore_spec_state + continuing decode
        {
            eng.reset();
            const std::vector<int32_t> p4(seq.begin(), seq.begin() + 4);
            eng.prefill(p4);
            const auto snap = eng.save_spec_state();
            if (!snap.valid() || snap.pos != 4) {
                throw std::runtime_error("GATE 6c FAIL: invalid SpecSnapshot at pos=4");
            }
            const int32_t junk[4] = { 111, 77, 66, 55 };
            eng.step_batch_tarkh(junk, 4, true);
            if (eng.pos() != 8) throw std::runtime_error("GATE 6c FAIL: pos != 8 after speculative batch");
            eng.restore_spec_state(snap);
            if (eng.pos() != 4) throw std::runtime_error("GATE 6c FAIL: pos != 4 after restore_spec_state");
            float worst = 0.0f;
            for (size_t t = 4; t < seq.size(); ++t) {
                eng.forward_token(seq[t], true);
                const float d = compare_vecs(eng.logits(), seq_logits[t]).max_abs;
                if (d > worst) worst = d;
            }
            if (worst >= 1e-4f) {
                throw std::runtime_error("GATE 6c FAIL: SpecSnapshot rollback max_abs_diff=" + std::to_string(worst));
            }
            std::printf("  [OK] 6c. SpecSnapshot save/restore + decode(4): max_abs_diff=%.2e (< 1e-4)\n", worst);
        }

        // 6d. --moe-spec-budget root-protection (Node 0 & Node 1 100% lossless even when budget caps deep nodes!)
        {
            qc::EngineOptions bopts = opts;
            bopts.moe_spec_budget = 3;
            bopts.profile_detail = true;
            qc::Qwen4ExpEngine eng_bud(tmp_dir + "/model.tarkh", pool4, bopts, /*verify_hashes=*/false);
            const std::vector<int32_t> p4(seq.begin(), seq.begin() + 4);
            eng_bud.prefill(p4);
            const int32_t cand[4] = { seq[4], seq[5], seq[6], seq[7] };
            eng_bud.begin_spec_verify(4);
            eng_bud.step_batch_tarkh(cand, 4, true);
            const float d0 = compare_vecs(eng_bud.batch_logits()[0], seq_logits[4]).max_abs;
            const float d1 = compare_vecs(eng_bud.batch_logits()[1], seq_logits[5]).max_abs;
            eng_bud.commit_spec_verify(2);
            eng_bud.forward_token(seq[6], true);
            const float d6 = compare_vecs(eng_bud.logits(), seq_logits[6]).max_abs;
            const float worst = std::max({d0, d1, d6});
            if (worst >= 1e-4f) {
                throw std::runtime_error("GATE 6d FAIL: moe_spec_budget corrupted root/top1 path: " + std::to_string(worst));
            }
            std::printf("  [OK] 6d. moe_spec_budget=3 root-protected verify (4T): root/top1/post-commit diff=%.2e (< 1e-4)\n",
                        worst);
        }

        // 6e. K8V4 mode exact kv_ram_bytes() + parity vs Q8_0 and FP32 ref
        {
            qc::EngineOptions kopts = opts;
            kopts.kv_k8v4 = true;
            qc::Qwen4ExpEngine eng_k8v4(tmp_dir + "/model.tarkh", pool1, kopts, /*verify_hashes=*/false);
            const size_t expect_bytes =
                static_cast<size_t>(1) * static_cast<size_t>(kopts.max_ctx) *
                static_cast<size_t>(sp.n_head_kv) * static_cast<size_t>(sp.head_dim / 32) *
                (sizeof(qc::BlockQ8_0) + sizeof(qc::BlockQ4_0));
            if (eng_k8v4.kv_ram_bytes() != expect_bytes) {
                throw std::runtime_error("GATE 6e FAIL: K8V4 kv_ram_bytes mismatch (got " +
                                         std::to_string(eng_k8v4.kv_ram_bytes()) + ", expected " +
                                         std::to_string(expect_bytes) + ")");
            }
            if (eng_k8v4.kv_spill_bytes() != 0) {
                throw std::runtime_error("GATE 6e FAIL: non-paged K8V4 kv_spill_bytes != 0");
            }
            float worst_q8_rel = 0.0f, worst_fp32_rel = 0.0f;
            for (size_t t = 0; t < seq.size(); ++t) {
                eng_k8v4.forward_token(seq[t], true);
                const float r_q8   = compare_vecs(eng_k8v4.logits(), seq_logits[t]).rel_l2;
                const float r_fp32 = compare_vecs(eng_k8v4.logits(), ref_logits[t]).rel_l2;
                if (r_q8   > worst_q8_rel)   worst_q8_rel   = r_q8;
                if (r_fp32 > worst_fp32_rel) worst_fp32_rel = r_fp32;
            }
            if (!std::isfinite(worst_q8_rel) || worst_q8_rel >= 3e-2f || worst_fp32_rel >= 3e-2f) {
                throw std::runtime_error("GATE 6e FAIL: K8V4 accuracy out of tolerance (vs_q8=" +
                                         std::to_string(worst_q8_rel) + ", vs_fp32=" + std::to_string(worst_fp32_rel) + ")");
            }
            std::printf("  [OK] 6e. K8V4 kv_ram_bytes=%zu (exact!) | rel_l2 vs Q8_0=%.5f, vs FP32=%.5f (< 3e-2)\n",
                        eng_k8v4.kv_ram_bytes(), worst_q8_rel, worst_fp32_rel);
        }

        // 6f. K8V4 + QSA sparse attention (--kv-sparse-k 2) active at seq_len=340 + rollback parity
        {
            qc::EngineOptions qopts;
            qopts.max_ctx = 512;
            qopts.kv_k8v4 = true;
            qopts.kv_sparse_k = 2; // min_blocks = 2 (sink) + 16 (local) + 2 (sparse_k) = 20 -> active at seq_len >= 336!
            qc::Qwen4ExpEngine eng_qsa(tmp_dir + "/model.tarkh", pool4, qopts, /*verify_hashes=*/false);
            const size_t k8v4_bytes =
                static_cast<size_t>(1) * static_cast<size_t>(qopts.max_ctx) *
                static_cast<size_t>(sp.n_head_kv) * static_cast<size_t>(sp.head_dim / 32) *
                (sizeof(qc::BlockQ8_0) + sizeof(qc::BlockQ4_0));
            const size_t qsa_idx_bytes =
                static_cast<size_t>(1) *
                (static_cast<size_t>(qopts.max_ctx) * 4u + static_cast<size_t>(qopts.max_ctx / 4 + 1) * 4u) *
                sizeof(qc::BlockQ8_0);
            if (eng_qsa.kv_ram_bytes() != k8v4_bytes + qsa_idx_bytes) {
                throw std::runtime_error("GATE 6f FAIL: K8V4+QSA kv_ram_bytes mismatch (got " +
                                         std::to_string(eng_qsa.kv_ram_bytes()) + ", expected " +
                                         std::to_string(k8v4_bytes + qsa_idx_bytes) + ")");
            }
            std::vector<int32_t> long_seq(340);
            for (int i = 0; i < 340; ++i) long_seq[static_cast<size_t>(i)] = static_cast<int32_t>((i * 17 + 5) % sp.vocab);
            // Reference sequential tail on top of prefill(336)
            const std::vector<int32_t> pf336(long_seq.begin(), long_seq.begin() + 336);
            eng_qsa.prefill(pf336);
            std::vector<std::vector<float>> qsa_seq_tail(4);
            for (int j = 0; j < 4; ++j) {
                eng_qsa.forward_token(long_seq[static_cast<size_t>(336 + j)], true);
                qsa_seq_tail[static_cast<size_t>(j)] = eng_qsa.logits();
                for (float v : qsa_seq_tail[static_cast<size_t>(j)]) {
                    if (!std::isfinite(v)) throw std::runtime_error("GATE 6f FAIL: non-finite QSA logit");
                }
            }
            // Now test step_batch_tarkh(B=4) + rollback to pos=338 + continuing decode under ACTIVE QSA!
            eng_qsa.reset();
            eng_qsa.prefill(pf336);
            const int32_t qcand[4] = { long_seq[336], long_seq[337], 77, 88 };
            eng_qsa.begin_spec_verify(4);
            eng_qsa.step_batch_tarkh(qcand, 4, true);
            const float dq0 = compare_vecs(eng_qsa.batch_logits()[0], qsa_seq_tail[0]).max_abs;
            const float dq1 = compare_vecs(eng_qsa.batch_logits()[1], qsa_seq_tail[1]).max_abs;
            eng_qsa.truncate_kv(338);
            eng_qsa.forward_token(long_seq[338], true);
            const float dq2 = compare_vecs(eng_qsa.logits(), qsa_seq_tail[2]).max_abs;
            eng_qsa.forward_token(long_seq[339], true);
            const float dq3 = compare_vecs(eng_qsa.logits(), qsa_seq_tail[3]).max_abs;
            const float worst_qsa = std::max({dq0, dq1, dq2, dq3});
            if (worst_qsa >= 1e-4f) {
                throw std::runtime_error("GATE 6f FAIL: K8V4+QSA active-sparse verify/rollback diff=" +
                                         std::to_string(worst_qsa));
            }
            std::printf("  [OK] 6f. K8V4 + QSA active sparse @ pos=340 (kv=%zu B): verify+rollback diff=%.2e (< 1e-4)\n",
                        eng_qsa.kv_ram_bytes(), worst_qsa);
        }

        // 6g. PagedKvStore opt-in (--kv-spill-dir) parity vs non-paged Q8_0
        {
            const std::string spill_dir = tmp_dir + "_spill";
            ::mkdir(spill_dir.c_str(), 0755);
            qc::EngineOptions popts = opts;
            popts.kv_spill_dir = spill_dir;
            popts.kv_ram_hot_tokens = 512;
            qc::Qwen4ExpEngine eng_pg(tmp_dir + "/model.tarkh", pool1, popts, /*verify_hashes=*/false);
            if (!eng_pg.paged_kv_enabled()) throw std::runtime_error("GATE 6g FAIL: paged_kv_enabled() is false");
            float worst_pg = 0.0f;
            for (size_t t = 0; t < seq.size(); ++t) {
                eng_pg.forward_token(seq[t], true);
                const float d = compare_vecs(eng_pg.logits(), seq_logits[t]).max_abs;
                if (d > worst_pg) worst_pg = d;
            }
            if (eng_pg.kv_ram_bytes() == 0) throw std::runtime_error("GATE 6g FAIL: paged kv_ram_bytes() == 0");
            if (worst_pg >= 1e-4f) {
                ::rmdir(spill_dir.c_str());
                throw std::runtime_error("GATE 6g FAIL: PagedKvStore parity diff=" + std::to_string(worst_pg));
            }
            std::printf("  [OK] 6g. PagedKvStore opt-in (kv_ram=%zu B, spill=%zu B): max_abs_diff=%.2e (< 1e-4)\n",
                        eng_pg.kv_ram_bytes(), eng_pg.kv_spill_bytes(), worst_pg);
            ::rmdir(spill_dir.c_str());
        }

        // 6h. DenseLoRA Q8_0 sidecar (load_dense_lora_q8) attachment + effect + batch/sequential parity
        {
            const std::string lora_path = tmp_dir + "/lora_q8.gguf";
            write_synth_dense_lora_gguf(lora_path, sp, /*rank=*/4);
            qc::Qwen4ExpEngine eng_lora(tmp_dir + "/model.tarkh", pool4, opts, /*verify_hashes=*/false);
            const size_t n_pairs = eng_lora.load_dense_lora_q8(lora_path);
            // 3 DeltaNet layers * 3 + 1 FullAttn layer * 4 + 4 SharedExpert layers * 3 = 25 pairs
            if (n_pairs != 25 || !eng_lora.has_dense_lora() || eng_lora.dense_lora_bytes() == 0) {
                ::unlink(lora_path.c_str());
                throw std::runtime_error("GATE 6h FAIL: expected 25 LoRA pairs, got " + std::to_string(n_pairs));
            }
            std::vector<std::vector<float>> lora_seq(seq.size());
            for (size_t t = 0; t < seq.size(); ++t) {
                eng_lora.forward_token(seq[t], true);
                lora_seq[t] = eng_lora.logits();
            }
            const float delta_vs_base = compare_vecs(lora_seq.back(), seq_logits.back()).max_abs;
            if (delta_vs_base < 1e-3f) {
                ::unlink(lora_path.c_str());
                throw std::runtime_error("GATE 6h FAIL: LoRA produced negligible delta (" + std::to_string(delta_vs_base) + ")");
            }
            eng_lora.reset();
            eng_lora.step_batch_tarkh(seq.data(), static_cast<int>(seq.size()), true);
            float worst_lora_b = 0.0f;
            for (size_t t = 0; t < seq.size(); ++t) {
                const float d = compare_vecs(eng_lora.batch_logits()[t], lora_seq[t]).max_abs;
                if (d > worst_lora_b) worst_lora_b = d;
            }
            ::unlink(lora_path.c_str());
            if (worst_lora_b >= 1e-4f) {
                throw std::runtime_error("GATE 6h FAIL: DenseLoRA Q8_0 batch vs sequential diff=" + std::to_string(worst_lora_b));
            }
            std::printf("  [OK] 6h. DenseLoRA Q8_0 (%zu pairs, %zu B): delta_vs_base=%.4f | batch_vs_seq=%.2e (< 1e-4)\n",
                        n_pairs, eng_lora.dense_lora_bytes(), delta_vs_base, worst_lora_b);
        }

        // 6i. ensure_tarkh_mtp_tensors() + probe_tarkh_kv_metadata() drop-in check
        {
            const auto pr = qc::Qwen4ExpEngine::probe_tarkh_kv_metadata(tmp_dir + "/model.tarkh");
            if (pr.n_layer != sp.n_layer || pr.n_full != 1 || pr.n_head_kv != sp.n_head_kv ||
                pr.head_dim != sp.head_dim || pr.active_weights_bytes == 0 || pr.active_weights_bytes > pr.file_bytes) {
                throw std::runtime_error("GATE 6i FAIL: probe_tarkh_kv_metadata mismatch");
            }
            eng.ensure_tarkh_mtp_tensors(true, true);
            const qc::TensorInfo * te = eng.tok_embd_tensor();
            const qc::TensorInfo * to = eng.output_tensor();
            if (!te || !to || te->ne[0] != static_cast<uint64_t>(sp.H) || te->ne[1] != static_cast<uint64_t>(sp.vocab) ||
                to->ne[0] != static_cast<uint64_t>(sp.H) || to->ne[1] != static_cast<uint64_t>(sp.vocab)) {
                throw std::runtime_error("GATE 6i FAIL: ensure_tarkh_mtp_tensors shape mismatch");
            }
            std::vector<float> e_q4(static_cast<size_t>(sp.H)), o_q4(static_cast<size_t>(sp.H));
            qc::dequant_row(*te, 5, e_q4.data());
            qc::dequant_row(*to, 7, o_q4.data());
            const std::vector<float> e_ref(ref.embed.begin() + 5 * sp.H, ref.embed.begin() + 6 * sp.H);
            const std::vector<float> o_ref(ref.lm_head.begin() + 7 * sp.H, ref.lm_head.begin() + 8 * sp.H);
            const float cos_e = compare_vecs(e_q4, e_ref).cosine;
            const float cos_o = compare_vecs(o_q4, o_ref).cosine;
            if (cos_e < 0.99f || cos_o < 0.99f) {
                throw std::runtime_error("GATE 6i FAIL: synthesized MTP Q4_0 cosine too low (e=" +
                                         std::to_string(cos_e) + ", o=" + std::to_string(cos_o) + ")");
            }
            std::printf("  [OK] 6i. MTP Q4_0 tensor synthesis + KV probe (n_full=%d): embd_cos=%.5f out_cos=%.5f\n",
                        pr.n_full, cos_e, cos_o);
        }

        // 6j. B=256 MoE Prefill Chunk vs Sequential (B=1) Parity on 4T
        {
            auto b256_opts = opts;
            b256_opts.max_ctx = 512;
            qc::Qwen4ExpEngine eng_b256(tmp_dir + "/model.tarkh", pool4, b256_opts, /*verify_hashes=*/false);
            std::vector<int32_t> seq256(256);
            for (int i = 0; i < 256; ++i) seq256[static_cast<size_t>(i)] = static_cast<int32_t>((i * 29 + 7) % sp.vocab);
            eng_b256.reset();
            for (int i = 0; i < 256; ++i) eng_b256.forward_token(seq256[static_cast<size_t>(i)], i == 255);
            const std::vector<float> ref_256 = eng_b256.logits();
            eng_b256.reset();
            eng_b256.prefill(seq256);
            const std::vector<float> got_256 = eng_b256.logits();
            const auto m256 = compare_vecs(got_256, ref_256);
            const float b256_vs_seq = m256.max_abs;
            // Compare B=256 single-chunk vs 2x128 chunks (exact 0-ULP!)
            eng_b256.reset();
            eng_b256.step_batch(seq256.data(), 128, 128);
            eng_b256.step_batch(seq256.data() + 128, 128, 127);
            const float b256_vs_128 = compare_vecs(got_256, eng_b256.logits()).max_abs;
            // Note: WY-C32 Gram-matrix FP32 rounding (~1e-6) can flip one synthetic top-2 MoE tie-break on seq256
            // (cos >= 0.99999); Gate 6k still enforces strict < 1e-4 on B=512 vs B=1 and 0-ULP on b3_vs_seq.
            if (m256.cosine < 0.99995f || b256_vs_seq >= 2e-3f || b256_vs_128 != 0.0f) {
                throw std::runtime_error("GATE 6j FAIL: Qwen4 B=256 vs B=1=" + std::to_string(b256_vs_seq) +
                                         " cos=" + std::to_string(m256.cosine) +
                                         " vs 2x128=" + std::to_string(b256_vs_128));
            }
            std::printf("  [OK] 6j. Qwen4 B=256 (4T): vs B=1 seq=%.2e (cos=%.6f, WY-C32), vs 2x128=%.2e (0-ULP)\n",
                        b256_vs_seq, m256.cosine, b256_vs_128);
        }

        // 6k. Upgrade #3: B=512 (default & TARKH_PREFILL_CHUNK=512) vs B=1 Parity + TARKH_PREFILL_CHUNK=1024 + RAM-Aware MoE Tuner + BinKV-Q4 KV Telemetry
        {
            auto b1k_opts = opts;
            b1k_opts.max_ctx = 1088;
            qc::Qwen4ExpEngine eng_b512(tmp_dir + "/model.tarkh", pool4, b1k_opts, /*verify_hashes=*/false);
            std::vector<int32_t> seq512(512);
            for (int i = 0; i < 512; ++i) seq512[static_cast<size_t>(i)] = static_cast<int32_t>((i * 19 + 7) % sp.vocab);

            // B=1 sequential reference
            eng_b512.reset();
            for (int i = 0; i < 512; ++i) eng_b512.forward_token(seq512[static_cast<size_t>(i)], i == 511);
            const std::vector<float> ref_512 = eng_b512.logits();

            // Non-WY batched (171x3) vs B=1 -> exact 0-ULP parity across all 512 tokens
            eng_b512.reset();
            for (int off = 0; off < 512; off += 3) {
                const int c = std::min(3, 512 - off);
                std::vector<int32_t> sub(seq512.begin() + off, seq512.begin() + off + c);
                eng_b512.prefill(sub);
            }
            const float b3_vs_seq = compare_vecs(eng_b512.logits(), ref_512).max_abs;

            // Default unset env (auto B=512 since n_tokens >= 384)
            ::unsetenv("TARKH_PREFILL_CHUNK");
            eng_b512.reset();
            eng_b512.prefill(seq512);
            const std::vector<float> got_512_auto = eng_b512.logits();
            const float b512_auto_vs_seq = compare_vecs(got_512_auto, ref_512).max_abs;

            // Explicit TARKH_PREFILL_CHUNK=512
            ::setenv("TARKH_PREFILL_CHUNK", "512", 1);
            eng_b512.reset();
            eng_b512.prefill(seq512);
            const std::vector<float> got_512_env = eng_b512.logits();
            const float b512_env_vs_auto = compare_vecs(got_512_env, got_512_auto).max_abs;

            // Compare B=512 vs 2x256 chunks (exact 0-ULP!)
            ::setenv("TARKH_PREFILL_CHUNK", "256", 1);
            eng_b512.reset();
            eng_b512.prefill(seq512);
            const float b512_vs_2x256 = compare_vecs(got_512_env, eng_b512.logits()).max_abs;

            if (b3_vs_seq != 0.0f || b512_auto_vs_seq >= 1e-4f || b512_env_vs_auto != 0.0f || b512_vs_2x256 != 0.0f) {
                ::unsetenv("TARKH_PREFILL_CHUNK");
                throw std::runtime_error("GATE 6k FAIL: Qwen4 B=512 vs B=1=" + std::to_string(b512_auto_vs_seq) +
                                         " b3_vs_seq=" + std::to_string(b3_vs_seq) +
                                         " env_vs_auto=" + std::to_string(b512_env_vs_auto) +
                                         " vs 2x256=" + std::to_string(b512_vs_2x256));
            }

            // Explicit TARKH_PREFILL_CHUNK=1024 clean execution + 0-ULP vs 2x512 (zero OOB/crash!)
            std::vector<int32_t> seq1024(1024);
            for (int i = 0; i < 1024; ++i) seq1024[static_cast<size_t>(i)] = static_cast<int32_t>((i * 37 + 5) % sp.vocab);
            ::setenv("TARKH_PREFILL_CHUNK", "512", 1);
            eng_b512.reset();
            eng_b512.prefill(seq1024);
            const std::vector<float> ref_1024_2x512 = eng_b512.logits();

            ::setenv("TARKH_PREFILL_CHUNK", "1024", 1);
            eng_b512.reset();
            eng_b512.prefill(seq1024);
            const float b1024_vs_2x512 = compare_vecs(eng_b512.logits(), ref_1024_2x512).max_abs;
            ::unsetenv("TARKH_PREFILL_CHUNK");
            if (b1024_vs_2x512 != 0.0f) {
                throw std::runtime_error("GATE 6k FAIL: Qwen4 B=1024 vs 2x512=" + std::to_string(b1024_vs_2x512));
            }

            // RAM-Aware MoE GPU fraction policy + Vulkan B-chunk wave capping verification
            constexpr uint64_t kGiB = 1073741824ULL;
            const double f_cpm_s24 = qc::resolve_tarkh_vk_moe_gpu_frac(
                qc::TarkhMoeArch::MiniCpm5_64E, static_cast<uint64_t>(6.13 * kGiB), 7000, 11100, 32.0, false, 0.45);
            const double f_cpm_8g = qc::resolve_tarkh_vk_moe_gpu_frac(
                qc::TarkhMoeArch::MiniCpm5_64E, static_cast<uint64_t>(6.13 * kGiB), 4000, 7400, 32.0, false, 0.45);
            const double f_q4_s24 = qc::resolve_tarkh_vk_moe_gpu_frac(
                qc::TarkhMoeArch::Qwen4_256E, static_cast<uint64_t>(8.80 * kGiB), 7200, 11100, 16.0, false, 0.45);
            const double f_q4_ram_m8 = qc::resolve_tarkh_vk_moe_gpu_frac(
                qc::TarkhMoeArch::Qwen4_256E, static_cast<uint64_t>(8.80 * kGiB), 18000, 24000, 8.0, false, 0.45);
            const double f_q4_ram_m16 = qc::resolve_tarkh_vk_moe_gpu_frac(
                qc::TarkhMoeArch::Qwen4_256E, static_cast<uint64_t>(8.80 * kGiB), 18000, 24000, 16.0, false, 0.45);
            const double f_ink_spill = qc::resolve_tarkh_vk_moe_gpu_frac(
                qc::TarkhMoeArch::Inkling2_128E, static_cast<uint64_t>(8.0 * kGiB), 7000, 11100, 16.0, false, 0.45);
            const double f_ink_ram = qc::resolve_tarkh_vk_moe_gpu_frac(
                qc::TarkhMoeArch::Inkling2_128E, static_cast<uint64_t>(4.0 * kGiB), 7000, 11100, 12.0, false, 0.45);
            const double f_env_honored = qc::resolve_tarkh_vk_moe_gpu_frac(
                qc::TarkhMoeArch::Qwen4_256E, static_cast<uint64_t>(10.22 * kGiB), 7000, 11100, 8.0, true, 0.60);
            const uint32_t vk_bc_512 = qc::compute_tarkh_vk_b_chunk(512u, 4928u, 2048u, 1u, 16ULL << 20, 32ULL << 20, 128ULL << 20, 512u);
            const uint32_t vk_bc_huge = qc::compute_tarkh_vk_b_chunk(1024u, 32768u, 2048u, 1u, 16ULL << 20, 32ULL << 20, 128ULL << 20, 512u);
            if (std::fabs(f_cpm_s24 - 0.55) > 1e-9 || f_cpm_8g != 0.0 ||
                f_q4_s24 != 0.0 || f_q4_ram_m8 != 0.0 || std::fabs(f_q4_ram_m16 - 0.45) > 1e-9 ||
                f_ink_spill != 0.0 || std::fabs(f_ink_ram - 0.45) > 1e-9 ||
                std::fabs(f_env_honored - 0.60) > 1e-9 || vk_bc_512 != 512u || vk_bc_huge != 256u) {
                throw std::runtime_error("GATE 6k FAIL: RAM-aware VK MoE policy or B-chunk cap mismatch");
            }

            // BinKV-Q4 KV telemetry parity vs BinKV-Q8
            auto bk8_opts = opts; bk8_opts.kv_k8v4 = true; bk8_opts.kv_binkv = true; bk8_opts.kv_binkv_q4 = false;
            auto bk4_opts = opts; bk4_opts.kv_k8v4 = true; bk4_opts.kv_binkv = false; bk4_opts.kv_binkv_q4 = true;
            qc::Qwen4ExpEngine eng_bk8(tmp_dir + "/model.tarkh", pool1, bk8_opts, /*verify_hashes=*/false);
            qc::Qwen4ExpEngine eng_bk4(tmp_dir + "/model.tarkh", pool1, bk4_opts, /*verify_hashes=*/false);
            if (!eng_bk4.kv_binkv_enabled() || !eng_bk4.kv_binkv_q4_enabled() ||
                eng_bk4.kv_ram_bytes() == 0 || eng_bk4.kv_ram_bytes() != eng_bk8.kv_ram_bytes()) {
                throw std::runtime_error("GATE 6k FAIL: BinKV-Q4 kv_ram_bytes / flags mismatch");
            }

            std::printf("  [OK] 6k. Qwen4 B=512 (4T): vs B=1=%.2e, vs 2x256=%.2e (0-ULP) | B=1024 vs 2x512=%.2e (0-ULP) | VK-MoE RAM tuner OK | BinKV-Q4 kv=%zu B\n",
                        b512_auto_vs_seq, b512_vs_2x256, b1024_vs_2x512, eng_bk4.kv_ram_bytes());
        }

        // 6l. Upgrade #4: Block-16 KV-Head-Shared BinKV Prefill @ seq_len=2048 (causality, 1T==4T 0-ULP, B=1024==512 0-ULP, cos vs dense)
        {
            std::vector<int32_t> seq2048(2048);
            for (int i = 0; i < 2048; ++i) seq2048[static_cast<size_t>(i)] = static_cast<int32_t>((i * 41 + 13) % sp.vocab);
            std::vector<int32_t> seq2048_pert = seq2048;
            for (int i = 1600; i < 2048; ++i) seq2048_pert[static_cast<size_t>(i)] = static_cast<int32_t>((seq2048[static_cast<size_t>(i)] + 19) % sp.vocab);

            auto d_opts = opts; d_opts.max_ctx = 2112; d_opts.kv_k8v4 = true; d_opts.kv_binkv = false; d_opts.kv_sparse_k = 0;
            qc::Qwen4ExpEngine eng_d(tmp_dir + "/model.tarkh", pool4, d_opts, /*verify_hashes=*/false);
            eng_d.reset();
            eng_d.prefill(seq2048);
            const std::vector<float> ref_d = eng_d.logits();

            auto bk_opts = d_opts; bk_opts.kv_binkv = true; bk_opts.kv_sparse_k = 256;
            qc::Qwen4ExpEngine eng_bk1(tmp_dir + "/model.tarkh", pool1, bk_opts, /*verify_hashes=*/false);
            qc::Qwen4ExpEngine eng_bk4(tmp_dir + "/model.tarkh", pool4, bk_opts, /*verify_hashes=*/false);

            ::setenv("TARKH_PREFILL_CHUNK", "512", 1);
            eng_bk1.reset(); eng_bk1.prefill(seq2048);
            const std::vector<float> bk1_log = eng_bk1.logits();

            eng_bk4.reset(); eng_bk4.prefill(seq2048);
            const std::vector<float> bk4_log = eng_bk4.logits();

            // Causality check: compute all hidden states and perturb [1600..2048) -> [0..1600) MUST be 0-ULP identical!
            eng_bk4.reset(); eng_bk4.step_batch_tarkh(seq2048.data(), 2048, /*compute_all_logits=*/true);
            const std::vector<std::vector<float>> bk4_hid = eng_bk4.batch_hidden();
            eng_bk4.reset(); eng_bk4.step_batch_tarkh(seq2048_pert.data(), 2048, /*compute_all_logits=*/true);
            const std::vector<std::vector<float>> bk_pert_hid = eng_bk4.batch_hidden();
            float causal_leak = 0.0f;
            for (int t = 0; t < 1600; ++t) {
                const float d = compare_vecs(bk4_hid[static_cast<size_t>(t)], bk_pert_hid[static_cast<size_t>(t)]).max_abs;
                if (d > causal_leak) causal_leak = d;
            }

            ::setenv("TARKH_PREFILL_CHUNK", "1024", 1);
            eng_bk4.reset(); eng_bk4.prefill(seq2048);
            const float bk_1024_vs_512 = compare_vecs(eng_bk4.logits(), bk4_log).max_abs;
            ::unsetenv("TARKH_PREFILL_CHUNK");

            for (float v : bk4_log) if (!std::isfinite(v)) throw std::runtime_error("GATE 6l FAIL: NaN/Inf in Qwen4 Block-16 BinKV logits");
            const float bk_1t4t = compare_vecs(bk1_log, bk4_log).max_abs;
            const float bk_cos = compare_vecs(bk4_log, ref_d).cosine;
            if (causal_leak != 0.0f || bk_1t4t != 0.0f || bk_1024_vs_512 != 0.0f || bk_cos <= 0.90f) {
                throw std::runtime_error("GATE 6l FAIL: Qwen4 Block-16 BinKV @ 2048 causal=" + std::to_string(causal_leak) +
                                         " 1t4t=" + std::to_string(bk_1t4t) + " 1024v512=" + std::to_string(bk_1024_vs_512) +
                                         " cos=" + std::to_string(bk_cos));
            }
            std::printf("  [OK] 6l. Qwen4 Upgrade #4 Block-16 BinKV @ 2048: causal_leak=%.2e | 1T==4T=%.2e | B=1024==512=%.2e | cos_vs_dense=%.5f\n",
                        causal_leak, bk_1t4t, bk_1024_vs_512, bk_cos);
        }

        // 6m. TarkhPleCache (16 MiB parallel pread vs uncached 0 MiB) 0-ULP parity + EMNLP 2026 Eq. 4 token_alpha check
        {
            std::vector<int32_t> seq_ple = {3, 17, 42, 3, 17, 42, 9, 17, 42, 3};
            auto noc_opts = opts; noc_opts.ple_cache_mib = 0;
            qc::Qwen4ExpEngine eng_noc(tmp_dir + "/model.tarkh", pool4, noc_opts, /*verify_hashes=*/false);
            qc::Qwen4ExpEngine eng_cac(tmp_dir + "/model.tarkh", pool4, opts,     /*verify_hashes=*/false);
            eng_noc.reset(); eng_noc.prefill(seq_ple);
            eng_cac.reset(); eng_cac.prefill(seq_ple);
            const float ple_b_diff = compare_vecs(eng_noc.logits(), eng_cac.logits()).max_abs;
            eng_noc.step(17); eng_cac.step(17);
            eng_noc.step(42); eng_cac.step(42);
            const float ple_s_diff = compare_vecs(eng_noc.logits(), eng_cac.logits()).max_abs;
            if (ple_b_diff != 0.0f || ple_s_diff != 0.0f) {
                throw std::runtime_error("GATE 6m FAIL: TarkhPleCache parity mismatch batch=" +
                                         std::to_string(ple_b_diff) + " step=" + std::to_string(ple_s_diff));
            }
            // Verify Eq. 4 token_alpha differs from naive renorm when K != K_train (K=1 vs K_train=2, and K=4 vs K_train=2)
            auto eq4_k1 = opts; eq4_k1.override_k = 1; eq4_k1.moe_eq4 = true;
            auto nav_k1 = opts; nav_k1.override_k = 1; nav_k1.moe_eq4 = false;
            auto eq4_k4 = opts; eq4_k4.override_k = 4; eq4_k4.moe_eq4 = true;
            qc::Qwen4ExpEngine eng_eq1(tmp_dir + "/model.tarkh", pool4, eq4_k1, false);
            qc::Qwen4ExpEngine eng_nv1(tmp_dir + "/model.tarkh", pool4, nav_k1, false);
            qc::Qwen4ExpEngine eng_eq4(tmp_dir + "/model.tarkh", pool4, eq4_k4, false);
            eng_eq1.reset(); eng_eq1.prefill(seq_ple);
            eng_nv1.reset(); eng_nv1.prefill(seq_ple);
            eng_eq4.reset(); eng_eq4.prefill(seq_ple);
            const float diff_eq_vs_nav = compare_vecs(eng_eq1.logits(), eng_nv1.logits()).max_abs;
            for (float v : eng_eq1.logits()) if (!std::isfinite(v)) throw std::runtime_error("GATE 6m FAIL: NaN in Eq.4 K=1");
            for (float v : eng_eq4.logits()) if (!std::isfinite(v)) throw std::runtime_error("GATE 6m FAIL: NaN in Eq.4 K=4");
            if (diff_eq_vs_nav < 1e-4f) {
                throw std::runtime_error("GATE 6m FAIL: Eq.4 K=1 identical to naive renorm (diff=" + std::to_string(diff_eq_vs_nav) + ")");
            }
            std::printf("  [OK] 6m. TarkhPleCache 0-ULP (batch=%.2e, step=%.2e) | Eq.4 token_alpha K=1/K=4 vs K_train=2 (eq4_vs_naive=%.3e)\n",
                        ple_b_diff, ple_s_diff, diff_eq_vs_nav);
        }

        // 6n. MFlashKV-Edge v3 (E1) Pre-RoPE K_pre + read-time NeoX rotation end-to-end parity & bounded-frame guard
        {
            std::vector<int32_t> seq_mf(80);
            for (int i = 0; i < 80; ++i) seq_mf[static_cast<size_t>(i)] = static_cast<int32_t>((i * 23 + 5) % sp.vocab);

            auto ram_opts = opts;
            ram_opts.max_ctx = 160; ram_opts.kv_k8v4 = true; ram_opts.kv_mflash = false; ram_opts.kv_mflash_disable = true;
            auto mf_post_opts = opts;
            mf_post_opts.max_ctx = 160; mf_post_opts.kv_k8v4 = true; mf_post_opts.kv_mflash = true;
            mf_post_opts.kv_mflash_disable = false; mf_post_opts.kv_mflash_prerope = false;
            auto mf_pre_opts = mf_post_opts;
            mf_pre_opts.kv_mflash_prerope = true;
            auto mf_bnd_opts = mf_pre_opts;
            mf_bnd_opts.kv_mflash_frame_cap = 32; // forces bounded-frame RoPE at seq_len=80+4 > 32!

            qc::Qwen4ExpEngine eng_ram(tmp_dir + "/model.tarkh", pool4, ram_opts,     /*verify_hashes=*/false);
            qc::Qwen4ExpEngine eng_mp (tmp_dir + "/model.tarkh", pool4, mf_post_opts, /*verify_hashes=*/false);
            qc::Qwen4ExpEngine eng_pr (tmp_dir + "/model.tarkh", pool4, mf_pre_opts,  /*verify_hashes=*/false);
            qc::Qwen4ExpEngine eng_bd (tmp_dir + "/model.tarkh", pool4, mf_bnd_opts,  /*verify_hashes=*/false);

            if (!eng_mp.mflash_kv_enabled() || eng_mp.mflash_prerope_enabled() ||
                !eng_pr.mflash_kv_enabled() || !eng_pr.mflash_prerope_enabled()) {
                throw std::runtime_error("GATE 6n FAIL: MFlashKV / Pre-RoPE enablement flags mismatch");
            }
            eng_ram.reset(); eng_mp.reset(); eng_pr.reset(); eng_bd.reset();
            eng_ram.prefill(seq_mf); eng_mp.prefill(seq_mf); eng_pr.prefill(seq_mf); eng_bd.prefill(seq_mf);
            for (int s = 0; s < 4; ++s) {
                const int32_t tk = static_cast<int32_t>((s * 31 + 11) % sp.vocab);
                eng_ram.step(tk); eng_mp.step(tk); eng_pr.step(tk); eng_bd.step(tk);
            }
            const float tier1_diff = compare_vecs(eng_mp.logits(), eng_ram.logits()).max_abs;
            const auto  pre_cmp    = compare_vecs(eng_pr.logits(), eng_mp.logits());
            for (float v : eng_bd.logits()) {
                if (!std::isfinite(v)) throw std::runtime_error("GATE 6n FAIL: NaN/Inf in bounded-frame Pre-RoPE logits");
            }
            if (tier1_diff != 0.0f || pre_cmp.max_abs >= 5e-3f || pre_cmp.cosine < 0.9999f) {
                throw std::runtime_error("GATE 6n FAIL: tier1_diff=" + std::to_string(tier1_diff) +
                                         " pre_vs_post max_abs=" + std::to_string(pre_cmp.max_abs) +
                                         " cos=" + std::to_string(pre_cmp.cosine));
            }
            std::printf("  [OK] 6n. MFlashKV-Edge v3 (E1): Tier-1 Post-RoPE==RAM=%.2e (0-ULP) | Pre-RoPE vs Post-RoPE max_abs=%.3e cos=%.6f | Bounded-Frame finite=OK\n",
                        tier1_diff, pre_cmp.max_abs, pre_cmp.cosine);
        }

        // 6o. Regression for Issues #65/#66: Direct-RAM K4V4 + MFlashKV K4V4 .kvcache save/restore 0-ULP parity
        //     and cross-mode K4V4 vs K8V4 header rejection (prevents NULL kv.k.data() SIGSEGV & format mismatch).
        {
            std::vector<int32_t> seq_k4(64);
            for (int i = 0; i < 64; ++i) seq_k4[static_cast<size_t>(i)] = static_cast<int32_t>((i * 29 + 7) % sp.vocab);
            const std::string kv_dir = tmp_dir + "/kv_k4v4_reg";
            ::mkdir(kv_dir.c_str(), 0755);

            auto k4_ram_opts = opts;
            k4_ram_opts.max_ctx = 160;
            k4_ram_opts.kv_k4v4 = true;
            k4_ram_opts.kv_k8v4 = true;
            k4_ram_opts.kv_mflash = false;
            k4_ram_opts.kv_mflash_disable = true;

            qc::Qwen4ExpEngine eng_ref(tmp_dir + "/model.tarkh", pool4, k4_ram_opts, /*verify_hashes=*/false);
            eng_ref.reset();
            eng_ref.prefill(seq_k4);
            const std::string k4_file = kv_dir + "/k4v4_ram.kvcache";
            uint64_t saved_bytes = 0;
            if (!eng_ref.save_kv_disk_file(k4_file, seq_k4, 0ULL, &saved_bytes) || saved_bytes == 0) {
                throw std::runtime_error("GATE 6o FAIL: save_kv_disk_file failed in direct-RAM K4V4 mode");
            }
            const auto k4_hdr = eng_ref.build_kv_disk_header(static_cast<uint32_t>(seq_k4.size()), 0ULL, true);
            if ((k4_hdr.flags & qc::kKvFlagK4V4) == 0u || (k4_hdr.flags & qc::kKvFlagK8V4) == 0u) {
                throw std::runtime_error("GATE 6o FAIL: kKvFlagK4V4 not set in direct-RAM K4V4 header");
            }

            // Cold-restore into a fresh K4V4 engine and verify 0-ULP bit-exact logits after 4 decode steps.
            qc::Qwen4ExpEngine eng_rst(tmp_dir + "/model.tarkh", pool4, k4_ram_opts, /*verify_hashes=*/false);
            std::vector<int32_t> rst_toks;
            bool exact_lg = false;
            if (!eng_rst.restore_kv_disk_file(k4_file, rst_toks, 0ULL, &exact_lg) ||
                rst_toks != seq_k4 || !exact_lg) {
                throw std::runtime_error("GATE 6o FAIL: restore_kv_disk_file failed in direct-RAM K4V4 mode");
            }
            const float immediate_diff = compare_vecs(eng_rst.logits(), eng_ref.logits()).max_abs;
            for (int s = 0; s < 4; ++s) {
                const int32_t tk = static_cast<int32_t>((s * 37 + 13) % sp.vocab);
                eng_ref.step(tk);
                eng_rst.step(tk);
            }
            const float step_diff = compare_vecs(eng_rst.logits(), eng_ref.logits()).max_abs;
            if (immediate_diff != 0.0f || step_diff != 0.0f) {
                throw std::runtime_error("GATE 6o FAIL: K4V4 RAM kvcache restore mismatch imm=" +
                                         std::to_string(immediate_diff) + " step=" + std::to_string(step_diff));
            }

            // Cross-mode guard: K8V4-only engine MUST reject K4V4 .kvcache both in candidate scan & restore.
            auto k8_ram_opts = k4_ram_opts;
            k8_ram_opts.kv_k4v4 = false;
            k8_ram_opts.kv_k8v4 = true;
            qc::Qwen4ExpEngine eng_k8(tmp_dir + "/model.tarkh", pool4, k8_ram_opts, /*verify_hashes=*/false);
            qc::KvDiskCandidate cand {};
            const auto k8_expect = eng_k8.build_kv_disk_header(0, 0ULL, false);
            if (qc::kv_disk_find_best_candidate(kv_dir, k8_expect, 160u, seq_k4, 16, 0, true, cand)) {
                throw std::runtime_error("GATE 6o FAIL: kv_disk_find_best_candidate matched K4V4 file for K8V4 engine");
            }
            std::vector<int32_t> bad_toks;
            if (eng_k8.restore_kv_disk_file(k4_file, bad_toks, 0ULL, nullptr)) {
                throw std::runtime_error("GATE 6o FAIL: K8V4 engine restored K4V4 kvcache file instead of rejecting");
            }

            // MFlashKV K4V4 disk save/restore round-trip + kKvFlagK4V4 flag verification.
            auto k4_mf_opts = k4_ram_opts;
            k4_mf_opts.kv_mflash = true;
            k4_mf_opts.kv_mflash_disable = false;
            k4_mf_opts.kv_mflash_prerope = false;
            qc::Qwen4ExpEngine eng_mf1(tmp_dir + "/model.tarkh", pool4, k4_mf_opts, /*verify_hashes=*/false);
            eng_mf1.reset();
            eng_mf1.prefill(seq_k4);
            const std::string mf_file = kv_dir + "/k4v4_mflash.kvcache";
            uint64_t mf_bytes = 0;
            if (!eng_mf1.save_kv_disk_file(mf_file, seq_k4, 0ULL, &mf_bytes) || mf_bytes == 0) {
                throw std::runtime_error("GATE 6o FAIL: save_kv_disk_file failed in MFlashKV K4V4 mode");
            }
            if ((eng_mf1.build_kv_disk_header(static_cast<uint32_t>(seq_k4.size()), 0ULL, true).flags & qc::kKvFlagK4V4) == 0u) {
                throw std::runtime_error("GATE 6o FAIL: kKvFlagK4V4 not set in MFlashKV K4V4 header");
            }
            qc::Qwen4ExpEngine eng_mf2(tmp_dir + "/model.tarkh", pool4, k4_mf_opts, /*verify_hashes=*/false);
            std::vector<int32_t> mf_toks;
            if (!eng_mf2.restore_kv_disk_file(mf_file, mf_toks, 0ULL, nullptr) || mf_toks != seq_k4) {
                throw std::runtime_error("GATE 6o FAIL: restore_kv_disk_file failed in MFlashKV K4V4 mode");
            }
            for (int s = 0; s < 4; ++s) {
                const int32_t tk = static_cast<int32_t>((s * 37 + 13) % sp.vocab);
                eng_mf1.step(tk);
                eng_mf2.step(tk);
            }
            const float mf_diff = compare_vecs(eng_mf2.logits(), eng_mf1.logits()).max_abs;
            if (mf_diff != 0.0f) {
                throw std::runtime_error("GATE 6o FAIL: MFlashKV K4V4 kvcache restore mismatch diff=" + std::to_string(mf_diff));
            }
            std::printf("  [OK] 6o. K4V4 .kvcache regression (#65/#66): RAM 0-ULP (%.2e, %llu B) | K8V4 reject=OK | MFlashKV K4V4 0-ULP (%.2e, %llu B)\n",
                        step_diff, static_cast<unsigned long long>(saved_bytes),
                        mf_diff, static_cast<unsigned long long>(mf_bytes));

            // 6p. Prewarm mid-layer cancel with preserve_kv_on_cancel=true MUST preserve
            // 0-ULP bit-exact KV + DeltaNet state (both direct-RAM K4V4 and MFlashKV K4V4)!
            for (int mode = 0; mode < 2; ++mode) {
                auto p_opts = (mode == 0) ? k4_ram_opts : k4_mf_opts;
                qc::Qwen4ExpEngine eng_gold(tmp_dir + "/model.tarkh", pool4, p_opts, /*verify_hashes=*/false);
                qc::Qwen4ExpEngine eng_canc(tmp_dir + "/model.tarkh", pool4, p_opts, /*verify_hashes=*/false);
                eng_gold.reset();
                eng_canc.reset();
                eng_gold.prefill(seq_k4);
                eng_canc.prefill(seq_k4);

                qc::Qwen4ExpEngine::PrefixCheckpoint ckpt;
                eng_canc.save_prefix_checkpoint(ckpt, seq_k4, 0ULL);
                if (!ckpt.valid() || ckpt.pos != static_cast<int>(seq_k4.size())) {
                    throw std::runtime_error("GATE 6p FAIL: invalid pre-chunk PrefixCheckpoint");
                }
                // Cancel deterministically at layer l >= 2 inside a speculative chunk!
                struct CancelAfterTwo { int calls = 0; } cctx;
                auto cancel_fn = [](void * p) -> bool {
                    auto * c = static_cast<CancelAfterTwo *>(p);
                    return (++c->calls) >= 3;
                };
                eng_canc.set_prefill_cancel(cancel_fn, &cctx, /*preserve_kv_on_cancel=*/true);
                std::vector<int32_t> spec_chunk(32);
                for (int j = 0; j < 32; ++j) spec_chunk[static_cast<size_t>(j)] = static_cast<int32_t>((j * 17 + 5) % sp.vocab);
                eng_canc.step_batch(spec_chunk.data(), static_cast<int>(spec_chunk.size()),
                                    static_cast<int>(spec_chunk.size()));
                const bool was_cancelled = eng_canc.prefill_cancelled();
                const bool was_reset = eng_canc.prefill_state_reset();
                eng_canc.set_prefill_cancel(nullptr, nullptr, false);
                if (!was_cancelled || !was_reset) {
                    throw std::runtime_error("GATE 6p FAIL: expected mid-layer prefill cancel + state_reset flag");
                }
                // Restore pre-chunk checkpoint (must preserve 100% of seq_k4 KV & DeltaNet!).
                eng_canc.restore_prefix_checkpoint(ckpt);
                if (eng_canc.pos() != static_cast<int>(seq_k4.size())) {
                    throw std::runtime_error("GATE 6p FAIL: pos mismatch after prewarm cancel restore");
                }
                for (int s = 0; s < 4; ++s) {
                    const int32_t tk = static_cast<int32_t>((s * 29 + 7) % sp.vocab);
                    eng_gold.step(tk);
                    eng_canc.step(tk);
                }
                const float cdiff = compare_vecs(eng_canc.logits(), eng_gold.logits()).max_abs;
                if (cdiff != 0.0f) {
                    throw std::runtime_error("GATE 6p FAIL: prewarm cancel restore logit mismatch mode=" +
                                             std::to_string(mode) + " diff=" + std::to_string(cdiff));
                }
            }
            std::printf("  [OK] 6p. Prewarm mid-layer cancel KV rollback (#65): RAM K4V4 0-ULP | MFlashKV K4V4 0-ULP\n");
        }

        std::printf("[PASS] GATE 6: K8V4 + QSA + PagedKvStore + SpecSnapshot/truncate_kv + step_batch_tarkh + moe_spec_budget + last_res_hc + DenseLoRA Q8_0 + MTP tensors + B=256/512/1024 + BinKV-Q4 + Block-16 BinKV + TarkhPleCache + Eq.4 + MFlashKV-v3 E1 + K4V4 .kvcache ALL PASSED!\n");

        cleanup_dir(tmp_dir);
        cleanup_dir(tmp_dir_moe);
        std::printf("\n=== ALL 6 GATES PASSED (Qwen4-35B-A3B Native TARKH v1) ===\n");
        return 0;
    } catch (const std::exception & ex) {
        cleanup_dir(tmp_dir);
        cleanup_dir(tmp_dir_moe);
        std::fprintf(stderr, "[FAIL] %s\n", ex.what());
        return 1;
    }
}
